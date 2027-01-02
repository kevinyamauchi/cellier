"""`run_terminal` inside a real tmux, with the test as the terminal around it."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from cellier.gui.terminal._tmux import ROW_MARKS, TmuxPane, placeholder_cells
from tests.gui.terminal._program import python, wait
from tests.gui.terminal._tmux import COLUMNS, ROWS, Tmux

SCRIPT = Path(__file__).with_name("_viewer_script.py")
needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="needs tmux")


@pytest.fixture
def tmux():
    made = []

    def make(**options) -> Tmux:
        made.append(Tmux(python(SCRIPT), **options))
        return made[-1]

    yield make
    for server in made:
        server.close()


def _open(server: Tmux) -> None:
    count = len(server.outer.pictures)
    server.start()
    came = wait(lambda: len(server.outer.pictures) > count, 20)
    assert came, server.screen()[-2000:]
    server.outer.settle()


def _quit(server: Tmux) -> None:
    server.press("q")
    assert wait(lambda: "CLOSED" in server.screen()), server.screen()[-2000:]


def _says(server: Tmux, words: str) -> bool:
    # The pane wraps long lines.
    says = wait(lambda: words in "".join(server.screen().split()), 15)
    assert says, server.screen()[-2000:]
    return says


def test_the_cells_of_a_picture():
    assert len(ROW_MARKS) == len(set(ROW_MARKS)) == 200
    cells = placeholder_cells(2, 10)
    assert cells.count("\U0010eeee") == 10
    assert cells[1:3] == ROW_MARKS[2] + ROW_MARKS[0]
    assert placeholder_cells(200, 4) == "    "


@needs_tmux
@pytest.mark.parametrize("reads_memory", [True, False])
def test_a_viewer_in_a_pane(tmux, reads_memory):
    server = tmux()
    outer = server.attach(reads_memory=reads_memory)
    _open(server)
    cells = server("capture-pane", "-p", "-t", server.pane).count("\U0010eeee")
    assert cells == COLUMNS * (ROWS - 4)  # tmux's line, the bar and two rows
    assert outer.pictures[-1][1]["U"] == "1"

    first = outer.pictures[-1][2]
    outer.drag([(20 + i, 10) for i in range(15)])
    assert wait(lambda: outer.settle() != first)
    count = len(outer.pictures)
    time.sleep(1)
    assert len(outer.pictures) == count, "pictures are sent at rest"

    # Another terminal has none of the pictures.
    outer = server.attach(reads_memory=reads_memory)
    assert wait(lambda: outer.pictures), "nothing after attaching again"
    outer.settle()
    assert not outer.broken

    assert server.traces()
    _quit(server)
    assert server.traces() == []


@needs_tmux
def test_answers_do_not_get_in_the_way(tmux):
    """Of tmux's prefix key, or of what is typed in another pane."""
    server = tmux()
    outer = server.attach()
    _open(server)
    other = server("split-window", "-h", "-P", "-F", "#{pane_id}", "env PS1='$ ' sh")
    time.sleep(0.5)
    outer.settle()
    count = len(outer.pictures)
    typed = "echo abcdefghijklmnopqrstuvwxyz"
    for letter in typed:
        server.press("d")  # a new picture, so an answer
        outer.type(letter)
        time.sleep(0.02)
    outer.type("\r")
    assert wait(lambda: server.screen(other).count(typed[5:]) == 2)
    assert "OK" not in server.screen(other)
    assert len(outer.pictures) > count
    windows = len(server("list-windows").splitlines())
    outer.type("\x02")
    for _ in range(6):
        server.press("d")
        time.sleep(0.1)
    outer.type("c")
    assert wait(lambda: len(server("list-windows").splitlines()) == windows + 1)


@needs_tmux
def test_the_last_answers_are_not_typed_at_the_shell(tmux):
    server = tmux()
    outer = server.attach()
    _open(server)
    outer.delay = 0.3
    count = len(outer.pictures)
    server.press("d")
    assert wait(lambda: len(outer.pictures) > count)
    _quit(server)
    time.sleep(0.5)
    assert "OK" not in server.screen()
    assert server.traces() == []


@needs_tmux
def test_an_answer_in_two_pieces_is_not_typed(tmux):
    server = tmux()
    outer = server.attach()
    _open(server)
    # The pane that has the keyboard shows everything that is typed into it.
    count = len(outer.pictures)
    other = server("split-window", "-P", "-F", "#{pane_id}", "cat -v")
    # Nothing may be on its way, whose answer could come between the pieces: not
    # the picture of the new size, nor any that an answer of this test asks for.
    assert wait(lambda: len(outer.pictures) > count)
    outer.settle()
    count = len(outer.pictures)
    # How long tmux waits for the rest: here the pieces are sent one by one, on a
    # machine that may be busy.
    server("set", "-s", "escape-time", "5000")
    keys = server("show-options", "-s", "user-keys")
    # The first is that of the viewer's first question, which it has forgotten.
    number = re.findall(r"Gi=(\d+);OK", keys)[0]
    answer = f"\x1b_Gi={number};OK\x1b\\"
    for end in range(1, len(answer)):
        outer.type(answer[:end])
        time.sleep(0.01)
        outer.type(answer[end:])
        time.sleep(0.03)
        assert server.screen(other) == "", f"cut after {answer[:end]!r}"
    assert len(outer.pictures) == count
    # Alt and an underscore begin like an answer, and are typed.
    server("set", "-s", "escape-time", "50")
    outer.type("\x1b_")
    assert wait(lambda: server.screen(other) == "^[_")


@needs_tmux
def test_tmux_waits_longer_for_an_answer_while_a_viewer_is_open(tmux):
    """Its own 10 ms are too short for the rest of an answer on a busy machine."""
    server = tmux()

    def waits() -> str:
        return server("show-options", "-sv", "escape-time")

    server("set", "-s", "escape-time", "10")
    outer = server.attach()
    _open(server)
    assert waits() == "500"
    count = len(outer.pictures)
    other = server("split-window", "-P", "-F", "#{pane_id}", "cat -v")
    assert wait(lambda: len(outer.pictures) > count)
    outer.settle()
    keys = server("show-options", "-s", "user-keys")
    number = re.findall(r"Gi=(\d+);OK", keys)[0]
    answer = f"\x1b_Gi={number};OK\x1b\\"
    for end in (1, 2, 9, len(answer) - 1):
        outer.type(answer[:end])
        time.sleep(0.05)
        outer.type(answer[end:])
        time.sleep(0.05)
        assert server.screen(other) == "", f"cut after {answer[:end]!r}"
    _quit(server)
    assert wait(lambda: server.traces() == [])
    assert waits() == "10"


@needs_tmux
def test_an_answer_right_behind_typing_is_not_pasted(tmux):
    """Keys less than 1 ms apart are a paste to tmux, which no binding sees."""
    server = tmux()
    # As tmux 3.6 does everywhere, newer ones do so only for a terminal that
    # does not mark what is pasted.
    server("set", "-s", "terminal-overrides", "*:Enbp@")
    outer = server.attach()
    _open(server)
    count = len(outer.pictures)
    other = server("split-window", "-P", "-F", "#{pane_id}", "cat -v")
    assert wait(lambda: len(outer.pictures) > count)
    outer.settle()
    keys = server("show-options", "-s", "user-keys")
    number = re.findall(r"Gi=(\d+);OK", keys)[0]
    for _ in range(5):
        outer.type(f"abc\x1b_Gi={number};OK\x1b\\")
        time.sleep(0.05)
    assert wait(lambda: server.screen(other).count("abc") == 5)
    assert server.screen(other) == "abc" * 5
    _quit(server)
    assert wait(lambda: server.traces() == [])
    assert server("show-options", "-gv", "assume-paste-time") == "1"


@needs_tmux
def test_the_last_viewer_gives_the_users_options_back(tmux):
    server = tmux()
    server("set", "-s", "escape-time", "20")
    server("set", "-g", "assume-paste-time", "3")
    second = server("split-window", "-P", "-F", "#{pane_id}", "cat")
    viewers = [TmuxPane(f"{server.folder}/s", p) for p in (server.pane, second)]

    def options() -> tuple[str, str]:
        escape = server("show-options", "-sv", "escape-time")
        return escape, server("show-options", "-gv", "assume-paste-time")

    for viewer in viewers:
        viewer.open()
    viewers[0].close()
    assert options() == ("500", "0")
    viewers[1].close()
    assert options() == ("20", "3")
    # What the user sets meanwhile stays.
    viewers[0].open()
    server("set", "-s", "escape-time", "30")
    viewers[0].close()
    assert options() == ("30", "3")
    assert server.traces() == []


@needs_tmux
def test_a_hidden_pane_gets_its_picture_when_it_is_seen(tmux):
    server = tmux()
    outer = server.attach()
    _open(server)
    server("new-window")
    time.sleep(0.3)
    count = len(outer.pictures)
    server.press("d")
    time.sleep(1)
    assert len(outer.pictures) == count
    server("last-window")
    assert wait(lambda: len(outer.pictures) > count, 2)


@needs_tmux
def test_the_next_viewer_cleans_up_after_a_killed_one(tmux):
    server = tmux()
    users_wait = server("show-options", "-sv", "escape-time")
    server.attach()
    _open(server)
    shell = server("display-message", "-p", "-t", server.pane, "#{pane_pid}")
    done = subprocess.run(["pgrep", "-P", shell], text=True, capture_output=True)
    os.kill(int(done.stdout.split()[0]), signal.SIGKILL)
    assert wait(lambda: "Killed" in server.screen())
    assert server.traces()
    # The shell's terminal is still as the viewer had it: Enter is no newline.
    server("send-keys", "-t", server.pane, "-R")
    server.press("stty sane", "C-j")
    time.sleep(0.3)
    _open(server)
    _quit(server)
    assert server.traces() == []
    assert server("show-options", "-sv", "escape-time") == users_wait


@needs_tmux
def test_where_it_cannot_work_it_says_so(tmux):
    server = tmux(true_color=False)
    server.attach(name="xterm.js(5.6.0)", reads_memory=False)
    server.start()
    assert _says(server, "noplaceholdercells")
    server.attach()
    server("send-keys", "-t", server.pane, "clear", "Enter")
    server.start()
    assert _says(server, "terminal-features")
    # Reached over ssh, the program has no way to this tmux.
    server.outer.colors_after = 0
    server("send-keys", "-t", server.pane, "clear; unset TMUX", "Enter")
    server.start()
    assert _says(server, "themachinethatyoucamefrom")
    assert server.traces() == []
