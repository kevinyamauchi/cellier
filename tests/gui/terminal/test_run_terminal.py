"""`run_terminal` in a program of its own, with the test as the terminal."""

from __future__ import annotations

import io
import os
import re
import signal
import struct
import termios
import time
import zlib
from contextlib import suppress
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cellier.convenience import Layout, Viewer, run_terminal
from cellier.scene.dims import spatial_axes
from tests.gui.terminal._program import OuterTerminal, python, wait

SCRIPT = Path(__file__).with_name("_viewer_script.py")
VSCODE = {"name": "xterm.js(5.6.0)", "reads_memory": False}


@pytest.fixture
def start(tmp_path):
    made = []

    def make(mode: str = "", **options) -> OuterTerminal:
        command = " ".join(python(SCRIPT, mode))
        # The shell shows the terminal's modes before and after, and the exit code.
        shell = f"echo M$(stty -g)M; {command}; echo EXIT $?; echo M$(stty -g)M"
        state = tmp_path / f"state {len(made)}"
        env = {"CELLIER_TEST_STATE": str(state)}
        made.append(OuterTerminal(["/bin/sh", "-c", shell], env=env, **options))
        made[-1].state = state
        return made[-1]

    yield make
    for terminal in made:
        terminal.close()


def _shows_data(terminal: OuterTerminal) -> bool:
    """Whether the last picture is more than an empty canvas."""
    last = terminal.pictures[-1:]
    return bool(last) and len(zlib.compress(last[0][2], 1)) > 20_000


def _opened(terminal: OuterTerminal) -> bytes:
    # A slow machine shows an empty canvas for a while.
    assert wait(lambda: _shows_data(terminal), 20), terminal.text[-2000:]
    return terminal.settle()


def _modes(text: str) -> str:
    """What ``stty -g`` said, without the one flag that macOS sets by itself."""

    def without(flags: re.Match) -> str:
        return f"lflag={int(flags[1], 16) & ~termios.PENDIN:x}"

    return re.sub(r"lflag=([0-9a-f]+)", without, text)


def _ended(terminal: OuterTerminal) -> tuple[int, str]:
    """Wait for the end; return the exit code and what was printed after it."""
    terminal.finish()
    before, after = map(_modes, re.findall(r"M([0-9a-f:=a-z]+)M", terminal.text))
    assert before == after, "the terminal has other modes than before"
    last = terminal.raw.rindex(b"\x1b[?1049l")  # back on the shell's screen
    printed = terminal.raw[last:].decode(errors="replace")
    return int(re.search(r"EXIT (\d+)", printed)[1]), printed


def _pid(terminal: OuterTerminal) -> int:
    return int(re.search(r"PID (\d+)", terminal.text)[1])


def _why(terminal: OuterTerminal, since: float) -> str:
    """What is known of a viewer whose picture does not come."""
    came = [
        (round(at - since, 2), zlib.crc32(data)) for at, _, data in terminal.pictures
    ]
    with suppress(ProcessLookupError):
        os.kill(_pid(terminal), signal.SIGUSR2)
        time.sleep(1)
    state = terminal.state.read_text()
    return f"pictures (seconds, checksum): {came[-8:]}\n{state}"


def _next(terminal: OuterTerminal, action) -> bytes:
    """Do something that changes the picture; return the settled one."""
    count = len(terminal.pictures)
    action()
    assert wait(lambda: len(terminal.pictures) > count), "no new picture"
    return terminal.settle()


def _switch(terminal: OuterTerminal, to: str) -> bytes:
    """Press the key for the other view; return its settled picture."""
    at, other = len(terminal.text), "3D" if to == "2D" else "2D"
    before, since = terminal.pictures[-1][2], time.monotonic()
    terminal.type("d")
    assert wait(lambda: f"Switch to {other}" in terminal.text[at:])
    # On a slow machine the button changes long before the picture does, and
    # late pictures of the view before may still come.
    changed = wait(lambda: terminal.pictures[-1][2] != before, 20)
    assert changed, _why(terminal, since)
    return terminal.settle()


def _cells(terminal: OuterTerminal) -> tuple[float, float]:
    """The columns and rows of the last picture: its own size, if not told."""
    _, keys, data = terminal.pictures[-1]
    if "c" in keys:
        return int(keys["c"]), int(keys["r"])
    assert data.startswith(b"\x89PNG")
    width, height = struct.unpack(">II", data[16:24])
    return width / terminal.cell[0], height / terminal.cell[1]


@pytest.mark.parametrize("options", [{}, {"reads_memory": False}, VSCODE])
def test_a_viewer_opens_moves_and_closes(start, options):
    terminal = start(**options)
    first = _opened(terminal)
    if not options:
        assert len(np.unique(np.frombuffer(first, np.uint8))) > 50
    in_3d = _switch(terminal, to="3D")
    assert in_3d != first
    points = [(20 + i, 10) for i in range(15)]
    assert _next(terminal, lambda: terminal.drag(points)) != in_3d
    _switch(terminal, to="2D")

    def click_the_slider():
        # The rows from below: the bar, the 2D/3D button, the slider.
        terminal.mouse(0, 40, terminal.rows - 3)
        terminal.mouse(0, 40, terminal.rows - 3, press=False)

    _next(terminal, click_the_slider)
    columns, rows = _cells(terminal)
    _next(terminal, lambda: terminal.resize(36, 110))
    assert _cells(terminal) == (columns + 10, rows + 6)

    terminal.type("q")
    code, printed = _ended(terminal)
    assert code == 0
    z = float(re.search(r"CLOSED z=([\d.]+)", printed)[1])
    assert 10 < z < 18
    assert "Printed" not in printed
    assert not terminal.broken


def test_the_mouse_lands_on_the_cell_under_it(start):
    """Ghostty's window of 32 rows, whose size includes an edge of 32 pixels."""
    terminal = start(rows=32, columns=157, cell=(16, 34), edge=(0, 32))
    _opened(terminal)

    def click(row: float, column: float) -> None:
        terminal.mouse(0, column, row)
        terminal.mouse(0, column, row, press=False)

    # Near the top and the bottom of the slider's row.
    _next(terminal, lambda: click(terminal.rows - 3 + 0.1, 40))
    _next(terminal, lambda: click(terminal.rows - 3 + 0.9, 90))

    def larger_font() -> None:
        terminal.cell, terminal.edge = (20, 40), (0, 39)
        terminal.resize(28, 125)

    _next(terminal, larger_font)
    time.sleep(0.5)
    _next(terminal, lambda: click(terminal.rows - 3 + 0.1, 60))
    terminal.type("q")
    _, printed = _ended(terminal)
    assert 10 < float(re.search(r"CLOSED z=([\d.]+)", printed)[1]) < 20


@pytest.mark.parametrize("how", ["key", "signal"])
def test_ctrl_c_closes_and_interrupts(start, how):
    terminal = start()
    _opened(terminal)
    if how == "key":
        terminal.type("\x03")
    else:
        os.kill(_pid(terminal), signal.SIGINT)
    code, printed = _ended(terminal)
    assert code == 0
    assert "INTERRUPTED" in printed


def test_a_signal_that_ends_the_program_gives_the_terminal_back_first(start):
    terminal = start()
    _opened(terminal)
    os.kill(_pid(terminal), signal.SIGTERM)
    code, printed = _ended(terminal)
    assert code == 128 + signal.SIGTERM
    assert "CLOSED" not in printed


def test_a_message_over_a_picture_is_cut_out_while_it_is_there(start):
    """In VS Code, where pictures lie over the text."""

    def cut_out() -> list[int]:
        found = []
        for _, _, data in list(terminal.pictures):
            picture = np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))
            found.append(int((picture[..., 3] == 0).sum()))
        return found

    terminal = start("message", **VSCODE)
    _opened(terminal)
    assert set(cut_out()) == {0}
    terminal.type("m")
    assert wait(lambda: any(cut_out())), "the message is under the picture"
    assert wait(lambda: cut_out()[-1] == 0), "its place stays empty"
    terminal.type("q")
    assert _ended(terminal)[0] == 0


def test_what_is_printed_goes_to_a_file(start):
    terminal = start("prints")
    _opened(terminal)
    time.sleep(0.5)
    assert "printed while open" not in terminal.text
    terminal.type("q")
    _, printed = _ended(terminal)
    path = Path(re.search(r"Printed while the viewer was open: (\S+)", printed)[1])
    assert path.read_text() == "printed while open\n"
    path.unlink()


def test_an_error_is_raised_after_the_terminal_is_back(start):
    terminal = start("fails")
    code, printed = _ended(terminal)
    assert code == 1
    printed = re.sub(r"\x1b\[[0-9;]*m", "", printed)
    last_line = printed.partition("EXIT")[0].strip().splitlines()[-1]
    assert last_line.startswith("TypeError: Cannot render 'object' as a center node")


@pytest.mark.parametrize("mode", ["raises", "raises,\\ renamed"])
def test_an_error_while_it_runs_is_raised_too(start, mode):
    terminal = start(mode)
    code, printed = _ended(terminal)
    assert code == 1
    assert "ValueError: from a timer" in re.sub(r"\x1b\[[0-9;]*m", "", printed)


def test_the_last_answers_are_not_left_for_the_shell(start):
    terminal = start()
    _opened(terminal)
    terminal.delay = 0.3
    count = len(terminal.pictures)
    terminal.type("d")
    assert wait(lambda: len(terminal.pictures) > count)
    terminal.type("q")
    _ended(terminal)
    time.sleep(0.5)
    # The device echoes what nobody reads.
    last = terminal.raw.rindex(b"\x1b[?1049l")
    assert b";OK" not in terminal.raw[last:]


def test_a_closed_viewer_can_be_shown_again(start):
    terminal = start("twice")
    _opened(terminal)
    _next(terminal, lambda: terminal.type("q"))
    assert terminal.raw.count(b"\x1b[?1049h") == 2
    _next(terminal, lambda: terminal.type("d"))
    terminal.type("q")
    code, printed = _ended(terminal)
    assert code == 0
    assert "CLOSED AGAIN z=3" in printed


def test_tmux_out_of_reach_is_named_though_it_answers_late(start):
    terminal = start(name="tmux 3.6")
    terminal.colors_after = 3.4
    terminal.finish(20)
    assert "the machine that you came from" in " ".join(terminal.text.split())


def test_a_closed_viewer_is_freed(start):
    terminal = start("freed")
    _opened(terminal)
    _next(terminal, lambda: terminal.type("d"))
    terminal.type("q")
    _, printed = _ended(terminal)
    assert "ALIVE []" in printed


def test_closing_while_it_starts_prints_nothing(start):
    terminal = start()
    assert wait(lambda: b"\x1b[?1049h" in terminal.raw)
    terminal.type("q")
    code, printed = _ended(terminal)
    assert code == 0
    assert printed.count("\n") <= 3, printed


def test_a_terminal_that_goes_away_ends_the_program(start):
    terminal = start()
    _opened(terminal)
    pid = _pid(terminal)
    terminal.hang_up()

    def is_gone() -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    assert wait(is_gone)


def test_it_needs_a_terminal(monkeypatch):
    def no_terminal(file):
        raise OSError

    monkeypatch.setattr(os, "ttyname", no_terminal)
    axes = spatial_axes("z", "y", "x")
    viewer = Viewer(axes, displayed_axes=("y", "x"), gui="terminal")
    with pytest.raises(RuntimeError, match="needs a terminal"):
        run_terminal(viewer, Layout.single(object()))
    other = Viewer(axes, displayed_axes=("y", "x"), gui="offscreen")
    with pytest.raises(ValueError, match="offscreen"):
        run_terminal(other, Layout.single(object()))
