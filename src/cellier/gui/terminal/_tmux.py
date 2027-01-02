"""Pictures through tmux: in envelopes, onto placeholder cells, with answers back.

tmux hands a sequence to the terminal around it only in an envelope, and does
not know that it drew a picture.  So the picture is tied to cells of a special
character, which tmux moves and hides like any text.

The terminal's answers reach tmux as input, and it would type them into the
active pane.  A picture therefore asks for no answer, and a one-pixel question
follows it.  Its answer is always the same bytes: `TmuxPane.route` makes tmux
take them for a key of its own, bound to "send this to the viewer's pane".

An answer can reach tmux in two pieces, and it types the first at once unless
that is a key too.  So the beginnings of an answer are also keys, bound to
nothing, and make tmux wait for the rest.

Two options of tmux would still let an answer be typed, so they are changed
while a viewer is open, and the last one that closes puts them back:

- `escape-time` is how long it waits for the rest.  Since tmux 3.5 that is 10 ms,
  too short on a busy machine.
- `assume-paste-time`: keys that follow each other faster than this, 1 ms, count
  as pasted and go to the active pane as they are.  An answer right behind a few
  typed letters or turns of the wheel would go with them.

Those keys are set in the tmux server and outlive a killed viewer.  Each viewer
notes them in tmux with its process id, and the next one removes what dead ones
left.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import NamedTuple

#: tmux drops a sequence of more than 1 MiB.
LIMIT = 900_000
#: tmux has 1000 keys for users.  The low ones may be taken by the user.
_SLOTS = range(100, 1000)
_NOTE = "@cellier-"
#: How long tmux waits for the rest of an answer.  tmux itself waits this long
#: when it expects one, and it was the default before tmux 3.5.
_WAIT_MS = 500
#: The options that a viewer changes, and where tmux has them.
_OPTIONS = {"escape-time": "-s", "assume-paste-time": "-g"}
#: Keys that go into one tmux command, whose length tmux limits to 16 kB.
_AT_ONCE = 60

PLACEHOLDER = "\U0010eeee"
#: Kitty's marks for rows and columns, the first 200, as ranges of code points.
ROW_MARKS = [
    chr(code)
    for first, _, last in (
        part.partition("-")
        for part in (
            "305 30D-30E 310 312 33D-33F 346 34A-34C 350-352 357 35B 363-36F 483-487 "
            "592-595 597-599 59C-5A1 5A8-5A9 5AB-5AC 5AF 5C4 610-617 657-65B 65D-65E "
            "6D6-6DC 6DF-6E2 6E4 6E7-6E8 6EB-6EC 730 732-733 735-736 73A 73D 73F-741 "
            "743 745 747 749-74A 7EB-7F1 7F3 816-819 81B-823 825-827 829-82D 951 "
            "953-954 F82-F83 F86-F87 135D-135F 17DD 193A 1A17 1A75-1A7C 1B6B 1B6D-1B73 "
            "1CD0-1CD2 1CDA-1CDB 1CE0 1DC0-1DC1 1DC3-1DC9 1DCB-1DCC 1DD1-1DE6 1DFE "
            "20D0-20D1"
        ).split()
    )
    for code in range(int(first, 16), int(last or first, 16) + 1)
]


class Client(NamedTuple):
    """A terminal that shows a tmux session.

    Parameters
    ----------
    pid : str
        Process id of its ``tmux attach``.
    name : str
        Its ``TERM``.
    features : frozenset of str
        What tmux uses of it, such as ``"RGB"``.
    kind : str
        What it answered when tmux asked for its name.
    """

    pid: str
    name: str
    features: frozenset[str]
    kind: str


class TmuxPane:
    """A tmux pane that a viewer draws in.

    Parameters
    ----------
    socket : str
        Path of the tmux server's socket.
    pane : str
        The pane's id, such as ``"%3"``.
    """

    def __init__(self, socket: str, pane: str) -> None:
        self.socket, self.pane = socket, pane
        #: Key slot -> what it stands for: an answer, or the beginning of one.
        self._keys: dict[int, str] = {}
        self._note = f"{_NOTE}{os.getpid()}-{pane.lstrip('%')}"
        self._passthrough = ""

    @classmethod
    def around(cls, device: str) -> TmuxPane | None:
        """The pane whose terminal is *device*, or None when it is in no tmux.

        ``TMUX`` alone does not say so: a terminal started from a tmux pane has
        it too.
        """
        value = os.environ.get("TMUX", "")
        if not value:
            return None
        server = cls(value.rsplit(",", 2)[0], "")
        try:
            panes = server.run("list-panes", "-a", "-F", "#{pane_tty} #{pane_id}")
        except (RuntimeError, FileNotFoundError):  # no such server, or no tmux
            return None
        for line in panes.splitlines():
            tty, _, pane = line.partition(" ")
            if tty == device:
                return cls(server.socket, pane)
        return None

    def run(self, *args: str, check: bool = True) -> str:
        """Run a tmux command and return its output."""
        done = subprocess.run(
            ["tmux", "-S", self.socket, *args], text=True, capture_output=True
        )
        if check and done.returncode:
            raise RuntimeError(f"tmux {args[0]}: {done.stderr.strip()}")
        return done.stdout.strip("\n")

    def _run_all(self, commands: list[list[str]], check: bool = True) -> None:
        """Run many tmux commands in few calls."""
        for start in range(0, len(commands), _AT_ONCE):
            words: list[str] = []
            for command in commands[start : start + _AT_ONCE]:
                words += [*command, ";"]
            self.run(*words[:-1], check=check)

    # -- numbers -----------------------------------------------------------------

    def number(self, canvas: int, at: int) -> int:
        """Picture number *at* (0 to 3) of a canvas (0 to 15) in this pane.

        All panes share the terminal's picture numbers.  This one is also the
        color of the cells that show the picture, so it has 24 bits.
        """
        pane = int(self.pane.lstrip("%")) % 0x4000
        return 0x500000 + (pane << 6 | canvas << 2 | at)

    def answer_number(self, canvas: int, at: int) -> int:
        """The number of a question of a canvas; *at* 3 is "are you there?"."""
        return 0x10000000 + self.number(canvas, at)

    # -- answers -----------------------------------------------------------------

    def open(self) -> None:
        """Let pictures through, and clean up after viewers that were killed."""
        remove_left_over(self)
        option = ("-t", self.pane, "allow-passthrough")
        self._passthrough = self.run("show-options", "-pqv", *option)
        self.run("set-option", "-p", *option, "on")
        self._write_note()
        for name, where in _OPTIONS.items():
            users = self.run("show-options", f"{where}v", name)
            if (ours := _ours(name, users)) != users:
                self.run("set-option", "-s", f"{_NOTE}{name}", users)
                self.run("set-option", where, name, ours)

    def route(self, numbers: list[int]) -> None:
        """Send the terminal's answers to *numbers* to this pane."""
        taken = re.findall(r"^user-keys\[(\d+)\]", self._user_keys(), re.M)
        busy = {int(slot) for slot in taken} | set(self._keys)
        free = (slot for slot in _SLOTS if slot not in busy)
        answers = [_answer(number) for number in numbers]
        known = set(self._keys.values())
        new = {}
        # Each text once, in order: the answers begin alike.
        for text in dict.fromkeys([*answers, *_beginnings(answers)]):
            if text in known:
                continue
            slot = next(free, None)
            if slot is None:
                raise RuntimeError("tmux has no free user-keys for the viewer.")
            new[slot] = text
        # The note first: a key that no note names would stay for ever.
        self._keys |= new
        self._write_note()
        commands = []
        for slot, text in new.items():
            # A semicolon at the end would end the command.
            value = f"{text[:-1]}\\;" if text.endswith(";") else text
            commands.append(["set-option", "-s", f"user-keys[{slot}]", value])
            if text in answers:
                send = ["send-keys", "-t", self.pane, "-H"]
                send += [f"{byte:02x}" for byte in text.encode()]
                # Also in the prefix table, and staying there.  Otherwise an
                # answer that comes between the prefix and the next key cancels
                # the prefix.
                stay = ["\\;", "switch-client", "-T", "prefix"]
                commands.append(["bind-key", "-n", f"User{slot}", *send])
                commands.append(
                    ["bind-key", "-T", "prefix", f"User{slot}", *send, *stay]
                )
            elif text == _ALT_UNDERSCORE:
                # The user can press this one; tmux passes it on after its
                # `escape-time`.
                commands.append(["bind-key", "-n", f"User{slot}", "send-keys", "M-_"])
        self._run_all(commands)

    def unroute(self, numbers: list[int]) -> None:
        """Forget the keys for *numbers*."""
        answers = [_answer(number) for number in numbers]
        left = [
            text
            for text in self._keys.values()
            if text.endswith("\x1b\\") and text not in answers
        ]
        needed = {*left, *_beginnings(left)}
        gone = [slot for slot, text in self._keys.items() if text not in needed]
        _remove_keys(self, gone)
        for slot in gone:
            del self._keys[slot]
        self._write_note()

    def close(self) -> None:
        """Put tmux back as it was."""
        _remove_keys(self, self._keys)
        self._keys = {}
        option = ("-t", self.pane, "allow-passthrough")
        if self._passthrough:
            self.run("set-option", "-p", *option, self._passthrough, check=False)
        else:
            self.run("set-option", "-pu", *option, check=False)
        self.run("set-option", "-su", self._note, check=False)
        _restore_options(self)

    def _user_keys(self) -> str:
        return self.run("show-options", "-s", "user-keys", check=False)

    def _write_note(self) -> None:
        slots = ",".join(map(str, self._keys))
        self.run("set-option", "-s", self._note, f"{self.pane} {slots}", check=False)

    # -- the terminals around it -------------------------------------------------

    def clients(self) -> list[Client]:
        """The terminals that show this pane's session now."""
        form = "\t".join(
            f"#{{client_{name}}}"
            for name in ("pid", "termname", "termfeatures", "termtype")
        )
        lines = self.run("list-clients", "-t", self.pane, "-F", form).splitlines()
        found = []
        for line in lines:
            pid, name, features, kind = (*line.split("\t"), "", "", "")[:4]
            found.append(Client(pid, name, frozenset(features.split(",")), kind))
        return found

    def has_mouse(self) -> bool:
        """Whether tmux passes the mouse on."""
        return self.run("display-message", "-p", "-t", self.pane, "#{mouse}") != "0"

    # -- writing -----------------------------------------------------------------

    def wrap(self, commands: list[str]) -> str:
        """Put *commands* in envelopes for the terminal around tmux.

        All parts of a picture go in one if they fit.  Another viewer's parts
        then cannot come between them, which Kitty's protocol forbids.
        """
        envelopes: list[list[str]] = [[]]
        size = 0
        for command in commands:
            command = command.replace("\x1b", "\x1b\x1b")
            if envelopes[-1] and size + len(command) > LIMIT:
                envelopes.append([])
                size = 0
            envelopes[-1].append(command)
            size += len(command)
        return "".join(f"\x1bPtmux;{''.join(e)}\x1b\\" for e in envelopes if e)


def placeholder_cells(row: int, width: int) -> str:
    """One row of a picture's cells.

    The first names the row and the column, and each other one continues the
    cell on its left.  The color of the text names the picture.
    """
    if row >= len(ROW_MARKS):  # no marks left: such a terminal shows blanks there
        return " " * width
    first = PLACEHOLDER + ROW_MARKS[row] + ROW_MARKS[0]
    return first + PLACEHOLDER * (width - 1)


_ALT_UNDERSCORE = "\x1b_"


def _answer(number: int) -> str:
    """What the terminal answers to the question with *number*."""
    return f"{_ALT_UNDERSCORE}Gi={number};OK\x1b\\"


def _beginnings(answers: list[str]) -> list[str]:
    """What of *answers* may arrive alone; for one byte tmux waits by itself."""
    return [text[:end] for text in answers for end in range(2, len(text))]


def _remove_keys(tmux: TmuxPane, slots) -> None:
    commands = []
    for slot in slots:
        # Quiet, as the first that fails would end the call.
        commands += [
            ["set-option", "-suq", f"user-keys[{slot}]"],
            ["unbind-key", "-nq", f"User{slot}"],
            ["unbind-key", "-q", "-T", "prefix", f"User{slot}"],
        ]
    tmux._run_all(commands, check=False)


def _notes(tmux: TmuxPane) -> list[tuple[str, str, str, str]]:
    """Process id, pane number, pane and key slots of each noted viewer."""
    return re.findall(
        rf'^{_NOTE}(\d+)-(\d+) "?(%\d+) ?([\d,]*)"?$',
        tmux.run("show-options", "-s", check=False),
        re.M,
    )


def _ours(name: str, users: str) -> str:
    """What an option has to be while a viewer is open."""
    return str(max(int(users), _WAIT_MS)) if name == "escape-time" else "0"


def _restore_options(tmux: TmuxPane) -> None:
    """Give the user's options back, once no viewer is left."""
    if _notes(tmux):
        return
    for name, where in _OPTIONS.items():
        users = tmux.run("show-options", "-sqv", f"{_NOTE}{name}", check=False)
        if not users:
            continue
        # Unless the user has changed it meanwhile.
        now = tmux.run("show-options", f"{where}v", name, check=False)
        if now == _ours(name, users):
            tmux.run("set-option", where, name, users, check=False)
        tmux.run("set-option", "-su", f"{_NOTE}{name}", check=False)


def remove_left_over(tmux: TmuxPane) -> int:
    """Remove what killed viewers left in this tmux server; return how many."""
    count = 0
    for pid, number, pane, slots in _notes(tmux):
        if _alive(int(pid)):
            continue
        _remove_keys(tmux, [int(slot) for slot in slots.split(",") if slot])
        tmux.run("set-option", "-pu", "-t", pane, "allow-passthrough", check=False)
        tmux.run("set-option", "-su", f"{_NOTE}{pid}-{number}", check=False)
        count += 1
    if count:
        _restore_options(tmux)
    return count


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
