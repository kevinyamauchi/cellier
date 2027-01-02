r"""What a terminal sends for keys and the mouse, as Textual's events.

Only what `TerminalDriver` turns on: the mouse as ``ESC [ < button ; x ; y M``,
and Kitty's keyboard protocol with unambiguous keys, where the terminal has it:
https://sw.kovidgoyal.net/kitty/keyboard-protocol/.  Everything else that is a
complete escape sequence is dropped and not taken for typing.

Textual has a parser too, but a private one.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING

from textual import events, messages
from textual.geometry import Size

if TYPE_CHECKING:
    from collections.abc import Iterator

    from textual.message import Message

_TOKEN = re.compile(
    r"\x1b\[<(?P<mouse>\d+;-?\d+;-?\d+)(?P<state>[Mm])"
    r"|\x1b\[(?P<args>[0-?]*)(?P<more>[ -/]*)(?P<end>[@-~])"
    r"|\x1bO(?P<ss3>[A-Z])"
    # Answers of some length, such as a color that comes late.
    r"|\x1b[\]P_^X][^\x1b\x07]*(?:\x1b\\|\x07)"
    r"|\x1b(?P<alt>[^\x1b])"
    r"|(?P<char>.)",
    re.DOTALL,
)
# The start of a sequence that the end of a read cut off.
_CUT_OFF = re.compile(r"\x1b(\[[0-?]*[ -/]*|O|[\]P_^X][^\x1b\x07]*\x1b?)\Z")

#: Keys by the letter that ends their sequence.
_BY_LETTER = {
    "A": "up",
    "B": "down",
    "C": "right",
    "D": "left",
    "F": "end",
    "H": "home",
    "P": "f1",
    "Q": "f2",
    "R": "f3",
    "S": "f4",
}
#: Keys by the number before a ``~``.
_BY_NUMBER = {
    1: "home",
    2: "insert",
    3: "delete",
    4: "end",
    5: "pageup",
    6: "pagedown",
    7: "home",
    8: "end",
    11: "f1",
    12: "f2",
    13: "f3",
    14: "f4",
    15: "f5",
    17: "f6",
    18: "f7",
    19: "f8",
    20: "f9",
    21: "f10",
    23: "f11",
    24: "f12",
}
#: Keys of a number pad, which Kitty's protocol tells apart: those that type
#: something, from 57399 on, and then the others, from 57414 on.
_PAD_TEXT = dict(enumerate("0123456789./*-+", 57399))
_PAD_KEYS = {
    57414: "enter",
    57415: "equals_sign",
    57417: "left",
    57418: "right",
    57419: "up",
    57420: "down",
    57421: "pageup",
    57422: "pagedown",
    57423: "home",
    57424: "end",
    57425: "insert",
    57426: "delete",
}
#: Where Unicode has no characters and Kitty's protocol has its other keys.
_PRIVATE_USE = range(0xE000, 0xF900)
#: Characters whose keys have a name of their own.
_NAMES = {
    "\0": "ctrl+@",
    "\x08": "backspace",
    "\t": "tab",
    "\r": "enter",
    "\x1b": "escape",
    "\x1c": "ctrl+backslash",
    "\x1d": "ctrl+right_square_bracket",
    "\x1e": "ctrl+circumflex_accent",
    "\x1f": "ctrl+underscore",
    "\x7f": "backspace",
    "/": "slash",
    "\\": "backslash",
    "@": "at",
    "-": "minus",
    "+": "plus",
    "_": "underscore",
}
#: In the order of Kitty's bits.  Caps lock and num lock follow and do not count.
_MODIFIERS = ("shift", "alt", "ctrl", "super", "hyper", "meta")
_SCROLLS = (
    events.MouseScrollUp,
    events.MouseScrollDown,
    events.MouseScrollLeft,
    events.MouseScrollRight,
)


def key_name(character: str) -> str:
    """Textual's name for the key that types *character*."""
    if name := _NAMES.get(character):
        return name
    if character < " ":
        return f"ctrl+{chr(ord(character) + 96)}"
    if character.isalnum():
        return character
    name = unicodedata.name(character, character)
    return name.lower().replace("-", "_").replace(" ", "_")


def _modified(name: str, modifiers: int) -> str:
    """*name* with the modifiers that are held: 1 is none, and the rest bits."""
    bits = max(modifiers - 1, 0)
    held = (text for at, text in enumerate(_MODIFIERS) if bits >> at & 1)
    return "+".join([*sorted(held), name])


def _numbers(args: str) -> tuple[int, int]:
    """The first two numbers of a sequence, 1 where there is none."""
    # After a colon come variants of a number that nobody asked for.
    parts = [part.partition(":")[0] for part in args.split(";")] + [""]
    first, second = (int(part) if part.isdecimal() else 1 for part in parts[:2])
    return first, second


class InputParser:
    """Turns a terminal's input into Textual's events.

    Answers to pictures have to be taken out before.
    """

    def __init__(self) -> None:
        #: Width and height of a cell if the mouse comes in pixels, else None.
        self.cell: tuple[int, int] | None = None
        #: The start of a sequence whose rest has not arrived.
        self.held = ""
        self._mouse_at = 0.0, 0.0

    def feed(self, text: str) -> list[Message]:
        """Return the events in *text*.  A cut off one is kept for next time."""
        text, self.held = self.held + text, ""
        if cut_off := _CUT_OFF.search(text):
            text, self.held = text[: cut_off.start()], cut_off[0]
        return self._parse(text)

    def release(self) -> list[Message]:
        """Give up waiting: return what the kept text is without its rest.

        Alt and ``[`` is the start of a sequence too.  Anything longer was none
        that a key sends, and is dropped.
        """
        held, self.held = self.held, ""
        if len(held) != 2:
            return []
        return [events.Key(f"alt+{key_name(held[1])}", None)]

    def _parse(self, text: str) -> list[Message]:
        return [
            event for match in _TOKEN.finditer(text) for event in self._events(match)
        ]

    def _events(self, match: re.Match) -> Iterator[Message]:
        if match["mouse"]:
            yield from self._mouse(match["mouse"], pressed=match["state"] == "M")
        elif match["end"]:
            yield from self._sequence(match["args"], match["more"], match["end"])
        elif match["ss3"]:
            if name := _BY_LETTER.get(match["ss3"]):
                yield events.Key(name, None)
        elif character := match["alt"]:
            name = key_name(character)
            if character.isupper():
                name = f"shift+{name.lower()}"
            yield events.Key(f"alt+{name}", None)
        elif character := match["char"]:
            yield events.Key(key_name(character), character)

    def _sequence(self, args: str, more: str, end: str) -> Iterator[Message]:
        if end == "y" and more == "$":
            # The one mode that the driver asks for; 0 is "never heard of it".
            if args.startswith("?2026;") and args != "?2026;0":
                yield messages.TerminalSupportsSynchronizedOutput()
            return
        if more or args[:1] in ("<", "=", ">", "?"):
            return
        if end == "t":
            # A new size in cells, and in pixels, where the link knows better.
            kind, *size = (part.partition(":")[0] for part in args.split(";"))
            if kind == "48" and len(size) == 4 and all(map(str.isdecimal, size)):
                cells = Size(int(size[1]), int(size[0]))
                yield events.Resize(cells, cells)
            return
        if not args and end in "IO":
            yield events.AppFocus() if end == "I" else events.AppBlur()
            return
        if end == "Z":
            yield events.Key("shift+tab", None)
            return
        number, modifiers = _numbers(args)
        if end == "u":
            yield from self._kitty_key(number, modifiers)
            return
        name = _BY_NUMBER.get(number) if end == "~" else _BY_LETTER.get(end)
        if name:
            yield events.Key(_modified(name, modifiers), None)

    def _kitty_key(self, number: int, modifiers: int) -> Iterator[Message]:
        if text := _PAD_TEXT.get(number):
            # Shift, caps lock and num lock do not change what it types.
            plain = not (modifiers - 1) & 0b111110
            yield events.Key(
                key_name(text) if plain else _modified(key_name(text), modifiers),
                text if plain else None,
            )
        elif name := _PAD_KEYS.get(number):
            yield events.Key(_modified(name, modifiers), None)
        elif 0 < number <= 0x10FFFF and number not in _PRIVATE_USE:
            yield events.Key(_modified(key_name(chr(number)), modifiers), None)

    def _mouse(self, args: str, *, pressed: bool) -> Iterator[Message]:
        code, column, row = map(int, args.split(";"))
        x, y = column - 1.0, row - 1.0
        if x < 0 or y < 0:  # Ghostty, for a drag that leaves the window
            return
        if self.cell is not None:
            x, y = x / self.cell[0], y / self.cell[1]
        last_x, last_y = self._mouse_at
        self._mouse_at = x, y
        kind: type[events.MouseEvent]
        button = 0
        if code & 64:
            kind = _SCROLLS[code & 3]
        else:
            button = (code + 1) & 3  # 0 is none
            if code & 32 or not button:
                kind = events.MouseMove
            else:
                kind = events.MouseDown if pressed else events.MouseUp
        yield kind(
            widget=None,
            x=x,
            y=y,
            delta_x=int(x) - int(last_x),
            delta_y=int(y) - int(last_y),
            button=button,
            shift=bool(code & 4),
            meta=bool(code & 8),
            ctrl=bool(code & 16),
            screen_x=x,
            screen_y=y,
        )
