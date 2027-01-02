"""What a terminal sends for keys and the mouse, and the events it becomes."""

from __future__ import annotations

import pytest
from textual import events, messages

from cellier.gui.terminal._keys import InputParser


def _keys(text: str) -> list[tuple[str, str | None]]:
    found = InputParser().feed(text)
    assert all(isinstance(event, events.Key) for event in found)
    return [(event.key, event.character) for event in found]


@pytest.mark.parametrize(
    ("sent", "key", "character"),
    [
        ("a", "a", "a"),
        ("A", "A", "A"),
        ("7", "7", "7"),
        ("\xe9", "\xe9", "\xe9"),
        ("-", "minus", "-"),
        ("+", "plus", "+"),
        (".", "full_stop", "."),
        ("/", "slash", "/"),
        (" ", "space", " "),
        ("\r", "enter", "\r"),
        ("\t", "tab", "\t"),
        ("\x7f", "backspace", "\x7f"),
        ("\x1b", "escape", "\x1b"),
        ("\x03", "ctrl+c", "\x03"),
        ("\x0c", "ctrl+l", "\x0c"),
        # As Kitty's protocol has them.
        ("\x1b[27u", "escape", None),
        ("\x1b[99;5u", "ctrl+c", None),
        ("\x1b[97;6u", "ctrl+shift+a", None),
        ("\x1b[13;2u", "shift+enter", None),
        ("\x1b[99;69u", "ctrl+c", None),  # with caps lock
        # The number pad types, also with num lock on.
        ("\x1b[57401u", "2", "2"),
        ("\x1b[57401;129u", "2", "2"),
        ("\x1b[57409;129u", "full_stop", "."),
        ("\x1b[57412;129u", "minus", "-"),
        ("\x1b[57414u", "enter", None),
        ("\x1b[57419u", "up", None),
        # Arrows and their neighbours, in the ways of different terminals.
        ("\x1b[A", "up", None),
        ("\x1bOB", "down", None),
        ("\x1b[1;2C", "shift+right", None),
        ("\x1b[1;2D", "shift+left", None),
        ("\x1b[1;2:1D", "shift+left", None),
        ("\x1b[H", "home", None),
        ("\x1b[4~", "end", None),
        ("\x1b[3~", "delete", None),
        ("\x1b[3;5~", "ctrl+delete", None),
        ("\x1b[Z", "shift+tab", None),
        ("\x1b[15~", "f5", None),
        ("\x1ba", "alt+a", None),
        ("\x1bA", "alt+shift+a", None),
    ],
)
def test_a_key(sent, key, character):
    assert _keys(sent) == [(key, character)]


def test_keys_that_arrive_together():
    sent = "0.2\x1b[D\x1b[27u\x1b\x1b[Cq"
    names = [key for key, _ in _keys(sent)]
    assert names == ["0", "full_stop", "2", "left", "escape", "escape", "right", "q"]


@pytest.mark.parametrize(
    "sent",
    [
        "\x1b[?62;22c",
        "\x1b[?1016;2$y",
        "\x1b[?2026;0$y",
        "\x1b[6;20;10t",
        "\x1b[48;1;2t",
        "\x1b[99999999999u",
        "\x1b[57441;2u",  # shift alone, which Kitty can report
        "\x1b[200~",
        "\x1b]10;rgb:ffff/ffff/ffff\x1b\\",
        "\x1b]11;rgb:1010/1010/1818\x07",
        "\x1bP>|ghostty 1.4.0\x1b\\",
        "\x1b_Gi=3;OK\x1b\\",
    ],
)
def test_what_is_no_key_is_not_typed(sent):
    """Answers that come late, for instance."""
    assert _keys(sent + "q") == [("q", "q")]


@pytest.mark.parametrize(
    "sent", ["\x1b[1;2C", "\x1bOC", "\x1b[<35;12;7M", "\x1b]10;rgb:1/2/3\x1b\\"]
)
def test_a_sequence_in_two_pieces(sent):
    whole = [repr(event) for event in InputParser().feed(sent)]
    # An escape alone is not waited for: `AnswerFilter` has done that.
    for cut in range(2, len(sent)):
        parser = InputParser()
        found = [*parser.feed(sent[:cut]), *parser.feed(sent[cut:])]
        assert [repr(event) for event in found] == whole
        assert parser.held == ""


def test_a_start_without_a_rest():
    parser = InputParser()
    assert parser.feed("\x1b[") == []
    (event,) = parser.release()
    assert event.key == "alt+left_square_bracket"
    assert parser.feed("\x1b[1;") == []
    assert parser.release() == []
    (event,) = parser.feed("q")
    assert event.key == "q"


def _mouse(event) -> tuple:
    held = "".join(name for name in ("shift", "meta", "ctrl") if getattr(event, name))
    return type(event), event.x, event.y, event.button, held


@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        ("\x1b[<0;5;3M", (events.MouseDown, 4, 2, 1, "")),
        ("\x1b[<0;5;3m", (events.MouseUp, 4, 2, 1, "")),
        ("\x1b[<2;5;3M", (events.MouseDown, 4, 2, 3, "")),
        ("\x1b[<1;5;3M", (events.MouseDown, 4, 2, 2, "")),
        ("\x1b[<32;5;3M", (events.MouseMove, 4, 2, 1, "")),
        ("\x1b[<35;5;3M", (events.MouseMove, 4, 2, 0, "")),
        ("\x1b[<4;5;3M", (events.MouseDown, 4, 2, 1, "shift")),
        ("\x1b[<8;5;3M", (events.MouseDown, 4, 2, 1, "meta")),
        ("\x1b[<48;5;3M", (events.MouseMove, 4, 2, 1, "ctrl")),
        ("\x1b[<64;5;3M", (events.MouseScrollUp, 4, 2, 0, "")),
        ("\x1b[<65;5;3M", (events.MouseScrollDown, 4, 2, 0, "")),
        ("\x1b[<66;5;3M", (events.MouseScrollLeft, 4, 2, 0, "")),
        ("\x1b[<67;5;3M", (events.MouseScrollRight, 4, 2, 0, "")),
    ],
)
def test_the_mouse(sent, expected):
    (event,) = InputParser().feed(sent)
    assert _mouse(event) == expected


def test_the_mouse_in_pixels():
    parser = InputParser()
    parser.cell = 10, 20
    first, second = parser.feed("\x1b[<35;26;31M\x1b[<35;46;11M")
    assert (first.pointer_x, first.pointer_y) == (2.5, 1.5)
    assert (first.pointer_screen_x, first.pointer_screen_y) == (2.5, 1.5)
    assert (second.pointer_x, second.pointer_y) == (4.5, 0.5)
    assert (second.delta_x, second.delta_y) == (2, -1)
    assert parser.feed("\x1b[<32;-3;11M") == []


def test_what_the_terminal_tells_by_itself():
    found = InputParser().feed("\x1b[I\x1b[O\x1b[?2026;2$y\x1b[48;24;80;480;800t")
    assert [type(event) for event in found] == [
        events.AppFocus,
        events.AppBlur,
        messages.TerminalSupportsSynchronizedOutput,
        events.Resize,
    ]
    assert found[-1].size == (80, 24)
