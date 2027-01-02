"""Textual's side of a terminal: input, modes and the writer thread."""

from __future__ import annotations

import asyncio
import os
import queue
import select
import termios
import threading
import tty as ttymod
from codecs import getincrementaldecoder
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from textual import events
from textual.driver import Driver
from textual.geometry import Size

from cellier.gui.terminal._canvas_widget import has_holes, skip_holes
from cellier.gui.terminal._keys import InputParser
from cellier.gui.terminal._kitty import ASK_CELL, AnswerFilter

if TYPE_CHECKING:
    from collections.abc import Callable

    from cellier.gui.terminal._app import ViewerApp
    from cellier.gui.terminal._link import TerminalLink

#: How long the input thread waits at a time, and how long a cut off sequence
#: may take to complete.
_WAIT_S = 0.1
#: Texts that wait for a slow terminal; then whoever writes waits too.
_MOST_WAITING = 30

# Another screen, no cursor, focus reports, unambiguous keys, no line wrap, and
# a report of each new size.
_START = "\x1b[?1049h\x1b[?25l\x1b[?1004h\x1b[>1u\x1b[?7l\x1b[?2048h"
# The keys before the screen: each screen has its own.
_STOP = "\x1b[?2048l\x1b[?7h\x1b[<u\x1b[?1049l\x1b[?25h\x1b[?1004l"
# Presses, moves, and both with numbers of any size.
_MOUSE = (1000, 1003, 1006)
_MOUSE_IN_PIXELS = 1016
# Whether the terminal can show all of a repaint at once.
_ASK_SYNCHRONIZED = "\x1b[?2026$p"


class TerminalDriver(Driver):
    """A Textual driver on a terminal of our choice.

    Textual's own reads the process's terminal and replaces its signal handlers,
    which at an IPython prompt are the prompt's.  Owning the input also gives a
    place to take out the answers to pictures.

    Only public names of Textual are used.
    """

    def __init__(
        self,
        app: ViewerApp,
        *,
        debug: bool = False,
        mouse: bool = True,
        size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(app, debug=debug, mouse=mouse, size=size)
        self.viewer_app = app
        app.terminal = self
        self.link: TerminalLink = app.link
        self.loop = asyncio.get_running_loop()
        #: Whether the mouse comes in pixels, and not in whole cells.
        self.mouse_in_pixels = False
        self.attrs_before: list[Any] | None = None
        self._stop_reading = threading.Event()
        self._reader: threading.Thread | None = None
        self._writer: threading.Thread | None = None
        self._texts: queue.Queue[str | None] = queue.Queue(_MOST_WAITING)
        # The window for which the terminal has told the size of a cell.
        self._window = self.link.window()

    # -- size --------------------------------------------------------------------

    def _post_size(self) -> None:
        rows, columns, *_ = self.link.size()
        size = Size(columns, rows)
        if size != self.viewer_app.size or self._reader is None:
            self.viewer_app.post_message(events.Resize(size, size))

    def check_size(self) -> None:
        """Tell the app when the terminal has another size than it thinks.

        No signal says so: that goes to the terminal's own process.  Some
        terminals report it, and then this comes second.
        """
        if (window := self.link.window()) != self._window:
            self._window = window
            self.write(ASK_CELL)  # its font may have another size now
        self._post_size()

    # -- output ------------------------------------------------------------------

    @property
    def is_writing(self) -> bool:
        """Whether `write` reaches the terminal."""
        return self._writer is not None and self._writer.is_alive()

    def write(self, data: str) -> None:
        """Write *data* in turn, from a thread of its own."""
        # Everything that Textual paints goes through here.
        if self.link.settings.layer == "above" and has_holes(data):
            self.viewer_app.painted_holes = True
            data = skip_holes(data)
        self._texts.put(data)

    def _write_texts(self) -> None:
        while (text := self._texts.get()) is not None:
            self.link.write(text)

    # -- start and end -----------------------------------------------------------

    def start_application_mode(self) -> None:
        """Take the terminal over."""
        self._writer = threading.Thread(
            target=self._write_texts, name="cellier-terminal-output", daemon=True
        )
        self._writer.start()
        self.attrs_before = termios.tcgetattr(self.link.fileno())
        self._post_size()
        self.set_modes()
        self._reader = threading.Thread(
            target=self._read_input, name="cellier-terminal-input", daemon=True
        )
        self._reader.start()
        self.write(_ASK_SYNCHRONIZED)

    def set_modes(self) -> None:
        """Put the terminal in the state that the app needs."""
        modes = termios.tcgetattr(self.link.fileno())
        # Every key arrives at once, as it is, and is not shown.
        modes[ttymod.LFLAG] &= ~(
            termios.ECHO | termios.ICANON | termios.IEXTEN | termios.ISIG
        )
        modes[ttymod.IFLAG] &= ~(
            termios.IXON | termios.IXOFF | termios.ICRNL | termios.INLCR | termios.IGNCR
        )
        modes[ttymod.CC][termios.VMIN] = 1
        termios.tcsetattr(self.link.fileno(), termios.TCSANOW, modes)
        self.write(_START)
        # In tmux the pixels would be those of the whole window.
        answers, layer = self.link.answers, self.link.settings.layer
        self.mouse_in_pixels = answers.mouse_in_pixels and layer != "cells"
        self._set_mouse(True)

    def _set_mouse(self, on: bool) -> None:
        modes = [*_MOUSE, _MOUSE_IN_PIXELS] if self.mouse_in_pixels else _MOUSE
        self.write("".join(f"\x1b[?{mode}{'h' if on else 'l'}" for mode in modes))

    def disable_input(self) -> None:
        """Take no more keys and no mouse.  Safe to call more than once."""
        if self._stop_reading.is_set():
            return
        self._set_mouse(False)
        self._stop_reading.set()
        if self._reader is not None:
            self._reader.join(timeout=1)
        # Mouse moves that were on their way would be typed at the shell.
        with suppress(termios.error):
            termios.tcflush(self.link.fileno(), termios.TCIFLUSH)

    def stop_application_mode(self) -> None:
        """Give the terminal back as it was."""
        self.disable_input()
        if self.attrs_before is not None:
            with suppress(termios.error):  # the terminal is gone
                termios.tcsetattr(
                    self.link.fileno(), termios.TCSANOW, self.attrs_before
                )
        self.write(_STOP)

    def close(self) -> None:
        """Write what is left, and end the writer thread."""
        if self.is_writing:
            self._texts.put(None)
            self._writer.join()

    # -- input -------------------------------------------------------------------

    def _call(self, callback: Callable[..., None], *args: Any) -> None:
        """Call *callback* on the loop, from the input thread."""
        with suppress(RuntimeError):  # the loop is closed
            self.loop.call_soon_threadsafe(callback, *args)

    def _read_input(self) -> None:
        file = self.link.fileno()
        answers = AnswerFilter(
            lambda number, message: self._call(self.link.on_answer, number, message),
            lambda width, height: self._call(self.viewer_app.on_cell, width, height),
        )
        parser = InputParser()
        decode = getincrementaldecoder("utf-8")("replace").decode
        while not self._stop_reading.is_set():
            found = []
            if select.select([file], [], [], _WAIT_S)[0]:
                try:
                    data = os.read(file, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    data = b""
                if not data:  # the terminal is gone
                    self.link.lost = True
                    self._call(self.viewer_app.on_lost)
                    return
                parser.cell = self.link.size()[2:] if self.mouse_in_pixels else None
                found = parser.feed(answers.feed(decode(data)))
            elif answers.held:
                found = parser.feed(answers.release())  # the Escape key, mostly
            elif parser.held:
                found = parser.release()
            for event in found:
                self.process_message(event)
