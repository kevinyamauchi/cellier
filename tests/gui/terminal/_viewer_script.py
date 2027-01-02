"""The program that `test_run_terminal.py` runs: a small image in a viewer."""

import asyncio
import faulthandler
import gc
import os
import signal
import sys
import time
import weakref

import numpy as np

from cellier.convenience import Layout, Viewer, axis_values_from_viewer, run_terminal
from cellier.convenience.gui import build_canvas_widget
from cellier.data.image import ImageMemoryStore
from cellier.gui.terminal._loop import viewer_loop
from cellier.scene.dims import spatial_axes
from cellier.visuals import InMemoryImageSingleAppearance

mode = sys.argv[1] if len(sys.argv) > 1 else ""
viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="terminal")
data = np.random.default_rng(0).random((32, 48, 64), np.float32)
store = ImageMemoryStore(data=data, name="noise")
viewer.controller.add_data_store(store)
viewer.add_image(
    store, single=InMemoryImageSingleAppearance(color_map="viridis", clim=(0.0, 1.0))
)
center = build_canvas_widget(viewer, axis_values_from_viewer(viewer))
layout = Layout.single(object() if mode == "fails" else center)


def position():
    return viewer.scene.dims.selection.slice_indices[0]


def tell_state(*_):
    """What the canvas is waiting for, for a test that waits in vain."""
    state = vars(center.canvas_view.widget).items()
    print({k: v for k, v in state if k != "_frame"}, file=state_file, flush=True)


if "CELLIER_TEST_STATE" in os.environ:
    state_file = open(os.environ["CELLIER_TEST_STATE"], "w")
    signal.signal(signal.SIGUSR2, tell_state)
    # The stacks come first, and also if Python itself is stuck.
    faulthandler.register(signal.SIGUSR2, file=state_file, chain=True)


def ready():
    if mode == "prints":
        print("printed while open")


if mode in ("message", "raises", "raises, renamed"):
    import cellier.gui.terminal._app as app_module

    class ActingApp(app_module.ViewerApp):
        # The test presses it once the picture is there.
        BINDINGS = [("m", "message", "Message")]  # noqa: RUF012

        def on_mount(self):
            if mode != "message":
                self.set_timer(2.0, self.act)

        def act(self):
            raise ValueError("from a timer")

        def action_message(self):
            self.notify("a message", timeout=2.0)

    if mode == "raises, renamed":
        # As if Textual called its private method something else.
        del app_module.ViewerApp._handle_exception
    app_module.ViewerApp = ActingApp

print(f"PID {os.getpid()}", flush=True)
try:
    run_terminal(viewer, layout, on_ready=ready)
except KeyboardInterrupt:
    print("INTERRUPTED")
print(f"CLOSED z={position():g} axes={viewer.scene.dims.selection.displayed_axes}")
if mode == "twice":
    viewer.controller.update_slice_indices(viewer.scene.id, {0: 3.0})
    run_terminal(viewer, layout)
    print(f"CLOSED AGAIN z={position():g}")
if mode == "freed":
    watched = {
        "viewer": weakref.ref(viewer),
        "controller": weakref.ref(viewer.controller),
        "canvas view": weakref.ref(center.canvas_view),
        "canvas": weakref.ref(center.canvas_view.widget),
        "dims panel": weakref.ref(center),
        "store": weakref.ref(store),
    }
    viewer.controller.close()
    del viewer, center, layout, store

    def alive() -> list[str]:
        gc.collect()
        return [name for name, ref in watched.items() if ref() is not None]

    # Closing cancels what waits, and asyncio keeps that until its loop runs
    # again, as it does for the next viewer.
    end = time.monotonic() + 5
    while alive() and time.monotonic() < end:
        viewer_loop().run_until_complete(asyncio.sleep(0.1))
    print("ALIVE", alive())
