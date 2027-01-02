"""The terminal front end keeps to Textual's public names.

A private one may change in any release, and `pyproject.toml` allows new ones.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import re
from functools import cache
from pathlib import Path

import textual.driver
import textual.message_pump

import cellier.convenience._terminal_host as host
import cellier.gui.terminal as front_end

#: The one that `ViewerApp` overrides, and why is said there.
ALLOWED = {"_handle_exception"}


def _private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _modules() -> list:
    found = pkgutil.walk_packages(front_end.__path__, f"{front_end.__name__}.")
    return [host, *(importlib.import_module(each.name) for each in found)]


@cache
def _names(cls: type) -> frozenset[str]:
    """Private names that *cls* defines, or sets on itself."""
    found = {name for name in vars(cls) if _private(name)}
    source = inspect.getsource(cls)
    found |= set(re.findall(r"\bself\.(_[a-z]\w*)\b[^=\n(]*=[^=]", source))
    return frozenset(found)


def _below(cls: type) -> set[type]:
    return {cls}.union(*map(_below, cls.__subclasses__()))


def test_no_private_module_or_name_is_imported():
    for module in _modules():
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.Import):
                paths = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                paths = [f"{node.module}.{alias.name}" for alias in node.names]
            else:
                continue
            for path in paths:
                package, *rest = path.split(".")
                if package == "textual":
                    assert not any(map(_private, rest)), f"{module.__name__}: {path}"


def test_no_private_attribute_of_another_object_is_used():
    """Such as ``app._driver``.  `_dims_panel` and others use cellier's own."""
    textual_names = {
        name
        for base in (textual.message_pump.MessagePump, textual.driver.Driver)
        for cls in _below(base)
        if cls.__module__.startswith("textual.")
        for name in _names(cls)
    }
    of_textual = re.compile(r"(^|\.)(app|screen|widget|driver|console|root)$")
    for module in _modules():
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.Attribute) and node.attr in textual_names:
                owner = ast.unparse(node.value)
                assert not of_textual.search(owner), f"{owner}.{node.attr}"


def test_no_class_takes_a_private_name_of_its_textual_base():
    """On purpose, or by accident, which Textual would trip over."""
    _modules()
    checked = 0
    for base in (textual.message_pump.MessagePump, textual.driver.Driver):
        for cls in _below(base):
            if not cls.__module__.startswith("cellier."):
                continue
            checked += 1
            theirs = {
                name
                for above in cls.__mro__
                if above.__module__.startswith("textual.")
                for name in _names(above)
            }
            # Made by Textual and Python for every class.
            made = {name for name in vars(cls) if _private(name)} - set(
                re.findall(r"\b_\w+", inspect.getsource(cls))
            )
            clash = (_names(cls) - made) & theirs - ALLOWED
            assert not clash, f"{cls.__name__}: {clash}"
    assert checked > 10
