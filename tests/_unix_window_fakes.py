"""The synthetic Accessibility graph and frame fixture shared by window tests."""
from __future__ import annotations

import importlib.util
import pathlib
import zlib

REPO = pathlib.Path(__file__).resolve().parents[1]


SKILL = REPO / "skills" / "unix_computer_use"


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def png_bytes(width: int, height: int) -> bytes:
    """A real, whole PNG (stdlib only)."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
    rows = b"".join(b"\x00" + b"\x40\x80\xc0" * width for _ in range(height))
    header = width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


TIMEOUT = -25204


class FakeAX:
    """The ``_AX`` surface over a dict graph. Elements are string ids; ``("ref", id)`` is a retained reference as
    ``attr`` answers one. ``retained`` counts outstanding retains per element (the app element included)."""

    def __init__(self, nodes: dict, *, windows: list[str], focused: str | None = None, trusted: bool = True,
                 perform=None, on_set=None):
        self.nodes, self.windows, self.focused, self.trusted = nodes, list(windows), focused, trusted
        self.perform_rule = perform or (lambda el, action: 0)
        self.on_set = on_set or (lambda el, value: self.nodes[el].__setitem__("value", value))
        self.retained: dict[str, int] = {}
        self.performed: list[tuple[str, str]] = []
        self.sets: list[tuple[str, str]] = []
        self.timeouts: list[float] = []
        self.AXUIElementGetWindow = object()  # the private symbol is present unless a test removes it

    # process-level
    def AXIsProcessTrusted(self):
        return self.trusted

    def AXUIElementCreateApplication(self, pid):
        self.retained["app"] = self.retained.get("app", 0) + 1
        return "app"

    def set_timeout(self, elem, seconds):
        self.timeouts.append(seconds)

    # Ordinary AppKit applications need no opt-in. Cold Electron cases exercise the real method
    # at the ctypes boundary in test_unix_computer_use_ax_exposure.py.
    def request_manual_accessibility(self, app):
        return {"attribute": "AXManualAccessibility", "requested": True, "code": -25205,
                "status": "unsupported", "result": "AttributeUnsupported"}

    def CFRetain(self, ref):
        self.retained[ref] = self.retained.get(ref, 0) + 1
        return ref

    def CFRelease(self, ref):
        assert self.retained.get(ref, 0) > 0, f"release of {ref!r} without a retain"
        self.retained[ref] -= 1

    # element reads
    def _vals(self, el, names):
        node = self.nodes.get(el)
        if node is None:
            return -25202, []
        if node.get("busy"):
            return TIMEOUT, []
        out = []
        for name in names:
            key = {"AXRole": "role", "AXSubrole": "subrole", "AXTitle": "title", "AXDescription": "description",
                   "AXValue": "value", "AXPosition": "pos", "AXSize": "size", "AXEnabled": "enabled",
                   "AXFocused": "focused", "AXIdentifier": "identifier", "AXURL": "url", "AXSelected": "selected"}[name]
            if key in node.get("unread", ()):
                out.append(("axerror", -25200))
            else:
                out.append(node.get(key))
        return 0, out

    def multi(self, el, names):
        return self._vals(el, names)

    def attr(self, el, name):
        if el == "app":
            if name in ("AXFocusedWindow", "AXMainWindow"):
                if self.focused and name == "AXFocusedWindow":
                    return ("ref", self.CFRetain(self.focused)), 0
                return None, -25212
            raise AssertionError(f"unexpected app attribute {name}")
        err, vals = self._vals(el, [name])
        if err == 0 and isinstance(vals[0], tuple) and vals[0][0] == "axerror":
            return None, vals[0][1]  # as the real ``attr``: a failed attribute is (None, its AXError)
        return (vals[0] if err == 0 else None), err

    def children(self, el, limit):
        kids = list(self.nodes[el].get("children", []))
        return 0, [self.CFRetain(k) for k in kids[:limit]], len(kids)

    def window_refs(self, app):
        return [self.CFRetain(w) for w in self.windows], 0

    def window_id(self, win):
        return self.nodes.get(win, {}).get("window_id") if self.AXUIElementGetWindow is not None else None

    # actions
    def action_names(self, el):
        return list(self.nodes[el].get("actions", [])), 0

    def settable(self, el, name):
        return self.nodes[el].get("settable", False), 0

    def perform(self, el, action):
        self.performed.append((el, action))
        code = self.perform_rule(el, action)
        if code == 0:
            after = self.nodes[el].get("after_press")
            if after == "gone":
                del self.nodes[el]
            elif isinstance(after, dict):
                self.nodes[el].update(after)
        return code

    def set_string(self, el, name, value):
        self.sets.append((el, value))
        code = self.perform_rule(el, "set_value")
        if code in (0, TIMEOUT):
            self.on_set(el, value)
        return code

    def balanced(self) -> bool:
        return all(count == 0 for count in self.retained.values())


def deck() -> dict:
    """A Keynote-like window: a toolbar with two Play buttons, a text field, a disabled button, a checkbox."""
    return {
        "win": {"role": "AXWindow", "title": "Deck.key", "window_id": 39, "children": ["bar", "field", "web"], "pos": (0, 0), "size": (800, 600)},
        "bar": {"role": "AXToolbar", "children": ["play", "play2", "stop", "share"]},
        "play": {"role": "AXButton", "title": "Play", "identifier": "toolbar.play", "actions": ["AXPress", "AXShowMenu"], "enabled": True, "pos": (10, 10), "size": (40, 20)},
        "play2": {"role": "AXButton", "description": "Play", "identifier": "toolbar.play.b", "actions": ["AXPress"], "enabled": True, "pos": (60, 10), "size": (40, 20)},
        "stop": {"role": "AXButton", "title": "Stop", "actions": ["AXPress"], "enabled": False},
        "share": {"role": "AXButton", "title": "Share", "actions": ["AXShowMenu"], "enabled": True},
        "field": {"role": "AXTextField", "title": "Presenter notes", "value": "old", "settable": True, "enabled": True, "focused": False},
        "web": {"role": "AXWebArea", "children": ["weblink"]},
        "weblink": {"role": "AXLink", "title": "Play", "actions": ["AXPress"]},
    }


LONG_LABEL = "N" + "e\u0301\u0302\U0001d11e" * 80 + " [label-end]"


LONG_BEFORE = "\u2192 " + "ab\u0301\U0001d11e" * 70 + " [before-end]"


LONG_TEXT = "set: " + "x\u0302\U0001d11e" * 100 + " [text-end]"


NORMALIZED = " [app-normalized-suffix]"


def long_field() -> dict:
    nodes = deck()
    nodes["field"].update(title=LONG_LABEL, value=LONG_BEFORE)
    return nodes
