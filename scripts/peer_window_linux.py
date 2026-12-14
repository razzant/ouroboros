"""Owner choice №9 in a real Linux window (``launcher_peer_linux``, GTK3 and WebKit2GTK 4.1, the AppImage's
backend): Home's Main, Velm's own Main and project in the same window, and back. The journey, the two installations
and the evidence are ``scripts/peer_window_pair.py``; this file is the window's native side.

``python -m scripts.peer_window_linux --evidence-dir DIR`` in a desktop or Xvfb session on a disposable runner
(``CI=true`` there, or ``--disposable-runner``) writes ``DIR/linux.json`` and the nine named pair frames: this GTK
window's own pixels after the visible document and GTK have had a paint turn. Under Xvfb this is this
pywebview backend on X11, not the built AppImage. X11 uses xdotool for presses and ImageMagick for window captures;
the GTK chooser must show its real Save
control. The narrow-window check also exercises Home and Panic. Exit status as in ``peer_window_pair``.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import pathlib
import platform
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scripts import peer_window_pair as pair  # noqa: E402

SCHEMA = pair.SCHEMA


def runner_refusal(system: str, environ: Mapping[str, str], disposable: bool) -> str:
    reason = pair.runner_refusal(system, environ, disposable, wanted="linux")
    if not reason and not (environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY")):
        return "This check opens a real GTK window: run it in a desktop or Xvfb session."
    return reason


class Evidence(pair.Evidence):
    witness = "linux"


def relative(widget: Any, parent: Any, x: int = 0, y: int = 0) -> tuple:
    point = tuple(widget.translate_coordinates(parent, x, y) or ())
    if len(point) == 3:  # some GI versions include a success flag
        return point[1:] if point[0] else ()
    return point


def capture_x11(path: pathlib.Path, xid: int, width: int, height: int) -> None:
    """Capture only this GTK window, outside GDK/Cairo; never use ImageMagick's -screen or root target."""
    import io

    from PIL import Image

    if xid <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("GTK did not give a valid X11 drawable and size")
    capture = subprocess.run(["import", "-display", os.environ["DISPLAY"], "-silent", "-window", hex(xid), "png:-"],
                             stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
    if capture.returncode:
        raise RuntimeError(f"X11 capture of {hex(xid)} failed ({capture.returncode}): "
                           f"{capture.stderr.decode(errors='replace').strip()[:180]}")
    png = capture.stdout
    with Image.open(io.BytesIO(png), formats=("PNG",)) as image:
        if image.size != (width, height):
            raise RuntimeError(f"X11 image size {image.size} does not match the GTK window {(width, height)}")
        image.verify()
    path.write_bytes(png)


class Linux:
    """The window's native side for ``pair.Journey``: GTK and WebKit are touched on the GLib main loop only."""

    START = {"gui": "gtk"}
    MIN_SIZE = (320, 360)  # the narrow-window check goes below the app's own minimum
    HOME_STAYS_LOCAL = False  # the Home address is caught when its load starts; its GET may already be sent

    def __init__(self, window: Any, evidence: pair.Evidence, work: pathlib.Path) -> None:
        self.window, self.evidence, self.work = window, evidence, work
        self.home_face: dict[str, Any] | None = None

    def main(self, fn: Callable[[], Any], timeout: float = 15.0) -> Any:
        from gi.repository import GLib

        box: dict = {}
        done = threading.Event()

        def run() -> bool:
            try:
                box["value"] = fn()
            except BaseException as exc:  # handed to the waiting worker
                box["error"] = exc
            finally:
                done.set()
            return False

        GLib.idle_add(run)
        if not done.wait(timeout):
            raise TimeoutError("the GLib main loop did not answer")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def host(self) -> Any:
        from ouroboros import launcher_peer_linux as linux

        return linux._HOSTS.get(id(self.window))

    def view(self, guest: bool) -> Any:
        if guest:
            return self.host().guest
        return self.window.gui.BrowserView.instances[self.window.uid].webview

    def js(self, guest: bool, expression: str, timeout: float = 10.0) -> str | None:
        box: dict = {}
        done = threading.Event()

        def complete(source: Any, task: Any, *_: Any) -> None:
            try:
                box["value"] = source.evaluate_javascript_finish(task).to_string()
            except Exception as exc:  # a failed script: the journey asks again or names it
                box["error"] = exc
            done.set()

        self.main(lambda: self.view(guest).evaluate_javascript(expression, -1, None, None, None, complete))
        if not done.wait(timeout):
            raise TimeoutError("a page script did not answer")
        if "error" in box:
            raise RuntimeError(f"a page script failed: {box['error']}")
        return box.get("value")

    def surface(self) -> dict:
        def read() -> dict:
            host = self.host()
            native = self.window.native
            guest = host.guest if host else None
            state = {"shown": bool(host and host.stack.get_visible_child() == host.page),
                     "home_visible": bool(self.view(False).get_mapped()),
                     "guest_visible": bool(guest is not None and guest.get_mapped()
                                           and guest.get_toplevel() == native and guest.get_allocated_height() > 1),
                     "status": host.status.get_text() if host and host.status.get_mapped() else ""}
            if self.home_face is not None:
                state["home_face"] = {"x11_point": self.home_face.get("x11_point"),
                                      "signals": list(self.home_face["signals"][-5:])}
            return state

        return self.main(read)

    def press(self, selector: str) -> None:
        if "[data-peer-home]" in selector:
            self._press_home(selector)
            return
        self._press(selector)

    def _press(self, selector: str) -> tuple[int, int] | None:
        point = json.loads(self.js(True, pair.CENTRE % json.dumps(selector)) or "null")
        if point is None:
            raise RuntimeError(f"{selector} is not reachable in the guest")

        def position() -> tuple[int, int, int] | None:
            from gi.repository import GdkX11

            guest, native = self.view(True), self.window.native
            if not guest.get_mapped() or guest.get_toplevel() != native:
                raise RuntimeError("the guest is not mapped in this window")
            surface = native.get_window()
            if not isinstance(surface, GdkX11.X11Window):
                return None
            zoom = guest.get_zoom_level()  # WebKit reports CSS pixels; GTK expects widget coordinates.
            coords = relative(guest, native, round(point[0] * zoom), round(point[1] * zoom))
            if len(coords) != 2:
                raise RuntimeError("GTK gave no pointer coordinates in this window")
            scale = native.get_scale_factor()
            return surface.get_xid(), coords[0] * scale, coords[1] * scale

        coords = self.main(position)
        if coords is not None:
            xid, x, y = coords
            subprocess.run(["xdotool", "mousemove", "--window", str(xid), str(x), str(y), "click", "1"],
                           check=True, timeout=5)
        else:  # Wayland has no XTest pointer; exercise the genuine control's handler and say so.
            self.js(True, f"setTimeout(() => document.querySelector({json.dumps(selector)})?.click(), 0)")
        self.evidence.facts.setdefault("guest_presses", []).append("X11 pointer click" if coords else "page click")
        return coords[1:] if coords else None

    def _press_home(self, selector: str) -> None:
        from ouroboros.launcher_peer import is_home

        facts: dict[str, Any] = {"signals": []}
        self.home_face = self.evidence.facts["linux_home_face"] = facts
        self.evidence.facts["home_navigation_requests"] = 0
        self._after_paint()

        def observe() -> tuple[Any, list[int]]:
            host = self.host()
            guest, visit, webkit = host.guest, host.visit, host.webkit

            def uri_marker(view):
                return is_home(view.get_uri(), visit)

            def changed(view, event):
                facts["signals"].append((event.value_nick, uri_marker(view)))

            def policy(_view, decision, kind):
                if kind == webkit.PolicyDecisionType.NAVIGATION_ACTION:
                    action = decision.get_navigation_action()
                    request = action.get_request()
                    marker, get, redirect = (is_home(request.get_uri(), visit), request.get_http_method() == "GET",
                                             action.is_redirect())
                    facts["signals"].append(("navigation", marker, get, redirect))
                    if marker and get and not redirect:
                        self.evidence.facts["home_navigation_requests"] += 1
                return False

            # Passive, after the application's handler: it cannot see a decision already handled there.
            return guest, [guest.connect("decide-policy", policy), guest.connect("load-changed", changed),
                           guest.connect("notify::uri", lambda view, _: facts["signals"].append(("uri", uri_marker(view))))]

        guest, handlers = self.main(observe)
        try:
            facts["x11_point"] = self._press(selector)
            deadline = time.monotonic() + 1.5
            # Observe without sending another gesture, even if none of those native signals arrived.
            while self.surface()["shown"] and time.monotonic() < deadline:
                time.sleep(0.05)
            print(f"GTK Home face: {json.dumps(facts)}", flush=True)
        finally:
            self.main(lambda: [guest.disconnect(handler) for handler in handlers])

    def strip(self, name: str) -> None:
        self.main(lambda: getattr(self.host(), f"{name}_button").clicked())

    def facts(self) -> dict:
        import webview

        def read() -> dict:
            from gi.repository import Gtk, WebKit2

            return {"linux": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
                    "pywebview": importlib.metadata.version("pywebview"), "renderer": str(webview.guilib.renderer),
                    "gtk": f"{Gtk.get_major_version()}.{Gtk.get_minor_version()}.{Gtk.get_micro_version()}",
                    "webkitgtk": f"{WebKit2.get_major_version()}.{WebKit2.get_minor_version()}."
                                 f"{WebKit2.get_micro_version()}",
                    "display": "wayland" if os.environ.get("WAYLAND_DISPLAY") else "x11",
                    "gdk_backend": os.environ.get("GDK_BACKEND", "")}

        return self.main(read)

    def _after_paint(self) -> None:
        from gi.repository import Gdk

        native = self.window.native
        painted = threading.Event()

        def request():
            clock = native.get_frame_clock()
            if not native.get_mapped() or clock is None:
                raise RuntimeError("GTK did not map the host window with a frame clock")
            handler = clock.connect("after-paint", lambda *_: painted.set())
            native.queue_draw()
            clock.request_phase(Gdk.FrameClockPhase.AFTER_PAINT)
            return clock, handler

        clock, handler = self.main(request)
        try:
            if not painted.wait(5):
                raise TimeoutError("the GTK host did not finish painting")
        finally:
            self.main(lambda: clock.disconnect(handler))

    def shot(self, path: pathlib.Path) -> None:
        """PATH: just the native host window after GTK paints; the journey observes document readiness."""
        native = self.window.native
        self._after_paint()

        def capture_target() -> tuple[int, int, int] | None:
            from gi.repository import Gdk, GdkX11

            surface = native.get_window()
            if not native.get_mapped() or surface is None:
                raise RuntimeError("GTK did not map the window to capture")
            if isinstance(surface, GdkX11.X11Window):
                scale = surface.get_scale_factor()
                surface.get_display().sync()
                return surface.get_xid(), surface.get_width() * scale, surface.get_height() * scale

            image = Gdk.pixbuf_get_from_window(surface, 0, 0, surface.get_width(), surface.get_height())
            if image is None:
                raise RuntimeError("GTK gave no pixels for this window")
            image.savev(str(path), "png", [], [])
            return None

        target = self.main(capture_target)
        if target is not None:
            capture_x11(path, *target)

    # -- what only this window has ------------------------------------------------------------------------------
    def extras(self, journey: pair.Journey) -> None:
        native = self.window.native
        self.main(lambda: native.resize(360, 540))
        width = journey.settle(lambda: self.main(native.get_allocated_width), lambda value: value <= 380, 10)

        def measure() -> dict:
            host, room = self.host(), native.get_allocated_width()
            places = {}
            for name in ("home", "panic"):
                button = getattr(host, f"{name}_button")
                point = relative(button, native)
                x = point[0] if point else -1
                places[name] = {"inside": button.get_mapped() and x >= 0
                                and x + button.get_allocated_width() <= room, "x": x,
                                "width": button.get_allocated_width()}
            return {"window": room, **places}

        seen = self.main(measure)
        self.main(lambda: native.resize(1100, 760))
        journey.settle(lambda: self.main(native.get_allocated_width), lambda value: value >= 1000, 10)
        journey.check("Home and Panic stay inside a narrow window", width <= 380 and seen["home"]["inside"]
                      and seen["panic"]["inside"], seen)

    def download(self, journey: pair.Journey, folder: pathlib.Path) -> None:
        from gi.repository import Gtk

        def chooser() -> Any:
            return next((window for window in Gtk.Window.list_toplevels()
                         if isinstance(window, Gtk.FileChooserDialog) and window.get_mapped()
                         and window.get_transient_for() == self.window.native
                         and window.get_action() == Gtk.FileChooserAction.SAVE), None)

        journey.press("#files-download")
        dialog = journey.wait("GTK's shown Save chooser owned by this window", lambda: self.main(chooser), timeout=15)
        suggested = self.main(dialog.get_current_name)
        journey.require("GTK suggests the file name before writing", suggested == pair.FILE_NAME
                        and not any(folder.iterdir()), suggested)
        self.main(lambda: dialog.set_current_folder(str(folder)))
        journey.wait("GTK's chosen file in the fresh folder", lambda: self.main(dialog.get_filename),
                     lambda path: bool(path) and pathlib.Path(path) == folder / pair.FILE_NAME, 10)

        def accept() -> None:
            button = dialog.get_widget_for_response(Gtk.ResponseType.ACCEPT)
            if button is None or not (button.get_mapped() and button.get_sensitive()):
                raise RuntimeError("GTK did not show an enabled Save button")
            button.clicked()

        self.main(accept)


def main(argv: list[str] | None = None) -> int:
    return pair.main(argv, __doc__ or "", Linux, Evidence, runner_refusal)


if __name__ == "__main__":
    raise SystemExit(main())
