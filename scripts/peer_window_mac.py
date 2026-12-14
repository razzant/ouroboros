"""Owner choice №9 in a real macOS window (``launcher_peer_mac``, AppKit and WKWebView): Home's Main, Velm's own
Main and project in the same window, and back. The journey, the two installations and the evidence are
``scripts/peer_window_pair.py``; this file is the window's native side.

``python -m scripts.peer_window_mac --evidence-dir DIR`` on a disposable macOS runner (``CI=true`` there, or
``--disposable-runner``) writes ``DIR/mac.json`` and the nine named pair frames: this window alone,
drawn from its own views (AppKit's cached drawing with each shown WKWebView's snapshot in its place); nothing reads
the screen or another window. Besides the shared journey it checks the strip in the title-bar band and one download
from Velm's Files through its modeless Save panel. Exit status as in ``peer_window_pair``.
"""
from __future__ import annotations

import functools
import importlib.metadata
import json
import logging
import pathlib
import platform
import sys
import threading
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scripts import peer_window_pair as pair  # noqa: E402

SCHEMA = pair.SCHEMA
PANIC_TITLE = "Panic · This computer"
runner_refusal = functools.partial(pair.runner_refusal, wanted="darwin")


class Evidence(pair.Evidence):
    witness = "mac"


def post_click(view: Any, point: tuple[float, float] | None = None) -> None:
    """A left click posted to VIEW's window at POINT (VIEW's coordinates, its centre by default), dispatched by AppKit
    as a person's click: hit-tested from the window down, so whatever covers that place takes it. Main thread."""
    import AppKit
    import Foundation

    if point is None:
        bounds = view.bounds()
        point = (bounds.origin.x + bounds.size.width / 2, bounds.origin.y + bounds.size.height / 2)
    where = view.convertPoint_toView_(point, None)
    now = Foundation.NSProcessInfo.processInfo().systemUptime()
    app = AppKit.NSApplication.sharedApplication()
    event = getattr(AppKit.NSEvent, "mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_"
                                    "eventNumber_clickCount_pressure_")
    for kind, pressure in ((AppKit.NSEventTypeLeftMouseDown, 1.0), (AppKit.NSEventTypeLeftMouseUp, 0.0)):
        app.postEvent_atStart_(event(kind, where, 0, now, view.window().windowNumber(), None, 0, 1, pressure), False)


class Mac:
    """The window's native side for ``pair.Journey``; AppKit and WebKit are touched on the main thread only."""

    START: dict = {}
    HOME_STAYS_LOCAL = True  # the guest's Home address is decided in its navigation policy, before any request

    def __init__(self, window: Any, evidence: pair.Evidence, work: pathlib.Path) -> None:
        from ouroboros.launcher_window_chrome import WindowChrome

        self.window, self.evidence, self.work = window, evidence, work
        WindowChrome().attach(window)  # the launcher's own title bar, which the strip stands in

    def main(self, fn: Callable[[], Any], timeout: float = 15.0) -> Any:
        from PyObjCTools import AppHelper

        box: dict = {}
        done = threading.Event()

        def run() -> None:
            try:
                box["value"] = fn()
            except BaseException as exc:  # handed to the waiting worker
                box["error"] = exc
            finally:
                done.set()

        AppHelper.callAfter(run)
        if not done.wait(timeout):
            raise TimeoutError("the main thread did not answer")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def host(self) -> Any:
        from ouroboros import launcher_peer_mac as mac

        return mac._hosts[self.window.uid]

    def view(self, guest: bool) -> Any:
        if guest:
            return self.host()._guest.view
        from webview.platforms.cocoa import BrowserView

        return BrowserView.instances[self.window.uid].webview

    def js(self, guest: bool, expression: str, timeout: float = 10.0) -> str | None:
        box: dict = {}
        done = threading.Event()

        def answered(result: Any, error: Any) -> None:
            box["result"], box["error"] = result, error
            done.set()

        def start() -> None:
            import WebKit

            self.view(guest).callAsyncJavaScript_arguments_inFrame_inContentWorld_completionHandler_(
                f"return {expression};", {}, None, WebKit.WKContentWorld.pageWorld(), answered)

        self.main(start)
        if not done.wait(timeout):
            raise TimeoutError("a page script did not answer")
        if box["error"] is not None:
            raise RuntimeError(f"a page script failed: {box['error']}")
        return None if box["result"] is None else str(box["result"])

    def surface(self) -> dict:
        def read() -> dict:
            from ouroboros.launcher_peer_mac import _hosts
            from webview.platforms.cocoa import BrowserView

            host = _hosts.get(self.window.uid)
            browser = BrowserView.instances[self.window.uid]
            status = host._widgets.get("status") if host else None
            guest = host._guest if host else None

            def visible(view: Any) -> bool:
                return bool(view is not None and view.window() == browser.window and browser.window.isVisible()
                            and not view.isHiddenOrHasHiddenAncestor() and view.bounds().size.height > 0)

            view = {"shown": bool(host and host._shown), "home_visible": visible(browser.webview),
                    "guest_visible": visible(guest.view if guest else None),
                    "status": str(status.stringValue()) if status is not None and not status.isHidden() else ""}
            if self.evidence.step == "unreachable":
                view["cold_open"] = (dict(fenced=guest.ready, navigation=guest.navigation is not None,
                                          loading=guest.loading, presented=guest.presented) if guest else None)
            return view

        view = self.main(read)
        if "cold_open" in view:
            stages = self.evidence.facts.setdefault("mac_cold_open", [])
            if len(stages) < 12 and (not stages or stages[-1] != view):
                stages.append(view)
                print("macOS cold open: " + json.dumps(view), flush=True)
        return view

    def key_window(self) -> bool:
        return bool(self.main(lambda: self.host()._browser.window.isKeyWindow()))

    def press(self, selector: str) -> None:
        """A person's click on SELECTOR in the guest, posted through AppKit when this window is key; the page's own
        click otherwise (said in the facts)."""
        box = json.loads(self.js(True, pair.CENTRE % json.dumps(selector)) or "null")
        if box is None:
            raise RuntimeError(f"{selector} is not in the guest")
        if self.key_window():
            def click() -> None:
                view = self.host()._guest.view
                post_click(view, (box[0], box[1] if view.isFlipped() else view.bounds().size.height - box[1]))

            self.main(click)
            how = "posted click"
        else:
            if self.js(True, f"(() => {{ const e = document.querySelector({json.dumps(selector)}); "
                            "if (!e || e.disabled) return 'missing'; setTimeout(() => e.click(), 0); "
                            "return 'pressed'; })()") != "pressed":
                raise RuntimeError(f"{selector} did not accept a click in the guest")
            how = "page click"
        self.evidence.facts.setdefault("guest_presses", []).append(how)

    def strip(self, name: str) -> None:
        self.main(lambda: self.host()._widgets[name].performClick_(None))

    def facts(self) -> dict:
        def read() -> dict:
            import AppKit
            import objc
            import WebKit
            import webview
            from webview.platforms.cocoa import BrowserView

            native = BrowserView.instances[self.window.uid].window
            AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            native.makeKeyAndOrderFront_(None)
            return {"macos": platform.mac_ver()[0], "machine": platform.machine(),
                    "python": platform.python_version(), "pyobjc": objc.__version__,
                    "pywebview": importlib.metadata.version("pywebview"), "renderer": str(webview.guilib.renderer),
                    "identifier_stores": hasattr(WebKit.WKWebsiteDataStore, "dataStoreForIdentifier_"),
                    "integrated_title_bar": bool(int(native.styleMask()) & (1 << 15))
                    and bool(native.titlebarAppearsTransparent())}

        return self.main(read)

    def shot(self, path: pathlib.Path) -> None:
        """PATH: the window's own drawing, each shown WKWebView's snapshot laid in its place."""
        box: dict = {}
        done = threading.Event()

        def start() -> None:
            import AppKit
            import WebKit
            from webview.platforms.cocoa import BrowserView

            from ouroboros import launcher_peer_mac as mac

            browser = BrowserView.instances[self.window.uid]
            frame = browser.window.contentView().superview()
            bounds = frame.bounds()
            rep = frame.bitmapImageRepForCachingDisplayInRect_(bounds)
            frame.cacheDisplayInRect_toBitmapImageRep_(bounds, rep)
            host = mac._hosts.get(self.window.uid)
            views = [view for view in (browser.webview, host._guest.view if host and host._guest else None)
                     if view is not None and not view.isHiddenOrHasHiddenAncestor()]

            def draw(index: int, snapshot: Any = None, error: Any = None) -> None:
                try:
                    if index:
                        if snapshot is None:
                            raise RuntimeError(f"WebKit gave no snapshot: {error}")
                        web = views[index - 1]
                        place = web.convertRect_toView_(web.bounds(), frame)
                        y = place.origin.y
                        if frame.isFlipped():
                            y = bounds.size.height - y - place.size.height
                        context = AppKit.NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
                        AppKit.NSGraphicsContext.saveGraphicsState()
                        AppKit.NSGraphicsContext.setCurrentContext_(context)
                        snapshot.drawInRect_(((place.origin.x, y), (place.size.width, place.size.height)))
                        context.flushGraphics()
                        AppKit.NSGraphicsContext.restoreGraphicsState()
                    if index < len(views):
                        views[index].takeSnapshotWithConfiguration_completionHandler_(
                            WebKit.WKSnapshotConfiguration.alloc().init(),
                            lambda image, problem: draw(index + 1, image, problem))
                        return
                    box["png"] = bytes(rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {}))
                except Exception as exc:
                    box["error"] = f"{type(exc).__name__}: {exc}"
                done.set()

            draw(0)

        self.main(start)
        if not done.wait(20):
            raise TimeoutError("WebKit did not answer the snapshot")
        if "png" not in box:
            raise RuntimeError(box.get("error") or "no image")
        path.write_bytes(box["png"])

    # -- what only this window has ------------------------------------------------------------------------------
    def extras(self, journey: pair.Journey) -> None:
        strip = self.main(self._strip)
        self.evidence.facts["strip"] = strip
        self.evidence.facts["engine"]["guest_store_persistent"] = self.main(
            lambda: bool(self.view(True).configuration().websiteDataStore().isPersistent()))
        handlers = self.main(lambda: [bool(self.view(True).navigationDelegate().respondsToSelector_(name)) for name in (
            "webView:didFailProvisionalNavigation:withError:", "webView:didFailNavigation:withError:")])
        journey.check("WKWebView's installed delegate handles both navigation failure callbacks", all(handlers), handlers)
        journey.check("the strip names Velm and the address it opened", strip["name"] == "Velm"
                      and strip["origin"] == journey.pair.door.url, strip)
        journey.check("only Home and Panic are visible and enabled on a healthy visit",
                      strip["buttons"] == sorted(["Home", PANIC_TITLE]) and strip["home_panic_enabled"], strip["buttons"])
        journey.check("Open in browser and Try again stay hidden without an offer or a failure",
                      strip["conditional"] == {"Open in browser": True, "Try again": True}, strip["conditional"])
        band = strip["band"] if 28.0 <= strip["band"] <= 120.0 else 44.0
        top = strip["strip"][1] + strip["strip"][3]
        journey.check("the strip stands in the title-bar band", abs(top - strip["content_height"]) <= 1.0
                      and abs(strip["strip"][3] - band) <= 1.0, {"top": top, "height": strip["strip"][3], "band": band})
        lights = max((light[0] + light[2] for light in strip["lights"]), default=0.0)
        journey.check("the strip starts after the traffic lights", strip["home"][0] >= lights,
                      {"home": strip["home"], "lights_end": lights})
        journey.check("Home and Panic take a click under the title bar", strip["hit_home"]["control"]
                      and strip["hit_panic"]["control"], {"home": strip["hit_home"], "panic": strip["hit_panic"]})

    def _strip(self) -> dict:
        import AppKit

        host = self.host()
        native, widgets = host._browser.window, host._widgets
        frame = native.contentView().superview()

        def rect(view: Any) -> list[float]:
            place = view.convertRect_toView_(view.bounds(), None)
            return [round(float(value), 1) for value in (place.origin.x, place.origin.y, place.size.width,
                                                         place.size.height)]

        def hit(view: Any) -> dict:
            x, y, width, height = rect(view)
            target = frame.hitTest_((x + width / 2, y + height / 2))
            return {"view": type(target).__name__ if target is not None else None,
                    "control": bool(target is not None and (target == view or target.isDescendantOf_(view)))}

        def visible(view: Any) -> bool:
            bounds = view.bounds().size
            return (view.window() == native and native.isVisible() and not view.isHiddenOrHasHiddenAncestor()
                    and bounds.width > 0 and bounds.height > 0)

        row = widgets["strip"].subviews()[0]
        content, layout = native.contentView().frame(), native.contentLayoutRect()
        lights = [native.standardWindowButton_(kind) for kind in (AppKit.NSWindowCloseButton,
                                                                  AppKit.NSWindowMiniaturizeButton,
                                                                  AppKit.NSWindowZoomButton)]
        return {"name": str(widgets["name"].stringValue()), "origin": str(widgets["origin"].stringValue()),
                "buttons": sorted(str(view.title()) for view in row.subviews()
                                  if view.isKindOfClass_(AppKit.NSButton) and visible(view)),
                "home_panic_enabled": all(widgets[key].isEnabled() for key in ("home", "panic")),
                "conditional": {str(widgets[key].title()): bool(widgets[key].isHidden()) for key in ("browser", "again")},
                "strip": rect(widgets["strip"]), "home": rect(widgets["home"]), "panic": rect(widgets["panic"]),
                "content_height": float(content.size.height), "band": float(content.size.height - layout.size.height),
                "lights": [rect(light) for light in lights if light is not None and not light.isHidden()],
                "hit_home": hit(widgets["home"]), "hit_panic": hit(widgets["panic"])}

    def download(self, journey: pair.Journey, folder: pathlib.Path) -> None:
        import AppKit
        import Foundation
        from ouroboros.launcher_peer_mac import _NOT_SAVED, _SAVE_COLLISION

        host = self.main(self.host)
        folder = folder.resolve()
        diagnostics: dict[str, Any] = dict(save_action="not_sent", save_status="not_observed")
        captured: dict[str, Any] = {}
        ask = host._ask

        def configure(panel: Any, chosen: Callable[[bool], None], *, download: Any = None) -> None:
            if (download is None or not panel.isKindOfClass_(AppKit.NSSavePanel)
                    or panel.isKindOfClass_(AppKit.NSOpenPanel)):
                ask(panel, chosen, download=download)
                return
            del host._ask
            # AppKit's public contract permits setting directoryURL only before the panel begins.
            panel.setDirectoryURL_(Foundation.NSURL.fileURLWithPath_isDirectory_(str(folder), True))
            captured.update(panel=panel, download=download)
            ask(panel, chosen, download=download)  # leave AppKit's completion and the product callback untouched

        def disarm() -> None:
            if host._ask is configure:
                del host._ask

        def shown_panel() -> Any:
            found = captured.get("panel")
            return found if found is not None and found.isVisible() and found.isKeyWindow() else None

        self.main(lambda: setattr(host, "_ask", configure))
        try:
            journey.press("#files-download", trusted=True)
            found = journey.wait("the real AppKit Save panel after Files → Download",
                                 lambda: self.main(shown_panel), timeout=15)
        finally:
            self.main(disarm)

        def selection() -> tuple[str, str]:
            url = found.directoryURL() if shown_panel() == found else None
            return str(found.nameFieldStringValue()), str(url.path()) if url is not None and url.isFileURL() else ""

        chosen_name, selected = journey.wait(
            "the key Save panel shows the fresh destination folder", lambda: self.main(selection),
            lambda value: bool(value[1]) and pathlib.Path(value[1]).resolve() == folder, 10)
        journey.require("the AppKit Save panel offers the file name before writing",
                        chosen_name == pair.FILE_NAME and not any(folder.iterdir()), chosen_name == pair.FILE_NAME)

        def default_button() -> Any:
            cell = found.defaultButtonCell()
            button = cell.controlView() if cell is not None else None
            if button is not None and button.isKindOfClass_(AppKit.NSButton) and button.window() == found:
                return button
            return None

        def accept() -> None:
            if selection() != (pair.FILE_NAME, selected):
                raise RuntimeError("the key panel no longer offers the verified file and folder")
            button = default_button()
            if button is not None:
                if not button.isEnabled() or button.isHiddenOrHasHiddenAncestor():
                    raise RuntimeError("the panel's default button is not available")
                diagnostics["save_action"] = "panel_default_button"
                button.performClick_(None)
            else:
                # A service-backed panel need not expose an in-process NSButton. Dispatch to this window's
                # own responder chain; the app event queue did not demonstrate that Return reached it.
                diagnostics["save_action"] = "panel_window_return"
                now = Foundation.NSProcessInfo.processInfo().systemUptime()
                event = getattr(AppKit.NSEvent, "keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_"
                                                "characters_charactersIgnoringModifiers_isARepeat_keyCode_")
                found.sendEvent_(event(AppKit.NSEventTypeKeyDown, (0, 0), 0, now, found.windowNumber(), None,
                                       "\r", "\r", False, 36))

        def progress() -> dict:
            status = host._widgets["status"]
            words = str(status.stringValue()) if host._shown and not status.isHidden() else ""
            stage = {f"Saved {pair.FILE_NAME}.": "saved", _NOT_SAVED: "write_failed",
                     _SAVE_COLLISION: "collision"}.get(words, "other" if words else "not_observed")
            transfer = host._transfers.get(captured["download"])
            return dict(save_status=stage, save_panel_visible=bool(found.isVisible()),
                        save_panel_key=bool(found.isKeyWindow()),
                        save_chooser_pending=host._chooser is not None and host._chooser[0] == found,
                        save_transfer_pending=transfer is not None,
                        save_transfer_has_paths=transfer is not None and transfer.paths is not None)

        def observe_progress() -> str:
            diagnostics.update(self.main(progress), save_file_present=(folder / pair.FILE_NAME).is_file())
            return diagnostics["save_status"]

        def saved(state: str) -> bool:
            return (state == "saved" and diagnostics["save_file_present"] and not diagnostics["save_panel_visible"]
                    and not diagnostics["save_chooser_pending"] and not diagnostics["save_transfer_pending"])

        try:
            observe_progress()
            journey.require("the native Save choice is pending with no destination or file yet",
                            diagnostics["save_panel_visible"] and diagnostics["save_panel_key"]
                            and diagnostics["save_chooser_pending"] and diagnostics["save_transfer_pending"]
                            and not diagnostics["save_transfer_has_paths"] and not diagnostics["save_file_present"],
                            diagnostics)
            self.main(accept)
            status = journey.settle(observe_progress,
                                    lambda state: saved(state) or state in {"write_failed", "collision"}, 20)
        finally:
            print("macOS Save panel: " + json.dumps(diagnostics), flush=True)
        journey.require("the native strip confirms the chosen save", saved(status), diagnostics)
        # A modeless panel may have removed key status from our window. Later JS popups still need a native press.
        self.main(lambda: host._browser.window.makeKeyAndOrderFront_(None))


def main(argv: list[str] | None = None) -> int:
    # Preserve typed WebKit failures alongside native state, even when the root has no stream handler.
    logger = logging.getLogger("launcher.peer.mac")
    handler, previous = logging.StreamHandler(), logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        return pair.main(argv, __doc__ or "", Mac, Evidence, runner_refusal)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


if __name__ == "__main__":
    raise SystemExit(main())
