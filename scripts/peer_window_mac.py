"""Owner choice №9 in a real macOS window (``launcher_peer_mac``, AppKit and WKWebView): Home's Main, Velm's own
Main and project in the same window, and back. The journey, the two installations and the evidence are
``scripts/peer_window_pair.py``; this file is the window's native side.

``python -m scripts.peer_window_mac --evidence-dir DIR`` on a disposable macOS runner (``CI=true`` there, or
``--disposable-runner``) writes ``DIR/mac.json`` and the nine named pair frames: this window alone,
drawn from its own views (AppKit's cached drawing with each shown WKWebView's snapshot in its place); nothing reads
the screen or another window. Besides the shared journey it checks the strip in the title-bar band and one download
from Velm's Files through its modeless Save panel. Exit status as in ``peer_window_pair``.

By default the witness attempts positive Save with the verified pending panel's public ``ok:`` action. On hosted
macOS 26 (QA5/QA6) this raised; the cause is not established. The run fails, naming the exception and panel classes.
``--cancel-on-home`` is the hosted diagnostic: invoke the app's native Home button with that same panel open,
observe dismissal and WebKit receiving no destination, and check the real Files GET and an empty download folder.
This is neither a press on the panel's own Cancel button nor evidence of accepting Save.
``--save-by-person`` is for a disposable Mac or guest VM with someone at its screen. The witness sends nothing and
prints one ``MAC SAVE READY`` line naming the file and the verified empty destination. It waits up to
``PERSON_SECONDS`` for AppKit's answer to that person's press, then gives the transfer the usual 20 s and checks the
same answer, transfer and bytes. No press, Cancel, another name or another folder leaves the run red. Without ``--timeout`` the run gets
``PERSON_TIMEOUT`` seconds; give an enclosing ``safe_test.py --timeout`` more than that.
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
SAVE_BY_PERSON = "save-by-person"
CANCEL_ON_HOME = "cancel-on-home"
PERSON_SECONDS = 300.0  # a guest console operator reads the READY line, finds the panel and presses Save
PERSON_TIMEOUT = 1200.0  # the unattended 840 s budget plus the wait above, with room for a slower guest
runner_refusal = functools.partial(pair.runner_refusal, wanted="darwin")


class Evidence(pair.Evidence):
    witness = "mac"


def _cancelled_save(state: dict) -> bool:
    return (state["save_choice"] == "not_accepted" and state["save_destination_answers"] == ["no_path"]
            and not (state["save_panel_visible"] or state["save_panel_key"] or state["save_chooser_present"]
                     or state["save_transfer_pending"]))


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

    def __init__(self, window: Any, evidence: pair.Evidence, work: pathlib.Path, *,
                 download_mode: str = "save") -> None:
        from ouroboros.launcher_window_chrome import WindowChrome

        self.window, self.evidence, self.work = window, evidence, work
        self.save_by_person = download_mode == SAVE_BY_PERSON
        self.cancel_on_home = download_mode == CANCEL_ON_HOME
        evidence.facts["mac_download_mode"] = download_mode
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
        import objc
        from ouroboros.launcher_peer_mac import _NOT_SAVED, _SAVE_COLLISION

        host = self.main(self.host)
        folder = folder.resolve()
        diagnostics: dict[str, Any] = dict(save_action="not_sent", save_action_returned=False,
                                           save_status="not_observed")
        captured: dict[str, Any] = {}
        destinations: list[str] = []
        ask = host._ask

        def configure(panel: Any, chosen: Callable[[bool], None], *, download: Any = None) -> None:
            if (download is None or not panel.isKindOfClass_(AppKit.NSSavePanel)
                    or panel.isKindOfClass_(AppKit.NSOpenPanel) or str(panel.nameFieldStringValue()) != pair.FILE_NAME):
                ask(panel, chosen, download=download)
                return
            del host._ask
            # AppKit's public contract permits setting directoryURL only before the panel begins.
            panel.setDirectoryURL_(Foundation.NSURL.fileURLWithPath_isDirectory_(str(folder), True))
            captured.update(panel=panel, download=download, choice="pending")

            def observe_choice(accepted: bool) -> None:
                captured["choice"] = "accepted" if accepted else "not_accepted"
                chosen(accepted)

            ask(panel, observe_choice, download=download)  # observe the host's choice, including its Home dismissal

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

        def progress() -> dict:
            status = host._widgets["status"]
            words = str(status.stringValue()) if host._shown and not status.isHidden() else ""
            stage = {f"Saved {pair.FILE_NAME}.": "saved", _NOT_SAVED: "write_failed",
                     _SAVE_COLLISION: "collision"}.get(words, "other" if words else "not_observed")
            download, pending = captured["download"], host._chooser
            transfer = host._transfers.get(download)
            return dict(save_status=stage, save_choice=captured["choice"], save_panel_visible=bool(found.isVisible()),
                        save_panel_key=bool(found.isKeyWindow()),
                        save_chooser_pending=pending is not None and pending[0] == found and pending[2] == download,
                        save_chooser_present=pending is not None, save_transfer_pending=transfer is not None,
                        save_transfer_has_paths=transfer is not None and transfer.paths is not None,
                        save_destination_answers=list(destinations))

        def pending(state: dict) -> bool:
            return (state["save_choice"] == "pending" and state["save_panel_visible"] and state["save_panel_key"]
                    and state["save_chooser_pending"] and state["save_transfer_pending"]
                    and not state["save_transfer_has_paths"])

        def confirm_pending() -> None:
            if not pending(progress()) or selection() != (pair.FILE_NAME, selected) or any(folder.iterdir()):
                raise RuntimeError("the same pending panel no longer offers the verified unwritten file and folder")

        def dismiss_at_home() -> None:
            confirm_pending()
            home = host._widgets["home"]
            if (not host._shown or home.window() != host._browser.window
                    or home.isHiddenOrHasHiddenAncestor() or not home.isEnabled()):
                raise RuntimeError("Home is not an available native control while this Save panel is open")
            save = host._transfers[captured["download"]]
            done = save.done
            if done is None:
                raise RuntimeError("the pending download has no WebKit destination handler")

            def observe_destination(destination: Any) -> None:
                done(destination)  # the app chooses; record only after the original handler returns
                destinations.append("no_path" if destination is None else "path")

            save.done = observe_destination
            diagnostics["save_action"] = "native_home"
            home.performClick_(None)  # the product button's target/action, not a call to home() or panel.cancel_
            diagnostics["save_action_returned"] = True

        def accept() -> dict:
            """The panel's own OK action, or nothing at all for a person to press Save; AppKit's refusal, if any."""
            confirm_pending()
            if self.save_by_person:
                diagnostics["save_action"] = "person"  # no event, action or response comes from this process
                return {}
            if not found.respondsToSelector_("ok:"):
                raise RuntimeError("the verified NSSavePanel does not expose the public ok: action")
            # NSSavePanel.h: use the panel's own OK action, not a synthetic key or a fabricated response.
            diagnostics["save_action"] = "panel_ok"
            try:
                found.ok_(None)
            except objc.error as refused:  # QA5 saw this call raise; its cause is not established here
                return {"exception": type(refused).__name__, "message": str(refused)[:500],
                        "panel_class": type(found).__name__}
            diagnostics["save_action_returned"] = True
            return {}

        def observe_progress() -> str:
            diagnostics.update(self.main(progress), save_file_present=(folder / pair.FILE_NAME).is_file())
            return diagnostics["save_status"]

        def saved(state: str) -> bool:
            return (state == "saved" and diagnostics["save_choice"] == "accepted" and diagnostics["save_file_present"]
                    and not diagnostics["save_panel_visible"] and not diagnostics["save_chooser_pending"]
                    and not diagnostics["save_transfer_pending"])

        try:
            observe_progress()
            journey.require("the native Save choice is pending with no destination or file yet",
                            pending(diagnostics) and not diagnostics["save_file_present"], dict(diagnostics))
            if self.cancel_on_home:
                self.main(dismiss_at_home)
                journey.settle(observe_progress, lambda _: _cancelled_save(diagnostics), 20)
                journey.require("native Home dismissed the Save panel and answered WebKit with no destination",
                                _cancelled_save(diagnostics), dict(diagnostics))
                journey.home_again("Home with the Save panel open")
                journey.require("the cancelled Save left the fresh download folder empty", not any(folder.iterdir()))
                return
            refused = self.main(accept)
            if refused:
                diagnostics.update(save_action="panel_ok_refused", save_refusal=refused["exception"],
                                   save_panel_class=refused["panel_class"])
                self.evidence.facts["mac_save_refusal"] = refused  # its message only in the private report
                observe_progress()
                journey.require("AppKit performs the Save panel's own OK action (else rerun with --save-by-person)",
                                False, {key: diagnostics[key] for key in (
                                    "save_refusal", "save_panel_class", "save_choice", "save_panel_visible",
                                    "save_chooser_pending", "save_file_present")})
            if self.save_by_person:
                print(f"MAC SAVE READY: press Save in the key Save panel offering {json.dumps(pair.FILE_NAME)} in the "
                      f"verified empty folder {json.dumps(str(folder))}; keep that name and folder. Waiting "
                      f"{PERSON_SECONDS:.0f} s.", flush=True)
                # The person's whole time runs from READY to AppKit's answer; no answer stays red below.
                journey.settle(observe_progress, lambda _: diagnostics["save_choice"] != "pending", PERSON_SECONDS)
            status = journey.settle(observe_progress,
                                    lambda state: saved(state) or state in {"write_failed", "collision"}
                                    or diagnostics["save_choice"] == "not_accepted", 20)
        finally:
            self.evidence.facts["mac_save"] = dict(diagnostics)
            print("macOS Save panel: " + json.dumps(diagnostics), flush=True)
        journey.require("the native strip confirms the chosen save", saved(status), diagnostics)
        # A modeless panel may have removed key status from our window. Later JS popups still need a native press.
        self.main(lambda: host._browser.window.makeKeyAndOrderFront_(None))


def download_arguments(argv: list[str] | None) -> tuple[str, list[str]]:
    """The explicit macOS choice, then the arguments for the shared pair (a person gets a longer default)."""
    rest = list(sys.argv[1:] if argv is None else argv)
    flags = {f"--{mode}": mode for mode in (SAVE_BY_PERSON, CANCEL_ON_HOME)}
    modes = {flags[value] for value in rest if value in flags}
    if len(modes) > 1:
        raise SystemExit("--save-by-person and --cancel-on-home are mutually exclusive")
    mode = next(iter(modes), "save")
    rest = [value for value in rest if value not in flags]
    if mode == SAVE_BY_PERSON and not any(value == "--timeout" or value.startswith("--timeout=") for value in rest):
        rest += ["--timeout", f"{PERSON_TIMEOUT:.0f}"]
    return mode, rest


def main(argv: list[str] | None = None) -> int:
    mode, argv = download_arguments(argv)
    # Preserve typed WebKit failures alongside native state, even when the root has no stream handler.
    logger = logging.getLogger("launcher.peer.mac")
    handler, previous = logging.StreamHandler(), logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        return pair.main(argv, __doc__ or "", functools.partial(Mac, download_mode=mode), Evidence, runner_refusal)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


if __name__ == "__main__":
    raise SystemExit(main())
