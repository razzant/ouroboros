"""macOS presenter of ``launcher_peer``: a linked installation's own interface in the main window.

The guest is a second ``WKWebView`` with its own website data store (persistent per ``visit["key"]`` through
``dataStoreForIdentifier:`` on macOS 14 and later, an app-lifetime store per key before), a fresh ``WKUserContentController``
(no script handler: pywebview's ``jsBridge`` lives on the main view only) and a content rule list, attached before
its first request, that blocks every load outside the visited origin. Above it a native strip shows Home, the
target and ``Panic · This computer``; it fills the window's title-bar band after the traffic lights and drags and
double-clicks like a title bar. pywebview's own view is never navigated: it is moved once into a plain content
view and hidden while a guest is shown, so its document, draft and reading place stay.

One guest stays warm: Home hides it with its document; a visit to another installation replaces it (its stored
data stays). The guest's Home face (``home_url``), the strip's Home and ``leave`` return, and ``on_home`` runs once
per presentation. Opening the first displayable page has a deadline; Home discards a guest never shown to the owner.
Panic calls ``on_panic`` at once, whatever the guest does. File choosers and Save panels are
modeless, so Panic stays in reach. The window owns an approved ``WKDownload`` across visits; it checks/reserves the
name and publishes exclusively off AppKit. WebKit writes beside the chosen name; collision asks for a new name.
Only the initiating presentation hears the result. A failure keeps
the strip, its words and Home (and Try again where loading again can help); a strip that cannot be built returns
home at once. The main document's ``ouroboros-appearance-scope`` meta is read in a separate content world: another
installation's scope hides the page and says so (a wrong address, never authentication).
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import re
import sys
import threading
import unicodedata
import urllib.parse
import uuid
from dataclasses import dataclass
from functools import cache
from typing import Any, Callable

from ouroboros.launcher_peer import (
    GUEST_DOCUMENT_START, OPEN_FAILED, SCOPE_SCRIPT, WRONG_INSTALLATION, browse_guest_link, discard_guest, guest_download,
    guest_navigation, guest_popup, guest_returned, hold_guest, origin_of, scope_mismatch, visibility_script,
)
from ouroboros.platform_file_rename import publish_exclusive

log = logging.getLogger("launcher.peer.mac")

RULE_LIST_ID = "ouroboros-peer-ui"  # one compiled slot: the list attached is the object returned, never a name
STRIP_HEIGHT = 44.0  # below an ordinary title bar, and in full screen
_ROOMS = {False: (1.0, 1.0, 1.0), True: (15 / 255, 15 / 255, 17 / 255)}  # DESIGN seed room: #ffffff | #0f0f11
_DOUBLE_CLICK = "AppleActionOnDoubleClick"
_INLINE_DATA = ["image", "font", "media", "style-sheet", "svg-document"]
_REGEX_SPECIALS = re.compile(r"([.\\+*?^$()\[\]{}|])")  # WebKit's url-filter subset: no alternation, no lookaround
_CANCEL, _ALLOW, _DOWNLOAD = 0, 1, 2  # WKNavigationActionPolicy / WKNavigationResponsePolicy
_LINK_ACTIVATED = 0  # WKNavigationTypeLinkActivated
_OPEN_SECONDS = 60.0  # usual NSURLRequest budget, also covers a missing delegate answer or stalled origin fence
_SAVE_COLLISION = "That name is in use. Download again and choose a new name."
_NOT_SAVED = "The file was not saved; anything already at that place is unchanged."
_hosts: dict[str, "_Host"] = {}
_classes: dict[str, Any] = {}
_session_stores: dict[str, Any] = {}  # older WebKit has no named persistent store; retain data, not views


def present(window: Any, visit: dict, on_home: Callable[[], None], on_panic: Callable[[], None]) -> dict:
    """Show VISIT in WINDOW (``launcher_peer``): checked here, built on the main thread."""
    if sys.platform != "darwin":
        return {"ok": False, "error": "This presenter runs on macOS."}
    if not isinstance(visit, dict) or not origin_of(visit.get("origin")) or not re.fullmatch(
            r"[0-9a-f]{64}", str(visit.get("key") or "")) or not str(visit.get("url") or "").startswith(
            f"{visit.get('origin')}/"):
        return {"ok": False, "error": "This window could not show that installation."}
    try:
        from PyObjCTools import AppHelper
        from webview.platforms.cocoa import BrowserView

        browser = BrowserView.instances[window.uid]
    except Exception:
        log.warning("The main window's web view is not available for a visit.", exc_info=True)
        return {"ok": False, "error": "This window cannot show another installation now."}
    def show() -> None:
        if BrowserView.instances.get(window.uid) is not browser:
            _call(on_home)
            return
        host = _hosts.get(window.uid)
        if host is None:
            host = _hosts[window.uid] = _Host(browser, lambda: _hosts.pop(window.uid, None))
        host.show(dict(visit), on_home, on_panic)

    AppHelper.callAfter(show)
    return {"ok": True}


def leave(window: Any, *, expected: Callable | None = None) -> None:
    """Return to this installation if a guest is shown in WINDOW (a clicked notification)."""
    uid = getattr(window, "uid", None)
    if uid is None:
        return
    from PyObjCTools import AppHelper

    def home() -> None:
        host = _hosts.get(uid)
        if host is not None and (expected is None or host._on_home is expected):
            host.home()

    AppHelper.callAfter(home)


def visible_guest(window: Any) -> tuple[bool, Any]:
    """For the View menu on the main thread: a visit may occupy the window before any guest document shows."""
    host = _hosts.get(getattr(window, "uid", None))
    if host is None or not host._shown:
        return False, None
    guest = host._guest
    return True, guest.view if guest is not None and guest.committed and not guest.problem else None


def origin_rules(origin: str) -> list[dict]:
    """WebKit content rules that block every load outside ORIGIN: its own http(s) and ws(s), its blobs,
    ``about:blank``/``about:srcdoc`` and inline ``data:`` resources stay allowed."""
    parts = urllib.parse.urlsplit(origin)
    if origin_of(origin) != origin:
        raise ValueError("not a canonical origin")
    authorities = [parts.netloc]
    if parts.port is None:  # WebKit drops a default port, but a request may still spell it
        authorities.append(f"{parts.netloc}:{443 if parts.scheme == 'https' else 80}")
    allow = {"type": "ignore-previous-rules"}
    rules: list[dict] = [{"trigger": {"url-filter": ".*"}, "action": {"type": "block"}}]
    for authority in authorities:
        escaped = _REGEX_SPECIALS.sub(r"\\\1", authority)
        for scheme in (parts.scheme, "wss" if parts.scheme == "https" else "ws"):
            rules += [{"trigger": {"url-filter": f"^{scheme}://{escaped}$"}, "action": allow},
                      {"trigger": {"url-filter": f"^{scheme}://{escaped}[/?#]"}, "action": allow}]
        rules.append({"trigger": {"url-filter": f"^blob:{parts.scheme}://{escaped}/"}, "action": allow})
    rules += [{"trigger": {"url-filter": "^about:blank$"}, "action": allow},
              {"trigger": {"url-filter": "^about:srcdoc$"}, "action": allow},
              {"trigger": {"url-filter": "^data:", "resource-type": _INLINE_DATA}, "action": allow}]
    return rules


@cache
def _block_copy(arg_types: tuple[bytes, ...]) -> Any:
    """Apple's ``Block_copy`` typed for one WebKit completion: system WebKit may hand over a block without an
    embedded signature, and calling that raw raises out of Cocoa and ends the app."""
    import objc

    spec = {"retval": {"type": b"v"}, "arguments": {i: {"type": t} for i, t in enumerate((b"^v", *arg_types))}}
    functions: dict = {}
    objc.loadBundleFunctions(None, functions, [("_Block_copy", b"@?@", "",
                                                 {"retval": {"callable": spec, "already_retained": True}})],
                             skip_undefined=False)
    return functions["_Block_copy"]


def _completion(handler: Any, types: tuple[bytes, ...]) -> Any:
    return handler if getattr(handler, "__block_signature__", None) is not None else _block_copy(types)(handler)


def _call(callback: Callable | None, *args: Any) -> None:
    if callback is not None:
        try:
            callback(*args)
        except Exception:
            log.warning("A visit callback failed.", exc_info=True)


def _save_name(target: pathlib.Path) -> str:
    # Also reserve aliases on the usual case-insensitive Mac volumes. The filesystem decides at publication.
    return unicodedata.normalize("NFC", str(target)).casefold()


def _disk(work, done) -> bool:
    """Run file work off AppKit and post its result back. A refused start enqueues no answer."""
    from PyObjCTools import AppHelper

    def run():
        result = None
        try:
            result = work()
        except Exception:
            log.warning("The peer download's file operation failed.", exc_info=True)
        AppHelper.callAfter(done, result)

    try:
        threading.Thread(target=run, name="ouroboros-peer-download", daemon=True).start()
    except RuntimeError:
        log.warning("The peer download's file operation could not start.", exc_info=True)
        return False
    return True


@dataclass
class _Save:
    scope: object
    done: Callable | None
    paths: tuple[pathlib.Path, pathlib.Path] | None = None

    def answer(self, destination=None):
        done, self.done = self.done, None
        _call(done, destination)


def _website_data_store(visit_key, stores, uuid_type):
    if visit_key in _session_stores:
        return _session_stores[visit_key], False
    named = getattr(stores, "dataStoreForIdentifier_", None)  # macOS 14
    if named is not None:
        try:
            store = named(uuid_type.alloc().initWithUUIDString_(str(uuid.UUID(hex=visit_key[:32]))))
            if store is not None:
                return store, True
        except Exception:
            log.warning("A persistent store for this visit is unavailable; using a session store.", exc_info=True)
    store = _session_stores[visit_key] = stores.nonPersistentDataStore()
    return store, False


def _objc() -> dict:
    """The Objective-C classes, defined once on first use (AppKit is never imported off macOS)."""
    if _classes:
        return _classes
    import AppKit
    import Foundation
    import objc
    import WebKit  # noqa: F401 - registers WebKit's protocol metadata

    protocols = []
    for name in ("WKNavigationDelegate", "WKUIDelegate", "WKDownloadDelegate"):
        try:
            protocols.append(objc.protocolNamed(name))
        except objc.error:
            log.debug("Protocol %s is not in this PyObjC.", name)

    def host_of(obj: Any) -> Any:
        return getattr(obj, "host", None)

    class OuroborosPeerDelegate(Foundation.NSObject, protocols=protocols):
        def webView_decidePolicyForNavigationAction_decisionHandler_(self, view, action, handler):
            host = host_of(self)
            _completion(handler, (b"q",))(host._navigation(view, action) if host is not None else _CANCEL)

        def webView_decidePolicyForNavigationResponse_decisionHandler_(self, view, response, handler):
            host = host_of(self)
            _completion(handler, (b"q",))(host._response(view, response) if host is not None else _CANCEL)

        def webView_navigationAction_didBecomeDownload_(self, view, _action, download):
            if (host := host_of(self)) is not None:
                host._offer_download(view, download)

        def webView_navigationResponse_didBecomeDownload_(self, view, _response, download):
            if (host := host_of(self)) is not None:
                host._offer_download(view, download)

        def download_decideDestinationUsingResponse_suggestedFilename_completionHandler_(self, download, _response,
                                                                                         name, handler):
            host = host_of(self)
            if host is None or not host._shown or host._offers.pop(download, None) is not host._save_scope:
                _completion(handler, (b"@",))(None)
            else:
                host._save(download, name, _completion(handler, (b"@",)))

        def downloadDidFinish_(self, download):
            if (host := host_of(self)) is not None:
                host._saved(download, None)

        def download_didFailWithError_resumeData_(self, download, error, _data):
            if (host := host_of(self)) is not None:
                host._saved(download, error)

        def webView_runOpenPanelWithParameters_initiatedByFrame_completionHandler_(self, view, parameters, _frame,
                                                                                   handler):
            host = host_of(self)
            if host is None or not host._shown or host._mine(view) is None:
                _completion(handler, (b"@",))(None)
            else:
                host._choose(parameters, _completion(handler, (b"@",)))

        def webView_didCommitNavigation_(self, view, navigation):
            if (host := host_of(self)) is not None:
                host._committed(view, navigation)

        def webView_didStartProvisionalNavigation_(self, view, navigation):
            if (host := host_of(self)) is not None:
                host._started(view, navigation)

        def webView_didFinishNavigation_(self, view, navigation):
            if (host := host_of(self)) is not None:
                host._finished(view, navigation)

        def webView_didFailProvisionalNavigation_withError_(self, view, navigation, error):
            if (host := host_of(self)) is not None:
                host._failed(view, navigation, error)

        def webView_didFailNavigation_withError_(self, view, navigation, error):
            if (host := host_of(self)) is not None:
                host._failed(view, navigation, error)

        def webViewWebContentProcessDidTerminate_(self, view):
            if (host := host_of(self)) is not None:
                host._stopped(view)

        def webView_createWebViewWithConfiguration_forNavigationAction_windowFeatures_(self, view, _config, action,
                                                                                       _features):
            if (host := host_of(self)) is not None:
                host._popup(view, action)
            return None

    class OuroborosPeerActions(Foundation.NSObject):
        def goHome_(self, _sender):
            if (host := host_of(self)) is not None:
                host.home()

        def openInBrowser_(self, _sender):
            if (host := host_of(self)) is not None:
                host.open_in_browser()

        def tryAgain_(self, _sender):
            if (host := host_of(self)) is not None:
                host.retry()

        def panic_(self, _sender):
            if (host := host_of(self)) is not None:
                host.panic()

        def windowChanged_(self, _note):
            if (host := host_of(self)) is not None:
                host.sync()

        def windowClosed_(self, _note):
            if (host := host_of(self)) is not None:
                host.closed()

    class OuroborosPeerRoom(AppKit.NSView):
        def drawRect_(self, rect):
            (getattr(self, "room", None) or AppKit.NSColor.windowBackgroundColor()).setFill()
            AppKit.NSRectFill(rect)

    class OuroborosPeerStrip(OuroborosPeerRoom):
        def isOpaque(self):
            return True

        def mouseDownCanMoveWindow(self):  # every press comes here, so AppKit never moves or zooms a second time
            return False

        def mouseDown_(self, event):  # a title bar's press: drag, or the Mac's double-click choice
            native = self.window()
            if native is None:
                return
            if event.clickCount() == 2:
                choice = Foundation.NSUserDefaults.standardUserDefaults().stringForKey_(_DOUBLE_CLICK)
                if choice is None or choice == "Maximize":
                    native.performZoom_(None)
                elif choice == "Minimize":
                    native.performMiniaturize_(None)
                elif choice == "Fill" and native.respondsToSelector_("_zoomFill:"):
                    native._zoomFill_(None)
                return
            native.performWindowDragWithEvent_(event)

    _classes.update(delegate=OuroborosPeerDelegate, actions=OuroborosPeerActions, room=OuroborosPeerRoom,
                    strip=OuroborosPeerStrip)
    return _classes


class _Guest:
    """The warm guest: its visit, view and delegate, and what its strip says."""

    def __init__(self, visit: dict, view: Any, delegate: Any, persistent: bool) -> None:
        self.visit, self.view, self.delegate, self.persistent = visit, view, delegate, persistent
        self.ready = False  # the origin rules are attached
        self.navigation = None  # the main document whose appearance scope may still be arriving
        self.committed = False  # a checked document, including the sign-in form, can be shown
        self.presented = False  # a document was exposed and may have work to retain, even during navigation
        self.open_timer = None
        self.loading = self.reenter = False
        self.problem = ""  # the strip's words for what failed ("" = nothing)
        self.retry = False  # loading again may help


class _Host:
    """One window's guest surface; every method runs on the main thread."""

    def __init__(self, browser: Any, on_close: Callable | None = None) -> None:
        self._browser = browser  # pywebview's BrowserView: ``window`` (NSWindow), ``webview`` (the local view)
        self._surface = self._slot = self._actions = self._lead = self._height = None
        self._widgets: dict[str, Any] = {}
        self._guest: _Guest | None = None
        self._on_home: Callable[[], None] | None = None
        self._on_panic: Callable[[], None] | None = None
        self._browser_offer = ""
        self._shown = False
        self._compiling = False
        self._on_close = on_close
        self._downloads: Any = None  # the window's download delegate (``_build``), never cleared
        self._save_scope = object()
        self._offers: dict[Any, object] = {}  # download -> its presentation, until Save is offered
        self._transfers: dict[Any, _Save] = {}
        self._reserved: set[str] = set()  # claimed and released by AppKit, never by a file worker
        self._chooser = None  # modeless; a late native answer cannot reuse a cancelled completion

    # -- the visit ---------------------------------------------------------------------------------------------
    def show(self, visit: dict, on_home: Callable[[], None], on_panic: Callable[[], None]) -> None:
        self._on_home, self._on_panic = on_home, on_panic
        self._save_scope = object()
        try:
            self._build()
            self._offer_browser("")
            if self._guest is None or self._guest.visit["key"] != visit["key"]:
                self._drop_guest()
                self._guest = self._new_guest(visit)
            else:
                self._guest.reenter = True
                if hasattr(self._guest.view, "setPageZoom_"):
                    self._guest.view.setPageZoom_(visit["zoom"])
            self._guest.visit = visit
            self._mount(visit)
            self._shown = True
            if not self._guest.ready or (self._guest.problem and self._guest.retry):
                self.retry()
            elif not self._guest.problem and self._guest.committed and not self._guest.loading:
                self._expose(self._guest)
            self._refresh()
        except Exception:
            log.warning("Could not show another installation in this window; staying home.", exc_info=True)
            self._shown = True
            self.home()

    def home(self) -> None:
        if not self._shown:
            return
        self._shown = False
        self._browser_offer = ""
        try:
            native, local = self._browser.window, self._browser.webview
            if self._surface is not None:
                self._surface.setHidden_(True)
            local.setHidden_(False)
            native.makeFirstResponder_(local)
        except Exception:
            log.warning("The local page could not be shown again.", exc_info=True)
        callback, self._on_home = self._on_home, None
        self._on_panic = None
        guest = self._guest
        warm = guest is not None and guest.presented and not guest.problem
        guest_returned(guest.visit if guest is not None else {}, lambda: _call(callback),
                       (lambda script, report: self._evaluate_guest(guest, script, report)) if warm else None,
                       navigating=warm and (guest.loading or not guest.committed), document=lambda: guest.navigation)
        self._end_offers()
        if not warm:
            self._drop_guest()

    def closed(self) -> None:
        """An actual NSWindow close, not a resize, fullscreen observation or background hide."""
        import Foundation

        self._shown = False
        self._on_home = self._on_panic = None
        if self._actions is not None:
            Foundation.NSNotificationCenter.defaultCenter().removeObserver_(self._actions)
            self._actions.host = None
        _call(self._on_close)
        self._end_offers()
        self._drop_guest()

    def panic(self) -> None:
        _call(self._on_panic)  # Background.request_panic: no guest, server or dialog in its way

    def _offer_browser(self, url: str) -> None:
        self._browser_offer = url
        if (control := self._widgets.get("browser")) is not None:
            control.setToolTip_(url or None)
            control.setHidden_(not url)

    def open_in_browser(self) -> None:
        url = self._browser_offer
        self._offer_browser("")
        if self._shown and self._guest is not None and url:
            browse_guest_link(self._guest.visit, url)

    def retry(self) -> None:
        import Foundation

        guest = self._guest
        if guest is None or guest.open_timer is not None:
            return

        def expired(timer):
            if self._guest is guest and guest.open_timer == timer:
                self._problem(guest, OPEN_FAILED, retry=True)

        guest.open_timer = Foundation.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            _OPEN_SECONDS, False, expired)
        guest.problem, guest.retry = "", False
        self._say("Opening…")
        if not guest.ready:
            self._fence(guest)
        else:
            self._load(guest, guest.visit["url"])
        self._refresh()

    @staticmethod
    def _end_opening(guest: _Guest) -> None:
        timer, guest.open_timer = guest.open_timer, None
        if timer is not None:
            timer.invalidate()

    # -- building --------------------------------------------------------------------------------------------
    def _build(self) -> None:
        if self._surface is not None:
            return
        import AppKit
        import Foundation

        classes = _objc()
        actions = classes["actions"].alloc().init()
        actions.host = self
        self._downloads = classes["delegate"].alloc().init()
        self._downloads.host = self
        surface = classes["room"].alloc().initWithFrame_(((0, 0), (100, 100)))
        strip = classes["strip"].alloc().initWithFrame_(((0, 0), (100, STRIP_HEIGHT)))
        slot = AppKit.NSView.alloc().initWithFrame_(((0, 0), (100, 100)))
        for view in (surface, strip, slot):
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)

        def button(title: str, action: str, tip: str, symbol: str = "") -> Any:
            control = AppKit.NSButton.buttonWithTitle_target_action_(title, actions, action)
            control.setBezelStyle_(AppKit.NSBezelStyleRounded)
            control.setToolTip_(tip)
            image = (AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None)
                     if symbol and hasattr(AppKit.NSImage, "imageWithSystemSymbolName_accessibilityDescription_")
                     else None)
            if image is not None:
                control.setImage_(image)
                control.setImagePosition_(AppKit.NSImageLeading)
            return control

        def label(size: float, weight: Any, colour: Any) -> Any:
            text = AppKit.NSTextField.labelWithString_("")
            text.setFont_(AppKit.NSFont.systemFontOfSize_weight_(size, weight))
            text.setTextColor_(colour)
            text.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
            text.setMaximumNumberOfLines_(1)
            text.setContentCompressionResistancePriority_forOrientation_(
                250.0, AppKit.NSLayoutConstraintOrientationHorizontal)
            return text

        home = button("Home", "goHome:", "Back to this installation; its page and draft are as you left them",
                      "house")
        name = label(13.0, AppKit.NSFontWeightSemibold, AppKit.NSColor.labelColor())
        origin = label(12.0, AppKit.NSFontWeightRegular, AppKit.NSColor.secondaryLabelColor())
        status = label(12.0, AppKit.NSFontWeightMedium, AppKit.NSColor.secondaryLabelColor())
        browser = button("Open in browser", "openInBrowser:", "")
        browser.setHidden_(True)
        again = button("Try again", "tryAgain:", "Load this installation's page again")
        panic = button("Panic · This computer", "panic:", "Stop everything Ouroboros runs on this computer now")
        if hasattr(panic, "setBezelColor_"):
            panic.setBezelColor_(AppKit.NSColor.systemRedColor())
        if hasattr(panic, "setContentTintColor_"):
            panic.setContentTintColor_(AppKit.NSColor.whiteColor())
        spacer = AppKit.NSView.alloc().initWithFrame_(((0, 0), (1, 1)))
        spacer.setContentHuggingPriority_forOrientation_(1.0, AppKit.NSLayoutConstraintOrientationHorizontal)
        row = AppKit.NSStackView.stackViewWithViews_([home, name, origin, status, spacer, browser, again, panic])
        row.setOrientation_(AppKit.NSUserInterfaceLayoutOrientationHorizontal)
        row.setAlignment_(AppKit.NSLayoutAttributeCenterY)
        row.setSpacing_(8.0)
        row.setTranslatesAutoresizingMaskIntoConstraints_(False)
        strip.addSubview_(row)
        surface.addSubview_(strip)
        surface.addSubview_(slot)
        self._lead = row.leadingAnchor().constraintEqualToAnchor_constant_(strip.leadingAnchor(), 84.0)
        self._height = strip.heightAnchor().constraintEqualToConstant_(STRIP_HEIGHT)
        AppKit.NSLayoutConstraint.activateConstraints_([
            self._lead, self._height,
            row.trailingAnchor().constraintEqualToAnchor_constant_(strip.trailingAnchor(), -12.0),
            row.centerYAnchor().constraintEqualToAnchor_(strip.centerYAnchor()),
            strip.leadingAnchor().constraintEqualToAnchor_(surface.leadingAnchor()),
            strip.trailingAnchor().constraintEqualToAnchor_(surface.trailingAnchor()),
            strip.topAnchor().constraintEqualToAnchor_(surface.topAnchor()),
            slot.leadingAnchor().constraintEqualToAnchor_(surface.leadingAnchor()),
            slot.trailingAnchor().constraintEqualToAnchor_(surface.trailingAnchor()),
            slot.topAnchor().constraintEqualToAnchor_(strip.bottomAnchor()),
            slot.bottomAnchor().constraintEqualToAnchor_(surface.bottomAnchor()),
        ])
        surface.setHidden_(True)
        centre = Foundation.NSNotificationCenter.defaultCenter()
        for note in ("NSWindowDidResizeNotification", "NSWindowDidEnterFullScreenNotification",
                     "NSWindowDidExitFullScreenNotification"):
            centre.addObserver_selector_name_object_(actions, "windowChanged:", note, self._browser.window)
        centre.addObserver_selector_name_object_(actions, "windowClosed:", "NSWindowWillCloseNotification",
                                                 self._browser.window)
        self._surface, self._slot, self._actions = surface, slot, actions
        self._widgets = {"strip": strip, "home": home, "name": name, "origin": origin, "status": status,
                         "browser": browser, "again": again, "panic": panic}

    def _mount(self, visit: dict) -> None:
        """Make the local view and the surface siblings (hiding a shared parent would hide Panic), then swap."""
        import AppKit

        native, local = self._browser.window, self._browser.webview
        content = native.contentView()
        if content == local:  # pywebview 5.4 makes its view the window's content view
            content = AppKit.NSView.alloc().initWithFrame_(local.frame())
            native.setContentView_(content)
            local.setTranslatesAutoresizingMaskIntoConstraints_(False)
            content.addSubview_(local)
            _pin(local, content)
        if self._surface.superview() != content:
            content.addSubview_(self._surface)
            _pin(self._surface, content)
        dark = bool(visit.get("dark"))
        room = AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(*_ROOMS[dark], 1.0)
        for view in (self._surface, self._widgets["strip"]):
            view.room = room
            view.setNeedsDisplay_(True)
        self._surface.setAppearance_(AppKit.NSAppearance.appearanceNamed_(
            AppKit.NSAppearanceNameDarkAqua if dark else AppKit.NSAppearanceNameAqua))
        self._widgets["name"].setStringValue_(str(visit.get("label") or ""))
        self._widgets["origin"].setStringValue_(str(visit["origin"]))
        self._widgets["origin"].setToolTip_(str(visit["origin"]))
        local.setHidden_(True)
        self._surface.setHidden_(False)
        self.sync()

    def sync(self) -> None:
        """The strip's start after the traffic lights and its height: the window's title-bar band when the page runs
        under it (``launcher_window_chrome``), else its own row."""
        if self._lead is None:
            return
        import AppKit

        native = self._browser.window
        try:
            lead = 12.0
            if not int(native.styleMask()) & AppKit.NSWindowStyleMaskFullScreen:
                for kind in (AppKit.NSWindowCloseButton, AppKit.NSWindowMiniaturizeButton, AppKit.NSWindowZoomButton):
                    light = native.standardWindowButton_(kind)
                    if light is not None and not light.isHidden():
                        frame = light.convertRect_toView_(light.bounds(), None)
                        lead = max(lead, float(frame.origin.x + frame.size.width) + 12.0)
            band = float(native.contentView().frame().size.height - native.contentLayoutRect().size.height)
        except Exception:
            lead, band = 84.0, 0.0
        self._lead.setConstant_(lead)
        self._height.setConstant_(band if 28.0 <= band <= 120.0 else STRIP_HEIGHT)

    # -- the guest -------------------------------------------------------------------------------------------
    def _new_guest(self, visit: dict) -> _Guest:
        import Foundation
        import WebKit

        config = WebKit.WKWebViewConfiguration.alloc().init()
        store, persistent = _website_data_store(visit["key"], WebKit.WKWebsiteDataStore, Foundation.NSUUID)
        config.setWebsiteDataStore_(store)
        content = WebKit.WKUserContentController.alloc().init()
        content.addUserScript_(WebKit.WKUserScript.alloc().initWithSource_injectionTime_forMainFrameOnly_(
            GUEST_DOCUMENT_START, WebKit.WKUserScriptInjectionTimeAtDocumentStart, True))
        config.setUserContentController_(content)
        # The UI delegate sees window.open after WebKit has applied its popup/user-activation policy.
        config.preferences().setJavaScriptCanOpenWindowsAutomatically_(False)
        view = WebKit.WKWebView.alloc().initWithFrame_configuration_(self._slot.bounds(), config)
        if hasattr(view, "setPageZoom_"):
            view.setPageZoom_(float(visit.get("zoom") or 1.0))
        view.setTranslatesAutoresizingMaskIntoConstraints_(False)
        view.setHidden_(True)  # the room shows until the guest's first document commits
        delegate = _objc()["delegate"].alloc().init()
        delegate.host = self
        view.setNavigationDelegate_(delegate)
        view.setUIDelegate_(delegate)
        self._slot.addSubview_(view)
        _pin(view, self._slot)
        return _Guest(visit, view, delegate, persistent)

    def _drop_guest(self) -> None:
        guest, self._guest = self._guest, None
        if guest is None:
            return
        self._end_opening(guest)
        discard_guest(guest.visit)
        try:
            guest.view.stopLoading()
            guest.view.setNavigationDelegate_(None)
            guest.view.setUIDelegate_(None)
            guest.view.removeFromSuperview()
        except Exception:
            log.debug("The previous guest did not leave cleanly.", exc_info=True)
        guest.delegate.host = None

    def _fence(self, guest: _Guest) -> None:
        """Compile and attach the origin rules before any request; nothing loads without them."""
        import WebKit

        if self._compiling:
            return  # the running compile looks at the current guest when it ends
        self._compiling = True

        def compiled(rules: Any, error: Any) -> None:
            self._compiling = False
            current = self._guest
            if current is not guest:
                if current is not None and current.open_timer is not None and not current.ready:
                    self._fence(current)
                return
            if guest.open_timer is None:
                return  # opening expired or ended while the compiler was still working
            try:
                if error is not None or rules is None:
                    raise RuntimeError(str(error))
                guest.view.configuration().userContentController().addContentRuleList_(rules)
            except Exception:
                log.warning("The guest's origin rules could not be attached.", exc_info=True)
                self._problem(guest, "This view could not be protected, so nothing was loaded.", retry=True)
                return
            guest.ready = True
            self._load(guest, guest.visit["url"])

        try:
            WebKit.WKContentRuleListStore.defaultStore().\
                compileContentRuleListForIdentifier_encodedContentRuleList_completionHandler_(
                    RULE_LIST_ID, json.dumps(origin_rules(guest.visit["origin"])), compiled)
        except Exception:
            self._compiling = False
            log.warning("WebKit refused the guest's origin rules.", exc_info=True)
            self._problem(guest, "This view could not be protected, so nothing was loaded.", retry=True)

    def _load(self, guest: _Guest, url: str) -> None:
        import Foundation

        guest.loading, guest.committed, guest.navigation = True, False, None
        guest.view.setHidden_(True)
        try:
            navigation = guest.view.loadRequest_(
                Foundation.NSURLRequest.requestWithURL_(Foundation.NSURL.URLWithString_(url)))
        except Exception:
            log.warning("The guest's main request could not start.", exc_info=True)
            self._problem(guest, OPEN_FAILED, retry=True)
            return
        if guest.loading and guest.navigation is None:  # don't overwrite a delegate callback's newer state
            guest.navigation = navigation
            if navigation is None:
                self._problem(guest, OPEN_FAILED, retry=True)

    # -- WebKit's questions (main thread) --------------------------------------------------------------------
    def _mine(self, view: Any) -> _Guest | None:
        guest = self._guest
        return guest if guest is not None and view == guest.view and guest.ready else None

    def _navigation(self, view: Any, action: Any) -> int:
        guest = self._mine(view)
        if guest is None or guest.problem:
            return _CANCEL
        request, frame = action.request(), action.targetFrame()
        url = str(request.URL().absoluteString()) if request is not None and request.URL() is not None else ""
        link = request is not None and int(action.navigationType()) == _LINK_ACTIVATED and request.HTTPMethod() == "GET"
        main = frame is not None and bool(frame.isMainFrame())
        verdict = guest_navigation(url, guest.visit, main_frame=main, link=link)
        if not self._shown:
            # A same-origin transition already requested by this view may race Home. No handoff,
            # popup or download while hidden; its new document starts away before running scripts.
            return _ALLOW if frame is not None and verdict == "allow" else _CANCEL
        if verdict == "home":
            returning = self._on_home
            if self._shown and returning is not None and request.HTTPMethod() == "GET":
                from PyObjCTools import AppHelper

                AppHelper.callAfter(lambda: self._on_home is returning and self.home())
            return _CANCEL
        if hasattr(action, "shouldPerformDownload") and action.shouldPerformDownload() and (
                origin_of(url) == guest.visit["origin"] or url.startswith((f"blob:{guest.visit['origin']}/", "data:"))):
            return _DOWNLOAD  # the page's own file (``<a download>``), saved where the owner chooses
        if frame is None:
            # Permit WebKit to ask its UI delegate; it always declines creating a view. Do not open twice.
            return _ALLOW if origin_of(url) else _CANCEL
        if verdict == "browser":
            # LinkActivated alone does not positively identify a physical click. A native press confirms
            # a same-window handoff without letting page redirects run in the default browser.
            self._offer_browser(url)
        elif verdict == "block" and main:
            log.info("A guest navigation outside %s was blocked.", guest.visit["origin"])
            self._say(f"A page outside {guest.visit['origin']} was not opened here.")
        return _ALLOW if verdict == "allow" else _CANCEL

    def _response(self, view: Any, response: Any) -> int:
        guest = self._mine(view)
        if guest is None:
            return _CANCEL
        answer = response.response()
        url = str(answer.URL().absoluteString()) if answer is not None and answer.URL() is not None else ""
        if not response.isForMainFrame():
            return _ALLOW if guest_navigation(url, guest.visit, main_frame=False, link=False) == "allow" else _CANCEL
        if not guest_download(url, guest.visit):
            return _CANCEL
        disposition = ""
        if hasattr(answer, "valueForHTTPHeaderField_"):
            disposition = str(answer.valueForHTTPHeaderField_("Content-Disposition") or "")
        if response.canShowMIMEType() and not disposition.strip().lower().startswith("attachment"):
            return _ALLOW
        return _DOWNLOAD if self._shown else _CANCEL

    def _started(self, view, navigation):
        if (guest := self._mine(view)) is not None and not guest.problem:
            guest.navigation, guest.loading = navigation, True
            if not self._shown:
                hold_guest(guest.visit)

    def _committed(self, view: Any, navigation: Any) -> None:
        guest = self._mine(view)
        if guest is not None and guest.loading and navigation == guest.navigation:
            self._offer_browser("")
            guest.committed = not guest.visit.get("scope")
            if guest.committed:
                self._expose(guest)
            self._refresh()

    def _finished(self, view: Any, navigation: Any) -> None:
        guest = self._mine(view)
        if guest is None or navigation != guest.navigation or not guest.loading:
            return
        if not guest.visit.get("scope"):
            guest.loading = False
            return
        import WebKit

        def seen(result: Any) -> None:
            if self._guest is not guest or guest.navigation != navigation or not guest.loading:
                return
            if scope_mismatch(guest.visit["scope"], result):
                self._problem(guest, WRONG_INSTALLATION, retry=False)
            elif isinstance(result, str):
                guest.committed, guest.loading = True, False
                self._expose(guest)
                self._refresh()
            else:
                self._problem(guest, "Could not check this page. Return Home and try again.", retry=True)

        world = getattr(WebKit, "WKContentWorld", None)  # the page's own scripts cannot answer for the meta
        self._evaluate_guest(guest, SCOPE_SCRIPT, seen, world=world.defaultClientWorld() if world is not None else None)

    def _expose(self, guest):
        self._end_opening(guest)
        if self._shown:
            guest.presented = True
            reenter, guest.reenter = guest.reenter, False
            self._say("")
            self._evaluate_guest(guest, visibility_script(away=False, main=reenter))

    @staticmethod
    def _evaluate_guest(guest, script, report=None, *, world=None):
        def answer(value, error):
            report(value if error is None else None)

        view = guest.view
        handler = answer if report is not None else None
        if world is not None and hasattr(view, "evaluateJavaScript_inFrame_inContentWorld_completionHandler_"):
            view.evaluateJavaScript_inFrame_inContentWorld_completionHandler_(script, None, world, handler)
        else:
            view.evaluateJavaScript_completionHandler_(script, handler)

    def _failed(self, view: Any, navigation: Any, error: Any) -> None:
        guest = self._mine(view)
        if guest is None or navigation != guest.navigation or not guest.loading or error is None:
            if guest is not None and guest.open_timer is not None and error is not None:
                log.debug("Unmatched failure while opening: callback navigation=%s, current=%s, error=%s %s.",
                          navigation is not None, guest.navigation is not None, error.domain(), error.code())
            return
        domain, code = str(error.domain()), int(error.code())
        if code == -999 or (domain == "WebKitErrorDomain" and code == 102):  # cancelled, or became a download
            if guest.committed:
                guest.loading = False  # provisional cancellation leaves the checked previous document intact
                self._expose(guest)
                self._refresh()
                return
        else:
            log.info("A guest load failed: %s %s.", domain, code)
        self._problem(guest, OPEN_FAILED, retry=True)

    def _stopped(self, view: Any) -> None:
        guest = self._mine(view)
        if guest is not None:
            self._problem(guest, "This page stopped working. This computer is not affected.", retry=True)

    def _popup(self, view: Any, action: Any) -> None:
        guest = self._mine(view)
        if not self._shown or guest is None or action is None or action.targetFrame() is not None:
            return
        request = action.request()
        if request is not None and request.URL() is not None:
            # This is the creation callback, not a guess about a navigation action of type Other. Scripted
            # window.open without user activation is blocked by this guest's WKPreferences before it gets here.
            guest_popup(str(request.URL().absoluteString()), guest.visit, gesture=request.HTTPMethod() == "GET")

    def _offer_download(self, view: Any, download: Any) -> None:
        if self._shown and (guest := self._mine(view)) is not None and guest.committed and not guest.problem:
            self._offers[download] = self._save_scope
        download.setDelegate_(self._downloads)  # an authorized transfer keeps the window's delegate across visits

    def _ask(self, panel: Any, chosen: Callable[[bool], None], *, download: Any = None) -> None:
        import AppKit

        if self._chooser is not None:
            chosen(False)
            return

        def answered(result) -> None:
            if self._chooser is not pending:
                return
            self._chooser = None
            chosen(result == AppKit.NSModalResponseOK)

        pending = self._chooser = (panel, answered, download)
        try:
            panel.beginWithCompletionHandler_(answered)
        except Exception:
            log.debug("Could not open the peer's file chooser.", exc_info=True)
            answered(None)

    def _end_offers(self, download=None) -> None:
        if download is None:
            self._offers.clear()
        if self._chooser is not None and (download is None or self._chooser[2] == download):
            panel, answered, _ = self._chooser
            answered(None)  # take its completion before asking AppKit to close it
            try:
                panel.cancel_(None)
            except Exception:
                log.debug("Could not dismiss a peer's file chooser.", exc_info=True)

    def _choose(self, parameters: Any, done: Callable[[Any], None]) -> None:
        """A modeless file chooser for the guest's file input: Panic stays in reach while it is open."""
        import AppKit

        panel = AppKit.NSOpenPanel.openPanel()
        panel.setCanChooseFiles_(True)
        panel.setAllowsMultipleSelection_(bool(parameters.allowsMultipleSelection()))
        if hasattr(parameters, "allowsDirectories"):
            panel.setCanChooseDirectories_(bool(parameters.allowsDirectories()))
        self._ask(panel, lambda accepted: _call(done, panel.URLs() if accepted else None))

    def _save(self, download: Any, name: Any, done: Callable[[Any], None]) -> None:
        import AppKit
        import Foundation

        save = self._transfers[download] = _Save(self._save_scope, done)

        def reserved(result):
            if self._transfers.get(download) is not save:
                return  # no path or reservation was handed to WebKit
            paths, words = result or (None, _NOT_SAVED)
            if paths is not None:
                key = _save_name(paths[1])
                if key in self._reserved:
                    words = _SAVE_COLLISION
                else:
                    try:  # The explicit directory flag avoids NSURL probing this path on AppKit.
                        destination = Foundation.NSURL.fileURLWithPath_isDirectory_(str(paths[0]), False)
                    except Exception:
                        destination = None
                    if destination is not None:
                        save.paths = paths  # before the native completion can reenter us
                        self._reserved.add(key)
                        save.answer(destination)
                        return
                    words = _NOT_SAVED
            self._transfers.pop(download)
            save.answer()
            self._save_words(save, words)

        def chosen(accepted: bool) -> None:
            try:
                url = panel.URL() if accepted else None
                path = str(url.path() or "") if url is not None and url.isFileURL() else ""
            except Exception:
                path = ""
            if path and _disk(lambda: self._prepare_save(pathlib.Path(path)), reserved):
                return
            reserved((None, _NOT_SAVED if accepted else ""))

        try:
            panel = AppKit.NSSavePanel.savePanel()
            panel.setNameFieldStringValue_(str(name or "download"))
            folders = Foundation.NSFileManager.defaultManager().URLsForDirectory_inDomains_(
                Foundation.NSDownloadsDirectory, Foundation.NSUserDomainMask)
            if folders:
                panel.setDirectoryURL_(folders[0])
        except Exception:
            reserved(None)
        else:
            self._ask(panel, chosen, download=download)

    @staticmethod
    def _prepare_save(target):
        unavailable = "The chosen folder is not available. Download again and choose a folder."
        if not target.is_absolute() or not target.name:
            return None, unavailable
        try:
            target = target.parent.resolve(strict=True) / target.name
        except (OSError, RuntimeError):
            return None, unavailable
        if os.path.lexists(target):
            return None, _SAVE_COLLISION
        hidden = target.with_name(f".{target.name}.{uuid.uuid4().hex[:12]}.download")
        return (hidden, target), ""

    def _saved(self, download: Any, error: Any) -> None:
        self._offers.pop(download, None)
        save = self._transfers.pop(download, None)
        if save is None:
            return
        cancelled = error is not None and int(error.code()) == -999
        complete = error is None
        if save.paths is None:
            self._end_offers(download)
            save.answer()
            if not complete and not cancelled:
                self._save_words(save, _NOT_SAVED)
        else:
            hidden, target = save.paths

            def published(words):
                self._reserved.discard(_save_name(target))
                if not cancelled:
                    self._save_words(save, words or _NOT_SAVED)

            if not _disk(lambda: self._publish_save(hidden, target, complete), published):
                # Do not touch the filesystem on AppKit, even when the worker could not start.
                log.warning("The download's staging path could not be processed: %s", hidden)
                published(None)

    @staticmethod
    def _publish_save(hidden, target, complete):
        try:
            if complete:
                if refusal := publish_exclusive(hidden, target):
                    raise OSError(refusal)
                return f"Saved {target.name}."
        except FileExistsError:
            return _SAVE_COLLISION
        finally:
            with contextlib.suppress(OSError):
                hidden.unlink()  # hard-link publication leaves the hidden name; exclusive rename doesn't

    def _save_words(self, save, words):
        if words and self._shown and self._save_scope is save.scope:
            self._say(words)

    # -- the strip -------------------------------------------------------------------------------------------
    def _problem(self, guest: _Guest, words: str, *, retry: bool) -> None:
        if not self._shown:
            self._drop_guest()  # no usable document remains; don't carry an error or a replacement hold back
            return
        self._end_opening(guest)
        guest.problem, guest.retry = words, retry
        guest.committed, guest.loading, guest.navigation = False, False, None
        self._save_scope = object()  # even a retry must not show results from the failed presentation
        self._end_offers()
        self._offer_browser("")
        try:
            guest.view.stopLoading()
        except Exception:
            log.debug("The guest did not stop loading.", exc_info=True)
        self._refresh()

    def _say(self, words: str) -> None:
        status = self._widgets.get("status")
        if status is not None:
            status.setStringValue_(words)
            status.setHidden_(not words)

    def _refresh(self) -> None:
        guest = self._guest
        if guest is None or not self._widgets:
            return
        import AppKit

        if guest.problem:
            self._say(guest.problem)
        self._widgets["status"].setTextColor_(AppKit.NSColor.systemRedColor() if guest.problem
                                              else AppKit.NSColor.secondaryLabelColor())
        self._widgets["again"].setHidden_(not (guest.problem and guest.retry))
        visible = bool(self._shown and guest.ready and guest.committed and not guest.problem
                       and not (guest.reenter and guest.loading))
        guest.view.setHidden_(not visible)
        if self._shown:
            self._browser.window.makeFirstResponder_(guest.view if visible else self._widgets["home"])


def _pin(child: Any, parent: Any) -> None:
    import AppKit

    AppKit.NSLayoutConstraint.activateConstraints_([
        child.leadingAnchor().constraintEqualToAnchor_(parent.leadingAnchor()),
        child.trailingAnchor().constraintEqualToAnchor_(parent.trailingAnchor()),
        child.topAnchor().constraintEqualToAnchor_(parent.topAnchor()),
        child.bottomAnchor().constraintEqualToAnchor_(parent.bottomAnchor()),
    ])
