"""macOS in-app isolated WKWebView host for server-owned Ouroboros projects.

Mounts a genuinely unbridged ``WKWebView`` beneath a single native AppKit bar
(``← This Mac``, origin-tagged identity, status/recovery, ``×``, ``Local Panic``) while
keeping the local pywebview document, running work, and unsent draft alive hidden.
Pure URL, ``WKContentRuleList``, and origin policies live in ``launcher_remote_policy.py``.
"""

from __future__ import annotations

import json
import logging
import sys
from functools import cache
from typing import Any, Callable, Optional

from ouroboros.launcher_remote_download import RemoteDownloadManager
from ouroboros.launcher_remote_policy import (  # noqa: F401 - re-exported for callers/tests
    BOOT_PARAM_NEW_PROJECT,
    BOOT_PARAM_PROJECT,
    BOOT_PARAM_ROOM,
    BOOT_PARAM_SCOPE,
    MAX_SAFE_ROOM_ID,
    PROJECT_ENTRY_PATH,
    RULE_LIST_ID,
    WK_NAV_TYPES,
    MainThreadCallTimeout,
    RemoteSession,
    apply_live_url_state,
    build_origin_content_rules,
    can_reuse_live_session,
    canonical_committed_identity,
    classify_remote_url,
    clean_label,
    decide_auth_challenge,
    decide_navigation_policy,
    decide_popup_policy,
    decide_response_policy,
    empty_remote_status,
    evaluate_content_rules,
    format_host,
    format_identity_banner,
    format_origin,
    is_ignored_navigation_error,
    is_loopback_host,
    is_valid_explicit_project_id,
    parse_origin_key,
    parse_project_room_id,
    reset_session_for_target,
    run_scheduled_call,
    sanitize_url_for_log,
    timeout_response,
    validate_remote_entry_url,
    verify_local_bridge_caller,
)

log = logging.getLogger("launcher.remote_view")

_MACOS = sys.platform == "darwin"
_DOUBLE_CLICK_SETTING = "AppleActionOnDoubleClick"
_classes: dict[str, Any] = {}


def _build_isolated_wkwebview_config(webkit_module: Any) -> tuple[Any, Any]:
    """Fresh unbridged WKWebViewConfiguration: nonPersistentDataStore, empty controller, no popups."""
    config = webkit_module.WKWebViewConfiguration.alloc().init()
    datastore = webkit_module.WKWebsiteDataStore.nonPersistentDataStore()
    config.setWebsiteDataStore_(datastore)
    config.setUserContentController_(webkit_module.WKUserContentController.alloc().init())
    pool_cls = getattr(webkit_module, "WKProcessPool", None)
    if pool_cls is not None:
        try:
            config.setProcessPool_(pool_cls.alloc().init())
        except Exception:
            log.debug("WKProcessPool allocation skipped.", exc_info=True)
    prefs = config.preferences()
    if hasattr(prefs, "setJavaScriptCanOpenWindowsAutomatically_"):
        prefs.setJavaScriptCanOpenWindowsAutomatically_(False)
    return config, datastore


@cache
def _copy_wk_completion(arg_types: tuple[bytes, ...]):
    """Bind Apple's Block_copy with the signature of this WebKit completion.

    System WebKit may supply a block without an embedded signature, even for a
    delegate whose PyObjC selector metadata names the full callable. A raw call
    then raises out of Cocoa and terminates the app. Use the public Blocks ABI
    and PyObjC's metadata loader, not a private method-signature constructor.
    """
    import objc

    spec = {"retval": {"type": b"v"}, "arguments": {
        i: {"type": t} for i, t in enumerate((b"^v", *arg_types))}}
    functions = {}
    objc.loadBundleFunctions(None, functions, [("_Block_copy", b"@?@", "",
        {"retval": {"callable": spec, "already_retained": True}})], skip_undefined=False)
    return functions["_Block_copy"]


def _wk_completion(handler, types: tuple[bytes, ...]):
    return handler if handler.__block_signature__ is not None else _copy_wk_completion(types)(handler)


def _ensure_objc_classes() -> dict[str, Any]:
    if _classes:
        return _classes
    import AppKit
    import Foundation
    import objc
    import WebKit  # noqa: F401 - loads WebKit protocols metadata

    protocols = []
    for name in ("WKNavigationDelegate", "WKUIDelegate"):
        try:
            protocols.append(objc.protocolNamed(name))
        except objc.error:
            log.debug("Protocol %s unavailable in PyObjC metadata.", name)

    class OuroborosRemoteNavDelegate(Foundation.NSObject, protocols=protocols):
        def webView_decidePolicyForNavigationAction_decisionHandler_(self, webview, action, handler):
            owner = getattr(self, "owner", None)
            download = owner._downloads.decide_navigation_action(owner._session, webview, action) if owner else None
            policy = download if download is not None else int(bool(owner and owner._on_decide_navigation(webview, action)))
            _wk_completion(handler, (b"q",))(policy)

        def webView_decidePolicyForNavigationResponse_decisionHandler_(self, webview, response, handler):
            owner = getattr(self, "owner", None)
            policy = 0
            if owner is not None and owner._on_decide_response(webview, response):
                policy = owner._downloads.decide_navigation_response(owner._session, webview, response)
            _wk_completion(handler, (b"q",))(policy)

        def webView_navigationAction_didBecomeDownload_(self, webview, _action, download):
            if (owner := getattr(self, 'owner', None)) is not None:
                owner._attach_download(webview, download)

        def webView_navigationResponse_didBecomeDownload_(self, webview, _response, download):
            if (owner := getattr(self, 'owner', None)) is not None:
                owner._attach_download(webview, download)

        def webView_didStartProvisionalNavigation_(self, webview, _nav):
            if (owner := getattr(self, "owner", None)) is not None:
                owner._on_did_start(webview)

        def webView_didCommitNavigation_(self, webview, _nav):
            if (owner := getattr(self, "owner", None)) is not None:
                owner._on_did_commit(webview)

        def webView_didFinishNavigation_(self, webview, _nav):
            if (owner := getattr(self, "owner", None)) is not None:
                owner._on_did_finish(webview)

        def webView_didFailProvisionalNavigation_withError_(self, webview, _nav, error):
            if (owner := getattr(self, "owner", None)) is not None:
                owner._on_did_fail(webview, error)

        def webView_didFailNavigation_withError_(self, webview, _nav, error):
            if (owner := getattr(self, "owner", None)) is not None:
                owner._on_did_fail(webview, error)

        def webViewWebContentProcessDidTerminate_(self, webview):
            if (owner := getattr(self, "owner", None)) is not None:
                owner._on_process_terminated(webview)

        def webView_didReceiveAuthenticationChallenge_completionHandler_(self, _wv, challenge, handler):
            owner = getattr(self, "owner", None)
            _wk_completion(handler, (b"q", b"@"))(owner._on_auth_challenge(challenge) if owner is not None else 3, None)

        def webView_createWebViewWithConfiguration_forNavigationAction_windowFeatures_(self, wv, _cfg, action, _feat):
            if (owner := getattr(self, "owner", None)) is not None:
                owner._on_create_popup(wv, action)
            return None

        def observeValueForKeyPath_ofObject_change_context_(self, key_path, obj, _change, _context):
            if str(key_path or "") == "URL":
                if (owner := getattr(self, "owner", None)) is not None:
                    owner._on_url_changed(obj)

    class OuroborosRemoteActions(Foundation.NSObject):
        def returnToLocal_(self, _sender):
            if (owner := getattr(self, "owner", None)) is not None:
                owner.show_local()

        def retryRemote_(self, _sender):
            if (owner := getattr(self, "owner", None)) is not None:
                owner.retry_get_entry()

        def openHome_(self, _sender):
            if (owner := getattr(self, "owner", None)) is not None:
                owner.open_server_home()

        def closeRemote_(self, _sender):
            if (owner := getattr(self, "owner", None)) is not None:
                owner.close_view()

        def localPanic_(self, _sender):
            if (owner := getattr(self, "owner", None)) is not None:
                owner._trigger_local_panic()

    class OuroborosRemoteBar(AppKit.NSView):
        def drawRect_(self, rect):
            AppKit.NSColor.windowBackgroundColor().setFill()
            AppKit.NSRectFill(rect)

        def mouseDown_(self, event):
            native = self.window()
            if native is None:
                return
            if event.clickCount() == 2:
                action = Foundation.NSUserDefaults.standardUserDefaults().stringForKey_(_DOUBLE_CLICK_SETTING)
                if action is None or action == "Maximize":
                    native.performZoom_(None)
                elif action == "Minimize":
                    native.performMiniaturize_(None)
                elif action == "Fill" and native.respondsToSelector_("_zoomFill:"):
                    native._zoomFill_(None)
                return
            native.performWindowDragWithEvent_(event)

    class OuroborosRemoteSurface(AppKit.NSView):
        def drawRect_(self, rect):
            AppKit.NSColor.windowBackgroundColor().setFill()
            AppKit.NSRectFill(rect)

    _classes.update(
        nav_delegate=OuroborosRemoteNavDelegate,
        actions=OuroborosRemoteActions,
        bar=OuroborosRemoteBar,
        surface=OuroborosRemoteSurface,
    )
    return _classes


def _webview_of(window: Any) -> Any:
    from webview.platforms.cocoa import BrowserView

    return BrowserView.instances[window.uid].webview


def _dispatch_main_async(fn: Callable[[], None]) -> None:
    from PyObjCTools import AppHelper

    AppHelper.callAfter(fn)


def _run_on_main(fn: Callable[[], Any], *, timeout: float = 5.0, finish_grace: float = 2.0) -> Any:
    import AppKit
    from PyObjCTools import AppHelper

    if AppKit.NSThread.isMainThread():
        return fn()
    return run_scheduled_call(AppHelper.callAfter, fn, timeout=timeout, finish_grace=finish_grace)


def _webview_url_str(webview: Any) -> str:
    if webview is None:
        return ""
    try:
        url = webview.URL()
        return str(url.absoluteString()) if url is not None else ""
    except Exception:
        return ""


class RemoteServerView:
    """In-window macOS isolated WKWebView controller with a single trusted AppKit bar."""

    def __init__(self, *, on_panic: Optional[Callable[[str], None]] = None,
                 local_port: Optional[Callable[[], Optional[int]]] = None,
                 on_guest_view: Optional[Callable[[Any], None]] = None) -> None:
        self._on_panic = on_panic
        self._on_guest_view = on_guest_view
        self._local_port = local_port or (lambda: None)
        self._window = self._native = self._local_webview = None
        self._attach_reason = "not_macos" if not _MACOS else "not_ready"
        self._ready = self._closed = False
        self._seq = 0
        self._session: Optional[RemoteSession] = None
        self._container = self._bar = self._bar_leading = self._bar_height = self._content_slot = self._actions = None
        self._widgets: dict[str, Any] = {}
        self._observers: list[Any] = []
        self._compiling_rules = False

        self._downloads = RemoteDownloadManager(get_session=lambda: self._session, on_status=self._download_status,
                                                is_closed=lambda: self._closed, wrap_completion=_wk_completion)

    @property
    def supported(self) -> bool:
        return bool(_MACOS and self._ready and not self._closed)

    def capability(self) -> dict[str, Any]:
        """Distinct platform support vs live readiness (unknown/unavailable is never 'unsupported')."""
        if not _MACOS:
            return {"supported": False, "ready": False, "reason": "not_macos"}
        if self._closed:
            return {"supported": True, "ready": False, "reason": "closed"}
        if not self._ready:
            return {"supported": True, "ready": False, "reason": self._attach_reason or "not_ready"}
        return {"supported": True, "ready": True, "reason": ""}

    def attach(self, window: Any) -> None:
        if not _MACOS or window is None:
            return
        self._window = window
        window.events.before_show += self._before_show
        window.events.closed += self._on_window_closed

    def _before_show(self) -> None:
        native = getattr(self._window, "native", None)
        if native is None:
            self._attach_reason = "window_missing"
            return
        try:
            self._local_webview = _webview_of(self._window)
        except Exception:
            self._attach_reason = "attach_failed"
            log.warning("Remote server view unavailable: local WKWebView not reachable.", exc_info=True)
            return
        self._native, self._ready, self._attach_reason = native, True, ""
        try:
            import AppKit

            center = AppKit.NSNotificationCenter.defaultCenter()
            for name in ("NSWindowDidEnterFullScreenNotification", "NSWindowDidExitFullScreenNotification"):
                self._observers.append(
                    center.addObserverForName_object_queue_usingBlock_(name, native, None, lambda _n: self._sync_bar_insets())
                )
        except Exception:
            log.debug("Full-screen bar inset observer unavailable.", exc_info=True)

    def _on_window_closed(self) -> None:
        self._closed, self._ready = True, False
        observers, self._observers = self._observers, []
        if observers:
            try:
                import AppKit

                center = AppKit.NSNotificationCenter.defaultCenter()
                for token in observers:
                    center.removeObserver_(token)
            except Exception:
                log.debug("Remote server view observers not released.", exc_info=True)
        try:
            _run_on_main(self._teardown_session_on_main, timeout=2.0, finish_grace=0.5)
        except Exception:
            log.debug("Remote server view teardown skipped on close.", exc_info=True)

    def status(self) -> dict[str, Any]:
        cap = self.capability()
        session = self._session
        if not cap["ready"] or session is None:
            return empty_remote_status(cap["supported"], cap["ready"])
        return session.public_dict(supported=cap["supported"], ready=cap["ready"])

    def _call_main_action(self, fn: Callable[[], dict[str, Any]], *, action_label: str, error_text: str) -> dict[str, Any]:
        try:
            return _run_on_main(fn)
        except MainThreadCallTimeout as exc:
            log.warning("Timed out %s (started=%s).", action_label, exc.started)
            return timeout_response(exc, action_label=action_label)
        except Exception as exc:
            log.warning("Could not complete %s (%s).", action_label, type(exc).__name__, exc_info=True)
            return {"ok": False, "unsupported": False, "reason": "ui_thread_error", "error": error_text}

    def open_url(self, raw_url: str, label: str = "") -> dict[str, Any]:
        cap = self.capability()
        if not cap["supported"]:
            return {"ok": False, "unsupported": True, "reason": "not_macos", "error": "In-app remote server view is available only in the macOS desktop app."}
        if not cap["ready"]:
            return {"ok": False, "unsupported": False, "unavailable": True, "reason": cap["reason"], "error": "The macOS in-app server view is temporarily unavailable. Try again in a moment."}
        local_port = self._current_local_port()
        if local_port is None:
            return {"ok": False, "unsupported": False, "reason": "local_port_unknown", "error": "Could not verify the local Ouroboros port; remote view refused."}
        checked = validate_remote_entry_url(raw_url, local_port=local_port)
        if not checked["ok"]:
            return {"ok": False, "unsupported": False, "reason": checked.get("reason", "invalid_url"), "error": checked["error"]}
        return self._call_main_action(
            lambda: self._open_on_main(checked, clean_label(label), local_port),
            action_label="opening the remote server view",
            error_text="Could not open the remote server view on this Mac.",
        )

    def _call_ready_action(self, fn: Callable[[], dict[str, Any]], *, action_label: str, error_text: str) -> dict[str, Any]:
        cap = self.capability()
        if not cap["supported"]:
            return {"ok": False, "unsupported": True}
        if not cap["ready"]:
            return {"ok": False, "unsupported": False, "unavailable": True}
        return self._call_main_action(fn, action_label=action_label, error_text=error_text)

    def show_local(self) -> dict[str, Any]:
        return self._call_ready_action(self._show_local_on_main, action_label="returning to this Mac", error_text="Could not return to this Mac.")

    def close_view(self) -> dict[str, Any]:
        return self._call_ready_action(self._close_on_main, action_label="closing the remote server view", error_text="Could not close the remote server view.")

    def local_bridge_action(self, action: str) -> dict[str, Any]:
        """JS callers share one origin check at execution. Native bar/menu actions do not depend on JS."""
        if action == 'status' and not self.supported:
            return self.status()  # capability only, before a guest exists

        def perform():
            if not verify_local_bridge_caller(self._local_window_url_on_main(), self._current_local_port()):
                return {'ok': False, 'reason': 'caller_origin_mismatch', 'error': 'Use the local Ouroboros window.'}
            if action == 'status':
                return self.status()
            if action == 'close':
                return self._close_on_main()
            if action == 'local':
                return self._show_local_on_main()
            session = self._session
            if action != 'resume' or session is None:
                return {'ok': False, 'error': 'No remote view to resume.'}
            if session.phase == 'connected':
                self._refresh_live_url_on_main(session)
            self._present_remote_on_main(session)  # deliberately no navigation: keep the remote draft
            return {'ok': True, **self.status()}

        return self._call_ready_action(perform, action_label='accessing the server view', error_text='Could not access the server view.')

    def retry_get_entry(self) -> None:
        """Explicit safe GET to the canonical requested entry URL (never ``WKWebView.reload()``)."""
        session = self._session
        if session is None or session.webview is None:
            return
        if not session.filter_installed:
            self._install_origin_filter_on_main(session)
            return
        if session.phase == "connected":
            self._refresh_live_url_on_main(session, update_requested=True, fail_on_foreign=True)
            if session.phase == "error":
                return
        session.offer_home = session.pending_safe_get = False
        self._load_get_url(session, session.requested_entry_url or f"{session.origin}/")
        self._sync_bar()

    def open_server_home(self) -> None:
        session = self._session
        if session is None or session.webview is None:
            return
        home_url = f"{session.origin}/"
        reset_session_for_target(session, target_url=home_url, target_kind="server", project_id="")
        if not session.filter_installed:
            self._install_origin_filter_on_main(session)
            return
        self._load_get_url(session, home_url)
        self._sync_bar()

    def _trigger_local_panic(self) -> None:
        if self._on_panic is not None:
            self._on_panic("remote_view_bar")

    def _current_local_port(self) -> Optional[int]:
        try:
            port = self._local_port()
            if port is None or isinstance(port, bool):
                return None
            num = int(port)
            return num if 1 <= num <= 65535 else None
        except Exception:
            return None

    def _local_window_url_on_main(self) -> str:
        return _webview_url_str(self._local_webview)

    def _open_on_main(self, checked: dict[str, Any], label: str, local_port: int) -> dict[str, Any]:
        if self._closed or self._native is None or self._local_webview is None:
            return {"ok": False, "unsupported": False, "unavailable": True, "error": "The main window is not ready."}
        if not verify_local_bridge_caller(self._local_window_url_on_main(), local_port):
            return {"ok": False, "unsupported": False, "reason": "caller_origin_mismatch", "error": "Remote view can only be opened from this local Ouroboros app."}

        self._ensure_chrome_on_main()
        target_url, target_kind, origin_key, existing = checked["url"], checked["kind"], checked["origin_key"], self._session

        if existing is not None and existing.origin_key == origin_key and existing.webview is not None and existing.filter_installed:
            loaded = _webview_url_str(existing.webview)
            live_foreign = bool(loaded and loaded.lower() not in ("about:blank", "about:srcdoc") and not classify_remote_url(existing.origin_key, loaded)["same_origin"])
            if not live_foreign:
                actual = self._refresh_live_url_on_main(existing, update_requested=(existing.phase == "connected"), fail_on_foreign=False)
                if can_reuse_live_session(existing, actual, target_kind=target_kind, target_url=target_url):
                    if label:
                        existing.label, existing.label_bound_url = label, (target_url if target_kind == "project" else "")
                    elif target_kind == "server" and existing.label_bound_url:
                        existing.label = existing.label_bound_url = ""
                    self._present_remote_on_main(existing)
                    return {"ok": True, "reused": True, "navigated": False, **existing.public_dict(supported=True, ready=True)}
                reset_session_for_target(existing, target_url=target_url, target_kind=target_kind, project_id=checked["project_id"], label=label)
                self._load_get_url(existing, target_url)
                self._present_remote_on_main(existing)
                return {"ok": True, "reused": True, "navigated": True, **existing.public_dict(supported=True, ready=True)}

        self._teardown_session_on_main()
        session = self._create_session_on_main(checked, label)
        self._session = session
        self._present_remote_on_main(session)
        self._install_origin_filter_on_main(session)
        if session.phase == "error":
            return {"ok": False, "unsupported": False, "reason": "network_filter_unavailable", "error": session.status_text, **session.public_dict(supported=True, ready=True)}
        return {"ok": True, "reused": False, "navigated": True, **session.public_dict(supported=True, ready=True)}

    def _create_session_on_main(self, checked: dict[str, Any], label: str) -> RemoteSession:
        import WebKit

        classes = _ensure_objc_classes()
        config, datastore = _build_isolated_wkwebview_config(WebKit)
        wv = WebKit.WKWebView.alloc().initWithFrame_configuration_(self._content_slot.bounds(), config)
        wv.setTranslatesAutoresizingMaskIntoConstraints_(False)
        wv.setHidden_(True)
        delegate = classes["nav_delegate"].alloc().init()
        delegate.owner = self
        wv.setNavigationDelegate_(delegate)
        wv.setUIDelegate_(delegate)
        url_observed = False
        if hasattr(wv, "addObserver_forKeyPath_options_context_"):
            try:
                wv.addObserver_forKeyPath_options_context_(delegate, "URL", 1, 0)
                url_observed = True
            except Exception:
                log.debug("WKWebView URL KVO observer unavailable.", exc_info=True)
        self._content_slot.addSubview_(wv)
        self._pin_edges(wv, self._content_slot)
        if self._on_guest_view is not None:
            self._on_guest_view(wv)

        self._seq += 1
        target_url, target_kind = checked["url"], checked["kind"]
        return RemoteSession(
            token=self._seq, origin=checked["origin"], origin_key=checked["origin_key"],
            host=checked["host"], entry_url=target_url, requested_entry_url=target_url,
            requested_kind=target_kind, label=label, label_bound_url=(target_url if target_kind == "project" else ""),
            project_id=checked["project_id"], active=True, phase="preparing", filter_installed=False,
            status_text="Preparing network isolation…", url_observed=url_observed,
            webview=wv, delegate=delegate, datastore=datastore,
        )

    def _install_origin_filter_on_main(self, session: RemoteSession) -> None:
        """Compile and attach WKContentRuleList BEFORE loading any remote request; fail visibly closed."""
        import WebKit

        session.phase, session.filter_installed, session.status_text, session.status_tone, session.offer_home = (
            "preparing", False, "Preparing network isolation…", "meta", False
        )
        if session.webview is not None:
            session.webview.setHidden_(True)
        self._sync_bar()

        store_cls = getattr(WebKit, "WKContentRuleListStore", None)
        store = store_cls.defaultStore() if store_cls is not None and hasattr(store_cls, "defaultStore") else None
        if store is None or not hasattr(store, "compileContentRuleListForIdentifier_encodedContentRuleList_completionHandler_"):
            self._fail_closed(session, "WebKit network allowlist is unavailable on this system; remote page was not loaded.")
            return

        # Keep one compiled name, not a cache per server/port. Serial compilation
        # means a stale completion can only trigger work for the current view;
        # attach the actual returned object, never look a policy up by its name.
        if self._compiling_rules:
            return
        self._compiling_rules = True

        def compiled(rule_list, error):
            self._compiling_rules = False
            if self._closed or self._session is None:
                return
            if self._session is not session:
                self._install_origin_filter_on_main(self._session)
                return
            if error is not None or rule_list is None:
                self._fail_closed(session, "Could not install WebKit origin allowlist; remote page was not loaded.")
                return
            try:
                session.webview.configuration().userContentController().addContentRuleList_(rule_list)
            except Exception:
                log.warning("WKContentRuleList attachment failed.", exc_info=True)
                self._fail_closed(session, "Could not attach WebKit origin allowlist; remote page was not loaded.")
                return
            session.filter_installed = True
            self._load_get_url(session, session.requested_entry_url)
            self._sync_bar()
            self._notify_local_page()

        try:
            store.compileContentRuleListForIdentifier_encodedContentRuleList_completionHandler_(
                RULE_LIST_ID, json.dumps(build_origin_content_rules(session.origin_key)), compiled)
        except Exception:
            self._compiling_rules = False
            log.warning("WKContentRuleListStore refused compilation.", exc_info=True)
            self._fail_closed(session, "Could not start WebKit origin allowlist; remote page was not loaded.")

    def _load_get_url(self, session: RemoteSession, url: str) -> None:
        import Foundation

        if not session.filter_installed or session.webview is None:
            self._fail_closed(session, "Origin network allowlist is not active; remote page was not loaded.")
            return
        ns_url = Foundation.NSURL.URLWithString_(url)
        if ns_url is None:
            self._fail_closed(session, "Could not parse the server address.")
            return
        session.phase, session.status_text, session.status_tone = "loading", "Loading…", "meta"
        session.webview.setHidden_(True)  # the former document may still be on screen until commit
        session.webview.loadRequest_(Foundation.NSURLRequest.requestWithURL_(ns_url))

    def _fail_closed(self, session: RemoteSession, message: str, *, offer_home: bool = False) -> None:
        session.phase, session.status_text, session.status_tone, session.offer_home = "error", message, "error", offer_home
        if session.webview is not None:
            try:
                session.webview.stopLoading()
                session.webview.setHidden_(True)
            except Exception:
                log.debug("Could not stop/hide failed remote WKWebView.", exc_info=True)
        self._sync_bar()
        self._notify_local_page()

    def _present_remote_on_main(self, session: RemoteSession) -> None:
        session.active = True
        content_view = self._native.contentView()
        # pywebview 5.4 normally makes its local WKWebView the NSWindow's
        # content view. Make the two views siblings before hiding the local one:
        # hiding their shared ancestor would also hide the guest and Local Panic.
        if content_view == self._local_webview:
            import AppKit

            content_view = AppKit.NSView.alloc().initWithFrame_(self._local_webview.frame())
            self._native.setContentView_(content_view)
            self._local_webview.setTranslatesAutoresizingMaskIntoConstraints_(False)
            content_view.addSubview_(self._local_webview)
            self._pin_edges(self._local_webview, content_view)
        if self._container.superview() is not content_view:
            content_view.addSubview_(self._container)
            self._pin_edges(self._container, content_view)
        self._local_webview.setHidden_(True)
        self._container.setHidden_(False)
        self._sync_bar_insets()
        self._sync_bar()
        responder = session.webview if (session.webview is not None and not session.webview.isHidden()) else self._widgets.get("back")
        if responder is not None:
            self._native.makeFirstResponder_(responder)
        self._notify_local_page()

    def _show_local_on_main(self) -> dict[str, Any]:
        self._downloads.dismiss_pending_chooser()
        if self._session is not None:
            if self._session.phase in ("loading", "connected"):
                self._refresh_live_url_on_main(self._session, update_requested=(self._session.phase == "connected"), fail_on_foreign=True)
            self._session.active = False
        if self._container is not None:
            self._container.setHidden_(True)
        if self._local_webview is not None:
            self._local_webview.setHidden_(False)
            if self._native is not None:
                self._native.makeFirstResponder_(self._local_webview)
        self._notify_local_page()
        return {"ok": True, **self.status()}

    def _close_on_main(self) -> dict[str, Any]:
        self._teardown_session_on_main()
        return self._show_local_on_main()

    def _teardown_session_on_main(self) -> None:
        self._downloads.teardown()
        session, self._session = self._session, None
        if session is None:
            return
        if self._on_guest_view is not None:
            self._on_guest_view(None)
        if session.url_observed and session.webview is not None and session.delegate is not None:
            try:
                if hasattr(session.webview, "removeObserver_forKeyPath_context_"):
                    session.webview.removeObserver_forKeyPath_context_(session.delegate, "URL", 0)
                elif hasattr(session.webview, "removeObserver_forKeyPath_"):
                    session.webview.removeObserver_forKeyPath_(session.delegate, "URL")
            except Exception:
                log.debug("WKWebView URL KVO observer removal raised.", exc_info=True)
            session.url_observed = False
        if session.webview is not None:
            try:
                session.webview.stopLoading()
                session.webview.setNavigationDelegate_(None)
                session.webview.setUIDelegate_(None)
                session.webview.removeFromSuperview()
            except Exception:
                log.debug("Remote WKWebView teardown raised.", exc_info=True)
        if session.delegate is not None:
            session.delegate.owner = None
        session.webview = session.delegate = session.datastore = None

    def _refresh_live_url_on_main(
        self, session: RemoteSession, *, update_requested: bool = True, fail_on_foreign: bool = True, notify_local: bool = False
    ) -> Optional[dict[str, Any]]:
        loaded = _webview_url_str(session.webview)
        is_blank = not loaded or loaded.lower() in ("about:blank", "about:srcdoc")
        if is_blank:
            if session.phase != "connected":
                return None
            actual, update_requested, ret = {"same_origin": True, "kind": "other", "entry_url": f"{session.origin}/", "project_id": ""}, False, None
        else:
            actual = classify_remote_url(session.origin_key, loaded)
            if not actual["same_origin"]:
                if fail_on_foreign:
                    log.warning("Remote view refused unexpected live origin: %s", sanitize_url_for_log(loaded))
                    self._fail_closed(session, f"Blocked unexpected origin outside {session.origin}.", offer_home=True)
                return None
            ret = actual
        if apply_live_url_state(session, actual, update_requested=update_requested):
            self._sync_bar()
            if notify_local:
                self._notify_local_page()
        return ret

    def _on_url_changed(self, webview: Any) -> None:
        session = self._session
        if session is None or webview is not session.webview or session.phase in ("preparing", "error"):
            return
        self._refresh_live_url_on_main(session, update_requested=(session.phase == "connected"), fail_on_foreign=True, notify_local=True)

    def _finish_safe_get_replacement_on_main(self, token: int) -> None:
        session = self._session
        if self._closed or session is None or session.token != token or not session.pending_safe_get:
            return
        session.pending_safe_get = False
        if not session.filter_installed or session.webview is None:
            return
        session.offer_home = False
        self._load_get_url(session, session.requested_entry_url or f"{session.origin}/")
        self._sync_bar()

    def _notify_local_page(self) -> None:
        if self._closed or self._local_webview is None:
            return
        try:
            self._local_webview.evaluateJavaScript_completionHandler_(
                f"window.dispatchEvent(new CustomEvent('ouro:remote-view-state', {{ detail: {json.dumps(self.status())} }}));",
                None,
            )
        except Exception:
            log.debug("Could not dispatch remote-view state to local page.", exc_info=True)

    def _on_decide_navigation(self, webview: Any, action: Any) -> bool:
        session = self._session
        if session is None or webview is not session.webview or not session.filter_installed:
            return False
        target_frame = action.targetFrame()
        is_main = bool(target_frame is None or target_frame.isMainFrame())
        req = action.request()
        url = str(req.URL().absoluteString()) if req is not None and req.URL() is not None else ""
        nav_type = WK_NAV_TYPES.get(int(action.navigationType()), "other")
        raw_method = req.HTTPMethod() if req is not None and hasattr(req, "HTTPMethod") else ""
        http_method = str(raw_method or "").strip().upper()
        decision = decide_navigation_policy(
            session.origin_key, url, is_main_frame=is_main, navigation_type=nav_type, http_method=http_method
        )
        if not decision["allow"]:
            if is_main and decision.get("replace_with_get"):
                log.info("Remote view replaced WK %s with safe GET: %s", decision["reason"], sanitize_url_for_log(url))
                if session.phase == "connected":
                    self._refresh_live_url_on_main(session, update_requested=True, fail_on_foreign=True)
                    if session.phase == "error":
                        return False
                session.offer_home = False
                session.phase, session.status_text, session.status_tone = "loading", "Loading…", "meta"
                if not session.pending_safe_get:
                    session.pending_safe_get = True
                    token = session.token
                    _dispatch_main_async(lambda: self._finish_safe_get_replacement_on_main(token))
                self._sync_bar()
                return False
            log.info("Remote view blocked navigation (%s): %s", decision["reason"], sanitize_url_for_log(url))
            if is_main and decision["message"]:
                session.status_text, session.status_tone = decision["message"], "warn"
                self._sync_bar()
        return bool(decision["allow"])

    def _on_decide_response(self, webview: Any, response: Any) -> bool:
        session = self._session
        if session is None or webview is not session.webview or not session.filter_installed:
            return False
        is_main = bool(response.isForMainFrame())
        resp = response.response()
        status_code = int(resp.statusCode()) if hasattr(resp, "statusCode") else 200
        url = str(resp.URL().absoluteString()) if resp is not None and resp.URL() is not None else ""
        decision = decide_response_policy(session.origin_key, url, status_code, is_main_frame=is_main)
        if not decision["allow"]:
            log.info("Remote view blocked response (%s, HTTP %d): %s", decision["kind"], status_code, sanitize_url_for_log(url))
            if is_main:
                self._fail_closed(session, decision["message"], offer_home=bool(decision["home_url"]))
        return bool(decision["allow"])

    def _download_status(self, session: RemoteSession, text: str, tone: str) -> None:
        if self._session is session:
            session.status_text, session.status_tone = text, tone
            self._sync_bar()

    def _attach_download(self, webview: Any, download: Any) -> None:
        session = self._session
        if session and session.webview is webview and session.phase == 'loading' and session.filter_installed:
            session.phase = 'connected'  # the previous document remains onscreen
        self._downloads.attach_download(session, webview, download)

    def _on_did_start(self, webview: Any) -> None:
        session = self._session
        if session is None or webview is not session.webview:
            return
        session.phase, session.status_text, session.status_tone = "loading", "Loading…", "meta"
        self._sync_bar()

    def _on_did_commit(self, webview: Any) -> None:
        self._commit_or_finish(webview, finished=False)

    def _on_did_finish(self, webview: Any) -> None:
        self._commit_or_finish(webview, finished=True)

    def _commit_or_finish(self, webview: Any, *, finished: bool) -> None:
        session = self._session
        if session is None or webview is not session.webview:
            return
        loaded = _webview_url_str(webview)
        actual = classify_remote_url(session.origin_key, loaded)
        if not actual["same_origin"]:
            log.warning("Remote view refused unexpected committed origin: %s", sanitize_url_for_log(loaded))
            self._fail_closed(session, f"Blocked unexpected origin outside {session.origin}.", offer_home=True)
            return
        session.pending_safe_get = False
        apply_live_url_state(session, actual, update_requested=True)
        session.phase, session.offer_home = "connected", False
        if (finished and session.status_tone != "warn") or session.status_tone == "error":
            session.status_text, session.status_tone = "", "meta"
        self._sync_bar()
        self._notify_local_page()

    def _on_did_fail(self, webview: Any, error: Any) -> None:
        session = self._session
        if session is None or webview is not session.webview:
            return
        domain = str(error.domain()) if error is not None else ""
        code = int(error.code()) if error is not None else 0
        if is_ignored_navigation_error(domain, code):
            # WebKit may report the cancelled request after the new GET starts.
            # This cancellation does not describe the new navigation.
            return
        session.pending_safe_get = False
        desc = str(error.localizedDescription()) if error is not None else "Connection failed."
        offer_home = (session.requested_entry_url or session.entry_url) != f"{session.origin}/"
        self._fail_closed(session, f"Could not reach {session.origin}: {desc}", offer_home=offer_home)

    def _on_process_terminated(self, webview: Any) -> None:
        session = self._session
        if session is None or webview is not session.webview:
            return
        session.pending_safe_get = False
        offer_home = (session.requested_entry_url or session.entry_url) != f"{session.origin}/"
        self._fail_closed(session, f"Remote view for {session.origin} stopped unexpectedly. Your Mac session is intact.", offer_home=offer_home)

    def _on_auth_challenge(self, challenge: Any) -> int:
        space = challenge.protectionSpace() if challenge is not None else None
        disposition = decide_auth_challenge(str(space.authenticationMethod()) if space is not None else "")
        try:
            import Foundation

            return int(getattr(Foundation, "NSURLSessionAuthChallengePerformDefaultHandling", 1)) if disposition == "perform_default" else int(getattr(Foundation, "NSURLSessionAuthChallengeRejectProtectionSpace", 3))
        except Exception:
            return 1 if disposition == "perform_default" else 3

    def _on_create_popup(self, webview: Any, action: Any) -> None:
        session = self._session
        if session is None or webview is not session.webview or not session.filter_installed:
            return
        req = action.request() if action is not None else None
        url = str(req.URL().absoluteString()) if req is not None and req.URL() is not None else ""
        decision = decide_popup_policy(session.origin_key, url)
        if decision["action"] == "navigate_in_place":
            self._load_get_url(session, decision["url"])
        else:
            log.info("Remote view blocked popup: %s", sanitize_url_for_log(url))
            session.status_text, session.status_tone = decision["message"], "warn"
            self._sync_bar()

    @staticmethod
    def _pin_edges(child: Any, parent: Any) -> None:
        import AppKit

        AppKit.NSLayoutConstraint.activateConstraints_([
            child.leadingAnchor().constraintEqualToAnchor_(parent.leadingAnchor()),
            child.trailingAnchor().constraintEqualToAnchor_(parent.trailingAnchor()),
            child.topAnchor().constraintEqualToAnchor_(parent.topAnchor()),
            child.bottomAnchor().constraintEqualToAnchor_(parent.bottomAnchor()),
        ])

    def _ensure_chrome_on_main(self) -> None:
        if self._container is not None:
            return
        import AppKit

        classes = _ensure_objc_classes()
        actions = classes["actions"].alloc().init()
        actions.owner = self
        self._actions = actions

        container = classes["surface"].alloc().initWithFrame_(self._native.contentView().bounds())
        container.setTranslatesAutoresizingMaskIntoConstraints_(False)
        container.setHidden_(True)

        bar = classes["bar"].alloc().initWithFrame_(((0, 0), (100, 44)))
        bar.setTranslatesAutoresizingMaskIntoConstraints_(False)
        divider = AppKit.NSBox.alloc().initWithFrame_(((0, 0), (100, 1)))
        divider.setBoxType_(AppKit.NSBoxSeparator)
        divider.setTranslatesAutoresizingMaskIntoConstraints_(False)
        content_slot = AppKit.NSView.alloc().initWithFrame_(((0, 0), (100, 100)))
        content_slot.setTranslatesAutoresizingMaskIntoConstraints_(False)

        def make_btn(title: str, sel: str, tip: str, *, panic: bool = False) -> Any:
            btn = AppKit.NSButton.buttonWithTitle_target_action_(title, actions, sel)
            btn.setBezelStyle_(AppKit.NSBezelStyleRounded)
            btn.setControlSize_(AppKit.NSControlSizeRegular)
            btn.setFont_(AppKit.NSFont.systemFontOfSize_weight_(12.5, AppKit.NSFontWeightSemibold))
            btn.setToolTip_(tip)
            if panic and hasattr(btn, "setBezelColor_"):
                btn.setBezelColor_(AppKit.NSColor.systemRedColor())
                btn.setContentTintColor_(AppKit.NSColor.whiteColor())
            return btn

        def make_label(size: float, weight: Any, color: Any) -> Any:
            lbl = AppKit.NSTextField.labelWithString_("")
            lbl.setFont_(AppKit.NSFont.systemFontOfSize_weight_(size, weight))
            lbl.setTextColor_(color)
            lbl.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
            lbl.setMaximumNumberOfLines_(1)
            lbl.setContentCompressionResistancePriority_forOrientation_(250.0, AppKit.NSLayoutConstraintOrientationHorizontal)
            return lbl

        back_btn = make_btn("← This Mac", "returnToLocal:", "Return to this Mac (your local work and draft stay open)")
        ident_lbl = make_label(13.0, AppKit.NSFontWeightSemibold, AppKit.NSColor.labelColor())
        status_lbl = make_label(12.0, AppKit.NSFontWeightMedium, AppKit.NSColor.secondaryLabelColor())
        home_btn = make_btn("Open home", "openHome:", "Open the server's root page (/)")
        retry_btn = make_btn("Retry", "retryRemote:", "Load the server entry address again (safe GET)")
        close_btn = make_btn("×", "closeRemote:", "Close remote server view and return to this Mac")
        panic_btn = make_btn("Local Panic", "localPanic:", "Emergency stop local Ouroboros on this Mac", panic=True)
        spacer = AppKit.NSView.alloc().initWithFrame_(((0, 0), (1, 1)))
        spacer.setContentHuggingPriority_forOrientation_(1.0, AppKit.NSLayoutConstraintOrientationHorizontal)

        stack = AppKit.NSStackView.stackViewWithViews_([back_btn, ident_lbl, status_lbl, spacer, home_btn, retry_btn, close_btn, panic_btn])
        stack.setOrientation_(AppKit.NSUserInterfaceLayoutOrientationHorizontal)
        stack.setAlignment_(AppKit.NSLayoutAttributeCenterY)
        stack.setSpacing_(8.0)
        stack.setTranslatesAutoresizingMaskIntoConstraints_(False)

        bar.addSubview_(stack)
        bar.addSubview_(divider)
        container.addSubview_(bar)
        container.addSubview_(content_slot)

        self._bar_leading = stack.leadingAnchor().constraintEqualToAnchor_constant_(bar.leadingAnchor(), 92.0)
        self._bar_height = bar.heightAnchor().constraintEqualToConstant_(44.0)
        AppKit.NSLayoutConstraint.activateConstraints_([
            self._bar_leading,
            stack.trailingAnchor().constraintEqualToAnchor_constant_(bar.trailingAnchor(), -14.0),
            stack.centerYAnchor().constraintEqualToAnchor_(bar.centerYAnchor()),
            divider.leadingAnchor().constraintEqualToAnchor_(bar.leadingAnchor()),
            divider.trailingAnchor().constraintEqualToAnchor_(bar.trailingAnchor()),
            divider.bottomAnchor().constraintEqualToAnchor_(bar.bottomAnchor()),
            bar.leadingAnchor().constraintEqualToAnchor_(container.leadingAnchor()),
            bar.trailingAnchor().constraintEqualToAnchor_(container.trailingAnchor()),
            bar.topAnchor().constraintEqualToAnchor_(container.topAnchor()),
            self._bar_height,
            content_slot.leadingAnchor().constraintEqualToAnchor_(container.leadingAnchor()),
            content_slot.trailingAnchor().constraintEqualToAnchor_(container.trailingAnchor()),
            content_slot.topAnchor().constraintEqualToAnchor_(bar.bottomAnchor()),
            content_slot.bottomAnchor().constraintEqualToAnchor_(container.bottomAnchor()),
        ])

        self._container, self._bar, self._content_slot = container, bar, content_slot
        self._widgets = {"back": back_btn, "identity": ident_lbl, "status": status_lbl, "home": home_btn, "retry": retry_btn, "close": close_btn, "panic": panic_btn}

    def _sync_bar_insets(self) -> None:
        if self._bar_leading is None or self._bar_height is None or self._native is None:
            return
        try:
            full_screen = bool(int(self._native.styleMask()) & (1 << 14))
            leading = 14.0
            if not full_screen:
                for kind in (0, 1, 2):
                    btn = self._native.standardWindowButton_(kind)
                    if btn is not None and not btn.isHidden():
                        rect = btn.convertRect_toView_(btn.bounds(), None)
                        leading = max(leading, float(rect.origin.x) + float(rect.size.width) + 14.0)
            self._bar_leading.setConstant_(leading)
            # This is our own single-row strip, not the title bar. AppKit's
            # contentLayoutRect is transient while the two views are mounted.
            self._bar_height.setConstant_(44.0)
        except Exception:
            self._bar_leading.setConstant_(92.0)
            self._bar_height.setConstant_(44.0)

    def _sync_bar(self) -> None:
        session = self._session
        if session is None or not self._widgets:
            return
        import AppKit

        self._widgets["identity"].setStringValue_(format_identity_banner(origin=session.origin, label=session.visible_label, project_id=session.project_id))
        self._widgets["identity"].setToolTip_(f"{session.origin} · {session.project_id}" if session.project_id else session.origin)
        status_lbl = self._widgets["status"]
        status_lbl.setStringValue_(session.status_text)
        status_lbl.setHidden_(not bool(session.status_text))
        status_lbl.setTextColor_(
            AppKit.NSColor.systemRedColor() if session.status_tone == "error"
            else AppKit.NSColor.systemOrangeColor() if session.status_tone == "warn"
            else AppKit.NSColor.secondaryLabelColor()
        )
        self._widgets["home"].setHidden_(not session.offer_home)
        self._widgets["retry"].setHidden_(session.phase == "preparing")
        if session.webview is not None:
            session.webview.setHidden_(session.phase != "connected")


def bridge_remote_view(background: Any, action: str, *args: Any) -> dict[str, Any]:
    """Single MainApi dispatch helper for macOS remote server view bridge calls."""
    view = getattr(background, "remote_view", None)
    if view is None:
        if action == "status":
            return empty_remote_status(False, False)
        return {"ok": False, "unsupported": True, "reason": "no_remote_view", "error": "In-app remote server view is unavailable."}
    if action == "open":
        return view.open_url(str(args[0] if len(args) > 0 else ""), str(args[1] if len(args) > 1 else ""))
    return view.local_bridge_action(action)
