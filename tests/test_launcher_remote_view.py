"""Focused tests for macOS isolated remote WKWebView (ouroboros/launcher_remote_view.py)."""

from __future__ import annotations

import ast
import inspect
import json
import sys
import threading
from types import SimpleNamespace

from ouroboros import launcher_remote_view as lrv

SCOPE_A = "0123456789abcdef"


def test_validate_remote_entry_url_accepts_roots_and_permalinks_and_rejects_unsafe():
    for raw, origin in [
        ("https://vps.example", "https://vps.example"),
        ("https://vps.example:8443/", "https://vps.example:8443"),
        ("http://127.0.0.1:18421/", "http://127.0.0.1:18421"),
        ("http://localhost:18421", "http://localhost:18421"),
        ("http://[::1]:18421/", "http://[::1]:18421"),
    ]:
        res = lrv.validate_remote_entry_url(raw, local_port=8765)
        assert res["ok"] is True and res["kind"] == "server" and res["url"] == f"{origin}/"

    link = f"https://vps.example{lrv.PROJECT_ENTRY_PATH}?ouro_project=alpha-1&ouro_room=42&ouro_scope={SCOPE_A}"
    parsed = lrv.validate_remote_entry_url(link, local_port=8765)
    assert parsed["ok"] is True and parsed["kind"] == "project"
    assert (parsed["project_id"], parsed["room_id"], parsed["scope"]) == ("alpha-1", 42, SCOPE_A)

    new_url = f"http://127.0.0.1:18421{lrv.PROJECT_ENTRY_PATH}?ouro_new_project=1"
    assert lrv.validate_remote_entry_url(new_url, local_port=8765)["kind"] == "new_project"

    for bad, reason in [
        ("", "empty_url"),
        ("file:///etc/passwd", "blocked_scheme"),
        ("javascript:alert(1)", "blocked_scheme"),
        ("data:text/html,<b>x</b>", "blocked_scheme"),
        ("https://user:secret@vps.example/", "embedded_credentials"),
        ("http://vps.example/", "insecure_non_loopback"),
        ("http://127.evil.example:18421/", "insecure_non_loopback"),
        ("http://127.0.0.1:8765/", "local_origin"),
        ("http://localhost:8765/", "local_origin"),
        ("https://vps.example/#frag", "fragment_not_allowed"),
        ("https://vps.example/?ouro_project=a&ouro_room=42&ouro_scope=" + SCOPE_A, "root_query_not_allowed"),
        ("https://vps.example/api/settings", "unsupported_path"),
        (f"https://vps.example{lrv.PROJECT_ENTRY_PATH}?ouro_project=con&ouro_room=42&ouro_scope={SCOPE_A}", "invalid_project_id"),
        (f"https://vps.example{lrv.PROJECT_ENTRY_PATH}?ouro_project=a&ouro_room=1&ouro_scope={SCOPE_A}", "invalid_room_id"),
        (f"https://vps.example{lrv.PROJECT_ENTRY_PATH}?ouro_project=a&ouro_room=42&ouro_scope=bad", "invalid_scope"),
        (f"https://vps.example{lrv.PROJECT_ENTRY_PATH}?ouro_project=a&ouro_room=42&ouro_scope={SCOPE_A}&x=1", "unexpected_params"),
    ]:
        out = lrv.validate_remote_entry_url(bad, local_port=8765)
        assert out["ok"] is False and out["reason"] == reason, (bad, out)


def test_origin_content_rules_allow_exact_origin_and_ws_and_block_all_foreign_subresources():
    # 1. Explicit-port loopback HTTP origin -> allows exact http + ws + blob, denies everything else.
    rules_http = lrv.build_origin_content_rules(("http", "127.0.0.1", 18421))
    assert json.dumps(rules_http)  # valid JSON
    # WebKit URLFilterParser rejects '|' alternation; ensure zero rules use it.
    assert all("|" not in r["trigger"]["url-filter"] for r in rules_http)

    for url, rtype in [
        ("http://127.0.0.1:18421/", "document"),
        ("http://127.0.0.1:18421/api/state?x=1", "raw"),
        ("http://127.0.0.1:18421/static/app.js", "script"),
        ("http://127.0.0.1:18421/asset.svg", "image"),
        ("ws://127.0.0.1:18421/ws", "raw"),
        ("blob:http://127.0.0.1:18421/abc-123", "raw"),
        ("about:blank", "document"),
        ("about:srcdoc", "document"),
        ("data:image/svg+xml;base64,PHN2Zz4=", "image"),
    ]:
        assert lrv.evaluate_content_rules(rules_http, url, rtype) is True, (url, rtype)

    for url, rtype in [
        ("http://127.0.0.1:8765/api/state", "raw"),       # local Mac port blocked!
        ("ws://127.0.0.1:8765/ws", "raw"),                # local Mac WS blocked!
        ("https://127.0.0.1:18421/", "document"),         # wrong scheme blocked!
        ("wss://127.0.0.1:18421/ws", "raw"),              # wrong WS scheme blocked!
        ("http://127.0.0.1:184210/api", "raw"),           # port-prefix bypass blocked!
        ("https://foreign.example/tracker.js", "script"),
        ("https://foreign.example/img.png", "image"),
        ("wss://foreign.example/ws", "raw"),
        ("file:///etc/passwd", "document"),
        ("data:text/javascript,alert(1)", "script"),
        ("data:text/html,<h1>x</h1>", "document"),
    ]:
        assert lrv.evaluate_content_rules(rules_http, url, rtype) is False, (url, rtype)

    # 2. Default-port HTTPS origin -> allows implicit and explicit :443, rejects suffix/port/scheme drift.
    rules_https = lrv.build_origin_content_rules(("https", "vps.example", 443))
    assert lrv.evaluate_content_rules(rules_https, "https://vps.example/api/state", "raw") is True
    assert lrv.evaluate_content_rules(rules_https, "https://vps.example:443/api/state", "raw") is True
    assert lrv.evaluate_content_rules(rules_https, "wss://vps.example/ws", "raw") is True
    assert lrv.evaluate_content_rules(rules_https, "wss://vps.example:443/ws", "raw") is True
    assert lrv.evaluate_content_rules(rules_https, "https://vps.example.evil.com/", "raw") is False
    assert lrv.evaluate_content_rules(rules_https, "https://vps.example@evil.com/", "raw") is False
    assert lrv.evaluate_content_rules(rules_https, "https://vps.example:8443/", "raw") is False
    assert lrv.evaluate_content_rules(rules_https, "http://vps.example/", "raw") is False
    assert lrv.evaluate_content_rules(rules_https, "ws://vps.example/ws", "raw") is False


def test_navigation_response_popup_and_auth_policies_fail_closed():
    origin_key = ("http", "127.0.0.1", 18421)
    assert lrv.decide_navigation_policy(origin_key, "http://127.0.0.1:18421/auth/login?next=%2F")["allow"] is True
    assert lrv.decide_navigation_policy(origin_key, "http://127.0.0.1:8765/")["allow"] is False
    assert lrv.decide_navigation_policy(origin_key, "https://evil.example/")["allow"] is False
    assert lrv.decide_navigation_policy(origin_key, "file:///etc/passwd")["reason"] == "blocked_file_url"
    assert lrv.decide_navigation_policy(origin_key, "about:srcdoc", is_main_frame=False)["allow"] is True
    assert lrv.decide_navigation_policy(origin_key, "https://evil.example/", is_main_frame=False)["allow"] is False

    # Response policy MUST refuse foreign origins before committing (not return allow=True!).
    resp_foreign = lrv.decide_response_policy(origin_key, "https://evil.example/landing", 200, is_main_frame=True)
    assert resp_foreign["allow"] is False and resp_foreign["kind"] == "foreign_origin"
    resp_foreign_sub = lrv.decide_response_policy(origin_key, "https://evil.example/frame", 200, is_main_frame=False)
    assert resp_foreign_sub["allow"] is False and resp_foreign_sub["kind"] == "foreign_subframe"

    # Older server HTTP 404 on /static/project-entry-v1.html offers one-click home recovery.
    entry_url = f"http://127.0.0.1:18421{lrv.PROJECT_ENTRY_PATH}?ouro_new_project=1"
    resp_404 = lrv.decide_response_policy(origin_key, entry_url, 404, is_main_frame=True)
    assert resp_404["allow"] is False and resp_404["kind"] == "older_server_entry_404"
    assert resp_404["home_url"] == "http://127.0.0.1:18421/"
    assert lrv.decide_response_policy(origin_key, "http://127.0.0.1:18421/", 200, is_main_frame=True)["allow"] is True

    # Popups and auth challenges.
    assert lrv.decide_popup_policy(origin_key, "http://127.0.0.1:18421/files")["action"] == "navigate_in_place"
    assert lrv.decide_popup_policy(origin_key, "https://evil.example/")["action"] == "block"
    assert lrv.decide_auth_challenge("NSURLAuthenticationMethodServerTrust") == "perform_default"
    assert lrv.decide_auth_challenge("NSURLAuthenticationMethodHTTPBasic") == "reject"
    assert lrv.decide_auth_challenge("NSURLAuthenticationMethodClientCertificate") == "reject"


def test_caller_guard_refuses_unknown_port_and_redaction_prevents_query_and_stale_room_leaks():
    # Unknown / missing local port MUST fail closed.
    assert lrv.verify_local_bridge_caller("http://127.0.0.1:8765/", None) is False
    assert lrv.verify_local_bridge_caller("http://127.0.0.1:8765/", 0) is False
    assert lrv.verify_local_bridge_caller("", 8765) is False
    assert lrv.verify_local_bridge_caller("http://127.0.0.1:18421/", 8765) is False
    assert lrv.verify_local_bridge_caller("http://127.0.0.1:8765/", 8765) is True

    # Log redaction strips credentials, queries, and fragments.
    assert lrv.sanitize_url_for_log("https://user:secret@vps.example/auth?token=abc#frag") == "https://vps.example/auth"
    assert lrv.sanitize_url_for_log("file:///example-home/secret.txt") == "file://<redacted>"

    # Committed identity retains canonical permalink only while active and clears stale project when leaving.
    origin_key = ("http", "127.0.0.1", 18421)
    link = f"http://127.0.0.1:18421{lrv.PROJECT_ENTRY_PATH}?ouro_project=proj-a&ouro_room=12&ouro_scope={SCOPE_A}"
    assert lrv.canonical_committed_identity(origin_key, link) == (link, "proj-a")
    assert lrv.canonical_committed_identity(origin_key, "http://127.0.0.1:18421/?token=secret") == ("http://127.0.0.1:18421/", "")
    assert lrv.canonical_committed_identity(origin_key, "https://evil.example/") == ("http://127.0.0.1:18421/", "")


class _Stub:
    """Compact permissive Objective-C stand-in recording only security-relevant calls."""

    def __init__(self, **attrs):
        self.__dict__.update(attrs)
        self._hidden = False
        self._text = ""
        self._tip = ""

    def __getattr__(self, name):
        def _noop(*_args, **_kwargs):
            return self
        return _noop

    def setHidden_(self, v):
        self._hidden = bool(v)

    def isHidden(self):
        return self._hidden

    def setStringValue_(self, v):
        self._text = str(v)

    def setToolTip_(self, v):
        self._tip = str(v)

    def superview(self):
        return None


def test_remote_view_enforces_filter_before_load_get_only_retry_and_isolation():
    """Verify native WKContentRuleList ordering, fail-closed refusal, GET-only retry, and teardown."""
    state = {"default_store_calls": 0, "stores": [], "webviews": [], "compile_mode": "fail", "compiled_rules": []}

    class FakeController(_Stub):
        def __init__(self):
            super().__init__()
            self.handlers = []
            self.scripts = []
            self.rule_lists = []

        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def addContentRuleList_(self, rl):
            self.rule_lists.append(rl)

    class FakeConfig(_Stub):
        def __init__(self):
            super().__init__()
            self._store = None
            self._ctrl = None
            self._prefs = SimpleNamespace(js_open_windows=True, setJavaScriptCanOpenWindowsAutomatically_=lambda v: setattr(self._prefs, "js_open_windows", v))

        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def setWebsiteDataStore_(self, s):
            self._store = s

        def setUserContentController_(self, c):
            self._ctrl = c

        def userContentController(self):
            return self._ctrl

        def preferences(self):
            return self._prefs

    class FakeWV(_Stub):
        def __init__(self):
            super().__init__()
            self.loads = []
            self.reloads = 0
            self.stopped = 0
            self._url = None
            self.evals = []

        @classmethod
        def alloc(cls):
            return cls()

        def initWithFrame_configuration_(self, _f, cfg):
            self._cfg = cfg
            state["webviews"].append(self)
            return self

        def configuration(self):
            return self._cfg

        def loadRequest_(self, req):
            self.loads.append(req.URL().absoluteString())
            self._url = req.URL()

        def reload(self):
            self.reloads += 1

        def stopLoading(self):
            self.stopped += 1

        def URL(self):
            return self._url

        def evaluateJavaScript_completionHandler_(self, js, _cb):
            self.evals.append(js)

    class FakeRuleStore:
        @classmethod
        def defaultStore(cls):
            return cls()

        def compileContentRuleListForIdentifier_encodedContentRuleList_completionHandler_(self, ident, rules_json, cb):
            state["compiled_rules"].append((ident, json.loads(rules_json)))
            if state["compile_mode"] == "fail":
                cb(None, "compile-error")
            else:
                cb(("rule-list", ident), None)

    class FakeDataStore:
        @classmethod
        def defaultDataStore(cls):
            state["default_store_calls"] += 1
            return ("default",)

        @classmethod
        def nonPersistentDataStore(cls):
            s = ("nonPersistent", len(state["stores"]) + 1)
            state["stores"].append(s)
            return s

    class FakeNSObject:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def __init_subclass__(cls, **_kw):
            super().__init_subclass__()

    class FakeURL:
        def __init__(self, s):
            self._s = s

        @classmethod
        def URLWithString_(cls, s):
            return cls(s)

        def absoluteString(self):
            return self._s

    fake_mods = {
        "AppKit": SimpleNamespace(
            NSView=type("V", (FakeNSObject, _Stub), {}),
            NSBox=type("B", (FakeNSObject, _Stub), {}),
            NSButton=SimpleNamespace(buttonWithTitle_target_action_=lambda *_a: _Stub()),
            NSTextField=SimpleNamespace(labelWithString_=lambda *_a: _Stub()),
            NSStackView=SimpleNamespace(stackViewWithViews_=lambda *_a: _Stub()),
            NSLayoutConstraint=SimpleNamespace(activateConstraints_=lambda *_a: None),
            NSColor=SimpleNamespace(
                windowBackgroundColor=lambda: _Stub(), labelColor=lambda: _Stub(),
                secondaryLabelColor=lambda: _Stub(), systemRedColor=lambda: _Stub(),
                systemOrangeColor=lambda: _Stub(), whiteColor=lambda: _Stub(),
            ),
            NSFont=SimpleNamespace(systemFontOfSize_weight_=lambda *_a: None),
            NSBezelStyleRounded=1, NSControlSizeRegular=0, NSBoxSeparator=2,
            NSFontWeightSemibold=0.3, NSFontWeightMedium=0.2, NSLineBreakByTruncatingMiddle=5,
            NSLayoutConstraintOrientationHorizontal=0, NSUserInterfaceLayoutOrientationHorizontal=0,
            NSLayoutAttributeCenterY=10,
            NSThread=SimpleNamespace(isMainThread=lambda: True),
            NSNotificationCenter=SimpleNamespace(defaultCenter=lambda: SimpleNamespace(
                addObserverForName_object_queue_usingBlock_=lambda *_a: "tok", removeObserver_=lambda *_a: None
            )),
        ),
        "Foundation": SimpleNamespace(
            NSObject=FakeNSObject, NSURL=FakeURL,
            NSURLRequest=SimpleNamespace(requestWithURL_=lambda u: SimpleNamespace(URL=lambda: u)),
            NSURLSessionAuthChallengePerformDefaultHandling=1, NSURLSessionAuthChallengeRejectProtectionSpace=3,
        ),
        "WebKit": SimpleNamespace(
            WKWebView=FakeWV, WKWebViewConfiguration=FakeConfig, WKWebsiteDataStore=FakeDataStore,
            WKUserContentController=FakeController, WKProcessPool=type("P", (FakeNSObject,), {}),
            WKContentRuleListStore=FakeRuleStore,
        ),
        "objc": SimpleNamespace(error=RuntimeError, protocolNamed=lambda n: n),
        "PyObjCTools": SimpleNamespace(AppHelper=SimpleNamespace(callAfter=lambda fn, *a, **kw: fn(*a, **kw))),
        "PyObjCTools.AppHelper": SimpleNamespace(callAfter=lambda fn, *a, **kw: fn(*a, **kw)),
    }

    saved = {k: sys.modules.get(k) for k in fake_mods}
    saved_state = (lrv._MACOS, dict(lrv._classes), lrv._webview_of)
    try:
        sys.modules.update(fake_mods)
        lrv._MACOS = True
        lrv._classes.clear()
        local_wv = FakeWV()
        local_wv._url = FakeURL("http://127.0.0.1:8765/")
        lrv._webview_of = lambda _w: local_wv

        class Events(list):
            def __iadd__(self, fn):
                self.append(fn)
                return self

        win = SimpleNamespace(
            uid="m",
            native=SimpleNamespace(
                contentView=lambda: _Stub(bounds=lambda: None, frame=lambda: SimpleNamespace(size=SimpleNamespace(height=949))),
                contentLayoutRect=lambda: SimpleNamespace(origin=SimpleNamespace(y=0), size=SimpleNamespace(height=897)),
                styleMask=lambda: 0, standardWindowButton_=lambda _k: None, makeFirstResponder_=lambda _r: None,
            ),
            events=SimpleNamespace(before_show=Events(), closed=Events()),
        )
        panics = []
        rv = lrv.RemoteServerView(on_panic=panics.append, local_port=lambda: 8765)
        assert rv.capability() == {"supported": True, "ready": False, "reason": "not_ready"}
        rv.attach(win)
        for cb in win.events.before_show:
            cb()
        assert rv.capability() == {"supported": True, "ready": True, "reason": ""}

        # 1. Fail-closed when WKContentRuleList compilation fails -> ZERO remote loads!
        refused = rv.open_url("http://127.0.0.1:18421/", "Lab")
        assert refused["ok"] is False and refused["reason"] == "network_filter_unavailable"
        assert state["webviews"][0].loads == []
        assert state["webviews"][0].isHidden() is True
        assert state["default_store_calls"] == 0

        # 2. Allowlist installs FIRST, then loads GET request; phase stays 'loading' until commit!
        state["compile_mode"] = "ok"
        link = f"http://127.0.0.1:18421{lrv.PROJECT_ENTRY_PATH}?ouro_project=proj-1&ouro_room=9&ouro_scope={SCOPE_A}"
        opened = rv.open_url(link, "Lab")
        assert opened["ok"] is True and opened["phase"] == "loading"
        wv = state["webviews"][1]
        assert wv._cfg._store == ("nonPersistent", 2)
        assert wv._cfg._ctrl.handlers == [] and wv._cfg._ctrl.scripts == []
        assert len(wv._cfg._ctrl.rule_lists) == 1
        assert wv._cfg._prefs.js_open_windows is False
        assert wv.loads == [link]
        assert local_wv.isHidden() is True

        # 3. Commit confirms origin -> phase becomes 'connected'; navigating to '/?secret=1' clears stale project & leaks no query.
        rv._on_did_commit(wv)
        assert rv.status()["phase"] == "connected" and rv.status()["project_id"] == "proj-1"
        wv._url = FakeURL("http://127.0.0.1:18421/?secret_token=XYZ")
        rv._on_did_finish(wv)
        st = rv.status()
        assert st["project_id"] == "" and st["entry_url"] == "http://127.0.0.1:18421/"
        assert "secret_token" not in json.dumps(st)
        assert "secret_token" not in rv._widgets["identity"]._tip

        # 4. Retry issues explicit safe GET (NEVER WKWebView.reload()).
        before = len(wv.loads)
        rv.retry_get_entry()
        assert wv.reloads == 0 and len(wv.loads) == before + 1 and wv.loads[-1] == "http://127.0.0.1:18421/"

        # 5. Foreign-origin response in _on_decide_response is refused before commit.
        foreign_resp = SimpleNamespace(
            isForMainFrame=lambda: True,
            response=lambda: SimpleNamespace(statusCode=lambda: 200, URL=lambda: FakeURL("https://evil.example/?tok=1")),
        )
        assert rv._on_decide_response(wv, foreign_resp) is False
        assert rv.status()["phase"] == "error" and wv.isHidden() is True

        # 6. Local Panic and Close work cleanly.
        rv._trigger_local_panic()
        assert panics == ["remote_view_bar"]
        closed = rv.close_view()
        assert closed["ok"] is True and closed["open"] is False and wv.stopped >= 1 and local_wv.isHidden() is False
    finally:
        lrv._MACOS, old_cls, lrv._webview_of = saved_state
        lrv._classes.clear()
        lrv._classes.update(old_cls)
        for k, old in saved.items():
            sys.modules.pop(k, None) if old is None else sys.modules.__setitem__(k, old)


def test_main_api_capability_and_background_and_onboarding_isolation():
    import launcher
    from ouroboros import launcher_background as lb
    from ouroboros import launcher_onboarding

    assert "open_server_view" not in inspect.getsource(launcher_onboarding)

    source = inspect.getsource(launcher.main)
    node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef) and n.name == "MainApi")

    def build_api(bg):
        ns = {"_open_external_url": launcher._open_external_url, "DesktopApi": lb.DesktopApi, "_shell_facts": launcher._shell_facts, "background": bg}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "MainApi", "exec"), ns)
        return ns["MainApi"]()

    bg_off = SimpleNamespace(remote_view=lrv.RemoteServerView(local_port=lambda: 8765))
    api_off = build_api(bg_off)
    info = api_off.shell_info()["in_app_server_view"]
    assert isinstance(info, dict) and info["supported"] is (sys.platform == "darwin")
    if sys.platform != "darwin":
        assert api_off.open_server_view("https://vps.example/")["unsupported"] is True

    # Background.open_notification returns to local Mac before activating notification token.
    bg = lb.Background(lambda: None, lambda: 8765, threading.Event())
    events = []
    bg.remote_view = SimpleNamespace(supported=True, show_local=lambda: events.append("local"))
    bg.window = SimpleNamespace(show=lambda: None, evaluate_js=lambda js: events.append(js))
    bg.open_notification("tok-9")
    assert events[0] == "local" and "tok-9" in events[1]


def test_room_id_normalization_js_safe_positive_ascii_domain():
    assert lrv.parse_project_room_id(2) == 2
    assert lrv.parse_project_room_id("2") == 2
    assert lrv.parse_project_room_id(lrv.MAX_SAFE_ROOM_ID) == 9007199254740991
    assert lrv.parse_project_room_id("9007199254740991") == 9007199254740991

    for bad in (
        0, 1, -5, True, False, 42.0, None, "", "0", "1", "042", "+42", "-42",
        " 42", "42 ", "42\n",
        "٤٢", "4٢", "４２", "२३",  # non-ASCII Unicode digits rejected before int()
        9007199254740992, "9007199254740992",  # > JS Number.MAX_SAFE_INTEGER
        10**100, "9" * 10000,  # exceeds Python int_max_str_digits; must not raise
    ):
        assert lrv.parse_project_room_id(bad) == 0, repr(bad)

    for bad_room in ("٤٢", "4٢", "9007199254740992", "9" * 5000, "42%0A"):
        url = f"https://vps.example{lrv.PROJECT_ENTRY_PATH}?ouro_project=alpha&ouro_room={bad_room}&ouro_scope={SCOPE_A}"
        res = lrv.validate_remote_entry_url(url, local_port=8765)
        assert res["ok"] is False and res["reason"] == "invalid_room_id", (bad_room, res)

    nl_scope = f"https://vps.example{lrv.PROJECT_ENTRY_PATH}?ouro_project=alpha&ouro_room=42&ouro_scope={SCOPE_A}%0A"
    res_scope = lrv.validate_remote_entry_url(nl_scope, local_port=8765)
    assert res_scope["ok"] is False and res_scope["reason"] == "invalid_scope", res_scope


def _make_fake_cocoa_harness(*, async_rule_store: bool = False, initial_store_ids: list[str] | None = None, deferred_call_after: bool = False):
    """Build a self-contained Cocoa/WebKit harness recording KVO, loads, rules, and callAfter."""
    state: dict = {
        "webviews": [],
        "compiled_rules": [],
        "removed_rules": [],
        "compile_queue": [],
        "remove_queue": [],
        "store_ids": list(initial_store_ids or []),
        "in_flight_compiles": set(),
        "in_flight_removes": set(),
        "race_violations": [],
        "call_after_queue": [],
        "is_main_thread": True,
        "local_evals": [],
    }

    class FakeController(_Stub):
        def __init__(self):
            super().__init__()
            self.handlers = []
            self.scripts = []
            self.rule_lists = []

        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def addContentRuleList_(self, rl):
            self.rule_lists.append(rl)

    class FakeConfig(_Stub):
        def __init__(self):
            super().__init__()
            self._store = None
            self._ctrl = None
            self._prefs = SimpleNamespace(
                js_open_windows=True,
                setJavaScriptCanOpenWindowsAutomatically_=lambda v: setattr(self._prefs, "js_open_windows", v),
            )

        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def setWebsiteDataStore_(self, s):
            self._store = s

        def setUserContentController_(self, c):
            self._ctrl = c

        def userContentController(self):
            return self._ctrl

        def preferences(self):
            return self._prefs

    class FakeURL:
        def __init__(self, s):
            self._s = s

        @classmethod
        def URLWithString_(cls, s):
            return cls(s)

        def absoluteString(self):
            return self._s

    class FakeWV(_Stub):
        def __init__(self):
            super().__init__()
            self.loads = []
            self.reloads = 0
            self.stopped = 0
            self._url = None
            self.evals = []
            self.kvo_observers = []
            self.nav_delegate = None

        @classmethod
        def alloc(cls):
            return cls()

        def initWithFrame_configuration_(self, _f, cfg):
            self._cfg = cfg
            state["webviews"].append(self)
            return self

        def configuration(self):
            return self._cfg

        def setNavigationDelegate_(self, d):
            self.nav_delegate = d

        def addObserver_forKeyPath_options_context_(self, obs, key_path, opts, ctx):
            assert isinstance(ctx, int), f"KVO context must be int for PyObjC safety, got {ctx!r}"
            self.kvo_observers.append((obs, key_path, ctx))

        def removeObserver_forKeyPath_context_(self, obs, key_path, ctx):
            self.kvo_observers.remove((obs, key_path, ctx))

        def set_url_via_history(self, new_url: str):
            """Simulate same-document history.replaceState / pushState triggering KVO 'URL'."""
            self._url = FakeURL(new_url)
            for obs, key_path, ctx in list(self.kvo_observers):
                if key_path == "URL":
                    obs.observeValueForKeyPath_ofObject_change_context_("URL", self, {"new": self._url}, ctx)

        def loadRequest_(self, req):
            self.loads.append((req.HTTPMethod() if hasattr(req, "HTTPMethod") else "GET", req.URL().absoluteString()))
            self._url = req.URL()

        def reload(self):
            self.reloads += 1

        def stopLoading(self):
            self.stopped += 1

        def URL(self):
            return self._url

        def evaluateJavaScript_completionHandler_(self, js, _cb):
            self.evals.append(js)
            state["local_evals"].append(js)

        def superview(self):
            return getattr(self, "_superview", None)

    class FakeRuleStore:
        @classmethod
        def defaultStore(cls):
            return cls()

        def getAvailableContentRuleListIdentifiers_(self, cb):
            cb(list(state["store_ids"]))

        def compileContentRuleListForIdentifier_encodedContentRuleList_completionHandler_(self, ident, rules_json, cb):
            if ident in state["in_flight_compiles"] or ident in state["in_flight_removes"]:
                state["race_violations"].append(("compile_overlap", ident))
            state["in_flight_compiles"].add(ident)
            rules = json.loads(rules_json)
            state["compiled_rules"].append((ident, rules))

            def finish(ok: bool = True):
                state["in_flight_compiles"].discard(ident)
                if ok and ident not in state["store_ids"]:
                    state["store_ids"].append(ident)
                cb(("rule-list", ident) if ok else None, None if ok else "compile-error")

            if async_rule_store:
                state["compile_queue"].append((ident, finish))
            else:
                finish(True)

        def removeContentRuleListForIdentifier_completionHandler_(self, ident, cb):
            if ident in state["in_flight_compiles"] or ident in state["in_flight_removes"]:
                state["race_violations"].append(("remove_overlap", ident))
            state["in_flight_removes"].add(ident)
            state["removed_rules"].append(ident)

            def finish():
                state["in_flight_removes"].discard(ident)
                if ident in state["store_ids"]:
                    state["store_ids"].remove(ident)
                cb(None)

            if async_rule_store:
                state["remove_queue"].append((ident, finish))
            else:
                finish()

    class FakeDataStore:
        @classmethod
        def nonPersistentDataStore(cls):
            return ("nonPersistent",)

    class FakeNSObject:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def __init_subclass__(cls, **_kw):
            super().__init_subclass__()

    class FakeView(FakeNSObject, _Stub):
        def __init__(self):
            super().__init__()
            self._subviews = []
            self._superview = None

        def addSubview_(self, child):
            self._subviews.append(child)
            child._superview = self

        def removeFromSuperview(self):
            if self._superview is not None and self in self._superview._subviews:
                self._superview._subviews.remove(self)
            self._superview = None

        def superview(self):
            return self._superview

    class FakeConstraint(_Stub):
        def __init__(self, c=0.0):
            super().__init__()
            self.constant = c

        def setConstant_(self, v):
            self.constant = float(v)

    class FakeAnchor(_Stub):
        def constraintEqualToAnchor_(self, _o):
            return FakeConstraint()

        def constraintEqualToAnchor_constant_(self, _o, c):
            return FakeConstraint(c)

        def constraintEqualToConstant_(self, c):
            return FakeConstraint(c)

    FakeView.leadingAnchor = lambda self: FakeAnchor()
    FakeView.trailingAnchor = lambda self: FakeAnchor()
    FakeView.topAnchor = lambda self: FakeAnchor()
    FakeView.bottomAnchor = lambda self: FakeAnchor()
    FakeView.centerYAnchor = lambda self: FakeAnchor()
    FakeView.heightAnchor = lambda self: FakeAnchor()

    def call_after(fn, *a, **kw):
        if deferred_call_after:
            state["call_after_queue"].append(lambda: fn(*a, **kw))
        else:
            fn(*a, **kw)

    fake_mods = {
        "AppKit": SimpleNamespace(
            NSView=FakeView,
            NSBox=type("B", (FakeView,), {}),
            NSButton=SimpleNamespace(buttonWithTitle_target_action_=lambda *_a: _Stub()),
            NSTextField=SimpleNamespace(labelWithString_=lambda *_a: _Stub()),
            NSStackView=SimpleNamespace(stackViewWithViews_=lambda *_a: FakeView()),
            NSLayoutConstraint=SimpleNamespace(activateConstraints_=lambda *_a: None),
            NSColor=SimpleNamespace(
                windowBackgroundColor=lambda: _Stub(), labelColor=lambda: _Stub(),
                secondaryLabelColor=lambda: _Stub(), systemRedColor=lambda: _Stub(),
                systemOrangeColor=lambda: _Stub(), whiteColor=lambda: _Stub(),
            ),
            NSFont=SimpleNamespace(systemFontOfSize_weight_=lambda *_a: None),
            NSBezelStyleRounded=1, NSControlSizeRegular=0, NSBoxSeparator=2,
            NSFontWeightSemibold=0.3, NSFontWeightMedium=0.2, NSLineBreakByTruncatingMiddle=5,
            NSLayoutConstraintOrientationHorizontal=0, NSUserInterfaceLayoutOrientationHorizontal=0,
            NSLayoutAttributeCenterY=10,
            NSThread=SimpleNamespace(isMainThread=lambda: state["is_main_thread"]),
            NSNotificationCenter=SimpleNamespace(defaultCenter=lambda: SimpleNamespace(
                addObserverForName_object_queue_usingBlock_=lambda *_a: "tok", removeObserver_=lambda *_a: None
            )),
        ),
        "Foundation": SimpleNamespace(
            NSObject=FakeNSObject, NSURL=FakeURL,
            NSURLRequest=SimpleNamespace(requestWithURL_=lambda u: SimpleNamespace(URL=lambda: u, HTTPMethod=lambda: "GET")),
            NSURLSessionAuthChallengePerformDefaultHandling=1, NSURLSessionAuthChallengeRejectProtectionSpace=3,
        ),
        "WebKit": SimpleNamespace(
            WKWebView=FakeWV, WKWebViewConfiguration=FakeConfig, WKWebsiteDataStore=FakeDataStore,
            WKUserContentController=FakeController, WKProcessPool=type("P", (FakeNSObject,), {}),
            WKContentRuleListStore=FakeRuleStore,
        ),
        "objc": SimpleNamespace(error=RuntimeError, protocolNamed=lambda n: n),
        "PyObjCTools": SimpleNamespace(AppHelper=SimpleNamespace(callAfter=call_after)),
        "PyObjCTools.AppHelper": SimpleNamespace(callAfter=call_after),
    }

    local_wv = FakeWV()
    local_wv._url = FakeURL("http://127.0.0.1:8765/")

    class Events(list):
        def __iadd__(self, fn):
            self.append(fn)
            return self

    class FakeNativeWindow:
        def __init__(self, initial_cv):
            self._cv = initial_cv

        def contentView(self):
            return self._cv

        def setContentView_(self, v):
            self._cv = v

        def contentLayoutRect(self):
            return SimpleNamespace(origin=SimpleNamespace(y=0), size=SimpleNamespace(height=500))

        def styleMask(self):
            return 0

        def standardWindowButton_(self, _k):
            return None

        def makeFirstResponder_(self, _r):
            return None

    win = SimpleNamespace(
        uid="m",
        native=FakeNativeWindow(local_wv),
        events=SimpleNamespace(before_show=Events(), closed=Events()),
    )
    return state, fake_mods, local_wv, win, FakeURL


def test_reload_and_resubmission_rejected_and_replaced_by_safe_get():
    origin_key = ("http", "127.0.0.1", 18421)
    login_url = "http://127.0.0.1:18421/auth/login"
    # Initial same-origin login POST is allowed; reload/form_resubmitted/back_forward POST are rejected & replaced.
    assert lrv.decide_navigation_policy(origin_key, login_url, navigation_type="form_submitted", http_method="POST")["allow"] is True
    assert lrv.decide_navigation_policy(origin_key, login_url, navigation_type="back_forward", http_method="GET")["allow"] is True

    for nav_type, method, expected_reason in [
        ("reload", "POST", "reload_replaced"),
        ("reload", "GET", "reload_replaced"),
        ("form_resubmitted", "POST", "form_resubmission_replaced"),
        ("back_forward", "POST", "form_resubmission_replaced"),
    ]:
        dec = lrv.decide_navigation_policy(origin_key, login_url, navigation_type=nav_type, http_method=method)
        assert dec["allow"] is False and dec["replace_with_get"] is True and dec["reason"] == expected_reason, dec

    # Foreign origin reload/resubmission is blocked outright without replacement; subframe resubmission blocked.
    dec_foreign = lrv.decide_navigation_policy(origin_key, "https://evil.example/post", navigation_type="form_resubmitted", http_method="POST")
    assert dec_foreign["allow"] is False and dec_foreign["replace_with_get"] is False
    dec_sub = lrv.decide_navigation_policy(origin_key, login_url, is_main_frame=False, navigation_type="form_resubmitted", http_method="POST")
    assert dec_sub["allow"] is False and dec_sub["replace_with_get"] is False

    # Controller test: WK reload / POST resubmission while on /auth/login cancels WK action & issues safe GET to canonical entry.
    state, fake_mods, local_wv, win, FakeURL = _make_fake_cocoa_harness(deferred_call_after=True)
    saved = {k: sys.modules.get(k) for k in fake_mods}
    saved_state = (lrv._MACOS, dict(lrv._classes), lrv._webview_of)
    try:
        sys.modules.update(fake_mods)
        lrv._MACOS = True
        lrv._classes.clear()
        lrv._webview_of = lambda _w: local_wv

        rv = lrv.RemoteServerView(local_port=lambda: 8765)
        rv.attach(win)
        for cb in win.events.before_show:
            cb()

        proj_a = f"http://127.0.0.1:18421{lrv.PROJECT_ENTRY_PATH}?ouro_project=proj-a&ouro_room=12&ouro_scope={SCOPE_A}"
        assert rv.open_url(proj_a, "Alpha")["ok"] is True
        wv = state["webviews"][0]
        # Redirect to same-origin login page and commit it.
        wv._url = FakeURL(f"{login_url}?next=%2Fstatic%2Fproject-entry-v1.html")
        rv._on_did_commit(wv)
        rv._on_did_finish(wv)

        def make_action(nav_type: int, method: str, url: str, main: bool = True):
            return SimpleNamespace(
                targetFrame=lambda: SimpleNamespace(isMainFrame=lambda: main),
                request=lambda: SimpleNamespace(URL=lambda: FakeURL(url), HTTPMethod=lambda: method),
                navigationType=lambda: nav_type,
            )

        # Initial login form POST is allowed.
        assert rv._on_decide_navigation(wv, make_action(1, "POST", login_url)) is True

        # Form resubmission (4) is rejected (never replays POST) and queues safe GET to canonical proj_a.
        before_loads = len(wv.loads)
        assert rv._on_decide_navigation(wv, make_action(4, "POST", login_url)) is False
        assert wv.reloads == 0
        # Simulated WebKit frame-load-interrupted error for cancelled resubmission must NOT flip to error!
        rv._on_did_fail(wv, SimpleNamespace(domain=lambda: "WebKitErrorDomain", code=lambda: 102, localizedDescription=lambda: "interrupted"))
        assert rv.status()["phase"] == "loading" and wv.isHidden() is True
        assert len(state["call_after_queue"]) == 1
        state["call_after_queue"].pop(0)()
        assert len(wv.loads) == before_loads + 1
        assert wv.loads[-1] == ("GET", proj_a)
        rv._on_did_fail(wv, SimpleNamespace(domain=lambda: 'NSURLErrorDomain', code=lambda: -999))
        assert rv.status()['phase'] == 'loading'

        # Reload (3) after committing back on root replaces with safe GET to root.
        wv._url = FakeURL("http://127.0.0.1:18421/")
        rv._on_did_finish(wv)
        assert rv._on_decide_navigation(wv, make_action(3, "POST", "http://127.0.0.1:18421/")) is False
        assert wv.reloads == 0 and len(state["call_after_queue"]) == 1
        state["call_after_queue"].pop(0)()
        assert wv.loads[-1] == ("GET", "http://127.0.0.1:18421/")
    finally:
        lrv._MACOS, old_cls, lrv._webview_of = saved_state
        lrv._classes.clear()
        lrv._classes.update(old_cls)
        for k, old in saved.items():
            sys.modules.pop(k, None) if old is None else sys.modules.__setitem__(k, old)


def test_requested_retry_through_login_same_doc_history_park_and_explicit_root_vs_project():
    state, fake_mods, local_wv, win, FakeURL = _make_fake_cocoa_harness()
    saved = {k: sys.modules.get(k) for k in fake_mods}
    saved_state = (lrv._MACOS, dict(lrv._classes), lrv._webview_of)
    try:
        sys.modules.update(fake_mods)
        lrv._MACOS = True
        lrv._classes.clear()
        lrv._webview_of = lambda _w: local_wv

        rv = lrv.RemoteServerView(local_port=lambda: 8765)
        rv.attach(win)
        for cb in win.events.before_show:
            cb()

        root_url = "http://127.0.0.1:18421/"
        proj_a = f"http://127.0.0.1:18421{lrv.PROJECT_ENTRY_PATH}?ouro_project=proj-a&ouro_room=12&ouro_scope={SCOPE_A}"
        proj_a_room99 = f"http://127.0.0.1:18421{lrv.PROJECT_ENTRY_PATH}?ouro_project=proj-a&ouro_room=99&ouro_scope={SCOPE_A}"
        proj_b = f"http://127.0.0.1:18421{lrv.PROJECT_ENTRY_PATH}?ouro_project=proj-b&ouro_room=25&ouro_scope={SCOPE_A}"
        new_proj = f"http://127.0.0.1:18421{lrv.PROJECT_ENTRY_PATH}?ouro_new_project=1"

        # 1. Open saved Project A -> KVO observer registered.
        res_a = rv.open_url(proj_a, "Alpha")
        assert res_a["ok"] is True and res_a["project_id"] == "proj-a"
        wv = state["webviews"][0]
        assert len(wv.kvo_observers) == 1 and wv.kvo_observers[0][1] == "URL"

        # 2. Same-origin login redirect preserves canonical Retry GET to proj_a while hiding unverified project identity.
        wv._url = FakeURL("http://127.0.0.1:18421/auth/login?next=%2Fstatic%2Fproject-entry-v1.html")
        rv._on_did_commit(wv)
        rv._on_did_finish(wv)
        st_login = rv.status()
        assert st_login["current_kind"] == "auth"
        assert st_login["project_id"] == "" and st_login["label"] == ""
        assert st_login["requested_entry_url"] == proj_a and st_login["requested_kind"] == "project"
        assert "proj-a" not in rv._widgets["identity"]._text and "Alpha" not in rv._widgets["identity"]._text
        rv.retry_get_entry()
        assert wv.loads[-1] == ("GET", proj_a)

        # 3. After login succeeds, proj_a commits with full project identity & label restored.
        wv._url = FakeURL(proj_a)
        rv._on_did_finish(wv)
        st_a = rv.status()
        assert st_a["project_id"] == "proj-a" and st_a["entry_url"] == proj_a and st_a["label"] == "Alpha"
        assert "Alpha" in rv._widgets["identity"]._text and "proj-a" in rv._widgets["identity"]._text

        # 4. Same-document history.replaceState to Main ('/') updates displayed room immediately via KVO!
        wv.set_url_via_history(root_url)
        st_main = rv.status()
        assert st_main["current_kind"] == "server" and st_main["entry_url"] == root_url
        assert st_main["project_id"] == "" and st_main["label"] == ""
        assert "Alpha" not in rv._widgets["identity"]._text and "proj-a" not in rv._widgets["identity"]._text
        # Retry now loads Main root, not stale Project A.
        rv.retry_get_entry()
        assert wv.loads[-1] == ("GET", root_url)
        wv._url = FakeURL(root_url)
        rv._on_did_finish(wv)

        # 5. Reuse when actually at Main ('/') and user selects saved Project A -> MUST load proj_a (never show Main under proj-a!).
        before = len(wv.loads)
        reopen_a = rv.open_url(proj_a, "Alpha")
        assert reopen_a["ok"] is True and reopen_a["reused"] is True and reopen_a["navigated"] is True
        assert len(wv.loads) == before + 1 and wv.loads[-1] == ("GET", proj_a)
        rv._on_did_finish(wv)

        # 6. Even without KVO firing: mutating wv._url to proj_b and parking verifies actual URL!
        wv._url = FakeURL(proj_b)
        parked = rv.show_local()
        assert parked["open"] is True and parked["active"] is False
        assert parked["project_id"] == "proj-b" and parked["entry_url"] == proj_b and parked["label"] == ""
        # Selecting saved Project A while parked on Project B -> MUST navigate to proj_a (never show proj_b as proj_a!).
        before = len(wv.loads)
        open_a_again = rv.open_url(proj_a, "Alpha")
        assert open_a_again["navigated"] is True and wv.loads[-1] == ("GET", proj_a) and len(wv.loads) == before + 1
        assert wv.isHidden(), 'do not present pixels of the former room under the new label'
        rv._on_did_finish(wv)

        # 7. Exact-project match reuses WITHOUT reload; different room id reloads!
        before = len(wv.loads)
        exact = rv.open_url(proj_a, "Alpha")
        assert exact["reused"] is True and exact["navigated"] is False and len(wv.loads) == before
        diff_room = rv.open_url(proj_a_room99, "Alpha 99")
        assert diff_room["navigated"] is True and wv.loads[-1] == ("GET", proj_a_room99)
        rv._on_did_finish(wv)

        # 8. Explicit root selection while viewing a project MUST navigate to root and clear project identity!
        before = len(wv.loads)
        explicit_root = rv.open_url(root_url, "Lab")
        assert explicit_root["navigated"] is True and wv.loads[-1] == ("GET", root_url) and len(wv.loads) == before + 1
        assert explicit_root["project_id"] == "" and explicit_root["label"] == "Lab"
        rv._on_did_finish(wv)
        # A legacy server can present any room at '/'. Only Resume keeps that room untouched.
        before = len(wv.loads)
        assert rv.local_bridge_action('resume')['ok'] and len(wv.loads) == before
        reuse_root = rv.open_url(root_url, "Lab")
        assert reuse_root['navigated'] is True and wv.loads[before:] == [('GET', root_url)]

        # 9. New-project entry survives login Retry, and open_server_home resets cleanly to root.
        rv.open_url(new_proj, "")
        wv._url = FakeURL("http://127.0.0.1:18421/auth/login")
        rv._on_did_finish(wv)
        rv.retry_get_entry()
        assert wv.loads[-1] == ("GET", new_proj)
        rv.open_server_home()
        assert wv.loads[-1] == ("GET", root_url) and rv.status()["requested_entry_url"] == root_url

        # 10. Closing cleanly detaches KVO observer.
        rv.close_view()
        assert wv.kvo_observers == []
    finally:
        lrv._MACOS, old_cls, lrv._webview_of = saved_state
        lrv._classes.clear()
        lrv._classes.update(old_cls)
        for k, old in saved.items():
            sys.modules.pop(k, None) if old is None else sys.modules.__setitem__(k, old)


def test_run_on_main_timeout_cancels_queued_and_reports_or_waits_started():
    import threading

    state, fake_mods, local_wv, win, _FakeURL = _make_fake_cocoa_harness(deferred_call_after=True)
    state["is_main_thread"] = False
    saved = {k: sys.modules.get(k) for k in fake_mods}
    saved_state = (lrv._MACOS, dict(lrv._classes), lrv._webview_of)
    try:
        sys.modules.update(fake_mods)
        lrv._MACOS = True
        lrv._classes.clear()
        lrv._webview_of = lambda _w: local_wv

        # 1. Queued but NOT started before timeout -> raises started=False and MUST NOT execute later!
        ran = []
        try:
            lrv._run_on_main(lambda: ran.append("should-not-run"), timeout=0.02, finish_grace=0.02)
            assert False, "expected MainThreadCallTimeout"
        except lrv.MainThreadCallTimeout as exc:
            assert exc.started is False
        assert len(state["call_after_queue"]) == 1
        state["call_after_queue"].pop(0)()  # AppKit dequeues runner after timeout
        assert ran == [], "timed-out queued AppKit call must never execute after timeout"

        # 2. Started BEFORE timeout and finishes during finish_grace -> waits and returns actual result!
        entered = threading.Event()
        release = threading.Event()

        def slow_ok():
            entered.set()
            release.wait(1.0)
            return "actual-result"

        def pump_async(fn, *a, **kw):
            threading.Thread(target=fn, args=a, kwargs=kw, daemon=True).start()

        fake_mods["PyObjCTools"].AppHelper.callAfter = pump_async
        fake_mods["PyObjCTools.AppHelper"].callAfter = pump_async

        def release_soon():
            entered.wait(1.0)
            threading.Event().wait(0.04)
            release.set()

        threading.Thread(target=release_soon, daemon=True).start()
        assert lrv._run_on_main(slow_ok, timeout=0.02, finish_grace=0.5) == "actual-result"

        # 3. Started BEFORE timeout and still running past finish_grace -> reports started=True accurately!
        entered2 = threading.Event()
        release2 = threading.Event()
        try:
            def wedged():
                entered2.set()
                release2.wait(2.0)
                return "late"

            try:
                lrv._run_on_main(wedged, timeout=0.02, finish_grace=0.02)
                assert False, "expected MainThreadCallTimeout"
            except lrv.MainThreadCallTimeout as exc:
                assert entered2.is_set() and exc.started is True
        finally:
            release2.set()

        # 4. Controller methods surface structured timeout/in-progress states without crashing.
        rv = lrv.RemoteServerView(local_port=lambda: 8765)
        rv.attach(win)
        for cb in win.events.before_show:
            cb()

        orig_run = lrv._run_on_main
        try:
            lrv._run_on_main = lambda *_a, **_kw: (_ for _ in ()).throw(lrv.MainThreadCallTimeout("queued", started=False))
            out_q = rv.open_url("http://127.0.0.1:18421/", "Lab")
            assert out_q["ok"] is False and out_q["unsupported"] is False and out_q["reason"] == "ui_thread_timeout" and out_q["started"] is False
            assert rv.show_local()["reason"] == "ui_thread_timeout"
            assert rv.close_view()["reason"] == "ui_thread_timeout"

            lrv._run_on_main = lambda *_a, **_kw: (_ for _ in ()).throw(lrv.MainThreadCallTimeout("running", started=True))
            out_s = rv.open_url("http://127.0.0.1:18421/", "Lab")
            assert out_s["ok"] is False and out_s["unsupported"] is False and out_s["reason"] == "ui_thread_in_progress"
            assert out_s["started"] is True and out_s["unconfirmed"] is True
        finally:
            lrv._run_on_main = orig_run
    finally:
        lrv._MACOS, old_cls, lrv._webview_of = saved_state
        lrv._classes.clear()
        lrv._classes.update(old_cls)
        for k, old in saved.items():
            sys.modules.pop(k, None) if old is None else sys.modules.__setitem__(k, old)


def test_bounded_rule_list_ids_race_free_and_preserves_same_origin_policy():
    state, fake_mods, local_wv, win, _FakeURL = _make_fake_cocoa_harness(
        async_rule_store=True, initial_store_ids=['foreign-vendor-rule'])
    saved = {k: sys.modules.get(k) for k in fake_mods}
    saved_state = (lrv._MACOS, dict(lrv._classes), lrv._webview_of)
    try:
        sys.modules.update(fake_mods)
        lrv._MACOS = True
        lrv._classes.clear()
        lrv._webview_of = lambda _w: local_wv

        rv = lrv.RemoteServerView(local_port=lambda: 8765)
        rv.attach(win)
        for cb in win.events.before_show:
            cb()

        first, skipped, last = [f'http://127.0.0.1:{port}/' for port in (18421, 18766, 18767)]
        for target in (first, skipped, last):
            assert rv.open_url(target)['ok']
        assert len(state['compile_queue']) == 1
        assert not any(wv.loads for wv in state['webviews'])
        # Completing the obsolete compile must not give its origin access to
        # the latest window or issue any request to the intervening destination.
        ident, finish = state['compile_queue'].pop(0)
        finish(True)
        assert len(state['compile_queue']) == 1 and not any(wv.loads for wv in state['webviews'])
        ident2, finish2 = state['compile_queue'].pop(0)
        assert ident == ident2 == lrv.RULE_LIST_ID
        finish2(True)
        assert not state['race_violations'] and not state['removed_rules']
        assert set(state['store_ids']) == {'foreign-vendor-rule', lrv.RULE_LIST_ID}
        assert all(not w.loads for w in state['webviews'][:-1])
        assert state['webviews'][-1].loads == [('GET', last)]
        rules = state['compiled_rules'][-1][1]
        assert lrv.evaluate_content_rules(rules, last+'api') and not lrv.evaluate_content_rules(rules, first+'api')
        assert not lrv.evaluate_content_rules(rules, skipped+'api') and rv._session.filter_installed
    finally:
        lrv._MACOS, old_cls, lrv._webview_of = saved_state
        lrv._classes.clear()
        lrv._classes.update(old_cls)
        for k, old in saved.items():
            sys.modules.pop(k, None) if old is None else sys.modules.__setitem__(k, old)


def test_parent_native_fixes_preserved():
    # 1. Block ABI helper preserves signed handlers and routes signatureless blocks through _copy_wk_completion.
    signed = SimpleNamespace(__block_signature__=b"v@?q")
    assert lrv._wk_completion(signed, (b"q",)) is signed
    assert "_Block_copy" in inspect.getsource(lrv._copy_wk_completion)

    # 2. Sibling view wrapper + fixed 44.0 bar height preserved when pywebview uses local_wv as contentView.
    state, fake_mods, local_wv, win, _FakeURL = _make_fake_cocoa_harness()
    saved = {k: sys.modules.get(k) for k in fake_mods}
    saved_state = (lrv._MACOS, dict(lrv._classes), lrv._webview_of)
    try:
        sys.modules.update(fake_mods)
        lrv._MACOS = True
        lrv._classes.clear()
        lrv._webview_of = lambda _w: local_wv

        rv = lrv.RemoteServerView(local_port=lambda: 8765)
        rv.attach(win)
        for cb in win.events.before_show:
            cb()
        assert win.native.contentView() is local_wv
        assert rv.open_url("http://127.0.0.1:18421/", "Lab")["ok"] is True
        wrapper = win.native.contentView()
        assert wrapper is not local_wv
        assert local_wv.superview() is wrapper and rv._container.superview() is wrapper
        assert local_wv.isHidden() is True and rv._container.isHidden() is False
        assert rv._bar_height.constant == 44.0
    finally:
        lrv._MACOS, old_cls, lrv._webview_of = saved_state
        lrv._classes.clear()
        lrv._classes.update(old_cls)
        for k, old in saved.items():
            sys.modules.pop(k, None) if old is None else sys.modules.__setitem__(k, old)
