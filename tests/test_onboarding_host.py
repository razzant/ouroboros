"""One onboarding host, served by a live gateway (D-8).

These tests pin the startup REORDERING and the single wizard host:

* the managed gateway is healthy BEFORE first-run onboarding is presented, and
  every pre-server safety step still precedes the server;
* the wizard is a real page (`GET /onboarding`) reachable with no provider
  configured and no supervisor running;
* neither the launcher's nor the server's boot normalization may WRITE
  settings.json at all (a fresh install's absence is what the fresh-install
  proofs are gated on; an existing file is not a licence to rewrite it), and
  neither may the readiness probe;
* neither onboarding surface hands a stored credential back out;
* the desktop host has NO save path of its own: completion is the single atomic
  `POST /api/onboarding/complete` on every host, whose first write saves the
  fresh-install `OUROBOROS_SAFETY_MODE=light` as any creating write does, while an
  ordinary save still cannot lower safety;
* closing the setup window without saving stays non-fatal;
* both setup entries follow the core they reach: an older core keeps setup in
  its main window, Help reloads only with consent, and two missing pages give a
  terminal notice, never a 404 or a main window without its bridge.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import socket
import sys
import threading
import time
import types
import urllib.error
import urllib.request

import pytest
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, PlainTextResponse, Response
from starlette.routing import Route
from starlette.testclient import TestClient


# --------------------------------------------------------------------------
# Fake pywebview: the real one is absent in the quick-test lane (same
# precedent as test_launcher_headless_fallback.py).
# --------------------------------------------------------------------------


class _FakeHook:
    def __init__(self) -> None:
        self.handlers: list = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self


class _FakeWindow:
    """pywebview's window surface plus its AppKit sheet.
    ``typed`` stands for entries typed into the page and not saved: a load replaces the page and loses them."""

    def __init__(self, url=None) -> None:
        self.destroyed = False
        self.loaded_urls = []
        self.current_url, self.typed, self.dialogs = url, "", []
        self.native, self.sheet = self, None
        self.events = types.SimpleNamespace(before_show=_FakeHook(), closed=_FakeHook())

    def destroy(self) -> None:
        self.destroyed = True

    def load_url(self, url) -> None:
        self.loaded_urls.append(url)
        self.current_url, self.typed = url, ""

    def attachedSheet(self):
        return self.sheet

    def answer_sheet(self, accepted):
        callback, self.sheet = self.sheet, None
        callback(1000 if accepted else 1001)


class _FakeAlert:
    @classmethod
    def alloc(cls):
        return cls()

    def init(self):
        self.buttons = []
        return self

    def setAlertStyle_(self, style):
        self.style = style

    def setMessageText_(self, title):
        self.title = title

    def setInformativeText_(self, message):
        self.message = message

    def addButtonWithTitle_(self, title):
        self.buttons.append(title)

    def beginSheetModalForWindow_completionHandler_(self, native, callback):
        assert not native.destroyed and native.sheet is None
        native.dialogs.append((self.title, self.message, self.buttons))
        native.sheet = callback


def _install_fake_webview(monkeypatch, on_start=None, *, real_probe=False, ui_jobs=None):
    """``real_probe=False`` answers "a current core" without a request: fixed test ports may hold anything."""
    if not real_probe:
        from ouroboros import launcher_onboarding

        monkeypatch.setattr(launcher_onboarding, "_setup_page_status", lambda _port: 405)
    fake = types.ModuleType("webview")
    fake.windows = []
    fake.active_window = lambda: next((window for window in reversed(fake.windows) if not window.destroyed), None)
    fake.menu = types.ModuleType("webview.menu")
    fake.menu.Menu = lambda title, items: types.SimpleNamespace(title=title, items=items)
    fake.menu.MenuAction = lambda title, function: types.SimpleNamespace(title=title, function=function)
    fake.app_menu = []
    created: dict = {}

    def create_window(title, url=None, js_api=None, **kwargs):
        created.update({"title": title, "url": url, "js_api": js_api, **kwargs})
        window = _FakeWindow(url)
        created["window"] = window
        fake.windows.append(window)
        return window

    def start(*_args, **kwargs):
        created["started"] = True
        if kwargs.get("menu"):  # pywebview 5.4 retains the application menu on an empty list
            fake.app_menu = kwargs["menu"]
        if on_start is not None:
            on_start(created)

    fake.create_window = create_window
    fake.start = start
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setitem(sys.modules, "webview.menu", fake.menu)
    call_after = ui_jobs.append if ui_jobs is not None else lambda func: func()
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(AppHelper=types.SimpleNamespace(callAfter=call_after)))
    monkeypatch.setitem(sys.modules, "AppKit", types.SimpleNamespace(
        NSAlert=_FakeAlert, NSAlertStyleWarning=0, NSAlertFirstButtonReturn=1000))
    return created, fake


def _valid_onboarding_payload() -> dict:
    return {
        "OPENAI_API_KEY": "sk-openai-1234567890",
        "OPENROUTER_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
        "MINIMAX_API_KEY": "",
        "MINIMAX_REGION": "",
        "OPENAI_COMPATIBLE_BASE_URL": "",
        "OPENAI_COMPATIBLE_API_KEY": "",
        "CLOUDRU_FOUNDATION_MODELS_API_KEY": "",
        "TOTAL_BUDGET": 10,
        "OUROBOROS_PER_TASK_COST_USD": 20,
        "OUROBOROS_REVIEW_ENFORCEMENT": "advisory",
        # `light` is the LOWEST runtime rank, so this payload can never trip the
        # elevation ratchet on a process whose baseline another test pinned.
        "OUROBOROS_RUNTIME_MODE": "light",
        "OUROBOROS_SKILLS_REPO_PATH": "",
        "LOCAL_MODEL_SOURCE": "",
        "LOCAL_MODEL_FILENAME": "",
        "LOCAL_MODEL_CONTEXT_LENGTH": 16384,
        "LOCAL_MODEL_N_GPU_LAYERS": -1,
        "LOCAL_MODEL_CHAT_FORMAT": "",
        "LOCAL_ROUTING_MODE": "cloud",
        "OUROBOROS_MODEL": "openai::gpt-5.6-terra",
        "OUROBOROS_MODEL_HEAVY": "",
        "OUROBOROS_MODEL_LIGHT": "",
        "OUROBOROS_MODEL_FALLBACKS": "",
    }


# --------------------------------------------------------------------------
# 1. Startup ordering: gateway first, onboarding after
# --------------------------------------------------------------------------


def test_first_run_onboarding_is_presented_only_after_the_gateway_is_healthy():
    """THE reordering (D-8). The old sequence rendered the wizard before
    server.py existed, so it could not reach /api/* at all — which is why
    connecting an agent subscription during first-run was impossible on desktop.
    Every pre-server safety step is still pre-server: they are preconditions of
    the server itself."""
    import launcher

    src = inspect.getsource(launcher.main)
    order = [
        "acquire_pid_lock()",
        "check_git()",
        "bootstrap_repo()",
        "_prepare_first_run_settings()",
        "_requested_server_port()",
        "lifecycle_thread.start()",
        "_await_server_ready(port, _shutdown_event, lifecycle_thread)",
        "_present_first_run_onboarding(",
    ]
    positions = [src.index(marker) for marker in order]
    assert positions == sorted(positions), f"startup order drifted: {order}"

    # Presented against the AUTHORITATIVE bound port, and only once healthy.
    call_at = src.index("_present_first_run_onboarding(")
    call = src[call_at:call_at + 160]
    assert "onboarding_settings, actual_port" in call
    assert "headless=_headless" in call
    assert "if server_ready and onboarding_required" in src
    # The pre-server wizard window is gone for good.
    assert "_run_first_run_wizard" not in src


def test_launcher_restart_request_is_not_charged_to_the_crash_fuse():
    """A launcher-requested recycle (adopting first-run configuration) must be
    handled like the agent's own code-42 restart: no crash accounting, no crash
    backoff — otherwise four first-run saves would trip the five-crash fuse."""
    import launcher

    loop_src = inspect.getsource(launcher.agent_lifecycle_loop)
    restart_at = loop_src.index("_agent_restart_requested.is_set()")
    crash_at = loop_src.index("crash_times.append(now)")
    fuse_at = loop_src.index("len(crash_times) >= MAX_CRASH_RESTARTS")
    assert restart_at < crash_at < fuse_at
    assert "_agent_restart_requested.clear()" in loop_src


def test_request_agent_restart_flags_intent_then_stops_the_child(monkeypatch):
    import launcher

    stopped = []
    monkeypatch.setattr(launcher, "stop_agent", lambda: stopped.append(True))
    launcher._agent_restart_requested.clear()
    try:
        # No live agent: the flag must NOT be left armed, or the next ordinary
        # agent exit would masquerade as a requested restart and skip the fuse.
        monkeypatch.setattr(launcher, "_agent_proc", None)
        launcher._request_agent_restart()
        assert launcher._agent_restart_requested.is_set() is False
        assert stopped == []

        monkeypatch.setattr(launcher, "_agent_proc", object())
        launcher._request_agent_restart()
        assert launcher._agent_restart_requested.is_set() is True
        assert stopped == [True]
    finally:
        launcher._agent_restart_requested.clear()


# --------------------------------------------------------------------------
# 2. The setup window loads the live page
# --------------------------------------------------------------------------


def test_setup_window_loads_the_live_onboarding_page(monkeypatch):
    from ouroboros import launcher_onboarding

    created, _fake = _install_fake_webview(monkeypatch)

    opened = []
    outcome = launcher_onboarding.present_first_run_onboarding(
        {}, 8899, open_external_url=lambda url: opened.append(url) or {"ok": True},
    )

    assert created["url"] == "http://127.0.0.1:8899/onboarding"
    assert created.get("html") is None
    assert created["started"] is True
    # Window lifecycle and external links, but no settings authority:
    # completion is the same atomic endpoint a browser owner posts to, so a
    # bridge method able to write settings.json would be a live authority with
    # no caller and no audit.
    api = created["js_api"]
    assert callable(getattr(api, "onboarding_finished", None))
    assert api.open_external_url("https://example.test/signin") == {"ok": True}
    assert opened == ["https://example.test/signin"]
    assert not hasattr(api, "save_wizard")
    assert not hasattr(api, "claude_code_status")
    assert not hasattr(api, "install_claude_code")
    assert not hasattr(api, "fetch_compatible_models")
    # Nothing was saved: a window that merely opened is not a completion.
    assert outcome == {"saved": False, "restart_required": False}


def test_closing_the_setup_window_without_saving_is_non_fatal(monkeypatch, caplog):
    """Startup continues and the blocking overlay remains the owner's surface. The host that showed the window
    says it was closed: a run that showed none (headless, an older core's own page) never reads as a close."""
    import launcher
    from ouroboros import launcher_onboarding

    _install_fake_webview(monkeypatch)  # start() returns without any bridge call

    with caplog.at_level(logging.INFO, logger="launcher"):
        assert launcher_onboarding.present_first_run_onboarding(
            {}, 8765, open_external_url=launcher._open_external_url,
        )["saved"] is False
    assert "Setup was closed without saving. Launching anyway" in caplog.text
    # The actual launcher outcome (Main vs terminal two-404 Close) is driven in test_launcher_startup_quit.py.


def test_setup_bridge_reports_restart_required_on_completion(monkeypatch):
    import launcher
    from ouroboros import launcher_onboarding

    def drive(created):
        created["js_api"].onboarding_finished({"ok": True, "restart_required": True})

    _created, fake = _install_fake_webview(monkeypatch, on_start=drive)

    outcome = launcher_onboarding.present_first_run_onboarding(
        {}, 8765, open_external_url=launcher._open_external_url,
    )

    assert outcome == {"saved": True, "restart_required": True}
    assert all(window.destroyed for window in fake.windows)
    # The launcher consumer exercises the recycle and second readiness wait in test_launcher_startup_quit.py.


def test_macos_recovery_uses_the_live_window_and_current_gateway_after_setup(monkeypatch):
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(sys, "platform", "darwin")
    created, webview = _install_fake_webview(monkeypatch)
    gateway, process = {"port": 8899}, object()
    read_endpoint = lambda: (gateway["port"], process) if gateway["port"] is not None else None
    outcome = host.present_first_run_onboarding(
        {}, 8765, open_external_url=lambda url: {"ok": True}, read_endpoint=read_endpoint,
    )
    setup = created["window"]
    assert webview.app_menu[0].title == "Help"
    assert [item.title for item in webview.app_menu[0].items] == ["Open built-in setup"], (
        "a hung web view commits no load, so the menu offers no reload that pretends to rescue one")
    setup_action = webview.app_menu[0].items[0]
    assert setup_action.title == "Open built-in setup"
    setup_action.function()  # no page JavaScript or bridge receiver participates
    assert setup.loaded_urls == ["http://127.0.0.1:8899/onboarding?builtin=1&_ouro_desktop=1"]
    assert outcome == {"saved": False, "restart_required": False}

    gateway["port"] = 8900
    setup_action.function()
    assert setup.loaded_urls[-1] == "http://127.0.0.1:8900/onboarding?builtin=1&_ouro_desktop=1"
    gateway["port"] = None
    setup_action.function()
    assert len(setup.loaded_urls) == 2, "an unavailable generation has no recovery endpoint"

    created["js_api"].onboarding_finished({"ok": True, "restart_required": True})
    assert outcome == {"saved": True, "restart_required": True}
    assert setup.destroyed and webview.active_window() is None
    gateway["port"] = 8901
    setup_action.function()  # retained native menu while no window exists
    failed = webview.create_window("Ouroboros — Startup Failed", html="server unavailable")
    webview.start(private_mode=False)  # retained menu, exactly like the failure path
    assert webview.app_menu[0].items[0] is setup_action
    setup_action.function()
    assert not failed.loaded_urls and len(setup.loaded_urls) == 2
    failed.destroy()

    main = webview.create_window("Ouroboros", url="http://127.0.0.1:8901")
    webview.start(menu=host.setup_recovery_menu(main, read_endpoint))
    (main_action,) = webview.app_menu[0].items
    assert main_action is not setup_action, "the main GUI loop replaces the old binding"
    main_action.function()
    assert main.loaded_urls == ["http://127.0.0.1:8901/onboarding?builtin=1&_ouro_desktop=1"]
    setup_action.function()
    assert len(setup.loaded_urls) == 2
    webview.windows.remove(main)
    main_action.function()
    assert len(main.loaded_urls) == 1, "a retired window is no longer a navigation target"


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_recovery_adds_no_menu_chrome_on_other_platforms(monkeypatch, platform):
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "webview", None)
    assert host.setup_recovery_menu(object(), lambda: pytest.fail("must not read a port")) == []


def test_launcher_binds_both_recovery_menus_to_its_generation_endpoint():
    import launcher

    source = inspect.getsource(launcher.main)
    assert "read_endpoint=_ready_setup_endpoint" in source
    assert "menu=setup_recovery_menu(window, _ready_setup_endpoint)" in source


@pytest.mark.parametrize("changed", [False, True])
def test_help_returns_from_guest_before_probing_the_bound_local_server(monkeypatch, changed):
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(sys, "platform", "darwin")
    gui, worker, home = [], [], []
    _, webview = _install_fake_webview(monkeypatch, ui_jobs=gui)
    main = webview.create_window("Ouroboros", url="http://127.0.0.1:8899")
    endpoint = [8899, object()]
    probe = []
    monkeypatch.setattr(host, "_setup_page_status", lambda port: probe.append(port) or 405)
    monkeypatch.setattr(host, "threading", types.SimpleNamespace(Thread=lambda target, args, **_: types.SimpleNamespace(
        start=lambda: worker.append(lambda: target(*args)))))

    def leave(window, after_home, *, after_visibility):
        assert window is main and after_visibility is False
        home.append(after_home)
        return True

    monkeypatch.setattr(host, "leave_visit", leave)
    (help_action,) = host.setup_recovery_menu(main, lambda: tuple(endpoint))[0].items
    help_action.function()
    assert not probe and not worker and main.loaded_urls == []
    home.pop()()  # native Home, without running any page JS
    assert not probe
    if changed:
        endpoint[1] = object()  # a different generation even though it kept the local port
    worker.pop()()
    if changed:
        assert not probe and not gui and main.loaded_urls == []
    else:
        assert probe == [8899] and main.loaded_urls == []
        gui.pop()()
        assert main.loaded_urls == ["http://127.0.0.1:8899/onboarding?builtin=1&_ouro_desktop=1"]


def test_a_ready_setup_endpoint_keeps_the_process_identity_and_excludes_stop(monkeypatch):
    import launcher

    process = types.SimpleNamespace(poll=lambda: None)
    shutdown = threading.Event()
    monkeypatch.setattr(launcher, "_agent_proc", process)
    monkeypatch.setattr(launcher, "_generation_port", 8765)
    monkeypatch.setattr(launcher, "_agent_stopping", None)
    monkeypatch.setattr(launcher, "_agent_start", None)
    monkeypatch.setattr(launcher, "_shutdown_event", shutdown)
    assert launcher._ready_setup_endpoint() == (8765, process)
    new = types.SimpleNamespace(poll=process.poll)
    monkeypatch.setattr(launcher, "_agent_proc", new)
    assert launcher._ready_setup_endpoint()[1] is new
    monkeypatch.setattr(launcher, "_agent_stopping", new)
    assert launcher._ready_setup_endpoint() is None
    monkeypatch.setattr(launcher, "_agent_stopping", None)
    shutdown.set()
    assert launcher._ready_setup_endpoint() is None
    shutdown.clear()
    new.poll = lambda: 1
    assert launcher._ready_setup_endpoint() is None


# --------------------------------------------------------------------------
# 2b. The core the launcher reached decides where setup lives
# --------------------------------------------------------------------------


@contextlib.contextmanager
def _served(app):
    """``app`` on a loopback port this test owns (port 0), stopped on exit."""
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, name="setup-entry-core", daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "the test core did not start"
        time.sleep(0.01)
    try:
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(10)


def _current_core(tmp_path):
    """The current gateway's routes behind its auth gate, as the launcher's loopback requests meet them."""
    from ouroboros.gateway.router import collect_routes
    from ouroboros.server_auth import NetworkAuthGate

    return NetworkAuthGate(Starlette(routes=collect_routes(data_dir=tmp_path)))


def _older_core(setup_reads: list, *, main_page: bool = True, fail_first: bool = False):
    """A core before ``/onboarding`` (v6.87.5's routes): its main page builds setup from ``/api/onboarding``,
    whose GET may write settings, so every run of that handler is recorded. Without ``web/index.html`` that
    core's ``/`` answers 404 (v6.87.5 ``server_web.make_index_page``) while its API keeps serving."""

    async def legacy_setup(request):
        setup_reads.append(request.method)
        return PlainTextResponse("legacy wizard", status_code=500 if fail_first and len(setup_reads) == 1 else 200)

    async def index_page(_request):
        if main_page:
            return PlainTextResponse("main page")
        return HTMLResponse("<html><body><h1>Ouroboros — web/ not found</h1></body></html>", status_code=404)

    return Starlette(routes=[Route("/", endpoint=index_page), Route("/api/onboarding", endpoint=legacy_setup)])


@pytest.mark.parametrize("core", ["current", "older", "older-without-main-page"])
def test_both_setup_entries_follow_the_core_they_reach(monkeypatch, tmp_path, caplog, core):
    """#4411: a launcher can start a preserved checkout's older core, which has no /onboarding. First run then
    opens no setup window (that core's own main window offers its setup), and Help over that main page, where
    entries may be typed but not saved, only reloads after consent. A core with neither page gets a terminal
    notice with no Help binding. A real main window's Help can still explain two 404s without navigating. A
    current core keeps both entries as they were. Neither probe runs the older core's setup read."""
    from ouroboros import launcher_onboarding as host
    from ouroboros.standalone_page import window_page

    monkeypatch.setattr(sys, "platform", "darwin")
    rendered = []
    if core == "older-without-main-page":
        assert host.window_page is window_page

        def render_notice(title, body):
            html = window_page(title, body)
            rendered.append(html)
            return html

        monkeypatch.setattr(host, "window_page", render_notice)
    setup_reads, attached = [], []
    app = _current_core(tmp_path) if core == "current" else _older_core(setup_reads, main_page=core == "older")
    with _served(app) as port, caplog.at_level(logging.INFO, logger="launcher"):
        created, webview = _install_fake_webview(monkeypatch, real_probe=True)
        process = object()
        read_endpoint = lambda: (port, process)
        outcome = host.present_first_run_onboarding({}, port, open_external_url=lambda url: {"ok": True},
                                                    read_endpoint=read_endpoint, attach=attached.append)
        first_run = dict(created)
        if core == "current":  # that window's own Help, while it is the active one
            webview.app_menu[0].items[0].function()
        else:
            assert webview.app_menu == []  # no menu was bound to a terminal notice
        main = webview.create_window("Ouroboros", url=f"http://127.0.0.1:{port}")
        main.typed = "sk-typed-not-saved"
        (help_action,) = host.setup_recovery_menu(main, read_endpoint)[0].items
        help_action.function()
        if core != "current":
            title, message, buttons = main.dialogs[0]
            assert (main.loaded_urls, main.typed) == ([], "sk-typed-not-saved")
            if core == "older":
                assert "Reload" in title and "unsaved entries" in message and buttons == ["OK", "Cancel"]
                main.answer_sheet(False)
                assert (main.loaded_urls, main.typed) == ([], "sk-typed-not-saved")
            else:
                assert title == "Setup cannot open" and "web/index.html" in message and buttons == ["OK"]
                main.answer_sheet(True)

    assert outcome == (None if core == "older-without-main-page" else {"saved": False, "restart_required": False})
    assert setup_reads == []
    if core == "current":
        assert first_run["url"] == f"http://127.0.0.1:{port}/onboarding" and attached == [first_run["window"]]
        recovery_url = f"http://127.0.0.1:{port}/onboarding?builtin=1&_ouro_desktop=1"
        assert first_run["window"].loaded_urls == [recovery_url]
        assert main.loaded_urls == [recovery_url] and main.dialogs == []
        assert "Setup was closed without saving" in caplog.text
        return
    assert "closed without saving" not in caplog.text, "no setup window was there to close"
    assert main.loaded_urls == [] and main.typed == "sk-typed-not-saved"
    if core == "older":
        assert first_run == {} and attached == []
        return
    notice = first_run["window"]
    assert (first_run["title"], first_run["url"], first_run["js_api"], attached) == ("Ouroboros — Setup", None, None, [notice])
    assert rendered == [first_run["html"]], "create_window must receive the shared renderer's HTML"
    assert all(part in first_run["html"] for part in host._NO_SETUP) and first_run["started"]
    assert (notice.loaded_urls, notice.dialogs) == ([], [])


def test_help_retries_an_old_overlay_that_failed_its_only_read(monkeypatch):
    """A loopback core in the shape of v6.87.5; the fake window runs its one setup read per main-page load."""
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(sys, "platform", "darwin")
    setup_reads = []
    with _served(_older_core(setup_reads, fail_first=True)) as port:
        _created, webview = _install_fake_webview(monkeypatch, real_probe=True)
        origin, process = f"http://127.0.0.1:{port}", object()
        main_url = origin + "/?_ouro_desktop=1"
        main = webview.create_window("Ouroboros", url=main_url)
        page = []
        navigate = main.load_url
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def load(url):
            navigate(url)
            assert url == main_url
            try:
                with opener.open(origin + "/api/onboarding", timeout=2) as response:
                    page.append(response.read())
            except urllib.error.HTTPError as exc:
                page.append(exc.code)
                exc.close()

        main.load_url = load
        load(main_url)  # starts the native page; its first and only overlay read fails
        (help_action,) = host.setup_recovery_menu(main, lambda: (port, process))[0].items
        help_action.function()
        assert page == [500] and setup_reads == ["GET"]
        main.answer_sheet(True)
        assert main.loaded_urls == [main_url, main_url]
        assert page == [500, b"legacy wizard"] and setup_reads == ["GET", "GET"]


@pytest.mark.parametrize("unanswered", ["OPTIONS", "HEAD", 503, 401, 303])
def test_help_keeps_the_document_until_the_same_core_answers(monkeypatch, unanswered):
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(host, "_PROBE_TIMEOUT_SEC", 0.2)
    setup_reads, requests = [], []
    old = _older_core(setup_reads)

    async def recovering(scope, receive, send):
        if scope["type"] == "http":
            method = scope["method"]
            requests.append((method, scope["path"], scope["query_string"]))
            if requests.count(requests[-1]) == 1:
                if method == unanswered:
                    await asyncio.sleep(0.5)
                elif method == "OPTIONS" and isinstance(unanswered, int):
                    await Response(status_code=unanswered, headers={"Location": "/auth/login"})(scope, receive, send)
                    return
        await old(scope, receive, send)

    with _served(recovering) as port:
        _, webview = _install_fake_webview(monkeypatch, real_probe=True)
        origin, process = f"http://127.0.0.1:{port}/", object()
        main = webview.create_window("Ouroboros", url=origin)
        main.typed = "unsaved"
        (action,) = host.setup_recovery_menu(main, lambda: (port, process))[0].items
        action.function()
        assert (main.current_url, main.typed, main.loaded_urls, main.dialogs) == (origin, "unsaved", [], [])
        action.function()
        assert main.dialogs[0][2] == ["OK", "Cancel"]
        assert main.typed == "unsaved" and not main.loaded_urls
        main.answer_sheet(True)
        assert main.loaded_urls == [origin + "?_ouro_desktop=1"]
        options, head = ("OPTIONS", "/onboarding", b""), ("HEAD", "/", b"")
        assert requests == ([options, head] if unanswered == "HEAD" else [options]) + [options, head]
        assert setup_reads == []  # the launcher never reads the old settings-writing endpoint


def test_terminal_setup_notice_is_not_started_if_quit_arrives_during_render(monkeypatch):
    from ouroboros import launcher_onboarding as host
    from ouroboros.launcher_background import Background

    created, webview = _install_fake_webview(monkeypatch, real_probe=True)
    monkeypatch.setattr(host, "_answer", lambda *_: 404)
    stop = threading.Event()
    closed = threading.Event()

    def close_startup():
        background.end_setup(lambda: None, webview.windows)
        closed.set()

    background = Background(close_startup, lambda: 0, stop)

    def render(*_):
        background.request_quit()
        assert closed.wait(2), "the closer has already visited the window registry"
        return "setup unavailable"

    monkeypatch.setattr(host, "window_page", render)
    host.present_first_run_onboarding({}, 8765, open_external_url=lambda _url: {}, stopping=stop.is_set,
                                      background=background)
    assert not created and not webview.windows


@pytest.mark.parametrize("order", ["shown-first", "teardown-first", "callback-before-bit", "already-closed"])
def test_quit_during_terminal_notice_registration_closes_it_at_native_readiness(monkeypatch, order):
    from ouroboros import launcher_onboarding as host
    from ouroboros.launcher_background import Background

    _, webview = _install_fake_webview(monkeypatch, real_probe=True)
    monkeypatch.setattr(host, "_answer", lambda *_: 404)
    stop, finish_teardown, teardown_done = threading.Event(), threading.Event(), threading.Event()
    shown_latch, callback_reached = threading.Event(), threading.Event()
    attempts = []

    class Shown(_FakeHook):
        def is_set(self):
            return shown_latch.is_set()

        def wait(self):
            callback_reached.set()
            assert shown_latch.wait(3), "the native event sets the bit after launching its callbacks"

    shown = Shown()

    def close_startup():
        assert finish_teardown.wait(3)
        try:
            background.end_setup(lambda: None, webview.windows)
        except TimeoutError:
            pass  # a pre-ready destroy timed out. The attempted dispatch remains in attempts.
        finally:
            teardown_done.set()

    background = Background(close_startup, lambda: 0, stop)
    register = webview.create_window
    quit_thread = threading.Thread(target=background.request_quit)

    def create_window(*args, **kwargs):
        quit_thread.start()
        assert stop.wait(2), "Quit latches even while registration holds the admission lock"
        notice = register(*args, **kwargs)
        notice.events.shown = shown

        def destroy():
            attempts.append(shown_latch.is_set())
            if not shown_latch.is_set():
                raise TimeoutError("model the pywebview 5.4 wait(20) expiring before shown")
            # An asynchronous native close need not remove the notice on this same Python turn.

        notice.destroy = destroy
        return notice

    def run_shown_handlers():
        try:
            for handler in shown.handlers:
                handler()
        finally:
            callback_reached.set()

    def start(**kwargs):
        (notice,) = webview.windows
        worker = threading.Thread(target=run_shown_handlers, daemon=True)
        if order == "shown-first":
            shown_latch.set()
            run_shown_handlers()
            assert not attempts, "showing the notice cannot interrupt Quit's teardown"
        elif order == "callback-before-bit":
            worker.start()  # pywebview starts the callback thread before it sets shown's wait bit
            assert callback_reached.wait(3)
        finish_teardown.set()
        assert teardown_done.wait(3), "Quit's teardown does not wait on the notice being shown"
        if order == "already-closed":
            webview.windows.remove(notice)  # the native close removes it before delivering the closed event
        shown_latch.set()
        if order == "callback-before-bit":
            worker.join(3)
            assert not worker.is_alive()
        elif order != "shown-first":
            run_shown_handlers()
        if order == "already-closed":
            assert attempts == [], "do not dispatch close to a disappeared notice"
        else:
            assert attempts == [True], "one close after native readiness; no owner retry"
            background.end_setup(lambda: None, webview.windows)  # another close body before the backend removes it
            assert attempts == [True], "a native close already dispatched is not sent again"
            webview.windows.remove(notice)

    monkeypatch.setattr(webview, "create_window", create_window)
    monkeypatch.setattr(webview, "start", start)
    try:
        assert host.present_first_run_onboarding({}, 8765, open_external_url=lambda _url: {}, stopping=stop.is_set,
                                                  background=background) is None
    finally:
        finish_teardown.set()
        shown_latch.set()
        if quit_thread.ident is not None:
            quit_thread.join(2)
    assert shown_latch.is_set() and teardown_done.is_set() and not webview.windows
    assert background._setup_notice is None


def _answering(status: int):
    """A server answering every request with ``status`` (and a Location, for a redirect)."""
    async def answer(_request):
        return Response(status_code=status, headers={"Location": "/"})

    return _served(Starlette(routes=[Route("/{path:path}", endpoint=answer, methods=["GET", "OPTIONS"])]))


@contextlib.contextmanager
def _closed_port():
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        yield reserved.getsockname()[1]  # keep ownership without listening throughout the probe


@contextlib.contextmanager
def _silent_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)  # the kernel accepts the connection; nothing ever answers
        yield listener.getsockname()[1]


@pytest.mark.parametrize("probe", ["_setup_page_status", "_main_page_status"])
@pytest.mark.parametrize("serve, status", [
    pytest.param(lambda: _answering(404), 404, id="the-cores-404"),
    pytest.param(lambda: _answering(401), 401, id="auth-refusal"),
    pytest.param(lambda: _answering(303), 303, id="redirect-not-followed"),
    pytest.param(lambda: _answering(500), 500, id="server-error"),
    pytest.param(_closed_port, None, id="no-listener"),
    pytest.param(_silent_port, None, id="no-answer"),
])
def test_setup_probes_keep_exact_answers(monkeypatch, probe, serve, status):
    """The current core's answer reaches the Help policy without being collapsed into present/absent."""
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(host, "_PROBE_TIMEOUT_SEC", 0.3)
    with serve() as port:
        assert getattr(host, probe)(port) == status


def test_a_proxy_never_answers_for_the_core(monkeypatch):
    """A proxy the environment names, answering 404 for everything, decides nothing: the probes ask the core."""
    from ouroboros import launcher_onboarding as host

    async def page(_request):
        return PlainTextResponse("page")

    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    core = Starlette(routes=[Route("/", endpoint=page), Route("/onboarding", endpoint=page)])
    with _answering(404) as proxy, _served(core) as port:
        for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{proxy}")
        assert (host._setup_page_status(port), host._main_page_status(port)) == (405, 200)


@pytest.mark.parametrize("moved", ["generation", "stopped", "closed", "inactive"])
@pytest.mark.parametrize("when", ["options", "head", "delivery", "confirmation"])
def test_help_loads_nothing_when_its_target_moved(monkeypatch, moved, when):
    """Snapshot process identity even on a reused port; judge the window on the Cocoa turn and after the sheet."""
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(sys, "platform", "darwin")
    jobs, first = [], types.SimpleNamespace(pid=100)
    _created, webview = _install_fake_webview(monkeypatch, ui_jobs=jobs)
    gateway = {"endpoint": (8899, first)}
    main = webview.create_window("Ouroboros", url="http://127.0.0.1:8899")
    (help_action,) = host.setup_recovery_menu(main, lambda: gateway["endpoint"])[0].items

    def move():
        if moved == "generation":
            gateway["endpoint"] = (8899, types.SimpleNamespace(pid=100))  # same port, even same PID, different handle
        elif moved == "stopped":
            gateway["endpoint"] = None
        elif moved == "closed":
            main.destroy()
            webview.windows.remove(main)
        else:
            webview.create_window("Successor")

    def options(_port):
        if when == "options":
            move()
        return 404

    def head(_port):
        if when == "head":
            move()
        return 200

    monkeypatch.setattr(host, "_setup_page_status", options)
    monkeypatch.setattr(host, "_main_page_status", head)
    main.typed = "unsaved"
    help_action.function()
    if when == "delivery":
        move()
    while jobs:
        jobs.pop(0)()
    if when == "confirmation":
        assert main.sheet is not None
        main.answer_sheet(True)  # the confirmed continuation is queued but cannot navigate by itself
        move()
        jobs.pop(0)()
    else:
        assert main.dialogs == []
    assert (main.loaded_urls, main.typed) == ([], "unsaved")
    if moved == "generation":  # a fresh click on that same window reaches the reused port
        monkeypatch.setattr(host, "_setup_page_status", lambda _port: 404)
        monkeypatch.setattr(host, "_main_page_status", lambda _port: 200)
        help_action.function()
        jobs.pop(0)()
        main.answer_sheet(True)
        jobs.pop(0)()
        assert main.loaded_urls == ["http://127.0.0.1:8899/?_ouro_desktop=1"]


# --------------------------------------------------------------------------
# 3. Fresh-install proofs
# --------------------------------------------------------------------------


def test_the_desktop_setup_window_cannot_write_settings_at_all(monkeypatch, tmp_path):
    """D-8 closed: the desktop host has NO save path of its own.

    The one deliberately preserved exception was authoring the fresh-install
    `light` safety coverage. A fresh install now reads `light` without any writer,
    and the write that creates the file saves it (see
    `test_a_desktop_shaped_completion_still_authors_light_on_a_fresh_install`
    in tests/test_onboarding_complete_endpoint.py), so the exception is gone and
    the lowering ratchet is the ONLY rule an ordinary save sees: below `light`
    before a settings file exists, below `full` once a file omits the level."""
    from ouroboros import config as cfg
    from ouroboros import launcher_onboarding

    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SAFETY_MODE", raising=False)

    # Generic (non-owner) save of a lowering: refused on a fresh install.
    with pytest.raises(PermissionError, match="OUROBOROS_SAFETY_MODE lowering refused"):
        cfg.save_settings({"OUROBOROS_SAFETY_MODE": "off", "TOTAL_BUDGET": 10})
    assert not (tmp_path / "settings.json").exists()

    seen = {}

    def drive(created):
        api = created["js_api"]
        seen["methods"] = [n for n in dir(api) if not n.startswith("_")]
        api.onboarding_finished({"ok": True, "restart_required": True})

    _created, _fake = _install_fake_webview(monkeypatch, on_start=drive)
    outcome = launcher_onboarding.present_first_run_onboarding(
        {}, 8765, open_external_url=lambda url: {"ok": False},
    )

    # Completion, the external opener and the caption tint: none of them writes settings.
    assert seen["methods"] == ["onboarding_finished", "open_external_url", "set_native_appearance"]
    assert outcome == {"saved": True, "restart_required": True}
    # The window reported completion, and the LAUNCHER still wrote nothing: the
    # bytes on disk (if any) came from the endpoint the page posted to.
    assert not (tmp_path / "settings.json").exists()

    # With a settings file present that omits the level, `light` is a lowering too.
    (tmp_path / "settings.json").write_text(json.dumps({"TOTAL_BUDGET": 10}), encoding="utf-8")
    with pytest.raises(PermissionError, match="OUROBOROS_SAFETY_MODE lowering refused"):
        cfg.save_settings({"OUROBOROS_SAFETY_MODE": "light", "TOTAL_BUDGET": 10})


def test_the_launcher_never_authors_settings_during_first_run(monkeypatch, tmp_path):
    """The invariant the old bridge-validation test guarded, at its new home.

    Payload validation and the refusal-writes-nothing rule now belong to the
    completion endpoint (tests/test_onboarding_complete_endpoint.py:
    `test_subscription_alone_does_not_satisfy_the_launch_gate`). What remains
    true HERE is stronger and simpler: presenting first-run onboarding writes
    nothing, whatever the page does."""
    from ouroboros import config as cfg
    from ouroboros import launcher_onboarding

    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)

    def drive(created):
        # Nothing on the bridge can persist, so a page that tries finds no door.
        assert not hasattr(created["js_api"], "save_wizard")

    _install_fake_webview(monkeypatch, on_start=drive)
    outcome = launcher_onboarding.present_first_run_onboarding(
        {}, 8765, open_external_url=lambda url: {"ok": False},
    )

    assert outcome["saved"] is False
    assert not (tmp_path / "settings.json").exists()


def test_pre_server_normalization_never_writes_the_settings_file(monkeypatch, tmp_path):
    """The launcher normalizes provider defaults before starting the server and
    persists NONE of it — on a fresh install OR on an existing one.

    The fresh-install half was always the rule (creating settings.json here would
    destroy the freshness every install-time proof is gated on); the existing-install
    half is the same objection without the carve-out. Startup is a read, and a read
    that rewrites the file it read turns a normalization into an owner decision.
    Nothing is lost: the normalization is applied to the environment here and
    re-derived by every reader, and the completion save persists it."""
    from ouroboros import config as cfg
    from ouroboros import launcher_onboarding

    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(launcher_onboarding, "load_settings", lambda: {})
    applied: list = []
    monkeypatch.setattr(launcher_onboarding, "_apply_settings_to_env", applied.append)
    monkeypatch.setattr(
        launcher_onboarding,
        "apply_runtime_provider_defaults",
        lambda settings: (dict(settings), True, ["OUROBOROS_MODEL_LIGHT"]),
    )
    assert not hasattr(launcher_onboarding, "save_settings"), (
        "the launcher bound a settings writer again"
    )

    _settings, onboarding_required = launcher_onboarding.prepare_first_run_settings()

    assert onboarding_required is True
    assert len(applied) == 1, "the normalization must still reach the environment"
    assert not (tmp_path / "settings.json").exists()

    # An install that ALREADY has a settings file is not a licence to rewrite it.
    (tmp_path / "settings.json").write_text("{}", encoding="utf-8")
    before = (tmp_path / "settings.json").read_bytes()
    launcher_onboarding.prepare_first_run_settings()
    assert (tmp_path / "settings.json").read_bytes() == before
    assert len(applied) == 2


@pytest.mark.parametrize("case", ["operator", "source-only", "cleared-before-setup", "cleared-before-spawn"])
def test_local_readiness_across_launcher_and_server_projection(monkeypatch, tmp_path, case):
    """Drive both launcher reads, then the server's real readiness call with its inherited env.

    Stop at the process and readiness boundaries: no GUI, server process, listening socket or model.
    """
    import launcher
    import server
    from ouroboros import config, launcher_onboarding
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV, skill_environ

    class BoundaryReached(Exception):
        pass

    path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(launcher, "DATA_DIR", tmp_path)
    monkeypatch.setattr(launcher, "REPO_DIR", tmp_path)
    monkeypatch.setattr(launcher, "_agent_proc", None)
    monkeypatch.setattr(launcher, "_agent_start", None)
    monkeypatch.setattr(launcher, "_shutdown_event", threading.Event())
    env = {key: value for key, value in os.environ.items() if key not in config.SETTINGS_DEFAULTS}
    for key in (PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV):
        env.pop(key, None)
    monkeypatch.setattr(os, "environ", env)
    source = "/models/c12-fixture.gguf"
    operator = case == "operator"
    if operator or case == "source-only":
        env["LOCAL_MODEL_SOURCE"] = source
        if operator:
            env.update(USE_LOCAL_MAIN="true", LOCAL_MODEL_CONTEXT_LENGTH="032768", OUROBOROS_UI_DIR="none")
        else:
            env["LOCAL_MODEL_CONTEXT_LENGTH"] = "not-a-number"  # coercion to the default is not an override
    else:
        path.write_text(json.dumps({"LOCAL_MODEL_SOURCE": source, "USE_LOCAL_MAIN": True}), encoding="utf-8")
        if case == "cleared-before-setup":
            assert launcher_onboarding.prepare_first_run_settings()[1] is False  # previous document projection
            path.unlink()

    _settings, setup_required = launcher_onboarding.prepare_first_run_settings()
    if case == "cleared-before-spawn":
        path.unlink()  # the retained launcher now reads the cleared profile again at spawn

    spawned: list[tuple] = []

    def capture_spawn(_cmd, **kwargs):
        child_env = kwargs["env"]
        spawned.append((child_env.get("LOCAL_MODEL_SOURCE"), child_env.get("USE_LOCAL_MAIN")))
        monkeypatch.setattr(os, "environ", child_env)
        raise BoundaryReached("server spawn")

    monkeypatch.setattr(launcher, "_hidden_popen", capture_spawn)
    with pytest.raises(BoundaryReached, match="server spawn"):
        launcher.start_agent(port=1)

    observed: list[tuple] = []

    def capture_readiness(settings):
        local = skill_environ()
        observed.append((server_readiness(settings), settings["LOCAL_MODEL_SOURCE"],
                         local.get("USE_LOCAL_MAIN"), local.get("LOCAL_MODEL_CONTEXT_LENGTH"),
                         settings["OUROBOROS_UI_DIR"]))
        raise BoundaryReached("server readiness")

    server_readiness = server.has_startup_ready_provider
    monkeypatch.setattr(server, "has_startup_ready_provider", capture_readiness)
    monkeypatch.setattr(server, "BOOT", types.SimpleNamespace(reset=lambda: None))
    monkeypatch.setattr(server, "admit_data_root", lambda *_: None)
    monkeypatch.setattr(server.process_scope, "initialize_installation_scope", lambda *_: None)
    monkeypatch.setattr(server.store_switch, "start", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "bind_body_lifespan", lambda *_a, **_k: None)
    monkeypatch.setattr(server.served_ui, "apply", lambda *_: None)
    monkeypatch.setattr(config, "initialize_runtime_mode_baseline", lambda: None)
    monkeypatch.setattr(server, "_set_ws_event_loop", lambda *_: None)
    for name in ("_extensions_ready", "_supervisor_ready", "_supervisor_stop"):
        monkeypatch.setattr(server, name, threading.Event())
    for name in ("_event_loop", "_dialogue_bridge"):
        monkeypatch.setattr(server, name, None)
    app = types.SimpleNamespace(state=types.SimpleNamespace(drive_root=tmp_path))

    async def boot():
        async with server.lifespan(app):
            pytest.fail("server never passed through the readiness decision")

    with pytest.raises(BoundaryReached, match="server readiness"):
        asyncio.run(boot())

    assert not path.exists()
    has_source = operator or case == "source-only"
    assert spawned == [(source if has_source else None, "True" if operator else "False")]
    assert (setup_required, observed) == (
        not (operator or case == "cleared-before-spawn"),
        [(operator, source if has_source else "",
          "True" if operator else None, "32768" if operator else None, "none" if operator else "")],
    )


def test_server_boot_never_writes_the_settings_file():
    """The server's boot normalization is APPLIED in-process and persisted
    nowhere (spec 4.3.5: start-time mutators are retired). Every reader
    re-derives the same normalization through the shared read seam, so a
    start-time write would only make boot a second author of settings.json —
    on a host where the server now starts BEFORE first-run onboarding, that
    author would create the file the wizard is proved not to have yet."""
    import ast
    import textwrap

    import server

    source = inspect.getsource(server.lifespan)
    tree = ast.parse(textwrap.dedent(source))

    # Asserted on the syntax, not on the text: a comment that merely mentions
    # save_settings must not be able to fail or to satisfy this.
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert "save_settings" not in called
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert "SETTINGS_PATH" not in imported
    # The normalization still runs, still reaches the environment, and only then
    # is the owner's runtime-mode baseline pinned against it.
    applied_at = source.index("= apply_runtime_provider_defaults(")
    env_at = source.index("_apply_settings_to_env(settings)")
    baseline_at = source.index("initialize_runtime_mode_baseline()")
    assert applied_at < env_at < baseline_at


def test_server_boot_leaves_the_settings_bytes_alone(tmp_path, monkeypatch, request):
    """The behavioural half of the pin above. A REAL lifespan boot over a document
    whose provider normalization reports a change (a product-authored Heavy default
    the normalization clears — the kind of change the retired boot write persisted)
    leaves the file's bytes and mtime untouched. The syntactic pin is the fast
    tripwire; this one also catches a boot write that reaches the disk through some
    helper other than the named saver.

    The boot managed-update thread is the one lifespan job stubbed for a reason of its
    own rather than for scope: it is a daemon whose work races this assertion anyway,
    and it reaches for the MANAGED REPO — running it would have this pin fetch from
    whatever ``REPO_DIR`` resolves to in the process that happens to run pytest."""
    import server as srv
    from ouroboros import config as cfg
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    document = {"OUROBOROS_MODEL_HEAVY": "anthropic/claude-opus-" + "4.7",
                "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}
    assert apply_runtime_provider_defaults(dict(document))[1] is True, (
        "the fixture must give boot something it could persist")
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_MODEL", raising=False)
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    # ``srv.app`` is the auth-gate wrapper; the inner Starlette state carries the roots.
    monkeypatch.setattr(srv.app.app.state, "drive_root", drive_root, raising=False)
    monkeypatch.setattr(srv.app.app.state, "repo_dir", tmp_path / "repo", raising=False)

    class _NoServer:
        def __init__(self, _config):
            self.should_exit = False

        async def serve(self):
            return None

    # Everything the boot segment does NOT own is stubbed; the settings read, the
    # provider normalization and any writer stay real, which is the point.
    monkeypatch.setattr(srv, "_apply_settings_to_env", lambda *_a, **_k: None)
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda *_a, **_k: False)
    monkeypatch.setattr("ouroboros.server_runtime.has_local_routing", lambda *_a, **_k: False)
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", lambda *_a, **_k: None)
    monkeypatch.setattr(srv, "_boot_managed_update_tasks", lambda *_a, **_k: None)
    monkeypatch.setattr(srv.uvicorn, "Server", _NoServer)
    monkeypatch.setattr("ouroboros.launcher_bootstrap.ensure_data_skills_seeded", lambda: None)
    monkeypatch.setattr("ouroboros.server_auth.get_configured_network_password", lambda: "")
    from tests._room_history_lifespan import own_room_history_generations

    own_room_history_generations(monkeypatch, request)  # the reader its live lifespan publishes (#4877)
    before = settings_path.read_bytes()
    before_mtime = settings_path.stat().st_mtime_ns
    running = set(threading.enumerate())

    with TestClient(srv.app):
        pass
    # The lifespan hands the drive root to its import owner, a daemon that then runs the steps
    # waiting on publication; a slow runner is still inside them when the client closes.
    for thread in set(threading.enumerate()) - running:
        if thread.name in ("current-store-import", "store-ready-steps"):
            thread.join(60)

    assert settings_path.read_bytes() == before, "boot rewrote the settings document"
    assert settings_path.stat().st_mtime_ns == before_mtime


# --------------------------------------------------------------------------
# 4. The served wizard host
# --------------------------------------------------------------------------


def _routes_app(tmp_path):
    from ouroboros.gateway.router import collect_routes

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    return app


def test_onboarding_page_is_served_without_a_provider_or_a_supervisor(monkeypatch, tmp_path):
    """No provider configured, no supervisor in this process at all: the wizard
    host is still reachable, because a gateway without a supervisor is a normal
    runtime state (ARCHITECTURE §2)."""
    from ouroboros.gateway import onboarding_host

    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(onboarding_host, "load_settings", lambda: {})

    with TestClient(_routes_app(tmp_path)) as client:
        response = client.get("/onboarding")

    assert response.status_code == 200
    assert 'src="/onboarding/static/modules/onboarding_wizard.js"' in response.text
    assert 'href="/onboarding/static/onboarding.css"' in response.text
    assert "__OURO_ONBOARDING_BOOTSTRAP__" in response.text
    assert response.headers["cache-control"] == "no-store"
    # Side-effect-free: serving the page authors nothing.
    assert not settings_path.exists()


def test_onboarding_readiness_probe_still_gates_the_blocking_overlay(monkeypatch, tmp_path):
    from ouroboros.gateway import onboarding_host  # the probe reads the one live Setup derivation

    monkeypatch.setattr(onboarding_host, "load_settings", lambda: {})
    with TestClient(_routes_app(tmp_path)) as client:
        unconfigured = client.get("/api/onboarding")
    assert unconfigured.status_code == 200

    monkeypatch.setattr(
        onboarding_host, "load_settings", lambda: {"OPENROUTER_API_KEY": "sk-or-v1-configured"}
    )
    with TestClient(_routes_app(tmp_path)) as client:
        configured = client.get("/api/onboarding")
    assert configured.status_code == 204


# --------------------------------------------------------------------------
# 4b. Neither onboarding surface may write, and neither may serve a credential.
#
# Self-contained on purpose (own app builder, own imports): these guard a
# defect that was live on this branch, and the completion branch is rewriting
# the section above them. A merge that drops their helper must fail loudly
# instead of quietly deleting the proof.
# --------------------------------------------------------------------------


def _onboarding_client(tmp_path):
    from starlette.applications import Starlette as _Starlette
    from starlette.testclient import TestClient as _TestClient

    from ouroboros.gateway.router import collect_routes

    app = _Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    return _TestClient(app)


def test_the_readiness_probe_never_authors_settings_json(monkeypatch, tmp_path):
    """A GET must never be the first author of settings.json (D-8).

    The fixture is the case that actually persisted: a fresh local-first install
    whose normalization changes a value (today the retired shipped Heavy default it
    clears). That write created the file before the owner had answered anything,
    destroying the fresh-install proof the install presets and the `light` safety
    default are both gated on.
    """
    from ouroboros.config import SETTINGS_DEFAULTS
    from ouroboros.gateway import onboarding_host, settings as gw_settings
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    settings_path = tmp_path / "settings.json"
    saves: list = []
    fresh_local_first = dict(SETTINGS_DEFAULTS)
    fresh_local_first["LOCAL_MODEL_SOURCE"] = "Qwen/Qwen2.5-7B-Instruct-GGUF"
    fresh_local_first["OUROBOROS_MODEL_HEAVY"] = "google/gemini-3.5-flash"

    # Normalization must still have something to change, or the fixture would
    # prove nothing about persistence.
    _normalized, changed, _keys = apply_runtime_provider_defaults(dict(fresh_local_first))
    assert changed is True

    monkeypatch.setattr(onboarding_host, "load_settings", lambda: dict(fresh_local_first))
    monkeypatch.setattr(
        gw_settings, "save_settings",
        lambda *a, **k: (saves.append(a), settings_path.write_text("{}", encoding="utf-8")),
        raising=False,
    )
    with _onboarding_client(tmp_path) as client:
        assert client.get("/api/onboarding").status_code == 200

    assert saves == []
    assert not settings_path.exists()


def test_onboarding_page_route_is_declared_on_the_gateway_boundary():
    from ouroboros.gateway.contracts import HTTP_ENDPOINTS

    assert "GET /onboarding" in HTTP_ENDPOINTS
    assert "GET /api/onboarding" in HTTP_ENDPOINTS
    assert "POST /api/onboarding/subagents/preview" in HTTP_ENDPOINTS
    # The page and the atomic completion it posts to are both on the boundary:
    # every host now finishes through the same one transaction.
    assert "POST /api/onboarding/complete" in HTTP_ENDPOINTS


_SECRET_CANARIES = {
    "OPENROUTER_API_KEY": "sk-or-SECRETCANARY123",
    "OPENAI_API_KEY": "sk-openai-SECRETCANARY124",
    "OPENAI_COMPATIBLE_API_KEY": "compat-SECRETCANARY125",
    "CLOUDRU_FOUNDATION_MODELS_API_KEY": "cloudru-SECRETCANARY126",
    "MINIMAX_API_KEY": "minimax-SECRETCANARY127",
    "ANTHROPIC_API_KEY": "sk-ant-SECRETCANARY128",
    "GIGACHAT_CREDENTIALS": "giga-SECRETCANARY129",
    "GIGACHAT_PASSWORD": "gigapw-SECRETCANARY130",
    "GITHUB_TOKEN": "ghp-SECRETCANARY131",
    "OUROBOROS_NETWORK_PASSWORD": "netpw-SECRETCANARY132",
}


def _leaked(text: str) -> list:
    return sorted(key for key, value in _SECRET_CANARIES.items() if value in text)


def test_the_onboarding_page_route_serves_no_stored_credential(monkeypatch, tmp_path):
    """`GET /onboarding` is unauthenticated on every host and has no startup
    gate at all — it always serves. On a supported non-loopback bind with no
    OUROBOROS_NETWORK_PASSWORD, anything in that page is readable by anyone on
    the LAN, so a stored credential must not be in it."""
    from ouroboros.gateway import onboarding_host

    monkeypatch.setattr(onboarding_host, "load_settings", lambda: dict(_SECRET_CANARIES))
    with _onboarding_client(tmp_path) as client:
        response = client.get("/onboarding")

    assert response.status_code == 200
    assert _leaked(response.text) == []
    # …and the page still tells the wizard the providers ARE configured.
    assert "***set***" in response.text


def test_the_readiness_probe_body_serves_no_stored_credential(monkeypatch, tmp_path):
    """`GET /api/onboarding` answers 204 once the startup gate passes, so the
    stored credential reachable through its wizard body is one that does not
    satisfy that gate — an OpenAI-compatible KEY with no base URL. Same class,
    second route."""
    from ouroboros.gateway import onboarding_host

    stored = {"OPENAI_COMPATIBLE_API_KEY": _SECRET_CANARIES["OPENAI_COMPATIBLE_API_KEY"]}
    monkeypatch.setattr(onboarding_host, "load_settings", lambda: dict(stored))
    with _onboarding_client(tmp_path) as client:
        response = client.get("/api/onboarding")

    assert response.status_code == 200
    assert _leaked(response.text) == []
    assert "***set***" in response.text


# --------------------------------------------------------------------------
# 5. Completion seam
# --------------------------------------------------------------------------


def test_the_atomic_completion_route_is_declared_wherever_it_is_implemented(tmp_path):
    """Gateway-boundary invariant that survives the merge either way: the
    contract and the router agree about the atomic endpoint. Phase 3A hosts the
    wizard and does not implement it; the presets branch does. Both states are
    valid — a contract that disagrees with the router never is."""
    from ouroboros.gateway import router
    from ouroboros.gateway.contracts import HTTP_ENDPOINTS

    declared = "POST /api/onboarding/complete" in HTTP_ENDPOINTS
    mounted = any(
        getattr(route, "path", "") == "/api/onboarding/complete"
        for route in router.collect_routes(data_dir=tmp_path)
    )

    assert declared == mounted


# --------------------------------------------------------------------------
# 6. D-1: the startup gate is untouched
# --------------------------------------------------------------------------


def test_a_subscription_can_never_satisfy_the_startup_provider_gate():
    """D-1: `has_startup_ready_provider` stays a structural API-key/local-routing
    predicate. Agent subscriptions live in the Claudexor daemon and contribute
    nothing to it — connecting one during onboarding must not unlock startup."""
    from ouroboros.server_runtime import has_startup_ready_provider

    assert has_startup_ready_provider({}) is False
    assert has_startup_ready_provider({"OUROBOROS_SUBAGENT_HARNESS": "claude=claude-opus-5"}) is False
    assert has_startup_ready_provider({"OUROBOROS_REVIEWER_SLOTS": '{"triad": []}'}) is False
    assert has_startup_ready_provider({"LOCAL_MODEL_SOURCE": "Qwen/Qwen2.5-7B"}) is False
    assert has_startup_ready_provider({"OPENROUTER_API_KEY": "sk-or-v1-x"}) is True
    assert has_startup_ready_provider({"USE_LOCAL_MAIN": True}) is True
