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
* setup has no window of its own: the main window opens where it stands;
* both setup entries follow the core they reach: an older core keeps setup in
  its main page, Help reloads only with consent, and two missing pages give a
  terminal notice, never a 404 or a main window without its bridge.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import pathlib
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

from tests.test_onboarding_complete_endpoint import _stub_setup_read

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
        "_first_run_page(",
    ]
    positions = [src.index(marker) for marker in order]
    assert positions == sorted(positions), f"startup order drifted: {order}"

    # Presented against the AUTHORITATIVE bound port, and only once healthy.
    call_at = src.index("_first_run_page(")
    call = src[call_at:call_at + 160]
    assert "onboarding_settings, at[1]" in call
    assert "headless=_headless" in call
    assert "if server_ready and onboarding_required" in src
    # The pre-server wizard window is gone for good.
    assert "_run_first_run_wizard" not in src


# --------------------------------------------------------------------------
# 2. Setup stands in the main window
# --------------------------------------------------------------------------


@pytest.mark.parametrize("status", [405, None, 401, 303, 500])
@pytest.mark.parametrize("interface", ["", "none", "/srv/my-interface"])
def test_a_core_that_serves_setup_gets_no_window_of_its_own(monkeypatch, interface, status):
    """The answer always names a page: ``None`` ends startup, and only the dismissed two-404 notice may say it. An
    interface of the owner's own replaces ``/``, so there the window opens the setup page itself."""
    from ouroboros import launcher_onboarding as host

    created, webview = _install_fake_webview(monkeypatch, real_probe=True)
    monkeypatch.setattr(host, "_answer", lambda *_: status)
    face = host.first_run_page({"OUROBOROS_UI_DIR": interface}, 8899)
    assert face is (host.SETUP_FACE if interface else host.MAIN_FACE)
    assert face.path == ("/onboarding" if interface else "/") and not created and not webview.windows


@pytest.mark.parametrize("interface", ["none", "directory"])
def test_an_interface_of_ones_own_is_seen_where_the_core_selects_it(monkeypatch, tmp_path, interface):
    """Chosen by the environment alone, before any settings document exists: the launcher reads the choice the
    server applies. Its ``/`` shows no setup, and ``/onboarding`` still does."""
    from ouroboros import config as cfg
    from ouroboros import launcher_onboarding as host
    from ouroboros.gateway.router import collect_routes
    from ouroboros.server_auth import NetworkAuthGate
    from ouroboros.server_web import UI_OWNER_MARKER, ServedUI

    if interface == "directory":
        interface = str(tmp_path / "mine")
        (tmp_path / "mine").mkdir()
        (tmp_path / "mine/index.html").write_text("<h1>My interface</h1>", encoding="utf-8")
    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "data/settings.json")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(host, "_apply_settings_to_env", lambda settings: None)
    monkeypatch.setenv("OUROBOROS_UI_DIR", interface)
    settings, due = host.prepare_first_run_settings()
    assert due is True

    served = ServedUI(pathlib.Path(__file__).resolve().parents[1])
    app = Starlette(routes=[Route("/", endpoint=served.index_page), *collect_routes(data_dir=tmp_path / "data"),
                            *served.mounts()])
    served.apply(app, settings, environ={})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with _served(NetworkAuthGate(app, served_ui=served)) as port:
        assert host.first_run_page(settings, port) is host.SETUP_FACE
        try:
            with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as response:
                main = response.read().decode()
        except urllib.error.HTTPError as exc:
            main = exc.read().decode()
            exc.close()
        assert UI_OWNER_MARKER not in main
        with opener.open(f"http://127.0.0.1:{port}/onboarding", timeout=5) as response:
            assert "onboarding" in response.read().decode()
    assert not cfg.SETTINGS_PATH.exists()


def test_macos_recovery_uses_the_live_window_and_current_gateway(monkeypatch):
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(sys, "platform", "darwin")
    _created, webview = _install_fake_webview(monkeypatch)
    gateway, process = {"port": 8899}, object()
    read_endpoint = lambda: (gateway["port"], process) if gateway["port"] is not None else None
    main = webview.create_window("Ouroboros", url="http://127.0.0.1:8899")
    webview.start(menu=host.setup_recovery_menu(main, read_endpoint))
    assert webview.app_menu[0].title == "Help"
    assert [item.title for item in webview.app_menu[0].items] == ["Open built-in setup"], (
        "a hung web view commits no load, so the menu offers no reload that pretends to rescue one")
    (action,) = webview.app_menu[0].items
    action.function()  # no page JavaScript or bridge receiver participates
    assert main.loaded_urls == ["http://127.0.0.1:8899/onboarding?builtin=1"]

    gateway["port"] = 8900
    action.function()
    assert main.loaded_urls[-1] == "http://127.0.0.1:8900/onboarding?builtin=1"
    gateway["port"] = None
    action.function()
    assert len(main.loaded_urls) == 2, "an unavailable generation has no recovery endpoint"

    main.destroy()
    webview.windows.remove(main)
    gateway["port"] = 8901
    action.function()  # the retained native menu while no window exists
    failed = webview.create_window("Ouroboros — Startup Failed", html="server unavailable")
    webview.start(private_mode=False)  # retained menu, exactly like the failure path
    assert webview.app_menu[0].items[0] is action
    action.function()
    assert not failed.loaded_urls and len(main.loaded_urls) == 2, "a retired window is no longer a navigation target"


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_recovery_adds_no_menu_chrome_on_other_platforms(monkeypatch, platform):
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "webview", None)
    assert host.setup_recovery_menu(object(), lambda: pytest.fail("must not read a port")) == []


def test_launcher_binds_the_recovery_menu_to_its_generation_endpoint():
    import launcher

    source = inspect.getsource(launcher.main)
    assert "menu=setup_recovery_menu(window, _ready_setup_endpoint)" in source


def test_a_ready_setup_endpoint_keeps_the_process_identity_and_excludes_stop(monkeypatch):
    import launcher

    process = types.SimpleNamespace(poll=lambda: None)
    shutdown = threading.Event()
    monkeypatch.setattr(launcher, "_agent_proc", process)
    monkeypatch.setattr(launcher, "_generation_at", ("127.0.0.1", 8765))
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
def test_both_setup_entries_follow_the_core_they_reach(monkeypatch, tmp_path, core):
    """#4411: a launcher can start a preserved checkout's older core, which has no /onboarding. First run then
    opens that core's own main page, which offers its setup, and Help over that main page, where
    entries may be typed but not saved, only reloads after consent. A core with neither page gets a terminal
    notice with no Help binding. A real main window's Help can still explain two 404s without navigating. A
    current core frames setup over its main page. Neither probe runs the older core's setup read."""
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
    with _served(app) as port:
        created, webview = _install_fake_webview(monkeypatch, real_probe=True)
        process = object()
        read_endpoint = lambda: (port, process)
        outcome = host.first_run_page({}, port, attach=attached.append)
        first_run = dict(created)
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

    assert outcome is (None if core == "older-without-main-page" else host.MAIN_FACE)
    assert setup_reads == []
    if core == "current":
        assert first_run == {} and attached == []
        assert main.loaded_urls == [f"http://127.0.0.1:{port}/onboarding?builtin=1"] and main.dialogs == []
        return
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
        main = webview.create_window("Ouroboros", url=origin)
        page = []
        navigate = main.load_url
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def load(url):
            navigate(url)
            assert url == origin + "/"
            try:
                with opener.open(origin + "/api/onboarding", timeout=2) as response:
                    page.append(response.read())
            except urllib.error.HTTPError as exc:
                page.append(exc.code)
                exc.close()

        main.load_url = load
        load(origin + "/")  # starts the page; its first and only overlay read fails
        (help_action,) = host.setup_recovery_menu(main, lambda: (port, process))[0].items
        help_action.function()
        assert page == [500] and setup_reads == ["GET"]
        main.answer_sheet(True)
        assert main.loaded_urls == [origin + "/", origin + "/"]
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
            requests.append((method, scope["path"]))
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
        assert main.loaded_urls == [origin]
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
    assert host.first_run_page({}, 8765, stopping=stop.is_set, background=background) is host.MAIN_FACE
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
        assert host.first_run_page({}, 8765, stopping=stop.is_set, background=background) is None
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
        assert main.loaded_urls == ["http://127.0.0.1:8899/"]


# --------------------------------------------------------------------------
# 3. Fresh-install proofs
# --------------------------------------------------------------------------


def test_an_ordinary_save_cannot_lower_safety_on_any_install(monkeypatch, tmp_path):
    """D-8 closed: the desktop host has NO save path of its own, so nothing here is exempt.

    A fresh install reads `light` without any writer,
    and the write that creates the file saves it (see
    `test_a_desktop_shaped_completion_still_authors_light_on_a_fresh_install`
    in tests/test_onboarding_complete_endpoint.py), and
    the lowering ratchet is the ONLY rule an ordinary save sees: below `light`
    before a settings file exists, below `full` once a file omits the level."""
    from ouroboros import config as cfg

    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SAFETY_MODE", raising=False)

    # Generic (non-owner) save of a lowering: refused on a fresh install.
    with pytest.raises(PermissionError, match="OUROBOROS_SAFETY_MODE lowering refused"):
        cfg.save_settings({"OUROBOROS_SAFETY_MODE": "off", "TOTAL_BUDGET": 10})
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
    true HERE is stronger and simpler: neither choosing the page that shows
    setup nor asking whether the first setup is still due writes anything."""
    from ouroboros import config as cfg
    from ouroboros import launcher_onboarding

    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)

    created, _webview = _install_fake_webview(monkeypatch)
    assert launcher_onboarding.first_run_page({}, 8765) is launcher_onboarding.MAIN_FACE and not created
    assert launcher_onboarding.first_setup_due() is True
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
    monkeypatch.setattr(server.server_boot, "prepare_process_scope", lambda *_: None)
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
    # A fresh server inherits the operator's choice. No launcher default stands in for an absent input.
    assert spawned == [(source if has_source else None, "True" if operator else None)]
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
    settings_path = tmp_path / "settings.json"
    _stub_setup_read(monkeypatch, {})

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
    _stub_setup_read(monkeypatch, {})
    with TestClient(_routes_app(tmp_path)) as client:
        unconfigured = client.get("/api/onboarding")
    assert unconfigured.status_code == 200

    _stub_setup_read(monkeypatch, {"OPENROUTER_API_KEY": "sk-or-v1-configured"})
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
    from ouroboros.gateway import settings as gw_settings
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

    _stub_setup_read(monkeypatch, fresh_local_first)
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
    _stub_setup_read(monkeypatch, _SECRET_CANARIES)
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
    stored = {"OPENAI_COMPATIBLE_API_KEY": _SECRET_CANARIES["OPENAI_COMPATIBLE_API_KEY"]}
    _stub_setup_read(monkeypatch, stored)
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
