"""The crash fuse after a server that served (#5185): the lifecycle's trip, the main window's page, its close.

The real ``agent_lifecycle_loop`` and ``start_agent`` run over fake children (``native_guard`` refuses any real
process effect); the window, renderer watch and indicator are stand-ins. No window, browser or server starts.
"""
from __future__ import annotations

import inspect
import io
import json
import logging
import sys
import threading
import types
from types import SimpleNamespace

import pytest

from ouroboros import launcher_background as lb
from ouroboros import launcher_startup_failure
from ouroboros.desktop_renderer import MAIN_FACE
from ouroboros.launcher_startup_failure import CrashFuse, FailurePageApi, StartupFailure
from tests._desktop_bridge import native_file_api
from tests.test_launcher_handoff_stop import native_guard as native_guard

URL = "http://127.0.0.1:8765"


def _run_lifecycle(monkeypatch, tmp_path, generations, *, headless=False, endpoint_events=None, **real):
    """``generations``: (serves, exit code, output, then) per child; ``then`` is set before its ``wait`` returns
    ("stop": the launcher's shutdown latch, "recycle": the launcher's own restart request). ``real``: what a test
    puts in place of a stand-in below."""
    import launcher

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "server.py").write_text("print('server')\n", encoding="utf-8")
    (tmp_path / "logs").mkdir()
    fuse = CrashFuse("1.2.3", tmp_path / "logs", launcher.CRASH_WINDOW_SEC)
    script, spawned = list(generations), []

    class Child:
        def __init__(self, serves, returncode, output, then):
            self.pid, self.serves, self.returncode, self.then = 4242 + len(spawned), serves, returncode, then
            self.port = 8765 + len(spawned)
            self.stdout = io.BytesIO(output)
            self.ended = False

        def poll(self):
            return self.returncode if self.ended else None

        def wait(self):
            if self.then == "stop":
                launcher._shutdown_event.set()
            elif self.then == "recycle":
                launcher._agent_restart_requested.set()
            self.ended = True
            return self.returncode

    def spawn(cmd, **kwargs):
        spawned.append(Child(*script.pop(0)))
        return spawned[-1]

    renderer = (None if endpoint_events is None else SimpleNamespace(
        endpoint_changed=lambda: endpoint_events.append(launcher._ready_setup_endpoint())))
    for name, value in {
        "IS_WINDOWS": False, "DATA_DIR": tmp_path, "REPO_DIR": repo, "EMBEDDED_PYTHON": sys.executable,
        "_shutdown_event": threading.Event(), "_agent_exit_before_ready": threading.Event(),
        "_agent_restart_requested": threading.Event(), "_agent_proc": None, "_agent_start": None,
        "_agent_stopping": None, "_background": SimpleNamespace(renderer=renderer, stopped=""),
        "_start_output": None, "_generation_at": None, "_external_host_result": {}, "_headless": headless,
        "_crash_fuse": fuse, "_pre_generation_cleanup": lambda: [], "automatic_launch_allowed": lambda *a: True,
        "_clear_port_file": lambda: True, "update_external_host": lambda *a: {},
        "_shell_facts": lambda: {"bundle_version": ""}, "_load_settings": lambda: {},
        "_apply_settings_to_env": lambda settings: None, "subprocess_new_group_kwargs": lambda *, suspended: {},
        "_hidden_popen": spawn, "_write_server_process_record": lambda *a, **kw: None,
        "_await_generation_endpoint": lambda proc, **kw: proc.port, "_update_server_process_record_port": lambda *a: None,
        "_wait_for_server": lambda port, **kw: setattr(kw["proc"], "asked_at", kw["host"]) or kw["proc"].serves, "_retire_agent": lambda *a: None,
        "sync_existing_repo_from_bundle": lambda *a: None, "_bootstrap_context": lambda: None,
        "install_deps": lambda *a: True, "launcher_sources_changed": lambda *a, **kw: False, **real,
    }.items():
        monkeypatch.setattr(launcher, name, value)
    monkeypatch.delenv("OUROBOROS_DEPLOYMENT_POLICY", raising=False)
    monkeypatch.setattr(launcher.time, "sleep", lambda *a: None)
    launcher.agent_lifecycle_loop(1)
    assert script == [], "every scripted child ran"
    return launcher, fuse, spawned


def _served_then_crash_loop(last=(False, -6, b"generation 5: Fatal Python error: Aborted\n", None)):
    return [(True, 1, b"generation 1: serving, then a crash\n", None),
            *[(False, 1, f"generation {n}: ImportError\n".encode(), None) for n in (2, 3, 4)], last]


def test_a_served_server_that_crash_loops_trips_the_fuse_with_its_last_start(native_guard, tmp_path, monkeypatch):
    launcher, fuse, spawned = _run_lifecycle(monkeypatch, tmp_path, _served_then_crash_loop())
    assert len(spawned) == 5 and fuse.failure is not None
    assert fuse.failure.crashes == 5 and fuse.failure.window_sec == launcher.CRASH_WINDOW_SEC
    assert fuse.failure.exit_code == -6 and fuse.failure.output == "generation 5: Fatal Python error: Aborted"
    assert fuse.failure.what_failed == ("Ouroboros stopped restarting the local agent server after 5 unexpected exits "
                                        "or failed starts within 120 seconds. It last ended on signal 6.")
    assert "Last output from its last start:" in fuse.failure.details and "generation 1" not in fuse.failure.details
    assert not launcher._shutdown_event.is_set(), "the fuse ends the loop as before: no quit is latched"


def test_the_lifecycle_publishes_only_proven_endpoints_and_retires_them(native_guard, tmp_path, monkeypatch):
    events = []
    _, fuse, children = _run_lifecycle(monkeypatch, tmp_path, [
        (True, 42, b"restart\n", None), (False, 1, b"failed start\n", None), (True, 0, b"quit\n", "stop"),
    ], endpoint_events=events)
    assert fuse.failure is None
    assert events == [(8765, children[0]), None, (8767, children[2]), None]


def test_a_restart_goes_on_after_the_apps_files_were_replaced(native_guard, tmp_path, monkeypatch, caplog):
    """A Linux package updated while the app is open: the seed on disk names another version than this launcher, and the
    real refresh refuses it. The checkout to start is there already, so the next server starts; the refusal used to end
    the launcher's loop and leave the window on "Reconnecting…" for good."""
    from ouroboros import launcher_bootstrap as boot

    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / boot.BUNDLE_MANIFEST_NAME).write_text(json.dumps({
        "schema_version": boot.MANIFEST_SCHEMA_VERSION, "app_version": "7.14.8", "source_sha": "a" * 40,
        "bundle_file": "repo.bundle", "bundle_sha256": "b" * 64, "managed_remote_branch": "ouroboros"}), encoding="utf-8")
    context = boot.BootstrapContext(seed, tmp_path / "repo", tmp_path, tmp_path / "settings.json", sys.executable, "7.14.7",
                                    lambda *a, **kw: pytest.fail("no Git runs"), lambda settings: None, logging.getLogger("seed"))
    _, fuse, spawned = _run_lifecycle(
        monkeypatch, tmp_path, [(True, 42, b"restart\n", None), (True, 0, b"quit\n", "stop")],
        sync_existing_repo_from_bundle=boot.sync_existing_repo_from_bundle, _bootstrap_context=lambda: context)
    assert len(spawned) == 2 and fuse.failure is None
    assert "does not match launcher app version" in caplog.text


def test_the_lifecycle_probes_and_publishes_the_address_its_binding_names(native_guard, tmp_path, monkeypatch):
    """A server on one network address (#5995): asked there, not on loopback, and offered to no loopback door."""
    import launcher

    monkeypatch.setattr(launcher, "_generation_binding", (None, {"host": "192.0.2.7", "port": 8765}))
    events = []
    _, _, children = _run_lifecycle(monkeypatch, tmp_path, [(True, 0, b"quit\n", "stop")], endpoint_events=events)
    assert children[0].asked_at == "192.0.2.7" and events == [None, None]


@pytest.mark.parametrize("case", ["never served", "headless", "restarts are not crashes"])
def test_only_a_served_desktop_servers_fifth_crash_trips_it(native_guard, tmp_path, monkeypatch, case):
    """Negative controls: a server that never served keeps main()'s Startup Failed path; a headless launcher keeps
    its exit; exit 42 and the launcher's own recycle are no crashes, so four crashes and a quit trip nothing."""
    if case == "never served":
        generations = [(False, 3, b"ModuleNotFoundError\n", None)] * 5
    elif case == "headless":
        generations = _served_then_crash_loop()
    else:
        generations = [(True, 1, b"crash 1\n", None), (False, 42, b"update\n", None), (False, 1, b"crash 2\n", None),
                       (True, 0, b"recycle\n", "recycle"), (False, 1, b"crash 3\n", None),
                       (False, 1, b"crash 4\n", None), (False, 0, b"quit\n", "stop")]
    launcher, fuse, spawned = _run_lifecycle(monkeypatch, tmp_path, generations, headless=case == "headless")
    assert fuse.failure is None and fuse.document(URL) == {"url": URL}
    assert launcher._shutdown_event.is_set() is (case == "restarts are not crashes"), "the quit, or the fuse, ended it"


class WindowEvent(threading.Event):
    def __init__(self):
        super().__init__()
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def set(self):
        for handler in self.handlers:
            handler()
        super().set()


class Window:
    def __init__(self, html=None, url=None, **kwargs):
        self.events = SimpleNamespace(before_show=WindowEvent(), shown=WindowEvent(), closed=WindowEvent(),
                                      closing=WindowEvent())
        self.html, self.real_url, self.original_url = html, url, url
        self.js_api = kwargs.get("js_api")
        self.loaded = []

    def load_html(self, page):
        self.loaded.append(page)


class Renderer:
    def __init__(self, ended=False):
        self.ended, self.watched, self.refreshed = ended, [], []

    def watch(self, window, face):
        self.watched.append(face)
        return window

    def refresh(self, window):
        self.refreshed.append(window)
        return self.ended


def _presenters():
    return [thread for thread in threading.enumerate() if thread.name == "ouroboros-crash-fuse-page"]


def _settle(window):
    window.events.before_show.set()
    window.events.shown.set()
    for thread in _presenters():
        thread.join(timeout=5)
    assert not _presenters()


def _tripped(tmp_path, served=True):
    fuse = CrashFuse("1.2.3", tmp_path, 120)
    fuse.trip(None, 5, served)
    return fuse


def test_a_main_window_created_after_the_fuse_is_created_with_its_page(tmp_path):
    fuse, renderer = _tripped(tmp_path), Renderer()
    background = SimpleNamespace(stopped="", shutdown=threading.Event())
    content = fuse.document(URL)
    assert list(content) == ["html"] and "<title>Ouroboros — Stopped</title>" in content["html"]
    assert fuse.failure.what_failed in content["html"] and 'id="panic" hidden' in content["html"]
    window = Window(**content)
    assert fuse.attach(window, background, renderer) is window
    _settle(window)
    assert window.loaded == [] and background.stopped == CrashFuse.status, "created with it: loaded once, by pywebview"
    assert renderer.watched[0]().heading == "Ouroboros stopped"


@pytest.mark.parametrize("order", ["trip after attach", "trip between document and attach"])
def test_an_existing_window_gets_the_page_once_after_it_was_shown(tmp_path, order):
    fuse, window, renderer = CrashFuse("1.2.3", tmp_path, 120), Window(), Renderer()
    background = SimpleNamespace(stopped="", shutdown=threading.Event())
    assert fuse.document(URL) == {"url": URL}
    assert renderer.watched == [] and fuse.face() is MAIN_FACE
    if order == "trip between document and attach":
        fuse.trip(None, 5, True)
        fuse.attach(window, background, renderer)
    else:
        fuse.attach(window, background, renderer)
        assert background.stopped == "" and renderer.watched[0]() is MAIN_FACE
        fuse.trip(None, 5, True)
    assert background.stopped == CrashFuse.status
    assert window.loaded == [], "a window pywebview has not shown yet is never loaded into"
    _settle(window)
    assert len(window.loaded) == 1 and "Ouroboros stopped" in window.loaded[0]
    assert renderer.refreshed == [window]


@pytest.mark.parametrize("case", ["quit or Panic", "renderer ended"])
def test_no_page_loads_over_a_quit_a_panic_or_a_dead_renderer(tmp_path, case):
    fuse, window, renderer = CrashFuse("1.2.3", tmp_path, 120), Window(), Renderer(ended=case == "renderer ended")
    background = SimpleNamespace(stopped="", shutdown=threading.Event())
    fuse.document(URL)
    fuse.attach(window, background, renderer)
    fuse.trip(None, 5, True)
    if case == "quit or Panic":
        background.shutdown.set()  # both latch the launcher's shutdown before the window was shown
    _settle(window)
    assert window.loaded == []
    assert renderer.refreshed == ([window] if case == "renderer ended" else [])
    face = fuse.face()
    assert face.path is None and face.panic and face.heading == "Ouroboros stopped", "no dead address natively"


@pytest.mark.parametrize("trip_at", ["before show", "before init", "after init"])
def test_winforms_shown_does_not_allow_late_webview2_init_to_restore_the_url(tmp_path, monkeypatch, trip_at):
    monkeypatch.setitem(sys.modules, "System", SimpleNamespace(Action=lambda callback: callback))
    fuse = CrashFuse("1.2.3", tmp_path, 120)
    window, sta = Window(**fuse.document(URL)), []
    window.gui = SimpleNamespace(renderer="edgechromium")
    window.native = SimpleNamespace(BeginInvoke=sta.append,
                                    webview=SimpleNamespace(CoreWebView2=object() if trip_at == "after init" else None))
    fuse.attach(window, SimpleNamespace(stopped="", shutdown=threading.Event()))
    if trip_at != "before show":
        _settle(window)
    fuse.trip(None, 5, True)
    if trip_at == "before show":
        _settle(window)
        assert not sta, "the pending initial document already carries the failure"
    else:
        for thread in _presenters():
            thread.join(timeout=5)
        assert len(sta) == 1 and window.real_url == URL
        sta[0]()
    assert window.real_url is window.original_url is None
    assert "Ouroboros stopped" in window.html
    assert window.loaded == ([window.html] if trip_at == "after init" else [])


@pytest.mark.parametrize("page", ["wizard", "two 404s"])
@pytest.mark.parametrize(("backend", "event"), [
    ("gtk", "normal close"), ("gtk", "fuse before shown"), ("gtk", "owner closed first"),
    ("winforms", "fuse before webview init"), ("winforms", "quit while queued"),
])
def test_onboarding_fuse_only_replaces_the_setup_window_it_actually_closed(tmp_path, monkeypatch, page, backend, event):
    from ouroboros import launcher_onboarding as host

    fuse = CrashFuse("1.2.3", tmp_path, 120)
    monkeypatch.setattr(lb, "indicator_class", lambda: None)
    monkeypatch.setattr(lb, "native_notifier", lambda *a: None)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    background = lb.Background(lambda: None, lambda: 0, threading.Event())
    windows, made, native_queue, native_closes = [], [], [], []
    webview = types.ModuleType("webview")
    webview.windows = windows
    monkeypatch.setitem(sys.modules, "System", SimpleNamespace(Action=lambda callback: callback))

    def create(title, **kwargs):
        window = Window(**kwargs)
        windows.append(window)
        made.append(window)
        window.uid = "master"
        window.gui = SimpleNamespace(__name__=f"webview.platforms.{backend}",
                                     glib=SimpleNamespace(idle_add=native_queue.append))

        def close():
            window.events.closing.set()
            windows.remove(window)
            window.events.closed.set()

        def native_close():
            native_closes.append(window)
            close()

        window.dismiss = close
        window.destroy = lambda: pytest.fail("Window.destroy waits for shown and looks up the reusable uid")
        if backend == "gtk":
            window.native = object()
            window.gui.BrowserView = SimpleNamespace(instances={window.uid: SimpleNamespace(
                pywebview_window=window, close_window=native_close)})
        else:
            window.gui.renderer = "edgechromium"
            window.native = SimpleNamespace(BeginInvoke=native_queue.append, Close=native_close,
                                            webview=SimpleNamespace(CoreWebView2=None))
        return window

    def start(**kwargs):
        [window] = windows
        if page == "wizard":
            assert not hasattr(window.js_api, "panic_stop") and not hasattr(window.js_api, "open_logs_folder")
            assert window.js_api.onboarding_finished({"restart_required": True}) == "ignored"
        else:
            assert window.js_api is None and "Setup cannot open" in window.html
        if event != "normal close":
            fuse.trip(None, 5, True)
        if event == "fuse before shown":  # GTK may never report the failed view's show
            window.events.before_show.set()
            for thread in _presenters():
                thread.join(timeout=5)
            assert not _presenters() and not window.events.shown.is_set()
        else:
            _settle(window)
        if event == "normal close":
            assert not native_queue
            window.dismiss()
            return
        assert len(native_queue) == 1 and not native_closes and not window.loaded
        if event == "owner closed first":
            window.dismiss()
            next_window = Window(url=URL)
            next_window.uid = window.uid
            windows.append(next_window)
            window.gui.BrowserView.instances[window.uid] = SimpleNamespace(
                pywebview_window=next_window, close_window=lambda: pytest.fail("stale close touched the successor"))
            native_queue.pop()()
            assert windows.pop() is next_window
            return
        if event == "quit while queued":
            background.shutdown.set()
            native_queue.pop()()
            assert windows == [window], "the Quit body, not the fuse, owns this window now"
            window.dismiss()  # stand-in for the Quit body closing this window
            return
        native_queue.pop()()

    webview.create_window, webview.start = create, start
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(host, "_setup_page_status", lambda port: 405 if page == "wizard" else 404)
    monkeypatch.setattr(host, "_main_page_status", lambda port: 404)
    monkeypatch.setattr(host, "fit_to_work_area", lambda window: None)
    monkeypatch.setattr(host, "paint_room", lambda window: None)
    monkeypatch.setattr(host, "NativeAppearance", lambda: SimpleNamespace(attach=lambda window: None))
    result = host.present_first_run_onboarding({}, 8765, open_external_url=lambda url: {},
                                              crash_fuse=fuse, background=background)
    assert not windows and len(made) == 1
    assert background._setup_notice is None
    window = made[0]
    handed_off = event in {"fuse before shown", "fuse before webview init"}
    assert native_closes == ([window] if handed_off else [])
    assert window.loaded == []  # neither Setup document is rewritten with a different bridge
    if page == "wizard":
        assert window.js_api.onboarding_finished({"ok": True, "restart_required": True}) == "ignored"
    if page == "wizard" or handed_off:
        assert result == {"saved": False, "restart_required": False}
    else:
        assert result is None  # ordinary dismissal still has no successor, even with a published fuse result
    if handed_off:
        document = fuse.document(URL)
        assert "url" not in document and "Ouroboros stopped" in document["html"] and 'id="panic"' in document["html"]


def test_setup_fuse_requires_a_native_close_owner_before_probing(tmp_path, monkeypatch):
    from ouroboros import launcher_onboarding as host

    monkeypatch.setattr(host, "_setup_page_status", lambda port: pytest.fail("must fail before opening Setup"))
    with pytest.raises(ValueError, match="desktop background owner"):
        host.present_first_run_onboarding({}, 8765, open_external_url=lambda url: {},
                                          crash_fuse=CrashFuse("1.2.3", tmp_path, 120))


def test_a_server_that_never_served_trips_nothing(tmp_path):
    fuse, window = _tripped(tmp_path, served=False), Window()
    background = SimpleNamespace(stopped="", shutdown=threading.Event())
    assert fuse.failure is None and fuse.document(URL) == {"url": URL}
    fuse.attach(window, background, Renderer())
    _settle(window)
    assert window.loaded == [] and background.stopped == ""


@pytest.mark.parametrize(("platform", "door"), [("linux", None), ("win32", "tray"), ("darwin", "menu bar")])
def test_the_crash_page_offers_panic_only_over_the_main_windows_bridge(tmp_path, monkeypatch, platform, door):
    monkeypatch.setattr(launcher_startup_failure, "sys", SimpleNamespace(platform=platform))
    crash = StartupFailure(1, "1.2.3", tmp_path, crashes=5, window_sec=120)
    start = StartupFailure(1, "1.2.3", tmp_path)
    assert crash.page.count("<button") == 3 and start.page.count("<button") == 2 and 'id="panic"' not in start.page
    assert "typeof window.pywebview.api.panic_stop === 'function'" in crash.page
    assert "Check Ouroboros on the host computer." in crash.page
    assert ("Use Panic in the " in crash.page) is (door is not None)
    if door:
        assert f"Use Panic in the {door} if its icon is visible." in crash.page
    assert crash.title == "Ouroboros — Stopped" and start.title == "Ouroboros — Startup Failed"
    assert crash.details.splitlines()[0] == "Ouroboros 1.2.3 stopped."
    # The Startup Failed window's bridge stays one method: its page offers no Panic there.
    assert [name for name in dir(FailurePageApi(tmp_path)) if not name.startswith("_")] == ["open_logs_folder"]


def test_the_last_failed_start_keeps_its_exit_even_if_no_output_copy_started(tmp_path):
    from ouroboros.launcher_startup_failure import StartOutput

    start = StartOutput(SimpleNamespace(returncode=3), None, bytearray())
    fuse = CrashFuse("1.2.3", tmp_path, 120)
    fuse.trip(start, 5, True)
    assert fuse.failure.exit_code == 3 and fuse.failure.output == ""
    assert fuse.failure.what_failed.endswith("Its last exit code was 3.")


def test_the_main_windows_bridge_opens_the_one_fixed_logs_folder(tmp_path, monkeypatch):
    """The page's Open logs folder over the main window's bridge: no argument, so no target the page chooses."""
    (api, _digest), opened = native_file_api(1, FailurePageApi=FailurePageApi, _log_dir=tmp_path), []
    assert list(inspect.signature(api.open_logs_folder).parameters) == []
    monkeypatch.setattr(launcher_startup_failure, "open_path_external", opened.append)
    assert api.open_logs_folder() == {"ok": True} and opened == [tmp_path]


@pytest.fixture
def background(monkeypatch, tmp_path):
    """A real ``Background`` with a stand-in indicator: no icon, notifier, settings or server."""
    from ouroboros import config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(lb, "native_notifier", lambda *a, **kw: None)
    made = []

    def make(indicator=None, choice=""):
        monkeypatch.setattr(lb, "indicator_class", lambda: indicator)
        monkeypatch.setattr(lb, "keep_running_choice", lambda: choice)
        made.append(lb.Background(lambda: None, lambda: 8765, threading.Event()))
        made[-1].events = []
        made[-1].exit_launcher = lambda *, owner=True: made[-1].events.append(("exit", owner)) or False
        made[-1]._ask = lambda: made[-1].events.append("ask")
        made[-1]._indicator_up = lambda: True
        return made[-1]

    yield make
    for thread in threading.enumerate():
        if thread.name == "ouroboros-background-consent":
            thread.join(timeout=5)


class Hookable:
    """A WinForms event: ``+=`` adds a handler."""

    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self


class Indicator:
    decides_natively = carries_notifications = False

    def __init__(self, background):
        self.background, self.ready = background, threading.Event()

    def hide_on_close(self, window):
        self.background.events.append("hide")
        return True

    def set_status(self, line):
        self.background.events.append(("status", line))
        self.background.shutdown.set()  # one poll


@pytest.mark.parametrize(("choice", "stopped", "outcome"), [
    ("", False, ["ask"]), ("true", False, ["hide"]), ("false", False, [("exit", True)]),
    ("", True, [("exit", True)]), ("true", True, [("exit", False)]), ("false", True, [("exit", True)])])
def test_after_the_fuse_a_close_is_a_terminal_notices_quit_unless_kept(background, choice, stopped, outcome):
    """Before the fuse a close keeps its meaning (asked once, hidden when kept); after it the window closes as a
    terminal notice: the owner's Quit, or with keep-running chosen an exit that keeps the engine (no owner Quit)."""
    made = background(Indicator, choice)
    made.window = Window()
    made.stopped = CrashFuse.status if stopped else ""
    assert made.window_closed() is False
    for thread in threading.enumerate():
        if thread.name == "ouroboros-background-consent":
            thread.join(timeout=5)
    assert made.events == outcome


@pytest.mark.parametrize(("answer", "fuse_trips", "outcome"), [
    (True, False, "hide"), (True, True, ("exit", False)), (False, True, ("exit", True)),
])
def test_the_first_close_rechecks_the_fuse_after_consent(background, monkeypatch, answer, fuse_trips, outcome):
    made = background(Indicator)
    made.window = Window()
    saved = []

    def confirm(*_):
        if fuse_trips:
            made.stopped = CrashFuse.status
        return answer

    made.indicator.confirm = confirm
    monkeypatch.setattr(lb, "set_keep_running", saved.append)
    assert made._asking.acquire(blocking=False)
    lb.Background._ask(made)
    assert saved == [answer] and made.events == [outcome] and not made._asking.locked()


@pytest.mark.parametrize("stopped", [False, True])
def test_the_windows_form_closing_reaches_the_same_decision(background, monkeypatch, stopped):
    forms = types.ModuleType("System.Windows.Forms")
    forms.CloseReason = SimpleNamespace(UserClosing="user", WindowsShutDown="shutdown")
    for name in ("System", "System.Windows"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "System.Windows.Forms", forms)
    from ouroboros import launcher_tray

    made = background(launcher_tray.WindowsTray, "true")
    made.window = Window()
    made.window.native = SimpleNamespace(FormClosing=Hookable())
    made.indicator.hide_on_close = lambda window: made.events.append("hide") or True
    made.indicator.attach_native(made.window)
    made.stopped = CrashFuse.status if stopped else ""
    user = SimpleNamespace(CloseReason="user", Cancel=False)
    made.window.native.FormClosing.handlers[-1](None, user)
    assert user.Cancel is True, "the form stays until the closer's exit, or hidden"
    assert made.events == ([("exit", False)] if stopped else ["hide"])


@pytest.mark.parametrize(("stopped", "window", "line"), [
    ("", None, "Ouroboros: starting"), ("", Window(), "Ouroboros: waiting"),
    (CrashFuse.status, Window(), CrashFuse.status), (CrashFuse.status, None, CrashFuse.status)])
def test_the_indicator_says_the_server_stopped_instead_of_polling_a_dead_one(background, monkeypatch, stopped,
                                                                            window, line):
    monkeypatch.setattr(lb, "status_line", lambda port: "Ouroboros: waiting")
    made = background()
    made.indicator = Indicator(made)
    made.indicator.carries_notifications = True
    made.indicator.ready.set()
    made.window, made.stopped = window, stopped
    made._poll()
    assert made.events == [("status", line)]


def test_the_fuse_wins_over_an_in_flight_indicator_status_read(background, monkeypatch):
    made = background(Indicator)
    made.window = Window()
    made.indicator.carries_notifications = True
    made.indicator.ready.set()

    def status(_port):
        made.stopped = CrashFuse.status
        return "Ouroboros: not responding"

    monkeypatch.setattr(lb, "status_line", status)
    made._poll()
    assert made.events == [("status", CrashFuse.status)]
