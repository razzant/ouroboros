"""A healthy server the desktop window cannot open (#5995): it listens on one network address of this computer.

``launcher.main`` runs up to pywebview's start around stand-ins for the boot, the lifecycle, the window and the
indicator; no window, server or socket opens (``launcher_network_guard``).
"""
from __future__ import annotations

import functools
import html
import json
import sys
import threading
from types import SimpleNamespace

import pytest

from ouroboros import launcher_background as lb
from ouroboros import launcher_readiness as readiness
from ouroboros import launcher_onboarding, launcher_startup_failure
from ouroboros.launcher_startup_failure import CrashFuse, ElsewhereApi

LAN = "192.0.2.7"  # a documentation address: no computer has it


@pytest.mark.parametrize("told,host", [
    (None, "127.0.0.1"), ("", "127.0.0.1"), ("0.0.0.0", "127.0.0.1"), ("localhost", "127.0.0.1"),
    ("127.0.0.1", "127.0.0.1"), (LAN, LAN), ("lan-name.invalid", "lan-name.invalid")])
def test_a_server_is_reached_on_loopback_unless_it_was_told_another_address(monkeypatch, told, host):
    def resolve(name):
        if name.endswith(".invalid"):
            raise OSError("no such name")
        return "127.0.0.1" if name == "localhost" else name

    monkeypatch.setattr(readiness.socket, "gethostbyname", resolve)
    assert readiness.client_host(told) == host


class Bindings:
    """The server's own record, as the launcher finds it: absent, unreadable, unverifiable, late or exact."""

    def __init__(self, monkeypatch, row=None, *, live=True, error=None):
        from ouroboros import server_process

        self.row, self.live, self.error = row, live, error
        monkeypatch.setattr(server_process, "read_service_bindings", self.read)
        monkeypatch.setattr(server_process, "service_binding_is_live", lambda _row: self.live)

    def read(self, _root):
        if self.error:
            raise self.error
        return {"main": self.row} if self.row else {}


def _prove(monkeypatch, told_host, answers, child, abort=None):
    """The lifecycle's proof with its real probe over ``answers(host) -> bool``; returns (its answer and address,
    hosts asked)."""
    asked = []

    def read_health(port, host):
        asked.append((host, port))
        return b"{}" if answers(host) else None

    monkeypatch.setattr(readiness, "read_health", read_health)
    monkeypatch.setattr(readiness.time, "sleep", lambda _sec: len(asked) < 20 or pytest.fail("the wait has no end"))
    find = lambda: readiness.wait_for_generation_endpoint("root", child, lambda: 8765, None, sleep=pytest.fail)
    return readiness.prove_generation(
        "root", child, find, lambda *_a: None, readiness.wait_for_server, told_host, abort)[:2], asked


@pytest.mark.parametrize("gap", ["not written", "unreadable", "birth not measurable", "another process"])
def test_a_server_without_a_verified_binding_is_asked_where_it_was_told_to_listen(monkeypatch, gap):
    """The binding is written best effort and its birth may be unmeasurable: the wait must still end (#5995)."""
    exact = {"pid": 42, "host": LAN, "port": 8765}
    Bindings(monkeypatch, *{"not written": (None,), "another process": ({**exact, "pid": 41},)}.get(gap, (exact,)),
             live=gap != "birth not measurable", error=OSError("locked") if gap == "unreadable" else None)
    outcome, asked = _prove(monkeypatch, LAN, lambda host: host == LAN, SimpleNamespace(pid=42, poll=lambda: None))
    assert outcome == (True, (LAN, 8765)) and asked == [(LAN, 8765)], "loopback, where a stranger may answer, is not asked"


def test_a_binding_that_verifies_during_the_wait_names_the_address(monkeypatch):
    """The first read lost a race; the server took an address the launcher does not know."""
    bindings = Bindings(monkeypatch)

    def answers(host):
        bindings.row = {"pid": 42, "host": LAN, "port": 8765}
        return host == LAN

    outcome, asked = _prove(monkeypatch, "", answers, SimpleNamespace(pid=42, poll=lambda: None))
    assert outcome == (True, (LAN, 8765)) and asked == [("127.0.0.1", 8765), (LAN, 8765)]


def test_an_answer_given_before_the_binding_verified_is_asked_again_where_it_names(monkeypatch):
    bindings = Bindings(monkeypatch)

    def answers(_host):  # something answers on loopback; the server's own word then names another address
        bindings.row = {"pid": 42, "host": LAN, "port": 8765}
        return True

    outcome, asked = _prove(monkeypatch, "127.0.0.1", answers, SimpleNamespace(pid=42, poll=lambda: None))
    assert outcome == (True, (LAN, 8765)) and asked[-1] == (LAN, 8765)


@pytest.mark.parametrize("answering", [False, True])
def test_one_good_read_between_failed_ones_is_enough(monkeypatch, answering):
    """The binding verifies once, and every read before and after it fails: the wait keeps what that read proved."""
    from ouroboros import server_process

    exact, reads = {"pid": 42, "host": LAN, "port": 8801}, []

    def read(_root):
        reads.append(1)
        if len(reads) != 3:  # the endpoint's read and the first look during the wait fail, and so does every later one
            raise OSError("locked")
        return {"main": exact}

    Bindings(monkeypatch)
    monkeypatch.setattr(server_process, "read_service_bindings", read)
    child = SimpleNamespace(pid=42, poll=lambda: None)
    recorded, asked = [], []
    monkeypatch.setattr(readiness, "read_health", lambda port, host: asked.append((host, port)) or (
        b"{}" if (host, port) == (LAN, 8801) and (answering or len(asked) > 5) else None))
    monkeypatch.setattr(readiness.time, "sleep", lambda _sec: len(asked) < 20 or pytest.fail("the wait has no end"))
    find = lambda: readiness.wait_for_generation_endpoint("root", child, lambda: 8765, None, sleep=pytest.fail)
    outcome = readiness.prove_generation(
        "root", child, find, lambda *at: recorded.append(at), readiness.wait_for_server, "", None)
    assert outcome == (True, (LAN, 8801), exact), "the kept binding also detects this listener's retirement later"
    assert set(asked[:2]) == {("127.0.0.1", 8765)} and set(asked[2:]) == {(LAN, 8801)}
    assert recorded == [(42, 8765), (42, 8801)] and len(reads) == 3, "nothing depends on a second good read"


@pytest.mark.parametrize("end", ["exited", "shutdown before the port", "shutdown after it"])
def test_no_name_is_looked_up_for_a_child_that_is_gone_or_a_shutdown(monkeypatch, end):
    """A name lookup has no bound of its own: it would hold back the exit code, and with it a Panic (99)."""
    monkeypatch.setattr(readiness, "client_host", lambda _host: pytest.fail("a lookup for a server nobody asks"))
    Bindings(monkeypatch)
    abort = threading.Event()
    if end == "shutdown before the port":
        abort.set()
    child = SimpleNamespace(pid=42, poll=lambda: 99 if end == "exited" else None)
    published = lambda: (abort.set() if end == "shutdown after it" else None) or 8765
    find = lambda: readiness.wait_for_generation_endpoint("root", child, published, abort, sleep=pytest.fail)
    outcome = readiness.prove_generation("root", child, find, lambda *_a: None,
                                         lambda *_a, **_kw: pytest.fail("no probe either"), "lan-name", abort)
    assert outcome[0] is False


@pytest.mark.parametrize("bound", [False, True])
def test_a_shutdown_during_the_wait_ends_it(monkeypatch, bound):
    Bindings(monkeypatch, {"pid": 42, "host": LAN, "port": 8765} if bound else None)
    abort = threading.Event()
    outcome, asked = _prove(monkeypatch, LAN, lambda _host: abort.set(), SimpleNamespace(pid=42, poll=lambda: None), abort)
    assert outcome[0] is False and asked == [(LAN, 8765)]


def test_the_wait_without_a_binding_still_ends_with_the_child(monkeypatch):
    Bindings(monkeypatch)
    exits = iter([None, None, None, 3])
    outcome, asked = _prove(monkeypatch, LAN, lambda _host: False, SimpleNamespace(pid=42, poll=lambda: next(exits, 3)))
    assert outcome == (False, (LAN, 8765)) and asked


@pytest.mark.parametrize("source,told", [("record", LAN), ("record", ""), ("none", None), ("binding", "127.0.0.1")])
def test_a_second_headless_open_finds_the_binding_or_what_that_launcher_told_its_server(monkeypatch, tmp_path, source, told):
    record, asked = tmp_path / "server_process.json", []
    if source != "none":
        record.write_text(json.dumps({"server_host": told}), encoding="utf-8")
    Bindings(monkeypatch, {"host": LAN, "port": 9001}, live=source == "binding")
    wait = lambda port, **kw: asked.append((kw["host"], port)) or True
    host, port = (LAN, 9001) if source == "binding" else (told or "127.0.0.1", 8123)
    assert readiness.running_server_url("root", lambda: 8123, wait, record) == f"http://{host}:{port}"
    assert asked == [(host, port)]


def test_second_headless_open_does_not_guess_an_unpublished_port(monkeypatch, tmp_path):
    record = tmp_path / "server_process.json"
    record.write_text(json.dumps({"server_host": LAN, "port": 8765}), encoding="utf-8")
    Bindings(monkeypatch, live=False)
    assert readiness.running_server_url("root", lambda: None, pytest.fail, record, seconds=0) is None
    assert readiness.running_server_url("root", lambda: 9001, lambda *_a, **_kw: False, record, seconds=0) is None


@pytest.mark.parametrize("in_venv", [True, False])
def test_a_windows_venv_starts_the_server_itself_and_not_its_redirector(monkeypatch, tmp_path, in_venv):
    """The redirector's PID never matches the server's own binding: the child has to be the server (#5995)."""
    import launcher
    from ouroboros import platform_layer

    base, venv = r"C:\Python310\python.exe", r"C:\venv\Scripts\python.exe"
    shell = (venv if in_venv else base, base)
    spawned = []

    class Spawned(Exception):
        pass

    def spawn(command, **kwargs):
        spawned.append((command, kwargs["env"].get("__PYVENV_LAUNCHER__")))
        raise Spawned

    for name, value in {
        "direct_python_command": functools.partial(platform_layer.direct_python_command, windows=True),
        "EMBEDDED_PYTHON": shell[0], "_venv_python": shell, "DATA_DIR": tmp_path, "REPO_DIR": tmp_path,
        "_told_host": "", "_shutdown_event": threading.Event(), "_hidden_popen": spawn, "_load_settings": lambda: {},
        "_apply_settings_to_env": lambda settings: None, "_shell_facts": lambda: {"bundle_version": ""},
    }.items():
        monkeypatch.setattr(launcher, name, value)
    monkeypatch.setenv("OUROBOROS_SERVER_HOST", LAN)
    with pytest.raises(Spawned):
        launcher.start_agent(1)
    [(command, marker)] = spawned
    assert command == [base, str(tmp_path / "server.py")] and marker == (venv if in_venv else None)
    assert launcher._told_host == LAN, "what this child was told to open"


@pytest.mark.parametrize("environment", [None, "", "  ", "192.0.2.9 "])
def test_the_launcher_and_its_server_choose_the_same_address(monkeypatch, tmp_path, environment):
    """``server.main``: the environment's address, else the saved one, each trimmed. A blank variable names none."""
    import launcher

    spawned = []

    class Spawned(Exception):
        pass

    def spawn(_command, **kwargs):
        spawned.append(kwargs["env"].get("OUROBOROS_SERVER_HOST"))
        raise Spawned

    saved = {"OUROBOROS_SERVER_HOST": LAN}
    for name, value in {
        "DATA_DIR": tmp_path, "REPO_DIR": tmp_path, "_told_host": "", "_shutdown_event": threading.Event(),
        "_hidden_popen": spawn, "_load_settings": lambda: dict(saved), "_apply_settings_to_env": lambda settings: None,
        "_shell_facts": lambda: {"bundle_version": ""},
    }.items():
        monkeypatch.setattr(launcher, name, value)
    monkeypatch.delenv("OUROBOROS_SERVER_HOST", raising=False)
    if environment is not None:
        monkeypatch.setenv("OUROBOROS_SERVER_HOST", environment)
    with pytest.raises(Spawned):
        launcher.start_agent(1)
    servers = str(spawned[0] or "").strip() or saved["OUROBOROS_SERVER_HOST"]
    assert launcher._told_host == servers == ("192.0.2.9" if environment == "192.0.2.9 " else LAN)


def test_setup_recovery_loses_an_endpoint_elsewhere(monkeypatch):
    """Help and the native browser door open nothing on loopback for a server that listens elsewhere."""
    import launcher

    process = SimpleNamespace(poll=lambda: None)
    for name, value in {"_agent_proc": process, "_generation_at": (LAN, 8765), "_agent_start": None,
                        "_generation_binding": None, "_agent_stopping": None, "_shutdown_event": threading.Event()}.items():
        monkeypatch.setattr(launcher, name, value)
    assert launcher._ready_setup_endpoint() is None
    monkeypatch.setattr(launcher, "_generation_at", (readiness.DESKTOP_HOST, 8765))
    assert launcher._ready_setup_endpoint() == (8765, process)


@pytest.mark.parametrize("answer,line", [(b"{}", "Ouroboros: open it in your browser"), (None, "Ouroboros: not responding")])
def test_the_indicator_reads_public_health_where_the_server_listens(monkeypatch, answer, line):
    asked, said = [], []
    monkeypatch.setattr(lb, "native_notifier", lambda *a, **kw: None)
    monkeypatch.setattr(lb, "indicator_class", lambda: None)
    monkeypatch.setattr(lb, "status_line", lambda port: pytest.fail("the window's own address answers for no one here"))
    monkeypatch.setattr(lb, "read_health", lambda port, host: asked.append((host, port)) or answer)
    background = lb.Background(lambda: None, lambda: pytest.fail("one pair, no second source"), threading.Event(), endpoint=lambda: (LAN, 8765))
    background.window = object()
    ready = threading.Event()
    ready.set()
    background.indicator = SimpleNamespace(
        ready=ready, carries_notifications=True, set_status=lambda text: (said.append(text), background.shutdown.set()))
    background._poll()
    assert said == [line] and asked == [(LAN, 8765)] and len(line) <= lb.TRAY_LINE_MAX


def test_the_notice_offers_its_address_the_logs_and_panic_and_nothing_else(tmp_path, monkeypatch):
    panics, url = [], f"http://{LAN}:8765"
    monkeypatch.setattr("ouroboros.server_control.panic_input_written", lambda *a: True)
    api = ElsewhereApi(tmp_path, SimpleNamespace(request_panic=panics.append))
    assert [name for name in dir(api) if not name.startswith("_")] == ["open_logs_folder", "panic_stop"]
    assert api.panic_stop() == {"status": "stopping", "persisted": True} and panics == ["desktop_bridge"]
    fuse = CrashFuse("1.2.3", tmp_path, 120)
    assert fuse.place((LAN, 8765)) is True
    page = fuse.document("")["html"]
    assert f'aria-label="Address">{html.escape(url)}</textarea>' in page and "href=" not in page
    assert page.count("<button") == 3 and "Copy address" in page and 'id="panic" hidden' in page
    face = fuse.face()
    assert face.path is None and face.details == url and face.panic, "the native face offers no browser door either"
    fuse.trip(None, 5, served=True)
    assert "Ouroboros stopped" in fuse.document("")["html"], "once stopped, no address of a dead server"
    assert fuse.place((LAN, 8766)) is False and fuse.face().heading == "Ouroboros stopped"


class Event(threading.Event):
    def __iadd__(self, _handler):
        return self


@pytest.fixture
def main_window(tmp_path):
    """A shown Main created at ``at``; ``move`` proves the next generation and returns the pages loaded so far."""

    def create(at):
        fuse, loaded, faces = CrashFuse("1.2.3", tmp_path, 120), [], []
        fuse.serving(at)
        content = fuse.document("" if fuse.place(at) else readiness.server_url(*at))
        window = SimpleNamespace(html=content.get("html"), load_html=loaded.append, events=SimpleNamespace(
            closed=Event(), before_show=Event(), shown=Event()))
        window.events.before_show.set(), window.events.shown.set()
        renderer = SimpleNamespace(watch=lambda _window, face: faces.append(face), refresh=lambda _window: False)
        background = SimpleNamespace(stopped="", shutdown=threading.Event())
        fuse.attach(window, background, renderer)

        def move(to):
            fuse.serving(to) if to else fuse.trip(None, 5, True)
            for thread in [t for t in threading.enumerate() if t.name == "ouroboros-crash-fuse-page"]:
                thread.join(5)
            return loaded, faces[0]()

        return content, move

    return create


def test_a_restart_on_another_port_refreshes_the_notices_address(main_window):
    content, move = main_window((LAN, 8765))
    assert f"http://{LAN}:8765" in content["html"]
    assert move((LAN, 8765))[0] == [], "the same address repaints nothing"
    loaded, face = move((LAN, 8801))
    assert len(loaded) == 1 and f"http://{LAN}:8801" in loaded[0] and "8765" not in loaded[0]
    assert face.details == f"http://{LAN}:8801", "the native face says the same address"
    loaded, face = move(None)
    assert len(loaded) == 2 and "Ouroboros stopped" in loaded[1] and face.heading == "Ouroboros stopped"


def test_a_server_that_moves_away_replaces_mains_page_and_coming_back_asks_to_reopen(main_window):
    """The window never navigates to another origin: only the launcher's own page appears in it."""
    content, move = main_window((readiness.DESKTOP_HOST, 8765))
    assert content == {"url": "http://127.0.0.1:8765"}
    assert move((readiness.DESKTOP_HOST, 8765)) == ([], launcher_startup_failure.MAIN_FACE)
    loaded, face = move((LAN, 8765))
    assert len(loaded) == 1 and f"http://{LAN}:8765" in loaded[0] and face.path is None
    loaded, face = move((readiness.DESKTOP_HOST, 8766))
    assert len(loaded) == 2 and "Open Ouroboros again" in loaded[1] and "http://127.0.0.1:8766" in loaded[1]
    assert face is launcher_startup_failure.MAIN_FACE, "native widgets follow the desktop's address by themselves"


def test_main_never_stays_on_the_address_a_restart_left(main_window):
    """Same host, another port: the old page's reconnect only ever asks its own dead origin (#5995)."""
    content, move = main_window((readiness.DESKTOP_HOST, 8765))
    assert content == {"url": "http://127.0.0.1:8765"}
    loaded, face = move((readiness.DESKTOP_HOST, 8766))
    assert len(loaded) == 1 and "Open Ouroboros again" in loaded[0] and "http://127.0.0.1:8766" in loaded[0]
    assert "8765" not in loaded[0] and "href=" not in loaded[0], "nothing navigates the bridge's window"
    assert face is launcher_startup_failure.MAIN_FACE
    assert len(move((readiness.DESKTOP_HOST, 8766))[0]) == 1, "the same address repaints nothing"
    loaded, _face = move((readiness.DESKTOP_HOST, 8765))
    assert len(loaded) == 2 and "http://127.0.0.1:8765" in loaded[1], "back on the first port the notice stays true"
    loaded, face = move(None)
    assert len(loaded) == 3 and "Ouroboros stopped" in loaded[2] and face.heading == "Ouroboros stopped"


class Continued(Exception):
    """``launcher.main`` reached pywebview's start or the headless loop."""


@pytest.fixture
def boot(monkeypatch, tmp_path):
    """``launcher.main`` from a served generation at ``host`` to its presentation; returns what it presented."""
    import atexit
    import launcher

    monkeypatch.setattr(atexit, "register", lambda *a, **kw: None)
    monkeypatch.setattr(atexit, "unregister", lambda *a: None)
    for name in ("_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv", "_launch_intent",
                 "_runtime_venv", "EMBEDDED_PYTHON", "_background", "_webview_window"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))  # main() sets them; restored afterwards

    def run(host, *, port=8765, headless=False, onboarding=False, core=None, settings=None):
        """``core``: the status each probe of the real ``first_run_page`` reads; None: that page choice is not asked."""
        seen = SimpleNamespace(windows=[], setup=0, stops=[], faces=[], menus=[], hidden_asked=0)

        class Background:
            panic, stopped, shutdown, _open_pending = threading.Event(), "", launcher._shutdown_event, False

            def __init__(self, *_args, **kwargs):
                seen.endpoint, seen.first_setup = kwargs["endpoint"], kwargs["first_setup"]

            def listen(self, _lock):
                return self

            def start_hidden(self, _intent):
                seen.hidden_asked += 1
                return True

            def create_main_window(self, publish):
                return publish()

            def attach_setup(self, window):
                return window

            attach = attach_setup

            def run(self):
                pass

        def lifecycle(*_args):
            launcher._generation_at = (host, port)
            seen.served.wait(5)

        def create_window(_title, **kwargs):
            seen.window = kwargs
            seen.windows.append(_title)
            return SimpleNamespace(events=SimpleNamespace(closed=Hook(), before_show=Hook()))

        def start(**kwargs):
            seen.menus.append(kwargs["menu"])
            raise Continued()

        def headless_main(url, *_args):
            seen.url = url
            raise Continued()

        def setup(*_args, **_kwargs):
            seen.setup += 1
            return launcher_startup_failure.MAIN_FACE

        if core is not None:
            setup = launcher_onboarding.first_run_page
            monkeypatch.setattr(launcher_onboarding, "_answer", core)

        seen.served = threading.Event()
        monkeypatch.setitem(sys.modules, "webview", SimpleNamespace(create_window=create_window, start=start, windows=[]))
        for name, value in {
            "IS_WINDOWS": False, "_detect_headless": lambda: None, "_headless": headless, "Background": Background,
            "attach_every_window": lambda *a, **kw: None, "acquire_pid_lock": lambda: True, "DATA_DIR": tmp_path,
            "automatic_launch_allowed": lambda *a: True, "check_git": lambda: True, "bootstrap_repo": lambda: True,
            "remember_loaded_checkout": lambda *a, **kw: None, "launcher_sources_changed": lambda *a, **kw: False,
            "_prepare_first_run_settings": lambda: (settings or {}, onboarding), "_first_run_page": setup,
            "agent_lifecycle_loop": lifecycle, "_run_headless_main": headless_main, "_generation_at": None,
            "_shutdown_event": Background.shutdown, "_log_dir": tmp_path,
            "_crash_fuse": CrashFuse("1.2.3", tmp_path, 120), "install_shutdown_signal_handlers": lambda *a: None,
            "_await_server_ready": lambda port, stop, thread:
                readiness.wait_for_ready_endpoint(lambda: launcher._generation_at, threading.Event(), stop, thread, sleep=stop.wait),
            "RendererWatch": lambda *a, **kw: SimpleNamespace(watch=lambda window, face: seen.faces.append(face())),
            "stop_agent": lambda: seen.stops.append("server"), "_startup_teardown": lambda *a: seen.stops.append(a),
            "_open_browser_detached": lambda url: pytest.fail(f"opened {url} by itself"),
            "setup_recovery_menu": lambda *a: ["setup"], "_shell_facts": lambda: {},
        }.items():
            monkeypatch.setattr(launcher, name, value)
        monkeypatch.setattr("ouroboros.server_control.pin_panic_root", lambda *a: None)
        try:
            with pytest.raises(Continued):
                launcher.main([])
        finally:
            seen.served.set()
        assert seen.stops == [] and not launcher._shutdown_event.is_set(), "the healthy server stays supervised"
        return seen

    return run


class Hook:
    def __iadd__(self, _handler):
        return self


@pytest.mark.parametrize("onboarding", [False, True])
def test_a_server_elsewhere_gets_the_notice_in_the_main_window(boot, onboarding):
    seen = boot(LAN, onboarding=onboarding)
    assert "url" not in seen.window and f"http://{LAN}:8765" in seen.window["html"]
    assert isinstance(seen.window["js_api"], ElsewhereApi), "never the interface's bridge"
    assert seen.window["hidden"] is False and seen.hidden_asked == 0, "a quiet start would hide the only notice"
    assert seen.setup == 0 and seen.menus == [[]] and seen.endpoint() == (LAN, 8765)
    assert seen.faces[0].path is None and seen.faces[0].details == f"http://{LAN}:8765"


@pytest.mark.parametrize("onboarding", [False, True])
def test_a_server_on_the_desktops_address_opens_as_before(boot, onboarding):
    seen = boot(readiness.DESKTOP_HOST, onboarding=onboarding)
    assert seen.window["url"] == "http://127.0.0.1:8765" and "html" not in seen.window
    assert type(seen.window["js_api"]).__name__ == "MainApi" and seen.window["hidden"] is True
    assert seen.setup == int(onboarding) and seen.menus == [["setup"]] and seen.faces == [launcher_startup_failure.MAIN_FACE]


@pytest.mark.parametrize("answer", [405, None], ids=["the page is there", "the probe got no answer"])
@pytest.mark.parametrize("interface,path,face", [
    ("", "", launcher_startup_failure.MAIN_FACE),  # the main page frames setup over itself
    ("none", "/onboarding", launcher_onboarding.SETUP_FACE),  # nothing is served at /
    ("/srv/my-interface", "/onboarding", launcher_onboarding.SETUP_FACE),  # a page of one's own, without setup
])
def test_a_first_start_opens_one_window_on_the_page_that_shows_setup(boot, interface, path, face, answer):
    """The one window is the ordinary main window with its own bridge and Help, at the address that serves, whatever
    its port; startup goes on into its loop, and nothing is stopped (``boot`` checks both)."""
    seen = boot(readiness.DESKTOP_HOST, port=8771, onboarding=True, core=lambda *_: answer,
                settings={"OUROBOROS_UI_DIR": interface})
    assert len(seen.windows) == 1 and seen.windows[0].startswith("Ouroboros v")
    assert seen.window["url"] == f"http://127.0.0.1:8771{path}" and "html" not in seen.window
    assert type(seen.window["js_api"]).__name__ == "MainApi" and seen.window["js_api"]._server_port() == 8771
    assert seen.menus == [["setup"]] and seen.faces == [face]


@pytest.mark.parametrize("host,url", [(LAN, f"http://{LAN}:8765"), ("127.0.0.1", "http://127.0.0.1:8765")])
def test_browser_mode_names_the_address_that_answers(boot, host, url):
    seen = boot(host, headless=True, onboarding=True)
    assert seen.url == url and seen.setup == 1
