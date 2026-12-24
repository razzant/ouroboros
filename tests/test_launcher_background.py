"""Desktop background mode: close vs quit, the one consent question, quiet start, second launch.

Contract scenarios for ``ouroboros/launcher_background.py`` with a stand-in window and
indicator; the consent answer goes through the real owner settings write. The platform
adapters' native halves (WinForms tray, AppKit menu-bar item) are driven with stand-in
modules; their real behaviour is the D2 probe's (macOS) and Windows CI's. Nothing here
starts a GUI, the server or the live install.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import launcher as _launcher_loaded_before_settings  # noqa: F401 -- import before per-test root rebinding

from ouroboros import launcher_background as lb
from ouroboros import platform_layer

NODE_BIN = (
    str(Path.home() / ".claudexor" / "node" / "bin" / "node")
    if (Path.home() / ".claudexor" / "node" / "bin" / "node").exists()
    else "node"
)
WEB_ROOT = Path(__file__).resolve().parents[1] / "web"
OTHER = "Ouroboros 7.9.0 is already running from /Users/me/Desktop/Ouroboros.app. Quit it, then open this copy."


class Hook:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, fn):
        self.handlers.append(fn)
        return self


class Window:
    def __init__(self, answer=None):
        self.events = SimpleNamespace(closing=Hook(), before_show=Hook(), before_load=Hook(), shown=Hook(), closed=Hook())
        self.localization = {"global.ok": "OK", "global.cancel": "Cancel"}
        self.visible, self.calls, self.answer = True, [], answer

    def hide(self):
        self.visible = False
        self.calls.append("hide")

    def show(self):
        self.visible = True
        self.calls.append("show")

    def create_confirmation_dialog(self, title, message):
        self.calls.append(("ask", message, dict(self.localization)))
        return self.answer


class FakeIndicator(lb.Indicator):
    comes_up = True

    def attach_native(self, window):
        self.attached = window

    def _launch(self):
        if self.comes_up:
            self.ready.set()
        return self.comes_up

    def _dispose(self, wait):
        self.background.events.append(("dispose", wait))
        self._stopped()

    def notify(self, title, body, sound=True):
        self.background.events.append(("banner", title, body))
        self.background.banner_sounds = [*getattr(self.background, "banner_sounds", []), sound]
        return True


SIGN_IN = lb.signin_startup_on  # the real reader; the autouse fixture stands it in


class Answer:
    """A stand-in ``urlopen`` response carrying ``body``."""

    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.body


@pytest.fixture(autouse=True)
def no_real_server(monkeypatch):
    """No test here may reach a real server: HTTP is refused
    unless a test answers it, and sign-in startup reads "on" unless a test asks the real reader."""
    def refused(*_args, **_kwargs):
        raise OSError("no server in these tests")

    monkeypatch.setattr(lb, "open_url", refused)
    monkeypatch.setattr(lb, "signin_startup_on", lambda port: True)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json", raising=True)
    cfg.reset_runtime_mode_baseline_for_tests()
    yield tmp_path / "settings.json"
    cfg.reset_runtime_mode_baseline_for_tests()


def choose(settings_path, value):
    settings_path.write_text(json.dumps({"OUROBOROS_DESKTOP_KEEP_RUNNING": value}), encoding="utf-8")


def stored(settings_path):
    return json.loads(settings_path.read_text(encoding="utf-8")).get("OUROBOROS_DESKTOP_KEEP_RUNNING")


@pytest.fixture
def make(monkeypatch):
    """A Background around a stand-in window; teardown stops every thread it started."""
    created = []
    monkeypatch.setattr(lb, "status_line", lambda port: "Ouroboros: waiting")  # never a real server
    monkeypatch.setattr(lb, "_MACOS", False, raising=False)  # an open acts at once; macOS's turn: tests below
    monkeypatch.setattr(lb, "_active", None)

    def factory(*, indicator=FakeIndicator, answer=None):
        monkeypatch.setattr(lb, "indicator_class", lambda: indicator)
        background = lb.Background(lambda: background.events.append("exit"), lambda: 1, threading.Event())
        background.events = []
        created.append(background.shutdown)
        window = Window(answer)
        background.attach(window)
        fire(window, "before_show")  # synchronous once the native window exists
        fire(window, "shown")  # pywebview sets it for a hidden window too
        return background, window

    yield factory
    for shutdown in created:
        shutdown.set()
    for thread in threading.enumerate():
        if thread.name.startswith("ouroboros-"):
            thread.join(timeout=5)


def fire(window, event):
    for handler in getattr(window.events, event).handlers:
        handler()


def close(background, window):
    return [handler() for handler in window.events.closing.handlers][-1]


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


def test_close_with_background_off_quits(settings, monkeypatch, make):
    choose(settings, "false")
    background, window = make()
    assert close(background, window) is False  # the window and its loop stay until the closer exits
    wait_for(lambda: background.events == ["exit"])
    assert background.shutdown.is_set() and window.calls == []


def test_first_close_asks_once_and_stores_the_answer(settings, monkeypatch, make):
    assert not settings.exists()
    background, window = make(answer=True)
    assert close(background, window) is False  # this close waits for the answer
    wait_for(lambda: "hide" in window.calls)
    asks = [call for call in window.calls if call[0] == "ask"]
    assert len(asks) == 1 and "tasks, schedules, Telegram" in asks[0][1]
    assert stored(settings) == "true"
    assert close(background, window) is False and window.calls.count("hide") == 2
    assert len([call for call in window.calls if call[0] == "ask"]) == 1, "asked once per install"
    assert background.events == []


@pytest.mark.parametrize("answer", [False, None])  # Quit, or the dialog dismissed
def test_declining_or_dismissing_quits_and_is_remembered(settings, monkeypatch, answer, make):
    background, window = make(answer=answer)
    assert close(background, window) is False
    wait_for(lambda: background.events == ["exit"])
    assert stored(settings) == "false"
    assert "hide" not in window.calls


def test_an_unshowable_question_quits_without_recording_a_choice(settings, monkeypatch, make):
    background, window = make()
    window.create_confirmation_dialog = lambda *_: (_ for _ in ()).throw(RuntimeError("no dialog"))
    close(background, window)
    wait_for(lambda: background.events == ["exit"])
    assert not settings.exists()


def test_close_with_background_on_hides_behind_a_live_indicator(settings, monkeypatch, make):
    choose(settings, "true")
    background, window = make()
    assert not background.indicator.ready.is_set()
    assert close(background, window) is False  # enabled during this run: the icon comes up on demand
    assert window.calls == ["hide"] and background.indicator.hidden and background.indicator.ready.is_set()
    assert background.events == []


def test_the_window_is_hidden_outside_the_indicators_state_lock(settings, monkeypatch, make):
    """On Windows hide() is a synchronous Invoke onto the UI thread, which may be waiting for that lock."""
    choose(settings, "true")
    background, window = make()
    free = []

    def hide():
        lock = background.indicator._state_lock
        free.append(lock.acquire(blocking=False))
        if free[-1]:
            lock.release()
        Window.hide(window)

    window.hide = hide
    assert close(background, window) is False and free == [True]
    assert background.indicator.hidden and window.calls == ["hide"]

    background, window = make()

    def hide_while_the_icon_dies():
        Window.hide(window)
        background.indicator._stopped()  # the pump died between the decision and the commit

    window.hide = hide_while_the_icon_dies
    close(background, window)
    wait_for(lambda: background.events == ["exit"])
    assert not background.indicator.hidden, "no hidden window without its icon"


def test_no_indicator_means_close_quits_even_when_background_is_on(settings, monkeypatch, make):
    choose(settings, "true")

    class NoIcon(FakeIndicator):
        comes_up = False

    background, window = make(indicator=NoIcon)
    close(background, window)
    wait_for(lambda: background.events == ["exit"])
    assert window.calls == []


def test_without_an_adapter_or_native_hooks_closing_quits_and_never_asks(settings, monkeypatch, make):
    background, window = make(indicator=None)  # Linux
    close(background, window)
    wait_for(lambda: background.events == ["exit"])
    assert window.calls == []

    class Broken(FakeIndicator):
        def attach_native(self, window):
            raise RuntimeError("delegate unavailable")

    background, window = make(indicator=Broken)
    close(background, window)
    wait_for(lambda: background.events == ["exit"])
    assert window.calls == []


@pytest.mark.parametrize("indicator", ["broken_hooks", None])
def test_a_hookless_close_keeps_the_engine_for_a_saved_keep_running_choice_and_an_explicit_quit_stops_it(
        settings, make, indicator):
    """Without close hooks a close still exits; a saved "keep running" makes it no owner Quit (``owner_exit``
    unset: the engine is kept), while an explicit Quit and a saved or undecided quit-on-close stay owner exits."""
    class Broken(FakeIndicator):
        def attach_native(self, window):
            raise RuntimeError("delegate unavailable")

    kind = Broken if indicator else None
    choose(settings, "true")
    background, window = make(indicator=kind)
    assert not background.native_ready
    close(background, window)
    wait_for(lambda: background.events == ["exit"])
    assert background.shutdown.is_set() and not background.owner_exit.is_set() and window.calls == []

    background, window = make(indicator=kind)
    background.quit.set()  # Cmd+Q, the indicator's Quit or sign-out before the close
    close(background, window)
    wait_for(lambda: background.events == ["exit"])
    assert background.owner_exit.is_set()

    for choice in ("false", ""):
        choose(settings, choice)
        background, window = make(indicator=kind)
        close(background, window)
        wait_for(lambda: background.events == ["exit"])
        assert background.owner_exit.is_set(), choice


def test_quit_requests_bypass_the_question_and_are_never_cancelled(settings, monkeypatch, make):
    background, window = make(answer=True)
    background.quit.set()  # Cmd+Q / Dock Quit / logout (macOS delegate) or a tray Quit
    assert close(background, window) is False  # handed to the closer, never asked
    wait_for(lambda: background.events == ["exit"])
    assert window.calls == [] and not settings.exists()


def test_tray_quit_is_a_plain_exit_without_panic(settings, monkeypatch, tmp_path, make):
    def no_http(*_args, **_kwargs):
        raise AssertionError("Quit must not reach the server's Panic")

    monkeypatch.setattr(lb, "open_url", no_http)
    background, window = make()
    background.request_quit()
    assert background.shutdown.is_set() and background.quit.is_set()  # latched before the call returns
    wait_for(lambda: background.events == ["exit"])
    assert not (tmp_path / "state" / "panic_stop.flag").exists()


def test_tray_panic_needs_neither_server_reply_nor_registered_fallback(settings, monkeypatch, make):
    from ouroboros import server_control
    background, window = make()
    stopped = threading.Event()
    monkeypatch.setattr(lb, "open_url", lambda *a, **kw: pytest.fail("Panic must not connect"))
    monkeypatch.setattr(server_control, "execute_panic_stop", lambda *a, **kw: stopped.set())
    assert not hasattr(background, "panic_fallback")
    background.request_panic()
    assert stopped.wait(2)
    assert background.events == [] and window.calls == []
    assert background.shutdown.is_set() and background.quit.is_set()


@pytest.mark.parametrize("failed_writer", [None, "flag", "controls"])
def test_early_tray_panic_latches_stop_and_exits_even_when_persistence_fails(settings, monkeypatch, make, failed_writer):
    from ouroboros import server_control
    from ouroboros.launcher_bootstrap import automatic_launch_allowed
    from tests.test_launcher_panic import disarm_emergency_owners

    background, window = make()
    background.window = None  # early icon: no server and no pywebview window yet
    disarm_emergency_owners(monkeypatch, background.events)
    writes, write_flag = [], server_control._write_panic_flag
    exit_threads = []
    monkeypatch.setattr(server_control.os, "_exit", lambda code: (
        exit_threads.append(threading.current_thread().daemon), background.events.append("exit")))

    def persist(kind, root):
        assert background.shutdown.is_set() and background.quit.is_set(), "fence before I/O"
        writes.append(kind)
        if failed_writer == kind:
            raise OSError("unwritable state")
        if kind == "flag":
            write_flag(root)

    monkeypatch.setattr(server_control, "_write_panic_flag", lambda root: persist("flag", root))
    monkeypatch.setattr(server_control, "_persist_panic_controls", lambda root: persist("controls", root))
    real_stop = server_control.execute_panic_stop

    def after_the_early_write(*args, **kwargs):  # the exit's look then sees what that write did, never a race with it
        wait_for(lambda: any(publication.settled.is_set() for publication in server_control._PANIC_INPUTS.values()))
        return real_stop(*args, **kwargs)

    monkeypatch.setattr(server_control, "execute_panic_stop", after_the_early_write)
    background.request_panic()
    wait_for(lambda: "exit" in background.events)
    # Each persistence attempt is independent; an input its early write did not place is written once more at the
    # exit (#5015).
    assert writes == (["flag", "flag", "controls"] if failed_writer == "flag" else ["flag", "controls"])
    assert exit_threads == [False], "returning from main must not kill the pending Panic writer"
    assert background.shutdown.is_set() and background.quit.is_set()
    assert not background._open_pending and window.calls == []
    if failed_writer != "flag":
        assert (settings.parent / "state" / "panic_stop.flag").read_text() == "panic"
        assert not automatic_launch_allowed("automatic", settings.parent, lb.log)




def _saved_panic_watch(monkeypatch, tmp_path, *, at_start, server=None, lifecycle=None, begun=True, before=lambda _flag: None):
    """``watch_saved_panic`` over a real data folder: ``(what it did, its events)``; the stop and the exit are recorders."""
    from ouroboros import config, launcher_bootstrap, server_control
    from ouroboros.launcher_server_reaper import PanicExit

    done, written, shutdown, exiting = [], [], threading.Event(), PanicExit()

    def stop(_mind, *, data_dir, panic_exit_code, log):
        done.append((data_dir, panic_exit_code, shutdown.is_set()))
        assert server_control._panic_input_saved(data_dir)  # as the real one does before its exit

    flag = tmp_path / "state" / "panic_stop.flag"
    flag.parent.mkdir(exist_ok=True)
    before(flag)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(lb, "SAVED_PANIC_GRACE_SEC", 0.05)
    monkeypatch.setenv("OUROBOROS_PANIC_AT_START", at_start(flag))
    monkeypatch.setattr(platform_layer, "kill_process_tree", lambda proc: done.append(("server", proc.pid)))
    monkeypatch.setattr(platform_layer, "request_process_tree_kill", lambda proc, **_kw: done.append(("server", proc.pid)))
    monkeypatch.setattr(launcher_bootstrap, "stop_bootstrap_commands", lambda **_kw: done.append("bootstrap") or [])
    monkeypatch.setattr(server_control, "_PANIC_INPUTS", {})
    monkeypatch.setattr(server_control, "_write_panic_flag", written.append)
    monkeypatch.setattr(server_control, "execute_panic_stop", stop)
    starting = lifecycle and threading.Thread(target=lifecycle, args=(shutdown, done), daemon=True)
    if starting and begun:
        starting.start()
    watch = lb.watch_saved_panic(shutdown, lambda: (server, None), exiting, lambda: starting)
    return SimpleNamespace(done=done, written=written, shutdown=shutdown, exiting=exiting, flag=flag, watch=watch,
                           starting=starting)


def _place_panic(flag):
    """As ``core-control panic`` and ``installation_stop.write_panic_input`` do: a new file takes the name."""
    placing = flag.with_name(".placing")
    placing.write_bytes(b"panic")
    os.replace(placing, flag)


def _as_start_saw_it(flag):
    entry = os.stat(flag)
    return f"{entry.st_ino} {int(entry.st_mtime)}"


@pytest.mark.parametrize("state", ["core hangs", "app is built", "build never ends", "build not begun", "nothing yet"])
def test_a_stop_saved_beside_a_launcher_without_a_tray_is_carried_out_there(monkeypatch, tmp_path, state):
    """Android's Stop while the core starts, or hangs: nothing answers it, and its file alone reaches the launcher. The
    build of the phone's app before the core sees the latch by itself, so its tree is ended first, in a bounded time."""
    let_go = threading.Event()

    def build(shutdown, done):
        shutdown.wait(20)
        let_go.wait(20 if state == "build never ends" else 0.8)
        done.append("app build")

    if state == "build never ends":
        monkeypatch.setattr(lb, "CAPTURED_STOP_WAIT_SEC", 0.05)
    phone = _saved_panic_watch(monkeypatch, tmp_path, at_start=lambda _flag: "none", begun=state != "build not begun",
                               lifecycle=build if "buil" in state else None,
                               server=SimpleNamespace(pid=71, poll=lambda: None) if state == "core hangs" else None)
    _place_panic(phone.flag)
    phone.watch.join(10)
    let_go.set()
    if phone.starting and phone.starting.ident:
        phone.starting.join(10)
    built = {"app is built": ["app build", (tmp_path, 0, True)], "build never ends": [(tmp_path, 0, True), "app build"]}
    assert phone.done == [*([("server", 71)] if state == "core hangs" else []), "bootstrap",
                          *built.get(state, [(tmp_path, 0, True)])]
    assert phone.exiting.is_set(), "every other end of this launcher yields to it"
    assert phone.written == [], "a Start pressed meanwhile knows this very file; another one would stop it"


@pytest.mark.parametrize("told", [True, False], ids=["start-says", "launcher-looks"])
def test_the_stop_a_start_answers_ends_nothing_and_a_later_one_does(monkeypatch, tmp_path, told):
    """Start after a Stop: its file still stands, boot then empties it in place. A press after Start is another file,
    also when it gets the first one's inode number back."""
    phone = _saved_panic_watch(monkeypatch, tmp_path, before=_place_panic, at_start=_as_start_saw_it if told else lambda _f: "")
    assert not phone.watch.join(1.3) and phone.watch.is_alive() and phone.done == []
    phone.flag.write_bytes(b"")  # received
    assert not phone.watch.join(1.3) and phone.watch.is_alive() and phone.done == []
    phone.flag.write_bytes(b"panic")  # a new file with the same inode number
    os.utime(phone.flag, (1, 1))
    phone.watch.join(10)
    assert phone.done == ["bootstrap", (tmp_path, 0, True)]


@pytest.mark.parametrize("received", [False, True])
def test_a_stop_pressed_between_start_and_the_launchers_first_look_counts(monkeypatch, tmp_path, received):
    """Also when the core that was starting took it for the one its Start answers and emptied it: then it is saved again."""
    seen = []

    def pressed_twice(flag):
        _place_panic(flag)
        os.utime(flag, (1, 1))
        seen.append(_as_start_saw_it(flag))
        _place_panic(flag)  # seconds later, this process still loading
        if received:
            flag.write_bytes(b"")

    phone = _saved_panic_watch(monkeypatch, tmp_path, before=pressed_twice, at_start=lambda _flag: seen[0])
    phone.watch.join(10)
    assert phone.done == ["bootstrap", (tmp_path, 0, True)]
    assert phone.written == ([tmp_path] if received else [])


@pytest.mark.parametrize("end", ["panic", "quit"])
def test_a_launcher_that_is_already_ending_is_not_stopped_twice(monkeypatch, tmp_path, end):
    """The server took the same press and ended: its launcher's own Panic exit is the one. A Quit ends the watch."""
    phone = _saved_panic_watch(monkeypatch, tmp_path, at_start=lambda _flag: "none",
                               server=SimpleNamespace(pid=71, poll=lambda: None))
    if end == "panic":
        monkeypatch.setattr(lb, "SAVED_PANIC_GRACE_SEC", 30)
        assert phone.exiting.claim()  # the lifecycle thread's
        _place_panic(phone.flag)
    phone.shutdown.set()
    phone.watch.join(10)
    assert not phone.watch.is_alive() and phone.done == []


@pytest.mark.parametrize("answer,hidden", [
    ({"state": "on"}, True),
    (OSError("refused"), False),  # a failed read
    (b"<html>", False),
])
def test_a_quiet_start_needs_sign_in_startup_on_as_the_os_reports_it(settings, monkeypatch, make, answer, hidden):
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        if isinstance(answer, Exception):
            raise answer
        return Answer(answer if isinstance(answer, bytes) else json.dumps(answer).encode())

    choose(settings, "true")
    background, _window = make()
    monkeypatch.setattr(lb, "open_url", urlopen)
    monkeypatch.setattr(lb, "signin_startup_on", SIGN_IN)
    assert background.start_hidden("owner") is False and asked == [], "a manual launch never asks and is shown"
    assert background.start_hidden("automatic") is hidden
    assert asked == ["http://127.0.0.1:1/api/desktop/autostart"]  # the server's own autostart_status()
    assert background.indicator.hidden is hidden


def test_quiet_start_needs_an_automatic_launch_background_on_and_a_live_indicator(settings, monkeypatch, make):
    for value, intent, indicator, expected in [  # sign-in startup reads "on" here (fixture)
        ("true", "automatic", FakeIndicator, True),
        ("true", "owner", FakeIndicator, False),  # a manual launch always shows the window
        ("false", "automatic", FakeIndicator, False),
        ("", "automatic", FakeIndicator, False),  # never decided: background is off
        ("true", "automatic", None, False),  # Linux
    ]:
        choose(settings, value)
        background, _window = make(indicator=indicator)
        assert background.start_hidden(intent) is expected, (value, intent, indicator)

    class NoIcon(FakeIndicator):
        comes_up = False

    choose(settings, "true")
    monkeypatch.setattr(lb, "INDICATOR_WAIT_SEC", 0.05)
    background, window = make(indicator=NoIcon)
    assert background.start_hidden("automatic")
    background.run()
    assert window.calls == ["show"] and not background.indicator.hidden

    class SlowIcon(FakeIndicator):
        def _launch(self):  # like the real pumps: visible a moment after start() returns
            threading.Timer(0.02, self.ready.set).start()
            return True

    # The short wait above belongs to the no-icon case only: here the icon comes up a moment
    # after start(), and a loaded CI runner must not turn that moment into the no-icon path.
    monkeypatch.setattr(lb, "INDICATOR_WAIT_SEC", 5.0)
    background, window = make(indicator=SlowIcon)
    assert background.start_hidden("automatic")
    background.run()
    assert window.calls == [] and background.indicator.hidden and background.indicator.ready.is_set()
    assert background._poller is not None and background._poller.is_alive(), "the state line keeps updating"


def test_a_hidden_window_comes_back_when_its_indicator_dies(settings, monkeypatch, make):
    choose(settings, "true")
    background, window = make()
    close(background, window)
    background.indicator._stopped()  # pump died without a stop request
    assert window.calls == ["hide", "show"] and not background.indicator.hidden

    def cannot_show():
        raise RuntimeError("GUI unavailable")

    background, window = make()
    close(background, window)
    window.show = cannot_show
    background.indicator._stopped()
    assert background.events == ["exit"], "never a hidden process without a way back"


def _page_tones(answer: dict) -> int:
    """The real page notifier (node) given this launcher answer: how many tones it plays itself."""
    script = """
import { createNotifier, NOTIFY_PREFS_KEY, DEFAULT_NOTIFY_PREFS } from './modules/notifications.js';
let raw = '';
for await (const chunk of process.stdin) raw += chunk;
const answer = JSON.parse(raw);
let tones = 0;
class Audio {
    constructor() { this.currentTime = 0; this.destination = {}; }
    resume() {}
    createOscillator() { tones += 1; return { connect() {}, start() {}, stop() {}, frequency: {} }; }
    createGain() { return { gain: { value: 0 }, connect() {} }; }
}
const prefs = JSON.stringify({ ...DEFAULT_NOTIFY_PREFS, enabled: true });
const notifier = createNotifier({
    storage: { getItem: (key) => (key === NOTIFY_PREFS_KEY ? prefs : null), setItem() {} },
    notificationCtor: undefined, audioContextCtor: Audio, showToast: () => null,
    documentRef: { addEventListener() {}, removeEventListener() {}, querySelectorAll: () => [] },
    hostApi: { request_attention: () => answer, notify_owner: () => answer },
});
notifier.handleFrame({ role: 'system', system_type: 'task_summary', task_id: 'boundary' }, { kind: 'chat', isMain: true });
await new Promise((resolve) => setTimeout(resolve, 20));
notifier.destroy();
process.stdout.write(JSON.stringify({ tones }));
"""
    result = subprocess.run([NODE_BIN, "--input-type=module", "-e", script], input=json.dumps(answer),
                            text=True, capture_output=True, cwd=WEB_ROOT, timeout=60, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)["tones"]


def test_the_page_plays_no_second_sound_after_the_launchers_banner(settings, monkeypatch, make):
    """Python to JS: the real attention() answer for a queued banner (WindowsTray.notify with a live icon)."""
    choose(settings, "true")
    background, window = make()
    close(background, window)  # hidden on purpose; FakeIndicator.notify queues a banner
    answer = background.attention(True, "Task finished", "")  # the real request_native_attention, sound off
    assert answer == {"ok": True, "status": "background", "banner": True, "sound_played": False}, "never claims it played"
    assert _page_tones(answer) == 0, "the banner owns the sound"
    assert _page_tones({**answer, "banner": False}) == 0, "legacy attention is no permission for a fallback tone"


def test_attention_never_raises_a_window_hidden_on_purpose(settings, monkeypatch, make):
    cues = []
    monkeypatch.setattr(lb, "request_native_attention",
                        lambda show, sound=True: cues.append((show, sound)) or {"ok": True, "sound_played": sound})
    choose(settings, "true")
    background, window = make()
    close(background, window)
    result = background.attention(True, "Task finished", "Report ready")
    assert window.calls == ["hide"], "no auto-raise while hidden"
    assert ("banner", "Task finished", "Report ready") in background.events
    assert cues == [(None, False)], "the banner owns its sound; no second one"
    assert result["status"] == "background" and result["ok"] and result["banner"]
    background.attention(False, "Task finished", "")
    assert background.banner_sounds[-2:] == [True, False], "Sound off reaches the banner itself"
    cues.clear()
    assert background.attention(True, "Task finished", "", False)["status"] == "background", \
        "a page with its own browser banner asks first: hidden, the native signal is placed all the same"
    assert cues == [(None, False)] and window.calls == ["hide"]

    background.show_window()  # the banner or the icon was clicked
    cues.clear()
    background.attention(True)
    assert cues == [(window.show, True)], "a visible window keeps today's raise-and-sound cue"
    cues.clear()
    assert background.attention(True, "Task finished", "", False) == {"ok": False, "status": "visible"}
    assert cues == [], "visible and the page shows its own banner: no raise, no second sound"


def test_panic_removes_the_indicator_without_waiting_and_before_the_lock(monkeypatch):
    calls = []

    class Started:
        def __init__(self, name):
            self.name = name

        def stop(self, *, wait):
            calls.append((self.name, wait))

    monkeypatch.setattr(lb, "_active", Started("indicator"))  # Windows: also the notifications' one icon
    lb.request_tray_cleanup()
    lb.stop_tray_before_exit(lambda: calls.append("release"), wait=0)
    assert calls == [("indicator", 0), ("indicator", 0), "release"]
    calls.clear()
    lb.stop_tray_before_exit(lambda: calls.append("release"))
    assert calls == [("indicator", 0.5), "release"]
    monkeypatch.setattr(lb, "_active", None)
    calls.clear()
    lb.stop_tray_before_exit(lambda: calls.append("release"))
    assert calls == ["release"], "no icon: only the lock"


@pytest.mark.parametrize("idle,restarts", [(True, True), (True, False), (False, True)])
def test_failed_handoff_restores_the_icon_or_a_hidden_window_without_a_second_pump(
        settings, monkeypatch, make, idle, restarts):
    choose(settings, "true")
    background, window = make()
    assert close(background, window) is False
    lb.stop_tray_before_exit(lambda: None)
    if not idle:
        background.indicator._idle.clear()  # removal acknowledged, pump has not ended
    background.indicator.comes_up = restarts
    monkeypatch.setattr(lb, "INDICATOR_WAIT_SEC", 0.01)
    lb.restore_tray_after_handoff()
    if idle and restarts:
        assert background.indicator.ready.is_set() and not window.visible
        background.show_window()
        assert window.visible
    else:
        assert not background.indicator.ready.is_set() and window.visible
        assert not background.indicator.hidden, "no hidden shell without a way back"


def test_panic_does_not_restore_an_indicator_after_handoff_failure(settings, monkeypatch, make):
    background, window = make()
    assert background._indicator_up()
    lb.stop_tray_before_exit(lambda: None)
    background.shutdown.set()
    lb.restore_tray_after_handoff()
    assert not background.indicator.ready.is_set() and window.calls == []


def test_turning_background_off_removes_the_icon_only_while_the_window_is_visible(settings, monkeypatch, make):
    class OneTick(threading.Event):
        def wait(self, timeout=None):
            return True  # one poll iteration, then stop

    choose(settings, "true")
    background, window = make()
    close(background, window)  # hidden: the icon is the way back
    background.shutdown.set()
    background._poller.join(timeout=5)
    background.shutdown = OneTick()
    choose(settings, "false")
    background._poll()
    assert ("dispose", 0.0) not in background.events
    background.show_window()
    background._poll()
    assert ("dispose", 0.0) in background.events and not background.indicator.ready.is_set()


class NotifyingIndicator(FakeIndicator):
    carries_notifications = True  # Windows: system notifications are balloons on this icon


@pytest.mark.parametrize("quit_during_boot", [False, True, "settings"])
def test_main_owns_one_windows_icon_before_bootstrap_and_early_quit_is_callable(
        settings, monkeypatch, quit_during_boot):
    import atexit
    import launcher
    from ouroboros import launcher_tray
    from tests.test_launcher_source_handoff import Continued, Exited

    choose(settings, "false")
    events, owners, finalizers = [], [], []

    class EarlyIndicator(NotifyingIndicator):
        def _launch(self):
            events.append("icon")
            return super()._launch()

        def _dispose(self, wait):
            events.append("remove icon")
            self._stopped()

    original_background = lb.Background

    def owner(*args, **kwargs):
        background = original_background(*args, **kwargs)
        owners.append(background)
        return background

    def check_git():
        background = owners[0]
        assert background.window is None and background.indicator.ready.is_set()
        assert events == ["runtime", "lock", "allowed", "listen", "icon"]
        background.show_window()
        assert background._open_pending, "Open before the window exists is kept"
        if quit_during_boot == "settings":
            return True
        if quit_during_boot:
            background.request_quit()  # callback must already exist, even before Git/bootstrap
            return True
        raise Continued()

    def leave(code):
        events.append(("exit", code))
        raise Exited(code)

    monkeypatch.setattr(lb, "indicator_class", lambda: EarlyIndicator)
    monkeypatch.setattr(lb, "_active", None)
    monkeypatch.setattr(lb.Background, "_watch", lambda self: None)
    monkeypatch.setattr(lb.sys, "platform", "win32")
    def listen(*args):
        events.append("listen")
        if quit_during_boot == "listen":
            owners[0].request_quit()  # the exit closure must already know its Background owner

    monkeypatch.setattr(launcher_tray, "listen_for_activation", listen)
    if quit_during_boot == "settings":
        monkeypatch.setattr(launcher, "bootstrap_repo", lambda: True)
        monkeypatch.setattr(launcher, "launcher_sources_changed", lambda *a, **kw: False)
        monkeypatch.setattr(launcher, "_prepare_first_run_settings",
                            lambda: (owners[0].request_quit(), ({}, False))[1])
    monkeypatch.setattr(atexit, "register", finalizers.append)
    webview = types.ModuleType("webview")
    webview.windows = []  # pywebview's real registry exists before the first window
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(launcher.os, "_exit", leave)
    for name in ("_headless", "_external_ui", "_external_host_update", "_external_seed_bundle", "_launch_argv",
                 "_launch_intent"):
        monkeypatch.setattr(launcher, name, getattr(launcher, name))
    for name, value in (("IS_WINDOWS", True), ("_headless", False), ("_detect_headless", lambda: None),
                        ("_shutdown_event", threading.Event()), ("Background", owner),
                        ("_prepare_windows_webview_runtime", lambda: events.append("runtime") or (True, "")),
                        ("acquire_pid_lock", lambda: events.append("lock") or True),
                        ("release_pid_lock", lambda: events.append("release")),
                        ("automatic_launch_allowed", lambda *args: events.append("allowed") or True),
                        ("stop_agent", lambda: events.append("stop agent")),
                        ("_kill_orphaned_children", lambda: events.append("reap")), ("check_git", check_git),
                        # a Quit during boot: no window, no published server and no start inside Popen yet
                        ("_webview_window", None), ("_agent_proc", None), ("_agent_start", None)):
        monkeypatch.setattr(launcher, name, value)
    if quit_during_boot:
        launcher.main([])
    else:
        with pytest.raises(Continued):
            launcher.main([])
    background = owners[0]
    if quit_during_boot:
        assert background.shutdown.is_set()
        assert "stop agent" not in events and "reap" not in events, "boot Quit cannot kill stale companion PIDs"
        finalizers[0]()
        assert events[-2:] == ["remove icon", "release"]
    else:
        background.window = Window()
        background.run()
        assert events.count("icon") == 1, "webview's later callback reuses the early icon"
        finalizers[0]()  # startup return/exception cleanup removes the icon before releasing the lock
        assert events[-2:] == ["remove icon", "release"]


@pytest.mark.parametrize("value", ["false", ""])  # background off, or not decided yet
def test_windows_keeps_its_one_icon_for_the_whole_run_and_background_decides_only_the_close(
        settings, monkeypatch, make, value):
    """Owner decision 1A: the icon carrying the notifications comes up with the window whatever the background
    choice, and turning background off never removes it; the choice still decides what a close does. An icon
    that carries no notifications (macOS) keeps coming up only for background, as before."""
    class OneTick(threading.Event):
        def wait(self, timeout=None):
            return True  # one poll iteration, then stop

    choose(settings, value)
    plain, _window = make()
    plain.run()
    assert not plain.indicator.ready.is_set(), "no background, no item: unchanged where notifications go elsewhere"
    background, window = make(indicator=NotifyingIndicator)
    background.run()
    assert background.indicator.ready.is_set() and not background.indicator.hidden
    background.shutdown.set()
    background._poller.join(timeout=5)
    background.shutdown = OneTick()
    background._poll()
    assert background.indicator.ready.is_set() and not any(event[0] == "dispose" for event in background.events
                                                           if isinstance(event, tuple))
    outcome = close(background, window)
    if value == "false":
        assert outcome is False, "background off: closing quits, icon or not, through the closer"
        wait_for(lambda: background.events[-1:] == ["exit"])
    else:
        assert outcome is False and window.visible, "undecided: the one question, the window stays meanwhile"


READY = {"supervisor_ready": True, "supervisor_error": None, "works_complete": True}


def projection(*works, confirmed=True, loose=0, **facts):
    """A /api/state work projection: each work is (activity, transition, has_turn); ``loose`` unanswered questions
    belong to no listed work (their work ended). The summary counts what waits as the server does."""
    rows = [{"work_id": f"w{index}", "activity": activity, "transition": transition,
             "turn": [{"kind": "question", "task_id": f"w{index}"}] if turn else [],
             **({"confirmed": confirmed} if confirmed is not None else {})}
            for index, (activity, transition, turn, confirmed) in enumerate(works)]
    waits = sum(bool(row["turn"]) for row in rows) + loose
    return {**READY, "works": rows, "work_summary": {"counts": {}, "turn": waits, "confirmed": confirmed}, **facts}


def work(activity, transition="none", turn=False, confirmed=None):
    return (activity, transition, turn, confirmed)


@pytest.mark.parametrize("body,line", [
    (b"<html>", "Ouroboros: not responding"),
    (projection(work("working", "finalizing")), "Ouroboros: finalizing"),  # an answer's upkeep is not a new task
    (projection(work("paused")), "Ouroboros: paused"),
    (projection(work("working", "pausing"), work("paused")), "Ouroboros: pausing"),  # settling a Pause is not work
    # What waits for the owner is counted on the same line.
    (projection(work("working"), work("waiting", turn=True)), "Ouroboros: working on 1 task · 1 waits for you"),
    (projection(work("paused", turn=True), work("waiting", turn=True)), "Ouroboros: waiting · 2 wait for you"),
    # An unanswered question whose work has ended waits too: no work lists it, the server's count does.
    (projection(work("working"), loose=1), "Ouroboros: working on 1 task · 1 waits for you"),
    # What the server says it does not know is neither "waiting" nor "working" (review r1).
    (projection(supervisor_ready=False, supervisor_error="Supervisor init failed: boom"),
     "Ouroboros: error, tasks are not running"),
    (projection(supervisor_ready=False), "Ouroboros: starting"),
    (projection(works_complete=False), "Ouroboros: activity unconfirmed"),
    # A confirmed work whose only remainder is a run nobody can confirm is counted beside the rest, not all of it.
    (projection(work("unknown", confirmed=True)), "Ouroboros: 1 task unconfirmed"),
])
def test_the_state_line_reads_the_servers_own_activity(monkeypatch, body, line):
    def urlopen(url, timeout):
        assert url == "http://127.0.0.1:1/api/state"
        if isinstance(body, Exception):
            raise body
        return Answer(body if isinstance(body, bytes) else json.dumps(body).encode())

    monkeypatch.setattr(lb, "_bindings_seen", "")
    monkeypatch.setattr(lb, "open_url", urlopen)
    assert lb.status_line(1) == line


def test_the_state_line_asks_for_no_bindings_map_it_never_reads(monkeypatch):
    """The line reads the works only. Once an answer named the bindings map's revision, each later read names it
    back, so the server keeps the map home; an answer naming none (a failed read) is asked whole again."""
    asked, revisions = [], iter(["r1", "r1", "", "r2"])

    def urlopen(url, timeout):
        asked.append(url.partition("/api/state")[2])
        return Answer(json.dumps({**projection(work("working")), "task_bindings_revision": next(revisions)}).encode())

    monkeypatch.setattr(lb, "_bindings_seen", "")
    monkeypatch.setattr(lb, "open_url", urlopen)
    assert [lb.status_line(1) for _ in range(4)] == ["Ouroboros: working on 1 task"] * 4
    assert asked == ["", "?bindings_since=r1", "?bindings_since=r1", ""]


def test_windows_form_closing_decides_with_the_close_reason(settings, monkeypatch, make):
    forms = types.ModuleType("System.Windows.Forms")
    forms.CloseReason = SimpleNamespace(UserClosing="user", WindowsShutDown="shutdown")
    for name in ("System", "System.Windows"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "System.Windows.Forms", forms)
    from ouroboros import launcher_tray

    background, window = make(indicator=launcher_tray.WindowsTray, answer=True)
    window.native = SimpleNamespace(FormClosing=Hook())
    background._attach_native()
    assert background.native_ready and close(background, window) is None, "pywebview's closing defers"
    form_closing = window.native.FormClosing.handlers[-1]

    shutdown = SimpleNamespace(CloseReason="shutdown", Cancel=False)
    form_closing(None, shutdown)  # sign-out with the question never answered
    # The quit is never cancelled: only the form's own close is, so its loop stays until the closer exits.
    assert shutdown.Cancel is True and background.quit.is_set() and window.calls == []
    wait_for(lambda: background.events == ["exit"])

    background.events.clear()
    background.quit.clear()
    user = SimpleNamespace(CloseReason="user", Cancel=False)
    form_closing(None, user)
    assert user.Cancel is True  # the owner's close waits for the one question
    wait_for(lambda: any(call[0] == "ask" for call in window.calls if isinstance(call, tuple)))
    assert "OK keeps it running" in [call for call in window.calls if isinstance(call, tuple)][0][1]
    wait_for(lambda: background.events == ["exit"])  # no tray off Windows: the answer cannot hide, so it quits


def test_macos_quit_requests_are_marked_before_pywebviews_closing_runs(monkeypatch):
    objc = types.ModuleType("objc")
    objc.super = lambda cls, obj: super(cls, obj)
    appkit = types.ModuleType("AppKit")
    appkit.NSObject, appkit.NSTerminateLater = object, 2
    monkeypatch.setitem(sys.modules, "objc", objc)
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    from ouroboros import launcher_tray_macos as mac

    monkeypatch.setattr(mac, "_shared", {})
    answers = ["pywebview decides"]

    class PywebviewDelegate:
        def applicationShouldTerminate_(self, sender):
            return answers[-1] if background.quit.is_set() else "asked as a close"

    background = SimpleNamespace(quit=threading.Event(), shown=[], window=Window())  # the main window exists
    background.show_window = lambda: background.shown.append(True)
    mac._shared["background"] = background
    delegate_class, _target = mac._classes(PywebviewDelegate)
    delegate = delegate_class()
    assert delegate.applicationShouldTerminate_(None) == "pywebview decides"
    answers.append(False)  # pywebview's NO: closing kept the window because the quit's closer owns the exit
    assert delegate.applicationShouldTerminate_(None) == 2, "NSTerminateLater: a logout waits, never cancelled"
    assert delegate.applicationShouldHandleReopen_hasVisibleWindows_(None, False) is False
    assert background.shown == [True]

    window = Window(answer=True)
    assert mac.MacStatusItem.confirm(None, window, "t", "m") is True
    assert window.calls[-1][2] == {"global.ok": "Keep running", "global.cancel": "Quit"}
    assert window.localization == {"global.ok": "OK", "global.cancel": "Cancel"}, "labels restored"


class NSApp:
    """``NSApplication.sharedApplication()``: pywebview's delegate until the launcher installs its own."""

    def __init__(self):
        self.current = self.Pywebview()

    class Pywebview:
        @classmethod
        def alloc(cls):  # Objective-C allocation: the launcher's subclass is made the same way
            return cls.__new__(cls)

        def init(self):
            return self

        def applicationShouldTerminate_(self, sender):
            return 1  # YES: no closing handler kept a setup window, so AppKit would end the process now

    def delegate(self):
        return self.current

    def setDelegate_(self, delegate):
        self.current = delegate


def appkit_doubles(monkeypatch, app):
    objc = types.ModuleType("objc")
    objc.super = lambda cls, obj: super(cls, obj)
    appkit = types.ModuleType("AppKit")
    appkit.NSObject, appkit.NSTerminateLater, appkit.NSTerminateCancel = object, 2, 0
    appkit.NSApplication = SimpleNamespace(sharedApplication=lambda: app)
    monkeypatch.setitem(sys.modules, "objc", objc)
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    from ouroboros import launcher_tray_macos as mac

    monkeypatch.setattr(mac, "_shared", {})
    return mac


def test_a_macos_app_quit_before_the_main_window_is_the_owners_quit_and_its_close_keeps_its_meaning(make,
                                                                                                    monkeypatch):
    """Cmd+Q, Dock Quit or logout over a setup window: the delegate installed at that window's ``before_show``
    (the native seam) asks this launcher's Quit and answers ``NSTerminateLater``: AppKit (and a logout) waits for
    the closer's exit, never cancelled; the window gets no close policy, so its red button and a programmatic
    destroy ask nothing."""
    app = NSApp()
    mac = appkit_doubles(monkeypatch, app)
    monkeypatch.setattr(lb, "indicator_class", lambda: mac.MacStatusItem)
    background = lb.Background(lambda: background.events.append("close body"), lambda: 1, threading.Event())
    background.events = []
    setup = Window()
    assert background.attach_setup(setup) is setup and background.window is None
    assert setup.events.closing.handlers == [] and not background.native_ready, "no window policy"
    assert isinstance(app.delegate(), NSApp.Pywebview)
    fire(setup, "before_show")
    delegate = app.delegate()
    assert type(delegate).__name__ == "OuroborosAppDelegate" and not background.native_ready
    assert not background.owner_exit.is_set(), "installing the hook is no Quit"
    assert delegate.applicationShouldTerminate_(app) == 2, "NSTerminateLater: not YES (exit first), not Cancel"
    assert background.app_quit.is_set() and background.quit.is_set() and background.owner_exit.is_set()
    wait_for(lambda: background.events == ["close body"])
    main = Window()
    background.attach(main)
    fire(main, "before_show")
    assert background.native_ready and type(app.delegate()).__name__ == "OuroborosAppDelegate"


def test_a_dock_click_over_a_setup_window_keeps_appkits_own_reopen(make, monkeypatch):
    """Before the main window ``show_window`` only keeps the request, so a minimized Git, onboarding or Startup Failed
    window comes back by AppKit's own reopen (YES), and nothing is kept for later; once the main window exists the
    launcher opens it (NO), as before."""
    app = NSApp()
    mac = appkit_doubles(monkeypatch, app)
    monkeypatch.setattr(lb, "indicator_class", lambda: mac.MacStatusItem)
    background = lb.Background(lambda: None, lambda: 1, threading.Event())
    fire(background.attach_setup(Window()), "before_show")
    delegate = app.delegate()
    assert delegate.applicationShouldHandleReopen_hasVisibleWindows_(app, False) is True
    assert not background._open_pending, "no open kept for a main window the Dock click never asked for"
    opened = []
    monkeypatch.setattr(background, "show_window", lambda: opened.append(True))
    background.attach(Window())
    assert delegate.applicationShouldHandleReopen_hasVisibleWindows_(app, False) is False and opened == [True]


@pytest.mark.parametrize("pending,panic", [(True, False), (False, False), (True, True)])
def test_a_startup_close_answers_a_pending_app_terminate_by_its_exit_before_any_window_closes(monkeypatch, make,
                                                                                               pending, panic):
    """``end_setup``: AppKit waits on ``NSTerminateLater``, so the process's exit (lock first) is the answer, and no
    window is destroyed before it (pywebview's last close calls ``app.stop_`` and ``abortModal``). Without a pending
    terminate the windows close and main returns; an accepted Panic owns the exit and is not waited for."""
    events = []
    monkeypatch.setattr(lb.os, "_exit", lambda code: events.append(("exit", code)))
    monkeypatch.setattr(lb, "indicator_class", lambda: None)
    background = lb.Background(lambda: None, lambda: 1, threading.Event())
    if pending:
        background.app_quit.set()
    if panic:
        background.panic.set()
    windows = [SimpleNamespace(destroy=lambda: events.append("destroy"))]
    background.end_setup(lambda: events.append("lock released"), windows)
    expected = {(True, False): ["lock released", ("exit", 0), "destroy"],  # the exit never returns natively
                (False, False): ["destroy"], (True, True): ["lock released", "destroy"]}[(pending, panic)]
    assert events == expected


@pytest.mark.parametrize("intent,answered,other,expected", [
    ("automatic", True, OTHER, []),  # a sign-in start of a second copy stays quiet, another copy too
    ("owner", True, "", ["activate"]),  # a manual one shows the running window
    ("owner", False, "", ["activate", "notice window"]),  # nobody answered: the old notice
])
def test_second_launch_shows_the_running_window_only_when_manual(monkeypatch, caplog, intent, answered, other, expected):
    import launcher

    calls = []
    fake_webview = types.ModuleType("webview")
    fake_webview.create_window = lambda *args, **kwargs: calls.append(
        "notice window" + (f": {OTHER}" if OTHER in kwargs.get("html", "") else ""))
    fake_webview.start = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "webview", fake_webview)
    monkeypatch.setattr(launcher, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher, "_detect_headless", lambda: None)
    monkeypatch.setattr(launcher, "_headless", False)
    monkeypatch.setattr(launcher, "_external_ui", False)
    monkeypatch.setattr(launcher, "acquire_pid_lock", lambda: False)
    monkeypatch.setattr(launcher, "activate_running_instance",
                        lambda lock: calls.append("activate") or answered)
    monkeypatch.setattr(launcher, "other_copy_line", lambda *_args: other)
    launcher.main(["--launch-intent", intent])
    assert calls == expected
    assert "Another instance already running." in caplog.text


def test_a_losing_launcher_leaves_the_holders_pid_readable(tmp_path):
    """A manual second launch signals the PID in the lock file, so the loser must not erase it."""
    lock = tmp_path / "ouroboros.pid"
    assert platform_layer.pid_lock_acquire(str(lock))
    try:
        assert lock.read_text(encoding="utf-8") == str(os.getpid())
        loser = subprocess.run(
            [sys.executable, "-c", "import sys; from ouroboros import platform_layer as p; "
             "sys.exit(0 if p.pid_lock_acquire(sys.argv[1]) else 7)", str(lock)],
            capture_output=True, text=True, timeout=60, cwd=str(os.getcwd()),
            env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [os.getcwd(), os.environ.get("PYTHONPATH")]))},
        )
        assert loser.returncode == 7, loser.stderr
        assert lock.read_text(encoding="utf-8") == str(os.getpid())
    finally:
        platform_layer.pid_lock_release(str(lock))
    assert not lock.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal path")
def test_a_second_launch_signals_sigurg_which_an_older_launcher_survives(tmp_path):
    lock = tmp_path / "ouroboros.pid"
    lock.write_text("not a pid", encoding="utf-8")
    assert not lb.activate_running_instance(lock)
    lock.write_text(str(os.getpid()), encoding="utf-8")
    assert not lb.activate_running_instance(lock), "never signal itself"
    old = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])  # no SIGURG handler
    try:
        time.sleep(0.3)
        lock.write_text(str(old.pid), encoding="utf-8")
        assert lb.activate_running_instance(lock)
        time.sleep(0.3)
        assert old.poll() is None, "the default disposition ignores SIGURG"
    finally:
        old.kill()
        old.wait(timeout=10)


def test_an_open_request_before_the_window_exists_is_kept_and_cancels_the_quiet_start(settings, monkeypatch):
    """A manual second launch while the first copy still boots (review r1): kept, never dropped."""
    monkeypatch.setattr(lb, "indicator_class", lambda: FakeIndicator)
    choose(settings, "true")
    background = lb.Background(lambda: None, lambda: 1, threading.Event())
    background.show_window()  # the listener's call during bootstrap: there is no window yet
    assert background.start_hidden("automatic") is False, "the owner asked for the window"
    window = Window()
    background.attach(window)
    fire(window, "before_show")
    assert window.calls == []
    fire(window, "shown")
    assert window.calls == ["show"] and not background.indicator.hidden
    background.show_window()  # once shown, a request acts at once
    assert window.calls == ["show", "show"]

    background = lb.Background(lambda: None, lambda: 1, threading.Event())
    assert background.start_hidden("automatic") is True  # no request yet: a quiet start
    window = Window()
    background.attach(window)
    fire(window, "before_show")
    background.show_window()  # lands after that decision, before pywebview showed the window
    assert window.calls == []
    fire(window, "shown")
    assert window.calls == ["show"] and not background.indicator.hidden


@pytest.mark.parametrize("macos", [True, False], ids=["macos", "windows and linux"])
def test_an_open_from_another_thread_is_one_main_thread_turn_on_macos_only(settings, monkeypatch, macos):
    """The boot's kept request still latches synchronously (it cancels the quiet start). On macOS a request from another
    thread (pywebview's ``shown`` replaying the kept one, a notification click) opens in a main-thread turn, where every
    close is decided and hidden; the main thread's own requests, and every request elsewhere, open at once."""
    turns = []
    tools = types.ModuleType("PyObjCTools")
    tools.AppHelper = SimpleNamespace(callAfter=lambda fn, *args: turns.append((fn, args)))
    monkeypatch.setitem(sys.modules, "PyObjCTools", tools)
    monkeypatch.setattr(lb, "_MACOS", macos, raising=False)
    monkeypatch.setattr(lb, "indicator_class", lambda: FakeIndicator)
    choose(settings, "true")
    background = lb.Background(lambda: None, lambda: 1, threading.Event())

    def elsewhere(act):
        worker = threading.Thread(target=act)
        worker.start()
        worker.join(5)

    def main_turns():
        while turns:
            fn, args = turns.pop(0)
            fn(*args)

    elsewhere(background.show_window)  # the SIGURG/kernel-event listener during the boot: no window yet
    assert background.start_hidden("automatic") is False and turns == []
    window = Window()
    background.attach(window)
    fire(window, "before_show")
    elsewhere(lambda: fire(window, "shown"))  # pywebview's event thread replays the kept request
    assert window.calls == ([] if macos else ["show"]) and len(turns) == int(macos)
    main_turns()
    assert window.calls == ["show"] and not background.indicator.hidden
    elsewhere(background.show_window)  # a notification click's thread
    main_turns()
    background.show_window()  # the main thread: the menu's Open, the Dock, a second launch on macOS
    assert window.calls == ["show"] * 3 and turns == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal; Windows uses its kernel event")
def test_a_real_sigurg_during_the_boot_opens_the_window_once_it_exists(settings, monkeypatch, tmp_path):
    """The signal.signal branch (Linux) on any POSIX host; macOS's MachSignals queues the
    same signal until the run loop starts, after the window exists (MAC_PROBE addendum)."""
    monkeypatch.setattr(lb, "indicator_class", lambda: FakeIndicator)
    monkeypatch.setattr(lb, "sys", SimpleNamespace(platform="linux"))
    choose(settings, "true")
    previous = signal.getsignal(signal.SIGURG)
    try:
        background = lb.Background(lambda: None, lambda: 1, threading.Event()).listen(tmp_path / "ouroboros.pid")
        signal.raise_signal(signal.SIGURG)  # a second launch while bootstrap and the server start run
        assert background.start_hidden("automatic") is False
        window = Window()
        background.attach(window)
        fire(window, "before_show")
        fire(window, "shown")
        assert window.calls == ["show"]
        signal.raise_signal(signal.SIGURG)
        assert window.calls == ["show", "show"]
    finally:
        signal.signal(signal.SIGURG, previous)


@pytest.mark.parametrize("headless", [False, True])
def test_the_launcher_listens_for_a_second_launch_before_its_long_boot(monkeypatch, headless):
    import launcher

    class Boot(Exception):
        pass

    order = []

    class Recorder:
        def __init__(self, exit_launcher, read_port, shutdown_event, **kwargs):
            order.append("background")

        def listen(self, lock_path):
            order.append(("listen", lock_path))
            return self

    def check_git():
        order.append("boot")
        raise Boot

    monkeypatch.setitem(sys.modules, "webview", types.ModuleType("webview"))
    monkeypatch.setattr(launcher, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher, "_detect_headless", lambda: None)
    monkeypatch.setattr(launcher, "_headless", headless)
    monkeypatch.setattr(launcher, "_external_ui", False)
    monkeypatch.setattr(launcher, "acquire_pid_lock", lambda: True)
    monkeypatch.setattr(launcher, "release_pid_lock", lambda: None)  # atexit keeps this stand-in
    monkeypatch.setattr(launcher, "automatic_launch_allowed", lambda *args: True)
    monkeypatch.setattr(launcher, "Background", Recorder)
    monkeypatch.setattr(launcher, "check_git", check_git)
    with pytest.raises(Boot):
        launcher.main(["--launch-intent", "automatic"])
    assert order == (["boot"] if headless else ["background", ("listen", launcher.PID_FILE), "boot"])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows kernel event contract")
def test_real_windows_kernel_event_is_shared_by_same_install(tmp_path):
    from ouroboros import launcher_tray

    kernel = launcher_tray._kernel()
    name = launcher_tray._event_name(tmp_path / "ouroboros.pid")
    handle = kernel.CreateEventW(None, False, False, name)
    assert handle
    try:
        assert launcher_tray.activate_existing_tray(tmp_path / "ouroboros.pid", timeout=0)
        assert kernel.WaitForSingleObject(handle, 0) == 0
        assert kernel.WaitForSingleObject(handle, 0) == 258  # auto-reset, no stale request
    finally:
        kernel.CloseHandle(handle)


class FullScreenChrome:
    """``WindowChrome`` of a window in full screen: it takes every close and keeps ``later`` until DidExit."""

    def __init__(self):
        self.later, self.calls, self.hiding = [], [], False

    def hide_when_windowed(self, later):
        self.calls.append("close")
        self.later.append(later)
        self.hiding = True
        return False

    def keep(self):
        self.calls.append("keep")
        self.hiding = False

    def zoom_changed(self):
        pass


def test_a_close_in_full_screen_keeps_the_window_until_did_exit_then_hides_behind_the_icon(settings, monkeypatch, make):
    """macOS (#3134): the close is taken, nothing hides and nothing counts as hidden until the window is out of full
    screen; then it hides once, behind the live icon."""
    choose(settings, "true")
    background, window = make()
    background.chrome = chrome = FullScreenChrome()
    assert close(background, window) is False and background.events == []
    assert window.calls == [] and not background.indicator.hidden and chrome.calls == ["close"]
    chrome.later[0]()  # DidExit, on the main thread
    assert window.calls == ["hide"] and background.indicator.hidden


@pytest.mark.parametrize("meanwhile", ["the icon went away", "a quit", "a panic"])
def test_a_close_waiting_for_did_exit_never_hides_without_a_live_icon_or_during_a_quit(settings, monkeypatch, make,
                                                                                      meanwhile):
    choose(settings, "true")
    background, window = make()
    background.chrome = chrome = FullScreenChrome()
    close(background, window)
    if meanwhile == "the icon went away":
        background.indicator.stop()
    else:
        background.shutdown.set()
        background.quit.set()
    chrome.later[0]()
    assert "hide" not in window.calls and not background.indicator.hidden


def test_a_quit_from_full_screen_exits_as_before_and_waits_for_nothing(settings, monkeypatch, make):
    """Cmd+Q and Dock Quit mark the quit before pywebview's ``closing``: the closer runs, the chrome is never asked."""
    choose(settings, "true")
    background, window = make()
    background.chrome = chrome = FullScreenChrome()
    background.quit.set()  # applicationShouldTerminate_
    assert close(background, window) is False
    wait_for(lambda: background.events == ["exit"])
    assert chrome.calls == [] and window.calls == []


def test_the_first_close_in_full_screen_asks_then_waits_for_did_exit(settings, monkeypatch, make):
    """The consent path (``_ask`` on its own thread) hides through the same wait as a later close."""
    background, window = make(answer=True)
    background.chrome = chrome = FullScreenChrome()
    assert close(background, window) is False
    wait_for(lambda: chrome.later)
    assert stored(settings) == "true" and "hide" not in window.calls and not background.indicator.hidden
    chrome.later[0]()
    assert "hide" in window.calls and background.indicator.hidden and background.events == []


def test_every_way_of_opening_the_window_drops_a_waiting_close_first(settings, monkeypatch, make):
    """The icon's Open, the Dock, a banner click and a second launch all reach ``show_window``: the chrome is told
    to keep the window before it is shown."""
    choose(settings, "true")
    background, window = make()
    background.chrome = chrome = FullScreenChrome()
    close(background, window)
    shown_at = []
    window.show = lambda: shown_at.append(list(chrome.calls))
    background.show_window()
    background.open_notification("")
    assert shown_at == [["close", "keep"], ["close", "keep", "keep"]]


def test_an_alert_while_the_close_leaves_full_screen_cues_the_dock_and_raises_nothing(settings, monkeypatch, make):
    """Carbon's case 4: the closing window is still on screen (``indicator.hidden`` is False) until DidExit; an alert
    then takes the background path (the icon's cue) and cancels nothing. Only an open makes it visible again."""
    cues = []
    monkeypatch.setattr(lb, "request_native_attention",
                        lambda show, sound=True: cues.append((show, sound)) or {"ok": True, "sound_played": sound})
    choose(settings, "true")
    background, window = make()
    background.chrome = chrome = FullScreenChrome()
    close(background, window)
    assert not background.indicator.hidden and chrome.hiding
    result = background.attention(True, "Task finished", "Report ready", False)
    assert result["status"] == "background" and ("banner", "Task finished", "Report ready") in background.events
    assert cues == [(None, False)] and window.calls == [] and chrome.calls == ["close"], "nothing raised or kept"
    chrome.later[0]()  # DidExit
    assert window.calls == ["hide"] and background.indicator.hidden
    background.show_window()
    cues.clear()
    background.attention(True)
    assert cues == [(window.show, True)], "opened again: the visible window's cue"


def _around_the_hide(window, act, when):
    """``act`` on another thread just before (or after) the deferred hide is queued; pywebview queues hide and
    show as main-thread turns in call order, so ``window.calls`` is the order the window sees them."""
    hide = window.hide

    def other_thread():
        worker = threading.Thread(target=act)
        worker.start()
        worker.join(5)

    def racing_hide():
        if when == "before the hide":
            other_thread()
        hide()
        if when == "after the hide":
            other_thread()

    window.hide = racing_hide


@pytest.mark.parametrize("when", ["before the hide", "after the hide"])
@pytest.mark.parametrize("meanwhile", ["an open", "the icon went away", "a quit"])
def test_an_open_or_a_lost_icon_around_the_deferred_hide_never_strands_the_window(settings, make, meanwhile, when):
    """Carbon's case 2: ``_hide_later`` commits ``hidden`` and then queues the hide. An open or the icon's loss in
    between queued its show first; the window is shown once more after the hide. A quit never reopens it."""
    choose(settings, "true")
    background, window = make()
    background.chrome = chrome = FullScreenChrome()
    close(background, window)
    act = {"an open": background.show_window, "the icon went away": background.indicator._stopped,
           "a quit": background.request_quit}[meanwhile]
    _around_the_hide(window, act, when)
    chrome.later[0]()  # DidExit, on the main thread
    seen = [call for call in window.calls if call in ("hide", "show")]
    if meanwhile == "a quit":
        assert seen == ["hide"], "a dying shell is never shown again"
        return
    assert seen[-1] == "show" and not background.indicator.hidden
    assert background.indicator.ready.is_set() is (meanwhile == "an open")


@pytest.mark.parametrize("when", ["before the hide", "after the hide"])
def test_turning_background_off_around_the_deferred_hide_keeps_the_icon_for_the_hidden_window(settings, make, when):
    choose(settings, "true")
    background, window = make()
    background.chrome = chrome = FullScreenChrome()
    close(background, window)
    _around_the_hide(window, background.indicator.stop_if_visible, when)
    chrome.later[0]()
    assert window.calls == ["hide"] and background.indicator.hidden and background.indicator.ready.is_set()


def test_the_poll_turning_background_off_never_races_a_hide_past_its_icon(settings, make):
    """The status poll reads the window visible, then the close commits and hides: the icon it then removes would
    have been the hidden window's only way back. The visible-check and the icon's removal are one step."""
    class Racing(FakeIndicator):
        race = None

        @property
        def hidden(self):
            value, race, self.race = self._hidden, self.race, None
            if race is not None:
                race()  # the close commits right after the poll looked
            return value

    class OneTick(threading.Event):
        def wait(self, timeout=None):
            return True

    choose(settings, "true")
    background, window = make(indicator=Racing)
    background.chrome = chrome = FullScreenChrome()
    close(background, window)
    background.shutdown.set()
    background._poller.join(timeout=5)
    background.shutdown = OneTick()
    choose(settings, "false")
    background.indicator.race = chrome.later[0]
    background._poll()
    if background.indicator.race is not None:  # the poll no longer reads the property: the close comes after it
        chrome.later[0]()
    stranded = "hide" in window.calls and not background.indicator.ready.is_set()
    assert not stranded and background.indicator.hidden is ("hide" in window.calls)


def test_only_owner_gestures_mark_an_owner_exit(settings, monkeypatch, make):
    """Quit's engine stop reads ``owner_exit``: a lost indicator, an unshowable window, an unshowable question and a
    hide that failed after the owner chose to keep running exit without it; the owner's own close or Quit marks it."""
    calls = []

    def recorded(background):
        background.exit_launcher = lambda *, owner=True: calls.append(owner) or False
        return background

    background, window = make()
    recorded(background)
    window.show = lambda: (_ for _ in ()).throw(RuntimeError("no window"))
    background.indicator._hidden = True
    background.indicator._show_or_exit(window)  # the indicator is gone and the window cannot come back
    background.indicator._hidden, background.window = True, None
    background.indicator._stopped()  # the indicator went away with no window at all
    background, window = make(answer=None)
    recorded(background)
    background.indicator.confirm = lambda *a: (_ for _ in ()).throw(RuntimeError("no dialog"))
    background._asking.acquire()
    background._ask()  # the background question could not be shown: the owner's answer is unknown
    choose(settings, "")
    background, window = make()
    recorded(background)
    background.indicator.confirm = lambda *a: True
    monkeypatch.setattr(background.indicator, "hide_on_close", lambda window: False)
    background._asking.acquire()
    background._ask()  # the owner chose to keep running and the hide failed
    assert calls == [False, False, False, False]
    background, window = make()
    recorded(background)
    background.indicator.confirm = lambda *a: False
    background._asking.acquire()
    background._ask()  # the owner declined background: closing quits
    background.request_quit()
    assert calls[4:] == [True, True]


def test_an_owner_exit_marks_the_launchers_quit_before_the_body_runs(make):
    background, window = make()
    shared = threading.Event()
    background.owner_exit = shared
    background._close = lambda: background.events.append(("body", shared.is_set()))
    background.exit_launcher()
    wait_for(lambda: background.events)
    assert background.events == [("body", True)]


def test_a_saved_keep_running_choice_whose_indicator_or_hide_fails_exits_without_an_owner_quit(
        settings, monkeypatch, make):
    """The saved "keep running" answer means the owner's close is no Quit: a missing icon or a failed hide still
    exits (never a hidden window without a way back) but leaves ``owner_exit`` unset, so the engine is kept. A
    saved "quit on close" and the explicit Quit stay owner exits."""
    class NoIcon(FakeIndicator):
        comes_up = False

    choose(settings, "true")
    background, window = make(indicator=NoIcon)
    close(background, window)  # the indicator never came up
    wait_for(lambda: background.events == ["exit"])
    assert background.shutdown.is_set() and not background.owner_exit.is_set() and window.calls == []
    background.request_quit()  # the owner's explicit Quit afterwards still marks the engine stop
    assert background.owner_exit.is_set()

    background, window = make()
    window.hide = lambda: (_ for _ in ()).throw(RuntimeError("hide failed"))
    close(background, window)  # the icon is up, the hide itself fails
    wait_for(lambda: background.events == ["exit"])
    assert not background.owner_exit.is_set() and not background.indicator.hidden

    choose(settings, "false")
    background, window = make()
    close(background, window)  # the saved answer is "quit on close": the owner's close is Quit
    wait_for(lambda: background.events == ["exit"])
    assert background.owner_exit.is_set()


def test_desktop_panic_consciousness_confirm_uses_one_native_dialog_and_private_pipe(monkeypatch):
    """C01 Stage 1: ``request_panic_consciousness_start`` reads the passive preview, shows ONE native confirmation
    dialog with the host's lines, writes ``panic_start <basis>`` to the launcher's private stdin pipe, and reports
    submission separately from server confirmation. Cancelling or an unreadable basis sends nothing."""
    import io

    basis = "abcdef0123456789abcdef0123456789"
    preview_lines = [
        "Ouroboros will also wake between your messages.",
        "Panic turned consciousness off.",
        "Nothing starts right now: 2 tasks stopped by Panic stay stopped at this press.",
    ]
    requests_seen = []
    pipe_lines = []
    dialogs = []

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_urlopen(url, timeout=0):
        requests_seen.append(url)
        return FakeResp(json.dumps({
            "to": "on", "lines": preview_lines, "places": [],
            "after_panic": {"why": "panic", "choice": True, "held": 2, "basis": basis},
        }).encode("utf-8"))

    monkeypatch.setattr(lb, "open_url", fake_urlopen)

    # Cancel in the native dialog: safe cancellation, no pipe write.
    res_cancel = lb.request_panic_consciousness_start(
        8765, lambda title, msg: dialogs.append((title, msg)) or False, lambda raw: pipe_lines.append(raw) or True)
    assert res_cancel == {"submitted": False, "cancelled": True}
    assert dialogs == [("Turn on consciousness?", "\n\n".join(preview_lines))]
    assert pipe_lines == [] and requests_seen == ["http://127.0.0.1:8765/api/consciousness?switch=on"]

    # Confirm in the native dialog: writes ``panic_start <basis>`` to the private pipe only; no POST /api/command.
    dialogs.clear()
    requests_seen.clear()
    res_sent = lb.request_panic_consciousness_start(
        8765, lambda title, msg: dialogs.append((title, msg)) or True, lambda raw: pipe_lines.append(raw) or True)
    assert res_sent == {"submitted": True, "confirmed": False}
    assert len(dialogs) == 1 and pipe_lines == [f"panic_start {basis}\n".encode("ascii")]
    assert requests_seen == ["http://127.0.0.1:8765/api/consciousness?switch=on"]

    # Already-on consciousness with remaining Panic-stopped tasks (``why == "held"``): same native dialog + private pipe.
    held_lines = [
        "Consciousness is already on; tasks stopped by Panic still wait for your decision in this run.",
        "Nothing starts right now: 1 task stopped by Panic stays stopped at this press.",
    ]
    dialogs.clear()
    pipe_lines.clear()
    monkeypatch.setattr(lb, "open_url", lambda *_a, **_kw: FakeResp(json.dumps({
        "to": "on", "lines": held_lines, "places": [],
        "after_panic": {"why": "held", "choice": True, "held": 1, "basis": basis},
    }).encode("utf-8")))
    res_held = lb.request_panic_consciousness_start(
        8765, lambda title, msg: dialogs.append((title, msg)) or True, lambda raw: pipe_lines.append(raw) or True)
    assert res_held == {"submitted": True, "confirmed": False}
    assert dialogs == [("Allow wakes to resume Panic-stopped tasks?", "\n\n".join(held_lines))]
    assert pipe_lines == [f"panic_start {basis}\n".encode("ascii")]

    # Pipe unavailable: reports submission failure without claiming anything turned on.
    res_pipe_down = lb.request_panic_consciousness_start(8765, lambda *_a: True, lambda _raw: False)
    assert res_pipe_down["submitted"] is False and "error" in res_pipe_down

    # Unreadable basis or ordinary (non-Panic) preview: refuses before opening any dialog or writing to the pipe.
    for payload, expected_key in (
        ({"to": "on", "lines": preview_lines, "places": []}, "reason"),
        ({"to": "on", "lines": preview_lines, "places": [],
          "after_panic": {"why": "unknown", "choice": False, "held": None, "basis": ""}}, "error"),
    ):
        dialogs.clear()
        pipe_lines.clear()
        monkeypatch.setattr(lb, "open_url",
                            lambda *_a, _p=payload, **_kw: FakeResp(json.dumps(_p).encode("utf-8")))
        ans = lb.request_panic_consciousness_start(
            8765, lambda title, msg: dialogs.append((title, msg)) or True, lambda raw: pipe_lines.append(raw) or True)
        assert ans["submitted"] is False and expected_key in ans and dialogs == [] and pipe_lines == []


def test_consume_launcher_pipe_forwards_panic_start_and_stops_immediately_on_quit():
    """``_consume_launcher_pipe`` forwards ``panic_start <basis>`` lines to its recording callback while returning
    ``launcher_quit`` immediately on ``quit\\n`` and ``launcher_gone`` on EOF."""
    import io
    from ouroboros.server_process import _consume_launcher_pipe

    basis = "2" * 32
    seen = []
    stream = io.BytesIO((b"x" * 300) + b"\n" + f"panic_start {basis}\n".encode("ascii") + b"quit\n")
    assert _consume_launcher_pipe(stream, seen.append) == "launcher_quit"
    assert seen == [basis]
    assert _consume_launcher_pipe(io.BytesIO(b""), seen.append) == "launcher_gone"
