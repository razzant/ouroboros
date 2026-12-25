"""The launcher's readiness wait has no clock: a live server is waited for while it lives, and a
server that exits before it served fails the start at once. Health from another generation or PID
stays rejected (tests/test_launcher_generation_custody.py)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest



class _Clock:
    """A fake ``time`` whose every read advances by ``step`` seconds; ``sleep`` advances too."""

    def __init__(self, step: float):
        self.now, self.step, self.sleeps = 1_000.0, step, 0

    def time(self):
        self.now += self.step
        return self.now

    def monotonic(self):
        return self.time()

    def sleep(self, _seconds):
        self.sleeps += 1
        self.now += self.step


@pytest.fixture
def launcher(monkeypatch):
    import launcher

    monkeypatch.setattr(launcher, "_generation_at", None)
    monkeypatch.setattr(launcher, "_agent_exit_before_ready", threading.Event())
    return launcher


def test_the_ui_wait_outlives_any_deadline_while_the_generation_lives(launcher, monkeypatch):
    """Both directions: no failure after the clock passed 60 and 120 simulated seconds while the
    child lives, then success the moment the lifecycle thread proves the port. A fixed deadline
    (the retired ``time.time() + 60``) would return False here."""
    clock = _Clock(step=10.0)
    monkeypatch.setattr(launcher, "time", clock)
    alive = SimpleNamespace(is_alive=lambda: True)

    advance = clock.sleep

    def sleep(seconds):
        advance(seconds)
        if clock.sleeps == 20:  # 200 simulated seconds into the boot the generation proves its port
            launcher._generation_at = ("127.0.0.1", 9876)

    clock.sleep = sleep
    assert launcher._await_server_ready(1, None, alive) == (True, ("127.0.0.1", 9876))
    assert clock.now - 1_000.0 > 120, "the simulated wait passed every former deadline"


def test_the_ui_wait_fails_at_once_when_the_child_exits_before_it_served(launcher, monkeypatch):
    clock = _Clock(step=0.0)
    monkeypatch.setattr(launcher, "time", clock)
    alive = SimpleNamespace(is_alive=lambda: True)
    launcher._agent_exit_before_ready.set()
    assert launcher._await_server_ready(1, None, alive) == (False, None)
    assert clock.sleeps == 0, "no polling after the exit: the failure is immediate"


@pytest.mark.parametrize("ending", ["serving", "fuse", "abort"])
def test_setup_handoff_waits_past_a_retired_listener_and_failed_retry(launcher, monkeypatch, ending):
    """The old process can outlive its listener; a failed retry is not the lifecycle's terminal outcome."""
    shutdown, lifecycle = threading.Event(), SimpleNamespace(is_alive=lambda: True)
    old, new = (SimpleNamespace(poll=lambda: None) for _ in range(2))
    retired, serving = {"port": 8124}, {"port": 8125}
    reads, steps = [], []
    for name, value in {"_shutdown_event": shutdown, "_agent_proc": old, "_generation_at": ("127.0.0.1", 8124),
                        "_generation_binding": (old, retired), "_agent_stopping": None, "_agent_start": None,
                        "binding_is_current": lambda _root, binding: reads.append(binding) or binding is serving}.items():
        monkeypatch.setattr(launcher, name, value)

    def advance(delay):
        steps.append(delay)
        if len(steps) == 1:
            launcher._generation_at = None
            launcher._agent_exit_before_ready.set()
        elif ending == "abort":
            shutdown.set()
        elif ending == "fuse":
            lifecycle.is_alive = lambda: False
        else:
            launcher._agent_proc, launcher._generation_at = new, ("127.0.0.1", 8125)
            launcher._generation_binding = (new, serving)

    monkeypatch.setattr(launcher, "time", SimpleNamespace(sleep=advance))
    observed = launcher._await_server_ready(1, shutdown, lifecycle, after_setup=True)
    assert steps == [0.1, 0.1]
    assert observed == ((True, ("127.0.0.1", 8125)) if ending == "serving" else (False, None))
    assert reads == ([retired, serving] if ending == "serving" else [retired])


def test_generation_publication_retains_a_proven_binding_but_not_a_legacy_port_file(launcher, monkeypatch):
    from ouroboros import server_process

    child = SimpleNamespace(pid=42, poll=lambda: None)
    exact = {"pid": 42, "port": 8124, "fingerprint": {"start_time": "current"}}
    monkeypatch.setattr(launcher, "_generation_binding", None)
    monkeypatch.setattr(server_process, "service_binding_is_live", lambda row: row is exact)
    monkeypatch.setattr(server_process, "read_service_bindings", lambda _root: {"main": exact})
    monkeypatch.setattr(launcher, "_read_port_file", lambda **kw: 8123)
    assert launcher._await_generation_endpoint(child, port_file_cleared=True) == 8124
    assert launcher._generation_binding == (child, exact)

    monkeypatch.setattr(server_process, "read_service_bindings", lambda _root: {})
    assert launcher._await_generation_endpoint(child, port_file_cleared=True) == 8123
    assert launcher._generation_binding is None


def test_port_published_during_the_wait_retains_its_binding(monkeypatch):
    """The server publishes the binding just before the port. Keep it to detect listener retirement."""
    from ouroboros import server_process
    from ouroboros.launcher_readiness import wait_for_generation_endpoint

    child = SimpleNamespace(pid=42, poll=lambda: None)
    exact = {"pid": 42, "port": 8124, "fingerprint": {"start_time": "current"}}
    bindings = {}
    monkeypatch.setattr(server_process, "read_service_bindings", lambda _root: dict(bindings))
    monkeypatch.setattr(server_process, "service_binding_is_live", lambda row: row is exact)

    def port_after_binding():
        bindings["main"] = exact
        return 8124

    assert wait_for_generation_endpoint("root", child, port_after_binding, None, sleep=pytest.fail) == (8124, exact)


def test_the_lifecycle_loop_marks_an_exit_before_readiness_but_not_a_restart_or_a_proven_one(launcher, monkeypatch):
    """The event behind the immediate failure: set by a crash before the port was proven; never by
    an exit-42 restart, a launcher-requested recycle or a crash of a generation that already served."""
    import launcher as mod

    def run_generation(exit_code, *, proved, restart_requested=False):
        mod._agent_exit_before_ready.clear()
        mod._generation_at = ("127.0.0.1", 9876) if proved else None
        mod._agent_restart_requested.clear()
        if restart_requested:
            mod._agent_restart_requested.set()
        # The exact bookkeeping of agent_lifecycle_loop after proc.wait().
        proved_now = mod._generation_at is not None
        mod._generation_at = None
        if not proved_now and exit_code not in (mod.RESTART_EXIT_CODE, mod.PANIC_EXIT_CODE) and not mod._agent_restart_requested.is_set():
            mod._agent_exit_before_ready.set()
        mod._agent_restart_requested.clear()
        return mod._agent_exit_before_ready.is_set()

    source = open(mod.__file__, encoding="utf-8").read()
    assert "if not proved and exit_code not in (RESTART_EXIT_CODE, PANIC_EXIT_CODE) and not _agent_restart_requested.is_set():" in source
    assert run_generation(1, proved=False) is True
    assert run_generation(mod.RESTART_EXIT_CODE, proved=False) is False
    assert run_generation(1, proved=False, restart_requested=True) is False
    assert run_generation(1, proved=True) is False


def test_the_health_probe_waits_while_the_child_lives_and_ends_on_its_exit(launcher, monkeypatch):
    from ouroboros import launcher_readiness

    clock = _Clock(step=10.0)
    monkeypatch.setattr(launcher_readiness, "time", clock)  # the probe's own clock module
    probes = []

    body = b'{"status": "ok", "boot": {"phase": "serving", "dialogue_ready": false, "tasks_ready": false}}'

    def connection(host, port, timeout=None):
        probes.append(timeout)
        if len(probes) < 15:  # 150 simulated seconds of refused connections: the boot is long
            return SimpleNamespace(request=lambda *a: (_ for _ in ()).throw(ConnectionRefusedError(host)), close=lambda: None)
        return SimpleNamespace(request=lambda *a: None, close=lambda: None,
                               getresponse=lambda: SimpleNamespace(status=200, read=lambda: body))

    monkeypatch.setattr(launcher_readiness, "HTTPConnection", connection)
    child = SimpleNamespace(poll=lambda: None)
    assert launcher._wait_for_server(1, proc=child) is True
    assert len(probes) == 15 and set(probes) == {2}, "the per-probe HTTP timeout is the only clock, a transport bound"
    assert clock.now - 1_000.0 > 120

    probes.clear()
    exits = iter([None, None, 3])
    dead_soon = SimpleNamespace(poll=lambda: next(exits))
    assert launcher._wait_for_server(1, proc=dead_soon) is False
    assert len(probes) == 2, "the probe ends with the child's exit, not with a deadline"
