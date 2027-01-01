"""START reuses the handshake that proved the daemon live; a silent listener is waited for within the
caller's own allowance, never respawned; no phase of the start (probe, startup wait, admission) outlives it."""
import http.server
import json
import os
import pathlib
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import claudexor_daemon as owned
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.model_wait import execution_deadline_scope, monotonic_now



def _point_owned_home(monkeypatch, config_dir: pathlib.Path, data_dir: pathlib.Path) -> None:
    monkeypatch.setattr(owned, "owned_config_dir", lambda: config_dir)
    monkeypatch.setattr(owned, "owned_descriptor_path", lambda: config_dir / "daemon" / "control-api.json")
    monkeypatch.setattr(owned, "owned_daemon_provisioned",
                        lambda: (config_dir / "daemon" / "control-api.json").is_file())
    import ouroboros.config as config_mod
    monkeypatch.setattr(config_mod, "DATA_DIR", data_dir)


def _daemon(token: str, *, silent_for: int, silence_sec: float = 30.0, serving_mode: str = "normal"):
    """A daemon that accepts the socket but answers nothing for its first ``silent_for`` handshakes:
    each holds the socket for ``silence_sec`` (or until ``hold`` is set), then drops it unanswered."""
    state = {"handshakes": 0, "silent_for": silent_for, "hold": threading.Event()}

    class _Daemon(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.headers.get("Authorization") != f"Bearer {token}":
                self._send(401, {})
                return
            if self.path != "/v2/handshake":
                self._send(200, {})
                return
            state["handshakes"] += 1
            if state["handshakes"] <= state["silent_for"]:
                state["hold"].wait(silence_sec)  # an accepted socket with no answer: a busy loop, not an absent daemon
                self.close_connection = True
                return
            self._send(200, {"compatible": True, "protocolMajor": 3, "servingMode": serving_mode,
                             "engine": {"version": "9.9.9", "sha": "live"}})

        def do_GET(self):
            self._send(200, {})

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Daemon)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, state


def _manager(monkeypatch, tmp_path, server, token, *, silent_wait: float, startup_pids=None):
    data_dir = tmp_path / "data"
    config_dir = data_dir / "claudexor"
    _point_owned_home(monkeypatch, config_dir, data_dir)
    daemon_dir = config_dir / "daemon"
    daemon_dir.mkdir(parents=True)
    (daemon_dir / "token").write_text(token, encoding="utf-8")
    (daemon_dir / "control-api.json").write_text(json.dumps({
        "host": "127.0.0.1", "port": server.server_address[1], "tokenPath": str(daemon_dir / "token")}),
        encoding="utf-8")
    monkeypatch.setattr(owned, "_SPAWN_WAIT_SEC", silent_wait)
    monkeypatch.setattr(owned, "_SPAWN_POLL_SEC", 0.05)
    monkeypatch.setattr(owned, "_ADMISSION_POLL_SEC", 0.05)
    manager = owned.OwnedClaudexorDaemon()
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: manager)
    monkeypatch.setattr(owned, "verify_owned_home", lambda **_kw: "")
    monkeypatch.setattr(owned, "_write_ownership_marker", lambda: None)
    monkeypatch.setattr(manager, "_startup_pids", startup_pids or (lambda: {os.getpid()}))  # the daemon's pid is in custody
    monkeypatch.setattr(manager, "reconcile_rotation", lambda _gateway: None)

    def no_spawn(*_a, **_kw):
        raise AssertionError("a daemon that holds its socket must never be spawned twice")

    monkeypatch.setattr(manager, "_spawn", no_spawn)
    monkeypatch.setenv("OUROBOROS_CLAUDEXOR_BIN", sys.executable)  # no runtime download while attaching
    return manager


def _peer_appears_during_preparation():
    """``_startup_pids`` as the preparation path meets it: no known startup at the first probe, a
    peer's custodied startup from then on (the race ``ensure_running`` names before its re-probe)."""
    calls = []

    def pids():
        calls.append(1)
        return set() if len(calls) == 1 else {os.getpid()}

    return pids


def _preparation(monkeypatch, *, takes_sec: float):
    """Runtime preparation as a double: no pin, a command after ``takes_sec`` (not a probe: outside the clamp)."""
    from types import SimpleNamespace

    from ouroboros import claudexor_runtime

    def ensure():
        time.sleep(takes_sec)
        return [sys.executable]

    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: SimpleNamespace(pin=None, ensure=ensure))


def _recorded_probes(monkeypatch) -> list:
    """Every handshake this process starts, as ``(started_at, read_bound)``: the real bound, uncapped."""
    from ouroboros.gateways import claudexor as gateway_module
    real = gateway_module.ClaudexorGateway.handshake
    probes: list = []

    def recording(self, *, timeout_sec=None):
        probes.append((time.monotonic(), timeout_sec))
        return real(self, timeout_sec=timeout_sec)

    monkeypatch.setattr(gateway_module.ClaudexorGateway, "handshake", recording)
    return probes


@pytest.mark.parametrize("peer", [False, True])
def test_ordinary_start_waits_past_the_first_busy_probe(monkeypatch, tmp_path, peer):
    from ouroboros.gateways import claudexor as control
    from tests.test_claudexor_startup_failure import _Stand

    stand = _Stand(monkeypatch, tmp_path, returncode=None, banner=b"", write_descriptor=True)
    probes = []

    def handshake(gateway, **kw):
        probes.append(1)
        if len(probes) == 1:
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        gateway.engine_version = "3.11.0"
        return {"engine": {"version": gateway.engine_version}}

    monkeypatch.setattr(control.ClaudexorGateway, "handshake", handshake)
    if peer:
        monkeypatch.setattr(owned, "owned_daemon_provisioned", lambda: True)
        monkeypatch.setattr(stand.manager, "_startup_pids", lambda: {4242})
    assert stand.manager.ensure_running() == stand.endpoint
    assert len(probes) == 2 and len(stand.spawned) == int(not peer)


def test_start_reuses_the_proving_handshake_without_a_second_one(monkeypatch, tmp_path):
    server, state = _daemon("tok", silent_for=0)
    try:
        _manager(monkeypatch, tmp_path, server, "tok", silent_wait=2.0)
        gateway = owned.ensure_owned_gateway()
        try:
            assert gateway.engine_version == "9.9.9"
            assert state["handshakes"] == 1, "the probe that proved the daemon live is the start's handshake"
        finally:
            gateway.close()
    finally:
        server.shutdown()


def test_the_first_probe_is_bounded_by_the_callers_remaining_allowance(monkeypatch, tmp_path):
    server, state = _daemon("tok", silent_for=0)
    try:
        _manager(monkeypatch, tmp_path, server, "tok", silent_wait=2.0)
        probes = _recorded_probes(monkeypatch)
        with execution_deadline_scope(monotonic_now() + 1.5):
            gateway = owned.ensure_owned_gateway()
        gateway.close()
        assert len(probes) == 1 and probes[0][1] is not None, "the proving probe reads under the caller's clock"
        assert 0 < probes[0][1] <= 1.5, "its bound is the caller's remainder, not the gateway's 60 s default"
    finally:
        server.shutdown()


def test_a_transient_silence_is_retried_within_the_callers_allowance_never_respawned(monkeypatch, tmp_path):
    server, state = _daemon("tok", silent_for=2, silence_sec=0.3)
    try:
        manager = _manager(monkeypatch, tmp_path, server, "tok", silent_wait=0.5)
        probes = _recorded_probes(monkeypatch)
        started = time.monotonic()
        with execution_deadline_scope(monotonic_now() + 20.0):  # the review slot's own window
            gateway = owned.ensure_owned_gateway()
        try:
            assert gateway.engine_version == "9.9.9"
            assert state["handshakes"] == 3 and time.monotonic() - started < 5.0
            assert manager._proc is None
            assert all(bound is not None and bound <= 20.0 for _at, bound in probes), "every probe under the allowance"
        finally:
            gateway.close()
            state["hold"].set()
    finally:
        server.shutdown()


def test_a_peer_ready_within_the_allowance_is_attached_by_the_re_probe_after_preparation(monkeypatch, tmp_path):
    server, state = _daemon("tok", silent_for=1, silence_sec=0.0)  # the first handshake is dropped at once
    try:
        manager = _manager(monkeypatch, tmp_path, server, "tok", silent_wait=0.5,
                           startup_pids=_peer_appears_during_preparation())
        _preparation(monkeypatch, takes_sec=0.0)
        probes = _recorded_probes(monkeypatch)
        started = time.monotonic()
        with execution_deadline_scope(monotonic_now() + 6.0):
            gateway = owned.ensure_owned_gateway()
        try:
            assert gateway.engine_version == "9.9.9" and state["handshakes"] == 2 and manager._proc is None
            assert time.monotonic() - started < 2.0
            assert all(bound is not None and bound <= 6.0 for _at, bound in probes), "both probes under the allowance"
        finally:
            gateway.close()
    finally:
        server.shutdown()


def _timed_re_probe(monkeypatch, tmp_path, *, preparation_sec, model_turn=False):
    """Drive the real attach, descriptor, gateway and timeout path without spending wall time."""
    from ouroboros import claudexor_runtime, model_wait

    granted = now = 1194.0  # (granted + 0.2) - granted is slightly greater than decimal 0.2
    deadline = granted + 0.2
    events = []

    def no_backoff(_seconds):
        pytest.fail("this attach has no allowance left for another probe")

    def prepare():
        nonlocal now
        events.append(("prepare", now, None))
        now += preparation_sec
        return [sys.executable]

    def respond(request):
        nonlocal now
        assert (request.method, request.url.path) == ("POST", "/v2/handshake")
        bound = request.extensions["timeout"]["read"]
        events.append(("probe", now, bound))
        if len(events) == 1:
            raise httpx.RemoteProtocolError("the first handshake was dropped", request=request)
        assert len(events) == 3, events
        assert now < deadline, "a probe must not enter the transport at or after the deadline"
        now += bound  # the late peer is still silent when the caller's read ends
        raise httpx.ReadTimeout("the peer did not answer in time", request=request)

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    monkeypatch.setattr(owned, "time", SimpleNamespace(monotonic=lambda: now, sleep=no_backoff))
    monkeypatch.setattr(model_wait, "monotonic_now", lambda _slot_id=None: now)
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: SimpleNamespace(pin=None, ensure=prepare))
    manager = _manager(monkeypatch, tmp_path, SimpleNamespace(server_address=("127.0.0.1", 1)), "tok",
                       silent_wait=0.5, startup_pids=_peer_appears_during_preparation())
    with execution_deadline_scope(deadline), pytest.raises(ClaudexorUnavailable) as caught:
        owned.ensure_owned_gateway(**({"admission_wait_sec": 0.2, "startup_wait_sec": 0.2} if model_turn else {}))
    # The original descriptor still stands even when preparation leaves no time to probe it again.
    assert caught.value.code == "daemon_busy"
    assert caught.value.observation_reason == "observation_read_timeout"
    assert manager._proc is None
    return granted, deadline, events, now


@pytest.mark.parametrize("preparation_sec", [0.0, 0.125], ids=["same-tick", "spent-part-of-allowance"])
@pytest.mark.parametrize("model_turn", [False, True], ids=["start", "model"])
def test_the_re_probe_after_preparation_is_bounded_by_the_remainder_not_its_own_five_seconds(
    monkeypatch, tmp_path, preparation_sec, model_turn,
):
    granted, deadline, events, ended = _timed_re_probe(
        monkeypatch, tmp_path, preparation_sec=preparation_sec, model_turn=model_turn)
    re_probe = granted + preparation_sec
    assert events == [("probe", granted, deadline - granted), ("prepare", granted, None),
                      ("probe", re_probe, deadline - re_probe)]
    assert ended == deadline


def test_no_request_starts_after_the_allowance_even_when_preparation_outlasts_it(monkeypatch, tmp_path):
    granted, deadline, events, ended = _timed_re_probe(monkeypatch, tmp_path, preparation_sec=0.25)
    assert ended > deadline  # preparation is not a probe: it may outlast the allowance
    assert events == [("probe", granted, deadline - granted), ("prepare", granted, None)]


def test_an_allowance_that_ends_unanswered_keeps_the_typed_custody_and_starts_no_probe_after_it(monkeypatch, tmp_path):
    server, state = _daemon("tok", silent_for=100)
    try:
        _manager(monkeypatch, tmp_path, server, "tok", silent_wait=0.3)
        probes = _recorded_probes(monkeypatch)
        deadline = monotonic_now() + 1.0
        with execution_deadline_scope(deadline):
            with pytest.raises(ClaudexorUnavailable) as caught:
                owned.ensure_owned_gateway()
        ended = time.monotonic()
        assert caught.value.code == "daemon_busy", "alive and silent, never daemon_unreachable"
        assert caught.value.observation_reason == "observation_read_timeout"
        assert probes and all(at < deadline for at, _bound in probes), "no probe starts after the allowance ends"
        assert ended - deadline < 0.5, "the last probe read only the allowance's residue, not the 60 s default"
    finally:
        state["hold"].set()
        server.shutdown()


def test_a_recovering_daemon_ends_at_the_original_deadline_with_the_typed_refusal(monkeypatch, tmp_path):
    server, state = _daemon("tok", silent_for=0, serving_mode="recovery_only")
    try:
        _manager(monkeypatch, tmp_path, server, "tok", silent_wait=2.0)
        probes = _recorded_probes(monkeypatch)
        deadline = monotonic_now() + 1.0  # shorter than the default admission window the start would open
        with execution_deadline_scope(deadline):
            with pytest.raises(ClaudexorUnavailable) as caught:
                owned.ensure_owned_gateway()
        ended = time.monotonic()
        assert caught.value.code == "daemon_recovery_only"
        assert state["handshakes"] > 1, "admission was re-asked on the proving gateway"
        # Each poll's start, where this process sends it: one begun in the window's last instant reaches the
        # daemon a loopback hop later, after the deadline, and its read is floored so that it may complete.
        assert len(probes) >= state["handshakes"] and all(at < deadline for at, _bound in probes), (
            "no admission poll starts after the allowance ends", deadline, probes)
        assert ended - deadline < 0.5, "admission ends at the caller's deadline, not at its own window's end"
    finally:
        server.shutdown()


def test_a_passive_sweep_keeps_its_short_bound_and_does_not_retry(monkeypatch, tmp_path):
    server, state = _daemon("tok", silent_for=100)
    try:
        _manager(monkeypatch, tmp_path, server, "tok", silent_wait=0.3)
        from ouroboros.gateways import claudexor as gateway_module
        monkeypatch.setattr(gateway_module, "SHORT_POLL_TIMEOUT_SEC", 0.3)
        probes = _recorded_probes(monkeypatch)
        started = time.monotonic()
        with execution_deadline_scope(monotonic_now() + 60.0):
            with pytest.raises(ClaudexorUnavailable) as caught:
                owned.ensure_owned_gateway(admission_wait_sec=0, startup_wait_sec=0.3)
        assert caught.value.code == "daemon_busy"
        assert time.monotonic() - started < 5.0, "a sweep skips and comes back next tick"
        assert probes and all(bound is not None and bound <= 0.3 for _at, bound in probes), "the sweep's short bound"
    finally:
        state["hold"].set()
        server.shutdown()


def test_elapsed_allowance_keeps_previous_busy_probe():
    manager = owned.OwnedClaudexorDaemon()
    last = manager._attach.busy = object()
    manager._attach.deadline = time.monotonic()
    assert manager._classify_liveness()[1] == "allowance_spent"
    assert manager._attach.busy is last


@pytest.mark.parametrize("outer", [None, .005, 3.0, 30.0])
def test_cold_model_probe_takes_the_shorter_call_window(tmp_path, monkeypatch, outer):
    from ouroboros import llm_claudexor

    _manager(monkeypatch, tmp_path, SimpleNamespace(server_address=("127.0.0.1", 1)), "tok", silent_wait=.3)
    bounds = []

    def handshake(gateway, *, timeout_sec=None):
        bounds.append(timeout_sec)
        raise RuntimeError("probe observed")

    monkeypatch.setattr("ouroboros.gateways.claudexor.ClaudexorGateway.handshake", handshake)
    monkeypatch.setattr(owned, "time", SimpleNamespace(monotonic=lambda: 0))
    monkeypatch.setattr(owned, "caller_allowance", lambda: outer)
    monkeypatch.setattr(llm_claudexor, "model_gateway", lambda factory: factory())
    call = llm_claudexor._ModelInvocation({}, {}, {"timeout": 10})
    with pytest.raises(RuntimeError, match="probe observed"):
        call.reach(lambda *_: pytest.fail("unreachable"))
    bound, = bounds
    assert 0 < bound <= min(outer or 10, 10)


def test_recovery_only_yields_to_the_model_caller_after_one_handshake(tmp_path, monkeypatch):
    _manager(monkeypatch, tmp_path, SimpleNamespace(server_address=("127.0.0.1", 1)), "tok", silent_wait=.3)
    bounds = []
    now = [0.]

    def handshake(gateway, *, timeout_sec):
        bounds.append(timeout_sec)
        if len(bounds) > 1:
            raise RuntimeError("recovery poll observed")
        return {"servingMode": "recovery_only"}

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr("ouroboros.gateways.claudexor.ClaudexorGateway.handshake", handshake)
    monkeypatch.setattr(owned, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    with pytest.raises(ClaudexorUnavailable) as caught:
        owned.ensure_owned_gateway(model_wait=.055)
    assert caught.value.code == "daemon_recovery_only"
    assert bounds == pytest.approx([.055]) and now == [0.]
