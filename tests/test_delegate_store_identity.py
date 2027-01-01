"""Run identity belongs to the engine store that admitted it: admission, recovery and absence.

The engine double answers in Claudexor 5.1's own wire shapes (``packages/control-api``): a
start receipt names its store only to a request sending ``X-Claudexor-Store-Identity: 1``, a
run-detail 404 names the store it read (``context.storeId``), a control-route 404 names none,
and idempotency keys live in each store's own database.
"""
from concurrent.futures import Future
from types import SimpleNamespace
import json
import threading

import pytest

from ouroboros import delegate_collection as body, delegate_custody as c, delegate_custody_current as current
from ouroboros.gateways import claudexor as cx, claudexor_metadata
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests._delegated_transport_shared import (  # noqa: F401  (autouse fixture applies on import)
    StoreEngine as Engine,
    _owned_gateway_uses_each_test_transport,
    _select_transport_access,
)
from tests.test_builtin_refusal_results import _delegate_registry
from tests.test_delegate_body_collection import started, terminal

def runtime(root, factory):
    stop = threading.Event()
    stop.set()
    result = body.BodyRuntime(root, stop_event=stop, gateway_factory=factory)
    result.thread.join(10)
    assert not result.thread.is_alive()
    return result


@pytest.mark.parametrize("kind", ["same_store", "legacy", "other_store", "unnamed", "forbidden"])
def test_body_absence_requires_owning_store_and_closes_once(tmp_path, monkeypatch, kind):
    engine = Engine(tmp_path, store={"other_store": "store-b", "unnamed": ""}.get(kind, "store-a"))
    entry = started(tmp_path, daemon_store_id="" if kind == "legacy" else "store-a")
    gateway, closes = engine.gateway(), []
    gateway.close = lambda: closes.append(True)
    if kind == "forbidden":
        def refuse(*_args, **_kwargs):
            raise ClaudexorUnavailable("forbidden", "test observation", status_code=403)
        gateway.get_run = refuse
    observer = runtime(tmp_path, lambda: gateway)
    if kind in {"same_store", "legacy"}:  # an unbound (older) row keeps the daemon's 404 contract
        observer._observe(entry)
        observer._observe(entry)  # stale caller's copy cannot duplicate the closing fact
        assert current.run(tmp_path, entry.run_id).settled
        assert not current.run(tmp_path, entry.run_id).ledger_recorded
        closed, = [row for row in c.custody_rows(tmp_path) if row["type"] == c.CLOSED_ABSENT]
        assert closed["daemon_store_id"] == "store-a"  # the store whose answer closed it
    else:
        with pytest.raises(ClaudexorUnavailable):
            observer._observe(entry)
        fresh = current.run(tmp_path, entry.run_id)
        assert not fresh.settled and not fresh.terminal_source
        assert not any(row["type"] == c.CLOSED_ABSENT for row in c.custody_rows(tmp_path))
        if kind in {"other_store", "unnamed"}:
            assert fresh.containment_fault["reason"] == "run_absence_identity_unproven"
            monkeypatch.setattr(body.BodyRuntime, "active", property(lambda _self: True))
            submits = []
            def submit(*_args):
                submits.append(True)
                pending = Future()
                pending.set_result(None)
                return pending
            observer.observers = SimpleNamespace(submit=submit)
            observer.tick()
            observer.tick()
            assert not submits, "unchanged unknown 404 must not poll every tick"
            observer._drop_observer_gateway()
            observer.tick()
            assert submits == [True], "a changed transport can recheck the gap"
    assert bool(closes) is (kind in {"other_store", "unnamed"}), "an answered refusal keeps its transport"
    assert observer.observation(entry.run_id)["answered"]
    observer._drop_observer_gateway()


def test_a_stale_handshake_cannot_prove_absence_for_another_store(tmp_path):
    """#2649: the store is replaced inside one descriptor generation, so the cached handshake
    still names the run's store; only the 404's own ``storeId`` decides, here unknown."""
    engine = Engine(tmp_path)
    gateway = engine.gateway()
    entry = started(tmp_path, daemon_store_id="store-a")
    engine.store = "store-b"
    assert gateway.store_identity == "store-a"
    answer = c._reconcile_one(tmp_path, gateway, entry)
    assert answer["action"] == "unreadable"
    assert not current.run(tmp_path, entry.run_id).settled


def test_successful_read_binds_store_and_same_store_restart_can_close(tmp_path):
    entry = started(tmp_path)
    gateway = SimpleNamespace(store_identity="store-a", close=lambda: None,
        get_run=lambda *_a, **_kw: {"summary": {"runId": entry.run_id, "state": "running",
                                                "effectiveAccess": "readonly"},
                                  "lastSeq": 1, "pendingInteractions": []})
    observer = runtime(tmp_path, lambda: gateway)
    observer._observe(entry)
    assert current.run(tmp_path, entry.run_id).daemon_store_id == "store-a"
    # A duplicate STARTED fact and replay preserve the original binding.
    c.record_started(tmp_path, c.RunCustody(run_id=entry.run_id, task_id=entry.task_id, daemon_store_id="foreign"))
    fresh = current.run(tmp_path, entry.run_id)
    assert fresh.daemon_store_id == "store-a"
    assert current.fold(list(c.custody_rows(tmp_path)))["runs"][entry.run_id][0]["daemon_store_id"] == "store-a"
    replacement = Engine(tmp_path).gateway()  # the same store after a restart: its 404 names it
    observer._drop_observer_gateway()
    observer.gateway_factory = lambda: replacement
    observer._observe(fresh)
    assert current.run(tmp_path, entry.run_id).settled
    observer._drop_observer_gateway()


@pytest.mark.parametrize("failure", ["ReadTimeout", "ConnectTimeout"])
def test_an_unanswered_read_keeps_the_client_other_runs_are_read_on(tmp_path, monkeypatch, failure):
    """#5935: one read that got no answer closed the client under every other run's read. While the descriptor names
    the same engine the client stays; a new engine still gets a new one."""
    import httpx

    descriptor, token = tmp_path / "engine.json", tmp_path / "token"
    token.write_text("synthetic", encoding="utf-8")

    def publish(port):
        descriptor.write_text(json.dumps({"host": "127.0.0.1", "port": port, "tokenPath": str(token)}), encoding="utf-8")

    def respond(request):
        if request.url.path == "/v2/handshake":
            return httpx.Response(200, json={"compatible": True, "protocolMajor": cx.CLAUDEXOR_PROTOCOL_MAJOR,
                "engine": {"version": cx.CLAUDEXOR_MIN_VERSION}, "storeId": "store-a"})
        if request.url.path == "/v2/runs/run-one":
            raise getattr(httpx, failure)("no answer", request=request)
        if request.url.path == "/v2/runs/run-two":
            return httpx.Response(200, json=terminal("run-two", "its answer"))
        return httpx.Response(404, json={"code": "not_found"})

    client = httpx.Client
    monkeypatch.setattr(cx.httpx, "Client", lambda **kw: client(**kw, transport=httpx.MockTransport(respond)))
    made = []

    def connect():
        gateway = cx.ClaudexorGateway(cx._endpoint_from_descriptor(descriptor))
        gateway.handshake()
        made.append(gateway)
        return gateway

    slow = started(tmp_path, daemon_store_id="store-a", window_started_at="")
    other = started(tmp_path, rid="run-two", tid="task-two", daemon_store_id="store-a", window_started_at="")
    observer = runtime(tmp_path, connect)
    try:
        publish(47211)
        with pytest.raises(ClaudexorUnavailable):
            observer._observe(slow)
        assert not observer.observation(slow.run_id)["answered"]
        assert len(made) == 1 and not made[0]._client.is_closed
        observer._observe(other)
        assert len(made) == 1 and current.run(tmp_path, other.run_id).terminal_state == "succeeded"
        publish(47212)  # the engine restarted: another process under the same path
        with pytest.raises(ClaudexorUnavailable):
            observer._observe(slow)
        assert len(made) == 2 and made[0]._client.is_closed and not made[1]._client.is_closed
    finally:
        observer._drop_observer_gateway()


def test_a_lost_ssh_session_costs_a_remote_client_though_its_descriptor_stays(tmp_path, monkeypatch):
    """A remote engine's descriptor is this computer's own copy: it still names a session that is gone, so only a new
    attach reaches the engine again."""
    from ouroboros import remote_engines

    descriptor = tmp_path / "engine.json"
    descriptor.write_text("{}", encoding="utf-8")
    ref = {"kind": "remote", "connection": "synthetic", "ssh_host": "synthetic-host", "engine_home": "/engine",
           "principal": "synthetic-principal", "store": "store-a"}
    attached, closed, bounds = [], [], []

    class Remote:
        engine_ref, store_identity = ref, "store-a"
        _endpoint = SimpleNamespace(descriptor_path=str(descriptor), token="synthetic",
                                    descriptor_identity=claudexor_metadata.descriptor_stamp(str(descriptor)))

        def get_run(self, rid, *, timeout_sec=None):
            bounds.append(timeout_sec)
            if len(attached) == 1:
                raise ClaudexorUnavailable("daemon_unreachable", "failed after 0.0s: ConnectError")
            return terminal(rid)

        def close(self):
            closed.append(self)

    def attach(*_args, **_kwargs):
        attached.append(Remote())
        return attached[-1]

    monkeypatch.setattr(remote_engines, "engine_connection", lambda *_a, **_kw: ref)
    monkeypatch.setattr(remote_engines, "gateway", attach)
    entry = started(tmp_path, daemon_store_id="store-a", engine_ref=ref, window_started_at="")
    observer = runtime(tmp_path, lambda: pytest.fail("a bound run cannot fall back to the owned engine"))
    try:
        with pytest.raises(ClaudexorUnavailable):
            observer._observe(entry)
        assert claudexor_metadata.endpoint_generation(attached[0]._endpoint) is not None and closed == attached
        observer._observe(entry)
        assert len(attached) == 2 and current.run(tmp_path, entry.run_id).terminal_state == "succeeded"
        assert bounds == [60.0] * 2, "a remote read without a bound brings every file of an ended run first"
    finally:
        observer._drop_observer_gateway()


@pytest.mark.parametrize("kind", ["work", "remote"])
def test_bound_body_observation_reopens_a_stale_descriptor(tmp_path, monkeypatch, kind):
    """An addressed body read reattaches A after loss and B, without reading B's colliding run."""
    import httpx

    from ouroboros import execution_domain, remote_engines

    descriptor, token = tmp_path / "engine.json", tmp_path / "token"
    token.write_text("synthetic", encoding="utf-8")
    calls = []
    port_a, port_b, port_a2 = 47201, 47202, 47203
    stores = {port_a: "store-a", port_b: "store-b", port_a2: "store-a"}
    details = {port_a: {"summary": {"runId": "run-one", "state": "running", "effectiveAccess": "readonly"},
                        "lastSeq": 1, "pendingInteractions": []},
               port_b: terminal("run-one", "foreign answer"),
               port_a2: terminal("run-one", "own answer")}

    def publish(port):
        descriptor.write_text(json.dumps({"host": "127.0.0.1", "port": port, "tokenPath": str(token)}),
                              encoding="utf-8")

    def respond(request):
        port, path = request.url.port, request.url.path
        calls.append((port, request.method, path))
        if path == "/v2/handshake":
            return httpx.Response(200, json={"compatible": True, "protocolMajor": cx.CLAUDEXOR_PROTOCOL_MAJOR,
                "engine": {"version": cx.CLAUDEXOR_MIN_VERSION}, "storeId": stores[port]})
        assert request.method == "GET", f"unexpected engine effect: {request.method} {path}"
        if path == "/v2/runs/run-one":
            return httpx.Response(200, json=details[port])
        if port == port_b and path == "/v2/runs/run-two":
            return httpx.Response(200, json=terminal("run-two", "neighbor's answer"))
        return httpx.Response(404, json={"code": "not_found"})

    client = httpx.Client
    monkeypatch.setattr(cx.httpx, "Client", lambda **kw: client(**kw, transport=httpx.MockTransport(respond)))
    if kind == "work":
        ref = {"kind": "work", "descriptor": str(descriptor), "store": "store-a"}
        monkeypatch.setattr(execution_domain, "current", lambda: SimpleNamespace(engine_descriptor=str(descriptor)))
    else:
        ref = {"kind": "remote", "connection": "synthetic", "ssh_host": "synthetic-host", "engine_home": "/engine",
               "principal": "synthetic-principal", "store": "store-a"}

        def attached(_name, *, new_work, timeout_sec, attach, renew_until=None):
            assert not new_work  # simulate the published SSH route; never start a tunnel or daemon here
            assert renew_until is None
            gateway = cx.ClaudexorGateway(cx._endpoint_from_descriptor(descriptor))
            try:
                gateway.handshake(timeout_sec=timeout_sec)
            except BaseException:
                gateway.close()
                raise
            gateway.engine_ref = {**ref, "store": gateway.store_identity}
            return gateway

        monkeypatch.setattr(remote_engines, "engine_connection", lambda *_a, **_kw: ref)
        monkeypatch.setattr(remote_engines, "gateway", attached)
    run_a = started(tmp_path, daemon_store_id="store-a", engine_ref=ref, window_started_at="")
    run_b = started(tmp_path, rid="run-two", daemon_store_id="store-b", engine_ref={**ref, "store": "store-b"},
                    window_started_at="")
    observer = runtime(tmp_path, lambda: pytest.fail("a bound run cannot fall back to the owned engine"))
    try:
        publish(port_a)
        observer._observe(run_a)
        assert observer.observation(run_a.run_id)["run_state"] == "running"
        old = observer._work.held(run_a)
        descriptor.unlink()
        with pytest.raises(ClaudexorUnavailable):
            observer._observe(run_a)
        assert not observer.observation(run_a.run_id)["answered"]
        publish(port_b)
        observer._observe(run_b)
        neighbor = observer._work.held(run_b)
        with pytest.raises(ClaudexorUnavailable):
            observer._observe(run_a)
        assert not current.run(tmp_path, run_a.run_id).terminal_source
        assert observer._work.held(run_b) is neighbor and not neighbor._client.is_closed
        assert current.run(tmp_path, run_b.run_id).terminal_state == "succeeded"
        publish(port_a2)
        observer._observe(run_a)
        own = current.run(tmp_path, run_a.run_id)
        assert body._read_source(tmp_path, own, own.terminal_source)["primaryOutput"]["text"] == "own answer"
        assert old._client.is_closed and observer._work.held(run_a).store_identity == "store-a"
        assert [call for call in calls if call[2] == "/v2/runs/run-one"] == [
            (port_a, "GET", "/v2/runs/run-one"), (port_a2, "GET", "/v2/runs/run-one")]
    finally:
        observer._drop_observer_gateway()


@pytest.mark.parametrize("newer_fault", [False, True])
def test_successful_read_resolves_only_its_own_absence_gap(tmp_path, newer_fault):
    entry = started(tmp_path)
    c.record_containment_fault(tmp_path, entry, "run_absence_identity_unproven")
    observed = current.run(tmp_path, entry.run_id)
    if newer_fault:
        c.record_containment_fault(tmp_path, entry, "cancel_unverified")
    gateway = SimpleNamespace(store_identity="store-a", close=lambda: None,
        get_run=lambda *_a, **_kw: {"summary": {"runId": entry.run_id, "state": "running",
                                                "effectiveAccess": "readonly"},
                                  "lastSeq": 1, "pendingInteractions": []})
    observer = runtime(tmp_path, lambda: gateway)
    observer._observe(observed)
    fresh = current.run(tmp_path, entry.run_id)
    assert fresh.daemon_store_id == "store-a" and not fresh.settled
    assert fresh.containment_fault.get("reason") == ("cancel_unverified" if newer_fault else None)
    observer._drop_observer_gateway()


@pytest.mark.parametrize("reason", ["peer_observation_lost", "run_absence_identity_unproven", "cancel_unverified"])
def test_proven_absence_ends_only_a_previous_observation_fault(tmp_path, reason):
    from ouroboros import store
    from tests._shared import run_absent_in

    peer = reason == "peer_observation_lost"
    ref = {"kind": "peer", "place_id": "here", "link_id": "link"} if peer else {}
    entry = started(tmp_path, engine_ref=ref, daemon_store_id="" if peer else "home", snapshot_id="held")
    who = {"run_id": entry.run_id, "task_id": entry.task_id}
    assert c.emit(tmp_path, c.SETTLED, {**who, "state": "succeeded"})
    # Older writers could still report loss of observation after settlement.
    rows = [*c.custody_rows(tmp_path), {**who, "type": c.CONTAINMENT_FAULT, "reason": reason}]
    facts, state = current.fold(rows)["runs"][entry.run_id]
    with store.open_store(tmp_path, write=True) as txn:
        txn.put_custody(entry.run_id, facts, state=state)
    assert c.open_containment_faults(tmp_path)
    missing = ClaudexorUnavailable("letter_not_found", "gone", status_code=404) if peer else run_absent_in("home")
    c.close_absent_run(tmp_path, SimpleNamespace(engine_ref=ref), entry, "missing", absence=missing)
    final = current.held_runs(tmp_path)[entry.run_id]
    assert final.terminal_read_owed is False and final.ledger_recorded
    assert final.containment_fault.get("reason") == ("cancel_unverified" if reason == "cancel_unverified" else None)


@pytest.mark.parametrize("named", ["store-a", "store-b", ""])
def test_reconcile_uses_same_store_guard(tmp_path, named):
    entry = started(tmp_path, daemon_store_id="store-a")
    gateway = Engine(tmp_path, store=named).gateway()
    answer = c._reconcile_one(tmp_path, gateway, entry)
    assert answer["action"] == ("absent" if named == "store-a" else "unreadable")
    assert current.run(tmp_path, entry.run_id).settled is (named == "store-a")


@pytest.mark.parametrize("kind", ["same_store", "legacy", "missing_identity"])
def test_requested_external_stop_requires_owning_store_absence(tmp_path, monkeypatch, kind):
    from ouroboros import external_runs
    from ouroboros.gateways import claudexor

    entry = started(tmp_path, daemon_store_id="" if kind == "legacy" else "store-a")
    gateway = Engine(tmp_path, store="" if kind == "missing_identity" else "store-a").gateway()
    gateway.cancel_run = lambda *_a, **_kw: pytest.fail("the stop was already issued")
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda: gateway)
    prior = {"runs": [{"run_id": entry.run_id, "stop_policy": "request_stop", "stop_outcome": "requested"}]}
    observed = external_runs.observe_task_runs(tmp_path, entry.task_id, prior=prior)
    row, = observed["runs"]
    confirmed = kind in {"same_store", "legacy"}  # an unbound (older) row keeps the daemon's 404 contract
    assert row["stop_outcome"] == (c.CANCEL_CONFIRMED if confirmed else "unverified")
    assert row["state"] == (external_runs.EXTERNAL_STOP_CONFIRMED if confirmed else external_runs.EXTERNAL_STOP_UNKNOWN)
    assert external_runs.task_owned_runs_open(observed) is not confirmed
    assert current.run(tmp_path, entry.run_id).settled is confirmed
    assert sum(event["type"] == c.CLOSED_ABSENT for event in c.custody_rows(tmp_path)) == int(confirmed)


@pytest.mark.parametrize("kind", ["live", "absent", "other_store", "legacy_absent"])
def test_cancel_route_404_never_closes_a_run_by_itself(tmp_path, kind):
    """The control route's 404 names no store; the run-detail read decides absence."""
    engine = Engine(tmp_path, store="store-b" if kind == "other_store" else "store-a")
    entry = started(tmp_path, daemon_store_id="" if kind == "legacy_absent" else "store-a")
    engine.control_404 = True
    if kind == "live":
        engine.runs[entry.run_id] = ("store-a", entry.invocation_id)
    result = c.cancel_and_verify(tmp_path, engine.gateway(), entry, "test")
    closed = kind in {"absent", "legacy_absent"}
    assert result["outcome"] == (c.CANCEL_CONFIRMED if closed else c.CANCEL_CONTAINMENT_FAULT)
    assert current.run(tmp_path, entry.run_id).settled is closed
    if not closed:
        assert current.run(tmp_path, entry.run_id).containment_fault["reason"] == "cancel_unreachable"


def test_absence_never_replaces_retained_terminal_evidence(tmp_path):
    entry = started(tmp_path, daemon_store_id="store-a")
    body.observe_run(tmp_path, entry, terminal())
    fresh = current.run(tmp_path, entry.run_id)
    with pytest.raises(ClaudexorUnavailable, match="owning store"):
        c.close_absent_run(tmp_path, SimpleNamespace(), fresh, "test", absence=Engine(tmp_path).absent("store-a"))
    assert current.run(tmp_path, entry.run_id).terminal_source == fresh.terminal_source
    assert not any(row["type"] == c.CLOSED_ABSENT for row in c.custody_rows(tmp_path))


@pytest.mark.parametrize("winner", ["source_before_bill", "bill", "source_after_bill", "read_ended", "store_bound"])
def test_absence_cannot_publish_over_new_custody(tmp_path, monkeypatch, winner):
    """Between the actor's last check and the write, a collector can save the answer or settle the bill.
    An absence ending only the read also races that save, another absence and the first store binding."""
    from tests._shared import run_absent_in

    paid = winner not in ("source_before_bill", "bill")
    entry = started(tmp_path, daemon_store_id="" if winner == "store_bound" else "home", snapshot_id="held")
    base = {"task_id": entry.task_id, "run_id": entry.run_id, "invocation_id": entry.invocation_id}
    bill = {**base, "state": "succeeded", "terminal_read_owed": paid, "preserve_containment": True}
    if paid:
        assert c.emit(tmp_path, c.SETTLED, bill)
    assert c.record_containment_fault(tmp_path, entry, "cancel_unverified")
    publish, wins, retired = current.publish, [], []
    kind = c.TERMINAL_READ_ABSENT if paid else c.CLOSED_ABSENT

    def race(root, event, **kwargs):
        if event["type"] == kind and not wins:
            if winner == "bill":
                wins.append(c.emit(root, c.SETTLED, bill))
            elif winner == "read_ended":
                wins.append(publish(root, {**event, "event_id": "first-absence"}))
            elif winner == "store_bound":
                wins.append(c.emit(root, c.STORE_BOUND, {**base, "daemon_store_id": "other"}))
            else:
                wins.append(body.observe_run(root, entry, terminal()))
        return publish(root, event, **kwargs)

    monkeypatch.setattr(current, "publish", race)
    monkeypatch.setattr(c, "retire_project", lambda *args: retired.append(args))
    c.close_absent_run(tmp_path, SimpleNamespace(), entry, "gone", absence=run_absent_in("home"))
    assert wins == [True]
    fresh = current.run(tmp_path, entry.run_id)
    assert not retired and not fresh.closed_absent_store_id
    assert fresh.settled is (winner != "source_before_bill")
    assert fresh.containment_fault["reason"] == "cancel_unverified"
    assert bool(fresh.terminal_source) is winner.startswith("source")
    assert fresh.terminal_read_owed is (winner == "store_bound")
    assert sum(row["type"] == kind for row in c.custody_rows(tmp_path)) == int(winner == "read_ended")


@pytest.mark.parametrize("peer", [False, True])
@pytest.mark.parametrize("settle_first", [True, False], ids=["late_fault", "open_fault"])
def test_observation_fault_cannot_report_a_settled_run_as_live(tmp_path, monkeypatch, peer, settle_first):
    from tests._shared import run_absent_in

    ref = {"kind": "peer", "place_id": "here", "link_id": "revoked"} if peer else {}
    entry = started(tmp_path, engine_ref=ref, daemon_store_id="" if peer else "home", snapshot_id="held")
    observer = runtime(tmp_path, lambda: None)
    error = ClaudexorUnavailable("peer_link_unavailable", "revoked") if peer else run_absent_in("other")
    publish = current.publish
    bill = {"run_id": entry.run_id, "task_id": entry.task_id, "state": "succeeded",
            "terminal_read_owed": True, "preserve_containment": True}

    def race(root, event, **kwargs):
        if settle_first and event["type"] == c.CONTAINMENT_FAULT:
            c.emit(root, c.SETTLED, bill)
        return publish(root, event, **kwargs)

    if not settle_first:  # a passing sweep miss must not hide the observer's actual loss
        assert c.record_containment_fault(tmp_path, entry, "reconcile_unreadable", yields=True)
    with monkeypatch.context() as concurrent:
        concurrent.setattr(current, "publish", race)
        observer._absorb_refusal(entry, None, error)
    if not settle_first:
        fault, = c.open_containment_faults(tmp_path)
        assert fault["reason"] == ("peer_observation_lost" if peer else "run_absence_identity_unproven")
        assert c.emit(tmp_path, c.SETTLED, bill)
    assert current.held_runs(tmp_path)[entry.run_id].settled
    assert not c.open_containment_faults(tmp_path)
    assert c.record_containment_fault(tmp_path, entry, "cancel_unverified")
    assert [row["reason"] for row in c.open_containment_faults(tmp_path)] == ["cancel_unverified"]


def _delegating(tmp_path, monkeypatch, store="store-a"):
    engine = Engine(tmp_path, store=store)
    _select_transport_access(monkeypatch, "readonly")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    monkeypatch.setattr(cx, "ClaudexorGateway", lambda *_a, **_k: engine.gateway())
    return _delegate_registry(tmp_path, monkeypatch), engine


def _start(registry, retry_of=""):
    """A fresh start as the selected row makes it, or the public replay of a recorded one."""
    from ouroboros.tools import delegate

    if retry_of:
        return json.loads(registry.execute_result("delegate_start", {"retry_of": retry_of}).text)
    return json.loads(delegate._delegate_start(registry._ctx, "Summarize the layout.", max_seconds=120).text)


@pytest.mark.parametrize("receipt", ["names_its_store", "names_another_store", "names_none"])
def test_a_start_binds_the_store_its_receipt_names(tmp_path, monkeypatch, receipt):
    registry, engine = _delegating(tmp_path, monkeypatch, store="" if receipt == "names_none" else "store-a")
    engine.replace_at_post = "store-b" if receipt == "names_another_store" else ""
    payload = _start(registry)
    assert payload["status"] == "started", payload
    assert engine.posts[-1][2] == "1", "every start opts into the store identity"
    bound = {"names_its_store": "store-a", "names_another_store": "store-b", "names_none": ""}[receipt]
    assert current.run(tmp_path, payload["run_id"]).daemon_store_id == bound
    requested = c.invocation_record(tmp_path, payload["invocation_id"])
    assert requested["daemon_store_id"] == ""
    assert requested["store_identity_unproven"] is True


@pytest.mark.parametrize("serving", ["store-a", "store-b", ""])
def test_a_retry_replays_its_key_only_into_the_recording_store(tmp_path, monkeypatch, serving):
    registry, engine = _delegating(tmp_path, monkeypatch)
    engine.lose = 1
    lost = _start(registry)
    token = lost["pending_invocation_id"]
    requested = c.invocation_record(tmp_path, token)
    assert requested["daemon_store_id"] == ""
    assert requested["store_identity_unproven"] is True
    (accepted, owner), = engine.runs.items()  # the first POST was accepted; only its reply was lost
    assert owner == ("store-a", token)
    engine.store = serving
    payload = _start(registry, retry_of=token)
    assert list(engine.runs) == [accepted], "exactly one run was ever accepted"
    assert payload["reason"] == "invocation_store_unproven", payload
    assert len(engine.posts) == 1, "nothing was re-sent before the POST receipt proves its store"
    assert c.invocation_record(tmp_path, token)["state"] == "pending"


@pytest.mark.parametrize("recorded,serving", [("store-a", "store-a"), ("store-a", "store-b"), ("", "store-b"),
                                             ("store-a", "")])  # a replacement that names no store
def test_the_recovery_sweep_replays_only_into_the_recording_store(tmp_path, monkeypatch, recorded, serving):
    registry, engine = _delegating(tmp_path, monkeypatch, store=recorded)
    engine.lose = 1
    token = _start(registry)["pending_invocation_id"]
    (accepted, _owner), = engine.runs.items()  # accepted in the recording store; only its reply was lost
    engine.store = serving
    outcomes = c.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=engine.gateway, replay_pending=lambda: True)
    assert len(engine.posts) == 1
    assert list(engine.runs) == [accepted], "the unknown POST outcome is retained without replay"
    outcome, = [row for row in outcomes if row.get("invocation_id") == token]
    assert (outcome["action"], outcome["reason"]) == ("invocation_retained", "invocation_store_unproven")
    assert [record["invocation_id"] for record in c.pending_invocations(tmp_path)] == [token]


def test_cached_pending_projection_keeps_store_facts_from_its_source_row(tmp_path):
    from ouroboros.delegate_pending import current_rows, pending_invocations, replay_store_unproven

    source = {"type": c.START_REQUESTED, "invocation_id": "cached-start", "request": {"prompt": "hello"},
              "handshake_store_id": "store-a", "store_identity_unproven": True, "daemon_store_id": ""}
    old = pending_invocations(tmp_path, [source], materialize=False)
    for key in ("handshake_store_id", "store_identity_unproven", "daemon_store_id"):
        old[0].pop(key, None)  # cached by a body predating store identity, but its source row kept it
    projected, = current_rows(tmp_path, [{"request": source, "pending": old}])
    assert projected["handshake_store_id"] == "store-a" and projected["store_identity_unproven"] is True
    assert replay_store_unproven(projected, ""), "an unnamed replacement cannot masquerade as legacy admission"
    assert "handshake_store_id" not in old[0], "a reader doesn't mutate the cached source"


def test_identityless_engine_keeps_exact_legacy_replay(tmp_path, monkeypatch):
    registry, engine = _delegating(tmp_path, monkeypatch, store="")
    engine.lose = 1
    token = _start(registry)["pending_invocation_id"]
    payload = _start(registry, retry_of=token)
    assert payload["status"] == "started" and payload["idempotent_recovery"] is True
    assert len(engine.runs) == 1 and len(engine.posts) == 2
    assert engine.posts[0][0] == engine.posts[1][0] == token
    assert engine.posts[0][3] == engine.posts[1][3]


def test_receipt_bound_same_store_replay_remains_supported(tmp_path, monkeypatch):
    """A request with a recorded admitting store may still replay only there."""
    registry, engine = _delegating(tmp_path, monkeypatch)
    engine.lose = 1
    token = _start(registry)["pending_invocation_id"]
    row = c.invocation_record(tmp_path, token)
    row["store_identity_unproven"] = False
    row["daemon_store_id"] = "store-a"
    # Test the replay guard's receipt-bound positive path without changing the
    # first POST's historical row in the custody log.
    assert c.replay_store_unproven(row, "store-a") == ""
    assert c.replay_store_unproven(row, "store-b")


def test_observer_handshake_leaves_runtime_lock_available(tmp_path):
    entered, release = threading.Event(), threading.Event()
    gateway = SimpleNamespace(close=lambda: None)
    def connect():
        entered.set()
        assert release.wait(10)
        return gateway
    observer = runtime(tmp_path, connect)
    thread = threading.Thread(target=observer._observer_gateway)
    thread.start()
    assert entered.wait(10)
    try:
        assert observer.lock.acquire(timeout=1), "handshake blocked the body's control lock"
        observer.lock.release()
    finally:
        release.set()
        thread.join(10)
        observer._drop_observer_gateway()
    assert not thread.is_alive()
