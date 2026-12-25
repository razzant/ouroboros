"""Real engine-connections GET and custody writes, with only an in-memory engine and an isolated store."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import config, delegate_custody as custody, delegate_custody_current as current
from ouroboros import delegate_custody_reconcile as reconcile, remote_identity, remote_stops, store
from ouroboros.gateway import engine_connections

REF = {"kind": "remote", "connection": "owed-box", "ssh_host": "test-host", "engine_home": "/fixture/engine",
       "workspace": "/fixture/work", "store": "test-store", "principal": "SHA256:fixture/1000"}


@pytest.fixture
def held_start(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_ENGINE_CONNECTIONS", "[]")  # only the stop makes this removed engine visible
    monkeypatch.setattr(engine_connections, "_live_records", lambda: [])
    monkeypatch.setattr(remote_identity, "this_computer_name", lambda: "fixture")
    monkeypatch.setattr(custody, "_CUSTODY", {})
    monkeypatch.setattr(remote_stops, "grant_found", lambda *_a: None)
    monkeypatch.setattr(reconcile, "_mark_root_cost", lambda *_a: None)
    asked, listed = [], ["run-a"]
    reconcile_one = reconcile._reconcile_one

    def stop(_root, _gateway, entry, **_kw):
        assert remote_stops.owed(entry)
        asked.append(entry.run_id)  # no terminal read yet; its stop must stay visible
        return {"run_id": entry.run_id, "action": "cancelled"}

    monkeypatch.setattr(reconcile, "_reconcile_one", stop)
    assert custody.record_start_requested(
        tmp_path, run_id="", task_id="task-test", invocation_id="inv-test", idempotency_key="inv-test",
        request={"prompt": "test", "scope": {"kind": "project", "root": REF["workspace"]}}, route="codex",
        source="review_substrate_test", engine_ref=REF, daemon_store_id=REF["store"])
    [pending] = custody.pending_invocations(tmp_path)
    # Seed an actual posting phase and durable intent without a POST or Panic.
    phase = {"run_id": "", "invocation_id": pending["invocation_id"], "connection": REF["connection"]}
    assert custody.emit(tmp_path, custody.REMOTE_START_PHASE, {**phase, "phase": "staging"})
    assert custody.emit(tmp_path, custody.REMOTE_START_PHASE, {**phase, "phase": "posting", "expected_phase": "staging"})
    assert custody.emit(tmp_path, custody.CONTAINMENT_FAULT, {
        "run_id": "", "invocation_id": pending["invocation_id"], "task_id": pending["task_id"],
        "reason": remote_stops.PANIC_STOP_UNCONFIRMED})
    [pending] = custody.pending_invocations(tmp_path)
    assert pending["remote_start_phase"] == "posting" and remote_stops.owed(pending)
    gateway = SimpleNamespace(store_identity=REF["store"], engine_ref=REF, serves=lambda *_a: True,
                              task_group_members=lambda *_a, **_kw: (listed.copy(), {}))
    with TestClient(Starlette(routes=engine_connections.engine_connection_routes())) as client:
        yield SimpleNamespace(root=tmp_path, client=client, gateway=gateway, pending=pending, asked=asked, listed=listed,
                              reconcile_one=reconcile_one)


def _listing(world):
    response = world.client.get("/api/engine-connections")
    assert response.status_code == 200, response.text
    return response.json()


def _owed(world):
    data = _listing(world)
    assert data["stop_ledger_read"] is True, data
    [row] = data["connections"]
    assert row["name"] == REF["connection"] and row["removed"] is True
    return row["owed_stops"]


@pytest.mark.parametrize("reader", ["listing", "holdings"])
def test_engine_listing_keeps_a_single_snapshot_across_real_start_binding(held_start, monkeypatch, reader):
    world = held_start
    assert _owed(world) == {"runs": 0, "starts": 1}  # includes synthetic review-owned custody
    world.root.joinpath(*remote_stops.TUNNEL_HOME).mkdir(parents=True)
    old = ({"runs": 0, "starts": 1} if reader == "listing" else True)
    read = (lambda: _owed(world)) if reader == "listing" else (lambda: remote_stops.remote_holdings(world.root))
    with store.open_store(world.root, write=False) as txn:
        if txn.conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            pytest.skip("the ordered concurrent commit needs native WAL; other cases exercise the passive GET on this store")

    capture, crossed = current._capture_held, []
    with ThreadPoolExecutor(max_workers=1) as writer:
        def read_then_bind(txn, *args, **kwargs):
            rows = capture(txn, *args, **kwargs)
            if not crossed:  # held runs are captured, the same GET has not read the starts yet
                crossed.append(writer.submit(remote_stops.resolve_owed_start, world.root, world.gateway,
                                             world.pending).result(timeout=10))
            return rows

        monkeypatch.setattr(current, "_capture_held", read_then_bind)
        assert read() == old  # at this snapshot the pending start did not vanish into the new run
    assert crossed[0][0]["run_id"] == "run-a" and world.asked == ["run-a"]
    assert _owed(world) == {"runs": 1, "starts": 0}  # next GET sees the complete transfer


@pytest.mark.parametrize("refused_run", ["run-a", "run-b", "missing-named-job"])
def test_engine_listing_keeps_the_start_until_every_found_stop_is_durable(held_start, monkeypatch, refused_run):
    world = held_start
    world.listed.append("run-b")
    pending = dict(world.pending)
    if refused_run == "missing-named-job":
        pending["accepted_job"] = refused_run

    emit, refused = custody.emit, {refused_run}

    def write(root, kind, facts, **kwargs):
        if kind == custody.CONTAINMENT_FAULT and facts.get("run_id") in refused:
            return False
        return emit(root, kind, facts, **kwargs)

    monkeypatch.setattr(custody, "emit", write)
    result, *_attempts = remote_stops.resolve_owed_start(world.root, world.gateway, pending)
    assert result["action"] == "invocation_retained"
    named = refused_run == "missing-named-job"
    if named:
        assert result["reason"] == "accepted_start_unavailable"
        assert _owed(world) == {"runs": 2, "starts": 1}  # two known runs, another independently named job
        assert world.asked == ["run-a", "run-b"]
        world.listed.append(refused_run)
    else:
        assert result["reason"] == "remote_run_stop_unwritten" and result["unwritten_runs"] == [refused_run]
        assert _owed(world) == {"runs": 1, "starts": 1}  # the failure cannot consume the pending invocation
        assert world.asked == [run for run in world.listed if run != refused_run]
    assert custody.pending_invocations(world.root)
    refused.clear()
    remote_stops.resolve_owed_start(world.root, world.gateway, pending, attempted=set(world.asked))
    assert not custody.pending_invocations(world.root)
    assert _owed(world) == {"runs": len(world.listed), "starts": 0} and sorted(world.asked) == sorted(world.listed)


@pytest.mark.parametrize("obstruction", ["unbound", "unreadable", "foreign", "alias", "store", "first_read_fails"])
def test_owed_start_attempts_only_its_durable_members_over_the_normal_cancel_path(held_start, monkeypatch, obstruction):
    """The sweep reuses its prior attempts. An unreadable identity or refusal is no whole-start verdict."""
    from ouroboros import delegate_accepted

    w = held_start
    w.listed.append("run-b")
    listed = w.gateway.task_group_members
    w.gateway.task_group_members = lambda *a, **kw: (
        pytest.fail("another store was queried") if obstruction == "store" else listed(*a, **kw))
    monkeypatch.setattr(reconcile, "_reconcile_one", w.reconcile_one)
    def get_run(run):
        if obstruction == "first_read_fails" and run == "run-a":
            raise OSError("unreadable gateway response for just this member")
        return {"runId": run, "state": "running"}

    w.gateway.get_run = get_run
    w.gateway.cancel_run = lambda run, **_: w.asked.append(run) or {"accepted": True}
    if obstruction == "unbound":
        monkeypatch.setattr(delegate_accepted, "bind_started", lambda *_a, **_kw: SimpleNamespace(custody=None, durable=False))
    elif obstruction == "unreadable":
        read = current.run

        def damaged(root, run):
            if run == "run-b":
                raise OSError("one unreadable row")
            return read(root, run)

        monkeypatch.setattr(current, "run", damaged)
    elif obstruction == "foreign":
        assert custody.emit(w.root, custody.CONTAINMENT_FAULT, {
            "run_id": "run-b", "invocation_id": "different-invocation", "task_id": "outside",
            "reason": "other_work", "engine_ref": {**REF, "store": "another-store"}})
    elif obstruction == "alias":
        w.gateway.task_group_members = lambda *_a, **_kw: (["job-b", "run-b", "run-a"], {"job_runs": {"job-b": "run-b"}})
    elif obstruction == "store":
        w.gateway.store_identity = "different-store"
    outcomes = remote_stops.resolve_owed_start(w.root, w.gateway, w.pending,
                                               attempted={"job-b"} if obstruction == "alias" else set())
    expected = {"unbound": ["run-a", "run-b"], "unreadable": ["run-a"], "foreign": ["run-a"],
                "alias": ["run-a"], "store": [], "first_read_fails": ["run-b"]}
    assert w.asked == expected[obstruction]
    retained = obstruction not in {"alias", "first_read_fails"}
    assert bool(custody.pending_invocations(w.root)) is retained
    assert any(row["action"] == "invocation_retained" for row in outcomes) is retained


@pytest.mark.parametrize("legacy", [True, False], ids=["store-unrecorded", "store-replaced"])
def test_owed_start_cannot_be_cancelled_without_its_recorded_store(held_start, legacy):
    w = held_start
    pending = dict(w.pending)
    if legacy:
        pending.update(daemon_store_id="", engine_ref={**REF, "store": ""})
    else:
        w.gateway.store_identity = "another-store"
    w.gateway.task_group_members = lambda *_a, **_kw: pytest.fail("store is not proven")
    [result] = remote_stops.resolve_owed_start(w.root, w.gateway, pending)
    assert (result["action"], result["reason"]) == (
        "invocation_retained", "remote_store_unrecorded" if legacy else "remote_engine_changed")
    assert not w.asked and _owed(w) == {"runs": 0, "starts": 1}


def test_engine_listing_discloses_the_snapshot_read_failure(held_start, monkeypatch):
    assert _owed(held_start) == {"runs": 0, "starts": 1}

    def unreadable(*_args):
        raise OSError("unreadable")

    monkeypatch.setattr(current, "_capture_held", unreadable)
    data = _listing(held_start)
    assert data["stop_ledger_read"] is False and data["connections"] == []
