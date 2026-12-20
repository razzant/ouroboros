"""INV-B: the thread that answers workers runs only queue-bounded work.

The ~600 s custody block — skill-payload hashing, the orphaned-process reaper,
delegated-run reconciliation (gateway handshake, custody replays, registration
retirement) and the settled-terminal cursor — was measured at 11.6-17.6 s on a
healthy install and far longer on a sick one, all of it INLINE on the supervisor
loop thread, ahead of assignment and behind every worker ack.

It now runs on a daemon thread under a non-blocking module lock (busy => skip,
never queue), reads its CANDIDATES before it reads LIVENESS through one shared
live-owner source, and stops mutating the moment its loop generation ends —
reaching the daemon attach-only while a stop, restart or panic is in flight.

The ~300 s reconcile block (zombie heal over every stored task result, artifact
materialization of a healed row, the child-ref promotion walk over every child
drive) was the residual the invariant tolerated INLINE on the tick, and the
child-ref walk also sat inside the 20 s cancel sweep, holding that latch for its
whole length. Both ride the same off-loop shape now: own latch, own daemon
thread, marker stamped when the pass ENDS (issue #1230), generation token
re-read before every step. Every guard below is pinned in both directions.
"""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import pytest

@pytest.fixture(autouse=True)
def _fresh_custody_sweep_latch(monkeypatch):
    """The custody and reconcile latches are process-global and a pass may outlive the test
    that started it (the first tick of any real loop starts one): every test here gets its
    own latches, so a busy one left behind by another test can neither skip this sweep nor
    be released by it."""
    import threading

    from ouroboros import server_maintenance

    monkeypatch.setattr(server_maintenance, "_CUSTODY_SWEEP_LOCK", threading.Lock())
    monkeypatch.setattr(server_maintenance, "_RECONCILE_SWEEP_LOCK", threading.Lock())


def _track_threads(monkeypatch) -> list:
    """Capture the threads the tick starts so a test can join them."""
    from ouroboros import server_maintenance as sm

    threads: list = []

    def tracked(**kwargs):
        thread = threading.Thread(**kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(sm, "threading", SimpleNamespace(Thread=tracked))
    return threads


@pytest.fixture
def quiet_tick(tmp_path, monkeypatch):
    """The 600 s cadence alone: no 20 s sweep, no daemon latch, no live owners."""
    from ouroboros import claudexor_daemon as daemon_mod
    from ouroboros import post_task_checkpoint, server_maintenance as sm, subscription_census
    from supervisor import active_activity, queue, workers

    monkeypatch.setattr(sm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sm, "_LAST_CANCEL_INTENT_SWEEP", [time.time()])
    monkeypatch.setitem(subscription_census._PASS, "dispatched", time.time())  # its own cadence: not this fixture's
    monkeypatch.setattr(sm, "_installed_skill_names", lambda: None)
    # Not this fixture's duty: the real child's own thread would outlive the test (it has its own tests).
    monkeypatch.setattr(sm, "_tick_maintenance_child", lambda: None)
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(post_task_checkpoint, "POST_TASK_SYNTHESIS_INFLIGHT", {})
    monkeypatch.setattr(active_activity, "_DIRECT_ACTIVITY_REGISTRY",
                        active_activity.DirectActivityRegistry())
    monkeypatch.setattr(daemon_mod, "get_owned_daemon", lambda: SimpleNamespace(
        clear_start_failure_latch=lambda *, cleared_by: False))
    return sm


@pytest.mark.parametrize("running,pending,started", [(True, False, True), (False, True, False), (False, False, False)])
def test_the_census_duty_starts_for_running_work_and_never_for_a_pending_only_queue(quiet_tick, monkeypatch, running,
                                                                                   pending, started):
    """The subscription census is due on running or direct actors (or a request), not on queued work alone; cold
    custody keeps its own predicate."""
    from ouroboros import claudexor_daemon, subscription_census
    from supervisor import queue

    sm = quiet_tick
    threads = _track_threads(monkeypatch)
    monkeypatch.setitem(subscription_census._PASS, "dispatched", 0.0)
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda: True)
    monkeypatch.setattr(subscription_census, "refresh", lambda **_kw: "stubbed")  # the pass itself is not this test's
    monkeypatch.setattr(sm, "_LAST_COLD_CUSTODY_SWEEP", [time.time()])
    monkeypatch.setattr(queue, "RUNNING", {"run": {"task": {"id": "run"}}} if running else {})
    monkeypatch.setattr(queue, "PENDING", [{"id": "queued", "type": "task"}] if pending else [])
    sm._periodic_supervisor_maintenance([time.time()], [time.time()])
    for thread in threads:
        thread.join(5)
    assert ("subscription-census" in [thread.name for thread in threads]) is started


def test_a_slow_custody_block_never_holds_the_loop_tick(quiet_tick, monkeypatch):
    """The tick that STARTS the block returns at once, so the drain, the fence
    acks and assignment keep running while the block is still inside its reap;
    a second tick while the first is busy SKIPS — no second pass, no queue."""
    from ouroboros import process_custody as pc

    sm = quiet_tick
    threads = _track_threads(monkeypatch)
    entered, release = threading.Event(), threading.Event()

    def slow_reap(root, **kwargs):
        entered.set()
        assert release.wait(5), "the test must release the custody block"
        return []

    monkeypatch.setattr(pc, "reap_orphaned_processes", slow_reap)
    monkeypatch.setattr(sm, "_reconcile_delegated_runs", lambda live, **kwargs: None)
    monkeypatch.setattr(sm, "_cursor_refresh_settled_terminals", lambda *a, **kwargs: None)
    try:
        started = time.monotonic()
        sm._periodic_supervisor_maintenance([0.0], [time.time()])
        tick = time.monotonic() - started
        assert entered.wait(5), "the custody block really ran"
        assert tick < 2.0, f"the loop tick waited {tick:.1f}s for the custody block"
        assert not release.is_set(), "the block is still in flight"
        sm._periodic_supervisor_maintenance([0.0], [time.time()])
        assert len([t for t in threads if t.name == "custody-maintenance"]) == 1, [t.name for t in threads]
    finally:
        release.set()
        for thread in threads:
            thread.join(5)
    assert all(not thread.is_alive() for thread in threads)
    assert not sm._CUSTODY_SWEEP_LOCK.locked(), "the block released its latch in finally"


def test_the_reaper_reads_its_candidates_before_it_reads_liveness(tmp_path, monkeypatch):
    """A task assigned WHILE the reaper reads its ledger is not reaped.

    Off the loop thread nothing serializes assignment against the sweep any more,
    so a snapshot taken BEFORE the ledger read would reap a process whose owner was
    admitted in that window. Candidates first, liveness second: a candidate exists
    => its owner was registered earlier, so absence from the LATER snapshot is real.
    """
    from ouroboros import platform_layer, process_custody as pc

    live: set[str] = set()
    entry = {"pid": 424242, "pgid": 0, "scope": "task", "owner_task": "late-task",
             "purpose": "task:late-task", "session_id": pc._SESSION_ID}
    killed: list = []

    def reading_the_ledger(root, strict=False):
        live.add("late-task")  # admitted under _queue_lock while the ledger is read
        return True, [dict(entry)], []

    monkeypatch.setattr(pc, "_fingerprint_matches", lambda row: True)
    monkeypatch.setattr(pc, "_service_group_survives_leader", lambda row: False)
    monkeypatch.setattr(pc, "_rewrite_ledger", lambda *a, **kwargs: None)
    monkeypatch.setattr(platform_layer, "kill_pid_tree",
                        lambda pid, **kwargs: killed.append(pid))
    monkeypatch.setattr(pc, "_read_ledger_records", reading_the_ledger)

    assert pc.reap_orphaned_processes(tmp_path, running_task_ids=lambda: set(live)) == []
    assert killed == [], "the owner was admitted before the decision was taken"

    live.clear()
    monkeypatch.setattr(pc, "_read_ledger_records",
                        lambda root, strict=False: (True, [dict(entry)], []))
    assert pc.reap_orphaned_processes(tmp_path, running_task_ids=lambda: set(live)) == [424242]
    assert killed == [424242], "an owner that really is gone is still reaped"


def test_the_delegated_reconciler_reads_its_candidates_before_it_reads_liveness(
    tmp_path, monkeypatch,
):
    """The same rule on the delegated surface: current custody reads may wait,
    and a run whose owner was admitted during that read is not an
    orphan. A set still means the same thing; None still means touch nothing."""
    from ouroboros import delegate_custody as dc
    from ouroboros import delegate_custody_current as current
    from ouroboros import delegate_custody_reconcile as dcr

    live: set[str] = set()
    run = dc.RunCustody(task_id="late-task", run_id="run-1", route_id="fixture", model="m")
    seen: list = []

    def reading_candidates(root):  # the open-only candidate read (``open_held_runs``)
        live.add("late-task")  # admitted while current candidates are read
        return {run.run_id: run}

    monkeypatch.setattr(dc, "pending_invocations", lambda root, rows=None: [])
    monkeypatch.setattr(dcr, "_reconcile_each", lambda root, runs, factory, **kwargs:
                        seen.append([c.run_id for c in runs]) or [])

    monkeypatch.setattr(current, "open_held_runs", reading_candidates)
    dc.reconcile_orphaned_runs(tmp_path, running_task_ids=lambda: set(live))
    assert seen == [[]], "a run whose owner was admitted during the read is spared"

    live.clear()
    monkeypatch.setattr(current, "open_held_runs", lambda root: {run.run_id: run})
    dc.reconcile_orphaned_runs(tmp_path, running_task_ids=lambda: set(live))
    assert seen[-1] == ["run-1"], "a genuinely orphaned run is still reconciled"

    assert dc.reconcile_orphaned_runs(tmp_path, running_task_ids=None) == []
    assert len(seen) == 2, "unknown liveness still touches nothing"


def test_both_custody_surfaces_and_the_cursor_refresh_share_one_live_source(
    quiet_tick, monkeypatch,
):
    """One live source, handed to all three consumers — two copies of "is the
    owner still running" is exactly how one surface reaps while its twin does not."""
    from ouroboros import process_custody as pc

    sm = quiet_tick
    threads = _track_threads(monkeypatch)
    seen: dict = {}
    monkeypatch.setattr(pc, "reap_orphaned_processes",
                        lambda root, **kw: seen.__setitem__("processes", kw.get("running_task_ids")) or [])
    monkeypatch.setattr(sm, "_reconcile_delegated_runs",
                        lambda live, **kwargs: seen.__setitem__("delegated", live))
    monkeypatch.setattr(sm, "_cursor_refresh_settled_terminals",
                        lambda live=None: seen.__setitem__("cursor", live))
    try:
        sm._periodic_supervisor_maintenance([0.0], [time.time()])
    finally:
        for thread in threads:
            thread.join(5)
    assert seen["processes"] is seen["delegated"] is seen["cursor"] is sm._live_task_ids


def test_the_one_live_source_names_every_owner_without_touching_disk(quiet_tick, tmp_path,
                                                                     monkeypatch):
    """RUNNING, busy worker slots, the direct-activity registry and in-flight
    post-task synthesis — the owners `queue.task_has_live_ownership` names, read
    from MEMORY only: the hot path may not pay a durable result load."""
    from ouroboros import post_task_checkpoint, task_results
    from supervisor import active_activity, queue, workers

    sm = quiet_tick
    monkeypatch.setattr(task_results, "load_task_result", lambda *a, **kw: pytest.fail(
        "the live-owner snapshot must not read a durable result"))
    queue.RUNNING["queue-live"] = {"task": {"id": "queue-live"}}
    workers.WORKERS[3] = SimpleNamespace(busy_task_id="worker-live")
    active_activity.get_direct_activity_registry().register("native-live", 1)
    post_task_checkpoint.POST_TASK_SYNTHESIS_INFLIGHT[(str(tmp_path.resolve()), "post-live")] = None

    assert sm._live_task_ids() == {"queue-live", "worker-live", "native-live", "post-live"}


def test_a_closed_generation_stops_the_sweep_before_its_next_mutation(quiet_tick, monkeypatch):
    """The block outlives the loop that started it, so it re-reads the
    per-generation token before EVERY mutation and stops; an OPEN generation runs
    the whole pass. The latch is released either way."""
    from ouroboros import process_custody as pc

    sm = quiet_tick
    done: list = []
    stop = threading.Event()
    monkeypatch.setattr(pc, "reap_orphaned_processes",
                        lambda root, **kw: done.append("reap") or stop.set() or [])
    monkeypatch.setattr(sm, "_reconcile_delegated_runs", lambda live, **kw: done.append("reconcile"))
    monkeypatch.setattr(sm, "_cursor_refresh_settled_terminals", lambda live=None: done.append("cursor"))
    monkeypatch.setattr(sm, "_prune_worktrees", lambda: done.append("worktrees"))
    monkeypatch.setattr(sm, "_prune_delegated_snapshots", lambda: done.append("snapshots"))
    monkeypatch.setattr(sm, "_prune_engine_runtimes", lambda: done.append("engine"))
    monkeypatch.setattr(sm, "_prune_review_checkouts", lambda stop_event=None: done.append("review_checkouts"))

    assert sm._CUSTODY_SWEEP_LOCK.acquire(blocking=False)
    sm._run_periodic_custody_sweep(stop)
    assert done == ["reap"], "the generation ended mid-pass: nothing further mutates"
    assert not sm._CUSTODY_SWEEP_LOCK.locked()

    done.clear()
    monkeypatch.setattr(pc, "reap_orphaned_processes", lambda root, **kw: done.append("reap") or [])
    assert sm._CUSTODY_SWEEP_LOCK.acquire(blocking=False)
    sm._run_periodic_custody_sweep(threading.Event())
    assert done == ["reap", "reconcile", "cursor", "worktrees", "snapshots", "engine", "review_checkouts"], \
        "an open generation runs every step, the working copies' retirers after the delegated runs"

    done.clear()
    closed = threading.Event()
    closed.set()
    assert sm._CUSTODY_SWEEP_LOCK.acquire(blocking=False)
    sm._run_periodic_custody_sweep(closed)
    assert done == [], "a generation already closed at thread start mutates nothing"
    assert not sm._CUSTODY_SWEEP_LOCK.locked()


def test_a_raising_reap_still_reaches_the_delegated_reconcile_and_a_clean_pass_runs_it_once(quiet_tick, monkeypatch):
    """A boot runs no delegated reconcile, so the periodic pass's is its generation's only one: each step of the
    pass has its own guard, and a reap that keeps raising is named in its own row without skipping the reconcile
    or the cursor refresh after it. A clean pass runs the reconcile once and clears the reap's streak."""
    from ouroboros import process_custody as pc

    sm = quiet_tick
    done: list = []

    def failing_reap(root, **kw):
        done.append("reap")
        raise RuntimeError("fixture: the reaper cannot read its ledger")

    monkeypatch.setattr(sm, "_STEP_FAILURES", {})
    monkeypatch.setattr(pc, "reap_orphaned_processes", failing_reap)
    monkeypatch.setattr(sm, "_reconcile_delegated_runs", lambda live, **kw: done.append("reconcile"))
    monkeypatch.setattr(sm, "_cursor_refresh_settled_terminals", lambda live=None: done.append("cursor"))
    for name in ("_prune_worktrees", "_prune_delegated_snapshots", "_prune_engine_runtimes"):
        monkeypatch.setattr(sm, name, lambda: None)
    monkeypatch.setattr(sm, "_prune_review_checkouts", lambda stop_event=None: None)

    for streak in (1, 2):
        done.clear()
        assert sm._CUSTODY_SWEEP_LOCK.acquire(blocking=False)
        sm._run_periodic_custody_sweep(threading.Event())
        assert done == ["reap", "reconcile", "cursor"], "the failing step skips none of the others"
        assert sm._STEP_FAILURES.get("reap_orphaned_processes") == streak, "the row names the step that died"
        assert not {"reconcile_delegated_runs", "cursor_refresh_settled_terminals"} & set(sm._STEP_FAILURES)
        assert not sm._CUSTODY_SWEEP_LOCK.locked()

    done.clear()
    monkeypatch.setattr(pc, "reap_orphaned_processes", lambda root, **kw: done.append("reap") or [])
    assert sm._CUSTODY_SWEEP_LOCK.acquire(blocking=False)
    sm._run_periodic_custody_sweep(threading.Event())
    assert done == ["reap", "reconcile", "cursor"] and "reap_orphaned_processes" not in sm._STEP_FAILURES


def test_a_failing_read_below_the_real_reconcile_and_cursor_steps_is_named_failed_then_recovered(
        quiet_tick, monkeypatch, caplog):
    """The real reconcile and cursor helpers let a failed pass reach the step guard: a custody read that raises
    below either is named failed in its own row, and the next pass whose read answers names it recovered."""
    import logging

    from ouroboros import delegate_custody, delegate_recovery, delegate_terminal, process_custody as pc

    sm = quiet_tick
    answers = {"reconcile": [OSError("fixture: the custody store cannot be read"), []],
               "cursor": [OSError("fixture: the settled rows cannot be read"), 0]}

    def lower_read(name):
        def read(*args, **kwargs):
            answer = answers[name].pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return read

    monkeypatch.setattr(sm, "_STEP_FAILURES", {})
    monkeypatch.setattr(pc, "reap_orphaned_processes", lambda root, **kw: [])
    monkeypatch.setattr(delegate_custody, "reconcile_orphaned_runs", lower_read("reconcile"))
    monkeypatch.setattr(delegate_terminal, "refresh_recently_settled_terminals", lower_read("cursor"))
    for name in ("recoverable_handles", "continuation_handles"):
        monkeypatch.setattr(delegate_recovery, name, lambda *a: set())
    for name in ("_prune_worktrees", "_prune_delegated_snapshots", "_prune_engine_runtimes"):
        monkeypatch.setattr(sm, name, lambda: None)
    monkeypatch.setattr(sm, "_prune_review_checkouts", lambda stop_event=None: None)
    steps = ("reconcile_delegated_runs", "cursor_refresh_settled_terminals")

    with caplog.at_level(logging.INFO, logger=sm.log.name):
        assert sm._CUSTODY_SWEEP_LOCK.acquire(blocking=False)
        sm._run_periodic_custody_sweep(threading.Event())
        assert {step: sm._STEP_FAILURES.get(step) for step in steps} == dict.fromkeys(steps, 1)
        for step in steps:
            assert any(f"Periodic custody step {step} failed (failure 1 in a row)" in record.getMessage()
                       for record in caplog.records if record.levelno == logging.WARNING), step
        assert sm._CUSTODY_SWEEP_LOCK.acquire(blocking=False)
        sm._run_periodic_custody_sweep(threading.Event())
    assert not set(steps) & set(sm._STEP_FAILURES) and answers == {"reconcile": [], "cursor": []}
    for step in steps:
        assert any(f"{step} recovered after 1 failure(s)" in record.getMessage() for record in caplog.records), step


_RECEIPT_STEP = "cursor_refresh_settled_terminals"


@pytest.fixture
def receipt_sweep(quiet_tick, monkeypatch):
    """The real periodic cursor's guard and one later step, with unrelated duties doubled."""
    from ouroboros import claudexor_exit_facts, process_custody, process_scope, terminal_projection

    sm = quiet_tick
    later_steps = []
    monkeypatch.setattr(sm, "_STEP_FAILURES", {})
    monkeypatch.setattr(terminal_projection, "reconcile_terminal_projections", lambda root: None)
    monkeypatch.setattr(process_custody, "reap_orphaned_processes", lambda *a, **kw: [])
    monkeypatch.setattr(process_scope, "settle_task_scopes", lambda *a: None)
    monkeypatch.setattr(sm, "_reconcile_delegated_runs", lambda *a, **kw: None)
    monkeypatch.setattr(claudexor_exit_facts, "refresh_route_health", lambda: later_steps.append("route_health"))
    for name in ("_prune_worktrees", "_prune_delegated_snapshots", "_prune_engine_runtimes",
                 "_release_finished_scratch", "_prune_review_checkouts", "_record_engine_pass"):
        monkeypatch.setattr(sm, name, lambda *a, **kw: None)

    def run_pass():
        latch = sm._CUSTODY_SWEEP_LOCK
        assert latch.acquire(blocking=False)
        sm._run_periodic_custody_sweep(threading.Event())
        assert not latch.locked()

    return sm, run_pass, later_steps


@pytest.mark.parametrize("fault", ["unreadable", "uninspectable"])
def test_settled_receipt_store_failure_streak_survives_handoff(receipt_sweep, tmp_path, monkeypatch, caplog, fault):
    """Only a successful storage read, even an empty one, recovers the periodic step."""
    import errno
    import logging
    from contextlib import nullcontext

    from ouroboros import delegate_terminal, store

    sm, run_pass, later_steps = receipt_sweep
    step = _RECEIPT_STEP
    path = store.store_path(tmp_path)
    path.parent.mkdir(exist_ok=True)
    bad_bytes = b"not a database at all, but someone's bytes" * 4
    path.write_bytes(bad_bytes)

    def step_logs():
        return [record for record in caplog.records if step in record.getMessage()]

    def unavailable(*args):
        raise OSError(errno.EMFILE, "fixture: can't inspect the database header")

    with caplog.at_level(logging.INFO, logger=sm.log.name):
        with monkeypatch.context() as patch:
            error = store.StoreLost
            if fault == "uninspectable":
                patch.setattr(store, "header_tier", unavailable)
                error = store.StoreBusy
            for streak in (1, 2):
                run_pass()
                assert sm._STEP_FAILURES == {step: streak}
            assert [record.exc_info[0] for record in step_logs()] == [error, error]
            assert all(record.levelno == logging.WARNING for record in step_logs())

        # Use each real planned state at the same address, without changing the streak.
        damaged = tmp_path / "damaged.sqlite"
        path.rename(damaged)
        with store.importing(tmp_path):
            assert delegate_terminal.refresh_recently_settled_terminals(tmp_path) == 0
            run_pass()
            assert sm._STEP_FAILURES == {step: 2}
        retired = path.with_name(path.name + ".exported-20261213T000000Z")
        retired.touch()
        assert delegate_terminal.refresh_recently_settled_terminals(tmp_path) == 0
        run_pass()
        assert sm._STEP_FAILURES == {step: 2} and len(step_logs()) == 2
        retired.rename(tmp_path / "retired.sqlite")

        try:
            with store.open_store(tmp_path, write=True):
                pass  # publish a real, empty database
            # Ordinary readers can use this same database throughout each transition.
            for phase in (store.PUBLISHED, store.EXPORTING, store.RETIRED):
                with store.open_store(tmp_path, write=True, service=True) as txn:
                    txn.set_meta("phase", phase)
                with store.importing(tmp_path) if phase == store.PUBLISHED else nullcontext():
                    with store.open_store(tmp_path, write=False) as txn:
                        assert txn.phase() == phase
                    assert path.is_file() and delegate_terminal.refresh_recently_settled_terminals(tmp_path) == 0
                    run_pass()
                    assert sm._STEP_FAILURES == {step: 2} and len(step_logs()) == 2
            with store.open_store(tmp_path, write=True, service=True) as txn:
                txn.set_meta("phase", store.PUBLISHED)
            assert path.is_file() and delegate_terminal.refresh_recently_settled_terminals(tmp_path) == 0
            run_pass()
            assert not sm._STEP_FAILURES
        finally:
            store.close_connections(path)

    assert later_steps == ["route_health"] * 8
    assert len(step_logs()) == 3 and "recovered after 2 failure(s)" in step_logs()[-1].getMessage()
    assert damaged.read_bytes() == bad_bytes


def test_published_only_observes_import_before_probing_even_without_a_root(tmp_path, monkeypatch):
    from ouroboros import store

    root = tmp_path / "not-yet-created"
    with store.open_store(root, write=False, published_only=True) as txn:
        assert txn.task_ids() == [] and not root.exists()
    monkeypatch.setattr(store, "probe", lambda _root: pytest.fail("known import must not probe the store"))
    with store.importing(root), pytest.raises(store.StoreMigrating):
        with store.open_store(root, write=False, published_only=True):
            pytest.fail("an importing store cannot answer empty")
    assert not root.exists()


@pytest.mark.parametrize("phase", ["exporting", "retired"])
def test_receipt_sweep_does_not_prepare_a_handoff_with_or_without_readers(receipt_sweep, tmp_path, monkeypatch, phase):
    import json

    from ouroboros import store
    from tests.test_store import publish

    sm, run_pass, _ = receipt_sweep
    # Keep the database in WAL, modeling the interval after the phase commits and before its owner closes it.
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "WAL")
    path = publish(tmp_path)
    try:
        with store.open_store(tmp_path, write=True) as txn:
            txn.conn.execute("UPDATE meta SET value=? WHERE key='phase'", (json.dumps(phase),))
        assert store.wal_file(path)
        sm._STEP_FAILURES[_RECEIPT_STEP] = 2
        with store.connection(path, store.TIER_ENFORCED) as conn, store.transaction(conn, write=False):
            assert store.Txn(conn).phase() == phase
            run_pass()
            assert sm._STEP_FAILURES == {_RECEIPT_STEP: 2}
            assert conn.in_transaction and store.Txn(conn).phase() == phase
        run_pass()  # The result stays neutral, but the observer must not convert the now-quiescent WAL either.
        assert sm._STEP_FAILURES == {_RECEIPT_STEP: 2} and store.wal_file(path)
        # The actual handoff owner can still close the observer's cached handles and leave a standalone file.
        store.prepare_handoff(path, store.TIER_ENFORCED)
        assert not store.wal_file(path)
        with pytest.raises(store.StoreRetired), store.open_store(tmp_path, write=True):
            pytest.fail("an ordinary writer cannot cross the export phase")
    finally:
        store.close_connections(path)


@pytest.mark.parametrize("stage", ["snapshot", "result"])
def test_receipt_sweep_yields_if_handoff_starts_after_the_due_read(
        receipt_sweep, tmp_path, monkeypatch, caplog, stage):
    import json
    import logging

    from ouroboros import delegate_terminal, store, task_results
    from tests.test_delegate_sweep_refresh import _emit_settled, _emit_started, _receipts, _stale_terminal_result

    sm, run_pass, later = receipt_sweep
    _emit_started(tmp_path, "run-1", "owner")
    _stale_terminal_result(tmp_path, "owner", delegated_runs_unreconciled=["run-1"])
    _emit_settled(tmp_path, "run-1", "owner")
    assert _receipts(tmp_path) == ["owner"]
    snapshot, read = delegate_terminal.custody_audit_snapshot, task_results.read_document
    step = _RECEIPT_STEP
    sm._STEP_FAILURES[step] = 2
    reached = []

    def export_before_snapshot(root):
        reached.append("snapshot")  # the due query already returned a real eligible row
        with store.open_store(root, write=True) as txn:
            # Model the seam between publication of EXPORTING and its owner's physical handoff.
            txn.conn.execute("UPDATE meta SET value=? WHERE key='phase'", (json.dumps(store.EXPORTING),))
        return snapshot(root)

    def import_before_result(root, tid, **kwargs):
        reached.append("result")
        with store.importing(root):
            return read(root, tid, **kwargs)

    with caplog.at_level(logging.INFO, logger=sm.log.name):
        with monkeypatch.context() as patch:
            patch.setattr(store, "prepare_handoff", lambda *a, **kw: pytest.fail("the observer joined handoff"))
            if stage == "snapshot":
                patch.setattr(delegate_terminal, "custody_audit_snapshot", export_before_snapshot)
            else:
                patch.setattr(task_results, "read_document", import_before_result)
            run_pass()
        assert reached == [stage] and sm._STEP_FAILURES == {step: 2}
        assert not [record for record in caplog.records if step in record.getMessage()]
        if stage == "snapshot":
            with store.open_store(tmp_path, write=True, service=True) as txn:
                txn.set_meta("phase", store.PUBLISHED)
        assert _receipts(tmp_path) == ["owner"]
        assert task_results.load_task_result(tmp_path, "owner")["delegated_runs_unreconciled"] == ["run-1"]
        run_pass()

    assert not sm._STEP_FAILURES and _receipts(tmp_path) == []
    assert later == ["route_health"] * 2


@pytest.mark.parametrize("boundary", ["signed-result", "locked-signature"])
def test_receipt_sweep_reports_exact_ownership_store_failure(receipt_sweep, tmp_path, monkeypatch, caplog, boundary):
    from ouroboros import store, task_results, task_store
    from supervisor import queue
    from tests.test_delegate_sweep_refresh import _emit_settled, _emit_started, _receipts, _stale_terminal_result

    sm, run_pass, later = receipt_sweep
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    broken, healthy = "t-broken", "t-healthy"
    for tid in (broken, healthy):
        run_id = f"run-{tid}"
        _emit_started(tmp_path, run_id, tid)
        _stale_terminal_result(tmp_path, tid, delegated_runs_unreconciled=[run_id])
        _emit_settled(tmp_path, run_id, tid)
    with store.open_store(tmp_path, write=False) as txn:
        revision = txn.get_row("delegated_runs", broken)["cost_revision"]
    assert revision > 0
    read, signature = task_results.read_document, task_store.signature
    fault = (store.StoreLost("fixture: signed owner result is unreadable") if boundary == "signed-result"
             else store.StoreBusy("fixture: signature read under Q refused", reason="contention"))

    def fail_signed_read(root, tid, **kwargs):
        if tid == broken and kwargs.get("signed"):
            assert not queue._queue_lock._is_owned()
            raise fault
        return read(root, tid, **kwargs)

    def fail_locked_signature(root, tid, *, txn=None):
        if tid == broken and queue._queue_lock._is_owned():
            assert store._WAIT_BUDGET.get() == 0
            raise fault
        return signature(root, tid, txn=txn)

    step = _RECEIPT_STEP
    sm._STEP_FAILURES[step] = 1
    with monkeypatch.context() as patch:
        if boundary == "signed-result":
            patch.setattr(task_results, "read_document", fail_signed_read)
        else:
            patch.setattr(task_store, "signature", fail_locked_signature)
        # Existing consumers still receive the conservative answer; the cursor diagnoses the exact error.
        assert queue.task_has_live_ownership(broken) is True
        run_pass()
        assert sm._STEP_FAILURES == {step: 2}
        assert any(record.exc_info and record.exc_info[1] is fault and step in record.getMessage()
                   for record in caplog.records)
        assert task_results.load_task_result(tmp_path, healthy)["delegated_runs_unreconciled"] == []
        assert _receipts(tmp_path) == [broken]
        with store.open_store(tmp_path, write=False) as txn:
            assert txn.get_row("delegated_runs", broken)["cost_revision"] == revision
    assert queue.task_has_live_ownership(broken) is False
    run_pass()
    assert not sm._STEP_FAILURES and _receipts(tmp_path) == []
    assert later == ["route_health"] * 2


@pytest.mark.parametrize("stage", ["invocation", "obligations", "cost-store", "cost-other"])
def test_secondary_receipt_reads_do_not_turn_current_store_failures_into_recovery(
        receipt_sweep, tmp_path, monkeypatch, caplog, stage):
    from ouroboros import delegate_bootstrap_identity, delegate_custody as dc, delegate_custody_current as current
    from ouroboros import delegate_invocation, store, task_results
    from supervisor import queue
    from tests.test_delegate_sweep_refresh import _emit_settled, _emit_started, _receipts, _stale_terminal_result

    sm, run_pass, later = receipt_sweep
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *a, **kw: False)
    tid, iid = "t-broken", "initial-broken"
    assert not delegate_bootstrap_identity.claim_initial_invocation(tmp_path, tid, {"invocation_id": iid})
    dc.record_start_requested(tmp_path, invocation_id=iid, task_id=tid, root_task_id=tid,
                              request={"prompt": "fixture"}, route="claude")
    for name in (tid, "t-healthy"):
        run_id = f"run-{name}"
        _emit_started(tmp_path, run_id, name, **({"invocation_id": iid} if name == tid else {}))
        _stale_terminal_result(tmp_path, name, delegated_runs_unreconciled=[run_id])
        _emit_settled(tmp_path, run_id, name)
    with store.open_store(tmp_path, write=False) as txn:
        revision = txn.get_row("delegated_runs", tid)["cost_revision"]
    assert revision > 0  # SETTLED owes monetary projection work as well as the closing-run ACK.
    failure = (ValueError("fixture: not a current-store read failure") if stage == "cost-other"
               else store.StoreBusy("fixture: the due row's secondary current-store read failed", reason="contention"))
    row_read, snapshot = store.Txn.get_row, current.task_snapshot

    def read_invocation(txn, table, key):
        if table == delegate_invocation.INVOCATIONS and key == iid:
            raise failure
        return row_read(txn, table, key)

    def read_snapshot(root, task_id="", *, root_task_id="", **kwargs):
        if (stage == "obligations" and task_id == tid) or (stage.startswith("cost-") and root_task_id == tid):
            raise failure
        return snapshot(root, task_id, root_task_id=root_task_id, **kwargs)

    sm._STEP_FAILURES[_RECEIPT_STEP] = 1
    with monkeypatch.context() as patch:
        if stage == "invocation":
            patch.setattr(store.Txn, "get_row", read_invocation)
        else:
            patch.setattr(current, "task_snapshot", read_snapshot)
        if not stage.startswith("cost-"):
            assert dc.task_execution_evidence(tmp_path, tid)["evidence_read_failed"]
        run_pass()
        assert task_results.load_task_result(tmp_path, "t-healthy")["delegated_runs_unreconciled"] == []
        if stage == "cost-other":
            assert not sm._STEP_FAILURES, "unavailable cost coverage alone is not a diagnostic store failure"
        else:
            assert sm._STEP_FAILURES == {_RECEIPT_STEP: 2}
            assert _receipts(tmp_path) == [tid]
            assert any(record.exc_info and record.exc_info[1] is failure
                       and _RECEIPT_STEP in record.getMessage() for record in caplog.records)
        if stage.startswith("cost-"):
            with store.open_store(tmp_path, write=False) as txn:
                assert txn.get_row("delegated_runs", tid)["cost_revision"] == revision
    run_pass()
    assert _receipts(tmp_path) == [] and not sm._STEP_FAILURES
    assert later == ["route_health"] * 2


@pytest.mark.parametrize("handoff_type", ["StoreMigrating", "StoreRetired"])
@pytest.mark.parametrize("first", ["handoff", "failure"])
def test_initial_due_row_reads_report_real_failure_over_handoff(receipt_sweep, tmp_path, monkeypatch, caplog,
                                                               handoff_type, first):
    import logging

    from ouroboros import delegate_terminal, store, task_results
    from tests.test_delegate_sweep_refresh import _emit_settled, _emit_started, _receipts, _stale_terminal_result

    sm, run_pass, later_steps = receipt_sweep
    broken, handing_off, healthy = ("t-1-failure", "t-2-handoff", "t-3-healthy") if first == "failure" else (
        "t-2-failure", "t-1-handoff", "t-3-healthy")
    for tid in (broken, handing_off, healthy):
        run_id = f"run-{tid}"
        _emit_started(tmp_path, run_id, tid)
        _stale_terminal_result(tmp_path, tid, delegated_runs_unreconciled=[run_id])
        _emit_settled(tmp_path, run_id, tid)
    assert _receipts(tmp_path) == sorted((broken, handing_off, healthy))

    real_read = task_results.read_document
    handoff = getattr(store, handoff_type)("fixture: planned handoff during the row read")
    failure = store.StoreBusy("fixture: due result body cannot be read", reason="contention")
    faults = {broken: failure, handing_off: handoff}

    def read(root, tid, **kwargs):
        if tid in faults:
            raise faults[tid]
        return real_read(root, tid, **kwargs)

    step = _RECEIPT_STEP
    with caplog.at_level(logging.INFO, logger=sm.log.name):
        with monkeypatch.context() as patch:
            patch.setattr(task_results, "read_document", read)
            assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, broken) is False
            run_pass()
            assert sm._STEP_FAILURES == {step: 1}
            assert task_results.load_task_result(tmp_path, healthy)["delegated_runs_unreconciled"] == []
            assert _receipts(tmp_path) == sorted((broken, handing_off))
            faults[broken] = handoff
            run_pass()  # neither a failure nor a successful pass while only planned handoffs remain
            assert sm._STEP_FAILURES == {step: 1}
            assert _receipts(tmp_path) == sorted((broken, handing_off))
        run_pass()  # the actual row reads work again; their receipts are now acknowledged

    assert not sm._STEP_FAILURES and _receipts(tmp_path) == []
    assert all(task_results.load_task_result(tmp_path, tid)["delegated_runs_unreconciled"] == []
               for tid in (broken, handing_off))
    assert later_steps == ["route_health"] * 3
    failed, recovered = [record for record in caplog.records if step in record.getMessage()]
    assert failed.levelno == logging.WARNING and failed.exc_info[1] is failure
    assert "recovered after 1 failure(s)" in recovered.getMessage()


@pytest.mark.parametrize("field", ["delegate_terminal_reconciliation", "subagent_envelope"],
                         ids=["disclosure-write", "execution-mirror-write"])
def test_due_receipt_write_failure_reaches_periodic_guard_and_keeps_ack_owed(receipt_sweep, tmp_path, monkeypatch, field):
    from ouroboros import delegate_terminal, store, task_results
    from tests.test_delegate_sweep_refresh import _emit_settled, _emit_started, _receipts, _stale_terminal_result

    sm, run_pass, later_steps = receipt_sweep
    for tid in ("t-broken", "t-healthy"):
        run_id = f"run-{tid}"
        _emit_started(tmp_path, run_id, tid)
        _stale_terminal_result(tmp_path, tid, delegated_runs_unreconciled=[run_id],
                               subagent_envelope={"execution_evidence": {"delegated_runs_settled": 0}})
        _emit_settled(tmp_path, run_id, tid)
    real_write = task_results.write_task_result

    def write(drive, tid, status, **kwargs):
        if tid == "t-broken" and field in kwargs:
            raise store.StoreBusy("fixture: receipt write refused", reason="contention")
        return real_write(drive, tid, status, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(task_results, "write_task_result", write)
        delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-broken")  # the direct caller is fail-soft
        run_pass()
        assert sm._STEP_FAILURES == {_RECEIPT_STEP: 1}
        assert _receipts(tmp_path) == ["t-broken"]
        assert task_results.load_task_result(tmp_path, "t-healthy")["delegated_runs_unreconciled"] == []
    run_pass()
    repaired = task_results.load_task_result(tmp_path, "t-broken")
    assert repaired["delegated_runs_unreconciled"] == [] and _receipts(tmp_path) == []
    assert repaired["subagent_envelope"]["execution_evidence"]["delegated_runs_settled"] == 1
    assert not sm._STEP_FAILURES and later_steps == ["route_health"] * 2


def test_a_stop_in_flight_makes_the_sweep_gateway_attach_only(tmp_path, monkeypatch):
    """ARCHITECTURE §9 / Process Custody Rule: an `ensure` between a stop request
    and the daemon stop starts the engine the teardown is about to end. A healthy
    generation may still start it; a stop, restart or panic makes the sweep attach-only."""
    from ouroboros import claudexor_daemon as daemon_mod
    from ouroboros import delegate_custody as dc
    from ouroboros import delegate_recovery, server_maintenance as sm
    from supervisor import queue

    monkeypatch.setattr(sm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(delegate_recovery, "recoverable_task_ids", lambda root: set())
    used: list = []
    monkeypatch.setattr(daemon_mod, "ensure_owned_gateway",
                        lambda **kwargs: used.append(("ensure", kwargs)) or SimpleNamespace())
    monkeypatch.setattr(daemon_mod, "read_owned_gateway",
                        lambda: used.append(("attach", {})) or SimpleNamespace())
    monkeypatch.setattr(dc, "reconcile_orphaned_runs",
                        lambda root, **kwargs: kwargs["gateway_factory"]() and [])

    sm._reconcile_delegated_runs(lambda: set())
    assert used == [("ensure", {"admission_wait_sec": 0})], "a healthy sweep may start the engine"

    stop = threading.Event()
    stop.set()
    sm._reconcile_delegated_runs(lambda: set(), stop_event=stop)
    assert used[-1] == ("attach", {}), "a closed generation never ensures"

    sm._restart_requested.set()
    try:
        sm._reconcile_delegated_runs(lambda: set())
    finally:
        sm._restart_requested.clear()
    assert used[-1] == ("attach", {}), "a restart in flight never ensures either"


def test_reconcile_cadence_is_stamped_when_the_pass_ends(quiet_tick, monkeypatch, caplog):
    """Off the loop thread the rule of issue #1230 still holds: the marker is stamped
    when the pass ENDS (before its latch opens), so a pass slower than its cadence never
    re-arms on the very next tick; a pass that raises still stamps and still releases,
    and its failure is a WARNING on the maintenance thread, never a crash of the loop."""
    import logging

    sm = quiet_tick
    clock = [1_000_000.0]
    monkeypatch.setattr(sm, "time", SimpleNamespace(time=lambda: clock[0]))  # this module's clock only
    monkeypatch.setattr(sm, "_STEP_FAILURES", {})
    _quiet_reconcile_steps(monkeypatch, sm, [])
    for leaf in ("supervisor.workspace_preparation.recover_interrupted_preparations",
                 "ouroboros.review_operation.retire_dead_review_pointers_softly",
                 "ouroboros.late_review_marks.replay_owed_late_reviews"):
        monkeypatch.setattr(leaf, lambda root, **kwargs: None)
    # The tick's other passes are not this cadence's: each opens its own latch at once.
    monkeypatch.setattr(sm, "_run_schedule_duty", lambda stop_event, latch: latch.release())
    monkeypatch.setattr(sm, "_run_terminal_duty", lambda root, step, latch, stop_event: latch.release())
    threads = _track_threads(monkeypatch)
    calls, entered, release, held = [], threading.Event(), threading.Event(), []

    def slow_last_stage():
        # The pass's LAST stage, held (#2121): a stamp or release placed anywhere earlier shows while it waits.
        calls.append(threading.current_thread().name)
        clock[0] += 400.0
        entered.set()
        held.append(release.wait(5))
        if len(calls) == 2:
            raise RuntimeError("the pass itself failed")

    monkeypatch.setattr(sm, "_tick_maintenance_child", slow_last_stage)
    last_custody_reap = [clock[0] + 10_000]  # the 600 s sweep is not due

    def tick(marker, *, due=False):
        entered.clear()
        release.clear()
        before = marker[0]
        sm._periodic_supervisor_maintenance(last_custody_reap, marker)
        try:
            if due:
                assert entered.wait(5), "the due pass reached its last stage"
                assert marker[0] == before and sm._RECONCILE_SWEEP_LOCK.locked(), "stamped or released before the END"
        finally:
            release.set()
            for thread in threads:
                thread.join(5)
        assert all(not thread.is_alive() for thread in threads), "a maintenance pass did not end"

    marker = [clock[0] - 301]
    tick(marker, due=True)
    assert len(calls) == 1 and marker[0] == clock[0]  # stamped at the END of the 400 s pass
    tick(marker)
    assert len(calls) == 1, "a pass slower than its cadence must not re-arm on the next tick"

    clock[0] += 301.0
    with caplog.at_level(logging.WARNING):
        tick(marker, due=True)
    assert len(calls) == 2 and marker[0] == clock[0], "a failing pass still stamps when it ends"
    assert not sm._RECONCILE_SWEEP_LOCK.locked(), "and still releases its latch"
    assert any("Periodic reconcile_sweep failed (failure 1 in a row)" in r.getMessage() for r in caplog.records)
    tick(marker)
    assert len(calls) == 2
    clock[0] += 301.0
    tick(marker, due=True)
    assert len(calls) == 3, "the next eligible run still happens after the cadence"
    assert all(not thread.is_alive() for thread in threads)
    assert held == [True] * 3 and set(calls) == {"reconcile-maintenance"}, (held, calls)


def _quiet_reconcile_steps(monkeypatch, sm, done: list, *, heal=None):
    """Stub every step of the reconcile block; each records its name (and the thread it
    ran on) so a test can pin order, placement and the generation cut."""
    def step(name, value=0):
        def run(*_a, **_k):
            done.append((name, threading.current_thread().name))
            return value
        return run

    monkeypatch.setattr("ouroboros.skill_review_runner.reconcile_stale_review_jobs", step("review_jobs"))
    monkeypatch.setattr("ouroboros.task_status.reconcile_orphaned_running_tasks", heal or step("orphans"))
    monkeypatch.setattr("ouroboros.projects_registry.reconcile_projects", step("projects"))
    monkeypatch.setattr(sm, "_resume_interrupted_project_deletions", step("deletions"))
    monkeypatch.setattr(sm, "_run_reconcile_prunes", step("prunes"))
    monkeypatch.setattr(sm, "_run_drive_custody_pass", step("drives"))
    monkeypatch.setattr(sm, "_tick_maintenance_child", step("maintenance"))
    from ouroboros import maintenance

    # This fixture records the reconcile stages, not the independent foreground event tick.
    monkeypatch.setattr(maintenance, "child", maintenance.MaintenanceChildren())
    monkeypatch.setattr(maintenance.child, "owed", lambda: False)


def test_a_slow_reconcile_block_never_holds_the_loop_tick(quiet_tick, monkeypatch):
    """The 300 s zombie/artifact reconcile ran INLINE on the tick: a history-sized heal
    held the drain, the fence acks and assignment for its whole walk. The tick that
    STARTS it now returns at once; a tick while it is busy SKIPS (one thread, no queue);
    the marker is stamped only when the pass ENDS; the latch opens in ``finally``; and
    the orphan heal itself runs on the maintenance thread."""
    sm = quiet_tick
    threads = _track_threads(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    done, healed = [], []

    def slow_heal(root, **kwargs):
        healed.append(threading.current_thread().name)
        entered.set()
        assert release.wait(5), "the test must release the reconcile block"
        return 2

    _quiet_reconcile_steps(monkeypatch, sm, done, heal=slow_heal)
    marker = [0.0]
    try:
        started = time.monotonic()
        sm._periodic_supervisor_maintenance([time.time()], marker)
        tick = time.monotonic() - started
        assert entered.wait(5), "the reconcile block really ran"
        assert tick < 2.0, f"the loop tick waited {tick:.1f}s for the reconcile block"
        assert marker[0] == 0.0, "not stamped until the pass ENDS (issue #1230)"
        sm._periodic_supervisor_maintenance([time.time()], marker)
        assert [thread.name for thread in threads if thread.name not in {"cold-custody", "schedule-admission"}] == ["reconcile-maintenance"], "busy => skipped"
        assert threads[0].daemon and threads[0].is_alive()
    finally:
        release.set()
        for thread in threads:
            thread.join(5)
    assert all(not thread.is_alive() for thread in threads)
    assert healed == ["reconcile-maintenance"]
    assert [name for name, _ in done] == ["review_jobs", "projects", "deletions", "prunes", "drives", "maintenance"]
    assert {thread for _, thread in done} == {"reconcile-maintenance"}
    assert marker[0] > 0.0 and not sm._RECONCILE_SWEEP_LOCK.locked(), "stamped, then released"


def test_history_sized_steps_stay_off_the_cancel_sweep(quiet_tick, monkeypatch):
    """A 20 s sweep that is due runs its own steps and nothing history-sized; the 300 s
    block heals, settles drives and then only reserves the maintenance child, whose jobs
    (the child-ref promotion retry among them) never run on a server thread."""
    sm = quiet_tick
    done: list = []
    _quiet_reconcile_steps(monkeypatch, sm, done)
    monkeypatch.setattr("supervisor.task_lifecycle.sweep_cancel_intents", lambda: done.append(("cancel", "")) or {})
    monkeypatch.setattr("supervisor.terminal_delivery.replay_pending_deliveries",
                        lambda root, *, may_send: done.append(("delivery", "")))
    monkeypatch.setattr(sm, "_reconcile_abandoned_usage", lambda root: done.append(("usage", "")))
    monkeypatch.setattr(sm, "_LAST_CANCEL_INTENT_SWEEP", [0.0])
    monkeypatch.setattr(sm, "_CANCEL_INTENT_SWEEP_LOCK", threading.Lock())
    threads = _track_threads(monkeypatch)

    sm._periodic_supervisor_maintenance([time.time()], [time.time()])  # the 20 s sweep alone
    for thread in threads:
        thread.join(5)
    assert sorted(name for name, _ in done) == ["cancel", "delivery", "usage"], "no history-sized step"
    assert not sm._CANCEL_INTENT_SWEEP_LOCK.locked()

    done.clear()
    sm._periodic_supervisor_maintenance([time.time()], [0.0])  # the 300 s block alone
    for thread in threads:
        thread.join(5)
    assert [name for name, _ in done] == ["review_jobs", "orphans", "projects", "deletions", "prunes", "drives", "maintenance"]
    assert [thread.name for thread in threads if thread.name not in {"cold-custody", "schedule-admission"}] == ["cancel_intent_sweep", "terminal_delivery_replay", "question_delivery_replay", "pause_notice_replay", "abandoned_usage_reconciliation", "post_task_synthesis_recovery", "wal_checkpoint_look", "reconcile-maintenance"]


def test_a_closed_generation_stops_the_reconcile_block_before_its_next_mutation(quiet_tick, monkeypatch):
    """Like the custody block, the reconcile block outlives the loop that started it,
    so it re-reads the per-generation token before EVERY step and stops; an OPEN
    generation runs every step, heal before promote; a restart in flight closes it the
    same way. The marker is stamped and the latch released whichever way it ends."""
    sm = quiet_tick
    done: list = []
    stop = threading.Event()

    def heal_then_close(root, **kwargs):
        done.append(("orphans", threading.current_thread().name))
        stop.set()
        return 0

    _quiet_reconcile_steps(monkeypatch, sm, done, heal=heal_then_close)
    marker = [0.0]
    assert sm._RECONCILE_SWEEP_LOCK.acquire(blocking=False)
    sm._run_periodic_reconcile_sweep(marker, stop)
    assert [n for n, _ in done] == ["review_jobs", "orphans"], "generation ended mid-pass: nothing further"
    assert marker[0] > 0.0 and not sm._RECONCILE_SWEEP_LOCK.locked()

    done.clear()
    _quiet_reconcile_steps(monkeypatch, sm, done)
    assert sm._RECONCILE_SWEEP_LOCK.acquire(blocking=False)
    sm._run_periodic_reconcile_sweep(marker, threading.Event())
    assert [n for n, _ in done] == ["review_jobs", "orphans", "projects", "deletions", "prunes", "drives", "maintenance"]

    done.clear()
    closed = threading.Event()
    closed.set()
    assert sm._RECONCILE_SWEEP_LOCK.acquire(blocking=False)
    sm._run_periodic_reconcile_sweep(marker, closed)
    assert done == [] and not sm._RECONCILE_SWEEP_LOCK.locked(), "closed at thread start: mutates nothing"

    sm._restart_requested.set()
    try:
        assert sm._RECONCILE_SWEEP_LOCK.acquire(blocking=False)
        sm._run_periodic_reconcile_sweep(marker, threading.Event())
    finally:
        sm._restart_requested.clear()
    assert done == [] and not sm._RECONCILE_SWEEP_LOCK.locked(), "a restart in flight closes it too"


def test_a_reconcile_thread_that_cannot_start_releases_its_latch_and_waits_a_cadence(
    quiet_tick, monkeypatch, caplog,
):
    """A start refusal is the one failure the tick sees itself: the latch it took opens
    again, the marker is stamped (one warning per cadence, not one per 0.5 s tick)."""
    import logging

    sm = quiet_tick
    clock = [5_000.0]
    monkeypatch.setattr(sm, "time", SimpleNamespace(time=lambda: clock[0]))

    def refuse(**kwargs):
        raise RuntimeError("thread unavailable")

    monkeypatch.setattr(sm, "threading", SimpleNamespace(Thread=refuse))
    marker = [0.0]
    with caplog.at_level(logging.WARNING):
        sm._periodic_supervisor_maintenance([clock[0]], marker)
    assert marker[0] == clock[0]
    assert sm._RECONCILE_SWEEP_LOCK.acquire(blocking=False)
    sm._RECONCILE_SWEEP_LOCK.release()
    assert any("reconcile-maintenance could not start" in r.getMessage() for r in caplog.records)
    clock[0] += 10.0
    sm._periodic_supervisor_maintenance([clock[0]], marker)
    assert marker[0] == clock[0] - 10.0, "not due again until a full cadence has passed"


def test_startup_custody_still_runs_inline_and_starts_no_maintenance_thread(tmp_path, monkeypatch):
    """Startup reaps, backfills and replays inline and never waits on an engine: the delegated
    reconcile, historical refresh and bulk state housekeeping belong to the later maintenance pass."""
    from ouroboros import process_custody as pc
    from ouroboros import server_maintenance as sm

    order: list = []
    monkeypatch.setattr(sm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sm, "_installed_skill_names", lambda: None)
    monkeypatch.setattr(pc, "reap_orphaned_processes",
                        lambda root, **kw: order.append(("reap", threading.current_thread().name)) or [])
    monkeypatch.setattr(sm, "_reconcile_delegated_runs",
                        lambda live, **kw: order.append(("reconcile", threading.current_thread().name)))
    monkeypatch.setattr("ouroboros.delegate_terminal.backfill_terminal_reconciliations",
                        lambda root: order.append(("backfill", "")) or [])
    monkeypatch.setattr(sm, "_cursor_refresh_settled_terminals", lambda live=None: order.append(("cursor", "")))
    monkeypatch.setattr("supervisor.terminal_delivery.replay_pending_deliveries",
                        lambda root: order.append(("replay", "")))
    monkeypatch.setattr("ouroboros.delegate_state_sweep.sweep_settled_delegate_state",
                        lambda root: order.append(("delegate_state", "")) or {})
    threads = _track_threads(monkeypatch)

    sm._startup_custody_sweep()
    assert [name for name, _ in order] == ["reap", "backfill", "replay"], "no delegated reconcile on the boot thread"
    assert order[0][1] == threading.current_thread().name
    assert threads == [], "startup custody never hands its work to a maintenance thread"


def test_drive_custody_rides_the_reconcile_pass_bounded_and_never_startup(tmp_path, monkeypatch):
    """Child and direct drives are settled by the off-loop reconcile pass through the one
    settlement owner, with the supervisor's probe and ownership interlock, at most
    DRIVE_SETTLEMENTS_PER_PASS attempts per layout and pass from a durable cursor (the
    ``drive_settlement`` job row: a restart continues the lap); the startup sweep copies and
    hashes no child store (readiness waits on nothing); the moved drives wait in the custody
    trash for the maintenance child, which deletes them off the serving process."""
    from ouroboros import headless, maintenance, maintenance_jobs, server_maintenance as sm
    from ouroboros.task_custody import custody_trash_entries
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.startup_migrations import prepare_startup_state
    prepare_startup_state(tmp_path)

    monkeypatch.setattr(sm, "DATA_DIR", tmp_path)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    monkeypatch.setattr("ouroboros.retention.age_cutoff", lambda *a, **k: 4_000_000_000)
    monkeypatch.setattr(headless, "DRIVE_SETTLEMENTS_PER_PASS", 2)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    interlocks = []

    import supervisor.queue as queue_mod
    real = queue_mod.task_settlement_interlock

    def counted(stop=None):
        interlocks.append(threading.current_thread().name)
        return real(stop=stop)

    monkeypatch.setattr(queue_mod, "task_settlement_interlock", counted)
    for name in ("d1", "d2", "d3"):
        drive = headless.prepare_task_drive(tmp_path, name, "empty")
        write_task_result(tmp_path, name, "cancelled", result="x", delegation_role="subagent", child_drive_root=str(drive))
    base = tmp_path / "state" / "headless_tasks"

    sm._startup_prune_sweeps()
    assert sorted(p.name for p in base.iterdir()) == ["d1", "d2", "d3"], "startup settles no drive"

    sm._run_drive_custody_pass()
    assert sorted(p.name for p in base.iterdir()) == ["d3"]
    assert maintenance_jobs.job(tmp_path, "drive_settlement")["cursor"]["headless"] == "d2"
    assert len(interlocks) == 2
    assert len(custody_trash_entries(tmp_path)) == 2, "the server moved the drives; it deleted nothing"
    sm._run_drive_custody_pass()
    assert list(base.iterdir()) == [] and maintenance_jobs.job(tmp_path, "drive_settlement")["cursor"]["headless"] == "d3"
    assert all(load_task_result(tmp_path, name)["status"] == "cancelled" for name in ("d1", "d2", "d3"))
    assert "custody_trash" in maintenance.due(tmp_path)
    assert maintenance.run_job(tmp_path, "custody_trash") == {"state": "done", "items": 3}
    assert custody_trash_entries(tmp_path) == [] and "custody_trash" not in maintenance.due(tmp_path)

    closed = threading.Event()
    closed.set()
    drive = headless.prepare_task_drive(tmp_path, "d4", "empty")
    write_task_result(tmp_path, "d4", "cancelled", result="x", delegation_role="subagent", child_drive_root=str(drive))
    sm._run_drive_custody_pass(closed)
    assert drive.is_dir(), "a closed generation settles nothing"


def test_startup_sweeps_only_the_script_fallback_and_the_temp_walk_is_the_childs_job(tmp_path, monkeypatch):
    """The walk for orphaned atomic temp files left the startup path (it delayed readiness by
    hundreds of thousands of stat calls) and the server process: startup sweeps only the
    top-level tmp_scripts fallback (no script can be live then), no reconcile pass walks for
    temps, and the maintenance child's temp_sweep job reaps them in the atomic writers'
    directories once per installed release, never once per process."""
    from ouroboros import maintenance
    from ouroboros import server_maintenance as sm

    monkeypatch.setattr(sm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sm, "_periodic_zombie_reconcile", lambda **kwargs: None)
    monkeypatch.setattr(sm, "_run_drive_custody_pass", lambda stop_event=None: None)
    monkeypatch.setattr(sm, "_tick_maintenance_child", lambda: None)
    aged = time.time() - 7200
    script = tmp_path / "tmp_scripts" / f"script_{'e' * 32}.py"
    orphan = tmp_path / "state" / "deep" / ".state.json.tmp.1.2.abcdef12"
    evidence = tmp_path / "observability" / "blobs" / ".blob.json.gz.tmp.1.abcdef12"  # never walked
    for path in (script, orphan, evidence):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
        os.utime(path, (aged, aged))

    sm._startup_prune_sweeps()
    assert not script.exists() and orphan.exists()
    assert sm._RECONCILE_SWEEP_LOCK.acquire(blocking=False)
    sm._run_periodic_reconcile_sweep([0.0], threading.Event())
    assert orphan.exists(), "the server process walks for no temp"

    assert maintenance.run_job(tmp_path, "temp_sweep")["items"] == 1
    assert not orphan.exists() and evidence.exists()
    orphan.write_text("x", encoding="utf-8")
    os.utime(orphan, (aged, aged))
    assert maintenance.run_job(tmp_path, "temp_sweep") is None, "once per release, not per process or pass"
    assert orphan.exists()
    monkeypatch.setattr(maintenance, "_release", lambda: "a newer release")
    assert maintenance.run_job(tmp_path, "temp_sweep")["items"] == 1 and not orphan.exists()
