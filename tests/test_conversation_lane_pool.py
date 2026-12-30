"""The conversation lane's slots: outside the project pool's count, assignment and fences (A1).

Equality laws (owner decision 1A/4A): a lane slot is never chosen for PENDING work; one
ready lane spare is kept and replenished outside ``MAX_WORKERS``; a project crash storm
and readiness exhaustion capture and terminalise project slots only; the carrier facts
on ``execution_owner`` are additive and old rows decode as they did.
"""

import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros.task_carrier import (
    EXECUTOR_INLINE_CALL, EXECUTOR_INLINE_DEGRADED, EXECUTOR_WORKER, LANE_CONVERSATION, LANE_PROJECT,
    carrier_executor, conversation_origin, execution_kind, inline_execution,
)
from supervisor import conversation_lane, inline_carrier, queue, worker_chat_lane, worker_pool_lifecycle as lifecycle, workers
from tests.test_owner_wait_pool import InputQueue, Process, pool as pool  # noqa: F401 -- fixture
from tests.worker_pool_support import affirm_ready


_THREAD = threading.Thread  # the real class: the pool fixture stubs ``threading.Thread`` for the pool's own threads

# The shared pool fixture stubs the lane's maintenance; these tests read the real one.
_REAL_LANE_RECONCILE = conversation_lane.reconcile_conversation_lane
_REAL_ADMISSION_CLOSED = workers.repo_writer_admission_closed


@pytest.fixture(autouse=True)
def real_lane(pool, monkeypatch):
    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", _REAL_LANE_RECONCILE)
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", id(workers.WORKERS))  # a started generation
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", [""])
    monkeypatch.setattr(conversation_lane, "_RETURNS_WAITING", [0])
    return pool


def task(tid, **fields):
    return {"id": tid, "type": "task", "chat_id": 0, "text": "work", **fields}


def add_slot(wid, *, lane, busy=None, pid=None):
    slot = workers.Worker(wid, Process(pid or 5000 + wid), InputQueue(), busy_task_id=busy, lane=lane)
    affirm_ready(slot)
    workers.WORKERS[wid] = slot
    return slot


@pytest.fixture
def assigning(pool, monkeypatch):
    from supervisor import evolution_lifecycle, state
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    return pool


def test_lane_slot_is_never_chosen_for_pending_work(assigning, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", str(3))
    spare = add_slot(1, lane=LANE_CONVERSATION)
    workers.PENDING.append(task("queued"))
    workers.assign_tasks()  # the sole project worker is busy: demand spawns a project slot, never takes the spare
    assert spare.busy_task_id is None and spare.in_q.empty()
    assert "queued" in {row["id"] for row in workers.PENDING}
    created = [slot for slot in workers.WORKERS.values() if slot.booting]
    assert len(created) == 1 and created[0].lane == LANE_PROJECT


def test_one_lane_spare_is_kept_and_replenished_outside_max_workers(pool, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", str(1))  # the project pool is full (its one worker is busy)
    lifecycle.reconcile_worker_capacity(lambda: 0)
    lane = [slot for slot in workers.WORKERS.values() if slot.lane == LANE_CONVERSATION]
    assert len(lane) == 1 and lane[0].booting and len(pool.created) == 1
    lifecycle.reconcile_worker_capacity(lambda: 0)
    assert len(pool.created) == 1  # a booting spare is already charged
    affirm_ready(lane[0])
    lane[0].reaping = False
    lane[0].busy_task_id = "turn"  # a turn claimed the spare
    lifecycle.reconcile_worker_capacity(lambda: 0)
    assert len(pool.created) == 2  # replenished, while MAX_WORKERS stays reached for project work
    assert sum(1 for slot in workers.WORKERS.values() if slot.lane == LANE_CONVERSATION) == 2


def test_lane_spare_never_spawns_in_a_marker_window(pool, monkeypatch):
    monkeypatch.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update_tx:assisted_resolution")
    lifecycle.reconcile_worker_capacity(lambda: 0)
    assert not pool.created


def test_a_preparing_placement_retries_without_charging_demand_for_a_carrier(pool, monkeypatch):
    from ouroboros import project_placement

    spare = add_slot(1, lane=LANE_CONVERSATION)
    prepare = task("moving-turn", chat_id=1)
    with queue._queue_lock:
        meta = conversation_lane.admit_turn(prepare, chat_id=1, standalone_host=True)
        meta["_placement_retry"] = "awaiting-validated-folder"
    retries = []
    monkeypatch.setattr(project_placement, "submit_preparing_placement_retry",
                        lambda root, running, row: retries.append((root, running, row)))

    lifecycle.reconcile_worker_capacity(lambda: 0)

    assert retries == [(workers.DRIVE_ROOT, workers.RUNNING, meta)]
    assert not pool.created and spare.in_q.empty() and meta["worker_id"] is None
    with queue._queue_lock:
        assert conversation_lane.take_awaiting_turn(prepare["id"]) is meta  # Stop still owns that Preparing turn


def test_lane_spare_is_not_doubled_beside_a_parked_unready_carrier(pool):
    parked = add_slot(1, lane=LANE_CONVERSATION)
    parked.readiness_exhausted, parked.reaping, parked.booting = True, True, False
    parked.proc.alive = False
    lifecycle.reconcile_worker_capacity(lambda: 0)
    assert not pool.created


@pytest.fixture
def recovery(assigning, monkeypatch):
    """The ordinary readiness watcher, stepped by the test on the pool's fake processes."""
    clock = SimpleNamespace(now=0., interval=lifecycle.WORKER_READY_CEILING_SEC, watches=[], notices=[])
    monkeypatch.setattr(conversation_lane, "time", SimpleNamespace(time=time.time, monotonic=lambda: clock.now))
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": 7})
    monkeypatch.setattr(workers, "send_with_budget",
                        lambda *a, **kw: clock.notices.append(kw["progress_meta"]["notice"]))
    monkeypatch.setattr(lifecycle, "threading", SimpleNamespace(
        Thread=lambda target, args, **kw: SimpleNamespace(start=lambda: clock.watches.append(args))))
    monkeypatch.setattr(workers, "_LAST_SPAWN_TIME", 0.)
    monkeypatch.setattr(conversation_lane, "_SPAWN_RETRY_AT", 0.)
    return clock


def _exhaust_carrier(wid):
    slot = workers.Worker(wid, Process(7000 + wid), InputQueue(), lane=LANE_CONVERSATION, reaping=True, booting=True)
    workers.WORKERS[wid] = slot
    slot.proc.alive, slot.proc.exitcode = False, 74
    lifecycle._verify_worker_sha_after_spawn({wid: slot}, lifecycle.events_log_cursor(),
                                             lifecycle.WORKER_READY_MAX_ATTEMPTS)
    assert slot.readiness_exhausted and slot.reaping and not slot.booting
    return slot


def _ready(slot, *, birth="fresh"):
    return lifecycle._open_ready_slot(slot.wid, slot, {"pid": slot.proc.pid, "process_birth": birth},
                                      "", 0, time.time(), lifecycle.WORKER_READY_MAX_ATTEMPTS)


def test_recovery_replaces_one_dead_carrier_then_resumes_demand_only_on_its_own_ready(pool, recovery):
    first, second = _exhaust_carrier(1), _exhaust_carrier(2)
    healthy = add_slot(3, lane=LANE_CONVERSATION)
    turn = conversation_lane.admit_turn(task("served"), chat_id=1, standalone_host=True)
    workers.assign_tasks()
    assert turn["worker_id"] == 3 and healthy.in_q.get_nowait()["id"] == "served"
    project = add_slot(4, lane=LANE_PROJECT, busy="another")
    project.booting = project.reaping = True
    assert _ready(project, birth=project.process_birth)
    recovery.now = recovery.interval - .01
    workers.assign_tasks()
    assert not pool.created and inline_carrier.refused_carrier_reason() == "carrier_readiness_exhausted"
    assert conversation_lane.carrier_vitals()["idle"] == 0
    recovery.now = recovery.interval
    assert not inline_carrier.refused_carrier_reason()
    waiting = [conversation_lane.admit_turn(task(tid), chat_id=1, standalone_host=True) for tid in ("a", "b")]
    workers.assign_tasks()
    assert len(pool.created) == 1
    slots, _, attempt, _ = recovery.watches[0]
    assert attempt == lifecycle.WORKER_READY_MAX_ATTEMPTS and len(slots) == 1
    probe, = slots.values()
    old, other = (first, second) if probe.wid == 1 else (second, first)
    assert workers.WORKERS[old.wid] is probe and old.in_q.closed and not old.proc.alive
    assert conversation_lane.carrier_vitals()["idle"] == 0
    assert not lifecycle.worker_ready(probe) and not conversation_lane.idle_carriers()
    probe.process_birth = "fresh"
    assert not _ready(probe, birth="stale") and not _ready(old)
    recovery.now += recovery.interval * 2
    for _ in range(3):
        workers.assign_tasks()
    assert all(row["worker_id"] is None for row in waiting) and len(pool.created) == 1
    assert _ready(probe)
    assert not inline_carrier.refused_carrier_reason()
    workers.assign_tasks()
    assert other.wid not in workers.WORKERS and other.in_q.closed
    assert workers.WORKERS[3] is healthy and workers.WORKERS[4] is project
    assert waiting[0]["worker_id"] == probe.wid and probe.in_q.get_nowait()["id"] == "a"
    assert len(pool.created) == 3  # the probe, one waiting turn and the spare
    _exhaust_carrier(8)
    assert len(recovery.notices) == 2  # the successful probe ended the first outage


@pytest.mark.parametrize("failure", ["spawn", "timeout", 74, 1])
def test_recovery_failure_restarts_the_full_interval_without_rearming_the_notice(pool, recovery, monkeypatch, failure):
    _exhaust_carrier(1)
    _exhaust_carrier(2)
    recovery.now = recovery.interval
    refused = []
    with monkeypatch.context() as patch:
        if failure == "spawn":
            def refuse(*_args, **_kw):
                refused.append(True)
                recovery.now += 10
                raise OSError("no process")
            patch.setattr("supervisor.worker_process.spawn_worker_process", refuse)
        workers.assign_tasks()
        assert len(pool.created) + len(refused) == 1
    if failure != "spawn":
        recovery.now += 10
        slots, cursor, attempt, started = recovery.watches[0]
        probe, = slots.values()
        if failure == "timeout":
            started -= recovery.interval + 1
        else:
            probe.proc.alive, probe.proc.exitcode = False, failure
        lifecycle._verify_worker_sha_after_spawn(slots, cursor, attempt, started)
        assert probe.readiness_exhausted and probe.reaping
    recovery.now += recovery.interval - 1
    for _ in range(3):
        workers.ensure_workers_healthy()
        workers.assign_tasks()
    assert queue._reap_queue.empty() and len(pool.created) + len(refused) == 1
    assert inline_carrier.refused_carrier_reason() and len(recovery.notices) == 1
    assert recovery.notices[0]["step"] == "retry_self"
    recovery.now += 1
    workers.assign_tasks()
    assert len(pool.created) + len(refused) == 2


def _queue_return(pool):
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result

    write_task_result(pool.root, "returned", STATUS_SCHEDULED, chat_id=1, root_task_id="returned")
    row = task("returned", chat_id=1, _is_direct_chat=True, metadata={"origin_suppressed": True}, _attempt=1,
               budget_drive_root=str(pool.root), _project_scope_none=True)
    conversation_lane.stamp_conversation_seed(row, "cm", quiet=False, reply_expected=True, census={})
    workers.PENDING.append(row)
    return row


def test_a_returned_turn_recovers_on_the_only_parked_address_without_new_messages(pool, recovery, monkeypatch):
    from ouroboros.task_results import load_task_result

    workers.WORKERS.clear()
    workers.RUNNING.clear()
    _exhaust_carrier(0)
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "worker_readiness_exhausted")
    row = _queue_return(pool)
    workers.assign_tasks()
    assert workers.PENDING == [row] and not pool.created
    recovery.now = recovery.interval
    workers.assign_tasks()
    assert len(pool.created) == 1 and workers.PENDING == [row] and not workers.RUNNING
    probe = workers.WORKERS[0]
    assert probe.booting and _ready(probe)
    workers.assign_tasks()
    assert not workers.PENDING and workers.RUNNING["returned"]["worker_id"] == 0
    assert load_task_result(pool.root, "returned")["admitted_dispatch_attempt"] == 1
    assert probe.in_q.get_nowait()["id"] == "returned" and probe.in_q.empty()
    workers.assign_tasks()
    assert len(pool.created) == 2 and probe.in_q.empty()


def test_a_carrier_probe_respects_restart_and_stale_generation(pool, recovery, monkeypatch):
    from supervisor import workspace_preparation

    _exhaust_carrier(1)
    recovery.now = recovery.interval
    with monkeypatch.context() as patch:
        patch.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update")
        conversation_lane.replenish_after_claim()
    with monkeypatch.context() as patch:
        patch.setattr(workspace_preparation, "current_generation", lambda: SimpleNamespace(launches_closed=lambda: True))
        conversation_lane.replenish_after_claim()
    assert not pool.created
    conversation_lane.replenish_after_claim()
    assert len(pool.created) == 1
    previous = workers.WORKERS[1]
    conversation_lane.arm(None)
    conversation_lane.replenish_after_claim()
    assert len(pool.created) == 1
    conversation_lane.arm(workers.WORKERS)
    replacement = _exhaust_carrier(1)
    assert not _ready(previous)
    workers.assign_tasks()
    assert workers.WORKERS[1] is replacement and len(pool.created) == 1


@pytest.mark.parametrize("gate", ["generation", "marker", "drain"])
@pytest.mark.parametrize("probe", [False, True])
def test_closure_at_the_spawn_boundary_spends_no_readiness_interval(pool, recovery, monkeypatch, gate, probe):
    parked = _exhaust_carrier(1) if probe else None
    recovery.now = recovery.interval
    spawn = lifecycle._spawn_worker_slot

    def closed(*a, **kw):
        if gate == "generation":
            patch.setitem(queue.RETURNS_NAMED, "door", "planned_restart")
        elif gate == "marker":
            patch.setattr(worker_chat_lane, "marker_window_closed", lambda: True)
        else:
            patch.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update:smart")
        return spawn(*a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(lifecycle, "_spawn_worker_slot", closed)
        conversation_lane.replenish_after_claim()
    assert not pool.created and not conversation_lane.spawn_refusal()
    if parked:
        assert parked.readiness_retry_at == recovery.now and workers.WORKERS[1] is parked
    conversation_lane.replenish_after_claim()
    assert len(pool.created) == 1


def test_only_a_completed_boot_rollback_allows_a_spare_replacement(pool, monkeypatch):
    from supervisor import update_merge

    spare = add_slot(1, lane=LANE_CONVERSATION)
    spare.proc.alive = False
    monkeypatch.setattr(workers, "repo_writer_admission_closed", _REAL_ADMISSION_CLOSED)
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "managed_update:rollback")
    handoff = {"phase": update_merge.MARKER_CLEANUP_RETRY_PHASE, "gate_blocked_reason": "rollback_restart_pending"}
    for status, marker in (("absent", {}), ("future", handoff), ("valid", {**handoff, "phase": "rolling_back"}),
                           ("valid", {**handoff, "gate_blocked_reason": "stash_marker_cleanup_failed"})):
        monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda result=(status, marker): result)
        with pytest.raises(lifecycle.SpawnDeferred):
            lifecycle.respawn_worker(1, expected_worker=spare)

    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", handoff))
    with monkeypatch.context() as patch:
        patch.setattr(workers, "_repo_writer_gate_reason", "managed_update:smart")
        with pytest.raises(lifecycle.SpawnDeferred):
            lifecycle.respawn_worker(1, expected_worker=spare)
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")  # only the durable handoff remains
    with monkeypatch.context() as patch:
        patch.setitem(queue.RETURNS_NAMED, "door", "planned_restart")
        with pytest.raises(lifecycle.SpawnDeferred):
            lifecycle.respawn_worker(1, expected_worker=spare)
    assert not pool.created and lifecycle.respawn_worker(1, expected_worker=spare)
    assert len(pool.created) == 1 and workers.repo_writer_admission_closed()
    assert not worker_chat_lane.owner_conversation_gate_open()


def test_final_attempt_without_a_watcher_still_reports_the_first_park(pool, recovery, monkeypatch):
    def refuse():
        raise RuntimeError("no thread")

    monkeypatch.setattr(lifecycle.threading, "Thread", lambda **kw: SimpleNamespace(start=refuse))
    spare = add_slot(1, lane=LANE_CONVERSATION)
    spare.proc.alive = False
    with pytest.raises(RuntimeError, match="no thread"):
        lifecycle.respawn_worker(1, ready_attempt=lifecycle.WORKER_READY_MAX_ATTEMPTS, expected_worker=spare)
    job = queue._reap_queue.get_nowait()
    assert not recovery.notices
    lifecycle.finish_unready_teardown(job)
    assert workers.WORKERS[1].readiness_exhausted
    assert [notice["step"] for notice in recovery.notices] == ["retry_self"]


@pytest.mark.parametrize("closure", ["generation", "marker", "spawn"])
def test_a_replacement_keeps_the_attempt_after_an_early_exit(pool, recovery, monkeypatch, closure):
    import json

    from supervisor import worker_process

    workers.WORKERS.clear()
    dead = workers.Worker(0, Process(801), InputQueue(), lane=LANE_CONVERSATION, booting=True, reaping=True)
    dead.proc.alive, dead.proc.exitcode = False, 1
    workers.WORKERS[0] = dead
    spawn = worker_process.spawn_worker_process
    with monkeypatch.context() as patch:
        if closure == "generation":
            patch.setitem(queue.RETURNS_NAMED, "door", "owner_restart")
        elif closure == "marker":
            patch.setattr(worker_chat_lane, "marker_window_closed", lambda: True)
        else:
            def refuse_once(*a, **kw):
                patch.setattr(worker_process, "spawn_worker_process", spawn)
                raise OSError("no child")
            patch.setattr(worker_process, "spawn_worker_process", refuse_once)
        lifecycle._verify_worker_sha_after_spawn({0: dead}, lifecycle.events_log_cursor())
        if closure != "spawn":
            assert not pool.created and not dead.booting and not dead.reaping
            dead.retiring = dead.reaping = True  # a retirement that ended the last process
            assert lifecycle.retire_or_replace_worker(0, dead) == ""
            assert not dead.retiring and not dead.reaping
    if closure != "spawn":
        assert lifecycle.respawn_worker(0, expected_worker=dead)
    assert not dead.readiness_exhausted and not recovery.notices
    assert len(pool.created) == 1 and recovery.watches[0][2] == (3 if closure == "spawn" else 2)
    journal = (pool.root / "logs/supervisor.jsonl").read_text().splitlines()
    [exit_row] = [row for line in journal if (row := json.loads(line)).get("reason") == "died_during_boot"]
    assert (exit_row["worker_id"], exit_row["pid"], exit_row["attempt"], exit_row["exitcode"]) == (0, 801, 1, 1)


def test_a_probe_cannot_spend_another_slots_ready(pool, recovery):
    _exhaust_carrier(1)
    other = _exhaust_carrier(2)
    recovery.now = recovery.interval
    conversation_lane.replenish_after_claim()
    probe = workers.WORKERS[1]
    assert not lifecycle._open_ready_slot(1, probe, {"worker_id": 2, "pid": probe.proc.pid},
                                          "", 0, time.time(), lifecycle.WORKER_READY_MAX_ATTEMPTS)
    assert probe.booting and probe.readiness_probe and workers.WORKERS[2] is other
    assert _ready(probe) and 2 not in workers.WORKERS


def test_one_growth_refusal_retries_before_the_exhaustion_interval(pool, recovery, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("temporary process limit")

    with monkeypatch.context() as patch:
        patch.setattr("supervisor.worker_process.spawn_worker_process", refuse)
        conversation_lane.replenish_after_claim()
    assert conversation_lane.carrier_start()[0] == "carrier_spawn_refused:OSError"
    recovery.now = lifecycle.WORKER_READY_WINDOW_SEC
    conversation_lane.replenish_after_claim()
    assert len(pool.created) == 1 and not conversation_lane.spawn_refusal() and not recovery.notices


def test_unconfirmed_probe_teardown_holds_its_place_until_the_reaper_can_park_it(pool, recovery, monkeypatch):
    _exhaust_carrier(1)
    recovery.now = recovery.interval
    workers.assign_tasks()
    probe = workers.WORKERS[1]
    monkeypatch.setattr(lifecycle, "kill_worker_tree", lambda *_a, **_kw: False)
    lifecycle._replace_unready_slot(1, probe, 7, time.time(), lifecycle.WORKER_READY_MAX_ATTEMPTS)
    job = queue._reap_queue.get_nowait()
    assert not probe.booting and probe.reaping and not probe.readiness_exhausted
    recovery.now += 2 * recovery.interval
    workers.assign_tasks()
    assert len(pool.created) == 1 and not _ready(probe)
    probe.proc.alive, probe.proc.exitcode = False, -9
    lifecycle.finish_unready_teardown(job)
    workers.assign_tasks()
    assert probe.readiness_exhausted and len(pool.created) == 1 and len(recovery.notices) == 1
    recovery.now += recovery.interval
    workers.assign_tasks()
    assert len(pool.created) == 2


def test_unpublished_turn_never_buys_and_retires_extra_capacity(pool, recovery, monkeypatch):
    spare = add_slot(1, lane=LANE_CONVERSATION)
    turn = conversation_lane.admit_turn(task("waiting"), chat_id=1)
    with monkeypatch.context() as patch:
        patch.setattr(queue, "publish_queue_snapshot", lambda **kw: False)
        for _ in range(3):
            workers.assign_tasks()
    assert not pool.created and spare.in_q.empty() and turn["worker_id"] is None
    workers.assign_tasks()
    assert len(pool.created) == 1 and spare.in_q.get_nowait()["id"] == "waiting"


def test_project_pool_keeps_no_spare_once_the_lane_holds_one(pool, monkeypatch):
    """The pool's one quiescent spare is the lane's: an idle project worker is probed for retirement."""
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", str(4))
    workers.RUNNING.clear()
    pool.original.busy_task_id = None  # the only project worker is now idle
    add_slot(1, lane=LANE_CONVERSATION)
    lifecycle.reconcile_worker_capacity(lambda: 0)
    probe = pool.original.in_q.get_nowait()
    assert probe["type"] == "worker_quiescence"
    assert not pool.created


def test_project_pool_without_a_lane_spare_keeps_its_last_idle_worker(pool, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", str(4))
    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", lambda: None)
    workers.RUNNING.clear()
    pool.original.busy_task_id = None
    lifecycle.reconcile_worker_capacity(lambda: 0)
    assert pool.original.in_q.empty()  # the sole slot of the table is never probed away


def test_three_project_deaths_fence_nothing_and_the_exhaustion_fence_spares_the_lane(pool, monkeypatch):
    """Three dead project workers are three recoveries, no fence (ARCHITECTURE §5: the crash-storm fence is
    gone); the live lane carrier and its row survive them. The one project fence left, readiness exhaustion,
    still spares the lane: its stop owns project slots only and the lane's spare is replenished under the latch."""
    monkeypatch.setattr(workers, "_LAST_SPAWN_TIME", 0.0)
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": 1})
    monkeypatch.setattr(workers, "append_jsonl", lambda *a, **k: True)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)
    monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", lambda *a, **k: None)
    monkeypatch.setattr(workers, "reconstruct_task_cost", lambda *a, **k: {
        "cost_accounting_status": "unavailable", "cost_final": False})
    workers.RUNNING.clear()
    for wid in (0, 1, 2):
        slot = workers.WORKERS.get(wid) or add_slot(wid, lane=LANE_PROJECT)
        slot.busy_task_id = f"p{wid}"
        slot.proc.alive, slot.proc.exitcode = False, -9
        workers.RUNNING[f"p{wid}"] = {"task": task(f"p{wid}"), "worker_id": wid, "attempt": 1,
                                      "started_at": time.time(), "last_heartbeat_at": time.time()}
    carrier = add_slot(7, lane=LANE_CONVERSATION, busy="turn")
    workers.RUNNING["turn"] = {"task": task("turn", _is_direct_chat=True), "worker_id": 7, "attempt": 1,
                               "started_at": time.time(), "last_heartbeat_at": time.time(),
                               "lane": LANE_CONVERSATION}
    _ids, disabled = workers._ensure_workers_healthy_locked(queue)
    assert not disabled and workers._WORKER_POOL_DISABLED_REASON == ""
    jobs = []
    while not queue._reap_queue.empty():
        jobs.append(queue._reap_queue.get_nowait())
    assert [job["kind"] for job in jobs] == ["confirmed_dead_worker"] * 3  # three recoveries, no stop job
    assert {job["worker_id"] for job in jobs} == {0, 1, 2} and not any(job.get("skip_respawn") for job in jobs)
    assert carrier.busy_task_id == "turn" and not carrier.reaping
    # The exhaustion fence's stop owns project slots only: the lane carrier and its row stay.
    assert workers.kill_workers(disable_reason="worker_readiness_exhausted", lanes=frozenset({LANE_PROJECT}))
    assert set(workers.WORKERS) == {7} and workers.WORKERS[7] is carrier
    assert set(workers.RUNNING) == {"turn"}
    # The project fence never blocks the lane: its spare is replenished under the latch.
    lifecycle.reconcile_worker_capacity(lambda: 0)
    assert len(pool.created) == 1 and pool.created and workers.WORKERS[8].lane == LANE_CONVERSATION
    # ... and a project respawn stays refused by the same latch.
    assert lifecycle.respawn_worker(0) is False


def test_exhaustion_disablement_ignores_lane_rows_and_slots(pool, monkeypatch):
    monkeypatch.setattr(workers, "kill_workers", lambda **kw: pytest.fail(f"project stop with {kw}"))
    workers.RUNNING.clear()
    exhausted = pool.original
    exhausted.busy_task_id, exhausted.readiness_exhausted, exhausted.reaping = None, True, True
    exhausted.proc.alive = False
    add_slot(1, lane=LANE_CONVERSATION, busy="turn")
    workers.RUNNING["turn"] = {"task": task("turn"), "worker_id": 1, "attempt": 1, "lane": LANE_CONVERSATION,
                               "started_at": time.time(), "last_heartbeat_at": time.time()}
    stopped = []
    monkeypatch.setattr(workers, "kill_workers", lambda **kw: stopped.append(kw) or True)
    assert workers.disable_exhausted_worker_pool() is True
    assert stopped and stopped[0]["lanes"] == frozenset({LANE_PROJECT})


def test_execution_state_counts_project_slots_only(pool):
    add_slot(1, lane=LANE_CONVERSATION)
    state = lifecycle._worker_pool_execution_state()
    assert state["worker_count"] == 1 and state["available"]
    workers.WORKERS.pop(0)  # the project pool retired to zero at quiescence: still a started pool
    state = lifecycle._worker_pool_execution_state()
    assert state["worker_count"] == 0 and state["available"] and state["disabled_reason"] == ""


def test_spawn_workers_starts_the_lane_spare_first(pool, monkeypatch):
    workers.WORKERS.clear()
    monkeypatch.setattr(workers.threading, "Thread", lambda **kw: type("T", (), {"start": lambda self: None})())
    monkeypatch.setattr(workers, "events_log_cursor", lambda: (0, 0, 0))
    monkeypatch.setattr(workers, "event_queue_generation", lambda: "gen")
    monkeypatch.setattr(workers, "append_jsonl", lambda *a, **k: True)
    import supervisor.worker_process as wp
    monkeypatch.setattr(wp, "spawn_worker_process", lambda ctx, wid, in_q, out_q, repo, drive: Process(900 + wid))
    workers.spawn_workers()
    assert [slot.lane for slot in workers.WORKERS.values()] == [LANE_CONVERSATION]
    workers.WORKERS.clear()
    workers.spawn_workers(3)
    assert sorted(slot.lane for slot in workers.WORKERS.values()) == [LANE_CONVERSATION, LANE_PROJECT, LANE_PROJECT]


def test_a_failed_boot_spawn_is_recorded_and_the_next_generation_clears_it(pool, monkeypatch):
    """S9 keeps a server's Presence turns waiting for its pool, but a boot whose carrier spawn failed has no
    supervisor loop to retry it: that observed physical fact is recorded so Presence runs on the disclosed
    degraded executor instead of a typed retry forever; the next started generation clears it."""
    workers.WORKERS.clear()
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)  # the boot: no generation has armed yet
    monkeypatch.setattr(workers.threading, "Thread", lambda **kw: type("T", (), {"start": lambda self: None})())
    monkeypatch.setattr(workers, "events_log_cursor", lambda: (0, 0, 0))
    monkeypatch.setattr(workers, "event_queue_generation", lambda: "gen")
    monkeypatch.setattr(workers, "append_jsonl", lambda *a, **k: True)
    import supervisor.worker_process as wp

    def refuse(*_args):
        raise OSError("fork refused")
    monkeypatch.setattr(wp, "spawn_worker_process", refuse)
    assert conversation_lane.spawn_refusal() == ""
    with pytest.raises(OSError):
        workers.spawn_workers()
    assert not conversation_lane.armed() and conversation_lane.spawn_refusal() == "carrier_spawn_refused:OSError"
    monkeypatch.setattr(wp, "spawn_worker_process", lambda ctx, wid, in_q, out_q, repo, drive: Process(900 + wid))
    workers.spawn_workers()
    assert conversation_lane.armed() and conversation_lane.spawn_refusal() == ""


def test_carrier_facts_are_additive_and_old_rows_decode(tmp_path):
    from ouroboros.task_status import execution_owner_record

    legacy_direct = {"id": "a", "_is_direct_chat": True}
    assert execution_kind(legacy_direct) == "direct" and inline_execution(legacy_direct)
    assert conversation_origin(legacy_direct) and carrier_executor(legacy_direct) == ""
    legacy_pooled = {"id": "b", "_execution_owner": {"kind": "pooled"}}
    assert not inline_execution(legacy_pooled) and not conversation_origin(legacy_pooled)
    lane = {"id": "c", "_is_direct_chat": True,
            "_execution_owner": {"kind": "direct", "lane": LANE_CONVERSATION, "executor": EXECUTOR_WORKER}}
    assert execution_kind(lane) == "direct" and conversation_origin(lane) and not inline_execution(lane)
    degraded = {"id": "d", "_is_direct_chat": True,
                "_execution_owner": {"kind": "direct", "lane": LANE_CONVERSATION, "executor": EXECUTOR_INLINE_DEGRADED}}
    assert inline_execution(degraded)
    pooled = execution_owner_record(tmp_path, {"id": "e"}, "pooled")
    assert pooled["lane"] == LANE_PROJECT and pooled["executor"] == EXECUTOR_WORKER
    rebound = execution_owner_record(tmp_path, {**lane, "_attempt": 1}, "direct")  # the agent re-binds the record
    assert rebound["kind"] == "direct" and rebound["lane"] == LANE_CONVERSATION and rebound["executor"] == EXECUTOR_WORKER
    plain = execution_owner_record(tmp_path, {"id": "f", "_is_direct_chat": True}, "direct")
    assert "lane" not in plain and "executor" not in plain  # a legacy admission records nothing it does not know


def _stop_doubles(monkeypatch):
    monkeypatch.setattr(workers, "_LAST_SPAWN_TIME", 0.0)
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": 1})
    monkeypatch.setattr(workers, "append_jsonl", lambda *a, **k: True)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)
    monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", lambda *a, **k: None)
    monkeypatch.setattr(workers, "reconstruct_task_cost", lambda *a, **k: {
        "cost_accounting_status": "unavailable", "cost_final": False})


def test_a_lane_turn_admitted_during_a_project_stops_teardown_survives_the_stop(pool, monkeypatch):
    """S43 defect 2: the rows a project stop spares are chosen under the same Q hold as its terminalization.
    A hello admitted while the doomed slots were torn down outside Q is the lane's too: never failed by
    that stop with "Worker process crashed (crash storm)"."""
    from ouroboros.task_results import load_task_result

    _stop_doubles(monkeypatch)
    workers.RUNNING.clear()
    dead = workers.WORKERS.get(0) or add_slot(0, lane=LANE_PROJECT)
    dead.busy_task_id, dead.proc.alive, dead.proc.exitcode = "p0", False, -9
    workers.RUNNING["p0"] = {"task": task("p0"), "worker_id": 0, "attempt": 1, "started_at": time.time(),
                             "last_heartbeat_at": time.time()}
    real_teardown = workers._tear_down_slots

    def teardown_then_hello(doomed):
        real_teardown(doomed)  # Q is dropped here; the owner's hello is admitted in that gap
        workers.RUNNING["hello"] = {"task": task("hello", _is_direct_chat=True), "worker_id": None, "attempt": 1,
                                    "started_at": time.time(), "lane": LANE_CONVERSATION}

    monkeypatch.setattr(workers, "_tear_down_slots", teardown_then_hello)
    assert workers.kill_workers(disable_reason="worker_readiness_exhausted", lanes=frozenset({LANE_PROJECT}))
    assert "p0" not in workers.RUNNING
    assert "hello" in workers.RUNNING and workers.RUNNING["hello"]["worker_id"] is None  # still awaiting its carrier
    assert (load_task_result(pool.root, "hello") or {}).get("status") != "failed"


def test_a_turn_admitted_while_the_spare_boots_is_dispatched_through_a_marker_window(pool, monkeypatch):
    """S43 defect 3: a marker window forbids a spawn, never a waiting turn's carrier. The spare that was
    booting at admission takes the turn on the next reconcile, inside the window; nothing spawns."""
    from supervisor import update_merge

    spare = add_slot(7, lane=LANE_CONVERSATION)
    spare.booting = spare.reaping = True  # spawned, not yet opened by the readiness owner
    meta = conversation_lane.admit_turn(task("t", _is_direct_chat=True), chat_id=1, client_message_id="cm")
    worker_chat_lane._degrade_if_no_carrier_can_start(meta)
    assert meta["worker_id"] is None and all(w.executor == EXECUTOR_WORKER for w in workers.WORKERS.values())
    monkeypatch.setattr(workers, "repo_writer_admission_closed", _REAL_ADMISSION_CLOSED)
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", {"phase": "assisted_resolution"}))
    spare.booting = spare.reaping = False  # the readiness owner opened the spare
    conversation_lane.reconcile_conversation_lane()
    assert meta["worker_id"] == 7 and spare.busy_task_id == meta["task"]["id"]
    assert len(pool.created) == 0  # the window forbade a spawn, as it should


def test_the_reaper_respawns_no_carrier_in_a_marker_window(pool, monkeypatch):
    """``worker_pool_lifecycle.respawn_worker`` (LG's stand finding): a dead carrier's replacement is not started
    inside an assisted update's conflict-marker window — a child would import the markers — although
    ``reconcile_conversation_lane`` already promised nothing spawns there. The refusal is typed and raised before
    any process starts, so the reaper's refusal episode keeps the slot and retries it each tick; the same respawn
    starts the replacement once the window ends. The degraded executor covers the lane's turns meanwhile."""
    from supervisor import queue as q, task_reaper

    # The lane's spawn-refusal fact is module state: this test's refusals stay its own (the real lane never
    # reaches its spawn inside a window: the gate is closed there and it returns before spawning).
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", [""])
    dead = add_slot(1, lane=LANE_CONVERSATION)
    dead.proc.alive, dead.reaping = False, True
    monkeypatch.setattr(worker_chat_lane, "marker_window_closed", lambda: True)
    with pytest.raises(lifecycle.SpawnRefusedInMarkerWindow):
        lifecycle.respawn_worker(1)
    assert not pool.created and workers.WORKERS[1] is dead, "no child in the window; the dead slot keeps its place"
    # The reaper's door: the refusal opens its episode and hands the slot back to the next tick.
    monkeypatch.setattr(task_reaper, "_RESPAWN_REFUSALS", {})
    task_reaper._respawn_after_reap(q, workers, 1, expected_worker=dead)
    assert not pool.created and dead.reaping is False
    assert "SpawnRefusedInMarkerWindow" in task_reaper._RESPAWN_REFUSALS[1]["cause"]
    # Growth under demand and the pool's last member's replacement respect the same window: no child, the
    # dead member keeps its place (a non-last member is retired, never replaced, window or not).
    lifecycle.reconcile_worker_capacity(lambda: 3)
    assert not pool.created
    workers.WORKERS.pop(0)  # the dead carrier is the pool's last member now
    assert lifecycle.retire_or_replace_worker(1, dead) == "" and workers.WORKERS[1] is dead
    # The window ends: the same respawn starts the replacement and the episode closes.
    monkeypatch.setattr(worker_chat_lane, "marker_window_closed", lambda: False)
    task_reaper._respawn_after_reap(q, workers, 1, expected_worker=dead)
    assert len(pool.created) == 1 and workers.WORKERS[1] is not dead and 1 not in task_reaper._RESPAWN_REFUSALS


class _ObservedLifecycle:
    """The real lifecycle serializer, observed: every thread that begins a blocking acquire is named."""

    def __init__(self, inner):
        self._inner, self.waiting = inner, []

    def acquire(self, blocking=True, timeout=-1):
        if blocking:
            self.waiting.append(threading.current_thread().name)
        return self._inner.acquire(blocking, timeout)

    def release(self):
        self._inner.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


class _BoundedQ:
    """Q itself, taken with a bound: a reversed lock order fails this test instead of hanging the run."""

    def __init__(self, inner, bound):
        self._inner, self._bound = inner, bound

    def __enter__(self):
        if not self._inner.acquire(timeout=self._bound):
            raise TimeoutError("Q is held by a thread that waits for the lifecycle serializer")
        return self

    def __exit__(self, *exc):
        self._inner.release()


def test_a_stop_never_holds_q_while_a_carrier_spawn_holds_the_lifecycle_serializer(pool, monkeypatch):
    """One global lock order, lifecycle before Q (review C1). A carrier spawn (``replenish_after_claim`` from a
    Host thread, the tick's reconcile) holds the lifecycle serializer through its process start and then takes Q
    to install the slot; a stop on another thread (Restart, shutdown) must wait for the serializer BEFORE it takes
    Q. The spawn is the real ``_spawn_worker_slot``: its process start returns once the stop is blocked on the
    serializer, and its Q is bounded, so the reversed order (Q, then the serializer) fails here, not in a hang."""
    _stop_doubles(monkeypatch)
    add_slot(0, lane=LANE_PROJECT)
    serializer = _ObservedLifecycle(lifecycle._WORKER_LIFECYCLE_LOCK)
    monkeypatch.setattr(lifecycle, "_WORKER_LIFECYCLE_LOCK", serializer)
    monkeypatch.setattr(lifecycle, "_queue_lock", _BoundedQ(queue._queue_lock, 5.0))

    def start_once_the_stop_waits(ctx, wid, *args):
        deadline = time.monotonic() + 10
        while "stopper" not in serializer.waiting and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "stopper" in serializer.waiting, "the stop never reached the lifecycle serializer"
        return Process(7000 + wid)

    monkeypatch.setattr("supervisor.worker_process.spawn_worker_process", start_once_the_stop_waits)
    holding, spawned, stopped, failures = threading.Event(), [], [], []

    def spawner():
        try:
            with serializer:
                holding.set()
                spawned.append(lifecycle._spawn_worker_slot(5, lane=LANE_CONVERSATION))
        except BaseException as exc:
            failures.append(exc)
            holding.set()

    def stopper():
        try:
            stopped.append(workers.kill_workers(lanes=frozenset({LANE_PROJECT})))
        except BaseException as exc:
            failures.append(exc)

    spawn_thread = _THREAD(target=spawner, name="spawner", daemon=True)
    stop_thread = _THREAD(target=stopper, name="stopper", daemon=True)
    spawn_thread.start()
    assert holding.wait(10)
    stop_thread.start()
    spawn_thread.join(30)
    stop_thread.join(30)
    assert not spawn_thread.is_alive() and not stop_thread.is_alive()
    assert failures == [] and spawned == [True] and stopped == [True]
    assert workers.WORKERS[5].lane == LANE_CONVERSATION and 0 not in workers.WORKERS  # the project stop spared the carrier


def _inline_slot(wid=-2, busy="p-turn", alive=True, executor=EXECUTOR_INLINE_DEGRADED):
    proc = Process(None)
    proc.alive = alive
    slot = workers.Worker(wid, proc, InputQueue(), busy_task_id=busy, lane=LANE_CONVERSATION, executor=executor)
    slot.booting = slot.reaping = False
    workers.WORKERS[wid] = slot
    return slot


@pytest.mark.parametrize("executor", [EXECUTOR_INLINE_CALL, EXECUTOR_INLINE_DEGRADED, EXECUTOR_WORKER])
def test_queued_return_runs_after_peer_exits(pool, recovery, monkeypatch, executor):
    from supervisor.worker_process import WORKER_CUSTODY_FAILED

    workers.RUNNING.clear()
    dead = add_slot(0, lane=LANE_CONVERSATION)
    dead.active_capacity = dead.proc.alive = False  # Stop ended a parked turn
    if executor == EXECUTOR_WORKER:
        _stop_doubles(monkeypatch)
        project = workers.Worker(1, Process(7001), InputQueue(), lane=LANE_PROJECT, booting=True, reaping=True)
        workers.WORKERS[1] = project
    else:
        _inline_slot(1, executor=executor)
    conversation_lane._SPAWN_REFUSED[0] = "carrier_spawn_refused:OSError"
    monkeypatch.setattr(conversation_lane, "_SPAWN_RETRY_AT", lifecycle.WORKER_READY_WINDOW_SEC)
    row = _queue_return(pool)
    workers.assign_tasks()  # the dead sleeper comes up for retirement during the growth cooldown
    assert workers.PENDING == [row]
    if executor == EXECUTOR_WORKER:
        project.proc.alive, project.proc.exitcode = False, WORKER_CUSTODY_FAILED
        lifecycle._verify_worker_sha_after_spawn({1: project}, lifecycle.events_log_cursor(),
                                                 lifecycle.WORKER_READY_MAX_ATTEMPTS)
        assert workers._WORKER_POOL_DISABLED_REASON == "worker_readiness_exhausted" and 1 not in workers.WORKERS
    else:
        with queue._queue_lock:
            workers.WORKERS.pop(1)  # the thread finished
    with queue._queue_lock:
        assert conversation_lane.has_dispatch_tick()
    assert len(pool.created) == 1 and workers.PENDING == [row]
    assert _ready(workers.WORKERS[0])
    recovery.now = lifecycle.WORKER_READY_WINDOW_SEC
    workers.assign_tasks()
    assert not workers.PENDING and workers.RUNNING["returned"]["worker_id"] == 0


def test_update_hold_keeps_only_the_last_dead_carrier_beside_project_work(assigning, monkeypatch):
    for wid in (1, 2):
        slot = add_slot(wid, lane=LANE_CONVERSATION)
        slot.active_capacity = slot.proc.alive = False
    with monkeypatch.context() as patch:
        patch.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update")
        workers.assign_tasks()
    remaining, = conversation_lane.lane_carriers()
    assert not remaining.proc.is_alive() and not assigning.created
    workers.assign_tasks()
    assert len(assigning.created) == 1 and workers.WORKERS[remaining.wid].booting


class _GuardedTable(dict):
    """A live ``WORKERS`` table whose Python iterations fail if read without Q."""

    def __iter__(self):
        assert queue._queue_lock._is_owned(), "live WORKERS iterated outside Q"
        return super().__iter__()

    def values(self):
        assert queue._queue_lock._is_owned(), "live WORKERS.values() read outside Q"
        return super().values()

    def items(self):
        assert queue._queue_lock._is_owned(), "live WORKERS.items() read outside Q"
        return super().items()


def test_host_negative_pseudo_slot_alone_is_not_a_started_pool(pool, monkeypatch):
    """#3149: a negative Host pseudo-slot in ``WORKERS`` is never pool membership: availability stays ``no_workers``,
    neither ``reconcile_conversation_lane`` nor ``reconcile_worker_capacity`` treats the pool as started, and live
    membership/project reads take Q without holding Q across ``publish_awaiting_rows``."""
    table = _GuardedTable()
    monkeypatch.setattr(workers, "WORKERS", table)
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", id(table))
    workers.RUNNING.clear()
    _inline_slot(-2, busy="p-turn")
    with queue._queue_lock:
        waiting = conversation_lane.admit_turn(task("waiting", _is_direct_chat=True), chat_id=1, client_message_id="cm")
    assert conversation_lane.publish_awaiting_rows()
    workers.PENDING.append(task("queued"))

    assert not lifecycle.provides_pool(-2) and lifecycle.provides_pool(0)
    assert lifecycle.pool_member_count() == 0
    state = lifecycle._worker_pool_execution_state()
    assert state["available"] is False and state["disabled_reason"] == "no_workers" and state["worker_count"] == 0
    assert lifecycle.pool_slot_counts()["lane_carrier_total"] == 0

    conversation_lane.reconcile_conversation_lane()
    lifecycle.reconcile_worker_capacity(lambda: 1, lifecycle.pool_admission.read())
    with queue._queue_lock:
        assert set(workers.WORKERS) == {-2}
    assert pool.created == [] and waiting["worker_id"] is None and [row["id"] for row in workers.PENDING] == ["queued"]

    spare = add_slot(0, lane=LANE_CONVERSATION)
    real_publish, barrier_unlocked = conversation_lane.publish_awaiting_rows, []
    monkeypatch.setattr(conversation_lane, "publish_awaiting_rows",
                        lambda: barrier_unlocked.append(not queue._queue_lock._is_owned()) or real_publish())
    conversation_lane.reconcile_conversation_lane()
    assert barrier_unlocked == [True] and waiting["worker_id"] == 0 and spare.busy_task_id == "waiting"
    assert 1 in workers.WORKERS  # replenished beside -2, with Q dropped across publish_awaiting_rows


@pytest.mark.parametrize("wid, executor", [(-2, EXECUTOR_INLINE_DEGRADED), (1, EXECUTOR_INLINE_DEGRADED),
                                           (1, EXECUTOR_INLINE_CALL)])
def test_sole_physical_worker_beside_an_inline_slot_keeps_last_member_protections(pool, monkeypatch, wid, executor):
    """Even a positive inline address disappears with the turn. Keep the last physical worker through retirement."""
    import json
    from ouroboros.host_memory import MemorySnapshot
    from supervisor.pool_admission import Reading

    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", str(4))
    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", lambda: None)
    workers.RUNNING.clear()
    pool.original.busy_task_id = None
    host = _inline_slot(wid, executor=executor)

    lifecycle.reconcile_worker_capacity(lambda: 0)
    assert pool.original.in_q.empty() and not pool.original.retiring

    pool.original.proc.alive = False
    critical = Reading(MemorySnapshot(64 * 2 ** 30, 48 * 2 ** 30, pressure=True), "", "2026-11-24T00:00:00Z")
    assert lifecycle._replacement_waits(0, pool.original, critical) is True
    assert workers.WORKERS[0] is pool.original and pool.original.replacement_pressure_held is True
    rows = [json.loads(line) for line in (pool.root / "logs" / "supervisor.jsonl").read_text().splitlines()]
    assert rows[-1]["type"] == "worker_replacement_held" and rows[-1]["outcome"] == "kept_last_member"

    dead_id = -3 if wid < 0 else 2
    dead_host = _inline_slot(dead_id, busy=None, alive=False, executor=executor)
    assert lifecycle.retire_or_replace_worker(dead_id, dead_host) == "retired"
    assert dead_id not in workers.WORKERS and pool.created == []

    pool.original.replacement_pressure_held = False
    assert lifecycle.retire_or_replace_worker(0, pool.original) == ""  # no reading: last dead project member is held
    assert workers.WORKERS[0] is pool.original and pool.created == []

    reading = lifecycle.pool_admission.read()  # noncritical reading obtained outside Q
    assert lifecycle.retire_or_replace_worker(0, pool.original, reading=reading) == "replaced"
    assert len(pool.created) == 1 and workers.WORKERS[0] is not pool.original and workers.WORKERS[0].booting
    assert workers.WORKERS[wid] is host

    workers.WORKERS.clear()
    lone_dead_host = _inline_slot(wid, busy=None, alive=False, executor=executor)
    assert lifecycle.retire_or_replace_worker(wid, lone_dead_host) == "retired"
    assert workers.WORKERS == {} and len(pool.created) == 1
