"""The machine is the limit (pool-capacity D, owner Q1 = D): physical admission, one count, the optional owner cap.

Counts, never a clock. The machine is a ``MemorySnapshot`` stub (as ``tests/test_test_parallelism.py`` stubs it);
the pool is the real one (``tests/test_owner_wait_pool.pool``: real ``Worker`` slots, the real ``assign_tasks``).
Every guard is shown both ways in its test.
"""

from __future__ import annotations

import json
import pathlib
import time
import threading

_REAL_THREAD = threading.Thread

import pytest

from ouroboros.host_memory import DarwinVM, MemorySnapshot
from supervisor import conversation_lane, pool_admission, queue, worker_pool_lifecycle as lifecycle, workers
from tests.test_owner_wait_pool import InputQueue, Process, park, pool as pool  # noqa: F401 -- fixture
from tests.worker_pool_support import affirm_ready

GIB = 2 ** 30


def utc_now():
    import datetime as dt

    return dt.datetime.now(tz=dt.timezone.utc).isoformat()
_REAL_LANE_RECONCILE = conversation_lane.reconcile_conversation_lane  # the pool fixture stubs the lane's maintenance


@pytest.fixture
def assigning(pool, monkeypatch):  # noqa: F811 -- the imported fixture is this one's input
    from supervisor import evolution_lifecycle, state

    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "")  # no number: the machine is the limit
    monkeypatch.setattr(pool_admission, "_READY", {"seq": 0, "generation": None, "rss_bytes": None})
    monkeypatch.setattr(pool_admission, "_FACTS", {})
    monkeypatch.setattr(pool_admission, "_VM", {})
    return pool


def task(tid, **fields):
    return {"id": tid, "type": "task", "chat_id": 0, "text": "work", **fields}


def child(tid, parent="owner", depth=1):
    return task(tid, delegation_role="subagent", root_task_id="owner", parent_task_id=parent, depth=depth)


def machine(monkeypatch, available_gib, *, total_gib=10, pressure=False, calls=None, vm=None, admission_gib=None):
    """The host reading: ``total_gib`` with ``available_gib`` reclaimable; a reserve of 10% (1 GiB of 10)."""
    def physical_memory():
        if calls is not None:
            calls.append((queue._queue_lock._is_owned(), lifecycle._WORKER_LIFECYCLE_LOCK._is_owned()))
        return MemorySnapshot(
            int(total_gib * GIB), int(available_gib * GIB), pressure, vm,
            None if admission_gib is None else int(admission_gib * GIB))

    monkeypatch.setattr(pool_admission, "physical_memory", physical_memory)


def starts(reading=None):
    with queue._queue_lock:
        return lifecycle.admissible_starts(pool_admission.read() if reading is None else reading)


def booting_slot(wid, lane="project"):
    slot = workers.Worker(wid, Process(500 + wid), InputQueue(), reaping=True, booting=True, lane=lane)
    workers.WORKERS[wid] = slot
    return slot


def handoff(slot):
    """The dispatcher's token of the physical handoff the slot's RUNNING row holds (``_bind_running``)."""
    return str(workers.RUNNING.get(slot.busy_task_id, {}).get("phase_generation") or "")


def loaded(slot, size):
    """``slot``'s own process measured ``size`` now with its task's context in it (``conversation_lane.loaded_rss``)."""
    conversation_lane.note_loaded_rss(slot, {"rss_bytes": size, "rss_measure": "current", "loaded": True,
                                             "pid": slot.proc.pid, "at": time.monotonic()}, slot.busy_task_id,
                                      handoff(slot))


def beating(slot, size, measure="current", *, at, job=None):
    """A macOS heartbeat of the slot's own process and handoff, measured at a test-chosen monotonic time; ``job``: the
    peak its turn's memory-view job measured of itself, once that job has ended."""
    conversation_lane.note_carrier_rss(slot, {"rss_bytes": size, "rss_measure": measure, "pid": slot.proc.pid,
                                              "phase_generation": handoff(slot), "at": at,
                                              **({"view_job_bytes": job} if job else {})},
                                       slot.busy_task_id, generation=handoff(slot))


def macos(monkeypatch, available_gib=9):
    """A macOS reading (a ``DarwinVM`` sample): 8 GiB above the 1 GiB reserve by default."""
    machine(monkeypatch, available_gib, vm=DarwinVM(16384, {}, 1, 1.0))


def measuring(monkeypatch, *sizes, platform_macos=True):
    """The worker side of a test: its platform, its process (pid 42, the fixture's slot) and its own sizes in order,
    so no test depends on the host's RSS reader; returns the measurements taken."""
    from types import SimpleNamespace

    taken, left = [], iter(sizes)

    def carrier_rss():
        taken.append(next(left))
        return {"rss_bytes": taken[-1], "rss_measure": "current"}

    monkeypatch.setattr(conversation_lane, "IS_MACOS", platform_macos)
    monkeypatch.setattr(conversation_lane, "os", SimpleNamespace(getpid=lambda: 42))
    monkeypatch.setattr(conversation_lane, "carrier_rss", carrier_rss)
    return taken


def readiness_park(wid):
    slot = booting_slot(wid)
    slot.proc.alive = False
    lifecycle._replace_or_park_unready_slot(wid, slot, 0, 0.0, lifecycle.WORKER_READY_MAX_ATTEMPTS)
    assert slot.readiness_exhausted
    return slot


@pytest.mark.parametrize("reading, admitted", [(None, 0), (pool_admission.PROBE, 1)])
def test_one_readiness_park_leaves_a_waiting_parent_its_floor_and_two_stop_growth(
        assigning, monkeypatch, reading, admitted):
    from ouroboros.context_runtime_facts import _queue_context_fact
    from ouroboros.engine_facts import engine_pool_line

    park(assigning)
    machine(monkeypatch, 0.1)  # no room: the floor is the waiting parent's one start (critical pressure: below)
    assert starts() == 1
    memory_fact = pool_admission.facts()
    with queue._queue_lock:
        assert lifecycle.admissible_starts(reading) == admitted
    assert pool_admission.facts() == memory_fact, "passes without a reading retain ordinary memory facts"
    readiness_park(1)
    workers.PENDING.append(child("child"))
    workers.assign_tasks()
    assert len(assigning.created) == 1, "one park cannot deadlock a healthy parent waiting for its queued child"
    failed = workers.WORKERS[2]
    failed.proc.alive = False
    lifecycle._replace_or_park_unready_slot(2, failed, 0, 0.0, lifecycle.WORKER_READY_MAX_ATTEMPTS)
    assert pool_admission.parked(lifecycle.project_slots()) == 2
    for _ in range(2):
        workers.assign_tasks()
    assert len(assigning.created) == 1 and workers.worker_pool_admission_state()["available"]
    queue.persist_queue_snapshot("readiness_finiteness")
    fact = _queue_context_fact({"budget_drive_root": str(assigning.root)})["memory_admission"]
    assert fact["read_at"] and fact["starts_admitted"] == 0
    assert fact["reason"] == "worker_readiness_finiteness", "publish the refusal, not the older memory reason"
    assert "worker_readiness_finiteness" in engine_pool_line(assigning.root)
    # An already-booting worker's success resets the count, even though both exhausted slots remain.
    fresh = booting_slot(3)
    assert lifecycle._open_ready_slot(3, fresh, {"pid": fresh.proc.pid}, "", 0, 0.0, 1)
    assert pool_admission.parked(lifecycle.project_slots()) == 0
    with queue._queue_lock:
        assert lifecycle.admissible_starts(reading) == admitted
    assert pool_admission.facts() == {}, "a ready retracts the finiteness refusal even without a memory reading"
    queue.persist_queue_snapshot("readiness_recovered")
    assert "worker_readiness_finiteness" not in engine_pool_line(assigning.root)
    workers.assign_tasks()
    assert workers.RUNNING["child"]["worker_id"] == 3


@pytest.mark.parametrize("state", ["acting", "waiting", "idle"])
def test_thirty_ready_processes_keep_growing_through_a_readiness_blip(assigning, monkeypatch, state):
    machine(monkeypatch, 90, total_gib=100)
    for wid in range(30):
        tid = f"live-{wid}"
        slot = affirm_ready(workers.Worker(wid, Process(500 + wid), InputQueue(), busy_task_id=tid))
        slot.rss = {"rss_bytes": GIB}
        workers.WORKERS[wid] = slot
        workers.RUNNING[tid] = {"task": task(tid), "worker_id": wid}
        if state == "waiting":
            slot.active_capacity = False
            workers.RUNNING[tid]["owner_wait"] = {"state": "waiting"}
        elif state == "idle":
            slot.busy_task_id = None
            del workers.RUNNING[tid]
    workers.RUNNING.pop("owner")
    readiness_park(30)
    assert starts() > 0, "acting, waiting and idle ready processes all sustain growth through a blip"
    workers.PENDING.extend(task(f"new-{i}") for i in range(31 if state == "idle" else 1))
    workers.assign_tasks()
    workers.assign_tasks()
    assert len(assigning.created) == 1


@pytest.mark.parametrize("state", ["dead", "unready", "reaping", "conversation", "inline"])
def test_only_live_ready_project_processes_allow_growth_past_a_park(assigning, state):
    slot = assigning.original
    readiness_park(1)
    if state == "dead":
        slot.proc.alive = False
    elif state == "unready":
        slot.ready_identity = None
    elif state == "reaping":
        slot.reaping = True
    elif state == "conversation":
        slot.lane = "conversation"
    else:
        slot.executor = "inline_degraded"
    assert starts(pool_admission.PROBE) == 0
    assert pool_admission.facts()["reason"] == "worker_readiness_finiteness"
    slot.proc.alive, slot.reaping, slot.lane, slot.executor = True, False, "project", "worker"
    affirm_ready(slot)
    assert starts() > 0


def test_a_broken_checkout_stops_after_one_park_and_is_exhausted(assigning):
    workers.WORKERS.clear()
    # The dead parent's unsettled row keeps teardown pending while admission already sees exhaustion.
    readiness_park(1)
    workers.PENDING.append(task("unstarted"))
    for _ in range(2):
        assert starts(pool_admission.PROBE) == 0
        workers.assign_tasks()
    assert not assigning.created
    assert workers._worker_pool_execution_state()["disabled_reason"] == "worker_readiness_exhausted"
    workers.RUNNING.clear()
    assert lifecycle.disable_exhausted_worker_pool()
    assert not workers._worker_pool_execution_state()["available"]


# ---- D-a/D-b: available - R >= T * (B + 1) per start; the floor; pressure; an unknown reading --------------------

def test_room_admits_k_starts_and_starting_processes_of_both_lanes_take_their_share(assigning, monkeypatch):
    """T = 1 GiB (the parent's own heartbeat size), R = 1 GiB of 10: room for k admits exactly k; each process still
    starting, project or conversation, takes one T of it."""
    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    for k in (0, 1, 3):
        machine(monkeypatch, 1 + k)
        assert starts() == k, k
    machine(monkeypatch, 1 + 3)
    booting_slot(5)
    assert starts() == 2, "a starting project process reduces the room"
    booting_slot(6, lane="conversation")
    assert starts() == 1, "a starting conversation carrier is inside B too"
    facts = pool_admission.facts()
    assert (facts["available_bytes"], facts["reserve_bytes"], facts["typical_worker_bytes"],
            facts["starting_processes"], facts["starts_admitted"], facts["reason"]) == (
        4 * GIB, GIB, GIB, 2, 1, "memory_room")


def test_a_starts_price_is_its_worker_and_the_view_job_that_loads_it(assigning, monkeypatch):
    """A start reads its memory view in a job that is gone when the read is (``memory_view_job``), so no process's own
    size holds it: the job's peak rides its worker's size reading under that reading's own checks, and a start is
    priced ``T`` plus the largest a live worker reported. ``T`` itself stays the workers' size; a reading of another
    process, an earlier read or a dead process sizes nothing."""
    slot = assigning.original
    slot.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    machine(monkeypatch, 1 + 6)
    assert starts() == 6 and pool_admission.view_job_size(workers.WORKERS.values()) == 0
    assert "view_job_bytes" not in pool_admission.facts()
    conversation_lane.note_carrier_rss(slot, {"rss_bytes": GIB, "rss_measure": "current", "view_job_bytes": 2 * GIB}, "owner")
    assert starts() == 2  # 6 GiB of room hold two starts of 1 + 2 GiB
    facts = pool_admission.facts()
    assert (facts["typical_worker_bytes"], facts["view_job_bytes"]) == (GIB, 2 * GIB), "two measures, never one sum"
    # macOS: the first loaded reading after a build carries that build's job; it replaces by the read's own time.
    reading = {"rss_bytes": GIB, "rss_measure": "current", "loaded": True, "pid": slot.proc.pid, "at": 10.0}
    conversation_lane.note_loaded_rss(slot, {**reading, "view_job_bytes": GIB}, slot.busy_task_id, handoff(slot))
    assert pool_admission.view_job_size(workers.WORKERS.values()) == GIB
    conversation_lane.note_loaded_rss(slot, {**reading, "at": 10.5, "view_job_bytes": GIB // 4}, slot.busy_task_id, handoff(slot))
    assert pool_admission.view_job_size(workers.WORKERS.values()) == GIB, "a helper's small read lowers no known price"
    conversation_lane.note_loaded_rss(slot, {**reading, "at": 9.0, "view_job_bytes": 5 * GIB}, slot.busy_task_id, handoff(slot))
    conversation_lane.note_carrier_rss(slot, {**reading, "pid": 7, "at": 11.0, "phase_generation": handoff(slot),
                                              "view_job_bytes": 4 * GIB}, slot.busy_task_id, generation=handoff(slot))
    assert pool_admission.view_job_size(workers.WORKERS.values()) == GIB, "an earlier read or another process sizes nothing"
    slot.proc.alive = False
    assert pool_admission.view_job_size(workers.WORKERS.values()) == 0, "a dead process reports nothing"


def test_confirmed_critical_pressure_admits_no_start_and_an_unread_verdict_admits_as_before(assigning, monkeypatch):
    """Pressure refuses only a new process. A confirmed critical verdict admits none, the floor included (owner
    choice, 2026-11-14); without it the floor (nothing acting, nothing starting) still admits exactly one, with room
    or without, and one starting process takes it back. An unread verdict (None) is published as unknown and admits
    exactly what a reading without critical pressure admits: unknown is neither critical nor normal."""
    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    machine(monkeypatch, 9, pressure=True)
    assert starts() == 0 and pool_admission.facts()["reason"] == "memory_pressure_critical"
    machine(monkeypatch, 0.5)  # no room at all
    assert starts() == 0 and pool_admission.facts()["reason"] == "memory_full"
    for pressure, published in ((False, "not_critical"), (None, "unknown")):
        machine(monkeypatch, 9, pressure=pressure)
        facts = pool_admission.facts() if starts() == 8 else pytest.fail(f"room decides beside {published}")
        assert (facts["pressure"], facts["reason"]) == (published, "memory_room")
    workers.RUNNING.clear()
    assigning.original.busy_task_id = None
    assigning.original.ready_identity = None  # not idle either: nothing acts, nothing starts
    machine(monkeypatch, 9, pressure=True)
    assert starts() == 0, "nothing acts or starts, and still a confirmed critical verdict admits no start"
    facts = pool_admission.facts()
    assert facts["read_at"] and (facts["pressure"], facts["starts_admitted"], facts["reason"]) == (
        "critical", 0, "memory_pressure_critical")
    for pressure, available in ((False, 0.5), (None, 0.5), (None, 9)):
        machine(monkeypatch, available, pressure=pressure)
        assert starts() == (1 if available < 1 else 8), "the floor admits one start; an unread verdict, as before"
    machine(monkeypatch, 0.5)
    booting_slot(5)
    assert starts() == 0, "one starting process: the floor is spent"


def test_a_waiting_parents_child_waits_out_critical_pressure_visibly_stoppably_and_starts_when_it_clears(
        assigning, monkeypatch):
    """The floor once started a new process for a parent that waits on its own process (holding its memory) for
    its queued child, even under critical pressure. Now that child waits while the kernel confirms critical: no
    process starts, the published facts date the wait and name its reason for the mind (runtime facts, the pool
    line its schedule_subagent result carries) and the owner (/status), Stop settles a waiting row before it starts
    as any queued row, the
    conversation lane still gets its carrier, and the first pass whose reading is not critical starts the child
    with no other actor's help. Reuse and a warm return never ask (``test_an_idle_process_and_a_warm_return_go_at_
    zero_room``)."""
    from ouroboros import cancel_intents
    from ouroboros.context_runtime_facts import _queue_context_fact
    from ouroboros.engine_facts import engine_pool_line
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.state import status_text

    monkeypatch.setattr(workers, "_emit_task_done_terminal", lambda *args, **kwargs: True)
    park(assigning)  # the parent waits on its own process for what it queued
    calls = []
    machine(monkeypatch, 9, pressure=True, calls=calls)
    for tid in ("child", "stopped"):
        write_task_result(assigning.root, tid, "scheduled")
        workers.PENDING.append({**child(tid), "admitted_dispatch": "none"})
    for _tick in range(3):
        workers.assign_tasks()
    assert not assigning.created and [row["id"] for row in workers.PENDING] == ["child", "stopped"]
    assert calls == [(False, False)] * 3, "one reading a pass, outside Q and the serializer: no busy loop"
    queue.persist_queue_snapshot("memory_pressure_wait")
    fact = _queue_context_fact({"budget_drive_root": str(assigning.root)})["memory_admission"]
    assert fact["read_at"] and (fact["pressure"], fact["starts_admitted"], fact["reason"]) == (
        "critical", 0, "memory_pressure_critical")
    line = engine_pool_line(assigning.root)
    assert "kernel pressure critical" in line and "new processes admitted 0 (memory_pressure_critical)" in line
    owner = status_text(workers.WORKERS, workers.PENDING, workers.RUNNING).splitlines()  # the owner's /status
    assert f"memory_admission: no new project process starts: the kernel reports critical memory pressure (read " \
           f"{fact['read_at']}); queued work that needs one waits and starts by itself once a reading is not " \
           "critical; Stop ends a queued task" in owner and owner.index("pending: 2") + 1 == owner.index(
               next(row for row in owner if row.startswith("memory_admission: ")))
    cancel_intents.request_cancel(assigning.root, "stopped", reason="owner stop while it waited")
    workers.assign_tasks()
    queue.drive_cancel_intent_scope("stopped")  # its Stop's own custody ends it, not the pass
    assert [row["id"] for row in workers.PENDING] == ["child"] and not assigning.created
    assert load_task_result(assigning.root, "stopped")["status"] == "cancelled", "Stop ended a waiting row"
    monkeypatch.setattr(conversation_lane, "reconcile_conversation_lane", _REAL_LANE_RECONCILE)
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", id(workers.WORKERS))  # a started generation
    lifecycle.reconcile_worker_capacity(lambda: 0, pool_admission.read())
    lane = [slot for slot in workers.WORKERS.values() if slot.lane == "conversation"]
    assert len(lane) == 1 and assigning.created == [lane[0].proc], "the conversation lane stays outside admission"
    machine(monkeypatch, 9)  # the verdict clears
    workers.assign_tasks()
    assert len(assigning.created) == 2 and [row["id"] for row in workers.PENDING] == ["child"]
    assert pool_admission.facts()["reason"] == "memory_room", "the next pass admitted the start on its own"
    owner = status_text(workers.WORKERS, workers.PENDING, workers.RUNNING)
    assert "no new project process starts" not in owner and "new project process(es) admitted (memory_room), " \
           "kernel pressure not_critical (read " in owner


def _held_rows(root) -> list:
    path = root / "logs" / "supervisor.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [row for row in rows if row.get("type") == "worker_replacement_held"]


def _dies_idle(slot):
    """The slot's process died with no task left on it (a crash, a reap, jetsam): the reaper's respawn comes next."""
    slot.proc.alive = False
    slot.busy_task_id = None
    workers.RUNNING.pop("owner", None)


def _lane_spare():
    workers.WORKERS[7] = affirm_ready(workers.Worker(7, Process(507), InputQueue(), lane="conversation"))
    return workers.WORKERS[7]


def test_a_dead_project_slot_is_not_replaced_under_confirmed_critical_and_the_next_pass_admits_a_process(
        assigning, monkeypatch):
    """A replacement is bound to no task (once ready it takes the first queued row, new work included), so a confirmed
    critical verdict holds it like any start. Through the reaper's own respawn the dead slot is forgotten on a reading
    taken outside Q and the lifecycle serializer, and is never told as a refused respawn; the queued
    retry and new work wait; the next ordinary pass whose reading is not critical starts a process by the old policy."""
    from supervisor import task_reaper

    monkeypatch.setattr(task_reaper, "_RESPAWN_REFUSALS", {})
    spare, calls, original = _lane_spare(), [], assigning.original
    machine(monkeypatch, 9, pressure=True, calls=calls)
    _dies_idle(original)
    task_reaper._respawn_after_reap(queue, workers, 0, expected_worker=original)
    assert calls == [(False, False)], "one reading, outside both locks"
    assert not assigning.created and 0 not in workers.WORKERS and workers.WORKERS == {7: spare}
    assert task_reaper._RESPAWN_REFUSALS == {}, "a held replacement is no refused respawn"
    assert [(row["outcome"], row["reason"]) for row in _held_rows(assigning.root)] == [
        ("retired", "memory_pressure_critical")]
    assert workers.worker_pool_admission_state()["available"], "the table keeps its member: the pool stays enabled"
    workers.PENDING.extend([task("owner-retry", _attempt=2), task("new-work")])
    for _tick in range(2):
        workers.assign_tasks()
    assert not assigning.created and pool_admission.facts()["reason"] == "memory_pressure_critical"
    machine(monkeypatch, 9)  # the verdict clears: the ordinary pass admits, by the old policy
    workers.assign_tasks()
    (fresh,) = [slot for slot in workers.WORKERS.values() if slot.booting]
    assert len(assigning.created) == 1 and fresh.lane == "project"
    fresh.reaping = False
    affirm_ready(fresh)
    workers.assign_tasks()
    assert workers.RUNNING["owner-retry"]["worker_id"] == fresh.wid


@pytest.mark.parametrize("pressure, lane", [(None, "project"), (False, "project"), (True, "conversation")],
                         ids=["unread-verdict", "not-critical", "conversation-lane"])
def test_unknown_and_not_critical_replace_as_before_and_the_conversation_lane_is_never_held(
        assigning, monkeypatch, pressure, lane):
    from supervisor import task_reaper

    calls, original = [], assigning.original
    machine(monkeypatch, 9, pressure=pressure, calls=calls)
    original.lane = lane
    _dies_idle(original)
    task_reaper._respawn_after_reap(queue, workers, 0, expected_worker=original)
    fresh = workers.WORKERS[0]
    assert fresh is not original and fresh.booting and len(assigning.created) == 1 and not _held_rows(assigning.root)
    assert calls == ([] if lane == "conversation" else [(False, False)]), "the lane never reads the machine"


def test_the_tables_last_member_stays_dead_through_critical_and_is_replaced_in_place_after_it(assigning, monkeypatch):
    """Growth needs a member, so the table's dead last member is never forgotten: under a confirmed critical verdict
    it stays, handed back to the crash detector (reaping cleared) and decided again each tick, one row for the whole
    hold, the pool enabled; ``retire_or_replace_worker`` (an idle retirement, a dead sleeper) holds it alike; the first
    reading that is not critical replaces it in place, as before."""
    from supervisor import task_reaper

    machine(monkeypatch, 9, pressure=True)
    original = assigning.original
    _dies_idle(original)
    for _tick in range(2):
        original.reaping = True  # the crash detector's hand-back
        task_reaper._respawn_after_reap(queue, workers, 0, expected_worker=original)
        assert workers.WORKERS == {0: original} and not original.reaping and not original.booting
    assert lifecycle.retire_or_replace_worker(0, original) == "" and workers.WORKERS == {0: original}
    assert [row["outcome"] for row in _held_rows(assigning.root)] == ["kept_last_member"]
    assert not assigning.created and workers.worker_pool_admission_state()["available"]
    machine(monkeypatch, 9)
    task_reaper._respawn_after_reap(queue, workers, 0, expected_worker=original)
    assert workers.WORKERS[0] is not original and workers.WORKERS[0].booting and len(assigning.created) == 1


def test_a_failed_readiness_respawn_is_held_too_never_parked_or_counted_as_exhaustion(assigning, monkeypatch):
    """Not the table's last member, it stays too: its spent attempt waits on it for the crash detector."""
    _lane_spare()
    machine(monkeypatch, 9, pressure=True)
    slot = booting_slot(5)
    slot.proc.alive = False  # its stop is confirmed; one attempt is spent
    lifecycle._replace_or_park_unready_slot(5, slot, 0, 0.0, 1)
    assert workers.WORKERS[5] is slot and not slot.readiness_exhausted and not assigning.created
    assert not slot.booting and not slot.reaping and slot.replacement_ready_attempt == 2
    assert workers._worker_pool_execution_state()["disabled_reason"] == ""
    assert [row["outcome"] for row in _held_rows(assigning.root)] == ["kept_readiness_attempt"]


def test_readiness_attempts_beside_a_lane_spare_count_through_critical_holds_and_park(assigning, monkeypatch):
    """Astra r1: a non-last slot past its first readiness attempt was retired under critical and the next start
    counted from 1, so a never-ready checkout restarted forever. Through the crash detector's own respawn its count
    now reaches each replacement and the bound parks it as on a calm machine; one row per hold."""
    from types import SimpleNamespace

    from supervisor import task_reaper

    workers.WORKERS.clear()
    workers.RUNNING.clear()
    lane, attempts = _lane_spare(), []
    monkeypatch.setattr(lifecycle.threading, "Thread",
                        lambda **kw: attempts.append(kw["args"][2]) or SimpleNamespace(start=lambda: None))
    machine(monkeypatch, 9)
    lifecycle.reconcile_worker_capacity(lambda: 1, pool_admission.read())
    while True:
        (slot,) = lifecycle.project_slots()
        slot.proc.alive = False  # confirmed teardown after this readiness attempt timed out
        machine(monkeypatch, 9, pressure=True)
        lifecycle._replace_or_park_unready_slot(slot.wid, slot, 0, 0.0, attempts[-1])
        if slot.readiness_exhausted:
            break
        assert workers.WORKERS == {lane.wid: lane, slot.wid: slot} and not slot.reaping
        machine(monkeypatch, 9)
        slot.reaping = True  # the crash detector's hand-back
        task_reaper._respawn_after_reap(queue, workers, slot.wid, expected_worker=slot)
    assert attempts == list(range(1, lifecycle.WORKER_READY_MAX_ATTEMPTS + 1))
    assert workers._worker_pool_execution_state()["disabled_reason"]
    assert [row["outcome"] for row in _held_rows(assigning.root)] == (
        ["kept_readiness_attempt"] * (lifecycle.WORKER_READY_MAX_ATTEMPTS - 1))


def test_an_unknown_reading_admits_one_starting_process_at_a_time_or_the_owners_cap(assigning, monkeypatch):
    """No reading (an unsupported platform, a failed probe, an unreadable cgroup limit): one starting process at a
    time, said as memory_unmeasured; with the owner's cap set, the cap decides. Nothing is kept: the next pass reads."""
    monkeypatch.setattr(pool_admission, "physical_memory", lambda: None)
    reading = pool_admission.read()
    assert reading.memory is None and reading.unmeasured.startswith("memory_unmeasured: ")
    assert starts(reading) == 1 and pool_admission.facts()["reason"].startswith("memory_unmeasured: ")
    booting_slot(5)
    assert starts(reading) == 0, "one at a time"
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "4")
    assert starts(reading) == 2, "the owner's cap: 4 less one acting and one starting"
    machine(monkeypatch, 9)
    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    assert starts() == 2 and pool_admission.facts()["status"] == "measured", "the next pass reads again"


def test_the_typical_size_is_the_heartbeat_mean_else_this_generations_ready_size_else_only_the_floor(
        assigning, monkeypatch):
    machine(monkeypatch, 9)
    assigning.original.rss = None  # no report yet
    assert pool_admission.typical_size(workers.WORKERS.values()) == (None, "unknown")
    assert starts() == 0 and pool_admission.facts()["reason"] == "worker_size_unknown", "only the floor admits"
    pool_admission.note_ready({"rss_bytes": GIB // 4})
    assert pool_admission.typical_size(workers.WORKERS.values()) == (GIB // 4, "worker_ready")
    carrier = affirm_ready(workers.Worker(3, Process(503), InputQueue(), lane="conversation"))
    inline = affirm_ready(workers.Worker(4, Process(504), InputQueue(), executor="inline_degraded"))
    workers.WORKERS.update({3: carrier, 4: inline})
    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    carrier.rss = {"rss_bytes": 3 * GIB, "rss_measure": "footprint"}
    inline.rss = {"rss_bytes": 40 * GIB, "rss_measure": "current"}  # the server's own size: never a worker's
    assert pool_admission.typical_size(workers.WORKERS.values()) == (2 * GIB, "heartbeat_mean")
    carrier.proc.alive = False  # a dead process reports nothing
    assert pool_admission.typical_size(workers.WORKERS.values()) == (GIB, "heartbeat_mean")


def test_an_idle_process_and_a_warm_return_go_at_zero_room(assigning, monkeypatch):
    """Reuse and return never ask the machine: with no room at all, the idle worker takes queued work and a parked
    author's wake continues on its own process."""
    from supervisor import worker_owner_wait

    calls = []
    machine(monkeypatch, 0.1, pressure=True, calls=calls)
    park(assigning)
    idle = affirm_ready(workers.Worker(1, Process(43), InputQueue()))
    workers.WORKERS[1] = idle
    workers.PENDING.append(task("queued"))
    worker_owner_wait.handle_owner_wait({**assigning.event, "phase": "resume"}, workers)
    workers.assign_tasks()
    assert assigning.original.in_q.get_nowait()["phase"] == "resume_granted"
    assert workers.RUNNING["queued"]["worker_id"] == 1 and calls == [], "nothing was read: nothing new started"
    workers.PENDING.append(task("another"))  # the other direction: work no process carries asks the machine
    workers.assign_tasks()
    assert len(calls) == 1 and not assigning.created and "another" not in workers.RUNNING


# ---- D-f: once a pass, outside Q and the serializer, only when chosen work needs a new process -----------------

@pytest.mark.parametrize("ready, booting, rows, cap, pressure, reads, starts_expected", [
    ("idle", 0, 4, "", False, 1, 3),
    ("idle", 1, 4, "", False, 1, 2),
    ("booting", 0, 2, "", False, 1, 1),
    ("during_growth", 0, 4, "", False, 1, 3),
    ("idle", 1, 2, "", False, 0, 0),
    ("idle", 0, 4, "2", False, 0, 0),
    ("idle", 0, 4, "3", False, 1, 1),
    ("idle", 0, 4, "", True, 1, 0),
])
def test_one_pass_reuses_the_ready_worker_and_sizes_only_uncovered_work(
        assigning, monkeypatch, ready, booting, rows, cap, pressure, reads, starts_expected):
    from supervisor import dispatch_choice

    calls = []
    machine(monkeypatch, 9, pressure=pressure, calls=calls)
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", cap)
    slot = booting_slot(1)
    if booting:
        booting_slot(2)
    if ready == "idle":
        slot.reaping = False
        affirm_ready(slot)
    else:
        screen = dispatch_choice._screen

        def open_during_screen(*args, **kwargs):
            result = screen(*args, **kwargs)
            if slot.booting and (calls or ready == "booting"):
                assert not queue._queue_lock._is_owned()
                with queue._queue_lock:
                    slot.reaping = False
                    affirm_ready(slot)
            return result

        monkeypatch.setattr(dispatch_choice, "_screen", open_during_screen)
    workers.PENDING.extend(child(f"c{i}") for i in range(rows))
    workers.assign_tasks()
    assert slot.in_q.get_nowait()["id"] == "c0" and slot.in_q.empty()
    assert [row["id"] for row in workers.PENDING] == [f"c{i}" for i in range(1, rows)]
    assert (calls, len(assigning.created)) == ([(False, False)] * reads, starts_expected)


@pytest.mark.parametrize("opens, new", [(True, False), (False, True), (True, True)])
def test_one_memory_read_keeps_the_tighter_start_allowance_during_screening(assigning, monkeypatch, opens, new):
    from supervisor import dispatch_choice

    calls = []
    machine(monkeypatch, 3, calls=calls)  # four half-GiB starts above the reserve, counting both lanes
    lane = booting_slot(1, lane="conversation") if opens else None
    screen = dispatch_choice._screen

    def change_during_screen(*args, **kwargs):
        result = screen(*args, **kwargs)
        if calls and (lane.booting if opens else 2 not in workers.WORKERS):
            with queue._queue_lock:
                if opens:
                    lane.reaping = False
                    affirm_ready(lane)
                if new:
                    booting_slot(2, lane="conversation")
        return result

    monkeypatch.setattr(dispatch_choice, "_screen", change_during_screen)
    workers.PENDING.extend(task(f"work-{i}") for i in range(6))
    workers.assign_tasks()
    assert calls == [(False, False)] and len(assigning.created) == 4 - opens - new


def test_same_sample_counts_a_boot_once_through_loading_and_another_boot_separately(assigning, monkeypatch):
    macos(monkeypatch)
    loaded(assigning.original, 2 * GIB)
    slot = booting_slot(1, lane="conversation")
    reading = pool_admission.read()
    assert starts(reading) == 3
    slot.reaping = False
    affirm_ready(slot)
    slot.busy_task_id = "first"
    workers.RUNNING["first"] = {"task": task("first"), "worker_id": 1}
    assert starts(reading) == 3 and pool_admission.facts()["unsized_processes"] == 1
    loaded(slot, 2 * GIB)
    booting_slot(2, lane="conversation")
    assert starts(reading) == 2 and pool_admission.facts()["unsized_processes"] == 0
    assert starts() == 3, "a fresh sample accounts for the loaded process in available memory"


@pytest.mark.parametrize("control", ["none", "stop", "pause"])
def test_the_idle_workers_new_launch_claim_is_charged_before_buying_starts(assigning, monkeypatch, control):
    from supervisor import task_lifecycle, workspace_preparation

    jobs, calls = [], []
    generation = workspace_preparation.PreparationGeneration()
    monkeypatch.setattr(generation, "submit", lambda job, lane: jobs.append(job) or True)
    monkeypatch.setattr(workspace_preparation, "_CURRENT", [generation])
    loaded(assigning.original, 2 * GIB)
    machine(monkeypatch, 5, calls=calls, vm=DarwinVM(16384, {}, 1, 1.0))
    idle = workers.WORKERS[1] = affirm_ready(workers.Worker(1, Process(501), InputQueue()))
    workers.PENDING.extend(child(f"c{i}") for i in range(4))
    workers.assign_tasks()
    assert idle.busy_task_id == "c0" and len(jobs) == 1 and idle.in_q.empty()
    assert calls == [(False, False)] and len(assigning.created) == 1
    assert pool_admission.facts()["unsized_charge_bytes"] == 2 * GIB
    with queue._queue_lock:
        if control == "stop":
            monkeypatch.setattr(task_lifecycle, "CANCELLED_ROOT_FENCES", {"owner": "stopped"})
        elif control == "pause":
            queue.BUDGET_ROOT_FENCES["owner"] = {"cause": "owner_pause", "fence_id": "later"}
    jobs.pop()()
    if control == "none":
        assert idle.in_q.get_nowait()["id"] == "c0" and idle.in_q.empty()
    else:
        assert idle.in_q.empty() and idle.busy_task_id is None and "c0" not in workers.RUNNING
        assert workers.PENDING[0]["id"] == "c0" and "_launch_claim" not in workers.PENDING[0]


def test_the_machine_is_read_once_a_pass_outside_q_and_the_serializer_and_never_beside_an_idle_process(
        assigning, monkeypatch):
    calls, measured = [], []
    machine(monkeypatch, 9, calls=calls, vm=DarwinVM(16384, {}, 1, 1.0))
    monkeypatch.setattr(DarwinVM, "measurement", lambda self, previous=None: measured.append(
        (queue._queue_lock._is_owned(), lifecycle._WORKER_LIFECYCLE_LOCK._is_owned())) or {})
    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    loaded(assigning.original, GIB)  # macOS: a worker sized with its task's context in it, so growth can be admitted
    workers.assign_tasks()
    assert calls == [], "nothing queued: nothing read"
    workers.PENDING.extend([task("held", _owner_hold={"reason": "owner"})])
    workers.assign_tasks()
    assert calls == [], "a held row is no work: nothing read"
    workers.PENDING.extend(task(f"t{i}") for i in range(5))
    workers.assign_tasks()
    assert calls == [(False, False)], "one reading, outside Q and outside the lifecycle serializer"
    assert measured == calls, "macOS's measurement is taken with it, outside both"
    assert len(assigning.created) == 5
    print(f"MEMORY_READINGS_PER_PASS {{'idle': 0, 'nothing_queued': 0, 'held_only': 0, 'growth': {len(calls)}}}")
    for slot in workers.WORKERS.values():
        slot.reaping = False
        affirm_ready(slot)
    del calls[:]
    workers.assign_tasks()  # five idle processes take the five rows
    assert calls == [] and len(workers.RUNNING) == 6
    from supervisor import worker_assignment

    def contended(_queue, row, _worker, *, deferred=None, off_q=None):  # the same work retries, still demand
        deferred.add(row["id"])
        return False

    workers.WORKERS[99] = affirm_ready(workers.Worker(99, Process(2147483299), InputQueue()))
    workers.PENDING.append(task("deferred"))
    monkeypatch.setattr(worker_assignment, "_claim_worker_launch", contended)
    workers.assign_tasks()
    assert calls == [] and "deferred" not in workers.RUNNING, "an idle process remains: a deferred row reads nothing"


def test_byte_noise_keeps_the_census_and_a_changed_verdict_moves_it(assigning, monkeypatch):
    from supervisor.queue_publication import _census, _pool_counts

    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    loaded(assigning.original, GIB)  # on the macOS reading below the same 1 GiB worker, sized loaded, keeps the verdict
    machine(monkeypatch, 5)
    starts()
    with queue._queue_lock:
        census = _census()
    machine(monkeypatch, 5.003)  # a few megabytes moved
    starts()
    with queue._queue_lock:
        assert _census() == census, "byte noise moves no revision"
        assert _pool_counts()["memory_admission"]["available_bytes"] == int(5.003 * GIB), "the facts are fresh"
    machine(monkeypatch, 5, vm=DarwinVM(16384, {"Swapouts": 1}, 2, 1.0))  # macOS's measurement beside the verdict
    starts()
    with queue._queue_lock:
        assert _census() == census, "nor does a measurement"
        assert _pool_counts()["memory_admission"]["vm_measurement"]["pressure_level"] == "warn", "it is published"
    machine(monkeypatch, 5, pressure=True)  # the verdict changes
    starts()
    with queue._queue_lock:
        assert _census() != census


def test_a_macos_measurement_rides_the_dated_facts_and_darwin_admission_uses_f_tight(
        assigning, monkeypatch, request):
    """Diagnostic VM figures (``DarwinVM.measurement``) ride ``vm_measurement`` rated against the previous reading,
    while Darwin ``physical_memory()`` engages ``F_tight`` only under kernel ``warn`` (``level >= 2``): at ``normal``
    (``level == 1``) the 14:05Z 128 GiB snapshot admits 7 and a 16 GiB compressed Mac admits 6, whereas at ``warn``
    (``level == 2``) the 14:05Z snapshot narrows 7 -> 2, tightened below reserve + T holds at 0 while slot 0 acts,
    ``floor = 1`` still admits when ``acting == 0`` unless pressure is critical (0), and both ``available_bytes`` and
    ``admission_available_bytes`` appear in ``facts()``, ``/status`` and ``engine_pool_line``. Those counts need a
    worker size proven under load (#3397): on a bare report neither machine starts a wave, and an acting unsized
    process is charged at each level."""
    from types import SimpleNamespace
    from ouroboros import host_memory
    from ouroboros.engine_facts import engine_pool_line
    from supervisor.state import status_text

    # 1. Real Darwin physical_memory() on the 14:05Z 128 GiB snapshot: level 1 (normal) -> 7 starts; level 2 (warn) -> 2.
    vm_1405 = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               42110.\n"
        "Pages inactive:                         1842524.\n"
        "Pages speculative:                            0.\n"
        "File-backed pages:                      1143395.\n"
        "Pages occupied by compressor:           4180938.\n"
        "Swapouts:                                   100.\n"
    )
    answers = {"hw.memsize": f"{128 * GIB}\n", "kern.memorystatus_vm_pressure_level": "1\n", "/usr/bin/vm_stat": vm_1405}
    host_memory._darwin_total.cache_clear()
    request.addfinalizer(host_memory._darwin_total.cache_clear)
    monkeypatch.setattr(host_memory, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(host_memory, "_native_output", lambda argv: answers[argv[-1]])
    monkeypatch.setattr(pool_admission, "physical_memory", host_memory.physical_memory)
    assigning.original.rss = {"rss_bytes": 2_238_709_185, "rss_measure": "current"}

    # The wide calm room alone opens no wave: a bare report is no loaded size (#3397), whatever the level.
    for level in ("1\n", "2\n"):
        answers["kern.memorystatus_vm_pressure_level"] = level
        assert starts() == 0 and pool_admission.facts()["reason"] == "worker_size_unproven"
    answers["kern.memorystatus_vm_pressure_level"] = "1\n"
    loaded(assigning.original, 2_238_709_185)  # macOS sizes a worker with its task's context in it

    assert starts() == 7
    calm_facts = pool_admission.facts()
    assert (calm_facts["available_bytes"], calm_facts["admission_available_bytes"],
            calm_facts["starts_admitted"], calm_facts["reason"]) == (
        30_877_843_456, 30_877_843_456, 7, "memory_room")
    assert calm_facts["vm_measurement"]["pressure_level"] == "normal"
    assert calm_facts["vm_measurement"]["file_bounded_upper_bytes"] == 19_423_313_920
    queue.persist_queue_snapshot("darwin_1405_normal")
    assert "available 28.8 GiB of 128.0 GiB, reserve 12.8 GiB" in engine_pool_line(assigning.root)

    answers["kern.memorystatus_vm_pressure_level"] = "\n"  # unreadable: unknown, the same wide room
    assert starts() == 7 and pool_admission.facts()["pressure"] == "unknown"
    assert pool_admission.facts()["admission_available_bytes"] == 30_877_843_456

    answers["kern.memorystatus_vm_pressure_level"] = "2\n"
    assert starts() == 2
    facts = pool_admission.facts()
    assert (facts["available_bytes"], facts["admission_available_bytes"], facts["starts_admitted"], facts["reason"]) == (
        30_877_843_456, 19_423_313_920, 2, "memory_room")
    assert facts["vm_measurement"]["pressure_level"] == "warn"
    queue.persist_queue_snapshot("darwin_1405")
    line = engine_pool_line(assigning.root)
    assert "available 28.8 GiB (admission 18.1 GiB) of 128.0 GiB, reserve 12.8 GiB" in line
    owner_status = status_text(workers.WORKERS, workers.PENDING, workers.RUNNING)
    assert "admission_available=18.1 GiB, available=28.8 GiB, reserve=12.8 GiB" in owner_status

    # Both rules in one decision: a second acting, not yet sized process is charged its whole growth to T at each level,
    # and a critical level admits nothing though the size is proven and the room fits 2.
    workers.WORKERS[1] = affirm_ready(workers.Worker(1, Process(501), InputQueue(), busy_task_id="fresh"))
    workers.RUNNING["fresh"] = {"task": task("fresh"), "worker_id": 1}
    for level, admitted in (("1\n", 6), ("2\n", 1)):
        answers["kern.memorystatus_vm_pressure_level"] = level
        assert starts() == admitted and pool_admission.facts()["unsized_charge_bytes"] == 2_238_709_185
    del workers.WORKERS[1], workers.RUNNING["fresh"]
    answers["kern.memorystatus_vm_pressure_level"] = "4\n"
    assert starts() == 0 and pool_admission.facts()["reason"] == "memory_pressure_critical"

    # Real Darwin physical_memory() on a 16 GiB compressed Mac (8 GiB available, 1 GiB F_tight < 1.6 GiB reserve):
    # level 1 (normal) admits 6 starts; level 2 (warn) narrows to 0 (memory_full) while slot 0 acts.
    vm_16g = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               32768.\n"
        "Pages inactive:                          491520.\n"
        "Pages speculative:                            0.\n"
        "File-backed pages:                        32768.\n"
    )
    host_memory._darwin_total.cache_clear()
    answers.update({"hw.memsize": f"{16 * GIB}\n", "kern.memorystatus_vm_pressure_level": "1\n", "/usr/bin/vm_stat": vm_16g})
    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    assigning.original.loaded_rss = None  # the small Mac's worker has only a report: no wave at normal either
    assert starts() == 0 and pool_admission.facts()["reason"] == "worker_size_unproven"
    loaded(assigning.original, GIB)
    assert starts() == 6 and pool_admission.facts()["reason"] == "memory_room"
    answers["kern.memorystatus_vm_pressure_level"] = "2\n"
    assert starts() == 0 and pool_admission.facts()["reason"] == "memory_full"

    # 2. Tighter F_tight (< reserve + T) admits 0 while acting == 1 (memory_full), floor = 1 when acting == 0, 0 on critical.
    ticks = iter(range(2, 100))

    def alarming():
        tick = next(ticks)
        pages = {"Pages free": 0, "Pages speculative": 0, "Pages inactive": 9 * GIB // 16384, "File-backed pages": 0,
                 "Swapouts": tick * GIB // 16384}
        return DarwinVM(16384, pages, 2, float(tick))

    machine(monkeypatch, 9, pressure=False, vm=alarming(), admission_gib=1.5)  # < 1 GiB reserve + 1 GiB T
    assert starts() == 0
    measured = pool_admission.facts()
    figures = measured.pop("vm_measurement")
    assert (measured["available_bytes"], measured["admission_available_bytes"], measured["reason"]) == (
        9 * GIB, int(1.5 * GIB), "memory_full")
    machine(monkeypatch, 9, pressure=False, vm=alarming(), admission_gib=1.5)
    starts()
    figures = pool_admission.facts()["vm_measurement"]
    assert (figures["rate_interval_sec"], figures["rates_bytes_per_sec"]["swapouts"]) == (1.0, GIB), "since the last"

    # Floor = 1 when acting == 0 and booting == 0 under non-critical warn; critical holds at 0.
    workers.RUNNING.clear()
    assigning.original.busy_task_id = None
    assigning.original.ready_identity = None
    assert starts() == 1
    machine(monkeypatch, 9, pressure=True, vm=alarming(), admission_gib=1.5)
    assert starts() == 0 and pool_admission.facts()["reason"] == "memory_pressure_critical"

    # Non-Darwin reading carries no vm_measurement and admission_available_bytes == available_bytes.
    machine(monkeypatch, 9)
    starts()
    plain = pool_admission.facts()
    assert "vm_measurement" not in plain and plain["admission_available_bytes"] == plain["available_bytes"] == 9 * GIB


def test_a_macos_fresh_process_size_admits_no_cold_burst(assigning, monkeypatch):
    """Issue #3397 after a restart: the only size known is a fresh process's (128 MiB, reported before any task's
    context was in it), a lower bound of a working one. The plain rule admits 8 GiB // 128 MiB = 64 starts beside a
    task acting at an unknown size; on macOS, until a loaded size exists, only the existing floor admits (none acts
    or boots), and elsewhere the plain heartbeat mean stays."""
    assigning.original.rss = {"rss_bytes": GIB // 8, "rss_measure": "current"}
    macos(monkeypatch)
    assert starts() == 0, "the old rule admits 64 copies of a fresh process: a size before any load sizes no burst"
    facts = pool_admission.facts()
    assert (facts["typical_basis"], facts["unsized_processes"], facts["reason"]) == (
        "heartbeat_mean_lower_bound", 1, "worker_size_unproven")
    assert "unsized_charge_bytes" not in facts, "no decision by size: its charge is unknown, never 0"
    from ouroboros.engine_facts import _memory_clause

    assert "1 acting unsized (no charge computed)" in _memory_clause(facts)
    park(assigning)
    assert starts() == 1, "a parent waiting on its process acts no more: the floor admits one"
    booting_slot(5)
    assert starts() == 0, "a booting process takes the floor"
    del workers.WORKERS[5]
    machine(monkeypatch, 9)  # no macOS reading: the plain mean, no new term
    assert starts() == 64 and "unsized_processes" not in pool_admission.facts()


def test_a_tasks_loaded_context_sizes_its_process_once_before_any_beat_and_the_next_task_keeps_it(
        assigning, monkeypatch):
    """The real producer (a pooled task's ``TurnPhaseFrames``) and consumer (``handle_direct_turn_phase``): the first
    frame from ``requested`` on (its first Main call, after any saved state is restored; ``context_built`` is earlier)
    carries its process's size, measured after that phase, once per execution; it is a control frame served before
    the task's ``task_done``, so a task shorter than its first 30-second beat still sizes its process. A review lease
    jumps to ``requested``, whose frame carries it. The next task's small start on the same live process keeps the
    size and is not charged; a replacement in the slot has none, and a late frame of the old process moves neither of
    its sizes."""
    import datetime as dt
    from types import SimpleNamespace

    from ouroboros import cost_projection
    from supervisor import events_worker_reports
    from supervisor.worker_chat_lane import pooled_turn_phases

    taken = measuring(monkeypatch, 2 * GIB, 4 * GIB)
    monkeypatch.setattr(conversation_lane, "time", SimpleNamespace(monotonic=iter((10, 20)).__next__))
    monkeypatch.setattr(cost_projection, "live_root_cost_projection", lambda *a, **k: {})
    slot, sent = assigning.original, []
    slot.rss = {"rss_bytes": GIB // 8, "rss_measure": "current"}
    ctx = SimpleNamespace(DRIVE_ROOT=assigning.root, RUNNING=workers.RUNNING, WORKERS=workers.WORKERS,
                          bridge=SimpleNamespace(push_log=lambda row: None))
    macos(monkeypatch)
    frames = pooled_turn_phases({"id": "owner", "chat_id": 1, "_attempt": 3}, SimpleNamespace(put=sent.append), 0)
    for fact in ("context_building_started", "context_building_finished"):
        frames.observe("log_event", {"type": fact, "task_id": "owner"})
    frames.observe("main_llm_call_state", {"llm_call_id": "call", "phase": "started"})
    assert [(frame["phase"], frame.get("_carrier_rss", {}).get("rss_bytes")) for frame in sent] == [
        ("started", None), ("context_building", None), ("context_built", None), ("requested", 2 * GIB)]
    assert taken == [2 * GIB], "one measurement for the execution"
    for frame in sent:
        conversation_lane.handle_direct_turn_phase(frame, ctx)
    assert pool_admission.loaded_size(slot) == 2 * GIB and slot.rss["rss_bytes"] == GIB // 8
    assert starts() == 4 and pool_admission.facts()["typical_basis"] == "loaded_mean", "8 GiB // 2 GiB"

    del workers.RUNNING["owner"]  # its task_done: the warm process takes the next task
    slot.busy_task_id = "next"
    # The plain beat's wall time must be newer than the start and the last liveness stamp.
    started_at = 1_700_000_000
    beat_at = started_at + 1
    monkeypatch.setattr(events_worker_reports, "time", SimpleNamespace(time=lambda: beat_at + 1))
    next_meta = {"task": task("next"), "worker_id": 0, "attempt": 1, "started_at": started_at,
                 "last_heartbeat_at": started_at}
    workers.RUNNING["next"] = next_meta
    stamp = dt.datetime.fromtimestamp(beat_at, tz=dt.timezone.utc).isoformat()
    events_worker_reports._handle_task_heartbeat({
        "type": "task_heartbeat", "task_id": "next", "phase": "start", "ts": stamp,
        "_carrier_rss": {"rss_bytes": GIB // 8, "rss_measure": "current"}}, ctx)
    assert (next_meta["last_heartbeat_at"], slot.rss["task_id"]) == (beat_at, "next")
    assert pool_admission.loaded_size(slot) == 2 * GIB
    assert starts() == 4 and pool_admission.facts()["unsized_processes"] == 0, "a warm process is not fresh"

    sent.clear()
    review = pooled_turn_phases({"id": "next", "chat_id": 1, "_attempt": 1}, SimpleNamespace(put=sent.append), 0)
    review.observe("cognitive_operation", {"phase": "started", "kind": "review"})
    assert [(frame["phase"], frame.get("_carrier_rss", {}).get("loaded")) for frame in sent] == [
        ("started", None), ("requested", True)]
    for frame in sent:
        conversation_lane.handle_direct_turn_phase(frame, ctx)
    assert pool_admission.loaded_size(slot) == 4 * GIB and starts() == 2

    replacement = affirm_ready(workers.Worker(0, Process(77), InputQueue(), busy_task_id="next"))
    replacement.rss = {"rss_bytes": GIB // 8, "rss_measure": "current"}
    replacement.loaded_rss = dict(slot.loaded_rss)  # nothing of it is this process's
    workers.WORKERS[0] = replacement
    conversation_lane.handle_direct_turn_phase(sent[-1], ctx)
    assert pool_admission.loaded_size(replacement) is None and replacement.rss["rss_bytes"] == GIB // 8
    assert starts() == 0 and pool_admission.facts()["reason"] == "worker_size_unproven"


def test_a_beat_is_never_a_loaded_size_and_a_frame_of_another_process_or_generation_moves_neither_size(
        assigning, monkeypatch):
    """The periodic beat starts before ``_prepare_task_context`` and is sampled on its own thread: through the task's
    real endpoint (``task_event_queue``) and heartbeat handler, a beat before or after the context is only the slot's
    heartbeat size, and no beat qualifies a process: a 3 GiB current beat with no loaded frame still admits nothing
    beyond the floor. A loaded frame from another process (pid) or of another phase generation changes neither size;
    the frame of this process and generation sets only the loaded one, and the later observed growth then counts:
    8 GiB of room, 2 GiB at the first call and 3 GiB on a newer current beat admit 2 more starts, not 4."""
    from types import SimpleNamespace

    from ouroboros import cost_projection
    from supervisor.events_worker_reports import _handle_task_heartbeat
    from supervisor.log_addressing import task_event_queue
    from supervisor.worker_chat_lane import pooled_turn_phases

    size = {"now": GIB // 8}
    measuring(monkeypatch)
    # Early beat, loaded reading, growth, smaller resident beat, lifetime peak.
    monkeypatch.setattr(conversation_lane, "time", SimpleNamespace(monotonic=iter((10, 20, 30, 40, 50)).__next__))
    monkeypatch.setattr(conversation_lane, "carrier_rss",
                        lambda: {"rss_bytes": size["now"], "rss_measure": size.get("measure", "current")})
    monkeypatch.setattr(cost_projection, "live_root_cost_projection", lambda *a, **k: {})
    slot, sent, meta = assigning.original, [], workers.RUNNING["owner"]
    ctx = SimpleNamespace(DRIVE_ROOT=assigning.root, RUNNING=workers.RUNNING, WORKERS=workers.WORKERS,
                          bridge=SimpleNamespace(push_log=lambda row: None))
    owner = {"id": "owner", "type": "task", "chat_id": 1, "_attempt": 3, "_phase_generation": "gen-new"}
    meta["phase_generation"] = "gen-new"
    endpoint = task_event_queue(SimpleNamespace(put=sent.append), owner,
                                on_frame=pooled_turn_phases(owner, SimpleNamespace(put=sent.append), 0).observe)

    def beat():
        meta["last_heartbeat_at"] = 0.0  # each beat here is the newest
        endpoint.put({"type": "task_heartbeat", "task_id": "owner", "phase": "running", "ts": utc_now()})
        _handle_task_heartbeat(sent[-1], ctx)

    macos(monkeypatch)
    beat()
    assert slot.rss["rss_bytes"] == GIB // 8 and pool_admission.loaded_size(slot) is None
    assert starts() == 0 and pool_admission.facts()["unsized_processes"] == 1
    size["now"] = 2 * GIB
    endpoint.put({"type": "log_event", "data": {"type": "context_building_finished", "task_id": "owner"}})
    assert not any("_carrier_rss" in row for row in sent if row.get("type") == "direct_turn_phase"), "too early"
    endpoint.put({"type": "main_llm_call_state", "task_id": "owner", "llm_call_id": "call", "phase": "started"})
    [built] = [row for row in sent if row.get("type") == "direct_turn_phase" and row["phase"] == "requested"]
    size["now"] = 3 * GIB
    beat()
    assert "loaded" not in sent[-1]["_carrier_rss"] and pool_admission.loaded_size(slot) is None
    assert slot.rss["rss_bytes"] == 3 * GIB and built["_carrier_rss"]["rss_bytes"] == 2 * GIB
    assert starts() == 0 and pool_admission.facts()["reason"] == "worker_size_unproven", "a beat qualifies nothing"
    conversation_lane.handle_direct_turn_phase({**built, "_carrier_rss": {**built["_carrier_rss"], "pid": 43}}, ctx)
    conversation_lane.handle_direct_turn_phase({**built, "phase_generation": "gen-old"}, ctx)
    assert pool_admission.loaded_size(slot) is None and slot.rss["rss_bytes"] == 3 * GIB, "neither size moved"
    conversation_lane.handle_direct_turn_phase(built, ctx)
    assert slot.loaded_rss["rss_bytes"] == 2 * GIB and slot.rss["rss_bytes"] == 3 * GIB
    assert pool_admission.loaded_size(slot) == 3 * GIB, "the newer current beat shows growth past the loaded reading"
    assert starts() == 2 and pool_admission.facts()["typical_basis"] == "loaded_mean", "8 GiB // 3 GiB, not // 2 GiB"
    size["now"] = GIB  # a smaller newer beat never lowers the loaded reading
    beat()
    assert pool_admission.loaded_size(slot) == 2 * GIB and starts() == 4
    size.update(now=3 * GIB, measure="peak")  # this execution's own lifetime high-water mark, read after the reading
    beat()
    assert {key: slot.rss[key] for key in ("rss_bytes", "rss_measure", "task_id", "phase_generation")} == {
        "rss_bytes": 3 * GIB, "rss_measure": "peak", "task_id": "owner", "phase_generation": "gen-new"}
    assert slot.rss["at"] > slot.loaded_rss["at"], "a valid report: only its measure keeps it out"
    assert pool_admission.loaded_size(slot) == 2 * GIB and starts() == 4, "a lifetime peak is no current size"


def test_other_platforms_measure_nothing_new_and_keep_their_heartbeat_admission(assigning, monkeypatch):
    """Off macOS no start phase measures anything (the worker's reader is substituted: it is asked only for the beat),
    and even a phase frame that carried a loaded size leaves ``slot.rss`` alone, so ``typical_size`` and Linux and
    Windows admission keep the heartbeat mean: 8 GiB // 1 GiB."""
    from types import SimpleNamespace

    from supervisor.log_addressing import task_event_queue
    from supervisor.worker_chat_lane import pooled_turn_phases

    taken = measuring(monkeypatch, 4 * GIB, platform_macos=False)
    slot, sent = assigning.original, []
    slot.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    owner = {"id": "owner", "type": "task", "chat_id": 1, "_attempt": 3}
    endpoint = task_event_queue(SimpleNamespace(put=sent.append), owner,
                                on_frame=pooled_turn_phases(owner, SimpleNamespace(put=sent.append), 0).observe)
    endpoint.put({"type": "log_event", "data": {"type": "context_building_finished", "task_id": "owner"}})
    endpoint.put({"type": "main_llm_call_state", "task_id": "owner", "llm_call_id": "call", "phase": "started"})
    endpoint.put({"type": "task_heartbeat", "task_id": "owner", "phase": "running"})
    phases = [frame for frame in sent if frame.get("type") == "direct_turn_phase"]
    assert [frame["phase"] for frame in phases] == ["started", "context_built", "requested"]
    assert not any("_carrier_rss" in frame for frame in phases)
    assert sent[-1]["_carrier_rss"] == {"rss_bytes": 4 * GIB, "rss_measure": "current"} and taken == [4 * GIB]
    ctx = SimpleNamespace(RUNNING=workers.RUNNING, WORKERS=workers.WORKERS)
    for frame in phases:
        conversation_lane.handle_direct_turn_phase(frame, ctx)
    conversation_lane.handle_direct_turn_phase({**phases[1], "_carrier_rss": {
        "rss_bytes": 4 * GIB, "rss_measure": "current", "loaded": True, "pid": 42}}, ctx)
    assert slot.rss == {"rss_bytes": GIB, "rss_measure": "current"}
    assert pool_admission.typical_size(workers.WORKERS.values()) == (GIB, "heartbeat_mean")
    machine(monkeypatch, 9)
    assert starts() == 8 and pool_admission.facts()["typical_basis"] == "heartbeat_mean"


def test_an_acting_unsized_process_is_charged_its_growth_to_the_loaded_mean_until_it_waits(assigning, monkeypatch):
    """8 GiB above the reserve, one worker loaded at 2 GiB and the parent acting with only a fresh 128 MiB size: the
    parent will grow by 2 GiB less what it holds, so 3 start, not 4, and the dated facts say why; a lifetime ``peak``
    holds nothing it can be credited with. Parked, it acts no more: the charge goes, the loaded mean stays. Idle
    spares of both lanes are not charged, a busy conversation carrier is, and a booting process takes its whole
    size in B instead."""
    from ouroboros.engine_facts import engine_pool_line

    macos(monkeypatch)
    beating(assigning.original, GIB // 8, at=10)  # a beat of its own task's current row
    worker = affirm_ready(workers.Worker(1, Process(501), InputQueue(), busy_task_id="loaded"))
    spare = affirm_ready(workers.Worker(2, Process(502), InputQueue()))
    carrier = affirm_ready(workers.Worker(3, Process(503), InputQueue(), lane="conversation"))
    workers.WORKERS.update({1: worker, 2: spare, 3: carrier})
    workers.RUNNING["loaded"] = {"task": task("loaded"), "worker_id": 1}
    loaded(worker, 2 * GIB)
    for idle in (spare, carrier):
        idle.rss = {"rss_bytes": GIB // 8, "rss_measure": "current"}
    charge = 2 * GIB - GIB // 8
    assert starts() == 3, "(8 GiB - (2 GiB - 128 MiB)) // 2 GiB"
    worker.view_job = {"bytes": GIB, "pid": worker.proc.pid, "at": 1.0}  # a start's view job, as a live worker measured it
    assert starts() == 1, "(8 GiB - (2 + 1 GiB - 128 MiB)) // (2 + 1) GiB: the unsized one's job may still be reading"
    assert pool_admission.facts()["unsized_charge_bytes"] == charge + GIB
    del worker.view_job
    assert starts() == 3
    facts = pool_admission.facts()
    assert (facts["typical_worker_bytes"], facts["typical_basis"], facts["unsized_processes"],
            facts["unsized_charge_bytes"], facts["reason"], facts["read_at"] != "") == (
        2 * GIB, "loaded_mean", 1, charge, "memory_room", True)
    queue.persist_queue_snapshot("unsized_charge")
    assert "typical worker 2048 MiB (loaded_mean), 1 acting unsized charged 1.9 GiB" in engine_pool_line(assigning.root)
    beating(assigning.original, GIB // 8, "peak", at=20)
    assert starts() == 3 and pool_admission.facts()["unsized_charge_bytes"] == 2 * GIB, "a peak is no resident"
    assigning.original.busy_task_id = "short"  # a short task this process ran before, never sized
    beating(assigning.original, 2 * GIB, at=30)
    assigning.original.busy_task_id = "owner"
    assert starts() == 3 and pool_admission.facts()["unsized_charge_bytes"] == 2 * GIB, "another task's is no credit"

    # A Resume (``_bind_running``): the same task id, attempt, slot and ``started_at``, a new handoff token. T = 2 GiB,
    # 8 GiB of room, the process holding 2 GiB: 4 start when that size is this handoff's, 3 when it is not.
    import datetime as dt
    from types import SimpleNamespace

    from ouroboros import cost_projection
    from supervisor import events_worker_reports

    monkeypatch.setattr(cost_projection, "live_root_cost_projection", lambda *a, **k: {})
    ctx = SimpleNamespace(DRIVE_ROOT=assigning.root, RUNNING=workers.RUNNING, WORKERS=workers.WORKERS,
                          bridge=SimpleNamespace(push_log=lambda row: None))
    wall = int(assigning.meta["last_heartbeat_at"])
    monkeypatch.setattr(events_worker_reports, "time", SimpleNamespace(time=lambda: wall))

    def late(generation, at):  # wall time for liveness is independent of the memory reading's monotonic stamp
        nonlocal wall
        wall += 1
        stamped = assigning.meta["last_heartbeat_at"]
        spoken = dt.datetime.fromtimestamp(wall, tz=dt.timezone.utc).isoformat()
        events_worker_reports._handle_task_heartbeat({
            "type": "task_heartbeat", "task_id": "owner", "phase": "running", "ts": spoken,
            "_carrier_rss": {"rss_bytes": 2 * GIB, "rss_measure": "current", "pid": 42,
                             "phase_generation": generation, "at": at}}, ctx)
        assert assigning.meta["last_heartbeat_at"] > stamped, "liveness is the beat's either way"

    assigning.meta["phase_generation"] = "g1"
    beating(assigning.original, 2 * GIB, at=40)
    assert starts() == 4 and pool_admission.facts()["unsized_charge_bytes"] == 0, "its own handoff's 2 GiB"
    assigning.meta["phase_generation"] = "g2"
    assert starts() == 3 and pool_admission.facts()["unsized_charge_bytes"] == 2 * GIB, "the recorded g1 beat: none"
    late("g1", 50)
    assert assigning.original.rss["phase_generation"] == "g1" and starts() == 3, "a late g1 beat is refused"
    late("g2", 60)
    assert starts() == 4 and pool_admission.facts()["unsized_charge_bytes"] == 0, "the new handoff's own beat"
    late("g1", 70)
    assert assigning.original.rss["phase_generation"] == "g2" and starts() == 4, "it never displaces the current one"
    park(assigning)
    assert starts() == 4
    facts = pool_admission.facts()
    assert (facts["typical_worker_bytes"], facts["unsized_processes"], facts["unsized_charge_bytes"]) == (2 * GIB, 0, 0)
    carrier.busy_task_id = "turn"
    workers.RUNNING["turn"] = {"task": task("turn"), "worker_id": 3}
    assert starts() == 3, "a carrier acting on a turn grows as a project worker does"
    booting_slot(5)
    assert starts() == 2 and pool_admission.facts()["unsized_processes"] == 1, "B takes the booting process's share"


def test_an_unsized_process_owes_its_view_job_until_a_beat_of_its_own_handoff_says_it_ended(assigning, monkeypatch):
    """A start's view job is gone long before its first Main call, and its room with it. 8 GiB above the reserve, T = 2 GiB,
    J = 1 GiB, the parent unsized with 128 MiB: the one beat that says what this handoff holds releases J by naming its
    job. Nothing else does: not a job this process ran before, another task's beat or a lifetime ``peak``."""
    macos(monkeypatch)
    slot, small = assigning.original, GIB // 8
    worker = affirm_ready(workers.Worker(1, Process(501), InputQueue(), busy_task_id="loaded"))
    workers.WORKERS[1] = worker
    workers.RUNNING["loaded"] = {"task": task("loaded"), "worker_id": 1}
    loaded(worker, 2 * GIB)
    worker.view_job = {"bytes": GIB, "pid": worker.proc.pid, "at": 1.0}

    def charged(expected, admitted, why):
        assert (starts(), pool_admission.facts()["unsized_charge_bytes"]) == (admitted, expected), why

    beating(slot, small, at=10)
    charged(3 * GIB - small, 1, "no job named: it may still be reading")
    beating(slot, small, at=20, job=GIB)
    charged(2 * GIB - small, 2, "its job has ended")
    beating(slot, small, at=15)
    charged(2 * GIB - small, 2, "an earlier beat delivered late takes nothing back")
    beating(slot, small, at=30, job=GIB)
    charged(2 * GIB - small, 2, "and every later beat says so")
    assigning.meta["phase_generation"] = "g2"  # the same task handed on: the job on the slot is the last handoff's
    charged(3 * GIB, 1, "no beat of this handoff yet")
    beating(slot, small, at=40)
    charged(3 * GIB - small, 1, "this handoff's job has not ended")
    beating(slot, small, "peak", at=50, job=GIB)
    charged(3 * GIB, 1, "a lifetime peak is no reading of now")
    slot.busy_task_id = "short"
    beating(slot, small, at=60, job=GIB)
    slot.busy_task_id = "owner"
    charged(3 * GIB, 1, "another task's job")
    beating(slot, small, at=70)
    sample = pool_admission.read()
    assert starts(sample) == 1
    beating(slot, small, at=80, job=GIB)
    assert starts(sample) == 1, "that sample was taken while the job still held its room"
    charged(2 * GIB - small, 2, "the next sample")
    second = affirm_ready(workers.Worker(2, Process(502), InputQueue(), busy_task_id="second"))
    workers.WORKERS[2] = second
    workers.RUNNING["second"] = {"task": task("second"), "worker_id": 2}
    beating(slot, small, at=90)
    charged(6 * GIB - small, 0, "two starts whose jobs run keep their whole room")
    assert pool_admission.facts()["reason"] == "memory_full"


def test_loaded_process_growth_and_smaller_loads_across_handoffs_in_either_delivery_order(assigning, monkeypatch):
    """Drive both server consumers with 8 GiB of room. A qualified process carries its estimate to a new task or
    Resume. A resident beat can raise it immediately; a peak cannot erase resident growth. A fresh loaded reading
    replaces the old baseline and the monotonic read times decide which later growth still counts."""
    from types import SimpleNamespace

    from ouroboros import cost_projection
    from supervisor.events_worker_reports import _handle_task_heartbeat

    monkeypatch.setattr(cost_projection, "live_root_cost_projection", lambda *a, **k: {})
    slot, base = assigning.original, time.time() - 300
    ctx = SimpleNamespace(DRIVE_ROOT=assigning.root, RUNNING=workers.RUNNING, WORKERS=workers.WORKERS,
                          bridge=SimpleNamespace(push_log=lambda row: None))

    def beat(tid, size, measured, measure="current", generation=None):
        row = workers.RUNNING[tid]
        row["last_heartbeat_at"] = 0.0  # delivery order is the test's; liveness accepts each beat
        _handle_task_heartbeat({"type": "task_heartbeat", "task_id": tid, "phase": "running", "ts": utc_now(),
                                "_carrier_rss": {"rss_bytes": size, "rss_measure": measure, "pid": 42,
                                                 "phase_generation": generation or row["phase_generation"],
                                                 "at": base + measured}}, ctx)

    def first_call(tid, size, measured, measure="current"):
        row = workers.RUNNING[tid]
        conversation_lane.handle_direct_turn_phase({
            "type": "direct_turn_phase", "task_id": tid, "task_attempt": row["attempt"], "phase": "requested",
            "worker_id": 0, "phase_generation": row["phase_generation"], "_carrier_rss": {
                "rss_bytes": size, "rss_measure": measure, "loaded": True, "pid": 42, "at": base + measured}}, ctx)

    def takes(tid, attempt, started, generation):  # the warm process's next task, its row fresh
        workers.RUNNING.pop(slot.busy_task_id, None)
        slot.busy_task_id = tid
        workers.RUNNING[tid] = {"task": task(tid), "worker_id": 0, "attempt": attempt, "started_at": base + started,
                                "last_heartbeat_at": 0.0, "phase_generation": generation}

    def resumes(generation):  # ``_bind_running`` again: same id, attempt, slot and started_at, a new handoff
        row = workers.RUNNING[slot.busy_task_id]
        workers.RUNNING[slot.busy_task_id] = {**{key: row[key] for key in ("task", "worker_id", "attempt",
                                                                            "started_at")},
                                              "last_heartbeat_at": 0.0, "phase_generation": generation}

    def admitted():
        return starts(), pool_admission.facts()["typical_basis"]

    macos(monkeypatch)
    assigning.meta["phase_generation"] = "o1"
    beat("owner", 3 * GIB, 5)
    first_call("owner", 2 * GIB, 10)
    assert admitted() == (4, "loaded_mean"), "a beat measured before the reading is no growth of it"
    beat("owner", 3 * GIB, 20)
    assert admitted() == (2, "loaded_mean"), "the same execution's later current beat is its growth"

    takes("next", 1, 30, "n1")
    beat("next", 5 * GIB, 35)
    assert admitted() == (1, "loaded_mean"), "the new task sees growth of the same process before its first call"
    first_call("next", 2 * GIB, 40)
    assert admitted() == (4, "loaded_mean"), "the new load replaces both the carried size and its earlier start beat"
    beat("next", 3 * GIB, 50)
    assert admitted() == (2, "loaded_mean")

    resumes("n2")  # the reading of n1 stays this process's until n2 measures its own
    beat("next", 4 * GIB, 55, generation="n1")  # served late from the earlier handoff's endpoint
    assert slot.rss["phase_generation"] == "n1" and pool_admission.loaded_size(slot) == 3 * GIB, "refused"
    beat("next", 3 * GIB, 60)  # n2's start beat: the size n1 reached, before n2's own reading
    assert admitted() == (2, "loaded_mean"), "the warm 3 GiB stays: 8 GiB // 3 GiB, not // the 2 GiB n1 reading"
    beat("next", GIB, 65)
    assert admitted() == (2, "loaded_mean"), "a smaller start beat never takes the warm process back"
    first_call("next", GIB, 70)  # loaded first, then its beat: high to low
    assert admitted() == (8, "loaded_mean"), "the earlier handoff's 3 GiB beat is no growth of this execution"
    beat("next", 4 * GIB, 75, "peak")  # valid, of n2, measured after its reading: still the old high-water mark
    assert slot.rss["rss_measure"] == "peak" and admitted() == (8, "loaded_mean"), "a peak outweighs no current reading"
    beat("next", 2 * GIB, 80)
    assert admitted() == (4, "loaded_mean")
    beat("next", 4 * GIB, 85, generation="n1")
    assert slot.rss["phase_generation"] == "n2" and admitted() == (4, "loaded_mean"), "the current beat stays"

    resumes("n3")
    beat("next", 3 * GIB, 110)
    assert admitted() == (2, "loaded_mean"), "the new resident size counts before this handoff's first call arrives"
    beat("next", 4 * GIB, 115, "peak")
    first_call("next", GIB, 100)
    assert admitted() == (2, "loaded_mean"), "the resident beat measured after the delayed load still counts"
    first_call("next", GIB, 120)
    assert admitted() == (8, "loaded_mean"), "a genuinely later, smaller loaded measurement replaces the estimate"

    takes("fourth", 1, 120, "f1")
    first_call("fourth", 2 * GIB, 130, "peak")
    assert admitted() == (4, "loaded_peak_mean")
    beat("fourth", 3 * GIB, 140, "footprint")
    assert admitted() == (2, "loaded_mean"), "the current 3 GiB won: its basis is no peak"
    beat("fourth", 4 * GIB, 150, "peak")
    assert admitted() == (2, "loaded_peak_mean") and pool_admission.loaded_size(slot) == 4 * GIB, "a larger peak"
    resumes("f2")
    beat("fourth", GIB, 160)
    assert admitted() == (2, "loaded_peak_mean") and pool_admission.loaded_size(slot) == 4 * GIB, "warm, still a peak"


@pytest.mark.parametrize("order", ["load resident peak", "resident peak load", "load peak resident"])
def test_a_lifetime_peak_preserves_resident_growth_before_and_after_resume(assigning, monkeypatch, order):
    """The three reports are read in the same order even when their frames arrive in another order."""
    macos(monkeypatch)
    slot = assigning.original
    assigning.meta["phase_generation"] = "first"

    def beat(size, measure, at):
        generation = handoff(slot)
        conversation_lane.note_carrier_rss(slot, {"rss_bytes": size * GIB, "rss_measure": measure, "pid": slot.proc.pid,
                                                  "phase_generation": generation, "at": at}, "owner", generation=generation)

    for kind in order.split():
        if kind == "load":
            conversation_lane.note_loaded_rss(slot, {"rss_bytes": GIB, "rss_measure": "current", "loaded": True,
                                                     "pid": slot.proc.pid, "at": 10}, "owner", "first")
        elif kind == "resident":
            beat(2, "footprint", 20)
        else:
            beat(3, "peak", 30)

    assert slot.rss["rss_measure"] == "peak" and starts() == 4
    assert pool_admission.facts()["typical_basis"] == "loaded_mean"
    assigning.meta["phase_generation"] = "resumed"
    beat(1, "current", 40)
    assert starts() == 4 and pool_admission.facts()["typical_worker_bytes"] == 2 * GIB


def test_a_late_read_or_a_wall_clock_set_back_never_reorders_the_sizes_of_one_process(assigning, monkeypatch):
    """The real worker endpoint (``task_event_queue`` with ``pooled_turn_phases``) and the server's consumers on one
    live process with 8 GiB of room, both clocks substituted: each reading carries the moment of its read on the
    process's monotonic clock (``conversation_lane._reading``). The first Main call is published twice (its beat
    thread may see the phase change too): the 1 GiB reading read first and served last never displaces the 2 GiB one.
    The wall clock is set back between two beats: the 3 GiB one, read after the call though spoken before it, is its
    growth (2 starts, not 4), and the 2 GiB one read before it, served late once the clock came forward, moves liveness
    as before but never displaces it. Set back again behind the recorded liveness, a newer 5 GiB beat replaces
    a now-future liveness stamp. Its size still counts by the order of the readings."""
    import datetime as dt
    from itertools import count
    from types import SimpleNamespace

    from ouroboros import cost_projection
    from supervisor import events_worker_reports
    from supervisor.log_addressing import task_event_queue
    from supervisor.worker_chat_lane import pooled_turn_phases

    taken = measuring(monkeypatch, GIB, 2 * GIB, 2 * GIB, 3 * GIB, 5 * GIB)
    monkeypatch.setattr(cost_projection, "live_root_cost_projection", lambda *a, **k: {})
    slot, sent, meta = assigning.original, [], assigning.meta
    start = round(meta["last_heartbeat_at"])  # whole seconds: a spoken stamp parses back to exactly its moment
    wall = {"now": start}
    clock = SimpleNamespace(time=lambda: wall["now"], monotonic=count(1).__next__)  # the wall clock may be set back
    for module in (conversation_lane, events_worker_reports):
        monkeypatch.setattr(module, "time", clock)
    ctx = SimpleNamespace(DRIVE_ROOT=assigning.root, RUNNING=workers.RUNNING, WORKERS=workers.WORKERS,
                          bridge=SimpleNamespace(push_log=lambda row: None))
    owner = {"id": "owner", "type": "task", "chat_id": 1, "_attempt": 3, "_phase_generation": "gen"}
    meta["phase_generation"] = "gen"
    frames = pooled_turn_phases(owner, SimpleNamespace(put=sent.append), 0)
    endpoint = task_event_queue(SimpleNamespace(put=sent.append), owner, on_frame=frames.observe)

    def beat(after):  # the agent's beat, spoken ``after`` seconds past the first recorded liveness by the wall clock
        wall["now"] = start + after
        spoken = dt.datetime.fromtimestamp(wall["now"], tz=dt.timezone.utc).isoformat()
        endpoint.put({"type": "task_heartbeat", "task_id": "owner", "phase": "running", "ts": spoken})
        return sent[-1]

    macos(monkeypatch)
    wall["now"] = start + 100
    endpoint.put({"type": "main_llm_call_state", "task_id": "owner", "llm_call_id": "call", "phase": "started"})
    frames.sized = False  # the beat thread passed ``not self.sized`` too, before the task thread set it
    frames.publish()
    started, first, again = [row for row in sent if row.get("type") == "direct_turn_phase"]
    for frame in (started, again, first):  # the reading taken first is served last
        conversation_lane.handle_direct_turn_phase(frame, ctx)
    assert pool_admission.loaded_size(slot) == 2 * GIB and starts() == 4, "the 1 GiB reading never displaces it"
    early, later = beat(100), beat(50)
    events_worker_reports._handle_task_heartbeat(later, ctx)
    assert pool_admission.loaded_size(slot) == 3 * GIB and starts() == 2, "read after the call, spoken before it"
    wall["now"] = start + 150
    events_worker_reports._handle_task_heartbeat(early, ctx)
    assert meta["last_heartbeat_at"] == start + 100, "liveness takes its newest spoken beat, as before"
    assert slot.rss["rss_bytes"] == 3 * GIB and starts() == 2, "read before the 3 GiB one, it never displaces it"
    events_worker_reports._handle_task_heartbeat(beat(20), ctx)
    assert meta["last_heartbeat_at"] == start + 20, "Restart needs the valid beat after a wall-clock rollback"
    assert slot.rss["rss_bytes"] == 5 * GIB and starts() == 1, "its read still orders its size: growth"
    assert taken == [GIB, 2 * GIB, 2 * GIB, 3 * GIB, 5 * GIB], "one read per reading"


def test_a_workers_beat_and_call_read_their_sizes_one_at_a_time_in_the_order_they_are_marked(monkeypatch):
    """The worker side of the order (``conversation_lane._reading``): the beat thread (``beat_rss``) is held after its
    mark, inside its read; the task thread's first-call reading (``loaded_rss``), started then, is seen to find that
    reading in progress and wait rather than read in between (no time window is assumed), and is marked after it once
    that read is done, so the two marks order the reads as they happened."""
    from itertools import count
    from types import SimpleNamespace

    class Witnessed:  # the worker's reading lock, saying when a reading finds another one in progress
        lock, contended = threading.Lock(), threading.Event()

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                self.contended.set()
                self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    inside, release, reads, sizes, witnessed = threading.Event(), threading.Event(), [], {}, Witnessed()

    def carrier_rss():  # the first read is held after its mark until released
        reads.append(threading.current_thread().name)
        size = len(reads) * GIB
        if len(reads) == 1:
            inside.set()
            assert release.wait(10)
        return {"rss_bytes": size, "rss_measure": "current"}

    def run(name, read):
        thread = _REAL_THREAD(name=name, target=lambda: sizes.update({name: read()}), daemon=True)
        thread.start()
        return thread

    measuring(monkeypatch)
    monkeypatch.setattr(conversation_lane, "carrier_rss", carrier_rss)
    monkeypatch.setattr(conversation_lane, "_READING_LOCK", witnessed)
    monkeypatch.setattr(conversation_lane, "time", SimpleNamespace(monotonic=count(1).__next__))
    beat = run("beat", lambda: conversation_lane.beat_rss("gen"))
    try:
        assert inside.wait(10), "the beat thread holds its read after its mark"
        call = run("call", lambda: conversation_lane.loaded_rss("requested"))
        assert witnessed.contended.wait(10) and reads == ["beat"], "the call's reading waits for the held one"
    finally:
        release.set()
    beat.join(10)
    call.join(10)
    assert not beat.is_alive() and not call.is_alive() and reads == ["beat", "call"]
    assert (sizes["beat"]["rss_bytes"], sizes["call"]["rss_bytes"], sizes["call"]["loaded"]) == (GIB, 2 * GIB, True)
    assert sizes["beat"]["at"] < sizes["call"]["at"], "marked in the order they were read"


def test_the_published_facts_reach_the_mind_dated_and_the_worker_never_reads_the_machine(assigning, monkeypatch,
                                                                                       tmp_path):
    from ouroboros.context_runtime_facts import _queue_context_fact
    from ouroboros.engine_facts import engine_pool_line

    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    machine(monkeypatch, 4)
    workers.PENDING.append(task("work"))
    workers.assign_tasks()
    queue.persist_queue_snapshot("facts")
    document = json.loads((tmp_path / "state" / "queue_snapshot.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(pool_admission, "physical_memory", lambda: pytest.fail("a reader measured the machine"))
    fact = _queue_context_fact({"budget_drive_root": str(tmp_path)})
    line = engine_pool_line(tmp_path)
    memory = fact["memory_admission"]
    assert memory == document["memory_admission"] and memory["read_at"]
    assert (memory["starts_admitted"], memory["starting_processes"], memory["reason"]) == (3, 0, "memory_room")
    assert fact["recorded_max_workers"] is None and fact["acting_worker_count"] == 1
    # The shipped per-root subagent number is none: the fact says so as null, and the note says what null means.
    assert fact["max_active_subagents_per_root"] is None and "max_active_subagents_per_root" in fact["note"]
    assert "owner cap none (the machine's memory is the limit)" in line
    assert "available 4.0 GiB of 10.0 GiB, reserve 1.0 GiB" in line and "new processes admitted 3 (memory_room)" in line


def test_a_view_jobs_measured_size_is_published_to_operators_and_never_reaches_the_minds_text(assigning, monkeypatch,
                                                                                         tmp_path):
    """The size rides the published admission facts (the queue snapshot and its certificate, what the mind's reader
    loads) and is taken out where the mind's fact is made; the other admission fields reach the mind as before."""
    from ouroboros import context_runtime_facts, task_status

    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    assigning.original.view_job = {"bytes": GIB // 2, "pid": None, "at": None}
    machine(monkeypatch, 4)
    workers.PENDING.append(task("work"))
    workers.assign_tasks()
    queue.persist_queue_snapshot("facts")
    loaded, real = [], task_status._load_queue_snapshot

    def load(*args, **kwargs):
        loaded.append(real(*args, **kwargs))
        return loaded[-1]

    monkeypatch.setattr(task_status, "_load_queue_snapshot", load)
    memory = context_runtime_facts._queue_context_fact({"budget_drive_root": str(tmp_path)})["memory_admission"]
    published = next(doc["memory_admission"] for doc in loaded if isinstance(doc, dict) and doc.get("memory_admission"))
    assert published["view_job_bytes"] == GIB // 2, "what the mind's reader loaded carries the measure"
    assert "view_job_bytes" not in memory
    assert memory == {name: value for name, value in published.items() if name not in ("view_job_bytes", "vm_measurement")}


# ---- D8: one count; the owner's cap counts acting tasks; the root's limit counts acting children -----------------

def test_the_one_count_on_each_kind_of_slot(assigning):
    from supervisor.queue_publication import _pool_counts

    now = time.time()
    meta = workers.RUNNING["owner"]  # slot 0 acts
    slots = {1: ("warm", {"owner_wait": {"state": "waiting"}}), 2: ("in_slot", {"active_operation_leases": {
        "in_slot_wait:tasks:x": {"kind": "in_slot_wait", "until_ts": now + 60}}}),
        3: ("lapsed_lease", {"active_operation_leases": {"in_slot_wait:mail:y": {"kind": "in_slot_wait",
                                                                                  "until_ts": now - 1}}}),
        4: ("claim", None)}
    for wid, (tid, facts) in slots.items():
        slot = affirm_ready(workers.Worker(wid, Process(40 + wid), InputQueue(), busy_task_id=tid))
        workers.WORKERS[wid] = slot
        if facts is not None:
            workers.RUNNING[tid] = {**meta, "task": task(tid), "worker_id": wid, **facts}
    parked = affirm_ready(workers.Worker(5, Process(45), InputQueue(), busy_task_id="stopped"))
    parked.active_capacity = False  # its park flag stands while a Stop's custody took the row
    workers.WORKERS[5] = parked
    workers.WORKERS[6] = affirm_ready(workers.Worker(6, Process(46), InputQueue()))  # idle
    booting_slot(7)
    workers.WORKERS[8] = affirm_ready(workers.Worker(8, Process(48), InputQueue(), busy_task_id="turn",
                                                     lane="conversation"))
    counts = _pool_counts()
    assert {key: counts[key] for key in ("worker_total", "busy_worker_count", "acting_worker_count",
                                         "parked_worker_count", "assignable_idle_workers", "booting_count",
                                         "lane_carrier_total")} == {
        "worker_total": 8, "busy_worker_count": 6, "acting_worker_count": 3, "parked_worker_count": 3,
        "assignable_idle_workers": 1, "booting_count": 1, "lane_carrier_total": 1}


@pytest.mark.parametrize("wait", ["warm", "in_slot", "cold"])
def test_cap_one_a_waiting_parent_lets_its_children_start_wide_and_deep(assigning, monkeypatch, wait):
    """C = 1: a parent that waits (warm on its process, in its slot, or cold without one) acts no more, so its child
    starts; of a wide fan-out one child acts at a time; a child that waits in turn lets its own child start."""
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "1")
    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    machine(monkeypatch, 9)
    meta = workers.RUNNING["owner"]
    if wait == "warm":
        park(assigning)
    elif wait == "in_slot":
        meta["active_operation_leases"] = {"in_slot_wait:tasks:c": {"kind": "in_slot_wait",
                                                                    "until_ts": time.time() + 600}}
    else:  # the root sleeps without a process: its row left RUNNING and its worker is free
        workers.RUNNING.clear()
        assigning.original.busy_task_id = None
    workers.PENDING.extend([child("c1"), child("c2"), child("c3")])
    for _tick in range(3):
        workers.assign_tasks()
        for slot in workers.WORKERS.values():
            if slot.booting:
                slot.reaping = False
                affirm_ready(slot)
    children = sorted(tid for tid in workers.RUNNING if tid.startswith("c"))
    assert children == ["c1"], "one child acts under the cap of one; its parent's wait counts nothing"
    # Deep: the running child waits in its slot for its own child, which then starts.
    workers.RUNNING["c1"]["active_operation_leases"] = {"in_slot_wait:tasks:g": {
        "kind": "in_slot_wait", "until_ts": time.time() + 600}}
    workers.PENDING.insert(0, child("g1", parent="c1", depth=2))
    for _tick in range(3):
        workers.assign_tasks()
        for slot in workers.WORKERS.values():
            if slot.booting:
                slot.reaping = False
                affirm_ready(slot)
    assert "g1" in workers.RUNNING and "c2" not in workers.RUNNING, "the cap's one acting task is the grandchild"


def test_the_root_child_limit_counts_acting_children(assigning, monkeypatch):
    from ouroboros import config

    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 1)
    running = [{"task": child("a")}, {"task": child("b"), "owner_wait": {"state": "waiting"}},
               {"task": child("c"), "active_operation_leases": {"in_slot_wait:mail:z": {
                   "kind": "in_slot_wait", "until_ts": time.time() + 60}}},
               {"task": {**child("d"), "root_task_id": "other"}}, {"task": task("root-row")}]
    assert pool_admission.acting_children("owner", running) == 1, "a waiting child holds no share of the limit"
    running[0]["owner_wait"] = {"state": "waiting"}
    assert pool_admission.acting_children("owner", running) == 0
    machine(monkeypatch, 9)
    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    workers.RUNNING["kid"] = {**workers.RUNNING["owner"], "task": child("kid"), "worker_id": 9,
                              "owner_wait": {"state": "waiting"}}
    workers.PENDING.append(child("next"))
    workers.assign_tasks()
    assert len(assigning.created) == 1, "the waiting child leaves the limit's one place to the next child"
    del workers.RUNNING["kid"]["owner_wait"]  # the other direction: it acts again, the next child waits
    workers.PENDING.append(child("third"))
    workers.assign_tasks()
    assert len(assigning.created) == 1


@pytest.mark.parametrize("number", [None, "6"])
def test_the_shipped_default_admits_a_roots_seventh_child_through_scheduling_and_assignment(assigning, monkeypatch,
                                                                                         number):
    """No monkeypatched number: the getter reads the shipped default (no number) or the owner's 6, and both the
    scheduling decision and worker selection take it as it is; no number holds nothing behind six acting children."""
    from supervisor.events_schedule_task import _active_cap_state
    from ouroboros.config import get_max_active_subagents_per_root

    from ouroboros import config

    monkeypatch.delenv("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", raising=False)
    if number is None:  # a fresh install, as the server loads and projects it: the shipped default reaches the reader
        monkeypatch.setattr(config, "SETTINGS_PATH", assigning.root / "absent-settings.json")
        config.apply_settings_to_env(config.load_settings(), environ=(environ := {}))
        if "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT" in environ:
            monkeypatch.setenv("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", environ["OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"])
    else:
        monkeypatch.setenv("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", number)
    machine(monkeypatch, 9)
    assigning.original.rss = {"rss_bytes": GIB, "rss_measure": "current"}
    for index in range(6):
        workers.RUNNING[f"kid{index}"] = {**workers.RUNNING["owner"], "task": child(f"kid{index}"),
                                          "worker_id": 20 + index}
    seventh = child("seventh")
    workers.PENDING.append(seventh)
    blocked, refusal = _active_cap_state("owner", "owner", [], workers.RUNNING, get_max_active_subagents_per_root())
    assert (blocked, refusal) == (number is not None, ""), "scheduling: queued only behind the owner's number"
    workers.assign_tasks()
    assert len(assigning.created) == (0 if number else 1), "assignment: the seventh starts while the pool admits it"
    if number:  # the owner removes the number (No limit: the server's projection drops the variable)
        monkeypatch.delenv("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT")
        workers.assign_tasks()
        assert len(assigning.created) == 1, "the held seventh starts at the next pass"


def test_a_slots_wait_flag_counts_the_same_for_the_owner_and_child_caps(assigning, monkeypatch):
    from ouroboros import config

    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 1)
    slot = assigning.original
    workers.RUNNING["owner"]["task"] = child("owner")
    workers.PENDING.append(child("next"))
    assert lifecycle.pool_slot_counts()["acting_worker_count"] == 1
    assert pool_admission.acting_children("owner", workers.RUNNING.values()) == 1
    workers.assign_tasks()
    assert not assigning.created
    slot.active_capacity = False  # Stop custody can hold the row after the wait metadata has left it.
    assert lifecycle.pool_slot_counts()["acting_worker_count"] == 0
    assert pool_admission.acting_children("owner", workers.RUNNING.values()) == 0
    assert pool_admission.acting_children("owner", [{"task": child("selected")}]) == 1, "a projected launch acts"
    workers.assign_tasks()
    assert len(assigning.created) == 1


# ---- the owner's number: optional, read live, migration A ----------------------------------------------------------

_WORKERS, _PER_ROOT = "OUROBOROS_MAX_WORKERS", "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"
_WAKE_MAX = "OUROBOROS_BG_WAKEUP_MAX"


def _owner_number(key):
    """The marker and the reader of one of the owner's optional numbers."""
    from ouroboros import runtime_limits, settings_scales

    return {_WORKERS: (settings_scales.OWNER_CAP_FORMAT_KEY, runtime_limits.get_max_workers),
            _PER_ROOT: (settings_scales.SUBAGENT_CAP_FORMAT_KEY, runtime_limits.get_max_active_subagents_per_root),
            _WAKE_MAX: (settings_scales.WAKE_MAX_FORMAT_KEY, runtime_limits.get_bg_wakeup_max_sec)}[key]


@pytest.fixture
def cap_settings_path(tmp_path, monkeypatch):
    """The cap document and the migration receipts its save creates belong to this test."""
    from ouroboros import config

    path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return path


@pytest.mark.parametrize(("key", "saved", "marked", "read"), [
    (_WORKERS, 10, False, None),  # the form's 10, saved on every save: no choice
    (_WORKERS, "10", False, None),
    (_WORKERS, 40, False, 40),  # the owner's own number stays his cap
    (_WORKERS, 1, False, 1),  # off Colab a 1 is a choice (Colab's first-launch 1: tests/test_colab_bootstrap.py)
    (_WORKERS, "", False, None),
    (_WORKERS, "abc", False, 10),  # a typo is finite, never "no cap"
    (_WORKERS, 0, False, 10),
    (_WORKERS, 10, True, 10),  # after the format marker, 10 is the owner's again
    # The per-root subagent number: every save wrote the shipped 6 before it became optional.
    (_PER_ROOT, 6, False, None),
    (_PER_ROOT, "6", False, None),
    (_PER_ROOT, 64, False, 64),  # the owner's own number stays
    (_PER_ROOT, "", False, None),
    (_PER_ROOT, "abc", False, 6),  # a typo is finite, never "no number"
    (_PER_ROOT, 0, False, 6),
    (_PER_ROOT, 6, True, 6),  # a 6 the new Settings saved carries the marker and is the owner's
    # The longest wait between wake-ups, seconds: every save wrote the shipped four hours before it became optional.
    (_WAKE_MAX, 14400, False, None),
    (_WAKE_MAX, "14400", False, None),
    (_WAKE_MAX, 3600, False, 3600),  # the owner's own hour stays
    (_WAKE_MAX, "", False, None),
    (_WAKE_MAX, "abc", False, 14400),  # a typo is finite, never "no longest wait"
    (_WAKE_MAX, 0, False, 14400),
    (_WAKE_MAX, 14400, True, 14400),  # four hours typed since is the owner's
])
def test_a_saved_worker_number_reads_as_migration_a_says_and_never_repeats(cap_settings_path, monkeypatch, key, saved, marked,
                                                                         read):
    from ouroboros import config

    marker, getter = _owner_number(key)
    path = cap_settings_path
    path.write_text(json.dumps({key: saved, **({marker: 1} if marked else {})}), encoding="utf-8")
    monkeypatch.delenv(key, raising=False)
    loaded = config.load_settings()
    assert loaded[marker] == 1, "the view carries the marker into the next save"
    config.apply_settings_to_env(loaded, environ=(environ := {}))
    if key in environ:  # the server's projection, which the supervisor reads on every pass
        monkeypatch.setenv(key, environ[key])
    assert getter() == read
    config.save_settings(loaded)  # a read stays a read; the first save writes the marker: never again
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored[marker] == 1 and config.load_settings()[key] == ("" if read is None else read)


@pytest.mark.parametrize("fixture", ["settings_v6.113.4.json", "settings_v6.87.5.json"])
def test_an_earlier_release_document_reads_its_saved_six_as_no_number(cap_settings_path, monkeypatch, fixture):
    from ouroboros import config
    from ouroboros.settings_scales import SUBAGENT_CAP_FORMAT_KEY

    document = json.loads((pathlib.Path(__file__).parent / "fixtures" / "nminus1" / fixture).read_text(encoding="utf-8"))
    assert document[_PER_ROOT] == 6 and SUBAGENT_CAP_FORMAT_KEY not in document, "the release saved its default"
    path = cap_settings_path
    path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.delenv(_PER_ROOT, raising=False)
    loaded = config.load_settings()
    assert loaded[_PER_ROOT] == "" and loaded[SUBAGENT_CAP_FORMAT_KEY] == 1
    config.save_settings(loaded)
    assert config.load_settings()[_PER_ROOT] == "", "the next save keeps no number"


@pytest.mark.parametrize("provenance", [False, True])
@pytest.mark.parametrize("key, legacy", [(_WORKERS, 10), (_PER_ROOT, 6), (_WAKE_MAX, 14400)])
def test_legacy_worker_cap_projection_does_not_undo_migration(cap_settings_path, monkeypatch, provenance, key, legacy):
    from ouroboros import config
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV

    marker, getter = _owner_number(key)
    path = cap_settings_path
    path.write_text(json.dumps({key: legacy}), encoding="utf-8")
    inherited = {}
    config.apply_settings_to_env({**config.SETTINGS_DEFAULTS, key: legacy}, environ=inherited)
    monkeypatch.setenv(key, inherited[key])
    monkeypatch.delenv(PROJECTED_SETTINGS_ENV, raising=False)
    if provenance:
        monkeypatch.setenv(PROJECTED_SETTINGS_ENV, inherited[PROJECTED_SETTINGS_ENV])
    loaded = config.load_settings()
    assert loaded[marker] == 1 and loaded[key] == ""
    config.apply_settings_to_env(loaded, environ=inherited)
    assert key not in inherited
    monkeypatch.delenv(key)
    config.save_settings(loaded)
    assert getter() is None
    assert json.loads(path.read_text(encoding="utf-8"))[key] == ""
    config.save_settings({**loaded, key: legacy})
    assert config.load_settings()[key] == legacy, "after migration, a chosen legacy number stays chosen"


def test_the_environment_configures_only_an_unauthored_worker_cap(cap_settings_path, monkeypatch):
    from ouroboros import config
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document
    from ouroboros.review_pool_receipts import outcome_decides_document, outcome_from_snapshot, read_snapshots

    path = cap_settings_path
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "40")
    loaded = config.load_settings()
    assert loaded["OUROBOROS_MAX_WORKERS"] == 40
    assert not read_snapshots(path.parent)
    config.save_settings(loaded)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert "OUROBOROS_MAX_WORKERS" not in stored
    # An empty file's effective pool is minted after defaults are merged, not from the raw {} digest.
    assert any(outcome_decides_document(outcome_from_snapshot(snapshot), stored)
               for _, snapshot in read_snapshots(path.parent).values()), (
        "the writer's receipt belongs beside its own settings document")
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "20")
    assert config.load_settings()["OUROBOROS_MAX_WORKERS"] == 20
    _owner_update_settings(fields_on_saved_document({"OUROBOROS_MAX_WORKERS": ""}),
                           authored_keys=["OUROBOROS_MAX_WORKERS"])
    assert config.load_settings()["OUROBOROS_MAX_WORKERS"] == "", "a saved blank wins over the environment too"


@pytest.mark.parametrize("door", ["reaper", "readiness", "deferred_readiness", "idle"])
@pytest.mark.parametrize("change", ["fence", "replacement"])
def test_slow_replacement_probe_holds_neither_lock_and_revalidates_identity(assigning, monkeypatch, door, change):
    """A native read stalls; another thread can still stop/change the generation.
    Returning a healthy reading never revives the captured old membership.
    """
    from supervisor import task_reaper

    monkeypatch.setattr(threading, "Thread", _REAL_THREAD)
    entered, release = threading.Event(), threading.Event()
    old = assigning.original
    _dies_idle(old)
    old.booting = door == "readiness"
    old.retiring = door == "idle"
    old.quiescence_token = "owned"
    job = {"worker": old, "worker_id": old.wid, "drive_root": str(assigning.root),
           "owner_chat_id": 0, "started": 0, "attempt": 1, "token": "owned"}
    def slow_read():
        assert not queue._queue_lock._is_owned()
        assert not lifecycle._WORKER_LIFECYCLE_LOCK._is_owned()
        entered.set()
        assert release.wait(10)
        return pool_admission.Reading(MemorySnapshot(10 * GIB, 9 * GIB, False), "", "now")
    monkeypatch.setattr(pool_admission, "read", slow_read)
    starts = []
    monkeypatch.setattr(lifecycle, "_spawn_worker_slot", lambda *a, **kw: starts.append(a))
    errors = []
    def run():
        try:
            if door == "reaper":
                task_reaper._respawn_after_reap(queue, workers, old.wid, expected_worker=old)
            elif door == "readiness":
                lifecycle._replace_unready_slot(old.wid, old, 0, time.time(), 1)
            elif door == "deferred_readiness":
                lifecycle.finish_unready_teardown(job)
            else:
                lifecycle.reap_idle_worker(job)
        except BaseException as exc:
            errors.append(exc)
    thread = _REAL_THREAD(target=run)
    thread.start()
    try:
        assert entered.wait(5), errors
        assert lifecycle._WORKER_LIFECYCLE_LOCK.acquire(timeout=1), "native probe blocks control"
        try:
            with queue._queue_lock:
                if change == "fence":
                    workers._WORKER_POOL_DISABLED_REASON = "managed_update"
                else:
                    workers.WORKERS[old.wid] = affirm_ready(workers.Worker(old.wid, Process(9876), InputQueue()))
        finally:
            lifecycle._WORKER_LIFECYCLE_LOCK.release()
    finally:
        release.set()
        thread.join(10)
    assert not thread.is_alive() and not errors and not starts
    assert workers.WORKERS[old.wid] is old if change == "fence" else workers.WORKERS[old.wid] is not old


def test_dead_last_parked_member_never_probes_on_warm_return_tick(assigning, monkeypatch):
    from supervisor import worker_owner_wait, task_reaper

    old = assigning.original
    _dies_idle(old)
    old.active_capacity = False
    calls = []
    machine(monkeypatch, 9, pressure=True, calls=calls)
    worker_owner_wait.grant_warm_returns()
    assert calls == [] and workers.WORKERS == {old.wid: old}
    assert not old.reaping and not old.retiring
    task_reaper._respawn_after_reap(queue, workers, old.wid, expected_worker=old)
    assert calls == [(False, False)] and not assigning.created


def test_readiness_attempt_survives_a_held_last_member(assigning, monkeypatch):
    from supervisor import task_reaper
    old = assigning.original
    _dies_idle(old)
    machine(monkeypatch, 9, pressure=True)
    lifecycle._replace_or_park_unready_slot(old.wid, old, 0, 0.0, 1)
    assert old.replacement_ready_attempt == 2
    attempts = []
    monkeypatch.setattr(lifecycle, "_spawn_worker_slot", lambda *a, **kw: attempts.append(kw["ready_attempt"]) or True)
    machine(monkeypatch, 9)
    task_reaper._respawn_after_reap(queue, workers, old.wid, expected_worker=old)
    assert attempts == [2]


def test_reaper_without_a_captured_slot_never_claims_a_later_replacement(assigning, monkeypatch):
    from supervisor import task_reaper

    workers.WORKERS.clear()
    monkeypatch.setattr(workers, "respawn_worker", lambda *a, **k: pytest.fail("no captured slot to replace"))
    task_reaper._respawn_after_reap(queue, workers, assigning.original.wid)


@pytest.mark.parametrize("door", ["reaper", "stranded_cancel"])
def test_failed_replacement_never_clears_a_new_slots_reaping_marker(assigning, monkeypatch, door):
    from supervisor import task_reaper, task_lifecycle

    old = assigning.original
    _dies_idle(old)
    old.busy_task_id, old.reaping = "settled", True
    newer = workers.Worker(old.wid, Process(9876), InputQueue())
    newer.reaping = True
    def failed(wid, *, expected_worker):
        assert expected_worker is old
        with queue._queue_lock:
            workers.WORKERS[wid] = newer
        raise RuntimeError("controlled late replacement failure")
    monkeypatch.setattr(workers, "respawn_worker", failed)
    monkeypatch.setattr(task_lifecycle, "_reconcile_dead_review_owner", lambda *args: None)
    monkeypatch.setattr(task_lifecycle, "_reaping_owner_abandoned", lambda intent: True)
    if door == "reaper":
        task_reaper._respawn_after_reap(queue, workers, old.wid)
    else:
        task_lifecycle._recover_stranded_reaping_slot(queue, "settled", {"claim_owner": "dead"})
    assert workers.WORKERS[old.wid] is newer and newer.reaping


def _held_after_its_crash(assigning, monkeypatch):
    """The table's last member dies with its task; its crash retry moved the task back to PENDING (as
    ``worker_health._readmit_crash_retry`` pops RUNNING and enqueues) and the reaper's respawn reads critical."""
    from supervisor import task_reaper, workspace_preparation

    monkeypatch.setattr(pool_admission, "_READY", {"seq": 1, "generation": workspace_preparation.current_generation(),
                                                   "rss_bytes": GIB})  # this generation's worker size is known
    held = assigning.original
    machine(monkeypatch, 9, pressure=True)
    held.proc.alive = False
    workers.RUNNING.pop("owner")
    workers.PENDING.append(task("owner", _attempt=2))
    task_reaper._respawn_after_reap(queue, workers, 0, expected_worker=held)
    return held


@pytest.mark.parametrize("later", ["not_critical", "critical"])
def test_a_held_slot_drops_its_settled_task_so_the_retry_elsewhere_never_strands_it(assigning, monkeypatch, later):
    """Opus review: a held dead slot kept its crashed task's ``busy_task_id``. When the retry ran on a process grown on
    a non-critical reading, the crash detector's next job for the held slot carried the retry's RUNNING row, was never
    current, and the slot stayed ``reaping`` and dead in the table, never replaced or retired. Held, it starts as its
    replacement would, with no task: the next job is current; beside the grown process a calm reading replaces it and
    a critical one retires it, and the retry keeps its own process."""
    from supervisor import worker_health

    held = _held_after_its_crash(assigning, monkeypatch)
    assert workers.WORKERS == {0: held} and not held.reaping
    task_at_hold = held.busy_task_id  # the mechanism, checked after the outcome: a tree without it reaches the strand
    machine(monkeypatch, 9)  # the dispatch pass reads calm and grows a process for the retry
    workers.assign_tasks()
    (fresh,) = [slot for slot in workers.WORKERS.values() if slot is not held]
    fresh.reaping = False
    affirm_ready(fresh)
    workers.assign_tasks()
    retry = workers.RUNNING["owner"]
    assert retry["worker_id"] == fresh.wid and fresh.busy_task_id == "owner"
    machine(monkeypatch, 9, pressure=later == "critical")
    with queue._queue_lock:
        workers._ensure_workers_healthy_locked(queue)
    job = queue._reap_queue.get_nowait()
    assert job["worker"] is held
    worker_health.recover_confirmed_dead_worker(job)
    with queue._queue_lock:
        workers._ensure_workers_healthy_locked(queue)  # a stranded slot stays reaping: the detector skips it
    stranded = workers.WORKERS.get(0) is held and held.reaping and not held.proc.alive
    assert not stranded and workers.WORKERS.get(0) is not held, {  # replaced when calm, retired when critical
        "stranded": stranded, "reaping": held.reaping, "busy_task_id": held.busy_task_id, "job_task_id": job["task_id"],
        "detector_requeued": not queue._reap_queue.empty()}
    assert (0 in workers.WORKERS) is (later == "not_critical")
    assert task_at_hold is None and job["task_id"] == ""  # held as its replacement starts, so its job was current
    assert workers.RUNNING["owner"] is retry and fresh.busy_task_id == "owner" and workers.WORKERS[fresh.wid] is fresh
    assert [row["outcome"] for row in _held_rows(assigning.root)] == (
        ["kept_last_member"] + (["retired"] if later == "critical" else []))
    assert queue._reap_queue.empty() or queue._reap_queue.get_nowait()["worker"] is not fresh


def test_a_held_slot_keeps_a_task_whose_running_row_still_names_it(assigning, monkeypatch):
    """Ownership is never dropped while the task's RUNNING row still names the dead slot: held under critical, it
    keeps the task, and the crash detector's next job is current, so its death is still recovered."""
    from supervisor import worker_health

    held = assigning.original
    machine(monkeypatch, 9, pressure=True)
    held.proc.alive = False
    assert workers.RUNNING["owner"]["worker_id"] == 0
    reading = pool_admission.read()
    with lifecycle._WORKER_LIFECYCLE_LOCK:
        assert lifecycle._replacement_waits(0, held, reading) is True
    assert workers.WORKERS == {0: held} and held.busy_task_id == "owner" and not held.reaping
    with queue._queue_lock:
        workers._ensure_workers_healthy_locked(queue)
        job = queue._reap_queue.get_nowait()
        assert job["task_id"] == "owner" and worker_health._dead_job_is_current(job)
