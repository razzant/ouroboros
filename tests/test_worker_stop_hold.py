"""A pool stop never releases a gated Windows worker whose exact Job it could not confirm (#5361): the slot and its
RUNNING row stay held, the stop writes no terminal, retry or successor for them, and the stop that confirms the Job
settles the row once. Health's death door keeps the same law for a dead root whose Job runs on, and the words such a
carrier sent meanwhile wait on its row for the proof. The real ``kill_workers``, queue and results over doubles; every
PID kill is a recorder and ``native_guard`` refuses any real native effect, so a fabricated PID reaches nothing."""

from __future__ import annotations

import json
from queue import Queue
from types import SimpleNamespace

import pytest

from ouroboros.task_carrier import LANE_CONVERSATION, LANE_PROJECT
from ouroboros.task_results import STATUS_COMPLETED, STATUS_RUNNING, load_task_result, write_task_result
from supervisor import worker_pool_lifecycle as lifecycle
from supervisor import workers
from supervisor.restart_retention import RETAINED_FOR_BOOT
from supervisor.worker_health import HELD_WORDS, HELD_WORD_TICKET, RELEASE_OWED
from tests._budget_pause_exact_helpers import _install_queue, _parked, _supervisor_ctx
from tests._worker_recovery_helpers import _pool_events, _WorkerJobDouble
from tests.test_launcher_handoff_stop import native_guard as native_guard
from tests.worker_pool_support import affirm_ready

PID = 2147483200  # above every platform's PID ceiling (as ``affirm_ready``): a stray kill can never reach a process


class _Proc:
    """A worker Process as the seam reads it; a gated one carries its Job in ``__dict__``, as ``spawn_worker_process``
    sets it. ``terminated`` counts the legacy teardown a gated child never gets."""

    def __init__(self, pid, *, alive=False, job=None):
        self.pid, self.alive, self.exitcode, self.terminated = pid, alive, None if alive else 1, 0
        if job is not None:
            self._ouroboros_worker_job = job

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        pass

    def terminate(self):
        self.terminated += 1


@pytest.fixture
def pool(native_guard, tmp_path, monkeypatch):
    """The real queue, results and ``kill_workers`` over doubles; the PID tree kills are recorders (``kills``)."""
    from supervisor import conversation_lane

    _install_queue(tmp_path, monkeypatch)
    (tmp_path / "logs").mkdir(exist_ok=True)
    monkeypatch.setattr(workers, "_UNCONFIRMED_EXITS", [])
    monkeypatch.setattr(workers, "_LAST_WORKER_EXIT_CENSUS", None)
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", conversation_lane._ARMED_TABLE)
    kills = []
    for module in (workers, lifecycle):
        monkeypatch.setattr(module, "kill_worker_tree", lambda pid, **kw: kills.append(pid))
    return SimpleNamespace(root=tmp_path, events=_pool_events(workers, monkeypatch), kills=kills)


def _slot(pool, wid, task_id, *, job=None, alive=False, lane=LANE_PROJECT):
    """The slot ``wid`` running ``task_id``: a gated worker double when ``job`` is given, the running result, the row."""
    slot = workers.Worker(wid=wid, proc=_Proc(PID + wid, alive=alive, job=job), in_q=None, busy_task_id=task_id,
                          lane=lane)
    workers.WORKERS[wid] = slot
    write_task_result(pool.root, task_id, STATUS_RUNNING, chat_id=0, root_task_id=task_id)
    workers.RUNNING[task_id] = {"task": {"id": task_id, "type": "task", "chat_id": 0, "root_task_id": task_id,
                                         "_attempt": 1}, "worker_id": wid, "attempt": 1, "lane": lane}
    return slot


def _stop(**kw):
    """One real stop: its census as ``(doomed, dead, unconfirmed)`` pids."""
    workers.kill_workers(archive_service_logs=False, reconcile_delegate_custody=False,
                         reconcile_review_custody=False, **kw)
    census = workers.last_worker_exit_census()
    return census["doomed"], census["dead"], census["unconfirmed"]


def _status(pool, task_id):
    return (load_task_result(pool.root, task_id) or {}).get("status")


def _done(pool, task_id):
    """Terminal emissions by the pool, never requests to its handler (see ``_logged_done`` for those effects)."""
    return [evt["status"] for evt in pool.events
            if evt.get("type") == "task_done" and evt.get("task_id") == task_id and HELD_WORD_TICKET not in evt]


def _ticket(pool, task_id, event_type):
    ticket = pool.events[-1]
    assert set(ticket) == {"type", "task_id", HELD_WORD_TICKET}
    assert (ticket["type"], ticket["task_id"]) == (event_type, task_id) and ticket[HELD_WORD_TICKET]
    return ticket


def test_a_stop_holds_a_slot_whose_job_is_unconfirmed_and_the_stop_that_confirms_it_settles_its_row_once(pool):
    """A gated worker's root can be gone while a Job member still runs. A stop keeps that exact slot and its RUNNING row
    (no terminal, no retry, no successor) while it ends an ordinary dead slot; a repeat stop asks the Job again with no
    PID signal; the stop that confirms the Job releases the slot and terminalises its row, once."""
    job = _WorkerJobDouble()
    held = _slot(pool, 1, "held", job=job)
    _slot(pool, 2, "plain")
    assert _stop() == ([PID + 1, PID + 2], [PID + 2], [PID + 1])
    assert list(workers.WORKERS) == [1] and workers.WORKERS[1] is held and held.stop_claimed and held.reaping
    assert pool.kills == [PID + 2] and workers._UNCONFIRMED_EXITS == [] and workers.PENDING == []
    assert workers.RUNNING["held"][RETAINED_FOR_BOOT] is True and "plain" not in workers.RUNNING
    assert (_status(pool, "held"), _status(pool, "plain")) == ("running", "failed")
    assert (_done(pool, "held"), _done(pool, "plain")) == ([], ["failed"])
    asked = job.requests
    assert _stop() == ([PID + 1], [], [PID + 1])
    assert job.requests > asked and pool.kills == [PID + 2] and workers.WORKERS[1] is held
    assert _status(pool, "held") == "running" and _done(pool, "held") == [] and workers.PENDING == []
    job.settles_on = len(job.settles) + 1
    assert _stop() == ([PID + 1], [PID + 1], [])
    assert workers.WORKERS == {} and "held" not in workers.RUNNING and pool.kills == [PID + 2]
    assert _status(pool, "held") == "failed" and _done(pool, "held") == ["failed"] and workers.PENDING == []


def test_a_stop_of_one_lane_carries_the_other_lanes_held_slot_untouched_until_its_own_stop(pool):
    """A project fence's stop owns the project slots only: it settles the project slot whose Job it confirms, asks the
    conversation carrier another stop holds again without releasing it or touching its row, and no stop signals a PID."""
    project_job, carrier_job = _WorkerJobDouble(), _WorkerJobDouble()
    carrier = _slot(pool, 1, "turn", job=carrier_job, lane=LANE_CONVERSATION)
    _slot(pool, 2, "work", job=project_job)
    assert _stop() == ([PID + 1, PID + 2], [], [PID + 1, PID + 2])
    project_job.settles_on = len(project_job.settles) + 1
    assert _stop(lanes=frozenset({LANE_PROJECT})) == ([PID + 1, PID + 2], [PID + 2], [PID + 1])
    assert list(workers.WORKERS) == [1] and workers.WORKERS[1] is carrier and carrier.stop_claimed
    assert (_status(pool, "turn"), _status(pool, "work")) == ("running", "failed")
    assert (_done(pool, "turn"), _done(pool, "work")) == ([], ["failed"])
    assert workers.RUNNING["turn"][RETAINED_FOR_BOOT] is True and "work" not in workers.RUNNING
    carrier_job.settles_on = len(carrier_job.settles) + 1
    assert _stop() == ([PID + 1], [PID + 1], [])
    assert workers.WORKERS == {} and _status(pool, "turn") == "failed" and _done(pool, "turn") == ["failed"]
    assert pool.kills == [] and workers.PENDING == []


def test_a_held_rows_return_intent_survives_to_the_stop_that_settles_it(pool):
    """A stop that was to return a running row (a planned restart or an owner-wait handoff) cannot while its attempt may
    still run: it holds the row, and the later stop that confirms the Job returns it as one queued successor, the next
    attempt, never as a terminal."""
    job = _WorkerJobDouble()
    _slot(pool, 1, "held", job=job)
    assert _stop(preserve_pending=True, preserve_running_task_ids={"held"}) == ([PID + 1], [], [PID + 1])
    assert workers.PENDING == [] and workers.RUNNING["held"][RETAINED_FOR_BOOT] is True
    assert _status(pool, "held") == "running" and _done(pool, "held") == []
    job.settles_on = len(job.settles) + 1
    assert _stop(preserve_pending=True) == ([PID + 1], [PID + 1], [])
    assert workers.WORKERS == {} and "held" not in workers.RUNNING
    assert [(task["id"], task["_attempt"]) for task in workers.PENDING] == [("held", 2)]
    assert _status(pool, "held") == "running" and _done(pool, "held") == []


def test_a_completion_in_the_stops_unlocked_window_is_not_replaced(pool, monkeypatch):
    job, real = _WorkerJobDouble(), workers._tear_down_slots
    held = _slot(pool, 1, "held", job=job)

    def land(doomed):
        monkeypatch.setattr(workers, "_tear_down_slots", real)
        real(doomed)
        # The accepted task_done removes the task but does not free a reaping slot.
        workers.RUNNING.pop("held")
        write_task_result(pool.root, "held", STATUS_COMPLETED, result="done")

    monkeypatch.setattr(workers, "_tear_down_slots", land)
    assert _stop() == ([PID + 1], [], [PID + 1])
    assert workers.WORKERS[1] is held and held.stop_claimed and "held" not in workers.RUNNING
    assert _done(pool, "held") == [] and pool.kills == [] and workers.PENDING == []
    job.settles_on = len(job.settles) + 1
    assert _stop() == ([PID + 1], [PID + 1], [])
    assert workers.WORKERS == {} and _done(pool, "held") == []
    assert workers.PENDING == [] and _status(pool, "held") == "completed"


def _late_pause(pool, monkeypatch, task_id, exact):
    """The carrier's own Pause of its running ``task_id`` as its worker sends it, and the durable row of an exact one:
    exact (its continuation saved) or before its body started (an owner Pause)."""
    from ouroboros.budget_pause import RAIL_OWNER_PAUSE, pause_event, prestart_pause_event

    running_task = workers.RUNNING[task_id]["task"]
    if exact:
        task, row = _parked(pool.root, monkeypatch, task_id=task_id)
        workers.PENDING.remove(task)  # keep only the producer's durable checkpoint, not the synthetic queue row
        return pause_event(running_task, row), row
    error = RuntimeError("owner paused before body")
    error.before_task_start, error.control_reason = True, RAIL_OWNER_PAUSE
    owner = SimpleNamespace(executed_seconds=lambda: 0.0, prestart_pause_fence={"fence_id": "owner-fence"})
    return prestart_pause_event(running_task, error, owner), None


@pytest.mark.parametrize("exact", [False, True], ids=["before-dispatch", "exact-pause"])
def test_a_park_during_stop_cannot_offer_resume_until_that_worker_job_settles(pool, monkeypatch, exact):
    from supervisor import events, events_budget, queue, worker_health

    job = _WorkerJobDouble()
    held = _slot(pool, 1, "held", job=job, lane=LANE_CONVERSATION)
    event, row = _late_pause(pool, monkeypatch, "held", exact)
    assert event is not None
    ctx = _supervisor_ctx(pool.root, workers, queue, [], [])
    teardown = workers._tear_down_slots

    def land(doomed):
        monkeypatch.setattr(workers, "_tear_down_slots", teardown)
        events_budget._handle_budget_pause({**event, "worker_id": 1}, ctx)
        assert held.busy_task_id == "held" and "held" in workers.RUNNING
        assert workers.PENDING == []  # even a grant to a different idle carrier cannot reissue this row
        teardown(doomed)

    monkeypatch.setattr(workers, "_tear_down_slots", land)
    assert _stop(preserve_running_task_ids={"held"}) == ([PID + 1], [], [PID + 1])
    assert workers.PENDING == [] and workers.RUNNING["held"][RETAINED_FOR_BOOT]
    assert _done(pool, "held") == []
    job.settles_on = len(job.settles) + 1
    assert _stop(preserve_pending=True) == ([PID + 1], [PID + 1], [])
    # The confirming stop proved the end and left the row to the Pause it held.
    assert workers.WORKERS == {} and workers.PENDING == [] and list(workers.RUNNING) == ["held"]
    worker_health._resend_settled_words()
    word = pool.events[-1]
    assert word[HELD_WORD_TICKET] and set(word) == {"type", "task_id", HELD_WORD_TICKET}
    assert list(workers.RUNNING["held"][HELD_WORDS].words) == [{**event, "worker_id": 1}]
    events.dispatch_event(word, ctx)
    assert workers.RUNNING == {} and pool.kills == [] and _done(pool, "held") == []
    [parked] = workers.PENDING
    assert (parked["id"], parked["_attempt"]) == ("held", 1)  # no second physical attempt
    if exact:
        checkpoint = parked["_budget_pause"]["checkpoint"]
        assert (checkpoint["pause_id"], checkpoint["source_ref"]) == (row["pause_id"], row["source_ref"])
    else:
        pause = parked["_budget_pause"]
        assert pause["before_task_start"] and pause["physical_calls"] == 0 and pause["fence_id"] == "owner-fence"


@pytest.mark.parametrize("door", ["handled", "held", "stopped", "lost"])
def test_a_pre_start_pause_held_through_a_restart_parks_after_it_as_its_handler_would(pool, monkeypatch, door):
    """A Restart can end the process while a pre-start owner Pause waits, unread, on a settling carrier's row (RAM
    only). The saved queue keeps that Pause's limit facts, never its raw word, and the restore parks the row and writes
    the card the handler writes for a live carrier ("handled", the control): one attempt, no paid call, Resume still
    owed. An accepted Stop owns the row: the restore parks nothing and mints no second intent. Negative control
    ("lost"): a restore that ignores those facts cancels the paused input as interrupted work."""
    from ouroboros.cancel_intents import active_intent, request_cancel
    from ouroboros.queue_observation import load_queue_document
    from supervisor import events_budget, queue, queue_snapshot
    from supervisor.queue_publication import _HELD_PARK_FACTS

    _slot(pool, 1, "held", job=_WorkerJobDouble(), alive=door == "handled")
    event, _row = _late_pause(pool, monkeypatch, "held", exact=False)
    word = {**event, "worker_id": 1, "task": {**workers.RUNNING["held"]["task"], "text": "the raw word's own text"}}
    ctx = _supervisor_ctx(pool.root, workers, queue, [], [])
    teardown = workers._tear_down_slots

    def land(doomed):  # the carrier's Pause arrives while the Restart's stop holds its slot
        monkeypatch.setattr(workers, "_tear_down_slots", teardown)
        events_budget._handle_budget_pause(word, ctx)
        teardown(doomed)

    if door == "handled":
        events_budget._handle_budget_pause(word, ctx)  # a live carrier's Pause parks at once
    else:
        monkeypatch.setattr(workers, "_tear_down_slots", land)
    _stop(preserve_pending=True, retain_saved_work=True, stop_source="server_shutdown")
    if door != "handled":
        assert list(workers.RUNNING["held"][HELD_WORDS].words) == [word] and workers.PENDING == []
    if door == "stopped":
        request_cancel(pool.root, "held", reason="owner stop", source="owner_stop")
    assert queue.persist_queue_snapshot(reason="test_before_restart")
    assert "the raw word's own text" not in queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8")
    saved = {row["id"]: row for row in load_queue_document(pool.root, fresh=True).get("running") or []}
    kept = (saved.get("held") or {}).get("held_park") or {}
    assert set(kept) == (set() if door == "handled" else set(_HELD_PARK_FACTS))
    if door == "lost":
        monkeypatch.setattr(queue_snapshot, "_park_held_zero_dispatch", lambda *_a, **_kw: None)
    terminalized = _restore_in_a_new_process(pool, monkeypatch)
    stored = load_task_result(pool.root, "held") or {}
    if door in ("stopped", "lost"):
        assert [task["id"] for task in workers.PENDING] == [] and not stored.get("resource_limit")
        assert (active_intent(pool.root, "held")["source"], terminalized) == (
            ("owner_stop", []) if door == "stopped" else ("snapshot_restore", ["held"]))
        return
    _parked_as_its_handler_would(pool, terminalized)


def _restore_in_a_new_process(pool, monkeypatch):
    """A new process: empty queue memory and owner-fence cache, then the restore; returns the ids it fenced."""
    from ouroboros import owner_pause
    from supervisor import queue

    workers.PENDING[:] = []
    workers.RUNNING.clear()
    workers.WORKERS.clear()
    queue.BUDGET_ROOT_FENCES.clear()
    monkeypatch.setattr(owner_pause, "_CACHE", {})
    terminalized: list = []
    queue.restore_pending_from_snapshot(terminalized=terminalized)
    assert workers.RUNNING == {} and pool.kills == []
    return terminalized


def _parked_as_its_handler_would(pool, terminalized):
    """The held pre-start owner Pause parked its row at the restore: one attempt, no paid call, Resume still owed."""
    [parked] = [task for task in workers.PENDING if task["id"] == "held"]
    pause, stored = parked["_budget_pause"], load_task_result(pool.root, "held") or {}
    assert (parked["_attempt"], parked["_execution_handoff_sec"], terminalized) == (1, 0.0, [])
    assert [pause[key] for key in ("before_task_start", "cause", "physical_calls", "status", "fence_id")] == [
        True, "owner_pause", 0, "paused_before_dispatch", "owner-fence"]
    assert (stored["status"], stored["reason_code"], stored["resource_limit"]["before_task_start"]) == (
        "scheduled", "owner_pause", True)


@pytest.mark.parametrize("case", ["held", "handled", "newer-attempt", "missing-mark", "other-phase", "body-started",
                                  "later-claim", "owner-stop"])
def test_a_project_pre_body_pause_returns_only_its_own_marked_handoff_after_restart(pool, monkeypatch, case):
    """Ordinary Project admission and both puts use the real launch marks. Restart after the word was held or
    received; only the matching pre-body return lets the owner's real Resume run this same first attempt again.
    The mark may change even after Project verification. Fake worker slots only record their packets."""
    from ouroboros import owner_pause, task_store
    from ouroboros.budget_pause import RAIL_OWNER_PAUSE, prestart_pause_event
    from ouroboros.cancel_intents import active_intent, request_cancel
    from ouroboros.project_admission import project_admission_view
    from ouroboros.projects_registry import create_project
    from ouroboros.queue_observation import load_queue_document
    from supervisor import events_budget, queue, state, task_admission, workspace_preparation
    from supervisor.log_addressing import TurnEventQueue
    from tests.test_restart_retention import _restart_door

    workspace = pool.root / "project"
    workspace.mkdir()
    room = create_project(pool.root, "a9-project", name="A9 Test Project", working_dir=str(workspace.resolve()))
    monkeypatch.setattr(workspace_preparation, "_CURRENT", [None])
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")
    monkeypatch.setattr(workers, "REPO_DIR", workspace)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 10.0)
    sent = []

    def spare(wid):
        def put(row):
            if isinstance(row, dict) and row.get("id") == "held":
                sent.append(dict(row))

        native = _WorkerJobDouble()
        slot = workers.Worker(wid=wid, proc=_Proc(PID + wid, alive=True, job=native), in_q=SimpleNamespace(put=put))
        workers.WORKERS[wid] = affirm_ready(slot)
        return slot

    basis = project_admission_view(pool.root, room["id"], frozen=True)
    task = queue.enqueue_with_admission_receipt({
        "id": "held", "type": "task", "root_task_id": "held", "chat_id": room["chat_id"], "project_id": room["id"],
        "depth": 0, "text": "Keep this exact input and Project", "drive_root": str(pool.root),
        "workspace_root": str(workspace.resolve()), "execution_timeout_sec": 60,
    }, project_admission=basis)
    assert task["admitted_dispatch"] == "none" and not task["_project_admission"].get("legacy_basis"), task
    before = spare(1)
    workers.assign_tasks()
    [first] = sent
    marked = load_task_result(pool.root, "held", strict=True)
    phase = first["_phase_generation"]
    assert marked["admitted_dispatch"] == "possible" and marked["admitted_dispatch_attempt"] == 1
    assert phase and marked["admitted_dispatch_mark"] == phase and not marked.get("started_at")

    fence, _ = owner_pause.install_fence(pool.root, "held", request_id="a9-before-body", actor_id="held")
    error = RuntimeError("owner paused at preparation")
    error.before_task_start, error.control_reason = True, RAIL_OWNER_PAUSE
    event = prestart_pause_event(first, error, SimpleNamespace(executed_seconds=lambda: 2.5, prestart_pause_fence=fence))
    assert event
    envelope = TurnEventQueue(None, "held", room["chat_id"], telemetry_only=True, phase_generation=phase)
    word = envelope.stamp({**event, "worker_id": before.wid})
    if case != "handled":
        before.proc.alive, before.proc.exitcode = False, 1  # its Job still owns it as the late frame arrives
    ctx = _supervisor_ctx(pool.root, workers, queue, [], [])
    events_budget._handle_budget_pause(word, ctx)
    if case == "owner-stop":
        request_cancel(pool.root, "held", reason="owner stop", source="owner_stop")
    with monkeypatch.context() as old_generation:
        assert _restart_door(pool.root, old_generation, workers) == []
        assert queue.persist_queue_snapshot(reason="test_project_pause_before_restart")
    snapshot = load_queue_document(pool.root, fresh=True)
    saved = snapshot["pending"][0]["task"]["_budget_pause"] if case == "handled" else snapshot["running"][0]["held_park"]
    assert saved["admitted_dispatch_mark"] == phase and saved["before_task_start"] is True

    def change_claim(current):
        if case == "missing-mark":
            return {key: value for key, value in current.items() if key != "admitted_dispatch_mark"}
        if case == "body-started":
            return {**current, "started_at": "2026-12-14T12:00:00+00:00"}
        return {**current, "admitted_dispatch_mark": "different-physical-handoff",
                "admitted_dispatch_attempt": 2 if case == "newer-attempt" else 1}

    stale = case in {"missing-mark", "other-phase", "newer-attempt", "body-started"}
    if stale:
        newer = task_store.patch_document(pool.root, "held", change_claim)
    assert _restore_in_a_new_process(pool, monkeypatch) == []
    if case == "owner-stop":
        assert workers.PENDING == [] and active_intent(pool.root, "held")["source"] == "owner_stop"
        return
    [parked] = workers.PENDING
    assert parked["_budget_pause"]["before_task_start"] and parked["_execution_handoff_sec"] == 2.5
    spare(2)
    workers.assign_tasks()
    assert len(sent) == 1, "Restart alone must not lift a Pause"
    outcome = queue.resume_budget_paused_task("held")
    if stale:
        assert (outcome["ok"], outcome["error"]) == (False, "dispatch_outcome_unknown"), outcome
        workers.assign_tasks()
        assert len(sent) == 1 and parked["_project_admission_restore_hold"]
        current = load_task_result(pool.root, "held", strict=True)
        assert current["status"] == newer["status"] and current.get("resource_limit") == newer.get("resource_limit")
        assert current.get("admitted_dispatch_mark") == newer.get("admitted_dispatch_mark")
        return
    assert outcome["ok"] and outcome["owner_pause_released"], outcome
    if case == "later-claim":
        with queue._queue_lock:
            task_admission.revalidate_project_holds()
        assert not parked.get("_project_admission_restore_hold")
        task_store.patch_document(pool.root, "held", change_claim)
        workers.assign_tasks()
        assert len(sent) == 1 and workers.PENDING == [parked], "next mark must compare the returned one in its write"
        return
    workers.assign_tasks()
    [_, again] = sent
    final = load_task_result(pool.root, "held", strict=True)
    assert final["admitted_dispatch_mark"] == again["_phase_generation"] != phase
    assert again["_attempt"] == final["admitted_dispatch_attempt"] == 1 and again["_execution_consumed_sec"] == 2.5
    assert {key: again[key] for key in ("id", "text", "workspace_root", "_project_admission", "execution_timeout_sec")} == {
        key: first[key] for key in ("id", "text", "workspace_root", "_project_admission", "execution_timeout_sec")}
    events_budget._handle_budget_pause(word, ctx)  # drained from the previous physical handoff, same attempt integer
    assert workers.PENDING == [] and workers.RUNNING["held"]["phase_generation"] == again["_phase_generation"]
    assert not pool.kills and not _done(pool, "held")


@pytest.mark.parametrize("door", ["restart", "stopped", "minted"])
def test_the_owners_restart_keeps_a_held_pre_start_pause_for_the_restore(pool, monkeypatch, door):
    """The owner's real Restart (``server_restart._stop_owned_work``) over a carrier whose root died with its Job
    unconfirmed while its pre-start owner Pause waits on its row: as for the row the handler would already have parked,
    the Restart mints that row no cancel intent, keeps it for the next boot, and the restore parks it. An owner Stop
    accepted before the Restart still owns the row ("stopped"). Negative control ("minted"): a census that counts the
    row mints the Restart's own intent, which the restore obeys as a Stop: the paused input is lost."""
    from ouroboros.cancel_intents import active_intent, request_cancel
    from ouroboros.queue_observation import load_queue_document
    from supervisor import events_budget, queue, queue_publication, worker_health
    from tests.test_restart_retention import _restart_door

    held = _slot(pool, 1, "held", job=_WorkerJobDouble())  # its root is gone and its Job unconfirmed: it settles
    event, _row = _late_pause(pool, monkeypatch, "held", exact=False)
    events_budget._handle_budget_pause({**event, "worker_id": 1}, _supervisor_ctx(pool.root, workers, queue, [], []))
    assert len(workers.RUNNING["held"][HELD_WORDS].words) == 1 and workers.PENDING == []
    if door == "stopped":
        request_cancel(pool.root, "held", reason="owner stop", source="owner_stop")
    with monkeypatch.context() as patch:
        if door == "minted":
            patch.setattr(worker_health, "zero_dispatch_ids", lambda *_args: set())
        stopped = _restart_door(pool.root, monkeypatch, workers)
    assert stopped == (["held"] if door == "minted" else [])
    assert workers.WORKERS[1] is held and held.stop_claimed and workers.RUNNING["held"][RETAINED_FOR_BOOT]
    assert _done(pool, "held") == [] and pool.kills == [] and workers.PENDING == []
    assert queue.persist_queue_snapshot(reason="test_before_restart")
    saved = {row["id"]: row for row in load_queue_document(pool.root, fresh=True).get("running") or []}
    assert set(saved["held"]["held_park"]) == set(queue_publication._HELD_PARK_FACTS)  # every door saves them
    terminalized = _restore_in_a_new_process(pool, monkeypatch)
    if door == "restart":
        assert active_intent(pool.root, "held") is None
        _parked_as_its_handler_would(pool, terminalized)
        return
    assert [task["id"] for task in workers.PENDING] == [] and terminalized == []
    assert active_intent(pool.root, "held")["source"] == ("owner_stop" if door == "stopped" else "owner_restart")


def test_a_held_slot_is_no_capacity_and_no_lifecycle_path_assigns_recovers_or_replaces_it(pool):
    """Whatever clears the slot's ``reaping`` mark (a reaper's self-heal), the hold alone keeps it out of the pool's
    counts, readiness, respawn and retirement; a Job that settles later does not make it a replaceable dead slot."""
    project_job = _WorkerJobDouble()
    project = _slot(pool, 1, "work", job=project_job, alive=True)
    carrier = _slot(pool, 2, "turn", job=_WorkerJobDouble(), alive=True, lane=LANE_CONVERSATION)
    _stop()
    for slot in (project, carrier):
        affirm_ready(slot)
        slot.reaping = False
    counts = lifecycle.pool_slot_counts()
    assert (lifecycle.pool_member_count(), lifecycle.project_slots(), counts["worker_total"],
            counts["lane_carrier_total"]) == (0, [], 0, 0)
    assert not lifecycle.worker_ready(project) and not lifecycle.worker_ready(carrier)
    assert lifecycle.project_fenced(project) and lifecycle.project_fenced(carrier)
    project.proc.alive, project_job.open = False, False  # its Job settles after the stop returned
    assert lifecycle.worker_exited(project.proc)
    assert lifecycle.respawn_worker(1) is False and lifecycle.retire_worker(1, project) is False
    assert lifecycle.retire_or_replace_worker(1, project) == "" and workers.WORKERS[1] is project


def test_a_pre_queued_crash_reaper_yields_to_the_stop_holding_its_slot(pool):
    """The confirmed-dead job a health tick queued before the stop would requeue the row the stop holds (a second
    disposition): while the stop holds the slot the job is stale. The control: the same job, unheld, is current."""
    from supervisor import worker_health

    held = _slot(pool, 1, "held", job=_WorkerJobDouble())
    _stop()
    meta = workers.RUNNING["held"]
    job = {"worker": held, "task_id": "held", "meta": meta, "task": meta["task"], "worker_id": 1, "attempt": 1,
           "drive_root": str(pool.root)}
    assert worker_health._dead_job_is_current(job) is False
    held.stop_claimed = False
    assert worker_health._dead_job_is_current(job) is True


@pytest.fixture
def deadline(pool, monkeypatch):
    from supervisor import queue

    jobs = Queue()
    monkeypatch.setattr(queue, "_reap_queue", jobs)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 0)
    monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: None)

    def due():
        meta = workers.RUNNING["held"]
        meta.update(started_at=1, last_heartbeat_at=1)
        meta["task"]["deadline_at"] = "2000-01-01T00:00:00Z"
        queue.enforce_task_timeouts()

    return due, jobs


def test_a_stop_claim_beats_a_due_deadline_before_its_off_lock_teardown_confirms_the_job(pool, deadline, monkeypatch):
    job = _WorkerJobDouble()
    held = _slot(pool, 1, "held", job=job)
    due, jobs = deadline
    teardown = workers._tear_down_slots

    def tick(doomed):
        monkeypatch.setattr(workers, "_tear_down_slots", teardown)
        due()
        assert "held" in workers.RUNNING and jobs.empty() and held.busy_task_id == "held"
        teardown(doomed)

    monkeypatch.setattr(workers, "_tear_down_slots", tick)
    assert _stop() == ([PID + 1], [], [PID + 1])
    assert workers.RUNNING["held"][RETAINED_FOR_BOOT] and _done(pool, "held") == []
    job.settles_on = len(job.settles) + 1
    assert _stop() == ([PID + 1], [PID + 1], [])
    assert workers.RUNNING == {} and _done(pool, "held") == ["failed"] and jobs.empty() and pool.kills == []


@pytest.mark.parametrize("saved", [False, True], ids=["hard-deadline", "saved-answer"])
@pytest.mark.parametrize("stop_when", ["before-reaper", "during-join"])
def test_a_timeout_that_already_took_the_row_settles_it_when_the_stop_retires_its_job(
        pool, deadline, monkeypatch, stop_when, saved):
    from supervisor import task_reaper

    native = _WorkerJobDouble(settles_on=1)
    held = _slot(pool, 1, "held", job=native)
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    assert timeout_job["worker"] is held and workers.RUNNING == {} and held.busy_task_id == "held"
    assert held.detached_row is timeout_job["meta"] and held.reaping and lifecycle.settling(held)
    if saved:
        write_task_result(pool.root, "held", STATUS_COMPLETED, result="saved answer")
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)
    monkeypatch.setattr("supervisor.cancel_publication._audit_delegated_runs_on_kill",
                        lambda *_a, **_kw: {"unreconciled": []})
    monkeypatch.setattr("ouroboros.tools.services.archive_task_service_logs", lambda *_a, **_kw: None)
    monkeypatch.setattr(task_reaper, "_incident_chat_id", lambda *_a: None)

    def stop_and_replace(**_kw):
        monkeypatch.setattr(held.proc, "join", lambda **_kwargs: None)
        assert _stop() == ([PID + 1], [PID + 1], []) and _done(pool, "held") == []
        _slot(pool, 1, "unrelated")  # the retired slot number no longer names the timeout's process

    if stop_when == "before-reaper":
        stop_and_replace()
    else:
        monkeypatch.setattr(held.proc, "join", stop_and_replace)
    task_reaper.reap_timed_out_task(timeout_job)
    expected = "completed" if saved else "failed"
    assert _status(pool, "held") == expected and _done(pool, "held") == [expected]
    result = load_task_result(pool.root, "held")
    assert (result["result"] == "saved answer" if saved else result["reason_code"] == "deadline"), result
    assert workers.WORKERS[1].busy_task_id == "unrelated" and pool.kills == [] and workers.PENDING == []
    assert held.busy_task_id is None and held.detached_row is None  # the reaper's proof released the retired slot


def test_a_timeout_job_whose_row_the_rail_already_took_still_owns_its_task_beside_a_held_slot(pool, deadline):
    """The hold also refuses replacement while the timeout's exact slot has not yet been removed."""
    from supervisor import queue, task_reaper

    job = _WorkerJobDouble()
    held = _slot(pool, 1, "held", job=job)
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    _stop()
    assert lifecycle.stop_held(held) and task_reaper._timeout_job_is_current(timeout_job, queue, workers)
    job.open = False  # its Job settles once the reaper's own join has run
    assert lifecycle.respawn_worker(1, expected_worker=held) is False and workers.WORKERS[1] is held


def test_a_retired_timeout_cannot_settle_over_the_same_tasks_new_attempt(pool, deadline, monkeypatch):
    from supervisor import task_reaper

    _slot(pool, 1, "held", job=_WorkerJobDouble(settles_on=1))
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    assert _stop() == ([PID + 1], [PID + 1], [])
    later = _slot(pool, 2, "held", job=_WorkerJobDouble())
    workers.RUNNING["held"]["attempt"] = workers.RUNNING["held"]["task"]["_attempt"] = 2
    monkeypatch.setattr(task_reaper, "_kill_and_confirm_worker_dead",
                        lambda *_a: pytest.fail("a stale timeout cannot request teardown"))
    task_reaper.reap_timed_out_task(timeout_job)
    assert later.busy_task_id == "held" and _status(pool, "held") == "running" and _done(pool, "held") == []


def test_the_update_stop_never_reports_a_late_probe_or_a_failed_start_child_as_a_stopped_writer(pool):
    """``kill_workers_for_update`` probes each Job once more after its stop. A Job that settles only in that probe was
    held by the stop (its row unsettled), and a failed start's gated child is held by no slot, in its Job or, its Job
    refused at its gate, in none (its spawn asked its own handle): none is a stopped writer, so the update stays refused
    (``survivors``) and the owner's Restart settles them. The control: a jobless one whose own handle has proven its end
    since is no survivor and is carried no more. No PID is signalled."""
    late = _WorkerJobDouble(settles_on=3)  # the stop's teardown and survivor sweep settle twice; the probe is the third
    held = _slot(pool, 1, "held", job=late)
    child = workers.Worker(wid=9, proc=_Proc(PID + 9, alive=True, job=_WorkerJobDouble()), in_q=None)
    lone = workers.Worker(wid=8, proc=_Proc(PID + 8, alive=True), in_q=None)  # alive after its own handle's kill
    gone = workers.Worker(wid=7, proc=_Proc(PID + 7), in_q=None)  # carried alive, ended since
    for slot in (lone, gone):
        slot.proc._ouroboros_gate_only = True  # as the spawn marks it (``spawn_worker_process``)
    workers._UNCONFIRMED_EXITS.extend([child, lone, gone])
    survivors = lifecycle.kill_workers_for_update(result_reason="update", preserve_running_task_ids=set())
    assert survivors == [f"worker:{PID + 1}:held", f"worker:{PID + 9}:failed_start", f"worker:{PID + 8}:failed_start"]
    assert late.settled and workers.WORKERS[1] is held and workers.RUNNING["held"][RETAINED_FOR_BOOT] is True
    assert _status(pool, "held") == "running" and _done(pool, "held") == []
    assert workers._UNCONFIRMED_EXITS == [child, lone] and pool.kills == [] and lone.proc.terminated == 0


@pytest.mark.parametrize("settles", [False, True], ids=["job-unconfirmed", "job-settled"])
def test_an_uninstalled_replacement_carries_its_unconfirmed_child_though_its_channel_close_fails(
        pool, monkeypatch, settles):
    """A replacement whose slot moved on while it started is never installed: its gated child is asked by its exact
    Job and, still unconfirmed, carried before any IPC close, so a failing stop-channel close still leaves it in the
    Update census (``failed_start``) and no PID is signalled. The control: a Job that settles is not carried."""
    from supervisor import worker_chat_lane, worker_process

    def boom(*_args, **_kw):
        raise OSError("channel close failed")

    job, closed = _WorkerJobDouble(settles_on=1 if settles else None), []
    child = _Proc(PID + 30, alive=not settles, job=job)
    inbox = SimpleNamespace(close=lambda: closed.append("in_q"), cancel_join_thread=lambda: None)
    monkeypatch.setattr(worker_chat_lane, "marker_window_closed", lambda: False)
    monkeypatch.setattr(workers, "_get_ctx", lambda: SimpleNamespace(Queue=lambda: inbox))
    monkeypatch.setattr(lifecycle, "events_log_cursor", lambda: (0, 0, 0))
    monkeypatch.setattr(worker_process, "spawn_worker_process", lambda *_a, **_kw: child)
    moved_on = workers.Worker(wid=3, proc=_Proc(PID + 31), in_q=None)  # no longer the table's slot 3
    with monkeypatch.context() as failing:
        failing.setattr(worker_process, "close_worker_stop_channel", boom)
        assert lifecycle._spawn_worker_slot(3, moved_on) is False
    assert workers.WORKERS == {} and job.requests == 1 and closed == ["in_q"] and child.terminated == 0
    assert [slot.proc for slot in workers._UNCONFIRMED_EXITS] == ([] if settles else [child])
    survivors = lifecycle.kill_workers_for_update(result_reason="update", preserve_running_task_ids=set())
    assert survivors == ([] if settles else [f"worker:{PID + 30}:failed_start"]) and pool.kills == []


@pytest.mark.parametrize("failing", ["close_worker_stop_channel", "worker_exited"])
def test_a_failing_rollback_step_never_drops_a_childs_custody_or_the_next_childs_rollback(pool, monkeypatch, failing):
    """A failed start ends each child by its exact Job and carries one that stays unconfirmed (``_UNCONFIRMED_EXITS``, it
    holds no slot). One step raising, the stop channel's close or the exit read (unknown is unconfirmed), changes neither
    that custody nor the rollback of the next child."""
    from supervisor import worker_process

    def boom(*_args, **_kw):
        raise OSError("step failed")

    monkeypatch.setattr(lifecycle if failing == "worker_exited" else worker_process, failing, boom)
    jobs = [_WorkerJobDouble(), _WorkerJobDouble()]
    slots = [workers.Worker(wid=i, proc=_Proc(PID + 40 + i, job=job), in_q=None) for i, job in enumerate(jobs)]
    lifecycle.rollback_worker_start(slots)
    assert workers._UNCONFIRMED_EXITS == slots and [job.requests for job in jobs] == [1, 1]
    assert [slot.proc.terminated for slot in slots] == [0, 0]


@pytest.mark.parametrize("appeared", [False, True], ids=["spawn-refused", "pool-appeared"])
def test_both_failed_start_rollbacks_end_a_child_by_its_job_and_carry_it_while_unconfirmed(pool, monkeypatch, appeared):
    """``spawn_workers`` rolls its children back when a later child's spawn fails and when a pool member appeared during
    the start: a gated child is asked by its exact Job, never ``terminate()``d, and carried while unconfirmed; a plain
    child is terminated and, as before, not carried."""
    import supervisor.worker_process as wp
    from supervisor import conversation_lane

    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", [""])
    monkeypatch.setattr(workers, "_CTX", None)  # ``spawn_workers`` rebinds it: restored at teardown
    monkeypatch.setattr(workers, "mp", SimpleNamespace(get_context=lambda _method: SimpleNamespace(Queue=SimpleNamespace)))
    monkeypatch.setattr(workers, "events_log_cursor", lambda: (0, 0, 0))
    monkeypatch.setattr(workers, "event_queue_generation", lambda: "gen")
    monkeypatch.setattr(workers, "append_jsonl", lambda *a, **k: True)
    job, children = _WorkerJobDouble(), []

    def spawn(_ctx, wid, *_args, **_kw):
        if wid == 1 and not appeared:
            raise OSError("fork refused")
        children.append(_Proc(PID + 50 + wid, alive=True, job=job if wid == 0 else None))
        if wid == 1:
            workers.WORKERS[7] = object()  # a pool member appeared while the start ran off the queue lock
        return children[-1]

    monkeypatch.setattr(wp, "spawn_worker_process", spawn)
    with pytest.raises(RuntimeError if appeared else OSError):
        workers.spawn_workers(2)
    gated, *plain = children
    assert [slot.proc for slot in workers._UNCONFIRMED_EXITS] == [gated] and job.requests == 1
    assert gated.terminated == 0 and [proc.terminated for proc in plain] == [1] * len(plain)


@pytest.fixture
def door(pool, monkeypatch):
    """Health's death door over the real queue: the reaper's queue a ``Queue`` here, the slot's replacement a recorder
    that installs an idle slot of the same lane (as ``respawn_worker`` would), no spawn grace, no review owner."""
    from supervisor import queue, task_reaper, worker_health

    jobs, respawned = Queue(), []
    monkeypatch.setattr(queue, "_reap_queue", jobs)
    monkeypatch.setattr(task_reaper, "reap_queue", jobs)
    monkeypatch.setattr(worker_health, "_DEATHS_RECORDED", {})
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(task_reaper, "_deferred_reap_jobs", [])
    monkeypatch.setattr(workers, "_LAST_SPAWN_TIME", 0)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)

    def respawn(wid, expected_worker=None, **_kw):
        respawned.append(wid)
        workers.WORKERS[wid] = workers.Worker(wid=wid, proc=_Proc(PID + 20 + wid, alive=True), in_q=None,
                                              lane=getattr(expected_worker, "lane", LANE_PROJECT))

    monkeypatch.setattr(workers, "respawn_worker", respawn)
    return SimpleNamespace(jobs=jobs, respawned=respawned)


@pytest.mark.parametrize("exact", [False, True], ids=["before-dispatch", "exact-pause"])
def test_a_dead_gated_workers_pause_waits_for_its_job_then_parks_its_row_once(pool, door, monkeypatch, exact):
    """Health captures a dead gated slot before draining its words. A Pause it sent meanwhile is held on its row,
    unread and unpublished, while its Job runs on: no PENDING (no Resume), no crash retry, no replacement. The death
    door then proves the end and replaces only the slot; health re-sends the Pause, which parks the row once."""
    from supervisor import events, events_budget, queue, worker_health
    from supervisor.task_reaper import TerminalFileRecoveryPending

    job = _WorkerJobDouble()
    slot = _slot(pool, 1, "late", job=job, lane=LANE_CONVERSATION)
    event, row = _late_pause(pool, monkeypatch, "late", exact)
    ctx = _supervisor_ctx(pool.root, workers, queue, [], [])
    workers.ensure_workers_healthy()  # the tick captures the death before it drains
    dead = door.jobs.get_nowait()
    events_budget._handle_budget_pause({**event, "worker_id": 1}, ctx)
    assert workers.PENDING == [] and slot.busy_task_id == "late" and workers.RUNNING["late"][HELD_WORDS]
    with pytest.raises(TerminalFileRecoveryPending, match="Job has not settled"):
        worker_health.recover_confirmed_dead_worker(dead)
    worker_health._resend_settled_words()  # its carrier still settles: nothing goes back
    assert workers.PENDING == [] and door.respawned == [] and HELD_WORDS in workers.RUNNING["late"]
    job.settles_on = len(job.settles) + 1
    worker_health.recover_confirmed_dead_worker(dead)
    assert door.respawned == [1] and workers.PENDING == [] and "late" in workers.RUNNING  # the slot alone
    worker_health._resend_settled_words()
    word = pool.events[-1]
    assert word[HELD_WORD_TICKET] and word["type"] == "budget_pause"
    events.dispatch_event(word, ctx)
    events.dispatch_event(word, ctx)  # a duplicated ticket has no receiver now
    assert workers.RUNNING == {} and pool.kills == [] and _done(pool, "late") == []
    [parked] = workers.PENDING
    assert (parked["id"], parked["_attempt"]) == ("late", 1)  # no second physical attempt
    if exact:
        assert parked["_budget_pause"]["checkpoint"]["pause_id"] == row["pause_id"]
    else:
        assert parked["_budget_pause"]["before_task_start"]


@pytest.mark.parametrize("delivery", ["prepared", "needs-files", "superseded-after-files"])
def test_a_dead_gated_workers_answer_waits_for_its_job_and_the_door_writes_nothing_over_it(
        pool, door, finish, monkeypatch, delivery):
    """Its answer (``task_done``) drained after the capture waits on the row like a Pause; once the Job settles the
    death door replaces only the slot (no crash terminal, no retry) and health re-sends that very answer once."""
    from ouroboros import headless
    from supervisor import events, events_task_done, worker_health
    from supervisor.task_reaper import TerminalFileRecoveryPending

    finish.slot.proc.alive, finish.slot.proc.exitcode = False, 1
    answer = {**finish.answer, "ts": "2026-12-13T12:34:56+00:00"}
    if delivery != "prepared":
        answer.pop("_files_prepared_attempt")
    workers.ensure_workers_healthy()
    dead = door.jobs.get_nowait()
    events_task_done._handle_task_done(dict(answer), finish.ctx)
    row = workers.RUNNING["late"]
    assert list(row[HELD_WORDS].words) == [answer] and _done(pool, "late") == []
    with pytest.raises(TerminalFileRecoveryPending, match="Job has not settled"):
        worker_health.recover_confirmed_dead_worker(dead)
    finish.job.settles_on = len(finish.job.settles) + 1
    worker_health.recover_confirmed_dead_worker(dead)  # its next read settles the Job
    assert door.respawned == [1] and not workers.PENDING and workers.RUNNING["late"] is row
    other_slot = _slot(pool, 1, "other", alive=True)  # another task now owns the original slot number
    other = workers.RUNNING["other"]
    worker_health._resend_settled_words()
    ticket = _ticket(pool, "late", "task_done")
    assert _done(pool, "late") == [] and _logged_done(pool, "late") == 0 and finish.pushed == []
    worker_health._resend_settled_words()
    assert pool.events == [ticket]
    if delivery != "prepared":
        prepared = []
        monkeypatch.setattr(headless, "prepare_terminal_task_files", lambda _root, task:
                            prepared.append(task["id"]) or {"terminal_source_present": True})
        events.dispatch_event(ticket, finish.ctx)
        events.dispatch_event(ticket, finish.ctx)
        assert _logged_done(pool, "late") == 0 and finish.pushed == [] and not prepared
        worker_health.retry_terminal_file_recoveries()
        worker_health._recover_terminal_files(door.jobs.get_nowait())
        assert prepared == ["late"] and pool.events == [ticket] and finish.pushed == []
        assert row[HELD_WORDS].carrier is finish.slot
        worker_health._resend_settled_words()
        ticket = _ticket(pool, "late", "task_done")
    if delivery == "superseded-after-files":
        # Change the row AFTER the return ticket is enqueued. Even an equal attempt stamp is not its owner.
        newer = {**row, "worker_id": 2}
        newer.pop(HELD_WORDS)
        workers.RUNNING["late"] = newer
        events.dispatch_event(ticket, finish.ctx)
        events.dispatch_event(ticket, finish.ctx)
        assert workers.RUNNING == {"other": other, "late": newer} and workers.RUNNING["late"] is newer
        assert finish.pushed == [] and finish.cleared == finish.settled == [] and _logged_done(pool, "late") == 0
    else:
        events.dispatch_event(ticket, finish.ctx)
        events.dispatch_event(ticket, finish.ctx)
        assert workers.RUNNING == {"other": other} and _logged_done(pool, "late") == 1
        assert len(finish.pushed) == 1 and finish.cleared == finish.settled == ["late"]
        assert finish.pushed[0]["ts"] == answer["ts"]
    assert workers.RUNNING["other"] is other and workers.WORKERS[1] is other_slot and other_slot.busy_task_id == "other"
    assert not workers.PENDING and not pool.kills and _status(pool, "late") == "completed"
    assert _status(pool, "other") == "running" and _done(pool, "late") == []


def _queued_pause_of_ended_job(pool, door, event):
    from supervisor import events_budget, queue, worker_health

    workers.ensure_workers_healthy()
    dead = door.jobs.get_nowait()
    ctx = _supervisor_ctx(pool.root, workers, queue, [], [])
    events_budget._handle_budget_pause({**event, "worker_id": 1}, ctx)
    job = dead["worker"].proc._ouroboros_worker_job
    job.settles_on = len(job.settles) + 1
    worker_health.recover_confirmed_dead_worker(dead)
    worker_health._resend_settled_words()
    return ctx, pool.events[-1]


@pytest.mark.parametrize("kind", ["budget_pause", "task_done"])
@pytest.mark.parametrize("bound", ["count", "time"])
def test_a_dead_workers_word_waits_through_a_real_bounded_event_pass(pool, door, monkeypatch, request, kind, bound):
    """A word is already accepted by the bus, not by RUNNING. Recover from inside the earlier handler: the time
    cut has taken the unserved word out of the queue, while the count cut has left it queued. The Job ends before
    this check in either case. No replacement or replay before the payload reaches the original row."""
    from ouroboros import server_liveness
    from supervisor import events, queue, worker_health
    from supervisor.event_observation import ObservedEventQueue
    from supervisor.log_addressing import TurnEventQueue
    from supervisor.task_reaper import TerminalFileRecoveryPending

    if kind == "task_done":
        finish = request.getfixturevalue("finish")
        slot, ctx, word = finish.slot, finish.ctx, finish.answer
        slot.proc.alive, slot.proc.exitcode = False, 1
    else:
        slot = _slot(pool, 1, "late", job=_WorkerJobDouble(), lane=LANE_CONVERSATION)
        ctx = _supervisor_ctx(pool.root, workers, queue, [], [])
        word, _ = _late_pause(pool, monkeypatch, "late", exact=False)
        assert "worker_id" not in word  # the direct Presence-style producer stamps its phase, not a slot
    slot.proc._ouroboros_worker_job.settles_on = 1
    row = workers.RUNNING["late"]
    row["phase_generation"] = "own-handoff"
    key, bus = ("late", "own-handoff"), ObservedEventQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda **_kw: bus)
    workers.ensure_workers_healthy()
    dead = door.jobs.get_nowait()
    clock = [0.0]
    monkeypatch.setattr(server_liveness, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_EVENTS", 1 if bound == "count" else 5)
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 1.0)

    def earlier(_evt, _ctx):
        assert bus.qsize() == (1 if bound == "count" else 0)
        assert bus.delivery_outstanding(key)
        with pytest.raises(TerminalFileRecoveryPending, match="delivery is outstanding"):
            worker_health.recover_confirmed_dead_worker(dead)
        assert lifecycle.worker_exited(slot.proc)  # receipt waits, not native teardown
        assert workers.RUNNING["late"] is row and HELD_WORDS not in row
        assert workers.PENDING == [] and not door.respawned
        clock[0] += 2.0

    monkeypatch.setitem(events.EVENT_HANDLERS, "test_earlier_worker_event", earlier)
    bus.put({"type": "test_earlier_worker_event"})
    TurnEventQueue(bus, "late", 0, phase_generation=key[1], telemetry_only=True).put(dict(word))

    def drain():
        return server_liveness.drain_worker_events(bus, ctx, [clock[0], {}, 0, None], on_restart=lambda *_: None)

    assert drain() is True and bus.qsize() == 1 and bus.delivery_outstanding(key)
    drain()
    assert not bus.delivery_outstanding(key) and row[HELD_WORDS].words[0]["phase_generation"] == key[1]
    worker_health.recover_confirmed_dead_worker(dead)
    assert door.respawned == [1] and workers.RUNNING["late"] is row and not workers.PENDING
    spare = workers.WORKERS[1]
    worker_health._resend_settled_words()
    drain()
    assert workers.WORKERS[1] is spare and workers.RUNNING == {} and not pool.kills
    if kind == "task_done":
        assert _status(pool, "late") == "completed" and _logged_done(pool, "late") == 1
    else:
        [parked] = workers.PENDING
        assert (parked["id"], parked["_attempt"]) == ("late", 1)
        assert parked["_budget_pause"]["physical_calls"] == 0 and not _logged_done(pool, "late")
    bus.put({**word, "phase_generation": key[1]})  # already ended: neither a standalone park nor a second terminal
    drain()
    assert _logged_done(pool, "late") == (kind == "task_done")


@pytest.mark.parametrize("failure", ["result", "intent", "intent-then-stop"])
def test_an_unreadable_held_pause_retries_only_its_authority_read(pool, door, monkeypatch, failure):
    from ouroboros import cancel_intents, task_results
    from ouroboros.store import StoreBusy
    from supervisor import events, queue, worker_health

    _slot(pool, 1, "held", job=_WorkerJobDouble())
    event, _ = _late_pause(pool, monkeypatch, "held", exact=False)
    ctx, ticket = _queued_pause_of_ended_job(pool, door, event)
    other_slot = _slot(pool, 1, "other", alive=True)
    other, row = workers.RUNNING["other"], workers.RUNNING["held"]
    held, reads = row[HELD_WORDS], []

    def busy(root, task_id, *, strict=False):
        assert not queue._queue_lock._is_owned()
        reads.append((root, task_id, strict))
        if failure == "result":
            raise StoreBusy("read busy", reason="contention")
        raise cancel_intents.CancelIntentProjectionCorrupt("cannot read intent")

    with monkeypatch.context() as observation:
        if failure == "result":
            observation.setattr(task_results, "load_task_result", busy)
        else:
            observation.setattr(cancel_intents, "has_active_intent", busy)
        events.dispatch_event(ticket, ctx)
        events.dispatch_event(ticket, ctx)  # the unreadable observation spent this ticket, not the event
    assert reads == [(pool.root, "held", True)] and workers.RUNNING["held"] is row
    assert not workers.PENDING and _status(pool, "held") == "running" and list(held.words) == [{**event, "worker_id": 1}]
    if failure.endswith("-stop"):
        cancel_intents.request_cancel(pool.root, "held", reason="owner stop", source="owner_stop")
    worker_health._resend_settled_words()
    retry = _ticket(pool, "held", "budget_pause")
    assert retry != ticket
    events.dispatch_event(ticket, ctx)
    assert not workers.PENDING
    events.dispatch_event(retry, ctx)
    events.dispatch_event(retry, ctx)
    if failure.endswith("-stop"):
        from supervisor import cancel_publication

        assert not workers.PENDING and not held.words and _status(pool, "held") == "running"
        assert workers.RUNNING["held"] is row and row[HELD_WORDS] is held
        assert cancel_intents.active_intent(pool.root, "held")["source"] == "owner_stop"
        monkeypatch.setattr(cancel_publication, "_audit_delegated_runs_on_kill", lambda *_a, **_kw: {"unreconciled": []})
        monkeypatch.setattr(cancel_publication, "_deliver_on_miss", lambda *_a, **_kw: True)
        with monkeypatch.context() as result_write:
            result_write.setattr(task_results, "write_task_result", lambda *_a, **_kw: (_ for _ in ()).throw(
                StoreBusy("Stop result not saved", reason="contention")))
            assert queue.cancel_task_custody("held") == queue.CANCEL_FAILED
        worker_health._resend_settled_words()
        assert workers.RUNNING["held"] is row and not _done(pool, "held") and pool.events[-1] == retry
        assert queue.cancel_task_custody("held") == queue.CANCEL_CANCELLED
        assert "held" not in workers.RUNNING and _done(pool, "held") == ["cancelled"]
        assert cancel_intents.active_intent(pool.root, "held") is None
    else:
        assert "held" not in workers.RUNNING
        _parked_as_its_handler_would(pool, [])
    assert workers.RUNNING["other"] is other and workers.WORKERS[1] is other_slot and other_slot.busy_task_id == "other"
    assert not pool.kills


def test_a_stop_that_finds_a_real_terminal_offers_its_held_row_once(pool, door, finish, monkeypatch):
    from ouroboros.cancel_intents import active_intent, request_cancel
    from supervisor import events, queue, worker_health

    finish.slot.proc.alive, finish.slot.proc.exitcode = False, 1
    word, _ = _late_pause(pool, monkeypatch, "late", exact=False)
    _ctx, pause_ticket = _queued_pause_of_ended_job(pool, door, word)
    request_cancel(pool.root, "late", reason="owner stop", source="owner_stop", allow_settled_target=True)
    monkeypatch.setattr("supervisor.task_lifecycle._reconcile_delegated_runs_on_kill", lambda *_a: [])
    monkeypatch.setattr("supervisor.task_lifecycle._deliver_on_miss", lambda *_a, **_kw: True)
    assert queue.cancel_task_custody("late") == queue.CANCEL_ALREADY_SETTLED
    events.dispatch_event(pause_ticket, finish.ctx)
    worker_health._resend_settled_words()
    ticket = _ticket(pool, "late", "task_done")
    events.dispatch_event(ticket, finish.ctx)
    worker_health.retry_terminal_file_recoveries()
    worker_health._recover_terminal_files(door.jobs.get_nowait())
    worker_health._resend_settled_words()
    terminal = _ticket(pool, "late", "task_done")
    events.dispatch_event(terminal, finish.ctx)
    events.dispatch_event(terminal, finish.ctx)
    assert workers.RUNNING == {} and not workers.PENDING and not pool.kills and not _done(pool, "late")
    assert load_task_result(pool.root, "late")["result"] == "done" and active_intent(pool.root, "late") is None
    assert _logged_done(pool, "late") == 1


def test_a_held_words_handler_fault_cannot_retry_after_possible_effects(pool, door, monkeypatch):
    from supervisor import events, worker_health

    _slot(pool, 1, "held", job=_WorkerJobDouble())
    event, _ = _late_pause(pool, monkeypatch, "held", exact=False)
    ctx, ticket = _queued_pause_of_ended_job(pool, door, event)
    effects, errors = [], []

    def fault(word, _ctx):
        effects.append(dict(word))
        raise OSError("an effect may already have landed")

    monkeypatch.setitem(events.EVENT_HANDLERS, "budget_pause", fault)
    ctx.append_jsonl = lambda _path, row: errors.append(row)
    events.dispatch_event(ticket, ctx)
    events.dispatch_event(ticket, ctx)
    worker_health._resend_settled_words()
    assert effects == [{**event, "worker_id": 1}] and [row["type"] for row in errors] == ["worker_event_handler_error"]
    assert pool.events == [ticket] and workers.RUNNING["held"][HELD_WORDS] and not workers.PENDING and not pool.kills


@pytest.mark.parametrize("stop", [False, True], ids=["restore", "owner-stop"])
def test_a_busy_held_pause_read_keeps_the_saved_snapshot_until_decided(pool, door, monkeypatch, stop):
    from ouroboros import cancel_intents, task_results
    from ouroboros.store import StoreBusy
    from supervisor import queue, worker_health

    _slot(pool, 1, "held", job=_WorkerJobDouble())
    event, _ = _late_pause(pool, monkeypatch, "held", exact=False)
    _queued_pause_of_ended_job(pool, door, event)
    assert queue.persist_queue_snapshot(reason="test_before_restart")
    original = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    monkeypatch.setattr(queue, "PRIOR_DIRECT_ROOTS", {})  # no prior boot retry for the synthetic generation
    reads = []

    def busy(_root, task_id, *, strict=False):
        reads.append((task_id, strict))
        assert not queue._queue_lock._is_owned()
        raise StoreBusy("cannot inspect the held pause's result", reason="contention")

    with monkeypatch.context() as observation:
        # Isolate the observation AFTER other pause classification. The boot must not fall through to its fence.
        real = task_results.load_task_result

        def held_preflight(canonical, root, task_id):
            with monkeypatch.context() as only_read:
                only_read.setattr(task_results, "load_task_result", busy)
                return stopped(canonical, root, task_id)

        stopped = worker_health.held_pause_stopped
        observation.setattr(worker_health, "held_pause_stopped", held_preflight)
        assert _restore_in_a_new_process(pool, monkeypatch) == [] and not workers.PENDING
        assert queue.persist_queue_snapshot(reason="test_read_still_busy") is False
        assert len(reads) >= 2 and set(reads) == {("held", True)} and task_results.load_task_result is real
        assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == original
        assert cancel_intents.active_intent(pool.root, "held") is None
    if stop:
        cancel_intents.request_cancel(pool.root, "held", reason="owner stop", source="owner_stop")
    assert queue.persist_queue_snapshot(reason="test_authority_readable") is True
    assert "retry_pausing_envelopes" not in queue.PRIOR_DIRECT_ROOTS and not pool.kills
    if stop:
        assert not workers.PENDING and cancel_intents.active_intent(pool.root, "held")["source"] == "owner_stop"
    else:
        _parked_as_its_handler_would(pool, [])
        assert cancel_intents.active_intent(pool.root, "held") is None


@pytest.mark.parametrize("rail,stopped", [("owner", False), ("budget", False), ("owner", True), ("unknown", False)])
def test_restart_between_enqueue_and_delivery_keeps_only_proven_pauses(pool, door, monkeypatch, rail, stopped):
    """Run the real stop/restore while the settled word waits behind other events. A send is not a park."""
    from ouroboros.cancel_intents import active_intent, request_cancel
    from ouroboros.queue_observation import load_queue_document
    from supervisor import events, queue, worker_health
    from tests.test_restart_retention import _restart_door

    slot = _slot(pool, 1, "held", job=_WorkerJobDouble())
    if rail == "owner":
        event, _ = _late_pause(pool, monkeypatch, "held", exact=False)
    else:  # ``agent.handle_task``'s queued zero-physical-call budget rail, not a pre-start owner Pause
        event = {"type": "budget_pause", "task_id": "held", "resource_limit": {
            "scope": "root", "root_task_id": "held", "physical_calls": 0 if rail == "budget" else None,
            "status": "paused_before_dispatch", "replay_safe": rail == "budget", "auto_resume": False,
            "resume_policy": "explicit"}}
    event["task"] = {"text": "the raw word's own text"}
    ctx, ticket = _queued_pause_of_ended_job(pool, door, event)
    assert workers.WORKERS[1] is not slot and slot.busy_task_id is None and workers.PENDING == []
    count = len(pool.events)
    worker_health._resend_settled_words()
    assert len(pool.events) == count  # another health tick never duplicates its queued word
    replacement = workers.WORKERS[1].proc  # end the isolated spare via a Job double, not the PID lane
    replacement.alive, replacement.exitcode = False, 0
    replacement._ouroboros_worker_job = _WorkerJobDouble(settles_on=1)
    if stopped:
        request_cancel(pool.root, "held", reason="owner stop", source="owner_stop")
    stopped_ids = _restart_door(pool.root, monkeypatch, workers)
    assert stopped_ids == (["held"] if rail == "unknown" else [])
    assert queue.persist_queue_snapshot(reason="test_before_restart")
    [saved] = load_queue_document(pool.root, fresh=True)["running"]
    assert ("held_park" in saved) == (rail != "unknown")
    assert "the raw word's own text" not in queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8")
    terminalized = _restore_in_a_new_process(pool, monkeypatch)
    events.dispatch_event(ticket, ctx)  # old-generation ticket means nothing after restore, even for the same id
    if stopped or rail == "unknown":
        assert workers.PENDING == [] and terminalized == []
        assert active_intent(pool.root, "held")["source"] == ("owner_stop" if stopped else "owner_restart")
    elif rail == "owner":
        _parked_as_its_handler_would(pool, terminalized)
    else:
        [parked] = workers.PENDING
        pause = parked["_budget_pause"]
        assert parked["_attempt"] == 1 and not pause.get("before_task_start") and pause["physical_calls"] == 0
        assert not pause["auto_resume"] and not parked.get("_budget_pause_resume") and terminalized == []
        assert queue.BUDGET_ROOT_FENCES["held"]["fence_id"] == pause["fence_id"]
        assert load_task_result(pool.root, "held")["reason_code"] == "budget_exhausted"


def test_a_stop_can_take_the_held_row_after_its_original_slot_is_gone(pool, door, monkeypatch):
    from ouroboros.cancel_intents import active_intent, request_cancel
    from supervisor import cancel_publication, events, queue

    _slot(pool, 1, "held", job=_WorkerJobDouble())
    event, _ = _late_pause(pool, monkeypatch, "held", exact=False)
    ctx, ticket = _queued_pause_of_ended_job(pool, door, event)
    spare = workers.WORKERS[1]
    monkeypatch.setattr(cancel_publication, "_audit_delegated_runs_on_kill", lambda *_a, **_kw: {"unreconciled": []})
    monkeypatch.setattr(cancel_publication, "_deliver_on_miss", lambda *_a, **_kw: True)
    request_cancel(pool.root, "held", reason="owner stop", source="owner_stop")
    assert queue.cancel_task_custody("held") == queue.CANCEL_CANCELLED
    events.dispatch_event(ticket, ctx)
    assert workers.RUNNING == {} and workers.PENDING == [] and workers.WORKERS[1] is spare
    assert _done(pool, "held") == ["cancelled"] and active_intent(pool.root, "held") is None
    assert load_task_result(pool.root, "held")["status"] == "cancelled" and pool.kills == []


def test_a_dead_slot_kept_by_memory_pressure_does_not_recapture_a_queued_pause(pool, door, monkeypatch):
    from supervisor import events, worker_health

    slot = _slot(pool, 1, "held", job=_WorkerJobDouble())
    monkeypatch.setattr(workers, "respawn_worker", lifecycle.respawn_worker)
    pressure = SimpleNamespace(memory=SimpleNamespace(pressure=True), at=0)
    monkeypatch.setattr(lifecycle.pool_admission, "read", lambda: pressure)
    event, _ = _late_pause(pool, monkeypatch, "held", exact=False)
    ctx, ticket = _queued_pause_of_ended_job(pool, door, event)
    assert workers.WORKERS[1] is slot and not slot.reaping and slot.busy_task_id is None
    workers.ensure_workers_healthy()  # another pass can see the slot, not capture the task as a crash retry
    dead = door.jobs.get_nowait()
    assert dead["task_id"] == "" and dead["meta"] is None
    worker_health.recover_confirmed_dead_worker(dead)
    events.dispatch_event(ticket, ctx)
    _parked_as_its_handler_would(pool, [])


@pytest.mark.parametrize("replacement", ["unrelated", "same-id-new-attempt"])
def test_a_held_exact_park_binds_only_its_original_acceptance_owner(pool, door, monkeypatch, replacement):
    from ouroboros.queue_observation import load_queue_document
    from supervisor import events, queue

    original = _slot(pool, 1, "late", job=_WorkerJobDouble(), alive=True)
    old_owner = {"task_attempt": 1, "pid": original.proc.pid}
    assert queue.transition_acceptance_fence(action="begin", token="first", root_task_id="late", task_id="late",
                                             pooled_owner=old_owner)["status"] == "active"
    original.proc.alive, original.proc.exitcode = False, 1
    event, row = _late_pause(pool, monkeypatch, "late", exact=True)
    ctx, ticket = _queued_pause_of_ended_job(pool, door, event)
    assert queue.persist_queue_snapshot(reason="test_before_delivery")
    [saved] = load_queue_document(pool.root, fresh=True)["acceptance_fences"]
    binding = {"pooled_owner": old_owner, **{key: row[key] for key in ("pause_id", "pause_generation", "source_ref")}}
    assert saved["paused_continuation"] == binding
    assert "paused_continuation" not in queue.ACCEPTANCE_FENCES["late"]
    new = workers.WORKERS[1]
    if replacement == "same-id-new-attempt":  # another legitimate owner withdrew the old row before the drain
        new.busy_task_id = "late"
        current = {"worker_id": 1, "attempt": 2, "task": {"id": "late", "_attempt": 2}}
        workers.RUNNING["late"] = current
        fresh = {**queue.ACCEPTANCE_FENCES["late"], "token": "new", "pooled_owner": {
            "task_attempt": 2, "pid": new.proc.pid}}
        queue.ACCEPTANCE_FENCES["late"] = fresh
        events.dispatch_event(ticket, ctx)
        assert workers.RUNNING["late"] is current and queue.ACCEPTANCE_FENCES["late"] == fresh
        assert new.busy_task_id == "late" and workers.PENDING == []
    else:
        new.busy_task_id = "another task"
        events.dispatch_event(ticket, ctx)
        assert workers.WORKERS[1] is new and new.busy_task_id == "another task"
        assert queue.ACCEPTANCE_FENCES["late"]["paused_continuation"] == binding
        assert [task["id"] for task in workers.PENDING] == ["late"] and workers.RUNNING == {}


def test_file_recovery_of_a_dead_gated_workers_row_reads_nothing_until_its_job_settles(pool, monkeypatch):
    from ouroboros import headless
    from supervisor import queue, worker_health

    job = _WorkerJobDouble()
    _slot(pool, 1, "late", job=job)
    meta, read = workers.RUNNING["late"], []
    state = meta["_terminal_file_recovery"] = {  # as health submitted it to the reaper
        "attempt": 1, "event": {"type": "task_done", "task_id": "late", "status": "completed"},
        "task": dict(meta["task"]), "in_flight": True, "event_sent": False}

    def prepare(_root, task):
        read.append(task["id"])
        return {"error": "not yet", "terminal_source_present": True}

    monkeypatch.setattr(headless, "prepare_terminal_task_files", prepare)
    monkeypatch.setattr(headless, "terminal_task_files_ready", lambda *_a: False)
    recovery = {"ctx": _supervisor_ctx(pool.root, workers, queue, [], []), "task_id": "late", "meta": meta,
                "state": state}
    worker_health._recover_terminal_files(recovery)
    assert read == [] and pool.events == [] and state["in_flight"] is False  # health may submit it again
    job.open = False  # its Job settles
    state["in_flight"] = True
    worker_health._recover_terminal_files(recovery)
    assert read == ["late"] and pool.events == []  # read now; not yet publishable, so nothing is sent
    assert state["in_flight"] is False and not state["event_sent"]


@pytest.mark.parametrize("meanwhile", ["stop-claims", "nothing"])
def test_file_recovery_sends_no_answer_for_a_carrier_that_began_settling_during_its_read(pool, monkeypatch, meanwhile):
    """A live gated slot's recovered answer is read off Q. A stop that claims the slot meanwhile keeps it unsent, as a
    carrier found settling before the read (health submits it again; the door proving the end owns the row). The
    control: a carrier still live gets its answer sent."""
    from ouroboros import headless
    from supervisor import queue, worker_health

    slot = _slot(pool, 1, "late", job=_WorkerJobDouble(), alive=True)
    write_task_result(pool.root, "late", STATUS_COMPLETED, result="done", chat_id=0, root_task_id="late")
    meta = workers.RUNNING["late"]
    state = meta["_terminal_file_recovery"] = {  # as health submitted it to the reaper
        "attempt": 1, "event": {"type": "task_done", "task_id": "late", "status": "completed"},
        "task": dict(meta["task"]), "in_flight": True, "event_sent": False}

    def prepare(_root, _task):
        slot.stop_claimed = meanwhile == "stop-claims"  # a pool stop claims the slot while its files are read
        return {"terminal_source_present": True}

    monkeypatch.setattr(headless, "prepare_terminal_task_files", prepare)
    monkeypatch.setattr(headless, "terminal_task_files_ready", lambda *_a: True)
    worker_health._recover_terminal_files({"ctx": _supervisor_ctx(pool.root, workers, queue, [], []),
                                           "task_id": "late", "meta": meta, "state": state})
    assert state["in_flight"] is False and pool.kills == []
    if meanwhile == "stop-claims":
        assert pool.events == [] and not state["event_sent"]
        return
    assert state["event_sent"] and pool.events == [{**state["event"], "_files_prepared_attempt": 1, "worker_id": 1}]


def _logged_done(pool, task_id):
    """How many ``task_done`` rows events.jsonl holds for ``task_id``: how often an answer's dispatch ran."""
    path = pool.root / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    return sum(1 for row in rows if row.get("type") == "task_done" and row.get("task_id") == task_id)


@pytest.fixture
def finish(pool, monkeypatch):
    """A live gated worker's answer (``task_done``) for its row ``late`` through the real handler; projections the
    release does not decide are no-ops and its fences recorders (``cleared``, ``settled``). ``hooks`` run once at the
    dispatch's last step before the release (``drive_finished``): what a stop or a death does in that window."""
    from ouroboros import obligations, presence_carrier
    from supervisor import events, queue

    job, hooks, cleared, settled, pushed, persisted = _WorkerJobDouble(), [], [], [], [], []
    slot = _slot(pool, 1, "late", job=job, alive=True)
    write_task_result(pool.root, "late", STATUS_COMPLETED, result="done", chat_id=0, root_task_id="late",
                      artifact_status="ready")

    def finished(*_args, **_kw):
        while hooks:
            hooks.pop(0)()

    monkeypatch.setattr(obligations, "drive_finished", finished)
    monkeypatch.setattr(queue, "clear_acceptance_fence_for_root", lambda root: cleared.append(root) or True)
    monkeypatch.setattr(presence_carrier, "settle_ended_turn", lambda turn: settled.append(turn) or False)
    monkeypatch.setattr("ouroboros.project_dialogue.append_terminal_task_projection", lambda *_a: None)
    monkeypatch.setattr("ouroboros.project_dialogue.enqueue_project_completion_summary", lambda *_a: None)
    monkeypatch.setattr(events, "_checkpoint_coop_roots_on_root_done", lambda *_a: None)
    monkeypatch.setattr(events, "_bound_project_chat_id", lambda *_a: None)
    monkeypatch.setattr("supervisor.update_merge.abort_orphaned_assisted_tx", lambda *_a: None)
    monkeypatch.setattr("supervisor.update_merge.release_assisted_writer_gate_after_task", lambda *_a: None)
    answer = {"type": "task_done", "task_id": "late", "status": "completed", "chat_id": 0, "worker_id": 1,
              "_files_prepared_attempt": 1}
    return SimpleNamespace(job=job, slot=slot, hooks=hooks, cleared=cleared, settled=settled, pushed=pushed,
                           ctx=_supervisor_ctx(pool.root, workers, queue, persisted, pushed), answer=answer)


@pytest.mark.parametrize("ends", ["stop", "death"])
def test_a_carrier_that_begins_settling_after_its_answer_was_read_keeps_its_row_until_its_end_is_proven(
        pool, door, finish, ends):
    """A stop claims the gated slot, or its root dies while its Job runs on, after the answer passed its entry check
    and before the release. The dispatch's effects ran once (one ``task_done`` logged and pushed); the row, the slot
    and the fences stay with that carrier, the release owed on the row. Once the door proving the end has acted,
    health re-sends the owed marker (plain data) and it releases that row, repeating nothing."""
    from supervisor import events, events_task_done, worker_health

    stops = []
    finish.hooks.append(lambda: stops.append(_stop()) if ends == "stop" else setattr(finish.slot.proc, "alive", False))
    events_task_done._handle_task_done(dict(finish.answer), finish.ctx)
    row = workers.RUNNING["late"]
    marker = {**finish.answer, RELEASE_OWED: {"worker_id": 1, "parent_id": "", "tree_root": "late"}}
    assert list(row[HELD_WORDS].words) == [marker]
    assert finish.slot.busy_task_id == "late" and finish.cleared == finish.settled == [] and _done(pool, "late") == []
    assert _logged_done(pool, "late") == 1 and len(finish.pushed) == 1
    if ends == "stop":
        assert stops == [([PID + 1], [], [PID + 1])]
        finish.slot.proc.alive, finish.job.settles_on = False, len(finish.job.settles) + 1
        assert _stop() == ([PID + 1], [PID + 1], [])  # it proves the end and leaves the row to its owed release
        assert workers.WORKERS == {} and list(workers.RUNNING) == ["late"]
    else:
        workers.ensure_workers_healthy()
        dead = door.jobs.get_nowait()
        finish.job.settles_on = len(finish.job.settles) + 1
        worker_health.recover_confirmed_dead_worker(dead)
        assert door.respawned == [1] and list(workers.RUNNING) == ["late"]  # the slot alone
    worker_health._resend_settled_words()
    ticket = _ticket(pool, "late", "task_done")
    assert _done(pool, "late") == [] and _logged_done(pool, "late") == 1 and len(finish.pushed) == 1
    other_slot = _slot(pool, 1, "other", alive=True)
    other = workers.RUNNING["other"]
    events.dispatch_event(ticket, finish.ctx)
    events.dispatch_event(ticket, finish.ctx)
    assert workers.RUNNING == {"other": other} and workers.RUNNING["other"] is other and not workers.PENDING
    assert finish.cleared == finish.settled == ["late"] and _done(pool, "late") == []
    assert _logged_done(pool, "late") == 1 and len(finish.pushed) == 1 and _status(pool, "late") == "completed"
    assert pool.kills == [] and workers.WORKERS[1] is other_slot and other_slot.busy_task_id == "other"


def _end_again(stops):
    """A pool stop claims the given-back carrier's slot again, its Job unconfirmed: once, so the stop's own use of a
    wrapped door (``_parking_lock``) does not stop again."""
    if not stops:
        stops.append(None)
        stops[0] = _stop()


def _tickets(pool):
    return [evt for evt in pool.events if HELD_WORD_TICKET in evt]


@pytest.mark.parametrize("again", ["before-receipt", "at-entry", "during-effects"])
def test_an_answer_whose_given_back_carrier_is_ended_again_waits_for_that_end_never_a_ticket(
        pool, finish, monkeypatch, again):
    """A Stop's custody ends the live gated carrier and its answer waits on the row; the kill fails and gives the live
    carrier back, so health sends the answer's ticket. A stop that ends it again before the receipt, at its handler's
    entry or during its effects holds it again: a ticket is no proof of an end. Before any effect the answer waits
    unread for a later ticket; after them only its release waits, owed. No ticket goes while that end is unproven;
    once the stop confirms the Job, one finishes what remained, once."""
    from supervisor import events, events_task_done, worker_health

    stops, handler = [], events.EVENT_HANDLERS["task_done"]
    finish.slot.reaping = True  # a Stop's custody kills it off Q
    events_task_done._handle_task_done(dict(finish.answer), finish.ctx)
    row = workers.RUNNING["late"]
    held = row[HELD_WORDS]
    assert list(held.words) == [finish.answer] and _logged_done(pool, "late") == 0
    finish.slot.reaping = False  # its kill failed: the live carrier is given back
    worker_health._resend_settled_words()
    ticket = _ticket(pool, "late", "task_done")

    def entered(word, ctx):
        _end_again(stops)
        return handler(word, ctx)

    if again == "before-receipt":
        _end_again(stops)
    elif again == "during-effects":
        finish.hooks.append(lambda: _end_again(stops))
    with monkeypatch.context() as entry:
        if again == "at-entry":
            entry.setitem(events.EVENT_HANDLERS, "task_done", entered)
        events.dispatch_event(ticket, finish.ctx)
        events.dispatch_event(ticket, finish.ctx)
    ran = again == "during-effects"
    marker = {**finish.answer, RELEASE_OWED: {"worker_id": 1, "parent_id": "", "tree_root": "late"}}
    assert stops == [([PID + 1], [], [PID + 1])] and finish.slot.stop_claimed and finish.slot.busy_task_id == "late"
    assert list(workers.RUNNING) == ["late"] and workers.RUNNING["late"] is row and row[HELD_WORDS] is held
    assert list(held.words) == [marker if ran else finish.answer] and (held.ticket, held.receiving) == ("", None)
    assert finish.cleared == finish.settled == [] and _logged_done(pool, "late") == len(finish.pushed) == int(ran)
    worker_health._resend_settled_words()
    assert _tickets(pool) == [ticket]
    finish.slot.proc.alive, finish.job.settles_on = False, len(finish.job.settles) + 1
    assert _stop() == ([PID + 1], [PID + 1], []) and workers.WORKERS == {} and workers.RUNNING["late"] is row
    worker_health._resend_settled_words()
    final = _ticket(pool, "late", "task_done")
    events.dispatch_event(final, finish.ctx)
    events.dispatch_event(final, finish.ctx)
    assert workers.RUNNING == {} and finish.cleared == finish.settled == ["late"] and _tickets(pool) == [ticket, final]
    assert _logged_done(pool, "late") == len(finish.pushed) == 1 and _done(pool, "late") == []
    assert pool.kills == [] and _status(pool, "late") == "completed"


@pytest.mark.parametrize(("again", "exact"), [("before-receipt", False), ("before-receipt", True), ("at-entry", False),
                                              ("at-entry", True), ("at-park", False), ("at-park", True)])
def test_a_pause_whose_given_back_carrier_is_ended_again_parks_nothing_until_that_end_is_proven(
        pool, monkeypatch, again, exact):
    """The same for its Pause: a stop ending the given-back carrier again before the receipt, at the handler's entry
    or at the park's last check (the zero-dispatch re-check, the exact park's, both under ``_parking_lock``) leaves
    the Pause unread on its row: nothing reaches PENDING (no Resume), and no ticket goes while that end is
    unproven. The stop confirming the Job lets it park the row once, its first attempt."""
    from supervisor import events, events_budget, queue, worker_health

    job = _WorkerJobDouble()
    slot = _slot(pool, 1, "held", job=job, alive=True, lane=LANE_CONVERSATION)
    event, row = _late_pause(pool, monkeypatch, "held", exact)
    word, ctx = {**event, "worker_id": 1}, _supervisor_ctx(pool.root, workers, queue, [], [])
    stops, handler, lock = [], events.EVENT_HANDLERS["budget_pause"], events_budget._parking_lock
    slot.reaping = True  # a Stop's custody kills it off Q
    events_budget._handle_budget_pause(dict(word), ctx)
    held = workers.RUNNING["held"][HELD_WORDS]
    assert list(held.words) == [word] and workers.PENDING == []
    slot.reaping = False  # its kill failed: the live carrier is given back
    worker_health._resend_settled_words()
    ticket = _ticket(pool, "held", "budget_pause")

    def entered(evt, handler_ctx):
        _end_again(stops)
        return handler(evt, handler_ctx)

    def parking():
        _end_again(stops)
        return lock()

    if again == "before-receipt":
        _end_again(stops)
    with monkeypatch.context() as patch:
        if again == "at-entry":
            patch.setitem(events.EVENT_HANDLERS, "budget_pause", entered)
        elif again == "at-park":
            patch.setattr(events_budget, "_parking_lock", parking)
        events.dispatch_event(ticket, ctx)
        events.dispatch_event(ticket, ctx)
    assert stops == [([PID + 1], [], [PID + 1])] and slot.stop_claimed and slot.busy_task_id == "held"
    assert workers.PENDING == [] and workers.RUNNING["held"][HELD_WORDS] is held and list(held.words) == [word]
    assert (held.ticket, held.receiving) == ("", None) and _done(pool, "held") == []
    worker_health._resend_settled_words()
    assert _tickets(pool) == [ticket]
    slot.proc.alive, job.settles_on = False, len(job.settles) + 1
    assert _stop() == ([PID + 1], [PID + 1], []) and workers.WORKERS == {} and list(workers.RUNNING) == ["held"]
    worker_health._resend_settled_words()
    final = _ticket(pool, "held", "budget_pause")
    events.dispatch_event(final, ctx)
    events.dispatch_event(final, ctx)
    assert workers.RUNNING == {} and pool.kills == [] and _done(pool, "held") == []
    [parked] = workers.PENDING
    assert (parked["id"], parked["_attempt"]) == ("held", 1)  # no second physical attempt
    if exact:
        assert parked["_budget_pause"]["checkpoint"]["pause_id"] == row["pause_id"]
    else:
        assert parked["_budget_pause"]["before_task_start"] and parked["_budget_pause"]["physical_calls"] == 0


@pytest.mark.parametrize("again", ["at-entry", "at-release"])
def test_an_owed_release_whose_given_back_carrier_is_ended_again_stays_owed_until_that_end_is_proven(
        pool, finish, monkeypatch, again):
    """A Stop's custody ended the carrier after its answer's effects, so only the release waits, owed; the kill
    failed and gave the live carrier back, and health sends the marker's ticket. A stop ending that carrier again at
    the marker's entry or at its release keeps the release owed and repeats no effect; once the stop confirms the
    Job, the marker releases the row once."""
    from supervisor import events, events_task_done, worker_health

    stops, handler, release = [], events.EVENT_HANDLERS["task_done"], events_task_done._release_finished_row
    finish.hooks.append(lambda: setattr(finish.slot, "reaping", True))  # a Stop's custody, after the effects
    events_task_done._handle_task_done(dict(finish.answer), finish.ctx)
    row = workers.RUNNING["late"]
    held = row[HELD_WORDS]
    marker = {**finish.answer, RELEASE_OWED: {"worker_id": 1, "parent_id": "", "tree_root": "late"}}
    assert list(held.words) == [marker] and _logged_done(pool, "late") == len(finish.pushed) == 1
    finish.slot.reaping = False  # its kill failed: the live carrier is given back
    worker_health._resend_settled_words()
    ticket = _ticket(pool, "late", "task_done")

    def entered(word, ctx):
        _end_again(stops)
        return handler(word, ctx)

    def releasing(*args, **kwargs):
        _end_again(stops)
        return release(*args, **kwargs)

    with monkeypatch.context() as patch:
        if again == "at-entry":
            patch.setitem(events.EVENT_HANDLERS, "task_done", entered)
        else:
            patch.setattr(events_task_done, "_release_finished_row", releasing)
        events.dispatch_event(ticket, finish.ctx)
        events.dispatch_event(ticket, finish.ctx)
    assert stops == [([PID + 1], [], [PID + 1])] and workers.RUNNING["late"] is row and row[HELD_WORDS] is held
    assert list(held.words) == [marker] and (held.ticket, held.receiving) == ("", None)
    assert finish.cleared == finish.settled == [] and _logged_done(pool, "late") == len(finish.pushed) == 1
    worker_health._resend_settled_words()
    assert _tickets(pool) == [ticket]
    finish.slot.proc.alive, finish.job.settles_on = False, len(finish.job.settles) + 1
    assert _stop() == ([PID + 1], [PID + 1], []) and workers.WORKERS == {} and workers.RUNNING["late"] is row
    worker_health._resend_settled_words()
    final = _ticket(pool, "late", "task_done")
    events.dispatch_event(final, finish.ctx)
    events.dispatch_event(final, finish.ctx)
    assert workers.RUNNING == {} and finish.cleared == finish.settled == ["late"]
    assert _logged_done(pool, "late") == len(finish.pushed) == 1 and _done(pool, "late") == [] and pool.kills == []


@pytest.mark.parametrize("again", ["nothing", "before-read", "during-read"])
def test_file_recovery_of_a_received_answer_reads_and_holds_only_over_its_current_carrier(
        pool, door, finish, monkeypatch, again):
    """A received held answer that still owes its files leaves its file recovery the carrier it was received from
    (``ended_carrier``), the one a failed Stop gave back live. That kept identity proves no end: a second Stop's
    custody ending the same carrier before the read or during it leaves the answer unsent and unheld, and the
    recovery comes again once that kill fails too. The control reads once and holds the answer on its row; either
    way it then finishes once over that live carrier."""
    from ouroboros import headless
    from supervisor import events, events_task_done, worker_health

    answer, read = dict(finish.answer), []
    answer.pop("_files_prepared_attempt")  # its files are still owed: the reaper reads them off Q
    finish.slot.reaping = True  # a Stop's custody kills it off Q
    events_task_done._handle_task_done(dict(answer), finish.ctx)
    finish.slot.reaping = False  # its kill failed: the live carrier is given back
    worker_health._resend_settled_words()
    first = _ticket(pool, "late", "task_done")
    events.dispatch_event(first, finish.ctx)
    row = workers.RUNNING["late"]
    state = row["_terminal_file_recovery"]
    assert state["ended_carrier"] is finish.slot and HELD_WORDS not in row and _logged_done(pool, "late") == 0

    def prepare(_root, task):
        read.append(task["id"])
        if again == "during-read" and len(read) == 1:
            finish.slot.reaping = True  # a second Stop's custody ends the same carrier while its files are read
        return {"terminal_source_present": True}

    monkeypatch.setattr(headless, "prepare_terminal_task_files", prepare)
    if again == "before-read":
        finish.slot.reaping = True  # a second Stop's custody ends it before the reaper reads
    worker_health.retry_terminal_file_recoveries()
    worker_health._recover_terminal_files(door.jobs.get_nowait())
    assert pool.events == [first] and not state["in_flight"]
    if again != "nothing":
        assert read == ([] if again == "before-read" else ["late"]) and HELD_WORDS not in row
        assert not state["event_sent"] and door.jobs.empty()
        finish.slot.reaping = False  # that kill failed too: the live carrier is given back again
        worker_health.retry_terminal_file_recoveries()
        worker_health._recover_terminal_files(door.jobs.get_nowait())
    assert read == ["late"] * (2 if again == "during-read" else 1) and state["event_sent"]
    [prepared] = row[HELD_WORDS].words
    assert row[HELD_WORDS].carrier is finish.slot and prepared["_files_prepared_attempt"] == 1
    worker_health._resend_settled_words()
    ticket = _ticket(pool, "late", "task_done")
    events.dispatch_event(ticket, finish.ctx)
    events.dispatch_event(ticket, finish.ctx)
    assert workers.RUNNING == {} and finish.slot.busy_task_id is None and finish.cleared == finish.settled == ["late"]
    assert _logged_done(pool, "late") == len(finish.pushed) == 1 and _done(pool, "late") == []
    assert door.respawned == [] and pool.kills == [] and _status(pool, "late") == "completed"


@pytest.mark.parametrize("meanwhile", ["nothing", "newer-attempt"])
def test_an_answer_releases_only_the_row_its_entry_check_read(pool, finish, meanwhile):
    """The control: a live gated carrier's answer releases its row, its slot and its fences at once. A door that took
    the row before the release, and the newer attempt of the same id it started on another slot, are not this
    answer's: it leaves that row, both slots and the fences to the door that moved them."""
    from supervisor import events_task_done

    newer = {**workers.RUNNING["late"], "attempt": 2, "worker_id": 2}

    def replace():
        workers.RUNNING["late"] = newer
        workers.WORKERS[2] = workers.Worker(wid=2, proc=_Proc(PID + 2, alive=True), in_q=None, busy_task_id="late")

    if meanwhile == "newer-attempt":
        finish.hooks.append(replace)
    events_task_done._handle_task_done(dict(finish.answer), finish.ctx)
    assert _logged_done(pool, "late") == 1 and len(finish.pushed) == 1 and _done(pool, "late") == []
    if meanwhile == "nothing":
        assert workers.RUNNING == {} and finish.slot.busy_task_id is None
        assert finish.cleared == finish.settled == ["late"]
        return
    assert workers.RUNNING["late"] is newer and list(workers.RUNNING) == ["late"]
    assert finish.slot.busy_task_id == workers.WORKERS[2].busy_task_id == "late"
    assert finish.cleared == finish.settled == []


@pytest.mark.parametrize("settles", ["alone", "resent"])
def test_an_answer_clears_its_own_acceptance_fence_never_the_one_its_resent_turn_opens(
        pool, finish, monkeypatch, settles):
    """The answering attempt sealed its root's acceptance fence; the release clears that seal in the Q hold that frees
    its row. The Host waiter it settles after may resend the same turn ("resent"): the fresh row's new attempt opens
    its own fence at once, and the release leaves that fence to it. Control ("alone"): the seal goes with its row."""
    from ouroboros import presence_carrier
    from supervisor import events_task_done, queue, queue_transitions

    def fence(attempt, action, **kw):
        return queue.transition_acceptance_fence(
            action=action, token=f"{attempt}" * 32, root_task_id="late", task_id="late",
            **({"pooled_owner": {"task_attempt": attempt, "pid": PID + attempt}} if action == "begin" else kw))

    opened = []

    def settle(turn):
        finish.settled.append(turn)
        if settles == "resent":  # the resend admits a fresh row of the same id on another slot; it opens its fence
            workers.WORKERS[2] = workers.Worker(wid=2, proc=_Proc(PID + 2, alive=True), in_q=None, busy_task_id=turn)
            workers.RUNNING[turn] = {"task": {"id": turn, "type": "task", "chat_id": 0, "root_task_id": turn,
                                              "_attempt": 2}, "worker_id": 2, "attempt": 2, "lane": LANE_PROJECT}
            opened.append(fence(2, "begin")["status"])
        return False

    clear = queue_transitions.clear_acceptance_fence_for_root  # the real one, recorded
    monkeypatch.setattr(queue, "clear_acceptance_fence_for_root",
                        lambda root: finish.cleared.append(root) or clear(root))
    monkeypatch.setattr(presence_carrier, "settle_ended_turn", settle)
    assert fence(1, "begin")["status"] == "active"
    assert fence(1, "end", outcome="author_stop", expected_generation=0)["status"] == "sealed"
    events_task_done._handle_task_done(dict(finish.answer), finish.ctx)
    assert finish.cleared == finish.settled == ["late"] and finish.slot.busy_task_id is None
    if settles == "alone":
        assert workers.RUNNING == {} and queue.ACCEPTANCE_FENCES == {}
        return
    kept = queue.ACCEPTANCE_FENCES["late"]
    assert opened == ["active"] and workers.RUNNING["late"]["attempt"] == 2
    assert (kept["status"], kept["token"], kept["pooled_owner"]) == ("active", "2" * 32,
                                                                     {"task_attempt": 2, "pid": PID + 2})


def test_a_dead_slot_whose_own_pause_already_took_its_row_is_replaced_not_stranded(pool, door):
    """A worker without a Job dies after the drain parked its row (``busy_task_id`` cleared): the captured death job no
    longer owns the row but still owns the slot, which it replaces once."""
    from supervisor import worker_health

    slot = _slot(pool, 1, "late")
    workers.ensure_workers_healthy()
    dead = door.jobs.get_nowait()
    workers.RUNNING.pop("late")
    slot.busy_task_id = None  # its Pause parked the row meanwhile
    assert worker_health._dead_job_is_current(dead) is None
    worker_health.recover_confirmed_dead_worker(dead)
    assert door.respawned == [1] and pool.kills == [] and workers.PENDING == []


@pytest.mark.parametrize(("unknown_on", "asks"), [(None, 4), (1, 1)], ids=["members-run-on", "end-unknowable"])
def test_a_dead_gated_workers_unsettled_job_is_asked_on_a_backoff_and_disclosed_once(pool, door, unknown_on, asks):
    """A Job whose members run on stays open: each health replay reads it once but asks it again only on the 1st,
    2nd, 4th, 8th... replay, and after ~30s the hold is disclosed once, its later replays quiet. One whose first read
    found its end ``unknowable`` is asked only that once (``stop_worker_job`` tells it once); both stay held."""
    import json

    from supervisor import worker_health
    from supervisor.task_reaper import TerminalFileRecoveryPending

    job = _WorkerJobDouble(unknown_on=unknown_on)
    _slot(pool, 1, "late", job=job)
    workers.ensure_workers_healthy()
    dead = door.jobs.get_nowait()
    dead["observed_dead_at"] -= 31
    asked, read, quiet = job.requests, len(job.settles), []
    for _ in range(9):
        with pytest.raises(TerminalFileRecoveryPending) as pending:
            worker_health.recover_confirmed_dead_worker(dead)
        quiet.append(pending.value.quiet)
    assert (job.requests - asked, len(job.settles) - read) == (asks, 9) and quiet == [False] + [True] * 8
    rows = [json.loads(line) for line in (pool.root / "logs" / "supervisor.jsonl").read_text().splitlines()]
    [disclosed] = [row for row in rows if row.get("type") == "worker_job_unsettled"]
    assert (disclosed["worker_id"], disclosed["task_id"], disclosed["replays"]) == (1, "late", 1)
    assert workers.RUNNING["late"]["worker_id"] == 1 and door.respawned == [] and pool.kills == []


def test_a_timeout_whose_slot_another_door_retired_settles_its_row_once_without_a_signal(pool, deadline, monkeypatch):
    """A warm return or a POSIX pool stop may retire the timed-out slot without a hold: neither saw the row the hard
    bound already took. The timeout still settles that row once its captured process is gone, never signalling the
    exited process's PID and never touching the slot's next occupant."""
    from supervisor import task_reaper

    held = _slot(pool, 1, "held")  # a worker without a Job, its root exited
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    assert workers.RUNNING == {} and held.busy_task_id == "held" and held.detached_row is timeout_job["meta"]
    workers.WORKERS.pop(1)  # retired by a door that saw no row
    _slot(pool, 1, "unrelated")
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)
    monkeypatch.setattr("supervisor.cancel_publication._audit_delegated_runs_on_kill",
                        lambda *_a, **_kw: {"unreconciled": []})
    monkeypatch.setattr("ouroboros.tools.services.archive_task_service_logs", lambda *_a, **_kw: None)
    monkeypatch.setattr(task_reaper, "_incident_chat_id", lambda *_a: None)
    task_reaper.reap_timed_out_task(timeout_job)
    assert _status(pool, "held") == "failed" and _done(pool, "held") == ["failed"]
    assert load_task_result(pool.root, "held")["reason_code"] == "deadline"
    assert pool.kills == [] and workers.WORKERS[1].busy_task_id == "unrelated" and workers.PENDING == []
    assert held.busy_task_id is None and held.detached_row is None


@pytest.mark.parametrize("word", ["slot-0", "slot-1", "presence"])
def test_a_carriers_late_pause_of_a_timed_out_turn_parks_nothing(pool, deadline, monkeypatch, word):
    """The hard bound took a direct turn's row; its carrier's Pause arrives late with the turn's own record. The word
    itself names its carrier (a slot stamp, 0 included, or a moved Presence turn's record), so it is that ended
    attempt's word while the reaper runs and after it settled the row: nothing returns to the queue and no timeout
    registry has to outlive the reaper. The control: the same word unstamped, as a standalone direct turn sends it."""
    from supervisor import events_budget, queue

    wid = 1 if word == "slot-1" else 0
    _slot(pool, wid, "held", lane=LANE_CONVERSATION)
    workers.RUNNING["held"]["task"]["_is_direct_chat"] = True
    event, _row = _late_pause(pool, monkeypatch, "held", exact=False)
    due, _jobs = deadline
    due()
    assert workers.RUNNING == {} and event["_is_direct_chat"] and "worker_id" not in event
    ctx = _supervisor_ctx(pool.root, workers, queue, [], [])
    late = ({**event, "task": {**event["task"], "_presence_turn": True}} if word == "presence"
            else {**event, "worker_id": wid})
    events_budget._handle_budget_pause(late, ctx)
    assert workers.PENDING == [] and workers.RUNNING == {} and pool.kills == []
    events_budget._handle_budget_pause(event, ctx)
    assert [row["id"] for row in workers.PENDING] == ["held"]


def test_a_held_carrier_is_no_lane_capacity_and_no_pool_start_runs_beside_a_held_slot(pool, monkeypatch):
    """A conversation carrier a stop holds is no lane carrier (``lane_slots``), and no pool start, an explicit recovery
    included, runs while any pool slot is held: its lane's next stop or a Restart settles it first."""
    carrier = _slot(pool, 1, "turn", job=_WorkerJobDouble(), lane=LANE_CONVERSATION)
    _stop()
    assert lifecycle.stop_held(carrier) and lifecycle.lane_slots() == []
    monkeypatch.setattr(workers, "spawn_workers", lambda *_a, **_kw: pytest.fail("a pool start beside a held slot"))
    assert workers.ensure_worker_pool_started() is False
    assert workers.ensure_worker_pool_started(allow_disabled_restart=True) is False
    assert workers.WORKERS == {1: carrier} and pool.kills == []


def _reaper_doubles(monkeypatch):
    """The timeout reaper's and custody's side doors as no-ops (review owner, delegated runs, service logs, incident
    chat, a settled answer's delivery); the slot's replacement a recorder, returned."""
    from supervisor import cancel_publication, task_lifecycle, task_reaper

    respawned = []
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)
    monkeypatch.setattr(workers, "respawn_worker", lambda wid, **_kw: respawned.append(wid))
    monkeypatch.setattr("ouroboros.tools.services.archive_task_service_logs", lambda *_a, **_kw: None)
    monkeypatch.setattr(task_reaper, "_incident_chat_id", lambda *_a: None)
    monkeypatch.setattr(task_reaper, "_deferred_reap_jobs", [])
    for module in (cancel_publication, task_lifecycle):
        monkeypatch.setattr(module, "_audit_delegated_runs_on_kill", lambda *_a, **_kw: {"unreconciled": []})
        monkeypatch.setattr(module, "_deliver_on_miss", lambda *_a, **_kw: True)
    return respawned


@pytest.mark.parametrize("saved", [False, True], ids=["hard-deadline", "saved-answer"])
@pytest.mark.parametrize("proof", ["job-settles", "job-runs-on"])
def test_a_timed_out_task_stays_on_its_slot_until_its_reaper_proves_the_job_ended(
        pool, deadline, monkeypatch, saved, proof):
    """The hard bound takes the row; the slot keeps naming the task and carries the row (``detached_row``) until the
    reaper proves the whole Job ended. Meanwhile an owner Stop finds that slot and backs off, never a success over a
    live Job, and the task stays live to a cascade even over an answer saved meanwhile. The proof frees the slot and
    settles the task once; the retried Stop settles over that terminal. A Job that runs on wedges the reaper: the
    slot, its task and their liveness stay until the Restart's stop confirms the Job, which writes nothing over the
    task; only then does the Stop settle it."""
    from ouroboros.cancel_intents import active_intent, request_cancel
    from supervisor import queue, queue_transitions, task_reaper

    respawned = _reaper_doubles(monkeypatch)
    job = _WorkerJobDouble()
    held = _slot(pool, 1, "held", job=job)  # its root exited; its Job runs on
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    assert workers.RUNNING == {} and held.busy_task_id == "held" and held.detached_row is timeout_job["meta"]
    if saved:
        write_task_result(pool.root, "held", STATUS_COMPLETED, result="saved answer")
    assert queue_transitions.task_has_live_ownership("held")  # the Stop ingress's proof, a saved answer included
    request_cancel(pool.root, "held", reason="owner stop", source="owner_stop", allow_settled_target=True)

    def stop(expected):
        assert queue.cancel_task_custody("held") == expected
        return queue_transitions.task_subtree_is_live("held", ignore_intents=True)

    assert stop(queue.CANCEL_FAILED) and _done(pool, "held") == [] and active_intent(pool.root, "held")
    if proof == "job-settles":
        job.settles_on = len(job.settles) + 1
        task_reaper.reap_timed_out_task(timeout_job)
        expected = "completed" if saved else "failed"
        assert held.busy_task_id is None and held.detached_row is None and respawned == [1]
        assert _status(pool, "held") == expected and _done(pool, "held") == [expected]
        assert not stop(queue.CANCEL_ALREADY_SETTLED) and active_intent(pool.root, "held") is None
        assert pool.kills == [] and workers.PENDING == []
        return
    task_reaper.reap_timed_out_task(timeout_job)  # the Job never settles: the reaper wedges
    assert held.busy_task_id == "held" and held.detached_row is timeout_job["meta"] and held.reaping
    assert _done(pool, "held") == [] and respawned == [] and job.requests > 0
    stored = load_task_result(pool.root, "held")
    assert stored["status"] == ("completed" if saved else "running")
    assert saved or stored["reason_code"] == "reaper_wedged_worker_alive"
    assert stop(queue.CANCEL_FAILED)
    job.settles_on = len(job.settles) + 1  # the Restart's stop confirms the Job
    assert _stop() == ([PID + 1], [PID + 1], []) and workers.WORKERS == {} and _done(pool, "held") == []
    assert not lifecycle.carrier_ending_in_tree("held")
    assert not stop(queue.CANCEL_ALREADY_SETTLED if saved else queue.CANCEL_CANCELLED)
    assert _done(pool, "held") == ([] if saved else ["cancelled"]) and active_intent(pool.root, "held") is None
    assert pool.kills == []


@pytest.mark.parametrize("carrier", ["posix", "gated"])
def test_a_tree_stays_live_while_a_timed_out_members_end_is_unproven(pool, deadline, monkeypatch, carrier):
    """A cascade judges a tree by its nonterminal rows, so a timed-out member whose answer was saved once left its tree
    settled while its process (a gated worker: its whole Job) still ran. Until the reaper proves that end, the slot
    carrying the member projects it onto the member and its ancestors; a gated root that died with its Job running
    projects the same before any timeout. The control: a healthy carrier winding down a saved answer keeps no tree
    live, nor does a plain one whose process exited."""
    from supervisor import queue_transitions, task_reaper

    _reaper_doubles(monkeypatch)
    job = _WorkerJobDouble() if carrier == "gated" else None
    held = _slot(pool, 1, "held", job=job, alive=True)
    task = workers.RUNNING["held"]["task"]
    task["root_task_id"] = task["parent_task_id"] = "root"
    for task_id in ("root", "held"):
        write_task_result(pool.root, task_id, STATUS_COMPLETED, result=f"{task_id} answer")

    def live():
        return [queue_transitions.task_subtree_is_live(task_id, ignore_intents=True) for task_id in ("root", "held")]

    assert live() == [False, False]
    held.proc.alive = False  # its root exits; a gated worker's Job runs on
    assert live() == [job is not None] * 2
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    assert live() == [True, True] and held.detached_row is timeout_job["meta"]
    if job is not None:
        job.settles_on = len(job.settles) + 1
    task_reaper.reap_timed_out_task(timeout_job)
    assert live() == [False, False] and held.busy_task_id is None and _done(pool, "held") == ["completed"]


@pytest.mark.parametrize("carrier", ["posix", "gated"])
def test_a_timed_out_carriers_rowless_words_wait_only_while_its_job_is_unproven(pool, deadline, monkeypatch, carrier):
    """The hard bound took the row, so an answer or a Pause its carrier sends late has no row to land on. While the
    slot carries that task to a gated Job's unproven end, such a word is taken: the reaper publishes the saved
    terminal after its proof, and no late answer releases or settles anything over a live Job. A plain carrier's
    word, an owed release, another slot's word and any word after the proof reach their handlers as before."""
    from supervisor import queue, task_reaper, worker_health

    _reaper_doubles(monkeypatch)
    job = _WorkerJobDouble() if carrier == "gated" else None
    _slot(pool, 1, "held", job=job)
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    ctx = _supervisor_ctx(pool.root, workers, queue, [], [])
    words = [{"type": kind, "task_id": "held", "worker_id": 1} for kind in ("task_done", "budget_pause")]
    owed = {**words[0], RELEASE_OWED: {"worker_id": 1, "parent_id": "", "tree_root": "held"}}

    def taken():
        with queue._queue_lock:
            return [worker_health.hold_late_words(ctx, word) for word in (*words, owed, {**words[0], "worker_id": 2})]

    assert taken() == [job is not None] * 2 + [False, False]
    if job is not None:
        job.settles_on = len(job.settles) + 1
    task_reaper.reap_timed_out_task(timeout_job)
    assert taken() == [False] * 4 and workers.RUNNING == {} and HELD_WORDS not in timeout_job["meta"]


def test_a_timed_out_rows_folder_lane_stays_its_trees_until_its_reaper_proves_the_end(pool, deadline, monkeypatch):
    """The hard bound takes the row while its gated Job runs on, and its slot carries that row (``detached_row``)
    until the reaper proves the end. Until then the row's tree keeps its folder lane in what the chooser and the
    launch's revalidation read (``_running_rows``): another tree's work is not chosen into the folder that attempt
    may still write, and the queue names who keeps it. The proof gives the lane back."""
    from ouroboros import project_lease
    from supervisor import dispatch_choice, queue, task_reaper, worker_assignment

    _reaper_doubles(monkeypatch)
    monkeypatch.setattr(project_lease, "_SERVING_BODY", ["/srv/body"])
    body = {"metadata": {"resource_intent": {"kind": "system_repo"}}}  # body work edits the serving checkout in place
    job = _WorkerJobDouble()
    held = _slot(pool, 1, "held", job=job)  # its root exited; its Job runs on
    workers.RUNNING["held"]["task"].update(body)
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    foreign = {"id": "foreign", "type": "task", "chat_id": 0, "_attempt": 1, "root_task_id": "foreign", **body}
    workers.PENDING.append(foreign)

    def lane():
        with queue._queue_lock:
            running = worker_assignment._running_rows()
            return running, dispatch_choice.lane_waits(), worker_assignment._candidate_ineligible(
                queue, foreign, float("inf"), running, stat=False)

    assert workers.RUNNING == {} and held.detached_row is timeout_job["meta"]
    wait = {"lane": "folder", "task_id": "held", "project_id": "", "folder": "/srv/body"}
    assert lane() == ([timeout_job["meta"]], {"foreign": wait}, True)
    job.settles_on = len(job.settles) + 1
    task_reaper.reap_timed_out_task(timeout_job)
    assert held.detached_row is None and _status(pool, "held") == "failed" and _done(pool, "held") == ["failed"]
    assert lane() == ([], {}, False) and workers.PENDING == [foreign] and pool.kills == []


def test_a_timed_out_row_reads_ending_to_every_tree_reader_until_its_reaper_proves_the_end(pool, deadline):
    """The hard bound takes the row out of RUNNING while its gated Job runs on; the slot carries it (``detached_row``)
    until the reaper proves the end. Until then every reader of its tree sees it ``ending``, never resumable: the
    queue's descendants (acceptance, Wrap up, review retention) and the snapshot's ``ending`` lane, which the
    worker-side ownership twins read. The proof's own release marks no transition, yet the next tick publishes the
    row's absence: the census watches that lane."""
    from ouroboros import queue_observation, task_status
    from supervisor import queue, queue_publication, queue_transitions, task_reaper

    _slot(pool, 1, "held", job=_WorkerJobDouble())  # its root exited; its Job runs on
    workers.RUNNING["held"]["task"].update(root_task_id="root", parent_task_id="root")
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()

    def seen():
        with queue._queue_lock:
            tree = [(row["task_id"], row["status"])
                    for row in queue_transitions._live_descendants_locked(queue, "root", exclude_task_id="root")]
        document = queue_observation.load_queue_document(pool.root, fresh=True)
        return (tree, document.get("ending"), document.get("running"),
                task_status.task_has_live_queue_ownership(pool.root, "held"),
                task_status.task_subtree_has_live_queue_rows(pool.root, "root"))

    ending = [{"id": "held", "task": {"id": "held", "root_task_id": "root", "parent_task_id": "root"}}]
    assert workers.RUNNING == {} and seen() == ([("held", "ending")], ending, [], True, True)
    revision = queue_publication.queue_revision()
    task_reaper._release_timeout_slot(timeout_job, queue)  # the proof's own step: under Q, no transition marked
    assert queue_publication.queue_revision() == revision and seen()[:2] == ([], ending)
    assert queue_publication.publish_queue_changes() is True
    assert seen() == ([], None, [], False, False) and pool.kills == []


def test_a_timed_out_row_holds_its_trees_writer_census_and_budget_fence_until_its_reaper_proves_the_end(
        pool, deadline, monkeypatch):
    """Continue, Resume and the owner's Pause admit over one writer census (``conflicting_writers``), and a member's
    task_done releases its settled tree's budget fence (``clear_budget_root_fence_for_settled_tree``). Both read the
    row a timeout took that its slot still carries (``ending_rows``): with the root and the helper answered and only
    that POSIX slot left, the census names a running member (wait or stop; never saved warm) and the helper's own late
    answer keeps an ordinary budget latch. Once the reaper proves the end, its own task_done releases that same latch
    through the same seam; another tree's latch goes as before."""
    from supervisor import events_task_done, queue, task_reaper
    from supervisor.queue_transitions import clear_budget_root_fence_for_settled_tree
    from supervisor.tree_census import conflicting_writers, writers_unsettled_refusal

    _reaper_doubles(monkeypatch)
    held = _slot(pool, 1, "held", alive=True)  # a worker without a Job: its process may still write
    workers.RUNNING["held"]["task"].update(root_task_id="root", parent_task_id="root")
    write_task_result(pool.root, "root", STATUS_COMPLETED, chat_id=0, root_task_id="root", result="answered")
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    write_task_result(pool.root, "held", STATUS_COMPLETED, result="saved answer")
    latch, other = ({"status": "paused", "root_task_id": tree, "fence_id": "budget"} for tree in ("root", "other"))
    queue.BUDGET_ROOT_FENCES.update(root=latch, other=other)  # ordinary budget latches: no owner Pause
    ctx = _supervisor_ctx(pool.root, workers, queue, [], [])

    def released(evt):  # the task_done seam; its dispatch takes the tree from the event, then the result
        return events_task_done._release_finished_row(evt, ctx, "held", row=None, worker_id=evt.get("worker_id"),
                                                      parent_id="root", tree_root="root")

    def writers(tree="root", **kw):
        return conflicting_writers(queue, tree, drive_root=pool.root, **kw)

    assert workers.RUNNING == {} and held.detached_row is timeout_job["meta"]
    assert writers() == [{"kind": "running_member", "task_id": "held"}]
    assert writers_unsettled_refusal(writers())["action"] == "wait_or_stop_the_previous_work"
    timeout_job["meta"]["owner_wait"] = {"state": "waiting", "reason": "owner_pause"}  # warm, were it a RUNNING row
    assert writers(owner_pause_fence_id="pause") == writers()
    del timeout_job["meta"]["owner_wait"]
    assert released({"type": "task_done", "task_id": "held", "status": "completed", "worker_id": 1})
    assert queue.BUDGET_ROOT_FENCES["root"] is latch and held.busy_task_id == "held"
    assert clear_budget_root_fence_for_settled_tree({"id": "other", "root_task_id": "other"}) is True
    assert queue.BUDGET_ROOT_FENCES == {"root": latch} and writers("other") == []
    held.proc.alive = False  # the synthetic proof: its process has exited
    task_reaper.reap_timed_out_task(timeout_job)
    assert held.detached_row is None and _done(pool, "held") == ["completed"]
    assert queue.BUDGET_ROOT_FENCES == {"root": latch}, "the proof releases no fence: the task_done it sends does"
    reaped = [evt for evt in pool.events if evt.get("type") == "task_done" and evt.get("task_id") == "held"]
    assert released(reaped[-1]) and queue.BUDGET_ROOT_FENCES == {}
    assert writers() == [] and pool.kills == []


def test_a_door_ending_a_gated_slot_keeps_it_settling_until_proven_never_a_plain_or_booting_one(pool):
    """A Stop's custody marks the slot ``reaping`` while it kills off Q. For a gated worker that door owns the end until
    the Job is proven, so a word sent meanwhile waits on the row and cannot park it under a kill that fails; the
    failed kill gives the live carrier back. A plain slot, a booting one and a live gated one never settle."""
    gated = _slot(pool, 1, "held", job=_WorkerJobDouble(), alive=True)
    plain = _slot(pool, 2, "plain", alive=True)
    booting = workers.Worker(wid=3, proc=_Proc(PID + 3, alive=True, job=_WorkerJobDouble()), in_q=None,
                             reaping=True, booting=True)
    assert [lifecycle.settling(slot) for slot in (gated, plain, booting)] == [False, False, False]
    gated.reaping = plain.reaping = True  # a Stop's custody kills them off Q
    assert [lifecycle.settling(slot) for slot in (gated, plain)] == [True, False]
    assert lifecycle.carrier_ending_in_tree("held") and not lifecycle.carrier_ending_in_tree("plain")
    gated.reaping = False  # its kill failed: custody gives the live carrier back
    assert not lifecycle.settling(gated) and not lifecycle.carrier_ending_in_tree("held")


def test_a_word_of_an_earlier_handoff_never_lands_on_the_same_ids_newer_row(pool):
    """A zero-dispatch Pause or an answer carries its physical handoff (``phase_generation``, stamped by its worker
    from the dispatch). One that arrives after the same id was put again belongs to that earlier attempt: it is
    taken, never parked or released on the newer row, even one whose carrier settles. The current handoff's word
    and an unstamped one (a standalone direct delivery) keep their path."""
    from supervisor import queue, worker_health

    newer = _slot(pool, 1, "held", alive=True)
    row = workers.RUNNING["held"]
    row["phase_generation"] = "newer"
    ctx = _supervisor_ctx(pool.root, workers, queue, [], [])
    words = [{"type": kind, "task_id": "held", "worker_id": 1} for kind in ("budget_pause", "task_done")]

    def taken(**generation):
        with queue._queue_lock:
            return [worker_health.hold_late_words(ctx, {**word, **generation}) for word in words]

    assert taken(phase_generation="earlier") == [True, True]
    assert taken(phase_generation="newer") == taken() == [False, False]  # a live carrier: its handler
    newer.proc = _Proc(PID + 1, job=_WorkerJobDouble())  # the newer attempt's gated root dies, its Job runs on
    assert taken(phase_generation="earlier") == [True, True] and HELD_WORDS not in row
    assert taken(phase_generation="newer") == [True, True] and len(row[HELD_WORDS].words) == 2


def test_a_held_exact_pause_whose_pause_row_is_busy_waits_unread_for_its_next_ticket(pool, door, monkeypatch):
    """Its receiver reads the durable pause row before any park effect. A transient failure of that read
    (``WordUnread``) spends the ticket, never the word; the next ticket parks the row once, at its checkpoint."""
    from ouroboros import budget_pause
    from ouroboros.store import StoreBusy
    from supervisor import events, worker_health

    _slot(pool, 1, "held", job=_WorkerJobDouble())
    event, saved = _late_pause(pool, monkeypatch, "held", exact=True)
    ctx, ticket = _queued_pause_of_ended_job(pool, door, event)
    row, reads = workers.RUNNING["held"], []

    def busy(*args, **_kw):
        reads.append(args)
        raise StoreBusy("pause row busy", reason="contention")

    with monkeypatch.context() as unread:
        unread.setattr(budget_pause, "budget_pause_row", busy)
        events.dispatch_event(ticket, ctx)
        events.dispatch_event(ticket, ctx)  # the failed read spent this ticket, not the word
    held = row[HELD_WORDS]
    assert len(reads) == 1 and not workers.PENDING and workers.RUNNING["held"] is row
    assert list(held.words) == [{**event, "worker_id": 1}] and held.ticket == "" and held.receiving is None
    worker_health._resend_settled_words()
    retry = _ticket(pool, "held", "budget_pause")
    assert retry != ticket
    events.dispatch_event(retry, ctx)
    events.dispatch_event(retry, ctx)
    assert "held" not in workers.RUNNING and not pool.kills
    [parked] = workers.PENDING
    assert (parked["id"], parked["_attempt"]) == ("held", 1)
    assert parked["_budget_pause"]["checkpoint"]["pause_id"] == saved["pause_id"]


@pytest.mark.parametrize("stop", [False, True], ids=["unread-then-reoffer", "stop-during-read"])
def test_unreadable_moved_presence_record_projects_only_from_the_claimed_exact_park(pool, door, monkeypatch, stop):
    from ouroboros import presence_carrier, task_results
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.store import StoreBusy
    from supervisor import events, events_budget, park_confirmation, queue, worker_health

    _slot(pool, 1, "held", job=_WorkerJobDouble())
    row = workers.RUNNING["held"]
    row["task"].update(type="presence", _presence_turn=True, _is_direct_chat=True,
                       metadata={"presence_event_identity": "moved-test-turn"})
    word, saved = _late_pause(pool, monkeypatch, "held", exact=True)
    word.pop("task")  # no usable built record travelled with this frame
    ctx, ticket = _queued_pause_of_ended_job(pool, door, word)
    read, writes = [], []
    saved_record, check_authority = presence_carrier.saved_turn_record, worker_health.check_held_pause

    def source_busy(*_a, **_kw):
        assert not queue._queue_lock._is_owned()
        raise StoreBusy("the built Presence record is unreadable", reason="contention")

    def read_record(*args, **kw):
        with monkeypatch.context() as unavailable:
            unavailable.setattr(task_results, "load_task_result", source_busy)
            result = saved_record(*args, **kw)
        read.append(True)
        if stop:
            request_cancel(pool.root, "held", reason="owner stop", source="owner_stop")
        return result

    def recheck(*args):
        if not stop and read == [True]:  # this ticket read the source, but its final authority comparison is busy
            raise worker_health.WordUnread("Stop authority is unreadable at park")
        return check_authority(*args)

    def project(root, task_id, status, **fields):
        writes.append((task_id, status, bool(workers.PENDING), queue._queue_lock._is_owned()))
        return write_task_result(root, task_id, status, **fields)

    monkeypatch.setattr(presence_carrier, "saved_turn_record", read_record)
    monkeypatch.setattr(worker_health, "check_held_pause", recheck)
    monkeypatch.setattr(events_budget, "write_task_result", project)
    monkeypatch.setattr(park_confirmation, "write_task_result", project)
    events.dispatch_event(ticket, ctx)
    events.dispatch_event(ticket, ctx)
    assert len(read) == 1 and writes == [] and workers.PENDING == [] and workers.RUNNING["held"] is row
    if stop:
        assert not row[HELD_WORDS].words  # the real Stop still owns settlement
        return
    monkeypatch.setattr(worker_health, "check_held_pause", check_authority)
    worker_health._resend_settled_words()
    retry = _ticket(pool, "held", "budget_pause")
    assert retry != ticket
    events.dispatch_event(retry, ctx)
    events.dispatch_event(retry, ctx)
    [parked] = workers.PENDING
    assert parked["_budget_pause"]["checkpoint"]["pause_id"] == saved["pause_id"]
    assert parked["_budget_pause"]["refusal"]["reason"] == "presence_record_unavailable"
    result = load_task_result(pool.root, "held")
    assert result["reason_code"] == "restore_refused"
    assert result["resource_limit"]["reason"] == "presence_record_unavailable"
    assert writes == [("held", "scheduled", True, False)] and workers.RUNNING == {} and not pool.kills


def test_a_refused_job_retires_the_last_dead_carrier_without_stranding_an_awaiting_turn(pool, door, monkeypatch):
    from supervisor import conversation_lane, inline_carrier, worker_health, worker_process
    from supervisor.task_reaper import TerminalFileRecoveryPending

    job, closed, inline = _WorkerJobDouble(), [], []
    inbox = SimpleNamespace(close=lambda: closed.append("inbox"), cancel_join_thread=lambda: None)
    workers.WORKERS[0] = workers.Worker(0, _Proc(PID, job=job), inbox, lane=LANE_CONVERSATION)
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", [""])
    monkeypatch.setattr(conversation_lane, "_RETURNS_WAITING", [0])
    conversation_lane.arm(workers.WORKERS)
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "worker_job_refused")
    monkeypatch.setattr(worker_process, "_JOB_REFUSED", ["Job assignment refused"])
    monkeypatch.setattr(workers, "respawn_worker", lifecycle.respawn_worker)
    monkeypatch.setattr(lifecycle, "_spawn_worker_slot", lambda *_a, **_kw: pytest.fail("replacement attempted"))
    monkeypatch.setattr(inline_carrier, "start_inline_turn", lambda meta, **why: inline.append((meta, why)))

    workers.ensure_workers_healthy()
    dead = door.jobs.get_nowait()
    with pytest.raises(TerminalFileRecoveryPending, match="Job has not settled"):
        worker_health.recover_confirmed_dead_worker(dead)
    assert 0 in workers.WORKERS and closed == []
    job.settles_on = len(job.settles) + 1
    worker_health.recover_confirmed_dead_worker(dead)
    workers.ensure_workers_healthy()
    assert workers.WORKERS == {} and door.jobs.empty() and closed == ["inbox"] and not pool.kills

    with lifecycle._WORKER_LIFECYCLE_LOCK, lifecycle._queue_lock:
        awaiting = conversation_lane.admit_turn({"id": "awaiting", "type": "task", "text": "hello"}, chat_id=1)
    with lifecycle._WORKER_LIFECYCLE_LOCK:
        conversation_lane.reconcile_conversation_lane()
    assert "_unpublished" not in awaiting
    assert inline == [(awaiting, {"executor": inline_carrier.EXECUTOR_INLINE_DEGRADED, "reason": "worker_job_refused"})]


@pytest.mark.parametrize("ended", [False, True], ids=["job-runs-on", "job-ended"])
def test_a_stale_timeout_frees_its_slot_only_over_its_own_proven_end(pool, deadline, monkeypatch, ended):
    """The same id was put again before the reaper ran: the reaper has no authority over that newer row and publishes
    nothing, but the slot it left carrying the task is its own. It frees that slot only when the original process is
    proven ended (a gated worker: its whole Job); otherwise the slot keeps the task until a stop confirms the Job."""
    from supervisor import task_reaper

    _reaper_doubles(monkeypatch)
    job = _WorkerJobDouble()
    job.open = not ended
    held = _slot(pool, 1, "held", job=job)
    due, jobs = deadline
    due()
    timeout_job = jobs.get_nowait()
    workers.PENDING.append({**timeout_job["task"], "_attempt": 2})  # a newer put of the same id meanwhile
    task_reaper.reap_timed_out_task(timeout_job)
    assert _done(pool, "held") == [] and job.requests == 0 and [t["id"] for t in workers.PENDING] == ["held"]
    assert (held.busy_task_id, held.detached_row) == ((None, None) if ended else ("held", timeout_job["meta"]))
    if not ended:
        job.settles_on = len(job.settles) + 1
        assert _stop(preserve_pending=True) == ([PID + 1], [PID + 1], []) and workers.WORKERS == {}
    assert _done(pool, "held") == [] and [t["id"] for t in workers.PENDING] == ["held"] and pool.kills == []
