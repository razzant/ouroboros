"""A moved Presence turn's Project lifecycle on the conversation-lane carriers (#2566).

Real producers and consumers: the owner's Pause door and the exact pause take a turn the owner moved to a
Project as text, and nothing else (``presence_carrier.moved_text_turn``); its park, through the supervisor's own
``budget_pause`` handler, keeps the turn's own built record in the queue, answers its waiting transport once that
custody is durable and leaves its carrier's slot held for the carrier's own settlement; a settlement frame acts
on its sender's own slot and row only, whatever executes the same id later; a Resume's grant waits while that
carrier holds; a holder that dies settles its waiter; the queue's custody is read before any start, loss stamp
or end, including before a restarted server restores its queue; saved work runs in the carrier that takes the
conversation before any restore or call. Its allowance: ``test_presence_moved_allowance``; custody no read confirms:
``test_presence_retained_custody``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _pause, _supervisor_ctx
from tests.test_launcher_handoff_stop import native_guard as native_guard
from tests.test_presence_lane_rows import _admit_lane_row
from tests.test_presence_continuation import harness as harness
from tests.test_presence_project_activity import PROJECT, _live_turn, _move, root as root
from tests.test_presence_runner import _admission, _event

CEILING = 0.4  # what was left of a Place's consciousness allowance when the turn was admitted


def _seed_and_built(root):
    """The lane's seed of a Host turn and the turn's own built task, from the real producers."""
    from ouroboros.presence_carrier import presence_seed_task
    from ouroboros.presence_runner import _build_task
    from tests.test_conversation_lane_presence import _payload

    seed = presence_seed_task(admission=_admission(), event=_event(), skill_name="telegram-bot",
                              event_payload=_payload(_event()), staged_files=[], gate_wait=True)
    built = _build_task(_admission(), _event(), drive_root=root, staged_files=(), physical_task_id=seed["id"])
    return seed, built


def _slot(workers, wid, pid, task_id, lane="conversation"):
    slot = workers.Worker(wid, SimpleNamespace(pid=pid, is_alive=lambda: True), [], lane=lane)
    slot.busy_task_id = task_id
    workers.WORKERS[wid] = slot
    return slot


@pytest.fixture
def executions():
    """The Host's waiter of a turn (``PresenceTurnExecutions``); every one still live retires at teardown, so no
    later test's lookup of the same turn id finds it."""
    from ouroboros.presence_executions import PresenceTurnExecutions

    made = []

    def start(task_id, *, identity="", dispatch=lambda _execution: None):
        registry, released = PresenceTurnExecutions(), []
        execution, _started = registry.start_or_dispatch(
            task_id, identity=identity, reserve=lambda: True, release=lambda: released.append(1), dispatch=dispatch)
        made.append((registry, execution))
        return registry, execution, released

    yield start
    for registry, execution in made:
        registry.settle_from_frame(execution, error=RuntimeError("test teardown"))


@pytest.fixture
def fake_lane_controller(monkeypatch):
    """A fake lane still stamps a controller. Use a local observation without measuring the test process."""
    from os import getpid

    from ouroboros import review_operation

    identity = {"pid": getpid(), "birth": "fixture-birth", "kernel_birth": "", "session": "fixture-session"}
    monkeypatch.setattr(review_operation, "controller_identity", lambda: dict(identity))


def test_the_pause_door_and_the_exact_pause_take_a_moved_text_turn_only(root):
    from ouroboros.budget_pause import RAIL_GLOBAL_EXHAUSTED, RAIL_MODEL_SLEEP, RAIL_OWNER_PAUSE
    from ouroboros.owner_pause import fence_closed, read_fence
    from ouroboros.presence_carrier import moved_text_turn, saves_exact_pause
    from ouroboros.task_results import load_task_result
    from supervisor.owner_pause_control import request_owner_pause

    seen = {}

    def scenario(_author, task):
        tid = task["id"]
        _admit_lane_row(task)
        seen["unmoved"] = request_owner_pause(tid, request_id="pause-unmoved")
        meta = (load_task_result(root, tid) or {}).get("metadata")
        ctx = SimpleNamespace(task_id=tid, task_metadata=meta, drive_root=root, budget_drive_root=root)
        seen["unmoved_rail"] = saves_exact_pause(ctx, RAIL_OWNER_PAUSE)
        _move(root, tid, PROJECT)
        seen["rails"] = {rail: saves_exact_pause(ctx, rail)
                         for rail in (RAIL_OWNER_PAUSE, RAIL_GLOBAL_EXHAUSTED, RAIL_MODEL_SLEEP)}
        seen["call"] = moved_text_turn(root, tid, {**meta, "execution_transport": {"call_id": "call-1"}})
        seen["moved"] = request_owner_pause(tid, request_id="pause-moved")
        seen["fence"] = fence_closed(read_fence(root, tid))

    _live_turn(root, scenario)
    # Unmoved: the door and the rail keep today's refusal.
    assert (seen["unmoved"]["ok"], seen["unmoved"]["error"]) == (False, "presence_pause_unsupported")
    assert seen["unmoved_rail"] is False
    # Moved as text: the owner's Pause and the money rails save the exact pause; the model's own sleep and a live
    # call never do.
    assert seen["rails"] == {RAIL_OWNER_PAUSE: True, RAIL_GLOBAL_EXHAUSTED: True, RAIL_MODEL_SLEEP: False}
    assert seen["call"] is False
    assert seen["moved"]["ok"] is True and seen["fence"] is True


@pytest.mark.parametrize("card_unavailable", [False, True])
def test_a_park_keeps_the_turns_own_record_answers_its_waiter_and_leaves_its_carrier_slot(
        root, monkeypatch, executions, card_unavailable):
    from ouroboros import budget_pause as bp
    from ouroboros.presence_events import PresenceTurnError
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.task_results import load_task_result
    from ouroboros.task_store import patch_document
    from supervisor import park_confirmation, queue as q, restart_retention, workers
    from supervisor.events import _handle_budget_pause

    seed, built = _seed_and_built(root)
    tid = built["id"]
    built.update(workspace_root=str(root / "place-folder"), workspace_mode="external")
    _admit_lane_row(built)  # the lane's RUNNING row, dispatched to its spare carrier
    carrier = next(slot for slot in workers.WORKERS.values() if slot.busy_task_id == tid)
    _ctx, _limit, pause = _pause(root, monkeypatch, task_id=tid)  # the author's real exact pause
    bp.end_dispatch_fence(tid)
    patch_document(root, tid, lambda current: {**current, "metadata": built["metadata"], "presence_continuation": {
        "initial": {"status": "continuing", "outcome": "deferred", "text": "", "output_ref": "", "work_ref": ""},
        "continuation_version": 1, "event_identity": built["metadata"]["presence_event_identity"]}})
    registry, execution, released = executions(tid)
    # The normal publisher is available, but must not race the next carrier frame.
    monkeypatch.setattr("supervisor.queue_publication.writer_alive", lambda: True)
    event = {key: value for key, value in bp.pause_event(built, pause).items() if key != "worker_id"}  # the carrier's
    sup = _supervisor_ctx(root, workers, q, [], [])
    sup.publish_queue_snapshot = q.publish_queue_snapshot
    observed = []

    def unavailable_card(*args, **kwargs):
        observed.append(kwargs.get("reason_code"))
        raise OSError("the card store refused its write")

    with monkeypatch.context() as fault:
        if card_unavailable:
            fault.setattr(park_confirmation, "write_task_result", unavailable_card)
        _handle_budget_pause(event, sup)
    parked = next(task for task in workers.PENDING if task["id"] == tid)
    # The queue keeps the turn's own built record: its contract and ceiling, its folder as the explicit resource,
    # its source room; never the lane seed or its admission facts. Custody moved; the carrier keeps its slot.
    assert parked["task_contract"] == built["task_contract"] and parked["_budget_pause"]["exact_continuation"]
    assert "_presence_run" not in parked and "_execution_owner" not in parked
    assert parked["chat_id"] == built["chat_id"] and parked["_presence_turn"] is True
    assert parked["metadata"]["resource_intent"] == {"kind": "explicit_resource"}
    assert parked["metadata"]["presence_request_waits"] is False
    assert tid not in workers.RUNNING and carrier.busy_task_id == tid
    # Its waiting transport heard the queue's custody as soon as the park was on disk; nothing settled or returned.
    with pytest.raises(PresenceTurnError) as v0:
        execution.result.result(timeout=1)
    assert (v0.value.code, v0.value.disposition, getattr(v0.value, "custody", "")) == (
        "presence_turn_parked", "retained", "queued")
    assert execution.initial.result(timeout=1).status == "continuing"
    assert released == [] and tid in registry.live()
    assert seed["id"] == tid
    assert any(row["id"] == tid for row in load_queue_document(root, fresh=True)["pending"])
    if card_unavailable:
        assert observed == ["budget_paused"] and "_park_confirmation" in parked
        assert restart_retention.publish_pending_parks(q, "park_retry")
    assert load_task_result(root, tid)["status"] == "scheduled"
    assert "_park_confirmation" not in parked


@pytest.mark.parametrize("publication", ["certified", "unwritten"])
@pytest.mark.usefixtures("native_guard", "fake_lane_controller")
def test_a_resume_right_after_the_park_snapshot_still_answers_the_moved_turns_waiter(
        root, monkeypatch, executions, publication):
    """The owner can Resume as soon as the park's snapshot lands, before the handler finishes that park: the certified
    custody answered its waiting transport with the saved continuing envelope all the same, whatever was selected."""
    from ouroboros import budget_pause as bp
    from ouroboros.control_actor import owner_door
    from ouroboros.task_store import patch_document
    from supervisor import queue as q, workers
    from supervisor.events import _handle_budget_pause

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    built.update(workspace_root=str(root / "place-folder"), workspace_mode="external")
    _admit_lane_row(built)
    _ctx, _limit, pause = _pause(root, monkeypatch, task_id=tid)
    bp.end_dispatch_fence(tid)
    patch_document(root, tid, lambda current: {**current, "metadata": built["metadata"], "presence_continuation": {
        "initial": {"status": "continuing", "outcome": "deferred", "text": "", "output_ref": "", "work_ref": ""},
        "continuation_version": 1, "event_identity": built["metadata"]["presence_event_identity"]}})
    registry, execution, released = executions(tid)
    monkeypatch.setattr("supervisor.queue_publication.writer_alive", lambda: True)
    event = {key: value for key, value in bp.pause_event(built, pause).items() if key != "worker_id"}
    sup = _supervisor_ctx(root, workers, q, [], [])
    resumed = []

    def resume():
        with owner_door("api_task_resume"):
            resumed.append(q.resume_budget_paused_task(tid))

    def publish_then_resume(reason=""):
        persisted = q.publish_queue_snapshot(reason=reason)
        if reason == "budget_pause_exact_continuation" and not resumed:
            resume()  # the gateway, between the park's barrier and its finish
        return persisted

    sup.publish_queue_snapshot = publish_then_resume if publication == "certified" else lambda **_kw: False
    _handle_budget_pause(event, sup)
    if publication == "unwritten":
        assert not execution.initial.done() and not released
        resume()  # no handler is left to finish this ticket; Resume meets it before the writer's retry
    (receipt,) = resumed
    assert receipt["ok"], receipt
    parked = next(task for task in workers.PENDING if task["id"] == tid)
    assert parked["_budget_pause_resume"]["grant_id"] == receipt["grant_id"] and "_park_confirmation" not in parked
    assert execution.initial.result(timeout=1).status == "continuing"
    assert released == [] and tid in registry.live()
    # The grant superseded the park before its confirmation: the park's one addressed notice rides the grant.
    from ouroboros.utils import iter_jsonl_objects
    from supervisor.restart_retention import publish_pending_parks

    assert publish_pending_parks(q, "park_debt_retry", final=True)
    (notice,) = [row for row in iter_jsonl_objects(q.DRIVE_ROOT / "logs" / "events.jsonl")
                 if row.get("pause_id") == pause["pause_id"]
                 and row.get("type") in {"budget_scope_paused", "budget_pause_park_superseded"}]
    assert (notice["type"], notice["park_state"], notice["root_task_id"]) == (
        "budget_pause_park_superseded", bp.STATE_RESUME_GRANTED, parked["root_task_id"])
    assert not bp.budget_pause_row(root, tid).get("paused_confirmed_at")


@pytest.mark.usefixtures("native_guard", "fake_lane_controller")
def test_a_stop_that_takes_the_moved_turn_before_its_snapshot_leaves_the_waiter_unanswered(
        root, monkeypatch, executions):
    """The barrier succeeds, but the capture it wrote no longer held the parked turn: a concurrent Stop removed it
    first. That write is not the queue's custody of this ticket, so the waiting transport hears nothing from it."""
    from ouroboros import budget_pause as bp
    from ouroboros.task_store import patch_document
    from supervisor import queue as q, workers
    from supervisor.events import _handle_budget_pause

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    built.update(workspace_root=str(root / "place-folder"), workspace_mode="external")
    _admit_lane_row(built)
    _ctx, _limit, pause = _pause(root, monkeypatch, task_id=tid)
    bp.end_dispatch_fence(tid)
    patch_document(root, tid, lambda current: {**current, "metadata": built["metadata"], "presence_continuation": {
        "initial": {"status": "continuing", "outcome": "deferred", "text": "", "output_ref": "", "work_ref": ""},
        "continuation_version": 1, "event_identity": built["metadata"]["presence_event_identity"]}})
    registry, execution, released = executions(tid)
    monkeypatch.setattr("supervisor.queue_publication.writer_alive", lambda: True)
    event = {key: value for key, value in bp.pause_event(built, pause).items() if key != "worker_id"}
    sup = _supervisor_ctx(root, workers, q, [], [])
    stopped = []

    def stop_then_publish(reason=""):
        if reason == "budget_pause_exact_continuation" and not stopped:
            with q._queue_lock:  # what the Stop door's capture of a queued row does, under Q
                stopped.append(next(task for task in workers.PENDING if task["id"] == tid))
                workers.PENDING.remove(stopped[0])
        return q.publish_queue_snapshot(reason=reason)

    sup.publish_queue_snapshot = stop_then_publish
    _handle_budget_pause(event, sup)
    (taken,) = stopped
    assert taken["_park_confirmation"].certified is False
    assert not execution.initial.done()
    assert tid in registry.live() and released == []


def test_a_settlement_frame_acts_on_its_senders_own_slot_and_row_only(root):
    """The interleavings a late frame meets: its holder died and the respawned slot (same wid) runs the same id's
    successor at the same attempt (an exact Resume keeps it), or that successor parked in turn; only the
    successor's own frames act."""
    from ouroboros.presence_carrier import handle_presence_turn_settled
    from supervisor import workers

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    ctx = SimpleNamespace(RUNNING=workers.RUNNING, WORKERS=workers.WORKERS, DRIVE_ROOT=root)

    def frame(pid, parked="pause-1"):
        return {"type": "presence_turn_settled", "turn_id": tid, "task_id": tid, "physical_id": tid, "result": None,
                "error": {"kind": "presence", "code": "presence_turn_parked", "disposition": "retained",
                          "turn_ref": tid, "custody": "queued"},
                "worker_id": 90, "pid": pid, "attempt": 1, "parked": parked}

    def bound():
        workers.RUNNING[tid] = {"task": {**built, "_attempt": 1}, "worker_id": 90, "attempt": 1}

    # Slot 90 already runs the Resume's successor of the same id at the same attempt.
    successor = _slot(workers, 90, 5151, tid, lane="project")
    bound()
    handle_presence_turn_settled(frame(4242), ctx)  # the dead holder's parked frame, read only now
    assert tid in workers.RUNNING and successor.busy_task_id == tid
    handle_presence_turn_settled(frame(4242, parked=""), ctx)  # even an unparked one names another process
    assert tid in workers.RUNNING and successor.busy_task_id == tid
    # The successor parked in turn (its row's custody moved to the queue): the old frame still frees nothing.
    workers.RUNNING.pop(tid)
    handle_presence_turn_settled(frame(4242), ctx)
    assert successor.busy_task_id == tid
    # The control: the successor's own parked frame frees its own slot.
    handle_presence_turn_settled(frame(5151), ctx)
    assert successor.busy_task_id is None
    # Dispatched again, its own unparked end pops the row it is bound to and frees its slot.
    successor.busy_task_id = tid
    bound()
    handle_presence_turn_settled(frame(5151, parked=""), ctx)
    assert tid not in workers.RUNNING and successor.busy_task_id is None


@pytest.mark.parametrize("outcome", ["park", "publication-retry", "invalid-pause", "saved-terminal", "owner-stop"])
@pytest.mark.usefixtures("fake_lane_controller")
def test_a_dead_moved_presence_carriers_held_pause_hands_off_its_exact_row(root, monkeypatch, executions, outcome):
    """Real lane generation, health capture, held-word dispatch, park publication and Host futures. No process starts.

    A malformed locator goes through the actual handler failure and ordinary terminal recovery, never another
    park or model run. A settled result or a Stop beats that failure; an unwritten park cannot answer yet.
    """
    from queue import Queue

    from ouroboros import budget_pause as bp
    from ouroboros.cancel_intents import active_intent, request_cancel
    from ouroboros.presence_executions import PresenceTurnInterrupted
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_store import patch_document
    from supervisor import events, queue as q, restart_retention, task_reaper, worker_health, workers
    from supervisor.log_addressing import TurnEventQueue
    from tests._worker_recovery_helpers import _pool_events, _WorkerJobDouble

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    _admit_lane_row(built)
    meta = workers.RUNNING[tid]
    carrier = workers.WORKERS[meta["worker_id"]]
    job = _WorkerJobDouble()
    carrier.proc = SimpleNamespace(pid=4242, is_alive=lambda: False, exitcode=1, join=lambda **_kw: None,
                                   _ouroboros_worker_job=job)
    _ctx, _limit, pause = _pause(root, monkeypatch, task_id=tid)
    bp.end_dispatch_fence(tid)
    patch_document(root, tid, lambda current: {**current, "metadata": built["metadata"], "presence_continuation": {
        "initial": {"status": "continuing", "outcome": "deferred", "text": "", "output_ref": "", "work_ref": ""},
        "continuation_version": 1, "event_identity": built["metadata"]["presence_event_identity"]}})
    _move(root, tid, PROJECT)
    registry, execution, released = executions(tid)
    answered, errors, respawned = [], [], []
    execution.result.add_done_callback(lambda _future: answered.append(tuple(released)))
    jobs, bus = Queue(), _pool_events(workers, monkeypatch)
    sup = _supervisor_ctx(root, workers, q, [], [])
    sup.append_jsonl = lambda _path, row: errors.append(row)
    delayed = outcome == "publication-retry"
    sup.publish_queue_snapshot = (lambda *, reason: False) if delayed else q.publish_queue_snapshot
    monkeypatch.setattr(q, "_reap_queue", jobs)
    monkeypatch.setattr(q, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(task_reaper, "_deferred_reap_jobs", [])
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)

    def respawn(_queue, _workers, wid, *, expected_worker):
        assert expected_worker is carrier and job.settled and carrier.busy_task_id is None
        respawned.append(wid)
        workers.WORKERS.pop(wid)  # the replacement has no claim on the original row

    monkeypatch.setattr(task_reaper, "_respawn_after_reap", respawn)
    event = bp.pause_event(built, pause)
    event.pop("worker_id")  # park_moved_turn removes the slot stamp, but its endpoint still stamps generation
    invalid = outcome not in {"park", "publication-retry"}
    if invalid:
        event["resource_limit"]["checkpoint"]["pause_id"] = "a-different-locator"
    endpoint = TurnEventQueue(SimpleNamespace(put=bus.append), tid, built["chat_id"],
                              phase_generation=meta["phase_generation"], telemetry_only=True)
    with q._queue_lock:
        workers._ensure_workers_healthy_locked(q)
    death = jobs.get_nowait()
    endpoint.put(event)
    events.dispatch_event(bus.pop(), sup)
    assert meta[worker_health.HELD_WORDS].words
    with pytest.raises(task_reaper.TerminalFileRecoveryPending, match="Job has not settled"):
        worker_health.recover_confirmed_dead_worker(death)
    worker_health._resend_settled_words()
    assert not (bus or released or workers.PENDING or execution.result.done())

    job.settles_on = len(job.settles) + 1
    worker_health.recover_confirmed_dead_worker(death)
    worker_health._resend_settled_words()
    [ticket] = bus
    assert respawned == [carrier.wid] and not execution.result.done() and tid in registry.live()
    events.dispatch_event(ticket, sup)
    events.dispatch_event(ticket, sup)
    if not invalid:
        assert not errors and tid not in workers.RUNNING
        [parked] = workers.PENDING
        assert parked["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]
        if delayed:
            assert tid in registry.live() and not (released or execution.result.done())
            assert restart_retention.publish_pending_parks(q, "retry_presence_park")
        assert execution.initial.result(timeout=0).status == "continuing"
        assert execution.result.exception(timeout=0).code == "presence_turn_parked"
        assert answered == [()]  # the retained reply was set before the reservation returned
    else:
        assert [error["type"] for error in errors] == ["worker_event_handler_error"]
        assert "has no live durable row" in errors[0]["error"]
        held = meta[worker_health.HELD_WORDS]
        assert not (held.ticket or held.receiving or held.words or released or workers.PENDING)
        events.dispatch_event(event, sup)  # the same physical word can no longer acquire a receiver
        worker_health._resend_settled_words()
        assert bus == [ticket] and workers.RUNNING[tid] is meta
        if outcome == "saved-terminal":
            write_task_result(root, tid, "completed", result="kept answer", artifact_status="ready")
        if outcome == "owner-stop":
            request_cancel(root, tid, reason="owner stop", source="owner_stop")
        worker_health.retry_terminal_file_recoveries()
        worker_health._recover_terminal_files(jobs.get_nowait())
        if outcome == "owner-stop":
            assert bus == [ticket] and workers.RUNNING[tid] is meta and active_intent(root, tid)
            assert q.cancel_task_custody(tid) == q.CANCEL_CANCELLED
            events.dispatch_event(bus[-1], sup)  # the committed Stop owns publication
            assert active_intent(root, tid) is None
        else:
            worker_health._resend_settled_words()
            [original, final] = bus
            assert original is ticket and final["type"] == "task_done"
            events.dispatch_event(final, sup)
            events.dispatch_event(final, sup)
        stored = load_task_result(root, tid)
        expected = {"invalid-pause": "failed", "saved-terminal": "completed", "owner-stop": "cancelled"}
        assert stored["status"] == expected[outcome]
        if outcome == "saved-terminal":
            assert stored["result"] == "kept answer"
        if outcome == "invalid-pause":
            assert stored["reason_code"] == "task_done_lifecycle_fault"
        assert tid not in workers.RUNNING and not workers.PENDING
        assert isinstance(execution.result.exception(timeout=0), PresenceTurnInterrupted)
    worker_health._resend_settled_words()
    assert released == [1] and tid not in registry.live()


@pytest.mark.parametrize("publish_first", [True, False], ids=["certified-before-exit", "exit-before-publication-retry"])
@pytest.mark.usefixtures("fake_lane_controller")
def test_a_moved_presence_park_and_its_carriers_death_settle_the_same_waiter(root, monkeypatch, executions, publish_first):
    """Death can first observe the busy slot after a normal park has moved its row, before its barrier writes."""
    from queue import Queue

    from ouroboros import budget_pause as bp
    from ouroboros.task_store import patch_document
    from supervisor import events, queue as q, restart_retention, task_reaper, worker_health, workers
    from supervisor.log_addressing import TurnEventQueue
    from tests._worker_recovery_helpers import _pool_events, _WorkerJobDouble

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    _admit_lane_row(built)
    meta = workers.RUNNING[tid]
    carrier = workers.WORKERS[meta["worker_id"]]
    alive, native_job = [True], _WorkerJobDouble()
    carrier.proc = SimpleNamespace(pid=4242, is_alive=lambda: alive[0], exitcode=1, join=lambda **_kw: None,
                                   _ouroboros_worker_job=native_job)
    _ctx, _limit, pause = _pause(root, monkeypatch, task_id=tid)
    bp.end_dispatch_fence(tid)
    patch_document(root, tid, lambda current: {**current, "metadata": built["metadata"], "presence_continuation": {
        "initial": {"status": "continuing", "outcome": "deferred", "text": "", "output_ref": "", "work_ref": ""},
        "continuation_version": 1, "event_identity": built["metadata"]["presence_event_identity"]}})
    _move(root, tid, PROJECT)
    registry, execution, released = executions(tid)
    answered, errors = [], []
    execution.result.add_done_callback(lambda _future: answered.append(tuple(released)))
    jobs, bus = Queue(), _pool_events(workers, monkeypatch)
    sup = _supervisor_ctx(root, workers, q, [], [])
    sup.append_jsonl = lambda _path, row: errors.append(row)
    monkeypatch.setattr(q, "_reap_queue", jobs)
    monkeypatch.setattr(q, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)

    def publish(reason):
        assert reason == "budget_pause_exact_continuation"
        assert tid not in workers.RUNNING and carrier.busy_task_id == tid
        assert not execution.result.done() and not released
        alive[0] = False
        with q._queue_lock:
            workers._ensure_workers_healthy_locked(q)
        return publish_first and q.publish_queue_snapshot(reason=reason)

    sup.publish_queue_snapshot = publish
    endpoint = TurnEventQueue(SimpleNamespace(put=bus.append), tid, built["chat_id"],
                              phase_generation=meta["phase_generation"], telemetry_only=True)
    pause_word = bp.pause_event(built, pause)
    pause_word.pop("worker_id")
    endpoint.put(pause_word)
    stamped = bus.pop()
    events.dispatch_event(stamped, sup)
    [parked] = workers.PENDING
    assert parked["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]
    death = jobs.get_nowait()
    assert death["meta"] is None and death["task_id"] == tid  # real admission/death capture after the transfer

    with pytest.raises(task_reaper.TerminalFileRecoveryPending, match="Job has not settled"):
        worker_health.recover_confirmed_dead_worker(death)
    frame = {"type": "presence_turn_settled", "turn_id": tid, "task_id": tid, "physical_id": tid,
             "worker_id": carrier.wid, "pid": carrier.proc.pid, "attempt": 1, "parked": pause["pause_id"],
             "error": {"kind": "presence", "code": "presence_turn_parked", "disposition": "retained",
                       "turn_ref": tid, "custody": "queued"}}
    events.dispatch_event(frame, sup)  # a buffered frame cannot bypass this holder's ongoing death proof
    assert not released and tid in registry.live()
    assert execution.result.done() is publish_first

    def respawn(_queue, _workers, wid, *, expected_worker):
        assert expected_worker is carrier and native_job.settled
        _slot(workers, wid, 5151, None, lane="project")

    monkeypatch.setattr(task_reaper, "_respawn_after_reap", respawn)
    native_job.settles_on = len(native_job.settles) + 1
    worker_health.recover_confirmed_dead_worker(death)
    assert workers.WORKERS[carrier.wid] is not carrier  # replacement does not wait for queue I/O
    if not publish_first:
        assert not (released or execution.initial.done() or execution.result.done()) and tid in registry.live()
        assert restart_retention.publish_pending_parks(q, "retry_presence_park")
    assert execution.initial.result(timeout=0).status == "continuing"
    assert execution.result.exception(timeout=0).code == "presence_turn_parked"
    assert answered == [()] and released == [1] and tid not in registry.live()

    replacement = workers.WORKERS[carrier.wid]
    replacement.busy_task_id = tid
    workers.PENDING.remove(parked)
    new = workers.RUNNING[tid] = {**meta, "phase_generation": "replacement-handoff"}
    new_registry, new_execution, new_released = executions(tid)
    events.dispatch_event(stamped, sup)
    events.dispatch_event(frame, sup)
    worker_health.recover_confirmed_dead_worker(death)  # replay of an old proof cannot touch a replacement
    assert workers.RUNNING[tid] is new and replacement.busy_task_id == tid and not errors
    assert tid in new_registry.live() and not (new_released or new_execution.result.done())


@pytest.fixture
def pause_carrier(root, monkeypatch, executions, native_guard, fake_lane_controller):
    """Real lane, Host futures, queue and health recovery; only the process and its Job are doubles."""
    from queue import Queue

    from ouroboros.queue_observation import load_queue_document
    from supervisor import queue as q, task_reaper, workers
    from tests._worker_recovery_helpers import _pool_events, _WorkerJobDouble

    seed, built = _seed_and_built(root)
    tid = built["id"]
    registry, execution, released = executions(tid, identity=built["metadata"]["presence_event_identity"],
                                               dispatch=lambda _execution: _admit_lane_row(built))
    meta = workers.RUNNING[tid]
    carrier = workers.WORKERS[meta["worker_id"]]
    alive, job, reaper = [True], _WorkerJobDouble(), Queue()
    carrier.proc = SimpleNamespace(pid=4242, is_alive=lambda: alive[0], exitcode=1, join=lambda **_kw: None,
                                   _ouroboros_worker_job=job)
    answers, errors, bus = [], [], _pool_events(workers, monkeypatch)
    sup = _supervisor_ctx(root, workers, q, [], [])
    sup.append_jsonl = lambda _path, row: errors.append(row)
    sup.persist_queue_snapshot = q.publish_queue_snapshot
    sup.publish_queue_snapshot = q.publish_queue_snapshot
    monkeypatch.setattr(q, "_reap_queue", reaper)
    monkeypatch.setattr(q, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda _pid: None)
    monkeypatch.setattr(workers, "_get_chat_agent", lambda: pytest.fail("recovery must not build a chat agent"))

    def capture_death(expected_meta=meta):
        alive[0] = False
        with q._queue_lock:
            workers._ensure_workers_healthy_locked(q)
        death = reaper.get_nowait()
        assert death["meta"] is expected_meta and death["worker"] is carrier and death["task_id"] == tid
        return death

    def respawn(_queue, _workers, wid, *, expected_worker):
        assert expected_worker is carrier and job.settled
        assert carrier.busy_task_id is None or tid not in workers.RUNNING
        _slot(workers, wid, 5151, None, lane="project")

    def pending_on_disk():
        return [row["task"] for row in load_queue_document(root, fresh=True)["pending"] if row["id"] == tid]

    # The first result visible to the Host has durable queue custody. Capacity may come before an ordinary live
    # carrier's settlement reply, but a reaped carrier owes both proven exit and the park's snapshot.
    execution.result.add_done_callback(lambda _future: answers.append((job.settled, bool(pending_on_disk()))))
    monkeypatch.setattr(task_reaper, "_respawn_after_reap", respawn)
    return SimpleNamespace(seed=seed, built=built, tid=tid, meta=meta, carrier=carrier, native_job=job,
                           registry=registry, execution=execution, released=released, answers=answers,
                           errors=errors, bus=bus, sup=sup, capture_death=capture_death, pending_on_disk=pending_on_disk)


@pytest.mark.parametrize("retry_publication", [False, True], ids=["first-publication", "publication-retry"])
def test_a_dead_moved_presence_carrier_without_a_pause_word_releases_after_the_exact_park(
        root, monkeypatch, pause_carrier, retry_publication):
    """The author's real checkpoint persists before even the runner's yield or Pause word exists."""
    from ouroboros import budget_pause as bp
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import queue as q, restart_retention, task_reaper, worker_health, workers
    from supervisor.owner_pause_control import request_owner_pause
    from tests._budget_pause_exact_helpers import _fast_hold, _loop_ctx, _quiet_external

    p = pause_carrier
    write_task_result(root, p.tid, "running", result="Task is running.", source="presence", _is_direct_chat=True,
                      task_contract=p.built["task_contract"], metadata=p.built["metadata"], chat_id=p.built["chat_id"])
    _move(root, p.tid, PROJECT)
    pressed = request_owner_pause(p.tid, request_id="death-before-exact-pause-word")
    assert pressed["ok"], pressed
    _fast_hold(monkeypatch, bp)
    _quiet_external(monkeypatch, bp)
    ctx, limit = _loop_ctx(root, p.tid, direct=True)
    ctx.owner_wait_callback, ctx.task_metadata = None, p.built["metadata"]
    ctx.model_wait_context = SimpleNamespace(task=p.built, continuation_state=lambda: {})
    try:
        with pytest.raises(bp.BudgetPauseRequested) as saved:
            bp.enter_owner_pause(limit, allow_warm=False)
    finally:
        bp.end_dispatch_fence(p.tid)
    pause = bp.budget_pause_row(root, p.tid)
    assert pause["pause_id"] == saved.value.pause["pause_id"] and pause["state"] == bp.STATE_PAUSING
    assert pause["owner_fence_id"] == pressed["fence_id"] and pause["source_ref"]
    source = json.loads(read_actor_source_bytes(root, p.tid, pause["source_ref"]))
    assert (source["task_id"], source["task_attempt"], source["pause_id"]) == (p.tid, 1, pause["pause_id"])
    assert not load_task_result(root, p.tid, strict=True).get("presence_continuation")
    assert not p.bus and not workers.PENDING  # not even a buffered carrier pause; no handler was called

    death = p.capture_death()
    with pytest.raises(task_reaper.TerminalFileRecoveryPending, match="Job has not settled"):
        worker_health.recover_confirmed_dead_worker(death)
    assert workers.RUNNING[p.tid] is p.meta and workers.WORKERS[p.carrier.wid] is p.carrier
    assert not (p.released or p.execution.result.done() or p.pending_on_disk())
    p.native_job.settles_on = len(p.native_job.settles) + 1
    with monkeypatch.context() as fault:
        if retry_publication:
            fault.setattr(q, "publish_queue_snapshot", lambda **_kw: False)
        worker_health.recover_confirmed_dead_worker(death)
    assert workers.WORKERS[p.carrier.wid] is not p.carrier and p.tid not in workers.RUNNING
    [parked] = workers.PENDING
    assert parked["task_contract"] == p.built["task_contract"] and parked["_attempt"] == 1
    assert parked["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]
    if retry_publication:
        assert "_park_confirmation" in parked and not (p.released or p.execution.result.done() or p.pending_on_disk())
        assert restart_retention.publish_pending_parks(q, "retry_presence_park")
    [persisted] = p.pending_on_disk()
    assert persisted["_budget_pause"]["checkpoint"]["source_ref"] == pause["source_ref"]
    assert bp.budget_pause_row(root, p.tid)["state"] == bp.STATE_PAUSED
    assert not (p.errors or p.bus or parked.get("_budget_pause_resume") or parked.get("_working_recovery"))
    for future in (p.execution.initial, p.execution.result):
        error = future.exception(timeout=0)
        assert (error.code, error.disposition, error.custody) == ("presence_turn_parked", "retained", "queued")
    worker_health.recover_confirmed_dead_worker(death)
    assert p.answers == [(True, True)] and p.released == [1] and p.tid not in p.registry.live()


@pytest.mark.parametrize("delivery", ["normal", "dead-no-settlement", "dead-buffered-settlement", "dead-publication-retry",
                                      "live-then-dead", "live-frame-before-publication", "dead-resume-before-retry"])
def test_a_moved_presences_prestart_pause_word_releases_its_exact_host_once(
        root, monkeypatch, executions, pause_carrier, delivery):
    """A fresh Presence body has not run, but the turn already has its durable RUNNING row and can be moved/paused."""
    from os import getpid

    from ouroboros import budget_pause as bp, platform_layer, presence_carrier, utils
    from ouroboros.settings_integrity import task_settings_snapshot
    from ouroboros.task_results import load_task_result
    from supervisor import events, queue as q, restart_retention, task_reaper, worker_health, workers
    from supervisor.log_addressing import TurnEventQueue
    from supervisor.owner_pause_control import request_owner_pause
    from tests.test_prestart_storage_wait import _host

    p = pause_carrier
    pressed = []
    agent = _host(root, lambda _task: pytest.fail("a pre-start Pause must not enter the task body"))

    def prepare(task, _settings):
        assert task["id"] == p.tid and load_task_result(root, p.tid, strict=True)["status"] == "running"
        _move(root, p.tid, PROJECT)
        pressed.append(request_owner_pause(p.tid, request_id="presence-prestart-pause"))
        assert pressed[-1]["ok"], pressed[-1]
        return object(), object()  # handle_task's real final control probe sees the new fence

    agent._prepare_task_start = prepare
    endpoint = TurnEventQueue(SimpleNamespace(put=p.bus.append), p.tid, p.built["chat_id"],
                              phase_generation=p.meta["phase_generation"], telemetry_only=True)
    agent._event_queue = endpoint
    monkeypatch.setattr("ouroboros.presence_admission.admit_presence_turn", lambda **_kw: _admission())
    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **_kw: agent)
    monkeypatch.setattr("ouroboros.subagent_runtime.apply_task_start_settings_or_disclose",
                        lambda *_a, **_k: task_settings_snapshot({}, {}))
    monkeypatch.setattr("ouroboros.presence_continuation._custody_blockers", lambda *_a, **_k: [])
    monkeypatch.setattr(presence_carrier, "os", SimpleNamespace(getpid=lambda: p.carrier.proc.pid))
    own_pid = getpid()

    def own_start_time(pid):
        if pid != own_pid:
            pytest.fail(f"unexpected process start-time lookup for PID {pid}")
        return "fixture-birth"

    with monkeypatch.context() as worker:
        # TaskModelWait reads this process's birth; the carrier PID above is only a frame stamp.
        worker.setattr(platform_layer, "process_start_time", own_start_time)
        worker.setenv(utils.WORKER_PROCESS_ENV, "1")
        presence_carrier.carry_presence_turn({**p.seed, "_execution_owner": p.meta["task"]["_execution_owner"]},
                                             endpoint, root, root, worker_id=p.carrier.wid)
    [pause] = [row for row in p.bus if row["type"] == "budget_pause"]
    [settled] = [row for row in p.bus if row["type"] == "presence_turn_settled"]
    assert not any(row["type"] in {"task_done", "main_llm_call_state"} for row in p.bus)
    p.bus.clear()
    limit = pause["resource_limit"]
    assert pause["phase_generation"] == p.meta["phase_generation"] and "worker_id" not in pause
    assert (limit["before_task_start"], limit["physical_calls"], limit["fence_id"]) == (True, 0, pressed[0]["fence_id"])
    assert settled["parked"] == "before_task_start" and not bp.budget_pause_row(root, p.tid)

    death = p.capture_death() if delivery.startswith("dead-") else None
    write = q.atomic_write_text

    def fail_snapshot(path, text):
        return False if path == q.QUEUE_SNAPSHOT_PATH else write(path, text)

    with monkeypatch.context() as first:
        if delivery == "live-frame-before-publication":
            first.setattr(q, "atomic_write_text", fail_snapshot)
        events.dispatch_event(pause, p.sup)
    if death is None:
        if delivery == "live-frame-before-publication":
            events.dispatch_event(settled, p.sup)
            assert not (p.execution.result.done() or p.released or p.pending_on_disk())
            assert restart_retention.publish_pending_parks(q, "retry_presence_park")
        else:
            assert p.pending_on_disk() and not p.released
            if delivery == "live-then-dead":
                death = p.capture_death(None)  # health itself captures the busy slot, whose RUNNING row moved
                with pytest.raises(task_reaper.TerminalFileRecoveryPending, match="Job has not settled"):
                    worker_health.recover_confirmed_dead_worker(death)
                assert not p.released and p.tid in p.registry.live()
                p.native_job.settles_on = len(p.native_job.settles) + 1
                worker_health.recover_confirmed_dead_worker(death)  # the carrier never sends its settlement
            else:
                events.dispatch_event(settled, p.sup)
    else:
        assert workers.RUNNING[p.tid] is p.meta and p.meta[worker_health.HELD_WORDS].words
        with pytest.raises(task_reaper.TerminalFileRecoveryPending, match="Job has not settled"):
            worker_health.recover_confirmed_dead_worker(death)
        worker_health._resend_settled_words()
        assert not (p.bus or p.released or p.execution.result.done() or p.pending_on_disk())
        if delivery == "dead-buffered-settlement":
            events.dispatch_event(settled, p.sup)  # the carrier's second frame, before native Job exit is proven
        p.native_job.settles_on = len(p.native_job.settles) + 1
        worker_health.recover_confirmed_dead_worker(death)
        worker_health._resend_settled_words()
        [ticket] = p.bus
        assert workers.WORKERS[p.carrier.wid] is not p.carrier and not p.pending_on_disk()
        retry = delivery in {"dead-publication-retry", "dead-resume-before-retry"}
        with monkeypatch.context() as first:
            if retry:
                first.setattr(q, "atomic_write_text", fail_snapshot)
            events.dispatch_event(ticket, p.sup)
        events.dispatch_event(ticket, p.sup)
        if retry:
            assert "_park_confirmation" in workers.PENDING[0]
            assert not (p.released or p.execution.result.done() or p.pending_on_disk())
            if delivery == "dead-resume-before-retry":
                _resume_the_unwritten_prestart_park(root, monkeypatch, p)
                return
            assert restart_retention.publish_pending_parks(q, "retry_presence_park")

    [parked] = workers.PENDING
    [persisted] = p.pending_on_disk()
    assert parked["_attempt"] == 1 and parked["task_contract"] == pause["task"]["task_contract"]
    assert persisted["_budget_pause"]["fence_id"] == limit["fence_id"]
    assert persisted["_budget_pause"]["before_task_start"] is True and persisted["_budget_pause"]["physical_calls"] == 0
    assert p.tid not in workers.RUNNING and not (p.errors or parked.get("_working_recovery"))
    assert p.answers == [(death is not None and delivery != "live-then-dead", True)]
    assert p.released == [1] and p.tid not in p.registry.live()
    error = p.execution.result.exception(timeout=0)
    assert (error.code, error.disposition, error.custody) == ("presence_turn_parked", "retained", "queued")
    if death is not None:
        # Delivery replay after a later occupant bound the same id and ordinal cannot touch its Host execution.
        successor = workers.WORKERS[p.carrier.wid]
        successor.busy_task_id = p.tid
        workers.PENDING.remove(parked)
        new = workers.RUNNING[p.tid] = {"task": parked, "worker_id": successor.wid, "attempt": 1,
                                       "phase_generation": "later-dispatch"}
        registry, execution, released = executions(p.tid)
        events.dispatch_event(pause, p.sup)
        events.dispatch_event(settled, p.sup)
        worker_health.recover_confirmed_dead_worker(death)
        assert workers.RUNNING[p.tid] is new and successor.busy_task_id == p.tid
        assert p.tid in registry.live() and not (execution.result.done() or released) and p.released == [1]


def _resume_the_unwritten_prestart_park(root, monkeypatch, p):
    from ouroboros import presence_carrier
    from ouroboros.control_actor import owner_door
    from ouroboros.owner_pause import fence_closed, read_fence
    from supervisor import queue as q, worker_assignment, workers

    assert fence_closed(read_fence(root, p.tid))
    with owner_door("api_task_resume"):
        outcome = q.resume_budget_paused_task(p.tid)
    assert outcome["ok"], outcome
    [queued] = workers.PENDING
    [saved] = p.pending_on_disk()
    assert (p.execution.result.done(), bool(queued.get("budget_resumed_at")), bool(saved.get("budget_resumed_at"))) == (
        True, True, True)
    assert p.released == [1] and p.answers == [(True, True)] and p.tid not in p.registry.live()
    point = p.execution.result.exception(timeout=0)
    assert (point.code, point.disposition, point.custody) == ("presence_turn_parked", "retained", "queued")
    assert not fence_closed(read_fence(root, p.tid)) and not (queued.get("_budget_pause") or saved.get("_budget_pause"))
    assert saved["budget_resumed_at"] == queued["budget_resumed_at"] and not saved.get("_park_confirmation")
    presence_carrier.adopt_saved_records([saved], root)  # the boot reader of this published record
    entered, frames = [], []
    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **_kw: SimpleNamespace(
        handle_task=lambda task: entered.append((task["id"], task["_attempt"], task["budget_resumed_at"])) or []))
    assert presence_carrier.carry_saved_turn(worker_assignment._settled_running_task(saved, {}),
                                             SimpleNamespace(put=frames.append), root, root) == []
    assert entered == [(p.tid, 1, queued["budget_resumed_at"])] and not frames


@pytest.fixture
def stepped_presence_thread(monkeypatch):
    from supervisor import inline_carrier, queue as q

    class SteppedThread:
        def __init__(self, *, target, name, daemon):
            self.target, self.alive = target, False

        def start(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def run(self):
            assert self.alive and not q._queue_lock._is_owned()
            try:
                self.target()
            finally:
                self.alive = False

    monkeypatch.setattr(inline_carrier, "threading", SimpleNamespace(Thread=SteppedThread))


def _refuse_update_pool_respawn(monkeypatch, bus):
    """Start from a stopped pool; the real abort door reopens admission but its first birth fails."""
    from queue import Queue

    from ouroboros.gateway.control import _respawn_workers_after_failed_update
    from supervisor import conversation_lane, restart_retention, update_merge, worker_process, workers

    def refuse_birth(_ctx, _wid, _in_q, out_q, *_args, **_kwargs):
        assert out_q is bus
        raise OSError("worker creation refused")

    monkeypatch.setattr(conversation_lane, "_RETURNS_WAITING", [0])
    conversation_lane.arm(None)
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "managed_update:smart")
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "managed_update")
    monkeypatch.setattr(workers, "_CTX", None)
    monkeypatch.setattr(workers, "mp", SimpleNamespace(get_context=lambda _method: SimpleNamespace(Queue=Queue)))
    monkeypatch.setattr(restart_retention, "_update_returns", {})
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    monkeypatch.setattr(worker_process, "spawn_worker_process", refuse_birth)
    _respawn_workers_after_failed_update()
    assert not workers.repo_writer_admission_closed() and not conversation_lane.armed()
    assert conversation_lane.spawn_refusal() == "carrier_spawn_refused:OSError"


@pytest.mark.parametrize("pause_kind", ["exact", "prestart"])
@pytest.mark.parametrize("delivery", ["exit-before-park", "exit-after-publication", "exit-before-retry", "frame-first",
                                     "update-respawn-refused"])
@pytest.mark.usefixtures("native_guard", "fake_lane_controller", "stepped_presence_thread")
def test_a_moved_inline_presence_returns_its_host_after_the_certified_park(
        root, monkeypatch, executions, pause_kind, delivery, request):
    """The degraded carrier returns to the exact park, including with an unarmed but still serving supervisor."""
    _exercise_inline_presence_park(root, monkeypatch, executions, pause_kind, delivery, request)


@pytest.mark.parametrize("delivery", ["exit-before-read", "read-before-exit", "exit-during-read",
                                      "repeated-read-busy", "stop-during-retry", "handoff-during-retry",
                                      "exit-before-read-ioerr", "exit-before-read-cantopen", "retry-open-truncate"])
@pytest.mark.usefixtures("native_guard", "fake_lane_controller", "stepped_presence_thread")
def test_an_unread_inline_presence_pause_keeps_its_exact_waiter(root, monkeypatch, executions, delivery, request):
    """Fault the pause row's first read, not publication, while a serving supervisor drains the fallback bus."""
    _exercise_inline_presence_park(root, monkeypatch, executions, "exact", delivery, request, unread=True)


@pytest.mark.usefixtures("native_guard", "fake_lane_controller", "stepped_presence_thread")
def test_an_unread_inline_owner_pause_can_park_before_its_external_writer_exits(root, monkeypatch, executions, request):
    _exercise_inline_presence_park(root, monkeypatch, executions, "exact", "live-external-writer", request, unread=True)


@pytest.mark.usefixtures("native_guard", "fake_lane_controller", "stepped_presence_thread")
def test_a_stop_committed_during_the_first_unread_inline_pause_releases_its_host(root, monkeypatch, executions, request):
    _exercise_inline_presence_park(root, monkeypatch, executions, "exact", "stop-during-first-read", request, unread=True)


@pytest.mark.parametrize("stop_at", ["before-retry", "after-park"])
@pytest.mark.usefixtures("native_guard", "fake_lane_controller", "stepped_presence_thread")
def test_stop_while_inline_owner_pause_holds_host(root, monkeypatch, executions, request, stop_at):
    _exercise_inline_presence_park(root, monkeypatch, executions, "exact", "live-external-writer", request,
                                   unread=True, stop_at=stop_at)


@pytest.mark.usefixtures("native_guard", "fake_lane_controller", "stepped_presence_thread")
def test_a_stop_committed_during_unread_inline_pause_survives_a_busy_terminal_read(
        root, monkeypatch, executions, request):
    _exercise_inline_presence_park(root, monkeypatch, executions, "exact", "stop-during-first-read", request,
                                   unread=True, terminal_busy=True)


@pytest.mark.parametrize(("pause_kind", "delivery"), [
    pytest.param("exact", "stop-before-snapshot", id="stop-before-snapshot"),
    pytest.param("exact", "stop-during-return", id="stop-during-return"),
    pytest.param("exact", "stop-after-return", id="stop-after-return"),
    pytest.param("prestart", "prestart-stop-unconfirmed", id="prestart-stop-unconfirmed"),
    pytest.param("prestart", "prestart-stop-certified", id="prestart-stop-certified"),
    pytest.param("prestart", "prestart-stop-before-drain", id="prestart-stop-before-drain"),
    pytest.param("prestart", "prestart-stop-drain-while-live", id="prestart-stop-drain-while-live"),
    pytest.param("prestart", "prestart-stop-retry-before-read", id="prestart-stop-retry-before-read"),
    pytest.param("prestart", "prestart-stop-settled-while-live", id="prestart-stop-settled-while-live"),
    pytest.param("prestart", "prestart-stop-drain-during-miss-delivery", id="prestart-stop-drain-during-miss-delivery"),
])
@pytest.mark.usefixtures("native_guard", "fake_lane_controller", "stepped_presence_thread")
def test_stop_before_inline_presence_park_confirmation_releases_its_host(
        root, monkeypatch, executions, request, pause_kind, delivery):
    """Stop owes this park's Host settlement, but only the carrier can give back its own hold."""
    _exercise_inline_presence_park(root, monkeypatch, executions, pause_kind, delivery, request,
                                   unread=delivery in {"stop-during-return", "stop-after-return"})


def _exercise_inline_presence_park(root, monkeypatch, executions, pause_kind, delivery, request, *, unread=False,
                                   stop_at=None, terminal_busy=False):
    from os import getpid
    from threading import Event, Thread, get_ident
    from time import monotonic

    from ouroboros import budget_pause as bp, platform_layer, presence_carrier
    from ouroboros.queue_observation import load_queue_document, queue_stamp
    from ouroboros.server_liveness import drain_worker_events
    from ouroboros.settings_integrity import task_settings_snapshot
    from ouroboros.store import StoreBusy
    from supervisor import conversation_lane, events, queue as q, queue_publication, restart_retention, worker_process, workers
    from supervisor.event_observation import ObservedEventQueue
    from supervisor.owner_pause_control import request_owner_pause
    from tests.test_conversation_lane_presence import _payload

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    bus, errors, entered, answers, returns = [], [], [], [], []
    sup = _supervisor_ctx(root, workers, q, [], [])
    sup.append_jsonl = lambda _path, row: errors.append(row)
    sup.publish_queue_snapshot = q.publish_queue_snapshot
    stop_on_return = delivery in {"stop-during-return", "stop-after-return"}
    read_io_error = delivery in {"exit-before-read-ioerr", "exit-before-read-cantopen", "retry-open-truncate"}
    threaded_return = stop_on_return or delivery == "exit-during-read"
    stop_before_snapshot = delivery == "stop-before-snapshot"
    stop_live_prestart = delivery in {"prestart-stop-unconfirmed", "prestart-stop-certified"}
    settled_while_live = delivery == "prestart-stop-settled-while-live"
    drain_during_miss = delivery == "prestart-stop-drain-during-miss-delivery"
    retry_before_read = drain_during_miss or delivery == "prestart-stop-retry-before-read"
    stop_before_prestart_read = settled_while_live or retry_before_read or delivery in {
        "prestart-stop-before-drain", "prestart-stop-drain-while-live"}
    consumer_bus = (ObservedEventQueue() if unread or stop_before_snapshot or stop_live_prestart
                    or stop_before_prestart_read or delivery == "update-respawn-refused" else None)
    issued, return_now, returned = Event(), Event(), Event()
    fault_reads, stop_id, prestart_stop = [], None, None
    live_settlement = None

    def pending_on_disk():
        return next((row["task"] for row in load_queue_document(root, fresh=True)["pending"] if row["id"] == tid), None)

    write = q.atomic_write_text

    def fail_snapshot(path, text):
        return False if path == q.QUEUE_SNAPSHOT_PATH else write(path, text)

    def drain():
        for _ in range(32):
            if not drain_worker_events(endpoint, sup, [monotonic(), {}, 0.0, None],
                                       on_restart=lambda *_a: pytest.fail("no restart follows an aborted update")):
                if not consumer_bus.qsize():
                    return
        pytest.fail("the Presence event bus did not drain")

    def fail_store_open(fault, message, code_name):
        import sqlite3

        from ouroboros import store

        faults = []

        def unavailable(path, _tier, **kwargs):
            assert path == store.store_path(root) and not q._queue_lock._is_owned()
            if code_name == "SQLITE_IOERR_TRUNCATE":
                assert kwargs["wait_sec"] == 0
            faults.append(code_name)
            error = sqlite3.OperationalError(message)
            if (code := getattr(sqlite3, code_name, None)) is not None:
                error.sqlite_errorcode = code
                error.sqlite_errorname = code_name
            raise error

        fault.setattr(store, "connection", unavailable)
        return faults

    def fail_pause_read(fault):
        original, receiver = bp.budget_pause_row, get_ident()

        def busy(drive, task_id):
            if get_ident() != receiver:
                return original(drive, task_id)  # the producer's custody read is not the failing read
            assert (drive, task_id) == (root, tid) and not q._queue_lock._is_owned()
            fault_reads.append(slot.proc.is_alive())
            if delivery == "exit-during-read":
                return_now.set()
                assert returned.wait(5), "the inline body did not finish while the read was in progress"
            if delivery == "exit-before-read-cantopen":
                with fault.context() as opening:
                    fail_store_open(opening, "unable to open database file", "SQLITE_CANTOPEN")
                    return original(drive, task_id)
            if read_io_error:
                import sqlite3

                from ouroboros import store_hot_facts

                def fail_read(txn, ids):
                    assert txn.root == root and ids == [tid]
                    error = sqlite3.OperationalError("disk I/O error")
                    if hasattr(sqlite3, "SQLITE_IOERR_READ"):
                        error.sqlite_errorcode = sqlite3.SQLITE_IOERR_READ
                    raise error

                # Only this transaction fails. The real store translates the SQLite error.
                with fault.context() as query:
                    query.setattr(store_hot_facts, "_read_rows", fail_read)
                    return original(drive, task_id)
            raise StoreBusy("the exact pause row is momentarily unreadable", reason="contention")

        fault.setattr(bp, "budget_pause_row", busy)

    def put(frame):
        nonlocal stop_id, prestart_stop, live_settlement
        bus.append(frame)
        if consumer_bus is not None:
            consumer_bus.put(frame)
            if frame["type"] == "budget_pause" and "resource_limit" in frame:
                if stop_live_prestart:
                    stop_id = _stop_live_inline_prestart(monkeypatch, tid, slot, sup, execution, released, drain,
                                                         pending_on_disk, certified=delivery == "prestart-stop-certified")
                elif stop_before_prestart_read:
                    prestart_stop = _stop_before_inline_prestart_read(root, tid, slot, frame)
                    if delivery == "prestart-stop-drain-while-live":
                        drain()
                    if (workers.RUNNING.get(tid) is not meta or slot.busy_task_id != tid
                            or workers.PENDING or pending_on_disk()
                            or execution.initial.done() or execution.result.done() or released):
                        pytest.fail("Stop and the unread pre-start Pause must not park or release a live holder")
                elif delivery == "read-before-exit":
                    with monkeypatch.context() as fault:
                        fail_pause_read(fault)
                        drain()
                    assert not (pending_on_disk() or execution.result.done() or released)
                elif threaded_return:
                    issued.set()
                    assert return_now.wait(5), "the receiver did not reach the failing read"
            elif unread and frame["type"] == "presence_turn_settled" and delivery == "read-before-exit":
                drain()  # exercise the parked frame while its pseudo-slot is still alive
                assert not (pending_on_disk() or execution.result.done() or released)
            elif settled_while_live and frame["type"] == "presence_turn_settled":
                assert prestart_stop and slot.proc.is_alive() and frame["worker_id"] == slot.wid
                phase = (tid, meta["phase_generation"])
                assert consumer_bus.delivery_outstanding(phase)  # the actual Pause still precedes this frame
                drain()  # the producer has not entered inline finally yet
                assert not consumer_bus.delivery_outstanding(phase)
                assert not (workers.PENDING or pending_on_disk() or errors)
                live_settlement = (execution.initial.done(), execution.result.done(), tuple(released))
            return
        if frame["type"] == "budget_pause" and delivery != "exit-before-park":
            with monkeypatch.context() as fault:
                if delivery == "exit-before-retry":
                    fault.setattr(q, "atomic_write_text", fail_snapshot)
                events.dispatch_event(frame, sup)
            assert execution.result.done() is (delivery != "exit-before-retry")
            assert not released and tid in registry.live() and slot.proc.is_alive()
        if frame["type"] == "presence_turn_settled" and delivery == "frame-first":
            events.dispatch_event(frame, sup)  # control: the normal frame returns the reservation first
            assert released == [1]

    def author(task):
        entered.append(task["id"])
        _move(root, tid, PROJECT)
        if pause_kind == "prestart":
            pause = request_owner_pause(tid, request_id="inline-prestart-pause")
            assert pause["ok"], pause
            waiter = SimpleNamespace(drive_root=root, executed_seconds=lambda: 0, prestart_pause_fence=pause)
            halted = RuntimeError("start probe saw the owner Pause")
            halted.before_task_start, halted.control_reason = True, bp.RAIL_OWNER_PAUSE
            return [bp.prestart_pause_event(task, halted, waiter)]
        if delivery == "live-external-writer" or read_io_error:
            return _save_inline_owner_pause(root, monkeypatch, task, writer_open=not read_io_error)
        _ctx, _limit, pause = _pause(root, monkeypatch, task_id=tid)
        bp.end_dispatch_fence(tid)
        return [bp.pause_event(task, pause)]

    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", id(workers.WORKERS))
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", [""])
    monkeypatch.setattr(worker_process, "job_refused", lambda: True)
    monkeypatch.setattr(workers, "REPO_DIR", root)
    monkeypatch.setattr(workers, "get_event_q", lambda **_kw: SimpleNamespace(put=put))
    monkeypatch.setattr(workers, "send_with_budget", lambda *_a, **_kw: None)
    sup.send_with_budget = workers.send_with_budget  # drain also consumes the ordinary chat message after Stop
    monkeypatch.setattr("ouroboros.presence_admission.admit_presence_turn", lambda **_kw: _admission())
    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **_kw: SimpleNamespace(handle_task=author))
    monkeypatch.setattr("ouroboros.subagent_runtime.apply_task_start_settings_or_disclose",
                        lambda *_a, **_k: task_settings_snapshot({}, {}))
    monkeypatch.setattr("ouroboros.presence_continuation._custody_blockers", lambda *_a, **_k: [])
    monkeypatch.setattr(presence_carrier, "_task_runs_open", lambda *_a: False)
    if consumer_bus is not None:
        # Deliver through the live loop's ordinary queue and drain, never straight into the pause handler.
        endpoint = SimpleNamespace(put=put, drain=consumer_bus.drain, restore_front=consumer_bus.restore_front,
                                   release_delivery=consumer_bus.release_delivery)
        monkeypatch.setattr(workers, "get_event_q", lambda **_kw: endpoint)
        monkeypatch.setattr(queue_publication, "_PUBLISHER", None)
        queue_publication.tick_publisher_started()  # this test thread steps the consumer
        queue_publication.start_queue_writer()
        request.addfinalizer(queue_publication.stop_queue_writer)
        _refuse_update_pool_respawn(monkeypatch, endpoint)
    if unread:
        from supervisor import worker_health

        tick = worker_health.ensure_workers_healthy
        if not terminal_busy:
            monkeypatch.setattr(worker_health, "retry_terminal_file_recoveries", lambda: None)
        monkeypatch.setattr(workers, "disable_exhausted_worker_pool", lambda: True)
        assert conversation_lane.spawn_refusal() == "carrier_spawn_refused:OSError"
    own_pid = getpid()

    def own_start_time(pid):
        assert pid == own_pid
        return "fixture-birth"

    monkeypatch.setattr(platform_layer, "process_start_time", own_start_time)
    registry, execution, released = executions(tid, identity=built["metadata"]["presence_event_identity"],
        dispatch=lambda waiting: presence_carrier.dispatch_presence_turn(waiting, drive_root=root,
            skill_name="telegram-bot", admission=_admission(), event=_event(), event_payload=_payload(_event()),
            staged_files=(), gate_wait=True, managed_queue=True))
    execution.result.add_done_callback(lambda _future: answers.append((bool(pending_on_disk()), tuple(released))))
    settle = registry.settle_from_frame

    def settle_off_q(*args, **kwargs):
        returns.append(q._queue_lock._is_owned())
        return settle(*args, **kwargs)

    monkeypatch.setattr(registry, "settle_from_frame", settle_off_q)
    meta = workers.RUNNING[tid]
    slot = workers.WORKERS[meta["worker_id"]]
    assert slot.wid < -1 and meta["executor"] == "inline_degraded" and slot.proc.is_alive()
    assert not execution.result.done() and not released and not bus
    if delivery == "live-external-writer":
        def first_read(fault):
            fail_pause_read(fault)
            drain()

        stop_id = _step_inline_owner_pause(root, monkeypatch, tid, slot, execution, released, first_read, tick, drain,
                                          pending_on_disk, consumer_bus, fail_snapshot, stop_at=stop_at)
    elif threaded_return:
        def body():
            try:
                slot.proc._thread.run()
            finally:
                returned.set()

        producer = Thread(target=body, daemon=True)
        producer.start()
        try:
            assert issued.wait(5), "the inline body did not put its pause"
            with monkeypatch.context() as fault:
                fail_pause_read(fault)
                drain()
            if stop_on_return:
                assert fault_reads == [True] and not errors and not consumer_bus.qsize()
                assert not consumer_bus.delivery_outstanding((tid, meta["phase_generation"]))
                assert workers.RUNNING[tid] is meta and not (workers.PENDING or execution.initial.done() or released)
                stop_id = _stop_at_inline_return(root, monkeypatch, tid, slot, tick, drain, return_now, returned,
                                                during_custody=delivery == "stop-during-return")
        finally:
            return_now.set()
            producer.join(5)
        assert not producer.is_alive()
    else:
        slot.proc._thread.run()
    assert slot.proc.exitcode == 0 and slot.wid not in workers.WORKERS and entered == [tid]
    if settled_while_live:
        assert live_settlement == (False, False, ()), (
            f"the in-flight settlement never drained, or answered before the carrier returned: {live_settlement}"
        )
    if stop_before_prestart_read:
        from ouroboros.gateway.tasks import _drive_stop
        from ouroboros.presence_executions import PresenceTurnInterrupted
        from ouroboros.task_results import load_task_result
        from supervisor.worker_health import _resend_settled_words

        assert prestart_stop is not None
        if not retry_before_read:
            drain()
            assert not (workers.PENDING or pending_on_disk())
        else:
            assert workers.RUNNING[tid] is meta and meta["_returned_inline_presence"] is slot
            assert consumer_bus.delivery_outstanding((tid, meta["phase_generation"]))
        if drain_during_miss:
            retry = _retry_stop_draining_miss_delivery(root, monkeypatch, request, tid, prestart_stop, bus,
                                                      consumer_bus, meta, drain, execution, released, errors)
        else:
            retry = _drive_stop(tid, prestart_stop, cascade=False)
        if retry_before_read:
            drain()
            assert not (workers.PENDING or pending_on_disk()), (
                f"the unread Pause parked after the same Stop returned HTTP {retry.status_code}"
            )
            assert retry.status_code in (200, 202), retry.body
        for _ in range(4):  # the ordinary health step offers any still-owed terminal to the live bus
            _resend_settled_words()
            drain()
        assert tid not in workers.RUNNING, (
            f"same Stop returned HTTP {retry.status_code}: RUNNING remains, "
            f"stored status={load_task_result(root, tid, strict=True).get('status')}, "
            f"answer={execution.result.done()}, releases={released}"
        )
        _assert_inline_stop(root, tid, prestart_stop["request_id"], registry, released, bus)
        assert q.publish_queue_snapshot(reason="test_stop_before_inline_prestart_read")
        saved = load_queue_document(root, fresh=True)
        assert queue_stamp(saved) and not any(row["id"] == tid for lane in ("pending", "running") for row in saved[lane])
        assert not (workers.PENDING or errors or consumer_bus.qsize() or bp.budget_pause_row(root, tid))
        for future in (execution.initial, execution.result):
            error = future.exception(timeout=0)
            assert isinstance(error, PresenceTurnInterrupted) or getattr(error, "code", "") == "presence_turn_cancelled"
        _same_address_replay_is_stale(root, executions, tid, sup, meta, bus, replay_stop=True)
        assert len(answers) == 1 and not answers[0][0] and returns == [False] and released == [1] and not errors
        return
    if stop_live_prestart:
        drain()  # the actual pre-start carrier has left; its later settlement cannot return capacity twice
        assert q.publish_queue_snapshot(reason="test_inline_prestart_stop")
        _assert_inline_stop(root, tid, stop_id, registry, released, bus)
        assert not (pending_on_disk() or workers.PENDING or errors or consumer_bus.qsize())
        assert len(answers) == 1 and returns == [False] and not bp.budget_pause_row(root, tid)
        _same_address_replay_is_stale(root, executions, tid, sup, meta, bus, replay_stop=True)
        assert len(answers) == 1 and released == [1] and not errors
        return
    if stop_before_snapshot:
        assert workers.RUNNING[tid] is meta and meta["_returned_inline_presence"] is slot
        stop_id = _stop_at_inline_park_barrier(monkeypatch, tid, sup, execution, drain, pending_on_disk)
    if stop_before_snapshot or stop_on_return:
        if stop_on_return:
            for _ in range(4):
                tick()
                drain()
        _assert_inline_stop(root, tid, stop_id, registry, released, bus)
        assert not (workers.PENDING or pending_on_disk() or errors or consumer_bus.qsize())
        assert len(answers) == 1 and answers[0][0] is False
        from ouroboros.presence_executions import PresenceTurnInterrupted

        for future in (execution.initial, execution.result):
            error = future.exception(timeout=0)
            assert isinstance(error, PresenceTurnInterrupted) or getattr(error, "code", "") == "presence_turn_cancelled"
        assert not bp.budget_pause_row(root, tid).get("paused_confirmed_at")
        _same_address_replay_is_stale(root, executions, tid, sup, meta, bus)
        assert len(answers) == 1 and released == [1] and not errors
        return
    if delivery == "stop-during-first-read":
        _stop_on_the_failing_read(root, monkeypatch, tid, registry, execution, released, drain, tick, bus, errors,
                                  request.getfixturevalue("caplog"), terminal_busy=terminal_busy)
        assert not (pending_on_disk() or workers.PENDING or consumer_bus.qsize())
        before_replay = errors[:]
        _same_address_replay_is_stale(root, executions, tid, sup, meta, bus)
        assert errors == before_replay and released == [1]
        return
    if delivery == "live-external-writer":
        assert fault_reads == [True]
        drain()  # the body's later settlement frame cannot answer or return its host twice
        assert not consumer_bus.qsize()
        if stop_at:
            _assert_inline_stop(root, tid, stop_id, registry, released, bus)
            assert not workers.PENDING
            assert not errors
            if stop_at == "after-park":
                # Health and bus drain do not offer the Stop's dirty revision to the writer.
                # The tick can report the injected park write failure even as it offers the new capture.
                assert q.publish_queue_changes() is not None
                assert queue_publication.drain_writer()
                assert queue_stamp(load_queue_document(root, fresh=True)), "Stop's queue snapshot was not certified"
            assert not pending_on_disk()
            from ouroboros.presence_executions import PresenceTurnInterrupted

            assert len(answers) == 1 and answers[0][0] == (stop_at == "after-park")
            error = execution.result.exception(timeout=0)
            if stop_at == "after-park":
                assert error.code == "presence_turn_parked"
            else:
                assert isinstance(error, PresenceTurnInterrupted) or getattr(error, "code", "") == "presence_turn_cancelled"
            _same_address_replay_is_stale(root, executions, tid, sup, meta, bus)
            assert len(answers) == 1 and released == [1] and not errors
            return
    elif unread:
        with monkeypatch.context() as fault:
            if delivery not in {"read-before-exit", "exit-during-read"}:
                fail_pause_read(fault)
            drain()
        assert fault_reads == [delivery in {"read-before-exit", "exit-during-read"}]
        assert not consumer_bus.delivery_outstanding((tid, meta["phase_generation"]))
        assert workers.RUNNING[tid] is meta and not workers.PENDING
        assert not (pending_on_disk() or released or execution.result.done())
        if read_io_error:
            assert meta["_returned_inline_presence"] is slot and not execution.initial.done()
        assert q.publish_queue_snapshot(reason="test_unread_presence_pause")
        [saved] = [row for row in load_queue_document(root, fresh=True)["running"] if row["id"] == tid]
        assert "held_park" not in saved and "_held_words" not in saved and "_returned_inline_presence" not in saved
        assert "_returned_inline_presence" not in saved["task"]
        tick()
        tick()  # the health tick may run again before the ticket returns: one offer only
        assert consumer_bus.qsize() == 1, "no later health tick can recover the original Pause"
        if delivery == "repeated-read-busy":
            with monkeypatch.context() as fault:
                fail_pause_read(fault)
                drain()  # discharge only the ticket, not the held word
            assert fault_reads == [False, False]
            assert not (consumer_bus.qsize() or workers.PENDING or released or execution.result.done())
            tick()
            assert consumer_bus.qsize() == 1
        if delivery == "retry-open-truncate":
            with monkeypatch.context() as fault:
                faults = fail_store_open(fault, "disk I/O error", "SQLITE_IOERR_TRUNCATE")
                drain()  # this ticket's strict Stop/terminal read has no acquisition budget
            assert faults == ["SQLITE_IOERR_TRUNCATE"]
            assert not (consumer_bus.qsize() or workers.PENDING or released or execution.result.done() or errors)
            tick()
            assert consumer_bus.qsize() == 1, "the failed authority read consumed the held Pause"
        if delivery in {"stop-during-retry", "handoff-during-retry"}:
            _supersede_during_inline_pause_read(root, monkeypatch, workers, bp, meta, tid, delivery, drain)
            assert not (workers.PENDING or pending_on_disk() or released or execution.result.done() or errors)
            return
        drain()
        assert not consumer_bus.qsize()
    elif consumer_bus is not None:
        assert not (pending_on_disk() or execution.result.done() or released)  # baseline answers on the producer
        with monkeypatch.context() as fault:
            fault.setattr(q, "atomic_write_text", fail_snapshot)
            drain()
            assert not consumer_bus.qsize() and len(workers.PENDING) == 1
            assert not (pending_on_disk() or execution.result.done() or released)
        q.publish_queue_changes()
        assert queue_publication.drain_writer()
    [pause] = [row for row in bus if row["type"] == "budget_pause" and "resource_limit" in row]
    [settled] = [row for row in bus if row["type"] == "presence_turn_settled"]
    assert pause["phase_generation"] == meta["phase_generation"] and "worker_id" not in pause
    assert settled["worker_id"] == slot.wid and settled["error"]["code"] == "presence_turn_parked" and not errors
    if delivery == "exit-before-park":
        assert not (pending_on_disk() or execution.result.done() or released)
        events.dispatch_event(pause, sup)
    if delivery == "exit-before-retry":
        assert not (pending_on_disk() or execution.result.done() or released)
        events.dispatch_event(settled, sup)  # already returned, but a failed snapshot grants no answer or release
        assert not (execution.result.done() or released)
        assert restart_retention.publish_pending_parks(q, "retry_inline_presence_park")

    persisted = pending_on_disk()
    marker = persisted["_budget_pause"]
    if pause_kind == "exact":
        assert marker["checkpoint"] == pause["resource_limit"]["checkpoint"]
    else:
        assert marker["before_task_start"] is True and marker["physical_calls"] == 0
    error = execution.result.exception(timeout=0)
    assert (error.code, error.disposition, error.custody) == ("presence_turn_parked", "retained", "queued")
    assert answers == [(True, ())] and released == [1] and returns == [False]
    assert tid not in registry.live() and tid not in workers.RUNNING

    # Physical frame replay cannot borrow the return proof or touch another execution of the same id.
    replacement = _slot(workers, 90, own_pid, tid)
    [parked] = workers.PENDING
    workers.PENDING.remove(parked)
    successor = workers.RUNNING[tid] = {"task": parked, "worker_id": replacement.wid, "attempt": 1,
                                        "phase_generation": "successor"}
    later, new_execution, new_released = executions(tid)
    events.dispatch_event(pause, sup)
    events.dispatch_event(settled, sup)
    assert workers.RUNNING[tid] is successor and replacement.busy_task_id == tid and not errors
    assert not (new_released or new_execution.result.done()) and tid in later.live() and released == [1]


def _stop_before_inline_prestart_read(root, tid, slot, frame):
    from ouroboros.budget_pause import budget_pause_row
    from ouroboros.cancel_intents import active_intent
    from ouroboros.gateway.tasks import _drive_stop, _record_stop
    from ouroboros.presence_runner import presence_execution_witness
    from supervisor import queue as q

    pause = frame["resource_limit"]
    if (not slot.proc.is_alive() or presence_execution_witness(tid, drive_root=root) is not True
            or q._queue_lock._is_owned() or pause.get("before_task_start") is not True
            or pause.get("physical_calls") != 0 or pause.get("checkpoint") or budget_pause_row(root, tid)):
        pytest.fail("the live pre-start producer must enqueue its uncheckpointed Pause before Stop")
    intent = _record_stop(tid, cascade=False, stop_action_id="inline-prestart-stop-before-first-drain")
    if not intent or (active_intent(root, tid, strict=True) or {}).get("request_id") != intent["request_id"]:
        pytest.fail("Stop did not record its intent before the first Pause delivery")
    first = _drive_stop(tid, intent, cascade=False)
    if first.status_code != 202 or json.loads(first.body).get("request_id") != intent["request_id"]:
        pytest.fail(f"the live holder did not keep this Stop pending: {first.body!r}")
    return intent


def _retry_stop_draining_miss_delivery(root, monkeypatch, request, tid, intent, bus, consumer_bus, meta,
                                     drain, execution, released, errors):
    from ouroboros.gateway.tasks import _drive_stop
    from ouroboros.task_results import load_task_result
    from supervisor import queue as q, terminal_delivery

    deliver = terminal_delivery.deliver_miss_lane_outcome
    caplog = request.getfixturevalue("caplog")
    phase = (tid, meta["phase_generation"])
    drained = []

    def deliver_with_drain(drive_root, task_drive, row, task_id, status, **kwargs):
        stored = load_task_result(root, tid, strict=True)
        if (task_id != tid or status != "cancelled" or stored["status"] != "cancelled"
                or stored["cancel_origin"]["request_id"] != intent["request_id"] or q._queue_lock._is_owned()
                or drained or not consumer_bus.delivery_outstanding(phase)
                or not any(frame["type"] == "presence_turn_settled" and frame.get("turn_id") == tid for frame in bus)):
            pytest.fail("the original Pause and settlement must reach the bus after the Stop write, inside delivery")
        drain()  # inside the real _deliver_on_miss, before it returns to offer_detached_terminal
        drained.append(not (consumer_bus.delivery_outstanding(phase) or consumer_bus.qsize()
                            or execution.initial.done() or execution.result.done() or released))
        return deliver(drive_root, task_drive, row, task_id, status, **kwargs)

    with monkeypatch.context() as seam, caplog.at_level("WARNING", logger="supervisor.cancel_publication"):
        start = len(caplog.records)
        seam.setattr(terminal_delivery, "deliver_miss_lane_outcome", deliver_with_drain)
        retry = _drive_stop(tid, intent, cascade=False)
    assert drained == [True], "both original frames must be consumed without answering before the Stop terminal"
    assert not errors, errors  # includes exceptions caught by dispatch_event instead of failing the Stop response
    assert not any(record.exc_info and record.name in {"supervisor.cancel_publication", "supervisor.terminal_delivery"}
                   for record in caplog.records[start:]), caplog.text
    return retry


def _stop_live_inline_prestart(monkeypatch, tid, slot, sup, execution, released, drain, pending_on_disk, *, certified):
    from ouroboros.gateway.tasks import _drive_stop, _record_stop
    from supervisor import queue as q

    assert slot.proc.is_alive() and not execution.result.done() and not released
    if certified:
        drain()
        [parked] = q.PENDING
        marker = parked["_budget_pause"]
        assert pending_on_disk() and marker["before_task_start"] is True and not marker.get("checkpoint")
        assert "_park_confirmation" not in parked  # the original holder still has its reply after ticket retirement
        assert execution.result.exception(timeout=0).code == "presence_turn_parked" and not released
        intent = _record_stop(tid, cascade=False, stop_action_id="inline-stop-certified-prestart")
        assert intent
        response = _drive_stop(tid, intent, cascade=False)
        assert response.status_code == 200 and parked not in q.PENDING, response.body
        request_id = intent["request_id"]
        drain()
    else:
        request_id = _stop_at_inline_park_barrier(monkeypatch, tid, sup, execution, drain, pending_on_disk,
                                                  park_reason="budget_pause_before_dispatch")
    if (released or not slot.proc.is_alive() or slot.busy_task_id != tid
            or execution.initial.done() != certified or execution.result.done() != certified):
        pytest.fail("Stop returned a pre-start Presence Host before its carrier's own frame or return")
    return request_id


def _stop_at_inline_park_barrier(monkeypatch, tid, sup, execution, drain, pending_on_disk, *,
                                 park_reason="budget_pause_exact_continuation"):
    from ouroboros.gateway.tasks import _drive_stop, _record_stop
    from supervisor import queue as q
    from supervisor.queue_publication import park_certified

    stops, publications = [], []

    def stop_then_publish(reason=""):
        if reason != park_reason or stops:
            return q.publish_queue_snapshot(reason=reason)
        assert not q._queue_lock._is_owned()
        with q._queue_lock:
            [parked] = [task for task in q.PENDING if task["id"] == tid]
            ticket = parked["_park_confirmation"]
            assert not park_certified(parked, ticket)
            if park_reason == "budget_pause_before_dispatch":
                marker = parked["_budget_pause"]
                assert marker["before_task_start"] is True and not marker.get("checkpoint")
        assert not (pending_on_disk() or execution.initial.done() or execution.result.done())
        intent = _record_stop(tid, cascade=False, stop_action_id="inline-stop-before-park-snapshot")
        assert intent
        stops.append(intent["request_id"])
        response = _drive_stop(tid, intent, cascade=False)
        assert response.status_code == 200 and parked not in q.PENDING, response.body
        publications.append(q.publish_queue_snapshot(reason=reason))
        return publications[-1]

    monkeypatch.setattr(sup, "publish_queue_snapshot", stop_then_publish)
    drain()  # Stop's terminal follows the park barrier on the real bus, not in a nested drain.
    [request_id] = stops
    assert publications == [True]  # the successful capture did not carry the park
    return request_id


def _stop_at_inline_return(root, monkeypatch, tid, slot, tick, drain, return_now, returned, *, during_custody):
    from ouroboros.cancel_intents import active_intent
    from ouroboros.gateway.tasks import _drive_stop, _record_stop
    from supervisor import cancel_publication, queue as q, workers
    from supervisor.active_activity import get_direct_activity_registry

    assert slot.proc.is_alive() and get_direct_activity_registry().get(tid) is not None
    intent = _record_stop(tid, cascade=False, stop_action_id="inline-stop-at-carrier-return")
    assert intent and (active_intent(root, tid) or {}).get("request_id") == intent["request_id"]

    def return_and_receive(*, before_commit):
        if q._queue_lock._is_owned():
            pytest.fail("Stop still owns Q at the carrier return seam")
        return_now.set()
        if (not returned.wait(5) or slot.proc.is_alive() or slot.wid in workers.WORKERS
                or get_direct_activity_registry().get(tid) is not None):
            pytest.fail("the original carrier did not leave the direct activity registry")
        if before_commit and (active_intent(root, tid) or {}).get("request_id") != intent["request_id"]:
            pytest.fail("the held Pause retry did not meet the original unresolved Stop")
        # The retry runs before this same Stop writes its terminal. It cannot turn a Stop into a park.
        tick()
        drain()

    finish_chat = cancel_publication._finish_captured_chat_turn

    def finish_at_return(queue, task_id, turn, **kwargs):
        if task_id == tid and not returned.is_set():
            return_and_receive(before_commit=True)  # after get_direct_chat_agent, before the next registry read
        return finish_chat(queue, task_id, turn, **kwargs)

    with monkeypatch.context() as fault:
        if during_custody:
            fault.setattr(cancel_publication, "_finish_captured_chat_turn", finish_at_return)
        else:
            return_and_receive(before_commit=True)  # control: same unread Pause and Stop, return before capture
        response = _drive_stop(tid, intent, cascade=False)
    if not returned.is_set():
        # A Stop can instead leave live Presence to its own return path; never require the chat fallback.
        return_and_receive(before_commit=False)
    if response.status_code == 202:
        assert json.loads(response.body)["request_id"] == intent["request_id"]
    if active_intent(root, tid):
        response = _drive_stop(tid, intent, cascade=False)
    assert response.status_code in (200, 202, 404), response.body  # the matching durable terminal is checked below
    return intent["request_id"]


def _save_inline_owner_pause(root, monkeypatch, task, *, writer_open=True):
    from ouroboros import budget_pause as bp, owner_pause
    from supervisor.owner_pause_control import request_owner_pause
    from tests._budget_pause_exact_helpers import _fast_hold, _loop_ctx, _mock_pause_observation

    tid = task["id"]
    pressed = request_owner_pause(tid, request_id="inline-owner-pause-held-writer")
    assert pressed["ok"], pressed
    ctx, limit = _loop_ctx(root, tid, direct=True)
    ctx.owner_wait_callback, ctx.task_metadata = None, task["metadata"]
    ctx.model_wait_context = SimpleNamespace(task=task, continuation_state=lambda: {})
    try:
        with monkeypatch.context() as preparing, pytest.raises(bp.BudgetPauseRequested) as saved:
            _fast_hold(preparing, bp)
            runs = [{"run_id": "external-1", "state": "running"}] if writer_open else []
            _mock_pause_observation(preparing, bp, runs)
            bp.enter_owner_pause(limit, allow_warm=False)
    finally:
        bp.end_dispatch_fence(tid)
    pause = saved.value.pause
    settlement = owner_pause.SETTLEMENT_EXTERNAL_RUNNING if writer_open else owner_pause.SETTLEMENT_SETTLED
    assert (pause["owner_fence_id"], pause["settlement"]) == (pressed["fence_id"], settlement)
    return [bp.pause_event(task, pause)]


def _step_inline_owner_pause(root, monkeypatch, tid, slot, execution, released, first_read, tick, drain,
                             pending_on_disk, consumer_bus, fail_snapshot, *, stop_at):
    """Step the real carrier's hold at its poll boundary; no new thread that could survive an assertion."""
    from ouroboros import budget_pause as bp, external_runs, owner_pause, presence_carrier
    from ouroboros.cancel_intents import active_intent
    from ouroboros.gateway.tasks import _drive_stop, _record_stop
    from supervisor import queue as q, restart_retention, workers
    from supervisor.owner_pause_control import settle_requested_owner_pauses
    from supervisor.queue_publication import queue_revision

    observations, intent = [], None
    writer_open, polls = True, 0

    def observe(drive, task_id, *, reason, **kwargs):
        assert (drive, task_id) == (root, tid)
        if not stop_at and reason == "owner_pause_settlement_check":
            assert kwargs["stop_policy"] == bp.STOP_POLICY_TASK_OWNED
            observations.append((kwargs["prior"]["runs"][0]["run_id"], writer_open))
        return {"custody_read": "ok", "runs": [{"run_id": "external-1", "state": "running"}] if writer_open else []}

    def check_live_host():
        # The runner catches AssertionError; a consumer-contract failure here must fail pytest itself.
        expected_answer = stop_at == "after-park"
        if released or execution.result.done() != expected_answer or execution.initial.done() != expected_answer:
            pytest.fail(f"Stop changed the Host reply or reservation before the inline carrier returned ({stop_at})")

    def drive_stop():
        revision = queue_revision()
        response = _drive_stop(tid, intent, cascade=False)
        if response.status_code not in (200, 202):
            pytest.fail(f"Stop did not accept the owner intent: {response.body!r}")
        if response.status_code == 202 and json.loads(response.body)["request_id"] != intent["request_id"]:
            pytest.fail("Stop retry did not refer to the original request")
        if stop_at == "after-park" and (response.status_code != 200 or queue_revision() <= revision):
            pytest.fail("Stop did not commit the certified park's cancellation and mark queue publication")
        drain()

    def step_hold(_delay):
        nonlocal intent, polls, writer_open
        polls += 1
        if polls > 4 or polls > 1 and not stop_at:
            pytest.fail(f"The carrier still holds after writer completion and supervisor progress ({stop_at})")
        if polls > 1:
            tick()
            drain()
            settle_requested_owner_pauses(q)
            if active_intent(root, tid):
                drive_stop()
            check_live_host()
            return
        assert slot.proc.is_alive() and slot.busy_task_id == tid
        assert bp.budget_pause_row(root, tid)["settlement"] == owner_pause.SETTLEMENT_EXTERNAL_RUNNING
        with monkeypatch.context() as fault:
            first_read(fault)
        assert not (consumer_bus.qsize() or pending_on_disk() or execution.result.done() or released)
        monkeypatch.setattr(bp, "observe_task_runs", observe)
        monkeypatch.setattr(external_runs, "observe_task_runs", observe)
        if stop_at != "before-retry":
            tick()
            tick()
            if not stop_at and (tickets := consumer_bus.qsize()) != 1:
                pytest.fail(f"the Pause retry must offer one ticket while the body waits for the park; got {tickets}")
            with monkeypatch.context() as fault:
                fault.setattr(q, "atomic_write_text", fail_snapshot)
                drain()
                assert tid not in workers.RUNNING and len(workers.PENDING) == 1
                assert not (pending_on_disk() or execution.initial.done() or execution.result.done() or released)
            assert restart_retention.publish_pending_parks(q, "retry_live_inline_presence_park")
            assert pending_on_disk() and execution.result.exception(timeout=0).code == "presence_turn_parked"
            assert workers.WORKERS[slot.wid] is slot and slot.proc.is_alive() and slot.busy_task_id == tid and not released
        if stop_at:
            intent = _record_stop(tid, cascade=False, stop_action_id=f"inline-owner-stop-{stop_at}")
            if not intent or (active_intent(root, tid) or {}).get("request_id") != intent["request_id"]:
                pytest.fail("The live, moved turn did not take its owner's Stop")
            drive_stop()
            tick()
            drain()
            check_live_host()
            if stop_at == "before-retry" and pending_on_disk():
                pytest.fail("the unread Pause parked after the owner recorded Stop")
        writer_open = False  # the external writer finishes independently of the inline carrier's return
        settle_requested_owner_pauses(q)
        if stop_at:
            check_live_host()
        else:
            assert bp.budget_pause_row(root, tid)["settlement"] == owner_pause.SETTLEMENT_SETTLED
            assert not released  # observations of the writer and worker return are different facts

    if stop_at:
        # Real Stop may ask to join. The stepped carrier cannot finish on this same stack.
        monkeypatch.setattr(slot.proc._thread, "join", lambda timeout=None: None, raising=False)
    monkeypatch.setattr(presence_carrier, "time", SimpleNamespace(sleep=step_hold, monotonic=presence_carrier.time.monotonic))
    slot.proc._thread.run()
    if not stop_at:
        assert ("external-1", False) in observations
        return None
    assert intent is not None
    if active_intent(root, tid):
        drive_stop()  # one pending intent can still own publication after the carrier returns
    for _ in range(4):
        tick()
        drain()
    return intent["request_id"]


def _stop_on_the_failing_read(root, monkeypatch, tid, registry, execution, released, drain, tick, bus, errors, caplog,
                              *, terminal_busy):
    from collections import deque

    from ouroboros import budget_pause as bp
    from ouroboros.cancel_intents import active_intent
    from ouroboros.gateway.tasks import _record_stop
    from ouroboros.presence_executions import PresenceTurnInterrupted
    from ouroboros.presence_recovery import queue_kept
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import load_task_result
    from supervisor import events_task_done, queue as q, task_reaper
    from supervisor.worker_health import WordUnread

    receipts, answers = [], []
    read_pause, read_terminal = bp.budget_pause_row, events_task_done.load_task_result
    unread = StoreBusy("the first Pause read did not return its row", reason="contention")
    terminal_fault = StoreBusy("the first strict terminal read did not return its row", reason="contention")
    validation, jobs = [], deque()
    if terminal_busy:
        # Use real health scheduling and recovery. Only the reaper's thread is stepped by the test.
        monkeypatch.setattr(q, "_ensure_reaper_started", lambda: None)
        monkeypatch.setattr(q, "_reap_queue", SimpleNamespace(put=jobs.append))
        monkeypatch.setattr(task_reaper, "_deferred_reap_jobs", [])
    execution.result.add_done_callback(lambda _done: answers.append(load_task_result(root, tid)["status"]))

    def fail_after_stop(drive, task_id):
        if (drive, task_id) != (root, tid) or receipts:
            return read_pause(drive, task_id)
        assert not q._queue_lock._is_owned() and not execution.result.done() and not released
        assert queue_kept(load_task_result(root, tid, strict=True))
        intent = _record_stop(tid, cascade=False, stop_action_id="inline-stop-during-pause-read")
        assert intent and active_intent(root, tid)
        receipts.append((intent["request_id"], q.cancel_task_custody(tid)))
        raise unread

    def fail_terminal_once(drive, task_id, **kwargs):
        if (drive, task_id) == (root, tid) and kwargs.get("strict") and receipts and not validation:
            durable = load_task_result(root, tid, strict=True)
            validation.append((durable["status"], durable["cancel_origin"]["request_id"],
                               execution.initial.done(), execution.result.done(), tuple(released)))
            raise terminal_fault
        return read_terminal(drive, task_id, **kwargs)

    if terminal_busy:
        # Validation can occur on a health-delivered terminal, not just in the original drain.
        monkeypatch.setattr(events_task_done, "load_task_result", fail_terminal_once)
    with monkeypatch.context() as fault, caplog.at_level("WARNING", logger="supervisor.events"):
        first_log = len(caplog.records)
        fault.setattr(bp, "budget_pause_row", fail_after_stop)
        drain()
        first_logs = caplog.records[first_log:]
    first_errors = errors[:]
    [(request_id, outcome)] = receipts
    assert outcome == q.CANCEL_CANCELLED
    for _ in range(8):
        tick()
        for _ in range(min(len(jobs), 8)):
            job = jobs.popleft()
            assert (job["kind"], job["task_id"]) == ("terminal_file_recovery", tid)
            task_reaper._recover_terminal_files(job)
        drain()
    assert not jobs
    if terminal_busy:
        assert validation == [("cancelled", request_id, False, False, ())]
    _assert_inline_stop(root, tid, request_id, registry, released, bus)
    assert answers == ["cancelled"]
    assert isinstance(execution.result.exception(timeout=0), PresenceTurnInterrupted)
    # A handoff can absorb the unread Pause behind Stop. If it reports a handler error instead, only the
    # injected failure may be reported; neither path permits a second diagnostic or a lost terminal.
    logged = [record.exc_info[1] for record in first_logs if record.name == "supervisor.events"
              and record.exc_info and record.exc_info[1].__cause__ is unread]
    if first_errors:
        [cause], [diagnostic] = logged, first_errors
        assert isinstance(cause, WordUnread)
        assert (diagnostic["type"], diagnostic["event_type"], diagnostic["task_id"], diagnostic["error"]) == (
            "worker_event_handler_error", "budget_pause", tid, repr(cause))
    else:
        assert not logged
    assert errors == first_errors


def _assert_inline_stop(root, tid, request_id, registry, released, bus):
    from ouroboros.cancel_intents import active_intent
    from ouroboros.task_results import load_task_result
    from ouroboros.utils import iter_jsonl_objects
    from supervisor import workers

    stored = load_task_result(root, tid, strict=True)
    assert (stored["status"], stored["cancel_origin"]["request_id"]) == ("cancelled", request_id)
    assert active_intent(root, tid) is None and tid not in workers.RUNNING
    assert released == [1] and tid not in registry.live(), "durable Stop left a Host reservation"
    journal = iter_jsonl_objects(root / "logs" / "events.jsonl")
    assert [row["status"] for row in journal if row.get("type") == "task_done" and row.get("task_id") == tid] == ["cancelled"]
    assert sum(frame.get("type") == "budget_pause" and "resource_limit" in frame for frame in bus) == 1


def _same_address_replay_is_stale(root, executions, tid, sup, meta, bus, *, replay_stop=False):
    from ouroboros.task_results import load_task_result
    from supervisor import events, workers
    from supervisor.worker_health import HELD_WORD_TICKET

    before = load_task_result(root, tid, strict=True)
    replacement = _slot(workers, 90, 5151, tid)
    another = workers.RUNNING[tid] = {"task": meta["task"], "worker_id": replacement.wid, "attempt": 1,
                                      "phase_generation": "successor"}
    later, execution, released = executions(tid)
    for frame in tuple(bus):
        if (HELD_WORD_TICKET in frame or frame.get("type") in {"budget_pause", "presence_turn_settled"}
                or replay_stop and frame.get("type") == "task_done"):
            events.dispatch_event(frame, sup)
    assert workers.RUNNING[tid] is another and replacement.busy_task_id == tid
    assert tid in later.live() and not (execution.initial.done() or execution.result.done() or released)
    assert load_task_result(root, tid, strict=True) == before


def _supersede_during_inline_pause_read(root, monkeypatch, workers, bp, meta, tid, delivery, drain):
    from ouroboros.cancel_intents import request_cancel

    original, seen = bp.budget_pause_row, []

    def read(drive, task_id):
        row = original(drive, task_id)
        assert task_id == tid and row.get("pause_id") and not seen
        seen.append(task_id)
        if delivery == "stop-during-retry":
            assert request_cancel(root, tid, reason="owner stop", source="owner_stop")
        else:
            from supervisor import queue as q

            with q._queue_lock:
                workers.RUNNING[tid] = {"task": dict(meta["task"]), "worker_id": None, "attempt": 2,
                                        "phase_generation": "a-different-handoff"}
        return row

    with monkeypatch.context() as fault:
        fault.setattr(bp, "budget_pause_row", read)
        drain()
    assert seen == [tid]
    assert (workers.RUNNING[tid] is meta) is (delivery == "stop-during-retry")


@pytest.mark.usefixtures("native_guard", "fake_lane_controller", "stepped_presence_thread")
def test_standalone_presence_delivers_its_initial_and_final_without_a_bus_consumer(root, monkeypatch, executions):
    from ouroboros.presence_carrier import PresenceTurnResult, dispatch_presence_turn, set_presence_runner
    from ouroboros.settings_integrity import task_settings_snapshot
    from supervisor import conversation_lane, queue as q, queue_publication, workers
    from tests.test_conversation_lane_presence import _payload

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    monkeypatch.setattr(conversation_lane, "_ARMED_TABLE", None)
    monkeypatch.setattr(conversation_lane, "_SPAWN_REFUSED", [""])
    monkeypatch.setattr(queue_publication, "_PUBLISHER", None)
    monkeypatch.setattr(q, "INITIALIZED", False)
    monkeypatch.setattr(workers, "REPO_DIR", root)
    monkeypatch.setattr(workers, "send_with_budget", lambda *_a, **_kw: None)
    monkeypatch.setattr("ouroboros.presence_admission.admit_presence_turn", lambda **_kw: _admission())
    monkeypatch.setattr("ouroboros.subagent_runtime.apply_task_start_settings_or_disclose",
                        lambda *_a, **_k: task_settings_snapshot({}, {}))
    monkeypatch.setattr("ouroboros.presence_carrier._RUNNERS", {})
    bus, looked = [], []

    def attached_bus(*, create=True):
        looked.append(create)
        assert not create
        return SimpleNamespace(put=bus.append)  # a producer endpoint exists, but no consumer is running

    def runner(*, admitted, **_kwargs):
        admitted.execution.publish_initial(PresenceTurnResult(outcome="deferred", text="", task_id=tid,
                                                              status="continuing"), return_capacity=False)
        assert execution.initial.result(timeout=0).outcome == "deferred" and not released
        return PresenceTurnResult(outcome="message", text="its own answer", task_id=tid)

    monkeypatch.setattr(workers, "get_event_q", attached_bus)
    set_presence_runner(root, runner)
    registry, execution, released = executions(tid, dispatch=lambda waiting: dispatch_presence_turn(
        waiting, drive_root=root, skill_name="telegram-bot", admission=_admission(), event=_event(),
        event_payload=_payload(_event()), staged_files=(), gate_wait=True))
    slot = workers.WORKERS[workers.RUNNING[tid]["worker_id"]]
    slot.proc._thread.run()
    assert execution.result.result(timeout=0).text == "its own answer"
    assert released == [1] and not registry.live() and tid not in workers.RUNNING and looked == [False]
    assert not any(frame["type"] in {"presence_turn_initial", "presence_turn_settled"} for frame in bus)


def test_a_resumes_grant_waits_while_the_parking_carrier_holds_the_same_id(root, monkeypatch):
    from supervisor import queue as q, worker_assignment as wa, workers

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    candidate = {**built, "_attempt": 1, "_budget_pause_resume": {"grant_id": "grant-1", "pause_id": "pause-1"}}
    for name, value in (("_foreign_roots_refused", lambda _c: False), ("budget_hold_fact", lambda _c: None),
                        ("continuation_refusal", lambda _c: {})):
        monkeypatch.setattr(wa, name, value)
    monkeypatch.setattr("supervisor.consciousness_carriers.autonomous_work_enabled", lambda *_a: True)
    monkeypatch.setattr("supervisor.events_budget.budget_resume_dispatch_allowed", lambda *_a: True)
    monkeypatch.setattr("supervisor.task_lifecycle.root_cancellation_fenced", lambda *_a: False)
    monkeypatch.setattr("ouroboros.project_placement.refresh_pending_placement", lambda *_a, **_k: True)
    monkeypatch.setattr("ouroboros.project_lease.candidate_is_leasable", lambda *_a, **_k: True)
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda _t: True)
    monkeypatch.setattr(workers, "_invalid_depth_deferred", lambda *_a: False)

    def ineligible(row=candidate, **kwargs):
        return wa._candidate_ineligible(q, row, 10.0, {}, **kwargs)

    holder = _slot(workers, 90, 4242, tid)
    assert ineligible() is True  # the carrier that parked it still holds its conversation and slot
    claimed = {**candidate, wa._LAUNCH_CLAIM: {"token": "claim-1"}}
    assert ineligible(claimed, own_claim="claim-1") is False  # a launch's revalidation of its own claimed slot
    holder.busy_task_id = None
    assert ineligible() is False  # its settlement freed the slot: the accepted grant dispatches now
    holder.busy_task_id = "ordinary-work"
    ordinary = {key: value for key, value in candidate.items() if key != "_presence_turn"}
    assert ineligible({**ordinary, "id": "ordinary-work"}) is False  # only a Presence turn waits on a busy slot


def test_a_holder_that_dies_in_its_hold_settles_its_waiter_and_its_slot_respawns(root, monkeypatch, executions):
    from supervisor import task_reaper, workers
    from supervisor.worker_health import recover_confirmed_dead_worker

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    registry, _execution_, released = executions(tid)
    respawned = []
    dead = workers.Worker(90, SimpleNamespace(pid=4242, is_alive=lambda: False, exitcode=-9), [], lane="conversation")
    dead.busy_task_id, dead.reaping = tid, True
    workers.WORKERS[90] = dead
    monkeypatch.setattr("supervisor.worker_health._dead_job_is_current", lambda _job: True)
    monkeypatch.setattr(task_reaper, "_respawn_after_reap", lambda *a, **_k: respawned.append(a))
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *_a: None)
    recover_confirmed_dead_worker({"kind": "confirmed_dead_worker", "worker_id": 90, "worker": dead, "task_id": tid,
                                   "meta": None, "task": {}, "attempt": 1, "exitcode": -9, "drive_root": str(root)})
    assert released == [1] and tid not in registry.live() and respawned


def _boot_window_row(root, tid, built, *, status="running", pause=None, move=True):
    """The row a moved turn's earlier attempt left, its controller gone (``move=False``: a turn never moved)."""
    from ouroboros.gateway.projects import _owner_task_origin
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import write_task_result

    owner = {"kind": "presence", "data_root": str(root.resolve()), "task_id": tid, "task_attempt": 1,
             "controller": {"pid": 999999, "process_birth": "gone", "host": "this"}}
    write_task_result(root, tid, status, metadata=built["metadata"], chat_id=built["chat_id"], _is_direct_chat=True,
                      source="presence", execution_owner=owner, result="Task is running.",
                      **({"budget_pause": pause} if pause else {}))
    if move:
        from ouroboros.projects_registry import project_binding_for_task

        if not project_binding_for_task(root, tid):
            bind_task_to_project(root, tid, PROJECT, origin=_owner_task_origin(root, tid))


def _saved_queue(root, *, running=(), pending=()):
    (root / "state").mkdir(exist_ok=True)
    (root / "state" / "queue_snapshot.json").write_text(json.dumps(
        {"generation": "previous", "pending": list(pending), "running": list(running)}), encoding="utf-8")


def test_custody_is_read_before_any_start_or_loss_and_unknown_is_never_confirmed(root, monkeypatch):
    """The window between a restarted server's Host and its queue restore: the saved document names the turn and
    nothing ruled on it yet. The poll stays pending and a retry is retained as unknown custody, with no author and
    no loss stamp; once the restored queue keeps it, the answer is the queue's; a canonical terminal outranks every
    pause fact."""
    from ouroboros.conversation_lease import PresenceTurnLease
    from ouroboros.gateway.host_service_places import _presence_exception, _queue_custody_refusal
    from ouroboros.presence_events import PresenceTurnError
    from ouroboros.presence_recovery import (
        CUSTODY_QUEUED, CUSTODY_TERMINAL, CUSTODY_UNKNOWN, attempt_ended, queue_custody, retained_work_view,
    )
    from ouroboros.presence_runner import run_presence_turn
    from ouroboros.task_results import load_task_result
    from supervisor import queue_snapshot, workers

    seed, built = _seed_and_built(root)
    tid, identity = built["id"], built["metadata"]["presence_event_identity"]
    monkeypatch.setattr("ouroboros.review_operation.controller_state", lambda _controller: "dead")
    # A turn never moved keeps its own rules even in the boot window: no custody, its dead controller ends it.
    unmoved = tid + "-unmoved"
    _boot_window_row(root, unmoved, {**built, "id": unmoved}, move=False)
    _saved_queue(root, running=[{"id": unmoved, "task": {**seed, "id": unmoved}}])
    monkeypatch.setattr(queue_snapshot, "saved_queue_unowned", lambda: True)
    assert queue_custody(root, unmoved) == "" and attempt_ended(load_task_result(root, unmoved), root) is True
    _boot_window_row(root, tid, built)
    _saved_queue(root, running=[{"id": tid, "task": dict(seed)}])
    stored = load_task_result(root, tid)
    # The negative control: with the queue restored and not holding it, the dead controller ends the attempt.
    monkeypatch.setattr(queue_snapshot, "saved_queue_unowned", lambda: False)
    assert queue_custody(root, tid, stored) == "" and attempt_ended(stored, root) is True
    # The boot window: this server has not taken the saved queue yet.
    monkeypatch.setattr(queue_snapshot, "saved_queue_unowned", lambda: True)
    assert queue_custody(root, tid, stored) == CUSTODY_UNKNOWN and attempt_ended(stored, root) is False
    status, body = retained_work_view(stored, tid, root)
    assert (status, body["status"]) == (202, "pending")
    with pytest.raises(PresenceTurnError) as unknown:
        _queue_custody_refusal(root, tid, identity)
    response = _presence_exception(unknown.value, 409)
    answer = json.loads(response.body)
    assert response.status_code == 409 and (answer["code"], answer["disposition"], answer["custody"]) == (
        "presence_turn_custody_unknown", "retained", "unknown")
    bound = []
    monkeypatch.setattr(PresenceTurnLease, "bind_author", lambda self, author: bound.append(author))
    with pytest.raises(PresenceTurnError) as direct:
        run_presence_turn(admission=_admission(), event=_event(), repo_dir=root, drive_root=root,
                          agent_factory=lambda **_kw: pytest.fail("no author is built for kept work"))
    assert direct.value.code == "presence_turn_custody_unknown" and bound == []
    assert not load_task_result(root, tid).get("presence_recovery_recorded")  # no loss stamp, no room note
    # Restored: the live queue keeps its returned successor PENDING; the answer is the queue's, confirmed.
    monkeypatch.setattr(queue_snapshot, "saved_queue_unowned", lambda: False)
    workers.PENDING.append({**built, "_attempt": 2})
    assert queue_custody(root, tid, stored) == CUSTODY_QUEUED
    with pytest.raises(PresenceTurnError) as queued:
        _queue_custody_refusal(root, tid, identity)
    assert (queued.value.code, queued.value.custody) == ("presence_turn_parked", "queued")
    workers.PENDING.clear()
    # Saved work keeps custody by its own durable facts (a live exact pause, the queue's park status).
    _boot_window_row(root, tid, built, status="scheduled",
                     pause={"state": "paused", "pause_id": "p", "source_ref": "source", "task_attempt": 1})
    assert queue_custody(root, tid, load_task_result(root, tid)) == CUSTODY_QUEUED
    # A canonical terminal outranks every pause fact.
    _boot_window_row(root, tid, built, status="completed",
                     pause={"state": "paused", "pause_id": "p", "source_ref": "source", "task_attempt": 1})
    assert queue_custody(root, tid, load_task_result(root, tid)) == CUSTODY_TERMINAL


def test_a_stop_reaches_saved_work_the_queue_keeps_and_unknown_custody_is_retried(root, monkeypatch):
    from ouroboros.gateway.tasks import _record_stop
    from supervisor import queue_snapshot, workers

    seed, built = _seed_and_built(root)
    tid = built["id"]
    _boot_window_row(root, tid, built)  # the row its old attempt left, its controller gone
    monkeypatch.setattr("ouroboros.review_operation.controller_state", lambda _controller: "dead")
    monkeypatch.setattr(queue_snapshot, "saved_queue_unowned", lambda: False)
    assert _record_stop(tid, cascade=True, stop_action_id="stop-ended") is None  # no custody: it ended here
    workers.PENDING.append({**built, "_attempt": 2})  # a restart returned it: the queue keeps it
    assert _record_stop(tid, cascade=True, stop_action_id="stop-queued") is not None  # recorded, never a false 404
    workers.PENDING.clear()
    other = tid + "-b"
    _boot_window_row(root, other, {**built, "id": other})
    _saved_queue(root, pending=[{"id": other, "task": {**seed, "id": other}}])
    monkeypatch.setattr(queue_snapshot, "saved_queue_unowned", lambda: True)  # named, not yet restored
    with pytest.raises(OSError):  # the door's 503: retry, never "not found"
        _record_stop(other, cascade=True, stop_action_id="stop-unknown")


def test_saved_work_runs_in_its_carrier_after_taking_the_conversation_and_a_crash_retry_never_does(root, monkeypatch):
    from ouroboros import agent as agent_module
    from ouroboros import presence_carrier
    from ouroboros.presence_runner import _configured_gate, _read_previous_turn
    from ouroboros.task_results import load_task_result, write_task_result

    seed, built = _seed_and_built(root)
    tid, key = built["id"], _event().conversation_key
    write_task_result(root, tid, "scheduled", metadata=built["metadata"], chat_id=built["chat_id"],
                      _is_direct_chat=True, source="presence", task_contract=built["task_contract"],
                      result="Task paused.")
    _move(root, tid, PROJECT)
    seen = {"built": 0}

    class Author:
        def handle_task(self, task):
            seen["task"] = dict(task)
            ctx = SimpleNamespace(task_id=task["id"], task_metadata=task["metadata"],
                                  model_wait_context=SimpleNamespace(control_reason=lambda: seen.get("stop")))
            state = presence_carrier.reenter(ctx)  # the loop's first step, before any restore or call
            seen["held"] = bool(state and state.lease.held())
            seen["lost"] = getattr(ctx, "_presence_conversation_lost", "")
            if seen["lost"]:
                return [{"type": "task_done", "task_id": task["id"], "status": "cancelled"}]
            write_task_result(root, task["id"], "completed", metadata=task["metadata"], result="Done.",
                              terminal_origin="model_final")
            return [{"type": "presence_result", "outcome": "message", "text": "Done.", "work_ref": ""},
                    {"type": "task_done", "task_id": task["id"], "status": "completed"}]

    def make_agent(**_kwargs):
        seen["built"] += 1
        return Author()

    monkeypatch.setattr(agent_module, "make_agent", make_agent)
    frames = []
    out_q = SimpleNamespace(put=frames.append)
    # A crash retry is no owner act: retained unknown, no agent built, one settlement frame naming its sender. Its ended
    # terminal is its own row's (``test_a_refused_crash_continuation_...``), so it runs on an id of its own here.
    crashed = tid + "-crashed"
    write_task_result(root, crashed, "running", metadata=built["metadata"], chat_id=built["chat_id"],
                      _is_direct_chat=True, source="presence", task_contract=built["task_contract"],
                      result="Task is running.")
    _move(root, crashed, PROJECT)
    crash = {**built, "id": crashed, "_attempt": 2, "_working_recovery": {"cause": "worker_crash"}}
    refused = presence_carrier.carry_presence_turn(dict(crash), out_q, root, root, worker_id=91)
    assert [event["type"] for event in refused] == ["task_done"]
    assert seen["built"] == 0 and frames[-1]["error"]["code"] == "presence_attempt_outcome_unknown"
    assert frames[-1]["worker_id"] == 91 and frames[-1]["parked"] == ""
    # A Stop while it waits for its conversation: the turn ends on the zero-call rail, holding nothing.
    other = _configured_gate(root).acquire(key)
    seen["stop"] = "cancelled"
    resumed = {**built, "_attempt": 1, "_budget_pause_resume": {"grant_id": "g", "pause_id": "p"},
               "_execution_owner": {"kind": "pooled", "lane": "project"}}
    events = presence_carrier.carry_presence_turn(dict(resumed), out_q, root, root, worker_id=91)
    assert seen["lost"] == "cancelled" and seen["held"] is False and [e["status"] for e in events] == ["cancelled"]
    other.release()
    # The owner's Resume: the conversation is taken first, the saved record runs, its end writes the pointer under
    # that lock, and its own task_done goes back to the worker; no presence_result frame leaves the worker.
    seen.pop("stop")
    events = presence_carrier.carry_presence_turn(dict(resumed), out_q, root, root, worker_id=91)
    assert seen["held"] is True and seen["lost"] == ""
    assert seen["task"]["task_contract"] == built["task_contract"] and "_presence_run" not in seen["task"]
    assert [event["type"] for event in events] == ["task_done"]
    assert (_read_previous_turn(root, key) or {}).get("task_id") == tid
    assert load_task_result(root, tid)["status"] == "completed"
    assert seed["id"] == tid


def test_a_refused_crash_continuation_publishes_its_ended_terminal_before_its_attempt_is_released(
        root, monkeypatch, executions):
    """The refusal answers the Host; the same handoff's recovered task_done closes the card, hands off peer
    delivery and releases the row, slot and fence. A resend replays nothing."""
    import os
    from queue import Queue

    from ouroboros.gateway.host_service_places import _queue_custody_refusal
    from ouroboros import conversation_lease, peer_replies
    from ouroboros.presence_events import PresenceTurnError
    from ouroboros.presence_recovery import CUSTODY_TERMINAL, attempt_ended, queue_custody, retained_work_view
    from ouroboros.presence_runner import presence_turn_replay
    from ouroboros.task_results import load_task_result
    from supervisor import events, queue as q, queue_snapshot, task_reaper, workers
    from supervisor.worker_assignment import _mirror_assigned_running_status

    monkeypatch.setattr(queue_snapshot, "saved_queue_unowned", lambda: False)
    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **_k: pytest.fail("a refused continuation builds no agent"))
    _seed, built = _seed_and_built(root)
    tid, identity = built["id"], built["metadata"]["presence_event_identity"]
    _boot_window_row(root, tid, built)
    task = {**built, "drive_root": str(root), "_attempt": 2, "_working_recovery": {"cause": "worker_crash"},
            "metadata": {**built["metadata"], "presence_request_waits": False}}
    _mirror_assigned_running_status(task)
    assert load_task_result(root, tid)["execution_owner"]["kind"] == "pooled"
    task["_phase_generation"] = "refused-dispatch"
    slot = _slot(workers, 91, os.getpid(), tid, lane="project")
    row = workers.RUNNING[tid] = {"task": task, "worker_id": 91, "attempt": 2, "phase_generation": "refused-dispatch"}
    q.ACCEPTANCE_FENCES[tid] = {"task_id": tid, "root_task_id": tid, "status": "sealed"}
    assert conversation_lease.open_author_intake(root, tid, _event().conversation_key)
    intake = conversation_lease._intake_path(root, tid)
    assert intake.is_file()
    registry, execution, released = executions(tid)
    frames, snapshots, pushed, replies, errors = [], [], [], [], []
    ctx = _supervisor_ctx(root, workers, q, snapshots, pushed)
    ctx.append_jsonl = lambda _path, error: errors.append(error)
    monkeypatch.setattr(q, "persist_queue_snapshot", ctx.persist_queue_snapshot)
    jobs, returned = Queue(), Queue()
    # Drive the real reaper job and its return on separate steps, without a background thread on the fixture's bus.
    monkeypatch.setattr(q, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(q, "_reap_queue", jobs)
    monkeypatch.setattr(workers, "get_event_q", lambda: returned)
    deliver_owed = peer_replies.deliver_owed

    def observe_peer_handoff(drive, task_id, record=None):
        replies.append((task_id, (record or {}).get("status")))
        deliver_owed(drive, task_id, record=record)

    monkeypatch.setattr(peer_replies, "deliver_owed", observe_peer_handoff)

    def put(frame):
        if frame.get("type") in ("presence_turn_settled", "task_done"):
            stored = load_task_result(root, tid)
            assert (stored["status"], stored["status_reconciled_from"]) == ("failed", "running")
            frames.append(frame)

    _through_a_project_slot(root, task, frames, put=put)
    assert [frame["type"] for frame in frames] == ["presence_turn_settled", "task_done"]
    settled, done = frames
    assert (settled["worker_id"], settled["pid"], settled["attempt"], settled["parked"]) == (91, os.getpid(), 2, "")
    assert (done["worker_id"], done["phase_generation"], done["task_id"], done["status"]) == (
        91, row["phase_generation"], tid, "failed")

    events.dispatch_event(settled, ctx)
    refusal = execution.result.exception(timeout=0)
    assert isinstance(refusal, PresenceTurnError) and refusal.code == "presence_attempt_outcome_unknown"
    assert released == [1] and tid not in registry.live()
    assert not intake.exists()
    assert workers.RUNNING[tid] is row and slot.busy_task_id == tid and tid in q.ACCEPTANCE_FENCES
    assert not (snapshots or pushed or replies or errors) and jobs.empty() and returned.empty()

    # The worker's direct-chat-shaped saved turn emits an unstamped completion; its Project assignment is pooled,
    # so the supervisor first owes terminal file preparation. Neither queueing nor doing that job releases the row.
    assert "_files_prepared_attempt" not in done
    events.dispatch_event(done, ctx)
    job = jobs.get_nowait()
    assert job["kind"] == "terminal_file_recovery" and job["task_id"] == tid and job["meta"] is row
    assert jobs.empty() and returned.empty()
    assert workers.RUNNING[tid] is row and slot.busy_task_id == tid and tid in q.ACCEPTANCE_FENCES
    assert not (snapshots or pushed or replies or errors)

    task_reaper._recover_terminal_files(job)
    ready = returned.get_nowait()
    assert ready == {**done, "_files_prepared_attempt": 2}
    assert workers.RUNNING[tid] is row and slot.busy_task_id == tid and tid in q.ACCEPTANCE_FENCES
    assert not (snapshots or pushed or replies or errors)

    events.dispatch_event(ready, ctx)
    assert tid not in workers.RUNNING and slot.busy_task_id is None
    assert tid not in q.ACCEPTANCE_FENCES and released == [1]
    # A repeated stamped completion has no current handoff to act on.
    events.dispatch_event(ready, ctx)
    assert snapshots == ["task_done"] and replies == [(tid, "failed")] and not errors
    assert jobs.empty() and returned.empty()
    assert [(event["type"], event["task_id"], event["status"]) for event in pushed] == [("task_done", tid, "failed")]
    stored = load_task_result(root, tid)
    assert stored["reason_code"] == "presence_attempt_lost" and stored.get("presence_recovery_recorded")
    assert stored["execution_owner"]["kind"] == "pooled" and queue_custody(root, tid, stored) == CUSTODY_TERMINAL
    assert attempt_ended(stored, root) is True
    status, body = retained_work_view(stored, tid, root)
    assert (status, body["status"], body["code"]) == (200, "failed", "presence_attempt_outcome_unknown")
    assert (body["outcome"], body["text"]) == ("silent", "")
    # Nothing is replayed: a resend hears the same retained answer, and no queue custody refuses it first.
    _queue_custody_refusal(root, tid, identity)
    with pytest.raises(PresenceTurnError) as resent:
        presence_turn_replay(root, tid, _event().conversation_key, identity, 0)
    assert (resent.value.code, resent.value.disposition) == ("presence_attempt_outcome_unknown", "retained")


def test_a_refused_attempt_whose_terminal_cannot_be_written_is_not_released(root, monkeypatch):
    """No terminal, no release: the failed write raises into the shared crash policy, which still holds the row and slot."""
    from ouroboros import task_results
    from ouroboros.presence_carrier import carry_presence_turn

    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **_k: pytest.fail("a refused continuation builds no agent"))
    _seed, built = _seed_and_built(root)
    _boot_window_row(root, built["id"], built)

    def unwritable(*_a, **_k):
        raise OSError("store unavailable")

    monkeypatch.setattr(task_results, "write_task_result", unwritable)
    frames = []
    task = {**built, "_attempt": 2, "_working_recovery": {"cause": "worker_crash"}}
    with pytest.raises(OSError):
        carry_presence_turn(task, SimpleNamespace(put=frames.append), root, root, worker_id=91)
    assert frames == []


@pytest.mark.parametrize("own_terminal", [False, True], ids=["store_still_busy", "exception_terminal"])
def test_a_saved_turn_whose_row_cannot_be_read_ends_through_its_worker_failure_and_recovery(
        root, monkeypatch, own_terminal):
    """Review R2 F1 (``.review-evidence/2566-review2-astra/test_lifecycle_read_failure.py``), through
    ``run_worker_task``: a strict read of the saved turn's row that fails after assignment stamped its pooled owner
    settles nothing. It raises into the worker's exception rail, which writes the attempt's own terminal when the store
    answers again (``exception_terminal``); the RUNNING row and the slot stay the attempt's, the worker exits on the
    exception (``test_worker_main_exits_after_post_bootstrap_task_exception``) and the dead worker's recovery ends the
    attempt, so the Host's poll answers a terminal, never a 202 nothing will end."""
    import os
    import queue as stdqueue

    from ouroboros import presence_runner
    from ouroboros.presence_events import PresenceTurnError
    from ouroboros.presence_recovery import CUSTODY_TERMINAL, queue_custody, retained_work_view
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import load_task_result
    from supervisor import queue_snapshot, task_reaper, workers
    from supervisor.worker_assignment import _mirror_assigned_running_status
    from supervisor.worker_health import recover_confirmed_dead_worker
    from supervisor.worker_process import run_worker_task

    monkeypatch.setattr(queue_snapshot, "saved_queue_unowned", lambda: False)
    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **_k: pytest.fail("a failed read builds no agent"))
    _seed, built = _seed_and_built(root)
    tid = built["id"]
    _boot_window_row(root, tid, built)
    task = {**built, "drive_root": str(root), "_attempt": 2, "_working_recovery": {"cause": "owner_restart"},
            "metadata": {**built["metadata"], "presence_request_waits": False}}
    _mirror_assigned_running_status(task)
    assert load_task_result(root, tid)["execution_owner"]["kind"] == "pooled"
    slot = _slot(workers, 91, os.getpid(), tid, lane="project")
    meta = workers.RUNNING[tid] = {"task": task, "worker_id": 91, "attempt": 2}
    env = SimpleNamespace(drive_root=root, drive_path=lambda name: root / name)
    runner = SimpleNamespace(_event_queue=None, owner_wait_callback=None, **({"env": env} if own_terminal else {}))
    frames = []

    def unreadable(*args, **kwargs):
        assert args[1] == tid and kwargs.get("strict") is True
        raise StoreBusy("task store acquisition timed out", reason="contention")

    with monkeypatch.context() as outage, pytest.raises(PresenceTurnError) as raised:
        outage.setattr(presence_runner, "load_task_result", unreadable)
        run_worker_task(runner, task, wid=91, out_q=SimpleNamespace(put=frames.append), repo_dir=str(root),
                        drive_root=str(root))
    assert raised.value.code == "presence_result_unreadable"
    assert [frame for frame in frames if frame.get("type") == "presence_turn_settled"] == []
    assert workers.RUNNING[tid] is meta and slot.busy_task_id == tid
    after_failure = load_task_result(root, tid)
    assert after_failure["status"] == ("failed" if own_terminal else "running")
    # The exited worker's recovery: its own terminal published, else the crash policy's end of a second attempt.
    events, respawned = stdqueue.Queue(), []
    slot.proc = SimpleNamespace(pid=4242, is_alive=lambda: False, exitcode=0)
    monkeypatch.setattr(workers, "QUEUE_MAX_RETRIES", 1)
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: events)
    monkeypatch.setattr(workers, "send_with_budget", lambda *_a, **_k: None)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", lambda *_a: None)
    monkeypatch.setattr(task_reaper, "_respawn_after_reap", lambda *a, **_k: respawned.append(a))
    recover_confirmed_dead_worker({"kind": "confirmed_dead_worker", "worker_id": 91, "worker": slot, "task_id": tid,
                                   "meta": meta, "task": dict(task), "attempt": 2, "exitcode": 0,
                                   "drive_root": str(root)})
    stored, published = load_task_result(root, tid), []
    while not events.empty():
        published.append(events.get_nowait())
    assert respawned and queue_custody(root, tid, stored) == CUSTODY_TERMINAL
    assert [event["status"] for event in published if event.get("type") == "task_done"] == ["failed"]
    status, body = retained_work_view(stored, tid, root)
    assert (status, body["status"], body["outcome"], body["text"]) == (200, "failed", "silent", "")
    if own_terminal:  # its own terminal is published like any task's; the done ingress releases the row
        assert stored["reason_code"] == "task_exception" and workers.RUNNING[tid] is meta
    else:
        assert stored["reason_code"] == "worker_crash_retry_exhausted" and stored["status_reconciled_from"] == "running"
        assert body["code"] == "presence_attempt_outcome_unknown" and tid not in workers.RUNNING


@pytest.mark.parametrize("grant", [
    {"_budget_pause_resume": {"grant_id": "g", "pause_id": "p"}}, {"_owner_wait_resume": {"restart_transaction_id": "tx"}},
    {"budget_resumed_at": "2026-11-03T00:00:00+00:00", "_attempt": 1},
], ids=["owner_resume", "restart_wait", "unstarted_resume"])
def test_a_continuation_the_owner_or_a_restart_authorized_still_carries_with_no_terminal(root, monkeypatch, grant):
    from ouroboros.presence_carrier import carry_presence_turn
    from ouroboros.task_results import load_task_result, write_task_result

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    write_task_result(root, tid, "running", metadata=built["metadata"], chat_id=built["chat_id"], _is_direct_chat=True,
                      source="presence", task_contract=built["task_contract"], result="Task is running.")
    _move(root, tid, PROJECT)
    carried = []

    class Author:
        def handle_task(self, task):
            carried.append(task["id"])
            return []

    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **_k: Author())
    frames = []
    assert carry_presence_turn({**built, "_attempt": 2, **grant}, SimpleNamespace(put=frames.append), root, root, worker_id=91) == []
    assert carried == [tid] and frames == []
    assert load_task_result(root, tid)["status"] == "running"


def _phase_frames(frames):
    return [frame for frame in frames if frame.get("type") == "direct_turn_phase"]


def _model_frames(turn, tid):
    """A turn's first Main call, started and seen going out: the loop sends these only after the turn's re-entry."""
    turn.put({"type": "main_llm_call_state", "task_id": tid, "llm_call_id": "c1", "phase": "started"})
    turn.put({"type": "main_llm_call_state", "task_id": tid, "llm_call_id": "c1", "phase": "observed",
              "model_activity": {"phase": "awaiting_response"}})


def _through_a_project_slot(root, task, frames, put=None):
    """The real worker body, its endpoint and start-phase observer, on project slot 91 (never that slot's own agent)."""
    from supervisor.worker_process import run_worker_task

    run_worker_task(SimpleNamespace(_event_queue=None, owner_wait_callback=None), task, wid=91,
                    out_q=SimpleNamespace(put=put or frames.append), repo_dir=str(root), drive_root=str(root))


@pytest.mark.parametrize("refusal", ["crash_retry", "unmoved", "no_row", "unreadable_row"])
def test_a_saved_turn_the_carrier_refuses_claims_no_start_phase(root, monkeypatch, refusal):
    """#2862, the refused half of the pair below: the same worker body and observer as an admitted turn. The carrier's
    own gate comes before any agent, so no context or model frame exists, and no ``started`` of the worker's stands in."""
    from ouroboros import presence_runner
    from ouroboros.presence_events import PresenceTurnError
    from ouroboros.store import StoreBusy

    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **_k: pytest.fail("a refused turn builds no agent"))
    _seed, built = _seed_and_built(root)
    if refusal != "no_row":
        _boot_window_row(root, built["id"], built, move=refusal != "unmoved")
    task = {**built, "drive_root": str(root), "_attempt": 2, "_phase_generation": "gen-new",
            "_working_recovery": {"cause": "worker_crash" if refusal == "crash_retry" else "owner_restart"}}
    frames = []
    if refusal == "unreadable_row":
        def unreadable(*_args, **_kwargs):
            raise StoreBusy("task store acquisition timed out", reason="contention")

        with monkeypatch.context() as outage, pytest.raises(PresenceTurnError):
            outage.setattr(presence_runner, "load_task_result", unreadable)
            _through_a_project_slot(root, task, frames)
        assert frames == []
    else:
        _through_a_project_slot(root, task, frames)
        [settled] = [frame for frame in frames if frame.get("type") == "presence_turn_settled"]
        assert settled["error"]["code"] == "presence_attempt_outcome_unknown"
        assert [frame["type"] for frame in frames if frame["type"] in ("presence_turn_settled", "task_done")] == (
            ["presence_turn_settled"] if refusal == "no_row" else ["presence_turn_settled", "task_done"])
    assert _phase_frames(frames) == []


@pytest.mark.parametrize("prepare", [{"quiet": True, "reply_expected": False}, None], ids=["on_its_carrier", "on_a_slot"])
def test_a_host_turn_that_fails_its_readmission_claims_no_start_phase(root, monkeypatch, prepare):
    """The Host's turn re-admits from durable facts in its carrier; this root holds no binding, so it is refused there."""
    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **_k: pytest.fail("a refused turn builds no agent"))
    seed, _built = _seed_and_built(root)
    frames = []
    _through_a_project_slot(root, {**seed, "drive_root": str(root), "_phase_generation": "gen-new",
                                   **({"_conversation_prepare": prepare} if prepare else {})}, frames)
    [settled] = [frame for frame in frames if frame.get("type") == "presence_turn_settled"]
    assert settled["error"] and settled["result"] is None
    assert _phase_frames(frames) == []


@pytest.mark.parametrize("grant", [
    {"_budget_pause_resume": {"grant_id": "g", "pause_id": "p"}}, {"_owner_wait_resume": {"restart_transaction_id": "tx"}},
    {"budget_resumed_at": "2026-11-03T00:00:00+00:00", "_attempt": 1},
], ids=["owner_resume", "restart_wait", "unstarted_resume"])
def test_a_readmitted_saved_turn_reports_its_own_start_phases_to_its_row_and_work_line(root, monkeypatch, grant):
    """#2862, the admitted half, on the order a real agent sends: its context is built before the loop's first step
    takes the conversation (``presence_carrier.reenter``), its model call after it. The first frame is that first
    context fact, each names this attempt, slot and dispatch, and each lands on the row the census words the work from."""
    from ouroboros import presence_carrier
    from ouroboros.task_results import write_task_result
    from supervisor import conversation_lane, workers
    from tests.test_presence_project_activity import _row, _state, _work

    monkeypatch.setattr(conversation_lane, "IS_MACOS", False)  # its exact frames: no macOS size measured on any host
    _seed, built = _seed_and_built(root)
    tid = built["id"]
    write_task_result(root, tid, "running", metadata=built["metadata"], chat_id=built["chat_id"], _is_direct_chat=True,
                      source="presence", task_contract=built["task_contract"], result="Task is running.")
    _move(root, tid, PROJECT)
    task = {**built, "drive_root": str(root), "_attempt": 2, "_phase_generation": "gen-new", **grant}
    attempt = task["_attempt"]
    row = workers.RUNNING[tid] = {"task": task, "worker_id": 91, "attempt": attempt, "phase_generation": "gen-new"}
    supervisor = SimpleNamespace(RUNNING=workers.RUNNING)
    # The execution before this Resume kept the attempt and the slot; only the generation tells its late frame apart.
    conversation_lane.handle_direct_turn_phase({"task_id": tid, "task_attempt": attempt, "worker_id": 91, "execution_id": "old",
                                                "phase_generation": "gen-old", "phase": "dispatched"}, supervisor)
    assert "turn_phase" not in row
    frames, seen = [], {}

    def put(frame):
        frames.append(frame)
        if frame.get("type") == "direct_turn_phase":
            conversation_lane.handle_direct_turn_phase(frame, supervisor)

    def line():
        census, works, _complete = _state(root)
        work = _work(works, tid)
        return _row(census, tid).get("carrier"), row.get("turn_phase"), work["call"], [r["code"] for r in work["because"]]

    class Author:
        def __init__(self, turn):
            self.turn = turn

        def handle_task(self, task):
            seen["before_its_agent"] = _phase_frames(frames)
            for kind in ("task_started", "context_building_started"):
                self.turn.put({"type": "log_event", "data": {"type": kind, "task_id": tid}})
            seen["building"] = line()
            self.turn.put({"type": "log_event", "data": {"type": "context_building_finished", "task_id": tid}})
            ctx = SimpleNamespace(task_id=tid, task_metadata=task["metadata"],
                                  model_wait_context=SimpleNamespace(control_reason=lambda: None))
            state = presence_carrier.reenter(ctx)
            seen["held"] = bool(state and state.lease.held())
            _model_frames(self.turn, tid)
            write_task_result(root, tid, "completed", metadata=task["metadata"], result="Done.", terminal_origin="model_final")
            return [{"type": "presence_result", "outcome": "message", "text": "Done.", "work_ref": ""},
                    {"type": "task_done", "task_id": tid, "status": "completed"}]

    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **kwargs: Author(kwargs["event_queue"]))
    _through_a_project_slot(root, task, frames, put=put)
    phases = _phase_frames(frames)
    assert seen["before_its_agent"] == [] and seen["held"] is True
    assert seen["building"] == ("worker", "context_building", "preparing", ["turn_context_building"])
    assert phases == [{"type": "direct_turn_phase", "task_id": tid, "task_attempt": attempt, "worker_id": 91,
                       "phase_generation": "gen-new", "execution_id": phases[0]["execution_id"], "phase": phase}
                      for phase in ("context_building", "context_built", "requested", "dispatched")]
    assert row["turn_phase"] == "dispatched" and row["turn_execution"] == phases[0]["execution_id"]


def test_a_host_turn_on_its_carrier_reports_its_start_phases_from_its_first_context_frame(root, monkeypatch):
    """The admitted half of a Host turn, whose carrier (``CarrierTurn``) publishes through the same producer."""
    from ouroboros import presence_admission
    from ouroboros.task_results import write_task_result

    monkeypatch.setattr(presence_admission, "admit_presence_turn", lambda **_kw: _admission())
    seed, _built = _seed_and_built(root)
    tid, frames, seen = seed["id"], [], {}

    class Author:
        owner_wait_callback = None

        def __init__(self, turn):
            self.turn = turn

        def handle_task(self, task):
            seen["before_its_agent"] = _phase_frames(frames)
            for kind in ("context_building_started", "context_building_finished"):
                self.turn.put({"type": "log_event", "data": {"type": kind, "task_id": tid}})
            _model_frames(self.turn, tid)
            write_task_result(root, tid, "completed", metadata=task["metadata"], result="Hi", terminal_origin="model_final")
            return [{"type": "presence_result", "outcome": "message", "text": "Hi", "work_ref": ""}]

    monkeypatch.setattr("ouroboros.agent.make_agent", lambda **kwargs: Author(kwargs["event_queue"]))
    _through_a_project_slot(root, {**seed, "drive_root": str(root), "_attempt": 3, "_phase_generation": "gen-fresh",
                                   "_conversation_prepare": {"quiet": True, "reply_expected": False}}, frames)
    phases = _phase_frames(frames)
    assert seen["before_its_agent"] == []
    assert [(p["phase"], p["task_attempt"], p["worker_id"], p["phase_generation"]) for p in phases] == [
        (phase, 3, 91, "gen-fresh") for phase in ("context_building", "context_built", "requested", "dispatched")]
    assert len({p["execution_id"] for p in phases}) == 1


def test_the_real_warm_pause_producer_leaves_a_paused_work_the_owner_can_resume(harness, monkeypatch):
    """The actual warm park (a held critic) under the normal carried census: Paused work offers Resume and Stop, never Pause,
    and its row still says it is the moved text work a Restart returns."""
    from ouroboros import owner_pause
    from ouroboros.task_results import load_task_result
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_presence_project_activity import _actions, _row, _state, _work

    h, found = harness, {}
    _install_queue(h.data, monkeypatch)
    release = owner_pause.release_fence

    def observe_before_resume(root_drive, tid, **kwargs):
        stored = load_task_result(root_drive, tid)
        assert stored["owner_wait"]["reason"] == "owner_pause" and stored["owner_wait"]["state"] == "waiting"
        # The fixture's author executes inline; admit the lane row the normal carried path exposes.
        _admit_lane_row({**stored, "id": tid})
        census, works, complete = _state(root_drive)
        found.update(row=_row(census, tid), work=_work(works, tid), complete=complete)
        return release(root_drive, tid, **kwargs)

    monkeypatch.setattr(owner_pause, "release_fence", observe_before_resume)
    test_an_owner_pause_beside_an_open_critic_parks_warm_lends_the_place_and_resume_replays_the_one_review(h)
    assert found["complete"] is True
    assert found["row"]["phase"] == "budget_paused" and found["row"]["presence_pause"] is True
    assert found["work"]["activity"] == "paused"
    assert _actions(found["work"]) == ["resume", "stop"]


def test_a_saved_record_is_the_turns_own_and_never_its_seed(root):
    from ouroboros.presence_carrier import park_record, saved_turn_record
    from ouroboros.task_results import write_task_result

    seed, built = _seed_and_built(root)
    tid = built["id"]
    seed.update(_attempt=1, _budget_pause={"exact_continuation": True})
    carried = saved_turn_record(seed, root, carried={**built, "_execution_owner": {"kind": "presence"}})
    assert carried["task_contract"] == built["task_contract"] and carried["_budget_pause"] == seed["_budget_pause"]
    assert "_execution_owner" not in carried and carried["metadata"]["presence_request_waits"] is False
    # A record of another event is never taken; with no durable record either, the row keeps a typed refusal on its
    # own pause point, so the chooser never dispatches it (``worker_assignment._candidate_ineligible``).
    from ouroboros.work_stop import continuation_refusal

    foreign = {**built, "metadata": {**built["metadata"], "presence_event_identity": "another"}}
    assert saved_turn_record(seed, root, carried=foreign) is None
    held = park_record(seed, root, foreign)
    assert continuation_refusal(held).get("reason") == "presence_record_unavailable" and "task_contract" not in held
    # The durable row the turn's start wrote is the record when no event carries one.
    write_task_result(root, tid, "running", metadata=built["metadata"], chat_id=built["chat_id"],
                      task_contract=built["task_contract"], result="Task is running.")
    durable = saved_turn_record(seed, root)
    assert durable["task_contract"] == built["task_contract"] and "_presence_run" not in durable


def test_a_moved_turns_saved_state_keeps_its_coverage_and_handoff(root):
    from ouroboros.owner_wait import continuation_state
    from tests._budget_pause_exact_helpers import _loop_ctx

    ctx, limit = _loop_ctx(root, "covered-turn")
    ctx._presence_delivered = [{"source_event_id": "telegram:bot-1:43", "message": {"message_id": "43"}}]
    ctx._presence_covered = 1
    ctx._swarm_handoff_attempt = {"task_id": "child-1", "status": "scheduled"}
    state = continuation_state(ctx, limit.messages, {}, {}, 3, [], set())
    delivery = state["delivery"]
    assert delivery["_presence_delivered"] == ctx._presence_delivered and delivery["_presence_covered"] == 1
    assert delivery["_swarm_handoff_attempt"] == {"task_id": "child-1", "status": "scheduled"}


@pytest.mark.parametrize("rail", ["global_exhausted", "dispatch_refused", "control_authority_unreadable"])
def test_every_money_and_authority_rail_saves_a_moved_turn_exactly_with_no_generic_callback_unmoved_keeps_its_terminal(
        root, monkeypatch, rail):
    from ouroboros import budget_pause as bp
    from ouroboros.gateway.projects import _owner_task_origin
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import write_task_result
    from tests._budget_pause_exact_helpers import _fast_hold, _loop_ctx, _quiet_external

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    _fast_hold(monkeypatch, bp)
    _quiet_external(monkeypatch, bp)
    write_task_result(root, tid, "running", metadata=built["metadata"], chat_id=built["chat_id"], result="Task is running.")
    ctx, limit = _loop_ctx(root, tid)
    ctx.owner_wait_callback, ctx.task_metadata = None, built["metadata"]
    # Unmoved: the rail has no continuation owner, so the turn keeps today's terminal.
    assert bp.request_pause(limit, rail=rail, scope="task", reason_text="money gone") is None
    assert limit.accumulated_usage["exact_pause_unavailable"] == "no_continuation_owner"
    # Moved as text: the same rail saves its exact pause, with no generic owner wait granted.
    limit.accumulated_usage.pop("exact_pause_unavailable")
    bind_task_to_project(root, tid, PROJECT, origin=_owner_task_origin(root, tid))
    with pytest.raises(bp.BudgetPauseRequested) as saved:
        bp.request_pause(limit, rail=rail, scope="task", reason_text="money gone")
    bp.end_dispatch_fence(tid)
    assert saved.value.pause["rail"] == rail and saved.value.pause["source_ref"]
    assert ctx.owner_wait_callback is None


def test_an_owner_pause_beside_an_open_critic_parks_warm_lends_the_place_and_resume_replays_the_one_review(harness):
    """The real review dispatch loop with a held critic (GO: a scenario model, no paid canary). The owner's Pause detaches
    the moved author from the running wave; it parks warm through its qualified review wait with no dispatch fence, so its
    critic can still send (a cold pause's fence refuses that, the control); the Place is lent and a second event runs; the
    critic finishes; Resume retakes the conversation before any call and the same review replays once, unpaid."""
    from ouroboros import budget_pause as bp, owner_pause, review_pause
    from ouroboros.gateway.projects import _owner_task_origin
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import load_task_result
    from ouroboros.usage_accounting import DispatchFenced, _check_dispatch_fences
    from ouroboros.usage_origin import UsageScope
    from tests.test_presence_continuation import ANSWER, RESUMED, _seen, deliver, event, quick_turn, review, wait_for

    h, again = harness, []
    h.addressed = None  # nothing but the Pause detaches the author from its running wave

    def step(messages):
        if not _seen(messages, RESUMED, role="user"):
            return review()
        if not again:  # the same stack asks for the same review once it holds the conversation again
            again.append(True)
            return review("review-again")
        return deliver()

    h.script = step
    execution = h.start(event())
    assert h.entered.wait(90), "the critic never started"
    tid = execution.turn_id
    bind_task_to_project(h.data, tid, "warm-room", origin=_owner_task_origin(h.data, tid))
    owner_pause.install_fence(h.data, tid, request_id="pause-warm")

    def parked_warm():
        wait = (load_task_result(h.data, tid) or {}).get("owner_wait") or {}
        return wait.get("state") == "waiting" and wait.get("reason") == "owner_pause"

    wait_for(parked_warm, what="the warm park")
    initial = execution.initial.result(timeout=60)
    assert (initial.status, initial.continuation_ref) == ("continuing", tid) and not execution.result.done()
    [operation] = review_pause.live_detached_operations(tid)
    assert review_pause.review_operation_state(operation["owner_id"]) == "running" and h.calls == 1
    # No dispatch fence on this path, so the critic's next send passes; a cold pause's fence refuses the same send.
    reviewer = UsageScope(drive_root=h.data, task_id=tid, root_task_id=tid)
    assert bp.dispatch_fenced(tid) is False
    _check_dispatch_fences(reviewer, h.data)
    bp.begin_dispatch_fence(tid)
    with pytest.raises(DispatchFenced):
        _check_dispatch_fences(reviewer, h.data)
    bp.end_dispatch_fence(tid)
    # The Place is lent: the conversation's next event runs while the owner's Pause holds this work.
    second = quick_turn(h)
    assert second.text == "Noted." and not execution.result.done() and h.calls == 1
    # The critic finishes under the Pause; nothing wakes the author but the owner's Resume.
    h.release.set()
    wait_for(lambda: not review_pause.live_detached_operations(tid), what="the critic's end")
    assert h.calls == 1 and not execution.result.done()
    owner_pause.release_fence(h.data, tid, reason="owner_resume")
    final = execution.result.result(timeout=90)
    assert (final.status, final.outcome, final.text) == ("completed", "message", ANSWER)
    assert len(h.reviews) == 1, "Resume replayed the one retained review, no second paid seat"


def test_a_carried_turns_first_attempt_proves_its_return_unstarted_only_for_its_exact_next_attempt():
    """A carried Presence turn's first launch stores attempt 0 where its checkpoint names 1, as a direct one does; a Project-
    bound return reads that shape at restore (``project_dispatch_unconfirmed`` otherwise). Its exact next attempt alone passes."""
    from supervisor.task_admission import _working_attempt_unstarted

    source = {"task_attempt": 1, "retained_work_dispatch_protocol": 1}

    def stored(kind, attempt=0, **extra):
        return {"task_id": "turn", "status": "running", "task_attempt": attempt,
                "execution_owner": {"kind": kind, "task_attempt": attempt}, **extra}

    for kind in ("presence", "direct"):
        assert _working_attempt_unstarted({"id": "turn", "_attempt": 2}, stored(kind), source) is True
        assert _working_attempt_unstarted({"id": "turn", "_attempt": 3}, stored(kind), source) is False  # not its next
        marked = stored(kind, admitted_dispatch_attempt=2)  # that attempt's own dispatch already landed
        assert _working_attempt_unstarted({"id": "turn", "_attempt": 2}, marked, source) is False
    assert _working_attempt_unstarted({"id": "turn", "_attempt": 2}, stored("pooled"), source) is False  # no such shape
    # Started under its returned attempt, a later return reads the ordinary rule.
    assert _working_attempt_unstarted({"id": "turn", "_attempt": 3}, stored("pooled", 2), source) is True


def test_recovery_turns_a_moved_turns_returned_seed_into_its_own_record_before_any_gate_reads_it(root, monkeypatch):
    """A lane seed carries a default contract of its own, so a contract proves nothing: run from it, a returned turn would
    lose its built ceiling, allowance, folder and origin. Recovery adopts the record its start wrote, or holds typed."""
    from ouroboros.gateway.projects import _owner_task_origin
    from ouroboros.presence_carrier import _saved_record, adopt_saved_records
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_pacing import recorded_producer_ceiling
    from ouroboros.task_results import write_task_result
    from ouroboros.work_stop import continuation_refusal

    seed, built = _seed_and_built(root)
    tid = built["id"]
    folder = str(root / "pinned-folder")
    metadata = {**built["metadata"], "root_cost_ceiling_usd": CEILING, "focus": {"place_id": "place-1"}, "wake_cause": "focus",
                "resource_intent": {"kind": "explicit_resource"}}
    write_task_result(root, tid, "running", metadata=metadata, chat_id=built["chat_id"], workspace_root=folder,
                      workspace_mode="external", task_contract=built["task_contract"], result="Task is running.")
    bind_task_to_project(root, tid, PROJECT, origin=_owner_task_origin(root, tid))
    # The returned row: the seed, with the default contract a lane row carries and its recovery point.
    recovery = {"source_ref": {"path": "working"}, "from_attempt": 1, "source_task_id": tid}
    returned = {**seed, "task_contract": {"objective": "a lane's default contract"}, "_attempt": 2,
                "_working_recovery": recovery, "_presence_run": {"skill_name": "telegram-bot"}}
    assert _saved_record(returned) is False
    unmoved = {**seed, "id": tid + "-unmoved", "task_contract": {"objective": "default"}, "_attempt": 2}
    other = {"id": "ordinary", "type": "task", "metadata": {}, "task_contract": {"objective": "ordinary"}}
    untouched = [json.loads(json.dumps(row)) for row in (unmoved, other)]
    adopt_saved_records([returned, unmoved, other, "not-a-row"], root)
    assert [unmoved, other] == untouched, "only a moved text turn's row is adopted"
    assert _saved_record(returned) and returned["task_contract"] == built["task_contract"]
    assert recorded_producer_ceiling(returned) == CEILING and returned["metadata"]["focus"] == {"place_id": "place-1"}
    assert returned["workspace_root"] == folder and returned["metadata"]["resource_intent"] == {"kind": "explicit_resource"}
    assert returned["_working_recovery"] == recovery and returned["_attempt"] == 2 and "_presence_run" not in returned
    assert returned["chat_id"] == built["chat_id"]
    # Adopted once: a second recovery leaves it as it is.
    again = json.loads(json.dumps(returned))
    adopt_saved_records([returned], root)
    assert returned == again
    # No record of this event anywhere: held typed, never run from its seed.
    lost = tid + "-lost"
    bind_task_to_project(root, lost, PROJECT, origin=_owner_task_origin(root, tid))
    orphan = {**seed, "id": lost, "task_contract": {"objective": "default"}, "_attempt": 2, "_working_recovery": recovery}
    adopt_saved_records([orphan], root)
    assert continuation_refusal(orphan).get("reason") == "presence_record_unavailable"
    assert not _saved_record(orphan)


@pytest.mark.parametrize("by", ["owner", "mind"])
def test_a_restart_while_a_moved_turn_parks_warm_saves_its_pause_and_a_resume_replays_nothing(tmp_path, monkeypatch, by):
    """Real checkpoint, stop, snapshot, Resume and restore owners. The warm park becomes a saved pause; recovery gives the
    row its built record; a Resume re-sends nothing (the call sent before the Pause reads UNKNOWN), spend so far stays; only
    the owner's door moves the work off its allowance."""
    from ouroboros import budget_pause, owner_wait, task_pacing
    from ouroboros.control_actor import mind_control, owner_door
    from ouroboros.gateway.projects import _owner_task_origin
    from ouroboros.presence_carrier import _saved_record
    from ouroboros.presence_recovery import CUSTODY_QUEUED, queue_custody
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.usage_accounting import usage_scope
    from ouroboros.usage_origin import task_usage_scope
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_restart_retention import _pool_events
    from tests.test_warm_restart_retention import _handoff, _park, _stop_boot

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    _pool_events(workers, monkeypatch)
    _seed, built = _seed_and_built(tmp_path)
    ctx, limit, wait, task = _park(tmp_path, workers, "owner_pause")
    tid = task["id"]
    metadata = {**built["metadata"], "root_cost_ceiling_usd": CEILING, "focus": {"place_id": "place-1"}}
    write_task_result(tmp_path, tid, "running", metadata=metadata, task_contract=built["task_contract"],
                      chat_id=built["chat_id"], source="presence", result="Task is running.")
    bind_task_to_project(tmp_path, tid, PROJECT, origin=_owner_task_origin(tmp_path, "no-captured-origin"))
    # The lane's row is the seed, with the default contract a lane row carries.
    task.update(type="presence", source="presence", _presence_turn=True, _is_direct_chat=True, chat_id=built["chat_id"],
                task_contract={"objective": "a lane's default contract"},
                metadata={key: built["metadata"][key] for key in ("presence", "presence_event_identity")})
    row = _stop_boot(queue, workers, _handoff(tmp_path, workers, wait))
    assert row["_budget_pause"]["exact_continuation"] is True, row
    without_lineage = lambda contract: {key: value for key, value in contract.items() if key != "lineage"}  # noqa: E731
    assert _saved_record(row) and row["metadata"]["focus"]  # lineage names this harness's fixed id, the rest is the turn's
    assert without_lineage(row["task_contract"]) == without_lineage(built["task_contract"])
    assert queue_custody(tmp_path, tid) == CUSTODY_QUEUED
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    if by == "owner":
        with owner_door("api_task_resume"):
            outcome = queue.resume_budget_paused_task(tid)
    else:
        with mind_control("mind-1", "the owner asked me"):
            outcome = queue.resume_budget_paused_task(tid)
    assert outcome["ok"], outcome
    lifted = budget_pause.budget_pause_row(tmp_path, tid)["grant"].get("producer_allowance_lifted")
    assert bool(lifted) is (by == "owner")
    assert (row["metadata"].get("root_cost_ceiling_usd") is None) is (by == "owner")
    # The worker's restore of this row: nothing re-sent, spend kept, the allowance as the Resume decided.
    ctx.budget_pause_resume, ctx.task_metadata = row["_budget_pause_resume"], row["metadata"]
    saved = budget_pause.load_budget_pause(ctx)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages, usage = [], {}
    scope = task_usage_scope(row, drive_root=tmp_path, root_task_id=tid, parent_task_id="", billing={"root_limit_usd": 5.0})
    with usage_scope(scope):
        budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), saved, messages, {}, usage, set(), budget_remaining_usd=5.0)
        authority = task_pacing.cost_stop_authority(ctx)
    assert authority == (task_pacing.COST_STOP_NONE if by == "owner" else task_pacing.COST_STOP_PRODUCER)
    assert scope.root_limit_usd == 5.0 and usage["cost"] == 1.25
    unknown = [m for m in messages if m.get("tool_call_id") == "call_b" and m.get("role") == "tool"]
    assert len(unknown) == 1 and "UNKNOWN" in unknown[0]["content"]
    assert load_task_result(tmp_path, tid)["status"] != "failed"


def test_a_saved_wait_restores_through_the_qualified_review_callback_and_no_generic_capability_opens(tmp_path, monkeypatch):
    from ouroboros import owner_wait
    from tests.test_continuation_tools import prepare

    tools, state, messages, trace, _enabled, _projections = prepare(tmp_path, monkeypatch)
    ctx, parked = tools._ctx, []
    ctx.owner_wait_callback, ctx.owner_wait_resume = None, dict(state, reason="review", review_binding="left-review")
    ctx.review_wait_callback = lambda *args: parked.append(args) or "review_settled"
    owner_wait.resume_native_loop(tools, state, messages, trace, {}, set())
    assert len(parked) == 1 and parked[0][0] is ctx and parked[0][2] is messages  # its own transcript takes the reentry note
    # With neither, the turn never parks generically: the wait has no owner and refuses.
    tools, state, messages, trace, _enabled, _projections = prepare(tmp_path / "second", monkeypatch)
    ctx = tools._ctx
    ctx.owner_wait_callback, ctx.review_wait_callback = None, None
    ctx.owner_wait_resume = dict(state, reason="review", review_binding="left-review")
    with pytest.raises(RuntimeError, match="no worker continuation owner"):
        owner_wait.resume_native_loop(tools, state, messages, trace, {}, set())


def test_a_rebuilt_record_keeps_the_attachment_authority_of_the_turn_it_saves(root, tmp_path):
    from ouroboros.gateway.projects import _owner_task_origin
    from ouroboros.presence_carrier import adopt_saved_records
    from ouroboros.presence_runner import _build_task
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import write_task_result

    seed, _built = _seed_and_built(root)
    staged = tmp_path / "evidence.txt"
    staged.write_text("attached words", encoding="utf-8")
    built = _build_task(_admission(), _event(), drive_root=root, staged_files=(staged,), physical_task_id=seed["id"])
    manifest = built["task_contract"].get("attachment_manifest") or built["task_contract"].get("attachment_manifest_ref")
    assert manifest, "the built contract is where attachment authority lives"
    write_task_result(root, built["id"], "running", metadata=built["metadata"], chat_id=built["chat_id"],
                      task_contract=built["task_contract"], result="Task is running.")
    bind_task_to_project(root, built["id"], PROJECT, origin=_owner_task_origin(root, built["id"]))
    returned = {**seed, "task_contract": {"objective": "a lane's default contract"}, "_attempt": 2}
    adopt_saved_records([returned], root)
    assert returned["task_contract"] == built["task_contract"]


def test_a_parked_carrier_holds_until_its_own_effects_settled_through_an_early_resume_and_a_repeated_pause(root, monkeypatch):
    """The real hold over the durable pause row: an owner pause's sent work, the author's own tools and processes, and a
    money pause's own runs each keep the conversation and slot. A Resume granted meanwhile settles nothing; a newer Pause
    is not this one, yet its own effects still hold; a terminal (a Stop) ends the hold at once."""
    import threading
    import time

    from ouroboros import budget_pause as bp, presence_carrier, presence_continuation
    from ouroboros.owner_pause import SETTLEMENT_EXTERNAL_RUNNING
    from ouroboros.task_results import write_task_result

    _seed, built = _seed_and_built(root)
    tid = built["id"]
    monkeypatch.setattr(presence_carrier, "_HOLD_POLL_SEC", 0.01)
    monkeypatch.setattr(presence_carrier, "_RUNS_RECHECK_SEC", 0.01)
    blockers, runs_open = [], [False]
    monkeypatch.setattr(presence_continuation, "_custody_blockers", lambda *_a, **_k: list(blockers))
    monkeypatch.setattr(presence_carrier, "_task_runs_open", lambda *_a: runs_open[0])
    _ctx, _limit, pause = _pause(root, monkeypatch, task_id=tid)
    bp.end_dispatch_fence(tid)
    pause_id = pause["pause_id"]

    def row(**fields):
        bp.set_budget_pause(root, tid, {**bp.budget_pause_row(root, tid), **fields})

    def holding(reason="owner", settle_for=0.15):
        """A hold in its own thread; returns it after a moment in which it must not have returned on its own."""
        thread = threading.Thread(target=presence_carrier._hold_until_settled, args=(root, tid, pause_id, reason), daemon=True)
        thread.start()
        time.sleep(settle_for)
        return thread

    # The owner's Pause: its sent work keeps the hold, and an early Resume is no settlement of it.
    row(state=bp.STATE_PAUSED, settlement=SETTLEMENT_EXTERNAL_RUNNING)
    hold = holding()
    assert hold.is_alive(), "sent work still runs"
    row(state=bp.STATE_RESUME_GRANTED, grant={"grant_id": "early", "generation": 1})
    time.sleep(0.1)
    assert hold.is_alive(), "a Resume granted meanwhile settles nothing"
    # The sent work settled, the author's own tool has not: the conversation stays held.
    blockers.append({"kind": "tool"})
    row(settlement="")
    time.sleep(0.1)
    assert hold.is_alive(), "its own effects still run"
    # A repeated Pause is another pause; this hold no longer waits for that one's sent work, its own effects still count.
    row(pause_id="pause-newer", state=bp.STATE_PAUSED, settlement=SETTLEMENT_EXTERNAL_RUNNING)
    time.sleep(0.1)
    assert hold.is_alive(), "its own effects still hold across a repeated Pause"
    blockers.clear()
    hold.join(5)
    assert not hold.is_alive(), "nothing of its own runs: the hold ends"
    # A money pause: its own runs observed open keep the hold until they are stopped.
    row(pause_id=pause_id, state=bp.STATE_PAUSED, settlement="")
    runs_open[0] = True
    hold = holding("budget")
    assert hold.is_alive(), "a money pause waits for its own runs"
    runs_open[0] = False
    hold.join(5)
    assert not hold.is_alive()
    # A Stop's terminal ends every hold at once, whatever still reads open.
    blockers.append({"kind": "tool"})
    hold = holding()
    assert hold.is_alive()
    write_task_result(root, tid, "cancelled", result="Stopped.")
    hold.join(5)
    assert not hold.is_alive(), "a terminal ends the hold"
