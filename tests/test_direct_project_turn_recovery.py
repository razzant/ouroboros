"""A direct Project turn keeps the admission basis it consumed through stop, restore and Resume (#2547).

The contributor's report: a Project-room direct turn saved its loop state when
the application stopped and was restored into the pending queue; the owner's
Resume released the stop hold (``ok: true``), yet the task stayed pending under
``project_routing_fence_lookup_failed`` because neither its result nor its
restored row carried ``_project_admission``. Queued Project work carries that
basis from admission through snapshots; the direct lane bound the room but
recorded no basis, so restore could only ask for one that never existed.

These tests drive the real seams: the conversation lane's admission (the RUNNING
row in the server), the carrier's first step (the Project binding, the basis the
turn then carries) and the agent's RUNNING writer run by the real worker body
here, the loop's working checkpoint, the stop's queue publication, the next
generation's queue init and restore, the owner's Resume and the assigner's
Project-hold revalidation. A genuinely missing basis keeps its hold.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from ouroboros.task_results import load_task_result
from tests._cancel_intents_shared import _CaptureQueue
from tests.test_direct_roots_adoption import _crash_without_projections, _install, _next_generation

PID = "room-2547"


def _admit_project_turn(tmp_path, monkeypatch):
    """The real door admits one owner turn in a registered Project room to the conversation lane: its
    RUNNING row and the ready lane spare's queue; nothing of the body runs in the server."""
    from ouroboros.projects_registry import create_project
    from ouroboros.task_carrier import LANE_CONVERSATION
    from supervisor import message_bus, workers
    from supervisor import worker_chat_lane as lane
    from tests.conversation_carrier_support import install_lane_spare

    project = create_project(tmp_path, PID, name="Room 2547")
    monkeypatch.setattr(workers, "REPO_DIR", tmp_path / "repo")
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: None)
    monkeypatch.setattr(workers, "_get_chat_agent", lambda: pytest.fail("the server constructed an agent"))
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(
        send_chat_action=lambda *a, **k: None, broadcast=lambda *a, **k: None, push_log=lambda *a, **k: None))
    from ouroboros.project_dialogue import build_owner_message_ref

    workers.open_repo_writer_admission()
    spare = install_lane_spare(workers, 90)
    words = "Continue the room's work"
    # The identity the owner door mints for these words (``message_ingress.record_inbound_message``, by value when
    # its best-effort row is lost): the room's binder checks the text it is given against its checksum before the
    # turn keeps its basis, so an artificial checksum would only test a refused bind.
    origin = build_owner_message_ref(chat_id=project["chat_id"], client_message_id="msg-2547",
                                     ts="2026-10-31T12:00:00+00:00", text=words)
    lane.handle_chat_direct(project["chat_id"], words, task_metadata={
        "project_id": PID, "client_message_id": "msg-2547", "origin_message_ref": origin,
        "origin_message_text": words})
    [tid] = [task_id for task_id, meta in workers.RUNNING.items() if meta.get("lane") == LANE_CONVERSATION]
    assert spare.busy_task_id == tid, "the lane admitted the Project turn to its carrier"
    return project, SimpleNamespace(task_id=tid, spare=spare, workers=workers, task=None)


def _run_until_saved(tmp_path, admitted):
    """The carrier runs the turn: its first step binds the room (the basis the turn then carries), the
    agent's RUNNING writer records the start and its loop saves one working round. Returns the
    carrier's task (the seed with the first step laid onto it)."""
    from ouroboros import working_checkpoint as wc
    from ouroboros.agent import OuroborosAgent
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests.conversation_carrier_support import carry

    def body(task):
        owner = SimpleNamespace(env=SimpleNamespace(drive_root=tmp_path, budget_drive_root=tmp_path),
                                _task_started_ts=time.time())
        OuroborosAgent._persist_running_record(owner, task)
        _ctx, limit = _loop_ctx(tmp_path, task["id"], direct=True, attempt=0)
        wc.save_round(limit, "pre_effect")
        admitted.task = task
        return []

    if admitted.spare.in_q:  # the dispatched turn: the carrier's first step, then this body
        carry(admitted.workers, admitted.spare, SimpleNamespace(handle_task=body, _event_queue=None),
              out_q=_CaptureQueue())
    else:  # a carrier that already took its first step continues with this body
        body(admitted.task)
    assert admitted.task is not None and admitted.task["id"] == admitted.task_id
    return admitted.task


def _publish_stop(tmp_path, admitted):
    """The stopping process publishes its queue with the live lane turn on its RUNNING roster (the one
    roster every focus has now); then the process ends with its carriers and its table."""
    from supervisor.queue_snapshot import persist_queue_snapshot

    assert persist_queue_snapshot(reason="pre_restart_exit") is True
    snapshot = json.loads((tmp_path / "state" / "queue_snapshot.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in snapshot["running"]] == [admitted.task_id], "the stop named the live lane turn"
    _process_ended(admitted)


def _process_ended(admitted):
    """The process ends with its lane carriers and its live rows; the fixture's project pool stands for
    the next generation's."""
    from supervisor.worker_pool_lifecycle import is_lane_slot

    admitted.workers.RUNNING.clear()
    for wid in [wid for wid, slot in admitted.workers.WORKERS.items() if is_lane_slot(slot)]:
        admitted.workers.WORKERS.pop(wid)


def _restore_next_generation(tmp_path, monkeypatch, queue):
    _next_generation(monkeypatch, tmp_path)
    queue.PENDING.clear()
    queue.init(tmp_path)
    fenced: list = []
    queue.restore_pending_from_snapshot(terminalized=fenced)
    return fenced


def _resume_and_revalidate(queue, task_id):
    from supervisor.events_budget import budget_hold_fact
    from supervisor.task_admission import revalidate_project_holds

    outcome = queue.resume_budget_paused_task(task_id)
    assert outcome["ok"], outcome
    row = next(row for row in queue.PENDING if row["id"] == task_id)
    assert budget_hold_fact(row) is None, "Resume released the application-stop hold"
    with queue._queue_lock:
        revalidate_project_holds()
    return row


@pytest.mark.parametrize("door", ["published_stop", "crash_without_projections"])
def test_a_direct_project_turn_continues_after_stop_restore_and_resume(tmp_path, monkeypatch, door):
    from ouroboros import cancel_intents as ci
    from ouroboros.project_admission import validate_project_admission
    from supervisor.task_admission import _working_resume_granted

    queue, _workers = _install(tmp_path, monkeypatch)
    project, admitted = _admit_project_turn(tmp_path, monkeypatch)
    task = _run_until_saved(tmp_path, admitted)
    tid = task["id"]

    stored = load_task_result(tmp_path, tid)
    assert stored["project_id"] == PID and stored["_is_direct_chat"] is True
    assert "_project_admission" in stored, "the canonical result keeps the basis the turn consumed"
    basis = validate_project_admission(stored["_project_admission"])
    assert basis["project_id"] == PID and basis["project"]["chat_id"] == project["chat_id"]
    assert not basis.get("legacy_basis")

    if door == "published_stop":
        _publish_stop(tmp_path, admitted)
        fenced = _restore_next_generation(tmp_path, monkeypatch, queue)
    else:
        _process_ended(admitted)
        fenced = _crash_without_projections(tmp_path, monkeypatch, queue)

    assert fenced == [] and not ci.has_active_intent(tmp_path, tid, strict=True)
    row = next(row for row in queue.PENDING if row["id"] == tid)
    assert row["project_id"] == PID and row["_is_direct_chat"] is True
    assert row.get("_project_admission") == stored["_project_admission"], "the restored row keeps the basis"
    assert row["_working_recovery"]["source_ref"] and row["_attempt"] == 2

    row = _resume_and_revalidate(queue, tid)

    assert not row.get("_project_admission_restore_hold"), row.get("_project_admission_restore_hold")
    assert not row.get("_terminalization_retry")
    assert _working_resume_granted(row, tmp_path) is True, "the same saved continuation is the next attempt"
    from supervisor.worker_assignment import _candidate_ineligible

    with queue._queue_lock:
        assert _candidate_ineligible(queue, row, 5.0, {}) is False, "the assigner may launch the continuation"


def _held_row_without_basis(tmp_path, monkeypatch, queue, tid="legacy-direct"):
    """A direct turn from before the basis existed: saved, stopped, restored and resumed."""
    from ouroboros import working_checkpoint as wc
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from ouroboros.task_status import execution_owner_record
    from tests._budget_pause_exact_helpers import _loop_ctx

    project = create_project(tmp_path, PID, name="Room 2547")
    bind_task_to_project(tmp_path, tid, PID, project["chat_id"], origin={"absent": "mid_task_no_origin"})
    write_task_result(tmp_path, tid, STATUS_RUNNING, chat_id=project["chat_id"], task_attempt=0,
                      _is_direct_chat=True, project_id=PID,
                      execution_owner=execution_owner_record(tmp_path, {"id": tid, "_attempt": 0}, "direct"))
    _ctx, limit = _loop_ctx(tmp_path, tid, direct=True, attempt=0)
    wc.save_round(limit, "pre_effect")

    _crash_without_projections(tmp_path, monkeypatch, queue)
    row = next(row for row in queue.PENDING if row["id"] == tid)
    assert "_project_admission" not in row
    return _resume_and_revalidate(queue, tid)


def test_a_direct_turn_without_a_recorded_basis_keeps_its_project_hold(tmp_path, monkeypatch):
    """A row from before the basis existed proves no original identity; Resume never synthesizes one."""
    queue, _workers = _install(tmp_path, monkeypatch)

    row = _held_row_without_basis(tmp_path, monkeypatch, queue)

    hold = row.get("_project_admission_restore_hold") or {}
    assert hold.get("reason") == "project_assignment_unproven", "a permanent gap, never a read retried"
    assert "missing or invalid" in hold.get("detail", "")
    assert "_project_admission" not in row, "no basis is recaptured from today's registry"


def test_the_owners_re_placement_readmits_a_row_without_a_recorded_basis(tmp_path, monkeypatch):
    """The recovery for such a row is an explicit present-day decision: the existing move into
    its own Project grants a basis for this room now, and its saved continuation then runs."""
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from supervisor.task_admission import _working_resume_granted, revalidate_project_holds
    from supervisor.worker_assignment import _candidate_ineligible

    queue, workers = _install(tmp_path, monkeypatch)
    row = _held_row_without_basis(tmp_path, monkeypatch, queue)
    assert row.get("_project_admission_restore_hold")

    outcome = move_task_to_project(tmp_path, row["id"], PID, origin={"absent": "mid_task_no_origin"},
                                   basis=placement_basis(tmp_path, row["id"], PID),
                                   running=workers.RUNNING, pending=workers.PENDING, initiated_by="owner")
    with queue._queue_lock:
        revalidate_project_holds()

    assert outcome["status"] == "delivered" and outcome["adopted"] is True
    assert row["_project_admission"]["project_id"] == PID and not row["_project_admission"].get("legacy_basis")
    assert not row.get("_project_admission_restore_hold"), row.get("_project_admission_restore_hold")
    assert _working_resume_granted(row, tmp_path) is True, "the same saved continuation is the next attempt"
    with queue._queue_lock:
        assert _candidate_ineligible(queue, row, 5.0, {}) is False


def test_a_parked_direct_project_turn_keeps_its_basis_through_the_queue_and_a_stop(tmp_path, monkeypatch):
    """The pause branch (31 Oct: Nova, Circles): a lane turn's exact pause takes the ordinary pooled
    path — its ``budget_pause`` frame parks the turn's own record, RUNNING -> PENDING — which a later
    pooled attempt and the next restore read; its basis rides unchanged."""
    from ouroboros import budget_pause
    from tests._budget_pause_exact_helpers import _pause
    from tests.conversation_carrier_support import park_lane_pause

    queue, workers = _install(tmp_path, monkeypatch)
    _project, admitted = _admit_project_turn(tmp_path, monkeypatch)
    task = _run_until_saved(tmp_path, admitted)
    basis = task["_project_admission"]
    # The carrier's loop writes the durable pause row and raises; its frame reaches the supervisor.
    _ctx, _limit, pause = _pause(tmp_path, monkeypatch, task_id=task["id"])
    budget_pause.end_dispatch_fence(task["id"])
    park_lane_pause({**budget_pause.pause_event(task, pause), "worker_id": admitted.spare.wid})
    assert task["id"] not in workers.RUNNING
    [parked] = [row for row in workers.PENDING if row["id"] == task["id"]]
    assert parked["_project_admission"] == basis
    _process_ended(admitted)

    _restore_next_generation(tmp_path, monkeypatch, queue)

    [row] = [row for row in queue.PENDING if row["id"] == task["id"]]
    assert row["_project_admission"] == basis, row.get("_project_admission")
    assert not row["_project_admission"].get("legacy_basis"), "restore never recaptures the basis"


@pytest.mark.parametrize("given", ["its_words", "no_words", "other_words"])
def test_the_rooms_binder_keeps_an_ingress_identity_and_refuses_words_it_does_not_cover(tmp_path, given):
    """The surviving direct-turn path at the guard itself (``projects_registry._validated_origin``): a same-room
    origin the owner door minted binds under the room's basis with its words or none, keeping no copy; words its
    checksum does not cover are refused before any binding or basis exists, never bound beside that identity."""
    from ouroboros.project_admission import direct_turn_basis
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import bind_task_to_project, create_project, project_task_bindings

    project = create_project(tmp_path, PID, name="Room 2547")
    words = "Continue the room's work"
    ref = build_owner_message_ref(chat_id=project["chat_id"], client_message_id="msg-2547",
                                  ts="2026-10-31T12:00:00+00:00", text=words)
    origin = {"ref": ref, **{"its_words": {"text": words}, "no_words": {}, "other_words": {"text": "Other words"}}[given]}
    basis = direct_turn_basis(tmp_path, PID)
    if given == "other_words":
        with pytest.raises(ValueError, match="integrity check"):
            bind_task_to_project(tmp_path, "turn-2547", PID, project["chat_id"], origin=origin, admission_basis=basis)
        assert "turn-2547" not in project_task_bindings(tmp_path)
        return
    binding = bind_task_to_project(tmp_path, "turn-2547", PID, project["chat_id"], origin=origin, admission_basis=basis)
    assert binding["source_ref"] == ref and "source_text" not in binding and "source_input" not in binding
    assert project_task_bindings(tmp_path)["turn-2547"]["source_ref"] == ref
