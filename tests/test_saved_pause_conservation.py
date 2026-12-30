"""An unavailable result cannot turn accepted saved work into a failed pending task."""
from __future__ import annotations

import copy
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from ouroboros import budget_pause, store, task_results
from ouroboros.artifacts import read_actor_source_bytes
from supervisor import queue_snapshot
from supervisor.continuation_admission import admit_continuation
from tests._budget_pause_exact_helpers import _idle_worker, _install_queue, _pause
from tests._owner_continue_helpers import NONCE, _interrupted
from tests._store_journal_shared import exclusive_hold
from tests._store_shared import unreadable_result
from tests.test_owner_wait_restart import restart_case  # noqa: F401


def _saved_pause(root, monkeypatch, workers, *, project=False):
    ctx, _limit, pause = _pause(root, monkeypatch, task_id="saved", scope="task",
                               rail=budget_pause.RAIL_BILLING_AUTHORITY)
    budget_pause.end_dispatch_fence(ctx.task_id)
    row = budget_pause.set_budget_pause(root, ctx.task_id, {**pause, "state": budget_pause.STATE_PAUSED})
    assert row["reason"] == "authority"
    task = {"id": ctx.task_id, "type": "task", "chat_id": 0, "root_task_id": ctx.task_id,
            "_attempt": 1, "_budget_pause": budget_pause.exact_pause_marker(row)}
    if project:
        task["project_id"] = "project"
    workers.PENDING.append(task)
    return task, row, read_actor_source_bytes(root, ctx.task_id, row["source_ref"])


@contextmanager
def _result_gap(root, monkeypatch, kind, *, task_id="saved"):
    with monkeypatch.context() as patch:
        if kind == "unreadable":
            unreadable_result(patch, task_id, root=root)
        else:
            # Only this result observation is contended. Cancellation authority
            # and the snapshot remain readable, as in the real pending failure.
            # The observation is the row's document and its typed control columns alike
            # (``store_hot_facts.read`` serves the pause row without decoding the document).
            from ouroboros import store_hot_facts

            calls = []

            def contended(original):
                def busy_read(drive, tid, **kwargs):
                    if str(tid) != task_id:
                        return original(drive, tid, **kwargs)
                    temporary_root = Path(os.environ.get("OUROBOROS_TEST_TEMP_ROOT") or tempfile.gettempdir())
                    assert root.resolve().is_relative_to(temporary_root.resolve())
                    conn = exclusive_hold(store.store_path(root))  # under WAL too, the read is busy
                    try:
                        with store.acquisition_budget(0):
                            return original(drive, tid, **kwargs)
                    except store.StoreBusy as exc:
                        assert exc.reason == "contention" and exc.rollback_confirmed
                        calls.append(exc)
                        raise
                    finally:
                        conn.execute("ROLLBACK")
                        conn.close()
                return busy_read

            patch.setattr(task_results, "load_task_result", contended(task_results.load_task_result))
            patch.setattr(store_hot_facts, "read", contended(store_hot_facts.read))
            real_statuses = store_hot_facts.statuses

            def statuses(drive, ids):  # the same row, read in the pass's one batch
                ids = list(ids)
                if task_id not in map(str, ids):
                    return real_statuses(drive, ids)
                conn = exclusive_hold(store.store_path(root))
                try:
                    with store.acquisition_budget(0):
                        answers = real_statuses(drive, ids)
                finally:
                    conn.execute("ROLLBACK")
                    conn.close()
                calls.extend(answer for answer in answers.values() if isinstance(answer, store.StoreBusy))
                return answers

            patch.setattr(store_hot_facts, "statuses", statuses)
        yield
        if kind == "busy":
            assert calls, "the consumer must actually encounter SQLite contention"


@pytest.mark.parametrize(("project", "gap", "entry"), [
    pytest.param(False, "unreadable", "live", id='unscoped-unreadable-live'),
    pytest.param(True, "busy", "restore", id='project-busy-restore'),
])
def test_saved_technical_pause_survives_result_gap_then_explicit_resume(tmp_path, monkeypatch, entry, gap, project):
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    task, pause, source = _saved_pause(tmp_path, monkeypatch, workers, project=project)
    original_marker = copy.deepcopy(task["_budget_pause"])
    if entry == "restore":
        assert queue.persist_queue_snapshot(reason="saved-pause-test")
        workers.PENDING.clear()
    with _result_gap(tmp_path, monkeypatch, gap):
        if entry == "restore":
            assert queue.restore_pending_from_snapshot() == 1
        else:
            with queue._queue_lock:
                assert workers._drop_cancelled_pending()
        [kept] = workers.PENDING
        assert kept["id"] == "saved" and kept["_attempt"] == 1
        assert {k: v for k, v in kept["_budget_pause"].items() if k != "refusal"} == original_marker
        assert not kept.get("_terminalization_retry")
        assert not kept.get("_project_admission_restore_hold")
        assert not kept.get("_budget_pause_resume")
    with queue._queue_lock:
        assert workers._drop_cancelled_pending()
    assert workers.PENDING == [kept] and not kept.get("_budget_pause_resume")
    assert read_actor_source_bytes(tmp_path, "saved", pause["source_ref"]) == source
    assert task_results.load_task_result(tmp_path, "saved")["status"] != "failed"
    resumed = queue.resume_budget_paused_task("saved")
    assert resumed["ok"], resumed
    assert kept["_budget_pause_resume"]["source_ref"] == pause["source_ref"]
    assert kept["_budget_pause_resume"]["pause_id"] == pause["pause_id"]


@pytest.mark.parametrize("marker", [None, {}, {"exact_continuation": 1}])
def test_unsaved_unreadable_pending_keeps_its_existing_terminal_custody(tmp_path, monkeypatch, marker):
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    task_results.write_task_result(tmp_path, "saved", "scheduled")
    task = {"id": "saved", "type": "task", "chat_id": 0, "_attempt": 1}
    if marker is not None:
        task["_budget_pause"] = marker
    workers.PENDING.append(task)
    with _result_gap(tmp_path, monkeypatch, "unreadable"), queue._queue_lock:
        assert workers._drop_cancelled_pending()
    [kept] = workers.PENDING
    assert kept["_terminalization_retry"]["trigger"] == "pending_result_authority"
    assert kept["_terminalization_retry"]["status"] == "failed"
    assert not queue_snapshot._exact_pause_row(kept)


def test_a_row_held_for_its_admission_receipt_stays_unknown_while_its_result_is_unreadable(tmp_path, monkeypatch):
    """#2799: the tick's unreadable result authority never fails a row its host admission holds for an unread receipt
    (``ADMISSION_RECEIPT_HOLD``): the same row stays under its id and hold, its outcome unknown, never dispatched."""
    from supervisor import dispatch_choice
    from supervisor.task_admission import ADMISSION_RECEIPT_HOLD

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    task_results.write_task_result(tmp_path, "saved", "scheduled")
    task = {"id": "saved", "type": "task", "chat_id": 0, "_attempt": 1, ADMISSION_RECEIPT_HOLD: "its-admission"}
    workers.PENDING.append(task)
    with _result_gap(tmp_path, monkeypatch, "unreadable"), queue._queue_lock:
        assert workers._drop_cancelled_pending()
    [kept] = workers.PENDING
    assert kept is task and kept[ADMISSION_RECEIPT_HOLD] == "its-admission" and not kept.get("_terminalization_retry")
    assert dispatch_choice.choose(queue, 10) == []
    assert task_results.load_task_result(tmp_path, "saved")["status"] == "scheduled"


@pytest.mark.parametrize("door", ["app_stop", "owner_restart"])
@pytest.mark.parametrize("meeting", [True, False], ids=["first-meeting", "main-turn"])
def test_a_never_started_row_a_restart_holds_waits_for_resume_while_its_card_is_unreadable(tmp_path, monkeypatch,
                                                                                           meeting, door):
    """#2799: a durable admission's row, saved before its receipt, whose receipt landed but never read back (the first
    meeting's, or a Main turn's), returns at the next start under the stop's own hold: a quit's, or the owner's
    ordinary Restart's, whose list never names a row still held for its receipt. While its card cannot be read it
    keeps its id, its input and that hold for Resume, at restore and at the tick: never failed, nothing written for
    it, never dispatched. The class is the never-started row, whoever admitted it, not one producer's name."""
    import json

    from ouroboros import delegate_recovery
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.work_stop import current_stop
    from supervisor import dispatch_choice, first_meeting, task_admission, worker_chat_lane
    from supervisor.conversation_lane import PREPARE_KEY

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(queue, "prepare_root_billing", lambda task: None)
    tid = "meeting" if meeting else "main-turn"
    pressed, hold = "2026-11-21T10:47:12+00:00", task_admission.ADMISSION_RECEIPT_HOLD
    metadata = {"ui_control": {"name": first_meeting.CONTROL, "pressed_at": pressed},
                "objective_author": {"kind": "ui_control", "control": first_meeting.CONTROL}} if meeting else {}
    text = first_meeting.objective(pressed) if meeting else "Main turn accepted before the Restart"
    write = task_admission.write_task_result

    def landed_unanswered(root, task_id, *args, **kwargs):
        write(root, task_id, *args, **kwargs)
        raise OSError("the receipt write's answer was lost")

    def unread(*_args, **_kwargs):
        raise OSError("receipt unreadable")

    with monkeypatch.context() as admission:  # its receipt lands; neither its answer nor its readback is read
        admission.setattr(task_admission, "write_task_result", landed_unanswered)
        admission.setattr(task_admission, "load_task_result", unread)
        if meeting:
            answer = queue.enqueue_with_admission_receipt({
                "id": tid, "type": "task", "chat_id": WEB_UI_CHAT_ID, "root_task_id": tid, "delegation_role": "root",
                "text": text, "metadata": metadata}, durable=True)
            assert answer.get("_admission_uncertain") and not answer.get("_admission_blocked"), answer
        else:
            notices = []
            admission.setattr(workers, "send_with_budget", lambda *args, **kwargs: notices.append(kwargs))
            worker_chat_lane._defer_chat_for_restart({"id": tid, "type": "task", "chat_id": WEB_UI_CHAT_ID,
                "text": text, "_is_direct_chat": True}, WEB_UI_CHAT_ID, {"client_message_id": "turn-before-restart"})
            [notice] = notices
            assert (notice["system_type"], notice["task_id"]) == ("task_start_unconfirmed", tid)
    [row] = workers.PENDING
    assert row[hold] and list(queue.UNREAD_RECEIPTS.values()) == [tid]
    [saved] = [entry["task"] for entry in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())["pending"]]
    assert saved["id"] == tid and hold not in saved  # saved before its receipt; its in-process hold is not
    card = task_results.load_task_result(tmp_path, tid)
    assert card["host_admission"]["status"] == "accepted"
    if door == "owner_restart":  # the owner's Restart, published by the generation it stops; its list named nothing
        delegate_recovery.prepare_owner_restart(tmp_path, legacy=True)
    # The process ends; the next one starts with none of this generation's memory.
    workers.PENDING.clear()
    queue.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)
    with _result_gap(tmp_path, monkeypatch, "unreadable", task_id=tid):
        assert queue.restore_pending_from_snapshot() == 1
        [kept] = workers.PENDING
        assert (kept["id"], kept["text"], kept["metadata"]) == (tid, text, row["metadata"])
        if not meeting:
            assert kept[PREPARE_KEY] == row[PREPARE_KEY] and kept[PREPARE_KEY]["client_message_id"] == "turn-before-restart"
        assert first_meeting.meeting_row(kept) is meeting and not kept.get("_project_admission_restore_hold")
        stop = current_stop(kept)
        assert (stop["reason"], stop["door"], stop["release"]) == (
            "owner_restart_hold" if door == "owner_restart" else "saved_work_hold", door, "resume")
        held = kept["_budget_pause_hold"]
        assert not kept.get("_terminalization_retry") and hold not in kept
        with queue._queue_lock:
            assert workers._drop_cancelled_pending()
        assert workers.PENDING == [kept] and kept["_budget_pause_hold"] == held
        assert not kept.get("_terminalization_retry")
    assert dispatch_choice.choose(queue, 10) == []
    assert task_results.load_task_result(tmp_path, tid) == card, "nothing is written for it"


@pytest.mark.parametrize("dispatch", ["none", "possible"])
def test_only_a_never_started_held_row_outlives_an_unreadable_card(tmp_path, monkeypatch, dispatch):
    """The class above is the never-started row (``restart_retention.never_started``), not every held one: under the
    same owner's-Restart hold a row whose dispatch may have happened keeps the existing terminal custody of an
    unreadable result (failed once its card can be written), as before."""
    from ouroboros.work_stop import stop_record

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    task_results.write_task_result(tmp_path, "saved", "scheduled")
    task = {"id": "saved", "type": "task", "chat_id": 0, "_attempt": 1, "admitted_dispatch": dispatch,
            "_budget_pause_hold": stop_record("owner_restart_hold", held_at="2026-12-06T10:00:00+00:00",
                                              binding={"root_task_id": "saved"})}
    workers.PENDING.append(task)
    with _result_gap(tmp_path, monkeypatch, "unreadable"), queue._queue_lock:
        assert workers._drop_cancelled_pending()
    [kept] = workers.PENDING
    if dispatch == "none":
        assert kept is task and not kept.get("_terminalization_retry")
        return
    assert kept["_terminalization_retry"]["trigger"] == "pending_result_authority"
    assert kept["_terminalization_retry"]["status"] == "failed"


def _unissued_continue(root, monkeypatch, queue, workers):
    """A real Continue waiting for its predecessor's child. Its receipt was lost: the queued row is its only record."""
    from ouroboros.work_stop import writer_wait

    _interrupted(root)
    task_results.write_task_result(root, "pred-child", "running", chat_id=7)
    workers.RUNNING["pred-child"] = {"worker_id": 0, "attempt": 1, "task": {
        "id": "pred-child", "chat_id": 7, "type": "task", "_attempt": 1,
        "root_task_id": "pred-1", "parent_task_id": "pred-1"}}
    write = task_results.write_task_result

    def lose_receipt(*args, **kwargs):
        if "continuation_admission" in kwargs:
            raise OSError("receipt unavailable")
        return write(*args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(task_results, "write_task_result", lose_receipt)
        assert admit_continuation("pred-1", action_nonce=NONCE)["unconfirmed"]
    workers.RUNNING.clear()
    task_results.write_task_result(root, "pred-child", "completed", result="done")
    assert queue.persist_queue_snapshot(reason="unissued-continue")
    [row] = workers.PENDING
    assert row["_continuation_prepared"] and writer_wait(row) and row["admitted_dispatch"] == "none"
    return row


def _start_over_a_busy_card(root, monkeypatch, queue, workers, task_id, **options):
    """The next start reads its saved records, then the base is busy while it admits the saved rows."""
    admit = queue_snapshot._restore_retained

    def busy(*args, **kwargs):
        with _result_gap(root, monkeypatch, "busy", task_id=task_id):
            return admit(*args, **kwargs)

    workers.PENDING.clear()
    # A second start must not inherit this process's decision on the first snapshot.
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    monkeypatch.setattr(queue_snapshot, "_RESTORING", {})
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})
    queue.init(root, restore_owed=True)
    assert queue_snapshot.saved_queue_undecided()
    with monkeypatch.context() as start:
        start.setattr(queue_snapshot, "_restore_retained", busy)
        restored = queue.restore_pending_from_snapshot(**options)
    [row] = workers.PENDING
    return row, restored


def _pause_over_an_unread_panic(root, monkeypatch, queue, workers):
    """A Panic reached that Continue's card, the next Restart could not read it, then the owner paused the work."""
    from ouroboros import delegate_recovery
    from supervisor.owner_pause_control import request_owner_pause
    from supervisor.restart_retention import retained_pending
    from supervisor.restart_returns import pending_boot_stop

    row = _unissued_continue(root, monkeypatch, queue, workers)
    assert retained_pending(row, sleep_hold_reason="panic_hold")  # on its card; the saved queue still has the wait
    delegate_recovery.prepare_owner_restart(root, legacy=True)
    row, _restored = _start_over_a_busy_card(root, monkeypatch, queue, workers, row["id"])
    delegate_recovery.consume_owner_restart(root, delegate_recovery.owner_restart_held(root))
    assert pending_boot_stop(row)
    assert request_owner_pause(row["id"], request_id="pause")["snapshot_persisted"]
    assert not row.get("_budget_pause_hold")
    return row


def _across_result_gap(tmp_path, monkeypatch, queue, workers, row, entry):
    from supervisor import dispatch_choice

    tid, before = row["id"], copy.deepcopy(row)
    if entry == "live":
        with _result_gap(tmp_path, monkeypatch, "busy", task_id=tid), queue._queue_lock:
            assert workers._drop_cancelled_pending()
        assert workers.PENDING == [row] and row == before
    else:
        row, restored = _start_over_a_busy_card(tmp_path, monkeypatch, queue, workers, tid, max_age_sec=-1)
        assert restored == 1
        for key in ("_continuation_prepared", "_budget_pause_hold", "admitted_dispatch", "_attempt", "root_task_id"):
            assert row.get(key) == before.get(key), key
    assert not row.get("_terminalization_retry") and not row.get("_project_admission_restore_hold")
    assert dispatch_choice.choose(queue, 10) == []
    return row


@pytest.mark.parametrize("entry", ["live", "old-snapshot"])
@pytest.mark.parametrize("paused", [False, True], ids=["writer-wait", "pause-over-unread-panic"])
def test_an_unissued_continue_outlives_an_unreadable_card(tmp_path, monkeypatch, paused, entry):
    """One unissued attempt survives the same gap before and after publication. A writer wait names no
    release, and a Pause takes the hold away. Only the earlier writer settling or Resume lets it start."""
    from supervisor import dispatch_choice
    from supervisor.continuation_admission import recheck_held_continuations
    from supervisor.owner_pause_control import request_owner_pause

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    prepare = _pause_over_an_unread_panic if paused else _unissued_continue
    row = prepare(tmp_path, monkeypatch, queue, workers)
    row = _across_result_gap(tmp_path, monkeypatch, queue, workers, row, entry)
    tid = row["id"]

    answer = admit_continuation("pred-1", action_nonce=NONCE)
    assert answer.get("ok") and answer["held"] and answer["recovered"], answer
    card = task_results.load_task_result(tmp_path, tid)
    assert card["continuation_admission"]["binding"]["action_nonce"] == NONCE
    assert card["reason_code"] == ("panic_hold" if paused else "continuation_writer_unsettled")
    assert workers.PENDING == [row] and not row.get("_continuation_prepared")
    if paused:
        assert queue.resume_budget_paused_task(tid)["error"] == "panic_requires_owner_resume"
        return

    row = _across_result_gap(tmp_path, monkeypatch, queue, workers, row, entry)
    replay = admit_continuation("pred-1", action_nonce=NONCE)
    assert replay["task_id"] == tid and replay["held"] and not replay["recovered"]
    assert task_results.load_task_result(tmp_path, tid) == card and workers.PENDING == [row]
    if entry == "live":
        pause = request_owner_pause(tid, request_id="after-publication")
        assert pause["snapshot_persisted"] and not row.get("_budget_pause_hold")
        _across_result_gap(tmp_path, monkeypatch, queue, workers, row, entry)
        assert not recheck_held_continuations() and queue.BUDGET_ROOT_FENCES[tid]["fence_id"] == pause["fence_id"]
        assert queue.resume_budget_paused_task(tid)["owner_pause_released"]
    else:
        with _result_gap(tmp_path, monkeypatch, "busy", task_id=tid):
            assert not recheck_held_continuations() and workers.PENDING == [row]
        assert recheck_held_continuations() == [tid]
    assert not recheck_held_continuations() and dispatch_choice.choose(queue, 10) == [row]
    assert admit_continuation("pred-1", action_nonce=NONCE)["held"] is False and workers.PENDING == [row]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    workers.assign_tasks()
    assert [task["id"] for task in sent] == [tid] and not workers.PENDING


@pytest.mark.parametrize(("hold", "dispatch"), [
    ("writer-wait", "attempt"), ("writer-wait", "legacy"),
    ("pause-over-wait", "attempt"), ("pause-only", "attempt"), ("pause-only", "none"),
])
def test_a_published_continue_rechecks_its_card_before_release(tmp_path, monkeypatch, hold, dispatch):
    """A delayed snapshot can still say 'none' after the card recorded a possible dispatch.
    Neither the writer check nor an owner's Resume may repeat it after a busy boot."""
    from ouroboros.control_actor import owner_door
    from ouroboros.work_stop import writer_wait
    from supervisor import dispatch_choice, task_admission
    from supervisor.continuation_admission import recheck_held_continuations
    from supervisor.owner_pause_control import request_owner_pause
    from supervisor.restart_retention import prepare_restart_returns
    from tests._restart_saved_work_helpers import _ack

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    if hold == "pause-only":
        _interrupted(tmp_path)
        assert not admit_continuation("pred-1", action_nonce=NONCE)["held"]
        [row] = workers.PENDING
        pause = request_owner_pause(row["id"], request_id="before-boot", by={"actor": "owner"})
        assert pause["snapshot_persisted"] and not row.get("_budget_pause_hold")
        # Name the return so boot adds no application-stop hold beside the owner's Pause.
        prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING, transaction_id="paused-continue")
        _ack(tmp_path, "paused-continue")
    else:
        row = _unissued_continue(tmp_path, monkeypatch, queue, workers)
        assert admit_continuation("pred-1", action_nonce=NONCE)["held"] and writer_wait(row)
    tid = row["id"]
    assert row["_project_scope_none"] is True and not row.get("_continuation_prepared")
    if dispatch == "attempt":
        assert task_admission.record_project_dispatch_possible(row)
    elif dispatch == "legacy":  # Earlier launchers recorded only the possibility on the card.
        task_results.write_task_result(tmp_path, tid, "scheduled", admitted_dispatch="possible")
    if dispatch != "none":
        card = task_results.load_task_result(tmp_path, tid, strict=True)
        assert card["admitted_dispatch"] == "possible"
        assert card.get("admitted_dispatch_attempt") == (1 if dispatch == "attempt" else None)

    row = _across_result_gap(tmp_path, monkeypatch, queue, workers, row, "old-snapshot")
    assert row["id"] == tid and row["admitted_dispatch"] == "none"
    if hold == "pause-over-wait":
        pause = request_owner_pause(tid, request_id="after-boot", by={"actor": "owner"})
        assert pause["snapshot_persisted"] and not writer_wait(row)
    if hold != "writer-wait":
        assert queue.BUDGET_ROOT_FENCES[tid]["fence_id"] == pause["fence_id"]
    assert not recheck_held_continuations() and not dispatch_choice.choose(queue, 10)
    with owner_door("api_task_resume"):
        answer = queue.resume_budget_paused_task(tid)
    if dispatch == "none":
        assert answer["owner_pause_released"] and dispatch_choice.choose(queue, 10) == [row]
    else:
        assert answer["error"] == "dispatch_outcome_unknown" and answer["refusal_basis"] == "dispatch_unconfirmed"
        if hold == "writer-wait":
            assert writer_wait(row)
        else:
            assert queue.BUDGET_ROOT_FENCES[tid]["fence_id"] == pause["fence_id"]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    workers.assign_tasks()
    if dispatch == "none":
        assert [task["id"] for task in sent] == [tid] and not workers.PENDING
    else:
        assert not sent and workers.PENDING == [row] and not recheck_held_continuations()
        kept = task_results.load_task_result(tmp_path, tid, strict=True)
        assert kept["status"] == "scheduled" and kept["admitted_dispatch"] == "possible"


@pytest.mark.parametrize("published", [False, True], ids=["prepared", "published"])
@pytest.mark.parametrize("damage", ["possible-dispatch", "retry", "another-predecessor", "another-digest", "token"])
def test_a_preparation_that_proves_nothing_keeps_the_ordinary_ending(tmp_path, monkeypatch, damage, published):
    """The writer wait alone proves nothing about identity or dispatch at either entry."""
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    row = _unissued_continue(tmp_path, monkeypatch, queue, workers)
    if published:
        assert admit_continuation("pred-1", action_nonce=NONCE)["held"] and not row.get("_continuation_prepared")
    if damage == "possible-dispatch":
        row["admitted_dispatch"] = "possible"
    elif damage == "retry":
        row["_attempt"] = 2
    elif damage == "token":
        row["_admission_owner_token"] = "another"
    elif damage == "another-predecessor":
        row["metadata"]["continuation"]["predecessor_task_id"] = "another-root"
    elif published:
        row["metadata"]["continuation"]["admission"]["binding_sha256"] = "another-digest"
    else:
        row["_continuation_prepared"] = "another-digest"
    assert queue.persist_queue_snapshot(reason="damaged-preparation")
    at_start, restored = _start_over_a_busy_card(tmp_path, monkeypatch, queue, workers, row["id"], max_age_sec=-1)
    assert restored == 0
    workers.PENDING[:] = [row]
    with _result_gap(tmp_path, monkeypatch, "busy", task_id=row["id"]), queue._queue_lock:
        assert workers._drop_cancelled_pending()
    [live] = workers.PENDING
    for ended in (at_start, live):
        assert ended["_terminalization_retry"]["trigger"] == "pending_result_authority"
        assert ended["_terminalization_retry"]["status"] == "failed"


def test_a_published_continue_without_a_wait_cannot_dispatch_on_an_unknown_status(tmp_path, monkeypatch):
    from supervisor import dispatch_choice

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path)
    assert not admit_continuation("pred-1", action_nonce=NONCE)["held"]
    [row] = workers.PENDING
    assert dispatch_choice.choose(queue, 10) == [row]
    with _result_gap(tmp_path, monkeypatch, "busy", task_id=row["id"]), queue._queue_lock:
        assert workers._drop_cancelled_pending()
    assert not dispatch_choice.choose(queue, 10)


@pytest.mark.parametrize("published", [False, True], ids=["prepared", "published"])
def test_the_owners_stop_outranks_a_kept_unissued_continue(tmp_path, monkeypatch, published):
    """An unreadable card only postpones an open Stop: the next readable pass leaves the kept row to that Stop, whose
    own custody ends it as cancelled."""
    from ouroboros.cancel_intents import request_cancel

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(workers, "STOP_OWED", set())  # every test's Continue of this press has the same id
    row = _unissued_continue(tmp_path, monkeypatch, queue, workers)
    tid = row["id"]
    if published:
        assert admit_continuation("pred-1", action_nonce=NONCE)["held"]
    queue.ensure_control_task_result(tid)
    request_cancel(tmp_path, tid, reason="owner Stop")
    with _result_gap(tmp_path, monkeypatch, "busy", task_id=tid), queue._queue_lock:
        assert workers._drop_cancelled_pending()
    assert workers.PENDING == [row] and not row.get("_terminalization_retry") and not workers.STOP_OWED
    with queue._queue_lock:
        assert workers._drop_cancelled_pending()
    assert workers.PENDING == [row] and workers.STOP_OWED == {tid}
    assert queue.drive_cancel_intent_scope(tid, deliver=False) == "cancelled"
    assert workers.PENDING == [] and task_results.load_task_result(tmp_path, tid)["status"] == "cancelled"


def test_accepted_project_without_exact_pause_keeps_project_verification_hold(tmp_path, monkeypatch):
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    task_results.write_task_result(tmp_path, "saved", "scheduled")
    task = {"id": "saved", "type": "task", "chat_id": 0, "project_id": "project", "_attempt": 1}
    workers.PENDING.append(task)
    with _result_gap(tmp_path, monkeypatch, "unreadable"), queue._queue_lock:
        assert workers._drop_cancelled_pending()
    assert workers.PENDING == [task]
    assert task["_project_admission_restore_hold"]["reason"] == "project_routing_fence_lookup_failed"
    assert not task.get("_terminalization_retry") and not task.get("_budget_pause")


@pytest.mark.parametrize(("outcome", "entry"), [("completed", "restore"), ("stop", "live")])
def test_saved_pause_does_not_override_known_terminal_or_stop(tmp_path, monkeypatch, entry, outcome):
    from ouroboros.cancel_intents import request_cancel

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _saved_pause(tmp_path, monkeypatch, workers)
    if entry == "restore":
        assert queue.persist_queue_snapshot(reason="saved-pause-control")
        workers.PENDING.clear()
    if outcome == "completed":
        task_results.write_task_result(tmp_path, "saved", "completed", result="retained answer")
    else:
        request_cancel(tmp_path, "saved", reason="owner Stop")
    if entry == "restore":
        assert queue.restore_pending_from_snapshot() == 0
    else:
        with queue._queue_lock:
            assert workers._drop_cancelled_pending()
        assert [row["id"] for row in workers.PENDING] == ["saved"], "it ran: its Stop saves what it left, off this lock"
        assert queue.drive_cancel_intent_scope("saved")
    assert workers.PENDING == []
    if outcome == "completed":
        row = task_results.load_task_result(tmp_path, "saved")
        assert row["status"] == "completed" and row["result"] == "retained answer"


@pytest.mark.parametrize("entry", ["live", "restore"])
@pytest.mark.parametrize("gap", ["busy", "unreadable"])
def test_native_warm_handoff_survives_result_gap_until_explicit_resume(tmp_path, monkeypatch, entry, gap):
    """#1917's native carrier and the shared unreadable-result rule conserve the same work."""
    from ouroboros import owner_wait
    from tests.test_warm_restart_retention import _handoff, _park, _pool_events

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    events = _pool_events(workers, monkeypatch)
    ctx, limit, wait, _task = _park(tmp_path, workers, "sleep")
    original = read_actor_source_bytes(tmp_path, "saved-warm", wait["source_ref"])
    # The real current selector writes the native handoff. An unacknowledged
    # stop does not authorize its return; later explicit Resume owns recovery.
    selected = _handoff(tmp_path, workers, wait, ack=False)
    assert selected == {"saved-warm"}
    assert workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                                stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True,
                                preserve_running_task_ids=selected)
    [pending] = workers.PENDING
    carrier = copy.deepcopy(pending["_owner_wait_resume"])
    assert carrier["wait_id"] == wait["wait_id"] and not pending.get("_budget_pause")
    if entry == "restore":
        workers.PENDING.clear()
    with _result_gap(tmp_path, monkeypatch, gap, task_id="saved-warm"):
        if entry == "restore":
            assert queue.restore_pending_from_snapshot() == 1
        else:
            with queue._queue_lock:
                assert workers._drop_cancelled_pending()
        [kept] = workers.PENDING
        assert {k: v for k, v in kept["_owner_wait_resume"].items() if k != "refusal"} == carrier
        assert kept["_attempt"] == 1
        assert not kept.get("_terminalization_retry") and not kept.get("_budget_pause_resume")
        assert not kept.get("_project_admission_restore_hold")
    with queue._queue_lock:
        assert workers._drop_cancelled_pending()
    assert not owner_wait.restore_owner_wait_allowed(tmp_path, kept)
    assert not kept.get("_budget_pause_resume") and workers.RUNNING == {}
    assert not [event for event in events if event.get("type") == "task_done"]
    assert read_actor_source_bytes(tmp_path, "saved-warm", wait["source_ref"]) == original
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    resumed = queue.resume_budget_paused_task("saved-warm")
    assert resumed["ok"], resumed
    assert not kept.get("_owner_wait_resume") and kept["_budget_pause_resume"]["grant_id"]
    ctx.budget_pause_resume = kept["_budget_pause_resume"]
    saved = budget_pause.load_budget_pause(ctx)
    assert saved["messages"] == limit.messages and saved["task_attempt"] == 1
    assert read_actor_source_bytes(tmp_path, "saved-warm", wait["source_ref"]) == original


@pytest.mark.parametrize("entry", ["live", "restore"])
def test_native_project_handoff_keeps_its_verification_owner(restart_case, monkeypatch, entry):  # noqa: F811
    from types import SimpleNamespace
    from ouroboros.work_stop import continuation_refusal
    from supervisor import queue, workers
    from tests.test_owner_wait_restart import restore_project_wait
    from tests.test_project_hold_recovery import worker

    case = restart_case
    restored = restore_project_wait(case, monkeypatch, registry_outage=False)
    carrier = copy.deepcopy(restored["_owner_wait_resume"])
    source = read_actor_source_bytes(case.root, case.task_id, carrier["source_ref"])
    if entry == "restore":
        assert queue.persist_queue_snapshot(reason="native-project-result-gap")
        workers.PENDING.clear()
    with _result_gap(case.root, monkeypatch, "unreadable", task_id=case.task_id):
        if entry == "restore":
            queue.restore_pending_from_snapshot()
        else:
            with queue._queue_lock:
                assert workers._drop_cancelled_pending()
        [kept] = workers.PENDING
        assert {k: v for k, v in kept["_owner_wait_resume"].items() if k != "refusal"} == carrier
        assert kept["_project_admission_restore_hold"]["reason"] == "project_routing_fence_lookup_failed"
        assert not kept.get("_terminalization_retry")
    sent = worker(SimpleNamespace(root=case.root), monkeypatch)
    workers.assign_tasks()
    workers.assign_tasks()
    if entry == "restore":
        # Project verification does not erase boot's separate saved-source hold.
        # This test proves conservation and that each existing owner still runs.
        assert not sent and continuation_refusal(kept)
        assert not kept.get("_project_admission_restore_hold")
        assert {k: v for k, v in kept["_owner_wait_resume"].items() if k != "refusal"} == carrier
        assert not kept.get("_terminalization_retry")
        assert read_actor_source_bytes(case.root, case.task_id, carrier["source_ref"]) == source
        return
    assert [row["id"] for row in sent] == [case.task_id]
    assert sent[0]["_owner_wait_resume"] == carrier and sent[0]["_attempt"] == case.attempt
    assert not sent[0].get("_project_admission_restore_hold")
    assert read_actor_source_bytes(case.root, case.task_id, carrier["source_ref"]) == source
