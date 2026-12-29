"""Writes into the receipt of a Restart or an update which tasks it brings back.

Publish, forward, spend or withdraw a restart's queue selections.

Naming work belongs to restart_retention; generation/exit and owner-door
proofs belong to delegate_recovery. This writer takes one strict receipt look
before replacing the pointer, even when the queue has already been decided.
"""

from __future__ import annotations

import logging
import os
import pathlib
import time
from contextlib import contextmanager
from functools import partial
from typing import Any

from ouroboros import delegate_restart_records as records
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)


def returned_ids(receipt: dict) -> set[str]:
    return set().union(*(receipt.get(key) or () for key in ("task_ids", "return_ids", "queue_ids")))


def return_read_gap(exc: Exception) -> bool:
    """The selected return's policy: a store that did not answer is not evidence of absence."""
    from ouroboros.store import StoreError
    from ouroboros.usage_ledger import UsageLockUnavailable
    from supervisor.schedule_occurrence import unanswered_read

    return (isinstance(exc, StoreError) or unanswered_read(exc)
            or isinstance(exc, UsageLockUnavailable) and exc.reason == "contention")  # the money store's own word for busy


def require_return_read_answer(exc: Exception) -> bool:
    """Do not convert an unanswered read into a verdict for a selected return."""
    if return_read_gap(exc):
        raise exc
    return False


RESTORE_PATIENCE_SEC = 25.0  # how long one start asks again about interrupted work before it gives any up; a last pause may add to it


class RestoreStopped(Exception):
    """The start was stopped while it asked again: nothing is decided about that work."""


def patience_until() -> float:
    return time.monotonic() + RESTORE_PATIENCE_SEC


def _retry_return_read(waiting, task_id, until, operation, /, *args, **kwargs):
    """Ask an unanswered observation again, never a freeze or a queue effect: once for a selected boot return
    (``until`` 0), whose second failure keeps the queue; for a start's other work, all of it together, until then.
    A damaged file is no passing failure there."""
    from ouroboros.utils import JsonDamaged

    looks = 0
    while True:
        try:
            return operation(*args, **kwargs)
        except Exception as exc:
            looks += 1
            exc.saved_work = task_id  # for the words of a start that ends over it (``unread_work_words``)
            over = time.monotonic() >= until if until and waiting is not None else looks > 1
            if over or not return_read_gap(exc) or until and isinstance(exc, JsonDamaged):
                raise
            if waiting is not None and not waiting("saved_work", f"saved work task:{task_id}: {exc}"):
                if until:
                    raise RestoreStopped(task_id) from exc
                raise


def unread_work_words(exc: Exception) -> str:
    """What a start that one named work's unread record ended says; ``""`` for any other failure. The queue is whole
    then: whoever put a backup in its place would lose the newer work in it. No path: ``/api/health`` tells it to anybody."""
    work, cause = getattr(exc, "saved_work", ""), getattr(exc, "strerror", "") or type(exc).__name__
    return work and (f"What Ouroboros saved about one work ({work}) could not be read ({cause}). The saved task queue is whole, "
                     "so do not replace it. Make sure Ouroboros can read its data folder (the log names the file), then restart Ouroboros.")


def return_reader(waiting, task_id, until=0.0):
    """A per-row reader for boot assessment off Q; the callback owns wait and stop policy."""
    return partial(_retry_return_read, waiting, task_id, until)


def read_selected_return_result(read, root, task_id):
    from ouroboros.store import acquisition_budget
    with acquisition_budget(0):  # Late admission under Q: one immediate retry, no wait callback.
        return _retry_return_read(None, task_id, 0.0, read, root, task_id, strict=True)


def update_list_taken() -> bool:
    """Under Q: this process took its update's list, and nothing handed the work back yet."""
    from supervisor import restart_retention

    return bool(restart_retention._update_returns)


def note_update_carrier(meta: dict, slot: Any) -> None:
    """Under Q: a turn that still awaited its carrier when this update took its list runs in this process: an update
    that fails hands the turn back only once that process is proved dead."""
    from supervisor import restart_retention

    for captured in (restart_retention._update_returns.get("rows") or {}).values():
        if captured["meta"] is meta and captured["proc"] is None:
            captured["proc"] = slot.proc


def its_places_alone(task: dict, root: Any) -> bool:
    """A correspondent's turn, proved not moved to a Project: nobody in its place could press Resume. A binding that
    cannot be read now proves nothing, for the caller ends or keeps nothing of what this says."""
    from ouroboros.presence_carrier import moved_text_turn
    from ouroboros.task_carrier import execution_kind

    return execution_kind(task) == "presence" and not moved_text_turn(
        root, str(task.get("id") or task.get("task_id") or ""), task.get("metadata"), unreadable=True)


def ends_with_its_place(task: dict, root: Any, named: set) -> bool:
    """Whether boot leaves a queued correspondent's turn out of the queue: no returning door named it (Quit, a crash,
    Panic). Its place's recovery then ends it as an unnamed RUNNING one; a hold may have written its row ``scheduled``,
    which every reader takes for the queue's custody, so that word goes here. An exact pause with its source, a row
    this server already runs, or one that cannot be read or written, stays."""
    from ouroboros.task_results import STATUS_INTERRUPTED, STATUS_SCHEDULED, load_task_result, write_task_result
    from supervisor import queue
    from supervisor.restart_retention import exact_pause_row

    task_id = str(task.get("id") or "")
    if task_id in named or task_id in queue.RUNNING or exact_pause_row(task) or not its_places_alone(task, root):
        return False
    try:
        if (load_task_result(pathlib.Path(root), task_id, strict=True) or {}).get("status") == STATUS_SCHEDULED:
            write_task_result(pathlib.Path(root), task_id, STATUS_INTERRUPTED,
                              result="The application stopped before this conversation's returned turn could continue.")
    except Exception:
        log.warning("Returned turn %s stays queued: its end could not be written", task_id, exc_info=True)
        return False
    return True


def queued_stopped_seed(task: dict, meta: dict, seed: dict) -> dict:
    """D5 after confirmed slot death and a zero-call proof; older boot reads the pending attempt."""
    from ouroboros.model_wait import stamp_execution_handoff
    from ouroboros.work_stop import continuation_refusal
    from supervisor.task_admission import SEED_RETURN

    row = {**task, "_attempt": seed["from_attempt"] + 1, SEED_RETURN: {**seed, "cause": "restart"}}
    if task.get("admitted_dispatch") == "possible" and not continuation_refusal(task).get("dispatch_unknown"):
        # This new attempt has not been put. The earlier actual dispatch remains in its stored result.
        row["admitted_dispatch"] = "none"
    stamp_execution_handoff(row, meta)
    return row


def returned_uncalled(task: dict, stored: dict | None) -> dict:
    """The proof that a pooled task's one launch came back without a model call: the limit refused its body's first
    (``events_budget._handle_budget_pause``). While that pause stands on the row it is the proof itself; a Resume, or a
    stop's hold after it, carries it beside that launch's mark and start, and the next launch writes others. It does not
    say that nothing was done: a session a helper had sent out before is found again by its own start receipt."""
    from ouroboros.budget_pause import BUDGET_HOLD_KEY
    from ouroboros.owner_wait import governing_continuation
    from ouroboros.task_results import STATUS_SCHEDULED
    from ouroboros.work_stop import SELECTION_KEY
    from supervisor.task_admission import PRESTART_PROOF, _stored_row

    hold = task.get(BUDGET_HOLD_KEY) if isinstance(task.get(BUDGET_HOLD_KEY), dict) else {}
    pause = task.get("_budget_pause") or hold.get("replaced_fence_pause") or {}
    standing = (pause.get("status") == "paused_before_dispatch" and pause.get("replay_safe") is True
                and pause.get("physical_calls") == 0)
    resumed = SELECTION_KEY in task or task.get("budget_resumed_at")
    if (not (standing or hold or resumed) or governing_continuation(task) or (task.get("_attempt") or 1) != 1
            or task.get("original_task_id") or task.get("timeout_retry_from")):
        return {}
    stored = _stored_row(task) if stored is None else stored
    limit = stored.get("resource_limit") if isinstance(stored.get("resource_limit"), dict) else {}
    carried, launch = limit.get(PRESTART_PROOF), {"dispatch_mark": stored.get("admitted_dispatch_mark") or "",
                                                  "started_at": stored.get("started_at") or ""}
    if (stored.get("status") != STATUS_SCHEDULED or stored.get("admission_outcome") == "never_admitted"
            or not (standing or launch["dispatch_mark"] and isinstance(carried, dict)
                    and all(carried.get(key) == value for key, value in launch.items()))):
        return {}
    return {"replay_safe": True, "physical_calls": 0, **launch}


def hold_stopped_queue(task: dict, drive_root: Any, cause: str, *,
                       proof: dict | None = None, persist_result: bool = True) -> dict:
    """Boot after a holding stop: accepted, never-started work waits for Resume at any age.

    ``proof``: a return that did nothing yet (``task_admission.prestart_returned_unsent``); this hold
    replaces the result's record of it, so the hold carries it by value. An unreadable
    proof keeps only the queue hold: its result must survive until recheck/Resume."""
    from supervisor.events_budget import HOLD_SAVED_WORK, hold_budget_row
    from supervisor.task_admission import PRESTART_PROOF

    hold_budget_row(task, reason=HOLD_SAVED_WORK,
                    result_root=pathlib.Path(task.get("budget_drive_root") or drive_root) if persist_result else None,
                    existing_result_only=True,
                    detail=f"accepted before the application stopped ({cause}); starts after an explicit Resume",
                    extra={"root_task_id": str(task.get("root_task_id") or task.get("id") or ""), "door": cause,
                           **({PRESTART_PROOF: dict(proof)} if proof else {})})
    return task


def prepared_stop_policy(hold: dict | None, successor: str, *, projected: bool = False) -> dict:
    """Only a dated stop of this unissued root can supersede its writer wait.
    Derive the release from the door before comparing it with the recorded permission."""
    from ouroboros.work_stop import record_policy

    if (not isinstance(hold, dict) or hold.get("root_task_id") != successor
            or not isinstance(hold.get("held_at"), str) or not hold["held_at"].strip()):
        return {}
    if not projected and hold.keys() & {"status", "auto_resume", "exact_continuation", "resume_policy"}:
        return {}  # a queue decision cannot supply its own card flags
    policy = record_policy({"reason": hold.get("reason"), "door": hold.get("door")})
    if (policy["cause"] in {"app_stop", "panic"} and not policy.get("door_replaceable")
            and hold.get("release") == policy["release"]):
        return policy
    return {}


def restore_prepared_stop(task: dict, prior: dict | None, card: dict | None) -> None:
    """A stop card may have landed after the saved wait. A fresh boot projection can miss the store."""
    if (not task.get("_continuation_prepared") or not prior or not card
            or "resource_limit" not in card or "continuation_admission" in card):
        return
    from ouroboros.work_stop import writer_wait
    from supervisor.continuation_admission import card_stop

    if prior.get("_continuation_prepared") != task["_continuation_prepared"]:
        return
    if prior.get("_budget_pause_hold") is not None and not writer_wait(prior):
        return
    try:
        stop = card_stop(card, task["id"], prepared=prior)
    except (KeyError, TypeError, ValueError):
        return  # replay will refuse the conflicting evidence
    # Only this boot could have made the queue stop. Keep a proved stop of equal authority
    # if its replacement missed the card. Panic wins either way, even under a Pause.
    held = task.get("_budget_pause_hold")
    if held is None:
        if card.get("owner_pause") and stop["release"] != "owner":
            return  # Pause removed the ordinary member hold
    elif not writer_wait(task):
        release = prepared_stop_policy(held, task["id"]).get("release")
        if not release or release == "owner" and stop["release"] != "owner":
            return  # the receipt can bring the older card up to the queue's Panic
    task["_budget_pause_hold"] = stop


def hold_revoked_return(task: dict, root: Any) -> bool:
    """Under Q: turn a boot return back into a held row, with no new file reads or writes."""
    from supervisor.events_budget import budget_hold_fact
    from ouroboros.working_checkpoint import SOURCE_OWNER_WAIT

    if budget_hold_fact(task) or task.get("_budget_pause") or task.get("_terminalization_retry"):
        return False
    if wait := task.get("_owner_wait_resume"):
        # Keep the checkpoint, not the revoked choice to run it. Resume revalidates this exact source.
        attempt = task.get("_attempt") or 1
        if isinstance(wait, dict) and wait.get("wait_id") and wait.get("source_ref") and type(attempt) is int:
            task["_working_recovery"] = {**{key: wait[key] for key in (
                "source_ref", "wait_id", "started_at", "model_wait_quota_clock", "budget_paused_sec") if key in wait},
                "source_kind": SOURCE_OWNER_WAIT, "source_task_id": task["id"], "from_attempt": attempt,
                "cause": "app_stop", "boundary": f"{wait.get('reason')}_wait"}
            task["_attempt"] = attempt + 1
            task.pop("_owner_wait_resume")
    hold_stopped_queue(task, root, "app_stop", persist_result=False)
    return True


def revoke_receiver(root: Any) -> None:
    """Restore settled without proving no effect. Check the same selection when later rows enter Q."""
    from supervisor import queue
    from supervisor.queue_publication import mark_dirty_locked
    from supervisor.queue_snapshot import saved_return_basis

    with queue._queue_lock:
        os.environ[records.RECEIVER_ENV] = "-"
        names = returned_ids(saved_return_basis(root))
        for task in queue.PENDING:
            if task.get("id") in names and hold_revoked_return(task, root):
                mark_dirty_locked("queue_return_revoked")


def _legacy_restart_origins(root: Any) -> set[str]:
    from ouroboros.delegate_recovery import _read as read_delegation
    from ouroboros.queue_observation import read_saved_queue
    from supervisor.queue_snapshot import QUEUE_SNAPSHOT_SCHEMA_VERSION

    saved = read_saved_queue(root, schema_version=QUEUE_SNAPSHOT_SCHEMA_VERSION, with_liveness=False)
    if saved.status not in {"ok", "missing"}:
        raise OSError(f"Cannot fence legacy restart grants: {saved.detail}")
    origins = set()
    for row in [*saved.document.get("pending", ()), *saved.document.get("running", ())]:
        task = row.get("task") or {}
        wait = task.get("_owner_wait_resume")
        if isinstance(wait, dict) and isinstance(origin := wait.get("restart_transaction_id"), str) and origin:
            origins.add(origin)
        if task_id := task.get("id") or row.get("id"):
            if origin := read_delegation(root, str(task_id), strict=True).get("restart_transaction_id"):
                origins.add(str(origin))
    return origins


class RestoreRestartReceiptUnavailable(OSError):
    """Restore never entered the checkout and did not leave a provisional receipt fence."""

    before_tree_effects = True


@contextmanager
def interrupt_restart_return(root: Any, *, legacy_reader: bool = False):
    """Arm the non-returning door before code can move, without holding the receipt lock over Git."""
    from ouroboros.delegate_recovery import _owner_restriction, _prepared_owner_restart

    key = pathlib.Path(root).absolute()
    with records.transition:
        look = records.RestartLook(root)
        guard, previous, fenced = {}, {}, []
        publishing = False
        try:
            try:
                row = look.decision()
                restricted = bool(_owner_restriction(look))
            except ValueError:
                row, restricted = {}, True
            status = row.get("status")
            if (restricted or status == "prepared" and row.get("supervisor_pid") == os.getpid()
                    or status in (records.EXIT_ACK, records.RETURN_BOUND) and not row.get("returns_restored_at")):
                previous = look.previous_pointer()
                guard = _prepared_owner_restart(legacy=True)
                if isinstance(previous, dict) and previous.get("transaction_id"):
                    guard["restore_previous"] = previous["transaction_id"]
                if not restricted:
                    guard.update(door="restore", status="superseded_by_restore")
            if legacy_reader:
                records.fence_legacy_grants(look, _legacy_restart_origins(root), fenced)
            if guard:
                publishing = True
                records.publish(root, guard, previous=previous)
        except Exception as exc:
            records.undo_legacy_grants(fenced)
            # A failed pointer write can have landed. If publication's undo did not leave the
            # prior pointer, or readback is unavailable, do not promise readmission or a safe retry.
            if publishing and records.RestartLook(root).previous_pointer() != previous:
                raise OSError("Restore's previous restart receipt could not be verified") from exc
            raise RestoreRestartReceiptUnavailable(str(exc)) from exc
        records.active_restores.add(key)

    unapplied = False

    def settle(outcome):
        nonlocal unapplied
        if getattr(outcome, "before_tree_effects", False):
            with records.transition:
                records.undo_legacy_grants(fenced)
                if guard:
                    records.restore_pointer(root, guard, previous)
            unapplied = True

    try:
        yield settle
    except BaseException as exc:
        settle(exc)
        raise
    finally:
        try:
            # Undo only on the switch owner's positive proof; otherwise order revocation against Q.
            if not unapplied:
                revoke_receiver(root)
        finally:
            with records.transition:
                records.active_restores.remove(key)


def unrestored_returns(root: Any, *, look: records.RestartLook | None = None) -> dict:
    """Keep the unspent queue and old restriction. Displacing the pointer also keeps the live naming basis."""
    from ouroboros import delegate_recovery as restart
    from supervisor.queue_snapshot import saved_queue_decision, saved_queue_undecided, saved_return_unconfirmed

    with records.transition:
        look = look if look is not None else records.RestartLook(root)
        try:
            door = restart._owner_restriction(look)  # strict even if the queue already applied its names
            undecided = saved_queue_undecided() or saved_queue_decision() is not False or saved_return_unconfirmed(root)
            source = restart._queue_source(look, as_link=True) if undecided else {}
            incoming = restart.received_restart_door(look)
            # After the queue spends its receipt, the same process can still owe these handoffs.
            # carried_from alone is no longer a queue offer then, and a prepared door grants no names.
            basis = records.identity(incoming) if incoming and (not incoming.get("returns_restored_at")
                    or records.named_tasks(incoming) or incoming.get("pending_handoffs")
                    or "queue_return_seen" in incoming) else {}
        except ValueError:  # publish only a conservative hold; leave the broken pointer for its owning door
            source, basis, door = {}, {}, restart._prepared_owner_restart(legacy=True)
            records.write(root, door)
        return {**({"carried_from": source} if source else {}),
                **({"carried_owner_restart": door["transaction_id"]} if door else {}),
                **({"received_from": basis} if basis else {})}


def prepare_forwarding_owner_restart(root: Any) -> dict:
    from ouroboros import delegate_recovery as restart

    with records.transition:
        look = records.RestartLook(root)
        return restart.prepare_owner_restart(root, carried=unrestored_returns(root, look=look), look=look)


def _bind_quiz_returns(look, row, own, visible):
    """Project restrictions into fields older boots already use, without rewriting the prior ACK."""
    from supervisor.update_quiz_turn import QUIZ_READER

    seen = (set(row.get("queue_return_seen", ())) - set(row.pop(records.QUIZ_UNSEEN_EXCLUDED, ()))) | visible
    if row.get(QUIZ_READER) is False:
        for key in ("task_ids", "return_ids", "queue_ids"):
            if key in row:
                row[key] = [name for name in row[key] if name not in own]
        if "pending_handoffs" in row:
            row["pending_handoffs"] = [locator for locator, _, name in records._pending_names(row) if name not in own]
        if row.get("carried_from"):
            # Inspect the same coalesced selection a successor would inherit. The source may
            # have been spent by this preparer after the cut. Do not lend its ACK here.
            coalesced = "queue_return_seen" in row
            if coalesced:
                row["queue_return_seen"] = sorted(seen)
            older = look.forwarded(row, has_ack=coalesced, as_link=False)
            if excluded := records.quiz_return_names(older) - seen:
                row[records.QUIZ_UNSEEN_EXCLUDED] = sorted(excluded)
                seen |= excluded
    if "queue_return_seen" in row or seen:
        row["queue_return_seen"] = sorted(seen)
    row[records.QUIZ_RETURN_NAMES] = sorted(own & records.return_task_names(row))


def record_named_returns(root: Any, transaction_id: str, *, extension_only: bool, cut=None,
                         other_visible=(), revoked_at_selection=None, quiz_reader: bool | None = None, quiz_ids=(),
                         **names: set[str]) -> bool:
    from ouroboros import delegate_recovery as restart
    from supervisor.queue_snapshot import saved_return_basis

    with records.transition:
        if revoked_at_selection is False and records.receiver_revoked():
            raise OSError("Restore revoked the receiver while Restart was choosing returns")
        look = records.RestartLook(root)
        try:
            active = look.decision()
        except ValueError:
            active = {}  # a subsequent forward restates the restriction, not the unreadable contents
        same = active.get("transaction_id") == transaction_id
        if extension_only and not same:
            return False  # a later door now owns the pointer
        row = look.read(transaction_id)
        if row and row.get("status") != "prepared":
            raise ValueError("An acknowledged restart receipt cannot take new names")
        row = dict(row) if row else {
            "schema": 1, "transaction_id": transaction_id, "status": "prepared", "supervisor_pid": os.getpid(),
            "generation": restart._PROCESS_GENERATION, "prepared_at": utc_now_iso(), "expected_exit_code": 42}
        if not same:
            row.update(unrestored_returns(root, look=look))
        from supervisor.update_quiz_turn import QUIZ_READER

        own = records.quiz_return_names(row) | set(quiz_ids)
        if quiz_reader is not None:
            row[QUIZ_READER] = quiz_reader
        if active and getattr(cut, "incomplete", False) and not records.receiver_revoked():
            # The queue can land (and its receipt be spent) between the actual list cut and this write.
            # Recover only the exact decision this process already applied, never an unrelated historical ACK.
            if basis := saved_return_basis(root):
                source = look.read(basis["transaction_id"])
                if records.matches(basis, source) and restart._received_here(source):
                    row["carried_from"] = records.identity(source)
            if row.get("carried_from"):
                row.setdefault("queue_return_seen", [])
        visible = (cut.visible | set(other_visible)) - {""} if "queue_return_seen" in row and hasattr(cut, "visible") else set()
        row.update({key: sorted(set(row.get(key) or []) | values) for key, values in names.items()})
        _bind_quiz_returns(look, row, own, visible)
        if same:
            records.write(root, row)
        else:
            records.publish(root, row, previous=look.previous_pointer())
        return True


def spend_queue_return(root, transaction, waiting) -> bool:
    """The applied queue's restart receipt, spent once its rows are durable. A failed write waits under its own code,
    never the queue's: the queue was read, and what its look found (a kept damaged copy) stays the boot's (#5136)."""
    while True:
        try:
            consume_return_transaction(root, transaction)
            return True
        except OSError as exc:
            log.warning("Restart receipt %s still unspent: %s", transaction.get("transaction_id"), exc)
            if waiting is None or not waiting("restart_record", f"restart receipt: {type(exc).__name__}: {exc}"):
                return False
        except ValueError as exc:
            log.warning("Restart receipt cannot be marked restored; the applied queue is kept: %s", exc)
            return True


def consume_return_transaction(root: Any, row: dict) -> None:
    """Spend only the exact source whose queue handover landed, never the then-active successor."""
    from ouroboros import delegate_recovery as restart

    if row:
        with records.transition:
            if records.receiver_revoked():
                return
            if records.restore_in_progress(root):
                raise OSError("Restore has not settled this process's restart receipt")
            current = records.read(root, row["transaction_id"], strict=True)
            if not records.matches(row, current) or current.get("status") not in {restart._RETURN_BOUND, restart._EXIT_ACK}:
                raise ValueError("The restart receipt this handover used is no longer at its recorded identity")
            if not current.get("returns_restored_at"):
                current.update(status=restart._EXIT_ACK, returns_restored_at=utc_now_iso(),
                               return_generation=restart._PROCESS_GENERATION, return_pid=os.getpid())
                current.pop("task_ids", None)  # the old reader treats that field as launch permission even after spend
                current["applied_task_ids"] = records.named_tasks(row)
                current.update({key: row.get(key, []) for key in ("return_ids", "queue_ids", "pending_handoffs")
                                if key in current or key in row})
                if records.QUIZ_RETURN_NAMES in row:
                    # The applied selection can include names carried through its own predecessor.
                    current[records.QUIZ_RETURN_NAMES] = row[records.QUIZ_RETURN_NAMES]
                records.write(root, current)
