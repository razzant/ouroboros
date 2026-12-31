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
from copy import deepcopy
from functools import partial
from typing import Any

from ouroboros import delegate_restart_records as records
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)


def returned_ids(receipt: dict) -> set[str]:
    return set().union(*(receipt.get(key) or () for key in ("task_ids", "return_ids", "queue_ids")))


def split_return_attempt(task: dict) -> Any:
    """The attempt whose ending may still lie on this queued return's own drive, else None. A saved step returns as the
    attempt after it. A warm wait goes on in its own, and so does the pause a refused return of its sleep left. The
    worker of either may have ended before it saved anything new. Compare drives off Q."""
    from ouroboros.owner_wait import governing_continuation
    from ouroboros.work_stop import pause_marker, saved_warm_sleep
    from supervisor.restart_retention import exact_pause_row

    if not task.get("drive_root"):
        return None
    own, source, carrier = task.get("_attempt") or 1, task.get("_working_recovery"), governing_continuation(task)
    if exact_pause_row(task):
        return own if saved_warm_sleep(pause_marker(task)) else None
    if carrier == "owner_wait":
        return own
    if (carrier == "working" and isinstance(source, dict)
            and source.get("continued_from_task_id", source.get("source_task_id")) == task["id"]):
        return source.get("continued_from_attempt", source.get("from_attempt")) or 0
    return None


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


def projected_stop(card, successor):
    """Read a complete scheduled stop or the writer wait the admission recorded."""
    from ouroboros.work_stop import record_policy, writer_wait
    from supervisor.continuation_admission import ContinueRefusal

    hold = card.get("resource_limit")
    if (not isinstance(hold, dict) or card.get("task_id") != successor or card.get("status") != "scheduled"
            or hold.get("root_task_id") != successor or hold.get("status") != "budget_hold"
            or hold.get("auto_resume") is not False or hold.get("exact_continuation") is not False):
        raise ContinueRefusal("continuation_identity_conflict")
    receipt = card.get("continuation_admission")
    if receipt and writer_wait({"_budget_pause_hold": hold}):
        if (receipt.get("held") is not True or card.get("reason_code") != record_policy(hold)["ui_code"]
                or hold.get("release") != "none" or "resume_policy" in hold or not hold.get("held_at")
                or hold.get("predecessor_task_id") != receipt["binding"]["predecessor_task_id"]):
            raise ContinueRefusal("continuation_identity_conflict")
    else:
        policy = prepared_stop_policy(hold, successor, projected=True)
        if (not policy or card.get("reason_code") != policy["ui_code"]
                or hold.get("resume_policy") != "explicit_selection_same_seam"):
            raise ContinueRefusal("continuation_identity_conflict")
    return {k: v for k, v in hold.items() if k not in {"status", "auto_resume", "exact_continuation", "resume_policy"}}


def prepared_stop_matches(task, stop, *, paused, seed):
    """Compare verified stops after reconciliation. Only the queue refreshes the writer list."""
    from ouroboros.work_stop import writer_wait

    if not task.get("_continuation_prepared"):
        return False
    held = task.get("_budget_pause_hold")
    if stop["release"] == "none" and writer_wait(task):  # projected_stop required a receipt
        for rows in (stop.get("blockers"), held.get("blockers")):
            if not isinstance(rows, list) or not rows or not all(
                    isinstance(b, dict) and isinstance(b.get("kind"), str) and b["kind"] for b in rows):
                return False
        stop = {**stop, "blockers": held["blockers"]}
    if held == stop:
        return True
    if stop["release"] == "owner":
        return False
    # A Pause or application stop can replace a writer wait. A Panic wins over an ordinary stop.
    if held is None:
        return bool(paused)
    policy = prepared_stop_policy(held, task["id"])
    return bool(seed and policy and (stop["release"] == "none" or policy["cause"] == "panic"))


def pending_stop_projection(task, card):
    """Only the current hold can be owed after the admission receipt itself has landed."""
    from supervisor.events_budget import hold_result_fields

    hold = task.get("_budget_pause_hold")
    if task.get("_continuation_prepared") and (policy := prepared_stop_policy(hold, task["id"])):
        fields = hold_result_fields(hold, policy["ui_code"])
        if any(card.get(key) != value for key, value in fields.items()):
            return fields
    return {}


def pending_boot_stop(task) -> bool:
    marker = task.get("_continuation_prepared")
    return isinstance(marker, dict) and "unverified_boot_stop" in marker


def _pause_id(latch, successor):
    if (isinstance(latch, dict) and latch.get("cause") == "owner_pause" and latch.get("status") == "paused"
            and latch.get("scope") == "root" and latch.get("root_task_id") == successor):
        return latch.get("fence_id")


def prepared_pause(card, successor, latch):
    """A closed Pause may precede its queue latch. A restored latch must name that same Pause."""
    from ouroboros.owner_pause import fence_closed
    from supervisor.continuation_admission import ContinueRefusal

    owner = card.get("owner_pause")
    if "owner_pause" in card and (not isinstance(owner, dict) or not fence_closed(owner)
                                  or owner.get("root_task_id") != successor or not owner.get("fence_id")):
        raise ContinueRefusal("continuation_identity_conflict")
    if latch and (owner or latch.get("cause") == "owner_pause"):
        if not owner:
            raise ContinueRefusal("continuation_unconfirmed")  # Pause may have landed after the card read
        if _pause_id(latch, successor) != owner["fence_id"]:
            raise ContinueRefusal("continuation_identity_conflict")
        return owner["fence_id"]


def _same_boot_stop(task, latch) -> bool:
    marker = task.get("_continuation_prepared")
    pending = marker.get("unverified_boot_stop") if isinstance(marker, dict) else None
    held = task.get("_budget_pause_hold")
    release = prepared_stop_policy(pending, task["id"]).get("release")
    # Only a Pause of this tree can have removed an ordinary hold while the card was unreadable.
    paused = held is None and release == "resume" and _pause_id(latch, task["id"])
    return bool(release and (pending == held or paused))


def _stronger_card_stop(task, card, latch) -> bool:
    """Older boots left no read marker. Panic can tighten a Restart or the Pause
    that replaced it. The join verifies the closed Pause and both copies of the attempt."""
    limit = (card or {}).get("resource_limit")
    held = task.get("_budget_pause_hold")
    return bool(isinstance(limit, dict) and limit.get("release") == "owner" and (
        prepared_stop_policy(held, task["id"]).get("release") == "resume"
        or held is None and _pause_id(latch, task["id"])))


def restore_prepared_stop(task: dict, prior: dict | None, card: dict | None, fences, *, read_error=None) -> None:
    """A stop card may have landed after the saved wait. Remember which hold boot made over
    that wait if the card cannot be read. An older tie without that proof stays disputed."""
    marker = task.get("_continuation_prepared")
    if not marker or not prior or prior.get("_continuation_prepared") != marker:
        return
    from ouroboros.work_stop import writer_wait

    # The saved map and parked root fences are back now. Check the saved pair before accepting a new door.
    latch = fences.get(task["id"])
    if pending_boot_stop(prior) and not _same_boot_stop(prior, latch):
        return
    fresh = prior.get("_budget_pause_hold") is None or writer_wait(prior)
    if read_error is not None:
        from ouroboros.store import StoreLost

        held = task.get("_budget_pause_hold")
        if (fresh and prepared_stop_policy(held, task["id"]) and return_read_gap(read_error)
                and not isinstance(read_error, (ValueError, StoreLost))):
            proof = marker if isinstance(marker, dict) else {"binding_sha256": marker}
            task["_continuation_prepared"] = {**proof, "unverified_boot_stop": deepcopy(held)}
        return
    if fresh or _same_boot_stop(task, latch) or _stronger_card_stop(task, card, latch):
        try:
            _join_prepared_stop(task, prior, card, latch)
        except (KeyError, TypeError, ValueError):
            return  # keep the evidence for replay to refuse
        if isinstance(marker, dict):
            marker.pop("unverified_boot_stop", None)


def _join_prepared_stop(task, source, card, latch):
    if not card or "resource_limit" not in card:
        return
    from ouroboros.work_stop import writer_wait
    from supervisor.continuation_admission import card_stop

    paused = prepared_pause(card, task["id"], latch)
    stop = card_stop(card, task["id"], prepared=source)
    if stop["release"] == "none":  # a receipted writer wait yields to the boot stop
        return
    # Keep the card's original stop at equal authority. Panic wins either way, even under a Pause.
    held = task.get("_budget_pause_hold")
    if held is None:
        if paused and stop["release"] != "owner":
            return  # Pause removed the ordinary member hold
    elif not writer_wait(task):
        release = prepared_stop_policy(held, task["id"]).get("release")
        if not release or release == "owner" and stop["release"] != "owner":
            return  # the receipt can bring the older card up to the queue's Panic
    task["_budget_pause_hold"] = stop


@contextmanager
def retry_prepared_stop(q, row, snapshot, card, latch):
    """Reconcile on a copy. Only publish the checked pair if no new stop or Pause took its place."""
    from supervisor.continuation_admission import ContinueRefusal
    from supervisor.queue_publication import mark_dirty_locked

    marker = snapshot["_continuation_prepared"]
    if pending_boot_stop(snapshot):
        if not _same_boot_stop(snapshot, latch):
            raise ContinueRefusal("continuation_identity_conflict")
    elif not _stronger_card_stop(snapshot, card, latch):
        yield
        return
    # The snapshot shares nested objects with the live row. Keep an independent copy for the comparison.
    held = deepcopy(snapshot.get("_budget_pause_hold"))
    _join_prepared_stop(snapshot, snapshot, card, latch)
    yield
    with q._queue_lock:
        if (row.get("_continuation_prepared") is not marker or row.get("_budget_pause_hold") != held
                or q.BUDGET_ROOT_FENCES.get(row["id"]) != latch):
            raise ContinueRefusal("continuation_unconfirmed")
        if snapshot.get("_budget_pause_hold") != held:
            row["_budget_pause_hold"] = snapshot["_budget_pause_hold"]
        if isinstance(marker, dict):
            marker.pop("unverified_boot_stop", None)
        mark_dirty_locked("owner_continue_held")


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
    from supervisor.workers import repo_writer_admission_closed

    updating = not extension_only and repo_writer_admission_closed().startswith("managed_update")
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
            "generation": restart._PROCESS_GENERATION, "prepared_at": utc_now_iso(), "expected_exit_code": 42,
            **({records.UPDATE_CONFIRMED: ""} if updating else {})}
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


def waits_of_door(pending: Any, transaction_id: str) -> set[str]:
    """The queued waits this very door stopped and could not name until its receiver was known to read quiz words."""
    from supervisor.events_budget import budget_hold_fact

    return {str(task.get("id")) for task in pending or () if isinstance(task, dict)
            and isinstance(wait := task.get("_owner_wait_resume"), dict)
            and wait.get("restart_transaction_id") == transaction_id
            and budget_hold_fact(task) is None and not task.get("_owner_hold")}


AWAITING_UPDATE: set[str] = set()  # waits a restore, boot's check or an update's stop marked: a tick looks for no other
UNAPPLIED_HERE: set[str] = set()  # receipts whose merge this boot found still being resolved: no word can reach them here


def awaited_update(task: dict) -> str:
    """The update receipt that a tick must still ask about this returned wait before it may start."""
    wait = task.get("_owner_wait_resume")
    return wait.get("awaits_update", "") if isinstance(wait, dict) else ""


def await_updates(rows: Any) -> None:
    """One look of a restore or a stop over its own waits, so that an ordinary tick has none to look through. The first
    tick keeps those that still owe an answer."""
    AWAITING_UPDATE.update(str(task.get("id")) for task in rows if task.get("_owner_wait_resume"))


def _update_door(look: records.RestartLook, returns: dict, marked: str, origin: str) -> dict:
    """The nearest receipt an update wrote, from the door this process received back to the one that first stopped a
    wait. An update an earlier start waited for still owes its word when its receipt is gone."""
    from ouroboros.delegate_recovery import received_restart_door

    doors = (lambda: received_restart_door(look), lambda: returns,
             lambda: marked and (look.read(marked) or {"transaction_id": marked, records.UPDATE_CONFIRMED: ""}),
             lambda: look.read(origin))
    return next((row for read in doors if records.UPDATE_CONFIRMED in (row := read())), {})


def returned_wait_allowed(root: Any, task: dict, receipt: dict) -> bool:
    """``restore_owner_wait_allowed`` by this look; a sleep an update stopped may need two proofs more.

    While a session of its own can still ask or write, every such session must be proven this attempt's and observed
    (``sleep_custody.observe_update_return``), and the update confirmed. Boot can be ahead of the finalizer, so it only
    marks the sleep with the receipt that has or owes the word; the tick's look takes the answer
    (``settle_update_waits``). No word can come while a merge is being resolved or once an update was given up: there
    the sessions alone decide. A wait for an answer or a review, and a sleep whose open sessions can write nothing
    here, ask nothing of the update. No wait returns by itself over a worker that may have ended. Where this very
    process stopped the work no boot looked at it, so its scope is still to be verified."""
    from ouroboros.delegate_recovery import _preparing_here
    from ouroboros.owner_wait import restore_owner_wait_allowed
    from ouroboros.project_admission import host_unscoped
    from ouroboros.sleep_custody import observe_update_return
    from supervisor.update_merge import assisted_checkout_active

    look = receipt.get("look")
    boot = look is None or look.boot
    wait = task["_owner_wait_resume"] = dict(task["_owner_wait_resume"])
    marked = wait.pop("awaits_update", "")  # also from a refused wait: a mark left on its row would refuse Resume too
    wait.pop("observed_runs", None)
    if task.get("_prior_terminal_unchecked"):
        return False
    observed = observe_update_return(root, task) if not boot and wait.get("reason") == "sleep" else {}
    if observed is None or not restore_owner_wait_allowed(root, task, strict=not boot, boot_look=look):
        return False
    if boot:
        door = wait.get("reason") == "sleep" and _update_door(
            look or records.RestartLook(root), receipt.get("returns") or {}, marked, wait["restart_transaction_id"])
        if door:
            wait["awaits_update"] = door["transaction_id"]
            if assisted_checkout_active():
                UNAPPLIED_HERE.add(door["transaction_id"])
        return True
    door = look.read(marked) if marked else {}
    here = _preparing_here(door)
    if observed.get("sessions") and not (here or marked in UNAPPLIED_HERE or door.get(records.UPDATE_CONFIRMED)):
        return False
    if observed:
        # A conversation's queue seed predates staging. Dispatch with the contract its starts just proved.
        contract = observed.pop("author_contract")
        if observed.get("sessions"):
            task["task_contract"] = contract
        wait["observed_runs"] = observed
    if (here and (task.get("project_id") or "_project_admission" in task or host_unscoped(task))
            and not task.get("_project_admission_restore_hold")):  # a snapshot row carries None
        task["_project_admission_restore_hold"] = {
            "reason": "project_routing_fence_lookup_failed",
            "detail": "The wait an update stopped here awaits original admission verification."}
    return True


def confirm_update_returns(root: Any, result: dict, check_return_source) -> None:
    """The boot finalizer's word: only an applied update that this very server runs lets a sleep it stopped go on beside
    its open sessions. It goes on the same receipt ``_update_door`` finds. An ordinary Restart before this boot finished
    the update leaves it on the update's own. Another running source or an attempt still open under another transaction
    refuses the word, as it refuses the outcome (``update_progress._conclude``); an attempt that could not be saved or
    bound says nothing against it."""
    seen = result.get("observed") or {}
    if check_return_source is None or result.get("finalized") is not True or seen.get("outcome") != "applied":
        return
    try:
        # Only here: after any other ending the files on disk need not be the version this process runs.
        check_return_source(seen)
        from ouroboros.delegate_recovery import _handoff_basis, received_restart_door

        with records.transition:
            look, passed = records.RestartLook(root), set()
            door = received_restart_door(look) or _handoff_basis(look)[0]
            while door and records.UPDATE_CONFIRMED not in door and door["transaction_id"] not in passed:
                passed.add(door["transaction_id"])
                door = look.carried(door, "received_from") or look.carried(door)
            row = look.read(door["transaction_id"]) if door else {}
            if row.get(records.UPDATE_CONFIRMED) == "":
                records.write(root, {**row, records.UPDATE_CONFIRMED: utc_now_iso()})
    except Exception:
        log.warning("The applied update could not be confirmed on its receipt; sleeps with open sessions need Resume",
                    exc_info=True)


def split_check_owed(task: dict) -> bool:
    """Only a confirmed exit with a wait or its saved pause may retry the drive read in this generation."""
    from supervisor.restart_retention import exact_pause_row

    return (task.get("_prior_terminal_unchecked") is True and str(task.get("id")) in AWAITING_UPDATE
            and bool(task.get("_owner_wait_resume") or exact_pause_row(task)))


def _check_ending(q, root, task, seen, stopped) -> bool:
    """The archive duty retries the drive read after exit. Return False only for a known mismatch that needs a
    hold. A saved ending belongs to assignment (or the existing terminal retry), absence to normal admission."""
    from ouroboros.install_identity import StoreForeign
    from ouroboros.task_custody import publication_fence
    from supervisor.ended_work_helpers import recover_split_ending
    from supervisor.queue_publication import mark_dirty_locked

    try:
        with publication_fence(stopped):
            ended = recover_split_ending(pathlib.Path(root), seen) is not None
    except Exception as exc:
        if return_read_gap(exc) and not isinstance(exc, StoreForeign):
            raise
        log.warning("The last worker of %s may have ended; the next start looks again", task["id"], exc_info=True)
        return False
    with q._queue_lock:
        if stopped() or task != seen or not any(row is task for row in q.PENDING):
            return True  # a Stop that took this row still needs its gate
        if not ended or isinstance(task.get("_terminalization_retry"), dict):
            task.pop("_prior_terminal_unchecked", None)
            mark_dirty_locked("split_return_checked")  # a deadline may already be due
        if ended or not awaited_update(task) or task.get("_terminalization_retry"):
            AWAITING_UPDATE.discard(task["id"])
    return True


def settle_update_waits(q: Any, *, stop_requested=None) -> None:
    """The assignment tick checks waits. Only the archive duty (with its generation's stop) checks a split drive
    that failed to answer, because publishing an ending may copy files. A conversation can return beside a resolver.

    The finalizer writes its word on the receipt before it frees the update lock. So a gate seen open and then a lock
    seen free make that word final, and none means the update was not applied: a sleep with a session open is then
    held for Resume. So is any returned wait whose last worker may have ended and cannot be cleared here
    (``_check_ending``). A store that cannot answer is asked again on the same pass's next turn."""
    if not AWAITING_UPDATE:
        return
    from ouroboros.delegate_recovery import _owner_restriction, _preparing_here, owner_restart_in_progress
    from ouroboros.server_control import panic_termination_requested
    from ouroboros.store import acquisition_budget
    from supervisor import update_merge, workers
    from supervisor.conversation_lane import resumes_on_lane
    from supervisor.queue_publication import mark_dirty_locked
    from supervisor.queue_snapshot import _RESTORING, _retain_snapshot_pending
    from supervisor.restart_retention import _latch_unseen_pause, exact_pause_row
    from supervisor.worker_chat_lane import owner_conversation_gate_open

    root = q.DRIVE_ROOT

    def stopped():
        return panic_termination_requested() or q.DRIVE_ROOT != root or (stop_requested is not None and stop_requested())

    if stopped() or owner_restart_in_progress(root):
        return  # this process starts nothing more: the next one asks under that stop's own door
    beside = bool(workers.repo_writer_admission_closed())
    if beside and not owner_conversation_gate_open() or update_merge._UPDATE_LOCK_HELD:
        return
    look = records.RestartLook(root)
    with q._queue_lock:
        if stopped():
            return
        marked = {str(task.get("id")): task for task in q.PENDING if str(task.get("id")) in AWAITING_UPDATE
                  and (awaited_update(task) or task.get("_prior_terminal_unchecked")
                       and (task.get("_owner_wait_resume") or exact_pause_row(task)))}
        if not _RESTORING:  # a restore names its rows before they are all here, a stop before they leave RUNNING
            AWAITING_UPDATE.intersection_update({*marked, *(
                task_id for task_id, meta in q.RUNNING.items() if awaited_update(meta.get("task") or {}))})
    for task_id, task in marked.items():
        try:
            with q._queue_lock:
                if stopped():
                    return
                if (task.get("_prior_terminal_unchecked") is True) != (stop_requested is not None):
                    continue
                if (beside and not resumes_on_lane(task)) or not any(row is task for row in q.PENDING):
                    continue
                seen = deepcopy(task)
            with acquisition_budget(0):
                if stop_requested is not None and _check_ending(q, root, task, seen, stopped):
                    continue
                with q._queue_lock:
                    if stopped() or task != seen or not any(row is task for row in q.PENDING):
                        continue
                    gated = seen.get("_prior_terminal_unchecked") and not exact_pause_row(seen)
                    if seen.get("_terminalization_retry") or not (gated or awaited_update(seen)):
                        AWAITING_UPDATE.discard(task_id)
                        continue
                asked = {"look": look, "returns": {"queue_ids": [task_id]}}
                door = ""
                reason = (seen.get("_owner_wait_resume") or {}).get("reason")
                if reason == "sleep" or not gated and reason in ("owner", "review"):
                    # An abort has no boot_door. Carry the unspent restriction into Resume too, even between
                    # publishing this process's owner Restart and raising its stop latch.
                    active = look.decision()
                    preparing = (_preparing_here(active) and active.get("door") == "owner_restart"
                                 and not active.get("door_applied_at"))
                    if preparing and reason != "sleep":
                        continue  # Restart selects questions and reviews itself. Leave the exact wait for its cut.
                    if preparing or _owner_restriction(look):
                        door = "owner_restart"
                if not door and not gated and (deadline := q._task_deadline_ts(seen)) and deadline <= time.time():
                    from supervisor.queue_timeouts import pending_deadline_expirable

                    if pending_deadline_expirable(seen, strict=True):
                        continue  # the archive duty may have freed it between this tick's timeout and assignment
                settled, unseen, *_ = _retain_snapshot_pending([deepcopy(seen)], [], stale=False, door=door,
                                                               strict=True, receipt=asked)
            with q._queue_lock:
                place = next((n for n, row in enumerate(q.PENDING) if row is task), None)
                if stopped() or not settled or awaited_update(settled[0]) or place is None or task != seen:
                    continue  # not answered yet, or a Stop or another control has this row now
                q.PENDING[place] = settled[0]
                if unseen:
                    _latch_unseen_pause(settled[0])
                mark_dirty_locked("update_wait_settled")
                AWAITING_UPDATE.discard(task_id)
        except Exception as exc:
            log.log(logging.DEBUG if return_read_gap(exc) else logging.WARNING,
                    "The returned wait of %s needs another check", task_id, exc_info=True)
