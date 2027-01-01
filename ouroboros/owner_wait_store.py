"""The current wait and the writes left after a grant.

Only the live stack can wait here. The supervisor retries outstanding writes
after a stack leaves. Sleep measurements run with the display projections.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Any, Callable

from ouroboros.owner_quiz import end_open_questions, matches_quiz_grant, project_wait_end, quiz_grant, wait_questions
from ouroboros.store import StoreBusy, StoreError, acquisition_budget
from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
from ouroboros.task_store import patch_document
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)


class OwnerWaitSuperseded(ValueError):
    """A compare-and-set lost: the wait row changed identity or state since its read."""


# The recovery-locator field carrying a question return the saved receipt already confirmed (#7087).
# The end announcement is a deferred card write and the receipt lives in memory only: a hold write that
# fails while the queue still retains the held successor, then a process loss before the retry, would
# otherwise erase the confirmed return. The successor's locator survives the queue snapshot, so the
# restore can replay the announcement; the grant's own CAS refuses a superseded, provisional or
# control-only row, and nothing here releases the hold.
CONFIRMED_QUESTION_RETURN = "confirmed_question_return"


def wait_at_attempt(row, task_id, attempt, parking=None, *, successor=None):
    """The live stack names the attempt. Its best-effort RUNNING copy can be
    absent, zero on first dispatch, or behind after retry, but never ahead.
    The checkpoint itself must agree exactly, including on commit readback."""
    from ouroboros.owner_wait_restart import same_native_wait

    status, recorded = row.get("status"), row.get("task_attempt", 0)
    latest = attempt if successor is None else successor
    dispatched = row.get("admitted_dispatch_attempt", 0)
    old = row.get("owner_wait", {})
    if (row.get("task_id") != task_id or not isinstance(status, str) or not status.strip()
            or status in _TRULY_TERMINAL_STATUSES or not isinstance(old, dict)
            or type(attempt) is not int or type(latest) is not int or not 1 <= attempt <= latest
            or type(recorded) is not int or not 0 <= recorded <= latest
            or type(dispatched) is not int or not 0 <= dispatched <= latest):
        raise OwnerWaitSuperseded("owner wait task ended or changed")
    wait = old if parking is None else parking
    if (not isinstance(wait.get("wait_id"), str) or not wait["wait_id"].strip()
            or type(wait.get("task_attempt")) is not int or wait["task_attempt"] != attempt):
        raise OwnerWaitSuperseded("owner wait attempt changed")
    if parking is not None and old:
        state, previous = old.get("state"), old.get("task_attempt")
        if (not isinstance(old.get("wait_id"), str) or not old["wait_id"].strip()
                or type(previous) is not int or not 0 < previous <= attempt):
            raise OwnerWaitSuperseded("invalid or newer owner wait")
        # As in recorded_park, an earlier attempt's wait is spent even if
        # consume_recovery could not mark it resumed. A native restart keeps its attempt.
        same = state == "waiting" and same_native_wait(parking, old)
        spent = state in ("resumed", "retained") or (state == "waiting" and previous < attempt and old.get("source_ref"))
        if not (same or spent and old["wait_id"] != parking["wait_id"]):
            raise OwnerWaitSuperseded("another checkpoint owns this wait")
    return old


def _still_waiting(quizzes, wait):
    return isinstance(quizzes, dict) and any(
        isinstance(block := quizzes.get(qid), dict) and block.get("state") == "open" and block.get("wait_for_answer")
        for qid in wait_questions(wait))


def set_owner_wait(root: Any, task_id: str, wait: Any,
                   expected_wait_id: str | None = None, *, expected_state: str | None = None,
                   expected_attempt: int | None = None, received_grant=None, successor_attempt=None) -> dict:
    """Update the existing continuation projection, preserving siblings.

    A callable ``wait`` derives the new row from the CURRENT one inside this same write: a
    transition (``resumed``) never drops what another writer recorded on that wait meanwhile."""
    from ouroboros.task_results import (
        require_writable_task_result_schema,
        stamp_task_result_schema,
    )

    written: dict = {}

    def update(current: dict) -> dict:
        require_writable_task_result_schema(current)
        old = current.get("owner_wait") or {}
        if expected_attempt is not None:
            park = wait if isinstance(wait, dict) and wait.get("state") == "waiting" else None
            old = wait_at_attempt(current, task_id, expected_attempt, park, successor=successor_attempt)
        elif not current.get("status") or current.get("task_id") != task_id:
            raise ValueError("owner wait requires its lifecycle owner's task result")
        elif current.get("status") in _TRULY_TERMINAL_STATUSES:
            raise ValueError("a terminal task cannot continue owner waiting")
        if expected_wait_id is not None and old.get("wait_id") != expected_wait_id:
            raise OwnerWaitSuperseded("owner wait identity changed")
        if expected_state is not None and old.get("state") != expected_state:
            raise OwnerWaitSuperseded("owner wait state changed")
        written.clear()
        written.update(wait(dict(old)) if callable(wait) else wait)
        quizzes = current.get("owner_quiz")
        if received_grant:
            if (not isinstance(quizzes, dict) or not matches_quiz_grant(old, received_grant)
                    or not project_wait_end(quizzes, written, received_grant)):
                raise OwnerWaitSuperseded("no outstanding wait for this receipt")
        elif isinstance(quizzes, dict):
            if old.get("wait_id") != written.get("wait_id"):
                project_wait_end(quizzes, old)  # preserve an unannounced end across a second park
            elif (old.get("state") == "waiting" and written.get("state") == "resumed"
                  and not str(written.get("resume_reason") or "").startswith("control:")
                  and _still_waiting(quizzes, written)):
                written["wait_ended_at"] = utc_now_iso()
                if written.get("resume_reason") == "recovered_after_stop":
                    project_wait_end(quizzes, written)
        return stamp_task_result_schema({**current, "owner_wait": dict(written)})

    patch_document(root, task_id, update)
    return dict(written)


def hard_wait_control(ctx) -> str:
    """Wrap up needs the return path. Only an immediate stop or a hard bound can abandon it."""
    from ouroboros.budget_pause import _HOLD_ENDING_CONTROLS
    from ouroboros.cancel_intents import immediate_stop_pending
    from ouroboros.model_wait import current_model_wait

    with acquisition_budget(0):
        control = current_model_wait() or getattr(ctx, "model_wait_context", None)
        if control is not None:
            reason = control.control_reason()
            return reason if reason in _HOLD_ENDING_CONTROLS or reason == "task_ended" else ""
        root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
        try:
            return "cancelled" if immediate_stop_pending(root, ctx.task_id) else ""
        except StoreBusy as exc:
            if exc.reason != "contention":
                raise
            return ""


def wait_for_store(ctx, operation, *, reconcile=None):
    """One pure read or direct wait transition. No event, admission or delivery in this loop.

    After an uncertain commit retry only the readback until it proves the outcome.
    """
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.evidence_packs import evidence_read_contended
    from ouroboros.model_wait import ModelWaitInterrupted

    uncertain = False
    while True:
        try:
            with acquisition_budget(0):
                if uncertain:
                    if confirmed := reconcile():
                        return confirmed
                    uncertain = False
                return operation()
        except (StoreBusy, OSError, ValueError) as exc:
            if not evidence_read_contended(exc) or reconcile and not isinstance(exc, StoreBusy):
                raise
            if reconcile and getattr(exc, "rollback_confirmed", None) is False:
                uncertain = True
            if stop := hard_wait_control(ctx):
                raise ModelWaitInterrupted(stop) from exc
        time.sleep(ACQUISITION_SLICE_SEC)


def current_wait(root, task_id, attempt, parking=None):
    row = load_task_result(root, task_id, strict=True) or {}
    return wait_at_attempt(row, task_id, attempt, parking)


def correct_wake_reason(root, task_id, wait_id, attempt, previous, reason):
    """Only a still-current grant can acquire its later cause. A duplicate changes nothing."""
    def correct(row):
        if str(row.get("resume_reason") or "") != previous:
            raise OwnerWaitSuperseded("the grant already has another reason")
        return {**row, "resume_reason": reason}

    try:
        set_owner_wait(root, task_id, correct, wait_id, expected_state="resumed", expected_attempt=attempt)
    except OwnerWaitSuperseded:
        return False
    return True


@acquisition_budget(0)
def correct_grant(ctx, identity, previous, cause, out_q):
    """Refresh the queue mirror even on success. Only contention owes the server a write."""
    try:
        recorded = correct_wake_reason(ctx.budget_drive_root or ctx.drive_root, ctx.task_id,
                                       identity["wait_id"], identity["task_attempt"], previous, cause)
        if not recorded:
            return
    except (StoreError, ValueError, OSError) as exc:
        if not isinstance(exc, StoreBusy) or exc.reason != "contention":
            log.warning("Wake correction failed for %s", ctx.task_id, exc_info=True)
            return
        recorded = False
    try:
        out_q.put({**identity, "phase": "refresh", "previous": previous, "resume_reason": cause, "recorded": recorded})
    except (OSError, EOFError, ValueError):
        log.warning("Wake correction delivery unconfirmed for %s", ctx.task_id, exc_info=True)


def confirm_question_return(ctx, checkpoint, cause, token=None, worker=None):
    """A lent conversation can still lose to Stop. Only its returning author confirms the grant."""
    if not checkpoint.get("quiz_id"):
        return
    if (pending := getattr(ctx, "_on_reacquire", None)) is not None:
        pending.append(lambda: confirm_question_return(ctx, checkpoint, cause, token, worker))
        return
    receipt = quiz_grant(checkpoint, token)
    if cause == "control:owner_pause":
        ctx._received_owner_grant = {**receipt, "paused": True}
    if cause.startswith("control:"):
        return
    if token:
        ctx._received_owner_grant = receipt
    if worker:
        out_q, identity = worker
        try:
            out_q.put({**identity, "phase": "accepted", "resume_grant_id": token})
        except (OSError, EOFError, ValueError):
            log.warning("Wait receipt unconfirmed for %s", ctx.task_id, exc_info=True)
    elif ended := checkpoint.get("wait_ended_at"):
        announce_wait_ended(ctx.budget_drive_root or ctx.drive_root, ctx.task_id, checkpoint["quiz_id"],
                            int(getattr(ctx, "current_chat_id", 0) or 0), ended_at=ended,
                            quiz_ids=checkpoint.get("quiz_ids"), receipt=receipt if token else None, direct=True)


def recover_question_grant(root, task_id, attempt, row, state, *, verified):
    """Use the server's existing freeze read. A saved receipt precedes even an answer
    during the hold. A matching pre-park save only names what the successor may settle."""
    working, receipt = state["working"], state.get("received_owner_grant")
    wait_id = working.get("question_wait_id") if working.get("boundary") == "post_batch" else None
    wait, ids, batch = row.get("owner_wait") or {}, working.get("quiz_ids"), None
    if (wait_id and isinstance(wait, dict) and wait.get("wait_id") != wait_id
            and isinstance(ids, list) and ids and all(isinstance(qid, str) and qid for qid in ids)):
        batch = {"wait_id": wait_id, "task_attempt": attempt, "quiz_ids": ids}
    try:
        wait = wait_at_attempt(row, task_id, attempt, batch)
    except OwnerWaitSuperseded:
        return {}
    quizzes = row.get("owner_quiz")
    carried = {}
    if (verified and wait.get("source_ref") and matches_quiz_grant(wait, receipt)
            and wait.get("task_attempt") == attempt and _still_waiting(quizzes, wait)):
        announce_wait_ended(root, task_id, wait["quiz_id"], row.get("chat_id") or 0,
                            ended_at=wait["wait_ended_at"], receipt=receipt, quiz_ids=wait.get("quiz_ids"))
        # #7087: carry the confirmed return on the locator so a restore replays it when the card write
        # above failed to land (a failed hold write and a process loss before the retry). Only the
        # confirmed branch carries: a provisional, superseded or control-only receipt never reaches it.
        carried[CONFIRMED_QUESTION_RETURN] = {
            "quiz_id": wait["quiz_id"], "chat_id": row.get("chat_id") or 0, "ended_at": wait["wait_ended_at"],
            "receipt": quiz_grant(wait, wait.get("resume_grant_id")), "quiz_ids": list(wait.get("quiz_ids") or ())}
    elif wait_id and wait_id == wait.get("wait_id") and wait.get("source_ref") and _still_waiting(quizzes, wait):
        address = quiz_grant(wait, wait.get("resume_grant_id"))
        if matches_quiz_grant(wait, address):
            return {"interrupted_question": address}
    if batch and _still_waiting(quizzes, batch):
        if wait and wait["task_attempt"] < attempt and "previous_wait_id" not in working:
            batch["earlier_attempt"] = wait["task_attempt"]
        elif wait.get("wait_id") != working.get("previous_wait_id"):
            return carried
        return {**carried, "interrupted_question": {**batch, "previous_wait_id": wait.get("wait_id")}}
    return carried


def _project_unparked_batch(ctx, row, batch, ended, stamp, *, consuming=False):
    """The preceding wait must still be in place, both on entry and at exact Resume."""
    from ouroboros.budget_pause import LIVE_PAUSE_STATES
    from ouroboros.owner_pause import fence_closed

    attempt = batch["task_attempt"]
    previous = wait_at_attempt(row, ctx.task_id, attempt, batch, successor=ctx.task_attempt)
    if (type(ctx.task_attempt) is not int or ctx.task_attempt <= attempt
            or previous.get("wait_id") != batch["previous_wait_id"]
            or previous and previous["task_attempt"] != batch.get("earlier_attempt", attempt)
            or row.get("status") == "cancel_requested"
            or (row.get("budget_pause") or {}).get("state") in LIVE_PAUSE_STATES):
        raise OwnerWaitSuperseded("the interrupted batch no longer owns the return")
    ended.clear()
    if not consuming and fence_closed(row.get("owner_pause") or {}):
        return {**batch, "paused": True, "pause_attempt": ctx.task_attempt}
    ended.update(dict.fromkeys(end_open_questions(row.get("owner_quiz") or {}, batch["quiz_ids"], stamp), stamp))


def end_unparked_questions(ctx, root, batch):
    """End the verified batch on entry, or carry it into the successor's Pause without a grant."""
    from ouroboros.cancel_intents import has_active_intent
    from ouroboros.task_results import require_writable_task_result_schema, stamp_task_result_schema

    task, stamp, ended, pending = ctx.task_id, utc_now_iso(), {}, None

    def update(row):
        nonlocal pending
        require_writable_task_result_schema(row)
        pending = _project_unparked_batch(ctx, row, batch, ended, stamp)
        return stamp_task_result_schema(row) if ended else None

    def settle():
        if has_active_intent(root, task, strict=True) or hard_wait_control(ctx):
            raise OwnerWaitSuperseded("the returning task stopped")
        return patch_document(root, task, update)

    def settled():
        quizzes = (load_task_result(root, task, strict=True) or {}).get("owner_quiz") or {}
        return any((quizzes.get(qid) or {}).get("wait_ended_at") == stamp for qid in ended)

    with contextlib.suppress(OwnerWaitSuperseded):
        wait_for_store(ctx, settle, reconcile=settled)
        notify_return(ctx, ended)
        return pending


def _paused_question_matches(receipt, wait, pause, fence):
    """An intervening warm park replaces the question's wait and names it.
    Shutdown may then retain that park under an exact pause."""
    if not fence and pause.get("reason") != "owner":
        return False
    retained = pause.get("retained_owner_wait_id") if not fence else None
    if fence or retained:
        warm = wait.get("owner_pause") or {}
        return (warm.get("quiz_wait_id") == receipt["wait_id"]
                and warm.get("fence_id") == (fence["fence_id"] if fence else pause.get("owner_fence_id"))
                and wait.get("state") == ("retained" if retained else "resumed")
                and (not retained or wait.get("wait_id") == retained))
    return (wait.get("state") == "resumed" and wait.get("wait_id") == receipt["wait_id"]
            and wait.get("resume_grant_id") == receipt.get("resume_grant_id"))


def settle_pause_questions(ctx, row, ended, fence=None):
    """Project the receiving stack's evidence inside the exact grant or warm fence consumption."""
    receipt = getattr(ctx, "_received_owner_grant", None)
    ended.clear()
    if not receipt:
        return row
    pause = row.get("budget_pause") or {}
    try:
        if "previous_wait_id" in receipt:
            if (not receipt.get("paused") or receipt.get("pause_attempt") != ctx.task_attempt
                    or row.get("status") == "cancel_requested"):
                return row
            # A warm or retained park names this batch itself. A cold Pause has
            # no such park: recheck its predecessor, but never stamp that wait.
            if not fence and not pause.get("retained_owner_wait_id"):
                if pause.get("reason") == "owner":
                    _project_unparked_batch(ctx, row, receipt, ended, utc_now_iso(), consuming=True)
                return row
        wait = wait_at_attempt(row, ctx.task_id, ctx.task_attempt or 1)
    except OwnerWaitSuperseded:
        return row
    if matches_quiz_grant(wait, receipt):
        ids, stamp = wait_questions(wait), wait["wait_ended_at"]
    elif receipt.get("paused") and _paused_question_matches(receipt, wait, pause, fence):
        ids, stamp = receipt["quiz_ids"], utc_now_iso()
    else:
        return row
    ended.update(dict.fromkeys(end_open_questions(row.get("owner_quiz") or {}, ids, stamp), stamp))
    if ended and wait.get("quiz_id"):
        row["owner_wait"] = {**wait, "wait_ended_at": stamp}
    return row


@contextlib.contextmanager
def pause_publication(ctx):
    """Commit an earlier return with the pause. A Pause wake still needs Resume."""
    receipt = getattr(ctx, "_received_owner_grant", None)
    if not receipt or receipt.get("paused"):
        yield {}
        return
    ended = {}
    yield {"row_update": lambda row: settle_pause_questions(ctx, row, ended)}
    notify_return(ctx, ended)


# Small, addressed writes held by the server, independent of worker/process custody.
# The caller owns an idempotent CAS. Never retain a task, stack, message or source here.
_pending: dict[tuple, tuple[Callable, bool]] = {}
_retrying: set[tuple] = set()  # taken out of ``_pending`` by a retry that has not finished them
_lock = threading.Lock()


def defer_wait_write(key, write):
    with _lock:
        _pending[key] = (write, False)


def after_grant(key, write, *, failed_before=False):
    """One try off Q. A failed put owes a rollback even after a single storage
    fault. A second fault is reported and retired. Contention spends no retry."""
    try:
        with acquisition_budget(0):
            write()
    except OwnerWaitSuperseded:
        return
    except (OSError, ValueError, StoreError) as exc:
        if not (isinstance(exc, StoreBusy) and exc.reason == "contention"):
            log.warning("Wait update %s failed", key, exc_info=True)
            if key[0] != "rollback" or failed_before:
                return
            failed_before = True
        with _lock:
            # A newer observation can arrive while the old callback is outside the lock.
            _pending.setdefault(key, (write, failed_before))


def sleep_measurements_pending():
    with _lock:
        return any(key[0] == "sleep" for key in _pending)


def rollback_owed():
    """Whether a refused grant still stands in the store: its rollback is kept for a retry, or a retry is writing it.
    Memory only. The other writes kept here take back no grant, so an update does not wait for them."""
    with _lock:
        return any(key[0] == "rollback" for key in (*_pending, *_retrying))


def retry_wait_writes(*, measurements=False):
    """Keep the tree receipt's file lock off assignment and the worker-event loop."""
    with _lock:
        batch = [(key, _pending.pop(key)) for key in tuple(_pending) if (key[0] == "sleep") == measurements]
        _retrying.update(key for key, _ in batch)
    try:
        for key, (write, failed_before) in batch:
            after_grant(key, write, failed_before=failed_before)
            with _lock:
                _retrying.discard(key)  # written, retired or back in ``_pending``
    finally:
        with _lock:
            _retrying.difference_update(key for key, _ in batch)


def notify_return(ctx, ended, *, task_id=None):
    """After commit, route a saved return through the host that owns the live cards."""
    if not ended:
        return
    task_id = task_id or ctx.task_id
    chat_id = getattr(ctx, "current_chat_id", None) or 0
    try:
        if (events := getattr(ctx, "event_queue", None)) is not None:
            events.put({"type": "send_quiz_state", "task_id": task_id, "state": "open",
                        "chat_id": chat_id, "wait_ends": ended})
        else:
            root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
            broadcast_wait_ends(root, task_id, chat_id, ended)
    except Exception:
        log.warning("Wait end event unconfirmed for %s", task_id, exc_info=True)


def broadcast_wait_ends(root, task_id, chat_id, ended):
    """A late notification cannot reopen a settled question. Retry only a busy read."""
    from ouroboros.owner_quiz import quiz_states
    from ouroboros.presence_owner_contact import private_main_contact
    from supervisor.message_bus import get_bridge

    def broadcast():
        quizzes = quiz_states(root, task_id, strict=True)
        for qid, stamp in ended.items():
            block = quizzes.get(qid) or {}
            if not stamp or block.get("state") != "open" or block.get("wait_for_answer") or block.get("wait_ended_at") != stamp:
                continue
            target = block.get("publication_chat_id", 1 if private_main_contact(block, task_id) else block.get("chat_id", chat_id))
            try:
                get_bridge().send_quiz_state(qid, task_id, "open", chat_id=int(target), wait_for_answer=False)
            except Exception:
                log.warning("Wait end broadcast unconfirmed for quiz %s", qid, exc_info=True)

    after_grant(("notify", root, task_id, tuple(ended)), broadcast)


def announce_wait_ended(root: Any, task_id: str, quiz_id: str, chat_id: int, *, ended_at: str = "",
                        receipt=None, quiz_ids=None, direct=False) -> None:
    """A receipt under Q queues the card write. A busy read after it retries the read alone."""
    if not quiz_id or quiz_id.startswith("peer-question:"):
        return
    from ouroboros.owner_quiz import delivered_wait, mark_wait_ended

    grant_id = (receipt or {}).get("resume_grant_id")
    ended, uncertain = ended_at or utc_now_iso(), False
    ids = tuple(quiz_ids or (quiz_id,))

    def announce():
        nonlocal uncertain
        retrying = False
        try:
            marked = mark_wait_ended(root, task_id, quiz_id, ended_at=ended, grant_id=grant_id, quiz_ids=ids)
        except StoreBusy as exc:
            retrying = exc.reason == "contention"
            uncertain |= getattr(exc, "rollback_confirmed", None) is False
            raise
        finally:
            if grant_id and not retrying:
                delivered_wait(grant_id, None)
        if marked or uncertain or ended_at:
            broadcast_wait_ends(root, task_id, chat_id, dict.fromkeys(ids, ended))

    key = ("card", root, task_id, quiz_id, grant_id)
    if grant_id:
        delivered_wait(grant_id, receipt)
    if grant_id and not direct:
        defer_wait_write(key, announce)
    else:
        after_grant(key, announce)
