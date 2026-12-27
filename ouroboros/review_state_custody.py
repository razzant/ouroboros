"""Review custody: in-flight invocations, a Continue's explicit selection and attempt-history hygiene.

The review_state facade re-exports the invocation checkpoint, paid stamp at dispatch and earlier-round settlement.
This leaf owns roster custody predicates and the eviction and payload-stripping rules for bounded history.

The active continuation custody is owned here and imported from here: who still holds a continued wave's operations,
the owed duty a Continue's explicit selection records before its choice, the unsent choices closed once their holder
ended, and the loan that keeps another task's retained source drive from retirement (``source_lending_hold``; one read
for a planning pass over many drives: ``source_loan_probe``), which also holds a drive a private copy's source lies in.
Attach-only collection reads a bound run here too: from its own engine, or a Plan seat's kept final (``observe_bound_run``).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import pathlib
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # annotation-only names; lazy under future annotations, never imported at runtime
    from ouroboros.review_state_model import AdvisoryReviewState
    from ouroboros.review_state_records import CommitAttemptRecord

log = logging.getLogger(__name__)


def _rs():
    """The parent review-state module, read at call time.

    The review-state members stay monkeypatch-addressable at their historical
    ``ouroboros.review_state`` bindings (tests rebind them there), so this leaf
    resolves every such cross-reference through the module at each call instead
    of freezing whatever object a from-import saw at import time.
    """
    from ouroboros import review_state

    return review_state


_ACTIVE_REVIEW_OPERATION_STATES = frozenset({"in_flight", "custody_lost"})
# A row that names its operation and whose state says that operation settled: a collector projects ``late_settled``
# only when no invocation is pending (``review_custody.finalize_review_actor``) and the start checkpoint never binds a
# settled row, so a start token such a row still carries is a lease nobody released, never custody (#2710). An
# outcome merged without an operation (``review_change_custody._merge_seat``) proves nothing: its row keeps the token.
_CLOSED_OPERATION_STATES = frozenset({"settled", "late_settled"})
# How long a seat launch waits for the shared review-state lock before binding its start token
# (``checkpoint_pending_review_invocation``). That binding is bookkeeping before a paid start, so
# other writers of the file are waited out instead of refusing the seat. A transport bound, not a
# judgment: longer than the lock's 90 s stale-holder horizon (``acquire_review_state_lock``), so a
# lock left by a dead writer is reclaimed inside the wait; only a live writer wedged mid-write
# outlasts it, and that refusal carries the lock facts.
SEAT_LAUNCH_LOCK_WAIT_SEC = 120.0


class ReservedReviewSlotRefused(ValueError):
    """The reserved commit-review row cannot take this start token: the attempt or row is missing,
    closed, or bound to another operation or token. The seat's own reason, never a busy lock."""


def _attempt_review_roster_rows(item: "CommitAttemptRecord") -> List[Dict[str, Any]]:
    """Return mutable row objects from both existing commit-review surfaces."""
    rows = [row for row in (item.triad_raw_results or []) if isinstance(row, dict)]
    scope = item.scope_raw_result
    if not isinstance(scope, dict) or not scope:
        return rows
    raw_results = scope.get("raw_results")
    if isinstance(raw_results, list):
        rows.extend(row for row in raw_results if isinstance(row, dict))
    elif "raw_results" not in scope:
        # Historical single-scope rows used the wrapper itself as the actor.
        rows.append(scope)
    return rows


def _start_token_open(row: Dict[str, Any]) -> bool:
    """Whether the row's start token still holds custody: it is there and the row's own named operation has not
    settled (``_CLOSED_OPERATION_STATES``). Every reading of a row's token goes through here."""
    return bool(str(row.get("pending_invocation_id") or "").strip()) and not (
        str(row.get("operation_id") or "").strip() and str(row.get("operation_state") or "") in _CLOSED_OPERATION_STATES)


def _review_roster_row_is_pending(row: Dict[str, Any]) -> bool:
    """A seat still owed: its start token holds (``_start_token_open``), its own late flag is up, or its operation is
    in flight or lost."""
    return bool(
        _start_token_open(row)
        or row.get("late_result_pending")
        or str(row.get("operation_state") or "") in _ACTIVE_REVIEW_OPERATION_STATES
    )


def _attempt_has_active_review_custody(item: "CommitAttemptRecord") -> bool:
    """One SSOT for overlap, startup, eviction, and payload compaction. Pure and in memory: it runs under the
    state lock on every save (the ledger's exact repair runs outside it, ``review_change_custody``)."""
    if str(getattr(item, "status", "") or "") == "reviewing" or bool(
        getattr(item, "late_result_pending", False)
    ):
        return True
    # A terminal lifecycle projection can still race a live delegated/API row;
    # preserve that exact roster. A synthetic malformed-container
    # ``custody_lost`` row on a historical terminal attempt is forensic damage,
    # not reopened physical work, so it does not make the old attempt active;
    # neither does a settled row's leftover start token.
    return any(
        _start_token_open(row)
        or str(row.get("operation_state") or "") == "in_flight"
        for row in _attempt_review_roster_rows(item)
    )


def _stop_read_hold(item: "CommitAttemptRecord") -> bool:
    """A whole wave held only because its stopped seat still owes its run's words (#3813)."""
    from ouroboros.review_pause import _owes_stop_read

    if not item.late_result_pending:
        return False
    roster = _attempt_review_roster_rows(item)
    return _owes_stop_read(roster) and not any(map(_review_roster_row_is_pending, roster))


def keep_commit_stop_read(item: "CommitAttemptRecord", previous: Optional["CommitAttemptRecord"]) -> None:
    """Keep the saved roster discoverable until the separate late duty has both its pin and its own record."""
    from ouroboros.review_pause import _owes_stop_read

    if item.status != "reviewing" and not getattr(previous, "owed_roster_publication", False):
        item.late_result_pending |= _owes_stop_read(_attempt_review_roster_rows(item))


def _stop_read_held(item: "CommitAttemptRecord") -> bool:
    """``_stop_read_hold`` while no duty owes that read with its roster pinned (``owed_roster_publication``): its hold
    stands through a merge, an exact repair and its owner's death, findable by the derived pass."""
    return _stop_read_hold(item) and not getattr(item, "owed_roster_publication", False)


def _end_stop_read_hold(item: "CommitAttemptRecord") -> bool:
    """Under its state lock, once a duty owing the stop's read is written with this row pinned, that hold ends (the
    roster is then the pin's); a row with a seat still pending keeps it. ``True``: ended, to be saved."""
    if not (getattr(item, "owed_roster_publication", False) and _stop_read_hold(item)):
        return False
    item.late_result_pending = False
    return True


def commit_stop_checkpoints(root: Any, attempt: Any, record: Dict[str, Any], result: Dict[str, Any]) -> None:
    """Show at this commit review's exact seats the stopped output a later read saved for them
    (``review_seat_outcome.keep_stopped_output``), without collecting from the engine. This optional evidence cannot
    hide the verdict or the frozen test exhibit."""
    from ouroboros.review_seat_outcome import read_stopped_output

    try:
        addressed = {(row.get("seat_id"), row.get("operation_id")) for row in record.get("rows") or ()
                     if isinstance(row, dict) and row.get("operation_id")}
        for row in _attempt_review_roster_rows(attempt) if addressed and attempt else ():
            binding = row.get("recovery_binding") or {}
            seat = (binding.get("slot_id"), binding.get("operation_id"))
            if (seat not in addressed or binding.get("task_id") != attempt.task_id or row.get("operation_id") != seat[1]
                    or ((row.get("usage") or {}).get("partial_output") or {}).get("retry") != "transient"):
                continue
            try:
                saved = read_stopped_output(root, binding)
            except (OSError, TypeError, ValueError):
                continue  # The existing duty and the recorded stop remain.
            if saved is not None:
                result.setdefault("stopped_outputs", []).append({"seat_id": seat[0], "operation_id": seat[1], **saved})
    except (AttributeError, OSError, TypeError, ValueError):
        log.debug("Saved stop evidence could not be projected", exc_info=True)


def counted_roster_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The seats whose answers count for the verdict: every row but an additional adviser's."""
    return [row for row in rows if not (row.get("additional") or (row.get("review_plan") or {}).get("additional"))]


def attempt_counted_seats_closed(item: "CommitAttemptRecord") -> bool:
    """Whether every counted seat of this attempt reached its outcome, whatever an additional seat still does: the
    row left ``reviewing`` and no counted seat is pending or holds a start token. An adviser's physical custody stays
    ``_attempt_has_active_review_custody``'s separate fact and never decides the counted outcome."""
    from ouroboros.review_custody import _row_is_pending
    from ouroboros.review_ledger import counted_pending

    rows = _attempt_review_roster_rows(item)
    counted = counted_roster_rows(rows)
    return bool(counted) and item.status != "reviewing" and not counted_pending(rows) and not any(
        _row_is_pending(row) or _start_token_open(row) for row in counted)


def _row_operation(row: Dict[str, Any]) -> tuple:
    return str(row.get("slot_id") or row.get("slot") or ""), str(row.get("operation_id") or "")


def _open(row: Dict[str, Any]) -> bool:
    return _review_roster_row_is_pending(row) or str(row.get("operation_state") or "") == "pending_dispatch"


def _non_send(row: Dict[str, Any]) -> bool:
    """A definite non-send (``not_dispatched``): no outcome, so a later send of that same operation may follow it."""
    return "not_dispatched" in (str(row.get("status") or ""), str(row.get("operation_state") or ""))


def late_write_outlived(existing: "CommitAttemptRecord | None", triad: Any, scope: Any,
                        settled_operations: Any = None) -> bool:
    """Whether a ``reviewing/late_wait`` write by a call still holding its pending snapshot adds nothing to its row,
    because a collector already closed that row's counted seats (#2587): every row it names is one the row holds
    under the same operation, settled or still running (an additional adviser). Written, it would reopen the
    settled phase or open a second row that never expires. A row compacted out of the recent history keeps no rows:
    the ``(slot, operation)`` pairs its bound settled record confirms closed stand for them (read outside the lock,
    ``review_change_custody.late_write_check``). A new operation, a row naming none, a definite non-send or a row not
    positively closed is written as before."""
    from types import SimpleNamespace

    if existing is not None and existing.raw_stripped and settled_operations is not None and existing.status != "reviewing":
        known = set(settled_operations)
    elif existing is not None and attempt_counted_seats_closed(existing):
        known = {_row_operation(row) for row in _attempt_review_roster_rows(existing) if not _non_send(row)}
    else:
        return False
    rows = _attempt_review_roster_rows(SimpleNamespace(triad_raw_results=triad or [], scope_raw_result=scope or {}))
    return bool(rows) and all(_row_operation(row)[1] and _row_operation(row) in known for row in rows)


def settled_row_outlives(old: Dict[str, Any], row: Dict[str, Any]) -> bool:
    """A seat's own outcome keeps its row against a late snapshot of the SAME operation still open (#2587): that
    writer read the seat before its collector settled it. A reopened seat names a new operation, and a definite
    non-send is no outcome, so a later send of its operation is written."""
    return (bool(_row_operation(row)[1]) and _row_operation(row) == _row_operation(old) and _open(row)
            and not _open(old) and not _non_send(old))


def checkpoint_pending_review_invocation(
    drive_root: pathlib.Path,
    *,
    repo_key: str,
    tool_name: str,
    task_id: str,
    attempt: int,
    review_retry_key: str,
    surface: str,
    slot_id: str,
    operation_id: str,
    invocation_id: str,
) -> None:
    """Bind the token to one exact reserved slot, never rewriting another seat or any verdict.

    A paid worker may outlive its logical review action. Before payment only a fresh,
    credit-bearing START of this process's live reservation can bind: the checkpoint
    does not charge a wave or authorize transport. Busy state locks are waited out.
    """
    expected = {
        "review_retry_key": str(review_retry_key or ""),
        "surface": str(surface or ""),
        "slot_id": str(slot_id or ""),
        "operation_id": str(operation_id or ""),
        "invocation_id": str(invocation_id or ""),
    }
    if not all(expected.values()):
        raise ReservedReviewSlotRefused("pending review invocation checkpoint is incomplete")
    if expected["surface"] not in {"multi_model_review", "scope_review"}:
        raise ReservedReviewSlotRefused(f"unsupported commit-review surface {surface!r}")

    credit_root = ""

    def _mutate(state: AdvisoryReviewState):
        current = state.latest_attempt_for(
            repo_key=repo_key,
            tool_name=tool_name,
            task_id=task_id,
            attempt=int(attempt or 0),
        )
        if current is None or current.review_retry_key != expected["review_retry_key"]:
            raise ReservedReviewSlotRefused("reserved commit-review attempt is unavailable")
        if expected["surface"] == "multi_model_review":
            rows = current.triad_raw_results
        else:
            wrapper = current.scope_raw_result
            rows = wrapper.get("raw_results") if isinstance(wrapper, dict) else None
        if not isinstance(rows, list):
            raise ReservedReviewSlotRefused("reserved commit-review roster is unavailable")
        matches = [
            row for row in rows
            if isinstance(row, dict)
            and str(row.get("slot_id") or row.get("slot") or "") == expected["slot_id"]
        ]
        if len(matches) != 1:
            raise ReservedReviewSlotRefused("reserved commit-review slot identity is ambiguous")
        row = matches[0]
        if str(row.get("operation_id") or "") != expected["operation_id"]:
            raise ReservedReviewSlotRefused("reserved commit-review operation identity changed")
        row_state = str(row.get("operation_state") or "")
        wait_only = row_state == "pending_dispatch" and _left_before_launch_still_sends(expected["operation_id"])
        if row_state != "in_flight" and not wait_only:
            raise ReservedReviewSlotRefused("reserved commit-review operation is not in flight")
        prior = str(row.get("pending_invocation_id") or "")
        if prior and prior != expected["invocation_id"]:
            raise ReservedReviewSlotRefused("reserved commit-review invocation identity changed")
        if not current.paid:
            live = current.status == "reviewing" or (wait_only and current.late_result_pending)
            if not live or current.review_owner_pid != os.getpid():
                raise ReservedReviewSlotRefused("reserved commit-review attempt is unavailable")
            if not credit_root or credit_root != current.root_task_id:
                return _rs().ReviewStateMutation(False, changed=False)
            row["prepaid_credit_checkpoint"] = expected["invocation_id"]
        row["operation_state"] = "in_flight"  # an exact wait-only departure never fenced the first launch
        row["pending_invocation_id"] = expected["invocation_id"]
        row["late_result_pending"] = True
        current.late_result_pending = True
        current.updated_ts = _rs()._utc_now()

    update = functools.partial(_rs().update_state, pathlib.Path(drive_root), _mutate,
                               lock_timeout_sec=SEAT_LAUNCH_LOCK_WAIT_SEC)
    if update() is False:
        from ouroboros.review_session_custody import fresh_credit_checkpoint_root

        # Resolve the raw START outside the review-state lock; recheck the slot on write.
        credit_root = fresh_credit_checkpoint_root(task_id, expected)
        if not credit_root or update() is False:
            raise ReservedReviewSlotRefused("reserved commit-review attempt is unavailable")


def mark_review_attempt_paid(
    drive_root: pathlib.Path, *, repo_key: str, tool_name: str, task_id: str, attempt: int, review_retry_key: str,
) -> None:
    """Merge the write-ahead paid fact onto one reserved attempt row at its wave's first physical send.

    The reservation already wrote the roster and its owner before any worker started; this narrow locked
    patch adds only ``paid``, never a status, roster or late-result change, so a first send after its
    author left still stamps the wave's own row. A missing row or another round refuses the send.
    """
    from ouroboros.physical_attempt_context import check_review_stamp_control
    from ouroboros.review_owner_custody import stamp_paid_review_owner

    def _mutate(state: AdvisoryReviewState) -> Any:
        current = state.latest_attempt_for(repo_key=repo_key, tool_name=tool_name, task_id=task_id,
                                           attempt=int(attempt or 0))
        if current is None or current.review_retry_key != str(review_retry_key or ""):
            raise ReservedReviewSlotRefused("reserved review attempt is unavailable for its paid dispatch")
        if current.paid:
            return _rs().ReviewStateMutation(None, changed=False)
        check_review_stamp_control()  # After locking and loading the exact wave; before mutating it.
        current.paid = True
        stamp_paid_review_owner(current, paid=True)
        current.updated_ts = _rs()._utc_now()

    _rs().update_state(pathlib.Path(drive_root), _mutate, lock_timeout_sec=SEAT_LAUNCH_LOCK_WAIT_SEC)


def settle_completed_round(
    usage_ctx: Any, drive_root: pathlib.Path, *, repo_key: str, tool_name: str, task_id: str, review_retry_key: str,
    exclude_attempt: int = 0, select_round=None,
) -> "CommitAttemptRecord | None":
    """A usable counted verdict is collectible even while an adviser runs; usable advice requires a closed wave.

    A new attempt needs every seat of the earlier wave closed. Retire just those process-local replays, never the
    live workers or no-resend marks. A strict admission selector may pass over newer proved non-sends; the exact
    operations it passed are also eligible for retirement. Empty reservations are not waves; repair stale lifecycle
    projections before deciding. Unknown evidence fails strict admission, with no custody lock spanning the reads.
    """
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK, _NO_RESEND, _row_is_pending
    from ouroboros.review_ledger import STATE_SETTLED, VERDICT_FAIL, VERDICT_PASS, counted_pending, ledger_root, load_record, reusable_outcome
    from ouroboros.review_state_model import attempt_sent_nothing
    from ouroboros.tools.review_change_custody import repair_settled_attempt

    try:
        state = (_rs()._load_state_unlocked(pathlib.Path(drive_root), strict_attempt_authority=True)
                 if select_round is not None else _rs().load_state(pathlib.Path(drive_root)))
        attempts = [item for item in state.filter_attempts(repo_key=repo_key, tool_name=tool_name, task_id=task_id)
                    if review_retry_key and int(item.attempt or 0) != int(exclude_attempt or 0)
                    and not attempt_sent_nothing(item)]
        root = ledger_root(usage_ctx)
        attempt, record, operations = (select_round(attempts, functools.partial(load_record, root)) if select_round else (
            max((item for item in attempts if item.review_retry_key == review_retry_key),
                key=lambda item: int(item.attempt or 0), default=None), None, set()))
        if attempt is not None and _attempt_has_active_review_custody(attempt):
            attempt, record = repair_settled_attempt(drive_root, root, attempt) or attempt, None  # receipt may have advanced
        if record is None and attempt is not None and attempt.review_record_id:
            record = load_record(root, attempt.review_record_id)
        reusable = None
        if attempt is not None:
            rows, outcome = _attempt_review_roster_rows(attempt), record or {}
            recorded = outcome.get("rows") or []
            closed = (outcome.get("state") == STATE_SETTLED and not _attempt_has_active_review_custody(attempt)
                      and not any(_row_is_pending(row) or _start_token_open(row) or row.get("status") == "pending"
                                  for row in (*rows, *recorded)))
            counted = (outcome.get("verdict") or {}).get("aggregate") in (VERDICT_PASS, VERDICT_FAIL)
            reusable_record = reusable_outcome(outcome)
            if not attempt.raw_stripped and reusable_record and (
                    attempt_counted_seats_closed(attempt) and not counted_pending(recorded) if counted else closed):
                reusable = attempt
            elif closed and not reusable_record and not counted:
                operations.update(row["operation_id"] for row in rows if row.get("operation_id"))
            elif select_round is not None:
                raise ValueError("the earlier wave's outcome or physical custody could not be verified as closed")
    except Exception:
        if select_round is not None:
            raise
        log.warning("the round's earlier review attempt is unreadable; its settled replays stay", exc_info=True)
        return None
    settled = getattr(usage_ctx, "_review_settled_attempts", None)
    with _ACTIVE_LOCK:
        if operations and isinstance(settled, dict):
            retired = operations - {entry.operation_id for entry in _ACTIVE.values()} - set(_NO_RESEND.values())
            for key in [key for key, actor in settled.items() if str(getattr(actor, "operation_id", "")) in retired]:
                settled.pop(key, None)
    return reusable


def _left_before_launch_still_sends(operation_id: str) -> bool:
    """This process's live seat for ``operation_id`` was left when only its author's wait ended, not by
    Pause (``review_pause.left_wait_only``, the rule its drain's pending row read): its preparation goes
    on and sends. The caller is that seat's own start checkpoint, under the review-state lock; custody's
    ``_ACTIVE_LOCK`` nests inside it, and no holder of that lock writes review state."""
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK
    from ouroboros.review_pause import left_wait_only

    with _ACTIVE_LOCK:
        entry = next((item for item in _ACTIVE.values() if item.operation_id == operation_id), None)
        return bool(entry is not None and left_wait_only(entry))


def _attempt_history_evictable(item: "CommitAttemptRecord") -> bool:
    """True only for rows the Max-Review-Cycles machinery derives NO authority
    from. Never evictable: paid rows (the review pools' money count), rows of
    an attempt still in flight (their upcoming terminal/paid merge must find
    them), and review-VERDICT blocks (legacy rows classify by recorded reason
    via the commit gate's ``attempt_block_class``). Unclassifiable rows are kept — fail toward
    remembering."""
    if _attempt_has_active_review_custody(item):
        return False
    if bool(getattr(item, "paid", False)):
        return False
    try:
        from ouroboros.tools.commit_gate import BLOCK_CLASS_VERDICT, attempt_block_class

        return attempt_block_class(item) != BLOCK_CLASS_VERDICT
    except Exception:
        return False


_STRIPPED_DETAILS_LIMIT = 600


_STRIPPED_MESSAGE_LIMIT = 300


def _strip_attempt_heavy_payload(item: CommitAttemptRecord, *, force: bool = False) -> None:
    """Keep accounting, identity and bounded history outside the newest-50 window.

    Drop full reviewer text and trim free text; classify legacy scope verdicts before
    dropping their source. A stamped commit's checked whole-roster non-send keeps
    only its digest, for comparison with its own settled ledger record.
    ``raw_stripped`` marks the loss of raw rows. A forced late merge re-strips its
    payload; it can preserve or invalidate old proof, never mint it for a legacy row.
    A row whose roster an owed late publication still needs (``owed_roster_publication``, pinned by a dead owner's
    ``_owe_closed_waves`` or another duty's ``owe_with_roster``) keeps that roster, force included, until the last
    duty naming it is discharged or frozen (``release_owed_roster``)."""
    if _attempt_has_active_review_custody(item):
        return
    if bool(getattr(item, "owed_roster_publication", False)):
        return
    if bool(getattr(item, "raw_stripped", False)) and not force:
        return
    if not item.block_class:
        try:
            from ouroboros.tools.commit_gate import attempt_block_class

            klass = attempt_block_class(item)
            if klass:
                item.block_class = klass
        except Exception:
            pass
    if item.paid and item.tool_name == "commit_reviewed" and (
            not item.raw_stripped or item.compacted_non_send_sha256
            and (item.triad_raw_results or item.scope_raw_result)):
        from ouroboros.review_dispatch import attempt_non_send_digest

        proof = attempt_non_send_digest(item)
        if not item.raw_stripped or proof != item.compacted_non_send_sha256:
            item.compacted_non_send_sha256 = proof if not item.raw_stripped else ""
    item.triad_raw_results = []
    item.scope_raw_result = {}
    item.review_selection = {}  # Settled history reads its ledger, not the reservation used to recover it.
    item.block_details = _rs()._truncate_review_artifact(
        str(item.block_details or ""), limit=_STRIPPED_DETAILS_LIMIT
    )
    item.commit_message = _rs()._truncate_review_artifact(
        str(item.commit_message or ""), limit=_STRIPPED_MESSAGE_LIMIT
    )
    item.raw_stripped = True


def _known_wave_holders(origin: str, record: Any = None, extra: Any = ()) -> List[str]:
    """Exact task ids that may hold a ``review_operations`` pointer or continuation decision on ``record``."""
    from ouroboros.review_waiting import _wait_owner

    doc = record if isinstance(record, dict) else {}
    raw = [origin, str(doc.get("task_id") or ""), _wait_owner(doc) if doc else "", *(extra or ())]
    for seat in doc.get("rows") or ():
        if isinstance(seat, dict):
            for entry in seat.get("continuations") or ():
                if isinstance(entry, dict):
                    raw.extend(_choice_holders(entry))
    return list(dict.fromkeys(str(tid) for tid in raw if tid))


def _choice_holders(entry: Dict[str, Any]) -> tuple:
    """Every task that genuinely held one recorded choice: its author, each earlier claimant and its current holder."""
    return (entry.get("decided_by_task"), *(entry.get("earlier_holders") or ()), entry.get("holder_task_id"))


def _local_wave_live(retry_key: str) -> bool:
    from ouroboros import review_custody as rc
    from ouroboros import review_operation as ro

    if not retry_key:
        return False
    with rc._ACTIVE_LOCK:
        for entry in rc._ACTIVE.values():
            op = getattr(entry, "operation", None)
            if not entry.event.is_set() and (
                    str(getattr(entry, "wave_key", "") or "").endswith(f"|{retry_key}")
                    or getattr(op, "retry_key", "") == retry_key):
                return True
    with ro._LOCK:
        return any(not op.closed and op.retry_key == retry_key for op in ro._LIVE.values())


def _wave_member_live(root: Any, task_id: str, retry_key: str = "", *, row: Any = None) -> bool:
    """Whether ``task_id`` still owns an open review operation on ``retry_key`` (any wave when empty): in this
    process's live registry (a paused explicit continuation before its pointer write included) or on its canonical
    task row under a live or unverifiable controller; an unreadable row is never read as ended."""
    from ouroboros import review_operation as ro
    from ouroboros.task_results import load_task_result

    with ro._LOCK:
        for op in ro._LIVE.values():
            author = getattr(getattr(op, "continuation_author", None), "task_id", "")
            if not op.closed and task_id in (op.task_id, author) and (not retry_key or op.retry_key == retry_key):
                return True
    loader = (lambda tid: row if tid == task_id else (load_task_result(root, tid, strict=True) or {})) if isinstance(row, dict) else None
    try:
        for owner_id, _subject, entry in ro._task_operation_entries(root, task_id, result_loader=loader):
            if entry.get("state") not in ro._OPEN_STATES or (retry_key and entry.get("retry_key") != retry_key):
                continue
            with ro._LOCK:
                live = ro._LIVE.get(owner_id)
            if (live is not None and not live.closed) or ro.controller_state(entry.get("controller")) in {"alive", "unknown"}:
                return True
    except Exception:
        return True
    return False


def review_over(root: Any, task_id: str, live: Callable[[str], Any]) -> bool:
    """Whether nobody is left to rejoin a review start of ``task_id`` or still send it: the task and every recorded Continue
    of it, which may continue its reviews, are proven over by the proof their review copies go by (``live``: the
    supervisor's probe), and none of them owns an open review operation. What cannot be read proves nothing."""
    from ouroboros.owner_continue import continued_by_binding
    from ouroboros.subagent_worktrees import _task_proven_over
    from ouroboros.task_results import load_task_result

    seen: List[str] = []
    try:
        while task_id and task_id not in seen:
            row = load_task_result(root, task_id, strict=True)
            if not row or not _task_proven_over(task_id, root, live) or _wave_member_live(root, task_id, row=row):
                return False
            seen.append(task_id)
            task_id = str(continued_by_binding(row).get("successor_task_id") or "")
    except Exception:
        return False
    return bool(seen)


def wave_has_live_review_operation(
    root: Any, retry_key: str, *, holders: Any = (), local_only: bool = False, rows: "Dict[str, Any] | None" = None,
) -> bool:
    """Whether any local worker/operation or an exact known holder's ``review_operations`` pointer runs ``retry_key``."""
    from ouroboros.store import probe
    from ouroboros.task_results import load_task_result

    if not retry_key:
        return False
    if _local_wave_live(retry_key):
        return True
    if local_only or not holders:
        return False
    try:
        if probe(pathlib.Path(root))[0] != "present":
            return False
        for tid in dict.fromkeys(str(h) for h in holders if h):
            if rows is not None and tid in rows:
                status, row = rows[tid]
                if status != "ok":
                    return True
            else:
                row = load_task_result(root, tid, strict=True)
                if rows is not None:
                    rows[tid] = ("ok", row)
            if _wave_member_live(root, tid, retry_key, row=row if isinstance(row, dict) else {}):
                return True
        return False
    except Exception:
        return True


def _verified_lineage(root: Any, origin: str, target: str, *, rows: "Dict[str, Any] | None" = None) -> str:
    """``'ok'`` when ``target`` is ``origin`` or a verified Continue successor of ``origin``; ``'store_busy'`` or
    ``'task_result_unreadable'`` when a row along the chain cannot be read; ``''`` when the chain ends elsewhere."""
    from ouroboros.owner_continue import continued_by_binding
    from ouroboros.store import StoreBusy, StoreError
    from ouroboros.task_results import load_task_result

    if not target or target == origin:
        return "ok" if target else ""
    if not origin:
        return ""
    current, seen = origin, set()
    while current and current not in seen:
        seen.add(current)
        if rows is not None and current in rows:
            status, row = rows[current]
            if status != "ok":
                return status
        else:
            try:
                row = load_task_result(root, current, strict=True)
            except StoreBusy:
                return "store_busy"
            except (OSError, ValueError, StoreError, TypeError, KeyError):
                return "task_result_unreadable"
            if rows is not None:
                rows[current] = ("ok", row)
        if not isinstance(row, dict) or not row:
            return "task_result_unreadable"
        nxt = str(continued_by_binding(row).get("successor_task_id") or "")
        if nxt == target:
            return "ok"
        current = nxt
    return ""


def _holder_ended(
    root: Any, origin: str, holder: str, retry_key: str = "", *, ended_owner: str = "", rows: "Dict[str, Any] | None" = None,
) -> bool:
    """Whether ``holder`` is a verified Continue member from ``origin`` whose task and review operations have ended."""
    from ouroboros import review_operation as ro
    from ouroboros.task_results import load_task_result

    if not holder or _verified_lineage(root, origin, holder, rows=rows) != "ok":
        return False
    if rows is not None and holder in rows:
        status, row = rows[holder]
        if status != "ok":
            return False
    else:
        try:
            row = load_task_result(root, holder, strict=True)
        except Exception:
            return False
        if rows is not None:
            rows[holder] = ("ok", row)
    if not isinstance(row, dict) or not row:
        return bool(holder == ended_owner == origin and not _wave_member_live(root, holder, retry_key, row={}))
    if _wave_member_live(root, holder, retry_key, row=row):
        return False
    try:
        return bool(ro._actor_ended(pathlib.Path(root), holder, row))
    except Exception:
        return False


def continuation_decision_state(root: Any, record: Dict[str, Any], seats: Any = (), *, ended_owner: str = "") -> tuple:
    """For ``record``: ``(live_operations, closable_seats)`` over ``current_decisions``. An operation stays live while
    its exact holder (``_decision_holder``) is not proven ended on the verified Continue chain from ``task_id``, or
    while a live review operation or local worker still runs on this wave."""
    from ouroboros import review_custody as rc
    from ouroboros.review_continuation import _decision_holder, current_decisions

    decisions = current_decisions(record)
    if not decisions:
        return set(), set()
    origin = str(record.get("task_id") or ended_owner or "")
    retry_key = str((record.get("fingerprints") or {}).get("retry_key") or record.get("review_wave_id") or "")
    task_rows: Dict[str, Any] = {}
    holders = _known_wave_holders(origin, record, (ended_owner,))
    wave_live = wave_has_live_review_operation(root, retry_key, holders=holders, rows=task_rows)
    with rc._ACTIVE_LOCK:
        local_ops = {str(e.operation_id) for e in rc._ACTIVE.values()
                     if not e.event.is_set() and getattr(e, "operation_id", "")}
    ended_cache: Dict[str, bool] = {}
    live_ops, closable = set(), set()
    for sid, decision in decisions.items():
        op_id = str(decision.get("operation_id") or "")
        if not op_id:
            continue
        holder = _decision_holder(record, decision)
        if holder not in ended_cache:
            ended_cache[holder] = _holder_ended(root, origin, holder, retry_key, ended_owner=ended_owner, rows=task_rows)
        if wave_live or op_id in local_ops or not ended_cache[holder]:
            live_ops.add(op_id)
        else:
            closable.add(sid)
    return live_ops, closable


def claim_rejoined_holder(payload: Dict[str, Any], seat: "Dict[str, Any] | None", choice: Any) -> bool:
    """Stamp ``holder_task_id`` on an open rejoined choice when a new actor selects it. ``decided_by_task`` and each
    replaced holder (``earlier_holders``) stay history: their genuine choices keep their owed after-end duties."""
    from ouroboros.review_continuation import _decision_holder, _last_decision
    from ouroboros.review_ledger import seat_open

    dec = _last_decision(seat or {})
    target = str((choice.rejoin or choice.entry).get("operation_id") or "")
    holder = str(choice.entry.get("holder_task_id") or choice.entry.get("decided_by_task") or "")
    if (seat is None or not seat_open(seat) or str(dec.get("operation_id") or "") != target
            or not holder or _decision_holder(payload, dec) == holder):
        return False
    conts = [dict(item) for item in seat.get("continuations") or ()]
    if conts[-1].get("holder_task_id"):  # the holder this claim replaces stays named beside the choice's author
        conts[-1]["earlier_holders"] = [*(conts[-1].get("earlier_holders") or ()), conts[-1]["holder_task_id"]]
    seat["continuations"] = [*conts[:-1], {**conts[-1], "holder_task_id": holder}]
    return True


def selection_duty_unrecorded(root: Any, duty: Dict[str, Any]) -> bool:
    """True only when a pre-choice selection duty's ``selected_operations`` never landed for ``duty['task_id']`` on a
    readable ledger record (a crash or refusal between persisting the duty and recording the choice); unreadable raises."""
    from ouroboros import review_ledger as ledger

    selected = [str(op) for op in (duty.get("selected_operations") or ()) if op]
    owner, record_id = str(duty.get("task_id") or ""), str(duty.get("record_id") or "")
    if not selected or not owner or not record_id:
        return False
    doc = ledger.load_record(root, record_id)
    return doc is not None and not any(
        str(c.get("operation_id") or "") in selected and owner in _choice_holders(c)
        for s in doc.get("rows") or () if isinstance(s, dict)
        for c in s.get("continuations") or () if isinstance(c, dict)
    )


def record_explicit_selection(
    ctx: Any, drive: Any, record: Dict[str, Any], roster: Any, choices: list, writer: Any, *,
    attempt: int = 0, attempt_root: Any = None,
) -> Dict[str, Any]:
    """Persist the deciding actor's owed after-end duty BEFORE recording the choice or holder claim on ``record``,
    so a crash after ``writer`` never strands an unwaited choice, and retire a newly created pre-choice duty if
    ``writer`` refuses or fails before recording it. A commit attempt on ANOTHER task's retained drive is lent first
    (``lend_source_drive``): under that drive owner's custody lock, which the drive's retirement takes before its move,
    a retired drive refuses at $0 before anything is written, sent or recreated, and a present one is held by this
    duty until it is discharged (``source_lending_hold``)."""
    from ouroboros import review_pause, store
    from ouroboros.late_review_marks import OWED_SET
    from ouroboros.review_continuation import ContinuationRefused, _decision_holder
    from ouroboros.review_ledger import seat_open
    from ouroboros.task_custody import task_custody_lock
    from ouroboros.tool_access_paths import canonical_data_root

    rows_by_seat = {str(r.get("seat_id") or ""): r for r in record.get("rows") or () if isinstance(r, dict)}
    active = [
        c for c in choices
        if c.rejoin is None or (
            seat_open(rows_by_seat.get(c.seat_id) or {})
            and str((rows_by_seat.get(c.seat_id) or {}).get("operation_id") or "") == str(c.rejoin.get("operation_id") or "")
        )
    ]
    if not active:
        return record
    raw_surface = str(record.get("surface") or "")
    surface = ("" if raw_surface == "intention" else "commit" if raw_surface == "commit_gate" or attempt_root is not None
               else raw_surface if raw_surface in {"result", "skill"} else "change")
    actor = str(getattr(ctx, "task_id", "") or "")
    record_id, retry_key = str(record.get("record_id") or ""), str(roster.retry_key or "")
    created_duty_id = ""
    selected_ops = sorted({str((c.rejoin or c.entry).get("operation_id") or "") for c in active} - {""})
    canonical = canonical_data_root(ctx) if getattr(ctx, "drive_root", None) else None
    dutiable = bool(surface and canonical is not None and actor and record_id and retry_key)
    key, owner = source_drive_key(canonical, attempt_root) if dutiable and attempt_root is not None else ("", "")
    lent = bool(key) and owner != actor  # the actor's own drive is held by the actor's own liveness
    with task_custody_lock(canonical, owner) if lent else contextlib.nullcontext(True) as locked:
        if not locked or (lent and not (pathlib.Path(attempt_root) / _rs()._STATE_RELPATH).is_file()):
            raise ContinuationRefused("roster_unavailable", "the predecessor's retained drive is being settled; choose "
                                      "again" if not locked else "the predecessor's retained drive was retired")
        if dutiable:
            new_ops = {c.seat_id: str(c.entry["operation_id"]) for c in active if c.rejoin is None}
            prospective = sorted(
                new_ops[sid] if sid in new_ops else str(row.get("operation_id") or "")
                for sid, row in rows_by_seat.items()
                if sid in new_ops or row.get("superseded_operation_ids")
            )
            base_spec = {"surface": surface, "task_id": actor, "record_id": record_id, "retry_key": retry_key,
                         "attempt": int(attempt or 0)}
            base_id = review_pause._left_mark_id(base_spec)
            target_id = review_pause._left_mark_id({**base_spec, "continued": prospective})
            try:
                with store.open_store(canonical, write=False) as txn:
                    already_owed = txn.get_row(OWED_SET, base_id) is not None or txn.get_row(OWED_SET, target_id) is not None
                if lent:  # the loan names the duty before it exists: a duty never stands without its loan
                    lend_source_drive(canonical, key, (base_id, target_id))
            except Exception as exc:
                raise ContinuationRefused("duty_unwritable", f"the continuation duty store is unreadable: {exc}") from exc
            if not already_owed:
                if not review_pause.owe_unwaited_review(
                    ctx, surface=surface, retry_key=retry_key, record_id=record_id, attempt=int(attempt or 0),
                    attempt_root=attempt_root, attempt_task_id=str(roster.task_id or ""),
                    continued=prospective, selected_operations=selected_ops,
                ):
                    raise ContinuationRefused("duty_unwritable", "the continuation custody duty could not be recorded")
                created_duty_id = target_id
    needs_write = any(c.rejoin is None or (actor and _decision_holder(record, c.rejoin) != actor) for c in active)
    if not needs_write:
        return record
    try:
        return writer(drive, record, active)
    except Exception:
        if created_duty_id and canonical is not None:
            try:
                probe_duty = {"task_id": actor, "record_id": record_id, "selected_operations": selected_ops}
                retired = None
                if selection_duty_unrecorded(canonical, probe_duty):
                    with store.open_store(canonical, write=True) as txn:
                        cur_row = txn.get_row(OWED_SET, created_duty_id) or {}
                        if (cur_row.get("left_review") or {}).get("selected_operations") == selected_ops:
                            txn.delete_row(OWED_SET, created_duty_id)
                            retired = cur_row["left_review"]
                if retired is not None:  # its pin ends with it, once the owed store is closed (D06 lazy both ways)
                    from ouroboros.review_owner_custody import release_duty_roster
                    release_duty_roster(retired)
            except Exception:
                log.debug("pre-choice continuation duty %s left for after-end check", created_duty_id, exc_info=True)
        raise


def _matched_attempt(state: Any, attempt: Any) -> Any:
    cur = state.latest_attempt_for(repo_key=attempt.repo_key, tool_name=attempt.tool_name,
                                   task_id=attempt.task_id, attempt=int(attempt.attempt or 0))
    if cur is not None and attempt.review_record_id and cur.review_record_id != attempt.review_record_id:
        return None
    return cur


def _allows_unsent_close(inv: "Dict[str, Any] | None", task_id: str, sid: str, op_id: str, *,
                         allow_no_handoff: bool = False) -> bool:
    from ouroboros.delegate_invocation import RECEIPT, never_entered

    if inv is None:
        return allow_no_handoff
    return RECEIPT not in inv and (
        (allow_no_handoff and inv.get("state") == "failed_definite")
        or (never_entered(inv)
            and inv.get("task_id") == task_id and inv.get("slot_id") == sid and inv.get("operation_id") == op_id))


def plan_unsent_continuation_rows(
    drive: Any, attempt_root: Any, attempt: Any, decisions: Dict[str, Dict[str, Any]],
    closable: Any, carried: Any, live_ops: set,
) -> Dict[tuple, Dict[str, Any]]:
    """Read-only check of ``closable`` continuation choices before acquiring the ledger lock: plans ``not_dispatched``
    previews without mutating the attempt row, and keeps ``live_ops`` fail-closed on unreadable state or live controllers."""
    from ouroboros import delegate_invocation
    from ouroboros import review_operation as ro
    from ouroboros.review_continuation import START_UNSENT, unsent_row

    if not closable or attempt is None or attempt_root is None:
        return {}
    try:
        current = _matched_attempt(_rs()._load_state_unlocked(pathlib.Path(attempt_root), strict_attempt_authority=True), attempt)
    except (OSError, ValueError, TypeError):
        for sid in closable:
            if decisions.get(sid, {}).get("operation_id"):
                live_ops.add(str(decisions[sid]["operation_id"]))
        return {}
    if current is None:
        return {}
    seats = {str(r.get("slot_id") or r.get("slot") or ""): r for r in _attempt_review_roster_rows(current)}
    planned = {}
    for sid in sorted(closable):
        dec = decisions.get(sid) or {}
        op_id, sup, tok = (str(dec.get(k) or "") for k in ("operation_id", "supersedes", "invocation_id"))
        cur = seats.get(sid)
        if not op_id or not sup or cur is None:
            continue
        cur_op, cur_state = str(cur.get("operation_id") or ""), str(cur.get("operation_state") or "")
        try:  # its identity, state, handoff and receipt only: the START body is read under the lock that retires it
            inv = delegate_invocation.invocation_state(drive, tok)
        except Exception:
            live_ops.add(op_id)
            continue
        carried_unbound = cur_state == "in_flight" or (
            cur_state == "custody_lost" and (cur.get("usage") or {}).get("custody_state") == ro.START_UNBOUND)
        if cur_op == op_id and carried_unbound:
            ctrl = (cur.get("usage") or {}).get("review_controller")
            if isinstance(ctrl, dict) and ctrl and ro.controller_state(ctrl) in {"alive", "unknown"}:
                live_ops.add(op_id)
            elif _allows_unsent_close(inv, str(attempt.task_id), sid, op_id):
                planned[(sid, op_id)] = unsent_row(cur, dec, cur.get("recovery_binding") or {}, START_UNSENT)
        elif (cur_op == op_id and cur_state == "not_dispatched") or (cur_op == sup and (sid, op_id) not in carried):
            if _allows_unsent_close(inv, str(attempt.task_id), sid, op_id, allow_no_handoff=True):
                planned[(sid, op_id)] = dict(cur) if cur_op == op_id else unsent_row(cur, dec, {}, START_UNSENT)
    return planned


def confirm_unsent_continuation_row(
    drive: Any, attempt_root: Any, attempt: Any, sid: str, dec: Dict[str, Any],
) -> "Dict[str, Any] | None":
    """Run the locked attempt-row CAS and START retirement for one ended unsent choice (called inside ``_ledger_lock``)."""
    from ouroboros import delegate_invocation
    from ouroboros import review_operation as ro
    from ouroboros.review_continuation import START_UNSENT, _retire_start, unsent_row
    from ouroboros.tools.review_collection import attempt_roster

    if attempt is None or attempt_root is None:
        return None
    op_id, sup, tok = (str(dec.get(k) or "") for k in ("operation_id", "supersedes", "invocation_id"))
    try:
        inv = delegate_invocation.invocation_record(drive, tok) if tok else None
    except Exception:
        return None
    # No-handoff proof can finish an uncarried or already-stamped row; the mutation below still requires exact handoff.
    if not _allows_unsent_close(inv, str(attempt.task_id), sid, op_id, allow_no_handoff=True):
        return None
    try:
        roster = attempt_roster(attempt_root, attempt)
        surface = (roster.rows.get(sid) or ("multi_model_review", {}))[0]
        cur = roster.carried(sid)
        if not cur:
            return None
        cur_op, cur_state = str(cur.get("operation_id") or ""), str(cur.get("operation_state") or "")
        if cur_op == sup:
            now = roster.transition(sid, dec, lambda row: {k: v for k, v in unsent_row(row, dec, {}, START_UNSENT).items()
                                                           if k != "pending_invocation_id"})
            after = {"surface": surface, **now} if now.get("operation_id") == op_id and now.get("operation_state") == "not_dispatched" else None
        elif cur_op == op_id and cur_state == "not_dispatched":
            after = {"surface": surface, **cur}
        else:
            rs, box = _rs(), {}

            def mutate(state: Any) -> Any:
                current = _matched_attempt(state, attempt)
                row = next((r for r in (_attempt_review_roster_rows(current) if current is not None else ())
                            if str(r.get("slot_id") or r.get("slot") or "") == sid), None)
                if row is None:
                    return rs.ReviewStateMutation(None, changed=False)
                r_op, r_state = str(row.get("operation_id") or ""), str(row.get("operation_state") or "")
                if r_op == op_id and r_state == "not_dispatched":
                    box["after"] = {"surface": surface, **row}
                    return rs.ReviewStateMutation(None, changed=False)
                ctrl = (row.get("usage") or {}).get("review_controller")
                unbound = r_state == "in_flight" or (
                    r_state == "custody_lost" and (row.get("usage") or {}).get("custody_state") == ro.START_UNBOUND)
                if (r_op != op_id or not unbound
                        or (isinstance(ctrl, dict) and ctrl and ro.controller_state(ctrl) in {"alive", "unknown"})
                        or not _allows_unsent_close(inv, str(attempt.task_id), sid, op_id)):
                    return rs.ReviewStateMutation(None, changed=False)
                built = {**unsent_row(row, dec, row.get("recovery_binding") or {}, START_UNSENT),
                         "superseded_operation_ids": list(row.get("superseded_operation_ids") or [])}
                built.pop("pending_invocation_id", None)
                row.clear()
                row.update(built)
                current.updated_ts = rs._utc_now()
                box["after"] = {"surface": surface, **built}
                return rs.ReviewStateMutation(None, changed=True)

            rs.update_state(pathlib.Path(attempt_root), mutate)
            after = box.get("after")
    except Exception:
        return None
    if after is not None and inv is not None and inv.get("state") == "pending":
        _retire_start(drive, str(attempt.task_id), sid, dec, START_UNSENT)
    return after


SOURCE_LOANS = "review_source_loans"  # canonical obligation set: drive relpath -> {"duties": [owed mark ids]}


def source_drive_key(canonical_root: Any, root: Any) -> tuple:
    """``(relpath, owner)`` when ``root`` is a task's own child layout under ``canonical_root``
    (``task_custody.child_layout_owner``), else ``("", "")``: the canonical root and foreign paths are never lent."""
    from ouroboros.task_custody import child_layout_owner

    try:
        parts = pathlib.Path(root).resolve(strict=False).relative_to(pathlib.Path(canonical_root).resolve(strict=False)).parts
    except (TypeError, ValueError):
        return "", ""
    owner = child_layout_owner(parts)
    return ("/".join(parts), owner) if owner else ("", "")


@contextlib.contextmanager
def existing_attempt_write(canonical: Any, root: Any):
    """Serialize a foreign attempt-row write with retirement, never creating its source drive."""
    from ouroboros.confined_files import real_directory
    from ouroboros.task_custody import task_custody_lock

    key, owner = source_drive_key(canonical, root)
    with task_custody_lock(canonical, owner, timeout_sec=0) if key else contextlib.nullcontext(True) as locked:
        if not locked:
            yield "source_custody_busy"
        else:
            yield "" if real_directory(root) and (pathlib.Path(root) / _rs()._STATE_RELPATH).is_file() else "source_attempt_unavailable"


def lend_source_drive(canonical_root: Any, key: str, duties: Any) -> None:
    """Record that the after-end duties ``duties`` (owed mark ids, existing or about to be written) use the drive
    ``key``. The caller holds the drive owner's custody lock; ids whose duty was discharged are dropped here."""
    from ouroboros import store
    from ouroboros.late_review_marks import OWED_SET

    with store.open_store(canonical_root, write=True) as txn:
        kept = [d for d in (txn.get_row(SOURCE_LOANS, key) or {}).get("duties") or () if txn.get_row(OWED_SET, d) is not None]
        txn.put_row(SOURCE_LOANS, key, {"duties": list(dict.fromkeys([*kept, *(str(d) for d in duties if d)]))})


def _loan_owed(txn: Any, loan: "Dict[str, Any] | None") -> bool:
    """Whether ``loan`` still names an owed duty that collects from the drive (a ``left_review`` row): a frozen publication reads nothing there."""
    from ouroboros.late_review_marks import OWED_SET

    return loan is not None and any("left_review" in (txn.get_row(OWED_SET, d) or {}) for d in loan.get("duties") or ())


def source_loan_probe(canonical_root: Any) -> Callable[[Any], str]:
    """``source_lending_hold`` without ``forget``, for a pass that only plans over many drives (the Storage preview): the
    loan set, one row per lent drive, is read once, in one short read-only transaction, by the first drive that has a key,
    however many ask after it. ``probe(drive)`` gives the hold's reason, a busy store as ``store_busy`` where the hold
    raises ``StoreBusy``: a plan reports, it never retires. Copy records found unknown stay so for the rest of the plan,
    never read again for each drive. A retirement rechecks with its own reads."""
    from ouroboros import store

    @functools.cache
    def read() -> tuple:
        try:
            with store.open_store(canonical_root, write=False) as txn:
                return frozenset(key for key, loan in txn.set_rows(SOURCE_LOANS).items() if _loan_owed(txn, loan)), ""
        except store.StoreBusy:
            return frozenset(), "store_busy"
        except store.StoreError:
            return frozenset(), "review_state_unreadable"

    unknown: list = []

    def probe(drive: Any) -> str:
        from ouroboros.workspace_copies import copy_source_hold

        key = source_drive_key(canonical_root, drive)[0]
        if key and (copied := (unknown or [copy_source_hold(canonical_root, drive)])[0]):
            unknown[:] = [copied] if copied == "copy_records_unreadable" else []
            return copied
        owed, unreadable = read() if key else (frozenset(), "")
        return unreadable or ("review_custody_active" if key in owed else "")

    return probe


def source_lending_hold(canonical_root: Any, drive: Any, *, forget: bool = False) -> str:
    """``review_custody_active`` while a verified Continue's explicit selection lent ``drive`` and one of the after-end
    duties it named is still owed (``record_explicit_selection``), ``copy_source_in_use`` while a private copy's source
    repository lies in it (``workspace_copies.copy_source_hold``: the copy's checkout is linked there), else ``""``.
    Each check of a drive nobody selected from costs one indexed lookup (three for a retirement that moves it: its first
    gate, again after its family's proof, and Phase B) and a ``stat`` of the copy records (Phase B, under the queue lock, only
    compares their generation with the kept complete reading, the one taken right before it or a newer one:
    ``copy_records_changed`` when they moved), the canonical root none. Under the owner's custody lock (retirement's
    Phase B) ``forget`` deletes a loan whose duties were all discharged before the move may proceed; without that lock a
    loan is only read. Phase B's read and deletion run under the queue lock and never wait for the store: a busy store,
    for either, raises ``StoreBusy``; another refusal holds as ``review_state_unreadable``: the drive stays for the next
    pass, which reads and deletes again."""
    from ouroboros import store
    from ouroboros.workspace_copies import copy_source_hold

    key = source_drive_key(canonical_root, drive)[0]
    if not key:
        return ""
    if copied := copy_source_hold(canonical_root, drive, fresh=not forget):  # Phase B never reads a copy record
        return copied
    nonblocking = store.acquisition_budget(0) if forget else contextlib.nullcontext()
    try:
        with nonblocking, store.open_store(canonical_root, write=False) as txn:
            loan = txn.get_row(SOURCE_LOANS, key)
            if _loan_owed(txn, loan):
                return "review_custody_active"
    except store.StoreBusy:
        raise
    except store.StoreError:
        return "review_state_unreadable"
    if loan is not None and forget:  # a spent loan leaves before its drive, never after it
        try:
            with store.acquisition_budget(0), store.open_store(canonical_root, write=True) as txn:
                txn.delete_row(SOURCE_LOANS, key)
        except store.StoreBusy:
            raise
        except store.StoreError:
            return "review_state_unreadable"
    return ""


def open_review_checkout_gap(ctx, root, attempt, invocation):
    """An original isolated reader with a damaged checkout can only observe its recorded start."""
    from pathlib import Path

    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.tools.review_subject import (
        _continuation_checkout_marker, _retained_checkout_proof, is_wave_checkout, readonly_scope_root,
    )

    try:
        read = readonly_scope_root(invocation.get("request") or {})
        if not read or not is_wave_checkout(root, read):
            return ""  # a recorded live reader meets its own proof at launch
        record_id = getattr(attempt, "review_record_id", "")
        record = load_record(ledger_root(ctx), record_id) if record_id else None
        checkout, subject = Path(read), (record or {}).get("subject") or {}
        if subject.get("checkout") != read:
            return "the open start's reading root is not recorded"
        _retained_checkout_proof(checkout, subject, _continuation_checkout_marker(checkout.parent) or {})
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        return str(exc) or type(exc).__name__
    return ""


def lookup_recorded_continuation_start(root: Any, request: Any, slot: Any, row: Dict[str, Any], token: str,
                                       *, subject_error: str = "", attach_only: bool = False,
                                       decision_attempt: Any = None, usage_ctx: Any = None, silent: Any = None,
                                       decide_plan_claim: bool = False, known: Any = None) -> tuple[str, Any]:
    """Reconcile the exact recorded invocation without handing off a start.

    Returns ``(run_id, None)`` for a corroborated ``STARTED``; otherwise returns the seat's observation.
    The addressed author may seek a claim decision through adviser collection or a repeated Plan choice.
    Other reads only observe. Source delivery comes from the verified invocation. ``known``: this exact
    invocation as the caller's pass already read it, so the same pass reads no second copy; one that carries
    only its credit gate (``PENDING_PROJECTION``) attaches first, and its envelope is read only once the engine answers.
    ``silent``: the pass's memory of an engine that did not open (``_open_in_pass``). An opening nothing answered, or
    one told only "not now", reads ``start_lookup`` ``unavailable``, asked again later; what an engine refused is not.
    """
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_accepted import NO_REPLAY
    from ouroboros.delegate_engine_claims import opted_in, resolution, review_cost_gap, settle_saved, words
    from ouroboros.delegate_invocation import CLAIM_FAILURE, NOTHING_RAN, PENDING_PROJECTION, RECEIPT
    from ouroboros.execution_domain import seat_gateway
    from ouroboros.gateways.claudexor_observation import is_observation_hole, unanswered_code
    from ouroboros.review_continuation import PREFIX
    from ouroboros.review_dispatch import invocation_mismatch, recorded_invocation_tokens
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_live_join import recorded_live_review_attempt
    from ouroboros.review_operation import START_UNBOUND, _row_actor
    from ouroboros.review_session_custody import (
        REVIEW_START_LOOKUP_ONLY,
        _can_decide_review_claim,
        _recover_recorded_review_start,
        claim_closure_actor,
        recover_review_start,
        review_recovery_facts,
        with_transport_status,
    )
    from ouroboros.review_session_usage import (
        claim_failure_details,
        join_pending_source_delivery,
        recorded_source_delivery,
    )

    operation_id = str(row.get("operation_id") or "")
    attach_only = attach_only or bool(subject_error)
    gateway, owned, facts, claimed, state, lookup = None, {}, {}, False, "custody_lost", ""
    code = ("review_subject_unavailable" if subject_error else "review_start_ack_unavailable" if attach_only
            else "review_continuation_handoff_unknown")
    reason = (f"the recorded checkout is unavailable ({subject_error})" if subject_error else
              "this reviewer's start acknowledgement is missing" if attach_only else
              "this continuation's recorded start is not proven unsent")
    reason += "; no accepted run could be bound now, nothing was re-posted and its outcome stays unknown"
    try:
        current = known if (known or {}).get("invocation_id") == token else custody.invocation_record(root, token)
        expected = {"task_id": request.task_id, "surface": request.surface, "slot_id": slot.slot_id,
                    "operation_id": operation_id,
                    "root_task_id": (request.reconciliation_identity or {}).get("root_task_id") or request.task_id}
        tokens = recorded_invocation_tokens(row)
        if current and current.get(PENDING_PROJECTION):  # a credit gate an earlier pass of its wait read whole
            if attach_only and tokens == {token} and not invocation_mismatch(current, expected, set()):
                state = "in_flight"  # attach first: an engine that cannot answer costs this pass no envelope read
                gateway = _attach_in_pass(current, silent)
            current = custody.invocation_record(root, token)  # nothing projected reaches recovery or replay
        if not current or tokens != {token} or invocation_mismatch(current, expected, set()):
            raise ReviewRouteUnavailable("the original start does not belong to this review operation",
                                         code="review_recovery_request_mismatch")
        claimed = opted_in(current)
        if current.get("state") == "pending" and attach_only:
            state = "in_flight"  # retain the original operation even if the attach or its acknowledgement fails
        if claimed:
            facts = resolution(current.get(RECEIPT))
        elif current.get("state") == "failed_definite" and not current.get(RECEIPT):  # as ``_observe_delegated_review`` says it
            return "", claim_closure_actor(slot, operation_id, row, NOTHING_RAN, None, code="")
        record, run_id, _started = recover_review_start(
            custody, root, token, str(request.task_id or ""), str(request.surface or ""),
            slot_id=str(slot.slot_id or ""), operation_id=operation_id, record=current)
        if run_id:
            return run_id, None
        if record is not None and record.get("state") == "pending":
            run_request = record.get("request")
            review_recovery_facts(
                record, run_request, None, root=str(request.session_root or ""),
                prompt=str((run_request or {}).get("prompt") or ""),
                claimant_task_id=str(request.task_id or ""), claimant_surface=str(request.surface or ""),
                claimant_slot_id=str(slot.slot_id or ""), claimant_operation_id=operation_id)
            owned = recorded_source_delivery(record)  # only now proven this seat's: what it recorded is said below
            if gateway is None:  # a projected gate attached above
                gateway = (_attach_in_pass(record, silent) if attach_only else
                           seat_gateway(record, str(request.session_root or ""), custody_root=root)[1])
            if "creditApproval" in run_request:
                state = "in_flight"
                if not attach_only:
                    code = REVIEW_START_LOOKUP_ONLY
            addressed = {**record, "invocation_id": token}
            successor = operation_id.startswith(PREFIX)
            plan_choice = decide_plan_claim and request.surface == "plan_review" and successor
            decide = (claimed and not subject_error and record["task_id"] == getattr(usage_ctx, "task_id", None)
                      and (plan_choice or (decision_attempt is not None and not successor)))

            def decision_check():
                nonlocal subject_error, code, reason
                if recorded_live_review_attempt(request, slot, row) is not None:
                    return False
                if not plan_choice and (subject_error := open_review_checkout_gap(usage_ctx, root, decision_attempt, record)):
                    code, reason = "review_subject_unavailable", f"the recorded checkout is unavailable ({subject_error})"
                    return False
                return _can_decide_review_claim(root, record, usage_ctx)

            held, read = (settle_saved(root, gateway, addressed, decide=decide, adviser_check=decision_check)
                          if claimed else _recover_recorded_review_start(root, gateway, addressed, token))
            lookup = str(read.get("lookup") or "unavailable")
            if held is not None:
                return held.run_id, None
            if claimed and read["action"] == "invocation_closed":
                actor = claim_closure_actor(slot, operation_id, row, words(read), read.get("claim_resolution"),
                                            code=read["reason"], reset_at=read.get("reset_at", ""))
                return "", join_pending_source_delivery(actor, owned)
            if facts := read.get("claim_resolution") or facts:
                reason = f"{reason}. {words(read)}" if subject_error else words(read)
            if not claimed and read["reason"] in NO_REPLAY:
                code = str(read["reason"])
                reason = (f"the engine answered for this review's recorded start ({read['lookup']}) but no "
                          "run could be bound to it now; nothing was re-sent and its outcome stays unknown")
    except ReviewRouteUnavailable as exc:
        if getattr(exc, "engine_claim", "") in {"refused", "unsent"}:
            actor = claim_closure_actor(slot, operation_id, row, str(exc), getattr(exc, "claim_resolution", None),
                                        code=exc.code, reset_at=getattr(exc, "reset_at", ""))
            return "", actor
    except Exception as exc:
        if is_observation_hole(exc) or unanswered_code(exc):
            lookup = "unavailable"
    finally:
        if gateway is not None:
            try:
                gateway.close()
            except Exception:
                pass
    actor = _row_actor(slot, operation_id, row, state=state, reason=reason)
    actor.failure_code = code  # every miss stays retryable, a found run its bind could not take included
    actor.usage.update(pending_invocation_id=token, custody_state=START_UNBOUND, start_lookup=lookup)
    if claimed:
        actor.usage.update(engine_claim="accepted" if facts.get("accepted_as") else "unknown", **review_cost_gap(facts))
        actor.failure_details.update(claim_failure_details(actor.usage))
        with_transport_status(actor, None, recorded_failure=current.get(CLAIM_FAILURE))
    return "", join_pending_source_delivery(actor, owned)


def observe_recorded_review_start(root, request, slot, row, *, usage_ctx, subject_error="", decision_attempt=None):
    """Read an existing seat without preparing a checkout or posting a start; default to observation only."""
    from ouroboros.review_dispatch import recorded_invocation_tokens
    from ouroboros.review_operation import COLLECTED, _observe_delegated_review, recorded_review_assignment
    from ouroboros.review_seat_outcome import publish_seat_execution

    prompt_ref: dict = {}
    recorded_review_assignment(root, row=row, assignment=(request, slot), prompt_ref=prompt_ref)
    tokens = recorded_invocation_tokens(row)
    if len(tokens) == 1:
        bound, actor = lookup_recorded_continuation_start(root, request, slot, row, next(iter(tokens)),
            attach_only=True, subject_error=subject_error, decision_attempt=decision_attempt, usage_ctx=usage_ctx)
        if not bound:
            return actor
    actor, fact = _observe_delegated_review(root, request, slot, row, str(row["operation_id"]),
                                            usage_ctx=usage_ctx, prompt_ref=prompt_ref)
    if fact == COLLECTED:
        publish_seat_execution(request, slot, actor, usage_ctx)
    return actor


def pending_claim_observation(root, request, slot, row, operation_id, record, *, decide, usage_ctx, prompt_ref=None,
                              raise_source_busy=False, delivery_status=None, wait=None, stop=None, silent=None):
    """A verified seat joins its claim. Only an admitted recovery can ask for a decision. An unresolved
    start retains the transport status its producer recorded; it says nothing about execution or spend.
    The claim settles from the store's own START (``settle_saved``), never a pass's projection of it. A run it binds is
    read only against the schema it was asked for: its ``wait``'s verified wire, else its START read strictly; a START
    that cannot be read now defers that read to a later pass, never an answer read without it. ``silent``: the pass's
    memory of an engine that did not open (``_open_in_pass``)."""
    from ouroboros.delegate_engine_claims import (
        closed_result,
        opted_in,
        resolution,
        review_cost_gap,
        settle_saved,
        words,
    )
    from ouroboros.delegate_invocation import CLAIM, CLAIM_FAILURE, PENDING_PROJECTION, RECEIPT, read_review_invocation
    from ouroboros.review_custody import _frozen_actor
    from ouroboros.review_operation import (
        COLLECTED,
        DEFERRED,
        NEVER_DISPATCHED,
        START_UNBOUND,
        UNAVAILABLE,
        _attach_only_run,
        _row_actor,
    )
    from ouroboros.review_seat_outcome import raise_review_read_contention
    from ouroboros.review_session_custody import _can_decide_review_claim, claim_closure_actor, with_transport_status
    from ouroboros.review_session_usage import (
        bound_run_pending,
        claim_failure_details,
        join_pending_source_delivery,
        prompt_page_delivery,
        recorded_source_delivery,
    )

    own = closed_result(record or {})  # also of a start that had no claim until the engine sealed one
    if not (own or opted_in(record)) or record.get("state") == "started":
        return None
    gap = recorded_source_delivery(record)
    if own:
        facts = own["facts"]
        actor = claim_closure_actor(slot, operation_id, row, own["detail"], facts["claim_resolution"],
                                    code=own["reason"], reset_at=facts.get("reset_at", ""))
        return join_pending_source_delivery(actor, gap), COLLECTED
    retained = resolution(record.get(RECEIPT))
    read = {"claim_resolution": retained}
    token = record.get("invocation_id")
    credit = "creditApproval" in (record.get("request") or {})
    if record.get("state") == "pending" and token:
        held, bound = None, {}
        addressed = {k: v for k, v in record.items() if k not in ("request", PENDING_PROJECTION)}  # no projected START
        try:
            with _attach_in_pass(record, silent) as gateway:
                held, read = settle_saved(root, gateway, addressed, raise_source_busy=raise_source_busy,
                                         decide=decide and _can_decide_review_claim(root, record, usage_ctx))
            if held is not None and held.run_id and held.invocation_id == token:
                bound = read_review_invocation(root, operation_id, str(slot.slot_id), token, wait, strict=True) or {}
        except Exception as exc:
            raise_review_read_contention(exc, enabled=raise_source_busy)
            log.debug("The claimed start of seat %s is not yet observable", operation_id, exc_info=True)
        if held is not None and held.run_id and held.invocation_id == token:
            if (bound.get("state"), bound.get("run_id")) == ("started", held.run_id):  # the newly bound STARTED as read
                observed = _attach_only_run(root, request, slot, operation_id, held.run_id, bound,
                                            usage_ctx, prompt_ref, wait, raise_source_busy=raise_source_busy, stop=stop)
                if observed is not None and observed is not False:
                    return observed, COLLECTED
            pending = bound_run_pending(_frozen_actor(row, slot), held.run_id, gap, lookup_only=True)
            if credit:
                pending.usage["start_lookup"] = "bound"
            return pending, DEFERRED
    facts = read.get("claim_resolution") or retained
    if read.get("action") == "invocation_closed" or (
            record.get("state") == "failed_definite" and CLAIM in record and record[CLAIM] is None and not facts):
        actor = claim_closure_actor(slot, operation_id, row, words({**read, "action": "invocation_closed"}), facts,
                                    code=read.get("reason") or "engine_claim_not_issued", reset_at=read.get("reset_at", ""))
        return join_pending_source_delivery(actor, gap if facts else prompt_page_delivery(gap)), COLLECTED if facts else NEVER_DISPATCHED
    accepted = bool((facts or {}).get("accepted_as"))
    actor = with_transport_status(_row_actor(slot, operation_id, row, state="custody_lost" if accepted and not credit else "in_flight",
                                             reason=words({**read, "claim_resolution": facts})), delivery_status,
                                  recorded_failure=record.get(CLAIM_FAILURE))
    actor.late_result_pending = True
    actor.usage.update(pending_invocation_id=token or "", custody_state=START_UNBOUND,
                       engine_claim="accepted" if accepted else "unknown")
    actor.usage.update(review_cost_gap(facts))
    if credit:
        actor.usage["start_lookup"] = "found" if accepted else "unavailable"
    actor.failure_details.update(claim_failure_details(actor.usage))
    if accepted:
        actor.failure_code = "accepted_start_unbound"
    return join_pending_source_delivery(actor, gap), UNAVAILABLE if accepted and not credit else DEFERRED


def _owned_engine_stamp(invocation):
    """The owned engine's present process as its descriptor names it, rewritten at every start. ``None`` for a run of
    another engine, an attach-only home or an engine with no descriptor: a wait for those is never shared."""
    from ouroboros.claudexor_daemon import attach_home, owned_descriptor_path
    from ouroboros.execution_domain import is_bound_ref, recorded_ref
    from ouroboros.gateways.claudexor_metadata import descriptor_stamp

    if is_bound_ref(recorded_ref(invocation)) or attach_home() is not None:
        return None
    return descriptor_stamp(owned_descriptor_path())


def _open_in_pass(record, default, silent, **options):
    """``run_gateway`` for one seat of a collecting pass. ``silent`` is that pass's memory of openings nothing answered
    (engine -> failure): one process of the owned engine is waited for once, and a later seat meets that same failure
    without opening it again, to be judged on its own evidence. Whatever an engine did say is never remembered."""
    from ouroboros.execution_domain import run_gateway
    from ouroboros.gateways.claudexor_observation import unanswered_code

    engine = _owned_engine_stamp(record) if silent is not None else None
    if engine is not None and engine in silent:
        raise silent[engine]
    try:
        return run_gateway(record, default, **options)
    except Exception as exc:
        if engine is not None and unanswered_code(exc):
            silent[engine] = exc
        raise


def _attach_in_pass(record, silent):
    """``_open_in_pass`` for a start that names no run yet: attach-only, its opening bounded like a bound run's read.
    Each opener makes the handshake its engine needs inside that bound; the caller makes no second one."""
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.review_operation import _OBSERVE_TIMEOUT_SEC as bound

    return _open_in_pass(record, lambda: read_owned_gateway(timeout_sec=bound), silent, timeout_sec=bound, attach=False)


def review_run_store_matches(root, gateway, invocation, run_id):
    return review_run_store(root, gateway, invocation, run_id) is not None


def review_run_store(root, gateway, invocation, run_id):
    """The verified admitting store (empty for legacy); None when custody and transport do not agree."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.execution_domain import run_store_matches

    bound = run(root, run_id)
    if bound is not None:
        if (bound.task_id, bound.invocation_id) != (invocation["task_id"], invocation["invocation_id"]):
            return None
        if bound.daemon_store_id:
            return bound.daemon_store_id if run_store_matches(gateway, bound) else None
    if opted_in(invocation):
        return None
    if (store := invocation.get("daemon_store_id")) and "creditApproval" in (invocation.get("request") or {}):
        return store if store == getattr(gateway, "store_identity", "") else None
    return ""  # legacy starts retain their earlier compatibility without a store witness


def observe_bound_run(root, request, slot, row, invocation, run_id, timeout_sec, *, stop=None, silent=None):
    """``(gateway, detail, start, store)``: one read of the run a review seat is bound to. Its own engine comes first: open
    it (the handshake bounded like the reads), verify the run's admitting store (``review_run_store``), GET the run; the
    caller reads on from that gateway, judging each later answer by that same ``store`` ("" for a legacy start that named
    none), and closes it (``close_observer``). Where that engine gave no answer at all, a Plan seat's ``row`` admits the
    final this host kept (``retained_plan_final``): no gateway and no store, beside the exact START that proves it.
    Without a detail nothing can be read now: another store, or an engine that did not open. A failed GET is the
    caller's to type. ``silent``: the pass's memory of an engine that did not open (``_open_in_pass``)."""
    from ouroboros.claudexor_daemon import read_owned_gateway

    gateway = reader = None
    try:
        gateway = _open_in_pass(invocation, lambda: read_owned_gateway(timeout_sec=timeout_sec), silent, timeout_sec=timeout_sec)
        if (store := review_run_store(root, gateway, invocation, run_id)) is None:
            return None, None, invocation, None
        detail = gateway.get_run(run_id, timeout_sec=timeout_sec)
        reader = gateway
        return reader, detail, invocation, store
    except Exception as exc:
        kept = retained_plan_final(root, request, slot, row, run_id, exc, stop=stop)
        if kept is not None:
            return None, *kept, None
        if gateway is not None:
            raise
        log.debug("attach-only review observation: daemon unavailable", exc_info=True)
        return None, None, invocation, None
    finally:
        if reader is None:
            close_observer(gateway)


def close_observer(gateway):
    """Close the engine an attach-only read opened; one that never opened, or a kept final, has none."""
    if gateway is None:
        return
    try:
        gateway.close()
    except Exception:
        log.debug("attach-only gateway close failed", exc_info=True)


def retained_plan_final(root, request, slot, row, run_id, failure, *, stop=None):
    """``(detail, start)`` to collect a Plan seat from while its run's engine is silent: the observation this host kept
    of the run's whole final, beside the exact START that proves it (``_whole_kept_final``). None leaves the seat
    pending. Only a read that received nothing opens it (``unanswered_code``): whatever an engine did say stands. A vote
    is never read so: it needs the earlier answer beside its final, which only the engine can tell. The failed read is
    one warning by its typed code, with the reason code of a final that cannot stand in; a busy store raises."""
    from ouroboros.evidence_packs import evidence_read_contended
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.gateways.claudexor_observation import unanswered_code
    from ouroboros.review_pause import _StopAsked
    from ouroboros.triad_review import request_output_shape

    if (row is None or not isinstance(failure, ClaudexorUnavailable) or request.surface != "plan_review"
            or request_output_shape(request) != "plan_reply"):
        return None
    kept, reason, silence = None, "not_engine_silence", unanswered_code(failure)
    if silence:
        try:
            kept, reason = _whole_kept_final(root, request, slot, row, run_id, stop)
        except _StopAsked:
            raise
        except Exception as exc:
            if evidence_read_contended(exc):
                raise
            reason = f"kept_evidence_unread:{type(exc).__name__}"
    log.warning("Plan seat %s: its engine did not give run %s (%s, HTTP %s); %s", slot.slot_id, run_id,
                silence or failure.code, failure.status_code or "none",
                f"its kept final cannot stand in: {reason}" if kept is None else "the whole final this host kept is collected")
    return kept


def _whole_kept_final(root, request, slot, row, run_id, stop):
    """``((detail, start), "")`` where this host's own records prove a seat's whole final, else ``(None, reason code)``.

    The seat's author process is gone, and no Stop or Restart stands: asked before the kept bytes open and again before
    anything is done with them. The binding its row saved, or its original prompt was proven to carry, names the exact
    question, revision, wave, seat and frozen rights; the row's one token names the START as it was sent (never a waited
    pass's projection of it) and the run bound to it, on the owned engine, in review custody that names the admitting
    store. The rights asked, granted and enforced agree. A writable seat's records name one checking copy of one reviewed
    root; who holds that copy now is asked under its own lock when its evidence is taken. The run succeeded, and its
    retained terminal observation names it and carries the complete text: a preview, a withheld content and the engine's
    own summary are not that final."""
    from ouroboros.delegate_containment import _widened_access, granted_shape
    from ouroboros.delegate_custody_current import run as custody_run
    from ouroboros.delegate_custody_usage import summary_of
    from ouroboros.delegate_invocation import read_review_invocation
    from ouroboros.execution_domain import is_bound_ref, recorded_ref
    from ouroboros.review_dispatch import (
        invocation_mismatch,
        recorded_binding_conflicts,
        recorded_invocation_tokens,
        review_operation_binding,
    )
    from ouroboros.review_operation import controller_state, operation_stop_state
    from ouroboros.review_pause import _ask_stop
    from ouroboros.review_seat_outcome import complete_session_primary_text, retained_terminal_detail
    from ouroboros.review_session_custody import recorded_review_shape

    usage, operation_id = row.get("usage") or {}, str(row["operation_id"])
    root_task = str((request.reconciliation_identity or {}).get("root_task_id") or request.task_id)

    def stopped():
        _ask_stop(stop)
        states = (operation_stop_state(root, task, propagate_busy=True) for task in {request.task_id, root_task})
        return next((f"stop_{state}" for state in states if state), "")

    if controller_state(usage.get("review_controller")) != "dead":
        return None, "controller_not_proven_dead"
    if reason := stopped():
        return None, reason
    tokens = recorded_invocation_tokens(row)
    start = (read_review_invocation(root, operation_id, slot.slot_id, next(iter(tokens)), None, strict=True)
             if len(tokens) == 1 else None)
    run = custody_run(root, run_id)
    identity = {"task_id": request.task_id, "surface": request.surface, "slot_id": slot.slot_id,
                "operation_id": operation_id, "root_task_id": root_task}
    if (start is None or run is None or not row.get("recovery_binding")
            or recorded_binding_conflicts(row["recovery_binding"], review_operation_binding(request, slot, operation_id))
            or invocation_mismatch(start, identity, tokens) or (start.get("state"), start.get("run_id")) != ("started", run_id)
            or {row.get("delegated_run_id"), usage.get("delegated_run_id")} - {None, "", run_id}
            or (run.run_id, run.invocation_id, run.task_id, run.root_task_id, run.review_slot_id)
            != (run_id, start["invocation_id"], request.task_id, root_task, slot.slot_id)):
        return None, "run_not_bound"
    if is_bound_ref(recorded_ref(start)) or is_bound_ref(recorded_ref(run)):
        return None, "engine_not_local"
    if not run.review_owned:
        return None, "run_not_review_owned"
    if not run.daemon_store_id or {start.get("daemon_store_id"), start.get("handshake_store_id")} - {
            None, "", run.daemon_store_id}:
        return None, "store_not_proven"
    body, granted = start.get("request") or {}, granted_shape(run)
    if granted != recorded_review_shape(body) or granted.access != (slot.session_access or "readonly"):
        return None, "access_not_proven"
    copy = (run.authority_source, run.execution_root, run.target_root)
    if granted.investigation and (not all(copy) or copy != (
            start.get("authority_source"), start.get("execution_root"), start.get("target_root")) or copy[1:] != (
            (body.get("execution") or {}).get("workspaceRoot"), (body.get("scope") or {}).get("root"))):
        return None, "checking_copy_not_proven"
    if run.terminal_state != "succeeded":
        return None, f"run_{run.terminal_state or 'unfinished'}"
    source = run.terminal_source
    if not source.get("sha256"):
        return None, "terminal_source_absent"
    detail = (retained_terminal_detail(root, request.task_id, run_id, "succeeded", source, require_name=True)
              if source.get("task_id") in (None, "", request.task_id) else None)
    if detail is None:
        return None, "terminal_source_foreign"
    summary, primary = summary_of(detail), detail.get("primaryOutput")
    if summary.get("contentWithheld"):
        return None, "final_withheld"
    if not summary.get("effectiveAccess") or _widened_access(detail, granted.access):
        return None, "access_not_proven"
    if not (isinstance(primary, dict) and primary.get("truncated") is False and complete_session_primary_text(primary)):
        return None, "final_not_whole"
    reason = stopped()
    return (None, reason) if reason else ((detail, start), "")
