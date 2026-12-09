"""Causal owner-death reconciliation for process-local review workers. The write that records a proven death settles
the dead owner's attempt rows with what is proven (``_settle_lost_rows``, each seat's producer outcome read by
``durable_outcome``), and the ledger record the wave opened at its reservation (``review_change_custody.opened_reservation``)
closes from those rows through the left-wave reducer (``review_pause``), which owns the seat projection; a paid wave the
death closes with an answer kept is owed its late mark before that write (``_owe_closed_wave``). The same owner
reading tells which held paid waves nobody can collect any more: the late-review replay hands each to that reducer
(``settle_uncollected_reviews``), and a resumed task's restore notice names its own (``held_review_notice``). This module reads ``review_operation`` and ``review_pause``; only the pure collection
asks it back, at call time, whether an attempt's owner still holds an unreached seat (``reservation_stands``)."""

from __future__ import annotations

import logging
import os
import pathlib
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator, Set, Tuple


log = logging.getLogger(__name__)


def stamp_paid_review_owner(attempt: Any, *, paid: bool) -> None:
    """Bind an attempt whose reviewer workers this process owns (a reserved roster, paid or not yet)
    to the current process custody owner; ``paid`` False with no reservation binds nothing."""
    if not paid or int(getattr(attempt, "review_owner_pid", 0) or 0) > 0:
        return
    from ouroboros.process_custody import current_custody_session_id

    attempt.review_owner_session_id = str(current_custody_session_id() or "")
    attempt.review_owner_pid = os.getpid()


# Opening a preflight record is not an answered look; review_ledger decides which one heads its checkout.
OPENED_SURFACES = {"change": "review_change", "preflight": "review_change",
                   "result": "review_result", "skill": "review_skill"}


_UNSENT = "its process ended before this wave's write-ahead paid stamp: no seat was sent"


_DURABLY_TERMINAL = frozenset({"settled", "late_settled", "not_dispatched"})


def reservation_stands(attempt: Any, operation: str, retry_key: str) -> bool:
    """Whether ``attempt`` proves that its own reserved ``operation``, with nothing durable yet, is not lost. Its owner may
    still reach it: another process until proven gone; this one, which knows its workers, until paid and then only while
    it runs the wave. A dead owner's opened wave without the write-ahead paid stamp sent nothing: its row stands for the $0
    close below. No attempt, no recorded owner or a foreign operation proves nothing."""
    from ouroboros.review_operation import attempt_owner_controller, controller_state
    from ouroboros.review_state_custody import _attempt_review_roster_rows, _local_wave_live

    if int(getattr(attempt, "review_owner_pid", 0) or 0) <= 0 or operation not in {
            str(row.get("operation_id") or "") for row in _attempt_review_roster_rows(attempt)}:
        return False
    owner = attempt_owner_controller(attempt)
    life = controller_state(owner) if owner else "dead"
    if not attempt.paid:
        return life != "dead" or attempt.tool_name in OPENED_SURFACES.values()
    return _local_wave_live(retry_key) if life == "local" else life != "dead"


def read_seat_outcome(ledger: pathlib.Path, attempt: Any, row: Dict[str, Any]) -> Tuple[Dict[str, Any] | None, str]:
    """``(outcome, unread)`` for a seat its attempt row still holds open: the producer's own retained outcome under the
    seat's recorded assignment (``review_operation.recover_review_producer``, read as ``review_pause._left_roster_settled``
    reads it), the very actor its wave's collection merges, terminal under the row's own operation. Local reads only,
    never a send, a join or a remote poll. ``unread`` names saved bytes this read could not read now (an ``OSError``
    other than a missing file): a gap a later read may close, never a loss. Otherwise ``(None, "")`` for a missing,
    differently bound, lost or still running outcome."""
    from dataclasses import asdict

    from ouroboros.review_operation import recorded_review_assignment, recover_review_producer

    surface, own = row["surface"], {key: value for key, value in row.items() if key != "surface"}
    try:
        request, slot = recorded_review_assignment(
            ledger, task_id=str(attempt.task_id or ""), surface=surface, row=own,
            retry_key=str(attempt.review_retry_key or ""), root_task_id=str(attempt.root_task_id or ""),
            review_contract=str(attempt.review_contract_fingerprint or ""))
        actor = recover_review_producer(ledger, request, slot, own, raise_unread=True)
    except OSError as exc:
        if not isinstance(exc, FileNotFoundError):
            return None, f"{type(exc).__name__}: {exc}"
        return None, ""
    except Exception:
        log.debug("review seat %s: its durable outcome does not hold; the row stays held", own.get("slot_id"),
                  exc_info=True)
        return None, ""
    if (actor is None or str(actor.operation_state or "") not in _DURABLY_TERMINAL
            or str(actor.operation_id or "") != str(own.get("operation_id") or "")):
        return None, ""
    return {**asdict(actor), "surface": surface, "slot_id": str(own.get("slot_id") or own.get("slot") or "")}, ""


def durable_outcome(ledger: pathlib.Path, attempt: Any, row: Dict[str, Any]) -> Dict[str, Any] | None:
    """The terminal outcome alone (``read_seat_outcome``); an unread one is ``None`` here, so its row stays held. A dead
    owner's settlement and a deferred row's (``review_change_custody.settled_seats``) read it, below the left-wave reducer."""
    return read_seat_outcome(ledger, attempt, row)[0]


def _retained_outcomes(root: pathlib.Path, attempts: Iterable[Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """By operation, the outcome each open tokenless seat of these paid opened-surface attempts retained with its
    producer, and the cause for each whose saved bytes could not be read now (``read_seat_outcome``: local reads under
    its recorded assignment, never a send or a remote read). Their owner is proven dead, so a read outcome is final;
    read outside every lock, for the write that records the death."""
    from ouroboros import review_pause
    from ouroboros.review_custody import _row_is_pending

    outcomes: Dict[str, Dict[str, Any]] = {}
    unread: Dict[str, str] = {}
    for attempt in attempts:
        if attempt.paid and attempt.tool_name in OPENED_SURFACES.values():
            for surface, _slot_id, row in review_pause._left_rows(attempt):
                if _row_is_pending(row) and not str(row.get("pending_invocation_id") or "").strip():
                    outcome, cause = read_seat_outcome(root, attempt, {**row, "surface": surface})
                    if outcome:
                        outcomes[str(row.get("operation_id") or "")] = outcome
                    elif cause:
                        unread[str(row.get("operation_id") or "")] = cause
    return outcomes, unread


def _settle_lost_rows(attempt: Any, outcomes: Dict[str, Dict[str, Any]], unread: Dict[str, str] | None = None) -> None:
    """In the very write that records its owner's death, an opened-surface attempt's rows take what is proven (#3418):
    before the fail-closed write-ahead paid stamp nothing was sent (each seat a known $0); a paid seat that death closed
    keeps the outcome its producer retained under its own operation, else its loss. A seat whose saved outcome could not
    be read now (``unread``) is neither: its row stays an open gap (``custody_lost``, late) that the wave's collection by
    reference reads at $0 once the bytes read, while the attempt itself stays closed, with no worker said to be live.
    Every later reader of the row (a Continue read, a restart's duty, the record's close) then reads the same seat."""
    from ouroboros.review_custody import _row_is_pending
    from ouroboros.review_operation import UNREAD_OUTCOME
    from ouroboros.review_state_custody import _attempt_review_roster_rows

    if attempt.tool_name not in OPENED_SURFACES.values():
        return
    kept = lost = gaps = 0
    for row in _attempt_review_roster_rows(attempt):
        if not attempt.paid and not _row_is_pending(row):
            if "not_dispatched" not in (str(row.get("status") or ""), str(row.get("operation_state") or "")):
                row.update(status="not_dispatched", operation_state="not_dispatched", failure_code="", error=_UNSENT,
                           reported_cause=_UNSENT, late_result_pending=False)  # a typed refusal keeps its own words
            if row.get("cost_usd") is None:
                row["cost_usd"] = 0.0
        elif row.get("failure_code") == "process_local_review_worker_lost":
            operation = str(row.get("operation_id") or "")
            if outcome := outcomes.get(operation):
                row.update({key: value for key, value in outcome.items() if key != "surface"})
                kept += 1
            elif cause := (unread or {}).get(operation):
                words = f"its producer's saved outcome could not be read now ({cause}); a read by reference retries at $0"
                row.update(status="error", operation_state="custody_lost", late_result_pending=True,
                           failure_code=UNREAD_OUTCOME, error=words, reported_cause=words)
                gaps += 1
            else:
                lost += 1
    if not attempt.paid:
        attempt.block_details = "The review owner process ended before the write-ahead paid stamp; no seat was sent."
    elif (kept or gaps) and not attempt.late_result_pending:  # "every worker was lost" no longer holds for this row
        attempt.block_details = (f"The review owner process was confirmed dead; {kept} seat(s) kept the outcome their "
                                 f"producer saved, {gaps} seat(s) keep a saved outcome not readable yet and {lost} "
                                 "worker(s) were lost. This attempt has no verdict of its own; its wave record carries "
                                 "the kept seats and stays open for the unread ones.")


def _close_opened_records(root: pathlib.Path, attempts: Iterable[Any]) -> None:
    """The record each of these closed attempts opened at its reservation, at any revision while a seat of it is open (a
    collector's or the wave's own revision leaves its closed seats as they are), settled from the attempt's own rows as
    its owner's death wrote them (``_settle_lost_rows``), never a send or a remote read; a seat still recoverable stays
    open. A record that cannot be closed here stays open for a collection by its reference, which reads those rows."""
    from ouroboros import review_ledger as ledger
    from ouroboros import review_pause
    from ouroboros.review_custody import _row_is_pending

    for attempt in attempts:
        try:
            opened = (ledger.load_record(root, attempt.review_record_id) or {}
                      if attempt.tool_name in OPENED_SURFACES.values() else {})
            if not any(map(ledger.seat_open, opened.get("rows") or ())):
                continue
            seats = [review_pause._left_seat(surface, slot_id, row, row)
                     for surface, slot_id, row in review_pause._left_rows(attempt) if not _row_is_pending(row)]
            review_pause._settle_left_record({"record_id": attempt.review_record_id, "task_id": attempt.task_id,
                                              "retry_key": attempt.review_retry_key, "canonical_root": str(root),
                                              "drive_root": str(root)}, seats, final=False)
        except Exception:
            log.warning("review record %s of a dead owner stays open", attempt.review_record_id, exc_info=True)


def _recoverable_review_invocations(drive_root: pathlib.Path) -> Dict[str, str]:
    """Unique durable delegated tokens keyed by their reserved operation."""
    from ouroboros import delegate_custody
    from ouroboros.delegate_custody_current import snapshot

    # ONE store read: the pending invocations and the held runs, whose rows carry the
    # START_REQUESTED event that minted them (no chain fold per worker death).
    view = snapshot(drive_root, closed=False)
    candidates: Dict[str, Set[str]] = {}
    records = [(record, str(record.get("invocation_id") or "")) for record in view["pending"]]
    for run in delegate_custody.open_runs(drive_root, state=view["state"]):
        token = str(getattr(run, "invocation_id", "") or "")
        if token and getattr(run, "request_event", None):
            records.append((delegate_custody._request_facts(drive_root, run.request_event), token))
    for record, token in records:
        operation_id = str(record.get("operation_id") or "")
        if (
            operation_id
            and token
            and str(record.get("surface") or "")
            in {"multi_model_review", "scope_review"}
        ):
            candidates.setdefault(operation_id, set()).add(token)
    return {
        operation_id: next(iter(tokens))
        for operation_id, tokens in candidates.items()
        if len(tokens) == 1
    }


@contextmanager
def _locked_review_state(root: pathlib.Path) -> Iterator[Any]:
    from ouroboros import review_state

    lock_fd = review_state.acquire_review_state_lock(root)
    if lock_fd is None:
        raise TimeoutError(f"Could not acquire review state lock for {root}")
    try:
        yield review_state._load_state_unlocked(root, strict_attempt_authority=True)
    finally:
        review_state.release_review_state_lock(root, lock_fd)


def _reconcile_review_owners(
    root: pathlib.Path, owner_is_dead: Callable[[Any], bool], *, expire_unpaid: bool = False,
) -> Dict[str, Any]:
    """Discover once per death batch, then mutate only the current locked state."""
    from ouroboros import review_state

    def eligible_pids(state: Any) -> set[int]:
        return {
            int(item.review_owner_pid) for item in state.attempts
            if int(getattr(item, "review_owner_pid", 0) or 0) > 0
            and review_state._attempt_has_active_review_custody(item)
            and owner_is_dead(item)
        }

    with _locked_review_state(root) as state:
        dead_pids = eligible_pids(state)
        if not dead_pids:
            expired = state.expire_stale_attempts() if expire_unpaid else []
            if expired:
                review_state._save_state_unlocked(root, state)
            return {"reconciled": [], "expired": expired}
        owned = [item for item in state.attempts if int(getattr(item, "review_owner_pid", 0) or 0) in dead_pids
                 and review_state._attempt_has_active_review_custody(item)]

    # Archive I/O must not hold the review-state lock. A concurrent checkpoint
    # or late result owns its current row; never write this earlier view back.
    recoverable = _recoverable_review_invocations(root)
    retained, unread = _retained_outcomes(root, owned)
    with _locked_review_state(root) as state:
        stamp = review_state._utc_now()
        reconciled = state.reconcile_process_local_review_custody_after_owner_loss(
            now_ts=stamp, recoverable_invocations=recoverable,
            confirmed_dead_owner_pids=dead_pids & eligible_pids(state),
        )
        for attempt in reconciled:
            _settle_lost_rows(attempt, retained, unread)
        if not all(_owe_closed_wave(root, attempt) for attempt in reconciled):
            log.warning("a dead review owner's closed wave could not be owed; its attempts stay held for the next pass")
            return {"reconciled": [], "expired": []}
        expired = state.expire_stale_attempts(now_ts=stamp) if expire_unpaid else []
        if reconciled or expired:
            review_state._save_state_unlocked(root, state)
    _close_opened_records(root, reconciled)
    return {"reconciled": reconciled, "expired": expired}


def _owe_closed_wave(root: pathlib.Path, attempt: Any) -> bool:
    """A paid wave its owner's death closes while a seat of it kept an answer or a saved outcome not read yet: its duty,
    written before the save that drops its custody (after it, nothing would name the wave), the one a derived wave would
    get (``_uncollected_duty``), kept beside any duty already owed (``replace=False``) under its dead owner. ``False``
    when it could not be written (its record or the store unreadable); a wave still held, or with nothing kept, owes
    nothing here."""
    from ouroboros import review_pause, review_state
    from ouroboros.late_review_marks import owe_after_end  # D06->D15 is lazy-only
    from ouroboros.review_operation import attempt_owner_controller

    surface = next((name for name, tools in review_pause._LEFT_TOOLS.items() if attempt.tool_name in tools), "")
    if (not attempt.paid or not surface or not attempt.review_retry_key or review_state._attempt_has_active_review_custody(attempt)
            or not any(map(review_pause._kept_answer, review_state._attempt_review_roster_rows(attempt)))):
        return True
    from ouroboros.review_checking_prune import _PSEUDO_SEAT_OWNERS

    try:
        record = _uncollected_duty(root, attempt, surface, "buyer_ended" if attempt.task_id in _PSEUDO_SEAT_OWNERS else "task_ended")
        return owe_after_end(root, review_pause._left_mark_id(record), {"left_review": record,
                             "controller": attempt_owner_controller(attempt)}, replace=False)
    except Exception:
        log.warning("review %s of a dead owner: its duty could not be written", attempt.review_retry_key, exc_info=True)
        return False


def _uncollected_duty(drive_root: Any, attempt: Any, surface: str, reason: str) -> Dict[str, Any]:
    """The ``left_review`` facts of a paid wave its author can no longer collect (``left="uncollected"``): its own
    tool, attempt and record, why (``reason``, the mark's words), when it was bought, and the operations an explicit
    continuation made current, read from its record. Its key, for the derived pass and an owner's death alike: a wave is
    its panel record when it has one, else its attempt number, so a change, result or skill wave with a record is
    attempt 0, as every author writer of those surfaces keys it, and a commit wave or one with no record keeps its own."""
    from ouroboros import review_pause
    from ouroboros.review_continuation import continued_operations

    record_id = str(attempt.review_record_id or "")
    record = {"surface": surface, "task_id": str(attempt.task_id or ""),
              "attempt": 0 if record_id and surface != "commit" else int(attempt.attempt or 0),
              "record_id": record_id, "retry_key": str(attempt.review_retry_key or ""),
              "tool_name": attempt.tool_name, "left": "uncollected", "reason": reason,
              "bought": str(attempt.started_ts or attempt.ts or ""), "unknown_seats": 0,
              "drive_root": str(drive_root), "canonical_root": str(drive_root)}
    continued = continued_operations(review_pause._left_record(record))
    return {**record, **({"continued": continued} if continued else {})}


def settle_uncollected_reviews(drive_root: Any, owed_rows: Dict[str, Any], *, stop: Any = None) -> Dict[str, int]:
    """The late-review duty no row names (``late_review_marks.replay_owed_late_reviews`` passes the rows it read): every
    paid wave the canonical review state still holds, with a retry key, that no owed row names (a duty or a publication
    kept owed, by surface, attempt task, retry key and its record or number, never by mark id: ``_wave_named``) and whose
    author can no longer collect it (``_uncollected_reason``) goes to its producer, ``review_pause.settle_left_review``, as the duty its author never
    wrote (``left="uncollected"``, its owner process as controller). The read at the start only selects: at its turn
    such a wave's own row is read again, and it goes on, its duty built from that row, only while the row still holds
    custody and no owed row names it now (its author, or another writer, settled or named it meanwhile). Nothing is
    written for it here: the wave's own mark, or its typed closure, ends the derivation. A commit attempt kept on a
    separate task drive is not read here. Stop is asked between waves; ``{settled, waiting, failed}`` counts."""
    from ouroboros import review_pause, store
    from ouroboros.late_review_marks import OWED_SET  # D06->D15 is lazy-only
    from ouroboros.review_operation import attempt_owner_controller
    from ouroboros.review_state import _attempt_has_active_review_custody, _load_state_unlocked
    from ouroboros.review_state_records import _attempt_identity_tuple

    report = {"settled": 0, "waiting": 0, "failed": 0}
    named = set(filter(None, map(_wave_named, owed_rows.values())))
    try:
        attempts = _load_state_unlocked(pathlib.Path(drive_root)).get_active_attempts()
    except Exception:
        log.warning("held review attempts are unreadable; their late reviews wait", exc_info=True)
        return report
    for attempt in attempts:
        if stop is not None and stop():
            break
        surface = next((name for name, tools in review_pause._LEFT_TOOLS.items() if attempt.tool_name in tools), "")
        if not attempt.paid or not (surface and attempt.task_id and attempt.review_retry_key) or _naming(surface, attempt) & named:
            continue
        owner = attempt_owner_controller(attempt)
        reason = _uncollected_reason(drive_root, attempt, owner)
        if not reason:
            continue
        try:
            fresh = next((row for row in _load_state_unlocked(pathlib.Path(drive_root)).attempts
                          if _attempt_identity_tuple(row) == _attempt_identity_tuple(attempt)), None)
            if fresh is None or not _attempt_has_active_review_custody(fresh):
                continue
            with store.open_store(drive_root, write=False) as txn:
                if _naming(surface, fresh) & set(filter(None, map(_wave_named, txn.set_rows(OWED_SET).values()))):
                    continue
            status = review_pause.settle_left_review(drive_root, {"left_review": _uncollected_duty(
                drive_root, fresh, surface, reason), "controller": owner}, stop=stop)
        except Exception:
            log.warning("held review %s of task %s keeps its custody", attempt.review_retry_key, attempt.task_id, exc_info=True)
            status = "failed"
        report["settled" if status in ("saved", "unchanged", "collected") else "failed" if status == "failed" else "waiting"] += 1
    return report


def _naming(surface: str, attempt: Any) -> Set[Tuple[Any, ...]]:
    """The keys an owed row names ``attempt``'s wave by (``_wave_named``): its attempt number, or attempt 0 with its
    record."""
    wave = (surface, str(attempt.task_id or ""), str(attempt.review_retry_key or ""))
    return {(*wave, int(attempt.attempt or 0), ""), (*wave, 0, str(attempt.review_record_id or ""))}


def _wave_named(row: Dict[str, Any]) -> Any:
    """``(surface, attempt task, retry key, attempt number, record id)`` of the wave an owed row names: its duty's, or,
    for a publication kept owed (``record``), its subject's. An attempt-0 key names its wave by its record, any other by
    its attempt number alone. ``None`` when it names no left wave."""
    from ouroboros import review_pause

    duty, frozen = row.get("left_review"), row.get("record")
    if isinstance(duty, dict) and duty.get("task_id"):
        wave, named = (str(duty.get("surface") or ""), review_pause._left_task_id(duty)), duty
    else:
        named = frozen.get("subject") if isinstance(frozen, dict) else None
        surface = next((left for left, mark in review_pause._LEFT_SURFACES.items() if isinstance(named, dict)
                        and mark == frozen.get("surface") and named.get("retry_key")), "")
        if not surface:
            return None
        wave = (surface, str(frozen.get("task_id") or ""))
    attempt = int(named.get("attempt") or 0)
    return (*wave, str(named.get("retry_key") or ""), attempt, "" if attempt else str(named.get("record_id") or ""))


def held_review_notice(roots: Iterable[Any], task_id: str) -> str:
    """The resumed task's own paid waves review custody still holds outside this process, as facts for its restore
    notice: each wave's surface, attempt number and when it was bought, then what happens to one it does not collect.
    No other task's wave (a predecessor's included) is named; nothing is launched, parked or woken, and no call is
    prescribed. ``""`` when there is none or it cannot be read."""
    from ouroboros import review_pause
    from ouroboros.review_operation import attempt_owner_controller, controller_state
    from ouroboros.review_state import load_state

    lines = []
    for root in dict.fromkeys(str(root) for root in roots if root):
        try:
            for attempt in load_state(pathlib.Path(root)).get_active_attempts():
                surface = next((name for name, tools in review_pause._LEFT_TOOLS.items() if attempt.tool_name in tools), "")
                owner = attempt_owner_controller(attempt)
                if (not task_id or not attempt.paid or not surface or str(attempt.task_id or "") != task_id
                        or (owner is not None and controller_state(owner) == "local")):
                    continue
                lines.append(f"\n- the paid {surface} review, attempt #{attempt.attempt}, bought "
                             f"{attempt.started_ts or attempt.ts or 'at a time not recorded'}")
        except Exception:
            log.debug("held review waves of %s unreadable at %s", task_id, root, exc_info=True)
    return ("" if not lines else "\n[Review custody] Paid reviews of this task that this process does not hold are still "
            "in review custody; nothing was committed or applied, and nothing continues by itself:" + "".join(lines)
            + "\nA wave this task does not collect is delivered as a late-review mark in the room the work came from "
            "after the task ends.")


def _uncollected_reason(drive_root: Any, attempt: Any, owner: Any) -> str:
    """Why the author of a held paid wave can no longer collect it, else ``""``: the two pseudo-owners only once their
    owner process is proven gone, whatever task row bears their name (``buyer_ended``); a real task once its terminal
    status is recorded and every recorded Continue of it ended (``task_ended``); any other wave with no task row once its
    owner process is proven gone (``buyer_ended``). An unknown owner, an unreadable row and a living task keep it held."""
    from ouroboros.late_review_marks import ended_task_row  # D06->D15 is lazy-only
    from ouroboros.owner_continue import continued_by_binding
    from ouroboros.review_checking_prune import _PSEUDO_SEAT_OWNERS
    from ouroboros.review_operation import controller_state
    from ouroboros.task_results import load_task_result

    task_id = str(attempt.task_id or "")
    gone = isinstance(owner, dict) and controller_state(owner) == "dead"
    if task_id in _PSEUDO_SEAT_OWNERS:
        return "buyer_ended" if gone else ""
    row, seen = ended_task_row(drive_root, task_id), {task_id}
    while row is not None and (successor := str(continued_by_binding(row).get("successor_task_id") or "")) not in seen | {""}:
        seen.add(successor)
        row = ended_task_row(drive_root, successor)
    if row is not None:
        return "task_ended"
    if len(seen) > 1 or not gone:
        return ""  # a Continue of it lives (or reads unknown), or its owner may still collect it
    try:
        return "" if load_task_result(drive_root, task_id, strict=True) else "buyer_ended"
    except Exception:
        return ""


def reconcile_review_custody_on_process_start(drive_root: pathlib.Path) -> Dict[str, Any]:
    """Settle only review owners proven dead from an older server generation."""
    from ouroboros.platform_layer import pid_is_alive
    from ouroboros.process_custody import current_custody_session_id

    current_session = str(current_custody_session_id() or "")
    return _reconcile_review_owners(
        pathlib.Path(drive_root),
        lambda item: bool(item.review_owner_session_id)
        and item.review_owner_session_id != current_session
        and not pid_is_alive(int(item.review_owner_pid)),
        expire_unpaid=True,
    )


def reconcile_review_custody_after_confirmed_process_death(
    drive_root: pathlib.Path,
    owner_pid: int,
) -> Dict[str, Any]:
    """Settle tokenless review rows owned by one process confirmed dead."""
    return reconcile_review_custody_after_confirmed_process_deaths(drive_root, {int(owner_pid or 0)})


def reconcile_review_custody_after_confirmed_process_deaths(
    drive_root: pathlib.Path, owner_pids: set[int],
) -> Dict[str, Any]:
    """Settle one confirmed-dead batch without replaying history per worker."""
    pids = {int(pid) for pid in owner_pids if int(pid) > 0}
    if not pids:
        return {"reconciled": [], "expired": []}
    return _reconcile_review_owners(
        pathlib.Path(drive_root), lambda item: int(item.review_owner_pid) in pids,
    )


def reconcile_confirmed_dead_review_owner(
    drive_root: pathlib.Path,
    owner_pid: int,
) -> None:
    """Fail softly after a caller has proved this exact process dead."""
    reconcile_confirmed_dead_review_owners(drive_root, {int(owner_pid or 0)})


def reconcile_confirmed_dead_review_owners(drive_root: pathlib.Path, owner_pids: set[int]) -> None:
    """Fail softly without discarding unresolved review custody."""
    try:
        reconcile_review_custody_after_confirmed_process_deaths(drive_root, owner_pids)
    except Exception:
        # State admission remains fail-closed if this write cannot complete; a
        # later retry sees the active paid attempt instead of buying a duplicate.
        log.warning(
            "Failed to reconcile review custody for dead worker pids %s",
            sorted(owner_pids),
            exc_info=True,
        )
