"""Causal owner-death reconciliation for process-local review workers. The write that records a proven death settles
the dead owner's attempt rows with what is proven (``_settle_lost_rows``, each seat's producer outcome read by
``read_seat_outcome``), and the ledger record the wave opened at its reservation (``review_change_custody.opened_reservation``)
closes from those rows through the left-wave reducer (``review_pause``), which owns the seat projection; a paid wave the
death closes with an answer kept is owed its late mark before that write (``_owe_closed_waves``). The same owner
reading tells which held paid waves nobody can collect any more: the late-review replay hands each to that reducer
(``settle_uncollected_reviews``), and a resumed task's restore notice names its own (``held_review_notice``). This module reads ``review_operation`` and ``review_pause``; only the pure collection
asks it back, at call time, whether an attempt's owner still holds an unreached seat (``reservation_stands``), and that
reducer, as it composes a late mark, what a seat closed stopped kept in its own receipt (``recover_stop_words``)."""

from __future__ import annotations

import logging
import os
import pathlib
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple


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


def read_seat_outcome(ledger: pathlib.Path, attempt: Any, row: Dict[str, Any], *, wait: Dict[str, Any] | None = None,
                      stop: Any = None) -> Tuple[Dict[str, Any] | None, str]:
    """``(outcome, unread)`` for a seat its attempt row still holds open: the producer's own retained outcome under the
    seat's recorded assignment (``review_operation.recover_review_producer``, read as ``review_pause._left_roster_settled``
    reads it), the very actor its wave's collection merges, terminal under the row's own operation. Local reads only,
    never a send, a join or a remote poll. ``unread`` names saved bytes this read could not read now (an ``OSError``
    other than a missing file, or a store that could not serve now, ``StoreError``): a gap a later read may close, never
    a loss. Otherwise ``(None, "")`` for a missing, differently bound, lost or still running outcome. The assignment is
    opened once: both reads share one verified ``wait`` (a late duty's own, kept across its passes, or this call's), so
    the receipt's check reads only the prompt's manifest. ``stop`` is asked between the two reads; Stop raises."""
    from dataclasses import asdict

    from ouroboros import review_pause
    from ouroboros.review_operation import recorded_review_assignment, recover_review_producer
    from ouroboros.store import StoreError

    surface, own = row["surface"], {key: value for key, value in row.items() if key != "surface"}
    wait = {} if wait is None else wait
    try:
        request, slot = recorded_review_assignment(
            ledger, task_id=str(attempt.task_id or ""), surface=surface, row=own,
            retry_key=str(attempt.review_retry_key or ""), root_task_id=str(attempt.root_task_id or ""),
            review_contract=str(attempt.review_contract_fingerprint or ""), wait=wait)
        review_pause._ask_stop(stop)  # before the receipt, the next material read
        actor = recover_review_producer(ledger, request, slot, own, raise_unread=True, wait=wait)
    except review_pause._StopAsked:
        raise
    except (OSError, StoreError) as exc:
        if isinstance(exc, FileNotFoundError):
            return None, ""
        return None, f"{type(exc).__name__}: {exc}"
    except Exception:
        log.debug("review seat %s: its durable outcome does not hold; the row stays held", own.get("slot_id"),
                  exc_info=True)
        return None, ""
    if (actor is None or str(actor.operation_state or "") not in _DURABLY_TERMINAL
            or str(actor.operation_id or "") != str(own.get("operation_id") or "")):
        return None, ""
    return {**asdict(actor), "surface": surface, "slot_id": str(own.get("slot_id") or own.get("slot") or "")}, ""


_UNVOTED_KEYS = {"stopped": "partial_output", "paired": "paired_output"}


def _collected_outcome(collected: Dict[str, Dict[str, Any]] | None, key: Tuple[Any, Any, str]) -> Dict[str, Any] | None:
    """The outcome this pass's own collection already verified for exactly this seat (``recover_stop_words``'s
    ``collected``): terminal, under the same surface, slot and operation; anything else is no receipt and is read."""
    outcome = (collected or {}).get(key[2]) if key[2] else None
    if (not isinstance(outcome, dict) or str(outcome.get("operation_id") or "") != key[2]
            or str(outcome.get("operation_state") or "") not in _DURABLY_TERMINAL
            or outcome.get("surface") != key[0] or outcome.get("slot_id") != key[1]):
        return None
    return outcome


def _unproven_stop(seat: Dict[str, Any]) -> bool:
    """A settled failed seat whose row cannot say whether its run stopped: an engine code and its diagnostic text, but
    none of the typed facts ``unvoted_shape`` reads (an older parser dropped the usage that carried them)."""
    from ouroboros.review_seat_outcome import UNREAD_OUTCOME, unvoted_shape

    usage = seat.get("usage") or {}
    return (not unvoted_shape(seat) and seat.get("status") in {"error", "interrupted"} and isinstance(usage, dict)
            and str(seat.get("failure_code") or "") not in {"", "provider_outcome_unknown", UNREAD_OUTCOME}
            and str(seat.get("operation_state") or "settled") in {"settled", "late_settled"}
            and not seat.get("late_result_pending") and not {"partial_output", "paired_output", "review_run_state"} & set(usage))


def _stopped_receipt(outcome: Dict[str, Any] | None, failure_code: Any) -> bool:
    """Whether a seat's verified receipt records a stop of this very failure: its typed stop under the same code."""
    from ouroboros.review_seat_outcome import STOPPED_RUN_CODES, stopped_run_state

    return (bool(outcome) and outcome.get("status") in {"error", "interrupted"} and outcome.get("failure_code") == failure_code
            and bool(failure_code in STOPPED_RUN_CODES or stopped_run_state(outcome.get("usage"))))


def recover_stop_words(ledger: pathlib.Path, attempt: Any, seats: List[Dict[str, Any]], stop: Any = None, *,
                       wait_for: Callable[[str], Dict[str, Any]] | None = None,
                       frozen_rows: Iterable[Tuple[str, str, Dict[str, Any]]] | None = None,
                       collected: Dict[str, Dict[str, Any]] | None = None) -> List[Dict[str, Any]]:
    """A late mark's ``seats`` (``review_pause.ended_left_review``): a closed seat that voted nothing and whose row kept
    none of its masked words (an earlier version closed it before keeping them) takes them from its own receipt, read
    once as its collection reads it (``read_seat_outcome``): a stopped seat its partial words or their named gap
    (``stopped_partial``), only for that same stop, and a pair read without a combined verdict both its texts
    (``paired_output``). Only that copy is added, voting nothing; the seat's row and its record stay as they are. A
    stop's gap a later read may still fill (``retry: transient``, a live run's output that did not read in time) is the
    same read owed again (``review_session_custody.reread_stopped_output``: an engine read, never a send, sharing the
    seat's verified wait; its answer is the words or a final named gap, never a transient gap kept as final). A
    receipt or read that does not succeed now raises ``OSError``, so the pass fails and its duty stays owed; a missing
    or differently bound one leaves the seat as it was (#3813). A row as the parser projected it (``interrupted``,
    ``parse_failure``) is recognized alike (``unvoted_shape``); an older parser's failed row that kept only an engine
    code and its diagnostic (``_unproven_stop``) takes words only where its own receipt proves a stop of that same
    failure (``_stopped_receipt``), else it stays the ordinary error it was. ``wait_for(operation)`` is the duty's
    verified wait of that seat, kept across its passes; ``stop`` is asked before each material read; Stop raises.

    ``frozen_rows``: exact historical ``(surface, slot_id, row)`` raw rows whose lineage the caller validated apart
    (an explicit continuation's replaced operation): each is matched by its full ``(surface, slot_id, operation_id)``
    and read under its own START exactly as a current row; the attempt's current roster always wins a shared key and
    is never replaced, and a historical seat votes nothing. ``collected``: by operation, the terminal outcome this very
    pass's collection verified and bound (``read_seat_outcome``'s actor, never a wait's earlier ``settled`` identity);
    it is used as that receipt instead of reading the prompt and body again. Neither is ever persisted here."""
    from ouroboros import review_pause
    from ouroboros.review_seat_outcome import unvoted_shape
    from ouroboros.review_session_custody import reread_stopped_output

    rows = {(kind, slot, str(row.get("operation_id") or "")): row
            for kind, slot, row in (review_pause._left_rows(attempt) if attempt is not None else ())}
    historical = []
    for kind, slot, row in frozen_rows or ():
        key = kind, slot, str(row.get("operation_id") or "")
        if key not in rows:
            rows[key] = row
            historical.append({**review_pause._left_seat(kind, slot, row, row), "frozen_by": row["frozen_by"], "votes": False})
    shown = []
    for seat in (*seats, *historical):
        key = (seat.get("surface"), seat.get("slot_id"), str(seat.get("operation_id") or ""))
        usage, shape = seat.get("usage") or {}, unvoted_shape(seat)
        legacy = not shape and _unproven_stop(seat)
        shape = shape or ("stopped" if legacy else "")
        kept = usage.get(_UNVOTED_KEYS.get(shape, "")) or {}
        owed = kept.get("retry") == "transient" or not (kept.get("text") or kept.get("gap") or kept.get("final"))
        if shape and key in rows and not review_pause._seat_unknown(seat) and owed:
            review_pause._ask_stop(stop)
            wait = wait_for(key[2]) if wait_for and key[2] else {}
            outcome = _collected_outcome(collected, key)
            if outcome is None:
                outcome, unread = read_seat_outcome(ledger, attempt, {**rows[key], "surface": key[0]}, stop=stop, wait=wait)
                if unread:
                    raise OSError(f"seat {key[1]}: its receipt does not read now ({unread})")
            same = outcome and (_stopped_receipt(outcome, seat.get("failure_code")) if legacy
                                else outcome.get("failure_code") == seat.get("failure_code") if shape == "stopped"
                                else unvoted_shape(outcome) == "paired")
            words = (outcome.get("usage") or {}).get(_UNVOTED_KEYS[shape]) if same else None
            if words and words.get("retry") == "transient":
                review_pause._ask_stop(stop)  # before the engine read of the same output, with the same verified wait
                words = reread_stopped_output(ledger, outcome, wait=wait, stop=stop)
            if words:
                seat = {**seat, "usage": {**usage, _UNVOTED_KEYS[shape]: words}}
            elif kept.get("retry") == "transient":  # no receipt of this same stop owes the read now: a final gap
                seat = {**seat, "usage": {**usage, _UNVOTED_KEYS[shape]: {
                    "partial": True, "votes": False, "gap": "its own receipt no longer names this stop"}}}
        shown.append(seat)
    return shown


def with_run_answers(record, attempt, seats, settled, *, wait_for=None, stop=None):
    """Annotate the room source with masked run answers under the explicit history reader's binding and eligibility.
    A read that can heal raises so the caller retains its duty and addressed waits; the seat's outcome is unchanged."""
    from types import SimpleNamespace

    from ouroboros.review_pause import _custody_root, _left_task_id
    from ouroboros.review_seat_outcome import bound_run_answer

    kept = {(row.get("seat_id"), row.get("operation_id")): row for row in (settled or {}).get("rows") or ()
            if isinstance(row, dict)}
    raws = {(row.get("slot_id"), row.get("operation_id")): row for row in getattr(attempt, "triad_raw_results", ()) or ()
            if isinstance(row, dict)}
    ctx = SimpleNamespace(drive_root=_custody_root(record), budget_drive_root=_custody_root(record))
    shown = []
    for seat in seats:
        key = seat["slot_id"], seat.get("operation_id")
        row, answer = kept.get(key), None
        if attempt and row and not seat.get("frozen_by"):
            answer = bound_run_answer(ctx, attempt, settled, row, {**raws.get(key, {}), **seat},
                                      task_id=_left_task_id(record), stop=stop, wait=wait_for(key[1]) if wait_for else None)
        shown.append({**seat, "original_run_answer": answer} if answer else seat)
    return shown


def _death_reads_outcomes(attempt: Any) -> bool:
    """Whether the write that records its owner's death reads what its open tokenless seats retained: a paid opened
    surface's attempt, or a paid commit wave's a late duty can name (its retry key, ``_owe_closed_waves``), whose seats
    that write otherwise closes as lost workers beside the answers their producers saved (#3813)."""
    from ouroboros.review_pause import _LEFT_TOOLS

    return bool(attempt.paid and (attempt.tool_name in OPENED_SURFACES.values()
                                  or attempt.review_retry_key and attempt.tool_name in _LEFT_TOOLS["commit"]))


def _retained_outcomes(root: pathlib.Path, attempts: Iterable[Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """By operation, the outcome each open tokenless seat of these attempts (``_death_reads_outcomes``) retained with
    its producer, and the cause for each whose saved bytes could not be read now (``read_seat_outcome``: local reads
    under its recorded assignment, never a send or a remote read). Their owner is proven dead, so a read outcome is
    final; read outside every lock, for the write that records the death."""
    from ouroboros import review_pause
    from ouroboros.review_custody import _row_is_pending

    outcomes: Dict[str, Dict[str, Any]] = {}
    unread: Dict[str, str] = {}
    for attempt in attempts:
        if _death_reads_outcomes(attempt):
            for surface, _slot_id, row in review_pause._left_rows(attempt):
                if _row_is_pending(row) and not str(row.get("pending_invocation_id") or "").strip():
                    outcome, cause = read_seat_outcome(root, attempt, {**row, "surface": surface})
                    if outcome:
                        outcomes[str(row.get("operation_id") or "")] = outcome
                    elif cause:
                        unread[str(row.get("operation_id") or "")] = cause
    return outcomes, unread


def _settle_lost_rows(attempt: Any, outcomes: Dict[str, Dict[str, Any]], unread: Dict[str, str] | None = None) -> None:
    """In the very write that records its owner's death, its rows take what is proven (#3418): before an opened
    surface's fail-closed write-ahead paid stamp nothing was sent (each seat a known $0); a paid seat that death closed
    keeps the outcome its producer retained under its own operation (a commit wave's too, ``_death_reads_outcomes``),
    else its loss. A seat whose saved outcome could not be read now (``unread``) is neither: its row stays an open gap
    (``custody_lost``, late) that the wave's collection by reference reads at $0 once the bytes read, while the attempt
    itself stays closed, with no worker said to be live; a commit attempt keeps its own closing words. Every later
    reader of the row (a Continue read, a restart's duty, the record's close) then reads the same seat."""
    from ouroboros.review_custody import _row_is_pending
    from ouroboros.review_operation import UNREAD_OUTCOME
    from ouroboros.review_state_custody import _attempt_review_roster_rows

    opened = attempt.tool_name in OPENED_SURFACES.values()
    if not (opened or _death_reads_outcomes(attempt)):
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
    if not opened:
        return
    if not attempt.paid and not attempt.late_result_pending:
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


def _recoverable_review_invocations(drive_root: pathlib.Path) -> Dict[str, Set[str]]:
    """Durable delegated tokens keyed by their reserved operation; ambiguity is not absence."""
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
    return candidates


def _prepaid_start_owner_matches(start, attempt):
    session = attempt.review_owner_session_id
    return bool(session) and start.get("review_prepaid_owner") == {"pid": attempt.review_owner_pid, "session": session}


def _prepaid_checks(root, attempts, candidates):
    """Read an exact START and producer off-lock, including when the roster checkpoint never landed."""
    from ouroboros.delegate_custody import invocation_record
    from ouroboros.delegate_invocation import operation_record
    from ouroboros.review_dispatch import recorded_invocation_tokens
    from ouroboros.review_pause import _left_rows
    from ouroboros.review_seat_outcome import read_review_producer_receipt
    from ouroboros.review_state_custody import _review_roster_row_is_pending
    from ouroboros.review_state_records import _prepaid_credit_token

    checked = {}
    for attempt in attempts:
        if attempt.paid:
            continue
        for surface, slot_id, row in _left_rows(attempt):
            op = row.get("operation_id")
            if not op or not _review_roster_row_is_pending(row):
                continue
            try:
                token = _prepaid_credit_token(row)
                open_tokens = candidates.get(op, set())
                if not token:
                    if len(open_tokens) == 1:
                        token = next(iter(open_tokens))
                        start = invocation_record(root, token) or {}
                    elif not open_tokens:  # an earlier closure may have outlived its roster write
                        start = operation_record(root, op, slot_id) or {}
                        token = str(start.get("invocation_id") or "")
                    else:
                        continue
                    if (not token or not _prepaid_start_owner_matches(start, attempt)
                            or start.get("state") != ("pending" if open_tokens else "failed_definite")):
                        continue
                if (open_tokens and open_tokens != {token}) or recorded_invocation_tokens(row) - {token}:
                    continue
                if read_review_producer_receipt(root, attempt.task_id, op) is None:
                    checked[(attempt.task_id, op, slot_id)] = (surface, token)
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
                log.debug("Review seat %s keeps custody: unreadable START or producer", op, exc_info=True)
    return checked


def _close_prepaid_start(root, checks, attempt, row):
    """Under the re-read unpaid reservation, close only its own pristine START under the existing actor lock."""
    from ouroboros import delegate_custody as custody, store
    from ouroboros.review_dispatch import recorded_invocation_tokens
    from ouroboros.review_session_custody import fresh_credit_start_matches
    from ouroboros.review_state_records import _PREPAID_UNSENT, _prepaid_credit_token

    task_id, op = attempt.task_id, row.get("operation_id")
    slot_id = str(row.get("slot_id") or row.get("slot") or "")
    seat = checks.get((task_id, op, slot_id))
    if not seat or row.get("delegated_run_id"):
        return False
    surface, token = seat
    binding = dict(task_id=task_id, surface=surface, slot_id=slot_id, operation_id=op, root_task_id=attempt.root_task_id)
    try:
        ref = row.get("response_ref") or {}
        # A wait-only receipt uses a different call address. An addressed producer ref stays held even if its manifest is gone.
        if (ref and ref.get("call_id") in (None, "", f"{op}_response", f"{op}_error")
                or row.get("physical_dispatch_observed")
                or any((row.get(key) or {}).get("delegated_run_id") for key in ("usage", "usage_ref"))
                or recorded_invocation_tokens(row) - {token}
                or row.get("prepaid_credit_checkpoint") not in (None, "", token)):
            return False
        with custody.actor_decision_lock(root, task_id, wait=False), store.acquisition_budget(0):
            start = custody.invocation_record(root, token) or {}
            if not fresh_credit_start_matches(start, binding):
                return False
            if ("review_prepaid_owner" in start or _prepaid_credit_token(row) != token) and not (
                    _prepaid_start_owner_matches(start, attempt)):
                return False
            if start.get("state") == "failed_definite":  # recover a committed close whose roster write failed
                with store.open_store(root, write=False) as txn:
                    failure = (txn.get_row("custody_refused", token) or {}).get("failure") or {}
                return failure.get("type") == custody.START_UNSENT and failure.get("reason") == _PREPAID_UNSENT
            return start.get("state") == "pending" and custody.emit(root, custody.START_UNSENT, {
                **binding, "invocation_id": token, "reason": _PREPAID_UNSENT, "definite": True,
            })
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
        log.debug("Review checkpoint %s keeps custody: unsent close unconfirmed", token, exc_info=True)
        return False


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
    from ouroboros.delegate_custody_current import defer_outbox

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
    candidates = _recoverable_review_invocations(root)
    retained, unread = _retained_outcomes(root, owned)
    prepaid = _prepaid_checks(root, owned, candidates)
    with defer_outbox(), _locked_review_state(root) as state:
        stamp = review_state._utc_now()
        reconciled = state.reconcile_process_local_review_custody_after_owner_loss(
            now_ts=stamp, recoverable_invocations={op: next(iter(tokens)) for op, tokens in candidates.items() if len(tokens) == 1},
            confirmed_dead_owner_pids=dead_pids & eligible_pids(state),
            close_prepaid=lambda attempt, row: _close_prepaid_start(root, prepaid, attempt, row),
        )
        for attempt in reconciled:
            _settle_lost_rows(attempt, retained, unread)
        if not _owe_closed_waves(root, reconciled):
            log.warning("a dead review owner's closed wave could not be owed; its attempts stay held for the next pass")
            return {"reconciled": [], "expired": []}
        expired = state.expire_stale_attempts(now_ts=stamp) if expire_unpaid else []
        if reconciled or expired:
            review_state._save_state_unlocked(root, state)
    _close_opened_records(root, reconciled)
    return {"reconciled": reconciled, "expired": expired}


def _owe_closed_waves(root: pathlib.Path, attempts: Iterable[Any]) -> bool:
    """Under the caller's review-state lock, pin the exact paid rosters in one save, then write their duties before
    the caller's separate custody drop. Earlier duties stay intact. A failed write leaves the old custody findable."""
    from ouroboros import review_pause, review_state, store
    from ouroboros.late_review_marks import owe_after_end  # D06->D15 is lazy-only
    from ouroboros.review_checking_prune import _PSEUDO_SEAT_OWNERS
    from ouroboros.review_operation import attempt_owner_controller
    from ouroboros.review_state_records import _attempt_identity_tuple

    waves = []
    try:
        for attempt in attempts:
            surface = next((name for name, tools in review_pause._LEFT_TOOLS.items() if attempt.tool_name in tools), "")
            if (not (attempt.paid and surface and attempt.review_retry_key) or review_state._attempt_has_active_review_custody(attempt)
                    or not any(map(review_pause._kept_answer, review_state._attempt_review_roster_rows(attempt)))):
                continue
            reason = "buyer_ended" if attempt.task_id in _PSEUDO_SEAT_OWNERS else "owner_ended"
            waves.append((attempt, _uncollected_duty(root, attempt, surface, reason)))
        if not waves:
            return True
        state = review_state._load_state_unlocked(root, strict_attempt_authority=True)
        identities = {_attempt_identity_tuple(attempt) for attempt, _ in waves}
        originals = {_attempt_identity_tuple(row): row for row in state.attempts}
        if any([_pin_roster(originals[identity]) for identity in identities]):
            review_state._save_state_unlocked(root, state)
        for attempt, record in waves:
            with store.acquisition_budget(_LOCKED_STORE_WAIT_SEC):
                if not owe_after_end(root, review_pause._left_mark_id(record), {"left_review": record,
                                     "controller": attempt_owner_controller(attempt)}, replace=False):
                    return False
            _pin_roster(attempt)
    except Exception:
        log.warning("a closed review of a dead owner could not be owed", exc_info=True)
        return False
    return True


# Every owed-store wait nested under a review-state lock (the order is state lock, then store, never the reverse).
_LOCKED_STORE_WAIT_SEC = 2.0


def _pin_roster(row: Any) -> bool:
    """Keep this existing attempt row's roster compaction-proof for the publication a confirmed duty owes; only the
    flag changes (never its status, phase, commit authority or another row). ``False``: it was pinned already."""
    if getattr(row, "owed_roster_publication", False):
        return False
    row.owed_roster_publication = True
    return True


def owe_with_roster(record: Dict[str, Any], write: Callable[[], bool], *, unpinned: bool = True) -> bool:
    """A left wave's duty (``write``, its store write: ``True`` once owed) registered with the roster pin of the attempt
    row it names, the row its collection reads (``review_pause._left_attempt``: its identity and binding), under that
    row's review-state lock: the pin is saved first and the lock is held until the duty is written, so no compaction
    runs between them, and ``release_owed_roster``, which reads the duties under the same lock, either sees the duty or
    has cleared before this pin is set. Its writers: an author's (``review_pause._owe_left_review``: mail-left,
    unwaited, unread, a stop's owed read, a selection) and the derived pass (``settle_uncollected_reviews``). A write
    the owed store refuses within its bounded wait under the lock is retried once with a fresh lock and pin check;
    meanwhile a release may have cleared the pin. A second refusal releases the now-unused pin conditionally. With no
    usable attempt or state lock the author can still owe a duty best effort; an already compacted roster stays a gap.
    ``unpinned=False`` (a retry or the derived pass) requires a pin and makes no further attempt."""
    from ouroboros import review_pause, review_state, store
    from ouroboros.review_state_records import _attempt_identity_tuple

    def wave_of(row: Any) -> Tuple[Any, str]:
        return _attempt_identity_tuple(row), review_pause._left_binding(record, row)

    try:
        wave = wave_of(review_pause._left_attempt(record))
    except Exception:  # no row of this wave is recorded, or it is gone: nothing to pin
        log.debug("left review %s: no attempt row to pin", record.get("retry_key"), exc_info=True)
        return unpinned and write()
    refused, pinned = False, None
    for root in _left_roots(record):
        lock = review_state.acquire_review_state_lock(root)
        if lock is None:
            refused = True
            continue
        try:
            try:
                state = review_state._load_state_unlocked(root, strict_attempt_authority=True)
                rows = [row for row in state.attempts if wave_of(row) == wave]
                if [row for row in rows if _pin_roster(row)]:
                    review_state._save_state_unlocked(root, state)
            except Exception:
                log.debug("left review %s: its attempt row could not be pinned in %s", record.get("retry_key"), root,
                          exc_info=True)
                refused = True
                continue
            if not rows:
                continue
            with store.acquisition_budget(_LOCKED_STORE_WAIT_SEC):
                if write():
                    # The writer can roll a pre-choice duty back. Keep the original stop hold until the choice settles.
                    if not record.get("selected_operations"):
                        _end_stop_read_holds(root, state, rows)
                    return True
            pinned = rows[0]
            break
        finally:
            review_state.release_review_state_lock(root, lock)
    if pinned is not None:
        if unpinned and owe_with_roster(record, write, unpinned=False):
            return True
        release_owed_roster(record, pinned)
        return False
    if refused or not unpinned:
        log.warning("left review %s: its duty was not written with its pin under its review-state lock; it %s",
                    record.get("retry_key"), "is written after the lock" if unpinned else "waits for the next pass")
    return unpinned and write()


def _end_stop_read_holds(root: pathlib.Path, state: Any, rows: List[Any]) -> None:
    """Still under the lock its duty was written with: a whole wave held only until a duty owed its stop's read
    (``review_state._end_stop_read_hold``) is released now that the pinned duty is durable. A refused save keeps the
    hold, which only keeps the wave findable; the duty is owed either way."""
    from ouroboros import review_state

    try:
        if [row for row in rows if review_state._end_stop_read_hold(row)]:
            review_state._save_state_unlocked(root, state)
    except Exception:
        log.debug("left review in %s: its stop-read hold stays", root, exc_info=True)


def _left_roots(record: Dict[str, Any]) -> Tuple[pathlib.Path, ...]:
    """Where a left wave's attempt row is looked for, in ``review_pause._left_attempt``'s order: an attached row's drive
    alone, else its review-state root and then the author's drive."""
    from ouroboros import review_pause

    if record.get("attempt_root"):
        return (review_pause._left_review_root(record),)
    return tuple(dict.fromkeys((review_pause._left_review_root(record), pathlib.Path(record["drive_root"]))))


def release_owed_roster(record: Dict[str, Any], attempt: Any) -> None:
    """End the roster pin once no owed duty names the row (``_roster_owed``): its roster is compaction's again. Asked
    after ``record``'s duty was discharged, or frozen as a publication that retains its own source; the duties are read
    under the review-state lock every duty is registered under (``owe_with_roster``, ``_owe_closed_waves``: state lock,
    then store), so a duty written meanwhile, under ``record``'s own mark id too, keeps the pin. Best effort: a refused
    write keeps the pin, and with it the roster, never the debt; the maintenance pass ends a pin left behind
    (``_end_stray_pins``)."""
    from ouroboros.review_state import ReviewStateMutation, update_state
    from ouroboros.review_state_custody import existing_attempt_write
    from ouroboros.review_state_records import _attempt_identity_tuple

    if attempt is None or not getattr(attempt, "owed_roster_publication", False):
        return
    identity = _attempt_identity_tuple(attempt)

    def clear(state: Any) -> ReviewStateMutation:
        ended = [row for row in state.attempts if getattr(row, "owed_roster_publication", False)
                 and _attempt_identity_tuple(row) == identity and not _roster_owed(record, row)]
        for row in ended:
            row.owed_roster_publication = False
        return ReviewStateMutation(None, changed=bool(ended))

    for root in _left_roots(record):
        try:
            with existing_attempt_write(record.get("canonical_root") or record["drive_root"], root) as gap:
                if not gap:
                    update_state(root, clear)
        except Exception:
            log.warning("left review %s: its attempt row keeps its owed-roster pin", record.get("retry_key"), exc_info=True)


def release_duty_roster(record: Dict[str, Any]) -> None:
    """``release_owed_roster`` after a duty's own discharge (``late_review_marks._settle_owed``, an unread duty retired,
    a selection rolled back): its row located as its pin located it; none, none to end."""
    from ouroboros import review_pause

    try:
        release_owed_roster(record, review_pause._left_attempt(record))
    except Exception:  # never the discharge's own outcome: a row not found has no pin to end, a refusal keeps it
        log.debug("left review %s: no owed-roster pin ended", record.get("retry_key"), exc_info=True)


def publish_owed(drive_root: Any, mark: Dict[str, Any], owed: Optional[Dict[str, Any]]) -> Any:
    """``late_review_marks.publish_late_review`` of a left wave composed from the owed row ``owed`` (its replay's read,
    its watcher's write): that row is discharged or frozen only while it still holds the same duty (``_same_duty``), so
    a duty written again under its mark id meanwhile stays owed, its roster pinned, for its own replay. ``None``: any
    row, as before."""
    from ouroboros import late_review_marks  # D06->D15 is lazy-only

    token = late_review_marks._OWED_AS_READ.set(None if owed is None else (lambda held: _same_duty(held, owed)))
    try:
        return late_review_marks.publish_late_review(drive_root, mark)
    finally:
        late_review_marks._OWED_AS_READ.reset(token)


def _same_duty(held: Dict[str, Any], owed: Dict[str, Any]) -> bool:
    """Whether the owed row ``held`` is still the duty ``owed`` was: its ``left_review`` less the progress its waits
    write in place (``update_wait_cursors``, ``keep_seat_waits``), under whichever controller; any other row whole."""
    from ouroboros.late_review_marks import _WAIT_CURSORS  # D06->D15 is lazy-only

    duty, seen = held.get("left_review"), owed.get("left_review")
    if not (isinstance(duty, dict) and isinstance(seen, dict)):
        return held == owed
    return all(duty.get(key) == seen.get(key) for key in {*duty, *seen}.difference(_WAIT_CURSORS, ("seat_waits",)))


def repin_owed_roster(record, attempt, owed) -> bool:
    """An older duty can checkpoint its already-read siblings after a transient failure. Pin only its existing,
    uncompacted roster while the same duty is still owed (state lock before the addressed store read)."""
    from ouroboros import review_pause, store
    from ouroboros.late_review_marks import OWED_SET
    from ouroboros.review_state import ReviewStateMutation, update_state
    from ouroboros.review_state_custody import existing_attempt_write
    from ouroboros.review_state_records import _attempt_identity_tuple

    if attempt is None or owed is None:
        return False
    canonical, root = review_pause._custody_root(record), review_pause._left_review_root(record)
    identity, mark_id = _attempt_identity_tuple(attempt), review_pause._left_mark_id(record)

    def pin(state):
        row = next((r for r in state.attempts if _attempt_identity_tuple(r) == identity and not r.raw_stripped
                    and r.pre_review_fingerprint == attempt.pre_review_fingerprint and review_pause._left_binding(record, r)), None)
        if row is not None:
            with store.acquisition_budget(_LOCKED_STORE_WAIT_SEC), store.open_store(canonical, write=False) as txn:
                held = txn.get_row(OWED_SET, mark_id)
            if held is not None and _same_duty(held, owed):
                return ReviewStateMutation(True, changed=_pin_roster(row))
        return ReviewStateMutation(False, changed=False)

    try:
        with existing_attempt_write(canonical, root) as gap:
            return not gap and update_state(root, pin, lock_timeout_sec=0)
    except (OSError, ValueError, store.StoreError):
        log.debug("left review %s: the previous duty's roster could not be pinned", mark_id, exc_info=True)
        return False


def _roster_owed(record: Dict[str, Any], attempt: Any) -> bool:
    """Whether any owed left-wave duty, ``record``'s own id included, names this very row as its collection would
    (``review_pause._left_binding``), in a store ``record``'s duties are kept in: the one flag then stays for it. A
    frozen publication (a ``record`` row) keeps its own source, no roster; an unreadable store keeps the pin."""
    from ouroboros import review_pause, store
    from ouroboros.late_review_marks import OWED_SET

    try:
        for root in dict.fromkeys(pathlib.Path(root) for root in (record.get("canonical_root") or record["drive_root"],
                                                                   record["drive_root"], review_pause._left_review_root(record))):
            with store.acquisition_budget(_LOCKED_STORE_WAIT_SEC), store.open_store(root, write=False) as txn:
                rows = txn.set_rows(OWED_SET)
            if _duty_names(rows, attempt):
                return True
    except Exception:
        log.warning("left review %s: its owed-roster pin stays (owed duties unread)", record.get("retry_key"), exc_info=True)
        return True
    return False


def _duty_names(owed_rows: Dict[str, Any], attempt: Any) -> bool:
    from ouroboros import review_pause

    return any(review_pause._left_binding(row["left_review"], attempt) for row in owed_rows.values()
               if isinstance(row.get("left_review"), dict))


def _end_stray_pins(drive_root: Any, attempts: Iterable[Any], owed_rows: Dict[str, Any]) -> None:
    """A death between a pin and the duty it was saved for, or between a duty's discharge (or its freezing) and the end
    of its pin: a pinned row of the canonical root, the maintenance pass's one root, that none of the pass's own
    ``owed_rows`` names is released on ``release_owed_roster``'s locked read; nothing else is read. A duty that can name
    a canonical row is in the canonical store: a derived or a death duty beside its row, a change, result or skill duty
    in its ``canonical_root``, which is its row's root, a commit duty on another task's row (read only under its
    reader's canonical root, ``commit_attempt_roots``), and an author's commit duty on its own row here as long as a
    task running on this drive pays to it (``payer_root``), which the derived pass assumes too when this store alone
    tells it a wave is unowed. A child drive's stray pin is not swept: it keeps that roster (space, never a debt)."""
    for attempt in attempts:
        try:
            if getattr(attempt, "owed_roster_publication", False) and not _duty_names(owed_rows, attempt):
                release_owed_roster({"drive_root": str(drive_root), "retry_key": attempt.review_retry_key}, attempt)
        except Exception:
            log.debug("attempt %s keeps its owed-roster pin", attempt.review_retry_key, exc_info=True)


def _uncollected_duty(drive_root: Any, attempt: Any, surface: str, reason: str) -> Dict[str, Any]:
    """The ``left_review`` facts of a paid wave its author can no longer collect (``left="uncollected"``), keyed alike for
    the derived pass and an owner's death: a wave is its panel record when it has one (a change, result or skill wave is
    then attempt 0, as their author writers key it), else its attempt number. Its tool, why (``reason``, the mark's
    words), when it started, and the operations an explicit continuation made current, read from its record."""
    from ouroboros import review_pause
    from ouroboros.review_continuation import continued_operations

    record_id = str(attempt.review_record_id or "")
    record = {"surface": surface, "task_id": str(attempt.task_id or ""),
              "attempt": 0 if record_id and surface != "commit" else int(attempt.attempt or 0),
              "record_id": record_id, "retry_key": str(attempt.review_retry_key or ""),
              "tool_name": attempt.tool_name, "left": "uncollected", "reason": reason,
              "started": str(attempt.started_ts or attempt.ts or ""), "unknown_seats": 0,
              "drive_root": str(drive_root), "canonical_root": str(drive_root)}
    continued = continued_operations(review_pause._left_record(record))
    return {**record, **({"continued": continued} if continued else {})}


def settle_uncollected_reviews(drive_root: Any, owed_rows: Dict[str, Any], *, stop: Any = None) -> Dict[str, int]:
    """The late-review duty no row names (``late_review_marks.replay_owed_late_reviews`` passes the rows it read): a paid
    wave the canonical review state holds, with a retry key, that no owed row names (a duty or a publication kept owed,
    by its record or attempt number, never by mark id: ``_wave_named``) and whose author can no longer collect it
    (``_uncollected_reason``) is read again at its turn; while that very row holds custody and no owed row names it now,
    pin the row's roster and write the duty its author never wrote under that row's lock (``owe_with_roster``: neither
    without the other), before any settlement can release custody. Replay then owns both even if another pass repairs
    the attempt before its mark lands. A pin no duty needs any more ends here too (``_end_stray_pins``). A separate task
    drive's attempts are not read here. Stop is asked between waves; ``{settled, waiting, failed}`` counts."""
    from ouroboros import review_pause, store
    from ouroboros.late_review_marks import OWED_SET, _settle_owed, owe_after_end  # D06->D15 is lazy-only
    from ouroboros.review_operation import attempt_owner_controller
    from ouroboros.review_state import _attempt_has_active_review_custody, _load_state_unlocked
    from ouroboros.review_state_records import _attempt_identity_tuple

    report = {"settled": 0, "waiting": 0, "failed": 0}
    named = set(filter(None, map(_wave_named, owed_rows.values())))
    try:
        state = _load_state_unlocked(pathlib.Path(drive_root))
        attempts = state.get_active_attempts()
    except Exception:
        log.warning("held review attempts are unreadable; their late reviews wait", exc_info=True)
        return report
    _end_stray_pins(drive_root, state.attempts, owed_rows)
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
            if (fresh is None or fresh.review_retry_key != attempt.review_retry_key
                    or attempt_owner_controller(fresh) != owner or not _attempt_has_active_review_custody(fresh)
                    or not _uncollected_reason(drive_root, fresh, owner)):
                continue
            with store.open_store(drive_root, write=False) as txn:
                if _naming(surface, fresh) & set(filter(None, map(_wave_named, txn.set_rows(OWED_SET).values()))):
                    continue
            duty = _uncollected_duty(drive_root, fresh, surface, reason)
            duty_id = review_pause._left_mark_id(duty)
            row = {"left_review": duty, "controller": owner, "after_end": True}
            status = "failed"
            if owe_with_roster(duty, lambda: owe_after_end(drive_root, duty_id, row, replace=False), unpinned=False):
                status = _settle_owed(drive_root, duty_id, row, stop)
        except Exception:
            log.warning("held review %s of task %s keeps its custody", attempt.review_retry_key, attempt.task_id, exc_info=True)
            status = "failed"
        report[status] += 1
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
    """The resumed task's own paid waves review custody still holds outside this process, as an inventory for its
    restore notice: each wave's surface, attempt number and when it started. No other task's wave (a predecessor's
    included) is named; nothing is launched, parked or woken, and no call is prescribed or delivery promised. ``""``
    when there is none or it cannot be read."""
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
                lines.append(f"\n- the paid {surface} review, attempt #{attempt.attempt}, started "
                             f"{attempt.started_ts or attempt.ts or 'at a time not recorded'}")
        except Exception:
            log.debug("held review waves of %s unreadable at %s", task_id, root, exc_info=True)
    return ("" if not lines else "\n[Review custody] Paid reviews of this task that this process does not hold are still "
            "in review custody; nothing continues by itself:" + "".join(lines))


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


def reconcile_review_custody_after_confirmed_process_death(drive_root: pathlib.Path, owner_pid: int) -> Dict[str, Any]:
    """Settle tokenless review rows owned by one process confirmed dead."""
    return reconcile_review_custody_after_confirmed_process_deaths(drive_root, {int(owner_pid or 0)})


def reconcile_review_custody_after_confirmed_process_deaths(
    drive_root: pathlib.Path, owner_pids: set[int],
) -> Dict[str, Any]:
    """Settle one confirmed-dead batch without replaying history per worker. A row names its owner by number alone, so
    the number must still be nobody's under each lock: a successor that got it may be holding a live review."""
    from ouroboros.review_operation import attempt_owner_controller, controller_state

    pids = {int(pid) for pid in owner_pids if int(pid) > 0}
    if not pids:
        return {"reconciled": [], "expired": []}
    return _reconcile_review_owners(pathlib.Path(drive_root), lambda item: int(item.review_owner_pid) in pids
                                    and controller_state(attempt_owner_controller(item)) == "dead")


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
