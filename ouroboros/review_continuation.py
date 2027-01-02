"""Explicit continuation of a stopped session reviewer seat (owner, 2 November 2026).

A stopped seat continues only when its author names it: ``continue_seats`` beside the exact
``review_reference`` (Plan finds the ask by operation) lists ``{seat_id, operation_id}`` from ``continuable_seats``.
The passive offer checks the roster, original run, time and writable-copy custody (``checked_offers``, #4281).
The choice is ONE compared transition of the existing review ledger record: a new operation of
the same seat in the same paid wave. It keeps the first assignment, replaces its prompt,
clock and (for one-shot runs) ``continueFrom``, and negotiates processing and credit anew.
Repeating a choice rejoins its recorded successor without a revision. A new choice
after a definite unsent refusal names the refused operation and continues its target run. A
choice is recorded only once the chosen operation's worker in this process has finished
publishing its settlement (``_await_publication``): the successor shares its custody key.

The START_REQUESTED row, the writable checking copy's holder, the attempt row or Plan
participant and this process's replay caches are idempotent projections of that decision
(``project_decisions``), repaired by the author's explicit collections (the same choice, a
plain reference collection, an identical reissue of the round, the result delivery's
collection). A failure after the choice is ``ContinuationUnsent``: recorded, nothing sent,
and the repeat repairs that very choice. A START records the instant the RECORDED window closes,
narrowed by the owner deadline and task window when the projection read it (``generation_end_at``),
asks the engine for no more than what then remains, and is written by the call that then carries
it into its roster row and sends it; collectors send only what a roster row carries, under its
recorded token, and an UNKNOWN send replays the same token and bytes. Settling unsent and carrying
are compare-and-swap transitions of that same row (``Roster.transition``): a successor no row
carried settles unsent once its window has closed, also when it closes before its START is
written, and a START some earlier call wrote but never carried is retired as a definite zero-send
and offered again, so a new explicit choice starts it within what remains instead of a later send
on stale bytes. A successor START is new generation: before it is decided or written it rides the
known-spend admission every review wave rides, and the executor's send callback admits its POST,
a replay included, on that same admission and on the recorded instant, then stops it generating
there (``review_session_custody``). Passive readers never project or send. The transport creates
no successor of its own. A missing or interrupted read-only checkout needs a restorable subject before an offer or
choice. An isolated reader's START carries the exact mapping (``RESTORE_KEY``) to restore and re-own its checkout
before the START is written and again before every POST, including crash replay (#2796).
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

PREFIX = "review_continue_"
WINDOW_SPENT = "continuation_window_spent"
START_UNSENT = "continuation_start_unsent"
RELEASED_REGISTRATIONS = frozenset({"retired", "removed", "gone_after_unknown"})
_UNSENT_CAUSES = {
    WINDOW_SPENT: "the original review window ended before this continuation was sent",
    START_UNSENT: "its start was recorded by a call that never sent it; choose this seat again to start it "
                  "within what remains of the original window",
}
# How often the publication wait rereads custody's in-memory live entries; it bounds nothing (``_await_publication``).
PUBLICATION_POLL_SEC = 0.05
_CLEARED_SEAT_KEYS = ("outcome", "outcome_id", "usage_ref", "failure_code", "reset_at", "http_status",
                      "transport_status", "reported_cause", "failure_details")
_CLEARED_ROW_KEYS = (*_CLEARED_SEAT_KEYS, "raw_text", "text", "error", "response_ref", "delegated_run_id",
                     "delegated_run_started", "provider_status_code", "physical_attempt_state", "coverage",
                     "parsed_items", "answers", "verdict", "semantic_verdict", "parse_status", "review_thread_id",
                     "error_event_logged", "error_event_unconfirmed")
# What one choice starts, whoever offers it: each tool names its own offer before these words.
CONTINUED_SEAT = (
    "Each choice starts one successor run of the same seat in the same wave from the seat's original request (model, "
    "effort, account choice, access, output contract) within the original remaining time and current limits; repeating "
    "it rejoins that successor. Running, unknown or answered seats are refused at $0.")
CONTINUE_SEATS_SCHEMA = {
    "type": "array", "minItems": 1,
    "items": {"type": "object", "additionalProperties": False, "required": ["seat_id", "operation_id"],
              "properties": {"seat_id": {"type": "string"}, "operation_id": {"type": "string"}}},
    "description": (
        "Continue stopped session reviewers of the referenced review, each named exactly as its continuable_seats "
        "offer gives it. " + CONTINUED_SEAT + " A fresh review stays a separate act."),
}


class ContinuationRefused(ValueError):
    """A typed $0 refusal, with any checked offers and unavailable seats read at refusal."""

    recorded: List[Dict[str, Any]] = []
    unavailable: List[Dict[str, Any]] = []

    def __init__(self, reason: str, message: str, offers: Optional[List[Dict[str, Any]]] = None) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason, self.offers = reason, list(offers or [])

    def consequence(self) -> str:
        return "Nothing was decided or sent; the review is unchanged."

    def payload(self) -> Dict[str, Any]:
        return {"status": "refused", "reason": self.reason, "message": str(self), "consequence": self.consequence(),
                "continuable_seats": self.offers, **({"continuation_unavailable": self.unavailable} if self.unavailable else {})}


class ContinuationUnsent(ContinuationRefused):
    """The choice IS recorded (``recorded``: each seat's successor operation) but a projection after it failed,
    so nothing was sent; repeating the same call repairs that very choice (its operation, token and body), or,
    for a seat whose start was already recorded, settles it unsent and offers it again."""

    def __init__(self, reason: str, message: str, recorded: List[Dict[str, Any]]) -> None:
        super().__init__(reason, message)
        self.recorded = [dict(item) for item in recorded]

    def consequence(self) -> str:
        chosen = ", ".join(f"seat {item['seat_id']} as {item['operation_id']}" for item in self.recorded)
        return (f"The choice is recorded ({chosen}), but nothing was sent. Repeat the same call to send that same "
                "choice; nothing is decided again. A seat whose start was already recorded settles as not sent "
                "instead and is offered again, so a new choice starts it within the original window.")

    def payload(self) -> Dict[str, Any]:
        return {**super().payload(), "status": "decided_unsent", "recorded": self.recorded}


@dataclass
class Roster:
    """Where the chosen seats' recorded rows live: an attempt row, or a Plan ask's participants.

    ``transition(seat_id, decision, build)`` is the one compare-and-swap of a seat's row, under the roster's own
    lock: a row naming ``decision["supersedes"]`` becomes ``build(row)``; a row already naming the successor
    stays (another call carried it or settled it unsent first); any other row refuses. It returns the row now
    in place. Collectors send only what such a row carries, so this is where sending and settling unsent meet."""

    task_id: str
    retry_key: str
    rows: Dict[str, Tuple[str, Dict[str, Any]]]  # seat_id -> (surface, recorded row)
    transition: Callable[[str, Dict[str, Any], Callable[[Dict[str, Any]], Dict[str, Any]]], Dict[str, Any]]
    carried: Callable[[str], Dict[str, Any]]  # seat_id -> its row read now
    root_task_id: str = ""
    review_contract: str = ""


@dataclass
class _Choice:
    seat_id: str
    named: str
    rejoin: Optional[Dict[str, Any]] = None
    entry: Dict[str, Any] = field(default_factory=dict)
    body: Dict[str, Any] = field(default_factory=dict)
    prompt_payload: Dict[str, Any] = field(default_factory=dict)


def successor_operation_id(record_id: str, seat_id: str, named: str) -> str:
    digest = hashlib.sha256(f"{record_id}\0{seat_id}\0{named}".encode("utf-8")).hexdigest()[:24]
    return PREFIX + digest


def successor_invocation_id(record_id: str, seat_id: str, operation: str) -> str:
    from ouroboros.delegate_custody import idempotency_key

    return idempotency_key("review_continue_decision", record_id, seat_id, operation)


def parse_selections(value: Any) -> List[Tuple[str, str]]:
    if not isinstance(value, list) or not value:
        raise ContinuationRefused("invalid_selection", "continue_seats is a non-empty list of {seat_id, operation_id}")
    chosen: List[Tuple[str, str]] = []
    for item in value:
        if (not isinstance(item, dict) or set(item) != {"seat_id", "operation_id"}
                or not all(isinstance(item[key], str) and item[key].strip() for key in item)):
            raise ContinuationRefused("invalid_selection", "each choice is exactly {seat_id, operation_id} from the offer")
        if any(seat == item["seat_id"].strip() for seat, _ in chosen):
            raise ContinuationRefused("invalid_selection", f"seat {item['seat_id']} is named twice")
        chosen.append((item["seat_id"].strip(), item["operation_id"].strip()))
    return chosen


def _session(seat: Dict[str, Any]) -> bool:
    from ouroboros.review_execution import ReviewRouteKind

    return str((seat.get("requested") or {}).get("route") or "") == ReviewRouteKind.AGENT_SESSION.value


def _last_decision(seat: Dict[str, Any]) -> Dict[str, Any]:
    decisions = [entry for entry in seat.get("continuations") or [] if isinstance(entry, dict)]
    return decisions[-1] if decisions and decisions[-1].get("operation_id") == seat.get("operation_id") else {}


def stopped_plan_operation(participant: Dict[str, Any]) -> str:
    """The participant's independently persisted stop; the ledger checks the other half."""
    if participant.get("route") == "agent_session" and participant.get("status") in {"failed", "not_dispatched"}:
        return str(participant.get("operation_id") or "")
    return ""


def _offer(seat: Dict[str, Any], roster_row: Optional[Tuple[str, Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Shape a ledger stop; a matching Plan roster row must also be stopped."""
    from ouroboros.review_ledger import ANSWERED_STATUSES, seat_open

    operation, decision = str(seat.get("operation_id") or ""), _last_decision(seat)
    state, status = str(seat.get("operation_state") or ""), str(seat.get("status") or "")
    if (not operation or not _session(seat) or seat_open(seat) or status in ANSWERED_STATUSES
            or state == "custody_lost" or (state == "not_dispatched" or status == "not_dispatched") and not decision
            or seat.get("failure_code") == WINDOW_SPENT):
        return None
    if roster_row and roster_row[0] == "plan_review":
        participant = roster_row[1]
        if str(participant.get("operation_id") or "") == operation and not stopped_plan_operation(participant):
            return None  # same operation not yet stopped in Plan; a different operation is a roster gap
    usage_ref = (seat.get("outcome") or {}).get("usage_ref") or seat.get("usage_ref") or {}
    own_run = str(usage_ref.get("delegated_run_id") or "")
    resumable = (seat.get("failure_details") or {}).get("resumable")
    if (not isinstance(resumable, dict) or not resumable) and decision and not own_run:
        resumable = decision.get("stop")  # a continuation refused before any run keeps its target's stop
    if not isinstance(resumable, dict) or not resumable:
        return None
    usd = [seat.get("usd"), *(prior.get("usd") for prior in seat.get("prior_operations") or [])]
    return {"seat_id": str(seat.get("seat_id") or ""), "operation_id": operation, "run_id": own_run,
            "continues_run": own_run or str(decision.get("continues_run") or ""),
            "cause": str(seat.get("reported_cause") or seat.get("failure_code") or ""),
            "engine_stop": {key: resumable.get(key) for key in ("cause", "resetsAt", "carriers", "limitWindow")
                            if resumable.get(key) is not None},
            "cost_so_far": {"usd": round(sum(float(v) for v in usd if isinstance(v, (int, float))), 6),
                            "unknown": any(not isinstance(v, (int, float)) for v in usd)}}


def continuable_seats(record: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from ouroboros.skill_candidate import is_candidate_review

    if is_candidate_review(record):
        return []
    return [offer for seat in (record or {}).get("rows") or [] if isinstance(seat, dict) and (offer := _offer(seat))]


def checked_offers(ctx: Any, custody: Any, record: Dict[str, Any], roster: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Check the roster, retained start, window and subject custody without writing or sending."""
    from ouroboros.review_operation import stopped_review_start
    from ouroboros.skill_candidate import is_candidate_review

    found = {"continuable_seats": []}
    if is_candidate_review(record):
        return found
    for seat_row in record.get("rows") or []:
        if not isinstance(seat_row, dict):
            continue
        seat = str(seat_row.get("seat_id") or "")
        roster_row = roster.rows.get(seat)
        if (offer := _offer(seat_row, roster_row)) is None:
            continue
        decision, named = _last_decision(seat_row), offer["operation_id"]
        surface, row = roster_row or ("", {})
        try:
            if str(row.get("operation_id") or "") != named:
                raise ContinuationRefused("roster_unavailable", f"the recorded roster row of seat {seat} is not operation {named}")
            start, _, reason, why, original = stopped_review_start(
                custody, task_id=roster.task_id, root_task_id=roster.root_task_id, surface=surface, seat_id=seat,
                row=row, named=named, run_id=offer["run_id"], decision=decision)
            if reason:
                raise ContinuationRefused(reason, why)
            _checked_stopped_prerequisites(ctx, custody, start, decision, roster.task_id, named, original)
            _readonly_restore(custody, record, original["request"], original, str(getattr(ctx, "task_id", "") or roster.task_id))
        except (OSError, ValueError, RuntimeError) as exc:
            reason, message = ((exc.reason, str(exc)) if isinstance(exc, ContinuationRefused) else
                               ("offer_unreadable", "offer_unreadable: the seat's continuation cannot be read now"))
            found.setdefault("continuation_unavailable", []).append(
                {"seat_id": seat, "operation_id": named, "run_id": offer["run_id"], "reason": reason, "message": message})
        else:
            found["continuable_seats"].append(offer)
    return found


def record_with_continuation_candidates(ctx: Any, record_id: Any) -> Optional[Dict[str, Any]]:
    """Read the named record only. Its stopped seats still need their attempt roster and original start checked."""
    from ouroboros.review_ledger import ledger_root, load_record

    try:
        record = load_record(ledger_root(ctx), str(record_id)) if record_id else None
    except ValueError:
        return None
    return record if continuable_seats(record) else None


def _checking_home(custody: Any, task_id: str, operation: str) -> Tuple[Dict[str, Any], Any, str]:
    """``(operation marker, the home that physically keeps its copy, "thread"|"held"|"own")``; ``{}`` = no copy."""
    from ouroboros.review_checking import seat_dir

    try:
        marker = json.loads((seat_dir(custody, task_id, operation) / "checking.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, None, ""
    if not isinstance(marker, dict):
        raise ValueError("checking marker is not an object")
    seat, held = str(marker.get("thread_seat") or ""), str(marker.get("held_home") or "")
    kind = "thread" if seat else "held" if held else "own"
    return marker, seat_dir(custody, task_id, f"thread:{seat}" if seat else held or operation), kind


def _holder(physical: Dict[str, Any], kind: str) -> str:
    return str(physical.get("operation_id") if kind == "thread" else physical.get("holder_operation_id")
               or physical.get("operation_id") or "")


def checking_copy_holder(custody: Any, task_id: str, operation: str) -> Tuple[bool, str]:
    """Whether ``operation`` still holds a writable checking copy its explicit successor can take over. One whose only
    save was written is on its way out: an interrupted removal can have taken any of its files."""
    from ouroboros.review_checking import ReceiptUnreadable, _checking_area_present, _receipt
    from ouroboros.unindexed import unindexed

    try:
        marker, home, kind = _checking_home(custody, task_id, operation)
        if not marker:
            return False, "no checking copy was recorded for this operation"
        physical = marker if kind == "own" else json.loads((home / "checking.json").read_text(encoding="utf-8"))
        if not isinstance(physical, dict):
            raise ValueError("physical checking marker is not an object")
    except (OSError, ValueError) as exc:
        return False, f"checking marker unreadable: {exc}"
    if _holder(physical, kind) != operation:
        return False, f"the copy belongs to operation {_holder(physical, kind)}"
    try:
        receipt = _receipt(custody, task_id, operation)
    except ReceiptUnreadable as exc:
        return False, f"checking receipt unreadable: {exc}"  # a new hand-on is refused, not offered a half-removed copy (#5840)
    if not _checking_area_present(unindexed(home, "area", physical.get("area"))) or receipt.get("auto_captured"):
        return False, "the copy was already released; its saved receipt is evidence, not a restored copy"
    return True, ""


def transfer_checking_copy(custody: Any, task_id: str, source: str, successor: str) -> None:
    """Hand the stopped operation's writable copy to its successor at the SAME path (idempotent).

    Under the copy's home lock: the successor's marker is written first, then the holder flips, so a
    crash leaves the old holder in charge. A thread seat's home moves to the successor turn without
    rematerializing; a one-shot home records ``holder_operation_id`` and the successor names ``held_home``."""
    from ouroboros.review_checking import (CheckingAreaUnavailable, ReceiptUnreadable, _checking_area_present,
                                           _receipt, _seat_locked, seat_dir)
    from ouroboros.unindexed import unindexed
    from ouroboros.utils import atomic_write_json, utc_now_iso

    marker, home, kind = _checking_home(custody, task_id, source)
    if not marker:
        return  # a read-only seat has no copy
    target = seat_dir(custody, task_id, successor) / "checking.json"
    with _seat_locked(home):
        physical = marker if kind == "own" else json.loads((home / "checking.json").read_text(encoding="utf-8"))
        holder, area = _holder(physical, kind), unindexed(home, "area", physical.get("area"))
        if holder == successor and target.exists():
            return  # a hand-on already made still answers as done, receipt unreadable or not
        try:
            receipt = _receipt(custody, task_id, source)
        except ReceiptUnreadable as exc:
            raise CheckingAreaUnavailable(f"the checking receipt of {source} is unreadable: {exc}") from exc
        if holder not in (source, successor) or not _checking_area_present(area) or receipt.get("auto_captured"):
            raise CheckingAreaUnavailable(f"the checking copy of {source} is gone or held by {holder}")  # its removal has begun
        held_home = "" if kind == "thread" else str(marker.get("held_home") or source)
        own = {**physical, "operation_id": successor, "created_at": utc_now_iso()} if kind == "thread" else {
            "schema": 1, "created_at": utc_now_iso(), "task_id": task_id, "operation_id": successor,
            "source": physical.get("source") or {}, "area": str(area), "held_home": held_home,
            **({"git": physical["git"]} if physical.get("git") else {})}
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(target, {key: value for key, value in own.items() if key != "capture_id"})
        if kind == "thread":
            atomic_write_json(home / "checking.json", {**physical, "operation_id": successor})
        else:
            atomic_write_json(home / "checking.json", {**{k: v for k, v in physical.items() if k != "held_for_continuation"},
                                                       "holder_operation_id": successor})


def _window_end(custody: Any, invocation: Dict[str, Any]) -> str:
    """When the seat's ORIGINAL window ends: its first run's start plus its cap, or sooner; "" = sent with the clock off."""
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.delegate_custody import run_timing

    try:
        run_id = str(invocation.get("run_id") or "")
        started, cap = run_timing(custody, run_id, window=True) if run_id else ("", 0)
        cap = int(cap or invocation.get("max_seconds") or (invocation.get("request") or {}).get("maxSeconds") or 0)
    except (OSError, ValueError, RuntimeError) as exc:  # includes a busy store after the start lookup
        raise ContinuationRefused("window_unreadable", "the original review window cannot be read now") from exc
    if cap <= 0:
        return ""
    if (start := parse_deadline_ts(started or invocation.get("requested_at"))) is None:
        raise ContinuationRefused("window_unknown", "the original review window has no recorded start")
    end = start + timedelta(seconds=cap)  # a remote START's recorded slot end (``first_start_slot``) wins when sooner
    return min(end, parse_deadline_ts(str(invocation.get("generation_end_at") or "")) or end).isoformat()


def review_window_open(custody: Any, run: Any, *, at: Optional[datetime] = None) -> tuple[bool, bool]:
    """Whether the original Continue window is open and finite, under the same clock as an offer."""
    from ouroboros.deadline_utils import parse_deadline_ts, utc_now

    try:
        end = _window_end(custody, {**run.request_event, "run_id": run.run_id})
    except ContinuationRefused as exc:
        if exc.reason == "window_unknown":
            return False, False
        raise
    return (not end or parse_deadline_ts(end) > (at or utc_now())), bool(end)


def _window_closes(ctx: Any, window_end: str, *, remote: bool = False) -> Optional[datetime]:
    """The instant the original window closes for this call: ``window_end`` narrowed by the current owner deadline
    (less the finalization reserve) and task execution window, read now; ``None`` = none. A remote START also takes
    the task's wall end, including sleep the local duration did not spend. An unreadable original end closes the
    window. A lawful huge budget (1e308 s) ends past the calendar's last date and bounds nothing of its own."""
    from ouroboros import deadline_utils as clock
    from ouroboros.config import get_finalization_grace_sec

    meta, now = getattr(ctx, "task_metadata", None), clock.utc_now()
    ends = [clock.parse_deadline_ts(window_end) or now] if window_end else []
    owner = clock.dispatch_window_remaining_sec(
        deadline_at=(meta or {}).get("deadline_at") if isinstance(meta, dict) else None,
        deadline_ts=getattr(ctx, "deadline_ts", None), reserve_sec=get_finalization_grace_sec())
    if remote:
        opened = now.timestamp()
        end = clock.task_execution_end_at(opened)
        execution = None if end is None else end - opened
    else:
        execution = clock.task_execution_window_sec()
    for value in (owner, execution):
        try:
            ends += [] if value is None else [now + timedelta(seconds=value)]
        except OverflowError:
            pass  # past any representable instant: a nearer end, if any, is the one that closes
    return min(ends) if ends else None


def _seconds_left(closes: Optional[datetime]) -> Optional[int]:
    """Whole seconds before ``closes`` (``_window_closes``): ``<= 0`` once it has closed; ``None`` = no window."""
    from ouroboros.deadline_utils import utc_now

    return None if closes is None else int(math.floor((closes - utc_now()).total_seconds()))


def _remaining_seconds(ctx: Any, window_end: str, remote: bool = False) -> Optional[int]:
    return _seconds_left(_window_closes(ctx, window_end, remote=remote))


def _checked_stopped_prerequisites(ctx: Any, custody: Any, invocation: Dict[str, Any], decision: Dict[str, Any],
                                  task_id: str, operation: str, original: Dict[str, Any]) -> Tuple[str, Optional[int]]:
    """Read the original window and, for writable seats, the named operation's checking copy."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.execution_domain import is_remote_ref, recorded_ref

    window_end = (str(decision.get("window_end") or "") if decision or invocation.get("state") != "started"
                  else _window_end(custody, invocation))
    seconds = _remaining_seconds(ctx, window_end, is_remote_ref(recorded_ref(original)))
    if seconds is not None and seconds <= 0:
        raise ContinuationRefused("window_spent", "no original review time remains within the current deadline; start a fresh review instead")
    target = str(invocation.get("run_id") or decision.get("continues_run") or "")
    if (target and (entry := run(custody, target)) and entry.task_id == task_id
            and entry.registration_outcome in RELEASED_REGISTRATIONS):
        raise ContinuationRefused("registration_released", "the stopped review's registration was released; start a fresh review instead")
    writable = str(original["request"].get("access") or "readonly") in {"workspace_write", "full"}
    if writable:
        held, why = checking_copy_holder(custody, task_id, operation)
        if not held:
            raise ContinuationRefused("checking_progress_unavailable", f"the reviewer's writable checking copy is not held: {why}")
    return window_end, seconds


def continuation_prompt(seat_id: str, run_id: str, cause: str, stop: Dict[str, Any]) -> str:
    """Host facts only: which run stopped, the engine's own words, and that the assignment is unchanged."""
    why = "; ".join(part for part in (cause, f"engine stop cause: {stop.get('cause')}" if stop.get("cause") else "") if part)
    return (f"Your previous run{f' {run_id}' if run_id else ''} in review seat {seat_id} stopped before it finished"
            f"{f' ({why})' if why else ''}. Ouroboros chose to continue it: the same seat of the same review wave, "
            "with the same frozen subject, assignment and output contract. Continue the remaining work and give "
            "your complete final answer under the original output contract.")


RESTORE_KEY = "review_subject_restore"  # the START row's exact mapping of what a released checkout held (#2796)


def _readonly_restore(custody, record, body, origin, owner) -> dict:
    """Read the rebinding of an isolated root, or verify the original live reader without moving it.

    Offers and choices read the same proof a START needs, even when a folder is present."""
    from ouroboros.work_domain import is_dir
    from ouroboros.tools.review_subject import is_wave_checkout, readonly_scope_root, released_subject, require_live_index_reader

    if not (read := readonly_scope_root(body)):
        return {}
    try:
        if is_wave_checkout(custody, read):
            return released_subject(custody, record, read, origin, owner)
        if not is_dir(read):
            raise ValueError("the read-only reviewer's live root is unavailable")
        require_live_index_reader(record.get("subject") or {}, body)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ContinuationRefused("subject_unavailable", str(exc)) from exc
    return {}


def _prepare(ctx: Any, custody: Any, record: Dict[str, Any], roster: Roster, seat_id: str, named: str) -> _Choice:
    """Validate one choice and build its successor from retained sources; writes nothing."""
    from ouroboros.review_execution import _CLAUDEXOR_MAX_SECONDS
    from ouroboros.review_operation import recorded_review_assignment, stopped_review_start
    from ouroboros.deadline_utils import bounded_seconds

    seat = next((row for row in record.get("rows") or [] if str(row.get("seat_id") or "") == seat_id), None)
    if seat is None:
        raise ContinuationRefused("unknown_seat", f"the review has no seat {seat_id}")
    if not _session(seat):
        raise ContinuationRefused("not_a_session_route", f"seat {seat_id} ran no engine session that could be continued")
    rejoin = next((entry for entry in seat.get("continuations") or [] if entry.get("supersedes") == named), None)
    if rejoin is not None:
        actor = str(getattr(ctx, "task_id", "") or "")
        return _Choice(seat_id, named, rejoin=dict(rejoin), entry={"holder_task_id": actor} if actor else {})
    if str(seat.get("operation_id") or "") != named:
        raise ContinuationRefused("not_current", f"seat {seat_id}'s current operation is {seat.get('operation_id')}, not {named}")
    roster_row = roster.rows.get(seat_id)
    offer = _offer(seat, roster_row)
    if offer is None:
        raise ContinuationRefused("not_continuable", f"seat {seat_id} is running, unknown, answered or reported no continuable work")
    if _fenced(ctx, roster.task_id):
        raise ContinuationRefused("stopped_or_paused", "the owning task is stopped or entering a pause; nothing was decided")
    surface, row = roster_row or ("", {})
    if str(row.get("operation_id") or "") != named:  # also a compacted attempt whose roster is gone
        raise ContinuationRefused("roster_unavailable", f"the recorded roster row of seat {seat_id} is not operation {named}")
    try:
        request, slot = recorded_review_assignment(
            custody, task_id=roster.task_id, surface=surface, row=row, retry_key=roster.retry_key,
            root_task_id=roster.root_task_id, review_contract=roster.review_contract)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ContinuationRefused("assignment_unavailable", f"the seat's original assignment is unreadable: {exc}") from exc

    decision = _last_decision(seat)
    invocation, target, lost, why, original_start = stopped_review_start(
        custody, task_id=roster.task_id, root_task_id=roster.root_task_id, surface=surface, seat_id=seat_id, row=row,
        named=named, run_id=offer["run_id"], decision=decision)  # the same reading as its offer (``checked_offers``)
    if lost:
        raise ContinuationRefused(lost, why)
    own_run = target if invocation.get("state") == "started" else ""
    # A recorded choice proven never sent keeps its target's stop and original invocation.
    stop = dict(((seat.get("failure_details") or {}).get("resumable") if own_run else decision.get("stop")) or {})
    origin = str(decision.get("origin_invocation_id") or (invocation.get("invocation_id") if own_run else "") or "")
    original = original_start["request"]
    thread = str(original.get("_thread_id") or "")
    if surface == "plan_review" and not thread:
        raise ContinuationRefused("thread_unavailable", "the plan seat's original thread is not recorded")
    window_end, seconds = _checked_stopped_prerequisites(ctx, custody, invocation, decision, roster.task_id, named, original_start)
    _readonly_restore(custody, record, original, original_start, str(ctx.task_id))
    successor = successor_operation_id(str(record.get("record_id") or ""), seat_id, named)
    prompt = continuation_prompt(seat_id, target, offer["cause"], stop)
    body = {**copy.deepcopy(original), "prompt": prompt}
    body.pop("creditApproval", None)  # a successor does not inherit the stopped run's grant
    body.pop("processingPreference", None)  # its original choice can outlive support, or gain it
    body.pop("maxSeconds", None)
    if seconds is not None:
        body["maxSeconds"] = bounded_seconds(seconds, default=1, maximum=_CLAUDEXOR_MAX_SECONDS)
    if not thread:  # a thread turn continues its thread; a run names the stopped run
        body["continueFrom"] = target
    entry = {"operation_id": successor, "supersedes": named, "continues_run": target, "predecessor_run": own_run,
             "thread_id": thread,
             "invocation_id": successor_invocation_id(record.get("record_id"), seat_id, successor),
             "origin_invocation_id": origin, "predecessor_invocation_id": str(invocation.get("invocation_id") or ""),
             "surface": surface, "max_seconds": body.get("maxSeconds"), "window_end": window_end, "stop": stop,
             "decided_by_task": str(getattr(ctx, "task_id", "") or "")}
    if own_run and ((row.get("usage") or {}).get("partial_output") or {}).get("retry") == "transient":
        # Keep only the evidence address and typed need to read; the receipt still owns the words.
        entry["stopped_row"] = {**{key: row[key] for key in ("slot_id", "operation_id", "status", "failure_code", "model",
                                 "operation_state") if key in row},
                                "usage": {"partial_output": {"partial": True, "votes": False, "retry": "transient"}}}
    from ouroboros.review_dispatch import review_operation_binding

    prompt_payload = {"request": asdict(request), "slot": asdict(slot), "session_prompt": prompt,
                      "binding": review_operation_binding(request, slot, successor)}
    return _Choice(seat_id, named, entry=entry, body=body, prompt_payload=prompt_payload)


def _admit_new_generation(ctx: Any, custody: Any, roster: Roster,
                          starts: List[Tuple[str, Dict[str, Any], str, Any, int]]) -> None:
    """A successor START is new generation, so before one is decided or written it rides, as a session seat, the
    known-spend admission every review wave rides (``review_wave_budget_gate``: root and original-group fences,
    fail-open on an unknown) under its original payer's scope (``admit_continuation_starts``); a fence already reached
    refuses at $0. ``starts``: (seat, decision, model, max tokens, prompt chars). Admitted again where it is POSTed,
    replays included (``review_start_submission``); collecting a known run needs no send admission."""
    from ouroboros.review_substrate import admit_continuation_starts
    from ouroboros.tools.review_helpers import review_wave_binding_fence

    admission = admit_continuation_starts(ctx, custody, task_id=roster.task_id, root_task_id=roster.root_task_id, starts=starts)
    if admission is not None:
        fence, remedy = review_wave_binding_fence(admission)
        if admission.get("reason") == "billing_authority_unavailable":
            raise ContinuationRefused("billing_authority_unavailable",
                                      f"{fence}; no successor was started. To continue, {remedy}.")
        raise ContinuationRefused("budget_insufficient", f"known spend has reached the {fence}; no successor was "
                                  f"started. To continue, {remedy}.")


def _retain_sources(custody: Any, task_id: str, choices: List[_Choice]) -> None:
    """Immutable inputs first: the successor body (content-addressed) and the clock-free ``{op}_prompt``."""
    from ouroboros.observability import persist_call, read_call_payload, write_blob

    for choice in choices:
        choice.entry["request_ref"] = write_blob(custody, choice.body, kind="json")
        call_id, payload = f"{choice.entry['operation_id']}_prompt", choice.prompt_payload
        try:
            read_call_payload(custody, task_id=task_id or "review", call_id=call_id)
        except FileNotFoundError:
            persist_call(custody, task_id=task_id or "review", call_id=call_id,
                         call_type=f"{payload['request'].get('call_type') or choice.entry['surface'] + '_review'}_prompt",
                         payload={key: payload[key] for key in ("request", "slot", "session_prompt")},
                         manifest={"surface": choice.entry["surface"], "slot_id": choice.seat_id,
                                   "model": payload["slot"].get("model", ""), "review_operation_binding": payload["binding"]})


def _reopen(seat: Dict[str, Any], entry: Dict[str, Any]) -> None:
    """Supersede the stopped operation in place: its facts, sources and money stay in the seat's history."""
    from ouroboros.review_ledger import ANSWER_NOT_ASKED, UNKNOWN, _blank_answer, _merge_evidence, answer_keys
    from ouroboros.reviewer_slot_config import review_cost_facts

    operation_facts = (*_CLEARED_SEAT_KEYS, "effective", "observed_model", "reported_model", "physical_dispatch_observed",
                       "capability_delta", "coverage", "receipts", "raw_text", "cost_usd", "cost_kind", "owner_pause_preparing",
                       "service_gap")
    sources = [ref for ref in seat.get("source_refs") or [] if isinstance(ref, dict)]
    seat["prior_operations"] = [*(seat.get("prior_operations") or []), {
        "operation_id": seat.get("operation_id"), "status": seat.get("status"), "usd": seat.get("usd"),
        "operation_state": seat.get("operation_state"), "run_id": entry.get("predecessor_run", ""),
        **{key: seat.pop(key) for key in operation_facts if key in seat}}]
    seat["superseded_operation_ids"] = [*(seat.get("superseded_operation_ids") or []), entry["supersedes"]]
    seat["continuations"] = [*(seat.get("continuations") or []), entry]
    seat["historical_source_refs"] = _merge_evidence(seat.get("historical_source_refs") or [],
                                                     [ref for ref in sources if ref.get("role") != "prompt"])
    seat["source_refs"] = [ref for ref in sources if ref.get("role") == "prompt"]
    requested = seat.get("requested") or {}
    seat["effective"] = {**{key: requested.get(key, "") for key in ("route", "model", "effort", "profile", "delivery")},
                         "verdict_method": "", "source": "requested"}
    seat.update(review_cost_facts(None, route=requested.get("route", ""), model=requested.get("model", "")))
    parts = list(seat.get("parts") or [])
    seat.update(operation_id=entry["operation_id"], status="pending", operation_state="in_flight", usd=None,
                observed_model=UNKNOWN, capability_delta=[], coverage="not_asked", raw_text="",
                critical_count=0, parts_answered=[], answers={
                    part: _blank_answer(part, "pending" if part in parts else ANSWER_NOT_ASKED) for part in answer_keys(parts)})


def _record_choice(drive: Any, record: Dict[str, Any], choices: List[_Choice]) -> Dict[str, Any]:
    """The one canonical write: a locked compare of each chosen seat (new choice or active holder claim)."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_state_custody import claim_rejoined_holder
    from ouroboros.utils import utc_now_iso

    decided_at = utc_now_iso()

    def mutate(payload: Dict[str, Any]) -> Dict[str, Any]:
        rows, changed, reopened = [dict(row) for row in payload.get("rows") or []], False, False
        for choice in choices:
            seat = next((row for row in rows if str(row.get("seat_id") or "") == choice.seat_id), None)
            current = str((seat or {}).get("operation_id") or "")
            if choice.rejoin is not None or current == choice.entry.get("operation_id"):
                changed = claim_rejoined_holder(payload, seat, choice) or changed
                continue
            if (seat is None or current != choice.named or ledger.seat_open(seat)
                    or str(seat.get("status") or "") in ledger.ANSWERED_STATUSES):
                raise ContinuationRefused("state_changed", f"seat {choice.seat_id} changed before the choice was recorded")
            _reopen(seat, {**choice.entry, "decided_at": decided_at})
            changed = reopened = True
        if not changed:
            raise ledger.RecordUnchanged()
        if not reopened:
            return {**payload, "rows": rows}
        before = dict(payload.get("verdict") or {})
        # The same recorded-decision reduction as a settlement: a reopen never re-derives an older body's decisions.
        verdict = ledger.reduce_verdict(rows, dispatch_refusal=payload.get("dispatch_refusal"), pending=True,
                                        recorded=ledger._recorded_decisions(before, rows))
        verdict.update({key: list(before.get(key) or []) for key in (*ledger.HEAVY_VERDICT_FIELDS, "degraded_reasons", "wave_failures")})
        return {**payload, "rows": rows, "verdict": verdict, "state": ledger.STATE_PENDING, "cost": ledger.record_cost(rows),
                "panel": {**dict(payload.get("panel") or {}), "not_reached": ledger.panel_not_reached(rows)}}

    return ledger.revise_record(drive, str(record["record_id"]), mutate) or record


def current_decisions(record: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """seat_id -> the recorded decision whose successor is that seat's current, still open operation."""
    from ouroboros.review_ledger import seat_open

    return {str(row.get("seat_id") or ""): decision for row in record.get("rows") or []
            if seat_open(row) and (decision := _last_decision(row))}


def checkout_reader_before_handoff(custody, record, seat, checkout) -> str:
    """Positive proof from a recorded successor and its exact START: `decided`, `unsent`, or unknown.

    A choice without a START cannot be carried to a worker; only `unsent` can account for a registered preparer.
    To replace files, the caller holds the checkout's custody locks, shared with the successor's handoff write.
    """
    from ouroboros.delegate_custody import invocation_record
    from ouroboros.delegate_invocation import never_entered
    from ouroboros.review_dispatch import invocation_mismatch
    from ouroboros.tools.review_subject import readonly_scope_root

    decision, sid = _last_decision(seat), seat.get("seat_id")
    rid, task, op = record.get("record_id"), record.get("task_id"), seat.get("operation_id")
    prior, surface = decision.get("supersedes"), decision.get("surface")
    if (not all((rid, task, sid, prior, surface)) or seat.get("status") != "pending"
            or seat.get("operation_state") != "in_flight" or seat.get("physical_dispatch_observed")
            or (seat.get("usage_ref") or {}).get("delegated_run_id")
            or prior not in (seat.get("superseded_operation_ids") or ())
            or op != successor_operation_id(rid, sid, prior)):
        return ""
    token = successor_invocation_id(rid, sid, op)
    if decision.get("invocation_id") != token:
        return ""
    start = invocation_record(custody, token)
    if start is None:  # the recorded decision exists; a readable modern store has not projected its START
        return "decided"
    expected = {"task_id": task, "slot_id": sid, "operation_id": op, "surface": surface}
    if (never_entered(start)
            and not invocation_mismatch(start, expected, set()) and readonly_scope_root(start.get("request") or {}) == checkout):
        return "unsent"
    return ""


def continued_operations(record: Dict[str, Any]) -> List[str]:
    """The current operations of a record's continued seats: a left wave's duty and late mark name them,
    so a continued seat's later settlement is never deduplicated into the earlier one's."""
    return sorted(str(row.get("operation_id") or "") for row in record.get("rows") or []
                  if row.get("superseded_operation_ids"))


def frozen_rows(custody: Any, record: Dict[str, Any], attempt: Any, *, stop: Any = None) -> Iterator[Tuple[str, str, Dict[str, Any]]]:
    """``(surface, slot_id, row)``: each exact stopped row a recorded Continue superseded, as its decision kept it
    (``stopped_row``), for a late mark's words only (``review_owner_custody.recover_stop_words``); it votes nothing
    and never replaces the current roster. One per decision, so a seat continued twice yields both of its stops. A
    decision proves its row only when that row names the decision's predecessor operation and seat, the successor is
    that decision's own (``successor_operation_id``), the seat's lineage and the attempt row's current roster row of
    that seat both list the predecessor (``superseded_operation_ids``), and the predecessor's START binds the same
    task, seat, operation and surface (#3813). Anything unproven is skipped, never inferred."""
    from ouroboros.review_pause import _ask_stop, _left_rows
    from ouroboros.delegate_invocation import invocation_state
    from ouroboros.review_dispatch import invocation_mismatch

    rid, task = str(record.get("record_id") or ""), str(record.get("task_id") or "")
    carried = {(kind, slot): {str(op) for op in row.get("superseded_operation_ids") or ()}
               for kind, slot, row in (_left_rows(attempt) if attempt is not None else ())}
    for seat in record.get("rows") or []:
        sid = str(seat.get("seat_id") or "")
        lineage = {str(op) for op in seat.get("superseded_operation_ids") or ()}
        for entry in seat.get("continuations") or []:
            row, prior, token = entry.get("stopped_row"), str(entry.get("supersedes") or ""), entry.get("predecessor_invocation_id")
            surface = str(entry.get("surface") or "")
            if (not isinstance(row, dict) or not prior or not token or str(row.get("operation_id") or "") != prior
                    or str(row.get("slot_id") or sid) != sid or prior not in lineage or prior not in carried.get((surface, sid), ())
                    or entry.get("operation_id") != successor_operation_id(rid, sid, prior)):
                continue
            _ask_stop(stop)
            start = invocation_state(custody, str(token))
            binding = {"task_id": task, "slot_id": sid, "operation_id": prior, "surface": surface}
            if root_task := getattr(attempt, "root_task_id", ""):
                binding["root_task_id"] = root_task
            if start is None or invocation_mismatch(start, binding, set()):
                continue
            yield surface, sid, {**row, "pending_invocation_id": str(token), "frozen_by": str(entry["operation_id"])}


def _stop_seat_key(seat):
    return tuple(str(seat.get(key) or "") for key in ("surface", "slot_id", "operation_id"))


def _stop_partial(seat):
    return (seat.get("usage") or {}).get("partial_output") or {}


def stop_read_publication_facts(outcome, seats):
    """The whole wave already reported these exact stops, as words or a final gap. Never claim a transient read."""
    keys = {_stop_seat_key(seat) for seat in seats if seat.get("operation_id")
            and (partial := _stop_partial(seat)).get("retry") != "transient"
            and (partial.get("text") or partial.get("gap"))}
    return {**(outcome or {}), "stop_read_owned": json.dumps(sorted(keys))} if keys else outcome


def late_stop_reads(duty, record, attempt, seats, *, stop=None):
    """``(history, readable, elsewhere)`` for the room, never for the verdict or attempt. A Continue's notice reads
    its new generation. The exact base stop_read duty owns superseded stops and those Continue left in place;
    after its publication, only proven words or final gaps are owned. One addressed lookup, no history scan.
    """
    from ouroboros import store
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark
    from ouroboros.late_review_marks import OWED_SET
    from ouroboros.review_pause import _ask_stop, _custody_root, _left_binding, _left_mark_id, _left_publication_id, _left_review_root

    root = _custody_root(duty)
    history = list(frozen_rows(root, record, attempt, stop=stop))
    if not (attempt is not None and duty.get("continued") and duty["surface"] == "change"
            and duty["task_id"] == attempt.task_id and _left_binding(duty, attempt) == "record"):
        return history, seats, []
    current = {_stop_seat_key(seat) for seat in seats if _stop_partial(seat) and seat.get("operation_id")
               and seat["operation_id"] not in duty["continued"]}
    if not (history or current):
        return history, seats, []
    base = {**duty, "continued": ()}
    mark_id = _left_mark_id(base)
    _ask_stop(stop)
    with store.open_store(root, write=False) as txn:
        held = txn.get_row(OWED_SET, mark_id) or {}
    owner = held.get("left_review") or {}
    if (owner.get("left") == "stop_read" and owner.get("task_id") == duty["task_id"]
            and _left_mark_id(owner) == mark_id and _left_binding(owner, attempt) == "record"
            and _left_review_root(owner) == _left_review_root(duty)):
        history = []  # this exact base still owes the same reads
    else:
        _ask_stop(stop)
        mark = ChronicleStore(root).get(mark_id) or {}
        publication = mark["review"] if is_late_review_mark(mark) else held.get("record") or {}
        subject = publication.get("subject") or {}
        if (publication.get("publication_id") != _left_publication_id(base) or publication.get("task_id") != duty["task_id"]
                or subject.get("retry_key") != duty["retry_key"] or subject.get("record_id") != duty["record_id"]):
            return history, seats, []
        try:
            owned = json.loads((publication.get("outcome") or {}).get("stop_read_owned") or "[]")
        except (TypeError, ValueError):
            return history, seats, []
        keys = {tuple(key) for key in owned if isinstance(key, list) and len(key) == 3
                and all(isinstance(part, str) and part for part in key)} if isinstance(owned, list) else set()
        history = [item for item in history if (*item[:2], item[2]["operation_id"]) not in keys]
        current.intersection_update(keys)
    readable, elsewhere = [], []
    for seat in seats:
        if _stop_seat_key(seat) in current:
            # Keep the failed seat's recorded state, not a second reading or an old transient gap.
            elsewhere.append({**seat, "usage": {k: v for k, v in seat["usage"].items() if k != "partial_output"}})
        else:
            readable.append(seat)
    return history, readable, elsewhere


def _decision_author(record: Dict[str, Any], decision: Dict[str, Any]) -> str:
    return str(decision.get("decided_by_task") or record.get("task_id") or "")


def _decision_holder(record: Dict[str, Any], decision: Dict[str, Any]) -> str:
    return str(decision.get("holder_task_id") or _decision_author(record, decision))


def _generation(record: Dict[str, Any], seat: Dict[str, Any], decision: Dict[str, Any]) -> Tuple[Any, ...]:
    """One choice's exact generation: its successor, target and START token, its author and active holder, and its
    seat's superseded chain and continuation count. A later choice or holder claim moves at least one of them."""
    return (*(str(decision.get(key) or "") for key in ("operation_id", "supersedes", "invocation_id")),
            _decision_author(record, decision), _decision_holder(record, decision),
            len(seat.get("continuations") or ()), tuple(str(op) for op in seat.get("superseded_operation_ids") or ()))


def unsent_decisions(drive: Any, doc: Dict[str, Any], seats: List[Dict[str, Any]], *, author: str = "",
                     attempt: Any = None, attempt_root: Any = None, settlement: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Plan ``not_dispatched`` closures for choices whose verified holder ended before dispatch (uncarried or stopped at
    ``HANDOFF_UNSENT``), from ``doc``, the record its caller already read strictly: no second read here, whose failure
    could only drop the checks below. The attempt-row CAS and START retirement run inside ``settlement["accept"]``
    under the ledger lock, which recomputes each generation and live holder on the locked record."""
    from ouroboros.review_state_custody import confirm_unsent_continuation_row, continuation_decision_state, plan_unsent_continuation_rows

    owner, decisions = str(author or ""), current_decisions(doc)
    rows_by_seat = {str(r.get("seat_id") or ""): r for r in doc.get("rows") or [] if isinstance(r, dict)}
    carried = {(str(s.get("slot_id") or ""), str(s.get("operation_id") or "")) for s in seats
               if str(s.get("operation_state") or "") != "not_dispatched"}
    live_ops, closable = continuation_decision_state(drive, doc, seats, ended_owner=owner)
    observed = {(sid, str(d["operation_id"])): _generation(doc, rows_by_seat.get(sid) or {}, d)
                for sid, d in decisions.items() if d.get("operation_id")}
    planned = plan_unsent_continuation_rows(drive, attempt_root, attempt, decisions, closable, carried, live_ops)
    confirmed_seats: Dict[str, Dict[str, Any]] = {}
    if settlement is not None:
        def accept(prior: Dict[str, Any], seat: Dict[str, Any], raw: Dict[str, Any]) -> bool:
            state, op_id, dec = str(raw.get("operation_state") or ""), str(raw.get("operation_id") or ""), _last_decision(seat)
            if state not in {"not_dispatched", "custody_lost"} or not dec or str(dec.get("operation_id") or "") != op_id:
                return True
            sid = str(seat.get("seat_id") or "")
            key, gen = (sid, op_id), _generation(prior, seat, dec)
            if observed.get(key) != gen or op_id in continuation_decision_state(drive, prior, seats, ended_owner=owner)[0]:
                return False
            if state == "not_dispatched":
                if key not in planned or (after := confirm_unsent_continuation_row(drive, attempt_root, attempt, sid, dec)) is None:
                    return False
                confirmed_seats[sid] = after
            return True
        settlement.update(live_operations=live_ops, accept=accept, confirmed_seats=confirmed_seats)
    return [{"slot_id": sid, "operation_id": op, "operation_state": "not_dispatched", "status": "not_dispatched",
             "parts": list((rows_by_seat.get(sid) or {}).get("parts") or []), "late_result_pending": False,
             # A stored row can still carry the predecessor's price. Only the local refusals prove a new zero.
             "cost_usd": 0.0 if preview.get("failure_code") in _UNSENT_CAUSES else preview.get("cost_usd"),
             "failure_code": str(preview.get("failure_code") or START_UNSENT),
             **{key: str(preview.get(key) or "continuation decided, never sent") for key in ("reported_cause", "error")}}
            for (sid, op), preview in planned.items()]


def _fenced(ctx: Any, task_id: str) -> bool:
    """Stop (a durable cancellation), a budget pause or the owner's Pause of the deciding task (a Continue successor,
    not the review's ended task): nothing new is decided. Its Stop is the canonical one (``review_stop_cause``). The
    owner's fence is read as an author's drain reads it (``review_pause.author_paused``): unreadable is open."""
    from ouroboros.budget_pause import dispatch_fenced
    from ouroboros.owner_pause import _member_coordinates, fence_closed, read_fence
    from ouroboros.review_custody import review_retry_cancelled

    if review_retry_cancelled(ctx) or dispatch_fenced(str(getattr(ctx, "task_id", "") or task_id)):
        return True
    root_drive, root_task_id, member = _member_coordinates(ctx)
    try:
        fence = read_fence(root_drive, root_task_id) if root_drive and root_task_id else {}
    except Exception:
        return False
    return bool(fence_closed(fence) and member not in (fence.get("selected_members") or {}))


def _await_publication(ctx: Any, task_id: str, ends: Dict[str, str], *, publisher: Any = None) -> None:
    """Wait for the workers of chosen operations to finish publishing before reuse of their custody keys.

    A rejoin of an already-bound run waits for only the exact old publisher, never a replacement observer.
    Its local settlement wait is bounded even when the original window had no clock. Both wait paths honor
    Stop, Pause and the original window narrowed by the author deadline and task window."""
    from ouroboros import review_pause
    from ouroboros.config import NESTED_SETTLEMENT_MARGIN_SEC
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK

    limit = time.monotonic() + NESTED_SETTLEMENT_MARGIN_SEC if publisher is not None else math.inf
    read_at = float("-inf")
    while True:
        with _ACTIVE_LOCK:
            if publisher is None:
                live = sorted(ends.keys() & {entry.operation_id for entry in _ACTIVE.values()})
            else:
                live = [publisher.operation_id] if _ACTIVE.get(publisher.key) is publisher else []
        if not live:
            return
        if time.monotonic() >= limit:
            raise ContinuationRefused("publication_pending", "the earlier worker is still publishing its settlement")
        if time.monotonic() - read_at >= review_pause.DETACH_POLL_SEC:
            read_at = time.monotonic()
            if _fenced(ctx, task_id):
                raise ContinuationRefused("stopped_or_paused", "the owning task is stopped or entering a pause while "
                                          f"{', '.join(live)} still publishes its settlement; nothing was decided")
            if any((left := _remaining_seconds(ctx, ends[op])) is not None and left <= 0 for op in live):
                raise ContinuationRefused("window_spent", "the original review window ended while the stopped run "
                                          "still published its settlement; start a fresh review instead")
        time.sleep(min(PUBLICATION_POLL_SEC, max(0.0, limit - time.monotonic())))


def await_bound_plan_publication(ctx, request, slot, participant, window_end: str) -> bool:
    """The published unbound receipt cannot observe the now-bound run. Keep its publisher's custody intact."""
    from ouroboros.review_live_join import recorded_live_review_attempt
    from ouroboros.review_operation import START_UNBOUND

    entry = recorded_live_review_attempt(request, slot, participant)
    if entry is None or not entry.event.is_set():
        return True
    usage = getattr(entry.actor, "usage", None) or {}
    if usage.get("custody_state") == START_UNBOUND and usage.get("pending_invocation_id") == participant.get("pending_invocation_id"):
        try:
            _await_publication(ctx, request.task_id, {entry.operation_id: window_end}, publisher=entry)
        except ContinuationRefused:
            return False  # the accepted run stays pending; an explicit repeat or read can observe it at $0
    return True


def _drop_replays(ctx: Any, superseded: set) -> None:
    """This process's settled replays, pending tokens and no-resend marks of superseded operations go stale."""
    from ouroboros.review_custody import _ACTIVE_LOCK, _NO_RESEND

    with _ACTIVE_LOCK:
        for cache in (getattr(ctx, "_review_settled_attempts", None), getattr(ctx, "_review_pending_invocations", None)):
            if isinstance(cache, dict):
                for key in [k for k, v in cache.items() if str(getattr(v, "operation_id", "") or (
                        v.get("operation_id") if isinstance(v, dict) else "") or "") in superseded]:
                    cache.pop(key, None)
        for key in [k for k, operation in _NO_RESEND.items() if operation in superseded]:
            _NO_RESEND.pop(key, None)


def _continuation_catalog(source, body, gateway, preparation, *, remote, preference):
    """One read for a tier or a local ASK turn. Only that framing has a binding text budget."""
    from ouroboros.claudexor_daemon import ensure_owned_gateway
    from ouroboros.execution_domain import run_gateway
    from ouroboros.gateways.claudexor import catalog_ask_limits
    from ouroboros.review_session_preparation import checked_review_catalog

    basis = (source.get("work_order_source_request") or {}).get("first_send_basis")
    staged = remote or basis in ("remote_http_body", "remote_body_unobserved")
    ask = ((body.get("_thread_id") or body.get("_use_thread"))
           and body.get("mode") == "ask" and "continueFrom" not in body)
    try:
        if ask and not staged and gateway is None:
            # Reading limits alone must not enable credits or claims on an older unbound start.
            gateway = run_gateway(source, ensure_owned_gateway)
            preparation.callback(gateway.close)
        staged = staged or getattr(gateway, "stages_workspace", False)
        local_ask = ask and not staged
        if not (preference or local_ask):
            return None, None, staged
        harness = body["primaryHarness"]
        catalog = checked_review_catalog(gateway.agent_capabilities(), harness)
        limits = catalog_ask_limits(gateway, catalog, strict_for=harness) if local_ask else None
        return catalog, limits, staged
    except Exception as exc:
        raise ContinuationRefused(getattr(exc, "code", "") or "review_capability_unread", str(exc)) from exc


def _continuation_source_request(source: dict, body: dict, *, stages_workspace: bool,
                                 ask_limits: Optional[dict] = None) -> dict:
    """For a new local ASK turn an empty projection withdraws any earlier budget.
    Other commands only compare with the earlier budget. Remote sizing waits for staging."""
    from ouroboros.review_session_preparation import ENGINE_POST_BODY_BYTES, _turn_chars, measure_local_start

    # Neither a predecessor's prompt nor its processing establishes the new command's facts.
    facts = {k: copy.deepcopy(v) for k, v in (source.get("work_order_source_request") or {}).items()
             if k not in ("original_prompt_sha256", "processing")}
    (facts.get("turn_sources") or {}).pop("prompt", None)
    if stages_workspace:
        if "first_send_basis" in facts:
            facts["first_send_basis"] = "remote_body_unobserved"
        facts.pop("first_send_chars", None)
        facts.pop("first_send_bytes", None)
    else:
        size = measure_local_start(body, facts, plan=bool(body.get("_thread_id") or body.get("_use_thread")))
        if size > ENGINE_POST_BODY_BYTES:
            raise ContinuationRefused("input_too_large", f"Review continuation POST needs {size} bytes. "
                                      f"The limit is {ENGINE_POST_BODY_BYTES} bytes. Nothing was sent.")
        if ask_limits is not None:
            facts.pop("input_limit", None)
            if current := ask_limits.get(body["primaryHarness"]):
                facts["input_limit"] = dict(current)
    if isinstance(limit := facts.get("input_limit"), dict):
        limit.pop("prompt_chars", None)
        limit.pop("fits", None)
        if not stages_workspace and type(budget := limit.get("prompt_budget")) is int and budget >= 0:
            chars = _turn_chars(body)
            if ask_limits is not None and chars > budget:
                raise ContinuationRefused("input_too_large", f"Review continuation needs {chars} Unicode scalars. "
                                          f"The ASK text budget is {budget}. Nothing was sent.")
            limit.update(prompt_chars=chars, fits=chars <= budget)
    return facts


def _start_requested(custody: Any, task_id: str, slot_id: str, decision: Dict[str, Any],
                     record: Dict[str, Any], closes: Optional[datetime], ctx: Any = None) -> Optional[bool]:
    """Write the successor's START_REQUESTED from the RECORDED body (first wins per token): True when written, False
    when an earlier call wrote it, ``None`` when ``closes`` (``_window_closes``, read before this call's steps) passed
    first, so nothing was written. The START records that instant (``generation_end_at``, where the executor admits
    its POST and stops it generating) and asks the engine for no more than what remains of it once written. A
    read-only seat's released checkout is resolved from ``record`` into the START row's exact mapping (``RESTORE_KEY``)
    and put back before the START is written, within that window; every POST puts it back again
    (``review_session_custody.prepare_continuation_send``). A failure here is the choice's typed unsent refusal."""
    from ouroboros import delegate_custody as custody_module
    from ouroboros._usage_rows import REVIEW_ATTRIBUTION_KEYS
    from ouroboros.claudexor_credit_dispatch import add_session_approval, native_credit_route
    from ouroboros.delegate_invocation import HANDOFF_UNSENT
    from ouroboros.deadline_utils import bounded_seconds
    from ouroboros.execution_domain import is_remote_ref, recorded_ref, run_gateway
    from ouroboros.observability import read_blob_ref
    from ouroboros.review_execution import _CLAUDEXOR_MAX_SECONDS
    from ouroboros.review_session_preparation import prepare_review_processing
    from ouroboros.review_session_usage import processing_for_start

    token = str(decision["invocation_id"])
    if custody_module.invocation_record(custody, token):
        return False
    body = read_blob_ref(custody, decision["request_ref"], expected_kind="json")
    body.pop("creditApproval", None)  # an older unprojected choice must not carry its predecessor's grant
    origin = custody_module.invocation_record(custody, str(decision.get("origin_invocation_id") or "")) or {}
    source = custody_module.invocation_record(custody, str(decision.get("predecessor_invocation_id") or "")) or origin
    # Only a start that recorded its own choice can lend it. Older slots
    # could carry a retired default that their sessions never requested.
    preference = origin.get("row_processing") if isinstance(origin.get("row_processing"), str) else None
    proof = (origin.get("processing") or {}).get("choice")
    if remote := is_remote_ref(recorded_ref(source)):
        # Narrow the projection on the predecessor's recorded route, before restoring a copy or reaching the engine.
        wall_end = _window_closes(ctx, str(decision.get("window_end") or ""), remote=True)
        closes = min((end for end in (closes, wall_end) if end is not None), default=None)
        if (left := _seconds_left(closes)) is not None and left <= 0:
            return None
    restore = _readonly_restore(custody, record, body, origin, str(decision.get("decided_by_task") or task_id))
    if restore:
        from ouroboros.tools.review_checkout import CheckoutTimeOver, checkout_watch
        from ouroboros.tools.review_subject import restore_released_subject
        from ouroboros.tools.shell_process import CommandStopped

        try:
            restore_released_subject(custody, restore, record_task=task_id,
                                     watch=checkout_watch(custody, task_id, ctx, closes=closes))
        except CheckoutTimeOver:  # ``closes``, or the task's own time that narrows it
            return None
        except CommandStopped as exc:
            raise ContinuationRefused("stopped_or_paused", "the owning task was stopped while the reviewed copy was "
                                      "being put back") from exc
        except ValueError as exc:
            raise ContinuationRefused("subject_unavailable", str(exc)) from exc
    from ouroboros.claudexor_daemon import ensure_owned_gateway
    from ouroboros.delegate_custody_current import run as custody_run
    from ouroboros.delegate_pending import replay_store_unproven
    from ouroboros.delegate_registration_policy import continued_binding, resolve_for_start, retire_unstarted
    from ouroboros.delegate_workspace_hold import start_workspace

    stopped = custody_run(custody, str(decision["continues_run"])) if decision.get("continues_run") else None
    predecessor_store = str(getattr(stopped, "daemon_store_id", "") or "")
    project_id, owned, written = str(source.get("project_id") or ""), False, False
    scope, gateway, registration_resolution = body.get("scope") or {}, None, None
    bound_project = project_id if decision.get("thread_id") else ""
    bound_binding = continued_binding(source, bound_project) if bound_project else None
    uses_registration = (scope.get("kind") == "project" and not scope.get("ephemeral")
                         and (bound_project or not decision.get("thread_id")))
    # The predecessor's recorded workspace fact (its thread's folder included), else what its body and root name.
    workspace = str(source.get("registration_workspace") or "") or start_workspace(body, source.get("execution_root"))
    registry_preparation = ExitStack()
    try:  # a gateway that registered the root holds the registration it adopted until the START below lands
        if predecessor_store or uses_registration or workspace or preference:
            # A wrong store cannot decide this first send's fate. Leave the choice unprojected so
            # returning to its store can send it once, even if no registration is needed.
            gateway = run_gateway(source, ensure_owned_gateway)
            if why := replay_store_unproven({"daemon_store_id": predecessor_store}, getattr(gateway, "store_identity", "")):
                raise ContinuationRefused("invocation_store_unproven", why)
        catalog, ask_limits, staged = _continuation_catalog(
            source, body, gateway, registry_preparation, remote=remote, preference=preference)
        if uses_registration:  # the stopped one-shot's registration may be retired; a thread cannot retarget
            project_id, owned_id, persistent, _, registration_resolution = resolve_for_start(
                custody, gateway, str(scope.get("root") or ""), "", str(body.get("access") or "readonly"),
                task_id=task_id, invocation_id=token, preparation=registry_preparation,
                bound_project_id=bound_project, bound_resolution=bound_binding)
            owned = bool(owned_id)
        if native_credit_route(body.get("primaryHarness", ""), gateway):
            from ouroboros.review_substrate import continuation_payer_scope
            from ouroboros.usage_accounting import usage_scope

            # Projection runs outside the selection locks. Only START freezes the new grant on this engine.
            with usage_scope(continuation_payer_scope(ctx, custody, task_id=task_id, decision=decision,
                                                      surface=str(decision["surface"]))):
                add_session_approval(gateway, body, ctx=ctx)
        # The live slot is gone. Its first START owns both the preference and the proof,
        # even when the preceding command is itself a continuation.
        processing_facts = {}
        prepare_review_processing(
            body, preference=preference, origin=proof, facts=processing_facts,
            engine=recorded_ref(gateway) or recorded_ref(source),
            capabilities=catalog)
        left = _seconds_left(closes)
        if left is not None and left <= 0:
            return None
        if left is not None:
            now = bounded_seconds(left, default=1, maximum=_CLAUDEXOR_MAX_SECONDS)
            body["maxSeconds"] = min(int(body.get("maxSeconds") or now), now)
        facts = _continuation_source_request(source, body, stages_workspace=staged, ask_limits=ask_limits)
        facts.update(processing_facts)
        # The successor continues its stopped run (or that run's thread) where that run was admitted: the start is for that
        # store, and its first send or exact replay goes nowhere else (``replay_store_unproven``). A predecessor bound to
        # no store (an older engine or receipt) leaves "" and the earlier replay rule; never the cached handshake.
        from ouroboros.delegate_engine_claims import opt_in  # its create goes only through a start claim (#5147)

        written = custody_module.record_start_requested(
            custody, gateway=gateway if uses_registration else None, registration_resolution=registration_resolution,
            run_id="", task_id=task_id, idempotency_key=token, invocation_id=token,
            daemon_store_id=predecessor_store, registration_workspace=workspace,
            handshake_store_id=str(getattr(gateway, "store_identity", "") or ""),
            operation_id=decision["operation_id"], max_seconds=int(body.get("maxSeconds") or 0), request=body,
            handoff=HANDOFF_UNSENT,  # this newly selected START has left nowhere yet (``delegate_invocation``)
            **opt_in(gateway),
            continuation_of="" if decision.get("thread_id") else str(decision.get("continues_run") or ""),
            surface=decision["surface"], slot_id=slot_id, route=str(source.get("route") or ""),
            project_id=project_id, project_owned=owned, work_order_source_request=facts,
            processing=processing_for_start(processing_facts, proof),
            **({"row_processing": preference} if preference is not None else {}),
            **({"project_persistent": persistent} if registration_resolution is not None else {}),
            prompt_cache_ttl=source.get("prompt_cache_ttl") or None, **({RESTORE_KEY: restore} if restore else {}),
            **({"engine_ref": source["engine_ref"]} if source.get("engine_ref") else {}),  # the predecessor's engine
            **({"generation_end_at": closes.isoformat()} if closes is not None else {}),
            **{key: str(source.get(key) or "") for key in ("root_task_id", "parent_task_id", "category", "source",
                                                           *REVIEW_ATTRIBUTION_KEYS, "authority_source", "execution_root", "target_root")})
    except Exception as exc:
        if getattr(exc, "code", "") == "registration_replaced":
            owned = False
        raise
    finally:
        registry_preparation.close()
        if gateway is not None:
            try:
                if owned and not written:
                    # A failed write may have landed. Count even this token as a possible use.
                    retire_unstarted(custody, gateway, project_id, task_id=task_id, resolution=registration_resolution)
            except Exception:
                logging.getLogger(__name__).warning("Successor project cleanup deferred for %s", token, exc_info=True)
            finally:
                gateway.close()
    if not written:
        raise ContinuationRefused("start_request_unwritable", "the successor start request could not be recorded; nothing was sent")
    return True


def _settle_unsent(drive: Any, record: Dict[str, Any], unsent: Dict[str, Tuple[Dict[str, Any], str]]) -> Dict[str, Any]:
    """A successor no roster row carried is never sent: its seat settles as that successor's typed
    ``not_dispatched`` outcome through the ledger's own collected settlement (``WINDOW_SPENT``: offered no
    more; ``START_UNSENT``: offered again); the target run and every earlier fact stay history."""
    from ouroboros.review_ledger import settle_from_collected

    raws = [{"slot_id": seat_id, "operation_id": decision["operation_id"], "status": "not_dispatched",
             "operation_state": "not_dispatched", "cost_usd": 0.0, "failure_code": code, "reported_cause": _UNSENT_CAUSES[code]}
            for seat_id, (decision, code) in unsent.items()]
    return settle_from_collected(drive, str(record["record_id"]), raws) or record


def _retire_start(custody: Any, task_id: str, seat_id: str, decision: Dict[str, Any], code: str) -> None:
    """A START no roster row carries can never be sent: its definite refusal (the existing START_FAILED fact)
    keeps every collector and recovery from sending it later."""
    from ouroboros import delegate_custody
    from ouroboros.delegate_registration_policy import engine_facts, record_persistent, registration_proof

    token = str(decision["invocation_id"])
    start = delegate_custody.invocation_record(custody, token) or {}
    if start.get("state") != "pending":
        return
    duty = {}
    resolution = start.get("project_resolution") or {}
    if (start.get("project_id") and start.get("project_owned") and not record_persistent(start)
            and "creator_invocation" not in resolution):
        duty = {"project_id": start["project_id"], "project_retention_reason": code,
                "registration_owed": {**engine_facts(resolution or start), **registration_proof(resolution)}}
    if not delegate_custody.emit(custody, delegate_custody.START_FAILED, {
            "run_id": "", "invocation_id": token, "task_id": task_id, "reason": code, "definite": True,
            "surface": str(decision["surface"]), "slot_id": seat_id, **duty}):
        raise ContinuationRefused("start_retirement_unwritable", "the never-sent start could not be retired")


def unsent_row(row: Dict[str, Any], decision: Dict[str, Any], binding: Dict[str, Any], code: str) -> Dict[str, Any]:
    """The roster row of a successor settled as never sent: it names the successor and carries no token."""
    kept = {key: value for key, value in row.items() if key not in (*_CLEARED_ROW_KEYS, "pending_invocation_id", "usage")}
    return {**kept, "operation_id": decision["operation_id"], "operation_state": "not_dispatched", "status": "not_dispatched",
            "cost_usd": 0.0, "cost_kind": "measured", "cost_estimate": None,
            "late_result_pending": False, "failure_code": code, "reported_cause": _UNSENT_CAUSES[code],
            "error": _UNSENT_CAUSES[code], "not_dispatched_reason": _UNSENT_CAUSES[code], "usage": {},
            "recovery_binding": {key: value for key, value in binding.items() if key != "pending_invocation_id"},
            "superseded_operation_ids": [*(row.get("superseded_operation_ids") or []), str(decision["supersedes"])]}


def project_decisions(ctx: Any, custody: Any, record: Dict[str, Any], roster: Roster,
                      decisions: Optional[Dict[str, Dict[str, Any]]] = None, *, drive: Any = None) -> Dict[str, Any]:
    """Bring every projection in line with the recorded decisions (idempotent; explicit callers only).

    Order: the checking copy's holder, START_REQUESTED, the roster row, then this process's replays,
    so a passive reader always finds either the stopped row or a successor with its start recorded.
    A successor no roster row carried yet meets today's Stop/pause and the RECORDED window: none of it
    left, or a START an earlier call wrote and never carried, settles the seat unsent through that same
    row's compare-and-swap, so a concurrent carry wins it instead (``Roster.transition``). Returns
    ``{"written": seats whose start this call recorded and carried, "spent" / "unsent": seats settled
    unsent (window ended / start never sent), "record": the record after}``; any failure is
    ``ContinuationUnsent`` (the choice stands)."""
    from ouroboros.review_ledger import ledger_root

    decisions = current_decisions(record) if decisions is None else decisions
    try:
        return _project(ctx, custody, record, roster, decisions, drive if drive is not None else ledger_root(ctx))
    except ContinuationUnsent:
        raise
    except Exception as exc:  # whatever failed after the choice, the choice is recorded and a repeat repairs it
        raise ContinuationUnsent(exc.reason if isinstance(exc, ContinuationRefused) else "projection_failed",
                                 str(exc) if isinstance(exc, ContinuationRefused) else f"{type(exc).__name__}: {exc}",
                                 [{"seat_id": seat_id, "operation_id": decision["operation_id"],
                                   "continues": decision["supersedes"]} for seat_id, decision in decisions.items()]) from exc


def _project(ctx: Any, custody: Any, record: Dict[str, Any], roster: Roster,
             decisions: Dict[str, Dict[str, Any]], drive: Any) -> Dict[str, Any]:
    from ouroboros.delegate_custody import invocation_record
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_operation import recorded_review_assignment

    written, fresh, joined, bindings, unsent, slots = [], {}, [], {}, {}, {}
    def kept_unsent(seat_id, row):
        # Only these two outcomes belong to the unsent-start repair. A transport refusal has its own receipt.
        code = row.get("failure_code")
        if row.get("operation_state") == "not_dispatched" and code in _UNSENT_CAUSES:
            unsent[seat_id] = code
            return True
        return False

    for seat_id, decision in decisions.items():
        request, slots[seat_id] = recorded_review_assignment(
            custody, task_id=roster.task_id, surface=str(decision["surface"]),
            row={"operation_id": decision["operation_id"], "slot_id": seat_id}, retry_key=roster.retry_key,
            root_task_id=roster.root_task_id, review_contract=roster.review_contract)
        slot = slots[seat_id]
        bindings[seat_id] = {**review_operation_binding(request, slot, str(decision["operation_id"])),
                             "pending_invocation_id": str(decision["invocation_id"])}
        row = roster.carried(seat_id)
        operation = str(row.get("operation_id") or "")
        if operation == str(decision["operation_id"]):  # another call already moved this row
            if not kept_unsent(seat_id, row):
                joined.append(seat_id)  # carried: possibly sent, so it is only ever joined or replayed exactly
            continue
        if operation != str(decision["supersedes"]):
            raise ContinuationRefused("roster_changed", f"seat {seat_id}'s roster row names {operation or 'nothing'}, "
                                      f"not {decision['supersedes']}")
        # Collectors send only what a roster row carries: a row still naming the stopped operation proves no POST.
        if _fenced(ctx, roster.task_id):  # the deciding task's controls, as at the choice: before any START or copy
            raise ContinuationRefused("stopped_or_paused", "the owning task is stopped or entering a pause")
        closes = _window_closes(ctx, str(decision.get("window_end") or ""))
        left = _seconds_left(closes)
        code = (WINDOW_SPENT if left is not None and left <= 0 else
                START_UNSENT if invocation_record(custody, str(decision["invocation_id"])) else "")
        if not code:
            fresh[seat_id] = closes  # the instant, carried into the START: the steps below take from it
            continue
        now = roster.transition(seat_id, decision, lambda current, d=decision, b=bindings[seat_id], c=code: unsent_row(current, d, b, c))
        if not kept_unsent(seat_id, now):
            joined.append(seat_id)  # another call carried it between the read and the swap: join it
    if fresh:  # the recorded successor body is what would be sent
        from ouroboros.observability import read_blob_ref

        bodies = {seat_id: read_blob_ref(custody, decisions[seat_id]["request_ref"], expected_kind="json") for seat_id in fresh}
        _admit_new_generation(ctx, custody, roster, [(seat_id, decisions[seat_id], str(slots[seat_id].model),
                                                      slots[seat_id].max_tokens, len(str(bodies[seat_id].get("prompt") or "")))
                                                     for seat_id in fresh])
    for seat_id, closes in fresh.items():
        decision = decisions[seat_id]
        transfer_checking_copy(custody, roster.task_id, str(decision["supersedes"]), str(decision["operation_id"]))
        recorded_now = _start_requested(custody, roster.task_id, seat_id, decision, record, closes, ctx)
        now = roster.transition(seat_id, decision, lambda current, d=decision, b=bindings[seat_id], ended=recorded_now is None: (
            unsent_row(current, d, b, WINDOW_SPENT) if ended else continued_row(current, d, b)))  # ended: no START written
        if not kept_unsent(seat_id, now):
            (written if recorded_now and now.get("operation_state") != "not_dispatched" else joined).append(seat_id)
    for seat_id, code in unsent.items():
        _retire_start(custody, roster.task_id, seat_id, decisions[seat_id], code)
    if unsent:  # a seat the record no longer holds open is left as it is
        record = _settle_unsent(drive, record, {seat_id: (decisions[seat_id], code) for seat_id, code in unsent.items()})
    if written or joined:
        superseded = {str(op) for row in record.get("rows") or [] for op in row.get("superseded_operation_ids") or []}
        _drop_replays(ctx, superseded)
    return {"written": written, "spent": sorted(seat for seat, code in unsent.items() if code == WINDOW_SPENT),
            "unsent": sorted(seat for seat, code in unsent.items() if code != WINDOW_SPENT), "record": record}


def continued_row(row: Dict[str, Any], decision: Dict[str, Any], binding: Dict[str, Any]) -> Dict[str, Any]:
    """The roster row of the successor: in flight under its recorded token; the stopped facts stay elsewhere."""
    kept = {key: value for key, value in row.items() if key not in _CLEARED_ROW_KEYS}
    return {**kept, "operation_id": decision["operation_id"], "operation_state": "in_flight",
            "pending_invocation_id": str(decision["invocation_id"]), "late_result_pending": True,
            "usage": {"pending_invocation_id": str(decision["invocation_id"])}, "recovery_binding": dict(binding),
            "superseded_operation_ids": [*(row.get("superseded_operation_ids") or []), str(decision["supersedes"])]}


def arm(ctx: Any, record: Dict[str, Any], roster: Roster, selections: Any, *, drive: Any, custody: Any,
        attempt: int = 0, attempt_root: Any = None) -> Dict[str, Any]:
    """Validate, retain, record and project one explicit choice; the caller's collector sends it."""
    from ouroboros.review_state_custody import record_explicit_selection

    try:
        choices = [_prepare(ctx, custody, record, roster, seat_id, named) for seat_id, named in parse_selections(selections)]
        new = [choice for choice in choices if choice.rejoin is None]
        if new:
            _await_publication(ctx, roster.task_id, {choice.named: str(choice.entry.get("window_end") or "") for choice in new})
            starts = [(c.seat_id, c.entry, str(c.prompt_payload["slot"]["model"]),
                       c.prompt_payload["slot"].get("max_tokens"), len(c.body["prompt"])) for c in new]
            _admit_new_generation(ctx, custody, roster, starts)
            _retain_sources(custody, roster.task_id, new)
        record = record_explicit_selection(ctx, drive, record, roster, choices, _record_choice, attempt=attempt, attempt_root=attempt_root)
    except ContinuationRefused as exc:  # before the choice; projection failures below remain decided_unsent
        listed = checked_offers(ctx, custody, record, roster)
        exc.offers, exc.unavailable = listed["continuable_seats"], listed.get("continuation_unavailable", [])
        raise
    decided = {str(row.get("seat_id") or ""): row for row in record.get("rows") or []}
    decisions = {}
    for choice in choices:
        decision = next((entry for entry in decided[choice.seat_id].get("continuations") or []
                         if entry.get("supersedes") == choice.named), None)
        if decision is not None and decided[choice.seat_id].get("operation_id") == decision["operation_id"]:
            decisions[choice.seat_id] = decision
    projected = project_decisions(ctx, custody, record, roster, decisions, drive=drive)
    from ouroboros.delegate_custody import invocation_record

    def facts(choice: _Choice) -> Dict[str, Any]:
        decision = decisions.get(choice.seat_id) or choice.rejoin or {}
        start = invocation_record(custody, str(decision.get("invocation_id") or "")) if decision else None
        return {"seat_id": choice.seat_id, "operation_id": decision.get("operation_id", ""), "continues": choice.named,
                "rejoined": choice.rejoin is not None, "start_recorded_now": choice.seat_id in projected["written"],
                "max_seconds": (start or {}).get("max_seconds"), "window_spent": choice.seat_id in projected["spent"],
                "not_sent": choice.seat_id in projected["unsent"]}
    return {"record": projected["record"], "continued": [facts(choice) for choice in choices]}
