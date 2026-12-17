"""The price of one review by one reviewer row, measured from the usage ledger.

A review is not one model call: a reading reviewer makes many calls in one wave, a packet
reviewer one, and a seat's verdict extraction can add a separate Light call. The usage ledger records
each physical attempt with its wave (``review_wave_id``) and its row (``review_slot_id``), so
the price of one review by a row is the median, over that row's recent waves on its current
model, of what the seat cost in one wave — every attempt summed (``usage_store.review_seat_costs``) — with how many reviews it
covers and their range. No history is "cost unknown", never a one-call estimate. A session row
spends a seat and time, not money; callers say so before asking for a price.

A successful read of the ledger is published beside it (``state/review_price_table.<category>.json``) as the
answers alone, one per (row, model) of the selection, and any process of the installation reads that for half
an hour from the instant it was computed, so a context capture (the price rides in ``## Review seat
activity``, the changing part of every start) need not scan the ledger. A passive display read
(``publish=False``) can compute without publishing. Readers check the file before serving an unpublished
sample; only an active reader may publish that sample, at its original clock if still fresh. Ordinary
in-process hits need no disk. See USAGE_STORE.md for the limits of shared publication. With no fresh table,
the reader tries the ledger; a refusal answers "cost unknown" for that category in just this build.
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
import statistics
import threading
import time
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal
from typing import Any, Collection, Dict, List, Optional, Tuple

from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
from ouroboros.utils import machine_json, read_text_across_replace, write_owner_only_bytes

log = logging.getLogger(__name__)

REVIEW_USAGE_CATEGORY = "commit_review_review"
LEGACY_PANEL_CATEGORY = "multi_model_review_review"
SKILL_USAGE_CATEGORY = "skill_review_review"
PLAN_USAGE_CATEGORY = "plan_review_review"  # a plan ask's waves: their own price, never mixed into a review's
COST_UNKNOWN = "cost unknown"
# Bounds of the measurement, not of any decision: the newest waves one row's median reads, the
# grouped seat rows one read scans, and how long a computed table stays fresh.
RECENT_REVIEWS = 20
_SCAN_LIMIT = 5000
_TABLE_TTL_SEC = 1800.0
# The published table's own version: 2 since a change wave's legacy retry-key seats left the selection, so a table an
# older selection published (its round's purchases merged into one sample) is no table; the ledger keeps every row.
_TABLE_SCHEMA = 2


@dataclass(frozen=True)
class ReviewPrice:
    """What one review by a row cost: the median, over ``reviews`` measured waves, with their range."""

    usd: float
    reviews: int
    low: float
    high: float

    def as_cost(self) -> Dict[str, Any]:
        """The ``GET /api/review-pool`` cost of a row with history."""
        return {"usd_per_review": self.usd, "basis": "observed_reviews", "reviews": self.reviews,
                "low": self.low, "high": self.high}


_Table = Dict[Tuple[str, str], ReviewPrice]  # (row id, model) -> its answer; an absent pair has no history
_lock = threading.Lock()
_tables: Dict[Tuple[str, str], Tuple[float, _Table, bool]] = {}  # (root, category) -> (computed at, table, publish pending)


def _fresh(computed: float) -> bool:
    """Fresh for ``_TABLE_TTL_SEC`` from its computation, never from a read; a mark in the future is no age."""
    return 0 <= time.time() - computed < _TABLE_TTL_SEC


def _project(seats: List[Dict[str, Any]]) -> _Table:
    """Each pair's price over the selected seats (newest wave first): its first ``RECENT_REVIEWS`` priced ones,
    each the whole seat's sum, counted for every model the seat's ``models`` names."""
    samples: Dict[Tuple[str, str], List[float]] = {}
    for seat in seats:
        if not seat.get("priced") or seat.get("usd") is None:
            continue
        for model in dict.fromkeys(filter(None, str(seat.get("models") or "").split(","))):
            costs = samples.setdefault((str(seat["row_id"]), model), [])
            if len(costs) < RECENT_REVIEWS:
                costs.append(float(seat["usd"]))
    return {pair: ReviewPrice(usd=statistics.median(costs), reviews=len(costs), low=min(costs), high=max(costs))
            for pair, costs in samples.items()}


def _read_shared(path: pathlib.Path, category: str) -> Optional[Tuple[float, _Table]]:
    """The published ``(computed at, table)``, or ``None``: an absent, torn, foreign or malformed file is no table."""
    try:
        payload = json.loads(read_text_across_replace(path))
        if payload.get(SCHEMA_VERSION_KEY) != _TABLE_SCHEMA or payload["category"] != category or not isinstance(payload["prices"], list):
            return None
        table: _Table = {}
        for row_id, model, usd, reviews, low, high in payload["prices"]:
            if not (isinstance(row_id, str) and isinstance(model, str) and (row_id, model) not in table
                    and type(reviews) is int and 1 <= reviews <= RECENT_REVIEWS
                    and all(type(value) is float and math.isfinite(value) for value in (usd, low, high))
                    and 0 <= low <= usd <= high):
                return None
            table[row_id, model] = ReviewPrice(usd=usd, reviews=reviews, low=low, high=high)
        return float(payload["published_at"]), table
    except Exception:
        return None


def _publish(path: pathlib.Path, category: str, computed: float, table: _Table) -> None:
    """The file only spares other processes a scan. A failed write leaves the local result usable."""
    try:
        write_owner_only_bytes(path, machine_json({
            SCHEMA_VERSION_KEY: _TABLE_SCHEMA, "category": category, "published_at": computed, "prices": [
                [*pair, price.usd, price.reviews, price.low, price.high] for pair, price in table.items()],
        }).encode("utf-8"))
    except Exception:
        log.debug("review price table not published", exc_info=True)


def _seat_selection(category: str) -> Tuple[str, tuple]:
    """The ledger rows one category's price reads, as ``(predicate, args)`` for ``review_seat_costs``."""
    # Earlier skill reviews used the general review category and named their skill.
    if category == REVIEW_USAGE_CATEGORY:
        # A wave resumed across the category change may have older calls whose
        # subject wasn't recorded. Do not price the new calls as a whole review.
        # A single, lossless pair key lets SQLite probe the exclusion set even for a miss.
        # A change wave's legacy retry key (``review:``) may join several purchases of its round, as a skill's did.
        return ("category=? AND COALESCE(review_skill, '')='' AND review_wave_id NOT GLOB 'review:*' AND "
                "json_array(review_wave_id, review_slot_id) NOT IN "
                "(SELECT json_array(old.review_wave_id, old.review_slot_id) FROM attempts old WHERE old.category=? "
                "AND COALESCE(old.review_skill, '')='' AND old.state!='released' "
                "AND old.review_wave_id IS NOT NULL AND old.review_slot_id IS NOT NULL)"), (category, LEGACY_PANEL_CATEGORY)
    if category == SKILL_USAGE_CATEGORY:
        # Legacy retry keys join multiple purchases. A resumed old wave may even
        # have rows in both categories. Only a purchase ID identifies legacy spend.
        return ("((category=? AND review_wave_id NOT GLOB 'review:*') OR "
                "(category=? AND COALESCE(review_skill, '')!='' AND review_wave_id GLOB 'rl-*'))"), (category, LEGACY_PANEL_CATEGORY)
    return "category=?", (category,)


def review_price_table(drive_root: Any, category: str = REVIEW_USAGE_CATEGORY, *, publish: bool = True) -> _Table:
    """Try a shared file before using a pending sample, and recheck its age after that I/O.

    Only an active read claims a pending publication. No I/O is done under the memory lock, and a
    refused ledger read is not cached here.
    """
    key = (str(drive_root), category)
    # The category is one part of one file name, never a path.
    name = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "._-") else "_" for ch in str(category))
    path = pathlib.Path(str(drive_root)) / "state" / f"review_price_table.{name}.json"
    claimed = pending = None
    with _lock:
        held = _tables.get(key)
        if held is not None and _fresh(held[0]):
            if not held[2]:
                return held[1]
            if publish:
                _tables[key] = claimed = (held[0], held[1], False)
            else:
                pending = held
    shared = _read_shared(path, category)
    if shared is not None and _fresh(shared[0]):
        entry = (*shared, False)
    elif claimed is not None and _fresh(claimed[0]):
        _publish(path, category, claimed[0], claimed[1])  # original clock, no retry from this sample
        return claimed[1]
    elif pending is not None and _fresh(pending[0]):
        return pending[1]
    else:
        computed = time.time()
        try:
            from ouroboros import usage_store

            with usage_store.read(drive_root, allow_stale=True) as txn:
                seats = txn.review_seat_costs(*_seat_selection(category), limit=_SCAN_LIMIT)
            table = _project(seats)
        except Exception:
            log.debug("review prices unavailable from the usage ledger", exc_info=True)
            return {}
        if publish:
            _publish(path, category, computed, table)
        entry = (computed, table, not publish)
    prior = claimed if claimed is not None else pending
    with _lock:
        if prior is None or _tables.get(key) is prior:
            _tables[key] = entry
    return entry[1]


def skill_review_progress(drive_root: Any, skill_name: str, wave_id: str, *, final: bool = False,
                          task_id: str = "", custody_root: Any = None, session_runs=()) -> dict:
    """Reported usage so far: ``total_usd`` prices every counted call (the settled ones unless ``final``), ``None`` while
    one is unknown, and ``priced_usd`` is the measured subtotal beside it. Final amounts also require receipts for the wave's delegated starts."""
    from ouroboros import usage_store
    from ouroboros.delegate_custody_usage import cost_coverage, cost_snapshot, with_cost_coverage

    if not drive_root or not wave_id:
        return {}
    try:
        snapshot = (cost_snapshot(drive_root, task_id=task_id, custody_root=custody_root, allow_stale=True,
                                  review_wave_id=wave_id) if final and (task_id or session_runs) else None)
        with usage_store.read(drive_root, allow_stale=True) as txn:
            row = txn.conn.execute(
                "SELECT COUNT(*) AS finished, "
                "CASE WHEN MIN(state='settled' AND COALESCE(kind,'attempt')!='subscription_session')=1 THEN COUNT(*) END AS rounds, "
                "CASE WHEN MIN(state='settled')=1 AND COUNT(prompt_tokens + completion_tokens)=COUNT(*) "
                "THEN SUM(prompt_tokens + completion_tokens) END AS total_tokens, "
                "CASE WHEN MIN(state='settled')=1 AND COUNT(cost_usd)=COUNT(*) AND MIN(COALESCE(cost_final,0))=1 "
                "AND MAX(COALESCE(json_extract(extra,'$.cost_partial'),0))=0 "
                "THEN SUM(CAST(cost_usd AS REAL)) END AS total_usd, "
                "SUM(CASE WHEN state='settled' AND (cost_final=1 OR (json_extract(extra,'$.cost_partial')=1 "
                "AND json_extract(extra,'$.cost_estimated')=0)) THEN CAST(cost_usd AS REAL) END) AS priced_usd "
                "FROM attempts WHERE review_skill=? AND review_wave_id=? "
                "AND (state='settled' OR (? AND state IN ('reserved','dispatched','unresolved')))",
                (skill_name, wave_id, final)).fetchone()
            amounts = {key: row[key] for key in ("rounds", "total_tokens", "total_usd")}
            if snapshot is not None:
                joined = cost_coverage(snapshot, txn, drive_root, review_wave=(skill_name, wave_id))
                coverage = with_cost_coverage({"cost_final": True}, joined, task_id=task_id)
                if not coverage["cost_final"] or set(session_runs).difference(joined["runs"]):
                    amounts = dict.fromkeys(amounts)
                if coverage["cost_custody"].get("closed_unpriced_invocation_ids") and not row["finished"]:
                    return amounts  # a diagnostic gap is not an empty read eligible for a stored total
            if not row["finished"]:
                return {}
            if amounts["total_usd"] is None and row["priced_usd"] is not None:
                amounts["priced_usd"] = row["priced_usd"]
            return amounts
    except Exception:
        log.debug("skill review usage unavailable", exc_info=True)
        return {}


def skill_result_usage(drive_root: Any, skill_name: str, result: dict, *, custody_root: Any = None) -> dict:
    """The purchase's bill, irrespective of whether this read was free."""
    from ouroboros.review_ledger import open_additional_seats

    aggregate = result.get("aggregate") or (result.get("verdict") or {}).get("aggregate")
    rows = result.get("rows") or []
    operations = [op for seat in rows for op in [seat, *(seat.get("prior_operations") or [])]]
    claim_gap = any(((op.get("failure_details") or {}).get("claim_resolution") or {}).get("cost_kind") == "unknown"
                    for op in operations)
    if not claim_gap and (aggregate == "NOT_DISPATCHED" or result.get("dispatch_refusal")):
        panel = result.get("panel") or {}
        roster = [*(panel.get("assigned") or []), *(panel.get("additional") or [])]
        if result.get("dispatch_refusal") or (roster and len(roster) == len(rows)
                and set(roster) == {row.get("seat_id") for row in rows}
                and all(row.get("operation_state") == "not_dispatched" and not row.get("prior_operations") for row in rows)):
            return {"rounds": 0, "total_tokens": 0, "total_usd": 0.0}
        # Otherwise the wave bought something before (an earlier operation, an answered additional seat): read it.
    wave = result.get("review_wave_id")
    if result.get("record_id") and result["record_id"] != wave:
        # The old billing key identifies a logical round. Seat receipts can omit its retries
        # and extraction, so no complete purchase total can be recovered from that key.
        return {}
    task = result.get("task_id") or (result.get("review_reference") or {}).get("task_id") or ""
    session_runs = set()
    for operation in operations:
        usage = (operation.get("outcome") or {}).get("usage_ref") or operation.get("usage_ref") or {}
        if run := usage.get("delegated_run_id") or operation.get("run_id"):
            session_runs.add(run)
    settled = result.get("state") == "settled"
    usage = skill_review_progress(drive_root, skill_name, wave, final=settled,
                                  task_id=task, custody_root=custody_root, session_runs=session_runs)
    # A reader on another drive may have no attempts. review_result carries the
    # purchase's retained bill in wave_cost, separate from the price of this read.
    bill = result.get("wave_cost") or {}
    if claim_gap:  # the saved seat's gap also travels to a reader without the payer's custody store
        subtotal = usage.get("priced_usd", usage.get("total_usd"))
        if not usage and wave and wave == result.get("record_id") and (bill.get("usd") or bill.get("unknown") is True):
            subtotal = bill.get("usd")
        return {**usage, "total_usd": None, **({"priced_usd": subtotal} if subtotal is not None else {})}
    if result.get("state") == "pending" or open_additional_seats(result):
        subtotal = usage.get("priced_usd", usage.get("total_usd"))
        if subtotal is None and not usage and wave and wave == result.get("record_id"):
            subtotal = bill.get("usd")
        return {**(usage if not settled else {"total_tokens": None, "rounds": None}), "total_usd": None,
                **({"priced_usd": subtotal} if subtotal is not None else {})}
    if not usage and settled and wave and wave == result.get("record_id") and bill.get("usd") is not None:
        if bill.get("unknown") is False:
            return {"total_usd": bill["usd"]}
        if bill.get("unknown") is True:
            return {"priced_usd": bill["usd"]}
    return usage


def skill_record_cost(drive_root: Any, record: dict, *, prior: dict | None = None) -> dict:
    """The complete bill, or the exact measured subtotal when cash is still unknown."""
    from ouroboros.review_ledger import open_additional_seats
    from ouroboros.usage_accounting import current_usage_scope

    # Author decisions and other annotations can land in a process with no access to the original payer.
    if prior and prior.get("cost") and all(prior.get(key) == record.get(key) for key in (
            "task_id", "root_task_id", "review_wave_id", "state", "rows", "cost", "dispatch_refusal", "panel", "verdict", "subject")):
        if record.get("state") == "pending" or open_additional_seats(record):
            return {**prior["cost"], "unknown": True}
        return prior["cost"]
    scope = current_usage_scope()
    billing_root = (scope.drive_root if scope and scope.drive_root and scope.review_wave_id == record.get("review_wave_id")
                    else drive_root)
    skill = (record.get("subject") or {}).get("skill")
    usage = skill_result_usage(billing_root, skill, record, custody_root=drive_root)
    usd = usage.get("total_usd")
    return {"usd": usage.get("priced_usd") if usd is None else usd, "unknown": usd is None}


# The verdict readings that call no Light model (``review_verdict_extraction.canonicalize_session_verdict``).
_NO_LIGHT_READING = frozenset({
    "report", "plan_reply", "schema", "strict", "parse_unavailable", "extraction_incomplete"})


def retained_bill(record: dict, operations: Optional[Collection[str]] = None) -> dict:
    """The purchase's retained bill, or the seat subtotal for the selected physical operations.

    A selected share uses only the amounts those operations retain; ``continued_bill`` accounts for what else this
    caller may have spent. The whole purchase has no caller-local evidence: a verdict that Light may have read
    makes that bill a subtotal. A whole skill record already holds its ledger bill (``skill_record_cost``)."""
    from ouroboros.review_ledger import record_cost

    sent = [(seat, operation) for seat in record.get("rows") or () if isinstance(seat, dict)
            for operation in (seat, *(seat.get("prior_operations") or ()))
            if operations is None or str(operation.get("operation_id") or "") in operations]
    bill = (dict(record.get("cost") or {}) if operations is None
            else record_cost([{"usd": operation.get("usd")} for _, operation in sent]))
    if bill and operations is None and record.get("surface") != "skill" and any(
            (seat.get("requested") or {}).get("delivery") == "retrieving"
            and operation.get("operation_state") != "not_dispatched"
            and (operation.get("effective") or {}).get("verdict_method") not in _NO_LIGHT_READING
            for seat, operation in sent):
        bill["unknown"] = True
    return bill


def note_send(sends: Any, operation_id: Any, first: bool) -> None:
    """One call's own ledger (``ctx._review_continuation_sends``, read by ``review_collection.continued_bill``):
    ``True`` once that call handed an operation's proven-unsent continuation START off first, priced by its record;
    ``False`` while anything else its workers did for it may have paid what no record prices for that call. First
    stays first; each write is one atomic dict step, so a worker's late first handoff is never lost."""
    if isinstance(sends, dict) and operation_id:
        if first:
            sends[str(operation_id)] = True
        else:
            sends.setdefault(str(operation_id), False)


def observe_light_dispatch(sends: Any):
    """Observe a delegated answer's Light send in this call's ledger, independently of its engine START.

    A release withdraws only its own attempt's mark. A lost reply leaves it in place, even if no verdict is returned.
    """
    from ouroboros.physical_attempt_context import observe_dispatch

    def observe(capture):
        key = ("light", capture.attempt_id)
        if capture.state == "released":
            sends.pop(key, None)
        else:
            sends[key] = False  # the seat's retained amount does not price this attempt

    return observe_dispatch(observe if isinstance(sends, dict) else None)


def note_left_workers(sends: Any, entries: Any) -> None:
    """Keep a gap for this call's own unfinished workers or workers with an unknown physical outcome.

    Relays and replays are not its workers. Light sends are observed where the delegated answer is read.
    """
    for entry in entries:
        if not entry.returned.is_set() or getattr(entry.actor, "failure_code", "") == "provider_outcome_unknown":
            note_send(sends, entry.operation_id, False)


def review_price(drive_root: Any, row_id: str, model: str, *,
                 category: str = REVIEW_USAGE_CATEGORY) -> Optional[ReviewPrice]:
    """One review (or, by ``category``, one plan ask) by ``row_id`` on ``model``: its median cost, or ``None``."""
    row_id, model = str(row_id or ""), str(model or "")
    if not row_id or not model or drive_root is None:
        return None
    return review_price_table(drive_root, category).get((row_id, model))


def review_price_reader(drive_root: Any, *, publish: bool = True):
    """One closure for one build: ``price(row_id, model, category)`` reads each category's table at most once —
    a refusal included, kept as that category's empty table — so a build of ``## Review seat activity`` reads the
    ledger once per category it prices and the NEXT build's reader may try again at once. A pair with no row id
    or no model, or no drive, answers None without any read."""
    held: Dict[str, _Table] = {}

    def price(row_id: str, model: str, category: str = REVIEW_USAGE_CATEGORY) -> Optional[ReviewPrice]:
        if not row_id or not model or drive_root is None:
            return None
        if category not in held:
            held[category] = review_price_table(drive_root, category, publish=publish)
        return held[category].get((row_id, model))

    return price


def _usd(value: float) -> str:
    if 0 < value < 0.00005:
        return "<$0.0001"  # a charge below the printed precision is never a proven zero
    if abs(value) >= 1e21:
        return f"${float(value)!r}"  # JavaScript's toFixed uses exponential form here.
    places = Decimal("0.0001") if value < 0.01 else Decimal("0.01")
    return f"${Decimal(value).quantize(places, rounding=ROUND_HALF_UP, context=Context(prec=28))}"


def review_price_text(price: Optional[ReviewPrice], unit: str = "review") -> str:
    """A row's price in words. Settings → Agents prints the same words (``subagents_settings.js``
    ``reviewCostText``), the dollars rounded as JavaScript's ``toFixed`` does."""
    if price is None:
        return COST_UNKNOWN
    if not price.usd and not price.high:
        return f"no API cost per {unit}"
    about = "" if 0 < price.usd < 0.00005 else "≈"
    if price.reviews < 2:
        return f"{about}{_usd(price.usd)} per {unit} (1 measured)"
    return f"{about}{_usd(price.usd)} per {unit} (median of {price.reviews} measured, {_usd(price.low)}–{_usd(price.high)})"


def review_row_price_text(price_of: Any, row_id: str, model: str, *, category: str, unit: str) -> str:
    """A selected category's price, or both review prices when choosing a reviewer (``price_of``: a
    :func:`review_price_reader` closure, so one build reads each category's table at most once)."""
    price = price_of(row_id, model, category or REVIEW_USAGE_CATEGORY)
    if category:
        return review_price_text(price, unit)
    skill_price = price_of(row_id, model, SKILL_USAGE_CATEGORY)
    if price is None and skill_price is None:
        return COST_UNKNOWN
    return " · ".join(review_price_text(value, label) if value is not None else f"{label} cost unknown"
                      for value, label in ((price, "commit review"), (skill_price, "skill review")))
