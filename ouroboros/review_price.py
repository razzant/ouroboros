"""The price of one review by one reviewer row, measured from the usage ledger.

A review is not one model call: a reading reviewer makes many calls in one wave, a packet
reviewer one, and every seat's verdict extraction adds a light call. The usage ledger records
each physical attempt with its wave (``review_wave_id``) and its row (``review_slot_id``), so
the price of one review by a row is the median, over that row's recent waves on its current
model, of what the seat cost in one wave — every attempt summed (``usage_store.review_seat_costs``) — with how many reviews it
covers and their range. No history is "cost unknown", never a one-call estimate. A session row
spends a seat and time, not money; callers say so before asking for a price.

The table is read once per process and kept for half an hour, so a context capture (the price rides in
``## Review seat activity``, the changing part of every start) does not scan the ledger at every start.
A reader waits on the ledger lock only for the display wait and otherwise reads the last table (or none).
"""

from __future__ import annotations

import logging
import statistics
import threading
import time
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

REVIEW_USAGE_CATEGORY = "commit_review_review"
LEGACY_PANEL_CATEGORY = "multi_model_review_review"
SKILL_USAGE_CATEGORY = "skill_review_review"
PLAN_USAGE_CATEGORY = "plan_review_review"  # a plan ask's waves: their own price, never mixed into a review's
COST_UNKNOWN = "cost unknown"
# Bounds of the measurement, not of any decision: the newest waves one row's median reads, the
# grouped seat rows one read scans, and how long one process keeps a table it read.
RECENT_REVIEWS = 20
_SCAN_LIMIT = 5000
_TABLE_TTL_SEC = 1800.0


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


_lock = threading.Lock()
_tables: Dict[Tuple[str, str], Tuple[float, List[Dict[str, Any]]]] = {}


def _seat_rows(drive_root: Any, category: str = REVIEW_USAGE_CATEGORY) -> List[Dict[str, Any]]:
    """This process's last read of the grouped seat costs, refreshed after ``_TABLE_TTL_SEC``."""
    key, now = (str(drive_root), category), time.monotonic()
    with _lock:
        held = _tables.get(key)
    if held is not None and now - held[0] < _TABLE_TTL_SEC:
        return held[1]
    rows = held[1] if held is not None else []
    try:
        from ouroboros import usage_store

        # Earlier skill reviews used the general review category and named their skill.
        predicate, args = "category=?", (category,)
        if category == REVIEW_USAGE_CATEGORY:
            # A wave resumed across the category change may have older calls whose
            # subject wasn't recorded. Do not price the new calls as a whole review.
            # A single, lossless pair key lets SQLite probe the exclusion set even for a miss.
            predicate += (" AND COALESCE(review_skill, '')='' AND json_array(review_wave_id, review_slot_id) NOT IN "
                          "(SELECT json_array(old.review_wave_id, old.review_slot_id) FROM attempts old WHERE old.category=? "
                          "AND COALESCE(old.review_skill, '')='' AND old.state!='released' "
                          "AND old.review_wave_id IS NOT NULL AND old.review_slot_id IS NOT NULL)")
            args = (category, LEGACY_PANEL_CATEGORY)
        elif category == SKILL_USAGE_CATEGORY:
            # Legacy retry keys join multiple purchases. A resumed old wave may even
            # have rows in both categories. Only a purchase ID identifies legacy spend.
            predicate = ("((category=? AND review_wave_id NOT GLOB 'review:*') OR "
                         "(category=? AND COALESCE(review_skill, '')!='' AND review_wave_id GLOB 'rl-*'))")
            args = (category, LEGACY_PANEL_CATEGORY)
        with usage_store.read(drive_root, allow_stale=True) as txn:
            rows = txn.review_seat_costs(predicate, args, limit=_SCAN_LIMIT)
    except Exception:
        log.debug("review prices unavailable from the usage ledger", exc_info=True)
    with _lock:
        _tables[key] = (now, rows)
    return rows


def skill_review_progress(drive_root: Any, skill_name: str, wave_id: str, *, final: bool = False,
                          task_id: str = "", custody_root: Any = None, session_runs=()) -> dict:
    """Reported usage so far. Final amounts also require receipts for the wave's delegated starts."""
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
                "THEN SUM(CAST(cost_usd AS REAL)) END AS cost_usd, "
                "SUM(CASE WHEN state='settled' AND (cost_final=1 OR (json_extract(extra,'$.cost_partial')=1 "
                "AND json_extract(extra,'$.cost_estimated')=0)) THEN CAST(cost_usd AS REAL) END) AS priced_usd "
                "FROM attempts WHERE review_skill=? AND review_wave_id=? "
                "AND (state='settled' OR (? AND state IN ('reserved','dispatched','unresolved')))",
                (skill_name, wave_id, final)).fetchone()
            if not row["finished"]:
                return {}
            amounts = {key: row[key] for key in ("rounds", "total_tokens", "cost_usd")}
            if snapshot is not None:
                joined = cost_coverage(snapshot, txn, drive_root, review_wave=(skill_name, wave_id))
                coverage = with_cost_coverage({"cost_final": True}, joined, task_id=task_id)
                if not coverage["cost_final"] or set(session_runs).difference(joined["runs"]):
                    amounts = dict.fromkeys(amounts)
            if amounts["cost_usd"] is None and row["priced_usd"] is not None:
                amounts["priced_usd"] = row["priced_usd"]
            return amounts
    except Exception:
        log.debug("skill review usage unavailable", exc_info=True)
        return {}


def skill_result_usage(drive_root: Any, skill_name: str, result: dict, *, custody_root: Any = None) -> dict:
    """The purchase's bill, irrespective of whether this read was free."""
    from ouroboros.review_ledger import open_additional_seats

    aggregate = result.get("aggregate") or (result.get("verdict") or {}).get("aggregate")
    if aggregate == "NOT_DISPATCHED" or result.get("dispatch_refusal"):
        rows, panel = result.get("rows") or [], result.get("panel") or {}
        roster = [*(panel.get("assigned") or []), *(panel.get("additional") or [])]
        if result.get("dispatch_refusal") or (roster and len(roster) == len(rows)
                and set(roster) == {row.get("seat_id") for row in rows}
                and all(row.get("operation_state") == "not_dispatched" and not row.get("prior_operations") for row in rows)):
            return {"rounds": 0, "total_tokens": 0, "cost_usd": 0.0}
        return {}
    wave = result.get("review_wave_id")
    if result.get("record_id") and result["record_id"] != wave:
        # The old billing key identifies a logical round. Seat receipts can omit its retries
        # and extraction, so no complete purchase total can be recovered from that key.
        return {}
    task = result.get("task_id") or (result.get("review_reference") or {}).get("task_id") or ""
    session_runs = set()
    for seat in result.get("rows") or []:
        for operation in [seat, *(seat.get("prior_operations") or [])]:
            usage = (operation.get("outcome") or {}).get("usage_ref") or operation.get("usage_ref") or {}
            if run := usage.get("delegated_run_id") or operation.get("run_id"):
                session_runs.add(run)
    settled = result.get("state") == "settled"
    usage = skill_review_progress(drive_root, skill_name, wave, final=settled,
                                  task_id=task, custody_root=custody_root, session_runs=session_runs)
    # A reader on another drive may have no attempts. review_result carries the
    # purchase's retained bill in wave_cost, separate from the price of this read.
    bill = result.get("wave_cost") or {}
    if result.get("state") == "pending" or open_additional_seats(result):
        subtotal = usage.get("priced_usd", usage.get("cost_usd"))
        if subtotal is None and not usage and wave and wave == result.get("record_id"):
            subtotal = bill.get("usd")
        return {**(usage if not settled else {"total_tokens": None, "rounds": None}), "cost_usd": None,
                **({"priced_usd": subtotal} if subtotal is not None else {})}
    if not usage and settled and wave and wave == result.get("record_id") and bill.get("usd") is not None:
        if bill.get("unknown") is False:
            return {"cost_usd": bill["usd"]}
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
    usd = usage.get("cost_usd")
    return {"usd": usage.get("priced_usd") if usd is None else usd, "unknown": usd is None}


def review_price(drive_root: Any, row_id: str, model: str, *,
                 category: str = REVIEW_USAGE_CATEGORY) -> Optional[ReviewPrice]:
    """One review (or, by ``category``, one plan ask) by ``row_id`` on ``model``: its median cost, or ``None``."""
    row_id, model = str(row_id or ""), str(model or "")
    if not row_id or not model or drive_root is None:
        return None
    costs = [float(seat["usd"]) for seat in _seat_rows(drive_root, category)
             if seat.get("row_id") == row_id and seat.get("priced") and seat.get("usd") is not None
             and model in str(seat.get("models") or "").split(",")][:RECENT_REVIEWS]
    if not costs:
        return None
    return ReviewPrice(usd=statistics.median(costs), reviews=len(costs), low=min(costs), high=max(costs))


def _usd(value: float) -> str:
    if 0 < value < 0.00005:
        return "<$0.0001"  # a charge below the printed precision is never a proven zero
    places = Decimal("0.0001") if value < 0.01 else Decimal("0.01")
    return f"${Decimal(value).quantize(places, rounding=ROUND_HALF_UP)}"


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


def review_row_price_text(drive_root: Any, row_id: str, model: str, *, category: str, unit: str) -> str:
    """A selected category's price, or both review prices when choosing a reviewer."""
    price = review_price(drive_root, row_id, model, category=category or REVIEW_USAGE_CATEGORY)
    if category:
        return review_price_text(price, unit)
    skill_price = review_price(drive_root, row_id, model, category=SKILL_USAGE_CATEGORY)
    if price is None and skill_price is None:
        return COST_UNKNOWN
    return " · ".join(review_price_text(value, label) if value is not None else f"{label} cost unknown"
                      for value, label in ((price, "commit review"), (skill_price, "skill review")))
