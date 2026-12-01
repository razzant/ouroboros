"""The price of one review by one reviewer row, measured from the usage ledger.

A review is not one model call: a reading reviewer makes many calls in one wave, a packet
reviewer one, and every seat's verdict extraction adds a light call. The usage ledger records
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
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
from ouroboros.utils import machine_json, read_text_across_replace, write_owner_only_bytes

log = logging.getLogger(__name__)

REVIEW_USAGE_CATEGORY = "multi_model_review_review"
PLAN_USAGE_CATEGORY = "plan_review_review"  # a plan ask's waves: their own price, never mixed into a review's
COST_UNKNOWN = "cost unknown"
# Bounds of the measurement, not of any decision: the newest waves one row's median reads, the
# grouped seat rows one read scans, and how long a computed table stays fresh.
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
        if payload.get(SCHEMA_VERSION_KEY) != 1 or payload["category"] != category or not isinstance(payload["prices"], list):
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
            SCHEMA_VERSION_KEY: 1, "category": category, "published_at": computed, "prices": [
                [*pair, price.usd, price.reviews, price.low, price.high] for pair, price in table.items()],
        }).encode("utf-8"))
    except Exception:
        log.debug("review price table not published", exc_info=True)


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
                seats = txn.review_seat_costs(category, limit=_SCAN_LIMIT)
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
