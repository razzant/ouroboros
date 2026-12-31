"""Costs as a calendar: one month by day, and one day by work (``GET /api/cost-breakdown?view=month`` and ``?view=day``).

A month is read from the store's day sums alone (``usage_days``), beside this month's facts from the same reading, so the
days add up to the sum above them. A day is read from its calls: from the first row it can hold, a short read at a time,
until its calls have ended; which calls are its own is the rule that moved its sum (``usage_days.day_of``).

A call belongs to a whole work: its helpers and the runs that continued it are inside it. What Consciousness started or
thought itself is one row whatever its works were. Amounts are known dollars; what is not known is None, never zero.
"""

from __future__ import annotations

import datetime as _dt
import logging
import pathlib
import time
from collections import defaultdict
from typing import Any, Dict, Iterable, Optional, Tuple

from ouroboros._usage_money import render_cash
from ouroboros._usage_rows import Bucket
from ouroboros.budget_period import day_bounds, day_key, month_bounds
from ouroboros.gateway.cost_period import _cost_room, _read

log = logging.getLogger(__name__)

_CHUNK_ROWS = 4_000  # the rows of one read of a day; a writer waits for no longer than that
_LARGEST = 4  # the works a day names; the rest are one row
_ROOT_PAGE = 64  # the roots of one origin lookup (``usage_origin.root_causes``)


def _money(bucket: Bucket) -> Dict[str, Any]:
    """Known dollars beside the count of calls without a price; None when only such calls are there."""
    known = render_cash(bucket.cash)["settled_usd"]
    return {"spent_usd": known if known or not bucket.unknown else None, "unpriced": bucket.unknown}


def _pending(bucket: Bucket) -> float:
    """The most that calls without a final outcome may still add: held for running ones, unreconciled for ended ones."""
    cash = render_cash(bucket.cash)
    return round(cash["reserved_usd"] + cash["unresolved_upper_bound_usd"], 6)


def _sum(buckets: Iterable[Bucket]) -> Bucket:
    total = Bucket()
    for bucket in buckets:
        total.add(bucket)
    return total


def cost_month(data_dir: pathlib.Path, month: str = "") -> Dict[str, Any]:
    """One month's days (``CostMonthView``); ``month`` is ``"2026-12"``, or empty for the running one. No call is read."""
    from ouroboros.usage_days import DAY_SCOPE, count_runs, month_of

    if month:
        try:
            if _dt.date.fromisoformat(f"{month}-01").isoformat() != f"{month}-01":
                raise ValueError(month)
        except ValueError:
            return {"available": False, "month": month, "error_code": "unknown_month"}

    def take(txn: Any) -> Tuple[Dict[str, Any], Any, Any, Bucket]:
        facts = month_of(txn)
        return facts, txn.days_meta(), txn.day_sums(month or facts["key"]), txn.bucket(DAY_SCOPE)

    facts, counted, sums, outside = _read(data_dir, take)
    month, zone = month or facts["key"], facts["zone"]
    today = day_key(time.time(), zone).replace("|", "-")
    answer = {"available": True, "month": month, "today": today, "now": facts, "spent_usd": None, "unpriced": None,
              "days": None, "no_days": None, "earlier_usd": None}
    if counted and counted["counted"]:
        answer["earlier_usd"] = render_cash(outside.cash)["settled_usd"]
        if month < counted["since"]:
            return {**answer, "no_days": "before_count"}
    if sums is None:
        return {**answer, "no_days": "counting" if count_runs(counted) else "not_counted"}
    first, following = month_bounds(month, zone)
    length = round((following - first) / 86_400)  # a month with a clock change is an hour off, never a day
    days = [f"{month}-{number:02d}" for number in range(1, length + 1)]
    return {**answer, **_money(_sum(sums.values())),
            "days": [{"day": day, **_money(bucket), "pending_usd": _pending(bucket)}
                     for day in days if day <= today for bucket in (sums.get(day[-2:]) or Bucket(),)]}


def _day_works(data_dir: pathlib.Path, day: str, days: Dict[str, Any]) -> Dict[Tuple[str, str], Bucket]:
    """``{(work, root): Bucket}`` of one counted local day, read by the calls' place in the ledger.

    Calls stand there in the order they started, so the day is over once a chunk holds none that started before its end.
    An imported call can stand later than it started: the day's own sum says how many calls it has, and the reading goes
    on until they are found."""
    from ouroboros.usage_days import DAY_SCOPE, calls_by_work, started_at

    since, until = day_bounds(day, days["zone"])
    key = f"{day[:7]}|{day[-2:]}"
    (first, end), expected = _read(data_dir, lambda txn: (txn.period_bounds(since), txn.bucket(DAY_SCOPE, key).rows))
    works: Dict[Tuple[str, str], Bucket] = defaultdict(Bucket)
    found = 0
    for start in range(first, end, _CHUNK_ROWS):
        page = _read(data_dir, lambda txn: txn.work_calls(start, min(end, start + _CHUNK_ROWS)))
        for address, bucket in calls_by_work(page, days, key).items():
            works[address].add(bucket)
            found += bucket.rows
        starts = (started_at(kind, *stamps[-3:]) for _work, kind, *stamps in page.tuples())
        if found >= expected and not any(at is not None and at < until for at in starts):
            break
    return works


def _own_roots(data_dir: pathlib.Path, roots: Iterable[str]) -> set:
    """The roots Consciousness is the origin of: its wake-ups, its places and the work it started."""
    from ouroboros.usage_origin import root_causes

    names, own = sorted({root for root in roots if root}), set()
    for start in range(0, len(names), _ROOT_PAGE):
        page = names[start:start + _ROOT_PAGE]
        own.update(root for root, cause in _read(data_dir, lambda txn: root_causes(txn, page)).items() if cause)
    return own


def _doors(data_dir: pathlib.Path, works: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """Each work's shown name and the chat its card stands in; None for what no record says or no longer opens.

    Names and rooms live outside the ledger: when they cannot be read, the money is still said."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.project_naming import derived_run_name, work_shown_name
    from ouroboros.projects_registry import PROJECT_ACTIVE, RoomResolver, project_of_room
    from ouroboros.task_results import load_task_results

    works = list(works)
    doors = {work: {"name": None, "chat_id": None} for work in works}
    try:
        records, rooms = load_task_results(data_dir, works), RoomResolver(data_dir)
        rooms.warm(works)
        for work, door in doors.items():
            record = records.get(work)
            if not record or "_refused" in record:
                continue
            # A correspondent's words are never a name of the turn that answers them.
            name = work_shown_name(record) or ("" if is_presence_task(record) else derived_run_name(record))
            door["name"] = name or None
            chat = _cost_room(rooms, work)
            if chat == WEB_UI_CHAT_ID or chat and (project_of_room(data_dir, chat) or {}).get("lifecycle") == PROJECT_ACTIVE:
                door["chat_id"] = chat
    except Exception:
        log.warning("Names or rooms of a day's works are unavailable", exc_info=True)
    return doors


def cost_day(data_dir: pathlib.Path, day: str) -> Dict[str, Any]:
    """One local day's money by work (``CostDayView``): the largest by name, Consciousness, the calls of no task, the rest.

    Every row and their sum are of the same calls, so they always add up; the store's day sum is moved by the same calls."""
    from ouroboros.usage_days import zone_in_force

    refused = {"available": False, "day": day}
    try:
        if _dt.date.fromisoformat(day).isoformat() != day:
            raise ValueError(day)
    except ValueError:
        return {**refused, "error_code": "unknown_day"}
    days = _read(data_dir, lambda txn: txn.days_meta())
    if not days or not days["counted"] or day[:7] < days["since"] or days["zone"] != zone_in_force(days):
        return {**refused, "error_code": "not_counted"}
    calls = _day_works(data_dir, day, days)
    own = _own_roots(data_dir, (root for (_work, root), bucket in calls.items() if bucket.cash[0] or bucket.unknown))
    consciousness, outside, works = Bucket(), Bucket(), defaultdict(Bucket)
    for (work, root), bucket in calls.items():
        (consciousness if root in own else works[work] if work else outside).add(bucket)
    total = _sum(calls.values())
    # A work without dollars and without a missing price ran on subscriptions or local models: not a cost of the day.
    paid = sorted((work for work, bucket in works.items() if bucket.cash[0] or bucket.unknown),
                  key=lambda work: (-works[work].cash[0], -works[work].unknown, work))
    named, rest = paid[:_LARGEST], paid[_LARGEST:]
    doors = _doors(data_dir, named)

    def row(bucket: Bucket) -> Optional[Dict[str, Any]]:
        return _money(bucket) if bucket.cash[0] or bucket.unknown else None

    return {"available": True, "day": day, "zone": days["zone"], **_money(total), "pending_usd": _pending(total),
            "works": [{"task_id": work, **doors[work], **_money(works[work])} for work in named],
            "consciousness": row(consciousness), "outside": row(outside),
            "more": {"works": len(rest), **_money(_sum(works[work] for work in rest))} if rest else None}
