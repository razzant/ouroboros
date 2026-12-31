"""The month's money: sums of local calendar days, kept beside the usage store's other summaries.

``summaries`` holds one ``day`` row per local day (``"2026-12|26"``), moved in the transaction that writes a call by the
same signed difference as every other summary, and one row with the empty key for all money outside the days: calls
from before the count began, folded history, rows without a readable time. All of them together equal ``global`` in
rows and cash (``agree``). A month is the sum of its at most 31 rows and is named by the clock at each question, so at
local midnight on the first the sum is empty and nothing had to run. ``meta.days`` says in which zone the days are cut,
from which month on they are kept and when a count last landed.

A call belongs to the day it was reserved, so the month that admitted it pays for it, whenever its price arrives.
Counting the calls that were there before is never in the way of a start or of a paid call: it reads beside live
writers and adds what the stored rows lack (``recount``).

``usage_store.Txn`` inherits ``DayReads``; the store itself is imported only when a function here needs it.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import logging
import threading
import time
from dataclasses import replace
from decimal import Decimal
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from ouroboros._usage_money import CASH_COLUMNS, ZERO_CASH, change_cash, exact_money
from ouroboros._usage_rows import Bucket, _with_limit, row_ts_epoch, spend_delta
from ouroboros.budget_period import day_key, lasts_until, month_bounds, month_key
from ouroboros.store_capture import Captured, capture
from ouroboros.usage_ledger import ONE_SHOT_KINDS, UsageAccountingError
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

DAY_SCOPE = "day"  # ``summaries.scope``; a key is ``budget_period.day_key``, or "" for the money outside the days
DAYS_META = "days"  # ``meta.key``; its value is ``DayReads.days_meta``
# The calls of a stretch of rows as the count takes them: by column, never as whole receipts (an odd value stands in
# ``extra``, ``usage_store._encode``), and those of one quarter of an hour with the same facts as one row, with their
# amounts listed. Every zone's midnight falls on a quarter, so such calls have one local day and any of their stamps
# names it. SQLite does this work while the interpreter is free for the rest of the server; LIMIT -1 keeps it from
# flattening the subquery and carrying every whole receipt through the sorter.
_FLAGS = ("cost_final", "pricing_known", "cost_partial", "cost_estimated")
_CALL_COLUMNS = ("work", "kind", "state", "provider", "final", "known", "flags", "calls", "costs", "bounds",
                 "reserved", "dispatched", "recorded")
_CALLS_SQL = """SELECT work, kind, state, provider, final, known, flags, COUNT(*) AS calls, group_concat(cost) AS costs,
        group_concat(bound) AS bounds, MIN(ts_reserved) AS reserved, MIN(ts_dispatched) AS dispatched, MIN(ts_last) AS recorded
    FROM (SELECT {work} AS work, kind, state, provider, cost_final AS final, pricing_known AS known, ts_reserved, ts_dispatched, ts_last,
            '' || json_extract(extra, '$.cost_final', '$.pricing_known', '$.cost_partial', '$.cost_estimated') AS flags,
            COALESCE(cost_usd, json_extract(extra, '$.cost_usd')) AS cost,
            COALESCE(reservation_upper_bound_usd, json_extract(extra, '$.reservation_upper_bound_usd')) AS bound
        FROM attempts WHERE rowid>=? AND rowid<? LIMIT -1)
    GROUP BY work, kind, state, provider, final, known, flags, cost IS NULL, bound IS NULL, """ + ", ".join(
    f"substr({stamp}, 1, 14) || (substr({stamp}, 15, 2) / 15) || substr({stamp}, -6)"
    for stamp in ("ts_reserved", "ts_dispatched", "ts_last"))
_WORK = ("COALESCE(NULLIF(billing_group_id, ''), NULLIF(root_task_id, ''), task_id, '') || '|' || "
         "COALESCE(NULLIF(root_task_id, ''), '')")  # ``DayReads.work_calls``; a count of days takes all works as one
# What a ``day`` row holds beside its cash and its calls by state: the ``Bucket`` field and its column in ``summaries``.
_DAY_COUNTS = {"rows": "rows", "unknown": "unknown_unmetered", "priced": "priced_rows",
               "tracked_nonfinal": "tracked_nonfinal_rows", "accounting_open": "accounting_open_rows",
               "non_final": "non_final_rows", "sessions": "subscription_sessions", "physical": "physical_calls"}
_PAGE_ROWS = 5_000  # the rows of one capture (``store_capture``)
_AT_WORK: List[None] = []  # one entry for each count this process is making now (``count_runs``)


def machine_zone() -> str:
    """This computer's named zone, else ``UTC``: a fixed offset without a name would drift from the clock on the wall."""
    from ouroboros.client_surface import normalize_timezone_name
    from ouroboros.platform_layer import local_zoneinfo

    return normalize_timezone_name(getattr(local_zoneinfo(), "key", "")) or "UTC"


def zone_in_force(days: Optional[Mapping[str, Any]]) -> str:
    """The zone the days belong in: the one frozen with the monthly sum, else the one they are cut in (``days`` is
    ``days_meta``'s answer), else the computer's."""
    from ouroboros.settings_setup_contract import monthly_budget

    monthly = monthly_budget()
    return monthly.zone if monthly else str((days or {}).get("zone") or "") or machine_zone()


def started_at(kind: Any, reserved: Any, dispatched: Any, recorded: Any) -> Optional[float]:
    """The instant that decides a ledger row's day, or None for a row outside the days (``day_of``)."""
    kind = str(kind or "attempt")
    stamps = (recorded,) if kind in ONE_SHOT_KINDS else (reserved, dispatched) if kind == "attempt" else ()
    return next((at for at in (row_ts_epoch({"ts": stamp}) for stamp in stamps) if at is not None), None)


def day_of(days: Mapping[str, Any], kind: Any, reserved: Any, dispatched: Any, recorded: Any) -> str:
    """The key of the ``day`` row one ledger row moves, ``"2026-12|26"``, or ``""`` for the money outside the days.

    The stamps are the row's own ISO texts. A call started when it was reserved, or dispatched where that stamp is
    missing; a one-time record (``ONE_SHOT_KINDS``) has only its recording. Folded and pre-ledger history has no start
    of its own, and a call from before ``days["since"]`` was never counted by day.
    """
    started = started_at(kind, reserved, dispatched, recorded)
    key = "" if started is None else day_key(started, days["zone"])
    return key if key[:7] >= days["since"] else ""


def day_delta(row: Dict[str, Any], delta: Optional[Bucket] = None) -> Bucket:
    """What one row adds to its day: the money and counts of its contribution (``delta``, a writer's ``summary_delta``),
    without its tokens, tariffs and windows.

    ``unknown`` counts only a missing price somebody will be billed for. A subscription's or a local model's call settles
    without a price by its nature, and a line about unpriced calls must not count every one of them.
    """
    from ouroboros.usage_accounting import _SUBSCRIPTION_OR_LOCAL

    delta = spend_delta(row) if delta is None else replace(delta, tokens={}, processing={}, ttls={}, windows={})
    provider = str(row.get("provider") or "").strip().lower()
    if row.get("kind") == "subscription_session" or provider in _SUBSCRIPTION_OR_LOCAL:
        delta.unknown = 0
    return delta


class DayReads:
    """The day sums on the transaction's already held connection (``usage_store.Txn`` supplies ``bucket``, ``meta``...)."""

    def days_meta(self) -> Optional[Dict[str, Any]]:
        """``{"zone": "Europe/Moscow", "since": "2026-11", "counted": "<ISO instant>" or None}``.

        ``None``: this store keeps no days yet, and a writer moves none. ``counted`` is when the last count landed; it is
        None while the first count in this zone is still owed, and only then are the day rows not the whole truth."""
        return self.meta(DAYS_META)

    def day_sums(self, month: str) -> Optional[Dict[str, Bucket]]:
        """The day rows of one month, ``{"08": Bucket}``, out of the store as one row: every open page asks for them over
        and over. None where they are not the whole truth of it: the first count in the zone in force is still owed, or
        the month lies before the first counted one (a clock set back)."""
        days = self.days_meta()
        if not days or not days["counted"] or month < days["since"] or days["zone"] != zone_in_force(days):
            return None
        packed, = self.conn.execute(f"""SELECT json_group_array(json_array(substr(key, 9), json(attempt_counts),
                {', '.join((*CASH_COLUMNS, *_DAY_COUNTS.values()))})) FROM summaries WHERE scope=? AND key>=? AND key<?""",
                                    (DAY_SCOPE, f"{month}|", f"{month}}}")).fetchone()
        return {day: Bucket(cash=tuple(map(Decimal, row[:len(CASH_COLUMNS)])), counts=counts,
                            **dict(zip(_DAY_COUNTS, row[len(CASH_COLUMNS):]))) for day, counts, *row in json.loads(packed)}

    def month_days(self, month: str) -> Dict[str, Bucket]:
        """``day_sums``, else the same summed from the calls themselves: slower, never "nothing was spent"."""
        if (sums := self.day_sums(month)) is None:
            calls = fold(self, zone_in_force(self.days_meta()), month)
            sums = {key[8:]: bucket for key, bucket in calls.items() if key[:7] == month}
        return sums

    def month_bucket(self, month: str) -> Bucket:
        """One month's money and counts (``"2026-12"``)."""
        return _summed(self.month_days(month))

    def work_calls(self, first: int, end: int) -> Captured:
        """The calls of rowids ``[first, end)`` for ``calls_by_work``: as a count of days takes them, apart by work."""
        return capture(self.conn, _CALLS_SQL.format(work=_WORK), (first, end), _CALL_COLUMNS)

    def limit_money(self) -> Tuple[Bucket, Dict[str, str]]:
        """``limit_bucket`` and what a held projection of it says of its month: ``{"period": "2026-12"}``, so that
        December's answer is never taken for January's; nothing while no month rules."""
        from ouroboros.settings_setup_contract import budget_month

        month = budget_month()
        return (self.month_bucket(month), {"period": month}) if month else (self.bucket("global"), {})

    def limit_bucket(self) -> Bucket:
        """The money the limit in force is measured against: this month's while a month rules, else all of it. The other
        half of ``settings_setup_contract.resolve_total_budget_usd``."""
        return self.limit_money()[0]


def _summed(days: Mapping[str, Bucket]) -> Bucket:
    total = Bucket()
    for bucket in days.values():
        total.add(bucket)
    return total


def _capture_calls(txn: Any, zone: str, since: str) -> List[Captured]:
    """The calls ``fold`` counts, taken inside the caller's one read for ``_count_calls`` after it closed."""
    first, end = txn.period_bounds(month_bounds(since, zone)[0])
    return [capture(txn.conn, _CALLS_SQL.format(work="''"), (start, start + _PAGE_ROWS), _CALL_COLUMNS)
            for start in range(first, end, _PAGE_ROWS)]


def _count_calls(pages: List[Captured], zone: str, since: str, work_day: str = "") -> Dict[str, Bucket]:
    """The captured calls by day, or those of ``work_day`` alone by work. Those of one day that differ only in their amounts are reduced as one: the money
    rules ask which amounts a call has, and its cash is the amount itself, so the sum of them gives the sum."""
    from ouroboros.usage_store import _BOOL, _apply_columns

    days, sums, alike = {"zone": zone, "since": since}, {}, {}
    with exact_money():
        for page in pages:
            for work, *facts, calls, costs, bounds, reserved, dispatched, recorded in page.tuples():
                key = day_of(days, facts[0], reserved, dispatched, recorded)
                if work_day:
                    key = work if key == work_day else ""
                group = alike.setdefault((key, costs is None, bounds is None, *facts), [0, Decimal(0), Decimal(0)])
                group[0] += calls
                for part, amounts in ((1, costs), (2, bounds)):
                    if amounts is not None:
                        group[part] = sum(map(Decimal, amounts.split(",")), group[part])
    for (key, unpriced, unbound, kind, state, provider, final, known, flags), (calls, cost, bound) in alike.items():
        if key:
            row = _apply_columns(dict(zip(_FLAGS, json.loads(flags))), {"cost_final": final, "pricing_known": known}, _BOOL)
            row.update(kind=kind, state=state, provider=provider, cost_usd=None if unpriced else cost,
                       reservation_upper_bound_usd=None if unbound else bound)
            delta = day_delta(row)  # the cash of all of them, the counts of one
            sums.setdefault(key, Bucket()).add(delta).add(replace(delta, cash=ZERO_CASH), calls - 1)
    return sums


def fold(txn: Any, zone: str, since: str) -> Dict[str, Bucket]:
    """``{day key: Bucket}`` of every call from the first of month ``since`` on, summed from the calls themselves."""
    return _count_calls(_capture_calls(txn, zone, since), zone, since)


def calls_by_work(page: Captured, days: Mapping[str, Any], day: str) -> Dict[Tuple[str, str], Bucket]:
    """One ``DayReads.work_calls`` page's calls of a local ``day`` (``day_of``'s key) as ``{(work, root): Bucket}``.

    ``work`` is the whole work a call is billed to: its helpers' calls, and those of the runs that continued it, carry
    the first root's id (``billing_group_key``). ``root`` is the call's own root, whose origin is its own
    (``usage_origin.root_causes``). Both are "" for a call of no task."""
    works = _count_calls([page], days["zone"], days["since"], day)
    return {(key.rpartition("|")[0], key.rpartition("|")[2]): bucket for key, bucket in works.items()}


def agree(txn: Any) -> bool:
    """Whether the day rows, the empty key included, still equal ``global`` in rows and cash. They stop to when an older
    version, which knows no days, writes calls. The counts of unpriced calls differ by design (``day_delta``)."""
    total, whole = _summed(txn.buckets(DAY_SCOPE)), txn.bucket("global")
    return (total.rows, total.cash) == (whole.rows, whole.cash)


def _first_month(zone: str) -> str:
    """Where the days begin: the month before the running one, so the calendar opens with a whole month behind it."""
    return month_key(month_bounds(month_key(time.time(), zone), zone)[0] - 1, zone)


def born_days() -> Dict[str, Any]:
    """``days_meta`` of a ledger the import is making: it reads every call anyway and counts its day as it goes."""
    zone = zone_in_force(None)
    return {"zone": zone, "since": _first_month(zone), "counted": utc_now_iso()}


def count_runs(days: Optional[Mapping[str, Any]]) -> bool:
    """Whether these days (``days_meta``'s answer) wait for a first count that this process is making now. One that failed
    is waited for by nobody: the save of a first sum makes its own (``sum_zone``)."""
    return bool(_AT_WORK) and not (days or {}).get("counted")


@contextlib.contextmanager
def _at_work() -> Iterator[None]:
    _AT_WORK.append(None)
    try:
        yield
    finally:
        _AT_WORK.pop()


@_at_work()
def recount(drive_root: Any, zone: str = "") -> bool:
    """Bring the day rows to what the calls say, cut in ``zone`` (else the zone in force), beside live writers; True
    when this count landed.

    False at once when nothing is owed: the days are counted, cut in that zone and ``agree``. Otherwise one short write
    opens the days where the store keeps none or cuts them otherwise (``counted`` None), and from then on every writer
    moves them. One read takes the window's calls and the stored day rows of the same snapshot, one short write adds to
    each day what the calls say minus what was stored: whatever writers moved in between stays in, and whatever was
    stale or cut in another zone goes out. The money outside the days becomes what is left of ``global``. It writes
    nothing (False) when ``days_meta`` is no longer what was opened: another count owns the rows.

    The window starts at the first of the previous month, or at the month of the newest stored day where an older
    version, which moves no days, wrote for longer than that; ``since`` never moves forward, and older days stay as they
    are. A first count that never landed is owed whole, and so are days cut in another zone: every midnight of theirs moved.

    The caller holds no settings lock. The store's own errors leave through here and change nothing that was counted.
    """
    from ouroboros import usage_store

    with usage_store.hold(drive_root) as txn:
        days = txn.days_meta()
        zone, counted = zone or zone_in_force(days), (days or {}).get("counted")
        previous = _first_month(zone)
        wanted = {"zone": zone, "since": min(previous, days["since"]) if days else previous, "counted": counted}
        if counted and days == wanted and agree(txn):
            return False
        newest = max(txn.keys(DAY_SCOPE), default="")[:7]
        window = min(previous, newest or previous) if counted and days["zone"] == zone else wanted["since"]
        if days != wanted:
            days = {**wanted, "counted": None}
            txn.set_meta(DAYS_META, days)
    with usage_store.read(drive_root) as txn:
        pages, stored = _capture_calls(txn, zone, window), txn.buckets(DAY_SCOPE)
    calls = _count_calls(pages, zone, window)
    with usage_store.hold(drive_root) as txn:
        if txn.days_meta() != days:
            return False
        keys = {key for key in (*calls, *stored) if key[:7] >= window}
        for key in keys:
            txn.bucket(DAY_SCOPE, key).add(calls.get(key, Bucket())).add(stored.get(key, Bucket()), -1)
        txn.save_buckets((DAY_SCOPE, key) for key in keys)
        whole = txn.bucket("global")
        dated = _summed({key: bucket for key, bucket in txn.buckets(DAY_SCOPE).items() if key})
        rest = txn.bucket(DAY_SCOPE)
        rest.rows, rest.cash = whole.rows - dated.rows, change_cash(whole.cash, dated.cash)
        txn.save_buckets([(DAY_SCOPE, "")])
        txn.set_meta(DAYS_META, {**days, "counted": utc_now_iso()})
    return True


def start_count(drive_root: Any) -> threading.Thread:
    """``recount`` on a thread of its own beside a start, which never waits for it: the first start of this version and
    a return from an older one read two months of calls, any other finds nothing owed. A failure is logged and leaves
    the count to the save of a first monthly sum or to the next start."""

    def count() -> None:
        began = time.time()
        try:
            if recount(drive_root):
                log.info("The usage store's calls were counted by day in %.1f s", time.time() - began)
        except Exception:
            log.warning("Counting the usage store's calls by day is left to the next start", exc_info=True)

    thread = threading.Thread(target=count, name="usage-days-count", daemon=True)
    thread.start()
    return thread


def sum_zone(drive_root: Any, named: Any) -> str:
    """The zone to save beside a monthly sum, with the days already counted in it when this returns.

    A sum that rules keeps its zone: a raise from another country moves no midnight. The first one is frozen in the zone
    of the page that saves it (``named``); a name this host cannot load gives way to the zone the days are cut in, then to
    the computer's. The caller holds no settings lock. When the ledger cannot be read the store's error leaves through
    here, and there is no first sum to save.
    """
    from ouroboros import usage_store
    from ouroboros.client_surface import normalize_timezone_name
    from ouroboros.settings_setup_contract import monthly_budget

    if monthly := monthly_budget():
        return monthly.zone
    with usage_store.read(drive_root) as txn:
        zone = normalize_timezone_name(named) or zone_in_force(txn.days_meta())
    recount(drive_root, zone)
    return zone


def month_facts(drive_root: Any) -> Dict[str, Any]:
    """``month_of`` in one short display read. It decides nothing and never raises for a ledger that cannot be read."""
    from ouroboros import usage_store

    try:
        with usage_store.read(drive_root, allow_stale=True) as txn:
            return month_of(txn)
    except (UsageAccountingError, OSError):
        return month_of(None)  # the readers of the limit beside this one log the same failure


def month_of(txn: Optional[Any]) -> Dict[str, Any]:
    """This month for every surface that shows it, as one transaction holds it; ``None`` is a ledger that cannot be
    read. What is not known is None, never zero.

    - ``key`` str: the month now, ``"2026-12"``, in ``zone`` str, the IANA name every date here is shown in;
    - ``limit_usd`` float or None: the monthly sum; None while no month rules, and the rest is said all the same;
    - ``counting`` bool: no month rules yet and the first count runs now, so the amounts are None for a moment;
    - ``spent_usd`` float or None: the month's known spend, confirmed and estimated;
    - ``left_usd`` float or None: what the limit still admits, 0.0 once it is reached; None without a limit;
    - ``unpriced`` int or None: this month's paid calls without a known price, which are in no sum;
    - ``lasts_until`` ISO instant or None: when the rest runs out at this month's pace; equal to ``resets_at`` it is
      enough for the month; None without a limit, with nothing left, or with nothing spent on a complete day yet;
    - ``starts_at``, ``resets_at`` ISO instants: the first midnight of this month and of the next;
    - ``since`` str: the first month with day sums, ``"2026-11"``, or ``""`` before there are any.
    """
    return month_money(txn)[0]


def month_money(txn: Optional[Any]) -> Tuple[Dict[str, Any], Optional[Tuple[Bucket, Dict[str, str]]]]:
    """``month_of``, and ``limit_money`` of the same reading while that month rules, else None."""
    from ouroboros.settings_setup_contract import monthly_budget

    now, monthly = time.time(), monthly_budget()
    days = None if txn is None else txn.days_meta()
    zone, limit = zone_in_force(days), monthly.limit_usd if monthly else None
    month = month_key(now, zone)
    # A month that rules is known whatever its days are worth, as at the gates; a preview of one is not worth a fold.
    sums = None if txn is None else txn.month_days(month) if monthly else txn.day_sums(month)
    starts, resets = month_bounds(month, zone)
    facts = {"key": month, "zone": zone, "limit_usd": limit, "counting": txn is not None and sums is None and count_runs(days),
             "spent_usd": None, "left_usd": None, "unpriced": None, "lasts_until": None, "starts_at": _iso_utc(starts),
             "resets_at": _iso_utc(resets), "since": (days or {}).get("since", "")}
    if sums is None:
        return facts, None
    total = _summed(sums)
    money = _with_limit(total.render_summary(), limit, total.cash)
    left = money.get("remaining_known_usd")
    ends = None if left is None else lasts_until({day: bucket.cash[0] for day, bucket in sums.items()}, left, now, zone)
    return {**facts, "spent_usd": money["settled_usd"], "left_usd": left, "unpriced": total.unknown,
            "lasts_until": None if ends is None else _iso_utc(ends)}, (total, {"period": month}) if monthly else None


def _iso_utc(instant: float) -> str:
    return _dt.datetime.fromtimestamp(instant, tz=_dt.timezone.utc).isoformat()
