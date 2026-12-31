"""The calendar of the monthly limit: the local day and month an instant belongs to, and when that month turns.

Arithmetic over epoch seconds and an IANA zone name; no clock, store or setting is read here. Every edge is an instant
found from its own local midnight, never a wall-clock difference, so a day of 23 or 25 hours loses no hour of spending
and counts none twice. Which zone counts is the caller's fact (``settings_setup_contract.monthly_budget``).
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Mapping, Optional, Tuple
from zoneinfo import ZoneInfo

_DAY_SEC = 86_400


def day_key(instant: float, zone: str) -> str:
    """The local day of ``instant``, ``"2026-12|26"``: its month, then the day in it (the key of a stored day sum)."""
    return _dt.datetime.fromtimestamp(instant, ZoneInfo(zone)).strftime("%Y-%m|%d")


def month_key(instant: float, zone: str) -> str:
    """The local month of ``instant``, ``"2026-12"``; the keys sort as the months do."""
    return day_key(instant, zone)[:7]


def month_bounds(month: str, zone: str) -> Tuple[float, float]:
    """The first instant of a local month and the first of the next one: the month holds ``first <= instant < next``."""
    year, number = map(int, month.split("-"))
    following = (year + 1, 1) if number == 12 else (year, number + 1)
    return (_dt.datetime(year, number, 1, tzinfo=ZoneInfo(zone)).timestamp(),
            _dt.datetime(*following, 1, tzinfo=ZoneInfo(zone)).timestamp())


def day_bounds(day: str, zone: str) -> Tuple[float, float]:
    """The first instant of a local day (``"2026-12-26"``) and the first of the next one."""
    first = _dt.date.fromisoformat(day)
    return tuple(_dt.datetime(at.year, at.month, at.day, tzinfo=ZoneInfo(zone)).timestamp()
                 for at in (first, first + _dt.timedelta(days=1)))


def next_reset(instant: float, zone: str) -> float:
    """When the month of ``instant`` ends and its money starts over."""
    return month_bounds(month_key(instant, zone), zone)[1]


def lasts_until(spent: Mapping[str, Any], room: Any, now: float, zone: str) -> Optional[float]:
    """When ``room`` dollars run out at the mean of this month's complete days, a day without spending being a zero day.

    ``spent`` maps the days of this month (``"08"``) to dollars; today's is not complete and says nothing of the pace.
    The answer never passes ``next_reset``, and that instant itself means the rest is enough for the month. ``None``
    when there is nothing to forecast: nothing spent on a complete day yet, or no room left.
    """
    room, today = float(room), int(day_key(now, zone)[-2:])
    before = sum(float(spent.get(f"{day:02d}") or 0) for day in range(1, today))
    if before <= 0 or room <= 0:
        return None
    pace = before / (today - 1)
    reset = next_reset(now, zone)
    return now + room / pace * _DAY_SEC if pace * (reset - now) > room * _DAY_SEC else reset
