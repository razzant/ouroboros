"""The calendar of the monthly limit: local days and months found from their own midnights, in any zone."""

from __future__ import annotations

import datetime as dt

import pytest

from ouroboros.budget_period import day_key, lasts_until, month_bounds, month_key, next_reset

HOUR = 3600
ZONES = ("UTC", "Europe/Moscow", "America/New_York", "Asia/Tokyo", "Asia/Kolkata", "Pacific/Kiritimati",
         "Pacific/Pago_Pago", "Australia/Lord_Howe",  # a half-hour clock change
         "America/Havana",  # the clock goes back over midnight: the first of November 2026 has two of them
         "America/Asuncion")  # the clock went forward over midnight: the first of October 2023 had none


def at(text: str) -> float:
    return dt.datetime.fromisoformat(text).timestamp()


def test_one_instant_is_another_day_and_another_month_in_another_zone():
    turn = at("2026-12-31T16:00:00+00:00")
    assert day_key(turn, "Asia/Tokyo") == "2027-01|01" and month_key(turn, "Asia/Tokyo") == "2027-01"
    assert day_key(turn, "UTC") == "2026-12|31" and month_key(turn, "America/New_York") == "2026-12"
    assert day_key(at("2026-12-31T23:59:59.999999+03:00"), "Europe/Moscow") == "2026-12|31"
    assert day_key(at("2027-01-01T00:00:00+03:00"), "Europe/Moscow") == "2027-01|01"


def test_a_month_ends_where_the_next_one_begins_in_every_zone_and_year():
    for zone in ZONES:
        month = "2023-01"
        first, after = month_bounds(month, zone)
        while month < "2028-01":
            assert month_key(first, zone) == month == month_key(after - 1e-3, zone), (zone, month)
            assert month_key(first - 1e-3, zone) < month < month_key(after, zone), (zone, month)
            assert day_key(first, zone) == f"{month}|01"
            assert next_reset(first, zone) == next_reset(after - 1e-3, zone) == after
            month = month_key(after, zone)
            first, following = month_bounds(month, zone)
            assert first == after, (zone, month)
            after = following
    assert month_bounds("2026-12", "Europe/Moscow") == (at("2026-12-01T00:00:00+03:00"), at("2027-01-01T00:00:00+03:00"))
    assert [round((month_bounds(m, "UTC")[1] - month_bounds(m, "UTC")[0]) / 86400) for m in ("2026-02", "2028-02", "2026-04", "2026-12")] == [28, 29, 30, 31]


def test_the_day_of_twenty_five_hours_keeps_every_hour_of_its_month():
    """November 2026 in New York begins with it. A wall-clock difference would end the month an hour early."""
    zone = "America/New_York"
    first, after = month_bounds("2026-11", zone)
    assert (first, after) == (at("2026-11-01T04:00:00+00:00"), at("2026-12-01T05:00:00+00:00"))
    assert after - first == (30 * 24 + 1) * HOUR
    hours: dict[str, int] = {}
    for step in range(-3, 30 * 24 + 4):
        key = day_key(first + step * HOUR, zone)
        assert (key[:7] == "2026-11") is (first <= first + step * HOUR < after), key
        hours[key] = hours.get(key, 0) + 1
    assert hours.pop("2026-11|01") == 25
    assert {key: count for key, count in hours.items() if key[:7] == "2026-11" and count != 24} == {}
    march = [day_key(month_bounds("2026-03", zone)[0] + step * HOUR, zone) for step in range(31 * 24 - 1)]
    assert march.count("2026-03|08") == 23 and march[-1] == "2026-03|31"


def test_the_rest_lasts_as_long_as_the_complete_days_of_this_month_say():
    zone, now = "Europe/Moscow", at("2026-12-22T00:20:00+03:00")
    spent = {f"{day:02d}": 1000 for day in range(1, 22)}
    assert lasts_until(spent, 5500, now, zone) == pytest.approx(now + 5.5 * 86400)
    # What today has spent so far is no whole day, so it does not move the pace.
    assert lasts_until({**spent, "22": 90_000}, 5500, now, zone) == pytest.approx(now + 5.5 * 86400)
    # A day without spending is a day: 2,100 in one of 21 days is 100 a day.
    assert lasts_until({"20": 2100}, 500, now, zone) == pytest.approx(now + 5 * 86400)


def test_the_forecast_never_passes_the_reset_and_says_nothing_without_a_pace():
    zone, now = "Europe/Moscow", at("2026-12-22T00:20:00+03:00")
    reset = at("2027-01-01T00:00:00+03:00")
    assert lasts_until({"01": 1000}, 5000, now, zone) == reset == next_reset(now, zone)  # enough for the month
    # All of it spent today, the first day of any spending: no complete day says how fast the rest goes, and it is not "enough".
    assert lasts_until({"22": 19.99}, 0.01, now, zone) is None and lasts_until({}, 1e300, now, zone) is None
    assert lasts_until({"01": 1000}, 0, now, zone) is None  # nothing left: the day it starts over is all there is to say
    first = at("2026-12-01T23:59:00+03:00")
    assert lasts_until({"01": 900}, 100, first, zone) is None  # the first of the month has no complete day behind it
    assert lasts_until({"01": 900}, 100, first + 120, zone) == pytest.approx(first + 120 + 86400 / 9)
