"""The month's money as sums of local days beside the usage store's other summaries (``ouroboros/usage_days.py``)."""

from __future__ import annotations

import ast
import datetime as dt
import json
import pathlib
import random
import threading
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from ouroboros import settings_setup_contract, usage_days, usage_store
from ouroboros import usage_accounting as ua
from ouroboros._usage_rows import Bucket
from ouroboros.usage_ledger import UsageLockUnavailable
from tests._source_scan import parse
from tests._usage_store_testing import root as root, write_journal

REPO = pathlib.Path(__file__).resolve().parents[1]
ZONES = ("Europe/Moscow", "America/New_York", "Asia/Kolkata")
DAYS = {"zone": "Europe/Moscow", "since": "2026-11"}
NOW = dt.datetime.fromisoformat("2026-12-22T00:20:00+03:00").timestamp()


def instant(text):
    return dt.datetime.fromisoformat(text).timestamp()


@pytest.fixture(autouse=True)
def clock(root, monkeypatch):
    """The moment a test runs at, which it may move; the computer stands in Moscow and the settings are this test's own."""
    now = [NOW]
    monkeypatch.setenv("TZ", "Europe/Moscow")
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", root / "settings.json")
    for module in (usage_days, settings_setup_contract):
        monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: now[0]))
    monkeypatch.setattr(usage_store, "utc_now_iso", lambda: dt.datetime.fromtimestamp(now[0], dt.timezone.utc).isoformat())
    return now


@pytest.fixture
def older(monkeypatch):
    """Writes as an older version makes them: every other summary moves, the days do not."""
    apply = usage_store.Txn._apply

    def switch(on):
        monkeypatch.setattr(usage_store.Txn, "_apply", (lambda txn, row, sign, _days, *stamps: apply(txn, row, sign, None, *stamps))
                            if on else apply)
    return switch


def forget_days(root):
    """The ledger as an older version leaves it: no word of days in it."""
    with usage_store.hold(root) as txn:
        txn.set_meta(usage_days.DAYS_META, None)
        txn.conn.execute("DELETE FROM summaries WHERE scope=?", (usage_days.DAY_SCOPE,))


def set_month(root, usd, zone="Europe/Moscow"):
    (root / "settings.json").write_text(json.dumps(
        {"OUROBOROS_MONTHLY_BUDGET_USD": usd, "OUROBOROS_BUDGET_TIMEZONE": zone}), encoding="utf-8")


def write_call(root, attempt_id, reserved, usd, *, final=True, **fields):
    row = {"kind": "attempt", "attempt_id": attempt_id, "task_id": "t", "root_task_id": "r", "model": "m",
           "provider": "openai", "category": "task", "source": "test", "reservation_upper_bound_usd": "1",
           "pricing_known": True, "provider_receipt_binding": {"id": attempt_id}, **fields}
    with usage_store.hold(root) as txn:
        for step in ({"state": "reserved"}, {"state": "dispatched"}, {"state": "settled", "cost_usd": usd, "cost_final": final}):
            txn.write({**row, **step, "ts": reserved}, txn.attempt(attempt_id))


def late_price(root, attempt_id, usd):
    """The provider's own price takes the place of an estimate, whenever it arrives."""
    fact = {"attempt_id": attempt_id, "provider": "openai", "binding": {"id": attempt_id}, "evidence_ref": "bill", "cost_usd": usd}
    assert ua.apply_provider_price_receipt(root, attempt_id, fact)["status"] == "applied"


def spent(root):
    """``{day: known dollars}`` as the store holds them, ``""`` for the money outside the days."""
    with usage_store.read(root) as txn:
        return {key: float(day.cash[0]) for key, day in txn.buckets(usage_days.DAY_SCOPE).items()}


def days_of(root):
    with usage_store.read(root) as txn:
        assert usage_days.agree(txn)
        return txn.days_meta()


def store_days(root, sums, *, counted="2026-12-20T00:00:00+00:00", unpriced=0):
    """The day rows and ``meta.days`` as a landed count leaves them."""
    columns = usage_store._SUMMARY_COLUMNS
    with usage_store.hold(root) as txn:
        txn.set_meta(usage_days.DAYS_META, {**DAYS, "counted": counted})
        txn.conn.execute("DELETE FROM summaries WHERE scope=?", (usage_days.DAY_SCOPE,))
        for key, usd in sums.items():
            bucket = Bucket(rows=1, cash=(Decimal(usd), Decimal(usd), Decimal(0), Decimal(0), Decimal(0)), unknown=unpriced)
            txn.conn.execute(f"INSERT INTO summaries ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})",
                             usage_store._bucket_record(usage_days.DAY_SCOPE, key, bucket))


@pytest.mark.parametrize(("kind", "reserved", "dispatched", "recorded", "day"), [
    # The month that admitted a call pays for it: it was sent and priced on the other side of midnight.
    ("attempt", "2026-12-31T20:59:59+00:00", "2026-12-31T21:00:01+00:00", "2027-01-01T09:00:00+00:00", "2026-12|31"),
    (None, None, "2026-12-31T21:00:01+00:00", "2027-02-01T09:00:00+00:00", "2027-01|01"),
    ("attempt", "2026-12-08T10:00:00Z", None, "2026-12-09T10:00:00Z", "2026-12|08"),
    # A one-time record has no start: a priced session of a delegated agent counts on the day it was written down.
    ("subscription_session", None, None, "2026-12-31T21:30:00+00:00", "2027-01|01"),
    ("external_unmetered", None, None, "2026-12-08T10:00:00+00:00", "2026-12|08"),
    # Outside the days: older than the first counted month, history without a start of its own, no readable time.
    ("attempt", "2026-10-31T20:59:59+00:00", None, "2026-12-08T10:00:00+00:00", ""),
    ("attempt", "2026-10-31T21:00:00+00:00", None, "2026-12-08T10:00:00+00:00", "2026-11|01"),
    ("usage_baseline_group", None, None, "2026-12-08T10:00:00+00:00", ""),
    ("legacy_delta", None, None, "2026-12-08T10:00:00+00:00", ""),
    ("attempt", None, None, "2026-12-08T10:00:00+00:00", ""),
    ("subscription_session", None, None, "", ""),
])
def test_a_row_belongs_to_the_local_day_it_started(kind, reserved, dispatched, recorded, day):
    assert usage_days.day_of(DAYS, kind, reserved, dispatched, recorded) == day


@pytest.mark.parametrize(("row", "unpriced", "known"), [
    ({"provider": "openai", "cost_usd": None}, 1, "0"),
    ({"provider": "openai", "cost_usd": "2.5", "cost_final": True}, 0, "2.5"),
    ({"provider": "Claudexor", "cost_usd": None}, 0, "0"),
    ({"provider": "local", "cost_usd": None}, 0, "0"),
    ({"kind": "subscription_session", "provider": "codex-plan", "cost_usd": None}, 0, "0"),
    ({"kind": "subscription_session", "provider": "codex-plan", "cost_usd": "1.25", "cost_final": True}, 0, "1.25"),
    ({"kind": "external_unmetered", "provider": "external", "cost_usd": None}, 1, "0"),
])
def test_only_a_missing_price_somebody_is_billed_for_is_unpriced(row, unpriced, known):
    delta = usage_days.day_delta({"kind": "attempt", "state": "settled", **row})
    assert (delta.rows, delta.unknown, delta.cash[0]) == (1, unpriced, Decimal(known))


def test_the_limit_in_force_is_measured_against_its_own_money(root, monkeypatch):
    """A ledger an older version wrote keeps no days: the month is then read from the calls, never "nothing spent"."""
    write_call(root, "october", "2026-10-03T10:00:00+00:00", "99")
    write_call(root, "edge", "2026-11-30T21:00:00+00:00", "0.5")  # the first of December in Moscow, November in UTC
    write_call(root, "december", "2026-12-08T10:00:00+00:00", "1.5")
    write_call(root, "november", "2026-11-30T20:59:59+00:00", "7")
    with usage_store.hold(root) as txn:
        txn.set_meta(usage_days.DAYS_META, None)
    with usage_store.read(root) as txn:
        assert txn.days_meta() is None and txn.limit_bucket().cash[0] == Decimal("108")
    set_month(root, 20)
    with usage_store.read(root) as txn:
        assert txn.limit_bucket().cash[0] == Decimal("2") and txn.month_bucket("2026-11").cash[0] == Decimal("7")
        assert set(usage_days.fold(txn, "UTC", "2026-11")) == {"2026-11|30", "2026-12|08"}
    set_month(root, 20, zone="UTC")
    with usage_store.read(root) as txn:
        assert txn.limit_bucket().cash[0] == Decimal("1.5")
    (root / "settings.json").unlink()
    store_days(root, {"2026-11|30": "7", "2026-12|01": "0.5", "2026-12|08": "1.5", "": "99"})
    set_month(root, 20)
    monkeypatch.setattr(usage_days, "fold", lambda *_: pytest.fail("a counted month read its calls again"))
    with usage_store.read(root) as txn:
        assert txn.limit_bucket().cash[0] == Decimal("2") and txn.month_bucket("2027-01").rows == 0


def test_the_days_agree_with_the_whole_ledger_in_rows_and_cash(root):
    write_call(root, "a", "2026-12-08T10:00:00+00:00", "1.5")
    write_call(root, "b", "2026-10-08T10:00:00+00:00", "3")
    for sums, whole in (({"2026-12|08": "1.5", "": "3"}, True), ({"2026-12|08": "1.51", "": "3"}, False),
                        ({"2026-12|08": "4.5"}, False)):
        store_days(root, sums, unpriced=4)  # what counts as unpriced differs from the ledger's own word by design
        with usage_store.read(root) as txn:
            assert usage_days.agree(txn) is whole, sums


FACTS = {"key": str, "zone": str, "limit_usd": (float, type(None)), "counting": bool, "spent_usd": (float, type(None)),
         "left_usd": (float, type(None)), "unpriced": (int, type(None)), "lasts_until": (str, type(None)),
         "starts_at": str, "resets_at": str, "since": str}


def facts(root):
    found = usage_days.month_facts(root)
    assert set(found) == set(FACTS) and all(isinstance(found[key], kind) for key, kind in FACTS.items()), found
    assert (found["key"], found["zone"]) == ("2026-12", "Europe/Moscow")
    assert (found["starts_at"], found["resets_at"]) == ("2026-11-30T21:00:00+00:00", "2026-12-31T21:00:00+00:00")
    return found


def test_the_months_facts_are_said_with_and_without_a_limit(root):
    store_days(root, {"2026-11|30": "7", "2026-12|08": "2100", "2026-12|22": "5"}, unpriced=1)
    said = facts(root)
    assert (said["limit_usd"], said["left_usd"], said["lasts_until"], said["counting"]) == (None, None, None, False)
    assert (said["spent_usd"], said["unpriced"], said["since"]) == (2105.0, 2, "2026-11")
    set_month(root, 2505)
    said = facts(root)
    assert (said["limit_usd"], said["spent_usd"], said["left_usd"]) == (2505.0, 2105.0, 400.0)
    assert said["lasts_until"] == "2026-12-25T21:20:00+00:00"  # $400 at $100 a day, the mean of twenty-one days
    set_month(root, 90_000)
    assert facts(root)["lasts_until"] == facts(root)["resets_at"]  # enough for the month
    set_month(root, 2105)
    assert (facts(root)["left_usd"], facts(root)["lasts_until"]) == (0.0, None)


UNKNOWN = dict.fromkeys(("spent_usd", "left_usd", "unpriced", "lasts_until"))


def busy(*_args, **_kwargs):
    raise UsageLockUnavailable("busy", reason="contention")


def test_an_amount_nobody_can_know_yet_is_none_and_never_zero(root, monkeypatch):
    store_days(root, {}, counted=None)
    assert {**facts(root), **UNKNOWN} == facts(root)
    set_month(root, 20)
    monkeypatch.setattr(usage_store, "read", busy)
    assert facts(root)["limit_usd"] == 20.0
    assert {**facts(root), **UNKNOWN, "counting": False} == facts(root)


def test_days_cut_in_another_zone_are_not_the_month_that_rules(root):
    """The count of a page in New York landed last, the sum of a page in Tokyo is the one saved: its month is read from the
    calls, for the gates and the page alike, until a start cuts the days in its zone."""
    write_call(root, "evening", "2026-11-30T16:00:00+00:00", 7)  # December in Tokyo, November in New York
    usage_days.recount(root, "America/New_York")
    set_month(root, 5, zone="Asia/Tokyo")
    with usage_store.read(root) as txn:
        assert txn.day_sums("2026-12") is None and txn.exceeds_limit(5)
    said = usage_days.month_facts(root)
    assert (said["zone"], said["spent_usd"], said["left_usd"], said["counting"]) == ("Asia/Tokyo", 7.0, 0.0, False)
    assert usage_days.recount(root) and days_of(root)["zone"] == "Asia/Tokyo"
    assert usage_days.month_facts(root)["left_usd"] == 0.0


def test_the_months_facts_cost_the_same_on_the_second_and_on_the_last_day(root, monkeypatch):
    """Every open page asks for the state over and over: one row comes out of the store, however many days it sums."""
    set_month(root, 90_000)
    loads = json.loads

    def decoded(days):
        store_days(root, {f"2026-12|{day:02d}": str(day) for day in range(1, days + 1)}, unpriced=1)
        calls = []
        with monkeypatch.context() as counting:
            counting.setattr(json, "loads", lambda *args, **kwargs: calls.append(1) or loads(*args, **kwargs))
            said = usage_days.month_facts(root)
        assert (said["spent_usd"], said["unpriced"]) == (days * (days + 1) / 2, days)
        return len(calls)

    assert decoded(2) == decoded(21)


def test_a_write_reads_the_days_once_and_prices_each_of_its_rows_once(root, monkeypatch):
    from ouroboros import _usage_rows

    asked, meta, cash = [], usage_store.Txn.meta, _usage_rows.cash_contribution
    monkeypatch.setattr(usage_store.Txn, "meta", lambda txn, key: asked.append(key) or meta(txn, key))
    monkeypatch.setattr(_usage_rows, "cash_contribution", lambda row: asked.append("cash") or cash(row))
    write_call(root, "one", "2026-12-08T10:00:00+00:00", 2)  # reserved, dispatched, settled: one row in, then one for another
    assert (asked.count(usage_days.DAYS_META), asked.count("cash")) == (3, 5)
    assert spent(root) == {"2026-12|08": 2}


def test_a_sum_is_frozen_in_the_zone_of_the_page_that_first_saved_it(root, monkeypatch):
    counted = []
    monkeypatch.setattr(usage_days, "recount", lambda _root, zone: counted.append(zone))
    monkeypatch.setattr("ouroboros.platform_layer.local_zoneinfo", lambda: dt.timezone(dt.timedelta(hours=3)))
    with usage_store.hold(root) as txn:
        txn.set_meta(usage_days.DAYS_META, None)
    assert usage_days.sum_zone(root, None) == "UTC"  # a computer that has only an offset names no zone
    store_days(root, {})
    assert usage_days.sum_zone(root, "America/New_York") == "America/New_York"
    assert usage_days.sum_zone(root, "Mars/Olympus") == usage_days.sum_zone(root, "") == "Europe/Moscow"
    assert counted == ["UTC", "America/New_York", "Europe/Moscow", "Europe/Moscow"]
    set_month(root, 20)
    assert usage_days.sum_zone(root, "America/New_York") == "Europe/Moscow"  # a raise from abroad moves no midnight
    assert len(counted) == 4


def test_the_computers_own_zone_is_its_name_and_never_a_bare_offset(monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    assert usage_days.machine_zone() == "Asia/Tokyo"
    monkeypatch.setattr("ouroboros.platform_layer.local_zoneinfo", lambda: dt.timezone(dt.timedelta(hours=3)))
    assert usage_days.machine_zone() == "UTC"


# ---- every write moves its call's day, and the count finds the same sums ------------------------------------------

class Calls:
    """What a history did, kept apart from the store: each call's own start and the row it stands at now."""

    def __init__(self, seed):
        self.rng, self.rows, self.starts, self.open = random.Random(seed), {}, {}, []
        midnights = [dt.datetime(2026, 10, 28, tzinfo=ZoneInfo(zone)) + dt.timedelta(days=day)
                     for zone in ZONES for day in range(54)]
        beside = [dt.timedelta(microseconds=-1), dt.timedelta(0), dt.timedelta(seconds=1)]
        self.moments = sorted((self.rng.choice(midnights) + self.rng.choice(beside)).astimezone(dt.timezone.utc)
                              if self.rng.random() < .6 else dt.datetime(2026, 10, 28, tzinfo=dt.timezone.utc)
                              + self.rng.random() * dt.timedelta(days=54) for _ in range(260))

    def money(self):
        return self.rng.choice([0, 1.25, "0.1", "0.000001", "12345678901234567890.123456789", round(self.rng.random() * 3, 9)])

    def begin(self, moment):
        rng, name = self.rng, f"c{len(self.rows)}"
        row = {"attempt_id": name, "task_id": rng.choice(["t1", "t2"]), "root_task_id": "r", "model": "m", "source": "test",
               "category": "task", "provider": rng.choice(["openai", "openrouter", "claudexor", "local"]), "kind": "attempt"}
        kind = rng.random()
        if kind > .22:
            self.open.append(name)
            return {**row, "state": "reserved", "reservation_upper_bound_usd": rng.choice([None, self.money()]),
                    "pricing_known": rng.random() < .8, "provider_receipt_binding": {"id": name}}
        price = rng.choice([None, self.money()])
        row.update(state="settled", cost_usd=price, cost_final=rng.random() < .5)
        if kind > .1:
            return {**row, "kind": "subscription_session", "provider": "claude-code", "subscription_route": "claude-code"}
        if kind > .04:
            return {**row, "kind": "external_unmetered", "provider": "external", "cost_usd": None}
        self.starts[name] = None  # pre-ledger history has no start of its own
        return {**row, "kind": "legacy_usage", "provider": "legacy"}

    def go_on(self, name):
        """The next legal state of a call that has begun: sent, given back, priced, priced in part, lost, priced late."""
        rng, row = self.rng, self.rows[name]
        ends = {"reserved": ["dispatched"] * 5 + ["released"], "dispatched": ["priced"] * 4 + ["part", "unpriced", "unsent"]
                + ["unresolved"] * 3, "unresolved": ["abandoned", "late"], "settled": ["late"]}[row["state"]]
        end = rng.choice(ends)
        if end not in ("dispatched", "unresolved", "abandoned") and not (end == "priced" and rng.random() < .4):
            self.open.remove(name)
        priced = {"state": "settled", "cost_usd": self.money(), "cost_final": True}
        if end == "priced":  # still open: an estimate, which the provider's own price replaces some day
            return {**row, **priced, "cost_final": name not in self.open, "cost_estimated": name in self.open}
        if end == "late" and row["state"] == "settled" and row.get("settle_reason") != "abandoned":
            receipt = {"attempt_id": name, "provider": row["provider"], "binding": {"id": name}, "evidence_ref": "bill"}
            return {**row, **priced, "settle_reason": "late_receipt",
                    "provider_price_receipt": {**receipt, "cost_usd": priced["cost_usd"]}}
        return {**row, **{
            "dispatched": {"state": "dispatched"}, "unresolved": {"state": "unresolved", "reason": "response lost"},
            "released": {"state": "released", "reason": "not_dispatched"},
            "unsent": {"state": "released", "reason": "before_dispatch_failed:not_started"},
            "part": {**priced, "cost_final": False, "cost_partial": True, "cost_estimated": rng.random() < .5},
            "unpriced": {"state": "settled", "cost_usd": None, "cost_final": False},
            "abandoned": {"state": "settled", "settle_reason": "abandoned", "cost_usd": None, "cost_final": False},
            "late": {**priced, "settle_reason": "late_receipt"}}[end]}

    def write(self, root, moments):
        while moments:
            with usage_store.hold(root) as txn:
                for moment in moments[:9]:
                    name = self.rng.choice(self.open) if self.open and self.rng.random() < .6 else None
                    row = self.go_on(name) if name else self.begin(moment)
                    row["ts"] = moment.isoformat()
                    txn.write(row, txn.attempt(row["attempt_id"]))
                    self.rows[row["attempt_id"]] = row
                    self.starts.setdefault(row["attempt_id"], moment)
            moments = moments[9:]


def by_hand(calls, zone, since):
    """``{day: [rows, spent, reserved, unresolved, without a price]}`` of the model's own rows, in exact fractions;
    ``""`` holds what lies outside the days."""
    days = {}
    for name, row in calls.rows.items():
        start = calls.starts[name]
        key = start.astimezone(ZoneInfo(zone)).strftime("%Y-%m|%d") if start else ""
        day = days.setdefault(key if key[:7] >= since else "", [0, *[Fraction(0)] * 3, 0])
        cost, bound = (None if row.get(name) is None else Fraction(str(row[name]))
                       for name in ("cost_usd", "reservation_upper_bound_usd"))
        priced = row["state"] == "settled" and cost is not None
        day[0] += 1
        day[1] += cost if priced else 0
        day[2] += bound or 0 if row["state"] == "reserved" else 0
        day[3] += bound or 0 if row["state"] in ("dispatched", "unresolved", "settled") and not priced else 0
        billed = row["provider"] not in ("claudexor", "local") and row["kind"] != "subscription_session"
        missing = (cost is None or row.get("cost_partial", False) if row["state"] == "settled"
                   else bound is None or not row["pricing_known"]) and row["state"] != "released"
        day[4] += billed and missing
    return days


def assert_the_days_are_right(root, calls, zone, since="2026-11"):
    expected = by_hand(calls, zone, since)
    rest = expected.pop("", [0, *[Fraction(0)] * 3, 0])
    with usage_store.read(root) as txn:
        days, meta = txn.buckets(usage_days.DAY_SCOPE), txn.days_meta()
        assert meta["counted"] and (meta["zone"], meta["since"]) == (zone, since)
        assert usage_days.agree(txn), "the days and what lies outside them are all the money there is"
        outside = days.pop("", Bucket())
        assert days == usage_days.fold(txn, zone, since), "what the writers moved is what a count of the calls finds"
    found = {key: [day.rows, *(Fraction(day.cash[part]) for part in (0, 3, 4)), day.unknown] for key, day in days.items()}
    assert found == expected
    assert [outside.rows, *(Fraction(outside.cash[part]) for part in (0, 3, 4))] == rest[:4]
    assert all(Fraction(day.cash[1]) + Fraction(day.cash[2]) == Fraction(day.cash[0]) for day in days.values())


@pytest.mark.parametrize("zone", ZONES)
@pytest.mark.parametrize("seed", range(3))
def test_the_days_stay_right_through_any_history_and_a_return_from_an_older_version(root, clock, older, zone, seed):
    calls = Calls(seed)
    first, second, third, fourth = (calls.moments[start:start + 65] for start in range(0, 260, 65))
    older(True)
    calls.write(root, first)
    forget_days(root)
    older(False)
    assert usage_days.recount(root, zone) is True
    assert_the_days_are_right(root, calls, zone)
    calls.write(root, second)  # from here on every write moves its day: no count is needed
    assert_the_days_are_right(root, calls, zone)
    assert usage_days.recount(root, zone) is False
    older(True)  # a restored older version writes for a while, prices of its successor's calls included
    calls.write(root, third)
    with usage_store.read(root) as txn:
        assert not usage_days.agree(txn)
    older(False)
    assert usage_days.recount(root, zone) is True
    assert_the_days_are_right(root, calls, zone)
    calls.write(root, fourth)
    assert_the_days_are_right(root, calls, zone)


# ---- the count, beside everything that goes on --------------------------------------------------------------------

@pytest.mark.parametrize(("zone", "midnight"), [
    ("Europe/Moscow", "2026-12-08T21:00:00+00:00"), ("Asia/Kolkata", "2026-12-08T18:30:00+00:00"),
    ("Asia/Kathmandu", "2026-12-08T18:15:00+00:00"), ("Pacific/Chatham", "2026-12-08T10:15:00+00:00")])
def test_calls_alike_in_everything_are_counted_apart_across_a_midnight_within_the_hour(root, zone, midnight):
    midnight = dt.datetime.fromisoformat(midnight)
    for number, moment in enumerate((midnight - dt.timedelta(microseconds=1), midnight, midnight + dt.timedelta(minutes=14))):
        write_call(root, f"c{number}", moment.isoformat(), 1)
    with usage_store.read(root) as txn:
        days = usage_days.fold(txn, zone, "2026-11")
    assert {key[-2:]: (day.rows, day.cash[0]) for key, day in days.items()} == {"08": (1, 1), "09": (2, 2)}


BEFORE = {"": 99, "2026-11|20": 4, "2026-12|08": 6, "2026-12|09": 8}  # the days of ``uncounted`` once they are counted


@pytest.fixture
def uncounted(root, older):
    """An older version's ledger: estimates of October, November and, twice, December; no days."""
    older(True)
    write_call(root, "october", "2026-10-03T10:00:00+00:00", 99, final=False)
    write_call(root, "november", "2026-11-20T10:00:00+00:00", 4, final=False)
    write_call(root, "early", "2026-12-08T10:00:00+00:00", 6, final=False)
    write_call(root, "evening", "2026-12-08T22:00:00+00:00", 8, final=False)  # the ninth in Moscow, the eighth in New York
    forget_days(root)
    older(False)
    return root


def test_a_count_beside_live_writers_loses_nothing_and_counts_nothing_twice(uncounted, monkeypatch):
    root, read, count = uncounted, usage_store.read, usage_days._count_calls

    def after_the_opening(*args, **kwargs):
        late_price(root, "early", 5)
        return read(*args, **kwargs)

    def after_the_read(*args):
        monkeypatch.setattr(usage_store, "read", read)
        late_price(root, "evening", 3)
        assert spent(root)["2026-12|09"] == -5, "the price moved a day whose call the count has yet to bring"
        late_price(root, "october", 90)
        write_call(root, "new", "2026-12-21T20:00:00+00:00", 1)
        return count(*args)

    monkeypatch.setattr(usage_store, "read", after_the_opening)
    monkeypatch.setattr(usage_days, "_count_calls", after_the_read)
    assert usage_days.recount(root) is True
    assert spent(root) == {**BEFORE, "": 90, "2026-12|08": 5, "2026-12|09": 3, "2026-12|21": 1}
    assert {**days_of(root), "counted": None} == {**DAYS, "counted": None}


@pytest.mark.parametrize(("other", "days"), [("Europe/Moscow", BEFORE),
                                             ("America/New_York", {"": 99, "2026-11|20": 4, "2026-12|08": 14})])
def test_of_two_counts_at_once_only_one_lands(uncounted, monkeypatch, other, days):
    """A start is counting when a page saves the first monthly sum: in the same zone or in its own."""
    root, count = uncounted, usage_days._count_calls

    def overtaken(*args):
        monkeypatch.setattr(usage_days, "_count_calls", count)
        assert usage_days.recount(root, other) is True
        return count(*args)

    monkeypatch.setattr(usage_days, "_count_calls", overtaken)
    assert usage_days.recount(root) is False
    assert spent(root) == days and days_of(root)["zone"] == other
    assert usage_days.recount(root) is False, "the next start keeps the zone the page counted in"


def test_a_count_that_died_is_owed_whole_and_gates_read_the_calls_until_it_lands(uncounted, clock, monkeypatch):
    root = uncounted
    with monkeypatch.context() as crash:
        crash.setattr(usage_days, "_count_calls", lambda *_: (_ for _ in ()).throw(RuntimeError("the process ended")))
        with pytest.raises(RuntimeError):
            usage_days.recount(root)
    write_call(root, "new", "2026-12-21T20:00:00+00:00", 1)
    set_month(root, 20)
    with usage_store.read(root) as txn:
        assert txn.days_meta() == {**DAYS, "counted": None} and txn.limit_bucket().cash[0] == Decimal("15")
    clock[0] = instant("2027-02-05T10:00:00+03:00")  # nobody started it again before February
    assert usage_days.recount(root) is True
    assert spent(root) == {**BEFORE, "2026-12|21": 1}


def test_a_return_after_months_counts_from_the_last_day_this_version_wrote(uncounted, clock, older):
    root = uncounted
    assert usage_days.recount(root) is True
    clock[0] = instant("2027-03-03T10:00:00+03:00")
    older(True)
    late_price(root, "early", 2)
    for name, day in (("still", "2026-12-28"), ("january", "2027-01-10"), ("march", "2027-03-02")):
        write_call(root, name, f"{day}T10:00:00+00:00", 1)
    older(False)
    assert usage_days.recount(root) is True
    assert spent(root) == {**BEFORE, "2026-12|08": 2, "2026-12|28": 1, "2027-01|10": 1, "2027-03|02": 1}
    assert days_of(root)["since"] == "2026-11"


def test_a_new_zone_cuts_every_kept_month_anew(uncounted, clock):
    """The first sum is set abroad after months of days cut elsewhere: no kept day may differ from its own calls."""
    root = uncounted
    assert usage_days.recount(root) is True
    clock[0] = instant("2027-01-10T10:00:00+03:00")
    # Each side of the edges of November, December and January, in Moscow and in New York.
    for name, moment in (("eve", "2026-10-31T22:00:00"), ("first", "2026-11-01T04:30:00"), ("leaves", "2026-11-30T22:00:00"), ("stays", "2026-12-01T04:59:59"),
                         ("enters", "2026-12-01T05:00:00"), ("year", "2026-12-31T22:00:00"), ("january", "2027-01-01T05:00:00")):
        write_call(root, name, f"{moment}+00:00", 1)
    assert spent(root) == {**BEFORE, "2026-11|01": 2, "2026-12|01": 3, "2027-01|01": 2}
    assert usage_days.recount(root, "America/New_York") is True
    # What October in New York reserved leaves the days with the money from before them.
    days = {"2026-11|01": 1, "2026-11|20": 4, "2026-11|30": 2, "2026-12|01": 1, "2026-12|08": 14, "2026-12|31": 1, "2027-01|01": 1}
    assert spent(root) == {"": 100, **days}
    with usage_store.read(root) as txn:
        assert {key: day.cash[0] for key, day in usage_days.fold(txn, "America/New_York", "2026-11").items()} == days
    assert {**days_of(root), "counted": None} == {"zone": "America/New_York", "since": "2026-11", "counted": None}


def test_a_ledger_the_import_makes_is_born_counted(root):
    """A new install and a return from a release that kept its money in a journal never say "Counting"."""
    call = {"kind": "attempt", "task_id": "t", "root_task_id": "r", "provider": "openai", "model": "m", "category": "task",
            "source": "journal", "reservation_upper_bound_usd": "0.5", "pricing_known": True}
    steps = [{"state": "reserved"}, {"state": "dispatched"}, {"state": "settled", "cost_usd": "0.25", "cost_final": True}]
    write_journal(root, [
        *({**call, **step, "attempt_id": "october", "ts": "2026-10-08T10:00:00+00:00"} for step in steps),
        *({**call, **step, "attempt_id": "december", "ts": "2026-12-08T22:00:00+00:00"} for step in steps),
        {**call, **steps[0], "attempt_id": "open", "ts": "2026-12-09T10:00:00+00:00"},
        {"kind": "subscription_session", "attempt_id": "session", "state": "settled", "provider": "claude-code",
         "cost_usd": 2, "cost_final": True, "ts": "2026-12-10T10:00:00+00:00"}])
    assert days_of(root)["counted"] and {**days_of(root), "counted": None} == {**DAYS, "counted": None}
    assert spent(root) == {"": 0.25, "2026-12|09": 0.25, "2026-12|10": 2}
    with usage_store.read(root) as txn:
        assert {key: day for key, day in txn.buckets(usage_days.DAY_SCOPE).items() if key} == usage_days.fold(txn, *DAYS.values())
    assert usage_days.recount(root) is False


def test_no_start_waits_for_the_count_and_a_failed_one_is_left_to_the_next(uncounted, monkeypatch, caplog):
    counted_on, entered, go_on = [], threading.Event(), threading.Event()

    def held(_root):
        counted_on.append(threading.current_thread())
        entered.set()
        assert go_on.wait(20)
        raise UsageLockUnavailable("busy", reason="contention")

    with monkeypatch.context() as busy:
        busy.setattr(usage_days, "recount", held)
        thread = usage_days.start_count(uncounted)
        assert entered.wait(20) and counted_on == [thread], "the thread that starts the server never counts"
        go_on.set()
        thread.join(20)
        assert "left to the next start" in caplog.text
    usage_days.start_count(uncounted).join(20)
    assert spent(uncounted) == BEFORE
    monkeypatch.setattr(usage_days, "_capture_calls", lambda *_: pytest.fail("a start with nothing owed read the calls"))
    assert usage_days.recount(uncounted) is False
    steps = (REPO / "server.py").read_text(encoding="utf-8")
    assert steps.index('("usage_store", _usage_store)') < steps.index('usage_days.start_count(lifespan_drive_root)')


def test_counting_is_said_while_a_count_runs_and_after_a_failed_one_a_first_sum_can_be_set(uncounted, monkeypatch):
    """Otherwise one busy moment at a start would leave the page at "Counting…", taking no sum, until the next start."""
    root, count, seen = uncounted, usage_days._count_calls, []

    def fails(*_args):
        seen.append(facts(root))
        busy()

    assert facts(root)["counting"] is False, "nobody counts yet"
    monkeypatch.setattr(usage_days, "_count_calls", fails)
    usage_days.start_count(root).join(20)
    during, after = seen.pop(), facts(root)
    assert during == {**after, "counting": True} and after == {**after, **UNKNOWN, "counting": False}
    monkeypatch.setattr(usage_days, "_count_calls", count)
    assert usage_days.sum_zone(root, "Europe/Moscow") == "Europe/Moscow"  # what the save of a first sum does
    assert (facts(root)["counting"], facts(root)["spent_usd"]) == (False, 14.0)


# ---- what the limit in force is measured against ------------------------------------------------------------------

def test_without_a_monthly_sum_the_days_change_no_answer(uncounted):
    def answers():
        with usage_store.read(uncounted) as txn:
            asked = [txn.totals(), txn.summary(), [txn.exceeds_limit(limit) for limit in (1, 116.9, 117, 118)], txn.marker()]
        return [*asked, ua.usage_projection(uncounted, include_roots=True), ua.usage_writer_snapshot(uncounted),
                ua.usage_breakdown(uncounted, include_owners=True)]

    before = answers()
    assert usage_days.recount(uncounted) is True and spent(uncounted) == BEFORE
    assert json.dumps(answers(), default=str) == json.dumps(before, default=str)


def test_the_states_one_reading_names_one_month_and_sums_its_days_once(root, clock, monkeypatch):
    """The header's number and the card's: one month, even when it turns between them, and one fold while the days wait."""
    write_call(root, "december", "2026-12-08T10:00:00+00:00", 2)
    set_month(root, 20)
    real, asked = usage_store.Txn.day_sums, []

    def then_january(txn, month):
        asked.append(month)
        sums = real(txn, month)
        clock[0] = instant("2027-01-01T00:00:00+03:00")
        return sums

    monkeypatch.setattr(usage_store.Txn, "day_sums", then_january)
    read = ua.usage_writer_snapshot(root, limit_usd=20, month=True)
    money, facts = read["_usage_projection"], read["_month"]
    assert asked == ["2026-12"] and (money["period"], facts["key"]) == ("2026-12", "2026-12")
    assert (money["settled_usd"], facts["spent_usd"], money["remaining_known_usd"], facts["left_usd"]) == (2, 2, 18, 18)


def test_the_gates_count_the_month_while_one_rules_and_everything_otherwise(root, clock, monkeypatch):
    write_call(root, "october", "2026-10-03T10:00:00+00:00", 99)
    write_call(root, "december", "2026-12-08T10:00:00+00:00", 2)

    def pay(**fields):
        return ua.reserve_attempt(ua.AttemptRequest(**{"model": "m", "provider": "openai", "task_id": "t", "drive_root": root,
                                                       "root_task_id": "r", "reservation_usd": 0.01, **fields}))

    whole, snapshot = ua.usage_projection(root), ua.usage_writer_snapshot(root)
    assert whole["settled_usd"] == snapshot["_usage_projection"]["settled_usd"] == 101
    assert "period" not in whole and "period" not in snapshot["_usage_projection"]
    pay()

    set_month(root, 20)
    said, snapshot = ua.usage_projection(root), ua.usage_writer_snapshot(root)
    assert (said["settled_usd"], said["limit_usd"], said["remaining_known_usd"], said["period"]) == (2, 20, 18, "2026-12")
    assert (snapshot["_usage_projection"]["settled_usd"], snapshot["_usage_projection"]["period"]) == (2, "2026-12")
    assert snapshot["settled_usd"] == ua.usage_breakdown(root)["settled_usd"] == 101, "the breakdown stays all-time"
    pay()

    set_month(root, 2)
    with pytest.raises(ua.BudgetExceeded, match=r"\$2\.0+.*limit=\$2\.0+"):
        pay()
    ua.mark_dispatched(pay(provider="claudexor", model="plan", reservation_usd=None))  # what costs nothing goes on

    clock[0] = instant("2027-01-01T00:00:00+03:00")  # nothing ran and nothing was written: the month has turned
    said = ua.usage_projection(root)
    assert (said["settled_usd"], said["remaining_known_usd"], said["period"]) == (0, 2, "2027-01")
    ua.mark_dispatched(pay())
    with monkeypatch.context() as isolated:  # an isolated run counts all of its own ledger against its own cap
        isolated.setenv("OUROBOROS_REVIEW_RUN_CAP_USD", "200")
        said = ua.usage_projection(root)
        assert (said["settled_usd"], said["limit_usd"]) == (101, 200) and "period" not in said
    (root / "settings.json").unlink()
    settings_setup_contract._SAVED_LIMITS = settings_setup_contract._SavedLimits()
    assert ua.usage_projection(root)["settled_usd"] == 101


def test_a_late_price_corrects_the_day_and_month_that_admitted_the_call(root, clock):
    clock[0] = instant("2026-12-31T23:59:59+03:00")
    held = ua.reserve_attempt(ua.AttemptRequest(model="m", provider="openai", task_id="t", root_task_id="r", drive_root=root,
                                                reservation_usd=9, provider_receipt_binding={"id": "x"}))
    clock[0] += 2
    ua.mark_dispatched(held)
    ua.settle_attempt(held, {}, cost_usd=8, cost_final=False)
    assert spent(root) == {"2026-12|31": 8}
    clock[0] = instant("2027-01-03T12:00:00+03:00")
    fact = {"attempt_id": held.attempt_id, "provider": "openai", "binding": {"id": "x"}, "evidence_ref": "bill", "cost_usd": 3}
    assert ua.apply_provider_price_receipt(root, held.attempt_id, fact)["status"] == "applied"
    assert spent(root) == {"2026-12|31": 3}
    set_month(root, 20)
    with usage_store.read(root) as txn:
        assert txn.limit_bucket().rows == 0 and txn.month_bucket("2026-12").cash[0] == 3


def test_a_delegated_sessions_dollars_count_in_the_month_they_were_written_down(root, clock):
    """A session has no reservation: its one row comes at the end, and beside a subscription it can carry real cash."""
    def session(run, usd):
        ua.record_subscription_session(run, drive_root=root, route="claude-code", task_id="r", root_task_id="r", spend_usd=usd)

    set_month(root, 20)
    clock[0] = instant("2026-12-31T23:59:59+03:00")
    session("on the plan", None)
    session("on credits", 18.5)
    said = usage_days.month_facts(root)
    assert (said["spent_usd"], said["left_usd"], said["unpriced"]) == (18.5, 1.5, 0)
    clock[0] += 1
    session("next month", 3)
    assert spent(root) == {"2026-12|31": 18.5, "2027-01|01": 3}
    assert (usage_days.month_facts(root)["left_usd"], ua.usage_projection(root)["remaining_known_usd"]) == (17.0, 17.0)


def test_a_month_before_the_first_counted_one_is_read_from_the_calls(root, clock):
    """A clock set back by months names a month the days do not hold; its money is not nothing."""
    write_call(root, "october", "2026-10-03T10:00:00+00:00", 7)
    set_month(root, 20)
    clock[0] = instant("2026-10-15T10:00:00+03:00")
    write_call(root, "today", "2026-10-15T07:00:00+00:00", 4)
    with usage_store.read(root) as txn:
        assert txn.limit_bucket().cash[0] == 11
    said = usage_days.month_facts(root)
    assert (said["spent_usd"], said["left_usd"], said["counting"]) == (11.0, 9.0, False), "the page says what the gates count"


def _asks_for_the_limits_money(node):
    """``.summary()``, ``.totals()`` or ``.exceeds_limit(limit)`` of anything: no root and no group named."""
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and not node.keywords
            and (node.func.attr, len(node.args)) in {("summary", 0), ("totals", 0), ("exceeds_limit", 1)})


def test_only_readers_of_the_limit_ask_the_store_without_an_address():
    """Without an address the store answers with the month's money while a month rules. A new caller that wants all of it
    has to ask ``bucket("global")``; one that weighs a limit belongs in this list."""
    callers = {}
    for path in (path for folder in ("ouroboros", "supervisor", "scripts") for path in sorted((REPO / folder).rglob("*.py"))):
        source = path.read_text(encoding="utf-8")
        if not any(name in source for name in ("usage_store", "exceeds_limit")):
            continue  # its words of these names belong to something else than the ledger
        for function in ast.walk(parse(source)):
            if isinstance(function, ast.FunctionDef) and any(_asks_for_the_limits_money(node) for node in ast.walk(function)):
                callers.setdefault(path.relative_to(REPO).as_posix(), set()).add(function.name)
    assert callers == {
        "ouroboros/usage_accounting.py": {"reserve_attempt", "reserve", "_transition_once"},
        "ouroboros/live_usage.py": {"check_live_budget"},
        "ouroboros/consciousness_allowance.py": {"allowance_resume_decision"},
        "ouroboros/usage_admission.py": {"optional_paid_dispatch_allowed", "_review_wave_money", "_limit_may_be_reached",
                                         "_deciding_read", "_display_read"}}
