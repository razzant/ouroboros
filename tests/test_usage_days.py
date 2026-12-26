"""The month's money as sums of local days beside the usage store's other summaries (``ouroboros/usage_days.py``)."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from ouroboros import usage_days, usage_store
from ouroboros._usage_rows import Bucket
from ouroboros.usage_ledger import UsageLockUnavailable
from tests._usage_store_testing import root as root

DAYS = {"zone": "Europe/Moscow", "since": "2026-11"}
NOW = dt.datetime.fromisoformat("2026-12-22T00:20:00+03:00").timestamp()


@pytest.fixture(autouse=True)
def clock_and_settings(root, monkeypatch):
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", root / "settings.json")
    monkeypatch.setattr(usage_days, "time", SimpleNamespace(time=lambda: NOW))
    monkeypatch.setattr("ouroboros.settings_setup_contract.time", SimpleNamespace(time=lambda: NOW))


def set_month(root, usd, zone="Europe/Moscow"):
    (root / "settings.json").write_text(json.dumps(
        {"OUROBOROS_MONTHLY_BUDGET_USD": usd, "OUROBOROS_BUDGET_TIMEZONE": zone}), encoding="utf-8")


def write_call(root, attempt_id, reserved, usd, **fields):
    row = {"kind": "attempt", "attempt_id": attempt_id, "task_id": "t", "root_task_id": "r", "model": "m",
           "provider": "openai", "category": "task", "source": "test", "reservation_upper_bound_usd": "1",
           "pricing_known": True, **fields}
    with usage_store.hold(root) as txn:
        for step in ({"state": "reserved"}, {"state": "dispatched"}, {"state": "settled", "cost_usd": usd, "cost_final": True}):
            txn.write({**row, **step, "ts": reserved}, txn.attempt(attempt_id))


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


def test_an_amount_nobody_can_know_yet_is_none_and_never_zero(root, monkeypatch):
    store_days(root, {}, counted=None)
    set_month(root, 20)
    unknown = dict.fromkeys(("spent_usd", "left_usd", "unpriced", "lasts_until"))
    said = facts(root)
    assert said["counting"] is True and said["limit_usd"] == 20.0 and {key: said[key] for key in unknown} == unknown

    def busy(*_args, **_kwargs):
        raise UsageLockUnavailable("busy", reason="contention")

    monkeypatch.setattr(usage_store, "read", busy)
    said = facts(root)
    assert said["counting"] is False and {key: said[key] for key in unknown} == unknown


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
