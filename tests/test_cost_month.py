"""Costs as a calendar (``ouroboros/gateway/cost_month.py``): a month by its stored day sums, a day by its works."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros import usage_days, usage_store
from ouroboros.gateway import cost_month
from ouroboros.gateway.cost_breakdown import make_cost_breakdown_endpoint
from tests._usage_store_testing import root as root
from tests.test_cost_period import _ask
from tests.test_usage_days import clock as clock, forget_days, late_price, set_month, write_call

EIGHTH = "2026-12-08T10:00:00+03:00"


@pytest.fixture(autouse=True)
def same_clock(clock, monkeypatch):
    monkeypatch.setattr(cost_month, "time", SimpleNamespace(time=lambda: clock[0]))


def ask(root, **query):
    answer = asyncio.run(make_cost_breakdown_endpoint(root)(_ask(**query)))
    assert answer.status_code == 200
    (key, view), = json.loads(answer.body).items()
    assert key == f"cost_{query['view']}"
    return view


def cell(root, day):
    return next(row for row in ask(root, view="month", month=day[:7])["days"] if row["day"] == day)


def rows_of(view):
    return [*view["works"], *(view[key] for key in ("consciousness", "outside", "more") if view[key])]


def write_open(root, attempt_id, reserved, bound, **fields):
    """A call that was sent and has no outcome yet."""
    row = {"kind": "attempt", "attempt_id": attempt_id, "task_id": "t", "root_task_id": "r", "model": "m", "provider": "openai",
           "category": "task", "source": "test", "reservation_upper_bound_usd": bound, "pricing_known": True, "ts": reserved, **fields}
    with usage_store.hold(root) as txn:
        for state in ("reserved", "dispatched"):
            txn.write({**row, "state": state}, txn.attempt(attempt_id))


def test_a_month_is_its_days_and_reads_no_call(root, monkeypatch):
    set_month(root, 40000)
    write_call(root, "november", "2026-11-30T20:59:59+00:00", "7")  # the last second of November in Moscow
    write_call(root, "first", "2026-11-30T21:00:00+00:00", "950.25")
    write_call(root, "eighth", EIGHTH, "3530")
    write_call(root, "eighth-too", EIGHTH, "0.5", final=False)
    write_call(root, "today", "2026-12-21T21:05:00+00:00", "12")
    write_open(root, "running", "2026-12-21T21:06:00+00:00", "3")
    write_call(root, "october", "2026-10-02T10:00:00+00:00", "66")
    for name in ("_capture_calls", "calls_by_work"):
        monkeypatch.setattr(usage_days, name, lambda *_a, **_k: pytest.fail("the month read calls"))

    view = ask(root, view="month")
    assert (view["month"], view["today"], view["no_days"]) == ("2026-12", "2026-12-22", None)
    assert view["now"] == usage_days.month_facts(root) and view["now"]["zone"] == "Europe/Moscow"
    assert [row["day"] for row in view["days"]] == [f"2026-12-{day:02d}" for day in range(1, 23)]
    assert {row["day"][-2:]: row["spent_usd"] for row in view["days"] if row["spent_usd"]} == {"01": 950.25, "08": 3530.5, "22": 12.0}
    assert view["spent_usd"] == view["now"]["spent_usd"] == sum(row["spent_usd"] for row in view["days"]) == 4492.75
    assert view["days"][1] == {"day": "2026-12-02", "spent_usd": 0.0, "unpriced": 0, "pending_usd": 0.0}
    assert [row["day"] for row in view["days"] if row["pending_usd"]] == ["2026-12-22"] and view["days"][-1]["pending_usd"] == 3.0
    assert view["earlier_usd"] == 66.0

    past = ask(root, view="month", month="2026-11")
    assert len(past["days"]) == 30 and past["days"][-1]["spent_usd"] == past["spent_usd"] == 7.0
    assert past["now"] == view["now"], "the running month's facts stand beside any month asked for"
    before = ask(root, view="month", month="2026-10")
    assert (before["days"], before["spent_usd"], before["unpriced"]) == (None, None, None)
    assert (before["no_days"], before["earlier_usd"]) == ("before_count", 66.0)
    assert ask(root, view="month", month="2027-01")["days"] == []


def test_a_day_whose_only_calls_have_no_price_is_unknown_and_never_free(root):
    write_call(root, "unpriced", EIGHTH, None)
    write_call(root, "plan", "2026-12-09T10:00:00+03:00", None, provider="claudexor")
    assert cell(root, "2026-12-08") == {"day": "2026-12-08", "spent_usd": None, "unpriced": 1, "pending_usd": 1.0}
    assert cell(root, "2026-12-09")["unpriced"] == 0, "a subscription's call is no missing price"
    view = ask(root, view="day", day="2026-12-08")
    assert (view["spent_usd"], view["unpriced"], view["pending_usd"]) == (None, 1, 1.0)
    assert [(row["task_id"], row["spent_usd"], row["unpriced"]) for row in view["works"]] == [("r", None, 1)]
    plan = ask(root, view="day", day="2026-12-09")
    assert plan["spent_usd"] == 0.0 and rows_of(plan) == [], "no paid work ran that day"


@pytest.mark.parametrize("runs", [True, False])
def test_without_a_count_the_days_are_unknown_and_the_reason_is_said(root, monkeypatch, runs):
    write_call(root, "a", EIGHTH, "5")
    forget_days(root)
    monkeypatch.setattr(usage_days, "_AT_WORK", [None] if runs else [])
    view = ask(root, view="month")
    assert (view["days"], view["spent_usd"], view["earlier_usd"]) == (None, None, None)
    assert (view["no_days"], view["now"]["counting"]) == ("counting" if runs else "not_counted", runs)
    assert ask(root, view="day", day="2026-12-08") == {"available": False, "day": "2026-12-08", "error_code": "not_counted"}


def install_works(root):
    """A day of every kind of payer; returns nothing the ledger does not know."""
    from ouroboros import projects_registry as pr, store, store_import

    alpha, gone = (pr.create_project(root, name)["chat_id"] for name in ("alpha", "gone"))
    store_import.ensure_current_store(root, with_children=False)
    with store.open_store(root, write=True) as txn:
        for task, chat, names in (
                ("big", alpha, {"title": "Compare the two engines"}), ("again", alpha, {"title": "Continue: Compare the two engines"}),
                ("main", 1, {"suggested_name": "Write the letter"}), ("lost", gone, {"title": "Work of a deleted project"}),
                ("guest", 2**40 + 273, {"text": "a stranger's own words", "_presence_turn": True})):
            txn.store_task({"task_id": task, "chat_id": chat, "status": "completed", "root_task_id": task, "delegation_role": "root", **names})
    pr.begin_project_deletion(root, "gone")
    write_call(root, "big-own", EIGHTH, "10", task_id="big", root_task_id="big")
    write_call(root, "big-helper", EIGHTH, "20.000001", task_id="helper", root_task_id="big")
    write_call(root, "big-again", EIGHTH, "30", task_id="again", root_task_id="again", billing_group_id="big")
    write_call(root, "main", EIGHTH, "40", task_id="main", root_task_id="main", final=False)
    write_call(root, "lost", EIGHTH, "35", task_id="lost", root_task_id="lost")
    write_call(root, "guest", EIGHTH, "25", task_id="guest", root_task_id="guest")
    write_call(root, "small", EIGHTH, "2", task_id="small", root_task_id="small")
    write_call(root, "nameless-price", EIGHTH, None, task_id="tiny", root_task_id="tiny")
    write_call(root, "plan", EIGHTH, None, task_id="planned", root_task_id="planned", provider="claudexor")
    write_call(root, "wake", EIGHTH, "50", task_id="wake", root_task_id="wake", category="consciousness")
    write_call(root, "started", EIGHTH, "5", task_id="begun", root_task_id="begun", category="consciousness_task")
    write_call(root, "nobody", EIGHTH, "0.4", task_id=None, root_task_id=None)
    write_call(root, "eve", "2026-12-07T23:59:59+03:00", "1000", task_id="big", root_task_id="big")
    write_call(root, "next", "2026-12-09T00:00:00+03:00", "2000", task_id="big", root_task_id="big")
    return alpha


def test_a_day_lists_its_largest_works_and_adds_up_to_its_cell(root):
    alpha = install_works(root)
    view = ask(root, view="day", day="2026-12-08")
    assert view["works"] == [
        {"task_id": "big", "name": "Compare the two engines", "chat_id": alpha, "spent_usd": 60.000001, "unpriced": 0},
        {"task_id": "main", "name": "Write the letter", "chat_id": 1, "spent_usd": 40.0, "unpriced": 0},
        {"task_id": "lost", "name": "Work of a deleted project", "chat_id": None, "spent_usd": 35.0, "unpriced": 0},
        {"task_id": "guest", "name": None, "chat_id": None, "spent_usd": 25.0, "unpriced": 0}]
    assert view["consciousness"] == {"spent_usd": 55.0, "unpriced": 0}
    assert view["outside"] == {"spent_usd": 0.4, "unpriced": 0}
    assert view["more"] == {"works": 2, "spent_usd": 2.0, "unpriced": 1}

    late_price(root, "main", "41.5")  # the provider's own price arrives days later
    for day in ("2026-12-07", "2026-12-08", "2026-12-09"):
        view, stored = ask(root, view="day", day=day), cell(root, day)
        assert {key: view[key] for key in stored} == stored
        assert sum(row["spent_usd"] or 0 for row in rows_of(view)) == pytest.approx(stored["spent_usd"], abs=5e-6)
        assert sum(row["unpriced"] for row in rows_of(view)) == stored["unpriced"]
    assert cell(root, "2026-12-08")["spent_usd"] == pytest.approx(218.900001)


def test_a_day_is_read_from_its_own_place_until_its_calls_have_ended(root, monkeypatch):
    monkeypatch.setattr(cost_month, "_CHUNK_ROWS", 2)
    for number in range(40):
        write_call(root, f"c{number:02d}", f"2026-12-{number // 4 + 1:02d}T10:0{number % 4}:00+03:00", "1")
    # An import stands by the last record of a call, long after its start: the day's own sum says one is still to come.
    with usage_store.hold(root) as txn:
        txn.conn.execute("UPDATE attempts SET rowid=1000, ts_last_epoch=(SELECT MAX(ts_last_epoch) FROM attempts) WHERE attempt_id='c12'")
    reads, take = [], usage_days.DayReads.work_calls
    monkeypatch.setattr(usage_days.DayReads, "work_calls", lambda txn, first, end: reads.append(first) or take(txn, first, end))
    assert ask(root, view="day", day="2026-12-05")["spent_usd"] == 4.0
    assert len(reads) <= 4, "a day in the middle does not read on to today"
    assert ask(root, view="day", day="2026-12-04")["spent_usd"] == cell(root, "2026-12-04")["spent_usd"] == 4.0


def test_names_that_cannot_be_read_leave_the_money(root, monkeypatch):
    from ouroboros import task_results

    write_call(root, "a", EIGHTH, "5")
    monkeypatch.setattr(task_results, "load_task_results", lambda *_: 1 / 0)
    assert ask(root, view="day", day="2026-12-08")["works"] == [
        {"task_id": "r", "name": None, "chat_id": None, "spent_usd": 5.0, "unpriced": 0}]


@pytest.mark.parametrize(("query", "code"), [
    ({"view": "month", "month": "2026-13"}, "unknown_month"), ({"view": "month", "month": "2026-12-01"}, "unknown_month"),
    ({"view": "day", "day": "2026-11-31"}, "unknown_day"), ({"view": "day"}, "unknown_day"),
    ({"view": "day", "day": "20261208"}, "unknown_day"), ({"view": "day", "day": "2026-10-31"}, "not_counted")])
def test_a_date_the_calendar_does_not_have_is_refused(root, query, code):
    write_call(root, "a", EIGHTH, "5")
    asked = query.get(query["view"], "")
    assert ask(root, **query) == {"available": False, query["view"]: asked, "error_code": code}


def test_a_month_does_not_wait_for_a_day_that_is_being_read(root, monkeypatch):
    write_call(root, "a", EIGHTH, "5")
    entered, leave = threading.Event(), threading.Event()
    monkeypatch.setattr(cost_month, "cost_day", lambda *_: (entered.set(), leave.wait(20), {"available": False})[2])
    endpoint = make_cost_breakdown_endpoint(root)

    async def both():
        day = asyncio.create_task(endpoint(_ask(view="day", day="2026-12-08")))
        assert await asyncio.to_thread(entered.wait, 20)
        month = await asyncio.wait_for(endpoint(_ask(view="month")), 10)
        assert not day.done()
        leave.set()
        await day
        return json.loads(month.body)

    assert asyncio.run(both())["cost_month"]["spent_usd"] == 5.0
