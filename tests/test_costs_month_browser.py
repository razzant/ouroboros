"""The limit for each month on Costs through a real server and its real ledger, from the field to the file and back.

The page's own tests answer for the server and the server's for the page; here the sums of days, the save, the state and
the card are one thing. The ledger is one an older version wrote, so the start counts its days: $99 of two months ago and
$2 of this month under a total budget of $200. The first sum is set in New York and raised in Tokyo.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from tests.test_costs_allowance_browser import _nav, _saving

pytest_plugins = ("tests.test_ui_smoke_playwright",)
pytestmark = [pytest.mark.ui_browser]

MONTH, ZONE = "OUROBOROS_MONTHLY_BUDGET_USD", "OUROBOROS_BUDGET_TIMEZONE"
FIELD, ROW = (f'[data-costs-view="breakdown"] {part}' for part in (f"#setting-{MONTH}", f'[data-setting-row="{MONTH}"]'))
HERE = "America/New_York"


def _first_of_this_month() -> dt.date:
    return dt.datetime.now(ZoneInfo(HERE)).date().replace(day=1)


def _older_ledger(data_dir: Path) -> None:
    from ouroboros import store, usage_days, usage_store

    (data_dir / "state").mkdir(exist_ok=True)
    usage_store.migrate_from_journal(data_dir)
    first = _first_of_this_month()
    with usage_store.hold(data_dir) as txn:
        for name, day, usd in (("long-ago", first - dt.timedelta(days=50), "99"), ("this-month", first + dt.timedelta(days=1), "2")):
            row = {"kind": "attempt", "attempt_id": name, "task_id": "t", "root_task_id": "r", "model": "openai/gpt-5.2",
                   "provider": "openai", "category": "task", "source": "test", "reservation_upper_bound_usd": "1",
                   "pricing_known": True, "ts": f"{day}T17:00:00+00:00"}
            for step in ({"state": "reserved"}, {"state": "dispatched"}, {"state": "settled", "cost_usd": usd, "cost_final": True}):
                txn.write({**row, **step}, txn.attempt(name))
        txn.set_meta(usage_days.DAYS_META, None)  # an older version keeps no word of days
        txn.conn.execute("DELETE FROM summaries WHERE scope=?", (usage_days.DAY_SCOPE,))
    usage_store.forget(data_dir)
    store.close_connections_under(data_dir)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("direct_server_with_data", [_older_ledger], indirect=True, ids=["older-ledger"])
def test_the_limit_for_each_month_goes_from_the_page_to_the_ledger_and_back(direct_server_with_data, engine):
    from playwright.sync_api import expect, sync_playwright

    from ouroboros.usage_days import machine_zone
    from tests.ui_console_errors import PageErrors

    url, data_dir = direct_server_with_data["url"], direct_server_with_data["data_dir"]
    first = _first_of_this_month()
    turns = f"Starts over on {(first + dt.timedelta(days=32)).replace(day=1):%B} 1 ({HERE})."

    def stored():
        saved = json.loads((data_dir / "settings.json").read_text(encoding="utf-8"))
        return {key: saved[key] for key in (MONTH, ZONE) if key in saved}

    def opened(browser, zone):
        page = browser.new_context(viewport={"width": 1440, "height": 1000}, locale="en-US", timezone_id=zone).new_page()
        page.errors = PageErrors(page, engine)
        page.goto(url + "/", wait_until="domcontentloaded")
        page.wait_for_selector("#page-chat", timeout=60_000)
        _nav(page, "dashboard")
        page.click('[data-dashboard-tab="costs"]')
        return page

    def card(page, title, spent, left, when=""):
        """The first card: whose money it is, what is spent of it and what is left, by the page's next state read at the latest."""
        for node, words in (("costs-meter-total", title), ("cost-spent", spent), ("cost-left", left)):
            expect(page.locator(f"#{node}")).to_have_text(words, timeout=60_000)
        assert page.inner_text("#cost-when").replace("\u00a0", " ").endswith(when)

    def breakdown(page):
        """While a month rules the page opens on it; the sum's row and the all-time facts stand a level further."""
        page.locator('[data-costs-view="month"] >> text=Full breakdown').click(timeout=60_000)
        expect(page.locator(FIELD)).to_be_visible()

    def typed(page, text):
        with _saving(page):
            page.fill(FIELD, text)
            page.press(FIELD, "Enter")

    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            near = opened(browser, machine_zone())  # the start has counted, by the midnights of the server's own zone
            expect(near.locator(f"{FIELD}-meta")).to_contain_text(f"$2 spent since {first:%B} 1", timeout=120_000)
            near.context.close()
            page = opened(browser, HERE)  # a first sum from here would count from another midnight, so no amount is offered
            card(page, "Total budget", "$101", "$99 left")
            assert "spent since" not in page.inner_text(f"{FIELD}-meta")
            typed(page, "20")
            breakdown(page)
            card(page, "This month", "$2", "$18 left", turns)
            assert stored() == {MONTH: 20, ZONE: HERE}

            other = opened(browser, "Asia/Tokyo")  # a raise from another country moves no midnight
            breakdown(other)
            card(other, "This month", "$2", "$18 left", turns)
            typed(other, "30")
            card(other, "This month", "$2", "$28 left", turns)
            card(page, "This month", "$2", "$28 left", turns)  # the first page follows by its own reading of the state
            page.locator(FIELD).blur()  # while the cursor stood in the field its text was left alone
            expect(page.locator(FIELD)).to_have_value("30", timeout=60_000)
            assert stored() == {MONTH: 30, ZONE: HERE}

            typed(page, "1")
            card(page, "This month", "$2", "Limit reached: new paid work is refused", turns)
            page.click(".place-window .place-close")
            expect(page.locator("#chat-budget-text")).to_have_text("$2 of $1", timeout=60_000)
            _nav(page, "dashboard")
            page.click('[data-dashboard-tab="costs"]')
            breakdown(page)
            with _saving(page):
                page.click(f"{ROW} [data-setting-no-limit]")  # "Remove the monthly limit", its own act
            card(page, "Total budget", "$101", "$99 left")
            assert stored() == {MONTH: "unlimited"}
            with _saving(page):
                page.click(f"{ROW} [data-setting-undo]")
            card(page, "This month", "$2", "Limit reached: new paid work is refused", turns)
            assert stored() == {MONTH: 1, ZONE: HERE}
            assert page.errors.unexpected() == other.errors.unexpected() == [], (page.errors.report(), other.errors.report())
        finally:
            browser.close()
