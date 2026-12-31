"""The ways to Costs' two levels through the real app: the head's budget, the lists, the search, an old link and Back.

A monthly limit is set where the page of one level has it; from then on Costs opens on the month and Full breakdown lies
over it, under the Dashboard and under Settings, on a desk and on a phone. A row asked for is in view with the focus on it.
"""
from __future__ import annotations

import pytest

from tests.test_costs_allowance_browser import _nav, _saving

pytest_plugins = ("tests.test_ui_smoke_playwright",)
pytestmark = [pytest.mark.ui_browser]

MONTH, TOTAL = "OUROBOROS_MONTHLY_BUDGET_USD", "TOTAL_BUDGET"
BREAKDOWN, FIRST = '[data-costs-view="breakdown"]', '[data-costs-view="month"]'


def _on(page, level: str, back: str = "") -> None:
    """The level on screen, what the band's Back says (nothing where there is none) and that the band names the level."""
    from playwright.sync_api import expect

    shown, away = (BREAKDOWN, FIRST) if level == "breakdown" else (FIRST, BREAKDOWN)
    expect(page.locator(shown)).to_be_visible(timeout=30_000)
    expect(page.locator(away)).to_be_hidden()
    button = page.locator(".page.active [data-shell-back]:visible")
    if not back:
        expect(button).to_have_count(0)
        return
    expect(button).to_have_attribute("aria-label", back)
    if level == "breakdown":
        name = page.locator(".page.active .app-page-lead-title:visible")
        expect(name).to_have_text("Full breakdown")
        assert name.bounding_box()["width"] > 60, "the level says its name beside its Back"


def _at_row(page, row: str) -> None:
    """The row of Full breakdown stands inside its scroller and its control holds the focus."""
    page.wait_for_function("""([view, id]) => { const row = document.querySelector(`${view} [data-setting-row="${id}"]`);
        if (!row?.contains(document.activeElement)) return false;
        const box = row.getBoundingClientRect(), port = row.closest('.dashboard-body').getBoundingClientRect();
        return box.height > 0 && box.top >= port.top && box.bottom <= port.bottom; }""", arg=[BREAKDOWN, row], timeout=30_000)


def _fits(page) -> None:
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "the page scrolls sideways"


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_every_way_to_costs_lands_on_its_level_and_back_peels_one_at_a_time(direct_server, engine):
    from playwright.sync_api import expect, sync_playwright

    from tests.ui_console_errors import PageErrors

    url = direct_server

    def opened(browser, width, height):
        page = browser.new_context(viewport={"width": width, "height": height}, locale="en-US", has_touch=width < 720).new_page()
        page.errors = PageErrors(page, engine)
        page.goto(url + "/", wait_until="domcontentloaded")
        page.wait_for_selector("#page-chat", timeout=60_000)
        return page

    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            page = opened(browser, 1440, 900)
            page.click("#chat-budget-pill")
            _on(page, "breakdown")  # no monthly limit: today's page is the page, with no level over it
            with _saving(page):
                page.fill(f"{BREAKDOWN} #setting-{MONTH}", "20")
                page.press(f"{BREAKDOWN} #setting-{MONTH}", "Enter")
            _on(page, "month")
            page.keyboard.press("Escape")
            expect(page.locator(".place-window")).to_have_count(2)
            expect(page.locator("#page-dashboard")).to_be_hidden(timeout=30_000)

            page.click("#chat-budget-pill")  # the head's budget
            _on(page, "month")
            page.locator(f"{FIRST} >> text=Full breakdown").click()
            _on(page, "breakdown", "Back to Costs")
            _fits(page)
            page.keyboard.press("Escape")
            _on(page, "month")
            assert page.locator(f"{FIRST} >> text=Full breakdown").evaluate("(node) => node.closest('button') === document.activeElement")
            # An old link that names a row: the door of a place's sheet.
            page.evaluate("row => window.dispatchEvent(new CustomEvent('ouro:open-dashboard', { detail: { tab: 'costs', row } }))", TOTAL)
            _on(page, "breakdown", "Back to Costs")
            _at_row(page, TOTAL)
            page.click('[data-dashboard-tab="costs"]')
            _on(page, "month")

            # Settings: the row of its list, and every row of Costs its search finds.
            page.keyboard.press("Escape")
            _nav(page, "settings")
            row = page.locator('[data-settings-open="costs"]')
            expect(row.locator("[data-settings-answer]")).to_contain_text("$20 left of $20", timeout=30_000)
            for words, found in (("Total budget", TOTAL), ("Max rounds", "OUROBOROS_MAX_ROUNDS"), ("Monthly limit", MONTH)):
                page.fill("#settings-search", words)
                page.click(f'[data-settings-result="{found}"]')
                _on(page, "breakdown", "Back to Costs")
                _at_row(page, found)
            page.fill("#settings-search", "")
            page.locator('.page.active [data-shell-back]:visible').click()
            _on(page, "month")
            assert page.errors.unexpected() == [], page.errors.report()
            page.context.close()

            phone = opened(browser, 390, 844)
            for place, door in (("dashboard", '[data-dashboard-tab="costs"]'), ("settings", '[data-settings-open="costs"]')):
                _nav(phone, place)
                phone.click(door)
                _on(phone, "month", "Back to Dashboard" if place == "dashboard" else "Back to Settings")
                phone.locator(f"{FIRST} >> text=Full breakdown").click()
                _on(phone, "breakdown", "Back to Costs")
                _fits(phone)
                back = phone.locator('.page.active [data-shell-back]:visible')
                back.click()
                _on(phone, "month", "Back to Dashboard" if place == "dashboard" else "Back to Settings")
                back.click()
                expect(phone.locator(door)).to_be_visible(timeout=30_000)
                expect(back).to_have_count(0)
                phone.keyboard.press("Escape")
            assert phone.errors.unexpected() == [], phone.errors.report()
        finally:
            browser.close()
