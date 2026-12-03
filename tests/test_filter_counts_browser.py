"""A counted filter in real engines (owner decision of 27.11.2026, #4374 item 4): its count is a small mark beside its
words that draws no box of its own, so it takes no inset. Each chip's words come first and its number after them, and
the chosen chip's words and number stand at equal insets from its two ends, in either writing direction; the five
filters of Extensions › Skills stand on one row in the owner's
window (1230×838, the sidebar at the width the owner keeps) with two-digit counts. While the count kept a padding the
chosen chip's ink sat 13 px from its start and 17 px from its end, and the fifth filter went to a second row (review of
02.12.2026). A count not known is an empty mark that takes no room: Settings › Agents with its roster unread says All
alone, its words at equal insets, under a card titled Agents (it said "All 0" and "0 agents").

The real SPA over the fixture server of tests/test_subscription_setup_browser.py, without a title band. The sidebar is
read at 426 px, the width the owner's saved preferences hold in the frozen snapshot of 26.11.2026: the Installed strip
is then 484 px wide at 1230×838 and 434 px at 1180×820. The listing is synthetic, forty skills cloned from
web/tests/fixtures/skills_v4: All 40, Needs you 30, Updates 10, Off 20, Made here 30. The strips' own layout: web/ui.css
`.filter-chip`, `.filter-count`; style.css `.skills-filter-strip`."""
from __future__ import annotations

import copy

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._skills_page_harness import fixture
from tests.settings_browser_helpers import EXTENSIONS, HOME, open_settings

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

CHIPS = f"{EXTENSIONS} #skills-installed-filters .filter-chip"
SIDEBAR = 426
# Each chip's row, its words and number, the insets of its ink (the words' and the number's own text, not their boxes)
# from the end its words start at and the end its number closes, and whether its words come first in the writing
# direction.
MEASURE = """(selector) => [...document.querySelectorAll(selector)].map((chip) => {
    const ink = (node) => { const range = document.createRange(); range.selectNodeContents(node); return range.getBoundingClientRect(); };
    const box = chip.getBoundingClientRect(), words = ink(chip.querySelector('.filter-chip-label'));
    const count = chip.querySelector('.filter-count'), number = ink(count);
    const rtl = getComputedStyle(chip).direction === 'rtl';
    return { words: chip.querySelector('.filter-chip-label').textContent, count: count.textContent, top: Math.round(box.top),
        active: chip.classList.contains('active'), first: rtl ? words.left >= number.right - 0.5 : words.right <= number.left + 0.5,
        insets: rtl ? [box.right - words.right, number.left - box.left] : [words.left - box.left, box.right - number.right] };
})"""


@pytest.fixture(params=["chromium", "webkit"])
def ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return request.getfixturevalue("subscription_ui")


def _skills():
    """Forty installed skills: each fixture row stands for ten, so every Installed filter counts in two digits."""
    rows = {row["name"]: row for row in fixture("extensions_v4.json")["skills"]}
    clone = lambda name, at, **extra: {**copy.deepcopy(rows[name]), "name": f"{name.replace('-', '').replace('_', '')}_{at}", **extra}
    return [skill for at in range(10) for skill in (
        clone("anime_studio", at),                       # an update waits
        clone("zoom_meeting", at, enabled=True),         # made here
        clone("zoom_meeting", 10 + at),                  # made here and off
        clone("minecraft-widget", at))]                  # the review found problems: it needs you


def _installed(ui, width, height):
    """Extensions › Skills through Settings' door, its five filters counted; answers the page and their measures."""
    page = ui["new_page"](viewport={"width": width, "height": height})
    page.route("**/api/extensions", lambda route: route.fulfill(json={"skills": _skills(), "live": {}}))
    page.route("**/api/ui/preferences", lambda route: route.fulfill(
        json={"sidebar_width": SIDEBAR} if route.request.method == "GET" else {"ok": True}))
    page.goto(ui["url"] + "/#settings")
    page.locator(HOME).wait_for(state="visible")
    page.locator(f'{HOME} [data-settings-open="page:skills"]').click()
    page.locator(f'{EXTENSIONS} [data-extensions-open="installed"][aria-current="page"]').wait_for()
    page.wait_for_function("(s) => [...document.querySelectorAll(s)].filter((c) => c.querySelector('.filter-count')?.textContent).length === 5",
                           arg=CHIPS)
    chips = page.evaluate(MEASURE, CHIPS)
    assert [(chip["words"], chip["count"]) for chip in chips] == [
        ("All", "40"), ("Needs you", "30"), ("Updates", "10"), ("Off", "20"), ("Made here", "30")], chips
    assert all(chip["first"] for chip in chips), ("each chip's words come first, then its number", chips)
    return page, chips


@pytest.mark.parametrize("width,height", [(1180, 820), (1230, 838)])
def test_the_chosen_counted_filter_stands_at_equal_insets_in_either_direction(ui, width, height):
    page, chips = _installed(ui, width, height)
    chosen = next(chip for chip in chips if chip["active"])
    assert abs(chosen["insets"][0] - chosen["insets"][1]) <= 0.5, ("the chosen chip's words and number sit at equal insets", chosen)
    # Right to left the same chip mirrors: its words start at the right end, its number closes at the left one.
    page.evaluate("() => { document.documentElement.dir = 'rtl'; }")
    chips = page.evaluate(MEASURE, CHIPS)
    assert all(chip["first"] for chip in chips), ("right to left the words come first too, at the right", chips)
    chosen = next(chip for chip in chips if chip["active"])
    assert abs(chosen["insets"][0] - chosen["insets"][1]) <= 0.5, ("equal insets right to left too", chosen)
    setup_browser.capture(page, f"filter-counts-rtl-{width}x{height}")


def test_the_five_skills_filters_stand_on_one_row_in_the_owners_window(ui):
    page, chips = _installed(ui, 1230, 838)
    assert len({chip["top"] for chip in chips}) == 1, ("the five filters stand on one row", chips)
    setup_browser.capture(page, "filter-counts-1230x838")


# The All chip of an Agents card: its words, its count and the card's title; whether the count is drawn; the insets of the
# words' ink from the chip's two ends.
UNREAD = """(chip) => { const range = document.createRange(); range.selectNodeContents(chip.querySelector('.filter-chip-label'));
    const box = chip.getBoundingClientRect(), words = range.getBoundingClientRect(), count = chip.querySelector('.filter-count');
    return { said: [chip.querySelector('.filter-chip-label').textContent, count.textContent,
            chip.closest('.settings-card').querySelector('.agents-card-title').textContent.trim()],
        shown: getComputedStyle(count).display, chosen: chip.classList.contains('active'),
        insets: [words.left - box.left, box.right - words.right] }; }"""


def test_an_unread_roster_counts_nothing_and_its_one_filter_stands_even(ui):
    page = ui["new_page"](viewport={"width": 1230, "height": 838})
    page.route("**/api/settings", lambda route: route.fulfill(status=500, json={"error": "unreadable"})
               if route.request.method == "GET" else route.fallback())
    page.goto(ui["url"] + "/#settings")
    chip = open_settings(page, "agents").locator('[data-agents-filter="all"]')
    chip.wait_for()
    facts = chip.evaluate(UNREAD)
    assert facts["said"] == ["All", "", "Agents"] and facts["chosen"], ("nothing read is nothing counted", facts)
    assert facts["shown"] == "none", ("the empty count takes no room", facts)
    assert abs(facts["insets"][0] - facts["insets"][1]) <= 0.5, ("the chosen chip's words stand at equal insets", facts)
    setup_browser.capture(page, "filter-counts-unread-agents")
