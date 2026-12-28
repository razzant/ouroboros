"""A counted filter in real engines (owner decision of 27.11.2026, #4374 item 4): its count is a small mark beside its
words that draws no box of its own, so it takes no inset. Each chip's words come first and its number after them, and
the chosen chip's words and number stand at equal insets from its two ends, in either writing direction. While the count
kept a padding the chosen chip's ink sat 13 px from its start and 17 px from its end (review of 02.12.2026). The
categories of Settings › Extensions › Browse show it here. A count not known is an empty mark that takes no room: Settings ›
Agents with its roster unread says All alone, its words at equal insets, under a card titled Agents (it said "All 0" and
"0 agents").

The real SPA over the fixture server of tests/test_subscription_setup_browser.py, without a title band. The sidebar is
read at 426 px, the width the owner's saved preferences hold in the frozen snapshot of 26.11.2026. The listing is
synthetic, forty skills cloned from web/tests/fixtures/skills_v4; the catalog is that fixture's. The strips' own layout:
web/ui.css `.filter-chip`, `.filter-count`; style.css `.skills-category-strip`. Right to left is an install in a
right-to-left language, whose every dictionary read keeps that direction, and each measure reads it.

Under a finger the wrapping strips (settings.css `.agents-filters`, style.css `.skills-category-strip`) give each chip the
touch minimum as its own height. A tap 21 px from a chip's middle toward the other line chooses that chip, never the one
across the line. In a short docked room under a finger, a skill found on Skills stays in reach above the keyboard."""
from __future__ import annotations

import copy
from urllib.parse import urlparse

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._phone_room_shared import VIEWPORT, shot
from tests._skills_page_harness import fixture
from tests.settings_browser_helpers import HOME, LANGUAGES, SETTINGS, install_language, open_settings, wait_language
from tests.test_agents_settings_browser import LOOK, RosterServer
from tests.test_design_system_gate_browser import rest
from tests.test_skills_sources_browser import _catalog, _sources

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

CHIPS = f"{SETTINGS} [data-browse-categories] .filter-chip"
ROWS = f"{SETTINGS} #skills-list .skills-installed-card"
AGENT_CHIPS = '#page-settings [data-settings-page="agents"] [data-agents-filter]'
SIDEBAR = 426
# Each chip's row, its words and number, the insets of its ink (the words' and the number's own text, not their boxes)
# from the end its words start at and the end its number closes, and whether its words come first in its writing
# direction, which it reports.
MEASURE = """(selector) => [...document.querySelectorAll(selector)].map((chip) => {
    const ink = (node) => { const range = document.createRange(); range.selectNodeContents(node); return range.getBoundingClientRect(); };
    const box = chip.getBoundingClientRect(), words = ink(chip.querySelector('.filter-chip-label'));
    const count = chip.querySelector('.filter-count'), number = ink(count);
    const direction = getComputedStyle(chip).direction, rtl = direction === 'rtl';
    return { words: chip.querySelector('.filter-chip-label').textContent, count: count.textContent, top: Math.round(box.top), direction,
        active: chip.classList.contains('active'), first: rtl ? words.left >= number.right - 0.5 : words.right <= number.left + 0.5,
        insets: rtl ? [box.right - words.right, number.left - box.left] : [words.left - box.left, box.right - number.right] };
})"""


@pytest.fixture(params=["chromium", "webkit"])
def ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return {**request.getfixturevalue("subscription_ui"), "engine": request.param}


def _skills():
    """Forty installed skills: each fixture row stands for ten."""
    rows = {row["name"]: row for row in fixture("extensions_v4.json")["skills"]}
    clone = lambda name, at, **extra: {**copy.deepcopy(rows[name]), "name": f"{name.replace('-', '').replace('_', '')}_{at}", **extra}
    return [skill for at in range(10) for skill in (
        clone("anime_studio", at),                       # an update waits
        clone("zoom_meeting", at, enabled=True),         # made here
        clone("zoom_meeting", 10 + at),                  # made here and off
        clone("minecraft-widget", at))]                  # the review found problems: it needs you


def route_configured_browse(page):
    """Use the same confirmed sources in the listing and catalog, as on an already configured installation."""
    sources = _sources()
    catalog = _catalog(sources)
    page.route(lambda url: urlparse(url).path == "/api/skill-sources", lambda route: route.fulfill(json=sources))
    page.route(lambda url: urlparse(url).path == "/api/skill-catalog", lambda route: route.fulfill(json=catalog))


def _extensions(ui, width, height, view, *, language=None, touch=False):
    """A page of Settings › Extensions at rest, `skills` with its forty rows or `browse` with its counted categories. With
    `language` the install is in that language throughout (settings_browser_helpers.install_language); with `touch` a finger
    is the pointer."""
    page = ui["new_page"](viewport={"width": width, "height": height}, **({"has_touch": True} if touch else {}))
    page.route("**/api/extensions", lambda route: route.fulfill(json={"skills": _skills(), "live": {}}))
    page.route("**/api/ui/preferences", lambda route: route.fulfill(
        json={"sidebar_width": SIDEBAR} if route.request.method == "GET" else {"ok": True}))
    route_configured_browse(page)
    if language:
        install_language(page, language)
    page.goto(ui["url"] + "/#settings")
    if language:
        wait_language(page, language)
    page.locator(HOME).wait_for(state="visible")
    open_settings(page, f"extensions/{view}")
    shown, count = (ROWS, 40) if view == "skills" else (CHIPS, 8)  # All, and the seven categories of the fixture that hold an entry
    page.wait_for_function("([selector, count]) => document.querySelectorAll(selector).length === count", arg=[shown, count])
    # The preferences read is independent of the listing. Wait for the saved column width to be applied;
    # MEASURE reads the resulting layout, with the rail and any viewport cap, not a 426 px sidebar box.
    page.wait_for_function("width => document.documentElement.style.getPropertyValue('--sidebar-width') === `${width}px`",
                           arg=SIDEBAR)
    # A mounted list in its first paint can still have opacity zero, even after counts and width are ready.
    rest(page)
    page.wait_for_function("""selector => {
        const first = document.querySelector(selector);
        const view = first?.closest('[data-settings-page]');
        if (!view || view.hasAttribute('data-settings-arrive') || getComputedStyle(first).visibility !== 'visible') {
            return false;
        }
        for (let node = first; node; node = node.parentElement) {
            if (Number(getComputedStyle(node).opacity) === 0) return false;
        }
        const {left, top, width, height} = first.getBoundingClientRect();
        return width > 0 && height > 0
            && first.contains(document.elementFromPoint(left + width / 2, top + height / 2));
    }""", arg=shown)
    return page


@pytest.mark.parametrize("width,height", [(1180, 820), (1230, 838)])
def test_the_chosen_counted_filter_stands_at_equal_insets_in_either_direction(ui, width, height):
    # Right to left the same chip mirrors: its words start at the right end, its number closes at the left one.
    for direction, language in (("ltr", None), ("rtl", LANGUAGES["rtl"])):
        page = _extensions(ui, width, height, "browse", language=language)
        chips = page.evaluate(MEASURE, CHIPS)
        assert chips[0]["count"] == "10" and chips[0]["active"] and all(chip["count"] for chip in chips), chips
        assert all(chip["direction"] == direction for chip in chips), (f"each chip reads {direction}", chips)
        assert all(chip["first"] for chip in chips), ("each chip's words come first, then its number", chips)
        chosen = chips[0]
        assert abs(chosen["insets"][0] - chosen["insets"][1]) <= 0.5, ("the chosen chip's words and number sit at equal insets", chosen)
        setup_browser.capture(page, f"filter-counts-{direction}-{ui['engine']}-{width}x{height}")
        page.close()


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
    setup_browser.capture(page, f"filter-counts-unread-agents-{ui['engine']}")


# A wrapped strip as a finger meets it: the first chip of its first two lines and, 21 px from the middle of each toward
# the other line (the gate's reach points, tests/test_design_system_gate_browser.py), the point a tap takes and the chip
# that stands there.
ACROSS = """(selector) => {
    const chips = [...document.querySelectorAll(selector)].filter((chip) => chip.getClientRects().length);
    const top = (chip) => Math.round(chip.getBoundingClientRect().top);
    const lines = [...new Set(chips.map(top))].sort((a, b) => a - b);
    const toward = (line, dy) => {
        const chip = chips.find((each) => top(each) === line), r = chip.getBoundingClientRect();
        const x = r.left + r.width / 2, y = r.top + r.height / 2 + dy, there = document.elementFromPoint(x, y)?.closest('.filter-chip');
        return { words: chip.querySelector('.filter-chip-label').textContent, x, y,
            there: there?.querySelector('.filter-chip-label')?.textContent ?? null,
            hit: there === chip, pressed: chip.getAttribute('aria-pressed') === 'true' };
    };
    return { coarse: matchMedia('(pointer: coarse)').matches, lines: lines.length,
        boxes: chips.map(chip => { const {width, height} = chip.getBoundingClientRect(); return [width, height]; }),
        ...(lines.length > 1 ? { above: toward(lines[1], -21), below: toward(lines[0], 21) } : {}) };
}"""


def _tap_across(page, selector, name):
    """A finger's tap 21 px above the first chip of the strip's second line, then 21 px below the first chip of its
    first line: each chooses the chip it was meant for."""
    from playwright.sync_api import expect

    page.locator(selector).first.scroll_into_view_if_needed()
    for side in ("above", "below"):
        rest(page)
        facts = page.evaluate(ACROSS, selector)
        assert facts["coarse"] and facts["lines"] > 1, ("a finger meets a strip that wraps", facts)
        if side == "above":
            setup_browser.capture(page, name)
        tap = facts[side]
        assert all(width >= 44 and height >= 44 for width, height in facts["boxes"]), ("a wrapped chip is 44 px itself", facts)
        assert tap["hit"] and not tap["pressed"], ("the tap meets the intended, unselected chip", facts)
        page.touchscreen.tap(tap["x"], tap["y"])
        expect(page.locator(f"{selector}[aria-pressed='true'] .filter-chip-label"),
               f"a tap {side} {tap['words']} chooses it: {facts}").to_have_text(tap["words"])


@pytest.mark.parametrize("strip", ["agents", "browse"])
def test_a_tap_just_past_a_filter_toward_the_next_line_chooses_that_filter(ui, strip):
    """On a phone (320×640) Agents' fourth filter, Unavailable, takes a line of its own once the engine's status counts
    it; in a small tablet's window (800×744, the list of Settings beside the page) Browse wraps its categories. The first tap chooses the second line's chip, so the second tap, under All, is seen to choose All again.
    Before the chip owned the full height, the tap under All could choose the chip below it (#4599)."""
    from playwright.sync_api import expect

    engine = ui["engine"]
    if strip == "agents":
        page = ui["new_page"](viewport={"width": 320, "height": 640}, has_touch=True)
        RosterServer(ui, LOOK).serve(page)
        page.goto(ui["url"] + "/#settings")
        level = open_settings(page, "agents")
        expect(level.locator('[data-agents-filter="all"] .filter-count')).to_have_text(str(len(LOOK)))
        expect(level.locator('[data-agents-filter="unavailable"] .filter-count')).to_be_visible()
        expect(page.locator(AGENT_CHIPS)).to_have_count(4)
        _tap_across(page, AGENT_CHIPS, f"filter-wrap-agents-{engine}-320x640")
        return
    page = _extensions(ui, 800, 744, "browse", touch=True)
    page.locator(f'{SETTINGS} .marketplace-card[data-item="ouroboros/weather"]').wait_for()
    _tap_across(page, CHIPS, f"filter-wrap-browse-{engine}-800x744")


def _in_reach(page, target):
    """Bring this part of a result into view as a finger's scroll would, and answer where a tap on it lands and what the room is."""
    return target.evaluate("""node => {
        const list = node.closest('.skills-scroll');
        const room = node.closest('#place-window');  // the window ends above the keyboard, with its air around it
        node.scrollIntoView({block: 'center', inline: 'nearest', behavior: 'instant'});
        const {left, width, top, height} = node.getBoundingClientRect();
        const x = left + width / 2, y = top + height / 2;
        node.addEventListener('click', () => {
            window.__tapRoomHeight = room.getBoundingClientRect().height;
        }, {capture: true, once: true});
        return {point: [x, y], hit: node.contains(document.elementFromPoint(x, y)),
            scrollY: window.scrollY, layoutHeight: innerHeight, visible: visualViewport.height,
            roomHeight: room.getBoundingClientRect().height,
            listHeight: list.clientHeight, overflow: getComputedStyle(list).overflowY};
    }""")


@pytest.mark.parametrize("visible,paired", [(215, False), (215, True), (150, False)], ids=["visual-215", "paired-215", "visual-150"])
def test_a_found_skill_stays_in_reach_above_the_keyboard(ui, visible, paired):
    """In a docked room under a finger a keyboard leaves a short band: 215 px of the visual viewport, both heights at 215 px,
    where the page sees no open keyboard at all (#4599), and 150 px. The results keep a touch row's room and their own
    scroller: a tap on a found skill opens its card there and a tap on Details opens them, without enlarging the room."""
    from playwright.sync_api import expect

    width, height = 874, 402

    def new_page(**options):
        page = ui["new_page"](is_mobile=True, **options)
        page.add_init_script(VIEWPORT)   # the visual viewport the page reads; only that signal is emulated
        return page

    page = _extensions({**ui, "new_page": new_page}, 1133, 744, "skills", touch=True)
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate("height => window.__viewport(height)", height)
    rest(page)
    search = page.locator("#skills-installed-search")
    search.focus()
    layout_height = visible if paired else height
    if paired:
        page.set_viewport_size({"width": width, "height": layout_height})
    page.evaluate("height => window.__viewport(height)", visible)

    band_ready = """([height, open]) => [document.documentElement, document.body]
        .every(node => node.classList.contains('keyboard-open') === open)
        && (!open || document.activeElement?.id === 'skills-installed-search')
        && getComputedStyle(document.documentElement).getPropertyValue('--vvh').trim() === `${height}px`"""
    page.wait_for_function(band_ready, arg=[visible, not paired])
    rest(page)
    facts = page.evaluate("""() => ({layout: document.documentElement.dataset.layout, pointer: document.documentElement.dataset.pointer,
        window: [innerWidth, innerHeight], sidebar: document.documentElement.style.getPropertyValue('--sidebar-width')})""")
    assert facts == {"layout": "docked", "pointer": "coarse", "window": [width, layout_height], "sidebar": f"{SIDEBAR}px"}, facts
    search.fill("zoom")
    expect(page.locator(f"{ROWS}:not([hidden])")).to_have_count(20)
    card = page.locator(f'{ROWS}[data-skill="zoommeeting_0"]')
    details = card.locator(".skills-details")
    for step, target, opened in (("row", card.locator(".skills-card-name"), lambda: expect(card).not_to_have_attribute("data-folded", "")),
                                 ("details", details.locator("summary"), lambda: expect(details).to_have_js_property("open", True))):
        if not paired:
            # A tap can blur the input. Keep the emulated keyboard open for the next one without relying on the brief
            # post-blur grace period; the paired case is a shorter window and needs no refocus.
            search.evaluate("input => input.focus({preventScroll: true})")
            page.wait_for_function(band_ready, arg=[visible, True])
        rest(page)
        found = _in_reach(page, target)
        x, y = found["point"]
        assert found["layoutHeight"] == layout_height and found["visible"] == visible and found["scrollY"] == 0, (step, found)
        assert visible * 0.8 < found["roomHeight"] < visible, ("the window uses the short height before the tap", step, found)
        assert found["overflow"] in {"auto", "scroll"} and found["listHeight"] >= 44, (step, found)
        assert 0 < x < width and 0 < y < visible and found["hit"], ("the found skill is in reach", step, found)
        page.touchscreen.tap(x, y)
        opened()
        tap_height = page.evaluate("() => window.__tapRoomHeight")
        assert tap_height == found["roomHeight"], ("the window still uses the short height at the tap", step, tap_height, found)
    shot(page, f"found-skill-reach-{ui['engine']}-{width}x{layout_height}-visible{visible}",
         {"x": 0, "y": 0, "width": width, "height": visible})
    page.close()
