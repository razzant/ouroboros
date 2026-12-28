"""A counted filter in real engines (owner decision of 27.11.2026, #4374 item 4): its count is a small mark beside its
words that draws no box of its own, so it takes no inset. Each chip's words come first and its number after them, and
the chosen chip's words and number stand at equal insets from its two ends, in either writing direction; the five
filters of Settings › Extensions › Skills stand on one row in the owner's
window (1230×838, the sidebar at the width the owner keeps) with two-digit counts. While the count kept a padding the
chosen chip's ink sat 13 px from its start and 17 px from its end, and the fifth filter went to a second row (review of
02.12.2026). A count not known is an empty mark that takes no room: Settings › Agents with its roster unread says All
alone, its words at equal insets, under a card titled Agents (it said "All 0" and "0 agents").

The real SPA over the fixture server of tests/test_subscription_setup_browser.py, without a title band. The sidebar is
read at 426 px, the width the owner's saved preferences hold in the frozen snapshot of 26.11.2026: the Installed strip
is then 484 px wide at 1230×838 and 434 px at 1180×820. The listing is synthetic, forty skills cloned from
web/tests/fixtures/skills_v4: All 40, Needs you 30, Updates 10, Off 20, Made here 30. The strips' own layout: web/ui.css
`.filter-chip`, `.filter-count`; style.css `.skills-filter-strip`. Right to left is an install in a right-to-left
language, whose every dictionary read keeps that direction, and each measure reads it.

Under a finger the wrapping strips (settings.css `.agents-filters`, style.css `.skills-filter-strip`,
`.skills-category-strip`) give each chip the touch minimum as its own height. A tap 21 px from a chip's middle
toward the other line chooses that chip, never the one across the line. With the soft keyboard up in a docked room under
a finger, Installed's strip scrolls sideways instead of wrapping. In a short room, the search and filters can scroll
up together, even when both viewport heights shrink and the docked room does not see an open keyboard."""
from __future__ import annotations

import copy
from urllib.parse import urlparse

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._phone_room_shared import VIEWPORT, shot
from tests._skills_page_harness import fixture
from tests.settings_browser_helpers import HOME, LANGUAGES, SETTINGS, install_language, open_settings, wait_language
from tests.settings_section_helpers import extensions_door
from tests.test_agents_settings_browser import LOOK, RosterServer
from tests.test_design_system_gate_browser import rest
from tests.test_phone_keyboard_recovery_browser import touch_drag
from tests.test_skills_sources_browser import _catalog, _sources

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

CHIPS = f"{SETTINGS} #skills-installed-filters .filter-chip"
INSTALLED_STRIP = "#skills-installed-filters"
INSTALLED_CHROME = '.skills-search-chrome[data-chrome-pane="installed"]'
BROWSE_CHIPS = f"{SETTINGS} [data-browse-categories] .filter-chip"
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
    """Forty installed skills: each fixture row stands for ten, so every Installed filter counts in two digits."""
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


def _installed(ui, width, height, *, language=None, touch=False, browse=False):
    """Settings › Extensions › Skills, its five filters counted; answers the page and their measures. With
    `language` the install is in that language throughout (settings_browser_helpers.install_language); with `touch` a
    finger is the pointer; with `browse` Browse reads the fixture catalog and its sources."""
    page = ui["new_page"](viewport={"width": width, "height": height}, **({"has_touch": True} if touch else {}))
    page.route("**/api/extensions", lambda route: route.fulfill(json={"skills": _skills(), "live": {}}))
    page.route("**/api/ui/preferences", lambda route: route.fulfill(
        json={"sidebar_width": SIDEBAR} if route.request.method == "GET" else {"ok": True}))
    if browse:
        route_configured_browse(page)
    if language:
        install_language(page, language)
    page.goto(ui["url"] + "/#settings")
    if language:
        wait_language(page, language)
    page.locator(HOME).wait_for(state="visible")
    page.locator(f'{HOME} [data-settings-open="extensions"]').click()
    extensions_door(page, "extensions/skills").click()
    page.locator(f'{SETTINGS} [data-settings-page="extensions/skills"]').wait_for()
    page.wait_for_function("(s) => [...document.querySelectorAll(s)].filter((c) => c.querySelector('.filter-count')?.textContent).length === 5",
                           arg=CHIPS)
    # The preferences read is independent of the listing. Wait for the saved column width to be applied;
    # MEASURE reads the resulting layout, with the rail and any viewport cap, not a 426 px sidebar box.
    page.wait_for_function("width => document.documentElement.style.getPropertyValue('--sidebar-width') === `${width}px`",
                           arg=SIDEBAR)
    # A mounted list in its first paint can still have opacity zero, even after counts and width are ready.
    rest(page)
    page.wait_for_function("""selector => {
        const chip = document.querySelector(`${selector}.active`);
        const view = chip?.closest('[data-settings-page]');
        if (!view || view.hasAttribute('data-settings-arrive') || getComputedStyle(chip).visibility !== 'visible') {
            return false;
        }
        for (let node = chip; node; node = node.parentElement) {
            if (Number(getComputedStyle(node).opacity) === 0) return false;
        }
        const {left, top, width, height} = chip.getBoundingClientRect();
        return width > 0 && height > 0
            && chip.contains(document.elementFromPoint(left + width / 2, top + height / 2));
    }""", arg=CHIPS)
    chips = page.evaluate(MEASURE, CHIPS)
    assert [(chip["words"], chip["count"]) for chip in chips] == [
        ("All", "40"), ("Needs you", "30"), ("Updates", "10"), ("Off", "20"), ("Made here", "30")], chips
    direction = "rtl" if language and language["profile"]["direction"] == "rtl" else "ltr"
    assert all(chip["direction"] == direction for chip in chips), (f"each chip reads {direction}", chips)
    assert all(chip["first"] for chip in chips), ("each chip's words come first, then its number", chips)
    return page, chips


@pytest.mark.parametrize("width,height", [(1180, 820), (1230, 838)])
def test_the_chosen_counted_filter_stands_at_equal_insets_in_either_direction(ui, width, height):
    page, chips = _installed(ui, width, height)
    chosen = next(chip for chip in chips if chip["active"])
    assert abs(chosen["insets"][0] - chosen["insets"][1]) <= 0.5, ("the chosen chip's words and number sit at equal insets", chosen)
    page.close()
    # Right to left the same chip mirrors: its words start at the right end, its number closes at the left one.
    page, chips = _installed(ui, width, height, language=LANGUAGES["rtl"])
    assert all(chip["first"] for chip in chips), ("right to left the words come first too, at the right", chips)
    chosen = next(chip for chip in chips if chip["active"])
    assert abs(chosen["insets"][0] - chosen["insets"][1]) <= 0.5, ("equal insets right to left too", chosen)
    setup_browser.capture(page, f"filter-counts-rtl-{ui['engine']}-{width}x{height}")


def test_the_five_skills_filters_stand_on_one_row_in_the_owners_window(ui):
    page, chips = _installed(ui, 1230, 838)
    assert len({chip["top"] for chip in chips}) == 1, ("the five filters stand on one row", chips)
    setup_browser.capture(page, f"filter-counts-{ui['engine']}-1230x838")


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


@pytest.mark.parametrize("strip", ["agents", "skills"])
def test_a_tap_just_past_a_filter_toward_the_next_line_chooses_that_filter(ui, strip):
    """On a phone (320×640) Agents' fourth filter, Unavailable, takes a line of its own once the engine's status counts
    it; in a small tablet's window (800×744, the list of Settings beside the page) Skills and Browse wrap
    theirs. The first tap chooses the second line's chip, so the second tap, under All, is seen to choose All again.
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
    page, _chips = _installed(ui, 800, 744, touch=True, browse=True)
    _tap_across(page, CHIPS, f"filter-wrap-installed-{engine}-800x744")
    open_settings(page, "extensions/browse")
    page.locator(f'{SETTINGS} .marketplace-card[data-item="ouroboros/weather"]').wait_for()
    _tap_across(page, BROWSE_CHIPS, f"filter-wrap-browse-{engine}-800x744")


# Both edges of the final chip must hit it at the same scroll position, without auto-scrolling it into view.
FILTER_REACH = """(selector) => {
    const doc = document.documentElement, vv = visualViewport;
    const chips = [...document.querySelectorAll(selector)], last = chips[chips.length - 1];
    const strip = last.parentElement, chrome = strip.closest('.skills-search-chrome');
    const box = (el) => { const r = el.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
    const rect = box(last), chromeBox = box(chrome), x = (rect[0] + rect[2]) / 2;
    const edge = (y) => ({point: [x, y], hit: document.elementFromPoint(x, y)?.closest('.filter-chip') === last});
    return { words: last.querySelector('.filter-chip-label').textContent, box: rect, chrome: chromeBox, scrollY: window.scrollY,
        top: edge(rect[1] + 1), bottom: edge(rect[3] - 1),
        vertical: {offset: chrome.scrollTop, range: chrome.scrollHeight - chrome.clientHeight},
        sideways: {offset: strip.scrollLeft, range: strip.scrollWidth - strip.clientWidth},
        pressed: last.getAttribute('aria-pressed') === 'true',
        keyboard: doc.classList.contains('keyboard-open') && document.body.classList.contains('keyboard-open'),
        sidebar: doc.style.getPropertyValue('--sidebar-width'),
        layout: doc.dataset.layout, pointer: doc.dataset.pointer, window: [innerWidth, innerHeight], band: vv.height,
        lines: new Set(chips.map((chip) => Math.round(chip.getBoundingClientRect().top))).size,
        boxes: chips.map((chip) => { const r = chip.getBoundingClientRect(); return [r.width, r.height]; }),
        inBand: rect[0] >= 0 && rect[2] <= vv.width && rect[1] >= 0 && rect[3] <= vv.height };
}"""

# Start inside what the finger can actually see. For vertical travel use the chrome's padding, not the search input;
# the stroke may continue over the header because touch keeps the target it started on.
SCROLL_TRAVEL = """(node, [axis, visible]) => {
    const r = node.getBoundingClientRect(), chrome = node.closest('.skills-search-chrome').getBoundingClientRect();
    const top = Math.max(r.top, chrome.top, 0), bottom = Math.min(r.bottom, chrome.bottom, visible);
    const y = (top + bottom) / 2, across = axis === 'x', left = Math.max(r.left, chrome.left);
    const right = Math.min(r.right, chrome.right, innerWidth);
    const start = across ? [right - 8, y] : [left + 4, bottom - 4];
    const end = across ? [left + 8, y] : [left + 4, 4];
    return {start, end, hit: bottom > top + 8 && node.contains(document.elementFromPoint(...start)),
        overflow: getComputedStyle(node)[across ? 'overflowX' : 'overflowY'],
        offset: across ? node.scrollLeft : node.scrollTop,
        range: across ? node.scrollWidth - node.clientWidth : node.scrollHeight - node.clientHeight};
}"""

# WebKit has no CDP touch drag here. Its handlers still see a cancelable move from the hit node, then the test
# scrolls within the real range; dispatching synthetic touches alone never produces native scrolling.
TOUCH_ALLOWED = """(node, [start, end]) => {
    const target = document.elementFromPoint(...start);
    if (!node.contains(target)) return false;
    const dispatch = (name, [clientX, clientY]) => {
        const event = new Event(name, {bubbles: true, cancelable: true});
        const touch = {identifier: 1, clientX, clientY, target};
        Object.defineProperties(event, {touches: {value: name === 'touchend' ? [] : [touch]},
            changedTouches: {value: [touch]}});
        return target.dispatchEvent(event);
    };
    dispatch('touchstart', start);
    const allowed = dispatch('touchmove', end);
    dispatch('touchend', end);
    return allowed;
}"""


def _swipe_to_end(page, engine, selector, axis, visible):
    scroller = page.locator(selector)
    field = 'scrollLeft' if axis == 'x' else 'scrollTop'
    seen = scroller.evaluate(SCROLL_TRAVEL, [axis, visible])
    assert seen["hit"] and seen["overflow"] in {"auto", "scroll"} and seen["range"] > seen["offset"] + 1, seen
    if engine == 'chromium':
        for _ in range(3):  # one stroke can stop short of the end
            touch_drag(page, seen["start"], seen["end"])
            page.wait_for_function("([selector, field, before]) => document.querySelector(selector)[field] > before",
                                   arg=[selector, field, seen["offset"]])
            rest(page)
            seen = scroller.evaluate(SCROLL_TRAVEL, [axis, visible])
            if seen["offset"] >= seen["range"] - 1:
                break
    else:
        assert scroller.evaluate(TOUCH_ALLOWED, [seen["start"], seen["end"]]), ("a finger can move toward the end", seen)
        scroller.evaluate("(el, [field, end]) => { el[field] = end; }", [field, seen["range"]])
        rest(page)
        seen = scroller.evaluate(SCROLL_TRAVEL, [axis, visible])
    assert seen["offset"] > 0 and abs(seen["range"] - seen["offset"]) <= 1, ("the scroller reached its end", seen)


@pytest.mark.parametrize("visible,paired", [(215, False), (215, True), (150, False)], ids=["visual-215", "paired-215", "visual-150"])
def test_the_last_installed_filter_stays_in_reach_above_the_keyboard(ui, visible, paired):
    """The wrapped last chip lost its lower edge when both heights fell to 215 px without keyboard-open (#4599).
    Check that case, a visual-only shrink to 215 and the 150 px band where even the one-line strip needs vertical travel.
    Reach both edges at once, then tap the lower one and open Details on a matching card without enlarging the room."""
    from playwright.sync_api import expect

    width, height = 874, 402

    def new_page(**options):
        page = ui["new_page"](is_mobile=True, **options)
        page.add_init_script(VIEWPORT)   # the visual viewport the page reads; only that signal is emulated
        return page

    page, _chips = _installed({**ui, "new_page": new_page}, 1133, 744, touch=True)
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate("height => window.__viewport(height)", height)
    rest(page)
    normal = page.evaluate(FILTER_REACH, CHIPS)
    assert normal["lines"] > 1 and normal["inBand"] and normal["top"]["hit"] and normal["bottom"]["hit"], (
        "ordinary height keeps the wrap", normal)
    search = page.locator("#skills-installed-search")
    search.wait_for(state="visible", timeout=5000)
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
    before = page.evaluate(FILTER_REACH, CHIPS)
    assert (before["layout"], before["pointer"], before["keyboard"]) == ("docked", "coarse", not paired), before
    assert (before["window"], before["band"], before["sidebar"]) == ([width, layout_height], visible, f"{SIDEBAR}px"), before
    assert (before["lines"] > 1 if paired else before["lines"] == 1), before
    needs_vertical_travel = before["box"][3] > before["chrome"][3]
    if paired or visible == 150:
        assert needs_vertical_travel, before
    if needs_vertical_travel:
        assert not before["bottom"]["hit"], before
        _swipe_to_end(page, ui["engine"], INSTALLED_CHROME, 'y', visible)
    if not paired:
        _swipe_to_end(page, ui["engine"], INSTALLED_STRIP, 'x', visible)

    seen = page.evaluate(FILTER_REACH, CHIPS)
    assert seen["keyboard"] == (not paired) and seen["scrollY"] == 0, ("the room did not scroll to reach the filter", seen)
    assert all(w >= 44 and h >= 44 for w, h in seen["boxes"]), ("each chip is 44 px itself", seen)
    if needs_vertical_travel:
        assert seen["vertical"]["offset"] > before["vertical"]["offset"], ("the search and filters moved up", before, seen)
    if not paired:
        assert seen["sideways"]["offset"] > before["sideways"]["offset"], ("the filter strip moved sideways", before, seen)
    assert seen["inBand"] and seen["chrome"][1] <= seen["box"][1] <= seen["box"][3] <= seen["chrome"][3], (
        "the whole last chip is inside the search chrome and the visible band", before, seen)
    assert seen["top"]["hit"] and seen["bottom"]["hit"] and not seen["pressed"], (
        "both edges hit the same unselected chip before the tap", before, seen)
    page.touchscreen.tap(*seen["bottom"]["point"])
    expect(page.locator(f"{CHIPS}[aria-pressed='true'] .filter-chip-label"),
           f"a tap on the last filter chooses it: {seen}").to_have_text(seen["words"])
    cards = page.locator("#skills-list > .skills-installed-card:not([hidden])")
    expect(cards).to_have_count(30)
    details = page.locator('#skills-list > [data-skill="zoommeeting_0"]:not([hidden]) .skills-details')
    expect(details).to_have_js_property("open", False)
    rest(page)
    if not paired:
        # The filter tap can blur the input. Keep the emulated keyboard open for the result tap without relying
        # on the brief post-blur grace period; the paired case is a shorter window and needs no refocus.
        search.evaluate("input => input.focus({preventScroll: true})")
        page.wait_for_function(band_ready, arg=[visible, True])
    # Position the result, then send a real tap only if its summary owns the point in the same visible band.
    result = details.locator("summary").evaluate("""summary => {
        const list = summary.closest('.skills-scroll');
        const room = summary.closest('#place-window');  // the window ends above the keyboard, with its air around it
        summary.scrollIntoView({block: 'center', inline: 'nearest', behavior: 'instant'});
        const {left, width, top, height} = summary.getBoundingClientRect();
        const x = left + width / 2, y = top + height / 2;
        summary.addEventListener('click', () => {
            window.__detailsTapRoomHeight = room.getBoundingClientRect().height;
        }, {capture: true, once: true});
        return {point: [x, y], hit: summary.contains(document.elementFromPoint(x, y)),
            scrollY: window.scrollY, layoutHeight: innerHeight, visible: visualViewport.height,
            roomHeight: room.getBoundingClientRect().height,
            listHeight: list.clientHeight, listOffset: list.scrollTop, overflow: getComputedStyle(list).overflowY};
    }""")
    x, y = result["point"]
    assert result["layoutHeight"] == layout_height and result["visible"] == visible and result["scrollY"] == 0, result
    assert visible * 0.8 < result["roomHeight"] < visible, ("the window uses the short height before the tap", result)
    assert result["overflow"] in {"auto", "scroll"} and result["listHeight"] >= 44 and result["listOffset"] > 0, result
    assert 0 < x < width and 0 < y < visible and result["hit"], ("the filtered result is in reach", result)
    page.touchscreen.tap(x, y)
    expect(details).to_have_js_property("open", True)
    tap_height = page.evaluate("() => window.__detailsTapRoomHeight")
    assert tap_height == result["roomHeight"], ("the window still uses the short height at the Details click", tap_height, result)
    shot(page, f"filter-reach-installed-{ui['engine']}-{width}x{layout_height}-visible{visible}",
         {"x": 0, "y": 0, "width": width, "height": visible})
    page.close()
