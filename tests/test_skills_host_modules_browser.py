"""Real Skills consumers: a page module that stopped or is held is a standing case in its place.

The one notice at the moment it happens leaves by itself; the case stays on the card that starts Skills and on Settings'
card and Extensions row, with its own action, until the fact changes. HTTP is routed by the harness; Panic here never
reaches the running application.
"""
from __future__ import annotations

import pytest

from tests._skills_page_harness import URL, capture, no_overflow, open_skills, open_view
from tests._skills_page_harness import skills_browser as _skills_browser
from tests.ui_console_errors import PageErrors

pytestmark = pytest.mark.ui_browser
skills_browser = _skills_browser

DEMO_SKILL = {
    "name": "demo", "source": "external", "description": "Demo page module", "version": "1.0",
    "type": "extension", "enabled": True, "review_status": "clean", "review_stale": False,
    "review_gate": {"executable_review": True}, "content_hash": "a" * 64,
    "payload_root": "skills/external/demo", "grants": {"all_granted": True}, "permissions": [],
    "removal": "delete",
}
CONTRIBUTIONS = {
    "contributions": [{
        "key": "demo:host", "skill": "demo", "skill_label": "Demo", "label": "Demo module",
        "revision": "r1", "runtime": "client", "provides": "conversation",
        "render": {"kind": "host", "url": "/static/tests/fixtures/skills_v4/host_module_demo.js"},
    }],
    "offers": {}, "preferences": {}, "voice": {}, "icons": [], "problems": {},
}
DEMO_CARD = '.skills-card[data-skill="demo"]'
# Every "Start it" the page holds, hidden ones too: the notice's, the skill card's, the Skills card's, Settings'.
START_IT = "() => [...document.querySelectorAll('button')].filter((button) => button.textContent.trim() === 'Start it').length"
CATALOG = {"items": [{"id": "fixture/demo", "name": "demo", "source_id": "fixture", "source_name": "Fixture",
                      "description": "Demo page module", "version": "1.0", "installed": True}],
           "categories": [], "sources": [], "starter": {}}


def _mount_home(page):
    """The real Settings home below the page, over this page's own runtime; it reads nothing here.

    The two share the window, each scrolling in its own half: Skills keeps the top edge, as in the app, so its notices
    stand right under its search, and the whole of Settings stays in reach.
    """
    page.add_style_tag(content="body { display: flex; flex-direction: column; } #content, #home-under-test { flex: 1; }"
                               " #home-under-test { overflow: auto; }")
    page.evaluate("""async () => {
        const { mountSettingsHome } = await import('/static/modules/settings_home.js');
        const root = document.createElement('div');
        root.id = 'home-under-test';
        document.body.append(root);
        window.homeUnderTest = mountSettingsHome(root, { open() {}, ctx: {} });
        window.homeUnderTest.refresh([]);
    }""")
    return page.locator('#home-under-test')


@pytest.mark.parametrize("browser_name", ["chromium", "webkit"])
@pytest.mark.parametrize("theme,width", [("dark", 1180), ("light", 390), ("light", 320), ("dark", 320)])
@pytest.mark.parametrize("mode", ["host_fail", "hold", "panic_hold"])
def test_skills_is_real_owner_surface_for_page_module_fault_and_hold(skills_browser, browser_name, theme, width, mode):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 844}, has_touch=width == 390)
        # The host must catch the demo module's exception and show it as a case.
        # These flows stay in one document, so every uncaught error counts.
        errors = PageErrors(None, browser_name)
        errors.watch(page, navigates=False)
        page.add_init_script(f"document.addEventListener('DOMContentLoaded', () => document.documentElement.dataset.theme = '{theme}');")
        query = "?host_modules=1&" + ("host_fail=1" if mode == "host_fail" else "hold=all")
        skills = open_skills(page, extensions=[DEMO_SKILL], catalog=CATALOG)
        skills.answers["/api/ui/contributions"] = CONTRIBUTIONS
        page.goto(URL + query, wait_until="networkidle")
        card = page.locator('.skills-card[data-skill="demo"]')
        state = "Off in this window" if mode == "host_fail" else "Held in this window"
        page.wait_for_function("state => document.querySelector('.skills-card[data-skill=\"demo\"]').textContent.includes(state)", arg=state)
        browse = page.locator('.marketplace-card[data-item="fixture/demo"]')
        page.wait_for_function("getComputedStyle(document.querySelector('.toast')).opacity === '1'")
        toast = page.locator('.toast').first
        assert toast.locator('.toast-dismiss').get_attribute("aria-label") == "Dismiss notice"
        if mode != "host_fail":
            assert page.locator('.toast-action').evaluate("el => { const range = document.createRange(); range.selectNodeContents(el); return range.getClientRects().length === 1; }"), "the recovery label must not be squeezed across lines"
        # The case stands first on Skills, in its own words, with its own action.
        cases = page.locator('#skills-page-modules')
        case = cases.locator('[data-page-module-case="demo:host@r1"]')
        case.wait_for()
        assert cases.locator('[data-page-module-case]').count() == 1
        assert page.evaluate("document.querySelector('#skills-pane-installed').firstElementChild.id") == "skills-page-modules"
        words = "Demo module (Demo) stopped working" if mode == "host_fail" else "Demo module (Demo) did not start"
        assert words in case.inner_text()
        assert case.locator('button').inner_text().strip() == ("Open" if mode == "host_fail" else "Start it")
        capture(page, browser_name, width, f"{theme}-{mode}-notice")
        if mode == "panic_hold":
            # Panic while the notice still offers Start it (the focus on it holds its time): no Start it is left anywhere,
            # Settings' card included.
            notice_action = toast.locator('.toast-action')
            notice_action.focus()
            home = _mount_home(page)
            settings_action = home.locator('[data-needs="page-module"][data-need-id="demo:host@r1"] [data-need-action]')
            skill_action = card.locator('[data-skill-action="start_host_module"]')
            for start in (skill_action, case.locator('button'), settings_action, notice_action):
                start.wait_for()
                assert start.inner_text().strip() == "Start it"
            page.evaluate("window.dispatchEvent(new CustomEvent('ouro:panic'))")
            page.wait_for_function(f"({START_IT})() === 0", timeout=5_000)
            assert settings_action.inner_text().strip() == "Open"

        # An ordinary notice: it leaves by itself, and the fact stays where it lives.
        toast.wait_for(state="detached", timeout=20_000)
        assert state in card.inner_text(), "the notice leaving hides the announcement, not the fact"
        assert case.is_visible()
        needs = page.locator('[data-installed-filter="needs"]')
        assert needs.locator('.filter-count').inner_text() == "1"
        needs.click()
        assert card.is_visible(), "the fault/hold is included in the actual filter"
        if mode == "panic_hold":
            # Exercise the actual fact event into the mounted controller, not a prebuilt renderer model.
            page.evaluate("window.dispatchEvent(new CustomEvent('ouro:panic'))")
            page.wait_for_function("!document.querySelector('[data-skill-action=\"start_host_module\"]')")
            assert "Reload this page to restore it" in card.inner_text()
            assert "Reload this page to restore it" in case.inner_text()
            assert case.locator('button').inner_text().strip() == "Open", "after Panic no Start it is offered"
            assert page.evaluate(START_IT) == 0
            assert page.evaluate("hostRuntime.pageModuleFacts().held.length") == 1
            assert page.evaluate("hostRuntime.startHeldModule('demo:host')") is False
            # The real Panic producer without a transport must admit uncertainty, stay visible and close by keyboard.
            page.evaluate("async () => { const {panicWithoutSocket} = await import('/static/modules/panic.js'); await panicWithoutSocket({}, null); }")
            panic_notice = page.locator('.toast:has-text("Panic was not confirmed")')
            panic_notice.wait_for()
            page.wait_for_function("getComputedStyle(document.querySelector('.toast')).opacity === '1'")
            capture(page, browser_name, width, f"{theme}-{mode}-unconfirmed")
            panic_notice.locator('.toast-dismiss').focus()
            page.keyboard.press("Enter")
            panic_notice.wait_for(state="detached")
            assert "Reload this page to restore it" in card.inner_text()
            open_view(page, "browse")
            browse.wait_for()
            assert "needs you" in browse.inner_text()
            open_view(page, "installed")
            # The skill leaves while the runtime stays stopped: its case leaves Skills, Settings' card and its row.
            skills.answers["/api/ui/contributions"] = {**CONTRIBUTIONS, "contributions": []}
            page.evaluate("async () => (await import('/static/modules/contributions.js')).getContributions().refresh()")
            page.wait_for_function("document.querySelector('#skills-page-modules').hidden")
            home.locator('[data-needs="page-module"]').wait_for(state="detached", timeout=5_000)
            assert "needs you" not in home.locator('[data-settings-open="page:skills"] [data-settings-answer]').inner_text()
            assert home.locator('[data-settings-open="page:skills"] .settings-door-mark').get_attribute("data-hue") != "owner"
            page.evaluate("() => { window.homeUnderTest.dispose(); document.getElementById('home-under-test').remove(); }")
        else:
            # Extensions opens Browse and Skills as pages of its list (#3921), at every width.
            open_view(page, "browse")
            browse.wait_for()
            assert "needs you" in browse.inner_text()
            open_view(page, "installed")
            if mode == "host_fail":
                assert "Its page module stopped in this window" in card.inner_text()
                assert card.locator('[data-skill-action="start_host_module"]').count() == 0
                # Outside the filtered list: a search that hides every skill leaves the case, whose Open finds its skill.
                page.locator('[data-installed-filter="all"]').click()
                page.locator('#skills-installed-search').fill("nothing is called this")
                assert not card.is_visible()
                assert case.is_visible()
                # By keyboard: Open lands on the skill's own card, which is on the page, so nothing is read again.
                reads = len(skills.requests)
                case.locator('button').focus()
                page.keyboard.press("Enter")
                page.wait_for_function(f"() => !!document.activeElement?.closest({DEMO_CARD!r})", timeout=5_000)
                assert card.is_visible()
                assert page.locator('#skills-installed-search').input_value() == "demo"
                assert skills.requests[reads:] == [], "the card was on the page: nothing is fetched for it"
            else:
                start = card.locator('[data-skill-action="start_host_module"]')
                start.click()
                page.wait_for_function("hostRuntime.mounted().includes('demo:host')")
                page.wait_for_function("!document.querySelector('[data-skill-action=\"start_host_module\"]')")
                page.wait_for_function("document.querySelectorAll('#toast-stack .toast').length === 0")
                page.wait_for_function("document.querySelector('#skills-page-modules').hidden")
                assert cases.locator('[data-page-module-case]').count() == 0, "the started case leaves, with no second notice"
                # The Needs you filter removes the recovered card until the owner selects All.
                assert not card.is_visible()
                page.locator('[data-installed-filter="all"]').click()
                assert card.is_visible()
                assert "Held in this window" not in card.inner_text()
                assert card.locator('.skills-toggle').is_checked()
                open_view(page, "browse")
                assert "On" in browse.inner_text()
                assert "needs you" not in browse.inner_text()
                open_view(page, "installed")

        assert no_overflow(page)
        assert not skills.posts, "local dismiss/recovery and offline Panic send no backend mutation"
        capture(page, browser_name, width, f"{theme}-{mode}-result")
        assert errors.unexpected() == [], errors.report()
    finally:
        if skills:
            skills.close(browser)
        else:
            browser.close()


@pytest.mark.parametrize("browser_name", ["chromium", "webkit"])
@pytest.mark.parametrize("width", [1180, 390])
def test_facts_reach_skills_and_the_settings_home_already_on_screen(skills_browser, browser_name, width):
    """A module that fails while Skills and the Settings home are already on screen is a case on both at once."""
    from playwright.sync_api import expect

    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 844}, has_touch=width == 390)
        errors = PageErrors(None, browser_name)
        errors.watch(page, navigates=False)
        skills = open_skills(page, extensions=[DEMO_SKILL], catalog=CATALOG)
        skills.answers["/api/ui/contributions"] = {**CONTRIBUTIONS, "contributions": []}
        page.goto(URL + "?host_modules=1&host_fail=1", wait_until="networkidle")
        page.locator('.skills-card[data-skill="demo"]').wait_for()
        home = _mount_home(page)
        assert page.locator('#skills-page-modules').is_hidden()
        assert home.locator('[data-needs="page-module"]').count() == 0

        skills.answers["/api/ui/contributions"] = CONTRIBUTIONS
        page.evaluate("async () => (await import('/static/modules/contributions.js')).getContributions().refresh()")
        # Its notice first, shown whole in the window: one that never showed would look just as gone at the end.
        notice = page.locator('.toast', has_text="Demo module (Demo) stopped working")
        notice.wait_for()
        expect(notice).to_be_in_viewport(ratio=1)
        page.locator('#skills-page-modules [data-page-module-case="demo:host@r1"]').wait_for()
        entry = home.locator('[data-needs="page-module"][data-need-id="demo:host@r1"]')
        entry.wait_for()
        assert "Demo module (Demo) stopped working" in entry.inner_text()
        answer = home.locator('[data-settings-open="page:skills"] [data-settings-answer]')
        assert answer.inner_text().strip().endswith("1 needs you")
        assert home.locator('[data-settings-open="page:skills"] .settings-door-mark').get_attribute("data-hue") == "owner"
        assert home.locator('[data-being-count]').inner_text().strip() == "One thing needs you"

        # Settings' Open, by keyboard, lands on the affected skill's own card on Skills: the focus is on that card.
        # A door from outside the Skills page reads the listing again (the skill may have changed since this page read
        # it); only the case's own Open on the Skills card shows the card with nothing read.
        page.locator('#skills-installed-search').fill("nothing is called this")
        listing = ("GET", "/api/extensions")
        reads = skills.requests.count(listing)
        entry.locator('[data-need-action]').focus()
        page.keyboard.press("Enter")
        page.wait_for_function(f"() => !!document.activeElement?.closest({DEMO_CARD!r})", timeout=5_000)
        assert page.locator(DEMO_CARD).is_visible()
        skills.wait_for_count(listing, reads + 1)  # the door from outside read the listing again
        notice.wait_for(state="detached", timeout=20_000)
        assert entry.is_visible(), "the notice left; the case stays"
        assert not skills.posts
        assert errors.unexpected() == [], errors.report()
    finally:
        if skills:
            skills.close(browser)
        else:
            browser.close()


@pytest.mark.parametrize("browser_name", ["chromium", "webkit"])
def test_an_unchanged_case_keeps_its_node_and_focus_through_a_repaint(skills_browser, browser_name):
    """The Skills card compares cases, not the browser's serialization: a reason with ' and & keeps its button."""
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": 1180, "height": 844})
        skills = open_skills(page, extensions=[DEMO_SKILL], catalog=CATALOG)
        page.goto(URL, wait_until="networkidle")
        kept = page.evaluate("""async () => {
            const { paintPageModuleCases } = await import('/static/modules/skill_card_renderer.js');
            const card = document.createElement('section');
            document.body.append(card);
            const fault = { key: 'demo:host', revision: 'r1', skill: 'demo', skill_label: 'Demo', label: "Tom's & Jerry's",
                reason: "Couldn't start & gave up", current: true };
            paintPageModuleCases(card, { faults: [fault], held: [] });
            const button = card.querySelector('button');
            button.focus();
            paintPageModuleCases(card, { faults: [{ ...fault }], held: [] });  // a background update, nothing moved
            const unchanged = { same: card.querySelector('button') === button, focused: document.activeElement === button };
            paintPageModuleCases(card, { faults: [{ ...fault, reason: 'Another reason' }], held: [] });
            return { ...unchanged, redrawn: card.querySelector('button') !== button && card.textContent.includes('Another reason') };
        }""")
        assert kept == {"same": True, "focused": True, "redrawn": True}
    finally:
        if skills:
            skills.close(browser)
        else:
            browser.close()


@pytest.mark.parametrize("browser_name", ["chromium", "webkit"])
def test_a_long_name_never_cuts_away_what_happened(skills_browser, browser_name):
    """On the Skills card a case of a 120-character name keeps "stopped working" in view, and its Open in reach."""
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": 390, "height": 844}, has_touch=True)
        skills = open_skills(page, extensions=[DEMO_SKILL], catalog=CATALOG)
        page.goto(URL, wait_until="networkidle")
        for width in (390, 320):
            page.set_viewport_size({"width": width, "height": 844})
            seen = page.evaluate("""async () => {
                const { paintPageModuleCases } = await import('/static/modules/skill_card_renderer.js');
                document.getElementById('long-case')?.remove();
                const card = document.createElement('section');
                card.id = 'long-case';
                card.className = 'ui-card skills-page-modules';
                document.getElementById('skills-pane-installed').prepend(card);
                const label = 'Continuous background recorder with speaker separation';
                const skillLabel = 'Meeting transcription assistant for very long multilingual calls';
                paintPageModuleCases(card, { held: [], faults: [{ key: 'meeting:recorder', revision: 'r1', skill: 'meeting',
                    skill_label: skillLabel, label, reason: 'boom', current: true }] });
                const title = card.querySelector('.ui-row-title');
                const button = card.querySelector('button').getBoundingClientRect();
                return { name: `${label} (${skillLabel})`.length, whole: title.scrollHeight <= title.clientHeight + 1,
                    said: title.textContent.endsWith('stopped working'), reach: button.left >= 0 && button.right <= innerWidth };
            }""")
            assert seen == {"name": 121, "whole": True, "said": True, "reach": True}, (width, seen)
    finally:
        if skills:
            skills.close(browser)
        else:
            browser.close()
