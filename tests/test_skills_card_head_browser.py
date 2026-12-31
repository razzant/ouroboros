"""Skill cards, a locked Publish and the Sources counts in real engines, with no running backend (owner decision of 27.11.2026).

A locked Publish says why inside its open menu, with Open Settings only for the key the host names.
A Sources count is a fact of a list read for that source: never 0 from an unread one; Built in counts what is installed.
⋮ and the switch stand on the name's line at the card's end at every width, the switch where the folded row held it; the
purpose folds to two lines only when it overflows, and Details then holds it whole.
"""

from __future__ import annotations

import pytest

from tests._skills_page_harness import (
    capture,
    fixture,
    no_overflow,
    open_rows,
    open_skills,
    open_view,
    refresh,
    skills_browser as _skills_browser,
    URL,
)

pytestmark = [pytest.mark.ui_browser]
skills_browser = _skills_browser
ENGINES = [("chromium", 1280), ("webkit", 390)]


def _row(name: str, description: str, **extra):
    return {"name": name, "source": "external", "description": description, "version": "1.0", "enabled": True,
            "review_status": "clean", "review_stale": False, "payload_root": f"skills/external/{name}",
            "content_hash": "a" * 64, "grants": {"all_granted": True}, "permissions": [], "removal": "delete",
            "review_gate": {"executable_review": True}, **extra}


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_a_locked_publish_says_why_in_its_open_menu_and_opens_settings_for_the_named_key(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        reason = "Configure GITHUB_TOKEN in Settings → Accounts and keys"
        locked = {"visible": True, "publication_ready": False, "task_start_allowed": False, "disabled": True,
                  "state": "hard_block", "reason": reason, "needs_key": "GITHUB_TOKEN"}
        skills = open_skills(page, extensions=[_row("weather", "Local forecast", submit_hub=locked)])
        page.goto(URL, wait_until="domcontentloaded")
        open_rows(page)
        trigger = page.locator('.skills-card[data-skill="weather"] [data-skill-menu-trigger]')
        trigger.click()
        menu = page.locator("body > .skills-card-menu-dialog:not([data-leaving])")
        publish = menu.locator(".skills-submit-hub")
        note = menu.locator("[data-submit-note]")
        assert publish.get_attribute("aria-disabled") == "true" and note.inner_text() == reason
        assert publish.get_attribute("aria-describedby") == note.get_attribute("id")
        remedy = menu.get_by_role("menuitem", name="Open Settings")
        assert remedy.get_attribute("aria-describedby") == note.get_attribute("id")
        items = menu.locator("[role=menuitem], [data-submit-note]").evaluate_all("nodes => nodes.map(node => node.textContent.trim())")
        assert items[items.index("Publish…") + 1: items.index("Publish…") + 3] == [reason, "Open Settings"], items
        box, view = menu.bounding_box(), page.viewport_size
        assert box["x"] >= 0 and box["x"] + box["width"] <= view["width"], ("the taller menu stays in the window", box)
        capture(page, browser_name, width, "publish-locked")
        # A press on the locked row reads it: the menu stays, and no notice repeats what it already says.
        publish.click(force=True)
        assert menu.is_visible() and page.locator(".toast").count() == 0
        assert menu.evaluate(EXPLANATION_IN_VIEW) == [True, True], "a tall menu keeps the whole explanation in view"
        # The keyboard passes over the locked row to Open Settings, which says the same reason.
        page.keyboard.press("Home")
        walked = []
        for _ in range(4):
            walked.append(page.evaluate("document.activeElement.textContent.trim()"))
            page.keyboard.press("ArrowDown")
        assert "Publish…" not in walked and "Open Settings" in walked, walked
        remedy.click()
        page.wait_for_function("Array.isArray(window.settingsOpened)")
        path, options = page.evaluate("window.settingsOpened")
        assert path == "accounts" and options.get("row") == "GITHUB_TOKEN", options
        assert menu.count() == 0
        assert page.evaluate("window.settingsOpened[1].opener === document.querySelector('.skills-card[data-skill=weather] [data-skill-menu-trigger]')"), \
            "Back from Accounts returns to the skill's ⋮, whichever engine focused what"
    finally:
        if skills:
            skills.close(browser)


# Whether a menu's reason and Open Settings each lie inside its scrollport.
EXPLANATION_IN_VIEW = """menu => {
    const view = menu.querySelector('.ui-popup-body').getBoundingClientRect();
    return ['[data-submit-note]', '[data-submit-remedy]'].map((selector) => {
        const box = menu.querySelector(selector).getBoundingClientRect();
        return box.top >= view.top - 1 && box.bottom <= view.bottom + 1;
    });
}"""

# A menu at rest: two frames drawn, then any motion of its own (its entrance) finished.
SETTLED = """menu => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))
    .then(() => Promise.all(menu.getAnimations({ subtree: true }).map((motion) => motion.finished)))"""


@pytest.mark.parametrize("browser_name", ["chromium", "webkit"])
def test_a_press_on_a_locked_publish_brings_its_reason_into_a_short_menus_view(skills_browser, browser_name):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        # A phone on its side: the menu is shorter than its rows, so it opens cut below Publish.
        page = browser.new_context(viewport={"width": 844, "height": 390}, has_touch=True).new_page()
        locked = {"visible": True, "publication_ready": False, "task_start_allowed": False, "disabled": True,
                  "state": "hard_block", "reason": "Configure GITHUB_TOKEN in Settings → Accounts and keys", "needs_key": "GITHUB_TOKEN"}
        skills = open_skills(page, extensions=[_row("weather", "Local forecast", submit_hub=locked)])
        page.goto(URL, wait_until="domcontentloaded")
        open_rows(page)
        page.locator('.skills-card[data-skill="weather"] [data-skill-menu-trigger]').click()
        menu = page.locator("body > .skills-card-menu-dialog:not([data-leaving])")
        menu.evaluate(SETTLED)  # grown in
        opened, view = menu.bounding_box(), page.viewport_size
        assert opened["y"] >= 0 and opened["y"] + opened["height"] <= view["height"], ("the short menu opens whole in the window", opened)
        assert opened["x"] >= 0 and opened["x"] + opened["width"] <= view["width"], ("the short menu opens within the window's width", opened)
        assert menu.evaluate(EXPLANATION_IN_VIEW) != [True, True], "the short menu opens with the explanation cut"
        menu.locator(".skills-submit-hub").click(force=True)
        assert menu.is_visible() and page.locator(".toast").count() == 0
        assert menu.evaluate(EXPLANATION_IN_VIEW) == [True, True], "the press brings the reason and Open Settings into view"
        # It scrolls the menu's rows, never the menu: the whole menu stays where it opened, in the window.
        menu.evaluate(SETTLED)
        pressed = menu.bounding_box()
        assert pressed["y"] >= 0 and pressed["y"] + pressed["height"] <= view["height"], ("the menu stays whole in the window", pressed)
        assert pressed["x"] >= 0 and pressed["x"] + pressed["width"] <= view["width"], ("the menu stays within the window's width", pressed)
        assert abs(pressed["y"] - opened["y"]) <= 1 and abs(pressed["height"] - opened["height"]) <= 1, (opened, pressed)
        assert abs(pressed["x"] - opened["x"]) <= 1 and abs(pressed["width"] - opened["width"]) <= 1, (opened, pressed)
        assert menu.evaluate(EXPLANATION_IN_VIEW) == [True, True], "the reason and Open Settings stay in view at rest"
        # Pressed again with the explanation in view, the menu stays where it is (a dispatched press: the driver's own
        # scroll-into-view would move the menu for it).
        offset = menu.evaluate("menu => menu.querySelector('.ui-popup-body').scrollTop")
        menu.locator(".skills-submit-hub").dispatch_event("click")
        assert menu.evaluate("menu => menu.querySelector('.ui-popup-body').scrollTop") == offset
    finally:
        if skills:
            skills.close(browser)


# The read-aloud voice menu as its module draws it with no voice to list: the Automatic row and the note saying why.
VOICE_MENU = """async () => {
    const offers = [];
    const registry = { register(entry) { offers.push(entry); return () => {}; }, changed() {} };
    const speech = { readAloud: () => ({ available: true, key: 'device', impl: { voices: () => [] } }), list: () => [],
        voiceId: () => '', chooseVoice() {}, choose() {}, onChange: () => () => {} };
    const { registerReadAloud } = await import('/static/modules/read_aloud.js');
    registerReadAloud({ speech, registry, win: window, doc: document });
    const anchor = document.body.appendChild(document.createElement('button'));
    offers.find((entry) => entry.key.endsWith('-voice')).run({}, { anchor });
    return document.querySelector('.voice-menu:not([data-leaving])').outerHTML.length > 0;
}"""

# A menu's width with its note, then without it, and how many lines the note's words take.
NOTE_WIDTH = """menu => {
    const note = menu.querySelector('.ui-menu-note'), parent = note.parentNode, at = note.nextSibling;
    const width = () => menu.getBoundingClientRect().width;
    const shown = width(), lines = note.getBoundingClientRect().height / parseFloat(getComputedStyle(note).lineHeight);
    note.remove();
    const rows = width();
    parent.insertBefore(note, at);
    return {shown, rows, lines};
}"""


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_a_menu_note_widens_a_voice_menu_and_wraps_under_a_skill_menus_rows(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        locked = {"visible": True, "publication_ready": False, "task_start_allowed": False, "disabled": True,
                  "state": "hard_block", "reason": "Configure GITHUB_TOKEN in Settings → Accounts and keys", "needs_key": "GITHUB_TOKEN"}
        skills = open_skills(page, extensions=[_row("weather", "Local forecast", submit_hub=locked)])
        page.goto(URL, wait_until="domcontentloaded")
        open_rows(page)
        page.locator('.skills-card[data-skill="weather"] [data-skill-menu-trigger]').click()
        skill_menu = page.locator("body > .skills-card-menu-dialog:not([data-leaving])").evaluate(NOTE_WIDTH)
        # The skill's ⋮ is as wide as its rows: the reason asks no width and wraps under them.
        assert abs(skill_menu["shown"] - skill_menu["rows"]) <= 1 and skill_menu["lines"] > 1.5, skill_menu
        page.keyboard.press("Escape")
        assert page.evaluate(VOICE_MENU)
        voice = page.locator(".voice-menu:not([data-leaving])").evaluate(NOTE_WIDTH)
        # A voice menu with no voice to list is mostly its note: its words widen it past its one row, on one line.
        assert voice["shown"] > voice["rows"] + 1 and voice["lines"] < 1.5, voice
    finally:
        if skills:
            skills.close(browser)


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_sources_counts_are_facts_of_a_read_list_and_built_in_counts_what_is_installed(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        sources = fixture("skill_sources.json")
        for row in sources["sources"]:
            row["confirmed"] = True  # the one-time hub question is its own test
        installed = [_row("telegram", "Telegram", source="native", payload_root="skills/native/telegram"),
                     _row("weather", "Local forecast")]
        skills = open_skills(page, extensions=installed, sources=sources)
        skills.fail("/api/skill-catalog", "catalog service unavailable")
        page.goto(URL, wait_until="domcontentloaded")
        page.locator('.skills-card[data-skill="telegram"]').wait_for()
        open_view(page, "sources")
        rows = page.locator(".skills-source-row")
        rows.first.wait_for()
        facts = lambda source_id: page.locator(f'[data-source-row="{source_id}"] .skills-source-facts').inner_text()
        page.wait_for_function("document.querySelector('[data-source-row=builtin] .skills-source-facts')?.textContent.includes('installed')")
        assert facts("builtin") == "1 installed"
        for source_id in ("ouroboros", "ouroboros-community", "my-folder"):
            assert "0 skills" not in facts(source_id) and facts(source_id).count("not read") + facts(source_id).count("couldn’t be read") == 1, \
                (source_id, facts(source_id))
        capture(page, browser_name, width, "sources-unread")
        # The catalogue answers: each row counts its own list; Built in still counts what is installed.
        skills.answers["/api/skill-catalog"] = fixture("skill_catalog.json")
        page.locator('[data-source-menu="ouroboros"]').click()
        page.locator("body > .skills-card-menu-dialog:not([data-leaving]) [data-menu-action=refresh]").click()
        page.wait_for_function("document.querySelector('[data-source-row=ouroboros] .skills-source-facts')?.textContent.includes('4 skills')")
        assert "4 skills by 4 authors" in facts("ouroboros-community") and facts("builtin") == "1 installed"
    finally:
        if skills:
            skills.close(browser)


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_the_installed_list_arriving_counts_built_in_and_leaves_an_open_source_menu_on_its_trigger(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        sources = fixture("skill_sources.json")
        for row in sources["sources"]:
            row["confirmed"] = True
        skills = open_skills(page, extensions=[_row("telegram", "Telegram", source="native", payload_root="skills/native/telegram"),
                                               _row("weather", "Local forecast")], sources=sources)
        skills.hold = {"/api/extensions", "/api/state"}
        page.goto(URL, wait_until="domcontentloaded")
        skills.wait_for_request("/api/extensions")
        open_view(page, "sources")
        builtin = "document.querySelector('[data-source-row=builtin] .skills-source-facts')?.textContent.trim()"
        page.wait_for_function(f"{builtin} === 'count not read'")
        # The installed list answers: Built in counts it there and then.
        skills.release("/api/extensions")
        page.wait_for_function(f"{builtin} === '1 installed'")
        # The listing's token fact answers while a source's menu is open: the page paints its cards again, and the
        # source rows keep their nodes, so the menu stays on its ⋮ and Escape returns there.
        page.locator('[data-source-menu="ouroboros"]').click()
        page.evaluate("window.openedFrom = document.querySelector('[data-source-menu=ouroboros]')")
        skills.release("/api/state")
        page.wait_for_function("document.querySelector('.skills-card[data-skill=weather] .skills-submit-hub').dataset.submitDisabled === 'false'")
        assert page.evaluate("openedFrom.isConnected && openedFrom.getAttribute('aria-expanded') === 'true'")
        assert page.locator("body > .skills-card-menu-dialog:not([data-leaving])").is_visible()
        page.keyboard.press("Escape")
        assert page.evaluate("document.activeElement === openedFrom"), "Escape returns to the ⋮ that opened the menu"
    finally:
        if skills:
            skills.close(browser)


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_refresh_on_sources_reads_the_installed_list_again_so_built_in_can_recover_its_count(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        sources = fixture("skill_sources.json")
        for row in sources["sources"]:
            row["confirmed"] = True
        skills = open_skills(page, sources=sources)
        skills.fail("/api/extensions", "installed skills unavailable")
        page.goto(URL, wait_until="domcontentloaded")
        page.wait_for_function("window.skillsView")
        open_view(page, "sources")
        builtin = page.locator('[data-source-row="builtin"] .skills-source-facts')
        builtin.wait_for()
        page.wait_for_timeout(200)
        assert builtin.inner_text() == "count not read", "an unread installed list gives no count"
        # The listing recovers; the page's Refresh on Sources reads it again with the sources and the catalogue.
        skills.set_skills([_row("telegram", "Telegram", source="native", payload_root="skills/native/telegram"), _row("weather", "Local forecast")])
        refresh(page)
        page.wait_for_function("document.querySelector('[data-source-row=builtin] .skills-source-facts').textContent.trim() === '1 installed'")
    finally:
        if skills:
            skills.close(browser)


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_the_first_start_question_names_no_count_its_sources_have_not_given(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        skills = open_skills(page, extensions=[_row("weather", "Local forecast")], sources=fixture("skill_sources.json"))
        skills.fail("/api/skill-catalog", "catalog service unavailable")
        page.goto(URL, wait_until="domcontentloaded")
        page.locator('.skills-card[data-skill="weather"]').wait_for()
        open_view(page, "sources")
        dialog = page.locator(".skills-dialog")
        dialog.wait_for()
        words = dialog.inner_text()
        assert "Skills marked Official by the maintainer" in words and "Skills shared by other people" in words, words
        assert "0 skills" not in words
    finally:
        if skills:
            skills.close(browser)


LONG = ("Reads the local forecast for every place you name, keeps the hourly table for the next three days, warns before "
        "rain or frost reaches a place on your list and says which source each number came from, so a plan made from it "
        "can be checked against the forecast service it trusted.")


def _geometry(page, name: str):
    return page.evaluate("""name => {
        const card = document.querySelector(`.skills-card[data-skill="${name}"]`);
        const box = (selector) => { const node = card.querySelector(selector); return node && node.getBoundingClientRect().toJSON(); };
        const purpose = card.querySelector('.skills-card-purpose');
        return {card: card.getBoundingClientRect().toJSON(), name: box('.skills-card-name'),
            row: box('.skills-card-head-row'), title: box('.skills-head-title'), chip: box('.skills-card-status .skills-chip'),
            toggle: box('.ui-switch-track'), menu: box('.skills-card-menu-trigger'), purpose: box('.skills-card-purpose'),
            clipped: purpose?.hasAttribute('data-fold-clipped'), lines: purpose && purpose.clientHeight / parseFloat(getComputedStyle(purpose).lineHeight),
            whole: !card.querySelector('[data-skill-detail-purpose]')?.hidden};
    }""", name)


def _middle(box):
    return box["top"] + box["height"] / 2


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_menu_and_switch_close_the_name_line_where_the_row_had_the_switch_and_a_purpose_folds_only_when_it_overflows(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        skills = open_skills(page, extensions=[_row("weather", LONG), _row("notes", "Keeps short notes.")])
        skills.answers["/api/skills/lifecycle-queue"] = {"events": [], "active": {
            "id": "disable-notes", "target": "notes", "kind": "disable", "status": "running"}}
        page.goto(URL, wait_until="domcontentloaded")
        page.locator('.skills-card[data-skill="notes"] .skills-card-status .skills-chip').wait_for()
        rows = {name: _geometry(page, name) for name in ("weather", "notes")}
        open_rows(page)
        for name, row in rows.items():
            facts = _geometry(page, name)
            # The press that opens the card moves nothing of its first line but what stands in the page under it.
            for part in ("name", "toggle"):
                assert abs(facts[part]["left"] - row[part]["left"]) <= 0.5 and abs(
                    (facts[part]["top"] - facts["card"]["top"]) - (row[part]["top"] - row["card"]["top"])) <= 0.5, (name, part, row, facts)
            for control in ("toggle", "menu"):
                # On the name's line: its middle within the name's box, never a row of its own under the text.
                assert facts["title"]["top"] - 1 <= _middle(facts[control]) <= facts["title"]["bottom"] + 1, (name, control, facts)
            assert abs(facts["toggle"]["right"] - facts["row"]["right"]) <= 1, ("the switch closes the line at the card's end", facts)
            assert facts["menu"]["right"] <= facts["toggle"]["left"], ("⋮ before it", facts)
            assert facts["purpose"]["top"] >= max(facts["toggle"]["bottom"], facts["menu"]["bottom"]) - 1, facts
            assert abs(facts["purpose"]["width"] - facts["row"]["width"]) <= 1, ("the purpose runs the card's width", facts)
        chip = _geometry(page, "notes")  # a card is as narrow as its column at every width: its chip has a line of its own
        assert chip["chip"]["top"] >= chip["title"]["bottom"] - 1, chip
        long, short = _geometry(page, "weather"), _geometry(page, "notes")
        assert long["clipped"] and round(long["lines"]) == 2, long
        assert not short["clipped"] and not short["whole"], short
        weather = page.locator('.skills-card[data-skill="weather"]')
        weather.locator('.skills-details > summary').click()
        whole = weather.locator('[data-skill-detail-purpose]')
        assert whole.is_visible() and LONG in whole.inner_text(), "Details holds the whole purpose a fold cuts"
        assert no_overflow(page)
        capture(page, browser_name, width, "card-head")
        # A later listing clears the purpose: the card loses it, and the open Details keeps none of its old words.
        skills.set_skills([_row("weather", ""), _row("notes", "Keeps short notes.")])
        refresh(page)
        assert weather.locator(".skills-card-purpose").count() == 0
        assert whole.is_hidden() and whole.evaluate("row => row.textContent.includes('forecast')") is False, \
            "Details drops a purpose the skill no longer has"
    finally:
        if skills:
            skills.close(browser)


@pytest.mark.parametrize("browser_name", ["chromium", "webkit"])
def test_under_a_finger_a_wrapped_name_keeps_the_switch_and_menu_on_its_first_line(skills_browser, browser_name):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        # A phone: a coarse pointer parts a wrapped head's lines by the touch reach (style.css .skills-head-title).
        page = browser.new_context(viewport={"width": 390, "height": 844}, has_touch=True).new_page()
        built_in = {"official": True, "source": {"kind": "builtin", "id": "builtin", "name": "Built in"}}
        skills = open_skills(page, extensions=[
            _row("a_skill_whose_name_is_long_enough_to_wrap", LONG, source="native", payload_root="skills/native/wrap", install=built_in),
            _row("notes", "Keeps short notes.")])
        page.goto(URL, wait_until="domcontentloaded")
        page.locator('.skills-card[data-skill="notes"]').wait_for()
        open_rows(page)
        line = """name => {
            const card = document.querySelector(`.skills-card[data-skill="${name}"]`);
            const box = (selector) => card.querySelector(selector).getBoundingClientRect();
            const title = card.querySelector('.skills-card-name'), height = parseFloat(getComputedStyle(title).lineHeight);
            return {top: box('.skills-card-name').top, height, title: box('.skills-head-title').height,
                middles: ['.ui-switch-track', '.skills-card-menu-trigger'].map((selector) => box(selector).top + box(selector).height / 2)};
        }"""
        wrapped, single = page.evaluate(line, "a_skill_whose_name_is_long_enough_to_wrap"), page.evaluate(line, "notes")
        assert wrapped["title"] > 2.5 * wrapped["height"], ("the head wraps onto parted lines", wrapped)
        for facts in (wrapped, single):
            # Centred on the name's first line: never down in the gap a finger's reach opens between the lines.
            assert all(facts["top"] - 1 <= middle <= facts["top"] + facts["height"] + 1 for middle in facts["middles"]), facts
    finally:
        if skills:
            skills.close(browser)


# A door name and its sign (the shared drawn chevron) as the installed card draws them, read as rendered line boxes:
# each rectangle of the name's words and of the sign, grouped by the line it stands on (a name of mixed scripts gives one
# line several rectangles). `natural` is the one line the name and its sign ask for, read unwrapped; with `fit` the name's column is set to just
# that and three quarters of a pixel (an engine rounds a width down to its layout unit), the tightest a name that fits
# can be given and still be judged with the half pixel the judgement leaves for rounding.
DOOR_LINES = """([skill, dir, fit]) => {
    document.documentElement.dir = dir;
    const button = document.querySelector(`.skills-card[data-skill="${skill}"] button.skills-card-name`), column = button.parentElement;
    const sign = button.querySelector('.ui-door-sign');
    const rects = (node) => { const range = document.createRange(); range.selectNodeContents(node);
        return [...range.getClientRects()].filter(r => r.width > 0).map(r => ({left: r.left, right: r.right, top: r.top, bottom: r.bottom})); };
    const words = () => [...button.querySelectorAll('[data-i18n-authored]')].flatMap(rects);
    const width = (list) => list.reduce((sum, r) => sum + r.right - r.left, 0);
    button.style.whiteSpace = 'nowrap';
    const room = parseFloat(getComputedStyle(sign).marginInlineStart) + width(rects(sign)), natural = width(words()) + room;
    button.style.whiteSpace = '';
    column.style.maxWidth = fit ? `${natural + 0.75}px` : '';
    const lines = [];
    for (const r of [...words(), {...rects(sign).at(-1), sign: true}].sort((a, b) => a.top - b.top)) {
        const middle = (r.top + r.bottom) / 2, line = lines.find(l => middle > l.top && middle < l.bottom);
        if (line) { line.items.push(r); line.bottom = Math.max(line.bottom, r.bottom); } else lines.push({top: r.top, bottom: r.bottom, items: [r]});
    }
    const box = button.getBoundingClientRect(), rtl = dir === 'rtl', last = lines[lines.length - 1];
    const beside = last.items.filter(r => !r.sign), at = last.items.find(r => r.sign);
    const facts = {lines: lines.length, natural, room, column: column.getBoundingClientRect().width, signOnLastLine: Boolean(at),
        wordsBeside: beside.length,
        gap: at && beside.length ? (rtl ? Math.min(...beside.map(r => r.left)) - at.right : at.left - Math.max(...beside.map(r => r.right))) : null,
        start: Math.max(...lines.map(l => rtl ? box.right - Math.max(...l.items.map(r => r.right)) : Math.min(...l.items.map(r => r.left)) - box.left))};
    column.style.maxWidth = '';
    return facts;
}"""
# Names of every length from one letter to past a phone column's three lines (every way a last line can fill, and a
# name that just fits), and names of words and of right-to-left and mixed scripts.
LETTERS = "a_skill_whose_name_is_long_enough_to_wrap" * 3
PHRASES = ("Weekly notes", "Daily research bookmarks", "Project research checklist", "שלום עולם", "مهارة عربية طويلة",
           "Release גרסה 2")


@pytest.mark.parametrize("browser_name", ["chromium", "webkit"])
def test_a_wrapped_name_starts_on_its_reading_side_with_its_arrow_after_it(skills_browser, browser_name):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_context(viewport={"width": 390, "height": 844}, has_touch=True).new_page()
        titles = [LETTERS[:length] for length in range(1, len(LETTERS) + 1)] + list(PHRASES)
        skills = open_skills(page, extensions=[_row(f"door-{index}", "Keeps notes.", title=title) for index, title in enumerate(titles)])
        page.goto(URL, wait_until="domcontentloaded")
        page.locator(f'.skills-card[data-skill="door-{len(titles) - 1}"]').wait_for()
        open_rows(page)  # the name of an open card leads to the skill's sheet and wears the sign; a row's opens the card
        for direction in ("ltr", "rtl"):
            seen, tight = 0, 0
            for index, title in enumerate(titles):
                for fit in (False, True) if title in PHRASES else (False,):
                    facts = page.evaluate(DOOR_LINES, [f"door-{index}", direction, fit])
                    seen = max(seen, facts["lines"])
                    # A name that fits on its column keeps one line; the walk and the fitted names meet names with less
                    # room to spare than a sign and its gap take.
                    if facts["natural"] + 0.5 <= facts["column"]:
                        assert facts["lines"] == 1, ("a name that fits keeps one line", direction, title, fit, facts)
                        tight += facts["column"] - facts["natural"] < facts["room"]
                    # Each line starts at the name's reading start; the sign stands on the last one, a gap after the words.
                    assert facts["signOnLastLine"] and facts["wordsBeside"] and facts["gap"] >= 2 and facts["start"] <= 1, \
                        ("the sign follows the last word on its line", direction, title, fit, facts)
            assert seen >= 3 and tight, ("the walk meets three lines and names that just fit", direction, seen, tight)
    finally:
        if skills:
            skills.close(browser)
