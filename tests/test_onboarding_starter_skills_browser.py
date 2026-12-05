"""The first-run wizard's Skills step through the production wizard (owner 2026-11-21).

Reuses the wizard's static-server/API-boundary fixture: the starter list is the gateway's
`GET /api/onboarding/starter-skills` answer from web/tests/fixtures/skills_v4, and the one atomic
completion carries the owner's ticks and hub trust choices. Nothing installs here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._wizard_walk import step_order, walk
from tests.test_subscription_setup_browser import capture, subscription_ui as subscription_ui

pytestmark = [pytest.mark.ui_browser]
STARTER = json.loads((Path(__file__).resolve().parents[1] / "web/tests/fixtures/skills_v4/onboarding_starter_skills.json")
                     .read_text(encoding="utf-8"))
STEP = '[data-starter-skills="step"]'
ROW = ".skills-starter-row"


def _skills_step(ui, *, answer=STARTER, status=200, width=1360, route=True):
    """Review & start, past Consciousness where offered, onto the Skills step."""
    page = ui["page"]
    page.set_viewport_size({"width": width, "height": 900})
    if route:
        page.route("**/api/onboarding/starter-skills", lambda route: route.fulfill(
            status=status, content_type="application/json", body=json.dumps(answer)))
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_selector("#quick-start-btn:not([hidden])")
    assert "skills" in step_order(page), "a fresh install's setup offers the step"
    page.click("#quick-start-btn")
    if "consciousness" in step_order(page):
        page.wait_for_selector("[data-consciousness-step]")
        page.click("#next-btn")
    page.wait_for_selector(STEP)
    return page


def _settled(page):
    """The step's entrance has ended (it moves cards by a transform while it plays)."""
    page.wait_for_function("""() => document.getAnimations().filter((animation) => animation.animationName === 'skills-starter-arrive')
        .every((animation) => animation.playState !== 'running')""")


def _completion(ui):
    for _ in range(200):
        posted = [payload for path, payload in ui["posts"] if path == "/api/onboarding/complete"]
        if posted:
            return posted
        ui["page"].wait_for_timeout(25)
    return []


def _row(page, item_id):
    return page.locator(f'[data-starter-skill="{item_id}"]')


@pytest.mark.parametrize("width", [1360, 390])
def test_the_step_lists_the_offer_and_the_completion_carries_the_choices(subscription_ui, width):
    ui = subscription_ui
    page = _skills_step(ui, width=width)
    page.wait_for_selector("[data-starter-skill]")
    assert page.locator(".step-title").inner_text() == "Skills"
    assert "Ouroboros starts with the ticked skills; clear any you do not want." in page.locator(".step-header").inner_text()
    assert page.locator(".skills-starter-count").inner_text() == "6 of 10 ticked"
    # A group's head is its name and count only.
    assert page.locator(".skills-starter-group h3").all_inner_texts() == [
        "Built in", "Documents", "Search & research", "More"], "no counts; the categories of one skill close as «More»"
    assert page.locator("[data-starter-skill] input:checked").count() == 6
    # Where a row could not keep one line (a phone), every row takes two: the title on its own line, then the pitch and
    # mark under it; wide, the title and its words share one line.
    assert set(page.locator("[data-starter-skill] strong").evaluate_all("els => els.map((el) => getComputedStyle(el).display)")) == {
        "block" if width < 600 else "inline"}
    # A row has no surface of its own, ticked or not (owner 21.11: «слишком крупные карточки»): the box says it.
    assert set(page.locator("[data-starter-skill]").evaluate_all(
        "rows => rows.map((row) => getComputedStyle(row).backgroundColor + ' ' + getComputedStyle(row).borderTopWidth)")) == {
        "rgba(0, 0, 0, 0) 0px"}
    # Inside a group what works at once leads; what needs a key comes last (here Telegram after Computer control).
    assert page.locator('.skills-starter-group').first.locator('[data-starter-item]').evaluate_all(
        "boxes => boxes.map((box) => box.dataset.starterItem)") == ["builtin/unix_computer_use", "builtin/telegram"]
    telegram = _row(page, "builtin/telegram").inner_text()
    assert "Telegram" in telegram and "Chat with Ouroboros from your phone" in telegram
    assert "Built in" not in telegram and "Official" not in telegram
    # What it lacks shows in a few words; the whole sentence is what a screen reader hears instead.
    assert _row(page, "builtin/telegram").locator(".skills-starter-needs").inner_text() == "· bot token"
    assert _row(page, "builtin/telegram").locator(".skills-starter-needs").get_attribute("aria-hidden") == "true"
    assert _row(page, "builtin/telegram").locator(".skills-starter-sr").text_content() == "Needs a Telegram bot token"
    assert _row(page, "builtin/telegram").locator(".skills-starter-sr").evaluate("el => el.getBoundingClientRect().width") <= 1
    needs = _row(page, "builtin/telegram").locator(".skills-starter-needs")
    pitch = _row(page, "builtin/telegram").locator(".skills-starter-pitch")
    assert needs.evaluate("el => getComputedStyle(el).color") != pitch.evaluate("el => getComputedStyle(el).color")
    assert page.locator('[data-mark="official"], .skills-chip').count() == 0, "where a skill comes from is said once"
    assert page.locator(STEP).inner_text().count("Official") == 1, "where a skill comes from is said once, under the list"
    # Without the catalog's words the card keeps the skill's name and its author's text; a key shows in words.
    assert "unix_computer_use" in _row(page, "builtin/unix_computer_use").inner_text()
    assert _row(page, "ouroboros/perplexity").locator(".skills-starter-needs").inner_text() == "· needs setup"
    assert _row(page, "ouroboros/perplexity").locator(".skills-starter-sr").text_content() == "Uses your OpenRouter API Key"
    assert _row(page, "ouroboros/keenable").locator(".skills-starter-needs").count() == 0
    trust = page.locator(".skills-starter-trust")
    assert trust.inner_text().startswith(
        "Official skills from the Ouroboros hub install without a review; skills from the community are reviewed first.")
    assert trust.locator("[data-starter-trust]").count() == 0, "how they install is one plain line until opened"
    assert "Without review" not in page.locator(STEP).inner_text() and "Review each" not in page.locator(STEP).inner_text()
    capture(page, f"skills-step-{width}")

    page.locator('[data-starter-item="ouroboros/pdf_tools"]').uncheck()
    page.locator('[data-starter-item="ouroboros/perplexity"]').check()
    assert page.locator(".skills-starter-count").inner_text() == "6 of 10 ticked"
    trust.locator("[data-starter-trust-toggle]").click()
    assert trust.locator('[data-starter-trust="ouroboros"][data-trust="trusted"]').get_attribute("aria-pressed") == "true"
    trust.locator('[data-starter-trust="ouroboros-community"][data-trust="trusted"]').click()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    capture(page, f"skills-step-trust-{width}")
    page.click("#next-btn")  # Review & start's Continue goes to Summary
    row = page.locator(ROW)
    row.wait_for()
    assert row.inner_text().replace("\n", " ") == "Skills 6 will install · Change"
    page.click("#next-btn")
    payload = _completion(ui)[0]
    assert payload["starter_skills"] == ["builtin/telegram", "ouroboros/word_tools", "ouroboros/duckduckgo",
                                         "ouroboros/perplexity", "ouroboros/memory-atlas", "ouroboros/anti-slop"]
    assert payload["skill_source_trust"] == {"ouroboros": "trusted", "ouroboros-community": "trusted"}


REPLACED_PITCH = "Fixture: offered from the replaced source"  # synthetic words a test can see arrive


def _viewed(replaced=()):
    """The fixture list with each item's opaque source view (synthetic keys); ``replaced`` items now come from another
    source under the same id, with a visible pitch of their own so a test can wait for that list to be painted."""
    def view(item):
        if item["id"] in replaced:
            return {"source_view": "git:replaced|official", "pitch": REPLACED_PITCH}
        return {"source_view": "builtin|" if item.get("builtin") else "git:shown|official"}
    return {**STARTER, "groups": [{**group, "items": [{**item, **view(item)} for item in group["items"]]}
                                  for group in STARTER["groups"]]}


@pytest.mark.parametrize("width", [1360, 390])
def test_a_tick_whose_source_changed_is_asked_again_and_the_rest_of_the_draft_stays(starter_ui, width):
    """Finish carries the view each tick was shown from. When the host answers that one changed (409
    ``starter_source_changed``, nothing saved), the wizard returns to Skills with exactly that tick cleared and its
    row saying why; the other ticks and the hub trust choice (the adjacent interaction) stay as they were. Ticking it
    again binds the source as it is now, and the next Finish carries it. Chromium and WebKit (``starter_ui``).
    Synthetic list and answers; nothing installs."""
    ui = starter_ui
    page = ui["page"]
    listed = {"answer": _viewed()}
    page.route("**/api/onboarding/starter-skills", lambda route: route.fulfill(
        status=200, content_type="application/json", body=json.dumps(listed["answer"])))
    sent, answers = [], [
        {"status": 409, "json": {"ok": False, "saved": False, "code": "starter_source_changed",
                                 "items": ["ouroboros/duckduckgo"],
                                 "error": "Nothing was saved. Review the skills whose source changed, then finish setup."}},
        {"status": 200, "json": {"ok": True, "runtime_mode": "pro", "restart_required": True}}]

    def complete(route):
        if route.request.method != "POST":
            return route.fallback()
        sent.append(route.request.post_data_json)
        return route.fulfill(**answers.pop(0))

    page.route("**/api/onboarding/complete", complete)
    page = _skills_step(ui, width=width, route=False)
    page.wait_for_selector("[data-starter-skill]")
    _settled(page)
    page.locator('[data-starter-item="ouroboros/pdf_tools"]').uncheck()  # the owner's own edit of the list
    trust = page.locator(".skills-starter-trust")
    trust.locator("[data-starter-trust-toggle]").click()
    trust.locator('[data-starter-trust="ouroboros-community"][data-trust="trusted"]').click()
    listed["answer"] = _viewed(replaced={"ouroboros/duckduckgo"})  # the source behind one tick changes meanwhile
    page.click("#next-btn")
    page.locator(ROW).wait_for()
    page.click("#next-btn")  # Start: the host refuses that one tick, nothing saved

    page.wait_for_selector("[data-starter-recheck]")
    duck = _row(page, "ouroboros/duckduckgo")
    duck.get_by_text(REPLACED_PITCH).wait_for()  # the list read anew after the refusal is the one painted
    assert page.locator(".step-title").inner_text() == "Skills"
    assert "Review the skills whose source changed" in page.locator(".wizard-error").inner_text()
    assert sent[0]["starter_sources"]["ouroboros/duckduckgo"] == "git:shown|official"
    assert not duck.locator("input").is_checked()
    assert duck.locator("[data-starter-recheck]").inner_text() == (
        "The source for this skill changed. Tick it again to install it.")
    assert duck.locator("[data-starter-recheck]").is_visible(), "said in words on the row, never on hover alone"
    assert page.locator("[data-starter-recheck]").count() == 1
    assert not _row(page, "ouroboros/pdf_tools").locator("input").is_checked(), "the owner's own untick stays"
    assert _row(page, "builtin/telegram").locator("input").is_checked(), "an untouched tick stays"
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    capture(page, f"skills-step-recheck-{ui['engine']}-{width}")

    duck.locator("input").check()
    assert page.locator("[data-starter-recheck]").count() == 0
    page.click("#next-btn")
    page.locator(ROW).wait_for()
    page.click("#next-btn")
    for _ in range(200):
        if len(sent) > 1:
            break
        page.wait_for_timeout(25)
    again = sent[1]
    assert "ouroboros/duckduckgo" in again["starter_skills"] and "ouroboros/pdf_tools" not in again["starter_skills"]
    assert again["starter_sources"]["ouroboros/duckduckgo"] == "git:replaced|official"
    assert set(again["starter_sources"]) == set(again["starter_skills"])
    assert again["skill_source_trust"] == {"ouroboros": "trusted", "ouroboros-community": "trusted"}


def test_summary_change_returns_to_the_step_with_the_ticks_kept(subscription_ui):
    ui = subscription_ui
    page = _skills_step(ui)
    page.locator('[data-starter-all="0"]').click()
    page.click("#next-btn")
    page.locator(ROW).wait_for()
    assert "None will install" in page.locator(ROW).inner_text()
    page.locator("[data-starter-change]").click()
    page.wait_for_selector("[data-starter-skill]")
    assert page.locator(".step-title").inner_text() == "Skills"
    assert page.locator("[data-starter-skill] input:checked").count() == 0
    page.locator('[data-starter-item="ouroboros/duckduckgo"]').check()
    page.click("#next-btn")
    page.locator(ROW).wait_for()
    assert "1 will install" in page.locator(ROW).inner_text()
    page.click("#next-btn")
    assert _completion(ui)[0]["starter_skills"] == ["ouroboros/duckduckgo"]


def test_voice_defaults_follow_accounts_but_explicit_choices_reach_start(subscription_ui, tmp_path, monkeypatch):
    from ouroboros.skill_starter import starter_groups
    from tests.test_skill_starter import _HUB_ROW, _stub_hub_snapshots, _voice_entry

    ui = subscription_ui
    # The real projection from bundled manifests and an inert Hub snapshot, in a disposable Settings world.
    rows = [{"id": "builtin", "name": "Built in", "kind": "builtin", "trust": "trusted", "confirmed": True}]
    hub_voice = {**_voice_entry("fixture_voice", ["OPENAI_API_KEY", "VOICE_REGION"]), "title": "Fixture voice"}
    _stub_hub_snapshots(monkeypatch, {tmp_path: [hub_voice]})
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: {"OPENAI_API_KEY": "fixture-saved-openai-key"})
    answer = starter_groups(tmp_path, rows=[*rows, _HUB_ROW], repo_dir=repo)
    ui["bootstrap"]["initialState"]["openaiKey"] = ui["bootstrap"]["secretPlaceholder"]
    page = _skills_step(ui, answer=answer, width=980)
    openai = _row(page, "builtin/openai_realtime").locator("input")
    gemini = _row(page, "builtin/gemini_live").locator("input")
    grok = _row(page, "builtin/grok_realtime").locator("input")
    uncertain = _row(page, "ouroboros/fixture_voice").locator("input")
    openai.wait_for()
    assert openai.is_checked() and not gemini.is_checked() and not grok.is_checked() and not uncertain.is_checked()
    capture(page, "starter-voice-saved-key")
    gemini.check()  # manual on, even without a key

    def edit_openai(value):
        walk(page, "skills", "accounts")
        field = page.locator("#openai-key")
        if not field.is_visible():
            page.locator('[data-collapse="api-access"] > summary').click()
        field.fill(value)
        page.click("#quick-start-btn")
        if "consciousness" in step_order(page):
            page.wait_for_selector("[data-consciousness-step]")
            page.click("#next-btn")
        openai.wait_for()

    edit_openai("")
    assert not openai.is_checked() and gemini.is_checked()
    capture(page, "starter-voice-key-cleared")
    edit_openai("fixture-new-openai-key")
    assert openai.is_checked() and gemini.is_checked() and not uncertain.is_checked()
    openai.uncheck()  # manual off beats the key, even if Accounts changes it again
    uncertain.check()
    edit_openai("fixture-replaced-openai-key")
    assert not openai.is_checked() and gemini.is_checked() and uncertain.is_checked()
    page.click("#next-btn")
    page.locator(ROW).wait_for()
    page.click("#next-btn")
    posted = _completion(ui)[0]
    assert posted["OPENAI_API_KEY"] == "fixture-replaced-openai-key"
    assert {item for item in posted["starter_skills"] if item in {
        "builtin/gemini_live", "builtin/grok_realtime", "builtin/openai_realtime"}} == {"builtin/gemini_live"}
    assert "ouroboros/fixture_voice" in posted["starter_skills"]


def test_untick_all_installs_nothing_and_an_unreadable_list_keeps_the_host_default(subscription_ui):
    ui = subscription_ui
    page = _skills_step(ui)
    page.locator('[data-starter-all="0"]').click()
    assert page.locator(".skills-starter-count").inner_text() == "0 of 10 ticked"
    page.click("#next-btn")
    page.locator(ROW).wait_for()
    page.click("#next-btn")
    assert _completion(ui)[0]["starter_skills"] == []

    ui["posts"].clear()
    page = ui["new_page"]()
    ui["page"] = page
    page = _skills_step(ui, answer={"error": "starter list unavailable"}, status=503)
    page.wait_for_function("document.querySelector('[data-starter-skills=\"step\"]').textContent.includes('couldn’t be read')")
    assert "Ouroboros installs the recommended skills after it starts" in page.locator(STEP).inner_text()
    capture(page, "skills-step-unreadable")
    page.click("#next-btn")
    assert "The recommended set" in page.locator(ROW).inner_text()
    page.click("#next-btn")
    payload = _completion(ui)[0]
    assert "starter_skills" not in payload and "skill_source_trust" not in payload, "the host's default list stays"


def _fresh_offer():
    import copy
    answer = copy.deepcopy(STARTER)
    answer['groups'] = [{**group, 'items': [item for item in group['items'] if item.get('builtin')]}
                        for group in answer['groups']]
    answer['groups'] = [group for group in answer['groups'] if group['items']]
    for source in answer['sources']:
        if source['kind'] == 'hub':
            source['state'] = 'reading'
    return answer


@pytest.fixture(params=['chromium', 'webkit'])
def starter_ui(request, monkeypatch):
    # Select inside the isolated test process: the safe launcher strips this
    # optional harness setting from the caller's environment.
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')
    ui['engine'] = request.param
    return ui


@pytest.mark.parametrize('width,theme', [(width, theme) for width in (1280, 390) for theme in ('light', 'dark')])
def test_the_hub_arrives_on_the_step_keeping_ticks_focus_and_place(starter_ui, width, theme):
    """The hub's skills join the list while the person is on it: their ticks, the focused box and the row being read
    stay where they were, and the newcomers join without a second entrance (DESIGN principle 6)."""
    ui = starter_ui
    page = ui['page']
    page.set_viewport_size({'width': width, 'height': 900})
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
    pending = []
    reads = []

    def offer(route):
        reads.append(route.request.url)
        if len(reads) == 1:
            route.fulfill(content_type='application/json', body=json.dumps(_fresh_offer()))
        else:
            pending.append(route)

    page.route('**/api/onboarding/starter-skills', offer)
    page = _skills_step(ui, width=width, route=False)
    step = page.locator(STEP)
    assert 'Reading the Ouroboros hub…' in step.inner_text()
    assert 'default starter list once it can read the hub' in step.inner_text()
    page.locator('[data-starter-item="builtin/telegram"]').uncheck()
    _settled(page)
    box = page.locator('[data-starter-item="builtin/unix_computer_use"]')
    box.focus()
    page.evaluate("window.scrollTo(0, 60)")
    anchor = page.evaluate("() => document.querySelector('[data-starter-skill=\"builtin/unix_computer_use\"]').getBoundingClientRect().top")
    engine = ui['engine']
    capture(page, f'skills-{engine}-{width}-{theme}-reading')
    for _ in range(200):
        if pending:
            break
        page.wait_for_timeout(25)
    assert pending
    pending.pop(0).fulfill(content_type='application/json', body=json.dumps(STARTER))
    page.locator('[data-starter-item="ouroboros/duckduckgo"]').wait_for()
    assert not page.locator('[data-starter-item="builtin/telegram"]').is_checked()
    assert page.locator('[data-starter-item="ouroboros/duckduckgo"]').is_checked()
    assert 'Reading the Ouroboros hub' not in step.inner_text()
    assert page.evaluate("document.activeElement?.dataset.starterItem") == 'builtin/unix_computer_use', 'focus stays'
    top = page.evaluate("() => document.querySelector('[data-starter-skill=\"builtin/unix_computer_use\"]').getBoundingClientRect().top")
    assert abs(top - anchor) <= 1, (anchor, top)
    assert page.locator('.skills-starter-list[data-arrive]').count() == 0, 'the hub brings no second entrance'
    assert page.locator('.skills-starter-trust').inner_text().startswith('Official skills from the Ouroboros hub install without a review')
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    capture(page, f'skills-{engine}-{width}-{theme}-ready')
    page.click('#next-btn')
    page.locator(ROW).wait_for()
    page.click('#next-btn')
    assert _completion(ui)[0]['starter_skills'] == ['ouroboros/pdf_tools', 'ouroboros/word_tools',
                                                   'ouroboros/duckduckgo', 'ouroboros/memory-atlas', 'ouroboros/anti-slop']


@pytest.mark.parametrize('changed', [False, True])
def test_finish_while_hub_is_reading_uses_defaults_only_if_ticks_untouched(starter_ui, changed):
    ui = starter_ui
    page = _skills_step(ui, answer=_fresh_offer(), width=390)
    if changed:
        page.locator('[data-starter-all="0"]').click()
    else:
        assert 'default starter list once it can read the hub' in page.locator(STEP).inner_text()
    page.click('#next-btn')
    page.locator(ROW).wait_for()
    if not changed:
        assert 'default starter list once it can read the hub' in page.locator(ROW).inner_text()
    page.click('#next-btn')
    payload = _completion(ui)[0]
    if changed:
        assert payload['starter_skills'] == []
    else:
        assert 'starter_skills' not in payload
    assert payload['skill_source_trust'] == {'ouroboros': 'trusted', 'ouroboros-community': 'review'}


# Each text command of the step and of Summary: its box, and how far a press lands on it along each axis through its
# centre (elementFromPoint in 1px steps), which counts a reach the command draws beyond its box.
TEXT_COMMANDS = """() => [...document.querySelectorAll('[data-starter-all], [data-starter-trust-toggle], [data-starter-change]')]
    .filter((el) => el.getClientRects().length).map((el) => {
        el.scrollIntoView({block: 'center'});
        const r = el.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2;
        const run = (dx, dy) => Array.from({length: 81}, (_, i) => document.elementFromPoint(x + dx * (i - 40), y + dy * (i - 40)))
            .filter((hit) => hit === el || el.contains(hit)).length;
        return {text: el.textContent.trim(), box: [r.width, r.height], reach: [run(1, 0), run(0, 1)]};
    })"""
ROOM = """() => { const probe = document.body.appendChild(document.createElement('i'));
    probe.style.background = 'var(--bg-primary)'; const room = getComputedStyle(probe).backgroundColor; probe.remove();
    return [getComputedStyle(document.body).backgroundColor, getComputedStyle(document.querySelector('.wizard-footer')).backgroundColor, room]; }"""


@pytest.mark.parametrize('touch,theme', [(True, 'dark'), (True, 'light'), (False, 'dark')])
def test_setup_stands_on_the_room_and_a_finger_reaches_every_text_command(starter_ui, touch, theme):
    """Setup's page is the room the app opens on, in either theme, and under a finger Tick all, Untick all, Change and
    Hide are each a target at least the touch minimum each way (#4371 item 8, owner 27.11.2026): the bulk pair and
    Summary's Change as boxes of their own (the pair wraps under a long translation), How they install's Change and
    Hide through the shared reach, which keeps their sentence. A mouse keeps them words of their own size."""
    ui = starter_ui
    options = {'viewport': {'width': 390, 'height': 900}, 'has_touch': touch}
    if touch and ui['engine'] == 'chromium':
        options['is_mobile'] = True
    ui['page'] = ui['new_page'](**options)
    ui['page'].add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
    page = _skills_step(ui, width=390)
    page.wait_for_selector('[data-starter-skill]')
    _settled(page)
    assert page.evaluate("matchMedia('(pointer: coarse)').matches") is touch
    body, footer, room = page.evaluate(ROOM)  # the page, and the pinned footer laid over the card on the same room
    assert body == footer == room, (theme, body, footer, room)
    minimum = page.evaluate("parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min'))")
    page.locator('[data-starter-trust-toggle]').click()
    commands = page.evaluate(TEXT_COMMANDS)
    capture(page, f"setup-commands-{ui['engine']}-{'touch' if touch else 'mouse'}-{theme}")
    if touch:  # a long translation wraps the pair inside the step instead of widening the page
        wrapped = page.evaluate("""() => { const bulk = document.querySelector('.skills-starter-bulk');
            bulk.querySelectorAll('button').forEach((button) => { button.textContent = 'Alle Skills dieser Liste auswählen'; });
            const list = document.querySelector('.skills-starter-list').getBoundingClientRect(), r = bulk.getBoundingClientRect();
            return {inside: r.left >= list.left - 0.5 && r.right <= list.right + 0.5,
                    lines: new Set([...bulk.querySelectorAll('button')].map((b) => Math.round(b.getBoundingClientRect().top))).size,
                    sideways: document.scrollingElement.scrollWidth > innerWidth}; }""")
        assert wrapped == {'inside': True, 'lines': 2, 'sideways': False}, wrapped
    page.click('#next-btn')
    page.locator(ROW).wait_for()
    commands += page.evaluate(TEXT_COMMANDS)
    assert [command['text'] for command in commands] == ['Tick all', 'Untick all', 'Hide', 'Change'], commands
    for command in commands:
        if touch:
            assert min(command['reach']) >= minimum - 1, (command, minimum)
        else:
            assert max(command['box'][1], command['reach'][1]) < minimum, (command, minimum)


# A trust choice's point just inside its top edge, on its flat top, as near Hide as the choice reaches: where Hide's
# reach under a finger would first lie over it. Hide stays centred so the choices under it are on the screen.
TRUST_EDGE = """([source, trust]) => { const hide = document.querySelector('[data-starter-trust-toggle]');
    hide.scrollIntoView({block: 'center'});
    const h = hide.getBoundingClientRect(), pill = document.querySelector(`[data-starter-trust="${source}"][data-trust="${trust}"]`);
    const r = pill.getBoundingClientRect(), flat = r.height / 2;
    return [Math.min(r.right - flat, Math.max(r.left + flat, h.x + h.width / 2)), r.top + 2]; }"""
TRUST_NOW = """([source, trust]) => ({open: document.querySelector('[data-starter-trust-toggle]')?.getAttribute('aria-expanded'),
    chosen: document.querySelector(`[data-starter-trust="${source}"][data-trust="${trust}"]`)?.getAttribute('aria-pressed') ?? null})"""
TRUST_STATES = {'suggested': {}, 'both reviewed': {'ouroboros': 'review'}, 'both trusted': {'ouroboros-community': 'trusted'}}


@pytest.mark.parametrize('direction', ['ltr', 'rtl'])
def test_a_finger_on_a_trust_choice_chooses_it_and_the_choices_stay_open(starter_ui, direction):
    """How they install keeps Change and Hide in its sentence with the shared reach (#4371 item 8, owner 27.11.2026),
    and that reach never lies over the choices under the sentence: a tap just inside the top of a choice, nearest Hide,
    chooses it and leaves the choices open, in each trust state (each moves Hide along the sentence), on a small phone,
    a phone and a tablet held both ways, and once right to left."""
    ui = starter_ui
    options = {'viewport': {'width': 820, 'height': 1180}, 'has_touch': True}
    if ui['engine'] == 'chromium':
        options['is_mobile'] = True
    ui['page'] = ui['new_page'](**options)
    page = _skills_step(ui, width=820)
    page.wait_for_selector('[data-starter-skill]')
    _settled(page)
    if direction == 'rtl':
        page.evaluate("document.documentElement.dir = 'rtl'")
    toggle = page.locator('[data-starter-trust-toggle]')
    toggle.click()
    sizes = [(820, 1180)] if direction == 'rtl' else [(320, 568), (390, 844), (844, 390), (820, 1180), (1180, 820)]
    missed = []
    for width, height in sizes:
        page.set_viewport_size({'width': width, 'height': height})
        for state, chosen in TRUST_STATES.items():
            wanted = {'ouroboros': 'trusted', 'ouroboros-community': 'review', **chosen}
            for source in wanted:
                for row, trust in wanted.items():  # the state, chosen at the choices' centres
                    if toggle.get_attribute('aria-expanded') != 'true':
                        toggle.click()
                    if page.evaluate(TRUST_NOW, [row, trust])['chosen'] != 'true':
                        page.locator(f'[data-starter-trust="{row}"][data-trust="{trust}"]').click()
                other = 'review' if wanted[source] == 'trusted' else 'trusted'
                x, y = page.evaluate(TRUST_EDGE, [source, other])
                page.touchscreen.tap(x, y)
                page.evaluate("() => new Promise((done) => requestAnimationFrame(() => done()))")
                if page.evaluate(TRUST_NOW, [source, other]) != {'open': 'true', 'chosen': 'true'}:
                    missed.append((width, height, state, source, other, page.evaluate(TRUST_NOW, [source, other])))
        if (width, height) == (820, 1180):
            capture(page, f"setup-trust-tap-{ui['engine']}-{direction}")
    assert not missed, missed


def test_a_fields_words_follow_the_pointer_at_every_window_width(starter_ui):
    """A field's words read at the body size under a mouse however narrow the window, and at the 16 px a phone does not
    zoom into under a finger (#4371 item 2, owner 27.11.2026): measured where the size is computed, on the connection
    card's token field (a shared .ui-control), across the old 640 px step, so a later rule cannot undo it unseen."""
    ui = starter_ui
    sizes = {}
    for pointer in ('mouse', 'touch'):
        options = {'viewport': {'width': 600, 'height': 900}, 'has_touch': pointer == 'touch'}
        if pointer == 'touch' and ui['engine'] == 'chromium':
            options['is_mobile'] = True
        ui['page'] = ui['new_page'](**options)
        page = _skills_step(ui, answer=_with_card(), width=600)
        page.locator('.skills-connection [data-connection-toggle]').click()
        field = page.locator('.skills-connection [data-connection-token]')
        for width in (600, 640, 641):
            page.set_viewport_size({'width': width, 'height': 900})
            sizes[(pointer, width)] = field.evaluate('el => getComputedStyle(el).fontSize')
    assert sizes == {(pointer, width): size for pointer, size in (('mouse', '14px'), ('touch', '16px'))
                     for width in (600, 640, 641)}, sizes


# A point just inside the upper Change's lower edge, where the two commands' columns meet if they do.
SUMMARY_EDGE = """() => { const cmds = [...document.querySelectorAll('[data-starter-change]')]; cmds[0].scrollIntoView({block: 'center'});
    const [a, b] = cmds.map((el) => el.getBoundingClientRect()), left = Math.max(a.left, b.left), right = Math.min(a.right, b.right);
    return [left < right ? (left + right) / 2 : a.x + a.width / 2, a.bottom - 2]; }"""


def test_summary_gives_each_rows_change_a_finger_target_of_its_own(starter_ui):
    """With a connection draft Summary has two rows that end in Change, one line apart where the window is wide (a
    tablet, a phone held sideways): under a finger each is a target of its own, the touch minimum each way, and a tap
    just inside the upper one's lower edge is the upper one's (#4371 item 8, owner 27.11.2026). The case above keeps
    the one-row Summary."""
    ui = starter_ui
    options = {'viewport': {'width': 820, 'height': 1180}, 'has_touch': True}
    if ui['engine'] == 'chromium':
        options['is_mobile'] = True
    ui['page'] = ui['new_page'](**options)
    page = _skills_step(ui, answer=_with_card(), width=820)
    card = page.locator('.skills-connection')
    card.locator('[data-connection-toggle]').click()
    card.locator('[data-connection-token]').fill(TOKEN)  # a draft: Summary names it without a check
    minimum = page.evaluate("parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min'))")
    page.evaluate("""() => { window.changed = []; document.addEventListener('click', (event) => window.changed.push(
        [...document.querySelectorAll('[data-starter-change]')].indexOf(event.target.closest('[data-starter-change]'))), true); }""")
    for width, height in ((820, 1180), (1180, 820), (844, 390)):
        page.set_viewport_size({'width': width, 'height': height})
        page.click('#next-btn')
        page.locator('[data-starter-change]').nth(1).wait_for()
        commands = page.evaluate(TEXT_COMMANDS)
        assert [command['text'] for command in commands] == ['Change', 'Change'], commands
        for command in commands:
            assert min(command['reach']) >= minimum - 1, (width, command, minimum)
        if width == 820:
            capture(page, f"setup-summary-two-rows-{ui['engine']}")
        page.touchscreen.tap(*page.evaluate(SUMMARY_EDGE))
        page.wait_for_selector('[data-starter-skill]')  # Change opens the step again
        assert page.evaluate('window.changed.at(-1)') == 0, (width, page.evaluate('window.changed'))


def test_the_step_still_polls_after_five_minutes_in_earlier_setup(starter_ui):
    ui = starter_ui
    page = ui['page']
    page.set_default_timeout(60_000)
    page.set_viewport_size({'width': 390, 'height': 900})
    page.add_init_script("""
        const actualNow = Date.now;
        window.setupElapsed = 0;
        Date.now = () => actualNow() + window.setupElapsed;
    """)
    reads = []

    def offer(route):
        reads.append(route.request.url)
        route.fulfill(content_type='application/json', body=json.dumps(_fresh_offer() if len(reads) == 1 else STARTER))

    page.route('**/api/onboarding/starter-skills', offer)
    page.goto(ui['url'] + '/onboarding', wait_until='networkidle', timeout=120_000)
    page.locator('#quick-start-btn:not([hidden])').wait_for()
    assert len(reads) == 1
    page.evaluate('window.setupElapsed = 300_000')
    page.locator('#quick-start-btn').click()
    if 'consciousness' in step_order(page):
        page.wait_for_selector('[data-consciousness-step]')
        page.click('#next-btn')
    step = page.locator(STEP)
    step.wait_for()
    assert 'Reading the Ouroboros hub' in step.inner_text()
    page.wait_for_function("document.querySelector('.skills-starter-count')?.textContent === '6 of 10 ticked'")
    assert len(reads) == 2
    assert 'Reading the Ouroboros hub' not in step.inner_text()
    assert page.locator('[data-starter-item="ouroboros/duckduckgo"]').is_checked()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    capture(page, f"skills-{ui['engine']}-390-r2-delayed-step")


ARRIVAL = """() => [...document.querySelectorAll('.skills-starter-group h3, .skills-starter-group .skills-starter-skill')].map((el) => {
    const style = getComputedStyle(el);
    return {name: style.animationName, delay: parseFloat(style.animationDelay) * (style.animationDelay.endsWith('ms') ? 1 : 1000),
            duration: parseFloat(style.animationDuration) * (style.animationDuration.endsWith('ms') ? 1 : 1000),
            column: Math.round(el.getBoundingClientRect().left)};
})"""


@pytest.mark.parametrize('motion', ['no-preference', 'reduce'])
def test_the_cards_arrive_once_per_entry_and_not_under_reduced_motion(starter_ui, motion):
    """Entering the step plays one short staggered entrance (each row comes on the sheet curve a beat after the one
    above it in its own column, so both columns start at once and build at one pace, 700 ms in all); its boxes answer
    at once; a repaint never plays it again, leaving and coming back does. Under reduced motion the list stands as it
    ends."""
    ui = starter_ui
    ui['page'].emulate_media(reduced_motion=motion)
    page = _skills_step(ui)
    page.wait_for_selector('[data-starter-skill]')
    page.locator('[data-starter-item="ouroboros/keenable"]').check()  # during the entrance: usable at once
    assert page.locator('[data-starter-item="ouroboros/keenable"]').is_checked()
    arrival = page.evaluate(ARRIVAL)
    if motion == 'reduce':
        assert {card['name'] for card in arrival} == {'none'}, arrival
    else:
        assert {card['name'] for card in arrival} == {'skills-starter-arrive'}, arrival
        columns = {}
        for card in arrival:
            columns.setdefault(card['column'], []).append(card['delay'])
        for delays in columns.values():  # each column from the start, at one beat
            assert delays[0] == 0 and delays == sorted(delays) and (len(delays) < 2 or delays[1] == 30), columns
        assert max(card['delay'] + card['duration'] for card in arrival) <= 701, arrival
    page.locator('[data-starter-all="1"]').click()  # a repaint: the entrance is not played again
    assert page.locator('.skills-starter-list[data-arrive]').count() == 0
    assert {card['name'] for card in page.evaluate(ARRIVAL)} == {'none'}
    page.click('#next-btn')
    page.locator(ROW).wait_for()
    page.locator('[data-starter-change]').click()  # entering again plays it again (unless motion is reduced)
    page.wait_for_selector('[data-starter-skill]')
    assert page.locator('.skills-starter-list[data-arrive]').count() == 1
    assert {card['name'] for card in page.evaluate(ARRIVAL)} == ({'none'} if motion == 'reduce' else {'skills-starter-arrive'})


CARD = {  # the Telegram skill's declared connection card as the host carries it on its starter item
    "skill": "telegram", "token": "botToken",
    "pairing": {"link": "https://t.me/{username}?start={code}",
                "hint": "Scan it with your phone\u2019s camera, then press Start in Telegram.",
                "note": "You can finish setup now; the bot answers once Ouroboros starts."},
    "title": "Phone via Telegram", "pitch": "Write to Ouroboros and get its results on your phone",
    "steps": [{"text": "Open @BotFather in Telegram", "link": "https://t.me/BotFather", "action": "Open @BotFather"},
              {"text": "Send /newbot"}, {"text": "Choose a name, then a username ending in \u201cbot\u201d"},
              {"text": "BotFather replies with a token: paste it here and press Check"}],
    "options": [{"key": "TELEGRAM_NOTIFY_TASKS", "label": "Send results and errors of work here", "on": "on", "off": "off",
                 "new_connection": True, "store": "skill_settings", "route": "settings/save"}],
}
TOKEN = "123456789:AAF-browser-test-placeholder-token"


def _with_card():
    import copy
    answer = copy.deepcopy(STARTER)
    for group in answer["groups"]:
        for item in group["items"]:
            if item["id"] == "builtin/telegram":
                item["connection"] = CARD
    return answer


@pytest.mark.parametrize("width", [1360, 390])
def test_the_connection_card_checks_a_token_draws_its_qr_and_rides_the_completion(subscription_ui, width):
    """A skill's declared card leads the step; Connect opens its steps and token field; a checked token shows the QR of
    the link with a code made in the page, the account and the link for this device; the completion carries the token,
    the same code and the option as `connections`, apart from the settings (owner 21.11, 3A)."""
    ui = subscription_ui
    page = ui["page"]
    checks = []

    def identity(route):
        checks.append(json.loads(route.request.post_data))
        answer = {"ok": True, "username": "my_ouro_bot"} if len(checks) > 1 else {"ok": False, "cause": "refused"}
        route.fulfill(content_type="application/json", body=json.dumps(answer))

    page.route("**/api/onboarding/connection/identity", identity)
    page = _skills_step(ui, answer=_with_card(), width=width)
    card = page.locator(".skills-connection")
    card.wait_for()
    assert card.locator("[data-starter-item]").get_attribute("data-starter-item") == "builtin/telegram"
    assert page.locator('.skills-starter-groups [data-starter-item="builtin/telegram"]').count() == 0, "its skill leaves its group"
    assert page.locator(".skills-starter-count").inner_text() == "6 of 10 ticked"
    card.locator("[data-connection-toggle]").click()
    assert card.locator('a[href="https://t.me/BotFather"]').is_visible()
    field = card.locator("[data-connection-token]")
    field.fill("123:wrong")
    card.locator("[data-connection-check]").click()
    card.locator('[data-connection-status="refused"]').wait_for()
    assert card.locator('[data-connection-status="refused"]').inner_text() == "Telegram did not accept this token; it is not saved."
    assert card.locator("svg").count() == 0
    field.fill(TOKEN)
    field.press("Enter")
    card.locator(".skills-connection-qr svg").wait_for()
    link = card.locator("[data-connection-link]").get_attribute("href")
    assert link.startswith("https://t.me/my_ouro_bot?start=") and len(link.split("start=")[1]) == 32, link
    assert card.locator("[data-connection-account]").inner_text() == "@my_ouro_bot"
    assert "You can finish setup now; the bot answers once Ouroboros starts." in card.inner_text()
    # The field fits its card at every width (the button moves under it on a phone); a long token ends in an ellipsis.
    assert field.evaluate("el => el.getBoundingClientRect().right <= el.closest('.skills-connection').getBoundingClientRect().right + 0.5")
    assert field.evaluate("el => getComputedStyle(el).textOverflow") == "ellipsis"
    assert card.locator('[data-connection-option="TELEGRAM_NOTIFY_TASKS"]').is_checked()
    assert checks == [{"skill": "telegram", "token": "123:wrong"}, {"skill": "telegram", "token": TOKEN}]
    assert page.evaluate("document.activeElement?.dataset.connectionToken") == "", "the field keeps focus through its repaint"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    capture(page, f"skills-connection-{width}")
    page.click("#next-btn")
    page.locator(ROW).first.wait_for()
    assert "Phone via Telegram @my_ouro_bot · Change" in page.locator('[data-starter-skills="row"]').inner_text().replace("\n", " ")
    page.click("#next-btn")
    payload = _completion(ui)[0]
    code = link.split("start=")[1]
    assert payload["connections"] == {"telegram": {"fields": {"botToken": TOKEN}, "code": code,
                                                   "options": {"TELEGRAM_NOTIFY_TASKS": "on"}}}
    assert not any(key.startswith("TELEGRAM_") for key in payload), "nothing of the card in the settings part"


def test_a_check_answering_after_the_step_was_left_arms_no_code_and_names_no_account(subscription_ui):
    """A pairing code rides only with a QR the page painted: a check that answers once the person went on to Summary
    leaves the token alone, and Summary names no account (rv2 C1); the case above pins the painted direction."""
    ui = subscription_ui
    held = []
    ui["page"].route("**/api/onboarding/connection/identity", lambda route: held.append(route))
    page = _skills_step(ui, answer=_with_card(), width=390)
    card = page.locator(".skills-connection")
    card.locator("[data-connection-toggle]").click()
    field = card.locator("[data-connection-token]")
    field.fill(TOKEN)
    field.press("Enter")
    card.locator('[data-connection-status="checking"]').wait_for()
    page.click("#next-btn")
    summary = page.locator('[data-starter-skills="row"]')
    summary.wait_for()
    held[0].fulfill(content_type="application/json", body=json.dumps({"ok": True, "username": "my_ouro_bot"}))
    summary.get_by_text("Token checked · QR not shown yet").wait_for()
    assert "@my_ouro_bot" not in summary.inner_text()
    assert not page.locator("[data-connection-link], .skills-connection-qr").count()
    page.click("#next-btn")
    assert _completion(ui)[0]["connections"]["telegram"] == {"fields": {"botToken": TOKEN}}


def test_editing_a_checked_token_takes_its_qr_off_at_once_and_keeps_the_field(subscription_ui):
    """The old bot's QR and link leave as soon as the token changes, the field keeping its value, focus and caret; back
    at the checked token its QR shows again (rv2 C6)."""
    ui = subscription_ui
    ui["page"].route("**/api/onboarding/connection/identity", lambda route: route.fulfill(
        content_type="application/json", body=json.dumps({"ok": True, "username": "former_bot"})))
    page = _skills_step(ui, answer=_with_card(), width=390)
    card = page.locator(".skills-connection")
    card.locator("[data-connection-toggle]").click()
    field = card.locator("[data-connection-token]")
    field.fill(TOKEN)
    field.press("Enter")
    card.locator(".skills-connection-qr svg").wait_for()
    field.press("End")
    field.press("8")
    assert not card.locator("[data-connection-link], .skills-connection-qr").count()
    field.press("9")
    assert field.input_value() == TOKEN + "89"
    assert page.evaluate("document.activeElement?.dataset.connectionToken") == "", "the field keeps focus"
    field.press("Backspace")
    field.press("Backspace")
    card.locator(".skills-connection-qr svg").wait_for()
    assert "@former_bot" in card.locator("[data-connection-link]").inner_text()
    assert field.input_value() == TOKEN
    assert page.evaluate("document.activeElement?.dataset.connectionToken") == "", "and through the repaint that shows it"


def test_without_a_declared_card_the_skill_stays_a_row_and_nothing_rides(subscription_ui):
    ui = subscription_ui
    page = _skills_step(ui)
    page.wait_for_selector("[data-starter-skill]")
    assert page.locator(".skills-connection").count() == 0
    assert page.locator(".skills-starter-group").first.locator('[data-starter-item="builtin/telegram"]').count() == 1
    page.click("#next-btn")
    page.locator(ROW).first.wait_for()
    page.click("#next-btn")
    assert "connections" not in _completion(ui)[0]
