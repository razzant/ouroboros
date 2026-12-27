"""The Skills step of first-run setup and its rows on Review, through the production page (owner 2026-11-21).

Reuses the static-server/API-boundary fixture: the starter list is the gateway's
`GET /api/onboarding/starter-skills` answer from web/tests/fixtures/skills_v4, and the one atomic
completion carries the owner's ticks. The page opens on an install that already has a key, so the walk
needs nothing of the sign-in step's own face. Nothing installs here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._wizard_walk import at_step, press_step, walk
from tests.test_subscription_setup_browser import capture, subscription_ui as subscription_ui

pytestmark = [pytest.mark.ui_browser]
STARTER = json.loads((Path(__file__).resolve().parents[1] / "web/tests/fixtures/skills_v4/onboarding_starter_skills.json")
                     .read_text(encoding="utf-8"))
STEP = '[data-starter-skills="step"]'
ROW = '[data-starter-skills="row"] .review-row'


def _skills_step(ui, *, answer=STARTER, status=200, width=1360, height=900, route=True, before=lambda: None):
    """Onto the Skills step of an install that already thinks."""
    page = ui["page"]
    page.set_viewport_size({"width": width, "height": height})
    if route:
        page.route("**/api/onboarding/starter-skills", lambda route: route.fulfill(
            status=status, content_type="application/json", body=json.dumps(answer)))
    ui["bootstrap"]["freshInstall"] = False
    ui["bootstrap"]["initialState"].update(openrouterKey=ui["bootstrap"]["secretPlaceholder"], mainModel="z-ai/glm-5.3", automaticModels=[])
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_function("() => document.querySelector('.wizard-step[data-step=\"skills\"]')?.disabled === false")
    before()
    press_step(page, "skills")
    page.wait_for_selector(STEP)
    return page


def _review(page):
    """Continue twice: Limits, then Review."""
    walk(page, "skills", "summary")
    page.locator(ROW).first.wait_for()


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
    _settled(page)
    assert page.locator(".step-title").inner_text() == "What I start with"
    assert page.locator(".step-copy").inner_text() == "Untick what you don\u2019t need.", "no phone is spoken of without a card for one"
    assert page.locator(".skills-starter-count").inner_text() == "6 of 10 on"
    assert page.locator(".skills-starter-group h3").all_inner_texts() == [
        "Built in", "Documents", "Search & research", "More", "Need a key or an account"]
    assert page.locator("[data-starter-skill] input:checked").count() == 6
    pitch = _row(page, "ouroboros/perplexity").locator(".skills-starter-pitch")
    needs = _row(page, "ouroboros/perplexity").locator(".skills-starter-needs")
    assert needs.text_content() == "Uses your OpenRouter API Key"
    line = page.locator(".skills-starter-line")
    if width < 720:  # a phone has no hand to point with: every name says what it does under it, one column
        assert pitch.is_visible() and needs.is_visible()
        assert len(set(page.locator("[data-starter-skill]").evaluate_all("rows => rows.map((row) => Math.round(row.getBoundingClientRect().left))"))) == 1
        assert line.inner_text() == "Official ones install at once, the community\u2019s after a review."
    else:  # names in columns, all of them in sight; the row's accessible text keeps the rest
        assert max(pitch.bounding_box()["width"], needs.bounding_box()["width"]) <= 1
        assert len(set(page.locator("[data-starter-skill]").evaluate_all("rows => rows.map((row) => Math.round(row.getBoundingClientRect().left))"))) == 3
        body = page.locator(".sheet-body")
        assert body.evaluate("el => el.scrollHeight - el.clientHeight") <= 1, "nothing to scroll to"
        _row(page, "ouroboros/perplexity").hover()
        assert "Uses your OpenRouter API Key" in line.inner_text()
        page.mouse.move(5, 5)
        assert line.inner_text().startswith("Official ones install at once")
        page.locator('[data-starter-all="0"]').focus()
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.dataset.starterItem") == "builtin/unix_computer_use"
        assert "Desktop control" in line.inner_text(), "the keyboard reads the same line"
    assert page.locator("[data-starter-trust]").count() == 0, "how a hub installs is changed in Extensions"
    capture(page, f"skills-step-{width}")

    page.locator('[data-starter-item="ouroboros/pdf_tools"]').uncheck()
    page.locator('[data-starter-item="ouroboros/perplexity"]').check()
    assert page.locator(".skills-starter-count").inner_text() == "6 of 10 on"
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    _review(page)
    assert " ".join(page.locator(ROW).inner_text().split()) == "Skills 6 of 10 on Change"
    page.click("#next-btn")
    payload = _completion(ui)[0]
    assert payload["starter_skills"] == ["builtin/telegram", "ouroboros/word_tools", "ouroboros/duckduckgo",
                                         "ouroboros/perplexity", "ouroboros/memory-atlas", "ouroboros/anti-slop"]
    assert "skill_source_trust" not in payload, "no source is confirmed that nobody chose here"


REPLACED_PITCH = "Fixture: offered from the replaced source"  # synthetic words a test can see arrive


def _viewed(replaced=()):
    """The fixture list with each item's opaque source view (synthetic keys); ``replaced`` items now come from another
    source under the same id, with a pitch of their own so a test can wait for that list to be painted."""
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
    row saying why; the other ticks stay as they were. Ticking it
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
    listed["answer"] = _viewed(replaced={"ouroboros/duckduckgo"})  # the source behind one tick changes meanwhile
    _review(page)
    page.click("#next-btn")  # Start: the host refuses that one tick, nothing saved

    page.wait_for_selector("[data-starter-recheck]")
    duck = _row(page, "ouroboros/duckduckgo")
    duck.get_by_text(REPLACED_PITCH).wait_for(state="attached")  # the list read anew after the refusal is the one painted
    at_step(page, "skills")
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
    _review(page)
    page.click("#next-btn")
    for _ in range(200):
        if len(sent) > 1:
            break
        page.wait_for_timeout(25)
    again = sent[1]
    assert "ouroboros/duckduckgo" in again["starter_skills"] and "ouroboros/pdf_tools" not in again["starter_skills"]
    assert again["starter_sources"]["ouroboros/duckduckgo"] == "git:replaced|official"
    assert set(again["starter_sources"]) == set(again["starter_skills"])


def test_review_change_returns_to_the_step_with_the_ticks_kept(subscription_ui):
    ui = subscription_ui
    page = _skills_step(ui)
    page.locator('[data-starter-all="0"]').click()
    _review(page)
    assert "0 of 10 on" in page.locator(ROW).inner_text()
    page.locator("[data-starter-change]").click()
    page.wait_for_selector("[data-starter-skill]")
    at_step(page, "skills")
    assert page.locator("[data-starter-skill] input:checked").count() == 0
    page.locator('[data-starter-item="ouroboros/duckduckgo"]').check()
    _review(page)
    assert "1 of 10 on" in page.locator(ROW).inner_text()
    page.click("#next-btn")
    assert _completion(ui)[0]["starter_skills"] == ["ouroboros/duckduckgo"]


def test_a_voice_is_ticked_by_the_saved_key_that_serves_it_and_an_explicit_choice_reaches_start(subscription_ui, tmp_path, monkeypatch):
    """The real projection of the bundled manifests: the voice whose key is saved here is ticked, the others wait among
    those that need a key. How a key typed in this run moves an untouched tick is web/tests/onboarding_starter_skills.test.js."""
    from ouroboros.skill_starter import starter_groups
    from tests.test_skill_starter import _HUB_ROW, _stub_hub_snapshots, _voice_entry

    ui = subscription_ui
    rows = [{"id": "builtin", "name": "Built in", "kind": "builtin", "trust": "trusted", "confirmed": True}]
    hub_voice = {**_voice_entry("fixture_voice", ["OPENAI_API_KEY", "VOICE_REGION"]), "title": "Fixture voice"}
    _stub_hub_snapshots(monkeypatch, {tmp_path: [hub_voice]})
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: {"OPENAI_API_KEY": "fixture-saved-openai-key"})
    answer = starter_groups(tmp_path, rows=[*rows, _HUB_ROW], repo_dir=Path(__file__).resolve().parents[1])
    ui["bootstrap"]["initialState"]["openaiKey"] = ui["bootstrap"]["secretPlaceholder"]
    page = _skills_step(ui, answer=answer, width=980)
    openai, gemini, grok, uncertain = (_row(page, name).locator("input") for name in (
        "builtin/openai_realtime", "builtin/gemini_live", "builtin/grok_realtime", "ouroboros/fixture_voice"))
    openai.wait_for()
    assert openai.is_checked() and not gemini.is_checked() and not grok.is_checked() and not uncertain.is_checked()
    lacking = page.locator(".skills-starter-group").last
    assert lacking.locator("h3").inner_text() == "Need a key or an account" and lacking.locator('[data-starter-item="builtin/gemini_live"]').count() == 1
    _settled(page)
    capture(page, "starter-voice-saved-key")
    gemini.check()
    openai.uncheck()
    uncertain.check()
    _review(page)
    page.click("#next-btn")
    posted = _completion(ui)[0]["starter_skills"]
    assert {item for item in posted if item in {"builtin/gemini_live", "builtin/grok_realtime", "builtin/openai_realtime"}} == {"builtin/gemini_live"}
    assert "ouroboros/fixture_voice" in posted


def test_untick_all_installs_nothing_and_an_unreadable_list_keeps_the_host_default(subscription_ui):
    ui = subscription_ui
    page = _skills_step(ui)
    page.locator('[data-starter-all="0"]').click()
    assert page.locator(".skills-starter-count").inner_text() == "0 of 10 on"
    _review(page)
    page.click("#next-btn")
    assert _completion(ui)[0]["starter_skills"] == []

    ui["posts"].clear()
    page = ui["new_page"]()
    ui["page"] = page
    page = _skills_step(ui, answer={"error": "starter list unavailable"}, status=503)
    page.wait_for_function("document.querySelector('[data-starter-skills=\"step\"]').textContent.includes('couldn’t be read')")
    assert "Ouroboros installs the recommended skills after it starts" in page.locator(STEP).inner_text()
    capture(page, "skills-step-unreadable")
    _review(page)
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
    page = _skills_step(ui, width=width, height=430, route=False)  # low enough for the list to scroll once it is whole
    step = page.locator(STEP)
    assert 'Reading the Ouroboros hub…' in step.inner_text()
    assert 'default starter list once it can read the hub' in step.inner_text()
    page.locator('[data-starter-item="builtin/telegram"]').uncheck()
    _settled(page)
    box = page.locator('[data-starter-item="builtin/unix_computer_use"]')
    box.focus()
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
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    capture(page, f'skills-{engine}-{width}-{theme}-ready')
    _review(page)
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
    _review(page)
    if not changed:
        assert 'default starter list once it can read the hub' in page.locator(ROW).inner_text()
    page.click('#next-btn')
    payload = _completion(ui)[0]
    if changed:
        assert payload['starter_skills'] == []
    else:
        assert 'starter_skills' not in payload


# Each quiet command of the step and of Review: its box, and how far a press lands on it along each axis through its
# centre (elementFromPoint in 1px steps), which counts a reach the command draws beyond its box.
TEXT_COMMANDS = """() => [...document.querySelectorAll('[data-starter-all], [data-starter-change]')]
    .filter((el) => el.getClientRects().length).map((el) => {
        el.scrollIntoView({block: 'center'});
        const r = el.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2;
        const run = (dx, dy) => Array.from({length: 81}, (_, i) => document.elementFromPoint(x + dx * (i - 40), y + dy * (i - 40)))
            .filter((hit) => hit === el || el.contains(hit)).length;
        return {text: el.textContent.trim(), box: [r.width, r.height], reach: [run(1, 0), run(0, 1)]};
    })"""
@pytest.mark.parametrize('touch', [True, False])
def test_a_finger_reaches_every_quiet_command(starter_ui, touch):
    """Under a finger Tick all, Untick all and each Change of Review are a target at least the touch minimum each way
    (#4371 item 8, owner 27.11.2026), and a long translation wraps the pair inside the step; a mouse keeps them small."""
    ui = starter_ui
    options = {'viewport': {'width': 390, 'height': 900}, 'has_touch': touch}
    if touch and ui['engine'] == 'chromium':
        options['is_mobile'] = True
    ui['page'] = ui['new_page'](**options)
    page = _skills_step(ui, answer=_with_card(), width=390)
    page.wait_for_selector('[data-starter-skill]')
    _settled(page)
    assert page.evaluate("matchMedia('(pointer: coarse)').matches") is touch
    minimum = page.evaluate("parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min'))")
    commands = page.evaluate(TEXT_COMMANDS)
    if touch:
        wrapped = page.evaluate("""() => { const bulk = document.querySelector('.skills-starter-bulk');
            bulk.querySelectorAll('button').forEach((button) => { button.textContent = 'Alle Skills dieser Liste auswählen'; });
            const list = document.querySelector('.skills-starter-list').getBoundingClientRect(), r = bulk.getBoundingClientRect();
            return {inside: r.left >= list.left - 0.5 && r.right <= list.right + 0.5, sideways: document.scrollingElement.scrollWidth > innerWidth}; }""")
        assert wrapped == {'inside': True, 'sideways': False}, wrapped
    _review(page)
    commands += page.evaluate(TEXT_COMMANDS)
    assert [command['text'] for command in commands] == ['Tick all', 'Untick all', 'Change', 'Change'], commands
    for command in commands[:2 if not touch else 4]:
        if touch:
            assert min(command['reach']) >= minimum - 1, (command, minimum)
        else:
            assert max(command['box'][1], command['reach'][1]) < minimum, (command, minimum)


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


def test_the_step_still_polls_after_five_minutes_in_earlier_setup(starter_ui):
    ui = starter_ui
    page = ui['page']
    page.set_default_timeout(60_000)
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
    page = _skills_step(ui, width=390, route=False, before=lambda: page.evaluate('window.setupElapsed = 300_000'))
    step = page.locator(STEP)
    assert len(reads) == 1
    assert 'Reading the Ouroboros hub' in step.inner_text()
    page.wait_for_function("document.querySelector('.skills-starter-count')?.textContent === '6 of 10 on'")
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
    """Entering the step plays one short staggered entrance (each name comes on the sheet curve a beat after the one
    above it in its own column, so the columns start together and build at one pace); its boxes answer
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
            assert delays[0] == 180 and delays == sorted(delays) and (len(delays) < 2 or delays[1] == 240), columns
        assert max(card['delay'] + card['duration'] for card in arrival) <= 1250, arrival
    page.locator('[data-starter-all="1"]').click()  # a repaint: the entrance is not played again
    assert page.locator('.skills-starter-list[data-arrive]').count() == 0
    assert {card['name'] for card in page.evaluate(ARRIVAL)} == {'none'}
    _review(page)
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


# The skills a new install is offered today, by the names on their rows: (group, names, whether they lack something).
OFFERED = (("Built in", ("Beautiful Context", "Composer buttons", "Computer control", "Council", "Design help", "Desktop agents",
                         "Dictation", "Read aloud", "Screen check", "Voice calls"), False),
           ("Built in", ("Gemini voice", "Grok voice", "OpenAI voice"), True),
           ("Writing & review", ("Better writing", "Code review"), False),
           ("Documents", ("Office files", "PDF files", "Spreadsheets", "Word documents"), False),
           ("Documents", ("Confluence & Jira",), True),
           ("Browsers", ("Chrome",), False), ("Memory", ("Amberkeep",), False), ("Mail", ("Email tools",), True))


def _whole_offer():
    """That offer with the Telegram card over it, in the shape the gateway answers."""
    groups = [group for group in _with_card()["groups"] if any(item["id"] == "builtin/telegram" for item in group["items"])]
    for group in groups:
        group["items"] = [item for item in group["items"] if item["id"] == "builtin/telegram"]
    for label, names, lacks in OFFERED:
        groups.append({"category": f"{label}-{lacks}", "label": label, "items": [
            {"id": f"{'builtin' if label == 'Built in' else 'ouroboros'}/{name.lower().replace(' ', '_')}", "name": name, "title": name,
             "pitch": f"What {name} gives", "builtin": label == "Built in", "recommended": not lacks,
             **({"needs": "Needs a key of its own"} if lacks else {})} for name in names]})
    return {**STARTER, "groups": groups, "catalog_more": 101}


@pytest.mark.parametrize("size,columns,scrolls", [((1440, 900), 3, False), ((1100, 750), 3, False), ((800, 500), 2, True), ((390, 844), 1, True)],
                         ids=["desk", "app", "small", "phone"])
def test_every_offered_skill_stands_in_sight_in_even_columns(starter_ui, size, columns, scrolls):
    """The whole list on one sheet, as it was accepted: a long group goes on in the next column, no column stays empty,
    and no heading is left behind by its first skill. Only a window too low for it, and a phone, scroll."""
    ui = starter_ui
    page = _skills_step(ui, answer=_whole_offer(), width=size[0], height=size[1])
    page.wait_for_selector("[data-starter-skill]")
    _settled(page)
    facts = page.evaluate("""() => {
        const body = document.querySelector('.sheet-body'), line = document.querySelector('.skills-starter-line').getBoundingClientRect();
        const rows = [...document.querySelectorAll('.skills-starter-groups .skills-starter-skill')].map((row) => row.getBoundingClientRect());
        const ends = {};
        for (const row of rows) ends[Math.round(row.left)] = Math.max(ends[Math.round(row.left)] || 0, row.bottom);
        return {rows: rows.length, ends: Object.values(ends), scrolls: body.scrollHeight > body.clientHeight + 1,
            covered: rows.filter((row) => row.bottom > line.top + 1).length, sideways: document.documentElement.scrollWidth > innerWidth,
            orphans: [...document.querySelectorAll('.skills-starter-group')].filter((group) => {
                const head = group.querySelector('h3').getBoundingClientRect(), first = group.querySelector('label').getBoundingClientRect();
                return Math.abs(head.left - first.left) > 1 || first.top < head.top;
            }).length};
    }""")
    capture(page, f"skills-whole-{ui['engine']}-{size[0]}")
    assert facts["rows"] == sum(len(names) for _, names, _ in OFFERED) and not facts["sideways"] and not facts["orphans"], facts
    assert len(facts["ends"]) == columns and facts["scrolls"] is scrolls, facts
    if not scrolls:
        assert not facts["covered"], facts
        assert max(facts["ends"]) - min(facts["ends"]) <= 100, facts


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
    assert page.locator(".skills-starter-count").inner_text() == "6 of 10 on"
    card.locator("[data-connection-toggle]").click()
    assert card.locator('a[href="https://t.me/BotFather"]').is_visible()
    field = card.locator("[data-connection-token]")
    field.fill("123:wrong")
    card.locator("[data-connection-check]").click()
    card.locator('[data-connection-status="refused"]').wait_for()
    assert card.locator('[data-connection-status="refused"]').inner_text() == "Telegram did not accept this token. Copy it again."
    assert card.locator(".skills-connection-qr").count() == 0
    assert field.get_attribute("aria-invalid") == "true"
    assert page.locator("[data-starter-show]").is_visible() and not page.locator(".skills-starter-groups").count(), "the list waits folded"
    field.fill(TOKEN)
    field.press("Enter")
    card.locator(".skills-connection-qr svg").wait_for()
    link = card.locator("[data-connection-link]").first.get_attribute("href")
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
    _review(page)
    assert "Telegram @my_ouro_bot connects when I start Change" in page.locator('[data-starter-skills="row"]').inner_text().replace("\n", " ")
    page.click("#next-btn")
    payload = _completion(ui)[0]
    code = link.split("start=")[1]
    assert payload["connections"] == {"telegram": {"fields": {"botToken": TOKEN}, "code": code,
                                                   "options": {"TELEGRAM_NOTIFY_TASKS": "on"}}}
    assert not any(key.startswith("TELEGRAM_") for key in payload), "nothing of the card in the settings part"


def test_a_check_answering_after_the_step_was_left_arms_no_code_and_names_no_account(subscription_ui):
    """A pairing code rides only with a QR the page painted: a check that answers once the person went on to Review
    leaves the token alone, and Review names no account (rv2 C1); the case above pins the painted direction."""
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
    _review(page)
    summary = page.locator('[data-starter-skills="row"]')
    summary.wait_for()
    held[0].fulfill(content_type="application/json", body=json.dumps({"ok": True, "username": "my_ouro_bot"}))
    summary.get_by_text("Its QR code was not shown yet").wait_for()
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
    assert "@former_bot" in card.locator("[data-connection-this-device]").inner_text()
    assert field.input_value() == TOKEN
    assert page.evaluate("document.activeElement?.dataset.connectionToken") == "", "and through the repaint that shows it"


def test_without_a_declared_card_the_skill_stays_a_row_and_nothing_rides(subscription_ui):
    ui = subscription_ui
    page = _skills_step(ui)
    page.wait_for_selector("[data-starter-skill]")
    assert page.locator(".skills-connection").count() == 0
    assert page.locator(".skills-starter-group").last.locator('[data-starter-item="builtin/telegram"]').count() == 1
    _review(page)
    page.click("#next-btn")
    assert "connections" not in _completion(ui)[0]
