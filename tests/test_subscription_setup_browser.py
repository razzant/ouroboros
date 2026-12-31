"""Real UI modules against controlled subscription API responses, without runtime startup."""
from __future__ import annotations

import json
import time

import pytest

from tests._onboarding_shared import (
    LIVE_SNAPSHOT, _pool, _profile, _routed,
    onboarding as onboarding,  # explicit re-export of the real atomic settings fixture
)
from tests._subscription_browser_shared import (
    PREVIEW_META as PREVIEW_META,
    PREVIEW_SCOPE as PREVIEW_SCOPE,
    PROFILE_FRAME as PROFILE_FRAME,
    WEB as WEB,
    capture as capture,
    capture_window_themes as capture_window_themes,
    passive_status as passive_status,
    scoped_catalog_answer as scoped_catalog_answer,
    status_answer as status_answer,
    subscription_ui as subscription_ui,
)
from tests._wizard_walk import rail_shows_its_steps, skip_to_review
from tests.ui_chat_viewport_smoke import wait_drawer_closed

pytestmark = [pytest.mark.ui_browser]


def settings_saves(ui):
    """What each Settings Save wrote: its generic body together with the checker's keys the same
    Save sent first through the owner transaction (`/api/owner/safety-model`)."""
    saves, checker = [], {}
    for path, body in ui["posts"]:
        if path == "/api/owner/safety-model":
            checker = {**checker, **(body.get("settings") or {})}
        elif path == "/api/settings":
            saves.append({**body, **checker})
            checker = {}
    return saves


def held_route(page, routes, request, method="POST"):
    """The route holding `request`, the exact request a test awaited, among `routes()`, the routes its handler holds.
    Sync Playwright dispatches route handlers only while inside its API. Yield to it in short intervals until the
    actual route arrives, without busy page evaluations or a single sleep that assumes it has arrived."""
    if request.method != method:
        raise AssertionError(f"expected a held {method}, got {request.method} {request.url}")
    deadline = time.monotonic() + 5
    while True:
        route = next((route for route in routes() if route.request is request), None)
        if route is not None:
            return route
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"no route holds {request.method} {request.url}")
        page.wait_for_timeout(min(25, remaining * 1000))


def codex_engine(ui):
    """The engine the real endpoints read beside the page's own status: one verified Codex account that also lists the
    models the fixture's status gives Codex. Start checks a generated list's session models against this inventory."""
    codex = LIVE_SNAPSHOT['harnesses'][1]
    (shown,) = [row for row in ui['fixture']['status']['harnesses'] if row['id'] == 'codex']
    return {
        **LIVE_SNAPSHOT, 'harnesses': [{**codex, 'models': [*codex['models'], *shown['models']]}],
        'profiles': {'profiles': [_profile('codex', 'personal')], 'harnessAccounts': [],
                     'accountPools': [_pool('codex', {'kind': 'profile', 'profileId': 'personal'})]},
        'model_catalog': ui['fixture']['catalog']['items'],
    }


def test_a_plan_that_is_signed_in_already_finishes_setup_in_three_presses(subscription_ui, onboarding):
    """ChatGPT, Skip to review, Start: the real preview and the real atomic writer behind the page."""
    from playwright.sync_api import expect

    ui = subscription_ui
    ui['backend'].update(client=onboarding.client, preview_client=onboarding.client)
    onboarding.calls['snapshot_payload'] = codex_engine(ui)
    ui['fixture']['status']['profiles']['profiles'] = ui['fixture']['status']['profiles']['profiles'][:1]
    page = ui["page"]
    page.goto(ui["url"] + "/onboarding")
    page.click('[data-sign-in="codex"]')
    expect(page.locator('.step-title:visible')).to_have_text('You\u2019re in.')
    assert rail_shows_its_steps(page)
    capture(page, "accounts-connected")
    skip_to_review(page)
    expect(page.locator('.review-row').first).to_contain_text('ChatGPT')
    capture(page, "summary-quick")
    page.click('#next-btn')
    page.wait_for_url(ui["url"] + "/")
    writes = [body for path, body in ui["posts"] if path == '/api/onboarding/complete']
    assert len(writes) == 1
    assert not writes[0].get("OPENROUTER_API_KEY")
    assert writes[0]["OUROBOROS_MODEL"] == 'claudexor::codex=gpt-test'
    assert writes[0]["generatedSubagents"] is True, "Start has the engine check the untouched list's models again"
    # The reviewers are the catalog rows marked Reviewer; no lane is sent or kept.
    posted = writes[0]["OUROBOROS_SUBAGENTS"]["items"]
    assert any(row.get("review_eligible") for row in posted)
    assert not any(path == '/api/settings' for path, _ in ui["posts"])
    saved = onboarding.saved()
    assert saved['OUROBOROS_MODEL'] == writes[0]['OUROBOROS_MODEL']
    catalog = saved['OUROBOROS_SUBAGENTS']
    catalog = json.loads(catalog) if isinstance(catalog, str) else catalog
    # The rows of the preview are saved as they were (the subscription preset may only append its own).
    assert [row['subagent_id'] for row in catalog['items'][:len(posted)]] == [row['subagent_id'] for row in posted]
    assert 'OUROBOROS_REVIEWER_SLOTS' not in saved
    assert not saved.get('OPENAI_API_KEY') and not saved.get('OPENROUTER_API_KEY')
    assert onboarding.calls['supervisor'] == 1


def cursor_beside_it(ui, onboarding, *families):
    """Cursor is signed in beside `families`; what its engine lists is given to the answer: `listed(models)`."""
    ui['backend'].update(preview_client=onboarding.client, client=onboarding.client)
    profiles = ui['fixture']['status']['profiles']
    profiles['profiles'] = [row for row in profiles['profiles'][:1] if row['profile']['harness_id'] in families] + [{
        'profile': {'profile_id': 'desk', 'harness_id': 'cursor', 'enabled': True, 'credential_kind': 'config_dir_login'},
        'status': {'verification': 'passed', 'availability': 'available'}}]
    profiles['accountPools'] = [{'harness_id': row['profile']['harness_id'], 'next_up': {'kind': 'none'}} for row in profiles['profiles']]

    def listed(models):
        onboarding.calls['snapshot_payload'] = {
            **codex_engine(ui), 'profiles': _routed(*families, 'cursor'),
            'harnesses': [*codex_engine(ui)['harnesses'], {
                'id': 'cursor', 'status': 'ok', 'enabled': True, 'models': [{'id': model} for model in models]}],
            'model_sources': ui['fixture']['catalog']['model_sources']}

    listed([])
    return listed


def starts(ui):
    return [body for path, body in ui['posts'] if path == '/api/onboarding/complete']


def checked_by(words, rows):
    """Review names exactly the models of the rows that check the work in the list Start sends."""
    models = list(dict.fromkeys(row['route']['target_id'].rpartition('/')[2].rpartition('=')[2] for row in rows if row.get('review_eligible')))
    return models and words.endswith(f"My work is checked by {' and '.join([', '.join(models[:-1]), models[-1]] if models[1:] else models)}.")


FOOT = ['Back', 'Start Ouroboros']  # whatever Review asks, its foot stays as it is


@pytest.mark.parametrize('ends', ['without-it', 'with-it-after-all'])
def test_setup_goes_on_without_a_program_that_lists_no_models_only_when_told_to(subscription_ui, onboarding, ends):
    """ChatGPT thinks and Cursor lists nothing. Review asks about Cursor over its rows and Start waits for a word; going on
    without it stands until Start, can be taken back, and Start saves the list that answered. Nothing is saved before."""
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    listed = cursor_beside_it(ui, onboarding, 'codex')
    page.goto(ui['url'] + '/onboarding')
    page.click('[data-sign-in="codex"]')
    expect(page.locator('.step-title:visible')).to_have_text('You\u2019re in.')
    expect(page.locator('[data-agent-family="cursor"] .signin-ready')).to_have_text('No models listed')
    skip_to_review(page)
    question, left, foot = page.locator('[data-review-question]'), page.locator('[data-review-left]'), page.locator('.wizard-footer .btn:visible')
    expect(question.locator('> span')).to_have_text('Cursor listed no models.')
    assert (question.locator('.btn').all_inner_texts(), foot.all_inner_texts()) == (['Try again', 'Go on without Cursor'], FOOT)
    copy, first = (page.locator(selector).first.bounding_box()['y'] for selector in ('.step-copy', '.review-row'))
    assert copy < question.bounding_box()['y'] < first, 'what waits for the person comes before what is settled'
    page.click('#next-btn')
    expect(page.locator('.wizard-error')).to_have_text('Choose above how to go on.')
    assert page.evaluate("() => document.activeElement.dataset.reviewPart") == 'ask'
    page.click('[data-review-without]')
    said = 'I start without Cursor. It stays signed in; you can add it later in Settings \u203a Agents. My work is checked by '
    expect(left.locator('> span')).to_contain_text(said)
    without = left.locator('> span').inner_text()
    expect(question).to_have_count(0)
    assert foot.all_inner_texts() == FOOT
    capture(page, f'left-out-program-{ends}')
    if ends == 'with-it-after-all':
        page.click('[data-review-back]')
        expect(question).to_be_visible()
        assert page.evaluate("() => document.activeElement.dataset.reviewPart") == 'ask', 'the focus waited there for the question'
        listed(['grok-4.7-high', 'grok-4.7-medium'])
        page.click('[data-review-again]')
        expect(question).to_have_count(0)
    assert not onboarding.settings_path.exists() and not starts(ui), 'only Start saves'
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    (sent,) = starts(ui)
    # The last list was asked for under the words Start declares.
    asked = [body for path, body in ui['posts'] if path == '/api/onboarding/subagents/preview'][-1]
    words = ('subscriptionsConnected', 'skipSubscriptionPresets', 'skipSubscriptionPresetsFor')
    assert [asked.get(word) for word in words] == [sent.get(word) for word in words] == [True, False, ['cursor'] if ends == 'without-it' else None]
    assert ends != 'without-it' or checked_by(without, sent['OUROBOROS_SUBAGENTS']['items']), without
    saved = json.loads(onboarding.saved()['OUROBOROS_SUBAGENTS'])
    assert [row['subagent_id'] for row in saved['items']] == [row['subagent_id'] for row in sent['OUROBOROS_SUBAGENTS']['items']]
    assert {row['route']['target_id'].partition('=')[0] for row in saved['items'] if row['route']['kind'] == 'agent_session'} == (
        {'codex'} if ends == 'without-it' else {'codex', 'cursor'})


@pytest.mark.parametrize('thinks,left_out,checkers', [
    ('codex', 'ChatGPT as a helper and Cursor', ['claudexor::codex=gpt-test']),
    ('openrouter', 'Cursor', ['google/gemini-4-hydrogen', 'openai/gpt-6.1-sol', 'anthropic/claude-opus-5.5'])])
def test_going_on_without_all_programs_names_those_who_check_the_work_and_saves_them(subscription_ui, onboarding, thinks, left_out, checkers):
    """No signed-in program gives a helper, so one press leaves all of them out, by their names. Main at OpenRouter keeps its
    panel of three, any other Main checks its own work; Review names them before Start."""
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    cursor_beside_it(ui, onboarding, *(['codex'] if thinks == 'codex' else []))
    for row in onboarding.calls['snapshot_payload']['harnesses']:
        row['models'] = []
    page.route('**/api/providers/test', lambda route: route.fulfill(json={'ok': True}))
    page.goto(ui['url'] + '/onboarding')
    if thinks == 'codex':
        page.click('[data-sign-in="codex"]')
    else:
        page.click('[data-turn="key"]')
        page.locator('#openrouter-key').fill('sk-or-v1-fixture-key-000001')
        page.click('[data-use="key"]')
    expect(page.locator('.step-title:visible')).to_have_text('You\u2019re in.')
    skip_to_review(page)
    question, left, foot = page.locator('[data-review-question]'), page.locator('[data-review-left]'), page.locator('.wizard-footer .btn:visible')
    expect(question).to_be_visible()
    assert question.locator('.btn').all_inner_texts() == ['Try again', f'Go on without {left_out}']
    page.click('[data-review-without]')
    expect(left.locator('> span')).to_contain_text('My work is checked by ')
    said = left.locator('> span').inner_text()
    assert said.startswith(f'I start without {left_out}. ') and foot.all_inner_texts() == FOOT
    assert not onboarding.settings_path.exists() and not starts(ui)
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    assert starts(ui)[0]['skipSubscriptionPresets'] is True
    saved = json.loads(onboarding.saved()['OUROBOROS_SUBAGENTS'])['items']
    assert [row['route']['target_id'] for row in saved if row.get('review_eligible')] == checkers and checked_by(said, saved)
    assert {row['route']['kind'] for row in saved} == {'api_model'}, 'no signed-in program runs one'


def test_a_program_that_only_runs_helpers_is_no_mind_and_a_key_goes_on(subscription_ui):
    """Cursor is signed in: nobody thinks yet, so no step is open. A key alone finishes setup and is all that is sent."""
    from playwright.sync_api import expect

    ui = subscription_ui
    ui['fixture']['status']['profiles']['profiles'] = [{
        'profile': {'profile_id': 'cursor-only', 'harness_id': 'cursor', 'enabled': True},
        'status': {'verification': 'passed'},
    }]
    page = ui['page']
    page.route('**/api/providers/test', lambda route: route.fulfill(json={'ok': True}))
    page.goto(ui['url'] + '/onboarding')
    expect(page.locator('.step-title:visible')).to_have_text('Hi, I\u2019m Ouroboros.')
    assert page.locator('.wizard-step:not([disabled])').count() == 1 and page.locator('#next-btn').is_hidden()
    ui['fixture']['status']['profiles']['profiles'] = []
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.click('[data-turn="key"]')
    page.click('[data-provider]')
    page.get_by_role('menuitemradio', name='OpenAI', exact=True).click()
    page.locator('#openai-key').fill('fixture-api-credential')
    page.click('[data-use="key"]')
    expect(page.locator('.step-title:visible')).to_have_text('You\u2019re in.')
    skip_to_review(page)
    expect(page.locator('.review-row').first).to_contain_text('OpenAI')
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    [body] = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
    assert body['OPENAI_API_KEY'] == 'fixture-api-credential'
    assert body['OUROBOROS_MODEL'].startswith('openai::')
    assert not body['subscriptionsConnected']


def test_settings_accounts_and_model_roles_use_the_same_compact_components(subscription_ui):
    from tests.settings_browser_helpers import open_settings
    ui = subscription_ui
    page = ui['page']
    page.goto(ui['url'] + '/#settings')
    # Subscription accounts live on Accounts and keys, never on Agents.
    accounts = open_settings(page, 'accounts')
    accounts.locator('[data-open-path^="accounts/"]').first.wait_for(state='visible')
    assert open_settings(page, 'agents').locator('#harness-accounts-groups, [data-open-path^="accounts/"]').count() == 0
    role = open_settings(page, 'models/role/main')
    main = role.locator('[data-model-role="main"]')
    main.locator('[data-model-role-model]').wait_for(state='visible')
    main.locator('[data-model-role-account]').select_option('work')
    controls = main.locator('.model-role-controls input, .model-role-controls select:not([data-model-role-source]), .model-role-controls [data-source-picker]')
    shapes = controls.evaluate_all("""(els) => els.filter((el) => !el.hidden && el.getClientRects().length).map((el) => ({
        font: getComputedStyle(el).fontSize, height: Math.round(el.getBoundingClientRect().height) }))""")
    assert len(shapes) >= 3, shapes  # source, model and account at least
    assert {shape['font'] for shape in shapes} == {'14px'}, shapes
    assert max(s['height'] for s in shapes) - min(s['height'] for s in shapes) <= 2, shapes
    capture(page, 'settings-models-desktop')
    page.set_viewport_size({'width': 390, 'height': 844})
    wait_drawer_closed(page)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    capture(page, 'settings-models-narrow')
