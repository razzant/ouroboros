"""Real UI modules against controlled subscription API responses, without runtime startup."""
from __future__ import annotations

import json
import time

import pytest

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
from tests.test_onboarding_complete_endpoint import (
    LIVE_SNAPSHOT, _pool, _profile,
    onboarding as onboarding,  # explicit re-export of the real atomic settings fixture
)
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


def test_a_plan_that_is_signed_in_already_finishes_setup_in_three_presses(subscription_ui, onboarding):
    """ChatGPT, Skip to review, Start: the real preview and the real atomic writer behind the page."""
    from playwright.sync_api import expect

    ui = subscription_ui
    ui['backend'].update(client=onboarding.client, preview_client=onboarding.client)
    onboarding.calls['snapshot_payload'] = {
        **LIVE_SNAPSHOT, 'harnesses': [LIVE_SNAPSHOT['harnesses'][1]],
        'profiles': {'profiles': [_profile('codex', 'personal')], 'harnessAccounts': [],
                     'accountPools': [_pool('codex', {'kind': 'profile', 'profileId': 'personal'})]},
        'model_catalog': ui['fixture']['catalog']['items'],
    }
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
