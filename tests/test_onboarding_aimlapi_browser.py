"""A first install with only an AI/ML API key can reach Start and save the route it saw."""
from __future__ import annotations

import pytest
from tests._wizard_walk import walk
from tests.settings_browser_helpers import open_settings, settings_page
from tests.test_subscription_setup_browser import subscription_ui as subscription_ui

from ouroboros.provider_models import AIMLAPI_DIRECT_DEFAULTS
from ouroboros.pricing import spend_coverage
from ouroboros.settings_setup_contract import build_initial_setup_state
from ouroboros.test_evidence import diagnostic_directory

pytestmark = [pytest.mark.ui_browser]


def test_first_run_with_only_aimlapi(subscription_ui, tmp_path):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui["page"]
    ui["fixture"]["status"]["profiles"]["profiles"] = []
    frames = diagnostic_directory(tmp_path / "frames", "aimlapi-only-setup", publish=True)
    key = "aimlapi-test-key-not-real"
    main = AIMLAPI_DIRECT_DEFAULTS["main"]
    light = AIMLAPI_DIRECT_DEFAULTS["light"]
    page.goto(ui["url"] + "/onboarding")
    for section in ("api-access", "more-providers"):
        page.locator(f'[data-collapse="{section}"] > summary').click()
    field = page.get_by_label("AI/ML API Key", exact=True)
    expect(field).to_be_visible()
    expect(page.locator("#aimlapi-key-help")).to_contain_text("does not request zero data retention")
    # The badges follow the typed value at once: the section's own and the outer Accounts one, on typing and on clearing.
    outer = page.locator('[data-collapse="api-access"] > summary .selection-badge')
    inner = page.locator('[data-collapse="more-providers"] > summary .selection-badge')
    expect(outer).to_have_text("Optional")
    expect(inner).to_have_text("Optional")
    field.fill(key)
    expect(inner).to_have_text("Configured")
    expect(outer).to_have_text("Configured")
    field.fill("")
    expect(inner).to_have_text("Optional")
    expect(outer).to_have_text("Optional")
    field.fill(key)
    expect(inner).to_have_text("Configured")
    expect(outer).to_have_text("Configured")
    next_button = page.locator("#next-btn")
    expect(next_button).to_be_enabled()
    page.locator("#aimlapi-key-help").evaluate("el => el.scrollIntoView({block: 'center'})")
    page.screenshot(path=str(frames / "01-accounts.png"), animations="disabled")
    next_button.click()

    for slot, route in (("main", main), ("light", light)):
        role = page.locator(f'[data-model-role="{slot}"]')
        expect(role.locator('[data-model-role-source]')).to_have_value("api:aimlapi")
        expect(role.locator('[data-model-role-model]')).to_have_value(route.partition('::')[2])
    expect(next_button).to_be_enabled()
    page.screenshot(path=str(frames / "02-models.png"), animations="disabled")
    walk(page, "models", "summary")
    summary = page.locator(".summary-card")
    key_row = summary.locator('.summary-kv').filter(has=page.locator('strong:text-is("AI/ML API")'))
    expect(key_row).to_contain_text("configured")
    expect(summary).to_contain_text(main.partition('::')[2])
    page.screenshot(path=str(frames / "03-summary.png"), animations="disabled")
    next_button.click()
    page.wait_for_url(ui["url"] + "/")

    writes = [payload for path, payload in ui['posts'] if path == '/api/onboarding/complete']
    assert len(writes) == 1
    assert (writes[0]['AIMLAPI_API_KEY'], writes[0]['OUROBOROS_MODEL'], writes[0]['OUROBOROS_MODEL_LIGHT']) == (key, main, light)


def test_named_only_key_and_conditional_cost_on_both_screens(subscription_ui, tmp_path):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    ui['fixture']['status']['profiles']['profiles'] = []
    row = {'kind': 'aimlapi', 'name': 'team', 'api_key': 'fixture-key-not-real', 'enabled': True}
    settings = {'OUROBOROS_CONNECTIONS': [row], 'OUROBOROS_WEBSEARCH_BACKEND': 'ddgs'}
    ui['bootstrap']['initialState'].update(build_initial_setup_state(settings))
    routes = {slot: value.replace('aimlapi::', 'aimlapi@team::') for slot, value in AIMLAPI_DIRECT_DEFAULTS.items() if slot in ('main', 'light')}
    gaps, partial = spend_coverage({**settings, 'OUROBOROS_MODEL': routes['main'], 'OUROBOROS_MODEL_LIGHT': routes['light']})
    coverage = {'known_spend_gaps': gaps, 'partly_counted_spend': partial}
    ui['fixture']['preview'].update(coverage)
    ui['settings']['_meta'].update(coverage)
    frames = diagnostic_directory(tmp_path / 'frames', 'aimlapi-named', publish=True)
    page.goto(ui['url'] + '/onboarding')
    walk(page, 'accounts', 'models')
    for slot in routes:
        expect(page.locator(f'[data-model-role="{slot}"] [data-model-role-source]')).to_have_value('api:aimlapi@team')
    walk(page, 'models', 'budget')
    details = page.locator('[data-collapse="api-budget"]')
    if not details.evaluate('el => el.open'):
        details.locator('summary').click()
    expected = 'Partly counted: all model roles (when AI/ML API reports a price).'
    for selector, filename in [('#budget-gaps', '05-limits.png'), ('#costs-gaps', '06-costs.png')]:
        if selector == '#costs-gaps':
            walk(page, 'budget', 'summary')
            page.locator('#next-btn').click()
            page.wait_for_url(ui['url'] + '/')
            write, = [value for path, value in ui['posts'] if path == '/api/onboarding/complete']
            assert [write[k] for k in ('OUROBOROS_MODEL', 'OUROBOROS_MODEL_LIGHT')] == [routes['main'], routes['light']]
            page.locator('[data-nav-page="dashboard"]:visible').first.click()
            page.locator('[data-dashboard-tab="costs"]').click()
        note = page.locator(selector)
        expect(note).to_have_text(expected)
        note.evaluate("el => el.scrollIntoView({block: 'center'})")
        expect(note).to_be_visible()
        page.screenshot(path=str(frames / filename), animations='disabled')


def test_settings_explains_routing_before_a_key_is_saved(subscription_ui, tmp_path):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    page.goto(ui['url'])
    open_settings(page, 'accounts').locator('[data-open-path="accounts/key/new"]').click()
    editor = settings_page(page, 'accounts/key/new')
    editor.get_by_label('Provider', exact=True).select_option('aimlapi')
    note = editor.locator('.settings-card-note').filter(has_text='automatic routing')
    expect(note).to_be_visible()
    expect(note).to_contain_text('not its zero-retention route')
    expect(editor.locator('[data-connection-field="api_key"]')).to_have_attribute('type', 'password')
    assert not ui['posts']
    frames = diagnostic_directory(tmp_path / 'frames', 'aimlapi-settings', publish=True)
    page.screenshot(path=str(frames / '04-settings.png'), animations='disabled')
