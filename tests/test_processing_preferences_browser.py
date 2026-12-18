"""Processing intent through Settings › Models and onboarding, with no model calls."""
import pytest
from tests._wizard_walk import walk
from tests import test_subscription_role_routes_browser as roles
from tests.settings_browser_helpers import open_settings, press_editor_save

pytestmark = [pytest.mark.ui_browser]
subscription_ui = roles.subscription_ui
role_ui = roles.role_ui
# The shared disclosure caret (ui.css): the set's chevron painted through the --ui-caret mask in the summary's ink,
# pointing to the line's end when closed (no turn, half a turn right to left) and down when open (a quarter turn in
# both directions); its turn is a transition of `rotate`, so the angle is awaited.
CLOSED, OPEN = 0, 90
CARET = """([summary, angle]) => {
    const c = getComputedStyle(summary, '::before');
    const mask = c.maskImage || c.webkitMaskImage || '';
    const painted = !['none', 'normal'].includes(c.content) && parseFloat(c.width) > 0 && parseFloat(c.height) > 0
        && mask.includes('data:image/svg+xml') && !['transparent', 'rgba(0, 0, 0, 0)'].includes(c.backgroundColor);
    const turn = c.rotate === 'none' ? 0 : parseFloat(c.rotate);
    const end = getComputedStyle(summary).direction === 'rtl' ? 180 : 0;
    return painted && Math.round(turn) === (angle === 0 ? end : angle);
}"""


def caret(summary, angle):
    summary.page.wait_for_function(CARET, arg=[summary.element_handle(), angle])


def test_processing_settings_save_reopen_and_actor_reference(role_ui):
    """Models: global Processing is retired; Main's own tier is the root for following empty roles (such as
    Consciousness), saved by its Save through the checker's transaction."""
    ui = role_ui
    roles.configure_mixed(ui)
    page = ui["page"]
    page.goto(ui["url"] + "/#settings")
    models_level = open_settings(page, "models")
    assert models_level.locator('[data-setting-row="OUROBOROS_PROCESSING_PREFERENCE"]').count() == 0
    main_model = ui['settings']['OUROBOROS_MODEL']
    level = open_settings(page, "models/role/main")
    main = level.locator('[data-model-role="main"]')
    main.locator("[data-editor-save]").wait_for(state="visible")
    assert not main.locator('details').evaluate('e => e.open')
    # The collapsed fold must be recognizable as a disclosure: the caret is
    # drawn by CSS, so only a real render can prove it is there and flips open.
    caret(main.locator('summary'), CLOSED)
    main.locator('summary').click()
    caret(main.locator('summary'), OPEN)
    assert 'Route default (inherited)' in main.locator('summary').text_content()
    main.locator('[data-model-role-processing]').select_option('economy')
    assert 'Flex (override)' in main.locator('summary').text_content()
    roles.capture(page, 'processing-main-role-page')
    before = len(ui['posts'])
    guards = ('OUROBOROS_MODEL', 'USE_LOCAL_MAIN', 'OUROBOROS_MODEL_ACCOUNTS', 'OUROBOROS_MODEL_PROCESSING_PREFERENCES')
    conditions = {key: ui['settings']['_meta']['tokens'][key] for key in guards}
    assert press_editor_save(page).startswith('Saved')
    # Only what changed is written: Main's entry of the processing map, by the checker; the model is not sent again.
    # It stands on Main's whole binding as the page read it: the four tokens travel as the write's condition.
    [(path, body)] = ui['posts'][before:]
    assert path == '/api/owner/safety-model'
    assert body == {'role_options': 'main', 'if_unchanged': conditions,
                    'settings': {'OUROBOROS_MODEL_PROCESSING_PREFERENCES': {'main': 'economy'}}}
    assert ui['settings']['OUROBOROS_MODEL'] == main_model
    page.reload()
    level = open_settings(page, "models/role/main")
    level.locator("[data-editor-save]").wait_for(state="visible")
    assert level.locator('[data-model-role="main"] [data-model-role-processing]').input_value() == 'economy'
    consciousness = open_settings(page, "models/role/consciousness").locator('[data-model-role="consciousness"]')
    consciousness.locator('summary').wait_for(state="visible")
    assert 'Flex (from Models)' in consciousness.locator('summary').text_content()


def test_processing_settings_light_shows_its_draft_tier_and_only_saves_a_pick(role_ui):
    from playwright.sync_api import expect

    ui = role_ui
    key, light = 'OUROBOROS_MODEL_PROCESSING_PREFERENCES', 'OUROBOROS_MODEL_LIGHT'
    main_model, own_model = 'openai/fixture-main', 'openai/fixture-light'
    launch = {'main': 'standard'}
    ui['settings'].update(OUROBOROS_MODEL=main_model, OPENROUTER_API_KEY='***set***',
                          **{light: '', key: launch})
    meta = ui['settings']['_meta']
    meta['retained_tier'] = {'tier': 'fast', 'launch': launch}
    tokens = meta['tokens']
    tokens[light] = 'fixture-light'

    def route_save(route):
        payload = route.request.post_data_json
        if 'role_options' in payload:
            return route.fallback()  # The explicit tier pick uses role_ui's scoped map writer.
        # A route alone moves the retained tier's fill. The real receipt advances both tokens
        # without storing a tier pick (test_a_role_map_token_follows_the_roles_a_retained_tier_fills).
        ui['posts'].append(('/api/owner/safety-model', payload))
        old, new = ui['settings'][light], payload['settings'][light]
        ui['settings'][light] = new
        ui['settings'][key] = {**launch, **({'light': 'fast'} if new else {})}
        tokens[light] += '-next'
        tokens[key] += '-next'
        route.fulfill(json={'ok': True, 'saved': True, 'changes': {
            light: {'old': old, 'new': new, 'token': tokens[light]},
            key: {'withheld': 'structure', 'token': tokens[key]},
        }})

    ui['page'].route('**/api/owner/safety-model', route_save)
    page = roles.open_models(ui, 'light')
    row = page.locator('[data-model-role="light"]')
    model = row.locator('[data-model-role-model]')
    summary = row.locator('[data-processing-summary]')
    select = row.locator('[data-model-role-processing]')
    status = row.locator('[data-model-role-status]')
    expect(summary).to_have_text('Standard (from Models)')
    expect(status).to_contain_text('Uses Main')

    def open_processing():
        details = row.locator('details')
        if not details.evaluate('e => e.open'):
            details.locator('summary').click()

    def save(expected):
        before = len(ui['posts'])
        guards = (light, 'USE_LOCAL_LIGHT', 'OUROBOROS_MODEL', 'USE_LOCAL_MAIN', key)
        conditions = {name: meta['tokens'][name] for name in guards}
        assert press_editor_save(page).startswith('Saved')
        # The result must survive the full settings read that re-enables Save.
        expect(row.locator('[data-editor-save]')).to_be_enabled()
        expect(row.locator('[data-editor-result]')).to_contain_text('Saved')
        assert ui['posts'][before:] == [('/api/owner/safety-model', {
            'settings': expected, 'if_unchanged': conditions, **({'role_options': 'light'} if key in expected else {}),
        })]

    for route, value, words, frame in ((own_model, 'fast', 'Fast (from Models)', 'own-fast'),
                                      ('', '', 'Standard (from Models)', 'uses-main')):
        model.fill(route)
        model.press('Escape')
        expect(summary).to_have_text(words)
        if not route:
            expect(status).to_contain_text('Uses Main')
        open_processing()
        expect(select).to_have_value(value)
        roles.capture(page, f'processing-settings-light-{frame}-before-save')
        save({light: route})
        assert 'light' not in meta['role_options_saved'][key]

    model.fill(own_model)
    model.press('Escape')
    open_processing()
    select.select_option('')
    expect(summary).to_have_text('Route default (inherited)')
    roles.capture(page, 'processing-settings-light-default-before-save')
    save({light: own_model, key: {'light': ''}})
    assert ui['settings'][key] == {'main': 'standard', 'light': ''}
    assert meta['role_options_saved'][key] == ['light']


def test_onboarding_processing_draft_returns_and_reaches_finish(subscription_ui):
    ui, page = subscription_ui, subscription_ui['page']
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_selector('#quick-start-btn:not([hidden])')
    page.locator('#next-btn').click()
    page.wait_for_selector('[data-model-role="main"]')
    assert page.locator('[data-global-processing]').count() == 0
    main = page.locator('[data-model-role="main"]')
    main.locator('summary').click()
    main.locator('[data-model-role-processing]').select_option('standard')
    page.locator('#next-btn').click()
    page.wait_for_selector('[data-reviewers-note]')
    page.locator('#back-btn').click()
    page.wait_for_selector('[data-model-role="main"]')
    assert page.locator('[data-model-role="main"] [data-model-role-processing]').input_value() == 'standard'
    walk(page, "models", "summary")
    page.wait_for_selector('.summary-card')
    assert 'Processing: Standard' in page.locator('.summary-card').text_content()
    roles.capture(page, 'processing-onboarding-summary')
    with page.expect_response('**/api/onboarding/complete'):
        page.locator('#next-btn').click()
    saved = [body for path, body in ui['posts'] if path == '/api/onboarding/complete'][-1]
    assert 'OUROBOROS_PROCESSING_PREFERENCE' not in saved
    assert saved['OUROBOROS_MODEL_PROCESSING_PREFERENCES']['main'] == 'standard'


def test_agent_processing_save_reopen_and_catalog_refresh(role_ui):
    ui = role_ui
    roles.configure_mixed(ui)
    ui['settings'].update(OUROBOROS_MODEL_PROCESSING_PREFERENCES={'main': 'standard'})
    actor = roles.open_agent(ui, "native")
    page = ui["page"]
    assert "The work's tier, else Route default (inherited)" in actor.locator('[data-processing-summary]').text_content()
    caret(actor.locator('[data-processing-details] > summary'), CLOSED)
    actor.locator('[data-processing-details] > summary').click()
    # The first row is a reviewer: its processing is the processing of its reviews.
    assert actor.locator('[data-subagent-field="review_eligible"]').is_checked()
    actor.locator('[data-subagent-field="processing_preference"]').select_option('economy')
    field = actor.locator('[data-subagent-field="model"]')
    field.focus()
    field.evaluate('e => { window.processingModelNode = e; e.setSelectionRange(1, 4); }')
    page.evaluate("""() => document.dispatchEvent(new CustomEvent('settings-model-catalog:updated',
        {detail:{read_state:'transport',errors:[{error:'offline'}]}}))""")
    assert field.evaluate('e => e === window.processingModelNode && document.activeElement === e')
    assert field.evaluate('e => [e.selectionStart, e.selectionEnd]') == [1, 4]
    assert actor.locator('[data-processing-details]').evaluate('e => e.open')
    assert actor.locator('[data-subagent-field="processing_preference"]').input_value() == 'economy'
    roles.capture(page, 'processing-actor-reference-and-inline')
    # The always-mounted Circles listener rejects this deliberately failed catalogue, independently of the editor.
    refused = 'The model catalog could not be read.'
    assert not [error for error in ui['errors'].unexpected() if refused not in error], ui['errors'].report()
    ui['errors'].clear()
    assert press_editor_save(page).startswith('Saved')
    saved = roles.saved_catalog(ui)
    assert saved['items'][0]['processing_preference'] == 'economy'
    assert 'processing_preference' not in saved['items'][1]
    body = [body['settings'] for path, body in ui['posts'] if path == '/api/owner/safety-model'][-1]
    assert set(body) == {'OUROBOROS_SUBAGENTS'}
    reopened = roles.open_agent(ui, 'native')
    assert reopened.locator('[data-subagent-field="processing_preference"]').input_value() == 'economy'
    assert ui['settings']['OUROBOROS_MODEL_PROCESSING_PREFERENCES']['main'] == 'standard'
