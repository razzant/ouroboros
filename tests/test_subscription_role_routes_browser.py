"""Settings › Agents through controlled APIs; no runtime or login: the list of heads, and an agent's page
with its own Save.

Reviewers are catalog rows marked Reviewer, so every reviewer is edited on its agent's page."""
from __future__ import annotations

import json
import os
from urllib.parse import parse_qs, urlparse

import pytest
from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import open_entry, open_settings, press_editor_save, settings_page

pytestmark = [pytest.mark.ui_browser]
subscription_ui = setup_browser.subscription_ui
capture = setup_browser.capture
def settings_saves(ui):
    """Each entity's write, including a Save carried only by the checker endpoint."""
    return [body.get('settings', {}) if path == '/api/owner/safety-model' else body
            for path, body in ui['posts'] if path in ('/api/settings', '/api/owner/safety-model')]
# Every route picker offers an API lane per provider whose credential is
# stored, so a fixture that selects one advertises that provider's key first.
API_KEYS = {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"}


def api_lane(ui, provider="openrouter"):
    """Store `provider`'s key in the served settings and return its route choice."""
    ui["settings"][API_KEYS[provider]] = "***set***"
    return f"api:{provider}"


@pytest.fixture
def role_ui(subscription_ui):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY, MODEL_ROLE_OPTION_KEYS

    ui = subscription_ui
    settings = ui["settings"]
    meta = settings["_meta"]
    # This fixture serves saved maps except for the retained tier's launch inputs.
    tiers = MODEL_PROCESSING_PREFERENCES_KEY
    settings.update(USE_LOCAL_LIGHT=False, USE_LOCAL_FALLBACK=False)
    for key in ("OUROBOROS_MODEL_LIGHT", "USE_LOCAL_LIGHT", "OUROBOROS_MODEL_FALLBACKS", "USE_LOCAL_FALLBACK"):
        meta["tokens"][key] = f"fixture-{key.lower()}"

    def settings_route(route):
        if route.request.method == "POST":
            payload = route.request.post_data_json
            path = urlparse(route.request.url).path
            role = payload.get("role_options")
            if path == "/api/owner/safety-model" and not role:
                return route.fallback()
            ui["posts"].append((path, payload))
            fields = dict(payload["settings"]) if path == "/api/owner/safety-model" else {
                key: value for key, value in payload.items() if key not in ("if_unchanged", "role_options")}
            result = {"ok": True, "status": "saved", "saved": True, "restart_required": False}
            search = ('OUROBOROS_WEBSEARCH_BACKEND', 'OUROBOROS_WEBSEARCH_MODEL')
            if any(key in fields for key in search):
                tokens = ui['settings']['_meta']['tokens']
                if payload.get('if_unchanged') != {key: tokens[key] for key in search}:
                    route.fulfill(status=409, json={'saved': False, 'code': 'settings_changed_elsewhere'})
                    return
                result['changes'] = {}
                for key in fields.keys() & set(search):
                    tokens[key] += '-next'
                    result['changes'][key] = {'old': ui['settings'].get(key), 'new': fields[key], 'token': tokens[key]}
            if role:
                for key in fields.keys() & set(MODEL_ROLE_OPTION_KEYS):
                    assert list(fields[key]) == [role]
                    fields[key] = {**settings.get(key, {}), **fields[key]}
                    if key == tiers and (retained := meta.get("retained_tier")):
                        retained.update(launch=fields[key], chosen=sorted({*retained.get("chosen", []), role}))
                    meta["tokens"][key] += "-next"
                    result.setdefault("changes", {})[key] = {"withheld": "structure", "token": meta["tokens"][key]}
            settings.update(fields)
        else:
            saved = {key: list(settings[key]) for key in MODEL_ROLE_OPTION_KEYS if key in settings}
            if retained := meta.get("retained_tier"):
                saved[tiers] = retained.get("chosen", [])
            meta["role_options_saved"] = saved
            result = settings
        route.fulfill(content_type="application/json", body=json.dumps(result))

    ui["page"].route("**/api/settings", settings_route)
    ui["page"].route("**/api/owner/safety-model", settings_route)
    ui["page"].route("**/api/owner/runtime-mode", lambda route: route.fulfill(
        content_type="application/json", body=json.dumps({"ok": True, "saved": True,
            "runtime_mode": "advanced", "restart_required": False})))
    return ui


def configure_mixed(ui):
    target = "claudexor::opaque-source=gpt-test"
    actors = {"enabled": True, "items": [
        {"subagent_id": "native", "recommended_use": "Inspect the project.", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": target, "credential_profile_id": "personal"}},
        {"subagent_id": "direct", "recommended_use": "Direct API model.", "review_eligible": True,
         "delivery": "packet", "route": {"kind": "api_model", "target_id": "openai::gpt-api"}},
        {"subagent_id": "agent", "recommended_use": "Existing agent session.",
         "route": {"kind": "agent_session", "target_id": "codex=gpt-test", "credential_profile_id": "personal"}},
    ]}
    ui["settings"].update(OUROBOROS_SUBAGENTS=actors)
    ui["fixture"]["catalog"]["model_sources"] = [
        {"id": "opaque-source", "label": "Codex", "credentialHarness": "codex"},
    ]
    ui["fixture"]["catalog"]["items"] = [
        {"value": target, "id": "gpt-test", "source_id": "opaque-source"},
        {"value": "openai::gpt-api", "id": "gpt-api"},
    ]


def open_models(ui, slot='main'):
    page = ui['page']
    page.goto(ui['url'] + '/#settings')
    open_settings(page, 'models/role/' + slot)
    page.locator('[data-model-role-model]').wait_for(state='visible')
    return page


def test_settings_light_shows_the_smaller_window_without_saving_a_light_override(role_ui, monkeypatch, tmp_path):
    from playwright.sync_api import expect
    from ouroboros import capability_evidence as ce
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.llm import LLMClient
    from ouroboros.response_limits import response_limit_preview

    ui = role_ui
    model = 'claudexor::codex=gpt-test'
    ui['settings'].update(OUROBOROS_MODEL=model, OUROBOROS_MODEL_LIGHT='',
                          OUROBOROS_MODEL_ACCOUNTS={'main': 'personal', 'light': 'work'},
                          OUROBOROS_MODEL_CONTEXT_WINDOWS={'main': 1_200_000})

    def catalog(source, profile=None, **_kw):
        profile = profile or 'personal'
        return {'source': source, 'credentialProfileId': profile, 'accountFingerprint': f'identity-{profile}',
                'observedAt': ce.utc_now_iso(), 'provenance': 'fixture', 'models': [
                    {'id': 'gpt-test', 'maxContextWindow': 500_000 if profile == 'work' else 872_000}]}

    def preview(query):
        def value(key, default=''):
            return query.get(key, [default])[0]
        settings = ui['settings']
        route = _active_main_route(settings, model_override=value('model'), use_local_override=value('local') == 'true')
        return response_limit_preview(tmp_path, route, account=value('account'), settings=settings, role=value('role'),
            window=int(value('window')), window_from=value('window_from'), window_account=value('window_account'))

    monkeypatch.setattr(LLMClient, 'claudexor_model_catalog', staticmethod(catalog))
    ui['backend']['response_preview'] = preview
    page = open_models(ui, slot='light')
    row = page.locator('[data-model-role="light"]')
    row.locator('.model-role-details > summary').click()
    note = row.locator('[data-model-context-note]')
    field = row.locator('[data-model-role-context]')
    expect(note).to_contain_text('Window 500k tokens (from the server)')
    expect(note).to_contain_text('Main is set to 1.2M; this account has a smaller confirmed window')
    expect(field).to_have_value('')
    expect(row.locator('[data-model-role-status]')).to_contain_text('500K window')
    capture(page, f"settings-light-account-window-{os.environ.get('OUROBOROS_UI_BROWSER_ENGINE', 'chromium')}")
    setup_browser.capture_window_themes(page, 'settings-light-inherited-window', note)

    field.fill('700000')
    expect(note).to_contain_text('Window 700k tokens (set in Settings)')
    setup_browser.capture_window_themes(page, 'settings-light-own-window', note)
    field.fill('0')
    expect(note).to_contain_text('Window 500k tokens (from the server)')
    draft = field.input_value()
    account = row.locator('[data-model-role-account]')
    pattern = '**/api/settings?*account=personal&role=light&*'
    held = []
    page.route(pattern, lambda route: held.append(route))
    with page.expect_request(pattern) as pending:
        account.select_option('personal')
    query = parse_qs(urlparse(pending.value.url).query)
    assert (query['model'], query['window_from'], query['window']) == ([model], ['main'], ['1200000'])
    expect(note).to_have_text('Context limit not known for this route.')
    expect(row.locator('[data-response-note]')).to_have_text('Reading…')
    expect(account).to_have_value('personal')
    expect(field).to_have_value(draft)
    setup_browser.capture_window_themes(page, 'settings-light-window-reading', row)
    assert held
    for response in held:
        response.fulfill(status=503, json={'error': 'The window preview could not be read.'})
    expect(row.locator('[data-response-note]')).to_contain_text('The window preview could not be read.')
    expect(note).to_have_text('Context limit not known for this route.')
    expect(account).to_have_value('personal')
    expect(field).to_have_value(draft)
    setup_browser.capture_window_themes(page, 'settings-light-window-unavailable', row)
    page.unroute(pattern)
    account.select_option('work')
    expect(note).to_contain_text('Window 500k tokens (from the server)')
    account.select_option('personal')
    expect(note).to_contain_text('Window 1.2M tokens (inherited from Main)')
    assert not settings_saves(ui)


def test_settings_api_light_uses_main_but_shows_its_own_window(role_ui, tmp_path):
    from playwright.sync_api import expect
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.response_limits import response_limit_preview

    ui = role_ui
    api_lane(ui, 'openai')
    ui['settings'].update(OUROBOROS_MODEL='openai::gpt-api', OUROBOROS_MODEL_LIGHT='',
                          OUROBOROS_MODEL_CONTEXT_WINDOWS={'main': 1_200_000, 'light': 700_000})
    ui['fixture']['catalog']['items'].append({'value': 'openai::gpt-api', 'id': 'gpt-api', 'provider_id': 'openai'})

    def preview(query):
        settings = ui['settings']
        route = _active_main_route(settings, model_override=query['model'][0], use_local_override=False)
        return response_limit_preview(tmp_path, route, settings=settings, role=query['role'][0], window=int(query['window'][0]),
                                      window_from=query.get('window_from', [''])[0])

    ui['backend']['response_preview'] = preview
    page = open_models(ui, slot='light')
    row = page.locator('[data-model-role="light"]')
    expect(row.locator('[data-model-role-source]')).to_have_value('inherit')
    status = row.locator('[data-model-role-status]')
    expect(status).to_contain_text('Uses Main')
    expect(status).to_contain_text('700K window')
    expect(status).not_to_contain_text('1.2M')
    row.locator('.model-role-details > summary').click()
    expect(row.locator('[data-model-role-context]')).to_have_value('700000')
    note = row.locator('[data-model-context-note]')
    expect(note).to_contain_text('Window 700k tokens (set in Settings)')
    expect(note).not_to_contain_text('1.2M')
    setup_browser.capture_window_themes(page, 'settings-api-light-own-window', row)
    assert not settings_saves(ui)


@pytest.mark.parametrize('stock_public', [False, True])
@pytest.mark.parametrize('surface', ['main', 'agents'])
def test_model_picker_roundtrips_openrouter_native_model_and_connection(role_ui, monkeypatch, tmp_path, stock_public, surface):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial

    import httpx
    from ouroboros import capability_evidence as ce, net_transport, openrouter_attribution
    from ouroboros.gateway.models import _api_catalog
    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import _create_fn, resolve_target
    from ouroboros.pricing import infer_api_key_type, infer_provider_from_model
    from tests.test_capability_route import _shipped_window_ack

    gateway = 'https://gateway.invalid:443/Tenant'
    gateway_wire = 'https://gateway.invalid/Tenant'
    public = 'https://openrouter.ai/api/v1'
    direct = 'https://api.openai.com/v1'
    models = {gateway_wire: ['openai::foo', 'claude-native', 'vendor/model'], public: ['vendor/model'], direct: ['foo']}
    seen = []

    def sink(request):
        url = str(request.url)
        if request.method == 'GET' and url.removesuffix('/models') in models:
            return httpx.Response(200, json={'data': [{'id': ident} for ident in models[url.removesuffix('/models')]]})
        assert request.method == 'POST' and url.removesuffix('/chat/completions') in models
        seen.append((url, json.loads(request.content)['model'], request.headers['Authorization']))
        return httpx.Response(200, json={'object': 'chat.completion', 'choices': []})

    transport = httpx.MockTransport(sink)
    ui = role_ui
    settings = ui['settings']
    settings.update(OUROBOROS_MODEL='openai::before', OPENROUTER_API_KEY='fixture-gateway-key',
                    OPENAI_API_KEY='fixture-direct-key', OUROBOROS_CONNECTIONS=[
                        {'kind': 'openrouter', 'name': 'public', 'api_key': 'fixture-public-key'},
                    ])
    obsolete = _shipped_window_ack('vendor/model', gateway)
    assert ce._save(tmp_path, {'owner_acks': {obsolete['route_fp']: obsolete}})
    if surface == 'agents':
        settings['OUROBOROS_SUBAGENTS'] = {'enabled': True, 'items': [
            {'subagent_id': agent, 'recommended_use': 'Inspect the project.',
             'route': {'kind': 'api_model', 'target_id': value}}
            for agent, value in [('sample', 'another/model'), ('legacy', 'vendor/model')]
        ]}
    monkeypatch.setattr(openrouter_attribution, 'OPENROUTER_BASE_URL', public if stock_public else gateway)
    with monkeypatch.context() as mocks, ThreadPoolExecutor(max_workers=1) as executor:
        mocks.setattr(httpx, 'AsyncClient', partial(httpx.AsyncClient, transport=transport))
        catalog = executor.submit(asyncio.run, _api_catalog(settings, None, None)).result()
    assert not catalog['errors']
    builtin = {'vendor/model'} if stock_public else {'vendor/model', 'openrouter::openai::foo', 'openrouter::claude-native'}
    ui['backend']['catalog_response'] = catalog
    monkeypatch.setattr(net_transport, 'keepalive_http_client', lambda **_kwargs: httpx.Client(transport=transport))
    cases = [('openrouter', 'vendor/model', 'vendor/model', public, 'fixture-gateway-key')] if stock_public else [
        ('openrouter', 'openrouter::openai::foo', 'openai::foo', gateway_wire, 'fixture-gateway-key'),
        ('openrouter', 'openrouter::claude-native', 'claude-native', gateway_wire, 'fixture-gateway-key'),
        ('openrouter', 'vendor/model', 'vendor/model', gateway_wire, 'fixture-gateway-key'),
    ]
    cases += [
        ('openrouter@public', 'openrouter@public::vendor/model', 'vendor/model', public, 'fixture-public-key'),
        ('openai', 'openai::foo', 'foo', direct, 'fixture-direct-key'),
    ]
    for lane, setting, ident, base, key in cases:
        agent = 'legacy' if lane == 'openrouter' and ident == 'vendor/model' else 'sample'
        if surface == 'agents':
            row = open_agent(ui, agent, fresh=False) if seen else open_agent(ui, agent)
            page = ui['page']
            source = row.locator('[data-subagent-field="route"]')
            field = row.locator('[data-subagent-field="model"]')
        else:
            if agent == 'legacy':
                settings['OUROBOROS_MODEL'] = 'vendor/model'
            page = open_models(ui)
            row = page.locator('[data-model-role="main"]')
            source = row.locator('[data-model-role-source]')
            field = row.locator('[data-model-role-model]')
        source_changed = source.input_value() != 'api:' + lane
        if source_changed:
            source.select_option('api:' + lane)
        elif agent != 'legacy':
            field.fill('')  # keep the desired suggestion within the editable field's search
        field.click()
        popup = page.locator('[role="listbox"]:visible')
        popup.locator(f'[data-model-value="{ident}"]').click(timeout=5000)
        assert field.input_value() == ident
        before = len(ui['posts'])
        result = press_editor_save(page)
        if surface == 'main' and agent == 'legacy':
            assert result == 'Nothing to save.'
            assert ui['posts'][before:] == []
        elif surface == 'main':
            writes = ui['posts'][before:]
            assert len(writes) == 1 and writes[0][0] == '/api/owner/safety-model', (lane, result, writes)
            body = writes[0][1]
            guards = {'OUROBOROS_MODEL', 'USE_LOCAL_MAIN', 'OUROBOROS_MODEL_ACCOUNTS',
                      'OUROBOROS_MODEL_PROCESSING_PREFERENCES'}
            if source_changed:
                guards.add('OUROBOROS_MODEL_CONTEXT_WINDOWS')
            assert body == {'settings': {'OUROBOROS_MODEL': setting},
                            'if_unchanged': {key: settings['_meta']['tokens'][key] for key in guards}}
            assert settings['OUROBOROS_MODEL'] == setting and result.startswith('Saved')
        else:
            assert result.startswith('Saved')
        if surface == 'agents':
            saved = next(row['route']['target_id'] for row in saved_catalog(ui)['items'] if row['subagent_id'] == agent)
            open_agent(ui, agent, fresh=False)
            if ident == 'openai::foo':
                capture(page, 'agents-native-id-reopened')
        else:
            saved = settings['OUROBOROS_MODEL'] if agent == 'legacy' else settings_saves(ui)[-1]['OUROBOROS_MODEL']
            open_settings(page, 'models')
            open_settings(page, 'models/role/main')
        assert saved == setting
        assert source.input_value() == 'api:' + lane and field.input_value() == ident
        provider = lane.split('@')[0]
        target = resolve_target(saved, settings)
        assert target['provider'] == infer_api_key_type(saved) == infer_provider_from_model(saved) == provider
        with LLMClient._new_remote_client(target) as sdk:
            _create_fn(sdk, target)(model=target['resolved_model'], messages=[{'role': 'user', 'content': '2+2?'}])
        assert seen[-1] == (f'{base}/chat/completions', ident, f'Bearer {key}')
        if ident == 'vendor/model':
            route = target['capability_route']
            window = ce.probe(tmp_path, provider=route['provider'], model=saved, base_url=route['base_url'], allow_fetch=False)
            if base == gateway_wire:
                assert (window.window_tokens, window.source) == (200000, ce.SOURCE_OWNER_ACK)
            else:
                assert window.source != ce.SOURCE_OWNER_ACK
    assert len(seen) == len(cases)
    assert {item['value'] for item in catalog['items']} == builtin | {'openai::foo', 'openrouter@public::vendor/model'}
    assert ce._read(tmp_path)['owner_acks'][obsolete['route_fp']] == obsolete


@pytest.mark.parametrize('saved', ['vendor/model', 'openrouter::vendor/model'])
@pytest.mark.parametrize('filter_first', [False, True], ids=['direct', 'filtered'])
def test_main_reselect_keeps_saved_gateway_window_until_source_changes(role_ui, monkeypatch, tmp_path, saved, filter_first):
    from playwright.sync_api import expect
    from ouroboros import capability_evidence as ce, openrouter_attribution
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.response_limits import response_limit_preview
    from tests.test_capability_route import _shipped_window_ack

    ui = role_ui
    gateway = 'https://gateway.invalid/Tenant'
    monkeypatch.setattr(openrouter_attribution, 'OPENROUTER_BASE_URL', gateway)
    ui['settings'].update(OUROBOROS_MODEL=saved, OPENROUTER_API_KEY='fixture-gateway-key', OPENAI_API_KEY='fixture-direct-key',
                          OUROBOROS_CONNECTIONS=[{'kind': 'openrouter', 'name': 'public',
                                                  'api_key': 'fixture-public-key'}])
    ack = _shipped_window_ack(saved, gateway)
    assert ce._save(tmp_path, {'owner_acks': {ack['route_fp']: ack}})
    ui['fixture']['catalog']['items'] = [
        {'provider_id': 'openrouter', 'id': 'vendor/model', 'value': 'vendor/model'},
        {'provider_id': 'openrouter@public', 'id': 'vendor/model', 'value': 'openrouter@public::vendor/model'},
    ]

    def preview(query):
        return response_limit_preview(tmp_path, _active_main_route(ui['settings'], model_override=query['model'][0]),
                                      settings=ui['settings'], window=0)

    ui['backend']['response_preview'] = preview
    page = open_models(ui)
    row = page.locator('[data-model-role="main"]')
    source = row.locator('[data-model-role-source]')
    field = row.locator('[data-model-role-model]')
    window_note = row.locator('[data-model-context-note]')
    assert field.input_value() == 'vendor/model' and source.input_value() == 'api:openrouter'

    def choose_model():
        field.click()
        page.locator('[role="listbox"]:visible [data-model-value="vendor/model"]').click(timeout=5000)

    row.locator('.model-role-details:has([data-model-context-note]) > summary').click()
    expect(window_note).to_contain_text('Window 200k tokens (your confirmation)')
    if filter_first:
        field.fill('vendor/mo')
    choose_model()
    outcome = press_editor_save(page)
    assert ui['settings']['OUROBOROS_MODEL'] == saved
    assert outcome == 'Nothing to save.' and not settings_saves(ui)
    expect(window_note).to_contain_text('Window 200k tokens (your confirmation)')
    assert preview({'model': [saved]})['window_ack'] is True
    capture(page, f'main-gateway-reselection-{"explicit" if "::" in saved else "bare"}-{filter_first}')

    source.select_option('api:openrouter@public')
    choose_model()
    assert press_editor_save(page).startswith('Saved')
    assert settings_saves(ui)[-1]['OUROBOROS_MODEL'] == 'openrouter@public::vendor/model'
    assert not preview({'model': ['openrouter@public::vendor/model']})['window_ack']
    assert ce._read(tmp_path)['owner_acks'] == {ack['route_fp']: ack}
    field.fill('openai::owner-model')  # Explicit typing is not an OpenRouter catalog selection.
    assert press_editor_save(page).startswith('Saved')
    assert settings_saves(ui)[-1]['OUROBOROS_MODEL'] == 'openai::owner-model'


def open_agents(ui):
    """Settings › Agents: the list, once its heads are drawn."""
    page = ui["page"]
    page.goto(ui["url"] + "/#settings")
    open_settings(page, "agents").locator("[data-entry-id]").first.wait_for(state="visible")
    return page


def open_agent(ui, agent_id, *, fresh=True):
    """One agent's page, opened from the list; returns the page's form (its `[data-subagent-row]`)."""
    page = open_agents(ui) if fresh else ui["page"]
    if not fresh:
        open_settings(page, "agents").locator("[data-entry-id]").first.wait_for(state="visible")
    return open_entry(page, agent_id).locator("[data-subagent-row]")


def roster_writes(ui):
    """Every roster the owner transaction wrote, in order."""
    return [body["settings"]["OUROBOROS_SUBAGENTS"] for path, body in ui["posts"]
            if path == "/api/owner/safety-model" and "OUROBOROS_SUBAGENTS" in (body.get("settings") or {})]


def saved_catalog(ui):
    actors = roster_writes(ui)[-1]
    return json.loads(actors) if isinstance(actors, str) else actors


@pytest.mark.parametrize('saved', ['vendor/model', 'openrouter::vendor/model', 'openrouter::openai::foo'])
def test_agent_filtered_reselection_keeps_saved_route(role_ui, saved):
    ui = role_ui
    native = saved.removeprefix('openrouter::')
    api_lane(ui)
    ui['settings'].update(OUROBOROS_CONNECTIONS=[{'kind': 'openrouter', 'name': 'public', 'api_key': 'fixture-public-key'}],
                          OUROBOROS_SUBAGENTS={'enabled': True, 'items': [
                              {'subagent_id': 'sample', 'recommended_use': 'Inspect the project.',
                               'route': {'kind': 'api_model', 'target_id': saved}}]})
    ui['fixture']['catalog']['items'] = [
        {'provider_id': lane, 'id': model, 'value': value}
        for lane, model, value in [('openrouter', 'vendor/model', 'vendor/model'),
                                   ('openrouter', 'openai::foo', 'openrouter::openai::foo'),
                                   ('openrouter@public', native, f'openrouter@public::{native}')]
    ]
    row = open_agent(ui, 'sample')
    page = ui['page']
    field = row.locator('[data-subagent-field="model"]')
    source = row.locator('[data-subagent-field="route"]')

    def choose(model):
        field.fill(model.split('::')[0] if '::' in model else model[:-3])
        page.locator(f'[role="listbox"]:visible [data-model-value="{model}"]').click(timeout=5000)

    assert field.input_value() == native
    choose(native)
    assert source.input_value() == 'api:openrouter' and field.input_value() == native
    assert press_editor_save(page).startswith('Saved')
    assert saved_catalog(ui)['items'][0] == {
        'subagent_id': 'sample', 'recommended_use': 'Inspect the project.',
        'route': {'kind': 'api_model', 'target_id': saved},
    }
    capture(page, f'agent-filtered-reselection-{saved.replace("/", "_").replace(":", "_")}')

    source.select_option('api:openrouter@public')
    choose(native)
    assert press_editor_save(page).startswith('Saved')
    assert saved_catalog(ui)['items'][0]['route']['target_id'] == f'openrouter@public::{native}'
    field.fill('openai::owner-model')
    assert press_editor_save(page).startswith('Saved')
    assert saved_catalog(ui)['items'][0]['route']['target_id'] == 'openai::owner-model'


def wait_for_switch(page, agent_id, on):
    """An agent's switch on the list shows `on` and its write has settled."""
    page.wait_for_function("""([id, on]) => {
        const input = document.querySelector(`#page-settings [data-entry-id="${id}"] [data-entry-switch]`);
        return input && input.checked === on && input.getAttribute('aria-busy') !== 'true'; }""", arg=[agent_id, on])


@pytest.mark.parametrize("width", [1360, 390])
def test_subscription_accounts_roundtrip_existing_editors(role_ui, width):
    ui = role_ui
    configure_mixed(ui)
    api_lane(ui, "openai")
    ui["page"].set_viewport_size({"width": width, "height": 900})
    page = open_agents(ui)
    level = settings_page(page, "agents")
    assert [row.get_attribute("data-entry-id") for row in level.locator("[data-entry-id]").all()] == ["native", "direct", "agent"]
    # A chip's words and count as read (flex items: innerText breaks the line between them).
    assert [" ".join(chip.inner_text().split()) for chip in level.locator("[data-agents-filter]").all()][:2] == ["All 3", "Reviewers 2"]
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    capture(page, f"role-reviewers-{width}")

    # A subscription model on its agent's page: source, model and the pinned account, then its own Save.
    raw = open_agent(ui, "native", fresh=False)
    page.wait_for_function("""() => document.querySelector('[data-subagent-field="route"]')
        ?.querySelector('option[value="subscription:opaque-source"]')""")
    assert raw.locator('[data-subagent-field="route"]').input_value() == "subscription:opaque-source"
    assert raw.locator('[data-subagent-field="model"]').input_value() == "gpt-test"
    assert raw.locator('[data-subagent-field="account"]').input_value() == "personal"
    assert raw.locator('[data-subagent-field="review_eligible"]').is_checked()
    raw.locator('[data-subagent-field="model"]').fill("gpt-next")
    raw.locator('[data-subagent-field="account"]').select_option("work")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    capture(page, f"role-actors-{width}")
    assert press_editor_save(page).startswith("Saved")
    assert len(roster_writes(ui)) == 1 and not [body for path, body in ui["posts"] if path == "/api/settings"]

    # A direct API row has no account; a session keeps its pin, and its Reviewer mark writes at once.
    direct = open_agent(ui, "direct", fresh=False)
    assert direct.locator('[data-subagent-field="account"]').count() == 0
    assert direct.locator('[data-subagent-field="delivery"]').input_value() == "packet"
    agent = open_agent(ui, "agent", fresh=False)
    assert agent.locator('[data-subagent-field="account"]').input_value() == "personal"
    mark = agent.locator('[data-subagent-field="review_eligible"]')
    assert not mark.is_checked()
    agent.locator('.agent-use:has([data-subagent-field="review_eligible"]) .ui-switch').click()
    page.wait_for_function("""() => { const input = document.querySelector('#page-settings [data-subagent-field="review_eligible"]');
        return input && input.checked && input.getAttribute('aria-busy') !== 'true'; }""")
    assert len(roster_writes(ui)) == 2
    items = saved_catalog(ui)["items"]
    assert items[0]["route"] == {
        "kind": "api_model", "target_id": "claudexor::opaque-source=gpt-next", "credential_profile_id": "work"}
    assert items[1]["route"] == {"kind": "api_model", "target_id": "openai::gpt-api"}
    assert items[1]["delivery"] == "packet"
    assert items[2]["route"]["kind"] == "agent_session"
    assert [row.get("review_eligible") for row in items] == [True, True, True]
    assert all("OUROBOROS_REVIEWER_SLOTS" not in (body.get("settings") or body) for _path, body in ui["posts"]), (
        "review lanes are never authored")
    raw = open_agent(ui, "native")
    assert raw.locator('[data-subagent-field="account"]').input_value() == "work"
    assert open_agent(ui, "agent", fresh=False).locator('[data-subagent-field="review_eligible"]').is_checked()
    assert not any("login" in path for path, _ in ui["posts"])


def refresh_agent_catalog(ui):
    """An account change refreshes the open form's own model catalog."""
    page = ui["page"]
    profile = ui["fixture"]["status"]["profiles"]["profiles"][0]["profile"]
    profile["display_name"] = profile.get("display_name", "Personal") + "!"
    with page.expect_response(lambda response: "/api/model-catalog?source_id=" in response.url):
        page.evaluate("async () => (await import('/static/modules/claudexor_status_store.js')).claudexorStatus.refresh()")


def test_source_switch_and_catalog_refresh_keep_focus_and_draft(role_ui):
    ui = role_ui
    configure_mixed(ui)
    lane = api_lane(ui, 'openai')
    api_lane(ui, 'openrouter')
    row = open_agent(ui, "native")
    page = ui["page"]
    page.wait_for_function("""() => document.querySelector('[data-subagent-field="route"]')
        ?.querySelector('option[value="subscription:opaque-source"]')""")
    query = "/api/model-catalog?source_id=opaque-source&credential_profile_id=personal"
    assert any(url.endswith(query) for url in ui["reads"])
    with page.expect_response("**/api/model-catalog?provider_id=openai"):
        row.locator('[data-subagent-field="route"]').select_option(lane)
    assert row.locator('[data-subagent-field="account"]').count() == 0
    # A source change clears only source-bound fields: the Reviewer mark stays.
    assert row.locator('[data-subagent-field="review_eligible"]').is_checked()
    row.locator('[data-subagent-field="route"]').select_option("subscription:opaque-source")
    assert row.locator('[data-subagent-field="account"]').count() == 1
    field = row.locator('[data-subagent-field="model"]')
    field.fill("gpt-manual")
    row.scroll_into_view_if_needed()
    field.focus()
    field.evaluate("e => e.setSelectionRange(3, 3)")
    scroller = settings_page(page, "agents/native")
    before = scroller.evaluate("e => e.scrollTop")
    refresh_agent_catalog(ui)
    assert page.evaluate("document.activeElement.getAttribute('data-subagent-field') === 'model'")
    assert field.input_value() == "gpt-manual"
    assert field.evaluate("e => e.selectionStart") == 3
    assert scroller.evaluate("e => e.scrollTop") == before
    assert not any(url.endswith(("/api/model-catalog", "provider_id=openrouter")) for url in ui["reads"])
    capture(page, "role-source-refresh-focus")


def test_a_reviewer_row_names_its_delivery_cost_and_last_run(role_ui):
    ui = role_ui
    configure_mixed(ui)
    api_lane(ui, "openai")
    ui["backend"]["review_pool"] = {
        "pool": [{"subagent_id": "native", "last_execution": {
            "effective": {"route": "api_model", "model": "gpt-test", "credential_profile_id": "personal"},
            "review_record_id": "rev_42"}}],
        "excluded": [], "last_executions": {}, "config_error": "", "migration": None,
        "row_costs": {"direct": {"usd_per_review": 0.42, "basis": "observed_reviews", "reviews": 2, "low": 0.4, "high": 0.44}},
    }
    native = open_agent(ui, "native")
    page = ui["page"]
    page.wait_for_function("() => document.querySelector('[data-subagent-last-review]:not([hidden])')")
    # Cost and history are an agent's facts behind Details & history; a marked API row also prices its delivery.
    assert native.locator("[data-subagent-review-facts]").text_content() == "uses a session seat and time"
    assert native.locator("[data-subagent-last-review] dd").text_content() == (
        "API model · gpt-test · account personal · record rev_42")
    agent = open_agent(ui, "agent", fresh=False)
    assert agent.locator("[data-subagent-field=\"delivery\"]").count() == 0, "delivery is for API reviewers"
    direct = open_agent(ui, "direct", fresh=False)
    page.wait_for_function("() => /0\\.42/.test(document.querySelector('[data-subagent-review-facts]')?.textContent || '')")
    facts = direct.locator("[data-subagent-review-facts]").text_content()
    assert facts == direct.locator("[data-subagent-delivery-cost]").inner_text() == (
        "≈$0.42 per review (median of 2 measured, $0.40–$0.44)")
    delivery = direct.locator('[data-subagent-field="delivery"]')
    assert delivery.input_value() == "packet"
    direct.scroll_into_view_if_needed()
    capture(page, "role-reviewer-facts")
    delivery.select_option("native")
    # An edited route is priced only after it is saved: never its old price.
    direct.locator('[data-subagent-field="model"]').fill("gpt-api-next")
    assert "≈$0.42" not in direct.locator("[data-subagent-review-facts]").text_content()
    assert press_editor_save(page).startswith("Saved")
    items = saved_catalog(ui)["items"]
    assert "delivery" not in items[1] and items[1]["review_eligible"] is True


def test_models_does_not_guess_a_credential_family_when_source_mapping_is_unread(role_ui):
    ui = role_ui
    configure_mixed(ui)
    ui["settings"]["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "personal"}
    ui["fixture"]["catalog"]["model_sources"] = []
    page = ui["page"]
    page.goto(ui["url"] + "/#settings")
    open_settings(page, 'models/role/main')
    main = page.locator('[data-model-role="main"]')
    account = main.locator('[data-model-role-account]')
    page.wait_for_function("() => document.querySelector('[data-model-role=main] [data-model-role-account]')?.value === 'personal'")
    assert "not checked" in account.locator('option[value="personal"]').inner_text()
    assert account.locator('option[value="work"]').count() == 0
    page.evaluate("""detail => document.dispatchEvent(new CustomEvent(
        'settings-model-catalog:updated', {detail}))""", ui["fixture"]["catalog"])
    assert account.input_value() == "personal"
    assert account.locator('option[value="work"]').count() == 0
    capture(page, "role-models-unknown-mapping")
    press_editor_save(page)
    saved = ui["settings"]["OUROBOROS_MODEL_ACCOUNTS"]
    if isinstance(saved, str):
        saved = json.loads(saved)
    assert saved["main"] == "personal"


def test_catalog_failure_recovery_and_empty_read_keep_an_agents_form_nodes_and_draft(role_ui):
    """An agent's page while the model catalogue fails, recovers and reads empty: the form keeps its nodes, the
    caret and the unsaved model; the failure is said on the page, and the page's own Save writes the draft."""
    from playwright.sync_api import expect
    ui = role_ui
    configure_mixed(ui)
    row = open_agent(ui, "native")
    page = ui["page"]
    page.wait_for_function("""() => document.querySelector('[data-subagent-field="route"]')
        ?.querySelector('option[value="subscription:opaque-source"]')""")
    field = row.locator('[data-subagent-field="model"]')
    source, account = row.locator('[data-subagent-field="route"]'), row.locator('[data-subagent-field="account"]')
    field.fill("gpt-owner-unsaved")
    field.evaluate("e => { window.catalogDraftNode = e; e.setSelectionRange(4, 9); }")
    source.evaluate("e => { window.catalogSourceNode = e; }")
    account.evaluate("e => { window.catalogAccountNode = e; }")
    response = {"status": 503, "body": {"error": "catalog temporarily offline"}}
    page.route("**/api/model-catalog*", lambda route: route.fulfill(
        status=response["status"], content_type="application/json", body=json.dumps(response["body"])))
    problem = settings_page(page, "agents/native").locator("[data-subagents-read-problem]")
    for status, body in [
        (503, {"error": "catalog temporarily offline"}),
        (200, ui["fixture"]["catalog"]),
        (200, {"items": [], "model_sources": [], "errors": []}),
        (503, {"error": "catalog temporarily offline"}),
    ]:
        response.update(status=status, body=body)
        refresh_agent_catalog(ui)
        if status == 503:
            expect(problem).to_contain_text("catalog temporarily offline")
        else:
            expect(problem).not_to_contain_text("catalog temporarily offline")
        assert field.evaluate("e => e === window.catalogDraftNode && document.activeElement === e")
        assert field.evaluate("e => [e.selectionStart, e.selectionEnd]") == [4, 9]
        assert field.input_value() == "gpt-owner-unsaved"
        assert source.evaluate("e => e === window.catalogSourceNode") and source.input_value() == "subscription:opaque-source"
        assert account.evaluate("e => e === window.catalogAccountNode") and account.input_value() == "personal"
        assert ("catalog temporarily offline" in problem.text_content()) is (status == 503)
    capture(page, "catalog-recovery-draft-actor")
    assert press_editor_save(page).startswith("Saved")
    saved = saved_catalog(ui)["items"][0]
    assert saved["route"] == {"kind": "api_model", "target_id": "claudexor::opaque-source=gpt-owner-unsaved",
                              "credential_profile_id": "personal"}
    assert saved["review_eligible"] is True


def test_catalog_failure_recovery_and_empty_read_keep_real_editor_nodes_and_draft(role_ui):
    from playwright.sync_api import expect
    ui = role_ui
    configure_mixed(ui)
    ui["settings"]["OUROBOROS_MODEL"] = "claudexor::opaque-source=gpt-test"
    ui["settings"]["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "personal"}
    page = open_models(ui)
    row_selector, source_selector, model_selector, account_selector = (
        '[data-model-role="main"]', '[data-model-role-source]', '[data-model-role-model]', '[data-model-role-account]')
    row = page.locator(row_selector).first
    field = row.locator(model_selector)
    field.fill("gpt-owner-unsaved")
    field.evaluate("e => { window.catalogDraftNode = e; e.setSelectionRange(4, 9); }")
    row.locator(source_selector).evaluate("e => { window.catalogSourceNode = e; }")
    row.locator(account_selector).evaluate("e => { window.catalogAccountNode = e; }")
    response = {"status": 503, "body": {"error": "catalog temporarily offline"}}
    page.route("**/api/model-catalog?*", lambda route: route.fulfill(
        status=response["status"], content_type="application/json", body=json.dumps(response["body"])))
    for status, body in [
        (503, {"error": "catalog temporarily offline"}),
        (200, ui["fixture"]["catalog"]),
        (200, {"items": [], "model_sources": [], "errors": []}),
        (503, {"error": "catalog temporarily offline"}),
    ]:
        response.update(status=status, body=body)
        page.evaluate("""window.dispatchEvent(new CustomEvent('ouro:settings-page-shown',
            { detail: { path: 'models/role/main' } }))""")
        assert field.evaluate("e => e === window.catalogDraftNode && document.activeElement === e")
        assert field.evaluate("e => [e.selectionStart, e.selectionEnd]") == [4, 9]
        assert field.input_value() == "gpt-owner-unsaved"
        assert row.locator(source_selector).evaluate("e => e === window.catalogSourceNode")
        assert row.locator(source_selector).input_value() == "subscription:opaque-source"
        assert row.locator(account_selector).evaluate("e => e === window.catalogAccountNode")
        assert row.locator(account_selector).input_value() == "personal"
        if status == 503:
            expect(row.locator("[data-model-role-status]")).to_contain_text("catalog temporarily offline")
        else:
            expect(row.locator("[data-model-role-status]")).not_to_contain_text("catalog temporarily offline")
    capture(page, "catalog-recovery-draft-models")
    page.locator('[data-model-role-model]').press('Escape')
    press_editor_save(page)
    saved = settings_saves(ui)[-1]
    assert saved["OUROBOROS_MODEL"] == "claudexor::opaque-source=gpt-owner-unsaved"
    assert ui["settings"]["OUROBOROS_MODEL_ACCOUNTS"]["main"] == "personal"


def test_image_generation_has_no_settings_default(role_ui):
    """Real Settings render/save keeps generation separate from chat model roles."""
    ui = role_ui
    configure_mixed(ui)
    ui['settings']['_meta']['tokens']['OUROBOROS_MODEL_VISION'] = 'fixture-vision'
    lane = api_lane(ui)
    page = open_models(ui, 'vision')
    assert page.locator('[data-model-role="image"]').count() == 0
    assert page.locator('[data-model-role="vision"]').count() == 1
    capture(page, "image-settings-model-selected-desktop")
    page.set_viewport_size({"width": 320, "height": 640})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    capture(page, "image-settings-model-selected-narrow")
    page.locator('[data-model-role-source]').select_option(lane)
    page.locator('[data-model-role-model]').fill('owner-vision')
    page.locator('[data-model-role-model]').press('Escape')
    actual = press_editor_save(page)
    assert actual.startswith('Saved'), actual
    saved = settings_saves(ui)[-1]
    assert saved['OUROBOROS_MODEL_VISION'] == 'owner-vision'
    assert saved['if_unchanged']['OUROBOROS_MODEL_VISION'] == 'fixture-vision'
    assert 'OUROBOROS_MODEL_IMAGE' not in saved


def test_open_agent_source_menu_gets_subscription_without_losing_focus(role_ui):
    from playwright.sync_api import expect

    ui, page = role_ui, role_ui["page"]
    configure_mixed(ui)
    api_lane(ui, "openai")
    pending = []
    page.route("**/api/model-catalog?view=sources", lambda route: pending.append(route))
    row = open_agent(ui, "direct")
    button = row.locator("[data-source-picker]")
    button.click()
    expect(button).to_be_focused()
    popup = page.locator(".ui-source-options[role=listbox]")
    expect(popup).to_be_visible()
    assert pending
    option = popup.get_by_role("option", name="Codex (model)", exact=True)
    expect(option).to_have_count(0)
    for route in pending:
        route.fulfill(json={"model_sources": ui["fixture"]["catalog"]["model_sources"], "items": [], "errors": []})
    expect(option).to_be_visible()
    expect(button).to_be_focused()
    option.click()
    expect(row.locator('[data-subagent-field="route"]')).to_have_value("subscription:opaque-source")
    expect(button).to_be_focused()
    assert not ui["posts"]
