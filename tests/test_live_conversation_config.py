"""Feature configuration checks credential availability without returning or logging values."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.contracts.realtime import (
    MODEL_UNAVAILABLE, CatalogModel, CatalogVoice, ProviderCatalog, RealtimeSetupError, RouteFacts,
)
from skills.live_conversation import plugin

ROOT = Path(__file__).resolve().parents[1]
REFUSALS = json.loads((ROOT / 'web/tests/fixtures/call_refusals.json').read_text(encoding='utf-8'))


class API:
    def __init__(self, root):
        self.root, self.routes, self.sections = root, {}, []
    def get_state_dir(self): return str(self.root / 'feature')
    def get_runtime_info(self): return {'data_dir': str(self.root)}
    def get_settings(self, _keys): raise AssertionError('availability uses the host and engine API')
    def register_route(self, name, handler, **_kwargs): self.routes[name] = handler
    def register_live_conversation(self, name, handler, **kwargs): self.feature = kwargs
    def register_settings_section(self, *args, **kwargs): self.sections.append((args, kwargs))


@pytest.fixture
def config_api(tmp_path, monkeypatch):
    from ouroboros import extension_registry_state as registry, realtime_setup
    catalog = ProviderCatalog('Fixture voice', (CatalogModel('fixture-model', 'Fixture model', default=True, vision=True,
        voices=(CatalogVoice('fixture-voice', 'Fixture voice'),), honours=frozenset({'pause'}),
        facts=RouteFacts(conversation_window_tokens=12345, source='fixture measured'),
        notes=(('search', 'Fixture does not search.'),)),), ('TEST_CREDENTIAL',), 'Fixture audio stays synthetic.')
    skill = SimpleNamespace(name='fixture-engine')
    providers = {'fixture-engine:voice': {'skill':skill.name, 'catalog':catalog}}
    granted = ['TEST_CREDENTIAL']
    credentials = {'TEST_CREDENTIAL': 'test-credential'}
    engine_api = SimpleNamespace(get_settings=lambda keys: {key: credentials[key] for key in keys
        if key in granted and key in credentials})
    extensions = {skill.name: SimpleNamespace(loaded_skill=skill, api_instances=[engine_api])}
    for module in (registry, realtime_setup):
        monkeypatch.setattr(module, '_realtime_providers', providers)
        monkeypatch.setattr(module, '_extensions', extensions)
        monkeypatch.setattr(module, '_unloading', set())
    api = API(tmp_path)
    plugin.register(api)
    return api, granted, providers, credentials


def request(api, value=None):
    async def body(): return value
    response = asyncio.run(api.routes['config'](SimpleNamespace(method='GET' if value is None else 'POST', json=body)))
    return response.status_code, json.loads(response.body)


def test_catalog_and_offer_keep_the_model_as_a_literal_value(config_api):
    from ouroboros import live_conversation
    from ouroboros.contracts.live_conversation import LiveConfig

    _, _, providers, _ = config_api
    provider = 'fixture-engine:voice'
    catalog = providers[provider]['catalog']
    source = Path(__file__).resolve().parents[1] / 'web/tests/fixtures/model_unavailable_refusal.json'
    fixture = json.loads(source.read_text(encoding='utf-8'))
    model = fixture['model']
    with pytest.raises(RealtimeSetupError) as caught:
        catalog.model(model)
    refusal = caught.value
    assert refusal.code == 'model_unavailable'
    assert str(refusal) == f"model_unavailable: {model!r} is not in this engine's catalog"
    assert refusal.notice == fixture['talk']['body']['notice']
    assert MODEL_UNAVAILABLE.format(**refusal.notice['values']) == fixture['talk']['body']['error']
    with pytest.raises(RealtimeSetupError) as braced:
        catalog.model('{engine}')
    assert braced.value.notice == {'code': 'model_unavailable', 'template': MODEL_UNAVAILABLE,
                                  'values': {'model': "'{engine}'"}}
    offer = live_conversation.call_offer(LiveConfig(enabled=True, provider=provider, model=model))
    assert offer == {'offered': False, 'reason': 'model_unavailable', 'detail': fixture['talk']['body']['error'],
                     'model_id': model}
    assert 'model_id' not in live_conversation.call_offer(LiveConfig(enabled=False, provider=provider, model=model))


@pytest.mark.parametrize('refusal', [
    RealtimeSetupError('voice_unavailable', "Choose a voice from the selected model's catalog."),
    RealtimeSetupError('configuration', 'unknown call configuration'),
    RealtimeSetupError('model_unavailable', 'an older caller without the model'),
])
def test_other_configuration_refusals_without_typed_words_keep_only_their_original_text(refusal):
    assert refusal.notice is None
    assert refusal.model_id == ''


def test_settings_save_refuses_a_missing_model_with_its_english_and_typed_phrase(config_api):
    api, _, _, credentials = config_api
    source = Path(__file__).resolve().parents[1] / 'web/tests/fixtures/model_unavailable_refusal.json'
    fixture = json.loads(source.read_text(encoding='utf-8'))
    status, body = request(api, {'enabled': True, 'provider': 'fixture-engine:voice', 'model': fixture['model']})
    assert (status, body) == (fixture['settings']['status'], fixture['settings']['body'])
    assert credentials['TEST_CREDENTIAL'] not in json.dumps(body)


@pytest.mark.parametrize('name,value', [
    ('engine_missing', {'enabled': False, 'provider': ''}),
    ('provider_unavailable', {'enabled': True, 'provider': 'missing:voice'}),
    ('voice_unavailable', {'enabled': True, 'provider': 'fixture-engine:voice', 'voice': 'invented'}),
    ('thinking', {'enabled': True, 'provider': 'fixture-engine:thinking', 'thinking': 'invented'}),
    ('instructions', {'provider': 'fixture-engine:voice', 'instructions': 'x' * 8001}),
])
def test_settings_save_refusals_carry_their_sentence_as_a_typed_phrase(config_api, name, value):
    api, _, providers, _ = config_api
    providers['fixture-engine:thinking'] = {'skill': 'fixture-engine', 'catalog': ProviderCatalog('Thinking voice', (
        CatalogModel('thinking-model', 'Thinking model', default=True, thinking_levels=('low',),
                     honours=frozenset({'thinking'})),), ('TEST_CREDENTIAL',))}
    assert request(api, value) == (400, REFUSALS['settings'][name])


def test_the_capsule_sentences_for_an_earlier_core_are_the_producers_own(config_api, monkeypatch):
    """An earlier core sends these sentences without a typed phrase. web/tests/call_language.test.js drives the
    capsule with the same fixture, so every sentence there comes from its producer here."""
    from ouroboros import call_peers, live_conversation, provider_models, realtime_credentials
    from ouroboros.contracts.live_conversation import LiveConfig
    from ouroboros.presence_recovery import CALL_START_FAILED, CALL_START_FAILED_DETAIL
    from ouroboros.realtime_setup import CALL_ENDED_UNSTARTED
    from ouroboros.store import StoreBusy
    from supervisor import inline_carrier

    _, _, _, credentials = config_api
    offered = live_conversation.call_offer(LiveConfig(provider='fixture-engine:voice'))
    assert offered['detail'] == REFUSALS['admission']['calls_disabled']['error']
    credentials.clear()
    offered = live_conversation.call_offer(LiveConfig(enabled=True, provider='fixture-engine:voice'))
    assert offered['detail'] == REFUSALS['admission']['credential']['error']
    monkeypatch.setattr(provider_models, 'runtime_setting', {'OPENAI_BASE_URL': 'synthetic-compatible-source'}.get)
    with pytest.raises(RealtimeSetupError) as source:
        realtime_credentials.require_credential_source(('OPENAI_API_KEY',))
    closed = []
    monkeypatch.setattr(call_peers, 'close_hub',
                        lambda _call, reason, **words: closed.append({'code': reason, 'detail': words['detail']}))
    turn = object.__new__(live_conversation.LiveConversationTurn)
    turn.spec = SimpleNamespace(call_id='synthetic-call')
    inline_carrier._close_failed_call({'realtime_turn': turn}, RuntimeError('synthetic failure'))
    inline_carrier._close_failed_call({'realtime_turn': turn}, StoreBusy('synthetic', reason='contention'))

    assert REFUSALS['bare'] == {
        'credential_source': {'code': source.value.code, 'words': source.value.notice['template']},
        'unstarted': {'code': 'finished', 'detail': CALL_ENDED_UNSTARTED},
        'presence_start_failed': {'code': CALL_START_FAILED, 'detail': CALL_START_FAILED_DETAIL},
        'start_failed': closed[0],
        'store_busy': closed[1],
    }


def test_settings_refuses_invalid_instructions_before_saving(config_api):
    api, _, _, _ = config_api
    # A disabled Calls form still saves the draft without needing a credential.
    kept = 'x' * 8000
    assert request(api, {'provider': 'fixture-engine:voice', 'enabled': False, 'instructions': kept})[0] == 200
    template = 'instructions must be text up to 8000 characters'
    assert request(api, {'instructions': kept + 'x'}) == (400, {
        'ok': False, 'error': f'configuration: {template}',
        'notice': {'code': 'call_instructions_invalid', 'template': template, 'values': {}},
    })
    assert request(api)[1]['instructions'] == kept


def test_offer_requires_a_granted_value_and_never_returns_or_logs_a_secret(config_api, caplog, capsys):
    caplog.set_level('DEBUG')
    api, granted, providers, credentials = config_api
    responses = []
    def checked_request(value=None):
        status, data = request(api, value)
        responses.append(data)
        return status, data
    status, data = checked_request()
    assert status == 200 and data['offered'] is False and data['provider'] == 'gemini_live:gemini'
    assert data['catalogs'][0]['id'] == 'fixture-engine:voice'
    model = data['catalogs'][0]['models'][0]
    assert model['voices'][0]['id'] == 'fixture-voice' and model['facts']['conversation_window_tokens'] == 12345
    value = {'enabled':True, 'provider':'fixture-engine:voice', 'model':'fixture-model', 'voice':'fixture-voice'}
    status, data = checked_request(value)
    assert status == 200 and data['offered'] is True and data['selected_model']['vision'] is True
    credentials.clear()  # auto-granted permission, but no configured value
    assert checked_request()[1]['offered'] is False
    credentials['TEST_CREDENTIAL'] = ''
    assert checked_request()[1]['offered'] is False
    credentials['TEST_CREDENTIAL'] = 'test-credential'
    assert checked_request()[1]['offered'] is True
    granted.clear()
    assert checked_request()[1]['offered'] is False
    granted.append('TEST_CREDENTIAL')
    assert checked_request()[1]['offered'] is True
    assert checked_request({**value, 'enabled':False})[1]['offered'] is False
    assert checked_request(value)[1]['offered'] is True
    providers.clear()
    assert checked_request()[1]['offered'] is False
    assert checked_request({**value, 'enabled':False})[0] == 200
    captured = capsys.readouterr()
    assert 'test-credential' not in json.dumps(responses)
    assert 'test-credential' not in caplog.text + captured.out + captured.err


def test_unknown_catalog_selections_are_refused_and_call_tools_registered(config_api):
    api, _, _, _ = config_api
    for fields in ({'model':'invented'}, {'voice':'invented'}, {'provider':'missing:engine'}):
        status, data = request(api, {'enabled':True, 'provider':'fixture-engine:voice', **fields})
        assert status == 400 and data['error']
    assert {tool.name for tool in api.feature['call_tools']} == {'end_call','set_call_languages','attend'}
    # Hanging up and attending are silent; recording languages leaves the turn open for the next words.
    assert {tool.name: tool.silent for tool in api.feature['call_tools']} == {
        'end_call': True, 'set_call_languages': False, 'attend': True}
    from ouroboros.extension_ui_validation import validate_settings_schema
    validate_settings_schema(api.sections[0][1]['schema'])


def test_languages_that_cannot_be_saved_still_serve_this_call_and_never_end_it(tmp_path, monkeypatch):
    from skills.live_conversation import call_setup

    tool = next(tool for tool in call_setup.call_tools(tmp_path) if tool.name == 'set_call_languages')
    host = SimpleNamespace(state={}, hub=SimpleNamespace(spec=SimpleNamespace(presence_binding_id='')))
    saved = asyncio.run(tool.handler(host, {'languages': ['en-US']}))
    def busy(*_args, **_kwargs):
        raise TimeoutError('the file is locked')
    monkeypatch.setattr(call_setup, 'update_json_locked', busy)
    unsaved = asyncio.run(tool.handler(host, {'languages': ['ru-RU']}))
    assert host.state['languages'] == ('ru-RU',) and call_setup.recorded_call_languages(tmp_path) == ('en-US',)
    assert 'later calls start with the list' in saved and 'failed' not in saved
    # Whatever recognition did with it, the answer never says both that later calls have the list and that they have not.
    for taken in (None, 'unchanged', call_setup.RECONNECTING, call_setup.NEXT_CONNECTION, ('ru-RU',), ()):
        for words in (unsaved, call_setup.languages_result(('ru-RU',), taken, False)):
            assert 'later calls keep the earlier one' in words and 'later calls start' not in words and 'Recorded' not in words


def test_calls_config_explains_the_openai_source_and_clears_it_when_corrected(config_api, monkeypatch):
    from ouroboros import provider_models
    from skills.openai_realtime.plugin import CATALOG

    api, _, providers, _ = config_api
    settings = {'OPENAI_BASE_URL': 'synthetic-compatible-source'}
    monkeypatch.setattr(provider_models, 'runtime_setting', settings.get)
    selected, other = 'openai_realtime:openai', 'fixture-engine:voice'
    requested = []

    def granted(keys):
        requested.append(tuple(keys))
        return {'OPENAI_API_KEY': 'synthetic-granted-marker'}

    def issue_for(data, engine):
        return next(row['credential_issue'] for row in data['catalogs'] if row['id'] == engine)

    providers[selected] = {'skill': 'fixture-engine', 'catalog': CATALOG,
                          '_credential_api': SimpleNamespace(get_settings=granted)}
    value = {'enabled': True, 'provider': selected}
    status, conflict = request(api, value)
    assert status == 200 and conflict['provider'] == selected and not conflict['offered']
    issue = issue_for(conflict, selected)
    assert issue['code'] == 'credential_source' and 'Accounts and keys' in issue['detail']
    assert not requested, 'The wrong source never reaches the grant read'
    assert issue_for(conflict, other) is None
    assert issue_for(request(api)[1], selected) == issue
    assert issue_for(request(api, {**value, 'enabled': False})[1], selected) == issue
    status, alternate = request(api, {**value, 'provider': other})
    assert status == 200 and alternate['provider'] == other and alternate['offered']
    assert issue_for(alternate, selected) == issue, 'Switching back can show it before save'

    del settings['OPENAI_BASE_URL']  # Moving a server to its own connection leaves the legacy field unset.
    settings[provider_models.CONNECTIONS_KEY] = [
        {'kind': 'openai-compatible', 'name': 'fixture', 'base_url': 'synthetic-named-source'},
    ]
    status, corrected = request(api, value)
    assert status == 200 and corrected['offered'] and corrected['provider'] == selected
    assert issue_for(corrected, selected) is None
    assert issue_for(request(api)[1], selected) is None
    assert requested == [CATALOG.credential_settings] * 2
    assert 'synthetic-' not in json.dumps([conflict, alternate, corrected])


def test_credential_capture_keeps_the_full_catalog_and_refuses_a_conflicting_source(monkeypatch):
    from ouroboros import provider_models
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.realtime_credentials import capture_session_credentials

    required = ('OPENAI_API_KEY', 'FIXTURE_OTHER_SETTING')
    settings = {'OPENAI_BASE_URL': 'synthetic-compatible-source'}
    monkeypatch.setattr(provider_models, 'runtime_setting', settings.get)
    reads = []

    def granted(keys):
        reads.append(tuple(keys))
        return dict.fromkeys(keys, 'synthetic-granted-marker')

    provider = {'catalog': SimpleNamespace(credential_settings=required),
                '_credential_api': SimpleNamespace(get_settings=granted)}
    turn = SimpleNamespace(model='fixture', route=SimpleNamespace(accounting_provider='openai', endpoint='fixture'))
    with pytest.raises(RealtimeSetupError, match='^credential_source:'):
        capture_session_credentials(turn, provider)
    assert reads == []
    settings['OPENAI_BASE_URL'] = ' '
    assert capture_session_credentials(turn, provider).scope
    assert reads == [required]


def test_a_key_moved_after_admission_leaves_the_fit_on_the_calls_own_route(monkeypatch, tmp_path):
    """The fit asks the call's route before any connection. A key the owner moved to a compatible server after Talk was
    admitted leaves that route the call's own with its evidence unknown, so the connection's own credential read gives
    the owner the refusal to act on, not a fit on another route; any other setup failure still ends the question."""
    from ouroboros import config, extension_registry_state as registry, provider_models
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.realtime_credentials import capture_session_credentials
    from ouroboros.realtime_turn import RealtimeTurn
    from skills.openai_realtime.plugin import CATALOG, ROUTE

    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    settings = {}
    monkeypatch.setattr(provider_models, 'runtime_setting', settings.get)
    granted = SimpleNamespace(get_settings=lambda keys: dict.fromkeys(keys, 'synthetic-granted-marker'))
    monkeypatch.setitem(registry._extensions, 'fixture-engine', SimpleNamespace(api_instances=[granted]))
    monkeypatch.setitem(registry._realtime_providers, 'fixture-engine:openai', {
        'skill': 'fixture-engine', 'catalog': CATALOG, 'route': ROUTE, '_credential_api': granted})
    turn = RealtimeTurn()
    turn.provider, turn.route, turn.catalog_model = 'fixture-engine:openai', ROUTE, CATALOG.models[0]
    turn.native_model = turn.catalog_model.id
    turn.model = ROUTE.model_prefix + turn.native_model
    route, evidence = turn.resolve_route({}, allow_fetch=False)
    assert evidence.route_fp and route['window_observation_fp'] == evidence.route_fp  # admitted with a direct key
    settings['OPENAI_BASE_URL'] = 'synthetic-compatible-source'  # then the owner assigns the key to a server
    route, evidence = turn.resolve_route({}, allow_fetch=False)
    assert (route['provider'], route['model']) == (ROUTE.accounting_provider, turn.model)
    assert route['window_observation_fp'] == evidence.route_fp == ''
    with pytest.raises(RealtimeSetupError, match='^credential_source:'):
        capture_session_credentials(turn)  # the read a connection makes before it opens
    monkeypatch.delitem(registry._realtime_providers, 'fixture-engine:openai')
    with pytest.raises(RealtimeSetupError, match='^provider_unavailable:'):
        turn.resolve_route({}, allow_fetch=False)


def test_credential_source_is_checked_on_the_actual_granted_read(monkeypatch, tmp_path):
    from ouroboros import provider_models, telegram_owner_bot
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.extension_plugin_api import PluginAPIImpl, _PluginAPIConfig
    from ouroboros.realtime_credentials import capture_session_credentials
    from skills.openai_realtime.plugin import CATALOG

    monkeypatch.setattr(provider_models, 'runtime_setting', {}.get)  # first read still sees a direct source
    monkeypatch.setattr(telegram_owner_bot, 'hand_settings', lambda *_a, **_kw: pytest.fail('Refuse before granting values'))
    api = PluginAPIImpl(_PluginAPIConfig(skill_name='openai_realtime', permissions=['read_settings'],
        env_allowlist=['OPENAI_API_KEY'], granted_keys=['OPENAI_API_KEY'], state_dir=tmp_path,
        settings_reader=lambda: {'OPENAI_BASE_URL': 'synthetic-compatible-source'}))
    with pytest.raises(RealtimeSetupError, match='^credential_source:'):
        capture_session_credentials(SimpleNamespace(), {'catalog': CATALOG, '_credential_api': api})


@pytest.mark.parametrize('base,endpoint,matches', [
    ('', 'wss://api.openai.com/v1/realtime', True),
    ('https://api.openai.com/v1/', 'wss://api.openai.com/v1/realtime', True),
    ('https://voice.example:443/team/v1/', 'wss://voice.example/team/v1/realtime', True),
    ('https://voice.example/team/v1', 'wss://voice.example/team/v1/stream', True),
    ('https://voice.example/team/v1', 'wss://voice.example/team/v1/realtime?model=demo', True),
    ('https://voice.example/team/v1?api-version=1', 'wss://voice.example/team/v1/realtime?api-version=2', True),
    ('https://voice.example/team/v1', 'wss://voice.example/team/v10/realtime', False),
    ('https://voice.example/team/v1', 'wss://voice.example:444/team/v1/realtime?model=demo', False),
], ids=['direct', 'explicit-direct', 'mounted-service', 'registered-resource', 'registered-query', 'base-query',
        'separate-service', 'query-on-another-port'])
def test_realtime_credential_source_matches_the_configured_service(base, endpoint, matches):
    from ouroboros.realtime_credentials import credential_source_issue

    issue = credential_source_issue(('OPENAI_API_KEY',), {'OPENAI_BASE_URL': base}, endpoint)
    assert (issue is None) is matches
    if issue:
        assert issue['code'] == 'credential_source'


@pytest.mark.parametrize('endpoint,refused', [
    ('wss://compatible.example:8443/v1/realtime', False),  # the compatible server's own socket owns the key
    ('wss://compatible.example:8443/v1/realtime?model=demo', False),  # its own query names no other server
    ('wss://api.openai.com/v1/realtime', True),  # direct OpenAI: the key belongs to the compatible server
    ('wss://compatible.example/v1/realtime', True),  # the same host on another port is another server
    ('', True),  # a provider that declares no route matches no server
], ids=['same-server', 'same-server-query', 'direct-openai', 'other-port', 'no-route'])
def test_the_compatible_servers_key_goes_only_to_its_own_socket(monkeypatch, endpoint, refused):
    from ouroboros import provider_models
    from ouroboros.contracts.realtime import RealtimeRoute, RealtimeSetupError
    from ouroboros.realtime_credentials import capture_session_credentials

    monkeypatch.setattr(provider_models, 'runtime_setting', {'OPENAI_BASE_URL': 'https://compatible.example:8443/v1'}.get)
    reads = []

    def granted(keys):
        reads.append(tuple(keys))
        return dict.fromkeys(keys, 'synthetic-granted-marker')

    route = RealtimeRoute('fixture_realtime', endpoint, 'fixture::') if endpoint else None
    provider = {'catalog': SimpleNamespace(credential_settings=('OPENAI_API_KEY',)), 'route': route,
                '_credential_api': SimpleNamespace(get_settings=granted)}
    turn = SimpleNamespace(model='fixture', route=route or SimpleNamespace(accounting_provider='fixture', endpoint='-'))
    if refused:
        with pytest.raises(RealtimeSetupError, match='^credential_source:'):
            capture_session_credentials(turn, provider)
        assert reads == []
    else:
        assert capture_session_credentials(turn, provider).scope and reads == [('OPENAI_API_KEY',)]


def test_calls_config_offers_the_compatible_servers_own_socket_and_refuses_openai(config_api, monkeypatch):
    from ouroboros import provider_models
    from ouroboros.contracts.realtime import RealtimeRoute
    from skills.openai_realtime.plugin import CATALOG, ROUTE

    api, _, providers, _ = config_api
    monkeypatch.setattr(provider_models, 'runtime_setting', {'OPENAI_BASE_URL': 'https://compatible.example:8443/v1'}.get)
    granted = SimpleNamespace(get_settings=lambda keys: dict.fromkeys(keys, 'synthetic-granted-marker'))
    own = RealtimeRoute('fixture_realtime', 'wss://compatible.example:8443/v1/realtime', 'fixture::')
    for name, route in (('own', own), ('openai', ROUTE)):
        providers[f'fixture-engine:{name}'] = {'skill': 'fixture-engine', 'catalog': CATALOG, 'route': route,
                                               '_credential_api': granted}
    for selected, offered in (('fixture-engine:own', True), ('fixture-engine:openai', False)):
        status, view = request(api, {'enabled': True, 'provider': selected})
        assert status == 200 and view['offered'] is offered
        issues = {row['id']: row['credential_issue'] for row in view['catalogs']}
        assert issues['fixture-engine:own'] is None and issues['fixture-engine:openai']['code'] == 'credential_source'


@pytest.mark.parametrize('auto_grant', [False, True])
def test_default_call_skills_install_without_credentials_and_leave_beta_off(tmp_path, monkeypatch, auto_grant):
    """Default-on call skills never open a call by themselves.

    With the owner's own auto-grant setting on, a reviewed engine gets its key grant like any reviewed skill;
    Calls (beta) stays off either way, so no Talk, media or connection follows from the install.
    """
    from pathlib import Path
    from ouroboros.skill_builtin import default_on_names, install_builtin_skill
    from ouroboros.skill_install_record import read_install_record
    from ouroboros.skill_loader import load_skill, grant_status_for_skill
    from ouroboros import config
    seeds = Path(__file__).resolve().parents[1] / 'skills'
    names = ('live_conversation', 'gemini_live', 'grok_realtime', 'openai_realtime')
    assert set(names) <= set(default_on_names(seeds))
    monkeypatch.setenv('OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS', 'true')
    monkeypatch.setenv('OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS', str(auto_grant).lower())
    monkeypatch.setattr(config, 'SETTINGS_PATH', tmp_path / 'empty-test-settings.json')
    for name in names:
        result = install_builtin_skill(name, drive_root=tmp_path, seed_dir=seeds, turn_on_when_ready=True)
        assert result['ok'], result
        assert read_install_record(tmp_path, name)['turn_on_when_ready'] is True
        skill = load_skill(tmp_path / 'skills' / 'native' / name, tmp_path)
        granted = grant_status_for_skill(tmp_path, skill)['granted_keys']
        if not auto_grant:
            assert result['auto_granted_keys'] == [] and granted == []
    api = API(tmp_path)
    plugin.register(api)
    assert api.sections[0][1]['title'] == 'Calls (beta)'
    assert api.feature['configure']().enabled is False
    assert plugin.configuration_view(api.feature['configure'](), [])['offered'] is False


def test_call_setup_help_describes_the_owner_flow(config_api):
    from pathlib import Path
    api, _, _, credentials = config_api
    intro = ' '.join(component['text'] for component in api.sections[0][1]['schema']['components']
                     if component['type'] == 'markdown')
    skill = (Path(__file__).resolve().parents[1] / 'skills/live_conversation/SKILL.md').read_text(encoding='utf-8')
    for surface, text in (('Calls settings', intro), ('SKILL.md', skill)):
        flow = ' '.join(text.casefold().split())
        discovery = flow.partition('search')[2].partition('install')[0]
        assert all(provider in discovery for provider in ('gemini', 'grok', 'openai')), surface
        assert 'off by default' in flow, surface
        for step in ('search', 'extensions → browse', 'install', 'enable', 'extensions → skills',
                     'keys and permissions', 'auto-grant is off',
                     'api key', 'settings → accounts and keys', 'choose the engine', 'turn on calls (beta)'):
            _, matched, flow = flow.partition(step)
            assert matched, f'{surface}: {step!r} missing or out of order'
        assert all(term in flow for term in ('gemini live', 'openai realtime', 'russia or belarus')), surface
        assert all(value not in text for value in credentials.values()), surface


@pytest.mark.parametrize(("saved", "engine"), [
    (None, 'openai'),
    ('', 'gemini_extended'),
    ('low', 'openai'),
    ('high', 'gemini_extended'),
])
def test_unset_thinking_uses_the_routes_default_level_without_changing_saved_choices(engine, saved):
    from skills.live_conversation.call_setup import session_options
    from skills.openai_realtime.plugin import CATALOG as OPENAI
    from skills.gemini_live.plugin import CATALOG as GEMINI
    model = OPENAI.models[0] if engine == 'openai' else next(model for model in GEMINI.models if model.thinking_levels)
    raw = {} if saved is None else {'thinking': saved}
    config = plugin.validate(raw)
    host = SimpleNamespace(config=config, model=model, state={})
    assert config.thinking == ('' if saved is None else saved)
    # OpenAI defaults to low (owner 28.10, OpenAI's voice-agent guidance); a model without a named default to its lowest.
    assert session_options(host).thinking == (saved or 'low')
    assert model.thinking_default == ('low' if engine == 'openai' else '')


def test_the_untouched_beta_switch_is_never_written_so_a_later_default_reaches_this_install(config_api, tmp_path):
    api, _, _, _ = config_api
    path = tmp_path / 'feature' / 'conversation.json'
    choice = {'provider': 'fixture-engine:voice', 'model': 'fixture-model'}
    status, _ = request(api, {**choice, 'enabled': False})
    assert status == 200 and 'enabled' not in json.loads(path.read_text(encoding='utf-8'))
    status, view = request(api, {**choice, 'enabled': True})
    assert status == 200 and view['enabled'] is True and json.loads(path.read_text(encoding='utf-8'))['enabled'] is True
    status, view = request(api, {**choice, 'enabled': False})
    # Once flipped, the owner's own choice stays written, default or not.
    assert status == 200 and view['enabled'] is False and json.loads(path.read_text(encoding='utf-8'))['enabled'] is False
