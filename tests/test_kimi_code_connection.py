"""Kimi Code's profile, through the real Settings Test and Chat SDK on a synthetic HTTP transport, and its parity with
any subscription Main for roles, background work and fallbacks."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from ouroboros import capability_evidence, net_transport
from ouroboros.gateway import models as provider_api
from ouroboros.kimi_code import BASE_URL, PROFILE
from ouroboros.llm_routing import resolve_target
from tests._kimi_code_fixtures import (BODY, KEY, MODEL, NAME, PLAIN, REAL_SAFETY_ROUTING, ROUTE, ROW, TOOLS, Stub,
                                       assert_identity, chat, save_document, settings, stub as stub_fixture)
from tests._safety_fixtures import supervisor as supervisor_fixture
from tests._native_model_testing import MODEL as SUBSCRIPTION, live_wait as live_wait_fixture, setup as wait_setup

# The shared fixtures, under the names these tests request.
stub, supervisor = stub_fixture, supervisor_fixture
setup, live_wait = wait_setup, live_wait_fixture


def test_kimi_request_uses_profile_and_echoes_reasoning_on_the_next_tool_round(stub):
    server, _ = stub
    server.exchange = True
    messages = [{'role': 'system', 'content': [{'type': 'text', 'text': 'Stable', 'cache_control': {'type': 'ephemeral', 'ttl': '1h'}}]},
                {'role': 'assistant', 'content': 'A pre-existing foreign turn.'}, {'role': 'user', 'content': 'Read file.'}]
    first, usage = chat(messages=messages, tools=TOOLS, default_temperature=.1, reasoning_effort='minimal', bypass_response_cache=True)
    call = first['tool_calls'][0]
    assert call['id'] == 'call_fixture' and first['reasoning_content'] == 'Read it first.'
    reply, _ = chat(messages=[*messages, first, {'role': 'tool', 'content': 'four', 'tool_call_id': call['id']}],
                    tools=TOOLS, reasoning_effort='ultra')
    assert reply['content'] == 'OK'
    (r1, b1), (r2, b2) = server.requests
    assert_identity(r1); assert_identity(r2)
    assert b1['reasoning_effort'] == 'low' and b2['reasoning_effort'] == 'max'
    assert usage['reasoning_effort_clamped']['applied'] == 'low'
    assert not {'temperature', 'thinking', 'budget_tokens', 'provider', 'plugins'} & b1.keys()
    assert b1['cache'] == {'no-cache': True} and 'prompt_cache_key' in b1
    assert b1['messages'][0]['content'][0]['cache_control'] == {'type': 'ephemeral', 'ttl': '1h'}
    assert next(m for m in b1['messages'] if m['role'] == 'assistant')['reasoning_content'] == ''
    assert [m['reasoning_content'] for m in b2['messages'] if m['role'] == 'assistant'] == ['', 'Read it first.']
    assert next(m for m in b2['messages'] if m['role'] == 'tool')['tool_call_id'] == call['id']
    props = b1['tools'][0]['function']['parameters']['properties']
    assert props['names']['anyOf'] == [{'type': 'array', 'items': {'type': 'string'}}, {'type': 'null'}]
    assert 'Default: null.' in props['names']['description'] and 'default' not in props['names']
    assert 'Items must be unique.' in props['names']['description']
    assert 'greater than 0' in props['seconds']['description'] and 'exclusiveMinimum' not in props['seconds']
    assert props['other'] == TOOLS[0]['function']['parameters']['properties']['other']
    assert TOOLS[0]['function']['parameters']['properties']['names']['uniqueItems'] is True


@pytest.mark.parametrize('membership', [True, False], ids=['membership', 'ordinary'])
def test_manual_tariff_prices_a_compatible_proxy_but_not_a_kimi_code_membership(stub, monkeypatch, membership):
    from ouroboros.pricing import price_source

    server, _ = stub
    row = ROW if membership else {**ROW, 'profile': '', 'base_url': 'https://proxy.invalid/v1'}
    table = {MODEL: {'input': 2, 'cache_read': 0.5, 'cache_write': 3, 'output': 10}}
    monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps([row]))
    monkeypatch.setenv('OUROBOROS_MANUAL_PRICING', json.dumps(table))
    source = price_source('openai-compatible', settings([row], OUROBOROS_MANUAL_PRICING=table), MODEL, full_route=ROUTE)
    reply, usage = chat()
    assert reply['content'] == 'OK' and len(server.requests) == 1
    assert str(server.requests[0][0].url) == row['base_url'] + '/chat/completions'
    if membership:
        assert (source, usage['cost'], usage['cost_final']) == ('unknown', None, False)
    else:
        assert (source, usage['cost'], usage['cost_final']) == ('manual', pytest.approx(0.00005), False)


def test_kimi_prompt_cache_marker_uses_shared_named_field_recovery(stub, monkeypatch):
    server, _ = stub
    respond = Stub.__call__

    def rejects_marker(self, request):
        response = respond(self, request)
        if 'cache_control' in json.dumps(self.requests[-1][1]):
            return httpx.Response(400, json={'error': {'message': 'Unknown field cache_control',
                'param': 'messages.0.content.0.cache_control', 'code': 'unsupported_parameter'}})
        return response

    monkeypatch.setattr(Stub, '__call__', rejects_marker)
    messages = [{'role': 'system', 'content': [{'type': 'text', 'text': 'Stable', 'cache_control': {'type': 'ephemeral'}}]},
                {'role': 'user', 'content': 'Hello'}]
    assert chat(messages=messages)[0]['content'] == 'OK'
    request_bodies = [json.dumps(body) for _, body in server.requests]
    assert len(request_bodies) == 2 and 'cache_control' in request_bodies[0] and 'cache_control' not in request_bodies[1]


def test_kimi_safety_holds_if_the_shared_structured_hint_retry_also_fails(stub, monkeypatch):
    from ouroboros.safety import _run_llm_check

    server, _ = stub
    monkeypatch.setenv('OUROBOROS_MODEL_SAFETY', ROUTE)
    monkeypatch.setenv('OUROBOROS_MODEL_FALLBACKS', '')
    server.error = (400, 'Unknown field response_format')
    allowed, detail = _run_llm_check('fixture_tool', {'path': 'fixture.txt'}, [], None)
    assert not allowed and 'response_format' in detail
    sent = [payload for request, payload in server.requests if request.method == 'POST']
    assert [payload.get('response_format') for payload in sent] == [{'type': 'json_object'}, None]


@pytest.mark.parametrize("explicit", [False, True], ids=["safety-hint", "caller-format"])
def test_a_wait_card_rebinds_kimi_to_the_subscription_without_erasing_an_explicit_format(stub, live_wait, monkeypatch, explicit):
    from ouroboros import config, safety
    from ouroboros.llm_claudexor import ClaudexorModelError

    server, _ = stub
    root, engine, client, waiter, events, decide = live_wait
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    save_document(OUROBOROS_MODEL_SAFETY=ROUTE, OUROBOROS_CONNECTIONS=[ROW])
    server.error = (429, "You've reached your 5-hour usage limit")
    engine.results[0]["message"] = {"role": "assistant", "content": '{"status":"SAFE","reason":"Fixture"}'}
    drain, requests = waiter._drain_controls, []

    def choose_then_read():
        assert not requests, "the next check should leave the published wait without a second choice"
        [initial] = list(events.queue)
        switch = {"decision_id": f"model_wait:task-one:{initial['wait_id']}", "request_id": "switch-checker",
                  "revision": initial["revision"], "action": "switch", "model": SUBSCRIPTION,
                  "use_local": False, "credential_profile_id": "account-a"}
        response = decide(switch)
        assert response.status_code == 202 and not json.loads(response.body)["applied"]
        requests.append(switch)
        drain()

    monkeypatch.setattr(waiter, "_drain_controls", choose_then_read)
    if explicit:
        with pytest.raises(ClaudexorModelError) as rejected:
            client.chat([{"role": "user", "content": "JSON fixture"}], model=ROUTE, model_role="safety",
                        response_format={"type": "json_object"})
        assert rejected.value.code == "unsupported_parameter" and not engine.uploads and not engine.creates
    else:
        message, _ = safety._safety_model_call(client=client, ctx=None, tool_name="fixture_tool", light_model=ROUTE,
            use_local=False, call_type="safety", user_prompt="JSON fixture", on_usage=lambda _: None,
            wait_for_resources=True)
        assert json.loads(message["content"])["status"] == "SAFE"
        [(payload, _)] = engine.uploads
        assert len(engine.creates) == 1 and "responseFormat" not in payload["options"]
    [payload] = [body for request, body in server.requests if request.method == "POST"]
    assert payload["response_format"] == {"type": "json_object"}
    [initial, resolved] = list(events.queue)
    assert initial["state"] == "waiting"
    assert resolved["resolution"] == "model_switched" and resolved["applied_request_id"] == "switch-checker"


@pytest.mark.parametrize('asked, sent', [('none', 'low'), ('minimal', 'low'), ('low', 'low'), ('medium', 'high'),
                                        ('high', 'high'), ('xhigh', 'max'), ('max', 'max'), ('ultra', 'max'),
                                        ('bad-tier', 'max')])
def test_effort_mapping(stub, asked, sent):
    server, _ = stub
    _, usage = chat(reasoning_effort=asked)
    assert server.requests[0][1]['reasoning_effort'] == sent
    assert ('reasoning_effort_clamped' in usage) == (asked != sent)


@pytest.mark.parametrize('reported, message, valid', [
    (MODEL, {'content': 'OK'}, True), (MODEL, {'reasoning_content': 'reasoning'}, True),
    (MODEL, {'content': ' ', 'reasoning_content': ''}, False), ('k2.8-preview', {'content': 'OK'}, False),
    (f'{MODEL}-highspeed', {'content': 'OK'}, False), (f'{MODEL}-20261210', {'content': 'OK'}, False),
    (KEY, {'content': 'OK'}, False),
])
def test_provider_test_is_one_short_send_and_checks_response_identity(stub, reported, message, valid):
    server, _ = stub
    server.body = {**BODY, 'model': reported, 'choices': [{'message': {'role': 'assistant', **message}}]}
    result = provider_api._run_provider_test_with_settings('openai-compatible', settings(), NAME)
    assert result['ok'] is valid and KEY not in str(result)
    assert result['model'] == MODEL  # the ID the request named, whatever the reply echoed
    if not valid and reported not in (MODEL, KEY):
        assert f'different model: {reported}' in result['error']
    [(request, body)] = server.requests
    assert_identity(request)
    assert body['reasoning_effort'] == 'low' and body['max_tokens'] == 512 and 'tools' not in body


def test_provider_test_without_chosen_model_sends_nothing(stub):
    server, _ = stub
    result = provider_api._run_provider_test_with_settings('openai-compatible', settings(model=''), NAME)
    assert result['ok'] is False and 'No model chosen' in result['error'] and not server.requests
    assert 'model' not in result  # nothing was asked


@pytest.mark.parametrize('failure', ['error-finish', 'body-error'])
def test_provider_test_reports_a_failed_completion(stub, failure):
    server, _ = stub
    server.body = ({**BODY, 'choices': [{'message': {'role': 'assistant', 'content': 'partial'}, 'finish_reason': 'error'}]}
                   if failure == 'error-finish' else
                   {**BODY, 'error': {'message': 'fixture error'}, 'choices': [
                       {'message': {'role': 'assistant', 'reasoning_content': 'interrupted'}, 'finish_reason': 'stop'}]})
    result = provider_api._run_provider_test_with_settings('openai-compatible', settings(), NAME)
    assert result['ok'] is False and 'reported a failed completion' in result['error']
    assert len(server.requests) == 1


def test_other_membership_model_uses_named_temperature_repair(stub, monkeypatch):
    server, _ = stub
    respond = Stub.__call__

    def rejects_temperature(self, request):
        response = respond(self, request)
        if 'temperature' in self.requests[-1][1]:
            return httpx.Response(400, json={'error': {'message': 'Unknown field temperature',
                'param': 'temperature', 'code': 'unsupported_parameter'}})
        return response

    monkeypatch.setattr(Stub, '__call__', rejects_temperature)
    other = 'k3'
    server.body = {**BODY, 'model': other}
    assert chat(route=f'openai-compatible@{NAME}::{other}', temperature=.25)[0]['content'] == 'OK'
    assert [body.get('temperature') for _, body in server.requests] == [.25, None]


def test_provider_test_reads_composer_and_refuses_a_moved_masked_key(stub, monkeypatch):
    from ouroboros.secret_masking import mask_settings_secret

    server, _ = stub
    doc = settings(model='openrouter::test/global', OUROBOROS_MAIN_CHAT_MODEL=ROUTE)
    monkeypatch.setattr(provider_api, 'skill_settings', lambda *_: dict(doc))
    assert provider_api._run_provider_test('openai-compatible', {}, NAME) == {'ok': True, 'model': MODEL}
    assert server.requests[0][1]['model'] == MODEL and doc['OUROBOROS_MODEL'] == 'openrouter::test/global'
    server.requests.clear()
    assert not provider_api._run_provider_test('openai-compatible', {}, 'other')['ok']
    draft = {'base_url': BASE_URL + '/', 'api_key': mask_settings_secret('OPENAI_COMPATIBLE_API_KEY', KEY)}
    moved = provider_api._run_provider_test('openai-compatible', draft, NAME)
    assert moved['code'] == 'masked_key_endpoint_changed' and moved['_http_status'] == 400
    fresh = provider_api._run_provider_test('openai-compatible', {**draft, 'api_key': 'fixture-new'}, NAME)
    assert not fresh['ok'] and 'membership Base URL' in fresh['error'] and 'code' not in fresh
    assert not server.requests


@pytest.mark.parametrize('address, keep_key, expected_code', [
    pytest.param('https://other.invalid/v1', True, 'masked_key_endpoint_changed', id='kept-key-moved'),
    pytest.param('https://other.invalid/v1', False, None, id='fresh-key-invalid-profile'),
    pytest.param(f' {BASE_URL} ', True, None, id='kept-key-canonical'),
])
def test_model_listing_binds_the_kept_kimi_key(stub, monkeypatch, address, keep_key, expected_code):
    from starlette.applications import Starlette
    from starlette.routing import Route

    from ouroboros.secret_masking import mask_settings_secret

    server, async_client = stub
    monkeypatch.setattr(provider_api, 'skill_settings', lambda *_: settings())
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **opts: async_client(transport=httpx.MockTransport(server), **opts))
    path = '/api/openai-compatible/models'
    app = Starlette(routes=[Route(path, provider_api.api_openai_compatible_models, methods=['POST'])])
    key = mask_settings_secret('OPENAI_COMPATIBLE_API_KEY', KEY) if keep_key else 'fixture-new'

    async def listing():
        async with async_client(transport=httpx.ASGITransport(app=app), base_url='http://testserver') as client:
            return await client.post(path, json={'baseUrl': address, 'apiKey': key, 'connection': NAME})

    response = asyncio.run(listing())
    if address.strip() == BASE_URL:
        assert response.status_code == 200 and response.json() == {'models': [MODEL], 'windows': {MODEL: 300000}}
        [(request, _)] = server.requests
        assert_identity(request)
        assert request.method == 'GET' and str(request.url) == f'{BASE_URL}/models'
    else:
        body = response.json()
        assert response.status_code == 400 and not server.requests and KEY not in response.text
        if expected_code:
            assert body['code'] == expected_code
        else:
            assert 'code' not in body and 'membership Base URL' in body['error']


@pytest.mark.parametrize("profile,address", [
    (PROFILE, BASE_URL),
    ("qwencloud", "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"),
])
def test_a_kept_profile_key_tested_where_its_profile_refuses_is_refused_alike(stub, monkeypatch, profile, address):
    """The documented ``400 masked_key_endpoint_changed`` for a kept key and another endpoint, on both profiles
    (``docs/CLIENT_CONTRACT.md``); a key typed for the new address still answers with its own refusal."""
    from ouroboros.secret_masking import mask_settings_secret

    server, _ = stub
    row = {**PLAIN, "name": "member", "profile": profile, "base_url": address, "api_key": "fixture-kept"}
    monkeypatch.setattr(provider_api, "skill_settings", lambda *_: {"OUROBOROS_CONNECTIONS": [row]})
    kept = mask_settings_secret("OPENAI_COMPATIBLE_API_KEY", "fixture-kept")
    draft = {"base_url": "https://other.invalid/v1", "api_key": kept}
    moved = provider_api._run_provider_test("openai-compatible", draft, "member")
    assert (moved["code"], moved["_http_status"]) == ("masked_key_endpoint_changed", 400)
    fresh = provider_api._run_provider_test("openai-compatible", {**draft, "api_key": "fixture-new"}, "member")
    assert not fresh["ok"] and "code" not in fresh and "_http_status" not in fresh
    assert not server.requests


OTHER = 'https://other.invalid/v1'


@pytest.mark.parametrize('saved, draft, sent_key', [
    pytest.param(ROW, {'base_url': BASE_URL}, KEY, id='kept-key'),
    pytest.param(ROW, {'base_url': BASE_URL, 'api_key': 'fixture-rotated'}, 'fixture-rotated', id='rotated-key'),
    pytest.param(ROW, {'base_url': OTHER}, None, id='kept-key-wrong-address'),
    pytest.param(ROW, {'base_url': OTHER, 'api_key': 'fixture-rotated'}, None, id='fresh-key-wrong-address'),
    pytest.param({**PLAIN, 'name': NAME}, {'base_url': BASE_URL}, None, id='stale-ordinary-row'),
    pytest.param(None, {'base_url': BASE_URL}, None, id='no-saved-row'),
])
def test_a_test_sent_with_the_kimi_profile_binds_its_key_to_the_membership_address(stub, monkeypatch, saved, draft,
                                                                                    sent_key):
    """The page sends ``profile`` with every Kimi Code form it shows. A key reaches only the membership address, a
    disagreeing address or a key saved for another endpoint is refused before any listing or send, and a key typed
    anew at that address is tested with that key (``ProviderTestResponse.model`` names the ID asked)."""
    from ouroboros.secret_masking import mask_settings_secret

    server, _ = stub
    rows = [PLAIN] + ([saved] if saved else [])
    monkeypatch.setattr(provider_api, 'skill_settings', lambda *_: settings(rows=rows))
    kept = mask_settings_secret('OPENAI_COMPATIBLE_API_KEY', (saved or ROW)['api_key'])
    result = provider_api._run_provider_test('openai-compatible', {'api_key': kept, **draft, 'profile': PROFILE}, NAME)
    if sent_key is None:
        assert result.get('ok') is not True and 'model' not in result and not server.requests
        assert KEY not in json.dumps(result) and PLAIN['api_key'] not in json.dumps(result)
        return
    assert result == {'ok': True, 'model': MODEL}
    [(request, body)] = server.requests
    assert request.headers.get_list('authorization') == [f'Bearer {sent_key}'] and str(request.url).startswith(BASE_URL)
    assert body['model'] == MODEL


def test_an_ordinary_compatible_test_names_no_model(stub, monkeypatch):
    server, _ = stub
    monkeypatch.setattr(provider_api, 'skill_settings', lambda *_: settings(
        rows=[PLAIN], model='openai-compatible@plain::fixture-model'))
    result = provider_api._run_provider_test('openai-compatible', {'base_url': PLAIN['base_url']}, 'plain')
    assert result == {'ok': True}
    assert all(str(request.url).startswith(PLAIN['base_url']) for request, _ in server.requests)


def test_a_draft_reusing_a_deleted_membership_name_is_an_ordinary_key(stub, monkeypatch, tmp_path):
    """A profile comes only from a saved row: after the membership row is deleted, a draft under its name is tested and
    listed at the draft's own address as any compatible key."""
    from starlette.applications import Starlette
    from starlette.routing import Route

    from ouroboros import config
    from ouroboros.gateway.owner_settings import _owner_update_settings, _owner_write_settings, fields_on_saved_document

    server, async_client = stub
    monkeypatch.delenv('OUROBOROS_CONNECTIONS')
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(config, 'SETTINGS_PATH', tmp_path / 'settings.json')
    _owner_write_settings({'OUROBOROS_CONNECTIONS': [ROW]}, allow_safety_lowering=True)
    _owner_update_settings(fields_on_saved_document({'OUROBOROS_CONNECTIONS': []}))
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **opts: async_client(transport=httpx.MockTransport(server), **opts))
    draft = {'base_url': 'https://ordinary.invalid/v1', 'api_key': 'fixture-ordinary'}
    result = provider_api._run_provider_test('openai-compatible', draft, NAME)
    assert 'membership' not in str(result.get('error', '')) and server.requests
    assert all(str(request.url).startswith(draft['base_url']) for request, _ in server.requests)
    path = '/api/openai-compatible/models'
    app = Starlette(routes=[Route(path, provider_api.api_openai_compatible_models, methods=['POST'])])

    async def listing():
        async with async_client(transport=httpx.ASGITransport(app=app), base_url='http://testserver') as client:
            return await client.post(path, json={'baseUrl': draft['base_url'], 'apiKey': draft['api_key'], 'connection': NAME})

    assert asyncio.run(listing()).json() == {'models': [MODEL], 'windows': {MODEL: 300000}}


@pytest.mark.parametrize('answer, message', [
    ("You've reached your weekly (7-day) usage limit", 'Kimi Code membership usage limit reached'),
    ('Your credit balance is insufficient', 'No credits'),
    ("You've reached your concurrent request limit", 'Rate limited'),
])
def test_test_reports_three_distinct_429s_without_retry(stub, answer, message):
    server, _ = stub
    server.error = (429, answer)
    assert provider_api._run_provider_test_with_settings('openai-compatible', settings(), NAME) == {
        'ok': False, 'error': message, 'model': MODEL}
    assert len(server.requests) == 1


@pytest.mark.parametrize('status, message, kind, retry', [
    (401, 'Invalid Authentication', 'auth_error', False),
    (403, 'Your current plan supports only k3.1-pro up to 256K context', 'auth_error', False),
    (403, "WE'RE UNABLE TO VERIFY YOUR MEMBERSHIP BENEFITS AT THIS TIME. Please ensure your membership is active.",
     'provider_transient', True),
    (429, "You've reached your 5-hour usage limit", 'subscription_window_exhausted', False),
    pytest.param(429, "YOU'VE REACHED YOUR 5-HOUR USAGE LIMIT. Check the Console.", 'subscription_window_exhausted', False, id='upper-window'),
    (429, "The server did not say: You've reached your 5-hour usage limit", 'provider_transient', True),
    (429, 'The server did not say: Your credit balance is insufficient', 'provider_transient', True),
    (429, "You've reached your weekly (7-day) usage limit", 'subscription_window_exhausted', False),
    (429, "You've reached your monthly usage limit for this billing cycle", 'subscription_window_exhausted', False),
    (429, 'Your credit balance is insufficient', 'quota_exhausted', False),
    (429, "Your organization's Extra Usage balance has run out", 'quota_exhausted', False),
    (429, "You've reached the Extra Usage limit set for your account by your organization", 'quota_exhausted', False),
    (429, "You've reached your concurrent request limit", 'provider_transient', True),
    (429, 'An unknown limit', 'provider_transient', True),
])
def test_provider_refusals(stub, tmp_path, status, message, kind, retry):
    from ouroboros.failure_classification import confirmed_api_key_refusal
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.model_wait import model_wait_reason
    from ouroboros.route_health import API_KEY_AUTH, API_KEY_BILLING, active_connection_refusal

    server, _ = stub
    server.error = (status, message)
    with pytest.raises(Exception) as error:
        chat()
    fact = classify_llm_exception(error.value)
    assert (fact.kind, fact.retry_same_request, fact.status_code) == (kind, retry, status)
    expected = API_KEY_AUTH if status == 401 else API_KEY_BILLING if kind == 'quota_exhausted' else ''
    assert confirmed_api_key_refusal(error.value, model=ROUTE, use_local=False) == expected
    if status == 429:
        revision = error.value.physical_attempt_capture.connection_revision
        assert revision
        episode = active_connection_refusal(tmp_path, 'openai-compatible', NAME, current_revision=revision)
        if expected:
            assert (episode['status_code'], episode['code'], episode['words']) == (429, 'quota_exhausted', message)
        else:
            assert episode is None
    if kind == 'subscription_window_exhausted':
        assert model_wait_reason(error.value) == 'quota'
    if status == 401:
        assert all(word in fact.said[1] for word in ('Kimi Code Console', 'expired', 'revoked', 'Open Platform'))
    assert len(server.requests) == 1


@pytest.mark.parametrize('status, message, retry_after', [
    (403, "WE'RE UNABLE TO VERIFY YOUR MEMBERSHIP BENEFITS AT THIS TIME. Please ensure your membership is active.", 45.0),
    (429, "You've reached your 5-hour usage limit", None),
    (429, 'Your credit balance is insufficient', None),
])
def test_only_a_transient_membership_check_keeps_the_retry_after_it_was_sent(stub, status, message, retry_after):
    """Kimi's transient membership check waits as any transient failure, by the Retry-After it was sent; a spent
    window or credit stays final, with no reset date read from that header."""
    from ouroboros.loop_llm_call import classify_llm_exception

    server, _ = stub
    server.error, server.error_headers = (status, message), {'retry-after': '45'}
    with pytest.raises(Exception) as error:
        chat()
    fact = classify_llm_exception(error.value)
    assert (fact.retry_after_sec, fact.reset_at) == (retry_after, '') and len(server.requests) == 1
    assert fact.retry_same_request is (retry_after is not None)


@pytest.mark.parametrize('case', ['rate', 'window', 'coded-window', 'window-with-output',
                                  'sse-window', 'sse-window-after-output', 'sse-unframed-json'])
def test_direct_main_only_parks_on_an_uncontradicted_membership_window(stub, tmp_path, monkeypatch, case):
    import openai
    from queue import Queue
    from ouroboros.llm_observability import SendRefusals
    from ouroboros.llm_stream import IncompleteProviderStream, ProviderStreamError
    from ouroboros.model_wait import ModelWaitInterrupted, task_model_wait_scope
    from ouroboros.route_health import active_connection_refusal
    from ouroboros.task_carrier import owner_wait_surface
    from ouroboros.task_results import write_task_result
    from ouroboros.transport_custody import track_physical_attempts
    from ouroboros.usage_accounting import last_physical_attempt_capture

    server, _ = stub
    server.error = (429, "You've reached your 5-hour usage limit" if case != 'rate' else 'Concurrent request limit')
    stream = case.startswith('sse-')
    if case in {'coded-window', 'window-with-output'} or stream:
        respond = Stub.__call__

        def reply(self, request):
            response = respond(self, request)
            if response.status_code != 429:
                return response
            body = response.json()
            body['error']['code'] = 'insufficient_quota'
            if case == 'window-with-output':
                body['usage'] = {'completion_tokens': 1}
            if stream:
                body['error'].update(code=429, type='insufficient_quota')
                if case == 'sse-unframed-json':
                    return httpx.Response(200, json=body)
                frames = [body]
                if case == 'sse-window-after-output':
                    frames.insert(0, {'choices': [{'index': 0, 'delta': {'content': 'partial answer'}}]})
                return httpx.Response(200, text=''.join(f'data: {json.dumps(frame)}\n\n' for frame in frames),
                                      headers={'Content-Type': 'text/event-stream'})
            return httpx.Response(429, json=body)

        monkeypatch.setattr(Stub, '__call__', reply)
    task = {'id': 'kimi-fixture', 'type': 'task', 'chat_id': 1}
    write_task_result(tmp_path, task['id'], 'running', chat_id=1, root_task_id=task['id'])
    assert owner_wait_surface(task)
    publications = Queue()
    waits_for_window = case in {'window', 'coded-window', 'sse-window'}
    error_type = (ModelWaitInterrupted if waits_for_window else IncompleteProviderStream if case == 'sse-unframed-json'
                  else ProviderStreamError if stream else openai.RateLimitError)
    tracker = SendRefusals(None, tmp_path / 'logs', None, {})
    with (task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=publications, worker_slot_held=True,
                               owner_control=lambda: None if publications.empty() else 'owner_stop') as owner,
          owner.register_reprepare('main', lambda values: values, api_key_wait=True), track_physical_attempts(tracker)):
        with pytest.raises(error_type) as error:
            chat(model_role='main', stream=stream)
        capture = last_physical_attempt_capture()
        waits = owner.read_rows()
    assert len(server.requests) == 1
    assert active_connection_refusal(tmp_path, 'openai-compatible', NAME, current_revision=capture.connection_revision) is None
    if case == 'sse-unframed-json':
        assert error.value.code == 'model_outcome_unknown' and capture.state == 'unresolved'
    if waits_for_window:
        waiting, resolved = list(publications.queue)
        assert (waiting['state'], waiting['model'], waiting['reason']) == ('waiting', ROUTE, 'quota')
        assert waiting['refusal_code'] == 'subscription_window_exhausted'  # the received, settled window refusal
        assert waiting['connection_profile'] == PROFILE and 'connection_reason' not in waiting
        assert waiting['reset_at'] == '' and waiting['auto_continue'] is False
        assert resolved['state'] == 'resolved' and resolved['resolution'] == 'owner_stop'
        assert waits[waiting['wait_id']]['revision'] == resolved['revision'] > waiting['revision']
    else:
        assert publications.empty() and not waits


@pytest.mark.parametrize('profile, extra, credit, wait_code, health_code', [
    pytest.param(PROFILE, {}, False, 'subscription_window_exhausted', None, id='membership-window'),
    pytest.param(PROFILE, {'completion_tokens': 1}, False, None, None, id='window-with-output'),
    pytest.param(PROFILE, {'cost': 0.25}, False, None, None, id='window-with-bill'),
    pytest.param(PROFILE, {}, True, 'api_key_billing', 'quota_exhausted', id='membership-credit'),
    pytest.param('kimi-payg', {}, False, 'api_key_billing', 'insufficient_quota', id='platform'),
    pytest.param('', {}, False, 'api_key_billing', 'insufficient_quota', id='ordinary'),
    pytest.param('qwencloud', {}, False, None, None, id='qwen-token-rate'),
])
def test_returned_429_reaches_wait_and_health_with_the_sends_own_plan(
        stub, tmp_path, monkeypatch, profile, extra, credit, wait_code, health_code):
    from queue import Queue

    from ouroboros import kimi_payg, qwencloud
    from ouroboros.llm_observability import SendRefusals
    from ouroboros.model_wait import ModelWaitInterrupted, task_model_wait_scope
    from ouroboros.route_health import active_connection_refusal
    from ouroboros.task_results import write_task_result
    from ouroboros.transport_custody import track_physical_attempts
    from ouroboros.usage_accounting import last_physical_attempt_capture

    server, _ = stub
    # Keep the same connection and model names even when a different kind of key takes the send.
    base_url = {PROFILE: BASE_URL, kimi_payg.PROFILE: kimi_payg.BASE_URL,
                qwencloud.PROFILE: f'https://{qwencloud.HOST}/compatible-mode/v1'}.get(profile, BASE_URL)
    monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps([{**ROW, 'profile': profile, 'base_url': base_url}]))
    message = 'Your credit balance is insufficient' if credit else "You've reached your 5-hour usage limit"
    server.body = {'error': {'code': 429, 'type': 'insufficient_quota', 'message': message}, 'choices': [], 'usage': extra}
    task = {'id': 'kimi-fixture', 'type': 'task', 'chat_id': 1}
    write_task_result(tmp_path, task['id'], 'running', chat_id=1, root_task_id=task['id'])
    publications = Queue()
    tracker = SendRefusals(None, tmp_path / 'logs', None, {})
    with (task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=publications, worker_slot_held=True,
                               owner_control=lambda: None if publications.empty() else 'owner_stop') as owner,
          owner.register_reprepare('main', lambda values: values, api_key_wait=True), track_physical_attempts(tracker)):
        if wait_code:
            with pytest.raises(ModelWaitInterrupted) as stopped:
                chat(model_role='main', tools=TOOLS)
            assert stopped.value.control_reason == 'owner_stop'
        else:
            _, usage = chat(model_role='main', tools=TOOLS)
            assert usage['provider_error']['code'] == 429
            if 'cost' in extra:
                assert usage['cost'] == extra['cost'] and usage['cost_final'] is True
        capture = last_physical_attempt_capture()
    assert len(server.requests) == 1 and str(server.requests[0][0].url) == base_url + '/chat/completions'
    assert capture.connection_profile == profile and capture.connection_revision
    rows = [row for row in publications.queue if 'wait_id' in row]
    if wait_code:
        waiting, resolved = rows
        assert waiting['model'] == ROUTE and waiting['refusal_code'] == wait_code
        assert waiting.get('connection_profile', '') == (profile if profile in {PROFILE, kimi_payg.PROFILE} else '')
        assert waiting['reason'] == ('quota' if wait_code == 'subscription_window_exhausted' else 'unavailable')
        assert waiting['reset_at'] == '' and waiting['auto_continue'] is False
        assert resolved['state'] == 'resolved' and resolved['resolution'] == 'owner_stop'
    else:
        assert rows == []
    episode = active_connection_refusal(tmp_path, 'openai-compatible', NAME, current_revision=capture.connection_revision)
    if health_code:
        assert (episode['status_code'], episode['code'], episode['words']) == (429, health_code, message)
    else:
        assert episode is None


@pytest.mark.parametrize('model', [ROUTE, f'{ROUTE} (local)'], ids=['route', 'legacy-label-on-network'])
@pytest.mark.parametrize('cause', ['missing', 'unconfirmed-window'])
def test_a_membership_wait_card_names_its_profile_and_only_a_received_window(stub, tmp_path, cause, model):
    """A Kimi Code wait card carries its row's profile. Its usage-window code (``refusal_code``) needs a received,
    settled 429 (``failure_classification.confirmed_subscription_refusal``): an unavailable key, or the window's words with no
    response behind them, never shows it."""
    from queue import Queue

    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_wait import ModelWaitInterrupted, TaskModelWait
    from ouroboros.task_results import write_task_result

    error = ConnectionUnavailable(f'openai-compatible@{NAME}', 'missing')
    if cause == 'unconfirmed-window':
        error = RuntimeError('fixture: no response was received')
        error.kimi_code_refusal = ('subscription_window_exhausted', 'Kimi Code', "You've reached your 5-hour usage limit")
    published = Queue()
    write_task_result(tmp_path, 'fixture', 'running')
    waiter = TaskModelWait(task={'id': 'fixture'}, drive_root=tmp_path, event_queue=published, worker_slot_held=False)
    with pytest.raises(ModelWaitInterrupted):
        waiter.wait(None, error, {'model': model, 'model_role': 'main', 'use_local': False,
                                  'model_poll_control': lambda: 'cancelled'})
    row, resolved = list(published.queue)
    assert row['connection_profile'] == PROFILE and not {'refusal_code', 'connection_reason'} & row.keys()
    assert row['reason'] == ('connection_unavailable' if cause == 'missing' else 'quota')
    assert resolved['resolution'] == 'cancelled' and resolved['wait_id'] == row['wait_id']


@pytest.mark.parametrize('sentence, units, bound, tokens', [
    ('Invalid request: Your request exceeded model token limit: 262144 (requested: 558009)', 'tokens', 262144, 262144),
    ('Your request exceeded model token limit: 262144', 'tokens', 262144, 262144),
    ('total message size 5943865 exceeds limit 2097152', 'bytes', 2097152, 0),
])
def test_provider_size_fact_is_not_guessed_from_model_name(sentence, units, bound, tokens):
    from ouroboros.size_refusal import parse

    body = {'error': {'message': sentence}}
    fact = parse(400, body)
    assert (fact.units, fact.window, fact.token_window) == (units, bound, tokens)
    assert parse(403, body) is None


def test_catalog_and_window_use_the_resolved_connection_not_another_key(stub, tmp_path):
    server, async_client = stub
    target = resolve_target(ROUTE, settings())

    async def get_list():
        async with async_client(transport=httpx.MockTransport(server), follow_redirects=True) as client:
            return await provider_api._connection_loader('openai-compatible', target, False)(client)

    assert asyncio.run(get_list())[0]['id'] == MODEL
    result = capability_evidence.probe(tmp_path, provider='openai-compatible', model=ROUTE,
                                       base_url='https://other.invalid/v1', api_key='wrong-key', target=target)
    assert result.window_tokens == 300000
    for request, _body in server.requests:
        assert_identity(request)
        assert request.url.path == '/coding/v1/models'
    server.redirect = True
    with pytest.raises(httpx.HTTPStatusError) as error:
        asyncio.run(get_list())
    assert error.value.response.status_code == 307 and server.requests[-1][0].url.host == 'api.kimi.ai'
    server.requests.clear()
    failed = capability_evidence.probe(tmp_path, provider='openai-compatible', model=ROUTE,
                                       base_url=BASE_URL, target=target, force=True)
    assert failed.window_tokens == 300000 and len(server.requests) == 1  # retained prior evidence, no redirect
    assert_identity(server.requests[0][0])


def test_output_only_metadata_refresh_and_settings_share_the_bound_window(stub, tmp_path, monkeypatch):
    from ouroboros.response_limits import bind_context_route, probe_context_route, response_limit_preview

    server, _ = stub
    doc = settings()
    route = {'provider': 'openai-compatible', 'model': ROUTE, 'base_url': '', 'use_local': False, 'options': {}}
    bind_context_route(route, doc)
    first = probe_context_route(tmp_path, route, task={})
    assert first.window_tokens == 300000 and not first.response_limit['max_output_tokens']
    original_age = capability_evidence._age_seconds
    monkeypatch.setattr(capability_evidence, '_age_seconds', lambda stamp: (
        capability_evidence._FAILED_TTL_SEC + 1 if stamp == first.response_limit['observed_at'] else original_age(stamp)))
    server.catalog = {**server.catalog, 'max_output_tokens': 8192}
    second = probe_context_route(tmp_path, route, task={})
    assert second.window_tokens == first.window_tokens and second.response_limit['max_output_tokens'] == 8192
    assert len(server.requests) == 2
    for request, _ in server.requests:
        assert_identity(request)
    preview_route = {'provider': 'openai-compatible', 'model': ROUTE, 'base_url': '', 'use_local': False}
    original = response_limit_preview(tmp_path, preview_route, settings=doc)
    assert original['window_route']['route_fp'] == first.route_fp == second.route_fp
    assert original['window']['tokens'] == 300000 and original['response_limit']['max_output_tokens'] == 8192
    monkeypatch.setattr(net_transport, 'ouroboros_client_headers', lambda: {'User-Agent': 'Ouroboros/next'})
    assert response_limit_preview(tmp_path, preview_route, settings=doc)['window_route'] == original['window_route']
    assert len(server.requests) == 2  # preview only reads retained evidence


@pytest.mark.parametrize('answers', [True, False], ids=['smaller-plan', 'unavailable'])
def test_replacing_membership_key_does_not_borrow_automatic_limits(stub, tmp_path, monkeypatch, answers):
    from ouroboros.context_window import bound_target_scope
    from ouroboros.response_limits import (
        bind_context_route, probe_context_route, response_allowance, response_limit_for_target, response_limit_preview,
    )

    server, _ = stub
    route = {'provider': 'openai-compatible', 'model': ROUTE, 'base_url': '', 'use_local': False, 'options': {}}
    doc = settings()
    first_route = {**route}
    bind_context_route(first_route, doc)
    server.catalog = {**server.catalog, 'context_length': 1048576, 'max_output_tokens': 65536}
    first = probe_context_route(tmp_path, first_route, task={})
    assert (first.window_tokens, first.response_limit['max_output_tokens'], len(server.requests)) == (1048576, 65536, 1)
    assert probe_context_route(tmp_path, first_route, task={}).window_tokens == first.window_tokens
    capability_route = first_route['_resolved_target']['capability_route']
    assert response_allowance(ROUTE, 131072, capability_route=capability_route, allow_fetch=True) == 65536
    assert len(server.requests) == 1

    replacement_key = 'fixture-kimi-replacement-key'
    next_doc = settings([{**ROW, 'api_key': replacement_key}])
    monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps(next_doc['OUROBOROS_CONNECTIONS']))
    next_route = {**route}
    bind_context_route(next_route, next_doc)
    target = next_route['_resolved_target']
    preview = response_limit_preview(tmp_path, route, settings=next_doc)
    assert preview['window']['tokens'] is None and preview['response_limit']['max_output_tokens'] == 0
    assert response_limit_for_target(target).max_output_tokens == 0 and len(server.requests) == 1
    assert response_allowance(ROUTE, 131072, capability_route=capability_route, allow_fetch=True) == 131072
    assert preview['window_route']['route_fp'] == first.route_fp
    assert replacement_key not in json.dumps(preview) and bound_target_scope(target, ROUTE) not in json.dumps(preview)

    server.catalog = {**server.catalog, 'context_length': 262144, 'max_output_tokens': 8192}
    server.redirect = not answers  # a failed metadata read must not use the previous member's limits
    next_read = probe_context_route(tmp_path, next_route, task={})
    assert (next_read.window_tokens, next_read.response_limit['max_output_tokens']) == (
        (262144, 8192) if answers else (0, 0))
    assert len(server.requests) == 2  # context and output share the same GET; a redirect does not escape
    request, _ = server.requests[-1]
    assert request.headers['authorization'] == f'Bearer {replacement_key}'
    assert (request.url.host, request.url.path) == ('api.kimi.ai', '/coding/v1/models')
    assert response_limit_for_target(target).max_output_tokens == (8192 if answers else 0)
    assert next_read.route_fp == first.route_fp


def test_profile_is_required_to_opt_in_and_keys_stay_on_their_own_endpoint(stub):
    from ouroboros.gateway.secret_rows import ProfileKeyMoved, mask_connections, rehydrate_connections
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.provider_connections import configured_connections, normalize_connections
    from ouroboros.secret_masking import mask_settings_secret

    server, _ = stub
    for row in ({**ROW, 'api_key': ''}, {**ROW, 'enabled': False}, {**ROW, 'base_url': BASE_URL + '/other'},
                {**ROW, 'profile': 'unknown'}):
        assert configured_connections(settings([row])) == []
        with pytest.raises(ConnectionUnavailable):
            resolve_target(ROUTE, settings([row]))
    manual = {key: value for key, value in ROW.items() if key != 'profile'}
    assert 'profile' not in resolve_target(ROUTE, settings([manual]))
    assert 'profile must be qwencloud' in normalize_connections([{**ROW, 'profile': 'unknown'}])[1]
    assert 'membership Base URL' in normalize_connections([{**ROW, 'base_url': BASE_URL + '/'}])[1]
    shown, = mask_connections([ROW])
    with pytest.raises(ProfileKeyMoved):
        rehydrate_connections([{key: value for key, value in shown.items() if key != 'profile'}], [ROW])
    monkeypatch_settings = provider_api._same_endpoint({'provider': 'openai-compatible', 'base_url': BASE_URL,
                                                       'profile': NAME}, {'provider': 'openai-compatible', 'base_url': BASE_URL})
    assert monkeypatch_settings is False and shown['api_key'] == mask_settings_secret('OPENAI_COMPATIBLE_API_KEY', KEY)
    assert not server.requests
    server.redirect = True
    with pytest.raises(Exception) as redirect:
        chat()
    assert redirect.value.status_code == 307 and len(server.requests) == 1


def test_a_kimi_key_and_the_media_gate_read_one_rule_for_the_sdk_environment(stub, monkeypatch):
    """The profiled client drops the SDK's environment, so an attached original may go to Kimi."""
    import openai

    from ouroboros import net_transport
    from ouroboros.llm_routing import resolve_target
    from ouroboros.tools.vision_media import _unbound_transport

    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-ambient")  # beside the stub's OPENAI_ORG_ID and OPENAI_CUSTOM_HEADERS
    document = {"OUROBOROS_CONNECTIONS": [ROW, PLAIN]}
    kimi, ordinary = resolve_target(ROUTE, document), resolve_target("openai-compatible@plain::fixture", document)
    for target, profiled in ((kimi, True), (ordinary, False)):
        assert net_transport.profiled_client(target) is profiled
        assert (net_transport.openai_client_class(target) is not openai.OpenAI) is profiled
    assert net_transport.sdk_environment_identity(kimi) == [] and _unbound_transport(kimi) == ""
    assert set(net_transport.sdk_environment_identity(ordinary)) == {
        "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS"} and _unbound_transport(ordinary)


def test_defaults_do_not_invent_price_or_fallback_and_expose_the_standard_single_reviewer():
    from ouroboros.pricing import estimate_cost_optional
    from ouroboros.provider_models import compatible_only_main_model
    from ouroboros.server_runtime import propose_unauthored_model_slots
    from ouroboros.subscription_install_presets import factory_review_rows

    doc = settings(OPENROUTER_API_KEY='synthetic-router')
    propose_unauthored_model_slots(doc, {'OUROBOROS_MODEL'})
    assert doc['OUROBOROS_MODEL_FALLBACKS'] == ''
    assert doc['OUROBOROS_MODEL_LIGHT'] == ''
    [reviewer] = factory_review_rows(doc)
    assert reviewer['route']['target_id'] == ROUTE and reviewer['review_eligible'] is True
    assert compatible_only_main_model(settings()) == ROUTE  # a Kimi-only install reviews with its Main (#1116)
    assert estimate_cost_optional('openai-compatible::moonshotai/kimi-k3.1-pro', 1000, 1000) is None
    doc['OUROBOROS_MODEL_FALLBACKS'] = 'openai/gpt-test'
    propose_unauthored_model_slots(doc, {'OUROBOROS_MODEL', 'OUROBOROS_MODEL_FALLBACKS'})
    assert doc['OUROBOROS_MODEL_FALLBACKS'] == 'openai/gpt-test'


CODEX = 'claudexor::codex=fixture-main'


@pytest.mark.parametrize('main', [ROUTE, CODEX], ids=['kimi-code', 'codex'])
def test_an_installation_subscription_main_keeps_service_roles_off_a_key_beside_it(main):
    """A Kimi Code Main is a subscription Main like Codex (``subscription_slot_defaults``): unauthored Light and
    Fallbacks stay blank beside an OpenRouter key, chosen values stay, and the local lane keeps its own options."""
    from ouroboros.server_runtime import propose_unauthored_model_slots, subscription_slot_defaults

    roles = ('OUROBOROS_MODEL_LIGHT', 'OUROBOROS_MODEL_FALLBACKS')
    doc = settings(model=main, OPENROUTER_API_KEY='fixture-router')
    propose_unauthored_model_slots(doc, {'OUROBOROS_MODEL'})
    assert [doc[key] for key in roles] == ['', '']
    chosen = dict(zip(roles, ('openrouter::fixture/light', 'openrouter::fixture/fallback')))
    doc = settings(model=main, OPENROUTER_API_KEY='fixture-router', **chosen)
    propose_unauthored_model_slots(doc, {'OUROBOROS_MODEL', *roles})
    assert {key: doc[key] for key in roles} == chosen
    assert subscription_slot_defaults(settings(model=main, USE_LOCAL_FALLBACK=True)) == dict(zip(roles, ('', f'{main} (local)')))
    assert subscription_slot_defaults(settings(model=main, USE_LOCAL_MAIN=True)) == {}


def test_a_legacy_local_label_on_a_network_kimi_main_keeps_its_profile_for_every_reader(stub, tmp_path):
    """On the network lane `` (local)`` is part of the model ID (``parse_model_route`` with ``use_local=False``), as
    the send resolves it: the profile readers take that lane, while the local lane and an unstated one do not."""
    from ouroboros.provider_connections import model_connection_profile
    from ouroboros.response_limits import response_limit_preview
    from ouroboros.server_runtime import propose_unauthored_model_slots, subscription_slot_defaults

    labelled = f'{ROUTE} (local)'
    assert [model_connection_profile(labelled, settings(), use_local=lane) for lane in (False, None, True)] == [
        PROFILE, '', '']
    doc = settings(model=labelled, OPENROUTER_API_KEY='fixture-router')
    propose_unauthored_model_slots(doc, {'OUROBOROS_MODEL'})
    assert [doc[key] for key in ('OUROBOROS_MODEL_LIGHT', 'OUROBOROS_MODEL_FALLBACKS')] == ['', '']
    assert subscription_slot_defaults(settings(model=labelled, USE_LOCAL_MAIN=True)) == {}
    off = settings(rows=[{**ROW, 'enabled': False}], model=labelled)
    with pytest.raises(ValueError, match='Kimi Code connection'):
        response_limit_preview(tmp_path, {'model': labelled, 'provider': 'openai-compatible', 'use_local': False},
                               settings=off)


def _installation_document(monkeypatch, tmp_path, **values):
    from ouroboros import config

    monkeypatch.setattr(config, 'SETTINGS_PATH', tmp_path / 'settings.json')
    for key in ('OUROBOROS_CONNECTIONS', 'OUROBOROS_MODEL_FALLBACKS', 'OUROBOROS_MODEL_FALLBACK', 'USE_LOCAL_FALLBACK'):
        monkeypatch.delenv(key, raising=False)
    save_document(**settings(OPENROUTER_API_KEY='fixture-router', **values))


@pytest.mark.parametrize('chosen', [ROUTE, CODEX], ids=['kimi-code', 'codex'])
def test_a_composer_choice_changes_only_the_reply_not_the_installation_roles(stub, monkeypatch, tmp_path, chosen):
    """The composer chip changes only the reply; service roles and what they spend are set in Settings. With Main on
    another provider, a Kimi Code chip keeps the installation's proposals and fallback chain, as a Codex chip does."""
    from types import SimpleNamespace

    from ouroboros.loop_routes import fallback_candidates
    from ouroboros.model_slots import parse_fallback_chain
    from ouroboros.server_runtime import provider_slot_proposals

    installation = settings(model='openrouter::test/global', OPENROUTER_API_KEY='fixture-router')
    assert provider_slot_proposals({**installation, 'OUROBOROS_MAIN_CHAT_MODEL': chosen}) == provider_slot_proposals(installation)
    _installation_document(monkeypatch, tmp_path, model='openrouter::test/global', OUROBOROS_MAIN_CHAT_MODEL=chosen)
    chain = parse_fallback_chain()
    ctx = SimpleNamespace(primary_route={'model': chosen, 'role': 'main', 'use_local': False}, _accumulated_usage={})
    assert chain and fallback_candidates(ctx, chosen, False, 'main', None) == [
        (model, f'fallback:{index}', False, False) for index, model in enumerate(chain)]


@pytest.mark.parametrize('main', [ROUTE, CODEX], ids=['kimi-code', 'codex'])
def test_background_and_service_roles_follow_a_subscription_main_and_an_owners_chain(stub, monkeypatch, tmp_path, main):
    """Consciousness, Light and Safety follow a Kimi Code Main as they follow Codex, no fallback is recruited from the
    key beside it, and an owner's chain is walked as written: no veto for autonomous work."""
    from types import SimpleNamespace

    from ouroboros.loop_routes import fallback_candidates
    from ouroboros.model_slots import parse_fallback_chain
    from ouroboros.route_choice import following_route

    _installation_document(monkeypatch, tmp_path, model=main)
    assert [following_route(role) for role in ('consciousness', 'light', 'safety')] == [(main, False)] * 3
    ctx = SimpleNamespace(primary_route={'model': main, 'role': 'main', 'use_local': False}, _accumulated_usage={})
    assert parse_fallback_chain() == [] and fallback_candidates(ctx, main, False, 'main', None) == []
    _installation_document(monkeypatch, tmp_path, model=main, OUROBOROS_MODEL_FALLBACKS='openrouter::test/chosen')
    assert fallback_candidates(ctx, main, False, 'main', None) == [('openrouter::test/chosen', 'fallback:0', False, False)]


@pytest.mark.parametrize("role", ["safety", "vision", "consciousness", "light"])
def test_a_role_moved_off_kimi_wakes_and_hands_off_like_any_route(stub, monkeypatch, tmp_path, role):
    from types import SimpleNamespace

    from ouroboros import config, model_slots, route_choice

    key = model_slots.MODEL_ROLE_SETTINGS[role]
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    save_document(**{key: ROUTE}, OUROBOROS_CONNECTIONS=[ROW])
    ctx = SimpleNamespace(route_choice=route_choice.following(role), active_model=ROUTE, active_use_local=False,
                          task_metadata={"model_role": role})
    watch = route_choice.wait_watch_entry(SimpleNamespace(tool_context=ctx), role, ROUTE, False, round_wake=True)
    new = "openai::chosen"
    save_document(**{key: new}, OUROBOROS_CONNECTIONS=[ROW])
    assert route_choice.following_moved(ctx)
    assert route_choice.wait_watch_change(SimpleNamespace(tool_context=ctx), watch) == (route_choice.ROUTE_MOVED_WAKE, None)
    assert route_choice.round_route(ctx, None, (ROUTE, False)) == (new, False)


@pytest.mark.parametrize("missing", [False, True], ids=["disabled", "missing"])
def test_unavailable_kimi_and_ordinary_configured_supervisors_hold_alike(supervisor, monkeypatch, missing):
    from ouroboros import config, model_slots, safety

    ordinary = "openai-compatible@ordinary::fixture"
    other = {"kind": "openai-compatible", "name": "ordinary", "enabled": False}
    rows = [{**ROW, "enabled": False}, other]
    monkeypatch.delenv("OUROBOROS_CONNECTIONS", raising=False)
    monkeypatch.setattr(config, "SETTINGS_PATH", supervisor.ctx.drive_root / "settings.json")
    monkeypatch.setattr(safety, "safety_route", model_slots.safety_route)
    monkeypatch.setattr(safety, "runtime_setting", config.runtime_setting)
    monkeypatch.setattr(safety, "_resolve_safety_routing", REAL_SAFETY_ROUTING)
    choices = []
    for model in (ordinary, ROUTE):
        save_document(OUROBOROS_CONNECTIONS=[] if missing else rows, OUROBOROS_MODEL="openai::main",
                      OPENAI_API_KEY="fixture-only", OUROBOROS_MODEL_SAFETY=model)
        # No transport response means no verdict. The selected unavailable checker holds in both cases.
        supervisor.replies.append(RuntimeError("fixture checker unavailable"))
        assessment = safety._run_llm_check("fixture_tool", {}, [], supervisor.ctx)
        choices.append((assessment[0], assessment.status, assessment.cause.replace(model, "<model>")))
    assert all(not result[0] for result in choices)
    assert choices[0] == choices[1]
    assert not supervisor.calls


@pytest.mark.parametrize('key, enabled, should_send', [(KEY, True, True), ('', True, False), (KEY, False, False)])
def test_safety_inherits_a_ready_kimi_main_with_the_compatible_structured_hint(stub, monkeypatch, key, enabled, should_send):
    from ouroboros.safety import _run_llm_check

    server, _ = stub
    server.body = {**BODY, 'choices': [{'message': {'role': 'assistant',
                   'content': '{"status":"DANGEROUS","reason":"fixture refusal"}'}}]}
    for setting in ('OPENROUTER_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'DEEPSEEK_API_KEY', 'MINIMAX_API_KEY',
                    'ZAI_API_KEY', 'OPENAI_COMPATIBLE_API_KEY', 'OPENAI_COMPATIBLE_BASE_URL', 'OPENAI_BASE_URL'):
        monkeypatch.delenv(setting, raising=False)
    monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps([{**ROW, 'api_key': key, 'enabled': enabled}]))
    monkeypatch.setenv('OUROBOROS_MODEL', ROUTE)
    for role in ('LIGHT', 'SAFETY', 'FALLBACKS'):
        monkeypatch.setenv('OUROBOROS_MODEL_' + role, '')
    monkeypatch.setenv('USE_LOCAL_MAIN', 'false')
    monkeypatch.setenv('USE_LOCAL_LIGHT', 'false')
    allowed, _detail = _run_llm_check('fixture_tool', {'path': 'fixture.txt'}, [], None)
    if should_send:
        assert not allowed
        [(request, body)] = server.requests
        assert_identity(request)
        assert body['response_format'] == {'type': 'json_object'}
    else:
        assert not server.requests


SPACED = {**ROW, 'name': f'{NAME} '}  # a hand-written operator row: every reader strips its name (``find_row``)
NAMESAKES = [{**PLAIN, 'name': NAME}, SPACED]  # one kind and, once stripped, one name: two matches


@pytest.mark.parametrize('rows, draft, sent', [
    pytest.param([SPACED], {'api_key': 'fixture-rotated'}, (BASE_URL, 'fixture-rotated'), id='draft-replaces-its-row'),
    pytest.param([{**SPACED, 'enabled': False}], {}, (BASE_URL, KEY), id='switched-off-row-is-tested'),
    pytest.param(NAMESAKES, {}, 'duplicate_connection_name', id='first-match'),
    pytest.param([{**PLAIN, 'name': NAME}, {'kind': 'openrouter', 'name': NAME, 'api_key': 'fixture-router'}], {},
                 (PLAIN['base_url'], PLAIN['api_key']), id='another-kind-is-no-match'),
    pytest.param([SPACED], {'base_url': OTHER}, 'masked_key_endpoint_changed', id='kept-key-stays-on-its-address'),
])
def test_a_test_replaces_the_row_its_connection_reads_in_both_snapshots(stub, monkeypatch, rows, draft, sent):
    """Test must identify the same unique row by kind and name in both snapshots. If two rows match or the draft
    would move a saved key to a different address, expect a refusal code instead of a (URL, key) pair."""
    from ouroboros.secret_masking import mask_settings_secret

    server, _ = stub
    monkeypatch.delenv('OPENAI_CUSTOM_HEADERS')  # an ordinary row's SDK would read it; the row's own key is asked here
    monkeypatch.setattr(provider_api, 'skill_settings', lambda *_: settings(rows=rows))
    kept = mask_settings_secret('OPENAI_COMPATIBLE_API_KEY', rows[0]['api_key'])
    result = provider_api._run_provider_test('openai-compatible', {'api_key': kept, **draft}, NAME)
    if isinstance(sent, str):
        assert (result['code'], result['_http_status']) == (sent, 400) and not server.requests
        return
    assert result['ok'] is True and all(str(request.url).startswith(sent[0]) for request, _ in server.requests)
    posts = [request for request, _ in server.requests if request.method == 'POST']
    assert posts and all(request.headers.get_list('authorization') == [f'Bearer {sent[1]}'] for request in posts)


@pytest.mark.parametrize('rows, first', [
    pytest.param(NAMESAKES, PLAIN, id='exact-name-first'),
    pytest.param(NAMESAKES[::-1], ROW, id='padded-name-first'),
])
def test_an_ordinary_send_still_reads_the_first_of_two_matching_rows(rows, first):
    """An ordinary send uses the first matching row even when its name has a trailing space."""
    target = resolve_target(ROUTE, settings=settings(rows=rows))
    assert (target['base_url'], target['api_key']) == (first['base_url'], first['api_key'])


def test_a_switched_off_built_in_key_is_tested_whatever_its_row_spells(stub, monkeypatch):
    server, _ = stub
    doc = {'OUROBOROS_CONNECTIONS': [{'kind': 'openai-compatible', 'name': ' default', 'enabled': False}],
           'OPENAI_COMPATIBLE_BASE_URL': PLAIN['base_url'], 'OPENAI_COMPATIBLE_API_KEY': PLAIN['api_key'],
           'OUROBOROS_MODEL': 'openai-compatible::fixture-model'}
    monkeypatch.setattr(provider_api, 'skill_settings', lambda *_: dict(doc))
    assert provider_api._run_provider_test('openai-compatible', {}) == {'ok': True}
    assert server.requests and all(str(request.url).startswith(PLAIN['base_url']) for request, _ in server.requests)


K3 = f'openai-compatible@{NAME}::k3'


@pytest.mark.parametrize('roles, expected', [
    pytest.param({'USE_LOCAL_MAIN': False, 'OUROBOROS_MODEL_LIGHT': K3}, MODEL, id='main-on-the-key'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MODEL_LIGHT': K3}, 'k3', id='main-runs-local'),
    pytest.param({'model': f'{ROUTE} (local)', 'USE_LOCAL_MAIN': False}, f'{MODEL} (local)',
                 id='network-label-is-the-id'),
    pytest.param({'model': f'{ROUTE} (local)', 'USE_LOCAL_MAIN': True}, '', id='labelled-main-runs-local'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MAIN_CHAT_MODEL': K3}, 'k3', id='composer-first-has-no-box'),
    pytest.param({'OUROBOROS_MAIN_CHAT_MODEL': f'{K3} (local)', 'USE_LOCAL_MAIN': False}, MODEL, id='composer-label'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MODEL_LIGHT': K3, 'USE_LOCAL_LIGHT': True}, '',
                 id='light-runs-local'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MODEL_VISION': f'{K3} (local)', 'OUROBOROS_MODEL_SAFETY': K3},
                 'k3', id='boxless-roles-keep-their-label'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MODEL_FALLBACKS': f'openrouter::fixture/other,{K3},{ROUTE}',
                  'USE_LOCAL_FALLBACK': False}, 'k3', id='network-chain-in-order'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MODEL_FALLBACKS': f'{K3},{ROUTE}', 'USE_LOCAL_FALLBACK': True},
                 '', id='local-chain'),
])
def test_a_kimi_test_reads_each_role_on_the_lane_its_send_takes(roles, expected):
    """A role with a local box runs where its box says (``route_choice.following_route``; the chain's one box), so a
    checked one is never this key's model and an unchecked one keeps a `` (local)`` label as part of its ID; the
    composer, Vision and Safety have no box: their label is their lane. Composer first, then the roles in order."""
    picked = provider_api._provider_test_model('openai-compatible', settings(**{'model': ROUTE, **roles}), NAME)
    assert picked == (f'openai-compatible@{NAME}::{expected}' if expected else '')


@pytest.mark.parametrize('roles, expected', [
    pytest.param({'OUROBOROS_MAIN_CHAT_MODEL': f'{ROUTE},x'}, f'{MODEL},x', id='composer-comma-is-its-id'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MODEL_LIGHT': f'{K3},x', 'USE_LOCAL_LIGHT': False}, 'k3,x',
                 id='single-role-comma-is-its-id'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MODEL_FALLBACKS': f'openrouter::fixture/other,{K3},x',
                  'USE_LOCAL_FALLBACK': False}, 'k3', id='chain-still-splits'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MODEL_FALLBACK': f'{K3},x', 'USE_LOCAL_FALLBACK': False}, 'k3',
                 id='legacy-chain-still-splits'),
    pytest.param({'USE_LOCAL_MAIN': True, 'OUROBOROS_MODEL_LIGHT': f'{K3},x', 'USE_LOCAL_LIGHT': True}, '',
                 id='local-role-stays-local'),
])
def test_a_kimi_test_probes_one_complete_id_per_composer_and_single_role(roles, expected):
    """Only the fallback chains split at commas; the composer and each single role hold one complete ID."""
    picked = provider_api._provider_test_model('openai-compatible', settings(**{'model': 'openrouter::fixture/m', **roles}), NAME)
    assert picked == (f'openai-compatible@{NAME}::{expected}' if expected else '')


def test_a_kimi_test_sends_the_comma_id_its_composer_holds(stub):
    server, _ = stub
    provider_api._run_provider_test_with_settings(
        'openai-compatible', settings(OUROBOROS_MAIN_CHAT_MODEL=f'{ROUTE},x', USE_LOCAL_MAIN=False), NAME)
    assert [body['model'] for request, body in server.requests if request.method == 'POST'] == [f'{MODEL},x']


def test_a_tested_id_unsafe_to_show_is_sent_but_not_named(stub):
    """``model`` names the sent ID only when it is a plain one without the key (``llm_probe._model_label``)."""
    server, _ = stub
    result = provider_api._run_provider_test_with_settings(
        'openai-compatible', settings(model=f'{ROUTE} (local)', USE_LOCAL_MAIN=False), NAME)
    [(request, body)] = server.requests
    assert_identity(request)
    assert body['model'] == f'{MODEL} (local)'  # what this Main's own send names (``llm_routing._resolver_route``)
    assert result['ok'] is False and f'different model: {MODEL}' in result['error'] and 'model' not in result
