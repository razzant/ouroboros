"""A route's capability identity: helpers size replies on the endpoint dispatch sends to, and capability snapshots
change no transport payload or unrelated route key."""

import copy
import hashlib
import json

import pytest

from ouroboros import capability_evidence as ce, config, context_fit, llm_routing, response_limits
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import bound_reply_allowance
from ouroboros.response_limits import dispatch_target


def test_helper_capacity_stays_on_dispatch_endpoint(tmp_path, monkeypatch):
    model = 'openai-compatible::fixture'
    before = {'OPENAI_COMPATIBLE_BASE_URL': 'http://127.0.0.1:18080/v1'}
    after = {'OPENAI_COMPATIBLE_BASE_URL': 'http://127.0.0.1:28080/v1'}
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    target = dispatch_target(model, before)
    monkeypatch.setattr(ce, '_openai_compatible_metadata_window',
        lambda model, base_url, *args, **kwargs:
            80000 if base_url == before['OPENAI_COMPATIBLE_BASE_URL'] else 200000)
    for base_url in (before['OPENAI_COMPATIBLE_BASE_URL'], after['OPENAI_COMPATIBLE_BASE_URL']):
        observed = ce.probe(tmp_path, provider='openai-compatible', model=model,
                            base_url=base_url, allow_fetch=True)
        assert observed.status == ce.STATUS_CONFIRMED
    monkeypatch.setattr(config, 'runtime_settings', lambda: after)
    monkeypatch.setattr(context_fit, 'bounded_prompt_tokens_for_payload', lambda *a, **k: 35000)
    result = bound_reply_allowance(target, {'messages': [{'role': 'user', 'content': 'intact'}], 'max_tokens': 65536})
    assert result['max_tokens'] == 35000


def test_helper_retains_explicit_openrouter_route_spelling(tmp_path, monkeypatch):
    model = 'openrouter::fixture'
    settings = {'OPENROUTER_API_KEY': 'fixture-key'}
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    monkeypatch.setattr(config, 'runtime_settings', lambda: settings)
    target = dispatch_target(model, settings)
    catalog_reads = []
    def catalog_window(native_model, *, allow_fetch=True):
        catalog_reads.append((native_model, allow_fetch))
        return 80000
    monkeypatch.setattr(LLMClient, 'openrouter_context_length', staticmethod(catalog_window))
    monkeypatch.setattr(LLMClient, '_CONTEXT_LENGTH_OBSERVED_AT', ce.utc_now_iso())
    monkeypatch.setattr(LLMClient, '_fetch_openrouter_capabilities', classmethod(lambda cls: None))
    observed = ce.probe(tmp_path, provider='openrouter', model=model, allow_fetch=True)
    assert observed.status == ce.STATUS_CONFIRMED
    assert observed.window_tokens == 80000
    assert catalog_reads == [('fixture', True)]
    monkeypatch.setattr(context_fit, 'bounded_prompt_tokens_for_payload', lambda *a, **k: 35000)
    result = bound_reply_allowance(target, {'messages': [{'role': 'user', 'content': 'intact'}], 'max_tokens': 65536})
    assert result['max_tokens'] == 35000


def test_openrouter_reply_maximum_is_bound_to_gateway_or_public_origin(tmp_path, monkeypatch):
    from ouroboros import openrouter_attribution as endpoint
    from ouroboros.provider_models import CONNECTIONS_KEY

    model = 'vendor/model'
    gateway = 'https://gateway.invalid/custom/v1/'
    public = endpoint.PUBLIC_OPENROUTER_BASE_URL
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', gateway.rstrip('/'))
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    settings = {'OPENROUTER_API_KEY': 'gateway-key', CONNECTIONS_KEY: [
        {'kind': 'openrouter', 'name': 'lab', 'api_key': 'public-key'}]}
    targets = [dispatch_target(route, settings) for route in (f'openrouter::{model}', f'openrouter@lab::{model}')]
    old_fp = ce.route_fingerprint(provider='openrouter', model=model, base_url='')
    public_observation = response_limits.record_metadata_limit(
        tmp_path, provider='openrouter', model=model, base_url=public, maximum=4000)
    gateway_observation = response_limits.record_metadata_limit(
        tmp_path, provider='openrouter', model=model, base_url=gateway, maximum=9000)
    assert public_observation.route_fp == old_fp != gateway_observation.route_fp
    payload = {'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 12000}
    assert [bound_reply_allowance(target, payload)['max_tokens'] for target in targets] == [9000, 4000]


def test_openrouter_gateway_ignores_public_window_and_failure_cache(tmp_path, monkeypatch):
    from ouroboros import openrouter_attribution as endpoint
    from ouroboros.llm_pricing import openrouter_endpoint_slug
    from ouroboros.provider_models import CONNECTIONS_KEY

    gateway = 'https://gateway.invalid/custom/v1'
    model = 'vendor/fixture'
    settings = {'OPENROUTER_API_KEY': 'fixture', CONNECTIONS_KEY: [
        {'kind': 'openrouter', 'name': 'lab', 'api_key': 'public-fixture'}]}
    ce.record_owner_ack(tmp_path, provider='openrouter', model=model, window_tokens=100000)
    response_limits.record_response_ack(tmp_path, provider='openrouter', model=model, max_output_tokens=4096)
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', gateway)
    calls = []

    def catalog(native_model, *, allow_fetch):
        calls.append(native_model)
        return 96000

    monkeypatch.setattr(LLMClient, 'openrouter_context_length', catalog)
    monkeypatch.setattr(LLMClient, '_CONTEXT_LENGTH_OBSERVED_AT', ce.utc_now_iso())
    monkeypatch.setattr(LLMClient, 'metadata_fetch_attempted_and_failed', lambda: True)
    monkeypatch.setattr(LLMClient, '_fetch_openrouter_capabilities', lambda: pytest.fail('unexpected refresh'))
    target = dispatch_target(model, settings)
    assert target['capability_route']['base_url'] == gateway + '/'
    assert not target['supports_generation_cost']
    assert openrouter_endpoint_slug(model) == ''
    probe = ce.probe(tmp_path, provider='openrouter', model=model, base_url=gateway, target=target)
    assert (probe.status, probe.window_tokens, probe.response_limit['max_output_tokens']) == (
        ce.STATUS_UNPROBEABLE, 0, 0)
    assert calls == []
    named = 'openrouter@lab::' + model
    target = dispatch_target(named, settings)
    assert target['capability_route']['base_url'] == ''
    assert target['supports_generation_cost']
    assert openrouter_endpoint_slug(named) == model
    probe = ce.probe(tmp_path, provider='openrouter', model=named, target=target)
    assert (probe.status, probe.window_tokens, probe.response_limit['max_output_tokens']) == (
        ce.STATUS_CONFIRMED, 96000, 4096)
    assert calls == [model]


def test_openrouter_legacy_response_ack_preserves_ceiling_until_each_route_is_confirmed(tmp_path, monkeypatch):
    from dataclasses import asdict
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import openrouter_attribution as endpoint
    from ouroboros.gateway import settings as gateway

    model = 'vendor/fixture'
    named = f'openrouter@lab::{model}'
    public = endpoint.PUBLIC_OPENROUTER_BASE_URL
    foreign = 'https://gateway.invalid/v1'
    settings = {'OPENROUTER_API_KEY': 'fixture', 'OUROBOROS_CONNECTIONS': [
        {'kind': 'openrouter', 'name': 'lab', 'api_key': 'public-fixture'}]}
    app = Starlette(routes=[Route('/api/owner/capability-ack', gateway.api_acknowledge_capability, methods=['POST'])])
    app.state.drive_root = tmp_path
    monkeypatch.setattr(gateway, '_owner_audit', lambda *_: None)
    monkeypatch.setattr(llm_routing, 'runtime_setting', lambda key, default='': settings.get(key, default))
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', public)
    fp = ce.route_fingerprint(provider='openrouter', model=model, base_url='')
    legacy = asdict(response_limits.ResponseLimit(3000, 'asserted', 'owner_ack', ce.utc_now_iso(), route_fp=fp))
    assert ce._save(tmp_path, {'response_acks': {fp: legacy}})

    builtin = f'openrouter::{model}'
    payload = {'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 12000}

    def limit(route):
        return response_limits.response_limit_for_target(dispatch_target(route, settings))

    def allowances():
        return tuple(bound_reply_allowance(dispatch_target(route, settings), payload)['max_tokens']
                     for route in (builtin, named))

    assert asdict(limit(builtin)) == legacy
    assert asdict(limit(named)) == legacy
    assert allowances() == (3000, 3000)
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', foreign)
    assert allowances() == (3000, 3000)
    gateway_fp = ce.route_fingerprint(provider='openrouter', model=model, base_url=foreign)
    assert gateway_fp != fp
    for route, route_fp in ((builtin, gateway_fp), (named, fp)):
        record = limit(route)
        assert (record.status, record.source, record.route_fp, record.observed_at) == (
            'reconfirmation_required', 'legacy_owner_ceiling', route_fp, '')
    unrelated = response_limits.resolve_response_limit(tmp_path, provider='openrouter', model=model,
                                                         base_url='https://other.invalid/v1')
    assert (unrelated.source, unrelated.ceiling(12000)) == ('none', 12000)
    response_limits.record_metadata_limit(tmp_path, provider='openrouter', model=model, base_url=public, maximum=2000)
    assert allowances() == (3000, 2000)  # only public observes this fresh catalog maximum

    with TestClient(app) as api:
        def ack(value, route=named, **extra):
            return api.post('/api/owner/capability-ack', json={
                'provider': 'openrouter', 'model': route, 'route_fp': fp if route == named else gateway_fp,
                'max_output_tokens': value, **extra})

        assert ack(4500, base_url=foreign).status_code == 400
        assert ack(0, builtin).status_code == 200
        assert (limit(builtin).source, allowances()) == ('none', (12000, 2000))
        assert ack(6200, builtin).status_code == 200
        assert allowances() == (6200, 2000)
        fresh = ack(4500, base_url=public)
        assert fresh.status_code == 200
        assert asdict(limit(named)) == fresh.json()['ack']
        assert allowances() == (6200, 4500)
        assert ack(0).status_code == 200
        assert allowances() == (6200, 2000)
        assert ack(0, builtin).status_code == 200
        assert allowances() == (12000, 2000)
        monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', public)
        assert allowances() == (2000, 2000)  # both use explicit public Auto
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', foreign)
    assert allowances() == (12000, 2000)  # Auto survives reselecting the same gateway
    assert ce._read(tmp_path)['response_acks'][fp] == legacy  # rollback can still read original bytes


def test_openrouter_settings_ack_uses_selected_endpoint_when_url_is_omitted(tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import openrouter_attribution as endpoint
    from ouroboros.gateway import settings as gateway

    public = endpoint.PUBLIC_OPENROUTER_BASE_URL
    foreign = 'https://gateway.invalid/v1'
    model = 'vendor/fixture'
    before = {'provider': 'openrouter', 'model': model}
    app = Starlette(routes=[Route('/api/owner/capability-ack', gateway.api_acknowledge_capability, methods=['POST'])])
    app.state.drive_root = tmp_path
    monkeypatch.setattr(gateway, '_owner_audit', lambda *_: None)
    monkeypatch.setattr(llm_routing, 'runtime_setting', lambda key, default='': default)
    with TestClient(app) as api:
        def ack(**body):
            return api.post('/api/owner/capability-ack', json={**before, **body})

        old_window = ack(window_tokens=60000).json()['ack']
        old_output = ack(max_output_tokens=3000).json()['ack']
        monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', foreign)
        assert ack(window_tokens=1000, route_fp=old_window['route_fp']).status_code == 400
        assert ack(max_output_tokens=1000, route_fp=old_output['route_fp']).status_code == 400
        new_window = ack(window_tokens=30000).json()['ack']
        new_output = ack(max_output_tokens=2000).json()['ack']
        assert new_window['route_fp'] != old_window['route_fp']
        assert new_output['route_fp'] != old_output['route_fp']
        assert ack(max_output_tokens=4000, base_url=public, route_fp=old_output['route_fp']).status_code == 200
        assert ack(model='openrouter@missing::fixture', max_output_tokens=9000).status_code == 400
    ev = ce.probe(tmp_path, **before, base_url=foreign, allow_fetch=False)
    assert (ev.window_tokens, ev.response_limit['max_output_tokens']) == (30000, 2000)
    assert any(ack['route_fp'] == old_window['route_fp'] and ack['window_tokens'] == 60000
               for ack in ce.list_owner_acks(tmp_path))
    assert response_limits.resolve_response_limit(tmp_path, **before, base_url=public).max_output_tokens == 4000


def test_reviewer_scope_stays_on_the_target_probed(tmp_path, monkeypatch):
    from ouroboros import context_window, model_slots, reviewer_window
    model = 'openai-compatible::fixture'
    before = {'OPENAI_COMPATIBLE_BASE_URL': 'http://127.0.0.1:18080/v1'}
    after = {'OPENAI_COMPATIBLE_BASE_URL': 'http://127.0.0.1:28080/v1'}
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(config, 'runtime_settings', lambda: before)
    monkeypatch.setattr(model_slots, 'model_role_option', lambda *a, **kw: 0)
    route = dict(provider='openai-compatible', model=model, base_url=before['OPENAI_COMPATIBLE_BASE_URL'],
                 options={}, use_local=False)
    scope = context_window.route_observation_scope(route, before)
    context_window.record_observation(tmp_path, scope, refused=80000)
    def probe(*args, **kwargs):
        before.update(after)
        return ce.CapabilityEvidence(200000, 'confirmed', ce.SOURCE_PROVIDER_METADATA,
            ce.route_fingerprint(provider=route['provider'], model=model, base_url=route['base_url']),
            model, route['provider'], ts=ce.utc_now_iso())
    monkeypatch.setattr(ce, 'probe', probe)
    result = reviewer_window.resolve_reviewer_window(model, use_local=False)
    assert result.window_record.route_fp == scope
    assert result.sizing_window() == 80000


@pytest.mark.parametrize('model,endpoint,capability_endpoint', [
    ('openai-compatible@lab::fixture', 'http://127.0.0.1:18080/v1', 'http://127.0.0.1:18080/v1'),
    ('openrouter::fixture', 'https://openrouter.ai/api/v1', ''),
    ('openrouter@lab::fixture', 'https://openrouter.ai/api/v1', ''),
    ('openai::fixture', 'https://api.openai.com/v1', 'http://127.0.0.1:18080/v1'),
    ('minimax@lab::fixture', 'https://api.minimaxi.com/v1', 'https://api.minimaxi.com/v1'),
])
def test_helper_uses_one_resolved_identity_without_any_settings_reread(
        tmp_path, monkeypatch, model, endpoint, capability_endpoint):
    from ouroboros import llm_route_options, llm_routing, response_limits
    from ouroboros.provider_models import CONNECTIONS_KEY
    rows = [dict(kind='openai-compatible', name='lab', base_url='http://127.0.0.1:18080/v1'),
            dict(kind='openrouter', name='lab', api_key='fixture'),
            dict(kind='minimax', name='lab', api_key='fixture', region='cn_zh')]
    settings = {'OPENROUTER_API_KEY': 'fixture', 'OPENAI_API_KEY': 'fixture',
                'OPENAI_BASE_URL': 'http://127.0.0.1:18080/v1', CONNECTIONS_KEY: rows}
    target = dispatch_target(model, settings)
    expected = dict(provider=target['provider'], model=model, base_url=capability_endpoint,
                    dispatch_base_url=endpoint)
    assert target['capability_route'] == expected
    assert target['base_url'] == target['capability_route']['dispatch_base_url']
    ce.record_owner_ack(tmp_path, provider=target['provider'], model=model,
                        base_url=capability_endpoint, window_tokens=80000)
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    monkeypatch.setattr(context_fit, 'bounded_prompt_tokens_for_payload', lambda *a, **kw: 35000)
    settings['OPENAI_BASE_URL'] = 'http://127.0.0.1:28080/v1'
    rows[0]['base_url'] = 'http://127.0.0.1:28080/v1'
    rows[2]['region'] = 'global_en'
    def forbidden(*args, **kwargs):
        pytest.fail('a resolved capability lookup must not resolve its route or read Settings again')
    monkeypatch.setattr(config, 'runtime_settings', forbidden)
    monkeypatch.setattr(llm_routing, 'runtime_setting', forbidden)
    monkeypatch.setattr(llm_route_options, 'runtime_setting', forbidden)
    monkeypatch.setattr(response_limits, 'dispatch_target', forbidden)
    assert target['capability_route'] == expected
    assert bound_reply_allowance(target, {'messages': [{'role': 'user', 'content': 'intact'}],
                                         'max_tokens': 65536})['max_tokens'] == 35000


def test_reviewer_reply_reserve_keeps_the_window_endpoint(tmp_path, monkeypatch):
    from ouroboros import model_slots, provider_models, response_limits, reviewer_window
    model = 'openai-compatible::fixture'
    settings = {'OPENAI_COMPATIBLE_BASE_URL': 'http://127.0.0.1:18080/v1'}
    before = settings['OPENAI_COMPATIBLE_BASE_URL']
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    monkeypatch.setattr(config, 'runtime_settings', lambda: settings)
    monkeypatch.setattr(model_slots, 'model_role_option', lambda *a, **kw: 0)
    ce.record_owner_ack(tmp_path, provider='openai-compatible', model=model, base_url=before, window_tokens=80000)
    response_limits.record_response_ack(tmp_path, provider='openai-compatible', model=model,
                                        base_url=before, max_output_tokens=12000)
    window = reviewer_window.resolve_reviewer_window(model, use_local=False, allow_fetch=False).sizing_window()
    settings['OPENAI_COMPATIBLE_BASE_URL'] = 'http://127.0.0.1:28080/v1'
    # The old endpoint's response cap must survive both a changed route and stale short-name fields.
    monkeypatch.setattr(response_limits, 'dispatch_target', lambda *a, **kw: dispatch_target(model, settings))
    monkeypatch.setattr(provider_models, 'review_model_uses_local', lambda *_: pytest.fail('resolved lane must stay bound'))
    reserve, _ = reviewer_window.window_scaled_reserves(window, output_reserve=65536,
        tokenizer_margin=10000, model_id=model, binding={'use_local': None})
    assert reserve == 12000


def test_main_probe_does_not_resolve_again_after_metadata_returns(tmp_path, monkeypatch):
    from ouroboros import llm_route_options, llm_routing, model_slots, response_limits, server_runtime
    model = 'openai-compatible::fixture'
    settings = {'OPENAI_COMPATIBLE_BASE_URL': 'http://127.0.0.1:18080/v1'}
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(config, 'runtime_settings', lambda: settings)
    monkeypatch.setattr(server_runtime, 'apply_runtime_provider_defaults', lambda value: (value, False, []))
    monkeypatch.setattr(model_slots, 'model_role_option', lambda *a, **kw: 0)
    response_limits.record_response_ack(tmp_path, provider='openai-compatible', model=model,
        base_url=settings['OPENAI_COMPATIBLE_BASE_URL'], max_output_tokens=12000)
    def forbidden(*args, **kwargs):
        pytest.fail('metadata/output facts must use the same already resolved target')
    def metadata(*args, **kwargs):
        settings['OPENAI_COMPATIBLE_BASE_URL'] = 'http://127.0.0.1:28080/v1'
        monkeypatch.setattr(llm_routing, 'runtime_setting', forbidden)
        monkeypatch.setattr(llm_route_options, 'runtime_setting', forbidden)
        return 80000
    monkeypatch.setattr(ce, '_openai_compatible_metadata_window', metadata)
    route, evidence = context_fit.resolve_context_fit_route({'model': model}, allow_fetch=True)
    assert route['base_url'] == 'http://127.0.0.1:18080/v1'
    assert evidence.response_limit['max_output_tokens'] == 12000


@pytest.mark.parametrize('model,settings,fields', [
    # A compatible dispatch also reads its key's consent for a private server that names no program, and how long an
    # Ollama there keeps the model loaded.
    ('openai-compatible::fixture', {'OPENAI_BASE_URL': 'http://127.0.0.1:18080/v1', 'OPENAI_API_KEY': 'fixture'},
        {'OPENAI_COMPATIBLE_BASE_URL', 'OPENAI_BASE_URL', 'OPENAI_API_KEY', 'OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED',
         'OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE'}),
    ('openai-compatible::fixture', {'OPENAI_COMPATIBLE_BASE_URL': 'http://127.0.0.1:18080/v1', 'OPENAI_COMPATIBLE_API_KEY': 'fixture'},
        {'OPENAI_COMPATIBLE_BASE_URL', 'OPENAI_COMPATIBLE_API_KEY', 'OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED',
         'OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE'}),
    # Direct OpenAI dispatch reads its key and its connection's API (``OPENAI_API_SURFACE``: Chat or Responses body).
    ('openai::fixture', {'OPENAI_BASE_URL': 'http://127.0.0.1:18080/v1',
        'OPENAI_API_KEY': 'fixture'}, {'OPENAI_API_KEY', 'OPENAI_API_SURFACE'}),
])
def test_target_snapshot_preserves_the_dispatch_read_observer(model, settings, fields):
    from ouroboros.deployment_policy import _Reads
    from ouroboros.provider_models import CONNECTIONS_KEY

    observed = _Reads(settings)
    target = dispatch_target(model, observed)
    assert observed.names == fields | {CONNECTIONS_KEY}
    original_endpoint = target['capability_route']['dispatch_base_url']
    observed.update({key: 'changed' for key in settings})
    assert target['api_key'] == 'fixture'
    assert target['capability_route']['dispatch_base_url'] == original_endpoint
    if model == 'openai::fixture':
        assert target['capability_route']['base_url'] == settings['OPENAI_BASE_URL']


def test_checker_digest_ignores_metadata_but_binds_dispatch_credentials():
    from types import SimpleNamespace
    from ouroboros.deployment_policy import _checker_targets

    policy = SimpleNamespace(checker=SimpleNamespace(routes=lambda: [('openai::fixture', False, '')]))
    settings = {'OPENAI_API_KEY': 'fixture', 'OPENAI_BASE_URL': 'http://127.0.0.1:18080/v1'}
    before = _checker_targets(policy, ({}, settings))
    changed_metadata = {**settings, 'OPENAI_BASE_URL': 'http://127.0.0.1:28080/v1'}
    assert _checker_targets(policy, ({}, changed_metadata)) == before
    changed_credential = {**settings, 'OPENAI_API_KEY': 'different-fixture'}
    assert _checker_targets(policy, ({}, changed_credential)) != before


_CARRIER_ENDPOINT = 'http://127.0.0.1:19876/carrier-only-sentinel'

def test_claudexor_wire_projects_only_transport_fields(monkeypatch):
    from ouroboros import llm_claudexor
    target = llm_routing.resolve_target('claudexor::codex=fixture', {})
    monkeypatch.setattr(llm_claudexor, 'send_account', lambda *a, **kw: ({}, None))
    messages = [{'role': 'user', 'content': 'complete input'}]
    before = llm_claudexor._request(target, messages, None, {})
    target['capability_route']['dispatch_base_url'] = _CARRIER_ENDPOINT
    after = llm_claudexor._request(target, messages, None, {})
    assert after == before
    assert after['messages'] == messages
    assert after['model'] == 'fixture'
    assert 'capability_route' not in json.dumps(after)
    assert _CARRIER_ENDPOINT not in json.dumps(after)


@pytest.mark.parametrize('mutation', ['carrier', 'settings'])
def test_transport_scopes_and_client_caches_ignore_metadata_changes(monkeypatch, mutation):
    from ouroboros import model_concurrency, net_transport, openrouter_cost, vision_routing
    from ouroboros.request_wire_contract import build_request_wire_profile

    settings = {'OPENAI_API_KEY': 'fixture-key', 'OPENAI_BASE_URL': 'http://127.0.0.1:18080/v1'}
    monkeypatch.setattr(config, 'runtime_settings', lambda: settings)
    target = llm_routing.resolve_target('openai::fixture', settings)
    client = LLMClient()
    monkeypatch.setattr(llm_routing, '_remote_http_client', lambda *a, **kw: (None, {}))
    monkeypatch.setattr(net_transport, 'new_openai_client', lambda *a, **kw: object())
    monkeypatch.setattr(net_transport, 'extra_ca_bundle', lambda: '')

    def identities(target):
        payload = {'model': target['resolved_model'], 'messages': [{'role': 'user', 'content': 'input'}]}
        return (
            model_concurrency._route_digest('openai::fixture', False, target),
            build_request_wire_profile(target, payload, api_surface='chat.completions').fingerprint,
            vision_routing.image_route_scope(target),
            openrouter_cost.binding_for_target({**target, 'provider': 'openrouter'}),
            client._get_remote_client(target), client._get_async_remote_client(target),
        )

    before = identities(target)
    if mutation == 'carrier':
        target['capability_route']['dispatch_base_url'] = _CARRIER_ENDPOINT
    else:
        settings.update(OPENAI_BASE_URL=_CARRIER_ENDPOINT, OPENAI_API_KEY='different-fixture-key')
    assert identities(target) == before
    actual_route_change = {**target, 'base_url': 'http://127.0.0.1:28080/v1'}
    assert all(a != b for a, b in zip(identities(actual_route_change), before))


@pytest.mark.parametrize('mutation', ['carrier', 'settings', 'model'])
def test_route_question_reuses_answer_unless_its_executable_route_changes(monkeypatch, mutation):
    from ouroboros import server_runtime
    settings = {'OPENAI_BASE_URL': 'http://127.0.0.1:18080/v1'}
    monkeypatch.setattr(config, 'runtime_settings', lambda: settings)
    monkeypatch.setattr(server_runtime, 'apply_runtime_provider_defaults', lambda values: (values, False, []))
    dispatch = response_limits.dispatch_target
    metadata = {'endpoint': ''}

    def with_metadata(*args, **kwargs):
        target = dispatch(*args, **kwargs)
        if metadata['endpoint']:
            target['capability_route']['dispatch_base_url'] = metadata['endpoint']
        return target

    monkeypatch.setattr(response_limits, 'dispatch_target', with_metadata)
    calls = []

    def resolver(task, *, allow_fetch):
        calls.append(copy.deepcopy(task))
        return context_fit._context_route(task)[0], object()

    task = {'model': 'claudexor::codex=fixture', 'use_local_model': False}
    question = context_fit.RouteQuestion(task, resolver)
    assert question.asked.wait(5)
    assert len(calls) == 1
    if mutation == 'carrier':
        metadata['endpoint'] = _CARRIER_ENDPOINT
    elif mutation == 'settings':
        settings.update(OPENAI_BASE_URL=_CARRIER_ENDPOINT, OPENAI_API_KEY='unrelated-fixture-key')
    else:
        task['model'] = 'claudexor::codex=other-fixture'
    question(task, allow_fetch=True)
    assert len(calls) == (2 if mutation == 'model' else 1)
    assert question.early == (mutation != 'model')
    assert '_resolved_target' not in json.loads(context_fit._route_key(task))


def test_native_reviewer_inspection_and_episode_facts_exclude_capability_carrier(monkeypatch):
    from types import SimpleNamespace
    from ouroboros import reviewer_window
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.density_identity import target_scope

    target = llm_routing.resolve_target('openai::fixture', {'OPENAI_API_KEY': 'fixture-key'})
    tokenizer = target_scope(target)
    assert tokenizer
    carrier = {**target['capability_route'], 'dispatch_base_url': _CARRIER_ENDPOINT}
    window = reviewer_window.ReviewerWindow(
        window_tokens=80000, status='confirmed', model='openai::fixture',
        capability_route=carrier, density_scope=tokenizer)
    monkeypatch.setattr(reviewer_window, 'resolve_reviewer_window', lambda *a, **kw: window)
    executor = object.__new__(NativeToolRoundReviewExecutor)
    executor.assignment = SimpleNamespace(
        slot=SimpleNamespace(model='openai::fixture', use_local=False, slot_id='fixture',
                             session_profile='', max_tokens=65536),
        request=SimpleNamespace(max_tokens=65536))
    executor._inspection_ctx = SimpleNamespace()
    executor._previous_request = {}
    executor._images = SimpleNamespace(facts={})
    executor._refresh_window()
    facts = executor._context_facts([{'role': 'user', 'content': 'intact'}], [])
    assert facts['window'] == {
        'window_tokens': 80000, 'status': 'confirmed', 'stale': False, 'observed_at': '',
        'model': 'openai::fixture', 'asserted_window_tokens': None,
        'model_route': {}, 'window_record': None,
    }
    serialized = json.dumps(facts)
    assert all(value not in serialized for value in ('capability_route', _CARRIER_ENDPOINT, tokenizer))
    sized = window.sizing_window()
    assert (sized.capability_route, sized.density_scope) == (carrier, tokenizer)


def _split_openrouter(tmp_path, monkeypatch, *, builtin):
    from ouroboros import openrouter_attribution as endpoint

    settings = {'OPENROUTER_API_KEY': 'fixture', 'OUROBOROS_CONNECTIONS': [
        {'kind': 'openrouter', 'name': 'lab', 'api_key': 'public-fixture'}]}
    monkeypatch.setattr(llm_routing, 'runtime_setting', lambda key, default='': settings.get(key, default))
    monkeypatch.setattr(ce, 'canonical_evidence_root', lambda: tmp_path)
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', builtin)
    return settings


def _preview(tmp_path, model, settings):
    return response_limits.response_limit_preview(
        tmp_path, {'provider': 'openrouter', 'model': model, 'base_url': '', 'use_local': False},
        settings=settings, window=0)


@pytest.mark.parametrize('installation', ['stock', 'split'])
def test_saved_ceiling_is_said_apart_from_a_smaller_effective_maximum(tmp_path, monkeypatch, installation):
    """A kept owner number never hides behind fresh smaller metadata, nor lapses with it."""
    from dataclasses import asdict
    from ouroboros import openrouter_attribution as endpoint

    model = 'vendor/fixture'
    public = endpoint.PUBLIC_OPENROUTER_BASE_URL
    settings = _split_openrouter(tmp_path, monkeypatch,
                                 builtin=public if installation == 'stock' else 'https://gateway.invalid/v1')
    fp = ce.route_fingerprint(provider='openrouter', model=model, base_url='')
    old = asdict(response_limits.ResponseLimit(3000, 'asserted', 'owner_ack', ce.utc_now_iso(), route_fp=fp))
    assert ce._save(tmp_path, {'response_acks': {fp: old}})
    response_limits.record_metadata_limit(tmp_path, provider='openrouter', model=model, base_url=public, maximum=2000)
    route = 'openrouter::' + model if installation == 'stock' else 'openrouter@lab::' + model
    preview = _preview(tmp_path, route, settings)
    ceiling, effective = preview['response_ceiling'], preview['response_limit']
    if installation == 'stock':
        # The stock key is this route's own acknowledgement: the owner's number governs as before.
        assert (ceiling['source'], ceiling['max_output_tokens']) == ('owner_ack', 3000)
        assert (effective['source'], effective['max_output_tokens']) == ('owner_ack', 3000)
        return
    assert (ceiling['source'], ceiling['max_output_tokens'], ceiling['route_fp']) == (
        'legacy_owner_ceiling', 3000, effective['route_fp'])
    assert (effective['source'], effective['max_output_tokens']) == ('provider_metadata', 2000)
    data = ce._read(tmp_path)
    data['response_limits'][fp]['observed_at'] = '2000-01-01T00:00:00+00:00'
    assert ce._save(tmp_path, data)
    lapsed = _preview(tmp_path, route, settings)
    assert (lapsed['response_limit']['source'], lapsed['response_limit']['max_output_tokens']) == (
        'legacy_owner_ceiling', 3000), 'the owner ceiling governs once metadata expires'
    assert lapsed['response_ceiling']['max_output_tokens'] == 3000
    assert ce._read(tmp_path)['response_acks'][fp] == old


def test_openrouter_gateway_identity_keeps_path_case_other_providers_keep_their_keys():
    upper, lower = 'https://GW.example/TeamA/v1/', 'https://gw.example/teama/v1'
    fp = ce.route_fingerprint
    assert fp(provider='openrouter', model='m', base_url=upper) == fp(
        provider='openrouter', model='m', base_url='https://gw.example/TeamA/v1')
    assert fp(provider='openrouter', model='m', base_url=upper) != fp(provider='openrouter', model='m', base_url=lower)
    assert fp(provider='openrouter', model='m', base_url=upper) != fp(
        provider='openrouter', model='m', base_url=upper + '/')
    for invalid in ('not-a-url', 'https://openrouter.ai/api/v1?token=fixture', 'https://fixture@openrouter.ai/api/v1'):
        assert fp(provider='openrouter', model='m', base_url=invalid) != fp(provider='openrouter', model='m')
    # Every other provider's shipped key is unchanged: the whole endpoint folds to lower case.
    for provider in ('openai-compatible', 'openai', 'minimax'):
        assert fp(provider=provider, model='m', base_url=upper) == fp(provider=provider, model='m', base_url=lower)


@pytest.mark.parametrize('saved,read', [('/a/v1', '/A/v1'), ('/A/v1', '/a/v1')])
def test_a_fresh_gateway_ack_is_neither_kept_nor_inherited_across_path_case(tmp_path, monkeypatch, saved, read):
    from ouroboros import openrouter_attribution as endpoint

    model = 'vendor/fixture'
    host = 'https://gw.example'
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', host + saved)  # no prior shared or public ack
    response_limits.record_response_ack(tmp_path, provider='openrouter', model=model, max_output_tokens=3000)
    own = response_limits.resolve_response_limit(tmp_path, provider='openrouter', model=model, base_url=host + saved)
    assert (own.source, own.max_output_tokens) == ('owner_ack', 3000)
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', host + read)
    other = response_limits.resolve_response_limit(tmp_path, provider='openrouter', model=model, base_url=host + read)
    assert (other.source, other.ceiling(12000)) == ('none', 12000)
    assert response_limits.saved_response_ceiling(tmp_path, provider='openrouter', model=model,
                                                  base_url=host + read)['source'] == 'none'


def _shipped_window_ack(model, base_url, *, headers=(), options=()):
    # 523b4a6c's route_fingerprint lowers the FULL old URL; record_owner_ack retains its spelling.
    route = dict(provider='openrouter', model=model, base_url=base_url, headers=list(headers), options=list(options))
    key = json.dumps({**route, 'base_url': base_url.strip().rstrip('/').lower()}, sort_keys=True, default=str)
    return dict(route_fp=hashlib.sha256(key.encode()).hexdigest()[:24], window_tokens=200000,
                owner='owner', ts='2026-11-25T00:00:00+00:00', note='', route=route)


@pytest.mark.parametrize('url', ('https://GW.example/TeamA/v1/', 'https://GW.example:443/TeamA/v1/'))
def test_window_confirmation_keeps_the_exact_shipped_route(tmp_path, monkeypatch, url):
    from ouroboros import openrouter_attribution as endpoint

    model = 'openrouter::m'
    upper, lower = 'https://gw.example/TeamA/v1', 'https://gw.example/teama/v1'
    headers, options = {'X-Route': 'fixture'}, {'tenant': 'alpha'}
    ack = _shipped_window_ack(model, url, headers=[['x-route', 'fixture']], options=[['tenant', 'alpha']])
    assert ce._save(tmp_path, {'owner_acks': {ack['route_fp']: ack}})
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', url)
    target = dispatch_target(model, {'OPENROUTER_API_KEY': 'fixture'})
    resolved = target['capability_route']['base_url']
    assert resolved == upper + '/'

    def window(base_url, hdr=headers, opt=options):
        return ce.probe(tmp_path, provider='openrouter', model=model, base_url=base_url,
                        headers=hdr, options=opt, allow_fetch=False)

    assert (window(resolved).window_tokens, window(resolved).source) == (200000, ce.SOURCE_OWNER_ACK)
    for unrelated in (lower, resolved + '/', 'https://gw.example:444/TeamA/v1'):
        assert window(unrelated).source != ce.SOURCE_OWNER_ACK
    assert window(resolved, {}, options).source != ce.SOURCE_OWNER_ACK
    assert window(resolved, headers, {}).source != ce.SOURCE_OWNER_ACK
    ce.record_owner_ack(tmp_path, provider='openrouter', model=model, base_url=lower, window_tokens=90000,
                        headers=headers, options=options)
    assert window(lower).window_tokens == 90000
    assert window(resolved).window_tokens == 200000
    assert ce._read(tmp_path)['owner_acks'][ack['route_fp']] == ack
    # Another provider's confirmation keeps its shipped case-folded reading.
    ce.record_owner_ack(tmp_path, provider='openai-compatible', model='m', base_url=upper, window_tokens=70000)
    assert ce.probe(tmp_path, provider='openai-compatible', model='m', base_url=lower,
                    allow_fetch=False).window_tokens == 70000


def test_explicit_public_window_ack_reaches_the_reader_and_gateway_keeps_path_case(tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import openrouter_attribution as endpoint
    from ouroboros.gateway import settings as gateway

    model = 'vendor/fixture'
    app = Starlette(routes=[Route('/api/owner/capability-ack', gateway.api_acknowledge_capability, methods=['POST'])])
    app.state.drive_root = tmp_path
    monkeypatch.setattr(gateway, '_owner_audit', lambda *_: None)
    monkeypatch.setattr(llm_routing, 'runtime_setting', lambda key, default='': default)
    with TestClient(app) as api:
        def ack(**body):
            return api.post('/api/owner/capability-ack', json={'provider': 'openrouter', 'model': model, **body})

        explicit = ack(window_tokens=60000, base_url=endpoint.PUBLIC_OPENROUTER_BASE_URL + '/').json()['ack']
        omitted_fp = ce.route_fingerprint(provider='openrouter', model=model, base_url='')
        assert explicit['route_fp'] == omitted_fp
        assert ce.probe(tmp_path, provider='openrouter', model=model, base_url='',
                        allow_fetch=False).window_tokens == 60000
        gateway_url = 'https://gw.example/TeamA/v1'
        written = ack(window_tokens=30000, base_url=gateway_url).json()['ack']
        assert written['route']['base_url'] == gateway_url + '/'
        assert written['route_fp'] == ce.route_fingerprint(provider='openrouter', model=model, base_url=gateway_url)
        assert ce.probe(tmp_path, provider='openrouter', model=model, base_url='https://gw.example/teama/v1',
                        allow_fetch=False).source != ce.SOURCE_OWNER_ACK


def test_window_clear_keeps_a_legacy_record_for_a_different_namespace(tmp_path, monkeypatch):
    import typing
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import openrouter_attribution as endpoint
    from ouroboros.gateway import model_route_contracts as contracts
    from ouroboros.gateway import settings as gateway

    provider, model = 'openrouter', 'vendor/fixture'
    upper, lower = 'https://gw.example:443/TeamA/v1/', 'https://gw.example/teama/v1'
    fp = ce.route_fingerprint(provider=provider, model=model, base_url=lower)
    old = _shipped_window_ack(model, upper)
    collision = _shipped_window_ack(model, 'https://gw.example/TeamA/v1')
    assert collision['route_fp'] == fp
    assert ce._save(tmp_path, {'owner_acks': {old['route_fp']: old, fp: collision}})
    before = ce._store_path(tmp_path).read_bytes()
    app = Starlette(routes=[Route('/api/owner/capability-ack', gateway.api_acknowledge_capability, methods=['POST'])])
    app.state.drive_root = tmp_path
    monkeypatch.setattr(gateway, '_owner_audit', lambda *_: None)
    settings = _split_openrouter(tmp_path, monkeypatch, builtin=upper)
    with TestClient(app) as api:
        def post(url, route_fp=fp, window_tokens=0):
            return api.post('/api/owner/capability-ack', json=dict(provider=provider, model=model,
                            window_tokens=window_tokens, base_url=url, route_fp=route_fp))

        projection = _preview(tmp_path, model, settings)
        assert projection['window_ack'] is True
        assert projection['window_route']['base_url'] == 'https://gw.example/TeamA/v1/'
        different_clear = post(lower + '/').json()
        assert set(different_clear) == set(typing.get_type_hints(contracts.ContextWindowAckResponse))
        assert set(different_clear['ack']) == set(typing.get_type_hints(contracts.ContextWindowClear))
        assert different_clear['ack']['removed'] is False
        assert post('https://gw.example/teama/v1//').status_code == 400
        assert post('https://openrouter.ai/api/v1?q=synthetic').status_code == 400
        assert ce._store_path(tmp_path).read_bytes() == before
        assert post(lower, window_tokens=90000).status_code == 200
        assert post(lower).json()['ack']['removed'] is True
        assert ce._load(tmp_path)['owner_acks'] == {old['route_fp']: old, fp: collision}
        current_bytes = ce._store_path(tmp_path).read_bytes()
        monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', lower)
        moved = post('', projection['window_route']['route_fp'])
        assert moved.status_code == 400 and 'refresh' in moved.json()['error']
        assert ce._store_path(tmp_path).read_bytes() == current_bytes
        assert post(upper, projection['window_route']['route_fp']).json()['ack']['removed'] is True
        assert ce.list_owner_acks(tmp_path) == []


def test_disabled_openrouter_preview_names_the_real_refusal(tmp_path, monkeypatch):
    settings = _split_openrouter(tmp_path, monkeypatch, builtin='https://openrouter.ai/api/v1')
    settings['OUROBOROS_CONNECTIONS'][0]['enabled'] = False
    with pytest.raises(ValueError, match='connection is disabled; refresh'):
        _preview(tmp_path, 'openrouter@lab::vendor/fixture', settings)


def test_output_ack_pin_rechecks_current_connection_before_mutating(tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway import settings as gateway
    from ouroboros import openrouter_attribution as endpoint

    model = 'openrouter::vendor/fixture'
    a, b = 'https://gw.example/TeamA/v1', 'https://gw.example/teama/v1'
    _split_openrouter(tmp_path, monkeypatch, builtin=a)
    old = response_limits.record_response_ack(tmp_path, provider='openrouter', model=model, max_output_tokens=3000)
    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', b)
    new = response_limits.record_response_ack(tmp_path, provider='openrouter', model=model, max_output_tokens=7000)
    before = ce._store_path(tmp_path).read_bytes()
    app = Starlette(routes=[Route('/api/owner/capability-ack', gateway.api_acknowledge_capability, methods=['POST'])])
    app.state.drive_root = tmp_path
    monkeypatch.setattr(gateway, '_owner_audit', lambda *_: None)
    with TestClient(app) as api:
        def submit(route_fp, **extra):
            return api.post('/api/owner/capability-ack', json=dict(provider='openrouter', model=model,
                            route_fp=route_fp, max_output_tokens=0, **extra))

        assert submit(old['route_fp']).status_code == 400
        assert submit(new['route_fp'], base_url='https://gw.example/teama/v1?fixture=secret').status_code == 400
        assert ce._store_path(tmp_path).read_bytes() == before
        assert submit(new['route_fp']).json()['ack']['max_output_tokens'] == 0
        assert ce._read(tmp_path)['response_acks'][old['route_fp']] == old


@pytest.mark.parametrize('builtin', ['public', 'gateway'])
def test_reviewer_id_warning_judges_only_routes_the_public_catalog_speaks_for(monkeypatch, builtin):
    from ouroboros import openrouter_attribution as endpoint
    from ouroboros.gateway import settings as gateway

    monkeypatch.setattr(endpoint, 'OPENROUTER_BASE_URL', endpoint.PUBLIC_OPENROUTER_BASE_URL if builtin == 'public'
                        else 'https://gateway.invalid/v1')
    reads = []
    monkeypatch.setattr(LLMClient, 'openrouter_context_length', lambda native, allow_fetch=True: reads.append(native) or 0)
    monkeypatch.setattr(LLMClient, '_CAPABILITIES_FETCH_OK', True, raising=False)
    monkeypatch.setattr(LLMClient, '_CONTEXT_LENGTH_CACHE', {'vendor/listed': 1}, raising=False)
    ids = ['openrouter::vendor/gateway-only', 'vendor/also-gateway-only', 'openrouter@lab::vendor/typo',
           'openrouter@lab::vendor/listed']
    unknown = gateway._unrecognised_review_models(ids)
    if builtin == 'public':
        assert unknown == ids[:3]
    else:
        assert unknown == ['openrouter@lab::vendor/typo']
    assert gateway._unrecognised_review_models(ids[:2]) == ([] if builtin == 'gateway' else ids[:2])
    if builtin == 'gateway':
        assert reads == ['vendor/typo'], 'no public catalog read for gateway-only ids'
