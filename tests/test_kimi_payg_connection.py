"""Kimi Open Platform must not borrow a membership key, ID, or wire policy."""
import asyncio
import json

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route

from ouroboros.gateway import models as provider_api
from ouroboros.reasoning_artifacts import ECHO_OWNER_KEY
from ouroboros.kimi_payg import BASE_URL, PROFILE
from ouroboros.llm_routing import resolve_target
from ouroboros.secret_masking import mask_settings_secret
from tests._kimi_code_fixtures import BODY, ROW, ROUTE, TOOLS, Stub, chat, settings, stub as stub_fixture

stub = stub_fixture

MODEL = "kimi-k3.1-pro"
PAYG = {"kind": "openai-compatible", "name": "metered", "profile": PROFILE,
        "api_key": "fixture-open-platform-key", "base_url": BASE_URL}
PAYG_ROUTE = f"openai-compatible@{PAYG['name']}::{MODEL}"
GENERIC = {key: value for key, value in {**PAYG, "name": "plain"}.items() if key != "profile"}


@pytest.fixture
def both(stub, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([ROW, PAYG, GENERIC]))
    return stub


@pytest.mark.parametrize("asked,sent", [("none", "low"), ("minimal", "low"), ("low", "low"), ("medium", "high"),
                                         ("high", "high"), ("xhigh", "max"), ("max", "max"), ("ultra", "max"),
                                         ("bad-tier", "max")])
def test_payg_k3_wire(both, asked, sent, monkeypatch):
    from ouroboros import llm_attempt

    captured = []
    original = llm_attempt.effort_request_facts

    def observe(target, payload):
        captured.append(original(target, payload))
        return captured[-1]

    monkeypatch.setattr(llm_attempt, 'effort_request_facts', observe)
    server, _ = both
    server.body = {**BODY, "model": MODEL}
    _, usage = chat(route=PAYG_ROUTE, reasoning_effort=asked, default_temperature=.25)
    [(request, body)] = server.requests
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert request.headers.get_list("authorization") == [f"Bearer {PAYG['api_key']}"]
    assert not {"x-ambient", "openai-organization"} & set(request.headers)
    assert (body["model"], body["reasoning_effort"], body["max_completion_tokens"]) == (MODEL, sent, 128)
    assert not {"temperature", "max_tokens", "thinking"} & body.keys()
    assert ("reasoning_effort_clamped" in usage) == (asked != sent)
    assert captured[-1]['requested'] == ('unknown' if asked == 'bad-tier' else asked)
    assert captured[-1]['sent'] == {'reasoning_effort': sent}


def test_two_targets_and_generic_row_keep_their_own_binding():
    doc = settings(rows=[ROW, PAYG, GENERIC])
    for route, row in ((ROUTE, ROW), (PAYG_ROUTE, PAYG), (f"openai-compatible@plain::{MODEL}", GENERIC)):
        target = resolve_target(route, doc)
        assert [target.get(key) for key in ("base_url", "api_key", "profile")] == [row.get(key) for key in (
            "base_url", "api_key", "profile")]
        assert target.get("requires_reasoning_echo", False) is (row != GENERIC)


@pytest.mark.parametrize("route", [PAYG_ROUTE, ROUTE])
def test_refused_effort_is_not_retried_without_it(both, route):
    server, _ = both
    server.error = (400, "Unknown field reasoning_effort")
    with pytest.raises(Exception, match="Unknown field reasoning_effort"):
        chat(route=route, reasoning_effort="low")
    assert [body["reasoning_effort"] for req, body in server.requests if req.method == "POST"] == ["low"]


@pytest.mark.parametrize("route,model", [(PAYG_ROUTE, "kimi-k2.7-code"), (ROUTE, "kimi-for-coding-highspeed")])
def test_fixed_effort_models_get_no_effort_carrier(both, route, model):
    server, _ = both
    server.body = {**BODY, "model": model}
    _, usage = chat(route=f"{route.split('::')[0]}::{model}", reasoning_effort="max", default_temperature=.5)
    assert usage['reasoning_effort_clamped']['applied'] == 'fixed'
    [(_, body)] = server.requests
    assert ('temperature' in body) is (route == ROUTE)  # no Highspeed inference from the Open Platform's K2.7
    assert "reasoning_effort" not in body and "thinking" not in body


def test_payg_probe_uses_its_chosen_model_and_limits(both):
    server, _ = both
    server.body = {**BODY, "model": MODEL}
    rejected = provider_api._run_provider_test_with_settings("openai-compatible", settings(rows=[ROW, PAYG]), PAYG["name"])
    assert not rejected["ok"] and "Kimi Open Platform" in rejected["error"] and not server.requests
    doc = settings(rows=[ROW, PAYG], OUROBOROS_MAIN_CHAT_MODEL=PAYG_ROUTE)
    assert provider_api._run_provider_test_with_settings("openai-compatible", doc, PAYG["name"])["ok"]
    [(request, body)] = server.requests
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert body["model"] == MODEL and body["max_completion_tokens"] == 512 and body["reasoning_effort"] == "low"
    assert "max_tokens" not in body


def test_saved_payg_catalog_and_moved_key_are_bound(both, monkeypatch):
    server, async_client = both
    server.catalog = {"id": MODEL, "context_length": 1048576}
    monkeypatch.setattr(provider_api, "skill_settings", lambda *_: settings(rows=[ROW, PAYG]))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: async_client(transport=httpx.MockTransport(server), **kw))
    path = "/api/openai-compatible/models"
    app = Starlette(routes=[Route(path, provider_api.api_openai_compatible_models, methods=["POST"])])
    mask = mask_settings_secret("OPENAI_COMPATIBLE_API_KEY", PAYG["api_key"])

    async def read_both():
        async with async_client(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            async def read(address):
                return await client.post(path, json={"baseUrl": address, "apiKey": mask, "connection": PAYG["name"]})
            return await read(BASE_URL), await read(ROW["base_url"])

    catalog, rejected = asyncio.run(read_both())
    assert catalog.json() == {"models": [MODEL], "windows": {MODEL: 1048576}}, "the list and the window it states"
    assert rejected.status_code == 400 and rejected.json()["code"] == "masked_key_endpoint_changed"
    [(request, _)] = server.requests
    assert str(request.url) == f"{BASE_URL}/models"
    assert request.headers["authorization"] == f"Bearer {PAYG['api_key']}"


@pytest.mark.parametrize('before,after', [(ROW, PAYG), (PAYG, ROW)])
def test_save_and_test_never_move_a_kept_key(both, monkeypatch, before, after):
    from ouroboros.gateway.secret_rows import ProfileKeyMoved, mask_connections, rehydrate_connections

    server, _ = both
    monkeypatch.setattr(provider_api, 'skill_settings', lambda *_: settings(rows=[before]))
    [shown] = mask_connections([before])
    overrides = dict(base_url=after['base_url'], profile=after['profile'], api_key=shown['api_key'])
    with pytest.raises(ProfileKeyMoved):
        rehydrate_connections([{**shown, **overrides}], [before])
    refused = provider_api._run_provider_test('openai-compatible', overrides, before['name'])
    assert refused['code'] == 'masked_key_endpoint_changed' and not server.requests


def test_same_route_generic_learned_drop_is_not_a_kimi_rule(both, monkeypatch):
    server, _ = both
    respond = Stub.__call__

    def reject_effort(self, request):
        response = respond(self, request)
        if 'reasoning_effort' in self.requests[-1][1]:
            return httpx.Response(400, json={'error': {'message': 'Unknown field reasoning_effort',
                'param': 'reasoning_effort', 'code': 'unsupported_parameter'}})
        return response

    monkeypatch.setattr(Stub, '__call__', reject_effort)
    monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps([{**PAYG, 'profile': ''}]))
    for _ in range(2):
        chat(route=PAYG_ROUTE, reasoning_effort='low')
    assert [body.get('reasoning_effort') for _, body in server.requests] == ['low', None, None]
    monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps([PAYG]))
    with pytest.raises(Exception, match='Unknown field reasoning_effort'):
        chat(route=PAYG_ROUTE, reasoning_effort='low')
    assert [body.get('reasoning_effort') for _, body in server.requests[3:]] == ['low']


@pytest.mark.parametrize('model', ['kimi-k2.7-code', 'kimi-k2.7-code-highspeed'])
def test_fixed_effort_still_preserves_k27_tool_reasoning_on_its_key(both, monkeypatch, model):
    server, _ = both
    route = PAYG_ROUTE.replace(MODEL, model)
    server.exchange = True
    server.body = {**BODY, 'model': model}
    assert resolve_target(route, settings([PAYG]))['requires_reasoning_echo']
    assert not resolve_target(PAYG_ROUTE.replace(MODEL, 'kimi-k2.6'), settings([PAYG])).get('requires_reasoning_echo')
    first, _ = chat(route=route, tools=TOOLS)
    messages = [{'role': 'user', 'content': 'hello'}, first,
                {'role': 'tool', 'content': 'four', 'tool_call_id': 'call_fixture'}]
    for token, echo in [(PAYG['api_key'], 'Read it first.'), ('replacement', '')]:
        monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps([{**PAYG, 'api_key': token}]))
        chat(route=route, messages=messages, tools=TOOLS)
        request, body = server.requests[-1]
        assert request.headers['authorization'] == f'Bearer {token}'
        assert 'reasoning_effort' not in body and body['messages'][1]['reasoning_content'] == echo


@pytest.mark.parametrize('model', ['kimi-k2.6', 'kimi-k4'])  # documented optional and unlisted Open Platform IDs
def test_optional_reasoning_only_echoes_to_the_profile_and_model_that_produced_it(both, model):
    server, _ = both
    route = f"openai-compatible@{PAYG['name']}::{model}"
    generic = f"openai-compatible@{GENERIC['name']}::{model}"
    assert not resolve_target(route, settings([PAYG])).get('requires_reasoning_echo')
    server.exchange = True
    server.body = {**BODY, 'model': model}

    first, _ = chat(route=route, tools=TOOLS, bypass_response_cache=True)
    assert first[ECHO_OWNER_KEY] and first['reasoning_content'] == 'Read it first.'
    user = {'role': 'user', 'content': 'Read the fixture.'}
    result = {'role': 'tool', 'content': 'four', 'tool_call_id': 'call_fixture'}
    history = json.loads(json.dumps([user, first, result]))
    # An older row with no stamp cannot be assigned to the current key or model.
    legacy = [user, {key: value for key, value in first.items() if key != ECHO_OWNER_KEY}, result]
    for target, messages, expected in ((route, history, 'Read it first.'), (route, legacy, None),
                                       (generic, history, None)):
        chat(route=target, messages=messages, tools=TOOLS, bypass_response_cache=True)
        _, body = server.requests[-1]
        assistant = body['messages'][1]
        assert assistant['tool_calls'][0]['id'] == result['tool_call_id']
        assert ('reasoning_content' in assistant, assistant.get('reasoning_content')) == (expected is not None, expected)
        assert ECHO_OWNER_KEY not in json.dumps(body)
    assert history[1] == first

    # The new restriction does not turn ordinary compatible reasoning into profiled Kimi reasoning.
    independent, _ = chat(route=generic, tools=TOOLS, bypass_response_cache=True)
    assert ECHO_OWNER_KEY not in independent
    chat(route=generic, messages=[user, independent, result], tools=TOOLS, bypass_response_cache=True)
    assert server.requests[-1][1]['messages'][1]['reasoning_content'] == 'Read it first.'


def test_platform_reasoning_stays_on_its_own_model_and_key(both):
    from ouroboros.reasoning_artifacts import project_reasoning_echo, stamp_reasoning_echo

    doc = settings(rows=[ROW, PAYG])
    target = resolve_target(PAYG_ROUTE, doc)
    history = [stamp_reasoning_echo({'role': 'assistant', 'reasoning_content': 'fixture'}, target)]
    for other in (resolve_target(ROUTE, doc), resolve_target(PAYG_ROUTE),
                  {**target, 'resolved_model': 'kimi-k3'}, {**target, 'api_key': 'replacement'}):
        assert project_reasoning_echo(history, other)[0]['reasoning_content'] == ''
    assert project_reasoning_echo(history, target) == [{'role': 'assistant', 'reasoning_content': 'fixture'}]


def test_payg_metadata_uses_the_bound_key_and_rechecks_after_replacement(both, tmp_path):
    from ouroboros import capability_evidence

    server, _ = both
    for size, token in [(300000, PAYG['api_key']), (400000, 'replacement')]:
        target = resolve_target(PAYG_ROUTE, settings([{**PAYG, 'api_key': token}]))
        server.catalog = {'id': MODEL, 'context_length': size}
        result = capability_evidence.probe(tmp_path, provider='openai-compatible', model=PAYG_ROUTE,
                                           base_url='https://other.invalid/v1', api_key='wrong', target=target)
        assert result.window_tokens == size
        [(request, _)] = server.requests
        assert request.headers['authorization'] == f'Bearer {token}' and str(request.url) == BASE_URL + '/models'
        server.requests.clear()


def test_payg_keeps_key_billing_and_never_takes_membership_defaults(both):
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.pricing import price_source
    from ouroboros.server_runtime import subscription_slot_defaults

    doc = settings([PAYG, ROW], model=PAYG_ROUTE, OUROBOROS_MANUAL_PRICING={MODEL: {'input': 2, 'cache_read': .2, 'output': 10}})
    assert price_source('openai-compatible', doc, MODEL, full_route=PAYG_ROUTE) == 'manual'
    assert subscription_slot_defaults(doc) == {}
    server, _ = both
    server.error = (429, "You've reached your 5-hour usage limit")
    with pytest.raises(Exception) as error:
        chat(route=PAYG_ROUTE)
    assert classify_llm_exception(error.value).kind != 'subscription_window_exhausted'
    assert len(server.requests) == 1


STUDIO_ROUTE = 'openai-compatible@studio::k3.1-pro'


def _publish_studio_wait(monkeypatch, root, saved_key, *, billing=False, local=False, task_id='studio-work'):
    """Capture the actual wait event and its saved resolution without sending anything."""
    from queue import Queue
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_wait import ModelWaitInterrupted, task_model_wait_scope
    from ouroboros.route_health import API_KEY_BILLING
    from ouroboros.task_results import write_task_result

    rows = [] if saved_key is None else [{**saved_key, 'name': 'studio', 'label': 'Studio key'}]
    doc = settings(rows=rows, model=STUDIO_ROUTE)
    monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps(rows))
    if billing:
        error = RuntimeError('fixture: API key needs billing')
        error.task_resource_wait_reason = API_KEY_BILLING
    elif local:
        error = RuntimeError('fixture: local access is unavailable')
        error.task_resource_wait_reason = 'auth'
    else:
        with pytest.raises(ConnectionUnavailable) as unavailable:
            resolve_target(STUDIO_ROUTE, doc)
        error = unavailable.value
    write_task_result(root, task_id, 'running', chat_id=1, root_task_id=task_id)
    publications = Queue()
    with task_model_wait_scope(task={'id': task_id, 'chat_id': 1}, drive_root=root,
                               event_queue=publications, worker_slot_held=False) as wait:
        with pytest.raises(ModelWaitInterrupted) as stopped:
            wait.wait(None, error, {'model': STUDIO_ROUTE, 'model_role': 'main', 'use_local': local,
                                    # One waiting event, then normal resolution; no poll, sleep, thread or dispatch.
                                    'model_poll_control': lambda: 'cancelled'})
        assert stopped.value.control_reason == 'cancelled'
        waiting, resolved = [event for event in publications.queue if event['type'] == 'task_model_wait']
        saved = wait.read_rows()[waiting['wait_id']]
    assert (waiting['state'], resolved['state'], saved['state']) == ('waiting', 'resolved', 'resolved')
    assert saved['revision'] == resolved['revision'] > waiting['revision']
    return waiting, resolved, saved


@pytest.mark.parametrize('key,billing,local,plan,reason,code', [
    pytest.param({**ROW, 'enabled': False}, False, False, ROW['profile'], 'connection_unavailable', None,
                 id='membership-key-off'),
    pytest.param(PAYG, True, False, PROFILE, 'unavailable', 'api_key_billing', id='platform-billing'),
    pytest.param({**PAYG, 'enabled': False}, False, False, PROFILE, 'connection_unavailable', None,
                 id='platform-key-off'),
    pytest.param(GENERIC, True, False, None, 'unavailable', 'api_key_billing', id='ordinary-key-same-model'),
    pytest.param(None, False, False, None, 'connection_unavailable', None, id='key-removed'),
    pytest.param(PAYG, False, True, None, 'auth', None, id='local-overrides-model-text'),
])
def test_key_wait_publishes_only_the_configured_kimi_plan(monkeypatch, tmp_path, key, billing, local, plan, reason, code):
    for row in _publish_studio_wait(monkeypatch, tmp_path, key, billing=billing, local=local):
        assert row['model'] == STUDIO_ROUTE and row['reason'] == reason
        assert row.get('connection') == (None if local else 'openai-compatible@studio')
        assert row.get('connection_profile') == plan and ('connection_profile' in row) is (plan is not None)
        assert row.get('refusal_code') == code
