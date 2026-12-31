"""Kimi Code's reasoning echo (``reasoning_artifacts.stamp_reasoning_echo``, ``project_reasoning_echo``): a reply's reasoning
goes back only to the membership binding that produced it, on every path that carries or rebuilds the history (a
fallback trial, a manual wait, a lane change of the same model, a key replaced under the same name); another Kimi
binding gets "", other routes and the local lane none, and no stamp leaves the host."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import config, reasoning_artifacts
from ouroboros.llm import LLMClient
from ouroboros.llm_routing import resolve_target
from tests._kimi_code_fixtures import (BODY, MODEL, NAME, ROUTE, ROW, TOOLS, chat, save_document, settings,
                                       stub as stub_fixture)

stub = stub_fixture  # the shared fixture, under the name these tests request


def test_kimi_echo_needs_the_producing_connection_even_when_history_is_mixed(stub, monkeypatch):
    server, _ = stub
    server.exchange = True
    second_name = 'second'
    monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps([ROW, {**ROW, 'name': second_name}]))
    produce, _ = chat(tools=TOOLS)
    foreign = {'role': 'assistant', 'content': 'Work', 'reasoning_content': 'local only'}
    messages = [foreign, {'role': 'user', 'content': 'Read it'}, produce,
                {'role': 'tool', 'content': 'four', 'tool_call_id': 'call_fixture'}]
    chat(messages=messages, tools=TOOLS)
    chat(route=f'openai-compatible@{second_name}::{MODEL}', messages=messages, tools=TOOLS)
    assert [[m['reasoning_content'] for m in body['messages'] if m['role'] == 'assistant']
            for _, body in server.requests[1:]] == [['', 'Read it first.'], ['', '']]


@pytest.mark.parametrize('path', ['fallback-trial', 'wait-reprepare'])
def test_kimi_echo_omits_same_id_local_reasoning_after_rebuild(stub, monkeypatch, tmp_path, path):
    from ouroboros import loop, loop_messages, loop_model_call

    rows = [{'role': 'assistant', 'content': 'Work', 'reasoning_content': 'local only'},
            {'role': 'user', 'content': 'Continue'}]
    if path == 'fallback-trial':
        from ouroboros.loop_routes import fallback_candidates

        monkeypatch.setenv('OUROBOROS_MODEL_FALLBACKS', ROUTE)
        assert fallback_candidates(SimpleNamespace(), ROUTE, True, 'main', None) == [(ROUTE, 'fallback:0', False, False)]
        _, messages, _, _ = loop_model_call._fallback_rows((None, rows, [], 'max', ROUTE), ROUTE, SimpleNamespace())
    else:
        ctx = SimpleNamespace(messages=rows, active_model=ROUTE, active_use_local=True, model_role='main',
                              accumulated_usage={}, tools=SimpleNamespace(_ctx=SimpleNamespace()), llm=None,
                              drive_root=tmp_path, task_id='fixture', event_queue=None, round_idx=1,
                              active_context_mode='max', context_fit_plan=None, tool_schemas=[], task_type='task')
        monkeypatch.setattr(loop, '_rebind_context_fit_plan', lambda *_a, **_k: (None, 'max'))
        monkeypatch.setattr(loop, '_retire_main_reasoning', lambda *_: None)
        monkeypatch.setattr(loop, '_measure_round_main_fit', lambda *_a, **_k: None)
        monkeypatch.setattr(loop, '_task_deadline_epoch', lambda *_: None)
        monkeypatch.setattr(loop_model_call, '_fit_route_tool_ceiling', lambda *_: False)
        monkeypatch.setattr(loop_model_call, '_project_wake_input', lambda *_: None)
        monkeypatch.setattr(loop_messages, 'append_context_facts', lambda *_: False)
        messages = loop_model_call._reprepare_waiting_main(ctx, {'model': ROUTE, 'model_role': 'main',
                                                                'use_local': False}).kwargs['messages']
    server, _ = stub
    chat(messages=messages)
    assert server.requests[-1][1]['messages'][0]['reasoning_content'] == ''


@pytest.mark.parametrize('was_local', [True, False])
def test_switch_same_model_between_local_and_kimi_drops_foreign_echo(stub, monkeypatch, was_local):
    from ouroboros import loop, route_choice
    from ouroboros.loop_routes import bind_round_route

    server, _ = stub
    ctx = SimpleNamespace(active_model_override=None, active_use_local_override=not was_local,
                          active_effort_override=None)
    monkeypatch.setattr(route_choice, 'round_route', lambda *_: None)
    monkeypatch.setattr(loop, '_rebind_context_fit_plan', lambda *_a, **_kw: (None, 'max'))
    monkeypatch.setattr('ouroboros.lead_fact.publish_lead', lambda *_: None)
    messages = [{'role': 'assistant', 'content': 'Work', 'reasoning_content': 'local-only or Kimi-only reasoning'},
                {'role': 'user', 'content': 'Continue'}]
    bind_round_route(SimpleNamespace(_ctx=ctx), messages, (ROUTE, was_local, 'high'), None, 'max', 'max', [])
    if was_local:
        chat(messages=messages)
        assert server.requests[0][1]['messages'][0]['reasoning_content'] == ''
    else:
        from openai import OpenAI

        with OpenAI(api_key='fixture-local-key', base_url='http://127.0.0.1:63104/v1',
                    http_client=httpx.Client(transport=httpx.MockTransport(server))) as client:
            monkeypatch.setattr(LLMClient, '_get_local_client', lambda _: client)
            chat(messages=messages, use_local=True)
        [(request, payload)] = server.requests
        assert request.url.host == '127.0.0.1'
        assert not any(message.get('reasoning_content') for message in payload['messages'])


@pytest.mark.parametrize("document", ["fileless", "unchanged-document"])
def test_reasoning_stays_with_the_launch_key_that_produced_it(stub, monkeypatch, tmp_path, document):
    """A launch key replaced under the same name, with no saved revision or document change to show it, is
    another account. The echo owner tells them apart by the private target scope, which never reaches a request."""
    import json

    server, _ = stub
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    if document == "unchanged-document":
        save_document(OUROBOROS_MODEL=ROUTE)  # the key itself still comes from the launch environment
    server.exchange = True
    server.body = {**BODY, "choices": [{**BODY["choices"][0], "message": {
        "role": "assistant", "content": "OK", "reasoning_content": "Answered."}}]}
    messages = [{"role": "user", "content": "Read file."}]
    first, _ = chat(messages=messages, tools=TOOLS, bypass_response_cache=True)
    # A task keeps its history as JSON between sends.
    result = {"role": "tool", "content": "four", "tool_call_id": "call_fixture"}
    history = json.loads(json.dumps([*messages, first, result]))
    same, _ = chat(messages=history, tools=TOOLS, bypass_response_cache=True)
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([{**ROW, "api_key": "fixture-replaced-membership-key"}]))
    replaced, _ = chat(messages=history, tools=TOOLS, bypass_response_cache=True)
    stamps = [reply[reasoning_artifacts.ECHO_OWNER_KEY] for reply in (first, same, replaced)]
    assert stamps[0] == stamps[1] == history[1][reasoning_artifacts.ECHO_OWNER_KEY] != stamps[2]
    echoed = [next(row for row in body["messages"] if row["role"] == "assistant").get("reasoning_content")
              for _request, body in server.requests[1:]]
    assert echoed == ["Read it first.", ""]
    private = {stamp[-1] for stamp in stamps}
    assert len(private) == 2 and all(len(digest) == 24 for digest in private)
    for request, body in server.requests:
        wire = json.dumps(body) + json.dumps(dict(request.headers))
        assert reasoning_artifacts.ECHO_OWNER_KEY not in wire and not any(digest in wire for digest in private)


@pytest.mark.parametrize("receiver", ["producing-membership", "ordinary-same-name"])
def test_unfinished_kimi_reply_keeps_echo_bound_to_its_producer(stub, monkeypatch, receiver):
    import json

    from ouroboros import loop_output_exhaustion

    server, _ = stub
    server.body = {**BODY, "choices": [{**BODY["choices"][0], "finish_reason": "length", "message": {
        "role": "assistant", "content": "Part of the answer.", "reasoning_content": "fixture-reasoning"}}]}
    reply, _ = chat()
    assert reasoning_artifacts.ECHO_OWNER_KEY in reply
    server.body = BODY
    messages = [{"role": "user", "content": "Write a note."}]
    ctx = SimpleNamespace(messages=messages, accumulated_usage={}, tools=SimpleNamespace(_ctx=SimpleNamespace(
        _round_response_facts={"finish_reason_present": True, "finish_reason": "length"})))
    assert loop_output_exhaustion.unfinished_reply(ctx, reply) is None
    if receiver == "ordinary-same-name":
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([{
            "kind": "openai-compatible", "name": NAME, "base_url": "https://ordinary.invalid/v1",
            "api_key": "fixture-ordinary"}]))
    chat(messages=messages)
    assistant = next(row for row in server.requests[-1][1]["messages"] if row["role"] == "assistant")
    assert assistant["content"] == "Part of the answer." and reasoning_artifacts.ECHO_OWNER_KEY not in assistant
    assert assistant.get("reasoning_content") == ("fixture-reasoning" if receiver == "producing-membership" else None)


def test_an_output_exhausted_kimi_reply_folds_as_dialogue_without_showing_its_stamp(stub):
    """A kept unfinished reply carries its echo stamp (``kept_assistant_fields``): its raw identity keeps the stamp,
    the text a view or fold shows never does."""
    from ouroboros.context_compaction import context_units
    from ouroboros.loop_output_exhaustion import kept_assistant_fields

    server, _ = stub
    server.body = {**BODY, "choices": [{**BODY["choices"][0], "finish_reason": "length", "message": {
        "role": "assistant", "content": "Part of the answer.", "reasoning_content": "fixture-reasoning"}}]}
    reply, _ = chat()
    row = {"role": "assistant", "content": reply["content"], **kept_assistant_fields(reply)}
    bare = {key: value for key, value in row.items() if key != reasoning_artifacts.ECHO_OWNER_KEY}
    assert reasoning_artifacts.ECHO_OWNER_KEY in row
    opening = [{"role": "system", "content": "System."}, {"role": "user", "content": "Write a note."}]
    (unit,), (plain,) = (context_units([*opening, kept], scope="dialogue") for kept in (row, bare))
    assert unit.start == 2 and unit.raw_sha256 != plain.raw_sha256 and unit.source_text == plain.source_text
    assert "Part of the answer." in unit.source_text and "fixture-reasoning" not in unit.source_text
    assert reasoning_artifacts.ECHO_OWNER_KEY not in unit.source_text
    assert row[reasoning_artifacts.ECHO_OWNER_KEY][-1] not in unit.source_text  # nor its private digest


def test_echo_is_not_dropped_by_current_or_stored_optional_field_repair(stub, monkeypatch):
    from ouroboros.request_wire_contract import build_request_wire_profile, validate_wire_action_for_profile
    from ouroboros.request_wire_recovery import plan_nonlearning_optional_retry

    server, _ = stub
    server.exchange = True
    produced, _ = chat(tools=TOOLS)
    server.requests.clear()
    server.error = (400, 'Extra inputs are not permitted')
    messages = [{'role': 'user', 'content': 'Read file'}, produced,
                {'role': 'tool', 'content': 'four', 'tool_call_id': 'call_fixture'}]
    with pytest.raises(Exception) as error:
        chat(messages=messages)
    assert error.value.status_code == 400
    assert len(server.requests) == 1
    payload = {key: value for key, value in server.requests[0][1].items() if key != 'reasoning_effort'}
    assert payload['messages'][1]['reasoning_content'] == 'Read it first.'
    assert '_kimi_echo_owner' not in payload['messages'][1]
    target = resolve_target(ROUTE, settings())
    assert plan_nonlearning_optional_retry(payload, error=error.value, target=target) is None
    plain = {**target, 'requires_reasoning_echo': False}
    candidate = plan_nonlearning_optional_retry(payload, error=error.value, target=plain)
    assert candidate is not None and 'reasoning_content' not in candidate['messages'][1]
    assert plan_nonlearning_optional_retry(payload, error=error.value,
                                          target={**target, 'provider': 'deepseek'}) is None
    action = {'kind': 'drop_field', 'fields': ['messages.reasoning_content']}
    protected = build_request_wire_profile(target, payload, api_surface='chat.completions')
    generic = build_request_wire_profile(plain, payload, api_surface='chat.completions')
    assert generic.fingerprint != protected.fingerprint
    assert validate_wire_action_for_profile(generic, action)
    assert validate_wire_action_for_profile(protected, action) == {}
    deepseek = {**target, 'provider': 'deepseek', 'base_url': 'https://api.deepseek.com/v1', 'default_headers': {}}
    old_deepseek = build_request_wire_profile({**deepseek, 'requires_reasoning_echo': False}, payload, api_surface='chat.completions')
    current_deepseek = build_request_wire_profile(deepseek, payload, api_surface='chat.completions')
    assert current_deepseek.fingerprint == old_deepseek.fingerprint
    assert validate_wire_action_for_profile(current_deepseek, action) == {}


def test_direct_claudexor_request_never_exports_a_kimi_echo_stamp(stub):
    from ouroboros.llm_claudexor import _request

    server, _ = stub
    server.exchange = True
    reply, _ = chat(tools=TOOLS)
    wire = _request({"source": "codex", "resolved_model": "fixture"}, [reply], TOOLS, {})
    assert reasoning_artifacts.ECHO_OWNER_KEY in reply and "reasoning_content" in reply
    assert reasoning_artifacts.ECHO_OWNER_KEY not in wire["messages"][0] and "reasoning_content" not in wire["messages"][0]


@pytest.mark.parametrize("outcome", ["completed", "incomplete"])
def test_claudexor_reply_cannot_supply_the_host_echo_stamp(outcome):
    """Only a bound Chat reply is stamped (``reasoning_artifacts.stamp_reasoning_echo``); a response body never is."""
    from ouroboros.llm_claudexor import _ModelInvocation

    invocation = _ModelInvocation({"usage_model": "claudexor::codex=model"}, {"options": {}}, {})
    reply, _usage = invocation.finish({"outcome": outcome, "message": {
        "role": "assistant", "content": "done", "reasoning_content": "engine reasoning",
        reasoning_artifacts.ECHO_OWNER_KEY: ["openai-compatible", NAME, "fixture-revision", MODEL]}})
    assert reply["content"] == "done" and reasoning_artifacts.ECHO_OWNER_KEY not in reply


def test_local_sdk_reply_cannot_supply_the_host_echo_stamp(stub, monkeypatch):
    import httpx
    from openai import OpenAI

    from ouroboros.llm import LLMClient

    server, _ = stub
    server.body = {**BODY, "choices": [{**BODY["choices"][0], "message": {
        "role": "assistant", "content": "Fixture", "reasoning_content": "local reasoning",
        reasoning_artifacts.ECHO_OWNER_KEY: ["fixture-untrusted-stamp"]}}]}
    with OpenAI(api_key="fixture-local", base_url="http://127.0.0.1:63104/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(server))) as client:
        monkeypatch.setattr(LLMClient, "_get_local_client", lambda _: client)
        reply, _ = chat(use_local=True)
    assert reply["content"] == "Fixture" and reply["reasoning_content"] == "local reasoning"
    assert reasoning_artifacts.ECHO_OWNER_KEY not in reply


def test_the_host_echo_stamp_adds_nothing_to_the_context_estimate(stub):
    """The stamp is host-only (no wire carries it), so a stamped reply estimates as the same reply without it."""
    from ouroboros.context_measurement import estimate_context_prompt_tokens

    reply = {'role': 'assistant', 'content': 'OK', 'reasoning_content': 'Read it first.'}
    stamped = reasoning_artifacts.stamp_reasoning_echo(dict(reply), resolve_target(ROUTE))
    assert reasoning_artifacts.ECHO_OWNER_KEY in stamped
    rows = [{'role': 'user', 'content': 'hello'}]
    for chars in (False, True):
        assert (estimate_context_prompt_tokens([*rows, stamped], provider='openai-compatible', chars=chars)
                == estimate_context_prompt_tokens([*rows, reply], provider='openai-compatible', chars=chars))
