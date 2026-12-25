"""Shared Kimi Code membership fixtures: the profile's row and route, a synthetic HTTP server behind the real SDK and
transport seams, and a settings document writer. Imported by the Kimi Code test modules and setup's parity case."""
from __future__ import annotations

import json
import socket

import httpx
import pytest

from ouroboros import __version__, config, net_transport, safety
from ouroboros.kimi_code import BASE_URL
from ouroboros.llm import LLMClient
from ouroboros.usage_accounting import UsageScope, usage_scope
from tests._socket_seal import block_network_except_socketpair

KEY = 'fixture-kimi-membership-key'
NAME = 'kimi-code'
MODEL = 'k3.1-pro'
ROUTE = f'openai-compatible@{NAME}::{MODEL}'
ROW = {'kind': 'openai-compatible', 'name': NAME, 'profile': NAME, 'base_url': BASE_URL, 'api_key': KEY}
BODY = {'model': MODEL, 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'}, 'finish_reason': 'stop'}],
        'id': 'chatcmpl-fixture', 'object': 'chat.completion', 'created': 0,
        'usage': {'prompt_tokens': 10, 'completion_tokens': 3, 'total_tokens': 13}}
TOOLS = [{'type': 'function', 'function': {'name': 'read_fixture', 'parameters': {'type': 'object', 'properties': {
    'names': {'type': ['array', 'null'], 'items': {'type': 'string'}, 'uniqueItems': True, 'default': None},
    'seconds': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Time.'},
    'other': {'oneOf': [{'type': 'integer'}, {'type': 'number'}]},
}}}}]
PLAIN = {"kind": "openai-compatible", "name": "plain", "base_url": "https://plain.invalid/v1",
         "api_key": "fixture-plain"}  # an ordinary key beside the membership
REAL_SAFETY_ROUTING = safety._resolve_safety_routing  # captured before a harness replaces it


def save_document(**values):
    config.SETTINGS_PATH.write_text(json.dumps(values), encoding="utf-8")


def settings(rows=(ROW,), model=ROUTE, **other):
    return {'OUROBOROS_CONNECTIONS': list(rows), 'OUROBOROS_MODEL': model, **other}


class Stub:
    def __init__(self):
        self.requests = []
        self.body = BODY
        self.error = None
        self.error_headers = {}
        self.redirect = False
        self.exchange = False
        self.catalog = {'id': MODEL, 'context_length': 300000}

    def __call__(self, request):
        body = json.loads(request.content) if request.method == 'POST' else {}
        self.requests.append((request, body))
        if self.redirect:
            return httpx.Response(307, headers={'location': 'https://unrelated.invalid/v1'})
        if request.method != 'POST':
            return httpx.Response(200, json={'data': [self.catalog]})
        if self.error:
            status, text = self.error
            return httpx.Response(status, json={'error': {'message': text}}, headers=self.error_headers)
        if self.exchange and not any(m['role'] == 'tool' for m in body['messages']):
            return httpx.Response(200, json={**self.body, 'choices': [{'index': 0, 'finish_reason': 'tool_calls',
                'message': {'role': 'assistant', 'content': None, 'reasoning_content': 'Read it first.',
                            'tool_calls': [{'id': 'call_fixture', 'type': 'function',
                                            'function': {'name': 'read_fixture', 'arguments': '{}'}}]}}]})
        return httpx.Response(200, json=self.body)


@pytest.fixture
def stub(monkeypatch, tmp_path):
    def no_network(*_args, **_kwargs):
        pytest.fail('network escaped the MockTransport')

    monkeypatch.setattr(socket, 'socketpair', getattr(socket, '_fallback_socketpair', socket.socketpair))  # Windows loop path, on every OS
    block_network_except_socketpair(monkeypatch, no_network)  # Windows builds asyncio's self-pipe through connect
    monkeypatch.setattr(socket, 'getaddrinfo', no_network)
    monkeypatch.setenv('OUROBOROS_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('OUROBOROS_SETTINGS_PATH', str(tmp_path / 'settings.json'))
    monkeypatch.setenv('OUROBOROS_CONNECTIONS', json.dumps([ROW]))
    monkeypatch.setenv('OPENAI_CUSTOM_HEADERS', 'Authorization: Bearer ambient\nX-Ambient: no')
    monkeypatch.setenv('OPENAI_ORG_ID', 'org-ambient')
    monkeypatch.setattr(LLMClient, '_get_supported_parameters', lambda *_a, **_k: None)
    server = Stub()
    transport = httpx.MockTransport(server)
    real_client, real_async = httpx.Client, httpx.AsyncClient

    def sync(async_client=False, target=None, **options):
        return (real_async if async_client else real_client)(transport=transport, **options)

    monkeypatch.setattr(net_transport, 'keepalive_http_client', sync)
    monkeypatch.setattr(net_transport, 'remote_httpx_transport', lambda *_a, **_k: transport)
    monkeypatch.setattr(net_transport, 'env_proxies_configured', lambda: False)
    monkeypatch.setattr(net_transport, 'model_read_get', lambda url, **kw: read_get(real_client, transport, url, kw))
    with usage_scope(UsageScope(drive_root=tmp_path, task_id='kimi-fixture', root_task_id='kimi-fixture')):
        yield server, real_async


def read_get(client, transport, url, kw):
    with client(transport=transport, follow_redirects=True) as http:
        return http.get(url, **kw)


def chat(route=ROUTE, messages=None, **kwargs):
    llm = LLMClient()
    try:
        return llm.chat(messages=messages or [{'role': 'user', 'content': 'hello'}], model=route, max_tokens=128, **kwargs)
    finally:
        for client in llm._remote_clients.values():
            client.close()


def assert_identity(request):
    assert request.headers['user-agent'] == f'Ouroboros/{__version__}'
    assert request.headers.get_list('authorization') == [f'Bearer {KEY}']
    assert not {'x-opencode-session', 'x-ambient', 'openai-organization'} & set(request.headers.keys())
    assert request.url.host == 'api.kimi.ai'
