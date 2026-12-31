"""Real call HTTP admission with synthetic feature/provider and an isolated room.

The retired preview/funding protocol is deliberately absent. No socket binds a
port: TestClient reaches the same gateway route through its ASGI boundary.
"""
import json
from dataclasses import replace
from pathlib import Path

from starlette.applications import Starlette
from starlette.testclient import TestClient

from tests._live_world import host_world as host_world


def test_owner_call_door_mints_opening_id_and_rejoins_one_call(host_world, monkeypatch):
    from ouroboros.gateway.call_ws import call_routes
    from ouroboros.call_peers import close_hub, get_hub
    from supervisor import message_bus
    state = host_world
    calls, queued = [], []
    bridge = message_bus.LocalChatBridge()
    def accept(text, **values):
        calls.append((text, values))
        values.pop('dispatch')(text, task_metadata=values['task_metadata'])
    monkeypatch.setattr(bridge, 'ui_send', accept)
    monkeypatch.setattr(bridge, 'enqueue_local_message', lambda text, **values: queued.append((text, values)))
    monkeypatch.setattr(message_bus, '_BRIDGE', bridge)
    payload = {'chat_id': state.task['chat_id'], 'client_message_id': 'untrusted-browser-id', 'feature': 'fixture:call'}
    try:
        with TestClient(Starlette(routes=call_routes())) as client:
            first = client.post('/api/call/open', json=payload)
            assert first.status_code == 200, first.text
            call_id = first.json()['call_id']
            assert first.json()['vision'] is True
            assert calls[0][0] == state.host.opening
            assert calls[0][1]['client_message_id'] == f'call:{call_id}:open'
            # The opening row's own typed facts: its engine and model as the sentence names them, never parsed back from it.
            fact = calls[0][1]['task_metadata']['host_fact']
            assert set(fact) == {'kind', 'call_id', 'engine', 'model', 'vision'}
            assert fact['kind'] == 'call_open' and fact['call_id'] == call_id and fact['vision'] is True
            assert f"Engine: {fact['engine']}, {fact['model']}; sees the shared screen." in state.host.opening
            assert queued[0][1]['task_metadata']['_realtime_turn'].model == 'fixture::voice-test'
            assert get_hub(call_id).spec.client_message_id == f'call:{call_id}:open'
            again = client.post('/api/call/open', json={**payload, 'client_message_id': 'another-press-id'})
            assert again.status_code == 200 and again.json()['joined'] is True
            assert again.json()['call_id'] == call_id and len(calls) == 1
    finally:
        if calls:
            close_hub(calls[0][1]['task_metadata']['execution_transport']['call_id'], 'fixture_done')


def test_call_door_reports_disabled_credential_and_model_refusals(host_world, monkeypatch):
    from ouroboros import extension_registry_state as registry
    from ouroboros.gateway.call_ws import call_routes
    from supervisor import message_bus
    fixtures = Path(__file__).resolve().parents[1] / 'web/tests/fixtures'
    fixture = json.loads((fixtures / 'model_unavailable_refusal.json').read_text(encoding='utf-8'))
    refusals = json.loads((fixtures / 'call_refusals.json').read_text(encoding='utf-8'))['admission']
    state = host_world
    payload = {'chat_id': state.task['chat_id'], 'client_message_id': 'owner-act', 'feature': 'fixture:call'}
    with TestClient(Starlette(routes=call_routes())) as client:
        monkeypatch.setitem(state.feature, 'configure', lambda: replace(state.config, enabled=False))
        response = client.post('/api/call/open', json=payload)
        assert (response.status_code, response.json()) == (409, refusals['calls_disabled'])
        monkeypatch.setitem(state.feature, 'configure', lambda: state.config)
        state.settings.clear()
        assert client.post('/api/call/open', json=payload).json() == refusals['credential']
        state.settings['TEST_CREDENTIAL'] = 'test-credential'
        with registry.live_skill_replacement_guard(state.env.drive_root, 'fixture') as held:
            assert held == ''
            assert client.post('/api/call/open', json=payload).json() == refusals['replacement']
        monkeypatch.setattr(message_bus, '_BRIDGE', None)
        assert client.post('/api/call/open', json=payload).json() == refusals['unavailable']
        monkeypatch.setitem(state.feature, 'configure', lambda: replace(state.config, model=fixture['model']))
        response = client.post('/api/call/open', json=payload)
        assert (response.status_code, response.json()) == (fixture['talk']['status'], fixture['talk']['body'])
        assert 'test-credential' not in response.text
