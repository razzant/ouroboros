"""Both private libraries share the same direct-local admission, before source access."""
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import server_auth
from ouroboros.gateway import library


def test_private_reader_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv('OUROBOROS_NETWORK_PASSWORD', 'test-pw')
    hits = []

    def observe(root, body):
        hits.append((root, body))
        return library.JSONResponse({'items': [], 'next_cursor': ''})

    monkeypatch.setattr(library, '_read', observe)
    gate = server_auth.NetworkAuthGate(Starlette(routes=[
        Route('/api/library', library.make_library_endpoint(tmp_path), methods=['POST'])]))
    app = server_auth.recall_serving_app(gate)['app']
    local = '127.0.0.1'
    for peer, headers, stamped, allowed in [
        (local, {}, True, True), ('::1', {'Host': '[::1]'}, True, True),
        (local, {}, False, False), (local, {'host': 'example.org'}, True, False),
        ('203.0.113.1', {'X-Ouroboros-Password': 'test-pw'}, True, False),
        (local, {'X-Forwarded-For': local}, True, False),
        (local, {'X-Ouroboros-Telegram-MiniApp': '1'}, True, False),
        (local, {'Origin': 'https://other.invalid'}, True, False),
        (local, {'Origin': 'null'}, True, False),
    ]:
        with TestClient(app if stamped else gate, base_url='http://localhost', client=(peer, 50100)) as client:
            for kind in ('memory', 'context'):
                hits.clear()
                selection = {'kind': kind, 'acknowledged': True}
                response = client.post('/api/library', headers=headers, json=selection)
                assert response.status_code == (200 if allowed else 403), (peer, headers)
                assert hits == ([(tmp_path, selection)] if allowed else [])
                if not allowed:
                    continue
                hits.clear()
                for bad in ({'kind': kind}, {**selection, 'acknowledged': 1}, {**selection, 'path': 'file'},
                            {**selection, 'id': 'doc', 'cursor': 'next'}, {**selection, 'id': []},
                            {**selection, 'group': 'Other'}, {**selection, 'id': 'doc', 'group': 'Core'}):
                    err = client.post('/api/library', json=bad)
                    assert err.status_code == 400 and err.headers['cache-control'] == 'no-store'
                assert hits == []


def test_unavailable_ledger_is_not_a_missing_attempt(tmp_path, monkeypatch):
    from ouroboros import reader_context, usage_store
    from tests._context_reports import _dispatch

    absent = tmp_path / 'no-store'
    assert library._read(absent, {'kind': 'context', 'acknowledged': True}).status_code == 503
    assert not absent.exists()
    _dispatch(tmp_path, 'present')
    selection = {'kind': 'context', 'acknowledged': True, 'id': 'absent'}
    assert library._read(tmp_path, selection).status_code == 404

    def busy(_drive):
        raise usage_store.UsageAccountingError('busy')

    monkeypatch.setattr(reader_context, '_open_ledger', busy)
    assert library._read(tmp_path, selection).status_code == 503
    del selection['id']
    assert library._read(tmp_path, selection).status_code == 503


def test_group_only_on_memory_list(tmp_path):
    selection = {'kind': 'memory', 'acknowledged': True, 'group': 'Core'}
    assert library._selection(selection)
    assert not library._selection({**selection, 'kind': 'context'})
    response = library._read(tmp_path, selection)
    assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
    assert b'constitution' in response.body and b'chronicle' not in response.body


def test_unreadable_mask_inventory_closes_both_libraries(tmp_path, monkeypatch):
    from ouroboros import redaction
    from ouroboros.settings_integrity import SettingsDocumentUnknown
    from tests._context_reports import _dispatch

    call = _dispatch(tmp_path, 'present')['attempt_id']

    def unknown(*, strict):
        assert strict
        raise SettingsDocumentUnknown('private-detail')

    monkeypatch.setattr(redaction, 'configured_secret_values', unknown)
    for kind, ident in [('context', call), ('memory', 'constitution')]:
        for fields in ({}, {'id': ident}):
            response = library._read(tmp_path, {'kind': kind, 'acknowledged': True, **fields})
            assert response.status_code == 503 and b'private-detail' not in response.body
