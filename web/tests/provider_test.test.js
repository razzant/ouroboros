import assert from 'node:assert/strict';
import test from 'node:test';

import { builtinTestRequest } from '../modules/settings_connections.js';
import { providerTestNetworkErrorStatus, providerTestStatusText, providerTestTone, testVerdict } from '../modules/connection_server_check.js';

test('provider test status uses only the controlled compact vocabulary', () => {
    assert.equal(providerTestStatusText({ ok: true }), 'Works');
    assert.equal(providerTestStatusText({ ok: false }), 'Not ready');
    assert.equal(
        providerTestStatusText({ ok: false, error: 'Invalid key' }),
        'Not ready — Invalid key',
    );
    assert.equal(
        providerTestNetworkErrorStatus(new Error('raw internal HTTP body')),
        'Not ready',
    );
    const refusal = (status, body) => Object.assign(new Error(body.error), { status, body });
    const moved = { error: 'Enter its key again to test the new address.', code: 'masked_key_endpoint_changed' };
    assert.equal(providerTestNetworkErrorStatus(refusal(400, moved)),
        'Not ready — Enter its key again to test the new address.');
    const duplicate = { code: 'duplicate_connection_name', error: 'Duplicate ID. Use unique internal names in OUROBOROS_CONNECTIONS. The Name field only changes the label.' };
    assert.equal(providerTestNetworkErrorStatus(refusal(400, duplicate)), `Not ready — ${duplicate.error}`);
    assert.equal(providerTestNetworkErrorStatus(refusal(409, duplicate)), 'Not ready');
    assert.equal(providerTestNetworkErrorStatus(refusal(400, { error: 'raw upstream text' })), 'Not ready');
    assert.equal(providerTestNetworkErrorStatus(refusal(502, moved)), 'Not ready');
    const stale = { code: 'launch_rows_changed', error: 'API connections changed. Reload setup before testing the key.' };
    assert.equal(providerTestNetworkErrorStatus(refusal(409, stale)), `Not tested. ${stale.error}`);
    assert.equal(providerTestNetworkErrorStatus(refusal(409, { code: 'unrelated', error: 'raw failure' })), 'Not ready');
    assert.equal(providerTestNetworkErrorStatus(refusal(502, stale)), 'Not ready');
    // A test that reached a server which named no program says so beside its outcome, passed or not.
    const caution = 'Server type not confirmed: Ouroboros cannot tell whether it keeps the whole history.';
    assert.equal(providerTestStatusText({ ok: true, caution }), `Works. ${caution}`);
    assert.equal(providerTestStatusText({ ok: false, error: 'Invalid key', caution }), `Not ready — Invalid key. ${caution}`);
    assert.deepEqual([{ ok: true }, { ok: true, caution }, { ok: false, caution }, { ok: false }].map(providerTestTone), ['ok', 'warn', 'danger', 'danger']);
    // The line names the model when the server says which one it asked (Kimi Code); the short verdict a key's head keeps does not.
    assert.equal(providerTestStatusText({ ok: true, model: 'k3.1-pro' }), 'Works · model tested: k3.1-pro');
    assert.equal(providerTestStatusText({ ok: false, error: 'No credits', model: '  ' }), 'Not ready — No credits', 'a blank model is no model');
    assert.equal(testVerdict({ ok: true, model: 'k3.1-pro' }).text, 'Works');
});

test('the built-in compatible key names the pair its draft reaches; other keys send their own edits', () => {
    assert.deepEqual(builtinTestRequest('openai', { OPENAI_API_KEY: 'typed' }, { OPENAI_BASE_URL: 'http://l/v1' }),
        { provider_id: 'openai', overrides: { OPENAI_API_KEY: 'typed' } });
    const legacy = { OPENAI_BASE_URL: 'http://l/v1', OPENAI_API_KEY: '***set***' };
    // The legacy pair travels as the page holds it, a kept key still masked.
    assert.deepEqual(builtinTestRequest('openai-compatible', {}, legacy), { provider_id: 'openai-compatible',
        api_key_setting: 'OPENAI_API_KEY', overrides: legacy });
    // Both saved, the dedicated address cleared in the row: the legacy pair, with the key as just edited.
    assert.deepEqual(builtinTestRequest('openai-compatible', { OPENAI_COMPATIBLE_BASE_URL: '' },
        { ...legacy, OPENAI_API_KEY: 'sk-edited', OPENAI_COMPATIBLE_BASE_URL: '', OPENAI_COMPATIBLE_API_KEY: '***set***' }),
    { provider_id: 'openai-compatible', api_key_setting: 'OPENAI_API_KEY',
        overrides: { OPENAI_COMPATIBLE_BASE_URL: '', OPENAI_BASE_URL: 'http://l/v1', OPENAI_API_KEY: 'sk-edited' } });
    // A dedicated address: the row's own edits only, and the legacy pair stays home.
    assert.deepEqual(builtinTestRequest('openai-compatible', { OPENAI_COMPATIBLE_BASE_URL: 'http://d/v1' },
        { ...legacy, OPENAI_COMPATIBLE_BASE_URL: 'http://d/v1' }), { provider_id: 'openai-compatible',
        api_key_setting: 'OPENAI_COMPATIBLE_API_KEY', overrides: { OPENAI_COMPATIBLE_BASE_URL: 'http://d/v1' } });
});
