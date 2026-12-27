import assert from 'node:assert/strict';
import test from 'node:test';

import { builtinTestRequest, providerTestResultIsCurrent, reachesAnotherPair } from '../modules/settings_connections.js';
import { providerTestNetworkErrorStatus, providerTestStatusText, providerTestTone, testVerdict } from '../modules/connection_server_check.js';
import { PROVIDER_CARDS, providerSettingsCard } from '../modules/settings_provider_cards.js';

// Setup retains the shared provider cards, each with its keys and forms.
const renderSettingsPage = () => PROVIDER_CARDS.map(providerSettingsCard).join('');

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

test('provider test responses apply only to the exact draft generation', () => {
    assert.equal(providerTestResultIsCurrent({
        sentGeneration: 3,
        currentGeneration: 3,
        sentFingerprint: '{"OPENAI_API_KEY":"draft"}',
        currentFingerprint: '{"OPENAI_API_KEY":"draft"}',
    }), true);
    assert.equal(providerTestResultIsCurrent({
        sentGeneration: 3,
        currentGeneration: 4,
        sentFingerprint: '{}',
        currentFingerprint: '{}',
    }), false);
    assert.equal(providerTestResultIsCurrent({
        sentGeneration: 3,
        currentGeneration: 3,
        sentFingerprint: '{"OPENAI_API_KEY":"old"}',
        currentFingerprint: '{"OPENAI_API_KEY":"new"}',
    }), false);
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

test('the built-in compatible row keeps its facts only while its draft reaches their pair, as Test reads it', () => {
    const saved = { OPENAI_BASE_URL: 'http://l/v1', OPENAI_API_KEY: 'sk-legac...' };
    // Read as Test reads it: trimmed, and a kept key compared as the mask the page holds.
    assert.equal(reachesAnotherPair(saved, { ...saved, OPENAI_BASE_URL: ' http://l/v1 ' }), false);
    // Edited beside the row (the address, the key it travels with) or in it (a dedicated address): another pair.
    for (const edit of [{ OPENAI_BASE_URL: 'http://b/v1' }, { OPENAI_API_KEY: '' }, { OPENAI_API_KEY: 'sk-typed' },
        { OPENAI_COMPATIBLE_BASE_URL: 'http://d/v1' }]) {
        assert.equal(reachesAnotherPair(saved, { ...saved, ...edit }), true, JSON.stringify(edit));
    }
    // A saved dedicated pair is the endpoint: the legacy pair is beside the point until its address is cleared.
    const both = { ...saved, OPENAI_COMPATIBLE_BASE_URL: 'http://d/v1', OPENAI_COMPATIBLE_API_KEY: 'sk-dedic...' };
    assert.equal(reachesAnotherPair(both, { ...both, OPENAI_BASE_URL: 'http://b/v1', OPENAI_API_KEY: '' }), false);
    assert.equal(reachesAnotherPair(both, { ...both, OPENAI_COMPATIBLE_BASE_URL: '' }), true);
});

test('every provider test button warns that a short, bounded and charged test runs', () => {
    const html = renderSettingsPage();
    const buttons = [...html.matchAll(/data-provider-test="[^"]+"[^>]*>/g)];
    assert.equal(buttons.length, 10);
    for (const [button] of buttons) {
        assert.match(
            button,
            /title="Runs a short, bounded test\. Provider charges may apply\."/,
        );
    }
});

test('each key row docks Test beside its other actions and reports in its own live status line', () => {
    const html = renderSettingsPage();
    const rows = [...html.matchAll(/<div class="harness-account-row connection-row"[\s\S]*?data-connection-cache hidden><\/div>/g)]
        .map(([row]) => row);
    assert.equal(rows.length, 10, 'one built-in key row per provider card');
    for (const row of rows) {
        const actions = row.slice(row.indexOf('harness-account-actions'), row.indexOf('connection-fields'));
        for (const action of ['data-connection-test', 'data-connection-toggle', 'data-connection-remove']) {
            assert.match(actions, new RegExp(action), `${action} sits in the row's action slot`);
        }
        assert.match(row, /data-connection-test-status[^>]*role="status" aria-live="polite"/);
    }
    // The model catalogue action now belongs to Models, verified by settings_models.test.js.
    assert.doesNotMatch(html, /settings-action-row/);
    assert.doesNotMatch(html, /settings-claude-code/);
    assert.doesNotMatch(html, /settings-ghost-btn/);
});
