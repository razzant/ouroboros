// Extensions › MCP servers and Settings › Models (docs/DESIGN.md "Settings"), against a fake settings server that answers
// like the real one (`changes` with a token per key, `_meta.effects`, `_meta.tokens`, a 409 for a stale list).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import '../modules/settings.js';
import { SAFETY_MODEL_KEYS } from '../modules/consciousness_api.js';
import { applyMcpSettings, collectMcpSettings, refreshStatus } from '../modules/mcp_settings.js';
import { MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY, fallbackBody, fallbackEntries, roleBody, routeWords,
    writeModelKeys } from '../modules/model_roles.js';
import { FALLBACK_KEYS, fallbackEntryOnly, fallbackState } from '../modules/model_role_values.js';
import { GENERIC_HARNESS_MARK, HARNESS_MARKS } from '../modules/harness_presentation.js';
import { modelCatalog } from '../modules/model_catalog_store.js';
import { MODEL_PROCESSING_PREFERENCES_KEY } from '../modules/route_editor_primitives.js';
import { STALE_DISCARD, forgetSettingRows, modelNeedsRead, outcomeLine, readSettings, settingsReadSnapshot, settingsSnapshot } from '../modules/settings_controls.js';
import { showToast } from '../modules/toast.js';
import { launchGpuLayers, launchPort } from '../modules/settings_local_model.js';
import { localModelDiagnostic, localModelRefusal, localModelStatusWords } from '../modules/local_model_status.js';
import { applyPayload, EXCLUDE_SELECTOR, flushMisses, pendingMisses } from '../modules/i18n.js';
import { settingsPageFor } from '../modules/settings_pages.js';
import { HAND_WRITTEN, ROWS, rowById, rowsOf } from '../modules/settings_rows.js';
import { NodeStub, orderedText, setup } from './dashboard_dom_fixture.js';
import { toneOf } from './helpers/button_html.js';

const { contract } = JSON.parse(readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url), 'utf8'));
const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 12) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };

const SERVERS = [
    { id: 'slack', name: 'Slack', enabled: true, transport: 'streamable_http', url: 'https://mcp.example.com/slack', auth_header: 'Authorization', auth_token: 'sk-...', auth_configured: true },
    { id: 'files', name: 'Files', enabled: false, transport: 'stdio', command: 'npx', args: ['-y', 'files'] },
];
const VALUES = {
    MCP_ENABLED: true, MCP_TOOL_TIMEOUT_SEC: 60, OUROBOROS_TOOL_TIMEOUT_SEC: 600, MCP_SERVERS: SERVERS,
    OUROBOROS_MODEL: 'claudexor::codex=gpt-main', OUROBOROS_MODEL_LIGHT: 'openai::gpt-light', OUROBOROS_MODEL_SAFETY: '',
    OUROBOROS_MODEL_VISION: '', OUROBOROS_MODEL_CONSCIOUSNESS: '', OUROBOROS_MODEL_FALLBACKS: 'anthropic::claude-a, moonshotai/kimi, openai::gpt-b',
    USE_LOCAL_MAIN: false, USE_LOCAL_LIGHT: false, USE_LOCAL_CONSCIOUSNESS: false, USE_LOCAL_FALLBACK: false,
    [MODEL_ACCOUNTS_KEY]: { main: 'studio-01', vision: 'studio-02' }, [MODEL_CONTEXT_KEY]: { light: 64000, fallback: [0, 128000, 0] },
    [MODEL_PROCESSING_PREFERENCES_KEY]: { consciousness: 'economy' },
    OUROBOROS_WEBSEARCH_BACKEND: 'auto', OUROBOROS_WEBSEARCH_MODEL: '', OUROBOROS_CONTEXT_MODE: 'max', OUROBOROS_IMAGE_INPUT_MODE: 'auto',
    OUROBOROS_PROCESSING_PREFERENCE: '', OUROBOROS_PROMPT_CACHE_TTL: '1h', OUROBOROS_MODEL_MAX_CONCURRENCY: 3,
    OPENAI_API_KEY: 'sk-...', ANTHROPIC_API_KEY: 'sk-...', OPENROUTER_API_KEY: 'sk-...',
};
// The local-only Fallback choice (model_role_values.LOCAL_FALLBACK_ONLY_KEY) has its word before any save writes it.
const LOCAL_ONLY = '_local_fallback_only';
const EFFECT_OF = (key) => (key.startsWith('LOCAL_MODEL_') ? 'local_model' : key.startsWith('MCP_') ? 'now'
    : key === MODEL_CONTEXT_KEY ? 'next_task' : key === LOCAL_ONLY || /MODEL|USE_LOCAL|WEBSEARCH|PROCESSING/.test(key) ? 'next_call' : 'next_task');

/** The settings server: one document, a token per key that moves with every write, both write endpoints logged. */
function fakeServer(routes, values = {}) {
    const server = { posts: [], checker: [], wire: [], reads: 0, version: 0, answers: [], values: structuredClone({ ...VALUES, ...values }) };
    const maps = [MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY, MODEL_PROCESSING_PREFERENCES_KEY];
    const token = (key) => `${key}@${server.tokens[key] || 0}`;
    server.tokens = {};
    server.document = () => ({ ...structuredClone(server.values), _meta: {
        effects: Object.fromEntries([...Object.keys(server.values), LOCAL_ONLY].map((key) => [key, EFFECT_OF(key)])),
        tokens: Object.fromEntries(Object.keys(server.values).map((key) => [key, token(key)])),
        role_options_saved: Object.fromEntries(maps.map(key => [key, Object.keys(server.values[key] || {})])),
        setup_contract: { scopedModelCatalogs: true, modelSlots: contract.modelSlots } } });
    const write = (settings, precondition = {}, role) => {
        // A connection's revision is compared with that connection as it is now (owner_settings.connection_revision).
        const stale = Object.entries(precondition || {}).find(([key, held]) => key !== 'ultrafast' && held !== (key === 'connection' ? server.revision : token(key)));
        if (stale) return response({ saved: false, code: 'settings_changed_elsewhere', error: `${stale[0]} changed` }, 409);
        const changes = {};
        for (const [key, value] of Object.entries(settings)) {
            server.tokens[key] = (server.tokens[key] || 0) + 1;
            const structure = typeof value === 'object' && value !== null;
            changes[key] = structure ? { withheld: 'structure', token: token(key) } : { old: server.values[key], new: value, token: token(key) };
            server.values[key] = structuredClone(role && maps.includes(key) ? { ...server.values[key], ...value } : value);
            // config.retained_tier_fact reads the new scoped entry before filling other roles from the old tier.
            const retained = server.meta?.retained_tier;
            if (retained && role && key === MODEL_PROCESSING_PREFERENCES_KEY) {
                server.meta = { ...server.meta, retained_tier: { ...retained, launch: { ...retained.launch, ...value },
                    chosen: [...new Set([...(retained.chosen || []), role])] } };
            }
        }
        return response({ ok: true, status: 'saved', changes });
    };
    routes.set('/api/settings', async (_url, init = {}) => {
        if (init.method !== 'POST') { server.reads += 1; return response(server.document()); }
        const body = JSON.parse(init.body);
        server.wire.push(body);
        const { if_unchanged: precondition, role_options: role, websearch_confirmation_token: confirmation, ...settings } = body;
        server.posts.push({ settings, precondition, ...(confirmation ? { confirmation } : {}) });
        const answer = server.answers.shift();
        return answer ? answer(settings) : write(settings, precondition, role);
    });
    routes.set('/api/owner/safety-model', async (_url, init = {}) => {
        const body = JSON.parse(init.body);
        server.wire.push(body);
        server.checker.push({ settings: body.settings, precondition: body.if_unchanged });
        return write(body.settings, body.if_unchanged, body.role_options);
    });
    routes.set('/api/mcp/status', async () => response({ sdk_available: true, enabled: server.values.MCP_ENABLED, weights: { map_tokens: 420, schema_tokens_from_task_start: 0 },
        servers: [{ id: 'slack', tool_count: 3, listed_at: new Date().toISOString(), schema_tokens: 9200, map_tokens: 210, tools: [], sign_in: { state: 'not_signed_in', reason: 'expired' } },
            { id: 'files', tool_count: 0, listed_at: '', schema_tokens: null, tools: [] }] }));
    routes.set('/api/model-catalog', async () => response({ items: [], errors: [], model_sources: [] }));
    return server;
}

async function open(t, path, { values = {}, meta = {}, onScreen = null, routes = [] } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, values);
    for (const [url, route] of routes) env.routes.set(url, route);
    const document = server.document;
    server.document = () => { const read = document(); Object.assign(read._meta, meta); return read; };
    applyMcpSettings({ MCP_SERVERS: [] });
    const opened = [];
    const asked = [];
    const ctx = { readSettings, openSettings: (to, options) => { opened.push(to); return true; }, state: { activePage: 'settings', settingsPath: path },
        ask: async (question) => { asked.push(question); return true; } };
    if (onScreen) ctx.onScreen = onScreen;  // the section's fact (section_levels.js): is this page the one on screen
    const container = new NodeStub();
    const handle = await settingsPageFor(path).mount(container, { path, row: '', ctx });
    await settle();
    t.after(() => handle?.unmount?.());
    return { ...env, server, ctx, container, opened, asked, handle,
        press: async (target) => { await container.fire('click', { target }); await settle(); },
        change: async (target) => { await container.fire('change', { target }); await settle(); } };
}

const head = (container, id) => container.querySelectorAll('[data-entry-id]').find((node) => node.dataset.entryId === id);
const inside = (node, selector) => node.querySelectorAll(selector)[0] || null;
const serversPosted = (post) => post.settings.MCP_SERVERS.map((entry) => [entry.id, entry.enabled]);

test('the MCP servers list: the client switch is a plain row, each server is a head with its state, and the fold holds the servers\' wait', async (t) => {
    const page = await open(t, 'tools');
    // Skills is the page beside it in Extensions, so its door is gone; the global tool timeout is one row of This
    // computer › Advanced, the MCP wait stays with the servers.
    assert.deepEqual(rowsOf('tools', { fold: false }).map((row) => row.id), ['MCP_ENABLED', 'tools:door:circles']);
    assert.deepEqual(rowsOf('tools', { fold: true }).map((row) => row.id), ['MCP_TOOL_TIMEOUT_SEC', 'tools:import', 'tools:refresh']);
    assert.deepEqual(rowById('OUROBOROS_TOOL_TIMEOUT_SEC').page, 'computer/advanced');
    assert.equal(inside(page.container.querySelector('[data-setting-row="MCP_SERVERS"]'), '.settings-card-title').textContent, 'Servers');
    const client = rowById('MCP_ENABLED');
    assert.deepEqual([client.control.kind, client.writer, client.codec, client.keys], ['switch', 'generic', 'bool', ['MCP_ENABLED']]);
    const row = page.container.querySelector('[data-setting-row="MCP_ENABLED"]');
    assert.equal(row.dataset.kind, 'switch');
    const input = inside(row, '[data-setting-control]');
    assert.equal(input.checked, true, 'the row shows the stored value');
    // The sizes are said as the status gives them; no sentence advises switching a server off.
    const lead = () => page.container.querySelector('[data-mcp-global]').textContent;
    assert.equal(lead(), '2 servers configured, 3 tools discovered. Main Low/Max estimate (tokens): map ≈420; schemas ≈0 at start, others on demand.');
    assert.doesNotMatch(readFileSync(new URL('../modules/mcp_settings.js', import.meta.url), 'utf8'), /fewer tools|shorter requests|to save tokens|adds .* to every request/i);
    input.checked = false;
    await page.change(input);
    assert.deepEqual(page.server.posts.map((post) => post.settings), [{ MCP_ENABLED: false }], 'the switch writes its one key, never the servers');
    assert.equal(inside(row, '[data-setting-result]').textContent, '', 'a switch that acts now is its own confirmation');
    // Heads: the name, the status's own words, Sign in only where the status asks, the switch.
    assert.deepEqual(page.container.querySelectorAll('[data-entry-id]').map((node) => node.dataset.entryId), ['slack', 'files']);
    const slack = head(page.container, 'slack');
    assert.match(slack.textContent, /Slack/);
    assert.match(slack.textContent, /3 tools · listed/);
    assert.match(slack.textContent, /HTTP/);
    assert.equal(inside(slack, '[data-entry-sign-in]').textContent, 'Sign in');
    assert.equal(inside(head(page.container, 'files'), '[data-entry-sign-in]'), null);
    assert.equal(inside(slack, '[data-entry-switch]').hasAttribute('checked'), true);
    // Where its press leads is said right after the name; Sign in, when asked for, then the switch end the row, the
    // switch alone at the very end (#4373 item 10).
    for (const id of ['slack', 'files']) {
        const server = head(page.container, id);
        assert.deepEqual([Boolean(inside(inside(server, '.ui-row-title'), '.ui-door-sign')), inside(inside(server, '.ui-row-actions'), '.ui-door-sign'),
            inside(server, '.ui-row-actions').children.at(-1).className], [true, null, 'ui-switch'], id);
    }
    assert.equal(lead(), 'All MCP servers are off. Their settings are kept.', 'the client\'s switch changes what the status says');
    // Pressing a head opens that server's page; Add opens the unsaved one.
    await page.press(inside(slack, '[data-entry-open]'));
    await page.press(page.container.querySelector('[data-tools-add]'));
    assert.deepEqual(page.opened, ['tools/slack', 'tools/new']);
});

test('an MCP entry that cannot be read keeps its Remove, in the danger tone every Remove of a saved thing wears', async (t) => {
    const page = await open(t, 'tools', { values: { MCP_SERVERS: [...SERVERS, 'not a server'] } });
    const invalid = page.container.querySelector('[data-mcp-invalid="2"]');
    assert.match(invalid.textContent, /Entry 3 cannot be read/);
    assert.equal(toneOf(inside(invalid, '[data-mcp-invalid-remove]')), 'btn-danger');
    assert.deepEqual(page.container.querySelectorAll('[data-entry-id]').map((node) => node.dataset.entryId), ['slack', 'files'],
        'the readable servers keep their heads');
});

test('a server\'s switch writes one entry from a fresh read with its token, and a stale list is refused and shown again', async (t) => {
    const page = await open(t, 'tools');
    const reads = page.server.reads;
    const input = inside(head(page.container, 'files'), '[data-entry-switch]');
    input.checked = true;
    await page.change(input);
    assert.equal(page.server.posts.length, 1);
    const [post] = page.server.posts;
    assert.deepEqual(Object.keys(post.settings), ['MCP_SERVERS'], 'one key');
    assert.deepEqual(serversPosted(post), [['slack', true], ['files', true]], 'one entry changed, the other as the read gave it');
    assert.deepEqual(post.settings.MCP_SERVERS[0], SERVERS[0], 'the untouched entry is the fresh one, mask and all');
    assert.deepEqual(post.precondition, { MCP_SERVERS: 'MCP_SERVERS@0' }, 'the token of the read it changed');
    assert.ok(page.server.reads > reads, 'a fresh read came first');
    assert.equal(page.container.querySelector('[data-entry-result]').textContent, '', 'quiet when it lands');
    assert.equal(inside(head(page.container, 'files'), '[data-entry-switch]').hasAttribute('checked'), true, 'the head shows what the server holds');

    // Another device changed the list between the read and the write: refused, said, never sent again.
    page.server.answers.push(() => {
        page.server.values.MCP_SERVERS = [{ ...SERVERS[0], enabled: false }, { ...SERVERS[1], enabled: true }];
        return response({ saved: false, code: 'settings_changed_elsewhere', error: 'MCP_SERVERS changed' }, 409);
    });
    const slack = inside(head(page.container, 'slack'), '[data-entry-switch]');
    slack.checked = false;
    await page.change(slack);
    assert.equal(page.server.posts.length, 2, 'one attempt, no silent retry');
    assert.equal(page.container.querySelector('[data-entry-result]').textContent, 'Changed on another device. This is the current value.');
    assert.equal(inside(head(page.container, 'slack'), '[data-entry-switch]').hasAttribute('checked'), false, 'the list is drawn from the fresh read');
});

test('a server with an empty id writes by its slug or name without touching the other entry', async (t) => {
    const servers = [{ id: '', name: 'first', enabled: true, transport: 'stdio', command: 'python' },
        { id: '', slug: 'second', name: 'alias', enabled: true, transport: 'stdio', command: 'python' }];
    const page = await open(t, 'tools', { values: { MCP_SERVERS: servers } });
    for (const [id, index] of [['second', 1], ['first', 0]]) {
        const input = inside(head(page.container, id), '[data-entry-switch]');
        input.checked = false;
        await page.change(input);
        servers[index].enabled = false;
        assert.deepEqual(page.server.posts.at(-1).settings.MCP_SERVERS, servers);
    }
});

test('a server\'s page saves its one entry and keeps the switch out of the form; Remove asks first', async (t) => {
    const page = await open(t, 'tools/files');
    const card = page.container.querySelector('[data-mcp-card]');
    assert.equal(card.dataset.entryId, 'files');
    for (const hook of ['[data-editor-save]', '[data-mcp-test]', '[data-editor-remove]', '[data-editor-result]', '[data-entry-switch]']) assert.ok(inside(card, hook), hook);
    const command = card.querySelectorAll('[data-mcp-field]').find((node) => node.dataset.mcpField === 'command');
    command.value = 'node';
    await command.fire('input');
    // The list changed its switch meanwhile on the server: Save keeps the stored switch, not the form's.
    page.server.values.MCP_SERVERS[1].enabled = true;
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    const [post] = page.server.posts;
    assert.deepEqual(serversPosted(post), [['slack', true], ['files', true]]);
    assert.equal(post.settings.MCP_SERVERS[1].command, 'node');
    assert.deepEqual(post.settings.MCP_SERVERS[0], SERVERS[0]);
    assert.deepEqual(post.precondition, { MCP_SERVERS: 'MCP_SERVERS@0' });
    assert.equal(page.container.querySelector('[data-editor-result]').textContent, 'Saved');
    // Remove asks, then writes the list without the entry and returns to the list.
    await page.container.querySelector('[data-editor-remove]').fire('click', { target: page.container.querySelector('[data-editor-remove]') });
    await settle();
    assert.equal(page.asked.length, 1);
    assert.match(page.asked[0].title, /Remove Files\?/);
    assert.deepEqual(page.server.posts.at(-1).settings.MCP_SERVERS.map((entry) => entry.id), ['slack']);
    assert.deepEqual(page.opened, ['tools']);
});

// The switch a server was saved with is the loader's reading (mcp_client.setting_flag): a Save that only moves the
// schema pin keeps it, and no older value turns on by JavaScript's truthiness or text (`Boolean('false')`, `String([true])`).
// A value that is no flag (a list, an object) is off and is kept as saved; the switch still writes the owner's choice.
for (const [flag, on, kept = on] of [[true, true], [undefined, false], [false, false], ['false', false], ['0', false], ['True', true],
    ['yes', true], [[true], false, [true]], [{ on: true }, false, { on: true }]]) {
    test(`a pin-only Save keeps a server saved with enabled ${JSON.stringify(flag) ?? 'absent'} ${on ? 'on' : 'off'}`, async (t) => {
        const { enabled: _enabled, ...files } = SERVERS[1];
        const page = await open(t, 'tools/files', { values: { MCP_SERVERS: [SERVERS[0], flag === undefined ? files : { ...files, enabled: flag }] } });
        const card = page.container.querySelector('[data-mcp-card]');
        assert.equal(inside(card, '[data-entry-switch]').getAttribute('aria-checked'), String(on), 'the page shows the switch the loader applies');
        const pin = card.querySelectorAll('[data-mcp-field]').find((node) => node.dataset.mcpField === 'schemas_at_start');
        pin.checked = true;
        await pin.fire('change');
        await page.container.querySelector('[data-editor-save]').fire('click');
        await settle();
        const [post] = page.server.posts;
        assert.equal(post.settings.MCP_SERVERS[1].schemas_at_start, true);
        assert.deepEqual(post.settings.MCP_SERVERS[1].enabled, kept, 'the saved switch as the loader reads it');
        assert.deepEqual(post.settings.MCP_SERVERS[0], SERVERS[0], 'the other entry is untouched');
        const use = inside(page.container.querySelector('[data-mcp-card]'), '[data-entry-switch]');
        use.checked = !on;
        await use.fire('change', { target: use });
        await settle();
        assert.equal(page.server.posts.at(-1).settings.MCP_SERVERS[1].enabled, !on, 'the switch writes the owner\'s choice');
    });
}

test('a server\'s page is drawn again only while it is the page on screen: a read that lands after it was left or covered draws nothing', async (t) => {
    let top = 'tools/files';  // the page Extensions shows on top, '' while another place is shown
    const page = await open(t, 'tools/files', { onScreen: (path) => top === path });
    const card = () => page.container.querySelector('[data-mcp-card]');
    const name = () => card().querySelectorAll('[data-mcp-field]').find((node) => node.dataset.mcpField === 'name').getAttribute('value');
    assert.equal(name(), 'Files');
    const real = page.routes.get('/api/settings');
    const shown = async () => { page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/files', place: 'skills' } })); await settle(); };
    const late = async (away) => {
        const held = deferred();
        page.routes.set('/api/settings', async (url, init = {}) => { if (!init.method) await held.promise; return real(url, init); });
        await shown();  // the page's read starts while it is on screen...
        top = away;     // ...and the owner leaves the place, or a level covers the page, before it lands
        held.resolve();
        await settle();
        page.routes.set('/api/settings', real);
    };
    // Renamed elsewhere; the read lands after the owner left: the form stands as it was drawn.
    page.server.values.MCP_SERVERS[1].name = 'Files (shared)';
    const drawn = card();
    await late('');
    assert.equal(card(), drawn, 'a read that lands after the owner left draws nothing');
    assert.equal(name(), 'Files');
    // Back: the shell says "shown" for this path, and the form is read and drawn.
    top = 'tools/files';
    await shown();
    assert.equal(name(), 'Files (shared)');
    // Covered by another level: the same.
    page.server.values.MCP_SERVERS[1].name = 'Files (team)';
    const again = card();
    await late('tools/files/other');
    assert.equal(card(), again, 'a read that lands under another level draws nothing');
    top = 'tools/files';
    await shown();
    assert.equal(name(), 'Files (team)');
});

test('an open MCP editor keeps its live client ID control across a neighbouring edit and status refreshes', async t => {
    const path = 'tools/slack';
    let top = path;
    const page = await open(t, path, { onScreen: (candidate) => candidate === top });
    const markShown = async () => {
        page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path, place: 'skills' } }));
        await settle();
    };
    const list = new NodeStub();
    const handle = settingsPageFor('tools').mount(list, { path: 'tools', ctx: page.ctx });
    t.after(() => handle.unmount());
    await settle();
    const listState = () => head(list, 'slack').querySelector('[data-mcp-state]').textContent;
    const listSignIn = () => head(list, 'slack').querySelector('[data-entry-sign-in]');
    const lead = () => list.querySelector('[data-mcp-global]').textContent;
    const clientId = (container = page.container) => container.querySelector('[data-mcp-sign-in-client-id]');
    const card = page.container.querySelector('[data-mcp-card]');
    const input = clientId();
    input.closest('details').open = true;
    input.focus();
    input.value = 'fixture-app-id';
    const retained = () => {
        assert.ok(page.container.querySelector('[data-mcp-card]') === card, 'keep the mounted form');
        assert.ok(clientId() === input, 'keep the actual input, not an equivalent replacement');
        assert.ok(page.document.activeElement === input, 'the same input still has focus');
        assert.equal(input.value, 'fixture-app-id');
        assert.equal(input.closest('details').open, true);
    };

    assert.match(listState(), /^3 tools · listed/);
    assert.ok(listSignIn());
    await markShown();  // an ordinary equivalent settings/status read while actively typing
    retained();
    assert.equal(page.handle.unsaved(), false, 'not a settings edit');

    const reads = page.server.reads;
    page.server.values.MCP_SERVERS[1].name = 'Shared files';
    page.server.tokens.MCP_SERVERS = 1;
    await markShown();
    assert.ok(page.server.reads > reads);
    assert.match(head(list, 'files').textContent, /Shared files/, 'the other server really was refreshed');
    retained();
    assert.equal(page.handle.unsaved(), false, 'the ephemeral value is still not a settings edit');

    top = '';
    page.routes.set('/api/mcp/status', () => response({}, 503));
    await refreshStatus();
    assert.equal(lead(), 'MCP status unavailable');
    assert.equal(listState(), 'MCP status unavailable');
    assert.equal(listSignIn(), null);
    top = path;
    await markShown();
    retained();

    const status = (signIn) => response({ enabled: true, sdk_available: true, servers: [{ id: 'slack', enabled: true,
        tool_count: 5, listed_at: '2026-11-18T00:00:00Z', sign_in: signIn }] });
    page.routes.set('/api/mcp/status', () => status({ state: 'not_signed_in', reason: 'expired' }));
    await refreshStatus();
    assert.match(lead(), /^1 server configured, 5 tools discovered/);
    assert.match(listState(), /^5 tools · listed/);
    assert.ok(listSignIn());
    retained();

    // A detached form may still be subscribed while its mount's settings read settles.
    let connected = false;
    Object.defineProperty(page.container, 'isConnected', { get: () => connected });
    page.routes.set('/api/mcp/status', () => status({ state: 'signed_in' }));
    await refreshStatus();
    assert.equal(listSignIn(), null);
    retained();
    connected = true;
    await markShown();
    assert.equal(clientId(), null, 'a changed sign-in shape is drawn when the editor is shown again');

    // Changing this server's saved address starts a new form, even with the same sign-in status.
    page.routes.set('/api/mcp/status', () => status({ state: 'not_signed_in', reason: 'expired' }));
    await refreshStatus();
    const beforeAddressChange = clientId();
    beforeAddressChange.value = 'different-fixture-id';
    page.server.values.MCP_SERVERS[0].url = 'https://services.example.test/slack';
    page.server.tokens.MCP_SERVERS += 1;
    await markShown();
    assert.ok(clientId() !== beforeAddressChange);
    assert.equal(clientId().value || '', '');
    assert.equal(page.container.querySelector('[data-mcp-field="url"]').getAttribute('value'), 'https://services.example.test/slack');

    await typeInto(page.container.querySelector('[data-mcp-field="url"]'), 'https://example.test/edit');
    const discarded = clientId();
    discarded.value = 'discarded-fixture-id';
    await page.container.querySelector('[data-editor-discard]').fire('click');
    assert.ok(clientId() !== discarded, 'an explicit Discard rebuilds the form');
    assert.equal(clientId().value || '', '');

    clientId().value = 'closed-fixture-id';
    page.handle.unmount();
    const fresh = new NodeStub();
    const reopened = await settingsPageFor(path).mount(fresh, { path, ctx: page.ctx });
    t.after(() => reopened.unmount());
    assert.equal(clientId(fresh).value || '', '', 'a new mount does not inherit the old form input');
    assert.deepEqual(page.server.posts, []);
    assert.ok(!page.calls.includes('/api/mcp/sign-in'));
});

test('removing a neighbouring MCP row keeps the open server’s public client ID and focus', async t => {
    const path = 'tools/notes';
    const [archive, notes] = ['archive', 'notes'].map(id => ({ id, name: id, enabled: true,
        transport: 'streamable_http', url: `https://${id}.example.test/mcp` }));
    const page = await open(t, path, { values: { MCP_SERVERS: [archive, notes] } });
    page.routes.set('/api/mcp/status', () => response({ sdk_available: true, enabled: true, servers: [
        { id: 'notes', enabled: true, tool_count: 0, sign_in: { state: 'not_signed_in', reason: 'not_signed_in' } },
    ] }));
    await refreshStatus();
    const card = () => page.container.querySelector('[data-mcp-card]');
    const input = () => card().querySelector('[data-mcp-sign-in-client-id]');
    assert.equal(card().dataset.mcpIndex, '1');
    input().closest('details').open = true;
    input().focus();
    input().value = 'fixture-notes-client';

    page.server.values.MCP_SERVERS.shift();
    page.server.tokens.MCP_SERVERS = 1;
    page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path, place: 'skills' } }));
    await settle();
    assert.equal(card().dataset.mcpIndex, '0', 'the editor is rendered and bound at its current slot');
    assert.equal(card().dataset.entryId, 'notes');
    assert.equal(input().value, 'fixture-notes-client');
    assert.equal(input().closest('details').open, true);
    assert.ok(page.document.activeElement === input(), 'focus is in the current card');
    assert.equal(page.handle.unsaved(), false, 'the client ID is not a settings draft');
    assert.deepEqual(page.server.posts, []);
    assert.ok(page.calls.every(url => ['/api/settings', '/api/mcp/status'].includes(url)));
});

test('a new server is saved as one more entry with an ID, and a taken ID is refused before anything is sent', async (t) => {
    const page = await open(t, 'tools/new');
    const card = page.container.querySelector('[data-mcp-card]');
    const field = (name) => card.querySelectorAll('[data-mcp-field]').find((node) => node.dataset.mcpField === name);
    assert.equal(inside(card, '[data-entry-switch]'), null, 'its on/off is a field of the form');
    const type = async (name, value) => { const input = field(name); input.value = value; await input.fire('input'); };
    await type('name', 'Slack');
    await type('url', 'https://example.com/mcp');
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.equal(page.server.posts.length, 0);
    assert.match(page.container.querySelector('[data-editor-result]').textContent, /Another server already uses the ID slack\./);
    await type('name', 'Git Hub');
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    const [post] = page.server.posts;
    assert.deepEqual(post.settings.MCP_SERVERS.map((entry) => [entry.id, entry.enabled]), [['slack', true], ['files', false], ['git_hub', false]]);
    assert.deepEqual(page.opened, ['tools'], 'the list shows the new head');
    assert.equal(collectMcpSettings().MCP_SERVERS.length, 3);
});

for (const action of ['save', 'add', 'remove']) test(`late MCP ${action} leaves the current entry and its focus alone`, async t => {
    let path = action === 'add' ? 'tools/new' : 'tools/files';
    const page = await open(t, path, { onScreen: candidate => candidate === path });
    if (action === 'save') {
        const name = page.container.querySelector('[data-mcp-field="name"]');
        name.value = 'Local files';
        await name.fire('input');
    }
    if (action === 'add') {
        for (const [field, value] of [['name', 'Inbox'], ['url', 'https://example.test/inbox']]) {
            const input = page.container.querySelector(`[data-mcp-field="${field}"]`);
            input.value = value;
            await input.fire('input');
        }
    }
    const write = deferred(), endpoint = page.routes.get('/api/settings');
    page.routes.set('/api/settings', async (url, init) => {
        if (init?.method === 'POST') await write.promise;
        return endpoint(url, init);
    });
    const button = page.container.querySelector(action === 'remove' ? '[data-editor-remove]' : '[data-editor-save]');
    const pending = button.fire('click', { target: button });
    await settle();
    path = 'tools/slack';
    const next = new NodeStub();
    const handle = await settingsPageFor(path).mount(next, { path, ctx: page.ctx });
    t.after(() => handle.unmount());
    const input = next.querySelector('[data-mcp-field="name"]');
    if (action !== 'remove') {
        input.value = 'My working draft';
        await input.fire('input');
    }
    input.focus();
    write.resolve();
    await pending;
    await settle();
    assert.equal(page.server.posts.length, 1);
    assert.deepEqual(page.opened, []);
    assert.equal(next.querySelector('[data-editor-result]').textContent, '');
    assert.equal(page.document.activeElement, input);
    assert.equal(next.querySelector('[data-mcp-field="name"]'), input);
    if (action !== 'remove') assert.equal(input.value, 'My working draft');
    if (action === 'remove') return;
    // The owner's own Discard releases this page's draft, so no typed form outlives the test.
    await next.querySelector('[data-editor-discard]').fire('click');
    await settle();
    assert.equal(next.querySelector('[data-mcp-field="name"]').getAttribute('value'), 'Slack');
});

// Two windows over one settings server: this page's Save can be held on its way, and its reads answer as the backend's
// do, a stored header value masked. Every value is an inert local fixture string.
const MASK = '***set***';
function sharedSettings(page) {
    const endpoint = page.routes.get('/api/settings');
    const gate = { held: null };
    page.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method === 'POST' && gate.held) await gate.held.promise;
        const answer = await endpoint(url, init);
        if (init.method === 'POST') return answer;
        const data = await answer.json();
        for (const entry of data.MCP_SERVERS || []) {
            for (const name of Object.keys(entry?.headers || {})) if (entry.headers[name]) entry.headers[name] = MASK;
        }
        return response(data);
    });
    return gate;
}
const typeInto = async (input, text) => { input.value = text; await input.fire('input'); };

test('a header value one Save stored is kept, not sent again, when another row was typed while that Save was on its way', async (t) => {
    const docs = { id: 'docs', name: 'Docs', enabled: true, transport: 'streamable_http', url: 'https://docs.example.test/mcp',
        headers: { 'X-A': MASK, 'X-B': MASK } };
    const page = await open(t, 'tools/docs', { values: { MCP_SERVERS: [docs] } });
    const gate = sharedSettings(page);
    const value = (n) => page.container.querySelectorAll('[data-mcp-header-row]')[n].querySelector('[data-mcp-header-field="value"]');
    const result = () => page.container.querySelector('[data-editor-result]').textContent;
    await typeInto(value(0), 'synthetic-a');
    gate.held = deferred();
    const pending = page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    await typeInto(value(1), 'synthetic-b');  // the other row, while the Save is on its way
    gate.held.resolve();
    gate.held = null;
    await pending;
    await settle();
    assert.deepEqual(page.server.posts[0].settings.MCP_SERVERS[0].headers, { 'X-A': 'synthetic-a', 'X-B': MASK });
    assert.match(result(), /latest edits are unsaved/);
    assert.deepEqual([value(0).getAttribute('value'), value(1).getAttribute('value')], [MASK, 'synthetic-b'],
        'the stored row now shows its mask; the row typed meanwhile keeps its draft');
    // Another window replaces X-A; its masked read looks the same. The next Save keeps whatever X-A now holds.
    page.server.values.MCP_SERVERS[0].headers['X-A'] = 'other-window-a';
    page.server.tokens.MCP_SERVERS += 1;
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.equal(page.asked.length, 1, 'the newer list cannot identify which masked header changed');
    assert.equal(page.server.posts.length, 2);
    assert.deepEqual(page.server.posts[1].settings.MCP_SERVERS[0].headers, { 'X-A': MASK, 'X-B': 'synthetic-b' });
    assert.deepEqual(page.server.posts[1].precondition, { MCP_SERVERS: 'MCP_SERVERS@2' });
    assert.equal(result(), 'Saved');
    // A Save that sent a typed value is stored, but its answer is lost: the form is held, never sent again for
    // another field, until Discard loads what the server holds.
    await typeInto(value(0), 'synthetic-a2');
    page.server.answers.push((settings) => {
        page.server.values.MCP_SERVERS = structuredClone(settings.MCP_SERVERS);
        page.server.tokens.MCP_SERVERS += 1;
        return response({ error: 'reply lost' }, 502);
    });
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.match(result(), /^Not confirmed: this Save may have been stored\. Your edits are kept here/);
    await typeInto(page.container.querySelector('[data-mcp-field="url"]'), 'https://docs.example.test/v2');
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.equal(page.server.posts.length, 3, 'the literal is not sent again');
    assert.match(result(), /^Not confirmed/);
    await page.container.querySelector('[data-editor-discard]').fire('click');
    await settle();
    assert.equal(value(0).getAttribute('value'), MASK);
});

for (const tokenAvailable of [true, false]) {
    test(`clearing an opaque header asks about the observed list, version available: ${tokenAvailable}`, async t => {
        const docs = { id: 'docs', name: 'Docs', url: 'https://docs.example.test', headers: { Mode: MASK } };
        const page = await open(t, 'tools/docs', { values: { MCP_SERVERS: [docs] }, meta: tokenAvailable ? {} : { tokens: {} } });
        sharedSettings(page);
        const save = () => page.container.querySelector('[data-editor-save]').fire('click');
        await page.container.querySelector('[data-mcp-header-clear]').fire('click');
        page.server.values.MCP_SERVERS[0].headers.Mode = 'external-mode';
        page.server.tokens.MCP_SERVERS = 1;
        page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/docs' } }));
        await settle();
        const questions = [];
        page.ctx.ask = async question => { questions.push(question); return false; };
        await save();
        await settle();
        assert.equal(questions.length, 1);
        assert.match(questions[0].body, tokenAvailable ? /list changed/ : /version is unavailable/);
        assert.equal(page.server.posts.length, 0);
        assert.equal(page.container.querySelector('[data-mcp-header-field="value"]').value, '');
        page.ctx.ask = async () => {
            if (tokenAvailable) page.server.tokens.MCP_SERVERS = 2;  // a third edit during confirmation
            return true;
        };
        await save();
        await settle();
        assert.equal(page.server.posts.length, 1);
        const [post] = page.server.posts;
        assert.equal(post.settings.MCP_SERVERS[0].headers.Mode, '');
        if (tokenAvailable) {
            assert.deepEqual(post.precondition, { MCP_SERVERS: 'MCP_SERVERS@1' });
            assert.equal(page.server.values.MCP_SERVERS[0].headers.Mode, 'external-mode');
            assert.match(page.container.querySelector('[data-editor-result]').textContent, /Not saved/);
            await page.container.querySelector('[data-editor-discard]').fire('click');
        } else {
            assert.equal(post.precondition, undefined);
            assert.equal(page.server.values.MCP_SERVERS[0].headers.Mode, '');
        }
    });
}

for (const newer of [true, false]) {
    test(`no_changes settles the submitted row to its mask, newer typing: ${newer}`, async t => {
        const docs = { id: 'docs', name: 'Docs', url: 'https://docs.example.test', headers: { Mode: MASK, Colour: MASK } };
        const page = await open(t, 'tools/docs', { values: { MCP_SERVERS: [docs] } });
        const gate = sharedSettings(page);
        page.server.values.MCP_SERVERS[0].headers.Mode = 'plain';
        const values = () => page.container.querySelectorAll('[data-mcp-header-field="value"]');
        const save = () => page.container.querySelector('[data-editor-save]').fire('click');
        await typeInto(values()[0], 'plain');
        page.server.answers.push(() => response({ status: 'saved', no_changes: true, changes: {} }));
        gate.held = deferred();
        await save();
        await settle();
        if (newer) await typeInto(values()[1], 'green');
        gate.held.resolve();
        gate.held = null;
        await settle();
        assert.equal(values()[0].getAttribute('value'), MASK);
        assert.equal(page.handle.unsaved(), newer);
        const result = page.container.querySelector('[data-editor-result]').textContent;
        if (newer) {
            assert.match(result, /latest edits are unsaved/);
            assert.equal(values()[1].getAttribute('value'), 'green');
            await save();
            await settle();
            assert.deepEqual(page.server.posts[1].settings.MCP_SERVERS[0].headers, { Mode: MASK, Colour: 'green' });
        } else assert.equal(result, 'Already saved.');
    });
}

test('Discard waits for the same Save after returning to the server and then loads the stored address', async t => {
    let path = 'tools/slack';
    const page = await open(t, path, { onScreen: candidate => path === candidate });
    const gate = sharedSettings(page);
    const first = 'https://docs.example.test/first';
    await typeInto(page.container.querySelector('[data-mcp-field="url"]'), first);
    gate.held = deferred();
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.equal(page.container.querySelector('[data-editor-discard]').disabled, true);
    path = 'tools/files';
    const away = await settingsPageFor(path).mount(new NodeStub(), { path, ctx: page.ctx });
    t.after(() => away.unmount());
    path = 'tools/slack';
    page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
    await settle();
    const field = () => page.container.querySelector('[data-mcp-field="url"]');
    const discard = () => page.container.querySelector('[data-editor-discard]');
    assert.equal(discard().disabled, true);
    await discard().fire('click');
    const second = 'https://docs.example.test/second';
    await typeInto(field(), second);
    gate.held.resolve();
    gate.held = null;
    await settle();
    assert.equal(field().getAttribute('value'), second);
    assert.equal(page.server.values.MCP_SERVERS[0].url, first);
    assert.equal(discard().disabled, false);
    await discard().fire('click');
    assert.equal(field().getAttribute('value'), first);
    assert.equal(page.handle.unsaved(), false);
    assert.equal(page.server.posts.length, 1);
});

for (const body of ['invalid JSON', 'missing receipt']) test(`an address save with ${body} stays unknown through a failed Discard`, async t => {
    const page = await open(t, 'tools/slack');
    const endpoint = page.routes.get('/api/settings');
    const save = () => page.container.querySelector('[data-editor-save]').fire('click');
    const discard = () => page.container.querySelector('[data-editor-discard]').fire('click');
    const url = () => page.container.querySelector('[data-mcp-field="url"]');
    const result = () => page.container.querySelector('[data-editor-result]').textContent;
    const address = 'https://edited.example.test';
    await typeInto(url(), address);
    page.server.answers.push(settings => {
        page.server.values.MCP_SERVERS = structuredClone(settings.MCP_SERVERS);
        return body === 'invalid JSON' ? { ok: true, status: 200, json: async () => { throw new SyntaxError(); } }
            : response({ unexpected: true });
    });
    await save();
    await settle();
    assert.match(result(), /^Not confirmed/);
    await typeInto(url(), 'https://newer.example.test');
    await save();
    await settle();
    assert.equal(page.server.posts.length, 1);
    page.routes.set('/api/settings', async () => response({ error: 'temporarily unavailable' }, 503));
    await discard();
    assert.match(result(), /Press Discard changes again/);
    assert.equal(page.handle.unsaved(), true);
    assert.equal(url().value, 'https://newer.example.test');
    page.routes.set('/api/settings', endpoint);
    await discard();
    assert.equal(url().getAttribute('value'), address);
    assert.equal(result(), 'Current settings loaded.');
    assert.equal(page.handle.unsaved(), false);
    assert.equal(page.server.posts.length, 1);
});

const HELD = /^Not saved: the server list changed elsewhere\. Your edits are kept here, unsaved; discard them/;

for (const [how, change] of [['save', 'renamed'], ['save', 'removed'], ['read', 'renamed'], ['read', 'removed']]) {
    test(`a typed form whose server was ${change} in another window is kept after a ${how} until Discard`, async (t) => {
        const page = await open(t, 'tools/files');
        sharedSettings(page);
        const name = page.container.querySelector('[data-mcp-field="name"]');
        const discard = page.container.querySelector('[data-editor-discard]');
        const result = () => page.container.querySelector('[data-editor-result]').textContent;
        await typeInto(name, 'Local files');
        if (change === 'renamed') page.server.values.MCP_SERVERS[1].name = 'Files (other window)';
        else page.server.values.MCP_SERVERS.pop();
        page.server.tokens.MCP_SERVERS = 1;
        try {
            if (how === 'save') await page.container.querySelector('[data-editor-save]').fire('click');
            else page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/files' } }));
            await settle();
            assert.equal(page.server.posts.length, 0, 'nothing is written over the other window');
            assert.equal(page.container.querySelector('[data-mcp-field="name"]'), name, 'the form is not drawn again');
            assert.equal(name.value, 'Local files');
            assert.match(result(), HELD);
            assert.equal(discard.hasAttribute('hidden'), false);
            const toggle = page.container.querySelector('[data-entry-switch]');
            const remove = page.container.querySelector('[data-editor-remove]');
            for (const control of [toggle, remove, page.container.querySelector('[data-mcp-test]'), page.container.querySelector('[data-mcp-refresh]')]) {
                assert.equal(control.disabled, true, 'a held form has no action on a saved entry');
            }
            await toggle.fire('change', { target: toggle });
            await remove.fire('click', { target: remove });
            await page.container.querySelector('[data-editor-save]').fire('click');
            await settle();
            assert.equal(page.asked.length, 0);
            assert.equal(page.server.posts.length, 0, 'Save waits for Discard; it never retries with the newer list');
            assert.match(result(), HELD);
        } finally {
            await discard.fire('click');  // the module's held identity never outlives this test
            await settle();
        }
        if (change === 'renamed') {
            assert.equal(page.container.querySelector('[data-mcp-field="name"]').getAttribute('value'), 'Files (other window)');
            assert.equal(result(), 'Current settings loaded.');
        } else assert.match(page.container.textContent, /no longer on the list/);
    });
}

for (const typedMeanwhile of [false, true]) {
    test(`a Save refused with a 409 holds the form as typed until Discard${typedMeanwhile ? ', with the typing done while it was refused' : ''}`, async (t) => {
        const page = await open(t, 'tools/files');
        const gate = sharedSettings(page);
        const name = page.container.querySelector('[data-mcp-field="name"]');
        const discard = page.container.querySelector('[data-editor-discard]');
        const result = () => page.container.querySelector('[data-editor-result]').textContent;
        const latest = typedMeanwhile ? 'Local files 2' : 'Local files';
        await typeInto(name, 'Local files');
        // Another window writes the list between this page's read and its write; this entry still reads the same.
        page.server.answers.push(() => {
            page.server.values.MCP_SERVERS[0].name = 'Slack (other window)';
            page.server.tokens.MCP_SERVERS = 1;
            return response({ saved: false, code: 'settings_changed_elsewhere', error: 'MCP_SERVERS changed' }, 409);
        });
        try {
            gate.held = deferred();
            const pending = page.container.querySelector('[data-editor-save]').fire('click');
            await settle();
            if (typedMeanwhile) await typeInto(name, latest);
            gate.held.resolve();
            gate.held = null;
            await pending;
            await settle();
            assert.equal(page.container.querySelector('[data-mcp-field="name"]'), name, 'the form is not drawn again');
            assert.equal(name.value, latest);
            assert.match(result(), HELD);
            assert.equal(discard.hasAttribute('hidden'), false);
            // Neither another Save nor a later read that looks like the old entry releases it.
            await page.container.querySelector('[data-editor-save]').fire('click');
            page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/files' } }));
            await settle();
            assert.equal(page.server.posts.length, 1, 'one refused write and no second one');
            assert.equal(page.container.querySelector('[data-mcp-field="name"]'), name);
            assert.equal(name.value, latest);
            assert.match(result(), HELD);
        } finally {
            await discard.fire('click');
            await settle();
        }
        assert.equal(page.container.querySelector('[data-mcp-field="name"]').getAttribute('value'), 'Files');
        assert.equal(result(), 'Current settings loaded.');
        assert.equal(page.server.posts.length, 1);
        // A clean form refused the same way stays clean: it is read again and says so, nothing is held.
        page.server.answers.push(() => {
            page.server.values.MCP_SERVERS[1].command = 'npx-other';
            page.server.tokens.MCP_SERVERS = 2;
            return response({ saved: false, code: 'settings_changed_elsewhere', error: 'MCP_SERVERS changed' }, 409);
        });
        await page.container.querySelector('[data-editor-save]').fire('click');
        await settle();
        assert.equal(page.server.posts.length, 2);
        assert.equal(result(), 'Changed on another device. This is the current value.');
        assert.equal(page.container.querySelector('[data-mcp-field="command"]').getAttribute('value'), 'npx-other');
        assert.equal(page.container.querySelector('[data-editor-discard]').hasAttribute('hidden'), true);
    });
}

test('a new server refused with a 409 keeps its form and its Discard; the page of its ID shows the server saved there', async (t) => {
    const page = await open(t, 'tools/new');
    const field = (name) => page.container.querySelector(`[data-mcp-field="${name}"]`);
    const result = () => page.container.querySelector('[data-editor-result]').textContent;
    await typeInto(field('name'), 'Inbox');
    await typeInto(field('url'), 'https://inbox.example.test/mcp');
    page.server.answers.push(() => {  // another window adds a server of the same ID first
        page.server.values.MCP_SERVERS.push({ id: 'inbox', name: 'Inbox (other window)', enabled: false, transport: 'stdio', command: 'inbox' });
        page.server.tokens.MCP_SERVERS = 1;
        return response({ saved: false, code: 'settings_changed_elsewhere', error: 'MCP_SERVERS changed' }, 409);
    });
    const discard = page.container.querySelector('[data-editor-remove]');
    try {
        await page.container.querySelector('[data-editor-save]').fire('click');
        await settle();
        assert.equal(field('name').value, 'Inbox');
        assert.match(result(), HELD);
        await page.container.querySelector('[data-editor-save]').fire('click');
        await settle();
        assert.equal(page.server.posts.length, 1, 'Save waits for Discard');
        assert.equal(discard.textContent, 'Discard');
        // The page of that very ID opens the server saved there, never this unsaved form.
        const saved = new NodeStub();
        const handle = await settingsPageFor('tools/inbox').mount(saved, { path: 'tools/inbox', ctx: page.ctx });
        t.after(() => handle.unmount());
        await settle();
        assert.equal(saved.querySelector('[data-mcp-field="name"]').getAttribute('value'), 'Inbox (other window)');
        assert.equal(field('name').value, 'Inbox');
    } finally {
        await discard.fire('click');
        await settle();
    }
    assert.deepEqual(page.opened, ['tools']);
});

test('a form kept for a server removed elsewhere stays reachable from the list and is not replaced by a new server of its ID', async (t) => {
    const page = await open(t, 'tools/files');
    const name = page.container.querySelector('[data-mcp-field="name"]');
    const discard = page.container.querySelector('[data-editor-discard]');
    await typeInto(name, 'Local files');
    page.server.values.MCP_SERVERS.pop();
    page.server.tokens.MCP_SERVERS = 1;
    page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/files' } }));
    await settle();
    const mount = async (path) => {
        const container = new NodeStub();
        const handle = await settingsPageFor(path).mount(container, { path, ctx: page.ctx });
        t.after(() => handle.unmount());
        await settle();
        return container;
    };
    const fresh = await mount('tools/new');
    const newDiscard = fresh.querySelector('[data-editor-remove]');
    try {
        // The list offers one opener for the kept form: its typed name, no switch, and it opens that server's page.
        const list = await mount('tools');
        const kept = head(list, 'files');
        assert.match(kept.textContent, /Local files.*Unsaved changes · not on the saved list/s);
        assert.equal(inside(kept, '[data-entry-switch]'), null);
        await list.fire('click', { target: inside(kept, '[data-entry-open]') });
        await settle();
        assert.deepEqual(page.opened, ['tools/files']);
        // A new server under the same ID is refused before anything is sent; the kept form is untouched.
        await typeInto(fresh.querySelector('[data-mcp-field="name"]'), 'Files');
        await typeInto(fresh.querySelector('[data-mcp-field="url"]'), 'https://files.example.test/mcp');
        await fresh.querySelector('[data-editor-save]').fire('click');
        await settle();
        assert.equal(page.server.posts.length, 0);
        assert.match(fresh.querySelector('[data-editor-result]').textContent, /Unsaved changes are kept for the ID files\. Open them from the list and discard them first\./);
        assert.equal(name.value, 'Local files');
    } finally {
        await newDiscard.fire('click');
        await discard.fire('click');
        await settle();
    }
});

// Which endpoint each key went to. Expected routes below are the contract, not the production routing predicate.
const routed = (server) => ({ checker: server.checker.flatMap((post) => Object.keys(post.settings)).sort(),
    generic: server.posts.flatMap((post) => Object.keys(post.settings)).sort() });
const slotOf = (name) => contract.modelSlots.find((slot) => slot.slot === name);
const entryOf = (slot, changes = {}) => ({ slot: slotOf(slot), value: `openai::new-${slot}`, account: 'acct-new', context: 32000, processing: 'fast', local: true, ...changes });

test('a role\'s Save sends one guarded request through its owner or generic writer', async (t) => {
    const options = [MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY, MODEL_PROCESSING_PREFERENCES_KEY];
    const expected = {
        main: [[...options, 'OUROBOROS_MODEL', 'USE_LOCAL_MAIN'], []],
        light: [[...options, 'OUROBOROS_MODEL_LIGHT', 'USE_LOCAL_LIGHT'], []],
        safety: [[...options, 'OUROBOROS_MODEL_SAFETY'], []],
        vision: [[...options, 'OUROBOROS_MODEL_VISION'], []],
        consciousness: [[...options, 'OUROBOROS_MODEL_CONSCIOUSNESS', 'USE_LOCAL_CONSCIOUSNESS'], []],
        fallback: [[], [...options, 'OUROBOROS_MODEL_FALLBACKS', 'USE_LOCAL_FALLBACK']],
    };
    for (const [slot, [checker, generic]] of Object.entries(expected)) {
        forgetSettingRows();
        const env = setup(t);
        const server = fakeServer(env.routes);
        const fresh = await readSettings();
        const body = roleBody(fresh, entryOf(slot), 0, fallbackState(fresh));
        const before = structuredClone(fresh);
        const outcome = await writeModelKeys(`models:${slot}`, body, fresh);
        assert.equal(outcome.state, 'saved', slot);
        assert.deepEqual(routed(server), { checker: [...checker].sort(), generic: [...generic].sort() }, slot);
        assert.deepEqual([server.checker.length, server.posts.length], [Number(Boolean(checker.length)), Number(Boolean(generic.length))], slot);
        for (const { settings, precondition } of [...server.checker, ...server.posts]) {
            assert.deepEqual(precondition, Object.fromEntries(Object.keys(settings).map(key => [key, before._meta.tokens[key]])), slot);
        }
    }
    // Every key of the checker has a role that writes it here (the roster is the Agents page's,
    // and Second check has its own page under Permissions and checks › Second check).
    const written = ['main', 'light', 'safety'].flatMap((slot) => Object.keys(roleBody(VALUES, entryOf(slot))));
    assert.deepEqual(SAFETY_MODEL_KEYS.filter((key) => !written.includes(key)), [
        'OUROBOROS_MODEL_SAFETY_RECHECK',
        'OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT',
        'OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING',
        'OUROBOROS_SUBAGENTS',
    ]);
    // A map whose change reaches another role's entry is the checker's, whatever its fallbacks' entry does.
    const read = { [MODEL_CONTEXT_KEY]: { light: 64000, fallback: [0, 128000] } };
    assert.deepEqual([{ light: 64000, fallback: [128000, 0] }, { light: 0, fallback: [128000, 0] }, { light: 64000 }]
        .map((map) => fallbackEntryOnly(MODEL_CONTEXT_KEY, map, read[MODEL_CONTEXT_KEY])), [true, false, true]);
    assert.equal(fallbackEntryOnly(MODEL_CONTEXT_KEY, { light: 64000, main: 32000, fallback: [1] }, { main: 32000, light: 64000 }), true,
        'map member order cannot send a fallback-only change to the checker');
    assert.equal(fallbackEntryOnly('OUROBOROS_MODEL', 'openai::a', 'openai::b'), false, 'never a role\'s own key');
    // The rows of those keys name their writer; the Save in the page is this function.
    for (const row of [...ROWS, ...HAND_WRITTEN].filter((each) => each.keys.some((key) => SAFETY_MODEL_KEYS.includes(key)))) {
        assert.ok(row.keys.every((key) => SAFETY_MODEL_KEYS.includes(key)), `${row.id}: checker keys stand in rows of their own`);
        assert.equal(row.writer, 'checker', row.id);
    }
    const source = readFileSync(new URL('../modules/settings_models.js', import.meta.url), 'utf8');
    assert.doesNotMatch(source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, ''), /saveSettings\(|saveCheckerSettings\(|\/api\/owner\//);
    assert.match(source, /writeModelKeys\(path, body, fresh/, 'the queue belongs to the mounted editor path');
});

test('a role\'s page reads the catalogue when it opens and when it is shown again; opening and its own "shown" are one read', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    fakeServer(env.routes);
    const path = 'models/role/main';
    const ctx = { readSettings, openSettings: () => true, state: { activePage: 'settings', settingsPath: path }, ask: async () => true };
    const reads = () => env.calls.filter((url) => url === '/api/model-catalog?view=sources').length;
    const shown = (to) => env.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: to } });
    const handle = await settingsPageFor(path).mount(new NodeStub(), { path, row: '', ctx });
    t.after(() => handle?.unmount?.());
    shown(path);  // the shell says "shown" as it opens the page
    await settle();
    assert.equal(reads(), 1, 'opening and its "shown" are one read');
    shown('models');
    await settle();
    assert.equal(reads(), 1, 'the showing of another page reads nothing');
    shown(path);
    await settle();
    assert.equal(reads(), 2, 'shown again (a return, a reconnect), the page catches the catalogue up');
    let release;
    env.routes.set('/api/model-catalog?view=sources', () => new Promise(resolve => { release = resolve; }));
    shown(path);
    await settle();
    const settingsReads = () => env.calls.filter(url => url === '/api/settings').length;
    const before = settingsReads();
    shown(path);
    await settle();
    assert.ok(settingsReads() > before, 'a pending descriptor cannot block the new settings document');
    release(response({ items: [], model_sources: [], errors: [] }));
    assert.equal(handle.unsaved(), false, 'nothing is typed: the shell lets the page go when it is left');
});

test('one entry of a per-role map changes and every other role\'s entry stays as the fresh read has it', async (t) => {
    const fresh = structuredClone(VALUES);
    const vision = roleBody(fresh, entryOf('vision', { account: 'studio-09', context: 0, processing: '' }));
    assert.deepEqual(vision[MODEL_ACCOUNTS_KEY], { main: 'studio-01', vision: 'studio-09' });
    assert.ok(!Object.hasOwn(vision, MODEL_CONTEXT_KEY), 'a map with no entry for the role and nothing to add is not written');
    assert.ok(!Object.hasOwn(vision, MODEL_PROCESSING_PREFERENCES_KEY));
    const light = roleBody(fresh, entryOf('light', { account: '', context: 0, processing: 'fast' }));
    assert.deepEqual(light[MODEL_CONTEXT_KEY], { light: 0, fallback: [0, 128000, 0] }, 'a cleared window keeps the other roles\' windows');
    assert.deepEqual(light[MODEL_PROCESSING_PREFERENCES_KEY], { consciousness: 'economy', light: 'fast' });
    // Only what differs from the read is sent: an unchanged role writes nothing.
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes);
    const read = await readSettings();
    const same = roleBody(read, { slot: slotOf('main'), value: VALUES.OUROBOROS_MODEL, account: 'studio-01', context: 0, processing: '', local: false });
    assert.equal((await writeModelKeys('models:main', same, read)).state, 'unchanged');
    assert.deepEqual([server.posts.length, server.checker.length], [0, 0]);
    // Another device changed the map after the read: the write is refused, not merged over.
    server.tokens[MODEL_ACCOUNTS_KEY] = 7;
    const stale = await writeModelKeys('models:vision', roleBody(read, entryOf('vision')), read);
    assert.equal(stale.state, 'changed_elsewhere');
    assert.deepEqual(server.values[MODEL_ACCOUNTS_KEY], VALUES[MODEL_ACCOUNTS_KEY]);
});

test('Models refuses a Vision window edited for another source, but protects a same-source update at write time', async (t) => {
    const role = 'OUROBOROS_MODEL_VISION';
    const page = await mainPage(t, { [role]: 'openai::gpt-old' }, { path: 'models/role/vision' });
    const windowOf = () => page.container.querySelector('[data-model-role-context]');
    await typeWindow(page, '65000');
    page.elsewhere(role, 'anthropic::claude-other');
    await page.save();
    assert.deepEqual([page.server.posts.length, page.server.checker.length], [0, 0]);
    assert.match(page.result(), /another source.*Discard changes/);
    assert.equal(windowOf().value, '65000');
    assert.equal(page.container.querySelector('[data-editor-discard]').hasAttribute('hidden'), false);

    await page.press(page.container.querySelector('[data-editor-discard]'));
    await typeWindow(page, '96000');
    page.elsewhere(role, 'anthropic::claude-new');
    await page.save();
    const written = [...page.server.posts, ...page.server.checker].at(-1);
    assert.deepEqual(Object.keys(written.settings), [MODEL_CONTEXT_KEY]);
    assert.deepEqual(page.server.wire.at(-1).settings, { [MODEL_CONTEXT_KEY]: { vision: 96000 } });
    assert.equal(page.server.wire.at(-1).role_options, 'vision');
    assert.equal(page.server.values[MODEL_CONTEXT_KEY].light, 64000);
    assert.equal(written.precondition[role], `${role}@2`);
    assert.equal(page.server.values[role], 'anthropic::claude-new');
    assert.equal(page.server.values[MODEL_CONTEXT_KEY].vision, 96000);
});

test('a scoped Vision option refuses on an older Settings server instead of replacing the whole map', async (t) => {
    const page = await mainPage(t, { [MODEL_CONTEXT_KEY]: { main: 32000 } },
        { path: 'models/role/vision', meta: { role_options_saved: undefined } });
    await typeWindow(page, '64000');
    await page.save();
    assert.deepEqual(page.server.wire, []);
    assert.deepEqual(page.server.values[MODEL_CONTEXT_KEY], { main: 32000 });
    assert.equal(page.handle.unsaved(), true);
});

test('a refreshed inherited Vision draft keeps its window on the source the owner edited', async (t) => {
    const main = 'OUROBOROS_MODEL', path = 'models/role/vision';
    const page = await mainPage(t, { [main]: 'openai::gpt-original' }, { path });
    const field = page.container.querySelector('[data-model-role-context]');
    await typeWindow(page, '65000');
    const shown = async () => {
        page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path } });
        await settle();
    };
    page.elsewhere(main, 'anthropic::claude-other');
    await shown();  // leave and return: the GET has finished before the owner presses Save
    assert.equal(settingsSnapshot()[main], 'anthropic::claude-other');
    await page.save();
    assert.deepEqual([page.server.posts, page.server.checker], [[], []]);
    assert.match(page.result(), /another source.*Discard changes/);
    assert.strictEqual(page.container.querySelector('[data-model-role-context]'), field);
    assert.equal(field.value, '65000');

    await page.press(page.container.querySelector('[data-editor-discard]'));
    assert.equal(page.handle.unsaved(), false);
    await typeWindow(page, '96000');
    page.elsewhere(main, 'anthropic::claude-new');
    await shown();
    await page.save();
    const [write] = page.server.checker;
    assert.deepEqual(Object.keys(write.settings), [MODEL_CONTEXT_KEY]);
    assert.equal(write.precondition[main], `${main}@2`);
    assert.equal(page.server.values[main], 'anthropic::claude-new');
    assert.equal(page.server.values[MODEL_CONTEXT_KEY].vision, 96000);
});

test('an explicit Vision route pick after refresh lets the owner choose a window for the new source', async (t) => {
    const main = 'OUROBOROS_MODEL', role = 'OUROBOROS_MODEL_VISION', path = 'models/role/vision';
    const page = await mainPage(t, { [main]: 'openai::gpt-original', [MODEL_ACCOUNTS_KEY]: {} }, { path });
    await typeWindow(page, '65000');
    page.elsewhere(main, 'anthropic::claude-other');
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path } });
    await settle();
    await page.type('anthropic::claude-vision');
    assert.equal(page.container.querySelector('[data-model-role-context]').value, '', 'the OpenAI draft did not follow the pick');
    await typeWindow(page, '96000');
    await page.save();
    assert.equal(page.server.values[role], 'anthropic::claude-vision');
    assert.equal(page.server.values[MODEL_CONTEXT_KEY].vision, 96000);
    assert.equal(page.handle.unsaved(), false);
});

test('Web search saves only what the owner changed: the source or the model chosen elsewhere meanwhile stays', async (t) => {
    const page = await open(t, 'models/role/websearch');
    const [source, model] = ['#s-websearch-source', '#s-websearch-model'].map((selector) => page.container.querySelector(selector));
    const save = async () => page.press(page.container.querySelector('[data-editor-save]'));
    const elsewhere = (key, value) => { page.server.values[key] = value; page.server.tokens[key] = (page.server.tokens[key] || 0) + 1; };
    // The model typed; the source moves elsewhere before Save: only the model is written, and the page shows the source.
    model.value = 'gpt-search';
    await model.fire('input', { target: model });
    elsewhere('OUROBOROS_WEBSEARCH_BACKEND', 'openrouter');
    await save();
    assert.deepEqual(page.server.posts.map((post) => post.settings), [{ OUROBOROS_WEBSEARCH_MODEL: 'gpt-search' }]);
    assert.equal(page.server.posts[0].precondition.OUROBOROS_WEBSEARCH_BACKEND, 'OUROBOROS_WEBSEARCH_BACKEND@1');
    assert.deepEqual([page.server.values.OUROBOROS_WEBSEARCH_BACKEND, source.value], ['openrouter', 'openrouter']);
    // The source chosen; the model moves elsewhere: only the source is written, and the other model stays.
    source.value = 'ddgs';
    await source.fire('change', { target: source });
    elsewhere('OUROBOROS_WEBSEARCH_MODEL', 'gpt-other');
    await save();
    assert.deepEqual(page.server.posts.at(-1).settings, { OUROBOROS_WEBSEARCH_BACKEND: 'ddgs' });
    assert.equal(page.server.posts.at(-1).precondition.OUROBOROS_WEBSEARCH_MODEL, 'OUROBOROS_WEBSEARCH_MODEL@2');
    assert.deepEqual([page.server.values.OUROBOROS_WEBSEARCH_MODEL, model.value], ['gpt-other', 'gpt-other']);
    // Nothing changed since the read: nothing is sent.
    await save();
    assert.equal(page.server.posts.length, 2);
    assert.equal(page.container.querySelector('[data-editor-result]').textContent, 'Nothing to save.');
});

test('Web search retains a routed draft that no longer fits the source saved elsewhere, including after the Save read', async (t) => {
    const backend = 'OUROBOROS_WEBSEARCH_BACKEND', selected = 'OUROBOROS_WEBSEARCH_MODEL';
    const page = await open(t, 'models/role/websearch', { values: { [backend]: 'anthropic' } });
    const [source, model, save, discard, result] = ['#s-websearch-source', '#s-websearch-model', '[data-editor-save]',
        '[data-editor-discard]', '[data-editor-result]'].map(selector => page.container.querySelector(selector));
    const type = async () => { model.value = 'claude-new'; await model.fire('input', { target: model }); };
    const move = value => { page.server.values[backend] = value; page.server.tokens[backend] = (page.server.tokens[backend] || 0) + 1; };
    const kept = () => {
        assert.deepEqual([source.value, model.value, page.handle.unsaved(), discard.hidden], ['anthropic', 'claude-new', true, false]);
        assert.match(result.textContent, /Not saved.*another device/);
        assert.equal(page.server.values[selected], '');
    };
    await type();
    move('openai');
    await page.press(save);
    kept();
    assert.deepEqual(page.server.posts, [], 'refused before sending the incompatible combined fields');
    move('anthropic');
    await page.press(discard);
    await type();
    const settings = page.routes.get('/api/settings');
    page.routes.set('/api/settings', (url, init = {}) => {
        if (init.method === 'POST') move('openai');  // follows the fresh GET, precedes the locked write
        return settings(url, init);
    });
    await page.press(save);
    kept();
    assert.deepEqual(page.server.posts, [{ settings: { [selected]: 'anthropic::claude-new' },
        precondition: { [selected]: `${selected}@0`, [backend]: `${backend}@2` } }]);
    assert.equal(page.server.values[backend], 'openai');
    page.routes.set('/api/settings', settings);
    move('auto');
    await page.press(save);
    assert.deepEqual([page.server.values[backend], page.server.values[selected], page.handle.unsaved()],
        ['auto', 'anthropic::claude-new', false], 'Auto can use the explicitly routed model; only Model lands');
});

test('Web search saves a later Source change without respelling the just-saved Anthropic model', async (t) => {
    const backend = 'OUROBOROS_WEBSEARCH_BACKEND', modelKey = 'OUROBOROS_WEBSEARCH_MODEL';
    const page = await open(t, 'models/role/websearch', { values: { [backend]: 'anthropic' } });
    const [source, model, save] = ['#s-websearch-source', '#s-websearch-model', '[data-editor-save]'].map(selector => page.container.querySelector(selector));
    model.value = 'claude-new';
    await model.fire('input', { target: model });
    const reply = holdNext(page, 'POST');
    const first = page.press(save);
    await settle();
    source.value = 'auto';
    await source.fire('change', { target: source });
    reply.resolve();
    await first;
    assert.equal(page.handle.unsaved(), true);
    await page.press(save);
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [modelKey]: 'anthropic::claude-new' }, { [backend]: 'auto' }]);
    assert.equal(page.server.values[modelKey], 'anthropic::claude-new');
});

test('Web search retains a new Source if the model saved elsewhere needs a different source', async (t) => {
    const backend = 'OUROBOROS_WEBSEARCH_BACKEND', selected = 'OUROBOROS_WEBSEARCH_MODEL';
    const page = await open(t, 'models/role/websearch');
    const source = page.container.querySelector('#s-websearch-source');
    source.value = 'openai';
    await source.fire('change', { target: source });
    page.server.values[selected] = 'openrouter@studio::vendor/search';
    page.server.tokens[selected] = 1;
    await page.press(page.container.querySelector('[data-editor-save]'));
    assert.deepEqual(page.server.posts, []);
    assert.deepEqual([source.value, page.server.values[backend], page.server.values[selected], page.handle.unsaved()],
        ['openai', 'auto', 'openrouter@studio::vendor/search', true]);
    assert.match(page.container.querySelector('[data-editor-result]').textContent, /Not saved.*another device/);
});

test('Web search does not turn the built-in DeepSeek Key choice into a model clear for Auto', async (t) => {
    const backend = 'OUROBOROS_WEBSEARCH_BACKEND', selected = 'OUROBOROS_WEBSEARCH_MODEL';
    const page = await open(t, 'models/role/websearch', { values: { [backend]: 'deepseek', [selected]: 'deepseek@team::',
        DEEPSEEK_API_KEY: 'test-key' } });
    const key = page.container.querySelector('#s-websearch-key');
    key.value = 'api:deepseek';
    await key.fire('change', { target: key });
    page.server.values[backend] = 'auto';
    page.server.tokens[backend] = 1;
    await page.press(page.container.querySelector('[data-editor-save]'));
    assert.deepEqual(page.server.posts, []);
    assert.deepEqual([key.value, page.server.values[selected], page.handle.unsaved()], ['api:deepseek', 'deepseek@team::', true]);
    assert.match(page.container.querySelector('[data-editor-result]').textContent, /Not saved.*another device/);
});

test('an Auto model clear cannot settle a lost DeepSeek key Save, including on a comparison-equal retry', async (t) => {
    const backend = 'OUROBOROS_WEBSEARCH_BACKEND', model = 'OUROBOROS_WEBSEARCH_MODEL';
    const page = await open(t, 'models/role/websearch', { values: { [backend]: 'deepseek', [model]: 'deepseek@team::', DEEPSEEK_API_KEY: 'test-key' } });
    const key = page.container.querySelector('#s-websearch-key');
    key.value = 'api:deepseek';
    await key.fire('change', { target: key });
    page.server.answers.push(() => {
        Object.assign(page.server.values, { [backend]: 'auto', [model]: '' });
        Object.assign(page.server.tokens, { [backend]: 1, [model]: 1 });
        return response({ error: 'reply lost' }, 502);
    });
    const save = () => page.press(page.container.querySelector('[data-editor-save]'));
    await save();
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');
    await save();
    assert.deepEqual([page.server.posts.length, key.value, page.handle.unsaved()], [1, 'api:deepseek', true]);
    assert.match(page.container.querySelector('[data-editor-result]').textContent, /Not saved.*another device/);
});

test('Web search keeps typing done while its Save is out, said unsaved, over what landed; a draft another device\'s change refused stays, said so, until Discard (#3345)', async (t) => {
    const page = await open(t, 'models/role/websearch');
    const model = page.container.querySelector('#s-websearch-model');
    const result = () => page.container.querySelector('[data-editor-result]').textContent;
    const save = async () => page.press(page.container.querySelector('[data-editor-save]'));
    const type = async (text) => { model.value = text; await model.fire('input', { target: model }); await settle(); };
    // Pressed with its fresh read held, then typed over: the Save sends the choice as pressed.
    const during = async (text) => { const held = holdRead(page); const pressing = save(); await settle(); await type(text); held.resolve(); await pressing; };
    await type('gpt-search');
    await during('gpt-search-2');
    assert.deepEqual(page.server.posts.map((post) => post.settings), [{ OUROBOROS_WEBSEARCH_MODEL: 'gpt-search' }], 'the choice as pressed');
    assert.equal(model.value, 'gpt-search-2', 'the typing since stays');
    assert.match(result(), /\. Changes made since are not saved yet\.$/);
    assert.equal(page.container.querySelector('[data-editor-discard]').hidden, false);
    await save();
    assert.deepEqual(page.server.posts.at(-1).settings, { OUROBOROS_WEBSEARCH_MODEL: 'gpt-search-2' });
    assert.equal(page.handle.unsaved(), false);
    const theirs = () => {  // another device saves first
        page.server.values.OUROBOROS_WEBSEARCH_MODEL = 'gpt-theirs';
        page.server.tokens.OUROBOROS_WEBSEARCH_MODEL += 1;
        return response({ saved: false, code: 'settings_changed_elsewhere', error: 'OUROBOROS_WEBSEARCH_MODEL changed' }, 409);
    };
    await type('gpt-mine');
    page.server.answers.push(theirs);
    await during('gpt-mine-2');
    assert.deepEqual([model.value, page.handle.unsaved(), result()], ['gpt-mine-2', true,
        'Not saved. It changed on another device. Discard changes to see it.'], 'the typing stays, never called the current value');
    // Retrying without edits or Discard still uses the original token, so the server refuses the write again.
    // The draft and conflict warning stay visible.
    await save();
    assert.deepEqual(page.server.posts.at(-1), { settings: { OUROBOROS_WEBSEARCH_MODEL: 'gpt-mine-2' },
        precondition: { OUROBOROS_WEBSEARCH_MODEL: 'OUROBOROS_WEBSEARCH_MODEL@2',
            OUROBOROS_WEBSEARCH_BACKEND: 'OUROBOROS_WEBSEARCH_BACKEND@0' } }, 'on the edited model token as read before the refusal');
    assert.equal(page.server.values.OUROBOROS_WEBSEARCH_MODEL, 'gpt-theirs', 'nothing written over it');
    assert.deepEqual([model.value, page.handle.unsaved(), result()], ['gpt-mine-2', true,
        'Not saved. It changed on another device. Discard changes to see it.'], 'the refused draft stays, said so');
    await page.press(page.container.querySelector('[data-editor-discard]'));
    assert.deepEqual([model.value, page.handle.unsaved(), result()], ['gpt-theirs', false, ''], 'Discard shows what is stored');
});

test('Web search holds Save and Discard until its Save answers: pressed as read it writes nothing over a change a read shows meanwhile; out with its write it sends nothing behind it and reads nothing over the typing (#3345)', async (t) => {
    const page = await open(t, 'models/role/websearch');
    const [model, save, discard] = ['#s-websearch-model', '[data-editor-save]', '[data-editor-discard]'].map((selector) => page.container.querySelector(selector));
    const result = () => page.container.querySelector('[data-editor-result]').textContent;
    const held = () => [save.disabled, save.getAttribute('aria-busy'), discard.disabled, discard.getAttribute('aria-busy')];
    const shown = async () => { page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/websearch' } }); await settle(); };
    const type = async (text) => { model.value = text; await model.fire('input', { target: model }); await settle(); };
    // Pressed untouched, its fresh read held: another device saves a model, and the page shown again reads it.
    const read = holdNext(page);
    let pressing = page.press(save);
    await settle();
    page.server.values.OUROBOROS_WEBSEARCH_MODEL = 'gpt-theirs';
    page.server.tokens.OUROBOROS_WEBSEARCH_MODEL = (page.server.tokens.OUROBOROS_WEBSEARCH_MODEL || 0) + 1;
    await shown();
    assert.deepEqual([model.value, ...held()], ['gpt-theirs', true, 'true', true, 'true'], 'the untouched form shows that change; the Save is still out');
    read.resolve();
    await pressing;
    assert.deepEqual([page.server.posts, page.server.values.OUROBOROS_WEBSEARCH_MODEL, result()], [[], 'gpt-theirs', 'Nothing to save.'], 'nothing is written over it');
    // Typed and pressed, its write held: a read meanwhile unlocks neither, and a second Save or a Discard waits for it.
    await type('gpt-1');
    const write = holdNext(page, 'POST');
    pressing = page.press(save);
    await settle();
    await shown();
    await type('gpt-2');
    await page.container.fire('click', { target: save });
    await page.container.fire('click', { target: discard });
    await settle();
    assert.deepEqual([model.value, ...held()], ['gpt-2', true, 'true', true, 'true']);
    write.resolve();
    await pressing;
    assert.deepEqual(page.server.posts.map((post) => post.settings), [{ OUROBOROS_WEBSEARCH_MODEL: 'gpt-1' }], 'one write: the choice as pressed');
    assert.match(result(), /\. Changes made since are not saved yet\.$/);
    assert.deepEqual([model.value, discard.hidden, save.disabled, save.hasAttribute('aria-busy'), discard.disabled], ['gpt-2', false, false, false, false]);
    await page.press(save);
    assert.deepEqual([page.server.posts.at(-1).settings, page.handle.unsaved()], [{ OUROBOROS_WEBSEARCH_MODEL: 'gpt-2' }, false]);
});

test('Web search adopts a read, a return snapshot and a fallback through the same form and Key painter before unlocking', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes);
    const originalSettings = env.routes.get('/api/settings');
    const first = deferred();
    env.routes.set('/api/settings', async (url, init = {}) => init.method ? originalSettings(url, init) : first.promise);
    const state = { activePage: 'settings', settingsPath: 'models/role/websearch' };
    const mount = async () => {
        const container = new NodeStub();
        const handle = await settingsPageFor('models/role/websearch').mount(container, { path: state.settingsPath,
            row: '', ctx: { readSettings, openSettings() {}, state } });
        return { container, handle };
    };
    const firstPage = await mount();
    t.after(() => firstPage.handle?.unmount?.());
    await settle();
    const fields = (container) => [container.querySelector('#s-websearch-source'), container.querySelector('#s-websearch-model'),
        container.querySelector('#s-websearch-key'), container.querySelector('[data-editor-save]'), container.querySelector('[data-editor-discard]')];
    assert.deepEqual(fields(firstPage.container).map((control) => [control.value || '', control.disabled]),
        [['', true], ['', true], ['', true], ['', true], ['', true]], 'nothing is shown or operable before the read');
    first.resolve(await originalSettings('/api/settings', {}));
    await settle();
    assert.deepEqual(fields(firstPage.container).slice(0, 2).map((control) => [control.value || '', control.disabled]),
        [['auto', false], ['', false]], 'the read paints and unlocks the fields');
    firstPage.handle.unmount();

    const second = deferred();
    env.routes.set('/api/settings', async (url, init = {}) => init.method ? originalSettings(url, init) : second.promise);
    const secondPage = await mount();
    t.after(() => secondPage.handle?.unmount?.());
    await settle();
    assert.deepEqual(fields(secondPage.container).slice(0, 2).map((control) => [control.value || '', control.disabled]),
        [['auto', false], ['', false]], 'a return starts from the last read instead of a blank choice');
    second.resolve(await originalSettings('/api/settings', {}));
    await settle();
    assert.deepEqual(fields(secondPage.container).slice(0, 2).map((control) => [control.value || '', control.disabled]),
        [['auto', false], ['', false]], 'the returning read leaves the choice in place');
    assert.equal(server.values.OUROBOROS_WEBSEARCH_BACKEND, 'auto');
    secondPage.handle.unmount();

    // Its first read fails after somebody else's read succeeded: unlock only after adopting that answer.
    forgetSettingRows();
    Object.assign(server.values, { OUROBOROS_WEBSEARCH_BACKEND: 'openai', OUROBOROS_WEBSEARCH_MODEL: 'gpt-5.2' });
    const failed = deferred();
    env.routes.set('/api/settings', () => failed.promise);
    const raced = await mount();
    t.after(() => raced.handle.unmount());
    assert.equal(fields(raced.container)[3].disabled, true);
    env.routes.set('/api/settings', originalSettings);
    await readSettings();
    failed.resolve(response({ error: 'older read failed' }, 500));
    await settle();
    const [source, model, , save] = fields(raced.container);
    assert.deepEqual([source.value, model.value, save.disabled], ['openai', 'gpt-5.2', false]);
    assert.notEqual(raced.container.querySelector('[data-websearch-preview]').textContent, 'Reading…');
    source.value = 'auto';
    await source.fire('change', { target: source });
    await raced.container.fire('click', { target: save });
    await settle();
    assert.deepEqual(server.posts.at(-1).settings, { OUROBOROS_WEBSEARCH_BACKEND: 'auto' }, 'saving Source cannot erase the model');
    assert.equal(server.values.OUROBOROS_WEBSEARCH_MODEL, 'gpt-5.2');
    raced.handle.unmount();

    Object.assign(server.values, { OUROBOROS_WEBSEARCH_BACKEND: 'deepseek', OUROBOROS_WEBSEARCH_MODEL: 'deepseek@team::' });
    await readSettings();
    const returning = deferred();
    env.routes.set('/api/settings', () => returning.promise);
    const deepseek = await mount();
    t.after(() => deepseek.handle.unmount());
    const keyShown = () => {
        const [source, model, key, save] = fields(deepseek.container);
        return [source.value, model.hidden, key.hidden, key.value, save.disabled];
    };
    assert.deepEqual(keyShown(), ['deepseek', true, false, 'api:deepseek@team', false], 'the return paints Key, hiding its wire spelling');
    returning.resolve(response({ error: 'read failed' }, 500));
    await settle();
    assert.deepEqual(keyShown(), ['deepseek', true, false, 'api:deepseek@team', false], 'a failed own read keeps the adopted Key');
});

/** Every GET of the settings document waits on its own gate, in the order the reads were made: `answer(i, ok)` lets
 *  the i-th through (or fails it). */
function gatedReads(routes) {
    const original = routes.get('/api/settings');
    const gates = [];
    routes.set('/api/settings', async (url, init = {}) => {
        if (init.method) return original(url, init);
        const gate = deferred();
        gates.push(gate);
        return (await gate.promise) ? original(url, init) : response({ error: 'offline' }, 500);
    });
    return { answer: async (i, ok = true) => { gates[i].resolve(ok); await settle(); }, count: () => gates.length };
}

test('Web search opened cold follows the first read that lands, whoever made it, and never rewrites a choice being typed', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, { OUROBOROS_WEBSEARCH_BACKEND: 'openai', OUROBOROS_WEBSEARCH_MODEL: 'gpt-5.2' });
    const reads = gatedReads(env.routes);
    const neighbour = readSettings().catch(() => null);  // another page's read, made first and still out
    const container = new NodeStub();
    const path = 'models/role/websearch';
    const handle = settingsPageFor(path).mount(container, { path, row: '', ctx: { readSettings, openSettings() {}, state: { activePage: 'settings', settingsPath: path } } });
    t.after(() => handle.unmount());
    await settle();
    const [source, model, save] = ['#s-websearch-source', '#s-websearch-model', '[data-editor-save]'].map((selector) => container.querySelector(selector));
    const [status, retry] = container.querySelector('[data-models-reading]').children;
    const facts = () => [source.value || '', model.value || '', source.disabled, model.disabled, save.disabled];
    assert.equal(reads.count(), 1, 'the page joined the neighbour’s read');
    assert.equal(status.textContent, 'Reading…');
    await reads.answer(0, false);
    await neighbour;
    assert.deepEqual([...facts(), status.textContent, retry.hidden], ['', '', true, true, true, 'Could not be read', false]);
    await retry.fire('click', { target: retry });
    await reads.answer(1);
    assert.deepEqual(facts(), ['openai', 'gpt-5.2', false, false, false], 'Retry takes a fresh read and unlocks the form');
    // The person types; a later read with another stored model leaves the typed choice as it is.
    model.value = 'gpt-6';
    await model.fire('input', { target: model });
    server.values.OUROBOROS_WEBSEARCH_MODEL = 'gpt-5.4';
    const later = readSettings();
    await settle();
    await reads.answer(2);
    await later;
    await settle();
    assert.deepEqual(facts(), ['openai', 'gpt-6', false, false, false], 'a read landing elsewhere does not rewrite the form being edited');
});

test('Web search ends on the document the reader accepted when its own read answers late with an older one', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, { OUROBOROS_WEBSEARCH_BACKEND: 'openai', OUROBOROS_WEBSEARCH_MODEL: 'gpt-5.4' });
    const reads = gatedReads(env.routes);
    const container = new NodeStub();
    const path = 'models/role/websearch';
    const handle = settingsPageFor(path).mount(container, { path, row: '', ctx: { readSettings, openSettings() {}, state: { activePage: 'settings', settingsPath: path } } });
    t.after(() => handle.unmount());
    await settle();
    const [source, model] = ['#s-websearch-source', '#s-websearch-model'].map((selector) => container.querySelector(selector));
    const neighbour = readSettings();  // made elsewhere after the page's own read, and answered first
    await settle();
    await reads.answer(1);
    await neighbour;
    assert.deepEqual([source.value, model.value], ['openai', 'gpt-5.4'], 'the open form takes the read that landed');
    // The page's own read answers last with what the server held before: the reader keeps the newer document, and so does the form.
    Object.assign(server.values, { OUROBOROS_WEBSEARCH_BACKEND: 'auto', OUROBOROS_WEBSEARCH_MODEL: 'older-model' });
    await reads.answer(0);
    assert.deepEqual([source.value, model.value], ['openai', 'gpt-5.4'], 'an overtaken answer puts no older document on the form');
});

test('Local model applies what a deployment fixes from the first read that lands, its own or another page\'s', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, LOCAL_MODEL);
    const document = server.document;
    server.document = () => { const read = document(); read._meta.policy_state = { deployment: { checker: { local: true } } }; return read; };
    env.routes.set('/api/local-model/status', async () => response(state('offline', 'ok', { runtime_install: 'offered' })));
    const reads = gatedReads(env.routes);
    const neighbour = readSettings().catch(() => null);
    const container = new NodeStub();
    const handle = settingsPageFor('models/local').mount(container, { path: 'models/local', row: '', ctx: { readSettings, state: { activePage: 'settings', settingsPath: 'models/local' } } });
    t.after(() => handle.unmount());
    const find = container.querySelector.bind(container);  // the stub knows no `a b`: the fields the policy reads
    container.querySelector = (selector) => selector.split(' ').reduce((node, part) => node && (node === container ? find(part) : inside(node, part)), container);
    await settle();
    const source = container.querySelectorAll('[data-setting-row]').find((node) => node.dataset.settingRow === 'LOCAL_MODEL_SOURCE');
    const fixed = () => [inside(source, '[data-setting-control]').readOnly === true, container.querySelector('[data-local-model-fixed]').hidden];
    await reads.answer(1, false);
    assert.deepEqual(fixed(), [false, true], 'nothing read: nothing is said to be fixed');
    await reads.answer(0);
    await neighbour;
    await settle();
    assert.deepEqual([inside(source, '[data-setting-control]').value, ...fixed()], ['org/model-GGUF', true, false],
        'the read that landed fills the rows and the page applies what the organization fixes');
});

test('the fallbacks keep their per-role entries through an order change, a removal and one fallback\'s own Save', () => {
    const list = fallbackEntries(VALUES);
    assert.deepEqual(list.map((entry) => [entry.value, entry.context]), [['anthropic::claude-a', 0], ['moonshotai/kimi', 128000], ['openai::gpt-b', 0]]);
    const moved = fallbackBody(VALUES, [list[1], list[0], list[2]]);
    assert.equal(moved.OUROBOROS_MODEL_FALLBACKS, 'moonshotai/kimi, anthropic::claude-a, openai::gpt-b');
    assert.deepEqual(moved[MODEL_CONTEXT_KEY], { light: 64000, fallback: [128000, 0, 0] }, 'a window moves with its fallback');
    assert.ok(!Object.hasOwn(moved, MODEL_ACCOUNTS_KEY), 'a map without a fallback entry is left alone');
    assert.deepEqual(fallbackBody(VALUES, [list[0], list[2]])[MODEL_CONTEXT_KEY].fallback, [0, 0]);
    const shown = fallbackState(VALUES);
    const second = roleBody(VALUES, entryOf('fallback', { value: 'openai::gpt-c', account: '', context: 0, processing: '', local: false }), 1, shown);
    assert.equal(second.OUROBOROS_MODEL_FALLBACKS, 'anthropic::claude-a, openai::gpt-c, openai::gpt-b');
    assert.equal(roleBody(VALUES, entryOf('fallback'), 1, fallbackState({ ...VALUES, OUROBOROS_MODEL_FALLBACKS: 'moonshotai/kimi, anthropic::claude-a, openai::gpt-b' })),
        null, 'a form read from another order writes nothing');
    // Nor one read before an entry's window moved or the lane changed: the names alone stand, the fallbacks do not (#3345).
    assert.equal(roleBody({ ...VALUES, [MODEL_CONTEXT_KEY]: { light: 64000, fallback: [0, 0, 128000] } }, entryOf('fallback'), 1, shown), null);
    assert.equal(roleBody({ ...VALUES, USE_LOCAL_FALLBACK: true }, entryOf('fallback'), 1, shown), null);
    assert.equal(roleBody(VALUES, entryOf('fallback', { value: 'x/new' }), 3, shown).OUROBOROS_MODEL_FALLBACKS.split(', ').length, 4, 'one past the end is a new fallback');
});

// A blank past a list's last entry is no entry: a fallback removed with none of its own leaves every per-role map as read,
// so a map is never written (nor a kept old tier retired, model_slots) by the order alone.
test('removing an untiered fallback writes no per-role map; a tier moved or removed with its fallback is written', () => {
    const tiered = { ...VALUES, [MODEL_PROCESSING_PREFERENCES_KEY]: { consciousness: 'economy', fallback: ['economy'] } };
    const list = fallbackEntries(tiered);
    assert.deepEqual(fallbackBody(tiered, [list[0], list[1]]), { OUROBOROS_MODEL_FALLBACKS: 'anthropic::claude-a, moonshotai/kimi' });
    assert.deepEqual(fallbackBody(tiered, [list[1], list[0], list[2]])[MODEL_PROCESSING_PREFERENCES_KEY],
        { consciousness: 'economy', fallback: ['', 'economy', ''] }, 'moved with its fallback');
    assert.deepEqual(fallbackBody(tiered, [list[1], list[2]])[MODEL_PROCESSING_PREFERENCES_KEY].fallback, ['', ''], 'removed with it');
});

const meterUrl = '/api/settings?main_memory_budget=1';
const meterTokens = (page) => page.server.document()._meta.tokens;
test('the local Main memory meter states that writes go on past the limit beside its count', async (t) => {
    const page = await open(t, 'models', { values: { USE_LOCAL_MAIN: true } });
    const fact = { status: 'measured', used_tokens: 1342, available_tokens: 19000,
        excess_tokens: 0, low_headroom: false, installation_tokens: 25, work_reserve_tokens: 15000,
        reply_reserve_tokens: 8192, write_limited: false };
    page.routes.set(meterUrl, async () => response({ ...fact, settings_tokens: meterTokens(page) }));
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    const meter = page.container.querySelector('[data-main-memory]');
    assert.equal(meter.hidden, false);
    assert.match(meter.children[0].textContent, /Main memory: .*1.342.*19.000.*writes unrestricted/u);
    assert.match(meter.children[1].textContent, /reference web request.*compact Main Nano layout.*before chat history or an assignment.*lists of projects and work.*task’s budget/u);
    assert.match(meter.children[1].textContent, /installation adds 25 tokens.*does not stop memory writes at this limit: they go on past it.*Presence/u);
    for (const [available, excess, tooSmall] of [[100, 1242, false], [-37, 1342, true]]) {
        Object.assign(fact, { available_tokens: available, excess_tokens: excess, too_small: tooSmall });
        page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
        await settle();
        assert.match(meter.children[0].textContent, tooSmall
            ? /0 tokens.*1.342 tokens over budget.*increase the context window.*writes unrestricted/u
            : /100 tokens.*1.242 tokens over budget.*writes unrestricted/u);
        if (tooSmall) assert.match(meter.children[1].textContent, /exceed the window by 37 tokens before memory/u);
    }
    assert.equal(page.server.posts.length, 0);
});

test('the Models meter names a busy model, an unfit model and an unknown window each by its own cause', async (t) => {
    const page = await open(t, 'models', { values: { USE_LOCAL_MAIN: true } });
    const meter = page.container.querySelector('[data-main-memory]');
    for (const [reason, cause] of [['count_busy', /local model is busy with a reply/u], ['no_weights', /cannot chat/u],
        ['selected_model_not_loaded', /^The chat model for Main is not loaded\.$/u],
        ['unknown_window', /serving context window is unknown/u]]) {
        page.routes.set(meterUrl, async () => response({ status: 'unavailable', reason }));
        page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
        await settle();
        assert.match(meter.children[1].textContent, cause);
        assert.equal(meter.children[0].textContent, 'Main memory: measurement unavailable');
    }
});

test('the Models meter says a running capture by its cause and asks for no second one', async (t) => {
    const page = await open(t, 'models', { values: { USE_LOCAL_MAIN: true } });
    let calls = 0;
    page.routes.set(meterUrl, async () => { calls += 1; return response({ status: 'unavailable', reason: 'measurement_running' }); });
    const meter = page.container.querySelector('[data-main-memory]');
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.equal(calls, 1);
    assert.equal(meter.children[0].textContent, 'Main memory: measurement unavailable');
    assert.match(meter.children[1].textContent, /earlier measurement is still finishing. Reopen Models/u);
    // A save while that capture ran finds it still running: said as its own cause, never as a busy model.
    page.window.dispatchEvent({ type: 'ouro:settings-updated', detail: { source: 'settings-row' } });
    await settle();
    assert.equal(calls, 2);
    assert.doesNotMatch(meter.children[1].textContent, /busy with a reply/u);
});

test('the Models meter hides when Main stops being the built-in local model, and never shows a figure it cannot bind', async (t) => {
    const page = await open(t, 'models', { values: { USE_LOCAL_MAIN: true } });
    const meter = page.container.querySelector('[data-main-memory]');
    let calls = 0;
    page.routes.set(meterUrl, async () => { calls += 1; return response({ status: 'measured', used_tokens: 5, available_tokens: 9, excess_tokens: 0,
        low_headroom: false, settings_tokens: calls === 1 ? meterTokens(page) : { OUROBOROS_MODEL: 'another' } }); });
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.match(meter.children[0].textContent, /5.*9 tokens/u);
    // Another device saved Main as a remote model: the page reads that and the row leaves.
    page.server.values.USE_LOCAL_MAIN = false;
    page.server.tokens.USE_LOCAL_MAIN = 1;
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.equal(meter.hidden, true);
    assert.equal(calls, 1, 'a remote Main is not measured');
    page.server.values.USE_LOCAL_MAIN = true;
    page.server.tokens.USE_LOCAL_MAIN = 2;
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.equal(meter.hidden, false);
    assert.doesNotMatch(meter.children[0].textContent, /9 tokens/u, 'a figure of other settings is not painted');
});

test('the Models meter reads only while Models is on screen, once per settings shown and never for another revision', async (t) => {
    let top = 'models/role/main';
    const page = await open(t, 'models', { values: { USE_LOCAL_MAIN: true }, onScreen: (path) => top === path });
    const meter = page.container.querySelector('[data-main-memory]');
    assert.equal(page.calls.some((url) => url === meterUrl), false, 'a covered Models page reads nothing');
    top = 'models';
    const gate = deferred();
    let calls = 0;
    page.routes.set(meterUrl, async () => { calls += 1; await (calls === 1 ? gate.promise : Promise.resolve());
        return response({ status: 'unavailable', reason: 'count_busy' }); });
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.equal(calls, 1);
    // Seen again while the same settings are still being measured: no second capture is asked for.
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    page.window.dispatchEvent({ type: 'ouro:settings-updated', detail: { source: 'settings-row' } });
    await settle();
    assert.equal(calls, 1);
    gate.resolve();
    await settle();
    assert.match(meter.children[1].textContent, /busy with a reply/u);
    // Another device saved Main meanwhile: the figure belongs to settings the page does not show.
    page.server.tokens.USE_LOCAL_MAIN = 2;
    page.routes.set(meterUrl, async () => { calls += 1; return response({ status: 'unavailable', reason: 'count_busy',
        settings_tokens: { USE_LOCAL_MAIN: 'USE_LOCAL_MAIN@1' } }); });
    const reads = page.server.reads;
    top = 'models';
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.equal(calls, 3, 'a stale capture is not painted and is asked about once more after the fresh read');
    assert.ok(page.server.reads > reads, 'the page reads the settings again');
    assert.match(meter.children[1].textContent, /settings changed while Models was reading/u);
    assert.equal(meter.children[0].textContent, 'Main memory: measurement unavailable');
});

test('the Models meter retires its reading on a missing, failed, superseded or covered settings view', async (t) => {
    const meta = {};
    let top = 'models/role/main';
    const page = await open(t, 'models', { values: { USE_LOCAL_MAIN: true }, meta, onScreen: (path) => top === path });
    const meter = page.container.querySelector('[data-main-memory]');
    const line = () => meter.children[0].textContent;
    const show = () => page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: top } });
    const requests = [];
    page.routes.set(meterUrl, async (_url, { signal }) => {
        const hold = deferred(), settings_tokens = meterTokens(page);
        requests.push({ hold, signal });
        const used_tokens = await hold.promise;  // this fake transport resolves even after abort
        return response({ status: 'measured', used_tokens, available_tokens: 100, excess_tokens: 0,
            installation_tokens: 1, work_reserve_tokens: 15, reply_reserve_tokens: 8, settings_tokens });
    });
    const answer = async (request, count) => { requests[request].hold.resolve(count); await settle(); };
    top = 'models'; show(); await settle(); await answer(0, 51);
    assert.match(line(), /51 of 100/u);

    const ordinary = page.routes.get('/api/settings');
    page.routes.set('/api/settings', async () => {
        const settings = page.server.document(); delete settings._meta.tokens;
        return response(settings);
    });
    show(); await settle();
    assert.match(line(), /measurement unavailable/u, 'old number cannot survive a read with no revision');
    assert.equal(requests.length, 1, 'no count can be bound to that read');

    page.routes.set('/api/settings', ordinary);
    show(); await settle();
    page.routes.set('/api/settings', async () => response({}, 503));
    show(); await settle();
    assert.equal(requests[1].signal.aborted, true);
    await answer(1, 52);
    assert.match(meter.children[1].textContent, /settings could not be read/u);

    page.routes.set('/api/settings', ordinary);
    show(); await settle();
    page.server.tokens.USE_LOCAL_MAIN = 1;
    show(); await settle();
    assert.equal(requests[2].signal.aborted, true);
    await answer(3, 53); await answer(2, 52);
    assert.match(line(), /53 of 100/u, 'late A cannot repaint the measured B');

    show(); await settle();
    top = 'models/role/main'; show(); await settle();
    assert.equal(requests[4].signal.aborted, true);
    await answer(4, 54);
    assert.equal(meter.hidden, true);
    assert.doesNotMatch(line(), /54 of 100/u);
    assert.equal(requests.length, 5);
});

test('an in-flight mismatch is shared with later Models events and rereads settings only once', async (t) => {
    let onScreen = false;
    const page = await open(t, 'models', { values: { USE_LOCAL_MAIN: true }, onScreen: () => onScreen });
    const requests = [];
    page.routes.set(meterUrl, async () => {
        const hold = deferred(); requests.push(hold); await hold.promise;
        return response({ status: 'unavailable', reason: 'settings_changed', settings_tokens: meterTokens(page) });
    });
    const show = () => page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    const reads = page.server.reads;
    onScreen = true; show(); show(); await settle();
    assert.equal(requests.length, 1);
    show(); await settle();
    const afterEvents = page.server.reads;
    assert.ok(afterEvents > reads);
    requests[0].resolve(); await settle();
    assert.equal(requests.length, 2);
    assert.equal(page.server.reads, afterEvents + 1, 'the current ticket must get the shared mismatch');
    show(); await settle();  // repeats during the corrective read do not renew the retry allowance
    const beforeLast = page.server.reads;
    requests[1].resolve(); await settle();
    assert.equal(requests.length, 2);
    assert.equal(page.server.reads, beforeLast);
    assert.match(page.container.querySelector('[data-main-memory]').children[1].textContent, /settings changed while Models was reading/u);
});

test('the Models list shows each role\'s route in the picture\'s order, and the Context door posts nothing', async (t) => {
    const page = await open(t, 'models');
    assert.equal(page.container.querySelector('[data-main-memory]').hidden, true);
    assert.equal(page.calls.some((url) => url.includes('main_memory_budget')), false);
    assert.deepEqual(page.container.querySelectorAll('[data-entry-id]').map((node) => node.dataset.entryId),
        ['main', 'fallback/1', 'fallback/2', 'fallback/3', 'light', 'vision', 'consciousness', 'safety', 'websearch']);
    // The role's name is the card's title above its one row: the model, then the source (79fac1cf4, model_roles.js).
    const mainCard = page.container.querySelector('[data-setting-row="models:main"]');
    assert.equal(inside(mainCard, '.settings-card-title').textContent, 'Main model');
    assert.match(head(page.container, 'main').textContent, /gpt-main.*Codex subscription · account studio-01/s);
    assert.match(head(page.container, 'fallback/2').textContent, /2.*kimi.*OpenRouter · by API key/s);
    const value = (id) => inside(page.container.querySelector(`[data-setting-row="${id}"]`), '[data-row-value]')?.textContent;
    assert.deepEqual(['light', 'safety', 'vision', 'consciousness', 'websearch'].map((slot) => value(`models:${slot}`)),
        ['gpt-light', 'gpt-light · 64K window · as Light', 'Main model', 'Main model · Flex', 'Auto'],
        'empty roles surface inherited tier and window inline');
    assert.deepEqual(rowsOf('models', { fold: false }).map((row) => row.id), ['OUROBOROS_IMAGE_INPUT_MODE', 'models:context', 'models:local', 'models:catalogue']);
    assert.deepEqual(rowsOf('models', { fold: true }).map((row) => row.id), ['OUROBOROS_PROMPT_CACHE_TTL', 'OUROBOROS_MODEL_MAX_CONCURRENCY', 'OUROBOROS_STANDING_TOOLS']);
    // A request over the limit waits in line and is never sent elsewhere for waiting: the queue names no clock of its own.
    const limit = page.container.querySelector('[data-setting-row="OUROBOROS_MODEL_MAX_CONCURRENCY"]').textContent;
    assert.match(limit, /waits in line until a slot frees.*never sent elsewhere for waiting/s);
    assert.doesNotMatch(limit, /waits up to|\{wait\}/);
    // A visit, even via keyboard or touch, does not start the all-provider read. Its explicit action still does.
    const catalogue = page.container.querySelector('[data-setting-row="models:catalogue"]');
    const refresh = inside(catalogue, '#btn-refresh-model-catalog');
    assert.equal(refresh.textContent, 'Read again');
    assert.ok(inside(catalogue, '#settings-model-catalog-status'));
    const catalogueReads = () => page.calls.filter((url) => url === '/api/model-catalog').length;
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await page.container.fire('pointerdown', { target: catalogue });
    await page.container.fire('focusin', { target: catalogue });
    await settle();
    assert.equal(catalogueReads(), 0);
    await page.container.fire('click', { target: refresh });
    await settle();
    assert.equal(catalogueReads(), 1);
    // The door shows the install's Context and leads to Main; it never writes it.
    const door = page.container.querySelector('[data-setting-row="models:context"]');
    assert.deepEqual([rowById('models:context').keys, rowById('models:context').control], [[], { kind: 'door', to: 'main:context' }]);
    assert.equal(value('models:context'), 'Max');
    await page.press(door);
    assert.deepEqual(page.opened, ['main:context']);
    assert.deepEqual([page.server.posts.length, page.server.checker.length], [0, 0]);
    assert.ok(!page.calls.some((url) => String(url).includes('context-mode')));
    // A role's line opens its page, a fallback's its own.
    await page.press(page.container.querySelector('[data-setting-row="models:vision"]'));
    await page.press(inside(head(page.container, 'fallback/2'), '[data-entry-open]'));
    await page.press(page.container.querySelector('[data-fallback-add]'));
    assert.deepEqual(page.opened.slice(1), ['models/role/vision', 'models/role/fallback/2', 'models/role/fallback/4']);
});

test('a role whose key cannot send says so on the Models list, and Main waiting for a key choice says which; a key that sends says nothing', async (t) => {
    // The Anthropic key is turned off and OpenRouter's is gone: the fallbacks on them and Light (OpenAI, still on) differ.
    const page = await open(t, 'models', { values: { OPENROUTER_API_KEY: '',
        OUROBOROS_CONNECTIONS: [{ kind: 'anthropic', name: 'default', enabled: false }] } });
    const meta = (id) => inside(head(page.container, id), '.ui-row-meta');
    assert.equal(meta('fallback/1').textContent, 'Anthropic is turned off in Accounts; nothing is sent through it.');
    assert.equal(meta('fallback/1').getAttribute('data-tone'), 'warn');
    assert.equal(meta('fallback/2').textContent, 'OpenRouter has no key in Accounts.');
    assert.equal(meta('fallback/3').textContent, 'OpenAI · by API key', 'a key that sends keeps its plain line');
    assert.equal(meta('fallback/3').getAttribute('data-tone'), null);
    const light = () => inside(page.container.querySelector('[data-setting-row="models:light"]'), '[data-setting-meta]');
    const described = light().textContent;
    assert.ok(described && light().getAttribute('data-tone') === null, 'Light on a working key keeps its description');
    // Its OpenAI key turned off: Light's line says so, also after the rows are painted again, and comes back after.
    page.server.values.OUROBOROS_CONNECTIONS = [{ kind: 'anthropic', name: 'default', enabled: false }, { kind: 'openai', name: 'default', enabled: false }];
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.equal(light().textContent, 'OpenAI is turned off in Accounts; nothing is sent through it.');
    assert.equal(light().getAttribute('data-tone'), 'warn');
    page.server.values.OUROBOROS_CONNECTIONS = [];
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.deepEqual([light().textContent, light().getAttribute('data-tone')], [described, null]);
    // Main on a Codex subscription has no key to lose; Main waiting for one of two OpenAI keys names both.
    assert.ok(!inside(page.container.querySelector('.models-main'), '.models-main-meta').dataset.tone);
    const waiting = await open(t, 'models', { values: { OUROBOROS_MODEL: 'openai::gpt-main',
        OUROBOROS_CONNECTIONS: [{ kind: 'openai', name: 'work', api_key: 'sk-w' }, { kind: 'openai', name: 'home', api_key: 'sk-h' }] },
        meta: { main_connection_choice: ['openai@work', 'openai@home'] } });
    const card = waiting.container.querySelector('.models-main');
    assert.equal(inside(card, '.models-main-name').textContent, 'Not chosen yet');
    assert.equal(inside(card, '.models-main-meta').textContent, 'Choose the key it uses: OpenAI · work or OpenAI · home.');
});

test('the fallbacks\' order and windows are written together once; Remove asks before taking the entry and its window out', async (t) => {
    const page = await open(t, 'models');
    await page.press(inside(head(page.container, 'fallback/2'), '[data-fallback-move]'));
    assert.deepEqual(page.server.checker, []);
    assert.deepEqual(page.server.posts.map(post => post.settings), [{
        OUROBOROS_MODEL_FALLBACKS: 'moonshotai/kimi, anthropic::claude-a, openai::gpt-b',
        [MODEL_CONTEXT_KEY]: { fallback: [128000, 0, 0] },
    }]);
    assert.equal(page.server.wire[0].role_options, 'fallback');
    assert.equal(page.server.values.OUROBOROS_MODEL_FALLBACKS, 'moonshotai/kimi, anthropic::claude-a, openai::gpt-b');
    assert.deepEqual(page.server.values[MODEL_CONTEXT_KEY].fallback, [128000, 0, 0]);
    assert.match(page.container.querySelector('[data-entry-result]').textContent, /^Order saved/);
    assert.match(head(page.container, 'fallback/1').textContent, /kimi/);
    await page.press(inside(head(page.container, 'fallback/3'), '[data-fallback-remove]'));
    assert.equal(page.asked.length, 1);
    assert.match(page.asked[0].title, /Remove fallback 3, gpt-b\?/);
    assert.deepEqual([page.server.checker.length, page.server.posts.length], [0, 2]);
    // gpt-b had no window of its own: a blank past the last fallback is none, so its removal writes the order alone.
    assert.deepEqual(page.server.posts[1].settings, { OUROBOROS_MODEL_FALLBACKS: 'moonshotai/kimi, anthropic::claude-a' });
    assert.equal(page.server.values.OUROBOROS_MODEL_FALLBACKS, 'moonshotai/kimi, anthropic::claude-a');
    assert.deepEqual(page.server.values[MODEL_CONTEXT_KEY], { light: 64000, fallback: [128000, 0, 0] }, 'the stored map stays as read');
    assert.match(page.container.querySelector('[data-entry-result]').textContent, /^Removed/);
});

test('a lone fallback keeps its chevron and Remove; the order arrows come with a second and go with it', async (t) => {
    const page = await open(t, 'models', { values: { OUROBOROS_MODEL_FALLBACKS: 'anthropic::claude-a, moonshotai/kimi' } });
    const moves = (id) => head(page.container, id).querySelectorAll('[data-fallback-move]');
    const remove = (id) => inside(head(page.container, id), '[data-fallback-remove]');
    assert.deepEqual([moves('fallback/1').length, moves('fallback/2').length], [2, 2], 'two fallbacks have an order to change');
    assert.deepEqual([moves('fallback/1')[0].disabled, moves('fallback/2')[1].disabled], [true, true], 'the ends of the order stay put');
    // Remove is the danger tone the other lists' Remove wears (DESIGN principle 4: red for danger).
    assert.equal(toneOf(remove('fallback/1')), 'btn-danger');
    // 2 → 1: the one left has nothing to move past; its head keeps the chevron that opens its page, and Remove.
    await page.press(remove('fallback/2'));
    assert.equal(page.server.values.OUROBOROS_MODEL_FALLBACKS, 'anthropic::claude-a');
    assert.equal(moves('fallback/1').length, 0);
    assert.ok(inside(inside(head(page.container, 'fallback/1'), '.ui-row-actions'), '.ui-door-sign'), 'its door stays, at the end: it has no switch');
    assert.equal(toneOf(remove('fallback/1')), 'btn-danger');
    // A second saved elsewhere (its own page, another device): the arrows return.
    page.server.values.OUROBOROS_MODEL_FALLBACKS = 'anthropic::claude-a, openai::gpt-b';
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.deepEqual([moves('fallback/1').length, moves('fallback/2').length], [2, 2]);
    // 1 → 0: the add action takes the caret.
    page.server.values.OUROBOROS_MODEL_FALLBACKS = 'anthropic::claude-a';
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    await page.press(remove('fallback/1'));
    assert.equal(page.server.values.OUROBOROS_MODEL_FALLBACKS, '');
    assert.equal(page.document.activeElement, page.container.querySelector('[data-fallback-add]'));
});

// #3345: the list's rows outlive its reads (kept_rows.js), and a press acts on the list it was made on.
test('a read that changes Main keeps the Models list\'s Main row and the caret on it; only its words change', async (t) => {
    const page = await open(t, 'models');
    const row = page.container.querySelector('.models-main-row');
    row.focus();
    page.server.values.OUROBOROS_MODEL = 'claudexor::codex=gpt-next';
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.equal(page.container.querySelector('.models-main-row'), row);
    assert.equal(page.document.activeElement, row);
    assert.match(row.textContent, /gpt-next/);
});

test('a read that reorders the fallbacks gives the caret back to the control it held, in that entry\'s head', async (t) => {
    const page = await open(t, 'models');
    const kimi = head(page.container, 'fallback/2');
    inside(kimi, '[data-fallback-move="1"]').focus();
    // Another device moves kimi, with its own window, to the top: its Move down is drawn anew with its new number.
    Object.assign(page.server.values, { OUROBOROS_MODEL_FALLBACKS: 'moonshotai/kimi, anthropic::claude-a, openai::gpt-b', [MODEL_CONTEXT_KEY]: { light: 64000, fallback: [128000, 0, 0] } });
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.equal(head(page.container, 'fallback/1'), kimi, 'the head went with its entry');
    assert.equal(page.document.activeElement, inside(kimi, '[data-fallback-move="1"]'));
    assert.equal(page.document.activeElement.getAttribute('aria-label'), 'Move fallback 1 down');
});

test('a pointer press whose Move a read drew anew opens nothing where its click lands, on the head around it', async (t) => {
    const page = await open(t, 'models');
    const kimi = head(page.container, 'fallback/2'), move = inside(kimi, '[data-fallback-move="1"]');
    await page.container.fire('pointerdown', { target: move });
    Object.assign(page.server.values, { OUROBOROS_MODEL_FALLBACKS: 'moonshotai/kimi, anthropic::claude-a, openai::gpt-b', [MODEL_CONTEXT_KEY]: { light: 64000, fallback: [128000, 0, 0] } });
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.ok(!page.container.contains(move), 'the Move pressed was drawn anew');
    await page.container.fire('click', { target: kimi, detail: 1 });  // the release: the browser's click lands on the head
    await settle();
    assert.deepEqual([page.opened, page.server.posts.length, page.server.checker.length], [[], 0, 0], 'neither opened nor moved');
    await page.container.fire('pointerdown', { target: kimi });
    await page.container.fire('click', { target: kimi, detail: 1 });
    await settle();
    assert.deepEqual(page.opened, ['models/role/fallback/1'], 'a press begun on the head opens it');
});

test('a fallback is pressed on the list as shown: twins swapped, or the lane changed, elsewhere refuse it, and a fresh press acts', async (t) => {
    const key = 'OUROBOROS_MODEL_FALLBACKS';
    const page = await open(t, 'models', { values: { [key]: 'openai::gpt-b, moonshotai/kimi, openai::gpt-b', [MODEL_CONTEXT_KEY]: { fallback: [0, 0, 128000] } } });
    const heads = () => page.container.querySelectorAll('[data-entry-id]').filter((node) => node.dataset.entryId.startsWith('fallback/'));
    const elsewhere = (name, value) => { page.server.values[name] = value; page.server.tokens[name] = (page.server.tokens[name] || 0) + 1; };
    const before = heads();
    const remove = inside(before[2], '[data-fallback-remove]');  // the twin with the wide window
    const answer = deferred();
    page.ctx.ask = async (question) => { page.asked.push(question); await answer.promise; return true; };
    remove.focus();
    const pressing = page.press(remove);
    await settle();
    assert.match(page.asked[0]?.title, /Remove fallback 3, gpt-b\?/);
    // While Remove asks, another device swaps the twins' windows: each head goes with its entry, the pressed one stays.
    elsewhere(MODEL_CONTEXT_KEY, { fallback: [128000, 0, 0] });
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.ok([2, 1, 0].every((from, at) => heads()[at] === before[from]), 'each head goes with its entry');
    assert.ok(page.container.contains(remove));
    answer.resolve();
    await pressing;
    assert.deepEqual([page.server.posts.length, page.server.checker.length], [0, 0], 'the list it was pressed on is gone: nothing is sent');
    assert.match(page.container.querySelector('[data-entry-result]').textContent, /Changed on another device/);
    assert.equal(page.document.activeElement, remove, 'the caret is back on the Remove that was pressed');
    await page.press(remove);  // a fresh press: that twin, now the first, goes
    assert.deepEqual([page.server.values[key], page.server.values[MODEL_CONTEXT_KEY].fallback], ['moonshotai/kimi, openai::gpt-b', [0, 0]]);
    // The lane changed elsewhere: a Move on the list as shown is refused, the next one moves under the lane as read.
    elsewhere('USE_LOCAL_FALLBACK', true);
    const move = inside(heads()[0], '[data-fallback-move="1"]');
    move.focus();
    await page.press(move);
    assert.equal(page.server.values[key], 'moonshotai/kimi, openai::gpt-b');
    assert.equal(page.document.activeElement, move);
    await page.press(move);
    assert.equal(page.server.values[key], 'openai::gpt-b, moonshotai/kimi');
    assert.ok('USE_LOCAL_FALLBACK' in page.server.posts.at(-1).precondition, 'the lane stands as read under the lock');
});

test('how images reach a model stands right under Vision model, one row each with its own writer, found by its old names', async (t) => {
    const page = await open(t, 'models');
    const vision = page.container.querySelector('[data-setting-row="models:vision"]');
    const images = page.container.querySelectorAll('[data-setting-row="OUROBOROS_IMAGE_INPUT_MODE"]');
    assert.equal(images.length, 1, 'drawn once');
    assert.equal(vision.nextElementSibling, images[0], 'directly under the vision model');
    assert.notEqual(page.container.querySelector('[data-setting-row="models:light"]').nextElementSibling, images[0]);
    assert.equal(inside(vision, '.ui-row-title').textContent, 'Vision model');
    assert.equal(inside(images[0], '.ui-row-title').textContent, 'Images for models');
    // The mode keeps its four choices and its explanation; its select writes its key alone, the door writes nothing.
    const select = inside(images[0], 'select');
    assert.deepEqual(select.querySelectorAll('option').map((option) => option.getAttribute('value')), ['auto', 'caption', 'inline', 'off']);
    assert.ok(inside(images[0], '.settings-row-more'), 'its More stays');
    select.value = 'caption';
    await page.change(select);
    assert.deepEqual(routed(page.server), { checker: [], generic: ['OUROBOROS_IMAGE_INPUT_MODE'] });
    await page.press(vision);
    assert.deepEqual(page.opened, ['models/role/vision']);
    assert.deepEqual(routed(page.server), { checker: [], generic: ['OUROBOROS_IMAGE_INPUT_MODE'] }, 'the door opens, it writes nothing');
    // The words the owner knew still find both rows.
    const { searchEntries, searchSettings } = await import('../modules/settings_home.js');
    const entries = searchEntries({ forms: [] });
    for (const [words, id] of [['Images for models without vision', 'OUROBOROS_IMAGE_INPUT_MODE'],
        ['When a model cannot read images', 'OUROBOROS_IMAGE_INPUT_MODE'], ['Vision', 'models:vision']]) {
        assert.ok(searchSettings(words, entries).some((hit) => hit.id === id), `${id} by "${words}"`);
    }
});

test('a route is said in the owner\'s words', () => {
    assert.deepEqual(routeWords('claudexor::codex=gpt-x'), { name: 'gpt-x', mark: 'codex', label: 'Codex',
        source: 'Codex subscription · your accounts in turn' });
    assert.equal(routeWords('anthropic@work::claude-opus').source, 'Anthropic (work) · by API key');
    assert.equal(routeWords('google/gemini-pro').name, 'gemini-pro');
    assert.deepEqual(routeWords('', { follows: 'Light' }), { name: 'Light model', source: '', mark: '', label: '', follows: true });
    assert.equal(routeWords('openai::x', { local: true }).name, 'Local model');
});

test('a subscription is named by the one answer of its source: the record\'s label, else its own known name', () => {
    // A held descriptor's label is authoritative; without one the source's exact known name stands, and an id no
    // mark table entry reads keeps its own spelling — never a guessed product name.
    const sources = [{ id: 'claude', label: 'Claude Code', credentialHarness: 'claude' }];
    assert.deepEqual(routeWords('claudexor::claude=claude-opus-5-5', { modelSources: sources }),
        { name: 'claude-opus-5-5', mark: 'claude', label: 'Claude Code',
            source: 'Claude Code subscription · your accounts in turn' });
    assert.equal(routeWords('claudexor::claude=claude-opus-5-5').label, 'Claude Code',
        'no descriptor: its own known name, the same answer before and after any read');
    assert.equal(routeWords('claudexor::future=gpt-x').label, 'future',
        'no descriptor and no mark entry: the id stays itself, never a guessed product name');
    assert.equal(routeWords('claudexor::claude=claude-opus-5-5', { account: 'studio-01', modelSources: sources }).source,
        'Claude Code subscription · account studio-01');
});

// The Models list's Main and fallback rows: their marks and source labels come from the catalogue a model sheet
// already holds. Nothing here reads the catalogue; a descriptor adopted later reaches only those slots in place.
test('the Models Main row wears its descriptor\'s mark and name, and a later descriptor reaches only them and fallback names', async (t) => {
    t.after(() => modelCatalog.adopt({ items: [], model_sources: [] }));
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'agy', label: 'Antigravity work', credentialHarness: 'agy' }] });
    const value = 'claudexor::agy=claude-opus-5-5';
    const page = await open(t, 'models', { values: {
        OUROBOROS_MODEL: value,
        OUROBOROS_MODEL_LIGHT: 'claudexor::agy=claude-light',
        OUROBOROS_MODEL_FALLBACKS: 'claudexor::agy=claude-sonnet-5-5, openai::gpt-b',
        OUROBOROS_MODEL_ACCOUNTS: { main: 'studio-01', fallback: ['studio-02', ''] },
    } });
    const row = () => page.container.querySelector('.models-main-row');
    const meta = () => inside(row(), '.models-main-meta');
    const markNode = () => inside(meta(), '.model-source-mark');
    const fbRow = head(page.container, 'fallback/1');
    const fbMeta = inside(fbRow, '.ui-row-meta');
    const fbAuthored = inside(fbMeta, '[data-i18n-authored]');
    const fbMove = inside(fbRow, '[data-fallback-move="1"]');
    const lightValue = () => inside(page.container.querySelector('[data-setting-row="models:light"]'), '[data-row-value]').textContent;
    const catalogueReads = () => page.calls.filter((url) => String(url).startsWith('/api/model-catalog')).length;
    fbMove.focus();
    // Already held: the descriptor's mark and name at first paint on Main and fallback, with no read of this page's own.
    const reads = catalogueReads();
    assert.equal(markNode().getAttribute('viewBox'), '0 0 180 180', 'a held descriptor draws its mark at first paint');
    assert.match(meta().textContent, /Antigravity work subscription · account studio-01/);
    assert.equal(inside(meta(), '[data-i18n-authored]').textContent, 'Antigravity work', 'the name is authored, not chrome');
    assert.equal(fbMeta.textContent, 'Antigravity work subscription · account studio-02');
    assert.equal(fbAuthored.textContent, 'Antigravity work');
    assert.equal(lightValue(), 'claude-light', 'other role doors show only the model name');
    // A read gap (another window's cleared list): the saved source keeps its own mark and its own known name.
    const rowNode = row();
    modelCatalog.adopt({ items: [], model_sources: [] });
    await settle();
    assert.equal(row(), rowNode, 'the card is not redrawn for a mark');
    assert.equal(inside(markNode(), 'path').getAttribute('d'), HARNESS_MARKS.agy.path, 'no descriptor: its own exact mark stays');
    assert.match(meta().textContent, /Antigravity subscription · account studio-01/s,
        'without a record the source\'s own known name stands, never a brand guessed beyond its mark entry');
    assert.equal(head(page.container, 'fallback/1'), fbRow, 'the fallback row stays mounted');
    assert.equal(page.document.activeElement, fbMove, 'focus stays on the fallback control');
    assert.equal(fbMeta.textContent, 'Antigravity subscription · account studio-02');
    assert.equal(fbAuthored.textContent, 'Antigravity');
    // A descriptor adopted later names the source its own way: only Main's meta and the fallback's authored span change.
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'agy', label: 'Antigravity work', credentialHarness: 'agy' }] });
    await settle();
    assert.equal(row(), rowNode, 'the card is not redrawn for a mark');
    assert.equal(inside(meta(), '.model-source-mark').getAttribute('viewBox'), '0 0 180 180', 'still the same Antigravity mark');
    assert.match(meta().textContent, /Antigravity work subscription · account studio-01/);
    assert.equal(head(page.container, 'fallback/1'), fbRow);
    assert.equal(inside(fbMeta, '[data-i18n-authored]'), fbAuthored, 'only the authored name updates in place');
    assert.equal(page.document.activeElement, fbMove);
    assert.equal(fbMeta.textContent, 'Antigravity work subscription · account studio-02');
    assert.equal(lightValue(), 'claude-light', 'other role doors gain no source text');
    assert.equal(catalogueReads(), reads, 'no read for a mark');
    // A matching settings reread keeps the mounted fallback row and its focused control.
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.equal(head(page.container, 'fallback/1'), fbRow);
    assert.equal(page.document.activeElement, fbMove);
    assert.equal(fbMeta.textContent, 'Antigravity work subscription · account studio-02');
    // The same descriptor again is a no-op: the drawn nodes stay the ones the owner sees.
    const mark = inside(meta(), '.model-source-mark');
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'agy', label: 'Antigravity work', credentialHarness: 'agy' }] });
    await settle();
    assert.equal(inside(meta(), '.model-source-mark'), mark, 'an unchanged result writes nothing');
    assert.equal(inside(fbMeta, '[data-i18n-authored]'), fbAuthored);
    // A descriptor that names no credential harness is no evidence of one: the generic mark stays.
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'agy', label: 'Antigravity work', credentialHarness: '' }] });
    await settle();
    assert.equal(inside(inside(meta(), '.model-source-mark'), 'path').getAttribute('d'), GENERIC_HARNESS_MARK.path,
        'an unbound opaque id is never branded');
    assert.doesNotMatch(meta().innerHTML, /viewBox="0 0 180 180"/);
    // Unmount detaches the catalogue listener.
    page.handle.unmount();
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'agy', label: 'Antigravity after unmount', credentialHarness: 'agy' }] });
    await settle();
    assert.equal(fbMeta.textContent, 'Antigravity work subscription · account studio-02');
});

test('the Models summary keeps provider marks and key warnings on flag-off chat slots, and preserves the labelled Vision/Safety boundary', async (t) => {
    t.after(() => modelCatalog.adopt({ items: [], model_sources: [] }));
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'codex', label: 'Codex Work', credentialHarness: 'codex' }] });
    assert.deepEqual(routeWords('claudexor::codex=gpt-main (local)', { local: true, account: 'studio-01' }),
        { name: 'Local model', source: 'On this computer', mark: '', label: '' });
    const page = await open(t, 'models', { values: {
        OUROBOROS_MODEL: 'claudexor::codex=gpt-main (local)',
        OUROBOROS_MODEL_LIGHT: '',
        OUROBOROS_MODEL_SAFETY: '',
        OUROBOROS_MODEL_VISION: 'anthropic::claude-v (local)',
        OUROBOROS_MODEL_FALLBACKS: 'claudexor::codex=gpt-fb (local), anthropic::claude-a (local)',
        USE_LOCAL_MAIN: false, USE_LOCAL_LIGHT: false, USE_LOCAL_FALLBACK: false,
        [MODEL_ACCOUNTS_KEY]: { main: 'studio-01', fallback: ['studio-02', ''] },
        OUROBOROS_CONNECTIONS: [{ kind: 'anthropic', name: 'default', enabled: false }],
    } });
    const mainCard = page.container.querySelector('.models-main');
    const mainMeta = inside(mainCard, '.models-main-meta');
    assert.equal(inside(mainCard, '.models-main-name').textContent, 'gpt-main (local)');
    assert.match(mainMeta.textContent, /Codex Work subscription · account studio-01/);
    assert.ok(inside(mainMeta, '.model-source-mark'));
    assert.equal(mainMeta.getAttribute('data-tone'), null);
    assert.match(inside(head(page.container, 'fallback/1'), '.ui-row-meta').textContent, /Codex Work subscription · account studio-02/);
    const fallbackApi = inside(head(page.container, 'fallback/2'), '.ui-row-meta');
    assert.match(fallbackApi.textContent, /Anthropic.*off/i);
    assert.equal(fallbackApi.getAttribute('data-tone'), 'warn');
    const visionRow = page.container.querySelector('[data-setting-row="models:vision"]');
    assert.equal(inside(visionRow, '[data-row-value]').textContent, 'Local model');
    assert.equal(inside(visionRow, '[data-setting-meta]').getAttribute('data-tone'), null);
    // Safety follows Main's network route and pin via Light. The inherited 64K is a setting, not a measured limit.
    assert.equal(inside(page.container.querySelector('[data-setting-row="models:safety"]'), '[data-row-value]').textContent,
        'gpt-main (local) · account studio-01 · 64K window setting · as Main, via Light');
    const safety = await open(t, 'models/role/safety');
    assert.equal(safety.container.querySelector('.settings-page-lead').textContent,
        'Checks selected actions before they run. Empty uses the Light model.');
    modelCatalog.adopt({ items: [], model_sources: [{ id: 'codex', label: 'Codex Renamed', credentialHarness: 'codex' }] });
    await settle();
    assert.match(mainMeta.textContent, /Codex Renamed subscription/);
    assert.match(inside(head(page.container, 'fallback/1'), '.ui-row-meta').textContent, /Codex Renamed subscription/);
});

test('a saved local-model setting says it applies when the local model is restarted, never a restart of Ouroboros', async (t) => {
    const rows = rowsOf('models/local');
    assert.deepEqual(rows.map((row) => row.id), ['LOCAL_MODEL_SOURCE', 'LOCAL_MODEL_FILENAME', 'LOCAL_MODEL_CONTEXT_LENGTH',
        'LOCAL_MODEL_N_GPU_LAYERS', 'LOCAL_MODEL_PORT', 'LOCAL_MODEL_CHAT_FORMAT']);
    for (const row of rows) {
        const line = outcomeLine(row, { state: 'saved', effect: 'local_model', withheld: '', old: 'before', new: 'after', token: 't', message: '', code: '' });
        if (row.control.kind === 'text') {
            assert.equal(line.text, 'Saved · applies when the local model is restarted', row.id);
            assert.equal(line.details, 'before', 'the free-text value belongs in raw Details');
        } else {
            assert.match(line.text, /^Saved · applies when the local model is restarted · was before$/, row.id);
        }
        assert.doesNotMatch(line.text, /Ouroboros|after restart/i, row.id);
        // The guard fires on the wording a restart of Ouroboros would take.
        assert.match(outcomeLine(row, { state: 'saved', effect: 'restart', withheld: '', old: 'before', token: 't', message: '', code: '' }).text, /after restart/);
    }
    const page = await open(t, 'models/local', { values: { LOCAL_MODEL_SOURCE: 'org/model-GGUF', LOCAL_MODEL_FILENAME: 'm.gguf', LOCAL_MODEL_PORT: 8766,
        LOCAL_MODEL_N_GPU_LAYERS: -1, LOCAL_MODEL_CONTEXT_LENGTH: 16384, LOCAL_MODEL_CHAT_FORMAT: '' } });
    const text = page.container.textContent;
    for (const word of ['Start', 'Stop', 'Test tool calling', 'Install the local runtime']) assert.ok(text.includes(word), word);
    assert.doesNotMatch(text, /Restart/);
    assert.doesNotMatch(readFileSync(new URL('../modules/settings_local_model.js', import.meta.url), 'utf8'), /Restart (now|Ouroboros)|restart_required|['"]restart['"]/);
    assert.deepEqual(localModelStatusWords({ status: 'ready', context_length: 16384 }), { text: 'Ready · context 16384', tone: 'ok' });
    assert.deepEqual(localModelStatusWords({ status: 'error', error: 'no such file' }), { text: 'Error · no such file', tone: 'danger' });
});

test('the local model says where it computes, and a cleared GPU layers field starts with -1', () => {
    const words = (gpu, status = 'ready') => localModelStatusWords({ status, context_length: 65536, gpu }).text;
    assert.equal(words({ layers: -1, note: '' }), 'Ready · context 65536 · on the GPU');
    assert.equal(words({ layers: 12, note: '' }), 'Ready · context 65536 · started with 12 GPU layers',
        "the owner's number is a launch parameter, not a measured placement");
    assert.equal(words({ layers: 0, note: '' }), 'Ready · context 65536 · on the processor');
    assert.equal(words({ layers: 0, note: 'this runtime reports no GPU' }),
        'Ready · context 65536 · on the processor: this runtime reports no GPU');
    assert.equal(words(undefined), 'Ready · context 65536', 'an older core reports no gpu: nothing is claimed');
    const cause = 'the GPU ran out of memory or failed to load it';
    const reason = `${cause}. To skip the GPU attempt, set Layers on the GPU to 0`;
    assert.equal(words({ layers: 0, note: reason }, 'loading'), `Loading · on the processor: ${reason}`,
        'an Auto start that left the GPU says why while it loads on the processor');
    assert.equal(words({ layers: -1, note: '' }, 'loading'), 'Loading');
    assert.equal(localModelStatusWords({ status: 'error', error: 'Server process exited during startup (code 1)',
        gpu: { layers: 0, note: cause } }).text, `Error · on the processor: ${cause} · Server process exited during startup (code 1)`,
        'a processor start that failed too keeps the first reason beside its own');
    assert.equal(words({ layers: null, note: '' }), 'Ready · context 65536',
        "the server's CONFIG_FILE sets the layers: nothing is said about the GPU or the processor");
    assert.deepEqual(['', ' ', 'many', '-1', '0', '12'].map(launchGpuLayers), [-1, -1, -1, -1, 0, 12]);
    // Only an empty port takes the default. The server validates the range and rejects malformed text;
    // hex, octal and fractions that double precision erases are malformed text, not silent integers, exponent or not.
    assert.deepEqual(
        ['', '0', '8888', '8888.0', '8.888e3', '88880e-1', '080', 'abc', '-1', '9007199254740993',
         '0x22b8', '0b1011', '0o17', '65535.000000000001', '65535.000000000001e0', '65535000000000001e-12', '6553.55e1',
         '1e400', '0e-400', '8_888'].map(launchPort),
        [8766, 0, 8888, 8888, 8888, 8888, 80, 'abc', -1, '9007199254740993',
         '0x22b8', '0b1011', '0o17', '65535.000000000001', '65535.000000000001e0', '65535000000000001e-12', '6553.55e1',
         '1e400', 0, '8_888']);  // text the row refuses stays text: the server reads no number in it either
    assert.match(rowById('LOCAL_MODEL_N_GPU_LAYERS').meta, /-1 puts every layer there when the runtime finds a GPU; 0 keeps the model on the processor/);
});

test('Stop ends a local model that is still loading, as well as a ready one', async (t) => {
    const page = await open(t, 'models/local', { values: { LOCAL_MODEL_SOURCE: 'org/model-GGUF', LOCAL_MODEL_FILENAME: 'm.gguf',
        LOCAL_MODEL_PORT: 8766, LOCAL_MODEL_N_GPU_LAYERS: -1, LOCAL_MODEL_CONTEXT_LENGTH: 80000, LOCAL_MODEL_CHAT_FORMAT: '' } });
    const stop = page.container.querySelector('#btn-local-stop');
    for (const [status, offered] of [['loading', true], ['ready', true], ['error', false], ['downloading', false], ['offline', false]]) {
        page.routes.set('/api/local-model/status', async () => response({ status, gpu: { layers: -1, note: '' } }));
        page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/local' } });
        await settle(30);
        assert.equal(stop.disabled, !offered, status);
    }
});

// What GET /api/local-model/status answers when the installed loader could not read a model file: the Python half of the
// fixture makes these answers from the ended server's own stderr (tests/test_local_server_launch.py).
const PARITY = JSON.parse(readFileSync(new URL('./fixtures/local_model_refusal_parity.json', import.meta.url), 'utf8'));
const REFUSALS = PARITY.cases;
const REFUSED = REFUSALS[0].answer;
const SUMMARY = 'Local model settings are not applied to a ready model. Use the local model controls to start it.';
const LOCAL_MODEL = { LOCAL_MODEL_SOURCE: 'org/model-GGUF', LOCAL_MODEL_FILENAME: 'm.gguf', LOCAL_MODEL_PORT: 8766, LOCAL_MODEL_N_GPU_LAYERS: -1,
    LOCAL_MODEL_CONTEXT_LENGTH: 80000, LOCAL_MODEL_CHAT_FORMAT: '' };
const LAUNCH = { source: 'org/model-GGUF', filename: 'm.gguf', port: 8766, n_gpu_layers: -1, n_ctx: 80000, chat_format: '' };
const state = (status, runtimeStatus, extra = {}) => ({ status, runtime_status: runtimeStatus, error: null, ...extra });

/** Drive the mounted Local model page with recorded HTTP requests and server status snapshots. */
async function localModelPage(t, { managed = false } = {}) {
    const meta = managed ? { policy_state: { deployment: { source: 'file', version: 1 } } } : {};
    const page = await open(t, 'models/local', { values: LOCAL_MODEL, meta });
    const find = page.container.querySelector.bind(page.container);  // the stub knows no `a b`: the fields Start reads
    page.container.querySelector = (selector) => selector.split(' ').reduce((node, part) => node && (node === page.container ? find(part) : inside(node, part)), page.container);
    const install = page.container.querySelector('#btn-local-install-runtime');
    const asked = [];
    const offer = managed ? 'managed' : 'offered';
    let current = state('offline', 'ok', { runtime_install: offer });
    const doors = { start: async () => response({ status: 'starting' }) };
    page.routes.set('/api/local-model/status', async () => response(current));
    page.routes.set('/api/local-model/install-runtime', async (_url, init) => {
        const body = JSON.parse(init.body);
        asked.push(body);
        current = { ...current, runtime_status: 'installing', pending_start: body.start_after_install };
        return response({ status: 'installing' });
    });
    page.routes.set('/api/local-model/start', async (_url, init) => { asked.push(JSON.parse(init.body)); return doors.start(); });
    // A Start whose runtime check failed: the server records what it found (`_record_unusable_runtime`), then answers
    // 412 with it, after `late` when given; a status read answers that record until something newer replaces it.
    const refuse = (said, late = null) => {
        doors.start = async () => {
            current = { ...state('error', 'missing', { error: said.message, runtime_load_error: said.runtime_load_error || '',
                runtime_check_error: said.runtime_check_error || '' }), runtime_install: said.runtime_install };
            await late;
            return response({ error: 'runtime_missing', ...said }, 412);
        };
    };
    return { ...page, install, asked, doors, refuse,
        status: async (answer) => {
            current = 'runtime_install' in answer ? answer : { runtime_install: offer, ...answer };
            page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/local' } });
            await settle(30);
        },
        press: async (button) => {
            assert.deepEqual([button.hidden, button.disabled], [false, false]);
            await button.fire('click');
            await settle();
        },
        field: (key) => page.container.querySelector(`[data-setting-row="${key}"] [data-setting-control]`),
        offered: () => (install.hidden ? '' : install.textContent),
        words: () => page.container.querySelector('#local-model-status').textContent,
        action: () => page.container.querySelector('#local-model-action-status').textContent,
        pending: () => { const node = page.container.querySelector('[data-local-model-pending]'); return node.hidden ? '' : node.textContent; },
        note: () => page.container.querySelectorAll('[data-local-model-runtime-note]').filter((node) => !node.hidden) };
}

for (const { name, answer, managed, shown } of REFUSALS) {
    test(`a start that ended on ${name}: the page offers what this installation may do and keeps the loader's words`, async (t) => {
        const page = await localModelPage(t, { managed });
        await page.status(answer);
        assert.equal(page.offered(), shown.button);
        assert.deepEqual(page.note().map((node) => node.dataset.localModelRuntimeNote), shown.note ? [shown.note] : []);
        // The phrase setup shows in its status (onboarding_wizard_render.test.js), here beside the Update it names.
        assert.deepEqual(page.note().map((node) => node.textContent), shown.note ? [localModelRefusal(answer).text] : []);
        assert.equal(page.words(), `Error · ${answer.error_summary}`);
        assert.ok(page.container.querySelector('#local-model-status').matches(EXCLUDE_SELECTOR));
        const details = page.container.querySelector('#local-model-diagnostics');
        const raw = details.querySelector('#local-model-diagnostic-text');
        assert.equal(raw.textContent, answer.error);
        assert.ok(raw.matches(EXCLUDE_SELECTOR));
        assert.equal(details.querySelector('summary').closest(EXCLUDE_SELECTOR), null);
        assert.equal(details.hidden, false);
        await page.status(state('loading', 'ok'));
        assert.deepEqual([page.offered(), page.note()], ['', []]);
        assert.equal(page.container.querySelector('#local-model-diagnostics').hidden, true);
        assert.deepEqual(page.asked, [], 'nothing installs or starts by itself');
    });
}

test('an answer that does not say who installs the runtime offers nothing until one says it', async (t) => {
    const page = await localModelPage(t);
    // The key named but empty: the helper leaves it out of the answer, as an internal failure's answer has none.
    for (const answer of [{ ...REFUSED, runtime_install: undefined }, { ...state('offline', 'missing'), runtime_install: undefined }]) {
        await page.status(answer);
        assert.deepEqual([page.offered(), page.note()], ['', []], answer.runtime_status);
    }
    await page.status(REFUSED);
    assert.equal(page.offered(), 'Update runtime and start model again', 'the next answer that says it gives the choice back');
});

test('Update sends the selected model once and can leave Settings immediately', async (t) => {
    const page = await localModelPage(t);
    await page.status({ ...REFUSED, settings_application: { summary: SUMMARY, pending_keys: [] } });
    assert.equal(page.pending(), '', 'beside the refused file\'s own advice and its Update, no reminder to start the model');
    const selected = { ...LAUNCH, port: 8801, n_ctx: 16384, n_gpu_layers: 0, chat_format: 'chatml' };
    for (const [key, value] of Object.entries({ LOCAL_MODEL_PORT: selected.port, LOCAL_MODEL_CONTEXT_LENGTH: selected.n_ctx,
        LOCAL_MODEL_N_GPU_LAYERS: selected.n_gpu_layers, LOCAL_MODEL_CHAT_FORMAT: selected.chat_format })) page.field(key).value = String(value);
    await page.press(page.install);
    assert.deepEqual(page.asked, [{ start_after_install: selected }]);
    assert.equal(page.words(), 'Installing the local runtime. Then starting org/model-GGUF · m.gguf.');
    await page.status(state('loading', 'ok'));
    assert.deepEqual(page.asked, [{ start_after_install: selected }], 'a read never sends Start');
});

test('the reminder to start the model gives way to a refused model file, and a difference from the running model never does', async (t) => {
    const page = await localModelPage(t);
    const differ = 'Saved local model settings differ from the running model. Use Stop, then Start to apply them.';
    const reminder = { summary: SUMMARY, pending_keys: [] };
    for (const [answer, shown] of [[{ ...REFUSED, settings_application: reminder }, ''],
        [state('error', 'model_refused_after_update', { settings_application: reminder }), ''],
        [state('offline', 'ok', { settings_application: reminder }), SUMMARY],
        [state('ready', 'ok', { settings_application: { summary: differ, pending_keys: ['LOCAL_MODEL_PORT'] } }), differ],
        [{ ...REFUSED, settings_application: { summary: differ, pending_keys: ['LOCAL_MODEL_PORT'] } }, differ]]) {
        await page.status(answer);
        assert.equal(page.pending(), shown, `${answer.status} ${answer.runtime_status}`);
    }
});

test('a Start refused before another window began the install is told by the status after it, never painted over it', async (t) => {
    // The 412 left the server's record of its check; Settings in another window then installed the runtime: the 412
    // that arrives late paints neither the missing runtime, nor Install, nor its pip line over the install.
    const page = await localModelPage(t);
    await page.status(state('offline', 'missing'));
    const late = deferred();
    page.refuse({ message: PARITY.missing.offered, hint: 'pip install llama-cpp-python[server]', runtime_install: 'offered' },
        late.promise);
    await page.press(page.container.querySelector('#btn-local-start'));
    await page.status(state('offline', 'installing', { pending_start: LAUNCH }));  // the other window's Install
    late.resolve();
    await settle();
    assert.deepEqual([page.words(), page.offered(), page.container.querySelector('#local-model-test-result').textContent],
        ['Installing the local runtime. Then starting org/model-GGUF · m.gguf.', '', '']);
    assert.deepEqual(page.asked, [LAUNCH]);
});

test('Start and Update send the same normalized port and leave rejection to the server', async (t) => {
    const page = await localModelPage(t);
    await page.status(REFUSED);
    const reply = (port, status) => !Number.isInteger(port) || port < 1 || port > 65535
        ? response({ error: 'Invalid local model settings: invalid port' }, 400) : response({ status });
    page.doors.start = async () => reply(page.asked.at(-1).port, 'starting');
    page.routes.set('/api/local-model/install-runtime', async (_url, init) => {
        const body = JSON.parse(init.body);
        page.asked.push(body);
        return reply(body.start_after_install.port, 'installing');
    });
    for (const [text, port] of [['', 8766], ['0', 0], ['8888', 8888], ['8888.0', 8888], ['8.888e3', 8888], ['abc', 'abc']]) {
        const invalid = port === 0 || port === 'abc';
        page.field('LOCAL_MODEL_PORT').value = text;
        await page.press(page.container.querySelector('#btn-local-start'));
        assert.match(page.action(), invalid ? /^The model could not start\..*invalid port$/ : /^$/, text);
        await page.press(page.install);
        assert.match(page.action(), invalid ? /^Installation failed\..*invalid port$/ : /^$/, text);
        assert.deepEqual(page.asked.splice(0), [{ ...LAUNCH, port }, { start_after_install: { ...LAUNCH, port } }], text);
    }
});

test('the Port row saves only text that names a port exactly, as Start reads it', async (t) => {
    // Leaving the field saves through the rows' one number parser: here it reads `exactInteger`, so neither hex nor a
    // fraction a double rounds away is saved as another port that a later Start or Update would send.
    const page = await localModelPage(t);
    const field = page.field('LOCAL_MODEL_PORT');
    for (const text of ['65535.000000000001e0', '0x22b8', '8888.5', '0']) {
        field.value = text;
        await page.change(field);
        assert.equal(page.container.querySelector('#setting-LOCAL_MODEL_PORT-result').textContent,
            'Not saved. Enter a number from 1 to 65535.', text);
    }
    for (const text of ['8.888e3', '9000.0']) {
        field.value = text;
        await page.change(field);
    }
    assert.deepEqual(page.server.posts.map(({ settings }) => settings), [{ LOCAL_MODEL_PORT: 8888 }, { LOCAL_MODEL_PORT: 9000 }]);
});

test('a file the loader refused under CONFIG_FILE is the file CONFIG_FILE names, never one to choose in Settings', async (t) => {
    const retried = state('error', 'model_refused_after_update', { runtime_install: 'offered' });
    for (const answer of [REFUSED, REFUSALS[1].answer, retried]) {
        const { kind, text } = localModelRefusal({ ...answer, config_file_override: true });
        assert.equal(kind, localModelRefusal(answer).kind, answer.runtime_status);
        assert.match(text, /the model file CONFIG_FILE names/);
        assert.doesNotMatch(text, /choose another|selected model file|this model file/);
    }
    assert.match(localModelRefusal({ ...REFUSED, config_file_override: true }).text, /If that file is incomplete, download it again/);
    const page = await localModelPage(t);
    await page.status({ ...retried, error: 'Unknown tokenizer for selected model', config_file_override: true });
    assert.deepEqual(page.note().map((node) => [node.dataset.localModelRuntimeNote, node.textContent]),
        [['retried', 'After installation, the runtime could not read the model file CONFIG_FILE names. Check that file, or name another one in CONFIG_FILE.']]);
    assert.equal(page.offered(), '', 'no automatic second update');
});

test('a freshly opened window can stop the pending model and discards a late status after Stop', async (t) => {
    const observer = await localModelPage(t);
    const selected = { ...LAUNCH, source: 'org/another-model' };
    await observer.status(state('offline', 'installing', { pending_start: selected, settings_application: { summary: SUMMARY } }));
    assert.equal(observer.words(), 'Installing the local runtime. Then starting org/another-model · m.gguf.');
    assert.equal(observer.pending(), '');
    const stop = observer.container.querySelector('#btn-local-stop');
    const late = deferred();
    const poll = observer.routes.get('/api/local-model/status');
    observer.routes.set('/api/local-model/status', () => late.promise);
    await observer.status(state('offline', 'ok'));
    observer.routes.set('/api/local-model/status', poll);
    observer.routes.set('/api/local-model/stop', async () => response({ status: 'stopped' }));
    await observer.press(stop);
    late.resolve(response(state('offline', 'installing', { pending_start: selected })));
    await settle();
    assert.equal(stop.disabled, true);
    assert.equal(observer.words(), 'Offline');
    await observer.status(PARITY.after_refusal.install_ok);  // the server's own shape after an install
    await observer.status(state('error', 'model_refused_after_update', { error: 'Unknown tokenizer for selected model' }));
    assert.deepEqual([observer.offered(), observer.note()[0].dataset.localModelRuntimeNote], ['', 'retried']);
    assert.match(observer.words(), /Unknown tokenizer for selected model/);
    assert.deepEqual(observer.asked, []);
});

test('clearing the source changes the update button before the press and asks only for an install', async (t) => {
    const page = await localModelPage(t);
    await page.status(REFUSED);
    const source = page.field('LOCAL_MODEL_SOURCE');
    source.value = '';
    await page.container.fire('input', { target: source });
    assert.equal(page.offered(), 'Update the local runtime');
    await page.press(page.install);
    assert.deepEqual(page.asked, [{}]);
    await page.status({ ...PARITY.after_refusal.install_error, runtime_install_log: 'installer failed' });
    assert.equal(page.container.querySelector('#local-model-diagnostic-text').textContent, 'installer failed');
    assert.equal(page.offered(), 'Retry runtime installation');
});

test('a managed deployment offers no install or update, says whose runtime it is and gives no pip to run', async (t) => {
    const page = await localModelPage(t, { managed: true });
    for (const answer of [{ ...REFUSED, runtime_install: 'managed' }, state('offline', 'missing'), state('error', 'install_error', { runtime_install_log: 'earlier' })]) {
        await page.status(answer);
        assert.equal(page.offered(), '', answer.runtime_status);
    }
    page.refuse({ message: PARITY.missing.managed, runtime_install: 'managed' });
    await page.press(page.container.querySelector('#btn-local-start'));
    assert.equal(page.words(), 'Error · ' + PARITY.missing.managed);
    assert.deepEqual([page.action(), page.note()], ['', []]);
    assert.equal(page.offered(), '');
    assert.doesNotMatch(page.container.querySelector('#local-model-test-result').textContent, /pip/);
    assert.deepEqual(page.asked, [LAUNCH]);
});

test('another window owns the accepted install and a fresh retry keeps its own label', async (t) => {
    const page = await localModelPage(t);
    await page.status(state('error', 'install_error'));
    assert.equal(page.offered(), 'Retry installation and start model');
    page.routes.set('/api/local-model/install-runtime', async () => response({ status: 'already_installing' }));
    await page.press(page.install);
    await page.status(state('offline', 'installing', { pending_start: LAUNCH, config_file_override: true }));
    assert.match(page.action(), /not queued/);
    assert.match(page.words(), /CONFIG_FILE/);
    assert.ok(!page.words().includes(LAUNCH.source));
    assert.deepEqual(page.asked, []);
});

test("an install's own record outranks the last start's error, in its words, its tone and its Details", async (t) => {
    // An older server's answer still carries the refused start's error beside the install's state.
    for (const [runtime, text, tone, log] of [['installing', 'Installing the local runtime…', 'muted', ''],
        ['install_ok', 'Offline · runtime installed', 'muted', ''], ['install_error', 'Offline · the runtime install failed', 'danger', 'pip said no']]) {
        const stale = { ...REFUSED, runtime_status: runtime, runtime_install_log: log };
        assert.deepEqual(localModelStatusWords(stale), { text, tone }, runtime);
        assert.equal(localModelDiagnostic(stale), log, runtime);
        const shown = PARITY.after_refusal[runtime];  // what this server answers: tests/test_local_server_launch.py
        if (shown) assert.deepEqual(localModelStatusWords({ ...shown, runtime_install_log: log }), { text, tone }, runtime);
    }
    const page = await localModelPage(t);
    await page.status(REFUSED);
    await page.status({ ...REFUSED, runtime_status: 'install_ok' });
    assert.equal(page.words(), 'Offline · runtime installed');
    assert.equal(page.container.querySelector('#local-model-diagnostics').hidden, true, 'no Details of the earlier start');
});

test('a first install asks nothing; an install over an installed runtime is an update the person confirms or cancels', async (t) => {
    const page = await localModelPage(t);
    const questions = [];
    let answer = false;
    page.ctx.ask = async (question) => { questions.push(question); return answer; };
    // No runtime is installed: the server takes the verified version, and the press goes straight to it.
    await page.status(state('offline', 'missing', { runtime_package_version: '', runtime_verified_version: '0.3.38' }));
    await page.press(page.install);
    assert.deepEqual([questions.length, page.asked.splice(0)], [0, [{ start_after_install: LAUNCH }]]);
    // One is installed and could not read the file: the same press would take the newest release. Cancel sends nothing.
    await page.status({ ...REFUSED, runtime_package_version: '0.3.19', runtime_verified_version: '0.3.38' });
    await page.press(page.install);
    assert.equal(questions.length, 1);
    assert.deepEqual([questions[0].title, questions[0].confirmLabel, questions[0].bodyParams],
        ['Update the local runtime?', 'Update', { installed: '0.3.19', verified: '0.3.38' }]);
    // It says what pip takes and what follows if that is newer than the verified version; the newest may be the verified one.
    assert.match(questions[0].body, /^This installs the newest llama-cpp-python release pip finds\. Installed now: \{installed\}\. Verified with Ouroboros: \{verified\}\. If it is newer than \{verified\}, Ouroboros has not checked it, and /);
    assert.doesNotMatch(questions[0].body, /which Ouroboros has not checked/);
    assert.deepEqual([page.asked, page.install.disabled, page.action()], [[], false, '']);
    answer = true;
    await page.press(page.install);
    assert.deepEqual([questions.length, page.asked], [2, [{ start_after_install: LAUNCH }]]);
    // The result names the version the install left, and the verified one when it is another.
    for (const [version, text] of [['0.3.38', 'Offline · runtime 0.3.38 installed'],
        ['0.3.40', 'Offline · runtime 0.3.40 installed · Ouroboros is verified with 0.3.38'], ['', 'Offline · runtime installed']]) {
        const installed = state('offline', 'install_ok', { runtime_package_version: version, runtime_verified_version: '0.3.38' });
        assert.equal(localModelStatusWords(installed).text, text);
        assert.equal(localModelStatusWords(installed, { setup: true }).text, text, 'setup says the same');
    }
    // An install that went on to start the model says the version beside that model's state, while it loads and runs.
    const started = (status, extra = {}) => state(status, 'ok', { started_after_install: true, runtime_package_version: '0.3.38',
        runtime_verified_version: '0.3.38', context_length: 80000, gpu: { layers: -1, note: '' }, ...extra });
    assert.equal(localModelStatusWords(started('ready')).text, 'Ready · context 80000 · on the GPU · runtime 0.3.38 installed');
    assert.equal(localModelStatusWords(started('ready'), { setup: true }).text, 'Ready (ctx: 80000) · runtime 0.3.38 installed');
    assert.equal(localModelStatusWords(started('loading', { runtime_package_version: '0.3.40' })).text,
        'Loading · runtime 0.3.40 installed · Ouroboros is verified with 0.3.38');
    assert.equal(localModelStatusWords(started('ready', { started_after_install: false })).text, 'Ready · context 80000 · on the GPU', 'a plain start says no install');
    const missing = { error: 'Model file not found: /models/none.gguf', started_after_install: true };
    assert.equal(localModelStatusWords(started('error', missing)).text, 'Error · Model file not found: /models/none.gguf · runtime 0.3.38 installed', 'a start the install asked for and that failed still names the engine');
});

test('a server that outlived its kill is still offered Stop, and a later Stop that ends it takes Stop away', async (t) => {
    const page = await localModelPage(t);
    const stop = page.container.querySelector('#btn-local-stop');
    const failure = 'The local model server did not stop when it was killed';
    await page.status(state('loading', 'ok', { stoppable: true }));
    page.routes.set('/api/local-model/stop', async () => response({ error: failure }, 500));
    await page.press(stop);
    assert.match(page.action(), /Stop failed/);
    await page.status(state('error', 'ok', { error: `${failure}.`, stoppable: true }));  // GET after the 500
    assert.equal(page.words(), `Error · ${failure}.`);
    assert.equal(stop.disabled, false, 'the process is still the manager\'s: Stop can be pressed again');
    page.routes.set('/api/local-model/stop', async () => response({ status: 'stopped' }));
    page.routes.set('/api/local-model/status', async () => response(state('offline', 'ok', { stoppable: false, runtime_install: 'offered' })));
    await page.press(stop);
    assert.deepEqual([page.words(), stop.disabled], ['Offline', true]);
});

test('a runtime that does not load says so, keeps its error in Details and is offered an update', async (t) => {
    const page = await localModelPage(t);
    const loaded = 'Traceback (most recent call last):\n  File "<string>", line 1, in <module>\nImportError: broken runtime';
    const details = () => [page.container.querySelector('#local-model-diagnostics').hidden,
        page.container.querySelector('#local-model-diagnostic-text').textContent];
    await page.status(state('offline', 'missing', { runtime_load_error: loaded }));
    assert.equal(page.words(), `Offline · ${PARITY.unloadable.offered}`);
    assert.deepEqual(details(), [false, loaded]);
    assert.equal(page.offered(), 'Update runtime and start model');
    await page.status(state('offline', 'missing', { runtime_load_error: '' }));
    assert.deepEqual([page.words(), page.offered(), details()[0]], [`Offline · ${PARITY.missing.offered}`, 'Install runtime and start model', true]);
    page.refuse({ message: PARITY.unloadable.offered, hint: 'pip install llama-cpp-python[server]', runtime_install: 'offered',
        runtime_load_error: loaded });
    await page.press(page.container.querySelector('#btn-local-start'));
    assert.equal(page.words(), `Error · ${PARITY.unloadable.offered}`);
    assert.deepEqual(details(), [false, loaded]);
    assert.equal(page.offered(), 'Update runtime and start model');
    assert.equal(page.container.querySelector('#local-model-test-result').textContent, 'pip install llama-cpp-python[server]');
    assert.deepEqual(page.asked, [LAUNCH], 'nothing installs by itself');
});

test('a runtime check that did not run or finish never says the runtime is absent and keeps why in Details', async (t) => {
    const page = await localModelPage(t);
    const why = "TimeoutExpired: Command '['python', '-c', 'import llama_cpp, llama_cpp.server.app']' timed out after 15 seconds";
    const shown = () => [page.words(), page.container.querySelector('#local-model-diagnostics').hidden,
        page.container.querySelector('#local-model-diagnostic-text').textContent];
    await page.status(state('offline', 'missing', { runtime_check_error: why }));
    assert.deepEqual(shown(), [`Offline · ${PARITY.unchecked.offered}`, false, why]);
    // The check, not the runtime, failed: Start checks it again, and nothing upgrades on a guess.
    assert.equal(page.offered(), '');
    page.refuse({ message: PARITY.unchecked.offered, hint: 'pip install llama-cpp-python[server]', runtime_install: 'offered',
        runtime_check_error: why });
    await page.press(page.container.querySelector('#btn-local-start'));
    assert.deepEqual(shown(), [`Error · ${PARITY.unchecked.offered}`, false, why]);
    assert.deepEqual([page.offered(), page.container.querySelector('#local-model-test-result').textContent], ['', ''],
        'whatever the 412 carries');
});

test('a slow status answer lands although the next read began before it, and an older answer never repaints a newer', async (t) => {
    // As setup reads it: every read outlasts the 3-second poll, so a newer one has always begun.
    const page = await localModelPage(t);
    const reads = [];
    page.routes.set('/api/local-model/status', () => { const read = deferred(); reads.push(read); return read.promise; });
    const poll = async () => {
        page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/local' } });
        await settle(30);
    };
    await poll();
    for (let n = 0; n < 3; n += 1) {
        await poll();  // the next read, while the one before it is still out
        reads[n].resolve(response(state('ready', 'ok', { context_length: 16384 + n })));
        await settle();
        assert.equal(page.words(), `Ready · context ${16384 + n}`, `answer ${n + 1}`);
    }
    await poll();
    reads[4].resolve(response(state('loading', 'ok')));  // a newer read answers first
    await settle();
    reads[3].resolve(response(state('ready', 'ok', { context_length: 16384 })));  // the older one, late, is stale
    await settle();
    assert.deepEqual([page.words(), reads.length], ['Loading', 5]);
});

test('translation fills the pending file locally and keeps loader output out of translation requests', async (t) => {
    // Words, not a page: this test opens none, so the overlay must not walk a page an earlier test left behind (a test
    // that opens two restores them in t.after in opening order, and the first page's document outlives it). The
    // overlay's own exclusion of the loader's words is checked on the page above, against EXCLUDE_SELECTOR.
    const leftover = globalThis.document;
    globalThis.document = undefined;
    t.after(() => { globalThis.document = leftover; });
    const key = 'Installing the local runtime. Then starting {model}.';
    applyPayload({ language: 'de', entries: { [key]: { text: 'Installation. Danach startet {model}.' } } });
    try {
        const words = localModelStatusWords({ runtime_status: 'installing', pending_start: LAUNCH }).text;
        assert.equal(words, 'Installation. Danach startet org/model-GGUF · m.gguf.');
        assert.ok(localModelStatusWords(REFUSED).text.includes(REFUSED.error_summary));
        assert.ok(pendingMisses().every((key) => !/org\/model|m\.gguf|missing tensor|Traceback/.test(key)));
    } finally {
        applyPayload({ language: 'en' });
        await flushMisses();  // English clears the test's in-memory misses without a transport call
    }
});

test('empty roles follow Main for ordinary tier and manual window (never Ultrafast or account pin); Safety breaks on local Light', async (t) => {
    const page = await open(t, 'models', { values: { OUROBOROS_MODEL_LIGHT: '',
        [MODEL_CONTEXT_KEY]: { main: 64000 },
        [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'fast', consciousness: 'economy' } } });
    const value = (id) => inside(page.container.querySelector(`[data-setting-row="${id}"]`), '[data-row-value]')?.textContent;
    assert.equal(value('models:safety'), 'gpt-main · account studio-01 · Fast · 64K window setting · as Main, via Light');
    assert.equal(value('models:light'), 'Main model · Fast · 64K window setting');
    assert.equal(value('models:vision'), 'Main model · Fast · 64K window setting');
    assert.equal(value('models:consciousness'), 'Main model · Flex · 64K window setting');
    // Ultrafast stays on Main and Safety only, never cascading to empty Light/Vision/Consciousness.
    const ultra = await open(t, 'models', { values: { OUROBOROS_MODEL_LIGHT: '',
        [MODEL_CONTEXT_KEY]: { main: 64000 },
        [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'ultrafast' } } });
    const uval = (id) => inside(ultra.container.querySelector(`[data-setting-row="${id}"]`), '[data-row-value]')?.textContent;
    assert.equal(uval('models:safety'), 'gpt-main · account studio-01 · Ultrafast · 64K window setting · as Main, via Light');
    assert.equal(uval('models:light'), 'Main model · 64K window setting');
    assert.equal(uval('models:consciousness'), 'Main model · 64K window setting');
    // An explicit API Light ends the chain: Safety gets Light's options, and none of Main's.
    const light = await open(t, 'models', { values: { [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'fast' } } });
    const lightValue = inside(light.container.querySelector('[data-setting-row="models:safety"]'), '[data-row-value]')?.textContent;
    assert.equal(lightValue, 'gpt-light · 64K window · as Light');
    // Local Light under a cloud Main breaks the follow chain: Safety must NOT inherit Main's cloud window or tier.
    const localLight = await open(t, 'models', { values: { OUROBOROS_MODEL_LIGHT: '', USE_LOCAL_LIGHT: true,
        USE_LOCAL_MAIN: false, [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'fast' },
        [MODEL_CONTEXT_KEY]: { main: 1000000 } } });
    const llVal = inside(localLight.container.querySelector('[data-setting-row="models:safety"]'), '[data-row-value]')?.textContent;
    assert.doesNotMatch(llVal, /1M window|Fast|studio-01/);
});

/* Two windows on Main's page (or another role's, `path`): this one typed a new model; the other saved something meanwhile.
   `meta`: more of `_meta` as the server words it now (`server.meta`). */
async function mainPage(t, values = {}, { revision = '', path = 'models/role/main', meta = null } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, values);
    server.revision = revision;  // the named key's revision, as the server words it now
    server.meta = meta;
    const read = server.document;
    server.document = () => {
        const doc = read();
        if (revision) doc._meta.connections = [{ id: 'openai@work', revision: server.revision }];
        return Object.assign(doc, { _meta: { ...doc._meta, ...structuredClone(server.meta || {}) } });
    };
    const asked = [];
    const ctx = { readSettings, openSettings: () => true, state: { activePage: 'settings', settingsPath: path },
        ask: async (question) => { asked.push(question); return true; } };
    const container = new NodeStub();
    env.document.body.appendChild(container);  // the role editor finds its host by id in the document
    const handle = await settingsPageFor(path).mount(container, { path, row: '', ctx });
    await settle();
    t.after(() => handle?.unmount?.());
    const page = { ...env, server, ctx, container, asked, handle,
        press: async (target) => { await container.fire('click', { target }); await settle(); } };
    const model = page.container.querySelector('[data-model-role-model]');
    const elsewhere = (key, value) => { page.server.values[key] = value; page.server.tokens[key] = (page.server.tokens[key] || 0) + 1; };
    const result = () => page.container.querySelector('[data-editor-result]').textContent;
    return { ...page, elsewhere, result,
        // The chooser's popup is layout work this DOM stub has none of; a disabled field never opens it, and the
        // editor's own `input` listener, which is what is typed into, does not read that flag.
        type: async (text) => { model.disabled = true; model.value = text; await model.fire('input', { target: model }); await settle(); },
        save: () => page.press(page.container.querySelector('[data-editor-save]')) };
}

test('two windows: a new Main model saved here never takes a tier set elsewhere meanwhile; an unrelated save elsewhere keeps it saving', async (t) => {
    const page = await mainPage(t);
    await page.type('gpt-next');
    page.elsewhere(MODEL_PROCESSING_PREFERENCES_KEY, { consciousness: 'economy', main: 'ultrafast' });
    await page.save();
    assert.equal(page.server.checker.length, 1, 'the first conditional write is refused, without retry on the new tier');
    assert.equal(page.server.checker[0].precondition[MODEL_PROCESSING_PREFERENCES_KEY], `${MODEL_PROCESSING_PREFERENCES_KEY}@0`);
    assert.match(page.result(), /^Not saved\. Main's processing is Ultrafast now, set on another device\./);
    assert.equal(page.server.values.OUROBOROS_MODEL, 'claudexor::codex=gpt-main');
    // Another window saved an unrelated setting: the model is written, standing on Main's whole binding.
    const other = await mainPage(t);
    await other.type('gpt-next');
    other.elsewhere('OUROBOROS_MODEL_LIGHT', 'openai::gpt-other');
    await other.save();
    const sent = [...other.server.checker, ...other.server.posts].find((post) => 'OUROBOROS_MODEL' in post.settings);
    assert.deepEqual(Object.keys(sent.precondition).sort(), ['OUROBOROS_MODEL', MODEL_ACCOUNTS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, 'USE_LOCAL_MAIN'].sort());
    assert.equal(other.server.values.OUROBOROS_MODEL, 'claudexor::codex=gpt-next');
});

test('Main’s guarded POST goes immediately, then merges a compatible sibling edit after one definite conflict', async (t) => {
    const main = 'OUROBOROS_MODEL', path = '/api/owner/safety-model';
    const page = await mainPage(t);
    await page.type('gpt-next');
    const reads = gatedReads(page.routes), locked = page.routes.get(path);
    page.routes.set(path, (url, init) => {
        if (!page.server.checker.length) page.elsewhere(MODEL_ACCOUNTS_KEY, { ...VALUES[MODEL_ACCOUNTS_KEY], vision: 'new-vision-pin' });
        return locked(url, init);
    });
    await page.save();
    assert.equal(page.server.checker.length, 1, 'Main sends while the comparison GET is still held');
    assert.equal(page.server.checker[0].precondition[MODEL_ACCOUNTS_KEY], `${MODEL_ACCOUNTS_KEY}@0`);
    assert.equal(page.server.values[main], VALUES[main]);
    assert.equal(reads.count(), 1, 'one comparison after a proven no-write conflict');
    await page.type('gpt-typed-later');
    await reads.answer(0);
    assert.equal(page.server.checker.length, 2);
    assert.equal(page.server.checker[1].precondition[MODEL_ACCOUNTS_KEY], `${MODEL_ACCOUNTS_KEY}@1`);
    assert.deepEqual(page.server.checker[1].settings, { [main]: 'claudexor::codex=gpt-next' });
    assert.deepEqual(page.server.values[MODEL_ACCOUNTS_KEY], { ...VALUES[MODEL_ACCOUNTS_KEY], vision: 'new-vision-pin' });
    assert.match(page.result(), /^Saved.*Changes made since are not saved yet/);
    assert.equal(page.container.querySelector('[data-model-role-model]').value, 'gpt-typed-later');
    await reads.answer(1);
});

test('Main can reverse a choice its comparison found already saved before the display reads back', async (t) => {
    const main = 'OUROBOROS_MODEL';
    const page = await mainPage(t);
    await page.type('gpt-other');
    page.elsewhere(main, 'claudexor::codex=gpt-other');
    const reads = gatedReads(page.routes);
    await page.save();
    await reads.answer(0);
    assert.equal(page.handle.unsaved(), false);
    assert.equal(page.server.checker.length, 1, 'its original token refused, and fresh comparison proved the choice already present');
    assert.equal(settingsReadSnapshot()[main], VALUES[main]);
    await page.type('gpt-main');
    await page.save();
    assert.equal(reads.count(), 3, 'the displayed original value is not accepted as a no-op');
    await reads.answer(2);
    assert.equal(page.server.checker.length, 2);
    assert.equal(page.server.checker[1].precondition[main], `${main}@1`);
    assert.equal(page.server.values[main], VALUES[main]);
    await reads.answer(1);
    await reads.answer(3);
});

/* Beside a kept old tier (a document with the retired global tier and no role map of its own: its reader fills that tier
   in the map Settings reads, `_meta.retained_tier` names the tier and the launch map it fills after) a role's page
   shows at once the tier the role's route takes, and saves a tier only where the owner picked one, Default too.
   A new tier choice preserves the old mode on the other applicable roles. */
const RETAINED_TIER = { tier: 'fast', launch: { main: 'standard' } };
const retainedLight = (t, light) => mainPage(t, { OUROBOROS_MODEL_LIGHT: light, OUROBOROS_PROCESSING_PREFERENCE: 'fast',
    [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'standard', ...(light ? { light: 'fast' } : {}) } },
{ path: 'models/role/light', meta: { retained_tier: RETAINED_TIER } });
const shownTier = (page) => [page.container.querySelector('[data-model-role-processing]').value,
    page.container.querySelector('[data-processing-summary]').textContent];
const pickTier = async (page, tier) => {
    const select = page.container.querySelector('[data-model-role-processing]');
    select.value = tier;
    await select.fire('change', { target: select });
    await settle();
};
const lightPost = (page) => [...page.server.checker, ...page.server.posts].find((post) => 'OUROBOROS_MODEL_LIGHT' in post.settings);

test('typing during Light Save follows the retained-tier write receipt, never another tab’s GET (#3345)', async (t) => {
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY, light = 'OUROBOROS_MODEL_LIGHT';
    const endpoint = '/api/owner/safety-model';
    for (const edge of ['second model', 'after receipt', 'saved empty model', 'explicit Default', 'missing token', 'another tab']) {
        const clearing = edge === 'saved empty model';
        const page = await retainedLight(t, clearing ? 'claudexor::codex=gpt-old' : '');
        const model = page.container.querySelector('[data-model-role-model]');
        const reply = deferred();
        t.after(() => reply.resolve());
        let token;
        const checker = page.routes.get(endpoint);
        // The fake models the endpoint's actual receipt: changing which Light gets the fill adds a map token,
        // but no map value, to `changes`. Hold only delivery, so an intervening GET or write can see the commit.
        page.routes.set(endpoint, async (url, init) => {
            const result = await checker(url, init);
            if (!result.ok || page.server.checker.length !== 1) return result;
            const body = await result.json();
            page.elsewhere(tiers, { main: 'standard', ...(!clearing && { light: 'fast' }) });
            token = page.server.document()._meta.tokens[tiers];
            body.changes[tiers] = { withheld: 'structure', ...(edge !== 'missing token' && { token }) };
            await reply.promise;
            return response(body);
        });
        const first = clearing ? '' : 'gpt-first';
        await page.type(first);
        await page.save();
        assert.equal(page.server.checker.length, 1, edge);
        assert.ok(token, 'the first request committed before its answer was delivered');
        const savedFirst = first ? `claudexor::codex=${first}` : '';
        assert.deepEqual(page.server.checker[0].settings, { [light]: savedFirst }, 'no tier map was sent');
        assert.equal(page.server.values[light], savedFirst, edge);
        if (edge !== 'after receipt') await page.type('gpt-second');
        if (edge === 'explicit Default') await pickTier(page, '');
        if (edge === 'another tab') {
            const route = page.routes.get('/api/settings');
            const oldRead = deferred(), own = page.server.document();
            page.routes.set('/api/settings', (url, init) => {
                page.routes.set('/api/settings', route);
                return oldRead.promise.then(() => response(own));
            });
            const late = readSettings();  // saw this first write, but arrives after a newer read
            await settle();
            page.elsewhere(tiers, { main: 'standard', light: 'economy' });
            page.server.meta = { role_tiers_saved: true };
            await readSettings();
            oldRead.resolve();
            await late;
            assert.notEqual(settingsSnapshot()._meta.tokens[tiers], token, 'the late GET did not displace the newer read');
        }
        const restore = edge === 'after receipt' ? failReads(page) : null;
        reply.resolve();
        await settle();
        if (restore) {
            assert.match(page.result(), /^Saved/);
            assert.equal(settingsReadSnapshot()._meta.tokens[tiers], `${tiers}@0`, 'no full read has returned yet');
            await page.type('gpt-second');
            restore();
        }
        assert.strictEqual(page.container.querySelector('[data-model-role-model]'), model, edge);
        assert.deepEqual([model.value, page.handle.unsaved()], ['gpt-second', true], edge);
        assert.match(page.result(), restore ? /^Not saved yet/ : /Changes made since are not saved yet/);
        await page.save();
        if (edge === 'missing token' || edge === 'another tab') {
            assert.match(page.result(), /^Not saved\. Processing tiers changed on another device\./, edge);
            assert.equal(page.server.checker.length, 1, 'a GET never authorizes the second write');
            assert.equal(page.server.values[light], savedFirst, edge);
            assert.deepEqual(page.server.values[tiers], { main: 'standard', light: edge === 'another tab' ? 'economy' : 'fast' }, edge);
            assert.equal(page.handle.unsaved(), true, edge);
            continue;
        }
        const savedSecond = 'claudexor::codex=gpt-second';
        assert.equal(page.server.checker.length, 2, edge);
        assert.deepEqual(page.server.checker[1], { settings: { [light]: savedSecond,
            ...(edge === 'explicit Default' && { [tiers]: { light: '' } }) },
            precondition: { [light]: `${light}@1`, USE_LOCAL_LIGHT: 'USE_LOCAL_LIGHT@0', [tiers]: token,
                ...(clearing && { OUROBOROS_MODEL: 'OUROBOROS_MODEL@0', USE_LOCAL_MAIN: 'USE_LOCAL_MAIN@0' }) } }, edge);
        assert.equal(page.server.values[light], savedSecond, edge);
        if (edge === 'explicit Default') assert.equal(page.server.values[tiers].light, '');
        assert.equal(page.handle.unsaved(), false, edge);
    }
});

test('Main saves its local switch and tier together, leaving other tiers to the server', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const launch = { main: 'economy', websearch: 'fast', fallback: ['economy'] };
    const meta = { retained_tier: { tier: 'fast', launch } };
    const independent = { light: 'fast', consciousness: 'fast' };
    for (const local of [false, true]) {
        const page = await mainPage(t, { USE_LOCAL_MAIN: local, USE_LOCAL_LIGHT: true, USE_LOCAL_CONSCIOUSNESS: true,
            OUROBOROS_MODEL_LIGHT: '', OUROBOROS_MODEL_CONSCIOUSNESS: '', OUROBOROS_MODEL_VISION: 'openai::own',
            [MODEL_CONTEXT_KEY]: { main: 64000, vision: 48000 },
            [key]: { ...launch, vision: 'fast', ...(!local && independent) } }, { meta });
        await pickTier(page, 'standard');
        const box = page.container.querySelector('[data-model-local]');
        box.checked = !local;
        await box.fire('change', { target: box });
        await settle();
        await page.save();
        assert.match(page.result(), /^Saved/);
        assert.deepEqual(page.server.posts, []);
        const [written] = page.server.checker;
        assert.equal(page.server.checker.length, 1);
        assert.equal(page.server.wire[0].role_options, 'main');
        assert.deepEqual(written.settings, { USE_LOCAL_MAIN: !local, [key]: { main: 'standard' } });
        assert.deepEqual(Object.keys(written.precondition).sort(),
            ['OUROBOROS_MODEL', MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY, key, 'USE_LOCAL_MAIN'].sort());
        assert.deepEqual(page.server.values[MODEL_ACCOUNTS_KEY], VALUES[MODEL_ACCOUNTS_KEY]);
        assert.deepEqual(page.server.values[MODEL_CONTEXT_KEY], { main: 64000, vision: 48000 });
        page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/main' } });
        await settle();
        const account = page.container.querySelector('[data-model-role-account]');
        assert.equal(account.hidden, !local);
        if (local) assert.equal(account.querySelector('option[selected]')?.getAttribute('value'), 'studio-01');
        await page.save();
        assert.equal(page.server.checker.length, 1, 'a fresh read does not arm a second write');
    }
});

test('a dormant Main pin stays hidden on local and is cleared only for a deliberately different network source', async (t) => {
    const page = await mainPage(t, { USE_LOCAL_MAIN: true });
    assert.equal(page.container.querySelector('[data-model-role-account]').hidden, true);
    await page.type('claudexor::claude=claude-new');
    await page.save();
    assert.match(page.result(), /^Saved/);
    assert.deepEqual(page.server.checker[0].settings, { OUROBOROS_MODEL: 'claudexor::claude=claude-new',
        [MODEL_ACCOUNTS_KEY]: { main: '' } });
    assert.equal(page.server.values[MODEL_ACCOUNTS_KEY].vision, 'studio-02');
    const box = page.container.querySelector('[data-model-local]');
    box.checked = false;
    await box.fire('change', { target: box });
    await settle();
    assert.equal(page.container.querySelector('[data-model-role-account]').querySelector('option[selected]')?.getAttribute('value'), '');
    await page.save();
    assert.deepEqual(page.server.checker[1].settings, { USE_LOCAL_MAIN: false });
});

test('the Main window draft stays with its lane while the Local box changes', async (t) => {
    const page = await mainPage(t, { [MODEL_CONTEXT_KEY]: { main: 64000 } });
    await typeWindow(page, '96000');
    const box = page.container.querySelector('[data-model-local]');
    const window = page.container.querySelector('[data-model-role-context]');
    box.checked = true;
    await box.fire('change', { target: box });
    assert.equal(String(window.value), '64000');
    box.checked = false;
    await box.fire('change', { target: box });
    assert.equal(window.value, '96000');
    await page.save();
    assert.deepEqual(page.server.checker[0].settings, { [MODEL_CONTEXT_KEY]: { main: 96000 } });
});

test('Main changes model and explicitly picks Default in one save, including from launch-only Ultrafast', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    for (const main of ['standard', 'ultrafast']) {
        const meta = { retained_tier: { tier: 'fast', launch: { main } } };
        const page = await mainPage(t, { OUROBOROS_MODEL_LIGHT: 'openai::own-light', [key]: { main, light: 'fast' } }, { meta });
        await pickTier(page, '');
        await page.type('gpt-next');
        await page.save();
        assert.match(page.result(), /^Saved/);
        assert.equal(shownTier(page)[0], '', 'the fresh read still shows the chosen Default');
        assert.deepEqual(page.server.posts, []);
        assert.equal(page.server.wire[0].role_options, 'main');
        assert.deepEqual(page.server.checker.map(({ settings }) => settings),
            [{ OUROBOROS_MODEL: 'claudexor::codex=gpt-next', [key]: { main: '' } }]);
    }
});

test('a lost combined Main save is not confirmed from a read matching only its model and Main tier', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await mainPage(t, { OUROBOROS_MODEL_LIGHT: 'openai::own-light', [key]: { main: 'standard', light: 'fast' } },
        { meta: { retained_tier: RETAINED_TIER } });
    const requests = [];
    page.routes.set('/api/owner/safety-model', async (_url, init) => {
        requests.push(JSON.parse(init.body));
        // Another client wrote these values, omitting Light's Fast. The combined write did not land.
        page.elsewhere('OUROBOROS_MODEL', 'claudexor::codex=gpt-next');
        page.elsewhere(key, { main: '' });
        page.server.meta = { role_tiers_saved: true };  // even a saved Main-only map cannot confirm the full projection
        return response({ error: 'reply lost' }, 502);
    });
    await pickTier(page, '');
    await page.type('gpt-next');
    await page.save();
    assert.equal(requests.length, 1);
    assert.equal(requests[0].role_options, 'main');
    assert.deepEqual(requests[0].settings, { OUROBOROS_MODEL: 'claudexor::codex=gpt-next', [key]: { main: '' } });
    assert.match(page.result(), /^Save not confirmed/);
});

test('a lost Main route Save can include an already-stored tier without moving its map token', async (t) => {
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY, path = '/api/owner/safety-model';
    const page = await mainPage(t, { [tiers]: { main: 'standard' } });
    const write = page.routes.get(path);
    page.routes.set(path, async (url, init) => {
        assert.equal((await write(url, init)).ok, true);
        // The real writer leaves a saved Standard's token and receipt untouched on Standard → Standard.
        page.server.tokens[tiers] = 0;
        return response({ error: 'reply lost' }, 502);
    });
    await page.type('gpt-next');
    await pickTier(page, '');
    await pickTier(page, 'standard');
    await page.save();
    assert.deepEqual(page.server.checker.map(({ settings }) => settings), [
        { OUROBOROS_MODEL: 'claudexor::codex=gpt-next', [tiers]: { main: 'standard' } },
    ]);
    assert.equal(settingsReadSnapshot()._meta.tokens[tiers], `${tiers}@0`);
    assert.equal(page.result(), 'Current choice confirmed. The Save reply was lost.');
    assert.equal(page.handle.unsaved(), false);
});

test('choosing the launch tier again still authors the map while the legacy global tier is kept', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await mainPage(t, { OUROBOROS_MODEL_LIGHT: '', [key]: { main: 'standard' } }, { meta: { retained_tier: RETAINED_TIER } });
    await pickTier(page, '');
    await pickTier(page, 'standard');
    await page.save();
    assert.match(page.result(), /^Saved/);
    assert.deepEqual(page.server.checker.map(({ settings }) => settings), [{ [key]: { main: 'standard' } }]);
});

test('a kept old tier: a lost equal tier save requires positive storage evidence, in any key order', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const launch = { main: 'standard', vision: 'economy' };
    const retained = { tier: 'fast', launch };
    for (const mode of ['no write', 'unset elsewhere', 'sibling saved', 'saved', 'saved different']) {
        const page = await mainPage(t, { OUROBOROS_MODEL_LIGHT: '', [key]: launch },
            { meta: { retained_tier: retained, role_options_saved: {} } });
        const checker = page.routes.get('/api/owner/safety-model');
        const attempts = [];
        page.routes.set('/api/owner/safety-model', async (url, init) => {
            attempts.push(JSON.parse(init.body));
            if (mode.startsWith('saved')) {
                assert.equal((await checker(url, init)).ok, true);
                const installed = { vision: mode === 'saved' ? 'economy' : 'fast', main: 'standard' };
                const chosen = mode === 'saved' ? ['main'] : ['main', 'vision'];
                page.elsewhere(key, installed);
                page.server.meta = { retained_tier: { tier: 'fast', launch: installed, chosen }, role_options_saved: { [key]: chosen } };
            } else if (mode === 'unset elsewhere') {
                // B's unset retired the old key but did not author a map. GET still displays the launch values.
                page.elsewhere(key, launch);
                page.server.meta = { role_options_saved: {} };
            } else if (mode === 'sibling saved') {
                page.elsewhere(key, launch);
                page.server.meta = { retained_tier: { ...retained, chosen: ['vision'] }, role_options_saved: { [key]: ['vision'] } };
            }
            return response({ error: 'reply lost' }, 502);
        });
        await pickTier(page, '');
        await pickTier(page, 'standard');
        await page.save();
        assert.equal(attempts.length, 1);
        assert.deepEqual([attempts[0].role_options, attempts[0].settings, attempts[0].if_unchanged[key]],
            ['main', { [key]: { main: 'standard' } }, `${key}@0`], mode);
        assert.match(page.result(), mode === 'saved' ? /^Saved/ : /^Save not confirmed/, mode);
    }
});

test('a kept old tier: a role shows the tier its new route takes before Save, both ways, and its Save writes no tier it only showed', async (t) => {
    // Light following Main takes Main's Standard; on a model of its own it serves itself, and the old Fast fills it.
    const typed = await retainedLight(t, '');
    assert.deepEqual(shownTier(typed), ['', 'Standard (from Models)']);
    await typed.type('gpt-own');
    assert.deepEqual(shownTier(typed), ['fast', 'Fast (from Models)'], 'the tier and its price before any Save');
    await typed.save();
    const sent = lightPost(typed);
    assert.equal(sent.settings.OUROBOROS_MODEL_LIGHT, 'claudexor::codex=gpt-own');
    assert.ok(!(MODEL_PROCESSING_PREFERENCES_KEY in sent.settings), 'the old tier keeps filling it: no map is written');
    assert.ok(MODEL_PROCESSING_PREFERENCES_KEY in sent.precondition, 'the save stands on the tiers it showed');
    assert.equal(typed.server.values.OUROBOROS_PROCESSING_PREFERENCE, 'fast');
    // Cleared, a Light that served itself follows Main again at once, and the Save leaves the tiers as they are.
    const cleared = await retainedLight(t, 'openai::gpt-own');
    assert.deepEqual(shownTier(cleared), ['fast', 'Fast (from Models)']);
    await cleared.type('');
    assert.deepEqual(shownTier(cleared), ['', 'Standard (from Models)']);
    await cleared.save();
    const emptied = lightPost(cleared);
    assert.equal(emptied.settings.OUROBOROS_MODEL_LIGHT, '');
    assert.ok(!(MODEL_PROCESSING_PREFERENCES_KEY in emptied.settings));
    assert.ok(MODEL_PROCESSING_PREFERENCES_KEY in emptied.precondition);
});

test('retained-tier receipts leave a coherent last read on reopen and Discard until the next full document', async (t) => {
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY, light = 'OUROBOROS_MODEL_LIGHT', path = 'models/role/light';
    for (const tierEdit of [false, true]) await t.test(tierEdit ? 'scoped tier write' : 'route moves the fill', async (t) => {
        const page = await retainedLight(t, '');
        const endpoint = '/api/owner/safety-model', write = page.routes.get(endpoint);
        let restore;
        page.routes.set(endpoint, async (url, init) => {
            const receipt = await write(url, init);
            if (page.server.checker.length !== 1) return receipt;
            const saved = { main: 'standard', light: tierEdit ? '' : 'fast' };
            page.elsewhere(tiers, saved);
            const body = await receipt.json();
            body.changes[tiers] = { withheld: 'structure', token: page.server.document()._meta.tokens[tiers] };
            if (tierEdit) page.server.meta = { retained_tier: { tier: 'fast', launch: saved, chosen: ['light'] } };
            restore = failReads(page);
            return response(body);
        });
        await page.type('gpt-owned');
        if (tierEdit) await pickTier(page, '');
        await page.save();
        assert.match(page.result(), /^Saved/);
        await page.type('gpt-discard');
        await page.press(page.container.querySelector('[data-editor-discard]'));
        const modelIn = root => {
            const model = root.querySelector('[data-model-role-model]');
            return model.value ?? model.getAttribute('value');
        };
        assert.equal(modelIn(page.container), '');
        page.handle.unmount();
        page.container.remove();
        const other = new NodeStub();
        page.document.body.appendChild(other);
        const handle = settingsPageFor(path).mount(other, { path, ctx: page.ctx });
        t.after(() => handle.unmount());
        await settle();
        assert.deepEqual([modelIn(other), settingsSnapshot()[light], settingsSnapshot()[tiers]],
            ['', '', { main: 'standard' }], 'the new form does not see the new model with an old tier');
        assert.match(other.querySelector('[data-models-reading]').textContent, /Could not be read/);
        restore();
        await readSettings();
        assert.equal(modelIn(other), 'gpt-owned');
        const field = other.querySelector('[data-model-role-model]');
        field.disabled = true; field.value = 'gpt-next';
        await field.fire('input', { target: field });
        await other.fire('click', { target: other.querySelector('[data-editor-save]') });
        await settle();
        const second = page.server.wire.slice(1);
        assert.deepEqual([second.length, second[0]?.if_unchanged[tiers], page.server.values[light]],
            [1, `${tiers}@${tierEdit ? 2 : 1}`, 'claudexor::codex=gpt-next'], JSON.stringify({ second,
                result: other.querySelector('[data-editor-result]').textContent }));
    });
});

test('a kept old tier: Default picked on a role is written, also where the role\'s own tier was already blank', async (t) => {
    // Its read showed Main's tier; the typed route showed the old Fast; Default, the role's own blank as read, is a pick.
    const typed = await retainedLight(t, '');
    await typed.type('gpt-own');
    await pickTier(typed, '');
    assert.deepEqual(shownTier(typed), ['', 'Route default (inherited)']);
    await typed.save();
    assert.deepEqual(lightPost(typed).settings[MODEL_PROCESSING_PREFERENCES_KEY], { light: '' });
    assert.deepEqual(typed.server.values[MODEL_PROCESSING_PREFERENCES_KEY], { main: 'standard', light: '' });
    // A role on its own model as read: Default alone is the save, the other roles keeping the tiers they showed.
    const own = await retainedLight(t, 'openai::gpt-own');
    await pickTier(own, '');
    await own.save();
    assert.deepEqual([...own.server.checker, ...own.server.posts].map((post) => post.settings),
        [{ [MODEL_PROCESSING_PREFERENCES_KEY]: { light: '' } }]);
});

test('a kept old tier: a route saved after the tiers changed elsewhere is refused; Main keeps the old tier it showed', async (t) => {
    const page = await retainedLight(t, '');
    await page.type('gpt-own');
    page.server.meta = null;  // another device saved a role tier map: the old tier fills nothing any more
    page.elsewhere(MODEL_PROCESSING_PREFERENCES_KEY, { main: 'economy' });
    await page.save();
    assert.deepEqual([page.server.posts, page.server.checker], [[], []], 'nothing is sent on tiers this page did not show');
    assert.match(page.result(), /^Not saved\. Processing tiers changed on another device\./);
    // Main the launch map leaves blank shows the old tier as its own, and a new model saved there stands on it.
    const main = await mainPage(t, { OUROBOROS_PROCESSING_PREFERENCE: 'fast', [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'fast' } },
        { meta: { retained_tier: { tier: 'fast', launch: {} } } });
    assert.equal(shownTier(main)[0], 'fast');
    await main.type('gpt-next');
    await main.save();
    assert.equal(main.server.values.OUROBOROS_MODEL, 'claudexor::codex=gpt-next', 'never "Main\'s processing is Fast now"');
    const sent = [...main.server.checker, ...main.server.posts].find((post) => 'OUROBOROS_MODEL' in post.settings);
    assert.ok(!(MODEL_PROCESSING_PREFERENCES_KEY in sent.settings) && MODEL_PROCESSING_PREFERENCES_KEY in sent.precondition);
});

// Beside a kept old tier the token holds the inputs that fill the map (config.tier_edit_facts), so a
// route moved elsewhere moves it: here another device gives Light a model of its own, where the old Fast now fills it.
test('a kept old tier: a cleared Safety that showed Standard through Light is not saved once Light took the old tier elsewhere', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const checkerPage = () => mainPage(t, { OUROBOROS_MODEL_SAFETY: 'openai::checker', OUROBOROS_MODEL_LIGHT: '', OUROBOROS_PROCESSING_PREFERENCE: 'fast',
        [key]: { main: 'standard', safety: 'fast' } }, { path: 'models/role/safety', meta: { retained_tier: RETAINED_TIER } });
    for (const pickedDefault of [false, true]) {
        const page = await checkerPage();
        assert.deepEqual(shownTier(page), ['fast', 'Fast (from Models)']);
        if (pickedDefault) await pickTier(page, '');  // explicit Default before clearing the model is still a pick
        await page.type('');
        assert.deepEqual(shownTier(page), ['', 'Standard (from Models)'], 'following Light, which follows Main');
        page.elsewhere('OUROBOROS_MODEL_LIGHT', 'openai::own');
        page.elsewhere(key, { main: 'standard', light: 'fast', safety: 'fast' });
        await page.save();
        assert.deepEqual([page.server.posts, page.server.checker], [[], []], 'Safety would take Light\'s Fast, not the Standard shown');
        assert.match(page.result(), /^Not saved\. Processing tiers changed on another device\./);

        const other = await checkerPage();
        if (pickedDefault) await pickTier(other, '');
        await other.type('');
        other.elsewhere('OUROBOROS_CONTEXT_MODE', 'low');
        await other.save();
        assert.match(other.result(), /^Saved/);
        assert.deepEqual(other.server.checker.map(({ settings }) => settings), [{ OUROBOROS_MODEL_SAFETY: '',
            ...(pickedDefault ? { [key]: { safety: '' } } : {}) }]);
        assert.ok(key in other.server.checker[0].precondition, 'standing on the tiers it showed');
    }
});

test('carrying stored Ultrafast to an unlisted model asks before the write', async (t) => {
    const page = await mainPage(t, { [MODEL_ACCOUNTS_KEY]: {}, [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'ultrafast' } });
    await page.type('gpt-next');
    await page.save();
    assert.equal(page.asked.length, 1);
    assert.equal(page.asked[0].title, 'Ultrafast for Main');
    assert.equal(page.server.values.OUROBOROS_MODEL, 'claudexor::codex=gpt-next');
    assert.match(page.result(), /^Saved/);
    const sent = [...page.server.checker, ...page.server.posts].find((post) => 'OUROBOROS_MODEL' in post.settings);
    assert.ok(!('connection' in sent.precondition), 'a subscription has no key to bind');
    assert.deepEqual(JSON.parse(sent.precondition.ultrafast), ['claudexor::codex=gpt-next', false, '', '', '']);
});

test('two windows: Main\'s Ultrafast stands on its key as this page showed it; a key rotated elsewhere refuses, an unrelated edit does not', async (t) => {
    const keyed = { OUROBOROS_MODEL: 'openai@work::gpt-a', [MODEL_ACCOUNTS_KEY]: {}, [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'ultrafast' } };
    const page = await mainPage(t, keyed, { revision: 'openai@work#r1' });
    await page.type('gpt-b');
    page.server.revision = 'openai@work#r2';  // the other window rotated the named key (or its API surface)
    await page.save();
    assert.deepEqual([page.server.posts, page.server.checker], [[], []], 'nothing is sent on a key the page did not show');
    assert.match(page.result(), /^Not saved\. The key this model goes through changed on another device\./);
    assert.equal(page.server.values.OUROBOROS_MODEL, 'openai@work::gpt-a');
    const other = await mainPage(t, keyed, { revision: 'openai@work#r1' });
    await other.type('gpt-b');
    other.elsewhere('OUROBOROS_MODEL_LIGHT', 'openai::gpt-other');
    await other.save();
    const sent = [...other.server.checker, ...other.server.posts].find((post) => 'OUROBOROS_MODEL' in post.settings);
    assert.equal(sent.precondition.connection, 'openai@work#r1', 'the revision shown, sent as shown');
    assert.equal(other.server.values.OUROBOROS_MODEL, 'openai@work::gpt-b');
});

test('the local model ticked on the only, new fallback saves the box and that choice, leaving the empty chain it read as it is', async (t) => {
    // Main's ` (local)` label is never saved as a network id that clearing the box would leave behind
    // (model_role_values.localFallbackValue): the server names the lane from the choice while the box stays ticked
    // (server_runtime.local_fallback_only), and the saved blank stays the chain, so an operator's variable never fills it.
    const key = 'OUROBOROS_MODEL_FALLBACKS';
    const page = await mainPage(t, { [key]: '' }, { path: 'models/role/fallback/1' });
    const document = page.server.document;
    page.server.document = () => {
        const read = document();
        if (read[LOCAL_ONLY]) read[key] = `${read.OUROBOROS_MODEL} (local)`;
        return read;
    };
    await page.save();
    assert.deepEqual([page.server.posts, page.server.checker], [[], []], 'unticked, the empty fallback is a choice still to make');
    const box = page.container.querySelector('[data-model-local]');
    box.checked = true;
    await box.fire('change', { target: box });
    await settle();
    await page.save();
    assert.deepEqual(page.server.posts.map((post) => post.settings), [{ USE_LOCAL_FALLBACK: true, [LOCAL_ONLY]: true }]);
    assert.deepEqual(Object.keys(page.server.posts[0].precondition).sort(), [...FALLBACK_KEYS].sort(), 'each on its read token, the chain unwritten');
    assert.deepEqual(page.server.checker, []);
    assert.equal(page.server.values[key], '', 'the blank it read is still the chain');
    assert.match(page.result(), /applies from the next model call/, 'the choice moves the chain at the next call, as the box does');
});

test('lost local-only fallback Save reads the exact derived choice for a blank or absent chain', async (t) => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', lane = 'USE_LOCAL_FALLBACK';
    for (const mode of ['saved blank', 'absent', 'authored route']) await t.test(mode, async (t) => {
        const page = await mainPage(t, { [chain]: '' }, { path: 'models/role/fallback/1' });
        const doc = page.server.document;
        page.server.document = () => {
            const read = doc();
            if (read[lane] && mode !== 'authored route') read[chain] = `${read.OUROBOROS_MODEL} (local)`;
            return read;
        };
        page.server.answers.push(() => {
            page.elsewhere(lane, true);
            page.elsewhere(chain, mode === 'authored route' ? 'openai::other (local)' : '');
            if (mode === 'saved blank') page.elsewhere(LOCAL_ONLY, true);
            return response({ error: 'reply lost' }, 502);
        });
        const box = page.container.querySelector('[data-model-local]');
        box.checked = true;
        await box.fire('change', { target: box });
        await page.save();
        assert.deepEqual(page.server.posts.map(post => post.settings), [{ [lane]: true, [LOCAL_ONLY]: true }]);
        assert.equal(page.handle.unsaved(), mode === 'authored route');
        assert.match(page.result(), mode === 'authored route' ? /^Save not confirmed/ : /^Current choice confirmed/);
    });
});

test('a typed fallback never saves over the local-only choice, even when the displayed model and lane are unchanged', async (t) => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', local = 'claudexor::codex=gpt-main (local)';
    const page = await mainPage(t, { [chain]: local, USE_LOCAL_FALLBACK: true }, { path: 'models/role/fallback/1' });
    await typeWindow(page, '64000');
    page.elsewhere(LOCAL_ONLY, true);  // this is now derived from the marker, not the literal chain
    page.server.tokens[chain] = 1;
    await page.save();
    assert.deepEqual([page.server.posts, page.server.checker], [[], []]);
    assert.match(page.result(), /^Not saved\. The fallbacks changed on another device\./);
    assert.equal(page.handle.unsaved(), true);
});

test('a network fallback typed in a window read before the local-only choice never saves over it: refused before it is sent, or by the chain\'s token', async (t) => {
    const key = 'OUROBOROS_MODEL_FALLBACKS', label = 'claudexor::codex=gpt-main (local)';
    for (const when of ['before its read', 'before its write']) {
        const page = await mainPage(t, { [key]: '', USE_LOCAL_FALLBACK: true }, { path: 'models/role/fallback/1' });
        await page.type('moonshotai/kimi');
        // The choice lands elsewhere: the blank stays saved, a read names the lane (server_runtime.local_fallback_only),
        // and the chain's token moves with it (owner_settings.setting_tokens).
        const choose = () => { page.elsewhere(LOCAL_ONLY, true); page.elsewhere(key, label); };
        if (when === 'before its read') {
            choose();
            await page.save();
        } else {
            const write = holdNext(page, 'POST');
            await page.save();  // its own read answered; its write is out
            choose();
            write.resolve();
            await settle();
        }
        assert.deepEqual([page.server.posts.length, page.server.checker.length], [when === 'before its read' ? 0 : 1, 0], when);
        assert.deepEqual([page.server.values[key], page.server.values[LOCAL_ONLY], page.server.values.USE_LOCAL_FALLBACK], [label, true, true], `${when}: the choice stays`);
        assert.match(page.result(), /^Not saved\. The fallbacks changed on another device\. Discard changes to see them\./, when);
        assert.equal(page.handle.unsaved(), true, when);
    }
});

test('removing the only local fallback clears its box; a box an earlier removal left on is not the next new fallback\'s', async (t) => {
    const key = 'OUROBOROS_MODEL_FALLBACKS';
    const list = await open(t, 'models', { values: { [key]: 'claudexor::codex=gpt-main (local)', USE_LOCAL_FALLBACK: true } });
    await list.press(inside(head(list.container, 'fallback/1'), '[data-fallback-remove]'));
    assert.deepEqual([list.server.values[key], list.server.values.USE_LOCAL_FALLBACK], ['', false]);
    const added = () => mainPage(t, { [key]: '', USE_LOCAL_FALLBACK: true }, { path: 'models/role/fallback/1' });
    const local = await added();
    await local.save();
    assert.deepEqual([local.server.posts, local.server.checker], [[], []], 'untouched, the new fallback is a choice still to make');
    const box = local.container.querySelector('[data-model-local]');
    assert.equal(box.hasAttribute('checked'), false);
    box.checked = true;
    await box.fire('change', { target: box });
    await settle();
    await local.save();
    assert.deepEqual(local.server.posts.map((post) => post.settings), [{ [LOCAL_ONLY]: true }], 'the box is on already; the saved blank stays beside the choice');
    assert.deepEqual(Object.keys(local.server.posts[0].precondition).sort(), [...FALLBACK_KEYS].sort(), 'the chain as it was read');
    const network = await added();
    await network.type('moonshotai/kimi');
    await network.save();
    assert.deepEqual(network.server.posts.map((post) => post.settings), [{ [key]: 'moonshotai/kimi', USE_LOCAL_FALLBACK: false }]);
});

test('a marker-only Save is confirmed by its actual receipt even when the follow-up GET fails', async (t) => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS';
    const page = await mainPage(t, { [chain]: '', USE_LOCAL_FALLBACK: true }, { path: 'models/role/fallback/1' });
    const box = page.container.querySelector('[data-model-local]');
    box.checked = true;
    await box.fire('change', { target: box });
    let back;
    page.server.answers.push(() => {
        page.elsewhere(LOCAL_ONLY, true);
        back = failReads(page);
        // The real writer's receipt names the marker alone; the stored blank chain was not rewritten.
        return response({ status: 'saved', immediate_changed: true, restart_state: {},
            changes: { [LOCAL_ONLY]: { new: true, token: `${LOCAL_ONLY}@1`, old_absent: true } } });
    });
    await page.save();
    back();
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [LOCAL_ONLY]: true }]);
    assert.equal(page.server.values[chain], '');
    assert.match(page.result(), /^Saved · applies from the next model call/);
    assert.equal(page.handle.unsaved(), false);
});

// #3345: a role's page keeps the row it drew while the read stores it unchanged, and an untouched page follows a change.
test('a role\'s page keeps its row, list, options and caret through a read that leaves the role as it was', async (t) => {
    const page = await mainPage(t);
    const node = (selector) => page.container.querySelector(selector);
    const shown = async () => { page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/main' } }); await settle(); };
    const parts = ['[data-model-role]', '[data-model-role-source]', '[data-model-role-model]'];
    const drawn = parts.map(node);
    const option = drawn[1].firstElementChild;
    drawn[2].focus();
    page.elsewhere('OUROBOROS_MODEL_LIGHT', 'openai::gpt-other');  // a neighbour's change
    await shown();
    assert.ok(parts.every((selector, at) => node(selector) === drawn[at]), 'the row, its source list and its model field stay');
    assert.equal(drawn[1].firstElementChild, option, 'options that say nothing new are not written again: an open list stays open');
    assert.equal(page.document.activeElement, drawn[2]);
    assert.equal(node('[data-editor-discard]').hasAttribute('hidden'), true, 'nothing is unsaved');
    page.elsewhere('OUROBOROS_MODEL', 'claudexor::codex=gpt-next');
    await shown();
    assert.equal(node('[data-model-role-model]').getAttribute('value'), 'gpt-next', 'untouched, the page shows what is stored now');
});

test('a fallback\'s page saves onto the fallbacks it was read with: a twin\'s window or the lane changed elsewhere refuses it', async (t) => {
    const twins = { OUROBOROS_MODEL_FALLBACKS: 'openai::gpt-b, openai::gpt-b', [MODEL_CONTEXT_KEY]: { fallback: [0, 128000] } };
    for (const [key, value] of [[MODEL_CONTEXT_KEY, { fallback: [128000, 0] }], ['USE_LOCAL_FALLBACK', true]]) {
        const page = await mainPage(t, twins, { path: 'models/role/fallback/2' });
        await page.type('gpt-c');
        page.elsewhere(key, value);
        await page.save();
        assert.deepEqual([page.server.posts, page.server.checker], [[], []], key);
        assert.match(page.result(), /^Not saved\. The fallbacks changed on another device\. Discard changes to see them\./, key);
        assert.equal(page.container.querySelector('[data-model-role-model]').value, 'gpt-c', 'the typing stays, never put on the entry now there');
        assert.equal(page.container.querySelector('[data-editor-discard]').hasAttribute('hidden'), false, key);
        assert.equal(page.server.values.OUROBOROS_MODEL_FALLBACKS, twins.OUROBOROS_MODEL_FALLBACKS, key);
    }
});

test('recovering a fallback lane does not rebase a later window edit onto another fallback', async (t) => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', lane = 'USE_LOCAL_FALLBACK';
    const page = await mainPage(t, PAIR, { path: 'models/role/fallback/1' });
    let restore;
    page.server.answers.push(() => {
        page.elsewhere(lane, true);
        restore = failReads(page);
        return response({ error: 'reply lost' }, 502);
    });
    const box = page.container.querySelector('[data-model-local]');
    box.checked = true;
    await box.fire('change', { target: box });
    await page.save();
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');
    await typeWindow(page, '48000');
    page.elsewhere(chain, 'openai::gpt-b, openai::gpt-a');
    page.elsewhere(MODEL_CONTEXT_KEY, { fallback: [128000, 0] });
    restore();
    await readSettings();
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');
    await page.save();
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [lane]: true }]);
    assert.equal(page.container.querySelector('[data-model-role-context]').value, '48000');
    assert.match(page.result(), /fallbacks changed on another device/);
});

test('a fallback typed past a list shortened elsewhere keeps its place, its typing and why it cannot save, until Discard', async (t) => {
    const page = await mainPage(t, {}, { path: 'models/role/fallback/3' });
    const node = (selector) => page.container.querySelector(selector);
    await page.type('gpt-c');
    page.elsewhere('OUROBOROS_MODEL_FALLBACKS', 'anthropic::claude-a');
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/fallback/3' } });
    await settle();
    assert.deepEqual([node('[data-model-role-model]')?.value, node('[data-editor-discard]')?.hasAttribute('hidden'), page.handle.unsaved()],
        ['gpt-c', false, true], 'the typing stays where it was');
    await page.save();
    assert.deepEqual([page.server.posts, page.server.checker], [[], []], 'never put on an entry now there');
    assert.match(page.result(), /^Not saved\. The fallbacks changed on another device\. Discard changes to see them\./);
    assert.equal(node('[data-model-role-model]').value, 'gpt-c');
    await page.press(node('[data-editor-discard]'));
    assert.equal(page.handle.unsaved(), false, 'Discard lets it go');
    assert.equal(node('[data-model-role-model]'), null, 'the missing position has no editor that can write to it');
    assert.match(page.container.textContent, /This fallback is no longer in the list\. Go back to Models/);
});

test('a fallback\'s order and its options are one write: they land together, and a change elsewhere meanwhile refuses both', async (t) => {
    const values = { OUROBOROS_MODEL_FALLBACKS: 'openai::gpt-b, moonshotai/kimi', [MODEL_ACCOUNTS_KEY]: { fallback: ['acct-b', ''] },
        [MODEL_CONTEXT_KEY]: { light: 64000, fallback: [128000, 0] } };
    const page = await open(t, 'models', { values });
    const move = () => inside(head(page.container, 'fallback/1'), '[data-fallback-move="1"]');
    // Another device sets Vision's tier after this Move's own read: the one write is refused, nothing half-moved.
    const write = holdNext(page, 'POST');
    const pressing = page.press(move());
    await settle();
    page.server.values[MODEL_PROCESSING_PREFERENCES_KEY] = { consciousness: 'economy', vision: 'fast' };
    page.server.tokens[MODEL_PROCESSING_PREFERENCES_KEY] = (page.server.tokens[MODEL_PROCESSING_PREFERENCES_KEY] || 0) + 1;
    write.resolve();
    await pressing;
    assert.deepEqual(page.server.checker, [], 'nothing of the fallbacks goes to the checker');
    assert.deepEqual(page.server.posts.map((post) => Object.keys(post.settings).sort()), [['OUROBOROS_MODEL_FALLBACKS', MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY].sort()]);
    assert.deepEqual(Object.keys(page.server.posts[0].precondition).sort(), [...FALLBACK_KEYS].sort(), 'it stands on the whole chain as read');
    assert.deepEqual([page.server.values.OUROBOROS_MODEL_FALLBACKS, page.server.values[MODEL_ACCOUNTS_KEY], page.server.values[MODEL_CONTEXT_KEY]],
        [values.OUROBOROS_MODEL_FALLBACKS, values[MODEL_ACCOUNTS_KEY], values[MODEL_CONTEXT_KEY]], 'neither the order nor a window moved');
    // Pressed again on what is stored now: each model takes its account and window with it, in the one write.
    await page.press(move());
    assert.deepEqual([page.server.checker.length, page.server.posts.length], [0, 2]);
    assert.deepEqual([page.server.values.OUROBOROS_MODEL_FALLBACKS, page.server.values[MODEL_ACCOUNTS_KEY], page.server.values[MODEL_CONTEXT_KEY]],
        ['moonshotai/kimi, openai::gpt-b', { fallback: ['', 'acct-b'] }, { light: 64000, fallback: [0, 128000] }]);
});

test('fallback order and its account labels stay together while a compound receipt waits for a read', async (t) => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', accounts = MODEL_ACCOUNTS_KEY;
    const a = 'claudexor::codex=gpt-a', b = 'claudexor::codex=gpt-b';
    const page = await open(t, 'models', { values: { [chain]: `${a}, ${b}`, [accounts]: { fallback: ['a-pin', 'b-pin'] } } });
    page.server.values[accounts].light = 'other-light';
    page.server.tokens[accounts] = 1;
    const write = page.routes.get('/api/settings');
    let restore;
    page.routes.set('/api/settings', async (url, init) => {
        const reply = await write(url, init);
        if (init?.method === 'POST') restore = failReads(page);
        return reply;
    });
    await page.press(inside(head(page.container, 'fallback/1'), '[data-fallback-move="1"]'));
    assert.equal(page.server.values[chain], `${b}, ${a}`);
    const pairs = () => fallbackEntries(settingsSnapshot()).map(({ value, account }) => [value, account]);
    assert.deepEqual(pairs(), [[a, 'a-pin'], [b, 'b-pin']]);
    assert.match(page.container.querySelector('[data-models-reading]').textContent, /Could not be read/);
    restore();
    await readSettings();
    assert.deepEqual(pairs(), [[b, 'b-pin'], [a, 'a-pin']]);
    assert.equal(settingsSnapshot()[accounts].light, 'other-light');
});

// The next settings read waits for `resolve()`: a Save's own fresh read, so typing can come while that Save is out.
function holdRead(page) { return holdNext(page); }
// The next request of `method` to `path` waits for `resolve()` and is answered as the server stands then: a read, or a Save's own write.
function holdNext(page, method = 'GET', path = '/api/settings') {
    const held = deferred(), route = page.routes.get(path);
    page.routes.set(path, async (url, init = {}) => {
        if ((init.method || 'GET') !== method) return route(url, init);
        page.routes.set(path, route);
        await held.promise;
        return route(url, init);
    });
    return held;
}
const PAIR = { OUROBOROS_MODEL_FALLBACKS: 'openai::gpt-a, openai::gpt-b', [MODEL_CONTEXT_KEY]: { fallback: [0, 128000] } };
const typeWindow = async (page, value) => {
    const field = page.container.querySelector('[data-model-role-context]');
    field.value = value;
    await field.fire('input', { target: field });
    await settle();
};

test('an open role draws the accepted model before the next settings or catalogue request answers', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    fakeServer(env.routes, { OUROBOROS_MODEL_CONSCIOUSNESS: 'openai::wake-before' });
    await readSettings();
    const reads = gatedReads(env.routes), catalog = deferred();
    t.after(() => catalog.resolve(response({ items: [] })));
    env.routes.set('/api/model-catalog', () => catalog.promise);
    const path = 'models/role/consciousness', container = new NodeStub();
    env.mount.appendChild(container);
    const page = settingsPageFor(path).mount(container, { path, ctx: { readSettings } });
    t.after(() => page.unmount());
    assert.equal(container.querySelector('[data-model-role-model]')?.getAttribute('value'), 'wake-before');
    assert.equal(container.querySelector('[data-models-reading]').hidden, true);
    assert.equal(reads.count(), 1);
    await reads.answer(0);
});

test('an explicit Consciousness model can go straight back to Uses Main on its full displayed binding', async (t) => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path: 'models/role/consciousness' });
    await page.type('');
    const reads = gatedReads(page.routes);
    await page.save();
    assert.equal(reads.count(), 1, 'only the post-commit display GET is out');
    assert.deepEqual(page.server.posts, [{ settings: { [key]: '' },
        precondition: { [key]: `${key}@0`, USE_LOCAL_CONSCIOUSNESS: 'USE_LOCAL_CONSCIOUSNESS@0',
            OUROBOROS_MODEL: 'OUROBOROS_MODEL@0', USE_LOCAL_MAIN: 'USE_LOCAL_MAIN@0',
            [MODEL_ACCOUNTS_KEY]: `${MODEL_ACCOUNTS_KEY}@0`, [MODEL_CONTEXT_KEY]: `${MODEL_CONTEXT_KEY}@0`,
            [MODEL_PROCESSING_PREFERENCES_KEY]: `${MODEL_PROCESSING_PREFERENCES_KEY}@0` } }]);
    assert.equal(page.server.values[key], '');
    assert.match(page.result(), /^Saved/);
    await reads.answer(0);
});

test('a changed Consciousness model goes straight to its guarded POST and confirms before the display GET answers', async (t) => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path: 'models/role/consciousness' });
    await page.type('wake-after');
    const reads = gatedReads(page.routes);
    const reply = holdNext(page, 'POST');
    await page.save();
    assert.equal(reads.count(), 0, 'no comparison GET for this scalar');
    assert.equal(page.handle.saveStatus(), 'Saving…');
    const navigation = readSettings();
    await settle();
    reply.resolve();
    await settle();
    assert.deepEqual(page.server.posts, [{ settings: { [key]: 'openai::wake-after' },
        precondition: { [key]: `${key}@0`, USE_LOCAL_CONSCIOUSNESS: 'USE_LOCAL_CONSCIOUSNESS@0' } }]);
    assert.match(page.result(), /^Saved/);
    assert.equal(page.handle.unsaved(), false);
    assert.equal(page.handle.saveStatus(), '');
    assert.equal(settingsReadSnapshot()[key], 'openai::wake-before', 'the receipt did not pretend to be a full GET');
    assert.equal(reads.count(), 2, 'the already-out navigation read is not the post-commit read');
    await reads.answer(0);
    await navigation;
    await reads.answer(1);
    assert.equal(settingsReadSnapshot()[key], 'openai::wake-after');
});

test('a compound role Save settles its own comparison while the Back read remains in flight', async (t) => {
    const key = 'OUROBOROS_MODEL_VISION', path = 'models/role/vision';
    const page = await mainPage(t, { [key]: 'openai::seen' }, { path });
    await page.type('anthropic::draft');
    await typeWindow(page, '64000');
    const reads = gatedReads(page.routes);
    await page.save();
    assert.equal(reads.count(), 1, 'the paired source and window use a comparison GET');
    const navigation = readSettings();
    await settle();
    assert.equal(reads.count(), 2);
    await reads.answer(0);
    assert.deepEqual(page.server.checker.map(({ settings }) => settings), [{ [key]: 'anthropic::draft', [MODEL_CONTEXT_KEY]: { vision: 64000 } }]);
    assert.match(page.result(), /^Saved/, 'the location of a presentation read does not own the Save response');
    await reads.answer(1);
    await navigation;
    await reads.answer(2);
});

test('an unresolved model write gets one fresh guarded attempt on a deliberate Save, after a successful comparison', async (t) => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path: 'models/role/consciousness' });
    await page.type('wake-after');
    page.server.answers.push(() => response({ error: 'answer lost' }, 502));
    await page.save();
    assert.deepEqual([page.server.posts.length, page.handle.saveStatus(), page.handle.unsaved()], [1, 'Save not confirmed', true]);
    const restore = failReads(page);
    await page.save();
    assert.deepEqual([page.server.posts.length, page.server.values[key], page.handle.saveStatus()], [1, 'openai::wake-before', 'Save not confirmed']);
    assert.match(page.result(), /^This Save was not sent\. The earlier Save is still unconfirmed\..*Save again\./);
    restore();
    const reads = page.server.reads;
    await page.save();
    assert.deepEqual(page.server.posts.map(({ settings, precondition }) => [settings[key], precondition[key]]),
        [['openai::wake-after', `${key}@0`], ['openai::wake-after', `${key}@0`]]);
    assert.ok(page.server.reads > reads);
    assert.equal(page.server.values[key], 'openai::wake-after');
    assert.match(page.result(), /^Saved/);
});

test('Safety retries an unreadable confirmation without repeating the Save', async t => {
    const key = 'OUROBOROS_MODEL_SAFETY', endpoint = '/api/owner/safety-model';
    const page = await mainPage(t, { [key]: 'openai::checker-before' }, { path: 'models/role/safety' });
    const before = page.server.document(), write = page.routes.get(endpoint), read = page.routes.get('/api/settings');
    let mode = 'full', probes = 0;
    page.routes.set(endpoint, async (url, init) => {
        assert.equal((await write(url, init)).ok, true);
        mode = 'unreadable';
        return response({ error: 'reply lost' }, 502);
    });
    page.routes.set('/api/settings', (url, init = {}) => {
        if (init.method === 'POST') return read(url, init);
        probes += 1;
        if (mode === 'older') return response(before);
        if (mode === 'unreadable') {
            const doc = page.server.document();  // looks like proof, but was obtained from an unreadable document
            return response({ ...doc, _meta: { ...doc._meta, unreadable: true } });
        }
        return read(url, init);
    });
    const status = page.container.querySelector('[data-models-reading]'), [line, retry] = status.children;
    const model = page.container.querySelector('[data-model-role-model]');
    const readAgain = async () => { await retry.fire('click', { target: retry }); await settle(); };

    await page.type(''); await page.save();
    assert.deepEqual(page.server.checker.map(write => write.settings), [{ [key]: '' }]);
    assert.equal(settingsReadSnapshot()[key], before[key]);
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');
    assert.equal(status.hidden, false);
    assert.equal(retry.hidden, false);
    assert.equal(line.textContent, 'Could not be read');

    mode = 'older';
    const issued = probes;
    await readAgain();
    assert.equal(probes, issued + 1);
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');
    assert.equal(status.hidden, true, 'a readable document without proof does not keep Reading… on screen');

    await page.type('checker-later');
    mode = 'unreadable';
    await assert.rejects(readSettings(), /Settings could not be read/);
    assert.equal(retry.hidden, false);
    mode = 'full';
    await readAgain();
    assert.equal(probes, issued + 3);
    assert.equal(settingsReadSnapshot()[key], '');
    assert.equal(model.value, 'checker-later');
    assert.equal(page.handle.unsaved(), true);
    assert.equal(page.result(), 'Current choice confirmed. The Save reply was lost. Changes made since are not saved yet.');
    assert.equal(status.hidden, true);
    assert.equal(page.server.wire.length, 1, 'Retry only reads');
});

test('a failed comparison identifies the unsent new choice and still observes the earlier Save', async t => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS', path = 'models/role/consciousness';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path });
    page.server.answers.push(() => response({ error: 'reply lost' }, 502));
    await page.type('wake-after'); await page.save();
    await page.type('wake-new');
    const restore = failReads(page);
    page.ctx.onScreen = () => false;
    await page.save();
    const message = 'This Save was not sent. The earlier Save is still unconfirmed. Settings could not be read. Save again.';
    assert.equal(page.container.querySelector('[data-editor-result]')._text, message);
    assert.deepEqual(page.toasts(), [`Consciousness: ${message}`]);
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [key]: 'openai::wake-after' }]);
    assert.equal(page.container.querySelector('[data-model-role-model]').value, 'wake-new');

    restore(); page.elsewhere(key, 'openai::wake-after'); await readSettings();
    assert.match(page.result(), /^Current choice confirmed\..*Changes made since are not saved yet/);
    assert.equal(page.handle.unsaved(), true);
    assert.equal(page.container.querySelector('[data-model-role-model]').value, 'wake-new');
    await page.save();
    assert.equal(page.server.posts[1].precondition[key], `${key}@1`);
    assert.equal(page.server.values[key], 'openai::wake-new');
});

test('a lost model Save with a matching new launch default confirms only the current value and keeps newer typing', async (t) => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path: 'models/role/consciousness' });
    const document = page.server.document;
    let launch = 'openai::wake-before';
    page.server.values[key] = undefined;  // the initial value shown above came from launch, too
    page.server.document = () => {
        const read = document();
        read[key] ??= launch;
        return read;
    };
    const savedEvents = [];
    page.window.addEventListener('ouro:settings-updated', ({ detail }) => savedEvents.push(detail));
    const lostReply = deferred();
    page.server.answers.push(async () => {
        await lostReply.promise;
        launch = 'openai::wake-after';
        page.server.tokens[key] = 1;  // a restart changed the effective value and its token, not the stored key
        return response({ error: 'reply lost' }, 502);
    });
    await page.type('wake-after');
    await page.save();
    assert.equal(page.handle.saveStatus(), 'Saving…');
    await page.type('wake-later');
    lostReply.resolve();
    await settle();
    assert.deepEqual([page.server.posts.length, page.server.values[key], settingsReadSnapshot()[key]], [1, undefined, 'openai::wake-after']);
    assert.deepEqual(savedEvents, []);
    assert.equal(page.result(), 'Current choice confirmed. The Save reply was lost. Changes made since are not saved yet.');
    assert.equal(page.handle.saveStatus(), 'Not saved yet');
    assert.equal(page.container.querySelector('[data-model-role-model]').value, 'wake-later');
    assert.equal(page.container.querySelector('[data-editor-save]').disabled, false);
    await page.save();
    assert.deepEqual(page.server.posts.map(({ settings, precondition }) => [settings[key], precondition[key]]),
        [['openai::wake-after', `${key}@0`], ['openai::wake-later', `${key}@1`]]);
    assert.equal(page.server.values[key], 'openai::wake-later');
    assert.match(page.result(), /^Saved/);
});

test('a late accepted recovery read settles a role that went Back even while a newer Save compares', async (t) => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS';
    const path = 'models/role/consciousness';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path });
    await page.type('wake-after');
    page.server.answers.push(() => response({ error: 'reply lost' }, 502));
    await page.save();
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');
    page.elsewhere(key, 'openai::wake-after');
    const compare = holdRead(page);
    await page.save();
    Object.defineProperty(page.container, 'isConnected', { value: false, configurable: true });
    await readSettings();
    assert.equal(page.handle.saveStatus(), 'Saving…', 'readback of the first Save cannot repaint a newer Save');
    compare.resolve();
    await settle();
    assert.equal(page.server.posts.length, 1, 'the first choice is already stored');
    assert.equal(page.handle.saveStatus(), '');
    assert.equal(page.result(), 'Current choice confirmed. The Save reply was lost.');
    Object.defineProperty(page.container, 'isConnected', { value: true, configurable: true });
    page.elsewhere(key, 'openai::wake-later');
    await readSettings();
    assert.equal(page.result(), '', 'a different model must not inherit this press’s observation');
});

test('a stale comparison cannot consume a reversal pressed while reconnect confirms the earlier Save', async (t) => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS', path = 'models/role/consciousness';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path });
    await page.type('wake-after');
    page.server.answers.push(() => response({ error: 'reply lost' }, 502));
    await page.save();
    const compare = deferred(), snapshot = page.server.document(), original = page.routes.get('/api/settings');
    page.routes.set('/api/settings', () => {
        page.routes.set('/api/settings', original);
        return compare.promise.then(() => response(snapshot));
    });
    await page.type('wake-before');
    await page.save();
    page.elsewhere(key, 'openai::wake-after');
    await readSettings();
    await page.type('wake-typed-later');
    compare.resolve();
    await settle();
    assert.deepEqual(page.server.posts.map(({ settings, precondition }) => [settings[key], precondition[key]]),
        [['openai::wake-after', `${key}@0`], ['openai::wake-before', `${key}@1`]]);
    assert.equal(page.container.querySelector('[data-model-role-model]').value, 'wake-typed-later');
    assert.match(page.result(), /^Saved.*Changes made since are not saved yet/);
});

test('a detached role finishes an unknown Save on the next accepted GET without another press', async (t) => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path: 'models/role/consciousness' });
    await page.type('wake-after');
    page.server.answers.push(() => response({ error: 'reply lost' }, 502));
    Object.defineProperty(page.container, 'isConnected', { value: false, configurable: true });
    await page.save();
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');
    assert.deepEqual(page.toasts(), ['Consciousness: Save not confirmed']);
    const other = showToast('Another notice', 'warn');
    t.after(() => other.dispose());
    page.elsewhere(key, 'openai::wake-after');
    await readSettings();
    assert.equal(page.handle.saveStatus(), '');
    assert.equal(page.handle.unsaved(), false);
    assert.equal(page.result(), 'Current choice confirmed. The Save reply was lost.');
    assert.deepEqual(page.toasts(), ['Another notice'], 'the confirming GET retires only this form’s earlier toast');
    assert.equal(page.server.posts.length, 1);
});

test('a comparison never substitutes an older display request that answers during Save', async t => {
    const path = 'models/role/websearch', key = 'OUROBOROS_WEBSEARCH_MODEL';
    const page = await open(t, path);
    const get = selector => page.container.querySelector(selector);
    const model = get('#s-websearch-model');
    model.value = 'gpt-search'; await model.fire('input', { target: model });
    const display = deferred(), comparison = deferred(), original = page.routes.get('/api/settings');
    const prior = page.server.document();
    const reads = [() => display.promise.then(() => response({ ...prior, [key]: 'gpt-search' })),
        () => comparison.promise.then(() => response(prior))];
    page.routes.set('/api/settings', (url, init = {}) => !init.method && reads.length ? reads.shift()() : original(url, init));
    const showing = readSettings();
    const saved = page.press(get('[data-editor-save]'));
    await settle(); display.resolve(); await showing;
    comparison.resolve(); await saved;
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [key]: 'gpt-search' }], 'the older equal display could not consume the press');
    assert.equal(page.server.values[key], 'gpt-search');
});

test('an older display cannot consume a retry or its later typing after a lost model Save', async t => {
    for (const search of [false, true]) for (const laterTyping of [false, true]) {
        await t.test(`${search ? 'Web search' : 'Consciousness'}; later typing: ${laterTyping}`, async t => {
            const path = `models/role/${search ? 'websearch' : 'consciousness'}`;
            const key = search ? 'OUROBOROS_WEBSEARCH_MODEL' : 'OUROBOROS_MODEL_CONSCIOUSNESS';
            const wire = name => search ? name : `openai::${name}`;
            const values = { [key]: wire('model-before') };
            const page = search ? await open(t, path, { values }) : await mainPage(t, values, { path });
            const get = selector => page.container.querySelector(selector);
            const model = get(search ? '#s-websearch-model' : '[data-model-role-model]');
            const type = search ? async name => {
                assert.equal(model.disabled, false);
                model.value = name; await model.fire('input', { target: model }); await settle();
            } : page.type;
            const save = () => page.press(get('[data-editor-save]'));
            page.server.answers.push(() => response({ error: 'reply lost' }, 502));
            await type('model-after'); await save();
            assert.equal(page.handle.saveStatus(), 'Save not confirmed');

            // The display caught the first write before another window restored the original value and provenance.
            page.server.values[key] = wire('model-after'); page.server.tokens[key] = 1;
            const old = page.server.document(), display = deferred(), compare = deferred();
            const original = page.routes.get('/api/settings');
            const reads = [() => display.promise.then(() => response(old)), () => compare.promise.then(() => original('/api/settings'))];
            page.routes.set('/api/settings', (url, init = {}) => !init.method && reads.length ? reads.shift()() : original(url, init));
            const showing = readSettings(); await settle();
            page.server.values[key] = wire('model-before'); page.server.tokens[key] = 0;
            const saved = save(); await settle();
            assert.equal(reads.length, 0, 'both GETs are in flight');
            if (laterTyping) await type('model-later');
            display.resolve(); await showing;
            assert.equal(page.handle.saveStatus(), 'Saving…');
            assert.equal(page.server.posts.length, 1);
            compare.resolve(); await saved; await settle();
            assert.deepEqual(page.server.posts.map(post => [post.settings[key], post.precondition[key]]),
                [[wire('model-after'), `${key}@0`], [wire('model-after'), `${key}@0`]]);
            assert.equal(page.server.values[key], wire('model-after'));
            assert.equal(page.handle.unsaved(), laterTyping);
            if (laterTyping) {
                assert.equal(model.value, 'model-later');
                assert.match(get('[data-editor-result]').textContent, /^Saved.*Changes made since are not saved yet/);
            }
        });
    }
});

test('an unchanged retry reports the Save it confirmed in either model editor', async t => {
    for (const search of [false, true]) for (const laterTyping of [false, true]) {
        await t.test(`${search ? 'Web search' : 'Consciousness'}; later typing: ${laterTyping}`, async t => {
            const path = `models/role/${search ? 'websearch' : 'consciousness'}`;
            const key = search ? 'OUROBOROS_WEBSEARCH_MODEL' : 'OUROBOROS_MODEL_CONSCIOUSNESS';
            const wire = name => search ? name : `openai::${name}`;
            const values = { [key]: wire('model-before') };
            const page = search ? await open(t, path, { values }) : await mainPage(t, values, { path });
            const get = selector => page.container.querySelector(selector);
            const model = get(search ? '#s-websearch-model' : '[data-model-role-model]');
            const save = () => page.press(get('[data-editor-save]'));
            const type = search ? async name => {
                model.value = name; await model.fire('input', { target: model }); await settle();
            } : page.type;

            page.server.answers.push(() => response({ error: 'reply lost' }, 502));
            await type('model-after'); await save();
            assert.equal(page.handle.saveStatus(), 'Save not confirmed');
            // Before a retry the server can attest the first choice. The same press must never resend it.
            page.server.values[key] = wire('model-after'); page.server.tokens[key] = 1;
            if (!laterTyping) { await type('model-scratch'); await type('model-after'); }
            const comparison = holdRead(page);
            const pressed = save(); await settle();
            assert.equal(page.handle.saveStatus(), 'Saving…');
            if (laterTyping) await type('model-later');
            comparison.resolve(); await pressed; await settle();

            assert.deepEqual(page.server.posts.map(post => post.settings), [{ [key]: wire('model-after') }]);
            assert.equal(page.handle.unsaved(), laterTyping);
            assert.equal(model.value, laterTyping ? 'model-later' : 'model-after');
            assert.equal(get('[data-editor-result]').textContent, 'Current choice confirmed. The Save reply was lost.'
                + (laterTyping ? ' Changes made since are not saved yet.' : ''));
        });
    }
});

test('a compatible Web search write keeps its input until the complete pair is read', async t => {
    const path = 'models/role/websearch', sourceKey = 'OUROBOROS_WEBSEARCH_BACKEND', modelKey = 'OUROBOROS_WEBSEARCH_MODEL';
    for (const peer of ['source', 'model']) await t.test(peer, async t => {
        const page = await open(t, path, { values: peer === 'source' ? {} : { [sourceKey]: 'openai', [modelKey]: 'openai::gpt-5.2' } });
        const get = selector => page.container.querySelector(selector);
        const source = get('#s-websearch-source'), model = get('#s-websearch-model'), save = get('[data-editor-save]');
        if (peer === 'source') {
            model.value = 'gpt-search'; await model.fire('input', { target: model });
            page.server.values[sourceKey] = 'openrouter'; page.server.tokens[sourceKey] = 1;
        } else {
            source.value = 'anthropic'; await source.fire('change', { target: source });
            page.server.values[modelKey] = ''; page.server.tokens[modelKey] = 1;
        }
        const wire = peer === 'source' ? { [modelKey]: 'gpt-search' } : { [sourceKey]: 'anthropic' };
        const original = page.routes.get('/api/settings'), reply = deferred();
        let offline = true;
        page.routes.set('/api/settings', (url, init = {}) => !init.method && offline && page.server.posts.length
            ? reply.promise.then(() => response({ error: 'follow-up offline' }, 500)) : original(url, init));
        await page.press(save);
        assert.deepEqual(page.server.posts.map(post => post.settings), [wire]);
        assert.equal(modelNeedsRead('models:websearch'), true);
        const shown = () => page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path } });
        shown(); await settle(); await page.press(save);
        assert.equal(page.server.posts.length, 1);
        assert.equal(save.disabled, true);
        assert.deepEqual([source.value, model.value], peer === 'source' ? ['auto', 'gpt-search'] : ['anthropic', 'openai::gpt-5.2']);
        reply.resolve(); await settle();
        assert.match(get('[data-models-reading]').textContent, /Could not be read/);
        assert.equal(save.disabled, true);
        offline = false; shown(); await settle();
        assert.deepEqual([source.value, model.value], peer === 'source' ? ['openrouter', 'gpt-search'] : ['anthropic', '']);
        assert.equal(save.disabled, false);
        assert.match(get('[data-editor-result]').textContent, /^Saved/);
    });
});

test('a lost Web search reply shows the observed pair even when the display refresh fails', async t => {
    const sourceKey = 'OUROBOROS_WEBSEARCH_BACKEND', modelKey = 'OUROBOROS_WEBSEARCH_MODEL';
    const page = await open(t, 'models/role/websearch', { values: { [modelKey]: 'search-before' } });
    const node = selector => page.container.querySelector(selector);
    const model = node('#s-websearch-model'), source = node('#s-websearch-source');
    const route = page.routes.get('/api/settings');
    let recoveryReads = 0;
    page.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method === 'POST') {
            assert.equal((await route(url, init)).ok, true);
            return response({ error: 'reply lost' }, 502);
        }
        if (page.server.posts.length && ++recoveryReads > 1) return response({ error: 'offline' }, 500);
        return route(url, init);
    });
    model.value = 'search-after'; await model.fire('input', { target: model });
    page.server.values[sourceKey] = 'openrouter'; page.server.tokens[sourceKey] = 1;
    await page.press(node('[data-editor-save]'));
    assert.deepEqual([source.value, model.value, page.handle.unsaved()], ['openrouter', 'search-after', false]);
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [modelKey]: 'search-after' }]);
    assert.equal(recoveryReads, 2, 'one recovery GET and the already scheduled display GET');
    assert.match(node('[data-editor-result]').textContent, /^Current choice confirmed/);
});

test('Web search can deliberately restore the previous model after a retry saved with needsRead', async t => {
    const sourceKey = 'OUROBOROS_WEBSEARCH_BACKEND', modelKey = 'OUROBOROS_WEBSEARCH_MODEL';
    const page = await open(t, 'models/role/websearch', { values: { [modelKey]: 'search-before' } });
    const node = selector => page.container.querySelector(selector);
    const model = node('#s-websearch-model'), save = () => page.press(node('[data-editor-save]'));
    const type = async value => { model.value = value; await model.fire('input', { target: model }); };
    let restore;
    page.server.answers.push(() => { restore = failReads(page); return response({ error: 'reply lost' }, 502); });
    await type('search-after'); await save();
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');

    restore(); page.server.values[sourceKey] = 'openrouter'; page.server.tokens[sourceKey] = 1;
    const route = page.routes.get('/api/settings');
    page.routes.set('/api/settings', async (url, init = {}) => {
        const result = await route(url, init);
        if (init.method === 'POST') restore = failReads(page);
        return result;
    });
    await save();
    assert.equal(modelNeedsRead('models:websearch'), true);
    assert.equal(node('[data-editor-save]').disabled, true);
    assert.equal(model.value, 'search-after', 'the receipt is the baseline of later typing while its peer is unread');
    assert.match(node('[data-models-reading]').textContent, /Could not be read/);

    restore(); page.routes.set('/api/settings', route);
    await type('search-before'); await save();
    assert.deepEqual(page.server.posts.map(post => post.settings), [
        { [modelKey]: 'search-after' }, { [modelKey]: 'search-after' }, { [modelKey]: 'search-before' },
    ]);
    assert.deepEqual(page.server.posts[2].precondition, { [modelKey]: `${modelKey}@1`, [sourceKey]: `${sourceKey}@1` });
    assert.deepEqual([page.server.values[modelKey], page.server.values[sourceKey]], ['search-before', 'openrouter']);
});

test('equal Vision window proves its own stored entry despite a sibling edit', async t => {
    const key = 'OUROBOROS_MODEL_VISION', win = MODEL_CONTEXT_KEY;
    for (const mode of ['stored sibling', 'lost storage', 'different window']) await t.test(mode, async t => {
        const page = await mainPage(t, { [key]: 'openai::vision-before' }, { path: 'models/role/vision' });
        let restore;
        page.server.answers.push(settings => {
            page.elsewhere(key, settings[key]);
            restore = failReads(page);
            return response({ error: 'reply lost' }, 502);
        });
        await page.type('vision-after'); await typeWindow(page, '64000');
        page.elsewhere(win, { ...page.server.values[win], vision: 64000 });
        await page.save();
        assert.deepEqual(page.server.posts.map(post => post.settings), [{ [key]: 'openai::vision-after' }]);
        assert.equal(page.handle.saveStatus(), 'Save not confirmed');
        page.elsewhere(win, { ...page.server.values[win], light: 80000, vision: mode === 'different window' ? 72000 : 64000 });
        if (mode === 'lost storage') page.server.meta = { role_options_saved: { [win]: ['light'] } };
        restore(); await readSettings();
        assert.equal(page.handle.unsaved(), mode !== 'stored sibling');
        assert.match(page.result(), mode === 'stored sibling' ? /^Current choice confirmed/ : /^Save not confirmed/);
        assert.equal(page.server.wire.length, 1);
    });
});

test('Main receipt publishes the pinned checker or waits for withheld companion options', async t => {
    const main = 'OUROBOROS_MODEL', safety = 'OUROBOROS_MODEL_SAFETY', accounts = MODEL_ACCOUNTS_KEY;
    for (const withheld of ['', 'other map', 'same map']) await t.test(withheld || 'only model pin', async t => {
        const page = await mainPage(t, { [safety]: '', [accounts]: {} });
        const endpoint = '/api/owner/safety-model', original = page.routes.get(endpoint);
        page.routes.set(endpoint, async (url, init) => {
            const data = await (await original(url, init)).json();
            page.elsewhere(safety, VALUES.OUROBOROS_MODEL);
            data.changes[safety] = { old: '', new: VALUES.OUROBOROS_MODEL, token: `${safety}@1` };
            if (withheld === 'other map') {
                page.elsewhere(accounts, { safety: 'checker-pin' });
                data.changes[accounts] = { withheld: 'structure', token: `${accounts}@1` };
            } else if (withheld === 'same map') {
                page.elsewhere(MODEL_CONTEXT_KEY, { ...page.server.values[MODEL_CONTEXT_KEY], safety: 64000 });
                data.changes[MODEL_CONTEXT_KEY] = { withheld: 'structure', token: `${MODEL_CONTEXT_KEY}@2` };
            }
            failReads(page);
            return response(data);
        });
        await page.type('gpt-next');
        if (withheld === 'same map') await typeWindow(page, '32000');
        await page.save();
        assert.equal(settingsReadSnapshot()[safety], '');
        assert.deepEqual([settingsSnapshot()[main], settingsSnapshot()[safety], modelNeedsRead('models/role/main')], withheld
            ? [VALUES[main], '', true] : ['claudexor::codex=gpt-next', VALUES[main], false]);
    });
});

test('a direct Main Save between named keys waits for the full effective proposal pair', async t => {
    const main = 'OUROBOROS_MODEL', light = 'OUROBOROS_MODEL_LIGHT', chain = 'OUROBOROS_MODEL_FALLBACKS';
    const work = 'openai@work::', home = 'openai@home::', endpoint = '/api/owner/safety-model';
    for (const asking of [false, true]) await t.test(asking ? 'choose first key' : 'switch an existing key', async t => {
        const before = asking ? 'openai::' : home;
        const page = await mainPage(t, { [main]: `${before}gpt-before`, [light]: `${before}gpt-light`, [chain]: `${before}gpt-fallback`,
            [MODEL_ACCOUNTS_KEY]: {}, OUROBOROS_CONNECTIONS: [{ kind: 'openai', name: 'work', api_key: 'test-w' },
                { kind: 'openai', name: 'home', api_key: 'test-h' }] },
        { meta: { main_connection_choice: asking ? ['openai@work', 'openai@home'] : [] } });
        const write = page.routes.get(endpoint);
        page.routes.set(endpoint, async (url, init) => {
            const receipt = await write(url, init);
            assert.equal(receipt.ok, true);
            page.server.meta.main_connection_choice = [];
            page.elsewhere(light, `${work}gpt-light`);
            page.elsewhere(chain, `${work}gpt-fallback`);
            return receipt;  // proposed companions are not listed in changes
        });
        await page.type(`${work}gpt-after`);
        const reads = gatedReads(page.routes);
        await page.save();
        assert.deepEqual(page.server.checker.map(post => post.settings), [{ [main]: `${work}gpt-after` }]);
        assert.equal(reads.count(), 1, 'the ordinary POST did not wait for a comparison; this is its display GET');
        assert.equal(modelNeedsRead('models/role/main'), true);
        assert.deepEqual([main, light, chain].map(key => settingsSnapshot()[key]),
            [`${before}gpt-before`, `${before}gpt-light`, `${before}gpt-fallback`]);
        await reads.answer(0, false);
        assert.equal(modelNeedsRead('models/role/main'), true);
        assert.match(page.container.querySelector('[data-models-reading]').textContent, /Could not be read/);
        const read = readSettings(); await settle(); await reads.answer(1); await read;
        assert.deepEqual([main, light, chain].map(key => settingsSnapshot()[key]),
            [`${work}gpt-after`, `${work}gpt-light`, `${work}gpt-fallback`]);
        assert.equal(modelNeedsRead('models/role/main'), false);
    });
});

test('a retained map with Main already on Standard can prove a lost combined reply without a new tier token', async t => {
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY, main = 'OUROBOROS_MODEL', endpoint = '/api/owner/safety-model';
    const page = await mainPage(t, { [tiers]: { main: 'standard' }, OUROBOROS_MODEL_LIGHT: '' },
        { meta: { retained_tier: { ...RETAINED_TIER, chosen: ['main'] } } });
    const write = page.routes.get(endpoint);
    page.routes.set(endpoint, async (url, init) => {
        assert.equal((await write(url, init)).ok, true);
        page.server.tokens[tiers] = 0;  // the retained fact and the role map both stayed the same
        return response({ error: 'reply lost' }, 502);
    });
    await page.type('gpt-next'); await page.save();
    assert.deepEqual(page.server.checker.map(post => post.settings), [{ [main]: 'claudexor::codex=gpt-next', [tiers]: { main: 'standard' } }]);
    assert.equal(page.result(), 'Current choice confirmed. The Save reply was lost.');
    assert.equal(page.handle.unsaved(), false);
});

test('a successful local-only Save rebases later typing against the observed chain, with no marker invented', async t => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', lane = 'USE_LOCAL_FALLBACK', path = 'models/role/fallback/1';
    const page = await mainPage(t, { [chain]: '' }, { path });
    const doc = page.server.document;
    page.server.document = () => {
        const read = doc();
        if (read[lane] && !read[chain]) read[chain] = `${read.OUROBOROS_MODEL} (local)`;
        return read;
    };
    const release = deferred();
    page.server.answers.push(async () => {
        await release.promise;
        page.elsewhere(lane, true); page.server.tokens[chain] = 1;  // proposal, no stored marker or chain receipt
        return response({ status: 'saved', changes: { [lane]: { old: false, new: true, token: `${lane}@1` } } });
    });
    const box = page.container.querySelector('[data-model-local]');
    box.checked = true; await box.fire('change', { target: box });
    await page.save(); await page.type('openai::gpt-replacement');
    release.resolve(); await settle();
    assert.equal(page.handle.unsaved(), true);
    await page.save();
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [lane]: true, [LOCAL_ONLY]: true }, { [chain]: 'openai::gpt-replacement' }]);
    assert.equal(page.server.posts[1].precondition[chain], `${chain}@1`);
});

test('a lost reply clearing Local observes an empty proposal or the unchanged identical literal', async t => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', lane = 'USE_LOCAL_FALLBACK', label = `${VALUES.OUROBOROS_MODEL} (local)`;
    for (const authored of [false, true]) await t.test(String(authored), async t => {
        const page = await mainPage(t, { [chain]: label, [lane]: true }, { path: 'models/role/fallback/1' });
        page.server.answers.push(() => {
            page.elsewhere(lane, false);
            if (!authored) page.elsewhere(chain, '');
            return response({ error: 'reply lost' }, 502);
        });
        const box = page.container.querySelector('[data-model-local]');
        box.checked = false; await box.fire('change', { target: box });
        await page.save();
        assert.deepEqual(page.server.posts.map(post => post.settings), [{ [lane]: false }]);
        assert.equal(settingsReadSnapshot()[chain], authored ? label : '');
        assert.match(page.result(), /^Current choice confirmed/);
        assert.equal(page.handle.unsaved(), false);
    });
});

test('options typed during Local clear require an entry in the resulting list or a replacement model', async t => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', lane = 'USE_LOCAL_FALLBACK', label = `${VALUES.OUROBOROS_MODEL} (local)`;
    for (const authored of [false, true]) await t.test(authored ? 'literal' : 'proposal', async t => {
        const page = await mainPage(t, { [chain]: label, [lane]: true, [MODEL_CONTEXT_KEY]: {} }, { path: 'models/role/fallback/1' });
        const box = page.container.querySelector('[data-model-local]');
        const route = page.routes.get('/api/settings'), release = deferred();
        page.routes.set('/api/settings', async (url, init = {}) => {
            const receipt = await route(url, init);
            if (init.method === 'POST' && page.server.posts.length === 1) {
                await release.promise;
                if (!authored) page.elsewhere(chain, '');  // regenerated projection, omitted from the write receipt
            }
            return receipt;
        });
        box.checked = false; await box.fire('change', { target: box });
        await page.save(); await typeWindow(page, '48000');
        release.resolve(); await settle();
        assert.deepEqual(page.server.posts.map(post => post.settings), [{ [lane]: false }]);
        assert.equal(settingsReadSnapshot()[chain], authored ? label : '');
        assert.equal(page.handle.unsaved(), true);
        await page.save();
        if (authored) {
            assert.deepEqual(page.server.posts[1].settings, { [MODEL_CONTEXT_KEY]: { fallback: [48000] } });
            assert.equal(page.server.values[chain], label);
        } else {
            assert.equal(page.server.posts.length, 1, 'no orphaned role-map entry is sent');
            assert.match(page.result(), /fallback is no longer in the list.*Choose a model/);
            assert.equal(page.container.querySelector('[data-model-role-context]').value, '48000');
            assert.equal(page.handle.unsaved(), true);
            await page.type('openai::replacement'); await typeWindow(page, '48000'); await page.save();
            assert.deepEqual(page.server.posts[1].settings, { [chain]: 'openai::replacement', [MODEL_CONTEXT_KEY]: { fallback: [48000] } });
        }
        assert.equal(page.handle.unsaved(), false);
    });
});

test('a clean late confirmation replaces the refusal of a second press', async t => {
    for (const search of [false, true]) await t.test(search ? 'Web search' : 'Consciousness', async t => {
        const path = `models/role/${search ? 'websearch' : 'consciousness'}`;
        const key = search ? 'OUROBOROS_WEBSEARCH_MODEL' : 'OUROBOROS_MODEL_CONSCIOUSNESS';
        const page = search ? await open(t, path) : await mainPage(t, { [key]: 'openai::wake-before' }, { path });
        const get = selector => page.container.querySelector(selector);
        const save = () => page.press(get('[data-editor-save]'));
        const model = get(search ? '#s-websearch-model' : '[data-model-role-model]');
        if (search) { model.value = 'gpt-next'; await model.fire('input', { target: model }); }
        else await page.type('wake-next');
        page.server.answers.push(() => response({ saved: null, error: 'response unavailable' }, 503),
            () => response({ saved: false, code: 'settings_busy', error: 'Settings are busy. Save again.' }, 503));
        await save(); await save();
        assert.match(get('[data-editor-result]').textContent, /^Not saved/);
        page.server.values[key] = search ? 'gpt-next' : 'openai::wake-next'; page.server.tokens[key] = 1;
        await readSettings();
        assert.equal(get('[data-editor-result]').textContent, 'Current choice confirmed. The Save reply was lost.');
        assert.equal(page.handle.unsaved(), false);
        assert.equal(page.server.posts.length, 2);
    });
});

test('an unsent comparison names the retry and puts the raw failure under Details', async t => {
    const path = 'models/role/websearch';
    const page = await open(t, path);
    const model = page.container.querySelector('#s-websearch-model');
    model.value = 'gpt-next'; await model.fire('input', { target: model });
    page.routes.set('/api/settings', () => response({ error: 'synthetic read details' }, 503));
    await page.press(page.container.querySelector('[data-editor-save]'));
    const result = page.container.querySelector('[data-editor-result]');
    assert.equal(result._text, 'Not saved. Settings could not be read. Save again.');
    assert.equal(result.querySelector('.ui-result-details').textContent, 'synthetic read details');
    assert.equal(model.value, 'gpt-next');
    assert.equal(page.server.wire.length, 0);
});

test('a coupled role Save re-compares once after a known no-write map conflict', async t => {
    const key = MODEL_CONTEXT_KEY, role = 'OUROBOROS_MODEL_VISION', path = 'models/role/vision', endpoint = '/api/owner/safety-model';
    for (const moved of ['light', 'vision']) await t.test(moved, async t => {
        const page = await mainPage(t, { [role]: 'openai::vision-before' }, { path });
        const write = page.routes.get(endpoint);
        page.routes.set(endpoint, (url, init) => {
            if (!page.server.checker.length) page.elsewhere(key, { ...page.server.values[key], [moved]: 80000 });
            return write(url, init);
        });
        await typeWindow(page, '32000'); await page.save();
        assert.equal(page.server.checker.length, moved === 'light' ? 2 : 1);
        assert.equal(page.server.values[key][moved], 80000);
        assert.equal(page.server.values[key].vision, moved === 'light' ? 32000 : 80000);
        assert.equal(page.handle.unsaved(), moved === 'vision');
    });
});

test('a different role window retires its Saved acknowledgement on the same model', async t => {
    const path = 'models/role/vision', role = 'OUROBOROS_MODEL_VISION', key = MODEL_CONTEXT_KEY;
    const page = await mainPage(t, { [role]: 'openai::vision-current' }, { path });
    await typeWindow(page, '48000'); await page.save();
    assert.match(page.result(), /^Saved/);
    page.elsewhere(key, { ...page.server.values[key], light: 32000 }); await readSettings();
    assert.match(page.result(), /^Saved/, 'a sibling’s window does not retire the acknowledgement');
    page.elsewhere(key, { ...page.server.values[key], vision: 64000 }); await readSettings();
    assert.equal(page.result(), '');
    assert.equal(page.server.values[role], 'openai::vision-current');
});

test('Discard retires only the notice for that form', async t => {
    for (const search of [false, true]) await t.test(search ? 'Web search' : 'Consciousness', async t => {
        const path = `models/role/${search ? 'websearch' : 'consciousness'}`;
        const page = search ? await open(t, path) : await mainPage(t, { OUROBOROS_MODEL_CONSCIOUSNESS: 'openai::wake-before' }, { path });
        const get = selector => page.container.querySelector(selector);
        page.ctx.onScreen = () => false;
        if (search) {
            const model = get('#s-websearch-model'); model.value = 'gpt-next'; await model.fire('input', { target: model });
        } else await page.type('wake-next');
        page.server.answers.push(() => response({ saved: false, error: 'Choose a different model.' }, 400));
        await page.press(get('[data-editor-save]'));
        const other = showToast('Another notice', 'warn'); t.after(() => other.dispose());
        assert.equal(page.toasts().length, 2);
        page.ctx.onScreen = () => true;
        await page.press(get('[data-editor-discard]'));
        assert.deepEqual(page.toasts(), ['Another notice']);
        assert.equal(get('[data-editor-result]').textContent, '');
    });
});

test('a reconnect GET showing the current model can overtake its failed recovery GET', async (t) => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path: 'models/role/consciousness' });
    await page.type('wake-after');
    const reads = gatedReads(page.routes);
    page.server.answers.push(() => {
        page.elsewhere(key, 'openai::wake-after');
        return response({ error: 'reply lost' }, 502);
    });
    await page.save();
    assert.equal(reads.count(), 1);
    const reconnect = readSettings();
    await settle();
    await reads.answer(1);
    await reconnect;
    await reads.answer(0, false);
    assert.equal(page.result(), 'Current choice confirmed. The Save reply was lost.');
    assert.equal(page.handle.unsaved(), false);
    assert.equal(page.server.posts.length, 1);
});

test('a lost tier reply settles on its scoped saved entry even if a sibling changes, without taking later typing', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY, endpoint = '/api/owner/safety-model';
    const page = await mainPage(t, { [key]: { main: 'standard', light: 'fast' } });
    const write = page.routes.get(endpoint);
    let back;
    page.routes.set(endpoint, async (url, init) => {
        const reply = await write(url, init);
        if (page.server.checker.length !== 1) return reply;
        assert.equal(reply.ok, true);
        back = failReads(page);
        return response({ error: 'reply lost' }, 502);
    });
    await pickTier(page, '');
    await page.save();
    assert.deepEqual(page.server.values[key], { main: '', light: 'fast' });
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');
    await page.type('gpt-later');
    page.elsewhere(key, { main: '', light: 'economy' });
    back();
    await readSettings();
    assert.equal(page.handle.saveStatus(), 'Not saved yet');
    assert.match(page.result(), /^Saved.*Changes made since are not saved yet/);
    assert.equal(page.container.querySelector('[data-model-role-model]').value, 'gpt-later');
    await page.save();
    assert.deepEqual(page.server.checker.map(({ settings }) => settings),
        [{ [key]: { main: '' } }, { OUROBOROS_MODEL: 'claudexor::codex=gpt-later' }]);
    assert.deepEqual(page.server.values[key], { main: '', light: 'economy' });
});

test('a saved Main tier on another model, lane or subscription account cannot settle this press', async (t) => {
    const tiers = MODEL_PROCESSING_PREFERENCES_KEY, endpoint = '/api/owner/safety-model';
    const moves = { OUROBOROS_MODEL: 'claudexor::codex=gpt-rival', USE_LOCAL_MAIN: true,
        [MODEL_ACCOUNTS_KEY]: { ...VALUES[MODEL_ACCOUNTS_KEY], main: 'rival-pin' } };
    for (const [key, value] of Object.entries(moves)) await t.test(key, async (t) => {
        const page = await mainPage(t, { [tiers]: { main: 'standard' } });
        page.routes.set(endpoint, async () => {
            page.elsewhere(key, value);
            page.elsewhere(tiers, { main: '' });
            return response({ error: 'reply lost' }, 502);
        });
        await pickTier(page, '');
        await page.save();
        assert.equal(page.handle.unsaved(), true);
        assert.match(page.result(), /^Save not confirmed/);
    });
});

test('delayed Vision recovery keeps the comparison-equal route so an explicit reversal is another write', async (t) => {
    const key = 'OUROBOROS_MODEL_VISION', endpoint = '/api/owner/safety-model';
    for (const moved of [false, true]) await t.test(moved ? 'a moved equal token cannot settle the draft' : 'same match rebases the draft', async (t) => {
        const page = await mainPage(t, { [key]: 'openai::vision-before' }, { path: 'models/role/vision' });
        const write = page.routes.get(endpoint);
        let restore;
        page.routes.set(endpoint, async (url, init) => {
            const receipt = await write(url, init);
            assert.equal(receipt.ok, true);
            restore = failReads(page);
            return response({ error: 'reply lost' }, 502);
        });
        await page.type('vision-after');
        await typeWindow(page, '64000');
        page.elsewhere(key, 'openai::vision-after');
        await page.save();
        assert.deepEqual(page.server.checker.map(({ settings, precondition }) => [settings, precondition[key]]),
            [[{ [MODEL_CONTEXT_KEY]: { vision: 64000 } }, `${key}@1`]], 'comparison found the route already set');
        assert.equal(page.handle.saveStatus(), 'Save not confirmed');
        await page.type('vision-before');
        if (moved) page.elsewhere(key, 'openai::vision-later');
        restore();
        await readSettings();
        assert.equal(page.handle.unsaved(), true);
        assert.equal(page.container.querySelector('[data-model-role-model]').value, 'vision-before');
        assert.equal(page.server.posts.length, 0);
        if (moved) { assert.equal(page.handle.saveStatus(), 'Save not confirmed'); return; }
        assert.match(page.result(), /^Saved.*Changes made since are not saved yet/);
        await page.save();
        assert.deepEqual(page.server.posts.map(({ settings, precondition }) => [settings, precondition[key]]),
            [[{ [key]: 'openai::vision-before' }, `${key}@1`]]);
        assert.equal(page.server.values[key], 'openai::vision-before');
        assert.equal(page.server.values[MODEL_CONTEXT_KEY].vision, 64000);
    });
});

test('a lost Vision option reply needs the saved entry on its source and lane, despite unrelated Light edits', async (t) => {
    const key = 'OUROBOROS_MODEL_VISION', endpoint = '/api/owner/safety-model';
    for (const [kind, route] of [['same route', ''], ['new provider', 'anthropic::vision-other'], ['local lane', 'openai::vision-before (local)']]) {
        await t.test(kind, async (t) => {
            const page = await mainPage(t, { [key]: 'openai::vision-before' }, { path: 'models/role/vision' });
            const write = page.routes.get(endpoint);
            let rules;
            page.routes.set(endpoint, async (url, init) => {
                rules = JSON.parse(init.body);
                if (route) page.elsewhere(key, route); // another device won; this request did not write
                else assert.equal((await write(url, init)).ok, true);
                page.elsewhere(MODEL_CONTEXT_KEY, { ...page.server.values[MODEL_CONTEXT_KEY], light: 80000, vision: 64000 });
                return response({ error: 'reply lost' }, 502);
            });
            await typeWindow(page, '64000');
            await page.save();
            assert.deepEqual([rules.settings, rules.if_unchanged[key]], [{ [MODEL_CONTEXT_KEY]: { vision: 64000 } }, `${key}@0`]);
            assert.equal(page.handle.unsaved(), Boolean(route));
            assert.match(page.result(), route ? /^Save not confirmed/ : /^Saved/);
            assert.equal(settingsReadSnapshot()[MODEL_CONTEXT_KEY].vision, 64000);
            assert.equal(settingsReadSnapshot()[MODEL_CONTEXT_KEY].light, 80000);
            assert.equal(settingsReadSnapshot()[key], route || 'openai::vision-before');
        });
    }
});

test('Models shows the editor status next to actions without replacing the source or adding a separator', async (t) => {
    const page = await open(t, 'models');
    const status = id => head(page.container, id).querySelector('[data-model-save-state]');
    let main = 'Not saved yet';
    const repaint = () => page.window.dispatchEvent({ type: 'ouro:model-draft-changed' });
    const meta = head(page.container, 'fallback/1').querySelector('.ui-row-meta');
    page.ctx.pageHandle = path => ({ saveStatus: () => path.endsWith('/main') ? main : 'Save not confirmed' });
    repaint();
    for (const id of ['main', 'fallback/1', 'consciousness']) {
        const note = status(id);
        assert.equal(note.closest('.ui-row-actions')?.closest('[data-entry-id]'), head(page.container, id));
        assert.equal(note.textContent, id === 'main' ? main : 'Save not confirmed');
        assert.equal(note.dataset.tone, 'warn');
    }
    main = 'Saving…';
    repaint();
    assert.deepEqual([status('main').textContent, status('main').dataset.tone], [main, 'neutral']);
    assert.equal(status('fallback/1').dataset.tone, 'warn');
    assert.equal(head(page.container, 'fallback/1').querySelector('.ui-row-meta'), meta);
    main = '';
    repaint();
    assert.equal(status('main')?.textContent || '', '');
});

test('a fallback conflict on comparison or on POST refreshes the list without claiming the old order is current', async (t) => {
    const page = await open(t, 'models', { values: PAIR });
    const move = () => inside(head(page.container, 'fallback/1'), '[data-fallback-move="1"]');
    const result = () => page.container.querySelector('[data-entry-result]').textContent;
    const reads = page.server.reads;
    page.server.values.OUROBOROS_MODEL_FALLBACKS = 'openai::gpt-b, openai::gpt-a';
    await page.press(move());
    assert.deepEqual([page.server.posts.length, page.server.reads - reads], [0, 2]);
    assert.match(result(), /Check the fallback list/);
    assert.equal(inside(head(page.container, 'fallback/1'), '.ui-row-title').textContent, 'gpt-b');
    page.server.answers.push(() => response({ saved: false, code: 'settings_changed_elsewhere', error: 'changed' }, 409));
    await page.press(move());
    assert.equal(page.server.posts.length, 1);
    assert.match(result(), /Check the fallback list/);
});

test('leaving Models during a fallback comparison keeps the press but drops the display refresh', async (t) => {
    const page = await open(t, 'models', { values: PAIR });
    const gate = holdNext(page), reads = page.server.reads;
    const moving = page.press(inside(head(page.container, 'fallback/1'), '[data-fallback-move="1"]'));
    await settle();
    assert.equal(page.server.posts.length, 0);
    page.handle.unmount();
    gate.resolve();
    await moving;
    await settle();
    assert.deepEqual([page.server.posts.length, page.server.reads - reads], [1, 1]);
    assert.equal(page.server.values.OUROBOROS_MODEL_FALLBACKS, 'openai::gpt-b, openai::gpt-a');
});

test('an explicit fallback Move after a lost reply compares the list before sending the same guarded choice', async (t) => {
    const page = await open(t, 'models', { values: { OUROBOROS_MODEL_FALLBACKS: 'openai::one, openai::two, openai::three' } });
    const move = (n) => inside(head(page.container, `fallback/${n}`), '[data-fallback-move="1"]');
    page.server.answers.push(() => response({ error: 'answer lost' }, 502));
    await page.press(move(1));
    assert.equal(page.server.posts.length, 1);
    assert.equal(page.server.values.OUROBOROS_MODEL_FALLBACKS, 'openai::one, openai::two, openai::three');
    await page.press(move(1));
    assert.equal(page.server.posts.length, 2);
    assert.equal(page.server.values.OUROBOROS_MODEL_FALLBACKS, 'openai::two, openai::one, openai::three');
    assert.equal(page.server.posts[1].precondition.OUROBOROS_MODEL_FALLBACKS, 'OUROBOROS_MODEL_FALLBACKS@0');
});

test('a compound model and window receipt draws on Models before reread; reversing the choice is another save', async (t) => {
    const key = 'OUROBOROS_MODEL_VISION';
    const page = await mainPage(t, { [key]: 'openai::vision-before' }, { path: 'models/role/vision' });
    const container = new NodeStub();
    page.document.body.appendChild(container);
    const models = settingsPageFor('models').mount(container, { path: 'models', ctx: page.ctx });
    t.after(() => models.unmount());
    await settle();
    const host = page.routes.get('/api/owner/safety-model');
    let back;
    page.routes.set('/api/owner/safety-model', async (url, init) => {
        const receipt = await host(url, init);
        if (page.server.checker.length === 1) back = failReads(page);
        return receipt;
    });
    await page.type('vision-after');
    await typeWindow(page, '64000');
    await page.save();
    assert.match(page.result(), /^Saved/);
    assert.equal(page.container.querySelector('[data-editor-save]').disabled, false);
    assert.match(inside(container.querySelector('[data-setting-row="models:vision"]'), '[data-row-value]').textContent, /vision-after/);
    assert.equal(settingsReadSnapshot()[key], 'openai::vision-before');
    assert.deepEqual(settingsSnapshot()[MODEL_CONTEXT_KEY], { ...VALUES[MODEL_CONTEXT_KEY], vision: 64000 });
    const input = page.container.querySelector('[data-model-role-model]');
    input.disabled = true; input.value = 'vision-before'; await input.fire('input', { target: input });
    await typeWindow(page, '');
    back();
    await page.save();
    assert.deepEqual(page.server.checker.map(({ settings }) => settings), [
        { [key]: 'openai::vision-after', [MODEL_CONTEXT_KEY]: { vision: 64000 } },
        { [key]: 'openai::vision-before', [MODEL_CONTEXT_KEY]: { vision: 0 } },
    ]);
});

test('a Vision option applies on a compatible comparison model without projecting it onto the old model', async t => {
    const role = 'OUROBOROS_MODEL_VISION', tiers = MODEL_PROCESSING_PREFERENCES_KEY, path = 'models/role/vision';
    const page = await mainPage(t, { [role]: 'openai::vision-before', [tiers]: { vision: 'standard' } }, { path });
    await pickTier(page, 'fast');
    page.elsewhere(role, 'openai::vision-after');  // the comparison GET is the first to see it
    const endpoint = '/api/owner/safety-model', write = page.routes.get(endpoint);
    let restore;
    page.routes.set(endpoint, async (url, init) => {
        const receipt = await write(url, init);
        restore = failReads(page);
        return receipt;
    });
    await page.save();
    assert.deepEqual(page.server.checker.map(post => [post.settings, post.precondition[role]]),
        [[{ [tiers]: { vision: 'fast' } }, `${role}@1`]]);
    assert.equal(page.server.values[role], 'openai::vision-after');
    assert.deepEqual([settingsSnapshot()[role], settingsSnapshot()[tiers].vision, modelNeedsRead(path)],
        ['openai::vision-before', 'standard', true]);
    assert.equal(page.container.querySelector('[data-models-reading]').querySelector('button').hidden, false);
    restore(); await readSettings();
    assert.deepEqual([settingsSnapshot()[role], settingsSnapshot()[tiers].vision, modelNeedsRead(path)],
        ['openai::vision-after', 'fast', false]);
});

test('a compound Vision receipt does not publish a route paired with a stale map after Back', async (t) => {
    const key = 'OUROBOROS_MODEL_VISION';
    const page = await mainPage(t, { [key]: 'openai::vision-before' }, { path: 'models/role/vision' });
    let back = false;
    page.ctx.onScreen = path => path !== 'models' || back;
    const list = new NodeStub();
    page.document.body.appendChild(list);
    const models = settingsPageFor('models').mount(list, { path: 'models', ctx: page.ctx });
    t.after(() => models.unmount());
    page.elsewhere(MODEL_CONTEXT_KEY, { ...VALUES[MODEL_CONTEXT_KEY], light: 80000 });
    const path = '/api/owner/safety-model', locked = page.routes.get(path);
    let restore;
    page.routes.set(path, async (url, init) => {
        const receipt = await locked(url, init);
        if (page.server.checker.length === 1) restore = failReads(page);
        return receipt;
    });
    await page.type('vision-after');
    await typeWindow(page, '48000');
    await page.save();
    assert.equal(settingsReadSnapshot()[key], 'openai::vision-before', 'the receipt is not a full read');
    assert.equal(settingsSnapshot()[key], 'openai::vision-before');
    assert.deepEqual(settingsSnapshot()[MODEL_CONTEXT_KEY], VALUES[MODEL_CONTEXT_KEY], 'no inferred map was mixed with a different token');
    assert.equal(page.server.values[key], 'openai::vision-after');
    assert.match(page.result(), /^Saved/);
    back = true;
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });
    await settle();
    assert.match(inside(list.querySelector('[data-setting-row="models:vision"]'), '[data-row-value]').textContent, /vision-before/);
    assert.match(list.querySelector('[data-models-reading]').textContent, /Could not be read/);
    restore();
    await page.type('vision-before');
    await page.save();
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [key]: 'openai::vision-before' }]);
    assert.equal(page.server.values[key], 'openai::vision-before');
    assert.equal(page.server.values[MODEL_CONTEXT_KEY].vision, 48000);
});

test('a late Vision receipt leaves a different model and a Light option already read in place', async (t) => {
    const key = 'OUROBOROS_MODEL_VISION', endpoint = '/api/owner/safety-model';
    const page = await mainPage(t, { [key]: 'openai::vision-before' }, { path: 'models/role/vision' });
    const write = page.routes.get(endpoint), held = deferred();
    page.routes.set(endpoint, async (url, init) => {
        const receipt = await write(url, init);
        await held.promise;
        return receipt;
    });
    await page.type('vision-after');
    await typeWindow(page, '48000');
    await page.save();
    assert.equal(page.server.values[key], 'openai::vision-after');
    page.elsewhere(key, 'openai::vision-later');
    page.elsewhere(MODEL_CONTEXT_KEY, { ...page.server.values[MODEL_CONTEXT_KEY], light: 80000 });
    await readSettings();
    const restore = failReads(page);
    page.ctx.onScreen = () => false;
    held.resolve();
    await settle();
    assert.match(page.result(), /^Saved/);
    assert.equal(settingsSnapshot()[key], 'openai::vision-later');
    assert.equal(settingsSnapshot()[MODEL_CONTEXT_KEY].light, 80000);
    const input = page.container.querySelector('[data-model-role-model]');
    assert.equal(input.value ?? input.getAttribute('value'), 'vision-later');
    const wording = 'Saved. Settings now show a different choice. Check it in Settings.';
    assert.equal(page.result(), wording);
    assert.deepEqual(page.toasts(), [`Vision model: ${wording}`]);
    restore();
});

test('Models names the Main draft beside Not chosen yet without changing the read connection choice', async (t) => {
    const page = await mainPage(t, { OUROBOROS_MODEL: 'openai::before',
        OUROBOROS_CONNECTIONS: [{ kind: 'openai', name: 'work', api_key: 'sk-w' }, { kind: 'openai', name: 'home', api_key: 'sk-h' }] },
        { meta: { main_connection_choice: ['openai@work', 'openai@home'] } });
    const container = new NodeStub();
    page.document.body.appendChild(container);
    page.ctx.pageHandle = (path) => path === 'models/role/main' ? page.handle : null;
    const models = settingsPageFor('models').mount(container, { path: 'models', ctx: page.ctx });
    t.after(() => models.unmount());
    await settle();
    await page.type('openai@work::after');
    const row = head(container, 'main');
    assert.equal(inside(row, '.models-main-name').textContent, 'Not chosen yet');
    assert.match(inside(row, '[data-model-save-state]').textContent, /Not saved yet/);
    assert.equal(settingsReadSnapshot().OUROBOROS_MODEL, 'openai::before');
    assert.equal(page.server.wire.length, 0);
});

test('a refused Save stays visible after leaving a model editor and does not replace its saved route', async (t) => {
    const key = 'OUROBOROS_MODEL_CONSCIOUSNESS', path = 'models/role/consciousness';
    const page = await mainPage(t, { [key]: 'openai::wake-before' }, { path });
    await page.type('wake-draft');
    assert.match(page.result(), /^Not saved yet.*Save/);
    const reply = holdNext(page, 'POST');
    page.server.answers.push(() => response({ saved: false, error: 'Choose a different model.' }, 400));
    await page.save();
    page.ctx.onScreen = () => false;  // beneath another level or left for chat
    reply.resolve();
    await settle();
    assert.deepEqual(page.toasts(), ['Consciousness: Not saved. Choose a different model.']);
    assert.deepEqual([page.handle.saveStatus(), page.handle.unsaved(), settingsReadSnapshot()[key], page.server.posts.length],
        ['Not saved yet', true, 'openai::wake-before', 1]);
});

test('three fallback editors get their own writes while the first receipt is still out', async (t) => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', endpoint = '/api/settings';
    const page = await mainPage(t, { [chain]: 'openai::gpt-a, openai::gpt-b, openai::gpt-c' }, { path: 'models/role/fallback/1' });
    const reply = deferred(), route = page.routes.get(endpoint);
    t.after(() => reply.resolve());
    page.routes.set(endpoint, async (url, init = {}) => {
        const answer = await route(url, init);
        if (init.method === 'POST' && page.server.posts.length === 1) await reply.promise;
        return answer;
    });
    const setModel = async (container, text) => {
        const input = container.querySelector('[data-model-role-model]');
        input.disabled = true;  // the DOM fixture has no popup geometry
        input.value = text;
        await input.fire('input', { target: input });
        await container.fire('click', { target: container.querySelector('[data-editor-save]') });
        await settle();
    };
    const mount = async (position) => {
        const path = `models/role/fallback/${position}`, container = new NodeStub();
        page.document.body.appendChild(container);
        const handle = await settingsPageFor(path).mount(container, { path, ctx: page.ctx });
        t.after(() => handle.unmount());
        await settle();
        return { container, handle };
    };
    await setModel(page.container, 'gpt-a-new');
    assert.equal(page.server.values[chain], 'openai::gpt-a-new, openai::gpt-b, openai::gpt-c');
    assert.equal(page.handle.unsaved(), true, 'the first request landed but its receipt has not arrived');
    const second = await mount(2);
    await setModel(second.container, 'gpt-b-new');
    const third = await mount(3);
    await setModel(third.container, 'gpt-c-new');
    reply.resolve();
    await settle();
    assert.deepEqual(page.server.posts.map(post => [post.settings[chain], post.precondition[chain]]), [
        ['openai::gpt-a-new, openai::gpt-b, openai::gpt-c', `${chain}@0`],
        ['openai::gpt-a-new, openai::gpt-b-new, openai::gpt-c', `${chain}@1`],
        ['openai::gpt-a-new, openai::gpt-b-new, openai::gpt-c-new', `${chain}@2`],
    ]);
    for (const editor of [page, second, third]) {
        assert.equal(editor.handle.unsaved(), false);
        assert.match(editor.container.querySelector('[data-editor-result]').textContent, /^Saved/);
    }
});

// Reads of the settings document fail until the returned `back()`; writes still answer.
function failReads(page) {
    const route = page.routes.get('/api/settings');
    page.routes.set('/api/settings', async (url, init = {}) => (init.method ? route(url, init) : response({ error: 'offline' }, 500)));
    return () => page.routes.set('/api/settings', route);
}

test('a role\'s Discard draws the role as last read at once: a Save before its reread answers sends nothing, typing after it outlives that reread unsaved, and a failed reread says so (#3345)', async (t) => {
    const page = await mainPage(t);
    const node = (selector) => page.container.querySelector(selector);
    const type = async (text) => { const field = node('[data-model-role-model]'); field.disabled = true; field.value = text; await field.fire('input', { target: field }); await settle(); };
    const facts = () => { const field = node('[data-model-role-model]'); return [field.value ?? field.getAttribute('value'), node('[data-editor-discard]').hasAttribute('hidden'), page.handle.unsaved()]; };
    const sent = () => [...page.server.checker, ...page.server.posts];
    await type('gpt-discarded');
    const reread = holdRead(page);
    await page.press(node('[data-editor-discard]'));
    assert.deepEqual(facts(), ['gpt-main', true, false], 'the stored model, before the reread answers');
    await page.save();
    assert.deepEqual([sent(), page.result()], [[], 'Nothing to save.'], 'nothing discarded is written');
    await type('gpt-after');
    reread.resolve();
    await settle();
    assert.deepEqual([...facts(), sent()], ['gpt-after', false, true, []], 'the late reread keeps the typing since: unsaved, unsent');
    const back = failReads(page);
    await page.press(node('[data-editor-discard]'));
    back();
    assert.deepEqual(facts(), ['gpt-main', true, false]);
    assert.match(page.result(), /^Discarded\. Settings could not be read again: this shows them as last read\.$/);
    await page.save();
    assert.deepEqual(sent(), [], 'still nothing to write');
});

test('a role\'s Discard draws it anew: a window typed on another source, held there by a route spelled back as read, does not return with that source (#3345)', async (t) => {
    const page = await mainPage(t);
    const node = (selector) => page.container.querySelector(selector);
    const type = async (text) => { const field = node('[data-model-role-model]'); field.disabled = true; field.value = text; await field.fire('input', { target: field }); await settle(); };
    const there = 'claudexor@vps::codex=gpt-main';  // another computer's engine: the row leaves Main's account and window behind
    await type(there);
    await typeWindow(page, '64000');
    await type('claudexor::codex=gpt-main');  // the route as read: the row is Main's again, its 64000 held for `there`
    assert.equal(node('[data-model-role-context]').value, '');
    await page.press(node('[data-editor-discard]'));
    await type(there);
    assert.deepEqual([node('[data-model-role-context]').value, page.server.posts, page.server.checker], ['', [], []],
        'the discarded window is not found again on its source');
});

test('a fallback window saved alone stands in the document as the map it is: typed over and discarded while reads fail, the page shows the size that landed', async (t) => {
    const key = MODEL_CONTEXT_KEY, chain = 'OUROBOROS_MODEL_FALLBACKS';
    const initial = { main: 96000, ...PAIR[key] };
    for (const newerRead of [false, true]) {
        const page = await mainPage(t, { ...PAIR, [key]: initial }, { path: 'models/role/fallback/2' });
        const answer = deferred(), endpoint = page.routes.get('/api/settings');
        t.after(answer.resolve);
        page.routes.set('/api/settings', async (url, init) => {
            const reply = await endpoint(url, init);
            if (init?.method === 'POST') await answer.promise;
            return reply;
        });
        await typeWindow(page, '64000');
        await page.save();
        const installed = { ...initial, fallback: [0, 64000] };
        assert.deepEqual([page.server.values[key], page.server.checker, page.server.posts.map((post) => post.settings)],
            [installed, [], [{ [key]: { fallback: [0, 64000] } }]], 'only the edited fallback map entry is posted');
        assert.equal(page.server.wire[0].role_options, 'fallback');
        assert.deepEqual(page.server.posts[0].precondition, Object.fromEntries(FALLBACK_KEYS.map(name => [name, `${name}@0`])));
        const rival = { ...installed, fallback: [0, 48000] };
        if (newerRead) {
            page.elsewhere(chain, 'openai::gpt-a, openai::gpt-rival');
            page.elsewhere(key, rival);
            await readSettings();
        }
        const back = failReads(page);
        answer.resolve();
        await settle();
        assert.deepEqual(settingsReadSnapshot()[key], newerRead ? rival : initial, 'a receipt is not an accepted GET');
        assert.deepEqual(settingsSnapshot()[key], newerRead ? rival : installed, 'the map that landed, unless a different read is already accepted');
        await typeWindow(page, '32000');
        await page.press(page.container.querySelector('[data-editor-discard]'));
        back();
        const field = page.container.querySelector('[data-model-role-context]');
        assert.equal(field.value ?? field.getAttribute('value'), newerRead ? '48000' : '64000',
            'Discard shows the confirmed window, never discarded typing or a stale receipt');
        assert.equal(page.server.posts.length, 1);
    }
});

test('a role\'s typing after its Save confirms is said unsaved; a draft refused for a change elsewhere stays unsaved while its reread fails or is overtaken (#3345)', async (t) => {
    const page = await mainPage(t, PAIR, { path: 'models/role/fallback/2' });
    await page.type('gpt-c');
    const write = holdNext(page, 'POST');
    await page.save();  // its write is out
    const reread = holdRead(page);
    write.resolve();
    await settle();  // written; its reread is out
    await typeWindow(page, '64000');
    reread.resolve();
    await settle();
    assert.equal(page.server.posts.length, 1);
    assert.notDeepEqual(page.server.values[MODEL_CONTEXT_KEY].fallback, [0, 64000], 'the window typed since is not sent');
    assert.match(page.result(), /^Not saved yet.*Save/);
    assert.deepEqual([page.container.querySelector('[data-model-role-context]').value, page.handle.unsaved(),
        page.container.querySelector('[data-editor-discard]').hasAttribute('hidden')], ['64000', true, false]);
    for (const reread of ['fails', 'is overtaken']) {  // the direct POST refuses before writing; the comparison explains the changed tier
        const main = await mainPage(t);
        await main.type('gpt-next');
        main.elsewhere(MODEL_PROCESSING_PREFERENCES_KEY, { consciousness: 'economy', main: 'ultrafast' });
        const reads = gatedReads(main.routes);
        await main.save();
        await reads.answer(0);
        const neighbour = reread === 'fails' ? null : readSettings();  // another page's read, out after the read that follows the refusal
        await settle();
        assert.equal(reads.count(), reread === 'fails' ? 2 : 3);
        await reads.answer(1, reread !== 'fails');  // that read fails, or answers 200 unaccepted
        assert.deepEqual([main.server.posts.length, main.server.checker.length, main.server.values.OUROBOROS_MODEL], [0, 1, VALUES.OUROBOROS_MODEL], reread);
        assert.match(main.result(), /^Not saved\. Main's processing is Ultrafast now/);
        assert.deepEqual([main.container.querySelector('[data-model-role-model]').value, main.handle.unsaved(),
            main.container.querySelector('[data-editor-discard]').hasAttribute('hidden')], ['gpt-next', true, false], 'the draft stays, never called saved or current');
        if (neighbour) { await reads.answer(2); await neighbour; }
    }
});

test('every single-role editor keeps a refused draft even without further typing; retry cannot overwrite the other tab', async (t) => {
    for (const [slot, key, endpoint] of [
        ['main', 'OUROBOROS_MODEL', '/api/owner/safety-model'],
        ['light', 'OUROBOROS_MODEL_LIGHT', '/api/owner/safety-model'],
        ['safety', 'OUROBOROS_MODEL_SAFETY', '/api/owner/safety-model'],
        ['vision', 'OUROBOROS_MODEL_VISION', '/api/settings'],
        ['consciousness', 'OUROBOROS_MODEL_CONSCIOUSNESS', '/api/settings'],
    ]) {
        const page = await mainPage(t, { [key]: 'openai::gpt-old' }, { path: `models/role/${slot}` });
        const model = page.container.querySelector('[data-model-role-model]');
        await page.type('gpt-mine');
        const write = holdNext(page, 'POST', endpoint);
        await page.save();
        page.elsewhere(key, 'openai::gpt-theirs');
        write.resolve();
        await settle();
        assert.equal(page.container.querySelector('[data-model-role-model]'), model, slot);
        assert.deepEqual([model.value, page.handle.unsaved()], ['gpt-mine', true], slot);
        assert.match(page.result(), /^Not saved\..* changed on another device\./, slot);
        await page.save();
        assert.equal(page.server.posts.length + page.server.checker.length, 1, slot);
        assert.equal(page.server.values[key], 'openai::gpt-theirs', slot);
        await page.press(page.container.querySelector('[data-editor-discard]'));
        assert.equal(page.container.querySelector('[data-model-role-model]').getAttribute('value'), 'gpt-theirs', slot);
        assert.equal(page.handle.unsaved(), false, slot);
    }
});

test('a declined recipient confirmation keeps the form open with its draft and sends no confirmed write', async (t) => {
    const key = 'OUROBOROS_MODEL_VISION';
    const page = await mainPage(t, { [key]: 'openai::gpt-old' }, { path: 'models/role/vision' });
    page.ctx.ask = async () => false;
    page.server.answers.push(() => response({ saved: false, code: 'remote_recipient_unconfirmed', recipients: { fingerprint: 'preview' } }, 409));
    await page.type('gpt-draft');
    await page.save();
    assert.equal(page.container.querySelector('[data-model-role-model]').value, 'gpt-draft');
    assert.deepEqual([page.server.posts.length, page.server.values[key], page.handle.unsaved(), page.result()],
        [1, 'openai::gpt-old', true, 'Not saved. Confirmation was cancelled.']);
});

test('a Vision source and its new window land once, or neither lands when another save wins', async (t) => {
    const key = 'OUROBOROS_MODEL_VISION', endpoint = '/api/owner/safety-model';
    const old = 'openai::gpt-old', next = 'anthropic::claude-mine';
    for (const rival of ['', 'window before read', 'window in flight', 'source in flight']) {
        const page = await mainPage(t, { [key]: old, [MODEL_ACCOUNTS_KEY]: { main: 'studio-01' } }, { path: 'models/role/vision' });
        await page.type(next);
        await typeWindow(page, '32000');
        const otherWindows = { light: 48000, fallback: [0, 128000, 0] };
        page.elsewhere(MODEL_CONTEXT_KEY, { ...otherWindows, ...(rival === 'window before read' && { vision: 36000 }) });
        const write = holdNext(page, 'POST', endpoint);
        await page.save();
        assert.equal(page.server.values[key], old);
        if (rival === 'window in flight') page.elsewhere(MODEL_CONTEXT_KEY, { ...otherWindows, vision: 40000 });
        if (rival === 'source in flight') page.elsewhere(key, 'openai::gpt-theirs');
        write.resolve();
        await settle();
        assert.deepEqual(page.server.posts, [], 'there is no generic second write that can lose a race');
        if (rival === 'window before read') {
            assert.deepEqual(page.server.checker, []);
        } else {
            assert.equal(page.server.checker.length, 1);
            const [sent] = page.server.checker;
            assert.deepEqual(sent.settings, { [key]: next, [MODEL_CONTEXT_KEY]: { vision: 32000 } });
            assert.deepEqual(sent.precondition, { [key]: `${key}@0`, [MODEL_CONTEXT_KEY]: `${MODEL_CONTEXT_KEY}@1`,
                [MODEL_ACCOUNTS_KEY]: `${MODEL_ACCOUNTS_KEY}@0`, [MODEL_PROCESSING_PREFERENCES_KEY]: `${MODEL_PROCESSING_PREFERENCES_KEY}@0` });
        }
        assert.equal(page.server.values[key], rival === 'source in flight' ? 'openai::gpt-theirs' : rival ? old : next);
        assert.deepEqual(page.server.values[MODEL_CONTEXT_KEY], { ...otherWindows,
            ...(rival !== 'source in flight' && { vision: rival === 'window before read' ? 36000 : rival ? 40000 : 32000 }) });
        assert.equal(page.handle.unsaved(), Boolean(rival));
        assert.match(page.result(), rival ? /^Not saved/ : /^Saved/);
    }
});

test('a role\'s Discard says its reread failed only while the form is the one it drew: not over typing or a Save since, nor when a newer read was accepted, and no longer once one is (#3345)', async (t) => {
    for (const since of ['nothing', 'typing', 'a Save', 'a newer read']) {
        const page = await mainPage(t);
        const node = (selector) => page.container.querySelector(selector);
        const type = async (text) => { const field = node('[data-model-role-model]'); field.disabled = true; field.value = text; await field.fire('input', { target: field }); await settle(); };
        const shown = () => { const field = node('[data-model-role-model]'); return field.value ?? field.getAttribute('value'); };
        await type('gpt-discarded');
        const reads = gatedReads(page.routes);
        await page.press(node('[data-editor-discard]'));  // its reread, read 0, is out
        if (since === 'typing') await type('gpt-after');
        if (since === 'a Save') { await page.save(); await reads.answer(1, false); }  // the Save's own read fails, and it says so
        if (since === 'a newer read') {
            page.elsewhere('OUROBOROS_MODEL', 'claudexor::codex=gpt-newer');
            const neighbour = readSettings();
            await settle();
            await reads.answer(1);
            await neighbour;
        }
        const said = page.result();
        await reads.answer(0, false);
        assert.deepEqual([shown(), page.result()], { nothing: ['gpt-main', STALE_DISCARD.text], typing: ['gpt-after', 'Not saved yet. Use Save to apply your changes.'],
            'a Save': ['gpt-main', said], 'a newer read': ['gpt-newer', ''] }[since], since);
        if (since === 'a Save') assert.match(said, /^Not saved\./);
        if (since !== 'nothing') continue;
        page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/main' } });
        await settle();
        await reads.answer(1);
        assert.deepEqual([shown(), page.result()], ['gpt-main', ''], 'a read accepted since: no longer said');
    }
});

test('Web search\'s Discard shows the choice as last read at once: a Save before its reread answers sends nothing, typing after it outlives that reread, a failed reread says so; a refused draft whose reread fails stays unsaved (#3345)', async (t) => {
    const page = await open(t, 'models/role/websearch');
    const [model, discard] = ['#s-websearch-model', '[data-editor-discard]'].map((selector) => page.container.querySelector(selector));
    const result = () => page.container.querySelector('[data-editor-result]').textContent;
    const save = () => page.press(page.container.querySelector('[data-editor-save]'));
    const type = async (text) => { model.value = text; await model.fire('input', { target: model }); await settle(); };
    const facts = () => [model.value, discard.hidden, page.handle.unsaved()];
    await type('gpt-discarded');
    let reread = holdRead(page);
    await page.press(discard);
    assert.deepEqual(facts(), ['', true, false], 'the stored choice, before the reread answers');
    await save();
    assert.deepEqual([page.server.posts, result()], [[], 'Nothing to save.'], 'nothing discarded is written');
    await type('gpt-after');
    reread.resolve();
    await settle();
    assert.deepEqual([...facts(), page.server.posts], ['gpt-after', false, true, []], 'the late reread keeps the typing since: unsaved, unsent');
    let back = failReads(page);
    await page.press(discard);
    back();
    assert.deepEqual([...facts(), result()], ['', true, false, 'Discarded. Settings could not be read again: this shows them as last read.']);
    // Another device saves first, and every read after the refusal fails: the draft stays unsaved over the old document.
    await type('gpt-mine');
    page.server.answers.push(() => {
        page.server.values.OUROBOROS_WEBSEARCH_MODEL = 'gpt-theirs';
        page.server.tokens.OUROBOROS_WEBSEARCH_MODEL = (page.server.tokens.OUROBOROS_WEBSEARCH_MODEL || 0) + 1;
        back = failReads(page);
        return response({ saved: false, code: 'settings_changed_elsewhere', error: 'OUROBOROS_WEBSEARCH_MODEL changed' }, 409);
    });
    await save();
    back();
    assert.deepEqual([...facts(), result()], ['gpt-mine', false, true, 'Not saved. It changed on another device. Discard changes to see it.']);
    reread = holdRead(page);
    await page.press(discard);
    assert.equal(model.value, '', 'Discard shows the choice as last read at once');
    reread.resolve();
    await settle();
    assert.deepEqual([...facts(), result()], ['gpt-theirs', true, false, ''], 'its reread shows what is stored now');
});

test('Web search’s draft refused by a 409 stays unsaved while its background reread is overtaken (#3345)', async (t) => {
    const page = await open(t, 'models/role/websearch');
    const [model, discard] = ['#s-websearch-model', '[data-editor-discard]'].map((selector) => page.container.querySelector(selector));
    const result = () => page.container.querySelector('[data-editor-result]').textContent;
    model.value = 'gpt-mine';
    await model.fire('input', { target: model });
    await settle();
    page.server.answers.push(() => {
        page.server.values.OUROBOROS_WEBSEARCH_MODEL = 'gpt-theirs';
        page.server.tokens.OUROBOROS_WEBSEARCH_MODEL = (page.server.tokens.OUROBOROS_WEBSEARCH_MODEL || 0) + 1;
        return response({ saved: false, code: 'settings_changed_elsewhere', error: 'OUROBOROS_WEBSEARCH_MODEL changed' }, 409);
    });
    const reads = gatedReads(page.routes);
    const pressing = page.press(page.container.querySelector('[data-editor-save]'));
    await settle();
    await reads.answer(0);  // comparison GET; the write is refused, and one display reread starts
    assert.equal(reads.count(), 2, 'one background reread, not one for the writer and another for the form');
    const neighbour = readSettings();
    await settle();
    assert.equal(reads.count(), 3);
    await pressing;
    assert.deepEqual([model.value, discard.hidden, page.handle.unsaved(), result(), page.server.posts.length],
        ['gpt-mine', false, true, 'Not saved. It changed on another device. Discard changes to see it.', 1]);
    await reads.answer(1);  // overtaken: not accepted
    await reads.answer(2);  // a later read is accepted
    await neighbour;
    assert.deepEqual([model.value, page.handle.unsaved()], ['gpt-mine', true], 'the draft is never taken back by a read');
    await page.press(discard);
    assert.equal(model.value, 'gpt-theirs', 'Discard shows the document accepted since, at once');
    await reads.answer(3);
    assert.deepEqual([model.value, discard.hidden, page.handle.unsaved(), result()], ['gpt-theirs', true, false, '']);
});

test('Web search\'s typing after Save confirms, while the background read is out, stays and is said unsaved (#3345)', async (t) => {
    const page = await open(t, 'models/role/websearch');
    const [model, discard] = ['#s-websearch-model', '[data-editor-discard]'].map((selector) => page.container.querySelector(selector));
    const type = async (text) => { model.value = text; await model.fire('input', { target: model }); await settle(); };
    await type('gpt-search');
    const reads = gatedReads(page.routes);
    const pressing = page.press(page.container.querySelector('[data-editor-save]'));
    await settle();
    await reads.answer(0);  // the Save's own read: its write lands, and its final read is out
    assert.equal(reads.count(), 2);
    await type('gpt-search-2');
    await reads.answer(1);
    await pressing;
    assert.deepEqual([page.server.posts.map((post) => post.settings), model.value, page.handle.unsaved(), discard.hidden],
        [[{ OUROBOROS_WEBSEARCH_MODEL: 'gpt-search' }], 'gpt-search-2', true, false]);
    assert.match(page.container.querySelector('[data-editor-result]').textContent, /^Not saved yet.*Save/);
});

test('Web search\'s Discard says its reread failed only while the form is the one it drew, and no longer once a newer read is accepted (#3345)', async (t) => {
    for (const since of ['nothing', 'typing', 'a Save', 'a newer read']) {
        const page = await open(t, 'models/role/websearch');
        const [model, discard] = ['#s-websearch-model', '[data-editor-discard]'].map((selector) => page.container.querySelector(selector));
        const result = () => page.container.querySelector('[data-editor-result]').textContent;
        const type = async (text) => { model.value = text; await model.fire('input', { target: model }); await settle(); };
        await type('gpt-discarded');
        const reads = gatedReads(page.routes);
        await page.press(discard);  // its reread, read 0, is out
        if (since === 'typing') await type('gpt-after');
        if (since === 'a Save') {
            const pressing = page.press(page.container.querySelector('[data-editor-save]'));
            await settle();
            await reads.answer(1, false);  // the Save's own read fails, and it says so
            await pressing;
        }
        const acceptNewer = async () => {
            page.server.values.OUROBOROS_WEBSEARCH_MODEL = 'gpt-newer';
            page.server.tokens.OUROBOROS_WEBSEARCH_MODEL = 1;
            const neighbour = readSettings();
            await settle();
            await reads.answer(1);
            await neighbour;
        };
        if (since === 'a newer read') await acceptNewer();
        const said = result();
        await reads.answer(0, false);
        assert.deepEqual([model.value, page.handle.unsaved(), result()], { nothing: ['', false, STALE_DISCARD.text], typing: ['gpt-after', true, 'Not saved yet. Use Save to apply your changes.'],
            'a Save': ['', false, said], 'a newer read': ['gpt-newer', false, ''] }[since], since);
        if (since === 'a Save') assert.match(said, /^Not saved\./);
        if (since !== 'nothing') continue;
        await acceptNewer();
        assert.deepEqual([model.value, result()], ['gpt-newer', ''], 'a read accepted since: shown, and no longer said');
    }
});

test('Web search\'s routes read again in the same words keep their Details and its opening; new words keep it open (#3345)', async (t) => {
    const page = await open(t, 'models/role/websearch');
    const preview = page.container.querySelector('[data-websearch-preview]');
    let legs = [{ source: 'ddgs' }];
    page.routes.set('/api/settings?websearch_preview=1', async () => response({ legs }));
    const shown = async () => { page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/websearch' } }); await settle(); };
    await shown();
    const details = preview.querySelector('details');
    assert.ok(details, 'the routes say their Details');
    details.open = true;  // the owner opened it
    await shown();
    assert.equal(preview.querySelector('details'), details, 'the same words keep their node, open');
    legs = [{ source: 'ddgs' }, { source: 'openrouter', model: 'gpt-search' }];
    await shown();
    assert.notEqual(preview.querySelector('details'), details);
    assert.equal(preview.querySelector('details').hasAttribute('open'), true, 'new words, still open');
});

test('a fallback Save is one write: refused, nothing of it lands and the typing stays; Save again sends it whole, or is refused for a list moved since (#3345)', async (t) => {
    const both = ['OUROBOROS_MODEL_FALLBACKS', MODEL_CONTEXT_KEY].sort();
    for (const moved of [false, true]) {
        const page = await mainPage(t, PAIR, { path: 'models/role/fallback/2' });
        await page.type('gpt-c');
        await typeWindow(page, '64000');
        page.server.answers.push(() => response({ saved: false, code: 'settings_changed_elsewhere', error: 'OUROBOROS_MODEL_FALLBACKS changed' }, 409));
        await page.save();
        assert.deepEqual(page.server.posts.map((post) => Object.keys(post.settings).sort()), [both], 'the model and its window in one write');
        assert.deepEqual([page.server.checker, page.server.values.OUROBOROS_MODEL_FALLBACKS, page.server.values[MODEL_CONTEXT_KEY]],
            [[], PAIR.OUROBOROS_MODEL_FALLBACKS, PAIR[MODEL_CONTEXT_KEY]], 'nothing of it landed');
        assert.match(page.result(), /^Not saved\. The fallbacks changed on another device\. Discard changes to see them\./);
        assert.deepEqual(['[data-model-role-model]', '[data-model-role-context]'].map((selector) => page.container.querySelector(selector).value), ['gpt-c', '64000'], 'the typing stays');
        assert.equal(page.container.querySelector('[data-editor-discard]').hasAttribute('hidden'), false);
        assert.equal(page.handle.unsaved(), true);
        if (moved) page.elsewhere('OUROBOROS_MODEL_FALLBACKS', 'openai::gpt-x, openai::gpt-b');
        await page.save();
        assert.equal(page.server.checker.length, 0);
        if (moved) {
            assert.equal(page.server.posts.length, 1, 'never put on the entry now there');
            assert.match(page.result(), /^Not saved\. The fallbacks changed on another device\. Discard changes to see them\./);
            assert.equal(page.handle.unsaved(), true);
            continue;
        }
        assert.deepEqual(page.server.posts.slice(1).map((post) => Object.keys(post.settings).sort()), [both], 'sent whole again');
        assert.match(page.server.values.OUROBOROS_MODEL_FALLBACKS, /^openai::gpt-a, \S*gpt-c$/);
        assert.deepEqual(page.server.values[MODEL_CONTEXT_KEY], { fallback: [0, 64000] });
        assert.match(page.result(), /^Saved/);
        assert.equal(page.handle.unsaved(), false);
    }
});

test('typing done while a role\'s Save is out stays over what that Save landed, said unsaved; the next Save sends only that typing (#3345)', async (t) => {
    for (const pressed of ['a new model', 'nothing new']) {
        const page = await mainPage(t, PAIR, { path: 'models/role/fallback/2' });
        if (pressed === 'a new model') await page.type('gpt-c');
        const held = holdRead(page);
        await page.save();  // pressed: its fresh read is out
        await typeWindow(page, '64000');
        held.resolve();
        await settle();
        const list = page.server.values.OUROBOROS_MODEL_FALLBACKS;
        assert.equal(/gpt-c$/.test(list), pressed === 'a new model', 'the form as pressed is what is sent');
        assert.deepEqual(page.server.values[MODEL_CONTEXT_KEY], PAIR[MODEL_CONTEXT_KEY], 'not the typing done since');
        assert.equal(page.container.querySelector('[data-model-role-context]').value, '64000', 'that typing stays');
        assert.match(page.result(), /\. Changes made since are not saved yet\.$/, pressed);
        assert.equal(page.container.querySelector('[data-editor-discard]').hasAttribute('hidden'), false);
        const posts = page.server.posts.length;
        await page.save();
        assert.deepEqual(page.server.posts.slice(posts).map((post) => post.settings), [{ [MODEL_CONTEXT_KEY]: { fallback: [0, 64000] } }], `${pressed}: what landed is not sent again`);
        assert.equal(page.server.checker.length, 0, 'a fallback\'s window is the fallbacks\' own write');
        assert.equal(page.server.values.OUROBOROS_MODEL_FALLBACKS, list);
        assert.equal(page.handle.unsaved(), false);
    }
});

test('typing done while a role\'s Save is refused for another device\'s change stays, and its words never call it the current value (#3345)', async (t) => {
    const page = await mainPage(t);
    await page.type('gpt-next');
    const held = holdRead(page), checker = page.routes.get('/api/owner/safety-model');
    page.routes.set('/api/owner/safety-model', async (url, init) => {  // another device saves Main first, under this write's read
        page.routes.set('/api/owner/safety-model', checker);
        page.elsewhere('OUROBOROS_MODEL', 'claudexor::codex=gpt-theirs');
        return checker(url, init);
    });
    await page.save();
    await typeWindow(page, '64000');
    held.resolve();
    await settle();
    assert.equal(page.server.values.OUROBOROS_MODEL, 'claudexor::codex=gpt-theirs', 'nothing of this page landed');
    assert.deepEqual(['[data-model-role-model]', '[data-model-role-context]'].map((selector) => page.container.querySelector(selector).value), ['gpt-next', '64000'], 'the typing stays');
    assert.match(page.result(), /^Not saved\..* changed on another device\./);
    assert.equal(page.handle.unsaved(), true);
    await page.save();
    assert.equal(page.server.checker.length, 1, 'a new press cannot rebase either field over the other model');
});

test('a role\'s Save drawn anew by a read while it is out is held until it answers; pressed as read, it writes nothing over that read\'s change (#3345)', async (t) => {
    const page = await mainPage(t);
    const read = holdNext(page);
    await page.save();  // pressed as read: its fresh read is out
    page.elsewhere('OUROBOROS_MODEL', 'claudexor::codex=gpt-theirs');
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/main' } });
    await settle();
    const save = page.container.querySelector('[data-editor-save]');
    assert.equal(page.container.querySelector('[data-model-role-model]').getAttribute('value'), 'gpt-theirs', 'the untouched form is drawn anew');
    assert.deepEqual([save.disabled, save.getAttribute('aria-busy')], [true, 'true'], 'and its new Save is held');
    read.resolve();
    await settle();
    assert.deepEqual([page.server.posts, page.server.checker, page.server.values.OUROBOROS_MODEL, page.result()], [[], [], 'claudexor::codex=gpt-theirs', 'Nothing to save.']);
    const answered = page.container.querySelector('[data-editor-save]');
    assert.deepEqual([answered.disabled, answered.hasAttribute('aria-busy')], [false, false]);
});

test('while a role\'s Save is out with its write, Save and Discard wait for it: the typing stays, one write is sent, and another page saves meanwhile (#3345)', async (t) => {
    const page = await mainPage(t);
    const node = (selector) => page.container.querySelector(selector);
    const held = () => [node('[data-editor-save]').disabled, node('[data-editor-save]').getAttribute('aria-busy'), node('[data-editor-discard]').disabled];
    await page.type('gpt-next');
    const write = holdNext(page, 'POST', '/api/owner/safety-model');
    await page.save();  // its write is out
    assert.deepEqual(held(), [true, 'true', true]);
    await typeWindow(page, '64000');
    await page.press(node('[data-editor-discard]'));
    await page.press(node('[data-editor-save]'));
    assert.equal(node('[data-model-role-context]').value, '64000', 'a Discard pressed meanwhile reads nothing over the typing');
    // A Source chosen meanwhile draws the form anew: its Save is drawn held, its Discard offered.
    const source = node('[data-model-role-source]');
    source.value = 'api:openai';
    await source.fire('change', { target: source });
    await settle();
    assert.deepEqual([...held(), node('[data-editor-discard]').hasAttribute('hidden')], [true, 'true', true, false]);
    // Another page is not held by it.
    const other = new NodeStub();
    const search = await settingsPageFor('models/role/websearch').mount(other, { path: 'models/role/websearch', row: '', ctx: page.ctx });
    t.after(() => search.unmount());
    await settle();
    const field = other.querySelector('#s-websearch-model');
    field.value = 'gpt-search';
    await field.fire('input', { target: field });
    await other.fire('click', { target: other.querySelector('[data-editor-save]') });
    assert.equal(page.server.values.OUROBOROS_WEBSEARCH_MODEL, 'gpt-search', 'Web search saves while this Save is out');
    write.resolve();
    await settle();
    assert.deepEqual(page.server.checker.map((post) => post.settings), [{ OUROBOROS_MODEL: 'claudexor::codex=gpt-next' }], 'one write: the form as pressed');
    assert.deepEqual(page.server.values[MODEL_CONTEXT_KEY], VALUES[MODEL_CONTEXT_KEY], 'not the window typed since');
    assert.match(page.result(), /\. Changes made since are not saved yet\.$/);
    assert.deepEqual([...held(), node('[data-editor-discard]').hasAttribute('hidden'), page.handle.unsaved()], [false, null, false, false, true]);
});

test('a role\'s page ends on the document the reader accepted when its own read answers late with an older one (#3345)', async (t) => {
    const page = await mainPage(t);
    const reads = gatedReads(page.routes);
    page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/main' } });  // the page's own read, out first
    await settle();
    page.elsewhere('OUROBOROS_MODEL', 'claudexor::codex=gpt-newer');
    const neighbour = readSettings();  // made elsewhere after it, and answered first
    await settle();
    await reads.answer(1);
    await neighbour;
    page.server.values.OUROBOROS_MODEL = 'claudexor::codex=gpt-older';  // what the page's own read answers with, late
    await reads.answer(0);
    assert.equal(page.container.querySelector('[data-model-role-model]').getAttribute('value'), 'gpt-newer');
});

test('an MCP no-send, a failed Test and a listing error keep their path, host and OpenSSL words under Details, never for translation, on the server page and the list, through a redraw', async (t) => {
    const { EXCLUDE_SELECTOR, SKIP_ROOTS } = await import('../modules/i18n.js');
    const PRIVATE = ['/Users/synthetic-owner/bank-root.pem', 'broker.synthetic.test', 'unable to get local issuer'];
    // Every text the overlay would walk (and report as a miss for the translation model) holds none of them.
    const exposed = (root) => {
        const found = [];
        const walk = (node) => {
            if (typeof node?.closest !== 'function') return;
            if (PRIVATE.some((value) => String(node._text || '').includes(value)) && !node.closest(EXCLUDE_SELECTOR) && !node.closest(SKIP_ROOTS)) found.push(node._text);
            node.children.forEach(walk);
        };
        walk(root);
        return found;
    };
    const words = 'Sign-in stopped before anything changed at the provider: the certificate presented for the provider comes from an authority this computer doesn’t trust. If you trust that authority, add its certificate under Extra certificate bundle in Settings → Host computer → Advanced, then try again.';
    const detail = 'connecting to broker.synthetic.test: certificate verify failed: unable to get local issuer certificate';
    const unusable = 'OUROBOROS_EXTRA_CA_BUNDLE is not readable: /Users/synthetic-owner/bank-root.pem ([Errno 2] No such file or directory)';
    const path = 'tools/slack';
    const page = await open(t, path, { onScreen: (candidate) => candidate === path });
    page.routes.set('/api/mcp/sign-in', async () => response({ ok: false, server: 'slack', code: 'MCP_UNAVAILABLE', reason: 'not_sent', error: words, detail }));
    page.routes.set('/api/mcp/test', async () => response({ ok: false, error: unusable }));
    const message = () => page.container.querySelector('[data-mcp-message]');
    const raw = (node) => node.querySelector('.ui-result-details')?.textContent;

    const card = page.container.querySelector('[data-mcp-card]');
    const begin = card.querySelectorAll('[data-mcp-sign-in-action]').find((node) => node.dataset.mcpSignInAction === 'begin');
    await card.querySelector('[data-mcp-sign-in]').fire('click', { target: begin });
    await settle();
    assert.deepEqual([message()._text, message().dataset.tone, raw(message())], [words, 'warn', detail]);
    assert.deepEqual(exposed(page.container), []);

    const transport = page.container.querySelector('[data-mcp-field="transport"]');
    transport.value = 'sse';
    await transport.fire('input');  // the form is drawn again
    await settle();
    assert.ok(page.container.querySelector('[data-mcp-card]') !== card, 'a real redraw');
    assert.deepEqual([message()._text, raw(message())], [words, detail], 'the redraw keeps the words and their Details');
    assert.deepEqual(exposed(page.container), []);

    await page.container.querySelector('[data-mcp-test]').fire('click');
    await settle();
    assert.deepEqual([message()._text, message().dataset.tone, raw(message())], ['Test failed.', 'danger', unusable]);
    assert.deepEqual(exposed(page.container), []);

    page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, servers: [{ id: 'slack', enabled: true, tool_count: 0,
        listed_at: '', last_error: unusable, latest_attempt: { ok: false, at: '2026-11-26T00:00:00Z', error: unusable },
        sign_in: { state: 'not_signed_in', reason: 'expired' } }] }));
    await refreshStatus();
    const facts = page.container.querySelector('[data-mcp-facts]');
    const listingDetails = facts.querySelector('details');
    assert.ok(listingDetails.classList.contains('ui-disclosure'));
    assert.equal(listingDetails.querySelector('summary')._text, 'Details');
    assert.equal(listingDetails.querySelector('pre[data-i18n-skip]')._text, unusable, 'the listing error remains literal under Details');
    assert.ok(!listingDetails.hasAttribute('open'), 'the diagnosis starts collapsed');
    assert.deepEqual(exposed(page.container), []);

    const list = new NodeStub();
    const handle = settingsPageFor('tools').mount(list, { path: 'tools', ctx: page.ctx });
    t.after(() => handle.unmount());
    await settle();
    await list.fire('click', { target: head(list, 'slack').querySelector('[data-entry-sign-in]') });
    await settle();
    const result = list.querySelector('[data-entry-result]');
    assert.deepEqual([result._text, raw(result)], [words, detail]);
    assert.deepEqual(exposed(list), []);
    await refreshStatus();  // the list paints its heads again
    assert.deepEqual(exposed(list), []);
    assert.ok(!page.calls.includes('/api/ui/i18n/missing'));
});

// Web search sources installed skills offer (`plugin:<slug>`): the settings read lists them (`websearch_sources`), the
// same routes preview them (`extension_source`) and the same writer saves them, with a confirmation token.
const SOURCE_KEY = 'OUROBOROS_WEBSEARCH_BACKEND', MODEL_KEY = 'OUROBOROS_WEBSEARCH_MODEL';
const GIGA = { id: 'plugin:giga', title: 'GigaSearch', recipient: 'https://search.example.com (path hidden)', status: 'ready', reason: '' };
const OLD = { id: 'plugin:old', title: 'Old search', recipient: '', status: 'unavailable', reason: 'Turn its skill on in Skills.' };
const previewUrl = (backend = '') => `/api/settings?websearch_preview=1${backend ? `&backend=${encodeURIComponent(backend)}` : ''}`;
// The server's preview of one skill source, saved (no `backend`) or drafted; a test changes `found` as the server would.
const skillRoutes = (found, urls = [previewUrl(), previewUrl(found.id)]) => urls.map((url) => [url,
    async () => response({ legs: [], unavailable: [], extension_source: { ...found } })]);
const searchParts = (page) => Object.fromEntries(Object.entries({ source: '#s-websearch-source', model: '#s-websearch-model',
    key: '#s-websearch-key', unused: '[data-websearch-model-unused]', preview: '[data-websearch-preview]',
    save: '[data-editor-save]', discard: '[data-editor-discard]', result: '[data-editor-result]' })
    .map(([name, selector]) => [name, page.container.querySelector(selector)]));
const chooseSource = async (page, value) => {
    const { source } = searchParts(page);
    source.value = value;
    await source.fire('change', { target: source });
    await settle();
};

test('Web search lists skills\' sources after the built-in ones; choosing one asks with its destination, saves the source with the confirmation and keeps the saved model', async (t) => {
    orderedText(t);
    const found = { ...GIGA, status: 'needs_confirmation', confirmation_token: 'token-1' };
    const page = await open(t, 'models/role/websearch', { values: { [SOURCE_KEY]: 'openai', [MODEL_KEY]: 'gpt-search',
        websearch_sources: [GIGA, OLD] } });
    for (const [url, route] of skillRoutes(found, [previewUrl(GIGA.id)])) page.routes.set(url, route);
    const { source, model, unused, preview, save, result } = searchParts(page);
    assert.deepEqual(source.querySelectorAll('option').map((option) => [option.getAttribute('value'), option.textContent]).slice(-3),
        [['deepseek', 'DeepSeek'], [GIGA.id, 'GigaSearch'], [OLD.id, 'Old search (not available)']]);
    assert.equal(source.querySelector('optgroup').getAttribute('label'), 'From skills');
    assert.deepEqual([source.value, model.hidden, unused.hidden], ['openai', false, true]);

    await chooseSource(page, GIGA.id);
    assert.deepEqual([model.hidden, unused.hidden, unused.textContent], [true, false, 'This source takes no model. Your saved model is kept.']);
    assert.equal(preview.textContent, `Save asks you to confirm GigaSearch. Web search queries would then go to ${GIGA.recipient}.`);
    assert.deepEqual(page.asked, [], 'choosing asks nothing yet');
    await page.press(save);
    assert.deepEqual(page.asked.map(({ title, titleParams, bodyParams, confirmLabel }) => [title, titleParams, bodyParams, confirmLabel]),
        [['Send web search queries to {name}?', { name: 'GigaSearch' }, { recipient: GIGA.recipient }, 'Confirm and save']]);
    assert.deepEqual(page.server.posts, [{ settings: { [SOURCE_KEY]: GIGA.id }, confirmation: 'token-1',
        precondition: { [SOURCE_KEY]: `${SOURCE_KEY}@0`, [MODEL_KEY]: `${MODEL_KEY}@0` } }]);
    assert.deepEqual([page.server.values[MODEL_KEY], source.value, page.handle.unsaved()], ['gpt-search', GIGA.id, false]);
    assert.match(result.textContent, /^Saved/);

    // Back to a built-in source: the kept model is in its field again and nothing is asked.
    await chooseSource(page, 'openai');
    assert.deepEqual([model.hidden, unused.hidden, model.value], [false, true, 'gpt-search']);
    await page.press(save);
    assert.deepEqual(page.server.posts.at(-1), { settings: { [SOURCE_KEY]: 'openai' },
        precondition: { [SOURCE_KEY]: `${SOURCE_KEY}@1`, [MODEL_KEY]: `${MODEL_KEY}@0` } });
    assert.equal(page.asked.length, 1);

    // Returning to the same approved publication and address reuses that approval, with a fresh guarded Save.
    Object.assign(found, { status: 'ready', confirmation_token: undefined });
    await chooseSource(page, GIGA.id);
    await page.press(save);
    assert.equal(page.asked.length, 1);
    assert.deepEqual(page.server.posts.at(-1), { settings: { [SOURCE_KEY]: GIGA.id },
        precondition: { [SOURCE_KEY]: `${SOURCE_KEY}@2`, [MODEL_KEY]: `${MODEL_KEY}@0` } });
    assert.deepEqual([page.server.values[SOURCE_KEY], page.server.values[MODEL_KEY]], [GIGA.id, 'gpt-search']);
});

test('Web search keeps the saved model and its DeepSeek key through a skill source, Discard and switching back; a model typed just before is not saved under it', async (t) => {
    const found = { ...GIGA, status: 'needs_confirmation', confirmation_token: 'token-1' };
    const page = await open(t, 'models/role/websearch', { values: { [SOURCE_KEY]: 'deepseek', [MODEL_KEY]: 'deepseek@team::',
        DEEPSEEK_API_KEY: 'test-key', websearch_sources: [GIGA] }, routes: skillRoutes(found, [previewUrl(GIGA.id)]) });
    const { source, model, key, unused, save, discard } = searchParts(page);
    await chooseSource(page, GIGA.id);
    assert.deepEqual([model.hidden, key.hidden, unused.hidden, model.value], [true, true, false, 'deepseek@team::']);
    await page.press(discard);
    assert.deepEqual([source.value, model.hidden, key.hidden, unused.hidden, page.handle.unsaved()], ['deepseek', true, false, true, false]);
    await chooseSource(page, GIGA.id);
    await page.press(save);
    assert.deepEqual(page.server.posts.map((post) => post.settings), [{ [SOURCE_KEY]: GIGA.id }]);
    assert.equal(page.server.values[MODEL_KEY], 'deepseek@team::');
    Object.assign(found, { status: 'ready', confirmation_token: undefined });  // the server confirmed it
    await chooseSource(page, 'deepseek');
    assert.deepEqual([model.value, key.hidden, unused.hidden], ['deepseek@team::', false, true]);

    // A model typed under a built-in source is not written by a Save under the skill's source: the stored one stays.
    await chooseSource(page, 'openai');
    model.value = 'gpt-typed';
    await model.fire('input', { target: model });
    await chooseSource(page, GIGA.id);
    await page.press(save);
    assert.equal(page.server.posts.length, 1, 'the source is as saved and the typed model is inapplicable');
    assert.deepEqual([page.server.values[MODEL_KEY], model.value, page.handle.unsaved()], ['deepseek@team::', 'deepseek@team::', false]);
    assert.equal(page.asked.length, 1, 'a confirmed source that did not change asks nothing');
});

test('Web search sends nothing when the question is cancelled or the source is unavailable, and says the server\'s refusal of a confirmation', async (t) => {
    orderedText(t);
    const found = { ...GIGA, status: 'needs_confirmation', confirmation_token: 'token-1' };
    const page = await open(t, 'models/role/websearch', { values: { websearch_sources: [GIGA, OLD] },
        routes: [...skillRoutes(found, [previewUrl(GIGA.id)]), ...skillRoutes(OLD, [previewUrl(OLD.id)])] });
    const { source, model, preview, save, discard, result } = searchParts(page);
    const ask = page.ctx.ask;
    page.ctx.ask = async () => false;
    await chooseSource(page, GIGA.id);
    await page.press(save);
    assert.deepEqual([page.server.posts, result.textContent, source.value, page.handle.unsaved()],
        [[], 'Not saved. Confirmation was cancelled.', GIGA.id, true]);

    await chooseSource(page, OLD.id);
    assert.equal(preview.textContent, 'Old search is not available. Turn its skill on in Skills.');
    await page.press(save);
    assert.deepEqual([page.server.posts, result.textContent], [[], 'Not saved. Turn its skill on in Skills.']);

    page.ctx.ask = ask;
    await chooseSource(page, GIGA.id);
    page.server.answers.push(() => response({ saved: false, error: 'The destination changed while you were confirming. Save again.' }, 409));
    await page.press(save);
    assert.deepEqual([page.server.posts.length, page.server.values[SOURCE_KEY], result.textContent, page.handle.unsaved()],
        [1, 'auto', 'Not saved. The destination changed while you were confirming. Save again.', true]);
    await page.press(discard);
    assert.deepEqual([source.value, model.hidden, page.handle.unsaved()], ['auto', false, false]);
});

test('Web search asks again when the saved source\'s destination changes: a Save with no other change confirms it, and a lost reply does not wedge the next Save', async (t) => {
    orderedText(t);
    const found = { ...GIGA };
    const page = await open(t, 'models/role/websearch', { values: { [SOURCE_KEY]: GIGA.id, [MODEL_KEY]: 'gpt-search',
        websearch_sources: [GIGA] }, routes: skillRoutes(found) });
    const { source, model, preview, save, result } = searchParts(page);
    const shown = async () => { page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/websearch' } }); await settle(); };
    assert.deepEqual([source.value, model.hidden, preview.textContent], [GIGA.id, true, `Uses GigaSearch. Web search queries go to ${GIGA.recipient}.`]);
    await page.press(save);
    assert.deepEqual([page.asked, page.server.posts, result.textContent], [[], [], 'Nothing to save.']);

    Object.assign(found, { status: 'needs_confirmation', recipient: 'https://eu.search.example.com (path hidden)',
        reason: 'The destination changed since you confirmed it.', confirmation_token: 'token-2' });
    await shown();
    assert.equal(preview.textContent, 'Save asks you to confirm GigaSearch. The destination changed since you confirmed it. '
        + 'Web search queries would then go to https://eu.search.example.com (path hidden).');
    page.server.answers.push(() => {
        Object.assign(found, { status: 'ready', reason: '' });
        return response({ ok: true, status: 'saved', changes: {} });  // the confirmation changes no setting
    });
    await page.press(save);
    assert.deepEqual(page.asked.map((question) => question.bodyParams), [{ recipient: 'https://eu.search.example.com (path hidden)' }]);
    assert.deepEqual(page.server.posts, [{ settings: { [SOURCE_KEY]: GIGA.id }, confirmation: 'token-2',
        precondition: { [SOURCE_KEY]: `${SOURCE_KEY}@0`, [MODEL_KEY]: `${MODEL_KEY}@0` } }]);
    assert.match(result.textContent, /^Saved/);
    assert.deepEqual([page.handle.unsaved(), page.server.values[MODEL_KEY]], [false, 'gpt-search']);
    assert.match(preview.textContent, /^Uses GigaSearch\./);

    Object.assign(found, { status: 'needs_confirmation', confirmation_token: 'token-3' });
    page.server.answers.push(() => { Object.assign(found, { status: 'ready' }); return response({ error: 'reply lost' }, 502); });
    await page.press(save);
    assert.match(result.textContent, /^Save not confirmed/);
    await page.press(save);
    assert.deepEqual([page.server.posts.length, result.textContent], [2, 'Nothing to save.']);

    // Lost and not taken: the source still needs its confirmation, so the next Save asks and sends it again.
    Object.assign(found, { status: 'needs_confirmation', confirmation_token: 'token-4' });
    page.server.answers.push(() => response({ error: 'reply lost' }, 502));
    await page.press(save);
    assert.match(result.textContent, /^Save not confirmed/);
    page.server.answers.push(() => { Object.assign(found, { status: 'ready' }); return response({ ok: true, status: 'saved', changes: {} }); });
    await page.press(save);
    assert.deepEqual(page.server.posts.slice(2).map((post) => [post.settings, post.confirmation]),
        [[{ [SOURCE_KEY]: GIGA.id }, 'token-4'], [{ [SOURCE_KEY]: GIGA.id }, 'token-4']]);
    assert.match(result.textContent, /^Saved/);
    assert.equal(page.handle.unsaved(), false);

    // Settings moved elsewhere under a confirmation alone: there is nothing typed to discard, so it says none.
    Object.assign(found, { status: 'needs_confirmation', confirmation_token: 'token-5' });
    page.server.answers.push(() => response({ saved: false, code: 'settings_changed_elsewhere', error: 'changed' }, 409));
    await page.press(save);
    assert.equal(result.textContent, 'Not saved. It changed on another device.');
});

test('a saved skill source stays chosen and named when its skill is gone, and Models says which source needs the owner', async (t) => {
    const gone = { id: 'plugin:gone', title: '', recipient: '', status: 'unavailable', reason: 'Its skill is not installed.' };
    const page = await open(t, 'models/role/websearch', { values: { [SOURCE_KEY]: gone.id, websearch_sources: [] },
        routes: skillRoutes(gone) });
    const { source, preview, save, result } = searchParts(page);
    assert.equal(source.value, gone.id);
    assert.equal(source.querySelectorAll('option').at(-1).textContent, 'gone (not available)');
    assert.match(preview.textContent, /gone is not available\./);
    await page.press(save);
    assert.deepEqual([page.asked, page.server.posts, result.textContent], [[], [], 'Nothing to save.']);

    const facts = async (sources) => {
        const list = await open(t, 'models', { values: { [SOURCE_KEY]: sources.saved, websearch_sources: sources.listed } });
        const row = list.container.querySelector('[data-setting-row="models:websearch"]');
        const meta = row.querySelector('[data-setting-meta]');
        return [row.querySelector('[data-row-value]').textContent, meta.textContent, meta.getAttribute('data-tone')];
    };
    assert.deepEqual(await facts({ saved: gone.id, listed: [] }),
        ['gone (not available)', 'This source is not available now. Open it to see why.', 'warn']);
    assert.deepEqual(await facts({ saved: GIGA.id, listed: [{ ...GIGA, status: 'needs_confirmation' }] }),
        ['GigaSearch', 'Needs your confirmation before it gets search queries.', 'warn']);
    const [value, , tone] = await facts({ saved: GIGA.id, listed: [GIGA] });
    assert.deepEqual([value, tone], ['GigaSearch', null]);
});
