// Settings › Extensions › MCP servers and Settings › Models (docs/DESIGN.md "Settings"), against a fake settings server that answers
// like the real one (`changes` with a token per key, `_meta.effects`, `_meta.tokens`, a 409 for a stale list).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import '../modules/settings.js';
import { SAFETY_MODEL_KEYS } from '../modules/consciousness_api.js';
import { applyMcpSettings, collectMcpSettings, mcpStatusSeen, refreshStatus } from '../modules/mcp_settings.js';
import { MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_KEY, fallbackBody, fallbackEntries, roleBody, routeWords,
    writeModelKeys } from '../modules/model_roles.js';
import { FALLBACK_KEYS, fallbackEntryOnly, fallbackState } from '../modules/model_role_values.js';
import { GENERIC_HARNESS_MARK, HARNESS_MARKS } from '../modules/harness_presentation.js';
import { modelCatalog } from '../modules/model_catalog_store.js';
import { MODEL_PROCESSING_PREFERENCES_KEY, apiConnections } from '../modules/route_editor_primitives.js';
import { STALE_DISCARD, forgetSettingRows, modelNeedsRead, modelWritePending, outcomeLine, readSettings, settingsReadSnapshot, settingsSnapshot } from '../modules/settings_controls.js';
import { showToast } from '../modules/toast.js';
import { launchGpuLayers, launchPort } from '../modules/settings_local_model.js';
import { localModelDiagnostic, localModelRefusal, localModelStatusWords } from '../modules/local_model_status.js';
import { applyPayload, EXCLUDE_SELECTOR, flushMisses, pendingMisses } from '../modules/i18n.js';
import { settingsPageFor } from '../modules/settings_pages.js';
import { HAND_WRITTEN, ROWS, rowById, rowsOf } from '../modules/settings_rows.js';
import { NodeStub, orderedText, setup } from './dashboard_dom_fixture.js';
import { toneOf } from './helpers/button_html.js';
import { overlayPage } from './helpers/overlay_page.js';

const { contract } = JSON.parse(readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url), 'utf8'));
const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 12) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };

const SERVERS = [
    { id: 'journalbox', name: 'Journalbox', enabled: true, transport: 'streamable_http', url: 'https://mcp.example.com/journalbox', auth_header: 'Authorization', auth_token: 'sk-...', auth_configured: true },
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
const apiKey = (id, stamp = 'a') => ({ id, kind: id.split('@')[0], name: id.split('@')[1] || '',
    configured: true, revision: id + '#' + stamp.repeat(24) });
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
        role_models_authored: contract.modelSlots.map(slot => slot.settingKey),
        setup_contract: { scopedModelCatalogs: true, modelSlots: contract.modelSlots } } });
    const write = (settings, precondition = {}, role) => {
        // A connection's revision is compared with that connection as it is now (owner_settings.connection_revision).
        const stale = Object.entries(precondition || {}).find(([key, held]) => key !== 'ultrafast' && (key === 'connection'
            ? !server.document()._meta.connections?.some(row => row.revision === held) : held !== token(key)));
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
        const { if_unchanged: precondition, role_options: role, role_fast: _fast, fallback_from: _from, websearch_confirmation_token: confirmation, processing_recovery_token: _recovery, ...settings } = body;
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
        servers: [{ id: 'journalbox', tool_count: 3, listed_at: new Date().toISOString(), schema_tokens: 9200, map_tokens: 210, tools: [], sign_in: { state: 'sign_in_required', reason: 'expired' } },
            { id: 'files', tool_count: 0, listed_at: '', schema_tokens: null, tools: [] }] }));
    routes.set('/api/model-catalog', async () => response({ items: [], errors: [], model_sources: [] }));
    return server;
}

async function open(t, path, { values = {}, meta = {}, onScreen = null, routes = [], status = null } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, values);
    if (status) env.routes.set('/api/mcp/status', status);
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
    assert.equal(inside(head(page.container, 'journalbox'), '[data-entry-sign-in]').textContent, 'Sign in again', 'the status asks for it');
    assert.equal(inside(head(page.container, 'journalbox'), '[data-mcp-state]').textContent, 'Stopped · the sign-in expired', 'and says why');
    assert.doesNotMatch(readFileSync(new URL('../modules/mcp_settings.js', import.meta.url), 'utf8'), /fewer tools|shorter requests|to save tokens|adds .* to every request/i);
    input.checked = false;
    await page.change(input);
    assert.deepEqual(page.server.posts.map((post) => post.settings), [{ MCP_ENABLED: false }], 'the switch writes its one key, never the servers');
    assert.equal(inside(row, '[data-setting-result]').textContent, '', 'a switch that acts now is its own confirmation');
    // Heads: the name, the status's own words, Sign in only where the status asks, the switch.
    assert.deepEqual(page.container.querySelectorAll('[data-entry-id]').map((node) => node.dataset.entryId), ['journalbox', 'files']);
    const journalbox = head(page.container, 'journalbox');
    assert.match(journalbox.textContent, /Journalbox/);
    assert.match(journalbox.textContent, /3 tools · listed/);
    assert.match(journalbox.textContent, /HTTP/);
    assert.equal(inside(journalbox, '[data-entry-sign-in]'), null, 'with every server off a sign-in waits, so the head offers none');
    assert.equal(inside(head(page.container, 'files'), '[data-entry-sign-in]'), null);
    assert.equal(inside(journalbox, '[data-entry-switch]').hasAttribute('checked'), true);
    // Where its press leads is said right after the name; Sign in, when asked for, then the switch end the row, the
    // switch alone at the very end (#4373 item 10).
    for (const id of ['journalbox', 'files']) {
        const server = head(page.container, id);
        assert.deepEqual([Boolean(inside(inside(server, '.ui-row-title'), '.ui-door-sign')), inside(inside(server, '.ui-row-actions'), '.ui-door-sign'),
            inside(server, '.ui-row-actions').children.at(-1).className], [true, null, 'ui-switch'], id);
    }
    assert.equal(lead(), 'All MCP servers are off. Their settings are kept.', 'the client\'s switch changes what the status says');
    // Pressing a head opens that server's page; Add opens the unsaved one.
    await page.press(inside(journalbox, '[data-entry-open]'));
    await page.press(page.container.querySelector('[data-tools-add]'));
    assert.deepEqual(page.opened, ['tools/journalbox', 'tools/+new'], 'Add\'s form has an address no server ID can take');
});

test('an MCP entry that cannot be read keeps its Remove, in the danger tone every Remove of a saved thing wears', async (t) => {
    const page = await open(t, 'tools', { values: { MCP_SERVERS: [...SERVERS, 'not a server'] } });
    const invalid = page.container.querySelector('[data-mcp-invalid="2"]');
    assert.match(invalid.textContent, /Entry 3 cannot be read/);
    assert.equal(toneOf(inside(invalid, '[data-mcp-invalid-remove]')), 'btn-danger');
    assert.deepEqual(page.container.querySelectorAll('[data-entry-id]').map((node) => node.dataset.entryId), ['journalbox', 'files'],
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
    assert.deepEqual(serversPosted(post), [['journalbox', true], ['files', true]], 'one entry changed, the other as the read gave it');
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
    const journalbox = inside(head(page.container, 'journalbox'), '[data-entry-switch]');
    journalbox.checked = false;
    await page.change(journalbox);
    assert.equal(page.server.posts.length, 2, 'one attempt, no silent retry');
    assert.equal(page.container.querySelector('[data-entry-result]').textContent, 'Changed on another device. This is the current value.');
    assert.equal(inside(head(page.container, 'journalbox'), '[data-entry-switch]').hasAttribute('checked'), false, 'the list is drawn from the fresh read');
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
    for (const hook of ['[data-editor-save]', '[data-mcp-test]', '[data-editor-remove]', '[data-mcp-to-list]', '[data-editor-result]', '[data-entry-switch]']) assert.ok(inside(card, hook), hook);
    const command = card.querySelectorAll('[data-mcp-field]').find((node) => node.dataset.mcpField === 'command');
    command.value = 'node';
    await command.fire('input');
    // The list changed its switch meanwhile on the server: Save keeps the stored switch, not the form's.
    page.server.values.MCP_SERVERS[1].enabled = true;
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    const [post] = page.server.posts;
    assert.deepEqual(serversPosted(post), [['journalbox', true], ['files', true]]);
    assert.equal(post.settings.MCP_SERVERS[1].command, 'node');
    assert.deepEqual(post.settings.MCP_SERVERS[0], SERVERS[0]);
    assert.deepEqual(post.precondition, { MCP_SERVERS: 'MCP_SERVERS@0' });
    assert.equal(page.container.querySelector('[data-editor-result]').textContent, 'Saved');
    // Remove asks, then writes the list without the entry and returns to the list.
    await page.container.querySelector('[data-editor-remove]').fire('click', { target: page.container.querySelector('[data-editor-remove]') });
    await settle();
    assert.equal(page.asked.length, 1);
    assert.match(page.asked[0].title, /Remove Files\?/);
    assert.deepEqual(page.server.posts.at(-1).settings.MCP_SERVERS.map((entry) => entry.id), ['journalbox']);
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
    let top = 'tools/files';  // the page Settings shows on top, '' while another place is shown
    const page = await open(t, 'tools/files', { onScreen: (path) => top === path });
    const card = () => page.container.querySelector('[data-mcp-card]');
    const name = () => card().querySelectorAll('[data-mcp-field]').find((node) => node.dataset.mcpField === 'name').getAttribute('value');
    assert.equal(name(), 'Files');
    const real = page.routes.get('/api/settings');
    const shown = async () => { page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/files' } })); await settle(); };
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
    const path = 'tools/journalbox';
    let top = path;
    const page = await open(t, path, { onScreen: (candidate) => candidate === top });
    const markShown = async () => {
        page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
        await settle();
    };
    const list = new NodeStub();
    const handle = settingsPageFor('tools').mount(list, { path: 'tools', ctx: page.ctx });
    t.after(() => handle.unmount());
    await settle();
    const listState = () => head(list, 'journalbox').querySelector('[data-mcp-state]').textContent;
    const listSignIn = () => head(list, 'journalbox').querySelector('[data-entry-sign-in]');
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

    assert.equal(listState(), 'Stopped · the sign-in expired');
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

    const status = (signIn) => response({ enabled: true, sdk_available: true, servers: [{ id: 'journalbox', enabled: true,
        tool_count: 5, listed_at: '2026-11-18T00:00:00Z', sign_in: signIn }] });
    page.routes.set('/api/mcp/status', () => status({ state: 'sign_in_required', reason: 'expired' }));
    await refreshStatus();
    assert.match(lead(), /^1 server configured, 5 tools discovered/);
    assert.equal(listState(), 'Stopped · the sign-in expired');
    assert.ok(listSignIn());
    retained();

    // A detached form may still be subscribed while its mount's settings read settles.
    let connected = false;
    Object.defineProperty(page.container, 'isConnected', { get: () => connected });
    page.routes.set('/api/mcp/status', () => status({ state: 'signed_in' }));
    await refreshStatus();
    assert.match(listState(), /^5 tools · listed/);
    assert.equal(listSignIn(), null);
    retained();
    connected = true;
    await markShown();
    assert.equal(page.container.querySelector('[data-mcp-sign-in-fact]').textContent, 'Signed in', 'a changed sign-in shape is drawn when the editor is shown again');
    assert.equal(clientId().value, 'fixture-app-id', 'what the owner typed into the slot is carried into its new drawing');

    // Changing this server's saved address starts a new form, even with the same sign-in status.
    page.routes.set('/api/mcp/status', () => status({ state: 'sign_in_required', reason: 'expired' }));
    await refreshStatus();
    const beforeAddressChange = clientId();
    beforeAddressChange.value = 'different-fixture-id';
    page.server.values.MCP_SERVERS[0].url = 'https://services.example.test/journalbox';
    page.server.tokens.MCP_SERVERS += 1;
    await markShown();
    assert.ok(clientId() !== beforeAddressChange);
    assert.equal(clientId().value || '', '');
    assert.equal(page.container.querySelector('[data-mcp-field="url"]').getAttribute('value'), 'https://services.example.test/journalbox');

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
        { id: 'notes', enabled: true, tool_count: 0, sign_in: { state: 'sign_in_required', reason: 'not_signed_in' } },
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
    page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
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
    const page = await open(t, 'tools/+new');
    const card = page.container.querySelector('[data-mcp-card]');
    const field = (name) => card.querySelectorAll('[data-mcp-field]').find((node) => node.dataset.mcpField === name);
    assert.equal(inside(card, '[data-entry-switch]'), null, 'its on/off is a field of the form');
    const type = async (name, value) => { const input = field(name); input.value = value; await input.fire('input'); };
    await type('name', 'Journalbox');
    await type('url', 'https://example.com/mcp');
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    assert.equal(page.server.posts.length, 0);
    assert.match(page.container.querySelector('[data-editor-result]').textContent, /Another server already uses the ID journalbox\./);
    await type('name', 'Git Hub');
    await page.container.querySelector('[data-editor-save]').fire('click');
    await settle();
    const [post] = page.server.posts;
    assert.deepEqual(post.settings.MCP_SERVERS.map((entry) => [entry.id, entry.enabled]), [['journalbox', true], ['files', false], ['git_hub', false]]);
    assert.deepEqual(page.opened, ['tools'], 'the list shows the new head');
    assert.equal(collectMcpSettings().MCP_SERVERS.length, 3);
});

// `lists`: the list of servers stands under the form. Without it the form lies over the page of its service, or the sheet of them.
for (const lists of [true, false]) for (const act of ['Remove', 'Save a new one', 'Discard a new one']) {
    test(`${act} on a form ${lists ? 'the list opened goes back to the list' : 'its service opened ends at the services, which say what was done'}`, async (t) => {
        const page = await open(t, act === 'Remove' ? 'tools/files' : 'tools/+new');
        const went = [], told = [];
        page.window.addEventListener('ouro:connection-told', ({ detail }) => told.push(detail.words));
        Object.assign(page.ctx, { pageHandle: (path) => (path === 'tools' && lists ? {} : undefined), openSettings: (to, options = {}) => { went.push([to, Boolean(options.instead)]); return true; } });
        const press = (selector) => { const target = page.container.querySelector(selector); return target.fire('click', { target }); };
        if (act === 'Save a new one') {
            for (const [name, value] of [['name', 'Git Hub'], ['url', 'https://example.com/mcp']]) {
                const input = page.container.querySelectorAll('[data-mcp-field]').find((node) => node.dataset.mcpField === name);
                input.value = value;
                await input.fire('input');
            }
        }
        await press(act === 'Save a new one' ? '[data-editor-save]' : '[data-editor-remove]');
        await settle();
        if (lists) return void assert.deepEqual([went, told], [[['tools', false]], []]);
        assert.deepEqual([went, told], act === 'Remove' ? [[['extensions', false]], ['Removed Files.']]
            : act === 'Save a new one' ? [[['extensions/server/git_hub', true]], ['Added Git Hub. It is off until you switch it on.']] : [[['extensions', false]], ['']]);
    });
}

for (const action of ['save', 'add', 'remove']) test(`late MCP ${action} leaves the current entry and its focus alone`, async t => {
    let path = action === 'add' ? 'tools/+new' : 'tools/files';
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
    path = 'tools/journalbox';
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
    assert.equal(next.querySelector('[data-mcp-field="name"]').getAttribute('value'), 'Journalbox');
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
    let path = 'tools/journalbox';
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
    path = 'tools/journalbox';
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
    const page = await open(t, 'tools/journalbox');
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
            page.server.values.MCP_SERVERS[0].name = 'Journalbox (other window)';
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
    const page = await open(t, 'tools/+new');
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
    const fresh = await mount('tools/+new');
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

test('a Models save held back for an unfinished update asks only while its own press stands', async (t) => {
    const env = setup(t);
    const server = fakeServer(env.routes);
    const held = () => response({ saved: false, code: 'processing_recovery_confirmation_required', error: 'x', message: 'x',
        processing_recovery_token: 'token-1' }, 409);
    for (const stands of [false, true]) {
        forgetSettingRows();
        server.wire.length = 0;
        server.answers.push(held);
        const fresh = await readSettings();
        const body = roleBody(fresh, entryOf('fallback'), 0, fallbackState(fresh));
        let questions = 0;
        const outcome = await writeModelKeys('models:fallback', body, fresh,
            { current: () => stands, ask: async () => { questions += 1; return true; } });
        assert.deepEqual([questions, server.wire.length], stands ? [1, 2] : [0, 1]);
        assert.equal(outcome.state, stands ? 'saved' : 'refused');
        if (stands) assert.deepEqual(server.wire[1], { ...server.wire[0], processing_recovery_token: 'token-1' });
    }
});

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

test('Retry keeps its place and the focus while it reads, and the page it brings takes that focus', async (t) => {
    forgetSettingRows();
    const env = setup(t);
    fakeServer(env.routes, { OUROBOROS_WEBSEARCH_BACKEND: 'openai', OUROBOROS_WEBSEARCH_MODEL: 'gpt-5.2' });
    const reads = gatedReads(env.routes), container = new NodeStub(), path = 'models/role/websearch';
    const handle = settingsPageFor(path).mount(container, { path, row: '', ctx: { readSettings, openSettings() {}, state: { activePage: 'settings', settingsPath: path } } });
    t.after(() => handle.unmount());
    await settle();
    await reads.answer(0, false);
    const row = container.querySelector('[data-models-reading]'), [line, retry] = row.children;
    const facts = () => [line.textContent, retry.hidden, env.document.activeElement === retry, reads.count()];
    const press = () => retry.fire('click', { target: retry });
    retry.focus();
    await press();
    await press();
    assert.deepEqual(facts(), ['Reading…', false, true, 2], 'a second press while that read is out sends nothing');
    await reads.answer(1, false);
    assert.deepEqual(facts(), ['Could not be read', false, true, 2]);
    await press();
    await reads.answer(2);
    assert.equal(row.hidden, true);
    assert.ok(row.nextElementSibling.contains(env.document.activeElement), 'the first control of the form, not a hidden press');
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
    assert.deepEqual(rowsOf('models', { fold: false }).map((row) => row.id), ['OUROBOROS_RETURN_AFTER_OVERLOAD',
        'OUROBOROS_IMAGE_INPUT_MODE', 'models:context', 'models:local', 'models:claude-source', 'models:catalogue']);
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

test('reordering different fallback sources sends their equal pins and windows deliberately', async (t) => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', pins = MODEL_ACCOUNTS_KEY, windows = MODEL_CONTEXT_KEY;
    const page = await open(t, 'models', { values: { [chain]: 'claudexor::codex=one, claudexor::claude=two',
        [pins]: { fallback: ['fixture', 'fixture'] }, [windows]: { fallback: [64000, 64000] } } });
    await page.press(inside(head(page.container, 'fallback/2'), '[data-fallback-move]'));
    assert.equal(page.server.wire.length, 1);
    assert.equal(page.server.wire[0].role_options, 'fallback');
    assert.deepEqual(page.server.posts[0].settings, { [chain]: 'claudexor::claude=two, claudexor::codex=one',
        [pins]: { fallback: ['fixture', 'fixture'] }, [windows]: { fallback: [64000, 64000] } });
});

test('moving two Fast fallbacks across keys sends the same tiers alongside the new order', async (t) => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', key = MODEL_PROCESSING_PREFERENCES_KEY;
    const tiers = { fallback: ['fast', 'fast'] };
    const connections = [apiKey('openai@one'), apiKey('openai@two')];
    const page = await open(t, 'models', { meta: { connections }, values: { [chain]: 'openai@one::a, openai@two::b',
        [key]: { main: 'standard', ...tiers }, [MODEL_CONTEXT_KEY]: {} } });
    await page.press(inside(head(page.container, 'fallback/2'), '[data-fallback-move]'));
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [chain]: 'openai@two::b, openai@one::a', [key]: tiers }]);
    assert.equal(page.server.wire[0].role_options, 'fallback');
    assert.deepEqual(page.server.posts[0].precondition, { connection: connections[1].revision,
        ...Object.fromEntries(FALLBACK_KEYS.map(name => [name, `${name}@0`])) });
    assert.equal(page.server.values[key].main, 'standard');
});

test('moving Fast fallbacks checks the other API key too, even with identical tiers and setting tokens', async (t) => {
    const one = apiKey('openai@one'), two = apiKey('openai@two'), missing = { ...one, revision: '' };
    for (const [shown, fresh] of [[one, apiKey(one.id, 'b')], [missing, missing]]) {
        const meta = { connections: [shown, two] };
        const page = await open(t, 'models', { meta, values: { OUROBOROS_MODEL_FALLBACKS: 'openai@one::a, openai@two::b',
            [MODEL_PROCESSING_PREFERENCES_KEY]: { fallback: ['fast', 'fast'] }, [MODEL_CONTEXT_KEY]: {} } });
        meta.connections = [fresh, two];
        await page.press(inside(head(page.container, 'fallback/2'), '[data-fallback-move]'));
        assert.deepEqual(page.server.wire, []);
    }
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
    // A saved Hopscotch key goes by its label; the manual and unavailable cases keep their previous wording.
    const main = 'openai-compatible@hopscotch-ab12cd::z-ai/glm-5.3';
    const source = (row) => routeWords(main, { connections: apiConnections({ OUROBOROS_CONNECTIONS: row ? [{ kind: 'openai-compatible', name: 'hopscotch-ab12cd', ...row }] : [] }) }).source;
    assert.equal(source({ label: 'Hopscotch', profile: 'hopscotch' }), 'Hopscotch · by API key');
    assert.equal(source({ label: 'Team', profile: 'hopscotch' }), 'Hopscotch · Team · by API key');
    assert.equal(source({ label: 'Hopscotch · Team', profile: 'hopscotch' }), 'Hopscotch · Hopscotch · Team · by API key');
    assert.match(source({ label: 'Team' }), /^OpenAI.* \(hopscotch-ab12cd\) · by API key$/, 'a key typed by hand retains the previous wording');
    assert.equal(source(), source({ label: 'Team' }));
    assert.equal(routeWords('anthropic@::claude-opus').source, 'Anthropic () · by API key');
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
async function mainPage(t, values = {}, { revision = '', path = 'models/role/main', meta = null, routes = [] } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, values);
    for (const [url, route] of routes) env.routes.set(url, route);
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

test('a source change refuses a newly saved follower pin and preserves choices on an independent source', async (t) => {
    const main = 'OUROBOROS_MODEL', path = '/api/owner/safety-model', pins = MODEL_ACCOUNTS_KEY, windows = MODEL_CONTEXT_KEY;
    for (const role of ['light', 'vision']) {
        const page = await mainPage(t, { OUROBOROS_MODEL_LIGHT: '', OUROBOROS_MODEL_VISION: 'claudexor::codex=own',
            [pins]: { light: 'old-light', vision: 'old-vision' }, [windows]: { light: 64000, vision: 48000 } });
        const write = page.routes.get(path);
        page.routes.set(path, async (url, init) => {
            const responseBeforeReset = await write(url, init);
            if (!responseBeforeReset.ok) return responseBeforeReset;
            const answer = await responseBeforeReset.json();
            for (const key of [pins, windows]) {
                const { light: _light, ...remaining } = page.server.values[key];
                page.elsewhere(key, remaining);
                answer.changes[key] = { withheld: 'structure', token: page.server.document()._meta.tokens[key] };
            }
            return response(answer);
        });
        await page.type('claudexor::claude=next');
        page.elsewhere(pins, { ...page.server.values[pins], [role]: 'new-pin' });
        await readSettings();  // this read may inform Save, but cannot rebase the open, dirty form
        await page.save();
        if (role === 'light') {
            assert.equal(page.server.wire.length, 0);
            assert.equal(page.server.values[main], VALUES[main]);
            assert.equal(page.server.values[pins].light, 'new-pin');
            assert.match(page.result(), /choice|another device/);
        } else {
            assert.equal(page.server.wire.length, 1);
            assert.deepEqual(page.server.checker[0].settings, { [main]: 'claudexor::claude=next' });
            assert.equal(page.server.checker[0].precondition[pins], `${pins}@1`);
            assert.equal(settingsReadSnapshot()[main], 'claudexor::claude=next');
            assert.deepEqual(settingsReadSnapshot()[pins], { vision: 'new-pin' });
            assert.deepEqual(settingsReadSnapshot()[windows], { vision: 48000 });
            assert.match(page.result(), /Cleared account and manual window choices for the previous source/);
        }
    }
});

test('a proposed Light window keeps its original guard, while an authored independent Light can merge', async (t) => {
    const main = 'OUROBOROS_MODEL', light = 'OUROBOROS_MODEL_LIGHT', win = MODEL_CONTEXT_KEY;
    for (const origin of ['proposed', 'older-server', 'authored']) {
        const page = await mainPage(t, { [main]: 'openai/gpt-main', [light]: 'openai/gpt-light', [win]: { light: 64000 } },
            { meta: { role_models_authored: origin === 'older-server' ? undefined : ['OUROBOROS_MODEL_FALLBACKS', main,
                ...(origin === 'authored' ? [light] : [])] } });
        await page.type('claudexor::claude=next');
        const endpoint = '/api/owner/safety-model', write = page.routes.get(endpoint);
        page.routes.set(endpoint, (url, init) => {
            if (!page.server.wire.length) page.elsewhere(win, { light: 96000 });
            return write(url, init);
        });
        await page.save();
        assert.deepEqual(page.server.values[win], { light: 96000 }, origin);
        assert.equal(page.server.wire.length, origin === 'authored' ? 2 : 1, origin);
        assert.equal(page.server.values[main], origin === 'authored' ? 'claudexor::claude=next' : 'openai/gpt-main', origin);
    }
});

test('a Light pick under Local Main protects windows on the saved network binding', async (t) => {
    const main = 'OUROBOROS_MODEL', light = 'OUROBOROS_MODEL_LIGHT', safety = 'OUROBOROS_MODEL_SAFETY';
    const vision = 'OUROBOROS_MODEL_VISION', win = MODEL_CONTEXT_KEY, route = 'openrouter::fixture/own-light';
    for (const { role, independent, choose } of [{ role: 'light' }, { role: 'safety' },
        { role: 'safety', independent: true }, { role: 'vision', independent: true, choose: true }]) {
        const ownSafety = independent && role === 'safety';
        const page = await mainPage(t, { USE_LOCAL_MAIN: true, LOCAL_MODEL_SOURCE: 'fixture/local',
            [light]: 'openrouter::fixture/proposed-light', [safety]: ownSafety ? 'openai::fixture/checker' : '',
            [vision]: 'openai::fixture/vision', [win]: { [role]: 64000 } }, { path: 'models/role/light',
            meta: { role_models_authored: [main, vision, ...(ownSafety ? [safety] : [])] } });
        await page.type(route);
        if (choose) {
            const window = page.container.querySelector('[data-model-role-context]');
            window.value = '48000';
            await window.fire('input', { target: window });
        }
        page.elsewhere(win, { [role]: 96000 });
        await readSettings(); // The second tab's save is visible to the shared reader while this draft is still dirty.
        await page.save();
        assert.deepEqual(page.server.values[win], { [role]: 96000, ...(choose && { light: 48000 }) }, role);
        if (!independent) {
            assert.equal(page.server.wire.length, 0, role);
            assert.match(page.result(), /manual window this source change would clear/);
        } else {
            assert.equal(page.server.wire.length, 1, role);
            const sent = page.server.wire[0];
            assert.equal(sent.if_unchanged[win], `${win}@1`);
            assert.equal(sent.if_unchanged[main], `${main}@0`);
            if (choose) {
                assert.equal(sent.role_options, 'light');
                assert.deepEqual(sent.settings[win], { light: 48000 });
            }
            assert.equal(page.server.values[light], route);
            assert.match(page.result(), /^Saved/);
        }
    }
});

test('a window typed beside a source move the form does not show goes out as chosen, also where another tab saved it', async (t) => {
    // Under Local Main an unsaved Light still follows Main's network Codex: any model saved here moves its source.
    const light = 'OUROBOROS_MODEL_LIGHT', win = MODEL_CONTEXT_KEY, route = 'openrouter::fixture/own-light';
    const page = await mainPage(t, { USE_LOCAL_MAIN: true, LOCAL_MODEL_SOURCE: 'fixture/local',
        [light]: 'openrouter::fixture/proposed-light', [win]: { light: 64000 } },
    { path: 'models/role/light', meta: { role_models_authored: ['OUROBOROS_MODEL'] } });
    await page.type(route);
    const window = page.container.querySelector('[data-model-role-context]');
    window.value = '96000';
    await window.fire('input', { target: window });
    page.elsewhere(win, { light: 96000 });
    await readSettings();
    await page.save();
    assert.equal(page.server.wire.length, 1, page.result());
    const [sent] = page.server.wire;
    assert.equal(sent.role_options, 'light');
    assert.deepEqual(sent.settings, { [light]: route, [win]: { light: 96000 } });
    assert.match(page.result(), /^Saved/);
});

test('a window typed again with its old number goes out as chosen on a source move the form does not show', async (t) => {
    const light = 'OUROBOROS_MODEL_LIGHT', win = MODEL_CONTEXT_KEY, route = 'openrouter::fixture/own-light';
    for (const typed of [true, false]) {
        const page = await mainPage(t, { USE_LOCAL_MAIN: true, LOCAL_MODEL_SOURCE: 'fixture/local',
            [light]: 'openrouter::fixture/proposed-light', [win]: { light: 64000 } },
        { path: 'models/role/light', meta: { role_models_authored: ['OUROBOROS_MODEL'] } });
        await page.type(route);
        const window = page.container.querySelector('[data-model-role-context]');
        for (const value of typed ? ['6400', '64000'] : []) {
            window.value = value;
            await window.fire('input', { target: window });
        }
        await page.save();
        assert.equal(page.server.wire.length, 1, page.result());
        const [sent] = page.server.wire;
        // A window nobody touched stays unsaid, and the writer clears it with the source it was saved for.
        assert.equal(sent.role_options, typed ? 'light' : undefined);
        assert.deepEqual(sent.settings, { [light]: route, ...(typed && { [win]: { light: 64000 } }) });
    }
});

test('a window typed on one source, moved to another and back keeps windowChosen on Save', async (t) => {
    const light = 'OUROBOROS_MODEL_LIGHT', win = MODEL_CONTEXT_KEY;
    const openrouter = 'openrouter::fixture/own-light', openai = 'openai::fixture/other-light';
    const page = await mainPage(t, { USE_LOCAL_MAIN: true, LOCAL_MODEL_SOURCE: 'fixture/local',
        [light]: 'openrouter::fixture/proposed-light', [win]: { light: 64000 } },
    { path: 'models/role/light', meta: { role_models_authored: ['OUROBOROS_MODEL'] } });
    await page.type(openrouter);
    const window = page.container.querySelector('[data-model-role-context]');
    window.value = '64000';
    await window.fire('input', { target: window });
    await page.type(openai);
    window.value = '96000';
    await window.fire('input', { target: window });
    await page.type(openrouter);
    assert.equal(window.value, '64000');
    await page.save();
    assert.equal(page.server.wire.length, 1, page.result());
    const [sent] = page.server.wire;
    assert.equal(sent.role_options, 'light');
    assert.deepEqual(sent.settings, { [light]: openrouter, [win]: { light: 64000 } });
});

test('mixing the source dropdown and model field keeps the latest typed window and never restores a stale one', async (t) => {
    const light = 'OUROBOROS_MODEL_LIGHT', win = MODEL_CONTEXT_KEY;
    const openrouter = 'openrouter::fixture/own-light', openai = 'openai::fixture/other-light';
    const page = await mainPage(t, { USE_LOCAL_MAIN: true, LOCAL_MODEL_SOURCE: 'fixture/local',
        [light]: 'openrouter::fixture/proposed-light', [win]: { light: 64000 } },
    { path: 'models/role/light', meta: { role_models_authored: ['OUROBOROS_MODEL'] } });
    await page.type(openai);
    await page.type(openrouter);
    const window = page.container.querySelector('[data-model-role-context]');
    window.value = '82000';
    await window.fire('input', { target: window });
    const sourceSelect = page.container.querySelector('[data-model-role-source]');
    sourceSelect.value = 'openai';
    await sourceSelect.fire('change', { target: sourceSelect });
    await settle();
    const modelAfter = page.container.querySelector('[data-model-role-model]');
    modelAfter.disabled = true;
    modelAfter.value = openrouter;
    await modelAfter.fire('input', { target: modelAfter });
    await settle();
    const windowAfter = page.container.querySelector('[data-model-role-context]');
    assert.equal(windowAfter.value, '82000');
    await page.save();
    assert.equal(page.server.wire.length, 1, page.result());
    const [sent] = page.server.wire;
    assert.equal(sent.role_options, 'light');
    assert.deepEqual(sent.settings, { [light]: openrouter, [win]: { light: 82000 } });
});

test('a same-named pin selected on the new source still travels with a later Local save', async (t) => {
    const main = 'OUROBOROS_MODEL', pins = MODEL_ACCOUNTS_KEY;
    const page = await mainPage(t, { [pins]: { main: 'work' }, LOCAL_MODEL_SOURCE: 'fixture/local' });
    await page.type('claudexor::claude=next');
    const account = page.container.querySelector('[data-model-role-account]');
    assert.equal(account.value || '', '');
    account.value = 'work';
    await account.fire('change', { target: account });
    const local = page.container.querySelector('[data-model-local]');
    local.checked = true;
    await local.fire('change', { target: local });
    await page.save();
    assert.equal(page.server.wire.length, 1);
    assert.equal(page.server.wire[0].role_options, 'main');
    assert.deepEqual(page.server.wire[0].settings, { [main]: 'claudexor::claude=next', USE_LOCAL_MAIN: true, [pins]: { main: 'work' } });
});

test('a deliberately reselected pin and window with the same values travel in one scoped source write', async (t) => {
    const main = 'OUROBOROS_MODEL', pins = MODEL_ACCOUNTS_KEY, windows = MODEL_CONTEXT_KEY;
    const page = await mainPage(t, { [pins]: { main: 'work' }, [windows]: { main: 64000 } });
    await page.type('claudexor::claude=next');
    const account = page.container.querySelector('[data-model-role-account]');
    assert.equal(account.value || '', '');
    account.value = 'work';
    await account.fire('change', { target: account });
    const window = page.container.querySelector('[data-model-role-context]');
    assert.equal(window.value || '', '');
    window.value = '64000';
    await window.fire('input', { target: window });
    await page.save();
    assert.equal(page.server.wire.length, 1);
    assert.equal(page.server.wire[0].role_options, 'main');
    assert.deepEqual(page.server.wire[0].settings, { [main]: 'claudexor::claude=next', [pins]: { main: 'work' }, [windows]: { main: 64000 } });
    assert.deepEqual(settingsReadSnapshot()[pins], { main: 'work' });
    assert.deepEqual(settingsReadSnapshot()[windows], { main: 64000 });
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

test('Light keeps Fast across models on one key and clears only its own on another', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY, light = 'OUROBOROS_MODEL_LIGHT';
    const connections = [apiKey('openai@one'), apiKey('openai@two')];
    for (const connection of ['one', 'two']) {
        const page = await mainPage(t, { [light]: 'openai@one::vendor::a', [MODEL_CONTEXT_KEY]: {},
            [key]: { main: 'fast', light: 'fast' } }, { path: 'models/role/light', meta: { connections } });
        const next = `openai@${connection}::vendor::b`, moved = connection === 'two';
        await page.type(moved ? next : 'vendor::b');
        await page.save();
        assert.deepEqual(lightPost(page).settings, { [light]: next, ...(moved && { [key]: { light: '' } }) });
        assert.equal(lightPost(page).precondition.connection, moved ? undefined : connections[0].revision);
        assert.deepEqual(page.server.values[key], { main: 'fast', light: moved ? '' : 'fast' });
    }
});

test('a refresh or a guarded retry cannot replace the API revision shown for Main with Fast', async (t) => {
    const original = apiKey('openai@one');
    for (const refresh of [false, true]) {
        const page = await mainPage(t, { OUROBOROS_MODEL: 'openai@one::a', [MODEL_ACCOUNTS_KEY]: {},
            [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'fast' } }, { meta: { connections: [original] } });
        await page.type('b');
        page.server.meta.connections = [apiKey(original.id, 'b')];
        if (refresh) await readSettings();
        await page.save();
        assert.deepEqual(page.server.wire.map(post => post.if_unchanged.connection), refresh ? [] : [original.revision]);
        assert.match(page.result(), /API key changed/);
        assert.ok(page.handle.unsaved());
        assert.equal(page.server.values.OUROBOROS_MODEL, 'openai@one::a');
    }
});

test('Fast on blank Safety uses the displayed Light key and refuses an incomplete connection list', async (t) => {
    const key = apiKey('openai');
    for (const [shown, fresh, saved] of [[[key], [key], true], [[], [key], false], [[key], [{ ...key, revision: undefined }], false],
        [undefined, [key], false], [[key], undefined, false], [undefined, undefined, false]]) {
        const page = await mainPage(t, {}, { path: 'models/role/safety', meta: { connections: shown, role_fast_withheld: [] } });
        await pickTier(page, 'fast');
        page.server.meta.connections = fresh;
        await page.save();
        assert.deepEqual(page.server.wire.map(post => post.if_unchanged.connection), saved ? [shown?.[0].revision] : []);
        if (saved) assert.equal(page.server.wire[0].role_fast, 'safety');
        assert.equal(page.handle.unsaved(), !saved);
    }
});

test('a replacement fallback drops Fast unless picked again, even when the final array compares equal', async (t) => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', key = MODEL_PROCESSING_PREFERENCES_KEY;
    const connections = [apiKey('openai@one'), apiKey('openai@two'), apiKey('openai@three')];
    for (const again of [false, true]) {
        const page = await mainPage(t, { [chain]: 'openai@one::a, openai@two::b',
            [key]: { main: 'economy', fallback: ['fast', 'fast'] }, [MODEL_CONTEXT_KEY]: {} },
            { path: 'models/role/fallback/1', meta: { connections, role_fast_withheld: [] } });
        await page.type('openai@three::a');
        assert.equal(shownTier(page)[0], '');
        if (again) await pickTier(page, 'fast');
        await page.save();
        assert.deepEqual(page.server.posts.map(post => post.settings), [{ [chain]: 'openai@three::a, openai@two::b',
            [key]: { fallback: [again ? 'fast' : '', 'fast'] } }]);
        assert.equal(page.server.wire[0].role_options, 'fallback');
        assert.deepEqual(page.server.wire[0].fallback_from, [0, 1]);
        assert.equal(page.server.wire[0].role_fast, again ? 'fallback:0' : undefined);
        assert.equal(page.server.posts[0].precondition.connection, connections[again ? 2 : 1].revision);
        assert.equal(page.server.values[key].main, 'economy');
    }
});

test('replacing one fallback with its neighbour on the same key preserves both positions', async t => {
    const chain = 'OUROBOROS_MODEL_FALLBACKS', key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await mainPage(t, { [chain]: 'openai::a, openai::b', [key]: { fallback: ['fast', 'fast'] }, [MODEL_CONTEXT_KEY]: {} },
        { path: 'models/role/fallback/1', meta: { connections: [apiKey('openai')], role_fast_withheld: ['fallback:0'] } });
    await page.type('b');
    await page.save();
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [chain]: 'openai::b, openai::b' }]);
    assert.deepEqual(page.server.wire[0].fallback_from, [0, 1]);
    assert.equal(page.server.wire[0].role_fast, undefined);
    assert.equal(page.handle.unsaved(), false, page.result());
});

test('Fast picked on a new key during an earlier Fast Save is a new scoped choice', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const connections = [apiKey('openai@one'), apiKey('openai@two'), apiKey('openai@three')];
    for (const slot of ['main', 'fallback']) {
        const chain = slot === 'fallback', route = chain ? 'OUROBOROS_MODEL_FALLBACKS' : 'OUROBOROS_MODEL';
        const page = await mainPage(t, { [route]: chain ? 'openai@one::a, openai@three::c' : 'openai@one::a',
            [key]: { light: 'fast', ...(chain && { fallback: ['', 'fast'] }) }, [MODEL_ACCOUNTS_KEY]: {}, [MODEL_CONTEXT_KEY]: {} },
            { path: chain ? 'models/role/fallback/1' : 'models/role/main', meta: { connections, role_fast_withheld: [] } });
        const reply = holdNext(page, 'POST', chain ? '/api/settings' : '/api/owner/safety-model');
        t.after(reply.resolve);
        await pickTier(page, 'fast');
        await page.save();
        await page.type('openai@two::a');
        assert.equal(shownTier(page)[0], '');
        await pickTier(page, 'fast');
        reply.resolve();
        await settle();
        assert.ok(page.handle.unsaved());
        await page.save();
        const sent = chain ? page.server.posts : page.server.checker;
        assert.deepEqual(sent.map(post => post.precondition.connection), connections.slice(0, 2).map(row => row.revision));
        assert.equal(page.server.wire[1].role_options, slot);
        assert.deepEqual(sent[1].settings, { [route]: chain ? 'openai@two::a, openai@three::c' : 'openai@two::a',
            [key]: { [slot]: chain ? ['fast', 'fast'] : 'fast' } });
        assert.equal(page.server.values[key].light, 'fast');
        assert.equal(sent[1].precondition[key], `${key}@1`);
    }
});

test('a retained fallback draft keeps its original destination revision after the first Save lands', async (t) => {
    const one = apiKey('openai@one'), two = apiKey('openai@two');
    const page = await mainPage(t, { OUROBOROS_MODEL_FALLBACKS: 'openai@one::a', [MODEL_CONTEXT_KEY]: {} },
        { path: 'models/role/fallback/1', meta: { connections: [one, two], role_fast_withheld: [] } });
    const reply = holdNext(page, 'POST');
    t.after(reply.resolve);
    await pickTier(page, 'fast');
    await page.save();
    await page.type('openai@two::b');
    await pickTier(page, 'fast');
    page.server.meta.connections = [one, apiKey(two.id, 'b')];
    reply.resolve();
    await settle();
    await readSettings();
    await page.save();
    assert.deepEqual(page.server.wire.map(post => post.if_unchanged.connection), [one.revision]);
    assert.match(page.result(), /API key changed/);
    assert.ok(page.handle.unsaved());
});

test('a fallback Local change resets Fast across the chain while preserving Flex', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await mainPage(t, { [key]: { fallback: ['fast', 'economy', 'fast'] } }, { path: 'models/role/fallback/2' });
    const local = page.container.querySelector('[data-model-local]');
    local.checked = true;
    await local.fire('change', { target: local });
    assert.equal(page.container.querySelector('[data-fast-reset]').hidden, false);
    await readSettings();
    assert.match(page.container.querySelector('[data-fast-reset]').textContent, /Fast.*other models/);
    await page.save();
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ USE_LOCAL_FALLBACK: true,
        [key]: { fallback: ['', 'economy', ''] } }]);
    assert.deepEqual(page.server.posts[0].precondition, Object.fromEntries(FALLBACK_KEYS.map(name => [name, `${name}@0`])));
});

test('an old fallback Local switch cannot clear a newer Fast on a different row', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await mainPage(t, { [key]: { fallback: ['fast', ''] } }, { path: 'models/role/fallback/1' });
    const local = page.container.querySelector('[data-model-local]');
    local.checked = true;
    await local.fire('change', { target: local });
    page.elsewhere(key, { fallback: ['fast', 'fast'] });
    await page.save();
    assert.deepEqual(page.server.wire, []);
    assert.match(page.result(), /fallbacks changed/);
    assert.ok(page.handle.unsaved());
});

test('a stale Fast pick on a blank role cannot follow a new payer, even through Light', async (t) => {
    const page = await mainPage(t, { OUROBOROS_MODEL_LIGHT: '' }, { path: 'models/role/safety' });
    await pickTier(page, 'fast');
    page.elsewhere('OUROBOROS_MODEL', 'openai::changed');
    await page.save();
    assert.deepEqual(page.server.wire, []);
    assert.match(page.result(), /another source/);
    assert.ok(page.handle.unsaved());
});

test('a stale Main change cannot erase Fast just chosen for an empty follower', async (t) => {
    const page = await mainPage(t);
    await page.type('openai::next');
    page.elsewhere(MODEL_PROCESSING_PREFERENCES_KEY, { vision: 'fast' });
    await readSettings();
    await page.save();
    assert.deepEqual(page.server.wire, []);
    assert.match(page.result(), /Fast.*reset/);
    assert.ok(page.handle.unsaved());
});

test('an older reset cannot clear Fast chosen in another window on the same new route', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await mainPage(t, { OUROBOROS_MODEL: 'openai@one::a', [MODEL_ACCOUNTS_KEY]: {}, [key]: { main: 'fast' } });
    await page.type('openai@two::b');
    page.elsewhere('OUROBOROS_MODEL', 'openai@two::b');
    await page.save();
    assert.deepEqual(page.server.wire, []);
    assert.match(page.result(), /another source/);
    assert.ok(page.handle.unsaved());
});

test('typing past a Main save cannot clear Fast picked again for Vision after that save reset it', async (t) => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await mainPage(t, { OUROBOROS_MODEL: 'openai@one::a', [MODEL_ACCOUNTS_KEY]: {}, [key]: { vision: 'fast' } });
    const reply = holdNext(page, 'POST', '/api/owner/safety-model');
    t.after(reply.resolve);
    await page.type('openai@two::b');
    await page.save();
    await page.type('openai@three::c');
    reply.resolve();
    await settle();
    assert.equal(page.server.values.OUROBOROS_MODEL, 'openai@two::b');
    assert.equal(page.server.checker[0].precondition.OUROBOROS_MODEL_VISION, 'OUROBOROS_MODEL_VISION@0');
    // Model the writer's implicit reset and the other window choosing Fast again before this window saves.
    page.elsewhere(key, {});
    page.elsewhere(key, { vision: 'fast' });
    await readSettings();
    await page.save();
    assert.equal(page.server.wire.length, 1);
    assert.match(page.result(), /Fast.*reset/);
});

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

const remoteMainModel = 'claudexor@orchard::nimbus=nimbus-large';
const remoteMainValues = (pin) => ({ OUROBOROS_MODEL: remoteMainModel, OUROBOROS_MODEL_LIGHT: '',
    [MODEL_ACCOUNTS_KEY]: { main: pin }, [MODEL_PROCESSING_PREFERENCES_KEY]: { main: 'ultrafast' } });
const heldMain = (t, pin = '', meta = {}) => mainPage(t, remoteMainValues(pin), {
    meta: { role_fast_withheld: [], main_ultrafast_withheld: true, ...meta },
    routes: [
        ['/api/engine-connections', async () => response({ connections: [{ name: 'orchard', label: 'Garden',
            observation: { state: 'connected' }, trusted: true, trusted_store: 'store' }] })],
        ['/api/engine-connections/orchard/catalog', async () => response({ store_id: 'store', sources: [{
            id: 'nimbus', label: 'Nimbus', credentialHarness: 'nimbus', processingPreferences: ['standard', 'fast', 'ultrafast'],
            account_tiers: [{ profile_id: 'chosen', fingerprint: 'profile', modes: { 'nimbus-large': ['ultrafast'] } }],
        }] })],
    ],
});

test('remote Main Ultrafast stays off in Models and inherited Safety until confirmed', async t => {
    const meta = { role_fast_withheld: [], main_ultrafast_withheld: true };
    const page = await open(t, 'models', { values: remoteMainValues('chosen'), meta });
    const safety = () => inside(page.container.querySelector('[data-setting-row="models:safety"]'), '[data-row-value]').textContent;
    assert.match(page.container.querySelector('.models-main-meta').textContent, /Route default · Ultrafast needs confirmation/);
    assert.doesNotMatch(safety(), /Ultrafast/);
    meta.main_ultrafast_withheld = false;
    await readSettings();
    assert.match(safety(), /Ultrafast/);
});

for (const pin of ['', 'chosen']) test(`remote Main Ultrafast can be confirmed in place for ${pin || 'Auto'}`, async t => {
    const page = await heldMain(t, pin), key = MODEL_PROCESSING_PREFERENCES_KEY;
    const note = page.container.querySelector('[data-fast-reset]');
    assert.deepEqual(shownTier(page), ['withheld', 'Ultrafast · inactive']);
    assert.match(note.textContent, /Ultrafast needs confirmation.*choose Ultrafast again.*Route default/);
    page.ctx.ask = async () => false;
    await pickTier(page, 'ultrafast');
    await page.save();
    assert.deepEqual(shownTier(page), ['withheld', 'Ultrafast · inactive']);
    assert.deepEqual(page.server.wire, []);
    page.ctx.ask = async question => { page.asked.push(question); return true; };
    await pickTier(page, 'ultrafast');
    const endpoint = '/api/owner/safety-model', write = page.routes.get(endpoint);
    page.routes.set(endpoint, async (url, init) => {
        const result = await write(url, init);
        page.server.meta.main_ultrafast_withheld = false;
        return result;
    });
    await page.save();
    assert.deepEqual(page.asked.map(q => q.title), ['Ultrafast for Main']);
    assert.equal(page.server.wire.length, 1, page.result());
    const { role_options, role_fast, settings, if_unchanged: conditions } = page.server.wire[0];
    assert.deepEqual([role_options, role_fast, settings], ['main', undefined, { [key]: { main: 'ultrafast' } }]);
    assert.deepEqual(JSON.parse(conditions.ultrafast), [remoteMainModel, false, pin, ...(pin ? ['store', 'profile', 'listed'] : ['', ''])]);
    for (const field of ['OUROBOROS_MODEL', 'USE_LOCAL_MAIN', MODEL_ACCOUNTS_KEY, key]) assert.equal(conditions[field], field + '@0');
    assert.equal(page.handle.unsaved(), false, page.result());
    assert.equal(note.hidden, true);
    assert.equal(shownTier(page)[0], 'ultrafast');
});

test('a retained Main tier, a window edit and a reset never confirm the old remote choice', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await heldMain(t, '', { retained_tier: { tier: 'standard', launch: { main: 'ultrafast' }, chosen: ['main'] } });
    await typeWindow(page, '64000');
    await page.save();
    assert.deepEqual(page.server.wire[0].settings, { [MODEL_CONTEXT_KEY]: { main: 64000 } });
    assert.equal(shownTier(page)[0], 'withheld');
    await pickTier(page, '');
    await page.save();
    assert.deepEqual(page.asked, []);
    assert.equal(page.server.wire[1].settings[key].main, '');
    for (const sent of page.server.wire) assert.equal(sent.if_unchanged.ultrafast, undefined);
});

test('a stale recipient or a lost reply cannot confirm an unchanged remote Main declaration', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const stale = await heldMain(t);
    await pickTier(stale, 'ultrafast');
    stale.elsewhere(key, { main: 'ultrafast' });  // the tier token covers a change behind the same engine name
    await stale.save();
    assert.deepEqual(stale.server.wire, []);
    assert.equal(stale.handle.unsaved(), true);
    const lost = await heldMain(t);
    await pickTier(lost, 'ultrafast');
    lost.routes.set('/api/owner/safety-model', async () => response({ error: 'reply lost' }, 502));
    await lost.save();
    assert.match(lost.result(), /^Save not confirmed/);
    lost.elsewhere(key, { main: 'ultrafast' });
    await readSettings();
    assert.equal(modelWritePending('models/role/main'), true);
    assert.equal(lost.handle.unsaved(), true);
});

for (const late of [false, true]) test(`remote Main Ultrafast confirmed elsewhere after a lost reply (${late ? 'late' : 'immediate'} GET)`, async t => {
    const page = await heldMain(t);
    const confirmElsewhere = () => {
        page.elsewhere(MODEL_PROCESSING_PREFERENCES_KEY, { main: 'ultrafast' });
        page.server.meta.main_ultrafast_withheld = false;
    };
    await pickTier(page, 'ultrafast');
    page.routes.set('/api/owner/safety-model', async () => {
        if (!late) confirmElsewhere();
        return response({ error: 'reply lost' }, 502);
    });
    await page.save();
    if (late) {
        assert.match(page.result(), /^Save not confirmed/);
        confirmElsewhere();
        await readSettings();
    }
    assert.equal(page.result(), 'Current choice confirmed. The Save reply was lost.');
    assert.equal(modelWritePending('models/role/main'), false);
    assert.equal(page.handle.unsaved(), false);
});

test('a remote Main receipt cannot confirm Ultrafast if the following read still withholds it', async t => {
    const page = await heldMain(t);
    await pickTier(page, 'ultrafast');
    await page.save();  // the map token advanced, but its proof did not land
    assert.match(page.result(), /Ultrafast was not confirmed/);
    assert.equal(page.handle.unsaved(), true);
    await page.press(page.container.querySelector('[data-editor-discard]'));
    assert.equal(shownTier(page)[0], 'withheld');
    await pickTier(page, 'fast');
    await page.save();
    const sent = page.server.wire[1];
    assert.equal(sent.if_unchanged.ultrafast, undefined);
    assert.equal(sent.role_fast, 'main');
    assert.equal(sent.settings[MODEL_PROCESSING_PREFERENCES_KEY].main, 'fast');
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
    // The fixture still holds a window at the removed second position. Retire that stale entry in the same save.
    assert.deepEqual(network.server.posts.map((post) => post.settings), [{ [key]: 'moonshotai/kimi',
        USE_LOCAL_FALLBACK: false, [MODEL_CONTEXT_KEY]: { fallback: [0] } }]);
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
    assert.deepEqual(page.server.posts.map(post => post.settings), [{ [lane]: true, [LOCAL_ONLY]: true },
        { [chain]: 'openai::gpt-replacement', [MODEL_CONTEXT_KEY]: { fallback: [0] } }]);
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
    const page = await mainPage(t, { [role]: 'openai::vision-before', [tiers]: { vision: 'standard' } },
        { path, meta: { connections: [apiKey('openai')], role_fast_withheld: [] } });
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
    const path = 'tools/journalbox';
    let visible = path;
    const page = await open(t, path, { onScreen: (candidate) => candidate === visible });
    page.routes.set('/api/mcp/sign-in', async () => response({ ok: false, server: 'journalbox', code: 'MCP_UNAVAILABLE', reason: 'not_sent', error: words, detail }));
    page.routes.set('/api/mcp/test', async () => response({ ok: false, error: unusable }));
    const message = () => page.container.querySelector('[data-mcp-message]');
    const step = () => page.container.querySelector('[data-mcp-sign-in-result="begin"]');  // beside the sign-in pressed
    const raw = (node) => node.querySelector('.ui-result-details')?.textContent;

    const card = page.container.querySelector('[data-mcp-card]');
    const begin = card.querySelectorAll('[data-mcp-sign-in-action]').find((node) => node.dataset.mcpSignInAction === 'begin');
    await card.querySelector('[data-mcp-sign-in]').fire('click', { target: begin });
    await settle();
    assert.deepEqual([step()._text, step().dataset.tone, raw(step())], [words, 'warn', detail]);
    assert.equal(message()._text || '', '', 'the line beside Save stays for Save and Test');
    assert.deepEqual(exposed(page.container), []);

    const transport = page.container.querySelector('[data-mcp-field="transport"]');
    transport.value = 'sse';
    await transport.fire('input');  // the form is drawn again
    await settle();
    assert.ok(page.container.querySelector('[data-mcp-card]') !== card, 'a real redraw');
    assert.deepEqual([step()._text, raw(step())], [words, detail], 'the redraw keeps the words and their Details');
    assert.deepEqual(exposed(page.container), []);

    await page.container.querySelector('[data-mcp-test]').fire('click');
    await settle();
    assert.deepEqual([message()._text, message().dataset.tone, raw(message())], ['Test failed.', 'danger', unusable]);
    assert.deepEqual(exposed(page.container), []);

    page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, servers: [{ id: 'journalbox', enabled: true, tool_count: 0,
        listed_at: '', last_error: unusable, latest_attempt: { ok: false, at: '2026-11-26T00:00:00Z', error: unusable },
        sign_in: { state: 'sign_in_required', reason: 'expired' } }] }));
    await refreshStatus();
    const facts = page.container.querySelector('[data-mcp-facts]');
    const listingDetails = facts.querySelector('details');
    assert.ok(listingDetails.classList.contains('ui-disclosure'));
    assert.equal(listingDetails.querySelector('summary')._text, 'Details');
    assert.equal(listingDetails.querySelector('pre[data-i18n-skip]')._text, unusable, 'the listing error remains literal under Details');
    assert.ok(!listingDetails.hasAttribute('open'), 'the diagnosis starts collapsed');
    assert.deepEqual(exposed(page.container), []);

    visible = 'tools';
    const list = new NodeStub();
    const handle = settingsPageFor('tools').mount(list, { path: 'tools', ctx: page.ctx });
    t.after(() => handle.unmount());
    await settle();
    // A sign-in starts from the saved settings: with the typed transport still unsaved the head's press is refused.
    const signIn = () => list.fire('click', { target: head(list, 'journalbox').querySelector('[data-entry-sign-in]') });
    await signIn();
    await settle();
    const result = list.querySelector('[data-entry-result]');
    assert.deepEqual([result._text, result.dataset.tone], ['Save or discard changes first. Account actions use the saved settings.', 'warn']);
    visible = path;
    await page.container.querySelector('[data-editor-discard]').fire('click');
    await settle();
    visible = 'tools';
    await signIn();
    await settle();
    assert.deepEqual([result._text, raw(result)], [words, detail]);
    assert.deepEqual(exposed(list), []);
    await refreshStatus();  // the list paints its heads again
    assert.deepEqual(exposed(list), []);
    assert.ok(!page.calls.includes('/api/ui/i18n/missing'));
});

// One server's way back (mcp_recovery.js): the page a room's message opens, its status after a failed read, its sign-in,
// and what a finished sign-in or a Refresh confirms. Fictional servers and addresses only; nothing reaches a provider.
const NOTES = { id: 'new', name: 'Notes', enabled: true, transport: 'streamable_http', url: 'https://mcp.example.test/notes' };
const openArchive = (t) => open(t, 'tools/archive', { values: { MCP_SERVERS: [{ ...NOTES, id: 'archive' }] },
    status: statusOfArchive({ sign_in: { state: 'sign_in_required', reason: 'expired' } }) });
const statusOfArchive = (row) => () => response({ enabled: true, sdk_available: true, servers: [{ id: 'archive', enabled: true, tool_count: 3,
    listed_at: new Date().toISOString(), transport: 'streamable_http', sign_in_supported: true, ...row }] });
// A step of a server's sign-in stands in its slot; the one the server waits for is the button of the page's lead (mcp_mend.js).
const action = (root, name) => (root.closest('[data-mcp-card]') || root).querySelectorAll('[data-mcp-sign-in-action]')
    .find((node) => node.dataset.mcpSignInAction === name) || null;
const pressStep = (slot, name) => { const target = action(slot, name); return (target.closest('[data-mcp-lead]') ? target : slot).fire('click', { target }); };

test('a server whose ID is new keeps its own page, Add has an address no ID can take, and a page without its server leads to the list', async (t) => {
    const page = await open(t, 'tools/new', { values: { MCP_SERVERS: [{ ...NOTES, id: 'archive' }, NOTES] },
        status: statusOfArchive({ sign_in: { state: 'sign_in_required', reason: 'expired' } }) });
    const card = page.container.querySelector('[data-mcp-card]');
    assert.equal(card.dataset.entryId, 'new', 'the saved server, not Add\'s empty form');
    assert.equal(card.querySelector('[data-mcp-field="name"]').getAttribute('value'), 'Notes');
    assert.equal(settingsPageFor('tools/new').title('tools/new'), 'Notes');
    assert.equal(settingsPageFor('tools/+new').title('tools/+new'), 'New server');

    const list = new NodeStub();
    const handle = settingsPageFor('tools').mount(list, { path: 'tools', ctx: page.ctx });
    t.after(() => handle.unmount());
    await settle();
    await list.fire('click', { target: head(list, 'new').querySelector('[data-entry-open]') });
    await list.fire('click', { target: list.querySelector('[data-tools-add]') });
    assert.deepEqual(page.opened, ['tools/new', 'tools/+new']);

    // Add's form: a typed ID that a saved server holds takes none of that server's status or sign-in.
    const add = new NodeStub();
    const adding = await settingsPageFor('tools/+new').mount(add, { path: 'tools/+new', row: '', ctx: page.ctx });
    t.after(() => adding.unmount());
    await settle();
    const form = add.querySelector('[data-mcp-card]');
    assert.equal(form.dataset.entryId, undefined, 'no saved server');
    await typeInto(form.querySelector('[data-mcp-field="id"]'), 'archive');
    await refreshStatus();
    assert.equal(add.querySelector('[data-mcp-state]'), null);
    assert.equal(add.querySelector('[data-mcp-sign-in]').hidden, true);
    assert.equal(add.querySelector('[data-mcp-sign-in-action]'), null);

    const gone = new NodeStub();
    const missing = await settingsPageFor('tools/local_files').mount(gone, { path: 'tools/local_files', row: '', ctx: page.ctx });
    t.after(() => missing.unmount());
    await settle();
    assert.equal(gone.querySelector('.settings-page-lead').textContent, 'This server is no longer on the list.');
    await gone.fire('click', { target: gone.querySelector('[data-mcp-to-list]') });
    assert.equal(page.opened.at(-1), 'tools');
    assert.deepEqual(page.server.posts, []);
});

test('while the MCP status cannot be read the page and the list say so with Retry, offer no step an old read made, and Retry reads afresh', async (t) => {
    const path = 'tools/archive';
    const page = await openArchive(t);
    const good = page.routes.get('/api/mcp/status');
    const statusReads = () => page.calls.filter((url) => url === '/api/mcp/status').length;
    const state = () => page.container.querySelector('[data-mcp-state]');
    const retry = () => page.container.querySelector('[data-mcp-status-retry]');
    const slot = () => page.container.querySelector('[data-mcp-sign-in]');
    const waits = 'Stopped · the sign-in expired';
    assert.equal(state().textContent, waits);
    assert.deepEqual([retry().hidden, slot().hidden, action(slot(), 'begin').textContent], [true, false, 'Sign in again']);

    page.routes.set('/api/mcp/status', () => response({ error: 'unavailable' }, 503));
    await refreshStatus();
    assert.deepEqual([state().textContent, state().dataset.tone, retry().hidden], ['MCP status unavailable', 'warn', false]);
    assert.deepEqual([slot().hidden, action(slot(), 'begin').hidden], [true, true], 'no Sign in drawn from the read before');

    const list = new NodeStub();
    const handle = settingsPageFor('tools').mount(list, { path: 'tools', ctx: page.ctx });
    t.after(() => handle.unmount());
    await settle();
    const listRetry = () => list.querySelector('[data-mcp-status-retry]');
    assert.equal(list.querySelector('[data-mcp-global]').textContent, 'MCP status unavailable');
    assert.deepEqual([listRetry().hidden, head(list, 'archive').querySelector('[data-entry-sign-in]')], [false, null]);

    // A read already on its way is not joined: Retry asks again, and the older answer lands on nothing.
    const late = deferred();
    page.routes.set('/api/mcp/status', () => late.promise);
    void refreshStatus({ join: true });
    await settle();
    const before = statusReads();
    page.routes.set('/api/mcp/status', good);
    await page.press(retry());
    assert.equal(statusReads(), before + 1, 'Retry starts its own read');
    assert.equal(state().textContent, waits);
    assert.deepEqual([retry().hidden, slot().hidden, action(slot(), 'begin').textContent, action(slot(), 'begin').hidden], [true, false, 'Sign in again', false]);
    assert.deepEqual([listRetry().hidden, head(list, 'archive').querySelector('[data-entry-sign-in]').textContent], [true, 'Sign in again']);
    late.resolve(response({}, 503));
    await settle();
    assert.equal(state().textContent, waits, 'the read Retry replaced draws nothing');

    // The list's Retry reads afresh too; a page mounted while the status cannot be read draws no sign-in at all.
    page.routes.set('/api/mcp/status', () => response({}, 503));
    await refreshStatus();
    const failedAgain = statusReads();
    page.routes.set('/api/mcp/status', good);
    await list.fire('click', { target: listRetry() });
    await settle();
    assert.equal(statusReads(), failedAgain + 1);
    assert.equal(listRetry().hidden, true);
    page.routes.set('/api/mcp/status', () => response({}, 503));
    await refreshStatus();
    page.handle.unmount();
    const fresh = new NodeStub();
    const reopened = await settingsPageFor(path).mount(fresh, { path, row: '', ctx: page.ctx });
    t.after(() => reopened.unmount());
    await settle();
    assert.equal(fresh.querySelector('[data-mcp-state]').textContent, 'MCP status unavailable');
    assert.deepEqual([fresh.querySelector('[data-mcp-sign-in]').hidden, fresh.querySelector('[data-mcp-sign-in-action]')], [true, null]);
    assert.equal(fresh.querySelector('[data-mcp-status-retry]').hidden, false);
    assert.deepEqual(page.server.posts, []);
});

for (const endpoint of ['/api/settings', '/api/mcp/status']) test(`503 from ${endpoint} holds sign-in, keeps the open form, and retries afresh`, async (t) => {
    const path = 'tools/notes';
    const page = await open(t, path, { values: { MCP_SERVERS: [{ ...NOTES, id: 'notes' }] } });
    page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, servers: [{ id: 'notes', enabled: true,
        tool_count: 0, sign_in_supported: true, sign_in: { state: 'sign_in_required', reason: 'expired' } }] }));
    await refreshStatus();
    const healthy = page.routes.get(endpoint);
    const slot = page.container.querySelector('[data-mcp-sign-in]');
    const details = slot.querySelector('details');
    const pasted = slot.querySelector('[data-mcp-sign-in-returned]');
    const finish = action(slot, 'complete');
    details.setAttribute('open', '');
    pasted.value = 'https://example.test/provider-return?state=fixture&code=fixture';
    const state = page.container.querySelector('[data-mcp-state]');
    const retry = page.container.querySelector('[data-mcp-status-retry]');

    page.routes.set(endpoint, () => response({}, 503));
    page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
    await settle();
    const issue = endpoint === '/api/settings' ? 'The MCP server settings could not be read.' : 'MCP status unavailable';
    assert.deepEqual([state.textContent, retry.hidden, finish.hidden], [issue, false, true]);
    assert.equal(action(slot, 'begin').hidden, true);
    assert.equal(slot.hidden, false, 'the open Sign-in options and pasted text remain mounted');
    await slot.fire('click', { target: finish });
    assert.ok(!page.calls.includes('/api/mcp/sign-in'), 'even a press queued before the repaint is refused');

    const count = () => page.calls.filter((url) => url === endpoint).length;
    const before = count();
    page.routes.set(endpoint, healthy);
    await page.press(retry);
    assert.equal(count(), before + 1);
    assert.deepEqual([retry.hidden, finish.hidden], [true, false]);
    assert.equal(slot.querySelector('[data-mcp-sign-in-returned]'), pasted, 'the same field keeps the one-time address');
    assert.match(pasted.value, /code=fixture$/);
    assert.equal(slot.querySelector('details'), details);
    assert.deepEqual(page.server.posts, []);
});

test('a server\'s sign-in says its state: signed in keeps Sign in again beside Sign out, one the server waits for is the lead\'s, signing out is no need, a server that is off waits', async (t) => {
    const path = 'tools/archive';
    const page = await openArchive(t);
    const slot = () => page.container.querySelector('[data-mcp-sign-in]');
    const lead = () => ['[data-mcp-state]', '[data-mcp-lead-act]'].map((part) => page.container.querySelector(part)).map((node) => (node.hidden ? '' : node.textContent));
    assert.deepEqual([lead(), slot().querySelector('[data-mcp-sign-in-fact]')], [['Stopped · the sign-in expired', 'Sign in again'], null], 'said once, with its one button');
    const view = () => ({ fact: slot().querySelector('[data-mcp-sign-in-fact]')?.textContent ?? null,
        actions: slot().querySelectorAll('[data-mcp-sign-in-action]').map((node) => [node.dataset.mcpSignInAction, node.textContent]),
        details: Boolean(slot().querySelector('details')), blocked: slot().querySelector('[data-mcp-sign-in-blocked]')?.textContent || '' });
    const list = new NodeStub();
    const handle = settingsPageFor('tools').mount(list, { path: 'tools', ctx: page.ctx });
    t.after(() => handle.unmount());
    await settle();
    const headSignIn = () => head(list, 'archive').querySelector('[data-entry-sign-in]')?.textContent || '';
    const show = async (row) => { page.routes.set('/api/mcp/status', statusOfArchive(row)); await refreshStatus(); };

    await show({ sign_in: { state: 'signed_in' } });
    assert.deepEqual(view(), { fact: 'Signed in', actions: [['begin', 'Sign in again'], ['sign_out', 'Sign out'], ['complete', 'Finish sign-in']],
        details: true, blocked: '' }, 'its Sign-in options stay: a provider that registers no apps needs the client ID there');
    assert.equal(headSignIn(), '', 'nothing waits for the owner');
    await show({ sign_in: { state: 'signed_in', reason: 'insufficient_scope', required_scope: 'notes.write' } });
    assert.deepEqual([lead(), view()], [['Signed in; a call needs more access', 'Sign in again'],
        { fact: null, actions: [['sign_out', 'Sign out'], ['complete', 'Finish sign-in']], details: true, blocked: '' }]);
    assert.equal(slot().querySelector('details').querySelector('code').textContent, 'notes.write');
    assert.equal(headSignIn(), 'Sign in again');
    await show({ sign_in: { state: 'sign_in_required', reason: 'signed_out' } });
    assert.deepEqual(view(), { fact: 'Signed out', actions: [['begin', 'Sign in'], ['complete', 'Finish sign-in']], details: true, blocked: '' });
    assert.deepEqual([lead()[1], headSignIn()], ['', ''], 'signing out on purpose is the owner\'s choice, not a need');
    await show({ sign_in: { state: 'sign_in_required', reason: 'not_signed_in' } });
    assert.deepEqual([lead(), headSignIn()], [['Sign-in needed: not signed in yet', 'Sign in'], 'Sign in'], 'a first one is no "again"');

    // Its headers carry its key: no sign-in row, where to mend it instead. A call that got no answer is a fact with its why.
    await show({ sign_in_supported: false, sign_in: { state: 'sign_in_required', reason: 'expired' }, auth_configured: true,
        latest_call: { ok: false, code: 'MCP_AUTH_REQUIRED', method: 'search_notes', at: '2026-12-20T10:05:00Z', since: '2026-12-20T10:00:00Z' } });
    assert.equal(view().fact, null);
    assert.match(slot().querySelector('[data-mcp-fix]').textContent, /goes in its address or in a header under More: add or replace it, Save, then press Test\.$/);
    assert.equal(headSignIn(), '');
    assert.deepEqual(lead(), ['Stopped · the server asked for a sign-in', 'Reconnect']);
    const facts = page.container.querySelector('[data-mcp-facts]');
    assert.match(facts.textContent, /not answered since .* · the server asked for a sign-in/);
    assert.equal(facts.querySelector('pre[data-i18n-skip]')._text, 'MCP_AUTH_REQUIRED', 'the code stays under Details');

    // Switched off, its sign-in waits and says why; nothing to press.
    page.server.values.MCP_SERVERS[0].enabled = false;
    page.server.tokens.MCP_SERVERS = (page.server.tokens.MCP_SERVERS || 0) + 1;
    page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
    await settle();
    await show({ enabled: false, sign_in: { state: 'sign_in_required', reason: 'expired' } });
    assert.deepEqual(view(), { fact: 'Sign-in needed: the sign-in expired', actions: [['complete', 'Finish sign-in']], details: true,
        blocked: 'This server is off. Switch it on to sign in.' });
    assert.equal(action(slot(), 'complete').disabled, true, 'Finish sign-in waits with it');
    assert.equal(headSignIn(), '');
    assert.ok(!page.calls.includes('/api/mcp/sign-in'));
    // A sign-in begun before it was switched off still finishes by hand, as its browser's return would; none begins.
    await show({ enabled: false, sign_in: { state: 'sign_in_required', reason: 'expired', pending: true } });
    assert.deepEqual([view().actions, action(slot(), 'complete').disabled], [[['complete', 'Finish sign-in']], false]);
    const sent = [];
    page.routes.set('/api/mcp/sign-in', async (_url, init) => {
        sent.push(JSON.parse(init.body).action);
        page.routes.set('/api/mcp/status', statusOfArchive({ enabled: false, sign_in: { state: 'signed_in' } }));
        return response({ ok: true, listing: { ok: true, complete: true, published: true, tool_count: 4, listed_at: '2026-12-20T10:00:00Z' } });
    });
    slot().querySelector('[data-mcp-sign-in-returned]').value = 'https://ouroboros.example.test/mcp/return?state=fixture-state&code=fixture-code';
    await slot().fire('click', { target: action(slot(), 'complete') });
    await settle();
    assert.deepEqual([sent, slot().querySelector('[data-mcp-sign-in-result="complete"]')._text], [['complete'], 'Signed in. 4 tools discovered.']);
});

test('a pasted return finishes the sign-in with its server and list revision beside it, and its receipt beside Finish sign-in says what the status after it agrees with', async (t) => {
    const page = await openArchive(t);
    const sent = [];
    const answers = [];
    page.routes.set('/api/mcp/sign-in', async (_url, init) => { sent.push(JSON.parse(init.body)); return response(answers.shift()); });
    const returned = 'https://ouroboros.example.test/mcp/return?state=fixture-state&code=fixture-code';
    const receipt = () => page.container.querySelector('[data-mcp-sign-in-result="complete"]');
    const signIn = (sign_in) => page.routes.set('/api/mcp/status', statusOfArchive({ sign_in }));
    const finish = async () => {
        const slot = page.container.querySelector('[data-mcp-sign-in]');
        slot.querySelector('[data-mcp-sign-in-returned]').value = returned;
        await slot.fire('click', { target: action(slot, 'complete') });
        await settle();
        return [receipt()._text, receipt().dataset.tone, receipt().querySelector('.ui-result-details')?.textContent || ''];
    };
    const listed = { ok: true, complete: true, published: true, tool_count: 4, listed_at: '2026-12-20T10:00:00Z' };
    // The status read after it still says the sign-in expired: the exchange finished, and the server is not called signed in.
    answers.push({ ok: true, listing: listed });
    assert.deepEqual(await finish(), ['The sign-in finished, but this server is not signed in now. 4 tools discovered. Press Sign in again above.', 'warn', '']);
    assert.deepEqual(sent[0], { action: 'complete', server_id: 'archive', returned_url: returned, if_unchanged: { MCP_SERVERS: 'MCP_SERVERS@0' } });
    assert.equal(page.container.querySelector('[data-mcp-message]')._text || '', '', 'the line beside Save stays for Save and Test');
    signIn({ state: 'signed_in' });
    answers.push({ ok: true, listing: listed });
    assert.deepEqual(await finish(), ['Signed in. 4 tools discovered.', 'ok', '']);
    // `published` with ok and complete false records the attempt; its list failed.
    answers.push({ ok: true, listing: { ok: false, complete: false, published: true, error: 'HTTP 502 from mcp.example.test' } });
    assert.deepEqual(await finish(), ['Signed in. Listing failed. Press Refresh to list its tools again.', 'warn', 'HTTP 502 from mcp.example.test']);
    answers.push({ ok: true });  // an older host says nothing of the list
    assert.deepEqual(await finish(), ['Signed in. The tool list was not confirmed. Press Refresh to list its tools again.', 'warn', '']);
    // A sign-in that stands but needs more access is signed in, with the step that gives it; one the server refused is not.
    signIn({ state: 'signed_in', reason: 'insufficient_scope', required_scope: 'notes.write' });
    answers.push({ ok: true, listing: { ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'insufficient_scope', signed_in: true, error: 'HTTP 403 insufficient_scope' } });
    assert.deepEqual(await finish(), ['Signed in. The server needs more access before it lists its tools. Press Sign in again above.', 'warn',
        'HTTP 403 insufficient_scope']);
    signIn({ state: 'sign_in_required', reason: 'token_rejected' });
    answers.push({ ok: true, listing: { ok: false, code: 'MCP_AUTH_REQUIRED', reason: 'token_rejected', signed_in: false, error: 'HTTP 401 from mcp.example.test' } });
    assert.deepEqual(await finish(), ['The server did not accept the sign-in, so it listed no tools. Press Sign in again above.', 'warn', 'HTTP 401 from mcp.example.test']);
    // An older host's ask again, or settings that changed meanwhile: neither is called signed in, and the step is the one its
    // page offers now, never Refresh. A list set aside for changed settings has them read again.
    answers.push({ ok: true, listing: { ok: false, code: 'MCP_AUTH_REQUIRED', retained_previous: true, tool_count: 3, error: 'HTTP 401 from mcp.example.test' } });
    assert.match((await finish())[0], /^The server asked for a sign-in or more access before listing its tools\. Press Sign in again above\.$/);
    // That receipt, about the connection the sign-in was begun on, stands on the sign-in's own line, outside Sign-in options
    // (closed or not), and nothing is left beside Finish sign-in to contradict it.
    const said = () => page.container.querySelector('[data-mcp-sign-in-result="begin"]');
    const reads = page.server.reads;
    answers.push({ ok: true, listing: { ok: false, not_started: true, code: 'MCP_REFRESH_STALE' } });
    await finish();
    assert.deepEqual([said()._text, said().dataset.tone, said().closest('.mcp-sign-in-details'), receipt()._text],
        ['The connection or its access changed before its tools could be listed. The sign-in is not confirmed for its '
        + 'current settings: check them here, and sign in again if it asks.', 'warn', null, '']);
    assert.ok(page.server.reads > reads, 'the settings are read again');
    assert.equal(page.container.querySelector('[data-mcp-sign-in-returned]').value, '', 'its one-time address is spent');
    // The step itself refused as the connection or its access changed: the step's refusal, never a list's words, and its
    // address is spent too (an exchange may already have happened).
    page.routes.set('/api/mcp/sign-in', async (_url, init) => {
        sent.push(JSON.parse(init.body));
        return response({ ok: false, code: 'MCP_REFRESH_STALE', error: 'the access it used changed' }, 409);
    });
    await finish();
    assert.deepEqual([said()._text, said().dataset.tone, receipt()._text],
        ['The connection or its access changed during this step. Check the current settings before trying again.', 'warn', '']);
    assert.equal(page.container.querySelector('[data-mcp-sign-in-returned]').value, '');
    // Unsaved edits: the sign-in uses the saved settings, so it waits and nothing is sent; the slot says so before a press.
    const unsaved = () => page.container.querySelector('[data-mcp-sign-in-unsaved]');
    assert.equal(unsaved().hidden, true);
    await typeInto(page.container.querySelector('[data-mcp-field="name"]'), 'Archive (edited)');
    assert.deepEqual([unsaved().hidden, unsaved().textContent], [false, 'Save or discard changes first. Account actions use the saved settings.']);
    assert.deepEqual(await finish(), ['Save or discard changes first. Account actions use the saved settings.', 'warn', '']);
    assert.equal(sent.length, 9);
    await page.container.querySelector('[data-editor-discard]').fire('click');
    await settle();
    assert.equal(page.handle.unsaved(), false);
    assert.equal(unsaved().hidden, true);
});

test('a stale sign-in step does not claim a listing; a current grant can still be signed out without the SDK', async (t) => {
    const page = await openArchive(t);
    const sent = [];
    page.routes.set('/api/mcp/sign-in', async (_url, init) => {
        sent.push(JSON.parse(init.body).action);
        return response({ ok: false, code: 'MCP_REFRESH_STALE', error: 'Fixture changed' }, 409);
    });
    const press = async (key) => {
        const slot = page.container.querySelector('[data-mcp-sign-in]');
        const button = action(slot, key);
        assert.ok(button && !button.disabled && !button.hidden);
        await pressStep(slot, key);
        await settle();
        const said = page.container.querySelector('[data-mcp-sign-in-result="begin"]');
        assert.match(said._text, /changed during this step/);
        assert.doesNotMatch(said._text, /listing|nothing was done/i);
    };
    await press('begin');
    page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: false, servers: [
        { id: 'archive', enabled: true, tool_count: 2, transport: 'streamable_http', sign_in_supported: false, sign_in: { state: 'signed_in' } }] }));
    await refreshStatus();
    assert.equal(action(page.container, 'begin'), null);
    assert.ok(action(page.container, 'complete').disabled);
    await press('sign_out');
    assert.deepEqual(sent, ['begin', 'sign_out']);
});

test('a status for the previous connection cannot put its sign-in on a new program with that ID', async (t) => {
    const page = await openArchive(t);
    page.server.values.MCP_SERVERS = [{ id: 'archive', name: 'Shelf', transport: 'stdio', command: 'fixture-shelf', enabled: true }];
    page.server.tokens.MCP_SERVERS = 1;
    applyMcpSettings(page.server.document());
    let reads = 0;
    page.routes.set('/api/mcp/status', () => {
        ++reads;
        const old = reads === 1;
        return response({ enabled: true, sdk_available: true, server_list_token: `MCP_SERVERS@${old ? 0 : 1}`,
            servers: [{ id: 'archive', enabled: true, tool_count: 0, ...(old
                ? { transport: 'streamable_http', sign_in: { state: 'signed_in' } } : { transport: 'stdio' }) }] });
    });
    await refreshStatus();
    assert.equal(reads, 2);
    assert.equal(action(page.container, 'begin'), null);
    assert.equal(action(page.container, 'sign_out'), null);
    assert.match(page.container.querySelector('[data-mcp-fix]').textContent, /program/);
    assert.deepEqual(page.server.posts, []);
});

for (const { what, meanwhile, command = '', lead = '' } of [
    // Saved elsewhere while the exchange ran: its ID now names a local program, which signs in nowhere.
    { what: 'its ID names a local program meanwhile', command: 'archive-server', lead: 'Earlier request: ', meanwhile: (page) => {
        saveElsewhere(page, [{ id: 'archive', name: 'Archive', enabled: true, transport: 'stdio', command: 'archive-server' }]);
        page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true,
            servers: [{ id: 'archive', enabled: true, tool_count: 0, transport: 'stdio' }] }));
    } },
    { what: 'the status after it cannot be read', meanwhile: (page) => page.routes.set('/api/mcp/status', () => response({ error: 'unavailable' }, 503)) },
]) {
    test(`a list set aside after a finished sign-in is said in the sign-in slot, never by Refresh, when ${what}`, async (t) => {
        const page = await openArchive(t);
        page.routes.set('/api/mcp/sign-in', () => {
            meanwhile(page);
            return response({ ok: true, listing: { ok: false, not_started: true, code: 'MCP_REFRESH_STALE' } });
        });
        const slot = page.container.querySelector('[data-mcp-sign-in]');
        slot.querySelector('[data-mcp-sign-in-returned]').value = 'https://ouroboros.example.test/mcp/return?state=fixture-state&code=fixture-code';
        await slot.fire('click', { target: action(slot, 'complete') });
        await settle();
        assert.equal(page.container.querySelector('[data-mcp-field="command"]')?.getAttribute('value') || '', command, 'what its page shows');
        const line = page.container.querySelector('[data-mcp-sign-in-result="begin"]');
        assert.deepEqual([line._text, line.dataset.tone, line.hidden, line.closest('[data-mcp-sign-in]').hidden],
            [`${lead}The connection or its access changed before its tools could be listed.`, 'warn', false, false]);
        assert.equal(page.container.querySelector('[data-mcp-refresh-result]')._text || '', '');
        assert.deepEqual(page.server.posts, []);
    });
}

test('what a sign-in step answered stays in its slot this visit when the status after it offers no sign-in, cannot be read or names another server', async (t) => {
    const page = await openArchive(t);
    const slot = () => page.container.querySelector('[data-mcp-sign-in]');
    const line = () => slot().querySelector('[data-mcp-sign-in-result="begin"]');
    const seen = () => [line()._text || '', line().dataset.tone, line().hidden, slot().hidden];
    const press = async (key) => { await pressStep(slot(), key); await settle(); };
    const expired = statusOfArchive({ sign_in: { state: 'sign_in_required', reason: 'expired' } });
    // Signed out, and the status after it offers no sign-in (the MCP client cannot run here): its words stay, with no step.
    const away = () => response({ enabled: true, sdk_available: false, servers: [{ id: 'archive', enabled: true, tool_count: 0,
        transport: 'streamable_http', sign_in_supported: false, sign_in: { state: 'sign_in_required', reason: 'signed_out' } }] });
    for (const [revoked, words] of [[true, 'Signed out; the provider confirmed the revocation.'],
        [false, 'Signed out here; the provider did not confirm the revocation.'], [null, 'Signed out here.'], [undefined, 'Signed out here.']]) {
        page.routes.set('/api/mcp/status', statusOfArchive({ sign_in: { state: 'signed_in' } }));
        await refreshStatus();
        page.routes.set('/api/mcp/sign-in', async () => { page.routes.set('/api/mcp/status', away); return response({ ok: true, revoked }); });
        await press('sign_out');
        assert.deepEqual(seen(), [words, 'ok', false, false], `revoked: ${revoked}`);
        assert.equal(slot().querySelector('[data-mcp-sign-in-action]'), null);
    }
    assert.match(slot().querySelector('[data-mcp-fix]').textContent, /^MCP servers cannot run here/);

    page.routes.set('/api/mcp/status', statusOfArchive({ sign_in: { state: 'signed_in' } }));
    await refreshStatus();
    page.routes.set('/api/mcp/sign-in', () => response({ ok: true, revoked: false }));
    await press('sign_out');
    assert.deepEqual(seen(), ['Signed out here; the provider did not confirm the revocation. This server is signed in again.', 'warn', false, false]);

    // A step that failed, then a status that cannot be read: its words and error stay; the old read's Sign in does not.
    page.routes.set('/api/mcp/status', expired);
    await refreshStatus();
    page.routes.set('/api/mcp/sign-in', async () => {
        page.routes.set('/api/mcp/status', () => response({ error: 'unavailable' }, 503));
        return response({ error: 'internal error' }, 500);
    });
    await press('begin');
    assert.deepEqual(seen(), ['Sign-in failed.', 'danger', false, false]);
    assert.deepEqual([line().querySelector('.ui-result-details').textContent, action(slot(), 'begin').hidden], ['internal error', true]);
    page.routes.set('/api/mcp/status', expired);
    await refreshStatus();
    assert.deepEqual(seen(), ['Sign-in failed.', 'danger', false, false], 'a status read again takes none of it back');

    // Finished while another window made this ID a local program: the page shows the program and, in its slot, what the
    // step did, with no step that either status offers.
    page.routes.set('/api/mcp/sign-in', async () => {
        page.server.values.MCP_SERVERS = [{ id: 'archive', name: 'Shelf', enabled: true, transport: 'stdio', command: 'fixture-shelf' }];
        page.server.tokens.MCP_SERVERS = 1;
        page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, server_list_token: 'MCP_SERVERS@1',
            servers: [{ id: 'archive', enabled: true, tool_count: 0, transport: 'stdio' }] }));
        return response({ ok: true, listing: { ok: false, retained_previous: true, tool_count: 3, error: 'HTTP 502' } });
    });
    slot().querySelector('[data-mcp-sign-in-returned]').value = 'https://ouroboros.example.test/mcp/return?state=fixture-state&code=fixture-code';
    await press('complete');
    assert.equal(page.container.querySelector('[data-mcp-field="command"]')?.getAttribute('value'), 'fixture-shelf');
    assert.deepEqual(seen(), ['Earlier request: The sign-in finished. Listing failed. The previous tool list was kept.', 'warn', false, false]);
    // The next visit starts without it.
    page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/archive' } }));
    await settle();
    assert.deepEqual([line()._text || '', line().hidden], ['', true]);
    assert.deepEqual(page.server.posts, []);
});

test('a Refresh whose page now shows another server of its ID says there what it did, with no step that server\'s status offers', async (t) => {
    const page = await openArchive(t);
    page.routes.set('/api/mcp/refresh', async () => {
        page.server.values.MCP_SERVERS = [{ ...NOTES, id: 'archive', url: 'https://mcp.example.test/notes-moved' }];
        page.server.tokens.MCP_SERVERS = 1;
        page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, server_list_token: 'MCP_SERVERS@1', servers: [{ id: 'archive',
            enabled: true, tool_count: 0, transport: 'streamable_http', sign_in_supported: true, sign_in: { state: 'sign_in_required', reason: 'not_signed_in' } }] }));
        return response({ server_id: 'archive', ok: false, code: 'MCP_AUTH_REQUIRED', retained_previous: true, tool_count: 3, error: 'HTTP 401' });
    });
    await page.container.querySelector('[data-mcp-refresh]').fire('click');
    await settle();
    assert.equal(page.container.querySelector('[data-mcp-field="url"]').getAttribute('value'), 'https://mcp.example.test/notes-moved');
    const said = page.container.querySelector('[data-mcp-refresh-result]');
    assert.deepEqual([said._text, said.dataset.tone], ['Earlier request: The server asked for a sign-in or more access before listing its tools.', 'warn']);
});

for (const duplicates of [false, true]) {
    test(`sign-out and Refresh keep only their facts when ${duplicates ? 'a duplicate ID replaces' : 'another window removes'} the form`, async (t) => {
        const page = await openArchive(t);
        page.routes.set('/api/mcp/status', statusOfArchive({ sign_in: { state: 'signed_in' } }));
        await refreshStatus();
        const gate = deferred(), slot = page.container.querySelector('[data-mcp-sign-in]');
        page.routes.set('/api/mcp/sign-in', async () => { await gate.promise; return response({ ok: true, revoked: false }); });
        page.routes.set('/api/mcp/refresh', async () => { await gate.promise; return response({ ok: false, code: 'MCP_REFRESH_STALE' }); });
        const signOut = slot.fire('click', { target: action(slot, 'sign_out') });
        const refresh = page.container.querySelector('[data-mcp-refresh]').fire('click');
        try {
            await settle();
            const original = { ...NOTES, id: 'archive' };
            page.server.values.MCP_SERVERS = duplicates ? [original, { ...original, url: 'https://other.example.test/mcp' }] : [];
            page.server.tokens.MCP_SERVERS = 1;
            page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, server_list_token: 'MCP_SERVERS@1',
                servers: duplicates ? [{ id: 'archive', code: 'MCP_ID_AMBIGUOUS', configured_count: 2 }] : [] }));
            applyMcpSettings(page.server.document());
            assert.equal(page.container.querySelector('[data-mcp-card]'), null);
        } finally { gate.resolve(); await Promise.all([signOut, refresh]); await settle(); }

        const lines = () => ['[data-mcp-sign-in-result="begin"]', '[data-mcp-refresh-result]'].map(selector => page.container.querySelector(selector));
        assert.deepEqual(lines().map(node => [node._text, node.hidden]), [
            ['Earlier request: Signed out here; the provider did not confirm the revocation.', false],
            ['Earlier request: The connection or its access changed while it was listing, so that list was set aside.', false],
        ]);
        assert.ok(page.container.querySelector('[data-mcp-to-list]'));
        page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/archive' } }));
        await settle();
        assert.deepEqual(lines().map(node => [node._text || '', node.hidden]), [['', true], ['', true]]);
    });
}

for (const moved of [false, true]) {
    test(`a registration refusal loses the old registration instructions when ${moved ? 'the ID names another server' : 'status cannot be read'}`, async (t) => {
        const page = await openArchive(t);
        const redirect = 'https://old.example.test/return';
        page.routes.set('/api/mcp/sign-in', () => {
            if (moved) {
                page.server.values.MCP_SERVERS = [{ id: 'archive', name: 'Shelf', transport: 'stdio', command: 'fixture-shelf' }];
                page.server.tokens.MCP_SERVERS = 1;
                page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, server_list_token: 'MCP_SERVERS@1',
                    servers: [{ id: 'archive', transport: 'stdio', tool_count: 0 }] }));
            } else page.routes.set('/api/mcp/status', () => response({ error: 'unavailable' }, 503));
            return response({ ok: false, reason: 'no_self_registration', redirect_uri: redirect, error: `Register at ${redirect}` });
        });
        const slot = page.container.querySelector('[data-mcp-sign-in]');
        await pressStep(slot, 'begin'); await settle();
        const line = page.container.querySelector('[data-mcp-sign-in-result="begin"]');
        assert.equal(line._text, `${moved ? 'Earlier request: ' : ''}The provider did not register an app for this sign-in.`);
        assert.equal(line.hidden, false);
        assert.equal(page.container.textContent.includes(redirect), false);
        assert.ok(![...page.container.querySelectorAll('[data-mcp-sign-in-action="begin"]')].some(node => !node.hidden));
    });
}

// One result line per visit and place (mcp_receipts.js), on the list one for all its servers: the newest press owns it, its
// answer is not lost with a page read again or a hidden tab, and what it advised goes once its server or status is another.
const LISTED_AT = '2026-12-20T09:00:00Z';
const ARCHIVE = { ...NOTES, id: 'archive' };
const MOVED = { ...ARCHIVE, url: 'https://mcp.example.test/notes-moved' };
const SHELF = { ...NOTES, id: 'shelf', name: 'Shelf', url: 'https://mcp.example.test/shelf' };
const PROVIDER = 'https://provider.example.test/authorize';
const needed = (more) => statusOfArchive({ listed_at: LISTED_AT, sign_in: { state: 'sign_in_required', reason: 'expired', ...more } });
/** Another window saves this list; the page learns of it with its next read. */
function saveElsewhere(page, servers) {
    page.server.values.MCP_SERVERS = servers;
    page.server.tokens.MCP_SERVERS = (page.server.tokens.MCP_SERVERS || 0) + 1;
}
/** The shell around a mounted page (section_levels.js): which page is on top, whether the window is visible, and the signal
 *  that the page on top is seen again (`passive`: the same visit; otherwise a new one). */
function shellOf(page) {
    const shell = { top: page.ctx.state.settingsPath, hidden: false };
    page.ctx.ownsRoute = (path) => path === shell.top;
    page.ctx.onScreen = (path) => path === shell.top && !shell.hidden;
    shell.show = async (passive = true) => {
        shell.hidden = false;
        page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: shell.top, passive } }));
        await settle();
    };
    return shell;
}
const NOT_SENT = { ok: false, reason: 'not_sent', error: 'Fixture: nothing was sent.' };
const pressListSignIn = (root, id = 'archive') => root.fire('click', { target: head(root, id).querySelector('[data-entry-sign-in]') });
// `older`: what the first press is answered with, late; `answer` and `words`: the newer press's answer and what its line says.
const PRESSES = [
    { name: 'Refresh', url: '/api/mcp/refresh', line: '[data-mcp-refresh-result]', press: (root) => root.querySelector('[data-mcp-refresh]').fire('click'),
        older: { ok: false, code: 'MCP_REFRESH_STALE' }, answer: { ok: true, complete: true, published: true, tool_count: 2 },
        words: 'Listed again. 2 tools discovered. No tool was called.' },
    { name: 'Test', url: '/api/mcp/test', line: '[data-mcp-message]', press: (root) => root.querySelector('[data-mcp-test]').fire('click'),
        older: { ok: false, error: 'HTTP 502' }, answer: { ok: true, tool_count: 2 },
        words: 'The connection works. 2 tools discovered. No tool was called.' },
    { name: 'Sign in', url: '/api/mcp/sign-in', line: '[data-mcp-sign-in-result="begin"]',
        press: (root) => { const slot = root.querySelector('[data-mcp-sign-in]'); return pressStep(slot, 'begin'); },
        older: { ok: false, reason: 'no_self_registration' }, answer: NOT_SENT, words: NOT_SENT.error },
    { name: 'Sign in on the list', list: true, url: '/api/mcp/sign-in', line: '[data-entry-result]', press: (root) => pressListSignIn(root),
        older: { ok: false, reason: 'no_self_registration' }, answer: NOT_SENT, words: NOT_SENT.error },
];
/** The page where that press is made, signed out by the provider; `said`: what its line shows. */
async function placeOf(t, { list = false, line }) {
    const page = await openArchive(t), shell = shellOf(page);
    page.routes.set('/api/mcp/status', needed());
    await refreshStatus();
    let root = page.container;
    if (list) {
        shell.top = 'tools';
        root = new NodeStub();
        const mounted = settingsPageFor('tools').mount(root, { path: 'tools', row: '', ctx: page.ctx });
        t.after(() => mounted.unmount());
        await settle();
    }
    return { page, shell, root, said: () => root.querySelector(line)._text || '' };
}

for (const place of PRESSES) {
    test(`${place.name}: a late answer never takes the line from the press made after it for the server now saved there`, async (t) => {
        const { page, root, said } = await placeOf(t, place), late = deferred(), sent = [];
        page.routes.set(place.url, async () => {
            sent.push(place.url);
            if (sent.length > 1) return response(place.answer);
            await late.promise;
            return response(place.older);
        });
        const first = place.press(root);
        try {
            await settle();
            assert.match(said(), /\.\.\.$/, 'on its way');
            saveElsewhere(page, [MOVED]);
            applyMcpSettings(page.server.document());
            assert.equal(said(), '', 'the server now shown was not asked anything');
            await place.press(root);
            await settle();
            assert.equal(said(), place.words);
        } finally { late.resolve(); await first; await settle(); }
        assert.deepEqual([said(), sent.length], [place.words, 2]);
        assert.deepEqual(page.server.posts, []);
    });

    test(`${place.name}: the answer of one press survives a read in between and a hidden tab`, async (t) => {
        const { page, shell, root, said } = await placeOf(t, place), gate = deferred(), sent = [];
        page.routes.set(place.url, async () => { sent.push(place.url); await gate.promise; return response(place.answer); });
        const waiting = place.press(root);
        try {
            await settle();
            const progress = said();
            assert.match(progress, /\.\.\.$/);
            saveElsewhere(page, [SHELF, ARCHIVE]);  // a server added before it: the read brings its entry as a new object
            await shell.show();
            assert.equal(said(), progress, 'a passive read keeps what was pressed');
            shell.hidden = true;
        } finally { gate.resolve(); await waiting; await settle(); }
        assert.match(said(), /\.\.\.$/, 'a hidden page is not painted');
        await shell.show();
        assert.deepEqual([said(), sent.length], [place.words, 1]);
    });
}

const ON_LIST = PRESSES.at(-1);
for (const olderFirst of [true, false]) {
    test(`the list's one line belongs to the server signed in last, ${olderFirst ? 'also while its own answer is still on the way' : 'and the answer to an older press never comes back to it'}`, async (t) => {
        const { page, root, said } = await placeOf(t, ON_LIST), gates = { archive: deferred(), shelf: deferred() };
        saveElsewhere(page, [ARCHIVE, SHELF]);
        applyMcpSettings(page.server.document());
        page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, servers: ['archive', 'shelf'].map((id) => ({ id, enabled: true,
            tool_count: 0, listed_at: LISTED_AT, transport: 'streamable_http', sign_in_supported: true, sign_in: { state: 'sign_in_required', reason: 'expired' } })) }));
        await refreshStatus();
        page.routes.set('/api/mcp/sign-in', async (_url, init) => {
            const { server_id: id } = JSON.parse(init.body);
            await gates[id].promise;
            return response({ ...NOT_SENT, error: `Fixture: nothing was sent for ${id}.` });
        });
        await pressListSignIn(root, 'archive');
        await pressListSignIn(root, 'shelf');
        await settle();
        const order = olderFirst ? ['archive', 'shelf'] : ['shelf', 'archive'];
        const seen = [];
        for (const id of order) {
            gates[id].resolve();
            await settle();
            seen.push(said());
        }
        const last = 'Fixture: nothing was sent for shelf.';
        assert.deepEqual(seen, [olderFirst ? 'Contacting the provider...' : last, last]);
    });
}

const UNREGISTERED = 'The provider did not register an app for this sign-in.';
for (const { what, change = () => {}, words, tone, address = false } of [
    { what: 'nothing else changed', tone: 'danger', address: true,
        words: 'Register an app with this provider, then enter its client ID under Sign-in options on this server’s page and press Sign in again.' },
    { what: 'its server was replaced', change: (page) => saveElsewhere(page, [MOVED]), words: `Earlier request: ${UNREGISTERED}`, tone: 'warn' },
    { what: 'its server was removed', change: (page) => saveElsewhere(page, []), words: `Earlier request: ${UNREGISTERED}`, tone: 'warn' },
    { what: 'the status cannot be read', change: (page) => page.routes.set('/api/mcp/status', () => response({ error: 'unavailable' }, 503)),
        words: UNREGISTERED, tone: 'danger' },
]) {
    test(`the list's Sign in refused behind a hidden tab, then ${what}: its advice and address stay only while they hold`, async (t) => {
        const { page, shell, root } = await placeOf(t, ON_LIST), gate = deferred(), redirect = 'https://old.example.test/return';
        page.routes.set('/api/mcp/sign-in', async () => {
            await gate.promise;
            return response({ ok: false, reason: 'no_self_registration', redirect_uri: redirect, error: `Register at ${redirect}` });
        });
        await pressListSignIn(root);
        await settle();
        shell.hidden = true;
        gate.resolve();
        await settle();
        change(page);
        await shell.show();
        const line = root.querySelector('[data-entry-result]');
        assert.deepEqual([line._text, line.dataset.tone, line.textContent.includes(redirect)], [words, tone, address]);
    });
}

// The provider's page of a sign-in this window began: opened only by a press still on screen, else kept as the page's link.
const linkOf = (page) => {
    const link = page.container.querySelector('[data-mcp-sign-in-link]');
    return link && !link.hidden ? link.getAttribute('href') : '';
};
const beginOn = async (page) => {
    const slot = page.container.querySelector('[data-mcp-sign-in]');
    await pressStep(slot, 'begin');
    await settle();
};

test('a sign-in the list began, answered behind a hidden tab: no provider page opens or is called open, and the server\'s page has its link', async (t) => {
    const { page, shell, root, said } = await placeOf(t, ON_LIST), gate = deferred(), opened = [], sent = [];
    page.window.open = (url) => opened.push(url);
    page.routes.set('/api/mcp/sign-in', async () => {
        sent.push('begin');
        await gate.promise;
        page.routes.set('/api/mcp/status', needed({ pending: true }));
        return response({ ok: true, url: PROVIDER });
    });
    await pressListSignIn(root);
    await settle();
    shell.hidden = true;
    gate.resolve();
    await settle();
    await shell.show();
    assert.equal(said(), 'Finish signing in with the provider: press Open the sign-in page on this server’s page.');
    assert.deepEqual(opened, []);
    shell.top = 'tools/archive';
    await shell.show(false);
    assert.equal(linkOf(page), PROVIDER);
    const slot = page.container.querySelector('[data-mcp-sign-in]');
    await slot.fire('click', { target: slot.querySelector('[data-mcp-sign-in-link]'), preventDefault() {} });
    await settle();
    assert.deepEqual([opened, sent], [[PROVIDER], ['begin']], 'opening it is the owner\'s press; nothing is begun again');
});

test('a page left before its sign-in was answered opens no provider; the way back to that waiting sign-in has its link until a newer Begin', async (t) => {
    const page = await openArchive(t), shell = shellOf(page), opened = [], answers = [];
    page.window.open = (url) => opened.push(url);
    page.routes.set('/api/mcp/sign-in', async () => {
        const gate = deferred();
        answers.push(gate);
        const url = await gate.promise;
        page.routes.set('/api/mcp/status', needed({ pending: true }));
        return response({ ok: true, url });
    });
    const line = () => page.container.querySelector('[data-mcp-sign-in-result="begin"]')._text || '';
    await beginOn(page);
    assert.equal(line(), 'Contacting the provider...');
    shell.top = 'tools';  // Back
    answers[0].resolve(`${PROVIDER}?state=one`);
    await settle();
    shell.top = 'tools/archive';
    await shell.show(false);
    assert.deepEqual([linkOf(page), line(), opened], [`${PROVIDER}?state=one`, '', []]);

    // A failed read hides it with the other steps the status made; the same waiting sign-in brings it back.
    page.routes.set('/api/mcp/status', () => response({ error: 'unavailable' }, 503));
    await refreshStatus();
    assert.equal(linkOf(page), '');
    page.routes.set('/api/mcp/status', needed({ pending: true }));
    await refreshStatus();
    assert.equal(linkOf(page), `${PROVIDER}?state=one`);

    await beginOn(page);
    assert.equal(linkOf(page), '', 'a newer Begin leaves the older page at once');
    answers[1].resolve(`${PROVIDER}?state=two`);
    await settle();
    assert.deepEqual([linkOf(page), opened, answers.length], [`${PROVIDER}?state=two`, [`${PROVIDER}?state=two`], 2]);
    assert.match(line(), /^Finish signing in with the provider\. This page updates/);
});

for (const [what, end] of [
    ['a second window began another sign-in at the same address', async (page) => {
        page.routes.set('/api/mcp/status', needed({ pending: true, pending_id: 'second' }));
        await refreshStatus();
    }],
    ['a different configuration kept that address', async (page) => {
        saveElsewhere(page, [{ ...ARCHIVE, allowed_tools: ['new_tool'] }]);
        applyMcpSettings(page.server.document());
    }],
    ['it waits no more', async (page) => {
        for (const more of [{}, { pending: true }]) {  // the second one was begun elsewhere
            page.routes.set('/api/mcp/status', needed(more));
            await refreshStatus();
        }
    }],
    ['its address changed, even back', async (page) => {
        for (const server of [MOVED, ARCHIVE]) {
            saveElsewhere(page, [server]);
            applyMcpSettings(page.server.document());
        }
    }],
]) {
    test(`the provider's page of a begun sign-in is not offered again once ${what}`, async (t) => {
        const page = await openArchive(t);
        page.window.open = () => {};
        page.routes.set('/api/mcp/sign-in', () => {
            page.routes.set('/api/mcp/status', needed({ pending: true, pending_id: 'first' }));
            return response({ ok: true, url: PROVIDER, pending_id: 'first' });
        });
        await beginOn(page);
        assert.equal(linkOf(page), PROVIDER);
        await end(page);
        assert.equal(linkOf(page), '');
    });
}

test('Back to a pending sign-in checks it anew, even with an older status on its way', async t => {
    const page = await openArchive(t), shell = shellOf(page), old = deferred();
    page.window.open = () => {};
    const pending = id => needed({ pending: true, pending_id: id });
    page.routes.set('/api/mcp/sign-in', () => {
        page.routes.set('/api/mcp/status', pending('first'));
        return response({ ok: true, url: PROVIDER, pending_id: 'first' });
    });
    await beginOn(page);
    assert.equal(linkOf(page), PROVIDER);
    let reads = 0;
    const current = () => mcpStatusSeen().servers.find(s => s.id === 'archive').sign_in.pending_id;
    page.routes.set('/api/mcp/status', () => ++reads === 1 ? old.promise : pending('second')());
    shell.top = 'tools';
    const earlier = refreshStatus();
    try {
        await settle();
        shell.top = 'tools/archive';
        await shell.show(false);
        assert.equal(reads, 2);
        assert.equal(current(), 'second');
    } finally { old.resolve(pending('first')()); await earlier; await settle(); }
    assert.equal(current(), 'second');
    assert.equal(linkOf(page), '');
});

test('a superseded Begin response never opens a provider page over the newer sign-in', async t => {
    const page = await openArchive(t), opened = [];
    page.window.open = url => opened.push(url);
    page.routes.set('/api/mcp/sign-in', () => {
        page.routes.set('/api/mcp/status', needed({ pending: true, pending_id: 'new' }));
        return response({ ok: true, url: PROVIDER, pending_id: 'old' });
    });
    await beginOn(page);
    assert.deepEqual([opened, linkOf(page)], [[], '']);
});

const CHANGED_ELSEWHERE = [
    { code: 'MCP_SETTINGS_CHANGED', fact: 'Nothing was done: the server list changed elsewhere.', advice: 'Check the current settings, then try again.' },
    { code: 'MCP_REFRESH_STALE', fact: 'The connection or its access changed during this step.', advice: 'Check the current settings before trying again.' },
];
for (const { code, fact, advice } of CHANGED_ELSEWHERE) {
    const http = code === 'MCP_REFRESH_STALE' ? 200 : 409;  // how the host answers a Test with each
    for (const { what, servers, same = false } of [
        { what: 'a second server claims its ID', servers: [ARCHIVE, { ...ARCHIVE, url: 'https://other.example.test/mcp' }] },
        { what: 'another server takes its ID', servers: [MOVED] },
        { what: 'its server is removed', servers: [] },
        { what: 'only a neighbour is added', servers: [SHELF, ARCHIVE], same: true },
    ]) {
        test(`a Test answered ${http} ${code} is still said when ${what}`, async (t) => {
            const page = await openArchive(t), sent = [];
            page.routes.set('/api/mcp/test', () => {
                sent.push('test');
                saveElsewhere(page, servers);
                return response({ ok: false, code, error: 'Fixture changed' }, http);
            });
            await page.container.querySelector('[data-mcp-test]').fire('click');
            await settle();
            const line = page.container.querySelector('[data-mcp-message]');
            assert.deepEqual([line._text, line.dataset.tone, line.hidden], [same ? `${fact} ${advice}` : `Earlier request: ${fact}`, 'warn', false]);
            assert.deepEqual(sent, ['test'], 'nothing is sent again');
        });
    }

    for (const [key, sign_in] of [['begin', { state: 'sign_in_required', reason: 'expired' }], ['sign_out', { state: 'signed_in' }]]) {
        test(`a ${key} refused with 409 ${code} while the status cannot be read is said beside the sign-in, never by Refresh`, async (t) => {
            const page = await openArchive(t);
            page.routes.set('/api/mcp/status', statusOfArchive({ sign_in, listed_at: LISTED_AT }));
            await refreshStatus();
            page.routes.set('/api/mcp/sign-in', () => {
                page.routes.set('/api/mcp/status', () => response({ error: 'unavailable' }, 503));
                return response({ ok: false, code, error: 'Fixture changed' }, 409);
            });
            const slot = page.container.querySelector('[data-mcp-sign-in]');
            await pressStep(slot, key);
            await settle();
            const line = page.container.querySelector('[data-mcp-sign-in-result="begin"]');
            assert.deepEqual([line._text, line.dataset.tone, line.hidden, line.closest('[data-mcp-sign-in]').hidden], [fact, 'warn', false, false]);
            assert.equal(page.container.querySelector('[data-mcp-refresh-result]')._text || '', '');
        });
    }
}

test('a Test\'s Details stay as the owner left them while the same result is painted again, also on a form drawn anew', async (t) => {
    const page = await openArchive(t), shell = shellOf(page);
    page.routes.set('/api/mcp/test', () => response({ ok: false, error: 'HTTP 502' }));
    const details = () => page.container.querySelector('[data-mcp-message]').querySelector('details');
    const run = async () => { await page.container.querySelector('[data-mcp-test]').fire('click'); await settle(); };
    await run();
    const first = details();
    assert.equal(first.open, false);
    first.open = true;
    await first.fire('toggle');
    await shell.show();
    assert.ok(details() === first, 'the same words are not written again');
    const card = page.container.querySelector('[data-mcp-card]');
    saveElsewhere(page, [SHELF, ARCHIVE]);
    await shell.show();
    assert.ok(page.container.querySelector('[data-mcp-card]') !== card, 'a real redraw');
    assert.deepEqual([details().open, details().querySelector('.ui-result-details').textContent], [true, 'HTTP 502']);
    await run();
    assert.equal(details().open, false, 'a new result starts closed');
});

for (const [change, masked, fails, unread] of [
    ['edits in a redrawn form', false], ['a new value under the same mask', true],
    ['a new masked value after failure', true, true], ['a changed revision seen only in status', true, false, true],
]) test(`a late Test does not describe ${change}`, async t => {
    const entry = masked ? { ...ARCHIVE, headers: { 'X-Fixture-Key': MASK } } : ARCHIVE;
    const page = await open(t, 'tools/archive', { values: { MCP_SERVERS: [entry] }, status: needed() });
    if (masked) sharedSettings(page);
    const shell = shellOf(page), gate = deferred(), at = selector => page.container.querySelector(selector);
    const url = () => at('[data-mcp-field="url"]');
    const before = url();
    page.routes.set('/api/mcp/test', () => gate.promise);
    const testing = at('[data-mcp-test]').fire('click');
    try {
        await settle();
        assert.equal(at('[data-mcp-message]')._text, 'Testing the connection...');
        saveElsewhere(page, masked ? [{ ...entry, headers: { 'X-Fixture-Key': 'rotated-fixture-value' } }] : [SHELF, ARCHIVE]);
        if (unread) {
            page.ctx.readSettings = async () => { throw new Error('Settings unavailable'); };
            page.routes.set('/api/mcp/status', () => response({ server_list_token: 'MCP_SERVERS@1', servers: [{ id: 'archive' }] }));
        }
        await shell.show();
        if (unread) assert.equal(mcpStatusSeen().server_list_token, 'MCP_SERVERS@1');
        if (masked) assert.equal(at('[data-mcp-header-field="value"]').getAttribute('value'), MASK);
        else {
            assert.notEqual(url(), before, 'the saved entry has a new form');
            await typeInto(url(), MOVED.url);
        }
        gate.resolve(response(fails ? { ok: false, error: 'Synthetic failure' } : { ok: true, tool_count: 2 }));
        await testing;
        assert.equal(at('[data-mcp-message]').dataset.tone, 'warn');
        assert.match(at('[data-mcp-message]')._text, masked ? /^Earlier request:/ : /changed while it was tested/);
        if (fails) assert.match(at('[data-mcp-message]')._text, /Test failed/);
    } finally {
        gate.resolve(response({ ok: true }));
        await testing;
        if (page.handle.unsaved()) await at('[data-editor-discard]').fire('click');
    }
});

for (const [order, earlier, delayOld, beforeReply] of [
    ['status names a new list and all rereads fail', true, false, 2],
    ['Settings names the tested list and status fails', false, false, 1],
    ['Settings names the tested list before an older status arrives', false, true, 2],
]) for (const [answer, words, tone] of [
    [{ ok: true, tool_count: 2 }, 'The connection works. 2 tools discovered. No tool was called.', 'ok'],
    [{ ok: false, error: 'Synthetic failure' }, 'Test failed.', 'danger'],
]) test(`masked Test: ${order} (${tone})`, async t => {
    const t0 = 'MCP_SERVERS@0', t1 = 'MCP_SERVERS@1';
    const entry = { ...ARCHIVE, headers: { 'X-Fixture-Key': MASK } };
    const statusAt = token => response({ server_list_token: token, servers: [{ id: 'archive' }] });
    const unavailable = () => response({ error: 'unavailable' }, 503);
    const page = await open(t, 'tools/archive', {
        values: { MCP_SERVERS: [entry] }, status: () => statusAt(t0),
    });
    sharedSettings(page);
    const shell = shellOf(page), at = selector => page.container.querySelector(selector);
    const status = deferred(), reply = deferred(), sent = [];
    const settings = page.routes.get('/api/settings');
    let reads = 0, failures = 0, settingsDown = false, oldRead, testing;

    page.routes.set('/api/settings', (...args) => {
        if (!settingsDown) return settings(...args);
        failures += 1;
        return unavailable();
    });
    page.routes.set('/api/mcp/status', async () => {
        if (++reads !== 1 || (!earlier && !delayOld)) return unavailable();
        const token = page.server.document()._meta.tokens.MCP_SERVERS;
        await status.promise;
        return statusAt(token);
    });
    page.routes.set('/api/mcp/test', async (_url, init) => {
        sent.push(JSON.parse(init.body).if_unchanged.MCP_SERVERS);
        await reply.promise;
        return response(answer);
    });
    const press = () => at('[data-mcp-test]').fire('click');

    try {
        if (earlier) testing = press();
        if (delayOld) oldRead = refreshStatus();
        await settle();
        if (earlier) assert.deepEqual(sent, [t0]);
        if (delayOld) assert.equal(reads, 1);
        saveElsewhere(page, [{ ...entry, headers: { 'X-Fixture-Key': 'rotated-fixture-value' } }]);

        if (earlier) {
            settingsDown = true;
            status.resolve();
            await refreshStatus();
        } else {
            await shell.show();
            testing = press();
            await settle();
            settingsDown = true;
            status.resolve();
            await oldRead;
        }
        assert.deepEqual(sent, [earlier ? t0 : t1]);
        assert.equal(at('[data-mcp-header-field="value"]').getAttribute('value'), MASK);
        assert.deepEqual([reads, failures, mcpStatusSeen()],
            [beforeReply, beforeReply - 1, null], 'rereading did not pair Settings with status');

        reply.resolve();
        await testing;
        assert.equal(reads, beforeReply + 1, 'the Test’s own status GET also failed');
        const line = at('[data-mcp-message]');
        assert.deepEqual([line._text, line.dataset.tone, line.hidden],
            earlier ? [`Earlier request: ${words}`, 'warn', false] : [words, tone, false]);
    } finally {
        status.resolve();
        reply.resolve();
        await Promise.all([oldRead, testing]);
    }
});

for (const changed of [false, true]) test(`a list switch advances another server’s draft only from its own revision (other write: ${changed})`, async t => {
    const entry = { ...ARCHIVE, headers: { 'X-Fixture-Key': MASK } };
    const page = await open(t, 'tools/archive', { values: { MCP_SERVERS: [entry, SHELF] }, status: needed() });
    sharedSettings(page);
    const shell = shellOf(page), at = selector => page.container.querySelector(selector), sent = [];
    await typeInto(at('[data-mcp-field="name"]'), 'Edited');
    if (changed) saveElsewhere(page, [{ ...entry, headers: { 'X-Fixture-Key': 'other-fixture-value' } }, SHELF]);

    page.routes.set('/api/mcp/test', (_url, init) => {
        sent.push(JSON.parse(init.body));
        return response({ ok: true, tool_count: 1 });
    });
    shell.top = 'tools';
    const root = new NodeStub();
    const list = settingsPageFor('tools').mount(root, { path: 'tools', row: '', ctx: page.ctx });
    t.after(() => list.unmount());

    try {
        await settle();
        const toggle = head(root, 'shelf').querySelector('[data-entry-switch]');
        toggle.checked = false;
        await root.fire('change', { target: toggle });
        await settle();
        assert.equal(page.server.posts.length, 1);
        assert.equal(page.server.values.MCP_SERVERS.find(row => row.id === 'shelf').enabled, false);
        assert.equal(page.server.tokens.MCP_SERVERS, changed ? 2 : 1);

        shell.top = 'tools/archive';
        await shell.show(false);
        await at('[data-mcp-test]').fire('click');
        assert.deepEqual(sent.map(({ if_unchanged, server }) => [if_unchanged.MCP_SERVERS, server.name]),
            [[changed ? 'MCP_SERVERS@0' : 'MCP_SERVERS@1', 'Edited']]);
    } finally {
        shell.top = 'tools/archive';
        if (page.handle.unsaved()) await at('[data-editor-discard]').fire('click');
        await settle();
    }
});

const MCP_TEST_WORKS = 'The connection works. 2 tools discovered. No tool was called.';
const MCP_TEST_ANSWERS = [
    [{ ok: true, tool_count: 2 }, MCP_TEST_WORKS, 'ok'],
    [{ ok: false, error: 'Synthetic failure' }, 'Test failed.', 'danger'],
];
const [T0, T1] = ['MCP_SERVERS@0', 'MCP_SERVERS@1'];
const switchOff = async (target, root = target) => { target.checked = false; await root.fire('change', { target }); await settle(); };

async function maskedPage(t, { beside = [], typed = true, reply = null, receipt = null, answer = { ok: true, tool_count: 2 } }) {
    const entry = { ...ARCHIVE, headers: { 'X-Fixture-Key': MASK } }, tested = [], drafts = [];
    const page = await open(t, 'tools/archive', { values: { MCP_SERVERS: [entry, ...beside] }, status: needed() });
    const at = selector => page.container.querySelector(selector), line = () => at('[data-mcp-message]');
    const token = () => page.server.document()._meta.tokens.MCP_SERVERS;
    if (receipt) {
        const settings = page.routes.get('/api/settings');
        page.routes.set('/api/settings', async (url, init = {}) => {
            const saved = await settings(url, init);
            if (init.method === 'POST') await receipt.promise; // Hold the reply, not the write.
            return saved;
        });
    }
    page.routes.set('/api/mcp/status', () => response({ servers: [{ id: 'archive' }], server_list_token: token() }));
    page.routes.set('/api/mcp/test', async (_url, init) => {
        const { if_unchanged: { MCP_SERVERS: named }, server } = JSON.parse(init.body), now = token();
        tested.push([named, now]);
        drafts.push(server);
        await reply?.promise;
        return named === now ? response(answer) : response({ ok: false, code: 'MCP_SETTINGS_CHANGED', error: 'Fixture changed' }, 409);
    });
    await refreshStatus();
    if (typed) await typeInto(at('[data-mcp-field="name"]'), 'Edited');
    return { ...page, at, tested, drafts, said: () => [line()._text, line().dataset.tone, line().hidden] };
}

for (const own of [false, true]) for (const typed of [true, false]) for (const [answer, ...words] of MCP_TEST_ANSWERS) test(
    `a masked Test stays current when ${own ? 'its own' : 'a passive'} status precedes the switch receipt (typed: ${typed}, ${words[1]})`, async t => {
    const receipt = deferred(), reply = deferred(), page = await maskedPage(t, { typed, reply, receipt, answer });
    const { at } = page, card = at('[data-mcp-card]');
    const testing = at('[data-mcp-test]').fire('click');
    try {
        await settle();
        await switchOff(at('[data-entry-switch]'));
        if (own) reply.resolve(); else void refreshStatus();
        await settle();
        assert.deepEqual([page.tested, mcpStatusSeen()?.server_list_token, at('[data-mcp-card]') === card],
            [[['MCP_SERVERS@0', 'MCP_SERVERS@0']], 'MCP_SERVERS@1', typed], 'T1 was read before the switch reply; the clean card was redrawn');
        receipt.resolve();
        await settle();
        reply.resolve();
        await testing;
        assert.deepEqual(page.said(), [...words, false]);
    } finally {
        receipt.resolve(); reply.resolve();
        await testing; await settle();
        if (typed) await at('[data-editor-discard]').fire('click');
    }
});

for (const down of ['/api/settings', '/api/mcp/status']) test(`a sibling draft shows its accepted Test as current while ${down} answers 503`, async t => {
    const page = await maskedPage(t, { beside: [SHELF] }), shell = shellOf(page), root = new NodeStub();
    const gate = sharedSettings(page), held = gate.held = deferred(), route = page.routes.get(down);
    shell.top = 'tools';
    const list = settingsPageFor('tools').mount(root, { path: 'tools', row: '', ctx: page.ctx });
    t.after(() => list.unmount());
    try {
        await settle();
        await switchOff(head(root, 'shelf').querySelector('[data-entry-switch]'), root);
        shell.top = 'tools/archive';
        await shell.show(false); // the editor reads T0 before the pending write lands
        page.routes.set(down, () => response({ error: 'unavailable' }, 503));
        held.resolve();
        await settle();
        await page.at('[data-mcp-test]').fire('click');
        assert.deepEqual([page.tested, page.said()], [[['MCP_SERVERS@1', 'MCP_SERVERS@1']], [MCP_TEST_WORKS, 'ok', false]]);
    } finally {
        held.resolve();
        page.routes.set(down, route);
        await settle();
        await page.at('[data-editor-discard]').fire('click');
    }
});

for (const ownSwitch of [false, true]) for (const [answer, ...words] of MCP_TEST_ANSWERS) test(
    `a masked Test is an earlier request once ${ownSwitch ? 'its switch' : 'a Settings read begun before it'} finds another window’s write (${words[1]})`, async t => {
    const gate = deferred(), reply = deferred(), page = await maskedPage(t, { typed: false, reply, answer });
    const { at } = page, key = 'X-Fixture-Key', rotated = 'rotated-fixture-value';
    sharedSettings(page);
    const settings = page.routes.get('/api/settings'), unavailable = () => response({ error: 'unavailable' }, 503);
    const readTokens = [];
    let reads = 0, saved = false, testing;
    page.routes.set('/api/mcp/status', unavailable);
    page.routes.set('/api/settings', async (url, init = {}) => {
        const writing = init.method === 'POST';
        if (!writing) reads += 1;
        await gate.promise; // The server takes the snapshot only after this gate.
        if (saved) return unavailable();
        const result = await settings(url, init);
        if (writing && result.ok) {
            saved = true;
            const row = page.server.values.MCP_SERVERS[0];
            if (row.headers[key] === MASK) row.headers[key] = rotated; // The settings writer keeps the saved value under a mask.
        } else if (result.ok) readTokens.push((await result.json())._meta.tokens.MCP_SERVERS);
        return result;
    });
    try {
        if (!ownSwitch) {
            await shellOf(page).show();
            assert.equal(reads, 1, 'Settings GET is already waiting to take its snapshot');
        }
        const press = () => at('[data-mcp-test]').fire('click');
        testing = press();
        await settle();
        assert.deepEqual(page.tested, [[T0, T0]]);
        saveElsewhere(page, [{ ...ARCHIVE, headers: { [key]: rotated } }]);
        gate.resolve();
        if (ownSwitch) {
            await switchOff(at('[data-entry-switch]'));
            const row = page.server.values.MCP_SERVERS[0];
            assert.deepEqual([page.server.posts.map(post => post.precondition.MCP_SERVERS), page.server.tokens.MCP_SERVERS,
                row.enabled, row.headers[key]], [[T1], 2, false, rotated]);
            assert.ok(reads > 1, 'Settings was read again after the switch');
        } else await settle();
        assert.deepEqual(readTokens, [T1]);
        assert.equal(at('[data-mcp-header-field="value"]').getAttribute('value'), MASK);
        assert.equal(page.handle.unsaved(), false);

        reply.resolve();
        await testing;
        assert.equal(mcpStatusSeen(), null, 'the Test’s own status read also failed');
        assert.deepEqual(page.said(), [`Earlier request: ${words[0]}`, 'warn', false]);
        if (!ownSwitch) {
            await press();
            assert.deepEqual([page.tested, page.said()], [[[T0, T0], [T1, T1]], [...words, false]]);
        }
    } finally {
        gate.resolve(); reply.resolve();
        await testing; await settle();
    }
});

test('a masked draft Test refused before its switch receipt can be retried with the draft intact', async t => {
    const receipt = deferred(), page = await maskedPage(t, { receipt }), { at } = page, advice = [];
    const press = () => at('[data-mcp-test]').fire('click');
    let refused;
    try {
        await switchOff(at('[data-entry-switch]')); // Stored as T1; the POST reply is still held.
        assert.deepEqual(page.server.posts.map(post => post.precondition.MCP_SERVERS), [T0]);
        assert.equal(at('[data-mcp-test]').disabled, false);
        refused = press();
        await settle();
        advice.push(page.said()[0]);
        receipt.resolve();
        await refused;
        await settle();
        advice.push(page.said()[0]);
        assert.deepEqual(page.said().slice(1), ['warn', false], 'the refusal is still visible');
        for (const text of advice) assert.match(text, /Not tested: .*press Test again/i);
        assert.deepEqual(page.tested, [[T0, T1]], 'the refusal did not retry on its own');

        assert.equal(at('[data-mcp-test]').disabled, false);
        await press();
        const sent = page.drafts.map(({ name, headers }) => [name, headers['X-Fixture-Key']]);
        assert.deepEqual([page.tested, sent, page.said(), page.handle.unsaved()],
            [[[T0, T1], [T1, T1]], [['Edited', MASK], ['Edited', MASK]], [MCP_TEST_WORKS, 'ok', false], true]);
    } finally {
        receipt.resolve();
        await refused; await settle();
        if (page.handle.unsaved()) await at('[data-editor-discard]').fire('click');
    }
});

// A switch's read can retire a Test of the original list. A late answer cannot retire a Test of a newer form.
const [T2, ROTATED] = ['MCP_SERVERS@2', { 'X-Fixture-Key': 'rotated-fixture-value' }];

for (const [what, switchFirst, elsewhere, posted] of [
    ['another address stops a switch before writing', false, { ...MOVED, headers: { 'X-Fixture-Key': MASK } }, []],
    ['an earlier switch reads a changed hidden value but its write is refused', true, { ...ARCHIVE, headers: ROTATED }, [T1]],
]) for (const [answer, ...words] of MCP_TEST_ANSWERS) test(`masked Test and switch: ${what} (${words[1]})`, async t => {
    const reply = deferred(), page = await maskedPage(t, { typed: false, reply, answer }), { at } = page, readTokens = [];
    sharedSettings(page);
    const settings = page.routes.get('/api/settings'), unavailable = () => response({ error: 'unavailable' }, 503);
    let testing;
    page.server.answers.push(() => response({ saved: false, error: 'Fixture refused' }, 400));
    page.routes.set('/api/mcp/status', unavailable);
    page.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method === 'POST') return settings(url, init);
        if (readTokens.length) return unavailable(); // Only the switch's own GET is answered.
        const result = await settings(url, init);
        readTokens.push((await result.json())._meta.tokens.MCP_SERVERS);
        return result;
    });
    const gate = holdRead(page); // The snapshot is taken only after this gate.
    const press = async () => {
        testing = at('[data-mcp-test]').fire('click');
        await settle();
        assert.deepEqual(page.tested, [[T0, T0]]);
    };
    try {
        if (!switchFirst) await press();
        await switchOff(at('[data-entry-switch]'));
        if (switchFirst) await press();
        saveElsewhere(page, [elsewhere]);
        gate.resolve();
        await settle();
        assert.deepEqual([readTokens, page.server.posts.map(post => post.precondition.MCP_SERVERS), page.server.tokens.MCP_SERVERS],
            [[T1], posted, 1], 'the switch read T1 and stored nothing');
        reply.resolve();
        await testing;
        assert.equal(mcpStatusSeen(), null, 'no later read succeeded');
        assert.deepEqual(page.said(), [`Earlier request: ${words[0]}`, 'warn', false]);
    } finally {
        gate.resolve(); reply.resolve();
        await testing; await settle();
    }
});

for (const held of ['POST', 'GET']) for (const [answer, ...words] of MCP_TEST_ANSWERS) test(
    `masked Test and switch: the newer form's result stands after a late ${held} (${words[1]})`, async t => {
    const late = deferred(), page = await maskedPage(t, { typed: false, answer }), { at } = page;
    sharedSettings(page);
    const settings = page.routes.get('/api/settings'), token = () => page.server.tokens.MCP_SERVERS || 0;
    page.routes.set('/api/settings', async (url, init = {}) => {
        const result = await settings(url, init); // Read or stored now; only the reply is late.
        if ((init.method || 'GET') !== held) return result;
        page.routes.set('/api/settings', settings);
        await late.promise;
        return result;
    });
    try {
        await switchOff(at('[data-entry-switch]'));
        assert.equal(token(), held === 'POST' ? 1 : 0);
        for (let i = token(); i < 2; ++i) saveElsewhere(page, [{ ...page.server.values.MCP_SERVERS[0], headers: ROTATED }]);
        await shellOf(page).show();
        await at('[data-mcp-test]').fire('click');
        assert.deepEqual([page.tested, page.said()], [[[T2, T2]], [...words, false]]);
        late.resolve();
        await settle();
        assert.deepEqual([page.server.posts.map(post => post.precondition.MCP_SERVERS), token(), page.server.values.MCP_SERVERS[0].enabled],
            [[T0], 2, held === 'GET']);
        assert.deepEqual(page.said(), [...words, false]);
    } finally { late.resolve(); await settle(); }
});

// The switch was pressed on T0 but its read has not taken a snapshot yet. The Test is of T1, which the page has read since.
for (const [what, elsewhere, refused, posted, stored] of [
    ['its write is accepted', { ...ARCHIVE, headers: { 'X-Fixture-Key': 'second-fixture-value' } }, false, [T2], [3, false]],
    ['its write is refused', { ...ARCHIVE, headers: { 'X-Fixture-Key': 'second-fixture-value' } }, true, [T2], [2, true]],
    ['another address stops it before writing', { ...MOVED, headers: ROTATED }, false, [], [2, true]],
]) for (const [answer, ...words] of MCP_TEST_ANSWERS) test(
    `a masked Test of a reread list is an earlier request once an older switch reads a newer one: ${what} (${words[1]})`, async t => {
    const reply = deferred(), page = await maskedPage(t, { typed: false, reply, answer }), { at } = page, readTokens = [];
    const shell = shellOf(page), unavailable = () => response({ error: 'unavailable' }, 503);
    sharedSettings(page);
    const settings = page.routes.get('/api/settings');
    page.routes.set('/api/settings', async (url, init = {}) => {
        const result = await settings(url, init);
        if (init.method !== 'POST') readTokens.push((await result.json())._meta.tokens.MCP_SERVERS);
        return result;
    });
    const gate = holdRead(page); // Holds the switch's GET only; its snapshot is taken after this gate.
    let testing;
    try {
        await switchOff(at('[data-entry-switch]'));
        saveElsewhere(page, [{ ...ARCHIVE, headers: ROTATED }]);
        await shell.show();
        testing = at('[data-mcp-test]').fire('click');
        await settle();
        assert.deepEqual([page.tested, readTokens, page.server.posts.length], [[[T1, T1]], [T1], 0],
            'the Test of T1 was accepted while the switch still waited for its read');

        saveElsewhere(page, [elsewhere]);
        if (refused) page.server.answers.push(() => response({ saved: false, error: 'Fixture refused' }, 400));
        page.routes.set('/api/mcp/status', unavailable);
        page.routes.set('/api/settings', (url, init = {}) => (init.method === 'POST' ? settings(url, init) : unavailable()));
        gate.resolve();
        await settle();
        assert.deepEqual([readTokens, page.server.posts.map(post => post.precondition.MCP_SERVERS)], [[T1, T2], posted],
            'only the switch read T2');
        assert.deepEqual([page.server.tokens.MCP_SERVERS, page.server.values.MCP_SERVERS[0].enabled], stored);

        reply.resolve();
        await testing;
        assert.equal(mcpStatusSeen(), null, 'no later read succeeded');
        assert.deepEqual(page.said(), [`Earlier request: ${words[0]}`, 'warn', false]);
    } finally {
        gate.resolve(); reply.resolve();
        await testing; await settle();
    }
});

// Another page's edit reads T1 or T2. The page opened since tested T2. The edit stores nothing;
// the list may also change after the edit's read, before its conditional write.
for (const [what, button, sent, { answer, agreed = true, fresh = false, down = false, conflict = false } = {}] of [
    ['a Remove refused for the changed list', 'remove', [T1]],
    ['a Remove refused for the changed list', 'remove', [T1], { down: true }],
    ['a Remove conflicting after its read', 'remove', [T2], { fresh: true, conflict: true }],
    ['a Remove conflicting after its read', 'remove', [T2], { fresh: true, conflict: true, down: true }],
    ['a refused Remove', 'remove', [T1], { answer: [{ saved: false, error: 'Fixture refused' }, 400] }],
    ['a cancelled Save', 'save', [], { agreed: false }],
    ['a refused Save', 'save', [T1], { answer: [{ saved: false, error: 'Fixture refused' }, 400] }],
    ['an unconfirmed Save', 'save', [T1], { answer: [{ error: 'Fixture reply lost' }, 502] }],
    ['a refused Save of the tested list', 'save', [T2], { answer: [{ saved: false, error: 'Fixture refused' }, 400], fresh: true }],
]) test(`a masked Test after ${what} on another page${down ? ' while the status is down' : ''}`, async t => {
    const masked = { ...SHELF, headers: { 'X-Fixture-Key': MASK } }, rotated = { ...ARCHIVE, headers: ROTATED }, late = deferred();
    const page = await maskedPage(t, { beside: [masked], typed: false }), shell = shellOf(page), form = new NodeStub();
    sharedSettings(page);
    page.ctx.ask = async () => agreed;
    shell.top = 'tools/shelf';
    const shelf = await settingsPageFor(shell.top).mount(form, { path: shell.top, row: '', ctx: page.ctx });
    t.after(() => shelf.unmount());
    const settings = page.routes.get('/api/settings'), status = page.routes.get('/api/mcp/status');
    let reads = 0, editing;
    try {
        await settle();
        await typeInto(form.querySelector('[data-mcp-header-field="value"]'), 'typed-fixture-value');
        saveElsewhere(page, [rotated, masked]);
        page.routes.set('/api/settings', async (...args) => {
            page.routes.set('/api/settings', settings);
            const early = fresh ? null : await settings(...args); // Read now, at T1; only the reply is late.
            await late.promise;
            const snapshot = early || await settings(...args);
            if (conflict) saveElsewhere(page, [{ ...ARCHIVE, headers: { 'X-Fixture-Key': 'another-fixture-value' } }, masked]);
            return snapshot;
        });
        const control = form.querySelector(`[data-editor-${button}]`);
        editing = control.fire('click', { target: control });
        await settle();
        saveElsewhere(page, [rotated, masked]);
        shell.top = 'tools/archive';
        await shell.show(false);
        await page.at('[data-mcp-test]').fire('click');
        assert.deepEqual([page.tested, page.said()], [[[T2, T2]], [MCP_TEST_WORKS, 'ok', false]]);

        page.routes.set('/api/mcp/status', () => { reads += 1; return down ? response({ error: 'unavailable' }, 503) : status(); });
        if (answer) page.server.answers.push(() => response(...answer));
        late.resolve();
        await editing;
        await settle();
        assert.deepEqual(page.said(), down || conflict ? [`Earlier request: ${MCP_TEST_WORKS}`, 'warn', false] : [MCP_TEST_WORKS, 'ok', false]);
        assert.deepEqual([reads, page.tested.length, page.server.posts.map(post => post.precondition.MCP_SERVERS)], [fresh && !conflict ? 0 : 1, 1, sent]);
        if (conflict) assert.equal(page.server.values.MCP_SERVERS.length, 2);
    } finally {
        late.resolve();
        await editing;
        await settle();
        page.routes.set('/api/mcp/status', status);
        await form.querySelector('[data-editor-discard]').fire('click');
        await settle();
    }
});

test('a Remove conflicting with a new address keeps the draft and pairs the next status with that list', async t => {
    const page = await maskedPage(t, {}), remove = page.at('[data-editor-remove]');
    page.ctx.ask = async () => true;
    try {
        saveElsewhere(page, [MOVED]);
        await remove.fire('click', { target: remove });
        await settle();
        assert.deepEqual([page.handle.unsaved(), page.server.posts.length, mcpStatusSeen()?.server_list_token], [true, 0, T1]);
        assert.equal(page.at('[data-mcp-field="name"]').value, 'Edited');
    } finally { await page.at('[data-editor-discard]').fire('click'); await settle(); }
});

for (const changed of [false, true]) test(`a draft keeps its masked values through its own switch only from the revision it saw (other write: ${changed})`, async t => {
    const entry = { ...ARCHIVE, headers: { 'X-Fixture-Key': MASK } };
    const page = await open(t, 'tools/archive', { values: { MCP_SERVERS: [entry] }, status: needed() });
    sharedSettings(page);
    const at = selector => page.container.querySelector(selector), sent = [];
    page.routes.set('/api/mcp/test', (_url, init) => { sent.push(JSON.parse(init.body)); return response({ ok: true, tool_count: 1 }); });
    await typeInto(at('[data-mcp-field="name"]'), 'Edited');
    if (changed) saveElsewhere(page, [{ ...entry, headers: { 'X-Fixture-Key': 'other' } }]);
    const toggle = at('[data-entry-switch]');
    toggle.checked = false;
    await toggle.fire('change', { target: toggle });
    await settle();
    await at('[data-mcp-test]').fire('click');
    assert.equal(page.server.posts.length, 1);
    assert.equal(sent[0].if_unchanged.MCP_SERVERS, changed ? 'MCP_SERVERS@0' : 'MCP_SERVERS@1');
    assert.equal(sent[0].server.name, 'Edited');
    await at('[data-editor-discard]').fire('click');
    await settle();
});

for (const [operation, confirmed] of [['save', 'Saved'], ['discard', 'Current settings loaded.']]) {
    for (const [http, during] of [[200, false], [409, false], [200, true]]) {
        test(`${operation} owns the result line when Test answers ${http} ${during ? 'during' : 'after'} it`, async t => {
            const entry = { ...ARCHIVE, headers: { 'X-Fixture-Key': MASK } };
            const page = await open(t, 'tools/archive', { values: { MCP_SERVERS: [entry] }, status: needed() });
            const at = selector => page.container.querySelector(selector);
            const late = deferred(), settingsGate = deferred(), settings = page.routes.get('/api/settings');
            page.routes.set('/api/mcp/test', async () => {
                await late.promise;
                return response(http === 200 ? { ok: true, tool_count: 2 } : { ok: false, code: 'MCP_SETTINGS_CHANGED', error: 'Fixture changed' }, http);
            });
            await typeInto(at('[data-mcp-field="name"]'), 'Edited archive');
            const testing = at('[data-mcp-test]').fire('click');
            await settle();
            page.routes.set('/api/settings', async (...args) => { await settingsGate.promise; return settings(...args); });
            const changing = at(`[data-editor-${operation}]`).fire('click');
            try {
                await settle();
                assert.equal(at(`[data-editor-${operation}]`).disabled, true);
                if (during) {
                    late.resolve();
                    await testing;
                    assert.equal(at('[data-mcp-test]').disabled, true, `Test waits while only ${operation} is pending`);
                }
                settingsGate.resolve();
                await changing;
                await settle();
                assert.equal(at('[data-mcp-message]')._text, confirmed);
            } finally { settingsGate.resolve(); late.resolve(); await Promise.all([testing, changing]); await settle(); }
            assert.deepEqual([at('[data-mcp-message]')._text, at('[data-mcp-message]').dataset.tone, at('[data-mcp-test]').disabled], [confirmed, 'ok', false]);
            assert.equal(page.server.posts.length, operation === 'save' ? 1 : 0);
        });
    }
}

test('a typed form\'s conflict stays before the answer of its Test, and Discard brings none of that answer back', async (t) => {
    const page = await openArchive(t), gate = deferred();
    page.routes.set('/api/mcp/test', async () => { await gate.promise; return response({ ok: true, tool_count: 2 }); });
    const message = () => page.container.querySelector('[data-mcp-message]')._text;
    await typeInto(page.container.querySelector('[data-mcp-field="name"]'), 'Archive (edited)');
    const testing = page.container.querySelector('[data-mcp-test]').fire('click');
    try {
        await settle();
        assert.equal(message(), 'Testing the connection...');
        saveElsewhere(page, [MOVED]);
        applyMcpSettings(page.server.document());
        assert.match(message(), HELD);
    } finally { gate.resolve(); await testing; await settle(); }
    assert.match(message(), HELD);
    await page.container.querySelector('[data-editor-discard]').fire('click');
    await settle();
    assert.equal(message(), 'Current settings loaded.');
});

test('returning to the same mounted page retires both progress and late answers, including Test', async (t) => {
    const page = await openArchive(t);
    const slot = page.container.querySelector('[data-mcp-sign-in]');
    const responseGate = deferred(), sent = [];
    for (const step of ['sign-in', 'refresh', 'test']) page.routes.set(`/api/mcp/${step}`, async () => {
        sent.push(step);
        await responseGate.promise;
        return response(step === 'test' ? { ok: true, tool_count: 1 } : { ok: false, reason: 'no_self_registration', error: 'Previous visit' });
    });
    const first = pressStep(slot, 'begin');
    const second = page.container.querySelector('[data-mcp-refresh]').fire('click');
    const third = page.container.querySelector('[data-mcp-test]').fire('click');
    const lines = () => ['[data-mcp-sign-in-result="begin"]', '[data-mcp-refresh-result]', '[data-mcp-message]'].map(selector => page.container.querySelector(selector)._text || '');
    try {
        await settle();
        assert.deepEqual(sent, ['sign-in', 'refresh', 'test']);
        assert.ok(lines().every(Boolean));
        page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/archive' } }));
        await settle();
        assert.deepEqual(lines(), ['', '', '']);
    } finally { responseGate.resolve(); await Promise.all([first, second, third]); await settle(); }
    assert.deepEqual(lines(), ['', '', '']);
    assert.equal(page.container.querySelector('.mcp-sign-in-details').hasAttribute('open'), false);
});

for (const statusFirst of [false, true]) {
    test(`a held form whose ID now names another saved server shows none of its status, tools or sign-in until Discard (${statusFirst ? 'status' : 'settings'} read first)`, async (t) => {
        const page = await openArchive(t);
        const field = (name) => page.container.querySelector(`[data-mcp-field="${name}"]`);
        const state = () => page.container.querySelector('[data-mcp-state]');
        await typeInto(field('name'), 'Archive (edited)');
        // Another window saves a local program under this ID; the status of that list has its tools and their weight.
        page.server.values.MCP_SERVERS = [{ id: 'archive', name: 'Shelf', enabled: true, transport: 'stdio', command: 'fixture-shelf' }];
        page.server.tokens.MCP_SERVERS = 1;
        page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, server_list_token: 'MCP_SERVERS@1',
            weights: { map_tokens: 40, schema_tokens_from_task_start: 0 }, servers: [{ id: 'archive', enabled: true, transport: 'stdio', tool_count: 1,
                listed_at: '2026-12-20T09:00:00Z', schema_tokens: 900, map_tokens: 40, tools: [{ name: 'shelf_search', description: 'Searches the shelf.' }] }] }));
        try {
            if (!statusFirst) applyMcpSettings(page.server.document());
            await refreshStatus();  // a status of the newer list reads that list first itself
            assert.equal(field('name').value, 'Archive (edited)', 'the typed form stays');
            assert.equal(settingsPageFor('tools/archive').title('tools/archive'), 'Archive (edited)', 'the page is titled by the retained form');
            assert.deepEqual([state().textContent, state().dataset.tone], ['Unsaved changes · not on the saved list', 'warn']);
            assert.match(page.container.querySelector('[data-editor-result]').textContent, HELD);
            assert.deepEqual([page.container.querySelector('[data-mcp-facts]').innerHTML, page.container.querySelector('.mcp-tools-disclosure'),
                page.container.querySelector('[data-mcp-weight]').hidden, page.container.querySelector('[data-mcp-sign-in]').hidden], ['', null, true, true]);
            assert.ok(!page.container.textContent.includes('shelf_search'));
            assert.equal(page.container.querySelector('[data-mcp-refresh]').disabled, true);
            assert.equal(page.handle.unsaved(), true);
        } finally {
            await page.container.querySelector('[data-editor-discard]').fire('click');
            await settle();
        }
        assert.equal(field('command').getAttribute('value'), 'fixture-shelf');
        assert.match(state().textContent, /^1 tool · listed/);
        assert.ok(page.container.querySelector('.mcp-tools-disclosure'));
    });
}

test('a previously unique server now has two claimants: neither gets the held draft, which survives their repair', async (t) => {
    const original = { ...NOTES, id: 'archive' };
    const page = await openArchive(t);
    await typeInto(page.container.querySelector('[data-mcp-field="name"]'), 'My revised archive');
    applyMcpSettings({ MCP_SERVERS: [original, { ...original, enabled: false }] });
    assert.equal(page.container.querySelector('[data-mcp-card]'), null);
    assert.equal(page.container.querySelectorAll('[data-mcp-twin]').length, 2);
    assert.deepEqual(collectMcpSettings().MCP_SERVERS.map(row => [row.name, row.enabled]), [['Notes', true], ['Notes', false]]);
    applyMcpSettings({ MCP_SERVERS: [original] });
    assert.equal(page.container.querySelector('[data-mcp-field="name"]').getAttribute('value'), 'My revised archive');
    assert.ok(page.handle.unsaved());
    await page.container.querySelector('[data-editor-discard]').fire('click');
    await settle();
});

test('a pasted return consumes only its own address; a second finish waits for the first status', async (t) => {
    const page = await openArchive(t);
    const reply = deferred(), status = deferred(), sent = [];
    page.routes.set('/api/mcp/sign-in', async (_url, init) => { sent.push(JSON.parse(init.body)); await reply.promise; return response({ ok: true }); });
    page.routes.set('/api/mcp/status', async () => { await status.promise; return statusOfArchive({ sign_in: { state: 'signed_in' } })(); });
    const slot = () => page.container.querySelector('[data-mcp-sign-in]');
    const address = () => slot().querySelector('[data-mcp-sign-in-returned]');
    const finish = () => slot().fire('click', { target: action(slot(), 'complete') });
    address().value = 'https://app.example.test/return?code=first';
    const first = finish();
    await settle();
    const second = address().value = 'https://app.example.test/return?code=second';
    reply.resolve();
    await settle();
    assert.equal(address().value, second);
    const other = finish();
    await settle();
    status.resolve();
    await Promise.all([first, other]);
    await settle();
    assert.equal(sent.length, 1);
    assert.equal(address().value, second);
});

test('Refresh calls a list confirmed only when it finished, was published and counted; any other answer says what did not happen', async (t) => {
    const page = await openArchive(t);
    const sent = [];
    const answers = [];
    page.routes.set('/api/mcp/refresh', async (_url, init) => { sent.push(JSON.parse(init.body)); return response(...answers.shift()); });
    const listed = () => page.container.querySelector('[data-mcp-refresh-result]');  // in the head of the tools it lists
    const refresh = async (data, status = 200) => {
        answers.push([data, status]);
        await page.container.querySelector('[data-mcp-refresh]').fire('click');
        await settle();
        return [listed()._text, listed().dataset.tone, listed().querySelector('.ui-result-details')?.textContent || ''];
    };
    const listing = { server_id: 'archive', ok: true, complete: true, published: true, listed_at: '2026-12-20T10:00:00Z' };
    assert.deepEqual(await refresh({ ...listing, tool_count: 0 }), ['Listed again. 0 tools discovered. No tool was called.', 'ok', '']);
    assert.deepEqual(sent, [{ server_id: 'archive', if_unchanged: { MCP_SERVERS: 'MCP_SERVERS@0' } }]);
    assert.ok(listed().closest('.settings-card-head').querySelector('[data-mcp-refresh]'), 'beside Refresh');
    assert.equal(page.container.querySelector('[data-mcp-message]')._text || '', '', 'the line beside Save stays for Save and Test');
    assert.deepEqual(await refresh(listing), ['The tool list was not confirmed.', 'warn', ''], 'no count is unknown, never zero');
    assert.deepEqual(await refresh({ server_id: 'archive', ok: true }), ['The tool list was not confirmed.', 'warn', ''], 'an older host');
    assert.deepEqual(await refresh({ server_id: 'archive', ok: false, complete: false, published: true, retained_previous: true, tool_count: 3,
        listed_at: '2026-12-19T10:00:00Z', code: 'MCP_REFRESH_ERROR', error: 'HTTP 401 from mcp.example.test' }),
    ['Listing failed. The previous tool list was kept.', 'danger', 'HTTP 401 from mcp.example.test']);
    assert.deepEqual(await refresh({ server_id: 'archive', ok: false, code: 'MCP_REFRESH_STALE', error: 'settings changed' }),
        ['The connection or its access changed while it was listing, so that list was set aside. Check the current settings.', 'warn', 'settings changed']);
    // Asked for a sign-in or a wider grant before it listed: the step is the sign-in its page offers now, never Refresh again.
    assert.deepEqual(await refresh({ server_id: 'archive', ok: false, code: 'MCP_AUTH_REQUIRED', retained_previous: true, tool_count: 3,
        error: 'HTTP 403 insufficient_scope' }),
    ['The server asked for a sign-in or more access before listing its tools. Press Sign in again above.', 'warn', 'HTTP 403 insufficient_scope']);
    assert.deepEqual(await refresh({ ...listing, tool_count: 2, published: false, publication_error: 'disk full' }),
        ['Listed, but the catalog was not published.', 'warn', 'disk full']);
    // Part of the list arrived and its catalog was not published: both are said, both raw texts under Details.
    assert.deepEqual(await refresh({ server_id: 'archive', ok: true, complete: false, published: false, tool_count: 1, error: 'stream closed',
        publication_error: 'disk full' }), ['Only part of its tool list arrived. The catalog was not published.', 'warn', 'stream closed\ndisk full']);
    assert.deepEqual(await refresh({ error: 'internal error' }, 500), ['Refresh failed.', 'danger', 'internal error']);

    // Every server at once: one that did not confirm its list is counted, its page says why.
    const list = new NodeStub();
    const handle = settingsPageFor('tools').mount(list, { path: 'tools', ctx: page.ctx });
    t.after(() => handle.unmount());
    await settle();
    const all = list.querySelector('[data-tools-action="tools:refresh"]');
    const result = all.closest('[data-setting-row]').querySelector('[data-setting-result]');
    page.routes.set('/api/mcp/refresh', async () => response({ refreshed: { archive: { ...listing, tool_count: 3 }, files: { ok: false, error: 'exit 1' } } }));
    await list.fire('click', { target: all });
    await settle();
    assert.deepEqual([result._text, result.dataset.tone], ['One server did not confirm a tool list. Check its settings.', 'warn']);
    page.routes.set('/api/mcp/refresh', async () => response({ ok: true }));
    await list.fire('click', { target: all });
    await settle();
    assert.deepEqual([result._text, result.dataset.tone], ['The tool lists were not confirmed.', 'warn']);
    page.routes.set('/api/mcp/refresh', async () => response({ refreshed: { archive: { ...listing, tool_count: 3 } } }));
    await list.fire('click', { target: all });
    await settle();
    assert.deepEqual([result._text, result.dataset.tone], ['Listed again. No tool was called.', 'ok']);
});

// A server that does not work (mcp_recovery.js mcpMove) leads its page and its line of the list with the cause and the one button.
const DOWN = 'ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception) [ConnectError: All connection attempts failed]';
const stoppedRow = { listed_at: LISTED_AT, last_error: DOWN, latest_attempt: { ok: false, at: '2026-12-20T12:00:00Z', error: DOWN, partial: false },
    latest_call: { ok: false, code: 'MCP_TIMEOUT', at: '2026-12-20T12:00:00Z', since: '2026-12-20T12:00:00Z' } };
const healthyRow = { tool_count: 4, listed_at: LISTED_AT, latest_attempt: { ok: true, at: LISTED_AT, error: '', partial: false } };

test('a server that stopped leads its page with the cause and Reconnect: one question, then why it did not help with the button kept, and "Answers again" only for a list the server gave', async (t) => {
    const path = 'tools/archive', sent = [], gates = [];
    const page = await open(t, path, { values: { MCP_SERVERS: [ARCHIVE] }, status: statusOfArchive(stoppedRow) });
    page.routes.set('/api/mcp/refresh', (_url, init) => { sent.push(JSON.parse(init.body)); const gate = deferred(); gates.push(gate); return gate.promise; });
    const lead = page.container.querySelector('[data-mcp-lead]');
    const [state, button, retry] = ['[data-mcp-state]', '[data-mcp-lead-act]', '[data-mcp-status-retry]'].map((part) => lead.querySelector(part));
    const says = () => [state.textContent, state.dataset.tone, button.hidden ? '' : button.textContent, retry.hidden ? '' : retry.textContent];
    const press = async () => { await button.fire('click', { target: button }); await settle(); };
    const answer = async (body, status = 200) => { gates.at(-1).resolve(response(body, status)); await settle(); };
    assert.deepEqual(says(), ['Stopped · no answer in time', 'warn', 'Reconnect', '']);
    assert.deepEqual(sent, [], 'showing the page asks nothing');

    button.focus();
    await press();
    await press();
    assert.deepEqual(sent, [{ server_id: 'archive', if_unchanged: { MCP_SERVERS: 'MCP_SERVERS@0' } }], 'one question, for the list shown here');
    assert.deepEqual([says(), button.getAttribute('aria-disabled'), page.document.activeElement === button, state.getAttribute('role')],
        [['Stopped · asking again...', 'warn', 'Reconnect', ''], 'true', true, 'status'], 'held without losing the focus');
    await answer({ server_id: 'archive', ok: false, published: true, retained_previous: true, tool_count: 3, error: DOWN });
    assert.deepEqual([says(), button.getAttribute('aria-disabled')], [['Stopped · its tools still could not be listed', 'warn', 'Reconnect', ''], null]);
    assert.equal(lead.querySelector('.ui-result-details').textContent, DOWN, 'the server\'s raw words behind Details');
    assert.equal(page.container.querySelector('[data-mcp-refresh-result]')._text || '', '', 'Refresh was not pressed');

    for (const [body, status, words] of [[{ server_id: 'archive', ok: false, not_started: true, error: 'MCP listing NOT STARTED: paused' }, 200, 'Listing did not start.'],
        [{ ok: false, code: 'MCP_SETTINGS_CHANGED', error: 'changed' }, 409, 'Nothing was done: the server list changed elsewhere. Check the current settings, then try again.']]) {
        const reads = page.server.reads;
        await press();
        await answer(body, status);
        assert.deepEqual(says(), [`Stopped · ${words}`, 'warn', 'Reconnect', '']);
        assert.equal(page.server.reads > reads, status === 409, 'a refused question reads the saved list again');
    }

    // While nothing can be read the way out is Retry, never both.
    page.routes.set('/api/mcp/status', () => response({ error: 'unavailable' }, 503));
    await refreshStatus();
    assert.deepEqual(says(), ['MCP status unavailable', 'warn', '', 'Retry']);
    page.routes.set('/api/mcp/status', statusOfArchive(stoppedRow));
    await refreshStatus();

    await press();
    page.routes.set('/api/mcp/status', statusOfArchive(healthyRow));
    await answer({ server_id: 'archive', ok: true, complete: true, published: true, tool_count: 4, listed_at: LISTED_AT });
    assert.deepEqual([says(), lead.querySelector('.ui-result-details')], [['Answers again · 4 tools', 'ok', '', ''], null]);
    // A call that fails after it is the newer fact; the next visit is told only what stands then.
    page.routes.set('/api/mcp/status', statusOfArchive({ ...healthyRow, latest_call: { ok: false, code: 'MCP_ERROR', at: '2026-12-20T13:00:00Z' } }));
    await refreshStatus();
    assert.deepEqual(says(), ['Stopped · the server could not be reached or refused the call', 'warn', 'Reconnect', '']);
    page.routes.set('/api/mcp/status', statusOfArchive(healthyRow));
    page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } }));
    await settle();
    assert.match(says()[0], /^4 tools · listed/);
    assert.deepEqual([says()[2], sent.length, page.server.posts], ['', 4, []]);
});

test('the words of a Reconnect end with what follows on its page: a Refresh, a Sign out, an edited address, which leaves no Reconnect until it is saved', async (t) => {
    const path = 'tools/archive', signed = { state: 'signed_in', since: LISTED_AT }, sent = [];
    const page = await open(t, path, { values: { MCP_SERVERS: [ARCHIVE] }, status: statusOfArchive({ ...stoppedRow, sign_in: signed }) });
    const find = (selector) => page.container.querySelector(selector), says = () => find('[data-mcp-state]').textContent;
    const press = async (node) => { await node.fire('click', { target: node }); await settle(); };
    const answers = (row, answer) => {
        page.routes.set('/api/mcp/status', statusOfArchive(row));
        page.routes.set('/api/mcp/refresh', async (_url, init) => { sent.push(JSON.parse(init.body)); return response({ server_id: 'archive', ok: true, complete: true, published: true, ...answer }); });
    };
    answers({ ...healthyRow, sign_in: signed }, { tool_count: 4 });
    await press(find('[data-mcp-lead-act]'));
    assert.equal(says(), 'Answers again · 4 tools');
    const NEWER = '2026-12-20T14:00:00Z', eight = { tool_count: 8, listed_at: NEWER, latest_attempt: { ok: true, at: NEWER, error: '', partial: false } };
    answers({ ...eight, sign_in: signed }, { tool_count: 8 });
    await press(find('[data-mcp-refresh]'));
    assert.match(says(), /^8 tools · listed/, 'one count, not two');

    page.routes.set('/api/mcp/status', statusOfArchive({ ...stoppedRow, sign_in: signed }));
    await refreshStatus();
    answers({ ...healthyRow, sign_in: signed }, { tool_count: 4 });
    await press(find('[data-mcp-lead-act]'));
    assert.equal(says(), 'Answers again · 4 tools');
    page.routes.set('/api/mcp/status', statusOfArchive({ ...healthyRow, sign_in: { state: 'sign_in_required', reason: 'signed_out' } }));
    await refreshStatus();
    assert.match(says(), /^4 tools · listed/, 'signed out: its ordinary state');

    // The usual cure of a stopped server is another address: until it is saved, a press would ask the old one.
    page.routes.set('/api/mcp/status', statusOfArchive({ ...stoppedRow, sign_in: signed }));
    await refreshStatus();
    const button = find('[data-mcp-lead-act]'), asked = sent.length;
    assert.deepEqual([says(), button.hidden], ['Stopped · no answer in time', false]);
    await typeInto(find('[data-mcp-field="url"]'), 'https://mcp.example.test/notes-moved');
    assert.deepEqual([says(), button.hidden], ['Stopped · no answer in time · save your changes first', true]);
    assert.equal(find('[data-mcp-sign-in-unsaved]').hidden, false);
    await press(button);
    assert.equal(sent.length, asked, 'nothing is asked');
    await press(find('[data-editor-discard]'));
    assert.deepEqual([says(), find('[data-mcp-lead-act]').hidden], ['Stopped · no answer in time', false]);
});

test('an answer to Reconnect says nothing of another server saved under that ID meanwhile, nor on the next visit of the page', async (t) => {
    const path = 'tools/archive', page = await open(t, path, { values: { MCP_SERVERS: [ARCHIVE] }, status: statusOfArchive(stoppedRow) });
    const listed = { server_id: 'archive', ok: true, complete: true, published: true, tool_count: 4 };
    const words = () => page.container.querySelector('[data-mcp-state]').textContent;
    const pressed = async (meanwhile) => {
        const gate = deferred();
        page.routes.set('/api/mcp/refresh', () => gate.promise);
        const button = page.container.querySelector('[data-mcp-mend]');
        await button.fire('click', { target: button });
        await settle();
        assert.equal(words(), 'Stopped · asking again...');
        await meanwhile();
        page.routes.set('/api/mcp/status', statusOfArchive(healthyRow));
        gate.resolve(response(listed));
        await settle();
    };
    await pressed(async () => { saveElsewhere(page, [MOVED]); applyMcpSettings(page.server.document()); });
    assert.match(words(), /^4 tools · listed/, 'its own state, and no word of an answer it did not give');
    page.routes.set('/api/mcp/status', statusOfArchive(stoppedRow));
    await refreshStatus();
    await pressed(async () => { page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } })); await settle(); });
    assert.match(words(), /^4 tools · listed/, 'the visit that asked is over');
});

test('on the list a stopped server says its cause on its own line with the button beside its switch; the press asks there and opens no page, and a correction has no button', async (t) => {
    const status = (row) => () => response({ enabled: true, sdk_available: true, servers: [{ id: 'archive', enabled: true, transport: 'streamable_http', tool_count: 3, ...row },
        { id: 'shelf', enabled: true, tool_count: 0, last_error: 'MCP_CONFIG_ERROR: unsupported transport', code: 'MCP_CONFIG_ERROR', sign_in_supported: false }] });
    const page = await open(t, 'tools', { values: { MCP_SERVERS: [ARCHIVE, SHELF] }, status: status(stoppedRow) });
    const sent = [], gate = deferred();
    page.routes.set('/api/mcp/refresh', async (_url, init) => { sent.push(JSON.parse(init.body).server_id); return gate.promise; });
    const line = (id) => { const one = head(page.container, id), button = one.querySelector('[data-entry-mend]');
        return [one.querySelector('[data-mcp-state]').textContent, button?.textContent || '', button?.getAttribute('aria-disabled') ?? null]; };
    assert.deepEqual(line('archive'), ['Stopped · no answer in time', 'Reconnect', null]);
    assert.deepEqual(line('shelf'), ['Stopped · its saved settings could not be loaded', '', null], 'its page says how it is corrected');
    await page.press(head(page.container, 'archive').querySelector('[data-entry-mend]'));
    await page.press(head(page.container, 'archive').querySelector('[data-entry-mend]'));
    assert.deepEqual([line('archive'), sent, page.opened], [['Stopped · asking again...', 'Reconnect', 'true'], ['archive'], []]);
    page.routes.set('/api/mcp/status', status(healthyRow));
    gate.resolve(response({ server_id: 'archive', ok: true, complete: true, published: true, tool_count: 4 }));
    await settle();
    assert.deepEqual(line('archive'), ['Answers again · 4 tools', '', null]);

    // The page of what has to be corrected says the same cause and offers no Open: this is the place.
    const own = new NodeStub();
    const mounted = await settingsPageFor('tools/shelf').mount(own, { path: 'tools/shelf', row: '', ctx: page.ctx });
    t.after(() => mounted.unmount());
    await settle();
    assert.deepEqual([own.querySelector('[data-mcp-state]').textContent, own.querySelector('[data-mcp-lead-act]').hidden], ['Stopped · its saved settings could not be loaded', true]);
    assert.equal(own.querySelector('[data-mcp-fix]').textContent, 'Correct its saved settings here, Save, then press Test.', 'the step; the cause is said once');
});

test('the lead offers a sign-in only from reads made for this visit, and a press begins it there', async (t) => {
    const page = await openArchive(t), status = deferred(), sent = [];
    const act = page.container.querySelector('[data-mcp-lead-act]');
    assert.deepEqual([act.textContent, act.hidden], ['Sign in again', false]);
    const good = page.routes.get('/api/mcp/status');
    page.routes.set('/api/mcp/status', async () => { await status.promise; return good(); });
    page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/archive' } }));
    await settle();
    assert.equal(act.hidden, true, 'while the page is checked anew no old sign-in is offered');
    status.resolve();
    await settle();
    assert.equal(act.hidden, false);
    page.routes.set('/api/mcp/sign-in', async (_url, init) => { sent.push(JSON.parse(init.body)); return response(NOT_SENT); });
    await act.fire('click', { target: act });
    await settle();
    assert.deepEqual(sent, [{ action: 'begin', server_id: 'archive', if_unchanged: { MCP_SERVERS: 'MCP_SERVERS@0' } }]);
    assert.equal(page.container.querySelector('[data-mcp-sign-in-result="begin"]')._text, NOT_SENT.error);
    assert.equal(page.container.querySelectorAll('[data-mcp-sign-in-action="begin"]').length, 1, 'one button on the page');
});

test('a local program, a skill\'s server and a duplicated ID say how they are mended and checked, whether or not anything failed', async (t) => {
    const page = await open(t, 'tools/files');
    const show = async (row, envelope = {}) => {
        page.routes.set('/api/mcp/status', () => response({ enabled: true, sdk_available: true, ...envelope,
            servers: [{ id: 'files', enabled: true, tool_count: 0, transport: 'stdio', ...row }] }));
        await refreshStatus();
        return page.container.querySelector('[data-mcp-fix]')?.textContent || '';
    };
    const program = 'If its tools report a sign-in or access problem, check the program’s sign-in and command; arguments and environment '
        + 'are under More. Save, then press Test.';
    assert.equal(await show({ last_error: 'exit 1' }), program);
    assert.equal(await show({ latest_call: { ok: false, code: 'MCP_TIMEOUT', at: '2026-12-20T10:00:00Z' } }), program);
    // A tool that answered with an error is an answer, and says nothing of why: the same words stand beside a healthy status.
    assert.equal(await show({ tool_count: 2, listed_at: '2026-12-20T09:00:00Z', latest_call: { ok: true, at: '2026-12-20T10:00:00Z' } }), program);
    assert.equal(await show({}), program);
    // Its skill sets it up; what the program needs outside Ouroboros is given there, and no Refresh is promised to mend it.
    for (const row of [{ skill: 'local_files', skill_error: 'disabled' }, { skill: 'local_files', tool_count: 1, listed_at: '2026-12-20T09:00:00Z' }]) {
        const hint = await show(row);
        assert.match(hint, /^The skill local_files runs this server and is set up on its card in Extensions › Skills\. .*give it outside Ouroboros\. Then retry what failed\.$/);
        assert.doesNotMatch(hint, /Refresh/);
    }
    assert.equal(await show({}, { sdk_available: false }),
        'MCP servers cannot run here, so this server can’t be checked now. The MCP servers list says why.', 'no step that cannot run');
    assert.match(await show({ code: 'MCP_ID_AMBIGUOUS', configured_count: 2 }),
        /^2 configured servers use this ID, so none of them runs\. This page can’t tell their saved values apart, so none of them is changed here\./);
    assert.deepEqual(page.server.posts, []);
});

test('a sign-in\'s or a Refresh\'s words: what its status offered goes with that status; what the step answered stays this visit, bare, through an unreadable status, new facts and a changed address, until the way back', async (t) => {
    const path = 'tools/archive';
    const page = await openArchive(t);
    // A fixed status, so only what this test changes changes it: signed in, as a finished sign-in leaves it.
    const row = { sign_in: { state: 'signed_in' }, listed_at: '2026-12-20T09:00:00Z' };
    const expired = { ...row, sign_in: { state: 'sign_in_required', reason: 'expired' } };
    page.routes.set('/api/mcp/status', statusOfArchive(row));
    await refreshStatus();
    page.routes.set('/api/mcp/sign-in', async () => response({ ok: true, listing: { ok: false, retained_previous: true, tool_count: 3, error: 'HTTP 502' } }));
    page.routes.set('/api/mcp/refresh', async () => response({ server_id: 'archive', ok: false, retained_previous: true, tool_count: 3, error: 'HTTP 502' }));
    const said = 'Signed in. Listing failed. The previous tool list was kept. Press Refresh to list its tools again.';
    const bare = 'The sign-in finished. Listing failed. The previous tool list was kept.';  // no claim or step a read made
    const kept = 'Listing failed. The previous tool list was kept.';
    const text = (selector) => page.container.querySelector(selector)?._text || '';
    const receipt = () => text('[data-mcp-sign-in-result="complete"]');
    const listed = () => text('[data-mcp-refresh-result]');
    const finish = async () => {
        const slot = page.container.querySelector('[data-mcp-sign-in]');
        slot.querySelector('[data-mcp-sign-in-returned]').value = 'https://ouroboros.example.test/mcp/return?state=fixture-state&code=fixture-code';
        await slot.fire('click', { target: action(slot, 'complete') });
        await settle();
    };
    const refresh = async () => { await page.container.querySelector('[data-mcp-refresh]').fire('click'); await settle(); };
    const shown = async () => { page.window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path } })); await settle(); };

    await finish();
    assert.equal(receipt(), said);
    await refreshStatus();
    assert.equal(receipt(), said, 'a read with the same facts keeps them');

    // The status cannot be read: Retry is the step; of the words, what the step answered stays, in a slot still seen.
    page.routes.set('/api/mcp/status', () => response({ error: 'unavailable' }, 503));
    await refreshStatus();
    assert.deepEqual([receipt(), page.container.querySelector('[data-mcp-status-retry]').hidden], [bare, false]);
    assert.equal(page.container.querySelector('[data-mcp-sign-in]').hidden, false);

    // New facts: the sign-in expired since; a newer listing.
    page.routes.set('/api/mcp/status', statusOfArchive(row));
    await refreshStatus();
    assert.equal(receipt(), bare, 'a status read again says nothing of it');
    await finish();
    assert.equal(receipt(), said);
    page.routes.set('/api/mcp/status', statusOfArchive(expired));
    await refreshStatus();
    assert.equal(receipt(), bare, 'never "Signed in." beside a fact that says it expired');
    await refresh();
    assert.equal(listed(), kept);
    page.routes.set('/api/mcp/status', statusOfArchive({ ...expired, listed_at: '2026-12-20T11:00:00Z' }));
    await refreshStatus();
    assert.equal(listed(), kept, 'a newer listing takes back none of what this one answered');

    // The way back: the owner leaves and returns; the old receipts go, what the form holds stays.
    page.routes.set('/api/mcp/status', statusOfArchive(row));
    await refreshStatus();
    await finish();
    await refresh();
    assert.deepEqual([receipt(), listed()], [said, kept]);
    page.container.querySelector('[data-mcp-sign-in-client-id]').value = 'fixture-own-app';
    await shown();
    assert.deepEqual([receipt(), listed()], ['', '']);
    assert.equal(page.container.querySelector('[data-mcp-sign-in-client-id]').value, 'fixture-own-app');

    // Its saved address changes elsewhere: the answer stays bare beside the sign-in of the server now shown; no receipt
    // beside Finish sign-in, pasted return or client ID of the old address stays.
    await finish();
    assert.equal(receipt(), said);
    applyMcpSettings({ MCP_SERVERS: [{ ...NOTES, id: 'archive', url: 'https://mcp.example.test/notes-moved' }] });
    assert.deepEqual([receipt(), text('[data-mcp-sign-in-result="begin"]'), page.container.querySelector('[data-mcp-sign-in-client-id]')?.value || ''],
        ['', `Earlier request: ${bare}`, '']);
    assert.deepEqual(page.server.posts, []);
});

test('Sign in again for a provider that registers no apps opens Sign-in options in place: the return address and client ID go there, nothing typed is lost, nothing signs out, and a begun sign-in spends its pair', async (t) => {
    const page = await openArchive(t);
    page.routes.set('/api/mcp/status', statusOfArchive({ sign_in: { state: 'signed_in' }, listed_at: '2026-12-20T09:00:00Z' }));
    await refreshStatus();
    const sent = [];
    const back = 'https://ouroboros.example.test/onboarding/static/provider-return.html';
    const answers = [{ ok: false, reason: 'no_self_registration', redirect_uri: back, error: `the provider registers no apps itself: register one there for the return address ${back}, `
        + 'then enter its client ID (and secret) under Sign in on this server’s card in Extensions → MCP servers' },
    { ok: false, reason: 'not_sent', error: 'Sign-in stopped before anything changed at the provider.' }];
    let gate = null;
    page.routes.set('/api/mcp/sign-in', async (_url, init) => { sent.push(JSON.parse(init.body)); await gate?.promise; return response(answers.shift()); });
    const slot = () => page.container.querySelector('[data-mcp-sign-in]');
    const said = () => slot().querySelector('[data-mcp-sign-in-result="begin"]');  // beside Sign in again, above Sign-in options
    const register = () => slot().querySelector('[data-mcp-sign-in-register]');
    const details = () => slot().querySelector('.mcp-sign-in-details');
    const field = (name) => slot().querySelector(`[data-mcp-sign-in-${name}]`);
    const begin = async () => { await pressStep(slot(), 'begin'); await settle(); };
    assert.deepEqual([details().hasAttribute('open'), action(slot(), 'begin').textContent, register().hidden], [false, 'Sign in again', true]);
    await begin();
    assert.deepEqual([said()._text, said().dataset.tone],
        ['Register an app with this provider, then enter its client ID under Sign-in options and press Sign in again.', 'danger']);
    assert.equal(details().hasAttribute('open'), true, 'Sign-in options open where the client ID goes');
    assert.deepEqual([register().hidden, register().querySelector('code[data-i18n-skip]').textContent], [false, back], 'the address to register, beside the client ID');
    details().removeAttribute('open');
    await details().fire('toggle');
    const reads = page.server.reads;
    await shellOf(page).show();
    assert.ok(page.server.reads > reads, 'show reads the settings again');
    assert.deepEqual([details().hasAttribute('open'), register().hidden], [false, false], 'the passive read leaves Sign-in options closed');
    field('client-id').value = 'fixture-own-app';
    await begin();
    assert.deepEqual(sent.map((body) => [body.action, body.client_id]), [['begin', undefined], ['begin', 'fixture-own-app']]);
    assert.equal(field('client-id').value, 'fixture-own-app', 'a sign-in that was not sent keeps the typed client ID');
    assert.equal(register().hidden, true, 'the address goes with the refusal that named it');
    assert.equal(page.container.querySelector('[data-mcp-sign-in-fact]').textContent, 'Signed in', 'nothing signed out');

    // A begun sign-in files the pair it was given: the spent pair leaves the form and its renewal sends none.
    const revision = { MCP_SERVERS: 'MCP_SERVERS@0' };
    field('client-secret').value = 'fixture-secret';
    answers.push({ ok: true, url: 'https://provider.example.test/authorize?state=fixture-one' });
    await begin();
    assert.deepEqual(sent.at(-1), { action: 'begin', server_id: 'archive', if_unchanged: revision, client_id: 'fixture-own-app', client_secret: 'fixture-secret' });
    assert.deepEqual([field('client-id').value, field('client-secret').value], ['', '']);
    answers.push({ ok: true, url: 'https://provider.example.test/authorize?state=fixture-two' });
    await begin();
    assert.deepEqual(sent.at(-1), { action: 'begin', server_id: 'archive', if_unchanged: revision });
    // Each part sent leaves the form, one typed while it was on its way stays: a client ID changed meanwhile never takes the
    // secret sent with the one before it.
    Object.assign(field('client-id'), { value: 'fixture-first-app' });
    Object.assign(field('client-secret'), { value: 'fixture-first-secret' });
    gate = deferred();
    answers.push({ ok: true, url: 'https://provider.example.test/authorize?state=fixture-three' });
    await begin();
    field('client-id').value = 'fixture-second-app';
    gate.resolve();
    await settle();
    assert.deepEqual([sent.at(-1).client_id, sent.at(-1).client_secret], ['fixture-first-app', 'fixture-first-secret']);
    assert.deepEqual([field('client-id').value, field('client-secret').value], ['fixture-second-app', '']);
    gate = null;
    answers.push({ ok: true, url: 'https://provider.example.test/authorize?state=fixture-four' });
    await begin();
    assert.deepEqual([sent.at(-1).client_id, sent.at(-1).client_secret], ['fixture-second-app', '']);
});

test('a step on a saved server names the list revision it was drawn from; a list changed elsewhere refuses it, and the page reads it again and repeats nothing', async (t) => {
    // A kept header value, so Test names the saved server too.
    const keyed = { ...NOTES, id: 'archive', headers: { 'X-Api-Key': '***set***' } };
    const page = await open(t, 'tools/archive', { values: { MCP_SERVERS: [keyed] },
        status: statusOfArchive({ sign_in: { state: 'sign_in_required', reason: 'expired' }, listed_at: '2026-12-20T09:00:00Z' }) });
    const sent = [];
    for (const url of ['/api/mcp/refresh', '/api/mcp/sign-in', '/api/mcp/test']) {
        page.routes.set(url, async (_url, init) => { sent.push([url, JSON.parse(init.body)]);
            return response({ ok: false, code: 'MCP_SETTINGS_CHANGED', error: 'MCP_SERVERS changed' }, 409); });
    }
    const text = (selector) => page.container.querySelector(selector)?._text || '';
    const reads = page.server.reads;
    await page.container.querySelector('[data-mcp-refresh]').fire('click');
    await settle();
    const slot = page.container.querySelector('[data-mcp-sign-in]');
    await pressStep(slot, 'begin');
    await settle();
    await page.container.querySelector('[data-mcp-test]').fire('click');
    await settle();
    const revision = { MCP_SERVERS: 'MCP_SERVERS@0' };
    assert.deepEqual(sent.map(([url, body]) => [url, body.if_unchanged]),
        [['/api/mcp/refresh', revision], ['/api/mcp/sign-in', revision], ['/api/mcp/test', revision]], 'each sent once, none again by itself');
    assert.equal(sent[2][1].server_id, 'archive');
    for (const place of ['[data-mcp-refresh-result]', '[data-mcp-sign-in-result="begin"]', '[data-mcp-message]']) {
        assert.match(text(place), /^Nothing was done: the server list changed elsewhere\. Check the current settings, then try again\.$/, place);
    }
    assert.ok(page.server.reads >= reads + 3, 'each refusal reads the saved list again');
    // A read whose answer names no revision: none is sent.
    applyMcpSettings({ MCP_SERVERS: [keyed] });
    page.routes.set('/api/mcp/refresh', async (_url, init) => { sent.push(['/api/mcp/refresh', JSON.parse(init.body)]); return response({ server_id: 'archive', ok: true }); });
    await page.container.querySelector('[data-mcp-refresh]').fire('click');
    await settle();
    assert.deepEqual(sent.at(-1), ['/api/mcp/refresh', { server_id: 'archive' }]);
    assert.deepEqual(page.server.posts, []);
});

test('Test names the saved server its form shows, unchanged or with hidden values, by the list its fields came from; an edit without hidden values tests itself', async (t) => {
    const page = await openArchive(t);
    const tests = [];
    let answer = () => response({ ok: true, tool_count: 1 });
    page.routes.set('/api/mcp/test', async (_url, init) => { tests.push(JSON.parse(init.body)); return answer(); });
    const press = async () => { await page.container.querySelector('[data-mcp-test]').fire('click'); await settle(); return tests.at(-1); };
    const revision = (n) => ({ MCP_SERVERS: `MCP_SERVERS@${n}` });
    // The saved entry as shown is tested as saved, by its ID and list revision alone: nothing typed rides with it.
    assert.deepEqual(await press(), { server_id: 'archive', if_unchanged: revision(0) });
    const reads = page.server.reads;
    answer = () => response({ ok: false, code: 'MCP_REFRESH_STALE', error: 'Fixture changed' });
    await press();
    assert.deepEqual([tests.length, page.container.querySelector('[data-mcp-message]')._text],
        [2, 'The connection or its access changed during this step. Check the current settings before trying again.']);
    assert.ok(page.server.reads > reads);
    answer = () => response({ ok: true, tool_count: 1 });
    await typeInto(page.container.querySelector('[data-mcp-field="name"]'), 'Archive (edited)');
    const edited = await press();
    assert.deepEqual([Object.keys(edited), edited.server.name], [['server'], 'Archive (edited)']);
    await page.container.querySelector('[data-editor-discard]').fire('click');
    await settle();
    // Its saved header value is hidden here: an edit keeps the list revision of the fields it began from, while newer reads land.
    page.server.values.MCP_SERVERS = [{ ...NOTES, id: 'archive', headers: { 'X-Api-Key': '***set***' } }];
    page.server.tokens.MCP_SERVERS = 1;
    applyMcpSettings(page.server.document());
    await typeInto(page.container.querySelector('[data-mcp-field="name"]'), 'Archive (edited)');
    page.server.tokens.MCP_SERVERS = 2;
    applyMcpSettings(page.server.document());
    answer = () => response({ ok: false, code: 'MCP_SETTINGS_CHANGED', error: 'MCP_SERVERS changed' }, 409);
    const kept = await press();
    assert.deepEqual([Object.keys(kept), kept.server_id, kept.if_unchanged, kept.server.name],
        [['server_id', 'server', 'if_unchanged'], 'archive', revision(1), 'Archive (edited)']);
    const message = page.container.querySelector('[data-mcp-message]');
    assert.deepEqual([message._text, message.dataset.tone], ['Not tested: the server list changed. If you used a switch, wait for it to finish and press Test again. '
        + 'If the conflict persists, re-enter the hidden values or discard your edits to load the saved settings.', 'warn']);
    assert.equal(page.handle.unsaved(), true, 'the edit stays');
    await page.container.querySelector('[data-editor-discard]').fire('click');
    await settle();
    // A list read that named no revision: the saved entry is named alone.
    applyMcpSettings({ MCP_SERVERS: [{ ...NOTES, id: 'archive', headers: { 'X-Api-Key': '***set***' } }] });
    answer = () => response({ ok: true, tool_count: 1 });
    assert.deepEqual(await press(), { server_id: 'archive' });
    assert.deepEqual(page.server.posts, []);
});

test('saved servers that share one ID: none is chosen, their page tells them apart and names the one place to correct them all', async (t) => {
    const twins = [{ ...NOTES, id: 'notes', name: 'Notes A', url: 'https://a.example.test/mcp', headers: { 'X-Api-Key': '***set***' } },
        { ...NOTES, id: 'Notes', name: 'Notes B', url: 'https://b.example.test/mcp', enabled: false }];
    const archive = { ...NOTES, id: 'archive', name: 'Archive' };
    const page = await open(t, 'tools/notes', { values: { MCP_SERVERS: [twins[0], archive, twins[1]] },
        status: () => response({ enabled: true, sdk_available: true, servers: [
            { id: 'notes', enabled: true, tool_count: 0, configured_count: 2, code: 'MCP_ID_AMBIGUOUS', last_error: 'Duplicate MCP server ID: notes' },
            { id: 'archive', enabled: true, tool_count: 3, listed_at: '2026-12-20T09:00:00Z', transport: 'streamable_http' }] }) });
    const panel = page.container.querySelector('[data-mcp-twins]');
    assert.ok(panel, 'the page of a shared ID');
    assert.equal(page.container.querySelector('[data-mcp-card]'), null, 'no form takes the first of them');
    const rows = panel.querySelectorAll('[data-mcp-twin]');
    assert.deepEqual(rows.map((one) => one.dataset.mcpTwin), ['0', '2']);
    // The stub groups text ahead of child spans. The browser test checks the order as read on screen.
    const identifiers = row => row.querySelectorAll('[data-i18n-skip]').map(span => span.textContent.replaceAll('&quot;', '"'));
    assert.deepEqual(identifiers(rows[0]), ['id "notes"', 'a.example.test/mcp']);
    assert.deepEqual(identifiers(rows[1]), ['id "Notes"', 'b.example.test/mcp']);
    assert.match(rows[0].textContent, /Notes A.*Entry 1 of the saved list.*HTTP.* · on · a saved key is hidden here/s);
    assert.match(rows[1].textContent, /Notes B.*Entry 3 of the saved list.* · off/s);
    assert.ok(!rows[1].textContent.includes('hidden'), 'each mark belongs to its own entry');
    assert.match(panel.textContent, /2 saved servers use the ID notes, so none of them runs\./);
    assert.match(panel.textContent.replaceAll('&quot;', '"'), /give each of these entries its own "id" in MCP_SERVERS of settings\.json/);
    assert.deepEqual([panel.querySelectorAll('button').length, panel.querySelectorAll('input').length], [0, 0], 'nothing here writes, merges or reveals');
    await page.press(page.container.querySelector('[data-mcp-to-list]'));
    assert.equal(page.opened.at(-1), 'tools');

    const list = new NodeStub();
    const handle = settingsPageFor('tools').mount(list, { path: 'tools', ctx: page.ctx });
    t.after(() => handle.unmount());
    await settle();
    const heads = list.querySelectorAll('[data-entry-id]');
    assert.deepEqual(heads.map((one) => one.dataset.entryId), ['notes', 'archive', 'notes']);
    for (const twin of [heads[0], heads[2]]) {
        assert.equal(twin.querySelector('[data-entry-switch]'), null, 'no switch for an entry that cannot run');
        assert.equal(twin.querySelector('[data-mcp-state]').textContent, 'Duplicate server ID · not used');
        assert.equal(twin.querySelector('[data-entry-server-id]').textContent, 'notes');
    }
    assert.ok(heads[1].querySelector('[data-entry-switch]'));
    assert.equal(heads[1].querySelector('[data-entry-server-id]').textContent, 'archive');
    await list.fire('click', { target: heads[2].querySelector('[data-entry-open]') });
    assert.equal(page.opened.at(-1), 'tools/notes');

    const own = new NodeStub();
    const mounted = await settingsPageFor('tools/archive').mount(own, { path: 'tools/archive', row: '', ctx: page.ctx });
    t.after(() => mounted.unmount());
    await settle();
    assert.equal(own.querySelector('[data-mcp-card]').dataset.entryId, 'archive', 'a unique ID keeps its own form');
    assert.deepEqual(page.server.posts, []);
    assert.ok(!page.calls.some((url) => /sign-in|refresh|\/test|reveal/.test(url)), 'nothing started or revealed');
});

// Web search sources installed skills offer (`plugin:<slug>`): the settings read lists them (`websearch_sources`), the
// same routes preview them (`extension_source`) and the same writer saves them, with a confirmation token.
const SOURCE_KEY = 'OUROBOROS_WEBSEARCH_BACKEND', MODEL_KEY = 'OUROBOROS_WEBSEARCH_MODEL';
const GIGA = { id: 'plugin:giga', title: 'GigaSearch', recipient: 'https://search.example.com (path hidden)', status: 'ready', reason: '' };
const OLD = { id: 'plugin:old', title: 'Old search', recipient: '', status: 'unavailable', reason: 'Turn its skill on in Skills.' };
const TWIN = { ...GIGA, id: 'plugin:Finder-East' };  // same title and visible recipient, different skill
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

test('Web search labels two skills with the same title and keeps the case of a whitespace-wrapped saved Source', async t => {
    orderedText(t);
    const found = { ...TWIN, status: 'needs_confirmation', confirmation_token: 'east-token' };
    const page = await open(t, 'models/role/websearch', { values: { [SOURCE_KEY]: ` \t${TWIN.id}  `, [MODEL_KEY]: 'gpt-search',
        websearch_sources: [GIGA, TWIN] }, routes: skillRoutes(found) });
    const { source, model, preview, save, unused } = searchParts(page);
    assert.deepEqual(source.querySelectorAll('option').slice(-2).map(option => [option.getAttribute('value'), option.textContent]),
        [[GIGA.id, 'GigaSearch · giga'], [TWIN.id, 'GigaSearch · Finder-East']]);
    assert.equal(source.value, TWIN.id);
    assert.equal(model.closest('label').hidden, true);
    assert.deepEqual([model.value, unused.hidden], ['gpt-search', false]);
    assert.match(preview.textContent, /^Save asks you to confirm GigaSearch · Finder-East\./);
    assert.match(page.container.querySelector('.settings-page-lead').textContent, /DuckDuckGo without a key.*installed search skill/);

    await page.press(save);
    assert.deepEqual(page.asked.map(({ title, titleParams, bodyParams }) => [title, titleParams, bodyParams]),
        [['Send web search queries to {name}?', { name: 'GigaSearch · Finder-East' }, { recipient: TWIN.recipient }]]);
    assert.deepEqual(page.server.posts, [{ settings: { [SOURCE_KEY]: TWIN.id }, confirmation: 'east-token',
        precondition: { [SOURCE_KEY]: `${SOURCE_KEY}@0`, [MODEL_KEY]: `${MODEL_KEY}@0` } }]);
    assert.equal(page.server.values[MODEL_KEY], 'gpt-search');
});

test('Web search never opens a late confirmation from a parked editor, and an already confirmed Save can finish there', async t => {
    for (const leave of ['hidden', 'detached']) await t.test(leave, async t => {
        const found = { ...GIGA, status: 'needs_confirmation', confirmation_token: 'token' };
        let onScreen = true, connected = true;
        const page = await open(t, 'models/role/websearch', { values: { websearch_sources: [GIGA], [MODEL_KEY]: 'gpt-search' },
            routes: skillRoutes(found, [previewUrl(GIGA.id)]), onScreen: () => onScreen });
        Object.defineProperty(page.container, 'isConnected', { get: () => connected });
        const { source, save, discard, result } = searchParts(page);
        await chooseSource(page, GIGA.id);
        const entered = deferred(), preview = deferred(), url = previewUrl(GIGA.id), route = page.routes.get(url);
        page.routes.set(url, async (...args) => { entered.resolve(); await preview.promise; return route(...args); });
        const away = () => { if (leave === 'hidden') onScreen = false; else connected = false; };
        const press = page.press(save); await entered.promise;
        away(); preview.resolve(); await press;
        assert.deepEqual([page.asked.length, page.server.posts.length, source.value, discard.hidden, page.handle.unsaved()],
            [0, 0, GIGA.id, false, true]);
        assert.match(result.textContent, /^Not saved yet/);

        onScreen = connected = true;
        const posted = deferred(), reply = deferred(), settings = page.routes.get('/api/settings');
        page.routes.set('/api/settings', async (url, init = {}) => {
            if (init.method === 'POST') { posted.resolve(); await reply.promise; }
            return settings(url, init);
        });
        const afterReturn = page.press(save); await posted.promise;
        assert.equal(page.asked.length, 1);
        away(); reply.resolve(); await afterReturn;
        assert.deepEqual(page.server.posts.map(post => post.settings), [{ [SOURCE_KEY]: GIGA.id }]);
        assert.deepEqual([page.server.values[SOURCE_KEY], page.server.values[MODEL_KEY], page.handle.unsaved()], [GIGA.id, 'gpt-search', false]);
        assert.match(result.textContent, /^Saved/);
    });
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
    assert.deepEqual(page.asked.map(({ title, bodyParams }) => [title, bodyParams]), [['Confirm {name} again?',
        { reason: 'The destination changed since you confirmed it.', recipient: 'https://eu.search.example.com (path hidden)' }]]);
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
    page.server.values.websearch_sources = [{ ...GIGA, status: 'needs_confirmation' }];
    page.server.answers.push(() => response({ error: 'reply lost' }, 502));
    await page.press(save);
    assert.match(result.textContent, /^Save not confirmed/);
    assert.equal(modelWritePending('models:websearch'), true);
    let restore;
    page.server.answers.push(() => {
        Object.assign(found, { status: 'ready' });
        restore = failReads(page);
        return response({ ok: true, status: 'saved', changes: {} });
    });
    await page.press(save);
    assert.deepEqual(page.server.posts.slice(2).map((post) => [post.settings, post.confirmation]),
        [[{ [SOURCE_KEY]: GIGA.id }, 'token-4'], [{ [SOURCE_KEY]: GIGA.id }, 'token-4']]);
    assert.match(result.textContent, /^Saved/);
    assert.equal(modelWritePending('models:websearch'), false, 'the successful POST settles the row without a settings read or Source change');
    assert.equal(page.handle.unsaved(), false);
    restore();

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
    const [twinValue, , twinTone] = await facts({ saved: `  ${TWIN.id}  `, listed: [GIGA, TWIN] });
    assert.deepEqual([twinValue, twinTone], ['GigaSearch · Finder-East', null]);
});

test('a Save under a skill source puts the saved model back into the hidden field at once, and keeps what was typed since', async (t) => {
    const found = { ...GIGA, status: 'needs_confirmation', confirmation_token: 'token-1' };
    const page = await open(t, 'models/role/websearch', { values: { [SOURCE_KEY]: 'deepseek', [MODEL_KEY]: 'deepseek@team::',
        DEEPSEEK_API_KEY: 'test-key', websearch_sources: [GIGA] }, routes: skillRoutes(found, [previewUrl(GIGA.id)]) });
    const { source, model, save } = searchParts(page);
    const real = page.routes.get('/api/settings');
    let cut = false;  // every settings read fails once the Save has been answered
    page.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method !== 'POST') return cut ? response({ error: 'unavailable' }, 503) : real(url, init);
        const answer = await real(url, init);
        cut = true;
        return answer;
    });
    await chooseSource(page, 'openai');  // drops the DeepSeek key spelling from the draft
    assert.equal(model.value, '');
    await chooseSource(page, GIGA.id);
    await page.press(save);
    assert.equal(model.value, 'deepseek@team::', 'no later read is needed');
    Object.assign(found, { status: 'ready', confirmation_token: undefined });
    await chooseSource(page, 'deepseek');
    assert.equal(model.value, 'deepseek@team::');
    cut = false;
    await page.press(save);
    assert.deepEqual(page.server.posts.at(-1).settings, { [SOURCE_KEY]: 'deepseek' });
    assert.equal(page.server.values[MODEL_KEY], 'deepseek@team::');

    // Typed while the Save is out: those words stay, unsaved.
    const held = deferred();
    page.server.answers.push(async () => { await held.promise; return response({ ok: true, status: 'saved', changes: {} }); });
    await chooseSource(page, GIGA.id);
    const pressing = page.press(save);
    await settle();
    await chooseSource(page, 'openai');
    model.value = 'gpt-later';
    await model.fire('input', { target: model });
    held.resolve();
    await pressing;
    assert.deepEqual([source.value, model.value, page.handle.unsaved()], ['openai', 'gpt-later', true]);
});

test('Web search words a second confirmation apart from the first, and a lost reply to it is not confirmed by the Source token moving', async (t) => {
    orderedText(t);
    const again = 'It was updated or its address changed after it was confirmed.';
    const found = { ...GIGA, status: 'needs_confirmation', confirmation_token: 'token-1' };
    const page = await open(t, 'models/role/websearch', { values: { [SOURCE_KEY]: GIGA.id, websearch_sources: [{ ...GIGA, status: 'needs_confirmation' }] },
        routes: skillRoutes(found) });
    const { preview, save, result } = searchParts(page);
    const shown = async () => { page.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models/role/websearch' } }); await settle(); };
    assert.equal(preview.textContent, `Save asks you to confirm GigaSearch. Web search queries would then go to ${GIGA.recipient}.`);
    page.ctx.ask = async (question) => { page.asked.push(question); return false; };
    await page.press(save);
    Object.assign(found, { reason: again });
    page.ctx.ask = async (question) => { page.asked.push(question); return true; };
    page.server.answers.push(() => response({ error: 'reply lost' }, 502));
    await page.press(save);
    const tail = 'Each web search query goes to {recipient}. You confirm the full address, including any part not shown.';
    assert.deepEqual(page.asked.map(({ title, body }) => [title, body]),
        [['Send web search queries to {name}?', tail], ['Confirm {name} again?', `{reason} ${tail}`]]);
    assert.match(result.textContent, /^Save not confirmed/);
    page.server.tokens[SOURCE_KEY] = 2;  // another device moved the Source away and back
    await shown();
    assert.match(result.textContent, /^Save not confirmed/);
    assert.equal(modelWritePending('models:websearch'), true);
    assert.match(preview.textContent, /^Save asks you to confirm GigaSearch\./);
});

test('Web search keeps an unchanged-source approval unknown when its readback and the retry read both fail', async t => {
    orderedText(t);
    const found = { ...GIGA, status: 'needs_confirmation', reason: 'The address changed.', confirmation_token: 'token' };
    const page = await open(t, 'models/role/websearch', { values: { [SOURCE_KEY]: GIGA.id, [MODEL_KEY]: 'gpt-saved',
        websearch_sources: [{ ...GIGA, status: found.status, reason: found.reason }] }, routes: skillRoutes(found) });
    const { source, model, save, discard, result } = searchParts(page);
    const reading = page.container.querySelector('[data-models-reading]'), [line, retry] = reading.children;
    await chooseSource(page, 'openai');
    model.value = 'gpt-draft'; await model.fire('input', { target: model });
    await chooseSource(page, GIGA.id);
    let restore;
    page.server.answers.push(() => { restore = failReads(page); return response({ error: 'reply lost' }, 502); });
    await page.press(save);
    assert.match(result.textContent, /^Save not confirmed/);
    assert.deepEqual([reading.hidden, retry.hidden, line.textContent], [false, false, 'Could not be read']);
    await page.press(save);
    assert.match(result.textContent, /^This Save was not sent\. The earlier Save is still unconfirmed\./);
    assert.deepEqual([source.value, model.value, discard.hidden, page.handle.unsaved()], [GIGA.id, 'gpt-draft', false, true]);
    assert.deepEqual([page.server.posts.length, page.asked.length], [1, 1]);

    // A fresh observation of readiness can retire the pending choice, but no observer can claim that POST succeeded.
    restore(); page.server.values.websearch_sources = [GIGA]; Object.assign(found, GIGA);
    await retry.fire('click'); await settle();
    assert.equal(reading.hidden, true);
    assert.match(result.textContent, /earlier Save is still unconfirmed/);
    assert.equal(modelWritePending('models:websearch'), false);
    await page.press(save);
    assert.deepEqual([page.server.posts.length, page.asked.length, result.textContent], [1, 1, 'Nothing to save.']);
    assert.deepEqual([model.value, page.server.values[MODEL_KEY]], ['gpt-saved', 'gpt-saved']);
});

test('an MCP server’s name, tools, addresses and skill stand as written on the list and on its page; the phrases around them are asked for', async (t) => {
    const remote = { id: 'quill_srv', name: 'Settings', enabled: true, transport: 'streamable_http', url: 'https://quill.example/mcp', headers: { 'X-Quill': '***set***' } };
    const bound = { id: 'quill_own', name: 'Quill', enabled: true, transport: 'stdio', skill: 'quill_skill' };
    const status = () => response({ enabled: true, sdk_available: true, servers: [remote, bound].map(({ id, skill }) => ({ id, enabled: true, skill, transport: 'stdio', tool_count: 1,
        listed_at: LISTED_AT, tools: [{ name: 'quill_read', description: 'Reads the notes of Quill' }] })) });
    // The document that comes back after this test is a bare one: the overlay's translator, which stands for the process, finds no text in it.
    const back = globalThis.document || {};
    back.createTreeWalker ??= () => ({ nextNode: () => null });
    back.documentElement ??= new NodeStub('html');
    const listed = await open(t, 'tools', { values: { MCP_SERVERS: [remote, bound] }, status });
    NodeStub.prototype.cloneNode = function () { return new NodeStub(this.tagName); };
    t.after(() => { delete NodeStub.prototype.cloneNode; });
    const page = overlayPage(t, { doc: listed.document });
    listed.window.dispatchEvent(new CustomEvent('ouro:language-changed'));  // the list says its phrases again in this language
    page.read(listed.container);
    assert.equal(head(listed.container, 'quill_srv').querySelector('[data-entry-switch]').getAttribute('aria-label'), 'Use Settings', 'a server may be called Settings');
    const titles = [];
    for (const id of ['quill_srv', 'quill_own']) {
        const editor = new NodeStub();
        const handle = await settingsPageFor(`tools/${id}`).mount(editor, { path: `tools/${id}`, ctx: { ...listed.ctx, setLiteralTitle: (name) => titles.push(name) } });
        await settle();
        if (id === 'quill_srv') {
            const address = editor.querySelector('[data-mcp-field="url"]');
            address.value = 'https://other.example/mcp';
            await address.fire('input');
            assert.match(editor.querySelector('[data-mcp-endpoint-notice]').textContent, /from https:\/\/quill\.example to https:\/\/other\.example\. Saved values of X-Quill stay/);
        }
        page.read(editor);
        assert.equal(editor.querySelector('.mcp-tools-list').querySelector('strong').textContent, 'quill_read');
        handle?.unmount?.();
    }
    assert.deepEqual([...new Set(titles)], ['Settings', 'Quill'], 'the page is titled by the name as written');
    // Several entries with one ID: their page is titled by that ID, as written too.
    applyMcpSettings({ MCP_SERVERS: [{ ...remote, id: 'quill_two' }, { ...bound, id: 'quill_two' }] });
    const twin = new NodeStub();
    (await settingsPageFor('tools/quill_two').mount(twin, { path: 'tools/quill_two', ctx: { ...listed.ctx, readSettings: async () => null, setLiteralTitle: (name) => titles.push(name) } }))?.unmount?.();
    page.read(twin);
    assert.equal(titles.at(-1), 'quill_two');
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill|other\.example/i.test(key)), []);
    for (const key of ['Use {server}', 'Address changes from {from} to {to}. Saved values of {names} stay with this server and go to the new address when you Test or Save.', 'Tools it offers', 'Discovered tools']) {
        assert.ok(asked.includes(key), `${key} is asked for`);
    }
    assert.ok(asked.some((key) => key.startsWith('The server the skill {skill} declares.')) && asked.some((key) => key.includes('The skill {skill} sets this lifetime')));
});

test('a key, an account and a model on the Models list and in the search preview stand as written; the sentences around them are asked for', async (t) => {
    // The document that comes back after this test is a bare one, as in the test above.
    const back = globalThis.document || {};
    back.createTreeWalker ??= () => ({ nextNode: () => null });
    back.documentElement ??= new NodeStub('html');
    const listed = await open(t, 'models', { values: { OUROBOROS_MODEL: 'claudexor::codex=quill-main', OUROBOROS_MODEL_ACCOUNTS: { main: 'quill@private.test' }, OUROBOROS_MODEL_LIGHT: '', OUROBOROS_MODEL_SAFETY: '',
        OUROBOROS_MODEL_VISION: 'openai::Settings', OUROBOROS_MODEL_FALLBACKS: 'openai@quill::quill-2, openai::quill-3',
        OUROBOROS_CONNECTIONS: [{ kind: 'openai', name: 'quill', label: 'Quill', enabled: false, api_key: 'sk-q' }] } });
    NodeStub.prototype.cloneNode = function () { return new NodeStub(this.tagName); };
    t.after(() => { delete NodeStub.prototype.cloneNode; });
    const page = overlayPage(t, { doc: listed.document });
    listed.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'models' } });  // the rows are said again in this language
    await settle();
    page.read(listed.container);
    const value = (id) => inside(listed.container.querySelector(`[data-setting-row="${id}"]`), '[data-row-value]').textContent;
    assert.deepEqual([value('models:vision'), value('models:safety')], ['Settings', 'quill-main · account quill@private.test · 64K window setting · as Main, via Light'], 'a model may be called Settings');
    assert.equal(inside(head(listed.container, 'fallback/1'), '.ui-row-meta').textContent, 'OpenAI · Quill is turned off in Accounts; nothing is sent through it.');
    listed.routes.set('/api/settings?websearch_preview=1', async () => response({ legs: [{ source: 'openai', model: 'quill-search' }, { source: 'deepseek', connection: 'quill' }], unapplied_model: 'quill-old' }));
    const search = new NodeStub();
    const handle = await settingsPageFor('models/role/websearch').mount(search, { path: 'models/role/websearch', ctx: listed.ctx });
    await settle();
    page.read(search);
    assert.match(search.querySelector('[data-websearch-preview]').textContent, /^Uses OpenAI, then DeepSeek\. No built-in search serves the saved model quill-old;/);
    handle?.unmount?.();
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['{key} is turned off in Accounts; nothing is sent through it.', 'account {name}', 'as Main, via Light',
        'Uses OpenAI, then DeepSeek. No built-in search serves the saved model {saved}; Auto uses the recommended models.', 'OpenAI · {model1}; DeepSeek · connection {key2}. Uses saved account credentials.']) {
        assert.ok(asked.includes(key), `${key} is asked for`);
    }
});


test('a withheld Light tier needs its own pick even when the model stays on the same key', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY, connection = apiKey('openai');
    const light = () => mainPage(t, { [key]: { light: 'fast' } }, { path: 'models/role/light',
        meta: { connections: [connection], role_fast_withheld: ['light'] } });
    const ordinary = await light();
    assert.equal(shownTier(ordinary)[0], 'withheld');
    await ordinary.type('gpt-next');
    await ordinary.save();
    assert.equal(ordinary.server.wire[0].role_fast, undefined);
    assert.deepEqual(lightPost(ordinary).settings, { OUROBOROS_MODEL_LIGHT: 'openai::gpt-next' });
    const explicit = await light();
    await pickTier(explicit, 'fast');
    await explicit.save();
    const sent = explicit.server.wire[0];
    assert.deepEqual([sent.role_options, sent.role_fast, sent.if_unchanged.connection], ['light', 'light', connection.revision]);
    assert.deepEqual(sent.settings[key], { light: 'fast' });
    assert.ok(explicit.handle.unsaved(), 'the read still withholds Light, so an equal map proves nothing');
    assert.match(explicit.result(), /Settings saved.*Fast could not be confirmed/);
    const conflict = await light();
    await conflict.type('gpt-next');
    conflict.server.meta.role_fast_withheld = [];
    await readSettings();
    await conflict.save();
    assert.deepEqual(conflict.server.wire, []);
    assert.equal(conflict.handle.unsaved(), true);
    assert.equal(conflict.container.querySelector('[data-model-role-model]').value, 'gpt-next');
});

for (const failed of [false, true]) for (const proven of [false, true]) {
    test(`Light after ${failed ? 'saved:true and HTTP 500' : 'no_changes'} verifies Fast on GET, confirmed: ${proven}`, async t => {
        const key = MODEL_PROCESSING_PREFERENCES_KEY, connection = apiKey('openai');
        const page = await mainPage(t, { [key]: { light: 'fast' } }, { path: 'models/role/light',
            meta: { connections: [connection], role_fast_withheld: ['light'] } });
        await pickTier(page, 'fast');
        const endpoint = '/api/owner/safety-model', write = page.routes.get(endpoint);
        let beforeProof;
        page.routes.set(endpoint, async (url, init) => {
            const receipt = await write(url, init);
            if (!receipt.ok) return receipt;
            beforeProof = page.server.reads;
            if (proven) page.server.meta.role_fast_withheld = [];
            else page.server.tokens[key] = 0; // Only the binding would advance this unchanged map's token.
            return failed ? response({ saved: true, status: 'saved_with_post_commit_error', error: 'Follow-up failed', post_commit_failed: 'Fast confirmation' }, 500)
                : response({ ok: true, status: 'saved', no_changes: true, changes: {} });
        });
        await page.save();
        assert.equal(page.server.wire.length, 1, page.result());
        const sent = page.server.wire[0];
        assert.deepEqual([sent.role_options, sent.role_fast, sent.if_unchanged.connection], ['light', 'light', connection.revision]);
        assert.equal(sent.if_unchanged[key], key + '@0');
        assert.ok(page.server.reads > beforeProof, 'a GET follows the POST');
        assert.equal(page.handle.unsaved(), !proven, page.result());
        if (proven) assert.match(page.result(), failed ? /Saved.*step failed/ : /^Saved/);
        else {
            assert.match(page.result(), failed ? /Settings saved.*Fast could not be confirmed/ : /Could not confirm Fast/);
            assert.equal(shownTier(page)[0], 'fast');
        }
    });
}

test('a new proof for identical Fast blocks an earlier reset or fallback move but leaves window edits alone', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY, meta = { connections: [apiKey('openai')], role_fast_withheld: [] };
    const values = { OUROBOROS_MODEL_FALLBACKS: 'openai::a, openai::b', [key]: { light: 'fast', fallback: ['fast', 'fast'] } };
    for (const path of ['models/role/light', 'models/role/fallback/1']) {
        const page = await mainPage(t, values, { path, meta });
        await pickTier(page, '');
        page.elsewhere(key, values[key]);
        await page.save();
        assert.deepEqual(page.server.wire, []);
        assert.ok(page.handle.unsaved(), path);
        assert.match(page.result(), /another device/);
    }
    const main = await mainPage(t, { [key]: { vision: 'fast' } }, { meta });
    await main.type('openai::next');
    main.elsewhere(key, { vision: 'fast' });
    await readSettings();
    await main.save();
    assert.deepEqual(main.server.wire, []);
    assert.ok(main.handle.unsaved());
    for (const changed of [key, 'OUROBOROS_MODEL_FALLBACKS']) {
        const list = await open(t, 'models', { values, meta });
        list.server.tokens[changed] = 1;
        await list.press(inside(head(list.container, 'fallback/2'), '[data-fallback-move]'));
        assert.deepEqual(list.server.wire, [], changed);
    }
    const page = await mainPage(t, values, { path: 'models/role/light', meta });
    await typeWindow(page, '96000');
    page.elsewhere(key, values[key]);
    await page.save();
    assert.equal(page.server.values[MODEL_CONTEXT_KEY].light, 96000);
    assert.equal(page.handle.unsaved(), false, page.result());
});

test('a lost manual Fast reselection needs a new proof and retirement of the temporary binding', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await mainPage(t, { [key]: { light: 'fast' } }, { path: 'models/role/light',
        meta: { connections: [apiKey('openai')], role_fast_withheld: [], fast_bind_ids: { roles: { light: 'a'.repeat(32) } } } });
    await pickTier(page, '');
    await pickTier(page, 'fast');
    let writes = 0;
    page.routes.set('/api/owner/safety-model', async () => { ++writes; return response({ error: 'reply lost' }, 502); });
    await page.save();
    assert.equal(page.handle.saveStatus(), 'Save not confirmed');
    page.server.tokens[key] = 1;
    await readSettings();
    assert.ok(page.handle.unsaved(), 'a sibling could have moved the token');
    delete page.server.meta.fast_bind_ids;
    await readSettings();
    assert.ok(page.handle.unsaved(), 'missing binding facts cannot retire a temporary assignment');
    page.server.meta.fast_bind_ids = { roles: {} };
    await readSettings();
    assert.equal(page.handle.unsaved(), false);
    assert.equal(writes, 1);
});

test('equal fallback routes and tiers still send the old positions and all three arrays', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await open(t, 'models', { meta: { connections: [apiKey('openai')], role_fast_withheld: ['fallback:1'] },
        values: { OUROBOROS_MODEL_FALLBACKS: 'openai::a, openai::a', [key]: { fallback: ['fast', 'fast'] },
            [MODEL_CONTEXT_KEY]: {}, [MODEL_ACCOUNTS_KEY]: {} } });
    await page.press(inside(head(page.container, 'fallback/2'), '[data-fallback-move]'));
    const sent = page.server.wire[0];
    assert.deepEqual(sent.fallback_from, [1, 0]);
    assert.equal(sent.role_options, 'fallback');
    assert.equal(sent.role_fast, undefined);
    assert.deepEqual(sent[key], { fallback: ['fast', 'fast'] });
    assert.ok(sent[MODEL_CONTEXT_KEY] && sent[MODEL_ACCOUNTS_KEY]);
});

test('Auto Search offers Processing only on the available primary, including when its alternate is missing', async t => {
    const first = { source: 'openai', model: 'search', model_source: 'selection' };
    const alternate = { source: 'openrouter', model: 'openai/search', model_source: 'selection' };
    for (const [preview, visible] of [
        [{ primary: 'openai::search', legs: [first], unavailable: [alternate] }, true],
        [{ primary: 'openai::search', legs: [alternate], unavailable: [first] }, false],
        [{ primary: 'openai@work::search', legs: [first], unavailable: [] }, false],
        [{ legs: [first], unavailable: [] }, true],
        [{ legs: [alternate], unavailable: [first] }, false],
        [{ legs: [alternate], unavailable: [{ source: 'openai' }] }, false],
        [{ legs: [alternate] }, false],
    ]) {
        const page = await open(t, 'models/role/websearch', { meta: { connections: [apiKey('openai'), apiKey('openrouter')], role_fast_withheld: [] },
            values: { OUROBOROS_WEBSEARCH_MODEL: 'openai::search' }, routes: [[previewUrl(), async () => response(preview)]] });
        assert.equal(page.container.querySelector('#s-websearch-processing').closest('label').hidden, !visible);
        if (visible) assert.equal(page.container.querySelector('[data-search-connection]').textContent, 'Applies to OpenAI.');
    }
});

test('Search reconfirms only the previewed connection and writes just the tier', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY, connection = apiKey('openai@one');
    const page = await open(t, 'models/role/websearch', { meta: { connections: [{ ...connection, display: 'Team key' }], role_fast_withheld: ['websearch'] },
        values: { OUROBOROS_WEBSEARCH_BACKEND: 'openai', OUROBOROS_WEBSEARCH_MODEL: 'openai@one::search', [key]: { websearch: 'fast' } },
        routes: [[previewUrl(), async () => response({ primary: 'openai@one::search',
            legs: [{ source: 'openai', connection: 'one', model: 'search', model_source: 'selection' }] })]] });
    const tier = page.container.querySelector('#s-websearch-processing');
    const says = () => page.container.querySelector('[data-search-connection]').textContent;
    assert.equal(says(), 'Choose Fast again to use it on Team key.');
    assert.equal(tier.value, 'withheld');
    tier.value = 'fast';
    await tier.fire('change', { target: tier });
    assert.equal(says(), 'Applies to Team key.');
    await page.press(page.container.querySelector('[data-editor-save]'));
    const sent = page.server.wire[0];
    assert.deepEqual(page.server.posts[0].settings, { [key]: { websearch: 'fast' } });
    assert.deepEqual([sent.role_options, sent.role_fast, sent.if_unchanged.connection], ['websearch', 'websearch', connection.revision]);
    for (const field of [key, 'OUROBOROS_WEBSEARCH_MODEL', 'OUROBOROS_WEBSEARCH_BACKEND']) assert.ok(sent.if_unchanged[field]);
});

test('a Search Fast whose primary is unavailable can only be cleared, whether or not it is withheld', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const first = { source: 'openai', model: 'search', model_source: 'selection' };
    const alternate = { source: 'openrouter', model: 'openai/search', model_source: 'selection' };
    const named = 'OpenAI is unavailable, so Fast is not used now. Choose Route default to clear it.';
    for (const [preview, withheld, line] of [
        [{ primary: 'openai::search', legs: [alternate], unavailable: [first] }, ['websearch'], named],
        [{ primary: 'openai::search', legs: [alternate], unavailable: [first] }, [], named],
        [{ primary: '', legs: [{ source: 'ddgs', model: '' }], unavailable: [first] }, ['websearch'],
            'Fast is not used now. Choose Route default to clear it.'],
    ]) {
        const page = await open(t, 'models/role/websearch', { meta: { connections: [apiKey('openai'), apiKey('openrouter')], role_fast_withheld: withheld },
            values: { OUROBOROS_WEBSEARCH_MODEL: 'openai::search', [key]: { websearch: 'fast' } }, routes: [[previewUrl(), async () => response(preview)]] });
        const tier = page.container.querySelector('#s-websearch-processing');
        const says = () => page.container.querySelector('[data-search-connection]').textContent;
        assert.equal(tier.closest('label').hidden, false);
        assert.deepEqual(tier.querySelectorAll('option').map(option => option.getAttribute('value')), ['', 'withheld'], 'the alternate is offered no tier');
        assert.deepEqual([tier.value, says()], ['withheld', line]);
        tier.value = '';
        await tier.fire('change', { target: tier });
        assert.equal(says(), 'Fast will be cleared when you save.', 'an unavailable source is not said to be in use');
        await page.press(page.container.querySelector('[data-editor-save]'));
        assert.equal(page.server.wire[0]?.role_fast, undefined);
        assert.deepEqual(page.server.posts.map(post => post.settings), [{ [key]: { websearch: '' } }], page.container.querySelector('[data-editor-result]').textContent);
    }
});


test('a same-source Light edit cannot accept Fast chosen in another window', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const page = await mainPage(t, {}, { path: 'models/role/light',
        meta: { connections: [apiKey('openai')], role_fast_withheld: [] } });
    await page.type('gpt-next');
    page.elsewhere(key, { light: 'fast' });
    await readSettings();
    await page.save();
    assert.deepEqual(page.server.wire, []);
    assert.equal(page.handle.unsaved(), true);
});

test('Settings role and Fallback Fast saves accept a minted connection revision only from a verified writer receipt', async t => {
    const key = MODEL_PROCESSING_PREFERENCES_KEY;
    const oldOpenai = apiKey('openai', 'a'), newOpenai = apiKey('openai', 'b'), otherOpenai = apiKey('openai', 'c');
    const oldRouter = apiKey('openrouter', 'd'), newRouter = apiKey('openrouter', 'e');

    for (const slot of ['main', 'light', 'fallback']) {
        for (const mode of ['unknown', 'noop', 'concurrent_destination', 'mismatched_tier_token', 'verified']) {
            const isFallback = slot === 'fallback';
            const path = isFallback ? 'models/role/fallback/1' : `models/role/${slot}`;
            const endpoint = isFallback ? '/api/settings' : '/api/owner/safety-model';
            const roleName = isFallback ? 'fallback:0' : slot;
            const connections = [structuredClone(oldOpenai), structuredClone(oldRouter)];
            const page = await mainPage(t, {
                OUROBOROS_MODEL: 'openai::gpt-main',
                OUROBOROS_MODEL_LIGHT: 'openai::gpt-light',
                OUROBOROS_MODEL_FALLBACKS: 'openrouter::vendor/a, openai::gpt-b',
                [MODEL_ACCOUNTS_KEY]: {},
                [MODEL_CONTEXT_KEY]: {},
                [key]: isFallback ? { fallback: ['fast', 'fast'] } : { [slot]: 'fast' },
            }, { path, meta: { connections, role_fast_withheld: [roleName] } });

            const write = page.routes.get(endpoint);
            let minted = false;
            page.routes.set(endpoint, async (url, init) => {
                if (init.method !== 'POST' || minted) return write(url, init);
                minted = true;
                if (mode === 'unknown') {
                    connections.splice(0, 2, structuredClone(newOpenai), structuredClone(newRouter));
                    page.server.meta.role_fast_withheld = [];
                    page.server.tokens[key] = (page.server.tokens[key] || 0) + 1;
                    return response({ error: 'reply lost' }, 502);
                }
                if (mode === 'noop') {
                    connections.splice(0, 2, structuredClone(newOpenai), structuredClone(newRouter));
                    page.server.meta.role_fast_withheld = [];
                    page.server.tokens[key] = (page.server.tokens[key] || 0) + 1;
                    return response({
                        ok: true,
                        status: 'saved',
                        no_changes: true,
                        changes: {},
                        connection_revisions: {
                            openai: { old: oldOpenai.revision, new: newOpenai.revision },
                            openrouter: { old: oldRouter.revision, new: newRouter.revision },
                        },
                    });
                }
                const receipt = await write(url, init);
                if (!receipt.ok) return receipt;
                const body = await receipt.json();
                page.server.meta.role_fast_withheld = [];
                if (isFallback) page.server.tokens.OUROBOROS_MODEL_FALLBACKS = (page.server.tokens.OUROBOROS_MODEL_FALLBACKS || 0) + 1;
                if (mode === 'mismatched_tier_token') page.server.tokens[key] = (page.server.tokens[key] || 0) + 1;
                connections.splice(0, 2,
                    structuredClone(mode === 'concurrent_destination' ? otherOpenai : newOpenai),
                    structuredClone(newRouter));
                body.connection_revisions = {
                    openai: { old: oldOpenai.revision, new: newOpenai.revision },
                    openrouter: { old: oldRouter.revision, new: newRouter.revision },
                };
                return response(body);
            });

            await pickTier(page, 'fast');
            await page.save();
            const label = `${slot}:${mode}`;
            if (mode === 'verified') {
                assert.equal(page.handle.unsaved(), false, `${label} -> ${page.result()}`);
                assert.match(page.result(), /^Saved/, label);
                if (isFallback) {
                    const win = page.container.querySelector('[data-model-role-context]');
                    win.value = '64000';
                    await win.fire('input', { target: win });
                    await page.save();
                    assert.equal(page.handle.unsaved(), false, `${label} follow-up -> ${page.result()}`);
                    assert.equal(page.server.values[MODEL_CONTEXT_KEY].fallback[0], 64000);
                }
            } else {
                assert.equal(page.handle.unsaved(), true, label);
                assert.match(page.result(), mode === 'unknown' ? /^Save not confirmed/ : /confirm Fast|Fast could not be confirmed/, label);
            }
        }
    }
});
