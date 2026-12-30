// Settings › Agents (subagents_settings.js): the list of heads and one agent's page, against a fake settings server.
// Every change is one write of the roster through writeEntry and the checker's endpoint; the server's half answers
// here as PINS section 6 pins it (`_meta.tokens`, `if_unchanged`, a receipt in `changes`, its refusals).
import assert from 'node:assert/strict';
import test from 'node:test';

import { APP_SETTINGS_ORIGIN } from '../modules/api_client.js';
import { forgetSettingRows, readSettings } from '../modules/settings_controls.js';
import { settingsPageFor } from '../modules/settings_pages.js';
import { HAND_WRITTEN, ROWS, rowById, rowsOf } from '../modules/settings_rows.js';
import { agentName, parseAvailableSubagentsSetting } from '../modules/subagents_settings.js';
import { namedSentence, rosterResult } from '../modules/agents_list_view.js';
import { pendingMisses } from '../modules/i18n.js';
import { createAgentModelCatalog, legacySessionAnswered } from '../modules/agent_model_catalog.js';
import { modelCatalog } from '../modules/model_catalog_store.js';
import { claudexorStatus } from '../modules/claudexor_status_store.js';
import { recheckDraft, recheckSaved } from '../modules/safety_recheck.js';
import { SAFETY_MODEL_KEYS } from '../modules/consciousness_api.js';
import '../modules/settings_ui.js';  // the shared ownerCap codec, registered before any page as settings.js does
import { NodeStub, orderedText, setup } from './dashboard_dom_fixture.js';
import { countedFilterFaults } from './helpers/shared_parts.js';
import { ENGLISH, RUSSIAN, markupOf, overlaid, speak } from './helpers/overlay_page.js';

const KEY = 'OUROBOROS_SUBAGENTS';
const CHECKER = '/api/owner/safety-model';
const EMPTY_POOL = 'Every row marked Reviewer is switched off, so the main model would review alone.';
const TWINS = 'Subagent 3 runs the same engine as Subagent 2 — change its model, effort, access, account or processing.';
// The fixture's nodes keep attributes and properties apart: a drawn switch is on by its attribute, a pressed or
// painted one by its property.
NodeStub.prototype.toggleAttribute ??= function toggleAttribute(name, force) {
    if (force ?? !this.hasAttribute(name)) this.setAttribute(name, ''); else this.removeAttribute(name);
};
Object.defineProperty(NodeStub.prototype, 'attributes', { configurable: true,
    get() { return Object.entries(this.attrs).map(([name, value]) => ({ name, value })); } });
// A field's text: what was typed into it, else what it was drawn with.
const words = (field) => field.value ?? field.textContent;
// A filter chip's words and its count, each read from its own part (a browser joins them with a space).
const chipSays = (chip) => [chip.querySelector('.filter-chip-label').textContent, chip.querySelector('.filter-count').textContent];
const isOn = (input) => input.checked ?? input.hasAttribute('checked');
const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 12) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

const session = (id, target, extra = {}) => ({ subagent_id: id, recommended_use: `${id} notes`, route: { kind: 'agent_session', target_id: target }, ...extra });
const api = (id, target, extra = {}) => ({ subagent_id: id, recommended_use: `${id} notes`, route: { kind: 'api_model', target_id: target }, ...extra });
const ROSTER = () => [
    session('reviewer', 'codex=gpt-test', { review_eligible: true }),
    api('recheck', 'deepseek/deepseek-v5', { delivery: 'packet', rechecks_flags: true }),
    api('scout', 'openai::gpt-6-luna'),
];

// The settings server's roster half: the stored list, its token, and one queue of scripted answers. `hold`: a promise
// each read of the document waits on, so a test says when that read answers.
function fakeServer(env, { items = ROSTER(), saved = true, meta = {}, hold = null, plain = {} } = {}) {
    const server = { roster: { enabled: true, items }, saved, version: 0, posts: [], generic: [], answers: [], reads: 0, hold,
        meta, plain: { OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS: '', OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT: 6, OUROBOROS_MAX_SUBAGENT_DEPTH: 3,
            OUROBOROS_SUBAGENT_WORKTREE_ROOT: '', OUROBOROS_SUBAGENT_PROJECTS_ROOT: '', ...plain } };
    server.token = () => `roster@${server.version}`;
    server.agent = (id) => server.roster.items.find((item) => item.subagent_id === id);
    server.document = () => ({
        [KEY]: server.saved ? JSON.stringify(server.roster) : '', ...server.plain,
        OUROBOROS_RUNTIME_MODE: 'pro',
        _meta: { tokens: { [KEY]: server.token() }, effects: { [KEY]: 'next_task', OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS: 'next_task' },
            available_subagents: { source: server.saved ? 'configured' : 'undecided', candidate: server.saved ? null : server.roster }, ...server.meta },
    });
    server.accept = (body) => {
        const roster = body.settings[KEY];
        const pool = roster.items.filter((item) => item.review_eligible === true && item.enabled !== false);
        if (roster.items.length && !pool.length && body.allow_empty_review_pool !== true) {
            return response({ saved: false, code: 'empty_review_pool', error: EMPTY_POOL }, 400);
        }
        // Its receipt names only what moved: a list it already held is taken as the owner's, and the receipt is empty.
        const held = !body.agent_fast && !body.agent_processing && server.saved && JSON.stringify(roster) === JSON.stringify(server.roster);
        Object.assign(server, { roster: structuredClone(roster), saved: true, version: server.version + Number(!held) });
        return response({ ok: true, changes: held ? {} : { [KEY]: { withheld: 'structure', token: server.token() } } });
    };
    env.routes.set('/api/settings', async (_url, init = {}) => {
        if (init.method !== 'POST') {
            if (server.hold) await server.hold;
            server.reads += 1;
            return response(server.document());
        }
        const body = JSON.parse(init.body);
        server.generic.push(body);
        const changes = Object.fromEntries(Object.keys(body).filter((key) => key in server.plain)
            .map((key) => [key, { old: server.plain[key], new: body[key], token: `${key}@${server.generic.length}` }]));
        Object.assign(server.plain, Object.fromEntries(Object.entries(changes).map(([key, change]) => [key, change.new])));
        return response({ status: 'saved', changes });
    });
    env.routes.set(CHECKER, async (_url, init) => {
        const body = JSON.parse(init.body);
        server.posts.push({ body, headers: init.headers });
        if (body.if_unchanged?.[KEY] !== server.token()) {
            return response({ saved: false, code: 'settings_changed_elsewhere', error: 'The agents list changed elsewhere.' }, 409);
        }
        return (server.answers.shift() || server.accept)(body);
    });
    env.routes.set('/api/review-pool', response({ pool: [], last_executions: {}, row_costs: {} }));
    return server;
}

// The app's shell in one function: mount the registered page for a path into a body, as settings.js does.
async function open(t, path = 'agents', options = {}) {
    forgetSettingRows();
    const env = options.env || setup(t);
    const server = options.server || fakeServer(env, options);
    if (!options.env) {
        // The shared status store and the model catalogue read by themselves; neither is this page's subject.
        const fetch = globalThis.fetch;
        globalThis.fetch = async (url, init) => (options.catalog && /^\/api\/model-catalog/.test(url) ? options.catalog(url)
            : options.status && /^\/api\/claudexor\/status/.test(url) ? response(options.status)
            : /^\/api\/(claudexor|model-catalog)/.test(url) ? response({}, 503) : fetch(url, init));
        const createElement = env.document.createElement;
        env.document.createElement = (tag) => {
            const node = createElement(tag);
            if (tag === 'template') node.content = node;  // a template's content is where its markup is parsed
            return node;
        };
    }
    if (options.warmSettings) { await readSettings(); server.hold = options.warmSettings; }
    if (options.holdPool) env.routes.set('/api/review-pool', async () => { await options.holdPool; return response({ pool: [], row_costs: {} }); });
    const container = new NodeStub();
    env.mount.appendChild(container);
    const asked = [];
    const answers = options.answers || [];
    const opened = [];
    const ctx = { readSettings, openSettings: (to) => { opened.push(to); return true; },
        ask: async (question) => { asked.push(question); return answers.length ? answers.shift() : true; }, ...options.ctx };
    const handle = settingsPageFor(path).mount(container, { path, row: '', view: options.view || '', ctx });
    await settle();
    const head = (id) => container.querySelector(`[data-entry-id="${id}"]`);
    return { env, server, container, asked, opened, handle, head,
        heads: () => container.querySelectorAll('[data-entry-id]').map((node) => node.dataset.entryId),
        toggle: (id) => head(id).querySelector('[data-entry-switch]'),
        result: () => (container.querySelector('[data-entry-result]') || container.querySelector('[data-editor-result]')).textContent,
        async press(input, checked) {
            input.checked = checked;
            await input.fire('change', { target: input });
            await settle();
        },
        async shown() {
            await env.window.fire('ouro:settings-page-shown', { detail: { path } });
            await settle();
        } };
}

test('the Agents page is one registered family: the list, an agent\'s page, a new agent', () => {
    const page = settingsPageFor('agents');
    assert.equal(page, settingsPageFor('agents/reviewer'));
    assert.equal(page, settingsPageFor('agents/new'));
    assert.equal(page.title('agents'), 'Agents');
    assert.equal(page.title('agents/new'), 'New agent');
    // The roster is one of the checker's keys: its row names the checker's writer, and its page draws it by hand.
    const roster = ROWS.find((row) => row.id === KEY);
    assert.ok(SAFETY_MODEL_KEYS.includes(KEY));
    assert.deepEqual([roster.writer, roster.control.kind, roster.page, roster.fold], ['checker', 'custom', 'agents', false]);
    assert.ok(roster.aliases.includes('Delegation'));
    assert.deepEqual(rowsOf('agents', { fold: true }).map((row) => row.keys[0]), ['OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS',
        'OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT', 'OUROBOROS_MAX_SUBAGENT_DEPTH', 'OUROBOROS_SUBAGENT_WORKTREE_ROOT',
        'OUROBOROS_SUBAGENT_PROJECTS_ROOT']);
    assert.equal(HAND_WRITTEN.some((row) => row.keys.includes(KEY)), false, 'one key, one control: the roster is described once');
});

test('an agent is named by its model in short and the facets its handle spells', () => {
    assert.equal(agentName(api('a', 'deepseek/deepseek-v5')), 'deepseek-v5');
    assert.equal(agentName(api('a', 'openai::gpt-6-luna', { effort: 'high' })), 'gpt-6-luna/high');
    assert.equal(agentName(session('a', 'codex=gpt-test', { access: 'readonly', route: { kind: 'agent_session', target_id: 'codex=gpt-test', credential_profile_id: 'work' } })),
        'gpt-test/readonly/@work');
    assert.equal(agentName(session('a', 'codex')), 'codex', 'a session on its engine\'s default model is named by the engine');
    assert.equal(agentName(api('a', '')), 'New agent');
});

test('the list draws one head per agent with its switch, and the roster\'s own switch above it', async (t) => {
    const page = await open(t);
    assert.deepEqual(page.heads(), ['reviewer', 'recheck', 'scout']);
    assert.deepEqual(page.heads().map((id) => isOn(page.toggle(id))), [true, true, true]);
    assert.match(page.head('reviewer').querySelector('.ui-row-title').textContent, /^gpt-testReviewer/);
    // Where a head's press leads is said right after its name, before its chips, and its switch alone ends the row
    // (#4373 item 10): a tap at the row's end can only switch.
    const title = page.head('reviewer').querySelector('.ui-row-title');
    assert.deepEqual([title.children[0].textContent, Boolean(title.children[0].querySelector('.ui-door-sign')), title.children[1]?.textContent],
        ['gpt-test', true, 'Reviewer']);
    assert.deepEqual(page.heads().map((id) => [page.head(id).querySelector('.ui-row-actions').querySelector('.ui-door-sign'),
        Boolean(page.toggle(id))]), [[null, true], [null, true], [null, true]]);
    assert.equal(page.head('scout').querySelector('.ui-row-meta').textContent, 'API · OpenAI');
    assert.equal(page.head('scout').querySelector('.agents-head-use').textContent, 'scout notes');
    assert.equal(page.head('scout').querySelectorAll('textarea').length, 0, 'a head holds no form');
    assert.equal(page.container.querySelectorAll('[data-subagent-field="recommended_use"]').length, 0);
    const delegation = page.container.querySelector(`[data-setting-row="${KEY}"]`).querySelector('[data-setting-control]');
    assert.equal(isOn(delegation), true);
    assert.equal(page.container.querySelector('.agents-card-title').textContent, '3 agents');
    assert.equal(page.server.posts.length, 0, 'showing the list writes nothing');
    // A head opens its agent's page; Add opens an unsaved one.
    await page.head('scout').querySelector('[data-subagent-field="open"]').fire('click', {});
    await page.container.querySelector('[data-subagent-add]').fire('click', {});
    assert.deepEqual(page.opened, ['agents/scout', 'agents/new']);
});

test('the list\'s first open draws an OpenRouter key\'s own rates and each program\'s mark from its scoped reads', async (t) => {
    const asked = [];
    const priced = (items) => response({ read_state: 'ok', items, errors: [], model_sources: [] });
    const answers = {
        'provider_id=openrouter': priced([{ value: 'vendor/model-a', price: { input: 3, output: 15 } },
            { value: 'vendor/model-b', price: { input: 1, output: 2 } }, { value: 'vendor/model-c', price_condition: 'off_peak_usd' }]),
        // The same model id on a named key is that key's entry, at that key's price.
        'provider_id=openrouter%40work': priced([{ value: 'openrouter@work::vendor/model-a', price: { input: 8, output: 9 } }]),
        'harness_id=agy': response({ read_state: 'ok', items: [], errors: [], session_catalog: { models: [{ id: 'claude-x' }] } }),
        'view=sources': response({ read_state: 'ok', sources_read_state: 'ok', items: [], errors: [],
            model_sources: [{ id: 'agy-models', label: 'Antigravity models', credentialHarness: 'agy' }] }),
    };
    const items = [api('a', 'vendor/model-a'), api('b', 'openrouter::vendor/model-b', { review_eligible: true }),
        api('c', 'vendor/model-c'), api('w', 'openrouter@work::vendor/model-a'), api('direct', 'openai::gpt-x'),
        session('s', 'agy=claude-x'), api('sub', 'claudexor::agy-models=claude-x')];
    const meta = { setup_contract: { scopedModelCatalogs: true }, connections: [{ id: 'openrouter', configured: true },
        { id: 'openrouter@work', kind: 'openrouter', name: 'work', configured: true, display: 'OpenRouter · work' },
        { id: 'openai', configured: true }] };
    const page = await open(t, 'agents', { items, meta, catalog: (url) => {
        const query = url.split('?')[1] || '';
        asked.push(query);
        return answers[query] || response({}, 503);
    } });
    // One read per key or program a head needs, never a model list per row, another provider's or a subscription's.
    const counts = () => asked.reduce((all, query) => ({ ...all, [query]: (all[query] || 0) + 1 }), {});
    assert.deepEqual(counts(), { 'harness_id=agy': 1, 'provider_id=openrouter': 1, 'provider_id=openrouter%40work': 1, 'view=sources': 1 });
    const rate = (id) => page.head(id).querySelector('[data-subagent-rate]');
    assert.equal(rate('a').textContent, '$3 in / $15 out per 1M tokens');
    assert.equal(rate('b').textContent, '$1 in / $2 out per 1M tokens', 'two agents of one key, each its own model\'s price');
    assert.equal(rate('w').textContent, '$8 in / $9 out per 1M tokens', 'an equal model id on another key keeps that key\'s price');
    assert.equal(rate('a').dataset.i18nFmt, 'model price');
    assert.equal(page.head('a').querySelector('.ui-row-meta').textContent, 'API · OpenRouter · $3 in / $15 out per 1M tokens');
    for (const id of ['c', 'direct', 's', 'sub']) assert.equal(rate(id), null, `${id}: a condition, an unread key or a seat says no figure`);
    // The description is the owner's own words, never interface text; the program behind a seat is its mark.
    assert.equal(page.head('a').querySelector('.agents-head-use').hasAttribute('data-i18n-authored'), true);
    // The source label (product text + the user connection name) is authored, never a translation key; the rate stays
    // one `model price` template beside it.
    const metaLabel = page.head('a').querySelector('[data-subagent-identity]').querySelector('[data-i18n-authored]');
    assert.match(metaLabel.textContent, /OpenRouter/, 'the connection name lives in the authored span, out of translation');
    assert.equal(page.head('a').querySelector('[data-subagent-rate]').hasAttribute('data-i18n-fmt'), true);
    const mark = (id) => page.head(id).querySelector('[data-harness-identity]').dataset.harnessIdentity;
    assert.deepEqual(['s', 'sub', 'a'].map(mark), ['agy', 'agy', 'api']);
    const box = (id) => page.head(id).querySelector('.harness-identity-mark').getAttribute('viewBox');
    assert.deepEqual(['s', 'sub', 'a'].map(box), ['0 0 180 180', '0 0 180 180', '0 0 24 24'], 'Antigravity\'s own mark; an API key the neutral one');
    // A failed refresh keeps the key's rows for the chooser, never as the price now; a successful one brings it back.
    const good = answers['provider_id=openrouter'];
    answers['provider_id=openrouter'] = response({}, 503);
    await page.shown();
    assert.deepEqual([rate('a'), rate('b')], [null, null]);
    assert.equal(rate('w').textContent, '$8 in / $9 out per 1M tokens', 'another key\'s read is its own');
    answers['provider_id=openrouter'] = good;
    await page.shown();
    assert.equal(rate('a').textContent, '$3 in / $15 out per 1M tokens');
    assert.deepEqual(counts(), { 'harness_id=agy': 3, 'provider_id=openrouter': 3, 'provider_id=openrouter%40work': 3, 'view=sources': 3 },
        'each showing reads each once');
    // An answer of the named key that lists the built-in spelling prices neither row: its read is the named key's only.
    const work = answers['provider_id=openrouter%40work'];
    answers['provider_id=openrouter%40work'] = priced([{ value: 'vendor/model-a', price: { input: 99, output: 99 } }]);
    await page.shown();
    answers['provider_id=openrouter%40work'] = work;
    assert.equal(rate('a').textContent, '$3 in / $15 out per 1M tokens');
    assert.equal(rate('w'), null);
    await page.shown();
    assert.equal(rate('w').textContent, '$8 in / $9 out per 1M tokens');
    // A key removed meanwhile keeps no price, even while its earlier read is still held.
    page.server.meta.connections = meta.connections.filter((entry) => entry.id !== 'openrouter@work');
    await page.shown();
    assert.equal(rate('w'), null);
    assert.equal(rate('a').textContent, '$3 in / $15 out per 1M tokens');
    // Another reader's global catalogue update is not this core's key read: it costs no scoped query and moves no price.
    const before = counts();
    modelCatalog.adopt({ read_state: 'ok', errors: [], items: [{ value: 'vendor/model-a', price: { input: 99, output: 99 } }] });
    await settle();
    assert.deepEqual(counts(), before, 'a global update asks nothing of this core');
    assert.equal(rate('a').textContent, '$3 in / $15 out per 1M tokens', 'the key\'s own read is still the price');
});

test('a sign-in renews the list\'s session verdicts, never its source descriptors or its keys\' rates', async (t) => {
    const asked = [];
    const fetch = globalThis.fetch;
    globalThis.fetch = async (url) => { asked.push(String(url).split('?')[1]); return response({ read_state: 'ok', items: [], errors: [], model_sources: [] }); };
    t.after(() => { globalThis.fetch = fetch; });
    const rows = [api('a', 'vendor/model-a'), session('s', 'agy=claude-x'), api('sub', 'claudexor::agy-models=claude-x')];
    const catalog = createAgentModelCatalog({ state: { providers: [{ id: 'openrouter' }], modelSources: [] }, saved: true,
        rows: () => rows, apiCatalogAllowed: () => true, supportsScopes: () => true, changed() {}, adoptSources() {} });
    catalog.refresh({ list: true, accounts: true });
    await settle();
    assert.deepEqual(asked, ['harness_id=agy']);
    catalog.refresh({ list: true });
    await settle();
    assert.deepEqual(asked.slice(1).sort(), ['harness_id=agy', 'provider_id=openrouter', 'view=sources']);
});

test('a legacy core\'s one session list: a general retry reads it again only while it has not answered; a retry for an account change always does', () => {
    let reads = 0, answered = false;
    const row = session('s', 'codex=gpt-5.4');
    const catalog = createAgentModelCatalog({ state: { providers: [], modelSources: [] }, saved: true, rows: () => [row],
        apiCatalogAllowed: () => true, supportsScopes: () => false, readLegacySessions: () => { reads += 1; },
        legacyAnswered: () => answered, changed() {}, adoptSources() {} });
    catalog.read(row);
    catalog.read(row);
    assert.equal(reads, 1, 'asked once');
    catalog.read(row, 'unanswered');
    assert.equal(reads, 2, 'a list that has not answered, or failed, is read again');
    answered = true;
    catalog.read(row, 'unanswered');
    assert.equal(reads, 2, 'a list that answered stays on a general retry');
    catalog.read(row, true);
    assert.equal(reads, 3, 'an account change reads it again');
});

test('Setup retries a partial legacy session catalog for the chosen account, not its answered sibling', () => {
    const work = session('w', 'codex=gpt-work'), personal = session('p', 'codex=gpt-personal');
    work.route.credential_profile_id = 'work'; personal.route.credential_profile_id = 'personal';
    const failed = { credentialProfileId: 'personal', problem: { message: 'Catalog unavailable' } };
    const harness = { models: [], model_catalog: { partial: true, accounts: [failed, { credentialProfileId: 'work', catalog: { models: [] } }] } };
    let reads = 0;
    const catalog = createAgentModelCatalog({ state: { providers: [], modelSources: [] }, saved: false, readApiCatalog() {},
        rows: () => [work, personal], apiCatalogAllowed: () => true, supportsScopes: () => false, readLegacySessions: () => { reads++; },
        legacyAnswered: ({ route }) => legacySessionAnswered(harness, route, true), changed() {}, adoptSources() {} });
    catalog.read(personal);
    catalog.open(work); catalog.read(work, 'unanswered');
    assert.equal(reads, 1, 'an empty successful answer needs no retry');
    catalog.open(personal); catalog.read(personal, 'unanswered');
    assert.equal(reads, 3, 'both explicit retry paths reach the unresolved account');
    failed.catalog = { models: [] };
    catalog.open(personal);
    assert.equal(reads, 3, 'after a successful empty answer it no longer retries');
});

test('a legacy core: the list follows the one catalogue read — a failed refresh hides the price, a new one brings it back', async (t) => {
    const asked = [];
    const items = [api('a', 'vendor/model-a'), api('w', 'openrouter@work::vendor/model-b')];
    // A core without scoped catalogues: one full read answers every head.
    const meta = { connections: [{ id: 'openrouter', configured: true },
        { id: 'openrouter@work', kind: 'openrouter', name: 'work', configured: true, display: 'OpenRouter · work' }] };
    // What a refresh event hands the window's catalogue store: the read outcome, with or without rows.
    const figures = [{ value: 'vendor/model-a', price: { input: 3, output: 15 } },
        { value: 'openrouter@work::vendor/model-b', price: { input: 8, output: 9 } }];
    const full = (read_state, errors = [], rows = figures) => modelCatalog.adopt({ read_state, errors,
        items: read_state === 'ok' ? rows : undefined });
    full('ok');
    t.after(() => modelCatalog.adopt({ read_state: 'ok', errors: [], items: [] }));
    const page = await open(t, 'agents', { items, meta, catalog: (url) => { asked.push(String(url)); return response({}, 503); } });
    const rate = (id) => page.head(id).querySelector('[data-subagent-rate]');
    const label = (id) => page.head(id).querySelector('.ui-row-meta').textContent;
    assert.equal(rate('a').textContent, '$3 in / $15 out per 1M tokens', 'the head shows the rate the one full read published');
    assert.equal(rate('w').textContent, '$8 in / $9 out per 1M tokens', 'a named key\'s own entry, at that key\'s own rate');
    assert.equal(label('w'), 'API · OpenRouter · work · $8 in / $9 out per 1M tokens', 'the key\'s own name is the label');
    assert.deepEqual(asked, [], 'the list reads no catalogue of its own');
    // The refresh fails: the price goes at once; the head, its label and the rows the last read listed stay.
    full('transport', [{ provider_id: 'catalog', error: 'offline' }]);
    await settle();
    assert.equal(rate('a'), null, 'a failed refresh says no price');
    assert.equal(rate('w'), null);
    assert.equal(label('a'), 'API · OpenRouter', 'the label stays; only the figure goes');
    assert.deepEqual(page.heads(), ['a', 'w'], 'the agents stay on the list');
    assert.deepEqual(modelCatalog.catalog().items.map((item) => item.value), ['vendor/model-a', 'openrouter@work::vendor/model-b'],
        'the rows the last good read listed stay for a chooser, never as the price now');
    // A new success brings the price back, at the figures it now publishes.
    full('ok', [], [{ value: 'vendor/model-a', price: { input: 4, output: 16 } },
        { value: 'openrouter@work::vendor/model-b', price: { input: 1, output: 2 } }]);
    await settle();
    assert.equal(rate('a').textContent, '$4 in / $16 out per 1M tokens');
    assert.equal(rate('w').textContent, '$1 in / $2 out per 1M tokens');
    assert.deepEqual(asked, [], 'still no catalogue read from the list');
});

test('a background rate arrival patches the mounted list in place: the price appears, the row, the control and the focus stay', async (t) => {
    const items = [api('a', 'vendor/model-a'), api('w', 'openrouter@work::vendor/model-b')];
    const meta = { connections: [{ id: 'openrouter', configured: true },
        { id: 'openrouter@work', kind: 'openrouter', name: 'work', configured: true, display: 'OpenRouter · work' }] };
    modelCatalog.adopt({ read_state: 'ok', errors: [], items: [] });
    t.after(() => modelCatalog.adopt({ read_state: 'ok', errors: [], items: [], model_sources: [] }));
    const page = await open(t, 'agents', { items, meta, catalog: () => response({}, 503) });
    const head = page.head('a');
    const keep = page.container.querySelector('[data-review-pool-keep-one]');
    const origin = page.container.querySelector('[data-review-pool-history]');
    keep.focus();
    origin.open = true;
    assert.equal(page.head('a').querySelector('[data-subagent-rate]'), null, 'no price before the read lands');
    // The window's one catalogue read lands: the price arrives in the background.
    modelCatalog.adopt({ read_state: 'ok', errors: [], items: [{ value: 'vendor/model-a', price: { input: 3, output: 15 } }] });
    await settle();
    assert.equal(page.head('a').querySelector('[data-subagent-rate]').textContent, '$3 in / $15 out per 1M tokens');
    assert.equal(page.head('a'), head, 'the row that was drawn is the row that is shown');
    assert.equal(page.container.querySelector('[data-review-pool-keep-one]'), keep, 'the control keeps its place');
    assert.equal(page.container.querySelector('[data-review-pool-history]'), origin, 'the disclosure is the same one');
    assert.equal(origin.open, true, 'and it stays open');
    assert.equal(globalThis.document.activeElement, keep, 'the caret is not taken away');
    // A tick that changes nothing keeps all of it: the price, the row, the control, the disclosure and the caret.
    await page.shown();
    assert.equal(page.head('a').querySelector('[data-subagent-rate]').textContent, '$3 in / $15 out per 1M tokens');
    assert.equal(page.head('a'), head, 'the row that was drawn is the row that is shown');
    assert.equal(page.container.querySelector('[data-review-pool-keep-one]'), keep, 'the control keeps its place');
    assert.equal(page.container.querySelector('[data-review-pool-history]'), origin, 'the disclosure is the same one');
    assert.equal(origin.open, true, 'and it stays open');
    assert.equal(globalThis.document.activeElement, keep, 'the caret is not taken away');
    // A key removed meanwhile takes its price away, and the list around it stays where it is.
    page.server.meta.connections = meta.connections.filter((entry) => entry.id !== 'openrouter');
    await page.shown();
    assert.equal(page.head('a').querySelector('[data-subagent-rate]'), null, 'a key that is gone says no price');
    assert.equal(page.container.querySelector('[data-review-pool-keep-one]'), keep, 'the control keeps its place');
    assert.equal(page.container.querySelector('[data-review-pool-history]'), origin, 'the disclosure is the same one');
    assert.equal(origin.open, true, 'and it stays open');
});

test('an open agent\'s page hears another reason of the engine in place: the field being typed in stays', async (t) => {
    const next_up = { kind: 'none', reason: 'a reserve saved by the owner' };
    const page = await open(t, 'agents/s', { items: [session('s', 'agy=gemini-x')], meta: { setup_contract: { scopedModelCatalogs: true }, connections: [] },
        catalog: async () => response({ read_state: 'ok', items: [], errors: [], session_catalog: { models: [{ id: 'gemini-x' }] } }),
        status: { daemon: { state: 'running' }, harnesses: [{ id: 'agy', display_name: 'Antigravity' }], quota: [], reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
            profiles: { accountPools: [{ harness_id: 'agy', next_up }], profiles: [
                { profile: { harness_id: 'agy', profile_id: 'agy-1', enabled: true }, status: { verification: 'passed' } }] } } });
    const [field, reason, said] = ['[data-subagent-field="recommended_use"]', '[data-subagent-engine-reason]', '[data-subagent-status]']
        .map((selector) => page.container.querySelector(selector));
    assert.deepEqual([reason.hidden, reason.querySelector('dd').textContent], [false, 'a reserve saved by the owner']);
    assert.match(said.textContent, /accounts are signed in, but none is offered now/);
    next_up.reason = 'every enabled account is over its quota window';
    await claudexorStatus.refresh();
    await settle();
    assert.equal(reason.querySelector('dd').textContent, 'every enabled account is over its quota window');
    assert.equal(page.container.querySelector('[data-subagent-field="recommended_use"]'), field);
    Object.assign(next_up, { kind: 'profile', profileId: 'agy-1' });
    await claudexorStatus.refresh();
    await settle();
    assert.equal(reason.hidden, true, 'an account is offered again: nothing to quote');
    page.handle.unmount();
});

test('a late session verdict reaches the mounted list: the warning, the Unavailable count and the row itself', async (t) => {
    const status = {
        daemon: { state: 'running' },
        harnesses: [{ id: 'agy', display_name: 'Antigravity' }, { id: 'cursor', display_name: 'Cursor' }],
        profiles: { profiles: [
            { profile: { harness_id: 'agy', profile_id: 'agy-1', enabled: true }, status: { verification: 'passed' } },
            { profile: { harness_id: 'cursor', profile_id: 'cur-1', enabled: true }, status: { verification: 'passed' } },
        ] },
        quota: [],
        reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
    };
    const globals = ['document', 'window', 'fetch', 'requestAnimationFrame', 'setTimeout']
        .map((key) => ({ key, value: globalThis[key], owned: Object.hasOwn(globalThis, key) }));
    const subscribers = claudexorStatus.subscriberCount;

    // Each view controls when its Antigravity verdict arrives. Cursor answers immediately.
    function heldCatalog() {
        let arrive;
        const pending = new Promise((resolve) => { arrive = resolve; });
        const urls = [];
        return { arrive, urls, read: async (url) => {
            urls.push(url);
            if (url.includes('harness_id=agy')) await pending;
            return response({ read_state: 'ok', items: [], errors: [], session_catalog: { models: [{ id: 'claude-other' }] } });
        } };
    }

    async function withPage(name, options, check, { holdCatalog = true } = {}) {
        await t.test(name, async (pageTest) => {
            const catalog = holdCatalog ? heldCatalog() : null;
            let page;
            try {
                page = await open(pageTest, 'agents', catalog ? { ...options, status, catalog: catalog.read } : options);
                await check(page, catalog?.arrive, catalog?.urls);
            } finally {
                try {
                    page?.handle.unmount();
                } finally {
                    catalog?.arrive();
                    page?.container.remove();
                    await settle();
                }
            }
        });
        // setup restores values; it assigns undefined even for a global that did not exist.
        for (const { key, value, owned } of globals) {
            if (!owned && globalThis[key] === value) delete globalThis[key];
        }
        for (const { key, value, owned } of globals) {
            assert.equal(globalThis[key], value, `${name}: restored global ${key}`);
            assert.equal(Object.hasOwn(globalThis, key), owned, `${name}: restored ownership of global ${key}`);
        }
        assert.equal(claudexorStatus.subscriberCount, subscribers, `${name}: page released its status subscriptions`);
    }

    // Negative -> positive Unavailable filter witness from All view (inactive zero-count chip omitted until verdict arrives).
    await withPage('All: the late verdict adds the Unavailable filter', {
        items: [api('a', 'vendor/model-a'), session('s', 'agy=claude-x')],
        meta: { setup_contract: { scopedModelCatalogs: true }, connections: [] },
    }, async (fromAll, arrive) => {
        assert.equal(fromAll.container.querySelector('[data-agents-filter="unavailable"]'), null, 'inactive zero-count Unavailable chip is omitted');
        const sessionHead = fromAll.head('s');
        const allChip = fromAll.container.querySelector('[data-agents-filter="all"]');
        allChip.focus();
        arrive();
        await settle();
        assert.equal(fromAll.container.querySelector('[data-agents-filter="all"]'), allChip, 'surviving filter retains its element');
        assert.equal(globalThis.document.activeElement, allChip, 'surviving filter retains focus');
        // The verdict rewrote that head's title in place: its name keeps the sign after it, the new chip comes after both.
        const patched = fromAll.head('s').querySelector('.ui-row-title');
        assert.deepEqual([fromAll.head('s') === sessionHead, Boolean(patched.children[0].querySelector('.ui-door-sign')),
            /Unavailable/.test(patched.children.at(-1).textContent)], [true, true, true], 'a patched title keeps the sign after the name');
        const appearedChip = fromAll.container.querySelector('[data-agents-filter="unavailable"]');
        assert.ok(appearedChip, 'Unavailable filter chip appears once verdict turns positive');
        assert.deepEqual(chipSays(appearedChip), ['Unavailable', '1']);
        await appearedChip.fire('click', {});
        assert.deepEqual(fromAll.heads(), ['s']);
    });

    // A reviewer's title says it as well, patched in place; its name, which carries no sign there, stays an authored one.
    await withPage('Reviewers: the late verdict reaches a head that has no switch', {
        view: 'reviewers', items: [session('s', 'agy=claude-x', { review_eligible: true })],
        meta: { setup_contract: { scopedModelCatalogs: true }, connections: [] },
    }, async (page, arrive) => {
        const head = page.head('s'), title = head.querySelector('.ui-row-title');
        const said = () => [title.querySelectorAll('[data-i18n-authored]').map((node) => node.textContent).join(), title.querySelectorAll('.ui-chip').map((node) => node.textContent).join()];
        assert.deepEqual(said(), ['claude-x', '']);
        arrive();
        await settle();
        assert.deepEqual([page.head('s') === head, ...said(), title.querySelector('.ui-door-sign')], [true, 'claude-x', 'Unavailable', null]);
    });

    for (const scope of ['work', 'owned', undefined]) {
        await withPage(`saved Cursor pin: ${scope ?? 'legacy core'}`, {
            items: [session('s', 'cursor=context/1m/gemini-4-neon-xhigh', { route: {
                kind: 'agent_session', target_id: 'cursor=context/1m/gemini-4-neon-xhigh', credential_profile_id: 'work-only',
            } })],
            meta: { setup_contract: { scopedModelCatalogs: true, nativeSessionAccountScope: scope }, connections: [] },
        }, async (page, _arrive, urls) => {
            const head = page.head('s').querySelector('.ui-row-title');
            assert.equal(head.textContent.includes('Unavailable'), scope !== 'work');
            assert.equal(Boolean(page.container.querySelector('[data-agents-filter="unavailable"]')), scope !== 'work');
            await page.shown();
            assert.equal(urls.some((url) => url.includes('harness_id=cursor')), scope !== 'work',
                'a list reload never hands a managed pin to the service; owned and legacy lists still read it');
        });
    }

    // Initial view=unavailable: empty before agy settles, then ['s'] with Unavailable 1.
    await withPage('Unavailable: an initially empty list receives the row', {
        view: 'unavailable', items: [session('s', 'agy=claude-x')],
        meta: { setup_contract: { scopedModelCatalogs: true }, connections: [] },
    }, async (single, arrive) => {
        assert.deepEqual(single.heads(), [], 'the model list is not read yet, so nothing is unavailable yet');
        arrive();
        await settle();
        assert.deepEqual(single.heads(), ['s'], 'the row that became unavailable joins the list it is filtered by');
        assert.deepEqual(chipSays(single.container.querySelector('[data-agents-filter="unavailable"]')), ['Unavailable', '1']);
    });

    // Selected filter gets a late Antigravity row in roster order without re-entry.
    await withPage('Unavailable: a late row joins before the existing row', {
        view: 'unavailable',
        items: [session('s', 'agy=claude-x'), session('last', 'cursor=grok-missing')],
        meta: { setup_contract: { scopedModelCatalogs: true }, connections: [] },
    }, async (page, arrive) => {
        const survivingLast = page.head('last');
        assert.deepEqual(page.heads(), ['last'], 'only the already-unavailable trailing row shows before agy settles');
        arrive();
        await settle();
        assert.deepEqual(page.heads(), ['s', 'last'], 'late unavailable row inserts in roster order');
        assert.equal(page.head('last'), survivingLast, 'surviving filtered row keeps its element');
        assert.match(page.head('s').querySelector('.ui-row-title').textContent, /Unavailable/, 'the head says it');
        const chip = page.container.querySelector('[data-agents-filter="unavailable"]');
        // The filter says how many: its words are its label and the count is the shared small mark beside them, through a
        // repaint too (forced colours underline the words).
        assert.deepEqual(chipSays(chip), ['Unavailable', '2']);
        assert.equal(chip.getAttribute('aria-pressed'), 'true', 'and it is the one shown');
    });

    // Selected zero-count filter chip stays rendered with count 0 when its view is active.
    await withPage('Unavailable: the selected zero-count filter stays visible', {
        view: 'unavailable', items: [api('a', 'vendor/model-a')],
    }, (emptySelected) => {
        const zeroChip = emptySelected.container.querySelector('[data-agents-filter="unavailable"]');
        assert.ok(zeroChip, 'selected zero-count filter stays present');
        assert.deepEqual(chipSays(zeroChip), ['Unavailable', '0']);
        assert.equal(zeroChip.getAttribute('aria-pressed'), 'true');
        assert.equal(emptySelected.container.querySelector('[data-agents-filter="off"]'), null, 'inactive zero-count filter is omitted');
        assert.deepEqual(chipSays(emptySelected.container.querySelector('[data-agents-filter="reviewers"]')), ['Reviewers', '0'], 'but Reviewers: the first one is chosen there');
    }, { holdCatalog: false });
});

test('no-op pool tick and review-pool chrome arrival preserve Add, Keep one per model, filter and open Reviewer origin', async (t) => {
    const env = setup(t);
    const items = [api('r1', 'vendor/model-a', { review_eligible: true }), api('r2', 'vendor/model-a', { review_eligible: true })];
    const server = fakeServer(env, { items });
    let poolPayload = { pool: [], last_executions: {}, row_costs: {}, migration: { outcome: 'converted', source: 'file', snapshot: 'snap-1' } };
    env.routes.set('/api/review-pool', () => response(poolPayload));
    const page = await open(t, 'agents', { env, server });
    const origin = page.container.querySelector('[data-review-pool-history]');
    const addBtn = page.container.querySelector('[data-subagent-add]');
    const keepBtn = page.container.querySelector('[data-review-pool-keep-one]');
    const filterBtn = page.container.querySelector('[data-agents-filter="all"]');
    assert.equal(origin.hidden, false);
    origin.open = true;
    addBtn.focus();
    await page.shown();
    assert.equal(page.container.querySelector('[data-review-pool-history]'), origin);
    assert.equal(origin.open, true, 'open Reviewer origin stays open on no-op pool tick');
    assert.equal(page.container.querySelector('[data-subagent-add]'), addBtn);
    assert.equal(globalThis.document.activeElement, addBtn, 'Add keeps its element and focus');
    assert.equal(page.container.querySelector('[data-review-pool-keep-one]'), keepBtn);
    assert.equal(page.container.querySelector('[data-agents-filter="all"]'), filterBtn);
    filterBtn.focus();
    poolPayload = { ...poolPayload, pool_without_credentials: ['r1'] };
    await page.shown();
    assert.match(page.container.querySelector('[data-review-pool-note]').textContent, /r1/);
    assert.equal(page.container.querySelector('[data-agents-filter="all"]'), filterBtn);
    assert.equal(globalThis.document.activeElement, filterBtn, 'surviving filter keeps focus on chrome update');
    assert.equal(origin.open, true, 'open Reviewer origin stays open on non-row chrome update');
});

test('an agent\'s name, a snapshot and the server\'s diagnostics are never asked of the translator; the words around them are', async (t) => {
    const env = setup(t), copy = { review_eligible: true };
    const server = fakeServer(env, { items: [api('one', 'vendor/quill-model', copy), api('two', 'vendor/quill-model', copy), api('three', 'vendor/Settings')],
        meta: { available_subagents: { source: 'configured', candidate: null, diagnostics: [{ code: 'quill', message: 'route is odd' }] } } });
    env.routes.set('/api/review-pool', () => response({ pool: [{ subagent_id: 'one' }, { subagent_id: 'two' }], last_executions: {}, row_costs: {},
        pool_without_credentials: ['quill-seat'], migration: { outcome: 'converted', source: 'file', snapshot: 'quill.json' } }));
    speak(RUSSIAN);
    const page = await open(t, 'agents', { env, server });
    t.after(() => speak(ENGLISH));
    const templates = pendingMisses();
    const { page: drawn, asked } = overlaid(() => markupOf(page.container));
    assert.deepEqual([...templates, ...asked].filter((key) => /quill/i.test(key)), []);
    assert.deepEqual(drawn.querySelectorAll('[data-entry-switch]').map((node) => node.getAttribute('aria-label')),
        ['Available: quill-model', 'Available: quill-model', 'Available: Settings']);
    assert.match(drawn.querySelector('[data-review-pool-copies-text]').textContent, /^quill-model and quill-model are copies of one model/);
    const said = templates.join('\n');
    for (const part of ['Available: {name}', '{agent1} and {agent2} are copies of one model: a review that asks all of them pays for {n3} runs of it',
        'No credentials in this install for {models}: those seats cannot answer.', 'snapshot {file}']) assert.ok(said.includes(part), `${part} is asked for`);
    for (const key of ['Add agent', 'Keep one per model', 'Reviewer origin']) assert.ok(asked.includes(key), `${key} is asked for`);
    assert.equal(namedSentence('At most 10 rows.', () => 'Quill'), 'At most 10 rows.', 'a sentence that names no card is left to the page');
    // What a sentence quotes is the owner's (a stable ID), in setup too, which keeps the card's number.
    const twins = overlaid(() => `<p>${namedSentence('Subagent 2 repeats stable ID “quill”.', () => 'Settings')}</p><p>${namedSentence('Subagent 2 repeats stable ID “quill”.')}</p>`);
    assert.deepEqual([twins.page.textContent, twins.asked.sort()], ['Settings repeats stable ID “quill”.Subagent 2 repeats stable ID “quill”.',
        ['Subagent {n1} repeats stable ID “{quoted2}”.', '{agent1} repeats stable ID “{quoted2}”.']]);
});

test('an agent\'s page is titled by its name as written: the name may spell the account it is pinned to', async (t) => {
    const titles = [], pinned = session('quill', 'codex=gpt-test', { route: { kind: 'agent_session', target_id: 'codex=gpt-test', credential_profile_id: 'quill@private.test' } });
    const options = { items: [pinned], ctx: { setLiteralTitle: (title) => titles.push(title) } };
    await open(t, 'agents/quill', options);
    assert.match(titles.at(-1), /quill@private\.test/);
    await open(t, 'agents/new', { ctx: { setLiteralTitle: () => assert.fail('a new agent has no name yet') } });
});

test('translated chrome and live in-flight switch differences do not force full repaint or clobber translations', async (t) => {
    const env = setup(t);
    const items = [api('r1', 'vendor/model-a', { review_eligible: true }), api('r2', 'vendor/model-a', { review_eligible: true })];
    const server = fakeServer(env, { items });
    let poolPayload = { pool: [], last_executions: {}, row_costs: {}, migration: { outcome: 'converted', source: 'file', snapshot: 'snap-1' } };
    env.routes.set('/api/review-pool', () => response(poolPayload));
    const page = await open(t, 'agents', { env, server });
    const origin = page.container.querySelector('[data-review-pool-history]');
    const keepBtn = page.container.querySelector('[data-review-pool-keep-one]');
    const addBtn = page.container.querySelector('[data-subagent-add]');
    const filterBtn = page.container.querySelector('[data-agents-filter="all"]');
    const titleEl = page.container.querySelector('.agents-card-title');
    const copiesText = page.container.querySelector('[data-review-pool-copies-text]');
    const rowTitle = page.head('r1').querySelector('.ui-row-title');
    const rowSwitch = page.toggle('r1');
    // Simulate i18n MutationObserver localization and an in-flight live checkbox toggle.
    titleEl.textContent = '2 агента';
    filterBtn.textContent = 'Все 2';
    copiesText.textContent = 'Переведённый текст копий';
    rowTitle.textContent = 'переведённый-заголовок';
    rowSwitch.setAttribute('aria-label', 'Доступен: model-a');
    rowSwitch.checked = false;
    origin.open = true;
    keepBtn.focus();

    poolPayload = { ...poolPayload, pool_without_credentials: ['r1'] };
    await page.shown();
    assert.match(page.container.querySelector('[data-review-pool-note]').textContent, /r1/);
    assert.equal(page.container.querySelector('[data-review-pool-keep-one]'), keepBtn);
    assert.equal(globalThis.document.activeElement, keepBtn, 'Keep one per model keeps element and focus');
    assert.equal(page.container.querySelector('[data-subagent-add]'), addBtn);
    assert.equal(page.container.querySelector('[data-agents-filter="all"]'), filterBtn);
    assert.equal(page.container.querySelector('[data-review-pool-history]'), origin);
    assert.equal(origin.open, true, 'open Reviewer origin stays open');
    assert.equal(titleEl.textContent, '2 агента', 'translated card title stays intact');
    assert.equal(filterBtn.textContent, 'Все 2', 'translated unchanged filter text stays intact');
    assert.equal(copiesText.textContent, 'Переведённый текст копий', 'translated unchanged copies text stays intact');
    assert.equal(rowTitle.textContent, 'переведённый-заголовок', 'translated unchanged row title stays intact');
    assert.equal(rowSwitch.getAttribute('aria-label'), 'Доступен: model-a', 'translated unchanged switch aria-label stays intact');
});

test('discovery-only automatic chrome change falls back to full paint without stale state.html cache', async (t) => {
    const { createAvailableSubagentsEditor } = await import('../modules/subagents_settings.js');
    const env = setup(t);
    const createElement = env.document.createElement;
    env.document.createElement = (tag) => {
        const node = createElement(tag);
        if (tag === 'template') node.content = node;
        return node;
    };
    const host = new NodeStub();
    host.id = 'agents-chrome-test';
    env.mount.appendChild(host);
    const editor = createAvailableSubagentsEditor({
        hostId: 'agents-chrome-test',
        page: { entry: '', ctx: { ask: async () => true, openSettings: () => true }, reload: async () => {}, shown: () => true, filter: 'all' },
    });
    editor.mount({ bindStatus: false });
    const setting = { enabled: true, items: [api('a', 'vendor/model-a')] };
    editor.load(setting, { source: 'undecided', automatic: false });
    assert.ok(host.querySelector('[data-agents-automatic]'), 'automatic notice shown initially');
    // Same items with source changing to configured triggers discoveryOnly=true; outer chrome must update.
    editor.applyGeneratedPreview({ available_subagents: setting, source: 'configured', diagnostics: [] });
    assert.equal(host.querySelector('[data-agents-automatic]'), null, 'automatic notice removed on chrome fallback');
    editor.destroy();
});

test('an agent\'s page names its source from a descriptor that arrives late, and the form keeps what the owner typed', async (t) => {
    const items = [api('late-descriptor', 'claudexor::agy-models=claude-x')];
    const meta = { setup_contract: { scopedModelCatalogs: true }, connections: [] };
    // The descriptor arrives when the test lets it, after the owner typed: a fixed delay raced the page's own
    // opening on a loaded runner, and the descriptor could land before the first look.
    const asked = [];
    const subscribers = claudexorStatus.subscriberCount;
    let arrive, page;
    const late = new Promise((resolve) => { arrive = resolve; });
    try {
        page = await open(t, 'agents/late-descriptor', { items, meta, catalog: async (url) => {
            const query = url.split('?')[1];
            asked.push(query);
            if (query === 'view=sources') await late;
            return response({ read_state: 'ok', items: [], errors: [], model_sources: query === 'view=sources'
                ? [{ id: 'agy-models', label: 'Antigravity models', credentialHarness: 'agy' }] : [] });
        } });
        assert.ok(claudexorStatus.subscriberCount > subscribers, 'the page subscribes to account status');
        const lead = () => page.container.querySelector('.settings-page-lead').textContent;
        assert.deepEqual(asked.filter((query) => query === 'view=sources'), ['view=sources'], 'the descriptor read is out, unanswered');
        assert.match(lead(), /agy-models/, 'before the descriptor the source names its own id');
        const purpose = page.container.querySelector('[data-subagent-field="recommended_use"]');
        purpose.value = 'my own words';
        await purpose.fire('input', { target: purpose });
        // From the answer to the page, only promise reactions remain: settle() runs them, with no clock to wait out.
        arrive();
        await settle();
        assert.match(lead(), /Antigravity models/, 'the descriptor that arrived late names the program');
        assert.equal(page.container.querySelector('[data-subagent-field="recommended_use"]').value, 'my own words',
            'the form keeps what the owner typed');
    } finally {
        try {
            page?.handle.unmount();
        } finally {
            // The fake response ignores AbortSignal; release it even on failure, before the fixture restores globals.
            arrive();
            await settle();
        }
    }
    assert.equal(claudexorStatus.subscriberCount, subscribers, 'unmount releases the page\'s status subscriptions');
});

test('sources a recovering engine refuses are awaited on an agent\'s page as in Models, with no press asked for', async (t) => {
    const meta = { setup_contract: { scopedModelCatalogs: true }, connections: [] };
    for (const [code, said, silent] of [['daemon_recovery_only', /Subscription models are read here once Claudexor is ready\./, /press Read again in Models/],
        ['daemon_unreachable', /press Read again in Models/, /once Claudexor is ready/]]) {
        const page = await open(t, 'agents/one', { items: [api('one', 'openrouter::m')], meta, catalog: async () => response({ read_state: 'failed', items: [],
            model_sources: [], errors: [{ provider_id: 'claudexor', source_id: '', code, error: 'refused' }] }) });
        const options = page.container.querySelector('[data-subagent-field="route"]').innerHTML;
        assert.match(options, said, code);
        assert.doesNotMatch(options, silent, code);
        page.handle.unmount();
    }
});

test('a legacy core takes the source descriptors from the one catalogue read: the program\'s own mark, with no second read', async (t) => {
    const asked = [];
    const items = [api('sub', 'claudexor::agy-models=claude-x')];
    modelCatalog.adopt({ read_state: 'ok', errors: [], items: [] });
    t.after(() => modelCatalog.adopt({ read_state: 'ok', errors: [], items: [], model_sources: [] }));
    const page = await open(t, 'agents', { items, meta: { connections: [] },
        catalog: (url) => { asked.push(String(url)); return response({}, 503); } });
    const mark = () => page.head('sub').querySelector('[data-harness-identity]').dataset.harnessIdentity;
    assert.equal(mark(), '', 'without a descriptor the opaque source id names no program');
    assert.match(page.head('sub').querySelector('[data-subagent-identity]').textContent, /agy-models/);
    // The one full read lands and names the source: the program's own mark follows it, with no second read.
    modelCatalog.adopt({ read_state: 'ok', errors: [], items: [],
        model_sources: [{ id: 'agy-models', label: 'Antigravity models', credentialHarness: 'agy' }] });
    await settle();
    assert.equal(mark(), 'agy', 'the descriptor earns the program\'s own mark');
    assert.match(page.head('sub').querySelector('[data-subagent-identity]').textContent, /Antigravity models/);
    assert.deepEqual(asked, [], 'the list reads no catalogue of its own');
});

test('a page left while its settings read is out starts no catalogue read of its own', async (t) => {
    const meta = { setup_contract: { scopedModelCatalogs: true }, connections: [{ id: 'openrouter', configured: true }] };
    // The settings read answers when the test says so. The same page still shown at that answer reads its key's rate:
    // without that control, a left page asking for nothing would prove nothing.
    for (const left of [false, true]) {
        const name = left ? 'left before the answer: no catalogue read' : 'still shown at the answer: its key\'s rate is read';
        await t.test(name, async (pageTest) => {
            const asked = [];
            let answer, page, mounted = false;
            const hold = new Promise((resolve) => { answer = resolve; });
            // Whatever an assertion says, the page goes exactly once and the held read answers within this subtest.
            const unmount = () => { if (mounted) { mounted = false; page.handle.unmount(); } };
            try {
                page = await open(pageTest, 'agents', { items: [api('a', 'vendor/model-a')], meta, hold,
                    catalog: (url) => { asked.push(url.split('?')[1]); return response({}, 503); } });
                mounted = true;
                assert.deepEqual([page.env.calls.filter((url) => url === '/api/settings').length, page.server.reads], [1, 0],
                    'the page\'s settings read is out, unanswered');
                if (left) unmount();
                answer();
                await settle();
                assert.equal(page.server.reads, 1, 'the read answered');
                assert.deepEqual(asked, left ? [] : ['provider_id=openrouter'],
                    left ? 'the page that was left asks for no catalogue' : 'the page still shown reads its key\'s rate');
            } finally {
                try {
                    unmount();
                } finally {
                    answer();
                    await settle();
                }
            }
        });
    }
});

test('a door\'s view is the list\'s first filter: Reviewers opens the list on its reviewers, any other on all', async (t) => {
    const chosen = (page) => page.container.querySelectorAll('[data-agents-filter]').filter((chip) => chip.getAttribute('aria-pressed') === 'true')
        .map((chip) => chip.dataset.agentsFilter);
    const reviewers = await open(t, 'agents', { view: 'reviewers' });
    assert.deepEqual(chosen(reviewers), ['reviewers']);
    assert.deepEqual(reviewers.heads(), ['reviewer'], 'only the agents that read finished work');
    assert.equal(ROWS.find((row) => row.id === 'permissions:reviewers').control.view, 'reviewers', 'the door names its view');
    reviewers.handle.unmount();
    const plain = await open(t, 'agents', { view: 'nothing-such' });
    assert.deepEqual(chosen(plain), ['all']);
    assert.deepEqual(plain.heads(), ['reviewer', 'recheck', 'scout']);
});

// Who reviews (agents_list_view.js createReviewersChoice): the Reviewers view says it, and one check per agent chooses it
// there for a moment. POOL holds every kind of agent: plain, marked, marked but off, off.
const POOL = () => [
    api('helper', 'vendor/model-a'),
    session('reviewer', 'codex=gpt-test', { review_eligible: true }),
    api('quiet', 'vendor/model-b', { review_eligible: true, enabled: false }),
    api('scout', 'openai::gpt-6-luna', { enabled: false }),
    session('second', 'cursor=grok-test', { review_eligible: true, effort: 'high' }),
];
const ALONE = 'None is on: the main model will review alone', SAVED = 'Saved · applies to new tasks';
const listSwitch = (page) => page.container.querySelector(`[data-setting-row="${KEY}"]`).querySelector('[data-setting-control]');
async function keepOne(page) {
    const button = page.container.querySelector('[data-review-pool-keep-one]');
    await button.fire('click', { target: button });
    await settle();
}
async function openReviewers(t, options = {}) {
    const page = await open(t, 'agents', { items: POOL(), view: 'reviewers', ...options });
    const button = (name) => page.container.querySelector(`[data-subagent-field="reviewers-${name}"]`);
    const check = (id) => page.head(id).querySelector('[data-subagent-field="reviews"]');
    const line = () => page.container.querySelector('[data-reviewers-said]'), bar = () => page.container.querySelector('.agents-choice');
    return Object.assign(page, { button, check, line,
        // The bar holds its two words, the count and the warning, and shows one of them.
        said: () => (bar()?.hasAttribute('data-alone') ? bar().querySelector('.ui-status') : line()).textContent,
        warns: () => line().getAttribute('data-tone') === 'warn',
        // What the choice's own Save said; `result` is what any other write of the list did.
        answer: () => page.container.querySelector('[data-reviewers-result]').textContent,
        choosing: () => Boolean(button('save')),
        ticked: () => page.heads().filter((id) => isOn(check(id))),
        marked: () => page.server.roster.items.filter((row) => row.review_eligible === true).map((row) => row.subagent_id),
        async act(name) { await button(name).fire('click'); await settle(); },
        async tick(id, on) { await page.press(check(id), on); } });
}
// From now on each read of the settings answers what `script(document, nth)` leaves of it, or fails where that throws.
// `nth` counts from 1: a Save pressed next takes the first read for itself, before it posts. Answers the way back.
function scriptReads(page, script) {
    const answer = page.env.routes.get('/api/settings');
    let reads = 0;
    page.env.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method === 'POST') return answer(url, init);
        const nth = (reads += 1), doc = await (await answer(url, init)).json();
        await script(doc, nth);
        return response(doc);
    });
    return () => page.env.routes.set('/api/settings', answer);
}
const offline = () => { throw new TypeError('offline'); };
const offlineAfterItsOwn = (_doc, nth) => { if (nth > 1) offline(); };

test('Reviewers at rest: who is marked, Off included, how many of them are on, no switch, and one way to change it', async (t) => {
    const page = await openReviewers(t);
    const facts = (id) => {
        const [title, actions] = ['.ui-row-title', '.ui-row-actions'].map((part) => page.head(id).querySelector(part));
        return [title.querySelectorAll('[data-i18n-authored]').map((node) => node.textContent).join(''), title.querySelectorAll('.ui-chip').map((node) => node.textContent).join(),
            ...[title, actions].map((part) => Boolean(part.querySelector('.ui-door-sign'))), Boolean(page.toggle(id))];
    };
    // The name (authored, never translated), its chips, then where the door's sign stands: at the row's end, for no switch is there.
    assert.deepEqual(page.heads().map((id) => [id, ...facts(id)]), [['reviewer', 'gpt-test', '', false, true, false],
        ['quiet', 'model-b', 'Off', false, true, false], ['second', 'grok-test/high', '', false, true, false]]);
    assert.deepEqual([page.said(), page.warns()], ['2 of 3 enabled for review · 1 is Off, so reviews skip it', false]);
    assert.deepEqual([page.button('edit').textContent, page.choosing()], ['Edit reviewers', false]);
    await page.head('second').fire('click', { target: page.head('second') });
    assert.deepEqual(page.opened, ['agents/second'], 'a head opens its agent');
    // Every other view keeps its switch at the row's end, the sign after the name and the Reviewer mark, and says nothing of who reviews.
    await page.container.querySelector('[data-agents-filter="all"]').fire('click');
    assert.deepEqual(page.heads().map((id) => [id, ...facts(id)]), [['helper', 'model-a', '', true, false, true],
        ['reviewer', 'gpt-test', 'Reviewer', true, false, true], ['quiet', 'model-b', 'Reviewer', true, false, true],
        ['scout', 'gpt-6-luna', '', true, false, true], ['second', 'grok-test/high', 'Reviewer', true, false, true]]);
    assert.deepEqual([page.button('edit'), page.line(), page.server.posts.length], [null, null, 0]);
});

// One agent, two places: a task starts it on the default Engine, a review seats it on this computer with its account here
// (the rule: review_pool_copies.test.js "a review seat is said"). Only here is that account known, and it is switched off.
test('who reviews is named and judged by its review seat, in every other view by where a task starts it', async (t) => {
    const status = { daemon: { state: 'running' }, harnesses: [{ id: 'codex', display_name: 'Codex' }], quota: [], reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
        profiles: { profiles: [{ profile: { harness_id: 'codex', profile_id: 'mac-pin', enabled: false }, status: { verification: 'passed' } }] } };
    const pinned = { kind: 'agent_session', target_id: 'codex=gpt-test', credential_profile_id: 'mac-pin' };
    const page = await openReviewers(t, { status, view: '', items: ['follows', 'copy', 'moved'].map((id) => session(id, '', { route: pinned, review_eligible: true })),
        plain: { OUROBOROS_NEW_SESSIONS_COMPUTER: 'other-box', OUROBOROS_SUBAGENT_COMPUTERS: '{"moved":"test-box"}' } });
    const filter = (key) => page.container.querySelector(`[data-agents-filter="${key}"]`);
    const facts = (id) => { const title = page.head(id).querySelector('.ui-row-title'); return [title.children[0].textContent.trim(), title.querySelectorAll('.ui-chip').map((node) => node.textContent).join()]; };
    const copies = () => page.container.querySelector('[data-review-pool-copies-text]').textContent.split(' are copies')[0];
    const [helper, seat, moved] = ['gpt-test/on:other-box', 'gpt-test/@mac-pin', 'gpt-test/on:test-box'];
    assert.deepEqual([facts('follows'), facts('moved'), copies()], [[helper, 'Reviewer'], [moved, 'Reviewer'], `${helper} and ${helper}`]);
    assert.equal(filter('unavailable'), null, 'the filters count by where a task starts');
    await filter('reviewers').fire('click');
    for (const act of ['', 'edit']) {
        if (act) await page.act(act);
        assert.deepEqual([facts('follows'), facts('moved'), copies()], [[seat, 'Unavailable'], [moved, ''], `${seat} and ${seat}`]);
    }
    await page.act('cancel');
    assert.equal(filter('unavailable'), null);
});

test('choosing who reviews lists every agent, those that review on top: a head is its own check\'s label, and a press moves no row', async (t) => {
    const page = await openReviewers(t, { items: [...POOL(), session('twin', 'cursor=gpt-test')] });
    await page.act('edit');
    assert.deepEqual(page.container.querySelector('.settings-rows').children.map((node) => node.dataset.entryId || node.textContent),
        ['reviewer', 'quiet', 'second', 'Other agents', 'helper', 'scout', 'twin'], 'each part in the list\'s order');
    assert.equal(page.container.querySelector('.agents-filters'), null, 'the bar stands in the filters\' place');
    assert.deepEqual([page.said(), page.ticked(), page.handle.unsaved()], ['3 chosen', ['reviewer', 'quiet', 'second'], false]);
    const groups = page.container.querySelector('.agents-root').querySelectorAll('[role="group"]').map((node) => node.getAttribute('aria-label'));
    assert.deepEqual([groups.length, new Set(groups).size], [2, 2], 'the bar and the list are told apart by name');
    const part = (ref) => page.container.querySelector(`#${ref}`);
    const named = (id) => part(page.check(id).getAttribute('aria-labelledby')).children.map((node) => node.textContent);
    const described = (id) => page.check(id).getAttribute('aria-describedby').split(' ').map((ref) => part(ref).textContent);
    const heads = page.heads().map((id) => page.head(id));
    for (const head of heads) {
        const check = head.querySelector('input');
        assert.deepEqual([head.tagName, check.closest('label') === head, head.querySelectorAll('input').length, head.querySelectorAll('button').length], ['label', true, 1, 0]);
        await head.fire('click', { target: head });
    }
    assert.deepEqual(page.opened, [], 'nothing leads away while it is chosen');
    // Two agents of one model share a name; where each runs and what it is for tell their checks apart.
    assert.deepEqual(['reviewer', 'twin', 'scout'].map(named), [['gpt-test'], ['gpt-test'], ['gpt-6-luna', 'Off']]);
    assert.deepEqual(['reviewer', 'twin'].map(described), [['Codex · agent', 'reviewer notes'], ['Cursor · agent', 'twin notes']]);
    for (const [id, on, words] of [['reviewer', false, '2 chosen'], ['scout', true, '3 chosen'],
        ['second', false, ALONE], ['quiet', false, ALONE], ['scout', false, ALONE], ['second', true, '1 chosen']]) {
        await page.tick(id, on);
        assert.equal(page.said(), words);
    }
    assert.ok(page.heads().every((id, at) => page.head(id) === heads[at]), 'no row moved or was drawn anew');
    assert.equal(page.handle.unsaved(), true, 'left now, the page is kept as it is');
    // Cancel keeps the stored reviewers and forgets the presses; so does Save when each press was taken back.
    await page.act('cancel');
    assert.deepEqual([page.choosing(), page.heads(), page.handle.unsaved()], [false, ['reviewer', 'quiet', 'second'], false]);
    await page.act('edit');
    assert.deepEqual(page.ticked(), ['reviewer', 'quiet', 'second']);
    await page.tick('helper', true);
    await page.tick('helper', false);
    assert.equal(page.handle.unsaved(), false);
    await page.act('save');
    assert.deepEqual([page.choosing(), page.server.posts.length, page.server.generic.length], [false, 0, 0]);
});

test('Save writes the marks that changed, once, into the list as it stands: nothing another window changed is undone', async (t) => {
    const page = await openReviewers(t, { items: [...POOL(), api('gone', 'vendor/model-z')] });
    const { server } = page;
    await page.act('edit');
    for (const [id, on] of [['reviewer', false], ['helper', true], ['gone', true]]) await page.tick(id, on);
    // Elsewhere: another reviewer, one agent on and one off, words rewritten, one agent gone and one new, another order, the list's switch off.
    server.agent('scout').review_eligible = true;
    delete server.agent('quiet').enabled;
    Object.assign(server.agent('second'), { enabled: false, recommended_use: 'Rewritten elsewhere.' });
    server.roster = { enabled: false, items: [api('fresh', 'vendor/model-a', { review_eligible: true }), server.agent('second'),
        ...server.roster.items.filter((row) => !['second', 'gone'].includes(row.subagent_id))] };
    server.version = 7;
    const items = structuredClone(server.roster.items).map((row) => (row.subagent_id === 'helper' ? { ...row, review_eligible: true } : row));
    delete items.find((row) => row.subagent_id === 'reviewer').review_eligible;
    await page.act('save');
    assert.deepEqual(server.posts.map(({ body }) => body), [{ if_unchanged: { [KEY]: 'roster@7' }, settings: { [KEY]: { enabled: false, items } } }]);
    assert.deepEqual([server.generic.length, page.asked.length, page.answer()], [0, 0, SAVED]);
    assert.deepEqual([page.heads(), page.said()], [['fresh', 'second', 'helper', 'quiet', 'scout'], '3 of 5 enabled for review · 2 are Off, so reviews skip them']);
});

test('an agent taken out stays on top for the rest of the visit, to be put back; a new visit forgets it', async (t) => {
    const page = await openReviewers(t);
    await page.act('edit');
    await page.tick('reviewer', false);
    await page.act('save');
    assert.deepEqual([page.heads(), page.marked()], [['quiet', 'second'], ['quiet', 'second']]);
    await page.act('edit');
    assert.deepEqual([page.heads(), page.ticked()], [['reviewer', 'quiet', 'second', 'helper', 'scout'], ['quiet', 'second']]);
    page.handle.unmount();
    const later = await openReviewers(t, { env: page.env, server: page.server });
    await later.act('edit');
    assert.deepEqual(later.heads(), ['quiet', 'second', 'helper', 'reviewer', 'scout']);
});

test('leaving no reviewer on asks for this very Save: No keeps the choice as it is, Yes sends the same body with the flag', async (t) => {
    const page = await openReviewers(t, { items: POOL().slice(0, 4), answers: [false, true] });
    await page.act('edit');
    await page.tick('reviewer', false);  // what is left is marked and off
    await page.act('save');
    assert.deepEqual([page.asked.map(({ title }) => title), page.server.posts.length, page.marked()], [['Save without reviewers?'], 1, ['reviewer', 'quiet']], 'declined: nothing more is sent');
    assert.deepEqual([page.choosing(), page.ticked(), page.said(), page.answer()], [true, ['quiet'], ALONE, '']);
    await page.act('save');
    const [, again, confirmed] = page.server.posts.map(({ body }) => body);
    assert.deepEqual([page.asked.length, page.server.posts.length, again.allow_empty_review_pool], [2, 3, undefined], 'the next Save is judged and asked about for itself');
    assert.deepEqual(confirmed, { ...again, allow_empty_review_pool: true });
    assert.deepEqual([page.server.agent('quiet'), page.server.agent('reviewer').enabled], [POOL()[2], undefined], 'no on/off changed: one taken out keeps taking tasks');
    assert.deepEqual([page.choosing(), page.heads(), page.said(), page.warns()],
        [false, ['quiet'], '0 of 1 enabled for review · 1 is Off, so the main model reviews alone: one model, no second opinion', true]);
});

test('a Save that does not land keeps the choice over the list as it stands now, says why, and is never sent again by itself', async (t) => {
    const page = await openReviewers(t);
    await page.act('edit');
    await page.tick('second', false);
    await page.tick('helper', true);
    page.server.answers.push(() => {  // changed elsewhere between this Save's own read and its post
        page.server.roster.items.push(api('late', 'vendor/model-c', { review_eligible: true }));
        page.server.version = 4;
        return response({ saved: false, code: 'settings_changed_elsewhere', error: 'The agents list changed elsewhere.' }, 409);
    });
    await page.act('save');
    assert.deepEqual([page.server.posts.length, page.answer()], [1, 'Not saved. Settings changed elsewhere. Your draft is still here.']);
    assert.deepEqual([page.choosing(), page.heads(), page.ticked()],
        [true, ['reviewer', 'quiet', 'second', 'helper', 'scout', 'late'], ['reviewer', 'quiet', 'helper', 'late']], 'what is there now, under what was pressed');
    // The server's own refusal (one agent twice, say) stands in the bar; the next press ends it.
    page.server.answers.push(() => response({ saved: false, error: TWINS }, 400));
    await page.act('save');
    assert.equal(page.container.querySelector('.agents-choice').querySelector('[data-reviewers-result]').textContent, `Not saved. ${TWINS}`);
    await page.tick('scout', true);
    assert.equal(page.answer(), '');
    await page.tick('scout', false);
    // A lost answer: it had landed. The choice stays until a read says so; pressed again it is found made, and nothing is posted.
    page.server.answers.push((body) => { page.server.accept(body); throw new TypeError('connection lost'); });
    await page.act('save');
    assert.deepEqual([page.choosing(), page.answer(), page.server.posts.length], [true, 'Not confirmed yet', 3]);
    await page.act('save');
    assert.deepEqual([page.choosing(), page.server.posts.length, page.heads(), page.answer()], [false, 3, ['helper', 'reviewer', 'quiet', 'late'], '']);
});

// The choice's own Save answers beside it (`answer`), every other write of the list in the list's line (`result`): in the
// bar, another write's Saved would be read as the choice's, which Cancel may still let go.
test('each write of the list answers where it was asked: never one for another, whichever began first', async (t) => {
    const twins = ['one', 'two'].map((id) => api(id, 'vendor/model-a', { review_eligible: true }));
    const page = await openReviewers(t, { items: [...twins, api('third', 'vendor/model-c')] });
    const said = () => [page.answer(), page.result()], filter = (key) => page.container.querySelector(`[data-agents-filter="${key}"]`).fire('click');
    await page.act('edit');
    await page.tick('third', true);
    await keepOne(page);
    assert.deepEqual([said(), page.marked(), page.ticked()], [['', SAVED], ['one'], ['one', 'third']], 'the copy is gone, the press still waits for its Save');
    await page.act('cancel');
    assert.deepEqual([said(), page.marked(), page.server.posts.length], [['', ''], ['one'], 1], 'no Saved stands over what Cancel let go');
    await page.act('edit');
    await page.tick('third', true);
    await page.act('save');
    assert.deepEqual(said(), [SAVED, '']);
    // A switch pressed before the choice is opened, and answered into it. Its start ended what the last choice had said.
    await filter('all');
    let answer;
    page.server.answers.push(async (body) => { await new Promise((resolve) => { answer = resolve; }); return page.server.accept(body); });
    await page.press(page.toggle('third'), false);
    await filter('reviewers');
    assert.deepEqual(said(), ['', '']);
    await page.act('edit');
    await page.tick('one', false);
    answer();
    await settle();
    assert.deepEqual([said(), page.choosing(), page.ticked(), page.server.agent('third').enabled], [['', SAVED], true, ['third'], false]);
    page.server.answers.push(() => response({ saved: false, error: TWINS }, 400));
    await page.act('save');
    assert.deepEqual(said(), [`Not saved. ${TWINS}`, SAVED]);
    await page.tick('one', true);
    assert.deepEqual(said(), ['', SAVED], 'a press ends the answer to the choice alone');
});

test('what the server warns of in a Save that landed is said whole by Edit reviewers, as a warning; the marks stay as chosen', async (t) => {
    const page = await openReviewers(t), warning = 'Every reviewer now reads the packet alone.';
    page.server.answers.push(async (body) => response({ ...await page.server.accept(body).json(), warnings: [warning] }));
    await page.act('edit');
    await page.tick('helper', true);
    await page.act('save');
    const said = page.container.querySelector('[data-reviewers]').querySelector('[data-reviewers-result]');
    assert.deepEqual([said.textContent, said.dataset.tone], [`${SAVED}. ${warning}`, 'warn']);
    assert.deepEqual([page.choosing(), page.result(), page.marked()], [false, '', ['helper', 'reviewer', 'quiet', 'second']]);
});

// Another window takes `quiet` out while this one chooses, and no read gets through after the Save's own. What stands then
// is the list the Save read: the one it wrote, or the one found already so, where nothing is posted or said to be saved.
const madeElsewhere = ({ agent }) => { agent('helper').review_eligible = true; };
for (const [what, elsewhere, automatic, posts, left] of [
    ['that lands', () => {}, false, 1, ['helper', 'reviewer', 'second']],
    ['already made elsewhere in the owner\'s list', madeElsewhere, false, 0, ['helper', 'reviewer', 'second']],
    ['already made in a list that follows Main', madeElsewhere, true, 0, ['helper', 'reviewer', 'second']],
    ['of an agent removed elsewhere', ({ roster }) => { roster.items = roster.items.filter((row) => row.subagent_id !== 'helper'); }, false, 0, ['reviewer', 'second']],
]) {
    test(`a Save ${what} shows the list it read, though no read comes after it`, async (t) => {
        const facts = { source: 'configured', automatic: !automatic };
        const page = await openReviewers(t, { meta: { available_subagents: facts } });
        await page.act('edit');
        const keys = new Map(page.heads().map((id) => [id, page.head(id).dataset.subagentRow]));
        await page.tick('helper', true);
        page.server.roster.items = page.server.roster.items.filter((row) => row.subagent_id !== 'quiet');
        elsewhere(page.server);
        facts.automatic = posts ? true : automatic;  // as the Save's own read finds it; a list it writes is the owner's
        page.server.version += 1;
        scriptReads(page, offlineAfterItsOwn);
        await page.act('save');
        assert.deepEqual([page.server.posts.length, page.marked()], [posts, left]);
        assert.deepEqual([page.choosing(), page.heads(), page.said(), page.answer()],
            [false, left, `${left.length} of ${left.length} enabled for review`, posts ? SAVED : '']);
        assert.equal(Boolean(page.container.querySelector('[data-agents-automatic]')), automatic);
        assert.deepEqual(left.map((id) => page.head(id).dataset.subagentRow), left.map((id) => keys.get(id)), 'each agent under its own key');
    });
}

test('while a Save is on its way its choice is held, however often it is drawn; refused, the bar and the keyboard come back', async (t) => {
    const page = await openReviewers(t);
    await page.act('edit');
    await page.tick('helper', true);
    let answer;
    page.server.answers.push(async () => { await new Promise((resolve) => { answer = resolve; }); return response({ saved: false, error: TWINS }, 400); });
    const held = () => [page.button('save').disabled, page.button('save').getAttribute('aria-busy'), page.button('cancel').disabled,
        ...new Set(page.heads().map((id) => page.check(id).disabled))];
    page.button('save').focus();
    const saving = page.button('save').fire('click');
    await settle();
    assert.deepEqual([held(), page.server.posts.length], [[true, 'true', true, true], 1]);
    // A read that lands meanwhile draws the bar and the rows anew: they are drawn held, and no press of them counts.
    const pressed = page.button('save');
    page.server.roster.items.push(api('late', 'vendor/model-c'));
    page.server.version += 1;
    await page.shown();
    globalThis.document.activeElement = globalThis.document.body;  // the browser's: the focused Save was taken out
    assert.notEqual(page.button('save'), pressed);
    assert.deepEqual(held(), [true, 'true', true, true]);
    for (const name of ['save', 'cancel']) void page.button(name).fire('click');
    await page.tick('second', false);
    assert.deepEqual([page.choosing(), page.ticked(), page.said(), page.server.posts.length], [true, ['reviewer', 'quiet', 'second', 'helper'], '4 chosen', 1]);
    answer();
    await saving;
    assert.deepEqual([page.choosing(), page.answer(), held()], [true, `Not saved. ${TWINS}`, [false, null, false, false]]);
    assert.equal(globalThis.document.activeElement, page.button('save'));
    await page.act('save');
    assert.deepEqual([page.choosing(), page.server.posts.length, page.marked()], [false, 2, ['helper', 'reviewer', 'quiet', 'second']]);
    await page.act('edit');
    assert.deepEqual(held(), [false, null, false, false], 'the next choice starts free');
});

// The shell puts a level with a choice aside while its Save is out (section_levels.js close): it leaves the document, and no
// read reaches it. The answer settles it where it is, and the shell is asked to let it go once it holds nothing.
for (const refused of [true, false]) {
    test(`a Save ${refused ? 'refused' : 'that lands'} while its level is put aside settles it there`, async (t) => {
        const released = [];
        const page = await openReviewers(t, { ctx: { releaseAside: (path) => released.push([path, page.handle.unsaved()]) } });
        await page.act('edit');
        await page.tick('helper', true);
        let answer;
        page.server.answers.push(async (body) => {
            await new Promise((resolve) => { answer = resolve; });
            return refused ? response({ saved: false, error: TWINS }, 400) : page.server.accept(body);
        });
        const saving = page.button('save').fire('click');
        await settle();
        assert.deepEqual([page.server.posts.length, page.handle.unsaved()], [1, true], 'a Save on its way keeps its level');
        const online = scriptReads(page, offline);
        page.container.remove();
        answer();
        await saving;
        assert.deepEqual(released, [['agents', refused]]);
        assert.deepEqual([page.choosing(), page.answer()], refused ? [true, `Not saved. ${TWINS}`] : [false, SAVED]);
        if (refused) {  // back in view it stands as it settled, and its next Save goes like any other
            page.env.mount.appendChild(page.container);
            online();
            await page.shown();
            assert.deepEqual([page.ticked(), page.button('save').disabled, page.button('cancel').disabled, page.check('helper').disabled],
                [['reviewer', 'quiet', 'second', 'helper'], false, false, false]);
            await page.act('save');
        }
        assert.deepEqual([page.choosing(), page.heads(), page.marked(), page.server.posts.length],
            [false, ['helper', 'reviewer', 'quiet', 'second'], ['helper', 'reviewer', 'quiet', 'second'], refused ? 2 : 1]);
    });
}

test('a read that was out before a Save and answers after it never stands over what was saved', async (t) => {
    const page = await openReviewers(t);
    await page.act('edit');
    await page.tick('reviewer', false);
    const held = [];
    let reads = 0;
    scriptReads(page, async (_doc, nth) => { reads = nth; if (nth !== 2) await new Promise((resolve) => { held.push(resolve); }); });
    await page.shown();  // the page's read, out before the Save's own (the second) and still unanswered
    const saving = page.button('save').fire('click');
    await settle();
    assert.deepEqual([page.marked(), page.choosing(), page.heads(), reads], [['quiet', 'second'], false, ['quiet', 'second'], 2], 'what was saved is drawn at once');
    held.shift()();
    await settle();
    assert.deepEqual([page.heads(), reads], [['quiet', 'second'], 3], 'the older list is not drawn: the page reads again');
    held.shift()();
    await saving;
    assert.deepEqual([page.choosing(), page.heads(), page.answer()], [false, ['quiet', 'second'], SAVED]);
});

// A Save is over with its answer, not with the read after it: what that read finds open by then is another choice.
for (const saving of [false, true]) {
    test(`the read after a Save, answering ${saving ? 'while the next Save is out' : 'into the next choice'}, leaves that one as it is`, async (t) => {
        const page = await openReviewers(t), late = [];
        const now = () => [page.choosing(), page.button('save').disabled, page.button('cancel').disabled, ...new Set(page.heads().map((id) => page.check(id).disabled)),
            page.answer(), page.ticked().join(), globalThis.document.activeElement === page.button('save')];
        scriptReads(page, (_doc, nth) => (nth % 2 ? null : new Promise((resolve) => { late.push(resolve); })));  // a Save's own read answers, the page's after it waits
        await page.act('edit');
        await page.tick('helper', true);
        void page.button('save').fire('click');
        await settle();
        assert.deepEqual([page.choosing(), page.answer(), late.length], [false, SAVED, 1]);
        await page.act('edit');
        await page.tick('scout', true);
        page.button('save').focus();
        let answer = () => {};
        if (saving) {
            page.server.answers.push(async (body) => { await new Promise((resolve) => { answer = resolve; }); return page.server.accept(body); });
            void page.button('save').fire('click');
            await settle();
        }
        const before = now();
        assert.deepEqual(before, [true, saving, saving, saving, '', 'helper,reviewer,quiet,second,scout', true]);
        late.shift()();
        await settle();
        assert.deepEqual(now(), before);
        if (!saving) void page.button('save').fire('click');
        answer();
        await settle();
        assert.deepEqual([page.choosing(), page.answer(), page.marked(), page.server.posts.length], [false, SAVED, ['helper', 'reviewer', 'quiet', 'scout', 'second'], 2]);
    });
}

test('what a read says of the pool counts for the list it was asked about: overtaken by a newer list or a newer answer it is dropped, and not asked for again', async (t) => {
    const page = await openReviewers(t), asked = [];
    const note = () => { const node = page.container.querySelector('[data-review-pool-note]'); return node.hidden ? '' : node.textContent.split(': ').at(-1); };
    page.env.routes.set('/api/review-pool', () => new Promise((resolve) => { asked.push(async (fact) => { resolve(response({ pool: [], row_costs: {}, config_error: fact })); await settle(); }); }));
    await page.shown();
    await page.shown();
    await asked[1]('newer');
    await asked[0]('older');
    assert.equal(note(), 'newer');
    await page.shown();
    await page.act('edit');
    await page.tick('helper', true);
    scriptReads(page, offlineAfterItsOwn);
    await page.act('save');
    await asked[2]('of the list before the Save');
    assert.deepEqual([page.marked(), note(), asked.length], [['helper', 'reviewer', 'quiet', 'second'], '', 3]);
});

test('a discovery tick patches what is chosen from in place; a list read with another agent is drawn anew under the same choice', async (t) => {
    const items = [api('a', 'vendor/model-a', { review_eligible: true }), api('b', 'vendor/model-b'), api('c', 'vendor/model-c')];
    modelCatalog.adopt({ read_state: 'ok', errors: [], items: [] });
    t.after(() => modelCatalog.adopt({ read_state: 'ok', errors: [], items: [], model_sources: [] }));
    const page = await openReviewers(t, { items, meta: { connections: [{ id: 'openrouter', configured: true }] }, catalog: () => response({}, 503) });
    await page.act('edit');
    await page.tick('a', false);
    await page.tick('b', true);
    const drawn = () => [...page.heads().flatMap((id) => [page.head(id), page.check(id)]), page.button('save'), page.button('cancel'), page.line()];
    const before = drawn();
    page.check('b').focus();
    modelCatalog.adopt({ read_state: 'ok', errors: [], items: [{ value: 'vendor/model-b', price: { input: 3, output: 15 } }] });
    await settle();
    assert.equal(page.head('b').querySelector('[data-subagent-rate]').textContent, '$3 in / $15 out per 1M tokens', 'the read is there');
    assert.ok(drawn().every((node, at) => node === before[at]), 'every row, check and button stays');
    assert.equal(globalThis.document.activeElement, page.check('b'));
    for (const [id, control] of [['new', () => page.button('save')], ['newer', () => page.check('b')]]) {
        control().focus();
        page.server.roster.items.push(api(id, `vendor/${id}`));
        page.server.version += 1;
        await page.shown();
        assert.equal(globalThis.document.activeElement, control(), 'the caret is on the control drawn in its place');
    }
    assert.deepEqual([page.heads(), page.ticked(), page.said()], [['a', 'b', 'c', 'new', 'newer'], ['b'], '1 chosen']);
    await page.act('save');
    assert.deepEqual(page.marked(), ['b']);
});

test('the keyboard goes on where the press was: into the bar, then back to Edit reviewers; a press that held no focus moves none', async (t) => {
    const page = await openReviewers(t);
    const at = () => globalThis.document.activeElement;
    page.button('edit').focus();
    await page.act('edit');
    assert.equal(at(), page.button('cancel'));
    await page.act('cancel');
    assert.equal(at(), page.button('edit'));
    await page.act('edit');
    await page.tick('helper', true);
    page.button('save').focus();
    await page.act('save');
    assert.equal(at(), page.button('edit'), 'after a Save too');
    globalThis.document.activeElement = globalThis.document.body;
    await page.act('edit');
    await page.act('cancel');
    assert.equal(at(), globalThis.document.body, 'WebKit focuses no pressed button: nothing is stolen');
});

test('opening the choice brings its first agent out from under the bar, once; a press there moves nothing, nor does it take the focus', async (t) => {
    const page = await openReviewers(t), shown = [];
    NodeStub.prototype.scrollIntoView = function scrollIntoView(options) { shown.push([this.dataset.entryId ?? this.className, options]); };
    t.after(() => { delete NodeStub.prototype.scrollIntoView; });
    const before = globalThis.document.activeElement;
    await page.act('edit');
    assert.deepEqual(shown.splice(0), [['reviewer', { block: 'nearest' }]]);
    for (const [id, on] of [['reviewer', false], ['scout', true]]) await page.tick(id, on);
    assert.deepEqual([shown, globalThis.document.activeElement], [[], before]);
    await page.act('cancel');
    assert.deepEqual(shown, [['agents-reviewers', { block: 'nearest' }]], 'at rest it is the reviewers\' line that is shown');
});

test('with nobody marked Reviewers stays, at 0, and the first one is chosen there; an empty list has nobody to choose', async (t) => {
    const page = await openReviewers(t, { items: [api('helper', 'vendor/model-a'), api('scout', 'openai::gpt-6-luna', { enabled: false })], view: '' });
    const chip = page.container.querySelector('[data-agents-filter="reviewers"]');
    const alone = () => page.container.querySelector('[data-review-pool-empty]');
    assert.deepEqual([chipSays(chip), alone().hidden], [['Reviewers', '0'], false], 'the whole list says under its rows that the main model reviews alone');
    await chip.fire('click');
    assert.deepEqual([page.heads(), page.said(), page.warns()], [[], 'No agent reviews now, so the main model reviews alone: one model, no second opinion', true]);
    assert.deepEqual([alone().hidden, page.container.querySelector('.available-subagents-empty')], [true, null], 'said once');
    await page.act('edit');
    assert.deepEqual([page.heads(), page.said(), page.container.querySelector('.agents-choice-rest')],
        [['helper', 'scout'], ALONE, null], 'one group needs no name');
    await page.tick('helper', true);
    await page.act('save');
    assert.deepEqual([page.marked(), page.heads(), page.said(), page.warns()], [['helper'], ['helper'], '1 of 1 enabled for review', false]);
    page.handle.unmount();
    const none = await openReviewers(t, { items: [] });
    assert.deepEqual([none.line(), none.button('edit')], [null, null]);
    assert.match(none.container.querySelector('.available-subagents-empty').textContent, /^No agents yet/);
    await none.container.querySelector('[data-agents-filter="all"]').fire('click');
    assert.equal(none.container.querySelector('[data-agents-filter="reviewers"]'), null);
});

test('the list\'s own switch and the choice are two facts: each is written by itself, keeps the other and shows what it left', async (t) => {
    const page = await openReviewers(t);
    const stays = () => page.container.querySelector('[data-review-pool-stays]');
    await page.act('edit');
    await page.tick('helper', true);
    await page.press(listSwitch(page), false);
    assert.deepEqual([page.server.roster.enabled, page.marked()], [false, ['reviewer', 'quiet', 'second']]);
    assert.deepEqual([page.choosing(), page.ticked(), stays().hidden], [true, ['reviewer', 'quiet', 'second', 'helper'], false]);
    page.server.roster.enabled = true;  // meanwhile another window turns subagents on again
    page.server.version += 1;
    scriptReads(page, offlineAfterItsOwn);
    await page.act('save');
    assert.deepEqual([page.server.roster.enabled, page.marked()], [true, ['helper', 'reviewer', 'quiet', 'second']]);
    assert.deepEqual([page.choosing(), listSwitch(page).checked, stays().hidden], [false, true, true]);
});

test('with subagents off the list says that marked agents still review only where one of them does', async (t) => {
    const [helper, on, off] = POOL();
    for (const [what, items, saved, shown] of [['one is on', [helper, on, off], true, true], ['each is Off', [helper, off], true, false], ['nothing is saved yet', [helper, on, off], false, false]]) {
        const page = await openReviewers(t, { items, saved });
        page.server.roster.enabled = false;
        page.server.version += 1;
        await page.shown();
        assert.deepEqual([listSwitch(page).checked, !page.container.querySelector('[data-review-pool-stays]').hidden, page.marked().length], [false, shown, items.length - 1], what);
        page.handle.unmount();
    }
});

// The Save's own read decides what is written. One cut short, malformed or without the list's token, or a list its parser
// refuses, is nothing to write into: nothing is sent, no row of another window's is lost, and the choice stays.
const PREVIEW = '/api/onboarding/subagents/preview';
const respelled = (change) => (doc) => { const roster = JSON.parse(doc[KEY]); doc[KEY] = JSON.stringify(change(roster) ?? roster); };
for (const [what, saved, spoil] of [
    ['without the list', true, (doc) => { delete doc[KEY]; }],
    ['with the list cut short', true, (doc) => { doc[KEY] = doc[KEY].slice(0, 30); }],
    ['without its tokens', true, (doc) => { delete doc._meta; }],
    ['of a list never saved, without its token', false, (doc) => { delete doc._meta.tokens[KEY]; }],
    ['with a bare list of rows', true, respelled((roster) => roster.items)],
    ['with a row that has no id', true, respelled((roster) => { roster.items.splice(1, 0, { recommended_use: 'By hand.', route: { kind: 'api_model', target_id: 'vendor/model-x' } }); })],
    ['with a row that has no model', true, respelled((roster) => { roster.items.push(api('broken', '')); })],
]) {
    test(`a whole-list write whose own read comes back ${what} sends nothing, and what was pressed stays`, async (t) => {
        const page = await openReviewers(t, { saved });
        await page.act('edit');
        await page.tick('helper', true);
        page.server.roster.items.push(api('added', 'vendor/model-d'));  // another window's row, or one more suggestion
        if (saved) page.server.version += 1;
        const once = () => scriptReads(page, (doc, nth) => { if (nth === 1) spoil(doc); });
        let whole = once();
        await page.act('save');
        assert.deepEqual([page.server.posts.length, page.server.generic.length, page.answer()], [0, 0, 'Not saved. This list could not be read.']);
        assert.deepEqual([page.choosing(), page.ticked()], [true, ['reviewer', 'quiet', 'second', 'helper']]);
        whole();
        whole = once();
        await page.press(listSwitch(page), false);
        assert.deepEqual([page.server.posts.length, listSwitch(page).checked], [0, true], 'the list\'s own switch says what is stored');
        whole();
        await page.act('save');
        assert.deepEqual(page.server.posts.map(({ body }) => body.settings[KEY].items.map((row) => [row.subagent_id, row.review_eligible === true])),
            [[...POOL().map((row) => [row.subagent_id, row.subagent_id === 'helper' || row.review_eligible === true]), ...(saved ? [['added', false]] : [])]],
            'read whole, one write of the marks; the offer being chosen from is not swapped for a newer one');
    });
}

test('an agent is found by its id as the server reads it and keeps it as written: for its mark, its switch and Keep one per model', async (t) => {
    const padded = api(' padded ', 'vendor/model-p', { recommended_use: 'As the environment spells it.', delivery: 'packet' });
    const twin = api('twin', 'vendor/model-p', { delivery: 'packet', review_eligible: true }), others = [...POOL(), twin];
    const page = await openReviewers(t, { items: [...others, padded] });
    const written = () => page.server.posts.at(-1).body.settings[KEY].items;
    await page.act('edit');
    assert.equal(page.heads().at(-1), 'padded');
    await page.tick('padded', true);
    await page.act('save');
    assert.deepEqual([page.choosing(), page.heads().at(-1), written()], [false, 'padded', [...others, { ...padded, review_eligible: true }]]);
    await page.container.querySelector('[data-agents-filter="all"]').fire('click');
    await page.press(page.toggle('padded'), false);
    assert.deepEqual([isOn(page.toggle('padded')), written()], [false, [...others, { ...padded, review_eligible: true, enabled: false }]]);
    await page.press(page.toggle('padded'), true);
    await keepOne(page);
    assert.deepEqual([page.asked.at(-1).title, written()], ['Remove 1 copy?', others]);
});

test('a list only suggested says that nobody reviews yet; its first Save, pressed or not, makes it the owner\'s for good', async (t) => {
    const page = await openReviewers(t, { saved: false });
    assert.deepEqual([page.heads(), page.said(), page.warns()],
        [['reviewer', 'quiet', 'second'], '3 suggested, not saved yet: until then the main model reviews alone', true], 'not what the suggestion would do');
    const suggested = response({ available_subagents: { enabled: true, items: [api('other', 'vendor/model-z', { review_eligible: true })] }, source: 'undecided' });
    const asked = [], arrive = async () => { asked.splice(0).forEach((answer) => answer()); await settle(); };
    page.env.routes.set(PREVIEW, () => new Promise((resolve) => { asked.push(() => resolve(suggested)); }));
    await page.shown();
    await page.act('edit');
    assert.ok(asked.length, 'a suggestion is on its way');
    await arrive();
    assert.deepEqual([page.ticked(), page.said()], [['reviewer', 'quiet', 'second'], '3 chosen'], 'one that arrives while another is chosen from does not replace it');
    await page.act('cancel');
    await page.shown();
    await page.act('edit');
    scriptReads(page, offlineAfterItsOwn);
    await page.act('save');
    const facts = (row) => [row.subagent_id, row.review_eligible, row.enabled];
    assert.deepEqual(page.server.posts.map(({ body }) => body.settings[KEY].items.map(facts)), [POOL().map(facts)], 'nothing pressed, and still one write: the list as it was suggested');
    await arrive();
    assert.deepEqual([page.choosing(), page.heads(), page.said(), page.warns()],
        [false, ['reviewer', 'quiet', 'second'], '2 of 3 enabled for review · 1 is Off, so reviews skip it', false], 'no late suggestion stands over what was saved');
    assert.equal(page.container.querySelector('[data-agents-automatic]'), null);
    await page.act('edit');
    await page.act('save');
    assert.equal(page.server.posts.length, 1, 'a saved list with nothing pressed has nothing to write');
    page.handle.unmount();
    // A list the server runs unsaved (its rows follow Main, or an environment names them) is no suggestion: it reviews now.
    const running = await openReviewers(t, { meta: { available_subagents: { source: 'configured', candidate: null, automatic: true } } });
    assert.ok(running.container.querySelector('[data-agents-automatic]'));
    assert.deepEqual([running.said(), running.warns()], ['2 of 3 enabled for review · 1 is Off, so reviews skip it', false]);
});

// A plain read suggests API agents alone; the subscription agent came with the preview, so a read after a failed first Save
// does not name it. The offer that was chosen from stays, the agent and its check with it, and the same body goes again.
for (const declined of [false, true]) {
    test(`a first Save ${declined ? 'declined for an empty pool' : 'the server refused'} keeps the offer it was chosen from, subscription agents included`, async (t) => {
        const items = declined ? [api('local', 'openai::gpt-test')] : [];
        const offer = { enabled: true, items: [...items, session('subscription', 'codex=gpt-test', { review_eligible: declined })] };
        const page = await openReviewers(t, { saved: false, items, answers: [false, true] });
        let previews = 0;
        page.env.routes.set(PREVIEW, () => { previews += 1; return response({ available_subagents: offer }); });
        await page.shown();
        await page.act('edit');
        await page.tick('subscription', !declined);
        const chosen = [page.heads(), page.ticked(), page.said()], before = previews;
        if (!declined) page.server.answers.push(() => response({ saved: false, error: 'The settings store is busy.' }, 503));
        await page.act('save');
        assert.deepEqual([page.server.saved, page.server.posts.length, page.asked.length], [false, 1, Number(declined)]);
        await page.shown();
        assert.deepEqual([page.choosing(), page.heads(), page.ticked(), page.said()], [true, ...chosen]);
        assert.deepEqual([page.handle.unsaved(), page.button('save').disabled, previews], [true, false, before], 'nor is another suggestion asked for');
        await page.act('save');
        const [first, again, confirmed] = page.server.posts.map(({ body }) => body);
        assert.deepEqual([again, confirmed], [first, declined ? { ...first, allow_empty_review_pool: true } : undefined]);
        assert.deepEqual([page.server.saved, page.choosing(), page.server.roster.items.map((row) => row.subagent_id), page.marked()],
            [true, false, offer.items.map((row) => row.subagent_id), declined ? [] : ['subscription']]);
    });
}

test('a list saved elsewhere takes the place of the offer being chosen from; only the presses that still change it are saved', async (t) => {
    const page = await openReviewers(t, { saved: false });
    await page.act('edit');
    await page.tick('helper', true);
    await page.tick('reviewer', false);
    const other = { enabled: false, items: [api('other', 'vendor/model-o', { review_eligible: true }), api('helper', 'vendor/model-a')] };
    Object.assign(page.server, { roster: other, saved: true, version: 1 });
    await page.shown();
    assert.deepEqual([page.heads(), page.ticked()], [['other', 'helper'], ['other', 'helper']]);
    await page.act('save');
    assert.deepEqual(page.server.posts.map(({ body }) => body), [{ if_unchanged: { [KEY]: 'roster@1' },
        settings: { [KEY]: { ...other, items: [other.items[0], { ...other.items[1], review_eligible: true }] } } }]);
});

test('an accepted switch shows its answer before the reread, never over a later press', async (t) => {
    const page = await open(t);
    let releaseRead, releaseWrite;
    scriptReads(page, (_doc, nth) => nth === 2 && new Promise((resolve) => { releaseRead = resolve; }));
    await page.press(page.toggle('scout'), false);
    assert.equal(typeof releaseRead, 'function');
    assert.equal(Boolean(page.toggle('scout').disabled), false);
    assert.equal(page.result(), SAVED);

    page.server.answers.push(async (body) => {
        await new Promise((resolve) => { releaseWrite = resolve; });
        return page.server.accept(body);
    });
    await page.press(page.toggle('scout'), true);
    assert.equal(page.server.posts.length, 2);
    releaseRead();
    await settle();
    assert.equal(page.result(), '');
    releaseWrite();
    await settle();
    assert.deepEqual([isOn(page.toggle('scout')), page.result()], [true, SAVED]);
});

// Two presses in a row: the one line is the later press's, and a switch stands as it was pressed until its own answer.
for (const refused of [false, true]) {
    test(`an earlier switch ${refused ? 'the server refused' : 'the owner declined'} says nothing over a later one, however late its reread comes`, async (t) => {
        const page = await open(t, 'agents', { answers: [false] });
        let release;
        scriptReads(page, (_doc, nth) => nth === 2 && new Promise((resolve) => { release = resolve; }));
        if (refused) page.server.answers.push(() => response({ saved: false, error: TWINS }, 400));
        await page.press(page.toggle('reviewer'), false);
        await page.press(page.toggle('scout'), false);
        assert.equal(page.result(), SAVED);
        release();
        await settle();
        assert.deepEqual([page.result(), isOn(page.toggle('reviewer')), isOn(page.toggle('scout')), page.server.posts.length],
            [SAVED, true, false, 2]);
    });
}

// The next `count` writes stay out until the test lets each be accepted, in turn.
function holdWrites(page, count) {
    const out = [];
    for (let i = 0; i < count; i += 1) {
        page.server.answers.push(async (body) => { await new Promise((resolve) => { out.push(resolve); }); return page.server.accept(body); });
    }
    return async () => { out.shift()(); await settle(); };
}

for (const [path, id, name, on] of [['agents', 'recheck', 'enabled', false], ['agents/scout', 'scout', 'review_eligible', true]]) {
    test(`${path}: a switch pressed while another write is out stays pressed and busy through that one's redraw`, async (t) => {
        const page = await open(t, path), accept = holdWrites(page, 2);
        const first = () => page.head('scout').querySelector('[data-subagent-field="enabled"]');
        const second = () => page.head(id).querySelector(`[data-subagent-field="${name}"]`);
        const pressed = second(), facts = (box) => [isOn(box), box.disabled, box.getAttribute('aria-busy')];
        await page.press(first(), false);
        await page.press(pressed, on);
        await accept();
        assert.ok(second() !== pressed, 'the first answer drew it anew');
        assert.deepEqual([facts(second()), facts(first()), page.result()], [[on, true, 'true'], [false, false, null], '']);
        await accept();
        assert.deepEqual([facts(second()), page.result()], [[on, false, null], SAVED]);
        assert.deepEqual([page.server.agent('scout').enabled, page.server.agent(id)[name]], [false, on]);
    });
}

test('the list\'s own switch pressed behind an agent\'s stays pressed and busy until its own answer; each is told in its own line', async (t) => {
    const page = await open(t), own = listSwitch(page), accept = holdWrites(page, 2);
    await page.press(page.toggle('scout'), false);
    own.checked = false;
    const saving = own.fire('change', { target: own });  // its handler waits for its write
    await settle();
    await accept();
    assert.deepEqual([own.checked, own.disabled, page.result()], [false, true, SAVED]);
    await accept();
    await saving;
    assert.deepEqual([own.checked, own.disabled, page.server.roster.enabled, page.result()], [false, false, false, SAVED]);
});

// A switch as it is seen and as it is read aloud, then whether it is held.
const sides = (page, id) => { const box = page.toggle(id); return [isOn(box), box.getAttribute('aria-checked'), box.disabled, box.getAttribute('aria-busy')]; };

// No read comes after the press's own answer. Turned down, it goes back to what is stored, drawn anew meanwhile or not;
// one whose answer was lost stays as it was pressed.
test('a switch turned down alone goes back to what is stored, though the read after it fails', async (t) => {
    const page = await open(t, 'agents', { answers: [false] });
    scriptReads(page, offlineAfterItsOwn);
    await page.press(page.toggle('reviewer'), false);
    assert.deepEqual([sides(page, 'reviewer'), page.result()], [[true, 'true', false, null], '']);
});
for (const [what, answer, on, said] of [
    ['the owner declined', null, true, ''],
    ['the server refused', () => response({ saved: false, error: TWINS }, 400), true, `Not saved. ${TWINS}`],
    ['whose answer was lost', offline, false, 'Not confirmed yet'],
]) {
    test(`a queued switch ${what} stands ${on ? 'as it is stored' : 'as it was pressed'}, though the read after it fails`, async (t) => {
        const items = ROSTER();
        items[1].review_eligible = true;
        const page = await open(t, 'agents', { items, answers: [false] }), next = holdWrites(page, 2);
        scriptReads(page, (_doc, nth) => nth === 4 && offline());
        await page.press(page.toggle('reviewer'), false);
        await page.press(page.toggle('recheck'), false);
        const pressed = sides(page, 'recheck');
        await next();  // the first one's answer draws the list anew
        assert.deepEqual([pressed, sides(page, 'recheck')], [[false, 'false', true, 'true'], [false, 'false', true, 'true']]);
        if (answer) page.server.accept = answer;
        await next();
        assert.deepEqual([sides(page, 'reviewer'), sides(page, 'recheck'), page.result()],
            [[false, 'false', false, null], [on, String(on), false, null], said]);
    });
}

test('a plain row\'s switch writes that one entry at once through the checker\'s endpoint, with the read\'s token', async (t) => {
    const page = await open(t);
    await page.press(page.toggle('scout'), false);
    assert.equal(page.server.posts.length, 1);
    const { body, headers } = page.server.posts[0];
    assert.deepEqual(Object.keys(body.settings), [KEY]);
    assert.deepEqual(body.if_unchanged, { [KEY]: 'roster@0' });
    assert.equal(headers['X-Ouroboros-Surface'], APP_SETTINGS_ORIGIN['X-Ouroboros-Surface']);
    assert.deepEqual(body.settings[KEY].items, [...ROSTER().slice(0, 2), { ...ROSTER()[2], enabled: false }], 'only its entry changed');
    assert.equal(page.server.generic.length, 0, 'never the generic save: outside Cyber Pro it refuses a change of the checker');
    assert.equal(isOn(page.toggle('scout')), false);
    assert.equal(page.result(), 'Saved · applies to new tasks');
    assert.equal(page.asked.length, 0);
    // On again: the stored entry loses the flag it only carries while off.
    await page.press(page.toggle('scout'), true);
    assert.equal(page.server.posts[1].body.settings[KEY].items[2].enabled, true);
    assert.equal(isOn(page.toggle('scout')), true);
});

// Another window did it already: what is sent moves nothing, and the server's receipt is empty. The list stands as it
// was sent, the owner's from then on, though no read comes after the write's own.
for (const [what, elsewhere, press] of [
    ['an agent\'s switch', ({ agent }) => { agent('scout').enabled = false; }, (page) => page.press(page.toggle('scout'), false)],
    ['the list\'s own switch', ({ roster }) => { roster.enabled = false; }, (page) => page.press(listSwitch(page), false)],
    ['Keep one per model', ({ roster }) => { roster.items.pop(); }, keepOne],
]) {
    test(`${what} pressed to what another window already saved keeps the list in view, with nothing to say`, async (t) => {
        const page = await open(t, 'agents', { items: [...ROSTER(), api('one', 'vendor/model-a', { review_eligible: true }), api('two', 'vendor/model-a', { review_eligible: true })],
            meta: { available_subagents: { source: 'configured', automatic: true } } });
        elsewhere(page.server);
        page.server.version += 1;
        scriptReads(page, offlineAfterItsOwn);
        await press(page);
        const { items, enabled } = page.server.roster;
        assert.deepEqual([page.server.posts.length, page.server.token(), page.result()], [1, 'roster@1', '']);
        assert.deepEqual([page.heads(), listSwitch(page).checked, listSwitch(page).disabled], [items.map((row) => row.subagent_id), enabled, false]);
        assert.deepEqual(items.map((row) => isOn(page.toggle(row.subagent_id))), items.map((row) => row.enabled !== false));
        assert.equal(page.container.querySelector('[data-agents-automatic]'), null);
    });
}

test('a row with the re-check mark and the roster\'s own switch take the same owner transaction', async (t) => {
    const page = await open(t);
    await page.press(page.toggle('recheck'), false);
    assert.equal(page.server.posts.length, 1);
    assert.equal(page.server.generic.length, 0);
    assert.deepEqual(page.server.agent('recheck'), { ...ROSTER()[1], enabled: false }, 'the mark stays with its row');
    const delegation = page.container.querySelector(`[data-setting-row="${KEY}"]`).querySelector('[data-setting-control]');
    await page.press(delegation, false);
    assert.equal(page.server.posts.length, 2);
    assert.equal(page.server.roster.enabled, false);
    assert.equal(page.server.roster.items.length, 3, 'the roster\'s own switch changes no entry');
    assert.equal(page.server.generic.length, 0);
    assert.equal(isOn(delegation), false);
    assert.equal(page.container.querySelector(`[data-setting-row="${KEY}"]`).querySelector('[data-setting-result]').textContent,
        'Saved · applies to new tasks');
    assert.equal(page.container.querySelector('[data-review-pool-stays]').textContent, 'Subagents are off; agents marked Reviewer still review.');
});

test('the agent page owns the second-check binding and releases it when left', async (t) => {
    const page = await open(t, 'agents/recheck');
    const mark = page.container.querySelector('[data-recheck-mark="recheck"]');
    assert.ok(mark, 'the saved second-check switch participates in the shared binding');
    assert.equal(recheckSaved(), 'recheck');
    mark.checked = false;
    // The fixture dispatches capture and target separately, as the browser does in that order.
    await page.container.fire('change', { target: mark });
    assert.equal(recheckDraft(), '', 'the page itself binds the shared one-mark rule');
    await page.press(mark, false);
    assert.equal(page.server.agent('recheck').rechecks_flags, false);
    assert.equal(recheckSaved(), '', 'the completed read resets the mark from the stored roster');
    assert.equal(recheckDraft(), null);
    page.handle.unmount();
    mark.checked = true;
    await page.container.fire('change', { target: mark });
    assert.equal(recheckDraft(), null, 'a detached page cannot change the shared mark');
});

test('a toggle on a roster that already holds a twin pair is sent, and the server\'s answer is shown as it is', async (t) => {
    const items = [...ROSTER(), api('scout-twin', 'openai::gpt-6-luna')];
    const page = await open(t, 'agents', { items });
    // The server judges twins only when THIS save changes the roster: here it refuses for a pair the press never touched.
    page.server.answers.push(() => response({ saved: false, error: TWINS }, 400));
    await page.press(page.toggle('reviewer'), false);
    assert.equal(page.server.posts.length, 1, 'sent once, never retried');
    assert.equal(page.result(), `Not saved. ${TWINS}`);
    assert.equal(isOn(page.toggle('reviewer')), true, 'the switch shows what is stored');
    assert.equal(page.asked.length, 0);
    // Accepted, it is saved like any other.
    await page.press(page.toggle('scout'), false);
    assert.equal(page.server.agent('scout').enabled, false);
    assert.equal(page.result(), 'Saved · applies to new tasks');
});

test('switching the last reviewer off asks, then sends the SAME body again with the flag', async (t) => {
    const page = await open(t);
    await page.press(page.toggle('reviewer'), false);
    assert.equal(page.asked.length, 1);
    assert.equal(page.asked[0].body, 'No agent marked Reviewer would be on, so the main model reviews alone: one model, no second opinion.');
    assert.equal(page.asked[0].title, 'Save without reviewers?');
    assert.equal(page.server.posts.length, 2);
    assert.deepEqual(page.server.posts[1].body, { ...page.server.posts[0].body, allow_empty_review_pool: true });
    assert.equal(page.server.agent('reviewer').enabled, false);
    assert.equal(isOn(page.toggle('reviewer')), false);

    // No reviewer is on now: the next changed roster is judged again and asks for ITSELF; a No writes nothing more.
    const declined = await open(t, 'agents', { env: page.env, server: page.server, answers: [false] });
    await declined.press(declined.toggle('scout'), false);
    assert.equal(declined.asked.length, 1);
    assert.equal(page.server.posts.length, 3, 'the refused body, and no second one');
    assert.equal(page.server.posts[2].body.allow_empty_review_pool, undefined, 'a confirmation is never carried to another roster');
    assert.equal(page.server.agent('scout').enabled, undefined);
    assert.equal(isOn(declined.toggle('scout')), true, 'the switch returns to what is stored');
    assert.equal(declined.result(), '');
});

test('a roster that was never saved is written whole on the first press', async (t) => {
    const page = await open(t, 'agents', { saved: false });
    assert.deepEqual(page.heads(), ['reviewer', 'recheck', 'scout'], 'the list shows the candidate the server proposes');
    await page.press(page.toggle('scout'), false);
    assert.equal(page.server.posts.length, 1);
    // The list as shown, in its canonical spelling (a session's access is written out), with the one entry changed.
    assert.deepEqual(page.server.posts[0].body.settings[KEY], { enabled: true,
        items: [{ ...ROSTER()[0], access: 'full' }, ROSTER()[1], { ...ROSTER()[2], enabled: false }] });
    assert.deepEqual(page.server.posts[0].body.if_unchanged, { [KEY]: 'roster@0' }, 'guarded by the token of the unsaved value');
    assert.equal(page.server.saved, true);
    assert.deepEqual(page.heads().map((id) => isOn(page.toggle(id))), [true, true, false]);
});

test('a list that changed elsewhere is refused, repainted, and nothing is retried', async (t) => {
    const page = await open(t);
    // Another device removes an agent and switches one off between this page's read and the write's own read...
    page.server.answers.push((body) => {
        Object.assign(page.server, { roster: { enabled: true, items: [{ ...ROSTER()[0] }, { ...ROSTER()[2], enabled: false }] }, version: 7 });
        return response({ saved: false, code: 'settings_changed_elsewhere', error: 'The agents list changed elsewhere.', sent: body.if_unchanged }, 409);
    });
    await page.press(page.toggle('recheck'), false);
    assert.equal(page.server.posts.length, 1, 'one write, no silent retry');
    assert.equal(page.result(), 'The list changed elsewhere. This is how it stands now.');
    assert.deepEqual(page.heads(), ['reviewer', 'scout'], 'the page shows the list the server holds');
    assert.equal(isOn(page.toggle('scout')), false);
    // ...and a press for an agent that is gone from the fresh read sends nothing at all.
    const stale = await open(t, 'agents', { env: page.env, server: page.server });
    page.server.roster.items.pop();
    page.server.version += 1;
    await stale.press(stale.toggle('scout'), true);
    assert.equal(page.server.posts.length, 1);
    assert.equal(stale.result(), 'The list changed elsewhere. This is how it stands now.');
    assert.deepEqual(stale.heads(), ['reviewer']);
});

// `openai::opaque` is a fictitious Codex id whose head names a provider: editing it never reads that head as a route (#3404).
for (const [model, stored = `claudexor::codex=${model}`] of [
    ['a::b'], ['openai::opaque'], ['openai::padded', 'claudexor:: codex =  openai::padded'],
]) for (const keepLocal of [true, false]) {
    test(`Agents Save ${keepLocal ? 'omits the detached pin for the exact local marker' : 'keeps the pin when the marker is removed before Save'} (${model})`, async (t) => {
        const target = `claudexor::codex=${model}`, pin = 'mac-pin';
        const pinned = { kind: 'api_model', target_id: target, credential_profile_id: pin };
        const page = await open(t, 'agents/scout', { items: [api('scout', stored, { review_eligible: true, route: { ...pinned, target_id: stored } })] });
        const field = (name) => page.container.querySelector(`[data-subagent-field="${name}"]`);
        const typeModel = async (value) => {
            const input = field('model');
            input.value = value;
            await input.fire('input', { target: input });
        };
        const expectPin = () => assert.equal(field('account')?.querySelector(`option[value="${pin}"]`)?.hasAttribute('selected'), true);
        expectPin();
        await typeModel(`${model} (local)`);
        assert.equal(field('account'), null);
        if (!keepLocal) {
            await typeModel(`${model} (LOCAL)`);  // only the exact lowercase suffix selects the local lane
            expectPin();
            // This edit keeps its input, so the ordinary input listener also opens the chooser.
            const input = field('model'), doc = page.env.document;
            const rect = () => ({ left: 16, top: 120, right: 256, bottom: 152, width: 240, height: 32 });
            input.getBoundingClientRect = rect;
            input.closest('.ui-field').getBoundingClientRect = rect;
            const popup = doc.getElementById(input.getAttribute('aria-controls')).closest('[data-model-popup]');
            Object.assign(popup, { offsetWidth: 240, offsetHeight: 120, style: { setProperty() {} } });
            Object.assign(doc.defaultView, { innerWidth: 800, innerHeight: 600 });
            await typeModel(model);
            expectPin();
            await typeModel('');  // emptied, then the id again: still the subscription's own, its pin kept
            await typeModel(model);
            expectPin();
        }
        await settle();
        assert.equal(page.server.posts.length, 0, 'editing the draft makes no write');
        await page.container.querySelector('[data-editor-save]').fire('click');
        await settle();
        assert.equal(page.server.posts.length, 1);
        assert.equal(page.server.generic.length, 0);
        const parsed = parseAvailableSubagentsSetting(page.server.posts[0].body.settings[KEY]);
        assert.equal(parsed.error, '');
        const expected = keepLocal ? { kind: 'api_model', target_id: `${target} (local)` } : pinned;
        assert.deepEqual(parsed.setting.items[0].route, expected);
        assert.deepEqual(page.server.agent('scout').route, expected);
    });
}

// #3404: `openai::opaque` is a fictitious Codex id picked anew from its list (the saved id is `a::b`). The pick is what the
// row holds: a redraw, an emptied field or retyping never reads its head as a route; a full route pasted over it is one.
for (const pasted of [false, true]) {
    test(`Agents Save ${pasted ? 'reads a full route pasted over a picked id as that route' : 'keeps a picked id whose head names a provider through a redraw, an emptied field and retyping'}`, async (t) => {
        const pin = 'mac-pin', pinned = (model) => ({ kind: 'api_model', target_id: `claudexor::codex=${model}`, credential_profile_id: pin });
        const page = await open(t, 'agents/scout', { items: [api('scout', 'claudexor::codex=a::b', { review_eligible: true, route: pinned('a::b') })] });
        const field = (name) => page.container.querySelector(`[data-subagent-field="${name}"]`);
        const doc = page.env.document, rect = () => ({ left: 16, top: 120, right: 256, bottom: 152, width: 240, height: 32 });
        const typeModel = async (value, event = {}) => {
            // An input that keeps the row drawn opens the chooser too: it gets the room a browser would give it.
            const input = field('model');
            input.getBoundingClientRect = rect;
            input.closest('.ui-field').getBoundingClientRect = rect;
            Object.assign(doc.getElementById(input.getAttribute('aria-controls')).closest('[data-model-popup]'),
                { offsetWidth: 240, offsetHeight: 120, style: { setProperty() {} } });
            Object.assign(doc.defaultView, { innerWidth: 800, innerHeight: 600 });
            input.value = value;
            await input.fire('input', { target: input, ...event });
        };
        await typeModel('openai::opaque', { detail: { selectionValue: 'claudexor::codex=openai::opaque' } });
        if (pasted) await typeModel('anthropic::claude-fixture', { inputType: 'insertFromPaste' });
        else {
            await typeModel('openai::opaque (local)');  // the local lane draws the row again, without its account
            assert.equal(field('account'), null);
            for (const text of ['', 'openai:', 'openai::', 'openai::opaque']) await typeModel(text);
        }
        assert.equal(field('account')?.querySelector(`option[value="${pin}"]`)?.hasAttribute('selected') === true, !pasted);
        await page.container.querySelector('[data-editor-save]').fire('click');
        await settle();
        assert.equal(page.server.posts.length, 1);
        assert.deepEqual(page.server.agent('scout').route,
            pasted ? { kind: 'api_model', target_id: 'anthropic::claude-fixture' } : pinned('openai::opaque'));
    });
}

// Use the actual Processing control on the mounted page. A held option must allow another
// Fast click even when the logical roster will be byte-for-byte the one already shown.
function processingForm(page) {
    const field = (name) => page.container.querySelector(`[data-subagent-field="${name}"]`);
    const choose = async (value, name = 'processing_preference') => {
        const input = field(name);
        input.value = value;
        await input.fire('change', { target: input });
        await settle();
    };
    return {
        choose, field,
        model(value) {
            const input = field('model');
            input.value = value;
            input.events.get('input')[0]({ target: input });
        },
        selected: () => field('processing_preference').querySelector('option[selected]')?.getAttribute('value'),
        note: () => page.container.querySelector('[data-processing-details]').textContent,
        async save() {
            const button = page.container.querySelector('[data-editor-save]');
            await button.fire('click', { target: button });
            await settle();
        },
    };
}

test('a description draft follows another window’s tier until the owner chooses one, even back from Fast', async (t) => {
    const items = ROSTER();
    items[2].processing_preference = 'economy';
    const fast = {}, page = await open(t, 'agents/scout', { items, meta: { available_subagents: { fast } } });
    const form = processingForm(page), field = form.field('recommended_use');
    field.value = 'Draft';
    await field.fire('input', { target: field });
    page.server.agent('scout').processing_preference = 'fast';
    fast.scout = 'unbound';
    page.server.version++;
    await page.shown();
    assert.equal(form.selected(), 'withheld');
    assert.match(form.note(), /no confirmed connection/);
    await form.choose('economy');
    await form.choose('fast');
    await form.choose('economy');
    await page.shown();
    assert.equal(form.selected(), 'economy');
    await form.save();
    const { agent_processing, agent_fast, settings } = page.server.posts[0].body;
    assert.deepEqual([agent_processing, agent_fast], ['scout', undefined]);
    assert.equal(settings[KEY].items[2].recommended_use, 'Draft');
    assert.equal(settings[KEY].items[2].processing_preference, 'economy');
});

test('two windows returning to Default cannot overwrite the newer choice, but a sibling edit still merges', async (t) => {
    const revisions = { scout: 'a'.repeat(32) };
    const page = await open(t, 'agents/scout', { meta: { available_subagents: { processing_revisions: revisions } } });
    const { env, server } = page, first = processingForm(page);
    const second = processingForm(await open(t, 'agents/scout', { env, server }));
    for (const form of [first, second]) {
        await form.choose('economy');
        await form.choose('');
    }
    server.answers.push((body) => { revisions.scout = 'b'.repeat(32); return server.accept(body); });
    await second.save();
    assert.equal(server.posts[0].body.agent_processing, 'scout');
    await first.save();
    assert.equal(page.result(), 'Not saved. Settings changed elsewhere. Your draft is still here.');
    await first.save();
    assert.equal(server.posts.length, 1, 'the conflict read cannot renew the pick');
    await first.choose('standard');
    server.agent('reviewer').recommended_use = 'New notes';
    revisions.reviewer = 'c'.repeat(32);
    server.version++;
    await first.save();
    const { settings, agent_processing, if_unchanged } = server.posts[1].body;
    assert.deepEqual([agent_processing, if_unchanged], ['scout', { [KEY]: 'roster@2' }]);
    assert.equal(settings[KEY].items[0].recommended_use, 'New notes');
    assert.equal(settings[KEY].items[2].processing_preference, 'standard');
});

test('a late Save keeps a later Economy pick and its original revision when Fast leaves its source', async (t) => {
    const revisions = {};
    const page = await open(t, 'agents/scout', { meta: { available_subagents: { processing_revisions: revisions },
        connections: [{ id: 'openai', revision: 'key', configured: true }, { id: 'openrouter', configured: true }] } });
    const form = processingForm(page), { server } = page;
    let release;
    server.answers.push(async (body) => {
        const reply = server.accept(body);
        revisions.scout = 'a'.repeat(32);  // the previously untouched row now has a revision
        await new Promise((resolve) => { release = resolve; });
        return reply;
    });
    await form.choose('standard');
    await form.save();
    await form.choose('economy');
    await form.choose('fast');
    await form.choose('api:openrouter', 'route');
    form.model('vendor/another');
    release();
    await settle();
    assert.equal(form.selected(), 'economy');
    await form.save();
    assert.equal(server.posts.length, 1);
    assert.equal(server.agent('scout').processing_preference, 'standard');
    assert.match(page.result(), /Settings changed elsewhere/);
});

test('a lost Fast reselection needs this agent’s new revision, active Fast and retirement of the temporary binding', async (t) => {
    const items = ROSTER(), revisions = { reviewer: 'a'.repeat(32) }, fast = { reviewer: 'active' };
    items[0].processing_preference = 'fast';
    const meta = { available_subagents: { fast, processing_revisions: revisions }, fast_bind_ids: { agents: { reviewer: 'b'.repeat(32) } } };
    const page = await open(t, 'agents/reviewer', { items, meta });
    const form = processingForm(page);
    await form.choose('standard');
    await form.choose('fast');
    page.server.answers.push(() => { page.server.version++; throw new TypeError('reply lost'); });
    await form.save();
    assert.equal(page.server.posts[0].body.agent_fast, 'reviewer');
    assert.equal(page.server.posts[0].body.agent_processing, undefined);
    assert.match(form.note(), /not confirmed/);
    for (const [version, bindings, status] of [
        ['a', { agents: {} }, 'active'],  // a sibling alone moved the roster token
        ['c', meta.fast_bind_ids, 'active'], ['c', undefined, 'active'], ['c', { agents: {} }, 'held'],
    ]) {
        revisions.reviewer = version.repeat(32);
        meta.fast_bind_ids = bindings;
        fast.reviewer = status;
        await form.save();
        assert.match(form.note(), /not confirmed/);
        assert.equal(page.result(), 'Not confirmed yet');
    }
    const field = form.field('recommended_use');
    field.value = 'A later edit';
    await field.fire('input', { target: field });
    fast.reviewer = 'active';
    await page.shown();
    assert.match(page.result(), /^Current choice confirmed.*Changes made since are not saved yet/);
    assert.equal(words(form.field('recommended_use')), 'A later edit');
    assert.doesNotMatch(form.note(), /not confirmed|on save/);
    assert.equal(page.server.posts.length, 1);
    await form.save();
    assert.equal(page.server.posts[1].body.agent_fast, undefined);
    assert.equal(page.server.posts[1].body.agent_processing, undefined);
});

test('a return to Economy is one pick, a description-only Save preserves the latest tier', async (t) => {
    const items = ROSTER(), revisions = {};
    items[2].processing_preference = 'economy';
    const page = await open(t, 'agents/scout', { items, meta: { available_subagents: { processing_revisions: revisions } } });
    const form = processingForm(page);
    await form.choose('standard');
    await form.choose('economy');
    await form.save();
    const first = page.server.posts[0].body;
    assert.equal(first.agent_processing, 'scout');
    assert.equal(first.agent_fast, undefined);
    assert.equal(first.settings[KEY].items[2].processing_preference, 'economy');
    assert.doesNotMatch(JSON.stringify(first), /_ui/);
    const field = form.field('recommended_use');
    field.value = 'New description';
    await field.fire('input', { target: field });
    page.server.agent('scout').processing_preference = 'standard';
    revisions.scout = 'a'.repeat(32);
    page.server.version++;
    await form.save();
    assert.equal(page.server.posts[1].body.agent_processing, undefined);
    assert.equal(page.server.agent('scout').recommended_use, 'New description');
    assert.equal(page.server.agent('scout').processing_preference, 'standard');
    await form.choose('');
    await form.save();
    assert.equal(page.server.posts[2].body.agent_processing, 'scout');
    assert.ok(!('processing_preference' in page.server.agent('scout')));
});

for (const status of ['unbound', 'held']) {
    test(`a ${status} Fast survives Save, and choosing Fast again binds only this agent to the displayed key`, async (t) => {
        const items = ROSTER();
        items[2] = api('scout', 'openai@lab::gpt-test', { processing_preference: 'fast' });
        items[0].processing_preference = 'fast';
        const fast = { scout: status, reviewer: 'active' };
        const meta = { available_subagents: { fast }, connections: [
            { id: 'openai', revision: 'other' }, { id: 'openai@lab', name: 'lab', display: 'Lab account', configured: true, revision: 'key-1' },
        ] };
        const list = await open(t, 'agents', { items, meta });
        assert.match(list.head('scout').textContent, /fast · inactive/);
        assert.doesNotMatch(list.head('reviewer').textContent, /inactive/);
        list.handle.unmount();
        const page = await open(t, 'agents/scout', { env: list.env, server: list.server });
        const form = processingForm(page);
        assert.equal(form.selected(), 'withheld');
        assert.ok(form.field('processing_preference').querySelector('option[selected]').hasAttribute('disabled'));
        assert.ok(!form.field('processing_preference').querySelector('option[value="fast"]').hasAttribute('disabled'));
        assert.match(form.note(), status === 'unbound' ? /no confirmed connection/ : /different connection/);
        assert.match(form.note(), /Lab account/);
        await form.save();
        const plain = page.server.posts[0].body;
        assert.equal(plain.agent_fast, undefined);
        assert.equal(plain.settings[KEY].items[2].processing_preference, 'fast');
        assert.equal(form.selected(), 'withheld');
        await form.choose('fast');
        assert.equal(form.selected(), 'fast');
        assert.match(form.note(), /on save/);
        page.server.answers.push((body) => { fast.scout = 'active'; return page.server.accept(body); });
        await form.save();
        assert.deepEqual(page.server.posts[1].body, { settings: plain.settings, agent_fast: 'scout',
            if_unchanged: { [KEY]: plain.if_unchanged[KEY], connection: 'key-1' } });
        assert.equal(form.selected(), 'fast');
        assert.doesNotMatch(form.note(), /inactive|on save/);
        await form.save();
        assert.notEqual(page.server.posts[2].body.if_unchanged[KEY], plain.if_unchanged[KEY], 'the binding itself changed the token');
        assert.equal(page.server.posts[2].body.agent_fast, undefined, 'a successful choice is consumed once');
        assert.deepEqual(page.server.generic, []);
    });
}

test('a replacement key invalidates the draft Fast across a settings read and a server conflict', async (t) => {
    const connection = { id: 'openai', revision: 'before', configured: true };
    const page = await open(t, 'agents/scout', { meta: { connections: [connection] } });
    const form = processingForm(page), description = form.field('recommended_use');
    description.value = 'Draft for this agent';
    await description.fire('input', { target: description });
    await form.choose('fast');
    connection.revision = 'after';
    await form.save();
    assert.equal(page.server.posts.length, 0, 'the save read cannot authorize a replacement for the key in the form');
    assert.match(page.result(), /choose Fast again/);
    assert.equal(form.selected(), 'withheld');
    assert.equal(words(form.field('recommended_use')), 'Draft for this agent');
    await form.choose('fast');
    page.server.version++;
    await page.shown();
    await form.save();
    assert.equal(page.server.posts.length, 0, 'reopening the form cannot renew the displayed roster token either');
    await form.choose('fast');
    page.server.answers.push(() => {
        connection.revision = 'latest';
        return response({ saved: false, code: 'settings_changed_elsewhere' }, 409);
    });
    await form.save();
    assert.equal(page.server.posts.length, 1, 'a conflict after the check has no automatic retry');
    assert.deepEqual(page.server.posts[0].body.if_unchanged, { [KEY]: 'roster@1', connection: 'after' });
    assert.equal(form.selected(), 'withheld');
    await form.choose('fast');
    await form.save();
    assert.equal(page.server.posts[1].body.if_unchanged.connection, 'latest');
    assert.equal(page.server.agent('scout').recommended_use, 'Draft for this agent');
});

test('a slow Save keeps the chosen key through the preflight read. A later draft cannot ride that request', async (t) => {
    const page = await open(t, 'agents/scout', { meta: { connections: [
        { id: 'openai', revision: 'first', configured: true },
        { id: 'openai@lab', name: 'lab', revision: 'second', configured: true },
    ] } });
    const form = processingForm(page);
    await form.choose('fast');
    let release;
    page.server.hold = new Promise((resolve) => { release = resolve; });
    await form.save();
    assert.equal(page.server.posts.length, 0);
    await form.choose('api:openai@lab', 'route');
    form.model('gpt-lab');
    assert.equal(form.selected(), '');
    await form.choose('fast');
    release();
    await settle();
    assert.equal(page.server.posts.length, 1);
    const first = page.server.posts[0].body;
    assert.equal(first.settings[KEY].items[2].route.target_id, 'openai::gpt-6-luna');
    assert.deepEqual(first.if_unchanged, { [KEY]: 'roster@0', connection: 'first' });
    assert.equal(form.selected(), 'withheld', 'the first save moved the token underneath the second draft');
    await form.choose('fast');
    await form.save();
    const second = page.server.posts[1].body;
    assert.equal(second.settings[KEY].items[2].route.target_id, 'openai@lab::gpt-lab');
    assert.deepEqual(second.if_unchanged, { [KEY]: 'roster@1', connection: 'second' });
    assert.equal(second.agent_fast, 'scout');
});

test('missing API evidence blocks Fast only. A fresh choice of another tier cancels the intent', async (t) => {
    const page = await open(t, 'agents/scout');
    const form = processingForm(page);
    await form.choose('fast');
    await form.save();
    assert.equal(page.server.posts.length, 0);
    await form.choose('standard');
    await form.save();
    assert.equal(page.server.agent('scout').processing_preference, 'standard');
    assert.deepEqual(page.server.posts[0].body.if_unchanged, { [KEY]: 'roster@0' });
    assert.equal(page.server.posts[0].body.agent_processing, 'scout');
    assert.equal(page.server.posts[0].body.agent_fast, undefined);
});

test('a duplicate gets its own Fast only by choice, with the same new id across a settings refresh', async (t) => {
    const items = ROSTER();
    items[2].processing_preference = 'fast';
    const page = await open(t, 'agents/scout', { items, meta: {
        connections: [{ id: 'openai', revision: 'key', configured: true }], available_subagents: { fast: { scout: 'active' } },
    } });
    const duplicate = page.container.querySelector('[data-subagent-duplicate]');
    await duplicate.fire('click', { target: duplicate });
    await settle();
    const copy = await open(t, 'agents/new', { server: page.server, env: page.env });
    const form = processingForm(copy), id = () => copy.container.querySelector('.agent-page').dataset.entryId;
    const newId = id();
    assert.ok(newId && newId !== 'scout');
    assert.equal(form.selected(), '');
    await form.choose('fast');
    form.model('gpt-second');
    await copy.shown();
    assert.equal(id(), newId);
    assert.equal(form.selected(), 'fast');
    await form.save();
    const { settings, agent_fast, if_unchanged } = page.server.posts[0].body;
    assert.equal(agent_fast, newId);
    assert.equal(if_unchanged.connection, 'key');
    assert.equal(settings[KEY].items.at(-1).route.target_id, 'openai::gpt-second');
    assert.equal(settings[KEY].items.at(-1).subagent_id, newId);
    assert.deepEqual(settings[KEY].items[2], items[2]);
    copy.handle.unmount();
    page.handle.unmount();
});

const AGENT_MAP = 'OUROBOROS_SUBAGENT_COMPUTERS';
function placedAgent(status) {
    const items = ROSTER();
    if (status) items[0].processing_preference = 'fast';
    return { items, plain: { [AGENT_MAP]: '{"other":"local"}', OUROBOROS_NEW_SESSIONS_COMPUTER: 'desk',
        OUROBOROS_ENGINE_CONNECTIONS: JSON.stringify([{ name: 'desk', label: 'Build box', trusted: true }]),
        OUROBOROS_ENGINE_TRUST: JSON.stringify({ desk: { store: 'store-desk', principal: 'uid:1001' } }) },
    meta: { available_subagents: { fast: status ? { reviewer: status } : {} },
        tokens: { [KEY]: 'roster@0', [AGENT_MAP]: 'map@0' } } };
}

test('the agent’s own engine controls Fast. A move preserves the saved choice until it is explicitly replaced or cleared', async (t) => {
    const list = await open(t, 'agents', placedAgent('active'));
    assert.match(list.head('reviewer').textContent, /on:desk\/fast · inactive/, 'the default remote session cannot take the local Fast');
    list.handle.unmount();
    const page = await open(t, 'agents/reviewer', { server: list.server, env: list.env });
    const form = processingForm(page);
    assert.equal(form.selected(), 'fast');
    assert.match(form.note(), /Codex on This computer/, 'the new-session default is not the agent’s own engine');
    await form.choose('desk', 'computer');
    assert.equal(form.selected(), 'withheld');
    assert.match(form.note(), /Build box/);
    await form.choose('local', 'computer');
    assert.equal(form.selected(), 'fast');
    await form.choose('desk', 'computer');
    page.server.answers.push((body) => {
        page.server.plain[AGENT_MAP] = JSON.stringify(body.settings[AGENT_MAP]);
        page.server.meta.available_subagents.fast.reviewer = 'held';
        return page.server.accept(body);
    });
    await form.save();
    const move = page.server.posts[0].body;
    assert.equal(move.agent_fast, undefined);
    assert.equal(move.settings[KEY].items[0].processing_preference, 'fast');
    assert.deepEqual(move.settings[AGENT_MAP], { other: 'local', reviewer: 'desk' });
    assert.equal(form.selected(), 'withheld');
    page.server.meta.tokens[KEY] = page.server.token();
    await page.shown();
    await form.choose('');
    await form.save();
    assert.equal(page.server.posts[1].body.agent_fast, undefined);
    assert.ok(!('processing_preference' in page.server.agent('reviewer')));
});

test('a new Fast follows the same subscription only. A changed computer map needs a fresh choice', async (t) => {
    orderedText(t);
    const page = await open(t, 'agents/reviewer', { ...placedAgent(),
        ctx: { ask: async (question) => { question.content.mount(new NodeStub()); return true; } } });
    const form = processingForm(page);
    await form.choose('fast');
    await form.choose('desk', 'computer');
    assert.equal(form.selected(), '');
    assert.match(form.note(), /reset/);
    await form.choose('local', 'computer');
    assert.equal(form.selected(), 'fast');
    await form.choose('desk', 'computer');
    await form.choose('fast');
    page.server.meta.tokens[AGENT_MAP] = 'map@1';
    page.server.plain[AGENT_MAP] = '{"other":"lab"}';
    await form.save();
    assert.equal(page.server.posts.length, 0);
    assert.equal(form.selected(), 'withheld');
    await form.choose('fast');
    page.server.answers.push(() => response({ code: 'remote_recipient_unconfirmed', saved: false,
        recipients: { needed: true, fingerprint: 'desk-1', recipients: [{ engine: 'desk', label: 'Build box', source: 'claudexor',
            sends: [{ scope: 'agent', role: 'Agent', model: 'codex=gpt-test', carries: 'The agent request.' }] }] } }, 409));
    await form.save();
    const body = page.server.posts[0].body;
    assert.deepEqual(body.if_unchanged, { [KEY]: 'roster@0', [AGENT_MAP]: 'map@1' });
    assert.equal(body.agent_fast, 'reviewer');
    assert.deepEqual(body.settings[AGENT_MAP], { other: 'lab', reviewer: 'desk' });
    assert.equal(body.settings[KEY].items[0].processing_preference, 'fast');
    assert.deepEqual(Object.keys(body.settings).sort(), [KEY, AGENT_MAP]);
    assert.deepEqual(page.server.posts[1].body, { ...body, recipient_confirmation: { fingerprint: 'desk-1' } });
});

test('switching to a key leaves the Engine edit behind and requires Fast on the displayed API connection', async (t) => {
    const options = placedAgent();
    options.meta.connections = [{ id: 'openai', revision: 'api-key', configured: true }];
    const page = await open(t, 'agents/reviewer', options);
    const form = processingForm(page);
    await form.choose('desk', 'computer');
    await form.choose('fast');
    await form.choose('api:openai', 'route');
    assert.equal(form.field('computer'), null);
    assert.equal(form.selected(), '');
    assert.match(form.note(), /reset/);
    await form.choose('fast');
    form.model('gpt-second');
    await form.save();
    const body = page.server.posts[0].body;
    assert.deepEqual(body.if_unchanged, { [KEY]: 'roster@0', connection: 'api-key' });
    assert.deepEqual(Object.keys(body.settings), [KEY]);
    assert.equal(body.agent_fast, 'reviewer');
    assert.equal(body.settings[KEY].items[0].route.target_id, 'openai::gpt-second');
});

test('Save guards the roster and Engine together, retains both drafts on a conflict and shows what it saved', async (t) => {
    const computers = 'OUROBOROS_SUBAGENT_COMPUTERS';
    const page = await open(t, 'agents/reviewer');
    const field = (name) => page.container.querySelector(`[data-subagent-field="${name}"]`);
    page.server.plain.OUROBOROS_ENGINE_CONNECTIONS = JSON.stringify([{ name: 'vps', label: 'Build box', trusted: true }]);
    page.server.plain.OUROBOROS_ENGINE_TRUST = JSON.stringify({ vps: { store: 'store-vps', principal: 'SHA256:fixture-host-key/1000' } });
    page.server.plain[computers] = '{"other":"local"}';
    page.server.meta.tokens = { [KEY]: 'roster@0', [computers]: 'computers@0' };
    await page.shown();
    field('recommended_use').value = 'Keep this description';
    await field('recommended_use').fire('input', { target: field('recommended_use') });
    field('computer').value = 'vps';
    await field('computer').fire('change', { target: field('computer') });
    const save = async () => { await page.container.querySelector('[data-editor-save]').fire('click'); await settle(); };
    page.server.answers.push(() => {
        page.server.plain[computers] = '{"other":"lab"}';
        page.server.meta.tokens[computers] = 'computers@1';
        return response({ saved: false, code: 'settings_changed_elsewhere' }, 409);
    });
    await save();
    assert.equal(page.server.posts.length, 1, 'no separate computer write or silent retry');
    const first = page.server.posts[0].body;
    assert.deepEqual(first.if_unchanged, { [KEY]: 'roster@0', [computers]: 'computers@0' });
    assert.deepEqual(first.settings[computers], { other: 'local', reviewer: 'vps' });
    assert.equal(page.server.agent('reviewer').recommended_use, 'reviewer notes');
    assert.equal(field('computer').value ?? field('computer').querySelector('option[selected]')?.getAttribute('value'), 'vps');
    assert.equal(words(field('recommended_use')), 'Keep this description');
    page.server.answers.push((body) => {
        assert.deepEqual(body.if_unchanged, { [KEY]: 'roster@0', [computers]: 'computers@1' });
        assert.deepEqual(body.settings[computers], { other: 'lab', reviewer: 'vps' });
        page.server.plain[computers] = JSON.stringify(body.settings[computers]);
        return page.server.accept(body);
    });
    await save();
    assert.equal(page.server.posts.length, 2, 'only the explicit retry');
    assert.equal(page.server.generic.length, 0);
    assert.equal(page.server.agent('reviewer').recommended_use, 'Keep this description');
    // No read comes after the next Save: the form stands as it was saved, never with the Engine read before it.
    page.server.meta.tokens = { [KEY]: page.server.token(), [computers]: 'computers@2' };
    field('computer').value = 'local';
    await field('computer').fire('change', { target: field('computer') });
    page.server.answers.push((body) => {  // the agents stay as they were, so its receipt names the Engine alone
        page.server.plain[computers] = JSON.stringify(body.settings[computers]);
        return response({ ok: true, changes: { [computers]: { withheld: 'structure', token: 'computers@3' } } });
    });
    scriptReads(page, offlineAfterItsOwn);
    await save();
    assert.deepEqual([page.server.posts.length, JSON.parse(page.server.plain[computers])], [3, { other: 'lab', reviewer: 'local' }]);
    assert.deepEqual([field('computer').value ?? field('computer').querySelector('option[selected]')?.getAttribute('value'), page.result()],
        ['local', 'Saved · applies to new tasks']);
});

// Choosing who reviews reads the roster alone, so another agent's Engine saved between its own read and its post refuses
// nothing. The other whole-list writes keep the guard of the Engines' map; Keep one per model reads the default Engine too.
test('a whole-list write is guarded by what it reads: who reviews by the roster alone', async (t) => {
    const [computers, sessions] = ['OUROBOROS_SUBAGENT_COMPUTERS', 'OUROBOROS_NEW_SESSIONS_COMPUTER'];
    let engines = 'computers@0';
    const guarded = (page) => {
        Object.defineProperty(page.server.meta, 'tokens', { configurable: true, enumerable: true,
            get: () => ({ [KEY]: page.server.token(), [computers]: engines, [sessions]: 'sessions@0' }) });
        return () => page.server.posts.map(({ body }) => body.if_unchanged);
    };
    const reviewers = await openReviewers(t), chosen = guarded(reviewers);
    await reviewers.act('edit');
    await reviewers.tick('helper', true);
    reviewers.server.answers.push((body) => { engines = 'computers@1'; return reviewers.server.accept(body); });
    await reviewers.act('save');
    assert.deepEqual([chosen(), reviewers.answer()], [[{ [KEY]: 'roster@0' }], SAVED]);
    reviewers.handle.unmount();
    const list = await open(t), switched = guarded(list);
    await list.press(listSwitch(list), false);
    assert.deepEqual(switched(), [{ [KEY]: 'roster@0', [computers]: engines }], 'the list\'s own switch');
    list.handle.unmount();
    const agent = await open(t, 'agents/recheck'), marked = guarded(agent);
    await agent.press(agent.container.querySelector('[data-recheck-mark="recheck"]'), false);
    assert.deepEqual(marked(), [{ [KEY]: 'roster@0', [computers]: engines }], 'the re-check mark');
    agent.handle.unmount();
    const copies = await open(t, 'agents', { items: ['one', 'two'].map((id) => api(id, 'vendor/model-a', { review_eligible: true })) }), kept = guarded(copies);
    await keepOne(copies);
    assert.deepEqual([kept(), copies.server.roster.items.map((row) => row.subagent_id)], [[{ [KEY]: 'roster@0', [computers]: engines, [sessions]: 'sessions@0' }], ['one']]);
});

test('an agent\'s page: a switch never publishes its unsaved form, and Save writes the form into its own entry only', async (t) => {
    const list = await open(t);
    const page = await open(t, 'agents/scout', { env: list.env, server: list.server });
    const field = (name) => page.container.querySelector(`[data-subagent-field="${name}"]`);
    assert.deepEqual(page.container.querySelectorAll('.agents-card-title').map((node) => node.textContent), ['In use', 'What it is good at', 'Runs on']);
    assert.equal(field('enabled').getAttribute('role'), 'switch', 'a saved agent\'s on/off acts at once');
    assert.equal(field('rechecks_flags'), null, 'only an API row with Packet delivery, or the marked one, may take the re-check');
    // The Reviewer row says what the mark means under the saved Access.
    assert.match(page.container.querySelector('.agent-page').textContent, /Counts when chosen: for each check Ouroboros asks one, several or all reviewers/);
    field('recommended_use').value = 'UNSAVED WORDS';
    await field('recommended_use').fire('input', { target: field('recommended_use') });

    // The list's switch on another agent, then this page's own Reviewer mark: neither carries the unsaved words.
    await list.press(list.toggle('recheck'), false);
    await page.press(field('review_eligible'), true);
    assert.equal(list.server.posts.length, 2);
    assert.equal(JSON.stringify(list.server.posts).includes('UNSAVED WORDS'), false);
    assert.equal(list.server.agent('scout').review_eligible, true);
    assert.equal(list.server.agent('scout').recommended_use, 'scout notes');
    assert.equal(words(field('recommended_use')), 'UNSAVED WORDS', 'the form keeps its text through the repaint');

    // Elsewhere the agent is switched off; this page's Save then keeps the stored on/off and marks, and its own text.
    Object.assign(list.server.agent('scout'), { enabled: false });
    list.server.version += 1;
    await page.container.querySelector('[data-editor-save]').fire('click', { target: page.container.querySelector('[data-editor-save]') });
    await settle();
    assert.equal(list.server.posts.length, 3);
    assert.deepEqual(list.server.agent('scout'), { ...ROSTER()[2], recommended_use: 'UNSAVED WORDS', review_eligible: true, enabled: false });
    assert.deepEqual(list.server.agent('recheck'), { ...ROSTER()[1], enabled: false }, 'no other entry is rewritten');
    assert.equal(page.result(), 'Saved · applies to new tasks');
    assert.equal(isOn(field('enabled')), false, 'the page shows the stored value after its Save');
});

test('a page that is left keeps its unsaved form for the next opening; Remove asks first and leaves the page', async (t) => {
    const first = await open(t, 'agents/scout');
    const field = (page, name) => page.container.querySelector(`[data-subagent-field="${name}"]`);
    field(first, 'recommended_use').value = 'KEPT WORDS';
    await field(first, 'recommended_use').fire('input', { target: field(first, 'recommended_use') });
    first.handle.unmount();
    const again = await open(t, 'agents/scout', { env: first.env, server: first.server, answers: [false, true] });
    assert.equal(words(field(again, 'recommended_use')), 'KEPT WORDS');
    assert.equal(first.server.posts.length, 0);

    const remove = again.container.querySelector('[data-editor-remove]');
    await remove.fire('click', { target: remove });
    await settle();
    assert.equal(again.asked[0].title, 'Remove gpt-6-luna?');
    assert.equal(first.server.posts.length, 0, 'No removes nothing');
    await remove.fire('click', { target: remove });
    await settle();
    assert.deepEqual(first.server.roster.items.map((item) => item.subagent_id), ['reviewer', 'recheck']);
    assert.deepEqual(again.opened, ['agents']);
    again.handle.unmount();
    const fresh = await open(t, 'agents', { env: first.env, server: first.server });
    assert.deepEqual(fresh.heads(), ['reviewer', 'recheck']);
});

// #4998: a read that redraws an agent's page gives the caret back to the control that held it on that agent's page:
// Remove stays Remove (pressed, it asks and saves nothing), Duplicate stays Duplicate (pressed, it copies the agent as
// read last), a question that is open keeps the caret, and an agent that is gone takes it nowhere.
test('a read that redraws an agent\'s page gives the caret back to the control that held it, never to Save', async (t) => {
    const answers = [];
    const page = await open(t, 'agents/scout', { answers });
    const reply = page.env.routes.get('/api/settings');
    const focused = () => globalThis.document.activeElement;
    const press = (node = focused()) => node.fire('click', { target: node });
    // The page is shown again; its read is answered once the reader is on `control` and the list changed elsewhere.
    const later = async (control, elsewhere) => {
        let release;
        const held = new Promise((resolve) => { release = resolve; });
        page.env.routes.set('/api/settings', async (url, init = {}) => { if (init.method !== 'POST') await held; return reply(url, init); });
        await page.shown();
        elsewhere();
        page.server.version += 1;
        const before = page.container.querySelector(control);
        before.focus();
        release();
        await settle();
        page.env.routes.set('/api/settings', reply);
        return before;
    };
    const remove = await later('[data-editor-remove]', () => { page.server.agent('reviewer').recommended_use = 'Edited elsewhere'; });
    assert.notEqual(focused(), remove, 'the page was drawn anew');
    assert.ok(page.container.contains(focused()) && focused().hasAttribute('data-editor-remove'), 'Remove holds the caret again');
    let choose;
    answers.push(new Promise((resolve) => { choose = resolve; }));
    const pressing = press();
    await settle();
    const question = new NodeStub('button');
    question.focus();
    await page.shown();
    assert.equal(focused(), question, 'a read never takes the caret from an open question');
    choose(false);
    globalThis.document.activeElement = globalThis.document.body;  // the question closes, and the Remove it came from is gone
    await pressing;
    await settle();
    assert.equal(page.asked.at(-1)?.title, 'Remove gpt-6-luna?');
    assert.deepEqual([page.server.posts.length, page.opened], [0, []], 'No saves nothing and stays');
    assert.ok(page.container.contains(focused()) && focused().hasAttribute('data-editor-remove'), 'the caret is back on Remove');

    await later('[data-subagent-duplicate]', () => { page.server.agent('scout').recommended_use = 'Edited elsewhere'; });
    assert.ok(page.container.contains(focused()) && focused().hasAttribute('data-subagent-duplicate'));
    await press();
    await settle();
    assert.deepEqual([page.server.posts.length, page.opened], [0, ['agents/new']]);
    const copy = await open(t, 'agents/new', { env: page.env, server: page.server });  // left open: a draft it kept would seed the next new agent
    assert.equal(words(copy.container.querySelector('[data-subagent-field="recommended_use"]')), 'Edited elsewhere', 'the copy is of the agent as read last');

    await later('[data-editor-remove]', () => { page.server.roster.items = page.server.roster.items.filter((item) => item.subagent_id !== 'scout'); });
    assert.match(page.container.textContent, /This agent is no longer on the list\./);
    assert.equal(page.container.contains(focused()), false, 'an agent that is gone takes the caret nowhere');
});

test('a new agent is an unsaved form whose on/off is a field of it; its Save adds it and returns to the list', async (t) => {
    const page = await open(t, 'agents/new');
    const field = (name) => page.container.querySelector(`[data-subagent-field="${name}"]`);
    assert.equal(field('enabled').getAttribute('role'), null, 'a checkbox of the form, not a switch that writes');
    assert.equal(field('enabled').classList.contains('ui-checkbox'), true);
    // Each draft box's row is its label: the visible words press it, its name stays its own, its line describes it.
    for (const [name, words] of [['enabled', 'Available'], ['review_eligible', 'Reviewer']]) {
        const row = field(name).parentElement;
        assert.equal(row.tagName.toLowerCase(), 'label');
        assert.equal(row.classList.contains('agent-use'), true);
        assert.equal(row.querySelector('.ui-row-title').textContent, words);
        assert.equal(field(name).getAttribute('aria-label'), words);
        assert.ok(field(name).getAttribute('aria-describedby').split(' ').includes(row.querySelector('.ui-row-meta').id));
    }
    await page.press(field('enabled'), false);
    assert.equal(page.server.posts.length, 0, 'the on/off of an unsaved agent writes nothing');
    const save = page.container.querySelector('[data-editor-save]');
    await save.fire('click', { target: save });
    await settle();
    assert.equal(page.server.posts.length, 0, 'an agent without a model is not sent');
    assert.match(page.container.querySelector('[data-subagents-validation]').textContent, /New agent needs a model or agent-session route\./);
    // The form's own listener takes the typed model (the chooser's suggestion list is a browser matter).
    field('model').value = 'qwen/qwen3.8-max';
    field('model').events.get('input')[0]({ target: field('model') });
    await save.fire('click', { target: save });
    await settle();
    assert.equal(page.server.posts.length, 1);
    const added = page.server.roster.items.at(-1);
    assert.deepEqual({ ...added, subagent_id: '' }, { subagent_id: '', recommended_use: '', route: { kind: 'api_model', target_id: 'qwen/qwen3.8-max' }, enabled: false });
    assert.equal(page.server.roster.items.length, 4);
    assert.deepEqual(page.opened, ['agents']);
});

// A new agent's form with its Save held at the server: `edit` types into it, `release` lets the server answer.
// `tier` is chosen before Save; `landed` moves the rest of the settings document as the server takes the request.
async function heldNewAgent(t, { copied = false, answer = null, tier = '', meta = {}, landed = null } = {}) {
    const source = copied ? await open(t, 'agents/scout', { meta }) : null;
    if (copied) {
        const duplicate = source.container.querySelector('[data-subagent-duplicate]');
        await duplicate.fire('click', { target: duplicate });
        await settle();
    }
    const page = await open(t, 'agents/new', copied ? { env: source.env, server: source.server } : { meta });
    const form = processingForm(page), { server } = page;
    form.model(copied ? 'gpt-second' : 'qwen/qwen3.8-max');
    if (tier) await form.choose(tier);
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    server.answers.push(async (body) => { await held; landed?.(body); return answer || server.accept(body); });
    const saving = form.save();
    await settle();
    assert.equal(server.posts.length, 1);
    const sent = server.posts[0].body.settings[KEY].items.at(-1);
    return { page, form, server, sent, id: sent.subagent_id,
        async edit() {
            const purpose = form.field('recommended_use');
            purpose.value = 'Typed while saving';
            await purpose.fire('input', { target: purpose });
            await page.press(form.field('enabled'), false);
        },
        async release() { release(); await saving; await settle(); } };
}

for (const copied of [false, true]) {
    test(`${copied ? 'Duplicate' : 'Add'}: what is typed while Save is out stays unsaved on the added agent's own page`, async (t) => {
        const { page, server, sent, id, edit, release } = await heldNewAgent(t, { copied });
        await edit();
        await release();
        assert.deepEqual(server.roster.items.map((item) => item.subagent_id), ['reviewer', 'recheck', 'scout', id]);
        assert.deepEqual(server.agent(id), sent, 'the list holds what was sent');
        assert.deepEqual(page.opened, [`agents/${id}`], 'the form goes on under the agent\'s address, not to the list');
        assert.match(page.result(), /Changes made since are not saved yet/);
        page.handle.unmount();
        const own = await open(t, `agents/${id}`, { env: page.env, server });
        const form = processingForm(own);
        assert.equal(words(form.field('recommended_use')), 'Typed while saving');
        assert.equal(isOn(form.field('enabled')), false);
        await form.save();
        assert.equal(server.posts.length, 2);
        assert.equal(server.roster.items.length, 4, 'the second Save changes that agent and adds none');
        assert.deepEqual([server.agent(id).recommended_use, server.agent(id).enabled], ['Typed while saving', false]);
        own.handle.unmount();
    });
}

for (const [copied, late] of [[false, 'standard'], [true, '']]) {
    test(`${copied ? 'Duplicate' : 'Add'}: ${late || 'Route default'} chosen while a Save with Fast is out stays the draft's choice and is chosen again to be saved`, async (t) => {
        const fast = {}, revisions = {};
        const { page, form, server, sent, id, release } = await heldNewAgent(t, { copied, tier: 'fast', meta: {
            connections: ['openai', 'openrouter'].map((name) => ({ id: name, revision: `made-up-${name}`, configured: true })),
            available_subagents: { fast, processing_revisions: revisions },
        }, landed: ({ agent_fast: added }) => { fast[added] = 'active'; revisions[added] = 'a'.repeat(32); } });
        const first = server.posts[0].body;
        assert.deepEqual([sent.processing_preference, first.agent_fast, first.agent_processing], ['fast', id, undefined]);
        assert.deepEqual(first.if_unchanged, { [KEY]: 'roster@0', connection: `made-up-${copied ? 'openai' : 'openrouter'}` });
        await form.choose(late);
        await release();
        assert.equal(server.posts.length, 1, 'the later choice sends nothing by itself');
        assert.deepEqual(server.agent(id), sent, 'the first Save stored Fast as it was sent');
        assert.deepEqual(page.opened, [`agents/${id}`]);
        assert.match(page.result(), /Changes made since are not saved yet/);
        page.handle.unmount();
        const next = await open(t, `agents/${id}`, { env: page.env, server }), own = processingForm(next);
        assert.equal(own.selected(), late, 'the saved Fast does not come back over the later choice');
        // The later choice was made before this agent had a revision. Its own Save is no evidence for that choice.
        await own.save();
        assert.equal(next.result(), 'Not saved. Settings changed elsewhere. Your draft is still here.');
        assert.equal(server.posts.length, 1);
        assert.equal(own.selected(), late);
        await own.choose(late ? '' : 'standard');
        await own.choose(late);
        await own.save();
        assert.equal(server.posts.length, 2);
        const second = server.posts[1].body;
        assert.deepEqual([second.agent_processing, second.agent_fast, second.if_unchanged], [id, undefined, { [KEY]: 'roster@1' }]);
        assert.equal(server.agent(id).processing_preference ?? '', late);
        assert.equal(server.roster.items.length, 4, 'the same agent, not another one');
        next.handle.unmount();
    });
}

test('a new agent left while its Save is out keeps the later edits under the added agent, not under New agent', async (t) => {
    const { page, server, id, edit, release } = await heldNewAgent(t);
    await edit();
    page.handle.unmount();
    await release();
    assert.deepEqual(page.opened, [], 'a page that was left opens nothing');
    const own = await open(t, `agents/${id}`, { env: page.env, server });
    assert.equal(words(processingForm(own).field('recommended_use')), 'Typed while saving');
    const next = await open(t, 'agents/new', { env: page.env, server });  // left open: a draft it kept would seed the next new agent
    assert.equal(words(processingForm(next).field('recommended_use')), '');
    assert.notEqual(next.container.querySelector('.agent-page').dataset.entryId, id);
});

test('a refused Save of a new agent keeps its form, later edits included, for the same Save again', async (t) => {
    const { page, form, server, id, edit, release } = await heldNewAgent(t, { answer: response({ saved: false, code: 'invalid', error: 'Not accepted.' }, 400) });
    await edit();
    await release();
    assert.deepEqual([page.opened, server.roster.items.length], [[], 3]);
    assert.match(page.result(), /Not accepted/);
    assert.equal(words(form.field('recommended_use')), 'Typed while saving');
    await form.save();
    assert.deepEqual([server.agent(id).recommended_use, server.agent(id).enabled], ['Typed while saving', false]);
    assert.deepEqual([page.opened, server.roster.items.length], [['agents'], 4]);
    page.handle.unmount();
});

test('a list of 50, switched-off agents included, holds Add and Duplicate, and their one hint says why; at 49 both act', async (t) => {
    const said = ['The list holds at most 50 agents, including those switched off.', 'Remove one to add another.'];
    const items = Array.from({ length: 50 }, (_, index) => api(`a${index}`, `openai/model-${index}`, index % 3 ? {} : { enabled: false }));
    // A held control: reachable (not disabled), described by its own hint, which a mouse, a finger or the keyboard shows.
    const heldWithHint = async (control) => {
        const host = control.closest('[data-full-hint]');
        const hint = host.querySelector('.ui-hint');
        assert.deepEqual([control.disabled, control.getAttribute('aria-disabled'), control.getAttribute('aria-describedby')], [false, 'true', hint.id]);
        assert.deepEqual([hint.hidden, hint.querySelector('.ui-hint-text').textContent, hint.querySelector('.ui-hint-rule').textContent], [true, ...said]);
        for (const [show, hide] of [['pointerenter', 'pointerleave'], ['focusin', 'focusout'], ['click', 'focusout']]) {
            await host.fire(show, {});
            assert.equal(hint.hidden, false, `${show} shows why`);
            await host.fire(hide, {});
            assert.equal(hint.hidden, true, `${hide} hides it`);
        }
    };
    const list = await open(t, 'agents', { items });
    const add = list.container.querySelector('[data-subagent-add]');
    assert.equal(list.heads().length, 50);
    await heldWithHint(add);
    assert.equal(list.container.querySelectorAll('.ui-hint').length, 1, 'one fact, in the hint of Add only');
    assert.equal(list.container.textContent.split('holds at most').length, 2, 'said once: in that hint, by no line of the page');
    await add.fire('click', { target: add });
    assert.deepEqual(list.opened, [], 'a held Add opens no new agent');
    list.handle.unmount();
    const full = await open(t, 'agents/a49', { env: list.env, server: list.server });
    const duplicate = full.container.querySelector('[data-subagent-duplicate]');
    await heldWithHint(duplicate);
    assert.equal(full.container.querySelectorAll('.ui-hint').length, 1, 'the page holds Duplicate only');
    await duplicate.fire('click', { target: duplicate });
    assert.deepEqual(full.opened, [], 'a full list opens no copy');
    full.handle.unmount();
    list.server.roster.items.pop();
    const room = await open(t, 'agents/a0', { env: list.env, server: list.server });
    const copy = room.container.querySelector('[data-subagent-duplicate]');
    assert.deepEqual([copy.getAttribute('aria-disabled'), room.container.querySelector('.ui-hint')], [null, null]);
    await copy.fire('click', { target: copy });
    assert.deepEqual(room.opened, ['agents/new'], 'the 50th agent is a copy away');
    room.handle.unmount();
    const fewer = await open(t, 'agents', { env: list.env, server: list.server });
    const free = fewer.container.querySelector('[data-subagent-add]');
    assert.deepEqual([free.disabled, free.getAttribute('aria-disabled'), fewer.container.querySelector('.ui-hint')], [false, null, null]);
    assert.equal(list.server.posts.length, 0, 'looking writes nothing');
});

test('Subagents may change files is a strip over the stored spelling: Auto is the unset value, and a receipt reads back in its words', async (t) => {
    const page = await open(t);
    const fold = page.container.querySelector('[data-agents-fold]');
    const row = fold.querySelector('[data-setting-row="OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS"]');
    const option = (label) => row.querySelectorAll('[data-setting-value]').find((button) => button.textContent === label);
    const pressed = () => row.querySelectorAll('[data-setting-value]').filter((button) => button.getAttribute('aria-pressed') === 'true')
        .map((button) => button.textContent);
    assert.deepEqual(row.querySelectorAll('[data-setting-value]').map((button) => button.textContent), ['Off', 'Auto', 'On']);
    assert.deepEqual(pressed(), ['Auto']);
    await fold.fire('click', { target: option('On') });
    await settle();
    assert.deepEqual(page.server.generic, [{ OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS: 'true' }], 'its one key, by the generic save');
    assert.deepEqual(pressed(), ['On']);
    assert.equal(row.querySelector('[data-setting-result]').textContent, 'Saved · applies to new tasks · was Auto · Undo');
    await fold.fire('click', { target: option('Auto') });
    await settle();
    assert.deepEqual(page.server.generic[1], { OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS: '' }, 'the server authors the Auto choice');
    assert.equal(row.querySelector('[data-setting-result]').textContent, 'Saved · applies to new tasks · was On · Undo');
    // A value written long ago in another spelling reads as the same choice.
    page.server.plain.OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS = 'off';
    await page.shown();
    assert.deepEqual(pressed(), ['Off']);
    assert.equal(page.server.posts.length, 0, 'the roster is no part of these rows');
});

test('At once, for one task is the owner\'s optional number: the server\'s blank is No limit, both ways', async (t) => {
    const page = await open(t);
    const key = 'OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT';
    const fold = page.container.querySelector('[data-agents-fold]');
    const row = fold.querySelector(`[data-setting-row="${key}"]`);
    const field = row.querySelector('[data-setting-control]');
    const noLimit = row.querySelector('[data-setting-no-limit]');
    assert.equal(row.querySelector('[data-setting-meta]').textContent,
        'A number caps the subagents one task runs at once. No limit: Ouroboros decides; this computer\u2019s memory still limits.');
    assert.deepEqual([field.value, noLimit.getAttribute('aria-pressed')], ['6', 'false'], 'a saved number is shown as itself');
    await fold.fire('click', { target: noLimit });
    await settle();
    assert.deepEqual(page.server.generic.at(-1), { [key]: '' }, 'No limit is sent as the server\'s blank');
    assert.deepEqual([field.value, noLimit.getAttribute('aria-pressed')], ['', 'true']);
    const type = async (text) => {
        field.value = text;
        await fold.fire('input', { target: field });
        await fold.fire('change', { target: field });
        await settle();
    };
    for (const typo of ['0', '-2', '1000', 'six']) {  // a number outside 1..500 is refused here, as before No limit
        const writes = page.server.generic.length;
        await type(typo);
        assert.equal(page.server.generic.length, writes, `${typo} is not sent`);
        assert.match(row.querySelector('[data-setting-result]').textContent, /Enter a number from 1 to 500\./, typo);
    }
    await type('4');
    assert.deepEqual(page.server.generic.at(-1), { [key]: 4 });
    assert.equal(noLimit.getAttribute('aria-pressed'), 'false');
    page.server.plain[key] = '';  // a fresh install: nothing chosen reads as No limit
    await page.shown();
    assert.deepEqual([field.value, noLimit.getAttribute('aria-pressed')], ['', 'true']);
});

test('a roster write says Saved with when it applies, a refusal with the server\'s sentence, and nothing for no change', () => {
    assert.deepEqual(rosterResult({ state: 'saved', effect: 'next_task', withheld: 'structure', token: 't', message: '' }),
        { text: 'Saved · applies to new tasks', tone: 'ok', details: '' });
    assert.equal(rosterResult({ state: 'saved', effect: 'next_task', withheld: '', message: '' }).text, 'Saved', 'no receipt: no claim about when');
    assert.equal(rosterResult({ state: 'refused', effect: 'next_task', message: TWINS }).text, `Not saved. ${TWINS}`);
    assert.equal(rosterResult({ state: 'unknown', effect: 'next_task', message: 'timeout' }).text, 'Not confirmed yet');
    assert.deepEqual(rosterResult({ state: 'unchanged' }), {});
});

test('the roster\'s switch is never off before a read: inert and reading, then the stored value; opened again, the last read at once', async (t) => {
    const first = await open(t);  // the fixture, the server and the status reads answered by themselves, as for every page here
    first.handle.unmount();
    forgetSettingRows();
    const answer = first.env.routes.get('/api/settings');
    let gate = null;
    first.env.routes.set('/api/settings', async (url, init = {}) => { if (init.method !== 'POST') await gate.promise; return answer(url, init); });
    const hold = () => { let resolve; gate = { promise: new Promise((done) => { resolve = done; }) }; gate.resolve = resolve; };
    const mount = () => {
        const container = new NodeStub();
        first.env.mount.appendChild(container);
        const handle = settingsPageFor('agents').mount(container, { path: 'agents', row: '', view: '', ctx: { readSettings, openSettings: () => true, ask: async () => true } });
        t.after(() => handle.unmount());
        return container;
    };
    const facts = (container) => {
        const row = container.querySelector(`[data-setting-row="${KEY}"]`);
        const control = row.querySelector('[data-setting-control]');
        return [control.disabled, isOn(control), row.querySelector('[data-setting-meta]').textContent, container.querySelectorAll('[data-entry-id]').length];
    };
    hold();
    const cold = mount();
    assert.deepEqual(facts(cold), [true, false, 'Reading…', 0], 'nothing read: the switch says so, and no list stands');
    gate.resolve();
    await settle();
    assert.deepEqual(facts(cold), [false, true, rowById(KEY).meta, 3]);
    hold();
    const warm = mount();
    assert.deepEqual(facts(warm), [false, true, rowById(KEY).meta, 3], 'the last read, before this page\'s own read answers');
    gate.resolve();
    await settle();
    assert.deepEqual(facts(warm), [false, true, rowById(KEY).meta, 3]);
});

test('the roster\'s switch follows the reads made anywhere: its own fails while a newer one runs, then what that one and the next find', async (t) => {
    const first = await open(t);
    first.handle.unmount();
    forgetSettingRows();
    const answer = first.env.routes.get('/api/settings');
    const gates = [];
    first.env.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method === 'POST') return answer(url, init);
        const gate = {};
        gate.promise = new Promise((done) => { gate.resolve = done; });
        gates.push(gate);
        return (await gate.promise) === 200 ? answer(url, init) : response({ error: 'offline' }, 500);
    });
    const container = new NodeStub();
    first.env.mount.appendChild(container);
    const handle = settingsPageFor('agents').mount(container, { path: 'agents', row: '', view: '', ctx: { readSettings, openSettings: () => true, ask: async () => true } });
    t.after(() => handle.unmount());
    const facts = () => {
        const row = container.querySelector(`[data-setting-row="${KEY}"]`);
        const control = row.querySelector('[data-setting-control]');
        return [control.disabled, isOn(control), row.querySelector('[data-setting-meta]').textContent, container.querySelectorAll('[data-entry-id]').length];
    };
    const newer = readSettings().catch(() => 'failed');
    await settle();
    gates[0].resolve(500);
    await settle();
    assert.deepEqual(facts(), [true, false, 'Reading…', 0], 'its own read failed, a newer one still runs');
    gates[1].resolve(500);
    await newer;
    assert.deepEqual(facts(), [true, false, 'Could not be read', 0]);
    assert.match(container.textContent, /could not be loaded/, 'the editor keeps its own words for a failed read');
    // Nothing read is nothing counted: the filter's count is an empty mark and the card names no size, never "All 0".
    const sizes = () => [...chipSays(container.querySelector('[data-agents-filter="all"]')), container.querySelector('.agents-card-title').textContent];
    assert.deepEqual(sizes(), ['All', '', 'Agents'], 'an unread roster has no count');
    assert.equal(container.querySelector('[data-agents-filter="reviewers"]'), null, 'nor a Reviewers at 0');
    assert.deepEqual(countedFilterFaults(container), [], 'its chips still write the shared parts');
    const elsewhere = readSettings();
    await settle();
    gates[2].resolve(200);
    await elsewhere;
    assert.deepEqual(facts(), [false, true, rowById(KEY).meta, 3], 'the read that lands is the page\'s too');
    assert.deepEqual(sizes(), ['All', '3', '3 agents'], 'and its count');
    assert.deepEqual(countedFilterFaults(container), []);
});

test('a roster read empty is a known zero: All 0 and 0 agents, and Add stays open', async (t) => {
    const page = await open(t, 'agents', { items: [] });
    assert.deepEqual([...chipSays(page.container.querySelector('[data-agents-filter="all"]')),
        page.container.querySelector('.agents-card-title').textContent], ['All', '0', '0 agents']);
    assert.deepEqual(countedFilterFaults(page.container), []);
    assert.equal(page.container.querySelector('[data-subagent-add]').disabled, false);
    page.handle.unmount();
});

test('duplicating a legacy rechecks_flags agent strips rechecks_flags so the copy saves cleanly', async (t) => {
    const page = await open(t, 'agents/recheck');
    const duplicate = page.container.querySelector('[data-subagent-duplicate]');
    await duplicate.fire('click', { target: duplicate });
    await settle();
    assert.deepEqual(page.opened, ['agents/new']);
    const copy = await open(t, 'agents/new', { env: page.env, server: page.server });
    assert.equal(copy.container.querySelector('[data-subagent-field="rechecks_flags"]'), null);
    const model = copy.container.querySelector('[data-subagent-field="model"]');
    model.value = 'qwen/qwen3.8-max';
    model.events.get('input')[0]({ target: model });
    const save = copy.container.querySelector('[data-editor-save]');
    await save.fire('click', { target: save });
    await settle();
    assert.equal(page.server.posts.length, 1);
    const added = page.server.roster.items.at(-1);
    assert.equal(added.route?.target_id, 'qwen/qwen3.8-max');
    assert.equal(Boolean(added.rechecks_flags), false, 'legacy rechecks_flags was stripped from the copy');
    copy.handle.unmount();
    page.handle.unmount();
});

// R1 (Cursor windows). The fixture matches one compound selector; the facets bind theirs under their facet (`A B`). For
// these tests only, a descendant combinator is read as a browser reads it; the prototype is restored after.
function withDescendants(t) {
    const proto = NodeStub.prototype, own = proto.querySelectorAll;
    proto.querySelectorAll = function querySelectorAll(selector) {
        const parts = selector.includes(',') ? [selector] : selector.trim().split(/\s+(?![^[]*\])/);
        if (parts.length !== 2) return own.call(this, selector);
        return own.call(this, parts[1]).filter((node) => {
            for (let up = node.parentElement; up && up !== this; up = up.parentElement) if (up.matches(parts[0])) return true;
            return false;
        });
    };
    t.after(() => { proto.querySelectorAll = own; });
}
const NEON_WINDOW = 'cursor=context/1m/gemini-4-neon-xhigh';
const neonAgent = (target = NEON_WINDOW) => session('neon', target,
    { review_eligible: true, route: { kind: 'agent_session', target_id: target, credential_profile_id: 'personal' } });
// The personal Cursor account's answer, as the engine shapes it: Gemini 4 Neon's family and its four windows.
function neonCatalog(urls = []) {
    const offer = (context, level) => ({ selector: `context/${context}/gemini-4-neon-${level}`, modelId: `gemini-4-neon-${level}`,
        context, label: context.toUpperCase(), effort: level });
    const members = ['high', 'xhigh'].map((effort) => ({ effort, id: `gemini-4-neon-${effort}` }));
    const cursor = { id: 'cursor', model_contexts: 'declared', model_catalog: { source: 'cursor', accounts: [{ credentialProfileId: 'personal',
        availability: 'available', problem: null, catalog: { models: members.map(({ id }) => ({ id })),
            modelFamilies: [{ selector: 'family/gemini-4-neon', label: 'Gemini 4 Neon', effortLevels: ['high', 'xhigh'], members }],
            modelContexts: ['1m', '300k'].flatMap((context) => ['high', 'xhigh'].map((level) => offer(context, level))) } }] },
        models: members.map(({ id }) => ({ id, credential_profile_id: 'personal' })) };
    return (url) => {
        urls.push(String(url));
        return response({ read_state: 'ok', items: [], errors: [], model_sources: [], session_catalog: cursor });
    };
}
// The page's own controls, driven as a browser drives them: a select's change, the Model chooser's input (session models
// carry no `selectionValue`, so a pick from its list is the same plain input as typing), the real Save.
function neonForm(page) {
    const field = (key) => page.container.querySelector(`[data-subagent-field="${key}"]`);
    const doc = page.env.document, rect = () => ({ left: 16, top: 120, right: 256, bottom: 152, width: 240, height: 32 });
    return { field,
        facet: () => page.container.querySelector('[data-subagent-context-facet]'),
        note: () => page.container.querySelector('[data-subagent-context-note]').textContent,
        async choose(key, value) {
            const select = field(key);
            select.value = value;
            await select.fire('change', { target: select });
            await settle();
        },
        async typeModel(value, { commit = false } = {}) {
            // An input that keeps the row drawn opens the chooser too: it gets the room a browser would give it.
            const input = field('model');
            input.getBoundingClientRect = rect;
            input.closest('.ui-field').getBoundingClientRect = rect;
            const popup = doc.getElementById(input.getAttribute('aria-controls')).closest('[data-model-popup]');
            Object.assign(popup, { offsetWidth: 240, offsetHeight: 120, style: { setProperty() {} } });
            Object.assign(doc.defaultView, { innerWidth: 800, innerHeight: 600 });
            input.value = value;
            await input.fire('input', { target: input });
            if (commit) await input.fire('change', { target: input });
            await settle();
        },
        async describe(words) {
            const use = field('recommended_use');
            use.value = words;
            await use.fire('input', { target: use });
            await settle();
        },
        async save() {
            await page.container.querySelector('[data-editor-save]').fire('click');
            await settle();
        } };
}

// The Model field shows a saved window's model without the window: that model typed or picked again on the window the
// row holds now is no change, and Save keeps the selector whole. A window left under Context, or another program, is
// never brought back by the same short name; another model is the owner's change.
for (const [name, edit, expected] of [
    ['the model shown typed again keeps its window', async (form) => form.typeModel('gemini-4-neon-xhigh'),
        { target_id: NEON_WINDOW, credential_profile_id: 'personal' }],
    ['another model typed on purpose is that model', async (form) => form.typeModel('gemini-4-neon-high'),
        { target_id: 'cursor=gemini-4-neon-high', credential_profile_id: 'personal' }],
    ['filtering then choosing the same member preserves the window', async (form) => {
        await form.typeModel('neon');
        await form.typeModel('gemini-4-neon-xhigh', { commit: true });
    }, { target_id: NEON_WINDOW, credential_profile_id: 'personal' }],
    ['choosing another member then returning does not restore the window', async (form) => {
        await form.typeModel('gemini-4-neon-high', { commit: true });
        await form.typeModel('gemini-4-neon-xhigh', { commit: true });
    }, { target_id: 'cursor=gemini-4-neon-xhigh', credential_profile_id: 'personal' }],
    ['Default under Context, then the same model typed: no window comes back', async (form) => {
        await form.choose('context', '');
        await form.typeModel('gemini-4-neon-xhigh');
    }, { target_id: 'cursor=gemini-4-neon-xhigh', credential_profile_id: 'personal' }],
    ['another program, then the same short name: it stays that program’s', async (form) => {
        await form.choose('route', 'session:claude');
        await form.typeModel('gemini-4-neon-xhigh');
    }, { target_id: 'claude=gemini-4-neon-xhigh', credential_profile_id: undefined }],
]) {
    test(`a Cursor agent saved with a window: ${name}`, async (t) => {
        withDescendants(t);
        const meta = { setup_contract: { scopedModelCatalogs: true }, connections: [] };
        const page = await open(t, 'agents/neon', { items: [neonAgent()], meta, catalog: neonCatalog() });
        try {
            const form = neonForm(page);
            assert.equal(form.facet().dataset.state, 'offered');
            await edit(form);
            await form.describe('Review with the long window.');
            assert.equal(page.server.posts.length, 0, 'editing the draft makes no write');
            await form.save();
            assert.equal(page.server.posts.length, 1, 'one Save, one write (a marked reviewer: no empty-pool retry)');
            const { route, recommended_use: use } = page.server.agent('neon');
            assert.deepEqual([route.target_id, route.credential_profile_id, use], [expected.target_id, expected.credential_profile_id,
                'Review with the long window.']);
        } finally {
            page.handle.unmount();
        }
    });
}

// An Auto family placed on another engine reads no window here. Brought to This Mac, its page asks its account once; a
// window waits for a level, and moving away keeps that draft but reads nothing there. Auto → 1M → an explicit level
// picks the pair: before Save the form says it can cost more and nothing is written; Save writes the pair and the engine.
test('a Cursor family on Auto moved here from another engine: one windows read, a window waits for its level, the pair warns before Save', async (t) => {
    withDescendants(t);
    const urls = [], computers = 'OUROBOROS_SUBAGENT_COMPUTERS';
    const meta = { setup_contract: { scopedModelCatalogs: true }, connections: [], tokens: { [KEY]: 'roster@0', [computers]: 'computers@0' } };
    const plain = { OUROBOROS_ENGINE_CONNECTIONS: JSON.stringify([{ name: 'vps', label: 'Build box', trusted: true }]),
        OUROBOROS_ENGINE_TRUST: JSON.stringify({ vps: { store: 'store-vps', principal: 'SHA256:fixture-host-key/1000' } }),
        [computers]: '{"neon":"vps"}' };
    const page = await open(t, 'agents/neon', { items: [neonAgent('cursor=family/gemini-4-neon')], meta, plain, catalog: neonCatalog(urls) });
    try {
        const form = neonForm(page), windows = () => urls.filter((url) => url.includes('contexts=1'));
        assert.equal(form.facet().dataset.state, 'away', 'the engine it runs on decides its window');
        assert.deepEqual(windows(), [], 'placed on another engine, its page reads no window here');
        await form.choose('computer', 'local');
        assert.equal(windows().length, 1, 'brought to This Mac, its page asks at once');
        assert.match(windows()[0], /harness_id=cursor&credential_profile_id=personal&contexts=1$/);
        assert.equal(form.facet().dataset.state, 'offered');
        await form.choose('context', '1m');
        assert.match(form.note(), /^Choose a level for this window/);
        await form.choose('computer', 'vps');
        assert.equal(form.facet().dataset.state, 'away');
        assert.match(form.note(), /^1M still needs a level\./, 'changing Engine never brings back a superseded selection');
        await form.choose('computer', 'local');
        assert.equal(windows().length, 1, 'nothing read for the other engine; the answer here is kept');
        assert.match(form.note(), /^Choose a level for this window/, 'the draft can be completed after returning');
        await form.choose('effort', 'high');
        assert.match(form.note(), /can cost more/);
        assert.equal(page.server.posts.length, 0, 'the pair is chosen, nothing is written before Save');
        await form.save();
        assert.equal(page.server.posts.length, 1);
        assert.equal(page.server.posts[0].body.settings[computers].neon, 'local');
        const { route, effort } = page.server.agent('neon');
        assert.deepEqual([route.target_id, route.credential_profile_id, effort], ['cursor=context/1m/gemini-4-neon-high', 'personal', undefined]);
    } finally {
        page.handle.unmount();
    }
});

for (const [mode, optionValue, translated] of [['ordinary', '', 'Automatique'], ['context', 'high', 'Élevé']]) {
    test(`the first review-pool update keeps a replaced ${mode} effort select’s translated option`, async (t) => {
        withDescendants(t);
        let releasePool;
        const holdPool = new Promise((resolve) => { releasePool = resolve; });
        const meta = { setup_contract: { scopedModelCatalogs: true }, connections: [] };
        // Unmount keeps dirty drafts by entry ID; each case must reopen the saved selector, not the other's draft.
        const id = `neon-translated-${mode}`;
        const page = await open(t, `agents/${id}`, { items: [{ ...neonAgent(), subagent_id: id }], meta, holdPool, catalog: neonCatalog() });
        try {
            const form = neonForm(page), model = form.field('model');
            const initial = form.field('effort');
            await form.typeModel('neon');
            const plain = form.field('effort');
            assert.notEqual(plain, initial, 'filtering replaces the effort control, not the form');
            assert.equal(plain.hasAttribute('data-subagent-context-level'), false);
            if (mode === 'context') await form.typeModel('gemini-4-neon-xhigh', { commit: true });
            const effort = form.field('effort');
            assert.equal(form.field('model'), model);
            assert.equal(effort.hasAttribute('data-subagent-context-level'), mode === 'context');
            if (mode === 'context') assert.notEqual(effort, plain);
            const option = effort.querySelector(`option[value="${optionValue}"]`);
            assert.ok(option);
            option.textContent = translated;
            effort.focus();
            const aria = ['aria-describedby', 'aria-invalid'];
            const attrs = (node) => aria.map((name) => node.getAttribute(name));
            const before = attrs(effort);

            releasePool();
            await settle();
            assert.equal(form.field('effort'), effort);
            assert.equal(page.env.document.activeElement, effort);
            assert.equal(effort.querySelector(`option[value="${optionValue}"]`), option);
            assert.equal(option.textContent, translated);
            assert.ok(model.getAttribute('aria-describedby'));
            assert.deepEqual(before, attrs(model), 'the replacement was labelled before the background update');
            assert.deepEqual(attrs(effort), before);
        } finally {
            releasePool();
            page.handle.unmount();
        }
    });
}

test('one mounted work editor reads Context once, keeps translated native options on enrichment, and retries only by intent', async (t) => {
    withDescendants(t);
    let releaseSettings, releasePool, incomplete = true;
    const warmSettings = new Promise((resolve) => { releaseSettings = resolve; });
    const holdPool = new Promise((resolve) => { releasePool = resolve; });
    const base = neonCatalog(), queries = [];
    const page = await open(t, 'agents/neon', { items: [neonAgent(), ROSTER()[0]], warmSettings, holdPool,
        meta: { setup_contract: { scopedModelCatalogs: true }, connections: [] }, async catalog(url) {
            const result = await base(url).json(), query = new URLSearchParams(url.split('?')[1]);
            if (query.get('contexts') === '1') {
                queries.push(query.get('credential_profile_id') || 'auto');
                result.session_catalog.context_account_scope = 'work';
                result.session_catalog.model_catalog.partial = incomplete;
                if (incomplete) delete result.session_catalog.model_catalog.accounts[0].catalog.modelContexts;
            }
            return response(result);
        } });
    try {
        const form = neonForm(page);
        assert.deepEqual([queries, form.facet().dataset.state], [['personal'], 'unread'], 'the cached Settings return answered first');
        releaseSettings();
        await settle();
        assert.deepEqual(queries, ['personal'], 'the fresh Settings response is still the same opening, even after an incomplete answer');
        await form.field('model').fire('model-chooser:opened');
        await settle();
        assert.deepEqual(queries, ['personal']);

        incomplete = false;
        const again = () => page.container.querySelector('[data-subagent-context-read]');
        await again().fire('click');
        await settle();
        const context = form.field('context').querySelector('option[value="300k"]');
        const effort = form.field('effort').querySelector('option[value="high"]');
        assert.ok(context && effort, 'a successful explicit retry offers both facets');
        context.textContent = 'Fenêtre 300K';
        effort.textContent = 'Élevé';
        form.field('effort').focus();
        releasePool();
        await settle();
        assert.equal(form.field('context').querySelector('option[value="300k"]'), context);
        assert.equal(form.field('effort').querySelector('option[value="high"]'), effort);
        assert.deepEqual([context.textContent, effort.textContent], ['Fenêtre 300K', 'Élevé']);
        assert.equal(page.env.document.activeElement, form.field('effort'));

        await form.field('model').fire('model-chooser:opened');
        await page.shown();
        await page.shown();
        await page.press(form.field('review_eligible'), false);  // the live switch writes and reloads the document
        assert.equal(page.server.posts.length, 1);
        assert.deepEqual(queries, ['personal', 'personal']);
        const retryRow = again().closest('.ui-action-row');
        assert.equal(retryRow.hidden, false, 'a complete work answer can be explicitly refreshed');
        await again().fire('click');
        await settle();
        await form.choose('account', '');
        assert.deepEqual(queries, ['personal', 'personal', 'personal', 'auto']);
        assert.equal(form.facet().dataset.state, 'offered');
    } finally {
        releaseSettings();
        releasePool();
        page.handle.unmount();
    }
});
