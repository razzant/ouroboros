// Settings › Models › Auto in Main (settings_auto_route.js): one setting of a switch and its routes (Simple optional),
// off until the owner turns it on, against a fake settings server that answers like the real one (a token per key, `changes`, a 409).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import '../modules/settings.js';
import { AUTO_ROUTE_KEY as KEY, autoRouteOf } from '../modules/model_role_values.js';
import { MODEL_ACCOUNTS_KEY } from '../modules/route_editor_primitives.js';
import { forgetSettingRows, readSettings } from '../modules/settings_controls.js';
import { settingsPageFor } from '../modules/settings_pages.js';
import { HAND_WRITTEN } from '../modules/settings_rows.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';

const { contract } = JSON.parse(readFileSync(new URL('./fixtures/onboarding_bootstrap.json', import.meta.url), 'utf8'));
const PAGE = 'models/auto';
const OFF = { enabled: false, evaluator: '', simple: '', routine: '', complex: '' };
const SONNET = 'anthropic@work::claude-sonnet-5-5';  // a metered route, for the evaluator alone
const KEYS = [{ id: 'anthropic', kind: 'anthropic', name: '', enabled: true, configured: true, display: 'Anthropic' },
    { id: 'anthropic@work', kind: 'anthropic', name: 'work', enabled: true, configured: true, display: 'Anthropic · Work' },
    { id: 'openrouter@personal', kind: 'openrouter', name: 'personal', enabled: true, configured: true, display: 'OpenRouter · Personal' }];
const SAVED = { enabled: false, evaluator: 'claudexor::grok=grok-4.7', routine: 'claudexor::codex=gpt-sol', complex: 'claudexor::codex=gpt-astra' };
// `GET /api/model-catalog?view=sources`: the raw subscription sources this computer's engine declares.
const declares = (...ids) => ({ items: [], errors: [], model_sources: ids.map((id) => ({ id, label: id, credentialHarness: id })) });
const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 12) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

function fakeServer(routes, value, connections) {
    const server = { posts: [], answers: [], version: 0, value, connections };
    const token = () => `${KEY}@${server.version}`;
    server.elsewhere = (next) => { server.value = next; server.version += 1; };
    routes.set('/api/settings', async (_url, init = {}) => {
        if (init.method !== 'POST') {
            return response({ OUROBOROS_MODEL: 'claudexor::codex=gpt-main', [MODEL_ACCOUNTS_KEY]: { main: 'studio-01' },
                OPENAI_API_KEY: 'sk-...', OPENROUTER_API_KEY: 'sk-...', ...(server.value === undefined ? {} : { [KEY]: server.value }),
                _meta: { ...(server.connections ? { connections: server.connections } : {}), effects: { [KEY]: 'next_task' }, tokens: { [KEY]: token() }, setup_contract: { scopedModelCatalogs: true, providerProfiles: {}, modelSlots: contract.modelSlots } } });
        }
        const { if_unchanged: precondition, ...settings } = JSON.parse(init.body);
        server.posts.push({ settings, precondition });
        const answer = server.answers.shift();
        if (answer) return answer();
        // As auto_route.normalize_auto_route: a route is a subscription model on this computer's engine, whatever the switch
        // says, or an exact model of an API key for the evaluator.
        if (['evaluator', 'simple', 'routine', 'complex'].some((field) => settings[KEY][field] && !/^claudexor::[^=]+=.+/.test(settings[KEY][field])
            && !(field === 'evaluator' && /^(?:(?:anthropic|openrouter)(?:@[a-z0-9_-]+)?::|(?!openrouter\/)[a-z0-9-]+\/).+/.test(settings[KEY][field]))))
            return response({ saved: false, code: 'auto_route_invalid', error: 'must be a subscription model' }, 400);
        if (precondition?.[KEY] !== token()) return response({ saved: false, code: 'settings_changed_elsewhere', error: `${KEY} changed` }, 409);
        server.elsewhere(settings[KEY]);
        return response({ status: 'saved', changes: { [KEY]: { withheld: 'structure', token: token() } } });
    });
    return server;
}

// What each source lists (`?source_id=`), in the catalog's own row shape.
const LISTED = { grok: ['grok-4.7', 'grok-next', 'gpt-judge'], codex: ['gpt-terra', 'gpt-sol', 'gpt-astra', 'gpt-next', 'gpt-other', 'gpt-third', 'gpt-theirs'] };
const lists = (source) => ({ errors: [], model_sources: [], items: LISTED[source].map((id) => ({ provider_id: 'claudexor', source_id: source, id,
    value: `claudexor::${source}=${id}`, name: id, label: id, credential_profile_id: 'personal' })) });

/** `sources`: the engine's source list, null where it cannot be read; `listed`: the sources whose model list can be;
 *  `connections`: the API keys the settings read names (`_meta.connections`). */
async function open(t, value, path = PAGE, sources = declares('grok', 'codex'), listed = ['grok', 'codex'], connections = undefined) {
    forgetSettingRows();
    const env = setup(t);
    const server = fakeServer(env.routes, value, connections);
    if (sources) env.routes.set('/api/model-catalog?view=sources', async () => response(sources));
    for (const source of listed) env.routes.set(`/api/model-catalog?source_id=${source}`, async () => response(lists(source)));
    const opened = [];
    const container = new NodeStub();
    env.document.body.appendChild(container);  // the pickers find their hosts by id in the document
    const handle = await settingsPageFor(path).mount(container, { path, row: '',
        ctx: { readSettings, openSettings: (to) => { opened.push(to); return true; }, state: { activePage: 'settings', settingsPath: path }, ask: async () => true } });
    await settle();
    t.after(() => handle?.unmount?.());
    const models = () => container.querySelectorAll('[data-model-role-model]');
    const press = async (selector) => { await container.fire('click', { target: container.querySelector(selector) }); await settle(); };
    const sourceOf = (index) => container.querySelectorAll('[data-model-role-source]')[index].querySelectorAll('option');
    const toggle = () => container.querySelector(`[data-setting-row="${KEY}"]`).querySelector('[data-setting-control]');
    return { ...env, server, container, opened, handle, models, press, toggle, sourceOf,
        // A disabled field opens no popup (layout this DOM has none of); the editor's own `input` listener does not read that flag.
        type: async (index, text) => { const input = models()[index]; input.disabled = true; input.value = text; await input.fire('input', { target: input }); await settle(); },
        turn: async (on) => { const input = toggle(); input.checked = on; await container.fire('change', { target: input }); await settle(); },
        said: () => container.querySelector('[data-editor-result]').textContent,
        switchSaid: () => container.querySelector(`[data-setting-row="${KEY}"]`).querySelector('[data-setting-result]').textContent };
}

test('the saved value reads in its one shape; nothing saved, or text that cannot be read, is off', () => {
    for (const settings of [null, {}, { [KEY]: '' }, { [KEY]: 'not json' }, { [KEY]: [] }, { [KEY]: { enabled: 'no', evaluator: 5 } },
        { [KEY]: { enabled: true } }, { [KEY]: { enabled: 'true' } }]) {
        assert.deepEqual(autoRouteOf(settings), OFF, JSON.stringify(settings));  // the runtime runs with Auto off
    }
    assert.equal(autoRouteOf({ [KEY]: { ...SAVED, enabled: 'true' } }).enabled, false, 'only true is on, as the runtime reads it');
    const on = { ...SAVED, enabled: true };
    assert.deepEqual(autoRouteOf({ [KEY]: on }), { ...on, simple: '' }, 'no Simple saved: two tiers');
    assert.deepEqual(autoRouteOf({ [KEY]: JSON.stringify({ ...on, evaluator: ` ${on.evaluator} `, extra: 1 }) }), { ...on, simple: '' });
    const three = { ...on, simple: 'claudexor::codex=gpt-terra' };
    assert.deepEqual(autoRouteOf({ [KEY]: three }), three);
});

test('the page is off by default and says what the evaluator is sent and that the owner’s choice comes first', async (t) => {
    const page = await open(t, undefined);
    assert.equal(page.toggle().checked, false);
    assert.deepEqual(page.server.posts, [], 'opening writes nothing');
    const words = page.container.textContent;
    assert.match(words, /sent only your current request, never the chat history/);
    assert.match(words, /If it cannot choose, Main answers without a paid fallback, or Complex where Main itself is paid; no other evaluator is tried\./);
    assert.match(words, /Off by default: the Main model answers\. A model you choose yourself always comes first\./);
    assert.match(words, /Optional\. Answers only what is self-evident and without risk.*With no model here, the evaluator chooses between Routine and Complex alone\./);
    assert.deepEqual(page.container.querySelectorAll('h4').map((node) => node.textContent), ['Evaluator', 'Simple', 'Routine', 'Complex']);
    assert.equal(new Set(page.models().map((input) => input.id)).size, 4, 'each picker has its own field');
    assert.equal(page.handle.unsaved(), false);
});

test('the saved routes are shown in the shared pickers, without Main’s account or a control the setting cannot hold', async (t) => {
    const page = await open(t, JSON.stringify(SAVED));
    assert.deepEqual(page.models().map((input) => input.getAttribute('value')), ['grok-4.7', '', 'gpt-sol', 'gpt-astra'], 'no Simple saved');
    assert.ok(page.container.querySelectorAll('[data-model-role-account]').every((select) => select.hidden), 'a route alone is stored');
    for (const absent of ['[data-model-local]', '[data-model-role-processing]', '[data-model-role-context]']) assert.equal(page.container.querySelector(absent), null, absent);
});

test('the switch sends the whole value under its token, both ways, and keeps the routes', async (t) => {
    const page = await open(t, SAVED);
    await page.turn(true);
    assert.deepEqual(page.server.posts, [{ settings: { [KEY]: { ...SAVED, enabled: true } }, precondition: { [KEY]: `${KEY}@0` } }]);
    assert.equal(page.switchSaid(), 'Saved · applies to new tasks');
    assert.equal(page.toggle().checked, true);
    await page.turn(false);
    assert.deepEqual(page.server.value, SAVED, 'off again, with the three models as they were');
    assert.equal(page.toggle().checked, false);
});

test('it never turns on without the three required models: nothing is sent and the switch says why', async (t) => {
    for (const value of [undefined, { ...SAVED, complex: '' }]) {
        const page = await open(t, value);
        await page.turn(true);
        assert.deepEqual(page.server.posts, []);
        assert.equal(page.switchSaid(), 'Not saved. Choose and save the Evaluator, Routine and Complex models first.');
        assert.equal(page.toggle().checked, false);
    }
});

test('Save writes the routes together, leaves an empty Simple out and the switch as it is stored', async (t) => {
    const page = await open(t, undefined);
    await page.type(0, 'claudexor::grok=grok-4.7');
    assert.equal(page.handle.unsaved(), true);
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.posts, [], 'two are still missing');
    assert.equal(page.said(), 'Routine: choose a model.');
    await page.type(2, 'claudexor::codex=gpt-sol');
    await page.type(3, 'claudexor::codex=gpt-astra');
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.posts, [{ settings: { [KEY]: SAVED }, precondition: { [KEY]: `${KEY}@0` } }]);
    assert.equal(page.said(), 'Saved · applies to new tasks');
    assert.equal(page.handle.unsaved(), false);
    await page.press('[data-editor-save]');
    assert.equal(page.server.posts.length, 1);
    assert.equal(page.said(), 'Nothing to save.');
    // Turned on meanwhile: a changed route goes with the switch on.
    await page.turn(true);
    await page.type(2, 'claudexor::codex=gpt-next');
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.value, { ...SAVED, enabled: true, routine: 'claudexor::codex=gpt-next' });
});

test('a route changed elsewhere is kept when untouched here, and never overwritten when both changed it', async (t) => {
    const page = await open(t, SAVED);
    await page.type(2, 'claudexor::codex=gpt-next');
    page.server.elsewhere({ ...SAVED, complex: 'claudexor::codex=gpt-other' });
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-next', complex: 'claudexor::codex=gpt-other' });
    await page.type(2, 'claudexor::codex=gpt-third');
    page.server.elsewhere({ ...page.server.value, routine: 'claudexor::codex=gpt-theirs' });
    const sent = page.server.posts.length;
    await page.press('[data-editor-save]');
    assert.equal(page.server.posts.length, sent);
    assert.equal(page.said(), 'Changed on another device. This is the current value.');
    assert.equal(page.models()[2].getAttribute('value'), 'gpt-theirs');
});

test('a route edited while Save is in flight stays as typed and unsaved, and the next Save sends it', async (t) => {
    const page = await open(t, SAVED);
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    page.server.answers.push(async () => {
        await held;
        page.server.elsewhere(page.server.posts.at(-1).settings[KEY]);
        return response({ status: 'saved', changes: { [KEY]: { withheld: 'structure', token: `${KEY}@${page.server.version}` } } });
    });
    await page.type(2, 'claudexor::codex=gpt-next');
    await page.press('[data-editor-save]');
    await page.type(3, 'claudexor::codex=gpt-other');  // while the routine's write is unanswered
    release();
    await settle();
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-next' });
    assert.equal(page.handle.unsaved(), true, 'the later edit was not sent, so it is not called saved');
    assert.match(page.said(), /^Saved.*A change made while saving is not saved yet\.$/);
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-next', complex: 'claudexor::codex=gpt-other' });
    assert.equal(page.handle.unsaved(), false);
});

test('a picker the owner is in is not redrawn under them when a Save lands', async (t) => {
    const page = await open(t, SAVED);
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    page.server.answers.push(async () => {
        await held;
        page.server.elsewhere(page.server.posts.at(-1).settings[KEY]);
        return response({ status: 'saved', changes: { [KEY]: { withheld: 'structure', token: `${KEY}@${page.server.version}` } } });
    });
    await page.type(2, 'claudexor::codex=gpt-next');
    await page.press('[data-editor-save]');
    await page.type(3, 'claudexor::codex=gpt-other');
    const evaluator = page.models()[0];
    evaluator.focus();  // an untouched picker, being read or tabbed through
    release();
    await settle();
    assert.equal(page.models()[0], evaluator, 'the same field, still in place');
    globalThis.document.activeElement = null;
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-next', complex: 'claudexor::codex=gpt-other' });
});

test('a picker the owner was in keeps the value it showed as its baseline, so a change elsewhere is not overwritten from it', async (t) => {
    const page = await open(t, SAVED);
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    page.server.answers.push(async () => {
        await held;
        page.server.elsewhere({ ...SAVED, routine: 'claudexor::codex=gpt-theirs', complex: 'claudexor::codex=gpt-third' });
        return response({ saved: false, code: 'settings_changed_elsewhere', error: `${KEY} changed` }, 409);
    });
    await page.type(2, 'claudexor::codex=gpt-next');
    await page.press('[data-editor-save]');
    page.models()[3].focus();  // Complex, untouched, still shows gpt-astra
    release();
    await settle();
    globalThis.document.activeElement = null;
    await page.type(3, 'claudexor::codex=gpt-astra');  // edited back to the value it showed
    const sent = page.server.posts.length;
    await page.press('[data-editor-save]');
    assert.equal(page.server.posts.length, sent, 'nothing is written over the other device’s Complex');
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-theirs', complex: 'claudexor::codex=gpt-third' });
});

/** Hold the `nth` settings read (0: the next one) after the next write is answered, until the returned release. */
function holdRead(page, nth) {
    const route = page.routes.get('/api/settings');
    let release, posted = false, reads = 0;
    const held = new Promise((resolve) => { release = resolve; });
    page.routes.set('/api/settings', async (url, init = {}) => {
        if (init.method === 'POST') { const answer = await route(url, init); posted = true; return answer; }
        if ((posted || nth < 0) && reads++ === Math.max(nth, 0)) { page.routes.set('/api/settings', route); await held; }
        return route(url, init);
    });
    return release;
}

test('an edit made while a conflict is read back is measured from that conflict, and the next Save sends it', async (t) => {
    const page = await open(t, SAVED);
    page.server.answers.push(() => {
        page.server.elsewhere({ ...SAVED, routine: 'claudexor::codex=gpt-theirs' });
        return response({ saved: false, code: 'settings_changed_elsewhere', error: `${KEY} changed` }, 409);
    });
    await page.type(2, 'claudexor::codex=gpt-next');
    const release = holdRead(page, 1);  // the write's own read after the 409 answers; the page's read after it is held
    await page.press('[data-editor-save]');
    await page.type(2, 'claudexor::codex=gpt-other');
    release();
    await settle();
    assert.equal(page.handle.unsaved(), true);
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-other' });
    assert.equal(page.handle.unsaved(), false);
});

test('Discard puts the saved route back even in the picker the owner returned to', async (t) => {
    const page = await open(t, SAVED);
    await page.type(2, 'claudexor::codex=gpt-next');
    const release = holdRead(page, -1);  // Discard's own read
    await page.press('[data-editor-discard]');
    page.models()[2].focus();
    release();
    await settle();
    globalThis.document.activeElement = null;
    assert.equal(page.models()[2].getAttribute('value'), 'gpt-sol');
    assert.equal(page.handle.unsaved(), false);
});

async function conflictedWhileTyping(t) {  // Routine saved as gpt-next meets gpt-theirs; gpt-other was typed meanwhile
    const page = await open(t, SAVED);
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    page.server.answers.push(async () => {
        await held;
        page.server.elsewhere({ ...SAVED, routine: 'claudexor::codex=gpt-theirs' });
        return response({ saved: false, code: 'settings_changed_elsewhere', error: `${KEY} changed` }, 409);
    });
    await page.type(2, 'claudexor::codex=gpt-next');
    await page.press('[data-editor-save]');
    await page.type(2, 'claudexor::codex=gpt-other');  // typed after the first value was sent
    release();
    await settle();
    assert.equal(page.said(), 'Changed on another device. This is the current value.');
    assert.equal(page.handle.unsaved(), true, 'the later edit is kept, not replaced by the other device’s value');
    return page;
}

test('a route edited again while its Save meets another device’s change stays as typed, and the next Save sends it', async (t) => {
    const page = await conflictedWhileTyping(t);
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-other' }, 'sent, measured from the value then stored');
    assert.equal(page.handle.unsaved(), false);
});

test('that later edit still never overwrites a change made elsewhere after the conflict was read', async (t) => {
    const page = await conflictedWhileTyping(t);
    page.server.elsewhere({ ...SAVED, routine: 'claudexor::codex=gpt-third' });
    const sent = page.server.posts.length;
    await page.press('[data-editor-save]');
    assert.equal(page.server.posts.length, sent, 'nothing is sent over it');
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-third' });
    assert.equal(page.said(), 'Changed on another device. This is the current value.');
});

test('an edit in another picker, still focused when a Save meets a conflict, is kept and is all the next Save sends', async (t) => {
    const page = await open(t, SAVED);
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    page.server.answers.push(async () => {
        await held;
        page.server.elsewhere({ ...SAVED, routine: 'claudexor::codex=gpt-theirs' });
        return response({ saved: false, code: 'settings_changed_elsewhere', error: `${KEY} changed` }, 409);
    });
    await page.type(2, 'claudexor::codex=gpt-next');
    await page.press('[data-editor-save]');
    await page.type(3, 'claudexor::codex=gpt-other');
    page.models()[3].focus();  // the owner is still typing there when the conflict comes back
    release();
    await settle();
    assert.equal(page.handle.unsaved(), true);
    globalThis.document.activeElement = null;
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-theirs', complex: 'claudexor::codex=gpt-other' },
        'the Routine the conflict gave up is not sent again; the other device’s value stays');
    assert.equal(page.handle.unsaved(), false);
});

test('the server’s refusals are said: a stale token, and a server that does not write this setting', async (t) => {
    const page = await open(t, SAVED);
    page.server.answers.push(() => { page.server.elsewhere({ ...SAVED }); return response({ saved: false, code: 'settings_changed_elsewhere', error: 'changed' }, 409); });
    await page.turn(true);
    assert.equal(page.switchSaid(), 'Changed on another device. This is the current value.');
    assert.equal(page.toggle().checked, false);
    page.server.answers.push(() => response({ status: 'saved', ignored_keys: { [KEY]: 'not known' } }));
    await page.type(0, 'claudexor::grok=gpt-judge');
    await page.press('[data-editor-save]');
    assert.equal(page.said(), 'Not saved. This setting is not changed from here.');
    assert.equal(page.handle.unsaved(), true, 'the typed model stays');
});

test('a model on another computer is refused before anything is sent; Discard puts the saved routes back', async (t) => {
    const page = await open(t, SAVED);
    await page.type(3, 'claudexor@studio::codex=gpt-big');
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.posts, []);
    assert.match(page.said(), /^Complex: Auto in Main does not use models on another computer/);
    await page.press('[data-editor-discard]');
    assert.equal(page.handle.unsaved(), false);
    assert.equal(page.models()[3].getAttribute('value'), 'gpt-astra');
    assert.equal(page.container.querySelector('[data-editor-discard]').hidden, true);
});

test('an answering picker offers the subscription sources the engine declares and nothing else, and no picker chooses one itself', async (t) => {
    const page = await open(t, undefined, PAGE, declares('grok', 'codex'));
    for (const index of [0, 1, 2, 3]) {
        const [first, ...rest] = page.sourceOf(index);
        assert.deepEqual([first.textContent, first.disabled, first.hasAttribute('selected')], ['Choose a source', true, true]);
        if (index) assert.deepEqual(rest.map((option) => [option.getAttribute('value'), option.disabled]), [['subscription:grok', false], ['subscription:codex', false]]);
    }
    assert.deepEqual(page.calls.filter((url) => String(url).includes('provider_id=')), [], 'no key’s catalog is read');
    await page.type(0, 'gpt-by-key');
    await page.type(2, 'claudexor::codex=gpt-sol');
    await page.type(3, 'claudexor::codex=gpt-astra');
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.posts, []);
    assert.match(page.said(), /^Evaluator: choose one exact OpenRouter model/);
});

test('the Evaluator alone also offers the API keys that can send, and says who pays', async (t) => {
    const page = await open(t, SAVED, PAGE, undefined, undefined, KEYS);
    // What the owner can select: an empty route's disabled placeholder carries its default reading and offers nothing.
    const offered = (index) => page.sourceOf(index).filter((option) => !option.disabled).map((option) => option.getAttribute('value')).filter(Boolean);
    for (const value of ['subscription:grok', 'subscription:codex', 'api:anthropic', 'api:anthropic@work', 'api:openrouter@personal']) assert.ok(offered(0).includes(value), value);
    for (const index of [1, 2, 3]) assert.ok(!offered(index).some((value) => value.startsWith('api:')), `picker ${index} pays by no key`);
    await page.type(0, SONNET);
    assert.equal(page.container.querySelector('[data-model-role-status]').textContent, 'Every judged request is paid from this key. Answers stay on subscriptions.');
    await page.press('[data-editor-save]');
    assert.equal(page.said(), 'Saved · applies to new tasks');
    assert.deepEqual(page.server.value, { ...SAVED, evaluator: SONNET });
    await page.turn(true);
    assert.deepEqual(page.server.value, { ...SAVED, evaluator: SONNET, enabled: true });
    for (const route of ['openrouter@personal::x-ai/grok-4.7', 'openrouter@personal::openai/gpt-6-luna']) {
        await page.type(0, route);
        await page.press('[data-editor-save]');
        assert.equal(page.server.value.evaluator, route);
    }
});

test('no other metered route is saved: a router, a removed key, or an answering model', async (t) => {
    for (const [index, route, says] of [
        [0, 'openrouter@personal::openrouter/auto', /^Evaluator: choose one exact OpenRouter model/],
        [0, 'anthropic@gone::claude-sonnet-5-5', /^Evaluator: This key was removed in Accounts/],
        [2, SONNET, /^Routine: Auto in Main uses only this computer’s subscription models\./],
        [3, SONNET, /^Complex: Auto in Main uses only this computer’s subscription models\./],
    ]) {
        const page = await open(t, SAVED, PAGE, undefined, undefined, KEYS);
        await page.type(index, route);
        await page.press('[data-editor-save]');
        assert.match(page.said(), says, route);
        assert.deepEqual(page.server.posts, [], route);
    }
});

test('an Evaluator whose key was removed or turned off stays shown and said, and Auto is not turned on with it', async (t) => {
    const saved = { ...SAVED, evaluator: SONNET };
    for (const [connections, state, says] of [
        [[], 'removed', /This key was removed in Accounts; nothing is sent through it\./],
        [[{ ...KEYS[1], enabled: false }], 'off', /This key is turned off in Accounts; nothing is sent through it\./],
    ]) {
        const page = await open(t, saved, PAGE, undefined, undefined, connections);
        const kept = page.sourceOf(0).find((option) => option.getAttribute('value') === 'api:anthropic@work');
        assert.ok(kept.hasAttribute('selected') && kept.textContent.endsWith(`(${state})`), kept.textContent);
        assert.match(page.container.querySelector('[data-model-role-status]').textContent, says);
        await page.turn(true);
        assert.match(page.switchSaid(), says);
        assert.deepEqual(page.server.posts, []);
        await page.type(2, 'claudexor::codex=gpt-next');
        await page.press('[data-editor-save]');
        assert.deepEqual(page.server.value, { ...saved, routine: 'claudexor::codex=gpt-next' }, 'another route still saves');
    }
});

test('a saved route Auto cannot use stays shown and named, and is never turned on or saved again', async (t) => {
    const old = { ...SAVED, routine: 'openai::gpt-old' };
    const page = await open(t, old, PAGE, declares('grok', 'codex'));
    const [first, ...rest] = page.sourceOf(2);
    assert.match(first.textContent, / · not available in Auto$/);
    assert.deepEqual([first.disabled, first.hasAttribute('selected'), rest.length], [true, true, 2]);
    assert.equal(page.models()[2].getAttribute('value'), 'gpt-old');
    await page.turn(true);
    assert.match(page.switchSaid(), /^Not saved\. Routine: Auto in Main uses only this computer’s subscription models/);
    await page.type(0, 'claudexor::grok=grok-next');
    await page.press('[data-editor-save]');
    assert.match(page.said(), /^Routine: Auto in Main uses only/);
    assert.deepEqual(page.server.posts, []);
    assert.deepEqual(page.server.value, old);
    await page.type(2, 'claudexor::codex=gpt-sol');
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.value, { ...SAVED, evaluator: 'claudexor::grok=grok-next' });
});

test('a source the engine does not declare is said under its field: kept where saved, refused as a new choice', async (t) => {
    const page = await open(t, SAVED, PAGE, declares('codex'));
    assert.match(page.container.querySelector('[data-model-role-status]').textContent, /engine does not offer this source, so Auto cannot choose: Main answers without a paid fallback, or Complex where Main itself is paid/);
    await page.type(2, 'claudexor::codex=gpt-next');
    await page.press('[data-editor-save]');
    assert.deepEqual(page.server.value, { ...SAVED, routine: 'claudexor::codex=gpt-next' }, 'the evaluator is not replaced');
    await page.type(3, 'claudexor::claude=sonnet');
    await page.press('[data-editor-save]');
    assert.match(page.said(), /^Complex: This computer’s engine does not offer this source/);
    assert.equal(page.server.posts.length, 1);
});

test('a new choice is refused while a list that would confirm it is unread, or does not name it', async (t) => {
    for (const [sources, listed, typed, says] of [
        [null, ['grok', 'codex'], 'gpt-next', /^Routine: the list of subscription sources is not read/],
        [undefined, ['grok'], 'gpt-next', /^Routine: this model is not confirmed by its source’s list/],
        [undefined, undefined, 'gpt-made-up', /^Routine: this model is not confirmed by its source’s list/],
    ]) {
        const page = await open(t, SAVED, PAGE, sources, listed);
        await page.type(2, `claudexor::codex=${typed}`);
        await page.press('[data-editor-save]');
        assert.match(page.said(), says);
        assert.deepEqual(page.server.posts, []);
        assert.deepEqual(page.server.value, SAVED);
        assert.equal(page.handle.unsaved(), true, 'the typed model stays');
    }
});

test('Simple is optional: a model there is saved with the routes, and emptying it returns to two tiers', async (t) => {
    const page = await open(t, SAVED);
    await page.turn(true);
    assert.deepEqual(page.server.value, { ...SAVED, enabled: true }, 'on without Simple');
    await page.type(1, 'claudexor::codex=gpt-terra');
    await page.press('[data-editor-save]');
    assert.equal(page.said(), 'Saved · applies to new tasks');
    assert.deepEqual(page.server.value, { ...SAVED, enabled: true, simple: 'claudexor::codex=gpt-terra' });
    assert.equal(page.models()[1].getAttribute('value'), 'gpt-terra');
    await page.turn(false);
    assert.deepEqual(page.server.value, { ...SAVED, simple: 'claudexor::codex=gpt-terra' }, 'the switch keeps Simple too');
    await page.type(1, '');
    await page.press('[data-editor-save]');
    assert.equal(page.said(), 'Saved · applies to new tasks');
    assert.deepEqual(page.server.value, SAVED, 'an empty Simple is not sent');
    await page.type(1, 'claudexor@studio::codex=gpt-big');
    await page.press('[data-editor-save]');
    assert.match(page.said(), /^Simple: Auto in Main does not use models on another computer/);
    assert.deepEqual(page.server.value, SAVED);
});

test('the Models list says whether Auto is on and opens its page', async (t) => {
    const row = HAND_WRITTEN.find((entry) => entry.id === 'models:auto');
    assert.deepEqual([row.keys, row.page], [[KEY], 'models']);
    for (const [value, word] of [[undefined, 'Off'], [{ ...SAVED, enabled: true }, 'On']]) {
        const page = await open(t, value, 'models');
        const door = page.container.querySelector('[data-setting-row="models:auto"]');
        assert.equal(door.querySelector('[data-row-value]').textContent, word);
        await page.press('[data-setting-row="models:auto"]');
        assert.deepEqual(page.opened, [PAGE]);
    }
});
