// The onboarding wizard boots and renders under a bare DOM stand-in.
//
// The wizard is an IIFE: importing the module runs `render()` once, and the
// save path runs it again before the completion POST. The dead call that
// stranded every fresh desktop install on "Saving..." (issues #557/#607)
// lived at the END of `render()` — the first paint succeeded because the DOM
// was already written, so nothing short of executing the function saw the
// ReferenceError. This test executes it: a Proxy stands in for `document` and
// `window` (every element exists, every method is a no-op, every value is
// inert), so the only way the import can throw is a real defect in the
// module's own code — an undeclared name, a bad destructure, a null
// dereference on state the wizard itself owns.
//
// This is the runtime half of the class gate; `no_undef.test.js` is the static
// half (it sees every module and every path, this sees the wizard's boot path
// with real control flow).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { overlaid } from './helpers/overlay_page.js';
import { accessEditorDom } from './helpers/subagents_editor.js';

// The SAME bootstrap the server injects into the page (`build_setup_bootstrap`
// on an empty settings document); tests/test_onboarding_wizard.py pins the
// fixture byte-for-byte against the live Python contract, so the wizard here
// walks the real step order with the real field lists.
const BOOTSTRAP = JSON.parse(readFileSync(
    new URL('./fixtures/onboarding_bootstrap.json', import.meta.url), 'utf8',
));
// Reads that write nothing: the language list and the Summary's starter skills list.
const PASSIVE_READS = new Set(['GET /api/ui/i18n', 'GET /api/onboarding/starter-skills']);

function inertElement() {
    const listeners = new Map();
    const target = {
        innerHTML: '', textContent: '', value: '', hidden: false, disabled: false, checked: false,
        dataset: {}, style: { setProperty() {} }, classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
        children: [], childNodes: [], attributes: [], firstElementChild: null,
        addEventListener(type, fn) { listeners.set(type, fn); },
        removeEventListener() {},
        dispatchEvent() { return true; },
        // Test-side: run the LAST listener bound for `type` (the wizard rebinds
        // on every render), the way a click would.
        fire(type, event = {}) { const fn = listeners.get(type); if (fn) fn(event); },
        setAttribute() {}, removeAttribute() {}, getAttribute: () => null, hasAttribute: () => false,
        appendChild: (c) => c, removeChild: (c) => c, replaceChildren() {}, insertBefore: (c) => c,
        querySelector: () => inertElement(), querySelectorAll: () => [], closest: () => null,
        contains: () => false, focus() {}, blur() {}, click() {}, scrollIntoView() {},
        getBoundingClientRect: () => ({ top: 0, left: 0, width: 0, height: 0, right: 0, bottom: 0 }),
        matches: () => false, remove() {},
    };
    return new Proxy(target, {
        get(obj, prop) {
            if (prop in obj) return obj[prop];
            if (typeof prop === 'symbol') return undefined;
            // Unknown property: a callable that also behaves like an inert element.
            return Object.assign(() => inertElement(), { then: undefined });
        },
        set(obj, prop, value) { obj[prop] = value; return true; },
    });
}

function inertDocument() {
    const doc = inertElement();
    const byId = new Map();
    doc.body = inertElement();
    doc.documentElement = inertElement();
    doc.head = inertElement();
    // One element per id, so a listener the wizard binds is the one a test fires.
    doc.getElementById = (id) => {
        if (!byId.has(id)) byId.set(id, inertElement());
        return byId.get(id);
    };
    const root = doc.getElementById('root');
    const error = inertElement();
    error.firstElementChild = inertElement(); // the mounted scrolling tray contains the live status text
    root.querySelector = (selector) => selector === '.wizard-error' ? error : inertElement();
    const localModes = BOOTSTRAP.contract.localRoutingModes.map(({ value }) => {
        const button = inertElement();
        button.getAttribute = (key) => key === 'data-local-mode' ? value : null;
        return button;
    });
    root.querySelectorAll = (selector) => selector === '[data-local-mode]' ? localModes : [];
    doc.createElement = () => inertElement();
    doc.createTextNode = (text) => ({ textContent: String(text) });
    doc.createDocumentFragment = () => inertElement();
    doc.activeElement = null;
    doc.readyState = 'complete';
    doc.cookie = '';
    doc.title = '';
    return doc;
}

// Import the wizard once under the stand-ins (cache-busting query on the
// import URL — an ES module is evaluated once per URL) and keep them installed
// while `body` drives it; the exact prior descriptors are restored afterwards.
async function withWizard(bootstrap, query, body, {
    fetch, location, prepare, intervals, setInterval = (fn) => { intervals?.push(fn); return 0; },
} = {}) {
    const doc = inertDocument();
    prepare?.(doc);  // stand-ins a step binds at import time (its choice buttons, a held note)
    const listeners = new Map();
    const win = new Proxy({
        document: doc,
        location: location || { origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', hash: '', pathname: '/onboarding' },
        navigator: { userAgent: 'node', platform: 'node', clipboard: { writeText: async () => {} } },
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        __OURO_ONBOARDING_BOOTSTRAP__: bootstrap,
        addEventListener(type, listener) { listeners.set(listener, type); },
        removeEventListener(type, listener) { listeners.delete(listener); },
        dispatchEvent(event) { for (const [listener, type] of [...listeners]) if (type === event.type) listener(event); return true; },
        // A test that drives a poll itself gets its callbacks (`intervals`, or its own `setInterval`); none fires by itself.
        setTimeout: () => 0, clearTimeout() {}, setInterval, clearInterval() {},
        requestAnimationFrame: (fn) => setTimeout(fn, 0), getComputedStyle: () => ({}),
        matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
        fetch: fetch || (async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => '' })),
        open() {}, scrollTo() {}, parent: null, pywebview: undefined,
    }, {
        get(obj, prop) { return prop in obj ? obj[prop] : undefined; },
        set(obj, prop, value) { obj[prop] = value; return true; },
    });
    doc.defaultView = win;
    // Node 22+ exposes some Web IDL globals (`navigator`) as getter-only
    // properties: a plain assignment throws before the wizard is imported.
    // Install every stand-in through defineProperty and restore the exact
    // prior descriptor afterwards, so the smoke runs the same on every Node
    // CI pins.
    const installed = {};
    const install = (name, value) => {
        installed[name] = Object.getOwnPropertyDescriptor(globalThis, name);
        Object.defineProperty(globalThis, name, { configurable: true, writable: true, value });
    };
    install('document', doc);
    install('window', win);
    install('navigator', win.navigator);
    install('localStorage', win.localStorage);
    install('location', win.location);
    install('fetch', win.fetch);
    install('requestAnimationFrame', win.requestAnimationFrame);
    install('setTimeout', win.setTimeout);
    install('setInterval', win.setInterval);
    install('clearTimeout', win.clearTimeout);
    install('clearInterval', win.clearInterval);
    install('ResizeObserver', class { observe() {} disconnect() {} });
    try {
        // A ReferenceError here is the exact failure that shipped in 6.113.3–6.114.0.
        await import(`../modules/onboarding_wizard.js?${query}`);
        await body({ doc, win });
    } finally {
        for (const [listener, type] of listeners) {
            if (type === 'pagehide') listener({ persisted: false });
        }
        assert.ok(![...listeners.values()].includes('ouro:language-changed'), 'leaving the page drops its language listener');
        for (const [name, descriptor] of Object.entries(installed)) {
            if (descriptor) Object.defineProperty(globalThis, name, descriptor);
            else delete globalThis[name];
        }
    }
}

test('setup compares endpoint choices on just the connection the role uses', async () => {
    const { setupCapabilityHold } = await import('../modules/onboarding_catalog.js');
    const held = (source, draft, saved) => Boolean(setupCapabilityHold({ model: source + '::m' }, draft, saved, ''));
    for (const [kind, key, field, a, b] of [
        ['openai-compatible', 'OPENAI_COMPATIBLE_BASE_URL', 'base_url', 'https://a.test', 'https://b.test'],
        ['cloudru', 'CLOUDRU_FOUNDATION_MODELS_BASE_URL', 'base_url', 'https://a.test', 'https://b.test'],
        ['gigachat', 'GIGACHAT_BASE_URL', 'base_url', 'https://a.test', 'https://b.test'],
        ['minimax', 'MINIMAX_REGION', 'region', 'global_en', 'cn_zh'],
        ['zai', 'ZAI_PLAN', 'plan', 'payg', 'coding'],
        ['openrouter', 'OPENROUTER_BASE_URL', 'base_url', 'https://a.test', 'https://b.test'],
    ]) {
        const settings = (flat, value) => ({ [key]: flat,
            OUROBOROS_CONNECTIONS: [{ kind, name: 'lab', [field]: value, api_key: '***set***', credentials: '***set***' }] });
        const saved = settings(a, a);
        assert.equal(held(kind, settings(b, a), saved), kind !== 'openrouter', kind);
        assert.equal(held(kind, settings(a, b), saved), false, kind);
        assert.equal(held(kind + '@lab', settings(b, a), saved), false, kind);
        assert.equal(held(kind + '@lab', settings(a, b), saved), true, kind);
        assert.equal(held(kind + '@lab', saved, {}), true, kind);
    }
    assert.equal(setupCapabilityHold({ model: 'claudexor::codex=m' }, {}, {}, ''), '');
    const legacy = { OPENAI_BASE_URL: 'https://legacy.test' };
    assert.equal(held('openai-compatible', { OPENAI_COMPATIBLE_BASE_URL: legacy.OPENAI_BASE_URL }, legacy), false);
    assert.equal(held('openai-compatible', { OPENAI_BASE_URL: 'https://other.test' }, legacy), true);
    const typed = { OPENAI_COMPATIBLE_BASE_URL: 'https://typed.test' };
    assert.equal(held('openai-compatible', typed, { ...typed, ...legacy }), false);
    assert.equal(held('openai', {}, legacy), true);
    assert.equal(held('openai', { OPENAI_API_SURFACE: 'responses' }, {}), false);
    const named = { OUROBOROS_CONNECTIONS: [{ kind: 'openai', name: 'lab', api_key: '***set***' }] };
    assert.equal(held('openai@lab', named, { ...named, ...legacy }), false);
    for (const kind of ['deepseek', 'anthropic', 'openrouter'])
        assert.equal(held(kind, {}, legacy), false, kind);
});

test('setup waits for a named connection whose key first appears in the draft', async () => {
    const { setupCapabilityHold } = await import('../modules/onboarding_catalog.js');
    const settings = api_key => ({ OUROBOROS_CONNECTIONS: [{ kind: 'openai', name: 'lab', api_key }] });
    const ready = settings('***set***'), empty = settings('');
    const binding = { model: 'openai@lab::m' };
    assert.ok(setupCapabilityHold(binding, ready, {}, ''));
    assert.ok(setupCapabilityHold(binding, ready, empty, ''));
    assert.ok(setupCapabilityHold(binding, empty, ready, ''));
    assert.equal(setupCapabilityHold(binding, settings('fixture-replacement'), ready, ''), '');
});

const stoppedSettingsApplication = status => ({
    status, pending_keys: [], unknown_keys: [],
    summary: 'Local model settings are not applied to a ready model. Use the local model controls to start it.',
});

test('local capability needs a saved artifact and a known runtime identity', async () => {
    const { setupCapabilityHold, localCapabilityHold } = await import('../modules/onboarding_catalog.js');
    const saved = { LOCAL_MODEL_SOURCE: 'repo/gguf', LOCAL_MODEL_FILENAME: 'B.gguf', LOCAL_MODEL_PORT: 8000 };
    const ready = { status: 'ready', pending_keys: [], unknown_keys: [] };
    const held = (status, app, draft = saved, initial = saved) => setupCapabilityHold({ model: 'local', local: true },
        draft, initial, localCapabilityHold({ status, settings_application: app }));
    for (const status of ['offline', 'error']) {
        const app = stoppedSettingsApplication(status);
        assert.equal(held(status, app), '');
        assert.ok(held(status));
        assert.ok(held(status, ready));
        assert.ok(held(status, { ...app, status: undefined }));
        for (const key of ['pending_keys', 'unknown_keys']) {
            assert.ok(held(status, { ...app, [key]: undefined }));
            assert.ok(held(status, { ...app, [key]: ['LOCAL_MODEL_PORT'] }));
        }
    }
    for (const status of [undefined, 'loading', 'downloading']) assert.ok(held(status, { ...ready, status }));
    assert.equal(held('ready', ready), '');
    for (const key of ['pending_keys', 'unknown_keys']) {
        assert.ok(held('ready', { ...ready, [key]: undefined }));
        for (const setting of ['LOCAL_MODEL_SOURCE', 'LOCAL_MODEL_FILENAME', 'LOCAL_MODEL_PORT'])
            assert.ok(held('ready', { ...ready, [key]: [setting] }));
        assert.equal(held('ready', { ...ready, [key]: ['LOCAL_MODEL_N_GPU_LAYERS'] }), '');
    }
    assert.match(held('ready', { ...ready, pending_keys: ['LOCAL_MODEL_FILENAME'],
        summary: 'Stop the old file, then start the saved model.' }), /Stop the old file/);
    for (const patch of [{ LOCAL_MODEL_SOURCE: 'other/gguf' }, { LOCAL_MODEL_FILENAME: 'A.gguf' }, { LOCAL_MODEL_PORT: 8001 }])
        assert.ok(held('ready', ready, { ...saved, ...patch }));
    const offline = stoppedSettingsApplication('offline');
    assert.ok(held('offline', offline, { LOCAL_MODEL_SOURCE: 'repo/gguf' }, { LOCAL_MODEL_SOURCE: 'repo/gguf' }));
    const path = { LOCAL_MODEL_SOURCE: '/models/B.gguf' };
    assert.equal(held('offline', offline, { ...path, LOCAL_MODEL_FILENAME: 'unused.gguf' }, path), '');
});

// One import per step: the wizard renders `stepOrder[0]` at boot, so the
// bootstrap is rotated to put each step first and every step's renderer
// executes, the summary/save re-render included — the surface #557/#607
// actually broke on.
for (const [index, step] of BOOTSTRAP.stepOrder.entries()) {
test(`importing the onboarding wizard renders the '${step}' step without throwing`, async () => {
    const rotated = { ...BOOTSTRAP, stepOrder: [...BOOTSTRAP.stepOrder.slice(index), ...BOOTSTRAP.stepOrder.slice(0, index)] };
    await withWizard(rotated, `step=${index}`, () => {});
    assert.ok(true);
});
}

test('the setup contract renders the four Access choices and no review-mode choice', async () => {
    const reviewIndex = BOOTSTRAP.stepOrder.indexOf('review_mode');
    const bootstrap = {
        ...BOOTSTRAP,
        stepOrder: [...BOOTSTRAP.stepOrder.slice(reviewIndex), ...BOOTSTRAP.stepOrder.slice(0, reviewIndex)],
    };
    await withWizard(bootstrap, 'cyber-pro-grid', async ({ doc }) => {
        const html = doc.getElementById('root').innerHTML;
        assert.match(html, /wizard-choice-grid four/);
        assert.match(html, /data-runtime-mode="cyber_pro"[\s\S]*Cyber Pro/);
        assert.doesNotMatch(html, /data-review-mode|Blocking|Advisory/);
    });
});

// IMPL_SPEC §5, verbatim: what a Reviewer tick means per Access.
const TICK = {
    advisory: 'Counts when chosen: for each check Ouroboros asks one, several or all reviewers and writes why; it never skips a check that is owed.',
    cyber_pro: 'Trusted to judge: Ouroboros decides whom to ask, if anyone; reviews inform and never block.',
};

test('the Access step says what a Reviewer tick means under the chosen Access, repainted in place', async () => {
    const reviewIndex = BOOTSTRAP.stepOrder.indexOf('review_mode');
    const bootstrap = {
        ...BOOTSTRAP,
        stepOrder: [...BOOTSTRAP.stepOrder.slice(reviewIndex), ...BOOTSTRAP.stepOrder.slice(0, reviewIndex)],
        initialState: {
            ...BOOTSTRAP.initialState, runtimeMode: 'advanced',
            availableSubagents: { enabled: true, items: [{ subagent_id: 'reviewer_one', review_eligible: true,
                recommended_use: 'Reviews changes.', route: { kind: 'api_model', target_id: 'openai/gpt-5.6-luna' } }] },
        },
    };
    const note = { textContent: '' };  // the held node: a choice never rebuilds the step
    const choices = (attribute, values) => values.map((value) => {
        const button = inertElement();
        button.getAttribute = (key) => (key === attribute ? value : null);
        return button;
    });
    const access = choices('data-runtime-mode', ['light', 'advanced', 'pro', 'cyber_pro']);
    const lead = 'Reviewers: 1 — the rows marked Reviewer under Models → Available subagents. ';
    const prepare = (doc) => {
        const root = doc.getElementById('root');
        const others = root.querySelectorAll;
        const query = root.querySelector;
        root.querySelector = (selector) => (selector === '[data-reviewers-note]' ? note : query(selector));
        root.querySelectorAll = (selector) => ({ '[data-runtime-mode]': access }[selector] || others(selector));
    };
    await withWizard(bootstrap, 'reviewers-note', async ({ doc }) => {
        const html = doc.getElementById('root').innerHTML;
        assert.ok(html.includes(`data-reviewers-note>${lead}${TICK.advisory}</div>`), html.match(/data-reviewers-note>[^<]*/)?.[0]);
        assert.doesNotMatch(html, /each of them reviews every change|composes the panel from them/);
        access[3].fire('click');  // Cyber Pro Access: Ouroboros decides whom to ask
        assert.equal(note.textContent, lead + TICK.cyber_pro);
        access[1].fire('click');
        assert.equal(note.textContent, lead + TICK.advisory);
    }, { prepare });
});

// The Access note's two states by their words, whatever the punctuation.
const UNREAD_NOTE = /reviewers will be prepared from your connected access/i;
const ZERO_NOTE = /main model reviews alone/i;
const accessNote = (doc) => doc.getElementById('root').innerHTML.match(/data-reviewers-note>([^<]*)</)?.[1] || '';

// A list not read yet is no zero; a read empty one, Off too, is the list Start saves (`keeps_posted`): Main reviews alone.
test('the Access note tells a list not read yet from an empty one', async () => {
    const reviewIndex = BOOTSTRAP.stepOrder.indexOf('review_mode');
    const stepOrder = [...BOOTSTRAP.stepOrder.slice(reviewIndex), ...BOOTSTRAP.stepOrder.slice(0, reviewIndex)];
    for (const [query, availableSubagents, said] of [['unread', null, UNREAD_NOTE],
        ['empty', { enabled: true, items: [] }, ZERO_NOTE], ['empty-off', { enabled: false, items: [] }, ZERO_NOTE],
        ['disabled', { enabled: true, items: [{ subagent_id: 'reviewer_one', review_eligible: true, enabled: false,
            recommended_use: 'Reviews changes.', route: { kind: 'api_model', target_id: 'openai/gpt-5.6-luna' } }] }, ZERO_NOTE]]) {
        const bootstrap = { ...BOOTSTRAP, stepOrder, initialState: { ...BOOTSTRAP.initialState, availableSubagents } };
        await withWizard(bootstrap, `reviewers-note-${query}`, async ({ doc }) => {
            assert.match(accessNote(doc), said, query);
            if (said === ZERO_NOTE) assert.match(accessNote(doc), /enable an agent.*Reviewer.*Available subagents/i);
            assert.doesNotMatch(accessNote(doc), said === ZERO_NOTE ? UNREAD_NOTE : ZERO_NOTE, query);
        });
    }
});

// Access may open before the preview answers: the note says the list is still to come, and the late answer repaints
// the held note in place (no rebuilt step), here with an empty list.
test('a late preview repaints the Access note from a list to come to its zero', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const held = [];
    const reply = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) });
    const fetch = async (url, init = {}) => {
        if (String(url) === '/api/model-catalog?view=sources' || String(url).startsWith('/api/onboarding/model-catalog')) return reply(subscription.catalog);
        if (String(url) === '/api/claudexor/status') return reply(subscription.status);
        if (String(url) !== '/api/onboarding/subagents/preview') return reply({});
        const payload = JSON.parse(init.body);
        const body = { ok: true, available_subagents: { enabled: true, items: [] },
            model_settings: Object.fromEntries(Object.keys(subscription.preview.model_settings).map((key) => [key, payload[key]])) };
        return new Promise((resolve) => held.push(() => resolve(reply(body))));
    };
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const note = { textContent: '' };
    const prepare = (doc) => {
        const root = doc.getElementById('root');
        const query = root.querySelector;
        root.querySelector = (selector) => (selector === '[data-reviewers-note]' ? note : query(selector));
    };
    const bootstrap = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, mainModel: 'claudexor::codex=gpt-test',
        fallbackModel: '', automaticModels: [] } };
    await withWizard(bootstrap, 'reviewers-note-late', async ({ doc }) => {
        await settle();
        for (let next = 0; next < 2; next += 1) {   // Accounts → Models → Access, the preview held all the way
            doc.getElementById('next-btn').fire('click');
            await settle();
        }
        assert.ok(held.length > 0, 'the preview is still out');
        assert.match(accessNote(doc), UNREAD_NOTE);
        assert.match(note.textContent, UNREAD_NOTE);
        assert.doesNotMatch(note.textContent, ZERO_NOTE);
        for (let round = 0; round < 3 && held.length; round += 1) {
            held.splice(0).forEach((release) => release());
            await settle();
        }
        assert.match(note.textContent, ZERO_NOTE);
        assert.doesNotMatch(note.textContent, UNREAD_NOTE);
    }, { fetch, prepare });
});

for (const authored of [false, true]) test(`Kimi Code wizard Finish ${authored ? 'keeps the chosen' : 'drops the proposed'} fallback`, { timeout: 3000 }, async () => {
    const route = 'openai-compatible@membership::k3.1-pro';
    const fallback = authored ? 'openrouter::fixture/owner-fallback' : BOOTSTRAP.initialState.fallbackModel;
    const bootstrap = { ...BOOTSTRAP, stepOrder: ['models', 'summary'], initialState: { ...BOOTSTRAP.initialState,
        connections: [{ kind: 'openai-compatible', name: 'membership', profile: 'kimi-code',
            base_url: 'https://api.kimi.ai/coding/v1', api_key: 'fixture-membership-only' }],
        openrouterKey: 'fixture-router-not-a-secret', mainModel: route, fallbackModel: fallback,
        automaticModels: authored ? [] : ['fallbackModel'] } };
    let submit, complete;
    const submitted = new Promise((resolve) => { submit = resolve; });
    const completed = new Promise((resolve) => { complete = resolve; });
    const location = { origin: 'http://127.0.0.1:8765', replace: complete };
    const fetch = async (url, init) => {
        const path = String(url);
        const finishing = path === '/api/onboarding/complete';
        if (finishing) submit(JSON.parse(init.body));
        const body = finishing ? { ok: true, runtime_mode: 'advanced', restart_required: false } : { items: [], model_sources: [], errors: [] };
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    await withWizard(bootstrap, `kimi-finish=${authored}`, async ({ doc }) => {
        doc.getElementById('next-btn').fire('click');  // Models → Summary
        assert.match(doc.getElementById('root').innerHTML, /Start Ouroboros/);
        doc.getElementById('next-btn').fire('click');
        const body = await submitted;
        assert.equal(body.OUROBOROS_MODEL, route);
        assert.equal(body.OUROBOROS_MODEL_FALLBACKS, authored ? fallback : '');
        await completed;
    }, { fetch, location });
});

test('wizard renders and submits the edited owner draft on Finish', { timeout: 3000 }, async () => {
    // Keep the real contract and input handlers: only start at the model step,
    // after provider access, so this regression needs no subscription service.
    const modelIndex = BOOTSTRAP.stepOrder.indexOf('models');
    const bootstrap = {
        ...BOOTSTRAP,
        stepOrder: [...BOOTSTRAP.stepOrder.slice(modelIndex), ...BOOTSTRAP.stepOrder.slice(0, modelIndex)],
        initialState: {
            ...BOOTSTRAP.initialState,
            openrouterKey: 'test-key-not-a-secret',
        },
    };
    const modelInputs = {
        'main-model': 'test/owner-main',
        'light-model': 'test/owner-light',
        'vision-model': 'test/owner-vision',
        'consciousness-model': 'test/owner-consciousness',
        'fallback-model': 'test/owner-fallback',
    };
    const requests = [];
    const replaced = [];
    let recordSubmission;
    const submitted = new Promise((resolve) => { recordSubmission = resolve; });
    let returnReceipt;
    const response = new Promise((resolve) => { returnReceipt = resolve; });
    let recordCompletion;
    const completed = new Promise((resolve) => { recordCompletion = resolve; });
    const catalogReads = [];
    const fetch = (url, init) => {
        // The Models step reads the catalog of the draft's own access: the key typed here, which no saved file holds.
        if (String(url).startsWith('/api/onboarding/model-catalog')) {
            catalogReads.push(JSON.parse(init.body));
            const body = { items: [], model_sources: [], errors: [] };
            return Promise.resolve({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) });
        }
        requests.push({ url, method: init.method, body: JSON.parse(init.body) });
        recordSubmission();
        return response;
    };
    const location = {
        origin: 'http://127.0.0.1:8765',
        replace(href) { replaced.push(href); recordCompletion(); },
    };

    await withWizard(bootstrap, 'save=owner-draft', async ({ doc }) => {
        for (const [id, value] of Object.entries(modelInputs)) {
            const input = doc.getElementById(id);
            input.value = value;
            input.fire('input');
        }
        doc.getElementById('next-btn').fire('click');   // Models → Access.
        const access = doc.getElementById('root').innerHTML;  // the access step in a person's words
        assert.match(access, /How far Ouroboros reaches into its own code and this computer\./);
        assert.match(access, /Folder of your own skills \(optional\)/);
        doc.getElementById('next-btn').fire('click');   // Access → Consciousness: the switch starts on (no state yet).
        assert.match(doc.getElementById('root').innerHTML, /data-consciousness-choice="on" aria-pressed="true"/);
        doc.getElementById('next-btn').fire('click');   // Consciousness → Skills: the step's own list (owner 2026-11-21).
        assert.match(doc.getElementById('root').innerHTML, /<h2 class="step-title">Skills<\/h2>[\s\S]*data-starter-skills="step"/);
        doc.getElementById('next-btn').fire('click');   // Skills → budget.
        for (const [id, value] of [['total-budget', '15.5'], ['per-task-budget', '5.25']]) {
            const input = doc.getElementById(id);
            input.value = value;
            input.fire('input');
        }
        doc.getElementById('next-btn').fire('click');   // Budget → summary.
        assert.match(doc.getElementById('root').innerHTML, /Start Ouroboros/);
        assert.match(doc.getElementById('root').innerHTML, />Access level</, 'the summary names the access level as the step does');
        doc.getElementById('next-btn').fire('click');
        await submitted;
        assert.deepEqual(catalogReads.map((draft) => draft.OPENROUTER_API_KEY), ['test-key-not-a-secret'],
            'one catalog read for the draft\'s access, carrying its key');
        assert.equal(requests.length, 1);
        assert.equal(requests[0].url, '/api/onboarding/complete');
        assert.equal(requests[0].method, 'POST');
        const expected = {
            OPENROUTER_API_KEY: 'test-key-not-a-secret',
            OUROBOROS_MODEL: 'test/owner-main',
            OUROBOROS_MODEL_LIGHT: 'test/owner-light',
            OUROBOROS_MODEL_VISION: 'test/owner-vision',
            OUROBOROS_MODEL_CONSCIOUSNESS: 'test/owner-consciousness',
            OUROBOROS_MODEL_FALLBACKS: 'test/owner-fallback',
            TOTAL_BUDGET: 15.5,
            OUROBOROS_PER_TASK_COST_USD: 5.25,
            OUROBOROS_RUNTIME_MODE: undefined,  // shown and not changed here: the server keeps what is saved
            subscriptionsConnected: false,
            skipSubscriptionPresets: false,
            consciousness: true,  // the step's position rides the one completion request (owner decision 2026-11-20)
        };
        for (const [key, value] of Object.entries(expected)) assert.equal(requests[0].body[key], value, key);
        assert.equal('OUROBOROS_REVIEW_ENFORCEMENT' in requests[0].body, false, 'the retired setting is never written');
        assert.deepEqual(replaced, [], 'a pending save is not a completion');
        assert.equal(doc.getElementById('next-btn').disabled, true);
        returnReceipt({
            ok: true, status: 200,
            json: async () => ({ ok: true, runtime_mode: 'advanced', restart_required: false }),
        });
        await completed;
        assert.deepEqual(replaced, ['/']);
        assert.equal(requests.length, 1, 'completion must not start a second settings write');
    }, { fetch, location });
});

// The completion endpoint as an unknown save meets it. Every POST records the attempt id it carried and
// answers `posted` (a function of the POST's number; an Error is a reply that never arrived); `GET ?attempt=<id>`
// answers `attempts[id]`, by
// default "not confirmed". The readiness probe always answers 204, as it does on any install whose provider
// was saved before: exactly the answer that used to confirm a save it knew nothing about. A call for which
// `server.hold(call)` is true waits for `server.release(prefix)`, and is answered as things stand then.
const SAVE_TIMEOUT = { status: 503, body: { code: 'settings_save_timeout', saved: null,
    error: 'the settings save is still running in the server after 60s and was left to finish on its own; open Settings again to see what landed' } };
const receipt = (runtimeMode, restartRequired) => ({ ok: true, status: 'saved', runtime_mode: runtimeMode,
    restart_required: restartRequired, preset: { applied: false, reason: 'not_requested', harnesses: [], receipt: {} } });
const SUMMARY_FIRST = {
    ...BOOTSTRAP,
    stepOrder: ['summary', ...BOOTSTRAP.stepOrder.filter((step) => step !== 'summary')],
    initialState: { ...BOOTSTRAP.initialState, openrouterKey: 'sk-or-v1-abcdefghijklmnop' },
};
const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

function completionServer({ posted = SAVE_TIMEOUT, attempts = {}, language = null, starter = {}, offered = '' } = {}) {
    const server = { requests: [], sent: [], bodies: [], attempts, replaced: [], held: [], hold: () => false };
    // `offered`: the Access a first setup's answer offers to restart into (setup_restart.js).
    const headers = { get: (name) => (name === 'X-Ouroboros-First-Access' ? offered || null : null) };
    const answer = (status, body) => ({ ok: status >= 200 && status < 300, status, headers, text: async () => '', json: async () => body });
    server.fetch = async (url, init = {}) => {
        const call = `${init.method || 'GET'} ${String(url)}`;
        if (!PASSIVE_READS.has(call)) server.requests.push(call);
        if (call === 'POST /api/onboarding/complete') server.bodies.push(JSON.parse(init.body));
        if (call === 'POST /api/onboarding/complete') server.sent.push(server.bodies.at(-1).attempt_id);
        if (server.hold(call)) await new Promise((go) => server.held.push({ call, go }));
        if (call === 'POST /api/onboarding/complete') {
            const reply = typeof posted === 'function' ? posted(server.sent.length) : posted;
            if (reply instanceof Error) throw reply;
            return answer(reply.status, reply.body);
        }
        const asked = /^\/api\/onboarding\/complete\?attempt=(.+)$/.exec(String(url));
        if (asked) return answer(200, server.attempts[decodeURIComponent(asked[1])] || { saved: null });
        if (String(url) === '/api/onboarding') return { ok: true, status: 204, text: async () => '', json: async () => { throw new Error('no body'); } };
        if (String(url) === '/api/ui/i18n/language' && language) return answer(...language.shift());
        if (String(url) === '/api/onboarding/starter-skills') return answer(200, starter);
        return answer(200, {});
    };
    server.location = {
        origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', hash: '', pathname: '/onboarding',
        replace: (href) => server.replaced.push(href),
    };
    server.readBack = (index = -1) => `GET /api/onboarding/complete?attempt=${server.sent.at(index)}`;
    server.release = (prefix) => server.held.splice(server.held.findIndex(({ call }) => call.startsWith(prefix)), 1)[0].go();
    return server;
}

test('an unknown save keeps the draft; Check status reads back THIS attempt, which a ready older provider never confirms', async () => {
    // The completion POST answered 503 `settings_save_timeout` (`saved: null`): whether the bytes landed is
    // unknown, so a retry would be a second write. "Check status" used to accept the readiness probe's 204,
    // which every reopened install already passes with its OLD provider, and left the wizard on a save
    // nobody had seen land. It now asks about the attempt id this save carried.
    const server = completionServer();
    await withWizard(SUMMARY_FIRST, 'save=unknown-not-confirmed', async ({ doc }) => {
        doc.getElementById('next-btn').fire('click');   // "Start Ouroboros"
        await settle();
        assert.deepEqual(server.requests, ['POST /api/onboarding/complete']);
        assert.match(server.sent[0], /^[0-9a-f]{32}$/, 'the attempt id is made before sending');
        let html = doc.getElementById('root').innerHTML;
        assert.match(html, /The save result is unknown\. Your draft has not been discarded\. Use &quot;Check status&quot; to read the result of this save\./);
        assert.match(html, /class="footer-copy footer-warning">The last save did not return a confirmed result\.</);
        assert.doesNotMatch(html, /Saving\.\.\./, 'the wizard is not stuck on Saving...');
        // "Check status" is the ONE primary action while the outcome is unknown; the re-submit stays offered,
        // as an explicit secondary "Retry save" (rc.15 review MINOR 3).
        assert.match(html, /class="btn btn-primary" id="check-save-btn"[^>]*>Check status</);
        assert.match(html, /class="btn btn-default" id="next-btn"[^>]*>Retry save</);
        assert.equal((html.match(/btn-primary/g) || []).length, 1, 'exactly one primary action');

        doc.getElementById('check-save-btn').fire('click');
        await settle();
        assert.deepEqual(server.requests, ['POST /api/onboarding/complete', server.readBack(0)]);
        assert.deepEqual(server.replaced, [], 'an unconfirmed save is never announced as a completion');
        html = doc.getElementById('root').innerHTML;
        assert.match(html, /This save is not confirmed\. Your draft remains here\. You can check again or choose Retry save\./);
        assert.match(html, /class="btn btn-primary" id="check-save-btn"/, 'the same check stays offered');
    }, { fetch: server.fetch, location: server.location });
});

test('Retry save is a new attempt: the earlier one landing late never confirms it, stored is not done', async () => {
    const server = completionServer();
    await withWizard(SUMMARY_FIRST, 'save=retry-new-attempt', async ({ doc }) => {
        doc.getElementById('next-btn').fire('click');   // attempt A: unknown
        await settle();
        doc.getElementById('next-btn').fire('click');   // "Retry save": attempt B, also unknown
        await settle();
        assert.equal(server.sent.length, 2);
        assert.notEqual(server.sent[0], server.sent[1], 'each explicit save carries its own id');
        server.attempts[server.sent[0]] = { saved: true, receipt: receipt('advanced', false) };   // A landed after all
        doc.getElementById('check-save-btn').fire('click');
        await settle();
        assert.equal(server.requests.at(-1), server.readBack(1), 'the check asks about B, the save the draft was sent with');
        assert.deepEqual(server.replaced, [], 'A finishing does not confirm B');
        assert.match(doc.getElementById('root').innerHTML, /This save is not confirmed\./);

        server.attempts[server.sent[1]] = { saved: true };   // B's bytes are on disk; its post-commit steps still run
        doc.getElementById('check-save-btn').fire('click');
        await settle();
        assert.deepEqual(server.replaced, []);
        assert.match(doc.getElementById('root').innerHTML,
            /This save is stored\. Setup completion and restart requirements are not yet confirmed\./);

        server.attempts[server.sent[1]] = { saved: true, receipt: receipt('advanced', false) };
        doc.getElementById('check-save-btn').fire('click');
        await settle();
        assert.deepEqual(server.replaced, ['/'], 'B\'s own receipt completes exactly as the reply would have');
        assert.equal(server.requests.filter((call) => call === 'POST /api/onboarding/complete').length, 2, 'checking never re-sends');
        assert.ok(!server.requests.includes('GET /api/onboarding'), 'readiness is never asked');
    }, { fetch: server.fetch, location: server.location });
});

test('a confirmed restart comes from the attempt\'s own receipt, never from a guess about the draft', async () => {
    // The draft keeps the runtime mode the page loaded with, which the old check read as "no restart needed".
    const server = completionServer();
    await withWizard(SUMMARY_FIRST, 'save=confirmed-restart', async ({ doc }) => {
        doc.getElementById('next-btn').fire('click');
        await settle();
        server.attempts[server.sent[0]] = { saved: true, receipt: receipt('pro', true) };
        doc.getElementById('check-save-btn').fire('click');
        await settle();
        assert.deepEqual(server.replaced, [], 'a plain tab does not navigate past a pending restart');
        const html = doc.getElementById('root').innerHTML;
        assert.match(html, /Setup saved — restart to apply it/);
        assert.match(html, /Pro access applies from the next start/);
        assert.match(html, />Open Ouroboros now</);
    }, { fetch: server.fetch, location: server.location });
});

test('a first setup\'s own answer says that its restart is offered, whether it came at once or was read back', async () => {
    // Offered: a plain tab goes to the main page, which restarts. Any other keeps the card. The readiness probe is never read.
    for (const [offered, late] of [['pro', false], ['pro', true], ['', false]]) {
        const server = completionServer({ offered, ...(late ? {} : { posted: { status: 200, body: receipt('pro', true) } }) });
        await withWizard(SUMMARY_FIRST, `save=first-setup-${offered || 'used'}-${late}`, async ({ doc }) => {
            doc.getElementById('next-btn').fire('click');
            await settle();
            if (late) {
                server.attempts[server.sent[0]] = { saved: true, receipt: receipt('pro', true) };
                doc.getElementById('check-save-btn').fire('click');
                await settle();
            }
            assert.deepEqual(server.replaced, offered ? ['/'] : []);
            assert.equal(/restart to apply it/.test(doc.getElementById('root').innerHTML), !offered);
            assert.ok(!server.requests.includes('GET /api/onboarding'));
        }, { fetch: server.fetch, location: server.location });
    }
});

test('an older app\'s setup window gets the exact receipt: the page reads nothing more and goes nowhere', async () => {
    const server = completionServer({ offered: 'pro', posted: { status: 200, body: receipt('pro', true) } });
    await withWizard(SUMMARY_FIRST, 'save=older-launcher', async ({ doc }) => {
        const finished = [];
        window.pywebview = { api: { onboarding_finished: (message) => finished.push(message) } };
        try {
            doc.getElementById('next-btn').fire('click');
            await settle();
            assert.deepEqual(finished, [{ ok: true, restart_required: true, runtime_mode: 'pro' }]);
            assert.deepEqual([server.requests, server.replaced], [['POST /api/onboarding/complete'], []]);
        } finally {
            delete window.pywebview;
        }
    }, { fetch: server.fetch, location: server.location });
});

test('a framed wizard tells its host the chosen access level by its label as well as its id', async () => {
    // The browser twin of the restart screen (onboarding_overlay.js) prints the label; without it a person reads only "The chosen access…".
    const server = completionServer({ offered: 'cyber_pro' });
    await withWizard(SUMMARY_FIRST, 'save=framed-restart', async ({ doc }) => {
        const posted = [];
        window.parent = { postMessage: (message) => posted.push(message) };
        doc.getElementById('next-btn').fire('click');
        await settle();
        server.attempts[server.sent[0]] = { saved: true, receipt: receipt('cyber_pro', true) };
        doc.getElementById('check-save-btn').fire('click');
        await settle();
        assert.deepEqual(posted, [{ type: 'ouroboros:onboarding-complete', restart_required: true, runtime_mode: 'cyber_pro',
            runtime_label: 'Cyber Pro', restart_offered: true }]);
    }, { fetch: server.fetch, location: server.location });
});

test('Start carries the saved-agents read of its draft; once refused, Reload saved agents leads to the save', async () => {
    const roster = (...ids) => ({ enabled: true, items: ids.map((id) => ({ subagent_id: id, recommended_use: 'Reviews.',
        review_eligible: true, route: { kind: 'api_model', target_id: 'openai/gpt-5.6-luna' } })) });
    const preview = (agents, read) => ({ available_subagents: roster(...agents), assignments_if_unchanged: { read },
        known_spend_gaps: [], partly_counted_spend: [], model_settings: {}, source: 'configured_by_owner' });
    let saved = preview(['first'], 'before');
    const moved = { saved: false, code: 'settings_changed_elsewhere',
        error: 'Saved agents or their engines changed after setup read them, so nothing was saved.' };
    const server = completionServer({ posted: (count) => (count === 1
        ? { status: 409, body: moved } : { status: 200, body: receipt('advanced', false) }) });
    const fetch = async (url, init = {}) => {
        if (String(url) !== '/api/onboarding/subagents/preview') return server.fetch(url, init);
        const draft = JSON.parse(init.body).OUROBOROS_SUBAGENTS;
        const body = structuredClone(draft ? { ...saved, available_subagents: draft } : saved);
        if (draft) delete body.assignments_if_unchanged;
        return { ok: true, status: 200, json: async () => body, text: async () => '' };
    };
    // The roster editor draws nowhere here; its draft, validation and read are the real ones.
    const prepare = (doc) => {
        const byId = doc.getElementById;
        doc.getElementById = (id) => (id === 'onboarding-available-subagents' ? null : byId(id));
    };
    const accountsThenSummary = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, openrouterKey: 'sk-or-v1-abcdefghijklmnop' },
        stepOrder: ['accounts', 'summary', ...BOOTSTRAP.stepOrder.filter((step) => !['accounts', 'summary'].includes(step))] };
    await withWizard(accountsThenSummary, 'save=assignments-moved', async ({ doc }) => {
        const press = async (id) => { doc.getElementById(id).fire('click'); await settle(); };
        const html = () => doc.getElementById('root').innerHTML;
        await settle();
        await press('next-btn');   // Accounts → Summary
        await press('next-btn');   // "Start Ouroboros": refused, nothing saved
        assert.deepEqual([server.bodies[0].assignments_if_unchanged, server.bodies[0].generatedSubagents], [{ read: 'before' }, undefined], 'saved agents are not setup\'s own');
        assert.match(html(), /id="reload-agents-btn"[^>]*>Reload saved agents</);
        assert.deepEqual(server.replaced, []);
        saved = preview(['first', 'added'], 'after');   // another window added an agent
        await press('reload-agents-btn');
        assert.match(html(), /Saved agents reloaded/);
        assert.doesNotMatch(html(), /id="reload-agents-btn"/);
        await press('next-btn');
        assert.deepEqual(server.bodies[1].assignments_if_unchanged, { read: 'after' });
        assert.deepEqual(server.bodies[1].OUROBOROS_SUBAGENTS.items.map((row) => row.subagent_id), ['first', 'added']);
    }, { fetch, location: server.location, prepare });
});

test('the API section is badged by what is entered: a key or a local model reads Configured, nothing reads Optional', async () => {
    const badge = async (query, initialState) => {
        let html = '';
        await withWizard({ ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, ...initialState } }, query,
            ({ doc }) => { html = doc.getElementById('root').innerHTML; });
        return html.match(/<span[^>]*class="selection-badge"[^>]*>([^<]*)<\/span>/)?.[1];
    };
    assert.equal(await badge('badge=nothing', {}), 'Optional');
    assert.equal(await badge('badge=key', { openrouterKey: 'sk-or-v1-abcdefghijklmnop' }), 'Configured');
    assert.equal(await badge('badge=local', { localSource: '/models/local-test.gguf' }), 'Configured');
    // What is entered is shown on load: a local-only setup opens the section as a key does.
    let html = '';
    await withWizard({ ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, localSource: '/models/local-test.gguf' } },
        'badge=local-open', ({ doc }) => { html = doc.getElementById('root').innerHTML; });
    assert.match(html, /data-collapse="api-access"\s+open>/);
    // A plan with no key: More options opens on what was entered and still reads Optional.
    await withWizard({ ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, zaiPlan: 'coding' } },
        'badge=plan-only', ({ doc }) => { html = doc.getElementById('root').innerHTML; });
    assert.match(html, /data-collapse="more-providers"\s+open>/);
    assert.match(html, /id="wizard-more-providers-badge" class="selection-badge">Optional</);
});

// A provider test answered per key: `answers[key]` is its body, held while it is a function's promise; `asked` collects the requests.
function keyServer(answers, rest = () => ({})) {
    const asked = [];
    const fetch = async (url, init = {}) => {
        let body = rest(String(url), init);
        if (String(url) === '/api/providers/test') {
            const request = JSON.parse(init.body);
            asked.push(request);
            body = answers[Object.entries(request.overrides).find(([key]) => key.endsWith('_KEY'))[1]];
            if (typeof body === 'function') body = await body();
        }
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    return { asked, fetch };
}
const typeInto = (doc) => (id, value) => { const input = doc.getElementById(id); input.value = value; input.fire('input'); };
const leaveField = (doc) => async (id) => { doc.getElementById('root').fire('change', { target: { id } }); await settle(); };

test('a typed key turns its disclosure\'s badge to Configured once its provider took it, a local source at once; clearing it reverts the badge', async () => {
    const { asked, fetch } = keyServer({ 'zai-test-key-not-real': { ok: true }, 'zai-test-key-refused': { ok: false, error: 'Invalid key' } });
    await withWizard(BOOTSTRAP, 'badge=live-typing', async ({ doc }) => {
        const badgeText = (id) => doc.getElementById(id).textContent;
        const type = typeInto(doc), leave = leaveField(doc);
        // The outer Accounts badge is drawn by accessRowState (its own test); here the two inner ones, which
        // used to stay as rendered until the next full render.
        type('zai-key', 'zai-test-key-not-real');
        assert.deepEqual([badgeText('wizard-more-providers-badge'), asked], ['Optional', []], 'typed is not yet configured');
        await leave('zai-key');
        assert.equal(badgeText('wizard-more-providers-badge'), 'Configured', 'answered it is');
        assert.equal(badgeText('wizard-local-model-badge'), 'Optional', 'unrelated to the local model disclosure');
        type('zai-key', '');
        assert.equal(badgeText('wizard-more-providers-badge'), 'Optional', 'clearing it by typing reverts the badge the same way');
        // A region or plan holds the section open but is no credential: no connection becomes ready, so it stays Optional.
        type('zai-plan', 'coding');
        type('minimax-region', 'cn_zh');
        await leave('zai-plan');
        assert.deepEqual([badgeText('wizard-more-providers-badge'), asked.length], ['Optional', 1], 'a plan or region alone configures and asks nothing');
        type('zai-key', 'zai-test-key-refused');
        await leave('zai-key');
        assert.equal(badgeText('wizard-more-providers-badge'), 'Optional', 'a refused key configures nothing');
        type('zai-key', 'zai-test-key-not-real');
        await leave('zai-key');
        assert.equal(badgeText('wizard-more-providers-badge'), 'Configured');
        assert.deepEqual(asked.at(-1), { provider_id: 'zai', overrides: { ZAI_API_KEY: 'zai-test-key-not-real', ZAI_PLAN: 'coding' } });
        type('local-source', '/models/local-test.gguf');
        assert.equal(badgeText('wizard-local-model-badge'), 'Configured', 'typing a local source live-badges that disclosure');
    }, { fetch });
});

test('Continue hears the provider first: a refused key holds it with one sentence, an edit frees it, no credits goes on and Summary says so', async () => {
    let answer;
    const { asked, fetch } = keyServer({ 'sk-or-mistyped': () => new Promise((resolve) => { answer = resolve; }),
        'sk-or-unpaid': { ok: false, error: 'No credits' } }, () => ({ items: [], model_sources: [], errors: [] }));
    const REFUSED = 'OpenRouter rejected this key. Copy it again or clear it.';
    const held = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, zaiKey: BOOTSTRAP.secretPlaceholder } };  // a key saved before
    await withWizard(held, 'key-refused', async ({ doc }) => {
        const line = doc.getElementById('root').querySelector('.wizard-error').firstElementChild, next = doc.getElementById('next-btn');
        const title = () => doc.getElementById('root').innerHTML.match(/class="step-title">([^<]*)/)[1];
        const type = typeInto(doc), click = async (id) => { doc.getElementById(id).fire('click'); await settle(); };
        await leaveField(doc)('zai-key');
        type('openrouter-key', 'sk-or-mistyped');
        assert.deepEqual([line.textContent, next.disabled], ['', false], 'nothing is asked while the key is typed');
        await click('next-btn');
        assert.deepEqual([title(), line.textContent, next.disabled], ['Accounts', 'Checking the key…', true]);
        answer({ ok: false, error: 'Invalid key' });
        await settle();
        assert.deepEqual([title(), line.textContent, next.disabled], ['Accounts', REFUSED, true]);
        type('openrouter-key', 'sk-or-unpaid');
        assert.deepEqual([line.textContent, next.disabled], ['', false]);
        await click('next-btn');
        assert.equal(title(), 'Choose models', 'a key without credits is told and goes on');
        assert.deepEqual(asked, ['sk-or-mistyped', 'sk-or-unpaid'].map((key) => ({ provider_id: 'openrouter', overrides: { OPENROUTER_API_KEY: key } })),
            'each key typed here is asked about once, a saved one never');
        await click('back-btn');
        await click('next-btn');
        assert.equal(asked.length, 2, 'and not again on the way back');
        for (let step = 1; step < BOOTSTRAP.stepOrder.length - 1; step += 1) await click('next-btn');
        assert.match(doc.getElementById('root').innerHTML, /<strong>Z\.ai \(GLM\)<\/strong><span>configured<\/span>[\s\S]*<strong>OpenRouter<\/strong><span>This key has no credits<\/span>/);
    }, { fetch });
});

test('a key this install sends to an address of its own is not tried by setup: the bootstrap names its kind and Continue goes on', async () => {
    const { asked, fetch } = keyServer({}, () => ({ items: [], model_sources: [], errors: [] }));
    const own = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, ownAddressKinds: ['cloudru'] } };
    await withWizard(own, 'key-own-address', async ({ doc }) => {
        typeInto(doc)('cloudru-key', 'fixture-cloudru');
        await leaveField(doc)('cloudru-key');
        assert.equal(doc.getElementById('wizard-more-providers-badge').textContent, 'Configured', 'it counts as entered');
        doc.getElementById('next-btn').fire('click');
        await settle();
        assert.deepEqual([doc.getElementById('root').innerHTML.match(/class="step-title">([^<]*)/)[1], asked], ['Choose models', []]);
    }, { fetch });
});

test('a refusal goes with the answer that replaces it: after Try again nothing of it stands beside an open Continue', async () => {
    const answers = [{ ok: false, error: 'Invalid key' }, { ok: true }];
    const { asked, fetch } = keyServer({ 'sk-or-fixture': () => answers.shift() }, () => ({ items: [], model_sources: [], errors: [] }));
    await withWizard(BOOTSTRAP, 'key-again', async ({ doc }) => {
        const root = doc.getElementById('root'), line = root.querySelector('.wizard-error').firstElementChild, next = doc.getElementById('next-btn');
        typeInto(doc)('openrouter-key', 'sk-or-fixture');
        next.fire('click');
        await settle();
        assert.deepEqual([line.textContent, next.disabled], ['OpenRouter rejected this key. Copy it again or clear it.', true]);
        const again = { closest: (at) => (at.includes('key-check-again') ? { closest: () => ({ dataset: { keyCheck: 'openrouter-key' } }) } : null) };  // Try again in that key's line
        root.fire('click', { target: again });
        await settle();
        assert.deepEqual([asked.length, line.textContent, next.disabled], [2, '', false]);
    }, { fetch });
});

test('an edit takes back a press of Continue that waits: nobody is carried off the key he is typing', async () => {
    let answer;
    const { asked, fetch } = keyServer({ 'sk-or-first': () => new Promise((resolve) => { answer = resolve; }) }, () => ({ items: [], model_sources: [], errors: [] }));
    await withWizard(BOOTSTRAP, 'key-edited', async ({ doc }) => {
        const root = doc.getElementById('root'), line = root.querySelector('.wizard-error').firstElementChild, next = doc.getElementById('next-btn');
        typeInto(doc)('openrouter-key', 'sk-or-first');
        next.fire('click');
        await settle();
        assert.deepEqual([line.textContent, next.disabled], ['Checking the key…', true]);
        typeInto(doc)('openrouter-key', 'sk-or-first-and-mo');
        assert.deepEqual([line.textContent, next.disabled], ['', false]);
        answer({ ok: true });
        await settle();
        assert.deepEqual([root.innerHTML.match(/class="step-title">([^<]*)/)[1], asked.length], ['Accounts', 1], 'and the unfinished key is not sent');
    }, { fetch });
});

test('Review & start waits for the answer about a key typed there, and a refused one keeps it on Accounts', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    for (const [query, answer, reached] of [['quick-refused', { ok: false, error: 'Invalid key' }, 'Accounts'], ['quick-limited', { ok: false, error: 'Rate limited' }, 'Consciousness']]) {
        const { asked, fetch } = keyServer({ 'sk-ant-fixture': answer }, (url) => (url === '/api/claudexor/status' ? subscription.status
            : url.includes('model-catalog') ? subscription.catalog : url === '/api/onboarding/subagents/preview' ? subscription.preview : {}));
        await withWizard(BOOTSTRAP, query, async ({ doc }) => {
            await settle();
            assert.equal(doc.getElementById('quick-start-btn').hidden, false);
            typeInto(doc)('anthropic-key', 'sk-ant-fixture');
            doc.getElementById('quick-start-btn').fire('click');
            await settle();
            assert.equal(doc.getElementById('root').innerHTML.match(/class="step-title">([^<]*)/)[1], reached, query);
            assert.deepEqual(asked, [{ provider_id: 'anthropic', overrides: { ANTHROPIC_API_KEY: 'sk-ant-fixture' } }]);
        }, { fetch });
    }
});

test('setup says why the built-in model runs on the processor, offers Stop while it loads, and takes an 80,000 window', async () => {
    const note = 'the GPU ran out of memory or failed to load it. To skip the GPU attempt, set Layers on the GPU to 0';
    const status = { status: 'loading', gpu: { layers: 0, note } };
    const fetch = async (url) => {
        const body = String(url).includes('/api/local-model/status') ? status : {};
        return { ok: true, status: 200, json: async () => structuredClone(body), text: async () => JSON.stringify(body) };
    };
    let html = '';
    await withWizard({ ...BOOTSTRAP, supportsLocalRuntimeControls: true,
        initialState: { ...BOOTSTRAP.initialState, localSource: '/models/local-test.gguf' } }, 'local=processor-reason', async ({ doc }) => {
        await settle();
        html = doc.getElementById('root').innerHTML;
        assert.equal(doc.getElementById('wizard-local-status').textContent, `Status: Loading · on the processor: ${note}`);
        assert.equal(doc.getElementById('wizard-local-stop').disabled, false, 'Stop ends a model that is still loading');
    }, { fetch });
    assert.match(html, /id="local-context"[^>]*step="1"/, 'any whole window, 80,000 included, is a valid step');
    const { EXCLUDE_SELECTOR } = await import('../modules/i18n.js');
    const { NodeStub } = await import('./dashboard_dom_fixture.js');
    const rendered = new NodeStub();
    rendered.innerHTML = html;
    assert.ok(rendered.querySelector('#wizard-local-status').matches(EXCLUDE_SELECTOR));
    const details = rendered.querySelector('#wizard-local-diagnostics');
    assert.ok(details.querySelector('#wizard-local-diagnostic-text').matches(EXCLUDE_SELECTOR));
    assert.equal(details.querySelector('summary').closest(EXCLUDE_SELECTOR), null);
});

test('setup keeps the ready status and edited source after a failed Stop', async () => {
    for (const [snapshot, expected] of [
        [{ status: 'ready', context_length: 16384 }, 'Status: Ready (ctx: 16384)'],
        [{ status: 'ready', context_length: 16384, config_file_override: true, gpu: { layers: -1 } }, 'Status: Ready'],
    ]) {
        let runtime = snapshot, stops = 0;
        const fetch = async (url) => {
            if (String(url).endsWith('/stop')) {
                stops += 1;
                if (stops === 1) return Response.json({ error: 'Runtime could not be stopped' }, { status: 500 });
                runtime = { status: 'offline' };
                return Response.json({ status: 'stopped' });
            }
            return Response.json(String(url).endsWith('/status') ? runtime : {});
        };
        await withWizard({ ...BOOTSTRAP, supportsLocalRuntimeControls: true }, 'local=' + encodeURIComponent(expected), async ({ doc }) => {
            await settle();
            const source = doc.getElementById('local-source');
            const stop = doc.getElementById('wizard-local-stop');
            const status = doc.getElementById('wizard-local-status');
            const result = doc.getElementById('wizard-local-test-result');
            source.value = '/tmp/owner-model.gguf';
            source.fire('input');
            stop.fire('click');
            await settle();
            assert.equal(status.textContent, expected);
            assert.match(result.textContent, /^Stop failed:/);
            assert.equal(stop.disabled, false);
            stop.fire('click');
            await settle();
            assert.equal(status.textContent, 'Status: Offline');
            assert.equal(result.hidden, true);
            assert.equal(source.value, '/tmp/owner-model.gguf');
        }, { fetch });
    }
});

test('setup can stop a pending start and shows the managed 412 without a pip hint', async () => {
    const calls = [];
    const status = { status: 'downloading', runtime_status: 'ok', pending_start: { source: 'org/model' } };
    const fetch = async (url, init) => {
        const endpoint = String(url);
        let body = {}, code = 200;
        if (endpoint.endsWith('/status')) body = status;
        if (endpoint.endsWith('/stop')) { calls.push('stop'); body = { status: 'stopped' }; }
        if (endpoint.endsWith('/start')) {
            calls.push(JSON.parse(init.body).source);
            code = 412;
            body = { error: 'runtime_missing', runtime_install: 'managed', hint: 'pip install example' };
            // What the server recorded of its check before it answered (`_record_unusable_runtime`).
            Object.assign(status, { status: 'error', runtime_status: 'missing', runtime_install: 'managed', error: 'not installed' });
        }
        return { ok: code === 200, status: code, json: async () => body, text: async () => JSON.stringify(body) };
    };
    await withWizard({ ...BOOTSTRAP, supportsLocalRuntimeControls: true,
        initialState: { ...BOOTSTRAP.initialState, localSource: 'org/model' } }, 'local=pending', async ({ doc }) => {
        await settle();
        const stop = doc.getElementById('wizard-local-stop');
        assert.equal(stop.disabled, false);
        Object.assign(status, { status: 'offline', pending_start: null });
        stop.fire('click');
        await settle();
        assert.equal(stop.disabled, true);
        doc.getElementById('wizard-local-start').fire('click');
        await settle();
        assert.deepEqual(calls, ['stop', 'org/model']);
        assert.match(doc.getElementById('wizard-local-status').textContent, /^Status: Error · .*administrator/);
        assert.equal(doc.getElementById('wizard-local-test-result').textContent, '');
    }, { fetch });
});

const RUNTIME_WORDS = JSON.parse(readFileSync(new URL('./fixtures/local_model_refusal_parity.json', import.meta.url), 'utf8'));
const LOCAL = { ...BOOTSTRAP, supportsLocalRuntimeControls: true,
    initialState: { ...BOOTSTRAP.initialState, localSource: '/models/local-test.gguf' } };
const localRoute = (url, name) => String(url).includes(`/api/local-model/${name}`);

test('setup paints a status read only for the state it began in: one begun before or during Stop never repaints it', async () => {
    for (const late of ['answers', 'fails']) {
        const reads = [], intervals = [];
        let stopped;
        const fetch = async (url) => {
            if (localRoute(url, 'status')) return new Promise((resolve, reject) => reads.push({ resolve, reject }));
            if (localRoute(url, 'stop')) return new Promise((resolve) => { stopped = resolve; });
            return Response.json({});
        };
        await withWizard(LOCAL, `local=fenced-${late}`, async ({ doc }) => {
            await settle();
            const poll = intervals.find((fn) => fn.name === 'updateLocalStatus');
            const [status, stop] = ['wizard-local-status', 'wizard-local-stop'].map((id) => doc.getElementById(id));
            const answer = (read, body) => (late === 'answers' ? read.resolve(Response.json(body)) : read.reject(new TypeError('Failed to fetch')));
            reads[0].resolve(Response.json({ status: 'ready', context_length: 16384 }));
            await settle();
            assert.deepEqual([status.textContent, stop.disabled], ['Status: Ready (ctx: 16384)', false]);
            poll();  // a read begun before the press
            stop.fire('click');
            await settle();
            answer(reads[1], { status: 'loading' });
            await settle();
            assert.equal(status.textContent, 'Status: Ready (ctx: 16384)', `a read from before Stop ${late} for the state before it`);
            poll();  // a read begun while the server stops it
            stopped(Response.json({ status: 'stopped' }));
            await settle();
            reads[3].resolve(Response.json({ status: 'offline' }));
            await settle();
            answer(reads[2], { status: 'ready', context_length: 16384 });
            await settle();
            assert.deepEqual([status.textContent, stop.disabled, reads.length], ['Status: Offline', true, 4]);
        }, { fetch, intervals });
    }
});

test('setup offers Stop again while a server that outlived its kill is still the manager\'s', async () => {
    const failure = 'The local model server did not stop when it was killed';
    let runtime = { status: 'loading', stoppable: true }, stops = 0;
    const fetch = async (url) => {
        if (localRoute(url, 'stop')) {
            stops += 1;
            if (stops === 1) {
                runtime = { status: 'error', error: `${failure}.`, stoppable: true };  // GET after the 500
                return Response.json({ error: failure }, { status: 500 });
            }
            runtime = { status: 'offline', stoppable: false };
            return Response.json({ status: 'stopped' });
        }
        return Response.json(localRoute(url, 'status') ? runtime : {});
    };
    const intervals = [];
    await withWizard(LOCAL, 'local=outlived', async ({ doc }) => {
        await settle();
        const poll = intervals.find((fn) => fn.name === 'updateLocalStatus');
        const [status, stop] = ['wizard-local-status', 'wizard-local-stop'].map((id) => doc.getElementById(id));
        assert.equal(stop.disabled, false);
        stop.fire('click');
        await settle();
        poll();  // the poll's next read
        await settle();
        assert.equal(status.textContent, `Status: Error · ${failure}.`);
        assert.match(doc.getElementById('wizard-local-test-result').textContent, /^Stop failed:/);
        assert.equal(stop.disabled, false, 'its process is still the manager\'s: Stop can be pressed again');
        stop.fire('click');
        await settle();
        assert.deepEqual([status.textContent, stop.disabled, stops], ['Status: Offline', true, 2]);
    }, { fetch, intervals });
});

test('setup says the runtime could not load, keeps its error in Details, and keeps the pip line only while it is still missing', async () => {
    const hint = 'pip install llama-cpp-python[server]';
    const loaded = 'Traceback (most recent call last):\nImportError: broken runtime';
    let runtime = { status: 'offline', runtime_status: 'missing', runtime_install: 'offered', runtime_load_error: loaded };
    const intervals = [];
    const fetch = async (url) => {
        if (localRoute(url, 'start')) {
            runtime = { ...runtime, status: 'error', error: RUNTIME_WORDS.unloadable.offered };  // the server's record
            return Response.json({ error: 'runtime_missing', message: RUNTIME_WORDS.unloadable.offered, hint,
                runtime_install: 'offered', runtime_load_error: loaded }, { status: 412 });
        }
        if (localRoute(url, 'stop')) return Response.json({ error: 'Runtime could not be stopped' }, { status: 500 });
        return Response.json(localRoute(url, 'status') ? runtime : {});
    };
    await withWizard(LOCAL, 'local=unloadable', async ({ doc }) => {
        await settle();
        const poll = intervals.find((fn) => fn.name === 'updateLocalStatus');
        const [status, result, details, raw] = ['wizard-local-status', 'wizard-local-test-result', 'wizard-local-diagnostics',
            'wizard-local-diagnostic-text'].map((id) => doc.getElementById(id));
        assert.deepEqual([status.textContent, details.hidden, raw.textContent], [`Status: Offline · ${RUNTIME_WORDS.unloadable.offered}`, false, loaded]);
        doc.getElementById('wizard-local-start').fire('click');
        await settle();
        assert.deepEqual([status.textContent, details.hidden, raw.textContent, result.textContent],
            [`Status: Error · ${RUNTIME_WORDS.unloadable.offered}`, false, loaded, hint]);
        poll();
        await settle();
        assert.equal(result.textContent, hint, 'still missing and installable here: the pip line stands');
        runtime = { status: 'offline', runtime_status: 'installing', runtime_install: 'offered' };  // Settings installs it
        poll();
        await settle();
        assert.deepEqual([result.textContent, result.hidden, details.hidden], ['', true, true]);
        doc.getElementById('wizard-local-stop').fire('click');
        await settle();
        runtime = { status: 'offline', runtime_status: 'install_ok', runtime_install: 'offered' };
        poll();
        await settle();
        assert.match(result.textContent, /^Stop failed:/, 'a result of its own belongs to no runtime state: a read keeps it');
    }, { fetch, intervals });
});

test('setup says a runtime check that did not run or finish could not check it, as Settings does, keeps why in Details and gives no pip line', async () => {
    const hint = 'pip install llama-cpp-python[server]';
    const why = "TimeoutExpired: Command '['python', '-c', 'import llama_cpp, llama_cpp.server.app']' timed out after 15 seconds";
    let runtime = { status: 'offline', runtime_status: 'missing', runtime_install: 'offered', runtime_check_error: why };
    const fetch = async (url) => {
        if (localRoute(url, 'start')) {
            runtime = { ...runtime, status: 'error', error: RUNTIME_WORDS.unchecked.offered };  // the server's record
            return Response.json({ error: 'runtime_missing', message: RUNTIME_WORDS.unchecked.offered, hint,
                runtime_install: 'offered', runtime_check_error: why }, { status: 412 });
        }
        return Response.json(localRoute(url, 'status') ? runtime : {});
    };
    await withWizard(LOCAL, 'local=unchecked', async ({ doc }) => {
        await settle();
        const [status, result, details, raw] = ['wizard-local-status', 'wizard-local-test-result', 'wizard-local-diagnostics',
            'wizard-local-diagnostic-text'].map((id) => doc.getElementById(id));
        assert.deepEqual([status.textContent, details.hidden, raw.textContent], [`Status: Offline · ${RUNTIME_WORDS.unchecked.offered}`, false, why]);
        doc.getElementById('wizard-local-start').fire('click');
        await settle();
        // Start checks it again; nothing upgrades on a guess, whatever the 412 carries.
        assert.deepEqual([status.textContent, details.hidden, raw.textContent, result.textContent],
            [`Status: Error · ${RUNTIME_WORDS.unchecked.offered}`, false, why, '']);
    }, { fetch });
});

test('setup tells a Start refused before another window began the install by the status after it, never by the 412', async () => {
    // The 412 left the server's record of its check; Settings in another window then installed the runtime: the late
    // 412 paints neither the missing runtime nor its pip line over the install.
    const hint = 'pip install llama-cpp-python[server]';
    let runtime = { status: 'offline', runtime_status: 'missing', runtime_install: 'offered' }, answer;
    const intervals = [];
    const fetch = async (url) => {
        if (localRoute(url, 'start')) {
            runtime = { ...runtime, status: 'error', error: RUNTIME_WORDS.missing.offered };  // the server's record
            return new Promise((resolve) => { answer = resolve; });
        }
        return Response.json(localRoute(url, 'status') ? runtime : {});
    };
    await withWizard(LOCAL, 'local=late-412', async ({ doc }) => {
        await settle();
        const poll = intervals.find((fn) => fn.name === 'updateLocalStatus');
        const [status, result] = ['wizard-local-status', 'wizard-local-test-result'].map((id) => doc.getElementById(id));
        doc.getElementById('wizard-local-start').fire('click');
        await settle();
        runtime = { status: 'offline', runtime_status: 'installing', runtime_install: 'offered',
            pending_start: { source: '/models/local-test.gguf', filename: '' } };  // the other window's Install
        poll();
        await settle();
        answer(Response.json({ error: 'runtime_missing', message: RUNTIME_WORDS.missing.offered, hint, runtime_install: 'offered' },
            { status: 412 }));
        await settle();
        assert.deepEqual([status.textContent, result.textContent, result.hidden],
            ['Status: Installing the local runtime. Then starting /models/local-test.gguf.', '', true]);
    }, { fetch, intervals });
});

test('setup shows each slow status answer although the next 3-second poll began before it arrived', async () => {
    // Every read outlasts the poll interval, so a newer read has always begun when an answer arrives.
    const reads = [], intervals = [];
    const fetch = async (url) => (localRoute(url, 'status') ? new Promise((resolve) => reads.push(resolve)) : Response.json({}));
    await withWizard(LOCAL, 'local=slow-reads', async ({ doc }) => {
        await settle();
        const poll = intervals.find((fn) => fn.name === 'updateLocalStatus');
        const [status, stop] = ['wizard-local-status', 'wizard-local-stop'].map((id) => doc.getElementById(id));
        for (let n = 0; n < 5; n += 1) {
            poll();  // the next tick, while the read before it is still out
            await settle();
            reads[n](Response.json({ status: 'ready', context_length: 16384 + n }));
            await settle();
            assert.deepEqual([status.textContent, stop.disabled], [`Status: Ready (ctx: ${16384 + n})`, false], `answer ${n + 1}`);
        }
        poll();
        await settle();
        reads[6](Response.json({ status: 'loading' }));  // a newer read answers first
        await settle();
        reads[5](Response.json({ status: 'ready', context_length: 16384 }));  // the older one, late, is stale
        await settle();
        assert.deepEqual([status.textContent, reads.length], ['Status: Loading', 7]);
    }, { fetch, intervals });
});

test('setup says what may help with a model file the loader could not read, in the phrase Settings shows', async () => {
    // One phrase for both screens, by who updates the runtime; none for a file the loader read.
    const { localModelRefusal } = await import('../modules/local_model_status.js');
    const retried = { status: 'error', runtime_status: 'model_refused_after_update', runtime_install: 'offered',
        error: 'Server process exited during startup (code 1)', error_summary: 'Server process exited during startup (code 1)' };
    const named = { ...retried, config_file_override: true };  // CONFIG_FILE chose the model: the file it names
    for (const [name, answer] of [...RUNTIME_WORDS.cases.map((row) => [row.name, row.answer]), ['after an update', retried],
        ['after an update, under CONFIG_FILE', named]]) {
        const fetch = async (url) => Response.json(localRoute(url, 'status') ? answer : {});
        await withWizard(LOCAL, `local=refused-${encodeURIComponent(name)}`, async ({ doc }) => {
            await settle();
            const advice = localModelRefusal(answer).text;
            assert.equal(doc.getElementById('wizard-local-status').textContent,
                ['Status: Error', answer.error_summary, advice].filter(Boolean).join(' · '), name);
        }, { fetch });
    }
    const [offered, managed, read] = RUNTIME_WORDS.cases.map(({ answer }) => localModelRefusal(answer));
    assert.deepEqual([offered.kind, managed.kind, read.kind, localModelRefusal(retried).kind], ['update', 'managed', '', 'retried']);
    assert.match(offered.text, /Updating it in Settings › Models › Local model may help/);
    assert.match(managed.text, /Only your organization’s administrator can update it/);
    assert.match(localModelRefusal(named).text, /the model file CONFIG_FILE names\. Check that file, or name another one in CONFIG_FILE/);
});

test('local Apply waits for a fresh status after Start and Stop on the saved port', async () => {
    const field = inertElement(), apply = inertElement(), main = inertElement(), group = inertElement();
    field.validity = { badInput: false };
    const controls = { '[data-response-limit]': field, '[data-response-apply]': apply };
    main.querySelector = selector => controls[selector] || inertElement();
    group.querySelector = selector => selector === '[data-model-role="main"]' ? main : null;
    const prepare = doc => {
        const nodes = { '[data-model-role]': main, '[data-model-role="main"]': main, '[data-model-role-group="main"]': group };
        const root = doc.getElementById('root');
        main.isConnected = true;
        doc.getElementById('onboarding-model-roles').querySelector = selector =>
            root.innerHTML.includes('id="onboarding-model-roles"') ? nodes[selector] || null : null;
    };
    const status = [], commands = [], reads = [], acks = [];
    const offline = { status: 'offline', settings_application: stoppedSettingsApplication('offline') };
    const route = { provider: 'local', model: 'local' };
    const cap = { source: 'owner_ack', route_fp: 'saved-A-9000', max_output_tokens: 2048 };
    const reply = body => ({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) });
    const fetch = async (url, init = {}) => {
        const { pathname, searchParams } = new URL(url, 'http://fixture.test');
        if (pathname === '/api/local-model/status') return new Promise(resolve => status.push(body => resolve(reply(body))));
        if (['/api/local-model/start', '/api/local-model/stop'].includes(pathname)) {
            return new Promise(resolve => commands.push({ pathname, body: JSON.parse(init.body || '{}'), done: () => resolve(reply({})) }));
        }
        if (searchParams.has('response_limit_preview')) {
            reads.push([searchParams.get('role'), searchParams.get('local')]);
            return reply({ route, response_limit: { ...cap } });
        }
        if (pathname === '/api/owner/capability-ack') {
            const ack = JSON.parse(init.body);
            acks.push(ack);
            cap.max_output_tokens = ack.max_output_tokens;
            return reply({ ok: true, ack: { ...cap } });
        }
        return reply({});
    };
    let poll;
    const setInterval = (fn, ms) => { if (ms === 3000) poll = fn; return 1; };
    const initialState = { ...BOOTSTRAP.initialState, mainModel: 'fixture/main', automaticModels: [],
        localSource: '/models/A.gguf', localPort: 9000, localRoutingMode: 'all' };
    await withWizard({ ...BOOTSTRAP, supportsLocalRuntimeControls: true, initialState }, 'local=pending-command', async ({ doc }) => {
        const click = async id => { doc.getElementById(id).fire('click'); await settle(); };
        await settle();
        status.shift()(offline);
        await settle();
        await click('next-btn');
        assert.deepEqual([field.value, field.disabled, apply.disabled], ['2048', false, false]);
        assert.deepEqual(reads[0], ['main', 'true']);
        await click('back-btn');
        const before = reads.length;
        const held = async (expectedReads = before) => {
            assert.deepEqual([field.value, field.disabled, apply.disabled], ['', true, true]);
            apply.fire('click'); await settle();
            assert.deepEqual([reads.length, acks.length], [expectedReads, 0]);
        };
        poll(); await settle(); const beforeStart = status.shift();
        await click('wizard-local-start');
        const start = commands.shift();
        assert.deepEqual([start.pathname, start.body.source, start.body.port], ['/api/local-model/start', '/models/A.gguf', 9000]);
        await click('next-btn'); await held();
        beforeStart(offline); await settle(); await held();
        poll(); await settle(); status.shift()(offline); await settle(); await held();

        await click('back-btn');
        poll(); await settle(); status.shift()({ status: 'loading' }); await settle();
        assert.equal(doc.getElementById('wizard-local-stop').disabled, false);
        await click('wizard-local-stop');
        const stop = commands.shift();
        assert.equal(stop.pathname, '/api/local-model/stop');
        await click('next-btn');
        start.done(); await settle();
        poll(); await settle(); const duringStop = status.shift();
        await held();
        stop.done(); await settle();
        duringStop(offline); await settle(); await held();
        status.shift()(offline); await settle();
        assert.deepEqual([field.value, field.disabled, apply.disabled], ['2048', false, false]);

        const readsBeforeError = reads.length;
        const errorStatus = { status: 'error', error: 'Runtime unavailable' };
        poll(); await settle();
        status.shift()(errorStatus); await settle();
        await held(readsBeforeError);
        poll(); await settle();
        status.shift()({ ...errorStatus, settings_application: stoppedSettingsApplication('error') }); await settle();
        assert.deepEqual(reads.slice(readsBeforeError), [['main', 'true']]);
        assert.deepEqual([field.value, field.disabled, apply.disabled], ['2048', false, false]);

        field.value = '8192'; field.fire('input', { target: field }); apply.fire('click'); await settle();
        assert.deepEqual(acks.map(({ provider, model, route_fp, max_output_tokens }) => [provider, model, route_fp, max_output_tokens]),
            [['local', 'local', 'saved-A-9000', 8192]]);
    }, { fetch, prepare, setInterval });
});

test('a status read begun during Start and answered after its reply never releases Apply before a fresh read', async () => {
    const field = inertElement(), apply = inertElement(), main = inertElement(), group = inertElement();
    field.validity = { badInput: false };
    const controls = { '[data-response-limit]': field, '[data-response-apply]': apply };
    main.querySelector = selector => controls[selector] || inertElement();
    group.querySelector = selector => selector === '[data-model-role="main"]' ? main : null;
    const prepare = doc => {
        const nodes = { '[data-model-role]': main, '[data-model-role="main"]': main, '[data-model-role-group="main"]': group };
        const root = doc.getElementById('root');
        main.isConnected = true;
        doc.getElementById('onboarding-model-roles').querySelector = selector =>
            root.innerHTML.includes('id="onboarding-model-roles"') ? nodes[selector] || null : null;
    };
    const status = [], commands = [], reads = [], acks = [];
    const offline = { status: 'offline', settings_application: stoppedSettingsApplication('offline') };
    const cap = { source: 'owner_ack', route_fp: 'saved-A-9000', max_output_tokens: 2048 };
    const reply = body => ({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) });
    const fetch = async (url, init = {}) => {
        const { pathname, searchParams } = new URL(url, 'http://fixture.test');
        if (pathname === '/api/local-model/status') return new Promise(resolve => status.push(body => resolve(reply(body))));
        if (pathname === '/api/local-model/start') return new Promise(resolve => commands.push(() => resolve(reply({}))));
        if (searchParams.has('response_limit_preview')) {
            reads.push([searchParams.get('role'), searchParams.get('local')]);
            return reply({ route: { provider: 'local', model: 'local' }, response_limit: { ...cap } });
        }
        if (pathname === '/api/owner/capability-ack') { acks.push(JSON.parse(init.body)); return reply({ ok: true, ack: { ...cap } }); }
        return reply({});
    };
    let poll;
    const setInterval = (fn, ms) => { if (ms === 3000) poll = fn; return 1; };
    const initialState = { ...BOOTSTRAP.initialState, mainModel: 'fixture/main', automaticModels: [],
        localSource: '/models/A.gguf', localPort: 9000, localRoutingMode: 'all' };
    await withWizard({ ...BOOTSTRAP, supportsLocalRuntimeControls: true, initialState }, 'local=late-start-read', async ({ doc }) => {
        const click = async id => { doc.getElementById(id).fire('click'); await settle(); };
        const statusText = () => doc.getElementById('wizard-local-status').textContent;
        await settle();
        status.shift()(offline);
        await settle();
        await click('wizard-local-start');
        poll(); await settle(); const duringStart = status.shift();  // begun while the server starts the model
        commands.shift()(); await settle();  // Start answers; its own fresh read is now out
        const fresh = status.shift();
        assert.equal(typeof fresh, 'function', 'the end of Start reads the status again');
        await click('next-btn');
        const before = [reads.length, acks.length];
        duringStart(offline); await settle();  // late: what the server said before the model started
        assert.deepEqual([field.value, field.disabled, apply.disabled], ['', true, true]);
        apply.fire('click'); await settle();
        assert.deepEqual([reads.length, acks.length], before, 'a late read releases no Apply');
        await click('back-btn');
        assert.equal(statusText(), 'Status: Offline', 'nor does it repaint the status');
        fresh({ status: 'loading' }); await settle();
        assert.equal(statusText(), 'Status: Loading');
        poll(); await settle(); status.shift()(offline); await settle();  // a slow ordinary read with no command still shows
        assert.equal(statusText(), 'Status: Offline');
        await click('next-btn');
        assert.deepEqual([field.value, field.disabled, apply.disabled], ['2048', false, false]);
    }, { fetch, prepare, setInterval });
});

test('an answer that never arrives is unknown, and a failure recorded for the attempt reads like its reply', async () => {
    const lost = completionServer({ posted: new TypeError('Failed to fetch') });
    await withWizard(SUMMARY_FIRST, 'save=reply-lost', async ({ doc }) => {
        doc.getElementById('next-btn').fire('click');
        await settle();
        const html = doc.getElementById('root').innerHTML;
        assert.match(html, /The answer to this save did not arrive \(Failed to fetch\)\. — The save result is unknown\./);
        assert.match(html, /id="check-save-btn"/, 'a lost answer is checked, not presumed failed');
    }, { fetch: lost.fetch, location: lost.location });

    const refused = completionServer();
    await withWizard(SUMMARY_FIRST, 'save=recorded-refusal', async ({ doc }) => {
        doc.getElementById('next-btn').fire('click');
        await settle();
        refused.attempts[refused.sent[0]] = { saved: false, code: 'onboarding_state_changed',
            error: 'The settings file changed while onboarding was being saved, so this save would have overwritten it; nothing was written. Try finishing again.' };
        doc.getElementById('check-save-btn').fire('click');
        await settle();
        const html = doc.getElementById('root').innerHTML;
        assert.match(html, /nothing was written\. Try finishing again\./);
        assert.doesNotMatch(html, /id="check-save-btn"/, 'a known refusal leaves nothing to check');
        assert.match(html, /class="btn btn-primary" id="next-btn"[^>]*>Start Ouroboros</);
        assert.deepEqual(refused.replaced, []);
    }, { fetch: refused.fetch, location: refused.location });
});


test('a late answer about the attempt Retry replaced never completes, fails or repaints the retry', async () => {
    // "Check status" reads A; while that read is out the owner presses Retry save, so B is the save in
    // progress. Whatever A's late answer says, it must not announce, apply the staged language, show its
    // text, release Start or clear B: B's own answer decides, and the next check asks about B.
    const lateAnswers = [
        ['receipt', { saved: true, receipt: receipt('advanced', false) }],
        ['refusal', { saved: false, code: 'onboarding_state_changed',
            error: 'The settings file changed while onboarding was being saved, so this save would have overwritten it; nothing was written. Try finishing again.' }],
        ['stored', { saved: true }],
    ];
    for (const [label, late] of lateAnswers) {
        const server = completionServer();
        const staged = { ...SUMMARY_FIRST, initialState: { ...SUMMARY_FIRST.initialState, languageChoice: 'en' } };
        await withWizard(staged, `save=late-${label}`, async ({ doc }) => {
            doc.getElementById('next-btn').fire('click');   // attempt A: unknown
            await settle();
            const [first] = server.sent;
            server.hold = (call) => call === server.readBack(0) || call === 'POST /api/onboarding/complete';
            doc.getElementById('check-save-btn').fire('click');   // the read of A is out
            await settle();
            doc.getElementById('next-btn').fire('click');   // "Retry save" meanwhile: attempt B, its answer out too
            await settle();
            assert.equal(server.sent.length, 2, label);
            server.attempts[first] = late;
            server.release(server.readBack(0));
            await settle();
            const html = doc.getElementById('root').innerHTML;
            assert.deepEqual(server.replaced, [], `${label}: A never announces while B is out`);
            assert.ok(!server.requests.includes('POST /api/ui/i18n/language'), `${label}: nor applies the language for A`);
            assert.match(html, /id="next-btn" type="button" disabled>Saving\.\.\.</, `${label}: B is still the save in progress`);
            assert.doesNotMatch(html, /nothing was written|This save is (?:stored|not confirmed)/, label);

            server.hold = () => false;
            server.release('POST /api/onboarding/complete');   // B's answer: unknown as well
            await settle();
            doc.getElementById('check-save-btn').fire('click');
            await settle();
            assert.equal(server.requests.at(-1), server.readBack(1), `${label}: the tracked attempt is B`);
            assert.match(doc.getElementById('root').innerHTML, /This save is not confirmed\./, label);
            assert.deepEqual(server.replaced, [], label);
        }, { fetch: server.fetch, location: server.location });
    }
});

test('while a confirmed answer is applied, Retry and Check are held, and completion is announced once', async () => {
    // Between the receipt and the announcement the wizard awaits the staged language write and the agents
    // step's release. As in the save path, Start/Retry stay held over both, so no new attempt can start
    // under a completion that is already being announced.
    const staged = { ...SUMMARY_FIRST, initialState: { ...SUMMARY_FIRST.initialState, languageChoice: 'en' } };
    const server = completionServer({ language: [[200, { language: '', english: true, chosen: true, entries: {}, revision: 0, languages: [] }]] });
    await withWizard(staged, 'save=held-while-applied', async ({ doc }) => {
        doc.getElementById('next-btn').fire('click');   // attempt A: unknown
        await settle();
        server.attempts[server.sent[0]] = { saved: true, receipt: receipt('advanced', false) };
        server.hold = (call) => call === 'POST /api/ui/i18n/language';
        doc.getElementById('check-save-btn').fire('click');
        await settle();
        assert.match(doc.getElementById('root').innerHTML, /id="next-btn" type="button" disabled>Saving\.\.\.</);
        doc.getElementById('next-btn').fire('click');   // Retry while the language write is out
        doc.getElementById('check-save-btn').fire('click');   // and another check
        await settle();
        assert.deepEqual(server.requests, ['POST /api/onboarding/complete', server.readBack(0), 'POST /api/ui/i18n/language']);
        server.release('POST /api/ui/i18n/language');
        doc.getElementById('next-btn').fire('click');   // and again as that write answers
        await settle();
        assert.deepEqual(server.replaced, ['/'], 'announced exactly once');
        assert.equal(server.requests.length, 3, 'no second save and no second read');
    }, { fetch: server.fetch, location: server.location });
});

test('a newer Check status retires an older one\'s answer, so a receipt is acted on once', async () => {
    const server = completionServer();
    await withWizard(SUMMARY_FIRST, 'save=two-checks', async ({ doc }) => {
        doc.getElementById('next-btn').fire('click');
        await settle();
        server.hold = (call) => call === server.readBack(0);
        doc.getElementById('check-save-btn').fire('click');
        doc.getElementById('check-save-btn').fire('click');
        await settle();
        assert.equal(server.held.length, 2);
        server.attempts[server.sent[0]] = { saved: true, receipt: receipt('advanced', false) };
        server.release(server.readBack(0));   // the older read answers first: retired
        await settle();
        assert.deepEqual(server.replaced, []);
        server.release(server.readBack(0));
        await settle();
        assert.deepEqual(server.replaced, ['/']);
    }, { fetch: server.fetch, location: server.location });
});

test('a retry refused while the earlier save still finishes keeps that save checkable; only its own values complete', async () => {
    // A is stored (its bytes are on disk, its post-commit steps still run), so Retry B is refused with nothing
    // written. The wizard says so and keeps A to check. A's receipt completes only the values A carried: once the
    // owner edited the draft, it is reported as confirmed without completing what is shown now.
    const settingsBusy = { status: 503, body: { code: 'settings_busy', saved: false,
        error: 'another settings write is still in progress after 30s; nothing was written — try again' } };
    const budgetFirst = { ...SUMMARY_FIRST, stepOrder: ['budget', 'summary',
        ...BOOTSTRAP.stepOrder.filter((step) => !['budget', 'summary'].includes(step))] };
    for (const edited of [false, true]) {
        const server = completionServer({ posted: (count) => (count === 1 ? SAVE_TIMEOUT : settingsBusy) });
        await withWizard(budgetFirst, `save=busy-retry-${edited}`, async ({ doc }) => {
            doc.getElementById('next-btn').fire('click');   // Budget → Summary
            doc.getElementById('next-btn').fire('click');   // "Start Ouroboros": attempt A, unknown
            await settle();
            const [first] = server.sent;
            server.attempts[first] = { saved: true };
            doc.getElementById('check-save-btn').fire('click');
            await settle();
            assert.match(doc.getElementById('root').innerHTML, /This save is stored\./);
            if (edited) {
                doc.getElementById('back-btn').fire('click');   // Summary → Budget
                const total = doc.getElementById('total-budget');
                total.value = '42';
                total.fire('input');
                doc.getElementById('next-btn').fire('click');   // Budget → Summary
            }
            doc.getElementById('next-btn').fire('click');   // "Retry save": attempt B, refused before writing
            await settle();
            assert.equal(server.sent.length, 2);
            let html = doc.getElementById('root').innerHTML;
            assert.match(html, /nothing was written — try again — This retry was not saved\. The earlier save may still be finishing; Check status reads that save\./);
            assert.match(html, /class="btn btn-primary" id="check-save-btn"/, 'the earlier save stays checkable');
            doc.getElementById('check-save-btn').fire('click');
            await settle();
            assert.equal(server.requests.at(-1), server.readBack(0), 'what is checked is A, the save that may still finish');
            server.attempts[first] = { saved: true, receipt: receipt('advanced', false) };
            doc.getElementById('check-save-btn').fire('click');
            await settle();
            html = doc.getElementById('root').innerHTML;
            if (!edited) {
                assert.deepEqual(server.replaced, ['/'], 'A carried exactly the values shown, so its receipt completes them');
                return;
            }
            assert.deepEqual(server.replaced, [], 'A\'s receipt never completes values it did not carry');
            assert.match(html, /The earlier save is confirmed, but it does not contain the values shown now\. Start Ouroboros to save them\./);
            assert.match(html, /class="btn btn-primary" id="next-btn"[^>]*>Start Ouroboros</);
            assert.doesNotMatch(html, /id="check-save-btn"/);
        }, { fetch: server.fetch, location: server.location });
    }
});

test('starter skills or hub trust changed after a stored save are values its receipt does not complete', async () => {
    // The Summary's starter ticks and hub trust ride in the same POST as the settings. A is stored, the owner
    // changes one of them, Retry B is refused before writing: A's receipt is reported without completing the
    // draft, because A never carried the choice now shown.
    const settingsBusy = { status: 503, body: { code: 'settings_busy', saved: false,
        error: 'another settings write is still in progress after 30s; nothing was written — try again' } };
    const starter = { groups: [{ category: 'research', items: [{ id: 'hub/notes', name: 'Notes', recommended: true },
        { id: 'hub/papers', name: 'Papers' }] }], hub_rows: [{ id: 'ouroboros-hub', name: 'Ouroboros hub', part: 'official', trust: 'trusted' }] };
    const changes = {
        trust: { type: 'click', target: { closest: (selector) => (selector === '[data-starter-trust]'
            ? { dataset: { starterTrust: 'ouroboros-hub', trust: 'review' } } : null) } },
        tick: { type: 'change', target: { closest: (selector) => (selector === '[data-starter-item]'
            ? { checked: false, dataset: { starterItem: 'hub/notes' }, closest: () => null } : null) } },
    };
    for (const [label, change] of Object.entries(changes)) {
        const server = completionServer({ posted: (count) => (count === 1 ? SAVE_TIMEOUT : settingsBusy), starter });
        const host = inertElement();   // the Summary's starter row mounts here on every render
        const prepare = (doc) => {
            const root = doc.getElementById('root');
            const query = root.querySelector;
            root.querySelector = (selector) => (selector === '[data-starter-skills]' ? host : query(selector));
        };
        await withWizard(SUMMARY_FIRST, `save=starter-${label}`, async ({ doc }) => {
            await settle();   // the starter list is read
            doc.getElementById('next-btn').fire('click');   // attempt A: unknown
            await settle();
            const [first] = server.sent;
            assert.deepEqual(server.bodies[0].skill_source_trust, { 'ouroboros-hub': 'trusted' }, label);
            assert.deepEqual(server.bodies[0].starter_skills, ['hub/notes'], label);
            server.attempts[first] = { saved: true };
            doc.getElementById('check-save-btn').fire('click');
            await settle();
            host.fire(change.type, change);   // the owner changes a starter choice
            doc.getElementById('next-btn').fire('click');   // "Retry save": B, refused before writing
            await settle();
            assert.notDeepEqual([server.bodies[1].skill_source_trust, server.bodies[1].starter_skills],
                [server.bodies[0].skill_source_trust, server.bodies[0].starter_skills], `${label}: B sent the changed choice`);
            assert.match(doc.getElementById('root').innerHTML, /This retry was not saved\. The earlier save may still be finishing/, label);
            server.attempts[first] = { saved: true, receipt: receipt('advanced', false) };
            doc.getElementById('check-save-btn').fire('click');
            await settle();
            assert.deepEqual(server.replaced, [], `${label}: A's receipt does not complete a choice A never sent`);
            assert.match(doc.getElementById('root').innerHTML,
                /The earlier save is confirmed, but it does not contain the values shown now\. Start Ouroboros to save them\./, label);
        }, { fetch: server.fetch, location: server.location, prepare });
    }
});

test('the summary step stages the language and applies it only after the completion transaction', async () => {
    // The harness renders inert elements, so the control itself is exercised in settings_language.test.js
    // (`stage` hands the choice over instead of writing). The wizard's part is the order: bind in
    // staging mode, then the one language writer after `completeOnboardingAtomically` and before the
    // completion is announced — a write before it would create settings.json ahead of the transaction.
    const fs = await import('node:fs/promises');
    const source = await fs.readFile(new URL('../modules/onboarding_wizard.js', import.meta.url), 'utf8');
    assert.match(source, /stage: \(value\) => \{ state\.languageChoice = value; \} \}\)/);
    const complete = source.indexOf('const result = await completeOnboardingAtomically(payload);');
    const apply = source.indexOf('await applyStagedLanguage();', complete);
    const announce = source.indexOf('announceCompletion(result);', complete);
    assert.ok(complete > 0 && apply > complete && announce > apply, 'complete → apply the staged language → announce');
    assert.match(source, /await saveLanguageChoice\(choice\)/, 'the shared writer, not a second path');
    // The other verified-success path — an unknown save whose own receipt the attempt read-back returned —
    // applies the staged language too, and the re-mounted control gets the draft back.
    const recovered = source.indexOf('const outcome = await readCompletionAttempt(attempt);');
    assert.ok(recovered > 0 && source.indexOf('if (!(await applyStagedLanguage())) {', recovered) < source.indexOf('announceCompletion(', recovered));
    assert.match(source, /bindLanguageSettings\(root, \{ staged: state\.languageChoice, stage:/);
    // A completion whose settings landed but whose later step failed (`saved: true`) applies it as well;
    // a refusal that wrote nothing (`saved: false`) must not — that would be the write before completion again.
    assert.match(source, /if \(notice\.saved\) await applyStagedLanguage\(\);/);
});

test('a staged language whose writer is still busy keeps the wizard open; the next check applies it and proceeds', async () => {
    // The completion timed out (503, `saved: null`) and its read-back then returns the attempt's receipt, while
    // the finishing save still holds the settings document: the language writer answers 503. The staged choice
    // must not be dropped with the page — the wizard stays, and the next "Check status" applies it.
    const staged = { ...SUMMARY_FIRST, initialState: { ...SUMMARY_FIRST.initialState, languageChoice: 'en' } };
    const server = completionServer({ language: [
        [503, { ok: false, error: 'another settings save is still running', code: 'settings_busy' }],
        [200, { language: '', english: true, chosen: true, entries: {}, revision: 0, languages: [] }],
    ] });
    const warn = console.warn;
    console.warn = () => {};
    try {
        await withWizard(staged, 'save=timeout-language-busy', async ({ doc }) => {
            doc.getElementById('next-btn').fire('click');   // "Start Ouroboros" → 503, outcome unknown
            await settle();
            assert.deepEqual(server.requests, ['POST /api/onboarding/complete'], 'nothing is written for the language before the save is known to have landed');
            server.attempts[server.sent[0]] = { saved: true, receipt: receipt('advanced', false) };
            doc.getElementById('check-save-btn').fire('click');
            await settle();
            assert.deepEqual(server.requests.slice(1), [server.readBack(0), 'POST /api/ui/i18n/language']);
            assert.equal(server.replaced.length, 0, 'the wizard does not leave with the choice unapplied');
            const html = doc.getElementById('root').innerHTML;
            assert.match(html, /Setup is saved\. The interface language is still being applied/);
            assert.match(html, /id="check-save-btn"/, 'the same action retries');
            doc.getElementById('check-save-btn').fire('click');
            await settle();
            assert.deepEqual(server.requests.slice(3), [server.readBack(0), 'POST /api/ui/i18n/language']);
            assert.deepEqual(server.replaced, ['/'], 'applied: the wizard proceeds as it does on a receipt');
        }, { fetch: server.fetch, location: server.location });
    } finally {
        console.warn = warn;
    }
});

test('a staged language the gateway refuses for good does not hold the finished setup', async () => {
    // A failure a retry cannot fix (here: the gateway cannot work out the typed name) is logged and the
    // completed setup proceeds; the owner picks the language in Settings → Appearance, which says why.
    const staged = { ...SUMMARY_FIRST, initialState: { ...SUMMARY_FIRST.initialState, languageChoice: 'Quenya' } };
    const server = completionServer({ language: [
        [400, { ok: false, saved: false, code: 'language_needs_model', error: 'no credentialed model' }],
    ] });
    const warn = console.warn;
    const warned = [];
    console.warn = (...args) => { warned.push(String(args[0])); };
    try {
        await withWizard(staged, 'save=timeout-language-refused', async ({ doc }) => {
            doc.getElementById('next-btn').fire('click');
            await settle();
            server.attempts[server.sent[0]] = { saved: true, receipt: receipt('advanced', false) };
            doc.getElementById('check-save-btn').fire('click');
            await settle();
            assert.deepEqual(server.requests, ['POST /api/onboarding/complete', server.readBack(0), 'POST /api/ui/i18n/language']);
            assert.deepEqual(server.replaced, ['/']);
            assert.ok(warned.some((line) => line.includes('language not applied yet')));
        }, { fetch: server.fetch, location: server.location });
    } finally {
        console.warn = warn;
    }
});

test('the summary warns, and still offers Start, when no reviewer reads the work, in every Access', async () => {
    // Completion closes the wizard, so a save warning would never be read: the summary says it before the save.
    const reviewer = (id, target, delivery) => ({
        subagent_id: id, recommended_use: `use ${id}`, review_eligible: true,
        route: { kind: 'api_model', target_id: target }, ...(delivery ? { delivery } : {}),
    });
    const packetOnly = { enabled: true, items: [reviewer('packet-a', 'openai/gpt-5.6-sol', 'packet'), reviewer('packet-b', 'anthropic/claude-fable-5', 'packet')] };
    const withReader = { ...packetOnly, items: [...packetOnly.items, reviewer('reader', 'x-ai/grok-4.6')] };
    const summaryHtml = async (query, initial) => {
        let html = '';
        const bootstrap = {
            ...BOOTSTRAP,
            stepOrder: ['summary', ...BOOTSTRAP.stepOrder.filter((step) => step !== 'summary')],
            initialState: { ...BOOTSTRAP.initialState, ...initial },
        };
        await withWizard(bootstrap, query, ({ doc }) => { html = doc.getElementById('root').innerHTML; });
        return html;
    };
    const warning = /data-review-pool-warning>Every reviewer is a Packet row, so none reads the repository/;

    for (const [query, initial] of [
        ['pool=packet', { availableSubagents: packetOnly }],
        ['pool=packet-cyber-pro', { runtimeMode: 'cyber_pro', availableSubagents: packetOnly }],
    ]) {
        const warned = await summaryHtml(query, initial);
        assert.match(warned, warning, query);
        assert.match(warned, /Start Ouroboros/, 'a warning, never a refusal');
    }
    assert.match(await summaryHtml('pool=reader', { availableSubagents: withReader }), /data-review-pool-warning hidden><\/div>/);
});

// With only a named key, the built-in key field and its note stay folded in More options.
// Summary shows the same routing notice before Start on either path.
test('before Start the summary says once how AI/ML API routes requests, for a flat or a named key that can send', async () => {
    const note = BOOTSTRAP.contract.providerFields.find((field) => field.settingKey === 'AIMLAPI_API_KEY').note;
    assert.match(note, /does not request zero data retention/);
    const named = (extra = {}) => ({ kind: 'aimlapi', name: 'team', api_key: BOOTSTRAP.secretPlaceholder || '***', enabled: true, ...extra });
    const summaryHtml = async (query, initial) => {
        let html = '';
        const bootstrap = { ...BOOTSTRAP, stepOrder: ['summary', ...BOOTSTRAP.stepOrder.filter((step) => step !== 'summary')],
            initialState: { ...BOOTSTRAP.initialState, ...initial } };
        await withWizard(bootstrap, query, ({ doc }) => { html = doc.getElementById('root').innerHTML; });
        return html;
    };
    const shown = new RegExp(`</details>[\\s\\S]*<div class="wizard-inline-note" data-routing-notice>${note.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')}</div>`);
    for (const [query, initial] of [['named-only', { connections: [named()] }], ['flat', { aimlapiKey: 'fixture-key-not-real' }],
        ['flat-and-named', { aimlapiKey: 'fixture-key-not-real', connections: [named()] }]]) {
        const html = await summaryHtml(query, initial);
        assert.match(html, shown, `${query}: visible after the folded assignments, never inside them`);
        assert.equal(html.split('does not request zero data retention').length, 2, `${query}: said once on the screen`);
        assert.match(html, /Start Ouroboros/);
    }
    // A key switched off, holding no credential, or none at all: nothing to claim.
    for (const [query, initial] of [['disabled', { connections: [named({ enabled: false })] }],
        ['unconfigured', { connections: [named({ api_key: '' })] }], ['none', {}]]) {
        const html = await summaryHtml(query, initial);
        assert.match(html, /data-routing-notice hidden><\/div>/, query);
        assert.doesNotMatch(html, /does not request zero data retention/, query);
    }
});

// Hopscotch is added in Settings. Setup offers no entry of it, keeps a saved key, and never asks its catalog as a server of the owner's own.
test('setup has no Hopscotch entry, and a saved Hopscotch key beside a manual server leaves the model loader to that server', async () => {
    const base_url = 'https://api.hopscotchlabs.ai/v1';
    const connections = [{ kind: 'openai-compatible', name: 'hopscotch-ab12cd', label: 'Team', profile: 'hopscotch', base_url, api_key: '***' },
        { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: 'https://lab.invalid/v1', api_key: '***' }];
    const at = (step, initial = {}) => ({ ...BOOTSTRAP, stepOrder: [step, ...BOOTSTRAP.stepOrder.filter((each) => each !== step)],
        initialState: { ...BOOTSTRAP.initialState, ...initial } });
    const html = (doc) => doc.getElementById('root').innerHTML;
    await withWizard(at('accounts'), 'hopscotch-first-run', ({ doc }) => {
        assert.match(html(doc), /data-connection-preset="kimi/, 'the entries of the first run are drawn');
        assert.doesNotMatch(html(doc), /hopscotch/i);
    });
    const asked = [];
    const fetch = async (url, init = {}) => {
        if (String(url) === '/api/openai-compatible/models') asked.push(JSON.parse(init.body));
        return { ok: true, status: 200, json: async () => ({ models: [] }), text: async () => '{}' };
    };
    await withWizard(at('models', { freshInstall: false, connections }), 'hopscotch-beside-manual', async ({ doc }) => {
        const [, options] = html(doc).match(/id="compatible-model-source">(.*?)<\/select>/);
        assert.deepEqual([...options.matchAll(/value="([^"]*)"/g)].map(([, value]) => value), ['openai-compatible@lab']);
        doc.getElementById('compatible-model-source').value = 'openai-compatible@lab';
        await doc.getElementById('load-compatible-models').fire('click');
        for (let i = 0; i < 20 && !asked.length; i += 1) await new Promise((resolve) => setImmediate(resolve));
        assert.deepEqual(asked, [{ baseUrl: 'https://lab.invalid/v1', apiKey: '***', connection: 'lab' }]);
    }, { fetch });
});

test('reopened Hopscotch wizard Summary names saved Main and reviewer from the same key', async () => {
    const { Stub } = await import('./helpers/settings_dom.js');
    const main = 'openai-compatible@hopscotch-team::z-ai/glm-5.3';
    const reviews = [main, `${main}-flash`, `${main}-preview`, 'openai-compatible@manual::z-ai/glm-5.3',
        'openai-compatible@membership::k3.1-pro', 'openrouter::some/other-reviewer'];
    const availableSubagents = { enabled: true, items: reviews.map((target_id, i) => ({ subagent_id: `reviewer-${i}`,
        enabled: true, review_eligible: true, effort: i % 2 ? '' : 'none', route: { kind: 'api_model', target_id } })) };
    const bootstrap = { ...BOOTSTRAP, stepOrder: ['summary'], initialState: { ...BOOTSTRAP.initialState,
        freshInstall: false, mainModel: main, automaticModels: [], availableSubagents,
        connections: [
            { kind: 'openai-compatible', name: 'hopscotch-team', label: 'Team', profile: 'hopscotch',
                base_url: 'https://api.hopscotchlabs.ai/v1', api_key: '***' },
            { kind: 'openai-compatible', name: 'manual', label: 'Manual',
                base_url: 'https://api.hopscotchlabs.ai/v1', api_key: '***' },
            { kind: 'openai-compatible', name: 'membership', label: 'Review', profile: 'kimi-code',
                base_url: 'https://api.kimi.ai/coding/v1', api_key: '***' },
        ] } };
    await withWizard(bootstrap, 'hopscotch-reviewer-summary', ({ doc }) => {
        const summary = [...doc.getElementById('root').querySelectorAll('.summary-kv')];
        const value = (label) => summary.find((row) => row.querySelector('strong')?.textContent.trim() === label)
            ?.querySelector('span')?.textContent.trim() || '';
        assert.equal(value('Main model'), 'Hopscotch · Team · z-ai/glm-5.3');
        const reviewers = value('Reviewers');
        for (const expected of ['Hopscotch · Team · z-ai/glm-5.3 · Requested effort: None',
            'Hopscotch · Team · z-ai/glm-5.3-flash · Requested effort: Auto',
            'Hopscotch · Team · z-ai/glm-5.3-preview · Effort: none',
            'openai-compatible@manual::z-ai/glm-5.3 · Effort: Auto',
            'Review · membership key · k3.1-pro · Effort:', 'openrouter::some/other-reviewer · Effort:']) {
            assert.ok(reviewers.includes(expected), expected);
        }
    }, { prepare(doc) { const root = new Stub('div'), byId = doc.getElementById; doc.getElementById = (id) => (id === 'root' ? root : byId(id)); } });
});

// Audit 05.11 item 13: with a subscription, Summary says what an exhausted quota does. A set Fallback continues the
// work before any wait (PR #1443); without one the work waits for the reset. A model row names its source in words.
test('Summary says what an exhausted subscription quota does, with and without a Fallback', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    let unlabelled = false;   // a source record that states no label of its own
    const fetch = async (url, init = {}) => {
        let body = {};
        if (String(url) === '/api/model-catalog?view=sources' || String(url).startsWith('/api/onboarding/model-catalog')) {
            body = unlabelled
                ? { ...subscription.catalog, model_sources: subscription.catalog.model_sources
                    .map(({ id, credentialHarness }) => ({ id, credentialHarness })) }
                : subscription.catalog;
        }
        else if (String(url) === '/api/claudexor/status') body = subscription.status;
        else if (String(url) === '/api/onboarding/subagents/preview') {
            const payload = JSON.parse(init.body);
            body = { ok: true, available_subagents: { enabled: true, items: [] }, known_spend_gaps: gaps, partly_counted_spend: partly,
                model_settings: Object.fromEntries(Object.keys(subscription.preview.model_settings).map((key) => [key, payload[key]])) };
        }
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    let gaps = [], partly = [];
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    // Walk from Accounts (where the connected subscription is observed) to Summary.
    const summary = async (query, fallbackModel, mainModel = 'claudexor::codex=gpt-test', openrouterKey = '') => {
        let html = '', budget = '', mind = '';
        const bootstrap = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, openrouterKey, mainModel, fallbackModel, automaticModels: [] } };
        await withWizard(bootstrap, query, async ({ doc }) => {
            await settle();
            for (const step of BOOTSTRAP.stepOrder.slice(1)) {
                doc.getElementById('next-btn').fire('click');
                await settle();
                if (step === 'consciousness') mind = doc.getElementById('root').innerHTML;
                if (step === 'budget') budget = doc.getElementById('root').innerHTML;  // the Budget step's quota card
            }
            html = doc.getElementById('root').innerHTML;
        }, { fetch });
        return { html, budget, mind };
    };
    const [account] = subscription.status.profiles.profiles;
    account.profile.display_name = 'Quill';
    subscription.status.quota = [];
    subscription.status.quota_absences = [{ subject: { harness: account.profile.harness_id, subject_id: account.profile.profile_id }, reason: 'refresh_failed', detail: 'quill: HTTP 500' }];
    const waits = await summary('quota-without-fallback', '');
    // An account's own name and the engine's words beside it are never asked of the translator; the card's words are.
    const { page, asked } = overlaid(() => waits.budget.match(/<h3>Subscription quota<\/h3>[^]*?<p/)[0].slice(0, -2));
    assert.deepEqual([page.querySelector('strong').textContent, page.querySelector('.subscription-quota-row').textContent],
        ['Quill', 'QuillUsage refresh failed · quill: HTTP 500']);
    assert.deepEqual(asked, ['Subscription quota', 'Usage refresh failed', 'Usage unavailable']);
    const quotaNote = ({ budget }) => budget.match(/<h3>Subscription quota<\/h3>[^]*?<p class="field-note">([^<]+)<\/p>/)?.[1];
    const quotaSummary = ({ html }) => html.match(/<strong>When quota runs out<\/strong><span>([^<]+)<\/span>/)?.[1];
    assert.ok(quotaNote(waits), 'the Budget step shows a quota explanation');
    assert.match(waits.html, /Codex · gpt-test · Auto rotation/, 'a subscription source by its catalog label, not its id');
    // The walked page (owner 2026-11-23): Main among the first-hour choices by its source and model, every role whole
    // behind the one disclosure; on the way, each Consciousness position said what it does while the owner is away.
    assert.match(waits.html, /data-summary-part="choices">[\s\S]*?<strong>Main model<\/strong><span>Codex · gpt-test<\/span>/);
    assert.match(waits.html, /<details class="ui-disclosure summary-assignments" data-summary-assignments>\s*<summary>Models, agents and reviewers<\/summary>[\s\S]*?<strong>Main<\/strong><span>Codex · gpt-test · Auto rotation/);
    const said = (words) => words.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/'/g, '&#39;');
    for (const [value, away] of [['off', 'offAway'], ['on', 'onAway']]) {
        assert.match(waits.mind, new RegExp(`data-consciousness-choice="${value}"[^>]*>[^]*?<p>${said(BOOTSTRAP.consciousnessOffer.words[away])}</p>\\s*</button>`));
    }
    // A record that states no label of its own still names its source by the one visual answer every other surface
    // draws — the program its credential is reached with — never by the raw id's spelling. Both rows that say the
    // connected source agree.
    unlabelled = true;
    const own = await summary('quota-source-without-label', '');
    unlabelled = false;
    assert.match(own.html, /Codex · gpt-test · Auto rotation/, 'the program the record binds, in words');
    assert.match(own.html, />Codex subscription · no API key</, 'the access row names it the same way');
    assert.doesNotMatch(own.html, /\bcodex · gpt-test|>codex subscription/, 'never the source id as a name');
    assert.equal(quotaNote(waits), quotaSummary(waits), 'Budget and Summary agree when no Fallback is set');
    const routed = await summary('quota-with-fallback', 'openai/gpt-5.6-luna');
    assert.notEqual(quotaNote(routed), quotaNote(waits), 'adding a Fallback changes the explanation');
    assert.match(routed.html, /OpenRouter · openai\/gpt-5\.6-luna/, 'the Fallback row names its source in words');
    assert.equal(quotaNote(routed), quotaSummary(routed), 'Budget and Summary agree when a Fallback is set');
    for (const { html } of [waits, routed]) assert.doesNotMatch(html, /wait and auto-continue on reset/);
    // Codex connected while every slot runs on an API route: no quota serves a model, so no such row.
    const api = await summary('quota-api-main', '', 'google/gemini-3.8-flash', 'sk-or-v1-test-not-a-secret');
    assert.match(api.html, /Total API budget/, 'the walk reached Summary');
    assert.doesNotMatch(api.html, /When quota runs out/);
    // The Consciousness step names the subscription's quota only where a subscription alone pays for its wakes.
    const quota = BOOTSTRAP.consciousnessOffer.words.subscriptionCost.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    assert.match(waits.mind, new RegExp(quota.replace(/'/g, '&#39;')));
    assert.doesNotMatch(api.mind, /subscription&#39;s quota/);
    assert.match(api.mind, /data-consciousness-step/, 'the walk passed the Consciousness step');
    // The limits step says what its limits cannot count, as the preview of this draft names it (Dashboard › Costs'
    // line); with nothing named the line is hidden.
    assert.match(api.budget, /id="budget-gaps"[^>]* hidden><\/div>/);
    gaps = ['Light', 'Web search'];
    const uncounted = await summary('limits-not-counted', '', 'google/gemini-3.8-flash', 'sk-or-v1-test-not-a-secret');
    assert.match(uncounted.budget, /id="budget-gaps"[^>]*data-i18n-fmt="spend gaps">Not counted: Light, Web search \(price unknown\)\.<\/div>/);
    // What the draft counts only under a condition shares that one line (Dashboard › Costs' words).
    gaps = [];
    partly = [{ name: 'all model roles', condition: 'off_peak_usd' }, { name: 'Web search', condition: 'usd' }];
    const partial = await summary('limits-partly-counted', '', 'google/gemini-3.8-flash', 'sk-or-v1-test-not-a-secret');
    assert.match(partial.budget, /id="budget-gaps"[^>]*>Partly counted: all model roles \(text only, off-peak, USD only\); Web search \(USD only\)\.<\/div>/);
    // AI/ML API: counted only when its reply states a price, so the line says so (and never "Not counted").
    partly = [{ name: 'Main', condition: 'reported' }];
    const reported = await summary('limits-aimlapi-reported', '', 'google/gemini-3.8-flash', 'sk-or-v1-test-not-a-secret');
    assert.match(reported.budget, /id="budget-gaps"[^>]*>Partly counted: Main \(when AI\/ML API reports a price\)\.<\/div>/);
    assert.doesNotMatch(reported.budget, /Not counted/);
    partly = [{ name: 'Fallback', condition: 'off_peak_usd' }, { name: 'Fallback', condition: 'reported' }];
    const mixed = await summary('limits-mixed-conditions', '', 'google/gemini-3.8-flash', 'sk-or-v1-test-not-a-secret');
    assert.match(mixed.budget, /id="budget-gaps"[^>]*>Partly counted: Fallback \(text only, off-peak, USD only · when AI\/ML API reports a price\)\.<\/div>/);
});

// What the Consciousness step says its wakes spend follows how the draft reaches models: only subscriptions and Kimi Code
// membership keys (told apart by profile, whatever the key is named) spend quota; any key that bills by use keeps the
// separate-quota sentence; empty access never reaches the step. A local model beside a subscription is Codex parity.
test('the Consciousness step names the quota only where subscriptions and membership keys alone pay, and Off stays a choice', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const quota = BOOTSTRAP.consciousnessOffer.words.subscriptionCost.replace(/'/g, '&#39;');
    const kimi = (extra = {}) => ({ kind: 'openai-compatible', name: 'renamed-key', profile: 'kimi-code',
        base_url: 'https://api.kimi.ai/coding/v1', api_key: 'fixture-membership-only', ...extra });
    const local = { localSource: '/models/local-test.gguf', localRoutingMode: 'all' };
    const fetchFor = (connected, completions) => async (url, init = {}) => {
        const path = String(url);
        let body = {};
        if (path === '/api/model-catalog?view=sources' || path.startsWith('/api/onboarding/model-catalog')) body = subscription.catalog;
        else if (path === '/api/claudexor/status' && connected) body = subscription.status;
        else if (localRoute(path, 'status')) body = { status: 'offline', settings_application: stoppedSettingsApplication('offline') };
        else if (path === '/api/onboarding/complete') { completions?.push(JSON.parse(init.body)); body = { ok: true, runtime_mode: 'advanced', restart_required: false }; }
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    // Walk Accounts → Next; the page it lands on is the answer.
    const afterAccounts = async (query, { connected = false, ...initial }) => {
        let html = '';
        const bootstrap = { ...BOOTSTRAP, stepOrder: ['accounts', 'consciousness'], initialState: { ...BOOTSTRAP.initialState, ...initial } };
        await withWizard(bootstrap, `quota-matrix=${query}`, async ({ doc }) => {
            await settle();
            doc.getElementById('next-btn').fire('click');
            await settle();
            html = doc.getElementById('root').innerHTML;
        }, { fetch: fetchFor(connected) });
        return html;
    };
    for (const [name, initial, quotaOnly] of [
        ['Kimi key alone', { connections: [kimi()] }, true],
        ['Kimi key and a connected subscription', { connections: [kimi()], connected: true }, true],
        ['a connected subscription alone', { connected: true }, true],
        ['a subscription beside a local model', { ...local, connected: true }, true],
        ['Kimi key beside an API key', { connections: [kimi()], openrouterKey: 'fixture-router-not-a-secret' }, false],
        ['Kimi key beside an API key and a subscription', { connections: [kimi()], openrouterKey: 'fixture-router-not-a-secret', connected: true }, false],
        ['a turned-off Kimi key beside an API key', { connections: [kimi({ enabled: false })], openrouterKey: 'fixture-router-not-a-secret' }, false],
        ['a turned-off Kimi key beside a local model', { connections: [kimi({ enabled: false })], ...local }, false],
        ['a local model alone', local, false],
        ['an API key alone', { openrouterKey: 'fixture-router-not-a-secret' }, false],
    ]) {
        const html = await afterAccounts(name.replace(/\W+/g, '-'), initial);
        assert.match(html, /data-consciousness-step/, `${name}: the walk reached the step`);
        assert.equal(html.includes(quota), quotaOnly, `${name}: quota sentence ${quotaOnly ? 'said' : 'not said'}`);
        assert.equal(html.includes('Subscription quota is separate'), !quotaOnly, `${name}: separate-quota sentence ${quotaOnly ? 'absent' : 'present'}`);
        assert.match(html, /data-consciousness-choice="on" aria-pressed="true"/, `${name}: On is the default`);
    }
    // Empty access keeps Accounts' own gate: Next leaves the step where it is.
    assert.doesNotMatch(await afterAccounts('quota-matrix-empty', {}), /data-consciousness-step/);
    // Off is a deliberate choice that Start carries, with a Kimi key as with any other access; untouched, the step starts On.
    for (const choice of ['on', 'off']) {
        const completions = [];
        let buttons = [];
        const bootstrap = { ...BOOTSTRAP, stepOrder: ['consciousness', 'summary'], initialState: { ...BOOTSTRAP.initialState, connections: [kimi()],
            mainModel: 'openai-compatible@renamed-key::k3.1-pro', fallbackModel: '', automaticModels: [] } };
        const prepare = (doc) => {
            buttons = ['off', 'on'].map((value) => {
                const button = inertElement();
                button.getAttribute = (key) => key === 'data-consciousness-choice' ? value : null;
                return button;
            });
            const root = doc.getElementById('root'), others = root.querySelectorAll;
            root.querySelectorAll = (selector) => selector === '[data-consciousness-choice]' ? buttons : others(selector);
        };
        await withWizard(bootstrap, `quota-matrix-choice=${choice}`, async ({ doc }) => {
            await settle();
            buttons[choice === 'off' ? 0 : 1].fire('click');
            doc.getElementById('next-btn').fire('click');   // Consciousness → Summary
            await settle();
            doc.getElementById('next-btn').fire('click');   // Start
            await settle();
        }, { fetch: fetchFor(false, completions), prepare });
        assert.equal(completions.at(-1)?.consciousness, choice === 'on', `Start carries ${choice}`);
    }
});

// Review r1 (Astra M1): pressing Update on Accounts can bring a catalog row the first preview did not have (Luna). A
// slot still holding what an earlier preview proposed is asked again, blank, so the next preview proposes from the new
// catalog and Light moves to Luna; a Main the owner set is sent as set, and nothing is proposed beside it.
// Review r2 (Carbon R2-MAJOR-1): slots are blanked only beside a Main that is itself asked again or blank (the server
// proposes nothing beside the owner's Main, so the limits must be computed for the slots as held).
// After #3833, ownership is per slot, not a coarse Models-step flag. An untouched
// slot still takes a later proposal in place while an edited one is kept; the preview blanks only the slots still
// holding a proposal, beside a Main asked again or blank.
test('a slot still holding a preview\'s proposal takes the proposal of a changed catalog; a Main the owner set is kept', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const [TEST, LUNA] = ['claudexor::codex=gpt-test', 'claudexor::codex=gpt-6-luna'];
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const location = { origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', hash: '', pathname: '/onboarding', replace() {} };
    let catalogChanged = false;  // the catalog lists Luna (pressed Update) from the next preview on
    const finish = async (query, initial, onModels = null) => {
        const previews = [], posted = [];
        catalogChanged = !onModels;
        const fetch = async (url, init = {}) => {
            let body = {};
            if (String(url) === '/api/onboarding/complete') {
                posted.push(JSON.parse(init.body));
                body = { ok: true, runtime_mode: 'advanced', restart_required: false };
            } else if (String(url) === '/api/model-catalog?view=sources' || String(url).startsWith('/api/onboarding/model-catalog')) body = subscription.catalog;
            else if (String(url) === '/api/claudexor/status') body = subscription.status;
            else if (String(url) === '/api/onboarding/subagents/preview') {
                const payload = JSON.parse(init.body);
                previews.push(payload);
                // As compile_model_settings: proposals only beside a Main awaiting one; Luna once the catalog lists it.
                const proposes = !payload.OUROBOROS_MODEL || payload.OUROBOROS_MODEL === BOOTSTRAP.initialState.mainModel;
                body = { ok: true, available_subagents: { enabled: true, items: [] }, known_spend_gaps: [], partly_counted_spend: [],
                    model_settings: proposes ? { OUROBOROS_MODEL: TEST, OUROBOROS_MODEL_LIGHT: catalogChanged && previews.length > 1 ? LUNA : TEST } : {} };
            }
            return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
        };
        const bootstrap = { ...BOOTSTRAP, freshInstall: true, initialState: { ...BOOTSTRAP.initialState, ...initial } };
        await withWizard(bootstrap, query, async ({ doc }) => {
            await settle();
            for (let step = 0; step < BOOTSTRAP.stepOrder.length; step += 1) {  // every step's Continue, then Start
                doc.getElementById('next-btn').fire('click'); await settle();
                if (step === 0 && onModels) { await onModels(doc); catalogChanged = true; await settle(); }
            }
        }, { fetch, location });
        assert.equal(posted.length, 1, 'the walk reached the completion POST');
        return { body: posted[0], previews };
    };
    const proposed = await finish('light-reproposed', {});
    assert.ok(proposed.previews.length > 1, 'a later preview was asked');
    const last = proposed.previews.at(-1);
    assert.deepEqual([last.OUROBOROS_MODEL, last.OUROBOROS_MODEL_LIGHT], ['', ''], 'the preview\'s own proposals are asked again');
    assert.deepEqual([proposed.body.OUROBOROS_MODEL, proposed.body.OUROBOROS_MODEL_LIGHT], [TEST, LUNA]);
    assert.ok(!proposed.previews.some((draft) => draft.OUROBOROS_MODEL === TEST),
        'when the wizard accepts every proposal, the compiled roster and limits need no held read');
    const automaticModels = BOOTSTRAP.initialState.automaticModels.filter((key) => key !== 'mainModel');
    const kept = await finish('owner-main-kept', { mainModel: TEST, automaticModels });
    assert.ok(kept.previews.length > 0 && kept.previews.every((draft) => draft.OUROBOROS_MODEL === TEST), 'a set Main is sent as set');
    assert.equal(kept.body.OUROBOROS_MODEL, TEST);
    assert.notEqual(kept.body.OUROBOROS_MODEL_LIGHT, LUNA, 'nothing is proposed beside a Main the owner set');
    // The roles editor's own input: the stand-in keeps one element per id, so the listener it bound is the one fired.
    const edit = (id, value) => async (doc) => { const input = doc.getElementById(id); input.value = value; input.fire('input'); };
    const OWNER_MAIN = 'claudexor::codex=main-owner', OWNER_VISION = 'claudexor::codex=vision-owner';
    const mainEdited = await finish('owner-main-edited', {}, edit('main-model', OWNER_MAIN));
    const asked = mainEdited.previews.filter((draft) => draft.OUROBOROS_MODEL === OWNER_MAIN);
    assert.ok(asked.length > 0, 'a preview was asked after Main was edited');
    assert.ok(asked.every((draft) => draft.OUROBOROS_MODEL_LIGHT === TEST), 'beside the owner\'s Main, Light is asked as held');
    assert.deepEqual([mainEdited.body.OUROBOROS_MODEL, mainEdited.body.OUROBOROS_MODEL_LIGHT], [OWNER_MAIN, TEST]);
    const visionEdited = await finish('owner-vision-edited', {}, edit('vision-model', OWNER_VISION));
    const held = visionEdited.previews.filter((draft) => draft.OUROBOROS_MODEL_VISION === OWNER_VISION);
    assert.ok(held.length > 0, 'a preview was asked after Vision was edited');
    assert.ok(held.every((draft) => draft.OUROBOROS_MODEL === '' && draft.OUROBOROS_MODEL_LIGHT === ''),
        'after an edit of Vision, the untouched Main and Light are asked again blank');
    assert.deepEqual([visionEdited.body.OUROBOROS_MODEL, visionEdited.body.OUROBOROS_MODEL_LIGHT, visionEdited.body.OUROBOROS_MODEL_VISION],
        [TEST, LUNA, OWNER_VISION], 'an untouched Light takes the updated catalog\'s proposal in place; Vision stays the owner\'s');
});

test('the first Main proposal lands after a Vision edit without applying the stale preview', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const main = subscription.preview.model_settings.OUROBOROS_MODEL;
    const vision = 'claudexor::codex=vision-owner';
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const reply = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) });
    const preview = (label, model_settings = {}) => reply({
        ...subscription.preview, ok: true, model_settings,
        available_subagents: { ...subscription.preview.available_subagents,
            items: [{ ...subscription.preview.available_subagents.items[0], recommended_use: `${label} reviewer` }] },
        known_spend_gaps: [`${label} limit`], partly_counted_spend: [],
    });
    const held = [], retried = [], posted = [];
    let phase = 'baseline';
    const fetch = async (url, init = {}) => {
        const path = String(url);
        if (path === '/api/claudexor/status') return reply(subscription.status);
        if (path.startsWith('/api/model-catalog') || path.startsWith('/api/onboarding/model-catalog')) return reply(subscription.catalog);
        if (path === '/api/onboarding/complete') {
            posted.push(JSON.parse(init.body));
            return reply({ ok: true, runtime_mode: 'advanced', restart_required: false });
        }
        if (path !== '/api/onboarding/subagents/preview') return reply({});
        const draft = JSON.parse(init.body);
        if (phase === 'held' || phase === 'retry') {
            return new Promise((release) => (phase === 'held' ? held : retried).push({ draft, release }));
        }
        return phase === 'baseline' ? preview('Baseline') : preview('Current', { OUROBOROS_MODEL: main });
    };
    const bootstrap = { ...BOOTSTRAP, freshInstall: true,
        initialState: { ...BOOTSTRAP.initialState, mainModel: '' },
        modelDefaults: { ...BOOTSTRAP.modelDefaults, openrouter: { ...BOOTSTRAP.modelDefaults.openrouter, main: '' } } };
    await withWizard(bootstrap, 'first-main-proposal-after-vision-edit', async ({ doc }) => {
        const el = (id) => doc.getElementById(id);
        const click = async () => { el('next-btn').fire('click'); await settle(); };
        const roster = () => el('onboarding-available-subagents').innerHTML;
        const limits = () => el('budget-gaps').textContent;
        await settle();
        phase = 'held';
        await click(); // Accounts → Models, without the first Main proposal.
        assert.match(el('root').innerHTML, /id="onboarding-model-roles"/);
        assert.ok(held.length > 0);
        assert.ok(held.every(({ draft }) => draft.OUROBOROS_MODEL === '' && draft.OUROBOROS_MODEL_VISION === ''));
        assert.equal(el('next-btn').disabled, true);
        el('vision-model').value = vision;
        el('vision-model').fire('input');
        phase = 'retry';
        for (const { release } of held) release(preview('Stale', { OUROBOROS_MODEL: 'claudexor::codex=stale-main' }));
        await settle();
        assert.equal(retried.length, 1, 'settling the invalidated preview asks again without another click');
        assert.deepEqual([retried[0].draft.OUROBOROS_MODEL, retried[0].draft.OUROBOROS_MODEL_VISION], ['', vision]);
        assert.doesNotMatch(roster(), /Stale reviewer/);
        assert.doesNotMatch(limits(), /Stale limit/);
        assert.equal(el('next-btn').disabled, true, 'the stale Main did not land');
        phase = 'current';
        retried[0].release(preview('Current', { OUROBOROS_MODEL: main }));
        await settle();
        assert.match(roster(), /Current reviewer/);
        assert.match(limits(), /Current limit/);
        assert.equal(el('next-btn').disabled, false, 'the first current proposal unlocks Models');
        for (const _step of bootstrap.stepOrder.slice(1)) await click();
    }, { fetch });
    assert.equal(posted.length, 1);
    assert.deepEqual([posted[0].OUROBOROS_MODEL, posted[0].OUROBOROS_MODEL_VISION], [main, vision]);
    assert.deepEqual(posted[0].OUROBOROS_SUBAGENTS.items.map((item) => item.recommended_use), ['Current reviewer']);
});

// A draft the preview refused (400) while Main awaits its first proposal is asked again by the next model
// edit, since Continue cannot ask while Main is blank. Here the refusal follows what was posted, a Vision context
// window of -1, and the override cleared to Auto posts the editor's whole map, empty. An engine that did not answer
// (503) is asked again by no edit, also when its refusal settles after one: it stands for the edited draft too.
for (const [status, code] of [[400, 'invalid_onboarding_settings'], [503, 'daemon_unavailable']]) {
test(`after a ${status} preview, a model edit ${status === 400 ? 'asks again' : 'asks nothing'} while Main awaits its first proposal`, async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const main = subscription.preview.model_settings.OUROBOROS_MODEL;
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const reply = (body, answer = 200) => ({ ok: answer < 400, status: answer, json: async () => body, text: async () => JSON.stringify(body) });
    const preview = (model_settings = {}) => reply({ ...subscription.preview, ok: true, model_settings });
    const refusal = reply({ ok: false, error: 'Not prepared in this test.', code, detail: 'Not prepared in this test.', can_skip: status === 503 }, status);
    const held = [], sent = [];
    let phase = 'baseline';
    const fetch = async (url, init = {}) => {
        const path = String(url);
        if (path === '/api/claudexor/status') return reply(subscription.status);
        if (path.startsWith('/api/model-catalog') || path.startsWith('/api/onboarding/model-catalog')) return reply(subscription.catalog);
        if (path !== '/api/onboarding/subagents/preview') return reply({});
        if (phase === 'baseline') return preview();
        if (phase === 'held') return new Promise((release) => held.push(release));
        const draft = JSON.parse(init.body);
        sent.push(draft);
        if (draft.skipSubscriptionPresets) return preview();  // finishing without agent defaults asks no engine
        // Refused for what was posted: a negative context window, or any draft while the engine is away (503).
        return status === 503 || (draft.OUROBOROS_MODEL_CONTEXT_WINDOWS?.vision ?? 0) < 0 ? refusal : preview({ OUROBOROS_MODEL: main });
    };
    // The stand-in keeps the Vision row, and its context window field, where the roles editor binds them.
    const windowField = inertElement(), visionRow = inertElement(), visionGroup = inertElement();
    visionRow.querySelector = (selector) => (selector === '[data-model-role-context]' ? windowField : inertElement());
    visionGroup.querySelector = (selector) => (selector === '[data-model-role="vision"]' ? visionRow : inertElement());
    const prepare = (doc) => {
        const nodes = { '[data-model-role-group="vision"]': visionGroup, '[data-model-role="vision"]': visionRow };
        doc.getElementById('onboarding-model-roles').querySelector = (selector) => nodes[selector] || inertElement();
    };
    const bootstrap = { ...BOOTSTRAP, freshInstall: true,
        initialState: { ...BOOTSTRAP.initialState, mainModel: '' },
        modelDefaults: { ...BOOTSTRAP.modelDefaults, openrouter: { ...BOOTSTRAP.modelDefaults.openrouter, main: '' } } };
    await withWizard(bootstrap, `refused-preview-then-edit-${status}`, async ({ doc }) => {
        const el = (id) => doc.getElementById(id);
        const editVision = (value) => { el('vision-model').value = value; el('vision-model').fire('input'); };
        const editWindow = (value) => { windowField.value = value; windowField.fire('input', { target: windowField }); };
        await settle();
        phase = 'held';
        el('next-btn').fire('click'); await settle();  // Accounts → Models, the first Main proposal in flight
        if (status === 400) editWindow('-1'); else editVision('claudexor::codex=vision-first');
        phase = 'live';
        for (const release of held) release(status === 400 ? preview({ OUROBOROS_MODEL: 'claudexor::codex=stale-main' }) : refusal);
        await settle();
        if (status === 400) {
            assert.equal(sent.length, 1, 'the invalidated preview asked once more, and that ask was refused');
            assert.deepEqual(sent[0].OUROBOROS_MODEL_CONTEXT_WINDOWS, { vision: -1 });
            assert.equal(el('next-btn').disabled, true, 'Main is still blank');
            editWindow(''); await settle();  // back to Auto
            assert.equal(sent.length, 2, 'the edit after the refused draft asks again, without a click');
            assert.deepEqual([sent[1].OUROBOROS_MODEL, sent[1].OUROBOROS_MODEL_CONTEXT_WINDOWS], ['', {}], 'the cleared override left the draft');
            assert.equal(el('next-btn').disabled, false, 'the first Main proposal landed');
        } else {
            assert.equal(sent.length, 0, 'a refusal settling after an edit is not asked again for the edited draft');
            assert.doesNotMatch(el('root').innerHTML, /skip-presets-btn/, 'Models draws no recovery (the stand-in answers any id)');
            editVision('claudexor::codex=vision-corrected'); await settle();
            assert.equal(sent.length, 0, 'a provider\'s failure is not asked again by an edit');
            assert.equal(el('next-btn').disabled, true);
            // A Main typed by hand leads on. The recovery stands on Summary, for the engine that still does not answer.
            el('main-model').value = 'claudexor::codex=owner-main'; el('main-model').fire('input'); await settle();
            for (const _step of bootstrap.stepOrder.slice(2)) { el('next-btn').fire('click'); await settle(); }
            assert.match(el('root').innerHTML, /id="skip-presets-btn"[\s\S]*>Start Ouroboros</);
            assert.equal(el('skip-presets-btn').hidden, false, 'it stands, with the offer to finish without agent defaults');
            el('skip-presets-btn').fire('click'); await settle();
            assert.equal(sent.at(-1).skipSubscriptionPresets, true);
            assert.match(el('onboarding-left-out-note').textContent, /defaults are skipped.*stay signed in/);
            assert.equal(el('skip-presets-btn').hidden, true, 'its way back stands with these words instead');
        }
    }, { fetch, prepare });
});
}

// Setup's reads and a recorded Start. The preview answers as the server: what it offers is limited to the slots the
// request names (`propose_models`) before the roster and limits are made for the request with it applied.
const SHIPPED = BOOTSTRAP.modelDefaults.openrouter;
const [TEST_MODEL, NEWER_MODEL, LUNA_MODEL] = ['gpt-test', 'gpt-newer', 'gpt-6-luna'].map((id) => `claudexor::codex=${id}`);
// compile_model_settings: over a blank Main or the shipped one without its key, and a blank or shipped Light beside it.
const offeredFor = (draft, main) => (draft.subscriptionsConnected && ['', SHIPPED.main].includes(draft.OUROBOROS_MODEL)
    ? { OUROBOROS_MODEL: main, ...(['', SHIPPED.light].includes(draft.OUROBOROS_MODEL_LIGHT) ? { OUROBOROS_MODEL_LIGHT: LUNA_MODEL } : {}) } : {});
function keptSetup(offer, hold = (_draft, answer) => answer) {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const reply = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) });
    const setup = { posted: [], drafts: [], connected: true,
        location: { origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', hash: '', pathname: '/onboarding', replace() {} } };
    setup.fetch = async (url, init = {}) => {
        const path = String(url);
        if (path === '/api/onboarding/complete') {
            setup.posted.push(JSON.parse(init.body));
            return reply({ ok: true, runtime_mode: 'advanced', restart_required: false });
        }
        if (path === '/api/claudexor/status') return reply(setup.connected ? subscription.status : {
            ...subscription.status, profiles: { ...subscription.status.profiles, profiles: [] } });
        if (path.startsWith('/api/model-catalog') || path.startsWith('/api/onboarding/model-catalog')) return reply(subscription.catalog);
        if (path !== '/api/onboarding/subagents/preview') return reply({});
        const draft = JSON.parse(init.body);
        setup.drafts.push(draft);
        const model_settings = Object.fromEntries(Object.entries(offer(draft)).filter(([key]) => draft.propose_models.includes(key)));
        const compiled = { ...draft, ...model_settings };
        const made = `for ${compiled.OUROBOROS_MODEL || 'blank'} on ${compiled.OUROBOROS_MODEL_LIGHT || 'Main'}`;
        return reply(await hold(draft, { ...subscription.preview, ok: true, model_settings,
            known_spend_gaps: [`limits ${made}`], partly_counted_spend: [],
            available_subagents: { ...subscription.preview.available_subagents,
                items: [{ ...subscription.preview.available_subagents.items[0], recommended_use: `roster ${made}` }] } }));
    };
    return setup;
}

for (const scenario of ['local', 'cloud-again', 'disconnected']) {
test(`${scenario}: subscription proposals leave local Vision and the held Main alone`, async () => {
    const visionKey = 'OUROBOROS_MODEL_VISION';
    const offeredVision = 'claudexor::codex=fixture-image';
    const ownerVision = 'claudexor::codex=owner-vision';
    const setup = keptSetup((draft) => {
        const offered = offeredFor(draft, TEST_MODEL);
        return offered.OUROBOROS_MODEL ? { ...offered, [visionKey]: offeredVision } : offered;
    });
    const bootstrap = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState,
        localSource: '/models/local-test.gguf', localRoutingMode: 'all' } };
    await withWizard(bootstrap, `preview-${scenario}`, async ({ doc }) => {
        const el = (id) => doc.getElementById(id);
        const click = async (id = 'next-btn') => { el(id).fire('click'); await settle(); };
        const type = (id, value) => { el(id).value = value; el(id).fire('input'); };
        await settle();
        await click();  // Accounts → Models, with a real eligible Main proposal from the stub compiler.
        const local = setup.drafts.filter((draft) => draft.subscriptionsConnected && draft.LOCAL_ROUTING_MODE === 'all');
        assert.ok(local.some((draft) => draft.propose_models.includes('OUROBOROS_MODEL')));
        assert.ok(local.every((draft) => !draft.propose_models.includes(visionKey) && draft[visionKey] === ''));
        if (scenario === 'cloud-again') {
            await click('back-btn');
            type('local-source', '');
            await click();
            assert.ok(setup.drafts.some((draft) => draft.subscriptionsConnected
                && draft.LOCAL_ROUTING_MODE === 'cloud' && draft.propose_models.includes(visionKey)));
        } else if (scenario === 'disconnected') {
            type('vision-model', ownerVision);
        }
        for (const _step of bootstrap.stepOrder.slice(2, -1)) await click();  // Models → Budget.
        if (scenario === 'disconnected') {
            const since = setup.drafts.length;
            setup.connected = false;
            await (await import('../modules/claudexor_status_store.js')).claudexorStatus.refresh();
            await settle();
            const lost = setup.drafts.slice(since).filter((draft) => !draft.subscriptionsConnected);
            assert.ok(lost.length > 0, 'the loss of the last account recompiled the roster');
            assert.ok(lost.every((draft) => draft.OUROBOROS_MODEL === TEST_MODEL
                && draft.OUROBOROS_MODEL_LIGHT === LUNA_MODEL && draft[visionKey] === ownerVision));
        }
        await click();  // Budget → Summary.
        await click();  // Start.
    }, { fetch: setup.fetch, location: setup.location });
    assert.equal(setup.posted.length, 1);
    assert.equal(setup.posted[0].OUROBOROS_MODEL, TEST_MODEL);
    assert.equal(setup.posted[0][visionKey], scenario === 'local' ? '' : scenario === 'cloud-again' ? offeredVision : ownerVision);
});
}

// Codex and Cursor signed in, over a preview and a Start that answer as the endpoints do: a draft that includes a program of
// `setup.broken` is refused by that name (`setup.away`: the engine does not answer, which names none); any other gets an
// agent for each included program, else the factory reviewer. `setup.saves`: what a Start that is not refused answers.
const CURSOR_MODEL = 'claudexor::cursor=grok-test';
function programSetup({ broken = ['cursor'], proposes = () => TEST_MODEL, connected = ['codex', 'cursor'], canExclude = (_draft, failed) => failed.length < 2 } = {}) {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const [personal] = subscription.status.profiles.profiles;
    const profiles = connected.map((harness_id) => ({ ...personal, profile: { ...personal.profile, harness_id } }));
    const accountPools = connected.map((harness_id) => ({ harness_id, next_up: { kind: 'profile', profileId: personal.profile.profile_id } }));
    const status = { ...subscription.status, profiles: { profiles, accountPools } };
    const catalog = { ...subscription.catalog, model_sources: [...subscription.catalog.model_sources, { id: 'cursor', label: 'Cursor', credentialHarness: 'cursor' }],
        items: [...subscription.catalog.items, { ...subscription.catalog.items[0], id: 'grok-test', value: CURSOR_MODEL, source_id: 'cursor' }] };
    const reply = (body, answer = 200) => ({ ok: answer < 400, status: answer, headers: { get: () => null }, json: async () => body, text: async () => JSON.stringify(body) });
    const setup = { status, broken, reason: 'empty', models: {}, away: false, accountsRead: true, previews: [], posted: [], checked: [], replaced: [],
        saves: { status: 200, body: { ok: true, runtime_mode: 'advanced', restart_required: false } },
        location: { origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', hash: '', pathname: '/onboarding', replace: (href) => setup.replaced.push(href) } };
    const included = (draft) => (draft.skipSubscriptionPresets ? [] : connected.filter((harness) => !draft.skipSubscriptionPresetsFor?.includes(harness)));
    const refusal = (draft) => {
        if (setup.away && included(draft).length) return reply({ ok: false, error: 'Agent defaults were not made.', code: 'daemon_unavailable',
            detail: 'The engine did not answer.', can_skip: true, saved: false }, 503);
        const programs = included(draft).filter((harness) => setup.broken.includes(harness))
            .map((harness) => ({ harness, reason: setup.reason, detail: `The engine listed no models for ${harness}.` }));
        return programs.length ? reply({ ok: false, error: 'Agent defaults were not made.', code: 'models_unavailable', detail: programs[0].detail,
            can_skip: true, saved: false, programs, can_exclude: canExclude(draft, programs) }, 503) : null;
    };
    setup.fetch = async (url, init = {}) => {
        const path = String(url), draft = init.body ? JSON.parse(init.body) : {};
        if (path === '/api/claudexor/status') return setup.accountsRead ? reply(status) : reply({ error: 'The engine did not answer.', code: 'daemon_unreachable' }, 503);
        if (path.startsWith('/api/model-catalog') || path.startsWith('/api/onboarding/model-catalog')) return reply(catalog);
        if (path === '/api/onboarding/complete') {
            setup.posted.push(draft);
            return refusal(draft) || reply(setup.saves.body, setup.saves.status);
        }
        const attempt = /^\/api\/onboarding\/complete\?attempt=(.+)$/.exec(path)?.[1];
        if (attempt) { setup.checked.push(attempt); return reply({ saved: null }); }
        if (path !== '/api/onboarding/subagents/preview') return reply({});
        setup.previews.push(draft);
        const main = draft.OUROBOROS_MODEL || proposes(draft);
        const items = included(draft).map((harness) => ({ subagent_id: harness, recommended_use: 'General tasks.', review_eligible: true,
            route: { kind: 'agent_session', target_id: `${harness}=${setup.models[harness] || `${harness}-test`}` } }));
        return refusal(draft) || reply({ ...subscription.preview, ok: true, known_spend_gaps: [], partly_counted_spend: [],
            model_settings: draft.propose_models.includes('OUROBOROS_MODEL') && main !== draft.OUROBOROS_MODEL ? { OUROBOROS_MODEL: main } : {},
            available_subagents: { enabled: true, items: items.length ? items : [{ subagent_id: 'review-1', recommended_use: 'Independent review.',
                review_eligible: true, minted_from: 'factory_default', route: { kind: 'api_model', target_id: main } }] } });
    };
    return setup;
}
// A first setup reached through subscriptions alone: Main awaits a proposal.
const NO_KEYS = { ...BOOTSTRAP, freshInstall: true, initialState: { ...BOOTSTRAP.initialState, mainModel: '' },
    modelDefaults: { ...BOOTSTRAP.modelDefaults, openrouter: { ...BOOTSTRAP.modelDefaults.openrouter, main: '', light: '', fallback: '' } } };
const hand = (doc) => {
    const el = (id) => doc.getElementById(id), press = async (id) => { el(id).fire('click'); await settle(); };
    return { el, press, line: () => el('root').querySelector('.wizard-error').firstElementChild.textContent,
        named: () => (el('onboarding-programs-row').hidden ? '' : el('onboarding-programs-note').textContent),
        toSummary: async () => { for (const id of ['quick-start-btn', 'next-btn', 'next-btn']) await press(id); } };
};
const agents = (draft) => draft.OUROBOROS_SUBAGENTS.items.map((row) => row.subagent_id);

test('a program that lists no models holds Review & start with the choice above; without it setup goes on and Start says the same', async () => {
    const setup = programSetup();
    await withWizard(NO_KEYS, 'left-out-at-accounts', async ({ doc }) => {
        const { el, press, line, named, toSummary } = hand(doc);
        await settle();
        assert.match(named(), /Cursor.*no models/);
        assert.equal(el('onboarding-access-row').hidden, true, 'the models row beneath does not repeat it');
        await press('quick-start-btn');
        assert.deepEqual([line(), /Start Ouroboros/.test(el('root').innerHTML)], ['Choose above how to continue.', false]);
        // Try again reads the accounts, the models and the set once more; Cursor still lists none.
        const asked = setup.previews.length;
        await press('onboarding-programs-retry');
        assert.ok(setup.previews.length > asked);
        assert.match(named(), /^Cursor listed no models\./);

        await press('onboarding-programs-skip');
        assert.deepEqual(setup.previews.at(-1).skipSubscriptionPresetsFor, ['cursor']);
        assert.deepEqual([named(), line()], ['', ''], 'chosen: nothing is asked any more');
        await toSummary();
        assert.match(el('root').innerHTML, /Codex, Cursor connected · no agents added for Cursor/, 'Summary says it in the Agents row');
        assert.equal(setup.posted.length, 0, 'no press but Start saves');
        await press('next-btn');
    }, { fetch: setup.fetch, location: setup.location });
    assert.equal(setup.posted.length, 1);
    assert.deepEqual([setup.posted[0].subscriptionsConnected, setup.posted[0].skipSubscriptionPresets, setup.posted[0].skipSubscriptionPresetsFor], [true, false, ['cursor']]);
    assert.deepEqual([agents(setup.posted[0]), setup.posted[0].OUROBOROS_MODEL], [['codex'], TEST_MODEL]);
    assert.equal(setup.posted[0].generatedSubagents, true, 'an untouched list of agent defaults is told as such');
    assert.ok(setup.previews.every((draft) => !('generatedSubagents' in draft)), 'to Start alone');
});

// The list was made while Cursor answered; Start checks again and refuses it by name. Each way on makes the untouched
// list anew: it is never sent back as if the owner had written it.
for (const [query, choose, expected, declared] of [
    ['try-again', async ({ press }, setup) => { setup.broken = []; await press('onboarding-programs-retry'); }, ['codex', 'cursor'], { generatedSubagents: true }],
    ['without-cursor', ({ press }) => press('onboarding-programs-skip'), ['codex'], { skipSubscriptionPresetsFor: ['cursor'], generatedSubagents: true }],
    ['skip', ({ press }) => press('skip-presets-btn'), ['review-1'], { skipSubscriptionPresets: true, generatedSubagents: undefined }],
]) {
test(`a refusal at Start names the program and saves nothing: ${query} makes the list anew for the next Start`, async () => {
    const setup = programSetup({ broken: [] });
    await withWizard(NO_KEYS, `refused-at-start-${query}`, async ({ doc }) => {
        const page = hand(doc), { el, press, line, named, toSummary } = page;
        await settle();
        await toSummary();
        assert.deepEqual([named(), el('skip-presets-btn').hidden], ['', true]);
        setup.broken = ['cursor'];
        await press('next-btn');  // Start Ouroboros
        assert.equal(setup.posted.length, 1);
        assert.match(named(), /Cursor.*no models/);
        assert.match(line(), /Nothing was saved.*Choose above/);
        assert.equal(el('skip-presets-btn').hidden, false);

        await choose(page, setup);
        assert.equal('OUROBOROS_SUBAGENTS' in setup.previews.at(-1), false, 'nobody edited the list');
        assert.deepEqual([named(), line(), el('skip-presets-btn').hidden], ['', '', true]);
        assert.equal(setup.posted.length, 1, 'the choice saves nothing');
        if (query !== 'try-again') assert.deepEqual([el('onboarding-left-out-row').hidden, el('onboarding-left-out-undo').disabled], [false, false], 'the way back may be pressed');
        await press('next-btn');
    }, { fetch: setup.fetch, location: setup.location });
    assert.deepEqual([setup.posted.length, agents(setup.posted.at(-1)), setup.replaced], [2, expected, ['/']]);
    for (const [key, value] of Object.entries({ subscriptionsConnected: true, skipSubscriptionPresets: false, ...declared })) assert.deepEqual(setup.posted.at(-1)[key], value, key);
});
}

test('a model gone by Start is said as gone, and Try again puts what is listed now into the next Start', async () => {
    const setup = programSetup({ broken: [] });
    await withWizard(NO_KEYS, 'model-gone-at-start', async ({ doc }) => {
        const { press, named, toSummary } = hand(doc);
        await settle();
        await toSummary();
        Object.assign(setup, { broken: ['cursor'], reason: 'incompatible' });
        await press('next-btn');
        assert.match(named(), /missing from Cursor/);
        Object.assign(setup, { broken: [], models: { cursor: 'cursor-newer' } });
        await press('onboarding-programs-retry');
        assert.equal(named(), '');
        await press('next-btn');
    }, { fetch: setup.fetch, location: setup.location });
    assert.deepEqual(setup.posted.map((draft) => [draft.generatedSubagents, ...draft.OUROBOROS_SUBAGENTS.items.map((row) => row.route.target_id)]),
        [[true, 'codex=codex-test', 'cursor=cursor-test'], [true, 'codex=codex-test', 'cursor=cursor-newer']]);
});

for (const [query, saves, checks] of [['unknown', SAVE_TIMEOUT, true],
    ['stored', { status: 500, body: { ok: false, saved: true, post_commit_failed: 'supervisor start', error: 'The supervisor did not start.' } }, false]]) {
test(`the ways on of a named refusal end with the next Start's answer (${query}), and only that Start is checked`, async () => {
    const setup = programSetup({ broken: [] });
    await withWizard(NO_KEYS, `named-then-${query}`, async ({ doc }) => {
        const { el, press, line, named, toSummary } = hand(doc);
        await settle();
        await toSummary();
        setup.broken = ['cursor'];
        await press('next-btn');
        assert.match(named(), /^Cursor listed no models\./);
        Object.assign(setup, { broken: [], saves });
        await press('next-btn');  // Start once more, with the list as it was
        assert.deepEqual([setup.posted.length, named(), el('skip-presets-btn').hidden], [2, '', true]);
        assert.match(line(), checks ? /The save result is unknown/ : /Your settings WERE written/);
        assert.equal(/id="check-save-btn"/.test(el('root').innerHTML), checks);
        if (checks) await press('check-save-btn');
        assert.deepEqual(setup.checked, checks ? [setup.posted[1].attempt_id] : []);
        assert.notEqual(setup.posted[0].attempt_id, setup.posted[1].attempt_id);
    }, { fetch: setup.fetch, location: setup.location });
});
}

for (const [outcome, saves] of [['unknown', SAVE_TIMEOUT],
    ['stored', { status: 500, body: { ok: false, saved: true, error: 'Supervisor failed.' } }], ['refused', null]]) {
test(`Start with an edited list keeps its ${outcome} result when the earlier Preview answers last`, async () => {
    const setup = programSetup({ broken: [] }), editor = accessEditorDom();
    const prepare = (doc) => {
        const byId = doc.getElementById;
        doc.getElementById = (id) => id === 'onboarding-available-subagents' ? editor.doc.getElementById() : byId(id);
    };
    let hold = false, release;
    const fetch = async (url, init) => {
        const answer = await setup.fetch(url, init);
        if (hold && String(url) === '/api/onboarding/subagents/preview') {
            return new Promise((resolve) => { release = () => resolve(answer); });
        }
        return answer;
    };
    await withWizard(NO_KEYS, `late-preview-${outcome}`, async ({ doc }) => {
        const { el, press, line, named } = hand(doc);
        await settle();
        await press('next-btn');
        editor.row().querySelector('[data-subagent-field="recommended_use"]').emit('input', 'My helper');
        for (const step of NO_KEYS.stepOrder.slice(2)) {
            hold = step === 'summary';
            setup.broken = hold && saves ? ['cursor'] : [];
            await press('next-btn');
        }
        assert.equal(typeof release, 'function');
        if (saves) setup.saves = saves;
        setup.broken = saves ? [] : ['cursor'];
        await press('next-btn');
        assert.equal(setup.posted[0].OUROBOROS_SUBAGENTS.items[0].recommended_use, 'My helper');
        hold = false;
        release();
        await settle();
        assert.equal(el('skip-presets-btn').hidden, Boolean(saves));
        if (saves) {
            assert.equal(named(), '');
            assert.match(line(), outcome === 'unknown' ? /unknown/ : /WERE written/);
        } else {
            assert.match(named(), /Cursor.*no models/);
            assert.match(line(), /Nothing was saved/);
            assert.equal(el('onboarding-programs-retry').disabled, false);
        }
        if (outcome === 'unknown') await press('check-save-btn');
        assert.deepEqual(setup.checked, outcome === 'unknown' ? [setup.posted[0].attempt_id] : []);
        assert.equal(setup.posted.length, 1);
        assert.deepEqual(setup.replaced, []);
    }, { fetch, location: setup.location, prepare });
});
}

test('OpenRouter Main can continue without Cursor when Claude Code has only an API key', async () => {
    const setup = programSetup({ connected: ['cursor'] });
    const { profiles, accountPools } = setup.status.profiles;
    profiles.push({ ...profiles[0], profile: { ...profiles[0].profile, harness_id: 'claude', credential_kind: 'api_key' } });
    accountPools.push({ harness_id: 'claude', next_up: { kind: 'api_key_route' } });
    const bootstrap = { ...BOOTSTRAP, freshInstall: true, initialState: { ...BOOTSTRAP.initialState, openrouterKey: BOOTSTRAP.secretPlaceholder } };
    await withWizard(bootstrap, 'key-only-claude', async ({ doc }) => {
        const { el, press } = hand(doc);
        await settle();
        assert.match(el('agents-outcome').textContent, /Signed in to Claude Code and Cursor/);
        assert.equal(setup.previews.at(-1).subscriptionsConnected, true);
        assert.equal(el('onboarding-programs-skip').textContent, 'Continue without Cursor');
        await press('onboarding-programs-skip');
        assert.equal(setup.previews.at(-1).subscriptionsConnected, false);
        for (const _step of bootstrap.stepOrder) await press('next-btn');
    }, { fetch: setup.fetch, location: setup.location });
    assert.deepEqual(setup.replaced, ['/']);
    const [sent] = setup.posted;
    assert.deepEqual([sent.OUROBOROS_MODEL, sent.subscriptionsConnected, sent.skipSubscriptionPresetsFor, agents(sent)],
        [SHIPPED.main, false, ['cursor'], ['review-1']]);
});

test('with only Cursor signed in, going on without it is offered while a key can carry setup: refused or cleared, it goes at once', async () => {
    // As the server judges it: by the key as the form spells it.
    const setup = programSetup({ connected: ['cursor'], canExclude: (draft) => Boolean(draft.OPENROUTER_API_KEY) });
    const keys = keyServer({ 'sk-or-refused': { ok: false, error: 'Invalid key' }, 'sk-or-works': { ok: true }, 'sk-or-other': { ok: false, error: 'Rate limited' } });
    const fetch = (url, init) => (String(url) === '/api/providers/test' ? keys : setup).fetch(url, init);
    const clear = Object.assign(inertElement(), { getAttribute: () => 'openrouter-key' });
    const prepare = (doc) => { const root = doc.getElementById('root'), all = root.querySelectorAll; root.querySelectorAll = (selector) => (selector === '[data-clear]' ? [clear] : all(selector)); };
    await withWizard(NO_KEYS, 'key-opens-the-way-on', async ({ doc }) => {
        const { el, press, named } = hand(doc), type = typeInto(doc);
        const offered = () => (el('onboarding-programs-skip').hidden ? '' : el('onboarding-programs-skip').textContent);
        await settle();
        assert.deepEqual([/^Cursor listed no models\./.test(named()), offered()], [true, '']);
        const typed = async (key) => {
            const since = setup.previews.length;
            type('openrouter-key', key);
            await settle();
            const typing = offered();
            assert.equal(setup.previews.length, since, 'nothing is asked while a key is typed');
            await leaveField(doc)('openrouter-key');
            assert.match(named(), /^Cursor listed no models\./, 'the program stays named');
            return [typing, setup.previews.length - since, offered()];
        };
        const ON = 'Continue without Cursor';
        assert.deepEqual(await typed('sk-or-refused'), ['', 0, ''], 'a refused key opens nothing');
        assert.deepEqual(await typed('sk-or-works'), ['', 1, ON]);
        assert.deepEqual(await typed('sk-or-refused'), ['', 0, ''], 'the key that opened it was replaced by one its provider refused');
        await press('onboarding-programs-retry');
        assert.equal(offered(), '', 'nor does the server, which counts that key, bring it back');
        assert.deepEqual((await typed('sk-or-other')).slice(2), [ON], 'a provider that says nothing of the key holds nobody');
        assert.deepEqual((await typed('')).filter((said) => said === ON), [], 'emptied, the offer goes with the last letter');
        assert.deepEqual((await typed('sk-or-works')).slice(2), [ON]);
        clear.fire('click');
        assert.equal(offered(), '', 'and at once with Clear');
        await settle();
        assert.deepEqual([offered(), Boolean(setup.previews.at(-1).OPENROUTER_API_KEY)], ['', false]);
        assert.deepEqual((await typed('sk-or-works')).slice(2), [ON]);
        await press('onboarding-programs-skip');
        assert.deepEqual([named(), setup.previews.at(-1).skipSubscriptionPresetsFor], ['', ['cursor']]);
    }, { fetch, location: setup.location, prepare });
});

test('Summary says that accounts were not checked where their read did not answer', async () => {
    const setup = programSetup({ broken: [] });
    setup.accountsRead = false;
    const saved = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, openrouterKey: BOOTSTRAP.secretPlaceholder } };
    await withWizard(saved, 'accounts-unread', async ({ doc }) => {
        const { el, press } = hand(doc);
        await settle();
        for (const _step of saved.stepOrder.slice(1)) await press('next-btn');
        assert.match(el('root').innerHTML, /<strong>Agents<\/strong><span>[^<]* · accounts not checked<\/span>/);
    }, { fetch: setup.fetch, location: setup.location });
});

test('a program left out takes its proposed Main with it; a Main the owner chose there stays', async () => {
    const proposes = (draft) => (draft.skipSubscriptionPresetsFor?.includes('cursor') ? TEST_MODEL : CURSOR_MODEL);
    for (const own of [false, true]) {
        const setup = programSetup({ broken: [], proposes });
        await withWizard(NO_KEYS, `left-out-main-${own}`, async ({ doc }) => {
            const { el, press, named, toSummary } = hand(doc);
            await settle();
            if (own) {
                await press('next-btn');  // Accounts → Models
                el('main-model').value = 'claudexor::cursor=owner-model'; el('main-model').fire('input'); await settle();
                await press('back-btn');
            }
            await toSummary();
            setup.broken = ['cursor'];
            await press('next-btn');
            assert.match(named(), /^Cursor listed no models\./);
            assert.equal(setup.posted[0].OUROBOROS_MODEL, own ? 'claudexor::cursor=owner-model' : CURSOR_MODEL);
            await press('onboarding-programs-skip');
            await press('next-btn');
        }, { fetch: setup.fetch, location: setup.location });
        assert.deepEqual([setup.posted.length, setup.posted.at(-1).OUROBOROS_MODEL], [2, own ? 'claudexor::cursor=owner-model' : TEST_MODEL]);
    }
});

test('with nothing left to set up without the programs that failed, the way on is by hand and through Skip agent defaults', async () => {
    const setup = programSetup({ broken: ['codex', 'cursor'] });
    const bootstrap = { ...NO_KEYS, initialState: { ...NO_KEYS.initialState, openrouterKey: BOOTSTRAP.secretPlaceholder, mainModel: 'openai/gpt-test',
        automaticModels: BOOTSTRAP.initialState.automaticModels.filter((key) => key !== 'mainModel') } };
    await withWizard(bootstrap, 'nothing-left-without-them', async ({ doc }) => {
        const { el, press, line, named } = hand(doc);
        await settle();
        assert.match(named(), /Codex, Cursor.*no models.*skip agent defaults.*Review/);
        assert.equal(el('onboarding-programs-skip').hidden, true);
        for (const _step of bootstrap.stepOrder.slice(1)) await press('next-btn');  // … → Summary, by hand
        assert.match(el('root').innerHTML, />Start Ouroboros</);
        await press('next-btn');
        assert.deepEqual([setup.posted.length, line(), el('skip-presets-btn').hidden], [0, 'Choose above how to continue.', false]);
        await press('skip-presets-btn');
        assert.deepEqual([named(), line(), el('onboarding-left-out-undo').textContent], ['', '', 'Use agent defaults']);
        await press('next-btn');
    }, { fetch: setup.fetch, location: setup.location });
    assert.deepEqual([setup.posted.length, setup.posted[0].skipSubscriptionPresets, agents(setup.posted[0])], [1, true, ['review-1']]);
});

test('Skip agent defaults needs a Main it can use: without one it leads to Models, and nothing is skipped yet', async () => {
    const setup = programSetup({ broken: [], proposes: () => CURSOR_MODEL });
    await withWizard(NO_KEYS, 'skip-needs-main', async ({ doc }) => {
        const { el, press, line, named, toSummary } = hand(doc);
        await settle();
        await toSummary();
        setup.broken = ['cursor'];
        await press('next-btn');
        setup.away = true;
        await press('onboarding-programs-skip');  // Main was Cursor's own proposal and went with it; the engine proposes no other now
        assert.deepEqual([named(), el('skip-presets-btn').hidden], ['', false]);
        const asked = setup.previews.length;
        await press('skip-presets-btn');
        assert.match(el('root').innerHTML, /id="onboarding-model-roles"/, 'Models, where Main is chosen');
        assert.equal(line(), 'Confirm the Main model before starting Ouroboros.');
        assert.ok(setup.previews.slice(asked).every((draft) => !draft.skipSubscriptionPresets));
        assert.equal(el('onboarding-left-out-undo').textContent, 'Include Cursor', 'the earlier choice stands');
    }, { fetch: setup.fetch, location: setup.location });
    assert.equal(setup.posted.length, 1, 'only the refused Start');
});

// A kept Light, cleared or shipped, is compiled as kept in the one read. A slot asked again that the catalog no longer
// fills keeps its last value, so exactly the held values are asked once more, with nothing proposed over them.
for (const [query, light] of [['light-cleared', ''], ['light-shipped', SHIPPED.light], ['no-default', null]]) {
    const noDefault = light === null;
test(`${query}: roster and limits match the Main and Light saved by Start`, async () => {
    const held = [];
    let catalogChanged = false, hold = false;
    // Both numbered catalog choices stay listed. Only the is_default fact is lost in the no-default phase.
    const setup = keptSetup((draft) => (noDefault && catalogChanged ? {} : offeredFor(draft, catalogChanged ? NEWER_MODEL : TEST_MODEL)),
        (draft, answer) => (hold && !draft.propose_models.length
            ? new Promise((release) => held.push({ draft, release: () => release(answer) })) : answer));
    const kept = light ? { lightModel: light, automaticModels: BOOTSTRAP.initialState.automaticModels.filter((key) => key !== 'lightModel') } : {};
    const expected = noDefault ? [TEST_MODEL, LUNA_MODEL] : [NEWER_MODEL, light];
    const made = `for ${expected[0]} on ${expected[1] || 'Main'}`;
    const bootstrap = { ...BOOTSTRAP, freshInstall: true, initialState: { ...BOOTSTRAP.initialState, ...kept } };
    await withWizard(bootstrap, `owner-${query}`, async ({ doc }) => {
        const el = (id) => doc.getElementById(id);
        const click = async () => { el('next-btn').fire('click'); await settle(); };
        const shows = (text) => [el('onboarding-available-subagents').innerHTML.includes(`roster ${text}`),
            el('budget-gaps').textContent.includes(`limits ${text}`)];
        await settle();
        await click();  // Accounts → Models
        if (light === '') { el('light-model').value = ''; el('light-model').fire('input'); }
        catalogChanged = hold = true;
        await click();
        if (noDefault) {
            assert.ok(held.length > 0, 'exactly the held values are asked again');
            assert.ok(held.every(({ draft }) => draft.OUROBOROS_MODEL === TEST_MODEL && draft.OUROBOROS_MODEL_LIGHT === LUNA_MODEL));
            assert.deepEqual(shows('for blank on Main'), [false, false], 'never show the roster or limits of the blanked draft');
            hold = false;
            for (const { release } of held.splice(0)) release();
            await settle();
        }
        assert.deepEqual(shows(made), [true, true]);
        for (const _step of bootstrap.stepOrder.slice(2)) await click();
    }, { fetch: setup.fetch, location: setup.location });
    if (!noDefault) assert.ok(setup.drafts.every((draft) => draft.propose_models.length), 'a kept Light needs no second read');
    assert.equal(setup.posted.length, 1, 'the walk reached Start');
    assert.deepEqual([setup.posted[0].OUROBOROS_MODEL, setup.posted[0].OUROBOROS_MODEL_LIGHT], expected);
    assert.deepEqual(setup.posted[0].OUROBOROS_SUBAGENTS.items.map((item) => item.recommended_use), [`roster ${made}`]);
});
}

// A Main the owner keeps without access is asked as kept: Review & start reaches Summary, and only Start judges its
// access. With every model on the local runtime the same Main is complete, and Start saves the roster made for it.
for (const [query, kept, refusal] of [
    ['shipped-main', { mainModel: SHIPPED.main }, 'Main uses OpenRouter, which has no configured access in this setup.'],
    ['blank-main', { mainModel: '' }, 'Confirm the Main model before starting Ouroboros.'],
    ['hopscotch-off', { freshInstall: false, mainModel: 'openai-compatible@hopscotch-test::z-ai/glm-5.3', connections: [
        { kind: 'openai-compatible', name: 'hopscotch-test', label: 'Team', profile: 'hopscotch', base_url: 'https://api.hopscotchlabs.ai/v1', enabled: false },
        { kind: 'openai-compatible', name: 'lab', base_url: 'https://lab.invalid/v1' },
    ] }, 'Main uses Hopscotch · Team, which has no configured access in this setup.'],
    ['local-main', { mainModel: SHIPPED.main, localSource: '/models/local-test.gguf', localRoutingMode: 'all' }, ''],
    ['local-main-in-settings', { mainModel: SHIPPED.main, localSource: '/models/local-test.gguf', localRoutingMode: 'saved' }, ''],
]) {
test(`${query}: Review & start keeps Main as the owner left it, and only Start judges its access`, async () => {
    const setup = keptSetup((draft) => offeredFor(draft, TEST_MODEL));
    const initialState = { ...BOOTSTRAP.initialState, ...kept,
        automaticModels: BOOTSTRAP.initialState.automaticModels.filter((key) => key !== 'mainModel') };
    const contract = { ...BOOTSTRAP.contract, localRoutingModes: [...BOOTSTRAP.contract.localRoutingModes,  // the row a mixture made in Settings adds
        { value: 'saved', buttonLabel: 'As in Settings', label: 'As set in Settings', flags: [true, false, false, false] }] };
    await withWizard({ ...BOOTSTRAP, contract, initialState }, `kept-${query}`, async ({ doc }) => {
        const el = (id) => doc.getElementById(id);
        const click = async (id) => { el(id).fire('click'); await settle(); };
        await settle();
        if (query === 'hopscotch-off') {
            await click('next-btn'); // an ordinary Continue reaches Models, where the same source is named
            assert.equal(el('root').querySelector('.wizard-error').firstElementChild.textContent, refusal);
            assert.equal(el('next-btn').disabled, true);
            await click('back-btn');
        }
        await click('quick-start-btn');
        assert.match(el('root').innerHTML, /data-consciousness-step/, 'Review & start left Accounts');
        await click('next-btn');
        await click('next-btn');   // Consciousness → Skills → Summary
        assert.match(el('root').innerHTML, /id="skip-presets-btn"[\s\S]*>Start Ouroboros</);
        assert.equal(el('skip-presets-btn').hidden, true, 'the preview answered: there is nothing to recover from');
        await click('next-btn');
        assert.equal(el('root').querySelector('.wizard-error').firstElementChild.textContent, refusal);
    }, { fetch: setup.fetch, location: setup.location });
    assert.ok(setup.drafts.every((draft) => draft.OUROBOROS_MODEL === kept.mainModel && !draft.propose_models.includes('OUROBOROS_MODEL')),
        'the kept Main is never proposed over');
    assert.equal(setup.posted.length, refusal ? 0 : 1);
    if (!refusal) {
        assert.deepEqual([setup.posted[0].OUROBOROS_MODEL, setup.posted[0].OUROBOROS_MODEL_LIGHT], [SHIPPED.main, LUNA_MODEL]);
        assert.deepEqual(setup.posted[0].OUROBOROS_SUBAGENTS.items.map((item) => item.recommended_use),
            [`roster for ${SHIPPED.main} on ${LUNA_MODEL}`]);
    }
});
}

// A full Retry with the second key is still in flight when Models reopens with the first key. Models reads only
// that provider once under the restored key. Subsequent opens reuse it. A later account change reads descriptors
// independently, and the limits line still speaks only for an answered preview.
test('a replaced key\'s catalog never lands late, the key asked again stays the asked one, and a failed preview leaves the limits line unsaid', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const held = [];
    const reads = [];
    let accounts = 0;
    let previewFails = false;
    const answer = (body, status = 200) => ({ ok: status < 400, status, json: async () => body, text: async () => JSON.stringify(body) });
    const listed = (id) => ({ items: [{ provider_id: 'openrouter', id, value: id, name: id }], model_sources: [], errors: [] });
    const fetch = async (url, init = {}) => {
        if (String(url).startsWith('/api/onboarding/model-catalog')) {
            const typed = JSON.parse(init.body).OPENROUTER_API_KEY;
            reads.push(typed.split('-')[3]);
            if (typed !== 'sk-or-v1-second-not-a-secret') return answer(listed('first/model'));
            return new Promise((resolve) => held.push(() => resolve(answer(listed('late/from-replaced-key')))));
        }
        if (String(url) === '/api/model-catalog?view=sources') return answer(subscription.catalog);
        if (String(url) === '/api/claudexor/status') {
            return answer({ ...subscription.status, profiles: { ...subscription.status.profiles,
                profiles: subscription.status.profiles.profiles.slice(0, accounts) } });
        }
        if (String(url) === '/api/onboarding/subagents/preview') {
            return previewFails ? answer({ ok: false, error: 'Automatic assignments unavailable.', saved: false }, 503)
                : answer({ ok: true, model_settings: {}, available_subagents: { enabled: true, items: [] }, known_spend_gaps: ['Light'] });
        }
        return answer({});
    };
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const bootstrap = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, mainModel: 'first/model', automaticModels: [] } };
    await withWizard(bootstrap, 'late-catalog', async ({ doc, win }) => {
        await settle();
        const type = (value) => { const key = doc.getElementById('openrouter-key'); key.value = value; key.fire('input'); };
        const click = async (id) => { doc.getElementById(id).fire('click'); await settle(); };
        type('sk-or-v1-first-not-a-secret');
        await click('next-btn');                                        // Accounts → Models: this provider is read
        await click('back-btn');
        type('sk-or-v1-second-not-a-secret');
        await click('onboarding-access-retry');                         // the owner asks again: a read with the second key, held
        assert.equal(held.length, 1);
        type('sk-or-v1-first-not-a-secret');                            // back to the key already read
        await click('next-btn');                                        // Models opens: read the restored key, retire the held Retry
        held.forEach((release) => release());
        await settle();
        await click('back-btn');
        await click('next-btn');                                        // Models again: reuse the list for this key
        assert.deepEqual(reads, ['first', 'second', 'first'], 'return to the changed access reads it once and discards the late answer');
        await click('next-btn');                                        // Models → Access
        await click('next-btn');                                        // Access → Consciousness
        await click('next-btn');                                        // Consciousness → Skills
        await click('next-btn');                                        // Skills → limits: the answered preview's line
        assert.match(doc.getElementById('root').innerHTML, /id="budget-gaps"[^>]*>Not counted: Light \(price unknown\)\.</);
        // Its words are composed (data-i18n-fmt, which the page walker skips): a language change says them again.
        const { applyPayload } = await import('../modules/i18n.js');
        const say = (payload) => { const kept = globalThis.document; globalThis.document = undefined;
            try { applyPayload(payload); } finally { globalThis.document = kept; } };
        say({ language: 'ru', english: false, revision: 81, entries: {
            'Not counted: {roles} (price unknown).': { text: 'Не учитываются: {roles} (цена неизвестна).' }, Light: { text: 'Лёгкая' } } });
        try {
            win.dispatchEvent(new CustomEvent('ouro:language-changed'));
            assert.equal(doc.getElementById('budget-gaps').textContent, 'Не учитываются: Лёгкая (цена неизвестна).');
        } finally {
            say({ language: '', english: true, revision: 82, entries: {} });
            win.dispatchEvent(new CustomEvent('ouro:language-changed'));
        }
        assert.equal(doc.getElementById('budget-gaps').textContent, 'Not counted: Light (price unknown).');
        previewFails = true;
        await click('back-btn');
        await click('next-btn');                                        // a forced preview that fails
        const line = doc.getElementById('budget-gaps');
        assert.deepEqual([line.hidden, line.textContent], [true, ''], 'no answered preview of this draft: nothing is claimed');
        // Access holds the reviewers note. Going back forces no preview, so the failure just read is still held when it is drawn: the list is empty and read, and no row is asked for.
        for (let back = 0; back < 3; back += 1) await click('back-btn');   // limits → Skills → Consciousness → Access
        assert.equal(doc.getElementById('root').innerHTML.match(/data-reviewers-note>([^<]*)</)?.[1], 'Automatic reviewers are unavailable.');
        for (let next = 0; next < 3; next += 1) await click('next-btn');   // and on to limits, where the account read below is made
        // An account that connects now acquires subscription evidence independently.
        const asked = reads.length;
        accounts = 1;
        await (await import('../modules/claudexor_status_store.js')).claudexorStatus.refresh();
        await settle();
        assert.deepEqual(reads.slice(asked), [], 'account discovery reads its own subscription sources without sending a provider key');
    }, { fetch });
});

// An account changing on the Accounts step reads subscription sources. Only the Models step or an explicit
// Retry can send the typed key to a provider for discovery.
test('an account that connects while a key is being typed never sends that key; opening Models does', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    let accounts = 0;
    const reads = [];
    const fetch = async (url, init = {}) => {
        let body = {};
        if (String(url).startsWith('/api/onboarding/model-catalog')) {
            reads.push(JSON.parse(init.body).OPENROUTER_API_KEY);
            body = subscription.catalog;
        } else if (String(url) === '/api/model-catalog?view=sources') {
            body = subscription.catalog;
        } else if (String(url) === '/api/claudexor/status') {
            body = { ...subscription.status, profiles: { ...subscription.status.profiles,
                profiles: subscription.status.profiles.profiles.slice(0, accounts) } };
        } else if (String(url) === '/api/onboarding/subagents/preview') {
            body = { ok: true, model_settings: {}, available_subagents: { enabled: true, items: [] } };
        }
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    await withWizard(BOOTSTRAP, 'typed-key-stays', async ({ doc }) => {
        await settle();
        const key = doc.getElementById('openrouter-key');
        key.value = 'sk-or-v1-typed-not-a-secret';
        key.fire('input');
        const { claudexorStatus } = await import('../modules/claudexor_status_store.js');
        accounts = 1;
        await claudexorStatus.refresh();
        await settle();
        assert.deepEqual(reads, [], 'subscription discovery never posts a draft API key');
        accounts = 2;                                    // a second account of the same family
        await claudexorStatus.refresh();
        await settle();
        assert.deepEqual(reads, [], 'account changes do not ask a provider while the key is being typed');
        doc.getElementById('next-btn').fire('click');   // Accounts → Models: the owner asks for the list
        await settle();
        assert.deepEqual(reads, ['sk-or-v1-typed-not-a-secret']);
        doc.getElementById('back-btn').fire('click');
        await settle();
        const asked = reads.length;                      // while the draft is the one he asked with, it may be read again
        key.value = '';
        key.fire('input');                               // the key he asked with is deleted
        accounts = 1;                                    // and an account leaves meanwhile
        await claudexorStatus.refresh();
        await settle();
        assert.deepEqual(reads.slice(asked), [], 'a key deleted since he last asked is not sent again');
    }, { fetch });
});

// The built-in OpenAI key's API (settings_provider_cards.js createFlatKeyChoices). A key typed where the install had
// none is a key being created: the draft the Models step reads with stores Responses with it and proposes the
// profile that option names, where the server offers one. A key the bootstrap reports as configured keeps what it
// stored: its untouched choice sends no word and its saved models are left as they were. The bootstraps here add or
// drop that profile themselves, so the case reads the same before and after the fixture is regenerated.
test('a key typed on a fresh install carries Responses and its profile in the draft; a configured key keeps its API and its models', async () => {
    const reads = [];
    const fetch = async (url, init = {}) => {
        const catalog = String(url).startsWith('/api/onboarding/model-catalog');
        if (catalog) reads.push(JSON.parse(init.body));
        const body = catalog ? { items: [], model_sources: [], errors: [] } : {};
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const strip = (html) => html.match(/<div data-flat-key-choice="OPENAI_API_SURFACE"[\s\S]*?<\/div>\s*<\/div>\s*<\/div>/)?.[0] || '';
    const current = { ...BOOTSTRAP.modelDefaults.openai, main: 'openai::test-current-main', light: 'openai::test-current-light', fallback: 'openai::test-current-fallback' };
    const { 'openai-responses': _dropped, ...earlierOnly } = BOOTSTRAP.modelDefaults;
    const offered = { ...BOOTSTRAP, modelDefaults: { ...earlierOnly, 'openai-responses': current } };
    const typeAndRead = async (doc) => {
        const key = doc.getElementById('openai-key');
        key.value = 'sk-openai-typed-not-a-secret';
        key.fire('input');
        doc.getElementById('next-btn').fire('click');   // Accounts → Models: the draft is read
        await settle();
        return reads.at(-1);
    };
    await withWizard(offered, 'openai-api-fresh', async ({ doc }) => {
        await settle();
        const html = () => doc.getElementById('root').innerHTML;
        assert.match(strip(html()), /^<div data-flat-key-choice="OPENAI_API_SURFACE" hidden>/, 'no key in the draft: the strip is not shown');
        assert.equal((html().match(/data-flat-key-choice=/g) || []).length, 1, 'only the kind that has the choice draws it');
        assert.doesNotMatch(html(), /id="openai-api-surface"/, 'the contract\'s field of the stored word is this strip, never a text field');
        const draft = await typeAndRead(doc);
        assert.deepEqual([draft.OPENAI_API_KEY, draft.OPENAI_API_SURFACE], ['sk-openai-typed-not-a-secret', 'responses']);
        assert.deepEqual([draft.OUROBOROS_MODEL, draft.OUROBOROS_MODEL_LIGHT, draft.OUROBOROS_MODEL_FALLBACKS],
            [current.main, current.light, current.fallback], 'the proposals are the profile the option names');
        doc.getElementById('back-btn').fire('click');   // the step is drawn again from the draft
        await settle();
        assert.match(strip(html()), /^<div data-flat-key-choice="OPENAI_API_SURFACE">/);
        assert.match(strip(html()), /class="ui-segment active" data-connection-choice-value="responses" aria-pressed="true"/);
        assert.match(strip(html()), /OpenAI’s current API\. Some newer models call tools only through it\./);
    }, { fetch });
    // A server that offers no such profile: the kind's own defaults, on Responses all the same.
    await withWizard({ ...BOOTSTRAP, modelDefaults: earlierOnly }, 'openai-api-fresh-earlier-profile', async ({ doc }) => {
        await settle();
        const draft = await typeAndRead(doc);
        assert.deepEqual([draft.OPENAI_API_SURFACE, draft.OUROBOROS_MODEL], ['responses', BOOTSTRAP.modelDefaults.openai.main]);
    }, { fetch });
    const kept = { ...BOOTSTRAP.initialState, openaiKey: BOOTSTRAP.secretPlaceholder, mainModel: 'openai::gpt-kept', automaticModels: [] };
    await withWizard({ ...offered, initialState: kept }, 'openai-api-configured', async ({ doc }) => {
        await settle();
        const drawn = strip(doc.getElementById('root').innerHTML);
        assert.match(drawn, /^<div data-flat-key-choice="OPENAI_API_SURFACE">/, 'a configured key shows its choice');
        assert.match(drawn, /class="ui-segment active" data-connection-choice-value="chat_completions" aria-pressed="true"/);
        assert.match(drawn, /class="ui-segment" data-connection-choice-value="responses" aria-pressed="false"/);
        doc.getElementById('next-btn').fire('click');
        await settle();
        assert.ok(!reads.at(-1).OPENAI_API_SURFACE, 'an untouched choice of a key the install holds sends no word');
        assert.equal(reads.at(-1).OUROBOROS_MODEL, 'openai::gpt-kept', 'and the saved model is left as it was');
    }, { fetch });
    // A key the install holds on Responses: shown so, and its saved model is still the owner's.
    await withWizard({ ...offered, initialState: { ...kept, openaiApiSurface: 'responses' } }, 'openai-api-configured-responses', async ({ doc }) => {
        await settle();
        assert.match(strip(doc.getElementById('root').innerHTML), /class="ui-segment active" data-connection-choice-value="responses" aria-pressed="true"/);
        doc.getElementById('next-btn').fire('click');
        await settle();
        assert.equal(reads.at(-1).OUROBOROS_MODEL, 'openai::gpt-kept');
    }, { fetch });
    // Summary says the key's API beside it.
    const summary = { ...BOOTSTRAP, stepOrder: ['summary', ...BOOTSTRAP.stepOrder.filter((step) => step !== 'summary')], initialState: kept };
    await withWizard(summary, 'openai-api-summary', async ({ doc }) => {
        assert.match(doc.getElementById('root').innerHTML, /<strong>OpenAI<\/strong>\s*<span>configured · Chat Completions API<\/span>/);
    }, { fetch });
});

// Review R1 (C3): a model the local runtime serves is named Local in Summary, never by the cloud source its stored id implies.
test('Summary names a model the local runtime serves as Local, and a cloud one by its source', async () => {
    const summary = async (query, localRoutingMode) => {
        let html = '';
        const bootstrap = { ...BOOTSTRAP, stepOrder: ['summary', ...BOOTSTRAP.stepOrder.filter((step) => step !== 'summary')],
            initialState: { ...BOOTSTRAP.initialState, localSource: '/models/local-test.gguf', localRoutingMode,
                mainModel: 'google/gemini-3.8-flash', fallbackModel: 'openai/gpt-5.6-luna', automaticModels: [] } };
        await withWizard(bootstrap, query, ({ doc }) => { html = doc.getElementById('root').innerHTML; });
        return html;
    };
    const row = (html, label) => html.match(new RegExp(`<strong>${label}</strong>\\s*<span>([^<]*)`))?.[1] || '';
    const all = await summary('local-all-summary', 'all');
    assert.match(row(all, 'Main'), /^Local · local-test\.gguf/);
    assert.match(row(all, 'Fallback'), /^Local · local-test\.gguf/);
    const fallbackOnly = await summary('local-fallback-summary', 'fallback');
    assert.match(row(fallbackOnly, 'Main'), /^OpenRouter · google\/gemini-3\.8-flash/);
    assert.match(row(fallbackOnly, 'Fallback'), /^Local · local-test\.gguf/);
});

// Review r4 (witness): a saved subscription source no connected account serves keeps the name its held record
// gives it — an explicitly unbound one ('Studio models') is never renamed by the brand its raw id would borrow
// ('Claude Code'). The connected filter decides what can be CHOSEN, never what a saved value is called, and the
// connected-access row still lists only connected sources.
test('Summary names a saved unbound source by its record, including when the descriptors arrive late', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const catalog = { ...subscription.catalog, model_sources: [...subscription.catalog.model_sources,
        { id: 'claude', label: 'Studio models', credentialHarness: '' }] };
    let holdSources = false, release, catalogReads = 0;
    const fetch = async (url, init = {}) => {
        let body = {};
        if (String(url) === '/api/model-catalog?view=sources') {
            catalogReads++;
            if (holdSources) await new Promise((resolve) => { release = resolve; });
            body = catalog;
        } else if (String(url).startsWith('/api/onboarding/model-catalog')) { catalogReads++; body = catalog; }
        else if (String(url) === '/api/claudexor/status') body = subscription.status;
        else if (String(url) === '/api/onboarding/subagents/preview') {
            const payload = JSON.parse(init.body);
            body = { ok: true, available_subagents: { enabled: true, items: [] }, known_spend_gaps: [], partly_counted_spend: [],
                model_settings: Object.fromEntries(Object.keys(subscription.preview.model_settings).map((key) => [key, payload[key]])) };
        }
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    let html = '';
    const bootstrap = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState,
        mainModel: 'claudexor::codex=gpt-test', fallbackModel: 'claudexor::claude=studio-fixture', automaticModels: [] } };
    await withWizard(bootstrap, 'summary-saved-source-name', async ({ doc }) => {
        await settle();
        for (const step of BOOTSTRAP.stepOrder.slice(1)) { doc.getElementById('next-btn').fire('click'); await settle(); }
        html = doc.getElementById('root').innerHTML;
    }, { fetch });
    const row = (label) => html.match(new RegExp(`<strong>${label}</strong>\\s*<span>([^<]*)`))?.[1] || '';
    assert.match(row('Fallback'), /^Studio models · studio-fixture · Auto rotation/, 'the held record\'s label names the saved source');
    assert.doesNotMatch(row('Fallback'), /Claude Code/, 'never the brand the raw id would borrow');
    assert.match(row('Main'), /^Codex · gpt-test · Auto rotation/, 'the connected source is unchanged');
    assert.match(html, />Codex subscription · no API key</, 'the connected-access row still lists only connected sources');

    holdSources = true;
    const visibleRows = inertElement();  // the assignments, where every model role is named in full
    const prepare = (doc) => {
        const root = doc.getElementById('root'), query = root.querySelector;
        root.querySelector = (selector) => selector === '[data-summary-part="assignments"]' ? visibleRows : query(selector);
    };
    await withWizard({ ...bootstrap, initialState: { ...bootstrap.initialState,
        mainModel: 'vendor/test', openrouterKey: 'sk-or-v1-test-not-a-secret' } }, 'summary-late-source-name', async ({ doc }) => {
        await settle();
        for (const step of BOOTSTRAP.stepOrder.slice(1)) { doc.getElementById('next-btn').fire('click'); await settle(); }
        const root = doc.getElementById('root'), shown = root.innerHTML, reads = catalogReads;
        assert.match(shown, /<strong>Fallback<\/strong>\s*<span>Claude Code · studio-fixture/, 'Summary is open before descriptors land');
        assert.equal(typeof release, 'function');
        release(); await settle();
        assert.match(visibleRows.innerHTML, /<strong>Fallback<\/strong>\s*<span>Studio models · studio-fixture/);
        assert.equal(root.innerHTML, shown, 'the step did not remount');
        assert.equal(catalogReads, reads, 'the descriptor reply does not start another catalog read');
    }, { fetch, prepare });
});

test('Summary and quota guidance follow effective locality, not a chat slot’s saved suffix', async () => {
    const summary = async (query, initialState) => {
        let html = '';
        const bootstrap = { ...BOOTSTRAP, stepOrder: ['summary', ...BOOTSTRAP.stepOrder.filter((step) => step !== 'summary')],
            initialState: { ...BOOTSTRAP.initialState, ...initialState } };
        await withWizard(bootstrap, query, ({ doc }) => { html = doc.getElementById('root').innerHTML; });
        return html;
    };
    const row = (html, label) => html.match(new RegExp(`<strong>${label}</strong>\\s*<span>([^<]*)`))?.[1] || '';
    const routed = await summary('local-subscription-route', { localSource: '/models/local-test.gguf',
        localRoutingMode: 'all', mainModel: 'claudexor::claude=studio-route', fallbackModel: 'openai/gpt-5.6-luna', automaticModels: [] });
    assert.equal(row(routed, 'Main model'), 'Local · local-test.gguf');
    assert.match(row(routed, 'Main'), /^Local · local-test\.gguf/, 'the local runtime serves the slot, not the stored cloud id');
    assert.doesNotMatch(row(routed, 'Main'), /studio-route|Auto rotation|Claude Code/, 'no cloud model, rotation or brand is promised for a local lane');
    assert.match(row(routed, 'Fallback'), /^Local · local-test\.gguf/, 'the local fallback names the same loaded artifact');
    assert.equal(row(routed, 'When quota runs out'), '', 'no active subscription slot consumes quota');
    const mixed = await summary('local-fallback-route', { localSource: 'fixture/models', localFilename: 'weights.gguf',
        localRoutingMode: 'fallback', mainModel: 'claudexor::codex=gpt-test', fallbackModel: 'openai/gpt-5.6-luna', automaticModels: [] });
    assert.equal(row(mixed, 'Main model'), 'Codex · gpt-test');
    assert.match(row(mixed, 'Fallback'), /^Local · weights\.gguf/);
    assert.match(row(mixed, 'When quota runs out'), /available Codex credits .* with your permission\. .*tries the Fallback models before waiting for the reset/);
    const labelled = await summary('local-value-label', { mainModel: 'claudexor::claude=studio-suffix (local)', automaticModels: [] });
    assert.match(row(labelled, 'Main'), /^Claude Code · studio-suffix \(local\) · Auto rotation/);
    assert.notEqual(row(labelled, 'When quota runs out'), '', 'the suffix alone does not bypass subscription quota');
});

// Review r4: the unsupported-Main reason names the source by the one visual answer (the held record's label),
// never its raw id — while the decision itself still follows connected accounts.
test('an unsupported subscription Main is named by its record, never by its raw id', async () => {
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    const catalog = { ...subscription.catalog, model_sources: [...subscription.catalog.model_sources,
        { id: 'claude', label: 'Studio models', credentialHarness: '' }] };
    const fetch = async (url, init = {}) => {
        let body = {};
        if (String(url) === '/api/model-catalog?view=sources' || String(url).startsWith('/api/onboarding/model-catalog')) body = catalog;
        else if (String(url) === '/api/claudexor/status') body = subscription.status;
        else if (String(url) === '/api/onboarding/subagents/preview') {
            body = { ok: true, available_subagents: { enabled: true, items: [] }, known_spend_gaps: [], partly_counted_spend: [],
                model_settings: {} };
        }
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const bootstrap = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState,
        mainModel: 'claudexor::claude=studio-main', automaticModels: [] } };
    await withWizard(bootstrap, 'unsupported-main-name', async ({ doc }) => {
        await settle();
        doc.getElementById('next-btn').fire('click');   // Accounts → Models: the reason is drawn there
        await settle();
        const status = doc.getElementById('root').querySelector('.wizard-error').firstElementChild;
        assert.equal(status.textContent, 'Main uses Studio models, which has no configured access in this setup.');
        assert.equal(doc.getElementById('next-btn').disabled, true, 'the decision itself is unchanged: unsupported Main blocks Continue');
    }, { fetch });
});

test('the server\'s sentence about a failed preview is marked as its own in the error line; the page\'s is not', async () => {
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const setup = keptSetup((draft) => offeredFor(draft, TEST_MODEL));
    const refused = { ok: false, error: 'quill is not prepared', code: 'preview_failed', detail: 'quill is not prepared' };
    const fetch = async (url, init = {}) => (String(url) === '/api/onboarding/subagents/preview'
        ? { ok: false, status: 503, json: async () => refused, text: async () => JSON.stringify(refused) } : setup.fetch(url, init));
    await withWizard(BOOTSTRAP, 'marked-preview-refusal', async ({ doc }) => {
        const line = doc.getElementById('root').querySelector('.wizard-error').firstElementChild, marks = [];
        line.toggleAttribute = (name, on) => marks.push([name, on]);
        await settle();
        doc.getElementById('quick-start-btn').fire('click');
        await settle();
        assert.deepEqual([line.textContent, marks.at(-1)], ['quill is not prepared', ['data-i18n-server', true]]);
        doc.getElementById('next-btn').fire('click');
        await settle();
        assert.deepEqual(marks.at(-1), ['data-i18n-server', false]);
    }, { fetch, location: setup.location });
});

// PR #1560: walk the real wizard from Accounts to the completion POST. A fresh Z.ai-only
// setup saves the provider's image-capable Vision; an owner's edit and an existing
// install's saved value, blank included, are what gets saved instead.
async function finishFromAccounts(bootstrap, query, { inputs = {}, models = {}, revisit = false,
    localMode = '', revisitInputs = {}, revisitLocalMode = '', shortcut = false, previews = [], prepare, onAccounts, tests = [], providerReply, again } = {}) {
    const posted = [];
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    let connected = false;
    const fetch = async (url, init = {}) => {
        let body = {};
        if (String(url) === '/api/onboarding/complete') {
            posted.push(JSON.parse(init.body));
            body = { ok: true, runtime_mode: 'advanced', restart_required: false };
            if (again && posted.length === 1) return { ok: false, status: 500, json: async () => ({ ok: false, saved: true, post_commit_failed: 'supervisor start', error: 'late' }) };
        } else if (String(url) === '/api/providers/test') {
            const request = JSON.parse(init.body);
            tests.push(request);
            if (providerReply) return providerReply(request);
            body = { ok: true };
        } else if (String(url) === '/api/onboarding/subagents/preview') {
            const payload = JSON.parse(init.body);
            previews.push(payload);
            // An API-only draft: the server proposes no model settings, only Main's reviewers.
            const route = { kind: 'api_chat', target_id: JSON.parse(init.body).OUROBOROS_MODEL };
            body = { ok: true, model_settings: {}, available_subagents: { enabled: true, items: [] },
                reviewer_slots: JSON.stringify({ triad: [{ slot_id: 'triad_1', route }], scope: [{ slot_id: 'scope_1', route }], advisory: { enabled: true, route } }) };
            body.model_settings = Object.fromEntries(Object.keys(subscription.preview.model_settings).map((key) => [key, payload[key]]));
        } else if (String(url) === '/api/claudexor/status') {
            body = { ...subscription.status, profiles: { ...subscription.status.profiles,
                profiles: connected ? subscription.status.profiles.profiles : [] } };
        } else if (String(url) === '/api/model-catalog?view=sources' || String(url).startsWith('/api/onboarding/model-catalog')) {
            body = subscription.catalog;
        }
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    const location = { origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', hash: '', pathname: '/onboarding', replace() {} };
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    await withWizard(bootstrap, query, async ({ doc }) => {
        const type = (values) => Object.entries(values).forEach(([id, value]) => {
            const input = doc.getElementById(id);
            input.value = value;
            input.fire('input');
        });
        const click = async (id) => { doc.getElementById(id).fire('click'); await settle(); };
        const routeLocal = (mode) => {
            if (mode) doc.getElementById('root').querySelectorAll('[data-local-mode]')
                .find((button) => button.getAttribute('data-local-mode') === mode).fire('click');
        };
        type(inputs);
        routeLocal(localMode);
        await onAccounts?.(doc, 1);
        await click('next-btn');   // Accounts → Models.
        [models].flat().forEach(type);  // one edit after another where a test gives several
        if (revisit) {
            await click('back-btn');
            await onAccounts?.(doc, 2);
            if (shortcut) {
                connected = true;
                await (await import('../modules/claudexor_status_store.js')).claudexorStatus.refresh();
                await settle();
                assert.equal(doc.getElementById('quick-start-btn').hidden, false);
            }
            type(revisitInputs);
            routeLocal(revisitLocalMode);
            await click(shortcut ? 'quick-start-btn' : 'next-btn');
            // Review & start lands on its own steps in order (Consciousness, then Skills, where the page offers them);
            // the last one's Continue goes to Summary.
            for (const step of shortcut ? bootstrap.stepOrder.filter((id) => ['consciousness', 'skills'].includes(id)) : []) {
                assert.match(doc.getElementById('root').innerHTML, step === 'skills' ? /data-starter-skills="step"/ : /data-consciousness-step/);
                await click('next-btn');
            }
            if (shortcut) assert.match(doc.getElementById('root').innerHTML, /Start Ouroboros/, 'then Summary');
        }
        for (let step = 0; step < (shortcut ? 1 : bootstrap.stepOrder.length - 1); step += 1) await click('next-btn');   // … → Start Ouroboros.
        if (again) {  // that Start was saved but answered an error: back to Accounts, these inputs, and Start once more
            for (let step = 1; step < bootstrap.stepOrder.length; step += 1) await click('back-btn');
            type(again);
            for (let step = 0; step < bootstrap.stepOrder.length; step += 1) await click('next-btn');
        }
    }, { fetch, location, prepare });
    assert.equal(posted.length, again ? 2 : 1, 'the walk reached the completion POST');
    return again ? posted : posted[0];
}

const ZAI_KEY = 'zai-test-key-not-a-secret';
const FRESH = { ...BOOTSTRAP, freshInstall: true };

for (const plan of ['', 'payg', 'coding']) {
    test(`a fresh Z.ai-only setup (plan '${plan}') saves the image-capable Vision default`, async () => {
        const body = await finishFromAccounts(FRESH, `zai-fresh-${plan}`, { inputs: { 'zai-key': ZAI_KEY, 'zai-plan': plan } });
        assert.deepEqual([body.ZAI_API_KEY, body.ZAI_PLAN, body.OUROBOROS_MODEL, body.OUROBOROS_MODEL_VISION],
            [ZAI_KEY, plan, 'zai::glm-5.3', BOOTSTRAP.modelDefaults.zai.vision]);
        assert.equal(BOOTSTRAP.modelDefaults.zai.vision, 'zai::glm-5.3-flash');
    });
}

test('an owner who clears or replaces the recommended Vision keeps that choice across Back/Next', async () => {
    for (const value of ['', 'zai::glm-ocr']) {
        const body = await finishFromAccounts(FRESH, `zai-owner-${value || 'cleared'}`,
            { inputs: { 'zai-key': ZAI_KEY }, models: { 'vision-model': value }, revisit: true });
        assert.equal(body.OUROBOROS_MODEL_VISION, value);
    }
});

test('a reopened wizard saves an existing install\'s Vision as it was, blank or custom', async () => {
    for (const saved of ['', 'zai::glm-ocr']) {
        const initialState = { ...BOOTSTRAP.initialState, zaiKey: BOOTSTRAP.secretPlaceholder, mainModel: 'zai::glm-5.3',
            lightModel: 'zai::glm-5.3-flash', fallbackModel: 'zai::glm-5.3-flash', visionModel: saved, automaticModels: [] };
        const body = await finishFromAccounts({ ...BOOTSTRAP, freshInstall: false, initialState }, `zai-existing-${saved || 'blank'}`);
        assert.equal(body.OUROBOROS_MODEL_VISION, saved);
    }
});

test('Start leaves out the blank fields of a provider this page did not change; one cleared, or typed for an earlier Start, goes', async () => {
    const saved = BOOTSTRAP.secretPlaceholder;
    // The API choice an OpenAI key left behind when it was removed says nothing about a key added since in another window.
    const initialState = { ...BOOTSTRAP.initialState, openrouterKey: saved, anthropicKey: saved, openaiApiSurface: 'responses', automaticModels: [] };
    const bodies = await finishFromAccounts({ ...BOOTSTRAP, freshInstall: false, initialState }, 'untouched-blanks',
        { inputs: { 'anthropic-key': '', 'zai-key': ZAI_KEY }, again: { 'zai-key': '' } });
    const sent = bodies.map((body) => Object.fromEntries(BOOTSTRAP.contract.providerFields.map(({ settingKey }) => settingKey)
        .filter((key) => key in body).map((key) => [key, body[key]])));
    const first = { OPENROUTER_API_KEY: saved, OPENAI_API_SURFACE: 'responses', ANTHROPIC_API_KEY: '', ZAI_API_KEY: ZAI_KEY, ZAI_PLAN: '' };
    assert.deepEqual(sent, [first, { ...first, ZAI_API_KEY: '' }]);
    const others = ['OUROBOROS_RUNTIME_MODE', 'TOTAL_BUDGET', 'OUROBOROS_PER_TASK_COST_USD', 'OUROBOROS_SKILLS_REPO_PATH'];
    assert.deepEqual(bodies.map((body) => others.filter((key) => key in body)), [[], []], 'nor the access and the limits it only showed');
});

test('the Z.ai Vision default stays inside a Z.ai-only setup', async () => {
    for (const [query, inputs, models] of [
        ['openrouter', { 'zai-key': ZAI_KEY, 'openrouter-key': 'sk-or-v1-test-not-a-secret' }, {}],
        ['direct-multi', { 'zai-key': ZAI_KEY, 'openai-key': 'sk-openai-test-not-a-secret' }, { 'main-model': 'zai::glm-5.3' }],
        ['local-only', { 'local-source': '/models/local-test.gguf' }, {}],
    ]) {
        const body = await finishFromAccounts(FRESH, `zai-boundary-${query}`, { inputs, models });
        assert.equal(body.OUROBOROS_MODEL_VISION, '', query);
    }
});

test('a fresh AI/ML API-only setup proposes its Main and Light, no separate Vision, and keeps a chosen one', async () => {
    const key = 'aimlapi-test-key-not-a-secret';
    const { main, light, vision } = BOOTSTRAP.modelDefaults.aimlapi;
    assert.deepEqual([main, light, vision], ['aimlapi::anthropic/claude-sonnet-5.5', 'aimlapi::google/gemini-3.8-flash', '']);
    const body = await finishFromAccounts(FRESH, 'aimlapi-fresh', { inputs: { 'aimlapi-key': key } });
    // An empty Vision follows Main as usual; a separate model receives media originals only once the owner names one.
    assert.deepEqual([body.AIMLAPI_API_KEY, body.OUROBOROS_MODEL, body.OUROBOROS_MODEL_LIGHT, body.OUROBOROS_MODEL_VISION],
        [key, main, light, '']);
    const chosen = await finishFromAccounts(FRESH, 'aimlapi-owner-vision',
        { inputs: { 'aimlapi-key': key }, models: { 'vision-model': light } });
    assert.equal(chosen.OUROBOROS_MODEL_VISION, light);
});

test('fresh local Main with a Z.ai key has no remote Vision suggestion in either input order', async () => {
    for (const inputs of [
        { 'zai-key': ZAI_KEY, 'local-source': '/models/local-test.gguf' },
        { 'local-source': '/models/local-test.gguf', 'zai-key': ZAI_KEY },
    ]) {
        const body = await finishFromAccounts(FRESH, `zai-local-${Object.keys(inputs)[0]}`, { inputs, localMode: 'all' });
        assert.equal(body.LOCAL_ROUTING_MODE, 'all');
        assert.equal(body.OUROBOROS_MODEL_VISION, '');
    }
});

test('moving Main local withdraws only the generated Vision, including after a Main edit', async () => {
    for (const [name, models, expected] of [
        ['untouched', {}, ''],
        ['main-edit', { 'main-model': 'zai::owner-main' }, ''],
        ['clear', { 'vision-model': '' }, ''],
        ['custom', { 'vision-model': 'zai::glm-ocr' }, 'zai::glm-ocr'],
        ['explicit-default', { 'vision-model': 'zai::glm-5.3-flash' }, 'zai::glm-5.3-flash'],
    ]) {
        const body = await finishFromAccounts(FRESH, `zai-remote-local-${name}`, {
            inputs: { 'zai-key': ZAI_KEY }, models, revisit: true,
            revisitInputs: { 'local-source': '/models/local-test.gguf' }, revisitLocalMode: 'all',
        });
        assert.equal(body.LOCAL_ROUTING_MODE, 'all');
        assert.equal(body.OUROBOROS_MODEL_VISION, expected, name);
        if (name === 'main-edit') assert.equal(body.OUROBOROS_MODEL, 'zai::owner-main');
    }
});

// The order things are connected in pins no paid role: a Main moved to a subscription leaves the service models its key
// had proposed, Vision among them, and a Main back on that key proposes them again. A Vision the owner chose stays; a
// subscription's own proposal does in `cloud-again` above.
test('a Main moved to a subscription withdraws the Vision its key proposed, and a Main back on the key proposes it again', async () => {
    const FLASH = 'zai::glm-5.3-flash', OWN = 'claudexor::codex=gpt-test', REMOTE = 'claudexor@studio-server::codex=gpt-remote';
    for (const [name, models, walk, expected] of [
        ['key-alone', {}, {}, ['zai::glm-5.3', FLASH, FLASH, FLASH]],
        ['own-subscription', { 'main-model': OWN }, { revisit: true, shortcut: true }, [OWN, '', '', '']],
        ['remote-engine', { 'main-model': REMOTE }, {}, [REMOTE, '', '', '']],
        ['back-on-the-key', [{ 'main-model': REMOTE }, { 'main-model': 'zai::glm-5.3' }], {}, ['zai::glm-5.3', FLASH, FLASH, FLASH]],
        ['chosen-Vision', { 'vision-model': FLASH, 'main-model': REMOTE }, {}, [REMOTE, '', FLASH, '']],
    ]) {
        const body = await finishFromAccounts(FRESH, `zai-subscription-main-${name}`, { inputs: { 'zai-key': ZAI_KEY }, models, ...walk });
        assert.deepEqual([body.OUROBOROS_MODEL, body.OUROBOROS_MODEL_LIGHT, body.OUROBOROS_MODEL_VISION, body.OUROBOROS_MODEL_FALLBACKS], expected, name);
    }
});

test('local fallback still permits the remote Main Vision suggestion', async () => {
    const body = await finishFromAccounts(FRESH, 'zai-local-fallback', {
        inputs: { 'zai-key': ZAI_KEY, 'local-source': '/models/local-test.gguf' }, localMode: 'fallback',
    });
    assert.equal(body.LOCAL_ROUTING_MODE, 'fallback');
    assert.equal(body.OUROBOROS_MODEL_VISION, 'zai::glm-5.3-flash');
});

for (const [name, models, expected] of [
    ['generated', {}, ''],
    ['main-edited', { 'main-model': 'zai::owner-main' }, ''],
    ['deliberate-Flash', { 'vision-model': 'zai::glm-5.3-flash' }, 'zai::glm-5.3-flash'],
]) {
    test(`Review & start reconciles ${name} Vision before preview when Main moves local`, async () => {
        const previews = [];
        const body = await finishFromAccounts(FRESH, `zai-shortcut-${name}`, {
            inputs: { 'zai-key': ZAI_KEY }, models, revisit: true, shortcut: true, previews,
            revisitInputs: { 'local-source': '/models/local-test.gguf' }, revisitLocalMode: 'all',
        });
        const localPreviews = previews.filter((draft) => draft.LOCAL_ROUTING_MODE === 'all');
        assert.ok(localPreviews.length > 0, 'the shortcut requested a preview of the local draft');
        assert.ok(localPreviews.every((draft) => draft.OUROBOROS_MODEL_VISION === expected));
        assert.equal(body.subscriptionsConnected, true);
        assert.equal(body.LOCAL_ROUTING_MODE, 'all');
        assert.equal(body.OUROBOROS_MODEL_VISION, expected);
        if (name === 'main-edited') assert.equal(body.OUROBOROS_MODEL, 'zai::owner-main');
    });
}

// Review & start passes the steps a quick start still asks (owner 2026-11-21: Skills joins Consciousness there), and
// only the ones the page offers: without Skills Consciousness goes on to Summary, without both Summary is next.
test('Review & start passes Consciousness and Skills where the page offers them, then Summary', async () => {
    const quiet = { ...BOOTSTRAP.consciousnessOffer, offered: false };
    for (const [stepOrder, consciousnessOffer] of [
        [BOOTSTRAP.stepOrder, BOOTSTRAP.consciousnessOffer],
        [BOOTSTRAP.stepOrder.filter((step) => step !== 'skills'), BOOTSTRAP.consciousnessOffer],
        [BOOTSTRAP.stepOrder.filter((step) => !['consciousness', 'skills'].includes(step)), quiet],
    ]) {
        const body = await finishFromAccounts({ ...FRESH, stepOrder, consciousnessOffer }, `quick-${stepOrder.length}`,
            { inputs: { 'zai-key': ZAI_KEY }, revisit: true, shortcut: true });
        assert.equal(body.subscriptionsConnected, true, stepOrder.join());
        assert.equal(body.consciousness, consciousnessOffer.offered ? true : undefined);
    }
});

// Owner 4A: a fresh local-only setup proposes no unreachable remote Light or Fallbacks — blank
// Light follows the local Main and blank Fallbacks is no chain (the server's own proposal). An
// owner's edit is saved as typed; with a router key beside the local runtime, the shipped
// router Light and Fallbacks are reachable and stay the proposal.
test('a fresh local-only setup saves Light and Fallbacks that follow the local Main', async () => {
    const local = { 'local-source': '/models/local-test.gguf' };
    const routerDefaults = BOOTSTRAP.modelDefaults.openrouter;
    const body = await finishFromAccounts(FRESH, 'local-only-slots', { inputs: local, localMode: 'all' });
    assert.deepEqual([body.LOCAL_ROUTING_MODE, body.OUROBOROS_MODEL, body.OUROBOROS_MODEL_LIGHT, body.OUROBOROS_MODEL_FALLBACKS],
        ['all', routerDefaults.main, '', '']);
    const edited = await finishFromAccounts(FRESH, 'local-only-edited', { inputs: local, localMode: 'all',
        models: { 'light-model': 'owner-light' } });
    assert.deepEqual([edited.OUROBOROS_MODEL_LIGHT, edited.OUROBOROS_MODEL_FALLBACKS], ['owner-light', '']);
    const initialState = { ...BOOTSTRAP.initialState, localSource: '/models/local-test.gguf', localRoutingMode: 'all',
        mainModel: 'owner-main', lightModel: 'owner-light', fallbackModel: 'owner-fallback', automaticModels: [] };
    const reopened = await finishFromAccounts({ ...BOOTSTRAP, freshInstall: false, initialState }, 'local-only-saved');
    assert.deepEqual([reopened.OUROBOROS_MODEL, reopened.OUROBOROS_MODEL_LIGHT, reopened.OUROBOROS_MODEL_FALLBACKS],
        ['owner-main', 'owner-light', 'owner-fallback']);
    const mixed = await finishFromAccounts(FRESH, 'local-fallback-router', { localMode: 'fallback',
        inputs: { ...local, 'openrouter-key': 'sk-or-v1-test-not-a-secret' } });
    assert.deepEqual([mixed.OUROBOROS_MODEL_LIGHT, mixed.OUROBOROS_MODEL_FALLBACKS], [routerDefaults.light, routerDefaults.fallback]);
});

// The compatible key's consent box on the real wizard, its rows on the editor's DOM stand-in. Setup's draft is read against the
// draft as it was mounted and a Test against what is stored (the saved state the wizard hands the editor in settings keys): what
// Start sends is the box's last visible choice, across Back, and a Test adds to what is stored only what the box differs in.
const LAB = 'http://lab.lan/v1';
const LAB_ROW = 'http://lab2.lan/v1';
const STORED = ['a1b2c3d4e5f60718293a4b5c', 'b2c3d4e5f60718293a4b5c6d'];  // inert stand-ins for the stored ids of both addresses

/** One walk of the wizard over a built-in and a named compatible key. `first` and `second` are what a person does to both on the
 *  visit before Next and the one after Back: tick the box (`true`), clear it (`false`), retype the address (`'address'`) or nothing. */
async function consentWalk(query, { stored = false, first, second, back = true, test = false,
    named = {}, providerReply, legacy = false }) {
    const { Stub } = await import('./helpers/settings_dom.js');
    const { NodeStub } = await import('./dashboard_dom_fixture.js');
    const row = { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: LAB_ROW,
        ...(stored ? { continue_unconfirmed: STORED[1] } : {}), ...named };
    const initialState = { ...BOOTSTRAP.initialState, freshInstall: false, compatibleBaseUrl: LAB, connections: [row], automaticModels: [],
        connections_if_unchanged: legacy ? undefined : 'lab-read-token',
        mainModel: 'openai-compatible::lab-model', compatibleContinueUnconfirmed: stored ? STORED[0] : '' };
    const proto = NodeStub.prototype;
    const kept = Object.fromEntries(['value', 'lastElementChild', 'insertAdjacentHTML', 'getBoundingClientRect'].map((key) => [key, Object.getOwnPropertyDescriptor(proto, key)]));
    Object.defineProperties(proto, {  // the editor's DOM stand-in: rows are parsed markup, a field holds what was typed
        value: { configurable: true, get() { return this.typed ?? this.attrs.value ?? ''; }, set(text) { this.typed = String(text); } },
        lastElementChild: { configurable: true, get() { return this.children.at(-1) || null; } },
        insertAdjacentHTML: { configurable: true, value(_where, html) { const parsed = new Stub('div'); parsed.innerHTML = html; [...parsed.children].forEach((child) => this.appendChild(child)); } },
        getBoundingClientRect: { configurable: true, value: () => ({ top: 0, left: 0, width: 0, height: 0, right: 0, bottom: 0 }) },
    });
    const element = Object.getOwnPropertyDescriptor(globalThis, 'Element');
    globalThis.Element = NodeStub;  // the editor asks whether a press landed on an element
    const seen = { ticked: [], offered: [], tests: [] };  // the boxes on return, as [built-in, named]; what each Test sent
    try {
        const body = await finishFromAccounts({ ...BOOTSTRAP, initialState }, query, { revisit: back, tests: seen.tests, providerReply,
            prepare(doc) { const root = new Stub('div'), byId = doc.getElementById; doc.getElementById = (id) => (id === 'root' ? root : byId(id)); },
            async onAccounts(doc, visit) {
                const root = doc.getElementById('root'), panel = root.querySelector('[data-settings-panel="providers"]');
                const keys = root.querySelectorAll('[data-connection-row]').filter((each) => each.dataset.kind === 'openai-compatible');
                const rows = [keys.find((each) => each.dataset.builtin === '1'), keys.find((each) => each.dataset.name === 'lab')];
                const box = (each) => each.querySelector('[data-connection-consent]');
                if (visit === 2) Object.assign(seen, { ticked: rows.map((each) => box(each).checked), offered: rows.map((each) => !each.querySelector('.accounts-key-consent').hidden) });
                const act = visit === 1 ? first : second;
                for (const each of rows) {
                    const input = act === 'address' ? each.querySelector('[data-connection-field="base_url"]') : box(each);
                    if (act === 'address') input.value = 'http://other.lan/v1'; else if (act !== undefined) input.checked = act;
                    if (act !== undefined) await panel.fire('input', { target: input });
                }
                if (test && visit === (back ? 2 : 1)) {
                    for (const each of rows) { await panel.fire('click', { target: each.querySelector('[data-connection-test]') }); await settle(); }
                    seen.testStatus = rows.map((each) => each.querySelector('[data-connection-test-status]').textContent);
                }
            } });
        return { body, ...seen };
    } finally {
        if (element) Object.defineProperty(globalThis, 'Element', element); else delete globalThis.Element;
        for (const [key, descriptor] of Object.entries(kept)) { if (descriptor) Object.defineProperty(proto, key, descriptor); else delete proto[key]; }
    }
}

test('Back keeps the last visible consent choice of the built-in and a named compatible key: Start sends exactly it', async () => {
    const lab = (body) => [body.OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED ?? 'left out', body.OUROBOROS_CONNECTIONS.find((row) => row.name === 'lab').continue_unconfirmed ?? ''];
    const cases = [  // [what happens, stored, before Next, after Back, the boxes ticked on return, what Start sends]
        ['given in the first setup', false, true, undefined, [], [LAB, LAB_ROW], false],
        ['given, kept across Back', false, true, undefined, [true, true], [LAB, LAB_ROW]],
        ['given, then cleared after Back', false, true, false, [true, true], ['left out', '']],
        ['given only after Back', false, undefined, true, [false, false], [LAB, LAB_ROW]],
        ['given, then the address retyped after Back', false, true, 'address', [true, true], ['', '']],
        ['a stored one withdrawn, kept across Back', true, false, undefined, [false, false], ['', '']],
        ['a stored one withdrawn, then given again after Back', true, false, true, [false, false], [LAB, LAB_ROW]],
        ['a stored one withdrawn only after Back', true, undefined, false, [true, true], ['', '']],
        ['a stored one, the address retyped after Back', true, undefined, 'address', [true, true], ['', '']],
        ['a stored one never touched', true, undefined, undefined, [true, true], STORED],
    ];
    for (const [what, stored, first, second, ticked, sent, back = true] of cases) {
        const walked = await consentWalk(`consent-back-${what.replace(/\W+/g, '-')}`, { stored, first, second, back });
        assert.equal(walked.body.connections_if_unchanged, 'lab-read-token');
        assert.deepEqual([walked.ticked, lab(walked.body)], [ticked, sent], what);
    }
    const withdrawn = await consentWalk('consent-back-offered', { stored: true, first: false });
    assert.deepEqual(withdrawn.offered, [true, true], 'a withdrawal Start has yet to save stays on the page, to be taken back');
});

test('a Test in setup adds to what is stored only what its box differs in, whatever the draft held before Back', async () => {
    const cases = [  // [what happens, stored, before Next, after Back, the consent a Test of the built-in key and of the named key adds]
        ['given in the first setup', false, true, undefined, [LAB, LAB_ROW], false],
        ['given only after Back', false, undefined, true, [LAB, LAB_ROW]],
        ['given before Back, kept', false, true, undefined, [LAB, LAB_ROW]],
        ['given before Back, cleared', false, true, false, [undefined, undefined]],
        ['stored, never touched', true, undefined, undefined, [undefined, undefined]],
        ['stored, withdrawn before Back', true, false, undefined, ['', '']],
        ['stored, withdrawn and given again', true, false, true, [undefined, undefined]],
    ];
    for (const [what, stored, first, second, adds, back = true] of cases) {
        const { tests } = await consentWalk(`consent-test-${what.replace(/\W+/g, '-')}`, { stored, first, second, back, test: true });
        assert.deepEqual([tests[0].overrides.OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED, tests[1].overrides.continue_unconfirmed], adds, what);
        assert.deepEqual(tests.map((request) => request.connections_if_unchanged), [undefined, 'lab-read-token'], what);
    }
});

test('reopened setup sends its bootstrap revision when testing the saved Hopscotch key and explains a stale Test', async () => {
    const error = 'API connections changed. Reload setup before testing the key.';
    for (const legacy of [false, true]) {
        const { tests, testStatus } = await consentWalk(`setup-hopscotch-test-${legacy}`, { test: true, legacy,
            named: { label: 'Hopscotch team', profile: 'hopscotch', base_url: 'https://api.hopscotchlabs.ai/v1', api_key: '***' },
            providerReply: (request) => request.connections_if_unchanged
                ? Response.json({ code: 'launch_rows_changed', error }, { status: 409 }) : Response.json({ ok: true }),
        });
        assert.equal(tests.length, 2, 'one Test per press, including the rendered built-in control');
        assert.equal(tests[0].connections_if_unchanged, undefined);
        assert.deepEqual(tests[1], { provider_id: 'openai-compatible', connection: 'lab', overrides: { profile: 'hopscotch' },
            ...(legacy ? {} : { connections_if_unchanged: 'lab-read-token' }) });
        assert.deepEqual(testStatus, ['Works', legacy ? 'Works' : `Not tested. ${error}`]);
    }
});

test('the Models step takes a Main on a remote engine with no account or key here; this computer\'s routes without access are refused', async () => {
    // A remote engine's Main is configured access there (server_runtime.has_remote_provider counts it): it needs no
    // account connected here and no key. The controls are the real validator's refusals for this computer's own
    // subscription with no account connected and an API route with no key.
    const modelIndex = BOOTSTRAP.stepOrder.indexOf('models');
    const bootstrap = { ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState },
        stepOrder: [...BOOTSTRAP.stepOrder.slice(modelIndex), ...BOOTSTRAP.stepOrder.slice(0, modelIndex)] };
    // Next with Main typed: the validator's sentence (the step's error line) and the step the wizard then shows.
    const next = async (query, main) => {
        const said = inertElement();
        said.firstElementChild = inertElement(); // The wizard writes the step error into this status child.
        let html = '';
        await withWizard(bootstrap, query, async ({ doc }) => {
            const input = doc.getElementById('main-model');
            input.value = main;
            input.fire('input');
            doc.getElementById('next-btn').fire('click');
            html = doc.getElementById('root').innerHTML;
        }, { prepare: (doc) => {
            const root = doc.getElementById('root');
            const find = root.querySelector;
            root.querySelector = (selector) => (selector === '.wizard-error' ? said : find(selector));
        } });
        return { said: said.firstElementChild.textContent, html };
    };
    const remote = await next('main=remote-only', 'claudexor@vps::codex=gpt-6-remote');
    assert.equal(remote.said, '', 'nothing refuses a remote Main');
    assert.match(remote.html, /How far Ouroboros reaches into its own code and this computer\./, 'Next moved on to Access');
    const local = await next('main=local-subscription', 'claudexor::codex=gpt-6');
    assert.equal(local.said, 'Main uses Codex, which has no configured access in this setup.');
    assert.doesNotMatch(local.html, /How far Ouroboros reaches/);
    const api = await next('main=api-without-key', 'openai::gpt-x');
    assert.equal(api.said, 'Main uses OpenAI, which has no configured access in this setup.');
    assert.doesNotMatch(api.html, /How far Ouroboros reaches/);
});

// R4: a Kimi Code membership key alone is quota, like a subscription: Budget does not ask for API limits (a blank one takes
// the server's default), says how the key waits, and Summary follows. Beside any key that bills by use, or a local model
// alone, the limits are asked exactly as before.
test('Budget asks no API limits where a Kimi Code key is the only access, and keeps them beside a metered key', async () => {
    const route = 'openai-compatible@kimi-code::k3.1-pro';
    const kimi = (extra = {}) => ({ kind: 'openai-compatible', name: 'kimi-code', label: 'Kimi Code', profile: 'kimi-code',
        base_url: 'https://api.kimi.ai/coding/v1', api_key: 'fixture-membership-key', ...extra });
    const fetch = async (url) => {
        const body = String(url) === '/api/onboarding/complete' ? { ok: true, runtime_mode: 'advanced', restart_required: false }
            : { items: [], model_sources: [], errors: [] };
        return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) };
    };
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const walk = async (name, initial) => {
        const bootstrap = { ...BOOTSTRAP, stepOrder: ['budget', 'summary'], initialState: { ...BOOTSTRAP.initialState, mainModel: route,
            fallbackModel: '', automaticModels: [], totalBudget: '', perTaskCostUsd: '', ...initial } };
        const seen = {};
        await withWizard(bootstrap, `kimi-budget=${name}`, async ({ doc }) => {
            await settle();
            seen.budget = doc.getElementById('root').innerHTML;
            doc.getElementById('next-btn').fire('click');
            await settle();
            seen.after = doc.getElementById('root').innerHTML;
        }, { fetch });
        return seen;
    };
    const closed = (html) => /<details class="wizard-collapse" data-collapse="api-budget" >/.test(html);
    const reachedSummary = (html) => /Start Ouroboros/.test(html);
    const held = (html) => /id="next-btn" type="button" disabled/.test(html) && /id="total-budget"/.test(html);  // Continue stays shut on Budget

    const alone = await walk('alone', { connections: [kimi()] });
    assert.ok(closed(alone.budget), 'the API limits stand closed');
    assert.match(alone.budget, /Optional with a membership key/);
    assert.match(alone.budget, /Kimi Code membership<\/h3>[\s\S]*?Ouroboros knows no price or remaining quota for it[\s\S]*?you try again after the reset/);
    assert.doesNotMatch(alone.budget, /Subscription quota|Codex credits/, 'membership alone never claims Codex credits');
    assert.equal(held(alone.budget), false, 'Continue is open with blank limits');
    assert.ok(reachedSummary(alone.after), 'blank limits do not stop Continue');
    assert.match(alone.after, /Waits for you to try again after the reset/);
    assert.doesNotMatch(alone.after, /Total API budget/);

    const mixed = await walk('mixed', { connections: [kimi()], openrouterKey: 'fixture-router-not-a-secret' });
    assert.equal(closed(mixed.budget), false, 'beside a metered key the limits stay open');
    assert.doesNotMatch(mixed.budget, /Optional with a membership key/);
    assert.match(mixed.budget, /<span class="selection-badge">Required<\/span>/, 'limits that hold Continue are not called optional');
    assert.ok(held(mixed.budget), 'and blank limits still keep Continue shut');
    assert.equal(reachedSummary(mixed.after), false);

    const off = await walk('off', { connections: [kimi({ enabled: false })], openrouterKey: 'fixture-router-not-a-secret' });
    assert.equal(closed(off.budget), false, 'a turned-off Kimi key does not make the budget optional');
    assert.ok(held(off.budget));
    assert.equal(reachedSummary(off.after), false);
});
