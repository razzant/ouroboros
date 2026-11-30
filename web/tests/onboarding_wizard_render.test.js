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
async function withWizard(bootstrap, query, body, { fetch, location, prepare } = {}) {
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
        setTimeout: () => 0, clearTimeout() {}, setInterval: () => 0, clearInterval() {},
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
            OUROBOROS_RUNTIME_MODE: 'advanced',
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

function completionServer({ posted = SAVE_TIMEOUT, attempts = {}, language = null, starter = {} } = {}) {
    const server = { requests: [], sent: [], bodies: [], attempts, replaced: [], held: [], hold: () => false };
    const answer = (status, body) => ({ ok: status >= 200 && status < 300, status, text: async () => '', json: async () => body });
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

test('a framed wizard tells its host the chosen access level by its label as well as its id', async () => {
    // The browser twin of the restart screen (onboarding_overlay.js) prints the label; without it a person reads only "The chosen access…".
    const server = completionServer();
    await withWizard(SUMMARY_FIRST, 'save=framed-restart', async ({ doc }) => {
        const posted = [];
        window.parent = { postMessage: (message) => posted.push(message) };
        doc.getElementById('next-btn').fire('click');
        await settle();
        server.attempts[server.sent[0]] = { saved: true, receipt: receipt('cyber_pro', true) };
        doc.getElementById('check-save-btn').fire('click');
        await settle();
        assert.deepEqual(posted.map((message) => [message.type, message.restart_required, message.runtime_mode, message.runtime_label]),
            [['ouroboros:onboarding-complete', true, 'cyber_pro', 'Cyber Pro']]);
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
        assert.deepEqual(server.bodies[0].assignments_if_unchanged, { read: 'before' });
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
        return html.match(/<span class="selection-badge">([^<]*)<\/span>/)?.[1];
    };
    assert.equal(await badge('badge=nothing', {}), 'Optional');
    assert.equal(await badge('badge=key', { openrouterKey: 'sk-or-v1-abcdefghijklmnop' }), 'Configured');
    assert.equal(await badge('badge=local', { localSource: '/models/local-test.gguf' }), 'Configured');
    // What is entered is shown on load: a local-only setup opens the section as a key does.
    let html = '';
    await withWizard({ ...BOOTSTRAP, initialState: { ...BOOTSTRAP.initialState, localSource: '/models/local-test.gguf' } },
        'badge=local-open', ({ doc }) => { html = doc.getElementById('root').innerHTML; });
    assert.match(html, /data-collapse="api-access"\s+open>/);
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
    const waits = await summary('quota-without-fallback', '');
    assert.match(waits.html, /When quota runs out[\s\S]*?Waits for the reset, then continues/);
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
    assert.match(waits.budget, /If the pool is exhausted, Ouroboros waits for the reset\./, 'no Fallback is promised when none is set');
    const routed = await summary('quota-with-fallback', 'openai/gpt-5.6-luna');
    assert.match(routed.html, /When quota runs out[\s\S]*?Tries the Fallback, then waits for the reset/);
    assert.match(routed.html, /OpenRouter · openai\/gpt-5\.6-luna/, 'the Fallback row names its source in words');
    assert.match(routed.budget, /If the pool is exhausted, the Fallback models go first, then Ouroboros waits for the reset\./);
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
});

// Review r1 (Astra M1): pressing Update on Accounts can bring a catalog row the first preview did not have (Luna). A
// slot still holding what an earlier preview proposed is asked again, blank, so the next preview proposes from the new
// catalog and Light moves to Luna; a Main the owner set is sent as set, and nothing is proposed beside it.
// Review r2 (Carbon R2-MAJOR-1): slots are blanked only beside a Main that is itself asked again or blank (the server
// proposes nothing beside the owner's Main, so the limits must be computed for the slots as held).
// Review r3 (Astra R3-1): an adoption reloads the roles editor, so once the owner edits any role nothing is asked
// again or adopted: the draft goes as held and an edit in progress is never reloaded away.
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
    assert.ok(held.every((draft) => draft.OUROBOROS_MODEL === TEST && draft.OUROBOROS_MODEL_LIGHT === TEST), 'after an edit the draft is asked as held');
    assert.deepEqual([visionEdited.body.OUROBOROS_MODEL, visionEdited.body.OUROBOROS_MODEL_LIGHT, visionEdited.body.OUROBOROS_MODEL_VISION],
        [TEST, TEST, OWNER_VISION], 'nothing is adopted over an edited Models step: Light stays as shown, Vision is the owner\'s');
});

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
    assert.equal(row(mixed, 'When quota runs out'), 'Tries the Fallback, then waits for the reset');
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

// PR #1560: walk the real wizard from Accounts to the completion POST. A fresh Z.ai-only
// setup saves the provider's image-capable Vision; an owner's edit and an existing
// install's saved value, blank included, are what gets saved instead.
async function finishFromAccounts(bootstrap, query, { inputs = {}, models = {}, revisit = false,
    localMode = '', revisitInputs = {}, revisitLocalMode = '', shortcut = false, previews = [], prepare, onAccounts, tests = [] } = {}) {
    const posted = [];
    const subscription = JSON.parse(readFileSync(new URL('./fixtures/subscription_setup.json', import.meta.url), 'utf8'));
    let connected = false;
    const fetch = async (url, init = {}) => {
        let body = {};
        if (String(url) === '/api/onboarding/complete') {
            posted.push(JSON.parse(init.body));
            body = { ok: true, runtime_mode: 'advanced', restart_required: false };
        } else if (String(url) === '/api/providers/test') {
            tests.push(JSON.parse(init.body));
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
        type(models);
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
    }, { fetch, location, prepare });
    assert.equal(posted.length, 1, 'the walk reached the completion POST');
    return posted[0];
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
async function consentWalk(query, { stored = false, first, second, back = true, test = false }) {
    const { Stub } = await import('./helpers/settings_dom.js');
    const { NodeStub } = await import('./dashboard_dom_fixture.js');
    const row = { kind: 'openai-compatible', name: 'lab', label: 'Lab', base_url: LAB_ROW, ...(stored ? { continue_unconfirmed: STORED[1] } : {}) };
    const initialState = { ...BOOTSTRAP.initialState, freshInstall: false, compatibleBaseUrl: LAB, connections: [row], automaticModels: [],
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
        const body = await finishFromAccounts({ ...BOOTSTRAP, initialState }, query, { revisit: back, tests: seen.tests,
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
                }
            } });
        return { body, ...seen };
    } finally {
        if (element) Object.defineProperty(globalThis, 'Element', element); else delete globalThis.Element;
        for (const [key, descriptor] of Object.entries(kept)) { if (descriptor) Object.defineProperty(proto, key, descriptor); else delete proto[key]; }
    }
}

test('Back keeps the last visible consent choice of the built-in and a named compatible key: Start sends exactly it', async () => {
    const lab = (body) => [body.OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED, body.OUROBOROS_CONNECTIONS.find((row) => row.name === 'lab').continue_unconfirmed ?? ''];
    const cases = [  // [what happens, stored, before Next, after Back, the boxes ticked on return, what Start sends]
        ['given in the first setup', false, true, undefined, [], [LAB, LAB_ROW], false],
        ['given, kept across Back', false, true, undefined, [true, true], [LAB, LAB_ROW]],
        ['given, then cleared after Back', false, true, false, [true, true], ['', '']],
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
