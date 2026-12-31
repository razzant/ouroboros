// First-run setup for the node tests of its core: the served bootstrap, a document that parses the sheet's markup, a
// server that answers the few requests of the core, and four plain step bodies which hand the test their `env`.
import { readFileSync } from 'node:fs';

import { WITH_HELPERS, subscriptionDeclaration } from '../../modules/onboarding_agents_step.js';
import { startSetup } from '../../modules/onboarding_wizard.js';
import { Element, installCardDom } from './card_dom.js';

const read = (name) => JSON.parse(readFileSync(new URL(`../fixtures/${name}`, import.meta.url), 'utf8'));
/** What the server embeds in the page of an empty install (tests/test_onboarding_wizard.py holds the fixture to it). */
export const BOOTSTRAP = read('onboarding_bootstrap.json');
export const SUBSCRIPTION = read('subscription_setup.json');
export const settle = async () => { for (let round = 0; round < 25; round += 1) await new Promise((resolve) => setImmediate(resolve)); };

export const receipt = (runtimeMode = 'advanced', restartRequired = false) => ({ ok: true, status: 'saved', runtime_mode: runtimeMode,
    restart_required: restartRequired, preset: { applied: false, reason: 'not_requested', harnesses: [], receipt: {} } });

/** The helpers' controller as the core sees it: the preview answers at once, unless a test says otherwise. */
export function agentsDouble(options, more = {}) {
    const agents = {
        asked: [], roster: { enabled: true, items: [] }, answer: {}, previewError: '', previewFailure: null, previewPending: false,
        generatedPreviewReady: true, accountsKnown: true, assignmentGuard: { assignments_if_unchanged: { read: 'now' } },
        snapshot: null, catalogKnown: true, reads: {}, connected: [], without: WITH_HELPERS, refusal: null, refusedAtStart() {},
        declaration: () => subscriptionDeclaration({ connected: agents.connected, skipPresets: agents.without.skip, leftOut: agents.without.leftOut }),
        setWithout(change = {}) { agents.without = { ...agents.without, ...change }; return agents.refreshSubagentsPreview({ force: true }); },
        get availableSubagents() { return agents.roster; },
        async refreshSubagentsPreview() {
            const body = structuredClone(options.previewPayload());
            agents.asked.push(body);
            const answer = typeof agents.answer === 'function' ? agents.answer(body) : agents.answer;
            const held = options.heldPreview(body, answer);
            if (held) agents.asked.push(structuredClone(held));
            options.onSetupPreview(answer);
            if (!agents.slow) options.onPreviewStatus();  // `slow`: a test says itself when the answer has settled
            return true;
        },
        previewSettled: () => options.onPreviewStatus(),
        connect(harnesses, models = harnesses) { agents.connected = harnesses; options.onChange(harnesses, models); },
        invalidateGeneratedPreview() {},
        async disposeForCompletion() { agents.disposed = true; },
        ...more,
    };
    return agents;
}

/**
 * Open setup. `bootstrap`: what differs from the fixture (`initialState` is merged); `fresh`: a new install; `server(call,
 * body)` answers a request with `{ status, body, headers }`, undefined for an empty 200; `bodies`: a step's own double;
 * `ask`: the confirmation dialog's double.
 * Returns the page, its `env`, what was posted to Start, and `close()`.
 */
export async function openSetup({ bootstrap = {}, state = {}, fresh = true, server = () => undefined, bodies = {}, win = {}, agents = {}, ask } = {}) {
    const dom = installCardDom();
    const { doc } = dom;
    const calls = [], posted = [], left = [], put = {};
    Element.prototype.getBoundingClientRect ??= () => ({ top: 0, left: 0, width: 0, height: 0 });
    Element.prototype.scrollTop ??= 0;
    const root = doc.createElement('div');
    root.setAttribute('id', 'root');
    doc.body.append(root);
    doc.getElementById = (id) => (doc.body.querySelector(`[id="${id}"]`));
    doc.addEventListener = () => {};
    doc.removeEventListener = () => {};
    doc.defaultView = dom.win;
    Object.assign(dom.win, { document: doc, location: { origin: 'http://127.0.0.1:8765', href: 'http://127.0.0.1:8765/onboarding', search: '', replace: (href) => left.push(href) },
        // Reduced motion: the sign wakes at once, so a finished Start leaves within the test's own turns.
        matchMedia: () => ({ matches: true, addEventListener() {}, removeEventListener() {} }), navigator: { userAgent: 'node', languages: ['en'] } }, win);
    const install = (name, value) => { put[name] = Object.getOwnPropertyDescriptor(globalThis, name); Object.defineProperty(globalThis, name, { configurable: true, writable: true, value }); };
    install('ResizeObserver', class { observe() {} disconnect() {} });
    install('fetch', async (url, init = {}) => {
        const call = `${init.method || 'GET'} ${url}`, body = init.body ? JSON.parse(init.body) : undefined;
        calls.push(call);
        if (call === 'POST /api/onboarding/complete') posted.push(body);
        const answer = await server(call, body);
        if (answer instanceof Error) throw answer;
        const { status = 200, body: said = {}, headers = {} } = answer || (call === 'POST /api/onboarding/complete' ? { body: receipt() } : {});
        return { ok: status < 300, status, headers: { get: (name) => headers[name] || null }, json: async () => structuredClone(said), text: async () => JSON.stringify(said) };
    });
    let env = null, helpers = null;
    const plain = (id, more = {}) => ({ html: () => `<h2 class="step-title">${id}</h2>`, mount() {}, ...more });
    const made = {
        signin(given) { env = given; helpers = agentsDouble(given.agentsOptions, agents); return plain('accounts', { agents: helpers, ...bodies.signin?.(given) }); },
        limits: (given) => plain('budget', { summaryRows: () => [], ...bodies.limits?.(given) }),
        skills: (given) => ({ html: () => '<h2 class="step-title">skills</h2>', mount() {}, destroy() {}, payload: () => ({}), ...bodies.skills?.(given) }),
        summary: (given) => ({ html: () => '<h2 class="step-title">summary</h2>', bind() {}, refresh() {}, lead() {}, ...bodies.summary?.(given) }),
    };
    const full = { ...BOOTSTRAP, freshInstall: fresh, ...bootstrap, initialState: { ...BOOTSTRAP.initialState, ...state } };
    startSetup({ bootstrap: structuredClone(full), root, bodies: made, ask });
    await settle();
    const button = (id) => doc.getElementById(id);
    const page = {
        dom, doc, root, env, agents: helpers, calls, posted, left,
        step: () => root.querySelector('[aria-current="step"]')?.dataset.step,
        said: () => root.querySelector('.wizard-error').textContent,
        shown: () => root.querySelectorAll('button').filter((node) => node.id.endsWith('-btn') && !node.hidden).map((node) => node.id),
        fact: (id) => root.querySelector(`[data-step="${id}"]`).querySelector('.wizard-step-fact').textContent,
        async press(id) { button(id).click(); await settle(); },
        async rail(id) { const row = root.querySelector(`[data-step="${id}"]`); if (!row.disabled) row.click(); await settle(); },
        button,
        close() {
            dom.win.emit('pagehide', { persisted: false });
            for (const [name, descriptor] of Object.entries(put)) if (descriptor) Object.defineProperty(globalThis, name, descriptor); else delete globalThis[name];
            dom.restore();
        },
    };
    return page;
}

/** A new install whose OpenRouter key was just accepted: the shortest finished sign-in. */
export async function signedIn(options = {}) {
    const page = await openSetup(options);
    page.env.state.openrouterKey = 'sk-or-v1-fixture';
    await page.env.think({ kind: 'key', source: 'openrouter', name: 'OpenRouter' });
    await settle();
    return page;
}
