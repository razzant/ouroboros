// A page of card rows for the chat_cards.js tests: its server, start ledger, widget list and rooms, with the real mounts
// behind a recorder. Shared by chat_cards_replace.test.js and chat_cards_return.test.js.
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';

import { createHolds, HOLDS_KEY } from '../../modules/holds.js';
import { Element, installCardDom } from './card_dom.js';

// What a card hands its widget is read at the mount call: the real mounts run behind a recorder that chat_cards.js
// alone imports.
export const mounts = globalThis.__cardMounts = { frames: [], declared: [] };
const RECORDED = {
    'widget_module.js': `import * as real from './widget_module.js';
        export * from './widget_module.js';
        const note = (tab, hooks) => globalThis.__cardMounts.frames.push({ tab, hooks });
        export const mountModuleWidget = (host, tab, render, signal, handlers, hooks) => {
            note(tab, hooks); return real.mountModuleWidget(host, tab, render, signal, handlers, hooks); };
        export const mountRouteIframeWidget = (host, tab, render, signal, hooks, handlers) => {
            note(tab, hooks); return real.mountRouteIframeWidget(host, tab, render, signal, hooks, handlers); };`,
    'widgets.js': `import * as real from './widgets.js';
        export * from './widgets.js';
        export const mountDeclarativeWidget = (host, tab, render, options) => {
            globalThis.__cardMounts.declared.push({ tab, options }); return real.mountDeclarativeWidget(host, tab, render, options); };`,
};
const recorded = (url) => (url.endsWith('?recorded') ? RECORDED[url.split('/').at(-1).split('?')[0]] : undefined);
registerHooks({
    resolve(specifier, context, nextResolve) {
        const found = nextResolve(specifier, context);
        return context.parentURL?.endsWith('/modules/chat_cards.js') && RECORDED[found.url.split('/').at(-1)]
            ? { ...found, url: `${found.url}?recorded` } : found;
    },
    load(url, context, nextLoad) {
        const source = recorded(url);
        return source ? { format: 'module', shortCircuit: true, source } : nextLoad(url, context);
    },
});
export const { createChatCards, readCardBody } = await import('../../modules/chat_cards.js');

// The double has no form.elements: a control holds what was typed in it, else what its markup says.
export const valueOf = (control) => control && (control.typed ?? control.textContent);
Object.defineProperty(Element.prototype, 'elements', { configurable: true, get() {
    return { namedItem: (name) => { const control = this.querySelector(`[name="${name}"]`); return control && { get value() { return valueOf(control); } }; } };
} });

export const flush = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
export const json = (status, body) => ({ ok: status >= 200 && status < 300, status, headers: { get: () => 'application/json' },
    json: async () => body, text: async () => JSON.stringify(body) });
const page = (text) => ({ ok: true, status: 200, text: async () => text });
export const busy = json(503, { error: 'the task store is importing; retry shortly', reason_code: 'migrating' });
export const gone = json(404, { error: 'card not found', reason_code: 'card_not_found' });
// An answer the connection cut: the status came, the end of its JSON did not.
export const cut = { ...json(200), json: async () => { throw new SyntaxError('Unexpected end of JSON input'); } };

const TAB = { aquarium: 'tank', tram: 'stop', recipe: 'page' };
export const widget = (title, skill, input) => ({ kind: 'widget', title,
    widget: { skill, tab_id: TAB[skill], ...(input === undefined ? {} : { input }) } });
export const app = (title, sha256) => ({ kind: 'app', title, app: { sha256, size: 9, url: `/api/cards/${sha256}/app` } });
export const form = (title) => ({ kind: 'components', title, pinned: false, components: [{ type: 'action', label: title, submit: { id: 'go' } }] });

/**
 * One page: its server, start ledger (`held`: what it finds there) and rooms. A body GET answers with the card as it
 * was when the GET was sent: at once, or, for an id in `slow`, when the test calls `answer`. Every row is near the view but
 * those in `far`.
 */
function world({ held = {} } = {}) {
    const dom = installCardDom(), calls = [], stored = new Map(), waiting = [], rooms = [];
    const prior = Object.fromEntries(['fetch', 'IntersectionObserver'].map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
    const ledger = new Map([[HOLDS_KEY, JSON.stringify({ v: 1, entries: held })]]);
    const holds = createHolds({ win: { location: { href: 'http://local/' }, localStorage: {
        getItem: (key) => ledger.get(key) ?? null, setItem: (key, value) => ledger.set(key, value), removeItem: (key) => ledger.delete(key) } } });
    mounts.frames.length = mounts.declared.length = 0;
    const lists = [], starts = [], views = [];
    const w = {
        calls, routes: {}, // the skills' own routes, `METHOD url` to a body
        slow: new Set(), far: new Set(), slowLists: false, slowStart: null, // the one path of a frame's start that waits
        tabs: [{ skill: 'aquarium', tab_id: 'tank', revision: '1', render: { kind: 'module', entry: 'widget.js' } },
            { skill: 'tram', tab_id: 'stop', revision: '1', render: { kind: 'module', entry: 'widget.js' } },
            { skill: 'recipe', tab_id: 'page', revision: '1', render: { kind: 'declarative', components: [{ type: 'callout', text: 'Soup' }] } }],
        lists: () => calls.filter((call) => call === 'GET /api/widgets').length,
        // The skills' code is published anew: the next list says so.
        update() { w.tabs = w.tabs.map((tab) => ({ ...tab, revision: String(Number(tab.revision) + 1) })); },
        ledger: () => Object.keys(JSON.parse(ledger.get(HOLDS_KEY)).entries),
        reads: (id) => calls.filter((call) => call === `GET /api/cards/${id}`).length,
        started: (skill) => calls.filter((call) => call === `GET /api/extensions/${skill}/module/widget.js`).length,
        // `show_card` over the same id: the server's next revision, and the frame rooms hear about it.
        put(id, body) {
            const revision = (stored.get(id)?.revision || 0) + 1;
            stored.set(id, { card_id: id, revision, fallback_text: `${body.title} in words`, submissions_summary: [], ...body });
            return { type: 'card_state', card: { card_id: id, kind: body.kind, title: body.title, revision }, submissions_summary: [] };
        },
        async answer(id, reply) {
            const at = waiting.findIndex((one) => one.id === id);
            assert.ok(at >= 0, `a GET of ${id} is on its way`);
            const [one] = waiting.splice(at, 1);
            one.settle(reply || one.body);
            await flush();
        },
        async answerLists(reply) { lists.splice(0).forEach((settle) => settle(reply || json(200, { ui_tabs: w.tabs }))); await flush(); },
        /** The feed scrolls the row out of view, or back. */
        async see(row, near) {
            for (const view of views) if (view.rows.has(row)) view.hear([{ target: row, isIntersecting: near }]);
            await flush();
        },
        async answerStarts(error) { w.slowStart = null; starts.splice(0).forEach((settle) => settle(error)); await flush(); },
        /** A room as chat.js keeps one: what it asked paints while the visit that asked lasts. */
        room() {
            let visit = 0, open = true, writes = 0;
            const capture = () => { const at = visit; return () => open && at === visit; };
            const onDomWrite = (write) => { writes += 1; try { return write(); } finally { writes -= 1; } };
            const cards = createChatCards({ holds, settleMs: 5, visit: capture, onDomWrite, frameNode: (_msg, node) => {
                const bubble = document.createElement('div');
                bubble.append(node);
                return bubble;
            } });
            rooms.push(cards);
            // A history row names the card as first published.
            const show = (id, kind = 'widget') => cards.buildCard({ card: { card_id: id, kind, title: 'As published', revision: 1 },
                fallback_text: 'As published in words' });
            return {
                cards, show, hear: (msg) => cards.applyCardState(msg),
                writing: () => writes > 0, // inside a write that keeps the reading place
                leave() { open = false; visit += 1; },
                // Not laid out for a moment, with no visit ended.
                covered(on) { open = !on; },
                // Main plays the frames its socket kept and checks its cards; a Project's socket kept none of a card's
                // changes and opens again.
                backMain(kept) { open = true; cards.replayCards(capture(), kept, { refresh: true }); },
                backProject(laidOut = true) { open = laidOut; cards.replayCards(capture(), () => cards.reconnect()); open = true; },
                // Shown all along while the page's socket opens again: that ends the visit, as chat.js counts it.
                reopens() { visit += 1; cards.reconnect(); },
                // A window hidden and shown again checks no card, whatever its socket kept meanwhile: by default nothing.
                backQuietly(kept = () => false, laidOut = true) { open = laidOut; cards.replayCards(capture(), kept); open = true; },
            };
        },
        async close() {
            rooms.forEach((cards) => cards.destroy());
            // What a failed test leaves running ends with its page: a GET's lifetime, a frame's lease renewal.
            dom.win.emit('pagehide');
            for (const one of waiting.splice(0)) one.settle(one.body);
            await w.answerLists();
            await w.answerStarts();
            for (const [key, was] of Object.entries(prior)) if (was) Object.defineProperty(globalThis, key, was); else delete globalThis[key];
            dom.restore();
        },
    };
    globalThis.fetch = async (url, init = {}) => {
        init.signal?.throwIfAborted(); // as in a browser, nothing is sent for a frame already stopped
        const key = `${String(init.method || 'GET').toUpperCase()} ${url}`;
        calls.push(key);
        const error = w.slowStart?.test(url) && await new Promise((settle) => starts.push(settle));
        if (error) throw error;
        if (key === 'GET /api/widgets') return w.slowLists ? new Promise((settle) => lists.push(settle)) : json(200, { ui_tabs: w.tabs });
        if (Object.hasOwn(w.routes, key)) return json(200, w.routes[key]);
        if (url === '/api/widgets/asset-leases') return json(200, { token: 't', base_url: '/api/widget-resources/t/', expires_in: 120, renew_after: 40 });
        if (/^\/api\/(extensions|cards)\/[^/]+\/(module\/widget\.js|app)$/.test(url)) return page('// reviewed');
        const id = decodeURIComponent(url.split('/').at(-1)), card = stored.get(id), body = card ? json(200, card) : gone;
        return w.slow.has(id) ? new Promise((settle) => waiting.push({ id, body, settle })) : body;
    };
    globalThis.IntersectionObserver = class {
        constructor(hear) { this.hear = hear; this.rows = new Set(); views.push(this); }
        observe(row) { this.rows.add(row); queueMicrotask(() => this.rows.has(row) && this.hear([{ target: row, isIntersecting: !w.far.has(row) }])); }
        unobserve(row) { this.rows.delete(row); }
        disconnect() { this.rows.clear(); }
    };
    w.event = (room, skill) => room.cards.lifecycle({ skill, action: 'enabled' });
    w.event(w.room(), 'aquarium'); // the widget list is the page's own: read afresh for this test
    return w;
}

/** What the card offers and says now. */
export const offers = (row) => Object.fromEntries([['open', '[data-card-open]'], ['close', '[data-card-close]'], ['retry', '[data-card-retry]'],
    ['frame', 'iframe']].map(([name, selector]) => [name, Boolean(row.querySelector(selector))]));
export const RESTS = { open: false, close: false, retry: false, frame: false }, LIVE = { ...RESTS, close: true, frame: true };
export const FAILED = { ...RESTS, retry: true };
export const says = (row) => row.querySelector('.chat-card-status').textContent;
export const title = (row) => row.querySelector('.chat-card-title').textContent;
export const words = (row) => [row.querySelector('.chat-card-fallback')?.textContent, row.querySelector('[data-card-actions]').textContent];
export const press = async (row, name) => { row.querySelector(`[data-card-${name}]`)?.click(); await flush(); };
export const LOADING = 'Loading the card…', LOST = /^The card could not be loaded\. The task store is importing; retry shortly\./;
export const onPage = (name, run, options) => test(name, async () => {
    const w = world(options);
    try { await run(w); } finally { await w.close(); }
});
