// Living cards in the feed (chat_cards.js): one row live and on replay, never an empty box (the fallback text shows
// while the body loads and when it cannot be read), Keep on Widgets with Undo, Make it a skill and an app's submit
// into the owner's draft (never a send), card_state, at most three live frames, and the start ledger: a frame's start
// stands until its load and a second, a card held after a start the page did not outlive rests as its words with the
// reason and Open (which starts it without its saved state), Close keeps a card as its face, an app's errors show.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { STATE_READ_LIFETIME_MS } from '../modules/api_client.js';
import { createChatCards, createFrameBudget, MAX_CARD_READS, readCardBody } from '../modules/chat_cards.js';
import { applyPayload, currentPayload, pendingMisses } from '../modules/i18n.js';
import { createHolds, HELD_LINES, HOLDS_KEY } from '../modules/holds.js';
import { createChatMedia } from '../modules/chat_media.js';
import { messageRow } from '../modules/message_actions.js';
import { stampNodeTimestamp } from '../modules/chat_activity.js';
import { createHeldAdmission, roomSocket } from '../modules/room_retire.js';
import { installCardDom } from './helpers/card_dom.js';
import { joinFrame } from './helpers/fake_channel.js';

const flush = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const json = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => body, text: async () => JSON.stringify(body) });
const page = (html) => ({ ok: true, status: 200, json: async () => { throw new Error('text'); }, text: async () => html });

function serve(routes) {
    const calls = [];
    const prior = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        const key = `${String(init.method || 'GET').toUpperCase()} ${url}`;
        calls.push(key);
        const route = routes[key];
        return (typeof route === 'function' ? route(init) : route) || json(404, { error: 'card not found', reason_code: 'card_not_found' });
    };
    return { calls, restore: () => { globalThis.fetch = prior; } };
}

function feed({ composer = null, holds = undefined, settleMs = 5, visit = undefined } = {}) {
    const frameNode = (msg, node) => {
        const bubble = document.createElement('div');
        bubble.className = 'chat-bubble assistant';
        bubble.append(node);
        return bubble;
    };
    return createChatCards({ frameNode, composer: () => composer, ...(holds ? { holds } : {}), ...(visit ? { visit } : {}), settleMs });
}

function liveCards(chatId, captureCardVisit) {
    const root = document.createElement('div');
    const media = createChatMedia({
        chatSessionId: 's', durableChatMediaUrl: () => '', formatMsgTime: () => null, senderLabel: () => 'Owner',
        insertMessageNode: (node) => root.append(node), stampNodeTimestamp,
    });
    const handlers = new Map();
    const emit = (event, msg) => { for (const fn of [...handlers.get(event) || []]) fn(msg); };
    const ws = roomSocket({ ws: {}, isConnected: () => true, servingProfileScope: () => 'profile', on(event, fn) {
        const group = handlers.get(event) || new Set();
        handlers.set(event, group); group.add(fn); return () => group.delete(fn);
    } });
    const thread = (msg) => msg.chat_id === chatId;
    const admission = createHeldAdmission({ feed: root, chatId, thread, log: () => false, showsQuestion: () => false });
    const seen = new Set();
    const delivery = media.wireDeliveries({
        onWs: ws.on, isMyThread: thread, syncChatStatus() {},
        seenMessageKeys: seen, rememberMessageKey: (key) => seen.add(key), chatMediaMessageKey: () => '',
        documentMessageKey: () => '', messagesRoot: () => root, captureCardVisit,
    });
    return { root, media, emit, ws, admission, delivery };
}

// A ledger over one storage map, as the next page opening on this device would read it.
function ledgerStore() {
    const map = new Map();
    return { map, getItem: (key) => (map.has(key) ? map.get(key) : null), setItem: (key, value) => map.set(key, String(value)),
        removeItem: (key) => map.delete(key) };
}
const ledgerOn = (store) => createHolds({ win: { location: { href: 'http://local/' }, localStorage: store } });
const ledgerEntries = (store) => JSON.parse(store.map.get(HOLDS_KEY) || 'null')?.entries || {};

const identity = (id, kind, extra = {}) => ({ type: 'card', role: 'assistant', card: { card_id: id, kind, title: 'Plans', revision: 1 },
    fallback_text: 'Basic 9 · Pro 19', ts: '2026-10-17T10:00:00Z', ...extra });
const componentsBody = (id, extra = {}) => ({ card_id: id, kind: 'components', title: 'Plans', fallback_text: 'Basic 9 · Pro 19', revision: 1,
    pinned: false, components: [{ type: 'action', label: 'Choose Pro', submit: { id: 'pro' } }], submissions_summary: [], ...extra });
// The same card as a history row (chat.js applies it through `appendDelivery`).
const historyRow = (id, kind, offset) => ({ ...identity(id, kind), type: undefined, msg_type: 'card', system_type: 'card',
    text: 'Basic 9 · Pro 19', history_id: `chat:${offset}`, history_position: { source: 'chat', offset } });
const clockBody = (id) => json(200, { card_id: id, kind: 'widget', title: 'Clock', fallback_text: '10:00', revision: 1,
    widget: { skill: 'clock', tab_id: 'face' } });
const clockTabs = (text) => json(200, { ui_tabs: [{ skill: 'clock', tab_id: 'face', revision: '1',
    render: { kind: 'declarative', components: [{ type: 'callout', text }] } }] });

test('at most three frames live: near ones mount while there is room, far ones unmount, Open makes room', () => {
    const log = [];
    const budget = createFrameBudget({ max: 3, mount: (r) => log.push(`+${r}`), unmount: (r) => log.push(`-${r}`) });
    for (const record of ['a', 'b', 'c', 'd']) budget.near(record, true);
    assert.deepEqual(budget.live(), ['a', 'b', 'c']);
    budget.near('a', false);
    assert.deepEqual(budget.live(), ['b', 'c', 'd'], 'the far one unmounted, the waiting near one took its place');
    budget.open('e');
    assert.equal(budget.live().length, 3);
    assert.ok(budget.live().includes('e'));
    budget.forget('e');
    assert.ok(!budget.live().includes('e'));
    assert.deepEqual(log.slice(0, 5), ['+a', '+b', '+c', '-a', '+d']);
});

test('a near frame the ledger holds waits for Open; Open still mounts it', () => {
    const log = [];
    const held = new Set(['b']);
    const budget = createFrameBudget({ max: 3, mount: (r) => log.push(`+${r}`), unmount: (r) => log.push(`-${r}`),
        canStart: (record) => !held.has(record) });
    for (const record of ['a', 'b', 'c']) budget.near(record, true);
    assert.deepEqual(budget.live(), ['a', 'c'], 'the held one does not start by itself');
    budget.open('b');
    assert.deepEqual(budget.live(), ['a', 'c', 'b'], 'the owner\'s Open starts it');
});

test('a card body is read once per revision; a failed read is tried again', async () => {
    let reads = 0;
    const read = async () => { reads += 1; if (reads === 3) throw new Error('down'); return { revision: reads === 1 ? 1 : 2 }; };
    await readCardBody('card_cache1', 1, read);
    await readCardBody('card_cache1', 1, read);
    assert.equal(reads, 1);
    await readCardBody('card_cache1', 2, read);
    assert.equal(reads, 2, 'a newer revision is read again');
    await assert.rejects(readCardBody('card_cache1', 3, read));
    await readCardBody('card_cache1', 3, read);
    assert.equal(reads, 4, 'a failed read is not cached');
});

test('a card\'s read is awaited until it settles, answered or failed: its place keeps nothing of the room that asked', async () => {
    for (const failed of [false, true]) {
        const id = `card_awaited_${failed}`, sent = [];
        const read = (_url, cached) => new Promise((resolve, reject) => { sent.push({ cached, resolve, reject }); });
        const first = readCardBody(id, 1, read), [{ cached, resolve, reject }] = sent, awaited = () => true;
        cached.awaited = awaited;
        assert.equal(readCardBody(id, 1, read), first, 'joined on its way');
        assert.deepEqual([sent.length, cached.awaited], [1, awaited]);
        if (failed) reject(new Error('cut')); else resolve({ revision: 1 });
        await first.catch(() => {});
        assert.equal(Boolean(cached.awaited), false);
    }
});

test('the fallback text shows while the body loads; a component card then draws with Keep on Widgets, then Undo', async () => {
    const dom = installCardDom();
    let pinned = false;
    const server = serve({
        'GET /api/cards/card_k1': () => json(200, componentsBody('card_k1', { pinned })),
        'POST /api/cards/card_k1/pin': () => { pinned = true; return json(200, { ok: true, card_id: 'card_k1', pinned: true }); },
        'DELETE /api/cards/card_k1/pin': () => { pinned = false; return json(200, { ok: true, card_id: 'card_k1', pinned: false }); },
    });
    try {
        const cards = feed();
        const bubble = cards.buildCard(identity('card_k1', 'components'));
        assert.ok(bubble.classList.contains('chat-card-bubble'));
        assert.equal(bubble.dataset.cardId, 'card_k1');
        assert.equal(bubble.querySelector('.chat-card-fallback').textContent, 'Basic 9 · Pro 19', 'never an empty box');
        assert.equal(bubble.querySelector('.chat-card-status').textContent, 'Loading the card…');
        assert.equal(bubble.querySelector('.chat-card-made').textContent, 'Ouroboros made this');
        await flush();
        assert.equal(bubble.querySelector('.chat-card-fallback'), null);
        assert.equal(bubble.querySelector('[data-widget-action]').textContent, 'Choose Pro');
        assert.equal(bubble.querySelector('.chat-card-status').hidden, true);
        bubble.querySelector('[data-card-pin]').click();
        await flush();
        assert.deepEqual(server.calls.filter((c) => c.includes('/pin')), ['POST /api/cards/card_k1/pin']);
        assert.match(bubble.querySelector('[data-card-actions]').textContent, /Kept on Widgets/);
        assert.equal(bubble.querySelector('[data-card-unpin]').textContent, 'Undo');
        bubble.querySelector('[data-card-unpin]').click();
        await flush();
        assert.equal(server.calls.at(-1), 'DELETE /api/cards/card_k1/pin');
        assert.equal(bubble.querySelector('[data-card-pin]').textContent, 'Keep on Widgets');
        // The kept state from another window arrives as extension_lifecycle for skill "_cards".
        cards.lifecycle({ skill: '_cards', action: 'card_pinned', data: { card_id: 'card_k1' } });
        assert.equal(bubble.querySelector('[data-card-unpin]').textContent, 'Remove');
        cards.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

test('a card that cannot be read keeps its words: Retry after a failure, a plain note when it is gone', async () => {
    const dom = installCardDom();
    let failing = true;
    const server = serve({
        'GET /api/cards/card_f1': () => (failing ? json(503, { error: 'the task store is importing; retry shortly', reason_code: 'migrating' })
            : json(200, componentsBody('card_f1'))),
    });
    try {
        const cards = feed();
        const broken = cards.buildCard(identity('card_f1', 'components'));
        await flush();
        assert.equal(broken.querySelector('.chat-card-fallback').textContent, 'Basic 9 · Pro 19');
        // The shared failure words: the server's own reason for a person, never its code (U131).
        assert.match(broken.querySelector('.chat-card-status').textContent, /^The card could not be loaded\. The task store is importing; retry shortly\./);
        assert.doesNotMatch(broken.querySelector('.chat-card-status').textContent, /migrating/);
        assert.equal(broken.querySelector('.chat-card-status').dataset.tone, 'danger');
        failing = false;
        broken.querySelector('[data-card-retry]').click();
        await flush();
        assert.equal(broken.querySelector('[data-widget-action]').textContent, 'Choose Pro');

        const gone = cards.buildCard(identity('card_g1', 'components'));
        await flush();
        assert.equal(gone.querySelector('.chat-card-fallback').textContent, 'Basic 9 · Pro 19');
        assert.equal(gone.querySelector('.chat-card-status').textContent, 'This card is no longer available.');
        assert.equal(gone.querySelector('[data-card-retry]'), null);
        cards.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

test('living-card repaint keeps Retry, Undo, a pinned error, and focused controls', async () => {
    const dom = installCardDom(), prior = currentPayload();
    const template = 'The card could not be loaded. {error}';
    const server = serve({
        'GET /api/cards/locale-broken': json(503, { error: 'store warming' }),
        'GET /api/cards/locale-keep': json(200, componentsBody('locale-keep')),
        'POST /api/cards/locale-keep/pin': json(200, { pinned: true }),
        'DELETE /api/cards/locale-keep/pin': json(503, { error: 'raw <reason>' }),
    });
    const cards = feed();
    try {
        applyPayload({ language: 'de', entries: {} });
        const broken = cards.buildCard(identity('locale-broken', 'components'));
        const kept = cards.buildCard(identity('locale-keep', 'components'));
        await flush();
        assert.ok(pendingMisses().includes(template), 'the live failure offered its clean template');
        assert.ok(!pendingMisses().some(key => key.includes('warming')));
        kept.querySelector('[data-card-pin]').click(); await flush();
        const undo = kept.querySelector('[data-card-unpin]'), retry = broken.querySelector('[data-card-retry]');
        assert.ok(undo && retry);
        retry.focus();
        const calls = server.calls.length;
        applyPayload({ language: 'ru', entries: { [template]: { text: 'Карточка недоступна. {error}' },
            Retry: { text: 'Повторить' }, Undo: { text: 'Отменить' }, 'Not removed: {error}': { text: 'Не снято: {error}' },
            'Basic 9 · Pro 19': { text: 'DO NOT TRANSLATE' } } });
        window.emit('ouro:language-changed');
        assert.equal(broken.querySelector('[data-card-retry]'), retry);
        assert.equal(retry.textContent, 'Повторить');
        assert.equal(document.activeElement, retry);
        assert.match(broken.querySelector('[data-card-status-words]').textContent, /Карточка недоступна\. Store warming\./);
        assert.equal(broken.querySelector('.chat-card-fallback').textContent, 'Basic 9 · Pro 19');
        assert.equal(kept.querySelector('[data-card-unpin]'), undo);
        assert.equal(undo.textContent, 'Отменить');
        assert.equal(server.calls.length, calls);
        assert.deepEqual(pendingMisses(), []);
        undo.click(); await flush();
        const error = kept.querySelector('[data-card-pin-error]');
        assert.equal(error.textContent, 'Не снято: raw <reason>');
        applyPayload({ language: 'de', entries: {} });
        window.emit('ouro:language-changed');
        assert.equal(kept.querySelector('[data-card-pin-error]'), error);
        assert.equal(error.textContent, 'Not removed: raw <reason>');
    } finally { cards.destroy(); server.restore(); dom.restore(); applyPayload(prior); }
});

test('an app shows its face with Open; open, its submit and Make it a skill fill the draft on their own line', async () => {
    const dom = installCardDom();
    const server = serve({
        'GET /api/cards/card_a1': json(200, { card_id: 'card_a1', kind: 'app', title: 'Loan', fallback_text: 'A loan calculator', revision: 1,
            app: { sha256: 'f00d', size: 12, url: '/api/cards/card_a1/app' }, submissions_summary: [] }),
        'GET /api/cards/card_a1/app': page('<p>calc</p>'),
    });
    try {
        const inserted = [];
        const composer = { input: { value: 'Hello', selectionStart: 5 }, insertAtCursor: (text) => inserted.push(text) };
        const cards = feed({ composer });
        const bubble = cards.buildCard(identity('card_a1', 'app', { card: { card_id: 'card_a1', kind: 'app', title: 'Loan', revision: 1 },
            fallback_text: 'A loan calculator' }));
        await flush();
        assert.equal(bubble.querySelector('.chat-card-face').querySelector('.chat-card-fallback').textContent, 'A loan calculator');
        assert.equal(bubble.querySelector('iframe'), null, 'no frame before Open (no viewport observer here)');
        bubble.querySelector('[data-card-open]').click();
        await flush();
        const frame = bubble.querySelector('iframe');
        assert.equal(frame.getAttribute('sandbox'), 'allow-scripts');
        assert.ok(server.calls.includes('GET /api/cards/card_a1/app'));
        frame.contentWindow = {};
        const nonce = frame.srcdoc.match(/const nonce = "([^"]+)"/)[1];
        window.emit('message', { source: frame.contentWindow, data: { type: 'ouro-card-submit', value: { monthly: 1520 }, summary: 'Monthly', nonce } });
        assert.deepEqual(inserted, ['\nFrom «Loan»: Monthly {"monthly":1520}']);
        bubble.querySelector('[data-card-make-skill]').click();
        assert.equal(inserted[1], '\nTurn the card «Loan» into a skill so I can keep it on Widgets.');
        composer.input = { value: '', selectionStart: 0 };
        bubble.querySelector('[data-card-make-skill]').click();
        assert.equal(inserted[2], 'Turn the card «Loan» into a skill so I can keep it on Widgets.', 'an empty draft takes the line as is');
        cards.release(bubble);
        assert.equal(bubble.querySelector('iframe'), null, 'released: the frame is gone');
        assert.equal(window.listeners('message'), 0);
    } finally {
        server.restore();
        dom.restore();
    }
});

test('card_state: recorded presses update the drawn card in place; a newer revision is read again', async () => {
    const dom = installCardDom();
    let revision = 1;
    const server = serve({ 'GET /api/cards/card_s1': () => json(200, componentsBody('card_s1', {
        revision, components: [{ type: 'action', label: revision === 1 ? 'Choose Pro' : 'Choose Max', submit: { id: 'pro', once: true } }],
    })) });
    try {
        const cards = feed();
        const bubble = cards.buildCard(identity('card_s1', 'components'));
        await flush();
        const reads = () => server.calls.filter((c) => c === 'GET /api/cards/card_s1').length;
        assert.equal(reads(), 1);
        cards.applyCardState({ type: 'card_state', card: { card_id: 'card_s1', kind: 'components', title: 'Plans', revision: 1 },
            submissions_summary: [{ action_id: 'pro', label: 'Choose Pro', at: 't', delivery: 'delivered' }], submissions_dropped: 0 });
        assert.equal(reads(), 1, 'a press needs no read');
        assert.equal(bubble.querySelector('[data-widget-action]').disabled, true, 'its once control counted');
        revision = 2;
        assert.equal(cards.applyCardState({ type: 'card_state', card: { card_id: 'card_s1', revision: 2 }, submissions_summary: [] }), true);
        await flush();
        assert.equal(reads(), 2);
        assert.equal(bubble.querySelector('[data-widget-action]').textContent, 'Choose Max');
        assert.equal(cards.applyCardState({ card: { card_id: 'card_unknown', revision: 9 } }), false, 'a card this room does not show');
        // A change missed while the socket was down is read when it opens again; the same body stays drawn.
        const action = bubble.querySelector('[data-widget-action]');
        cards.reconnect();
        await flush();
        assert.equal(reads(), 3);
        assert.equal(bubble.querySelector('[data-widget-action]'), action, 'the same body is not drawn again');
        revision = 3;
        cards.reconnect();
        await flush();
        assert.equal(reads(), 4);
        assert.equal(bubble.querySelector('[data-widget-action]'), action, 'a newer component body updates the current mount');
        cards.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

test('a reopened tea queue follows its own order receipt across row release and room replacement', async () => {
    const dom = installCardDom();
    const card = { card_id: 'card_tea_receipts', kind: 'components', title: 'Tea queue', revision: 1 };
    const message = { type: 'card', card, fallback_text: 'Tea queue' };
    const sent = [];
    let summary = [], reply, finishOldRead;
    let delayRead = false;
    const server = serve({
        'GET /api/cards/card_tea_receipts': () => {
            const snapshot = json(200, { ...card, fallback_text: 'Tea queue', submissions_summary: summary,
                components: [{ type: 'action', label: 'Order tea', submit: { id: 'brew' } }] });
            if (!delayRead) return snapshot;
            delayRead = false;
            return new Promise((resolve) => { finishOldRead = () => resolve(snapshot); });
        },
        'POST /api/decisions': ({ body }) => {
            sent.push(JSON.parse(body).request_id);
            return new Promise((resolve) => { reply = (status, data) => resolve(json(status, data)); });
        },
    });
    let cards = feed();
    const open = async () => { const row = cards.buildCard(message); await flush(); return row; };
    const order = async (row) => { row.querySelector('[data-widget-action]').click(); await flush(); return sent.at(-1); };
    const status = (row) => row.querySelector('[data-widget-feedback]')?.textContent;
    const frame = () => cards.applyCardState({ type: 'card_state', card, submissions_summary: summary });
    try {
        let row = await open();
        const first = { action_id: 'brew', request_id: await order(row), delivery: 'delivered' };
        assert.ok(first.request_id);
        cards.release(row);
        summary = [first];
        frame();
        reply(503, { error: 'Reply unavailable' });
        await flush();
        row = await open();
        assert.equal(status(row), 'Sent ✓', 'the same revision now contains the accepted order');
        assert.equal(sent.length, 1, 'reopening only reads');
        const second = { ...first, request_id: await order(row) };
        assert.notEqual(second.request_id, first.request_id);
        reply(503, { error: 'Second reply unavailable' });
        await flush();
        cards.destroy();
        cards = feed();
        row = await open();
        assert.match(status(row), /Second reply unavailable/, 'the older receipt cannot paint this mount as sent');
        delayRead = true;
        cards.reconnect();
        await flush();
        summary = [first, { ...second, reason_code: 'awaiting_recipient_read' }];
        frame();
        finishOldRead();
        await flush();
        assert.equal(status(row), 'Saved · the task reads it when it continues');
        cards.release(row);
        row = await open();
        assert.equal(status(row), 'Saved · the task reads it when it continues');
        summary = [first, second];
        frame();
        assert.equal(status(row), 'Sent ✓');
        assert.equal(sent.length, 2);
        assert.notEqual(await order(row), second.request_id, 'the next explicit order starts anew');
        reply(200, { ok: true, delivery: 'delivered' });
        await flush();
        assert.equal(new Set(sent).size, 3);
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('overlapping reads: an older answer that settles after a newer one never draws the older card back', async () => {
    const dom = installCardDom();
    const held = [];
    let calls = 0;
    const body = (revision) => json(200, componentsBody('card_o1', { revision,
        components: [{ type: 'action', label: revision === 1 ? 'Choose Pro' : 'Choose Max', submit: { id: 'pro' } }] }));
    const server = serve({ 'GET /api/cards/card_o1': () => {
        calls += 1;
        return calls === 1 ? new Promise((resolve) => held.push(() => resolve(body(1)))) : body(2);
    } });
    try {
        const cards = feed();
        const bubble = cards.buildCard(identity('card_o1', 'components'));
        await flush();
        cards.applyCardState({ type: 'card_state', card: { card_id: 'card_o1', revision: 2 }, submissions_summary: [] });
        await flush();
        assert.equal(bubble.querySelector('[data-widget-action]').textContent, 'Choose Max', 'the newer card is drawn');
        held.shift()();
        await flush();
        assert.equal(bubble.querySelector('[data-widget-action]').textContent, 'Choose Max', 'the late older answer is dropped');
        assert.equal(calls, 2);
        cards.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

test('a widget card whose skill is off keeps its words and says so', async () => {
    const dom = installCardDom();
    const server = serve({
        'GET /api/cards/card_w1': json(200, { card_id: 'card_w1', kind: 'widget', title: 'Weather', fallback_text: 'Sunny', revision: 1,
            widget: { skill: 'weather', tab_id: 'now' }, submissions_summary: [] }),
        'GET /api/widgets': json(200, { ui_tabs: [{ key: 'other:tab', skill: 'other', tab_id: 'tab', render: { kind: 'declarative', components: [] } }] }),
    });
    try {
        const cards = feed();
        const bubble = cards.buildCard(identity('card_w1', 'widget', { card: { card_id: 'card_w1', kind: 'widget', title: 'Weather', revision: 1 },
            fallback_text: 'Sunny' }));
        await flush();
        assert.equal(bubble.querySelector('.chat-card-fallback').textContent, 'Sunny');
        assert.equal(bubble.querySelector('.chat-card-status').textContent, 'This skill is off.');
        assert.equal(bubble.querySelector('[data-card-actions]').textContent, '', 'a skill\'s widget has nothing to keep');
        cards.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

test('a place notice on the lifecycle socket is no widget change: a shown widget card reads no list', async () => {
    const dom = installCardDom();
    const server = serve({
        'GET /api/cards/card_w1': json(200, { card_id: 'card_w1', kind: 'widget', title: 'Clock', fallback_text: '10:00', revision: 1,
            widget: { skill: 'clock', tab_id: 'face' }, submissions_summary: [] }),
        'GET /api/widgets': () => json(200, { ui_tabs: [{ key: 'clock:face', skill: 'clock', tab_id: 'face', revision: '1', generation: 'g1',
            render: { kind: 'module', entry: 'widget.js' } }] }),
    });
    const cards = feed();
    try {
        cards.buildCard(identity('card_w1', 'widget', { card: { card_id: 'card_w1', kind: 'widget', title: 'Clock', revision: 1 }, fallback_text: '10:00' }));
        await flush();
        const listReads = () => server.calls.filter((call) => call === 'GET /api/widgets').length;
        const before = listReads();
        cards.lifecycle({ skill: 'ouroboros', action: 'place_changed', data: { place_id: 'p-velm' } });
        await flush();
        assert.equal(listReads(), before, 'the list is not read');
        cards.lifecycle({ skill: 'clock', action: 'enabled' });
        await flush();
        assert.equal(listReads(), before + 1, 'a skill\'s notice reads it');
    } finally {
        cards.destroy();
        server.restore();
        dom.restore();
    }
});

test('a classic widget frame survives a same-bytes republication; an ESM card follows its publication', async () => {
    const dom = installCardDom();
    let tab = { key: 'clock:face', skill: 'clock', tab_id: 'face', revision: '1', generation: 'g1',
        render: { kind: 'module', entry: 'widget.js' } };
    const server = serve({
        'GET /api/cards/card_p1': json(200, { card_id: 'card_p1', kind: 'widget', title: 'Clock', fallback_text: '10:00', revision: 1,
            widget: { skill: 'clock', tab_id: 'face' }, submissions_summary: [] }),
        'GET /api/widgets': () => json(200, { ui_tabs: [tab] }),
        'GET /api/extensions/clock/module/widget.js': page('// reviewed module'),
        // A classic frame's elements load its routes through the mount's route lease.
        'POST /api/widgets/asset-leases': json(200, { token: 'route-lease', base_url: '/api/widget-resources/route-lease/', expires_in: 120, renew_after: 40 }),
    });
    try {
        const cards = feed();
        const republish = async (change) => {
            tab = { ...tab, ...change };
            cards.lifecycle({ skill: 'clock', action: 'enabled' });  // the shared widget list is read fresh
            await flush();
        };
        cards.lifecycle({ skill: 'clock', action: 'enabled' });
        const bubble = cards.buildCard(identity('card_p1', 'widget', { card: { card_id: 'card_p1', kind: 'widget', title: 'Clock', revision: 1 }, fallback_text: '10:00' }));
        await flush();
        bubble.querySelector('[data-card-open]').click();
        await flush();
        const frame = bubble.querySelector('iframe');
        assert.ok(frame, 'the classic frame runs');
        await republish({ generation: 'g2' });
        assert.equal(bubble.querySelector('iframe'), frame, 'same revision, new publication: the classic frame keeps running');
        await republish({ render: { kind: 'module', entry_type: 'module', entry: 'app/main.js' } });
        const face = bubble.querySelector('.chat-card-face');
        assert.ok(face && !bubble.querySelector('iframe'), 'a changed declaration draws the card again');
        await republish({ generation: 'g3' });
        assert.notEqual(bubble.querySelector('.chat-card-face'), face, 'an ESM card is bound to its publication');
        cards.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

test('a classic frame that ran on over a republication starts next time from the new publication', async () => {
    const dom = installCardDom(), leased = [];
    const tab = { key: 'clock:face', skill: 'clock', tab_id: 'face', revision: '1', generation: 'g1', render: { kind: 'module', entry: 'widget.js' } };
    let tabs = [tab];
    const server = serve({
        'GET /api/cards/card_p2': json(200, { card_id: 'card_p2', kind: 'widget', title: 'Clock', fallback_text: '10:00', revision: 1,
            widget: { skill: 'clock', tab_id: 'face', input: { zone: 'UTC' } }, submissions_summary: [] }),
        'GET /api/widgets': () => json(200, { ui_tabs: tabs }),
        'GET /api/extensions/clock/module/widget.js': page('// reviewed module'),
        'POST /api/widgets/asset-leases': (init) => { leased.push(JSON.parse(init.body).generation);
            return json(200, { token: 'route-lease', base_url: '/api/widget-resources/route-lease/', expires_in: 120, renew_after: 40 }); },
    });
    const cards = feed();
    try {
        cards.lifecycle({ skill: 'clock', action: 'enabled' });  // the shared widget list is read fresh
        const bubble = cards.buildCard(identity('card_p2', 'widget', { card: { card_id: 'card_p2', kind: 'widget', title: 'Clock', revision: 1 }, fallback_text: '10:00' }));
        const press = async (name) => { bubble.querySelector(`[data-card-${name}]`).click(); await flush(); };
        await flush();
        await press('open');
        const frame = bubble.querySelector('iframe');
        tabs = [{ ...tab, generation: 'g2' }];
        cards.lifecycle({ skill: 'clock', action: 'enabled' });
        await flush();
        assert.equal(bubble.querySelector('iframe'), frame, 'it runs on');
        assert.deepEqual(leased, ['g1']);
        await press('close');
        await press('open');
        assert.ok(bubble.querySelector('iframe'));
        assert.deepEqual(leased, ['g1', 'g2']);
    } finally {
        cards.destroy();
        server.restore();
        dom.restore();
    }
});

test('the live card frame and its history row are one row; replay draws it before final handling', async () => {
    const dom = installCardDom();
    const server = serve({ 'GET /api/cards/card_r1': json(200, componentsBody('card_r1')) });
    try {
        const root = document.createElement('div');
        document.body.append(root);
        const media = createChatMedia({
            chatSessionId: 's', durableChatMediaUrl: () => '', formatMsgTime: () => null, senderLabel: () => 'Owner',
            insertMessageNode: (node) => root.append(node), stampNodeTimestamp,
        });
        const handlers = {};
        const seen = new Set();
        const delivery = media.wireDeliveries({
            onWs: (type, fn) => { handlers[type] = fn; }, isMyThread: () => true, syncChatStatus() {},
            seenMessageKeys: seen, rememberMessageKey: (key) => seen.add(key),
            chatMediaMessageKey: () => '', documentMessageKey: () => '', messagesRoot: () => root,
        });
        assert.equal(typeof handlers.card, 'function');
        assert.equal(typeof handlers.card_state, 'function');
        const ts = '2026-10-17T10:00:00Z';
        const address = `row:1@${ts}#123456789abc`;
        const live = identity('card_r1', 'components', { row_address: address, chat_id: 1, ts });
        handlers.card(live);
        assert.equal(root.children.length, 1);
        const [editor] = root.children;
        assert.equal(editor.isConnected, true);
        // A new card is a message the owner has not read: the server counts it (card_delivery.py feeds its room).
        assert.equal(editor.dataset.rowAddress, address);
        assert.equal(messageRow(editor).text, 'Basic 9 · Pro 19', 'a message action reads the card\'s words');
        const row = { msg_type: 'card', system_type: 'card', role: live.role, card: live.card, text: live.fallback_text };
        const replay = (offset, ts, row_address) => delivery.appendDelivery({ ...row, ts, row_address,
            history_id: `chat:${offset}`, history_position: { source: 'chat', offset } });
        assert.equal(replay(7, ts, address), true, 'a card row is a delivery');
        assert.deepEqual(root.children, [editor], 'the same saved publication keeps its editor');
        assert.equal(editor.dataset.historyId, 'chat:7');

        const next = '2026-10-17T10:00:01Z', nextAddress = `row:1@${next}#fedcba987654`;
        replay(8, next, nextAddress);
        replay(9, '2026-10-17T10:00:02Z'); // An unaddressable history row still has its own physical id.
        replay(9, '2026-10-17T10:00:02Z');
        assert.deepEqual(root.children.map(({ dataset }) => [dataset.historyId, dataset.rowAddress]),
            [['chat:7', address], ['chat:8', nextAddress], ['chat:9', undefined]], 'a shared card body does not join distinct rows');
        assert.equal(root.children[0], editor);
        assert.equal(root.querySelectorAll('.chat-card').length, 1);
        assert.equal(delivery.appendDelivery({ msg_type: undefined, text: 'hi' }), false, 'an ordinary row is not');
        await flush();
        media.release(editor);
        handlers.card_state({ card: { card_id: 'card_r1', revision: 1 }, submissions_summary: [] });
        media.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

for (const mode of ['warm', 'synthetic open', 'kept open', 'warm with kept open']) {
    test(`return (${mode}) quietly recovers a missed living-card press`, async () => {
        const dom = installCardDom();
        const suffix = mode.replaceAll(' ', '_');
        const old = `card_return_${suffix}`, gone = `card_return_gone_${suffix}`;
        const card = identity(old, 'components');
        const action = { type: 'action', label: 'Choose Pro', submit: { id: 'pro', once: true } };
        const basic = { ...action, label: 'Choose Basic', submit: { id: 'basic', once: true } };
        const live = { action_id: 'basic', request_id: 'ordinary', label: 'Choose Basic', delivery: 'delivered', at: 't' };
        let summary = [];
        const server = serve({ [`GET /api/cards/${old}`]: () => json(200, componentsBody(old, {
            components: [action, basic], submissions_summary: summary,
        })) });
        const { root, media, emit, ws: s, admission } = liveCards(1);
        try {
            emit('card', { ...card, chat_id: 1 });
            await flush();
            const row = root.children[0], [button, ordinary] = row.querySelectorAll('[data-widget-action]');
            summary = [live];
            emit('card_state', { card: card.card, submissions_summary: summary });
            assert.equal(server.calls.length, 1, 'an ordinary same-revision frame applies without a body GET');
            assert.equal(ordinary.disabled, true);
            assert.equal(button.disabled, false);

            s.pause(admission.admits);
            summary = [live, { action_id: 'pro', request_id: 'missed', label: 'Choose Pro', delivery: 'delivered', at: 'u' }];
            emit('card', { ...identity(gone, 'components'), chat_id: 1 }); // body gone before the first GET
            if (mode.endsWith('kept open')) emit('open', { previouslyConnected: true });
            assert.equal(root.children.length, 1, 'while away, nothing is drawn or requested');
            assert.equal(server.calls.length, 1);
            s.resume();
            const opened = media.replayCards(undefined, () => s.release(mode === 'synthetic open'), { refresh: mode.startsWith('warm') });
            assert.equal(opened, mode !== 'warm');
            await flush();
            assert.equal(row.querySelector('[data-widget-action]'), button);
            assert.equal(button.disabled, true, 'an authoritative same-revision change is recovered without replaying the press');
            assert.equal(root.children[1].querySelector('[data-widget-action]'), null, 'a card gone before its first GET is inert');
            assert.equal(root.children[1].querySelector('.chat-card-status').textContent, 'This card is no longer available.');
            assert.deepEqual(server.calls, [`GET /api/cards/${old}`, `GET /api/cards/${gone}`, `GET /api/cards/${old}`]);
        } finally { media.destroy(); server.restore(); dom.restore(); }
    });
}

test('50 mounted cards: a healthy hide uses the retained frame; Settings recovers a missed press serially', async (t) => {
    const dom = installCardDom();
    const ids = Array.from({ length: 50 }, (_, i) => `card_return_tally_${i}`);
    const action = { type: 'action', label: 'Choose Pro', submit: { id: 'pro', once: true } };
    const pressed = new Map();
    let visit = 0, shown = true, measure = null;
    const capture = () => { const at = visit; return () => shown && visit === at; };
    const { root, media, emit, ws, admission } = liveCards(1, capture);
    const summary = (id) => pressed.get(id) || [];
    const tellPress = (id) => pressed.set(id, [{ action_id: 'pro', request_id: `receipt-${id}`, delivery: 'delivered', at: 't' }]);
    const tally = () => ({ requests: 0, active: 0, peak: 0 });
    const server = serve(Object.fromEntries(ids.map(id => [`GET /api/cards/${id}`, () => {
        const response = json(200, componentsBody(id, { components: [action], submissions_summary: summary(id) }));
        const count = measure;
        if (!count) return response;
        count.requests += 1;
        count.peak = Math.max(count.peak, ++count.active);
        return { ...response, async json() { try { return await response.json(); } finally { count.active -= 1; } } };
    }])));
    const show = (refresh) => { shown = true; media.replayCards(capture(), () => ws.release(), { refresh }); };
    try {
        for (const id of ids) emit('card', identity(id, 'components', { chat_id: 1 }));
        await flush();
        const buttons = root.children.map(row => row.querySelector('[data-widget-action]'));
        assert.equal(buttons.length, 50);
        assert.ok(buttons.every(button => button && !button.disabled));

        const hidden = measure = tally();
        visit += 1; shown = false; ws.hold(admission.admits);
        tellPress(ids[0]);
        emit('card_state', { card: { card_id: ids[0], revision: 1 }, submissions_summary: summary(ids[0]) });
        assert.equal(buttons[0].disabled, false, 'held frame has not painted behind the window');
        show(false);
        await flush();
        assert.equal(buttons[0].disabled, true);
        assert.deepEqual(hidden, { requests: 0, active: 0, peak: 0 });

        const settings = measure = tally();
        visit += 1; shown = false; ws.pause(admission.admits);
        tellPress(ids.at(-1)); // this receipt exists in the body but never reached the socket
        assert.equal(buttons.at(-1).disabled, false);
        ws.resume(); show(true);
        await flush();
        assert.equal(buttons.at(-1).disabled, true);
        assert.deepEqual(settings, { requests: ids.length, active: 0, peak: 1 });
        assert.deepEqual(root.children.map(row => row.querySelector('[data-widget-action]')), buttons);
        t.diagnostic(`50 mounted cards: Hide ${hidden.requests} body GETs, peak ${hidden.peak}; Settings ${settings.requests} body GETs, peak ${settings.peak}`);
    } finally { media.destroy(); server.restore(); dom.restore(); }
});

test('a warm card read supersedes a pending pre-return read and cannot paint after its visit ends', async () => {
    const dom = installCardDom();
    const id = 'card_return_visits', url = `GET /api/cards/${id}`;
    const pending = [];
    const body = (label, revision = 1) => json(200, componentsBody(id, {
        revision, components: [{ type: 'action', label, submit: { id: 'pro' } }],
    }));
    const server = serve({ [url]: () => new Promise((resolve) => pending.push(resolve)) });
    const cards = feed();
    try {
        const row = cards.buildCard(identity(id, 'components'));
        const refresh = (current) => cards.replayCards(current, () => false, { refresh: true });
        refresh();
        await flush();
        assert.deepEqual(server.calls, [url, url], 'a pre-return read in the same turn cannot cover this return');
        pending[1](body('From the return'));
        pending[0](body('From before the return'));
        await flush();
        const button = row.querySelector('[data-widget-action]');
        assert.equal(button.textContent, 'From the return');

        let visiting = true;
        refresh(() => visiting);
        await flush();
        visiting = false;
        pending[2](body('From a visit the owner already left', 2));
        await flush();
        assert.equal(button.textContent, 'From the return');

        visiting = true;
        refresh(() => visiting);
        await flush();
        visiting = false;
        cards.applyCardState({ card: { card_id: id, revision: 3 }, submissions_summary: [] });
        await flush();
        pending[3](body('Abandoned quiet response', 2));
        pending[4](body('Newer live revision', 3));
        await flush();
        assert.equal(button.textContent, 'Newer live revision', 'abandoning a read does not retire newer live evidence');
        assert.equal(row.querySelector('[data-widget-action]'), button);
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('a same-revision frame joins a replayed body without replacing its visit; a newer frame keeps its own visit', async () => {
    const dom = installCardDom(), pending = [];
    const id = 'card_receipt_join_during_return', url = `GET /api/cards/${id}`;
    const server = serve({ [url]: () => new Promise((resolve) => pending.push(resolve)) });
    let visit = 0, shown = true;
    const capture = () => { const at = visit; return () => shown && visit === at; };
    const { root, media, emit, ws, admission } = liveCards(1, capture);
    const leave = () => { shown = false; visit += 1; ws.pause(admission.admits); };
    const show = () => { shown = true; ws.resume(); media.replayCards(capture(), () => ws.release()); };
    const body = (revision) => json(200, componentsBody(id, { revision, title: `Plans ${revision}` }));
    const state = (revision) => emit('card_state', { card: { card_id: id, revision }, submissions_summary: [
        { action_id: 'pro', request_id: 'another-client', delivery: 'delivered', at: 't' },
    ] });
    try {
        leave();
        emit('card', identity(id, 'components', { chat_id: 1 }));
        show();
        const row = root.children[0];
        state(1); // a different client presses the just-replayed card while its GET is out
        assert.equal(pending.length, 1, 'joining the in-flight revision sends no new GET');
        leave();
        pending[0](body(1));
        await flush();
        assert.equal(pending.length, 1, 'the covered room does not ask for a post-signal body');
        assert.equal(row.querySelector('[data-widget-action]'), null, 'the covered room draws no controls');

        show();
        assert.equal(pending.length, 2);
        state(2);
        assert.equal(pending.length, 3, 'a genuinely newer live revision starts its own read');
        leave();
        pending[1](body(1));
        pending[2](body(2));
        await flush();
        assert.equal(row.querySelector('[data-widget-action]'), null, 'neither retired visit paints');
        show();
        assert.equal(pending.length, 4, 'this visit asks once for the newest known revision');
        pending[3](body(2));
        await flush();
        assert.equal(row.querySelector('.chat-card-title').textContent, 'Plans 2');
        assert.ok(row.querySelector('[data-widget-action]'));
        assert.deepEqual(server.calls, [url, url, url, url]);
    } finally { media.destroy(); server.restore(); dom.restore(); }
});

test('a healthy document show recovers only interrupted body and widget reads, even before the previous GET settles', async () => {
    const dom = installCardDom();
    const id = 'card_replay_visit', url = `GET /api/cards/${id}`, widgetUrl = 'GET /api/widgets';
    const steady = 'card_replay_steady', steadyUrl = `GET /api/cards/${steady}`;
    const bodies = [], lists = [];
    const body = json(200, { card_id: id, kind: 'widget', title: 'Clock', fallback_text: '10:00', revision: 1,
        widget: { skill: 'clock', tab_id: 'face' } });
    const activeTab = { skill: 'clock', tab_id: 'face', revision: '1', render: { kind: 'module' } };
    const server = serve({ [steadyUrl]: json(200, componentsBody(steady)),
        [url]: () => new Promise(resolve => bodies.push(resolve)),
        [widgetUrl]: () => new Promise(resolve => lists.push(resolve)) });
    const cards = feed();
    let visit = 0;
    const show = (run = () => {}) => { const at = ++visit; return cards.replayCards(() => visit === at, run, { refresh: false }); };
    try {
        cards.lifecycle({ skill: 'clock', action: 'enabled' }); // invalidate the page-wide widget list cache
        const steadyRow = cards.buildCard(identity(steady, 'components'));
        await flush();
        let row;
        show(() => { row = cards.buildCard(identity(id, 'widget')); });
        visit += 1;
        show();
        assert.deepEqual(server.calls, [steadyUrl, url, url], 'the next show replaces an unfinished read without a sweep or open');
        bodies[0](body);
        await flush();
        assert.equal(lists.length, 0, 'the late body cannot even start the widget catalog read');
        assert.equal(row.querySelector('.chat-card-title').textContent, 'Plans');
        bodies[1](body);
        await flush();
        visit += 1;
        show();
        assert.deepEqual(server.calls, [steadyUrl, url, url, widgetUrl, widgetUrl]);
        lists[0](json(200, { ui_tabs: [] }));
        await flush();
        assert.equal(row.querySelector('[data-card-open]'), null);
        assert.notEqual(row.querySelector('.chat-card-status').textContent, 'This skill is off.', 'the stale catalog never paints');
        lists[1](json(200, { ui_tabs: [activeTab] }));
        await flush();
        assert.ok(row.querySelector('[data-card-open]'));
        assert.equal(steadyRow.querySelector('[data-widget-action]').textContent, 'Choose Pro');
        assert.deepEqual([row.dataset.rowWords, row.dataset.publicationWords], ['10:00', 'Basic 9 · Pro 19'],
            'a recovered visit loads the current widget without rewriting the published words');
        show();
        await flush();
        assert.deepEqual(server.calls, [steadyUrl, url, url, widgetUrl, widgetUrl], 'an uneventful show touches no card or widget endpoint');
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

for (const trigger of ['live lifecycle', 'kept lifecycle', 'kept reconnect']) {
    test(`${trigger}: a stale widget catalog cannot replace a painted tab; healthy show reads again`, async () => {
        const dom = installCardDom();
        const id = `card_catalog_${trigger.replace(' ', '_')}`, url = `GET /api/cards/${id}`, widgetUrl = 'GET /api/widgets';
        const tab = { skill: 'clock', tab_id: 'face', revision: '1', render: { kind: 'module' } };
        const body = json(200, { card_id: id, kind: 'widget', revision: 1, widget: { skill: 'clock', tab_id: 'face' } });
        const pending = [];
        let initial = true;
        const server = serve({ [url]: body, [widgetUrl]: () => initial ? json(200, { ui_tabs: [tab] })
            : new Promise(resolve => pending.push(resolve)) });
        let visit = 0;
        const capture = () => { const at = visit; return () => visit === at; };
        const cards = feed({ visit: capture });
        const change = { skill: 'clock', action: 'disabled' };
        try {
            cards.lifecycle(change);
            const row = cards.buildCard(identity(id, 'widget'));
            await flush();
            const open = row.querySelector('[data-card-open]');
            assert.ok(open);
            initial = false;
            if (trigger === 'live lifecycle') cards.lifecycle(change);
            else cards.replayCards(capture(), () => {
                if (trigger === 'kept lifecycle') cards.lifecycle(change);
                else cards.reconnect();
            });
            await flush();
            assert.equal(pending.length, 1, 'one catalog lookup for the trigger');
            visit += 1;
            if (trigger !== 'live lifecycle') {
                pending[0](json(200, { ui_tabs: [] }));
                await flush();
            }
            assert.equal(row.querySelector('[data-card-open]'), open, 'leaving retains the last mounted tab');
            cards.replayCards(capture(), () => {});
            assert.equal(pending.length, 2);
            pending[1](json(200, { ui_tabs: [{ ...tab, revision: '2' }] }));
            await flush();
            const replacement = row.querySelector('[data-card-open]');
            assert.ok(replacement, 'the current tab still offers Open');
            assert.notEqual(replacement, open, 'the newest tab replaces the old one');
            if (trigger === 'live lifecycle') {
                pending[0](json(200, { ui_tabs: [] }));
                await flush();
                assert.equal(row.querySelector('[data-card-open]'), replacement, 'the old disabled lookup cannot dispose the new tab');
            }
            assert.equal(server.calls.filter(call => call === url).length, trigger === 'kept reconnect' ? 2 : 1,
                'widget recovery does not reread its body; reconnect has its own single quiet sweep');
        } finally { cards.destroy(); server.restore(); dom.restore(); }
    });
}

test('a Project reopened before panel layout recovers both widgets from one current catalog', async () => {
    const dom = installCardDom(), pending = [], widgetUrl = 'GET /api/widgets';
    const chatId = 72, ids = ['card_panel_clock_left', 'card_panel_clock_right'];
    const routes = Object.fromEntries(ids.map(id => [`GET /api/cards/${id}`, json(200, { card_id: id, kind: 'widget',
        title: 'Clock', revision: 1, widget: { skill: 'clock', tab_id: 'face' } })]));
    routes[widgetUrl] = () => new Promise((resolve) => pending.push(resolve));
    const server = serve(routes);
    let visit = 0, laidOut = false;
    const capture = () => { const at = visit; return () => laidOut && visit === at; };
    const { root, media, emit, ws, admission } = liveCards(chatId, capture);
    const leave = () => { laidOut = false; visit += 1; ws.pause(); };
    const show = () => {
        const prior = pending.length;
        ws.resume(); // the resumed open runs now, while the Project still has no offsetParent
        assert.equal(pending.length, prior);
        laidOut = true; // the shell unhides the panel later in the same turn
    };
    const catalog = (face) => json(200, { ui_tabs: [{ skill: 'clock', tab_id: 'face', revision: face,
        render: { kind: 'declarative', components: [{ type: 'callout', text: face }] } }] });
    try {
        emit('extension_lifecycle', { skill: 'clock', action: 'enabled' }); // fresh catalog for this fixture
        ws.hold(admission.admits);
        emit('card', identity(ids[0], 'widget', { chat_id: chatId }));
        laidOut = true;
        media.replayCards(capture(), () => ws.release());
        emit('card', identity(ids[1], 'widget', { chat_id: chatId }));
        await flush();
        assert.equal(pending.length, 1, 'first display shares the catalog');

        leave();
        pending[0](json(503, { error: 'first visit lost its list' }));
        await flush();
        for (const row of root.children) assert.equal(row.querySelector('[data-card-retry]'), null, 'the old visit cannot paint a failure');
        show();
        await flush();
        assert.equal(pending.length, 2, 'the same turn unhide starts one replacement');
        leave();
        show();
        await flush();
        assert.equal(pending.length, 3, 'returning again does not wait on the retired visit');

        pending[1](catalog('Retired clock'));
        await flush();
        for (const row of root.children) assert.equal(row.querySelector('.chat-card-widget'), null);
        pending[2](catalog('Current clock'));
        await flush();
        assert.equal(root.children.length, 2);
        for (const row of root.children) {
            assert.equal(row.querySelector('.chat-card-widget')?.textContent, 'Current clock');
            assert.equal(row.querySelector('.chat-card-status').hidden, true);
        }
        assert.equal(server.calls.filter(call => call === widgetUrl).length, 3);
    } finally { media.destroy(); server.restore(); dom.restore(); }
});

for (const interrupted of [false, true]) test(`covered Main ${interrupted ? 'resumes an interrupted' : 'defers and serializes a'} quiet card sweep`, async () => {
    const dom = installCardDom(), routes = {}, pending = [];
    const ids = ['previous', 'recent', 'latest'].map(name => `card_sweep_${interrupted}_${name}`);
    const urls = ids.map(id => `GET /api/cards/${id}`);
    const action = { type: 'action', label: 'Choose Pro', submit: { id: 'pro', once: true } };
    let initial = true;
    for (const [i, url] of urls.entries()) {
        routes[url] = () => {
            const body = json(200, componentsBody(ids[i], { components: [action], submissions_summary: initial ? []
                : [{ action_id: 'pro', request_id: `receipt-${i}`, delivery: 'delivered', at: 't' }] }));
            return initial ? body : new Promise(resolve => pending.push(() => resolve(body)));
        };
    }
    const server = serve(routes), cards = feed();
    try {
        const buttons = ids.map(id => cards.buildCard(identity(id, 'components')));
        await flush();
        const actionNodes = buttons.map(row => row.querySelector('[data-widget-action]'));
        initial = false;
        let firstVisit = true;
        cards.replayCards(() => firstVisit, () => false, { refresh: true });
        assert.deepEqual(server.calls, urls, 'a covered return releases frames before the card GETs');
        await flush();
        assert.equal(pending.length, 1, 'one GET can start while the newest card is held');
        const skipped = interrupted ? 1 : 0;
        if (interrupted) {
            firstVisit = false;
            pending[0]();
            await flush();
            assert.equal(pending.length, 1, 'suspending the room does not start the tail of the sweep');
            assert.equal(actionNodes.at(-1).disabled, false);
            cards.replayCards(() => true, () => false, { refresh: false });
            await flush();
            assert.deepEqual(server.calls.slice(urls.length), [urls.at(-1), urls.at(-1), urls[1]],
                'a plain show recovers the old GET and starts only the next unfinished sweep read');
            pending[1]();
        }
        for (const [i, url] of [...urls].reverse().entries()) {
            if (interrupted && i === 0) continue;
            await flush();
            assert.equal(pending.length, i + 1 + skipped, 'resolving one GET admits just one more');
            assert.equal(server.calls.at(-1), url);
            pending[i + skipped]();
        }
        await flush();
        assert.deepEqual(server.calls, [...urls, ...(interrupted ? [urls.at(-1)] : []), ...urls.toReversed()]);
        buttons.forEach((row, i) => {
            assert.equal(row.querySelector('[data-widget-action]'), actionNodes[i]);
            assert.equal(actionNodes[i].disabled, true, 'the same-revision press was recovered in place');
        });
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

for (const outcome of ['paints', 'fails']) test(`a card replaced during a return's quiet sweep is read once: its new body ${outcome === 'paints' ? 'paints' : 'failing offers Retry'}`, async () => {
    const dom = installCardDom(), pending = {};
    const ids = ['older', 'newest'].map(name => `card_sweep_replaced_${outcome}_${name}`), urls = ids.map(id => `GET /api/cards/${id}`);
    let returning = false;
    const server = serve(Object.fromEntries(ids.map((id, i) => [urls[i], () => (returning
        ? new Promise(resolve => (pending[urls[i]] ||= []).push(resolve)) : json(200, componentsBody(id)))])));
    const cards = feed();
    try {
        const [older] = ids.map(id => cards.buildCard(identity(id, 'components')));
        await flush();
        returning = true;
        cards.replayCards(() => true, () => false, { refresh: true });
        await flush();
        assert.deepEqual(server.calls, [...urls, urls[1]], 'the sweep reads the newest card first');
        // `show_card replace` of the older card: its card_state starts a revision-2 read in the other slot.
        cards.applyCardState({ card: { card_id: ids[0], revision: 2 }, submissions_summary: [] });
        assert.deepEqual(server.calls, [...urls, urls[1], urls[0]]);
        pending[urls[1]][0](json(200, componentsBody(ids[1])));
        await flush();
        assert.deepEqual(server.calls, [...urls, urls[1], urls[0]], 'the sweep neither sends the replacement read again nor replaces it');
        pending[urls[0]][0](outcome === 'paints'
            ? json(200, componentsBody(ids[0], { revision: 2, title: 'Plans 2', components: [{ type: 'action', label: 'Choose Team', submit: { id: 'team' } }] }))
            : json(503, { error: 'the task store is importing; retry shortly', reason_code: 'migrating' }));
        await flush();
        if (outcome === 'paints') {
            assert.equal(older.querySelector('.chat-card-title').textContent, 'Plans 2');
            assert.equal(older.querySelector('[data-widget-action]').textContent, 'Choose Team');
        } else {
            assert.match(older.querySelector('.chat-card-status').textContent, /^The card could not be loaded\./);
            assert.ok(older.querySelector('[data-card-retry]'), 'the revision-1 body stays, said to be out of date by Retry');
        }
        assert.equal(server.calls.length, urls.length + 2);
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('a pin another window makes while the return re-reads its card outranks the body read before it', async () => {
    const dom = installCardDom(), pending = [];
    const id = 'card_pinned_during_sweep', url = `GET /api/cards/${id}`;
    let returning = false;
    const server = serve({ [url]: () => (returning ? new Promise(resolve => pending.push(resolve)) : json(200, componentsBody(id))) });
    const cards = feed();
    try {
        const row = cards.buildCard(identity(id, 'components'));
        await flush();
        assert.equal(row.querySelector('[data-card-pin]').textContent, 'Keep on Widgets');
        returning = true;
        cards.replayCards(() => true, () => false, { refresh: true });
        await flush();
        assert.equal(pending.length, 1, 'the return re-reads the body quietly');
        cards.lifecycle({ skill: '_cards', action: 'card_pinned', data: { card_id: id } });
        assert.equal(row.querySelector('[data-card-unpin]').textContent, 'Remove');
        pending[0](json(200, componentsBody(id))); // served before the pin: it still says pinned: false
        await flush();
        assert.equal(row.querySelector('[data-card-unpin]')?.textContent, 'Remove', 'the older body does not take the pin back');
        assert.match(row.querySelector('[data-card-actions]').textContent, /Kept on Widgets/);
        assert.deepEqual(server.calls, [url, url], 'no read more');
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('a quiet sweep keeps a painted card on a stalled response body and still recovers the next card', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const dom = installCardDom(), cards = feed();
    const ids = ['card_sweep_timeout_older', 'card_sweep_timeout_newest'], urls = ids.map(id => `GET /api/cards/${id}`);
    const action = { type: 'action', label: 'Choose Pro', submit: { id: 'pro', once: true } };
    const body = (id, submissions_summary = []) => componentsBody(id, { components: [action], submissions_summary });
    let returning = false, stalledSignal, finishStalled;
    const server = serve({
        [urls[0]]: () => json(200, body(ids[0], returning ? [{ action_id: 'pro', request_id: 'missed', delivery: 'delivered' }] : [])),
        [urls[1]]: ({ signal }) => {
            if (!returning) return json(200, body(ids[1]));
            stalledSignal = signal;
            // It returned successful headers; this transport does not even settle its JSON read on abort.
            return { ok: true, status: 200, json: () => new Promise((resolve) => { finishStalled = resolve; }) };
        },
    });
    try {
        const rows = ids.map(id => cards.buildCard(identity(id, 'components')));
        await flush();
        const [older, newest] = rows.map(row => row.querySelector('[data-widget-action]'));
        returning = true;
        cards.replayCards(() => true, () => false, { refresh: true });
        await flush();
        assert.deepEqual(server.calls, [...urls, urls[1]]);
        t.mock.timers.tick(STATE_READ_LIFETIME_MS);
        await flush();
        assert.deepEqual(server.calls, [...urls, urls[1], urls[0]], 'the next card reads after the timeout');
        assert.equal(stalledSignal.aborted, true);
        assert.equal(rows[1].querySelector('[data-widget-action]'), newest);
        assert.equal(newest.disabled, false, 'quiet failure leaves the rendered control untouched');
        assert.equal(older.disabled, true, 'the next card still recovers its missed press');
        finishStalled(body(ids[1], [{ action_id: 'pro', request_id: 'too-late', delivery: 'delivered' }]));
        await flush();
        assert.equal(newest.disabled, false, 'late bytes from the timed-out GET do not paint');
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('history card rows keep the room visit: a body from a visit left paints nothing, and the return reads again at once', async () => {
    const dom = installCardDom();
    const a = 'card_history_visit_plans', b = 'card_history_visit_clock';
    const urls = { a: `GET /api/cards/${a}`, b: `GET /api/cards/${b}`, list: 'GET /api/widgets' };
    const reads = { [urls.a]: [], [urls.b]: [], [urls.list]: [] };
    const server = serve(Object.fromEntries(Object.keys(reads).map((url) => [url, () => new Promise((resolve) => reads[url].push(resolve))])));
    let visit = 0, shown = true;
    const capture = () => { const at = visit; return () => shown && visit === at; };
    const { root, media, emit, ws, delivery } = liveCards(1, capture);
    const plans = (revision, label) => json(200, componentsBody(a, { revision, components: [{ type: 'action', label, submit: { id: label } }] }));
    const labels = (row) => [...row.querySelectorAll('[data-widget-action]')].map((node) => node.textContent);
    try {
        emit('extension_lifecycle', { skill: 'clock', action: 'enabled' }); // a fresh catalog for this fixture
        delivery.appendDelivery(historyRow(a, 'components', 1));
        delivery.appendDelivery(historyRow(b, 'widget', 2));
        const [planRow, clockRow] = root.children;
        assert.deepEqual(server.calls, [urls.a, urls.b]);

        shown = false; visit += 1; ws.pause(); // the Project is left before either body arrives
        emit('card_state', { card: { card_id: a, revision: 2 }, submissions_summary: [] }); // a replacement it never hears
        reads[urls.a][0](plans(1, 'Choose Pro'));
        await flush();
        assert.deepEqual(labels(planRow), [], 'a body that arrives after leaving draws no controls');

        shown = true; ws.resume(); // back, it hears open as after a reconnect
        assert.deepEqual(server.calls, [urls.a, urls.b, urls.a], 'the return asks again at once; the clock waits for a free read');
        reads[urls.a][1](plans(2, 'Choose Team'));
        await flush();
        assert.deepEqual(labels(planRow), ['Choose Team'], 'the replacement paints while the delayed clock is still out');
        assert.deepEqual(server.calls, [urls.a, urls.b, urls.a, urls.b]);
        reads[urls.b][0](clockBody(b)); // the clock body asked before leaving arrives late
        await flush();
        assert.equal(reads[urls.list].length, 0, 'a late body from a visit left starts no widget list');
        reads[urls.b][1](clockBody(b));
        await flush();
        assert.equal(reads[urls.list].length, 1);
        reads[urls.list][0](clockTabs('Ten'));
        await flush();
        assert.equal(clockRow.querySelector('.chat-card-widget')?.textContent, 'Ten');
        assert.deepEqual(labels(planRow), ['Choose Team']);
        assert.deepEqual(server.calls, [urls.a, urls.b, urls.a, urls.b, urls.list], 'the quiet sweep rereads nothing the return read');
    } finally { media.destroy(); server.restore(); dom.restore(); }
});

test('history cards that land behind a hidden window paint at the next show, their bodies read again', async () => {
    const dom = installCardDom();
    const a = 'card_history_hidden_plans', b = 'card_history_hidden_clock';
    const urls = [`GET /api/cards/${a}`, `GET /api/cards/${b}`, 'GET /api/widgets'];
    const server = serve({ [urls[0]]: json(200, componentsBody(a)), [urls[1]]: clockBody(b), [urls[2]]: clockTabs('Ten') });
    // As chat.js: a capture holds the window's hide count, so one taken while hidden holds again once the window shows.
    let hide = 0, shown = true;
    const capture = () => { const at = hide; return () => shown && hide === at; };
    const { root, media, emit, ws, admission, delivery } = liveCards(1, capture);
    try {
        emit('extension_lifecycle', { skill: 'clock', action: 'enabled' });
        hide += 1; shown = false; ws.hold(admission.admits);
        delivery.appendDelivery(historyRow(a, 'components', 1)); // a history read already under way lands
        delivery.appendDelivery(historyRow(b, 'widget', 2));
        await flush();
        const [planRow, clockRow] = root.children;
        assert.equal(planRow.querySelector('[data-widget-action]'), null, 'nothing paints behind the window');
        assert.equal(planRow.querySelector('.chat-card-fallback').textContent, 'Basic 9 · Pro 19', 'its words show meanwhile');
        assert.deepEqual(server.calls, urls.slice(0, 2));

        shown = true;
        media.replayCards(capture(), () => ws.release());
        await flush();
        assert.equal(planRow.querySelector('[data-widget-action]')?.textContent, 'Choose Pro');
        assert.equal(clockRow.querySelector('.chat-card-widget')?.textContent, 'Ten');
        assert.deepEqual(server.calls, [...urls.slice(0, 2), ...urls], 'each body is read again once, then the list');
    } finally { media.destroy(); server.restore(); dom.restore(); }
});

// chat.js's own captureCardVisit over a room whose socket, window and first open the test moves.
const chatSource = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8').replace(/\r\n/g, '\n');
function chatCardVisit(room) {
    const source = chatSource.match(/^ {4}function captureCardVisit\(\) \{[\s\S]*?\n {4}\}/m)?.[0];
    assert.ok(source, 'chat.js captureCardVisit');
    return new Function('room', `let visit = 0, cardHide = 0;
        const ws = room.ws, foreignProfile = () => false, unopened = () => !room.opened, wsUp = () => room.opened,
            canRefreshRoom = () => room.shown;
        room.hide = () => { cardHide += 1; room.shown = false; };
        ${source}
        return captureCardVisit;`)(room);
}

for (const opened of [false, true]) test(`chat.js card visit: ${opened ? 'after' : 'before'} the first open, a history card that lands behind a hidden window paints only at the show`, async () => {
    const dom = installCardDom();
    const [seen, hidden] = ['seen', 'hidden'].map(name => `card_chat_visit_${opened}_${name}`), url = (id) => `GET /api/cards/${id}`;
    const server = serve({ [url(seen)]: json(200, componentsBody(seen)), [url(hidden)]: json(200, componentsBody(hidden)) });
    const room = { ws: { ws: {} }, opened, shown: true };
    const capture = chatCardVisit(room);
    const { root, media, delivery } = liveCards(1, capture);
    try {
        delivery.appendDelivery(historyRow(seen, 'components', 1));
        await flush();
        assert.equal(root.children[0].querySelector('[data-widget-action]')?.textContent, 'Choose Pro', 'a shown room paints as history lands');
        room.hide();
        delivery.appendDelivery(historyRow(hidden, 'components', 2)); // an early history read lands behind the window
        await flush();
        assert.equal(root.children[1].querySelector('[data-widget-action]'), null, 'nothing paints behind the window');
        room.shown = true;
        media.replayCards(capture(), () => false);
        await flush();
        assert.equal(root.children[1].querySelector('[data-widget-action]')?.textContent, 'Choose Pro');
        assert.deepEqual(server.calls, [url(seen), url(hidden), url(hidden)], 'the show reads the parked body again');
    } finally { media.destroy(); server.restore(); dom.restore(); }
});

test('a body parked while its room could not paint is read again by the next frame for its card, never joined', async () => {
    const dom = installCardDom();
    const id = 'card_parked_then_framed', url = `GET /api/cards/${id}`;
    let pressed = false;
    const server = serve({ [url]: () => json(200, componentsBody(id, { components: [{ type: 'action', label: 'Choose Pro', submit: { id: 'pro', once: true } }],
        submissions_summary: pressed ? [{ action_id: 'pro', request_id: 'other-client', delivery: 'delivered', at: 't' }] : [] })) });
    let laidOut = false;
    const cards = feed({ visit: () => () => laidOut });
    try {
        const row = cards.buildCard(identity(id, 'components'));
        await flush();
        assert.equal(row.querySelector('[data-widget-action]'), null, 'a room not laid out yet paints no body');
        laidOut = true; // the panel shows; no show or open follows
        pressed = true;
        cards.applyCardState({ card: { card_id: id, revision: 1 }, submissions_summary: [] }); // another client's press
        await flush();
        assert.equal(row.querySelector('[data-widget-action]')?.disabled, true, 'the press is read with the body, not lost');
        assert.deepEqual(server.calls, [url, url]);
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('50 history cards across a return: a room sends at most MAX_CARD_READS bodies at once, the newest first, each once', async (t) => {
    const dom = installCardDom();
    const ids = Array.from({ length: 50 }, (_, i) => `card_history_bound_${i}`), url = (id) => `GET /api/cards/${id}`;
    const pending = [];
    let active = 0, peak = 0;
    const server = serve(Object.fromEntries(ids.map((id) => [url(id), () => {
        peak = Math.max(peak, ++active);
        return new Promise((resolve) => pending.push(() => { active -= 1; resolve(json(200, componentsBody(id))); }));
    }])));
    let visit = 0, shown = true;
    const capture = () => { const at = visit; return () => shown && visit === at; };
    const { root, media, ws, delivery } = liveCards(1, capture);
    try {
        ids.forEach((id, i) => delivery.appendDelivery(historyRow(id, 'components', i + 1)));
        assert.deepEqual(server.calls, ids.slice(0, MAX_CARD_READS).map(url), 'the rest wait, each showing its words');
        assert.equal(root.children.length, ids.length);
        assert.equal(root.children.at(-1).querySelector('.chat-card-fallback').textContent, 'Basic 9 · Pro 19');

        shown = false; visit += 1; ws.pause();
        shown = true; ws.resume();
        assert.equal(server.calls.length, MAX_CARD_READS, 'the two bodies already out still hold their reads');
        while (pending.length) { pending.shift()(); await flush(); }
        assert.equal(peak, MAX_CARD_READS);
        assert.deepEqual(server.calls, [...ids.slice(0, MAX_CARD_READS), ...ids.toReversed()].map(url),
            'after the return the newest card goes first, and a body never sent goes once');
        assert.ok(root.children.every((row) => row.querySelector('[data-widget-action]')?.textContent === 'Choose Pro'));
        t.diagnostic(`50 history cards across a return: ${server.calls.length} body GETs, peak ${peak} in flight`);
    } finally { media.destroy(); server.restore(); dom.restore(); }
});

test('50 history cards left before their first bodies land: a room away sends no body, back it reads each once', async (t) => {
    const dom = installCardDom();
    const ids = Array.from({ length: 50 }, (_, i) => `card_history_away_${i}`), url = (id) => `GET /api/cards/${id}`;
    const pending = [];
    let active = 0, peak = 0;
    const server = serve(Object.fromEntries(ids.map((id) => [url(id), () => {
        peak = Math.max(peak, ++active);
        return new Promise((resolve) => pending.push(() => { active -= 1; resolve(json(200, componentsBody(id))); }));
    }])));
    let visit = 0, shown = true;
    const capture = () => { const at = visit; return () => shown && visit === at; };
    const { root, media, ws, delivery } = liveCards(1, capture);
    try {
        ids.forEach((id, i) => delivery.appendDelivery(historyRow(id, 'components', i + 1)));
        assert.deepEqual(server.calls, ids.slice(0, MAX_CARD_READS).map(url));
        shown = false; visit += 1; ws.pause();
        while (pending.length) { pending.shift()(); await flush(); }
        assert.deepEqual(server.calls, ids.slice(0, MAX_CARD_READS).map(url), 'a room away sends nothing more');
        assert.ok(root.children.every((row) => row.querySelector('[data-widget-action]') === null));
        shown = true; ws.resume();
        while (pending.length) { pending.shift()(); await flush(); }
        assert.equal(peak, MAX_CARD_READS);
        assert.deepEqual(server.calls, [...ids.slice(0, 2), ...ids.slice(0, 2), ...ids.slice(2).toReversed()].map(url),
            'back, the two that landed away are read again and every other body once, the newest first');
        assert.ok(root.children.every((row) => row.querySelector('[data-widget-action]')?.textContent === 'Choose Pro'));
        t.diagnostic(`50 history cards left early: ${server.calls.length} body GETs, peak ${peak} in flight`);
    } finally { media.destroy(); server.restore(); dom.restore(); }
});

function queuedBodies(ids) {
    const pending = [], url = (id) => `GET /api/cards/${id}`;
    const server = serve({ 'GET /api/widgets': clockTabs('Ten'), ...Object.fromEntries(ids.map((id) => [url(id), () => new Promise((resolve) =>
        pending.push(() => resolve(id.endsWith('clock') ? clockBody(id) : json(200, componentsBody(id)))))])) });
    const bodyCalls = () => server.calls.filter((call) => call.startsWith('GET /api/cards/'));
    const settle = async () => { while (pending.length) { pending.shift()(); await flush(); } };
    return { pending, url, server, bodyCalls, settle };
}

test('a card row released before its body was sent never reads it; drawn again, it reads its own', async () => {
    const dom = installCardDom(), ids = [0, 1, 2, 3].map(i => `card_released_${i}`).concat('card_released_clock');
    const { pending, url, server, bodyCalls, settle } = queuedBodies(ids), cards = feed();
    try {
        cards.lifecycle({ skill: 'clock', action: 'enabled' }); // a fresh catalog for this fixture
        const rows = ids.map((id) => cards.buildCard(identity(id, id.endsWith('clock') ? 'widget' : 'components')));
        assert.deepEqual(bodyCalls(), ids.slice(0, 2).map(url));
        cards.release(rows[4]); // the newest row leaves the feed, its body unsent
        pending.shift()();
        await flush();
        assert.deepEqual(bodyCalls(), [ids[0], ids[1], ids[3]].map(url), 'the free read goes to a row still in the feed');
        rows[4] = cards.buildCard(identity(ids[4], 'widget')); // drawn again, as a re-rendered history page
        await settle();
        assert.deepEqual(bodyCalls(), [ids[0], ids[1], ids[3], ids[4], ids[2]].map(url));
        assert.equal(rows[4].querySelector('.chat-card-widget')?.textContent, 'Ten');
        assert.ok(rows.every((row) => !row.querySelector('[data-card-retry]')), 'no row joined a read that ended with its row');
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('a destroyed room sends none of the card bodies it had queued', async () => {
    const dom = installCardDom(), ids = [0, 1, 2].map(i => `card_destroyed_${i}`);
    const { url, server, bodyCalls, settle } = queuedBodies(ids), cards = feed();
    try {
        ids.forEach((id) => cards.buildCard(identity(id, 'components')));
        assert.deepEqual(bodyCalls(), ids.slice(0, 2).map(url));
        cards.destroy();
        await settle();
        assert.deepEqual(bodyCalls(), ids.slice(0, 2).map(url));
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('a body another room holds unsent is not joined: a Project over covered Main reads the card itself', async () => {
    const dom = installCardDom(), ids = [0, 1, 2].map(i => `card_cross_room_${i}`);
    const { url, server, bodyCalls, settle } = queuedBodies(ids);
    let mainShown = true;
    const main = feed({ visit: () => () => mainShown }), project = feed({ visit: () => () => true });
    try {
        const mainRows = ids.map((id) => main.buildCard(identity(id, 'components')));
        assert.deepEqual(bodyCalls(), ids.slice(0, 2).map(url), 'the third card waits for a free read in Main');
        mainShown = false; // the task moves into a Project, which covers Main
        const projectRow = project.buildCard(identity(ids[2], 'components')); // its history brings the same card
        await settle();
        assert.equal(projectRow.querySelector('[data-widget-action]')?.textContent, 'Choose Pro', 'the Project draws the card');
        assert.equal(mainRows[2].querySelector('[data-widget-action]'), null, 'covered Main paints nothing');
        assert.deepEqual(bodyCalls(), ids.map(url), 'the Project read the card itself, and Main\'s turn took that read');
        mainShown = true;
        main.replayCards(() => mainShown, () => false);
        await settle();
        assert.ok(mainRows.every((row) => row.querySelector('[data-widget-action]')?.textContent === 'Choose Pro'));
        assert.deepEqual(bodyCalls(), [...ids, ...ids.slice(0, 2)].map(url),
            'back, Main reads again the two that landed away and takes the third from the body that arrived');
    } finally { main.destroy(); project.destroy(); server.restore(); dom.restore(); }
});

test('a body on its way is every room\'s and Share\'s, and a queued read takes one sent since: each card is read once', async () => {
    for (const busy of [false, true]) { // busy: the Project's own two reads are out, so it queues the card Main queued
        const dom = installCardDom(), [x, y, z, p, q] = ['x', 'y', 'z', 'p', 'q'].map((n) => `card_wire_${busy}_${n}`);
        const { url, server, bodyCalls, settle } = queuedBodies([x, y, z, p, q]), main = feed(), project = feed();
        try {
            const rows = [x, y, z].map((id) => main.buildCard(identity(id, 'components'))); // z waits in Main
            rows.push(...(busy ? [p, q, x, z] : [x, z]).map((id) => project.buildCard(identity(id, 'components'))));
            const shared = readCardBody(x, 1); // Share of the card whose read Main sent
            await settle();
            assert.deepEqual(bodyCalls(), (busy ? [x, y, p, q, z] : [x, y, z]).map(url));
            assert.ok(rows.every((row) => row.querySelector('[data-widget-action]')?.textContent === 'Choose Pro'));
            assert.equal((await shared).card_id, x);
        } finally { main.destroy(); project.destroy(); server.restore(); dom.restore(); }
    }
});

// Cards with a once control whose GETs answer when the test lets them. `press(id)` is another device's press: a GET
// sent from then on answers with it, and the frame it returns is the receipt the rooms hear.
function pressedLater(ids) {
    const pending = [], url = (id) => `GET /api/cards/${id}`;
    const summary = [{ action_id: 'pro', label: 'Choose Pro', at: 't', request_id: 'another-device', delivery: 'delivered' }];
    let pressed = false;
    const server = serve(Object.fromEntries(ids.map((id) => [url(id), () => {
        const body = componentsBody(id, { components: [{ type: 'action', label: 'Choose Pro', submit: { id: 'pro', once: true } }],
            submissions_summary: pressed ? summary : [] });
        return new Promise((resolve) => pending.push(() => resolve(json(200, body))));
    }])));
    const press = (id) => { pressed = true; return { type: 'card_state', card: { card_id: id, revision: 1 }, submissions_summary: summary }; };
    const bodyCalls = () => server.calls.filter((call) => call.startsWith('GET /api/cards/'));
    const used = (row) => row.querySelector('[data-widget-action]')?.disabled === true;
    return { pending, url, server, bodyCalls, press, used };
}

test('a same-revision receipt outranks a body sent before it: a queued card joins only a read sent after the press', async () => {
    // Share reads the queued card before a press on another device (its GET then answers the old snapshot), or after it.
    for (const order of ['share, press', 'press, share', 'press']) {
        const dom = installCardDom(), [a, b, c] = ['a', 'b', 'c'].map((n) => `card_receipt_${order.replace(/\W+/g, '_')}_${n}`);
        const { pending, url, server, bodyCalls, press, used } = pressedLater([a, b, c]);
        const cards = feed();
        try {
            const rows = [a, b, c].map((id) => cards.buildCard(identity(id, 'components')));
            assert.deepEqual(bodyCalls(), [a, b].map(url), 'two reads are out, the third card waits');
            let shared = null;
            for (const step of order.split(', ')) {
                if (step === 'share') shared = readCardBody(c, 1);
                else cards.applyCardState(press(c));
            }
            while (pending.length) { pending.shift()(); await flush(); }
            const expected = order === 'share, press' ? [a, b, c, c] : [a, b, c];
            assert.deepEqual(bodyCalls(), expected.map(url),
                order === 'share, press' ? 'one more read, sent after the press' : 'a read sent after the press is read once');
            assert.equal(used(rows[2]), true, 'the used once control shows as used');
            if (shared) assert.equal((await shared).card_id, c);
        } finally { cards.destroy(); server.restore(); dom.restore(); }
    }
});

test('a room whose own read was out at a receipt takes the read Share sent after it, whichever answer lands first', async () => {
    for (const landing of ['own first', 'Share first']) {
        const dom = installCardDom(), id = `card_receipt_share_${landing.replace(' ', '_')}`;
        const { pending, url, server, bodyCalls, press, used } = pressedLater([id]);
        const cards = feed();
        try {
            const row = cards.buildCard(identity(id, 'components'));
            cards.applyCardState(press(id)); // another device presses while the room's GET is out
            assert.deepEqual(bodyCalls(), [url(id)], 'the room sends nothing new while its own read is out');
            const shared = readCardBody(id, 1); // Share, after the receipt
            assert.deepEqual(bodyCalls(), [url(id), url(id)], 'Share does not take the room\'s read, sent before the receipt');
            const [own, share] = pending.splice(0);
            for (const land of landing === 'own first' ? [own, share] : [share, own]) { land(); await flush(); }
            assert.deepEqual(bodyCalls(), [url(id), url(id)], 'Share\'s read, sent after the receipt, serves the room too');
            assert.equal(used(row), true, 'the used once control shows as used');
            assert.equal((await shared).submissions_summary.length, 1);
        } finally { cards.destroy(); server.restore(); dom.restore(); }
    }
});

test('a pin heard while a room\'s first read was out outranks the read Share sent before it, which the room then takes', async () => {
    const dom = installCardDom(), id = 'card_pin_over_share_read';
    const { pending, url, server, bodyCalls, press, used } = pressedLater([id]);
    const cards = feed();
    try {
        const row = cards.buildCard(identity(id, 'components')); // its first GET is slow
        cards.applyCardState(press(id)); // another device presses while that GET is out
        const shared = readCardBody(id, 1); // Share, after the receipt
        pending[1](); // Share's read answers with the press and pinned: false
        assert.equal((await shared).pinned, false);
        cards.lifecycle({ skill: '_cards', action: 'card_pinned', data: { card_id: id } }); // another window keeps it
        pending[0](); // the first GET lands, older than the receipt: the room takes Share's read instead
        await flush();
        assert.deepEqual(bodyCalls(), [url(id), url(id)], 'Share\'s read, sent after the receipt, serves the room');
        assert.equal(used(row), true);
        assert.equal(row.querySelector('[data-card-unpin]')?.textContent, 'Remove', 'the pin heard meanwhile outranks Share\'s body');
        assert.match(row.querySelector('[data-card-actions]').textContent, /Kept on Widgets/);
        const later = readCardBody(id, 1); // a later reader: another room's row for the card, or Share again
        assert.deepEqual(bodyCalls(), [url(id), url(id), url(id)], 'the body the pin outranked no longer serves');
        pending[2]();
        await later;
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('a read sent after a pin notice takes the current pin state from the host', async () => {
    const dom = installCardDom(), id = 'card_new_read_after_pin', url = `GET /api/cards/${id}`, pending = [];
    let pinned = false;
    const server = serve({ [url]: () => {
        const body = componentsBody(id, { pinned });
        return new Promise((resolve) => pending.push(() => resolve(json(200, body))));
    } });
    const cards = feed();
    try {
        const row = cards.buildCard(identity(id, 'components'));
        cards.applyCardState({ card: { card_id: id, revision: 1 }, submissions_summary: [] });
        pinned = true;
        cards.lifecycle({ skill: '_cards', action: 'card_pinned', data: { card_id: id } });
        pinned = false; // the next GET sees another window's Remove before its notification arrives
        pending.shift()(); // the original GET is older than the card_state receipt
        await flush();
        assert.deepEqual(server.calls, [url, url]);
        pending.shift()();
        await flush();
        assert.equal(row.querySelector('[data-card-pin]')?.textContent, 'Keep on Widgets');
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

// Another window's Keep and Remove. The host saves the change before it tells the page, so a GET answers what `host`
// says when it is sent; it lands when the test lets it.
function pinnedElsewhere(...ids) {
    const host = { pinned: false, revision: 1 }, pending = [], url = (id) => `GET /api/cards/${id}`;
    const server = serve(Object.fromEntries(ids.map((id) => [url(id), () => {
        const body = componentsBody(id, { ...host, title: `Plans ${host.revision}` });
        return new Promise((resolve) => pending.push(() => resolve(json(200, body))));
    }])));
    const land = async () => { pending.shift()(); await flush(); };
    const settle = async () => { while (pending.length) await land(); };
    return { host, url, server, land, settle, close: async () => { await settle(); server.restore(); } };
}
const pinNotice = (id, pinned) => ({ type: 'extension_lifecycle', skill: '_cards', action: pinned ? 'card_pinned' : 'card_unpinned', data: { card_id: id } });
const replacement = (id) => ({ type: 'card_state', card: { card_id: id, revision: 2 }, submissions_summary: [] }); // show_card replace
const pinShown = (row) => (row.querySelector('[data-card-unpin]') ? true : row.querySelector('[data-card-pin]') ? false : null);

for (const [kept, lost, pinned] of [['pin', 'removal', true], ['removal', 'pin', false]]) for (const live of [false, true]) {
    test(`back from Settings, a replayed ${kept} whose ${lost} was lost ${live ? 'yields to the host, and a live one still outranks the read' : 'does not outrank the read the return sent after it'}`, async () => {
        const dom = installCardDom(), id = `card_replayed_${kept}_${live}`, { host, url, server, land, close } = pinnedElsewhere(id);
        const { root, media, emit, ws, admission } = liveCards(1);
        const save = (value) => { host.pinned = value; emit('extension_lifecycle', pinNotice(id, value)); };
        try {
            host.pinned = !pinned;
            emit('card', identity(id, 'components', { chat_id: 1 }));
            await land();
            const row = root.children[0];
            assert.equal(pinShown(row), !pinned);

            ws.pause(admission.admits);
            host.revision = 2;
            emit('card_state', replacement(id));
            save(pinned);
            for (let i = 0; i < 498; i += 1) emit('extension_lifecycle', pinNotice(`${id}_${i}`, true)); // 500 frames: the hold is full
            save(!pinned);
            ws.resume();
            assert.equal(media.replayCards(undefined, () => ws.release(), { refresh: true }), true, 'the lost frame owes the return an open');
            assert.equal(pinShown(row), pinned, 'the replayed notice corrects the drawn copy meanwhile');
            if (live) save(pinned); // heard as it comes, after that read was sent
            await flush();
            await land();
            assert.equal(row.querySelector('.chat-card-title').textContent, 'Plans 2');
            assert.equal(pinShown(row), host.pinned);
            assert.deepEqual(server.calls, [url(id), url(id)], 'the return reads the card once');
        } finally { media.destroy(); await close(); dom.restore(); }
    });
}

test('a docked Project back from the same hidden window replays the same pin: it does not outrank the read Main\'s return has just sent', async () => {
    const dom = installCardDom(), id = 'card_replayed_pin_docked', { host, url, server, land, close } = pinnedElsewhere(id);
    const main = liveCards(1), project = liveCards(2), rooms = [main, project];
    const hear = (event, msg) => { for (const room of rooms) room.emit(event, msg); };
    try {
        host.pinned = true;
        main.emit('card', identity(id, 'components', { chat_id: 1 })); // only Main shows the card
        await land();
        for (const { ws, admission } of rooms) ws.hold(admission.admits);
        host.revision = 2;
        hear('card_state', replacement(id));
        hear('extension_lifecycle', pinNotice(id, true)); // the echo of Main's own Keep: nothing drawn changes
        for (let i = 0; i < 499; i += 1) hear('extension_lifecycle', pinNotice(`${id}_${i}`, true));
        host.pinned = false;
        hear('extension_lifecycle', pinNotice(id, false)); // lost to both full holds
        for (const { media, ws } of rooms) assert.equal(media.replayCards(undefined, () => ws.release()), true);
        await flush();
        await land();
        assert.equal(pinShown(main.root.children[0]), false);
        assert.deepEqual(server.calls, [url(id), url(id)]);
    } finally { for (const { media } of rooms) media.destroy(); await close(); dom.restore(); }
});

test('a pin covered Main replays does not mark the read a Project sent after hearing its removal; a later live pin reaches both', async () => {
    const dom = installCardDom(), id = 'card_replayed_pin_project', { host, url, server, land, close } = pinnedElsewhere(id);
    let mainShown = true;
    const main = feed({ visit: () => () => mainShown }), project = feed();
    try {
        const rows = [main, project].map((cards) => cards.buildCard(identity(id, 'components')));
        await land(); // one read serves both rooms
        mainShown = false; // the Project covers Main, whose hold takes the pin and is then full
        const pin = pinNotice(id, true);
        project.lifecycle(pin);
        project.lifecycle(pinNotice(id, false));
        host.revision = 2;
        project.applyCardState(replacement(id));
        mainShown = true;
        main.replayCards(() => mainShown, () => { main.lifecycle(pin); main.reconnect(); }, { refresh: true });
        await flush();
        await land(); // the Project's read
        assert.equal(pinShown(rows[1]), false, 'the Project draws what the host answered');
        const again = pinNotice(id, true);
        for (const cards of [main, project]) cards.lifecycle(again); // one live frame, while Main's quiet check is out
        await land();
        assert.deepEqual(rows.map(pinShown), [true, true]);
        assert.deepEqual(server.calls, [url(id), url(id), url(id)], 'Main\'s one quiet check, no read more');
    } finally { main.destroy(); project.destroy(); await close(); dom.restore(); }
});

// Nothing here tells whether a body asked before the return came before the pin it replays, or after.
for (const before of ['out', 'out, the room not laid out yet', 'queued, the room not laid out yet', 'read by Share']) {
    test(`a body asked before the return is never drawn without the pin the return replays: ${before}`, async () => {
        const dom = installCardDom(), id = `card_replayed_pin_${before.replace(/\W+/g, '_')}`, others = [1, 2].map((n) => `${id}_${n}`);
        const { host, url, server, settle, close } = pinnedElsewhere(id, ...others);
        let laidOut = !before.endsWith('yet'), row = null;
        const cards = feed({ visit: () => () => laidOut });
        try {
            if (before.startsWith('queued')) for (const other of others) cards.buildCard(identity(other, 'components'));
            if (before === 'read by Share') { readCardBody(id, 1); await settle(); }
            else row = cards.buildCard(identity(id, 'components'));
            host.pinned = true;
            cards.replayCards(() => laidOut, () => cards.lifecycle(pinNotice(id, true)));
            await flush();
            laidOut = true;
            row ||= cards.buildCard(identity(id, 'components'));
            await settle();
            assert.equal(pinShown(row), true);
            assert.ok(server.calls.filter((call) => call === url(id)).length <= 2, 'at most one read more');
        } finally { cards.destroy(); await close(); dom.restore(); }
    });
}

test('two rooms that shared a read sent before a receipt take one read sent after it', async () => {
    const dom = installCardDom(), id = 'card_receipt_two_rooms';
    const { pending, url, server, bodyCalls, press, used } = pressedLater([id]);
    const main = feed(), project = feed();
    try {
        const rows = [main, project].map((cards) => cards.buildCard(identity(id, 'components')));
        assert.deepEqual(bodyCalls(), [url(id)], 'the Project joins Main\'s read');
        const receipt = press(id);
        for (const cards of [main, project]) cards.applyCardState(receipt); // one frame, heard by both rooms
        pending.shift()();
        await flush();
        assert.deepEqual(bodyCalls(), [url(id), url(id)], 'one read after the receipt serves both rooms');
        pending.shift()();
        await flush();
        assert.ok(rows.every(used), 'both rooms show the used once control');
    } finally { main.destroy(); project.destroy(); server.restore(); dom.restore(); }
});

test('a receipt a room away hears on its return counts once: the read another room sent after it serves', async () => {
    const dom = installCardDom(), id = 'card_receipt_heard_late';
    const { pending, url, server, bodyCalls, press, used } = pressedLater([id]);
    let mainShown = true;
    const main = feed({ visit: () => () => mainShown }), project = feed();
    try {
        const rows = [main, project].map((cards) => cards.buildCard(identity(id, 'components')));
        mainShown = false; // Main goes away; its socket keeps the frame for its return
        const receipt = press(id);
        project.applyCardState(receipt);
        pending.shift()();
        await flush();
        assert.deepEqual(bodyCalls(), [url(id), url(id)], 'the Project reads again after the receipt');
        mainShown = true;
        // Back, Main hears the kept frame, and its return checks its cards quietly (chat.js: `refresh: isMain && back`).
        main.replayCards(() => mainShown, () => main.applyCardState(receipt), { refresh: true });
        assert.deepEqual(bodyCalls(), [url(id), url(id)], 'Main takes the Project\'s read, sent after the same receipt');
        pending.shift()();
        await flush();
        assert.ok(rows.every(used), 'both rooms show the used once control');
        assert.deepEqual(bodyCalls(), [url(id), url(id), url(id)], 'Main\'s quiet check follows the read it took, never replaces it');
        pending.shift()(); // finish the quiet GET too, without leaving its request timer running
        await flush();
    } finally { main.destroy(); project.destroy(); server.restore(); dom.restore(); }
});

test('Main back takes the Project\'s read of a replaced card: its quiet check follows that read, and failing keeps it', async () => {
    const dom = installCardDom(), pending = [], id = 'card_return_follows_joined_read', url = `GET /api/cards/${id}`;
    const server = serve({ [url]: () => new Promise((resolve) => pending.push(resolve)) });
    const team = componentsBody(id, { revision: 2, title: 'Plans 2', components: [{ type: 'action', label: 'Choose Team', submit: { id: 'team' } }] });
    const label = (row) => row.querySelector('[data-widget-action]')?.textContent;
    let mainShown = true;
    const main = feed({ visit: () => () => mainShown }), project = feed();
    try {
        const rows = [main, project].map((cards) => cards.buildCard(identity(id, 'components')));
        pending.shift()(json(200, componentsBody(id))); // one read serves both rooms
        await flush();
        assert.deepEqual(rows.map(label), ['Choose Pro', 'Choose Pro']);
        mainShown = false; // Main goes away; its socket keeps the frame for its return
        const replaced = { type: 'card_state', card: { card_id: id, revision: 2 }, submissions_summary: [] }; // show_card replace
        project.applyCardState(replaced);
        mainShown = true;
        main.replayCards(() => mainShown, () => main.applyCardState(replaced), { refresh: true });
        await flush();
        pending.shift()(json(200, team)); // the Project's read of the replacement, which Main took on its return
        await flush();
        assert.deepEqual(rows.map(label), ['Choose Team', 'Choose Team'], 'both rooms draw the replacement from that read');
        while (pending.length) pending.shift()(json(503, { error: 'the task store is importing; retry shortly', reason_code: 'migrating' }));
        await flush();
        assert.equal(label(rows[0]), 'Choose Team', 'Main\'s failed quiet check keeps the replacement');
        assert.equal(rows[0].querySelector('[data-card-retry]'), null);
        assert.deepEqual(server.calls, [url, url, url], 'the quiet check is read once, after the read Main took');
    } finally { main.destroy(); project.destroy(); server.restore(); dom.restore(); }
});

test('a drawn card whose quiet read was out at a receipt reads again for real, never from the frame\'s copy', async () => {
    const dom = installCardDom(), id = 'card_receipt_over_quiet_read';
    const { pending, url, server, bodyCalls, press, used } = pressedLater([id]);
    const cards = feed();
    try {
        const row = cards.buildCard(identity(id, 'components'));
        pending.shift()();
        await flush();
        cards.reconnect(); // the socket opened again: a quiet check goes out
        await flush();
        assert.deepEqual(bodyCalls(), [url(id), url(id)]);
        cards.applyCardState(press(id));
        assert.equal(used(row), true, 'the press shows in place at once');
        pending.shift()(); // the quiet check answers from before the press
        await flush();
        assert.deepEqual(bodyCalls(), [url(id), url(id), url(id)], 'the room asks again after the receipt');
        assert.equal(used(row), true, 'the older answer is never drawn');
        pending.shift()();
        await flush();
        assert.equal(used(row), true);
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

for (const notify of [false, true]) test(`a queued check takes the pin at dispatch after a receipt (${notify ? 'earlier pin notice' : 'missed pin'})`, async () => {
    const dom = installCardDom(), [x, p, q] = ['x', 'p', 'q'].map((n) => `card_queued_check_${n}`);
    const url = (id) => `GET /api/cards/${id}`, pending = [];
    const once = { type: 'action', label: 'Choose Pro', submit: { id: 'pro', once: true } };
    const summary = [{ action_id: 'pro', label: 'Choose Pro', at: 't', request_id: 'another-device', delivery: 'delivered' }];
    let pinned = false, pressed = false, slow = false;
    const server = serve({
        [url(x)]: () => json(200, componentsBody(x, { pinned, components: [once], submissions_summary: pressed ? summary : [] })),
        ...Object.fromEntries([p, q].map((id) => [url(id), () => (!slow ? json(200, componentsBody(id))
            : new Promise((resolve) => pending.push(() => resolve(json(200, componentsBody(id, { revision: 2 }))))))])),
    });
    const cards = feed();
    try {
        const row = cards.buildCard(identity(x, 'components'));
        for (const id of [p, q]) cards.buildCard(identity(id, 'components'));
        await flush();
        assert.equal(row.querySelector('[data-card-pin]')?.textContent, 'Keep on Widgets');
        pinned = true; // another window keeps the card while the socket is down: its notice never arrives
        slow = true;
        // Back, the kept frames ask for two newer cards: both reads are out, so the return's quiet check of x waits.
        cards.replayCards(() => true, () => [p, q].forEach((id) => cards.applyCardState({ card: { card_id: id, revision: 2 }, submissions_summary: [] })),
            { refresh: true });
        await flush();
        assert.deepEqual(server.calls.slice(3), [url(p), url(q)]);
        pressed = true; // another device presses x before its check is sent
        cards.applyCardState({ type: 'card_state', card: { card_id: x, revision: 1 }, submissions_summary: summary });
        assert.equal(row.querySelector('[data-widget-action]').disabled, true, 'the press shows in place at once');
        if (notify) {
            cards.lifecycle({ skill: '_cards', action: 'card_pinned', data: { card_id: x } });
            pinned = false; // another window removes the pin before dispatch; that notice has yet to arrive
        }
        pending.shift()(); // a read lands: the queued check takes the free slot
        await flush();
        pending.shift()();
        await flush();
        assert.deepEqual(server.calls.slice(3), [url(p), url(q), url(x)], 'the check is a GET sent after the receipt');
        if (notify) assert.equal(row.querySelector('[data-card-pin]')?.textContent, 'Keep on Widgets', 'the later GET sees the removal');
        else assert.equal(row.querySelector('[data-card-unpin]')?.textContent, 'Remove', 'the pin made while away shows');
        assert.equal(row.querySelector('[data-widget-action]').disabled, true);
    } finally { cards.destroy(); server.restore(); dom.restore(); }
});

test('a replaced card shows its new title and words: heading, label, Copy, a message action, its face, Make it a skill', async () => {
    const dom = installCardDom();
    let revision = 1;
    const server = serve({ 'GET /api/cards/card_n1': () => json(200, revision === 1 ? componentsBody('card_n1')
        : { card_id: 'card_n1', kind: 'app', title: 'Prices', fallback_text: 'Basic 10 · Pro 20', revision: 2,
            app: { sha256: 'beef', size: 9, url: '/api/cards/card_n1/app' }, submissions_summary: [] }) });
    const copied = [];
    const priorNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { clipboard: { writeText: async (text) => { copied.push(text); } } } });
    try {
        const inserted = [];
        const composer = { input: { value: '', selectionStart: 0 }, insertAtCursor: (text) => inserted.push(text) };
        const root = document.createElement('div');
        const media = createChatMedia({
            chatSessionId: 's', durableChatMediaUrl: () => '', formatMsgTime: () => null, senderLabel: () => 'Owner',
            insertMessageNode: (node) => root.append(node), stampNodeTimestamp, composer: () => composer,
        });
        const handlers = {};
        media.wireDeliveries({
            onWs: (type, fn) => { handlers[type] = fn; }, isMyThread: () => true, syncChatStatus() {},
            seenMessageKeys: new Set(), rememberMessageKey() {},
            chatMediaMessageKey: () => '', documentMessageKey: () => '', messagesRoot: () => root,
        });
        handlers.card(identity('card_n1', 'components', { row_address: 'chat:1:n1' }));
        await flush();
        const bubble = root.children[0];
        assert.equal(bubble.querySelector('.chat-card-title').textContent, 'Plans');
        revision = 2;
        handlers.card_state({ type: 'card_state', card: { card_id: 'card_n1', kind: 'app', title: 'Prices', revision: 2 }, submissions_summary: [] });
        await flush();
        assert.equal(bubble.querySelector('.chat-card-title').textContent, 'Prices', 'the new title, not only the new body');
        assert.equal(bubble.querySelector('.chat-card').getAttribute('aria-label'), 'Prices');
        assert.equal(bubble.querySelector('.chat-card-face').querySelector('.chat-card-fallback').textContent, 'Basic 10 · Pro 20');
        assert.equal(messageRow(bubble).text, 'Basic 10 · Pro 20', 'message actions read the new words');
        assert.equal(bubble.dataset.publicationWords, 'Basic 9 · Pro 19', 'Reply still has the saved publication');
        bubble.querySelector('.chat-message-copy').click();
        await flush();
        assert.deepEqual(copied, ['Basic 10 · Pro 20'], 'Copy takes the new words');
        bubble.querySelector('[data-card-make-skill]').click();
        assert.deepEqual(inserted, ['Turn the card «Prices» into a skill so I can keep it on Widgets.']);
        media.destroy();
    } finally {
        if (priorNavigator) Object.defineProperty(globalThis, 'navigator', priorNavigator); else delete globalThis.navigator;
        server.restore();
        dom.restore();
    }
});

test('a stopped widget frame cannot size or fault the frame that replaced it; the live frame still sizes itself', async () => {
    const dom = installCardDom();
    let revision = 1;
    const server = serve({
        'GET /api/cards/card_m1': () => json(200, { card_id: 'card_m1', kind: 'widget', title: 'Clock', fallback_text: '10:00', revision,
            widget: { skill: 'clock', tab_id: 'face' }, submissions_summary: [] }),
        'GET /api/widgets': json(200, { ui_tabs: [{ key: 'clock:face', skill: 'clock', tab_id: 'face', revision: '1',
            render: { kind: 'module', entry: 'widget.js' } }] }),
        'GET /api/extensions/clock/module/widget.js': page('// reviewed module'),
        // A classic frame's elements load its routes through the mount's route lease.
        'POST /api/widgets/asset-leases': json(200, { token: 'route-lease', base_url: '/api/widget-resources/route-lease/', expires_in: 120, renew_after: 40 }),
    });
    try {
        const cards = feed();
        cards.lifecycle({ skill: 'clock', action: 'enabled' });  // the shared widget list is read fresh
        const bubble = cards.buildCard(identity('card_m1', 'widget', { card: { card_id: 'card_m1', kind: 'widget', title: 'Clock', revision: 1 }, fallback_text: '10:00' }));
        await flush();
        const open = async () => {
            bubble.querySelector('[data-card-open]').click();
            await flush();
            const frame = bubble.querySelector('iframe');
            frame.contentWindow = { postMessage() {} };  // a live child: its stop waits for the acknowledgement
            const { send } = joinFrame(frame, (event) => window.emit('message', event));
            return { host: bubble.querySelector('.chat-card-frame-host'), send };
        };
        const height = (host) => host.style.getPropertyValue('--widget-frame-height');
        const first = await open();
        first.send({ type: 'ouro-widget-resize', height: 300 });
        assert.equal(height(first.host), '302px', 'a live frame sizes itself');
        revision = 2;
        cards.applyCardState({ type: 'card_state', card: { card_id: 'card_m1', kind: 'widget', title: 'Clock', revision: 2 }, submissions_summary: [] });
        await flush();
        const second = await open();
        assert.notEqual(second.host, first.host);
        assert.equal(height(second.host), '120px');
        // The first frame is still in its ordered stop and keeps answering its child.
        first.send({ type: 'ouro-widget-resize', height: 900 });
        first.send({ type: 'ouro-widget-error', kind: 'script', message: 'boom' });
        assert.equal(height(second.host), '120px', 'the stopped frame did not size the new one');
        assert.equal(bubble.querySelector('.chat-card-expand').hidden, true, 'nor show the shared Expand');
        assert.equal(bubble.querySelector('.chat-card-status').hidden, true, 'nor paint its fault on the new frame');
        second.send({ type: 'ouro-widget-resize', height: 300 });
        assert.equal(height(second.host), '302px', 'the live frame still sizes itself');
        first.send({ type: 'ouro-widget-disposed' });
        cards.destroy();
        second.send({ type: 'ouro-widget-disposed' });
        assert.equal(window.listeners('message'), 0);
    } finally {
        server.restore();
        dom.restore();
    }
});

test('overlapping draws: an earlier draw that resolves late mounts nothing, and only the latest widget stays mounted', async () => {
    const dom = installCardDom();
    const revisions = { card_d1: 1, card_d2: 1 };
    const widgetBody = (id) => ({ card_id: id, kind: 'widget', title: 'Weather', fallback_text: 'Sunny', revision: revisions[id],
        widget: { skill: 'weather', tab_id: 'now' }, submissions_summary: [] });
    let answerWidgets = null;
    const server = serve({
        'GET /api/cards/card_d1': () => json(200, revisions.card_d1 === 1 ? widgetBody('card_d1') : componentsBody('card_d1', { revision: 2 })),
        'GET /api/cards/card_d2': () => json(200, widgetBody('card_d2')),
        'GET /api/widgets': () => new Promise((resolve) => { answerWidgets = () => resolve(json(200, { ui_tabs: [{ key: 'weather:now',
            skill: 'weather', tab_id: 'now', revision: '1', render: { kind: 'declarative', components: [{ type: 'callout', text: 'Sunny' }] } }] })); }),
    });
    try {
        const cards = feed();
        cards.lifecycle({ skill: 'weather', action: 'enabled' });  // the shared widget list is read fresh (and slowly)
        const replaced = cards.buildCard(identity('card_d1', 'widget'));
        const redrawn = cards.buildCard(identity('card_d2', 'widget'));
        await flush();  // both first draws wait for the widget list
        revisions.card_d1 = 2;
        revisions.card_d2 = 2;
        cards.applyCardState({ type: 'card_state', card: { card_id: 'card_d1', kind: 'components', title: 'Plans', revision: 2 }, submissions_summary: [] });
        cards.applyCardState({ type: 'card_state', card: { card_id: 'card_d2', kind: 'widget', title: 'Weather', revision: 2 }, submissions_summary: [] });
        await flush();
        assert.equal(replaced.querySelector('[data-widget-action]').textContent, 'Choose Pro', 'the replacement drew at once');
        answerWidgets();
        await flush();
        assert.equal(replaced.querySelector('.chat-card-widget'), null, 'the earlier widget draw resolved late and drew nothing');
        assert.equal(replaced.querySelector('[data-widget-action]').textContent, 'Choose Pro', 'the later draw won');
        assert.equal(redrawn.querySelector('.chat-card-widget').textContent, 'Sunny');
        assert.equal(window.listeners('resize'), 1, 'one widget mounted, under one size policy');
        assert.equal(redrawn.querySelector('.chat-card-expand').listenerCount(), 1);
        cards.destroy();
        assert.equal(window.listeners('resize'), 0, 'nothing left mounted');
    } finally {
        server.restore();
        dom.restore();
    }
});

const appBody = (id, sha = 'f00d') => json(200, { card_id: id, kind: 'app', title: 'Cats', fallback_text: 'A cat calculator', revision: 1,
    app: { sha256: sha, size: 12, url: `/api/cards/${id}/app` }, submissions_summary: [] });
const appIdentity = (id) => identity(id, 'app', { card: { card_id: id, kind: 'app', title: 'Cats', revision: 1 }, fallback_text: 'A cat calculator' });
const loadFrame = (frame) => frame.listeners?.get?.('load')?.forEach((handler) => handler({ type: 'load' }));

test('an app\'s start stands in the ledger until its frame loaded and a second passed; Close keeps it as its face', async () => {
    const dom = installCardDom();
    const server = serve({ 'GET /api/cards/card_l1': appBody('card_l1'), 'GET /api/cards/card_l1/app': page('<p>cats</p>') });
    try {
        const store = ledgerStore();
        const cards = feed({ holds: ledgerOn(store) });
        const bubble = cards.buildCard(appIdentity('card_l1'));
        await flush();
        assert.equal(bubble.querySelector('[data-card-close]'), null, 'no Close before a frame runs');
        bubble.querySelector('[data-card-open]').click();
        await flush();
        assert.deepEqual(ledgerEntries(store)['app:card_l1'], { reason: 'start', rev: 'f00d', at: ledgerEntries(store)['app:card_l1'].at, n: 1 },
            'written before the app\'s first byte runs');
        assert.equal(bubble.querySelector('[data-card-close]').textContent, 'Close');
        loadFrame(bubble.querySelector('iframe'));
        await new Promise((resolve) => setTimeout(resolve, 15));
        assert.equal(ledgerEntries(store)['app:card_l1'], undefined, 'the page outlived the start');
        bubble.querySelector('[data-card-close]').click();
        await flush();
        assert.equal(bubble.querySelector('iframe'), null, 'Close stops the frame');
        assert.ok(bubble.querySelector('[data-card-open]'));
        assert.equal(bubble.querySelector('[data-card-close]'), null);
        assert.equal(bubble.querySelector('.chat-card-status').hidden, true, 'a closed card needs no reason line');
        assert.equal(ledgerEntries(store)['card:card_l1'].reason, 'owner', 'kept on this device');
        cards.destroy();
        const reopened = feed({ holds: ledgerOn(store) });
        const again = reopened.buildCard(appIdentity('card_l1'));
        await flush();
        assert.ok(again.querySelector('.chat-card-face'), 'the next page opens it as its face');
        again.querySelector('[data-card-open]').click();
        await flush();
        assert.ok(again.querySelector('iframe'), 'Open starts it again');
        assert.equal(ledgerEntries(store)['card:card_l1'], undefined, 'and ends the owner\'s Close');
        reopened.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

test('an app the page did not outlive rests as its words with the reason; Open starts it without its saved state', async () => {
    const dom = installCardDom();
    const server = serve({ 'GET /api/cards/card_h1': appBody('card_h1', 'beef'), 'GET /api/cards/card_h1/app': page('<p>cats</p>') });
    try {
        const store = ledgerStore();
        store.setItem(HOLDS_KEY, JSON.stringify({ v: 1, entries: { 'app:card_h1': { reason: 'start', rev: 'beef', at: 1 } } }));
        dom.storage.setItem('ouro_card_state:card_h1:beef', '{"display":"7"}');
        const cards = feed({ holds: ledgerOn(store) });
        const bubble = cards.buildCard(appIdentity('card_h1'));
        await flush();
        assert.equal(bubble.querySelector('.chat-card-face').querySelector('.chat-card-fallback').textContent, 'A cat calculator');
        assert.equal(bubble.querySelector('.chat-card-status').textContent, HELD_LINES.start);
        assert.equal(bubble.querySelector('.chat-card-status').hidden, false);
        bubble.querySelector('[data-card-open]').click();
        await flush();
        const frame = bubble.querySelector('iframe');
        assert.match(frame.srcdoc, /let saved = null;/, 'the state it saved may be what stopped the page');
        assert.equal(dom.storage.getItem('ouro_card_state:card_h1:beef'), null, 'and is forgotten: no later mount hands it back');
        assert.equal(bubble.querySelector('.chat-card-status').hidden, true);
        cards.destroy();
        dom.storage.setItem('ouro_card_state:card_h1:beef', '{"display":"7"}');
        const unheld = feed({ holds: ledgerOn(ledgerStore()) });
        const plain = unheld.buildCard(appIdentity('card_h1'));
        await flush();
        assert.equal(plain.querySelector('.chat-card-status').hidden, true, 'nothing held: no line');
        plain.querySelector('[data-card-open]').click();
        await flush();
        assert.match(plain.querySelector('iframe').srcdoc, /let saved = "\{\\"display\\":\\"7\\"\}";/, 'an ordinary open hands its state back');
        unheld.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

test('an app\'s script error shows on its card, once per message', async () => {
    const dom = installCardDom();
    const server = serve({ 'GET /api/cards/card_e1': appBody('card_e1'), 'GET /api/cards/card_e1/app': page('<p>cats</p>') });
    try {
        const cards = feed({ holds: ledgerOn(ledgerStore()) });
        const bubble = cards.buildCard(appIdentity('card_e1'));
        await flush();
        bubble.querySelector('[data-card-open]').click();
        await flush();
        const frame = bubble.querySelector('iframe');
        assert.match(frame.srcdoc, /addEventListener\('unhandledrejection'/, 'the bridge listens for the app\'s errors');
        frame.contentWindow = {};
        const nonce = frame.srcdoc.match(/const nonce = "([^"]+)"/)[1];
        window.emit('message', { source: frame.contentWindow, data: { type: 'ouro-card-error', kind: 'error', message: 'x is not defined', nonce } });
        const status = bubble.querySelector('.chat-card-status');
        assert.equal(status.textContent, 'App error: x is not defined');
        assert.equal(status.dataset.tone, 'danger');
        window.emit('message', { source: {}, data: { type: 'ouro-card-error', kind: 'error', message: 'forged', nonce } });
        assert.equal(status.textContent, 'App error: x is not defined', 'only this frame\'s window speaks for it');
        cards.destroy();
    } finally {
        server.restore();
        dom.restore();
    }
});

test('viewport-driven face switches wait until the feed stops scrolling, coalesce, and clean up on destroy', async () => {
    const dom = installCardDom();
    const server = serve({ 'GET /api/cards/card_s2': appBody('card_s2'), 'GET /api/cards/card_s2/app': page('<p>cats</p>') });
    const priorIO = Object.getOwnPropertyDescriptor(globalThis, 'IntersectionObserver');
    const priorRaf = Object.getOwnPropertyDescriptor(globalThis, 'requestAnimationFrame');
    const priorCancel = Object.getOwnPropertyDescriptor(globalThis, 'cancelAnimationFrame');
    let ioCallback = null;
    const rafQueue = new Map();
    let nextRaf = 1;
    const stepFrame = () => {
        const batch = [...rafQueue.entries()];
        rafQueue.clear();
        for (const [, fn] of batch) fn();
    };
    Object.defineProperty(globalThis, 'IntersectionObserver', { configurable: true, writable: true, value: class {
        constructor(cb) { ioCallback = cb; }
        observe() {}
        unobserve() {}
        disconnect() {}
    } });
    Object.defineProperty(globalThis, 'requestAnimationFrame', { configurable: true, writable: true, value: (fn) => {
        const id = nextRaf++; rafQueue.set(id, fn); return id;
    } });
    Object.defineProperty(globalThis, 'cancelAnimationFrame', { configurable: true, writable: true, value: (id) => {
        rafQueue.delete(id);
    } });
    try {
        const feedEl = document.createElement('div');
        feedEl.scrollTop = 900;
        const cards = createChatCards({
            frameNode: (_msg, node) => { const b = document.createElement('div'); b.className = 'chat-bubble assistant'; b.append(node); return b; },
            holds: ledgerOn(ledgerStore()), settleMs: 5,
        });
        const bubble = cards.buildCard(appIdentity('card_s2'));
        feedEl.append(bubble);
        await flush();
        assert.ok(bubble.querySelector('.chat-card-face'), 'starts as face before viewport entry');

        // Active upward scroll: IO crossing into view defers until scroll rests, and scrolling back out coalesces.
        feedEl.dispatch('wheel');
        feedEl.scrollTop = 700;
        feedEl.dispatch('scroll');
        ioCallback([{ target: bubble, isIntersecting: true }]);
        await flush();
        assert.equal(bubble.querySelector('iframe'), null, 'mid-scroll entry does not mutate card height');
        feedEl.scrollTop = 900;
        feedEl.dispatch('scroll');
        ioCallback([{ target: bubble, isIntersecting: false }]);
        for (let i = 0; i < 6; i += 1) stepFrame();
        await flush();
        assert.equal(bubble.querySelector('iframe'), null, 'scroll-past coalesced to offscreen without mounting');

        // Scroll into view and stop: stays face while frames move, mounts once rested.
        feedEl.scrollTop = 600;
        feedEl.dispatch('scroll');
        ioCallback([{ target: bubble, isIntersecting: true }]);
        stepFrame();
        feedEl.scrollTop = 500;
        feedEl.dispatch('scroll');
        stepFrame();
        assert.equal(bubble.querySelector('iframe'), null, 'still scrolling: frame still deferred');
        for (let i = 0; i < 3; i += 1) stepFrame();
        assert.equal(bubble.querySelector('iframe'), null, 'waits full rest window before mutating');
        stepFrame();
        await flush();
        assert.ok(bubble.querySelector('iframe'), 'mounts once the feed rests');

        // Explicit Close acts immediately even during an active scroll.
        feedEl.dispatch('wheel');
        bubble.querySelector('[data-card-close]').click();
        await flush();
        assert.equal(bubble.querySelector('iframe'), null, 'Close acts immediately');
        assert.ok(bubble.querySelector('.chat-card-face'));

        cards.destroy();
        assert.equal(feedEl.listenerCount(), 0, 'destroy removes all feed scroll listeners');
        assert.equal(rafQueue.size, 0, 'destroy cancels pending rest frame');
    } finally {
        for (const [key, desc] of [['IntersectionObserver', priorIO], ['requestAnimationFrame', priorRaf], ['cancelAnimationFrame', priorCancel]]) {
            if (desc) Object.defineProperty(globalThis, key, desc); else delete globalThis[key];
        }
        server.restore();
        dom.restore();
    }
});
