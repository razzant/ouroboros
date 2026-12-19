// Living cards in the feed (chat_cards.js): one row live and on replay, never an empty box (the fallback text shows
// while the body loads and when it cannot be read), Keep on Widgets with Undo, Make it a skill and an app's submit
// into the owner's draft (never a send), card_state, at most three live frames, and the start ledger: a frame's start
// stands until its load and a second, a card held after a start the page did not outlive rests as its words with the
// reason and Open (which starts it without its saved state), Close keeps a card as its face, an app's errors show.
import assert from 'node:assert/strict';
import test from 'node:test';

import { STATE_READ_LIFETIME_MS } from '../modules/api_client.js';
import { createChatCards, createFrameBudget, readCardBody } from '../modules/chat_cards.js';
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

function feed({ composer = null, holds = undefined, settleMs = 5 } = {}) {
    const frameNode = (msg, node) => {
        const bubble = document.createElement('div');
        bubble.className = 'chat-bubble assistant';
        bubble.append(node);
        return bubble;
    };
    return createChatCards({ frameNode, composer: () => composer, ...(holds ? { holds } : {}), settleMs });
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
    media.wireDeliveries({
        onWs: ws.on, isMyThread: thread, hideTypingIndicatorOnly() {}, syncChatStatus() {},
        seenMessageKeys: seen, rememberMessageKey: (key) => seen.add(key), chatMediaMessageKey: () => '',
        documentMessageKey: () => '', messagesRoot: () => root, captureCardVisit,
    });
    return { root, media, emit, ws, admission };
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

test('the live card frame and its history row are one row; replay draws it before final handling', async () => {
    const dom = installCardDom();
    const server = serve({ 'GET /api/cards/card_r1': json(200, componentsBody('card_r1')) });
    try {
        const root = document.createElement('div');
        const media = createChatMedia({
            chatSessionId: 's', durableChatMediaUrl: () => '', formatMsgTime: () => null, senderLabel: () => 'Owner',
            insertMessageNode: (node) => root.append(node), stampNodeTimestamp,
        });
        const handlers = {};
        const seen = new Set();
        const delivery = media.wireDeliveries({
            onWs: (type, fn) => { handlers[type] = fn; }, isMyThread: () => true, hideTypingIndicatorOnly() {}, syncChatStatus() {},
            seenMessageKeys: seen, rememberMessageKey: (key) => seen.add(key),
            chatMediaMessageKey: () => '', documentMessageKey: () => '', messagesRoot: () => root,
        });
        assert.equal(typeof handlers.card, 'function');
        assert.equal(typeof handlers.card_state, 'function');
        handlers.card(identity('card_r1', 'components', { row_address: 'chat:1:abc' }));
        assert.equal(root.children.length, 1);
        // A new card is a message the owner has not read: the server counts it (card_delivery.py feeds its room).
        assert.equal(root.children[0].dataset.rowAddress, 'chat:1:abc');
        assert.equal(messageRow(root.children[0]).text, 'Basic 9 · Pro 19', 'a message action reads the card\'s words');
        const row = { ...identity('card_r1', 'components'), type: undefined, msg_type: 'card', system_type: 'card', text: 'Basic 9 · Pro 19',
            history_id: 'chat:7', history_position: { source: 'chat', offset: 700 } };
        assert.equal(delivery.appendDelivery(row), true, 'a card row is a delivery');
        assert.equal(root.children.length, 1, 'the same card: one row');
        assert.equal(root.children[0].dataset.historyId, 'chat:7');
        assert.equal(delivery.appendDelivery({ msg_type: undefined, text: 'hi' }), false, 'an ordinary row is not');
        await flush();
        media.release(root.children[0]);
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
        const cards = feed();
        const change = { skill: 'clock', action: 'disabled' };
        let visit = 0;
        const capture = () => { const at = visit; return () => visit === at; };
        try {
            cards.lifecycle(change);
            const row = cards.buildCard(identity(id, 'widget'));
            await flush();
            const open = row.querySelector('[data-card-open]');
            assert.ok(open);
            initial = false;
            if (trigger === 'live lifecycle') cards.lifecycle(change, capture);
            else cards.replayCards(capture(), () => {
                if (trigger === 'kept lifecycle') cards.lifecycle(change, () => () => true);
                else cards.reconnect(capture);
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
            onWs: (type, fn) => { handlers[type] = fn; }, isMyThread: () => true, hideTypingIndicatorOnly() {}, syncChatStatus() {},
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
        assert.equal(messageRow(bubble).text, 'Basic 10 · Pro 20', 'Reply and message actions read the new words');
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
