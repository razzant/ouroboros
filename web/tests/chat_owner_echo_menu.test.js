import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { createChatMedia } from '../modules/chat_media.js';
import { createChatReplies } from '../modules/chat_reply.js';
import { createChatRowMenu } from '../modules/chat_row_menu.js';
import { createOwnerSendReceipts } from '../modules/chat_send_receipts.js';
import { createTextBubbles } from '../modules/chat_text_bubble.js';
import { createMessageActions } from '../modules/message_actions.js';
import { roomSocket } from '../modules/room_retire.js';
import { installDom, PREVIEW_SCOPE, restoreDom, roomKey } from './chat_dom_fixture.js';
import { installDomDouble } from './dom_double.js';

test('an owner echo stays under its open menu; only its matching saved echo enables Reply without moving Copy', (t) => {
    const { doc, el, restore } = installDomDouble();
    doc.parseHtml = true;
    const feed = el('div', { className: 'chat-messages' });
    const input = el('textarea', { attrs: { id: 'chat-input' } });
    doc.body.append(feed, el('div', {}, el('div', { className: 'chat-text-row' }, input)));
    const registry = createMessageActions();
    registry.register({ key: 'synthetic-action', label: 'Synthetic action', applies: (row) => Boolean(row.address), run() {} });
    let menus, reads = 0;
    const replies = createChatReplies({ chatId: 1, feed, input, actions: registry, onAdopt: (node) => menus.refresh(node),
        reading: () => ({ cancel() {}, scroll() {}, remember() {}, stick: true }) });
    const media = createChatMedia({ replies });
    menus = createChatRowMenu({ feed, replies, actions: registry, cardOf: () => null, readControls: () => ({}),
        addressRow: () => { reads++; return null; }, checkPending: () => { reads++; } });
    t.after(() => { menus.destroy(); replies.destroy(); media.destroy(); restore(); });
    const draw = createTextBubbles({ chatMedia: media, replies, feed });
    const addEcho = clientMessageId => {
        const { bubble } = draw('The same draft', 'user', { meta: { clientMessageId, ownerChatId: 1,
            source: 'web', senderSessionId: 'owner-tab' } });
        feed.append(bubble);
        return bubble;
    };
    const target = addEcho('draft-1');
    const neighbour = addEcho('draft-2');

    const { confirm, outcome } = createOwnerSendReceipts({ feed, chatId: 1, replies, sessionId: 'owner-tab',
        composer: () => null, unconfirmed: { settle() {} } });
    const receive = (id, row_address) => {
        const frame = { type: 'chat', role: 'user', chat_id: 1, client_message_id: id, sender_session_id: 'owner-tab',
            row_address, ingress_accepted: true, ingress_dispatched: true };
        // The chat.js WebSocket handler hears the send outcome, then confirms the mounted row.
        assert.equal(outcome(frame), id);
        confirm(frame);
    };

    // Model the popup's clamping at the lower and right edges, with a row's height charged for every visible command.
    const create = doc.createElement.bind(doc);
    t.mock.method(doc, 'createElement', (tag) => {
        const node = create(tag);
        if (tag === 'div') Object.defineProperty(node, 'offsetHeight', { get() {
            return this.querySelectorAll('[role="menuitem"]').length * 30;
        } });
        return node;
    });
    target.querySelector('.message').emit('contextmenu', { clientX: window.innerWidth - 12, clientY: window.innerHeight - 14 });
    const open = () => doc.body.querySelector('.chat-row-menu');
    const menu = open();
    const item = (kind) => menu.querySelector(`[data-row-action="${kind}"]`);
    const [reply, copy] = ['reply', 'copy'].map(item);
    const position = () => ['--ui-popup-left', '--ui-popup-top'].map(key => menu.style.getPropertyValue(key));
    const before = position();
    assert.deepEqual([reply.disabled, reply.getAttribute('aria-busy'), doc.activeElement === copy, reads], [true, 'true', true, 0]);
    receive('draft-2', 'row:1@2026-12-01T10:00:00Z#bbbbbbbbbbbb');
    assert.deepEqual([reply.disabled, target.dataset.rowAddress, neighbour.dataset.rowAddress],
        [true, undefined, 'row:1@2026-12-01T10:00:00Z#bbbbbbbbbbbb']);
    const address = 'row:1@2026-12-01T10:00:00Z#aaaaaaaaaaaa';
    receive('draft-1', address);
    assert.deepEqual([open() === menu, item('reply') === reply, item('copy') === copy, doc.activeElement === copy, position()],
        [true, true, true, true, before]);
    assert.equal(reply.disabled, false);
    assert.equal(reply.getAttribute('aria-busy'), null);
    assert.equal(item('synthetic-action'), null, 'a newly eligible secondary action waits for the next opening');
    assert.equal(reads, 0);
    reply.click();
    assert.deepEqual(replies.frameField(), { reply_to: address });
    target.querySelector('.message').emit('contextmenu', { clientX: 40, clientY: 50 });
    assert.ok(open().querySelector('[data-row-action="synthetic-action"]'));
});

test('a send\'s own bubble says it waits until the host has it, and that it was not delivered once the queue let it go', (t) => {
    const { el, restore } = installDomDouble();
    t.after(restore);
    let writes = 0;
    const sends = createOwnerSendReceipts({ feed: el('div'), chatId: 1, replies: { adopt() {} }, sessionId: 'owner-tab',
        composer: () => null, unconfirmed: { settle() {} }, write: (apply) => { writes += 1; return apply(); } });
    const send = (id) => {
        const bubble = el('div', { className: 'chat-bubble user pending' }, el('div', { className: 'msg-pending', text: 'Queued until reconnect' }));
        sends.sent(id, bubble);
        return bubble;
    };
    const says = (bubble) => [bubble.classList.contains('pending'), bubble.querySelector('.msg-pending')?.textContent];
    const [echoed, delivered, dropped, waiting] = ['echoed', 'delivered', 'dropped', 'waiting'].map(send);
    sends.outcome({ type: 'chat', role: 'user', chat_id: 1, client_message_id: 'echoed', sender_session_id: 'owner-tab', row_address: 'row:1' });
    sends.outcome({ type: 'chat', role: 'user', chat_id: 1, client_message_id: 'waiting', sender_session_id: 'another-tab', row_address: 'row:2' });
    sends.delivered('delivered');
    sends.dropped('dropped');
    assert.deepEqual([echoed, delivered, dropped, waiting].map(says),
        [[false, undefined], [false, undefined], [true, 'Not delivered — send again'], [true, 'Queued until reconnect']]);
    assert.equal(writes, 3, 'each settles once, inside the reading write');
    assert.deepEqual([sends.delivered('dropped'), sends.delivered('unknown'), sends.delivered('')], [false, false, false]);
});

test('only owner echoes waiting for a save reserve the menu’s busy Reply', (t) => {
    const { doc, el, restore } = installDomDouble();
    doc.parseHtml = true;
    const watches = new Map();
    doc.defaultView.MutationObserver = class {
        constructor(callback) { this.callback = callback; }
        observe(node) { this.node = node; watches.set(node, this.callback); }
        disconnect() { watches.delete(this.node); }
    };
    const feed = el('div'), input = el('textarea');
    doc.body.append(feed, input);
    const replies = createChatReplies({ chatId: 1, feed, input });
    const media = createChatMedia({ replies });
    const menu = createChatRowMenu({ feed, replies, cardOf: () => null, readControls: () => ({}) });
    t.after(() => { menu.destroy(); replies.destroy(); media.destroy(); restore(); });
    const draw = createTextBubbles({ chatMedia: media, replies, feed });
    for (const state of ['sending', 'queued', 'dropped', 'unconfirmed']) {
        const { bubble } = draw('Synthetic words', 'user', { meta: { clientMessageId: state, ownerChatId: 1,
            source: 'web', senderSessionId: 'owner-tab' }, opts: { pending: state === 'queued' || state === 'dropped' } });
        feed.append(bubble);
        if (state === 'dropped') bubble.querySelector('.msg-pending').dataset.pendingCode = 'chat.pending.not_delivered';
        if (state === 'unconfirmed') bubble.append(el('div', { className: 'msg-pending', dataset: { ingressUnconfirmed: '' } }));
        menu.open(bubble);
        const popup = doc.body.querySelector('.chat-row-menu');
        const item = (kind) => popup.querySelector(`[data-row-action="${kind}"]`);
        const [copy, reply] = ['copy', 'reply'].map(item);
        assert.ok(copy, state);
        if (state === 'sending' || state === 'queued') {
            assert.deepEqual([reply?.disabled, reply?.getAttribute('aria-busy')], [true, 'true'], state);
            if (state === 'queued') bubble.querySelector('.msg-pending').dataset.pendingCode = 'chat.pending.not_delivered';
            else bubble.append(el('div', { className: 'msg-pending', dataset: { ingressUnconfirmed: '' } }));
            watches.get(bubble)(); // deliver this echo's changed DOM note while the popup is still open
            assert.equal(item('reply'), reply, 'keep the already drawn slot');
            assert.deepEqual([reply.disabled, reply.getAttribute('aria-busy'), item('copy') === copy, doc.activeElement === copy],
                [true, null, true, true], state);
        } else assert.equal(reply, null, state);
        assert.equal(watches.has(bubble), false, 'no observer remains on the failed echo');
    }
});

test('a reconnect history read enables the original menu Reply after the owner echo becomes unconfirmed', async (t) => {
    const cmid = 'menu-echo', words = 'Synthetic draft', ts = '2026-12-01T10:00:00Z';
    const address = `row:1@${ts}#aaaaaaaaaaaa`;
    let rows = [], historyReads = 0, connected = true;
    const handlers = new Map(), watches = new Map();
    const { prior, mount } = installDom(async (url) => {
        const history = String(url).startsWith('/api/chat/history');
        if (history) historyReads++;
        return { ok: true, status: 200, json: async () => history
            ? { profile_scope: PREVIEW_SCOPE, messages: rows, progress: [], has_more: false,
                page_cursor: `page:${historyReads}`, window: { complete: true, truncated_by: [] } }
            : { supervisor_ready: true, active_direct_turns: [] } };
    });
    const doc = document, view = doc.defaultView = Object.assign(window, { innerWidth: 1024, getComputedStyle });
    view.MutationObserver = class {
        constructor(callback) { this.callback = callback; }
        observe(node) { this.node = node; watches.set(node, this.callback); }
        disconnect() { watches.delete(this.node); }
    };
    const socket = {
        ws: { readyState: 1 }, isConnected: () => connected, previouslyConnected: () => true,
        servingProfileScope: () => PREVIEW_SCOPE, canShowSavedProfile: () => true,
        on(type, callback) {
            if (!handlers.has(type)) handlers.set(type, new Set());
            handlers.get(type).add(callback);
            return () => handlers.get(type).delete(callback);
        },
        send: () => ({ status: 'sent', clientMessageId: cmid }),
    };
    const instance = createChatInstance({ ws: roomSocket(socket), chatId: 1, idPrefix: 'chat', mountEl: mount,
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {}, fail() {}, latest: () => ({ supervisor_ready: true }) } });
    t.after(() => { instance.destroy(); restoreDom(prior); });
    const emit = (type, value) => [...(handlers.get(type) || [])].forEach((callback) => callback(value));
    const until = async (ready) => {
        for (let tick = 0; tick < 50 && !ready(); tick++) await new Promise((resolve) => setTimeout(resolve, 0));
        assert.ok(ready(), 'mounted chat did not settle');
    };
    await until(() => instance.hasPaintedHistory());
    doc.getElementById('chat-input').value = words;
    doc.getElementById('chat-send').click();
    const feed = doc.getElementById('chat-messages');
    const echo = () => feed.querySelector(`.chat-bubble.user[data-client-message-id="${cmid}"]`);
    await until(echo);
    const target = echo();

    // The mounted chat fixture has a flat selector double. Supply the compound class matching,
    // direct-child lookups and geometry used by the real menu on this bubble.
    const matches = target.matches.bind(target);
    t.mock.method(target, 'matches', (selector) => /^\.[\w-]+(?:\.[\w-]+)+$/.test(selector)
        ? selector.slice(1).split('.').every((name) => target.classList.contains(name)) : matches(selector));
    const scoped = target.querySelector.bind(target);
    t.mock.method(target, 'querySelector', (selector) => {
        const direct = /^:scope > \[data-([\w-]+)\]$/.exec(selector);
        if (direct) {
            const key = direct[1].replace(/-([a-z])/g, (_all, char) => char.toUpperCase());
            return target.children.find((child) => Object.hasOwn(child.dataset, key)) || null;
        }
        const paths = selector.split(', ');
        return paths.every((path) => /^:scope > \.[\w-]+(?: > \.[\w-]+)*$/.test(path))
            ? paths.map((path) => path.slice(':scope > '.length).split(' > ').reduce((node, part) =>
                node?.children.find((child) => child.matches(part)), target)).find(Boolean) || null : scoped(selector);
    });
    const message = target.querySelector('.message');
    t.mock.method(message, 'closest', (selector) => target.matches(selector) ? target : null);
    const create = doc.createElement.bind(doc);
    t.mock.method(doc, 'createElement', (tag) => {
        const node = create(tag);
        if (tag === 'button') {
            const buttonMatches = node.matches.bind(node);
            node.matches = (selector) => selector.split(',').some((part) => {
                const match = part.trim();
                if (match === ':disabled') return node.disabled;
                if (match === '[aria-disabled="true"]') return node.getAttribute('aria-disabled') === 'true';
                return buttonMatches(match);
            });
        }
        if (tag !== 'div') return node;
        const set = node.setAttribute.bind(node);
        node.setAttribute = (key, value) => {
            set(key, value);
            if (key !== 'role' || value !== 'menu' || !node.classList.contains('chat-row-menu')) return;
            const all = node.querySelectorAll.bind(node);
            const buttons = () => (node.firstElementChild?.children || []).filter((child) => child.getAttribute('role') === 'menuitem');
            node.querySelectorAll = (selector) => selector === '[role^="menuitem"]' ? buttons() : all(selector);
            Object.defineProperty(node, 'offsetHeight', { get: () => buttons().length * 30 });
            node.offsetWidth = 160;
        };
        return node;
    });

    const point = { clientX: view.innerWidth - 12, clientY: view.innerHeight - 14 };
    for (const open of feed.listeners.get('contextmenu')) open({ target: message, ...point, preventDefault() {} });
    const popup = () => doc.body.querySelector('.chat-row-menu');
    const menu = popup();
    assert.ok(menu, 'the owner echo opened its menu');
    const item = (kind) => menu.querySelector(`[data-row-action="${kind}"]`);
    const [reply, copy] = ['reply', 'copy'].map(item);
    assert.ok(reply, 'the unsaved owner echo reserves a Reply slot');
    assert.ok(copy, 'Copy stays available while the echo is unsaved');
    const copyPoint = () => ['--ui-popup-left', '--ui-popup-top'].map((key, i) =>
        parseInt(menu.style.getPropertyValue(key), 10) + (i ? 30 * copy.parentElement.children.indexOf(copy) : 0));
    const before = copyPoint();
    assert.deepEqual(before, [856, 762], 'Copy is inside the bottom-right-clamped two-item menu');
    assert.deepEqual([reply.disabled, reply.getAttribute('aria-busy'), doc.activeElement === copy], [true, 'true', true]);

    connected = false;
    socket.ws.readyState = 3;
    emit('close');
    assert.ok(target.querySelector('[data-ingress-unconfirmed]'), 'the actual close handler drew the delivery doubt');
    watches.get(target)(); // MutationObserver delivers the notice after the close handler wrote it.
    assert.equal(popup(), menu);
    assert.equal(item('copy'), copy);
    assert.deepEqual([item('reply')?.disabled, item('reply')?.hasAttribute('aria-busy'), doc.activeElement === copy, copyPoint()],
        [true, false, true, before]);

    rows = [{ role: 'user', chat_id: 1, text: words, content: words, ts, source: 'web', client_message_id: cmid,
        sender_session_id: target.dataset.senderSessionId, row_address: address, history_id: 'chat:31',
        history_position: { source: 'chat', offset: 31 }, ingress_accepted: true, ingress_dispatched: true }];
    connected = true;
    socket.ws.readyState = 1;
    emit('open', { previouslyConnected: true });
    await until(() => target.dataset.rowAddress === address);
    assert.ok(historyReads > 1);
    assert.equal(echo(), target, 'history adopted the mounted echo');
    assert.equal(target.querySelector('[data-ingress-unconfirmed]'), null);
    assert.equal(popup(), menu);
    assert.equal(item('reply'), reply);
    assert.equal(item('copy'), copy);
    assert.deepEqual([reply.disabled, reply.hasAttribute('aria-busy'), doc.activeElement === copy, copyPoint()],
        [false, false, true, before]);
    for (const choose of reply.listeners.get('click')) choose({ target: reply, stopPropagation() {} });
    const staged = JSON.parse(sessionStorage.getItem(roomKey('ouro_chat_reply')));
    assert.equal(staged.address, address, 'the menu stages the host-confirmed address in the real composer');
});
