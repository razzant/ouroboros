// A room away (room_retire.js) is hidden and quiet, yet nothing it owes is lost on its return. Through the real chat
// consumer: a disconnect while it is away still leaves its unsaved sends in doubt (Send again once it is shown, never
// drawn into the hidden room, and only for what was written before that disconnect), and a review detail read that
// answers while it is away is drawn on its return, never into the hidden room.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { createChatInstance } from '../modules/chat.js';
import { createRoomRetirement, roomSocket } from '../modules/room_retire.js';
import { installDom, PREVIEW_SCOPE, restoreDom, roomKey, walkCard } from './chat_dom_fixture.js';

const ME = 'session-me';
const TS = '2026-11-04T09:40:00Z';
const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };

// The page's one socket (ws.js), as a room's view of it sees it: subscriptions, connection and sends.
function pageSocket() {
    const handlers = new Map();
    let connected = true, coined = 0, status = 'sent', scope = PREVIEW_SCOPE;
    const sent = [];
    return {
        sent,
        set status(value) { status = value; },
        set connected(value) { connected = value; },
        set scope(value) { scope = value; },
        servingProfileScope: () => scope,
        listening: (type) => handlers.get(type)?.size || 0,
        ws: { readyState: 1 },
        on(type, fn) {
            if (!handlers.has(type)) handlers.set(type, new Set());
            handlers.get(type).add(fn);
            return () => handlers.get(type).delete(fn);
        },
        isConnected: () => connected,
        send(frame, options) {
            const id = frame.client_message_id || `cm-${++coined}`;
            sent.push({ frame: { ...frame, client_message_id: id }, options });
            return { status, clientMessageId: id };
        },
        fire: (type, payload) => [...(handlers.get(type) || [])].forEach((fn) => fn(payload)),
    };
}

function fixture({ detail = null, chatId = 7, observeDocument = false } = {}) {
    const reads = [], asked = [];
    let history = { messages: [], window: { complete: true } };
    const env = installDom(async (url) => {
        const path = String(url);
        if (path.startsWith('/api/chat/history')) asked.push(path);
        if (path.startsWith('/api/tasks/') && detail) return new Promise((resolve) => reads.push(resolve));
        return { ok: true, json: async () => (path.startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, ...await history }
            : { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }) };
    });
    if (observeDocument) {
        const events = new Map();
        document.addEventListener = (type, fn) => {
            if (!events.has(type)) events.set(type, new Set());
            events.get(type).add(fn);
        };
        document.removeEventListener = (type, fn) => events.get(type)?.delete(fn);
        document.dispatchEvent = event => [...(events.get(event.type) || [])].forEach(fn => fn(event));
    }
    globalThis.sessionStorage.setItem('ouro_chat_session_id', ME);
    const socket = pageSocket();
    let generation = 0;
    const instance = createChatInstance({
        ws: roomSocket(socket),
        state: { activePage: 'chat', projectChatIds: new Set([7]), unreadCount: 0 },
        updateUnreadBadge() {}, chatId, projectId: chatId === 1 ? '' : 'p1', idPrefix: 'chat', mountEl: env.mount, asPanel: chatId !== 1,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }),
            gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {}, fail() {}, latest: () => null },
    });
    const instances = new Map([['p1', instance]]);
    const rooms = createRoomRetirement({ instances });
    const messages = document.byId.get('chat-messages');
    const bubbleOf = (cmid) => messages.children.find((node) => node.dataset.clientMessageId === cmid);
    const actions = (node) => (node?.querySelectorAll('.msg-pending') || [])
        .flatMap((note) => note.children.filter((child) => child.tagName === 'BUTTON')).map((button) => button.textContent);
    return {
        instance, socket, rooms, messages, bubbleOf, actions, reads, asked,
        async send(text) {
            document.byId.get('chat-input').value = text;
            for (const fn of document.byId.get('chat-send').listeners.get('click')) fn();
            await settle();
            return socket.sent.at(-1).frame.client_message_id;
        },
        away() { rooms.putAway('p1'); },
        // Under a phone's open place the room stays in its place on screen (app.js): only covered, then uncovered.
        cover() { rooms.suspend(instance, 'place'); },
        async uncover() { rooms.restore(instance); await settle(); },
        async back() { instance.page.hidden = false; rooms.show('p1'); await settle(); },
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

test('a disconnect while the room is away leaves its unsaved send in doubt on its return, not in the hidden room', async () => {
    const f = fixture();
    try {
        const cmid = await f.send('look at the logs');
        f.away();
        f.socket.connected = false;
        f.socket.fire('close');
        assert.deepEqual(f.actions(f.bubbleOf(cmid)), [], 'nothing is drawn into the hidden room');
        f.socket.connected = true;  // the socket came back while the room was away; the host never saved the row
        await f.back();
        assert.deepEqual(f.actions(f.bubbleOf(cmid)), ['Send again', 'Discard'],
            'back, after its history caught up, the room says the send was not confirmed');
        assert.equal(f.instance.hasPendingWork(), true);
    } finally { f.close(); }
});

test('back while still disconnected, the room shows the outage and the doubt at once', async () => {
    const f = fixture();
    try {
        const cmid = await f.send('still offline?');
        f.away();
        f.socket.connected = false;
        f.socket.fire('close');
        await f.back();
        assert.deepEqual(f.actions(f.bubbleOf(cmid)), ['Send again', 'Discard']);
    } finally { f.close(); }
});

test('a send saved while the room was away is not put in doubt by an earlier disconnect', async () => {
    const f = fixture();
    try {
        const cmid = await f.send('saved after all');
        f.away();
        f.socket.connected = false;
        f.socket.fire('close');
        f.socket.connected = true;
        // The custody listener hears the host's saved row while the room is away.
        f.socket.fire('chat', { type: 'chat', role: 'user', chat_id: 7, ts: TS, source: 'web', content: 'saved after all',
            sender_session_id: ME, client_message_id: cmid, ingress_accepted: true, ingress_dispatched: true });
        await f.back();
        assert.deepEqual(f.actions(f.bubbleOf(cmid)), []);
        assert.equal(f.instance.hasPendingWork(), false);
    } finally { f.close(); }
});

test('a saved row of an ended host reaching the room while it is away is a kept doubt that its return shows and the host\'s fact removes', async () => {
    const f = fixture();
    const kept = () => JSON.parse(globalThis.sessionStorage.getItem(roomKey('ouro_chat_unconfirmed', 7)) || '[]');
    const echo = (cmid, extra = {}) => f.socket.fire('chat', { type: 'chat', role: 'user', chat_id: 7, ts: TS, source: 'web',
        content: 'look at the logs', sender_session_id: ME, client_message_id: cmid, ingress_accepted: true, ...extra });
    try {
        const cmid = await f.send('look at the logs');
        f.away();
        echo(cmid);  // no dispatch fact: the host process that saved the row has since ended
        assert.equal(kept()[0]?.deliveryUnknown, true, 'the receipt is kept while the room is away');
        assert.equal(f.instance.hasPendingWork(), false, 'a saved delivery doubt is not pending work');
        await f.back();
        assert.deepEqual(f.actions(f.bubbleOf(cmid)), ['Send as new'], 'back, the bubble wears the doubt and its one action');
        echo(cmid, { ingress_dispatched: true });  // later, the host confirms its dispatch
        assert.deepEqual(f.actions(f.bubbleOf(cmid)), [], 'Send as new is gone with the warning');
        assert.deepEqual(kept(), []);
    } finally { f.close(); }
});

test('a frame the socket queue wrote after the disconnect is not in doubt for that disconnect', async () => {
    const f = fixture();
    try {
        f.socket.status = 'queued';
        f.socket.connected = false;
        const cmid = await f.send('sent while offline');
        f.away();
        f.socket.fire('close');                       // a failed reconnect attempt: the frame is still the queue's
        f.socket.connected = true;
        f.socket.fire('outbound_sent', { clientMessageId: cmid, queued: true });  // written once the socket came back
        await f.back();
        assert.deepEqual(f.actions(f.bubbleOf(cmid)), [], 'written after that disconnect: it waits for its saved row');
        f.socket.fire('close');
        assert.deepEqual(f.actions(f.bubbleOf(cmid)), ['Send again', 'Discard'], 'a disconnect after it was written does');
    } finally { f.close(); }
});

test('a review detail that answers while the room is away is drawn on its return, not into the hidden room', async () => {
    const taskId = 'review-task';
    const detail = { task_id: taskId, status: 'running', review_projection: { panels: [], acceptance_incident: {
        incident_id: 'acceptance-preparation:1', status: 'failed', stage: 'preparation', attempts: 1, source_known: true,
        failure_kind: 'UnicodeDecodeError', failure_detail: 'bad byte', feedback_delivered: true } } };
    const f = fixture({ detail });
    try {
        f.socket.fire('chat', { chat_id: 7, role: 'system', is_progress: true, task_id: taskId, content: 'assembling',
            ts: '2026-11-04T09:00:00Z' });
        f.socket.fire('chat', { task_id: taskId, chat_id: 7, presentation_owner_task_id: taskId, role: 'system',
            is_progress: true, system_type: 'review_reference', surface: 'task_acceptance', state_revision: 'a'.repeat(64),
            ts: '2026-11-04T09:00:01Z', content: '' });
        await settle();
        assert.equal(f.reads.length, 1, 'the card reads its review detail');
        const host = walkCard(f.messages, taskId).querySelector('[data-live-reviews-host]');
        const before = host.innerHTML;
        f.away();
        f.reads.shift()({ ok: true, json: async () => detail });
        await settle();
        assert.equal(host.innerHTML, before, 'the answer waits: nothing is drawn into the hidden room');
        await f.back();
        assert.match(host.innerHTML, /acceptance evidence · host attempt 1/, 'back, the room draws what its read returned');
    } finally { f.close(); }
});

test('a room away draws no status when another room\'s send is written; back, it shows its own again', async () => {
    const f = fixture();
    try {
        await settle();
        const status = () => document.byId.get('chat-status')?.textContent;
        const shown = status();
        assert.notEqual(shown, 'Reconnecting…');
        f.away();
        // Every room's custody listener hears every written frame; a paused socket view is not an outage.
        f.socket.fire('outbound_sent', { clientMessageId: 'another-room-send' });
        assert.equal(status(), shown, 'nothing is drawn into the hidden room, least of all a false outage');
        await f.back();
        assert.equal(status(), shown);
    } finally { f.close(); }
});

const speech = (chatId, n, content, extra = {}) => ({ role: 'assistant', chat_id: chatId,
    content, ts: TS, row_address: `row:${chatId}@${TS}#${String(n).padStart(12, '0')}`, ...extra });

// A place opens over the room that stays under it: a Project resting so keeps every delivery, as Main does, and draws them
// the moment it is uncovered with no read of its history; one another room replaced reads what it missed, also when it
// rested under a place until then.
test('a Project only covered draws nothing meanwhile and all of it back, unread from the server; one left reads its history', async () => {
    for (const [leave, back, kept] of [[['cover'], 'uncover', true], [['away'], 'back', false], [['cover', 'away'], 'back', false]]) {
        const f = fixture(), how = `${leave.join(', ')}, then ${back}`;
        try {
            await f.instance.refreshHistory({ revision: 1 }); await settle();
            const drawn = () => f.messages.children.filter((node) => /while it was away/.test(node.innerHTML)).length;
            for (const [n, step] of leave.entries()) {
                f[step]();
                if (!n) { f.asked.length = 0; f.socket.fire('chat', speech(7, 1, 'first while it was away')); }
            }
            f.socket.fire('chat', speech(7, 2, 'second while it was away'));
            await settle();
            assert.deepEqual([f.instance.ws.paused, drawn(), f.asked.length], [true, 0, 0], `${how}: still`);
            await f[back]();
            assert.deepEqual([f.instance.ws.paused, f.asked.length > 0], [false, !kept], how);
            if (kept) assert.equal(drawn(), 2, how);
        } finally { f.close(); }
    }
});

// What the owner had open in a room stands as he left it once the place over it has closed; only what lies over the whole
// app closes, and a room really left ends its search as before.
test('Find stays open with its words under a place, resting or not, and closes when the room is really left', async () => {
    for (const [steps, back, stays] of [[['closeOver'], null, true], [['closeOver', 'cover'], 'uncover', true], [['cover', 'away'], 'back', false], [['away'], 'back', false]]) {
        const f = fixture(), how = steps.join(', ');
        try {
            await f.instance.refreshHistory({ revision: 1 }); await settle();
            f.instance.search.open();
            const search = f.instance.search.cover();
            assert.ok(search, 'the search is open');
            for (const step of steps) if (step === 'closeOver') f.instance.closeOver(); else f[step]();
            if (back) await f[back]();
            assert.equal(f.instance.search.cover(), stays ? search : null, how);
        } finally { f.close(); }
    }
});

// Main's actual shell listener (app.js) beside the room's own (chat.js), as one window change dispatches both.
function mainVisibility(f) {
    const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8');
    const functions = ['mainOnScreen', 'enterMain', 'underProject', 'mayLive', 'syncMainLifetime'].map(name =>
        source.match(new RegExp(`^function ${name}\\([^\\n]*\\{[\\s\\S]*?^}`, 'm'))[0]);
    const listener = source.match(/^document\.addEventListener\('visibilitychange', [^\n]+\{[\s\S]*?^\}\);/m)[0];
    let change;
    vm.runInNewContext([...functions, listener].join('\n'), {
        document: { get hidden() { return document.hidden; }, addEventListener(_type, fn) { change = fn; } },
        state: { activePage: 'chat' }, navState: { activeProjectId: null }, rooms: f.rooms, mainChat: f.instance,
        projectInstances: new Map(), mainUnreadCount: () => 1, roomCoversMain: () => false, refreshProjectsNav() {},
        acknowledgeMainAfterPaint: () => assert.fail('a window change offers no read of its own'),
    });
    return hidden => {
        const event = { type: 'visibilitychange' };
        document.hidden = hidden; change(event); document.dispatchEvent(event);
    };
}

// Owner 2026-12-10: a hidden window leaves the room shown in it live. Read back above the end, what arrives while
// hidden is kept and lands the moment the window is shown, without moving the passage; the draft stays as typed.
test('in a hidden window Main stays live and keeps a passage read above the end and its draft', async () => {
    const f = fixture({ chatId: 1, observeDocument: true });
    try {
        await f.instance.refreshHistory({ revision: 1 }); await settle();
        const change = mainVisibility(f), feed = f.messages, input = document.byId.get('chat-input');
        // A long feed (the fixture otherwise sizes it by its few rows), read back above its end.
        Object.defineProperty(feed, 'scrollHeight', { get: () => 1200, set() {} });
        feed.clientHeight = 400; feed.scrollTop = 220;
        for (const wheel of feed.listeners.get('wheel')) wheel({ type: 'wheel', target: feed, deltaY: -100, timeStamp: 1000 });
        await settle();
        input.value = 'half-typed';
        change(true);
        f.socket.fire('chat', speech(1, 1, 'arrived while the window was hidden'));
        await settle();
        const arrived = () => f.messages.children.some(node => node.innerHTML.includes('arrived while the window was hidden'));
        assert.equal(f.instance.ws.paused, false, 'the room is not suspended');
        assert.equal(arrived(), false, 'kept, not drawn while hidden');
        change(false);
        assert.ok(arrived(), 'drawn the moment the window is shown');
        await settle();
        assert.equal(feed.scrollTop, 220, 'shown again, the passage is where it was read');
        assert.equal(input.value, 'half-typed');
    } finally { f.close(); }
});
