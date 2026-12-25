// Main hears its works' earlier messages through its real owners (earlier_words.js in chat.js and chat_reply.js): the
// saved history and an older page, live frames, the owner's own send once the host saved it, a Continue the history or
// the census names, his return from another room. The rule itself is pinned in earlier_words.test.js.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { roomSocket } from '../modules/room_retire.js';
import { ElementStub, installDom, PREVIEW_SCOPE, restoreDom } from './chat_dom_fixture.js';
import { projection, work } from './work_fixture.js';

const stamp = (minute) => new Date(Date.parse('2026-12-22T08:00:00Z') + minute * 60000).toISOString();
const row = (minute, fields) => ({ ts: stamp(minute), chat_id: 1, history_id: `chat:${minute}`, row_address: `row:chat:${minute}`,
    history_position: { source: 'chat:main', offset: minute }, ...fields });
const said = (minute, fields = {}) => row(minute, { role: 'user', text: `Question ${minute}`, client_message_id: `ask-${minute}`, ...fields });
const word = (task_id, minute, fields = {}) => row(minute, { role: 'assistant', system_type: 'main_notice', markdown: true, task_id,
    project_id: 'page', project_name: 'Film page', text: `Word ${minute} of ${task_id}`, ...fields });
const live = ({ history_id: _id, history_position: _at, text, ...frame }) => ({ type: 'chat', content: text, ...frame });

async function openRoom(t, rows, { chatId = 1, older = null, unread = null } = {}) {
    const handlers = new Map(), sent = [], priorSocket = globalThis.WebSocket;
    globalThis.WebSocket = { OPEN: 1 };
    const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () => {
        if (!String(url).startsWith('/api/chat/history')) return { active_direct_turns: [] };
        const page = String(url).includes('cursor=') ? { messages: older, page_cursor: 'p1', next_cursor: null } : { messages: rows, page_cursor: 'newest', next_cursor: older ? 'p1' : null };
        return { profile_scope: PREVIEW_SCOPE, has_more: Boolean(page.next_cursor),
            window: { complete: !page.next_cursor, truncated_by: page.next_cursor ? ['quota'] : [], ...(unread ? { latest_message: unread } : {}) }, ...page };
    } }));
    const instance = createChatInstance({
        ws: roomSocket({ ws: {}, servingProfileScope: () => PREVIEW_SCOPE, isConnected: () => true,
            send(frame) { sent.push(frame); return { status: 'sent', clientMessageId: `mine-${sent.length}` }; },
            on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); } }),
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
        chatId, idPrefix: 'chat', mountEl: mount, asPanel: true,
    });
    t.after(() => { instance.destroy(); restoreDom(prior); globalThis.WebSocket = priorSocket; });
    const feed = globalThis.document.byId.get('chat-messages');
    const settle = async () => { for (let n = 0; n < 6; n += 1) await new Promise((resolve) => setImmediate(resolve)); };
    if (unread) void instance.showLatest({ arrive: true });
    await instance.refreshHistory({ revision: 1 });
    await settle();
    const bubbles = () => feed.children.filter((node) => node.classList.contains('chat-bubble') && !node.classList.contains('typing-bubble'));
    return {
        instance, feed, sent, settle, bubbles,
        emit: async (type, frame) => { handlers.get(type)({ chat_id: chatId, ...frame }); await settle(); },
        lines: () => bubbles().filter((node) => node.classList.contains('is-folded')).map((node) => Number(node.dataset.rowAddress.split(':').at(-1))),
        older: async () => { for (const run of feed.querySelector('.chat-load-older-btn').listeners.get('click')) await run({ target: feed }); await settle(); },
        /** The reader's scroll came to rest: what may fold out of his sight does (the stub draws no row, so none is in sight). */
        rest: async () => {
            Object.assign(feed, { scrollHeight: 4000, scrollTop: 2000 });
            for (const run of feed.listeners.get('scroll')) run({ type: 'scroll', target: feed });
            await settle();
        },
    };
}

const PAGE = [word('page', 1), said(2), word('page', 3), word('tidy', 4), said(5), word('page', 6)];

for (const [name, chatId, lines] of [['Main stands them as lines', 1, [1, 3]], ['a Project room keeps every message whole', 4132, []]]) {
    test(`saved history: ${name}`, async (t) => {
        const room = await openRoom(t, PAGE.map((saved) => ({ ...saved, chat_id: chatId })), { chatId });
        assert.deepEqual(room.lines(), lines);
        assert.equal(room.bubbles().length, PAGE.length, 'no row is added or taken');
        const buttons = room.feed.querySelectorAll('.chat-earlier-line');
        assert.equal(buttons.length, lines.length);
        if (lines.length) assert.equal(buttons[0].children[2].textContent, 'Film page', 'as the message\'s own reference names it');
    });
}

test('an older page lands with its lines: the newer word and his message are already known', async (t) => {
    const room = await openRoom(t, [word('page', 13), said(15)], { older: [word('page', 1), word('tidy', 2), said(3), word('page', 4)] });
    assert.deepEqual(room.lines(), []);
    await room.older();
    assert.deepEqual(room.lines(), [1, 4]);
});

for (const [name, tie, lines] of [
    ['the history', [row(3, { role: 'system', system_type: 'task_summary', summary_kind: 'terminal_root_projection', task_id: 'first', text: 'Failed',
        status: 'failed', outcome_phase: 'error', outcome_final: true, continued_by: { state: 'admitted', successor_task_id: 'next' } })], [1]],
    ['nothing', [], []],
]) test(`a Continue ${name} names: its words are ${lines.length ? 'one work\'s' : 'another work\'s'}`, async (t) => {
    const room = await openRoom(t, [word('first', 1), ...tie, word('next', 4), said(5)]);
    assert.deepEqual(room.lines(), lines);
});

test('a Continue only the census names is the same work as soon as it does', async (t) => {
    const room = await openRoom(t, [word('first', 1), word('next', 2), said(3)]);
    assert.deepEqual(room.lines(), []);
    const census = { activity_id: 'next', kind: 'managed_task', phase: 'working', chat_id: 1, task_attempt: 1, started_at: 1 };
    room.instance.hydrateStateSnapshot({ active_chat_activities: [census], active_chat_activities_complete: true, supervisor_ready: true,
        ...projection(1, [work(census, { work_id: 'first' })]) });
    await room.rest();
    assert.deepEqual(room.lines(), [1]);
    await room.emit('chat', live(word('next', 4)));
    await room.rest();
    assert.deepEqual(room.lines(), [1, 2]);
});

test('live: a newer word folds the one before it, a program\'s letter nothing, his own message the rest', async (t) => {
    const room = await openRoom(t, [word('page', 1), said(2), word('tidy', 3), word('tidy', 4)]);
    await room.emit('chat', live(word('page', 5)));
    await room.rest();
    assert.deepEqual(room.lines(), [1]);
    await room.emit('chat', live(said(6, { client_message_id: '', declared_author: { kind: 'agent', label: 'Night report', basis: 'self_declared' } })));
    await room.rest();
    assert.deepEqual(room.lines(), [1], 'not his words');
    await room.emit('chat', live(said(7, { source: 'telegram', client_message_id: '' })));
    await room.rest();
    assert.deepEqual(room.lines(), [1, 3], 'his, wherever he wrote it');
});

test('his send moves the line once the host saved it', async (t) => {
    const room = await openRoom(t, [word('page', 1), word('page', 2)]);
    const input = globalThis.document.byId.get('chat-input');
    input.value = 'Good, go on.';
    for (const listener of input.listeners.get('keydown')) listener({ key: 'Enter', target: input, preventDefault() {} });
    await room.settle();
    assert.equal(room.sent.length, 1);
    const echo = room.bubbles().at(-1);
    assert.ok(echo.classList.contains('user') && !echo.dataset.rowAddress);
    await room.rest();
    assert.deepEqual(room.lines(), [], 'nobody has it yet');
    await room.emit('chat', { type: 'chat', role: 'user', content: 'Good, go on.', ts: new Date(Number(echo.dataset.ts)).toISOString(),
        client_message_id: 'mine-1', sender_session_id: room.sent[0].sender_session_id, row_address: 'row:chat:900', ingress_accepted: true });
    await room.rest();
    assert.equal(echo.dataset.rowAddress, 'row:chat:900');
    assert.deepEqual(room.lines(), [1]);
});

test('what grew old while he was in another room is a line as he returns', async (t) => {
    const room = await openRoom(t, [word('page', 1), said(2)]);
    await room.rest();
    room.instance.leave();
    room.instance.ws.pause(room.instance.keeps.admits, room.instance.keeps.receipt);
    await room.emit('chat', live(word('page', 3)));
    room.instance.stay();
    room.instance.ws.resume();
    room.instance.back();
    assert.deepEqual(room.lines(), [1], 'before any rest');
});

test('the unread opening opens a line it comes to, so its number can go', async (t) => {
    // Written while the app was closed and answered from Telegram; the work's next word he read whole in its Project.
    const room = await openRoom(t, [word('page', 1), said(2), word('page', 3)], { unread: { history_id: 'chat:1', out_of_order: true } });
    assert.deepEqual(room.lines(), []);
});

test('the way back opens the message he read there, and leaves a line he was at a line', async (t) => {
    const room = await openRoom(t, [word('page', 1), word('page', 2), said(3)]);
    const [first] = room.bubbles(), line = first.children[0];
    const press = () => { for (const run of line.listeners.get('click')) run({ target: line }); };
    const box = (top, height) => ({ top, bottom: top + height, left: 0, right: 100, width: 100, height });
    room.feed.getBoundingClientRect = () => box(0, 400);
    first.getBoundingClientRect = () => box(100, 40);
    first.getClientRects = () => [box(100, 40)];
    const toLine = room.instance.captureReading();
    press();
    assert.deepEqual(room.lines(), []);
    const toMessage = room.instance.captureReading();
    press();
    assert.deepEqual(room.lines(), [1]);
    const frame = () => new Promise((resolve) => setTimeout(resolve, 40));
    toMessage();
    await frame();
    assert.deepEqual(room.lines(), [], 'it opens as the place is put back');
    press();
    toLine();
    await frame();
    assert.deepEqual(room.lines(), [1]);
});
