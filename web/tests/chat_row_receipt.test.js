// A row the host showed before writing it takes its address in place (chat_row_receipts.js): the same node, whichever
// way its receipt comes (the socket's `chat_row_saved`, or GET /api/chat/receipts when that frame was lost), never by
// its words, its time or its key's digest. Every row, task, word and key here is made up for these tests.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { buildTimelineItemHtml } from '../modules/chat_activity.js';
import { createChatMedia } from '../modules/chat_media.js';
import { createRowReceipts } from '../modules/chat_row_receipts.js';
import { mergeHistoricalTimelineItem } from '../modules/chat_history_replay.js';
import { createLiveCardTimelineRenderer, updateLiveTimelineItem } from '../modules/chat_render_batch.js';
import { updateLiveCardCount } from '../modules/task_phase_chip.js';
import { createRoomRetirement, roomSocket } from '../modules/room_retire.js';
import { ElementStub, frameQueue, installDom, PREVIEW_SCOPE, restoreDom } from './chat_dom_fixture.js';
import { installDomDouble } from './dom_double.js';

const T = '2026-12-20T10:00:01.000000+00:00';
const WORDS = 'The lantern study is ready.';
// A key's digest is never its address's: the host writes the row with what the key did not cover (its room revisions).
const key = (digit, room = 7, kind = 'chat') => `pending:${kind}:${room}@${T}#${digit.repeat(64)}`;
const address = (digit, room = 7) => `row:${room}@${T}#${digit.repeat(12)}`;
const receipt = (digit, written, stored, { room = 7, kind = 'chat' } = {}) => ({
    type: 'chat_row_saved', chat_id: room, task_id: 'lantern-study', ts: T, pending_row: key(digit, room, kind),
    row_address: address(written, room), stored_history_id: stored, reply_author_label: 'Ouroboros',
    room_revisions: { [room]: 3 }, reply_excerpt_disabled: false, project_thread: null, also_rooms: [],
});
const frame = (digit, extra = {}) => ({ type: 'chat', chat_id: 7, role: 'assistant', task_id: 'lantern-study',
    content: WORDS, ts: T, pending_row: key(digit), ...extra });
// Whether a node or anything in it says `text` (the fixture keeps each element's own markup).
const says = (node, text) => [node, ...node.querySelectorAll('*')].some((el) => String(el.innerHTML || '').includes(text));
// The very nodes, in order.
const same = (list, nodes) => { assert.equal(list.length, nodes.length); nodes.forEach((node, i) => assert.equal(list[i], node)); };
const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };
const drain = async () => { for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

// The page's one socket as a room's view of it sees it (room_away_custody.test.js).
function pageSocket() {
    const handlers = new Map();
    return {
        servingProfileScope: () => PREVIEW_SCOPE, ws: { readyState: 1 },
        on(type, fn) {
            if (!handlers.has(type)) handlers.set(type, new Set());
            handlers.get(type).add(fn);
            return () => handlers.get(type).delete(fn);
        },
        isConnected: () => true, send: () => ({ status: 'sent' }),
        fire: (type, payload) => [...(handlers.get(type) || [])].forEach((fn) => fn(payload)),
    };
}

// A room through the real chat consumer, retirement and socket view; `receipts` supplies HTTP response bodies.
function room(t, { chatId = 7, history = () => [], receipts = () => [], configure = () => {} } = {}) {
    const asked = [];
    let historyReads = 0;
    const env = installDom(async (url) => {
        const path = String(url);
        if (path.startsWith('/api/chat/receipts')) {
            const query = new URL(path, 'http://local').searchParams;
            asked.push([query.get('chat_id'), ...query.getAll('pending')]);
            return { ok: true, status: 200, json: async () => ({ receipts: receipts(query.getAll('pending')), profile_scope: PREVIEW_SCOPE }) };
        }
        if (path.startsWith('/api/chat/history')) historyReads += 1;
        return { ok: true, status: 200, json: async () => (path.startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: history(), window: { complete: true } }
            : { active_chat_activities: [], active_chat_activities_complete: true, supervisor_ready: true }) };
    });
    configure(document);
    const socket = pageSocket();
    let generation = 0;
    const instance = createChatInstance({
        ws: roomSocket(socket), state: { activePage: 'chat', projectChatIds: new Set([7]), unreadCount: 0 },
        updateUnreadBadge() {}, chatId, projectId: chatId === 1 ? undefined : 'p1',
        idPrefix: 'chat', mountEl: env.mount, asPanel: chatId !== 1,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }),
            gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {}, fail() {}, latest: () => null },
    });
    const rooms = createRoomRetirement({ instances: new Map([['p1', instance]]) });
    const messages = document.byId.get('chat-messages');
    t.after(() => { instance.destroy(); restoreDom(env.prior); });
    return {
        socket, rooms, asked,
        reads: () => [historyReads, asked.length],
        nodes: (selector) => messages.querySelectorAll(selector),
        rows: (text = WORDS) => messages.querySelectorAll('.chat-bubble').filter((node) => says(node, text)),
        away() { rooms.putAway('p1'); },
        async back() { instance.page.hidden = false; rooms.show('p1'); await settle(); },
        restoreSelection: () => rooms.restoreSelection(instance),
    };
}

const replyControls = (node) => node.querySelectorAll('.chat-message-reply').length;

for (const [shownRoom, savedRoom] of [[7, 1], [1, 7]]) {
    test(`the HTTP receipt proves room ${shownRoom} for its own pending row written in ${savedRoom}`, async (t) => {
        const save = { ...receipt('a', 'c', 'chat:31', { room: savedRoom }),
            ...(savedRoom !== 1 ? { project_thread: true } : {}) };
        const unsolicited = receipt('b', 'd', 'chat:32', { room: shownRoom });
        const r = room(t, { chatId: shownRoom, receipts: () => [save, unsolicited] });
        await settle();
        t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
        const at = async (ms) => { t.mock.timers.tick(ms); await drain(); };
        const shown = (pending) => frame('a', { chat_id: shownRoom, pending_row: pending, is_progress: false });

        r.socket.fire('chat_row_saved', save); // a broadcast alone has no route to this room, even before the frame
        r.socket.fire('chat', shown(save.pending_row));
        const [first] = r.rows();
        await at(1_000);
        r.socket.fire('chat', shown(unsolicited.pending_row));
        const [, second] = r.rows();
        r.socket.fire('chat_row_saved', save); // a mounted consumer cannot authorize that same broadcast either
        assert.deepEqual([first.dataset.rowAddress, replyControls(first), r.asked], [undefined, 0, []]);

        await at(5_000);
        assert.deepEqual(r.asked, [[String(shownRoom), save.pending_row]], 'poll exactly this room for only the due key');
        same(r.rows(), [first, second]);
        assert.deepEqual([first.dataset.rowAddress, first.dataset.storedHistoryId, replyControls(first)],
            [save.row_address, 'chat:31', 1]);
        assert.deepEqual([second.dataset.rowAddress, replyControls(second)], [undefined, 0], 'ignore an unasked key, even mounted');
    });
}

test('an early broadcast proved in a Project can give its exact live row the physical Main address', async (t) => {
    const r = room(t);
    await settle();
    const save = { ...receipt('a', 'c', 'chat:31', { room: 1 }), also_rooms: [7] };
    r.socket.fire('chat_row_saved', save);
    r.socket.fire('chat', frame('a', { chat_id: 8, pending_row: save.pending_row }));
    assert.deepEqual(r.rows(), [], 'the cached receipt does not admit a foreign live frame');
    r.socket.fire('chat', frame('a', { pending_row: save.pending_row }));
    const [row] = r.rows();
    assert.deepEqual([row.dataset.rowAddress, row.dataset.storedHistoryId, replyControls(row), r.asked],
        [save.row_address, 'chat:31', 1, []]);
});

test('same words of one task are two rows; each takes its own address, author and Reply on its own node', async (t) => {
    const r = room(t);
    await settle();
    r.socket.fire('chat', frame('a'));
    r.socket.fire('chat', frame('b'));
    r.socket.fire('chat', frame('a'));  // its repeat is that row
    const [first, second] = r.rows();
    assert.equal(r.rows().length, 2, 'two rows of the same words are two nodes, never one by their words');
    assert.deepEqual([first.dataset.pendingRow, second.dataset.pendingRow], [key('a'), key('b')]);
    assert.deepEqual([first.dataset.rowAddress, replyControls(first)], [undefined, 0], 'no address before its receipt');

    // Another room's receipt is not this room's, even with this room's key.
    r.socket.fire('chat_row_saved', { ...receipt('a', 'e', 'chat:30'), chat_id: 8 });
    assert.equal(first.dataset.rowAddress, undefined);
    r.socket.fire('chat_row_saved', receipt('b', 'd', 'chat:32'));
    r.socket.fire('chat_row_saved', receipt('a', 'c', 'chat:31'));
    r.socket.fire('chat_row_saved', receipt('a', 'c', 'chat:31'));  // a receipt heard twice
    same(r.rows(), [first, second]);  // the same nodes, in their place
    assert.deepEqual([first.dataset.rowAddress, second.dataset.rowAddress], [address('c'), address('d')],
        'each its own row, never an address made from its key');
    assert.deepEqual([first.dataset.storedHistoryId, first.dataset.replyAuthor, JSON.parse(first.dataset.roomRevisions)[7]],
        ['chat:31', 'Ouroboros', 3]);
    assert.deepEqual([replyControls(first), replyControls(second)], [1, 1], 'one Reply each');

    // A receipt that came before its row's frame: the frame is drawn as the written row.
    r.socket.fire('chat_row_saved', receipt('f', '9', 'chat:33'));
    r.socket.fire('chat', frame('f', { content: 'The lantern study was filed.' }));
    const [filed] = r.rows('The lantern study was filed.');
    assert.deepEqual([filed.dataset.rowAddress, replyControls(filed)], [address('9'), 1]);

    // System's same words at one time are two rows too: a different address with no shared stored id is another row.
    const notice = { type: 'chat', chat_id: 7, role: 'system', system_type: 'host_notice', ts: T, content: 'Lantern check paused.' };
    r.socket.fire('chat', { ...notice, row_address: address('1'), stored_history_id: 'chat:41' });
    r.socket.fire('chat', { ...notice, row_address: address('2') });
    assert.equal(r.rows('Lantern check paused.').length, 2);
    const [paused] = r.rows('Lantern check paused.');
    // Its revision (same stored id and stem, a new digest) stays its node.
    r.socket.fire('chat', { ...notice, row_address: address('3'), stored_history_id: 'chat:41' });
    assert.equal(r.rows('Lantern check paused.').length, 2);
    assert.equal(r.rows('Lantern check paused.')[0], paused);
});

test('a letter heard only on the log is one message, no step of its work, and takes Reply at its save; the log copy of a Chat row draws nothing', async (t) => {
    // The stub DOM parses no inserted markup; a letter needs the line of its words and the place of its state.
    const prior = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'insertAdjacentHTML'), css = globalThis.CSS;
    ElementStub.prototype.insertAdjacentHTML = function (_where, html) {
        for (const [name, words] of [['text', /peer-letter-text"[^>]*>([^<]*)</.exec(html)[1]], ['state', '']]) {
            const line = new ElementStub('p', this.ownerDocument);
            line.className = `peer-letter-${name}`;
            line.textContent = words;
            line.setAttribute('data-i18n-authored', '');
            this.appendChild(line);
        }
    };
    globalThis.CSS = { escape: (value) => value };
    t.after(() => {
        globalThis.CSS = css;
        if (prior) Object.defineProperty(ElementStub.prototype, 'insertAdjacentHTML', prior); else delete ElementStub.prototype.insertAdjacentHTML;
    });
    const r = room(t), letters = () => r.nodes('.peer-letter-card');
    await settle();
    const row = (digit, words) => ({ type: 'send_message', chat_id: 7, task_id: 'lantern-study', ts: T, is_progress: true,
        content: 'Letter to Velm: Velm is working on it', pending_row: key(digit, 7, 'progress'),
        peer_letter_card: { letter_id: `letter-${digit}`, to: 'Velm', text: words, state: 'accepted_running', phase: 'working' } });
    const log = (data) => r.socket.fire('log', { type: 'log', chat_id: 7, data });
    const save = (digit, written, stored) => r.socket.fire('chat_row_saved', receipt(digit, written, stored, { kind: 'progress' }));
    const words = (node) => node.querySelector('.peer-letter-text').textContent;

    log(row('a', 'Is the lantern room free?'));
    log(row('a', 'Is the lantern room free?'));
    const [first] = letters();
    assert.deepEqual([letters().map(words), replyControls(first), r.nodes('.chat-live-card').length], [['Is the lantern room free?'], 0, 0]);
    save('a', 'c', 'progress:31');
    assert.deepEqual([first.dataset.letterRow, replyControls(first)], [address('c'), 1]);

    r.socket.fire('chat', { ...row('b', 'Are the lamps lit?'), type: 'chat', role: 'assistant' });
    log({ ...row('b', 'Are the lamps lit?'), chat_row_companion: true });
    save('b', 'd', 'progress:32');
    assert.equal(letters()[0], first);
    assert.deepEqual([letters().map(words), letters().map(replyControls), r.nodes('.chat-live-card').length, r.asked],
        [['Is the lantern room free?', 'Are the lamps lit?'], [1, 1], 0, []]);
});

test('history that holds the row before its receipt draws its own copy; the receipt keeps the first node with the saved row', async (t) => {
    let rows = [];
    const r = room(t, { history: () => rows });
    await settle();
    r.socket.fire('chat', frame('a'));
    const [shown] = r.rows();
    // Written while the room was away; its receipt is lost, and history on return already holds the row.
    r.away();
    rows = [{ chat_id: 7, role: 'assistant', task_id: 'lantern-study', content: WORDS, text: WORDS, ts: T,
        row_address: address('c'), history_id: 'chat:31', history_position: { source: 'chat', offset: 31 } }];
    await r.back();
    assert.equal(r.rows().length, 2, 'history never joins a row yet to be written by its words or time');
    assert.equal(shown.dataset.rowAddress, undefined);
    r.socket.fire('chat_row_saved', receipt('a', 'c', 'chat:31'));
    await settle();
    same(r.rows(), [shown]);  // one node stays: the one shown first
    assert.deepEqual([shown.dataset.rowAddress, shown.dataset.historyId, replyControls(shown)], [address('c'), 'chat:31', 1]);
});

test('text twins settle by draw order and hold: history between pending nodes, with revised words', async (t) => {
    let rows = [];
    const r = room(t, { history: () => rows });
    await settle();
    r.socket.fire('chat', frame('a'));
    r.socket.fire('chat', frame('h'));
    const [first, toLeave] = r.rows();
    r.away();
    const saved = (digit, offset, words) => ({ chat_id: 7, role: 'assistant', task_id: 'lantern-study', text: words,
        ts: T, row_address: address(digit), history_id: `chat:${offset}`, history_position: { source: 'chat', offset } });
    const revised = 'The lantern study is ready for print.';
    rows = [saved('c', 31, revised), saved('d', 32, WORDS), saved('e', 33, WORDS)];
    await r.back();
    const twin = (digit) => r.nodes('.chat-bubble').find(node => node.dataset.rowAddress === address(digit));
    const earlier = twin('d'), held = twin('e');
    assert.ok(earlier && held && twin('c'));
    r.socket.fire('chat', frame('b'));
    const later = r.rows().find(node => node.dataset.pendingRow === key('b'));
    assert.ok(later?.isConnected, 'history already present but no identity join until the receipt');
    const button = document.createElement('button');
    held.appendChild(button);
    button.focus();

    r.socket.fire('chat_row_saved', receipt('b', 'd', 'chat:32'));
    r.socket.fire('chat_row_saved', receipt('h', 'e', 'chat:33'));
    r.socket.fire('chat_row_saved', receipt('a', 'f', 'chat:31'));  // the receipt names the earlier revision
    same(r.rows(revised), [first]);
    same([twin('c'), twin('d'), twin('e')], [first, earlier, held]);
    assert.deepEqual([later.isConnected, toLeave.isConnected, document.activeElement], [false, false, button]);
    assert.deepEqual([first.dataset.historyId, replyControls(first)], ['chat:31', 1]);
});

const revisedRow = words => ({ chat_id: 7, role: 'assistant', task_id: 'lantern-study', text: words, ts: T,
    row_address: address('c'), reply_author_label: 'Saved author', history_id: 'chat:31',
    history_position: { source: 'chat', offset: 31 } });

function simulatedSelection(doc) {
    let current = null;
    const makeRange = () => ({
        setStart(node, offset) { this.startContainer = node; this.startOffset = offset; },
        setEnd(node, offset) { this.endContainer = node; this.endOffset = offset; },
        get commonAncestorContainer() {
            assert.equal(this.startContainer, this.endContainer, 'the simulated range selects one text node');
            return this.startContainer;
        },
        get collapsed() { return this.startContainer === this.endContainer && this.startOffset === this.endOffset; },
        intersectsNode(node) { return node.contains(this.startContainer) || node.contains(this.endContainer); },
    });
    // The browser stops showing the native range when the shell covers the room. Its endpoints remain valid.
    const native = {
        get rangeCount() { return Number(!!current); },
        get isCollapsed() { return !current || current.collapsed; },
        get anchorNode() { return current?.startContainer; }, get anchorOffset() { return current?.startOffset; },
        get focusNode() { return current?.endContainer; }, get focusOffset() { return current?.endOffset; },
        getRangeAt: () => current, removeAllRanges() { current = null; }, addRange(range) { current = range; },
        setBaseAndExtent(start, from, end, to) {
            current = makeRange(); current.setStart(start, from); current.setEnd(end, to);
        },
    };
    doc.getSelection = () => native;
    doc.createRange = makeRange;
    return native;
}

for (const historyFirst of [false, true]) test(`the later text twin keeps a WebKit-style retained range on return (${historyFirst ? 'history' : 'live'} first)`, async (t) => {
    const saved = revisedRow(WORDS);
    let rows = historyFirst ? [saved] : [], selection;
    const r = room(t, { history: () => rows, configure(doc) { selection = simulatedSelection(doc); } });
    await settle();
    r.socket.fire('chat', frame('a'));
    if (!historyFirst) { r.away(); rows = [saved]; await r.back(); }
    const live = r.rows().find(node => node.dataset.pendingRow === key('a'));
    const replay = r.rows().find(node => node.dataset.rowAddress === saved.row_address);
    assert.ok(live && replay && live !== replay);
    const [held, spare] = historyFirst ? [live, replay] : [replay, live];
    const words = document.createTextNode(WORDS);
    held.querySelector('.message').append(words);
    selection.setBaseAndExtent(words, 4, words, 11);

    r.away(); selection.removeAllRanges();
    r.socket.fire('chat_row_saved', receipt('a', 'c', saved.history_id));
    await r.back(); // kept frames run before the shell returns the live range
    same(r.rows(), [held]);
    assert.equal(spare.isConnected, false);
    assert.ok(held.contains(words), 'both retained endpoints are on the original text node');
    r.restoreSelection();
    assert.deepEqual([selection.anchorNode, selection.anchorOffset, selection.focusOffset,
        held.dataset.historyId, held.dataset.rowAddress], [words, 4, 11, saved.history_id, saved.row_address]);
});

for (const first of ['history', 'pending']) test(`portal menu keeps its pending bubble, with full history (${first} first)`, async (t) => {
    const words = 'The final lantern caption.';
    const saved = [revisedRow(words)];
    let rows = first === 'history' ? saved : [];
    const r = room(t, { history: () => rows });
    await settle();
    r.socket.fire('chat', frame('a'));
    const [shown] = r.rows();
    const copy = shown.querySelector('.chat-message-copy');
    if (!rows.length) { r.away(); rows = saved; await r.back(); }
    const [twin] = r.rows(words);
    assert.ok(twin && twin !== shown);
    const portal = document.createElement('button');
    document.body.appendChild(portal);
    portal.focus();
    shown.dataset.rowMenuOpen = '1'; // the menu marks its anchor; its focused item is outside the feed
    r.socket.fire('chat_row_saved', { ...receipt('a', 'f', 'chat:31'), reply_author_label: 'Before the edit' });
    same(r.rows(words), [shown]);
    assert.equal(twin.isConnected, false);
    assert.equal(document.activeElement, portal);
    assert.equal(shown.querySelector('.chat-message-copy'), copy);
    assert.deepEqual([shown.dataset.rowAddress, shown.dataset.replyAuthor, shown.dataset.historyId,
        shown.dataset.historySource, shown.dataset.historyOffset, replyControls(shown)],
    [address('c'), 'Saved author', 'chat:31', 'chat', '31', 1]);
    r.away(); await r.back();
    same(r.rows(words), [shown]);
});

test('a selected pending bubble adopts history identity before repainting its selected words', async (t) => {
    let rows = [], selected = null;
    const events = new EventTarget(), prior = globalThis.getSelection;
    const r = room(t, { history: () => rows, configure(doc) {
        doc.addEventListener = events.addEventListener.bind(events);
        doc.removeEventListener = events.removeEventListener.bind(events);
        globalThis.getSelection = doc.getSelection = window.getSelection = () => selected;
    } });
    t.after(() => { if (prior) globalThis.getSelection = prior; else delete globalThis.getSelection; });
    await settle();
    r.socket.fire('chat', frame('a'));
    const [shown] = r.rows();
    const revised = 'The lantern is now published.';
    r.away(); rows = [revisedRow(revised)]; await r.back();
    const body = shown.querySelector('.message');
    const words = document.createTextNode(WORDS);
    body.append(words);
    const range = { collapsed: false, commonAncestorContainer: words, startContainer: words, endContainer: words, startOffset: 0, endOffset: 3,
        intersectsNode: node => node?.contains?.(words) || false };
    selected = { isCollapsed: false, rangeCount: 1, getRangeAt: () => range,
        anchorNode: words, focusNode: words, anchorOffset: 0, focusOffset: 3, setBaseAndExtent() {} };
    r.socket.fire('chat_row_saved', receipt('a', 'f', 'chat:31'));
    assert.equal(shown.dataset.historyId, 'chat:31');
    assert.equal(body.contains(words), true);
    assert.equal(says(body, revised), false);
    assert.equal(body.dataset.replyBody, undefined, 'old words cannot quote a passage in the newly saved text');
    selected = null;
    events.dispatchEvent(new Event('selectionchange'));
    same(r.rows(revised), [shown]);
});

test('held text twins gain their exact Reply before release, conformance to saved words after it', async (t) => {
    const events = new EventTarget();
    let rows = [], selection;
    const r = room(t, { history: () => rows, configure(doc) {
        selection = simulatedSelection(doc);
        doc.addEventListener = events.addEventListener.bind(events);
        doc.removeEventListener = events.removeEventListener.bind(events);
    } });
    await settle();
    r.socket.fire('chat', frame('a'));
    const [live] = r.rows();
    const revised = 'The lantern caption was revised.';
    r.away(); rows = [revisedRow(revised)]; await r.back();
    const [history] = r.rows(revised);
    const body = live.querySelector('.message'), words = document.createTextNode(WORDS);
    body.append(words);
    selection.setBaseAndExtent(words, 4, words, 11);
    history.dataset.rowMenuOpen = '1';
    const reads = r.reads(), saved = receipt('a', 'f', 'chat:31');
    r.socket.fire('chat_row_saved', saved);
    r.socket.fire('chat_row_saved', saved);
    assert.deepEqual([live.dataset.rowAddress, live.dataset.replyAuthor, replyControls(live), live.dataset.replyExcerptDisabled],
        [address('c'), 'Saved author', 1, '1']);
    assert.ok(live.isConnected && history.isConnected && body.contains(words));
    assert.deepEqual([selection.anchorNode, selection.anchorOffset, selection.focusOffset], [words, 4, 11]);

    delete history.dataset.rowMenuOpen;
    events.dispatchEvent(new Event('selectionchange'));
    assert.equal(history.isConnected, false);
    assert.ok(body.contains(words), 'retiring the other copy does not repaint a selection');
    selection.removeAllRanges(); events.dispatchEvent(new Event('selectionchange'));
    same(r.rows(revised), [live]);
    assert.equal(live.dataset.replyExcerptDisabled, undefined);
    assert.deepEqual(r.reads(), reads);
});

test('an injected user attachment’s portalled reader keeps its later history bubble at the save', async (t) => {
    // The older full-chat stub flattens attachment markup. Use the DOM double with actual nested cards and
    // run the production attachment and receipt controllers together over the two drawn copies.
    const r = installDomDouble(), { doc, el } = r;
    doc.parseHtml = true;
    const frames = frameQueue();
    doc.defaultView.requestAnimationFrame = frames.request;
    doc.defaultView.cancelAnimationFrame = frames.cancel;
    t.mock.method(globalThis, 'fetch', async () => new Response('Find the lantern on line two.'));
    const feed = el('div'), handlers = new Map(), write = mutate => mutate();
    doc.body.append(feed);
    const media = createChatMedia({ formatMsgTime: () => null, senderLabel: () => 'You' });
    const retire = node => { media.release(node); node.remove(); };
    const receipts = createRowReceipts({ messagesDiv: feed, chatId: 7, ws: {}, onWs: (key, fn) => handlers.set(key, fn),
        isMyThread: () => true, gone: () => false, withStableViewport: write, chatMedia: media, liveCardRecords: new Map(),
        replies: { stamp: (node, row) => { node.dataset.rowAddress = row.row_address; } }, rowMenu: {}, retire });
    t.after(() => { receipts.destroy(); media.destroy(); frames.drop(); r.restore(); });
    const caption = 'A file came with the note.', save = receipt('a', 'c', 'chat:31');
    const attachments = [{ name: 'lantern.txt', size: 33, kind: 'file', mime: 'text/plain', available: true,
        url: `/api/files/download?upload=${'1'.repeat(32)}_lantern.txt` }];
    const draw = (dataset, opts) => {
        const node = el('div', { className: 'chat-bubble user', dataset }, el('div', { className: 'message', text: caption }));
        assert.equal(media.mountAttachments(node, attachments, caption), true);
        feed.append(node);
        receipts.drew(node, [caption, 'user', false, T, false, opts]);
        return node;
    };
    const live = frame('a', { role: 'user', source: 'skill', content: caption, attachments });
    receipts.complete(live);
    const early = draw({ pendingRow: live.pending_row }, { reply: live });
    const later = draw({ rowAddress: save.row_address, historyId: save.stored_history_id },
        { historyId: save.stored_history_id, reply: { ...save, role: 'user', text: caption, history_id: save.stored_history_id } });
    const opener = later.querySelector('.chat-file-card');
    opener.click();
    const reader = doc.body.querySelector('.document-reader');
    assert.ok(reader?.isConnected && !feed.contains(reader), 'the actual attachment action opens a reader outside its bubble');
    await drain();
    const readerBody = reader.querySelector('.document-reader-body');
    readerBody.focus(); // native showModal takes focus off the opener
    readerBody.scrollTop = 28;
    handlers.get('chat_row_saved')(save);
    same(feed.children, [later]);
    assert.equal(early.isConnected, false);
    assert.deepEqual([doc.body.querySelector('.document-reader'), doc.activeElement, readerBody.scrollTop,
        later.querySelector('.chat-file-card'), later.dataset.rowAddress], [reader, readerBody, 28, opener, address('c')]);
});

const mpeg = frame('a', { type: 'video', mime: 'video/mpeg', caption: '', video_base64: 'bXBlZw==' });
const mpegFallback = '[Video: lantern.mpeg]';
for (const steps of ['LHS', 'LSH', 'HSL', 'SHL']) test(`uncaptioned live MPEG beats its history text fallback (${steps})`, async (t) => {
    let rows = [];
    const r = room(t, { history: () => rows });
    await settle();
    // history_deliveries supplies no msg_type for this stored row. Keep another row even with these words and address.
    const stored = revisedRow(mpegFallback), other = { ...stored, history_id: 'chat:32', history_position: { source: 'chat', offset: 32 } };
    const save = receipt('a', 'c', stored.history_id);
    let player, bubble;
    for (const step of steps) {
        if (step === 'L') {
            r.socket.fire('video', mpeg);
            [player] = r.nodes('video');
            bubble = r.nodes('.chat-bubble').find(node => node.contains(player));
            assert.ok(player?.isConnected && bubble && says(bubble, 'data:video/mpeg;base64,bXBlZw=='));
        } else if (step === 'S') r.socket.fire('chat_row_saved', save);
        else { r.away(); rows = [stored, other]; await r.back(); }
    }
    r.socket.fire('chat_row_saved', save);
    r.socket.fire('video', mpeg);
    r.away(); await r.back();
    same(r.nodes('video'), [player]);
    assert.deepEqual([bubble.dataset.rowAddress, bubble.dataset.historyId, bubble.dataset.storedHistoryId],
        [stored.row_address, stored.history_id, stored.history_id]);
    assert.deepEqual(r.rows(mpegFallback).map(node => node.dataset.historyId), [other.history_id]);
});

function mediaRoom(t, history) {
    const events = new EventTarget();
    const r = room(t, { history, configure(doc) {
        doc.addEventListener = events.addEventListener.bind(events);
        doc.removeEventListener = events.removeEventListener.bind(events);
    } });
    return { ...r, release: () => events.dispatchEvent(new Event('selectionchange')) };
}

const bubbleOf = (r, player) => r.nodes('.chat-bubble').find(node => node.contains(player));
const savedVideo = (caption, mime, url = '') => ({ ...revisedRow(caption), msg_type: 'video', caption, mime, download_url: url });
test('a held MPEG history text fallback leaves on release and its live player keeps the history locator', async (t) => {
    let rows = [];
    const r = mediaRoom(t, () => rows);
    await settle();
    r.socket.fire('video', mpeg);
    const [player] = r.nodes('video'), live = bubbleOf(r, player);
    r.away(); rows = [revisedRow(mpegFallback)]; await r.back();
    const [fallback] = r.rows(mpegFallback), reads = r.reads();
    fallback.dataset.rowMenuOpen = '1'; live.dataset.rowHeld = '1';
    r.socket.fire('chat_row_saved', receipt('a', 'c', 'chat:31'));
    assert.deepEqual([fallback.isConnected, live.dataset.rowAddress, player.isConnected], [true, address('c'), true]);
    delete fallback.dataset.rowMenuOpen; r.release();
    assert.equal(fallback.isConnected, false);
    same(r.nodes('video'), [player]);
    assert.deepEqual([live.dataset.historyId, live.dataset.rowHeld, r.reads()], ['chat:31', '1', reads]);
});

for (const order of ['live first', 'save before live', 'already-addressed live']) test(`a held MPEG caption cannot displace the sole payload (${order})`, async (t) => {
    const caption = 'Lantern, rotating slowly.';
    const stored = savedVideo(caption, mpeg.mime), save = receipt('a', 'c', stored.history_id);
    const liveFirst = order === 'live first';
    let rows = liveFirst ? [] : [stored];
    const r = mediaRoom(t, () => rows);
    const deliver = (identity = {}) => r.socket.fire('video', { ...mpeg, caption, ...identity });
    await settle();
    if (liveFirst) { deliver(); r.away(); rows = [stored]; await r.back(); }
    const fallback = r.rows(caption).find(node => !node.querySelector('video'));
    assert.ok(fallback);
    const portal = document.createElement('button');
    document.body.appendChild(portal); portal.focus();
    fallback.dataset.rowMenuOpen = '1';
    const reads = r.reads();
    if (order === 'save before live') r.socket.fire('chat_row_saved', save);
    if (!liveFirst) deliver(order === 'already-addressed live' ? { pending_row: undefined,
        row_address: save.row_address, stored_history_id: save.stored_history_id } : {});
    const [player] = r.nodes('video'), live = player && bubbleOf(r, player);
    assert.ok(player && live, 'the caption-only replay must never consume delivery of the bytes');
    Object.assign(player, { paused: false, currentTime: 4.25, pause() { this.paused = true; }, load() { this.currentTime = 0; } });
    if (liveFirst) {
        // The flat chat fixture neither evaluates :scope nor parses caption text into a node.
        const bodies = live.children.filter(node => node.classList.contains('message'));
        const query = live.querySelectorAll.bind(live);
        t.mock.method(live, 'querySelectorAll', selector => selector === ':scope > .message' ? bodies : query(selector));
        bodies[0].textContent = caption;
        r.socket.fire('chat_row_saved', save);
    }
    if (order !== 'already-addressed live') r.socket.fire('chat_row_saved', save);
    same(r.nodes('video'), [player]);
    assert.deepEqual([fallback.isConnected, live.dataset.rowAddress, fallback.dataset.rowAddress, document.activeElement],
        [true, stored.row_address, stored.row_address, portal]);
    for (const node of [live, fallback]) {
        assert.equal(node.querySelector('[data-reply-caption]').dataset.rowAddress, stored.row_address);
    }
    let downloaded;
    const createUrl = URL.createObjectURL;
    t.mock.method(URL, 'createObjectURL', blob => { downloaded = blob; return createUrl(blob); });
    const download = live.querySelector('[data-media-action="download"]');
    download.click(); await drain();
    assert.deepEqual([downloaded?.type, await downloaded?.text()], [mpeg.mime, 'mpeg']);

    delete fallback.dataset.rowMenuOpen;
    r.release();
    assert.equal(fallback.isConnected, false);
    same(r.nodes('video'), [player]);
    assert.equal(live.querySelector('[data-media-action="download"]'), download);
    assert.deepEqual([live.dataset.historyId, player.paused, player.currentTime, r.reads()], [stored.history_id, false, 4.25, reads]);
});

for (const liveHasBytes of [true, false]) test(`a receipt keeps ${liveHasBytes ? 'the active player' : 'the only saved player'}`, async (t) => {
    const caption = 'The lantern in amber.', url = `/api/tasks/lantern-study/artifacts/chat-media-${'a'.repeat(64)}.mp4`;
    const stored = savedVideo(caption, 'video/mp4', url);
    let rows = liveHasBytes ? [stored] : [];
    const r = mediaRoom(t, () => rows);
    await settle();
    r.socket.fire('video', { ...mpeg, mime: stored.mime, caption, video_base64: liveHasBytes ? 'YW1iZXI=' : '' });
    if (!liveHasBytes) { r.away(); rows = [stored]; await r.back(); }
    const live = r.rows(caption).find(node => node.dataset.pendingRow === mpeg.pending_row);
    const history = r.rows(caption).find(node => node.dataset.historyId === stored.history_id);
    const [keep, spare] = liveHasBytes ? [live, history] : [history, live], player = keep.querySelector('video');
    Object.assign(player, { paused: !liveHasBytes, currentTime: 2, pause() { this.paused = true; }, load() { this.currentTime = 0; } });
    const reads = r.reads();
    spare.dataset.rowMenuOpen = '1';
    r.socket.fire('chat_row_saved', receipt('a', 'c', stored.history_id));
    assert.deepEqual([live.isConnected, history.isConnected, live.dataset.rowAddress], [true, true, stored.row_address]);
    delete spare.dataset.rowMenuOpen; r.release();
    assert.equal(spare.isConnected, false);
    same(r.nodes('video'), [player]);
    assert.deepEqual([keep.dataset.historyId, player.paused, player.currentTime, r.reads()], [stored.history_id, !liveHasBytes, 2, reads]);
});

test('two rows kept away undrawn come back as two nodes; one narrow ask finds them unwritten; later receipts land once', async (t) => {
    const r = room(t);
    await settle();
    r.away();
    r.socket.fire('chat', frame('a'));
    r.socket.fire('chat', frame('b'));
    r.socket.fire('chat', { ...frame('z'), pending_row: undefined, content: 'An ordinary row away.' });
    assert.equal(r.rows().length, 0, 'away, nothing is drawn');
    await r.back();
    assert.equal(r.rows().length, 2);
    assert.equal(r.rows('An ordinary row away.').length, 0, 'away the room keeps only its rows yet to be written');
    assert.deepEqual(r.asked, [['7', key('a'), key('b')]], 'one request on return, for exactly what waits');
    const [first, second] = r.rows();
    r.socket.fire('chat_row_saved', receipt('b', 'd', 'chat:32'));
    r.socket.fire('chat_row_saved', receipt('a', 'c', 'chat:31'));
    same(r.rows(), [first, second]);
    assert.deepEqual([first.dataset.rowAddress, second.dataset.rowAddress], [address('c'), address('d')]);
    assert.deepEqual([replyControls(first), replyControls(second)], [1, 1]);
});

test('a living card takes its row in place after history sees it, with its own widget and focus', async (t) => {
    let rows = [];
    const r = room(t, { history: () => rows });
    await settle();
    const pending = { ...frame('a'), type: 'card', msg_type: 'card', fallback_text: WORDS,
        card: { card_id: 'card_lantern', kind: 'components', title: 'Lantern edit', revision: 1 } };
    r.socket.fire('card', pending);
    const [shown] = r.nodes('.chat-card-bubble');
    const card = shown.querySelector('.chat-card');
    assert.deepEqual([shown.dataset.pendingRow, shown.dataset.rowAddress, replyControls(shown)], [key('a'), undefined, 0]);

    r.away();
    rows = [{ ...pending, pending_row: undefined, text: 'The old lantern card.', history_id: 'chat:30', row_address: address('b'),
        history_position: { source: 'chat', offset: 30 } },
    { ...pending, pending_row: undefined, text: WORDS, history_id: 'chat:31', row_address: address('c'),
        history_position: { source: 'chat', offset: 31 } }];
    await r.back();
    same(r.nodes('.chat-card-bubble'), [shown]);
    assert.deepEqual([shown.dataset.historyId, shown.dataset.rowAddress, replyControls(shown)], [undefined, undefined, 0],
        'the card id and slot alone cannot confirm its pending publication');
    assert.ok(r.asked.length, 'history prompts an exact receipt lookup without waiting for the slow retry');
    assert.ok(r.asked.every(query => query.length === 2 && query[0] === '7' && query[1] === key('a')));
    const copies = () => r.nodes('[data-card-publication-copy]');
    assert.deepEqual(copies().map(node => [node.dataset.historyId, node.dataset.rowAddress, node.dataset.rowWords, replyControls(node)]),
        [['chat:30', address('b'), rows[0].text, 1], ['chat:31', address('c'), rows[1].text, 1]],
        'saved publications keep their own words and Reply while the widget waits');
    const [otherPublication] = copies();
    const editing = document.createElement('input');
    card.append(editing);
    editing.focus();
    r.socket.fire('chat_row_saved', receipt('a', 'c', 'chat:31'));
    same(r.nodes('.chat-card-bubble'), [shown]);
    assert.equal(shown.querySelector('.chat-card'), card);
    assert.equal(document.activeElement, editing);
    assert.deepEqual([shown.dataset.rowAddress, shown.dataset.historyId, shown.dataset.storedHistoryId, replyControls(shown)],
        [address('c'), 'chat:31', 'chat:31', 1]);
    same(copies(), [otherPublication]);
    assert.equal(otherPublication.dataset.rowAddress, address('b'), 'the other saved publication remains addressable');
});

test('history first: a live pending card cannot replace its editor, and a held fallback can wait for release', async (t) => {
    const pending = { ...frame('a'), type: 'card', msg_type: 'card', fallback_text: WORDS,
        card: { card_id: 'card_lantern', kind: 'components', title: 'Lantern edit', revision: 1 } };
    const saved = { ...pending, pending_row: undefined, text: WORDS, history_id: 'chat:31', row_address: address('c'),
        history_position: { source: 'chat', offset: 31 } };
    const events = new EventTarget();
    let selection;
    const r = room(t, { history: () => [saved], configure(doc) {
        selection = simulatedSelection(doc);
        doc.addEventListener = events.addEventListener.bind(events);
        doc.removeEventListener = events.removeEventListener.bind(events);
    } });
    await settle();
    const [editor] = r.nodes('.chat-card-bubble');
    const form = editor.querySelector('.chat-card');
    const input = document.createElement('input');
    form.append(input); input.value = 'Orange'; input.focus();

    r.socket.fire('card', pending);
    same(r.nodes('.chat-card-bubble'), [editor]);
    const [copy] = r.nodes('[data-card-publication-copy]');
    const words = document.createTextNode(WORDS);
    copy.querySelector('.message').append(words);
    selection.setBaseAndExtent(words, 4, words, 11);
    copy.dataset.rowMenuOpen = '1';
    assert.deepEqual([replyControls(editor), replyControls(copy), document.activeElement], [1, 0, input]);

    const save = receipt('a', 'c', 'chat:31'), reads = r.reads();
    r.socket.fire('chat_row_saved', save);
    r.socket.fire('chat_row_saved', save);
    assert.deepEqual([copy.isConnected, copy.dataset.rowAddress, replyControls(copy), document.activeElement, selection.anchorNode],
        [true, address('c'), 1, input, words]);
    selection.removeAllRanges(); events.dispatchEvent(new Event('selectionchange'));
    assert.ok(copy.isConnected, 'the open menu still holds its now-addressed row');
    delete copy.dataset.rowMenuOpen; events.dispatchEvent(new Event('selectionchange'));
    assert.deepEqual(r.nodes('[data-card-publication-copy]'), []);
    same(r.nodes('.chat-card-bubble'), [editor]);
    assert.deepEqual([editor.querySelector('.chat-card'), document.activeElement, input.value,
        editor.dataset.historyId, editor.dataset.rowAddress, replyControls(editor)], [form, input, 'Orange', 'chat:31', address('c'), 1]);
    assert.deepEqual(r.reads(), reads);
});

test('ordinary quiz history adopts the published row without replacing the form', async (t) => {
    let rows = [];
    const r = room(t, { history: () => rows });
    await settle();
    const ask = { ...frame('a'), type: 'quiz', pending_row: undefined, quiz_id: 'ask-lantern', state: 'open',
        options: [{ label: 'Keep' }, { label: 'Revise' }], question: 'Keep this lantern?' };
    r.socket.fire('quiz', ask);
    const [card] = r.nodes('.chat-quiz-card');
    const quizBubble = () => r.nodes('.chat-bubble').find((node) => node.contains(card));
    const shown = quizBubble();
    r.away();
    rows = [{ ...ask, msg_type: 'quiz', text: ask.question, row_address: address('c'), history_id: 'chat:31',
        quiz: { quiz_id: ask.quiz_id, question: ask.question, options: ask.options, state: 'open', state_verified: true } }];
    await r.back();
    same(r.nodes('.chat-quiz-card'), [card]);
    assert.equal(quizBubble(), shown);
    assert.deepEqual([card.dataset.state, shown.dataset.rowAddress, replyControls(shown), r.asked], ['open', address('c'), 1, []]);
});

// One room's receipts over stand-ins for chat.js's own parts, each keeping what it was asked to do. The room is 2.
function standIn(t, { answer = () => [], media = () => false, records = [], patchLine = () => {}, timelineText = false, retainedRanges } = {}) {
    const asked = [], signals = [], log = [], walks = { feed: 0, cards: 0 };
    const env = installDom(async (url, { signal } = {}) => {
        const pending = new URL(String(url), 'http://local').searchParams.getAll('pending');
        asked.push(pending);
        signals.push(signal);
        const body = await answer(pending);
        return { ok: true, status: 200, json: async () => body };
    }, { timelineText });
    const listeners = new Map();
    const ws = {
        paused: false, holding: false, foreign: false, scope: PREVIEW_SCOPE,
        foreignProfile() { return this.foreign; }, servingProfileScope() { return this.scope; },
        on(event, fn) {
            if (!listeners.has(event)) listeners.set(event, new Set());
            listeners.get(event).add(fn);
            return () => listeners.get(event).delete(fn);
        },
        emit: (event, msg) => [...(listeners.get(event) || [])].forEach((fn) => fn(msg)),
    };
    const feed = env.mount, query = feed.querySelectorAll.bind(feed);
    feed.querySelectorAll = selector => { walks.feed += 1; return query(selector); };
    const receipts = createRowReceipts({
        messagesDiv: feed, chatId: 2, ws,
        onWs: (event, fn) => ws.on(event, fn), isMyThread: (msg) => msg?.chat_id === 2, gone: () => false,
        withStableViewport: (mutate) => { log.push('write'); const changed = mutate(); log.push('written'); return changed; },
        replies: { stamp: (node, row) => { log.push(`stamp ${row.row_address}`); node.dataset.rowAddress = row.row_address; } },
        chatMedia: { confirmRow: (row) => { log.push('confirm'); return media(row); } },
        rowMenu: { refresh: () => log.push('refresh') },
        liveCardRecords: { get: () => records[0], values: () => { walks.cards += 1; return records.values(); } },
        patchTimelineItemAt: (item, record) => { log.push(`line ${item.replyAddress}`); patchLine(item, record); }, retainedRanges,
        adoptHistory: () => log.push('redraw'), retire: (node) => { log.push('leave'); node.remove(); },
    });
    t.after(() => { receipts.destroy(); restoreDom(env.prior); });
    const node = (digit, pending = key(digit, 2)) => {
        const shown = document.createElement('div');
        shown.dataset.pendingRow = pending;
        feed.appendChild(shown);
        receipts.drew(shown, []);
        return shown;
    };
    const unseen = (digit) => receipts.complete({ chat_id: 2, role: 'assistant', content: WORDS, ts: T, pending_row: key(digit, 2) });
    return { env, ws, receipts, asked, signals, log, walks, node, unseen };
}

test('a room with nothing waiting keeps no timer and walks nothing; each waiting row is asked about on its own turn', async (t) => {
    const written = new Map();
    const s = standIn(t, { answer: (keys) => ({ receipts: keys.filter((k) => written.has(k)).map((k) => written.get(k)),
        profile_scope: PREVIEW_SCOPE }) });
    const real = globalThis.setTimeout;
    let armed = 0;
    globalThis.setTimeout = (...args) => { armed += 1; return real(...args); };
    try {
        s.receipts.complete({ chat_id: 2, role: 'assistant', content: 'Plain words', ts: T });
        s.receipts.complete({ chat_id: 2, role: 'assistant', content: 'Saved words', ts: T, row_address: address('e', 2) });
        s.receipts.complete({ chat_id: 3, role: 'assistant', content: WORDS, ts: T, pending_row: key('a', 3) });
        s.ws.emit('open', {});
        s.receipts.shown();
    } finally { globalThis.setTimeout = real; }
    assert.deepEqual([armed, s.asked, s.walks], [0, [], { feed: 0, cards: 0 }], 'a healthy room costs nothing');

    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const at = async (ms) => { t.mock.timers.tick(ms); await drain(); };
    const a = key('a', 2), b = key('b', 2), c = key('c', 2);
    s.node('a');
    s.unseen('a');
    await at(5_999);
    assert.deepEqual(s.asked, []);
    await at(1);                                  // 6 s
    assert.deepEqual(s.asked, [[a]]);
    await at(1_000);                              // 7 s: another row
    s.node('b');
    s.unseen('b');
    await at(6_000);                              // 13 s: its own first turn, alone
    await at(2_000);                              // 15 s: the first one's second
    assert.deepEqual(s.asked, [[a], [b], [a]], 'one row neither hurries nor waits for another');

    // Written after its first empty answer, with no socket frame and no reconnect: its next turn finds it.
    written.set(b, receipt('b', 'd', 'chat:32', { room: 2 }));
    await at(7_000);                              // 22 s, 7 s after the write
    assert.deepEqual(s.asked.at(-1), [b]);
    assert.ok(s.log.includes(`stamp ${address('d', 2)}`));

    // Each ask answers before the next is armed: the clock moves in steps no longer than its longest pause.
    for (let step = 0; step < 20; step += 1) await at(15_000);
    assert.equal(s.asked.filter((keys) => keys.includes(a)).length, 8, 'a row never written is asked about a bounded number of times');
    const before = s.asked.length;
    const current = s.node('c');
    s.unseen('c');
    await at(6_000);
    assert.deepEqual(s.asked.slice(before), [[c]], 'a later row revives no finished series');
    s.receipts.shown();
    s.ws.emit('open', {});
    await at(0);
    assert.deepEqual(s.asked.slice(before), [[c]], 'repeated returns do not restart the series');
    const related = [{ history_id: 'chat:31', row_address: address('e', 2) }];
    s.receipts.readHistory([{ history_id: 'progress:31', row_address: address('e', 2) },
        { history_id: 'chat:32', row_address: address('e', 3) }]);
    await at(0);
    assert.deepEqual(s.asked.slice(before), [[c]], 'another room or stream cannot revive it');
    s.receipts.readHistory(related);
    await at(0);
    assert.deepEqual(s.asked.slice(before), [[c], [a]], 'new history at the physical slot permits one opaque lookup');
    s.receipts.readHistory(related);
    s.receipts.checkPending(current);
    await at(0);
    assert.deepEqual(s.asked.slice(before), [[c], [a], [c]], 'the same page does not re-arm another row');
    const gone = s.node('d');
    s.unseen('d');
    s.receipts.released(gone);
    gone.remove();
    s.unseen('z'); // dropped / never mounted
    written.set(a, receipt('a', 'e', 'chat:31', { room: 2 }));
    s.receipts.checkPending(s.env.mount.children[0]);
    await at(0);
    assert.deepEqual(s.asked.at(-1), [a]);
    assert.equal(s.env.mount.children[0].dataset.rowAddress, address('e', 2), 'the gesture heals even after exhaustion');
    await at(15_000);
    assert.equal(s.asked.some(keys => keys.includes(key('d', 2)) || keys.includes(key('z', 2))), false);
});

test('history seen during the last ordinary lookup allows one follow-up to its empty answer', async (t) => {
    const empty = { receipts: [], profile_scope: PREVIEW_SCOPE }, gates = [];
    let attempts = 0;
    const s = standIn(t, { answer: () => ++attempts < 8 ? empty : new Promise(resolve => gates.push(resolve)) });
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const at = async (ms) => { t.mock.timers.tick(ms); await drain(); };
    const a = key('a', 2), shown = s.node('a');
    s.unseen('a');
    for (const ms of [6_000, 9_000, 12_000, 15_000, 15_000, 15_000, 15_000, 15_000]) await at(ms);
    assert.deepEqual([s.asked.length, gates.length], [8, 1]);

    const related = [{ history_id: 'chat:31', row_address: address('e', 2) }];
    s.receipts.readHistory(related);
    await at(0);
    assert.deepEqual([s.asked.length, s.signals.at(-1).aborted, shown.dataset.rowAddress], [8, false, undefined]);
    gates.shift()(empty);
    await drain();
    await at(0);
    assert.deepEqual([s.asked.length, s.asked.at(-1), gates.length], [9, [a], 1]);
    s.receipts.readHistory(related);
    gates.shift()(empty);
    await drain();
    await at(30_000);
    assert.deepEqual([s.asked.length, shown.dataset.rowAddress], [9, undefined], 'the same page spends no extra lookup or address');
});

test('an answer that comes after the room left, hid or changed profile applies nothing; back, it asks at once and applies', async (t) => {
    const cases = {
        left: [(ws, receipts) => { ws.paused = true; receipts.suspend(); }, (ws) => { ws.paused = false; ws.emit('open', {}); }],
        hidden: [(ws, receipts) => { ws.holding = true; receipts.suspend(); }, (ws, receipts) => { ws.holding = false; receipts.shown(); }],
        foreign: [(ws) => { ws.foreign = true; }, (ws, receipts) => { ws.foreign = false; receipts.shown(); }],
        // The serving profile changed while its request was out: the room is still shown, its answer is not its own.
        'another serving profile': [(ws) => { ws.scope = 'fedcba9876543210'; }, (ws) => { ws.scope = PREVIEW_SCOPE; ws.emit('open', {}); }],
        'socket closed before its next profile proof': [(ws) => { ws.scope = ''; ws.emit('close'); ws.emit('open', {}); },
            (ws) => { ws.scope = PREVIEW_SCOPE; ws.emit('connection_profile', {}); }],
    };
    for (const [name, [leave, back]] of Object.entries(cases)) await t.test(name, async (st) => {
        const gates = [];
        const s = standIn(st, { answer: () => new Promise((resolve) => gates.push(() => resolve({
            receipts: [receipt('a', 'c', 'chat:31', { room: 2 })], profile_scope: PREVIEW_SCOPE }))) });
        st.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
        const at = async (ms) => { st.mock.timers.tick(ms); await drain(); };
        const shown = s.node('a');
        s.unseen('a');
        await at(6_000);
        assert.equal(gates.length, 1, 'its request is out');
        leave(s.ws, s.receipts);
        if (name !== 'foreign' && name !== 'another serving profile') assert.equal(s.signals[0].aborted, true);
        gates.shift()();
        await drain();
        assert.deepEqual([shown.dataset.rowAddress, s.walks.cards], [undefined, 0], 'its answer applies nothing');
        if (name !== 'another serving profile') {
            await at(600_000);
            assert.equal(gates.length, 0, 'and nothing is asked meanwhile');
        }
        back(s.ws, s.receipts);
        await at(0);
        assert.equal(gates.length, 1, 'back, it asks at once');
        gates.shift()();
        await drain();
        assert.equal(shown.dataset.rowAddress, address('c', 2));
    });
});

test('a requested cross-room address still needs the HTTP response’s serving profile', async (t) => {
    let profile_scope = 'fedcba9876543210';
    const save = receipt('a', 'c', 'progress:31', { room: 1, kind: 'progress' });
    const s = standIn(t, { answer: () => ({ receipts: [save], profile_scope }) });
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
    const at = async (ms) => { t.mock.timers.tick(ms); await drain(); };
    const shown = s.node('a', save.pending_row);
    s.receipts.complete({ chat_id: 2, pending_row: save.pending_row });
    await at(6_000);
    assert.deepEqual([s.asked, shown.dataset.rowAddress], [[[save.pending_row]], undefined]);
    profile_scope = PREVIEW_SCOPE;
    await at(9_000);
    assert.deepEqual([s.asked.length, shown.dataset.rowAddress], [2, save.row_address]);
});

test('a receipt opens its viewport write before media confirms; focus stays; the menu refreshes only after a change', (t) => {
    const s = standIn(t, { media: (row) => { other.focus(); return row.pending_row === key('m', 2); } });
    const input = document.createElement('textarea');
    const other = document.createElement('button');
    s.env.mount.appendChild(input);
    s.env.mount.appendChild(other);
    input.focus();
    // Ordering at the boundary of chat.js and media. The living-card consumer is exercised separately.
    s.unseen('m');
    s.ws.emit('chat_row_saved', receipt('m', 'n', 'chat:51', { room: 2 }));
    assert.deepEqual(s.log, ['write', 'confirm', 'written', 'refresh']);
    assert.equal(document.activeElement, input, 'the focused control keeps focus');
    // A text row: stamped inside the same write.
    s.log.length = 0;
    s.node('a');
    s.ws.emit('chat_row_saved', receipt('a', 'c', '', { room: 2 }));
    assert.deepEqual(s.log, ['write', 'confirm', `stamp ${address('c', 2)}`, 'written', 'refresh']);
    // A receipt nobody here shows changes nothing; another room's is not heard at all.
    s.log.length = 0;
    s.ws.emit('chat_row_saved', receipt('x', 'y', 'chat:52', { room: 2 }));
    s.ws.emit('chat_row_saved', receipt('x', 'y', 'chat:52', { room: 3 }));
    s.ws.emit('chat_row_saved', { ...receipt('x', 'y', 'chat:52', { room: 2 }), pending_row: address('x', 2) });
    assert.deepEqual(s.log, ['write', 'confirm', 'written']);
});

for (const historyFirst of [true, false]) test(`card lines of the same words join by their own rows (${historyFirst ? 'history' : 'receipt'} first)`, (t) => {
    const record = { items: [] };
    const s = standIn(t, { records: [record] });
    const words = 'Checking the lantern';
    const summary = (digit) => ({ phase: 'working', headline: words, fullHeadline: words, body: '', dedupeKey: `progress:${words}`,
        replyAddress: '', replyRole: 'assistant', pendingRow: digit ? key(digit, 2, 'progress') : '' });
    const put = (into, digit, ts = '10:00') => updateLiveTimelineItem(into, summary(digit),
        { ts, rawTs: T, syntheticKey: `progress:${words}`, headline: words, inPlaceByKey: false });
    put(record, 'a');
    put(record, 'b', '10:01');
    put(record, 'a', '10:02');
    assert.deepEqual(record.items.map((item) => [item.pendingRow, item.count]),
        [[key('a', 2, 'progress'), 1], [key('b', 2, 'progress'), 1]]);
    const plain = { items: [] };
    put(plain, '');
    put(plain, '', '10:01');
    assert.equal(plain.items.length, 1, 'a line of no row to write repeats as before');

    const [first, second] = record.items;
    const firstLine = first.lineKey;
    const saved = { chat_id: 2, history_id: 'progress:31', ts: T, row_address: address('c', 2),
        history_position: { source: 'progress', offset: 31 } };
    if (historyFirst) {
        mergeHistoricalTimelineItem(record, { ...summary(''), replyAddress: saved.row_address }, saved, '10:00');
        assert.equal(record.items.length, 3, 'history draws its own line');
        assert.deepEqual([first.replyAddress, second.replyAddress], ['', ''], 'no line takes a saved row by its words and time');
    }

    s.ws.emit('chat_row_saved', receipt('a', 'c', 'progress:31', { room: 2, kind: 'progress' }));
    same(record.items, [first, second]);  // the copy leaves; the line shown first stays
    assert.deepEqual([first.replyAddress, first.historyId, first.lineKey, first.pendingRow],
        [address('c', 2), historyFirst ? 'progress:31' : undefined, firstLine, key('a', 2, 'progress')]);
    s.ws.emit('chat_row_saved', { ...receipt('b', 'd', 'progress:32', { room: 2, kind: 'progress' }),
        reply_author_label: 'System narrator', reply_author_default: true });
    assert.deepEqual([second.replyAddress, second.pendingRow, second.replyAuthorLabel, second.replyAuthorDefault],
        [address('d', 2), key('b', 2, 'progress'), 'System narrator', true]);
    const later = { ...saved, history_id: 'progress:32', row_address: address('d', 2),
        history_position: { source: 'progress', offset: 32 } };
    mergeHistoricalTimelineItem(record, { ...summary(''), replyAddress: later.row_address }, later, '10:00');
    if (!historyFirst) mergeHistoricalTimelineItem(record, { ...summary(''), replyAddress: saved.row_address }, saved, '10:00');
    put(record, 'b', '10:02');
    same(record.items, [first, second]);
    assert.deepEqual([first.replyAddress, second.replyAddress, first.historyId, second.historyId, second.count],
        [address('c', 2), address('d', 2), 'progress:31', 'progress:32', 1]);
    assert.deepEqual(s.log.filter((entry) => entry.startsWith('line')), [`line ${address('c', 2)}`, `line ${address('d', 2)}`]);
});

test('merging a progress line keeps a focused saved line and the duplicate’s disclosure, and refreshes the count', (t) => {
    const record = { items: [], expandedLineKeys: new Set() };
    const renderer = createLiveCardTimelineRenderer({ withStableViewport: fn => fn(), buildTimelineItemHtml });
    const s = standIn(t, { records: [record], patchLine: renderer.patchTimelineItemAt, timelineText: true });
    record.root = document.createElement('div');
    record.timelineEl = document.createElement('div');
    record.countEl = document.createElement('span');
    record.root.append(record.timelineEl, record.countEl);
    s.env.mount.append(record.root);
    record.root.dataset.expanded = '1';
    const addressKey = address('z', 2);
    const detail = { body: 'Preview', fullBody: 'Full observation', bodyFormat: 'text' };
    record.items.push({ ...detail, lineKey: 'live', pendingRow: key('a', 2, 'progress'), headline: 'Draft' },
        { ...detail, lineKey: 'saved', historyId: 'progress:1', replyAddress: addressKey, replyRole: 'system', headline: 'Saved' });
    record.expandedLineKeys.add('live');
    renderer.renderLiveCardTimeline(record);
    updateLiveCardCount(record);
    const [pending, saved] = record.timelineEl.children;
    assert.equal(record.countEl.textContent, '2 notes');
    assert.deepEqual([pending.dataset.expanded, saved.dataset.expanded], ['1', '0']);
    const button = saved.querySelector('.chat-live-line-toggle');
    assert.ok(button?.isConnected, 'the saved row has a disclosure control in the mounted timeline');
    button.focus();
    assert.equal(document.activeElement, button);
    s.ws.emit('chat_row_saved', receipt('a', 'y', 'progress:1', { room: 2, kind: 'progress' }));
    same(record.timelineEl.children, [saved]);
    assert.equal(pending.isConnected, false);
    assert.equal(document.activeElement, button);
    assert.deepEqual([...record.expandedLineKeys], ['saved']);
    assert.equal(button.getAttribute('aria-expanded'), 'true');
    assert.deepEqual([record.countEl.textContent, record.countEl.hidden], ['', true]);
    assert.deepEqual(record.items.map(x => [x.replyAddress, x.replyRole, x.headline, x.pendingRow]),
        [[addressKey, 'system', 'Saved', key('a', 2, 'progress')]]);
});

test('held progress twins keep both line nodes but the pending menu gains its exact Reply', (t) => {
    const events = new EventTarget(), record = { items: [], expandedLineKeys: new Set() };
    const renderer = createLiveCardTimelineRenderer({ withStableViewport: fn => fn(), buildTimelineItemHtml });
    const s = standIn(t, { records: [record], patchLine: renderer.patchTimelineItemAt, timelineText: true });
    document.addEventListener = events.addEventListener.bind(events);
    document.removeEventListener = events.removeEventListener.bind(events);
    record.root = document.createElement('div'); record.root.dataset.expanded = '1';
    record.timelineEl = document.createElement('div'); record.root.append(record.timelineEl); s.env.mount.append(record.root);
    const exact = address('c', 2), pendingRow = key('a', 2, 'progress'), id = 'progress:31';
    record.items.push({ lineKey: 'live', pendingRow, headline: 'Checking the lantern', replyRole: 'system' },
        { lineKey: 'saved', historyId: id, replyAddress: exact, replyWords: 'Checked the lantern', replyRole: 'system', headline: 'Checked the lantern' });
    renderer.renderLiveCardTimeline(record);
    const [pending, saved] = record.timelineEl.children;
    pending.dataset.rowMenuOpen = '1';
    saved.dataset.rowHeld = '1';
    const proof = receipt('a', 'c', id, { room: 2, kind: 'progress' });
    s.ws.emit('chat_row_saved', proof);
    s.ws.emit('chat_row_saved', proof);
    same(record.timelineEl.children, [pending, saved]);
    assert.deepEqual([pending.dataset.rowAddress, pending.dataset.rowWords, s.log.filter(entry => entry === 'refresh').length],
        [exact, 'Checked the lantern', 1]);
    assert.deepEqual(s.asked, []);
    delete pending.dataset.rowMenuOpen;
    events.dispatchEvent(new Event('selectionchange'));
    same(record.timelineEl.children, [saved]);
    assert.deepEqual([record.items[0].historyId, saved.dataset.rowAddress, s.asked.length], [id, exact, 0]);
});

for (const historyFirst of [false, true]) test(`a retained-only range holds the later timeline node (${historyFirst ? 'history' : 'live'} first)`, (t) => {
    let retained;
    const record = { items: [], expandedLineKeys: new Set() };
    const renderer = createLiveCardTimelineRenderer({ withStableViewport: fn => fn(), buildTimelineItemHtml,
        retainedRanges: () => retained });
    const s = standIn(t, { records: [record], patchLine: renderer.patchTimelineItemAt, timelineText: true,
        retainedRanges: () => retained });
    const selection = simulatedSelection(document);
    record.root = document.createElement('div'); record.root.dataset.expanded = '1';
    record.timelineEl = document.createElement('div'); record.root.append(record.timelineEl); s.env.mount.append(record.root);
    const pending = { lineKey: 'live', pendingRow: key('a', 2, 'progress'), replyRole: 'system', headline: WORDS,
        fullRef: 'lantern-study', fullField: 'schedule_report', cardRowRevision: 3, fetchedFull: 'Complete report',
        fetchedCause: { reason_code: 'first' }, fetchedCauseBasis: { reason_code: 'basis' } };
    const saved = { lineKey: 'saved', sourceHistoryId: 'progress:1', sourceHistoryRevision: 3, cardRowRevision: 3,
        replyAddress: address('y', 2), replyRole: 'system', headline: WORDS, fullRef: 'lantern-study', fullField: 'schedule_report',
        replyAuthorLabel: historyFirst ? 'Archived label' : '', replyAuthorDefault: undefined, fetchedFull: undefined };
    record.items.push(...(historyFirst ? [saved, pending] : [pending, saved]));
    renderer.renderLiveCardTimeline(record);
    const [first, held] = record.timelineEl.children;
    const walker = document.createTreeWalker(held);
    let words = walker.nextNode();
    while (words && !words.data.includes(WORDS)) words = walker.nextNode();
    assert.ok(words, 'the retained endpoints belong to the generated line, not an extra fixture node');
    retained = [[words, 4, words, 11]];
    assert.equal(selection.rangeCount, 0);
    s.ws.emit('chat_row_saved', receipt('a', 'c', 'progress:1', { room: 2, kind: 'progress' }));
    same(record.timelineEl.children, [held]);
    assert.equal(first.isConnected, false);
    assert.ok(held.contains(words));
    const [kept] = record.items;
    assert.deepEqual([kept.replyAddress, kept.sourceHistoryId, kept.storedHistoryId, kept.replyAuthorLabel, kept.fetchedFull,
        kept.fetchedCause, kept.fetchedCauseBasis], [address('y', 2), 'progress:1', 'progress:1',
        historyFirst ? 'Archived label' : 'Ouroboros', 'Complete report', { reason_code: 'first' }, { reason_code: 'basis' }]);
});

test('a timeline receipt neither joins a stale projected source nor carries output read through a different field', (t) => {
    const pending = { lineKey: 'live', pendingRow: key('a', 2, 'progress'), cardRowRevision: 4,
        fullRef: 'lantern-study', fullField: 'schedule_report', fetchedFull: 'Report for a different field',
        fetchedCause: { reason_code: 'different' } };
    const stale = { lineKey: 'stale', sourceHistoryId: 'progress:3', sourceHistoryRevision: 3,
        cardRowRevision: 4, replyAddress: address('c', 2), replyAuthorLabel: 'Older source' };
    const saved = { lineKey: 'saved', sourceHistoryId: 'progress:3', sourceHistoryRevision: 4, cardRowRevision: 4,
        replyAddress: address('c', 2), fullRef: 'lantern-study', fullField: 'candidate_remainder' };
    const record = { items: [pending, stale, saved] };
    const s = standIn(t, { records: [record] });
    s.ws.emit('chat_row_saved', receipt('a', 'c', 'progress:3', { room: 2, kind: 'progress' }));
    same(record.items, [pending, stale]);
    assert.deepEqual([pending.fullField, pending.fetchedFull, pending.fetchedCause, pending.replyAuthorLabel],
        ['candidate_remainder', undefined, undefined, 'Ouroboros']);
});

test('an older placed revision does not put its locator on a different saved version', () => {
    const item = { lineKey: 'current', dedupeKey: 'cardrow|stop', cardRowRevision: 2, storedHistoryId: 'progress:2',
        replyAddress: address('b', 2), replyRole: 'system', headline: 'Stopped' };
    const record = { items: [item] };
    const history = (revision, digit, headline) => {
        const row_address = address(digit, 2);
        return mergeHistoricalTimelineItem(record, { ...item, cardRowRevision: revision, replyAddress: row_address, headline },
            { history_id: `progress:${revision}`, row_address, ts: T, history_position: { source: 'progress', offset: revision } }, '10:00');
    };
    assert.equal(history(1, 'a', 'Stopping'), false);
    assert.deepEqual([item.sourceHistoryId, item.replyAddress, item.headline], [undefined, address('b', 2), 'Stopped']);
    assert.equal(history(2, 'b', 'Stopped'), true);
    same(record.items, [item]);
    assert.deepEqual([item.sourceHistoryId, item.historyPosition.offset], ['progress:2', 2]);
});

test('a service stop taking its own address no longer exposes the older revision’s history locator', (t) => {
    const item = { lineKey: 'current', dedupeKey: 'cardrow|stop', cardRowRevision: 2, pendingRow: key('a', 2, 'progress'),
        sourceHistoryId: 'progress:1', sourceHistoryRevision: 1, historyPosition: { source: 'progress', offset: 1 } };
    const record = { items: [item] };
    const s = standIn(t, { records: [record] });
    s.ws.emit('chat_row_saved', receipt('a', 'b', 'progress:2', { room: 2, kind: 'progress' }));
    same(record.items, [item]);
    assert.deepEqual([item.replyAddress, item.storedHistoryId, item.sourceHistoryId, item.sourceHistoryRevision, item.historyPosition],
        [address('b', 2), 'progress:2', undefined, undefined, undefined]);
});

test('away, a room keeps only its rows yet to be written and their receipts; a hidden window\'s keeping narrows to them', () => {
    const listeners = new Map();
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => true, send: () => ({ status: 'sent' }), ws: { readyState: 1 }, servingProfileScope: () => PREVIEW_SCOPE,
    };
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'chat_row_saved', 'outbound_sent', 'open', 'close']) socket.on(event, (msg) => heard.push([event, msg?.n ?? '']));
    const admits = (event, msg) => (event === 'chat_row_saved' ? true : Boolean(msg?.pending_row));
    socket.pause(admits);
    ws.emit('chat', { n: 1, pending_row: key('a') });
    ws.emit('chat', { n: 2 });
    ws.emit('chat_row_saved', { n: 3 });
    ws.emit('outbound_sent', { n: 4 });
    ws.emit('chat', { n: 5, role: 'user' });
    assert.deepEqual(heard, [['outbound_sent', 4], ['chat', 5]], 'away, only its sends\' custody is heard at once');
    socket.resume();
    assert.deepEqual(heard.slice(2), [], 'the room replays on show, not merely on reattachment');
    socket.release(true);  // a Project owes history for what it did not keep
    assert.deepEqual(heard.slice(2), [['chat', 1], ['chat_row_saved', 3], ['open', '']],
        'back, what it kept in order, then the open its return reads by');

    heard.length = 0;
    socket.hold();
    ws.emit('chat', { n: 6 });
    socket.pause(admits);
    ws.emit('chat', { n: 7 });
    ws.emit('chat', { n: 8, pending_row: key('b') });
    socket.hold();  // back in the room but still in a hidden window: resume ordinary admission
    socket.resume();
    ws.emit('chat', { n: 9 });
    assert.deepEqual(heard, []);
    socket.release(true);
    assert.deepEqual(heard, [['chat', 6], ['chat', 8], ['chat', 9], ['open', '']], 'admission changes without losing the hold');

    heard.length = 0;
    socket.pause();
    ws.emit('chat', { n: 9, pending_row: key('c') });
    socket.resume();
    assert.deepEqual(heard, [['open', '']], 'a plain pause keeps nothing, as before');
});
