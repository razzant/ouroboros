import assert from 'node:assert/strict';
import test, { describe } from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { installDom, nextFrame, restoreDom, ElementStub, PREVIEW_SCOPE, toastMessages, walkCard } from './chat_dom_fixture.js';
import { socketListeners } from './helpers/socket_listeners.js';
import { previewEntryKey, PREVIEW_FAMILY, PREVIEW_KEY, PREVIEW_RECORD } from '../modules/chat_preview.js';
import { roomSocket } from '../modules/room_retire.js';
import { projection, room, work } from './work_fixture.js';

const TS = '2026-09-12T12:00:00.000Z';
const row = (id, text, extra = {}) => ({
    role: 'assistant', text, ts: TS, history_id: id,
    history_position: { source: 'chat:rotation-1', offset: Number(id.split(':').at(-1)) || 0 },
    ...extra,
});
const page = (messages, cursor = 'page:recent', next = null) => ({
    messages, page_cursor: cursor, next_cursor: next, has_more: next !== null,
    window: { complete: next === null, truncated_by: next ? ['quota'] : [] },
});

// `seed` runs on the fresh document before the room exists (this origin's saved preview); a response may be a promise
// the test settles, or `{ httpStatus, body }` for a refused read.
function fixture(t, initial = page([]), fetchPage = null, {
    seed = null, canShowSavedProfile = () => true, chatId = 2, projectId = '', asPanel = true, dom, readTask,
} = {}) {
    let response = initial, revision = 0;
    const calls = [], urls = [], handlers = socketListeners();
    const { prior, mount } = installDom(async (url, init) => {
        if (String(url).startsWith('/api/chat/history')) {
            const cursor = new URL(String(url), 'http://local').searchParams.get('cursor');
            calls.push(cursor);
            urls.push(new URL(String(url), 'http://local'));
            const data = cursor && fetchPage ? await fetchPage(cursor, init) : await response;
            if (data?.httpStatus) return { ok: false, status: data.httpStatus, json: async () => data.body };
            return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, ...data }) };
        }
        if (readTask && String(url).startsWith('/api/tasks/')) return readTask(String(url));
        return { ok: true, json: async () => ({ active_direct_turns: [] }) };
    }, dom);
    seed?.();
    const priorSocket = globalThis.WebSocket;
    globalThis.WebSocket = { OPEN: 1 };
    const instance = createChatInstance({
        // The room's view of the page socket, as app.js gives Main and every Project (a bare page socket hid #4149's gap).
        ws: roomSocket({ on: handlers.on,
            isConnected: () => true, canShowSavedProfile, send() {} }),
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
        chatId, projectId, idPrefix: 'chat', mountEl: mount, asPanel,
    });
    t.after(() => { instance.destroy(); restoreDom(prior); globalThis.WebSocket = priorSocket; });
    const messages = globalThis.document.byId.get('chat-messages');
    return {
        instance, calls, urls, messages,
        bubbles: () => messages.children.filter((node) => node.classList.contains('chat-bubble')
            && !node.classList.contains('typing-bubble') && node.dataset.ephemeral !== '1'),
        emit: (message) => handlers.get('chat')({ chat_id: chatId, ...message }),
        emitLog: (data) => handlers.get('log')({ chat_id: 2, data }),
        emitQuizState: (message) => handlers.get('quiz_state')(message),
        reconnect: (flags = {}) => handlers.get('open')({ previouslyConnected: true, ...flags }),
        disconnect: () => handlers.get('close')(),
        // The current socket's first frame names its serving profile (ws.js `connection_profile`).
        proveProfile: () => handlers.get('connection_profile')({ type: 'connection_profile', profile_scope: PREVIEW_SCOPE }),
        respond: next => { response = next; },
        async refresh(next = response) {
            response = next;
            const result = await instance.refreshHistory({ revision: ++revision });
            assert.equal(result.painted, true, 'the readable response reaches paint ACK independently of navigation');
        },
        async clickOlder() {
            const button = messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
            assert.equal(button.hidden, false);
            for (const handler of button.listeners.get('click')) await handler({ target: button });
        },
    };
}

// Edge navigation is bound to the real `scroll` event and starts its reads
// without returning a promise, so a test dispatches the event and then lets the
// fetch chain drain until it stops asking for pages.
async function scrollEdge(f, scrollTop = 0) {
    f.messages.scrollTop = scrollTop;
    for (const handler of f.messages.listeners.get('wheel')) handler({ type: 'wheel', deltaY: scrollTop ? 1 : -1 });
    for (const handler of f.messages.listeners.get('scroll')) handler({});
    for (let n = 0, spent = -1; spent !== f.calls.length && n < 40; n += 1) {
        spent = f.calls.length;
        await new Promise(resolve => setTimeout(resolve, 0));
    }
}

// Reading protection pins any row the reader can see; park every history row
// off-screen so the page budget, not the viewport, decides what is released.
function offScreen(t) {
    const oldRect = ElementStub.prototype.getBoundingClientRect;
    ElementStub.prototype.getBoundingClientRect = function () {
        return this.dataset.historyId
            ? { top: 1000, bottom: 1020, left: 0, right: 100, width: 100, height: 20 }
            : oldRect.call(this);
    };
    t.after(() => { ElementStub.prototype.getBoundingClientRect = oldRect; });
}

// The reader turned back into history: an upward wheel away from the top edge.
function readUp(f, top = 400) {
    f.messages.scrollTop = top;
    for (const handler of f.messages.listeners.get('wheel')) handler({ type: 'wheel', deltaY: -1, target: f.messages, timeStamp: 0 });
}

function recordRenderedMarkup(t) {
    const query = ElementStub.prototype.querySelector;
    ElementStub.prototype.querySelector = function (selector) {
        const direct = query.call(this, selector);
        if (direct) return direct;
        for (const child of this.children) { const found = child.querySelector(selector); if (found) return found; }
        return null;
    };
    t.after(() => { ElementStub.prototype.querySelector = query; });
    const descriptor = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML'), markup = [];
    Object.defineProperty(ElementStub.prototype, 'innerHTML', { ...descriptor,
        set(value) { markup.push(String(value)); descriptor.set.call(this, value); } });
    t.after(() => Object.defineProperty(ElementStub.prototype, 'innerHTML', descriptor));
    return markup;
}

// This room's rows in this origin's saved preview (chat_preview.js): Project chat 2 under the document's proven profile.
const PREVIEW_ROOM = previewEntryKey(PREVIEW_SCOPE, [2, '']);
const savedRows = () => JSON.parse(localStorage.getItem(PREVIEW_ROOM) || '{"rows":[]}').rows;
const savedTexts = () => savedRows().map((item) => item.text);
// Every key of the saved preview this origin holds (the record and each room's entry), as stored.
const savedStore = () => JSON.stringify([...localStorage.values].filter(([key]) => key.startsWith(PREVIEW_FAMILY)));
const settle = async (check = () => false) => {
    for (let n = 0; n < 80 && !check(); n += 1) await new Promise((resolve) => setTimeout(resolve, 0));
};

test('the room renders only the named CHAT of a bus progress pair and keeps LOG-only notes', async t => {
    const f = fixture(t);
    await f.refresh();
    const task_id = 'paired-progress', ts = TS, room = 2;
    const chat = { type: 'chat', task_id, role: 'assistant', is_progress: true, narration: true, chat_id: room, ts };
    const progress = { ...chat, content: 'One saved note', row_address: `row:${room}@${ts}#111111111111`, stored_history_id: 'progress:11' };
    const held = { ...chat, role: 'system', narration: false, system_type: 'owner_pause_notice', content: 'One unsaved notice',
        pending_row: `pending:progress:${room}@${ts}#${'a'.repeat(64)}` };
    const log = ({ content, ...frame }, companion) => ({ ...frame, content, text: content,
        type: 'send_message', direction: 'out', ...(companion ? { chat_row_companion: true } : {}) });
    const count = () => walkCard(f.messages, task_id)?.querySelector('[data-live-count]')?.textContent;
    const lines = () => walkCard(f.messages, task_id)?.querySelector('[data-live-timeline]')?.children || [];

    f.emit(progress);
    f.emitLog(log(progress, true));  // production: the log names a companion only after CHAT was accepted
    await settle(() => lines().length > 0);
    assert.equal(lines().length, 1);
    assert.equal(lines().find(line => line.dataset.rowAddress)?.dataset.rowAddress, progress.row_address);

    f.emitLog(log(held, true));  // never consume a marked log as a row, even when it reaches a held frame first
    assert.equal(lines().length, 1);
    f.emit(held);
    await settle(() => count() === '2 notes');
    assert.equal(count(), '2 notes');
    const pending = lines().find(line => line.dataset.pendingRow === held.pending_row);
    assert.equal(pending?.dataset.workReplyRow, 'system');
    assert.equal(pending.dataset.rowAddress, undefined);

    f.emitLog(log({ ...chat, content: 'Independent log owner' }, false));
    await settle(() => count() === '3 notes');
    assert.equal(count(), '3 notes');

    // The log sink followed the Project after Chat was offered in Main. Its physical source remains in Main.
    const saved = { ...chat, content: 'Project log fallback', row_address: `row:1@${ts}#222222222222`,
        stored_history_id: 'progress:12', reply_author_label: 'Review recorder' };
    f.emitLog(log(saved, false));
    await settle(() => count() === '4 notes');
    const fallback = lines().find(line => line.dataset.rowAddress === saved.row_address);
    assert.deepEqual([fallback?.dataset.workReplyRow, fallback?.dataset.replyAuthor, count()],
        ['assistant', 'Review recorder', '4 notes']);

    const pendingRow = `pending:progress:1@${ts}#${'b'.repeat(64)}`;
    f.emitLog(log({ ...held, content: 'Another independent log row', pending_row: pendingRow }, false));
    await settle(() => count() === '5 notes');
    const pendingLog = lines().find(line => line.dataset.pendingRow === pendingRow);
    assert.deepEqual([pendingLog?.dataset.workReplyRow, pendingLog?.dataset.rowAddress, count()],
        ['system', undefined, '5 notes']);
});

test('R3 a terminal census before first history preserves source narration and its chronological anchor', async t => {
    const text = 'Retained authored evidence from the original task';
    const progress = row('progress:11', text, { task_id: 'closed-before-history', is_progress: true, narration: true });
    const markup = recordRenderedMarkup(t);
    const f = fixture(t, page([progress, row('chat:12', 'A newer conversation row', { ts: '2026-09-12T12:01:00Z' })]));
    f.instance.hydrateStateSnapshot({ active_chat_activities: [{ activity_id: progress.task_id, chat_id: 2,
        kind: 'managed_task', phase: 'working', status: 'cancelled' }], active_chat_activities_complete: true,
        supervisor_ready: true });
    await f.refresh();
    const card = walkCard(f.messages, progress.task_id);
    assert.ok(card);
    assert.equal(card.querySelector('[data-live-title]').textContent, text);
    assert.equal(card.querySelector('[data-live-phase]').textContent, 'Stopped');
    const mark = card.querySelector('[data-live-phase]').firstElementChild;
    assert.deepEqual([mark.dataset.shape, mark.dataset.hue], ['dot', 'neutral'], 'Stopped is a neutral dot, nothing moves');
    assert.equal(card.dataset.finished, '1');
    assert.equal(card.dataset.ts, String(Date.parse(progress.ts)));
    assert.ok(markup.some(value => value.includes(text) && value.includes('chat-live-line')), 'the retained source row is rendered');
    assert.ok(f.messages.children.indexOf(card) < f.messages.children.findIndex(node => node.dataset.historyId === 'chat:12'));
    await f.refresh();
    assert.equal(walkCard(f.messages, progress.task_id), card);
    assert.equal(card.querySelector('[data-live-phase]').textContent, 'Stopped', 'replay without a terminal row keeps the known census outcome');
});

test('history moves an already mounted card when it finds earlier work across an intervening message', async t => {
    const task = { task_id: 'replayed-progress', is_progress: true, narration: true };
    const meanwhile = row('chat:12', 'Meanwhile', { ts: '2026-09-12T12:01:00Z' });
    const later = row('progress:13', 'Still checking', { ...task, ts: '2026-09-12T12:02:00Z' });
    const f = fixture(t, page([meanwhile, later]));
    await f.refresh();
    const card = walkCard(f.messages, task.task_id);
    assert.ok(card);
    const order = () => f.messages.children.map(node => node.dataset.taskId || node.dataset.historyId).filter(Boolean);
    assert.deepEqual(order(), ['chat:12', task.task_id]);

    await f.refresh(page([row('progress:11', 'Started checking', task), meanwhile, later]));
    assert.ok(walkCard(f.messages, task.task_id) === card, 'replay keeps the original card');
    assert.deepEqual(order(), [task.task_id, 'chat:12'], 'the same card belongs before the intervening message');
});

// One saved message and nothing else: every page below it is empty down to the
// archive floor. This is the sparse Project room that grew a 64-click pill.
const sparseRoom = (t, floor = 5) => fixture(t,
    page([row('chat:900', 'The one saved message')], 'page:recent', 'before:1'),
    (cursor) => {
        const index = Number(cursor.split(':').at(-1));
        return page([], `page:empty-${index}`, index < floor ? `before:${index + 1}` : null);
    });

test('a sparse room walks to its floor in one gesture without minting a Load-newer control', async (t) => {
    const f = sparseRoom(t);
    await f.refresh();
    await scrollEdge(f);
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3', 'before:4', 'before:5'],
        'a press or gesture keeps reading until rows land or history ends: never an empty press');
    const controls = f.messages.querySelector('.chat-load-older');
    assert.equal((f.messages.parentNode.querySelector('.chat-panel-statusbar').querySelector('.chat-load-older-note') || f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-note')).textContent, 'Some saved history is not loaded. Shown messages may have gaps.');
    assert.equal(controls.querySelector('.chat-load-older-btn').hidden, true);
    assert.equal(f.messages.querySelector('.chat-load-newer'), null, 'walked-over empty pages are not a gap');
    assert.equal(f.bubbles().filter(node => node.dataset.historyId === 'chat:900').length, 1);
});

test('older replay passes model-wait revisions, stale letters, and duplicate bubbles until a new message mounts', async t => {
    // This DOM fixture does not parse insertAdjacentHTML; the renderer needs only the letter's status node here.
    const prior = ElementStub.prototype.insertAdjacentHTML;
    ElementStub.prototype.insertAdjacentHTML = function () {
        const state = new ElementStub('div', this.ownerDocument); state.className = 'peer-letter-state'; this.appendChild(state);
    };
    const css = globalThis.CSS;
    globalThis.CSS = { escape: value => value };
    t.after(() => { globalThis.CSS = css; if (prior) ElementStub.prototype.insertAdjacentHTML = prior; else delete ElementStub.prototype.insertAdjacentHTML; });
    const letter = (id, ts, state) => row(`progress:${id}`, 'Letter state', {
        ts, is_progress: true, task_id: 'letter-owner', peer_letter_card: { letter_id: 'letter-A', text: 'Count the files', state },
    });
    const current = row('chat:90', 'Already here');
    const f = fixture(t, page([current, letter(90, '2026-09-12T12:02:00Z', 'accepted_running')], 'page:recent', 'before:1'), cursor => {
        const i = Number(cursor.at(-1));
        const carriers = [row('chat:80', 'Previously uncovered', { ts: '2026-09-12T12:01:00Z' }),
            row('progress:70', '', { role: 'system', is_progress: false, task_id: 'wait-owner', system_type: 'task_model_wait',
                model_waits: { W: { wait_id: 'W', revision: 1, task_attempt: 1, state: 'resolved', reason: 'quota' } } }),
            letter(65, '2026-09-12T11:59:00Z', 'created'), current,
            row('chat:60', 'Next saved message', { ts: '2026-09-12T11:58:00Z' })];
        return { ...page(carriers[i - 1] ? [carriers[i - 1]] : [], `page:${i}`, i < 6 ? `before:${i + 1}` : null),
            ...(i < 3 && { continues_page: true }), coverage: { spans: { chat: { from: 59 } } } };
    });
    await f.refresh();
    await f.clickOlder();
    assert.deepEqual(f.calls, [null, 'before:1']);
    await f.clickOlder();
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3', 'before:4', 'before:5']);
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:60'));
    assert.equal(f.bubbles().filter(node => node.dataset.historyId === 'chat:90').length, 1);
});

test('a narration-only older read lands new notes under an already mounted closed card', async t => {
    const taskId = 'saved-notes';
    const note = (id, text, extra = {}) => row(`progress:${id}`, text, {
        task_id: taskId, is_progress: true,
        ts: `2026-09-12T11:${String(id).padStart(2, '0')}:00Z`, ...extra,
    });
    const newest = note(50, 'Existing work title', { narration: true });
    const narration = { spans: { chat: null } };
    const f = fixture(t, { ...page([newest], 'present', 'before:1'), coverage: narration }, cursor => {
        const index = Number(cursor.at(-1));
        const rows = [
            [newest, note(40, '', { narration: false, system_type: 'task_model_wait',
                model_waits: { W: { wait_id: 'W', revision: 1, task_attempt: 1, state: 'resolved', reason: 'quota' } } }),
            note(39, 'Host progress note', { narration: false })],
            [note(30, 'Legacy work note')],
            [note(20, 'Typed work note', { narration: true })],
            [note(10, 'Oldest work note', { narration: true })],
        ][index - 1];
        return { ...page(rows, `page:${index}`, index < 4 ? `before:${index + 1}` : null), coverage: narration,
            ...([2, 3].includes(index) && { continues_page: true }) };
    });
    await f.refresh();
    const card = walkCard(f.messages, taskId);
    assert.ok(card && card.dataset.expanded !== '1');
    await f.clickOlder();
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2'], 'repeat and host notes pass, legacy narration ends the gesture');
    assert.equal(walkCard(f.messages, taskId), card);
    assert.equal(card.querySelector('[data-live-title]').textContent, 'Existing work title');
    assert.ok(card.querySelector('[data-history-id="progress:30"]'), 'the newly loaded Note belongs to the same card');
    await f.clickOlder();
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3'], 'typed narration also ends the gesture');
    assert.ok(card.querySelector('[data-history-id="progress:20"]'));
});

test('a walked-out sparse room asks for nothing more, however often the reader scrolls', async (t) => {
    const f = sparseRoom(t);
    await f.refresh();
    await scrollEdge(f);
    // Everything fits on one screen, so the reader is at the top edge and near the
    // bottom at the same time: both edges are live on every one of these events.
    await scrollEdge(f); await scrollEdge(f);
    const spent = f.calls.length;
    for (let n = 0; n < 5; n += 1) await scrollEdge(f);
    assert.equal(f.calls.length, spent, 'no pill to click 64 times, and no request storm behind it');
    assert.equal(f.messages.querySelector('.chat-load-newer'), null);
});

test('reading to the oldest page hides the button; ↓ returns to the present with one read', async (t) => {
    offScreen(t);
    const recent = page([row('chat:900', 'Newest saved message')], 'page:recent', 'before:1');
    const older = [
        page([row('chat:300', 'Older one')], 'page:1', 'before:2'),
        page([row('chat:200', 'Older two')], 'page:2', 'before:3'),
        page([row('chat:100', 'Older three')], 'page:3'),
    ];
    const served = new Map([['before:1', older[0]], ['before:2', older[1]], ['before:3', older[2]],
        ...[recent, ...older].map(item => [item.page_cursor, item])]);
    const f = fixture(t, recent, (cursor) => served.get(cursor));
    await f.refresh();
    for (let n = 0; n < 3; n += 1) await scrollEdge(f);
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3']);
    assert.equal(f.bubbles().filter(node => node.dataset.historyId === 'chat:900').length, 1,
        'the recent rows stay mounted after the pager released their page');
    const button = f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
    assert.equal(button.hidden, true, 'nothing older remains, and the button never turns into a way to newer pages');
    globalThis.document.byId.get('chat-scroll-bottom').click();
    for (let n = 0; n < 20; n += 1) await new Promise(resolve => setTimeout(resolve, 0));
    assert.deepEqual(f.calls.slice(4), [null], '↓ returns to the present by one latest read');
    const ids = [...f.messages.querySelectorAll('[data-history-id]')].map(node => node.dataset.historyId);
    assert.equal(new Set(ids).size, ids.length, 'a replayed page mounts no duplicate row');
});

test('a Project final whose page was released mounts again with its Project reference; a mounted one absorbs a retry', async (t) => {
    offScreen(t);
    const final = row('chat:800', 'Launch › Ship · Completed', { role: 'system', system_type: 'project_completion_summary',
        completion_answer: 'Done: PR #7 merged.', project_id: 'launch', project_name: 'Launch', task_id: 'final-task',
        delivery_id: 'completion:final-task', ts: '2026-09-12T11:00:00.000Z' });
    const pages = [page([row('chat:900', 'Newest saved message')], 'page:recent', 'before:1'), page([final], 'page:1', 'before:2'),
        ...[2, 3, 4].map(index => page([row(`chat:${500 - index}`, `Older ${index}`)], `page:${index}`, index < 4 ? `before:${index + 1}` : null))];
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])]);
    const finals = () => f.bubbles().filter(node => node.dataset.deliveryId === final.delivery_id);
    await f.refresh();
    await scrollEdge(f);
    assert.equal(finals().length, 1);
    for (let n = 0; n < 3; n += 1) await scrollEdge(f);
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3', 'before:4']);
    assert.equal(finals().length, 0, 'four older pages released the page holding the final');
    globalThis.document.byId.get('chat-scroll-bottom').click();
    for (let n = 0; n < 20; n += 1) await new Promise(resolve => setTimeout(resolve, 0));
    await scrollEdge(f);
    assert.deepEqual(f.calls.slice(5), [null, 'before:1'], 'the return reads the final page back');
    const [again] = finals();
    assert.ok(again, 'the read-back page mounts its final again');
    assert.match(again.innerHTML, /Done: PR #7 merged\./);
    const actions = again.querySelector('.system-message-actions');
    assert.equal(actions.children.length, 1);
    assert.equal(actions.children[0].dataset.intent, 'open-project');
    // A transport retry of the mounted delivery is the same bubble at its original time.
    f.emit({ ...final, content: final.text, history_id: undefined, ts: '2026-09-12T11:05:00.000Z' });
    assert.deepEqual(finals(), [again]);
    assert.equal(again.dataset.ts, String(Date.parse(final.ts)));
});

// #1698: the answer and the host's notice of one report lie in two sources, so the page budget can part them.
for (const [selectTrace, cut, summaryFirst] of [[false, false], [true, false], [false, true], [true, true], [false, false, true]]) {
test(`a report returns to the host's notice after its author's page is released${selectTrace ? ' and the trace selection ends' : ''}${cut ? ', enabling Show full in place' : ''}${summaryFirst ? ' with the status read first' : ''}`, async (t) => {
    offScreen(t);
    const child = { task_id: 'kid', subagent_task_id: 'kid', parent_task_id: 'root', root_task_id: 'root', delegation_role: 'subagent',
        task_attempt: 1, narration: false }, delivery = 'final:kid:0123456789abcdef';
    const answer = row('chat:800', 'KID_REPORT', { ...child, terminal_origin: 'model_final', delivery_id: delivery,
        ts: '2026-09-12T11:00:00.000Z', row_address: 'row:2@2026-09-12T11:00:00.000Z#aaaaaaaaaaaa' });
    const notice = row('progress:900', 'Subagent completed.', { ...child, role: 'system', system_type: 'subagent_terminal_notice', is_progress: true,
        subagent_event: 'completed', status: 'completed', result: cut ? 'KID_REPO' : 'KID_REPORT', result_truncated: cut,
        trace_summary: 'KID_TRACE', copied_final_delivery_id: delivery });
    const summary = row('chat:801', 'Task summary', { ...child, role: 'system', system_type: 'task_summary',
        task_terminal_status: 'completed', outcome_phase: 'done', outcome_final: true, ts: '2026-09-12T12:00:01.000Z' });
    const root = row('progress:890', 'Root works', { task_id: 'root', is_progress: true });
    const pages = [page([root, notice], 'page:recent', 'before:1'),
        page([answer, summary], 'page:1', 'before:2'),
        ...[2, 3, 4].map(index => page([row(`chat:${500 - index}`, `Older ${index}`)], `page:${index}`, index < 4 ? `before:${index + 1}` : null))];
    const documentEvents = new EventTarget();
    let readsFromStore = 0;
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])], {
        dom: { timelineText: true },
        readTask(url) {
            if (url !== '/api/tasks/kid') return { ok: false, status: 404, json: async () => ({}) };
            ++readsFromStore;
            return { ok: true, json: async () => ({ task_id: 'kid', task_attempt: 1, status: 'completed',
                ...(!summaryFirst && { copied_final_delivery_id: delivery, result: 'KID_REPORT FULL_MIDDLE', trace_summary: 'KID_TRACE' }) }) };
        },
        seed() {
            document.addEventListener = documentEvents.addEventListener.bind(documentEvents);
            document.removeEventListener = documentEvents.removeEventListener.bind(documentEvents);
        },
    });
    if (summaryFirst) {
        await f.refresh(page([root, summary], 'page:prior', 'before:1'));
        const prior = walkCard(f.messages, 'kid');
        prior.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        assert.equal(prior.querySelector('[data-live-timeline]').children[0].dataset.sourceHistoryId, summary.history_id);
    }
    await f.refresh(pages[0]);
    const card = walkCard(f.messages, 'kid'), timeline = card.querySelector('[data-live-timeline]');
    if (card.dataset.expanded !== '1') card.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
    const [host] = timeline.children;
    const press = (line) => timeline.listeners.get('click')[0]({
        target: { closest: selector => selector === '.chat-live-line.expandable' ? line : null }, stopPropagation() {} });
    if (!cut) press(host);
    const saying = () => [...timeline.children].filter(line => line.textContent.includes('KID_REPO'));
    assert.deepEqual(saying(), [host], 'the notice alone says the report');
    await scrollEdge(f);
    const [authored] = saying();
    if (cut) {
        const before = readsFromStore;
        press(host);
        press(authored);
        assert.equal(readsFromStore, before, 'the whole authored answer and the uncut trace satisfy the notice');
    }
    assert.deepEqual([saying().length, authored.dataset.rowAddress, authored.dataset.expanded], [1, answer.row_address, '1']);
    assert.equal(host.dataset.sourceHistoryId, notice.history_id, 'a later status summary does not own the notice’s report or trace');
    assert.match(host.textContent, /KID_TRACE/);
    let trace, words;
    if (selectTrace) {
        const body = host.querySelector('.chat-live-line-body');
        const texts = document.createTreeWalker(body, 4); // NodeFilter.SHOW_TEXT
        do { trace = texts.nextNode(); } while (trace && !trace.nodeValue.includes('KID_TRACE'));
        assert.ok(trace, 'select a mounted text node inside the expanded trace body');
        const startOffset = trace.nodeValue.indexOf('KID_TRACE'), endOffset = startOffset + 'KID_TRACE'.length;
        const range = { startContainer: trace, endContainer: trace, startOffset, endOffset, collapsed: false,
            intersectsNode: node => node.contains(trace) };
        const selection = { isCollapsed: false, rangeCount: 1, getRangeAt: () => range,
            anchorNode: trace, anchorOffset: startOffset, focusNode: trace, focusOffset: endOffset,
            setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) {
                Object.assign(this, { anchorNode, anchorOffset, focusNode, focusOffset });
                Object.assign(range, { startContainer: anchorNode, startOffset: anchorOffset, endContainer: focusNode, endOffset: focusOffset });
            } };
        document.getSelection = window.getSelection = () => selection;
        words = () => selection.anchorNode.nodeValue.slice(selection.anchorOffset, selection.focusOffset);
        assert.equal(words(), 'KID_TRACE');
    }
    // The reader walks on, past the whole card.
    for (const node of [card, ...card.querySelectorAll('*')]) {
        node.getBoundingClientRect = () => ({ top: 1000, bottom: 1020, left: 0, right: 100, width: 100, height: 20 });
    }
    for (let n = 0; n < 3; n += 1) await scrollEdge(f);
    assert.equal(authored.isConnected, false, 'four older pages released the page holding the answer');
    if (selectTrace) {
        assert.deepEqual(saying(), [], 'restoring the copy waits while its trace is selected');
        assert.equal(trace.isConnected, true);
        assert.ok(host.contains(trace), 'the selected text node remains under the mounted notice');
        assert.equal(words(), 'KID_TRACE');
        assert.equal(host.dataset.expanded, '1');
        document.getSelection = window.getSelection = () => null;
        const reads = f.calls.length;
        documentEvents.dispatchEvent(new Event('selectionchange'));
        await settle(() => saying().length > 0);
        assert.equal(f.calls.length, reads, 'releasing the selection repaints without fetching another page');
    }
    assert.deepEqual(saying(), [host], 'and its report is still on the card, once');
    assert.equal(host.dataset.expanded, '1');
    assert.match(host.textContent, /KID_TRACE/);
    if (cut) {
        const before = readsFromStore, target = host.querySelector('[data-live-line-read]');
        assert.ok(target, 'the already-open notice offers Show full for the remaining cut');
        assert.doesNotMatch(host.textContent, /FULL_MIDDLE/);
        timeline.listeners.get('click')[0]({ target, stopPropagation() {} });
        await settle(() => host.textContent.includes('FULL_MIDDLE'));
        assert.equal(readsFromStore, before + 1);
        assert.equal(host.dataset.expanded, '1');
        assert.equal(host.querySelector('[data-live-line-read]'), null);
    }
});
}

// A finished helper's rows as today's server saves them: its answer and saved ending are chat rows, its notice is a progress row, and a
// page counts the two apart. `evidence` is no saved row: a page that shows none but the answer tells the outcome this way.
function helperRows(attempt = 1) {
    const child = { task_id: 'kid', subagent_task_id: 'kid', parent_task_id: 'root', root_task_id: 'root', delegation_role: 'subagent',
        task_attempt: attempt, narration: false }, told = { ...child, role: 'system', task_terminal_status: 'completed', outcome_phase: 'done', outcome_final: true };
    const record = { copied_final_delivery_id: 'final:kid:0123456789abcdef', result: 'KID_REPORT', trace_summary: 'KID_TRACE', status: 'completed' };
    const started = row('progress:870', 'Subagent running.', { ...child, role: 'system', system_type: 'subagent_started', is_progress: true,
        subagent_event: 'running', ts: '2026-09-12T10:55:00.000Z' });
    return {
        record: { ...child, ...record },
        root: row('progress:890', 'Root works', { task_id: 'root', is_progress: true, ts: '2026-09-12T10:59:00.000Z' }),
        answer: row('chat:800', 'KID_REPORT', { ...child, terminal_origin: 'model_final', delivery_id: record.copied_final_delivery_id,
            ts: '2026-09-12T11:00:00.000Z', row_address: 'row:2@2026-09-12T11:00:00.000Z#aaaaaaaaaaaa' }),
        evidence: { ...told, system_type: 'task_evidence', text: '', is_progress: false, ts: '2026-09-12T11:00:00.000Z' },
        notice: row('progress:900', 'Subagent completed.', { ...child, ...record, role: 'system', system_type: 'subagent_terminal_notice',
            is_progress: true, subagent_event: 'completed', ts: '2026-09-12T11:00:02.000Z' }),
        summary: row('chat:801', 'Task summary', { ...told, system_type: 'task_summary', ts: '2026-09-12T11:00:03.000Z' }),
        nested: row('progress:880', 'Subagent completed.', { ...child, task_id: 'grandkid', subagent_task_id: 'grandkid', parent_task_id: 'kid', role: 'system',
            system_type: 'subagent_terminal_notice', is_progress: true, subagent_event: 'completed', status: 'completed', ts: '2026-09-12T10:59:30.000Z' }),
        later: row('chat:950', 'Later talk'),
        queued: row('progress:860', 'Scheduled subagent kid.', { ...told, task_attempt: undefined, system_type: 'task_scheduled', is_progress: true,
            subagent_event: 'scheduled', accepted: true, ts: '2026-09-12T10:50:00.000Z' }),
        interrupted: row('progress:865', 'Subagent interrupted.', { ...child, task_attempt: 1, role: 'system', system_type: 'subagent_terminal_notice',
            is_progress: true, subagent_event: 'interrupted', status: 'interrupted', ts: '2026-09-12T10:52:00.000Z' }),
        started, closing: { ...started, ...told },  // its last row on a page: the host tells the end there
    };
}

/** What the helper's card says while its rows come and go: how many endings and traces, and which lines say its report. */
async function helperCard(f) {
    const card = walkCard(f.messages, 'kid'), timeline = card.querySelector('[data-live-timeline]');
    const endings = () => [...timeline.children].filter((line) => line.dataset.liveLineKey !== 'terminal-subagent-result-kid');
    const saying = (words) => [...timeline.children].filter((line) => line.textContent.includes(words));
    card.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
    await settle(() => endings().length > 0);
    const [ending] = endings();
    timeline.listeners.get('click')[0]({ target: { closest: (selector) => (selector === '.chat-live-line.expandable' ? ending : null) }, stopPropagation() {} });
    await settle(() => ending.textContent.includes('KID_TRACE'));
    return () => (walkCard(f.messages, 'kid') === card ? [endings().length, saying('KID_TRACE').length,
        ...saying('KID_REPORT').map((line) => (line.dataset.rowAddress ? 'the answer' : 'the ending'))] : 'left');
}

// #1698: a helper's ending has several tellers, and Details add to it. The page budget parts them: the ending stays as long as its card
// does, whichever leaves first, and the card leaves with its last row or its own helper's card.
for (const [name, last, order] of [
    ['its saved ending\'s page leaves before its notice\'s', ['the ending', 'left'],
        ({ later, answer, summary, root, notice }) => [[later], [answer, summary], [root, notice]]],
    ['its notice\'s page leaves before its saved ending\'s', ['the answer', 'the answer'],
        ({ answer, summary, root, notice }) => [[answer, summary], [root, notice]]],
    ['its notice\'s page leaves before an answer whose page tells the outcome', ['the answer', 'the answer'],
        ({ answer, evidence, root, notice }) => [[answer, evidence], [root, notice]]],
    ['it failed and its saved ending\'s page leaves before its notice\'s', ['the ending', 'left'], ({ later, summary, root, notice, record }) => {
        const failed = { status: 'failed', copied_final_delivery_id: undefined };
        Object.assign(record, failed);
        return [[later], [{ ...summary, task_terminal_status: 'failed', outcome_phase: 'error' }], [root, { ...notice, ...failed, subagent_event: 'failed' }]];
    }],
    ['every row of its own leaves before its helper\'s', ['the ending', 'left'],
        ({ later, answer, summary, root, notice, nested }) => [[later], [root, notice, answer, summary], [nested, row('chat:600', 'Earlier talk')]]],
]) test(`a helper's ending stays on its card when ${name}`, async (t) => {
    offScreen(t);
    const rows = helperRows(), told = order(rows);
    const pages = [...told, ...[4, 5, 6].map((index) => [row(`chat:${500 - index}`, `Older ${index}`)])]
        .map((messages, index, { length }) => page(messages, index ? `page:${index}` : 'page:recent', index + 1 < length ? `before:${index + 1}` : null));
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])], { dom: { timelineText: true },
        readTask: (url) => (url === '/api/tasks/kid' ? { ok: true, json: async () => rows.record } : { ok: false, status: 404, json: async () => ({}) }) });
    await f.refresh();
    if (told[0].includes(rows.later)) await scrollEdge(f);
    const now = await helperCard(f), states = [now()], says = told.flat().includes(rows.answer) ? 'the answer' : 'the ending';
    while (f.calls.length < pages.length) {
        // The reader walks on, past every card.
        for (const node of f.messages.querySelectorAll('*')) {
            node.getBoundingClientRect = () => ({ top: 1000, bottom: 1020, left: 0, right: 100, width: 100, height: 20 });
        }
        const before = f.calls.length;
        await scrollEdge(f);
        assert.ok(f.calls.length > before, 'another page is read');
        states.push(now());
    }
    assert.deepEqual(states, [says, says, says, ...last].map((line) => (line === 'left' ? line : [1, 1, line])));
});

// A saved reading place takes the line's page from its address: the row that tells the ending next gives it one, or the same row read again.
for (const [room, saved, addresses] of [
    ['a Project\'s room', true, ['progress:900', undefined, 'chat:801', 'chat:801']],
    ['Main, which hides the saved ending', false, ['progress:900', undefined, undefined, 'progress:900']],
]) test(`a helper's ending stays on its card when newer progress pushes its notice out of the newest page: ${room}`, async (t) => {
    offScreen(t);
    const { root, answer, notice, summary, later, record } = helperRows(), told = saved ? [summary] : [];
    const f = fixture(t, page([root, answer, notice, ...told]), () => page([root, notice], 'page:1'), { dom: { timelineText: true },
        readTask: (url) => (url === '/api/tasks/kid' ? { ok: true, json: async () => record } : { ok: false, status: 404, json: async () => ({}) }) });
    await f.refresh();
    const now = await helperCard(f), look = () => [...now(), [...walkCard(f.messages, 'kid').querySelector('[data-live-timeline]').children]
        .find((line) => line.dataset.liveLineKey !== 'terminal-subagent-result-kid').dataset.sourceHistoryId];
    const states = [look()];
    for (const read of [...Array(2).fill(() => f.refresh(page([answer, ...told, later], 'page:recent', 'before:1'))), () => scrollEdge(f)]) {
        for (const node of f.messages.querySelectorAll('*')) {
            node.getBoundingClientRect = () => ({ top: 1000, bottom: 1020, left: 0, right: 100, width: 100, height: 20 });
        }
        await read();
        states.push(look());
    }
    assert.deepEqual(states, addresses.map((address) => [1, 1, 'the answer', address]));
});

// A door to a helper opens history around its queue entry. If the store counted no tools there (before 21 December 2026, or a crash), the host
// tells the task's end on that entry, by the entry's time, and names its attempt only by the clock, if it has one. The present then brings
// the start and the other tellers of that one end; an interruption and other words stay lines of their own.
for (const [name, clocked, attempt, faces, bring] of [
    ['its start and notice', true, 1, ['done KID_REPORT'], ({ started, notice }) => [[started, notice]]],
    ['its start, then its notice, the record without the time of its end', false, 1, ['done KID_REPORT'],
        ({ started, notice }) => [[started], [started, notice]]],
    ['its start, answer and saved ending', true, 1, ['answer KID_REPORT', 'done'], ({ started, answer, summary }) => [[started, answer, summary]]],
    ['an interruption and the start of the next attempt', false, 2, ['done KID_REPORT', 'warn'],
        ({ interrupted, started, notice }) => [[interrupted, started, notice]]],
    ['its start, which bears that end alone, then its notice', true, 2, ['done KID_REPORT'], ({ closing, started, notice }) => [[closing], [started, notice]]],
    ['the same, and a notice that says other words, which stay too', true, 2, ['done KID_OTHER', 'done KID_REPORT'], ({ closing, started, notice }) => [[closing],
        [started, { ...notice, result: 'KID_OTHER', copied_final_delivery_id: undefined }]]],
    ['its answer beside the evidence of its tools', true, 2, ['answer KID_REPORT', 'done'], ({ answer, evidence }) => [[answer, evidence]]],
    ['its start, notice and saved ending, as a Project\'s room keeps them', true, 2, ['done KID_REPORT'],
        ({ started, notice, summary }) => [[started, notice, summary]]],
]) for (const opened of ['there', 'on the present']) test(`a helper's card opened at its queue entry tells its one end once: ${name}, Details opened ${opened}`, async (t) => {
    offScreen(t);
    const { later, record, ...rows } = helperRows(attempt), { queued, closing, evidence, summary } = rows;
    if (clocked) for (const teller of [queued, closing, evidence, summary]) {
        teller.terminal_time = { v: 1, source: 'executor_terminal', occurred_at: '2026-09-12T11:00:01.000Z', attempt: { task_attempt: attempt } };
    }
    const f = fixture(t, page([later]), null, { dom: { timelineText: true },
        readTask: (url) => (url === '/api/tasks/kid' ? { ok: true, json: async () => record } : { ok: false, status: 404, json: async () => ({}) }) });
    await f.refresh();
    f.respond({ ...page([queued], 'page:around'), anchor: { state: 'found', task_id: 'kid', history_id: queued.history_id } });
    assert.equal((await f.instance.revealSource('task:kid')).state, 'found');
    const card = () => walkCard(f.messages, 'kid'), open = async () => {
        card().querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        await settle(() => look().some((line) => line.includes('KID_REPORT')));
    };
    const look = () => [...card().querySelector('[data-live-timeline]').children].map((line) => [line.dataset.liveLineKey === 'terminal-subagent-result-kid' ? 'answer'
        : line.className.split(' ')[1], ...['KID_REPORT', 'KID_OTHER', 'running'].filter((words) => line.textContent.includes(words))].join(' ')).sort();
    if (opened === 'there') await open();
    const pages = bring(rows);
    for (const [index, messages] of [...pages, pages.at(-1)].entries()) {
        await f.refresh(page([...messages, later]));
        if (!index && opened !== 'there') await open();
        assert.ok(look().length <= faces.length, `no line comes and goes: page ${index}, ${look()}`);
        if (index >= pages.length - 1) assert.deepEqual(look(), faces, index < pages.length ? 'read' : 'read again');
    }
    assert.match(card().querySelector('[data-live-activity]').textContent, /^KID_/, 'the folded card says a report too');
});

test('a copy delivered before its answer\'s row was known learns the row from its saved row, in place', async (t) => {
    offScreen(t);
    const address = 'row:7@2026-09-12T10:59:00+00:00#0123456789ab';
    const saved = row('chat:800', 'Launch › Ship · Completed', { role: 'system', system_type: 'project_completion_summary',
        completion_answer: 'Done: PR #7 merged.', project_id: 'launch', project_name: 'Launch', task_id: 'final-task',
        delivery_id: 'completion:final-task', ts: '2026-09-12T11:00:00.000Z', project_row_address: address });
    const f = fixture(t, page([]));
    const finals = () => f.bubbles().filter(node => node.dataset.deliveryId === saved.delivery_id);
    await f.refresh();
    f.emit({ ...saved, content: saved.text, history_id: undefined, history_position: undefined, project_row_address: undefined });
    const [copy] = finals();
    const door = copy.querySelector('[data-intent="open-project"]');
    assert.equal(door.getAttribute('aria-label'), 'Open this work in Launch', 'its row unknown, the door lands on its work');
    await f.refresh(page([saved]));
    assert.deepEqual(finals(), [copy], 'the saved row is the same bubble: no row is added');
    assert.equal(copy.querySelector('[data-intent="open-project"]'), door, 'the same door, changed in place');
    assert.equal(door.dataset.opensAnswer, '1');
    assert.equal(door.getAttribute('aria-label'), 'Open this answer in Launch');
    await f.refresh(page([{ ...saved, project_row_address: undefined }]));
    assert.equal(door.getAttribute('aria-label'), 'Open this answer in Launch', 'a read that cannot name it takes nothing away');
});

test('a legacy copy, with no delivery id, learns its answer\'s row from a later read of its saved row, in place', async (t) => {
    offScreen(t);
    const address = 'row:7@2026-09-12T10:59:00+00:00#0123456789ab';
    const legacy = row('chat:801', 'Launch › Ship · Completed', { role: 'system', system_type: 'project_completion_summary',
        completion_answer: 'Done: PR #7 merged.', project_id: 'launch', project_name: 'Launch', task_id: 'final-task',
        ts: '2026-09-12T11:00:00.000Z' });
    const f = fixture(t, page([legacy]));
    const copies = () => f.bubbles().filter(node => node.dataset.historyId === 'chat:801');
    await f.refresh();  // read while its answer's row could not be named (an import still running)
    const [copy] = copies();
    const door = copy.querySelector('[data-intent="open-project"]');
    assert.equal(door.getAttribute('aria-label'), 'Open this work in Launch');
    await f.refresh(page([{ ...legacy, project_row_address: address }]));
    assert.deepEqual(copies(), [copy], 'the saved row is the same bubble');
    assert.equal(copy.querySelector('[data-intent="open-project"]'), door, 'the same door, changed in place');
    assert.deepEqual([door.dataset.opensAnswer, door.getAttribute('aria-label')], ['1', 'Open this answer in Launch']);
});

test('Load more history only ever reads older pages, however deep the reader goes', async (t) => {
    // The livelock of 2026-10-02: a 3-page cache released page zero, the button
    // then read it back as "newer", the next press re-read the deep page, forever.
    offScreen(t);
    const deep = 7;
    const f = fixture(t, page([row('chat:9000', 'Newest')], 'page:recent', 'before:1'), (cursor) => {
        const index = Number(cursor.split(':').at(-1));
        return page([row(`chat:${9000 - index * 10}`, `Older ${index}`)], `page:${index}`,
            index < deep ? `before:${index + 1}` : null);
    });
    await f.refresh();
    for (let press = 1; press <= deep; press += 1) await f.clickOlder();
    assert.deepEqual(f.calls, [null, ...Array.from({ length: deep }, (_, index) => `before:${index + 1}`)],
        'each press read the next older page; none re-read a newer one');
    const button = f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
    assert.equal(button.hidden, true, 'at the beginning of history the button leaves');
});

test('reading to the beginning of a long room leaves no dead button behind released pages', async (t) => {
    // Rows stay off-screen, so the 3-page budget releases the newest pages as the reader goes deep.
    offScreen(t);
    const span = (from, to) => ({ v: 1, view: 'room', upper: { chat: 600, progress: 0 }, spans: {
        chat: { from, to, chain: 'retained', gaps: [] }, progress: { from: 0, to: 0, chain: 'empty', gaps: [] } } });
    const recent = { ...page([row('chat:550', 'Newest')], 'page:recent', 'before:500'), coverage: span(500, 600) };
    const f = fixture(t, recent, (cursor) => {
        const end = Number(cursor.split(':').at(-1)), from = end - 100;
        return { ...page([row(`chat:${from + 50}`, `Row ${from}`)], `page:${end}`, from > 0 ? `before:${from}` : null),
            coverage: span(from, end) };
    });
    await f.refresh();
    for (let press = 0; press < 5; press += 1) await f.clickOlder();
    assert.deepEqual(f.calls, [null, 'before:500', 'before:400', 'before:300', 'before:200', 'before:100']);
    const button = f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
    assert.equal(button.hidden, true, 'at the beginning no control offers a press that reads nothing');
});

test('a refresh while the reader reads older history leaves the next press reading older', async (t) => {
    // A task finishes while the reader is a page back: the newest read moved on and
    // let its oldest row go. Re-anchoring there sent the next press to rows below
    // the reader, newer than what they were reading (the press "returned nothing").
    offScreen(t);
    const f = fixture(t, page([row('chat:500', 'Newest at open')], 'page:recent', 'before:500'), (cursor) => {
        const end = Number(cursor.split(':').at(-1));
        return page([row(`chat:${end - 50}`, `Row ${end - 50}`)], `page:${end}`, end > 100 ? `before:${end - 100}` : null);
    });
    await f.refresh();
    await f.clickOlder();
    readUp(f);
    await f.refresh(page([row('chat:600', 'Arrived while reading')], 'page:recent', 'before:600'));
    for (let n = 0; n < 20; n += 1) await new Promise(resolve => setTimeout(resolve, 0));
    await f.clickOlder();
    assert.deepEqual(f.calls, [null, 'before:500', null, 'before:400'],
        'the refresh re-anchors nothing; the press reads the page older than the one being read');
    assert.equal(f.bubbles().filter(node => node.dataset.historyId === 'chat:500').length, 1,
        'the row the newest read let go stays between the reader and the present');
    // Back at the present (↓), the next shifted read re-anchors as before.
    globalThis.document.byId.get('chat-scroll-bottom').click();
    for (let n = 0; n < 20; n += 1) await new Promise(resolve => setTimeout(resolve, 0));
    await f.refresh(page([row('chat:700', 'Newest again')], 'page:recent', 'before:700'));
    for (let n = 0; n < 20; n += 1) await new Promise(resolve => setTimeout(resolve, 0));
    assert.deepEqual(f.calls.slice(4), [null], 'a reader following the newest message re-anchors at that read, read once');
    await f.clickOlder();
    assert.equal(f.calls.at(-1), 'before:700', 'the re-anchored chain goes on straight below the read it started from');
});

test('the return to the present lets go of the windows kept while reading, leaving no unnoted hole', async (t) => {
    offScreen(t);
    const span = (from, to, upper) => ({ v: 1, view: 'room', upper: { chat: upper, progress: 0 }, spans: {
        chat: { from, to, chain: 'retained', gaps: [] }, progress: { from: 0, to: 0, chain: 'empty', gaps: [] } } });
    const recent = (ids, from, upper) => ({ ...page(ids.map(id => row(`chat:${id}`, `Row ${id}`)), 'page:recent', `before:${from}`),
        coverage: span(from, upper, upper) });
    const f = fixture(t, recent([500, 540], 500, 600), (cursor) => {
        const end = Number(cursor.split(':').at(-1));
        return { ...page([row(`chat:${end - 50}`, `Row ${end - 50}`)], `page:${end}`, `before:${end - 100}`), coverage: span(end - 100, end, 1100) };
    });
    await f.refresh();
    readUp(f);
    // Two refreshes while reading; nothing between 800 and 1000 was ever loaded.
    await f.refresh(recent([710, 750], 700, 800));
    await f.refresh(recent([1010, 1050], 1000, 1100));
    const shown = () => f.bubbles().map(node => node.dataset.historyId).filter(Boolean);
    assert.deepEqual(shown(), ['chat:500', 'chat:540', 'chat:710', 'chat:750', 'chat:1010', 'chat:1050'],
        'while reading, nothing the reader may scroll to is taken away');
    globalThis.document.byId.get('chat-scroll-bottom').click();
    for (let n = 0; n < 20; n += 1) await new Promise(resolve => setTimeout(resolve, 0));
    assert.deepEqual(shown(), ['chat:1010', 'chat:1050'], 'back at the present, the kept windows go with the old chain');
    await f.clickOlder();
    assert.equal(f.calls.at(-1), 'before:1000', 'and the next press reads straight below the present');
});

test('a gap opening while the reader reads older history leaves the press reading older', async (t) => {
    offScreen(t);
    const span = (from, to, upper) => ({ v: 1, view: 'room', upper: { chat: upper, progress: 0 }, spans: {
        chat: { from, to, chain: 'retained', gaps: [] }, progress: { from: 0, to: 0, chain: 'empty', gaps: [] } } });
    const f = fixture(t, { ...page([row('chat:900', 'Newest at open')], 'page:recent', 'before:800'), coverage: span(800, 1000, 1000) },
        (cursor) => {
            const end = Number(cursor.split(':').at(-1));
            return { ...page([row(`chat:${end - 50}`, `Row ${end - 50}`)], `page:${end}`, `before:${end - 100}`),
                coverage: span(end - 100, end, 1000) };
        });
    await f.refresh();
    await f.clickOlder();
    readUp(f);
    // A reconnect after a long sleep: the newest read starts past everything loaded.
    await f.refresh({ ...page([row('chat:1500', 'After the sleep')], 'page:recent', 'before:1400'), coverage: span(1400, 1600, 1600) });
    for (let n = 0; n < 20; n += 1) await new Promise(resolve => setTimeout(resolve, 0));
    await f.clickOlder();
    assert.deepEqual(f.calls, [null, 'before:800', null, 'before:700'],
        'the press goes on above the reader; the gap below waits for ↓');
});

test('live message adopts its physical history identity without replacing the visible bubble', async (t) => {
    const f = fixture(t);
    await f.refresh();
    f.emit({ role: 'assistant', content: 'A useful answer', ts: TS });
    const live = f.bubbles().find((node) => node.innerHTML.includes('A useful answer'));
    assert.ok(live);
    await f.refresh(page([row('chat:100', 'A useful answer')]));
    const adopted = f.bubbles().filter((node) => node.innerHTML.includes('A useful answer'));
    assert.deepEqual(adopted, [live]);
    assert.equal(live.dataset.historyId, 'chat:100');
    assert.equal(live.dataset.historySource, 'chat:rotation-1');
    assert.equal(live.dataset.historyOffset, '100');
    await f.refresh(page([row('chat:100', 'A useful answer')]));
    assert.deepEqual(f.bubbles().filter((node) => node.innerHTML.includes('A useful answer')), [live]);
});

for (const systemType of ['reminder', 'skill_notice']) for (const historyFirst of [false, true]) {
    test(`${systemType} retains one node across ${historyFirst ? 'history then live' : 'live then history'} and repeats`, async t => {
        const message = row('chat:100', 'A scheduled notice', {
            role: 'system', system_type: systemType, source: 'Ouroboros',
        });
        const live = { role: message.role, content: message.text, ts: message.ts,
            system_type: message.system_type, source: message.source };
        const f = fixture(t, page(historyFirst ? [message] : []));
        await f.refresh();
        if (!historyFirst) f.emit(live);
        assert.equal(f.bubbles().length, 1);
        const original = f.bubbles()[0];
        if (historyFirst) f.emit(live);
        else await f.refresh(page([message]));
        for (let repeat = 0; repeat < 2; repeat += 1) {
            assert.equal(f.bubbles().length, 1, 'the live frame and saved row describe one occurrence');
            assert.equal(f.bubbles()[0], original, 'joining the row preserves the original node');
            assert.equal(original.dataset.historyId, 'chat:100');
            assert.equal(original.dataset.historySource, 'chat:rotation-1');
            assert.equal(original.dataset.historyOffset, '100');
            const saved = savedStore();
            assert.deepEqual(savedTexts(), [message.text], 'the saved preview holds the newest read\'s row');
            f.emit(live);
            assert.equal(savedStore(), saved, 'a late live copy is not saved again');
            await f.refresh(page([message]));
        }
        assert.equal(f.bubbles().length, 1);
        assert.equal(f.bubbles()[0], original);
    });
}

test('repeated physical history identity updates the routing annotation on the same user bubble', async (t) => {
    const message = row('chat:200', 'Please investigate this', {
        role: 'user', client_message_id: 'owner-message', chat_annotation: { status: 'pending' },
        source: 'web', sender_session_id: 'another-tab',
    });
    const f = fixture(t, page([message]));
    await f.refresh();
    const bubble = f.bubbles().find((node) => node.dataset.historyId === 'chat:200');
    assert.ok(bubble);
    assert.equal(bubble.dataset.chatAnnotationStatus, 'pending');
    const note = bubble.querySelector('.msg-routing-annotation');
    assert.match(note.textContent, /Choosing/);
    await f.refresh(page([{ ...message, chat_annotation: {
        status: 'delivered', action: 'steer', target: 'task-existing', target_label: 'Investigation',
    } }]));
    assert.equal(f.bubbles().filter((node) => node.dataset.historyId === 'chat:200').length, 1);
    assert.equal(f.bubbles().find((node) => node.dataset.historyId === 'chat:200'), bubble);
    assert.equal(bubble.querySelector('.msg-routing-annotation'), note);
    assert.equal(bubble.dataset.chatAnnotationStatus, 'delivered');
    assert.notEqual(note.textContent, 'Choosing the right destination…');
    assert.match(note.textContent, /Investigation/);
    const annotationText = note.textContent, metadata = { ...bubble.dataset };
    const saved = savedStore();
    f.emit({ role: message.role, content: message.text, ts: message.ts,
        client_message_id: message.client_message_id, source: message.source,
        sender_session_id: message.sender_session_id });
    assert.equal(f.bubbles().length, 1, 'a remote owner echo does not append a second bubble');
    assert.equal(f.bubbles()[0], bubble);
    assert.equal(bubble.querySelector('.msg-routing-annotation'), note);
    assert.equal(note.textContent, annotationText, 'the live echo cannot clear the saved routing receipt');
    assert.deepEqual(bubble.dataset, metadata);
    assert.equal(savedStore(), saved);
});

test('a live echo preserves the projected saved-context note and origin metadata', async t => {
    const origin = row('chat:210', 'Original request', {
        role: 'user', source: 'web', sender_session_id: 'another-tab',
        history_id: undefined, history_position: undefined,
        origin_projected: true, origin_id: 'binding-source-ref',
    });
    const f = fixture(t, page([origin]));
    await f.refresh();
    assert.equal(f.bubbles().length, 1);
    const original = f.bubbles()[0], note = original.querySelector('.saved-project-context');
    assert.ok(note);
    assert.equal(original.dataset.originId, origin.origin_id);
    assert.equal(original.dataset.originProjected, '1');
    const metadata = { ...original.dataset }, noteText = note.textContent;
    const saved = savedStore();
    f.emit({ role: origin.role, content: origin.text, ts: origin.ts,
        source: origin.source, sender_session_id: origin.sender_session_id });
    assert.equal(f.bubbles().length, 1);
    assert.equal(f.bubbles()[0], original);
    assert.equal(original.querySelector('.saved-project-context'), note);
    assert.equal(note.textContent, noteText);
    assert.deepEqual(original.dataset, metadata);
    assert.equal(savedStore(), saved);
});

test('an opening with its stored address keeps one bubble when the original arrives live', async t => {
    const address = `row:2@${TS}#0123456789ab`;
    const origin = row('chat:220', 'Original request', {
        role: 'user', source: 'web', sender_session_id: 'another-tab', client_message_id: 'owner-opening',
        history_id: undefined, history_position: undefined,
        origin_projected: true, origin_id: 'binding-source-ref', row_address: address,
    });
    const f = fixture(t, page([origin]));
    await f.refresh();
    const original = f.bubbles()[0];
    const note = original.querySelector('.saved-project-context');
    assert.equal(original.dataset.rowAddress, address);
    assert.ok(note);
    f.emit({ role: 'user', content: origin.text, ts: origin.ts, source: origin.source,
        sender_session_id: origin.sender_session_id, client_message_id: origin.client_message_id,
        row_address: address });
    assert.deepEqual(f.bubbles(), [original]);
    assert.equal(original.dataset.originId, origin.origin_id);
    assert.equal(original.querySelector('.saved-project-context'), note);
});

test('a retained card input keeps a description that does not claim lost submitted words', async t => {
    const origin = row('chat:240', 'First note\n2', {
        role: 'user', client_message_id: 'card-opening', source: 'web', sender_session_id: 'another-tab',
        history_id: undefined, history_position: undefined,
        origin_projected: true, origin_id: 'card-opening-ref', opening_input_kind: 'owner_card_input',
    });
    const f = fixture(t, page([origin]));
    await f.refresh();
    const description = f.bubbles()[0].getAttribute('aria-description');
    assert.ok(description, 'the retained card input keeps its accessible description');
    assert.doesNotMatch(description, /unavailable/i, 'the kind alone never says the submitted words were lost');
    assert.match(description, /asking task’s text/, 'the description still names whose text a label is');
});

test('a history row that names its origin hands that identity to the live echo it adopts', async t => {
    const address = `row:2@${TS}#0123456789ab`;
    const f = fixture(t, page([]));
    await f.refresh();
    f.emit({ role: 'user', content: 'Original request', ts: TS, source: 'web',
        sender_session_id: 'another-tab', client_message_id: 'owner-opening' });
    assert.equal(f.bubbles().length, 1);
    const physical = row('chat:230', 'Original request', {
        role: 'user', client_message_id: 'owner-opening', origin_id: 'binding-source-ref', row_address: address,
    });
    await f.refresh(page([physical]));
    assert.equal(f.bubbles().length, 1, 'the physical row adopts the mounted live echo');
    const bubble = f.bubbles()[0];
    assert.equal(bubble.dataset.historyId, 'chat:230');
    assert.equal(bubble.dataset.originId, 'binding-source-ref', 'the adopted echo carries the origin identity forward');
    const retained = row('chat:231', 'Original request', {
        role: 'user', source: 'web', sender_session_id: 'another-tab', client_message_id: undefined,
        history_id: undefined, history_position: undefined, origin_projected: true, origin_id: 'binding-source-ref',
    });
    await f.refresh(page([retained]));
    assert.deepEqual(f.bubbles(), [bubble], 'the retained copy reuses the bubble its origin identity names');
});

test('a replayed refusal receipt shows the host cause and a later scheduled receipt patches the same note', async (t) => {
    const cause = 'Not started: the working folder can\'t be used';
    const message = row('chat:250', 'Audit the GitHub tool', {
        role: 'user', client_message_id: 'owner-refused',
        chat_annotation: {
            action: 'promote_chat_to_task', status: 'needs_manual_target',
            target: 'never-started', target_label: 'Аудит', cause,
        },
    });
    const f = fixture(t, page([message]));
    await f.refresh();
    const bubble = f.bubbles().find((node) => node.dataset.historyId === 'chat:250');
    assert.ok(bubble);
    assert.equal(bubble.dataset.chatAnnotationStatus, 'needs_manual_target');
    const note = bubble.querySelector('.msg-routing-annotation');
    assert.equal(note.textContent, cause);
    await f.refresh(page([{ ...message, chat_annotation: {
        action: 'promote_chat_to_task', status: 'scheduled', target: 'task-started', target_label: 'Investigation',
        project_id: 'current-project', project_chat_id: 2,
    } }]));
    assert.equal(f.bubbles().filter((node) => node.dataset.historyId === 'chat:250').length, 1);
    assert.equal(f.bubbles().find((node) => node.dataset.historyId === 'chat:250'), bubble);
    assert.equal(bubble.querySelector('.msg-routing-annotation'), note);
    assert.equal(bubble.dataset.chatAnnotationStatus, 'scheduled');
    assert.equal(note.textContent, 'Started task · Investigation');
    assert.equal(bubble.querySelector('.msg-routing-actions'), null, 'the current Project is already displayed');
});

test('two physical rows with one full legacy key remain two messages after refresh and late live delivery', async (t) => {
    const metadata = { role: 'system', system_type: 'reminder', source: 'Ouroboros' };
    const rows = [row('chat:300', 'Same words', metadata), row('chat:400', 'Same words', metadata)];
    const f = fixture(t, page(rows));
    await f.refresh();
    const bubbles = f.bubbles().filter((node) => node.innerHTML.includes('Same words'));
    assert.equal(bubbles.length, 2);
    assert.deepEqual(bubbles.map((node) => node.dataset.historyId), ['chat:300', 'chat:400']);
    await f.refresh(page(rows));
    assert.deepEqual(f.bubbles().filter((node) => node.innerHTML.includes('Same words')), bubbles);
    assert.equal(bubbles[0].dataset.messageKey, bubbles[1].dataset.messageKey);
    f.emit({ ...metadata, content: 'Same words', ts: TS });
    assert.equal(f.bubbles().length, 2, 'the matching live copy cannot become a third physical row');
    assert.equal(f.bubbles()[0], bubbles[0]);
    assert.equal(f.bubbles()[1], bubbles[1]);
    assert.deepEqual(bubbles.map(node => node.dataset.historyId), ['chat:300', 'chat:400']);
});

test('standalone notice joins still distinguish source, text and timestamp', async t => {
    const message = row('chat:500', 'A scheduled notice', {
        role: 'system', system_type: 'reminder', source: 'Ouroboros',
    });
    const f = fixture(t, page([message]));
    await f.refresh();
    const original = f.bubbles()[0];
    const live = { role: message.role, content: message.text, ts: message.ts,
        system_type: message.system_type, source: message.source };
    for (const difference of [{ source: 'Calendar skill' }, { content: 'A different notice' },
        { ts: '2026-09-12T12:00:01.000Z' }]) f.emit({ ...live, ...difference });
    assert.equal(f.bubbles().length, 4, 'each changed field identifies another standalone message');
    assert.equal(new Set(f.bubbles().map(node => node.dataset.messageKey)).size, 4);
    assert.equal(f.bubbles().find(node => node.dataset.historyId === message.history_id), original);
});

test('one older-navigation action crosses a sparse page and displays the next physical row', async (t) => {
    const f = fixture(t, page([row('chat:900', 'Recent message')], 'page:recent', 'before:sparse'), (cursor) => {
        if (cursor === 'before:sparse') return page([], 'page:sparse', 'before:older');
        assert.equal(cursor, 'before:older');
        return page([row('chat:100', 'An older message', { ts: '2026-09-11T12:00:00Z' })], 'page:older');
    });
    await f.refresh();
    await f.clickOlder();
    assert.deepEqual(f.calls.filter(Boolean), ['before:sparse', 'before:older']);
    assert.equal(f.bubbles().filter((node) => node.dataset.historyId === 'chat:100').length, 1);
    assert.equal(f.bubbles().filter((node) => node.dataset.historyId === 'chat:900').length, 1);
});

test('retained history nodes still dedupe after navigation exceeds the live key FIFO', async (t) => {
    offScreen(t);
    const rows = Array.from({ length: 2500 }, (_, i) => row(`chat:${i}`, `Retained answer ${i}`));
    const pack = index => page(rows.slice(Math.max(0, rows.length - (index + 1) * 150), rows.length - index * 150),
        `page:${index}`, (index + 1) * 150 < rows.length ? `older:${index + 1}` : null);
    const f = fixture(t, pack(0), cursor => pack(Number(cursor.split(':')[1])));
    await f.refresh();
    const recent = f.bubbles().find(node => node.dataset.historyId === 'chat:2499');
    for (let i = 0; i < 16; i += 1) await f.clickOlder();
    const mounted = f.bubbles().length;
    assert.ok(mounted < 1000, 'distant pages actually evicted rather than all remaining protected');
    f.emit({ role: 'assistant', content: 'Retained answer 2499', ts: TS });
    assert.equal(f.bubbles().length, mounted, 'the mounted node suppresses a late frame after FIFO turnover');
    assert.equal(f.bubbles().find(node => node.dataset.historyId === 'chat:2499'), recent);
    await f.refresh(pack(0));
    assert.deepEqual(f.bubbles().filter(node => node.dataset.historyId === 'chat:2499'), [recent]);
    assert.equal(f.bubbles().length, mounted, 'refresh adds no duplicate retained recent page');
});

test('closing the real chat instance aborts its pending archive fetch', async (t) => {
    let started;
    const ready = new Promise(resolve => { started = resolve; });
    const f = fixture(t, page([row('chat:10', 'Recent')], 'recent', 'older'), (_cursor, init) => {
        assert.ok(init.signal, 'the pager signal reaches the shared fetch transport');
        started(init.signal);
        return new Promise((_resolve, reject) => init.signal.addEventListener('abort',
            () => reject(new DOMException('Aborted', 'AbortError')), { once: true }));
    });
    await f.refresh();
    const pending = f.clickOlder();
    const signal = await ready;
    f.instance.destroy();
    assert.equal(signal.aborted, true);
    await pending;
});

test('history query construction remains portable when URLSearchParams.size is unavailable', async () => {
    const source = await import('../modules/api_client.js');
    const original = Object.getOwnPropertyDescriptor(URLSearchParams.prototype, 'size');
    Object.defineProperty(URLSearchParams.prototype, 'size', { configurable: true, value: undefined });
    const priorFetch = globalThis.fetch;
    let requested;
    globalThis.fetch = async (url) => {
        requested = String(url);
        return { ok: true, json: async () => ({ messages: [], has_more: false, page_cursor: 'p' }) };
    };
    try { await source.apiClient.chatHistory({ chatId: 2, cursor: 'c' }); }
    finally {
        globalThis.fetch = priorFetch;
        if (original) Object.defineProperty(URLSearchParams.prototype, 'size', original);
        else delete URLSearchParams.prototype.size;
    }
    assert.match(requested, /chat_id=2/);
    assert.match(requested, /cursor=c/);
});

test('a scoped document can load history with its generation proof without waiting for a socket', async () => {
    const { apiClient } = await import('../modules/api_client.js');
    const priorFetch = globalThis.fetch, priorDoc = globalThis.document;
    const scope = 'a'.repeat(16);
    try {
        globalThis.document = { querySelector: () => ({ content: scope }) };
        globalThis.fetch = async () => ({ ok: true, json: async () => ({ messages: [], profile_scope: scope }) });
        assert.equal((await apiClient.chatHistory({ chatId: 1 })).profile_scope, scope);
    } finally {
        globalThis.fetch = priorFetch;
        globalThis.document = priorDoc;
    }
});


for (const hydrated of [false, true]) test(`an unavailable archive keeps recent messages and a fresh retry (hydrated=${hydrated})`, async (t) => {
    const partial = { messages: [row('chat:10', 'Readable recent answer', {
        history_id: undefined, history_position: undefined,
    })],
        has_more: true, page_cursor: null, next_cursor: null,
        reason_code: 'history_source_unavailable', error: 'Saved archive is unavailable',
        window: { complete: false, truncated_by: ['history_source_unavailable'] } };
    const f = fixture(t, page([row('chat:10', 'Readable recent answer')], 'initial', 'older'));
    if (hydrated) await f.refresh();
    f.respond(partial);
    assert.equal((await f.instance.refreshHistory({ revision: 2 })).painted, false, 'an unavailable source grants no read credit');
    const recent = f.bubbles().find(node => node.innerHTML.includes('Readable recent answer'));
    assert.ok(recent, 'available dialogue stays readable despite the source gap');
    assert.equal(f.bubbles().length, 1, 'a temporary missing boundary does not duplicate a retained row');
    const controls = f.messages.querySelector('.chat-load-older');
    const button = controls.querySelector('.chat-load-older-btn');
    assert.equal(button.textContent, 'Retry loading messages');
    assert.deepEqual(toastMessages(document.body), ['Some saved history could not be loaded.'], 'the failure is told as one');
    f.respond(page([row('chat:10', 'Readable recent answer')], 'real-page', 'real-older'));
    await f.clickOlder();
    assert.equal(button.textContent, 'Load more history');
    assert.deepEqual(f.bubbles().filter(node => node.dataset.historyId === 'chat:10'), [recent]);
    assert.equal(f.calls.at(-1), null, 'retry captures a fresh real boundary rather than inventing a cursor');
});

for (const phase of ['unknown', 'done', 'error', 'warn', 'cancelled']) {
    test(`compact historical terminal preserves the projected outcome: ${phase}`, async (t) => {
        // This flat DOM fixture drops nested text; observe the details markup it receives.
        const markup = [], html = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML');
        Object.defineProperty(ElementStub.prototype, 'innerHTML', { ...html, set(value) {
            markup.push(String(value)); html.set.call(this, value);
        } });
        t.after(() => Object.defineProperty(ElementStub.prototype, 'innerHTML', html));
        const TASK = `projected-${phase}`;
        const rationale = 'Verification is unfinished; the complete cause remains available.';
        const status = phase === 'cancelled' ? 'cancelled' : 'completed';
        const axes = { lifecycle: { status }, execution: { status: 'ok' },
            objective: { status: phase === 'error' ? 'fail' : phase === 'warn' ? 'degraded' : 'pass' } };
        if (phase === 'error') {
            axes.execution.task_completion = { action: 'stop', rationale, source: 'finish_task' };
            axes.objective.source = 'task_completion';
        }
        const observed = { task_id: TASK, role: 'assistant', text: 'The complete selected answer.', ts: TS,
            _is_direct_chat: true, ...(phase === 'unknown' ? { is_progress: true }
                : { task_terminal_status: status, outcome_axes: axes }) };
        const rows = phase === 'unknown' ? [observed] : [observed,
            { task_id: TASK, role: 'system', system_type: 'task_summary', text: '', ts: TS,
                _is_direct_chat: true, task_terminal_status: status, outcome_axes: axes,
                tool_calls: 1, completion_tool_calls: 1, tool_errors: 0 },
            { task_id: TASK, role: 'system', system_type: 'task_summary', text: '', ts: TS,
                summary_kind: 'terminal_root_projection', historical_terminal: {
                    status, phase, ts: TS, provenance: 'canonical_task_result_after_finalization',
                } },
        ];
        const f = fixture(t, page(rows));
        await f.refresh();
        for (const reconnect of [false, true]) {
            if (reconnect) { f.reconnect(); await new Promise(setImmediate); }
            const card = walkCard(f.messages, TASK);
            if (phase === 'done') {
                assert.equal(card, null, 'successful completion-only work remains a receipt without a card');
                continue;
            }
            assert.ok(card, 'a failed objective must not disappear merely because execution completed');
            const chip = card.querySelector('[data-live-phase]');
            if (phase === 'unknown') {
                assert.notEqual(card.dataset.finished, '1', 'missing terminal evidence cannot create completion');
                assert.equal(chip.hidden, true, 'unknown history cannot claim a terminal status');
            } else {
                assert.equal(card.dataset.finished, '1');
                assert.equal(chip.dataset.phase, phase);
            }
            assert.equal(card.querySelector('[data-cancel-run]'), null, 'history does not restore Stop authority');
            if (phase === 'error') assert.ok(markup.some(html => html.includes(rationale)),
                'the existing full cause survives in the card details');
        }
        assert.ok(f.calls.length >= 2, 'the real reconnect handler refetched history');
        assert.equal(rows.at(-1).historical_terminal?.status || status, status, 'raw lifecycle is unchanged');
    });
}

for (const [extraAxes, expected, by] of [[{}, 'Done', 'a delivered answer'], [{ review: { status: 'degraded' } }, 'Done with warnings', 'its review'],
    [{ artifacts: { status: 'missing' } }, 'Done with warnings', 'lost files'], [{ review: { status: 'fail' } }, 'Failed', 'its review']]) {
    test(`history keeps the recorded ending through row and page ordering: ${expected} by ${by}`, async t => {
        recordRenderedMarkup(t);
        const id = 'recovered-report';
        const outcome = { status: 'failed', terminal_origin: 'model_final',
            reason_code: 'finalization_incomplete', finalization_recovery: { answer: 'delivered' },
            outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'infra_failed' }, ...extraAxes } };
        const source = expected === 'Done' ? 'current_outcome' : 'task_outcome';
        // An outcome names the stored result's attempt, as the host projects it; one without an attempt is another result.
        const rich = row('chat:6', 'Recorded ending', { task_id: id, role: 'system', system_type: 'task_summary',
            task_attempt: 2, [source]: { ...outcome, task_attempt: 2, revision: TS } });
        const bare = row('progress:7', 'Last progress', { task_id: id, is_progress: true, narration: true,
            task_terminal_status: 'failed', ts: '2026-09-12T12:01:00Z' });
        const stopped = { status: 'cancelled', outcome_axes: { lifecycle: { status: 'cancelled' } }, revision: '2026-09-12T12:03:00Z' };
        const old = row('chat:3', 'Previous attempt', { task_id: id, role: 'system', system_type: 'task_summary',
            task_attempt: 1, current_outcome: { ...stopped, task_attempt: 1 } });
        const f = fixture(t, page([rich, bare], 'recent', 'older'), () => page([old], 'older'));
        const phase = () => walkCard(f.messages, id).querySelector('[data-live-phase]').textContent;
        await f.refresh();
        assert.equal(phase(), expected);
        await f.clickOlder();
        assert.equal(phase(), expected, 'an older attempt cannot replace this attempt, even when it has a later row time');
        await f.refresh(page([bare, { ...rich, current_outcome: undefined, task_outcome: outcome }]));
        assert.equal(phase(), expected);
        await f.refresh(page([{ ...old, history_id: 'chat:8', task_attempt: 3, current_outcome: { ...stopped, task_attempt: 3 } }]));
        assert.equal(phase(), 'Stopped', 'the new attempt owns its own status and causes');
    });
}

test('older history can supply the missing outcome behind a lifecycle stamp', async t => {
    recordRenderedMarkup(t);
    const id = 'older-diagnostic';
    const progress = row('progress:8', 'Preparing the report', { task_id: id, is_progress: true, narration: true,
        task_attempt: 1, task_terminal_status: 'completed' });
    const summary = row('chat:2', 'Recorded summary', { task_id: id, role: 'system', system_type: 'task_summary',
        ts: '2026-09-12T11:59:00Z', task_attempt: 1, status: 'completed', outcome_axes: { review: { status: 'degraded' } } });
    const f = fixture(t, page([progress], 'recent', 'older'), () => page([summary], 'older'));
    const phase = () => walkCard(f.messages, id).querySelector('[data-live-phase]').textContent;
    await f.refresh();
    assert.equal(phase(), 'Done');
    await f.clickOlder();
    assert.equal(phase(), 'Done with warnings');
    await f.refresh(page([progress]));
    assert.equal(phase(), 'Done with warnings');
});

for (const first of ['legacy', 'receipt']) {
    test(`a retained delivery warning survives a legacy status on either history page (first ${first})`, async t => {
        recordRenderedMarkup(t);
        const id = 'export-with-delivery-warning';
        const progress = row('progress:1', 'Preparing export', { task_id: id, is_progress: true, narration: true });
        const legacy = row('chat:4', 'Completed', { role: 'system', system_type: 'task_summary', task_id: id,
            task_attempt: 1, status: 'completed', ts: '2026-09-12T12:04:00Z' });
        const frozen = { status: 'completed', phase: 'warn', task_attempt: 1, ts: TS,
            provenance: 'canonical_task_result_after_finalization' };
        const receipt = row('chat:2', '', { role: 'system', system_type: 'task_summary', task_id: id,
            summary_kind: 'terminal_root_projection', historical_terminal: frozen });
        const [recent, older] = first === 'legacy' ? [legacy, receipt] : [receipt, legacy];
        const f = fixture(t, page([progress, recent], 'recent', 'older'), () => page([older], 'older'));
        const phase = () => walkCard(f.messages, id).querySelector('[data-live-phase]').textContent;
        await f.refresh();
        assert.equal(phase(), first === 'legacy' ? 'Done' : 'Done with warnings');
        await f.clickOlder();
        assert.equal(phase(), 'Done with warnings');
        await f.refresh(page([progress, older, recent]));
        assert.equal(phase(), 'Done with warnings');
        // An older gateway filled in these default axes for the same bare status.
        const defaults = { execution: { status: 'ok' }, artifacts: { status: 'not_applicable' }, review: { status: 'skipped' } };
        await f.refresh(page([progress, { ...legacy, outcome_axes: defaults }]));
        assert.equal(phase(), 'Done with warnings');
        const late = { ...receipt, current_outcome: { task_attempt: 1, status: 'completed', outcome_phase: 'done',
            revision: '2026-09-12T12:05:00Z', outcome_axes: { review: { status: 'pass', source: 'result_review' } } } };
        await f.refresh(page([progress, late, legacy]));
        assert.equal(phase(), 'Done', 'the current revision outranks its frozen phase');
        await f.refresh(page([progress, receipt, { ...legacy, task_attempt: 2, status: 'cancelled' }]));
        assert.equal(phase(), 'Stopped', 'the newer attempt outranks the revision of the old one');
    });
}

test('a pruned summary reads its attached receipt and a hidden notice cannot settle its task', async t => {
    recordRenderedMarkup(t);
    const id = 'delivery-held';
    const progress = row('progress:1', 'Preparing export', { task_id: id, is_progress: true, narration: true });
    const notice = row('chat:2', '', { task_id: id, role: 'system', system_type: 'quiz_closed',
        quiz: { quiz_id: 'choose', state: 'closed' }, task_outcome: { status: 'completed' } });
    const f = fixture(t, page([progress, notice]));
    await f.refresh();
    assert.notEqual(walkCard(f.messages, id).dataset.finished, '1');
    const summary = row('chat:3', 'Completed', { task_id: id, role: 'system', system_type: 'task_summary', status: 'completed',
        historical_terminal: { status: 'completed', phase: 'warn', ts: TS, provenance: 'canonical_task_result_after_finalization' } });
    await f.refresh(page([progress, summary]));
    assert.equal(walkCard(f.messages, id).querySelector('[data-live-phase]').textContent, 'Done with warnings');
});

test('a sparse history refresh preserves a delivered final already seen live', async t => {
    recordRenderedMarkup(t);
    const id = 'answer-seen-live';
    const progress = row('progress:1', 'Writing the answer', { task_id: id, is_progress: true, narration: true });
    const f = fixture(t, page([progress]));
    await f.refresh();
    f.emitLog({ type: 'task_done', task_id: id, ts: TS, status: 'failed', task_attempt: 1,
        reason_code: 'finalization_incomplete', terminal_origin: 'model_final', finalization_recovery: { answer: 'delivered' },
        outcome_axes: { execution: { status: 'infra_failed' } } });
    const phase = () => walkCard(f.messages, id).querySelector('[data-live-phase]').textContent;
    assert.equal(phase(), 'Done');
    await f.refresh(page([{ ...progress, task_attempt: 1, task_terminal_status: 'failed' }]));
    assert.equal(phase(), 'Done');
});

// A receipt backs the current outcome beside it only as that same attempt's publication. Zero is an attempt like any
// other; where neither names one, the pair is the legacy whole and keeps its retained words.
for (const [name, receiptAttempt, currentAttempt, shares] of [
    ['an outcome of unknown attempt takes nothing from a numbered receipt', 1, undefined, false],
    ['an outcome of unknown attempt takes nothing from a receipt numbered zero', 0, undefined, false],
    ['an outcome of the receipt\'s own attempt keeps its retained words', 1, 1, true],
    ['zero is the same attempt as zero', 0, 0, true],
    ['a wholly unnumbered pair keeps its retained words', undefined, undefined, true],
]) test(`history joins a current outcome to its own attempt's receipt: ${name}`, async t => {
    recordRenderedMarkup(t);
    const id = 'retried-export', words = 'The first attempt closed with these words.';
    const numbered = attempt => (attempt === undefined ? {} : { task_attempt: attempt });
    const progress = row('progress:1', 'Preparing the export', { task_id: id, is_progress: true, narration: true });
    const frozen = { status: 'completed', phase: 'warn', ts: '2026-09-12T11:00:00Z', wake_summary: words,
        provenance: 'canonical_task_result_after_finalization', ...numbered(receiptAttempt) };
    const receipt = row('chat:2', '', { role: 'system', system_type: 'task_summary', task_id: id, ts: frozen.ts,
        summary_kind: 'terminal_root_projection', historical_terminal: frozen, ...numbered(receiptAttempt),
        current_outcome: { task_id: id, status: 'completed', reason_code: 'final_message', outcome_phase: 'done',
            quiet_effective: false, _result_text_present: true, revision: '2026-09-12T12:05:00Z',
            outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } }, ...numbered(currentAttempt) } });
    const f = fixture(t, page([progress, receipt]));
    await f.refresh();
    const card = walkCard(f.messages, id);
    const shown = (node) => [node.innerHTML || '', node.textContent || '', ...(node.children || []).map(shown)].join('\n');
    assert.equal(card.querySelector('[data-live-phase]').textContent, 'Done', 'the stored result settles the card either way');
    assert.equal(shown(card).includes(words), shares);
});

test('a finalizing retry shows its own early answer, and an earlier attempt\'s ending is no part of it', async t => {
    const markup = recordRenderedMarkup(t);
    const open = 'recount', settled = 'sorted-notes';
    const stop = (rationale) => ({ lifecycle: { status: 'completed' },
        execution: { status: 'ok', task_completion: { action: 'stop', rationale, source: 'finish_task' } },
        objective: { status: 'fail', source: 'task_completion' } });
    const earlier = 'The first count stopped before the east bed.', own = 'The notes could not be sorted by date.';
    // The host stamps the stored result's early answer on the rows of its attempt; these two carry no attempt of their own.
    const answered = { task_phase: 'finalizing', outcome_final: false, outcome_phase: 'done', reason_code: 'final_message',
        rounds: 17, outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } } };
    const f = fixture(t, page([
        row('progress:1', 'Counting it again', { task_id: open, is_progress: true, narration: true, ...answered }),
        row('chat:2', '', { task_id: open, role: 'system', system_type: 'task_summary', task_attempt: 1, status: 'completed',
            outcome_axes: stop(earlier), outcome_phase: 'error', outcome_final: false, rounds: 4, tool_calls: 3,
            task_phase: 'unfinished' }),
        row('chat:3', 'The east bed holds sage.', { task_id: open, task_terminal_status: 'completed', ...answered }),
        // A summary that is its own task's ending still states its cause.
        row('progress:4', 'Sorting the notes', { task_id: settled, is_progress: true, narration: true }),
        row('chat:5', '', { task_id: settled, role: 'system', system_type: 'task_summary', status: 'completed',
            task_terminal_status: 'completed', outcome_axes: stop(own) }),
    ]));
    await f.refresh();
    const retried = walkCard(f.messages, open);
    const chip = retried.querySelector('[data-live-phase]');
    const label = chip.getAttribute('aria-label') || chip.textContent;
    assert.notEqual(retried.dataset.finished, '1');
    assert.match(label, /Finalizing/);
    assert.doesNotMatch(label, /Failed/);
    assert.equal(walkCard(f.messages, settled).querySelector('[data-live-phase]').textContent, 'Failed');
    assert.ok(markup.some(html => html.includes(own)), 'a card states the cause of its own ending');
    assert.ok(!markup.some(html => html.includes(earlier)), 'another attempt\'s cause is not the open attempt\'s');
    const retriedFacts = retried.querySelector('[data-live-facts]').innerHTML;
    const retriedMeta = retried.querySelector('[data-live-meta]').innerHTML;
    assert.doesNotMatch(retriedFacts, /4 · usable solve responses/, 'the earlier attempt\'s rounds do not own the open attempt\'s card');
    assert.doesNotMatch(retriedMeta, /3 tool calls/, 'the earlier attempt\'s calls do not own the open attempt\'s card either');
    assert.match(retriedFacts, /17 · usable solve responses/, 'the open attempt\'s own stamped facts carry its counters');
});

// One saved row, one bubble: a relay's live frame names the row as history does (row_client_message_id),
// while a host reply's client_message_id names the owner's submission and keys nothing.
const savedRelay = (seq, text = 'Same words') => row(`chat:${seq}`, text, {
    task_id: 'receiver', system_type: 'relay_entry', client_message_id: `relay:${seq}:receiver`,
    row_address: `2:${TS}:${seq}`, relay: { sender: { chat_id: 1, name: 'Main' }, summary: text },
});
const liveRelay = (saved) => ({ ...saved, content: saved.text, history_id: undefined, history_position: undefined,
    client_message_id: undefined, row_client_message_id: saved.client_message_id });

for (const order of ['live, then history', 'history, then live']) {
    test(`a relay drawn live and from history is one bubble (${order})`, async (t) => {
        const f = fixture(t);
        const saved = savedRelay(144070249);
        if (order.startsWith('live')) {
            await f.refresh();
            f.emit(liveRelay(saved));
            await f.refresh(page([saved]));
        } else {
            await f.refresh(page([saved]));
            f.emit(liveRelay(saved));
        }
        assert.equal(f.bubbles().length, 1);
        assert.equal(f.bubbles()[0].dataset.historyId, saved.history_id);
        assert.equal(f.bubbles()[0].dataset.clientMessageId, saved.client_message_id);
    });
}

test('two relays with the same words to one work stay two notes, live and after history', async (t) => {
    const f = fixture(t);
    await f.refresh();
    const rows = [savedRelay(101), savedRelay(102)];
    rows.forEach(saved => f.emit(liveRelay(saved)));
    assert.equal(f.bubbles().length, 2, 'their own names keep them apart');
    await f.refresh(page(rows));
    assert.equal(f.bubbles().length, 2);
});

test('the owner echo and its history row stay one bubble keyed by his id', async (t) => {
    const f = fixture(t);
    await f.refresh();
    const saved = row('chat:201', 'owner text', { role: 'user', client_message_id: 'owner:201', source: 'web' });
    f.emit({ ...saved, content: saved.text, history_id: undefined });
    await f.refresh(page([saved]));
    assert.equal(f.bubbles().length, 1);
    assert.equal(f.bubbles()[0].dataset.clientMessageId, 'owner:201');
});

for (const historyFirst of [true, false]) test(`a mounted skill Reply waits for its exact save (${historyFirst ? 'history' : 'receipt'} first)`, async (t) => {
    const chatId = 2, target = `row:${chatId}@2026-09-12T11:59:00.000Z#${'a'.repeat(12)}`;
    const digest = 'b'.repeat(64), address = `row:${chatId}@${TS}#${digest.slice(0, 12)}`;
    const quote = { address: target, chat_id: chatId, role: 'assistant', author_label: 'Ouroboros', snippet: 'Opening clue.' };
    const pending = `pending:chat:${chatId}@${TS}#${digest}`;
    const fields = { role: 'user', source: 'skill:synthetic', client_message_id: 'host-synthetic', chat_id: chatId, reply_to: quote };
    const saved = row('chat:203', 'Answer from the skill.', { ...fields, row_address: address });
    const receipt = { type: 'chat_row_saved', chat_id: chatId, ts: TS, pending_row: pending,
        row_address: address, stored_history_id: saved.history_id };
    let newest = page([]), revision = 0;
    const handlers = socketListeners(), sends = [];
    const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () => ({
        profile_scope: PREVIEW_SCOPE, ...(String(url).startsWith('/api/chat/history') ? newest : { active_direct_turns: [] }),
    }) }));
    const doc = globalThis.document;
    const priorSocket = globalThis.WebSocket;
    globalThis.WebSocket = { OPEN: 1 };
    const instance = createChatInstance({
        ws: roomSocket({ ws: { readyState: 1 }, on: handlers.on,
            isConnected: () => true, servingProfileScope: () => PREVIEW_SCOPE, send: (...args) => sends.push(args) }),
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
        chatId, idPrefix: 'chat', mountEl: mount, asPanel: true,
    });
    t.after(() => { instance.destroy(); restoreDom(prior); globalThis.WebSocket = priorSocket; });
    const refresh = async (messages) => {
        newest = page(messages);
        assert.equal((await instance.refreshHistory({ revision: ++revision })).painted, true);
    };
    await refresh([]);
    const feed = doc.byId.get('chat-messages');
    const bubbles = () => feed.querySelectorAll('.chat-bubble.user[data-client-message-id="host-synthetic"]');
    handlers.get('chat')({ ...fields, type: 'chat', ts: TS, content: saved.text, pending_row: pending });
    const [early] = bubbles();
    const quoted = early.querySelector('.chat-quote-main');
    assert.match(quoted.getAttribute('aria-label'), /Opening clue\./);
    // The real menu consumes the viewport and the nearest transcript row of this pointer target.
    doc.defaultView = Object.assign(globalThis.window, { innerWidth: 1000, getComputedStyle: globalThis.getComputedStyle });
    early.closest = selector => selector.startsWith('.chat-bubble, .chat-live-card') ? early : null;
    for (const open of feed.listeners.get('contextmenu')) open({ target: early, clientX: 40, clientY: 80, preventDefault() {} });
    const reply = doc.body.querySelector('[data-row-action="reply"]');
    assert.equal(reply.disabled, true);
    if (historyFirst) {
        await refresh([saved]);
        assert.equal(bubbles().length, 2, 'history can draw its own copy');
        assert.equal(early.dataset.rowAddress, undefined, 'client id alone cannot address the held frame');
        assert.equal(reply.disabled, true);
    }
    handlers.get('chat_row_saved')(receipt);
    if (!historyFirst) await refresh([saved]);
    assert.equal(bubbles().length, 1);
    assert.equal(bubbles()[0], early, 'the open menu protects its row during reconciliation');
    assert.equal(early.dataset.rowAddress, address);
    assert.equal(early.querySelector('.chat-quote-main'), quoted, 'the incoming Reply survived on the original node');
    assert.equal(doc.body.querySelector('[data-row-action="reply"]'), reply);
    assert.equal(reply.disabled, false);
    for (const press of reply.listeners.get('click')) press({ target: reply, stopPropagation() {} });
    const staged = JSON.parse(globalThis.sessionStorage.getItem(`ouro_chat_reply:${PREVIEW_SCOPE}:${chatId}`));
    assert.deepEqual([staged.address, staged.chat_id], [address, chatId]);
    assert.equal(sends.length, 0, 'the receipt and the menu only prepare a reply');
});

test("an owner message links its http(s) address live and from history, and Copy keeps the owner's words", async (t) => {
    const words = 'Read `https://e.com/a?b=1&c=2`, then <b>reply</b>.';
    const link = '<a class="md-link" href="https://e.com/a?b=1&amp;c=2" target="_blank" rel="noopener noreferrer">'
        + 'https://e.com/a?b=1&amp;c=2</a>';
    const message = (bubble) => bubble.innerHTML.match(/<div class="message" data-reply-body>[\s\S]*?<\/div>/)?.[0];
    const saved = row('chat:211', words, { role: 'user', client_message_id: 'owner:211', source: 'web' });
    const f = fixture(t);
    await f.refresh();
    f.emit({ ...saved, content: words, history_id: undefined });
    const live = f.bubbles()[0];
    assert.equal(message(live), `<div class="message" data-reply-body>Read \`${link}\`, then &lt;b&gt;reply&lt;/b&gt;.</div>`);
    const copied = [];
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: async (text) => copied.push(text) } });
    t.after(() => delete navigator.clipboard);
    const copy = live.children.find((node) => node.classList.contains('chat-message-copy'));
    for (const handler of copy.listeners.get('click')) await handler({ target: copy });
    assert.deepEqual(copied, [words]);
    // An earlier message with the same words arrives only from history.
    const earlier = row('chat:210', words, { role: 'user', client_message_id: 'owner:210', source: 'web',
        ts: '2026-09-12T11:00:00.000Z' });
    await f.refresh(page([earlier, saved]));
    const replayed = f.bubbles().find((bubble) => bubble.dataset.clientMessageId === 'owner:210');
    assert.equal(message(replayed), message(live), 'history paints the same linked words');
});

test('Markdown the page could not parse offers no passage, whatever the message says; an owner message still does', async (t) => {
    // Without the parser the marks show: `**dom** dom dom` puts its second "dom" at 8, a parsed page's third. Coordinates
    // saved from one reading must not be found in the other (docs/DESIGN.md "Replies").
    const f = fixture(t);
    await f.refresh();
    const mine = row('chat:231', '**dom** dom dom', { role: 'user', client_message_id: 'owner:231', source: 'web' });
    const hers = row('chat:232', '**dom** dom dom');
    for (const saved of [mine, hers]) f.emit({ ...saved, content: saved.text, history_id: undefined });
    const [owner, assistant] = f.bubbles();
    assert.match(owner.innerHTML, /<div class="message" data-reply-body>/, 'plain owner words have one reading');
    assert.doesNotMatch(assistant.innerHTML, /data-reply-body/, 'no parser here: no passage of it can be quoted');
    await f.refresh(page([mine, hers]));
    assert.doesNotMatch(f.bubbles().find((bubble) => bubble.innerHTML.includes('dom')
        && !bubble.dataset.clientMessageId).innerHTML, /data-reply-body/, 'history draws the same words the same way');
});

test("a host reply that names the owner's submission is drawn beside his bubble, not into it", async (t) => {
    const f = fixture(t);
    await f.refresh();
    const user = row('chat:301', 'owner request', { role: 'user', client_message_id: 'owner:301', source: 'web' });
    f.emit({ ...user, content: user.text, history_id: undefined });
    const reply = row('chat:302', 'Operation accepted', { role: 'system', system_type: 'command_reply',
        row_address: `2:${TS}:302` });
    f.emit({ ...reply, content: reply.text, history_id: undefined, client_message_id: 'owner:301' });
    assert.equal(f.bubbles().length, 2);
    assert.equal(f.bubbles()[1].dataset.clientMessageId, undefined);
    await f.refresh(page([user, reply]));
    assert.equal(f.bubbles().length, 2, 'history adopts the reply instead of adding a third row');
});

test('only an admitted newest read writes the saved preview; ↓\'s latest page refreshes it', async (t) => {
    offScreen(t);
    const recent = page([row('chat:900', 'Newest saved message')], 'page:recent', 'before:1');
    const older = (index) => page([row(`chat:${300 - index * 100}`, `Older ${index}`)], `page:${index}`,
        index < 3 ? `before:${index + 1}` : null);
    const f = fixture(t, recent, (cursor) => older(Number(cursor.split(':')[1])));
    await f.refresh();
    assert.deepEqual(savedTexts(), ['Newest saved message']);
    for (let n = 0; n < 3; n += 1) await scrollEdge(f);
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3']);
    assert.deepEqual(savedTexts(), ['Newest saved message'], 'an older page is never the room\'s newest text');
    // ↓ from older history reads the present as a `latest` page: that admitted window refreshes the preview too.
    f.respond(page([row('chat:900', 'Newest saved message'), row('chat:950', 'Arrived while reading')], 'page:recent', 'before:1'));
    globalThis.document.byId.get('chat-scroll-bottom').click();
    await settle(() => f.calls.length > 4 && savedTexts().length === 2);
    assert.deepEqual(f.calls.slice(4), [null]);
    assert.deepEqual(savedTexts(), ['Newest saved message', 'Arrived while reading']);
    const before = savedStore();
    // A newest window that could not read the conversation stream keeps the record; so does a refused read.
    await f.refresh({ ...page([]), window: { complete: false, truncated_by: ['chat_source_unavailable'] } });
    assert.equal(savedStore(), before);
    f.respond({ httpStatus: 503, body: { messages: [], error: 'history_source_unavailable',
        reason_code: 'history_source_unavailable', has_more: true, next_cursor: null } });
    await f.instance.refreshHistory({ revision: 90 });
    assert.equal(savedStore(), before);
    // A bounded window that is merely incomplete is still the room's newest text.
    await f.refresh({ ...page([row('chat:960', 'Bounded newest')]), window: { complete: false, truncated_by: ['quota'] } });
    assert.deepEqual(savedTexts(), ['Bounded newest']);
});

// One invariant for the saved text (#4549): it keeps exactly the rows this window's replay drew standing alone, as that
// replay drew them (chat.js `cardRows`), so the next opening paints nothing a card holds as the conversation's: a child's
// words (its lineage from its own row, a sibling or its parent's scheduling row) or a host row placed in its card.
test('the saved text keeps exactly the bubbles replay drew: never a card\'s rows, always deliveries, notices and a lone incident', async (t) => {
    const kid = (id, extra = {}) => ({ task_id: id, subagent_task_id: id, parent_task_id: 'root-1', root_task_id: 'root-1',
        delegation_role: 'subagent', ...extra });
    const photo = { system_type: 'photo', msg_type: 'photo', mime: 'image/png', caption: 'KID_A_PHOTO',
        download_url: `/api/tasks/kid-a/artifacts/chat-media-${'a'.repeat(64)}.png` };
    // A child's host incident is placed in its card (`card_row`); where the page has no such card it stands alone.
    const incident = (id) => kid(id, { role: 'system', system_type: 'terminal_incident', card_row: 'timeline',
        card_row_id: `final:${id}:terminal_incident` });
    const rows = [
        row('chat:1', 'OWNER_ASKS', { role: 'user' }),
        // The parent's scheduling row names its child: the only lineage kid-s has on this page.
        row('progress:2', 'kid-s scheduled', { ...kid('kid-s'), task_id: 'root-1', is_progress: true, subagent_event: 'scheduled',
            history_position: { source: 'progress', offset: 2 } }),
        row('chat:3', 'KID_S_ANSWER', { task_id: 'kid-s' }),
        row('chat:4', 'KID_A_LINE', kid('kid-a', { system_type: 'proactive_message' })),
        row('chat:5', 'KID_A_ANSWER', kid('kid-a', { task_terminal_status: 'completed' })),
        row('chat:6', 'KID_U_WORDS', kid('kid-u', { parent_task_id: 'gone', task_phase: 'unfinished' })),
        row('chat:7', 'KID_A_PHOTO', kid('kid-a', photo)),
        row('chat:8', 'STEER_NOT_DELIVERED', { role: 'system', system_type: 'steer_not_delivered', task_id: 'kid-a' }),
        row('chat:9', 'ROOT_ANSWER', { task_id: 'root-1', root_task_id: 'root-1', delegation_role: 'root',
            task_terminal_status: 'completed' }),
        row('chat:10', 'SYSTEM_NOTE', { role: 'system' }),
        row('chat:11', 'KID_A_INCIDENT', incident('kid-a')),
        row('chat:12', 'LONE_INCIDENT', incident('kid-elsewhere')),
        // The owner's row naming a child's open task is the owner's, whatever phase that task lends its rows.
        row('chat:13', 'OWNER_NAMES_KID', { role: 'user', task_id: 'kid-u', task_phase: 'unfinished' }),
    ];
    const f = fixture(t, page(rows));
    await f.refresh();
    // A delivered photo keeps its row's identity on its gallery item, inside its bubble.
    const rowIds = (node) => [node.dataset?.historyId, ...(node.children || []).flatMap(rowIds)].filter(Boolean);
    const drawn = f.bubbles().map((node) => rowIds(node)[0]).filter(Boolean).sort();
    assert.deepEqual(drawn, ['chat:1', 'chat:10', 'chat:12', 'chat:13', 'chat:7', 'chat:8', 'chat:9'], 'the rest are in their cards');
    assert.deepEqual(savedRows().map((item) => item.id).sort(), drawn, 'the saved text is exactly what was drawn');
    assert.equal(walkCard(f.messages, 'kid-elsewhere'), null, 'the lone incident mints no card');
    for (const id of ['kid-s', 'kid-a', 'kid-u']) assert.ok(walkCard(f.messages, id), `${id} has its card`);
    // A child whose ending is not confirmed keeps its words in its card, never called done (#4549).
    const unsure = walkCard(f.messages, 'kid-u');
    assert.notEqual(unsure.dataset.finished, '1');
    assert.notEqual(unsure.querySelector('[data-live-phase]')?.dataset.phase, 'done');
    assert.equal(unsure.dataset.inert, '1');
    assert.match(unsure.querySelector('[data-live-meta]')?.innerHTML || '', /Activity unconfirmed/);
    unsure.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
    const walk = (node) => [node, ...(node.children || []).flatMap(walk)];
    assert.deepEqual(walk(unsure).filter((node) => String(node.className || '').includes('chat-live-line'))
        .map((node) => node.dataset.liveLineKey), ['history-chat-6'], 'its words are a line of its card');
    assert.equal(unsure.parentNode, f.messages, 'shown alone: its parent has no evidence here');
    assert.equal(walkCard(f.messages, 'gone'), null, 'and it mints no parent');
});

// #4549: a legacy report without lineage stands as a bubble until an older page sends it again with the lineage it
// recovered, or teaches that lineage by another row (a pruned result: no read sends the report again). Its card takes it
// then: one place in the feed, and none in the text another window paints before its own read: the older page forgets
// that text, the next newest read writes it again.
for (const [by, older] of [
    ['its own row, sent again', (report, lineage) => [{ ...report, ...lineage, task_phase: 'unfinished' }]],
    ['its parent\'s scheduling row', (report, lineage) => [row('progress:2', 'kid-1 scheduled', { ...lineage, task_id: 'root-1',
        is_progress: true, subagent_event: 'scheduled', history_position: { source: 'progress', offset: 2 } })]],
]) test(`a report whose lineage comes with ${by} leaves the feed and the saved text at once, alone`, async (t) => {
    offScreen(t);
    const lineage = { subagent_task_id: 'kid-1', parent_task_id: 'root-1', root_task_id: 'root-1', delegation_role: 'subagent' };
    const report = row('chat:20', 'SAME WORDS', { task_id: 'kid-1', ts: '2026-09-12T12:00:01.000Z' });
    const newest = page([report, row('chat:21', 'SAME WORDS', { ts: '2026-09-12T12:00:02.000Z' }),
        row('chat:30', 'ROOT_DIGEST', { task_id: 'root-1', task_terminal_status: 'completed', ts: '2026-09-12T12:00:03.000Z' })],
    'page:recent', 'page:older');
    const f = fixture(t, newest, async () => page(older(report, lineage), 'page:older'));
    await f.refresh();
    const ids = () => f.bubbles().map((node) => node.dataset.historyId);
    assert.deepEqual(ids(), ['chat:20', 'chat:21', 'chat:30']);
    await f.clickOlder();
    assert.ok(walkCard(f.messages, 'kid-1'), 'the child has its card');
    assert.deepEqual(ids(), ['chat:21', 'chat:30'], 'the report left the feed, the same words beside it did not');
    assert.equal(localStorage.getItem(PREVIEW_ROOM), null, 'the older page that moved it writes no older text');
    await f.refresh(newest);
    assert.deepEqual(ids(), ['chat:21', 'chat:30']);
    assert.deepEqual(savedRows().map((item) => item.id), ['chat:21', 'chat:30'], 'and the saved text, by its id alone');
});

test('a scroll frame checks two held reports together and moves only the one released, without fetching (#4549)', async (t) => {
    const children = ['kid-1', 'kid-2'];
    const reports = children.map((task_id, index) => row(`chat:${20 + index}`, `LEGACY_REPORT_${index}`, { task_id }));
    const newest = page([...reports, row('chat:30', 'ROOT_DIGEST', { task_id: 'root-1', task_terminal_status: 'completed' })],
        'page:recent', 'page:older');
    const f = fixture(t, newest, async () => page(children.map((id, index) => row(`progress:${2 + index}`, `${id} scheduled`, {
        subagent_task_id: id, parent_task_id: 'root-1', root_task_id: 'root-1', delegation_role: 'subagent', task_id: 'root-1',
        is_progress: true, subagent_event: 'scheduled', history_position: { source: 'progress', offset: 2 + index },
    })), 'page:older'));
    await f.refresh();
    await f.clickOlder();  // both are still on screen
    const [first, second, digest] = f.bubbles();
    assert.deepEqual(f.bubbles().map((node) => node.dataset.historyId), ['chat:20', 'chat:21', 'chat:30']);
    assert.equal(localStorage.getItem(PREVIEW_ROOM), null, 'another window paints neither report');
    for (const id of children) assert.ok(walkCard(f.messages, id), `${id}'s card waits for its report`);
    nextFrame();
    const reads = f.calls.slice();
    const query = f.messages.querySelectorAll.bind(f.messages);
    let scans = 0;
    f.messages.querySelectorAll = selector => {
        if (selector === '[data-history-id]') scans++;
        return query(selector);
    };
    const scroll = () => {
        for (const handler of f.messages.listeners.get('scroll')) handler({ target: f.messages });
        nextFrame();
    };
    scroll();
    assert.equal(scans, 1, 'one feed-wide eligibility scan for two held reports');
    assert.deepEqual(f.bubbles(), [first, second, digest]);
    first.getBoundingClientRect = () => ({ top: 1000, bottom: 1020, left: 0, right: 100, width: 100, height: 20 });
    scroll();
    assert.deepEqual(f.bubbles(), [second, digest], 'the reader still holds exactly the second report');
    assert.deepEqual(f.calls, reads, 'a scroll frame uses the corrected rows already in memory');
    const card = walkCard(f.messages, 'kid-1');
    card.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
    assert.ok(card.querySelector('[data-history-id="chat:20"]') || card.querySelector('[data-source-history-id="chat:20"]'),
        'the first landed in its card, not merely removed');
});

// The parent's control (R5, Neon): a known child's row that stays standing alone, a question here, is no row replay
// moves. A second read updates it where it is, on screen or off, and neither holds it back nor draws it again.
test('a known child\'s question is updated in its own node by every read, on screen or off (#4549)', async (t) => {
    const lineage = { subagent_task_id: 'kid-q', parent_task_id: 'root-1', root_task_id: 'root-1', delegation_role: 'subagent' };
    const quiz = (extra) => ({ quiz_id: 'q-60', state: 'answered', answered_index: 0, ...extra });
    const rows = (extra = {}) => page([
        row('chat:50', 'KID_REPORT', { task_id: 'kid-q', ...lineage, task_terminal_status: 'completed' }),
        row('chat:60', 'Merge now?', { msg_type: 'quiz', task_id: 'kid-q', ...lineage,
            quiz: { ...quiz(extra), options: [{ label: 'Yes' }, { label: 'No' }] } }),
        { role: 'system', text: '', is_progress: false, system_type: 'quiz_answer', task_id: 'kid-q', ts: TS, quiz: quiz(extra) },
    ]);
    const owed = { kind: 'answer', state: 'owed' };
    const f = fixture(t, rows({ question_delivery: owed }));
    await f.refresh();
    const cardOf = () => f.messages.children.flatMap((node) => node.children || [])
        .find((node) => node.classList?.contains('chat-quiz-card') && node.dataset.quizId === 'q-60');
    const card = cardOf();
    const status = () => cardOf().querySelector('.chat-quiz-status-text').textContent;
    assert.equal(status(), 'Answer recorded · delivery pending');
    await f.refresh(rows());  // on screen
    assert.equal(cardOf(), card, 'the same node');
    assert.equal(status(), 'You answered', 'updated by the read, not held back');
    offScreen(t);
    await f.refresh(rows({ question_delivery: owed }));
    assert.equal(cardOf(), card, 'off screen too: never released and drawn again');
    assert.equal(status(), 'Answer recorded · delivery pending');
});

test('a selected report stays where it is until it can move, already out of the saved text', async (t) => {
    const lineage = { subagent_task_id: 'kid-1', parent_task_id: 'root-1', root_task_id: 'root-1', delegation_role: 'subagent' };
    const report = row('chat:20', 'LEGACY_REPORT', { task_id: 'kid-1' });
    const newest = page([report, row('chat:30', 'ROOT_DIGEST', { task_id: 'root-1', task_terminal_status: 'completed' })],
        'page:recent', 'page:older');
    const f = fixture(t, newest, async () => page([{ ...report, ...lineage, task_phase: 'unfinished' }], 'page:older'));
    await f.refresh();
    await f.clickOlder();  // on screen: the reader keeps it
    assert.deepEqual(f.bubbles().map((node) => node.dataset.historyId), ['chat:20', 'chat:30']);
    assert.equal(localStorage.getItem(PREVIEW_ROOM), null, 'another window paints no copy of it');
    await f.refresh(newest);
    assert.deepEqual(f.bubbles().map((node) => node.dataset.historyId), ['chat:20', 'chat:30'], 'still held here');
    assert.deepEqual(savedRows().map((item) => item.id), ['chat:30'], 'the next newest read saves the digest alone');
});

test('a newest read answered after its room left writes nothing', async (t) => {
    const f = fixture(t, page([row('chat:100', 'Read while shown')]));
    await f.refresh();
    let release;
    f.respond(new Promise((resolve) => { release = resolve; }));
    const pending = f.instance.refreshHistory({ revision: 7 });
    await settle(() => f.calls.length === 2);
    f.instance.leave();
    release(page([row('chat:200', 'Answered after the room left')]));
    await pending;
    await settle();
    assert.deepEqual(savedTexts(), ['Read while shown'], 'a late answer is no admitted window');
    assert.equal(f.bubbles().some((node) => node.innerHTML.includes('Answered after')), false);
});

const seedPreview = (rows, key = PREVIEW_ROOM) => () => {
    localStorage.setItem(PREVIEW_KEY, PREVIEW_RECORD);
    localStorage.setItem(key, JSON.stringify({ read: 1, ...JSON.parse(PREVIEW_RECORD), rows }));
};
const SAVED_ROWS = [{ id: 'chat:5', role: 'user', text: 'Saved question', speaker: 'You' },
    { id: 'chat:6', role: 'assistant', text: 'Saved <b>answer</b>\nsecond line', speaker: 'Ouroboros' }];
const previewNode = (f) => f.messages.children.find((node) => node.dataset.savedPreview === 'true');

test('a warm opening paints the saved text before its first read, grants it nothing, and the read replaces it', async (t) => {
    let release;
    const f = fixture(t, new Promise((resolve) => { release = resolve; }), null, { seed: seedPreview(SAVED_ROWS) });
    await settle(() => f.calls.length === 1);
    const shown = previewNode(f);
    assert.ok(shown, 'painted while the first read is out');
    assert.equal(shown.children[0].textContent, 'Saved text preview · updating');
    assert.deepEqual(shown.children.slice(1).map((node) => [node.className, node.dataset.previewHistoryId,
        node.children.map((part) => part.textContent)]), [
        ['chat-bubble user', 'chat:5', ['You', 'Saved question']],
        ['chat-bubble assistant', 'chat:6', ['Ouroboros', 'Saved <b>answer</b>\nsecond line']]]);
    for (const selector of ['button', 'a', '[data-history-id]']) {
        assert.equal(shown.querySelectorAll(selector).length, 0, `no ${selector}: no action, link or history identity`);
    }
    assert.equal(f.instance.hasPaintedHistory(), false);
    assert.equal(f.instance.hasPaintedWords(), true, 'the docked panel comes in with the saved text (app.js)');
    assert.equal(f.messages.dataset.historyHydrated, undefined);
    // The reader never moved: whatever the painted text did to the layout, the first canonical read opens at the newest
    // message.
    f.messages.scrollTop = 0;
    release(page([row('chat:6', 'Canonical answer'), row('chat:7', 'Fresh answer')]));
    await settle(() => f.messages.dataset.historyHydrated === 'true');
    assert.ok(f.messages.scrollHeight > 0);
    assert.equal(f.messages.scrollTop, f.messages.scrollHeight, 'the first canonical read opens at the newest message');
    assert.equal(previewNode(f), undefined, 'the canonical page replaces it');
    assert.deepEqual(f.bubbles().map((node) => node.dataset.historyId), ['chat:6', 'chat:7']);
    assert.equal(f.instance.hasPaintedHistory(), true);
    assert.deepEqual(savedTexts(), ['Canonical answer', 'Fresh answer']);
});

test('matching history paints even while the room cannot show saved text', async (t) => {
    const read = held();
    const f = fixture(t, read.promise, null, { seed: seedPreview(SAVED_ROWS), canShowSavedProfile: () => false });
    await settle(() => f.calls.length === 1);
    assert.deepEqual(f.calls, [null]);
    assert.equal(previewNode(f), undefined, 'a room can fetch history without preview eligibility');
    assert.equal(f.instance.hasPaintedHistory(), false);
    read.release(page([row('chat:10', 'Matching history')]));
    await settle(() => f.instance.hasPaintedHistory());
    assert.equal(f.instance.hasPaintedHistory(), true);
    assert.deepEqual(f.bubbles().map(node => node.dataset.historyId), ['chat:10']);
});

// Opus F4 (#4211): after a disconnect only the current socket proves the profile (ws.js canShowSavedProfile), and an
// opening shows its saved text once. A room opened in that gap paints it when the proof arrives, once, unless a
// canonical read landed first.
test('an opening held back by the socket\'s missing proof paints its saved text when the proof arrives', async (t) => {
    const read = held();
    let proven = false;
    const f = fixture(t, read.promise, null, { seed: seedPreview(SAVED_ROWS), canShowSavedProfile: () => proven });
    await settle(() => f.calls.length === 1);
    assert.equal(previewNode(f), undefined, 'this socket has not proven the profile yet');
    assert.equal(f.instance.hasPaintedWords(), false);
    proven = true;
    f.proveProfile();
    assert.equal(previewNode(f)?.children[0].textContent, 'Saved text preview · updating', 'painted while the read is out');
    assert.equal(f.instance.hasPaintedWords(), true);
    assert.equal(f.instance.hasPaintedHistory(), false);
    read.release(page([row('chat:6', 'Canonical answer')]));
    await settle(() => f.messages.dataset.historyHydrated === 'true');
    assert.equal(previewNode(f), undefined, 'the canonical page replaces it');
    f.proveProfile();  // a later socket's proof
    assert.equal(previewNode(f), undefined, 'once, and never over canonical history');
});

// Astra 7, neon 3: the opening's first read failed before the proof came (Retry stands); the copy painted then says
// it is not current, never that it is updating.
test('saved text painted on the proof after the first read failed says it is not current', async (t) => {
    const read = held();
    let proven = false;
    const f = fixture(t, read.promise, null, { seed: seedPreview(SAVED_ROWS), canShowSavedProfile: () => proven });
    await settle(() => f.calls.length === 1);
    read.release({ httpStatus: 500, body: { error: 'Internal error' } });
    const retry = () => f.messages.querySelector('.chat-load-older')?.querySelector('.chat-load-older-btn');
    await settle(() => retry()?.textContent === 'Retry loading messages');
    assert.equal(retry()?.textContent, 'Retry loading messages', 'the failed read offers Retry');
    proven = true;
    f.proveProfile();
    assert.equal(previewNode(f)?.children[0].textContent, 'Saved text preview · not current');
    assert.ok(f.messages.firstElementChild === retry().parentNode, 'the late preview leaves Retry at the history edge');
});

// Astra 9: a room away hears no socket frame (room_retire.js roomSocket), the proof too. An opening that left before
// its read landed and comes back once the page's socket proved the profile spends its one attempt on that return.
test('an opening away when the proof came paints its saved text on its return, once', async (t) => {
    const read = held();
    let proven = false;
    const f = fixture(t, read.promise, null, { seed: seedPreview(SAVED_ROWS), canShowSavedProfile: () => proven });
    await settle(() => f.calls.length === 1);
    assert.equal(previewNode(f), undefined, 'this socket has not proven the profile yet');
    f.instance.leave();  // room_retire.js `leave`: the room leaves, its socket view pauses
    f.instance.ws.pause();
    proven = true;  // the page's socket proves the profile; the room away hears nothing of it
    read.release(page([row('chat:6', 'Answered after the room left')]));
    await settle();
    assert.equal(previewNode(f), undefined, 'a room away paints nothing');
    const back = held();
    f.respond(back.promise);
    f.instance.stay();  // room_retire.js `show`: back, its socket view resumes and the room reads what it missed
    f.instance.ws.resume();
    await settle(() => f.calls.length === 2);
    assert.equal(previewNode(f)?.children[0].textContent, 'Saved text preview · updating', 'painted as its return reads');
    assert.equal(f.instance.hasPaintedWords(), true);
    back.release(page([row('chat:7', 'Canonical answer')]));
    await settle(() => f.messages.dataset.historyHydrated === 'true');
    assert.equal(previewNode(f), undefined, 'the canonical page replaces it');
    f.proveProfile();
    assert.equal(previewNode(f), undefined, 'once');
});

// Astra 9: the return paints where the proof came as the room comes back on screen, before the preferences its return
// asks for or the read that follows them; holding the preferences holds nothing of it.
test('an opening away when the proof came paints its saved text as it comes back, before its preferences answer', async (t) => {
    const read = held();
    let proven = false;
    const f = fixture(t, read.promise, null, { seed: seedPreview(SAVED_ROWS), canShowSavedProfile: () => proven });
    await settle(() => f.calls.length === 1);
    f.instance.leave();
    f.instance.ws.pause();
    proven = true;  // the page's socket proves the profile; the room away hears nothing of it
    read.release(page([row('chat:6', 'Answered after the room left')]));
    await settle();
    const prefs = held(), host = globalThis.fetch, asked = [];
    globalThis.fetch = (url, init) => (String(url).startsWith('/api/ui/preferences')
        ? (asked.push(url), prefs.promise.then(() => host(url, init))) : host(url, init));
    const back = held();
    f.respond(back.promise);
    f.instance.stay();
    f.instance.ws.resume();
    assert.equal(asked.length, 1, 'its return asks for the preferences, held here');
    assert.equal(previewNode(f)?.children[0].textContent, 'Saved text preview · updating', 'painted as it comes back');
    assert.equal(f.calls.length, 1, 'before its return reads');
    prefs.release();
    await settle(() => f.calls.length === 2);
    assert.equal(f.calls.length, 2, 'the return reads once the preferences answer');
    back.release(page([row('chat:7', 'Canonical answer')]));
    await settle(() => f.messages.dataset.historyHydrated === 'true');
    assert.equal(previewNode(f), undefined, 'the canonical page replaces it');
});

test('a proof after the canonical read paints no saved text over it', async (t) => {
    let proven = false;
    const f = fixture(t, page([row('chat:6', 'Canonical answer')]), null,
        { seed: seedPreview(SAVED_ROWS), canShowSavedProfile: () => proven });
    await settle(() => f.messages.dataset.historyHydrated === 'true');
    proven = true;
    f.proveProfile();
    assert.equal(previewNode(f), undefined, 'the canonical page stands alone');
    assert.deepEqual(f.bubbles().map(node => node.dataset.historyId), ['chat:6']);
});

// The paint its caller names (app.js: a Project's opening, its Retry) says so on the read it makes; any other is the
// read receipt's own (history_attribution.py).
test('a paint whose caller names its action says so on its read; one that names none is a receipt\'s', async (t) => {
    const f = fixture(t, page([row('chat:1', 'Answer')]));
    await settle(() => f.messages.dataset.historyHydrated === 'true');
    const reason = () => f.urls.at(-1).searchParams.get('reason');
    const reads = f.urls.length;
    await f.instance.refreshHistory({ revision: 1, why: { reason: 'retry' } });
    assert.equal(f.urls.length, reads + 1);
    assert.equal(reason(), 'retry');
    await f.instance.refreshHistory({ revision: 2 });
    assert.equal(reason(), 'read_receipt');
});

test('the opening\'s one retry is spent on the first proof, even one that still refused', async (t) => {
    const read = held();
    let permits = false;
    const f = fixture(t, read.promise, null, { seed: seedPreview(SAVED_ROWS), canShowSavedProfile: () => permits });
    await settle(() => f.calls.length === 1);
    f.proveProfile();  // a proof that still does not permit it (another profile's, say)
    permits = true;
    f.proveProfile();
    assert.equal(previewNode(f), undefined, 'once');
    read.release(page([]));
    await settle(() => f.messages.dataset.historyHydrated === 'true');
});

test('a confirmed different history profile retires painted text without erasing the saved room', async (t) => {
    const read = held();
    const f = fixture(t, read.promise, null, { seed: seedPreview(SAVED_ROWS) });
    await settle(() => f.calls.length === 1);
    assert.ok(previewNode(f), 'the currently eligible document shows its own saved preview');
    const saved = savedStore();
    const otherScope = PREVIEW_SCOPE === '0'.repeat(16) ? '1'.repeat(16) : '0'.repeat(16);
    read.release({ ...page([]), profile_scope: otherScope });
    await settle(() => !previewNode(f));
    assert.equal(previewNode(f), undefined);
    assert.equal(f.instance.hasPaintedHistory(), false);
    assert.equal(savedStore(), saved);
    await f.refresh(page([row('chat:20', 'Current history')]));
    assert.deepEqual(f.bubbles().map(node => node.dataset.historyId), ['chat:20']);
});

for (const status of [500, 401]) test(`a warm opening whose first read fails with ${status} ${status === 401 ? 'discards the saved text at once' : 'keeps it, not current, beside Retry'}`, async (t) => {
    const f = fixture(t, { httpStatus: status, body: { error: 'Controlled history failure' } }, null,
        { seed: seedPreview(SAVED_ROWS) });
    await settle(() => f.calls.length === 1 && (status === 401 ? !previewNode(f) : /not current/.test(previewNode(f)?.children[0].textContent)));
    const retry = f.messages.querySelector('.chat-load-older')?.querySelector('.chat-load-older-btn');
    assert.equal(retry?.textContent, 'Retry loading messages');
    assert.equal(f.instance.hasPaintedHistory(), false);
    if (status === 401) {
        assert.equal(previewNode(f), undefined);
        assert.equal(savedStore(), '[]', 'a refused session keeps no conversation text');
        return;
    }
    assert.equal(previewNode(f).children[0].textContent, 'Saved text preview · not current');
    assert.deepEqual(savedTexts(), ['Saved question', 'Saved <b>answer</b>\nsecond line'], 'a transient failure erases nothing');
});

// Every history read the room makes passes one door (chat.js fetchHistory): its newest read, a page, ↓'s latest page and
// arrivals alike. Any of them refused for authentication takes this origin's saved text; a page that merely failed takes
// nothing (its Retry is the room's, the saved text is not its statement).
for (const [read, status] of [['older', 401], ['older', 403], ['latest', 401], ['older', 500], ['latest', 503]]) {
    test(`a ${read} page answered ${status} ${status < 500 ? 'erases' : 'keeps'} the saved text`, async (t) => {
        offScreen(t);
        const answer = { httpStatus: status, body: { error: 'Owner session required.' } };
        const recent = page([row('chat:900', 'Newest saved message')], 'page:recent', 'before:1');
        const older = (index) => page([row(`chat:${300 - index * 100}`, `Older ${index}`)], `page:${index}`,
            index < 3 ? `before:${index + 1}` : null);
        const f = fixture(t, recent, (cursor) => (read === 'older' ? answer : older(Number(cursor.split(':')[1]))));
        await f.refresh();
        assert.deepEqual(savedTexts(), ['Newest saved message']);
        if (read === 'older') {
            await f.clickOlder();
            assert.deepEqual(f.calls, [null, 'before:1']);
        } else {
            // Read far enough back that the present is released: ↓ then reads it as a `latest` page.
            for (let n = 0; n < 3; n += 1) await scrollEdge(f);
            f.respond(answer);
            globalThis.document.byId.get('chat-scroll-bottom').click();
            await settle(() => f.calls.length > 4);
            assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3', null]);
        }
        await settle(() => savedStore() === '[]');
        if (status < 500) assert.equal(savedStore(), '[]', 'a refused session keeps no conversation text');
        else assert.deepEqual(savedTexts(), ['Newest saved message'], 'a failed page erases nothing');
    });
}

test('the saved preview keeps the feed\'s order: an accepted delayed arrival lands where its time puts it', async (t) => {
    // Reproduction from the R1 review (Astra): A 12:00, B 12:02, then C arrives stamped 12:01.
    const earlier = row('chat:1', 'Earlier answer', { ts: '2026-09-12T12:00:00Z' });
    const newer = row('chat:2', 'Newer question', { role: 'user', ts: '2026-09-12T12:02:00Z' });
    const delayed = row('chat:3', 'Delayed older answer', { ts: '2026-09-12T12:01:00Z' });
    const f = fixture(t, { ...page([earlier, newer]), after_cursor: 'after:recent' }, (cursor) => {
        assert.equal(cursor, 'after:recent');
        return { messages: [delayed], after_cursor: 'after:delta',
            window: { complete: true, truncated_by: [], latest_message: { history_id: 'chat:3', out_of_order: true } } };
    });
    await f.refresh();
    await f.refresh();
    assert.deepEqual(f.calls, [null, 'after:recent'], 'the arrivals read, not a newest page, brought the row');
    const saved = () => savedRows().map((item) => item.id);
    assert.deepEqual(f.bubbles().map((node) => node.dataset.historyId), ['chat:1', 'chat:3', 'chat:2']);
    assert.deepEqual(saved(), ['chat:1', 'chat:3', 'chat:2'], 'reopening must not reorder the accepted conversation');
});

test('a newest window listing a delayed row after newer ones is saved in the order the feed draws it', async (t) => {
    const rows = [row('chat:1', 'A', { ts: '2026-09-12T12:00:00Z' }), row('chat:2', 'B', { role: 'user', ts: '2026-09-12T12:02:00Z' }),
        row('chat:3', 'C, delivered late', { ts: '2026-09-12T12:01:00Z' })];
    const f = fixture(t, page(rows));
    await f.refresh();
    assert.deepEqual(f.bubbles().map((node) => node.dataset.historyId), ['chat:1', 'chat:3', 'chat:2']);
    assert.deepEqual(savedRows().map((item) => item.id), ['chat:1', 'chat:3', 'chat:2']);
});

// Equal times: the feed (insertTimelineNode) breaks the tie by stream position, comparing the source as text, so after a
// log rotation `chat:rotation-10` stands before `chat:rotation-9` however the read lists them. The saved preview must
// read the same as the canonical feed, from a newest window and from an arrival.
const sameInstant = (source, offset) => ({ ts: '2026-09-12T12:00:00.000Z', history_position: { source, offset } });

test('equal times: a newest window is saved in the order the feed draws it, by stream position', async (t) => {
    const f = fixture(t, page([row('chat:500', 'Older log, later offset', sameInstant('chat:rotation-9', 500)),
        row('chat:0', 'Newer log, same millisecond', sameInstant('chat:rotation-10', 0)),
        row('chat:20', 'Same log, earlier offset', sameInstant('chat:rotation-9', 20))]));
    await f.refresh();
    const canonical = f.bubbles().map((node) => node.dataset.historyId);
    assert.deepEqual(canonical, ['chat:0', 'chat:20', 'chat:500'], 'the feed orders the tie by position');
    assert.deepEqual(savedRows().map((item) => item.id), canonical);
});

test('equal times: an accepted arrival is saved where the feed places it', async (t) => {
    const f = fixture(t, { ...page([row('chat:1', 'Earlier', { ts: '2026-09-12T11:59:00.000Z' }),
        row('chat:500', 'Same instant, older log', sameInstant('chat:rotation-9', 500))]), after_cursor: 'after:recent' },
    () => ({ messages: [row('chat:0', 'Same instant, newer log', sameInstant('chat:rotation-10', 0))], after_cursor: 'after:delta',
        window: { complete: true, truncated_by: [], latest_message: { history_id: 'chat:0' } } }));
    await f.refresh();
    await f.refresh();
    assert.deepEqual(f.calls, [null, 'after:recent'], 'the arrivals read brought the row');
    const canonical = f.bubbles().map((node) => node.dataset.historyId);
    assert.deepEqual(canonical, ['chat:1', 'chat:0', 'chat:500']);
    assert.deepEqual(savedRows().map((item) => item.id), canonical);
});

test('a newest read refused while the Project registry cannot be read keeps the feed and says so', async (t) => {
    // Main answers 503 history_source_unavailable when its rows cannot be told from a Project's (#3067).
    const f = fixture(t, page([row('chat:10', 'Shown before the refusal')], 'initial', 'older'));
    await f.refresh();
    const shown = f.bubbles();
    f.respond({ httpStatus: 503, body: { messages: [], error: 'history_source_unavailable',
        reason_code: 'history_source_unavailable', has_more: true, next_cursor: null,
        window: { complete: false, truncated_by: ['history_source_unavailable'] } } });
    await f.instance.refreshHistory({ revision: 91 });
    await settle();
    assert.deepEqual(f.bubbles(), shown, 'the refused read removes nothing it shows');
    assert.match(toastMessages(document.body).join(' '), /Some saved history could not be loaded/, 'the room says its source is unavailable');
});

for (const failed of [false, true]) test(`a room return and its paint receipt share one ${failed ? 'failed' : 'successful'} recent read`, async (t) => {
    const f = fixture(t, page([row('chat:1', 'Before leaving')]));
    await f.refresh();
    f.instance.leave();
    f.instance.stay();
    f.respond(failed ? { httpStatus: 503, body: { error: 'unavailable' } } : page([row('chat:2', 'While away')]));
    const before = f.calls.length;
    f.reconnect({ resumed: true });
    const receipt = await f.instance.refreshHistory({ revision: 100 });
    for (let n = 0; n < 4; n += 1) await new Promise(setImmediate);
    assert.deepEqual(f.calls.slice(before), [null], 'one return, one recent read, including after a failure');
    assert.equal(receipt.painted, !failed);
    assert.equal(f.bubbles().at(-1).dataset.historyId, failed ? 'chat:1' : 'chat:2');
    assert.ok(f.bubbles().at(-1).innerHTML.includes(failed ? 'Before leaving' : 'While away'));
});

test('an actual reconnect during a recent read still owes a fresh read after that request', async (t) => {
    const f = fixture(t, page([row('chat:1', 'First')]));
    await f.refresh();
    let release;
    f.respond(new Promise(resolve => { release = resolve; }));
    const before = f.calls.length;
    const painting = f.instance.refreshHistory({ revision: 100 });
    await new Promise(setImmediate);
    assert.deepEqual(f.calls.slice(before), [null]);
    f.reconnect();
    await new Promise(setImmediate);
    release(page([row('chat:2', 'Reconnected')]));
    await painting;
    for (let n = 0; n < 4; n += 1) await new Promise(setImmediate);
    assert.deepEqual(f.calls.slice(before), [null, null], 'the true reconnect must not join a request from before it');
});

test('a live completion re-fetches saved history after initial hydration has settled', async t => {
    const f = fixture(t, page([row('chat:1', 'Already loaded')]));
    await f.refresh();
    t.mock.timers.enable({ apis: ['setTimeout'] });
    f.emit({ task_id: 'completed', role: 'assistant', is_progress: true, content: 'Working', ts: TS });
    const card = walkCard(f.messages, 'completed');
    assert.ok(card);
    assert.equal(card.dataset.finished, '0');
    const before = f.calls.length;
    f.respond(page([row('chat:2', 'Saved after completion')]));
    f.emitLog({ type: 'task_done', task_id: 'completed', status: 'completed', ts: TS });
    assert.equal(card.dataset.finished, '1');
    t.mock.timers.tick(699);
    await new Promise(setImmediate);
    assert.equal(f.calls.length, before, 'completion keeps the existing 700ms debounce');
    t.mock.timers.tick(1);
    for (let n = 0; n < 5; n += 1) await new Promise(setImmediate);
    assert.deepEqual(f.calls.slice(before), [null], 'the settled hydration promise cannot swallow a new fetch');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:2'), 'the newly saved row reaches the room');
});

test('reconnects queued behind an older read share one covering read', async t => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    const old = held(), fresh = held();
    f.respond(old.promise);
    const before = f.calls.length;
    const painting = f.instance.refreshHistory({ revision: 80 });
    await drain();
    f.disconnect(); f.reconnect();
    await drain();
    f.disconnect(); f.reconnect();
    await drain();
    f.respond(fresh.promise);
    // Even with an arrivals cursor available, reconnect must re-read the whole newest page.
    old.release({ ...page(presentRows(901), 'page:recent', 'before:1'), after_cursor: 'after:old' });
    await drain();
    fresh.release(page(presentRows(905), 'page:recent', 'before:1'));
    await painting;
    await drain();
    assert.deepEqual(f.calls.slice(before), [null, null], 'queued reconnects share the one covering read');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:905'), 'the covering read reaches the room');
});

// ↓ "when the present is already loaded moves there and follows without a read" (DESIGN "History edges"), and a ↓
// whose present must be read is never dropped by another read still in flight: it waits for no unrelated read.
const held = () => { let release; const promise = new Promise(resolve => { release = resolve; }); return { promise, release }; };
const drain = async (n = 30) => { for (let i = 0; i < n; i += 1) await new Promise(resolve => setTimeout(resolve, 0)); };
const presentRows = (top) => Array.from({ length: 30 }, (_, i) => row(`chat:${top - 29 + i}`, `Present ${top - 29 + i}`));
const pressLatest = () => globalThis.document.byId.get('chat-scroll-bottom').click();
const atBottom = f => f.messages.scrollTop === f.messages.scrollHeight;

test('↓ at the loaded present follows at once while an older page is still being read', async (t) => {
    const older = held();
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'), () => older.promise);
    await f.refresh();
    readUp(f);
    void f.clickOlder();
    await drain();
    assert.deepEqual(f.calls, [null, 'before:1'], 'the older read is in flight');
    pressLatest();
    await drain();
    try {
        assert.equal(atBottom(f), true, 'the loaded present is reached before the unrelated older read answers');
        assert.deepEqual(f.calls, [null, 'before:1'], 'and without a read');
    } finally {
        older.release(page([row('chat:500', 'Older one')], 'page:1'));
        await drain();
    }
});

test('↓ at the loaded present follows at once while a newest read is in flight', async (t) => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    readUp(f);
    const recent = held();
    f.respond(recent.promise);
    const refreshing = f.instance.refreshHistory({ revision: 50 });
    await drain();
    pressLatest();
    await drain();
    try {
        assert.equal(atBottom(f), true, 'the loaded present is reached before the refresh answers');
    } finally {
        recent.release(page(presentRows(901), 'page:recent', 'before:1'));
        await refreshing;
        await drain();
    }
    assert.equal(atBottom(f), true, 'and it keeps following once the refresh lands');
});

test('↓ away from the present is not dropped while Load more history crosses empty pages', async (t) => {
    offScreen(t);
    const gates = new Map([['before:4', held()], ['before:5', held()]]);
    const f = fixture(t, page([row('chat:900', 'Newest saved message')], 'page:recent', 'before:1'), (cursor) => {
        const index = Number(cursor.split(':')[1]);
        const answer = index === 4 || index === 5 ? page([], `page:${index}`, `before:${index + 1}`)
            : page([row(`chat:${800 - index}`, `Older ${index}`)], `page:${index}`, index < 6 ? `before:${index + 1}` : null);
        return gates.has(cursor) ? gates.get(cursor).promise.then(() => answer) : answer;
    });
    await f.refresh();
    for (let n = 0; n < 3; n += 1) await f.clickOlder();
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3'], 'three older pages released the newest one');
    void f.clickOlder();  // before:4 and before:5 are empty: one press keeps reading until rows land
    await drain();
    assert.deepEqual(f.calls.slice(4), ['before:4']);
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(4), ['before:4', null], '↓ stops that walk and reads the present at once');
    assert.equal(atBottom(f), true, 'and lands there before the empty page answers');
    gates.get('before:4').release();
    gates.get('before:5').release();
    await drain(60);
    assert.deepEqual(f.calls.slice(4), ['before:4', null], 'the walk it stopped asks for nothing more');
    assert.equal(atBottom(f), true);
    assert.equal(f.bubbles().filter(node => node.dataset.historyId === 'chat:900').length, 1, 'the newest message is shown');
});

// A window away from the present: three older pages released the newest one, and the reader reads up there.
async function awayRoom(t, newest = 'Newest saved message') {
    offScreen(t);
    const f = fixture(t, page([row('chat:900', newest)], 'page:recent', 'before:1'), (cursor) => {
        const index = Number(cursor.split(':')[1]);
        return page([row(`chat:${800 - index}`, `Older ${index}`)], `page:${index}`, index < 6 ? `before:${index + 1}` : null);
    });
    await f.refresh();
    for (let n = 0; n < 3; n += 1) await f.clickOlder();
    readUp(f);
    return f;
}
const latestButton = () => globalThis.document.byId.get('chat-scroll-bottom');
const busy = () => latestButton().getAttribute('aria-busy') === 'true';
const present = (...rows) => page([row('chat:900', 'Newest saved message'), ...rows], 'page:recent-2', 'before:1');

test('↓ reaches retained messages before its needed read answers and keeps loading visible', async (t) => {
    const f = await awayRoom(t);
    const input = globalThis.document.byId.get('chat-input');
    input.value = 'a draft in progress';
    const latest = held();
    f.respond(latest.promise);
    const before = f.calls.length;
    pressLatest();
    assert.equal(busy(), true, 'the press is acknowledged before any read answers');
    assert.equal(latestButton().getAttribute('aria-label'), 'Loading latest messages…');
    await drain();
    assert.deepEqual(f.calls.slice(before), [null], 'one read of the present');
    assert.equal(atBottom(f), true, 'retained messages are reached before the held read answers');
    assert.equal(latestButton().classList.contains('visible'), true, 'the loading control stays visible at the retained bottom');
    latest.release(present(row('chat:901', 'Arrived while away')));
    await drain();
    assert.equal(atBottom(f), true);
    assert.equal(busy(), false);
    assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:901'));
    assert.equal(input.value, 'a draft in progress', 'the draft is untouched');
});

test('a second press joins ↓ still reading; reading on supersedes it and its late answer moves no one', async (t) => {
    const f = await awayRoom(t);
    const latest = held();
    f.respond(latest.promise);
    const before = f.calls.length;
    pressLatest();
    await drain();
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null], 'the second press shares the read already out');
    readUp(f);
    assert.equal(busy(), false, 'reading on ends the wait at once');
    const place = f.messages.scrollTop;
    latest.release(present(row('chat:901', 'Arrived while away')));
    await drain();
    assert.equal(f.messages.scrollTop, place, 'the late answer lands under no one');
    assert.equal(f.bubbles().some(node => node.dataset.historyId === 'chat:901'), false, 'nor replaces the chain they read');
    assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message', 'and leaves no failure behind');
});

test('a failed read leaves ↓ at the retained end with visible Retry; Retry is a fresh cancellable ↓', async (t) => {
    const f = await awayRoom(t);
    f.respond({ httpStatus: 503, body: { error: 'History source unavailable' } });
    const place = f.messages.scrollTop;
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true, 'the failure does not undo the immediate return');
    assert.equal(latestButton().classList.contains('visible'), true, 'Retry remains accessible at the new position');
    assert.equal(busy(), false);
    assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages', 'its Retry is where the reader is');
    const retry = f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
    assert.equal(retry.textContent, 'Retry loading messages', 'and the history edge offers the same Retry');
    const latest = held();
    f.respond(latest.promise);
    const before = f.calls.length;
    retry.click();
    await drain();
    assert.deepEqual([busy(), f.calls.slice(before)], [true, [null]], 'Retry starts a new ↓');
    readUp(f);
    latest.release(present(row('chat:901', 'Arrived while away')));
    await drain();
    assert.equal(f.messages.scrollTop, place, 'which a gesture still supersedes');
    f.respond(present(row('chat:902', 'Arrived later')));
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true);
    assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message');
});

test('↓ before the room\'s first read waits for that read, busy, and asks again only when it failed', async (t) => {
    const first = held();
    const f = fixture(t, first.promise);
    await drain(5);
    pressLatest();
    assert.equal(busy(), true, 'acknowledged before the first read answers');
    first.release(page(presentRows(900), 'page:recent', 'before:1'));
    await drain();
    assert.equal(atBottom(f), true);
    assert.equal(busy(), false);
    assert.deepEqual(f.calls, [null], 'it shared the room\'s own first read');
});

test('↓ after the room\'s first read failed asks for it again and lands on it', async (t) => {
    const f = fixture(t, { httpStatus: 503, body: { error: 'History source unavailable' } });
    await drain();
    assert.deepEqual(f.calls, [null]);
    f.respond(page(presentRows(900), 'page:recent', 'before:1'));
    pressLatest();
    await drain();
    assert.deepEqual(f.calls, [null, null]);
    assert.equal(atBottom(f), true);
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:900'));
});

test('↓ in the first moments of reconnect reaches retained messages while sharing catch-up', async (t) => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    readUp(f);
    const catchUp = held();
    f.respond(catchUp.promise);
    const before = f.calls.length;
    f.reconnect();
    pressLatest();  // within the bound before the room says it is catching up
    assert.equal(busy(), true, 'what the room shows is not known to be current yet');
    await drain();
    assert.deepEqual(f.calls.slice(before), [null], 'only the catch-up read');
    assert.equal(atBottom(f), true, 'the retained end is reached before catch-up answers');
    assert.equal(latestButton().classList.contains('visible'), true);
    catchUp.release(page(presentRows(905), 'page:recent', 'before:1'));
    await drain();
    assert.deepEqual(f.calls.slice(before), [null]);
    assert.equal(atBottom(f), true);
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:905'));
});

test('a failed catch-up stays owed: each ↓ retries until current data arrives', async (t) => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    readUp(f);
    f.respond({ httpStatus: 503, body: { error: 'History source unavailable' } });
    const before = f.calls.length;
    f.reconnect();
    pressLatest();
    await drain();
    assert.deepEqual([f.calls.slice(before), atBottom(f), busy()], [[null], true, false],
        'the failed shared read leaves the immediate return in place');
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null, null], 'the retained end cannot answer a failed catch-up');
    assert.equal(atBottom(f), true);
    assert.equal(latestButton().classList.contains('visible'), true);
    assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages');
    f.respond(present(row('chat:905', 'Fresh after failure')));
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null, null, null]);
    assert.equal(atBottom(f), true);
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null, null, null], 'success alone makes the present reusable');
});

// A store upgrade (503 `migrating`) is waiting, not a failed read (DESIGN "History edges"): the room reads on by itself.
const upgrading = { httpStatus: 503, body: { error: 'Saved history is being upgraded', reason_code: 'migrating' } };

test('↓ during a store upgrade still moves at once and names no Retry; the next newest read lands', async (t) => {
    const f = await awayRoom(t);
    f.respond(upgrading);
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true, 'the immediate return stands');
    assert.equal(busy(), false);
    assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message', 'waiting is no failed read');
    assert.equal(latestButton().classList.contains('visible'), false);
    f.respond(present(row('chat:901', 'Published after the upgrade')));
    await f.instance.refreshHistory({ revision: 65 });
    await drain();
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:901'), 'the present lands under the reader');
    assert.equal(atBottom(f), true);
});

test('a reconnect into a store upgrade keeps ↓ waiting through its automatic reads; an ordinary failed catch-up names Retry', async (t) => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    pressLatest();
    await drain();
    const drawn = () => [latestButton().classList.contains('visible'), latestButton().getAttribute('aria-label')];
    const quiet = [false, 'Scroll to latest message'];
    f.respond(upgrading);
    f.disconnect();
    f.reconnect();
    await drain();
    assert.deepEqual(drawn(), quiet, 'the catch-up the upgrade refused waits: no Retry at the retained end');
    const again = held();
    f.respond(again.promise);
    const before = f.calls.length;
    await new Promise(resolve => setTimeout(resolve, 750));
    assert.deepEqual(f.calls.slice(before), [null], 'the room reads the store again by itself');
    assert.deepEqual(drawn(), quiet, 'and ↓ stays waiting while that read is out');
    again.release(present(row('chat:905', 'Published after the upgrade')));
    await drain();
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:905'), 'publication lands under the follower');
    assert.equal(atBottom(f), true);
    assert.deepEqual(drawn(), quiet);
    f.respond({ httpStatus: 503, body: { error: 'History source unavailable' } });
    f.disconnect();
    f.reconnect();
    await drain();
    assert.deepEqual(drawn(), [true, 'Retry loading latest messages'], 'an ordinary failed catch-up still names Retry');
});

test('an upgrade refusing ↓ after a partial read still waits; the room\'s later ordinary failure still names Retry', async (t) => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    pressLatest();
    await drain();
    const drawn = () => [latestButton().classList.contains('visible'), latestButton().getAttribute('aria-label')];
    f.respond({ ...present(row('chat:903', 'Part of the answer')),
        window: { complete: false, truncated_by: ['quota', 'chat_projection_failed'] } });
    await f.instance.refreshHistory({ revision: 66 });
    await drain();
    assert.deepEqual(drawn(), [true, 'Retry loading latest messages'], 'the partial read is unconfirmed');
    f.respond(upgrading);
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true, 'the immediate return stands');
    assert.deepEqual(drawn(), [false, 'Scroll to latest message'], 'its read refused by the upgrade waits, whatever note the partial left');
    f.respond({ httpStatus: 503, body: { error: 'History source unavailable' } });
    await f.instance.refreshHistory({ revision: 67 });
    await drain();
    assert.deepEqual(drawn(), [true, 'Retry loading latest messages'], 'the earlier refusal does not hide this failure');
});

test('a reopened revision waits for catch-up instead of consuming its unread arrival with old hydration', async t => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    f.instance.leave();
    f.instance.stay();
    const current = held();
    f.respond(current.promise);
    const before = f.calls.length;
    f.reconnect({ resumed: true });
    void f.instance.resume(true);
    let settled = false;
    const receipt = f.instance.refreshHistory({ revision: 1 }).then(result => { settled = true; return result; });
    await drain();
    assert.equal(settled, false, 'the already-covered revision still owes the absence, so its arrival remains pending');
    assert.deepEqual(f.calls.slice(before), [null], 'the return and receipt share catch-up');
    current.release(present(row('chat:905', 'Present after the absence')));
    assert.equal((await receipt).painted, true);
    await drain();
    assert.deepEqual(f.calls.slice(before), [null], 'old hydration is replaced without a duplicate read');
});

for (const absence of ['disconnect', 'leave']) test(`↓ after ${absence}, before open, reaches retained messages while reading`, async t => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    readUp(f);
    if (absence === 'disconnect') f.disconnect();
    else { f.instance.leave(); f.instance.stay(); }
    const next = held();
    f.respond(next.promise);
    const before = f.calls.length;
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null]);
    assert.equal(busy(), true);
    assert.equal(atBottom(f), true);
    assert.equal(latestButton().classList.contains('visible'), true);
    next.release(present(row('chat:905', 'After the absence')));
    await drain();
    assert.equal(atBottom(f), true);
    assert.equal(busy(), false);
});

test('a read begun before another disconnect cannot discharge the new catch-up', async t => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    readUp(f);
    const stale = held();
    f.respond(stale.promise);
    f.reconnect();
    await drain();
    f.disconnect();
    stale.release(page(presentRows(901), 'page:recent', 'before:1'));
    await drain();
    const fresh = held();
    f.respond(fresh.promise);
    const before = f.calls.length;
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null]);
    assert.equal(busy(), true);
    assert.equal(atBottom(f), true, 'retained movement cannot settle the new freshness debt');
    fresh.release(present(row('chat:905', 'Current after the second disconnect')));
    await drain();
    assert.equal(atBottom(f), true);
});

test('↓ awaiting one reconnect also waits for a later reconnect, sharing both reads', async t => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    readUp(f);
    const first = held(), second = held();
    f.respond(first.promise);
    f.reconnect();
    pressLatest();
    await drain();
    f.disconnect();
    f.respond(second.promise);
    f.reconnect();
    first.release(page(presentRows(901), 'page:recent', 'before:1'));
    await drain();
    assert.equal(atBottom(f), true, 'movement is immediate, while the second disconnect still owes loading');
    assert.equal(busy(), true);
    const before = f.calls.length;
    second.release(page(presentRows(905), 'page:recent', 'before:1'));
    await drain();
    assert.equal(atBottom(f), true);
    assert.equal(busy(), false);
    assert.equal(f.calls.length, before, 'no duplicate latest read');
});

test('a retained follower restores its place while failed catch-up remains owed', async t => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    globalThis.requestAnimationFrame = fn => setTimeout(fn, 0); // the saved place settles after leave, as in a browser
    await f.refresh();
    pressLatest();
    await drain();
    f.instance.leave();
    f.messages.scrollTop = 0; // a hidden feed may be clamped by the engine
    f.instance.stay();
    f.respond({ httpStatus: 503, body: { error: 'History source unavailable' } });
    f.reconnect({ resumed: true });
    f.instance.resume();
    await drain();
    assert.equal(atBottom(f), true, 'the saved follow intent is independent of freshness');
    const receipt = await f.instance.refreshHistory({ revision: 70 });
    assert.equal(receipt.painted, false, 'retained rows cannot grant fresh read credit');
    f.emit({ role: 'assistant', content: 'A live reply after reopen', ts: '2026-09-13T12:00:00Z' });
    await drain();
    assert.equal(atBottom(f), true, 'the reopened follower keeps following live content');
});

test('a room leaving after immediate ↓ takes no late rows or landing; destroyed, nothing lands', async (t) => {
    const f = await awayRoom(t);
    const latest = held();
    f.respond(latest.promise);
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true);
    const before = f.calls.length;
    f.instance.leave();
    assert.equal(busy(), false);
    f.messages.scrollTop = 0; // the hidden feed was clamped; old ↓ must not restore it
    latest.release(present(row('chat:901', 'Arrived while away')));
    await drain();
    f.instance.stay();
    await drain();
    assert.equal(atBottom(f), false, 'the ↓ from before it left does not land');
    assert.equal(f.bubbles().some(node => node.dataset.historyId === 'chat:901'), false);
    assert.equal(f.calls.length, before, 'nor reads again on the return');
    const again = held();
    f.respond(again.promise);
    pressLatest();
    await drain();
    f.instance.destroy();
    again.release(present(row('chat:902', 'Arrived later')));
    await drain();
    assert.equal(f.bubbles().some(node => node.dataset.historyId === 'chat:902'), false);
});

test('↓ shares a read of the present already out and holds the present after it, with no read of its own', async (t) => {
    const f = await awayRoom(t);
    const recent = held();
    f.respond(recent.promise);
    const refreshing = f.instance.refreshHistory({ revision: 50 });
    await drain();
    const before = f.calls.length;
    assert.equal(f.calls.at(-1), null, 'a refresh is reading the present');
    pressLatest();
    await drain();
    assert.equal(busy(), true);
    assert.equal(atBottom(f), true, '↓ moves while the shared read is still held');
    recent.release(present(row('chat:901', 'Arrived while away')));
    await refreshing;
    await drain();
    assert.deepEqual(f.calls.slice(before), [], 'no read of its own');
    assert.equal(atBottom(f), true);
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:901'));
    readUp(f);
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [], 'that read left the window at the present');
});

test('the room\'s next newest read answers ↓\'s failed read of the present: its note and Retry name leave with it', async (t) => {
    const f = await awayRoom(t);
    f.respond({ httpStatus: 503, body: { error: 'History source unavailable' } });
    pressLatest();
    await drain();
    assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages');
    f.respond(present(row('chat:901', 'Arrived while away')));
    await f.instance.refreshHistory({ revision: 60 });  // the room reads its newest window again (a reconnect, a refresh)
    await drain();
    assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message', 'that read answered the failure');
    const edge = f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
    assert.notEqual(edge.textContent, 'Retry loading messages');
    const before = f.calls.length;
    assert.equal(latestButton().classList.contains('visible'), false);
    await f.clickOlder();
    await drain();
    assert.deepEqual(f.calls.slice(before), ['before:1'], 'the following reader continues from the recovered present');
});

// Retry belongs to the read that failed (DESIGN "History edges"): only ↓'s own read of the present is retried as ↓.
const edgeButton = f => f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
const viewChanged = { httpStatus: 409, body: { error: 'history_view_changed', reason_code: 'history_view_changed' } };

test('Refresh history after a changed view reads the present again without a cursor, at the present too', async (t) => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'), () => viewChanged);
    await f.refresh();
    await f.clickOlder();
    assert.equal(edgeButton(f).textContent, 'Refresh history');
    f.respond(page(presentRows(905), 'page:recent-2', 'before:2'));
    const before = f.calls.length;
    await f.clickOlder();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null], 'the reader at the present still gets the changed view read again');
    assert.equal(edgeButton(f).textContent, 'Load more history', 'and its cursor is the new view\'s');
    assert.equal(busy(), false);
});

test('Refresh history away from the present keeps the passage being read', async (t) => {
    offScreen(t);
    let changed = false;
    const f = fixture(t, page([row('chat:900', 'Newest saved message')], 'page:recent', 'before:1'), (cursor) => {
        const index = Number(cursor.split(':')[1]);
        return changed ? viewChanged
            : page([row(`chat:${800 - index}`, `Older ${index}`)], `page:${index}`, `before:${index + 1}`);
    });
    await f.refresh();
    for (let n = 0; n < 3; n += 1) await f.clickOlder();
    readUp(f);
    changed = true;
    await f.clickOlder();
    assert.equal(edgeButton(f).textContent, 'Refresh history');
    f.respond(present(row('chat:901', 'Arrived meanwhile')));
    const before = f.calls.length;
    await f.clickOlder();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null]);
    assert.equal(atBottom(f), false, 'a refresh is no ↓: the reader is not taken to the present');
    assert.equal(busy(), false);
});

// A changed view refuses an older cursor (409 history_view_changed). Rows with their saved address re-anchor Load
// more where the reader is, in the same press; the two tests above show rows without one, whose
// way back stays Refresh history.
const addressOf = id => `row:2@${TS}#${id.split(':')[1].padStart(12, '0')}`;
const addressedRows = (top, count = 30) => Array.from({ length: count },
    (_, i) => row(`chat:${top - count + 1 + i}`, `Present ${top - count + 1 + i}`, { row_address: addressOf(`chat:${top - count + 1 + i}`) }));
const around = (id, messages, next = 'before:around') => ({ ...page(messages, `page:around-${id}`, next),
    anchor: { state: 'found', history_id: id, row_address: addressOf(id), chat_id: 2 } });
const aroundReads = f => f.urls.map(url => url.searchParams.get('around')).filter(Boolean);

test('Load more after a changed view goes on around the oldest message shown, in the same press: no Refresh, no warning', async (t) => {
    const f = fixture(t, page(addressedRows(900), 'page:recent', 'before:1'), cursor => (cursor === 'before:1' ? viewChanged
        : page([row('chat:400', 'Older still', { row_address: addressOf('chat:400') })], 'page:older', null)));
    await f.refresh();
    const top = addressedRows(900)[0];
    f.respond(around('chat:871', [row('chat:500', 'Above the reader in the new view', { row_address: addressOf('chat:500') }), top]));
    await f.clickOlder();
    await drain();
    assert.deepEqual(aroundReads(f), [top.row_address], 'one read around the topmost row shown');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:500'), 'the new view\'s older message lands above');
    assert.equal(edgeButton(f).textContent, 'Load more history');
    assert.deepEqual(toastMessages(globalThis.document.body), [], 'a recovered read tells nothing');
    const before = f.calls.length;
    await f.clickOlder();
    await drain();
    assert.deepEqual(f.calls.slice(before), ['before:around'], 'and the next press reads older in the new view');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:400'));
});

test('a re-anchor that fails is told at the edge alone, beside its Retry, which re-anchors again', async (t) => {
    const f = fixture(t, page(addressedRows(900), 'page:recent', 'before:1'), () => viewChanged);
    await f.refresh();
    f.respond({ httpStatus: 503, body: { error: 'History source unavailable', reason_code: 'history_source_unavailable' } });
    await f.clickOlder();
    await drain();
    const edge = f.messages.querySelector('.chat-load-older');
    assert.equal(edgeButton(f).textContent, 'Retry loading messages', 'never Refresh history');
    assert.equal(edge.querySelector('.chat-load-older-note').textContent, 'Some saved history could not be loaded.');
    assert.equal(edge.querySelector('.chat-history-gap').hidden, true, 'one line, not a gap note beside it');
    assert.deepEqual(toastMessages(globalThis.document.body), [], 'no notice repeats the line over the room');
    const top = addressedRows(900)[0];
    f.respond(around('chat:871', [row('chat:500', 'Above the reader', { row_address: addressOf('chat:500') }), top], null));
    await f.clickOlder();
    await drain();
    assert.deepEqual(aroundReads(f), [top.row_address, top.row_address], 'Retry reads around the same row, not the stale cursor');
    assert.equal(f.calls.filter(cursor => cursor === 'before:1').length, 1, 'the refused cursor is never sent again');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:500'));
});

test('a re-anchor that failed, then found the rows shown gone from this room, offers Refresh history, never the refused cursor', async (t) => {
    const f = fixture(t, page(addressedRows(900), 'page:recent', 'before:1'), () => viewChanged);
    await f.refresh();
    f.respond({ httpStatus: 503, body: { error: 'History source unavailable', reason_code: 'history_source_unavailable' } });
    await f.clickOlder();
    await drain();
    assert.equal(edgeButton(f).textContent, 'Retry loading messages');
    f.respond({ ...page([]), anchor: { state: 'moved', chat_id: 9 } });  // meanwhile the rows shown left this room
    await f.clickOlder();
    await drain();
    assert.equal(aroundReads(f).length, 31, 'Retry tried every row shown again, once each');
    assert.equal(edgeButton(f).textContent, 'Refresh history', 'the view\'s refusal again: its way on is the present');
    f.respond(page(addressedRows(905), 'page:recent-2', 'before:2'));
    const before = f.calls.length;
    await f.clickOlder();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null], 'Refresh reads the present, without a cursor');
    assert.equal(f.calls.filter(cursor => cursor === 'before:1').length, 1, 'the refused cursor was sent once');
    assert.equal(edgeButton(f).textContent, 'Load more history');
});

test('rows no longer in this room anchor nothing: each is asked once, then Refresh history reads the present', async (t) => {
    const f = fixture(t, page(addressedRows(900), 'page:recent', 'before:1'), () => viewChanged);
    await f.refresh();
    f.respond({ ...page([]), anchor: { state: 'moved', chat_id: 9 } });
    await f.clickOlder();
    await drain(80);
    assert.deepEqual(aroundReads(f), addressedRows(900).map(shown => shown.row_address), 'every message shown, once, oldest first');
    assert.equal(edgeButton(f).textContent, 'Refresh history');
    assert.equal(f.messages.querySelector('.chat-load-older').querySelector('.chat-history-gap').hidden, true);
    f.respond(page(addressedRows(905), 'page:recent-2', 'before:2'));
    const before = f.calls.length;
    await f.clickOlder();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null]);
    assert.equal(aroundReads(f).length, 30, 'Refresh reads the present, not around again');
    assert.equal(edgeButton(f).textContent, 'Load more history');
});

test('a changed view anchors on the first message shown that is still this room\'s, past those that left it', async (t) => {
    const rows = addressedRows(900), stays = rows[3];
    const f = fixture(t, page(rows, 'page:recent', 'before:1'), () => viewChanged);
    await f.refresh();
    // The three topmost messages moved to another room; each read answers for the address it was asked.
    f.respond({ then: resolve => resolve(aroundReads(f).at(-1) === stays.row_address
        ? around(stays.history_id, [row('chat:500', 'Above the reader in the new view', { row_address: addressOf('chat:500') }), stays])
        : { ...page([]), anchor: { state: 'moved', chat_id: 9 } }) });
    await f.clickOlder();
    await drain();
    assert.deepEqual(aroundReads(f), rows.slice(0, 4).map(shown => shown.row_address), 'asked oldest first, until one anchors');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:500'), 'Load more went on above the reader');
    assert.equal(edgeButton(f).textContent, 'Load more history', 'never Refresh history while a message shown can anchor');
    assert.deepEqual(toastMessages(globalThis.document.body), []);
});

test('↓ while the re-anchor is out drops it: the present stands and nothing lands late', async (t) => {
    const f = fixture(t, page(addressedRows(900), 'page:recent', 'before:1'), () => viewChanged);
    await f.refresh();
    const late = held();
    f.respond(late.promise);
    readUp(f);
    const pressed = f.clickOlder();
    await drain();
    assert.equal(aroundReads(f).length, 1);
    f.respond(page(addressedRows(902), 'page:recent-2', 'before:2'));
    pressLatest();
    late.release(around('chat:871', [row('chat:500', 'Late', { row_address: addressOf('chat:500') }), addressedRows(900)[0]]));
    await pressed;
    await drain();
    assert.equal(f.bubbles().some(node => node.dataset.historyId === 'chat:500'), false, 'the dropped page never lands');
    assert.equal(edgeButton(f).textContent, 'Load more history');
    assert.deepEqual(toastMessages(globalThis.document.body), []);
    f.respond(around('chat:873', [row('chat:500', 'Above the reader', { row_address: addressOf('chat:500') }),
        addressedRows(902)[0]]));
    await f.clickOlder();
    await drain();
    assert.equal(aroundReads(f).length, 2, 'the next Load more re-anchors at once');
    assert.equal(f.calls.filter(cursor => cursor === 'before:1').length, 1, 'without sending the refused cursor again');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:500'));
});

test('a second refusal after the press re-anchored is told once, as Retry: reading at the top starts nothing by itself', async (t) => {
    // The view changes again between the re-anchored page and the next older read.
    const f = fixture(t, page(addressedRows(900), 'page:recent', 'before:1'), () => viewChanged);
    await f.refresh();
    const top = addressedRows(900)[0];
    // The anchor is the new page's oldest message: nothing above it yet, so the same press reads older in the new view.
    f.respond(around('chat:871', [top]));
    await f.clickOlder();
    await drain();
    assert.deepEqual(aroundReads(f), [top.row_address]);
    assert.deepEqual(f.calls.filter(cursor => cursor?.startsWith('before:')), ['before:1', 'before:around'],
        'refused, re-anchored, refused again: one recovery per press');
    assert.equal(edgeButton(f).textContent, 'Retry loading messages', 'told, never hidden');
    assert.equal(f.messages.querySelector('.chat-load-older').querySelector('.chat-history-gap').hidden, true);
    assert.deepEqual(toastMessages(globalThis.document.body), [], 'its edge says it, beside Retry');
    const reads = f.calls.length;
    f.messages.scrollTop = 0;
    for (const handler of f.messages.listeners.get('wheel')) handler({ type: 'wheel', deltaY: -1, target: f.messages, timeStamp: 0 });
    await drain();
    assert.equal(f.calls.length, reads, 'no read starts at the top while the failure stands');
    f.respond(around('chat:871', [row('chat:500', 'Above the reader', { row_address: addressOf('chat:500') }), top], null));
    await f.clickOlder();
    await drain();
    assert.deepEqual(aroundReads(f), [top.row_address, top.row_address], 'Retry re-anchors where the reader is');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:500'));
    assert.equal(edgeButton(f).textContent, 'Load more history');
    assert.deepEqual(toastMessages(globalThis.document.body), [], 'nothing was said over the room');
});

// Coverage in stored order on one chain (CLIENT_CONTRACT "Incomplete windows"): the bytes a read delivered.
const spans = (from, to, upper) => ({ v: 1, view: 'room', upper: { chat: upper, progress: 0 },
    spans: { chat: { from, to, chain: 'c', gaps: [] }, progress: { from: 0, to: 0, chain: 'empty', gaps: [] } } });

test('a read of the present that ↓ did not ask for is retried where the reader is', async (t) => {
    offScreen(t);
    const f = fixture(t, { ...page([row('chat:99', 'Newest then')], 'page:recent', 'before:1'), coverage: spans(80, 100, 100) },
        () => ({ ...page([row('chat:79', 'The room\'s first message')], 'page:1'), coverage: spans(0, 80, 100) }));
    await f.refresh();
    await f.clickOlder();
    readUp(f);
    // The room grew far past its window while the reader read up: Load more history first reads the present.
    await f.refresh({ ...page([row('chat:199', 'Newest now')], 'page:recent-2', 'before:2'), coverage: spans(180, 200, 200) });
    f.respond({ httpStatus: 503, body: { error: 'History source unavailable' } });
    const before = f.calls.length;
    await f.clickOlder();
    assert.deepEqual(f.calls.slice(before), [null]);
    assert.equal(edgeButton(f).textContent, 'Retry loading messages');
    f.respond({ ...page([row('chat:199', 'Newest now')], 'page:recent-3', 'before:3'), coverage: spans(180, 200, 200) });
    await f.clickOlder();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null, null], 'Retry reads that present again');
    assert.equal(atBottom(f), false, 'and leaves the reader where they read');
    assert.equal(busy(), false);
});

test('a read of the present that failed part-way confirms nothing: ↓ reads, names Retry, and a bounded page answers', async (t) => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    readUp(f);
    const partial = { ...page(presentRows(903), 'page:recent-2', 'before:1'),
        window: { complete: false, truncated_by: ['quota', 'chat_projection_failed'] } };
    f.respond(partial);
    f.disconnect();
    f.reconnect();
    await drain();
    const before = f.calls.length;
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null], 'the catch-up was cut short: ↓ reads the present itself');
    assert.equal(atBottom(f), true, 'partial history does not block the physical return');
    assert.equal(latestButton().classList.contains('visible'), true);
    assert.equal(busy(), false);
    assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages');
    f.respond(present(row('chat:905', 'Read whole, bounded by the page')));
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true);
    assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message');
});

test('a catch-up that ends partial names ↓ Retry at the retained end at once, with no read or credit of its own', async (t) => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    pressLatest();
    await drain();
    assert.equal(latestButton().classList.contains('visible'), false, 'following at the retained end');
    f.respond({ ...present(row('chat:903', 'Part of the answer')),
        window: { complete: false, truncated_by: ['quota', 'chat_projection_failed'] } });
    const before = f.calls.length;
    f.disconnect();
    f.reconnect();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null], 'the catch-up read alone');
    assert.equal(busy(), false);
    assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages', 'with no press or scroll');
    assert.equal(latestButton().classList.contains('visible'), true);
    assert.equal(atBottom(f), true);
    assert.equal((await f.instance.refreshHistory({ revision: 95 })).painted, false, 'a partial read earns no read credit');
    f.respond(present(row('chat:905', 'Whole again')));
    f.disconnect();
    f.reconnect();
    await drain();
    assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message', 'a whole catch-up answers it');
    assert.equal(latestButton().classList.contains('visible'), false);
});

test('a disconnect while ↓ reads the present: ↓ waits for the reconnect\'s catch-up and lands on it', async (t) => {
    const f = await awayRoom(t);
    const own = held(), caught = held();
    f.respond(own.promise);
    pressLatest();
    await drain();
    f.disconnect();
    f.respond(caught.promise);
    f.reconnect();
    await drain();
    own.release(present(row('chat:901', 'Read before the outage')));
    await drain();
    assert.equal(busy(), true, 'a read from before the outage cannot say what it missed');
    assert.equal(atBottom(f), true, 'the return already happened, loading is still owed');
    caught.release(present(row('chat:901', 'Read before the outage'), row('chat:902', 'Arrived during it')));
    await drain();
    assert.equal(atBottom(f), true);
    assert.equal(busy(), false);
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:902'));
});

test('a disconnect while ↓ reads, the socket still down: retained return stays, ↓ names Retry and reads anew', async (t) => {
    const f = await awayRoom(t);
    const own = held();
    f.respond(own.promise);
    pressLatest();
    await drain();
    f.disconnect();
    own.release(present(row('chat:901', 'Read before the outage')));
    await drain();
    assert.deepEqual([busy(), atBottom(f)], [false, true]);
    assert.equal(latestButton().classList.contains('visible'), true);
    assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages');
    f.respond(present(row('chat:902', 'Read after it')));
    const before = f.calls.length;
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null]);
    assert.equal(atBottom(f), true);
});

// ↓ gives up its own read when the room's read it shares fails, ordinarily or refused by an upgrade. Partial or
// source-refused 200s in between leave the present unconfirmed; the read that confirms it restores a follower's present
// chain, and a reader who moved on keeps place and chain.
const failedRead = { httpStatus: 503, body: { error: 'History source unavailable' } };
const cutShort = { ...present(row('chat:903', 'Part of the answer')),
    window: { complete: false, truncated_by: ['quota', 'chat_projection_failed'] } };
const sourceRefused = { messages: [row('chat:900', 'Newest saved message')], has_more: true, page_cursor: null, next_cursor: null,
    reason_code: 'history_source_unavailable', window: { complete: false, truncated_by: ['history_source_unavailable'] } };
for (const [title, failure, between, readOn] of [
    ['↓ sharing the room\'s own read of the present names its Retry when that read fails, with no absence owed', failedRead, [], false],
    ['↓ sharing the room\'s own read of the present that an upgrade refuses waits; the next healthy read restores the chain',
        upgrading, [], false],
    ['after ↓ shared a failed read, a partial read leaves the chain to the next whole read', failedRead, [cutShort], false],
    ['after ↓ shared a failed read, repeated partial reads leave the chain to the next whole read', failedRead, [cutShort, cutShort], false],
    ['after ↓ shared a failed read, a source-refused read leaves the chain to the next whole read', failedRead, [sourceRefused], false],
    ['a reader who moves on after ↓ shared a refused read keeps place and chain through partial and whole reads',
        upgrading, [cutShort], true],
]) test(title, async (t) => {
    const f = await awayRoom(t);
    const recent = held();
    f.respond(recent.promise);
    const refreshing = f.instance.refreshHistory({ revision: 50 });
    await drain();
    pressLatest();
    await drain();
    assert.equal(busy(), true);
    const place = f.messages.scrollTop;
    recent.release(failure);
    await refreshing;
    await drain();
    assert.deepEqual([busy(), f.messages.scrollTop], [false, place]);
    assert.equal(latestButton().getAttribute('aria-label'),
        failure === upgrading ? 'Scroll to latest message' : 'Retry loading latest messages', 'an upgrade waits, a failure names Retry');
    if (readOn) readUp(f);
    const kept = f.messages.scrollTop;
    let revision = 50;
    for (const unconfirmed of between) {
        f.respond(unconfirmed);
        await f.instance.refreshHistory({ revision: ++revision });
        await drain();
    }
    f.respond(present(row('chat:901', 'Arrived while away')));
    // An ordinary read that confirms the present: no ↓, reconnect or failure of ↓'s own.
    await f.instance.refreshHistory({ revision: ++revision });
    await drain();
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:901'));
    if (readOn) assert.equal(f.messages.scrollTop, kept, 'the reader\'s place stays');
    else assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message');
    const before = f.calls.length;
    await f.clickOlder();
    assert.deepEqual(f.calls.slice(before), [readOn ? 'before:4' : 'before:1'], readOn
        ? 'and so does their older chain' : 'Load more history goes on from the present, not the older chain');
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true, '↓ still reaches the present');
});

test('a recent read failing after immediate ↓ leaves visible Retry at the retained end', async t => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    readUp(f);
    const recent = held();
    f.respond(recent.promise);
    const refreshing = f.instance.refreshHistory({ revision: 80 });
    await drain();
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true);
    recent.release({ httpStatus: 503, body: { error: 'History source unavailable' } });
    await refreshing;
    await drain();
    assert.equal(atBottom(f), true);
    assert.equal(latestButton().classList.contains('visible'), true);
    assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages');
    const before = f.calls.length;
    f.respond(present(row('chat:905', 'After the failure')));
    pressLatest();
    await drain();
    assert.deepEqual(f.calls.slice(before), [null], '↓ retries the failed present even with retained rows');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:905'));
});

test('partial fresh data without a disconnect keeps retained rows, names failure and grants no read credit', async t => {
    const f = await awayRoom(t);
    const retained = f.bubbles().map(node => node.dataset.historyId);
    const response = present(row('chat:905', 'Part of the answer'));
    response.window = { latest_message: { history_id: 'chat:905' }, complete: false,
        truncated_by: ['quota', 'chat_projection_failed'] };
    response.coverage = spans(500, 905, 905);
    response.coverage.spans.chat.gaps = ['projection_failed'];
    f.respond(response);
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true);
    assert.equal(busy(), false);
    assert.equal(latestButton().classList.contains('visible'), true);
    assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages');
    assert.match(toastMessages(document.body).join(' '), /could not be loaded/, 'the failed read is told');
    assert.ok(retained.every(id => f.bubbles().some(node => node.dataset.historyId === id)), 'partial rechain must not erase the retained messages');
    const receipt = await f.instance.refreshHistory({ revision: 90 });
    assert.equal(receipt.painted, false, 'neither the retained bottom nor a partial 200 proves the current read');
});

for (const insideBox of [false, true]) test(`a shared catch-up updates rows after a new gesture (${insideBox ? 'box' : 'feed'}) without landing its old ↓`, async t => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    readUp(f);
    const recent = held();
    f.respond(recent.promise);
    f.reconnect();
    pressLatest();
    await drain();
    assert.equal(atBottom(f), true);
    if (insideBox) {
        const box = document.createElement('div');
        f.bubbles().at(-1).appendChild(box);
        Object.assign(box, { scrollTop: 200, scrollHeight: 1000, clientHeight: 400 });
        document.defaultView = { getComputedStyle: node => ({ overflowY: node === box ? 'auto' : 'visible' }) };
        for (const handler of f.messages.listeners.get('wheel')) handler({ type: 'wheel', deltaY: 1, target: box, timeStamp: 1000 });
    } else readUp(f, 200);  // within the shorter feed the present leaves
    const place = f.messages.scrollTop;
    recent.release(page(presentRows(905), 'page:fresh', 'before:1'));
    await drain();
    assert.equal(f.messages.scrollTop, place, 'the later reading intent owns the place');
    assert.equal(busy(), false);
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:905'), 'the shared read still updates history');
});

// Qualification extensions: the real instance's public consumer, with held transport.
test('physical down supersedes an arrival waiting on the same recent read', async t => {
    const f = await awayRoom(t);
    const recent = held();
    f.respond(recent.promise);
    const refreshing = f.instance.refreshHistory({ revision: 200 });
    await drain();
    const arrival = f.instance.showLatest({ arrive: true });
    await drain();
    assert.equal(busy(), true);
    assert.equal(atBottom(f), false, 'the arrival still waits for its covered target');
    const calls = f.calls.length;
    pressLatest();
    await drain();
    const moved = atBottom(f);
    recent.release(present(row('chat:901', 'New arrival')));
    await refreshing; await arrival; await drain();
    assert.equal(moved, true, 'a new physical intent reaches the retained end before the shared read answers');
    assert.equal(f.calls.length, calls, 'the new claim shares the existing read');
    assert.equal(atBottom(f), true);
});

test('a healthy reconnect after failed down leaves an accessible way to the present chain', async t => {
    const f = await awayRoom(t);
    f.respond({ httpStatus: 503, body: { error: 'Unavailable' } });
    pressLatest(); await drain();
    f.respond(present(row('chat:901', 'Fresh after reconnect')));
    f.disconnect(); f.reconnect(); await drain();
    assert.equal(latestButton().classList.contains('visible'), false, 'the healthy follower has reached the present chain');
    await f.clickOlder();
    assert.equal(f.calls.at(-1), 'before:1', 'Load more continues from that present, not the old island');
});

test('persistent partial recent and older pages remain browseable without read credit', async t => {
    const partial = { ...page(presentRows(900), 'partial:0', 'before:1'),
        window: { complete: false, latest_message: null, truncated_by: ['quota', 'chat_projection_failed'] } };
    const f = fixture(t, partial, () => ({ ...page([row('chat:700', 'Available older row')], 'partial:1', 'before:2'),
        window: { complete: false, latest_message: null, truncated_by: ['quota', 'chat_projection_failed'] } }));
    const receipt = await f.instance.refreshHistory({ revision: 300 }); await drain();
    assert.equal(receipt.painted, false, 'incomplete projection cannot certify the requested revision');
    assert.equal(edgeButton(f).textContent, 'Load more history');
    await f.clickOlder(); await drain();
    assert.equal(f.calls.at(-1), 'before:1');
    assert.ok(f.bubbles().some(n => n.dataset.historyId === 'chat:700'));
    assert.equal(edgeButton(f).textContent, 'Load more history');
});

test('partial latest exposes available rows without erasing retained pages or accumulating partial windows', async t => {
    const f = await awayRoom(t);
    const retained = f.bubbles().map(n => n.dataset.historyId);
    for (let i = 0; i < 8; i++) {
        const response = present(row(`chat:${1200 + i}`, `Available partial ${i}`));
        response.window = { complete: false, latest_message: null, truncated_by: ['chat_projection_failed'] };
        f.respond(response); pressLatest(); await drain();
        assert.ok(f.bubbles().some(n => n.dataset.historyId === `chat:${1200 + i}`), 'partial latest rows are still useful');
        assert.ok(retained.every(id => f.bubbles().some(n => n.dataset.historyId === id)));
        assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages');
        assert.equal(edgeButton(f).textContent, 'Load more history', 'partial latest must not turn the independent older edge into Retry');
        assert.ok(f.bubbles().length <= retained.length + response.messages.length, 'only the current partial window supplements retained history');
    }
});

test('bare close before any read fails keeps the follower quiet; its next failed read offers Retry', async t => {
    const f = fixture(t, page(presentRows(900), 'page:recent', 'before:1'));
    await f.refresh();
    pressLatest(); await drain();
    const before = f.calls.length;
    f.disconnect(); await drain();
    assert.equal(f.calls.length, before);
    assert.equal(atBottom(f), true);
    assert.equal(busy(), false);
    assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message');
    assert.equal(latestButton().classList.contains('visible'), false);
    f.respond({ httpStatus: 503, body: { error: 'Unavailable' } });
    f.reconnect(); await drain();
    assert.equal(latestButton().getAttribute('aria-label'), 'Retry loading latest messages');
    assert.equal(latestButton().classList.contains('visible'), true);
});

test('a healthy read after failed down keeps a newer reading action and its older cursor', async t => {
    const f = await awayRoom(t);
    f.respond({ httpStatus: 503, body: { error: 'Unavailable' } });
    pressLatest(); await drain();
    readUp(f);
    const place = f.messages.scrollTop;
    f.respond(present(row('chat:901', 'Fresh after the failed down')));
    await f.instance.refreshHistory({ revision: 400 }); await drain();
    assert.equal(f.messages.scrollTop, place);
    assert.equal(latestButton().classList.contains('visible'), true);
    const before = f.calls.length;
    await f.clickOlder();
    assert.deepEqual(f.calls.slice(before), ['before:4'], 'recovery leaves the reader\'s chain alone');
});

test('a repeated physical down returns again after passive focus scrolling without another fetch', async t => {
    const f = await awayRoom(t);
    const latest = held(); f.respond(latest.promise);
    pressLatest(); await drain();
    const before = f.calls.length;
    assert.equal(atBottom(f), true);
    f.messages.scrollTop = 0; // focus/selection autoscroll: no wheel, swipe or navigation key
    for (const handler of f.messages.listeners.get('scroll')) handler({ target: f.messages });
    nextFrame();  // that scroll is read on its frame: a move away from the newest message, never pulled back to it
    assert.equal(atBottom(f), false);
    pressLatest(); await drain();
    const returned = atBottom(f);
    latest.release(present(row('chat:901', 'Fresh after repeated press')));
    await drain();
    assert.equal(returned, true, 'every physical press moves immediately');
    assert.equal(f.calls.length, before, 'both presses share the one pending fetch');
});


// The archive door uses the same edge as a normal history failure; no read until its owner opens it.
const REGISTRY_REFUSAL = { httpStatus: 503, body: { reason_code: 'history_source_unavailable',
    project_registry: 'unavailable', detail: 'Project registry unavailable' } };

function archiveRoom(t, initial, { asPanel = false, older = null, archive = null, onReadingLatest, seed } = {}) {
    let response = initial, connected = true;
    const calls = [], sharedReads = [], handlers = socketListeners();
    const { prior, mount } = installDom(async (url, init = {}) => {
        const address = new URL(String(url), 'http://local');
        calls.push(address);
        let body = {};
        if (address.pathname === '/api/chat/history') body = await (address.searchParams.has('cursor') && older ? older() : response);
        if (address.pathname === '/api/chat/archive') body = await archive?.(init);
        if (address.pathname === '/api/ui/preferences' && init.method === 'POST') sharedReads.push(...JSON.parse(init.body).shared_read);
        if (body?.httpStatus) return { ok: false, status: body.httpStatus, json: async () => body.body };
        return { ok: true, json: async () => address.pathname === '/api/chat/history'
            ? { profile_scope: PREVIEW_SCOPE, ...body } : body };
    });
    const doc = globalThis.document;
    seed?.(doc);
    doc.querySelectorAll = selector => selector === '[aria-modal="true"]'
        ? doc.body.querySelectorAll('*').filter(node => node.getAttribute('aria-modal') === 'true')
        : doc.body.querySelectorAll(selector);
    const styleOf = globalThis.getComputedStyle;
    doc.defaultView = Object.assign(globalThis.window, { getComputedStyle: node => ({ ...styleOf(node), visibility: 'visible' }) });
    const priorSocket = globalThis.WebSocket;
    globalThis.WebSocket = { OPEN: 1 };
    const instance = createChatInstance({
        ws: { on: handlers.on, isConnected: () => connected, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(asPanel ? [2] : []), unreadCount: 0 },
        updateUnreadBadge() {}, idPrefix: 'chat', mountEl: mount, chatId: asPanel ? 2 : 1, asPanel, onReadingLatest,
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {}, fail() {}, latest: () => null },
    });
    t.after(() => { instance.destroy(); restoreDom(prior); globalThis.WebSocket = priorSocket; });
    const edge = () => doc.byId.get('chat-messages').querySelector('.chat-load-older');
    const dispatch = async (node) => { for (const handler of node.listeners.get('click')) await handler({ target: node }); };
    return { instance, calls, sharedReads, messages: doc.byId.get('chat-messages'), edge, dispatch,
        respond: next => { response = next; },
        door: () => edge()?.querySelector('.chat-archive-door'),
        reader: () => doc.body.children.find(node => node.classList.contains('room-archive')),
        note: () => [...[instance.page, edge()].flatMap(node => node?.querySelectorAll('.chat-load-older-note') || [])
            .map(node => node.textContent), ...toastMessages(doc.body)].join(' '),
        restored: () => toastMessages(doc.body).find(text => text.startsWith('Project list')),
        status: () => instance.page.querySelector('.status-badge').textContent,
        reconnect: () => { connected = true; handlers.get('open')({ previouslyConnected: true }); },
        disconnect: () => { connected = false; handlers.get('close')(); },
    };
}

test('a typed Main refusal explains the lost project list and offers the archive beside Retry without reading it', async (t) => {
    const f = archiveRoom(t, REGISTRY_REFUSAL);
    await f.instance.refreshHistory({ revision: 1 });
    const retry = f.edge().querySelector('.chat-load-older-btn');
    assert.match(f.note(), /The project list can’t be read, so Main’s saved history isn’t shown\./);
    assert.equal(retry.textContent, 'Retry loading messages');
    assert.equal(retry.nextElementSibling, f.door());
    assert.equal(f.door().textContent, 'Read saved messages');
    assert.equal(f.door().hidden, false);
    assert.equal(f.calls.some(url => url.pathname === '/api/chat/archive'), false);
    assert.equal(f.restored(), undefined);
});

for (const [title, pageOrRefusal, asPanel, note, restored] of [
    ['another refusal', { httpStatus: 503, body: { reason_code: 'history_source_unavailable', detail: 'store busy' } },
        false, /Some saved history could not be loaded\./],
    ['a Project', REGISTRY_REFUSAL, true], ['healthy Main', page([]), false],
    ['restored Main', { ...page([]), project_registry: 'restored' }, false, null, 'Project list restored from its saved copy.'],
    ['restored Project', { ...page([]), project_registry: 'restored' }, true],
]) {
    test(`${title} keeps the ordinary history edge without an archive door`, async (t) => {
        const f = archiveRoom(t, pageOrRefusal, { asPanel });
        await f.instance.refreshHistory({ revision: 1 });
        if (note) assert.match(f.note(), note);
        assert.ok(f.door() == null);
        assert.equal(f.restored(), restored);
    });
}

test('Load more history and reconnect route a new registry refusal to Main’s archive door', async (t) => {
    const f = archiveRoom(t, page([row('chat:1', 'painted')], 'page:recent', 'older-1'), { older: () => REGISTRY_REFUSAL });
    await f.instance.refreshHistory({ revision: 1 });
    assert.ok(f.door() == null);
    await f.dispatch(f.edge().querySelector('.chat-load-older-btn'));
    assert.equal(f.calls.some(url => url.searchParams.get('cursor') === 'older-1'), true);
    assert.equal(f.door().hidden, false, 'Load more encountered the typed refusal');
    f.disconnect();
    assert.equal(f.status(), 'Reconnecting…', 'the room heard its socket close');
    f.respond(page([row('chat:2', 'fresh')], 'page:new'));
    f.reconnect();
    await drain();
    assert.ok(f.door().hidden, 'a successful ordinary read retires the archive offer from the older page');
    assert.doesNotMatch(f.note(), /project list can’t be read/);
    f.disconnect();
    f.respond(REGISTRY_REFUSAL);
    const callsBefore = f.calls.length;
    f.reconnect();
    await drain();
    assert.equal(f.calls.slice(callsBefore).some(url => url.pathname === '/api/chat/history' && !url.searchParams.has('cursor')), true);
    assert.equal(f.door().hidden, false, 'reconnect encountered the typed refusal');
});

for (const action of ['closeTransient', 'destroy']) {
    test(`${action} closes Main’s archive, cancels its read and drops late responses`, async (t) => {
        let release, signal;
        const f = archiveRoom(t, REGISTRY_REFUSAL, { archive: init => {
            signal = init.signal;
            return new Promise(resolve => { release = resolve; });
        } });
        await f.instance.refreshHistory({ revision: 1 });
        await f.dispatch(f.door());
        const reader = f.reader();
        assert.ok(reader && signal && !signal.aborted);
        f.instance[action]();
        assert.equal(f.reader(), undefined);
        assert.equal(signal.aborted, true);
        release({ state: 'available', room: 'main', rooms: [], has_more: false, next_cursor: null,
            messages: [{ id: 'archive:chat:1', role: 'user', text: 'late', ts: '' }] });
        await drain();
        assert.equal(reader.querySelectorAll('.room-archive-row').length, 0);
    });
}

test('a successful Main history response under the archive carries no read receipt until Main is shown again', async (t) => {
    let arrivals = 0;
    const f = archiveRoom(t, REGISTRY_REFUSAL, { archive: () => ({ state: 'available', room: 'main', rooms: [], messages: [] }),
        onReadingLatest: () => { arrivals += 1; } });
    const box = (top, bottom) => ({ top, bottom, height: bottom - top, left: 0, right: 100, width: 100 });
    f.messages.getBoundingClientRect = () => box(0, 200);
    document.byId.get('chat-input-area').getBoundingClientRect = () => box(160, 200);
    const oldRect = ElementStub.prototype.getBoundingClientRect;
    ElementStub.prototype.getBoundingClientRect = function () {
        return this.dataset.historyId === 'chat:1' ? box(60, 80) : oldRect.call(this);
    };
    t.after(() => { ElementStub.prototype.getBoundingClientRect = oldRect; });
    // The ordinary open read exposes the door when it handles the registry refusal.
    const hydrationDeadline = Date.now() + 1000;
    while (f.door()?.hidden !== false && Date.now() < hydrationDeadline) await drain(1);
    assert.equal(f.door()?.hidden, false, 'initial hydration offers the archive');
    const historyReads = () => f.calls.filter(url => url.pathname === '/api/chat/history').length;
    const before = historyReads();
    assert.equal(before, 1, 'only the initial Main read has fetched history');
    await f.dispatch(f.door());
    assert.equal(f.instance.archiveOpen(), true);
    await drain();
    assert.equal(historyReads(), before, 'the archive alone does not request live history');
    const address = `row:1@${TS}#0123456789ab`;
    f.respond(page([row('chat:1', 'new standalone message', { row_address: address, room_revisions: { 1: 2, 2: 7 } })]));
    const covered = await f.instance.refreshHistory({ revision: 2 });
    assert.equal(historyReads(), before + 1, 'an explicit refresh fetches live history');
    assert.equal(f.instance.hasPaintedHistory(), true, 'the live history did update underneath');
    assert.equal(f.messages.querySelector('[data-history-id="chat:1"]')?.dataset.rowAddress, address);
    assert.deepEqual([covered.painted, Boolean(covered.read), arrivals, f.sharedReads], [false, false, 0, []],
        'neither the room nor the other copy gets read credit');
    await f.dispatch(f.reader());  // clicking the backdrop takes the archive's own dismiss path
    assert.equal(f.instance.archiveOpen(), false);
    await drain();
    assert.deepEqual([arrivals, f.sharedReads], [1, [address]], 'dismissal reports the live row where it is now shown');
    const shown = await f.instance.refreshHistory({ revision: 2 });
    assert.deepEqual([shown.painted, shown.read], [true, true]);
    assert.equal(historyReads(), before + 1, 'dismissal uses the history already fetched');
});

for (const mode of ['after', 'rechain', 'latest']) {
    test(`a shared notice clipped by the final typing geometry stays unread (${mode})`, async t => {
        const activity = { activity_id: 'ending-card', chat_id: 1, kind: 'managed_task', phase: 'working' };
        const prior = row('chat:1', 'Previously read');
        const progress = row('progress:2', 'Working', { task_id: activity.activity_id, is_progress: true, narration: true });
        const terminal = row('progress:3', 'Done', { task_id: activity.activity_id, system_type: 'task_summary', task_terminal_status: 'completed' });
        const address = `row:1@${TS}#fedcba987654`;
        const notice = row('chat:4', 'A shared Project notice', { row_address: address, room_revisions: { 1: 2, 2: 7 } });
        const newest = (messages, found) => ({ ...page(messages),
            window: { complete: true, truncated_by: [], latest_message: { history_id: found.history_id } } });
        let arrivals = 0;
        const f = archiveRoom(t, { ...newest([prior, progress], prior), after_cursor: mode === 'after' ? 'after:recent' : null },
            { onReadingLatest: () => { arrivals += 1; } });
        f.instance.hydrateStateSnapshot({ active_chat_activities: [activity],
            active_chat_activities_complete: true, supervisor_ready: true, ...projection(1, [work(activity)], room('working')) });
        const feed = f.messages, typing = feed.querySelector('.typing-bubble');
        const box = (top, bottom) => ({ top, bottom, height: bottom - top, left: 0, right: 100, width: 100 });
        feed.clientHeight = 200;
        feed.getBoundingClientRect = () => box(0, 200);
        f.instance.page.querySelector('.chat-page-header').getBoundingClientRect = () => box(0, 40);
        document.byId.get('chat-input-area').getBoundingClientRect = () => box(180, 200);
        let scrollTop = 0;
        Object.defineProperties(feed, {
            scrollHeight: { get: () => 1000 + (typing.style.display === 'none' ? 0 : 36), set() {} },
            scrollTop: { get: () => scrollTop, set: value => { scrollTop = Math.min(value, feed.scrollHeight - feed.clientHeight); } },
        });
        const rect = ElementStub.prototype.getBoundingClientRect;
        t.mock.method(ElementStub.prototype, 'getBoundingClientRect', function () {
            return this.dataset.historyId === notice.history_id ? box(850 - scrollTop, 874 - scrollTop) : rect.call(this);
        });
        await f.instance.refreshHistory({ revision: 1 });
        assert.equal(walkCard(feed, activity.activity_id).dataset.finished, '0');
        assert.deepEqual([typing.style.display, scrollTop], ['none', 800], 'following with a foreground card and no fallback');
        if (mode === 'latest') {
            t.mock.method(console, 'error', () => {});
            f.respond({ httpStatus: 503, body: { error: 'Temporarily unavailable' } });
            const failed = await f.instance.refreshHistory({ revision: 2 });
            assert.equal(failed.painted, false, '↓ must fetch a standalone latest page after a failed refresh');
        }
        arrivals = 0;
        const historyReads = () => f.calls.filter(url => url.pathname === '/api/chat/history');
        const before = historyReads().length;
        f.respond(mode === 'after' ? { ...newest([terminal, notice], notice), after_cursor: 'after:next' }
            : newest([progress, terminal, notice], notice));  // dropping the old newest snapshot rechains inside syncHistory
        if (mode === 'latest') await f.instance.showLatest();
        else {
            const result = await f.instance.refreshHistory({ revision: 2 });
            assert.deepEqual([result.painted, result.read], [true, false]);
        }
        assert.deepEqual(historyReads().slice(before).map(url => url.searchParams.get('cursor')), [mode === 'after' ? 'after:recent' : null]);
        assert.equal(walkCard(feed, activity.activity_id).dataset.finished, '1');
        assert.deepEqual([typing.style.display, scrollTop], ['', 836]);
        assert.deepEqual([arrivals, f.sharedReads], [0, []], 'no ordinary or shared read credit from the pre-flush viewport');
        nextFrame();
        nextFrame();
        assert.deepEqual([arrivals, [...f.sharedReads]], [0, []], 'the clipped notice stays unread through paint');
        for (const handler of feed.listeners.get('wheel')) handler({ type: 'wheel', deltaY: -36, target: feed, timeStamp: 0 });
        feed.scrollTop = 800;
        for (const handler of feed.listeners.get('scroll')) handler({ target: feed });
        nextFrame();
        assert.deepEqual([arrivals, [...f.sharedReads]], [1, []], 'arriving at the notice precedes its first exposed paint');
        nextFrame();
        assert.deepEqual([arrivals, f.sharedReads], [1, [address]], 'the notice really shown now is read in both rooms');
    });
}

for (const mode of ['rechain', 'latest']) {
    test(`a touch reader keeps an after-only row when a late row shifts the feed (${mode})`, async t => {
        const a = row('chat:1', 'Previous page');
        const b = row('chat:2', 'Under the finger', { ts: '2026-09-12T12:02:00Z' });
        const late = row('chat:3', 'A tall message placed above both', { ts: '2026-09-12T11:59:00Z' });
        const c = row('chat:4', 'The new end', { ts: '2026-09-12T12:03:00Z' });
        const latest = (rows, newest, after_cursor) => ({ ...page(rows), after_cursor,
            window: { complete: true, truncated_by: [], latest_message: { history_id: newest.history_id } } });
        const touches = new Map();
        let after = latest([b], b, 'after:b');
        const f = archiveRoom(t, latest([a], a, 'after:a'), {
            older: () => after, seed: doc => {
                doc.addEventListener = (type, fn) => { if (type.startsWith('touch')) touches.set(type, fn); };
            },
        });
        const feed = f.messages;
        const find = row => feed.querySelector(`[data-history-id="${row.history_id}"]`);
        const box = (top, height) => ({ top, bottom: top + height, height, left: 0, right: 100, width: 100 });
        const sizes = { 'chat:1': 60, 'chat:2': 300, 'chat:3': 320, 'chat:4': 420 };
        const height = node => sizes[node.dataset.historyId] || 0;
        const browserRect = ElementStub.prototype.getBoundingClientRect;
        t.mock.method(ElementStub.prototype, 'getBoundingClientRect', function () {
            const index = feed.children.indexOf(this);
            if (!height(this) || index < 0) return browserRect.call(this);
            const before = feed.children.slice(0, index).reduce((sum, node) => sum + height(node), 0);
            return box(200 + before - feed.scrollTop, height(this));
        });
        feed.clientHeight = feed.offsetHeight = 200;
        feed.getBoundingClientRect = () => box(0, 200);
        let scrollTop = 0;
        Object.defineProperties(feed, {
            scrollHeight: { get: () => 200 + feed.children.reduce((sum, node) => sum + height(node), 0), set() {} },
            scrollTop: { get: () => scrollTop, set: v => { scrollTop = Math.max(0, Math.min(v, feed.scrollHeight - 200)); } },
        });

        const reads = () => f.calls.filter(url => url.pathname === '/api/chat/history');
        // Let Main finish opening before the failed refresh can reset its initial history read.
        await settle(() => f.instance.hasPaintedHistory());
        assert.equal(f.instance.hasPaintedHistory(), true);
        await f.instance.refreshHistory({ revision: 2 });
        assert.deepEqual(reads().map(url => url.searchParams.get('cursor')), [null, 'after:a']);
        const original = find(b);
        assert.ok(original, 'B was mounted by the after response');
        const take = held();
        if (mode === 'latest') {
            t.mock.method(console, 'error', () => {});
            after = { httpStatus: 503, body: { error: 'Temporarily unavailable' } };
            f.respond(after);
            assert.equal((await f.instance.refreshHistory({ revision: 3 })).painted, false);
        }
        f.respond(take.promise);
        const before = reads().length;
        let returning;
        if (mode === 'latest') returning = f.instance.showLatest({ reason: 'retry' });
        else {
            f.disconnect();
            assert.equal(f.status(), 'Reconnecting…', 'the room heard its socket close');
            f.reconnect();
        }
        await settle(() => reads().length > before);
        await drain(3);  // let ↓ land at its retained end before the finger comes down
        assert.deepEqual(reads().slice(before).map(url => url.searchParams.get('cursor')), [null]);
        const place = original.getBoundingClientRect().top;
        assert.equal(place, -100, 'B fills the viewport, A is already above it');
        assert.equal(window.getSelection(), null);
        touches.get('touchstart')({ target: original, touches: [{}] });

        take.release(latest([late, c], c, 'after:c'));
        if (returning) await returning;
        await settle(() => Boolean(find(c)));
        assert.ok(find(c), 'the recovered snapshot was drawn');
        assert.equal(find(b) === original, true, 'the touch reader keeps the exact after-only node');
        assert.equal(original.getBoundingClientRect().top, place, 'the late row is compensated before eviction');
        assert.equal(find(a), null, 'the row still outside the restored viewport is released');

        touches.get('touchend')({ target: original, touches: [] });
        await drain(2);
        feed.scrollTop = feed.scrollHeight;
        for (const handler of feed.listeners.get('scroll')) handler({ target: feed });
        nextFrame();
        assert.equal(find(b), null, 'the temporary hold ends when B leaves the reading viewport');
        assert.equal(reads().length, before + 1, 'retirement does not fetch another page');
    });
}


const workCardHistory = row('progress:901', 'Working in this Project', { task_id: 'reply-work', is_progress: true, narration: true });
const workReplyHistory = row('chat:902', 'A reply from the Main portal', {
    role: 'user', chat_id: 1, client_message_id: 'reply-902', row_address: 'row:1@t#reply902',
    sender_session_id: 'same-tab', ingress_accepted: true,
    reply_to: { address: 'task:reply-work', role: 'assistant', kind: 'work_card', snippet: 'Working', work_task_id: 'reply-work' },
});

// The owner's Reply to a work card is the feed's own chronological bubble (owner 23.11: one Reply, the work answers
// under it in the same feed) — never tucked inside the card's collapsed Details. The work's answer is a standard
// relay_reply row drawn as the feed's bubble quoting the owner message. Both appear once, live and on replay.
const userReplies = (f) => [...f.messages.querySelectorAll('.chat-bubble.user[data-client-message-id]')];

test('a live Main work reply from the same tab appears once in the open Project feed before history, and replay keeps its node', async t => {
    const f = fixture(t, page([workCardHistory]), null, { seed: () => sessionStorage.setItem('ouro_chat_session_id', 'same-tab') });
    await f.refresh();
    walkCard(f.messages, workCardHistory.task_id);
    const echo = { ...workReplyHistory, content: workReplyHistory.text, also_rooms: [2] };
    const reads = f.calls.length;
    f.emit(echo);
    assert.equal(f.calls.length, reads, 'the live transport paints without a history read');
    const shown = userReplies(f);
    assert.equal(shown.length, 1);
    const [bubble] = shown;
    assert.equal(bubble.parentElement, f.messages, 'the reply is the feed\'s own node, not the card\'s Details');
    assert.equal(bubble.dataset.rowAddress, workReplyHistory.row_address);
    f.emit(echo);
    await f.refresh(page([workCardHistory, workReplyHistory]));
    f.emit(echo);
    assert.deepEqual(userReplies(f), [bubble]);
    assert.equal(bubble.dataset.historyId, workReplyHistory.history_id);
    assert.equal(bubble.parentElement, f.messages);
});

test('a late older Reply is inserted before the newer Reply in the feed', async t => {
    const f = fixture(t, page([workCardHistory, workReplyHistory]));
    await f.refresh();
    const [newer] = userReplies(f);
    const older = { ...workReplyHistory, ts: '2026-01-01T00:00:00Z', history_id: 'chat:899',
        client_message_id: 'reply-899', row_address: 'row:1@t#reply899', text: 'An older reply' };
    f.emit({ ...older, content: older.text, also_rooms: [2] });
    assert.deepEqual(userReplies(f).map(node => node.dataset.clientMessageId), ['reply-899', 'reply-902']);
    assert.equal(userReplies(f)[1], newer);
    await f.refresh(page([older, workCardHistory, workReplyHistory]));
    assert.deepEqual(userReplies(f).map(node => node.dataset.clientMessageId), ['reply-899', 'reply-902']);
});

test('a work-reply arrival lights New activity on replay, without moving the reader or repeating the row', async t => {
    const initial = [...presentRows(900), workCardHistory];
    const f = fixture(t, page(initial));
    await f.refresh();
    walkCard(f.messages, workCardHistory.task_id);
    readUp(f);
    // Independent scroll geometry: a new feed row does not change this reader's distance from the live edge.
    Object.defineProperty(f.messages, 'scrollHeight', { configurable: true, get: () => 1500, set() {} });
    f.messages.scrollTop = 400;
    assert.equal(latestButton().getAttribute('aria-label'), 'Scroll to latest message');
    await f.refresh(page([...initial, workReplyHistory]));
    assert.equal(latestButton().getAttribute('aria-label'), 'New activity — scroll to latest message');
    assert.equal(f.messages.scrollTop, 400);
    const shown = userReplies(f);
    assert.equal(shown.length, 1);
    const [bubble] = shown;
    assert.equal(bubble.parentElement, f.messages);
    await f.refresh(page([...initial, workReplyHistory]));
    assert.deepEqual(userReplies(f), [bubble]);
    assert.equal(f.messages.scrollTop, 400);
});

const localWorkReply = row('chat:910', 'Please check the search', {
    role: 'user', chat_id: 2, client_message_id: 'reply-910', row_address: 'row:2@t#reply910',
    sender_session_id: 'same-tab', ingress_accepted: true,
    reply_to: { address: 'task:reply-work', role: 'assistant', kind: 'work_card', snippet: 'Working', work_task_id: 'reply-work' },
});
const workAnswer = row('chat:911', 'Checked — the search is fine', {
    role: 'assistant', system_type: 'relay_reply', task_id: 'reply-work', row_address: 'row:2@t#answer911',
    reply_to: { address: 'row:2@t#reply910', role: 'user', kind: 'message', snippet: 'Please check the search', target_home: 'room' },
    reply_to_relay: 'relay:reply-work',
});

test('the addressed work answers with a visible relay_reply under the owner reply, once, live and on replay', async t => {
    const f = fixture(t, page([workCardHistory, localWorkReply]));
    await f.refresh();
    const [replyBubble] = userReplies(f);
    assert.equal(replyBubble.parentElement, f.messages);
    const delivered = { ...workAnswer, attachment_access: [{ n: 1, name: 'clip.mp4', kind: 'video', access: 'path' }] };
    f.emit({ ...delivered, content: workAnswer.text });
    const answerOf = () => [...f.messages.querySelectorAll('.chat-bubble.assistant')]
        .find(node => node.dataset.rowAddress === workAnswer.row_address);
    const answer = answerOf();
    assert.ok(answer, 'the work answer is drawn');
    const receipt = answer.querySelector('.msg-attachment-access');
    assert.match(receipt?.firstElementChild?.dataset.access ?? '', /^clip\.mp4: not opened;/);
    assert.equal(answer.parentElement, f.messages, 'the answer is the feed\'s node, not tucked in the card');
    const quote = answer.querySelector('.chat-quote');
    assert.ok(quote, 'the answer carries the quote of the owner message');
    assert.equal(quote.dataset.address, localWorkReply.row_address);
    const kids = [...f.messages.children];
    assert.ok(kids.indexOf(replyBubble) < kids.indexOf(answer), 'the answer stands after the owner reply');
    const count = f.messages.querySelectorAll('.chat-bubble.assistant').length;
    await f.refresh(page([workCardHistory, localWorkReply, delivered]));
    assert.equal(answerOf(), answer, 'replay keeps the one answer node');
    assert.equal(answer.querySelector('.msg-attachment-access'), receipt);
    assert.equal(f.messages.querySelectorAll('.chat-bubble.assistant').length, count, 'no second answer');
});

test('history shows what a proactive answer received of the owner file', async t => {
    const answer = row('chat:912', 'The PDF did not reach the model.', {
        system_type: 'proactive_message', task_id: 'reply-work',
        attachment_access: [{ n: 1, name: 'report.pdf', kind: 'pdf', access: 'omitted' }],
    });
    const f = fixture(t, page([answer]));
    await f.refresh();
    const receipt = f.bubbles()[0]?.querySelector('.msg-attachment-access');
    assert.match(receipt?.firstElementChild?.dataset.access ?? '', /^report\.pdf: not shown to the model/);
});

test('authoritative history reconciles only derived_question quotes on mounted bubbles while preserving explicit Reply, focus and reading place', async t => {
    const f = fixture(t, page([]));
    const derived = (extra = {}) => ({
        address: 'row:1@q#1', role: 'assistant', kind: 'question', author_label: 'Ouroboros',
        snippet: 'Which report format?', room_label: 'Main', ts: TS, derived_question: true, ...extra,
    });
    const quoteOf = (bubble) => bubble.children.find(child => child.classList.contains('chat-quote')) || null;

    // 1. Live shared frame arrives without reply_to (e.g. also_rooms broadcast): bubble mounts with no quote.
    f.emit({
        role: 'user', content: 'Yes, PDF', ts: TS, row_address: 'row:2@a#1',
        client_message_id: 'cm-late-1', also_rooms: [1],
    });
    const mounted = f.bubbles().find(node => node.dataset.clientMessageId === 'cm-late-1');
    assert.ok(mounted);
    assert.equal(quoteOf(mounted), null);

    // Also mount an explicit owner Reply bubble and an extra older bubble so we can verify reading position stability.
    const explicitRow = row('chat:49', 'Explicit reply text', {
        role: 'user', row_address: 'row:2@a#0',
        reply_to: { address: 'row:2@q#0', role: 'assistant', snippet: 'Owner explicit target', ts: TS },
    });
    const lateRow = (extra = {}) => row('chat:50', 'Yes, PDF', {
        role: 'user', row_address: 'row:2@a#1', client_message_id: 'cm-late-1', ...extra,
    });

    // 2. Authoritative history refresh adds the derived_question quote onto the same mounted bubble.
    await f.refresh(page([explicitRow, lateRow({ reply_to: derived() })]));
    assert.equal(f.bubbles().filter(node => node.dataset.clientMessageId === 'cm-late-1').length, 1);
    const firstQuote = quoteOf(mounted);
    assert.ok(firstQuote);
    assert.equal(firstQuote.dataset.derivedQuestion, '1');
    assert.match(firstQuote.querySelector('.chat-quote-room').textContent, /Main/);
    const explicitBubble = f.bubbles().find(node => node.dataset.historyId === 'chat:49');
    const explicitQuote = quoteOf(explicitBubble);
    assert.ok(explicitQuote);
    assert.equal(explicitQuote.dataset.derivedQuestion, undefined);

    // 3. Duplicate live frame without reply_to must NOT remove the derived question quote.
    f.emit({
        role: 'user', content: 'Yes, PDF', ts: TS, row_address: 'row:2@a#1',
        client_message_id: 'cm-late-1', also_rooms: [1],
    });
    assert.equal(quoteOf(mounted), firstQuote);

    // 4. Unchanged history refresh keeps the exact same quote DOM node and focus on its button.
    const firstBtn = firstQuote.querySelector('.chat-quote-main');
    firstBtn.focus();
    assert.equal(globalThis.document.activeElement, firstBtn);
    await f.refresh(page([explicitRow, lateRow({ reply_to: derived() })]));
    assert.equal(quoteOf(mounted), firstQuote);
    assert.equal(globalThis.document.activeElement, firstBtn);

    // 5. History refresh with changed room_label updates the derived quote in place and keeps focus + reading place.
    f.messages.scrollTop = 120;
    for (const handler of f.messages.listeners.get('wheel')) handler({ type: 'wheel', deltaY: -40 });
    for (const handler of f.messages.listeners.get('scroll')) handler({});
    const savedScroll = f.messages.scrollTop;
    await f.refresh(page([explicitRow, lateRow({ reply_to: derived({ room_label: 'Project Alpha' }) })]));
    const secondQuote = quoteOf(mounted);
    assert.notEqual(secondQuote, firstQuote);
    assert.match(secondQuote.querySelector('.chat-quote-room').textContent, /Project Alpha/);
    assert.equal(globalThis.document.activeElement, secondQuote.querySelector('.chat-quote-main'));
    assert.equal(f.messages.scrollTop, savedScroll, 'reading place stays steady while derived quote updates');

    // 6. Authoritative history refresh without reply_to removes only the derived quote (moving focus to bubble),
    //    and leaves the explicit owner Reply untouched even when its row carries no reply_to.
    await f.refresh(page([
        row('chat:49', 'Explicit reply text', { role: 'user', row_address: 'row:2@a#0' }),
        lateRow(),
    ]));
    assert.equal(quoteOf(mounted), null);
    assert.equal(globalThis.document.activeElement, mounted);
    assert.equal(quoteOf(explicitBubble), explicitQuote, 'explicit Reply is never removed by history reconciliation');
    assert.equal(f.messages.scrollTop, savedScroll, 'reading place stays steady when derived quote disappears');
});

test('retained origin_projected bubble reconciles its derived_question quote across refresh and canonical adoption', async t => {
    const f = fixture(t, page([]));
    const derived = (roomLabel) => ({
        address: 'row:1@q#7', role: 'assistant', kind: 'question', author_label: 'Ouroboros',
        snippet: 'Continue with migration?', room_label: roomLabel, ts: TS, derived_question: true,
    });
    const quoteOf = (bubble) => bubble.children.find(child => child.classList.contains('chat-quote')) || null;

    // Retained origin_projected copy arrives without a history_id and with a derived question quote.
    await f.refresh(page([{
        role: 'user', text: 'Go ahead', ts: TS, origin_projected: true, origin_id: 'origin-late-7',
        row_address: 'row:2@a#7', reply_to: derived('Main'),
    }]));
    const bubble = f.bubbles().find(node => node.dataset.originId === 'origin-late-7');
    assert.ok(bubble);
    assert.match(quoteOf(bubble).querySelector('.chat-quote-room').textContent, /Main/);

    // Subsequent history read updates the origin_projected copy's derived quote in place.
    await f.refresh(page([{
        role: 'user', text: 'Go ahead', ts: TS, origin_projected: true, origin_id: 'origin-late-7',
        row_address: 'row:2@a#7', reply_to: derived('HQ'),
    }]));
    assert.match(quoteOf(bubble).querySelector('.chat-quote-room').textContent, /HQ/);

    // Canonical history row adopts the retained copy and removes the stale derived quote when source is gone.
    await f.refresh(page([row('chat:70', 'Go ahead', {
        role: 'user', origin_id: 'origin-late-7', row_address: 'row:2@a#7',
    })]));
    assert.equal(bubble.dataset.historyId, 'chat:70');
    assert.equal(bubble.dataset.originProjected, undefined);
    assert.equal(quoteOf(bubble), null);
});

test('an open question\'s owed delivery follows the order of a live frame and the history read that names it', async t => {
    const owed = { kind: 'answer', state: 'owed' };
    const quiz = (extra) => ({ quiz_id: 'q-60', state: 'answered', answered_index: 0, ...extra });
    // As the server sends them: the question's row and its saved answer replayed beside the page, each with the
    // question's current delivery, or none.
    const rows = (extra = {}) => page([
        row('chat:60', 'Merge now?', { msg_type: 'quiz', task_id: 'root-q', quiz: { ...quiz(extra), options: [{ label: 'Yes' }, { label: 'No' }] } }),
        { role: 'system', text: '', is_progress: false, system_type: 'quiz_answer', task_id: 'root-q', ts: TS, quiz: quiz(extra) },
    ]);
    const f = fixture(t, rows({ question_delivery: owed }));
    await f.refresh();
    const card = f.messages.children.flatMap((node) => node.children || [])
        .find((node) => node.classList?.contains('chat-quiz-card') && node.dataset.quizId === 'q-60');
    const status = () => card.querySelector('.chat-quiz-status-text').textContent;
    const liveOwed = () => f.emitQuizState({ type: 'quiz_state', quiz_id: 'q-60', task_id: 'root-q', state: 'answered',
        answered_index: 0, question_delivery: owed });
    const pending = 'Answer recorded · delivery pending';
    assert.equal(status(), pending);
    // A history read is no live frame: its replayed answer stated the owed delivery as of its own read, and a later
    // read whose record names none drops it (the answer row's address proves recording, never receipt).
    await f.refresh(rows());
    assert.equal(status(), 'You answered');
    // 1. A live frame states the debt again; a read asked for after it finds none: that older fact goes too.
    liveOwed();
    assert.equal(status(), pending);
    const stated = Date.now();
    while (Date.now() <= stated) await new Promise((resolve) => setTimeout(resolve, 1));
    await f.refresh(rows());
    assert.equal(status(), 'You answered');
    // 2. A read already asked for when the live frame came answers later without it: the newer fact stays.
    let answer;
    const late = new Promise((resolve) => { answer = resolve; });
    const asked = f.calls.length;
    const reading = f.refresh(late);
    await settle(() => f.calls.length > asked);
    liveOwed();
    assert.equal(status(), pending);
    answer(rows());
    await reading;
    assert.equal(status(), pending, 'the late snapshot clears no delivery stated after its read began');
    assert.equal(f.messages.children.flatMap((node) => node.children || [])
        .filter((node) => node.classList?.contains('chat-quiz-card')).length, 1, 'one open card throughout');
});

// The window's topmost saved row is a work card's line, older than the conversation shown. A changed view refuses the
// older cursor; Load more goes on around the conversation, since the page around a line positions no conversation row
// (the server's `around_unpositioned`) and so has nothing older.
test('a changed view re-anchors on the conversation shown, not on a work card line above it', async (t) => {
    recordRenderedMarkup(t);
    const id = 'scratch-work';
    const line = row('progress:11', 'Writing the full post', { task_id: id, is_progress: true, narration: true,
        task_attempt: 1, task_terminal_status: 'completed', ts: '2026-09-12T11:00:00.000Z', row_address: addressOf('progress:11') });
    const rows = addressedRows(900);
    const f = fixture(t, page([line, ...rows], 'page:recent', 'before:1'), cursor => (cursor === 'before:1' ? viewChanged
        : page([row('chat:400', 'Older still', { row_address: addressOf('chat:400') })], 'page:older', null)));
    await f.refresh();
    const shown = f.messages.querySelectorAll('[data-row-address]').map(node => node.dataset.rowAddress)
        .filter(address => address.startsWith('row:'));
    assert.equal(shown[0], line.row_address, 'precondition: the work line is the topmost saved row shown');
    f.respond(around('chat:871', [row('chat:500', 'Above the reader in the new view', { row_address: addressOf('chat:500') }), rows[0]]));
    await f.clickOlder();
    await drain();
    assert.deepEqual(aroundReads(f), [rows[0].row_address], 'one read around the topmost conversation row shown');
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:500'), 'the new view\'s older message lands');
    assert.equal(edgeButton(f).textContent, 'Load more history');
    const before = f.calls.length;
    await f.clickOlder();
    await drain();
    assert.deepEqual(f.calls.slice(before), ['before:around'], 'and the next press reads older in the new view');
});

test('a work card\'s line alone anchors no changed view: Refresh history reads the present, never around the line', async (t) => {
    const id = 'scratch-work';
    const line = row('progress:11', 'Writing the full post', { task_id: id, is_progress: true, narration: true,
        task_attempt: 1, task_terminal_status: 'completed', ts: '2026-09-12T11:00:00.000Z', row_address: addressOf('progress:11') });
    const f = fixture(t, page([line], 'page:recent', 'before:1'), () => viewChanged);
    await f.refresh();
    await f.clickOlder();
    await drain();
    assert.deepEqual(aroundReads(f), [], 'the page around a line places no conversation row to go on from');
    assert.equal(edgeButton(f).textContent, 'Refresh history');
});

// A page of the older view (`v1`) on screen: a work's line, which draws its card, and the conversation. Load more meets
// the changed view (`v2`); its read around the conversation shown, which holds the line again, takes over the rows on
// screen. What the window still mounts of the older view decides the gap.
const viewed = (name, from, to, upper) => ({ ...spans(from, to, upper), view: name });
const presentRow = row('chat:871', 'Present 871', { row_address: addressOf('chat:871') });
const workLine = row('progress:11', 'Writing the full post', { task_id: 'scratch-work', is_progress: true, narration: true,
    task_attempt: 1, task_terminal_status: 'completed', ts: '2026-09-12T11:00:00.000Z', row_address: addressOf('progress:11') });
// As chat_history_replay.js `historyStamps` reads them (this DOM double matches one selector at a time).
const stampedIds = f => [['[data-history-id]', 'historyId'], ['[data-source-history-id]', 'sourceHistoryId']]
    .flatMap(([selector, key]) => f.messages.querySelectorAll(selector).map(node => node.dataset[key]));
const gapNamed = f => ['.chat-load-older-note', '.chat-history-gap'].map(name => f.messages.querySelector('.chat-load-older').querySelector(name))
    .some(node => node && !node.hidden && node.textContent === 'Some saved history is not loaded. Shown messages may have gaps.');
async function changedViewTakesOver(t, rows, precondition = () => {}) {
    const f = fixture(t, { ...page(rows, 'page:recent', 'before:1'), coverage: viewed('v1', 860, 900, 900) }, () => viewChanged);
    await f.refresh();
    assert.ok(walkCard(f.messages, 'scratch-work'), 'precondition: the work\'s line drew its card');
    precondition(f);
    f.respond({ ...around('chat:871', [workLine, row('chat:500', 'Above the reader in the new view', { row_address: addressOf('chat:500') }),
        presentRow]), coverage: viewed('v2', 0, 905, 905) });
    await f.clickOlder();
    await drain();
    assert.ok(f.bubbles().some(node => node.dataset.historyId === 'chat:500'), 'the new view\'s page took over the rows on screen');
    assert.ok(walkCard(f.messages, 'scratch-work'), 'the work\'s card stays');
    return f;
}

// The older view's page keeps no row the new view's read does not hold: the new view's own pages decide, and name no
// gap (`historyCoverage`).
test('a changed view\'s read that took over every row on screen names no gap of the older view', async (t) => {
    const f = await changedViewTakesOver(t, [workLine, presentRow]);
    assert.equal(gapNamed(f), false);
});

// Its authority lasts while it is the latest read: a read of the present asked for after it, in a view changed again,
// answers for the window, and that page is a fragment under the present's horizon, never the room's beginning.
test('a read of the present after the re-anchored page takes the authority back: the page names a gap, never the beginning', async (t) => {
    const f = await changedViewTakesOver(t, [workLine, presentRow]);
    await f.refresh({ ...page([workLine, presentRow, row('chat:906', 'Newest in the view changed again',
        { row_address: addressOf('chat:906') })], 'page:recent-3', 'before:3'), coverage: viewed('v3', 860, 910, 910) });
    assert.equal(gapNamed(f), true);
    assert.notEqual(f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-note').textContent,
        'Beginning of saved history');
});

// The work's review, folded into its card, stamps no node: its attempts' rows (an earlier one folded into the latest
// by the server's `review_group`) are held by the card alone (chat.js `record.historyIds`).
const review = row('chat:868', 'alpha: clean', { role: 'system', system_type: 'skill_review', task_id: 'reviewer-child',
    skill: 'alpha', group_id: 'task:scratch-work:alpha', presentation_owner_task_id: 'scratch-work', job_id: 'job-2',
    row_address: addressOf('chat:868'), review_group: { surface: 'skill', id: 'task:scratch-work:alpha', skill: 'alpha',
        presentation_owner_task_id: 'scratch-work', status: 'clean', attempts: [
            { history_id: 'chat:866', job_id: 'job-1', skill: 'alpha', status: 'clean' },
            { history_id: 'chat:868', job_id: 'job-2', skill: 'alpha', status: 'clean' }] } });

// But a page of the older view still counts while a row of its own stays mounted, a row only a work card holds too
// (chat.js `mountedIds`): the views mix, so the gap stays named.
test('a row only its work card still holds keeps the older view\'s page counted: the gap stays named', async (t) => {
    const cardAlone = f => !stampedIds(f).some(id => id === 'chat:866' || id === 'chat:868');
    const f = await changedViewTakesOver(t, [workLine, review, presentRow],
        before => assert.ok(cardAlone(before), `precondition: only its card holds the review's rows (${stampedIds(before)})`));
    assert.ok(cardAlone(f), 'its card alone still holds the older view\'s review');
    assert.equal(gapNamed(f), true);
});

// Nor does the gap leave with that page: off screen it is released at once, while the newest read's rows stay mounted
// by the room's own keeping (chat.js `recentHistoryIds`), one of them no longer this room's. ↓ lets the older view go.
test('a row of the older view the room still mounts keeps the gap named after its page is released, until ↓', async (t) => {
    offScreen(t);
    const moved = row('chat:872', 'Moved to another room since', { row_address: addressOf('chat:872') });
    const edgeNote = f => f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-note');
    const shown = (f, id) => f.bubbles().some(node => node.dataset.historyId === id);
    const f = fixture(t, { ...page([presentRow, moved], 'page:recent', 'before:1'), coverage: viewed('v1', 860, 900, 900) }, () => viewChanged);
    await f.refresh();
    f.respond({ ...around('chat:871', [row('chat:500', 'The room\'s first message', { row_address: addressOf('chat:500') }), presentRow], null),
        coverage: viewed('v2', 0, 905, 905) });
    await f.clickOlder();
    await drain();
    assert.ok(shown(f, 'chat:500') && shown(f, 'chat:872'), 'the new view\'s whole page stands beside a row it does not hold');
    assert.equal(gapNamed(f), true, 'the views mix on screen');
    assert.notEqual(edgeNote(f).textContent, 'Beginning of saved history');
    f.respond({ ...page([row('chat:500', 'The room\'s first message', { row_address: addressOf('chat:500') }), presentRow], 'page:recent-2', null),
        coverage: viewed('v2', 0, 905, 905) });
    pressLatest();
    await drain();
    assert.equal(shown(f, 'chat:872'), false, 'the present\'s read lets the older view\'s row go');
    assert.equal(gapNamed(f), false, 'and its gap with it');
    assert.equal(edgeNote(f).textContent, 'Beginning of saved history');
});

// Continued work across history pages (task_episodes.js): the newest episode's card carries the earlier ones' original
// nodes. When its page is released under a reader who still holds an earlier episode's page, that episode stands alone
// again with its own content, and the one before it stays folded in it; nothing hidden is left behind.
function offScreenCards(t) {
    const oldRect = ElementStub.prototype.getBoundingClientRect;
    ElementStub.prototype.getBoundingClientRect = function () {
        for (let node = this; node; node = node.parentElement) {
            if (node.dataset?.historyId || node.classList?.contains('chat-live-card')) {
                return { top: 1000, bottom: 1020, left: 0, right: 100, width: 100, height: 20 };
            }
        }
        return oldRect.call(this);
    };
    t.after(() => { ElementStub.prototype.getBoundingClientRect = oldRect; });
}

// Episode `ids[i]` is on older page i + 1 at hour 10 + (ids.length - 1 - i); each earlier one names the next as its
// admitted successor; filler pages follow, so loading more releases the newest pages first.
function episodePages(ids) {
    const failed = { is_progress: true, narration: true, chat_id: 2, task_terminal_status: 'failed', outcome_final: true,
        reason_code: 'model_provider_failed', outcome_axes: { lifecycle: { status: 'failed' } } };
    const pages = [page([row('chat:900', 'Newest')], 'page:recent', 'before:1')];
    ids.forEach((id, i) => {
        const successor = ids[i - 1];
        const offer = successor ? { continuation_offer: { eligible: false, state: 'admitted', refusal: 'already_continued',
            successor_task_id: successor } } : {};
        pages.push(page([row(`chat:${800 - i * 100}`, `Episode ${id} trace`, { ...failed, task_id: id,
            ts: `2026-09-12T${10 + ids.length - 1 - i}:00:00Z`, ...(i === ids.length - 1 ? { suggested_name: 'Audit' } : {}),
            ...offer })], `page:${i + 1}`, `before:${i + 2}`));
    });
    for (let i = ids.length + 1; i <= ids.length + 3; i += 1) {
        pages.push(page([row(`chat:${100 - i}`, `Earlier ${i}`)], `page:${i}`, i < ids.length + 3 ? `before:${i + 1}` : null));
    }
    return pages;
}

const liveCards = (f) => f.messages.children.filter((node) => node.classList.contains('chat-live-card'));
const shownCards = (f) => liveCards(f).filter((node) => !node.hidden)
    .map((node) => [node.dataset.taskId, [...node.querySelector('[data-live-episode-history]').children]
        .map((part) => part.dataset.episodeTask)]);

test('an earlier episode stands alone with its own content when the newest episode\'s page is released', async (t) => {
    offScreenCards(t);
    const pages = episodePages(['B', 'A']);
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])]);
    await f.refresh();
    for (let n = 0; n < 2; n += 1) await f.clickOlder();
    assert.deepEqual(shownCards(f), [['B', ['A']]], 'one card for the work, the first episode folded in it');
    const first = walkCard(f.messages, 'A');
    const own = walkCard(f.messages, 'B').querySelector('[data-episode-task="A"]').querySelector('[data-live-timeline]');
    assert.ok(own, 'the first episode\'s own timeline is in the Details');
    for (let n = 0; n < 2; n += 1) await f.clickOlder();
    assert.ok(!walkCard(f.messages, 'B'), 'the newest episode\'s card left with its page');
    assert.deepEqual(shownCards(f), [['A', []]], 'the earlier episode stands alone again, visible');
    assert.equal(walkCard(f.messages, 'A'), first, 'the same card, not a copy');
    assert.equal(first.dataset.episodeOf, undefined);
    assert.equal(first.querySelector('[data-live-timeline]'), own, 'with its original timeline');
    assert.match(first.querySelector('[data-live-phase]').textContent, /Stopped/, 'its own outcome redrawn');
});

test('three episodes released newest first unfold one at a time, then nothing hidden is left', async (t) => {
    offScreenCards(t);
    const pages = episodePages(['C', 'B', 'A']);
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])]);
    await f.refresh();
    for (let n = 0; n < 3; n += 1) await f.clickOlder();
    assert.deepEqual(shownCards(f), [['C', ['A', 'B']]]);
    await f.clickOlder();
    assert.deepEqual(shownCards(f), [['B', ['A']]], 'the middle episode carries the first again');
    assert.equal(walkCard(f.messages, 'A').hidden, true);
    assert.equal(walkCard(f.messages, 'A').dataset.episodeOf, 'B');
    await f.clickOlder();
    assert.deepEqual(shownCards(f), [['A', []]]);
    assert.equal(liveCards(f).length, 1, 'no hidden card of a released episode stays behind');
    pressLatest();
    await drain();
    assert.deepEqual(liveCards(f).map((node) => node.dataset.taskId), [], 'returning to the present releases them all');
});

// A page that leaves takes its own episode's card, lines and Details, and only them (#5096 second review). `rows` are each
// page's episodes (id, hour, successor named); the room's recent page holds `recent`; four filler pages follow.
function workPages(recent, rows) {
    const failed = { is_progress: true, narration: true, chat_id: 2, task_terminal_status: 'failed', outcome_final: true,
        reason_code: 'model_provider_failed', outcome_axes: { lifecycle: { status: 'failed' } } };
    const trace = ([id, hour, successor], index) => row(`chat:${hour * 10 + index}`, `Episode ${id} trace`, { ...failed, task_id: id,
        ts: `2026-09-12T${hour}:00:00Z`, ...(id === 'A' ? { suggested_name: 'Audit' } : {}),
        ...(successor ? { continuation_offer: { eligible: false, state: 'admitted', refusal: 'already_continued', successor_task_id: successor } } : {}) });
    const pages = [page([row('chat:900', 'Newest'), ...recent.map(trace)], 'page:recent', 'before:1')];
    rows.forEach((episodes, i) => pages.push(page(episodes.map(trace), `page:${i + 1}`, `before:${i + 2}`)));
    for (let i = rows.length + 1; i <= rows.length + 4; i += 1) {
        pages.push(page([row(`chat:${100 - i}`, `Earlier ${i}`)], `page:${i}`, i < rows.length + 4 ? `before:${i + 1}` : null));
    }
    return pages;
}

test('a focused parent heading holds the earlier helper row that places it, even after its own page leaves', async (t) => {
    offScreenCards(t);
    const pages = workPages([], [[['A', 12]], []]);
    const helper = row('progress:300', 'Earlier helper work', { task_id: 'helper', parent_task_id: 'A', root_task_id: 'A',
        delegation_role: 'subagent', task_terminal_status: 'completed', outcome_final: true,
        is_progress: true, narration: true, ts: '2026-09-12T10:00:00Z', history_position: { source: 'progress', offset: 300 } });
    pages[1].messages.push(row('chat:500', 'Conversation on the parent page'));
    pages[2].messages.push(row('chat:300', 'Earlier conversation'), helper);
    const f = fixture(t, pages[0], cursor => pages[Number(cursor.split(':')[1])]);
    await f.refresh();
    await f.clickOlder(); await f.clickOlder();
    const parent = walkCard(f.messages, 'A'), child = walkCard(f.messages, 'helper');
    assert.ok(parent.contains(child), 'the replay owner nested the helper rather than drawing a second card');
    assert.deepEqual([parent.dataset.historySource, parent.dataset.historyOffset], ['progress', '300']);
    for (let n = 0; n < 2; n += 1) await f.clickOlder();
    assert.ok(!f.bubbles().some(node => node.dataset.historyId === 'chat:500'), 'the parent’s page already left');
    parent.querySelector('[data-live-summary-button]').focus();
    await f.clickOlder();
    assert.ok(walkCard(f.messages, 'A') === parent, 'the reader still has the same parent');
    assert.ok(walkCard(f.messages, 'helper') === child, 'its borrowed placement is still held');
    f.messages.focus();
    await f.clickOlder();
    assert.equal(parent.isConnected, false, 'after focus leaves, the last child and its parent retire normally');
    assert.equal(child.isConnected, false);
});

// The host's carrier names a helper no row of the newest page tells of and has no address of its own (CLIENT_CONTRACT §5).
const quietHelper = (id, parent, ending = { task_phase: 'unfinished' }) => ({ task_id: id, ts: '', role: 'system', system_type: 'task_evidence', text: '',
    is_progress: false, narration: false, delegation_role: 'subagent', subagent_task_id: id, parent_task_id: parent, root_task_id: 'A',
    task_attempt: 1, last_line: `${id} said this`, last_line_at: '2026-09-12T11:00:00Z', ...ending });
const quietPage = (rows, helpers, teams) => ({ ...page([...rows, ...helpers]), window: { complete: true, truncated_by: [], teams } });

test('a helper only a carrier tells of leaves with the last row of its task\'s tree, and holds no card after that', async (t) => {
    offScreenCards(t);
    const said = (n) => row(`chat:${n}`, `A says ${n}`, { task_id: 'A', is_progress: true, narration: true });
    const newest = (...rows) => quietPage(rows, [quietHelper('lead', 'A'), quietHelper('leaf', 'lead')], { A: ['lead'], lead: ['leaf'] });
    const f = fixture(t, newest(said(10), said(11)));
    await f.refresh();
    const cards = ['A', 'lead', 'leaf'].map(id => walkCard(f.messages, id));
    assert.ok(cards[0].contains(cards[1]) && cards[1].contains(cards[2]), 'each stands in its own lead\'s card');
    await f.refresh(newest(said(11), said(12)));
    assert.deepEqual(cards.map(card => card.isConnected), [true, true, true], 'its first row left: the task is still here');
    await f.refresh(page([row('chat:20', 'The conversation went on')]));
    assert.deepEqual(cards.map(card => card.isConnected), [false, false, false]);
    assert.equal(liveCards(f).length, 0, 'no card of it stays behind');
});

test('a quiet helper stays while the page names it, though its working task has no row left there, and leaves with that page', async (t) => {
    offScreenCards(t);
    const done = { task_terminal_status: 'completed', outcome_phase: 'done', outcome_final: true };
    const newest = (...rows) => quietPage(rows, [quietHelper('ended', 'A', done), quietHelper('open', 'A')], { A: ['ended', 'open'] });
    // What such a page says of the task itself: evidence of its calls, with no address either.
    const working = { task_id: 'A', ts: TS, role: 'system', system_type: 'task_evidence', text: '', is_progress: false, narration: false,
        task_phase: 'unfinished', tool_evidence: { observations: [], coverage: { scope: 'task', complete: true } } };
    const f = fixture(t, newest(row('chat:10', 'A says it hands out two checks', { task_id: 'A', is_progress: true, narration: true })));
    await f.refresh();
    f.instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities_complete: true,
        active_chat_activities: [{ activity_id: 'A', chat_id: 2, kind: 'managed_task', phase: 'working' }] }, Infinity, 1);
    const cards = ['ended', 'open'].map(id => walkCard(f.messages, id));
    for (const n of [20, 21]) {
        await f.refresh(newest(row(`chat:${n}`, 'Another talk goes on'), working));
        assert.deepEqual(['ended', 'open'].map(id => walkCard(f.messages, id)), cards, 'the very cards');
    }
    await f.refresh(page([row('chat:30', 'And on')]));
    assert.deepEqual(cards.map(card => card.isConnected), [false, false]);
});

test('the middle episode\'s page leaving takes only its Details; the loaded one stays folded, returned ones fold back', async (t) => {
    offScreenCards(t);
    const pages = workPages([['C', 12]], [[['B', 11, 'C']], [['A', 10, 'B']]]);
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])]);
    const lines = () => (walkCard(f.messages, 'C').querySelector('[data-live-episodes]').innerHTML.match(/data-episode="/g) || []).length;
    await f.refresh();
    for (let n = 0; n < 2; n += 1) await f.clickOlder();
    assert.deepEqual(shownCards(f), [['C', ['A', 'B']]], 'one card for the work, both earlier episodes folded in it');
    for (let n = 0; n < 2; n += 1) await f.clickOlder();
    assert.deepEqual(shownCards(f), [['C', ['A']]], 'the middle episode left with its page, its Details too');
    assert.deepEqual(liveCards(f).map((node) => node.dataset.taskId).sort(), ['A', 'C'], 'no hidden card of it stays');
    assert.equal(lines(), 2, 'the work\'s lines name the episodes still loaded');
    await f.clickOlder();
    assert.deepEqual(shownCards(f), [['C', []]], 'the first episode left too');
    const card = walkCard(f.messages, 'C');
    assert.equal(card.querySelector('[data-live-episode-history]').hidden, true, 'no empty Details');
    assert.equal(lines(), 0, 'nor lines of episodes no longer here');
    assert.equal(card.querySelector('[data-live-title]').textContent, 'Audit', 'the work keeps its name');
    assert.deepEqual(liveCards(f).map((node) => node.dataset.taskId), ['C']);
    pressLatest();
    await drain();
    for (let n = 0; n < 2; n += 1) await f.clickOlder();
    assert.deepEqual(shownCards(f), [['C', ['A', 'B']]], 'the returned pages fold back into the work\'s card');
});

test('a focused Main successor retires when the earlier episode that held its place leaves after blur', async (t) => {
    offScreenCards(t);
    const pages = workPages([], [[], []]);
    const trace = (id, offset, hour, more = {}) => row(`progress:${offset}`, `Episode ${id} trace`, {
        chat_id: 1, task_id: id, is_progress: true, narration: true, task_terminal_status: 'completed', outcome_final: true,
        ts: `2026-09-12T${hour}:00:00Z`, history_position: { source: 'progress', offset }, ...more,
    });
    pages[1].messages.push(row('chat:500', 'Conversation on the successor page'), trace('B', 500, 12));
    pages[2].messages.push(row('chat:300', 'Conversation on the predecessor page'), trace('A', 300, 10, {
        suggested_name: 'Audit', continuation_offer: { eligible: false, state: 'admitted', refusal: 'already_continued', successor_task_id: 'B' },
    }));
    const f = fixture(t, pages[0], cursor => pages[Number(cursor.split(':')[1])], { chatId: 1 });
    await f.refresh();
    await f.clickOlder(); await f.clickOlder();
    assert.deepEqual(shownCards(f), [['B', ['A']]]);
    const earlier = walkCard(f.messages, 'A'), successor = walkCard(f.messages, 'B');
    const heading = successor.querySelector('[data-live-summary-button]');
    assert.deepEqual([successor.dataset.historySource, successor.dataset.historyOffset], ['progress', '300']);
    heading.focus();
    await f.clickOlder(); await f.clickOlder();
    assert.ok(!f.bubbles().some(node => node.dataset.historyId === 'chat:500'), 'the successor page left');
    assert.equal(successor.querySelector('[data-history-id="progress:500"]'), null, 'its own trace was released');
    assert.equal(walkCard(f.messages, 'B'), successor, 'focus on its heading keeps the same card');
    assert.equal(document.activeElement, heading);
    assert.equal(walkCard(f.messages, 'A'), earlier);
    f.messages.focus();
    await f.clickOlder();
    assert.ok(!f.bubbles().some(node => node.dataset.historyId === 'chat:300'), 'the predecessor page left');
    assert.equal(earlier.isConnected, false, 'its shell left with the predecessor');
    assert.equal(successor.isConnected, false, 'the now-unheld successor leaves too');
    assert.deepEqual(liveCards(f), []);
    pressLatest();
    await drain();
    await f.clickOlder(); await f.clickOlder();
    assert.deepEqual(shownCards(f), [['B', ['A']]], 'rereading the sources reconstructs the folded work');
    assert.notEqual(walkCard(f.messages, 'B'), successor, 'recovery does not reuse the retired shell');
});

test('episodes whose rows leave in one release go together: the earlier one is never shown alone on the way', async (t) => {
    offScreenCards(t);
    const pages = workPages([], [[['A', 10, 'B'], ['B', 11]]]);
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])]);
    await f.refresh();
    await f.clickOlder();
    assert.deepEqual(shownCards(f), [['B', ['A']]]);
    const first = walkCard(f.messages, 'A'), unfolded = [];
    let hidden = first.hidden;
    Object.defineProperty(first, 'hidden', { configurable: true, get: () => hidden,
        set: (value) => { if (!value) unfolded.push('A'); hidden = value; } });
    for (let n = 0; n < 3; n += 1) await f.clickOlder();
    assert.deepEqual(liveCards(f), [], 'both cards left with their page');
    assert.deepEqual(unfolded, [], 'the earlier episode was not unfolded and shown on the way out');
});

// #5096 third review (2): a continued work's card stays drawn while its own row is loaded, whatever leaves above it: one
// with only its summary does not vanish when the earlier episode's page leaves.
test('a continued card with only its summary stays the work\'s card when the earlier episode\'s page leaves', async (t) => {
    offScreenCards(t);
    const pages = workPages([], [[['A', 10, 'B']]]);
    pages[0].messages.push(row('chat:950', 'Audit finished.', { chat_id: 2, task_id: 'B', role: 'system', system_type: 'task_summary',
        task_terminal_status: 'completed', status: 'completed', outcome_final: true, ts: '2026-09-12T12:00:00Z',
        outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } } }));
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])]);
    await f.refresh();
    await f.clickOlder();
    assert.deepEqual(shownCards(f), [['B', ['A']]], 'one card for the work');
    for (let n = 0; n < 3; n += 1) await f.clickOlder();
    assert.deepEqual(liveCards(f).map((node) => node.dataset.taskId), ['B'], 'the earlier episode left with its page');
    assert.deepEqual(shownCards(f), [['B', []]], 'the work\'s card stays drawn');
    assert.equal(walkCard(f.messages, 'B').querySelector('[data-live-title]').textContent, 'Audit');
});

// #5096 third review (4): a folded earlier episode its child card still held stays only as long as that child does.
test('a folded episode held by its child leaves with that child\'s page, never an empty shell behind', async (t) => {
    offScreenCards(t);
    const pages = workPages([['B', 12]], [[['A', 10, 'B']]]);
    const lineage = { subagent_task_id: 'kid-a', parent_task_id: 'A', root_task_id: 'A', delegation_role: 'subagent' };
    pages.splice(2, 0, page([row('chat:5', 'KID_REPORT', { ...lineage, task_id: 'kid-a', chat_id: 2, ts: '2026-09-12T09:00:00Z',
        task_terminal_status: 'completed', outcome_final: true })], 'page:2', 'before:3'));
    pages.forEach((item, index) => { if (index > 2) item.page_cursor = `page:${index}`; if (item.next_cursor) item.next_cursor = `before:${index + 1}`; });
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])]);
    await f.refresh();
    for (let n = 0; n < 2; n += 1) await f.clickOlder();
    assert.deepEqual(shownCards(f), [['B', ['A']]]);
    assert.ok(walkCard(f.messages, 'A').querySelector('[data-task-id="kid-a"]') || walkCard(f.messages, 'kid-a'), 'its child is drawn');
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3'], 'the closed episode does not stop the next gesture');
    for (let n = 0; n < 3; n += 1) await f.clickOlder();
    assert.deepEqual(liveCards(f).map((node) => node.dataset.taskId), ['B'], 'the earlier episode left with its last child');
    assert.deepEqual(shownCards(f), [['B', []]]);
});

// #5096 third review (4): an earlier episode's Details live in the work's card, not its own hidden shell; focus on its
// heading still keeps its page, and the episode, where the reader left them.
test('focus on a folded episode\'s heading keeps its page and the episode', async (t) => {
    offScreenCards(t);
    const pages = workPages([['B', 12]], [[['A', 10, 'B']]]);
    const f = fixture(t, pages[0], (cursor) => pages[Number(cursor.split(':')[1])]);
    await f.refresh();
    await f.clickOlder();
    assert.deepEqual(shownCards(f), [['B', ['A']]]);
    const heading = walkCard(f.messages, 'B').querySelector('[data-episode-task="A"]').firstElementChild;
    heading.focus();
    for (let n = 0; n < 4; n += 1) await f.clickOlder();
    assert.equal(heading.isConnected, true, 'the focused heading stays');
    assert.deepEqual(shownCards(f), [['B', ['A']]], 'with its episode');
    assert.equal(heading.parentNode.querySelector('[data-history-id]')?.dataset.historyId, 'chat:100', 'and the rows of its page');
});

// #5892. Give the history fixture a scrolling layout and deliver scroll events before each frame.
describe('Question landing before the first history page', () => {
    // The reading area runs from the header's edge to the composer; a question's head lands LANDING below that edge.
    const HEADER = 60, COMPOSER = 560, VIEW = 600, GAP = 14, LANDING = 12, PAD = { top: 74, bottom: 60 };
    const NOTE = 36, FIRST = PAD.top + NOTE + GAP - HEADER;  // the history note precedes even the oldest question
    const box = (top, height) => ({ top, bottom: top + height, height, left: 0, right: 400, width: 400 });
    const minute = (n) => new Date(Date.parse(TS) + n * 60000).toISOString();
    const stored = (at, row) => ({ ts: minute(at), history_id: `chat:${at}`, history_position: { source: 'chat:one', offset: at * 10 }, ...row });
    const rows = (from, to) => Array.from({ length: to - from + 1 }, (_, i) => from + i)
        .map((n) => stored(n, { role: n % 2 ? 'user' : 'assistant', text: `Message ${n}` }));
    const HISTORY = rows(1, 40), SAVED = rows(21, 30);

    // The two questions a pill leads to: a Project's copy in Main and Main's own, each asked at `minute(at)`.
    const OPTIONS = ['Yes', 'No'];
    const mirror = (at, id = 'one') => ({ task_id: `task-${id}`, quiz_id: `quiz-${id}`, project_id: 'p1', project_chat_id: 23,
        project_name: 'Storage', quiz_state: 'open', question: `Merge ${id}?`, options: OPTIONS, ts: minute(at) });
    const own = (at) => { const { project_id, project_chat_id, project_name, ...row } = mirror(at); return row; };
    // A question's own row in the history: the pointer to a Project's, or Main's own ask.
    const recorded = (at, row) => stored(at, row.project_id
        ? { ...row, role: 'system', system_type: 'project_question_pointer', text: `Unanswered in ${row.project_name}` }
        : { role: 'assistant', msg_type: 'quiz', task_id: row.task_id, text: row.question,
            quiz: { quiz_id: row.quiz_id, state: 'open', state_verified: true, options: OPTIONS.map((label) => ({ label })) } });
    const detailOf = (row, chatId) => ({ task_id: row.task_id,
        owner_quiz: { [row.quiz_id]: { quiz_id: row.quiz_id, state: 'open', question: row.question, options: OPTIONS, asked_at: row.ts } },
        question_rooms: { [row.quiz_id]: { state: 'known', chat_id: chatId, project_id: chatId === 1 ? '' : 'p1' } } });

    /** A room opened with `saved` as its kept text ([]: it opens blank), its first history read still out until `history`.
     *  A question's row is `size` high. Frames run only when asked, the scrolls since the last one told before its callbacks. */
    function openRoom(t, { saved = SAVED, size = 260, chatId = 1 } = {}) {
        const details = new Map(), heard = new Map(), projectId = chatId === 1 ? '' : 'p1';
        let read = held(), boxed = null;
        const priorCss = globalThis.CSS;
        globalThis.CSS = { escape: String };
        t.after(() => { globalThis.CSS = priorCss; });
        const f = fixture(t, read.promise, null, {
            chatId, projectId, asPanel: chatId !== 1, dom: { timelineText: true },
            readTask: url => ({ ok: true, json: async () => details.get(new URL(url, 'http://local').pathname) || {} }),
            seed() {
                if (saved.length) seedPreview(saved.map(row => ({
                    id: row.history_id, role: row.role, text: row.text, speaker: row.role, at: Date.parse(row.ts),
                    pos: [row.history_position.source, String(row.history_position.offset)],
                })), previewEntryKey(PREVIEW_SCOPE, [chatId, projectId]))();
                document.addEventListener = (type, fn) => { heard.set(type, [...heard.get(type) || [], fn]); };
                document.defaultView = Object.assign(window, { getComputedStyle: node => ({
                    getPropertyValue: () => '', overflowY: node === boxed ? 'auto' : 'visible',
                }) });
            },
        });
        const { instance, messages: feed } = f, doc = document;

        // The flow: rows one under another at their heights (the saved copy's inside their wrapper), a row's parts sharing its own.
        let top = 0, view = VIEW, composer = COMPOSER, scrolled = false, growth = 0;
        const shown = (node) => { for (let n = node; n && n !== feed; n = n.parentElement) if (n.hidden || n.style.display === 'none') return false; return true; };
        const parts = (node) => node.children.filter((child) => child.nodeType !== 3 && child.nodeType !== 8 && shown(child));
        const stacks = (node) => node === feed || node.dataset.savedPreview === 'true';
        const tall = (list) => list.reduce((sum, node) => sum + height(node) + GAP, 0);
        const height = (node) => stacks(node) ? tall(parts(node)) - GAP : node.children.some(child => child.classList.contains('chat-quiz-card')) ? size
            : (node.dataset.historyId || node.dataset.previewHistoryId) === 'chat:21' ? 130 + growth
            : node.dataset.historyId || node.dataset.previewHistoryId ? 130 : NOTE;
        const place = (node) => {
            const parent = node.parentElement, kids = parts(parent), index = kids.indexOf(node);
            const at = parent === feed ? { top: PAD.top - feed.scrollTop } : place(parent);
            return stacks(parent) ? box(at.top + tall(kids.slice(0, index)), height(node))
                : box(at.top + index * at.height / kids.length, at.height / kids.length);
        };
        t.mock.method(ElementStub.prototype, 'getBoundingClientRect', function () {
            if (this === feed) return box(0, view);
            if (feed.contains(this)) return shown(this) ? place(this) : box(0, 0);
            return this.closest?.('.chat-page-header') ? box(0, HEADER) : box(composer, 40);
        });
        t.mock.method(ElementStub.prototype, 'getClientRects', function () { return feed.contains(this) && !shown(this) ? [] : [this.getBoundingClientRect()]; });
        let waiting = new Map(), asked = 0;
        globalThis.requestAnimationFrame = window.requestAnimationFrame = (fn) => { waiting.set(++asked, fn); return asked; };
        globalThis.cancelAnimationFrame = window.cancelAnimationFrame = (id) => { waiting.delete(id); };
        const frame = () => {
            if (scrolled) { scrolled = false; for (const fn of feed.listeners.get('scroll')) fn({ type: 'scroll', target: feed }); }
            const due = waiting; waiting = new Map();
            for (const fn of due.values()) fn(performance.now());
        };
        // Tasks and frames in turn, until `until` holds, or until nothing more waits for a frame.
        const settle = async (until = null) => {
            for (let n = 0, idle = 0; !(until ? until() : idle > 3); n += 1) {
                assert.ok(n < 400, `the room never came to: ${until || 'rest'}`);
                await new Promise((resolve) => setTimeout(resolve, 0));
                idle = scrolled || waiting.size ? 0 : idle + 1;
                frame();
            }
        };
        const writes = [];  // the chat's own moves of the feed, never the reader's
        const end = () => Math.max(0, feed.scrollHeight - view);
        const move = (to) => { const from = top; top = Math.max(0, Math.min(to, end())); scrolled ||= top !== from; return top !== from; };
        feed.clientWidth = feed.offsetWidth = 400;
        for (const name of ['clientHeight', 'offsetHeight']) Object.defineProperty(feed, name, { get: () => view });
        Object.defineProperties(feed, {
            scrollHeight: { get: () => Math.max(view, PAD.top + tall(parts(feed)) - GAP + PAD.bottom), set() {} },
            scrollTop: { get: () => { move(top); return top; }, set: (to) => { if (move(to)) writes.push(top); } },
        });

        const find = (name) => doc.body.querySelectorAll('*').find((node) => node.classList.contains(name));
        const question = (row) => feed.querySelector(`.chat-quiz-card[data-quiz-id="${row.quiz_id}"]`)?.closest('.chat-bubble') || null;
        const below = (node) => node.getBoundingClientRect().top - HEADER;
        const message = (id) => feed.querySelectorAll('*').find((node) => [node.dataset.previewHistoryId, node.dataset.historyId].includes(id));
        const hydrated = () => feed.dataset.historyHydrated === 'true';
        return {
            doc, feed, instance, preview: () => Boolean(previewNode(f)), settle, frame, writes, end, find, question, below, message, hydrated,
            opened: () => settle(() => f.calls.length > 0).then(() => settle()),  // its saved text drawn, its first read out
            emit: row => f.emit({ type: 'chat', ...row }),
            answers: (row, answer = detailOf(row, chatId)) => details.set(`/api/tasks/${row.task_id}`, answer),
            // The pill's one question, or the row it lists for `row` where several wait, as the reader presses it.
            async goTo(row, ...others) {
                instance.hydrateStateSnapshot({ current_questions: [row, ...others], current_questions_complete: true, main_attention: [], main_attention_complete: true });
                find('chat-question-nav').click();
                doc.body.querySelectorAll('.waiting-row').find((node) => node.children[0].textContent === row.question)?.click();
                await settle(() => question(row) && doc.activeElement === question(row).querySelector('.chat-quiz-question'));
                await settle();
                return question(row);
            },
            async history(messages = HISTORY) {
                read.release(page(messages));
                await settle(hydrated);
                await settle();
            },
            async refused() {
                read.release({ httpStatus: 503, body: { error: 'busy' } });
                await settle();
                read = held();
                f.respond(read.promise);
            },
            // What the reader reads: the first message reaching below the header, and where it is drawn.
            line() {
                const node = feed.querySelectorAll('*').find((item) => (item.dataset.previewHistoryId || item.dataset.historyId) && item.getBoundingClientRect().bottom > HEADER);
                return { id: node.dataset.previewHistoryId || node.dataset.historyId, top: below(node) };
            },
            // An event as the page hears it: the document first, then the feed it happens in.
            happens(type, target, init = {}) {
                const event = { type, target, timeStamp: performance.now(), preventDefault() {}, stopPropagation() {}, ...init };
                for (const fn of heard.get(type) || []) fn(event);
                if (feed.contains(target)) for (const fn of feed.listeners.get(type) || []) fn(event);
            },
            scrolls: (by) => { move(top + by); },  // the engine moves the feed for the reader
            resize: (by) => { view += by; composer += by; instance.reflowViewport(); },
            rewrap: () => { feed.clientWidth = feed.offsetWidth = 340; growth = 40; size += 60; instance.reflowViewport(); },
            bound: (node) => { boxed = node; Object.assign(node, { clientHeight: 40, scrollHeight: 400, scrollTop: 60 }); },
        };
    }

    /** Pressed before the history: the saved text, or nothing, still stands, and the question is on screen. */
    async function landEarly(room, row, ...others) {
        room.answers(row);
        await room.opened();
        const node = await room.goTo(row, ...others);
        assert.equal(room.hydrated(), false);
        assert.ok(room.below(node) >= LANDING && node.getBoundingClientRect().top < COMPOSER, 'the question is on screen');
        room.writes.length = 0;
        return node;
    }

    for (const [where, at, saved, ask, whose] of [
        ['older than every message', 0, SAVED, mirror, 'a Project’s'], ['older than every message', 0, SAVED, own, 'Main’s own'],
        ['between the messages', 25.5, SAVED, mirror, 'a Project’s'], ['between the messages', 25.5, SAVED, own, 'Main’s own'],
        ['newer than every message', 50, SAVED, mirror, 'a Project’s'], ['newer than every message', 50, SAVED, own, 'Main’s own'],
        ['older than every message', 0, [], mirror, 'a Project’s'], ['between the messages', 25.5, [], own, 'Main’s own'],
    ]) {
        test(`${whose} question ${where}, gone to over ${saved.length ? 'the saved text' : 'a blank room'}, stands under the header once history lands`, async (t) => {
            const room = openRoom(t, { saved });
            const row = ask(at), node = await landEarly(room, row);
            const landed = room.below(node);
            assert.equal(room.preview(), saved.length > 0);
            await room.history();
            assert.equal(room.preview(), false);
            assert.equal(room.question(row), node, 'the card gone to, never a second one');
            if (at === 0) assert.deepEqual([room.below(node), room.feed.scrollTop], [FIRST, 0]);
            else if (at < 50) assert.equal(room.below(node), landed, 'the whole card stays at the original landing');
            else assert.deepEqual([room.feed.scrollTop, node.getBoundingClientRect().bottom <= COMPOSER], [room.end(), true],
                'nothing below it to scroll to: the whole card stands at the feed’s end');
            assert.equal(room.doc.activeElement, node.querySelector('.chat-quiz-question'));
            assert.deepEqual(node.querySelectorAll('.chat-quiz-option').map((button) => button.disabled), [false, false]);
            assert.equal(room.find('chat-question-nav').hidden, true);
        });
    }

    for (const [ask, whose] of [[mirror, 'a Project’s'], [own, 'Main’s own']]) {
        test(`${whose} question the history itself names stays the same card under the header`, async (t) => {
            const room = openRoom(t), row = ask(25.5), node = await landEarly(room, row);
            const landed = room.below(node);
            await room.history([...HISTORY.slice(0, 25), recorded(25.5, row), ...HISTORY.slice(25)]);
            assert.deepEqual([room.question(row) === node, room.feed.querySelectorAll('.chat-quiz-card').length, room.below(node)], [true, 1, landed]);
            assert.equal(room.doc.activeElement, node.querySelector('.chat-quiz-question'));
        });
    }

    test('a question taller than the reading area keeps its head under the header, before and after history', async (t) => {
        const room = openRoom(t, { size: 1200 });
        const node = await landEarly(room, mirror(25.5));
        assert.equal(room.below(node), LANDING);
        await room.history();
        assert.equal(room.below(node), LANDING);
    });

    test('what the owner types into the card meanwhile stays, with its focus', async (t) => {
        const room = openRoom(t);
        const node = await landEarly(room, mirror(0));
        const field = node.querySelector('.chat-quiz-comment');
        field.focus();
        field.value = 'After the release';
        await room.history();
        assert.deepEqual([room.below(node), field.value, room.doc.activeElement === field, node.contains(field)], [FIRST, 'After the release', true, true]);
    });

    // ---- whatever the reader chooses after the landing is the place: the message read stays where it is drawn
    const swipe = (room, target, by) => {
        room.happens('touchstart', target, { touches: [{ clientX: 100, clientY: 300 }] });
        room.happens('touchmove', target, { touches: [{ clientX: 100, clientY: 300 - by }] });
        room.scrolls(by);
        room.frame();
        room.happens('touchend', target, { touches: [] });
    };
    for (const [what, act] of [
        ['a wheel', (room) => { room.happens('wheel', room.message('chat:30'), { deltaY: -300 }); room.scrolls(-300); }],
        ['a wheel over the card', (room, node) => { room.happens('wheel', node, { deltaY: -40 }); room.scrolls(-40); }],
        ['a swipe that began on the card', (room, node) => swipe(room, node, -200)],
        ['a key', (room) => { room.happens('keydown', room.doc.activeElement, { key: 'PageUp' }); room.scrolls(-400); }],
        ['the scrollbar', (room) => {
            room.happens('pointerdown', room.feed, { pointerId: 1, pointerType: 'mouse', button: 0 });
            room.scrolls(-500); room.frame();
            room.happens('pointerup', room.feed, { pointerId: 1, pointerType: 'mouse', button: 0 });
        }],
        ['a scroll no gesture announced', (room) => room.scrolls(-300)],
        ['a press on a message', (room) => {
            for (const type of ['pointerdown', 'pointerup']) room.happens(type, room.message('chat:30'), { pointerId: 1, pointerType: 'mouse', button: 0 });
        }],
    ]) {
        test(`${what} after the landing keeps the message then read, whatever history brings`, async (t) => {
            const room = openRoom(t);
            const node = await landEarly(room, mirror(0));
            act(room, node);
            await room.settle();
            assert.deepEqual(room.writes, [], 'nothing moves the feed under the reader');
            const read = room.line();
            await room.history();
            assert.deepEqual(room.line(), read);
        });
    }

    test('↓ after the landing leads to the newest message', async (t) => {
        const room = openRoom(t);
        const node = await landEarly(room, mirror(0));
        pressLatest();
        await room.history();
        assert.deepEqual([room.feed.scrollTop, room.below(node) < 0], [room.end(), true]);
    });

    test('of several questions the last one chosen from the list is the place', async (t) => {
        const room = openRoom(t);
        const first = mirror(0, 'one'), second = mirror(25.5, 'two');
        await landEarly(room, first, second);
        const node = await room.goTo(second, first);
        const landed = room.below(node);
        await room.history();
        assert.deepEqual([room.below(node), room.doc.activeElement], [landed, node.querySelector('.chat-quiz-question')]);
    });

    // ---- a hold inside the card: what is pressed stays under the pointer
    for (const [what, down, up, init] of [
        ['a mouse button', 'pointerdown', 'pointerup', { pointerId: 1, pointerType: 'mouse', button: 0 }],
        ['a finger', 'touchstart', 'touchend', { touches: [{ clientX: 100, clientY: 300 }] }],
    ]) {
        test(`${what} held on an answer keeps the card where it is drawn while history lands, and after`, async (t) => {
            const room = openRoom(t);
            const node = await landEarly(room, mirror(25.5));
            const option = node.querySelector('.chat-quiz-option'), drawn = room.below(node);
            assert.ok(drawn > LANDING, 'the feed’s end keeps the card below its landing');
            room.happens(down, option, init);
            room.resize(-120);
            assert.equal(room.below(node), drawn, 'a smaller window cannot move the answer under a press');
            await room.history();
            assert.equal(room.below(node), drawn);
            room.happens(up, option, { ...init, touches: [] });
            await room.settle();
            assert.equal(room.below(node), drawn);
        });
    }

    test('a box the reader scrolls inside the card stays where it is drawn', async (t) => {
        const room = openRoom(t);
        const node = await landEarly(room, mirror(25.5)), words = node.querySelector('.chat-quiz-question'), drawn = room.below(node);
        room.bound(words);
        room.happens('wheel', words, { deltaY: 30 });
        await room.settle();
        await room.history();
        assert.equal(room.below(node), drawn);
    });

    // ---- the landing outlives what is no choice of the reader's
    test('a window resized before history lands keeps the landing', async (t) => {
        const room = openRoom(t);
        const node = await landEarly(room, mirror(0));
        room.resize(-120);
        await room.settle();
        await room.history();
        assert.deepEqual([room.below(node), room.feed.scrollTop], [FIRST, 0]);
    });

    test('a focus elsewhere that moves nothing keeps the landing', async (t) => {
        const room = openRoom(t);
        const node = await landEarly(room, mirror(0));
        room.happens('focusin', room.message('chat:30'));
        await room.settle();
        await room.history();
        assert.deepEqual([room.below(node), room.feed.scrollTop], [FIRST, 0]);
    });

    for (const [by, size, expected] of [
        [-120, 260, 180], // The bottom now rests at the composer (440).
        [-10, 260, 280], // The whole card still fits where the short preview left it.
        [-260, 260, HEADER + LANDING], // Only the heading fits now.
        [-120, 1200, HEADER + LANDING],
    ]) {
        test(`resize by ${by} before history keeps the ${size}px question or its heading visible`, async (t) => {
            const room = openRoom(t, { size });
            const node = await landEarly(room, mirror(25.5));
            assert.equal(node.getBoundingClientRect().top, size === 260 ? 280 : HEADER + LANDING);
            room.resize(by);
            await room.settle();
            const resized = node.getBoundingClientRect().top;
            await room.history();
            assert.deepEqual([resized, node.getBoundingClientRect().top], [expected, expected]);
        });
    }

    const drawn = (node) => node.getBoundingClientRect();
    for (const when of ['before the jump', 'after the jump']) {
        test(`a question at the end still clears the composer on resize when history arrived ${when}`, async t => {
            const room = openRoom(t), row = mirror(25.5);
            const history = () => room.history(HISTORY.slice(0, 25));
            await room.opened();
            if (when === 'before the jump') await history();
            const node = await room.goTo(row);
            if (when === 'after the jump') await history();
            assert.deepEqual([drawn(node).top, room.feed.scrollTop], [280, room.end()]);
            room.resize(-120);
            await room.settle();
            assert.equal(drawn(node).bottom, COMPOSER - 120);
            room.happens('wheel', node, { deltaY: -60 });
            room.scrolls(-60);
            await room.settle();
            const read = room.line();
            room.resize(-20);
            await room.settle();
            assert.deepEqual(room.line(), read, 'the wheel takes over even while the question retains focus');
        });
    }

    // ---- a field the reader went to: the smaller window leaves room for it
    const focus = (room, control) => {
        assert.ok(control && !control.disabled, 'only an enabled control can take focus');
        const from = room.doc.activeElement;
        if (from) room.happens('focusout', from, { relatedTarget: control });
        control.focus();
        room.happens('focusin', control, { relatedTarget: from });
    };
    const goesTo = (room, control) => {
        for (const type of ['pointerdown', 'pointerup']) room.happens(type, control, { pointerId: 1, pointerType: 'mouse', button: 0 });
        focus(room, control);
    };
    const tabTo = (room, control) => {
        room.happens('keydown', room.doc.activeElement, { key: 'Tab' });
        focus(room, control);
    };
    const typeAnswer = (room, node) => {
        const field = node.querySelector('.chat-quiz-comment'), send = node.querySelector('.chat-quiz-send');
        goesTo(room, field);
        assert.equal(send.disabled, true);
        field.value = 'Typeset';
        for (const fn of field.listeners.get('input')) fn({ target: field });
        assert.equal(send.disabled, false);
        return { field, send };
    };

    test('Reviews pressed while an unloaded question is read keeps the place and focus', async t => {
        const room = openRoom(t), row = own(0), detail = held();
        await room.opened();
        await room.history([...HISTORY, { ...workLine, ts: minute(41) }, { ...review, ts: minute(42) }]);
        room.answers(row, detail.promise);
        const landing = room.instance.revealQuestion(row.task_id, row.quiz_id, { focus: 'question', atHead: true });
        await room.settle();
        const door = room.feed.querySelector('[data-live-review-summary]');
        assert.ok(!room.question(row) && !door.hidden && drawn(door).top >= HEADER && drawn(door).bottom <= COMPOSER);
        goesTo(room, door);
        door.click();
        await room.settle();
        assert.equal(door.getAttribute('aria-expanded'), 'true');
        const at = drawn(door).top;
        detail.release(detailOf(row, 1));
        const landed = await landing;
        await room.settle();
        assert.deepEqual([landed, room.doc.activeElement === door, drawn(door).top], [false, true, at]);
    });

    for (const [to, size, axis, by, part] of [
        ['composer', 1200, 'height', 386], ['composer', 1200, 'width', 540, '.chat-quiz-question'],
        ['composer', 480, 'width', -96], // an ordinary message crosses the edge
        ['question Send', 480, 'width', 0], // the jump still holds the question's head
    ]) {
        test(`Tab from the answer to the ${to} keeps the passage in a ${axis} change (${size}px card)`, async t => {
            const room = openRoom(t, { size });
            const node = await landEarly(room, mirror(25.5));
            room.scrolls(by);
            await room.settle();
            const { field, send } = typeAnswer(room, node);
            const next = to === 'composer' ? room.doc.byId.get('chat-input') : send;
            tabTo(room, next);
            await room.settle();
            // Parts of a tall row wrap independently: measure the words in view, not the top well above them.
            const passage = part ? node.querySelector(part) : node;
            const read = drawn(passage).top, before = drawn(field).top, message = by < 0 && room.line();
            if (passage !== node) assert.ok(read <= HEADER && drawn(passage).bottom > HEADER);
            if (axis === 'width') room.rewrap();
            else room.resize(-260);
            await room.settle();
            assert.deepEqual([drawn(passage).top, room.doc.activeElement === next], [read, true]);
            if (message) assert.deepEqual(room.line(), message);
            if (axis === 'width') assert.ok(drawn(field).top > before, 'the inactive field moves down with the wrapping question');
        });
    }

    for (const [order, size] of [['before', 480], ['after', 480], ['before', 1200]]) {
        test(`Tab to Send ${order} the keyboard opens keeps the answer in reach across resizes and history (${size}px card)`, async t => {
            const room = openRoom(t, { size });
            const node = await landEarly(room, mirror(25.5));
            if (size === 1200) {
                room.happens('wheel', node, { deltaY: 386 });
                room.scrolls(386);
                await room.settle();
            }
            const { field, send } = typeAnswer(room, node);
            assert.ok(drawn(field).top >= HEADER && drawn(send).bottom <= COMPOSER);
            if (order === 'before') tabTo(room, send);
            room.resize(-260);
            await room.settle();
            const bottom = [drawn(send).bottom];
            if (order === 'after') tabTo(room, send);
            room.resize(-40);
            await room.settle();
            bottom.push(drawn(send).bottom);
            await room.history();
            bottom.push(drawn(send).bottom);
            assert.deepEqual(bottom, [300, 260, 260]);
            assert.ok(room.doc.activeElement === send && drawn(field).top >= HEADER && field.value === 'Typeset');
            room.resize(-140);
            await room.settle();
            assert.equal(drawn(send).bottom, 120, 'only the focused control fits');
        });
    }

    test('a scroll away from the focused Send takes over even after the keyboard opens', async t => {
        const room = openRoom(t, { size: 480 });
        await room.opened();
        await room.history(HISTORY.slice(0, 25));
        const node = await room.goTo(mirror(25.5)), { send } = typeAnswer(room, node);
        room.resize(-260);
        await room.settle();
        assert.equal(drawn(send).bottom, COMPOSER - 260);
        tabTo(room, send);
        for (const extra of [10, 20]) {
            room.resize(10);
            await room.settle();
            assert.ok(room.doc.activeElement === send && drawn(send).bottom <= COMPOSER - 260 + extra);
        }
        room.happens('wheel', node, { deltaY: -60 });
        room.scrolls(-60);
        await room.settle();
        const read = drawn(node).top;
        room.resize(-40);
        await room.settle();
        assert.deepEqual([room.doc.activeElement === send, drawn(node).top], [true, read]);
    });

    test('a growing answer keeps Send above the composer while the form fits', async t => {
        const room = openRoom(t, { size: 1200 });
        const node = await landEarly(room, mirror(25.5)), field = node.querySelector('.chat-quiz-comment');
        const send = node.querySelector('.chat-quiz-send'), form = field.closest('.chat-quiz-comment-box');
        room.scrolls(386);
        await room.settle();
        goesTo(room, field);
        // Use the height written by the question's own sizing after each line break. Only the field grows.
        const rect = field.getBoundingClientRect.bind(field);
        const height = () => parseFloat(field.style.getPropertyValue('--chat-input-height')) || 40;
        t.mock.method(field, 'getBoundingClientRect', () => box(rect().top, height()));
        t.mock.method(form, 'getBoundingClientRect', () => box(rect().top, height() + 40));
        t.mock.method(send, 'getBoundingClientRect', () => box(rect().top + height(), 40));
        field.clientWidth = 360;
        room.resize(-51);
        await room.settle();
        const bottom = COMPOSER - 51, start = drawn(field).top;
        assert.equal(bottom - drawn(send).bottom, 23);
        for (let n = 0; n <= 3; n++) {
            field.value = 'Line' + '\nLine'.repeat(n);
            field.scrollHeight = 40 + 16 * Math.max(0, n - 1);
            for (const fn of field.listeners.get('input')) fn({ target: field });
            await room.settle();
            assert.equal(drawn(send).bottom, Math.min(bottom, start + field.scrollHeight + 40));
        }
        assert.deepEqual([drawn(field).top, send.disabled, room.doc.activeElement === field], [start - 9, false, true]);
    });

    for (const [what, at, act] of [
        ['a keyboard', 0, (room) => room.resize(-260)],
        ['a keyboard', 25.5, (room) => room.resize(-260)],
        ['a keyboard after the engine’s own reveal, not yet heard,', 25.5, (room, field) => { room.scrolls(drawn(field).bottom - 300); room.resize(-260); }],
    ]) {
        test(`${what} leaves the comment scrolled to and typed in above the composer, question at ${at}, before and after history`, async (t) => {
            const room = openRoom(t, { size: 1200 });
            const node = await landEarly(room, mirror(at));
            room.scrolls(386);  // no landing holds the head any more
            await room.settle();
            const { field, send } = typeAnswer(room, node);
            await room.settle();
            assert.deepEqual([drawn(field).top, drawn(field).bottom, room.writes], [406, 446, []], 'nothing moves while it shows');
            act(room, field);
            await room.settle();
            assert.deepEqual([drawn(field).top, drawn(field).bottom, drawn(send).bottom], [220, 260, 300]);
            await room.history();
            assert.deepEqual([drawn(field).top, room.doc.activeElement === field, field.value], [220, true, 'Typeset']);
            room.resize(260);
            room.resize(-300);
            await room.settle();
            assert.deepEqual([drawn(field).top, drawn(send).bottom], [180, 260], 'and as well once history stands');
            room.resize(-140);
            await room.settle();
            assert.deepEqual([drawn(field).top, drawn(field).bottom], [80, 120], 'only the field fits');
        });
    }

    for (const [what, size, by] of [
        ['scrolled out of view', 1200, -300],
        ['scrolled on from, still in view', 1200, -60],
        ['taller than the reading area, its caret anywhere', 15600, 0],
    ]) {
        test(`a focused comment ${what}, leads the reader nowhere in a smaller window, nor as history lands`, async (t) => {
            const room = openRoom(t, { size });
            const node = await landEarly(room, mirror(25.5)), field = node.querySelector('.chat-quiz-comment');
            room.scrolls(drawn(field).top - 406);
            await room.settle();
            goesTo(room, field);
            if (by) { room.happens('wheel', node, { deltaY: by }); room.scrolls(by); }
            await room.settle();
            const read = drawn(node).top;
            room.resize(-260);
            await room.settle();
            const resized = drawn(node).top;
            await room.history();
            assert.deepEqual([resized, drawn(node).top, room.doc.activeElement === field], [read, read, true]);
        });
    }

    for (const [size, by, typed, sent] of [
        [260, -120, 180, 180],  // the whole card, its Send with it, still fits over the keyboard
        [480, -260, -20, HEADER],  // the answer and Send, and the whole card again once the keyboard leaves
    ]) {
        test(`the ${size}px question gone to stays for history though its comment, then its Send, was chosen over a keyboard`, async (t) => {
            const room = openRoom(t, { size });
            const node = await landEarly(room, mirror(25.5)), { field, send } = typeAnswer(room, node);
            room.resize(by);
            await room.settle();
            assert.deepEqual([drawn(node).top, drawn(field).bottom <= COMPOSER + by, drawn(send).bottom <= COMPOSER + by], [typed, true, true]);
            goesTo(room, send);
            room.resize(-by);
            await room.settle();
            await room.history();
            assert.equal(drawn(node).top, sent);
        });
    }

    test('a reply between the engine’s reveal of a lower control and its scroll leaves that control where it is', async (t) => {
        const room = openRoom(t, { size: 1200 });
        const node = await landEarly(room, mirror(25.5));
        room.scrolls(386);
        await room.settle();
        const { send } = typeAnswer(room, node);
        room.scrolls(-386);
        await room.settle();
        goesTo(room, send);
        room.scrolls(drawn(send).bottom - COMPOSER);
        room.emit({ role: 'assistant', content: 'One more thing', ts: minute(60) });
        await room.settle();
        const revealed = drawn(send).bottom;
        await room.history();
        assert.deepEqual([revealed, drawn(send).bottom], [COMPOSER, COMPOSER]);
    });

    test('a refused first read keeps the landing for the read that follows', async (t) => {
        t.mock.method(console, 'error', () => {});
        const room = openRoom(t);
        const node = await landEarly(room, mirror(0));
        await room.refused();
        assert.equal(room.hydrated(), false);
        void room.instance.refreshHistory({ revision: 2 });
        await room.history();
        assert.deepEqual([room.below(node), room.feed.scrollTop], [FIRST, 0]);
    });

    test('once history stands, a reply below a question at the feed’s end leaves it where it is', async (t) => {
        const room = openRoom(t);
        const node = await landEarly(room, mirror(50));
        await room.history();
        const drawn = room.below(node);
        room.emit({ role: 'assistant', content: 'One more thing', ts: minute(60) });
        await room.settle();
        assert.deepEqual([room.below(node), room.end() > room.feed.scrollTop], [drawn, true]);
        pressLatest();
        await room.settle();
        room.resize(-120);
        await room.settle();
        assert.equal(room.feed.scrollTop, room.end(), '↓ now owns the end even with the question still focused');
    });

    test('a stopped work’s row, which the same pill leads to, stays in view once history lands', async (t) => {
        const room = openRoom(t);
        await room.opened();
        room.instance.hydrateStateSnapshot({ current_questions: [], current_questions_complete: true, main_attention_complete: true,
            main_attention: [{ task_id: 'work', activity_id: 'work', project_id: 'p1', project_name: 'Storage', task_name: 'Back up',
                phase: 'budget_paused', pause_cause: 'budget', attention_reason: 'budget', can_resume: true, model_waits: {} }] });
        room.find('chat-question-nav').click();
        await room.settle();
        const node = room.find('owner-action'), drawn = room.below(node);
        assert.deepEqual([room.hydrated(), node.contains(room.doc.activeElement)], [false, true]);
        await room.history();
        assert.deepEqual([room.below(node), room.feed.scrollTop], [drawn, room.end()]);
    });

    test('a Project’s own question, brought to the middle over its saved text, stays there once history lands', async (t) => {
        const room = openRoom(t, { chatId: 2 });
        const row = mirror(25.5);
        ElementStub.prototype.scrollIntoView = function () { room.feed.scrollTop += (this.getBoundingClientRect().top + this.getBoundingClientRect().bottom - VIEW) / 2; };
        t.after(() => { delete ElementStub.prototype.scrollIntoView; });
        room.answers(row);
        await room.opened();
        assert.equal(await room.instance.revealQuestion(row.task_id, row.quiz_id, { focus: 'question' }), true);
        await room.settle();
        const node = room.question(row), drawn = room.below(node);
        assert.deepEqual([room.hydrated(), room.preview()], [false, true]);
        await room.history();
        assert.deepEqual([room.preview(), room.question(row) === node, room.below(node)], [false, true, drawn]);
    });
});
