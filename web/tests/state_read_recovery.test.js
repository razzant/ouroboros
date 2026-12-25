// One stuck /api/state read must not own the page's state (#2343): the bounded read, the sequencer's
// retirement and the page's real readers under a request or body that never settles. Time is virtual;
// STATE_READ_LIFETIME_MS is an engineering tolerance, not a target. The transport below ignores
// cancellation, the worst case: the read must settle by itself.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { STATE_READ_LIFETIME_MS as LIFETIME, readState } from '../modules/api_client.js';
import { createStateSnapshotSequencer, readStateSnapshot } from '../modules/state_snapshots.js';
import { createChatInstance } from '../modules/chat.js';
import { initEvolution } from '../modules/evolution.js';
import { roomSocket } from '../modules/room_retire.js';
import { WS } from '../modules/ws.js';
import { installDom, PREVIEW_SCOPE, restoreDom } from './chat_dom_fixture.js';
import { installDomDouble } from './dom_double.js';
import { clock, flush, observe } from './state_read_fixture.js';

/** Scripted /api/state reads, the last entry repeating: {hang: 'fetch'|'body'} waits for `release` and ignores
 * its signal; {status}, {reject}, {malformed} and {body} answer at once. Other URLs answer `other(url)`. */
function transport(script, other = () => ({})) {
    const calls = [];
    const queue = [...script];
    const answer = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => body });
    async function fetchImpl(url, init = {}) {
        url = String(url);
        if (!url.startsWith('/api/state')) return answer(200, other(url));
        const entry = queue.length > 1 ? queue.shift() : queue[0];
        const call = { url, signal: init.signal, bodyReads: 0, release: () => {} };
        calls.push(call);
        if (entry.hang === 'fetch') return new Promise((resolve) => { call.release = (body, status = 200) => resolve(answer(status, body)); });
        if (entry.hang === 'body') {
            const body = new Promise((resolve) => { call.release = resolve; });
            return { ok: true, status: 200, json: () => body };
        }
        if (entry.reject) throw new TypeError('Failed to fetch');
        if (entry.malformed) return { ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <'); } };
        const status = entry.status ?? 200;
        return { ok: status < 300, status, json: async () => { call.bodyReads += 1; return entry.body ?? {}; } };
    }
    return { fetch: fetchImpl, calls };
}

function withFetch(t, fetchImpl) {
    const prior = globalThis.fetch;
    globalThis.fetch = fetchImpl;
    t.after(() => { globalThis.fetch = prior; });
}

const FRESH = { accounting: { available: true }, spent_usd: 1.25, marker: 'fresh' };
const FIRST = { accounting: { available: true }, spent_usd: 0.5, marker: 'first' };

// ---------------------------------------------------------------- the bounded read (api_client.readState)

for (const hang of ['fetch', 'body']) {
    test(`a ${hang} that never settles ends the read as expired at its lifetime and cancels its transport`, async (t) => {
        const advance = clock(t);
        const tr = transport([{ hang }]);
        withFetch(t, tr.fetch);
        const read = observe(readState());
        await advance(LIFETIME - 1000);
        assert.equal(read.settled, false, 'inside its lifetime the read still waits');
        await advance(1000);
        assert.deepEqual([read.error?.name, read.error?.reason], ['StateReadEnded', 'expired']);
        assert.equal(tr.calls[0].signal.aborted, true);
    });
}

test('a body that does not parse is an answer without state; a refusal is not read; a transport error stays itself', async (t) => {
    const tr = transport([{ malformed: true }, { status: 503 }, { reject: true }]);
    withFetch(t, tr.fetch);
    const malformed = await readState();
    assert.deepEqual([malformed.response.ok, malformed.state], [true, undefined]);
    const refused = await readState();
    assert.deepEqual([refused.response.status, refused.state, tr.calls[1].bodyReads], [503, undefined, 0]);
    await assert.rejects(readState(), (error) => error instanceof TypeError);
});

test('the caller\'s signal ends the read at once although the transport ignores it; an aborted one sends nothing', async (t) => {
    const tr = transport([{ hang: 'fetch' }]);
    withFetch(t, tr.fetch);
    const controller = new AbortController();
    const read = observe(readState('/api/state', { signal: controller.signal }));
    await flush();
    controller.abort();
    await flush();
    assert.equal(read.error?.reason, 'aborted');
    assert.equal(tr.calls[0].signal.aborted, true);
    await assert.rejects(readState('/api/state', { signal: controller.signal }), { reason: 'aborted' });
    assert.equal(tr.calls.length, 1, 'an already aborted signal sends nothing');
});

test('a settled read leaves neither its lifetime timer nor its abort listener behind', async (t) => {
    const timers = new Set();
    const { setTimeout: realSet, clearTimeout: realClear } = globalThis;
    globalThis.setTimeout = (fn, ms) => { const id = realSet(fn, ms); timers.add(id); return id; };
    globalThis.clearTimeout = (id) => { timers.delete(id); realClear(id); };
    t.after(() => { globalThis.setTimeout = realSet; globalThis.clearTimeout = realClear; });
    withFetch(t, transport([{ body: FRESH }, { status: 500 }, { reject: true }]).fetch);
    const { signal } = new AbortController();
    const listeners = new Set();
    const [add, remove] = [signal.addEventListener.bind(signal), signal.removeEventListener.bind(signal)];
    signal.addEventListener = (type, fn, options) => { listeners.add(fn); add(type, fn, options); };
    signal.removeEventListener = (type, fn) => { listeners.delete(fn); remove(type, fn); };
    assert.equal((await readState('/api/state', { signal })).state.marker, 'fresh');
    assert.equal((await readState('/api/state', { signal })).response.status, 500);
    await assert.rejects(readState('/api/state', { signal }));
    assert.deepEqual([timers.size, listeners.size], [0, 0]);
});

// ---------------------------------------------------------------- the sequencer and the shared reader

function page() {
    const applied = [];
    const unavailable = [];
    const snapshots = createStateSnapshotSequencer((data) => applied.push(data?.marker), undefined,
        (requestedAt, generation) => unavailable.push(generation));
    const read = async (force = false) => {
        const request = await snapshots.gate(force);
        if (request) await readStateSnapshot(snapshots, request);
    };
    return { snapshots, applied, unavailable, read };
}

test('retire detaches a hung read: its reader and the readers joined to it settle, and nothing is painted unavailable', async (t) => {
    const tr = transport([{ hang: 'fetch' }]);
    withFetch(t, tr.fetch);
    const p = page();
    const initiating = observe(p.read(false));
    await flush();
    const joined = observe(p.read(false));
    const forced = observe(p.read(true));
    await flush();
    assert.equal(tr.calls.length, 1, 'a tick and a forced caller wait behind the read in flight');
    p.snapshots.retire();
    await flush();
    assert.deepEqual([initiating.settled, joined.settled, initiating.error, joined.error], [true, true, undefined, undefined]);
    assert.deepEqual(p.unavailable, [], 'retirement is not a failed read');
    assert.equal(tr.calls[0].signal.aborted, true, 'the retired read is cancelled');
    assert.equal(tr.calls.length, 2, 'the coalesced forced caller reads at once');
    // The retired transport answers late, while the newer read is in flight: it paints and frees nothing.
    tr.calls[0].release(FIRST);
    await flush();
    const tick = observe(p.read(false));
    await flush();
    assert.deepEqual(p.applied, []);
    assert.equal(tr.calls.length, 2, 'a tick still joins the newer read');
    assert.equal(forced.settled || tick.settled, false);
    tr.calls[1].release(FRESH);
    await flush();
    assert.deepEqual(p.applied, ['fresh']);
    assert.equal(forced.settled && tick.settled, true);
});

test('a read whose body never arrives fails once at its lifetime, releasing its waiters and one coalesced follow-up', async (t) => {
    const advance = clock(t);
    const tr = transport([{ hang: 'body' }, { body: FRESH }]);
    withFetch(t, tr.fetch);
    const p = page();
    const initiating = observe(p.read(false));
    await flush();
    const joined = observe(p.read(false));
    const forced = [observe(p.read(true)), observe(p.read(true))];
    await advance(LIFETIME - 1000);
    assert.deepEqual([p.unavailable.length, initiating.settled, joined.settled], [0, false, false]);
    await advance(1000);
    assert.equal(p.unavailable.length, 1, 'the expired read is a failed read');
    assert.equal(initiating.settled && joined.settled, true);
    assert.equal(tr.calls.length, 2, 'both forced callers share one follow-up');
    assert.deepEqual(p.applied, ['fresh']);
    assert.equal(forced.every((box) => box.settled), true);
    await advance(2 * LIFETIME);
    assert.deepEqual([p.unavailable.length, tr.calls.length], [1, 2], 'no timer of a settled read fires later');
});

test('an ordinary forced read queues a follow-up even before the current transport starts', async (t) => {
    const tr = transport([{ hang: 'fetch' }, { body: FRESH }]);
    withFetch(t, tr.fetch);
    const p = page();
    const first = p.read();
    const later = p.read(true);  // e.g. a child frame after admission, before its transport starts
    await flush();
    assert.equal(tr.calls.length, 1);
    tr.calls[0].release(FIRST);
    await Promise.all([first, later]);
    assert.deepEqual(p.applied, ['first', 'fresh'], 'a normal force cannot take the earlier request’s observation stamp');
    assert.equal(tr.calls.length, 2);
});

for (const moved of [false, true]) {
    test(`a promoted follow-up ${moved ? 'cannot cover' : 'covers'} a socket-open read ${moved ? 'across a newer order' : 'before dispatch'}`, async (t) => {
        const tr = transport([{ hang: 'fetch' }, { body: FIRST }, { body: FRESH }]);
        withFetch(t, tr.fetch);
        const p = page();
        const offline = p.read();
        await flush();
        const queued = p.read(true);
        p.snapshots.retire();  // promotes queued synchronously, before its transport starts
        if (moved) p.snapshots.begin();  // projectsNav.noteChange takes a newer order after a confirmed pin
        const [, , wire] = await Promise.all([offline, queued, p.snapshots.readForOpen(() => true), p.read()]);
        assert.equal(wire.response.ok, true, 'version got the same current response');
        assert.equal(tr.calls[0].signal.aborted, true);
        assert.equal(tr.calls.length, moved ? 3 : 2);
        assert.deepEqual(p.applied, moved ? ['first', 'fresh'] : ['first']);
        assert.deepEqual(p.unavailable, []);
    });
}

for (const queued of [false, true]) {
    test(`extra open waiters share the ${queued ? 'queued' : 'same-turn'} read's wire outcome`, async (t) => {
        const tr = transport([{ hang: 'fetch' }]);
        withFetch(t, tr.fetch);
        const p = page();
        if (queued) {
            void p.read();
            await flush();
        }
        const waiters = [observe(p.snapshots.readForOpen()), observe(p.snapshots.readForOpen())];
        await flush();
        assert.equal(tr.calls.length, 1);
        assert.ok(waiters.every(({ settled }) => !settled));
        if (queued) {
            tr.calls[0].release(FIRST);
            await flush();
            assert.equal(tr.calls.length, 2);
            assert.ok(waiters.every(({ settled }) => !settled), 'both wait for the follow-up, not the old answer');
        }
        tr.calls.at(-1).release({ ...FRESH, sha: 'wire' });
        await flush();
        assert.deepEqual(waiters.map(({ value }) => value?.state?.sha), ['wire', 'wire']);
        assert.deepEqual(p.applied, queued ? ['first', 'fresh'] : ['fresh']);
    });
}

test('all joined open waiters settle without wire facts when the read is retired', async (t) => {
    const tr = transport([{ hang: 'fetch' }]);
    withFetch(t, tr.fetch);
    const p = page();
    const waiters = [observe(p.snapshots.readForOpen()), observe(p.snapshots.readForOpen())];
    await flush();
    p.snapshots.retire();
    await flush();
    assert.deepEqual(waiters.map(({ value }) => value), [null, null]);
    assert.equal(tr.calls.length, 1);
    assert.equal(tr.calls[0].signal.aborted, true);
    assert.deepEqual(p.unavailable, []);
});

// ---------------------------------------------------------------- the page's real readers

const APP_SOURCE = readFileSync(new URL('../app.js', import.meta.url), 'utf8');
const BOOT = 'refreshProjectsNav(false);\nws.connect();';
// The page's own state poll while a room is on screen (app.js owns it; no room keeps a timer).
const POLL = APP_SOURCE.match(/\nsetInterval\(function pollShownRoomState\(\) \{[^\n]*\}, 3000\);\n/g);

/** app.js cannot load in Node: its refreshProjectsNav runs from the current source text, so a change there is tested. */
function appRefreshProjectsNav(stateSnapshots) {
    const start = APP_SOURCE.indexOf('\nasync function refreshProjectsNav(');
    assert.notEqual(start, -1, 'app.js defines refreshProjectsNav at top level');
    const text = APP_SOURCE.slice(start + 1, APP_SOURCE.indexOf('\n}\n', start) + 2);
    return new Function('stateSnapshots', 'readStateSnapshot', `${text}\nreturn refreshProjectsNav;`)(stateSnapshots, readStateSnapshot);
}

function mountRoom(t, tr, chatId = 1, roomView = null) {
    const env = installDom(tr.fetch, { windowEvents: true });
    const handlers = new Map();
    const socket = roomView || {
        connects: 0,
        connect() { this.connects += 1; },
        on(type, fn) { (handlers.get(type) || handlers.set(type, new Set()).get(type)).add(fn); return () => handlers.get(type)?.delete(fn); },
        emit(type, msg) { for (const fn of handlers.get(type) || []) fn(msg); },
        isConnected: () => true,
        send: () => ({ status: 'sent', clientMessageId: 'cm-1' }),
    };
    const unavailable = [];
    let chat = null;
    const stateSnapshots = createStateSnapshotSequencer((data, at, _generation, _carried, dispatchOrder) =>
        chat?.hydrateStateSnapshot(data, at, dispatchOrder), undefined,
        (at, _generation, order) => { unavailable.push(at); chat?.hydrateStateSnapshot(null, at, order); });
    const state = { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 };
    chat = createChatInstance({ ws: socket, state, updateUnreadBadge() {}, stateSnapshots, chatId, idPrefix: 'chat',
        mountEl: env.mount, asPanel: chatId !== 1, projectId: chatId === 1 ? '' : `project-${chatId}` });
    t.after(() => { chat.destroy(); restoreDom(env.prior); });  // hooks run in order: the instance first
    return { socket, stateSnapshots, state, unavailable, chat };
}

const chatHistory = (url) => (url.startsWith('/api/chat/history') ? { messages: [], window: { complete: true } } : { active_direct_turns: [] });
const assistantText = () => (globalThis.document.byId.get('chat-messages')?.children || [])
    .filter((node) => node.classList?.contains('chat-bubble') && node.classList.contains('assistant'))
    .map((node) => node.innerHTML).join('\n');

/** Test the actual registration in app.js alongside chat.js and ws.js. Other shell hooks are irrelevant to census. */
function attachAppState(t, ws, stateSnapshots) {
    const source = APP_SOURCE.match(/^ws\.on\('open',[^]*?^ws\.on\('close',[^]*?^}\);/m)?.[0];
    assert.ok(source, 'the page registers its open and close listeners');
    new Function('ws', 'stateSnapshots', 'refreshProjectsNav', 'markProjectActivityUnknown', 'projectsNav',
        'pendingBootRead', 'refreshDictionary', 'loadVersion', `let activitySocketDisconnected; ${source}`)(
        ws, stateSnapshots, appRefreshProjectsNav(stateSnapshots), () => {}, { refresh() {} },
        () => Promise.resolve(), () => {}, () => {});
}

function socketFixture(t) {
    const advance = clock(t);
    const prior = globalThis.WebSocket;
    class Wire {
        static CONNECTING = 0;
        static OPEN = 1;
        static CLOSING = 2;
        readyState = 0;
        sent = [];
        send(frame) { this.sent.push(JSON.parse(frame)); }
        close() {
            if (this.delayClose) { this.readyState = Wire.CLOSING; return; }
            this.readyState = 3;
            this.onclose();
        }
    }
    globalThis.WebSocket = Wire;
    const ws = new WS('ws://fixture');
    const open = () => { ws.connect(); ws.ws.readyState = Wire.OPEN; ws.ws.onopen(); };
    t.after(() => { t.mock.timers.reset(); globalThis.WebSocket = prior; });
    return { ws, open, advance };
}

test('the real room header, app open listener and WS share one post-retire wire read in both orders', async (t) => {
    const { ws, open } = socketFixture(t);
    const tr = transport([
        { body: { ...FIRST, task_bindings_revision: 'boot+map', task_bindings: { t1: { project_id: 'alpha' } } } },
        { body: { ...FRESH, sha: 'current', task_bindings_revision: 'boot+map', task_bindings_unchanged: true } },
        { hang: 'fetch' },  // an offline poll in flight when the socket returns
        { hang: 'fetch' },  // census the reopened socket owns
    ], chatHistory);
    const view = roomSocket(ws);
    const main = mountRoom(t, tr, 1, view);
    const header = t.mock.method(main.chat, 'hydrateStateSnapshot');
    const gate = t.mock.method(main.stateSnapshots, 'gate');
    await flush();
    attachAppState(t, ws, main.stateSnapshots);  // before it is reattached, the room receives 'open' first
    open();
    await flush();
    assert.deepEqual(tr.calls.map((call) => call.url), ['/api/state', '/api/state?bindings_since=boot%2Bmap']);
    assert.equal(ws._lastSha, 'current');
    assert.equal(header.mock.calls.at(-1).arguments[0].spent_usd, 1.25);
    assert.deepEqual(main.stateSnapshots.latest().task_bindings, { t1: { project_id: 'alpha' } });

    ws.ws.close();
    view.pause(); view.resume();  // disconnected: only reattach, no synthetic open or history reset
    const offline = observe(appRefreshProjectsNav(main.stateSnapshots)(false));
    await flush();
    const promoted = observe(appRefreshProjectsNav(main.stateSnapshots)(true));
    open();  // now app's retire/offer runs before the room listener
    await flush();
    assert.equal(tr.calls.length, 4, 'only one post-open read after the hung offline poll');
    assert.equal(offline.settled && tr.calls[2].signal.aborted, true);
    assert.equal(tr.calls[3].url, '/api/state?bindings_since=boot%2Bmap');
    tr.calls[3].release({ ...FIRST, sha: 'current' });
    await flush();
    assert.equal(promoted.settled, true, 'version and reattached room joined the promoted owner, not a second read');
    assert.equal(main.stateSnapshots.latest()?.marker, 'first');
    assert.equal(header.mock.calls.at(-1).arguments[0].spent_usd, 0.5);
    assert.equal(gate.mock.calls.filter((call) => call.arguments[0] === true).length, 3,
        'the mounted room asked on both opens, besides the ordinary force that was promoted');
    assert.equal(tr.calls.length, 4);
});

test('failed first handshakes never cost the page its state read; a close after an open does', async (t) => {
    const { ws, open, advance } = socketFixture(t);
    const tr = transport([{ hang: 'fetch' }]);
    withFetch(t, tr.fetch);
    const p = page();
    attachAppState(t, ws, p.snapshots);
    void p.read(false);  // the boot read, slower than every refused attempt
    await flush();
    ws.connect();
    for (let attempt = 0; attempt < 3; attempt += 1) {
        ws.ws.close();
        await advance(10_000);
    }
    assert.equal(tr.calls[0].signal.aborted, false);
    tr.calls[0].release(FIRST);
    await flush();
    assert.deepEqual(p.applied, ['first'], 'Projects and the budget are there although no socket ever opened');
    open();
    await flush();
    const opened = tr.calls.at(-1);
    ws.ws.close();
    await flush();
    assert.equal(opened.signal.aborted, true, 'a body of the ended connection is not published');
});

for (const [name, reattach, between] of [
    ['room first', false, 'none'], ['app first', true, 'none'],
    ['an intervening look', true, 'look'], ['a look after recovery', true, 'later-look'],
    ['a newer live answer', true, 'answer'],
    ['a wait update before the census', true, 'wait-then-census'],
    ['a wait update before the exact detail', true, 'wait-then-detail'],
    ['a detail refused after the recovery GET', true, 'failed-detail'],
    ['a newer omission followed by a refused detail, despite a repeated omission', true, 'newer-failure'],
    ['an older open detail after a newer gap', true, 'older-positive'],
    ['a recorded detail answer after newer open evidence', true, 'older-answer'],
]) {
    test(`a named mounted question and the first reconnect census at one millisecond: ${name}`, async (t) => {
        const { ws, open, advance } = socketFixture(t);
        const pointer = { type: 'chat', role: 'assistant', system_type: 'project_question_pointer', chat_id: 1,
            task_id: 'project-task', quiz_id: 'q1', project_id: 'alpha', project_chat_id: 7,
            project_name: 'Alpha', question: 'Take it?', options: ['Yes', 'No'], quiz_state: 'open', wait_for_answer: true };
        const recovering = ['failed-detail', 'newer-failure', 'older-positive', 'older-answer'].includes(between);
        const tr = transport([{ body: FIRST }, { body: { sha: 'same' } },
            ...(recovering ? [{ status: 503 }] : []), { hang: 'fetch' }],
        url => ({ ...chatHistory(url), profile_scope: PREVIEW_SCOPE }));
        const wire = tr.fetch, answers = [];
        let detailReads = 0, completeDetail;
        tr.fetch = (url, init) => {
            if (String(url).startsWith('/api/tasks/project-task')) {
                detailReads += 1;
                return new Promise(resolve => { completeDetail = data => resolve(data ? { ok: true, json: async () => data }
                    : { ok: false, status: 503 }); });
            }
            if (url === '/api/decisions' && init?.method === 'POST') {
                answers.push(JSON.parse(init.body));
                return Promise.resolve({ ok: true, json: async () => ({ ok: true, state: 'answered', answered_index: 0 }) });
            }
            return wire(url, init);
        };
        const view = roomSocket(ws);
        const main = mountRoom(t, tr, 1, view);
        await flush();
        attachAppState(t, ws, main.stateSnapshots);
        const frame = (body) => ws.ws.onmessage({ data: JSON.stringify(body) });
        const connected = () => { open(); frame({ type: 'connection_profile', profile_scope: PREVIEW_SCOPE }); };
        connected();
        await flush();
        const at = Date.now();
        frame(pointer);
        const root = document.getElementById('chat-messages');
        const card = root.querySelector('.project-question-card');
        const option = () => card.querySelector('.chat-quiz-option');
        assert.ok(card && option() && !option().disabled, 'the connected copy is already mounted');
        ws.ws.close();
        assert.equal(card.dataset.authorityStale, '1');
        if (reattach) { view.hold(); view.release(); }  // hiding and showing re-registers the room after app.js
        connected();
        await flush();
        assert.equal(tr.calls.length, 3, 'one shared GET on this reopen');
        frame(pointer);  // a repeated pointer starts the exact detail read but cannot restore the form on its own
        await flush();
        assert.equal(detailReads, 1, 'the detail read is in flight');
        assert.equal(card.dataset.state, 'unknown');
        if (between === 'look') window.dispatchEvent(new Event('focus'));
        if (between === 'answer') frame({ type: 'quiz_state', task_id: pointer.task_id, quiz_id: pointer.quiz_id,
            chat_id: 1, state: 'answered', answered_index: 1 });
        if (between.startsWith('wait-then-')) frame({ type: 'quiz_state', task_id: pointer.task_id, quiz_id: pointer.quiz_id,
            chat_id: 1, state: 'open', wait_for_answer: false });
        if (recovering) {
            await advance(2000);
            assert.equal(tr.calls.length, 4, 'the independent recovery GET started after the exact read');
        }
        const block = (state) => ({ task_id: pointer.task_id, owner_quiz: { q1: { ...pointer, state,
            ...(state === 'answered' && { answered_index: 1 }) } },
        question_rooms: { q1: { state: 'known', chat_id: pointer.project_chat_id, project_id: pointer.project_id } } });
        if (between === 'wait-then-detail') completeDetail(block('open'));
        else tr.calls.at(-1).release({ sha: 'same', current_questions: [pointer], current_questions_complete: true });
        await flush();
        assert.equal(Date.now(), at + (recovering ? 2000 : 0));
        assert.equal(root.querySelector('.project-question-card'), card);
        const waitUpdate = between.startsWith('wait-then-');
        const recovered = recovering || between === 'none' || between === 'later-look' || waitUpdate;
        assert.equal(card.dataset.state, recovered ? 'open' : between === 'look' ? 'unknown' : 'answered');
        if (recovered) assert.notEqual(card.dataset.authorityStale, '1');
        if (waitUpdate) assert.equal(card.querySelector('.chat-quiz-status-text').textContent, 'Unanswered · task continued');
        if (between === 'answer') assert.ok(card.querySelectorAll('.chat-quiz-option')[1].classList.contains('chosen'));
        if (between === 'later-look') window.dispatchEvent(new Event('focus'));
        if (['newer-failure', 'older-positive'].includes(between)) {
            if (between === 'newer-failure') { completeDetail(); await flush(); }
            await advance(10, 10);
            const later = appRefreshProjectsNav(main.stateSnapshots)(true);
            await advance(10, 10);
            tr.calls.at(-1).release({ current_questions: [], current_questions_complete: between === 'newer-failure',
                ...(between === 'older-positive' && { current_questions_gaps: [{ reason: 'question_index_unavailable' }] }) });
            await later;
            await flush();
            if (between === 'newer-failure') {
                const repeat = appRefreshProjectsNav(main.stateSnapshots)(true);
                await advance(10, 10);
                tr.calls.at(-1).release({ current_questions: [], current_questions_complete: true });
                await repeat;
            }
        }
        if (recovering) {
            completeDetail(between === 'older-positive' ? block('open') : between === 'older-answer' ? block('answered') : undefined);
            await flush();
        }
        const beforePress = [card.dataset.state, option().disabled];
        option().click();
        await flush();
        const sent = ['none', 'failed-detail'].includes(between) || waitUpdate;
        assert.deepEqual(answers.map(({ decision_id, option_index }) => [decision_id, option_index]),
            sent ? [['quiz:project-task:q1', 0]] : [], 'only proof in the current look can submit without a detail that answers');
        if (between === 'failed-detail') assert.deepEqual([beforePress, detailReads], [['open', false], 1], 'the stale refusal withdrew neither controls nor proof');
        if (between === 'newer-failure') assert.deepEqual([beforePress, detailReads], [['unknown', true], 2]);
        if (between === 'older-positive') assert.deepEqual([beforePress, detailReads], [['unknown', true], 1]);
        if (between === 'older-answer') {
            assert.deepEqual(beforePress, ['answered', true]);
            assert.ok(card.querySelectorAll('.chat-quiz-option')[1].classList.contains('chosen'));
        }
        // chat.js already asks for a state refresh on each quiz_state frame. If the original GET
        // is still in flight (wait-then-detail), that refresh cannot start yet.
        if (between !== 'answer') assert.equal(tr.calls.length, between === 'newer-failure' ? 6 : between === 'older-positive' ? 5
            : recovering || between === 'wait-then-census' ? 4 : 3, 'only the existing state reads ran');
    });
}

for (const changedLook of ['none', 'during-read', 'after-mount', 'reconnect']) {
    test(`the waiting pill opens a terminal Project question and checks actual answer dispatch: ${changedLook}`, async (t) => {
        const { ws, open } = socketFixture(t);
        const css = globalThis.CSS;
        globalThis.CSS = { escape: String };  // all fixture ids consist of selector-safe characters
        t.after(() => { globalThis.CSS = css; });
        const question = { task_id: 'project-task', quiz_id: 'q1', project_id: 'alpha', project_chat_id: 7,
            project_name: 'Alpha', ts: '2023-11-13T00:00:00Z', question: 'Take it?', options: ['Yes', 'No'],
            quiz_state: 'expired_terminal' };
        const tr = transport([{ body: FIRST }, { body: { sha: 'same' } }, { hang: 'fetch' }],
            (url) => ({ ...chatHistory(url), profile_scope: PREVIEW_SCOPE }));
        const wire = tr.fetch, answers = [];
        let unavailableDetails = 0;
        tr.fetch = (url, init) => {
            if (String(url).startsWith('/api/tasks/project-task')) {
                unavailableDetails += 1;
                return Promise.resolve({ ok: false, status: 503 });
            }
            if (url === '/api/decisions' && init?.method === 'POST') {
                answers.push(JSON.parse(init.body));
                return Promise.resolve({ ok: true, json: async () => ({ ok: true, state: 'answered', answered_index: 0 }) });
            }
            return wire(url, init);
        };
        const view = roomSocket(ws);
        const main = mountRoom(t, tr, 1, view);
        await flush();
        attachAppState(t, ws, main.stateSnapshots);
        const connect = () => {
            open();
            ws.ws.onmessage({ data: JSON.stringify({ type: 'connection_profile', profile_scope: PREVIEW_SCOPE }) });
        };
        connect();
        await flush();
        const at = Date.now();
        ws.ws.close();
        view.pause(); view.resume();  // app admits the shared read before Main's reopening look
        connect();
        await flush();
        assert.equal(tr.calls.length, 3, 'one GET for this socket open');
        if (changedLook === 'during-read') window.dispatchEvent(new Event('focus'));
        tr.calls[2].release({ sha: 'same', current_questions: [question], current_questions_complete: true });
        await flush();
        const card = () => main.chat.page.querySelector('.project-question-card');
        assert.equal(card(), null, 'the saved history never mounted this question');
        if (changedLook === 'reconnect') {
            ws.ws.close();
            connect();  // no answer from this socket's census yet
            await flush();
            assert.equal(tr.calls.length, 4);
        }
        const pill = main.chat.page.querySelector('.chat-question-nav');
        assert.equal(pill.hidden, false);
        pill.click();  // actual navigator, not a call to buildQuestionPointer or syncCurrentQuestions
        await flush();
        const option = card()?.querySelector('.chat-quiz-option');
        assert.ok(option, 'the pill mounted the complete form');
        assert.equal(answers.length, 0, 'landing was not an answer');
        if (changedLook === 'after-mount') window.dispatchEvent(new Event('focus'));
        if (changedLook !== 'reconnect') assert.equal(option.disabled, false);
        option.click(); option.click();
        await flush();
        assert.equal(Date.now(), at, 'look and transport ordering are tested within one wall-clock millisecond');
        assert.ok(unavailableDetails > 0, 'the exact question detail was unavailable');
        assert.deepEqual(answers.map(({ decision_id, option_index }) => [decision_id, option_index]),
            changedLook === 'none' ? [['quiz:project-task:q1', 0]] : [], 'only the current look’s census can replace the detail check');
        if (changedLook === 'none') assert.equal(unavailableDetails, 1, 'landing looked for a row address; answering did not recheck');
    });
}

for (const scenario of ['fresh history', 'look during history', 'look after history', 'unreadable question',
    'incomplete form', 'live supersession', 'failed revalidation', 'socket closes', 'foreign history', 'named activity', 'activity without proof']) {
    test(`Main answer after a reconnect at one millisecond: ${scenario}`, async (t) => {
        const { ws, open } = socketFixture(t);
        const css = globalThis.CSS;
        globalThis.CSS = { escape: String };
        t.after(() => { globalThis.CSS = css; });
        const pointer = { role: 'system', system_type: 'project_question_pointer', chat_id: 1,
            task_id: 'project-task', quiz_id: 'q1', project_id: 'alpha', project_chat_id: 7, project_name: 'Alpha',
            ts: '2023-11-13T00:00:00Z', row_address: 'row:7@2023-11-13T00:00:00Z#111111111111',
            question: 'Take it?', options: ['Yes', 'No'], quiz_state: 'expired_terminal' };
        const activity = ['named activity', 'activity without proof'].includes(scenario);
        if (activity) Object.assign(pointer, { quiz_state: 'open', owner_wait_state: 'waiting' });
        if (scenario === 'incomplete form') delete pointer.options;
        if (scenario === 'unreadable question') Object.assign(pointer, { quiz_state: 'unknown', source_status: 'unavailable' });
        const tr = transport([{ body: FIRST }, { body: { sha: 'same' } }, { hang: 'fetch' }], chatHistory);
        const wire = tr.fetch, answers = [];
        let reconnect = false, releaseHistory, historyAt, unavailableDetails = 0;
        const historyJson = (row, scope = PREVIEW_SCOPE) => ({ ok: true, json: async () => ({
            ...chatHistory('/api/chat/history'), profile_scope: scope, messages: row ? [row] : [],
        }) });
        tr.fetch = (url, init) => {
            if (String(url).startsWith('/api/chat/history')) {
                if (!reconnect || activity) return Promise.resolve(historyJson());
                historyAt = Date.now();
                return new Promise(resolve => { releaseHistory = () => resolve(historyJson(pointer,
                    scenario === 'foreign history' ? 'fedcba9876543210' : PREVIEW_SCOPE)); });
            }
            if (String(url).startsWith('/api/tasks/project-task')) {
                unavailableDetails += 1;
                return Promise.resolve({ ok: false, status: 503 });
            }
            if (url === '/api/decisions' && init?.method === 'POST') {
                answers.push(JSON.parse(init.body));
                return Promise.resolve({ ok: true, json: async () => ({ ok: true, state: 'answered', answered_index: 0 }) });
            }
            return wire(url, init);
        };
        const view = roomSocket(ws);
        const main = mountRoom(t, tr, 1, view);
        await flush();
        attachAppState(t, ws, main.stateSnapshots);
        const frame = body => ws.ws.onmessage({ data: JSON.stringify(body) });
        const connect = () => { open(); frame({ type: 'connection_profile', profile_scope: PREVIEW_SCOPE }); };
        connect();
        await flush();
        ws.ws.close();
        view.pause(); view.resume(); // app's open listener runs first
        reconnect = true;
        const at = Date.now(), card = () => main.chat.page.querySelector('.project-question-card');
        connect();
        await flush();
        assert.equal(tr.calls.length, 3, 'one shared reconnect census');
        if (!activity) assert.equal(historyAt, at, 'the history GET started alongside the reconnect look');
        tr.calls[2].release({ sha: 'same', current_questions_complete: scenario !== 'activity without proof',
            current_questions: scenario === 'activity without proof' ? [] : [pointer], ...(activity && {
                active_chat_activities: [{ activity_id: pointer.task_id, chat_id: 1, required_question: pointer }],
            }) });
        await flush();
        if (!activity) assert.equal(card(), null, 'the earlier census cannot vouch for a form it did not mount');
        if (scenario === 'look during history') window.dispatchEvent(new Event('focus'));
        if (scenario === 'live supersession') frame({ type: 'quiz_state', chat_id: 1,
            task_id: pointer.task_id, quiz_id: pointer.quiz_id, state: 'superseded' });
        if (scenario === 'socket closes') ws.ws.close();
        releaseHistory?.();
        await flush();
        if (scenario === 'failed revalidation') {
            assert.equal(card()?.dataset.state, 'expired_terminal', 'history first offered the form');
            const refresh = appRefreshProjectsNav(main.stateSnapshots)(true);
            await flush();
            assert.equal(tr.calls.length, 4);
            tr.calls[3].release({ sha: 'same', current_questions: [], current_questions_complete: true });
            await refresh;
            await flush();
            assert.equal(unavailableDetails, 1, 'the newly omitted form was revalidated');
            assert.equal(card()?.dataset.state, 'unknown');
        }
        assert.equal(answers.length, 0, 'reading never submits');
        if (scenario === 'look after history') window.dispatchEvent(new Event('focus'));
        if (scenario === 'foreign history') assert.ok(!card(), 'another profile never mounts the form');
        else if (scenario !== 'socket closes') assert.ok(card(), 'the real chat mounted a question copy');
        const button = card()?.querySelector('.chat-quiz-option');
        if (scenario === 'live supersession') assert.equal(card()?.dataset.state, 'superseded', 'history cannot reopen a replaced form');
        if (scenario === 'socket closes' && button) assert.ok(button.disabled, 'a copy drawn after close stays withheld');
        button?.click(); button?.click();
        await flush();
        const sent = ['fresh history', 'named activity'].includes(scenario);
        assert.equal(Date.now(), at);
        assert.deepEqual(answers.map(({ decision_id, option_index }) => [decision_id, option_index]),
            sent ? [['quiz:project-task:q1', 0]] : [], 'only a current, usable form can dispatch one POST');
        if (sent) assert.equal(unavailableDetails, 0, 'the exact-question endpoint is down; no extra GET gates this press');
        if (scenario.startsWith('look ')) assert.equal(unavailableDetails, 1, 'the press required its own read, which got a 503');
    });
}

for (const scenario of ['history arrives first', 'gap arrives first', 'newer live pointer', 'activity from recovery', 'state read refused']) {
    test(`a later question-index gap observes source order: ${scenario}`, async (t) => {
        const { ws, open, advance } = socketFixture(t);
        const css = globalThis.CSS;
        globalThis.CSS = { escape: String };
        t.after(() => { globalThis.CSS = css; });
        const activity = scenario === 'activity from recovery';
        const live = scenario === 'newer live pointer';
        const pointer = { type: 'chat', role: 'system', system_type: 'project_question_pointer', chat_id: 1,
            task_id: 'project-task', quiz_id: 'q1', project_id: 'alpha', project_chat_id: 7, project_name: 'Alpha',
            ts: '2023-11-13T00:00:00Z', row_address: 'row:7@2023-11-13T00:00:00Z#111111111111',
            question: 'Take it?', options: ['Yes', 'No'], quiz_state: 'open', owner_wait_state: 'waiting' };
        const tr = transport([{ body: FIRST }, { body: { sha: 'same' } },
            ...(activity ? [{ status: 503 }] : []), { hang: 'fetch' }], chatHistory);
        const wire = tr.fetch, answers = [];
        const history = (messages = []) => ({ ok: true, json: async () => ({
            ...chatHistory('/api/chat/history'), profile_scope: PREVIEW_SCOPE, messages,
        }) });
        let reconnect = false, releaseHistory, historyAt, details = 0;
        tr.fetch = (url, init) => {
            if (String(url).startsWith('/api/chat/history')) {
                if (!reconnect || activity) return Promise.resolve(history());
                historyAt = Date.now();
                return new Promise(resolve => { releaseHistory = () => resolve(history([pointer])); });
            }
            if (String(url).startsWith('/api/tasks/project-task')) {
                details += 1;
                return Promise.resolve({ ok: false, status: 503 });
            }
            if (url === '/api/decisions' && init?.method === 'POST') {
                answers.push(JSON.parse(init.body));
                return Promise.resolve({ ok: true, json: async () => ({ ok: true, state: 'answered', answered_index: 0 }) });
            }
            return wire(url, init);
        };
        const main = mountRoom(t, tr, 1, roomSocket(ws));
        attachAppState(t, ws, main.stateSnapshots);
        await flush();
        // The subscription's state read is the real page reader, with project navigation inactive in this fixture.
        const listener = APP_SOURCE.match(/^ws\.on\('projects_changed',[^]*?^\}\);/m)?.[0];
        assert.ok(listener);
        new Function('ws', 'state', 'navState', 'projectNavigationGeneration', 'refreshProjectsNav', 'projectsNav', listener)(
            ws, main.state, {}, 0, appRefreshProjectsNav(main.stateSnapshots), { refresh() {} });
        const frame = body => ws.ws.onmessage({ data: JSON.stringify(body) });
        const connect = () => { open(); frame({ type: 'connection_profile', profile_scope: PREVIEW_SCOPE }); };
        connect(); await flush();
        ws.ws.close();
        reconnect = true;
        const at = Date.now();
        connect(); await flush();
        assert.equal(tr.calls.length, 3, 'one shared GET on the reopen');
        if (activity) await advance(2000);
        else {
            assert.equal(historyAt, at, 'history started in the reconnect look’s millisecond');
            tr.calls[2].release({ sha: 'same', current_questions: [pointer], current_questions_complete: true });
            await advance(10, 10);
            frame({ type: 'projects_changed', chat_id: pointer.project_chat_id });
            await advance(10, 10);
            if (['history arrives first', 'state read refused'].includes(scenario)) releaseHistory();
            if (live) frame(pointer);
        }
        await advance(10, 10);
        assert.equal(tr.calls.length, 4, 'one later source read');
        tr.calls[3].release({ sha: 'same', current_questions: [], current_questions_complete: false,
            current_questions_gaps: [{ reason: 'question_index_unavailable' }], ...(activity && {
                active_chat_activities: [{ activity_id: pointer.task_id, chat_id: 1, required_question: pointer }],
            }) }, scenario === 'state read refused' ? 503 : 200);
        await flush();
        if (scenario === 'gap arrives first' || live) { await advance(10, 10); releaseHistory(); await flush(); }
        const card = main.chat.page.querySelector('.project-question-card');
        const button = card?.querySelector('.chat-quiz-option');
        assert.ok(button, 'Main keeps the displayed question');
        const beforePress = [card.dataset.state, button.disabled];
        button.click(); button.click();
        await flush();
        assert.deepEqual(answers.map(({ decision_id, option_index }) => [decision_id, option_index]),
            live ? [['quiz:project-task:q1', 0]] : [], 'a known gap withholds an older form or its own activity, not a newer live ask');
        assert.deepEqual(beforePress, live ? ['open', false] : ['unknown', true]);
        if (live) assert.equal(details, 0, 'the genuine current WS ask needs no detail');
    });
}

test('the shared version read retries a 503 while the page is hidden and then publishes the recovered census', async (t) => {
    const { ws, open, advance } = socketFixture(t);
    const tr = transport([{ status: 503 }, { body: { ...FRESH, sha: 'current' } }]);
    withFetch(t, tr.fetch);
    const env = installDomDouble(); t.after(env.restore);
    env.doc.hidden = true;
    const p = page();
    attachAppState(t, ws, p.snapshots);
    open();
    await flush();
    assert.equal(tr.calls.length, 1);
    assert.equal(p.unavailable.length, 1);
    assert.equal(ws._lastSha, null);
    await advance(2000);
    assert.equal(tr.calls.length, 2);
    assert.deepEqual(p.applied, ['fresh']);
    assert.equal(ws._lastSha, 'current');
    assert.equal(ws._postOpenRetryTimer, null);
});

test('a hung page poll cannot delay the socket retry; its late body cannot replace the recovered census', async (t) => {
    const { ws, open, advance } = socketFixture(t);
    const tr = transport([{ status: 503 }, { hang: 'fetch' },
        { body: { ...FRESH, sha: 'current', task_bindings_revision: 'kept', task_bindings_unchanged: true } }]);
    withFetch(t, tr.fetch);
    const env = installDomDouble(); t.after(env.restore);
    const p = page();
    const bindings = { t1: { project_id: 'alpha' } };
    p.snapshots.apply(p.snapshots.begin(), { marker: 'before-open', task_bindings_revision: 'kept', task_bindings: bindings });
    attachAppState(t, ws, p.snapshots);
    open();
    await advance(1000);
    const poll = observe(appRefreshProjectsNav(p.snapshots)(false));
    await advance(1000);
    assert.equal(tr.calls.length, 3, 'the version retry starts on its own clock');
    assert.equal(poll.settled, false);
    assert.equal(ws._lastSha, 'current');
    assert.deepEqual(p.applied, ['before-open', 'fresh']);
    assert.equal(tr.calls[2].url, '/api/state?bindings_since=kept');
    assert.deepEqual(p.snapshots.latest().task_bindings, bindings);
    tr.calls[1].release(FIRST);
    await flush();
    assert.equal(poll.settled, true);
    assert.deepEqual(p.applied, ['before-open', 'fresh'], 'the poll still settled but lost the census order');
});

for (const retrySucceeds of [true, false]) {
    test(`page and forced reads do not wait for a slow ${retrySucceeds ? 'successful' : 'unavailable'} retry`, async (t) => {
        const { ws, open, advance } = socketFixture(t);
        const tr = transport([{ status: 503 }, { hang: retrySucceeds ? 'body' : 'fetch' },
            { body: FIRST }, { body: FRESH }]);
        withFetch(t, tr.fetch);
        const env = installDomDouble(); t.after(env.restore);
        const p = page();
        attachAppState(t, ws, p.snapshots);
        open();
        await advance(2000);
        assert.equal(tr.calls.length, 2);
        const poll = observe(appRefreshProjectsNav(p.snapshots)(false));
        await flush();
        const forced = observe(appRefreshProjectsNav(p.snapshots)(true));
        await flush();
        assert.equal(tr.calls.length, 4, 'the periodic poll and a forced page read both ran with the WS retry hanging');
        assert.ok(poll.settled && forced.settled);
        assert.deepEqual(p.applied, ['first', 'fresh']);
        if (retrySucceeds) {
            tr.calls[1].release({ marker: 'outdated', sha: 'current' });
            await flush();
            assert.equal(ws._lastSha, 'current', 'version still has an answer for this socket');
        } else {
            await advance(LIFETIME / 2);
            ws.ws.onmessage({ data: '{"type":"heartbeat"}' });  // the version read hung, the socket did not
            await advance(LIFETIME / 2);
            assert.equal(tr.calls[1].signal.aborted, true);
            assert.equal(ws._lastSha, null, 'the failed retry did not decide version');
        }
        assert.equal(p.snapshots.latest()?.marker, 'fresh');
        assert.equal(p.unavailable.length, 1, 'only the initial 503 was published as unavailability');
    });
}

test('a failed socket retry does not retire the still-pending older page poll', async (t) => {
    const { ws, open, advance } = socketFixture(t);
    const tr = transport([{ status: 503 }, { hang: 'fetch' }, { status: 503 }]);
    withFetch(t, tr.fetch);
    const env = installDomDouble(); t.after(env.restore);
    const p = page();
    attachAppState(t, ws, p.snapshots);
    open();
    await advance(1000);
    const poll = observe(appRefreshProjectsNav(p.snapshots)(false));
    await advance(1000);
    assert.equal(tr.calls.length, 3, 'the timed retry reached the transport and got its own 503');
    assert.equal(p.unavailable.length, 1, 'the newer 503 neither paints nor consumes a publication order');
    tr.calls[1].release(FRESH);
    await flush();
    assert.equal(poll.settled, true);
    assert.deepEqual(p.applied, ['fresh']);
    assert.equal(ws._lastSha, null);
});

for (const retry of [false, true]) {
    test(`watchdog closing before onclose discards the ${retry ? 'timed retry' : 'shared initial read'} census`, async (t) => {
        const { ws, open, advance } = socketFixture(t);
        const tr = transport([...(retry ? [{ status: 503 }] : []), { hang: 'fetch' }, { body: FRESH }]);
        withFetch(t, tr.fetch);
        const env = installDomDouble(); t.after(env.restore);
        const p = page();
        attachAppState(t, ws, p.snapshots);
        open();
        const socket = ws.ws;
        socket.delayClose = true;
        await advance(50_000);
        const call = tr.calls.at(-1);
        assert.equal(tr.calls.length, retry ? 2 : 1);
        assert.equal(socket.readyState, WebSocket.CLOSING);
        assert.equal(ws.ws, socket, 'the watchdog closed it but onclose has not run');
        assert.equal(call.signal.aborted, false);
        call.release({ sha: 'ended-socket', marker: 'ended' });
        await flush();
        assert.deepEqual(p.applied, [], 'no consumer saw that socket’s late body');
        assert.equal(ws._lastSha, null, 'version never adopted that socket’s answer');
        const poll = observe(p.read(false));
        await flush();
        assert.ok(poll.settled && !poll.error, 'the shared gate was released without a close event');
        assert.deepEqual(p.applied, ['fresh'], 'an ordinary poll still reads');
        assert.equal(p.unavailable.length, retry ? 1 : 0, 'discard is not unavailability');
        socket.onclose();
    });
}

for (const inFlight of [false, true]) {
    test(`close ${inFlight ? 'cancels the independent retry' : 'clears the armed retry timer'} without starting a new read`, async (t) => {
        const { ws, open, advance } = socketFixture(t);
        const tr = transport([{ status: 503 }, { hang: 'fetch' }]);
        withFetch(t, tr.fetch);
        const env = installDomDouble(); t.after(env.restore);
        const p = page();
        attachAppState(t, ws, p.snapshots);
        open();
        await advance(1000);
        void appRefreshProjectsNav(p.snapshots)(false);
        if (inFlight) await advance(1000);
        else await flush();
        const readsBeforeClose = tr.calls.length;
        ws.ws.close();
        await advance(2000);
        assert.equal(tr.calls.length, readsBeforeClose, 'retire cannot promote any version retry after close');
        assert.equal(readsBeforeClose, inFlight ? 3 : 2);
        assert.ok(tr.calls.slice(1).every(({ signal }) => signal.aborted));
        tr.calls.slice(1).forEach((call) => call.release({ ...FRESH, sha: 'ended-socket' }));
        await flush();
        assert.deepEqual(p.applied, []);
        assert.equal(ws._lastSha, null);
    });
}

test('opening flushes pending messages and Panic takes its own door while the shared state read hangs', async (t) => {
    const { ws, open } = socketFixture(t);
    const tr = transport([{ hang: 'fetch' }]);
    withFetch(t, tr.fetch);
    const env = installDomDouble(); t.after(env.restore);
    const previous = globalThis.pywebview;
    t.after(() => { globalThis.pywebview = previous; });
    let stops = 0;
    globalThis.pywebview = { api: { panic_stop: async () => { stops += 1; return { status: 'stopping', persisted: true }; } } };
    const p = page();
    attachAppState(t, ws, p.snapshots);
    assert.equal(ws.send({ type: 'chat', content: 'queued before open' }).status, 'queued');
    open();
    assert.deepEqual(ws.ws.sent.map(({ content }) => content), ['queued before open']);
    assert.equal(ws.send({ type: 'command', cmd: '/panic' }).status, 'intercepted');
    await flush();
    assert.deepEqual([stops, tr.calls.length, ws.ws.sent.length, ws._pendingMessages.length], [1, 1, 1, 0]);
    assert.deepEqual(p.applied, [], 'the state read still has no answer');
});

test('WS decides from the raw shared answer even if applying it throws; malformed 200 is still an answer', async (t) => {
    const { ws, open } = socketFixture(t);
    const tr = transport([{ body: { sha: 'X' } }, { body: { sha: 'Y' } }, { malformed: true }]);
    withFetch(t, tr.fetch);
    const env = installDomDouble(); t.after(env.restore);
    const reload = t.mock.method(ws, '_refreshWindow', () => {});
    let failedPaint = 0;
    const snapshots = createStateSnapshotSequencer((data) => {
        data.sha = 'paint-only'; failedPaint += 1;
        throw new Error('paint failed');
    }, undefined, () => { throw new Error('unavailable paint failed'); });
    attachAppState(t, ws, snapshots);
    open();
    await flush();
    assert.equal(ws._lastSha, 'X');
    assert.equal(failedPaint, 1);
    ws.ws.close(); open();
    await flush();
    ws.ws.close(); open();
    await flush();
    assert.deepEqual(reload.mock.calls.map((call) => call.arguments[0]), ['sha-change', 'sha-unknown']);
    assert.equal(failedPaint, 2);
    assert.equal(tr.calls.length, 3);
    assert.equal(ws._postOpenRetryTimer, null);
});

test('retiring the offered read on the same socket leaves WS a bounded fallback, not a hung offer', async (t) => {
    const { ws, open } = socketFixture(t);
    const tr = transport([{ hang: 'fetch' }, { body: { sha: 'fallback' } }]);
    withFetch(t, tr.fetch);
    const env = installDomDouble(); t.after(env.restore);
    const p = page();
    attachAppState(t, ws, p.snapshots);
    let remembered;
    ws.on('open', (event) => { remembered = event; });
    open();
    await flush();
    assert.equal(tr.calls.length, 1);
    assert.deepEqual(remembered, { previouslyConnected: false }, 'replaying an open cannot re-offer its reader');
    p.snapshots.retire();
    await flush();
    assert.equal(tr.calls[0].signal.aborted, true);
    assert.equal(tr.calls.length, 2);
    assert.equal(ws._lastSha, 'fallback');
    assert.deepEqual(p.applied, [], 'independent version fallback does not apply a page census');
    assert.deepEqual(p.unavailable, []);
});

for (const [name, chatId, expected] of [
    ['Main', 1, ['legacy', 'telegram']], ['primary Project', 7, ['project', 'legacy']],
    ['additional Project', 23, ['project']], ['unrelated Project', 41, []],
]) {
    test(`failed state routes owner echoes in ${name}`, async (t) => {
        const room = mountRoom(t, transport([{ status: 503 }], chatHistory), chatId);
        await flush();
        assert.ok(room.unavailable.length > 0);
        assert.equal(room.state.projectChatIds.size, 0);
        const web = { type: 'chat', role: 'user', source: 'web', ingress_accepted: true, chat_id: 7,
            sender_session_id: 'another-tab', ts: '2026-10-29T00:00:00Z' };
        const project = { ...web, content: 'In the garden', kind: 'room_echo', also_rooms: [23], client_message_id: 'project' };
        room.socket.emit('chat', project);
        room.socket.emit('chat', project); // rejoin of the same row
        room.socket.emit('chat', { ...web, content: 'An older receipt', client_message_id: 'legacy' });
        room.socket.emit('chat', { type: 'chat', role: 'user', source: 'skill:telegram', chat_id: 197422551,
            ts: web.ts, content: 'From Telegram', client_message_id: 'telegram' });
        const bubbles = document.byId.get('chat-messages').children.filter(node => node.classList.contains('user'));
        assert.deepEqual(bubbles.map(node => node.dataset.clientMessageId), expected);
    });
}

for (const hang of ['fetch', 'body']) {
    test(`boot: the socket opens while Main's first read's ${hang} has not answered, and a stamped Project frame stays out of Main`, async (t) => {
        const advance = clock(t);
        const tr = transport([{ hang }, { body: FRESH }], chatHistory);
        const main = mountRoom(t, tr);
        assert.equal(APP_SOURCE.split(BOOT).length, 2, 'app.js boots with exactly these statements');
        assert.equal(POLL?.length, 1, 'app.js polls the state with exactly this statement');
        const refreshProjectsNav = appRefreshProjectsNav(main.stateSnapshots);
        new Function('refreshProjectsNav', 'ws', BOOT)(refreshProjectsNav, main.socket);
        assert.equal(main.socket.connects, 1, 'the socket waits for no state read');
        new Function('refreshProjectsNav', 'state', 'document', POLL[0])(refreshProjectsNav, main.state, globalThis.document);
        await advance(LIFETIME - 1000);
        assert.equal(tr.calls.length, 1, 'the boot read and the polls joined Main\'s read');
        assert.equal(main.state.projectChatIds.size, 0, 'nothing has taught the page its Projects yet');
        main.socket.emit('chat', { chat_id: 77, project_thread: true, role: 'assistant', system_type: 'proactive_message',
            content: 'Project-only words', markdown: false, ts: '2026-10-29T00:00:00Z' });
        main.socket.emit('chat', { chat_id: 1, role: 'assistant', system_type: 'proactive_message',
            content: 'Main words', markdown: false, ts: '2026-10-29T00:00:01Z' });
        assert.match(assistantText(), /Main words/);
        assert.doesNotMatch(assistantText(), /Project-only words/, 'the server stamp keeps an unlearned Project\'s frame out of Main');
        await advance(1000);
        assert.equal(main.unavailable.length, 1, 'the expired read is a failed read');
        await advance(3000);
        assert.equal(main.stateSnapshots.latest()?.marker, 'fresh', 'the page\'s poll then reads and applies a newer state');
    });
}

test('Main\'s socket-open read, queued behind a hung read, runs at once when app.js retires on open', async (t) => {
    const tr = transport([{ hang: 'fetch' }, { body: FRESH }], chatHistory);
    const main = mountRoom(t, tr);
    await flush();
    assert.equal(tr.calls.length, 1, 'mount issues Main\'s forced header read, which hangs');
    main.socket.emit('open', { previouslyConnected: true });  // the instance's own open handler: a forced read
    await flush();
    assert.equal(tr.calls.length, 1, 'it queues behind the read in flight');
    main.stateSnapshots.retire();  // app.js's open handler
    await flush();
    assert.equal(tr.calls.length, 2);
    assert.equal(main.stateSnapshots.latest()?.marker, 'fresh');
    assert.deepEqual(main.unavailable, [], 'retirement painted nothing unavailable');
});

test('visible Evolution joins a real socket open but its normal return still queues a fresh read', async (t) => {
    const { ws, open } = socketFixture(t);
    const tr = transport([{ hang: 'fetch' }, { hang: 'fetch' }, { body: FRESH }]);
    withFetch(t, tr.fetch);
    const env = installDomDouble();
    const docEvents = new EventTarget();
    env.doc.addEventListener = docEvents.addEventListener.bind(docEvents);
    env.doc.removeEventListener = docEvents.removeEventListener.bind(docEvents);
    const mount = env.doc.createElement('div');
    env.doc.body.append(mount);
    let evolution;
    const snapshots = createStateSnapshotSequencer((body) => evolution.hydrateStateSnapshot(body));
    attachAppState(t, ws, snapshots);
    evolution = initEvolution({ ws, mount, state: { activePage: 'dashboard', dashboardActiveSubtab: 'evolution' }, stateSnapshots: snapshots });
    t.after(() => { evolution.dispose(); env.restore(); });

    open();  // the real app listener registers before Evolution, whose read must join it
    await flush();
    assert.equal(tr.calls.length, 1);
    tr.calls[0].release({ sha: 'shared' });
    await flush();
    assert.equal(ws._lastSha, 'shared');
    assert.equal(tr.calls.length, 1, 'Evolution did not queue a second read on open');

    const read = appRefreshProjectsNav(snapshots)(false);
    docEvents.dispatchEvent(new Event('visibilitychange'));  // normal return after admission but before transport
    await flush();
    assert.equal(tr.calls.length, 2);
    tr.calls[1].release(FIRST);
    await read;
    await flush();
    assert.equal(tr.calls.length, 3, 'return without socket proof queues the ordinary follow-up');
    assert.equal(snapshots.latest()?.marker, 'fresh');
});

test('Evolution reads the request the sequencer names and recovers after a read whose body never arrives', async (t) => {
    const advance = clock(t);
    const runtime = { ...FRESH, runtime_mode: 'advanced', evolution_state: { status: 'disabled', enabled: false } };
    const noHistory = { versions: [], saved_at: '', refresh: { state: 'idle' }, install: {} };
    const tr = transport([{ hang: 'body' }, { body: runtime }], (url) => (url.includes('evolution-data') ? noHistory : {}));
    const env = installDomDouble();
    withFetch(t, tr.fetch);
    let evolution = null;
    const snapshots = createStateSnapshotSequencer((data) => evolution?.hydrateStateSnapshot(data), undefined,
        () => evolution?.hydrateStateSnapshot(null));
    snapshots.apply(snapshots.begin(), { task_bindings: { t1: { project_id: 'a' } }, task_bindings_revision: 'r1' });
    const ws = new WS('ws://unused');
    const mount = env.doc.createElement('div');
    env.doc.body.append(mount);
    evolution = initEvolution({ ws, mount, state: { activePage: 'dashboard', dashboardActiveSubtab: 'evolution' }, stateSnapshots: snapshots });
    t.after(() => { evolution.dispose(); env.restore(); });
    const note = () => env.doc.getElementById('evo-campaign-note').textContent;
    ws.emit('open');
    await flush();
    assert.equal(tr.calls[0].url, '/api/state?bindings_since=r1', 'its read asks what the sequencer asked');
    await advance(LIFETIME);
    assert.match(note(), /could not be read/);
    ws.emit('open');  // "It is read again when this tab opens."
    await flush();
    assert.equal(tr.calls.length, 2);
    assert.doesNotMatch(note(), /could not be read|Reading the runtime state/);
});
