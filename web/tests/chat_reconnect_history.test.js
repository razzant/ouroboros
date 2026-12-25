// Preference-independent history start, waiter wakeup on
// cancellation/supersession, no new reads on close, a hidden window that leaves
// the room live, and one fresh newest read on ordinary close/open with a usable cursor.
import './fixtures/call_modules.js';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { createChatInstance } from '../modules/chat.js';
import { createChatHistoryPager } from '../modules/chat_history.js';
import { messageRow } from '../modules/message_actions.js';
import { holdsHistory } from '../modules/chat_history_replay.js';
import { createCatchUp, createRoomRetirement, roomSocket } from '../modules/room_retire.js';
import { createStateSnapshotSequencer } from '../modules/state_snapshots.js';
import { ElementStub, PREVIEW_SCOPE, installDom, layOut, nextFrame, restoreDom, toastMessages, walkCard } from './chat_dom_fixture.js';
const { createCallCards } = await import('../../skills/live_conversation/ui/call_card.js');

const quiet = async (ticks = 12) => {
    for (let i = 0; i < ticks; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
};

const until = async (predicate, limit = 60) => {
    for (let i = 0; i < limit; i += 1) {
        if (predicate()) return;
        await new Promise((resolve) => setTimeout(resolve, 0));
    }
    throw new Error('condition did not settle');
};

const ts = (n) => new Date(Date.UTC(2026, 10, 26, 12, 0, n)).toISOString();

// Honor AbortSignal like native fetch().
function withSignal(promise, signal) {
    if (!signal) return promise;
    if (signal.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'));
    return new Promise((resolve, reject) => {
        const onAbort = () => reject(new DOMException('Aborted', 'AbortError'));
        signal.addEventListener('abort', onAbort, { once: true });
        Promise.resolve(promise).then(
            (val) => { signal.removeEventListener('abort', onAbort); resolve(val); },
            (err) => { signal.removeEventListener('abort', onAbort); reject(err); },
        );
    });
}

function makeReconnectRoom(t, { chatId = 2, hangPreferences = false, onPreferences = null, initialRows = null, hasMore = false, afterCursor = true,
    decide = null, detail = null, around = null, hidden = false, firstOpen = false, census = null, timelineText = false } = {}) {
    const rows = initialRows ? [...initialRows] : [{
        role: 'assistant', chat_id: chatId, text: 'initial 1', content: 'initial 1',
        ts: ts(1), history_id: 'chat:1', history_position: { source: 'chat', offset: 1 },
    }];
    const reads = [];
    const held = new Map();
    let prefRequests = 0;
    let cursorSeq = 1;
    let emitAfterCursor = afterCursor;
    let windowOverride = null;
    let failHistory = false;

    const historyResponse = (address, init = {}) => {
        const cursor = address.searchParams.get('cursor');
        const mode = cursor ? (cursor.startsWith('after:') ? 'after' : 'older') : 'newest';
        const failed = failHistory; failHistory = false;
        reads.push({
            mode,
            cursor,
            reason: address.searchParams.get('reason') || '',
            decision: address.searchParams.get('decision') || '',
            detail: address.searchParams.get('detail') || '',
        });
        // Model server snapshot time at request start, not response release.
        const seen = mode === 'after' ? Number(cursor.split(':')[1] || 0) : 0;
        const slice = mode === 'after' ? rows.slice(seen) : [...rows];
        const nextAfter = emitAfterCursor ? `after:${rows.length}` : null;
        const latest = [...slice].reverse().find((row) => row.role === 'assistant' && !row.is_progress);
        const win = windowOverride ? (typeof windowOverride === 'function' ? windowOverride(mode, slice) : windowOverride) : {
            complete: !hasMore && mode === 'newest',
            truncated_by: hasMore ? ['quota'] : mode === 'after' ? ['page'] : [],
            ...(latest ? { latest_message: { history_id: latest.history_id, out_of_order: false } } : {}),
        };
        const pageCursor = `page:${++cursorSeq}`;
        const deliver = () => failed ? { ok: false, status: 500, json: async () => ({}) } : ({
            ok: true, status: 200,
            json: async () => ({
                profile_scope: PREVIEW_SCOPE,
                messages: slice,
                progress: [],
                has_more: mode === 'newest' ? hasMore : false,
                page_cursor: pageCursor,
                next_cursor: mode === 'newest' && hasMore ? 'older:1' : null,
                after_cursor: nextAfter,
                window: win,
                coverage: null,
            }),
        });
        const waiter = held.get(mode) || held.get('all');
        if (waiter) {
            if (held.get(mode) === waiter) held.delete(mode);
            return withSignal(waiter.promise.then(deliver), init.signal);
        }
        return withSignal(Promise.resolve().then(deliver), init.signal);
    };

    const { prior, mount } = installDom(async (url, init = {}) => {
        const address = new URL(String(url), 'http://local');
        if (address.pathname === '/api/ui/preferences') {
            prefRequests += 1;
            if (hangPreferences) return new Promise(() => {});
            if (onPreferences) {
                const body = await onPreferences(prefRequests);
                return { ok: true, status: 200, json: async () => body };
            }
            return { ok: true, status: 200, json: async () => ({}) };
        }
        if (address.pathname === '/api/chat/history') return address.searchParams.has('around') && around
            ? around(address.searchParams) : historyResponse(address, init);
        if (address.pathname === '/api/decisions' && decide) return decide(JSON.parse(init.body));
        if (address.pathname.startsWith('/api/tasks/') && detail) return detail(decodeURIComponent(address.pathname.slice(11)), address.searchParams);
        if (address.pathname === '/api/state') {
            stateFetches += 1;
            return { ok: true, status: 200, json: async () => census?.() || { active_direct_turns: [] } };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    }, { timelineText });
    const priorSocket = globalThis.WebSocket;
    const priorQuery = ElementStub.prototype.querySelector;
    ElementStub.prototype.querySelector = function (selector) {
        if (String(selector).startsWith(':scope >')) {
            const parts = String(selector).slice(':scope >'.length).split('>').map((s) => s.trim()).filter(Boolean);
            let cur = this;
            for (const part of parts) {
                const cls = part.startsWith('.') ? part.slice(1).split(/[ :>\[]/)[0].split('.') : [];
                cur = (cur?.children || []).find((c) => cls.length && cls.every((n) => c.classList?.contains(n))) || null;
                if (!cur) return null;
            }
            return cur;
        }
        const direct = priorQuery.call(this, selector);
        if (direct) return direct;
        for (const child of this.children) { const found = child.querySelector(selector); if (found) return found; }
        return null;
    };
    globalThis.WebSocket = { OPEN: 1 };
    // The document's own listeners, so a test can hide and show the window (visibilitychange).
    const documentListeners = new Map();
    globalThis.document.addEventListener = (type, fn) => {
        if (!documentListeners.has(type)) documentListeners.set(type, new Set());
        documentListeners.get(type).add(fn);
    };
    globalThis.document.removeEventListener = (type, fn) => documentListeners.get(type)?.delete(fn);
    // And the window's (focus, blur), so a test can move focus to another app's window with this one still on screen.
    const windowListeners = new Map();
    globalThis.window.addEventListener = (type, fn) => {
        if (!windowListeners.has(type)) windowListeners.set(type, new Set());
        windowListeners.get(type).add(fn);
    };
    globalThis.window.removeEventListener = (type, fn) => windowListeners.get(type)?.delete(fn);
    let credits = 0, stateReads = 0, stateFetches = 0;

    let connected = !firstOpen, opened = connected, failedSetup = false, heard = true, seq = 0;
    const listeners = new Map();
    const rawWs = {
        ws: { readyState: connected ? 1 : 0 },
        on(type, fn) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
            return () => listeners.get(type).delete(fn);
        },
        emit(type, payload) { for (const fn of [...(listeners.get(type) || [])]) fn(payload); },
        isConnected: () => connected,
        previouslyConnected: () => opened,
        heardLately: () => heard,
        serverAnswersWhileDown: () => false,
        foreignProfile: () => false,
        servingProfileScope: () => PREVIEW_SCOPE,
        canShowSavedProfile: () => true,
        send: () => ({ status: connected ? 'sent' : 'queued', clientMessageId: `cm-${++seq}` }),
    };
    const ws = roomSocket(rawWs);
    // A window already hidden when the room mounts (no visibilitychange: the room is live, reading no state until shown).
    if (hidden) Object.assign(globalThis.document, { hidden: true, visibilityState: 'hidden' });
    const state = { activePage: 'chat', projectChatIds: new Set(chatId === 1 ? [] : [chatId]), unreadCount: 0 };
    const instance = createChatInstance({
        ws,
        state,
        updateUnreadBadge() {},
        stateSnapshots: census ? createStateSnapshotSequencer((body, at, _generation, _carried, order) =>
            instance.hydrateStateSnapshot(body, at, order)) : {
            begin: () => ({ generation: 1, requestedAt: Date.now() }),
            gate() { stateReads += 1; return Promise.resolve(this.begin()); },
            isCurrent: () => true,
            apply() {},
            fail() {},
            latest: () => ({ supervisor_ready: true }),
        },
        chatId,
        projectId: chatId === 1 ? '' : 'proj-r2',
        idPrefix: 'chat',
        mountEl: mount,
        asPanel: chatId !== 1,
        onReadingLatest: () => { credits += 1; },
    });
    t.after(() => {
        instance.destroy();
        ElementStub.prototype.querySelector = priorQuery;
        globalThis.WebSocket = priorSocket;
        restoreDom(prior);
    });
    const messages = globalThis.document.byId.get('chat-messages');
    const composer = globalThis.document.byId.get('chat-input-area');
    const box = (top, bottom) => ({ top, bottom, left: 0, right: 100, width: 100, height: bottom - top });
    messages.getBoundingClientRect = () => box(0, 20);
    composer.getBoundingClientRect = () => box(20, 60);
    const status = () => mount.querySelector('.status-badge')?.textContent || '';
    const send = (text) => {
        const input = globalThis.document.byId.get('chat-input');
        input.value = text;
        globalThis.document.byId.get('chat-send').listeners.get('click')[0]();
        return `cm-${seq}`;
    };
    const hold = (mode) => {
        let release;
        const promise = new Promise((resolve) => { release = resolve; });
        held.set(mode, { promise });
        return release;
    };
    return {
        instance, state, ws, rawWs, rows, reads, messages, mount, status, send, hold,
        holdHistory() {
            const release = hold('all');
            return () => { held.delete('all'); release(); };
        },
        prefRequests: () => prefRequests,
        credits: () => credits,
        stateReads: () => stateReads,
        stateFetches: () => stateFetches,
        setHidden(hidden) {
            globalThis.document.hidden = hidden;
            globalThis.document.visibilityState = hidden ? 'hidden' : 'visible';
            for (const fn of [...(documentListeners.get('visibilitychange') || [])]) fn({ type: 'visibilitychange' });
        },
        pointer(type, target) {
            for (const fn of documentListeners.get(type) || []) fn({ type, target, button: 0, pointerType: 'mouse', pointerId: 1 });
        },
        // WKWebView behind another window of the same desktop stays `visible`; only its focus goes (parent's native check).
        setFocused(focused) {
            globalThis.document.hasFocus = () => focused;
            const type = focused ? 'focus' : 'blur';
            for (const fn of [...(windowListeners.get(type) || [])]) fn({ type });
        },
        shown: () => messages.querySelectorAll('[data-history-id]').map((n) => n.dataset.historyId),
        pushAssistant(n, extra = {}) {
            rows.push({
                role: 'assistant', chat_id: chatId, text: `msg ${n}`, content: `msg ${n}`,
                ts: ts(n), history_id: `chat:${n}`, history_position: { source: 'chat', offset: n }, ...extra,
            });
        },
        pushUser(cmid, text, n, extra = {}) {
            rows.push({
                role: 'user', chat_id: chatId, text, content: text, client_message_id: cmid,
                ingress_accepted: true, ingress_dispatched: true,
                ts: ts(n), history_id: `chat:${n}`, history_position: { source: 'chat', offset: n }, ...extra,
            });
        },
        disconnect() { failedSetup ||= !opened; connected = false; rawWs.ws.readyState = 3; rawWs.emit('close'); },
        // The page's first open says that an attempt before it failed (ws.js `failedSetup`), and only then.
        firstConnect(extra = {}) {
            assert.equal(opened, false);
            connected = opened = true;
            rawWs.ws.readyState = 1;
            rawWs.emit('open', { previouslyConnected: false, ...(failedSetup ? { failedSetup } : {}), ...extra });
        },
        reconnect() { connected = true; opened = true; rawWs.ws.readyState = 1; rawWs.emit('open', { previouslyConnected: true }); },
        // The socket says open and brings nothing: silent past the core's beat (ws.js `heardLately`), or heard again.
        setHeard(next) { heard = next; },
        setAfterCursor(enabled) { emitAfterCursor = Boolean(enabled); },
        setWindow(next) { windowOverride = next; },
        failNextHistory() { failHistory = true; },
    };
}

test('a lane-only metric stamp waits for real card facts and qualifies a visible count once', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 1, timelineText: true });
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    const create = t.mock.method(globalThis.document, 'createElement');
    const metric = (task_id, fields) => r.rawWs.emit('log', { type: 'log', chat_id: 1, data: { type: 'task_metrics_event',
        task_id, task_attempt: 1, ts: ts(2), ...fields } });
    const lane = task_id => metric(task_id, { _is_direct_chat: true });
    const count = task_id => metric(task_id, { tool_calls: 3, tool_call_counts: { read_file: 3 } });
    const fold = id => walkCard(r.messages, id)?.querySelector('[data-live-timeline]')?.firstElementChild;
    const label = id => fold(id)?.querySelector('.chat-live-line-title')?.textContent || '';

    // A stored metric can qualify a later count before this task has any card content.
    r.pushAssistant(2, { role: 'system', type: 'task_metrics_event', task_id: 'early-lane',
        _is_direct_chat: true, task_attempt: 1, text: '', content: '' });
    await r.instance.refreshHistory({ revision: 2 });
    assert.ok(r.reads.length > 1, 'the history carrying the stamp was read');
    assert.equal(create.mock.calls.some(({ result }) => result?.classList.contains('chat-live-card')), false,
        'replaying the lane alone did not allocate even a detached card');
    count('early-lane');
    assert.match(label('early-lane'), /≥3 tool calls/, 'the first count adopts the previously heard direct lane');

    count('late-lane');
    assert.match(label('late-lane'), /(?<!≥)3 tool calls/);
    lane('late-lane');
    assert.match(label('late-lane'), /≥3 tool calls/, 'the same stamp qualifies an already visible count');
    const node = fold('late-lane');
    lane('late-lane');
    assert.equal(fold('late-lane'), node);
    assert.match(label('late-lane'), /≥3 tool calls/);
});

test('hung preferences never stall initial open, reconnect recovery, or read receipt', async (t) => {
    const r = makeReconnectRoom(t, { hangPreferences: true });
    await until(() => r.reads.length === 1);
    await quiet();
    assert.ok(r.prefRequests() >= 1, 'initial preferences request was issued and left hanging');
    assert.equal(r.instance.hasPaintedHistory(), true, 'initial history hydrated without waiting on preferences');
    assert.deepEqual(r.reads.map((e) => e.mode), ['newest']);
    assert.equal((await r.instance.refreshHistory({ revision: 1 })).read, true, 'initial receipt resolves without preferences');
    assert.equal(r.status(), 'Online');

    const cmid = r.send('Confirm across reconnect');
    await quiet();
    assert.equal(r.status(), 'Sending');

    r.disconnect();
    assert.equal(r.status(), 'Reconnecting…');
    const beforeReconnect = r.reads.length;
    r.pushUser(cmid, 'Confirm across reconnect', 2);
    r.pushAssistant(3);
    r.reconnect();
    const receipt = await r.instance.refreshHistory({ revision: 2 });
    await until(() => r.shown().includes('chat:3'));
    await quiet();

    assert.ok(r.prefRequests() >= 2, 'reconnect also refreshed preferences independently');
    assert.equal(receipt.painted, true, 'receipt resolves without waiting on hung preferences');
    assert.equal(receipt.read, true);
    assert.equal(r.status(), 'Starting…', 'R1 Sending -> Starting… settlement preserved');
    const afterReconnect = r.reads.slice(beforeReconnect);
    assert.equal(afterReconnect.filter((e) => e.mode === 'newest').length, 1, 'exactly one whole reconnect read, no duplicate whole');
    assert.deepEqual(afterReconnect.map(({ mode, reason, decision }) => ({ mode, reason, decision })), [
        { mode: 'newest', reason: 'reconnect', decision: 'explicit_whole' },
        { mode: 'after', reason: 'read_receipt', decision: '' },
    ]);
});

// A hidden window keeps its own send's routing receipt and hands it over at the return itself, before any read answers
// (room_retire `createHeldAdmission`: `own && routingSend`). A frame the host placed on no row, on another row or in
// another room is not kept, so it cannot retire `Sending…` there. (chat_send_custody.test.js holds the live cases.)
test('a hidden window keeps only its own send\'s routing receipt, and it retires Sending at the return before any read', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 2 });
    await until(() => r.instance.hasPaintedHistory());
    const cmid = r.send('Route me');
    const bubble = r.messages.querySelectorAll('.chat-bubble.user').find((n) => n.dataset.clientMessageId === cmid);
    const address = 'row:2@' + ts(1) + '#aaaaaaaaaaaa';
    r.rawWs.emit('chat', { role: 'user', chat_id: 2, source: 'web', content: 'Route me', text: 'Route me', client_message_id: cmid,
        sender_session_id: bubble.dataset.senderSessionId, row_address: address, ingress_accepted: true, ingress_pending: true, ts: ts(1) });
    await quiet();
    assert.equal(r.status(), 'Sending');
    const ack = (extra = {}) => r.rawWs.emit('message_annotation', { annotation_type: 'routing_ack', chat_id: 2,
        client_message_id: cmid, status: 'routed', action: 'new_task', source_row_address: address, ...extra });
    r.setHidden(true);
    for (const extra of [{ source_row_address: '' }, { source_row_address: 'row:2@' + ts(2) + '#bbbbbbbbbbbb' }, { chat_id: 99 },
        { client_message_id: 'cm-other' }]) ack(extra);
    r.setHidden(false);
    assert.equal(r.status(), 'Sending', 'a receipt that is not ours settles nothing at the return');
    r.setHidden(true);
    ack();
    r.setHidden(false);
    assert.equal(r.status(), 'Online', 'our receipt, kept while hidden, retires Sending before the return read answers');
});

test('ordinary close/open requests one fresh newest even with a usable cursor, then resumes on-connected after', async (t) => {
    const r = makeReconnectRoom(t);
    await until(() => r.reads.length === 1);
    await quiet();

    // On-connected arrival uses `after`.
    r.pushAssistant(2);
    assert.equal((await r.instance.refreshHistory({ revision: 2 })).read, true);
    assert.equal(r.reads.at(-1).mode, 'after');
    assert.equal(r.reads.at(-1).cursor, 'after:1');

    // Real close/open requests exactly one fresh newest even with a usable cursor.
    r.disconnect();
    r.pushAssistant(3);
    r.reconnect();
    await until(() => r.shown().includes('chat:3'));
    await quiet();
    assert.deepEqual(r.reads.slice(2).map(({ mode, reason, decision }) => ({ mode, reason, decision })), [
        { mode: 'newest', reason: 'reconnect', decision: 'explicit_whole' },
    ]);

    // Subsequent on-connected arrival resumes `after` from the cursor established by reconnect newest.
    r.pushAssistant(4);
    assert.equal((await r.instance.refreshHistory({ revision: 4 })).read, true);
    assert.equal(r.reads.at(-1).mode, 'after');
    assert.equal(r.reads.at(-1).cursor, 'after:3');
});

test('close aborts in-flight reads, wakes waiting receipt/showLatest immediately, and starts 0 reads while closed', async (t) => {
    const r = makeReconnectRoom(t);
    await until(() => r.reads.length === 1);
    await quiet();

    // 1. Receipt on an already-closed socket starts 0 reads and grants no credit.
    r.disconnect();
    const beforeClosed = r.reads.length;
    const closedResult = await r.instance.refreshHistory({ revision: 10 });
    assert.equal(closedResult.painted, false);
    assert.equal(Boolean(closedResult.read), false);
    assert.equal(r.reads.length, beforeClosed, 'receipt on closed socket starts 0 history reads');

    // 2. Close aborts an in-flight `after` read cleanly with 0 fallback `newest` reads.
    r.reconnect();
    await until(() => r.reads.length === 2);
    await quiet();
    r.hold('after');
    const inflightAfter = r.instance.refreshHistory({ revision: 11 });
    await until(() => r.reads.length === 3);
    assert.equal(r.reads[2].mode, 'after');
    r.disconnect();
    const afterRes = await inflightAfter;
    assert.equal(afterRes.painted, false);
    assert.equal(r.reads.length, 3, 'aborted in-flight after read does not fall back to newest');

    // 3. Close during a held reconnect `newest` aborts it and immediately wakes waiting receipt and showLatest with 0 new reads.
    r.hold('newest');
    r.reconnect();
    await until(() => r.reads.length === 4);
    assert.equal(r.reads[3].mode, 'newest');
    const waitingReceipt = r.instance.refreshHistory({ revision: 12 });
    const waitingShowLatest = r.instance.showLatest({ arrive: true });
    let receiptSettled = false, latestSettled = false;
    void waitingReceipt.then(() => { receiptSettled = true; });
    void waitingShowLatest.then(() => { latestSettled = true; });
    await quiet();
    assert.equal(receiptSettled, false, 'receipt waits while reconnect catch-up is active');
    assert.equal(latestSettled, false, 'showLatest waits while reconnect catch-up is active');

    const countBeforeClose = r.reads.length;
    r.disconnect();
    await until(() => receiptSettled && latestSettled);
    const receiptRes = await waitingReceipt;
    assert.equal(receiptRes.painted, false);
    assert.equal(r.reads.length, countBeforeClose, 'woken receipt and showLatest on closed socket start 0 new reads');

    // 4. Subsequent reconnect recovers cleanly with one fresh newest.
    r.pushAssistant(2);
    r.reconnect();
    await until(() => r.reads.length === countBeforeClose + 1 && r.shown().includes('chat:2'));
    await quiet();
    assert.equal(r.reads.length, countBeforeClose + 1);
    assert.deepEqual(r.reads.at(-1), { mode: 'newest', cursor: null, reason: 'reconnect', decision: 'explicit_whole', detail: '' });
});

// Owner 2026-12-10 (option 1): a window hidden on a live connection leaves the room shown in it live. What the socket
// brings while hidden is kept undrawn, asks no read and earns no credit; the moment the window is shown it is drawn,
// readable and copyable. Nothing was missed, so the return asks history for nothing, as a room that stayed on screen;
// the read of the new revision then takes the saved rows, which keep one node each with the live ones they echo. A
// disconnect meanwhile is a real gap: once shown, its reconnect reads whole and says so.
for (const room of ['Main', 'Project']) {
    test(`a hidden window leaves ${room} live and a return that missed nothing asks for nothing`, async (t) => {
        const chatId = room === 'Main' ? 1 : 2;
        const r = makeReconnectRoom(t, { chatId });
        await until(() => r.reads.length === 1);
        await quiet();
        const creditsBefore = r.credits();
        const address = n => `row:${chatId}@${ts(n)}#00000000000${n}`;
        // The kinds the probe found held back until history: another tab's message, an answer, a Main notice (or a
        // proactive message in a Project) and a Project's completion summary with its answer.
        const frames = [
            { role: 'user', chat_id: chatId, content: 'From my other tab', client_message_id: 'cm-other-tab',
                sender_session_id: 'session-other', source: 'web', ts: ts(2), row_address: address(2) },
            { role: 'assistant', chat_id: chatId, content: 'Answer while the window was away', ts: ts(3),
                row_address: address(3), task_id: 'root-3', root_task_id: 'root-3' },
            { role: 'assistant', chat_id: chatId, system_type: room === 'Main' ? 'main_notice' : 'proactive_message',
                content: 'A note sent while away', ts: ts(4), row_address: address(4), task_id: 'root-4', root_task_id: 'root-4' },
            { role: 'system', chat_id: chatId, system_type: 'project_completion_summary', markdown: false,
                content: 'Launch › Ship · Done', completion_answer: '**Shipped while away.**', project_id: 'launch',
                project_name: 'Launch', task_id: 'launch-root', delivery_id: 'completion:launch-root', ts: ts(5),
                row_address: address(5) },
        ];
        const words = ['From my other tab', 'Answer while the window was away', 'A note sent while away', 'Shipped while away.'];
        const holding = word => r.messages.querySelectorAll('.chat-bubble').filter(node => node.innerHTML.includes(word));

        r.setHidden(true);
        const stateBefore = r.stateReads();
        for (const frame of frames) r.rawWs.emit('chat', frame);
        // Frames that ask a read when shown: a finished task (history and state) and a typing receipt (state).
        r.rawWs.emit('log', { type: 'log', chat_id: chatId, data: { type: 'task_done', task_id: 'root-3', status: 'completed',
            chat_id: chatId } });
        r.rawWs.emit('typing', { chat_id: chatId, client_message_id: 'cm-other-tab' });
        await new Promise(resolve => setTimeout(resolve, 800));  // past the history resync's debounce
        assert.equal(r.reads.length, 1, 'hidden on a live connection, the room asks nothing');
        assert.equal(r.stateReads(), stateBefore, 'nor reads state for the frames it kept');
        assert.equal(r.credits(), creditsBefore, 'nothing counts as read while hidden');
        for (const word of words) assert.equal(holding(word).length, 0, `${word}: kept, not drawn while hidden`);

        // The host saved the same rows; the read of their revision brings them, and history adopts them in place.
        frames.forEach((frame, i) => r.rows.push({ ...frame, text: frame.content, history_id: `chat:${i + 2}`,
            history_position: { source: 'chat', offset: i + 2 }, ...(frame.role === 'user'
                ? { ingress_accepted: true, ingress_dispatched: true } : {}) }));
        r.setHidden(false);
        for (const word of words) {
            const [bubble] = holding(word);
            assert.ok(bubble, `${word}: readable at once on return`);
            assert.ok(bubble.querySelector('.chat-message-copy'), `${word}: Copy is there before any read`);
        }
        await new Promise(resolve => setTimeout(resolve, 1100));  // the history resync's debounce, then the 300 ms bound
        assert.equal(r.reads.length, 1, 'every frame was kept: the return asks history for nothing');
        assert.ok(r.stateReads() > stateBefore, 'shown again, the state its frames asked for is read');
        assert.notEqual(r.status(), 'Updating…', 'an ordinary return is quiet');
        await r.instance.refreshHistory({ revision: r.rows.length });  // app.js: the state names the saved revision
        for (const word of words) assert.equal(holding(word).length, 1, `${word}: one node after history`);
        assert.deepEqual(holding(words[1])[0].dataset.historyId, 'chat:3', 'the live answer took its saved row');
        assert.deepEqual(r.reads.slice(1).map(({ mode, reason }) => [mode, reason]), [['after', 'read_receipt']]);

        // A real gap while hidden is said: once shown, the reconnect reads the newest page whole and Updating… shows past
        // its bound. What came before the close is that gap's, not kept.
        r.setHidden(true);
        r.rawWs.emit('chat', { role: 'assistant', chat_id: chatId, content: 'Before the close', ts: ts(9), row_address: address(9) });
        r.disconnect();
        const whole = r.hold('newest');
        r.reconnect();
        await quiet();
        assert.equal(r.reads.length, 2, 'hidden, its reconnect reads nothing yet');
        r.setHidden(false);
        assert.equal(holding('Before the close').length, 0);
        await new Promise(resolve => setTimeout(resolve, 350));
        assert.equal(r.status(), 'Updating…', 'a reconnect after a gap says it is catching up');
        assert.deepEqual([r.reads.at(-1).mode, r.reads.at(-1).reason], ['newest', 'reconnect']);
        whole();
        await quiet();
        for (const word of words) assert.equal(holding(word).length, 1, `${word}: still once after the reconnect`);
        await new Promise(resolve => setTimeout(resolve, 800));
        assert.equal(r.reads.length, 3, 'the reconnect\'s whole read is its only one: no quiet read follows it');
    });
}

// The words kept while hidden are drawn at once through the reading owner's write (chat_reading_position.js, #5281): a
// reader scrolled up keeps the place read, a follower is taken to the newest message.
for (const follows of [false, true]) test(`a window shown again draws its kept words where ${follows ? 'a follower follows' : 'a reader up stays'}`, async (t) => {
    const initialRows = Array.from({ length: 40 }, (_, i) => ({ role: 'assistant', chat_id: 1, text: `row ${i + 1}`,
        content: `row ${i + 1}`, ts: ts(i + 1), history_id: `chat:${i + 1}`, history_position: { source: 'chat', offset: i + 1 } }));
    const r = makeReconnectRoom(t, { chatId: 1, initialRows });
    await until(() => r.reads.length === 1);
    await quiet(); nextFrame(); nextFrame();
    const feed = r.messages;
    if (!follows) {
        layOut(feed);
        feed.scrollTop = 200;
        for (const fn of feed.listeners.get('wheel') || []) fn({ type: 'wheel', deltaY: -1, target: feed, timeStamp: 0 });
        for (const fn of feed.listeners.get('scroll') || []) fn({});
        nextFrame(); nextFrame();
    }
    const before = feed.scrollTop;
    r.setHidden(true);
    r.rawWs.emit('chat', { role: 'assistant', chat_id: 1, content: 'Kept while hidden', ts: ts(50),
        row_address: `row:1@${ts(50)}#000000000050`, task_id: 'root-50', root_task_id: 'root-50' });
    r.setHidden(false);
    assert.equal(feed.querySelectorAll('.chat-bubble').filter(n => n.innerHTML.includes('Kept while hidden')).length, 1,
        'drawn at once');
    nextFrame(); nextFrame();
    if (follows) assert.equal(feed.scrollTop, feed.scrollHeight, 'the follower is at the newest message');
    else assert.equal(feed.scrollTop, before, 'the reader up keeps the place read');
});

test('a mouse held between the two return frames keeps the text in place until release', async (t) => {
    const initialRows = Array.from({ length: 40 }, (_, i) => ({ role: 'assistant', chat_id: 1, text: `row ${i + 1}`,
        content: `row ${i + 1}`, ts: ts(i + 1), history_id: `chat:${i + 1}`, history_position: { source: 'chat', offset: i + 1 } }));
    const r = makeReconnectRoom(t, { chatId: 1, initialRows });
    const feed = r.messages, end = () => feed.scrollHeight - feed.clientHeight;
    let scrollTop = 0;
    Object.defineProperty(feed, 'scrollTop', { get: () => scrollTop, set: top => { scrollTop = Math.max(0, Math.min(top, end())); } });
    const live = (n, content) => {
        const frame = { role: 'assistant', chat_id: 1, content, ts: ts(n), row_address: `row:1@${ts(n)}#0000000000${n}` };
        r.pushAssistant(n, { ...frame, text: content });
        r.rawWs.emit('chat', frame);
    };
    const bubbles = text => feed.querySelectorAll('.chat-bubble').filter(node => node.innerHTML.includes(text));
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    assert.equal(feed.scrollTop, end());
    r.setHidden(true);
    live(50, 'Kept while away');
    r.setHidden(false); nextFrame();
    const [kept] = bubbles('Kept while away');
    assert.ok(kept?.isConnected, 'the kept row is drawn at once');
    assert.equal(feed.scrollTop, end(), 'the first positioning frame reaches the kept row');
    layOut(feed);
    const before = [feed.scrollTop, kept.getBoundingClientRect().top];
    r.pointer('pointerdown', kept);
    live(51, 'Arrived during press');
    assert.equal(end() - before[0], 20, 'the newer row moved the end by one row');
    nextFrame(); nextFrame(); nextFrame();
    assert.deepEqual([feed.scrollTop, kept.getBoundingClientRect().top], before, 'the held text did not move as the end grew');
    r.pointer('pointerup', kept);
    nextFrame(); nextFrame(); nextFrame();
    assert.equal(feed.scrollTop, end(), 'release follows the new end');
    await quiet();
    assert.deepEqual([bubbles('Kept while away').length, bubbles('Arrived during press').length], [1, 1]);
    assert.equal(r.reads.length, 1, 'live delivery alone affected these frames');

    live(52, 'Ordinary follow');
    assert.equal(feed.scrollTop, end());
    for (const [n, action] of [[53, () => { void r.instance.showLatest(); }], [54, () => { r.send('Sent during press'); }]]) {
        r.pointer('pointerdown', kept);
        live(n, `Before explicit action ${n}`);
        assert.ok(feed.scrollTop < end());
        action(); nextFrame(); nextFrame();
        assert.equal(feed.scrollTop, end(), 'explicit navigation or Send follows without waiting for release');
        r.pointer('pointerup', kept);
    }
});

// Feed geometry for an actual chat instance: rows share one scroll, and the Details toggle changes its card's height.
function returnWithReadingPlace(t, options = {}) {
    const rows = Array.from({ length: 26 }, (_, i) => ({ role: 'assistant', chat_id: 2, text: `row ${i + 1}`,
        ts: ts(i + 1), history_id: `chat:${i + 1}`, history_position: { source: 'chat', offset: i + 1 } }));
    rows.push({ role: 'assistant', chat_id: 2, is_progress: true, narration: true, task_id: 'the-card',
        text: 'Earlier task', content: 'Earlier task', ts: ts(3), history_id: 'progress:1' });
    const r = makeReconnectRoom(t, { ...options, initialRows: rows }), feed = r.messages;
    const box = (top, height) => ({ top, bottom: top + height, height, width: 100, left: 0, right: 100 });
    feed.getBoundingClientRect = () => box(0, 120);
    globalThis.document.byId.get('chat-input-area').getBoundingClientRect = () => box(120, 40);
    const height = n => n.hidden ? 0 : (n.dataset?.expanded === '1' ? 80 : 20) + (n.extraHeight || 0);
    const before = node => feed.children.slice(0, feed.children.indexOf(node)).reduce((sum, n) => sum + height(n), 0);
    const priorRect = ElementStub.prototype.getBoundingClientRect;
    ElementStub.prototype.getBoundingClientRect = function () {
        return this.parentNode === feed ? box(before(this) - feed.scrollTop, height(this)) : priorRect.call(this);
    };
    t.after(() => { ElementStub.prototype.getBoundingClientRect = priorRect; });
    feed.offsetHeight = feed.clientHeight = 120;
    feed.offsetWidth = feed.clientWidth = 100;
    const writes = [];
    let top = 0;
    Object.defineProperties(feed, {
        scrollHeight: { get: () => feed.children.reduce((sum, n) => sum + height(n), 0), set() {} },
        scrollTop: { get: () => top, set: value => { writes.push(value); top = Math.max(0, Math.min(value, feed.scrollHeight - 120)); } },
    });
    const observers = [];
    globalThis.window.ResizeObserver = class extends globalThis.ResizeObserver {
        constructor(deliver) { super(); observers.push(this); this.deliver = deliver; }
    };
    const resize = row => {
        const observer = observers.find(o => o.targets.has(row));
        if (observer) observer.deliver([{ target: row, borderBoxSize: [{ blockSize: height(row) }] }]);
        return Boolean(observer);
    };
    const go = node => {
        feed.scrollTop = before(node);
        for (const fn of feed.listeners.get('wheel') || []) fn({ type: 'wheel', deltaY: -1, target: feed, timeStamp: 0 });
        for (const fn of feed.listeners.get('scroll') || []) fn({ target: feed });
        for (let i = 0; i < 15; i++) nextFrame();  // the wheel's motion over: twelve still frames (chat_reading_position.js)
    };
    const live = (n, content) => r.rawWs.emit('chat', { role: 'assistant', chat_id: 2, content, ts: ts(n),
        row_address: `row:2@${ts(n)}#0000000000${n}` });
    const bubble = text => feed.querySelectorAll('.chat-bubble').find(n => n.innerHTML.includes(text));
    return { ...r, feed, writes, go, live, bubble, resize };
}

test('window return keeps a mounted live reading row before HTTP can give it a history key', async t => {
    const r = returnWithReadingPlace(t);
    await until(() => r.instance.hasPaintedHistory());
    r.live(10, 'Unsaved live passage');
    const row = r.bubble('Unsaved live passage');
    assert.ok(row?.isConnected && !row.dataset.historyId && !row.dataset.clientMessageId);
    r.go(row);
    assert.equal(row.getBoundingClientRect().top, 0, 'an unkeyed live row is the first readable row, above the end');
    r.writes.length = 0;
    const credits = r.credits();
    r.setHidden(true);
    r.live(38, 'Kept below the passage');
    nextFrame(); nextFrame();
    assert.deepEqual(r.writes, [], 'the hidden feed does not scroll');
    assert.equal(r.bubble('Kept below the passage'), undefined);
    assert.equal(r.credits(), credits, 'a hidden frame earns no read credit');
    r.setHidden(false);
    assert.ok(r.bubble('Kept below the passage')?.isConnected);
    nextFrame(); nextFrame(); nextFrame();
    assert.ok(!toastMessages(globalThis.document.body).includes('Saved position could not be restored exactly.'),
        'showing a live feed does not attempt to restore a saved bookmark');
    assert.equal(r.bubble('Unsaved live passage'), row);
    assert.equal(row.getBoundingClientRect().top, 0);
    assert.deepEqual(r.writes, []);
});

test('a task disclosure above held text compensates its height on the first return frame', async t => {
    const r = returnWithReadingPlace(t);
    await until(() => r.instance.hasPaintedHistory());
    const card = walkCard(r.feed, 'the-card'), row = r.feed.querySelectorAll('[data-history-id]')
        .find(node => node.dataset.historyId === 'chat:14');
    r.go(row);
    const top = r.feed.scrollTop;
    assert.equal(row.getBoundingClientRect().top, 0);
    assert.ok(card.getBoundingClientRect().bottom < 0, 'the task is above the passage');
    Object.defineProperty(card, 'offsetHeight', { get: () => card.getBoundingClientRect().height });
    assert.ok(r.resize(card), 'the earlier card is observed while the reader is here');
    r.setHidden(true);
    assert.ok(r.resize(card), 'a delivery while hidden makes the reader detach its observer');
    assert.equal(r.resize(card), false);
    r.live(38, 'Kept while the task is closed');
    const release = r.hold('newest');
    try {
        r.setHidden(false);
        r.pointer('pointerdown', row);
        card.querySelector('[data-live-disclosure]').click();
        assert.equal(card.dataset.expanded, '1', 'the actual Details button opened its card');
        assert.equal(r.feed.scrollTop, top + 60, 'the disclosure was taken back immediately, without waiting for HTTP');
        assert.equal(row.getBoundingClientRect().top, 0);
        card.extraHeight = 25;  // e.g. the opened Details body finished laying out after the read owner was restored
        assert.ok(r.resize(card), 'earlier card sizes are heard again in the shown feed');
        assert.equal(r.feed.scrollTop, top + 85, 'the separately delivered growth was taken back too');
        nextFrame(); nextFrame(); nextFrame();
        assert.equal(r.feed.scrollTop, top + 85, 'no later positioning frame undoes it');
        assert.equal(row.getBoundingClientRect().top, 0);
        r.pointer('pointerup', row);
    } finally { release(); }
});

for (const [growth, narrower = false] of [['after show'], ['during Hide'], ['none'], ['after show', true]]) test(
    `a history reply during Hide keeps the mounted passage with Details growth ${growth}${narrower ? ' and a narrower client box' : ''}`, async t => {
    const r = returnWithReadingPlace(t, { afterCursor: false });
    await until(() => r.instance.hasPaintedHistory());
    const card = walkCard(r.feed, 'the-card');
    card.querySelector('[data-live-disclosure]').click();
    assert.equal(card.dataset.expanded, '1');
    const row = r.feed.querySelectorAll('[data-history-id]').find(n => n.dataset.historyId === 'chat:14');
    Object.defineProperty(card, 'offsetHeight', { get: () => card.getBoundingClientRect().height });
    r.go(row);
    const top = r.feed.scrollTop;
    assert.equal(row.getBoundingClientRect().top, 0);
    assert.ok(card.getBoundingClientRect().bottom < 0);
    assert.ok(r.resize(card), 'the already-open card is observed before Hide');

    const oldPage = r.hold('newest');
    r.pushAssistant(38, { content: 'Arrived only in the HTTP page' });
    void r.instance.refreshHistory({ revision: 2 });  // a quiet newest read asked while still shown
    await until(() => r.reads.length === 2);
    assert.equal(r.bubble('Arrived only in the HTTP page'), undefined);
    const credits = r.credits();
    r.writes.length = 0;
    r.setHidden(true);
    oldPage();
    await until(() => r.shown().includes('chat:38'));
    if (growth === 'during Hide') {
        card.extraHeight = 25;
        r.resize(card);
        assert.equal(row.getBoundingClientRect().top, 25, 'the fixture laid out the taller card before the window returned');
    }
    if (narrower) r.feed.clientWidth -= 6;  // a classic scrollbar, with the same outer box and its resize frame still due
    await quiet();
    assert.equal(r.reads.length, 2, 'no new read starts while hidden');
    assert.equal(r.credits(), credits, 'the pre-Hide read earns no hidden read credit');
    assert.deepEqual(r.writes, [], 'the hidden write does not scroll');

    r.setHidden(false);  // no socket frame, disclosure click or reading gesture after showing
    assert.notEqual(r.status(), 'Updating…');
    assert.equal(row.getBoundingClientRect().top, 0, 'the same passage is in place as soon as the window returns');
    assert.equal(r.feed.querySelectorAll('[data-history-id]').find(n => n.dataset.historyId === 'chat:14'), row);
    assert.equal(walkCard(r.feed, 'the-card'), card);
    assert.equal(card.dataset.expanded, '1');
    if (growth === 'after show') {
        card.extraHeight = 25;
        assert.ok(r.resize(card), 'the earlier card is observed again at once');
    }
    assert.equal(row.getBoundingClientRect().top, 0, 'asynchronous Details growth above the passage is compensated');
    assert.deepEqual(r.writes, growth === 'none' ? [] : [top + 25]);
    nextFrame(); nextFrame();
    assert.equal(row.getBoundingClientRect().top, 0);
    assert.equal(r.reads.length, 2, 'the page that landed while hidden answered: the return asks for nothing');
    assert.ok(!toastMessages(globalThis.document.body).includes('Saved position could not be restored exactly.'));
});

test('window return resumes a genuinely pending saved-place restoration', async t => {
    const r = returnWithReadingPlace(t);
    await until(() => r.instance.hasPaintedHistory());
    const row = n => r.feed.querySelectorAll('[data-history-id]').find(node => node.dataset.historyId === `chat:${n}`);
    r.go(row(10));
    const restore = r.instance.captureReading(), savedTop = r.feed.scrollTop;
    r.go(row(17));
    const there = r.feed.scrollTop;
    assert.notEqual(there, savedTop);
    r.setHidden(true);
    restore();
    nextFrame(); nextFrame();
    assert.equal(r.feed.scrollTop, there, 'the saved place stays pending while hidden');
    const release = r.hold('newest');
    try {
        r.setHidden(false);
        nextFrame(); nextFrame(); nextFrame();
        assert.equal(r.feed.scrollTop, savedTop, 'the saved place lands on visibility, before the quiet read completes');
        assert.equal(row(10).getBoundingClientRect().top, 0);
    } finally { release(); }
});

// The page's one socket brings every room's frames, each also as `message` (ws.js). A room in a hidden window keeps only
// its own, so another room's flood neither fills its bound (its own words would be lost and its return read as a gap)
// nor is drawn; and a history read it had scheduled just before the window hid starts at its return, not while hidden.
for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) test(`${room} in a hidden window keeps its own frames through another room's flood and starts no scheduled read`, async (t) => {
    const r = makeReconnectRoom(t, { chatId });
    await until(() => r.reads.length === 1);
    await quiet();
    const holding = word => r.messages.querySelectorAll('.chat-bubble').filter(node => node.innerHTML.includes(word));
    const emit = (type, frame) => { r.rawWs.emit('message', frame); r.rawWs.emit(type, frame); };
    // A task's card settling schedules a history read (its debounce is 700 ms); the window hides before it runs.
    emit('log', { type: 'log', chat_id: chatId, data: { type: 'tool_call', task_id: 'own-1', tool: 'read_file', chat_id: chatId, ts: ts(1) } });
    await quiet();
    emit('log', { type: 'log', chat_id: chatId, data: { type: 'task_done', task_id: 'own-1', status: 'completed', chat_id: chatId } });
    r.setHidden(true);
    const flood = (count) => {
        for (let i = 0; i < count; i += 1) {
            emit('chat', { type: 'chat', role: 'assistant', chat_id: 7, project_thread: true, content: `Elsewhere ${i}`, ts: ts(2) });
            emit('log', { type: 'log', chat_id: 7, project_thread: true, data: { type: 'tool_call', chat_id: 7, task_id: 'other-7' } });
        }
    };
    flood(300);
    emit('chat', { type: 'chat', role: 'assistant', chat_id: chatId, content: 'Mine while hidden', ts: ts(3),
        task_id: 'root-3', root_task_id: 'root-3', row_address: `row:${chatId}@${ts(3)}#000000000003` });
    flood(300);
    await new Promise(resolve => setTimeout(resolve, 800));
    assert.equal(r.reads.length, 1, 'the read it had scheduled does not start while hidden');
    assert.equal(holding('Mine while hidden').length, 0, 'nothing is drawn while hidden');
    r.setHidden(false);
    assert.equal(holding('Mine while hidden').length, 1, 'its own words, kept through 1 200 frames of another room, read at once');
    assert.equal(holding('Elsewhere').length, 0, 'another room\'s are not drawn here');
    await new Promise(resolve => setTimeout(resolve, 1100));
    assert.deepEqual(r.reads.slice(1).map(({ mode, reason }) => [mode, reason]), [['after', 'settled']],
        'the read the hide cut is asked once, and no gap is caught up');
    assert.notEqual(r.status(), 'Updating…');
});

// A card that ends asks one quiet read, the only cure for what its frames lost (chat.js `asked`). It is owed until it
// lands, whatever cut it: the return asks for it once more and the next return for nothing.
const endCard = async (r, task = 'own-1') => {
    const log = data => r.rawWs.emit('log', { type: 'log', chat_id: 1, data: { task_id: task, chat_id: 1, ts: ts(1), ...data } });
    log({ type: 'tool_call', tool: 'read_file' });
    await quiet();
    log({ type: 'task_done', status: 'completed' });
};
const QUIET_CUTS = {
    'the hide stopped its timer': async (r, cover) => { await endCard(r); cover(); await pause(800); },
    'the hide found it queued behind another read': async (r, cover) => {
        const first = r.hold('after');
        r.pushAssistant(2);
        void r.instance.refreshHistory({ revision: 2 });
        await until(() => r.reads.length === 2);
        await endCard(r);
        await pause(800);
        cover(); first(); await quiet();
    },
    'the host refused it while hidden': async (r, cover) => {
        const refused = r.hold('after');
        r.setWindow({ complete: false, truncated_by: ['chat_projection_failed'] });
        await endCard(r);
        await pause(800);
        r.setWindow(null);
        cover(); refused(); await quiet();
    },
    'the card ended while hidden, by its own result read': async (r, cover) => {
        const child = { chat_id: 1, role: 'assistant', is_progress: true, task_id: 'root-1', subagent_task_id: 'kid-1', parent_task_id: 'root-1',
            root_task_id: 'root-1', delegation_role: 'subagent', subagent_role: 'scout', subagent_event: 'progress', content: 'Looking', ts: ts(1) };
        r.rawWs.emit('chat', child);
        await endCard(r, 'root-1');
        await until(() => r.children.length === 1);
        await pause(800);  // the root's own read has landed
        cover(); r.children[0]({ task_id: 'kid-1', status: 'completed' }); await quiet();
    },
    'Main was left while it was out': async (r, cover) => { r.hold('after'); await endCard(r); await pause(800); cover(); await quiet(); },
    'Main was left while the read of a new revision was out': async (r, cover) => {
        r.hold('after');
        r.pushAssistant(2);
        void r.instance.refreshHistory({ revision: 2 });
        await until(() => r.reads.length === 2);
        cover(); await quiet();
    },
    'a page asked for before it was still out when the socket fell silent': async (r, cover, uncover) => {
        const earlier = r.hold('newest');
        r.setHeard(false);
        cover(); uncover();  // over a silent socket the return reads the newest page
        await until(() => r.reads.length === 2);
        await endCard(r);
        cover(); uncover(); await quiet(); cover();  // the next one waits behind that page, and the hide drops it
        earlier(); await quiet();
        r.setHeard(true);
    },
};
for (const [cut, make] of Object.entries(QUIET_CUTS)) test(`a quiet read is asked again by the return: ${cut}`, async (t) => {
    const children = [];
    const r = makeReconnectRoom(t, { chatId: 1, detail: () => new Promise(resolve => {
        children.push(body => resolve({ ok: true, status: 200, json: async () => body }));
    }) });
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    const nav = mainNavigation(t, r, 'Settings');
    const [cover, uncover] = cut.startsWith('Main was left') ? [nav.away, nav.back] : [() => r.setHidden(true), () => r.setHidden(false)];
    let hiddenAt;
    await make(Object.assign(r, { children }), () => { cover(); hiddenAt = r.reads.length; }, uncover);
    assert.equal(r.reads.length, hiddenAt, 'nothing is asked while nobody sees it');
    uncover();
    await pause(1100);
    assert.deepEqual(r.reads.slice(hiddenAt).map(({ mode, reason }) => [mode, reason]),
        [[cut.includes('refused') ? 'newest' : 'after', cut.includes('new revision') ? 'resume' : 'settled']], 'once');
    assert.notEqual(r.status(), 'Updating…', 'quietly');
    cover(); uncover();
    await pause(1100);
    assert.equal(r.reads.length, hiddenAt + 1, 'it landed: the next return asks for nothing');
});

test('a quiet read that lands while the window is hidden is not asked again', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 1 });
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    const late = r.hold('after');
    await endCard(r);
    await until(() => r.reads.length === 2, 2000);
    r.pushAssistant(2);
    r.setHidden(true); late(); await quiet();
    r.setHidden(false);
    await pause(1100);
    assert.deepEqual(r.reads.map(({ mode, reason }) => [mode, reason]), [['newest', 'open'], ['after', 'settled']]);
});

// The page's own state reads go on (a reconnect, the registry's change: app.js). One landing while the window is hidden
// is not drawn in the room; shown again, the room reads the state once.
test('a state snapshot reaching a room in a hidden window is read again once on its return, not drawn', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 2 });
    await until(() => r.reads.length === 1);
    await quiet();
    r.setHidden(true);
    const before = r.stateReads();
    r.instance.hydrateStateSnapshot({ active_direct_turns: [{ chat_id: 2, task_id: 'late', client_message_id: 'cm-x' }] }, Date.now());
    await quiet();
    assert.equal(r.stateReads(), before, 'hidden, it reads nothing');
    r.setHidden(false);
    await until(() => r.stateReads() > before);
    assert.equal(r.stateReads(), before + 1, 'shown, one read of its own');
});

// A question shown in a room the owner looked away from: its words, and the frames kept for it, show at once, and nothing
// is read for it until a press. An action whose state may have changed on another device waits for confirmation (the
// owner's choice): the first answer or close after the owner looked away (the window hidden or shown, a blur or focus, a
// socket break, a return from away) reads its question's owner (its task's detail) first. Answered on the phone with no
// frame here, the card shows that and nothing is sent; still open, the press is sent once. A read that fails or stalls,
// or outlives its socket or room, sends nothing, the words staying in their field for the next press; a glance away
// while it waits cancels nothing. The host is stateful and
// first-wins; each detail read takes its snapshot when asked (its reply may be held back) and the host keeps every POST
// this client makes apart from the answer it keeps.
function quizRoom(t, chatId, { asked = true, live = false, projectMirror = false } = {}) {
    const question = { quiz_id: 'q-1', task_id: 't-q', question: 'Merge now?', state: 'open',
        options: [{ label: 'Yes' }, { label: 'No' }] };
    const host = { quiz: { ...question }, posts: [], detailReads: 0, gate: null, fail: 0, lose: 0 };
    const frame = { role: 'assistant', chat_id: chatId, msg_type: 'quiz', task_id: 't-q', text: 'Merge now?', content: 'Merge now?',
        ts: ts(1), quiz: question };
    // `live`: history draws the question as its owner holds it now (gateway/history.py `current_quiz`), as the detail
    // read does; else as it was asked, a read that cannot know the phone's answer.
    const rows = asked ? [{ ...frame, history_id: 'chat:1', history_position: { source: 'chat', offset: 1 } }] : undefined;
    if (rows && live) Object.defineProperty(rows[0], 'quiz', { enumerable: true, get: () => ({ ...host.quiz, state_verified: true }) });
    const answer = (index) => {  // the owner of the action, its own state: the first answer wins
        if (host.quiz.state !== 'open') return false;
        host.quiz = { ...host.quiz, state: 'answered', answered_index: index };
        return true;
    };
    const decide = async (body) => {
        host.posts.push(body);
        if (host.lose > 0) { host.lose -= 1; throw new TypeError('the request never reached the host'); }
        if (body.action === 'close' && host.quiz.state === 'open') host.quiz = { ...host.quiz, state: 'closed', closed_reason: 'Closed by the owner.' };
        else if (body.action === 'close' || !answer(body.option_index)) {
            return { ok: false, status: 409, json: async () => ({ ok: false, error: 'quiz_already_answered', ...host.quiz }) };
        }
        return { ok: true, status: 200, json: async () => ({ ok: true, ...host.quiz }) };
    };
    const detail = async (taskId, query) => {
        if (query.get('quiz_id') !== 'q-1') return new Promise(() => {});  // the whole task detail never answers
        const read = { ...host.quiz }, gate = host.gate;  // the record as the read finds it, before any delay
        host.detailReads += 1;
        await gate?.promise;
        if (host.fail > 0) { host.fail -= 1; return { ok: false, status: 503, json: async () => ({ error: 'busy' }) }; }
        return { ok: true, status: 200, json: async () => ({ task_id: taskId,
            owner_quiz: { 'q-1': { ...read, asked_at: ts(1) } },
            question_rooms: { 'q-1': { state: 'known', chat_id: projectMirror ? 2 : chatId,
                project_id: projectMirror || chatId !== 1 ? 'proj-r2' : '' } } }) };
    };
    const r = makeReconnectRoom(t, { chatId, ...(rows ? { initialRows: rows } : {}), decide, detail });
    const card = () => r.messages.querySelector('.chat-quiz-card');
    const note = () => card().querySelector('.chat-quiz-submission-note')?.textContent || '';
    const press = async (index) => { card().querySelectorAll('.chat-quiz-option')[index].click(); await quiet(); };
    const hold = () => { let open; host.gate = { promise: new Promise((resolve) => { open = resolve; }) }; return open; };
    // The read that answers lets the press made meanwhile go: answered elsewhere, the card shows the phone's choice and
    // nothing was sent; still open, that press was sent once.
    const settles = async (elsewhere) => {
        await quiet();
        assert.equal(card().dataset.state, 'answered');
        assert.equal(host.posts.length, elsewhere ? 0 : 1, elsewhere ? 'a settled question sends no new choice' : 'the press is sent once');
        assert.equal(host.quiz.answered_index, elsewhere ? 1 : 0);
        assert.ok(card().querySelectorAll('.chat-quiz-option')[elsewhere ? 1 : 0].classList.contains('chosen'), 'the kept choice shows');
    };
    return { r, host, frame, answer, card, note, press, hold, settles };
}

// Feed the real room lifetime, with the same ordering as app.js: leave before covering, restore after
// uncovering and only once the document is visible. The DOM double owns no navigation or socket policy.
function mainNavigation(t, r, cover, unread = () => false) {
    const rooms = createRoomRetirement({ instances: new Map() });
    const { page } = r.instance;
    // The layout double gives the overlay bar and feed the same box by default. Here the newest row has space to read.
    page.querySelector('.chat-page-header').getBoundingClientRect = () => ({
        top: -40, bottom: 0, height: 40, left: 0, right: 100, width: 100,
    });
    let covered = false;
    const restore = () => {
        if (covered || document.hidden || !r.ws.paused) return;
        rooms.restore(r.instance);
        void r.instance.resume(unread());  // app.js enterMain restores the reading place after bringing the room back.
    };
    document.addEventListener('visibilitychange', restore);
    t.after(() => page.ownerDocument.removeEventListener('visibilitychange', restore));
    return {
        away() {
            rooms.suspend(r.instance);
            covered = true;
            if (cover === 'Settings') {
                r.state.activePage = 'settings'; page.classList.remove('active'); r.messages.offsetParent = null;
            } else {
                page.inert = true;
                document.body.classList.add('project-panel-open');
            }
        },
        back() {
            covered = false;
            if (cover === 'Settings') {
                r.state.activePage = 'chat'; page.classList.add('active'); r.messages.offsetParent = page;
            } else {
                page.inert = false;
                document.body.classList.remove('project-panel-open');
            }
            restore();
        },
    };
}

// ws.js emits the wire frame; /history returns the stored row. In particular send_quiz puts the question and
// options at top level on the wire, while history.py puts the words in text and the form in quiz.
function mainDelivery(r, n, type, data) {
    const stamp = { role: 'assistant', chat_id: 1, ts: ts(n), row_address: `row:1@${ts(n)}#00000000000${n}` };
    const frame = { type, ...stamp, ...data };
    const { question, task_id, ...quiz } = data;
    const stored = type === 'quiz' ? { ...stamp, task_id, text: question, msg_type: type, quiz }
        : { ...frame, text: frame.content };
    r.rows.push({ ...stored,
        history_id: `chat:${n}`, history_position: { source: 'chat', offset: n } });
    r.rawWs.emit('message', frame);
    r.rawWs.emit(type, frame);
}

for (const [cover, overlap] of [['Settings', ''], ['Project', ''], ['Settings', 'hide first'], ['Settings', 'cover first']]) {
    test(`Main return from ${cover}${overlap ? ` (${overlap})` : ''} paints delivered rows before saved history`, async (t) => {
        const { r, frame, card } = quizRoom(t, 1, { asked: false });
        await until(() => r.instance.hasPaintedHistory());
        await quiet();
        const nav = mainNavigation(t, r, cover);
        const words = ['Reply from the same connection', 'The Project shipped'];
        const bubbles = word => r.messages.querySelectorAll('.chat-bubble').filter(node => node.innerHTML.includes(word));
        const absent = () => assert.deepEqual([...words.map(word => bubbles(word).length), card()], [0, 0, null]);
        const first = overlap === 'hide first' ? () => r.setHidden(true) : nav.away;
        const second = overlap === 'hide first' ? nav.away : () => r.setHidden(true);
        const undoFirst = overlap === 'hide first' ? () => r.setHidden(false) : nav.back;
        const undoSecond = overlap === 'hide first' ? nav.back : () => r.setHidden(false);
        const credit = r.credits();
        const release = r.holdHistory();
        t.after(release);

        first();
        mainDelivery(r, 2, 'chat', { content: words[0], task_id: 'main-reply', root_task_id: 'main-reply' });
        if (overlap) second();
        mainDelivery(r, 3, 'chat', { role: 'system', system_type: 'project_completion_summary', markdown: false,
            content: 'Launch › Ship · Done', completion_answer: `**${words[1]}**`, project_id: 'launch',
            project_name: 'Launch', task_id: 'launch-root', delivery_id: 'project-completion:launch-root' });
        mainDelivery(r, 4, 'quiz', { stake: '', assumption: '', ...frame.quiz });
        const revision = r.rows.length;
        const awayReceipt = await r.instance.refreshHistory({ revision });
        assert.equal(Boolean(awayReceipt.read), false, 'the covered or hidden question and messages were not read');
        assert.equal(r.credits(), credit, 'no read-edge callback while covered or hidden');
        absent();
        if (overlap) {
            undoFirst();
            absent();  // one reason still keeps the room away
            assert.equal(r.credits(), credit, 'clearing one of two covers earns no read credit');
            undoSecond();
        } else undoFirst();

        for (const word of words) {
            const [bubble] = bubbles(word);
            assert.ok(bubble?.isConnected, `${word}: visible on return while every history response is held`);
            assert.ok(bubble.querySelector('.chat-message-copy'), `${word}: Copy is ready with the text`);
        }
        assert.ok(card()?.isConnected && !card().hidden, 'the live question is mounted and shown before history');
        assert.equal(card()?.dataset.state, 'open', 'the delivered question is visible');
        assert.ok(card().querySelector('.chat-quiz-option'), 'the question has its actual answer control');
        let read = false;
        const receipt = r.instance.refreshHistory({ revision }).then(result => { read = result.read === true; });
        // Let existing delayed feedback run while the server reply remains blocked. This isn't a latency bound.
        if (cover === 'Settings' && !overlap) await new Promise(resolve => setTimeout(resolve, 800));
        else await quiet();
        assert.notEqual(r.status(), 'Updating…', 'reconciling a live connection does not report a gap');
        assert.equal(read, false, 'displaying the live rows has not acknowledged the saved revision');
        release();
        await receipt;
        await until(() => r.shown().includes('chat:2'));
        if (!read) read = (await r.instance.refreshHistory({ revision })).read;  // a competing return paint can supersede the first offer
        assert.equal(read, true, 'a covering paint in the focused room can acknowledge the saved revision');
        for (const word of words) assert.equal(bubbles(word).length, 1, `${word}: live and stored copies merged`);
        assert.equal(r.messages.querySelectorAll('.chat-quiz-card').length, 1, 'one question after reconciliation');
    });
}

for (const answered of [true, false]) test(`Main: the first press after Settings checks the question (${answered
    ? 'settled on the phone' : 'newly delivered, still open'})`, async (t) => {
    const { r, host, frame, answer, card, press, hold, settles } = quizRoom(t, 1, { asked: answered, live: true });
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    const nav = mainNavigation(t, r, 'Settings');
    const release = r.holdHistory();
    t.after(release);
    nav.away();
    if (answered) assert.equal(answer(1), true);  // no live settlement frame reached this socket
    else mainDelivery(r, 2, 'quiz', { stake: '', assumption: '', ...frame.quiz });
    nav.back();
    assert.equal(card()?.dataset.state, 'open', 'the form is visible before history');
    assert.equal(host.detailReads, 0, 'return alone did not check this form');
    const detail = hold();
    t.after(detail);
    await press(0);
    assert.deepEqual([host.detailReads, host.posts.length], [1, 0], 'the press waits for current authority');
    detail();
    await settles(answered);
});

for (const [when, cold] of [['behind Settings', false], ['behind Settings', true], ['after returning', false]])
test(`Main: the first socket open ${when} covers the ${cold ? 'cold room' : 'early HTTP paint'} once`, async t => {
    let ready = false;
    const first = `row:1@${ts(1)}#000000000001`;
    const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true, initialRows: [{
        role: 'assistant', chat_id: 1, text: 'The old saved line', ts: ts(1), row_address: first,
        history_id: 'chat:1', history_position: { source: 'chat', offset: 1 }, task_id: 'early-row', root_task_id: 'early-row',
    }],
        census: () => ({ supervisor_ready: ready }) });
    const nav = mainNavigation(t, r, 'Settings');
    if (!cold) await until(() => r.instance.hasPaintedHistory());
    nav.away();
    const before = r.reads.length;
    r.pushAssistant(2);  // there was no socket to deliver this row
    r.pushAssistant(3, { text: 'The corrected saved line', row_address: `row:1@${ts(3)}#000000000003`,
        version_of: { address: first, version: 2 }, task_id: 'early-row', root_task_id: 'early-row' });
    const release = r.holdHistory();
    t.after(release);
    if (!cold) r.setWindow({ complete: false, truncated_by: ['chat_projection_failed'] });
    let censusBeforeOpen;
    if (when === 'after returning') {
        nav.back();
        await quiet();
        assert.equal(r.reads.length, before, 'the return kept the old paint while the first socket was still opening');
        censusBeforeOpen = r.stateFetches();
        r.firstConnect();
    } else {
        r.firstConnect();
        mainDelivery(r, 4, 'quiz', { task_id: 't-kept', quiz_id: 'q-kept', question: 'The kept question', options: [{ label: 'Yes' }] });
        await quiet();
        assert.equal(r.reads.length, before, 'the real open stays held behind Settings');
        censusBeforeOpen = r.stateFetches();
        assert.equal(censusBeforeOpen, 1, 'the boot census is already taken');
        nav.back();
        assert.ok(r.messages.querySelector('.chat-quiz-option'), 'the kept question is usable while history waits');
    }
    await until(() => r.reads.length > before);
    await quiet();
    assert.equal(r.stateFetches() - censusBeforeOpen, 1, 'the open asks for one census, including any replayed deliveries');
    assert.match(r.status(), /Starting…/, 'a first open does not invent readiness');
    ready = true;
    r.instance.hydrateStateSnapshot({ supervisor_ready: ready });
    assert.notEqual(r.status(), 'Starting…', 'the positive census still settles the first boot');
    assert.equal(r.shown().includes('chat:2'), false, 'the missed row must come from history');
    if (!cold) {
        await new Promise(resolve => setTimeout(resolve, 350));
        assert.equal(r.status(), 'Updating…', 'the first open also shows a real gap while its new read is pending');
    }
    release();
    await until(() => r.shown().includes('chat:2'));
    const bubbles = words => r.messages.querySelectorAll('.chat-bubble').filter(node => node.querySelector('.message')?.innerHTML.includes(words));
    assert.deepEqual([bubbles('The corrected saved line').length, bubbles('The old saved line').length], [1, 0]);
    assert.deepEqual(r.reads.slice(before).map(({ mode }) => mode), ['newest']);
    assert.equal(r.reads[before].reason, cold ? 'open' : 'reconnect');
    if (!cold) {
        const latest = r.instance.page.querySelector('.chat-scroll-bottom-btn');
        const retry = () => latest.getAttribute('aria-label') === 'Retry loading latest messages';
        await until(retry);
        assert.ok(latest.classList.contains('visible'));
        r.setWindow(null);
        r.pushAssistant(5);
        latest.click();
        await until(() => r.shown().includes('chat:5') && !retry());
        assert.deepEqual(r.reads.slice(before).map(({ mode }) => mode), ['newest', 'newest']);
    }
});

test('Main: a healthy Settings return reads preferences and one census for its linked typing receipts after replay', async t => {
    let finishPreferences;
    const preferences = new Promise(resolve => { finishPreferences = resolve; });
    t.after(() => finishPreferences({}));
    const r = makeReconnectRoom(t, { chatId: 1, census: () => ({ supervisor_ready: true }),
        onPreferences: count => count === 1 ? {} : preferences });
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    const nav = mainNavigation(t, r, 'Settings');
    const cmid = r.send('Start work');
    await quiet();
    const counts = [r.prefRequests(), r.stateFetches(), r.reads.length];
    nav.away();
    for (let n = 0; n < 2; n++) r.rawWs.emit('typing', { chat_id: 1, client_message_id: cmid });
    mainDelivery(r, 2, 'chat', { content: 'Already delivered' });
    mainDelivery(r, 3, 'quiz', { task_id: 't-kept', quiz_id: 'q-kept', question: 'Already delivered question', options: [{ label: 'Yes' }] });
    nav.back();
    assert.ok(r.messages.querySelector('.chat-quiz-option'), 'the question paints with its controls before the slow reads');
    assert.ok(r.messages.querySelectorAll('.chat-bubble').some(row => row.innerHTML.includes('Already delivered')));
    assert.equal(r.instance.forJump(), null, 'no read is out, so a jump waits for none');
    await quiet();
    assert.deepEqual([r.prefRequests(), r.stateFetches(), r.reads.length], [counts[0] + 1, counts[1] + 1, counts[2]],
        'history is asked for nothing');
    assert.notEqual(r.status(), 'Sending…', 'the linked start is settled after the shared census');
});

test('Main: a known unread arrival on a healthy return shows pending ↓ and then Retry if the saved source was cut', async t => {
    const r = makeReconnectRoom(t, { chatId: 1, census: () => ({ supervisor_ready: true }) });
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    const nav = mainNavigation(t, r, 'Settings', () => true);
    nav.away();
    r.setWindow({ complete: false, truncated_by: ['chat_projection_failed'], latest_message: null });
    const release = r.hold('newest');
    t.after(release);
    nav.back();
    void r.instance.refreshHistory({ revision: 2 });  // app.js enterMain offers the known unread revision its read
    const latest = r.instance.page.querySelector('.chat-scroll-bottom-btn');
    assert.ok(latest.classList.contains('visible'), 'pending unread is visible even at the retained end');
    assert.equal(latest.getAttribute('aria-busy'), 'true');
    assert.equal(latest.getAttribute('aria-label'), 'Loading latest messages…');
    assert.deepEqual(r.shown(), ['chat:1'], 'the missing saved row is not yet on screen');
    await new Promise(resolve => setTimeout(resolve, 350));
    assert.notEqual(r.status(), 'Updating…', 'known unread does not turn a live connection into a reconnect');
    release();
    await until(() => latest.getAttribute('aria-label') === 'Retry loading latest messages');
    assert.equal(latest.getAttribute('aria-busy'), 'false');
    r.setWindow(null);
    r.pushAssistant(2);
    latest.click();
    await until(() => r.shown().includes('chat:2') && latest.getAttribute('aria-busy') === 'false');
    assert.notEqual(latest.getAttribute('aria-label'), 'Retry loading latest messages');
    assert.deepEqual(r.reads.map(read => read.mode), ['newest', 'after', 'newest', 'newest']);
});

for (const cancel of [false, true]) test(`Main: missing task jump ${cancel ? 'yields to focus' : 'joins the read a return owes'}`, async t => {
    const r = makeReconnectRoom(t, { chatId: 1, afterCursor: false });
    await until(() => r.instance.hasPaintedHistory());
    r.failNextHistory();
    await r.instance.refreshHistory({ revision: 2 });
    const nav = mainNavigation(t, r, 'Settings');
    const address = 'task:update-writer';
    nav.away();
    r.rows.push({ role: 'assistant', chat_id: 1, task_id: 'update-writer', is_progress: true, narration: true,
        text: 'Saved update preparation', ts: ts(3), history_id: 'progress:3', history_position: { source: 'progress', offset: 3 } });
    const release = r.hold('newest');
    t.after(release);
    nav.back();
    assert.equal(r.instance.drawsSource(address), false, 'there was no frame and the task card has not painted');
    const jump = r.instance.forJump();
    assert.ok(jump, 'the jump finds the return already in progress');
    let finished = false;
    void jump.then(() => { finished = true; });
    await quiet();
    assert.equal(finished, false, 'fallback around must wait for this paint');
    if (cancel) (document.activeElement === r.messages ? document.byId.get('chat-input') : r.messages).focus();
    release();
    assert.equal(await jump, !cancel);
    await until(() => r.instance.drawsSource(address));
    assert.deepEqual(r.reads.map(({ mode, reason }) => [mode, reason]),
        [['newest', 'open'], ['newest', 'read_receipt'], ['newest', 'resume']]);
});

test('an expanded timeline paints a retained burst at once with one scroll snapshot', async t => {
    const r = returnWithReadingPlace(t, { timelineText: true });
    await until(() => r.instance.hasPaintedHistory());
    const card = walkCard(r.feed, 'the-card');
    const details = card.querySelector('[data-live-disclosure]');
    details.click();
    details.focus();
    const timeline = card.querySelector('[data-live-timeline]');
    const earlier = timeline.firstElementChild;
    const before = timeline.children.length;
    assert.equal(before, 1);
    timeline.clientHeight = 40;
    timeline.scrollTop = 12; // mid-timeline, more than 24px from the end
    const scrollReads = [];
    Object.defineProperty(timeline, 'scrollHeight', {
        get() { scrollReads.push(timeline.children.length); return timeline.children.length * 80; },
        set() {}, // ElementStub updates this on insert; the geometry above owns the measured value.
    });
    const progress = (n, step = n) => r.rawWs.emit('chat', {
        role: 'assistant', chat_id: 2, task_id: 'the-card', is_progress: true, narration: true,
        content: `Kept line ${n}`, ts: ts(step + 50),
    });
    r.setHidden(true);
    for (let n = 1; n <= 12; n++) progress(n);
    progress(12, 13); // Ordinary root progress with the same words updates the existing line.
    assert.equal(timeline.children.length, before);
    scrollReads.length = 0;
    r.setHidden(false);
    assert.deepEqual(timeline.children.slice(before).map(row => row.querySelector('.chat-live-line-title')?.textContent.trim()),
        Array.from({ length: 12 }, (_, i) => `Kept line ${i + 1}`), 'each distinct row is mounted in order at once');
    assert.deepEqual(scrollReads, [before], 'one scroll snapshot before any of the retained rows is drawn');
    assert.equal(timeline.scrollTop, 12);
    assert.equal(timeline.firstElementChild, earlier);
    assert.equal(card.querySelector('[data-live-disclosure]'), details);
    assert.equal(globalThis.document.activeElement, details);
});

test('Main: showing while Settings still covers it keeps later arrivals through a near-full progress hold', async t => {
    const r = makeReconnectRoom(t, { chatId: 1, census: () => ({ supervisor_ready: true }) });
    await until(() => r.instance.hasPaintedHistory());
    const nav = mainNavigation(t, r, 'Settings');
    nav.away();
    r.setHidden(true);
    for (let i = 0; i < 490; i += 1) r.rawWs.emit('chat', {
        role: 'assistant', chat_id: 1, task_id: 'held-work', is_progress: true, content: `Step ${i}`, ts: ts(i + 3),
    });
    r.setHidden(false);  // this removes only the window's hold; Settings still covers Main
    mainDelivery(r, 2, 'chat', { content: 'Arrived after show', task_id: 'kept', root_task_id: 'kept' });
    mainDelivery(r, 3, 'quiz', { task_id: 'q-work', quiz_id: 'q-second', question: 'Still covered?', options: [{ label: 'Yes' }] });
    const delivered = () => r.messages.querySelectorAll('.chat-bubble').filter(node => node.innerHTML.includes('Arrived after show')).length;
    await quiet();
    const bootReads = r.stateFetches();
    assert.deepEqual([delivered(), r.reads.length, bootReads], [0, 1, 1]);
    nav.back();
    assert.equal(delivered(), 1, 'ordinary dialogue paints at once');
    assert.ok(r.messages.querySelector('.chat-quiz-option'), 'the retained question also paints on uncover');
    await quiet();
    assert.equal(r.stateFetches() - bootReads, 1, 'a burst plus a quiz and return do not buy a follow-up census');
    assert.equal(r.reads.length, 1, 'nor a history read');
    await r.instance.refreshHistory({ revision: r.rows.length });
    assert.ok(r.shown().includes('chat:2'));
    assert.equal(delivered(), 1, 'saved and retained arrivals keep one node');
    assert.deepEqual(r.reads.map(read => read.mode), ['newest', 'after']);
});

test('Main: leaving again during a real reconnect does not turn the outstanding gap into a quiet return', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 1 });
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    const nav = mainNavigation(t, r, 'Settings');
    nav.away();
    r.disconnect();
    r.pushAssistant(2);  // saved during the break; the server does not resend it on the new socket
    r.rawWs.ws = { readyState: 0 };
    r.rawWs.servingProfileScope = () => '';
    r.reconnect();
    r.rawWs.servingProfileScope = () => PREVIEW_SCOPE;
    r.rawWs.emit('connection_profile', { type: 'connection_profile', profile_scope: PREVIEW_SCOPE });
    const release = r.holdHistory();
    t.after(release);
    nav.back();
    await until(() => r.reads.some(read => read.reason === 'reconnect'));
    assert.equal(r.shown().includes('chat:2'), false, 'the missed row is not live');
    nav.away();  // the first reconnect read is still in flight
    const before = r.reads.length;
    r.pushAssistant(3);  // the old response cannot contain this later durable row
    r.setAfterCursor(false);  // a covering recovery still serves a receipt when the server cannot offer a delta
    nav.back();
    // The app immediately offers read credit for the visible Main revision. It joins recovery, not the aborted read.
    const receipt = r.instance.refreshHistory({ revision: r.rows.length });
    await until(() => r.reads.length > before);
    await new Promise(resolve => setTimeout(resolve, 350));
    assert.equal(r.status(), 'Updating…', 'an outstanding gap is visible while the covering read is pending');
    assert.equal(r.shown().includes('chat:3'), false, 'the fresh recovery response is still pending');
    release();
    assert.equal((await receipt).read, true, 'only the new covering paint acknowledges the visible revision');
    await until(() => r.shown().includes('chat:3'));
    assert.deepEqual(r.shown().filter(id => id === 'chat:2' || id === 'chat:3'), ['chat:2', 'chat:3']);
    assert.deepEqual(r.reads.slice(before).map(({ mode, reason }) => [mode, reason]), [['newest', 'reconnect']],
        'the interrupted recovery owns one new whole read even with the overlapping receipt');
    assert.notEqual(r.status(), 'Updating…', 'the covering read clears the gap');

    r.disconnect();
    r.setWindow({ complete: false, truncated_by: ['chat_projection_failed'], latest_message: null });
    r.reconnect();
    const latest = r.instance.page.querySelector('.chat-scroll-bottom-btn');
    const retry = () => latest.getAttribute('aria-label') === 'Retry loading latest messages';
    await until(retry);
    assert.ok(latest.classList.contains('visible'), 'a partial recovery offers a visible Retry after the read ends');
    assert.deepEqual(r.shown().filter(id => id === 'chat:2' || id === 'chat:3'), ['chat:2', 'chat:3'],
        'Retry does not replace rows already shown');
    r.setWindow(null);
    r.pushAssistant(4);
    const retryAt = r.reads.length;
    latest.click();
    await until(() => r.shown().includes('chat:4') && !retry());
    assert.deepEqual(r.reads.slice(retryAt).map(read => read.mode), ['newest'], 'one Retry reads the newest page and clears the gap');
});

const RETURNS = [
    ['hidden and shown', (r) => r.setHidden(true), (r) => r.setHidden(false)],
    ['blurred and focused again', (r) => r.setFocused(false), (r) => r.setFocused(true)],
];

test('Main: an uninterrupted early HTTP read and first socket open still share one newest read', async t => {
    const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true });
    const release = r.hold('newest');
    t.after(release);
    await until(() => r.reads.length === 1);
    r.firstConnect();
    await quiet();
    assert.deepEqual(r.shown(), []);
    release();
    await until(() => r.shown().includes('chat:1'));
    await quiet();
    assert.deepEqual(r.reads.map(({ mode, reason }) => [mode, reason]), [['newest', 'open']]);
});

for (const [how, away, back] of RETURNS) for (const inFlight of [false, true])
test(`Main: ${how} before first socket open requires a fresh read after ${inFlight ? 'pending' : 'painted'} early HTTP`, async t => {
    const first = `row:1@${ts(1)}#000000000001`;
    const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true, initialRows: [{
        role: 'assistant', chat_id: 1, task_id: 'early-row', root_task_id: 'early-row', text: 'Original words',
        ts: ts(1), row_address: first, history_id: 'chat:1', history_position: { source: 'chat', offset: 1 },
    }] });
    const original = inFlight ? r.hold('newest') : null;
    if (original) t.after(original);
    await until(() => r.reads.length === 1);
    if (!original) await until(() => r.instance.hasPaintedHistory());
    away(r);
    r.pushAssistant(2, { text: 'Corrected early words', content: 'Corrected early words', task_id: 'early-row', root_task_id: 'early-row',
        row_address: `row:1@${ts(2)}#000000000002`, version_of: { address: first, version: 2 } });
    back(r);
    await quiet();
    assert.equal(r.reads.length, 1, 'the return owes a check, but the first socket is not open');
    const covering = r.hold('newest');
    t.after(covering);
    r.firstConnect();
    original?.();
    await until(() => r.reads.length === 2);
    // This DOM fixture stores the initial template on the outer bubble. A revision updates the message node.
    const words = text => r.messages.querySelectorAll('.chat-bubble')
        .filter(row => (row.querySelector('.message')?.innerHTML || row.innerHTML).includes(text));
    assert.deepEqual([words('Original words').length, words('Corrected early words').length], [1, 0], 'the early snapshot is still frozen');
    covering();
    await until(() => words('Corrected early words').length === 1);
    await quiet();
    assert.equal(words('Original words').length, 0, 'the correction takes the original row’s place');
    assert.deepEqual(r.reads.map(({ mode, reason }) => [mode, reason]), [['newest', 'open'], ['newest', 'reconnect']]);
});

// Words saved between the opening page's snapshot and the page's first open reach neither. Read on the phone meanwhile,
// they leave nothing unread that would ask for them: the first return does, cheaply and once.
test('Main: the first return after the first open reads what came between it and the opening page', async t => {
    const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true });
    await until(() => r.instance.hasPaintedHistory());
    r.pushAssistant(2);
    r.firstConnect();
    await pause(1100);
    assert.deepEqual([r.reads.length, r.shown()], [1, ['chat:1']], 'the open itself asks for nothing');
    r.setFocused(false); r.setFocused(true);
    await pause(1100);
    assert.deepEqual([r.reads.slice(1).map(({ mode, reason }) => [mode, reason]), r.shown()], [[['after', 'resume']], ['chat:1', 'chat:2']]);
    r.setHidden(true); r.setHidden(false);
    await pause(1100);
    assert.equal(r.reads.length, 2, 'once');
});

for (const sent of [true, false])
test(`Main: refocus coalesces a live completion with a ${sent ? 'predating' : 'deferred'} reconnect read`, async t => {
    const task = 'blurred-work';
    const saved = n => ({ role: 'assistant', chat_id: 1, is_progress: true, narration: true, task_id: task,
        text: n === 1 ? 'Work already on screen' : 'Saved during blur', ts: ts(n + 1),
        history_id: `progress:${n}`, history_position: { source: 'progress', offset: n } });
    const r = makeReconnectRoom(t, { chatId: 1, timelineText: true });
    r.rows.push(saved(1));
    await until(() => r.instance.hasPaintedHistory());
    const card = walkCard(r.messages, task);
    assert.ok(card?.isConnected);
    card.querySelector('[data-live-disclosure]').click();
    const drawn = () => walkCard(r.messages, task)?.querySelector('[data-live-timeline]').children.some(
        row => row.querySelector('.chat-live-line-title')?.textContent.trim() === 'Saved during blur');
    const setTimer = globalThis.setTimeout;
    let debounces = 0;
    t.mock.method(globalThis, 'setTimeout', (fn, delay, ...args) => {
        if (delay === 700) debounces += 1;
        return setTimer(fn, delay, ...args);
    });
    const stale = sent ? r.hold('newest') : null;
    if (stale) t.after(stale);
    r.disconnect();
    if (!sent) r.setFocused(false);
    r.reconnect();
    if (sent) {
        await until(() => r.reads.length === 2);  // this response was captured before the completion
        r.setFocused(false);
    }
    const covering = r.hold('newest');
    t.after(covering);
    r.rows.push(saved(2));
    const beforeDone = debounces;
    r.rawWs.emit('log', { type: 'log', chat_id: 1, data: { type: 'task_done', chat_id: 1,
        task_id: task, status: 'completed', ts: ts(4) } });
    assert.equal(debounces, beforeDone + 1, 'the settled visible card really scheduled canonical history');
    if (sent) r.setWindow({ complete: false, truncated_by: ['chat_projection_failed'] });
    r.setFocused(true);  // returning consumes the scheduled reconciliation, including work absent from the live frame
    const jump = r.instance.forJump();
    let finished = false;
    assert.ok(jump, 'navigation locates the covering read');
    void jump.then(() => { finished = true; });
    stale?.();
    const expected = sent ? 3 : 2;
    await until(() => r.reads.length === expected);
    await quiet();
    assert.equal(finished, false, 'settling the older read cannot release navigation');
    assert.equal(drawn(), false, 'the saved-only line is absent from the frozen response');
    covering();
    await jump;
    await until(drawn);
    await new Promise(resolve => setTimer(resolve, 750));
    assert.deepEqual(r.reads.slice(1).map(({ mode, reason }) => [mode, reason]),
        Array.from({ length: expected - 1 }, () => ['newest', 'reconnect']), 'one covering whole, no later debounce read');
    if (sent) {
        const latest = r.instance.page.querySelector('.chat-scroll-bottom-btn');
        const retry = () => latest.getAttribute('aria-label') === 'Retry loading latest messages';
        await until(retry);
        assert.ok(latest.classList.contains('visible'), 'an incomplete covering read still offers Retry');
        r.setWindow(null);
        r.pushAssistant(5);
        latest.click();
        await until(() => r.shown().includes('chat:5') && !retry());
        assert.deepEqual(r.reads.slice(expected).map(({ mode }) => mode), ['newest']);
    }
});

for (const outcome of ['closed', 'open', 'fresh']) test(`Main: the waiting pill preserves the census date (${outcome})`, async (t) => {
    const priorCss = globalThis.CSS;
    globalThis.CSS = { escape: String };
    t.after(() => { globalThis.CSS = priorCss; });
    const { r, host, card, press } = quizRoom(t, 1, { asked: false, projectMirror: true });
    await until(() => r.instance.hasPaintedHistory());
    const row = { ...host.quiz, quiz_state: 'open', project_id: 'proj-r2', project_chat_id: 2, project_name: 'Project', ts: ts(1),
        row_address: `row:2@${ts(1)}#abcd00000000` };
    const census = { current_questions: [row], current_questions_complete: true };
    r.instance.hydrateStateSnapshot(census, Date.now());
    const pill = r.mount.querySelector('.chat-question-nav');
    assert.ok(pill && !pill.hidden, 'the old question is listed, not mounted');
    r.setFocused(false);
    if (outcome === 'closed') host.quiz = { ...host.quiz, state: 'closed', closed_reason: 'Closed on the phone.' };
    r.setFocused(true);
    await quiet();
    if (outcome === 'fresh') r.instance.hydrateStateSnapshot(census, Date.now());
    assert.equal(card(), null);
    pill.click();
    assert.equal(card()?.dataset.state, 'open');
    assert.equal(host.detailReads, 0, 'opening the addressed copy does not re-date or re-read it');
    await press(0);
    assert.deepEqual([host.detailReads, host.posts.length, card()?.dataset.state],
        [outcome === 'fresh' ? 0 : 1, outcome === 'closed' ? 0 : 1, outcome === 'closed' ? 'closed' : 'answered']);
});

for (const result of ['open', 'routed', 'foreign profile', 'different look']) test(`a slow addressed routing check (${result}) never sends its timed-out press`, async (t) => {
    const realTimeout = globalThis.setTimeout;
    globalThis.setTimeout = (fn, ms, ...rest) => realTimeout(fn, ms === 15000 ? 35 : ms, ...rest);
    t.after(() => { globalThis.setTimeout = realTimeout; });
    const address = `row:1@${ts(1)}#abcd00000000`;
    const token = 'route-token', cmid = 'owner-source';
    const annotation = { annotation_type: 'routing_ack', status: 'needs_manual_target', routing_token: token,
        options: [{ label: 'Main' }, { label: 'Project' }] };
    const row = { role: 'user', chat_id: 1, content: 'Route this', text: 'Route this', ts: ts(1),
        row_address: address, client_message_id: cmid, chat_annotation: annotation,
        history_id: 'chat:1', history_position: { source: 'chat', offset: 1 } };
    const posts = [], gets = [];
    let release;
    const delayed = new Promise(resolve => { release = resolve; });
    const r = makeReconnectRoom(t, { chatId: 1, initialRows: [row], around: async query => {
        gets.push([query.get('around'), query.get('n_human'), query.get('n_progress')]);
        const first = gets.length === 1;
        if (first) await delayed;
        return { ok: true, status: 200, json: async () => ({
            profile_scope: first && result === 'foreign profile' ? 'ordinary:other-profile' : PREVIEW_SCOPE,
            anchor: { state: 'found', row_address: address, history_id: row.history_id },
            messages: [{ ...row, chat_annotation: result === 'routed' || !first && result === 'different look'
                ? { ...annotation, status: 'routed', action: 'route_to_project', target: 'p-1' } : annotation }],
        }) };
    }, decide: body => { posts.push(body); return { ok: true, status: 200, json: async () => ({ answered_index: body.option_index }) }; } });
    await until(() => r.instance.hasPaintedHistory());
    const picker = () => r.messages.querySelector('.chat-routing-card');
    r.setFocused(false); r.setFocused(true);
    picker().querySelectorAll('.chat-quiz-option')[0].click();
    await new Promise(resolve => realTimeout(resolve, 120));
    assert.deepEqual([gets, posts], [[[address, '1', '1']], []], 'the first explicit click reads once and times out without sending');
    if (result === 'different look') { r.setFocused(false); r.setFocused(true); }
    release(); await quiet();
    assert.equal(posts.length, 0, 'a late GET cannot send the original option');
    if (result === 'routed') {
        assert.equal(picker(), null, 'the late settled record replaces the picker');
        return;
    }
    picker().querySelectorAll('.chat-quiz-option')[1].click();
    await quiet();
    assert.equal(gets.length, result === 'open' ? 1 : 2, 'only a fresh proof from this look can be reused');
    if (result === 'different look') assert.deepEqual(posts, []);
    else assert.deepEqual(posts.map(body => [body.decision_id, body.option_index]), [[`routing:${cmid}:${token}`, 1]]);
});

for (const scenario of ['live receipt wins', 'open picker reports 503', 'detached row stays silent',
    'leaving keeps a late 503 silent', 'leaving and returning voids a late open read', 'blur keeps the press',
    'hide keeps the press']) test(`routing check on return: ${scenario}`, async (t) => {
    const address = `row:1@${ts(1)}#abcd00000000`;
    const annotation = { annotation_type: 'routing_ack', status: 'needs_manual_target', routing_token: 'route-token',
        options: [{ label: 'Main' }, { label: 'Project' }] };
    const row = { role: 'user', chat_id: 1, content: 'Route this', ts: ts(1), row_address: address,
        client_message_id: 'owner-source', chat_annotation: annotation,
        history_id: 'chat:1', history_position: { source: 'chat', offset: 1 } };
    const posts = [], reads = [];
    let finishCheck;
    const r = makeReconnectRoom(t, { chatId: 1, initialRows: [row], around: query => {
        reads.push(query.get('around'));
        return new Promise(resolve => { finishCheck = resolve; });
    }, decide: body => { posts.push(body); return { ok: true, status: 200, json: async () => ({}) }; } });
    await until(() => r.instance.hasPaintedHistory());
    const picker = () => r.messages.querySelector('.chat-routing-card');
    r.setFocused(false);
    r.setFocused(true);
    const card = picker();
    const bubble = card.parentNode;
    card.querySelector('.chat-quiz-option').click();
    await until(() => Boolean(finishCheck));
    assert.deepEqual([reads, posts], [[address], []]);
    const settled = scenario === 'live receipt wins';
    const detached = scenario === 'detached row stays silent';
    const failed = scenario === 'open picker reports 503';
    const send = scenario === 'blur keeps the press' || scenario === 'hide keeps the press';
    if (settled) {
        r.rawWs.emit('message_annotation', { ...annotation, chat_id: 1, source_row_address: address,
            client_message_id: row.client_message_id, status: 'routed', action: 'route_to_project', target_label: 'Garden' });
        assert.equal(picker(), null, 'the live receipt retired this open picker during the GET');
        assert.match(r.messages.querySelector('.msg-routing-annotation').textContent, /Routed to project/);
    } else if (detached) {
        bubble.remove();
        assert.ok(bubble.contains(card) && !r.messages.contains(bubble), 'retiring the row leaves the picker inside it');
    } else if (scenario.startsWith('leaving')) {
        r.instance.leave(); r.ws.pause();
        if (scenario === 'leaving and returning voids a late open read') {
            r.ws.resume(); r.instance.stay();
        }
        assert.ok(r.messages.contains(bubble), 'room leave itself does not retire the row');
    } else if (scenario === 'blur keeps the press') r.setFocused(false);
    else if (scenario === 'hide keeps the press') r.setHidden(true);

    if (failed || scenario === 'leaving keeps a late 503 silent')
        finishCheck({ ok: false, status: 503, text: async () => 'Unavailable' });
    else finishCheck({ ok: true, status: 200, json: async () => ({ profile_scope: PREVIEW_SCOPE,
        anchor: { state: 'found', row_address: address, history_id: row.history_id }, messages: [row] }) });
    await until(() => !card.dataset.pending);
    assert.deepEqual(posts.map(({ decision_id, option_index }) => [decision_id, option_index]),
        send ? [[`routing:${row.client_message_id}:${annotation.routing_token}`, 0]] : []);
    assert.equal(picker(), settled || detached ? null : card);
    if (!settled) assert.equal(card.dataset.state, send ? 'answered' : 'open');
    assert.deepEqual(toastMessages(document.body), failed
        ? ['Not routed: this choice could not be confirmed. Check the message and try again.'] : []);
});

for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) {
    // On a live socket a hidden window keeps its question's own frames: the phone's answer is there the moment it is shown,
    // and a press on it sends nothing. Shown, it reads no question before a press.
    test(`${room}: a window hidden and shown draws the phone's answer it kept at once and reads no question unasked`, async (t) => {
        const { r, host, answer, card, press } = quizRoom(t, chatId);
        await until(() => r.reads.length === 1);
        await quiet();
        r.setHidden(true);
        r.setHidden(false);
        await new Promise(resolve => setTimeout(resolve, 800));
        assert.deepEqual([host.detailReads, card().dataset.state], [0, 'open'], 'shown again, no question is read before a press');
        r.setHidden(true);
        answer(1);
        r.rawWs.emit('quiz_state', { type: 'quiz_state', task_id: 't-q', quiz_id: 'q-1', state: 'answered', answered_index: 1 });
        await quiet();
        assert.equal(card().dataset.state, 'open', 'kept, not drawn while hidden');
        r.setHidden(false);
        assert.equal(card().dataset.state, 'answered', 'shown, the phone\'s answer is there at once');
        await press(0);
        await new Promise(resolve => setTimeout(resolve, 800));
        assert.deepEqual([host.detailReads, host.posts.length], [0, 0], 'an answered card takes no press');
    });

    // The owner's choice, through a real return on a live socket (a system Hide, or an ordinary blur behind another
    // window) after the phone answered or closed the question with no frame reaching this window: the words typed keep
    // their focus and nothing is read before a press; the press reads the question first. Settled on the phone, the card
    // shows that and nothing is sent; still open, the press is sent once with its words.
    for (const [how, away, back] of RETURNS) for (const elsewhere of ['answered', 'closed', '']) test(`${room}: a press after the window was ${
        how} reads its question first (${elsewhere ? `${elsewhere} on the phone, no frame here` : 'still open'})`, async (t) => {
        const { r, host, answer, card, press, settles } = quizRoom(t, chatId);
        await until(() => r.reads.length === 1);
        await quiet();
        const field = card().querySelector('.chat-quiz-comment');
        field.focus();
        field.value = 'Ship it';
        t.after(r.hold('newest'));  // this case exercises the press before return history can confirm it
        away(r);
        if (elsewhere === 'answered') answer(1);
        if (elsewhere === 'closed') host.quiz = { ...host.quiz, state: 'closed', closed_reason: 'Not needed.' };
        back(r);
        await quiet();
        assert.deepEqual([host.detailReads, field.disabled, field.readOnly === true, field.value, globalThis.document.activeElement === field],
            [0, false, false, 'Ship it', true], 'nothing read; the words and their focus kept');
        await press(0);
        assert.equal(host.detailReads, 1, 'the press reads its question once');
        if (elsewhere === 'closed') {
            await quiet();
            return assert.deepEqual([card().dataset.state, host.posts.length], ['closed', 0], 'a closed question sends nothing');
        }
        await settles(elsewhere === 'answered');
        if (!elsewhere) assert.equal(host.posts[0].comment, 'Ship it');
    });

    // A read that fails (the host busy) sends nothing: the words return to their field, editable, with a note saying so,
    // and the next press reads again and is sent once.
    test(`${room}: a press whose question read fails sends nothing and keeps its words; the next press is sent once`, async (t) => {
        const { r, host, card, note, press } = quizRoom(t, chatId);
        await until(() => r.reads.length === 1);
        await quiet();
        const field = card().querySelector('.chat-quiz-comment');
        field.value = 'Ship it';
        r.setHidden(true);
        r.setHidden(false);
        host.fail = 1;
        await press(0);
        assert.deepEqual([host.detailReads, host.posts.length, card().dataset.state, field.readOnly === true, field.value],
            [1, 0, 'open', false, 'Ship it'], 'nothing sent; the words kept and editable');
        assert.match(note(), /^Not sent: the question could not be checked/);
        await press(0);
        assert.deepEqual([host.detailReads, host.posts.length, host.posts[0]?.comment, card().dataset.state], [2, 1, 'Ship it', 'answered']);
    });

    // A read that stalls sends nothing once its bound passes (shortened here), nor does its late open record.
    test(`${room}: a press whose question read stalls sends nothing; a fresh press uses its late record without repeating the read`, async (t) => {
        const realTimeout = globalThis.setTimeout;
        globalThis.setTimeout = (fn, ms, ...rest) => realTimeout(fn, ms === 15000 ? 40 : ms, ...rest);
        t.after(() => { globalThis.setTimeout = realTimeout; });
        const { r, host, card, press, hold } = quizRoom(t, chatId);
        await until(() => r.reads.length === 1);
        await quiet();
        r.setHidden(true);
        r.setHidden(false);
        const open = hold();
        await press(0);
        await new Promise(resolve => realTimeout(resolve, 150));
        assert.deepEqual([host.detailReads, host.posts.length, card().dataset.state], [1, 0, 'open'], 'past its bound, nothing sent');
        open(); host.gate = null;
        await quiet();
        assert.equal(host.posts.length, 0, 'its late open record sends nothing');
        const field = card().querySelector('.chat-quiz-comment');
        assert.equal(field.readOnly, false, 'the unsent answer is editable');
        field.value = 'A deliberate second choice';
        await press(1);
        assert.deepEqual([host.detailReads, host.posts.length, host.posts[0]?.comment, host.quiz.answered_index],
            [1, 1, 'A deliberate second choice', 1]);
    });

    // An answer that never reached the host, then its one Retry while the question's read is held, within the bound or
    // past it (`slow`: shortened here): it waits in view and its late open record sends the same answer. The window's own
    // blur or hide ends it at once, whatever comes with the return, and so does a broken socket: the late record sends nothing.
    for (const slow of [false, true]) for (const [how, during, said] of [['', () => {}],
        ['a blur and focus', r => { r.setFocused(false); r.setFocused(true); }, /^Not sent again: you switched away /],
        ['a hide and show', r => { r.setHidden(true); r.setHidden(false); }, /^Not sent again: you switched away /],
        ['a socket break', r => r.disconnect(), /^Not sent again: question status could not be confirmed\. /]])
        test(`${room}: a Retry on a ${slow ? 'slow' : 'pending'} check ${how ? `ends with ${how}` : 'sends the same answer once'}`, async (t) => {
            const realTimeout = globalThis.setTimeout;
            if (slow) globalThis.setTimeout = (fn, ms, ...rest) => realTimeout(fn, ms === 15000 ? 40 : ms, ...rest);
            t.after(() => { globalThis.setTimeout = realTimeout; });
            const { r, host, card, note, press, hold } = quizRoom(t, chatId);
            await until(() => r.reads.length === 1);
            await quiet();
            card().querySelector('.chat-quiz-comment').value = 'Ship it';
            host.lose = 1;
            await press(0);
            assert.deepEqual([host.posts.length, card().dataset.submission], [1, 'unknown']);
            const open = hold();
            card().querySelector('.chat-quiz-retry').click();
            await new Promise(resolve => realTimeout(resolve, 150));
            assert.equal(host.posts.length, 1);
            assert.match(note(), slow ? /^Still checking the question\./ : /^Checking that the question can still be answered/);
            during(r);
            if (how) assert.match(note(), said);
            open(); host.gate = null;
            await quiet();
            assert.equal(host.posts.length, how ? 1 : 2);
            if (how) return;
            assert.deepEqual(host.posts[1], host.posts[0], 'the same request with the same words');
            assert.equal(card().dataset.state, 'answered');
        });

    // A press checked after a look-away, then the owner glances at another window (or hides this one) while that check
    // is in flight: the glance cancels nothing. The check began after the press and the host keeps the first answer,
    // so an open question is sent once. A broken socket ends the check (`breaks` in chat_decision): nothing is sent.
    for (const [how, during] of [['a blur', r => r.setFocused(false)], ['a hide', r => { r.setHidden(true); r.setHidden(false); }],
        ['a socket break', r => r.disconnect()]])
        test(`${room}: ${how} while a press's question is checked ${how === 'a socket break' ? 'drops' : 'keeps'} that press`, async (t) => {
            const { r, host, card, press, hold } = quizRoom(t, chatId);
            await until(() => r.reads.length === 1);
            await quiet();
            r.setFocused(false); r.setFocused(true);
            const open = hold();
            await press(0);
            during(r);
            open(); host.gate = null;
            await quiet();
            if (how === 'a socket break') return assert.deepEqual([host.detailReads, host.posts.length], [1, 0], 'nothing sent');
            assert.deepEqual([host.detailReads, host.posts.length, card().dataset.state], [1, 1, 'answered'], 'sent once');
        });

    // Closing commits too: after a return it reads its question first, and one the phone answered closes nothing.
    test(`${room}: a close after the window was hidden reads its question first and closes nothing the phone answered`, async (t) => {
        const { r, host, answer, card } = quizRoom(t, chatId);
        await until(() => r.reads.length === 1);
        await quiet();
        r.setHidden(true);
        answer(1);
        r.setHidden(false);
        card().querySelector('.chat-quiz-close').click();
        await quiet();
        assert.deepEqual([host.detailReads, host.posts.length, card().dataset.state], [1, 0, 'answered']);
    });

    // Past its bound while hidden the room could not keep what came: shown, it returns as from away with one whole read
    // of the newest page, and its question's first press reads that question first.
    test(`${room}: a hidden window past its bound reads its page once on return, and a press reads its question first`, async (t) => {
        const { r, host, answer, press, hold, settles } = quizRoom(t, chatId);
        await until(() => r.reads.length === 1);
        await quiet();
        r.setHidden(true);
        for (let i = 0; i < 501; i += 1) r.rawWs.emit('chat', { type: 'chat', role: 'assistant', chat_id: chatId,
            content: `Flood ${i}`, ts: ts(2), task_id: 'root-2', root_task_id: 'root-2' });
        answer(1);
        r.setHidden(false);
        await until(() => r.reads.length === 2);
        assert.equal(host.detailReads, 0, 'no question is read before a press');
        const open = hold();
        await press(0);
        assert.deepEqual([host.detailReads, host.posts.length], [1, 0], 'the press waits for its question\'s read');
        open(); host.gate = null;
        await settles(true);
        await new Promise(resolve => setTimeout(resolve, 1100));
        assert.equal(r.reads.length, 2, 'one whole read, with no quiet one after it');
        assert.deepEqual([r.reads[1].mode, r.reads[1].reason], ['newest', 'resume']);
        assert.equal(host.detailReads, 1);
    });

    // Finish the new history read before pressing. Its request is newer than leaving either way, but only a page
    // that read the current quiz block can confirm an open form; rereading the stored ask is not confirmation.
    for (const outcome of ['stored open', 'closed on the phone', 'current open']) test(`${room}: away and back with ${outcome}`, async (t) => {
        let now = Date.now();
        t.mock.method(Date, 'now', () => ++now);
        const current = outcome === 'current open', closed = outcome === 'closed on the phone';
        const { r, host, card, press, hold, settles } = quizRoom(t, chatId, { live: current });
        await until(() => r.instance.hasPaintedHistory());
        const field = card().querySelector('.chat-quiz-comment');
        field.value = 'Ship it';
        r.instance.leave(); r.ws.pause();
        if (closed) host.quiz = { ...host.quiz, state: 'closed', closed_reason: 'Closed on the phone.' };
        const marker = 'The return history reached this window';
        r.rows.push({ role: 'assistant', chat_id: chatId, text: marker, content: marker, ts: ts(2),
            history_id: 'chat:2', history_position: { source: 'chat', offset: 2 } });
        r.instance.stay(); r.ws.resume();
        await until(() => r.shown().includes('chat:2'));
        assert.deepEqual([host.detailReads, host.posts.length, card().dataset.state, field.value], [0, 0, 'open', 'Ship it']);
        const open = hold();
        await press(0);
        assert.deepEqual([host.detailReads, host.posts.length], current ? [0, 1] : [1, 0], 'only a current open record lets the press skip the detail read');
        if (!current) assert.equal(field.value, 'Ship it', 'the draft survives while the press is being checked');
        open(); host.gate = null;
        if (closed) {
            await until(() => card().dataset.state === 'closed');
            assert.equal(host.posts.length, 0, 'a closed question sends nothing');
        } else {
            await settles(false);
            assert.equal(host.posts[0].comment, 'Ship it');
        }
    });
}

// A real reconnect while the window is hidden, in ws.js's order: the new socket opens before it names its profile, whose
// frame comes first on it. Shown, the room reads the newest page whole once, with no quiet read after it, and its
// question's first press reads that question first. (Main's own close withholds its forms until its census reads them,
// covered with the census.)
for (const elsewhere of [true, false]) test(`a Project reconnected while hidden reads its page once on return, and a press reads its question first (${
    elsewhere ? 'answered on the phone meanwhile' : 'still open'})`, async (t) => {
    const { r, host, answer, press, hold, settles } = quizRoom(t, 2);
    await until(() => r.reads.length === 1);
    await quiet();
    let scope = PREVIEW_SCOPE;
    r.rawWs.servingProfileScope = () => scope;
    r.setHidden(true);
    r.disconnect();
    if (elsewhere) answer(1);  // the phone, during the outage: no frame reaches this window
    r.rawWs.ws = { readyState: 0 };
    scope = '';
    r.reconnect();
    scope = PREVIEW_SCOPE;
    r.rawWs.emit('connection_profile', { type: 'connection_profile', profile_scope: PREVIEW_SCOPE });
    await quiet();
    assert.deepEqual([r.reads.length, host.detailReads], [1, 0], 'hidden, it reads nothing');
    r.setHidden(false);
    await until(() => r.reads.length === 2);
    assert.equal(host.detailReads, 0, 'no question is read before a press');
    const open = hold();
    await press(0);
    assert.deepEqual([host.detailReads, host.posts.length], [1, 0], 'the press waits for its question\'s read');
    open(); host.gate = null;
    await settles(elsewhere);
    await new Promise(resolve => setTimeout(resolve, 1100));
    assert.equal(r.reads.length, 2, 'one whole read, with no quiet one after it');
    assert.deepEqual([r.reads[1].mode, r.reads[1].reason], ['newest', 'reconnect']);
    assert.equal(host.detailReads, 1);
});

// A question that came while the window was hidden is drawn from its kept frame on return, as of the look that ended: the
// phone may have answered it with no frame here, so its first press reads it first.
test('a question kept while the window was hidden reads its owner at its first press', async (t) => {
    const { r, host, frame, answer, card, press } = quizRoom(t, 2, { asked: false });
    await until(() => r.reads.length === 1);
    await quiet();
    r.setHidden(true);
    r.rawWs.emit('quiz', { ...frame, type: 'quiz' });
    answer(1);
    r.setHidden(false);
    await quiet();
    assert.deepEqual([card()?.dataset.state, host.detailReads], ['open', 0], 'drawn at once from its kept frame');
    await press(0);
    assert.deepEqual([host.detailReads, host.posts.length, card().dataset.state], [1, 0, 'answered']);
});

// A Project's form stays usable while its socket is down, but what it shows may be old: a press reads its question first.
test('a Project press while its socket is down reads its question first', async (t) => {
    const { r, host, answer, card, press } = quizRoom(t, 2);
    await until(() => r.reads.length === 1);
    await quiet();
    r.disconnect();
    answer(1);
    await press(0);
    assert.deepEqual([host.detailReads, host.posts.length, card().dataset.state], [1, 0, 'answered']);
});

// A room mounted in a hidden window is live but reads no state until shown. One that leaves before then lets that wait
// go: nothing it owed reads later by itself; back and shown, it reads once.
test('a room mounted hidden that leaves before it is shown keeps no state read waiting', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 2, hidden: true });
    await until(() => r.reads.length === 1);
    await quiet();
    const before = r.stateReads();
    r.instance.leave(); r.ws.pause();
    r.setHidden(false);
    await quiet();
    assert.equal(r.stateReads(), before, 'away, it reads no state when the window is shown');
    r.instance.stay(); r.ws.resume();
    await quiet();
    assert.equal(r.stateReads(), before + 1, 'back, its return reads the state once');
    r.setHidden(true);
    r.setHidden(false);
    await quiet();
    assert.equal(r.stateReads(), before + 1, 'no read it owed before it left comes later');
});

// Mounted in a window already hidden (no visibilitychange), the room keeps its own frames undrawn; shown, they are
// drawn at once. A Project back from away while still hidden also keeps its return's open with those frames.
for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) test(`${room} mounted${chatId === 2 ? ' or back' : ''} in a hidden window keeps its frames until shown`, async (t) => {
    const r = makeReconnectRoom(t, { chatId, hidden: true });
    await until(() => r.reads.length === 1);
    await quiet();
    const address = n => `row:${chatId}@${ts(n)}#00000000000${n}`;
    const holding = word => r.messages.querySelectorAll('.chat-bubble').filter(node => node.innerHTML.includes(word));
    const answer = (n, content) => r.rawWs.emit('chat', { role: 'assistant', chat_id: chatId, content, ts: ts(n),
        row_address: address(n), task_id: `root-${n}`, root_task_id: `root-${n}` });
    assert.equal(r.ws.holding, true, 'mounted hidden, it holds');
    answer(2, 'Said while mounted hidden');
    await quiet();
    assert.equal(holding('Said while mounted hidden').length, 0, 'kept, not drawn');
    let release = r.hold('newest');
    r.setHidden(false);
    assert.equal(holding('Said while mounted hidden').length, 1, 'shown, drawn before any read');
    release();
    await new Promise(resolve => setTimeout(resolve, 1100));
    if (chatId === 1) return;  // Main's covered/hidden interleavings are exercised through real retirement above.
    const reads = r.reads.length;
    r.setHidden(true);
    r.instance.leave(); r.ws.pause();
    assert.equal(r.ws.holding, false, 'away, it keeps nothing');
    r.instance.stay(); r.ws.resume();
    answer(3, 'Said while back but hidden');
    await new Promise(resolve => setTimeout(resolve, 800));
    assert.deepEqual([r.ws.holding, r.reads.length, holding('Said while back but hidden').length], [true, reads, 0],
        'back while hidden: its open and frames wait, nothing read');
    release = r.hold('newest');
    r.setHidden(false);
    assert.equal(holding('Said while back but hidden').length, 1, 'shown, drawn before its read');
    await until(() => r.reads.length === reads + 1);
    assert.equal(r.reads.at(-1).mode, 'newest');
    release();
    await quiet();
});

// A press whose question read is still out when the owner leaves the room (another room chosen, the window still
// focused) sends nothing, whatever the read then finds; back, a fresh press reads again and sends once if still open.
for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) for (const elsewhere of [true, false]) test(`${room}: a press whose read outlives a leave sends nothing (${
    elsewhere ? 'answered on another client meanwhile' : 'still open'})`, async (t) => {
    const { r, host, answer, card, press, hold } = quizRoom(t, chatId, { live: true });  // its focus's read may land after
    await until(() => r.reads.length === 1);
    await quiet();
    r.setFocused(false); r.setFocused(true);
    const open = hold();
    await press(0);
    r.instance.leave(); r.ws.pause();
    if (elsewhere) answer(1);
    open(); host.gate = null;
    await quiet();
    assert.deepEqual([host.detailReads, host.posts.length], [1, 0], 'a check its leave ended sends nothing');
    r.instance.stay(); r.ws.resume();
    await quiet();
    if (card().dataset.state === 'open') await press(0);
    await quiet();
    assert.deepEqual([host.posts.length, host.quiz.answered_index], elsewhere ? [0, 1] : [1, 0]);
});

const pause = ms => new Promise(resolve => setTimeout(resolve, ms));

// A card a history read drew is trusted from when that read began: one begun before a look-away and answered after it
// proves nothing about the return, so the first press reads its question (Astra, RC2: it was trusted from its drawing).
for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) test(`${room}: a card drawn by a read begun before a look-away reads its question at the press`, async (t) => {
    let now = Date.now();
    t.mock.method(Date, 'now', () => ++now);
    const { r, host, frame, card, press, hold, settles } = quizRoom(t, chatId, { asked: false });
    await until(() => r.reads.length === 1);
    await quiet();
    r.rows.push({ ...frame, quiz: { ...frame.quiz, state_verified: true }, history_id: 'chat:2', history_position: { source: 'chat', offset: 2 } });
    const release = r.hold('after');
    const reading = r.instance.refreshHistory({ revision: 2 });
    await until(() => r.reads.some(read => read.mode === 'after'));
    // Focus also requests a fresh page. Only the pre-blur reply has arrived at this press.
    t.after(r.hold('newest'));
    r.setFocused(false); r.setFocused(true);
    release();
    await reading;
    await quiet();
    assert.ok(card(), 'drawn');
    assert.equal(host.detailReads, 0);
    const open = hold();
    await press(0);
    assert.deepEqual([host.detailReads, host.posts.length], [1, 0], 'the press reads its question first');
    open(); host.gate = null;
    await settles(false);
});

// The owner's own desktop: the window stays on screen behind another app's, so only its focus goes. What came meanwhile
// was drawn live, a correction in its place, so the focus asks for nothing. A newest read that failed is asked again by
// the next return, whichever ends the look-away, once for a blur and a hide of one; focus moving into a frame of this
// page is no look-away.
for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) test(`${room}: focus back asks for nothing, a failed newest read for one whole page`, async (t) => {
    const first = `row:${chatId}@${ts(1)}#000000000001`;
    const r = makeReconnectRoom(t, { chatId, afterCursor: false, initialRows: [{ role: 'assistant', chat_id: chatId, text: 'First words',
        content: 'First words', ts: ts(1), history_id: 'chat:1', history_position: { source: 'chat', offset: 1 }, row_address: first,
        task_id: 'root-1', root_task_id: 'root-1' }] });
    await until(() => r.reads.length === 1);
    await quiet();
    const holding = word => r.messages.querySelectorAll('.chat-bubble').filter(node => node.querySelector('.message')?.innerHTML.includes(word));
    const latest = r.instance.page.querySelector('.chat-scroll-bottom-btn');
    const asked = from => r.reads.slice(from).map(({ mode, reason }) => [mode, reason]);
    r.setFocused(false);
    const corrected = { role: 'assistant', chat_id: chatId, content: 'Corrected words', ts: ts(2), row_address: `row:${chatId}@${ts(2)}#000000000002`,
        version_of: { address: first, version: 2 }, task_id: 'root-1', root_task_id: 'root-1' };
    r.rows.push({ ...corrected, text: corrected.content, history_id: 'chat:2', history_position: { source: 'chat', offset: 2 } });
    r.rawWs.emit('chat', corrected);
    r.setFocused(true);
    await pause(1100);
    assert.deepEqual([holding('Corrected words').length, holding('First words').length], [1, 0], 'the correction, in its place');
    assert.equal(r.reads.length, 1, 'nothing was missed, so nothing is asked');

    for (const [how, returns] of [['a blur and a hide', () => { r.setFocused(false); r.setHidden(true); r.setHidden(false); r.setFocused(true); }],
        ['an app switch from an inner frame', () => {
            globalThis.document.activeElement = { tagName: 'IFRAME' };
            r.setFocused(false); r.setFocused(true);
        }]]) {
        r.failNextHistory();
        const read = r.reads.length;
        await r.instance.refreshHistory({ revision: 2 });
        assert.deepEqual(asked(read), [['newest', 'read_receipt']], `${how}: the read that failed`);
        returns();
        if (how !== 'a blur and a hide') {
            await quiet();
            assert.equal(r.reads.length, read + 1, 'focus into a frame of this page reads nothing');
            r.setFocused(false);
            await quiet();
            r.setFocused(true);
        }
        await pause(1100);
        assert.deepEqual(asked(read + 1), [['newest', 'resume']], `${how}: asked again, once`);
        assert.notEqual(r.status(), 'Updating…', 'quiet');
        assert.notEqual(latest.getAttribute('aria-label'), 'Retry loading latest messages');
        assert.ok(!r.mount.innerHTML.includes('Retry loading messages'), 'no Retry is left');
    }
    globalThis.document.activeElement = null;
    const healed = r.reads.length;
    r.setHidden(true); r.setHidden(false);
    await pause(1100);
    assert.equal(r.reads.length, healed, 'healed, the next return asks for nothing');

    for (const fails of [false, true]) {
        r.failNextHistory();
        const from = r.reads.length;
        await r.instance.refreshHistory({ revision: 2 });
        if (fails) r.failNextHistory();
        const onItsWay = r.hold('newest');
        r.setHidden(true); r.setHidden(false);
        await until(() => r.reads.length === from + 2);
        r.setFocused(false); r.setFocused(true);
        await quiet();
        assert.equal(r.reads.length, from + 2, 'a return while the newest page is on its way asks for no second one');
        onItsWay();
        await pause(1100);
        assert.equal(r.reads.length, from + (fails ? 3 : 2), 'only one that fails is read again');
        assert.ok(!r.mount.innerHTML.includes('Retry loading messages'));
    }

    // Silent past its beat, the socket may be dead though it says open: what it did not bring is not known to be nothing.
    const missed = r.reads.length;
    r.setHeard(false);
    r.setHidden(true);
    r.pushAssistant(3);
    r.setHidden(false);
    await pause(1100);
    assert.deepEqual([asked(missed), r.shown().includes('chat:3')], [[['newest', 'resume']], true]);
    assert.notEqual(r.status(), 'Updating…', 'quiet: no gap is known');
    r.setHeard(true);
    r.setHidden(true); r.setHidden(false);
    await pause(1100);
    assert.equal(r.reads.length, missed + 1, 'heard, the next return asks for nothing');
});

// The opening page is still out when the reader looks away and back: the return asks for no second one, and for one more
// if that page fails, or the room stays empty behind its Retry with nobody left to ask.
for (const [how, away, back] of RETURNS) test(`Main: the opening page fails after ${how}, and the return reads it again`, async (t) => {
    const r = makeReconnectRoom(t, { chatId: 1 });
    r.failNextHistory();
    const release = r.hold('newest');
    await until(() => r.reads.length === 1);
    away(r); await quiet(); back(r); await quiet();
    assert.equal(r.reads.length, 1);
    release();
    await until(() => r.instance.hasPaintedHistory());
    await pause(1100);
    assert.deepEqual([r.reads.length, r.shown()], [2, ['chat:1']]);
});

test('Main: after a return the state snapshot that names an unread revision asks for its one cheap read', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 1 });
    await until(() => r.instance.hasPaintedHistory());
    const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8');
    const functions = ['mainOnScreen', 'observeMainRevision', 'mergeMainSeenRevision', 'markMainViewed', 'acknowledgeMainAfterPaint']
        .map(name => source.match(new RegExp(`^(?:async )?function ${name}\\([^\\n]*\\{[\\s\\S]*?^}`, 'm'))[0]);
    const posts = [], state = { activePage: 'chat', mainVisibleRevision: 1, mainSeenRevision: 1, mainSeenLoaded: true };
    const takeState = vm.runInNewContext(`let mainOpening = false, mainPaintRequest = null, mainBaselineRevision = 1;\n${functions.join('\n')}\nobserveMainRevision`, {
        state, navState: { activeProjectId: null }, document, mainChat: r.instance, console,
        noteReadAhead() {}, refreshSharedProjectSeen() {}, updateUnreadBadge() {}, ownerReads: () => true,
        mainUnreadCount: () => state.mainVisibleRevision - state.mainSeenRevision,
        fetchJson: async (_url, init) => { const body = JSON.parse(init.body); posts.push(body.main_seen_revision); return body; },
    });
    r.instance.page.querySelector('.chat-page-header').getBoundingClientRect = () => ({  // clear of the newest row
        top: -40, bottom: 0, height: 40, left: 0, right: 100, width: 100 });
    r.setHidden(true);
    r.pushAssistant(2, { row_address: `row:1@${ts(2)}#aa0000000002` });
    r.rawWs.emit('chat', { ...r.rows.at(-1), history_id: undefined, history_position: undefined });
    takeState(2);  // the server can say it was saved while this window is hidden
    assert.deepEqual(posts, []);
    const held = r.reads.length;
    r.setHidden(false);
    assert.ok(r.messages.children.some(row => row.innerHTML.includes('msg 2')), 'already drawn before state or history answers');
    takeState(2);  // the show’s /api/state answer offers the receipt independently
    await pause(850);
    assert.deepEqual(posts, [2], JSON.stringify(r.reads));
    assert.deepEqual(r.reads.slice(held).map(({ mode, reason }) => [mode, reason]),
        [['after', 'read_receipt']], 'the cheap confirmation alone');
});

// ↓ from a passage of old history that failed is a newest read that failed: the return asks for the present again.
test('Main: a failed ↓ is asked again by the return, once', async (t) => {
    const old = { role: 'assistant', chat_id: 1, text: 'Old words', content: 'Old words', ts: ts(0), history_id: 'chat:0',
        history_position: { source: 'chat', offset: 0 }, row_address: `row:1@${ts(0)}#000000000000` };
    const r = makeReconnectRoom(t, { chatId: 1, around: () => ({ ok: true, status: 200, json: async () => ({ profile_scope: PREVIEW_SCOPE,
        messages: [old], progress: [], has_more: false, page_cursor: 'around:1', next_cursor: null, after_cursor: null,
        window: { complete: false, truncated_by: ['page'] }, coverage: null, anchor: { state: 'found', history_id: 'chat:0' } }) }) });
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    await r.instance.revealSource(old.row_address);
    const latest = r.instance.page.querySelector('.chat-scroll-bottom-btn');
    r.failNextHistory();
    latest.click();
    await until(() => latest.getAttribute('aria-label') === 'Retry loading latest messages');
    const failed = r.reads.length;
    r.setFocused(false); r.setFocused(true);
    await pause(1100);
    assert.deepEqual(r.reads.slice(failed).map(({ mode, reason }) => [mode, reason]), [['newest', 'resume']]);
    assert.notEqual(latest.getAttribute('aria-label'), 'Retry loading latest messages');
    r.setFocused(false); r.setFocused(true);
    await pause(1100);
    assert.equal(r.reads.length, failed + 1, 'healed, the next return asks for nothing');
});

// An old final with no key of its own, kept while hidden and drawn on return, may come again (a redelivery): it is the
// row already shown and ends no turn sent since (Astra, RC2: it cleared that send's Sending before dedupe).
for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) test(`${room}: an old final delivered again after a return ends no later send`, async (t) => {
    const r = makeReconnectRoom(t, { chatId });
    await until(() => r.reads.length === 1);
    await quiet();
    const final = { type: 'chat', role: 'assistant', chat_id: chatId, content: 'Old final', ts: ts(3),
        row_address: `row:${chatId}@${ts(3)}#000000000003` };
    r.setHidden(true);
    r.rawWs.emit('chat', final);
    r.setHidden(false);
    await quiet();
    r.send('A new question');
    await quiet();
    const sending = r.status();
    r.rawWs.emit('chat', final);
    await quiet();
    assert.equal(r.status(), sending, 'the new send keeps its state');
    assert.equal(r.messages.querySelectorAll('.chat-bubble').filter(node => node.innerHTML.includes('Old final')).length, 1);
});

test('Main: re-delivering the same stored final before its text correction does not end a new send', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 1 });
    await until(() => r.instance.hasPaintedHistory());
    const stem = `row:1@${ts(2)}#`;
    const revised = { role: 'assistant', stored_history_id: 'chat:2', row_address: `${stem}aaaa00000002`, text: 'Revised reply' };
    r.pushAssistant(2, revised);
    await r.instance.refreshHistory({ revision: 2 });
    await quiet();
    const bubbles = () => r.messages.querySelectorAll('.chat-bubble').filter(n => n.dataset.rowAddress?.startsWith(stem));
    assert.deepEqual(bubbles().map(n => n.dataset.rowAddress), [revised.row_address]);
    r.send('Next question'); await quiet();
    const sending = r.status();
    const old = { ...r.rows.at(-1), history_id: undefined, row_address: `${stem}bbbb00000002`, content: 'Old reply' };
    r.rawWs.emit('chat', old); await quiet();
    assert.equal(r.status(), sending);
    assert.equal(bubbles().length, 1);
    r.rawWs.emit('chat', { ...old, stored_history_id: 'chat:3', row_address: `${stem}cccc00000002`, content: revised.text });
    await quiet();
    assert.notEqual(r.status(), sending, 'a different append, even at the same time and with equal text, can end the turn');
    assert.equal(bubbles().length, 2);
});

for (const chatId of [1, 2]) test(`room ${chatId}: hidden routing receipts only count if the room can apply them`, async (t) => {
    const r = makeReconnectRoom(t, { chatId });
    await until(() => r.instance.hasPaintedHistory());
    const owner = (id, source, at) => ({ role: 'user', chat_id: source, client_message_id: id,
        row_address: `row:${source}@${ts(at)}#abcd0000000${at}`, ts: ts(at), content: `Owner ${id}` });
    const mounted = owner('already-shown', 8, 2);
    const justArrived = owner('received-during-hide', chatId, 3);
    if (chatId === 2) r.rawWs.emit('chat', { ...mounted, also_rooms: [chatId] });
    const ack = (row, target) => r.rawWs.emit('message_annotation', { annotation_type: 'routing_ack',
        chat_id: row.chat_id, client_message_id: row.client_message_id, source_row_address: row.row_address,
        ...(chatId === 1 && row.chat_id !== 1 ? { project_thread: true } : {}),
        status: 'scheduled', action: 'promote_chat_to_task', target });
    const note = id => r.messages.querySelectorAll('.chat-bubble').find(n => n.dataset.clientMessageId === id)
        ?.querySelector('.msg-routing-annotation');
    t.after(r.hold('newest'));
    r.setHidden(true);
    r.rawWs.emit('chat', justArrived);
    ack(justArrived, 'new-target');
    ack(mounted, 'mounted-target');  // a Project can apply a foreign ack to its exact mounted row
    for (let i = 0; i < 501; i += 1) ack(owner(`foreign-${i}`, 9, 4), `other-target-${i}`);
    r.rawWs.emit('chat', { role: 'assistant', chat_id: chatId, content: 'Ready before history', ts: ts(5) });
    r.setHidden(false);
    assert.ok(note(justArrived.client_message_id), 'the addressed owner row and its ack from this hold are painted together');
    if (chatId === 2) assert.ok(note(mounted.client_message_id));
    assert.ok(r.messages.children.some(node => node.innerHTML.includes('Ready before history')));
    // The quiet read can start in this turn; its result is held back until after these assertions.
});

// The picker "where to send these words" comes live, over a page asked for before it: that page's row knows of no route
// yet and takes nothing away. A page asked for after it does.
for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) test(`${room}: a page older than a live routing receipt leaves its picker`, async (t) => {
    const r = makeReconnectRoom(t, { chatId });
    await until(() => r.instance.hasPaintedHistory());
    const cmid = r.send('Where to?');
    const address = `row:${chatId}@${ts(2)}#abcd00000002`;
    r.pushUser(cmid, 'Where to?', 2, { row_address: address });
    r.rawWs.emit('chat', { ...r.rows.at(-1), history_id: undefined, history_position: undefined });
    const picker = () => r.messages.querySelector('.chat-routing-card');
    const older = r.hold('newest');
    r.setHeard(false); r.setHidden(true); r.setHidden(false); r.setHeard(true);
    await until(() => r.reads.length === 2);
    const receipt = { annotation_type: 'routing_ack', chat_id: chatId, client_message_id: cmid, source_row_address: address,
        status: 'needs_manual_target', routing_token: 'route-token', options: [{ label: 'Main' }, { label: 'Project' }] };
    r.rawWs.emit('message_annotation', receipt);
    const shown = picker();
    assert.ok(shown, 'the choice is offered');
    older(); await quiet();
    assert.equal(picker(), shown, 'the older page leaves it');
    r.rows[r.rows.length - 1] = { ...r.rows.at(-1), chat_annotation: { ...receipt, status: 'routed', action: 'route_to_project', target_label: 'Garden' } };
    r.setHeard(false); r.setHidden(true); r.setHidden(false);
    await until(() => !picker());
    assert.match(r.messages.querySelector('.msg-routing-annotation').textContent, /Routed to project/);
});

// A text revision changes the address digest, not the append's physical identity. A different row at the same
// timestamp keeps its own identity. The revised text owns the original node, even across a repeat of the first frame.
for (const hidden of [true, false]) test(`Main: a host notice corrected before its first read keeps one node (${hidden ? 'hidden' : 'shown'})`, async (t) => {
    const r = makeReconnectRoom(t, { chatId: 1 });
    await until(() => r.reads.length === 1);
    await quiet();
    const notice = { role: 'system', system_type: 'host_notice', chat_id: 1, ts: ts(4), row_address: `row:1@${ts(4)}#000000000004`,
        stored_history_id: 'chat:2', content: 'Notice, first words' };
    const neighbour = { ...notice, row_address: `row:1@${ts(4)}#000000000006`, stored_history_id: 'chat:3', content: 'Different notice' };
    const replies = [5, 6].map(n => ({ role: 'assistant', chat_id: 1, content: 'Same reply', ts: ts(n), row_address: `row:1@${ts(n)}#00000000000${n}` }));
    if (hidden) r.setHidden(true); else r.setFocused(false);
    for (const frame of [notice, neighbour, ...replies]) r.rawWs.emit('chat', { type: 'chat', ...frame });
    [{ ...notice, row_address: `row:1@${ts(4)}#000000000005`, content: 'Notice, corrected' }, neighbour, ...replies].forEach((row, i) => r.rows.push({ ...row, text: row.content,
        history_id: `chat:${i + 2}`, history_position: { source: 'chat', offset: i + 2 } }));
    if (hidden) r.setHidden(false); else r.setFocused(true);
    const bubbles = () => r.messages.querySelectorAll('.chat-bubble');
    const [original] = bubbles().filter(node => node.dataset.rowAddress === notice.row_address);
    assert.ok(original, 'the unconfirmed live words are visible before HTTP');
    assert.equal(original.dataset.historyId, undefined, 'the live delivery has no read coverage');
    await r.instance.refreshHistory({ revision: r.rows.length });
    await quiet();
    assert.equal(r.reads.length, 2);
    r.rawWs.emit('chat', { type: 'chat', ...notice });
    const revised = `row:1@${ts(4)}#000000000005`;
    assert.equal(bubbles().find(node => node.dataset.rowAddress === revised), original);
    assert.match(original.querySelector(':scope > .message').innerHTML, /Notice, corrected/);
    assert.deepEqual(bubbles().filter(node => node.dataset.rowAddress?.startsWith(`row:1@${ts(4)}#`))
        .map(node => node.dataset.rowAddress), [revised, neighbour.row_address]);
    assert.equal(bubbles().filter(node => node.innerHTML.includes('Same reply')).length, 2);
});

// The page a room opens with may read a question before it is settled elsewhere and arrive after the news of it. A
// hidden window hears that news too, though no card is mounted yet to take it.
for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) for (const order of ['before', 'after'])
test(`${room}: a question closed elsewhere in a hidden window, ${order} its page lands, is shown closed`, async (t) => {
    const { r, host, card } = quizRoom(t, chatId);
    const opening = r.hold('newest');
    await until(() => r.reads.length === 1);
    r.setHidden(true);
    const close = () => r.rawWs.emit('quiz_state', { type: 'quiz_state', task_id: 't-q', quiz_id: 'q-1', state: 'closed', closed_reason: 'Not needed.' });
    if (order === 'before') close();
    opening(); await quiet();
    if (order === 'after') close();
    r.setHidden(false);
    await until(card);
    assert.equal(card().dataset.state, 'closed');
    assert.equal(host.detailReads, 0, 'no question is read for it');
});

// Carbon, RC2: a hidden window kept the host's echo of the owner's own send undrawn, and a close (or its bound) then
// dropped it; the reconnect's newest page no longer held that row, so the saved send said "Not confirmed as saved" and
// offered Send again. The echo settles the send the moment it comes; the row itself is drawn on return.
for (const [room, chatId] of [['Main', 1], ['a Project', 2]]) for (const how of ['a close', 'its bound']) {
    test(`${room}: a send saved while the window is hidden stays saved through ${how}`, async (t) => {
        const r = makeReconnectRoom(t, { chatId });
        await until(() => r.reads.length === 1);
        await quiet();
        const cmid = r.send('Saved while hidden');
        await quiet();
        const mine = () => r.messages.querySelectorAll('.chat-bubble').find(n => n.dataset.clientMessageId === cmid);
        const doubt = () => [mine()?.querySelector('[data-ingress-unconfirmed]') ? 'doubt' : '',
            ...(mine()?.querySelectorAll('[data-unconfirmed-action]') || []).map(b => b.dataset.unconfirmedAction)].filter(Boolean);
        r.setHidden(true);
        r.rawWs.emit('chat', { type: 'chat', role: 'user', chat_id: chatId, content: 'Saved while hidden', source: 'web',
            client_message_id: cmid, sender_session_id: mine().dataset.senderSessionId, ingress_accepted: true,
            ingress_dispatched: true, ts: ts(2), row_address: `row:${chatId}@${ts(2)}#0000000000a2` });
        if (how === 'a close') { r.disconnect(); r.reconnect(); }
        else for (let i = 0; i < 501; i += 1) r.rawWs.emit('chat', { type: 'chat', role: 'assistant', chat_id: chatId,
            content: `Flood ${i}`, ts: ts(3), task_id: 'root-3', root_task_id: 'root-3' });
        assert.deepEqual(doubt(), [], 'hidden: settled, no doubt');
        r.setHidden(false);  // its newest page does not hold the row
        await pause(1100);
        await quiet();
        assert.ok(mine(), 'the sent words stay');
        assert.deepEqual(doubt(), [], 'no "Not confirmed as saved", no Send again');
    });
}

// Main kept, while hidden, a Project question's pointer and then that question's answer on the phone: shown, it draws
// the pointer answered (Astra, RC2: the answer was not kept, its pointer standing open).
test('Main: a Project question pointer kept while hidden takes the answer kept after it', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 1 });
    await until(() => r.reads.length === 1);
    await quiet();
    r.setHidden(true);
    r.rawWs.emit('chat', { type: 'chat', role: 'system', system_type: 'project_question_pointer', chat_id: 1, task_id: 't-9',
        quiz_id: 'qz-9', project_id: 'p1', project_chat_id: 23, project_name: 'Storage', ts: ts(4), quiz_state: 'open',
        question: 'Merge now?', options: ['Yes', 'No'], row_address: `row:1@${ts(4)}#000000000004` });
    r.rawWs.emit('quiz_state', { type: 'quiz_state', task_id: 't-9', quiz_id: 'qz-9', state: 'answered', answered_index: 1 });
    r.setHidden(false);
    await quiet();
    const card = r.messages.querySelector('.chat-quiz-card');
    assert.ok(card, 'the pointer is drawn');
    assert.equal(card.dataset.state, 'answered');
});

test('late preferences expand displayed non-explicit child cards without re-reading and newest response wins', async (t) => {
    const prefResolvers = new Map();
    const nestedRows = [
        {
            role: 'assistant', chat_id: 2, is_progress: true, narration: true, task_id: 'parent1',
            text: 'Parent step', content: 'Parent step', ts: ts(1),
            history_id: 'progress:1', history_position: { source: 'progress', offset: 1 },
        },
        {
            role: 'assistant', chat_id: 2, is_progress: true, delegation_role: 'subagent',
            parent_task_id: 'parent1', subagent_task_id: 'child1', task_id: 'child1',
            subagent_role: 'researcher', subagent_event: 'running',
            text: 'Child 1 running', content: 'Child 1 running', ts: ts(2),
            history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
        },
        {
            role: 'assistant', chat_id: 2, is_progress: true, delegation_role: 'subagent',
            parent_task_id: 'parent1', subagent_task_id: 'child1', task_id: 'child1',
            subagent_role: 'researcher', narration: true,
            text: 'Child 1 note', content: 'Child 1 note', ts: ts(3),
            history_id: 'progress:3', history_position: { source: 'progress', offset: 3 },
        },
        {
            role: 'assistant', chat_id: 2, is_progress: true, delegation_role: 'subagent',
            parent_task_id: 'child1', subagent_task_id: 'grandchild1', task_id: 'grandchild1',
            subagent_role: 'verifier', subagent_event: 'completed', result: 'Verified',
            text: 'Grandchild done', content: 'Grandchild done', ts: ts(4),
            history_id: 'progress:4', history_position: { source: 'progress', offset: 4 },
        },
        {
            role: 'assistant', chat_id: 2, is_progress: true, delegation_role: 'subagent',
            parent_task_id: 'parent1', subagent_task_id: 'child2', task_id: 'child2',
            subagent_role: 'reviewer', subagent_event: 'running',
            text: 'Child 2 running', content: 'Child 2 running', ts: ts(5),
            history_id: 'progress:5', history_position: { source: 'progress', offset: 5 },
        },
    ];
    const r = makeReconnectRoom(t, {
        initialRows: nestedRows,
        onPreferences: (seq) => new Promise((resolve) => { prefResolvers.set(seq, resolve); }),
    });
    await until(() => r.reads.length === 1 && r.prefRequests() === 1);
    await quiet();

    // History paints immediately without waiting on preferences; subagent cards start collapsed.
    assert.equal(r.instance.hasPaintedHistory(), true);
    assert.deepEqual(r.reads.map((e) => e.mode), ['newest']);
    const parent1 = walkCard(r.messages, 'parent1');
    const child1 = walkCard(r.messages, 'child1');
    const grandchild1 = walkCard(r.messages, 'grandchild1');
    const child2 = walkCard(r.messages, 'child2');
    assert.ok(parent1 && child1 && grandchild1 && child2, 'all nested cards mounted from initial history');
    assert.equal(parent1.dataset.expanded, '0');
    assert.equal(child1.dataset.expanded, '0');
    assert.equal(grandchild1.dataset.expanded, '0');
    assert.equal(child2.dataset.expanded, '0');
    assert.equal(child1.querySelector('[data-live-disclosure]').getAttribute('aria-expanded'), 'false');
    assert.equal(child1.querySelector('[data-live-timeline]').children.length, 0, 'collapsed child defers timeline render');

    // Manual collapse on child2 before preferences return must be preserved.
    const child2Toggle = child2.querySelector('[data-live-disclosure]');
    child2Toggle.click();
    assert.equal(child2.dataset.expanded, '1');
    child2Toggle.click();
    assert.equal(child2.dataset.expanded, '0');

    // Delayed initial preferences arrive: non-explicit child & grandchild expand in place, no extra newest read.
    prefResolvers.get(1)({ nested_subagents_expanded: true });
    await quiet();
    assert.equal(parent1.dataset.expanded, '0', 'root card stays collapsed');
    assert.equal(child1.dataset.expanded, '1', 'child expands when delayed preferences arrive');
    assert.equal(grandchild1.dataset.expanded, '1', 'grandchild expands when delayed preferences arrive');
    assert.equal(child1.querySelector('[data-live-disclosure]').getAttribute('aria-expanded'), 'true');
    assert.equal(grandchild1.querySelector('[data-live-disclosure]').getAttribute('aria-expanded'), 'true');
    assert.ok(child1.querySelector('[data-live-timeline]').children.length > 0, 'expanding materializes deferred timeline');
    assert.equal(child2.dataset.expanded, '0', 'manual collapse survives arrived preferences');
    assert.equal(r.reads.length, 1, 'applying arrived preferences issues no extra history read');

    // Manual expansion on child2 must survive a later false preference; crossing responses honor the newest request.
    child2Toggle.click();
    assert.equal(child2.dataset.expanded, '1');

    r.disconnect();
    r.reconnect();
    await until(() => r.reads.length === 2 && r.prefRequests() === 2);
    r.disconnect();
    r.reconnect();
    await until(() => r.reads.length === 3 && r.prefRequests() === 3);
    await quiet();

    // Newer request #3 resolves first with false -> non-explicit children collapse; manual child2 stays expanded.
    prefResolvers.get(3)({ nested_subagents_expanded: false });
    await quiet();
    assert.equal(child1.dataset.expanded, '0');
    assert.equal(grandchild1.dataset.expanded, '0');
    assert.equal(child1.querySelector('[data-live-disclosure]').getAttribute('aria-expanded'), 'false');
    assert.equal(child2.dataset.expanded, '1', 'manual expansion survives false preference');

    // Older delayed request #2 resolves late with true -> ignored so newest request wins.
    prefResolvers.get(2)({ nested_subagents_expanded: true });
    await quiet();
    assert.equal(child1.dataset.expanded, '0', 'stale earlier preference response cannot overwrite newer one');
    assert.equal(grandchild1.dataset.expanded, '0', 'stale earlier preference response cannot overwrite newer one');
    assert.equal(child2.dataset.expanded, '1');
    assert.equal(r.reads.length, 3, 'preferences resolution issues no extra history reads');
});

test('createCatchUp wakes waiters on cancel/supersession and pager drops superseded or cancelled arrivals', async () => {
    // 1. createCatchUp waiter wake on supersession and cancellation.
    const catchUp = createCatchUp(() => {}, 50);
    catchUp.begin(() => true, new Promise(() => {}), 1, true);
    let current = true, wokeOnSupersede = false, reconnectingWoke = false;
    const settledWait = catchUp.settled(() => current).then(() => { wokeOnSupersede = true; });
    void catchUp.reconnecting.then(() => { reconnectingWoke = true; });
    current = false;
    catchUp.begin(() => true, new Promise(() => {}), 2, true);
    await settledWait;
    assert.equal(wokeOnSupersede, true, 'superseding begin wakes settled() immediately');
    assert.equal(reconnectingWoke, true, 'superseding begin wakes reconnecting waiters immediately');
    let cancelledWait = false;
    void catchUp.wait.then(() => { cancelledWait = true; });
    catchUp.cancel(2, true);
    await quiet(3);
    assert.equal(cancelledWait, true, 'cancel wakes wait immediately even when read promise never settles');
    assert.equal(catchUp.wait, null);
    assert.equal(catchUp.reconnecting, null);

    // 2. Pager cancelArrivals aborts in-flight + drops queued reads with 0 readNewest fallbacks.
    let newestCalls = 0, fetchCalls = 0, alive = true;
    const pager = createChatHistoryPager({
        fetchPage: (_cursor, { signal } = {}) => {
            fetchCalls += 1;
            return withSignal(new Promise(() => {}), signal);
        },
        applyPage() {},
        releasePage() {},
        readNewest: async () => { newestCalls += 1; return true; },
        canArrive: () => true,
        isAlive: () => true,
    });
    pager.acceptRecent({ messages: [], has_more: false, page_cursor: 'p0', after_cursor: 'after:1', window: { complete: true } });
    const first = pager.read({ current: () => alive, reason: 'read_receipt' });
    const second = pager.read({ current: () => alive, reason: 'read_receipt' });
    await quiet(3);
    alive = false;
    pager.cancelArrivals();
    assert.deepEqual(await Promise.all([first, second]), [false, false]);
    assert.equal(fetchCalls, 1);
    assert.equal(newestCalls, 0, 'cancelled arrivals never fall back to readNewest');

    // 3. Queued arrival whose caller became non-current starts 0 extra fetches when the in-flight read lands.
    let releaseFirst, secondAlive = true, seqCalls = 0, seqNewest = 0;
    const seqPager = createChatHistoryPager({
        fetchPage: () => {
            seqCalls += 1;
            return new Promise((resolve) => { releaseFirst = resolve; });
        },
        applyPage() {},
        releasePage() {},
        readNewest: async () => { seqNewest += 1; return true; },
        canArrive: () => true,
        isAlive: () => true,
    });
    seqPager.acceptRecent({ messages: [], has_more: false, page_cursor: 'p0', after_cursor: 'after:1', window: { complete: true } });
    const lead = seqPager.read({ current: () => true, reason: 'read_receipt' });
    const superseded = seqPager.read({ current: () => secondAlive, reason: 'read_receipt' });
    await quiet(3);
    secondAlive = false;
    releaseFirst({ messages: [], has_more: false, page_cursor: null, after_cursor: 'after:2', window: { complete: false, truncated_by: ['page'] } });
    assert.deepEqual(await Promise.all([lead, superseded]), [true, false]);
    assert.equal(seqCalls, 1, 'superseded queued caller starts no second after read');
    assert.equal(seqNewest, 0);
});

test('overlapping unread receipt avoids a second whole newest after reconnect heals unknown latest or omits after_cursor, while later revisions still read', async (t) => {
    // 1. Prior unknown latest_message healed by reconnect's fresh newest: overlapping receipt must not force a second whole newest.
    const r = makeReconnectRoom(t);
    r.setWindow({ complete: false, truncated_by: ['chat_malformed_jsonl'], latest_message: null });
    await until(() => r.reads.length === 1);
    await quiet();
    assert.equal((await r.instance.refreshHistory({ revision: 1 })).painted, false, 'unknown latest_message leaves revision uncovered');

    r.disconnect();
    r.pushAssistant(2);
    r.setWindow(null);  // source healed before reconnect
    const beforeHealed = r.reads.length;
    r.reconnect();
    const healed = await r.instance.refreshHistory({ revision: 2 });
    await until(() => r.shown().includes('chat:2'));
    await quiet();
    assert.deepEqual([healed.painted, healed.read], [true, true]);
    const healedReads = r.reads.slice(beforeHealed);
    assert.equal(healedReads.filter((e) => e.mode === 'newest').length, 1,
        'healed latest_unknown does not force a second whole newest');
    assert.deepEqual(healedReads.map(({ mode, reason, decision }) => ({ mode, reason, decision })), [
        { mode: 'newest', reason: 'reconnect', decision: 'explicit_whole' },
        { mode: 'after', reason: 'read_receipt', decision: '' },
    ]);

    // 2. Overlapping unread receipt begun before reconnect's HTTP snapshot when server omits after_cursor: no second whole newest.
    r.disconnect();
    r.setAfterCursor(false);
    r.pushAssistant(3);
    const beforeNoCursor = r.reads.length;
    r.reconnect();
    const noCursorReceipt = await r.instance.refreshHistory({ revision: 3 });
    await until(() => r.shown().includes('chat:3'));
    await quiet();
    assert.deepEqual([noCursorReceipt.painted, noCursorReceipt.read], [true, true]);
    assert.deepEqual(r.reads.slice(beforeNoCursor).map(({ mode, reason, decision }) => ({ mode, reason, decision })), [
        { mode: 'newest', reason: 'reconnect', decision: 'explicit_whole' },
    ], 'fresh reconnect HTTP snapshot begun after receipt satisfies it without a second whole newest');

    // 3. Unhealed unknown latest_message on a fresh reconnect begun after receipt: still no false ACK and no duplicate whole newest.
    r.disconnect();
    r.setWindow({ complete: false, truncated_by: ['chat_malformed_jsonl'], latest_message: null });
    const beforeStillUnknown = r.reads.length;
    r.reconnect();
    const stillUnknown = await r.instance.refreshHistory({ revision: 4 });
    await quiet();
    assert.equal(stillUnknown.painted, false, 'unhealed unknown latest_message grants no credit');
    assert.equal(r.reads.slice(beforeStillUnknown).filter((e) => e.mode === 'newest').length, 1,
        'unhealed reconnect snapshot begun after receipt does not immediately repeat whole newest');

    // 4. Control: a later revision arriving AFTER reconnect's HTTP snapshot already started on the wire MUST still be read.
    r.disconnect();
    r.setWindow(null);
    r.pushAssistant(4);
    const beforeLater = r.reads.length;
    const releaseReconnect = r.hold('newest');
    r.reconnect();
    await until(() => r.reads.length === beforeLater + 1);  // reconnect HTTP snapshot is now in flight with rows up to chat:4
    r.pushAssistant(5);  // revision 5 arrives after reconnect's snapshot started
    const laterPromise = r.instance.refreshHistory({ revision: 5 });
    releaseReconnect();
    const laterReceipt = await laterPromise;
    await quiet();
    assert.deepEqual([laterReceipt.painted, laterReceipt.read], [true, true]);
    assert.ok(r.shown().includes('chat:5'), 'later revision after reconnect request start is fetched before ACK');
    const laterReads = r.reads.slice(beforeLater);
    assert.equal(laterReads.filter((e) => e.mode === 'newest').length, 2,
        'without after_cursor, a later revision observed after reconnect newest began still reads newest');
});

function installCaptionTestEnv(t, feed) {
    const copied = [];
    const priorClipboard = Object.getOwnPropertyDescriptor(globalThis.navigator || {}, 'clipboard');
    Object.defineProperty(globalThis.navigator, 'clipboard', {
        configurable: true,
        value: { writeText: async (value) => { copied.push(String(value)); } },
    });
    const priorTextDesc = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'textContent');
    Object.defineProperty(ElementStub.prototype, 'textContent', {
        configurable: true,
        get() {
            const own = priorTextDesc.get.call(this);
            if (own) return own;
            if (this.classList?.contains('message')) {
                const raw = this._innerHTML
                    || /<div class="message[^"]*"[^>]*>([\s\S]*?)<\/div>/.exec(this.parentNode?._innerHTML || '')?.[1]
                    || '';
                return raw.replace(/<[^>]+>/g, '');
            }
            return '';
        },
        set(value) { priorTextDesc.set.call(this, value); },
    });
    const observers = new Set();
    const priorInsert = feed.insertBefore.bind(feed);
    feed.insertBefore = function (node, before) {
        const res = priorInsert(node, before);
        for (const cb of observers) cb();
        return res;
    };
    const doc = globalThis.document;
    const priorView = doc.defaultView;
    doc.defaultView = {
        MutationObserver: class {
            constructor(cb) { this.cb = cb; }
            observe(target) { if (target === feed) observers.add(this.cb); }
            disconnect() { observers.delete(this.cb); }
        },
    };
    t.after(() => {
        if (priorClipboard) Object.defineProperty(globalThis.navigator, 'clipboard', priorClipboard);
        else delete globalThis.navigator.clipboard;
        Object.defineProperty(ElementStub.prototype, 'textContent', priorTextDesc);
        feed.insertBefore = priorInsert;
        doc.defaultView = priorView;
    });
    return { copied };
}

test('revised live-call captions after a reconnect newest update words, row address, Copy, Share/action source, Reply, and folded call card in place without duplicating or touching unchanged rows', async (t) => {
    const callTask = 'call-t1';
    const initialRows = [
        { role: 'assistant', chat_id: 2, text: 'ordinary unchanged', content: 'ordinary unchanged', ts: ts(1),
            history_id: 'chat:1', history_position: { source: 'chat', offset: 1 }, row_address: `row:2@${ts(1)}#111111111111` },
        { role: 'system', chat_id: 2, system_type: 'call_open', source: 'live_call', client_message_id: 'call:c1:open', task_id: callTask,
            text: 'Call started. Engine: Realtime.', content: 'Call started. Engine: Realtime.', ts: ts(2),
            history_id: 'chat:2', history_position: { source: 'chat', offset: 2 }, row_address: `row:2@${ts(2)}#222222222222` },
        { role: 'user', chat_id: 2, source: 'live_call', client_message_id: 'call:c1:i1', task_id: callTask,
            text: 'draft owner', content: 'draft owner', ts: ts(3),
            history_id: 'chat:3', history_position: { source: 'chat', offset: 3 }, row_address: `row:2@${ts(3)}#aaaa00000001` },
        { role: 'assistant', chat_id: 2, source: 'live_call', system_type: 'model_narration', narration: true, markdown: true,
            spoken: { call_id: 'c1', item_id: 'i2' }, task_id: callTask,
            text: 'draft spoken', content: 'draft spoken', ts: ts(4),
            history_id: 'chat:4', history_position: { source: 'chat', offset: 4 }, row_address: `row:2@${ts(4)}#bbbb00000001` },
        { role: 'system', chat_id: 2, source: 'live_call', system_type: 'call_heard', task_id: callTask,
            text: 'Heard in the call: draft heard', content: 'Heard in the call: draft heard', ts: ts(5),
            history_id: 'chat:5', history_position: { source: 'chat', offset: 5 }, row_address: `row:2@${ts(5)}#cccc00000001` },
    ];
    const r = makeReconnectRoom(t, { initialRows });
    const { copied } = installCaptionTestEnv(t, r.messages);
    const cards = createCallCards({ feed: r.messages, doc: globalThis.document });
    t.after(() => cards.destroy());

    await until(() => r.shown().includes('chat:5'));
    await quiet();
    cards.scan();

    const byHistory = (id) => r.messages.children.filter((n) => n.dataset?.historyId === id);
    const ordinaryBefore = byHistory('chat:1')[0];
    const ownerBefore = byHistory('chat:3')[0];
    const spokenBefore = byHistory('chat:4')[0];
    const heardBefore = byHistory('chat:5')[0];
    assert.ok(ordinaryBefore && ownerBefore && spokenBefore && heardBefore);
    assert.equal(ownerBefore.classList.contains('call-folded'), true, 'call rows folded into call card');
    assert.deepEqual(
        r.messages.querySelector('.call-card').querySelectorAll('.call-line-text').map((n) => n.textContent),
        ['draft owner', 'draft spoken', 'Heard in the call: draft heard'],
        'initial folded call card shows the original captions before gap',
    );

    // Spy on ordinary unchanged bubble's .message innerHTML writes to ensure zero re-renders of ordinary rows.
    const ordinaryBody = ordinaryBefore.querySelector(':scope > .message');
    let ordinaryWrites = 0;
    const htmlDesc = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML');
    Object.defineProperty(ordinaryBody, 'innerHTML', {
        configurable: true,
        get() { return htmlDesc.get.call(this); },
        set(v) { ordinaryWrites += 1; htmlDesc.set.call(this, v); },
    });

    // Gap: all 3 live-call captions are revised via dialogue_store.revise_text (same history_id & ts, new text & #sha12).
    r.disconnect();
    r.rows[2] = { ...r.rows[2], text: 'corrected owner', content: 'corrected owner', row_address: `row:2@${ts(3)}#aaaa00000002` };
    r.rows[3] = { ...r.rows[3], text: 'corrected spoken', content: 'corrected spoken', row_address: `row:2@${ts(4)}#bbbb00000002` };
    r.rows[4] = { ...r.rows[4], text: 'Heard in the call: corrected heard', content: 'Heard in the call: corrected heard', row_address: `row:2@${ts(5)}#cccc00000002` };
    r.reconnect();
    await until(() => r.reads.length === 2);
    await quiet();

    // 1. Exact DOM node identity preserved, 0 duplicates, and ordinary unchanged bubble untouched.
    assert.deepEqual(byHistory('chat:1'), [ordinaryBefore]);
    assert.deepEqual(byHistory('chat:3'), [ownerBefore]);
    assert.deepEqual(byHistory('chat:4'), [spokenBefore]);
    assert.deepEqual(byHistory('chat:5'), [heardBefore]);
    assert.equal(ordinaryWrites, 0, 'unchanged ordinary bubble is never re-rendered');

    // 2. Words and rowAddress updated in place.
    assert.equal(ownerBefore.querySelector(':scope > .message').textContent, 'corrected owner');
    assert.equal(ownerBefore.dataset.rowAddress, `row:2@${ts(3)}#aaaa00000002`);
    assert.equal(spokenBefore.querySelector(':scope > .message').textContent, 'corrected spoken');
    assert.equal(spokenBefore.dataset.rowAddress, `row:2@${ts(4)}#bbbb00000002`);
    assert.equal(heardBefore.querySelector(':scope > .message').textContent, 'Heard in the call: corrected heard');
    assert.equal(heardBefore.dataset.rowAddress, `row:2@${ts(5)}#cccc00000002`);

    // 3. Copy uses the revised words for all 3 captions.
    ownerBefore.querySelector('.chat-message-copy').click();
    spokenBefore.querySelector('.chat-message-copy').click();
    heardBefore.querySelector('.chat-message-copy').click();
    await quiet();
    assert.deepEqual(copied, ['corrected owner', 'corrected spoken', 'Heard in the call: corrected heard']);

    // 4. Share / message actions source reflects the revised rowAddress and answerWords.
    const spokenActionRow = messageRow(spokenBefore);
    assert.equal(spokenActionRow.address, `row:2@${ts(4)}#bbbb00000002`);
    assert.equal(spokenActionRow.answerWords, 'corrected spoken');
    assert.equal(spokenActionRow.text, 'corrected spoken');

    // 5. Reply uses the revised rowAddress and revised snippet.
    spokenBefore.querySelector('.chat-message-reply').click();
    const replyStored = JSON.parse(globalThis.sessionStorage.getItem(`ouro_chat_reply:${PREVIEW_SCOPE}:2`));
    assert.equal(replyStored.address, `row:2@${ts(4)}#bbbb00000002`);
    assert.equal(replyStored.snippet, 'corrected spoken');

    // 6. Folded call card refreshed automatically via MutationObserver without manual scan().
    const cardTexts = r.messages.querySelector('.call-card').querySelectorAll('.call-line-text').map((n) => n.textContent);
    assert.deepEqual(cardTexts, ['corrected owner', 'corrected spoken', 'Heard in the call: corrected heard']);
});

test('live-call captions mounted from live frames before history reconcile in place after gap revision without duplicating, while normal owner echo adoption stays untouched', async (t) => {
    const r = makeReconnectRoom(t);
    const { copied } = installCaptionTestEnv(t, r.messages);
    await until(() => r.reads.length === 1);
    await quiet();

    const callTask = 'call-t2';
    // Live WS captions arrive before any history read sees them.
    r.rawWs.emit('chat', {
        chat_id: 2, role: 'user', source: 'live_call', client_message_id: 'call:c2:i1', task_id: callTask,
        content: 'live draft owner', ts: ts(2), row_address: `row:2@${ts(2)}#dddd00000001`,
    });
    r.rawWs.emit('chat', {
        chat_id: 2, role: 'assistant', source: 'live_call', system_type: 'model_narration', narration: true, markdown: true,
        spoken: { call_id: 'c2', item_id: 'i2' }, task_id: callTask,
        content: 'live draft spoken', ts: ts(3), row_address: `row:2@${ts(3)}#eeee00000001`,
    });
    r.rawWs.emit('chat', {
        chat_id: 2, role: 'system', source: 'live_call', system_type: 'call_heard', task_id: callTask,
        content: 'Heard in the call: live draft heard', ts: ts(4), row_address: `row:2@${ts(4)}#ffff00000001`,
    });
    await quiet();

    const bubblesOf = (pred) => r.messages.children.filter((n) => n.classList?.contains('chat-bubble') && pred(n));
    const liveOwner = bubblesOf((n) => n.dataset.clientMessageId === 'call:c2:i1')[0];
    const liveSpoken = bubblesOf((n) => n.classList.contains('assistant') && n.dataset.systemType === 'model_narration')[0];
    const liveHeard = bubblesOf((n) => n.dataset.systemType === 'call_heard')[0];
    assert.ok(liveOwner && liveSpoken && liveHeard);

    // Live WS revision while connected updates in place with 0 duplicates.
    r.rawWs.emit('chat', {
        chat_id: 2, role: 'user', source: 'live_call', client_message_id: 'call:c2:i1', task_id: callTask,
        content: 'live revised owner', ts: ts(2), row_address: `row:2@${ts(2)}#dddd00000002`,
    });
    await quiet();
    assert.deepEqual(bubblesOf((n) => n.dataset.clientMessageId === 'call:c2:i1'), [liveOwner]);
    assert.equal(liveOwner.querySelector(':scope > .message').textContent, 'live revised owner');

    // Control: normal web owner echo stays intact and adopts canonical row cleanly.
    const cmid = r.send('normal web message');
    const normalOwner = bubblesOf((n) => n.dataset.clientMessageId === cmid)[0];
    assert.ok(normalOwner);

    // Gap: all 3 captions revised again before reconnect newest read.
    r.disconnect();
    r.rows.push(
        { role: 'user', chat_id: 2, source: 'live_call', client_message_id: 'call:c2:i1', task_id: callTask,
            text: 'canonical owner', content: 'canonical owner', ts: ts(2),
            history_id: 'chat:2', history_position: { source: 'chat', offset: 2 }, row_address: `row:2@${ts(2)}#dddd00000003` },
        { role: 'assistant', chat_id: 2, source: 'live_call', system_type: 'model_narration', narration: true, markdown: true,
            spoken: { call_id: 'c2', item_id: 'i2' }, task_id: callTask,
            text: 'canonical spoken', content: 'canonical spoken', ts: ts(3),
            history_id: 'chat:3', history_position: { source: 'chat', offset: 3 }, row_address: `row:2@${ts(3)}#eeee00000003` },
        { role: 'system', chat_id: 2, source: 'live_call', system_type: 'call_heard', task_id: callTask,
            text: 'Heard in the call: canonical heard', content: 'Heard in the call: canonical heard', ts: ts(4),
            history_id: 'chat:4', history_position: { source: 'chat', offset: 4 }, row_address: `row:2@${ts(4)}#ffff00000003` },
        { role: 'user', chat_id: 2, source: 'web', client_message_id: cmid, ingress_accepted: true, ingress_dispatched: true,
            text: 'normal web message', content: 'normal web message', ts: ts(5),
            history_id: 'chat:5', history_position: { source: 'chat', offset: 5 }, row_address: `row:2@${ts(5)}#999900000001` },
    );
    r.reconnect();
    await until(() => r.reads.length === 2);
    await quiet();

    assert.deepEqual(bubblesOf((n) => n.dataset.clientMessageId === 'call:c2:i1'), [liveOwner], 'live owner reconciled in place');
    assert.deepEqual(bubblesOf((n) => n.classList.contains('assistant') && n.dataset.systemType === 'model_narration'), [liveSpoken], 'live spoken reconciled in place');
    assert.deepEqual(bubblesOf((n) => n.dataset.systemType === 'call_heard'), [liveHeard], 'live heard reconciled in place');
    assert.deepEqual(bubblesOf((n) => n.dataset.clientMessageId === cmid), [normalOwner], 'normal web owner adopted in place');

    assert.equal(liveOwner.dataset.historyId, 'chat:2');
    assert.equal(liveOwner.querySelector(':scope > .message').textContent, 'canonical owner');
    assert.equal(liveSpoken.dataset.historyId, 'chat:3');
    assert.equal(messageRow(liveSpoken).address, `row:2@${ts(3)}#eeee00000003`);
    assert.equal(messageRow(liveSpoken).answerWords, 'canonical spoken');
    assert.equal(liveHeard.dataset.historyId, 'chat:4');
    assert.equal(liveHeard.querySelector(':scope > .message').textContent, 'Heard in the call: canonical heard');
    assert.equal(normalOwner.dataset.historyId, 'chat:5');
    assert.equal(normalOwner.dataset.rowAddress, `row:2@${ts(5)}#999900000001`);
    liveSpoken.querySelector('.chat-message-copy').click();
    await quiet();
    assert.deepEqual(copied, ['canonical spoken']);
});

test('late HTTP newest snapshot does not roll back newer live WS caption corrections, while a later fresh HTTP read after a gap applies in place', async (t) => {
    const callTask = 'call-w5';
    const initialRows = [
        { role: 'assistant', chat_id: 2, text: 'ordinary unchanged', content: 'ordinary unchanged', ts: ts(1),
            history_id: 'chat:1', history_position: { source: 'chat', offset: 1 }, row_address: `row:2@${ts(1)}#101010101010` },
        { role: 'system', chat_id: 2, system_type: 'call_open', source: 'live_call', client_message_id: 'call:w5:open', task_id: callTask,
            text: 'Call started. Engine: Realtime.', content: 'Call started. Engine: Realtime.', ts: ts(2),
            history_id: 'chat:2', history_position: { source: 'chat', offset: 2 }, row_address: `row:2@${ts(2)}#202020202020` },
        { role: 'user', chat_id: 2, source: 'live_call', client_message_id: 'call:w5:line', task_id: callTask,
            text: 'Meeting at ten', content: 'Meeting at ten', ts: ts(3),
            history_id: 'chat:3', history_position: { source: 'chat', offset: 3 }, row_address: `row:2@${ts(3)}#aead00000001` },
        { role: 'assistant', chat_id: 2, source: 'live_call', system_type: 'model_narration', narration: true, markdown: true,
            spoken: { call_id: 'w5', item_id: 's1' }, task_id: callTask,
            text: 'Spoken ten', content: 'Spoken ten', ts: ts(4),
            history_id: 'chat:4', history_position: { source: 'chat', offset: 4 }, row_address: `row:2@${ts(4)}#bebe00000001` },
        { role: 'system', chat_id: 2, source: 'live_call', system_type: 'call_heard', task_id: callTask,
            text: 'Heard in the call: ten', content: 'Heard in the call: ten', ts: ts(5),
            history_id: 'chat:5', history_position: { source: 'chat', offset: 5 }, row_address: `row:2@${ts(5)}#cece00000001` },
    ];
    const r = makeReconnectRoom(t, { initialRows });
    const { copied } = installCaptionTestEnv(t, r.messages);
    const cards = createCallCards({ feed: r.messages, doc: globalThis.document });
    t.after(() => cards.destroy());

    await until(() => r.shown().includes('chat:5'));
    await quiet();
    cards.scan();

    const byHistory = (id) => r.messages.children.filter((n) => n.dataset?.historyId === id);
    const ordinaryBefore = byHistory('chat:1')[0];
    const ownerBefore = byHistory('chat:3')[0];
    const spokenBefore = byHistory('chat:4')[0];
    const heardBefore = byHistory('chat:5')[0];
    assert.ok(ordinaryBefore && ownerBefore && spokenBefore && heardBefore);

    const ordinaryBody = ordinaryBefore.querySelector(':scope > .message');
    let ordinaryWrites = 0;
    const htmlDesc = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML');
    Object.defineProperty(ordinaryBody, 'innerHTML', {
        configurable: true,
        get() { return htmlDesc.get.call(this); },
        set(v) { ordinaryWrites += 1; htmlDesc.set.call(this, v); },
    });
    const ordinaryCopy = ordinaryBefore.querySelector('.chat-message-copy');
    ordinaryCopy.focus();
    assert.equal(globalThis.document.activeElement, ordinaryCopy);

    // Order 1: reconnect newest HTTP snapshot begins with "ten", then live WS delivers "eleven" before HTTP resolves.
    r.disconnect();
    const releaseNewest = r.hold('newest');
    r.reconnect();
    await until(() => r.reads.some((x) => x.reason === 'reconnect' && x.mode === 'newest'));

    r.rows[2] = { ...r.rows[2], text: 'Meeting at eleven', content: 'Meeting at eleven', row_address: `row:2@${ts(3)}#aead00000002` };
    r.rows[3] = { ...r.rows[3], text: 'Spoken eleven', content: 'Spoken eleven', row_address: `row:2@${ts(4)}#bebe00000002` };
    r.rows[4] = { ...r.rows[4], text: 'Heard in the call: eleven', content: 'Heard in the call: eleven', row_address: `row:2@${ts(5)}#cece00000002` };
    r.rawWs.emit('chat', {
        type: 'chat', chat_id: 2, role: 'user', source: 'live_call', client_message_id: 'call:w5:line', task_id: callTask,
        content: 'Meeting at eleven', ts: ts(3), row_address: `row:2@${ts(3)}#aead00000002`, markdown: false, is_progress: false,
    });
    r.rawWs.emit('chat', {
        type: 'chat', chat_id: 2, role: 'assistant', source: 'live_call', system_type: 'model_narration', narration: true,
        spoken: { call_id: 'w5', item_id: 's1' }, task_id: callTask,
        content: 'Spoken eleven', ts: ts(4), row_address: `row:2@${ts(4)}#bebe00000002`, markdown: true, is_progress: false,
    });
    r.rawWs.emit('chat', {
        type: 'chat', chat_id: 2, role: 'system', source: 'live_call', system_type: 'call_heard', task_id: callTask,
        content: 'Heard in the call: eleven', ts: ts(5), row_address: `row:2@${ts(5)}#cece00000002`, markdown: false, is_progress: false,
    });
    await quiet();
    assert.equal(ownerBefore.querySelector(':scope > .message').textContent, 'Meeting at eleven');

    // Late HTTP newest snapshot ("ten") resolves after the WS corrections: must not roll back anything.
    releaseNewest();
    await quiet();

    assert.deepEqual(byHistory('chat:1'), [ordinaryBefore]);
    assert.deepEqual(byHistory('chat:3'), [ownerBefore]);
    assert.deepEqual(byHistory('chat:4'), [spokenBefore]);
    assert.deepEqual(byHistory('chat:5'), [heardBefore]);
    assert.equal(ordinaryWrites, 0, 'unrelated row is never re-rendered');
    assert.equal(globalThis.document.activeElement, ordinaryCopy, 'focus on unrelated row survives late snapshot');

    assert.equal(ownerBefore.querySelector(':scope > .message').textContent, 'Meeting at eleven');
    assert.equal(ownerBefore.dataset.rowAddress, `row:2@${ts(3)}#aead00000002`);
    assert.equal(spokenBefore.querySelector(':scope > .message').textContent, 'Spoken eleven');
    assert.equal(spokenBefore.dataset.rowAddress, `row:2@${ts(4)}#bebe00000002`);
    assert.equal(heardBefore.querySelector(':scope > .message').textContent, 'Heard in the call: eleven');
    assert.equal(heardBefore.dataset.rowAddress, `row:2@${ts(5)}#cece00000002`);

    ownerBefore.querySelector('.chat-message-copy').click();
    spokenBefore.querySelector('.chat-message-copy').click();
    heardBefore.querySelector('.chat-message-copy').click();
    await quiet();
    assert.deepEqual(copied, ['Meeting at eleven', 'Spoken eleven', 'Heard in the call: eleven']);

    const spokenAction = messageRow(spokenBefore);
    assert.equal(spokenAction.address, `row:2@${ts(4)}#bebe00000002`);
    assert.equal(spokenAction.answerWords, 'Spoken eleven');
    assert.equal(spokenAction.text, 'Spoken eleven');

    spokenBefore.querySelector('.chat-message-reply').click();
    const replyEleven = JSON.parse(globalThis.sessionStorage.getItem(`ouro_chat_reply:${PREVIEW_SCOPE}:2`));
    assert.equal(replyEleven.address, `row:2@${ts(4)}#bebe00000002`);
    assert.equal(replyEleven.snippet, 'Spoken eleven');
    assert.deepEqual(
        r.messages.querySelector('.call-card').querySelectorAll('.call-line-text').map((n) => n.textContent),
        ['Meeting at eleven', 'Spoken eleven', 'Heard in the call: eleven'],
        'folded call card keeps the newer live WS captions after late HTTP resolves',
    );

    // Order 2 (reverse): a later live correction is missed during disconnect; a fresh HTTP newest begun after applies it.
    ordinaryCopy.focus();
    const readsBeforeSecond = r.reads.length;
    r.disconnect();
    r.rows[2] = { ...r.rows[2], text: 'Meeting at twelve', content: 'Meeting at twelve', row_address: `row:2@${ts(3)}#aead00000003` };
    r.rows[3] = { ...r.rows[3], text: 'Spoken twelve', content: 'Spoken twelve', row_address: `row:2@${ts(4)}#bebe00000003` };
    r.rows[4] = { ...r.rows[4], text: 'Heard in the call: twelve', content: 'Heard in the call: twelve', row_address: `row:2@${ts(5)}#cece00000003` };
    r.reconnect();
    await until(() => r.reads.length === readsBeforeSecond + 1);
    await quiet();

    assert.deepEqual(byHistory('chat:3'), [ownerBefore]);
    assert.deepEqual(byHistory('chat:4'), [spokenBefore]);
    assert.deepEqual(byHistory('chat:5'), [heardBefore]);
    assert.equal(ordinaryWrites, 0, 'unrelated row stays untouched during fresh HTTP revision');
    assert.equal(globalThis.document.activeElement, ordinaryCopy, 'focus on unrelated row stays intact');

    assert.equal(ownerBefore.querySelector(':scope > .message').textContent, 'Meeting at twelve');
    assert.equal(ownerBefore.dataset.rowAddress, `row:2@${ts(3)}#aead00000003`);
    assert.equal(spokenBefore.querySelector(':scope > .message').textContent, 'Spoken twelve');
    assert.equal(spokenBefore.dataset.rowAddress, `row:2@${ts(4)}#bebe00000003`);
    assert.equal(heardBefore.querySelector(':scope > .message').textContent, 'Heard in the call: twelve');
    assert.equal(heardBefore.dataset.rowAddress, `row:2@${ts(5)}#cece00000003`);

    copied.length = 0;
    ownerBefore.querySelector('.chat-message-copy').click();
    spokenBefore.querySelector('.chat-message-copy').click();
    heardBefore.querySelector('.chat-message-copy').click();
    await quiet();
    assert.deepEqual(copied, ['Meeting at twelve', 'Spoken twelve', 'Heard in the call: twelve']);
    assert.equal(messageRow(spokenBefore).address, `row:2@${ts(4)}#bebe00000003`);
    assert.equal(messageRow(spokenBefore).answerWords, 'Spoken twelve');
    spokenBefore.querySelector('.chat-message-reply').click();
    const replyTwelve = JSON.parse(globalThis.sessionStorage.getItem(`ouro_chat_reply:${PREVIEW_SCOPE}:2`));
    assert.equal(replyTwelve.address, `row:2@${ts(4)}#bebe00000003`);
    assert.equal(replyTwelve.snippet, 'Spoken twelve');
    assert.deepEqual(
        r.messages.querySelector('.call-card').querySelectorAll('.call-line-text').map((n) => n.textContent),
        ['Meeting at twelve', 'Spoken twelve', 'Heard in the call: twelve'],
    );
});

test('late HTTP after arrival adopts canonical historyId on live-born captions without rolling back newer WS words or breaking Copy focus, and subsequent fresh HTTP still revises in place', async (t) => {
    const r = makeReconnectRoom(t);
    const { copied } = installCaptionTestEnv(t, r.messages);
    await until(() => r.reads.length === 1);
    await quiet();

    const callTask = 'call-w6';
    // Server has "ten" when the `after` read begins; hold it in flight.
    r.rows.push(
        { role: 'user', chat_id: 2, source: 'live_call', client_message_id: 'call:w6:u1', task_id: callTask,
            text: 'Draft at ten', content: 'Draft at ten', ts: ts(2),
            history_id: 'chat:2', history_position: { source: 'chat', offset: 2 }, row_address: `row:2@${ts(2)}#dada00000001` },
        { role: 'assistant', chat_id: 2, source: 'live_call', system_type: 'model_narration', narration: true, markdown: true,
            spoken: { call_id: 'w6', item_id: 'a1' }, task_id: callTask,
            text: 'Spoken at ten', content: 'Spoken at ten', ts: ts(3),
            history_id: 'chat:3', history_position: { source: 'chat', offset: 3 }, row_address: `row:2@${ts(3)}#dbdb00000001` },
    );
    const releaseAfter = r.hold('after');
    const receiptPromise = r.instance.refreshHistory({ revision: 2 });
    await until(() => r.reads.some((x) => x.mode === 'after'));

    // While `after` is in flight:
    // - user caption mounts live at "ten" and is revised live to "eleven"
    // - assistant caption mounts live directly at "eleven" (first client paint is already newer than the in-flight snapshot)
    r.rawWs.emit('chat', {
        chat_id: 2, role: 'user', source: 'live_call', client_message_id: 'call:w6:u1', task_id: callTask,
        content: 'Draft at ten', ts: ts(2), row_address: `row:2@${ts(2)}#dada00000001`,
    });
    r.rawWs.emit('chat', {
        chat_id: 2, role: 'user', source: 'live_call', client_message_id: 'call:w6:u1', task_id: callTask,
        content: 'Revised at eleven', ts: ts(2), row_address: `row:2@${ts(2)}#dada00000002`,
    });
    r.rawWs.emit('chat', {
        chat_id: 2, role: 'assistant', source: 'live_call', system_type: 'model_narration', narration: true, markdown: true,
        spoken: { call_id: 'w6', item_id: 'a1' }, task_id: callTask,
        content: 'Spoken at eleven', ts: ts(3), row_address: `row:2@${ts(3)}#dbdb00000002`,
    });
    await quiet();

    const bubblesOf = (pred) => r.messages.children.filter((n) => n.classList?.contains('chat-bubble') && pred(n));
    const liveOwner = bubblesOf((n) => n.dataset.clientMessageId === 'call:w6:u1')[0];
    const liveSpoken = bubblesOf((n) => n.classList.contains('assistant') && n.dataset.systemType === 'model_narration')[0];
    assert.ok(liveOwner && liveSpoken);

    const ownerCopy = liveOwner.querySelector('.chat-message-copy');
    ownerCopy.focus();
    assert.equal(globalThis.document.activeElement, ownerCopy);

    // Late `after` snapshot ("ten") resolves: adopts canonical historyIds with 0 duplicates and keeps "eleven".
    releaseAfter();
    assert.equal((await receiptPromise).read, true);
    await quiet();

    assert.deepEqual(bubblesOf((n) => n.dataset.clientMessageId === 'call:w6:u1'), [liveOwner], 'zero duplicate owner bubbles');
    assert.deepEqual(bubblesOf((n) => n.classList.contains('assistant') && n.dataset.systemType === 'model_narration'), [liveSpoken], 'zero duplicate spoken bubbles');
    assert.equal(liveOwner.dataset.historyId, 'chat:2');
    assert.equal(liveOwner.querySelector(':scope > .message').textContent, 'Revised at eleven');
    assert.equal(liveOwner.dataset.rowAddress, `row:2@${ts(2)}#dada00000002`);
    assert.equal(liveSpoken.dataset.historyId, 'chat:3');
    assert.equal(liveSpoken.querySelector(':scope > .message').textContent, 'Spoken at eleven');
    assert.equal(liveSpoken.dataset.rowAddress, `row:2@${ts(3)}#dbdb00000002`);
    assert.equal(messageRow(liveSpoken).answerWords, 'Spoken at eleven');
    assert.equal(globalThis.document.activeElement, ownerCopy, 'focus on Copy stays untouched when stale after is ignored');

    ownerCopy.click();
    liveSpoken.querySelector('.chat-message-copy').click();
    await quiet();
    assert.deepEqual(copied, ['Revised at eleven', 'Spoken at eleven']);

    // Reverse order: disconnect gap -> server revises to "twelve" -> fresh reconnect newest applies in place and keeps Copy focus.
    ownerCopy.focus();
    const newestBefore = r.reads.filter((x) => x.mode === 'newest').length;
    r.disconnect();
    r.rows[1] = { ...r.rows[1], text: 'Final at twelve', content: 'Final at twelve', row_address: `row:2@${ts(2)}#dada00000003` };
    r.rows[2] = { ...r.rows[2], text: 'Spoken at twelve', content: 'Spoken at twelve', row_address: `row:2@${ts(3)}#dbdb00000003` };
    r.reconnect();
    await until(() => r.reads.filter((x) => x.mode === 'newest').length === newestBefore + 1);
    await quiet();

    assert.deepEqual(bubblesOf((n) => n.dataset.clientMessageId === 'call:w6:u1'), [liveOwner]);
    assert.deepEqual(bubblesOf((n) => n.classList.contains('assistant') && n.dataset.systemType === 'model_narration'), [liveSpoken]);
    assert.equal(liveOwner.querySelector(':scope > .message').textContent, 'Final at twelve');
    assert.equal(liveOwner.dataset.rowAddress, `row:2@${ts(2)}#dada00000003`);
    assert.equal(liveSpoken.querySelector(':scope > .message').textContent, 'Spoken at twelve');
    assert.equal(liveSpoken.dataset.rowAddress, `row:2@${ts(3)}#dbdb00000003`);
    assert.equal(messageRow(liveSpoken).answerWords, 'Spoken at twelve');
    assert.equal(globalThis.document.activeElement, liveOwner.querySelector('.chat-message-copy'),
        'focus stays on Copy button when fresh HTTP revises bubble in place');

    copied.length = 0;
    liveOwner.querySelector('.chat-message-copy').click();
    liveSpoken.querySelector('.chat-message-copy').click();
    await quiet();
    assert.deepEqual(copied, ['Final at twelve', 'Spoken at twelve']);
});

test('a later version of call words takes its first row\'s bubble and place, holds its history row, and an earlier version never rolls it back', async (t) => {
    const callTask = 'call-v1';
    const first = `row:2@${ts(3)}#aaaa00000001`, firstPresence = `row:2@${ts(4)}#bbbb00000001`;
    const at = (n, address, extra) => ({ chat_id: 2, ts: ts(n), history_id: `chat:${n}`,
        history_position: { source: 'chat', offset: n }, row_address: address, ...extra });
    const spoken = (text, n, address, extra = {}) => at(n, address, { role: 'assistant', source: 'live_call',
        system_type: 'model_narration', narration: true, markdown: true, task_id: callTask, text, content: text,
        spoken: { call_id: 'v1', item_id: 'i1', played_ms: 400, status: 'generated' }, ...extra });
    const presence = (text, n, address, extra = {}) => at(n, address, { role: 'assistant', source: 'presence:test-meeting',
        client_message_id: 'meeting-1:spoken:p1', markdown: true, text, content: text, ...extra });
    const r = makeReconnectRoom(t, { initialRows: [
        at(1, `row:2@${ts(1)}#111111111111`, { role: 'assistant', text: 'ordinary unchanged', content: 'ordinary unchanged' }),
        at(2, `row:2@${ts(2)}#222222222222`, { role: 'system', system_type: 'call_open', source: 'live_call',
            client_message_id: 'call:v1:open', task_id: callTask, text: 'Call started.', content: 'Call started.' }),
        spoken('first words', 3, first),
        presence('presence first', 4, firstPresence),
        at(5, `row:2@${ts(5)}#cccc00000001`, { role: 'user', text: 'next owner words', content: 'next owner words',
            client_message_id: 'web-5', ingress_accepted: true, ingress_dispatched: true }),
    ] });
    const { copied } = installCaptionTestEnv(t, r.messages);
    await until(() => r.shown().includes('chat:5'));
    await quiet();
    const byHistory = (id) => r.messages.children.filter((n) => n.dataset?.historyId === id);
    const [spokenBubble] = byHistory('chat:3'), [presenceBubble] = byHistory('chat:4');
    assert.ok(spokenBubble && presenceBubble);

    // The corrections arrive past the owner's next words, each a row of its own naming the first.
    r.disconnect();
    r.rows.push(
        spoken('corrected words', 6, `row:2@${ts(6)}#aaaa00000002`, { version_of: { address: first, version: 2 } }),
        presence('presence delivered', 7, `row:2@${ts(7)}#bbbb00000002`,
            { client_message_id: 'meeting-1:spoken:p1:v2', version_of: { address: firstPresence, version: 2 } }),
    );
    r.reconnect();
    await until(() => r.reads.length === 2);
    await quiet();

    const order = () => r.messages.children.filter((n) => n.classList?.contains('chat-bubble')).map((n) => n.dataset.historyId);
    assert.deepEqual(byHistory('chat:3'), [spokenBubble]);
    assert.deepEqual(byHistory('chat:4'), [presenceBubble]);
    assert.deepEqual([...byHistory('chat:6'), ...byHistory('chat:7')], [], 'a version mounts no bubble of its own');
    assert.ok(order().indexOf('chat:4') < order().indexOf('chat:5'), 'the bubbles keep their first rows\' place');
    for (const [bubble, words, address, own, version] of [
        [spokenBubble, 'corrected words', first, 'chat:3', 'chat:6'],
        [presenceBubble, 'presence delivered', firstPresence, 'chat:4', 'chat:7']]) {
        assert.equal(bubble.querySelector(':scope > .message').textContent, words);
        assert.equal(bubble.dataset.versionOf, address);
        assert.equal(bubble.dataset.captionVersion, '2');
        assert.ok(holdsHistory(bubble, own) && holdsHistory(bubble, version), 'its own row and its version read here');
    }
    assert.equal(spokenBubble.dataset.rowAddress, `row:2@${ts(6)}#aaaa00000002`);
    spokenBubble.querySelector('.chat-message-copy').click();
    await quiet();
    assert.deepEqual(copied, ['corrected words']);

    // The first words again, live or in a fresh newest read beside their version, never take the bubble back.
    r.rawWs.emit('chat', { chat_id: 2, role: 'assistant', source: 'live_call', system_type: 'model_narration', narration: true,
        markdown: true, spoken: { call_id: 'v1', item_id: 'i1' }, task_id: callTask, content: 'first words', ts: ts(3),
        row_address: first });
    await quiet();
    r.setAfterCursor(false);
    r.disconnect();
    r.reconnect();
    await until(() => r.reads.length === 3);
    await quiet();
    assert.deepEqual(byHistory('chat:3'), [spokenBubble]);
    assert.deepEqual(byHistory('chat:4'), [presenceBubble]);
    assert.equal(spokenBubble.querySelector(':scope > .message').textContent, 'corrected words');
    assert.equal(presenceBubble.querySelector(':scope > .message').textContent, 'presence delivered');
    assert.ok(holdsHistory(spokenBubble, 'chat:6') && holdsHistory(presenceBubble, 'chat:7'));
});

test('a later owner transcription corrects the saved voice bubble without another owner bubble', async (t) => {
    const first = `row:2@${ts(1)}#aaaa00000001`;
    const row = (text, n, address, extra = {}) => ({
        chat_id: 2, role: 'user', source: 'live_call', task_id: 'call-asr', text, content: text,
        ts: ts(n), history_id: `chat:${n}`, history_position: { source: 'chat', offset: n },
        client_message_id: 'call:asr:item', row_address: address, ...extra,
    });
    const original = row('Original recognition', 1, first);
    const corrected = row('Revised recognition', 2, `row:2@${ts(2)}#aaaa00000002`, {
        client_message_id: 'call:asr:item:v2', version_of: { address: first, version: 2 },
    });
    const r = makeReconnectRoom(t, { initialRows: [original] });
    installCaptionTestEnv(t, r.messages);
    await until(() => r.shown().includes('chat:1'));
    await quiet();
    const voices = () => r.messages.children.filter(n => n.classList?.contains('chat-bubble') && n.classList.contains('user'));
    const [bubble] = voices();
    assert.ok(bubble);
    r.disconnect();
    r.rows.push(corrected);
    r.reconnect();
    await until(() => r.reads.length === 2);
    await quiet();
    assert.deepEqual(voices(), [bubble]);
    assert.equal(bubble.querySelector(':scope > .message').textContent, corrected.text);
    assert.ok(holdsHistory(bubble, 'chat:1') && holdsHistory(bubble, 'chat:2'));
});

// Count recovery across a room's own returns (#5771). A task's saved evidence carrier: its calls, read whole.
const evidenceRow = (n, { task = 'agg', attempt = 1, prefix = 'a', calls = 2, ...extra } = {}) => ({ role: 'system',
    system_type: 'task_evidence', chat_id: 2, task_id: task, text: '', content: '', narration: false, ts: ts(n),
    history_id: `chat:${n}`, history_position: { source: 'chat', offset: n }, task_attempt: attempt,
    tool_evidence: { observations: Array.from({ length: calls }, (_, i) => ({ key: `tool:${task}:host-${prefix}${i + 1}`,
        tool: 'read_file', fact: 'settled', status: 'ok' })), legacy: { calls: 0 }, coverage: { source: 'logs/tools.jsonl',
        live_size: 10, live_window: 10, archives: 0, archives_available: 0, shown: calls, matched: calls } }, ...extra });
const toolRow = (r, task = 'agg') => walkCard(r.messages, task)?.querySelector('[data-live-timeline]')?.children
    .find(line => /tool call|Tool calls/.test(line.querySelector('.chat-live-line-title')?.textContent || ''));
const rowTitle = row => row?.querySelector('.chat-live-line-title')?.textContent || '';
const cardMeta = (r, task = 'agg') => walkCard(r.messages, task)?.querySelector('[data-live-meta]')?.innerHTML || '';

for (const failed of [false, true]) test(`a failed first handshake after HTTP paint qualifies calls (${failed ? 'failed' : 'covering'} read)`, async t => {
    const r = makeReconnectRoom(t, { chatId: 2, firstOpen: true, timelineText: true, initialRows: [evidenceRow(2)] });
    await until(() => r.instance.hasPaintedHistory());
    const row = toolRow(r);
    assert.match(rowTitle(row), /(?<!≥)2 tool calls\b/);
    r.disconnect();  // WS.on('close') before it has ever emitted open, with the room still visible
    r.rows.push(evidenceRow(3, { calls: 3 })); // one call never reached the socket
    r.pushAssistant(4);
    if (failed) r.failNextHistory();
    const release = r.hold('newest'); t.after(release);
    r.firstConnect();
    assert.match(rowTitle(row), /≥2 tool calls\b/);
    await until(() => r.reads.length === 2);
    r.rawWs.emit('log', { type: 'log', chat_id: 2, data: { type: 'tool_call_started', task_id: 'agg', task_attempt: 1,
        invocation_id: 'host-a4', tool: 'read_file', ts: ts(5) } });
    assert.match(rowTitle(row), /≥3 tool calls\b/);
    assert.match(cardMeta(r), /≥3 tool calls\b/);
    release();
    if (!failed) await until(() => r.shown().includes('chat:4'));
    await quiet();
    assert.equal(toolRow(r), row);
    const expected = failed ? /≥3 tool calls\b/ : /(?<!≥)4 tool calls\b/;
    assert.match(rowTitle(row), expected);
    assert.match(cardMeta(r), expected);
    assert.deepEqual(r.reads.map(({ mode, reason }) => [mode, reason]), [['newest', 'open'], ['newest', 'reconnect']]);
});

const taskLog = (r, type, task, n, call, chat_id = 2) => r.rawWs.emit('log', { type: 'log', chat_id, data: { type, task_id: task,
    task_attempt: 1, ts: ts(n), ...(call ? { invocation_id: `host-${call}`, tool: 'read_file' } : {}) } });
const bothSay = (r, count, task = 'agg') => {
    assert.match(rowTitle(toolRow(r, task)), count);
    assert.match(cardMeta(r, task), count);
};
const askedFor = r => r.reads.map(({ mode, reason }) => [mode, reason]);
const censusOf = (r, chat_id = 2) => (...rows) => r.instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities_complete: true,
    active_chat_activities: rows.map(row => ({ chat_id, kind: 'managed_task', phase: 'working', task_attempt: 1, ...row })) });

// The opening's first read can still be out when the handshake fails and the next one opens. The calls heard before it
// paints and those its page brings are a minimum alike, on both faces, until the one newest read sent after it.
for (const failed of [false, true]) test(`an opening read held across a failed first handshake leaves a minimum (${failed ? 'failed' : 'covering'} read)`, async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true, initialRows: [evidenceRow(2)] });
    const paint = r.hold('newest'); t.after(paint);
    await until(() => r.reads.length === 1);  // its answer holds two calls
    const cover = r.hold('newest'); t.after(cover);
    r.disconnect();
    r.rows.push(evidenceRow(3, { calls: 3 }));  // the third never reached a socket
    r.pushAssistant(4);
    if (failed) r.failNextHistory();
    r.firstConnect();
    taskLog(r, 'tool_call_started', 'agg', 5, 'a4');
    bothSay(r, /≥1 tool call\b/);
    paint();
    await until(() => r.reads.length === 2);
    bothSay(r, /≥3 tool calls\b/);
    cover();
    if (!failed) await until(() => r.shown().includes('chat:4'));
    await quiet();
    bothSay(r, failed ? /≥3 tool calls\b/ : /(?<!≥)4 tool calls\b/);
    assert.deepEqual(askedFor(r), [['newest', 'open'], ['newest', 'reconnect']]);
});

test('a card that ended before the opening read painted still gets the read its count waits for', async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true, initialRows: [evidenceRow(2)] });
    const paint = r.hold('newest'); t.after(paint);
    await until(() => r.reads.length === 1);
    r.disconnect();
    r.rows.push(evidenceRow(3, { calls: 4 }));
    r.firstConnect();
    taskLog(r, 'tool_call_started', 'agg', 5, 'a4');
    r.rawWs.emit('chat', { role: 'assistant', chat_id: 2, task_id: 'agg', task_attempt: 1, ts: ts(6),
        text: 'Done', content: 'Done', task_terminal_status: 'completed' });
    bothSay(r, /≥1 tool call\b/);
    paint();
    await until(() => r.reads.length === 2);
    await quiet();
    bothSay(r, /(?<!≥)4 tool calls\b/);
    // Any ending also has the room read again later (the settled resync), which is not counted here.
    assert.deepEqual(askedFor(r).slice(0, 2), [['newest', 'open'], ['newest', 'reconnect']]);
});

// Text owes nothing, nor does work an arrivals read sent since brings whole. A start heard live cannot say that no call
// was missed before it: the first such card asks once, and neither the answer nor its failure asks again for the next.
for (const failed of [false, true]) test(`a text opening after a failed first handshake asks once, for the first live work (${failed ? 'failed' : 'covering'} read)`, async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true });
    await until(() => r.instance.hasPaintedHistory());
    r.disconnect();
    r.firstConnect();
    await quiet();
    r.pushAssistant(2);
    r.rows.push(evidenceRow(3, { task: 'told', prefix: 't' }));
    await r.instance.refreshHistory({ revision: 2 });
    await quiet();
    assert.ok(r.shown().includes('chat:2'));
    bothSay(r, /(?<!≥)2 tool calls\b/, 'told');
    assert.deepEqual(askedFor(r), [['newest', 'open'], ['after', 'read_receipt']]);

    r.rows.push(evidenceRow(4, { task: 'job', prefix: 'j', calls: 1 }));  // a call the room never heard
    const cover = r.hold('newest'); t.after(cover);
    if (failed) r.failNextHistory();
    taskLog(r, 'task_started', 'job', 5);
    await until(() => r.reads.length === 3);
    taskLog(r, 'tool_call_started', 'job', 6, 'j2');
    bothSay(r, /≥1 tool call\b/, 'job');
    cover();
    await quiet();
    bothSay(r, failed ? /≥1 tool call\b/ : /(?<!≥)2 tool calls\b/, 'job');

    taskLog(r, 'tool_call_started', 'next', 7, 'n1');
    bothSay(r, failed ? /≥1 tool call\b/ : /(?<!≥)1 tool call\b/, 'next');
    await quiet();
    assert.deepEqual(askedFor(r).slice(2), [['newest', 'reconnect']]);
    // The next arrival reads only what is new, or recovers as after any newest read that failed.
    r.pushAssistant(8);
    await r.instance.refreshHistory({ revision: 3 });
    await quiet();
    assert.equal(r.reads.at(-1).mode, failed ? 'newest' : 'after');
    bothSay(r, /(?<!≥)2 tool calls\b/, 'job');
});

for (const painted of [true, false]) test(`work that ended before a failed first handshake stays exact and asks for nothing (opening read ${painted ? 'painted' : 'still out'})`, async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true, initialRows: [evidenceRow(2),
        { chat_id: 2, role: 'assistant', task_id: 'agg', task_attempt: 1, task_terminal_status: 'completed',
            text: 'Earlier end', ts: ts(4), history_id: 'chat:4', history_position: { source: 'chat', offset: 4 } }] });
    const paint = r.hold('newest'); t.after(paint);
    await until(() => r.reads.length === 1);
    if (painted) { paint(); await until(() => r.instance.hasPaintedHistory()); }
    r.disconnect();
    r.firstConnect();
    paint();
    await until(() => r.instance.hasPaintedHistory());
    await quiet();
    bothSay(r, /(?<!≥)2 tool calls\b/);
    assert.deepEqual(askedFor(r), [['newest', 'open']]);
});

// An ending counts a wait it gave up as an error until that call's own late result retires it. One told to no socket is
// looked for once, by the covering read; the ended card's count was proven before the failure and stays exact meanwhile.
const ended = settled => {
    const row = evidenceRow(2, { system_type: 'task_summary', text: 'Done', content: 'Done', task_terminal_status: 'completed',
        tool_calls: 2, tool_errors: 1, tool_call_counts: { read_file: 2 }, wait_ended_invocation_ids: ['host-a2'] });
    const [first, late] = row.tool_evidence.observations;
    row.tool_evidence.observations = [first, { ...late, fact: 'started', status: 'unknown' },
        { ...late, fact: 'wait_ended', status: 'unknown' }, ...(settled ? [late] : [])];
    return row;
};
const counted = /(?<!≥)2 tool calls · 1 error · wait ended/, retired = /(?<!≥)2 tool calls · wait ended/;
for (const pending of [true, false]) test(`a finished card with ${pending ? 'a counted wait still open asks once' : 'every counted wait settled asks for nothing'} after a failed first handshake`, async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true, initialRows: [ended(!pending)] });
    await until(() => r.instance.hasPaintedHistory());
    const card = walkCard(r.messages, 'agg');
    const says = title => {
        assert.match(rowTitle(toolRow(r)), title);
        assert.match(cardMeta(r), /(?<!≥)2 tool calls\b/);
        assert.equal(walkCard(r.messages, 'agg'), card);
        assert.equal(card.dataset.finished, '1', 'the ending stands');
    };
    says(pending ? counted : retired);
    r.disconnect();
    r.rows[0] = ended(true);  // the late result reached the journal, and no socket
    r.firstConnect();
    says(pending ? counted : retired);
    if (pending) await until(() => r.reads.length === 2);
    await quiet();
    says(retired);
    assert.deepEqual(askedFor(r), [['newest', 'open'], ...(pending ? [['newest', 'reconnect']] : [])]);
});

// An arrivals read sent before that failure can land after the open, and after a census that lists nothing, and draw a card
// that had already ended. Its open wait is owed the same one read, and its count is as exact.
for (const pending of [true, false]) test(`a finished card first drawn by an arrivals read held across a failed first handshake asks ${pending ? 'once for its open wait' : 'for nothing when settled'}`, async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true });
    await until(() => r.instance.hasPaintedHistory());
    r.rows.push(ended(!pending));
    const land = r.hold('after'); t.after(land);
    void r.instance.refreshHistory({ revision: 2 });
    await until(() => r.reads.length === 2);
    r.disconnect();
    r.rows[1] = ended(true);  // the late result reached the journal after that read, and no socket
    r.firstConnect();
    censusOf(r)();
    await quiet();
    assert.deepEqual(askedFor(r), [['newest', 'open'], ['after', 'read_receipt']], 'text alone asks for nothing');
    const cover = r.hold('newest'); t.after(cover);
    land();
    await until(() => toolRow(r));
    await quiet();
    const says = title => {
        assert.match(rowTitle(toolRow(r)), title);
        assert.match(cardMeta(r), /(?<!≥)2 tool calls\b/);
        assert.deepEqual(askedFor(r).slice(2), pending ? [['newest', 'reconnect']] : []);
    };
    says(pending ? counted : retired);
    cover();
    await quiet();
    says(retired);
});

// A ↓ the reader drops before its page lands proves nothing: the next live work still gets the one covering read.
test('after a failed first handshake a dropped ↓ leaves the covering read to the next live work', async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true });
    r.setWindow({ complete: false, truncated_by: ['chat_projection_failed'] });  // a cut opening, so that ↓ reads
    await until(() => r.instance.hasPaintedHistory());
    r.setWindow(null);
    r.disconnect();
    r.firstConnect();
    await quiet();
    const latest = r.hold('newest'); t.after(latest);
    r.instance.page.querySelector('.chat-scroll-bottom-btn').click();
    await until(() => r.reads.length === 2);
    for (const handler of r.messages.listeners.get('wheel')) handler({ type: 'wheel', deltaY: -1, target: r.messages, timeStamp: 0 });
    latest();
    await quiet();
    assert.deepEqual(askedFor(r), [['newest', 'open'], ['newest', 'navigate']]);

    r.rows.push(evidenceRow(3, { task: 'job', prefix: 'j', calls: 1 }));  // a call the room never heard
    taskLog(r, 'tool_call_started', 'job', 5, 'j2');
    bothSay(r, /≥1 tool call\b/, 'job');
    await until(() => r.reads.length === 3);
    await quiet();
    bothSay(r, /(?<!≥)2 tool calls\b/, 'job');
    assert.deepEqual(askedFor(r).slice(2), [['newest', 'reconnect']]);
});

// Work already running through the failure can stay silent after it. The census lists it, which tells the room that it may
// have missed calls; how many there are is the journal's to say. The census counts a call once its result is delivered, so
// work still in its first call says 0 there, a pause asked for meanwhile included, while its saved start is one call.
for (const [when, delivered, phase] of [['before', 3], ['after', 3], ['after', 0], ['after', 0, 'budget_pausing']]) test(`running work only the census lists gets its card and count from one covering read (listed ${when} the open, ${delivered} delivered${phase ? `, ${phase}` : ''})`, async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true });
    await until(() => r.instance.hasPaintedHistory());
    const census = censusOf(r);
    const job = { activity_id: 'job', tool_calls: delivered, ...(phase && { phase }) };
    // A task still in the queue, another room's work, and a root whose answer is stored with only late work running.
    const others = [{ activity_id: 'idle', phase: 'queued', tool_calls: 0 }, { activity_id: 'elsewhere', chat_id: 7, tool_calls: 4 },
        { activity_id: 'answered', phase: 'finalizing', tool_calls: 4, late_work: { title: 'Answered', answered_at: ts(1) } }];
    if (when === 'before') census(job);
    r.disconnect();
    const saved = evidenceRow(3, { task: 'job', prefix: 'j', calls: delivered ? 2 : 1 });
    if (!delivered) Object.assign(saved.tool_evidence.observations[0], { fact: 'started', status: 'unknown' });
    r.rows.push(saved);
    r.firstConnect();
    if (when === 'after') {
        census(...others);
        await quiet();
        assert.deepEqual(askedFor(r), [['newest', 'open']], 'work not begun, of another room or already answered asks for nothing here');
        census(job, ...others);
    }
    await until(() => r.reads.length === 2);
    await quiet();
    bothSay(r, delivered ? /(?<!≥)2 tool calls\b/ : /(?<!≥)1 tool call\b/, 'job');
    assert.deepEqual(askedFor(r), [['newest', 'open'], ['newest', 'reconnect']]);
});

// That work can also end, with no socket to say so, while the opening read sent before it is still out. The next whole
// census drops it before the page paints, and the page knows nothing of it: a census that saw it run is what asks.
for (const when of ['before', 'after']) test(`Main: work listed ${when} the open and gone before a held opening read painted gets its ended card from one covering read`, async t => {
    const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true, timelineText: true });
    const paint = r.hold('newest'); t.after(paint);
    await until(() => r.reads.length === 1);
    const census = censusOf(r, 1), job = { activity_id: 'job', tool_calls: 1 };
    r.disconnect();
    if (when === 'before') census(job);
    r.rows.push(evidenceRow(2, { chat_id: 1, task: 'job', prefix: 'j', system_type: 'task_summary', text: 'Done', content: 'Done',
        task_terminal_status: 'completed', tool_calls: 2 }));
    r.firstConnect();
    if (when === 'after') census(job);
    census();
    await quiet();
    assert.deepEqual(askedFor(r), [['newest', 'open']], 'the opening read goes first');
    paint();
    await until(() => r.reads.length === 2);
    await quiet();
    bothSay(r, /(?<!≥)2 tool calls\b/, 'job');
    assert.deepEqual(askedFor(r), [['newest', 'open'], ['newest', 'reconnect']]);
});

// Main on screen without focus reads nothing by itself, and with no socket no census is whole: its next answer only
// replaces the rows it lists. So work it showed running during the setup can be late work alone by the open, its answer
// saved. What was seen running still gets the one covering read; late work alone, or a healthy setup, asks for nothing.
for (const [listed, failed] of [['running, then as late work', true], ['as late work alone', true], ['running, then as late work', false]]) {
    const asks = failed && listed.startsWith('running');
    test(`Main without focus: work listed ${listed} before its first open ${asks ? 'gets its saved ending from one covering read'
        : 'asks for nothing'} (${failed ? 'failed' : 'healthy'} setup)`, async t => {
        const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true, timelineText: true });
        await until(() => r.instance.hasPaintedHistory());
        r.setFocused(false);
        if (failed) r.disconnect();
        const census = censusOf(r, 1), job = { activity_id: 'job', tool_calls: 2 };
        if (listed.startsWith('running')) census(job);
        r.rows.push(evidenceRow(2, { chat_id: 1, task: 'job', prefix: 'j', system_type: 'task_summary', text: 'Done', content: 'Done',
            task_terminal_status: 'completed', tool_calls: 2 }));
        census({ ...job, phase: 'finalizing', late_work: { title: 'Checking', answered_at: ts(2) } });
        await quiet();
        assert.deepEqual(askedFor(r), [['newest', 'open']], 'nothing is read before the open');
        r.firstConnect();
        if (asks) await until(() => r.reads.length === 2);
        await quiet();
        assert.deepEqual(askedFor(r), [['newest', 'open'], ...(asks ? [['newest', 'reconnect']] : [])]);
        if (asks) bothSay(r, /(?<!≥)2 tool calls\b/, 'job');
    });
}

test('Main: a jump asked during a failed first handshake waits for the covering read that draws its card', async t => {
    const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true, timelineText: true, initialRows: [evidenceRow(2, { chat_id: 1 })] });
    const paint = r.hold('newest'); t.after(paint);
    await until(() => r.reads.length === 1);
    const cover = r.hold('newest'); t.after(cover);
    r.disconnect();
    r.rows.push({ role: 'assistant', chat_id: 1, task_id: 'update-writer', is_progress: true, narration: true,
        text: 'Saved update preparation', ts: ts(3), history_id: 'progress:3', history_position: { source: 'progress', offset: 3 } });
    let finished = false;
    const jump = r.instance.forJump().then(landed => { finished = true; return landed; });
    r.firstConnect();
    paint();
    await until(() => r.reads.length === 2);
    await quiet();
    assert.equal(finished, false, 'its card is only in the read still out');
    cover();
    assert.equal(await jump, true);
    assert.equal(r.instance.drawsSource('task:update-writer'), true);
    assert.deepEqual(askedFor(r), [['newest', 'open'], ['newest', 'reconnect']]);
});

// The covering read is owed as a reconnect's is. An answer that fails or leaves rows out keeps ↓ Retry, and a minimum for
// work that shows later; nothing asks again by itself.
for (const answer of ['failed', 'degraded']) test(`a ${answer} covering read after a failed first handshake stays owed to Retry`, async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true, initialRows: [evidenceRow(2)] });
    await until(() => r.instance.hasPaintedHistory());
    r.disconnect();
    if (answer === 'failed') r.failNextHistory();
    else r.setWindow({ complete: false, truncated_by: ['progress_source_unavailable'] });
    r.firstConnect();
    await until(() => r.reads.length === 2);
    await quiet();
    r.setWindow(null);
    const latest = r.instance.page.querySelector('.chat-scroll-bottom-btn');
    const label = () => latest.getAttribute('aria-label');
    assert.equal(label(), 'Retry loading latest messages');

    r.rows.push(evidenceRow(4, { task: 'next', prefix: 'n', calls: 1 }));  // its first call was never heard
    taskLog(r, 'tool_call_started', 'next', 5, 'n2');
    await quiet();
    bothSay(r, /≥1 tool call\b/, 'next');
    assert.deepEqual(askedFor(r), [['newest', 'open'], ['newest', 'reconnect']]);
    latest.click();
    await until(() => r.reads.length === 3);
    await quiet();
    bothSay(r, /(?<!≥)2 tool calls\b/, 'next');
    assert.notEqual(label(), 'Retry loading latest messages');
});

// The opening read can fail over HTTP before the open too. The open asks it again, after the gap: that is the one read owed
// to work a census listed as running. Failed once more, it waits for Retry, and what is heard since stays a minimum.
for (const listed of ['before the open', 'once it was asked again']) test(`an opening read that failed before and at the first open waits for Retry (work listed ${listed})`, async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true });
    r.failNextHistory();
    await until(() => r.reads.length === 1);
    r.disconnect();
    await quiet();
    assert.equal(r.instance.hasPaintedHistory(), false);
    const census = censusOf(r), job = { activity_id: 'job', tool_calls: 2 };
    if (listed === 'before the open') census(job);
    r.rows.push(evidenceRow(3, { task: 'job', prefix: 'j' }));
    const again = r.hold('newest'); t.after(again);
    r.failNextHistory();
    r.firstConnect();
    await until(() => r.reads.length === 2);
    census(job);
    again();
    await quiet();
    const asked = [['newest', 'open'], ['newest', 'open']];
    assert.deepEqual(askedFor(r), asked);
    const latest = r.instance.page.querySelector('.chat-scroll-bottom-btn');
    assert.equal(latest.getAttribute('aria-label'), 'Retry loading latest messages');
    taskLog(r, 'tool_call_started', 'job', 5, 'j3');
    bothSay(r, /≥1 tool call\b/, 'job');
    await quiet();
    assert.deepEqual(askedFor(r), asked);
    latest.click();
    await until(() => r.reads.length === 3);
    await quiet();
    bothSay(r, /(?<!≥)3 tool calls\b/, 'job');
    assert.notEqual(latest.getAttribute('aria-label'), 'Retry loading latest messages');
});

test('Main left during the covering read of a failed first handshake asks again on its return, still as a recovery', async t => {
    const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true, timelineText: true, initialRows: [evidenceRow(2, { chat_id: 1 })] });
    await until(() => r.instance.hasPaintedHistory());
    const nav = mainNavigation(t, r, 'Settings');
    r.disconnect();
    r.rows.push(evidenceRow(3, { chat_id: 1, calls: 3 }));
    const cover = r.hold('newest'); t.after(cover);
    r.firstConnect();
    await until(() => r.reads.length === 2);
    nav.away();
    await quiet();
    nav.back();
    await until(() => r.reads.length === 3);
    await quiet();
    bothSay(r, /(?<!≥)3 tool calls\b/);
    assert.deepEqual(askedFor(r).slice(1), [['newest', 'reconnect'], ['newest', 'reconnect']]);
});

test('a covering read of a failed first handshake that a hide kept from being sent is made by the return, once', async t => {
    const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true, timelineText: true, initialRows: [evidenceRow(2, { chat_id: 1 })] });
    await until(() => r.instance.hasPaintedHistory());
    r.disconnect();
    r.rows.push(evidenceRow(3, { chat_id: 1, calls: 3 }));
    r.firstConnect();
    r.setHidden(true);
    await quiet();
    assert.deepEqual(askedFor(r), [['newest', 'open']]);
    r.setHidden(false);
    await until(() => r.reads.length === 2);
    await quiet();
    bothSay(r, /(?<!≥)3 tool calls\b/);
    r.setHidden(true); r.setHidden(false);
    await quiet();
    assert.deepEqual(askedFor(r).slice(1), [['newest', 'reconnect']]);
});

// A page opened on Settings leaves Main cold: it has read nothing when the first socket fails, and hears that socket's open
// only when it is shown, before its first answer. That answer is the proof of the call no socket brought; until it comes,
// and if it never does, the calls heard since are a minimum.
for (const failed of [false, true]) test(`a cold Main shown after a failed first handshake counts a minimum until its first read (${failed ? 'failed' : 'covering'} read)`, async t => {
    const r = makeReconnectRoom(t, { chatId: 1, firstOpen: true, timelineText: true, initialRows: [] });
    const nav = mainNavigation(t, r, 'Settings');
    nav.away();
    r.disconnect();
    await quiet();
    assert.deepEqual(r.reads, [], 'the socket failed before this room read anything');
    r.rows.push(evidenceRow(3, { chat_id: 1 }));  // the first of these calls never reached a socket
    r.firstConnect();
    taskLog(r, 'tool_call_started', 'agg', 4, 'a2', 1);
    await quiet();
    assert.deepEqual(r.reads, [], 'nor has the open asked for a room nobody sees');
    const first = r.hold('newest'); t.after(first);
    if (failed) r.failNextHistory();
    nav.back();
    await until(() => r.reads.length === 1);
    bothSay(r, /≥1 tool call\b/);
    first();
    await quiet();
    bothSay(r, failed ? /≥1 tool call\b/ : /(?<!≥)2 tool calls\b/);
    assert.deepEqual(askedFor(r), [['newest', 'open']]);
});

// A Project mounted after the failure never heard that close; its first open says so (ws.js `failedSetup`).
test('a Project mounted after a failed first handshake marks its calls at the open and covers them once', async t => {
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true, initialRows: [evidenceRow(2)] });
    await until(() => r.instance.hasPaintedHistory());
    bothSay(r, /(?<!≥)2 tool calls\b/);
    r.rows.push(evidenceRow(3, { calls: 3 }));
    r.firstConnect({ failedSetup: true });
    bothSay(r, /≥2 tool calls\b/);
    await until(() => r.reads.length === 2);
    await quiet();
    bothSay(r, /(?<!≥)3 tool calls\b/);
    assert.deepEqual(askedFor(r), [['newest', 'open'], ['newest', 'reconnect']]);
});

for (const journal of ['continuous', 'failed', 'whole']) test(`first open ${journal === 'continuous'
    ? 'with continuous viewing keeps the exact count' : `after leaving a painted room marks the gap (${journal} invocation read)`}`, async t => {
    const gap = journal !== 'continuous';
    const exact = /(?<![≥\d])2 tool calls\b/;
    const minimum = /≥2 tool calls\b/;
    const r = makeReconnectRoom(t, { chatId: 2, firstOpen: true, timelineText: true, initialRows: [evidenceRow(2)] });
    await until(() => r.instance.hasPaintedHistory());
    const row = toolRow(r);
    assert.match(rowTitle(row), exact);
    assert.match(cardMeta(r), exact);
    if (gap) {
        r.instance.leave(); r.ws.pause(); r.instance.stay(); r.ws.resume();
        // A progress projection failure does not determine the coverage of the independently read tool journal.
        // Both responses return the same two invocations. A malformed journal line leaves those calls readable.
        const replayed = evidenceRow(2);
        if (journal === 'failed') replayed.tool_evidence.coverage.gaps = ['malformed_jsonl'];
        r.rows[0] = replayed;
        r.pushAssistant(3);
        r.setWindow({ complete: false, truncated_by: ['progress_projection_failed'],
            latest_message: { history_id: 'chat:3', out_of_order: false } });
        r.setAfterCursor(false);
    }
    const release = r.hold('newest');
    t.after(release);
    r.firstConnect();
    await quiet();
    assert.equal(toolRow(r), row);
    assert.match(rowTitle(row), gap ? minimum : exact);
    assert.match(cardMeta(r), gap ? minimum : exact);
    assert.deepEqual(r.reads.map(read => read.reason), gap ? ['open', 'reconnect'] : ['open']);
    assert.equal(r.shown().includes('chat:3'), false, 'the held response has not painted');
    release();
    if (gap) await until(() => r.shown().includes('chat:3'));
    await quiet();
    const recovered = journal === 'failed' ? minimum : exact;
    assert.equal(toolRow(r), row);
    assert.match(rowTitle(row), recovered, 'the invocation read determines count certainty, independently of the room window');
    assert.match(cardMeta(r), recovered);
    assert.equal(r.reads.length, gap ? 2 : 1);
});

for (const screen of ['Settings', 'hidden window']) for (const loss of ['none', 'flood', 'oversized log']) {
    test(`${screen}: held replay preserves final delivery and its count with ${loss === 'none' ? 'no loss' : loss}`, async t => {
        const settings = screen === 'Settings', chatId = settings ? 1 : 2;
        const r = makeReconnectRoom(t, { chatId, timelineText: true, initialRows: [
            evidenceRow(2, { chat_id: chatId }), evidenceRow(3, { task: 'finished', chat_id: chatId }),
            { chat_id: chatId, role: 'assistant', task_id: 'finished', task_attempt: 1, task_terminal_status: 'completed',
                text: 'Earlier end', ts: ts(4), history_id: 'chat:4', history_position: { source: 'chat', offset: 4 } },
        ] });
        await until(() => r.instance.hasPaintedHistory());
        assert.match(rowTitle(toolRow(r)), /(?<!≥)2 tool calls/);
        const finished = rowTitle(toolRow(r, 'finished'));
        assert.ok(finished);
        if (settings) { r.instance.leave(); r.ws.pause(r.instance.keeps.admits, r.instance.keeps.receipt); }
        else r.setHidden(true);
        const log = data => r.rawWs.emit('log', { type: 'log', chat_id: chatId,
            data: { chat_id: chatId, task_id: 'agg', task_attempt: 1, ts: ts(5), ...data } });
        log({ type: 'task_metrics_event', tool_calls: 2, tool_call_counts: { read_file: 2 } });
        if (loss === 'flood') {
            for (let i = 0; i < 501; i++) log({ type: 'tool_call_started', invocation_id: `missed-${i}`, tool: 'read_file' });
        } else if (loss === 'oversized log') {
            // This frame is dropped on its own, keeping the stale A1 metric immediately before the terminal.
            log({ type: 'tool_call_started', task_attempt: 2, invocation_id: 'missed-a2', tool: 'read_file', output: 'x'.repeat(4_000_001) });
        }
        r.rawWs.emit('chat', { role: 'assistant', chat_id: chatId, task_id: 'agg', task_attempt: 1, ts: ts(6),
            text: 'Surviving answer', content: 'Surviving answer', task_terminal_status: 'completed' });
        const release = r.holdHistory(), reads = loss === 'none' ? 1 : 2;
        t.after(release);
        if (settings) { r.instance.stay(); r.ws.resume(); r.instance.back(); }
        else r.setHidden(false);
        const expected = loss === 'none' ? /(?<!≥)2 tool calls/ : /≥2 tool calls/;
        assert.ok(r.messages.querySelectorAll('.chat-bubble').some(row =>
            (row.querySelector('.message')?.innerHTML || row.innerHTML).includes('Surviving answer')));
        assert.match(rowTitle(toolRow(r)), expected);
        assert.match(cardMeta(r), expected);
        assert.equal(rowTitle(toolRow(r, 'finished')), finished);
        await until(() => r.reads.length >= reads);
        await quiet();
        assert.equal(r.reads.length, reads, loss === 'none' ? 'nothing was lost, nothing is covered' : 'one covering history read, no second replay refresh');
        release();
    });
}

for (const returned of ['foreign only', 'covering', 'failed']) {
    test(`a retained Project qualifies both counts only for its lost tool evidence (${returned})`, async t => {
        const [exact, minimum] = [/(?<![≥\d])2 tool calls\b/, /≥2 tool calls\b/];
        const r = makeReconnectRoom(t, { timelineText: true, initialRows: [
            evidenceRow(2), evidenceRow(3, { task: 'finished' }),
            { chat_id: 2, role: 'assistant', task_id: 'finished', task_attempt: 1, task_terminal_status: 'completed',
                text: 'Earlier end', ts: ts(4), history_id: 'chat:4', history_position: { source: 'chat', offset: 4 } },
        ] });
        await until(() => r.instance.hasPaintedHistory());
        const row = toolRow(r), finished = toolRow(r, 'finished');
        assert.match(rowTitle(row), exact);
        assert.match(rowTitle(finished), exact);

        const rooms = createRoomRetirement({ instances: new Map([['project', r.instance]]) });
        rooms.putAway('project');  // uses the actual Project's pending-only admission on the live socket
        const frame = (type, room) => ({ type: 'log', chat_id: 2, project_thread: true,
            data: { type, chat_id: room, task_id: 'agg', task_attempt: 1, invocation_id: 'host-a3', tool: 'read_file', ts: ts(5) } });
        r.rawWs.emit('log', frame('tool_call_started', 7));  // inner address wins over outer address
        r.rawWs.emit('log', frame('llm_usage', 2));
        if (returned !== 'foreign only') {
            r.rawWs.emit('log', frame('tool_call_started', 2));  // no pending row to replay
            r.rows.push(evidenceRow(5, { calls: 3 }));
            r.pushAssistant(6);
        }
        if (returned === 'failed') r.failNextHistory();
        const release = r.hold('newest'); t.after(release);
        r.instance.page.hidden = false;
        rooms.show('project');

        const heldCount = returned === 'foreign only' ? exact : minimum;
        assert.equal(toolRow(r), row);
        assert.match(rowTitle(row), heldCount);
        assert.match(cardMeta(r), heldCount);
        assert.match(rowTitle(finished), exact, 'an already finished card keeps its established count');
        await until(() => r.reads.length >= 2);
        release();
        if (returned === 'covering') await until(() => r.shown().includes('chat:6'));
        await quiet();
        const count = returned === 'covering' ? /(?<!≥)3 tool calls\b/ : heldCount;
        assert.equal(toolRow(r), row);
        assert.match(rowTitle(row), count);
        assert.match(cardMeta(r), count);
        assert.deepEqual(r.reads.map(({ mode, reason }) => [mode, reason]), [['newest', 'open'], ['newest', 'resume']]);
    });
}

// A Project left unheld and shown again may have missed frames (room_retire.js resume): its card's count stays, a known
// minimum on both faces in the same row, until the return's read sent since proves it (R3 item 1).
test('a return to a room left unheld keeps a count a minimum in its row until its read proves it', async (t) => {
    const r = makeReconnectRoom(t, { chatId: 2, timelineText: true });
    await until(() => r.reads.length === 1);
    await quiet();
    r.rawWs.emit('log', { type: 'log', chat_id: 2, data: { type: 'task_started', task_id: 'agg', task_attempt: 1, ts: ts(2) } });
    r.rows.push(evidenceRow(3));
    await r.instance.refreshHistory({ revision: 2 });
    const row = toolRow(r);
    assert.match(rowTitle(row), /(?<!≥)2 tool calls/);
    assert.match(cardMeta(r), /(?<!≥)2 tool calls/);
    r.instance.leave(); r.ws.pause();
    r.rows.push(evidenceRow(4, { calls: 3 }));
    const release = r.holdHistory();
    r.instance.stay(); r.ws.resume();
    await quiet();
    assert.match(rowTitle(toolRow(r)), /≥2 tool calls/, 'frames of the time away may hold calls');
    assert.match(cardMeta(r), /≥2 tool calls/);
    assert.equal(toolRow(r), row, 'in the same row');
    release();
    await until(() => /(?<!≥)3 tool calls/.test(rowTitle(toolRow(r))));
    assert.match(cardMeta(r), /(?<!≥)3 tool calls/, 'the return\'s read proves the count');
    assert.equal(toolRow(r), row);
});

test('a card first seen during recovery cannot vouch for a call missed while away', async t => {
    const r = makeReconnectRoom(t, { chatId: 2, timelineText: true });
    await until(() => r.reads.length === 1);
    await quiet();
    r.instance.leave(); r.ws.pause();
    r.rows.push(evidenceRow(3));
    const release = r.holdHistory();
    r.instance.stay(); r.ws.resume();
    await quiet();
    r.rawWs.emit('log', { type: 'log', chat_id: 2, data: { type: 'tool_call_started', task_id: 'agg', task_attempt: 1,
        invocation_id: 'host-a2', tool: 'read_file', ts: ts(4) } });
    assert.match(rowTitle(toolRow(r)), /≥1 tool call/);
    assert.match(cardMeta(r), /≥1 tool call/);
    release();
    await until(() => /(?<!≥)2 tool calls/.test(rowTitle(toolRow(r))));
    assert.match(cardMeta(r), /(?<!≥)2 tool calls/);
});

test('a cold card from a post-gap read does not take the held card’s delivery gap', async t => {
    const r = makeReconnectRoom(t, { chatId: 2, timelineText: true, initialRows: [evidenceRow(2)] });
    await until(() => r.instance.hasPaintedHistory());
    const old = toolRow(r);
    const cold = evidenceRow(3, { task: 'cold', tool_calls: 2, tool_call_counts: { read_file: 2 } });
    cold.tool_evidence.coverage.live_size = 20; // a global journal bound, with both invocations carried with the count
    const partial = evidenceRow(2);
    partial.tool_evidence.coverage.gaps = ['malformed_jsonl'];
    r.rows.splice(0, 1, partial, cold);
    r.setWindow({ complete: false, truncated_by: ['progress_projection_failed'] });
    r.disconnect(); r.reconnect();
    await until(() => toolRow(r, 'cold'));
    assert.equal(toolRow(r), old);
    assert.match(rowTitle(old), /≥2 tool calls\b/);
    assert.match(rowTitle(toolRow(r, 'cold')), /(?<!≥)2 tool calls\b/);
    assert.match(cardMeta(r, 'cold'), /(?<!≥)2 tool calls\b/);
    assert.deepEqual(r.reads.map(({ mode, reason }) => [mode, reason]), [['newest', 'open'], ['newest', 'reconnect']]);
});

// A page whose projection failed can bring running work without its journal: the room has read none of that work's calls, so
// the next one heard is a minimum. Work whose own journal the same page brought, an empty one too, counts exactly.
for (const gap of [false, true]) test(`a cut ${gap ? 'reconnect' : 'opening'} page leaves a minimum only on the work it brought without its journal`, async t => {
    const working = (n, task, extra = {}) => ({ role: 'assistant', chat_id: 2, task_id: task, is_progress: true, narration: true,
        text: `Working on ${task}`, content: `Working on ${task}`, ts: ts(n), history_id: `progress:${n}`,
        history_position: { source: 'progress', offset: n }, ...extra });
    const brought = [working(2, 'bare'), working(3, 'idle', { tool_evidence: evidenceRow(3, { calls: 0 }).tool_evidence }),
        evidenceRow(4, { task: 'cold', prefix: 'k' })];
    const cut = { complete: false, truncated_by: ['chat_projection_failed', 'progress_projection_failed'] };
    const r = makeReconnectRoom(t, { timelineText: true, ...(gap ? {} : { initialRows: brought }) });
    if (gap) {
        await until(() => r.instance.hasPaintedHistory());
        r.disconnect();
        r.rows.push(...brought);
    }
    r.setWindow(cut);
    if (gap) r.reconnect();
    await until(() => walkCard(r.messages, 'bare') && toolRow(r, 'cold'));
    await quiet();
    const asked = askedFor(r);
    assert.deepEqual(asked, [['newest', 'open'], ...(gap ? [['newest', 'reconnect']] : [])]);
    taskLog(r, 'tool_call_started', 'bare', 5, 'b2');
    taskLog(r, 'tool_call_started', 'idle', 5, 'i1');
    taskLog(r, 'tool_call_started', 'cold', 5, 'k3');
    bothSay(r, /≥1 tool call\b/, 'bare');
    bothSay(r, /(?<!≥)1 tool call\b/, 'idle');
    bothSay(r, /(?<!≥)3 tool calls\b/, 'cold');
    await quiet();
    assert.deepEqual(askedFor(r), asked, 'the minimum asks for nothing by itself');

    r.setWindow(null);
    r.rows.push(evidenceRow(7, { task: 'bare', prefix: 'b' }));
    r.instance.page.querySelector('.chat-scroll-bottom-btn').click();
    await until(() => r.reads.length > asked.length);
    await quiet();
    bothSay(r, /(?<!≥)2 tool calls\b/, 'bare');
});

// Not only a newest page can be cut. An older one, or one around a task, can be the first to draw running work, its
// narration without its journal: the next call heard is a minimum there too, and it asks for nothing. A whole page keeps
// that count exact. Neither closes the room's gap: the next live work still gets the one covering read.
for (const from of ['older', 'around']) for (const cut of [true, false]) test(`after a failed first handshake a ${cut ? 'cut' : 'whole'} ${from} page ${cut
    ? 'leaves a minimum on the work it drew without its journal' : 'keeps the work it drew exact'} and the gap open`, async t => {
    const narration = { role: 'assistant', chat_id: 2, task_id: 'job', is_progress: true, narration: true,
        text: 'Working on it', content: 'Working on it', ts: ts(2), history_id: 'progress:2',
        history_position: { source: 'progress', offset: 2 }, ...(!cut && { tool_evidence: evidenceRow(2, { calls: 0 }).tool_evidence }) };
    const limits = { complete: false, truncated_by: ['page', ...(cut ? ['chat_projection_failed', 'progress_projection_failed'] : [])] };
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true, hasMore: true, initialRows: [{ role: 'assistant', chat_id: 2,
        text: 'Later', content: 'Later', ts: ts(4), history_id: 'chat:4', history_position: { source: 'chat', offset: 4 } }],
        around: () => ({ ok: true, status: 200, json: async () => ({ profile_scope: PREVIEW_SCOPE, messages: [narration], progress: [],
            has_more: false, page_cursor: 'around:1', next_cursor: null, after_cursor: null, window: limits, coverage: null,
            anchor: { state: 'found', history_id: narration.history_id } }) }) });
    await until(() => r.instance.hasPaintedHistory());
    r.disconnect();
    r.firstConnect();
    await quiet();
    if (from === 'older') {
        r.rows.unshift(narration);
        r.setWindow(limits);
        r.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn').click();
    } else await r.instance.revealSource('task:job');
    await until(() => walkCard(r.messages, 'job'));
    await quiet();
    const asked = [['newest', 'open'], ...(from === 'older' ? [['older', 'navigate']] : [])];
    taskLog(r, 'tool_call_started', 'job', 5, 'j1');
    bothSay(r, cut ? /≥1 tool call\b/ : /(?<!≥)1 tool call\b/, 'job');
    await quiet();
    assert.deepEqual(askedFor(r), asked, 'neither the page nor its minimum asks for a read');

    r.setWindow(null);
    r.rows.push(evidenceRow(6, { task: 'next', prefix: 'n', calls: 1 }));  // a call the room never heard
    taskLog(r, 'tool_call_started', 'next', 7, 'n2');
    bothSay(r, /≥1 tool call\b/, 'next');
    await until(() => r.reads.length > asked.length);
    await quiet();
    bothSay(r, /(?<!≥)2 tool calls\b/, 'next');
    assert.deepEqual(askedFor(r), [...asked, ['newest', 'reconnect']]);
});

// A census can name that work as running before such a page is drawn, or after it. The page's own later minimum does not
// settle the gap's read then: the card still waits for its journal, and the one covering read goes out.
for (const from of ['older', 'around']) for (const listed of ['before', 'after']) test(`after a failed first handshake running work listed ${listed} a cut ${from} page draws its card gets the one covering read`, async t => {
    const narration = { role: 'assistant', chat_id: 2, task_id: 'job', is_progress: true, narration: true,
        text: 'Working on it', content: 'Working on it', ts: ts(2), history_id: 'progress:2',
        history_position: { source: 'progress', offset: 2 } };
    const limits = { complete: false, truncated_by: ['page', 'chat_projection_failed', 'progress_projection_failed'] };
    let place, arounds = 0;
    const placed = new Promise(resolve => { place = resolve; });
    const r = makeReconnectRoom(t, { firstOpen: true, timelineText: true, hasMore: true, initialRows: [{ role: 'assistant', chat_id: 2,
        text: 'Later', content: 'Later', ts: ts(4), history_id: 'chat:4', history_position: { source: 'chat', offset: 4 } }],
        around: () => { arounds += 1; return placed.then(() => ({ ok: true, status: 200, json: async () => ({ profile_scope: PREVIEW_SCOPE,
            messages: [narration], progress: [], has_more: false, page_cursor: 'around:1', next_cursor: null, after_cursor: null,
            window: limits, coverage: null, anchor: { state: 'found', history_id: narration.history_id } }) })); } });
    await until(() => r.instance.hasPaintedHistory());
    r.disconnect();
    r.firstConnect();
    await quiet();
    r.rows.unshift(narration);
    r.setWindow(limits);
    const older = r.hold('older'); t.after(older);
    if (from === 'older') r.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn').click();
    else void r.instance.revealSource('task:job');
    await until(() => arounds + r.reads.length === 2);
    r.setWindow(null);
    r.rows.push(evidenceRow(6, { task: 'job', prefix: 'j' }));
    const asked = [['newest', 'open'], ...(from === 'older' ? [['older', 'navigate']] : [])];
    const census = () => censusOf(r)({ activity_id: 'job', tool_calls: 2 });
    const land = async () => { older(); place(); await until(() => walkCard(r.messages, 'job')); };
    if (listed === 'before') census(); else await land();
    await quiet();
    assert.deepEqual(askedFor(r), asked, listed === 'before' ? 'the page on its way goes first' : 'the cut page alone asks for nothing');
    if (listed === 'before') await land(); else census();
    await until(() => r.reads.length > asked.length);
    await quiet();
    bothSay(r, /(?<!≥)2 tool calls\b/, 'job');
    census();
    await quiet();
    assert.deepEqual(askedFor(r), [...asked, ['newest', 'reconnect']]);
});

test('an unrelated cut after covering a delivery gap does not stamp it on a later live card', async t => {
    const r = makeReconnectRoom(t, { chatId: 2, timelineText: true, initialRows: [evidenceRow(2)] });
    await until(() => r.instance.hasPaintedHistory());
    r.disconnect(); r.reconnect();
    await until(() => r.reads.length === 2);
    await quiet();
    assert.match(rowTitle(toolRow(r)), /(?<!≥)2 tool calls\b/);
    r.setAfterCursor(false);
    r.setWindow({ complete: false, truncated_by: ['progress_projection_failed'] });
    const before = r.reads.length;
    await r.instance.refreshHistory({ revision: 2 });
    assert.ok(r.reads.length > before);
    await quiet();
    r.rawWs.emit('log', { type: 'log', chat_id: 2, data: { type: 'tool_call_started', task_id: 'new-live', task_attempt: 1,
        invocation_id: 'first', tool: 'read_file', ts: ts(4) } });
    assert.match(rowTitle(toolRow(r, 'new-live')), /(?<!≥)1 tool call\b/);
    assert.match(cardMeta(r, 'new-live'), /(?<!≥)1 tool call\b/);
});

// An aggregate-only row the owner opened stays the same open, focused row when the Project comes back before its read
// lands and a retry clears the estimate meanwhile: it says it is loading until the read speaks (R3 item 2).
for (const order of ['retry first', 'history first', 'return twice']) test(`an opened aggregate-only row survives a return: ${order}`, async (t) => {
    const historyFirst = order === 'history first';
    const r = makeReconnectRoom(t, { chatId: 2, timelineText: true });
    await until(() => r.reads.length === 1);
    await quiet();
    const log = data => r.rawWs.emit('log', { type: 'log', chat_id: 2, data: { task_id: 'agg', ts: ts(2), ...data } });
    log({ type: 'task_started', task_attempt: 1 });
    log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 3, tool_call_counts: { read_file: 3 } });
    if (order === 'return twice') log({ type: 'llm_round_error', task_attempt: 1, error: 'temporary provider error' });
    const row = toolRow(r), timeline = walkCard(r.messages, 'agg').querySelector('[data-live-timeline]');
    assert.match(rowTitle(row), /(?<!≥)3 tool calls/);
    const toggle = row.querySelector('[data-live-line-toggle]');
    for (const listener of timeline.listeners.get('keydown')) listener({ key: 'Enter', target: toggle,
        preventDefault() {}, stopPropagation() {} });
    nextFrame();
    toggle.focus();
    const kept = () => [toolRow(r) === row, toggle.getAttribute('aria-expanded'), globalThis.document.activeElement === toggle];
    assert.deepEqual(kept(), [true, 'true', true]);
    r.instance.leave(); r.ws.pause();
    r.rows.push(evidenceRow(3, { attempt: 2, prefix: 'b', tool_calls: 2 }));
    const release = r.holdHistory();
    r.instance.stay(); r.ws.resume();
    await quiet();  // the return's read asked, its order taken
    if (historyFirst) { release(); await until(() => /2 tool calls/.test(rowTitle(toolRow(r)))); }
    log({ type: 'task_started', task_attempt: 2 });
    await quiet();
    assert.deepEqual(kept(), [true, 'true', true], 'the open row and its focus stay while the read is out');
    if (!historyFirst) {
        assert.match(rowTitle(row), /Tool calls/, 'it says the saved history is loading');
        if (order === 'return twice') {
            const notes = walkCard(r.messages, 'agg').querySelector('[data-live-count]');
            assert.equal(notes.textContent, '2 notes');
            r.instance.leave(); r.ws.pause(); await quiet();
            release(); await quiet();
            assert.deepEqual(kept(), [true, 'true', true], 'cancelling the first read does not paint or focus the room away');
            assert.equal(notes.textContent, '2 notes', 'the Notes tally stays with its retained DOM');
            r.instance.stay();
            assert.equal(toolRow(r), undefined, 'stay paints the owed removal before the next read');
            assert.deepEqual([notes.hidden, notes.textContent], [true, '']);
            r.ws.resume();
            await until(() => /2 tool calls/.test(rowTitle(toolRow(r))));
            assert.equal(toolRow(r).querySelector('[data-live-line-toggle]').getAttribute('aria-expanded'), 'true');
            return;
        }
        release();
        await until(() => /2 tool calls/.test(rowTitle(toolRow(r))));
    }
    assert.match(rowTitle(row), historyFirst ? /(?<!≥)2 tool calls/ : /≥2 tool calls/,
        historyFirst ? 'the read sent after the return proves the retry\'s count' : 'a read sent before the retry was known does not');
    assert.deepEqual(kept(), [true, 'true', true], 'the same open row keeps its focus');
});
