// A Project room that is left keeps its content while it leaves and stays whole while it is away (room_retire.js):
// out of the live instances, marked leaving and inert while its exit runs, then hidden and quiet but kept; back as the
// same room, its selection given back and its frames flowing again. Every visited room stays (parent decision
// 2026-11-04): only its project going away lets one go; its socket view carries only its own sends' custody while away.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createCatchUp, createHeldAdmission, createRoomRetirement, roomSocket } from '../modules/room_retire.js';

function room({ hidden = false, pending = false } = {}) {
    const page = { hidden, inert: false, dataset: {}, contains: (node) => node?.room === r };
    const r = { page, calls: [],
        leave() { this.calls.push('leave'); }, stay() { this.calls.push('stay'); }, destroy() { this.calls.push('destroy'); },
        closeTransient() { this.calls.push('transient'); }, hasPendingWork: () => pending,
        ws: { paused: false, pause() { this.paused = true; }, resume() { this.paused = false; } } };
    return r;
}

function world() {
    const instances = new Map();
    const cancelled = [];
    const rooms = createRoomRetirement({ instances, cancelPaint: (pid) => cancelled.push(pid) });
    return { instances, cancelled, rooms };
}

test('a room on screen leaves whole for its exit, then is kept away: hidden, quiet, not destroyed', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.retire('p1');
    assert.equal(w.instances.has('p1'), false);
    assert.equal(w.rooms.retiring.get('p1'), r);
    assert.deepEqual([r.page.inert, 'leaving' in r.page.dataset, r.calls, r.ws.paused], [true, true, ['transient', 'leave'], true],
        'another place replaced it: its reader closes and its playback pauses before it leaves');
    assert.deepEqual(w.cancelled, ['p1'], 'its history paint is cancelled');
    w.rooms.settle('p1', r);  // its exit has run
    assert.deepEqual([r.page.inert, 'leaving' in r.page.dataset, r.page.hidden], [false, false, true]);
    assert.deepEqual(r.calls, ['transient', 'leave'], 'still left: no stay, no destroy');
    assert.equal(w.instances.get('p1'), r, 'kept among the instances, away');
    assert.equal(w.rooms.retiring.size, 0);
    w.rooms.show('p1');
    assert.deepEqual([r.calls.at(-1), r.ws.paused], ['stay', false], 'back: it stays and hears its frames again');
});

test('back, a room takes the last census at once, dated before anything it saw live; a new room is not treated as back', () => {
    const instances = new Map();
    const census = { works: [] };
    const hydrated = [];
    const rooms = createRoomRetirement({ instances, latestState: () => census });
    const r = room();
    r.hydrateStateSnapshot = (...args) => hydrated.push(args);
    instances.set('p1', r);
    rooms.show('p1');
    assert.deepEqual(hydrated, [], 'never away: nothing to catch up');
    rooms.putAway('p1');
    r.page.hidden = false;
    rooms.show('p1');
    assert.deepEqual(hydrated, [[census, 0]]);
});

test('a room merely suspended (Main behind another place, a hidden window) keeps its reader and its playback', () => {
    const w = world();
    const main = room();
    w.rooms.suspend(main);
    assert.deepEqual([main.calls, main.ws.paused], [['leave'], true], 'quiet, but nothing it opened or plays is touched');
    w.rooms.restore(main);
    assert.deepEqual([main.calls.at(-1), main.ws.paused], ['stay', false]);
});

test('a project going away while its room leaves is let go once the exit settles, not kept hidden', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.retire('p1');     // closing the panel of a project being deleted …
    w.rooms.forget('p1');     // … and the registry's word arrives during its exit
    assert.equal(r.calls.includes('destroy'), false, 'still leaving: its exit runs first');
    w.rooms.settle('p1', r);
    assert.deepEqual([r.calls.at(-1), w.instances.has('p1')], ['destroy', false], 'its exit settled: let go');
    w.rooms.forget();
    assert.equal(r.calls.filter((c) => c === 'destroy').length, 1, 'once');
});

test('a room going away that holds work only it can finish is let go on a later read once that work has ended', () => {
    const w = world();
    let pending = true;
    const r = room();
    r.hasPendingWork = () => pending;
    w.instances.set('p1', r);
    w.rooms.putAway('p1');
    w.rooms.forget('p1');
    assert.equal(w.instances.get('p1'), r, 'its staged files or unsaved send keep it');
    pending = false;
    w.rooms.forget();  // the next projects read (app.js names the projects still deleting, here none new)
    assert.deepEqual([r.calls.at(-1), w.instances.has('p1')], ['destroy', false]);
});

test('a room shown again is wanted: an earlier going-away word no longer lets it go', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.forget('p1');  // the word arrives while it is on screen: nothing to let go yet
    assert.equal(w.instances.get('p1'), r);
    w.rooms.show('p1');    // the owner opens it again (the deletion was undone or refused)
    w.rooms.putAway('p1');
    w.rooms.forget();
    assert.deepEqual([w.instances.get('p1'), r.calls.includes('destroy')], [r, false]);
});

test('the registry retires a room kept away; only work only it can finish keeps it', () => {
    const w = world();
    const plain = room(), pending = room({ pending: true }), shown = room();
    w.instances.set('plain', plain); w.rooms.putAway('plain');
    w.instances.set('pending', pending); w.rooms.putAway('pending');
    w.instances.set('shown', shown);
    for (const pid of ['plain', 'pending', 'shown']) w.rooms.forget(pid);
    assert.deepEqual([...w.instances.keys()], ['pending', 'shown']);
    assert.equal(plain.calls.at(-1), 'destroy');
});

test('a hidden room has nothing to show leaving: it stays away as it is', () => {
    const w = world();
    const r = room({ hidden: true });
    w.instances.set('p1', r);
    w.rooms.retire('p1');
    assert.equal(w.instances.get('p1'), r);
    assert.equal(w.rooms.retiring.size, 0);
    assert.equal(r.calls.includes('destroy'), false);
});

test('reopened during its exit it is the same room; a late put-away of a replaced room destroys only itself', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.retire('p1');
    w.rooms.settle('p1', undefined, false);  // reopened
    assert.equal(w.instances.get('p1'), r);
    assert.equal(r.calls.includes('destroy'), false);
    w.rooms.retire('p1');
    const next = room();
    w.instances.set('p1', next);  // a new room took its place meanwhile
    w.rooms.settle('p1', r);
    assert.deepEqual(r.calls.at(-1), 'destroy', 'the old room destroys itself');
    assert.equal(w.instances.get('p1'), next, 'the new room is untouched');
    w.rooms.settle('p1', r);
    assert.equal(r.calls.filter((c) => c === 'destroy').length, 1, 'once');
});

test('left, reopened and left again: the first exit ending late settles nothing, the second puts the room away', () => {
    const w = world();
    const r = room();
    w.instances.set('p1', r);
    w.rooms.retire('p1');
    const [first] = w.rooms.exits();
    w.rooms.settle('p1', undefined, false);  // reopened during its exit …
    w.rooms.retire('p1');                     // … and left again
    const [second] = w.rooms.exits();
    assert.deepEqual([first[0], first[1], second[0], second[1]], ['p1', r, 'p1', r], 'the same room, leaving twice');
    w.rooms.settle(...first.slice(0, 2), true, first[2]);  // the first exit's motion ends during the second
    assert.equal(w.rooms.retiring.get('p1'), r, 'still leaving: its words stay while the second exit runs');
    assert.deepEqual([r.page.hidden, r.page.inert, 'leaving' in r.page.dataset], [false, true, true]);
    w.rooms.settle(...second.slice(0, 2), true, second[2]);
    assert.deepEqual([r.page.hidden, w.instances.get('p1')], [true, r], 'the second exit puts it away');
    assert.deepEqual(w.rooms.exits(), []);
});

test('every visited room stays away whole, however many: A→…→A returns the same room at once, none evicted', () => {
    const w = world();
    const visited = Array.from({ length: 24 }, (_, index) => [`p${index}`, room({ pending: index === 3 })]);
    for (const [pid, r] of visited) { w.instances.set(pid, r); w.rooms.putAway(pid); }
    assert.equal(w.instances.size, 24, 'stateless or not, no room is let go');
    assert.equal(visited.some(([, r]) => r.calls.includes('destroy')), false);
    assert.equal(visited[3][1].page.dataset.pendingWork, '1', 'one holding work only it can finish is marked');
    const [first, a] = visited[0];
    a.page.hidden = false;
    w.rooms.show(first);
    assert.deepEqual([w.instances.get(first), a.calls.at(-1), a.ws.paused], [a, 'stay', false], 'the same room, at once');
    // Only the registry's word that a project is going away lets a room go, never one holding work only it can finish.
    for (const [pid] of visited.slice(1, 5)) w.rooms.forget(pid);
    assert.deepEqual([1, 2, 3, 4].map((index) => visited[index][1].calls.includes('destroy')), [true, true, false, true]);
    assert.equal(w.instances.size, 21);
});

test("each room's own selection is kept when it leaves and given back when it returns", (t) => {
    const ranges = [];
    let selection = null;
    const previous = globalThis.document;
    globalThis.document = undefined;
    t.after(() => { globalThis.document = previous; });
    const doc = {
        getSelection: () => ({
            get rangeCount() { return selection ? 1 : 0; },
            get isCollapsed() { return !selection; },
            get anchorNode() { return selection?.start; },
            get focusNode() { return selection?.end; },
            getRangeAt: () => ({ startContainer: selection.start, startOffset: selection.from,
                endContainer: selection.end, endOffset: selection.to }),
            removeAllRanges: () => { selection = null; },
            addRange: (range) => { selection = range; ranges.push(range); },
        }),
        createRange: () => ({ setStart(node, offset) { this.start = node; this.from = offset; },
            setEnd(node, offset) { this.end = node; this.to = offset; } }),
    };
    const w = world();
    const a = room(), b = room();
    for (const r of [a, b]) r.page.ownerDocument = doc;
    const inA = { room: a, isConnected: true }, inB = { room: b, isConnected: true };
    w.instances.set('a', a);
    selection = { start: inA, from: 2, end: inA, to: 9 };  // the owner selects in A …
    w.rooms.putAway('a');
    w.instances.set('b', b);
    selection = { start: inB, from: 0, end: inB, to: 4 };  // … then something else in B
    w.rooms.putAway('b');
    assert.equal(a.keptRanges.length, 1);
    w.rooms.show('a');
    w.rooms.restoreSelection(a);
    assert.deepEqual([selection.start, selection.from, selection.end, selection.to], [inA, 2, inA, 9], 'A gets its own back');
    w.rooms.show('b');
    w.rooms.restoreSelection(b);
    assert.deepEqual([selection.start, selection.from, selection.to], [inB, 0, 4], 'and B its own');
    assert.equal(w.instances.size, 2, 'both rooms stay');
});

test('a room away hears only its own sends\' custody; back, it hears everything and catches up as after a reconnect', () => {
    const listeners = new Map();
    let connected = true;
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => connected, send: (frame) => ({ status: 'sent', frame }), ws: { readyState: 1 },
    };
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'log', 'outbound_sent', 'outbound_dropped', 'open', 'close']) {
        socket.on(event, (msg) => heard.push([event, msg]));
    }
    const count = () => [...listeners.values()].reduce((total, set) => total + set.size, 0);
    assert.equal(count(), 6);
    socket.pause();
    assert.equal(count(), 4, 'away, only custody listens: chat (filtered), outbound_sent, outbound_dropped, close');
    assert.equal(socket.isConnected(), false, 'and the room treats its live facts as not current');
    ws.emit('log', { data: {} });
    ws.emit('chat', { role: 'assistant', content: 'later' });
    ws.emit('chat', { role: 'user', client_message_id: 'm1' });
    ws.emit('chat', { role: 'system', system_type: 'initialization_notice' });
    // A task's incident still reaches it (it toasts, chat.js); its ordinary progress does not.
    ws.emit('chat', { role: 'system', is_progress: true, task_id: 't1', task_incident: 'deadline' });
    ws.emit('chat', { role: 'assistant', is_progress: true, task_id: 't1', content: 'narration' });
    ws.emit('chat', { role: 'system', task_incident: 'deadline' });  // not raised in a task's progress
    ws.emit('outbound_sent', { clientMessageId: 'm1' });
    ws.emit('outbound_dropped', { clientMessageId: 'm2' });
    ws.emit('close');  // a disconnect puts the room's unsaved sends in doubt; chat.js draws it on the return
    ws.emit('open', { previouslyConnected: true });  // the real socket reconnects while the room is away
    assert.deepEqual(heard.map(([event, msg]) => [event, msg?.role || msg?.clientMessageId || '']),
        [['chat', 'user'], ['chat', 'system'], ['chat', 'system'], ['outbound_sent', 'm1'], ['outbound_dropped', 'm2'], ['close', '']]);
    assert.equal(heard[2][1].task_incident, 'deadline');
    heard.length = 0;
    socket.resume();
    assert.equal(count(), 6);
    assert.deepEqual(heard, [['open', { previouslyConnected: true, resumed: true }]], 'back: one catch-up shared with the return paint');
    ws.emit('log', { data: {} });
    assert.equal(heard.at(-1)[0], 'log');
    assert.equal(socket.send({ type: 'chat' }).status, 'sent');
    assert.equal(socket.ws.readyState, 1);
    // Away while the socket is down: back, it waits for the real open instead of claiming one. The socket's own
    // observation reaches the room only while it is back, as its other live facts do.
    socket.pause();
    connected = false;
    ws.serverAnswersWhileDown = () => true;
    assert.equal(socket.serverAnswersWhileDown(), false, 'away, the room claims nothing about the socket');
    heard.length = 0;
    socket.resume();
    assert.equal(socket.serverAnswersWhileDown(), true);
    assert.deepEqual(heard, []);
    ws.emit('open', { previouslyConnected: true });
    assert.deepEqual(heard.map(([event]) => event), ['open']);
});

test('a catch-up read still out after its bound is said once and unsaid when it settles; a room leaving says nothing', async () => {
    const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
    let changes = 0;
    const catchUp = createCatchUp(() => { changes += 1; }, 20);
    catchUp.begin(() => true);
    catchUp.end();  // settled within the bound: no Updating at all
    await wait(40);
    assert.deepEqual([catchUp.active, changes], [false, 0]);
    catchUp.begin(() => true);
    await wait(40);
    assert.deepEqual([catchUp.active, changes], [true, 1], 'still out after the bound: said');
    catchUp.end();
    assert.deepEqual([catchUp.active, changes], [false, 2], 'settled: unsaid');
    catchUp.end();
    assert.equal(changes, 2, 'an end with nothing said changes nothing');
    catchUp.begin(() => false);  // the room left before the bound
    await wait(40);
    assert.deepEqual([catchUp.active, changes], [false, 2]);
    catchUp.begin(() => true);
    await wait(40);
    catchUp.cancel();  // leaving: its return reads, and says so, anew
    assert.deepEqual([catchUp.active, changes], [false, 3]);
    catchUp.begin(() => true);
    catchUp.cancel();
    await wait(40);
    assert.deepEqual([catchUp.active, changes], [false, 3], 'a cancelled bound never fires');
});

test('a return\'s read is the one ↓ waits for while it is out; an earlier read\'s end or a room leaving clears nothing newer', () => {
    const catchUp = createCatchUp(() => {}, 20);
    assert.equal(catchUp.reading, null, 'an opening room is back from nowhere');
    const first = Promise.resolve(), second = Promise.resolve();
    catchUp.begin(() => true, first);
    assert.equal(catchUp.reading, first, 'out from the return on, before any request');
    catchUp.begin(() => true, second);  // the socket closed and opened again before it settled
    catchUp.end(first);
    assert.equal(catchUp.reading, second, 'an earlier read settling changes nothing');
    catchUp.end(second);
    assert.equal(catchUp.reading, null, 'settled, failed or not: the room holds what it has and says so');
    catchUp.begin(() => true, first);
    catchUp.cancel();  // the room left
    assert.equal(catchUp.reading, null);
    catchUp.end(first);
    assert.equal(catchUp.reading, null);
});

test('catch-up retry requires an attempted unconfirmed read, not a bare absence', () => {
    const catchUp = createCatchUp(() => {});
    catchUp.confirmWindow({ recentVersion: 1 });
    catchUp.cancel(1);
    assert.equal(catchUp.owed, true);
    assert.equal(catchUp.retry, false);
    const read = Promise.resolve();
    catchUp.begin(() => true, read, 1);
    assert.equal(catchUp.retry, false, 'a pending attempt is not a failure');
    catchUp.cancel(1);
    assert.equal(catchUp.retry, true, 'a started catch-up interrupted by disconnect is retryable');
    catchUp.confirmWindow({ recentVersion: 2 });
    assert.equal(catchUp.retry, false);
    catchUp.cancel(3);
    catchUp.confirmWindow({ recentVersion: 3 });
    assert.equal(catchUp.retry, true, 'a response begun before the latest absence confirms nothing');
    catchUp.confirmWindow({ recentVersion: 4 });
    catchUp.begin(() => true, read, 4);
    catchUp.end(read);
    assert.equal(catchUp.retry, true, 'a completed catch-up without confirmation failed');
    catchUp.confirmWindow({ recentVersion: 5 });
    assert.equal(catchUp.retry, false);
});

test('catch-up is owed from absence through failure, and only a read begun after it confirms the present', () => {
    const catchUp = createCatchUp(() => {});
    assert.equal(catchUp.owed, false);
    catchUp.cancel(5);
    assert.equal(catchUp.owed, true, 'before begin, the retained window is already unconfirmed');
    catchUp.confirmWindow({ recentVersion: 5 });
    assert.equal(catchUp.owed, true, 'an interrupted read may still return, but predates the absence');
    const read = Promise.resolve();
    catchUp.begin(() => true, read, 5);
    catchUp.end(read);
    assert.equal(catchUp.owed, true, 'settled, including failure, is not confirmation');
    catchUp.confirmWindow({ recentVersion: 6 });
    assert.equal(catchUp.owed, false);
    catchUp.cancel(7);
    catchUp.end(read);
    catchUp.confirmWindow({ recentVersion: 6 });
    assert.equal(catchUp.owed, true, 'a repeated disconnect cannot inherit an earlier success');
    catchUp.confirmWindow({ recentVersion: 8 });
    assert.equal(catchUp.owed, false);
});

test('a newest read that failed part-way discharges no absence; one bounded only by its page does', () => {
    const catchUp = createCatchUp(() => {});
    catchUp.cancel(5);
    catchUp.confirmWindow({ recentVersion: 6, window: { complete: false, truncated_by: ['quota', 'chat_projection_failed'] } });
    assert.equal(catchUp.owed, true, 'the rows after a projection fault are missing: this is not the present');
    catchUp.confirmWindow({ recentVersion: 7, window: { complete: false, truncated_by: ['progress_projection_failed'] } });
    catchUp.confirmWindow({ recentVersion: 8, reason_code: 'history_source_unavailable', window: { complete: false } });
    assert.equal(catchUp.owed, true);
    catchUp.confirmWindow({ recentVersion: 9, window: { complete: false, truncated_by: ['quota'] } });
    assert.equal(catchUp.owed, false, 'a whole read bounded by its page is current');
});

test('a partial newest read owes repair even without an absence; a later whole read settles it', () => {
    const catchUp = createCatchUp(() => {});
    assert.equal(catchUp.confirmWindow({ recentVersion: 1, window: { truncated_by: ['quota', 'chat_projection_failed'] } }), false);
    assert.equal(catchUp.owed, true, 'partial data must not become a reusable present');
    catchUp.confirmWindow({ recentVersion: 1 });
    assert.equal(catchUp.owed, true, 'only a newer read can repair it');
    assert.equal(catchUp.confirmWindow({ recentVersion: 2, window: { truncated_by: ['quota'] } }), true);
    assert.equal(catchUp.owed, false);
});

test('settling waits out each catch-up read a reconnect begins meanwhile, and stops for a room no longer current', async () => {
    const catchUp = createCatchUp(() => {}, 20);
    const opens = [];
    // As chat.js `open` does: a read's own settling ends its feedback before its promise answers.
    const read = () => { const promise = new Promise(resolve => opens.push(resolve)).then(() => catchUp.end(promise)); return promise; };
    const first = read();
    catchUp.begin(() => true, first);
    let settled = false;
    void catchUp.settled(() => true).then(() => { settled = true; });
    catchUp.begin(() => true, read());  // the socket closed and opened again before the first read answered
    opens[0]();
    await new Promise(setImmediate);
    assert.equal(settled, false, 'the later reconnect\'s read decides');
    opens[1]();
    await new Promise(setImmediate);
    assert.equal(settled, true);
    let current = true, stopped = false;
    catchUp.begin(() => true, read());
    void catchUp.settled(() => current).then(() => { stopped = true; });
    catchUp.begin(() => true, read());
    current = false;
    opens[2]();
    await new Promise(setImmediate);
    assert.equal(stopped, true, 'a read still out keeps no one waiting who left');
});

test("a room's socket view carries the page's profile proofs, the saved-preview permission included, also while away", () => {
    let canShow = true, foreign = false;
    const ws = {
        on: () => () => {}, isConnected: () => true, send: () => ({ status: 'sent' }), ws: { readyState: 1 },
        canShowSavedProfile: () => canShow, foreignProfile: () => foreign, servingProfileScope: () => 'scope-1',
    };
    const socket = roomSocket(ws);
    assert.equal(socket.canShowSavedProfile(), true, 'the page socket may paint the saved preview: so may the room');
    assert.equal(socket.foreignProfile(), false);
    assert.equal(socket.servingProfileScope(), 'scope-1');
    socket.pause();
    assert.equal(socket.canShowSavedProfile(), true, "away, the proof is the page's and is not paused");
    canShow = false;  // e.g. a disconnect the current socket has not yet re-proven, the profile still the same
    assert.equal(socket.canShowSavedProfile(), false, 'a page socket that may not paint keeps the room from painting');
    assert.equal(socket.foreignProfile(), false, 'the two proofs are independent');
    socket.resume();
    assert.equal(socket.canShowSavedProfile(), false, 'back, the same room still follows the page socket');
    canShow = true;
    assert.equal(socket.canShowSavedProfile(), true, 'and paints again once the page socket permits it');
    foreign = true;
    assert.equal(socket.foreignProfile(), true);
    assert.equal(roomSocket({ on: () => () => {} }).canShowSavedProfile(), false, 'a socket without the proof permits nothing');
});

// Owner 2026-12-10: a room in a hidden window keeps what it hears undrawn and gives it to its handlers, in order, when
// shown. Its sends' outcome comes at once; a close drops what was kept (its reconnect reads that gap); past the bound it
// keeps nothing and returns as from away.
test('a room in a hidden window keeps its frames for its return, its sends\' outcome heard at once', () => {
    const listeners = new Map();
    let connected = true;
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => connected, send: () => ({ status: 'sent' }), ws: { readyState: 1 }, servingProfileScope: () => scope,
    };
    let scope = 'scope-a';
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'log', 'outbound_sent', 'close', 'open']) socket.on(event, (msg) => heard.push([event, msg?.n ?? '']));
    socket.hold();
    assert.equal(socket.holding, true);
    assert.equal(socket.isConnected(), true, 'a held room is live, not away');
    ws.emit('chat', { n: 1 }); ws.emit('log', { n: 2 }); ws.emit('outbound_sent', { n: 3 }); ws.emit('chat', { n: 4 });
    assert.deepEqual(heard, [['outbound_sent', 3]], 'only the send\'s outcome is heard while hidden');
    socket.release();
    assert.deepEqual(heard.slice(1), [['chat', 1], ['log', 2], ['chat', 4]], 'shown: what it kept, in order, at once');
    ws.emit('chat', { n: 5 });
    assert.deepEqual(heard.at(-1), ['chat', 5], 'and live again');

    heard.length = 0;
    socket.hold();
    ws.emit('chat', { n: 6 }); ws.emit('close'); connected = false; ws.emit('chat', { n: 7 });
    connected = true; ws.emit('open', { n: 8 });
    socket.release();
    assert.deepEqual(heard, [['close', ''], ['chat', 7], ['open', 8]], 'a close drops what came before it; its reconnect reads that');

    heard.length = 0;
    socket.hold();
    for (let n = 0; n < 501; n += 1) ws.emit('chat', { n });
    socket.release();
    assert.deepEqual(heard, [['open', '']], 'past its bound it kept nothing and returns as from away');

    heard.length = 0;
    socket.hold();
    ws.emit('chat', { n: 9 });
    socket.pause();
    socket.resume();
    assert.deepEqual(heard, [['open', '']], 'put away meanwhile, its return reads as from away; nothing kept is drawn');
    assert.equal(socket.holding, false);

    // A page no profile serves yet (ws.js: '' until `connection_profile`): live, its frames pass as before; kept, '' proves
    // nothing, so its return reads instead of replaying them.
    heard.length = 0;
    scope = '';
    ws.emit('chat', { n: 10 });
    socket.hold();
    ws.emit('chat', { n: 11 });
    socket.release();
    assert.deepEqual(heard, [['chat', 10], ['open', '']], 'live: drawn; kept unscoped: read on return');

    // The host's echo of a sent row, or its refusal, is settled the moment it comes (`receipt`), whatever a close or the
    // bound then does to what was kept; the row itself is drawn on return like any other, and another kind waits.
    scope = 'scope-a';
    heard.length = 0;
    const receipts = [];
    socket.hold(() => true, (msg) => receipts.push(msg.n));
    ws.emit('chat', { n: 12, role: 'user' });
    ws.emit('chat', { n: 13, role: 'system', system_type: 'initialization_notice' });
    ws.emit('chat', { n: 14, role: 'assistant' });
    assert.deepEqual([receipts, heard], [[12, 13], []], 'settled at once, nothing drawn');
    ws.emit('close');
    socket.release();
    assert.deepEqual([receipts, heard], [[12, 13], [['close', '']]], 'a close drops what was kept, not what was settled');
});

// The page socket gives each frame to every subscriber of its type and again as `message` (ws.js). A held room asks its
// own routing once per frame, before counting or weighing it: another room's frames cost it nothing, and a frame from a
// socket or serving profile other than the one it is shown on is never given to it; that gap is read on return.
test('a held room asks about each frame once, before counting it, and gives nothing of an earlier socket or profile', () => {
    const listeners = new Map();
    let scope = 'scope-a';
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => true, ws: { id: 1 }, servingProfileScope: () => scope,
    };
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'chat', 'message', 'open']) socket.on(event, (msg) => heard.push([event, msg?.n ?? '']));
    const asked = [];
    let weighed = 0;
    const frame = (n, room) => ({ n, room, toJSON() { weighed += 1; return { n, room }; } });
    const both = (msg) => { ws.emit('message', msg); ws.emit('chat', msg); };
    socket.hold((event, msg) => { asked.push([event, msg.n]); return event !== 'message' && msg.room === 'mine'; });
    for (let n = 0; n < 600; n += 1) both(frame(n, 'other'));
    both(frame(600, 'mine'));
    assert.equal(asked.length, 1202, 'one question per frame and event, never per subscriber');
    assert.equal(weighed, 1, 'only the frame it keeps is weighed, once');
    socket.release();
    assert.deepEqual(heard, [['chat', 600], ['chat', 600]], 'its own frame, to each subscriber, past 600 of another room');

    heard.length = 0;
    socket.hold((event) => event !== 'message');
    both(frame(1, 'mine'));
    ws.ws = { id: 2 };  // a new socket whose close this room did not hear
    both(frame(2, 'mine'));
    socket.release();
    assert.deepEqual(heard, [['chat', 2], ['chat', 2], ['open', '']], 'the earlier socket\'s frame is a gap, read on return');

    heard.length = 0;
    socket.hold((event) => event !== 'message');
    both(frame(3, 'mine'));
    scope = 'scope-b';  // the serving profile changed
    socket.release();
    assert.deepEqual(heard, [['open', '']], 'a frame of another serving profile is never given to the room');

    // A frame kept with no socket to prove it (none open yet, or one gone): no proof matches nothing, read on return.
    heard.length = 0;
    socket.hold((event) => event !== 'message');
    ws.ws = null;
    both(frame(4, 'mine'));
    socket.release();
    ws.ws = { id: 3 };
    assert.deepEqual(heard, [['open', '']], 'a frame of no proven socket is never given to the room');
});

// The page socket's real handshake (ws.js): `connect` empties the serving scope, `open` comes under it, and the core's
// `connection_profile` (its first frame) sets it before any other frame passes. A room in a hidden window across a
// reconnect gives its handlers that open first, then the profile and what came after it: one open, one read. A frame
// kept before the profile was known is uncertain once a scope serves; past the bound only the open and profile stay.
test('a held room replays a reconnect in its true order and hears one open, however much it could not keep', () => {
    const listeners = new Map();
    let scope = 'scope-a', foreign = false;
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => true, ws: { id: 1 }, servingProfileScope: () => scope, foreignProfile: () => foreign,
    };
    const reconnect = (id) => { ws.emit('close'); ws.ws = { id }; scope = ''; ws.emit('open', { n: 'open' }); };
    const profile = (next) => { scope = next; ws.emit('connection_profile', { n: 'profile' }); };
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['chat', 'close', 'open', 'connection_profile']) socket.on(event, (msg) => heard.push([event, msg?.n ?? '']));

    socket.hold();
    ws.emit('chat', { n: 1 });
    reconnect(2);
    profile('scope-a');
    ws.emit('chat', { n: 2 });
    assert.deepEqual(heard, [['close', '']], 'hidden, only the close is heard');
    assert.equal(socket.release(), true, 'the room heard an open');
    assert.deepEqual(heard.slice(1), [['open', 'open'], ['connection_profile', 'profile'], ['chat', 2]],
        'the open under the empty scope first, then its profile and what came after it');

    heard.length = 0;
    socket.hold();
    reconnect(3);
    ws.emit('chat', { n: 3 });  // before the profile: no scope proves it
    profile('scope-a');
    assert.equal(socket.release(), true);
    assert.deepEqual(heard, [['close', ''], ['open', 'open'], ['connection_profile', 'profile']],
        'a frame from before the profile is not given; the socket\'s own open reads it, and no second open follows');

    heard.length = 0;
    socket.hold();
    reconnect(4);
    profile('scope-a');
    for (let n = 0; n < 501; n += 1) ws.emit('chat', { n });
    assert.equal(socket.release(), true);
    assert.deepEqual(heard, [['close', ''], ['open', 'open'], ['connection_profile', 'profile']],
        'past its bound it keeps the open and profile, in order, and hears one open');

    heard.length = 0;
    socket.hold();
    ws.emit('chat', { n: 5 });
    assert.equal(socket.release(), false, 'a healthy return hears no open');
    assert.deepEqual(heard, [['chat', 5]]);

    heard.length = 0;
    socket.hold();
    reconnect(5);
    foreign = true;  // ws.js reloads the page for another profile
    profile('scope-b');
    assert.equal(socket.release(), false);
    assert.deepEqual(heard, [['close', '']], 'another profile is given nothing, not even an open');
});

// The room's own routing (chat.js): a card or question it kept during one hold is its own in that hold only; a
// question state it shows not is owed to one state read on return.
test('a hidden window\'s admission remembers what it kept for that hold alone', () => {
    const listeners = new Map();
    const ws = {
        on(event, fn) { if (!listeners.has(event)) listeners.set(event, new Set()); listeners.get(event).add(fn); return () => listeners.get(event).delete(fn); },
        emit(event, data) { [...(listeners.get(event) || [])].forEach((fn) => fn(data)); },
        isConnected: () => true, ws: { id: 1 }, servingProfileScope: () => 'scope-a',
    };
    const held = createHeldAdmission({ feed: { querySelectorAll: () => [] }, thread: () => true, log: () => true, showsQuestion: () => false });
    const socket = roomSocket(ws);
    const heard = [];
    for (const event of ['quiz', 'quiz_state']) socket.on(event, (msg) => heard.push(event));
    const question = { task_id: 't', quiz_id: 'q' };
    socket.hold(held.admits);
    ws.emit('quiz', { ...question, quiz: { quiz_id: 'q' } });
    ws.emit('quiz_state', { ...question, state: 'answered' });
    socket.release();
    assert.deepEqual(heard, ['quiz', 'quiz_state'], 'a state of a question it kept is kept with it');
    assert.equal(held.owed(), false);

    heard.length = 0;
    socket.hold(held.admits);
    ws.emit('quiz', { ...question, quiz: { quiz_id: 'q' } });
    socket.pause();  // the room left while hidden: what it kept goes, and what it knew of it
    socket.resume();
    heard.length = 0;
    socket.hold(held.admits);
    ws.emit('quiz_state', { ...question, state: 'closed' });
    socket.release();
    assert.deepEqual(heard, [], 'a later hold does not know the earlier one\'s question');
    assert.equal(held.owed(), true, 'its state is owed to one read on return');
    assert.equal(held.owed(), false);
});

test("a room's socket view offers every public method of the page socket that a room may call", async () => {
    // An optional call (`ws?.name?.()`) reads a missing method as a quiet false, so a forward forgotten in roomSocket()
    // turns a room's gate off with no error (the saved preview went dark that way after #4149). The view therefore offers
    // every public method of the page socket except those only the page itself uses.
    const { WS } = await import('../modules/ws.js');
    const pageOnly = new Set(['constructor', 'connect', 'emit']);
    const expected = Object.getOwnPropertyNames(WS.prototype).filter((name) => !name.startsWith('_') && !pageOnly.has(name));
    assert.ok(expected.includes('canShowSavedProfile') && expected.includes('send'), "the page socket's public methods are read");
    const view = roomSocket({ on: () => () => {} });
    const missing = expected.filter((name) => typeof view[name] !== 'function');
    assert.deepEqual(missing, [], `roomSocket() lacks ${missing.join(', ')}`);
});
