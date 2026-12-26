import test from 'node:test';
import assert from 'node:assert/strict';

import { createStateSnapshotSequencer } from '../modules/chat_activity.js';
import { heldProjectChatIds, readStateSnapshot, whileWorking } from '../modules/state_snapshots.js';
import { nextRevisionOrder } from '../modules/chat_timeline_order.js';

// Drive the real reader as chat.js and app.js do; the test controls when transport settles.
function harness(t) {
    const applied = [];
    const events = [];
    const requests = [];
    const sequencer = createStateSnapshotSequencer(
        (data, requestedAt, generation) => applied.push({ data, requestedAt, generation }),
        () => 1000 + events.length, () => events.push('unavailable'));
    const fetches = [];
    t.mock.method(globalThis, 'fetch', () => new Promise((done, reject) => {
        fetches.push({ resolve: (response) => done({ ...response, json: async () => response.data }), reject });
    }));
    async function refresh(force = false, showEvent) {
        const request = await sequencer.gate(force, undefined, showEvent);
        if (!request) return 'skipped';
        requests.push(request);
        await readStateSnapshot(sequencer, request);
        return 'read';
    }
    return { sequencer, applied, events, fetches, requests, refresh };
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

test('cached census retains dispatch order across replay, replacement, failure and retire', () => {
    const snapshots = createStateSnapshotSequencer(() => {});
    const older = snapshots.begin(), newer = snapshots.begin();
    const oldOrder = nextRevisionOrder(), newOrder = nextRevisionOrder();
    const first = { works: [] }, next = { works: [{ work_id: 'next' }] };
    snapshots.apply(older, first, undefined, oldOrder);
    assert.deepEqual(snapshots.latestSnapshot(), { data: first, dispatchOrder: oldOrder });
    snapshots.apply(newer, next, undefined, newOrder);
    assert.equal(snapshots.apply(older, first, undefined, oldOrder), false);
    assert.deepEqual(snapshots.latestSnapshot(), { data: next, dispatchOrder: newOrder });
    assert.equal(snapshots.latest(), snapshots.latestSnapshot().data);
    snapshots.fail(snapshots.begin(), undefined, nextRevisionOrder());
    assert.equal(snapshots.latestSnapshot(), null);
    snapshots.apply(snapshots.begin(), first, undefined, nextRevisionOrder());
    snapshots.retire();
    assert.equal(snapshots.latestSnapshot(), null);
});

test('unavailable fan-out carries time and dispatch order and cannot supersede a newer census', () => {
    const unavailable = [];
    let now = 100;
    const sequencer = createStateSnapshotSequencer(() => {}, () => now++,
        (...args) => unavailable.push(args));
    const older = sequencer.begin(), newer = sequencer.begin();
    assert.equal(sequencer.apply(newer, { current_questions: ['fresh'] }), true);
    assert.equal(sequencer.fail(older), false);
    assert.deepEqual(unavailable, []);
    assert.deepEqual(sequencer.latest(), { current_questions: ['fresh'] });
    const failed = sequencer.begin();
    const order = nextRevisionOrder();
    assert.equal(sequencer.fail(failed, undefined, order), true);
    assert.deepEqual(unavailable, [[failed.requestedAt, failed.generation, order]]);
    assert.equal(sequencer.apply(older, { current_questions: [] }), false);
    assert.equal(sequencer.latest(), null);
});

test('periodic ticks while a read is in flight are skipped, not queued', async (t) => {
    const h = harness(t);
    const first = h.refresh(false);
    await tick();
    assert.equal(h.fetches.length, 1);
    const second = h.refresh(false);
    const third = h.refresh(false);
    let secondSettled = false;
    second.then(() => { secondSettled = true; });
    await tick();
    assert.equal(h.fetches.length, 1, 'ticks during a read start no fetch');
    assert.equal(secondSettled, false, 'a tick joins the in-flight read instead of resolving early');
    for (const f of h.fetches) f.resolve({ ok: true, data: 'one' });
    assert.deepEqual(await Promise.all([first, second, third]), ['read', 'skipped', 'skipped']);
    assert.deepEqual(h.applied.map((a) => a.data), ['one']);
    // The gate is free again: the next tick reads.
    const next = h.refresh(false);
    await tick();
    assert.equal(h.fetches.length, 2);
    h.fetches[1].resolve({ ok: true, data: 'two' });
    assert.equal(await next, 'read');
});

test('forced refreshes during a read coalesce into one follow-up that resolves after it applies', async (t) => {
    const h = harness(t);
    const periodic = h.refresh(false);
    await tick();
    const forcedA = h.refresh(true);
    const forcedB = h.refresh(true);
    const laterTick = h.refresh(false);
    await tick();
    assert.equal(h.fetches.length, 1, 'forced callers wait for the in-flight read');
    h.fetches[0].resolve({ ok: true, data: 'stale-ish' });
    assert.equal(await periodic, 'read');
    assert.equal(await laterTick, 'skipped');
    await tick();
    assert.equal(h.fetches.length, 2, 'exactly one follow-up read starts after settle');
    let settledA = false;
    let settledB = false;
    forcedA.then(() => { settledA = true; });
    forcedB.then(() => { settledB = true; });
    await tick();
    assert.equal(settledA, false);
    assert.equal(settledB, false);
    h.fetches[1].resolve({ ok: true, data: 'fresh' });
    const outcomes = await Promise.all([forcedA, forcedB]);
    assert.deepEqual(outcomes.sort(), ['read', 'skipped']);
    assert.deepEqual(h.applied.map((a) => a.data), ['stale-ish', 'fresh']);
    assert.equal(settledA && settledB, true, 'both forced callers observe the completed follow-up');
    await tick();
    assert.equal(h.fetches.length, 2, 'no third read was queued');
});

test('room and shell share a show census even when the first listener already sent it', async (t) => {
    const h = harness(t);
    const show = new Event('visibilitychange');
    const first = h.refresh(true, show);
    await tick();  // either listener can be first; let transport start before the other arrives
    const second = h.refresh(true, show);
    const ordinaryForce = h.refresh(true);
    let joinedSettled = false;
    second.then(() => { joinedSettled = true; });
    await tick();
    assert.equal(h.fetches.length, 1);
    assert.equal(joinedSettled, false);
    h.fetches[0].resolve({ ok: true, data: 'shown' });
    await tick();
    assert.equal(joinedSettled, true, 'the other listener settles with this show, before an unrelated follow-up');
    assert.deepEqual(await Promise.all([first, second]), ['read', 'skipped']);
    assert.equal(h.fetches.length, 2, 'a separate force still needs a new request');
    h.fetches[1].resolve({ ok: true, data: 'changed' });
    assert.equal(await ordinaryForce, 'read');
    assert.equal(await h.refresh(true, show), 'skipped', 'the same event has already settled');
    const nextShow = h.refresh(true, new Event('visibilitychange'));
    await tick();
    assert.equal(h.fetches.length, 3, 'the next show has its own census');
    h.fetches[2].resolve({ ok: true, data: 'shown again' });
    assert.equal(await nextShow, 'read');
    assert.deepEqual(h.applied.map((a) => a.data), ['shown', 'changed', 'shown again']);
});

for (const dispatched of [false, true]) {
    test(`a show shares one follow-up after an earlier ${dispatched ? 'sent' : 'admitted'} census`, async (t) => {
        const h = harness(t);
        const earlier = h.refresh(false);
        if (dispatched) await tick();
        const show = new Event('visibilitychange');
        const clients = [h.refresh(true, show), h.refresh(true, show)];
        await tick();
        assert.equal(h.fetches.length, 1);
        h.fetches[0].resolve({ ok: true, data: 'older' });
        await earlier;
        await tick();
        assert.equal(h.fetches.length, 2);
        h.fetches[1].resolve({ ok: true, data: 'fresh' });
        await tick();
        assert.equal(h.fetches.length, 2, 'both listeners needed the same follow-up');
        assert.deepEqual(await Promise.all(clients), ['read', 'skipped']);
        assert.deepEqual(h.applied.map((a) => a.data), ['older', 'fresh']);
    });
}

test('an HTTP error and a thrown fetch both release the gate', async (t) => {
    const h = harness(t);
    const first = h.refresh(false);
    await tick();
    h.fetches[0].resolve({ ok: false, status: 503 });
    assert.equal(await first, 'read');
    assert.deepEqual(h.events, ['unavailable']);
    const second = h.refresh(false);
    await tick();
    assert.equal(h.fetches.length, 2, 'HTTP error released the gate');
    h.fetches[1].reject(new Error('network down'));
    assert.equal(await second, 'read');
    assert.deepEqual(h.events, ['unavailable', 'unavailable']);
    const third = h.refresh(false);
    await tick();
    assert.equal(h.fetches.length, 3, 'thrown fetch released the gate');
    h.fetches[2].resolve({ ok: true, data: 'back' });
    assert.equal(await third, 'read');
    assert.deepEqual(h.applied.map((a) => a.data), ['back']);
});

test('a forced caller coalesced behind a failing read still gets its follow-up', async (t) => {
    const h = harness(t);
    const first = h.refresh(false);
    await tick();
    const forced = h.refresh(true);
    await tick();
    h.fetches[0].reject(new Error('abort'));
    assert.equal(await first, 'read');
    await tick();
    assert.equal(h.fetches.length, 2);
    h.fetches[1].resolve({ ok: true, data: 'after-failure' });
    assert.equal(await forced, 'read');
    assert.deepEqual(h.applied.map((a) => a.data), ['after-failure']);
});

test('generation ordering is unchanged: a synthetic bump makes the in-flight read stale and detaches it', async (t) => {
    const h = harness(t);
    const inflight = h.refresh(false);
    await tick();
    // app.js does this on socket open/close: an ungated generation bump, not a failed read.
    h.sequencer.retire();
    assert.deepEqual(h.events, [], 'retirement fans out no unavailability');
    assert.equal(h.sequencer.latest(), null, 'the late-mount seed retires');
    assert.equal(h.requests[0].signal.aborted, true, 'the stale read is cancelled');
    const next = h.refresh(false);
    await tick();
    assert.equal(h.fetches.length, 2, 'the retired read no longer holds the gate');
    h.fetches[0].resolve({ ok: true, data: 'older' });
    assert.equal(await inflight, 'read');
    assert.deepEqual(h.applied, [], 'the older response cannot apply after a newer generation');
    const pending = await Promise.race([next.then(() => 'settled'), tick().then(() => 'pending')]);
    assert.equal(pending, 'pending', 'nor can it settle the newer read');
    h.fetches[1].resolve({ ok: true, data: 'newer' });
    await next;
    assert.deepEqual(h.applied.map((a) => a.data), ['newer']);
});

test('gate requests carry the same clock as begin() and settle through apply of the same object only', async (t) => {
    const h = harness(t);
    const a = await h.sequencer.gate(true);
    const { signal, ...fields } = a;
    assert.deepEqual(fields, { generation: 1, requestedAt: 1000, path: '/api/state' });
    assert.equal(signal.aborted, false, 'a gated request carries the live signal of its own read');
    const pending = () => Promise.race([h.sequencer.gate(false).then(() => 'settled'), tick().then(() => 'pending')]);
    assert.equal(await pending(), 'pending');
    // A different object with the same generation does not settle the gate.
    assert.equal(h.sequencer.apply({ ...a }, 'copy'), true);
    assert.equal(await pending(), 'pending');
    assert.equal(h.sequencer.apply(a, 'same'), false);
    // Settled: the next tick opens a fresh read instead of joining.
    const { signal: nextSignal, ...next } = await h.sequencer.gate(false);
    assert.deepEqual(next, { generation: 2, requestedAt: 1000, path: '/api/state' });
    assert.notEqual(nextSignal, signal, 'each read has its own signal');
});

test('only an actual failed read fans out, and a throwing fan-out still releases the gate', async () => {
    let throwing = true;
    const unavailable = [];
    const sequencer = createStateSnapshotSequencer(() => {}, () => 7, (...args) => {
        unavailable.push(args);
        if (throwing) throw new Error('one window failed to paint');
    });
    const retired = await sequencer.gate(false);
    sequencer.retire();
    assert.equal(sequencer.fail(retired), false, 'a retired read cannot report unavailability');
    assert.deepEqual(unavailable, []);
    const failed = await sequencer.gate(false);
    assert.throws(() => sequencer.fail(failed), /failed to paint/);
    assert.deepEqual(unavailable, [[7, failed.generation, undefined]], 'a synthetic failure has no dispatch order');
    throwing = false;
    const next = await Promise.race([sequencer.gate(false), tick().then(() => 'stuck')]);
    assert.notEqual(next, 'stuck', 'the failed request settled despite the throwing fan-out');
    assert.equal(sequencer.fail(next), true);
    assert.equal(unavailable.length, 2);
});

test('a watcher is told after each change of latest(): an applied body, a failed read, a retire; never a stale answer', async (t) => {
    const logged = t.mock.method(console, 'error', () => {});
    let painting = true;
    const sequencer = createStateSnapshotSequencer(() => { if (painting) throw new Error('a consumer failed to paint'); });
    const seen = [];
    sequencer.watch(() => { throw new Error('one watcher fails'); });  // told first: its fault must not skip the next
    const off = sequencer.watch(() => seen.push(sequencer.latest()));
    const first = await sequencer.gate(false);
    assert.throws(() => sequencer.apply(first, { supervisor_ready: true }), /failed to paint/);
    assert.deepEqual(seen, [{ supervisor_ready: true }], 'told even when the apply callback threw, and past the failing watcher');
    painting = false;
    const stale = sequencer.begin();
    sequencer.apply(await sequencer.gate(false), { supervisor_ready: false });
    assert.equal(sequencer.apply(stale, { old: true }), false);
    sequencer.fail(stale);
    assert.deepEqual(seen.slice(1), [{ supervisor_ready: false }], 'a stale apply or fail changes nothing and tells nobody');
    sequencer.fail(await sequencer.gate(false));
    sequencer.retire();
    assert.deepEqual(seen.slice(2), [null, null], 'a failed read and a retire clear latest(), and say so');
    off();
    sequencer.apply(await sequencer.gate(false), { supervisor_ready: true });
    assert.equal(seen.length, 4, 'a removed watcher hears nothing more');
    // The failing watcher said so each of the five times it was told; the quiet one never did.
    assert.equal(logged.mock.callCount(), 5);
    assert.ok(logged.mock.calls.every((call) => call.arguments[0] === 'A state snapshot watcher failed:'
        && /one watcher fails/.test(call.arguments[1]?.message)), 'the console names the failing watcher\'s error');
});

// The bindings map is held with its revision; `?bindings_since` lets the server answer "unchanged".
const bound = { t1: { project_id: 'alpha', chat_id: 5, project_name: 'Alpha' } };

test('a held bindings map fills an unchanged body for its own revision only', () => {
    const applied = [];
    const sequencer = createStateSnapshotSequencer((data) => applied.push(data));
    const first = sequencer.begin();
    assert.equal(first.path, '/api/state');
    sequencer.apply(first, { task_bindings: bound, task_bindings_revision: 'r1', task_bindings_unchanged: false });
    const second = sequencer.begin();
    assert.equal(second.path, '/api/state?bindings_since=r1');
    sequencer.apply(second, { task_bindings: null, task_bindings_revision: 'r1', task_bindings_unchanged: true });
    assert.deepEqual(applied[1].task_bindings, bound);
    assert.deepEqual(sequencer.latest().task_bindings, bound, 'the late-mount seed carries the filled map');
    const third = sequencer.begin();
    sequencer.apply(third, { task_bindings: null, task_bindings_revision: 'r2', task_bindings_unchanged: true });
    assert.equal(applied[2].task_bindings, null, 'a revision this page never held is never filled');
    assert.equal(sequencer.begin().path, '/api/state', 'and the next read asks for the whole map');
});

test('an old server or a failed bindings read holds nothing; a retire keeps the map for the server to vouch', () => {
    const applied = [];
    const sequencer = createStateSnapshotSequencer((data) => applied.push(data));
    sequencer.apply(sequencer.begin(), { task_bindings: bound });
    assert.equal(sequencer.begin().path, '/api/state');
    sequencer.apply(sequencer.begin(), { task_bindings: {}, task_bindings_revision: '', task_bindings_unchanged: false });
    assert.equal(sequencer.begin().path, '/api/state');
    sequencer.apply(sequencer.begin(), { task_bindings: bound, task_bindings_revision: 'r1' });
    // A socket change or a confirmed mutation retires older bodies, never the map: its revision is its own digest,
    // so the next read asks by it and the server says whether it still stands.
    sequencer.retire();
    assert.equal(sequencer.latest(), null, 'no body survives a retire');
    const after = sequencer.begin();
    assert.equal(after.path, '/api/state?bindings_since=r1');
    sequencer.apply(after, { task_bindings: null, task_bindings_revision: 'r1', task_bindings_unchanged: true });
    assert.deepEqual(applied.at(-1).task_bindings, bound, 'an unchanged answer is filled from the kept map');
    // A mutation that did change the map: the server sends it whole under its new revision.
    sequencer.retire();
    const moved = { ...bound, t2: { project_id: 'alpha', chat_id: 5, project_name: 'Alpha' } };
    sequencer.apply(sequencer.begin(), { task_bindings: moved, task_bindings_revision: 'r2', task_bindings_unchanged: false });
    assert.deepEqual(applied.at(-1).task_bindings, moved);
    assert.equal(sequencer.begin().path, '/api/state?bindings_since=r2');
});

test('an older answer can neither fill nor replace the held map', () => {
    const applied = [];
    const sequencer = createStateSnapshotSequencer((data) => applied.push(data));
    const older = sequencer.begin();
    const newer = sequencer.begin();
    assert.equal(sequencer.apply(newer, { task_bindings: bound, task_bindings_revision: 'r2' }), true);
    assert.equal(sequencer.apply(older, { task_bindings: {}, task_bindings_revision: 'r1' }), false);
    assert.equal(sequencer.begin().path, '/api/state?bindings_since=r2');
    assert.equal(applied.length, 1);
});

test('a failed bindings read (an empty revision) is unknown: never applied, and the whole map is asked again', () => {
    const applied = [];
    const sequencer = createStateSnapshotSequencer((data) => applied.push(data));
    sequencer.apply(sequencer.begin(), { task_bindings: bound, task_bindings_revision: 'r1' });
    assert.deepEqual(applied.at(-1).task_bindings, bound);
    sequencer.apply(sequencer.begin(), { task_bindings: {}, task_bindings_revision: '', task_bindings_unchanged: false });
    assert.equal(applied.at(-1).task_bindings, null, 'the empty map of a failed read is not handed to the page');
    assert.equal(sequencer.begin().path, '/api/state', 'the next read asks for the whole map');
    // An older server sends no revision field: its map applies as before, an empty one included.
    sequencer.apply(sequencer.begin(), { task_bindings: {} });
    assert.deepEqual(applied.at(-1).task_bindings, {});
    sequencer.apply(sequencer.begin(), { task_bindings: bound });
    assert.deepEqual(applied.at(-1).task_bindings, bound);
});

// #3067: the page decides which frames are Main's by the Project room set it holds.
test('a state body that cannot name the Project rooms keeps the complete set the page holds', () => {
    const page = { projectChatIds: new Set() };
    const rows = [{ chat_id: 5 }];
    assert.equal(heldProjectChatIds({ projects: rows }, page), undefined, 'first load: the caller falls back to the rows');
    assert.deepEqual(heldProjectChatIds({ projects: rows, project_chat_ids: [5, 9] }, page), [5, 9]);
    page.projectChatIds = new Set([5, 9]);
    assert.deepEqual(heldProjectChatIds({ projects: rows, project_chat_ids: null }, page), [5, 9],
        'an unreadable registry (null) keeps the held set, not the capped rows');
    assert.deepEqual(heldProjectChatIds({ projects: rows }, page), [5, 9], 'an absent field keeps it too');
    assert.deepEqual(heldProjectChatIds({ projects: rows, project_chat_ids: [] }, page), [], '[] is no Projects: it replaces');
    assert.deepEqual(heldProjectChatIds({ project_chat_ids: [7] }, page), [7]);
});

test('an open page looks at every state while something works, and once more after a body that can tell says it stopped', () => {
    const snapshots = createStateSnapshotSequencer(() => {});
    let looks = 0;
    const stop = whileWorking(snapshots, () => { looks += 1; });
    const hear = (body) => {
        const before = looks, request = snapshots.begin();
        if (body) snapshots.apply(request, body); else snapshots.fail(request);
        return looks - before;
    };
    const work = { works: [{ work_id: 'report' }] }, none = { works: [], active_chat_activities: [], running_count: 0, pending_count: 0 };
    assert.deepEqual([none, none].map(hear), [0, 0], 'nothing works');
    for (const one of [work, { active_chat_activities: [{ activity_id: 'report' }] }, { running_count: 1 }, { pending_count: 1 }]) {
        assert.deepEqual([one, one, null, none, none].map(hear), [1, 1, 0, 1, 0], JSON.stringify(one));
    }
    // A host still starting, or one whose list was cut short, does not say that the work stopped.
    for (const gap of ['supervisor_ready', 'works_complete', 'active_chat_activities_complete']) {
        assert.deepEqual([{ ...none, [gap]: false }, work, { ...none, [gap]: false }, none, none].map(hear), [0, 1, 1, 1, 0], gap);
    }
    stop();
    assert.equal(hear(work), 0);
});
