// Issue #1102, defect 3: app.js used to discard a rejected history paint with a
// bare `catch {}`. app.js is a boot script (top-level DOM wiring), so the ACK
// function is lifted out of its source and run against stubbed module state.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import * as readAhead from '../modules/read_ahead.js';
import { STATE_READ_LIFETIME_MS } from '../modules/api_client.js';
import { createRoomRetirement } from '../modules/room_retire.js';
import { createChatPreview, forgetProjectPreviews, previewEntryKey, provenScope, PREVIEW_KEY, PREVIEW_RECORD }
    from '../modules/chat_preview.js';
import { createProjectLookup, readProjectWindow } from '../modules/project_catalog.js';
import { createProjectsNav } from '../modules/projects_nav.js';
import { buildProjectActivityIndex as indexRooms } from '../modules/project_activity.js';
import { createStateSnapshotSequencer, heldProjectChatIds } from '../modules/state_snapshots.js';
import { WS } from '../modules/ws.js';
import { createChatReplies } from '../modules/chat_reply.js';
import { memoryStorage, PREVIEW_SCOPE } from './chat_dom_fixture.js';
import { installDomDouble } from './dom_double.js';

// The span below is delimited by line breaks; normalize CRLF so a Windows
// checkout (core.autocrlf) reads the same bytes the delimiters expect.
const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8').replace(/\r\n?/g, '\n');
const start = source.indexOf('async function acknowledgeProjectAfterPaint(');
const end = source.indexOf('\n}\n', start);
assert.ok(start >= 0 && end > start, 'acknowledgeProjectAfterPaint is a top-level function in app.js');
const ackSource = source.slice(start, end + 2);

function harness({ refreshHistory, page = {} }) {
    const acked = [], errors = [];
    const inst = {
        page: { hidden: false, isConnected: true, ...page },
        cancelHistoryPaint() {}, refreshHistory,
    };
    const context = vm.createContext({
        ...readAhead,  // app.js imports these (DESIGN "Unread": a message read in another room)
        navState: { activeProjectId: 'p1' },
        projectInstances: new Map([['p1', inst]]),
        projectPaintRequests: new Map(),
        projectReveals: new Map(),
        state: { projectSeenRevision: {} },
        markProjectViewed: async (id, revision) => { acked.push([id, revision]); },
        console: { error: (...args) => errors.push(args) },
    });
    vm.runInContext(`${ackSource}\nglobalThis.ack = acknowledgeProjectAfterPaint;`, context);
    return { acked, errors, inst, context, open: () => context.ack({ id: 'p1', visible_revision: 5 }, inst) };
}

test('app.js no longer swallows a rejected history paint silently', () => {
    assert.doesNotMatch(ackSource, /catch\s*\{\s*\}/, 'no bare catch around the history paint');
    assert.match(ackSource, /paint\?\.read/, 'the read receipt (painted at the newest messages) gates the ACK');
});

test('a rejected history paint is reported and never acknowledged', async () => {
    const failure = new Error('history paint exploded');
    const h = harness({ refreshHistory: async () => { throw failure; } });
    await h.open();
    assert.deepEqual(h.acked, []);
    assert.equal(h.errors.length, 1, 'the rejection reaches the console instead of vanishing');
    assert.equal(h.errors[0].at(-1), failure);
    assert.equal(h.context.projectPaintRequests.size, 0, 'the failed request is released, so Retry can run again');
});

test('a failed history read resolves unpainted and is never acknowledged', async () => {
    const h = harness({ refreshHistory: async ({ revision }) => ({ painted: false, revision }) });
    await h.open();
    assert.deepEqual(h.acked, []);
    assert.deepEqual(h.errors, [], 'an unpainted receipt is an ordinary outcome, not a defect');
});

for (const [name, mutate] of [
    ['hidden while the read was in flight', inst => { inst.page.hidden = true; }],
    ['destroyed (detached) while the read was in flight', inst => { inst.page.isConnected = false; }],
]) test(`a paint on a panel ${name} acknowledges nothing`, async () => {
    // The receipt says read: only the panel's own lifecycle guard can refuse it.
    const h = harness({ refreshHistory: async ({ revision }) => {
        mutate(h.inst);
        return { painted: true, read: true, revision };
    } });
    await h.open();
    assert.deepEqual(h.acked, [], 'a revision nobody saw is never acknowledged');
});

test('a painted, visible, connected panel acknowledges exactly the painted revision', async () => {
    const h = harness({ refreshHistory: async ({ revision }) => ({ painted: true, read: true, revision }) });
    await h.open();
    assert.deepEqual(h.acked, [['p1', 5]]);
});

test('a painted room whose reader is not at the newest messages acknowledges nothing', async () => {
    const h = harness({ refreshHistory: async ({ revision }) => ({ painted: true, read: false, revision }) });
    await h.open();
    assert.deepEqual(h.acked, [], 'opening or refreshing while reading older content is not reading');
    assert.equal(h.context.projectPaintRequests.size, 0, 'the next arrival at the newest messages can retry');
});

test('a question paint never rides an acknowledging request in flight; the reverse decides nothing', async () => {
    const pending = [];
    const h = harness({ refreshHistory: ({ revision }) => new Promise((resolve) => {
        pending.push(() => resolve({ painted: true, read: true, revision }));
    }) });
    const ordinary = h.open();
    const paintOnly = h.context.ack({ id: 'p1', visible_revision: 5 }, h.inst, { forcePaint: true, paintOnly: true });
    assert.equal(pending.length, 2, 'the question paint does not inherit the acknowledging request');
    const during = h.open();
    assert.equal(pending.length, 2, 'a request during the question paint rides it');
    pending[1]();
    await Promise.all([paintOnly, during]);
    assert.deepEqual(h.acked, [], 'the question paint, and whatever rode it, acknowledges nothing');
    pending[0]();
    await ordinary;
});

test('a paint-only open (a question revealed from Main) never acknowledges', async () => {
    const h = harness({ refreshHistory: async ({ revision }) => ({ painted: true, read: true, revision }) });
    await h.context.ack({ id: 'p1', visible_revision: 5 }, h.inst, { forcePaint: true, paintOnly: true });
    assert.deepEqual(h.acked, []);
});

// The shared cursor helpers are lifted the same way: markProjectViewed keeps the
// server's answer, and a re-read of the shared cursors only ever clears a dot.
function lift(name) {
    const from = source.indexOf(`function ${name}(`);
    const until = source.indexOf('\n}\n', from);
    assert.ok(from >= 0 && until > from, `${name} is a top-level function in app.js`);
    return source.slice(source.lastIndexOf('\n', from) + 1, until + 2);
}
// The one Project-unread rule app.js's list, landing and cursor merges share, as its top-level line stands.
const unreadRule = (() => {
    const from = source.indexOf('\nconst projectUnread = ') + 1;
    assert.ok(from > 0, 'projectUnread is a top-level line in app.js');
    return source.slice(from, source.indexOf('\n', from) + 1);
})();

const sharedReader = source.match(/^const refreshSharedProjectSeen = createSharedSeenReader\([^\n]+\);$/m)?.[0];
const bootRead = source.match(/^readInitialPreferences\(\)[\s\S]+?^    \.catch\([^\n]+\);$/m)?.[0];
assert.ok(sharedReader && bootRead, 'app.js wires the shared reader and the initial preferences read');

function cursorHarness({ seen = {}, rows = [], answer = () => ({}), view = readAhead } = {}) {
    const posts = [], paints = [], merges = [], layout = [], readOffers = [];
    const context = vm.createContext({
        ...view,
        state: { projectSeenRevision: { ...seen }, mainSeenLoaded: false, mainSeenRevision: null, mainVisibleRevision: null },
        lastProjectRows: rows, document: { hidden: false }, console,
        seedMainCursor: () => readOffers.push('seed'), enterMain: () => readOffers.push('open'),
        acknowledgeMainAfterPaint: () => readOffers.push('paint'),
        setupResizablePanels: prefs => layout.push(prefs.sidebar_width ?? 0),
        paintProjectsNav: () => paints.push(rows.map((row) => [row.id, row._unread])),
        patchProjectActivityMarkers: () => merges.push('projects'), updateUnreadBadge: () => merges.push('main'),
        fetchJson: async (url, init = {}) => { posts.push([url, init.method || 'GET', init.body || '']); return answer(init); },
    });
    vm.runInContext(`${unreadRule}let mainBaselineRevision = null, mainOpening = true;
        ${['markProjectViewed', 'mergeProjectSeenRevisions', 'mergeMainSeenRevision', 'applySharedSeen',
            'observeMainRevision', 'mainUnreadCount'].map(lift).join('\n')}
        ${sharedReader}
        globalThis.api = { markProjectViewed, mergeProjectSeenRevisions, refreshSharedProjectSeen,
            observeMainRevision, mainUnreadCount };`, context);
    return { context, posts, paints, merges, layout, readOffers, api: context.api, boot: () => vm.runInContext(bootRead, context) };
}

const prefsResponse = (status, prefs, etag) => new Response(prefs === null ? null : JSON.stringify(prefs), {
    status, headers: etag ? { ETag: etag } : {},
});

function prefsWire(t, reply) {
    const calls = [];
    t.mock.method(globalThis, 'fetch', async (path, init) => {
        assert.equal(path, '/api/ui/preferences');
        assert.equal(init.method ?? 'GET', 'GET');
        assert.equal(init.cache, 'no-store');
        calls.push(init);
        return reply(calls.length - 1);
    });
    return calls;
}

test('an ACK keeps the server-confirmed cursor, not the requested revision', async () => {
    const rows = [{ id: 'p1', visible_revision: 7, _unread: true }];
    // The server clamps a request of 7 to what it had when the ACK landed (6).
    const h = cursorHarness({ rows, answer: () => ({ ok: true, project_seen_revision: { p1: 6 } }) });
    assert.equal(await h.api.markProjectViewed('p1', 7), true);
    assert.equal(h.context.state.projectSeenRevision.p1, 6);
    assert.equal(rows[0]._unread, true, 'revision 7 stays unread until a read covers it');
});

test('an observer view acknowledges no Project; its room stays unread', async (t) => {
    const view = await import('../modules/read_ahead.js?observer-project');
    // An isolated module import still uses the process's sessionStorage on Node with Web Storage.
    const previous = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
    Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: memoryStorage() });
    t.after(() => previous ? Object.defineProperty(globalThis, 'sessionStorage', previous) : delete globalThis.sessionStorage);
    view.captureObserverMode({ href: 'http://127.0.0.1:8765/?observer=1' }, { state: null, replaceState() {} });
    const rows = [{ id: 'p1', visible_revision: 3, _unread: true }];
    const h = cursorHarness({ seen: { p1: 1 }, rows, view, answer: () => ({ project_seen_revision: { p1: 3 } }) });
    assert.equal(await h.api.markProjectViewed('p1', 3), false);
    assert.deepEqual(h.posts, []);
    assert.deepEqual([h.context.state.projectSeenRevision, rows[0]._unread], [{ p1: 1 }, true]);
});

test('shared cursors from another client clear a stale dot and never revive a read one', async (t) => {
    const rows = [{ id: 'p1', visible_revision: 4, _unread: true }, { id: 'p2', visible_revision: 2, _unread: false }];
    const h = cursorHarness({ seen: { p2: 2 }, rows });
    const reads = prefsWire(t, () => prefsResponse(200, { project_seen_revision: { p1: 4, p2: 1 } }));
    const first = h.api.refreshSharedProjectSeen();
    assert.equal(h.api.refreshSharedProjectSeen(), first);
    await first;
    assert.equal(reads.length, 1, 'Main and Projects asking in the same turn make one GET');
    assert.deepEqual(rows.map((row) => row._unread), [false, false]);
    assert.equal(h.context.state.projectSeenRevision.p2, 2, 'an older cursor never moves this one back');
    assert.deepEqual(h.paints, [[['p1', false], ['p2', false]]]);
    h.api.mergeProjectSeenRevisions({ p1: 3 });
    assert.equal(rows[0]._unread, false, 'a stale answer cannot revive the dot');
    await h.api.refreshSharedProjectSeen();
    assert.equal(reads.length, 2, 'the next snapshot may read again');
});

test('a failed ACK or cursor read changes nothing', async (t) => {
    const rows = [{ id: 'p1', visible_revision: 4, _unread: true }];
    const h = cursorHarness({ rows, answer: () => { throw new Error('offline'); } });
    prefsWire(t, () => { throw new Error('offline'); });
    assert.equal(await h.api.markProjectViewed('p1', 4), false);
    await h.api.refreshSharedProjectSeen();
    assert.equal(rows[0]._unread, true);
    assert.deepEqual(h.context.state.projectSeenRevision, {});
});

const fullPrefs = { main_seen_revision: 1, project_seen_revision: { p1: 2 }, read_ahead_revisions: {}, sidebar_width: 310 };
const savedTag = 'W/"saved"';
const conditional = reads => reads.map(call => call.headers?.['If-None-Match']);

test('an applied preferences GET validates the next poll, with no body read or cursor repaint on 304', async (t) => {
    const view = await import('../modules/read_ahead.js?shared-seen-test');
    const rows = [{ id: 'p1', chat_id: 99, visible_revision: 3, _unread: true }];
    const h = cursorHarness({ rows, view });
    const unchanged = prefsResponse(304, null, savedTag);
    const json = t.mock.method(unchanged, 'json');
    const saved = { ...fullPrefs, read_ahead_revisions: { 99: [[3, 3]] } };
    const reads = prefsWire(t, i => [prefsResponse(200, saved, savedTag), prefsResponse(200, saved, savedTag),
        unchanged, prefsResponse(200, { ...fullPrefs, main_seen_revision: 4, project_seen_revision: { p1: 5 } }, 'W/"new"')][i]);
    await h.boot();
    assert.deepEqual(h.layout, [310]);
    assert.equal(h.context.state.mainSeenRevision, 1);
    assert.deepEqual(view.readAheadFor(99), [[3, 3]]);
    assert.equal(rows[0]._unread, false, 'the real Project merge sees read-ahead from the same GET');
    await h.api.refreshSharedProjectSeen();  // boot merged cursors but named no validator for this read
    const priorPaint = [h.merges.length, h.paints.length];
    await h.api.refreshSharedProjectSeen();
    assert.deepEqual([h.merges.length, h.paints.length], priorPaint);
    assert.equal(json.mock.callCount(), 0);
    await h.api.refreshSharedProjectSeen();
    assert.deepEqual(conditional(reads), [undefined, undefined, savedTag, savedTag]);
    assert.equal(h.context.state.mainSeenRevision, 4);
    assert.equal(h.context.state.projectSeenRevision.p1, 5);
    assert.deepEqual(h.layout, [310], 'only boot wires the resize handlers');
});

test('a visible snapshot reconciles after boot dispatch but before its stalled body, then keeps the newer poll tag', async (t) => {
    const view = await import('../modules/read_ahead.js?shared-seen-stalled-boot');
    const h = cursorHarness({ view, rows: [{ id: 'p1', visible_revision: 5, _unread: true }] });
    let finishBoot, enteredBoot;
    const entered = new Promise(resolve => { enteredBoot = resolve; });
    const body = new Promise(resolve => { finishBoot = resolve; });
    const newTag = 'W/"new"';
    const bootResponse = { ok: true, status: 200, headers: new Headers({ ETag: savedTag }),
        json: () => { enteredBoot(); return body; } };
    const fresh = { ...fullPrefs, main_seen_revision: 4, project_seen_revision: { p1: 5 }, sidebar_width: 470,
        read_ahead_revisions: { 1: [[6, 6]] } };
    const reads = prefsWire(t, i => [bootResponse, prefsResponse(200, fresh, newTag), prefsResponse(304, null, newTag)][i]);
    const boot = h.boot();
    await entered;
    try {
        h.api.observeMainRevision(6);  // neither a Projects unread trigger nor an explicit refresh helps this signal
        await flush();
        assert.deepEqual(conditional(reads), [undefined, undefined], 'the state-triggered GET did not join the pending layout GET');
        assert.deepEqual(h.layout, [], 'only the boot GET supplies panel widths');
        assert.deepEqual(h.readOffers, ['open'], 'the first cursor reply can finish the opening without waiting for panel widths');
        assert.deepEqual([h.context.state.mainSeenRevision, h.api.mainUnreadCount(), h.context.state.projectSeenRevision.p1],
            [4, 1, 5], 'the newer cursors and read-ahead have already applied');
    } finally {
        h.context.document.hasFocus = () => false;
        finishBoot({ ...fullPrefs, read_ahead_revisions: { 1: [[5, 5]] } });
        await boot;
    }
    assert.deepEqual(h.layout, [310]);
    assert.deepEqual(h.readOffers, ['open'], 'late boot in an unfocused window offers no additional read credit');
    assert.deepEqual([h.context.state.mainSeenRevision, h.api.mainUnreadCount(), h.context.state.projectSeenRevision.p1],
        [4, 0, 5], 'a late boot may fill an older read-ahead fact but cannot roll back a cursor');
    assert.deepEqual(view.readAheadFor(1), [[5, 6]]);
    await h.api.refreshSharedProjectSeen();
    assert.deepEqual(conditional(reads), [undefined, undefined, newTag], 'the late boot tag never replaces the poll tag');
});

for (const [label, first] of [
    ['a 503', () => prefsResponse(503, null, savedTag)],
    ['tagged unreadable defaults', () => prefsResponse(200, { ...fullPrefs, main_seen_revision: null, unreadable: true }, savedTag)],
]) test(`boot after ${label} keeps Main unknown and configures the panels once`, async (t) => {
    const h = cursorHarness();
    const reads = prefsWire(t, i => i ? prefsResponse(200, { main_seen_revision: 8 }) : first());
    await h.boot();
    assert.deepEqual(h.layout, [0]);
    assert.deepEqual(h.merges, []);
    assert.equal(h.context.state.mainSeenLoaded, false);
    assert.deepEqual(h.context.state.projectSeenRevision, {});
    await h.api.refreshSharedProjectSeen();
    assert.deepEqual(conditional(reads), [undefined, undefined]);
    assert.equal(h.context.state.mainSeenRevision, 8, 'legacy partial body takes effect on the next trigger');
    assert.deepEqual(h.layout, [0]);
});

test('a POST, a partial body, or an incompletely applied GET cannot seed a validator', async (t) => {
    const h = cursorHarness({ answer: () => ({ project_seen_revision: { p1: 6 }, etag: savedTag }) });
    const partial = { main_seen_revision: 3, project_seen_revision: { p1: 2 } };
    const replies = [prefsResponse(200, partial, savedTag), prefsResponse(200, fullPrefs, savedTag),
        prefsResponse(200, fullPrefs, savedTag), prefsResponse(304, null, 'W/"other"'), prefsResponse(200, fullPrefs)];
    const reads = prefsWire(t, i => replies[i]);
    assert.equal(await h.api.markProjectViewed('p1', 6), true);
    await h.api.refreshSharedProjectSeen();
    assert.equal(h.context.state.mainSeenRevision, 3, 'partial response still merges available cursors');
    const patch = h.context.patchProjectActivityMarkers;
    h.context.patchProjectActivityMarkers = () => { throw new Error('unapplied Project merge'); };
    await h.api.refreshSharedProjectSeen();
    h.context.patchProjectActivityMarkers = patch;
    await h.api.refreshSharedProjectSeen();
    const priorPaint = h.merges.length;
    await h.api.refreshSharedProjectSeen();
    assert.equal(h.merges.length, priorPaint, 'a mismatched 304 applies nothing');
    await h.api.refreshSharedProjectSeen();
    assert.deepEqual(conditional(reads), [undefined, undefined, undefined, savedTag, undefined]);
    assert.equal(h.context.state.mainSeenRevision, 3, 'stale Main answer never moves its cursor back');
    assert.equal(h.context.state.projectSeenRevision.p1, 6, 'late GET cannot undo an independent POST ACK');
});

test('a newer reconciliation trigger during a hung body survives timeout, with no late merge', async (t) => {
    const h = cursorHarness();
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let finishBody, readBody;
    const entered = new Promise(resolve => { readBody = resolve; });
    const body = new Promise(resolve => { finishBody = resolve; });
    const reads = prefsWire(t, i => i ? prefsResponse(200, fullPrefs, savedTag) : {
        ok: true, status: 200, headers: new Headers({ ETag: 'W/"late"' }),
        json: () => { readBody(); return body; },
    });
    const first = h.api.refreshSharedProjectSeen();
    await entered;
    h.api.refreshSharedProjectSeen();
    h.api.refreshSharedProjectSeen();
    assert.equal(reads.length, 1, 'still one request through the body read');
    t.mock.timers.tick(STATE_READ_LIFETIME_MS);
    await first;
    await flush();
    assert.equal(reads[0].signal.aborted, true);
    assert.deepEqual(conditional(reads), [undefined, undefined], 'only one trailing read follows expiry');
    assert.equal(h.context.state.mainSeenRevision, 1);
    finishBody({ ...fullPrefs, main_seen_revision: 99 });
    await flush();
    assert.equal(h.context.state.mainSeenRevision, 1, 'an abort-ignoring transport cannot apply its late body');
    assert.equal(reads.length, 2, 'the trailing read does not schedule itself');
});

test('a queued reconciliation cannot start behind a hidden tab', async (t) => {
    const h = cursorHarness();
    let release;
    const reads = prefsWire(t, () => new Promise(resolve => { release = resolve; }));
    const first = h.api.refreshSharedProjectSeen();
    await Promise.resolve();
    h.api.refreshSharedProjectSeen();
    h.context.document.hidden = true;
    release(prefsResponse(200, fullPrefs));
    await first;
    await h.api.refreshSharedProjectSeen();
    assert.equal(reads.length, 1);
});

test('only the Project room paint path posts a read cursor', () => {
    const callers = [...source.matchAll(/markProjectViewed\(/g)].length;
    assert.equal(callers, 2, 'its definition and the one call inside acknowledgeProjectAfterPaint');
    assert.match(ackSource, /await markProjectViewed\(project\.id, revision\)/);
});

// A question opened from Main (DESIGN "Unread"): landing on it is not
// reading the newer messages below it. The reveal is one transaction — the question
// owns the viewport before history I/O, its paint never joins an acknowledging
// request, and nothing is acknowledged until it ends.
function revealHarness() {
    const acked = [], calls = [], reveals = [];
    const pending = (list) => { let settle; const promise = new Promise((resolve) => { settle = resolve; }); list.push({ settle }); return promise; };
    const inst = {
        page: { hidden: false, isConnected: true }, generation: 0,
        cancelHistoryPaint() { this.generation += 1; },
        // Resolves when the test settles it; a cancelled paint lands unpainted, as chat.js's does.
        refreshHistory({ revision }) {
            const own = this.generation;
            const call = { revision, result: null };
            calls.push(call);
            return new Promise((resolve) => { call.settle = (result) => resolve(
                own === inst.generation ? { ...result, revision } : { painted: false, revision }); });
        },
        revealQuestion: () => pending(reveals),
    };
    const project = { id: 'p1', visible_revision: 5 };
    const context = vm.createContext({
        ...readAhead,  // app.js imports these (DESIGN "Unread": a message read in another room)
        navState: { activeProjectId: 'p1' },
        projectInstances: new Map([['p1', inst]]),
        projectPaintRequests: new Map(), projectReveals: new Map(),
        lastProjectRows: [project],
        state: { projectSeenRevision: {} },
        markProjectViewed: async (id, revision) => { acked.push([id, revision]); },
        console: { error() {} },
    });
    vm.runInContext(`${lift('freshProjectRow')}\n${ackSource}
        ${lift('revealProjectQuestion')}
        globalThis.api = { ack: acknowledgeProjectAfterPaint,
            reveal: (inst) => revealProjectQuestion(lastProjectRows[0], inst, 't1', 'q1') };`, context);
    return { acked, calls, reveals, inst, project, context, api: context.api };
}

const flush = () => new Promise((resolve) => setImmediate(resolve));

test('opening a question supersedes an acknowledgement in flight instead of joining it', async () => {
    const h = revealHarness();
    const ordinary = h.api.ack(h.project, h.inst);
    const revealed = h.api.reveal(h.inst);
    assert.equal(h.reveals.length, 1, 'the question owns the viewport before either history or detail I/O');
    await flush();
    assert.equal(h.calls.length, 2, 'the question paint is its own request, not the one in flight');
    h.calls[0].settle({ painted: true, read: true });
    await ordinary;
    assert.deepEqual(h.acked, [], 'the superseded request acknowledges nothing');
    h.calls[1].settle({ painted: true, read: true });
    await flush();
    assert.equal(h.calls.length, 2, 'no read decision while the question is still being revealed');
    h.reveals[0].settle(true);
    await flush();
    h.calls[2].settle({ painted: true, read: false });
    await revealed;
    assert.deepEqual(h.acked, [], 'landing on the question is not reading the newer messages');
});

test('no acknowledgement decides while a question reveal is in progress; the reveal decides after it', async () => {
    const h = revealHarness();
    const revealed = h.api.reveal(h.inst);
    await flush();
    h.calls[0].settle({ painted: true, read: true });
    await flush();
    assert.equal(h.reveals.length, 1);
    // A state poll or an arrival edge during the reveal still paints, but reads nothing.
    const during = h.api.ack(h.project, h.inst);
    await flush();
    h.calls[1].settle({ painted: true, read: true });
    await during;
    assert.deepEqual(h.acked, [], 'the reader has not been placed yet');
    h.reveals[0].settle(true);
    await flush();
    assert.equal(h.calls.length, 3, 'the reveal ends with its own read decision');
    h.calls[2].settle({ painted: true, read: true });
    await revealed;
    assert.deepEqual(h.acked, [['p1', 5]], 'a reader at the newest messages after the reveal has read them');
});

// A room left is kept away (room_retire.js), hidden, and its paint is cancelled. Back on screen it must start a
// read of its own: the cancelled request can only land unpainted, so joining it would leave the dot until the next
// revision or scroll.
test('a room back from away never joins the paint cancelled when it left', async () => {
    const h = revealHarness();
    h.inst.hasPendingWork = () => true;
    h.inst.page.dataset = {};
    h.context.createRoomRetirement = createRoomRetirement;
    vm.runInContext(`${lift('cancelProjectPaint')}
        const rooms = createRoomRetirement({ instances: projectInstances, cancelPaint: cancelProjectPaint });
        globalThis.api.close = (pid) => { navState.activeProjectId = null; rooms.putAway(pid); };`, h.context);
    const before = h.api.ack(h.project, h.inst);
    await flush();
    h.api.close('p1');
    assert.equal(h.inst.page.hidden, true, 'the room is away: hidden, not destroyed');
    h.context.navState.activeProjectId = 'p1';
    h.inst.page.hidden = false;
    const reopened = h.api.ack(h.project, h.inst);
    assert.equal(h.calls.length, 2, 'the reopened panel reads again');
    h.calls[0].settle({ painted: true, read: true });
    await before;
    assert.deepEqual(h.acked, [], 'the cancelled paint acknowledges nothing');
    h.calls[1].settle({ painted: true, read: true });
    await reopened;
    assert.deepEqual(h.acked, [['p1', 5]]);
});

// This browser's saved text of Project p1 (room 9) under two data profiles of this origin: the one this document
// proves and another (astra 2). `forget` is chat_preview.js's eraser over this store; `kept` names the profiles left.
const OTHER_PROFILE = '1234567890abcdef';
function savedProfiles() {
    const storage = memoryStorage();
    storage.setItem(PREVIEW_KEY, PREVIEW_RECORD);
    const keys = [PREVIEW_SCOPE, OTHER_PROFILE].map(scope => [scope, previewEntryKey(scope, [9, 'p1'])]);
    for (const [, key] of keys) storage.setItem(key, '{"read":1,"rows":[]}');
    return { storage, kept: () => keys.filter(([, key]) => storage.values.has(key)).map(([scope]) => scope),
        forget: (ids, scope) => forgetProjectPreviews(ids, scope, storage) };
}
// What app.js's registryScope reads: the profile the page's current socket proved it serves (ws.js servingProfileScope:
// '' until its first frame names one) and the document's proven profile. The paint gate stays open, as on a fresh
// document before any socket spoke (canShowSavedProfile): it proves nothing (astra w3 3).
const pageProfile = (proven, serving = proven ? PREVIEW_SCOPE : '') => ({ ws: { servingProfileScope: () => serving,
    isConnected: () => true, canShowSavedProfile: () => true }, document: { scope: PREVIEW_SCOPE },
    documentScope: doc => doc.scope, provenScope });

// These polls stand for the owner's own view: an observer view moves no cursor (DESIGN
// "Unread"), so a leaked observer mode would turn every expected POST into none and make the
// negative cases pass for the wrong reason. Checked apart from the poll's own completion, so a
// leak (#5282) and an unfinished request (#3804) fail with different messages.
function assertOwnerReads() {
    let observer;
    try { observer = globalThis.sessionStorage?.getItem?.('ouroboros.observer') ?? null; } catch (err) {
        observer = `unreadable: ${err}`;
    }
    assert.equal(readAhead.ownerReads(), true, `the test process reads as an observer: ${JSON.stringify({
        node: process.version, sessionStorage: typeof globalThis.sessionStorage, observer })}`);
}

// A state snapshot that still shows the open room unread offers the read decision
// again through the real renderProjectsNav → acknowledgeProjectAfterPaint path: a
// failed POST is retried by the next poll even when the snapshot is unchanged, and
// the retry still posts only a read (painted, shown, the reader at the newest message).
function pollHarness({ read = true, hidden = false, failures = 1 } = {}) {
    assertOwnerReads();
    const posts = [], refreshes = [];
    let failing = failures;
    const inst = {
        page: { hidden, isConnected: true }, cancelHistoryPaint() {},
        refreshHistory: async ({ revision }) => { refreshes.push(revision); return { painted: true, read, revision }; },
    };
    const context = vm.createContext({
        ...readAhead,  // app.js imports these (DESIGN "Unread": a message read in another room)
        state: { projectSeenRevision: {} }, navState: { activeProjectId: 'p1' },
        projectInstances: new Map([['p1', inst]]), projectPaintRequests: new Map(), projectReveals: new Map(),
        projectActivityIndex: null, knownProjectsJson: '', lastProjectRows: [], projectsNav: { unreadRows: () => [] }, rooms: { forget() {} },
        document: { hidden: false },
        closeProjectPanel() {}, paintProjectsNav() {}, syncNavigationState() {}, patchProjectActivityMarkers() {},
        refreshSharedProjectSeen() {},
        fetchJson: async (_url, init = {}) => {
            const body = JSON.parse(init.body);
            posts.push(body.project_seen_revision);
            if (failing-- > 0) throw new Error('offline');
            return { ok: true, project_seen_revision: body.project_seen_revision };
        },
        console: { error() {} },
    });
    vm.runInContext(`${unreadRule}${ackSource}\n${lift('markProjectViewed')}\n${lift('mergeProjectSeenRevisions')}
        ${lift('renderProjectsNav')}
        globalThis.poll = () => renderProjectsNav([{ id: 'p1', name: 'P', chat_id: 9, lifecycle: 'active',
            visible_revision: 5 }], [9]);`, context);
    // One poll, awaited to its own end. renderProjectsNav registers the read request it starts for p1
    // before it returns, and that request's promise settles only after the paint, the decision, any
    // POST and the request's own cleanup; the old five event-loop turns only assumed the chain fits in
    // them. What withheld #3804's first POST was not established. Resolves to whether this poll started
    // a request of its own: a poll that must not read starts none, and there is then nothing to wait for.
    const poll = async () => {
        const before = context.projectPaintRequests.get('p1');
        context.poll();
        const request = context.projectPaintRequests.get('p1');
        const started = request !== undefined && request !== before;
        if (started) await request.promise;
        return started;
    };
    return { context, posts, refreshes, poll, unread: () => context.lastProjectRows[0]?._unread };
}

test('a late state poll while the window is hidden makes no Project history read or credit', async () => {
    const h = pollHarness({ failures: 0 });
    h.context.document.hidden = true;  // the Project itself remains mounted and selected
    assert.equal(await h.poll(), false, 'a hidden window starts no read');
    assert.deepEqual([h.refreshes, h.posts, h.unread()], [[], [], true]);
    h.context.document.hidden = false;
    assert.equal(await h.poll(), true, 'the shown window starts the read');
    assert.deepEqual([h.refreshes, h.posts, h.unread()], [[5], [{ p1: 5 }], false]);
});

test('a failed read acknowledgement is retried by the next unchanged state poll', async () => {
    const h = pollHarness();
    assert.equal(await h.poll(), true, 'the unread open room starts a read');
    assert.deepEqual(h.posts, [{ p1: 5 }], 'the reader at the newest message is acknowledged');
    assert.equal(h.unread(), true, 'the failed POST leaves the room unread');
    assert.equal(await h.poll(), true, 'the room still unread starts the read again');
    assert.deepEqual(h.posts, [{ p1: 5 }, { p1: 5 }], 'the same snapshot retries the same revision');
    assert.equal(h.context.state.projectSeenRevision.p1, 5);
    assert.equal(h.unread(), false, 'the confirmed cursor clears the dot');
    assert.equal(await h.poll(), false, 'a read room starts no read');
    assert.equal(h.posts.length, 2, 'a read room posts nothing more');
});

for (const [name, options, refreshes] of [
    ['whose reader is not at the newest message', { read: false }, 3],
    ['that is hidden', { hidden: true }, 0],
]) test(`state polls never acknowledge a room ${name}`, async () => {
    const h = pollHarness({ ...options, failures: 0 });
    const started = [];
    for (let i = 0; i < 3; i++) started.push(await h.poll());
    // A shown room starts its read on every poll and decides not to acknowledge; a hidden one starts none.
    assert.deepEqual(started, Array(3).fill(refreshes > 0));
    assert.deepEqual(h.posts, [], 'retrying the decision is not acknowledging');
    assert.equal(h.refreshes.length, refreshes, 'a shown room re-reads through the existing receipt; a hidden one does nothing');
    assert.equal(h.unread(), true);
});

// A question reveal belongs to the navigation that started it. Closing the room while
// its detail read is held, then reopening it ordinarily, is a new navigation: the old
// reveal neither blocks nor decides that showing's read, whether the reopen reuses a
// hidden pending-work survivor (its draft and staged files) or builds a new instance.
function navigationHarness({ pendingWork, exitAtOnce = true, stack = false, covers = stack, proven = true }) {
    const acked = [], built = [], held = [], saved = savedProfiles();
    const captures = [], navigations = [];
    let order = 0;
    const lookup = createProjectLookup(() => ++order, () => context.registryProfile());
    const instance = (options) => {
        const inst = {
            options, whys: [],  // what app.js built it with, and the action each paint it asked named
            page: { hidden: false, isConnected: true, dataset: {} }, generation: 0, draft: 'Yes, after the tag', leaving: false,
            // chat.js `leave`: its reads stop (a room leaving the screen); `closeTransient` closes the document it opened.
            leave() { this.leaving = true; this.generation += 1; }, stay() { this.leaving = false; },
            refreshes: 0, destroyed: false, latestShown: 0, transientCloses: 0, arrivals: [],
            hasPendingWork: () => pendingWork, hasPaintedHistory: () => true,
            // A return (chat.js `resume`): this room was left following its newest message.
            resume(arrive) { this.latestShown += 1; this.arrivals.push(arrive === true); },
            ws: { paused: false, pause() { this.paused = inst.away = true; }, resume() { this.paused = inst.away = false; } }, away: false,
            closeTransient() { this.transientCloses += 1; },
            cancelHistoryPaint() { this.generation += 1; },
            destroy() { this.destroyed = true; this.page.isConnected = false; },
            refreshHistory({ revision, why }) {
                this.whys.push(why);
                const own = ++this.refreshes && this.generation;
                return Promise.resolve().then(() => (own === this.generation && !this.destroyed
                    ? { painted: true, read: true, revision } : { painted: false, revision }));
            },
            // A reveal naming a question awaits its detail read until the test releases it.
            revealQuestion: (taskId, quizId) => (taskId && quizId
                ? new Promise((resolve) => held.push(resolve)) : Promise.resolve(false)),
        };
        built.push(inst);
        return inst;
    };
    const project = { id: 'p1', name: 'P', chat_id: 9, lifecycle: 'active', visible_revision: 5 };
    const context = vm.createContext({
        ...readAhead,  // app.js imports these (DESIGN "Unread": a message read in another room)
        navState: { activeProjectId: null, mobileDrawerOpen: false },
        projectsNav: { watchLookup: lookup.watch, refresh: lookup.changed }, refreshProjectsNav() {},
        projectInstances: new Map(), projectPaintRequests: new Map(), projectReveals: new Map(),
        lastProjectRows: [project], state: { projectSeenRevision: {}, projectChatIds: new Set() }, mainChat: null,
        projectPanelTitle: {}, projectPanelBody: {}, ctx: {},
        pageNavigation: { capture: () => { const place = {}; captures.push(place); return place; } },
        layers: { back: () => context.api.close() },
        // The panel's exit has run by the next sync here (as under reduced motion): a retired room is put away.
        showPage: async (_name, options) => { navigations.push(options); options.enter(); return true; },
        isStackLayout: () => stack, roomCoversMain: () => covers, createChatInstance: instance,
        // The window of an open place (place_window.js), closed unless a test opens it.
        placeWindow: { isOpen: () => false, asSheet: () => false, uncovered: () => null },
        document: { hidden: false },
        syncNavigationState() {
            if (context.mainChat) context.syncMainLifetime();
            if (exitAtOnce) for (const [pid, inst] of [...context.rooms.retiring]) context.rooms.settle(pid, inst);
        },
        markProjectViewed: async (id, revision) => { acked.push([id, revision]); },
        mainReads: 0, acknowledgeMainAfterPaint() { context.mainReads += 1; },  // Main's read decision (its own tests)
        mainUnread: 0, mainUnreadCount: () => context.mainUnread,
        console: { error() {} }, createRoomRetirement, roomSocket: (socket) => socket,
        ...pageProfile(proven), forgetProjectPreviews: saved.forget,  // chat_preview.js: a Project's saved text goes
    });
    vm.runInContext(`let projectNavigationGeneration = 0, projectPanelOpeningSince = 0;\n${unreadRule}
        ${['mainOnScreen', 'enterMain', 'underProject', 'mayLive', 'syncMainLifetime', 'cancelProjectPaint', 'supersedeLandings', 'closeProjectPanel',
        'openProjectPanel', 'landInProject', 'registryScope', 'registryProfile', 'projectAnswer', 'resolveProjectRoom', 'freshProjectRow', 'revealProjectQuestion']
        .map(lift).join('\n')}\n${ackSource}
        const rooms = createRoomRetirement({ instances: projectInstances, cancelPaint: cancelProjectPaint });
        Object.assign(globalThis, { rooms, openProjectPanel });
        globalThis.api = { open: (options) => openProjectPanel(lastProjectRows[0], options), close: () => closeProjectPanel(), supersedeLandings,
            openAs: (project, options) => openProjectPanel(project, options) };`,
    context);
    return { acked, built, held, saved, project, captures, navigations, context, api: context.api };
}

test('sidebar Project openings skip the outgoing place capture, while a Project reference takes it once', async () => {
    const h = navigationHarness({ pendingWork: false });
    await h.api.open({ openOnly: true, map: true });
    const other = { ...h.project, id: 'p2', chat_id: 10 };
    await h.api.openAs(other, { openOnly: true, map: true });
    assert.equal(h.context.navState.activeProjectId, other.id);
    assert.deepEqual(h.captures, [], 'app.js takes no unused snapshot on a sidebar switch');
    assert.equal(h.navigations.at(-1).origin, null);
    h.context.apiClient = { projectById: async () => ({ projects: [h.project] }) };
    await h.api.openAs({ id: h.project.id, name: h.project.name }, { openOnly: true });
    assert.equal(h.context.navState.activeProjectId, h.project.id);
    assert.equal(h.captures.length, 1);
    assert.equal(h.navigations.at(-1).origin, h.captures[0], 'the reference passes its capture to Back');
});

test('a door to the very Project under an open place closes the window with a way back, and lands only what it asks for', async () => {
    const h = navigationHarness({ pendingWork: false });
    await h.api.open({ map: true });
    const room = h.built[0], arrivals = room.arrivals.length, focused = [];
    h.navigations.length = 0; h.captures.length = 0;
    let uncovered;
    Object.assign(h.context, { focusProjectRoom: () => focused.push('its feed') });
    Object.assign(h.context.placeWindow, { isOpen: () => true, uncovered: () => new Promise((resolve) => { uncovered = resolve; }) });
    Object.assign(h.context.document, { body: 'body', activeElement: 'body' });
    h.context.showPage = async (_name, options) => { h.navigations.push(options); return true; };
    await h.api.open();  // no `openOnly`: at rest a press on the open Project's own row closes it
    const [{ origin, key, closeProject, map }] = h.navigations;
    assert.deepEqual([h.navigations.length, key, closeProject, map], [1, 'project:p1', false, false]);
    assert.equal(origin, h.captures[0], 'the place left is held at the press: the header offers the way back to it');
    assert.deepEqual([h.context.navState.activeProjectId, h.built.length, room.arrivals.length - arrivals], ['p1', 1, 0], 'the room is where it was');
    assert.deepEqual(focused, [], 'the window still covers it');
    uncovered(true); await flush();
    assert.deepEqual(focused, ['its feed'], 'once it has gone the room has the keys');
    await h.api.open({ map: true, openOnly: true });
    assert.deepEqual([h.navigations.at(-1).origin, h.captures.length], [null, 1], 'from the list nothing is owed');
    h.context.document.activeElement = 'a field';
    uncovered(true); await flush();
    assert.equal(focused.length, 1, 'a focus placed meanwhile stays');
});

test('a door to the Project from a place keeps the way back its own lookup was handed', async () => {
    const h = navigationHarness({ pendingWork: false }), origin = {};
    await h.api.open({ openOnly: true, origin });
    assert.deepEqual([h.navigations.at(-1).origin === origin, h.captures], [true, []], 'held at the press, not after the read');
});

// A document a chat opened (the reader, the file dialog) is a modal over the whole
// app: when its room leaves the screen it closes, and only it; the room is kept for its return.
// A room shown closes the document Main had open in either layout. Main itself leaves only where the room
// covers it (the stack layout); docked beside a Project it stays on screen and live (the owner's rule: Main is
// live while any of it is visible).
for (const stack of [true, false]) for (const pendingWork of [true, false]) {
    test(`a room ${pendingWork ? 'with' : 'without'} pending work leaving the screen leaves no document open over the next view (${stack ? 'stack' : 'docked'})`, async () => {
        const h = navigationHarness({ pendingWork, stack });
        // chat.js `leave` stops the room's reads and draws; `closeTransient` closes only the document it opened.
        const main = { page: { hidden: false, dataset: {} }, transientCloses: 0, leaves: 0,
            leave() { this.leaves += 1; }, closeTransient() { this.transientCloses += 1; }, resume() {},
            ws: { paused: false, pause() { this.paused = true; }, resume() { this.paused = false; } } };
        Object.assign(h.context, { mainChat: main });
        h.context.state.activePage = 'chat';
        await h.api.open();
        assert.equal(main.transientCloses, 1, 'a room shown over Main closes the document Main had open');
        assert.deepEqual([main.leaves, main.ws.paused], stack ? [1, true] : [0, false],
            stack ? 'covered, Main leaves and stops hearing its frames' : 'docked beside the room, Main stays live');
        const room = h.built[0];
        assert.equal(room.transientCloses, 0, 'the room shown keeps its own');
        h.api.close();
        assert.ok(room.transientCloses > 0, 'the kept room closes its document before it is hidden');
        assert.deepEqual([room.destroyed, room.page.hidden, room.away, room.page.dataset.pendingWork],
            [false, true, true, pendingWork ? '1' : undefined], 'and is kept away, marked when it holds staged files');
        assert.equal(room.draft, 'Yes, after the tag');
        await h.api.open();
        assert.equal(h.built.at(-1), room, 'the kept room is the one shown again');
        assert.deepEqual([room.page.hidden, room.away, room.page.dataset.pendingWork], [false, false, undefined]);
        assert.equal(main.transientCloses, 2);
        assert.equal(main.leaves, stack ? 2 : 0);
    });
}

// Who may say which room opens (CLIENT_CONTRACT §6): the caller's own answer, or the registry asked by the id.
test('a row that names its room opens as it stands; a newer answer is never replaced by the older feed row', async () => {
    const h = navigationHarness({ pendingWork: false });
    await h.api.openAs({ ...h.project, name: 'Renamed since that feed' });
    assert.equal(h.context.projectPanelTitle.textContent, 'Renamed since that feed');
    assert.equal(h.built.length, 1);
});

test('an older list row opens only the same Project, chat and profile, including a closed Project', async () => {
    const h = navigationHarness({ pendingWork: false, proven: true });
    const reads = [], warnings = [];
    const older = { id: 'p1', name: 'An older room', expectedChatId: 9, profileScope: PREVIEW_SCOPE };
    const valid = { profile_scope: PREVIEW_SCOPE, projects: [{ ...h.project, closed: { at: 'yesterday' } }] };
    const replies = [{ ...valid, profile_scope: OTHER_PROFILE }, { ...valid, projects: [{ ...h.project, chat_id: 10 }] },
        { ...valid, projects: [{ ...h.project, id: 'p2' }] }, { ...valid, projects: [], complete: false }, valid];
    Object.assign(h.context, { fmt: text => text, showToast: text => warnings.push(text),
        apiClient: { projectById: async id => { reads.push(id); return replies.shift(); } } });
    for (let n = 0; n < 4; n++) {
        await h.api.openAs(older, { map: true, openOnly: true });
        assert.equal(h.built.length, 0);
        assert.deepEqual(h.saved.kept(), [PREVIEW_SCOPE, OTHER_PROFILE]);
    }
    await h.api.openAs(older, { map: true, openOnly: true });
    assert.deepEqual(reads, Array(5).fill('p1'));
    assert.equal(h.built[0].options.chatId, 9);
    assert.equal(warnings.length, 4);
});

test('an unscoped sidebar address cannot open a named profile or inherit its deletion', async () => {
    const h = navigationHarness({ pendingWork: false, proven: false });
    const older = { id: 'p1', expectedChatId: 9, profileScope: '' };
    h.context.document.scope = '';
    const replies = [[h.project], []].map(projects => ({ projects, profile_scope: OTHER_PROFILE }));
    Object.assign(h.context, { fmt: text => text, showToast() {}, apiClient: { projectById: async () => replies.shift() } });
    await h.api.openAs(older, { openOnly: true });
    await h.api.openAs(older, { openOnly: true });
    assert.equal(h.built.length, 0);
    assert.deepEqual(h.saved.kept(), [PREVIEW_SCOPE, OTHER_PROFILE]);
});

test('a profile change during an exact lookup cannot open a room or release a saved copy', async () => {
    for (const projects of [[], [{ id: 'p1', chat_id: 9, lifecycle: 'active' }]]) {
        const h = navigationHarness({ pendingWork: false });
        let release;
        Object.assign(h.context, { fmt: text => text, showToast() {},
            apiClient: { projectById: () => new Promise(resolve => { release = resolve; }) } });
        const pending = h.api.openAs({ id: 'p1' }, { openOnly: true });
        h.context.document.scope = OTHER_PROFILE;
        h.context.ws.servingProfileScope = () => OTHER_PROFILE;
        release({ projects });
        await pending;
        assert.equal(h.built.length, 0);
        assert.deepEqual(h.saved.kept(), [PREVIEW_SCOPE, OTHER_PROFILE]);
    }
});

test('a legacy Project numbered 1 can never open Main as its own room', async () => {
    const h = navigationHarness({ pendingWork: false });
    Object.assign(h.context, { fmt: text => text, showToast() {},
        apiClient: { projectById: async () => ({ projects: [{ ...h.project, chat_id: 1 }] }) } });
    await h.api.openAs({ id: 'p1', expectedChatId: 1 }, { openOnly: true });
    assert.equal(h.built.length, 0);
    assert.equal(h.context.navState.activeProjectId, null);
    assert.deepEqual(h.acked, []);
});

// Its word that the Project is gone or going takes the room's saved text too (astra 1), for the data profile that word
// speaks for (astra 2): the profile the answer names, else this document's while its socket proves it, else none. The
// same Project id under another profile keeps its own; an unreadable answer takes nothing.
const DELETING = { id: 'p1', name: 'P', chat_id: 9, lifecycle: 'deleting' };
for (const [answer, says, proven, kept] of [
    [{ projects: [], profile_scope: OTHER_PROFILE }, 'gone in another profile', true, [PREVIEW_SCOPE]],
    [{ projects: [DELETING], profile_scope: PREVIEW_SCOPE }, 'deleting in this profile', false, [OTHER_PROFILE]],
    [{ projects: [] }, 'gone, naming no profile, to a socket that proves this one', true, [OTHER_PROFILE]],
    [{ projects: [DELETING] }, 'deleting, naming no profile, to a socket that proves none', false, [PREVIEW_SCOPE, OTHER_PROFILE]],
    [{}, 'unreadable', true, [PREVIEW_SCOPE, OTHER_PROFILE]]]) {
    test(`a reference reads its room by its id: an older feed row opens nothing the registry answers ${says}`, async () => {
        const h = navigationHarness({ pendingWork: false, proven });
        const reads = [], toasts = [];
        Object.assign(h.context, { fmt: (text) => text, showToast: (text) => toasts.push(text),
            apiClient: { projectById: async (id) => { reads.push(id); return answer; } } });
        await h.api.openAs({ id: 'p1', name: 'P' }, { openOnly: true });
        assert.deepEqual(reads, ['p1'], 'the feed names p1 active, and the registry is asked all the same');
        assert.equal(h.built.length, 0, 'no room is built');
        assert.equal(h.context.navState.activeProjectId, null, 'the view stays');
        assert.equal(toasts.length, 1, 'and says why');
        assert.deepEqual(h.saved.kept(), kept, 'the saved text of p1 left, by profile');
    });
}

// The registry announces a change while a Project is open: app.js asks for that Project's exact row. That answer is the
// registry's word on it, whether the owner is still in the room when it comes or not. Only the very room it was asked for
// closes on it, and one that is still open does so whatever was pressed in it or opened over it meanwhile.
const projectsChanged = (() => {
    const from = source.indexOf("ws.on('projects_changed', ");
    const until = source.indexOf('\n});\n', from);
    assert.ok(from >= 0 && until > from, 'app.js hears projects_changed at its top level');
    return source.slice(from, until + 4);
})();

for (const [source, target, change, stale] of [
    ['older row', { expectedChatId: 9, profileScope: PREVIEW_SCOPE }, { project_id: 'p1', chat_id: 9 }, true],
    ['unlisted reference', {}, { project_id: 'p1' }, true],
    ['unlisted reference with a chat-only notice', {}, { chat_id: 9 }, true],
    ['unlisted reference with an unaddressed notice', {}, {}, true],
    ['unlisted reference with a different chat changing', {}, { chat_id: 10 }, false],
    ['older row with another project changing', { expectedChatId: 9 }, { project_id: 'p3', chat_id: 11 }, false],
]) test(`a delayed active lookup after a registry change, ${source}, ${stale ? 'stays put' : 'opens'}`, async () => {
    const h = navigationHarness({ pendingWork: false }), notices = [];
    const other = { ...h.project, id: 'p2', name: 'On screen', chat_id: 10, visible_revision: 0 };
    await h.api.openAs(other);
    h.context.lastProjectRows = [other];
    let release, changed;
    Object.assign(h.context, {
        fmt: (text, params) => params?.error || text, showToast: text => notices.push(text),
        apiClient: { projectById: id => id === 'p1' ? new Promise(resolve => { release = resolve; })
            : Promise.resolve({ projects: [other] }) },
    });
    h.context.ws.on = (_event, listener) => { changed = listener; };
    vm.runInContext(projectsChanged, h.context);
    const opening = h.api.openAs({ id: 'p1', ...target }, { openOnly: true });
    changed({ type: 'projects_changed', ...change });
    release({ projects: [h.project], profile_scope: PREVIEW_SCOPE });
    await opening;
    assert.equal(h.context.navState.activeProjectId, stale ? 'p2' : 'p1');
    assert.equal(h.built.length, stale ? 1 : 2);
    assert.equal(h.built[0].draft, 'Yes, after the tag');
    assert.deepEqual(notices, stale ? ['the project could not be confirmed. Try again.'] : []);
    assert.deepEqual(h.saved.kept(), [PREVIEW_SCOPE, OTHER_PROFILE], 'a change alone proves no deletion');
});

// No socket notice and no sidebar row. Only the saved preview put this chat in the page's keep.
for (const [caseName, blocked] of [
    ['missing', true], ['deleting', true], ['saved again', true], ['active', false], ['incomplete', false], ['failed', false],
    ['foreign profile', false], ['older page', false], ['different chat', false], ['different project', false],
]) test(`a preview-only address and a pending unlisted reference: ${caseName}`, async t => {
    const env = installDomDouble(), previous = globalThis.localStorage;
    const store = globalThis.localStorage = memoryStorage();
    t.after(() => { globalThis.localStorage = previous; env.restore(); });
    t.mock.timers.enable({ apis: ['Date'], now: 1_000_000 });
    const h = navigationHarness({ pendingWork: false }), target = h.project;
    const room = [caseName === 'different chat' ? 10 : target.chat_id, caseName === 'different project' ? 'p2' : target.id];
    const preview = createChatPreview({ feed: env.el(), room, scope: PREVIEW_SCOPE, label: () => 'You' });
    preview.save([{ history_id: 'chat:1', text: 'Saved words', role: 'user' }]);
    t.after(() => preview.destroy());
    const entry = previewEntryKey(PREVIEW_SCOPE, room);
    assert.ok(store.getItem(entry));
    t.mock.timers.tick(1);
    const header = env.el(), list = env.el(), requests = [], notices = [];
    env.doc.body.append(header, list);
    let order = 0, release;
    const nav = createProjectsNav({ header, list, feed: () => [], feedOrder: () => 0, nextOrder: () => ++order,
        profileScope: () => PREVIEW_SCOPE, activeId: () => null, onListRead() {}, onShown() {},
        readPage: async body => {
            requests.push(body);
            if (caseName === 'failed') throw new Error('offline');
            const complete = caseName !== 'incomplete';
            return { projects: ['active', 'deleting'].includes(caseName) ? [{ ...target, lifecycle: caseName }] : [],
                profile_scope: caseName === 'foreign profile' ? OTHER_PROFILE : PREVIEW_SCOPE, complete,
                basis: 'message', catalog_revision: 'r1', next_key: null, remaining: complete ? 0 : null, total: complete ? 0 : null };
        } });
    t.after(() => nav.destroy());
    Object.assign(h.context, { projectsNav: nav, lastProjectRows: [], fmt: text => text, showToast: text => notices.push(text),
        apiClient: { projectById: () => new Promise(resolve => { release = resolve; }) } });
    const input = header.querySelector('input');
    input.value = 'unrelated';
    if (caseName === 'older page') input.emit('input');
    const opening = h.api.openAs({ id: target.id }, { openOnly: true });
    if (caseName !== 'older page') input.emit('input');
    if (caseName === 'saved again') {
        t.mock.timers.tick(1);
        preview.save([{ history_id: 'chat:2', text: 'Saved after the page request', role: 'user' }]);
    }
    await flush();
    assert.deepEqual(requests.map(body => body.keep), [[room[0]]]);
    assert.equal(nav.row(target.id), null);
    assert.equal(list.querySelector('.nav-project-item'), null);
    const erased = ['missing', 'deleting', 'older page', 'different chat', 'different project'].includes(caseName);
    assert.equal(store.getItem(entry) === null, erased);
    release({ projects: [target], profile_scope: PREVIEW_SCOPE });
    await opening;
    assert.equal(h.context.navState.activeProjectId, blocked ? null : target.id);
    assert.equal(h.built.length, blocked ? 0 : 1);
    assert.equal(notices.length, blocked ? 1 : 0);
});

test('a superseded lookup settling cannot release the newer press, even while the page waits to leave', async () => {
    const h = navigationHarness({ pendingWork: false });
    const replies = [];
    let leave;
    Object.assign(h.context, {
        apiClient: { projectById: () => new Promise(resolve => replies.push(resolve)) },
        showPage: (_name, options) => new Promise(resolve => {
            leave = () => {
                if (!options.current()) return resolve(false);
                options.enter();
                resolve(true);
            };
        }),
    });
    const first = h.api.openAs({ id: 'p2' });
    const second = h.api.openAs({ id: 'p1' });
    replies[0]({ projects: [] });
    await first;
    replies[1]({ projects: [h.project] });
    await flush();
    h.context.projectsNav.refresh('p1');
    leave();
    await second;
    assert.equal(h.built.length, 0);
    assert.equal(h.context.navState.activeProjectId, null);
});

for (const [answer, says, forgets] of [[{ projects: [] }, 'no row', true],
    [{ projects: [{ id: 'p1', chat_id: 9, lifecycle: 'deleting' }] }, 'deleting', true],
    [{ projects: [{ id: 'p1', chat_id: 9, lifecycle: 'active' }] }, 'active', false], [{}, 'unreadable', false],
    [null, 'a failed read', false]]) for (const [meanwhile, move] of Object.entries({
    'the room left': (page) => { page.navState.activeProjectId = null; },
    'another Project chosen': (page) => { page.projectInstances.set('p2', {}); page.navState.activeProjectId = 'p2'; },
    'the room made anew': (page) => { page.projectInstances.set('p1', {}); },
    'the room still open': (page) => page.supersedeLandings(),
    'the profile changed': (page) => {
        page.document.scope = OTHER_PROFILE;
        page.ws.servingProfileScope = () => OTHER_PROFILE;
    },
})) {
    const admittedDeletion = forgets && meanwhile !== 'the profile changed';
    test(`the open Project's exact row read on projects_changed, ${says}, ${admittedDeletion ? 'takes' : 'keeps'} its saved text (${meanwhile})`, async () => {
        const saved = savedProfiles(), heard = new Map(), closes = [];
        let reply;
        const context = vm.createContext({
            ...pageProfile(true), state: { projectChatIds: new Set() },
            navState: { activeProjectId: 'p1' }, projectsNav: { refresh() {} }, refreshProjectsNav() {},
            projectInstances: new Map([['p1', {}]]), projectReveals: new Map(),
            apiClient: { projectById: () => new Promise((resolve, reject) => { reply = data => (data ? resolve(data) : reject(new Error('offline'))); }) },
            forgetProjectPreviews: saved.forget, closeProjectPanel: () => closes.push(context.navState.activeProjectId),
        });
        context.ws.on = (type, fn) => heard.set(type, fn);
        vm.runInContext(`let projectNavigationGeneration = 0;\n${['registryScope', 'registryProfile', 'projectAnswer', 'supersedeLandings'].map(lift).join('\n')}
            ${projectsChanged}\nglobalThis.supersedeLandings = supersedeLandings;`, context);
        heard.get('projects_changed')({ type: 'projects_changed' });
        move(context);  // before the answer comes
        reply(answer);
        await flush();
        assert.deepEqual(saved.kept(), admittedDeletion ? [OTHER_PROFILE] : [PREVIEW_SCOPE, OTHER_PROFILE],
            'this document\'s profile, which its socket proves, loses p1\'s saved text');
        assert.deepEqual(closes, forgets && meanwhile === 'the room still open' ? ['p1'] : [], 'a room gone closes, no other does');
    });
}

// Only an admitted whole list (Show all or a legacy host) can release omitted Projects under the profile it names.
const NEIGHBOUR = { id: 'kept', chat_id: 8, lifecycle: 'active' };
for (const [answer, says, kept] of [
    [{ projects: [NEIGHBOUR], complete: true, profile_scope: OTHER_PROFILE }, 'complete in another profile', [PREVIEW_SCOPE]],
    [{ projects: [NEIGHBOUR], complete: true, profile_scope: PREVIEW_SCOPE }, 'complete in this profile', [OTHER_PROFILE]],
    [{ projects: [NEIGHBOUR], complete: false, profile_scope: PREVIEW_SCOPE }, 'incomplete, with a healthy neighbour',
        [PREVIEW_SCOPE, OTHER_PROFILE]],
    [{ projects: [NEIGHBOUR] }, 'from a core that says neither', [PREVIEW_SCOPE, OTHER_PROFILE]]]) {
    test(`the list of every Project, ${says}, ${kept.length === 2 ? 'takes nothing' : 'takes the omitted Project\'s saved text there'}`, async t => {
        const saved = savedProfiles();
        const storage = globalThis.localStorage;
        globalThis.localStorage = saved.storage;
        t.after(() => { globalThis.localStorage = storage; });
        const signal = new AbortController().signal;
        const whole = await readProjectWindow({ readList: async () => answer, signal });
        assert.equal(whole.answer, answer);
        assert.deepEqual(saved.kept(), [PREVIEW_SCOPE, OTHER_PROFILE], 'the request alone retires no saved text');
        whole.confirm();
        assert.deepEqual(saved.kept(), kept);
        await assert.rejects(readProjectWindow({ readList: async () => { throw new Error('offline'); }, signal }), /offline/);
        assert.deepEqual(saved.kept(), kept, 'a failed read takes nothing');
    });
}

// app.js's one state reader as it stands at its top level: state_snapshots.js's sequencer (the feed it holds for an
// unreadable one too) and the callback that applies every body it admits, painting the sidebar's Project list.
const stateReader = (() => {
    const from = source.indexOf('\nconst stateSnapshots = createStateSnapshotSequencer(') + 1;
    const until = source.indexOf('\n});\n', from);
    assert.ok(from > 0 && until > from, 'app.js applies its state reads at its top level');
    return source.slice(from, until + 4);
})();
// The sidebar fed by that reader, p1 (room 9) its one Project: `read(lifecycle)` admits a state body carrying p1 in that
// lifecycle (`null`: a body naming no feed; 'unreadable': a feed the registry could not read), `repaint()` paints the
// list's own rows again as a pin confirmed and the preferences read do, `changed` is the row menu's onChanged.
function sidebarHarness({ page = pageProfile(true), saved = savedProfiles() } = {}) {
    const menus = [];
    const context = vm.createContext({
        ...readAhead, ...page, createStateSnapshotSequencer, heldProjectChatIds, forgetProjectPreviews: saved.forget,
        state: { projectSeenRevision: {}, projectChatIds: new Set() }, navState: { activeProjectId: null },
        projectRooms: new Map(), reconcileProjectRooms: rooms => ({ rooms }), activitySocketDisconnected: false,
        projectActivityIndex: { byChat: new Map() }, indexRooms, Map,
        applyTaskBindings() {}, hydrateOpenChatsFromState() {}, observeMainRevision() {}, markProjectActivityUnknown() {},
        evolution: null, projectHeader: null, settingsControls: null, knownProjectsJson: '', projectsFeedOrder: 0,
        lastProjectRows: [], rooms: { forget() {} }, IDLE_SUMMARY: {}, projectPin: { saving: () => false }, apiClient: {},
        markView: () => ({}), markWords: () => '', whenWords: () => '',
        openProjectRowMenu: (_project, options) => menus.push(options) > 0,
        projectsNav: { unreadRows: () => [], row: id => context.lastProjectRows.find(row => row.id === id) || null,
            noteChange() {}, refresh() {}, keyboardHome: () => null },
        closeProjectPanel() {}, paintProjectsNav() {}, syncNavigationState() {}, patchProjectActivityMarkers() {},
        refreshProjectsNav() {}, refreshSharedProjectSeen() {},
    });
    vm.runInContext(`${unreadRule}${['buildProjectActivityIndex', 'renderProjectsNav', 'registryScope', 'openProjectMenu'].map(lift).join('\n')}
        ${stateReader}\nglobalThis.stateSnapshots = stateSnapshots;`, context);
    const body = (projects, extra = {}) => ({ rooms: {}, works: [], project_listable_count: 1, project_chat_ids: [9],
        project_messages_revision: 'r1', ...(projects ? { projects } : {}), ...extra });
    const read = lifecycle => assert.equal(context.stateSnapshots.apply(context.stateSnapshots.begin(), lifecycle === 'unreadable'
        ? body([], { project_listable_count: null, project_chat_ids: null })
        : body(lifecycle && [{ id: 'p1', name: 'P', chat_id: 9, lifecycle, visible_revision: 5 }])), true, 'admitted');
    return { context, read, repaint: () => context.renderProjectsNav(context.lastProjectRows, [9]),
        changed: change => menus[0].onChanged(change) };
}

test('a legacy registry row leaves Main its frames, unread and work', () => {
    const { context } = sidebarHarness();
    const rows = [{ id: 'legacy', chat_id: 1, visible_revision: 7 }, { id: 'regular', chat_id: 9 }];
    context.projectRooms.set('1', { owner: true, mark: 'moving', word: 'Working' });
    context.projectRooms.set('9', { owner: false, mark: 'still', word: 'Waiting' });
    context.stateSnapshots.apply(context.stateSnapshots.begin(), {
        projects: rows, project_chat_ids: [1, 9], project_listable_count: 2, rooms: {}, works: [],
    });
    assert.deepEqual([...context.state.projectChatIds], [9]);
    assert.equal(context.lastProjectRows.find(row => row.id === 'legacy')._unread, false);
    assert.deepEqual([...context.projectActivityIndex.byChat.keys()], ['9']);
    assert.equal(context.projectActivityIndex.aggregate.owner, false);
    assert.equal(context.projectRooms.get('1').owner, true);
});

// The sidebar's `deleting` rows (the state read, which names no profile) and the delete action's own answer speak for
// this document's profile while its socket proves it (registryScope), and for none otherwise.
for (const proven of [true, false]) {
    test(`a deleting row of the state read ${proven ? 'takes this profile\'s saved text of it' : 'takes nothing while the socket proves no profile'}`, () => {
        const saved = savedProfiles(), h = sidebarHarness({ page: pageProfile(proven), saved });
        h.read('deleting');
        assert.deepEqual(saved.kept(), proven ? [OTHER_PROFILE] : [PREVIEW_SCOPE, OTHER_PROFILE]);
    });
}
test('the profile a registry word speaks for: the one it names, else the document\'s where its socket proved it', () => {
    const scopeOf = (answer, serving, document = { scope: PREVIEW_SCOPE }, connected = true) => {
        const page = pageProfile(true, serving);
        page.ws.isConnected = () => connected;
        const context = vm.createContext({ ...page, document });
        vm.runInContext(lift('registryScope'), context);
        return context.registryScope(answer);
    };
    assert.equal(scopeOf({ profile_scope: OTHER_PROFILE }, ''), OTHER_PROFILE, 'named: whatever the socket proved');
    assert.equal(scopeOf({ profile_scope: 'not a profile' }, PREVIEW_SCOPE), '', 'named but unproven: none, never the document\'s');
    assert.equal(scopeOf({ projects: [] }, PREVIEW_SCOPE), PREVIEW_SCOPE);
    assert.equal(scopeOf(undefined, PREVIEW_SCOPE), PREVIEW_SCOPE, 'the delete action\'s own answer names none');
    assert.equal(scopeOf(undefined, ''), '', 'a socket that proved nothing yet: the open paint gate is no proof');
    assert.equal(scopeOf(undefined, OTHER_PROFILE), '', 'a socket that proved another profile');
    assert.equal(scopeOf(undefined, PREVIEW_SCOPE, undefined, false), '', 'a socket no longer connected');
    assert.equal(scopeOf(undefined, '', { scope: '' }), '', 'a document that proves no profile');
});

// Astra w3 3 on the page's real socket (ws.js): a fresh document may paint before any socket spoke, but a registry word
// naming no profile heard then takes nothing; once the current socket proved this document's profile, it takes that
// profile's saved text; a socket that proved another profile takes none.
test('a word naming no profile takes saved text only where the real socket proved this document\'s profile', (t) => {
    const native = globalThis.WebSocket;
    globalThis.WebSocket = class { static CONNECTING = 0; static OPEN = 1; readyState = 1; send() {} close() {} };
    t.after(() => { globalThis.WebSocket = native; });
    for (const [serving, says, kept] of [['', 'a fresh socket that proved nothing yet', [PREVIEW_SCOPE, OTHER_PROFILE]],
        [PREVIEW_SCOPE, 'the current socket proved this document\'s profile', [OTHER_PROFILE]],
        [OTHER_PROFILE, 'the current socket proved another profile', [PREVIEW_SCOPE, OTHER_PROFILE]]]) {
        const ws = new WS('ws://unused'), saved = savedProfiles();
        if (serving) {  // the serving socket's first frame names its profile (gateway/ws.py)
            ws.connect();
            ws.ws.onmessage({ data: JSON.stringify({ type: 'connection_profile', profile_scope: serving }) });
        } else assert.equal(ws.canShowSavedProfile(), true, 'the fresh document may paint');
        const context = vm.createContext({ ws, document: { scope: PREVIEW_SCOPE }, documentScope: doc => doc.scope,
            provenScope, forgetProjectPreviews: saved.forget });
        vm.runInContext(`${lift('registryScope')}\n${lift('projectAnswer')}`, context);
        assert.equal(context.projectAnswer('p1', { projects: [] }), null, `${says}: the exact lookup names no row`);
        assert.deepEqual(saved.kept(), kept, `${says}: the saved text of p1 left, by profile`);
    }
});

// The row menu's Delete marks its row `deleting` before the core answers (project_create.js), so the list stops
// offering the Project at once. That mark is this page's, not the registry's word: a repaint from the list's own rows
// meanwhile (a pin confirmed, the preferences read, a state read without rows) takes no saved text, so a refused delete
// keeps it. The core's answer that it fenced the Project, or a state read's own `deleting` row, takes it (astra w3, the
// delete path).
for (const [says, answer, kept] of [
    ['refused: the next state read shows it active', (h) => { h.changed({ authoritative: true }); h.read('active'); },
        [PREVIEW_SCOPE, OTHER_PROFILE]],
    ['answered: the core fenced it', (h) => h.changed({ authoritative: true, projectId: 'p1', lifecycle: 'deleting' }),
        [OTHER_PROFILE]],
    ['shown deleting by a state read before the answer', (h) => h.read('deleting'), [OTHER_PROFILE]]]) {
    test(`a delete marked before the core answers takes no saved text until its word: ${says}`, () => {
        const saved = savedProfiles(), h = sidebarHarness({ saved });
        h.read('active');
        assert.equal(h.context.openProjectMenu({ dataset: { navProjectId: 'p1' }, querySelector: () => null }), true);
        h.changed({ projectId: 'p1', lifecycle: 'deleting', optimistic: true });  // the menu's Delete, confirmed
        assert.equal(h.context.lastProjectRows[0].lifecycle, 'deleting', 'the list shows it going at once');
        h.repaint();  // a repaint from the list's own rows
        assert.deepEqual(saved.kept(), [PREVIEW_SCOPE, OTHER_PROFILE], 'before the core answered: nothing taken');
        answer(h);
        assert.deepEqual(saved.kept(), kept, says);
    });
}

// Astra w4 1: a `deleting` row heard before the socket proved this document's profile takes nothing, and stays in the
// list's own rows. Painting them again once the socket proved the profile is no new word, whatever paints them: a pin
// confirmed or the preferences read (renderProjectsNav over lastProjectRows), a state read naming no feed, or one whose
// feed the registry could not read (state_snapshots.js holds the earlier body's rows). A state read that brings the row
// again takes saved text: this profile's, under the proof in hand as it is admitted; the other profile's stays.
for (const [how, repaint] of [['a repaint of the list\'s own rows', h => h.repaint()],
    ['a state read naming no feed', h => h.read(null)], ['a state read whose feed is held', h => h.read('unreadable')]]) {
    test(`a deleting row heard before the socket proved its profile takes nothing on ${how} after the proof`, (t) => {
        const native = globalThis.WebSocket;
        globalThis.WebSocket = class { static CONNECTING = 0; static OPEN = 1; readyState = 1; send() {} close() {} };
        t.after(() => { globalThis.WebSocket = native; });
        const ws = new WS('ws://unused'), saved = savedProfiles();
        const h = sidebarHarness({ saved, page: { ws, document: { scope: PREVIEW_SCOPE }, documentScope: doc => doc.scope,
            provenScope } });
        assert.equal(ws.canShowSavedProfile(), true, 'the fresh document may paint');
        h.read('deleting');
        assert.deepEqual(saved.kept(), [PREVIEW_SCOPE, OTHER_PROFILE], 'heard before any socket proved it: nothing taken');
        ws.connect();  // the serving socket's first frame names its profile (gateway/ws.py)
        ws.ws.onmessage({ data: JSON.stringify({ type: 'connection_profile', profile_scope: PREVIEW_SCOPE }) });
        assert.equal(h.context.registryScope(), PREVIEW_SCOPE, 'the socket now proves this document\'s profile');
        repaint(h);
        assert.deepEqual(h.context.lastProjectRows.map(row => row.lifecycle), ['deleting'], `${how}: still shown going`);
        assert.deepEqual(saved.kept(), [PREVIEW_SCOPE, OTHER_PROFILE], `${how}: no new word, nothing taken`);
        h.read('deleting');
        assert.deepEqual(saved.kept(), [OTHER_PROFILE], 'a state read that brings it again takes this profile\'s only');
    });
}

// The read a Project's paint makes names its action (history_attribution.py): the room built now asks it as its
// opening, its Retry as a retry; a kept room's return, as an unread receipt's own.
test('a Project room built now asks its paint as its opening, its Retry as a retry, a return as the receipt\'s', async () => {
    const h = navigationHarness({ pendingWork: false });
    await h.api.open();
    const room = h.built[0];
    const said = () => room.whys.map((why) => why && why.reason);  // made in app.js's own realm
    assert.deepEqual(said(), ['open']);
    await room.options.onHistoryRetry();
    assert.deepEqual(said(), ['open', 'retry']);
    h.api.close();
    await h.api.open();
    assert.deepEqual([h.built.length, room.whys.at(-1)], [1, null], 'the same room, back: no action named');
});

test('a reference opens what the registry answers for its id, a superseded read nothing', async () => {
    const h = navigationHarness({ pendingWork: false });
    const held = [];
    Object.assign(h.context, { apiClient: { projectById: () => new Promise((resolve) => held.push(resolve)) } });
    const first = h.api.openAs({ id: 'p1', name: 'Name the reference was drawn with' }, { openOnly: true });
    h.api.close();
    held.shift()({ projects: [{ ...h.project, name: 'Late' }] });
    await first;
    assert.equal(h.built.length, 0, 'a close supersedes the read');
    const second = h.api.openAs({ id: 'p1', name: 'Name the reference was drawn with' }, { openOnly: true });
    await flush();
    held.shift()({ projects: [{ ...h.project, name: 'The name it has now' }] });
    await second;
    assert.equal(h.context.projectPanelTitle.textContent, 'The name it has now');
    assert.equal(h.built.length, 1);
});

// Closing the Project is one navigation; a place opened over a room that stays open under it is another.
for (const [leave, says, open] of [['close', 'that closes the Project', null], ['supersedeLandings', 'that leaves the Project open', 'p1']]) {
    test(`a navigation ${says} drops the question's reveal and the lookup still on their way`, async () => {
        const h = navigationHarness({ pendingWork: false }), held = [];
        Object.assign(h.context, { apiClient: { projectById: () => new Promise((resolve) => held.push(resolve)) } });
        const revealed = h.api.open({ openOnly: true, taskId: 't1', quizId: 'q1' });
        await flush();
        h.api[leave]();
        assert.equal(h.context.navState.activeProjectId, open);
        h.held[0](true);
        await revealed;
        assert.deepEqual(h.acked, [], 'the reveal it dropped decides no read');
        const door = h.api.openAs({ id: 'p2', name: 'Another' }, { openOnly: true });
        h.api[leave]();
        held[0]({ projects: [{ ...h.project, id: 'p2', chat_id: 10 }] });
        await door;
        assert.deepEqual([h.built.length, h.context.navState.activeProjectId], [1, open], 'the room it looked up does not open');
    });
}

// A reveal's claim and whether a later navigation superseded it, as app.js's two top-level lines stand.
const claims = source.match(/^revealQuotedSource\.(claim|current) = .*$/gm);
assert.equal(claims?.length, 2, 'app.js gives a reveal its claim and says whether it is current');

// The last press decides: a link or quote pressed in the room still on screen
// while a door awaits its room's registry row begins its own navigation at the press (chat_reply.js `jump`, app.js
// `navigate.claim(true)`), so the door opens nothing and says nothing; a door pressed after a press supersedes it in turn.
test('a press while a door awaits its room supersedes the door, and a door pressed after a press supersedes the press', async () => {
    const h = navigationHarness({ pendingWork: false });
    const held = [], toasts = [];
    Object.assign(h.context, { apiClient: { projectById: () => new Promise((resolve) => held.push(resolve)) },
        showToast: (text) => toasts.push(text) });
    vm.runInContext(`${lift('revealQuotedSource')}${claims.join('\n')}`, h.context);
    const { claim, current } = h.context.revealQuotedSource;
    const door = h.api.openAs({ id: 'p1', name: 'P' }, { openOnly: true });
    const press = claim(true);  // a row link pressed in the room still on screen
    held.shift()({ projects: [h.project] });
    assert.equal(await door, undefined);
    assert.deepEqual([h.built.length, h.context.navState.activeProjectId, toasts, current(press)], [0, null, [], true]);
    const again = h.api.openAs({ id: 'p1', name: 'P' }, { openOnly: true });
    assert.equal(current(press), false, 'the link\'s read lands nowhere now (chat_reply.js `reveal`)');
    held.shift()({ projects: [h.project] });
    await again;
    assert.equal(h.built.length, 1, 'the door, now the last press, opens its room');
});

// Leaving a Project for Main is a return to Main (app.js `enterMain`, chat.js `resume`, which keeps a place left in
// older history; this Main was left following its newest message). Covered (a phone, a finger's docked column) Main
// comes back from away; docked beside the room it stayed live. Either way what came meanwhile is offered its read and
// lands (owner 06.11).
for (const [stack, covers, layout] of [[true, true, 'stack'], [false, true, 'docked under a finger'], [false, false, 'docked']]) {
    test(`leaving a Project for Main is a return to Main (${layout})`, async () => {
        const h = navigationHarness({ pendingWork: false, stack, covers });
        const main = { page: { hidden: false, dataset: {} }, returns: 0, arrivals: [],
            resume(arrive) { this.returns += 1; this.arrivals.push(arrive === true); },
            ws: { paused: false, pause() { this.paused = true; }, resume() { this.paused = false; } } };
        Object.assign(h.context, { mainChat: main });
        h.context.state.activePage = 'chat';
        h.context.mainUnread = 2;  // Main's news came while the Project was open
        await h.api.open();
        assert.equal(main.ws.paused, covers, covers ? 'covered, Main is away' : 'beside the room, Main stays live');
        h.api.close();
        assert.equal(main.returns, 1, 'the panel closed over Main: Main returns (chat.js `resume`)');
        assert.deepEqual(main.arrivals, [true], 'unread: it lands on what came, wherever later rows put it (DESIGN "Unread")');
        assert.equal(main.ws.paused, false);
        assert.equal(h.context.mainReads, 1, 'and what came while the Project was open is offered its read (owner 06.11)');
        h.api.close();
        assert.equal(main.returns, 1, 'closing with no Project open moves nothing');
        assert.equal(h.context.mainReads, 1);
        h.context.mainUnread = 0;
        await h.api.open();
        h.api.close();
        assert.deepEqual(main.arrivals, [true, false], 'a read Main opens at the bottom');
        h.context.state.activePage = 'settings';
        h.context.placeWindow.asSheet = () => true;
        await h.api.open();
        assert.equal(main.ws.paused, true, 'under a sheet Main is away in either layout');
        h.api.close();
        assert.equal(main.returns, 2, 'under a sheet Main returns when it closes, not before');
    });
}

for (const pendingWork of [true, false]) {
    test(`an ordinary reopen of a kept room ${pendingWork ? 'with' : 'without'} pending work decides its own read while an old question reveal is held`, async () => {
        const h = navigationHarness({ pendingWork });
        const revealed = h.api.open({ openOnly: true, taskId: 't1', quizId: 'q1' });
        await flush();
        assert.equal(h.held.length, 1, 'the question detail read is held');
        assert.deepEqual(h.acked, [], 'landing on the question is not reading');
        assert.equal(h.built[0].latestShown, 0, 'a question opened from Main lands on the question');
        h.api.close();
        await h.api.open();
        const [first, reopened] = [h.built[0], h.built.at(-1)];
        assert.equal(reopened.latestShown, 1, 'an ordinary reopen is a return (left following: the newest message)');
        assert.equal(reopened, first, 'the kept room is reused');
        assert.equal(first.destroyed, false);
        assert.deepEqual(h.acked, [['p1', 5]], 'the reader at the newest message has read, the reveal still held');
        const refreshes = first.refreshes;
        h.held[0](true);
        await revealed;
        await flush();
        assert.deepEqual(h.acked, [['p1', 5]], 'the retired reveal decides nothing when it ends');
        assert.equal(first.refreshes, refreshes, 'nor reads for an instance its navigation left');
        assert.equal(h.context.projectReveals.size, 0);
        assert.equal(reopened.draft, 'Yes, after the tag', 'the reopened room keeps its draft');
    });
}

test('only an unread room opened from its row lands on what arrived last', async () => {
    const h = navigationHarness({ pendingWork: true });
    await h.api.open();
    const room = h.built[0];
    assert.deepEqual(room.arrivals, [true], 'unread: the opening lands on its newest arrival (owner decision 2026-10-11)');
    h.api.close();
    h.context.state.projectSeenRevision.p1 = 5;
    await h.api.open();
    assert.deepEqual(room.arrivals, [true, false], 'a read room reopens at its newest message, as before');
    h.api.close();
    h.context.state.projectSeenRevision.p1 = 4;
    const revealed = h.api.open({ openOnly: true, taskId: 't1', quizId: 'q1' });
    await flush();
    assert.deepEqual(room.arrivals, [true, false], 'a question opened from Main lands on the question');
    h.held[0](true);
    await revealed;
});

test('a return follows the place the room was left at; a notification outranks it and lands on what arrived', async () => {
    const h = navigationHarness({ pendingWork: false });
    await h.api.open();
    const room = h.built[0];
    room.showLatest = (options) => { room.latest = options; };
    h.api.close();
    await h.context.openProjectPanel(h.context.lastProjectRows[0], { openOnly: true, latest: true });
    assert.equal(room.arrivals.length, 1, 'no return decides the place');
    assert.equal(room.latest?.arrive, true, 'unread: the notification lands on what arrived last');
});

for (const unread of [false, true]) test(`a notification to an already open room lands latest (${unread ? 'unread' : 'read'})`, { timeout: 1000 }, async () => {
    const h = navigationHarness({ pendingWork: false });
    await h.api.open();
    const room = h.built[0], latest = [], reads = room.refreshes;
    h.context.state.projectSeenRevision.p1 = unread ? 4 : 5;
    room.showLatest = ({ arrive }) => { latest.push(arrive); };
    h.context.projectReveals.set('p1', {});
    h.context.projectPaintRequests.set('p1', { revision: 5, paintOnly: true, promise: new Promise(() => {}) });
    await h.api.open({ openOnly: true, latest: true });
    assert.deepEqual(latest, [unread], 'the notification is a new latest intent even in the current room');
    assert.equal(h.context.navState.activeProjectId, 'p1');
    assert.equal(h.built.length, 1, 'the retained instance is reused');
    assert.equal(room.arrivals.length, 1, 'a notification does not resume the older saved passage');
    assert.equal(h.context.projectReveals.has('p1'), false, 'an older reveal no longer owns the read decision');
    assert.equal(room.refreshes, reads + Number(unread), 'a read room needs no new receipt read');
});

test('a notification to the room on screen keeps the newer revision its own lookup read', { timeout: 1000 }, async () => {
    const h = navigationHarness({ pendingWork: false });
    await h.api.open();
    const room = h.built[0], latest = [], reads = room.refreshes;
    h.context.state.projectSeenRevision.p1 = 5;  // the sidebar row and the seen cursor still say 5
    room.showLatest = ({ arrive }) => { latest.push(arrive); };
    await h.api.openAs({ ...h.project, visible_revision: 6 }, { openOnly: true, latest: true });
    assert.deepEqual(latest, [true], 'what arrived at revision 6 is unread: the notification lands on it');
    assert.equal(room.refreshes, reads + 1, 'and revision 6 is read');
    assert.deepEqual(h.acked.at(-1), ['p1', 6]);
});

test('a question reveal still in progress keeps withholding the read of its own showing', async () => {
    const h = navigationHarness({ pendingWork: false });
    const revealed = h.api.open({ openOnly: true, taskId: 't1', quizId: 'q1' });
    await flush();
    const inst = h.built[0];
    await h.context.acknowledgeProjectAfterPaint(h.project, inst);
    assert.deepEqual(h.acked, [], 'an arrival or a poll during the reveal paints but decides nothing');
    h.held[0](true);
    await revealed;
    assert.deepEqual(h.acked, [['p1', 5]], 'the reveal decides once it ends');
});

// A Project room that leaves the screen keeps its content for its exit (owner 20.10, 4A; the desktop panel no longer
// fades out empty): it is retired, not destroyed, until the exit has run; its reads stop at once.
test('a closed room is retired for its exit, reopened as the same room, and a late read of it acknowledges nothing', async () => {
    const h = navigationHarness({ pendingWork: false, exitAtOnce: false });
    h.context.state.activePage = 'chat';
    await h.api.open();
    const room = h.built[0];
    const reads = room.refreshes;
    h.api.close();
    assert.deepEqual([room.destroyed, room.leaving, room.page.inert, 'leaving' in room.page.dataset], [false, true, true, true],
        'the room stays whole and inert while it leaves, its reads stopped');
    assert.equal(h.context.projectInstances.has('p1'), false, 'it is no longer a live instance');
    await h.api.open();
    assert.equal(h.built.length, 1, 'reopened during its exit, it is the same room');
    assert.deepEqual([room.leaving, room.page.inert, 'leaving' in room.page.dataset], [false, false, false]);
    assert.ok(room.refreshes >= reads, 'and it reads its history as any reopen does');
    // Closed again and put away when the exit has run: kept away, the same room for the next return.
    h.api.close();
    h.context.rooms.settle('p1', room);
    assert.deepEqual([room.destroyed, room.page.hidden, room.away], [false, true, true]);
    assert.equal(h.context.rooms.retiring.size, 0);
    await h.api.open();
    assert.equal(h.built.length, 1, 'the return shows the room kept away');
    h.context.rooms.settle('p1', room);
    assert.equal(room.destroyed, false, 'a late settle of an exit already ended changes nothing');
});

test('the acknowledgement owner refuses a paint from a room that is no longer the live one', async () => {
    const h = harness({ refreshHistory: async ({ revision }) => {
        h.context.projectInstances.set('p1', { page: { hidden: false, isConnected: true } });  // replaced meanwhile
        return { painted: true, read: true, revision };
    } });
    await h.open();
    assert.deepEqual(h.acked, [], 'a retired room\'s late read never acknowledges its replacement\'s revision');
});

// A Main completion copy's door (DESIGN "Project completion mirror"): app.js `landOnAnswer` against a stubbed room. The
// answer's own saved row lands; a row the room cannot show, or a copy that names none, lands on the work it ended and
// says so once; a later navigation drops the rest, toasts included.
const ROW = 'row:7@2025-01-02T03:04:05+00:00#0123456789ab';
const LAUNCH = { id: 'launch', name: 'Launch', chat_id: 7 };
function doorRoom(answers) {
    const calls = [], toasts = [], options = [], hosts = [], page = { room: 'launch' };
    const inst = {
        page,
        // `current`: a claim of the caller's inside the room, none here; `how.continues`: the navigation's claim.
        async revealSource(address, current, prepared, how) {
            calls.push(['reveal', address]);
            options.push([current, prepared, how]);
            const answer = answers[address];
            return typeof answer === 'function' ? answer(how.continues) : answer;
        },
        resume: () => calls.push('resume'),
    };
    const context = vm.createContext({
        projectNavigationGeneration: 1, projectReveals: new Map(),
        cancelProjectPaint: () => calls.push('cancel paint'),
        showToast: (text, _tone, how) => { toasts.push(text); hosts.push(how?.host); },
        fmt: (key, params) => key.replace(/\{(\w+)\}/g, (_all, name) => params[name]),
        projectUnread: () => 0,
        acknowledgeProjectAfterPaint: async () => calls.push('ack'),
    });
    vm.runInContext(`${lift('landOnAnswer')}\nglobalThis.land = landOnAnswer;`, context);
    const claim = { navigation: 1, layer: null };  // its door's (app.js openProjectPanel)
    const land = (answer) => context.land(LAUNCH, inst, answer, 1, claim, {});
    return { context, calls, toasts, options, hosts, page, land, claim };
}

test('a reveal that follows a moved row on continues the door\'s jump; what is said stands in that room', async () => {
    const r = doorRoom({ [ROW]: { state: 'absent' }, 'task:t1': { state: 'found' } });
    await r.land({ address: ROW, task_id: 't1', shown: true });
    assert.deepEqual(r.options.map(([current, prepared, how]) => [current, prepared, how?.continues === r.claim]),
        [[undefined, null, true], [undefined, null, true]], 'the navigation rides its claim alone: one Back returns where it was pressed');
    assert.deepEqual(r.hosts, [r.page], 'above the room\'s composer, clear of where the landing stands');
});

test('the answer\'s own row lands like an exact quote, with no read of its work and nothing said', async () => {
    const { calls, toasts, land } = doorRoom({ [ROW]: { state: 'found' } });
    assert.deepEqual(await land({ address: ROW, task_id: 't1', shown: true }), { state: 'found' });
    assert.deepEqual(calls, ['cancel paint', ['reveal', ROW]]);
    assert.deepEqual(toasts, []);
});

test('a row the room cannot show, or none named, lands on the work and says which, where the copy shows the answer', async () => {
    const work = { state: 'found' };
    let r = doorRoom({ [ROW]: { state: 'absent' }, 'task:t1': work });
    assert.equal(await r.land({ address: ROW, task_id: 't1', shown: true }), work);
    assert.deepEqual(r.calls, ['cancel paint', ['reveal', ROW], ['reveal', 'task:t1']]);
    assert.deepEqual(r.toasts, ['Could not show this answer in “Launch”. Showing its work.']);

    r = doorRoom({ 'task:t1': work });
    assert.equal(await r.land({ address: '', task_id: 't1', shown: true }), work);
    assert.deepEqual(r.toasts, ['This answer’s exact place in “Launch” is not known. Showing its work.']);

    // Neither lands: said once, and the room opens as it would.
    r = doorRoom({ [ROW]: { state: 'unknown' }, 'task:t1': { state: 'absent' } });
    assert.deepEqual(await r.land({ address: ROW, task_id: 't1', shown: true }), { state: 'absent' });
    assert.deepEqual(r.calls, ['cancel paint', ['reveal', ROW], ['reveal', 'task:t1'], 'resume', 'ack']);
    assert.deepEqual(r.toasts, ['Could not show this answer in “Launch”.']);
});

// A System copy that does not show the answer (an ended work's notice) names only its work. Landed, nothing is said;
// a work the room cannot show (in a room the host does not name, absent, unread, its page drawn without its card) is
// said once in that room, which then opens as it would, or stays on the page drawn.
test('a door that names only its work is quiet when it lands and says once that the work could not be shown', async () => {
    const work = { state: 'found' };
    let r = doorRoom({ 'task:t1': work });
    assert.equal(await r.land({ address: '', task_id: 't1', shown: false }), work);
    assert.deepEqual([r.calls, r.toasts], [['cancel paint', ['reveal', 'task:t1']], []]);
    for (const missed of [{ state: 'moved', task_id: 't1' }, { state: 'absent' }, { state: 'unknown' }, { state: 'unavailable', left: true }]) {
        r = doorRoom({ 'task:t1': missed });
        assert.equal(await r.land({ address: '', task_id: 't1', shown: false }), missed);
        assert.deepEqual([r.toasts, r.hosts], [['Could not show this work in “Launch”.'], [r.page]], missed.state);
        assert.deepEqual(r.calls.slice(2), missed.left ? [] : ['resume', 'ack'], missed.state);
    }
});

test('a later navigation drops the rest of the landing: no work read, no toast, no plain landing', async () => {
    let r;
    // The room's reveal drops its landing once another navigation superseded the door's claim (chat_reply.js `reveal`
    // asks app.js `navigate.current`): a press in the sidebar while it reads is one.
    r = doorRoom({ [ROW]: (claim) => {
        assert.equal(claim.navigation, r.context.projectNavigationGeneration, 'current while the door\'s navigation is');
        r.context.projectNavigationGeneration += 1;
        return null;
    } });
    assert.equal(await r.land({ address: ROW, task_id: 't1', shown: true }), null);
    assert.deepEqual([r.calls, r.toasts], [['cancel paint', ['reveal', ROW]], []]);
    // A row that moved is followed into its room by a navigation that takes the door's claim over: still its own there.
    r = doorRoom({ [ROW]: (claim) => {
        claim.navigation = r.context.projectNavigationGeneration += 1;
        return { state: 'found' };
    } });
    assert.deepEqual(await r.land({ address: ROW, task_id: 't1', shown: true }), { state: 'found' });
    assert.deepEqual([r.calls, r.toasts], [['cancel paint', ['reveal', ROW]], []]);
    // Superseded after its answer: the miss is not told and the work is not read.
    r = doorRoom({ [ROW]: () => { r.context.projectNavigationGeneration += 1; return { state: 'absent' }; } });
    assert.deepEqual(await r.land({ address: ROW, task_id: 't1', shown: true }), { state: 'absent' });
    assert.deepEqual([r.calls, r.toasts], [['cancel paint', ['reveal', ROW]], []]);
    assert.equal(r.context.projectReveals.size, 0, 'its reveal claim is released');
});

// What app.js hands a room's reveal is its navigation's claim, never a claim on the room's reading (chat_reply.js
// `reveal`, the real one here over a held read): superseded by a later navigation while the room reads, a landing lands
// nowhere and says nothing, and a reader who was following the newest message goes on following it.
for (const [what, begin] of [
    ['a door', (app, room) => app.landOnAnswer(LAUNCH, room, { address: ROW, task_id: 't1', shown: true }, 1, { navigation: 1, layer: null }, {})],
    ['a jump landing in its new room', (app, room) => app.landInProject(LAUNCH, room, { sourceReveal: { address: ROW, page: {}, locate: null }, navigation: 1 })],
    ['a jump landing in Main', (app, room) => {
        app.mainChat = { drawsSource: () => false, revealSource: room.revealSource };
        return app.revealQuotedSource(ROW, 1, () => true);
    }],
]) {
    test(`${what} superseded while its room reads leaves a following reader the live edge`, async (t) => {
        const env = installDomDouble();
        t.after(() => env.restore());
        const feed = env.el('div'), input = env.el('textarea'), said = [];
        env.doc.body.append(feed, input);
        const app = vm.createContext({ projectNavigationGeneration: 1, projectReveals: new Map(), cancelProjectPaint() {},
            showToast: (text) => said.push(text), fmt: (key) => key, projectUnread: () => 0, acknowledgeProjectAfterPaint: async () => {},
            pageNavigation: { capture: () => ({}) }, showPage: async () => true,
            apiClient: { chatHistory: async () => ({ anchor: { state: 'found', row_address: ROW, chat_id: 1 } }) } });
        vm.runInContext(`${['landOnAnswer', 'landInProject', 'revealQuotedSource'].map(lift).join('\n')}${claims.join('\n')}
            Object.assign(globalThis, { landOnAnswer, landInProject, revealQuotedSource });`, app);
        const position = { cancel() {}, scroll() { this.scrolls += 1; }, remember() {}, stick: true, scrolls: 0 };
        let release = null;
        const replies = createChatReplies({ feed, input, reading: () => position, navigate: app.revealQuotedSource,
            history: () => ({ exact: () => null, reference: () => new Promise((resolve) => { release = resolve; }) }) });
        t.after(() => replies.destroy());
        const landing = begin(app, { page: {}, revealSource: replies.reveal });
        await flush();
        assert.equal(position.stick, false, 'the landing holds the view while its row is read');
        app.projectNavigationGeneration += 1;  // another navigation: a quote pressed beside the room, a door that opened nothing
        release({ state: 'absent' });
        assert.equal(await landing, null, 'its landing is dropped');
        assert.deepEqual([position.stick, position.scrolls, said, env.doc.body.querySelectorAll('.toast').length], [true, 0, [], 0]);
    });
}
