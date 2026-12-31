import assert from 'node:assert/strict';
import test from 'node:test';
import { UPDATE_TOAST_SEEN_KEY, updatesPageShows } from '../modules/update_announcement.js';
import { announceableTarget, announcementUnread, arrivalReading, assistedUpdatePhase, bindUpdateRefreshEvents, checkFailureReason, checkOutcome, dismissUpdateAttempt, initUpdateStatus, RECOVERY_RETRY, shareLocalRestart, unfinishedRecovery, UP_TO_DATE_MS, updateAttemptView, updatePillWord, updateReadTicket } from '../modules/update_status.js';
import { appendHtml, installDomDouble } from './dom_double.js';
import { fluentIcon } from '../modules/page_icons.js';
import { renderNavRail, renderNavRows } from '../modules/pages.js';
import { showToast } from '../modules/toast.js';

// The capsule's look (update_status.js PILL_GLYPHS; owner 22.11: no crimson): the neutral capsule with the arrow up for
// an update on offer, the warning for its local caveat and a concluded outcome, the sync arrows for a stage, the
// restart arrow for a needed restart and the bell for a resolution that stopped unconcluded, its words its name.
const pillGlyph = (pill) => pill.querySelector('.update-pill-glyph')?.innerHTML || '';
const OFFER_GLYPH = fluentIcon('arrow-up', 16, 'regular');
const CAVEAT_GLYPH = fluentIcon('warning', 16, 'filled');
const STAGE_GLYPH = fluentIcon('arrow-sync', 16, 'filled');
const RESTART_GLYPH = fluentIcon('arrow-clockwise', 16, 'regular');
const UNRESOLVED_GLYPH = fluentIcon('alert', 16, 'filled');
import { lastObservedAttempt, restartStatusCanSettle, updateVerdict } from '../modules/updates.js';
import { afterChannelSave, heldStatusOutranks, UPDATE_QUEUE_WAIT } from '../modules/update_status.js';
import { checkFailure } from '../modules/update_letter_view.js';
import { apiClient } from '../modules/api_client.js';

const VERSION = 'v7.11.1-alpha.0';

// The sidebar in the document order the page gives it (web/index.html, app.js, pages.js mountNavRail; owner 24.11,
// «Рельс снаружи», 25.11): the rail leads, the drawer's × first, then its sections and at its foot the system rows;
// Main's pinned head and the Projects follow it, and the version row is the column's own one-line foot after the
// Projects list. The rows are the registry's own markup: Main comes after the rail's Settings in document order.
function mountSidebar(env) {
    const sidebar = env.el('nav', { attrs: { id: 'primary-sidebar' } });
    env.doc.body.append(sidebar);
    appendHtml(sidebar, '<div class="nav-rail"><button id="nav-drawer-close" class="shell-icon-control nav-drawer-close" '
        + `type="button" aria-label="Close navigation"></button>${renderNavRail()}</div>`
        + `<div class="sidebar-head">${renderNavRows('head')}</div>`
        + '<section id="nav-projects" class="nav-section nav-projects"><div id="nav-projects-list" class="nav-projects-list"></div></section>'
        + '<div class="sidebar-foot-meta"><span id="nav-version"></span></div>');
    env.doc.getElementById('nav-version').textContent = VERSION;
    const row = sidebar.querySelector('.sidebar-foot-meta');
    const settings = sidebar.querySelector('.nav-rail [data-nav-page="settings"]');
    const main = sidebar.querySelector('.sidebar-head [data-nav-page="chat"]');
    // The world the four fallbacks used to read: the last destination in document order is Main's row, not Settings.
    assert.equal([...sidebar.querySelectorAll('[data-nav-page]')].pop(), main);
    assert.equal(row.previousElementSibling.id, 'nav-projects', 'the version row stands after the Projects list, the rail its sibling above');
    return { sidebar, row, settings, main };
}

const observed = (stage, extra = {}) => ({
    managed: true,
    update_progress: { operation_id: 'operation-a', generation: 'server-a', stage, active: true, ...extra },
});

test('only a completed update with a known base offers its local Restore target', () => {
    for (const outcome of ['applied', 'not_applied', 'rolled_back', 'failed', 'unknown']) {
        const view = updateAttemptView({ operation_id: 'a', outcome, active: false, base_sha: 'a'.repeat(40) });
        assert.equal(view.restoreTarget, outcome === 'applied' ? 'a'.repeat(40) : '');
    }
    assert.equal(updateAttemptView({ operation_id: 'a', outcome: 'applied', active: false }).restoreTarget, '');
    assert.equal(updateAttemptView({ operation_id: 'a', active: true, base_sha: 'a'.repeat(40) }).restoreTarget, undefined);
});

test('server stages refine the pending apply and survive reopening before a transaction exists', () => {
    for (const phase of ['updating', '', 'loading']) {
        const verdict = updateVerdict(observed('stopping_workers'), phase);
        assert.equal(verdict.headline, 'Stopping worker processes…');
        assert.equal(verdict.state, 'updating');
        assert.equal(verdict.action.disabled, true);
    }
    assert.equal(updateVerdict(observed('checking'), 'updating').headline, 'Checking the update and dependencies…');
});

test('durable recovery outranks an earlier running observation', () => {
    for (const recovery of ['corrupt', 'gate_blocked', 'marker_cleanup_retry']) {
        const data = { ...observed('stopping_workers'), update_tx: { active: true, phase: recovery } };
        const verdict = updateVerdict(data, 'updating');
        assert.equal(verdict.tone, 'error');
        assert.notEqual(verdict.headline, 'Stopping worker processes…');
    }
});

test('terminal failure without a transaction remains actionable after reopen', () => {
    const failure = observed('stopping_services', { active: false, result: 'failed', error: 'service remains alive', restart_required: true });
    assert.equal(updateVerdict(failure).state, 'restart_needed');
    assert.equal(updateVerdict(failure).action.id, 'restart');
    assert.match(updateVerdict(failure).hint, /service remains alive/);
    const retry = observed('preparing', { active: false, result: 'failed', error: 'target moved' });
    assert.equal(updateVerdict(retry).action.id, 'check');
});

test('current restart outcomes and surviving transactions outrank an old failed observation', () => {
    const old = observed('preparing', { active: false, result: 'failed', error: 'old refusal' });
    for (const phase of ['restart_needed', 'restart_required']) {
        assert.equal(updateVerdict(old, phase).state, phase);
    }
    const stashing = { ...old, update_tx: { active: true, phase: 'stashing_local_work' } };
    assert.equal(updateVerdict(stashing).state, 'resolving');
    assert.match(updateVerdict(stashing).hint, /stashing_local_work/);
});

test('retained failure does not replace a new request that is still pending', () => {
    const old = observed('preparing', { active: false, result: 'failed', error: 'old refusal' });
    for (const phase of ['checking', 'preflighting', 'updating']) {
        const verdict = updateVerdict(old, phase);
        assert.equal(verdict.state, phase);
        assert.equal(verdict.action.disabled, true);
    }
});

test('reconnect preserves a preflight or apply whose request is still pending', () => {
    for (const phase of ['preflighting', 'updating']) {
        const listeners = new Map(), reads = [];
        const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
        const binding = bindUpdateRefreshEvents({ ws, getPhase: () => phase,
            loadStatus: (value) => reads.push(value), reconcileRestart: () => assert.fail('not restarting') });
        listeners.get('open')({ previouslyConnected: true });
        assert.deepEqual(reads, [{ fetchRemote: false, preservePhase: true }]);
        binding.dispose();
    }
});

test('assisted handoff and fresh generation use existing durable state', () => {
    const data = { ...observed('applying', { active: false, result: 'assisted_started' }),
        update_tx: { active: true, phase: 'assisted_resolution', task_id: 'resolver-a' } };
    assert.match(updateVerdict(data).hint, /resolver-a/);
    assert.match(updateVerdict({ managed: true, update_tx: { active: true, phase: 'pending_boot_smoke',
        pre_restart_smoke: 'passed' } }).headline, /waiting for a restart/);
    assert.notEqual(updateVerdict({ managed: true, update_progress: {} }).state, 'updating');
});

test('progress invalidation refreshes an apply but cannot certify boot completion', () => {
    const listeners = new Map();
    const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
    let phase = 'updating';
    const reads = [], restart = [];
    const binding = bindUpdateRefreshEvents({ ws, getPhase: () => phase,
        loadStatus: (value) => reads.push(value), reconcileRestart: () => restart.push(binding.restartEvidence(updateReadTicket())) });
    listeners.get('update_progress_changed')();
    assert.deepEqual(reads, [{ fetchRemote: false, preservePhase: true }]);
    phase = 'restarting';
    binding.beginRestarting();
    listeners.get('update_progress_changed')();
    assert.equal(restart.length, 0);
    listeners.get('open')({ previouslyConnected: true });
    listeners.get('update_progress_changed')();
    assert.deepEqual(restart, [{ afterBootNotice: false }, { afterBootNotice: false }]);
    binding.dispose();
    assert.equal(listeners.size, 0);
});

test('the requested description task ends through its own task_done, which alone reads the status again', () => {
    const listeners = new Map();
    const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
    let phase = '';
    let requested = ['d3adb33f', 'receipt-task'];
    const reads = [];
    const binding = bindUpdateRefreshEvents({ ws, getPhase: () => phase, loadStatus: (value) => reads.push(value),
        reconcileRestart: () => {}, getRequestTaskIds: () => requested });
    const log = listeners.get('log');
    log({ data: { type: 'task_done', task_id: 'other-task' } });
    log({ data: { type: 'task_heartbeat', task_id: 'd3adb33f' } });
    log({ data: { type: 'task_done', task_id: 'd3adb33f', _historical: true } });
    assert.deepEqual(reads, [], 'another task, another event or a replayed frame is not this request ending');
    log({ data: { type: 'task_done', task_id: 'd3adb33f' } });
    assert.deepEqual(reads, [{ fetchRemote: false, preservePhase: true }]);
    // A host retry ends under its own id with the request as its root; a child of the request does not end it.
    log({ data: { type: 'task_done', task_id: 'd3adb33f-retry', root_task_id: 'd3adb33f', parent_task_id: 'd3adb33f' } });
    assert.equal(reads.length, 1);
    log({ data: { type: 'task_done', task_id: 'd3adb33f-retry', root_task_id: 'd3adb33f' } });
    assert.equal(reads.length, 2);
    reads.pop();
    log({ data: { type: 'task_done', task_id: 'receipt-task' } });
    assert.equal(reads.length, 2, 'a receipt can name another task than the last status');
    requested = [];
    log({ data: { type: 'task_done', task_id: 'd3adb33f' } });
    phase = 'restarting';
    requested = ['d3adb33f'];
    log({ data: { type: 'task_done', task_id: 'd3adb33f' } });
    assert.equal(reads.length, 2, 'no request, or a restart in progress, reads nothing');
    binding.dispose();
    assert.equal(listeners.size, 0);
});

test('Continue admitted in another client refreshes both panels and follows its terminal', () => {
    const clients = [0, 1].map(() => {
        const listeners = new Map(), reads = [];
        const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
        let current = 'original';
        const binding = bindUpdateRefreshEvents({ ws, getPhase: () => '', reconcileRestart() {},
            getRequestTaskIds: () => [current],
            loadStatus: (options) => { reads.push(options); current = 'successor'; } });
        return { listeners, reads, binding };
    });
    // The host's existing log frame reaches both sockets. No document-local event is sent.
    for (const client of clients) {
        client.listeners.get('log')({ data: { type: 'owner_continue_admitted', predecessor_task_id: 'other' } });
        assert.equal(client.reads.length, 0);
        client.listeners.get('log')({ data: { type: 'owner_continue_admitted', task_id: 'successor', predecessor_task_id: 'original' } });
        assert.equal(client.reads.length, 1);
        client.listeners.get('log')({ data: { type: 'task_done', task_id: 'successor' } });
        assert.equal(client.reads.length, 2);
        client.binding.dispose();
        assert.equal(client.listeners.size, 0);
    }
});

const refusal = {
    operation_id: 'attempt-a', generation: 'server-a', current_generation: true, stage: 'draining_writers',
    active: false, result: 'failed', outcome: 'not_applied', outcome_at: '2026-10-21T00:20:00Z',
    error: 'Could not prove every repository writer stopped.', reason: 'update_writer_fence_blocked',
    blockers: ['active:Main conversation'], work_stop: 'none', concluded_by: 'executor', restart_required: false,
    base_sha: 'f'.repeat(40), target_sha: 'b'.repeat(40),
};
const settle = async () => {
    for (let i = 0; i < 5; i += 1) await new Promise((resolve) => setImmediate(resolve));
};

test('a refusal before any teardown is not applied, stopped nobody, and names its blocker', () => {
    const view = updateAttemptView(refusal);
    assert.deepEqual([view.terminal, view.pill, view.tone, view.headline],
        [true, 'Update not applied', 'error', 'No update was applied.']);
    assert.equal(view.text, 'Work was still finishing: Main conversation. This attempt stopped no running work. Try again when it finishes.');
    assert.deepEqual(view.details.find((row) => row.label === 'Reason'), { label: 'Reason', value: 'update_writer_fence_blocked' });
    assert.equal(view.details.some((row) => row.label === 'Saved local work'), false, 'no ref is ever manufactured');
});

test('after teardown or a restart the attempt never claims it stopped nobody', () => {
    for (const work_stop of ['invoked', '']) {
        assert.doesNotMatch(updateAttemptView({ ...refusal, blockers: ['service:mcp'], work_stop }).text, /stopped no running work/);
    }
    assert.match(updateAttemptView({ ...refusal, reason: 'update_rescue_incomplete', blockers: [], work_stop: 'invoked' }).text,
        /may have been interrupted/);
});

test('a refused stop is told once: its own sentence says what became of the work and whether to restart', () => {
    const error = 'Nothing was applied. Work is held. Restart Ouroboros to continue; the blockers name what did not settle.';
    const refused = { ...refusal, error, blockers: ['custody_service:4242 (service:web): did not end'],
        work_stop: 'invoked', restart_required: true };
    const view = updateAttemptView(refused);
    assert.equal(view.text, error);
    assert.deepEqual(view.details.find((row) => row.label === 'Blocked by'),
        { label: 'Blocked by', value: 'custody_service:4242 (service:web): did not end', authored: true });
    // Without that sentence the general words are all the person has.
    assert.equal(updateAttemptView({ ...refused, error: '' }).text,
        'Running work may have been interrupted. Ouroboros needs a restart before updates can continue.');
});

test('only the restarted server concludes success; reconnect, version and SHA are not evidence', () => {
    const awaiting = { ...refusal, outcome: '', result: 'restart_requested', stage: 'restart_requested',
        current_generation: false, work_stop: '', blockers: [] };
    const view = updateAttemptView(awaiting);
    assert.deepEqual([view.terminal, view.pill], [false, 'Confirming update…']);
    assert.doesNotMatch(view.headline, /completed|applied/i);
    const unknown = updateAttemptView({ ...awaiting, outcome: 'unknown', reason: 'no_completion_record' });
    assert.deepEqual([unknown.pill, unknown.tone, unknown.terminal], ['Update outcome unconfirmed', 'neutral', true]);
    assert.match(unknown.text, /running version alone does not establish the outcome/);
    const applied = updateAttemptView({ ...awaiting, outcome: 'applied', concluded_by: 'boot' });
    // Owner 1B: the confirmed success is a record (headline, facts, Restore target), never a capsule word.
    assert.deepEqual([applied.pill, applied.tone, applied.headline], ['', 'ok', 'Update completed.']);
    assert.equal(updateAttemptView({ ...awaiting, outcome: 'unknown', reason: 'startup_unconfirmed' }).text,
        'The restarted server did not confirm its startup checks.');
});

test('a rollback and a preserved Replace ref read as facts, not actions', () => {
    const rolled = updateAttemptView({ ...refusal, outcome: 'rolled_back', error: 'pre-restart smoke failed', blockers: [],
        work_stop: 'invoked' });
    assert.deepEqual([rolled.pill, rolled.headline], ['Previous version restored', 'The update failed; the previous version was restored.']);
    const kept = updateAttemptView({ ...refusal, outcome: 'applied', concluded_by: 'boot', blockers: [], work_stop: '',
        keep_branch: 'local-keep-20261021_032000-a1b2c3' });
    assert.match(kept.text, /kept on branch local-keep-20261021_032000-a1b2c3/);
    assert.equal(kept.details.find((row) => row.label === 'Saved local work').value, 'local-keep-20261021_032000-a1b2c3');
});

test('a failed save discloses retention uncertainty without changing the actual outcome or stage', () => {
    for (const active of [false, true]) {
        const progress = { ...refusal, active, retention_unconfirmed: true };
        const view = updateAttemptView(progress);
        const ordinary = updateAttemptView({ ...progress, retention_unconfirmed: false });
        assert.deepEqual([view.pill, view.headline, view.terminal], [ordinary.pill, ordinary.headline, ordinary.terminal]);
        assert.match(view.text, /could not be saved.*after restart/);
        assert.doesNotMatch(ordinary.text, /could not be saved/);
    }
});

test('a retained outcome never takes the primary action: Update stays an explicit retry', () => {
    const data = { managed: true, check_ok: true, available: true, safe_to_apply: true, latest_version: '7.1.0',
        update_tx: { active: false }, update_progress: refusal };
    const verdict = updateVerdict(data);
    assert.deepEqual([verdict.state, verdict.action.id, verdict.action.label], ['available', 'update', 'Update to 7.1.0']);
    assert.deepEqual([updateVerdict({ ...data, available: false }).state, updateVerdict({ ...data, available: false }).action.id],
        ['current', 'check']);
});

test('a restart need belongs to the server that had it', () => {
    const failure = { ...refusal, outcome: 'failed', restart_required: true, blockers: ['service:mcp'], work_stop: 'invoked' };
    assert.equal(updateVerdict({ managed: true, update_progress: failure }).state, 'restart_needed');
    assert.notEqual(updateVerdict({ managed: true, update_progress: { ...failure, current_generation: false } }).state,
        'restart_needed');
    assert.doesNotMatch(updateAttemptView({ ...failure, current_generation: false }).text, /needs a restart/);
});

// One indicator on the DOM double: its listeners, storage and a window whose events reach their listeners, in the
// sidebar as the page orders it (mountSidebar: the rail, then Main's head and the Projects, the version row as the
// column's own foot after them), so the version's own check, its answer and every focus landing are exercised by the
// same world the capsule is. Up to date lives the product's own UP_TO_DATE_MS: a test that reads that answer while it
// stands, or its end, first puts setTimeout on its own clock (t.mock.timers, once per test), so a loaded machine never
// ends the answer before the assertion and the test says when it ends. setImmediate stays real (settle(), the record
// store's double), and the toast tests keep real time.
// The arrival record's IndexedDB on a double over a Map: the record is kept there as its JSON (a test seeds and reads the
// shared record as a peer window would), each read a fresh parse. Transactions run whole and one at a time, in order,
// as the engine serializes readwrite transactions on one store; `held` queues them for the test to `step` (a peer's
// transaction still running), `abort` ends the next one before its read, `failCommit` aborts a transaction that wrote.
function recordStoreDouble(stored) {
    const idb = { held: false, queue: [], writes: 0, transactions: 0, failOpen: false, failCommit: false };
    let created = false;
    const schedule = (entry) => { if (idb.held) idb.queue.push(entry); else setImmediate(entry.run); };
    idb.step = async () => { idb.queue.shift()?.run(); await settle(); };
    idb.abort = async () => { idb.queue.shift()?.abort(); await settle(); };
    const db = {
        close() {},
        createObjectStore() {},
        transaction(_name, mode) {
            assert.equal(mode, 'readwrite', 'the record is only ever read inside the transaction that may write it');
            idb.transactions += 1;
            const tx = { onabort: null, oncomplete: null };
            let read = null, active = false;
            const puts = [];
            const store = {
                get(key) { read = { key, request: { onsuccess: null, result: undefined } }; return read.request; },
                put(value, key) { assert.ok(active, 'written only while its read\'s success event runs'); puts.push([key, value]); },
            };
            tx.objectStore = () => store;
            const abort = () => tx.onabort?.({ target: tx });
            schedule({ abort, run() {
                const raw = stored.get(read.key);
                try { read.request.result = raw === undefined ? undefined : JSON.parse(raw); } catch { read.request.result = raw; }
                active = true;
                try { read.request.onsuccess?.({ target: read.request }); } catch { active = false; return abort(); }
                active = false;
                if (idb.failCommit && puts.length) return abort();
                for (const [key, value] of puts) { stored.set(key, JSON.stringify(value)); idb.writes += 1; }
                tx.oncomplete?.({ target: tx });
            } });
            return tx;
        },
    };
    idb.factory = { open() {
        const request = { onupgradeneeded: null, onsuccess: null, onerror: null, result: undefined };
        setImmediate(() => {
            if (idb.failOpen) return void request.onerror?.({ target: request });
            request.result = db;
            if (!created) { created = true; request.onupgradeneeded?.({ target: request }); }
            request.onsuccess?.({ target: request });
        });
        return request;
    } };
    return idb;
}

async function withIndicator(run, { stored = new Map() } = {}) {
    const env = installDomDouble();
    const idb = recordStoreDouble(stored);
    const priorIdb = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
    const priorDispatch = globalThis.window.dispatchEvent;
    const priorStorage = globalThis.localStorage;
    // The page's own preferences (a dismissed attempt) share the Map under their own keys; the arrival record is never one.
    globalThis.localStorage = { getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, String(value)) };
    Object.defineProperty(globalThis, 'indexedDB', { configurable: true, writable: true, value: idb.factory });
    globalThis.window.dispatchEvent = (event) => globalThis.window.emit(event.type);
    let controller;
    // The test is handed this, not the raw controller: a test that disposes the row itself calls it, and the finally
    // then disposes nothing a second time.
    const dispose = () => { const owned = controller; controller = undefined; owned?.dispose(); };
    try {
        const { row, settings, main } = mountSidebar(env);
        const listeners = new Map();
        const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
        const opened = [];
        const world = { status: null, reads: 0, checks: [] };
        controller = initUpdateStatus({ ws, showPage: (page) => opened.push(page), openDashboardTab: (tab) => opened.push(tab),
            readStatus: async () => { world.reads += 1; if (!world.status) throw new Error('offline'); return structuredClone(world.status); },
            // Each press's check, answered when the test says so; the selection the press believed is recorded.
            checkNow: (selection) => new Promise((resolve, reject) => world.checks.push({ selection, resolve, reject })) });
        const show = async (status, event = 'update_progress_changed') => {
            world.status = status;
            listeners.get(event)();
            await settle();
        };
        const pill = () => env.doc.getElementById('update-pill');
        const close = () => env.doc.body.querySelector('.update-notice-close');
        const $ = (id) => env.doc.getElementById(id);
        const parts = () => ({ check: $('nav-version-check'), version: $('nav-version'), pill: pill(),
            note: row.querySelector('.nav-check-note'), said: $('nav-check-said') });
        await run({ env, row, settings, main, show, pill, close, opened, world, stored, idb, listeners, parts,
            dispose });
    } finally {
        dispose();
        globalThis.window.dispatchEvent = priorDispatch;
        if (priorIdb) Object.defineProperty(globalThis, 'indexedDB', priorIdb); else Reflect.deleteProperty(globalThis, 'indexedDB');
        globalThis.localStorage = priorStorage;
        env.restore();
    }
}

const applied = { ...refusal, operation_id: 'attempt-ok', outcome: 'applied', result: 'applied', concluded_by: 'boot',
    blockers: [], work_stop: '', reason: '' };

test('a confirmed success never wears the indicator, hides nothing, and never masks a newer version', async () => {
    await withIndicator(async ({ show, pill, close, stored }) => {
        await show({ managed: true, available: false, update_progress: { ...refusal, active: true, outcome: '', result: '',
            stage: 'checking', work_stop: 'invoked' } });
        assert.deepEqual([pill().hidden, pill().textContent, pill().title], [false, 'Updating…', 'Checking the update and dependencies…']);
        assert.equal(pill().dataset.words, undefined, 'no hidden test-only copy of the words');
        assert.equal(close().hidden, true, 'a stage has no close: it ends by itself');
        // The server concludes: nothing announces it. The record stays in Dashboard → Updates (updateAttemptView).
        await show({ managed: true, available: false, update_progress: applied });
        assert.equal(pill().hidden, true, 'no capsule, no toast, no timer: the success lives in the panel alone');
        assert.equal(pill().dataset.tone, undefined);
        assert.equal(stored.size, 0, 'nothing is stored: there is nothing to dismiss');
        assert.equal(updateAttemptView(applied).headline, 'Update completed.', 'the retained record is untouched');
        // An old success must not stand where a newer version is announced.
        await show({ managed: true, available: true, latest_version: '7.1.0', update_progress: applied });
        assert.deepEqual([pill().hidden, pill().textContent, pill().title, pill().dataset.tone], [false, 'Update', 'Update available', undefined]);
        assert.equal(close().hidden, true, 'availability is a current fact: it ends with the fact');
    });
});

test('a failed or unconfirmed outcome stays with its own close; closing hides this notice and nothing else', async () => {
    await withIndicator(async ({ env, show, pill, close, opened, world, stored }) => {
        await show({ managed: true, available: false, update_progress: refusal });
        assert.deepEqual([pill().hidden, pill().textContent, pill().dataset.tone], [false, 'Failed', 'error']);
        assert.match(pill().title, /^No update was applied\./);
        assert.equal(close().hidden, false, 'the close stands beside the notice it ends');
        assert.equal(close().getAttribute('aria-label'), 'Hide this notice');
        assert.equal(close().tagName, 'BUTTON');
        pill().click();
        assert.deepEqual(opened, ['updates'], 'the capsule still opens the one panel');
        const before = world.reads;
        close().click();
        assert.equal(pill().hidden, true, 'hidden: no available update to point at');
        assert.equal(world.reads, before, 'hiding sends no request');
        assert.deepEqual([...stored], [['ouroboros.update-attempt-dismissed', 'attempt-a']], 'one attempt id, this browser only');
        assert.equal(updateAttemptView(refusal).headline, 'No update was applied.', 'the saved result is untouched');
        // A newer notice-worthy attempt shows again, closable, and a failure does not outlast a newer version.
        await show({ managed: true, available: true, update_progress: { ...refusal, operation_id: 'attempt-b', outcome: 'unknown',
            reason: 'no_completion_record', work_stop: '', blockers: [] } });
        assert.deepEqual([pill().hidden, pill().textContent, pill().dataset.tone], [false, 'Unclear', 'neutral']);
        assert.match(pill().title, /^The last update outcome is unconfirmed\./);
        assert.equal(close().hidden, false, 'unconfirmed stays until closed, even beside a newer version');
        close().focus();
        assert.equal(env.doc.activeElement, close());
        close().click();
        assert.equal(env.doc.activeElement, pill(), 'a keyboard reader lands on what the close unmasked, not on the page');
        assert.deepEqual([pill().hidden, pill().textContent, pill().dataset.tone], [false, 'Update', undefined],
            'once hidden, the version it was hiding shows');
        assert.equal(close().hidden, true);
        // Another browser has no such memory: the same record shows the notice again there.
        stored.clear();
        globalThis.window.emit('ouro:update-attempt-dismissed');
        assert.deepEqual([pill().textContent, close().hidden], ['Unclear', false]);
        assert.match(pill().title, /^The last update outcome is unconfirmed\./);
    });
});

test('restart messages are untouched: a needed restart is a stage without a close, a failed one keeps its words', async () => {
    await withIndicator(async ({ show, pill, close, opened }) => {
        // A stage first: the foot shows the capsule's glyph alone, so the needed restart that follows must not look
        // like the work still going on.
        await show({ managed: true, available: false, update_progress: { ...refusal, active: true, outcome: '', result: '',
            stage: 'stopping_services', work_stop: 'invoked' } });
        assert.deepEqual([pill().textContent, pill().title, pill().dataset.tone, pillGlyph(pill())],
            ['Updating…', 'Stopping services…', 'neutral', STAGE_GLYPH]);
        await show({ managed: true, available: false, update_progress: { ...refusal, active: false, outcome: '',
            result: 'restart_required', restart_required: true, stage: 'stopping_services', blockers: ['service:mcp'] } });
        assert.deepEqual([pill().textContent, pill().title, pill().dataset.tone, close().hidden],
            ['Restart', 'The update needs a restart to finish.', 'neutral', true]);
        assert.equal(pillGlyph(pill()), RESTART_GLYPH, 'the owner\'s step has its own glyph, never the stage\'s arrows');
        assert.equal(pill().querySelector('.update-pill-glyph').dataset.says, 'restart');
        pill().click();
        assert.deepEqual(opened, ['updates'], 'its words in full are Dashboard → Updates\', where the restart is offered');
        await show({ managed: true, available: false, update_progress: { ...refusal, outcome: 'failed', restart_required: true,
            reason: '', blockers: [], work_stop: 'invoked', error: 'pre-restart smoke failed' } });
        assert.deepEqual([pill().textContent, pill().dataset.tone, close().hidden], ['Failed', 'error', false]);
        assert.equal(pillGlyph(pill()), CAVEAT_GLYPH, 'a concluded failure is the warning, whatever it needs next');
        assert.match(pill().title, /^The update did not complete\./);
        assert.match(pill().title, /Ouroboros needs a restart before updates can continue\./);
    });
});

// #2671: the shapes /api/update/status serves for a resolver start whose boot rollback did not finish
// (tests/test_update_attempt_consumers.py drives the real boot for each).
const resolverStart = { ...refusal, operation_id: 'attempt-r', generation: 'server-a', current_generation: false,
    stage: 'preparing', result: 'assisted_started', outcome: '', concluded_by: undefined, reason: '', error: '',
    blockers: [], work_stop: undefined, tx_attempt_id: 'tx-r' };
const unfinished = { ...resolverStart, outcome: 'failed', reason: 'rollback_incomplete', concluded_by: 'boot',
    error: 'rollback could not clear update intent before restoring the repository',
    stash_note: 'the conflicting update could not resume after the restart, and its rollback did not finish.',
    blockers: ['worker:4242'] };
const boundTx = (phase, attempt = 'tx-r') => ({ active: true, phase, task_id: '', restart_required: false, attempt_id: attempt });
// What every lane records in pending_boot_smoke (an ordinary merge and a Replace in ouroboros/gateway/control.py, a
// reviewed merge in supervisor/update_merge.managed_assisted_postcommit): `pending` BEFORE its dependency and import
// check, `passed` after it, a rollback when it fails; the status read omits what it cannot read (an older record).
const checkedTx = (smoke, attempt = 'tx-r') => ({ ...boundTx('pending_boot_smoke', attempt),
    ...(smoke ? { pre_restart_smoke: smoke } : {}) });

test('a boot rollback that did not finish reads as incomplete recovery everywhere, with no invented control', () => {
    const view = updateAttemptView(unfinished, boundTx('rolling_back'));
    assert.deepEqual([view.terminal, view.tone, view.pill, view.restoreTarget],
        [true, 'error', 'Update recovery incomplete', '']);
    assert.equal(view.headline, 'The update failed, and restoring the previous version did not finish.');
    assert.match(view.text, /^Quit and reopen the desktop app/);
    assert.equal(view.details.find((row) => row.label === 'Error').value, unfinished.error);
    assert.equal(view.details.find((row) => row.label === 'Recovery note').value, unfinished.stash_note);
    assert.doesNotMatch(view.text, /rollback could not clear|the conflicting/);
    assert.equal(view.details.find((row) => row.label === 'Blocked by').value, 'worker:4242');
    // History once its transaction is gone: the fact stays, the retry instruction does not.
    assert.doesNotMatch(updateAttemptView(unfinished, { active: false }).text, /Quit and reopen/);
    assert.doesNotMatch(updateAttemptView(unfinished, boundTx('rolling_back', 'tx-other')).text, /Quit and reopen/);
    for (const phase of ['rolling_back', 'assisted_resolution', 'pending_boot_smoke']) {
        const verdict = updateVerdict({ managed: true, update_progress: unfinished, update_tx: boundTx(phase) });
        // pending_boot_smoke keeps the in-app Restart its phase allows (server_restart._RESTARTABLE_UPDATE_PHASES).
        assert.deepEqual([verdict.state, verdict.tone, verdict.action, verdict.recoveryInstruction], ['resolving', 'error',
            phase === 'pending_boot_smoke' ? { id: 'restart', label: 'Restart now' } : { id: 'check', label: 'Check again' }, true]);
        assert.equal(verdict.headline, view.headline, `${phase}: the panel and the indicator say one thing`);
        assert.equal(verdict.hint, view.text);
        assert.doesNotMatch(verdict.headline, /under review|waiting for a restart/);
    }
    // An executor's own failure keeps its ordinary words: the reason names this boot report alone.
    const executor = updateAttemptView({ ...unfinished, reason: 'update_writer_fence_blocked', concluded_by: 'executor' },
        boundTx('rolling_back'));
    assert.deepEqual([executor.pill, executor.headline], ['Update failed', 'The update did not complete.']);
});

test('only a bound transaction still in an assisted phase is a resolution at work', () => {
    assert.equal(updateAttemptView(resolverStart, boundTx('assisted_resolution')).pill, 'Resolving update…');
    assert.equal(updateAttemptView(resolverStart, boundTx('committing_assisted')).pill, 'Resolving update…');
    for (const tx of [boundTx('marker_cleanup_retry'), boundTx('gate_blocked'), boundTx('rolling_back'),
        { ...boundTx('pending_boot_smoke'), local_work_recovery: true }, { ...boundTx('assisted_resolution'), local_work_recovery: true },
        boundTx('assisted_resolution', 'tx-other'), boundTx('pending_boot_smoke', 'tx-other'), { active: false }, null]) {
        const view = updateAttemptView(resolverStart, tx);
        assert.deepEqual([view.terminal, view.tone, view.pill, view.headline],
            [false, 'neutral', 'Update not concluded', 'This update has not concluded yet.'], JSON.stringify(tx));
    }
});

test('the panel can say the recovery instruction once without hiding other retained facts', () => {
    const tx = boundTx('assisted_resolution');  // a failed write can leave this old phase on disk
    for (const extra of [{ keep_branch: 'local-keep-test' }, { retention_unconfirmed: true },
        { keep_branch: 'local-keep-test', retention_unconfirmed: true }]) {
        const progress = { ...unfinished, ...extra };
        const verdict = updateVerdict({ managed: true, update_progress: progress, update_tx: tx });
        assert.equal(verdict.hint, RECOVERY_RETRY);
        const view = updateAttemptView(progress, tx, { showRecoveryInstruction: !verdict.recoveryInstruction });
        assert.doesNotMatch(view.text, /Quit and reopen/);
        if (extra.keep_branch) assert.match(view.text, /local-keep-test/);
        if (extra.retention_unconfirmed) assert.match(view.text, /could not be saved/);
        assert.match(updateAttemptView(progress, tx).text, /Quit and reopen/, 'the indicator retains its instruction');
    }
});

test('a verdict that gives the recovery instruction owns it, and a recorded completion outdates "did not finish"', () => {
    const quitReopen = /Quit and reopen/g;
    // local_work_recovery outranks the failed record: stash recovery after an unfinished rollback (still true), and a
    // finished rollback awaiting its restart (marker_cleanup_retry, rollback_restart_pending).
    for (const [phase, stale] of [['rolling_back', false], ['assisted_resolution', false], ['marker_cleanup_retry', true]]) {
        const tx = { ...boundTx(phase), local_work_recovery: true };
        const verdict = updateVerdict({ managed: true, update_progress: unfinished, update_tx: tx });
        assert.equal(verdict.headline, 'Local changes still need recovery confirmation.');
        assert.equal(verdict.recoveryInstruction, true);
        const view = updateAttemptView(unfinished, tx, { showRecoveryInstruction: !verdict.recoveryInstruction });
        const said = [verdict.hint, view.text].join(' ').match(quitReopen) || [];
        assert.equal(said.length, 1, `${phase}: one quit/reopen instruction`);
        assert.equal(view.headline, stale ? 'The update did not complete.'
            : 'The update failed, and restoring the previous version did not finish.', phase);
        assert.equal(Boolean(unfinishedRecovery(unfinished, tx)), !stale, phase);
        // The exact diagnostics remain reachable, historical wording included.
        assert.equal(view.details.find((row) => row.label === 'Recovery note').value, unfinished.stash_note);
    }
    // Cleanup retry alone (no local work): its own gate verdict gives the instruction; the record is history.
    const cleanup = updateVerdict({ managed: true, update_progress: unfinished, update_tx: boundTx('marker_cleanup_retry') });
    assert.equal(cleanup.headline, 'An update attempt stopped mid-flight and needs recovery.');
    assert.equal(cleanup.recoveryInstruction, true);
    const history = updateAttemptView(unfinished, boundTx('marker_cleanup_retry'));
    assert.deepEqual([history.pill, history.headline], ['Update failed', 'The update did not complete.']);
    assert.doesNotMatch(history.text, quitReopen);
    // A corrupt marker's own instruction is not repeated either.
    const corrupt = updateVerdict({ managed: true, update_progress: unfinished, update_tx: boundTx('corrupt') });
    assert.equal(corrupt.recoveryInstruction, true);
    // A verdict without its own instruction leaves the attempt's single one in place.
    const plain = updateVerdict({ managed: true, update_progress: resolverStart, update_tx: boundTx('assisted_resolution') });
    assert.notEqual(plain.recoveryInstruction, true);
});

// R3 (Astra, rl-20261125T075413-57f5db5306e5): a reviewed merge that committed waits in pending_boot_smoke for the
// ordinary restart the panel offers (Restart now), yet the capsule called it Update not concluded under the bell.
test('one reading of the bound transaction serves the panel verdict and the attempt record', () => {
    assert.equal(updateAttemptView(resolverStart, checkedTx('passed')).says, 'restart', 'the case this guards');
    // Every phase the transaction can show, with and without local work awaiting recovery, with each check its lanes
    // record (or none: an older record), for a start this server or an earlier one recorded. What each surface shows
    // follows from those facts alone, never from the other surface: a resolution is at work only in the assisted phases,
    // the restart waits only in pending_boot_smoke once that attempt's own check passed, and its check that has not
    // passed is the check's stage. A passed check a transaction carries into another phase (a gate block, a rollback)
    // proves nothing there. Then the two surfaces say it in one set of words.
    for (const phase of ['materializing_assisted', 'assisted_resolution', 'committing_assisted', 'assisted_unknown_future',
        'pending_boot_smoke', 'applying_replace', 'gate_blocked', 'marker_cleanup_retry', 'rolling_back', 'corrupt', '']) {
        for (const local of [false, true]) {
            for (const smoke of ['passed', 'pending', '']) {
                const tx = { ...boundTx(phase), ...(smoke ? { pre_restart_smoke: smoke } : {}),
                    ...(local ? { local_work_recovery: true } : {}) };
                for (const progress of [resolverStart, { ...resolverStart, current_generation: true }]) {
                    const label = `${phase || '(no phase)'}${local ? ' + local work' : ''}, check ${smoke || 'unsaid'}, `
                        + `current ${progress.current_generation}`;
                    const atWork = assistedUpdatePhase(phase) && !local;
                    const awaiting = phase === 'pending_boot_smoke' && !local;
                    const ready = awaiting && smoke === 'passed';
                    const checking = awaiting && smoke === 'pending';
                    const verdict = updateVerdict({ managed: true, update_progress: progress, update_tx: tx });
                    const view = updateAttemptView(progress, tx);
                    assert.equal(verdict.headline === 'A conflicting update is being resolved under review.', atWork, label);
                    assert.equal(verdict.action?.id === 'restart', ready, `${label}: Restart now`);
                    assert.equal(verdict.headline === 'Checking the update and dependencies…', checking, label);
                    if (checking) assert.deepEqual(verdict.action, { id: 'check', label: 'Check again' }, label);
                    assert.equal(view.says, atWork || checking ? 'stage' : ready ? 'restart' : 'unresolved', label);
                    assert.equal(view.pill, atWork ? 'Resolving update…' : checking ? 'Checking update…'
                        : ready ? 'Restart needed' : 'Update not concluded', label);
                    if (ready || checking) {
                        assert.equal(view.headline, verdict.headline, `${label}: the panel and the capsule say one thing`);
                    }
                    assert.deepEqual([view.terminal, view.tone], [false, 'neutral'], label);
                }
            }
        }
    }
});

test('a restarted update waiting for the queue offers no second Restart on the panel or attempt', () => {
    const boot_waiting = 'saved_queue';
    for (const result of ['assisted_started', 'restart_required', 'restart_requested']) {
        const tx = checkedTx('passed');
        const progress = { ...resolverStart, result, restart_required: result === 'restart_required', current_generation: false };
        const status = { managed: true, update_tx: tx, update_progress: progress, boot_waiting, boot_deferred: true };
        assert.equal(restartStatusCanSettle(status), true, 'a reconnected page releases synthetic Restarting');
        for (const phase of ['', 'restarting', 'restart_required']) {
            const verdict = updateVerdict(status, phase);
            assert.equal(verdict.headline, UPDATE_QUEUE_WAIT);
            assert.notEqual(verdict.action?.id, 'restart');
        }
        const attempt = updateAttemptView(progress, tx, { bootWaiting: boot_waiting });
        assert.deepEqual([attempt.says, attempt.headline, attempt.terminal], ['stage', UPDATE_QUEUE_WAIT, false]);
        assert.equal(lastObservedAttempt(status).view.headline, UPDATE_QUEUE_WAIT);
        assert.equal(updateVerdict(afterChannelSave(status)).headline, UPDATE_QUEUE_WAIT);
        assert.notEqual(updateAttemptView(progress, { ...tx, attempt_id: 'different' }, { bootWaiting: boot_waiting }).headline,
            UPDATE_QUEUE_WAIT, 'the retained attempt is not bound to this wait');
        const failed = { ...status, update_progress: unfinished };
        assert.equal(updateVerdict(failed).tone, 'error');
        assert.equal(lastObservedAttempt(failed).view.terminal, true, 'unfinished recovery still shows');
        assert.equal(updateVerdict({ ...status, update_tx: { ...tx, local_work_recovery: true } }).recoveryInstruction, true);
    }
});

test('assisted recovery names Settings without a Restart action or a running glyph', async () => {
    const progress = { ...resolverStart, current_generation: false };
    const tx = { active: true, phase: 'assisted_resolution', attempt_id: progress.tx_attempt_id };
    const status = { managed: true, update_tx: tx, update_progress: progress, boot_deferred: true,
        boot_waiting: 'assisted_provider' };
    const wait = updateVerdict(status, 'restarting');
    assert.match(wait.hint, /Set up a model provider in Settings/);
    assert.doesNotMatch(wait.headline, /being resolved under review/);
    assert.equal(wait.action, null);
    assert.equal(restartStatusCanSettle(status), true);
    assert.equal(updateVerdict({ ...status, update_progress: {} }).headline, wait.headline,
        'a legacy transaction can report the wait without a retained attempt');
    assert.notEqual(updateAttemptView(progress, { ...tx, attempt_id: 'different' },
        { bootWaiting: status.boot_waiting }).headline, wait.headline);
    await withIndicator(async ({ show, pill }) => {
        await show(status);
        assert.match(pill().title, /Set up a model provider in Settings/);
        assert.equal(pillGlyph(pill()), UNRESOLVED_GLYPH);
        await show({ ...status, boot_waiting: 'assisted_dispatch' });
        assert.doesNotMatch(pill().title, /Settings/);
        assert.match(pill().title, /ready to start tasks/);
        const active = { ...status, boot_deferred: undefined, boot_waiting: undefined };
        await show(active);
        assert.equal(updateVerdict(active).headline, 'A conflicting update is being resolved under review.');
        assert.equal(pillGlyph(pill()), STAGE_GLYPH);
    });
});

test('a held assisted recovery retains the hold but gives the current boot instruction once', async () => {
    const progress = { ...resolverStart, current_generation: false };
    const held = { active: true, phase: 'assisted_resolution', attempt_id: progress.tx_attempt_id, assisted_recovery_held: true };
    const status = { managed: true, update_tx: held, update_progress: progress };
    assert.equal(updateVerdict(status, 'restarting').hint, RECOVERY_RETRY);
    assert.equal(updateAttemptView(progress, held, { bootWaiting: 'saved_queue' }).text, '');
    await withIndicator(async ({ show, pill }) => {
        for (const [kind, need] of [['assisted_provider', /Set up a model provider in Settings/],
            ['assisted_dispatch', /ready to start tasks/]]) {
            const live = { ...status, boot_deferred: true, boot_waiting: kind };
            const verdict = updateVerdict(live, 'restarting');
            assert.equal(verdict.headline, 'Update recovery is on hold.');
            assert.match(verdict.hint, need);
            assert.doesNotMatch(verdict.hint, /reopen|restart/i);
            assert.deepEqual([verdict.state, verdict.tone, verdict.action],
                ['resolving', 'warn', { id: 'check', label: 'Check again' }]);
            assert.equal(restartStatusCanSettle(live), true);
            const instruction = `${verdict.headline} ${verdict.hint}`;
            const seen = lastObservedAttempt(live);
            assert.equal(seen.guidance, instruction);
            assert.equal(seen.view.text, '', 'the panel already gives the instruction');
            assert.match(lastObservedAttempt({ ...live, update_progress: { ...progress, retention_unconfirmed: true } }).view.text,
                /could not be saved/);
            await show(live);
            assert.deepEqual([pill().hidden, pill().textContent, pill().title, pillGlyph(pill())],
                [false, 'Unfinished', instruction, UNRESOLVED_GLYPH]);
            const foreign = { ...held, attempt_id: 'other' };
            const attempt = updateAttemptView(progress, foreign, { bootWaiting: kind });
            assert.deepEqual([attempt.pill, attempt.headline, attempt.text],
                ['Update not concluded', 'This update has not concluded yet.', '']);
            await show({ ...live, update_tx: foreign });
            assert.equal(pill().title, attempt.headline);
            const local = { ...live, update_tx: { ...held, local_work_recovery: true } };
            assert.match(updateVerdict(local).hint, /^Quit and reopen/);
            const refused = { ...live, warnings: ['git_checkout_unverified:proof unavailable'] };
            assert.equal(updateVerdict(refused).headline, 'Updates are waiting for Git.');
            assert.equal(updateAttemptView(progress, held, { bootWaiting: kind, checkoutUnverified: true }).text, '');
        }
    });
});

test('a failed rollback keeps its outcome and the bound assisted boot instruction (#5136)', async () => {
    const tx = boundTx('assisted_resolution');
    const status = { managed: true, update_tx: tx, update_progress: unfinished };
    const headline = updateAttemptView(unfinished, tx).headline;
    await withIndicator(async ({ show, pill, close }) => {
        globalThis.window.dispatchEvent = (event) => globalThis.window.emit(event.type, { detail: event.detail });
        await show(status);
        shareLocalRestart({ state: 'restarting', headline: 'Restarting…' }, 'restarting');
        await settle();
        assert.equal(pill().textContent, 'Updating…');
        for (const update_tx of [tx, { ...tx, assisted_recovery_held: true }]) {
            for (const [boot_waiting, need] of [['assisted_provider', /model provider in Settings/],
                ['assisted_dispatch', /ready to start tasks/]]) {
                const live = { ...status, update_tx, boot_deferred: true, boot_waiting };
                const { hint } = updateVerdict(live, 'restarting');
                assert.match(hint, need);
                assert.equal(lastObservedAttempt(live).view.text, '', 'the panel already gives the instruction');
                await show(live);
                assert.deepEqual([pill().textContent, pill().title, pill().dataset.tone, pillGlyph(pill()), close().hidden],
                    ['Failed', `${headline} ${hint}`, 'error', CAVEAT_GLYPH, false]);
                for (const [record, options] of [[{ ...update_tx, local_work_recovery: true }, {}],
                    [update_tx, { checkoutUnverified: true }]]) {
                    assert.equal(updateAttemptView(unfinished, record, { bootWaiting: boot_waiting, ...options }).text, RECOVERY_RETRY);
                }
            }
        }
        await show({ ...status, update_tx: boundTx('assisted_resolution', 'other'),
            boot_deferred: true, boot_waiting: 'assisted_provider' });
        assert.equal(pill().textContent, 'Updating…', 'a foreign wait does not displace the local restart');
        shareLocalRestart(null, '');
        await settle();
        assert.equal(pill().title, headline, 'a foreign wait adds no instruction to the failed attempt');
    });
});

// R4-13: a check the page asked for while the update waits keeps the wait's words and says Checking…, never a second press.
test('a check asked for while the update waits for the queue says Checking… until it settles (#5136)', () => {
    const tx = checkedTx('passed');
    const status = { update_tx: tx, boot_waiting: 'saved_queue', boot_deferred: true,
        update_progress: { ...resolverStart, result: 'restart_requested', current_generation: false } };
    const checking = updateVerdict(status, 'checking');
    assert.equal(checking.headline, UPDATE_QUEUE_WAIT, 'the wait keeps its words while the check is out');
    assert.deepEqual(checking.action, { id: 'check', label: 'Checking…', disabled: true });
    assert.deepEqual(updateVerdict(status, '').action, { id: 'check', label: 'Check again' }, 'settled: pressable again');
    const recovering = updateVerdict({ ...status, update_tx: { ...tx, local_work_recovery: true } }, 'checking');
    assert.equal(recovering.recoveryInstruction, true);
    assert.deepEqual(recovering.action, { id: 'check', label: 'Checking…', disabled: true });
});

test('an unsaved Check carries live boot facts; an older check stamp cannot hold their passive replacement', async () => {
    const stable = { managed: true, available: false, update_channel: 'stable', checked_at: 't9' };
    const attempt = { update_tx: checkedTx('passed'), update_progress: { ...resolverStart, current_generation: false } };
    const holding = { ...stable, ...attempt, boot_waiting: 'saved_queue', boot_deferred: true };
    const older = { ...stable, ...attempt, checked_at: 't2' };
    assert.equal(heldStatusOutranks(holding, 1, { ...older, boot_waiting: 'saved_queue' }, 2), false,
        'omitting only boot_deferred is a live change as well');
    await withIndicator(async ({ parts, pill, show, world }) => {
        await show(stable);
        parts().check.click();
        world.checks[0].resolve({ ...holding, check_ok: true, check_saved: false });
        await settle();
        assert.match(pill().title, /waiting for the saved task queue/);
        await show(older);
        assert.equal(pill().textContent, 'Restart', 'the same attempt stopped reporting a wait');
        assert.match(pill().title, /waiting for a restart to finish/);
        await show({ ...older, boot_waiting: 'saved_queue', boot_deferred: true });
        assert.match(pill().title, /waiting for the saved task queue/, 'the same attempt can start reporting a wait');
    });
});

test('a current checkout refusal outranks the queue wait without reviving a prior Restart', async () => {
    const tx = checkedTx('passed');
    const waiting = { managed: true, available: false, update_channel: 'stable', checked_at: 't1',
        update_tx: tx, update_progress: { ...resolverStart, current_generation: false }, boot_waiting: 'saved_queue', boot_deferred: true };
    const refusal = { ...waiting, check_ok: false, warnings: ['git_checkout_unverified:proof unavailable'] };
    await withIndicator(async ({ show, pill, parts }) => {
        await show(waiting);
        assert.match(pill().title, /waiting for the saved task queue/);
        const late = updateReadTicket();
        await show(refusal);
        assert.equal(pill().hidden, true);
        assert.equal(parts().check.hidden, false);
        globalThis.window.emit('ouro:update-status-read', { detail: { status: waiting, ticket: late, source: 'page' } });
        assert.equal(pill().hidden, true, 'a stale wait cannot replace the refusal');
        await show(waiting);
        assert.match(pill().title, /waiting for the saved task queue/, 'fresh proof restores the wait, not Restart');
    });
    const verdict = updateVerdict(refusal, 'checking');
    assert.equal(verdict.headline, 'Updates are waiting for Git.');
    assert.deepEqual(verdict.action, { id: 'check', label: 'Checking…', disabled: true });
    assert.notEqual(lastObservedAttempt(refusal).view.says, 'restart');
    const assisted = { ...waiting, update_tx: { ...tx, phase: 'assisted_resolution', assisted_recovery_held: true } };
    assert.equal(updateVerdict(assisted, 'restart_required').headline, 'Update recovery is on hold.');
    assert.equal(lastObservedAttempt(assisted).view.says, 'unresolved');
});

// R4 (Astra, rl-20261125T100917-7711b6c1fd40): a reviewed merge records pending_boot_smoke BEFORE its dependency and
// import check (supervisor/update_merge.managed_assisted_postcommit), and a failed check rolls it back; yet the phase
// alone made the rail say Restart needed and Dashboard → Updates offer Restart now while that check still ran.
test('a reviewed merge whose own check has not passed is that check at work, never a needed restart', async () => {
    await withIndicator(async ({ env, row, show, pill, close, opened, parts }) => {
        const look = () => [pill().hidden, pill().textContent, pill().title, pill().dataset.tone, pillGlyph(pill()), close().hidden];
        const status = (tx, progress = resolverStart) => ({ managed: true, available: false, update_progress: progress,
            update_tx: tx });
        await show(status(boundTx('committing_assisted')));
        assert.deepEqual(look(), [false, 'Updating…', 'A reviewed resolution owns this update.', 'neutral', STAGE_GLYPH, true]);
        pill().focus();
        // Committed, its check running: the check's stage in both places, no restart anywhere, nothing to close.
        await show(status(checkedTx('pending')));
        assert.deepEqual(look(), [false, 'Updating…', 'Checking the update and dependencies…', 'neutral', STAGE_GLYPH, true]);
        assert.equal(pill().querySelector('.update-pill-glyph').dataset.says, 'stage');
        const checking = updateVerdict(status(checkedTx('pending')));
        assert.deepEqual([checking.state, checking.tone, checking.headline, checking.action],
            ['resolving', 'neutral', 'Checking the update and dependencies…', { id: 'check', label: 'Check again' }]);
        assert.match(checking.hint, /once these checks pass/);
        assert.equal(pill().title, checking.headline, 'the capsule\'s detail is the panel\'s own sentence');
        assert.deepEqual([parts().check.hidden, parts().version.parentElement], [true, row], 'the version is plain beside it');
        // The check passed: only now the restart, in its own look.
        await show(status(checkedTx('passed')));
        assert.deepEqual(look(), [false, 'Restart', 'An update is waiting for a restart to finish.', 'neutral', RESTART_GLYPH, true]);
        assert.deepEqual(updateVerdict(status(checkedTx('passed'))).action, { id: 'restart', label: 'Restart now' });
        // The check failed and the update was rolled back: its transaction is gone, and nothing says restart.
        await show(status({ active: false }));
        assert.deepEqual(look(), [false, 'Unfinished', 'This update has not concluded yet.', 'neutral', UNRESOLVED_GLYPH, true]);
        assert.notEqual(updateVerdict(status({ active: false })).action?.id, 'restart');
        // A transaction that does not say how its check went (an older record or server) is not made ready.
        await show(status(checkedTx('')));
        assert.deepEqual(look(), [false, 'Unfinished', 'This update has not concluded yet.', 'neutral', UNRESOLVED_GLYPH, true]);
        const unsaid = updateVerdict(status(checkedTx('')));
        assert.deepEqual([unsaid.headline, unsaid.action], ['An update transaction is still active.', null]);
        // Its local work awaiting recovery keeps its own reading, whatever the check said.
        for (const smoke of ['pending', 'passed']) {
            await show(status({ ...checkedTx(smoke), local_work_recovery: true }));
            assert.deepEqual(look(), [false, 'Unfinished', 'This update has not concluded yet.', 'neutral', UNRESOLVED_GLYPH, true], smoke);
            assert.equal(updateVerdict(status({ ...checkedTx(smoke), local_work_recovery: true })).headline,
                'Local changes still need recovery confirmation.', smoke);
        }
        // A boot recovery that reported its rollback unfinished keeps the Restart that reruns it, whatever the check said:
        // that is its recovery, said as one, not a restart the update waits for.
        for (const smoke of ['pending', 'passed', '']) {
            const recovery = updateVerdict(status(checkedTx(smoke), unfinished));
            assert.deepEqual([recovery.headline, recovery.action, recovery.recoveryInstruction],
                ['The update failed, and restoring the previous version did not finish.',
                    { id: 'restart', label: 'Restart now' }, true], smoke || 'unsaid');
        }
        assert.equal(env.doc.activeElement, pill(), 'the capsule never left, so neither did the focus');
        pill().click();
        assert.deepEqual(opened, ['updates'], 'a press opens Dashboard → Updates; it restarts and checks nothing');
    });
});

// R2 (Astra, rl-20261125T043832-dc397aa48cfb): when assisted resolution changed to gate_blocked, work had stopped and
// Dashboard → Updates named the owner's quit and reopen, yet the foot, which shows the capsule's glyph alone, still drew
// the stage's sync arrows.
test('a reviewed resolution stopped short of a conclusion is not the work going on: its own glyph, no close', async () => {
    await withIndicator(async ({ row, show, pill, close, opened, parts }) => {
        await show({ managed: true, available: false, update_progress: resolverStart, update_tx: boundTx('assisted_resolution') });
        assert.deepEqual([pill().textContent, pill().title, pill().dataset.tone, pillGlyph(pill()), close().hidden],
            ['Updating…', 'A reviewed resolution owns this update.', 'neutral', STAGE_GLYPH, true], 'a resolution at work is a stage');
        const running = pillGlyph(pill());
        for (const tx of [boundTx('gate_blocked'), boundTx('marker_cleanup_retry'), boundTx('rolling_back'),
            { ...boundTx('assisted_resolution'), local_work_recovery: true }, { active: false }]) {
            await show({ managed: true, available: false, update_progress: resolverStart, update_tx: tx });
            const label = JSON.stringify(tx);
            assert.deepEqual([pill().hidden, pill().textContent, pill().title, pill().dataset.tone],
                [false, 'Unfinished', 'This update has not concluded yet.', 'neutral'], label);
            assert.equal(pillGlyph(pill()), UNRESOLVED_GLYPH, `${label}: neither the stage's arrows nor an outcome's warning`);
            assert.notEqual(pillGlyph(pill()), running);
            assert.equal(pill().querySelector('.update-pill-glyph').dataset.says, 'unresolved');
            assert.equal(close().hidden, true, `${label}: not concluded, so there is nothing to close`);
            assert.ok(!pill().classList.contains('has-close'));
            assert.deepEqual([parts().check.hidden, parts().version.parentElement], [true, row], 'the version is plain beside it');
        }
        assert.equal(pill().title, 'This update has not concluded yet.', 'its detail is the record\'s own words, no verdict');
        pill().click();
        assert.deepEqual(opened, ['updates'], 'it opens Dashboard → Updates, the one place that names the recovery');
        assert.equal(updateVerdict({ managed: true, update_progress: resolverStart, update_tx: boundTx('gate_blocked') }).headline,
            'An update attempt stopped mid-flight and needs recovery.');
        // The same install rules as every attempt: an install that offers no in-app update still shows it, closeless.
        for (const install of [{ managed: false }, { managed: true, managed_by_deployment: 'Updated by your administrator.' }]) {
            await show({ ...install, available: false, update_progress: resolverStart, update_tx: boundTx('gate_blocked') });
            assert.deepEqual([pill().hidden, pill().textContent, pill().title, pillGlyph(pill()), close().hidden],
                [false, 'Unfinished', 'This update has not concluded yet.', UNRESOLVED_GLYPH, true], JSON.stringify(install));
        }
        // The resolution back at work is the stage again.
        await show({ managed: true, available: false, update_progress: resolverStart, update_tx: boundTx('committing_assisted') });
        assert.deepEqual([pill().textContent, pill().title, pillGlyph(pill())],
            ['Updating…', 'A reviewed resolution owns this update.', STAGE_GLYPH]);
    });
});

test('a reviewed merge that committed is a needed restart like any update; local work awaiting recovery stays apart', async () => {
    await withIndicator(async ({ env, row, show, pill, close, opened, parts }) => {
        const look = () => [pill().hidden, pill().textContent, pill().title, pill().dataset.tone, pillGlyph(pill()), close().hidden];
        await show({ managed: true, available: false, update_progress: resolverStart, update_tx: boundTx('committing_assisted') });
        assert.deepEqual(look(), [false, 'Updating…', 'A reviewed resolution owns this update.', 'neutral', STAGE_GLYPH, true]);
        pill().focus();
        const ready = { managed: true, available: false, update_progress: resolverStart, update_tx: checkedTx('passed') };
        await show(ready);
        assert.deepEqual(look(), [false, 'Restart', 'An update is waiting for a restart to finish.', 'neutral', RESTART_GLYPH, true], 'the owner\'s step, never the bell');
        assert.equal(pill().querySelector('.update-pill-glyph').dataset.says, 'restart');
        assert.equal(env.doc.activeElement, pill(), 'a reader on the capsule stays on it');
        const verdict = updateVerdict(ready);
        assert.deepEqual([verdict.headline, verdict.action], ['An update is waiting for a restart to finish.',
            { id: 'restart', label: 'Restart now' }]);
        assert.equal(pill().title, verdict.headline, 'its detail is the panel\'s own sentence');
        assert.deepEqual([parts().check.hidden, parts().version.parentElement], [true, row], 'the version is plain beside it');
        pill().click();
        assert.deepEqual(opened, ['updates'], 'a press opens Dashboard → Updates, where the restart is; it restarts nothing');
        // Whichever server recorded the start, its own transaction is what waits for the restart.
        await show({ ...ready, update_progress: { ...resolverStart, current_generation: true } });
        assert.deepEqual(look(), [false, 'Restart', 'An update is waiting for a restart to finish.', 'neutral', RESTART_GLYPH, true]);
        // Local work still awaiting recovery defers that restart (the panel's Check again), and another attempt's
        // transaction in that phase is not this attempt's restart: the bell for both, still no close.
        for (const tx of [{ ...checkedTx('passed'), local_work_recovery: true }, checkedTx('passed', 'tx-other')]) {
            await show({ ...ready, update_tx: tx });
            assert.deepEqual(look(), [false, 'Unfinished', 'This update has not concluded yet.', 'neutral', UNRESOLVED_GLYPH, true], JSON.stringify(tx));
        }
        assert.equal(env.doc.activeElement, pill(), 'the capsule never left, so neither did the focus');
    });
});

test('no two capsule states look alike in the foot: each pairs its own glyph with its own tone', async () => {
    await withIndicator(async ({ show, pill }) => {
        const states = {
            offer: { managed: true, available: true, local_changes: 'absent' },
            caveat: { managed: true, available: true, local_changes: 'present' },
            stage: { managed: true, available: false, update_progress: { operation_id: 's', active: true, stage: 'applying' } },
            restart: { managed: true, available: false, update_progress: { operation_id: 'r', active: false,
                result: 'restart_required', restart_required: true } },
            failed: { managed: true, available: false, update_progress: refusal },
            unconfirmed: { managed: true, available: false, update_progress: { ...refusal, operation_id: 'u', outcome: 'unknown',
                reason: 'no_completion_record', blockers: [], work_stop: '' } },
            unresolved: { managed: true, available: false, update_progress: resolverStart, update_tx: boundTx('gate_blocked') },
        };
        const seen = new Map();
        const look = () => [pillGlyph(pill()), pill().dataset.tone || '', pill().classList.contains('has-local')].join('|');
        for (const [name, status] of Object.entries(states)) {
            await show(status);
            assert.equal(pill().hidden, false, name);
            assert.ok(!seen.has(look()), `${name} looks like ${seen.get(look())}`);
            seen.set(look(), name);
        }
        assert.equal(seen.size, 7);
        // A reviewed merge that committed and passed its check is that same needed restart, so it wears that look and
        // those words; while its check runs it is the stage's look.
        await show({ managed: true, available: false, update_progress: resolverStart, update_tx: checkedTx('pending') });
        assert.deepEqual([seen.get(look()), pill().textContent, pill().title], ['stage', 'Updating…', 'Checking the update and dependencies…']);
        await show({ managed: true, available: false, update_progress: resolverStart, update_tx: checkedTx('passed') });
        assert.deepEqual([seen.get(look()), pill().textContent, pill().title], ['restart', 'Restart', 'An update is waiting for a restart to finish.']);
    });
});

test('a hidden recovery notice stays hidden for its attempt while Last attempt takes the later conclusion', async () => {
    await withIndicator(async ({ show, pill, close }) => {
        await show({ managed: true, available: false, update_progress: resolverStart, update_tx: boundTx('assisted_resolution') });
        assert.deepEqual([pill().textContent, pill().title, close().hidden], ['Updating…', 'A reviewed resolution owns this update.', true]);
        await show({ managed: true, available: false, update_progress: unfinished, update_tx: boundTx('rolling_back') });
        assert.deepEqual([pill().hidden, pill().textContent, pill().dataset.tone, close().hidden],
            [false, 'Failed', 'error', false]);
        assert.match(pill().title, /^The update failed, and restoring the previous version did not finish\./);
        assert.match(pill().title, /Quit and reopen/);
        close().click();
        const restored = { ...unfinished, outcome: 'rolled_back', reason: '', error: '', stash_note: '', blockers: [] };
        await show({ managed: true, available: false, update_progress: restored, update_tx: { active: false } });
        assert.equal(pill().hidden, true, 'the same operation stays dismissed in this browser');
        assert.equal(updateAttemptView(restored, { active: false }).pill, 'Previous version restored');
    });
});

test('the indicator coalesces notices, never renders a superseded read, and disposes every subscription', async () => {
    const env = installDomDouble();
    try {
        const listeners = new Map();
        const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
        const pending = [];
        const windowListeners = globalThis.window.listenerCount();
        const docListeners = env.doc.listenerCount();
        const controller = initUpdateStatus({ ws, readStatus: () => new Promise((resolve) => pending.push(resolve)) });
        listeners.get('update_progress_changed')();
        listeners.get('update_progress_changed')();
        assert.equal(pending.length, 1, 'one read in flight; later notices queue one more');
        pending.shift()({ managed: true, available: false, update_progress: { ...refusal, operation_id: 'stale' } });
        await settle();
        assert.equal(env.doc.getElementById('update-pill'), null, 'the superseded answer is not rendered');
        assert.equal(pending.length, 1, 'the queued read runs');
        pending.shift()({ managed: true, available: false, update_progress: refusal });
        await settle();
        assert.equal(env.doc.getElementById('update-pill').textContent, 'Failed');
        assert.match(env.doc.getElementById('update-pill').title, /^No update was applied\./);
        controller.dispose();
        assert.equal(listeners.size, 0);
        assert.equal(globalThis.window.listenerCount(), windowListeners);
        assert.equal(env.doc.listenerCount(), docListeners);
    } finally {
        env.restore();
    }
});

// The sidebar's version is the check for updates (owner 21.11, docs/DESIGN.md "Navigation"): no Check button; a press
// runs the panel's one check and its answer stands where the Update capsule would. The tests below are that row's
// own contract, on the same indicator world the capsule's tests use.

test('before the first status read the version is plain text, never a control that would do nothing', async () => {
    await withIndicator(async ({ parts, row, show, world }) => {
        // The row has been mounted and asked for its status; that first read has not answered yet, so this is the
        // row's opening paint. A control here is a button whose press does nothing, and the read may take seconds.
        assert.equal(parts().check.hidden, true, 'nothing to press before a status says this install can check');
        assert.equal(parts().version.parentElement, row, 'the version stands as the plain text it is');
        parts().check.click();
        assert.equal(world.checks.length, 0, 'and that press reaches nothing');
        // The status answers: the same row is now the check, and its answer stands in place of a capsule.
        await show({ managed: true, available: false, checked_at: 't0' });
        const { check, version } = parts();
        assert.deepEqual([check.hidden, version.parentElement], [false, check]);
    });
});

test('at rest the version is a quiet button named by the action and the version, its glyph kept in place', async () => {
    await withIndicator(async ({ env, row, parts, show }) => {
        // Until a passive status actually establishes checkability the version stays plain text.
        await settle();
        assert.equal(parts().check.hidden, true);
        assert.equal(parts().version.parentElement, row);
        await show({ managed: true, available: false, checked_at: 't0' });
        const { check, version, note, said } = parts();
        assert.equal(check.tagName, 'BUTTON');
        assert.equal(version.parentElement, check, 'the version is the control\'s own text: utils.js still writes it');
        assert.equal(version.textContent, VERSION);
        assert.equal(check.getAttribute('aria-labelledby'), 'nav-version-check-word nav-version');
        assert.equal(env.doc.getElementById('nav-version-check-word').textContent, 'Check for updates');
        assert.equal(check.title, 'Check for updates');
        assert.equal(check.getAttribute('aria-describedby'), 'nav-check-said');
        assert.ok(check.classList.contains('ui-hit-area'), 'a finger reaches 44 px however small it looks');
        const slot = check.querySelector('.nav-version-slot');
        assert.ok(slot.contains(check.querySelector('.nav-version-glyph')), 'the turning glyph is always in its box');
        assert.ok(slot.contains(note), 'the check\'s answer has that same place, under the whole version');
        assert.equal(slot.parentElement, check);
        assert.equal(check.getAttribute('aria-busy'), null);
        assert.equal(note.hidden, true);
        assert.equal(said.getAttribute('role'), 'status');
        assert.equal(parts().pill.hidden, true);
    });
});

test('one press is one check: a press while it runs starts nothing, and the version never changes', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.click();
        assert.equal(world.checks.length, 1);
        assert.equal(parts().check.getAttribute('aria-busy'), 'true');
        parts().check.click();
        parts().check.click();
        assert.equal(world.checks.length, 1, 'coalesced: no second request');
        assert.equal(parts().version.textContent, VERSION);
        assert.equal(parts().note.hidden, true, 'nothing is claimed while it checks');
        world.checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't1' });
        await settle();
        assert.equal(parts().check.getAttribute('aria-busy'), null);
        parts().check.click();
        assert.equal(world.checks.length, 2, 'a press after the answer checks again');
    });
});

test('up to date says so in place and aloud, then the row is at rest again by itself', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.click();
        world.checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't1' });
        await settle();
        const { note, said, check, pill } = parts();
        assert.deepEqual([note.hidden, note.textContent, note.dataset.tone], [false, 'Up to date', undefined]);
        assert.equal(said.textContent, 'Up to date');
        assert.equal(check.hidden, false);
        assert.equal(check.title, 'Check for updates', 'the tick needs no reason: the check keeps its name');
        assert.equal(pill.hidden, true);
        // Its whole life is the product's own (4 s): seen and said to its last millisecond, gone at its end.
        t.mock.timers.tick(UP_TO_DATE_MS - 1);
        assert.deepEqual([parts().note.hidden, parts().said.textContent], [false, 'Up to date']);
        t.mock.timers.tick(1);
        assert.equal(parts().note.hidden, true);
        assert.equal(parts().said.textContent, '');
        assert.equal(parts().check.hidden, false, 'the version is the check again');
    });
});

test('a row disposed while Up to date stands keeps its plain version when that answer\'s life ends', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    await withIndicator(async ({ env, row, parts, show, world, dispose }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.click();
        world.checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't1' });
        await settle();
        assert.equal(parts().note.hidden, false);
        dispose();
        const $ = (id) => env.doc.getElementById(id);
        const left = () => [$('nav-version')?.parentElement, $('nav-version-check'), $('nav-check-said'), $('update-pill')];
        assert.deepEqual(left(), [row, null, null, null], 'disposed, only the plain version stays');
        t.mock.timers.tick(UP_TO_DATE_MS);
        assert.deepEqual(left(), [row, null, null, null], 'the answer\'s end paints nothing on a disposed row');
    });
});

test('a failed check is said in the error tone with its reason, and the version stays its retry', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.click();
        world.checks[0].resolve({ managed: true, available: false, check_ok: false, checked_at: 't0', warnings: ['fetch_failed'] });
        await settle();
        let { note, said, check } = parts();
        assert.deepEqual([note.hidden, note.textContent, note.dataset.tone], [false, 'Check failed', 'error']);
        // The answer takes no pointer of its own: the reason is the tooltip of the check a pointer rests on.
        assert.equal(check.title, 'Could not check the official update channel: fetch_failed');
        assert.equal(note.title, undefined, 'no second, unreachable tooltip on the answer');
        assert.equal(said.textContent, check.title, 'the reason is the version\'s description and is announced');
        assert.equal(check.getAttribute('aria-labelledby'), 'nav-version-check-word nav-version', 'still named by its action');
        assert.equal(check.hidden, false, 'the version is still the check: a retry');
        // A progress notice that brings no newer good check leaves the failure standing.
        await show({ managed: true, available: false, checked_at: 't0' });
        assert.equal(parts().note.hidden, false);
        // A request that never reached the server is a failure too, never silence.
        parts().check.click();
        assert.equal(parts().note.hidden, true, 'a new check clears the old answer');
        assert.equal(parts().check.title, 'Check for updates', 'and the old reason with it');
        world.checks[1].reject(new Error('Server unavailable'));
        await settle();
        ({ note, check } = parts());
        assert.deepEqual([note.hidden, note.textContent], [false, 'Check failed']);
        assert.match(check.title, /Server unavailable$/);
        // A later good check, here or from Dashboard → Updates, ends it: the two surfaces never disagree.
        await show({ managed: true, available: false, checked_at: 't2' });
        assert.equal(parts().note.hidden, true);
        assert.equal(parts().check.title, 'Check for updates', 'the check\'s own name returns with the failure\'s end');
    });
});

test('an update found is the green Update capsule at the line\'s end; the version is plain text beside it and focus follows', async () => {
    await withIndicator(async ({ env, row, parts, show, opened, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.focus();
        parts().check.click();
        world.checks[0].resolve({ managed: true, available: true, check_ok: true, local_changes: 'absent', current_version: '7.11.1', latest_version: '7.12.0' });
        await settle();
        const { pill, check, version, note, said } = parts();
        assert.deepEqual([pill.hidden, pill.textContent, pill.title], [false, 'Update', 'Update 7.11.1 → 7.12.0']);
        assert.ok(!pill.classList.contains('btn-default') && !pill.classList.contains('btn-primary') && !pill.classList.contains('has-local'),
            'no standing plate of its own: the notice is the body (owner 8.12)');
        assert.deepEqual([pill.parentElement.dataset.tone, row.classList.contains('has-notice')], ['ok', true],
            'an update on offer is the green tone, and the row knows it holds a notice');
        assert.equal(pillGlyph(pill), OFFER_GLYPH, 'holding the arrow up');
        assert.equal(check.hidden, true, 'one action per row');
        assert.equal(version.parentElement, row, 'the version stands as plain text');
        assert.equal(note.hidden, true);
        assert.equal(said.textContent, 'Update 7.11.1 → 7.12.0');
        assert.equal(env.doc.activeElement, pill, 'a keyboard reader lands on the capsule, never on the page');
        pill.click();
        assert.deepEqual(opened, ['updates'], 'it opens Dashboard → Updates and starts nothing');
        assert.equal(world.checks.length, 1);
    });
});

test('local changes keep the amber caveat, an attempt its own words; the version is plain text beside either', async () => {
    await withIndicator(async ({ row, parts, show }) => {
        await show({ managed: true, available: true, local_changes: 'present', checked_at: 't0' });
        let { pill, check, version } = parts();
        assert.ok(pill.classList.contains('has-local'));
        assert.equal(pill.parentElement.dataset.tone, 'warn', 'the caveat is the amber tone');
        assert.equal(pillGlyph(pill), CAVEAT_GLYPH, 'the caveat\'s warning, not the offer\'s arrow');
        assert.equal(pill.textContent, 'Update');
        assert.deepEqual([check.hidden, version.parentElement], [true, row]);
        await show({ managed: true, available: false, checked_at: 't0',
            update_progress: { operation_id: 'a', generation: 'g', stage: 'applying', active: true } });
        ({ pill, check } = parts());
        assert.deepEqual([pill.hidden, pill.textContent, pill.title, pill.dataset.tone],
            [false, 'Updating…', 'Applying the update…', 'neutral']);
        assert.equal(pill.parentElement.dataset.tone, 'neutral');
        assert.equal(check.hidden, true);
        // The attempt over and nothing on offer: the version is the check again.
        await show({ managed: true, available: false, checked_at: 't0' });
        ({ pill, check, version } = parts());
        assert.deepEqual([pill.hidden, check.hidden, version.parentElement], [true, false, check]);
    });
});

test('checkOutcome reads a check\'s answer: only this check\'s own positive result is Up to date', () => {
    assert.deepEqual(checkOutcome({ check_ok: true, available: false }), { kind: 'current' });
    assert.deepEqual(checkOutcome({ check_ok: true, available: true }), { kind: 'available' });
    assert.deepEqual(checkOutcome({ check_ok: false, checked_at: 'x' }),
        { kind: 'failed', reason: 'the check did not complete', lastGood: 'x' });
    assert.equal(checkOutcome(null, new Error('boom')).reason, 'boom');
    // A success needs its explicit flag AND a boolean availability: a truthy or missing flag reports nothing.
    for (const answer of [{ check_ok: true, available: 'yes' }, { check_ok: true },
        { check_ok: true, available: 1 }, { update_tx: { active: true } }, { available: false }, { managed: true, available: false, check_ok: null },
        { update_progress: { active: true, operation_id: 'a' } }, { available: true }]) {
        assert.equal(checkOutcome(answer).kind, 'failed', JSON.stringify(answer));
    }
    assert.equal(checkOutcome({ available: false, warnings: ['status_error:x'] }).reason, 'status_error:x');
    // An answer that arrived unreadable was cut in transport: said so on every surface, never as silence.
    assert.equal(checkOutcome(null, Object.assign(new Error(''), { unreadable: true })).reason,
        'the response to the update check could not be read');
    assert.equal(checkFailure(null, {}, Object.assign(new Error(''), { unreadable: true })).text,
        'the response to the update check could not be read', 'the panel\'s record and the row say one thing');
    assert.equal(checkFailureReason({ warnings: ['fetch_error:x'] }), 'fetch_error:x');
    // An install that offers no in-app update is no failure (and never a network one).
    for (const answer of [{ managed: false, check_ok: false, warnings: ['remote_config_error:x'] },
        { managed: true, check_ok: true, warnings: ['managed_updates_unavailable'] },
        { managed: true, check_ok: true, available: true, managed_by_deployment: 'Updated by your administrator.' }]) {
        assert.deepEqual(checkOutcome(answer), { kind: 'unoffered' }, JSON.stringify(answer));
    }
});

test('an answer with no check result is a failed check: never Up to date, and the version stays its retry', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        const answers = [{ managed: true, available: false }, { update_tx: { active: true } },
            { managed: true, available: false, check_ok: null, checked_at: 't0' }];
        for (const [i, answer] of answers.entries()) {
            parts().check.click();
            assert.equal(world.checks.length, i + 1, 'one request per press');
            world.checks[i].resolve(answer);
            await settle();
            const { check, note, said, version, pill } = parts();
            assert.deepEqual([note.hidden, note.textContent, note.dataset.tone], [false, 'Check failed', 'error'], JSON.stringify(answer));
            assert.equal(check.title, 'Could not check the official update channel: the check did not complete');
            assert.equal(said.textContent, check.title, 'announced as the failure it shows');
            assert.doesNotMatch(`${note.textContent} ${said.textContent}`, /Up to date/);
            assert.deepEqual([check.hidden, version.parentElement, pill.hidden], [false, check, true], 'the version is the retry');
        }
    });
});

test('a partial answer creates no check fact: an offer it never established paints no capsule', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        // A readable status whose check result is unknown: this row holds no availability at all.
        await show({ managed: true, checked_at: '' });
        assert.equal(parts().check.hidden, false, 'the plain version is the check');
        parts().check.click();
        world.checks[0].resolve({ managed: true, available: true, check_ok: false, warnings: ['fetch_error: no network'] });
        await settle();
        const { note, pill, check } = parts();
        assert.deepEqual([note.hidden, note.textContent, note.dataset.tone], [false, 'Check failed', 'error']);
        assert.equal(pill.hidden, true, 'an incomplete answer never offers an update it did not establish');
        assert.equal(check.hidden, false, 'the version stays its retry');
    });
});

test('unmanaged and organization-managed installs offer no check and no Update; an attempt or a restart still shows', async () => {
    for (const status of [{ managed: false, available: false }, { managed: true, available: false, warnings: ['managed_updates_unavailable'] },
        { managed: true, available: true, local_changes: 'absent', managed_by_deployment: 'Updated by your administrator.' }]) {
        await withIndicator(async ({ row, parts, show, world }) => {
            await show(status);
            let { check, version, pill, note } = parts();
            assert.deepEqual([check.hidden, version.parentElement, pill.hidden, note.hidden], [true, row, true, true],
                `a readable plain version: ${JSON.stringify(status)}`);
            check.click();
            assert.equal(world.checks.length, 0, 'nothing to check here');
            // A needed restart and an attempt are still said where such an install has them.
            await show({ ...status, update_progress: { operation_id: 'r', result: 'restart_required', restart_required: true,
                active: false, stage: 'stopping_services' } });
            ({ check, pill } = parts());
            assert.deepEqual([pill.hidden, pill.textContent, pill.title, check.hidden],
                [false, 'Restart', 'The update needs a restart to finish.', true]);
            await show({ ...status, update_progress: { operation_id: 'u', active: true } });
            assert.deepEqual([parts().pill.hidden, parts().pill.textContent, parts().pill.title], [false, 'Updating…', 'Updating…']);
        });
    }
});

test('a check that finds no in-app update here says why, never a failure, and focus lands on the rail\'s Settings', async () => {
    await withIndicator(async ({ env, row, settings, main, parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.focus();
        parts().check.click();
        world.checks[0].resolve({ managed: false, available: false, check_ok: false, warnings: ['remote_config_error:no remote'] });
        await settle();
        const { check, version, note, said, pill } = parts();
        assert.deepEqual([check.hidden, version.parentElement, note.hidden, pill.hidden], [true, row, true, true]);
        assert.equal(said.textContent, 'Managed updates are unavailable for this checkout.');
        // The check switched to an unmanaged install's plain version: the row beside it takes the focus, never Main's
        // card at the column's top, which is the last destination in document order.
        assert.equal(env.doc.activeElement, settings, 'the control that held focus is gone: focus stays beside the version');
        assert.notEqual(env.doc.activeElement, main);
    });
});

test('a needed restart or a running attempt takes the row from the version; a long outcome keeps its close', async () => {
    await withIndicator(async ({ row, parts, show, world }) => {
        await show({ managed: true, available: true, local_changes: 'absent', checked_at: 't0',
            update_progress: { operation_id: 'r', result: 'restart_required', restart_required: true, active: false } });
        let { pill, check, version } = parts();
        assert.deepEqual([pill.textContent, pill.title, pill.dataset.tone, check.hidden, version.parentElement],
            ['Restart', 'The update needs a restart to finish.', 'neutral', true, row], 'the line says the shortest word, the title its sentence');
        assert.ok(row.querySelector('.update-notice-close').hidden, 'a needed restart has no close');
        await show({ managed: true, available: false, checked_at: 't0', update_progress: { operation_id: 'x', outcome: 'unknown', active: false,
            reason: 'startup_unconfirmed' } });
        ({ pill, check } = parts());
        assert.deepEqual([pill.textContent, check.hidden], ['Unclear', true]);
        assert.match(pill.title, /^The last update outcome is unconfirmed\./);
        assert.equal(row.querySelector('.update-notice-close').hidden, false, 'a concluded outcome keeps its ×');
        check.click();
        assert.equal(world.checks.length, 0, 'the hidden version starts nothing');
    });
});

test('the check is one request for every surface: a second call while one runs shares its answer', async () => {
    const prior = globalThis.fetch;
    const posts = [];
    let answer;
    globalThis.fetch = (url, init) => {
        posts.push([url, init?.method]);
        return new Promise((resolve) => { answer = resolve; });
    };
    try {
        const first = apiClient.updateCheck();
        const second = apiClient.updateCheck();
        assert.equal(posts.length, 1);
        answer({ ok: true, status: 200, json: async () => ({ managed: true, available: false, check_ok: true }) });
        assert.deepEqual(await first, await second);
        assert.deepEqual(posts, [['/api/update/check', 'POST']]);
        const third = apiClient.updateCheck();
        assert.equal(posts.length, 2, 'after the answer a call checks again');
        answer({ ok: true, status: 200, json: async () => ({ managed: true, available: false, check_ok: true }) });
        await third;
    } finally { globalThis.fetch = prior; }
});

test('checks coalesce per channel selection: another selection never shares an old one\'s answer', async () => {
    const prior = globalThis.fetch;
    const posts = [];
    const answers = [];
    globalThis.fetch = (url, init) => {
        posts.push([url, init?.method]);
        return new Promise((resolve) => { answers.push(resolve); });
    };
    try {
        const stable = apiClient.updateCheck('stable');
        const alsoStable = apiClient.updateCheck('stable');
        const dev = apiClient.updateCheck('development');
        assert.equal(posts.length, 2, 'the same selection shares one request; another fetches its own');
        answers[0]({ ok: true, status: 200, json: async () => ({ managed: true, available: false, check_ok: true, update_channel: 'stable' }) });
        answers[1]({ ok: true, status: 200, json: async () => ({ managed: true, available: false, check_ok: true, update_channel: 'development' }) });
        const [a, b, c] = await Promise.all([stable, alsoStable, dev]);
        assert.equal(a.update_channel, 'stable');
        assert.equal(b.update_channel, 'stable', 'the shared answer is the same selection\'s');
        assert.equal(c.update_channel, 'development', 'the new selection gets its own answer, never the old one\'s');
        const again = apiClient.updateCheck('stable');
        assert.equal(posts.length, 3, 'after the answer a call checks again');
        answers[2]({ ok: true, status: 200, json: async () => ({ managed: true, available: false, check_ok: true }) });
        await again;
    } finally { globalThis.fetch = prior; }
});

test('a passive read that began while the check ran never paints over the check\'s answer', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const env = installDomDouble();
    try {
        const settings = env.el('button', { className: 'nav-row', dataset: { navPage: 'settings' } });
        const row = env.el('div', { className: 'sidebar-foot-meta' }, env.el('span', { attrs: { id: 'nav-version' }, text: VERSION }));
        env.doc.body.append(env.el('nav', { attrs: { id: 'primary-sidebar' } }, settings, row));
        const listeners = new Map();
        const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
        const reads = [];
        const checks = [];
        const controller = initUpdateStatus({ ws,
            readStatus: () => new Promise((resolve) => reads.push(resolve)),
            checkNow: (selection) => new Promise((resolve, reject) => checks.push({ selection, resolve, reject })) });
        const $ = (id) => env.doc.getElementById(id);
        const note = () => row.querySelector('.nav-check-note');
        reads.shift()({ managed: true, available: false, checked_at: 't0' });  // the initial passive read
        await settle();
        // A progress notice begins a passive read whose answer is still pending when the owner presses.
        listeners.get('update_progress_changed')();
        $('nav-version-check').click();
        assert.equal(checks.length, 1);
        // The check answers first: the row is up to date at t2.
        checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't2' });
        await settle();
        assert.deepEqual([note().hidden, note().textContent], [false, 'Up to date']);
        assert.equal($('nav-check-said').textContent, 'Up to date');
        // The older passive read lands last with the stale cache and an offer: it paints nothing — its overlap
        // with the check's answer cannot be ordered against it, so one coalesced re-read observes the settled
        // state instead of this answer being used or discarded blindly.
        reads.shift()({ managed: true, available: true, checked_at: 't0', local_changes: 'absent', latest_version: '7.2.0' });
        await settle();
        assert.equal($('update-pill').hidden, true, 'the stale offer never shows over the completed check');
        assert.deepEqual([note().hidden, note().textContent], [false, 'Up to date'], 'the check\'s own answer stands');
        assert.equal($('nav-check-said').textContent, 'Up to date', 'the live region keeps the visible state');
        // The re-read of the overlap is that fresh observation: the newer state it fetches applies.
        reads.shift()({ managed: true, available: true, checked_at: 't2', local_changes: 'absent', latest_version: '7.2.0' });
        await settle();
        assert.deepEqual([$('update-pill').hidden, $('update-pill').textContent], [false, 'Update'],
            'the state the check left behind applies through the coalesced re-read');
        // A read that begins after the answer by its own notice applies again as before.
        listeners.get('update_progress_changed')();
        await settle();
        reads.shift()({ managed: true, available: true, checked_at: 't2', local_changes: 'absent', latest_version: '7.2.0' });
        await settle();
        assert.equal($('update-pill').hidden, false, 'a later read applies once it no longer races a check');
        controller.dispose();
    } finally {
        env.restore();
    }
});

test('a check answer delayed in transit cannot erase an attempt or a needed restart a later read already read', async () => {
    // The server assembles a check's answer from the state it sampled; the reply can then be delayed while a
    // progress notice makes the row read a running attempt. The answer is still this row's own check, but the state
    // it sampled before that attempt existed never replaces what the row read later.
    const stopped = { operation_id: 'attempt-live', generation: 'server-a', stage: 'applying', active: true,
        started_at: '2026-11-21T21:00:00Z', stage_started_at: '2026-11-21T21:00:05Z' };
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.click();
        assert.equal(world.checks.length, 1);
        // The update starts while the check is in flight: the notice's read shows the stage.
        await show({ managed: true, available: false, checked_at: 't0', update_progress: stopped,
            update_tx: { active: true, phase: 'applying', attempt_id: 'tx-1' } });
        assert.deepEqual([parts().pill.hidden, parts().pill.textContent, parts().pill.title], [false, 'Updating…', 'Applying the update…']);
        world.checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't1' });
        await settle();
        assert.deepEqual([parts().pill.hidden, parts().pill.textContent, parts().pill.title], [false, 'Updating…', 'Applying the update…'],
            'the answer sampled before the attempt does not erase it');
    });
    // The same delayed answer cannot erase a restart the row has already read either.
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.click();
        await show({ managed: true, available: false, checked_at: 't0',
            update_progress: { operation_id: 'attempt-r', generation: 'server-a', result: 'restart_required',
                restart_required: true, active: false, stage: 'stopping_services', started_at: '2026-11-21T21:00:00Z' } });
        assert.deepEqual([parts().pill.textContent, parts().pill.title], ['Restart', 'The update needs a restart to finish.']);
        world.checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't1' });
        await settle();
        assert.deepEqual([parts().pill.textContent, parts().pill.title], ['Restart', 'The update needs a restart to finish.'],
            'the needed restart still takes the row');
    });
    // A reviewed resolution is a transaction bound to its attempt: the delayed answer carries neither of them away.
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.click();
        await show({ managed: true, available: false, checked_at: 't0',
            update_progress: { ...stopped, active: false, result: 'assisted_started', tx_attempt_id: 'tx-9' },
            update_tx: { active: true, phase: 'assisted_resolution', task_id: 'resolver-a', attempt_id: 'tx-9' } });
        assert.deepEqual([parts().pill.textContent, parts().pill.title], ['Updating…', 'A reviewed resolution owns this update.']);
        world.checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't1',
            update_tx: { active: false } });
        await settle();
        assert.deepEqual([parts().pill.textContent, parts().pill.title], ['Updating…', 'A reviewed resolution owns this update.'],
            'the transaction the row read still belongs to its attempt');
    });
});

test('an answer carrying the end the executor gave the running attempt is the later reading, though no stamp moved', async () => {
    // The executor ends an attempt (`active: false` and its result) without a new stamp; the same moment, a further step.
    const running = { operation_id: 'attempt-same', generation: 'server-a', stage: 'applying', active: true,
        started_at: '2026-11-21T21:00:00Z', stage_started_at: '2026-11-21T21:00:05Z' };
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.click();
        await show({ managed: true, available: false, checked_at: 't0', update_progress: running });
        assert.deepEqual([parts().pill.textContent, parts().pill.title], ['Updating…', 'Applying the update…']);
        world.checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't1',
            update_progress: { ...running, active: false, result: 'restart_required', restart_required: true } });
        await settle();
        assert.deepEqual([parts().pill.textContent, parts().pill.title], ['Restart', 'The update needs a restart to finish.'],
            'the end of that moment takes the row from its running stage');
    });
});

test('an answer for the selection the row has left is not the row\'s: neither facts nor words', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0', update_channel: 'stable' });
        parts().check.click();
        assert.equal(world.checks[0].selection, 'stable');
        // Another surface changes the channel; this row reads the new one before that answer lands.
        await show({ managed: true, available: false, update_channel: 'development', latest_version: '8.0.0' });
        assert.equal(parts().check.hidden, false, 'this channel knows no offer: the version is the check again');
        // The deferred answer speaks of the channel the press named, and offers that channel's update.
        world.checks[0].resolve({ managed: true, available: true, check_ok: true, checked_at: 't1', update_channel: 'stable',
            current_version: '7.11.1', latest_version: '7.12.0', local_changes: 'absent' });
        await settle();
        assert.equal(parts().pill.hidden, true, 'another channel\'s offer never takes this row');
        assert.equal(parts().note.hidden, true, 'and none of its words are attributed to the new channel');
        assert.equal(parts().said.textContent, '', 'the live region says nothing of it either');
        // A press now is one fresh check, naming the channel the row actually holds.
        parts().check.click();
        assert.equal(world.checks.length, 2, 'one press, one check');
        assert.equal(world.checks[1].selection, 'development');
        world.checks[1].resolve({ managed: true, available: true, check_ok: true, checked_at: 't2', update_channel: 'development',
            current_version: '7.11.1', latest_version: '8.0.0', local_changes: 'absent' });
        await settle();
        assert.deepEqual([parts().pill.hidden, parts().pill.textContent, parts().pill.title],
            [false, 'Update', 'Update 7.11.1 → 8.0.0'], 'this channel\'s own answer is the row\'s');
    });
});

test('a failed check keeps the last good check\'s facts; only a genuinely newer success ends its retry', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't1', update_channel: 'stable',
            latest_version: '7.1.0', current_version: '7.1.0' });
        parts().check.click();
        assert.equal(world.checks[0].selection, 'stable', 'the press names the selection it believes current');
        world.checks[0].resolve({ managed: true, available: false, check_ok: false, warnings: ['fetch_error: no network'], update_channel: 'stable' });
        await settle();
        let { note, said, check } = parts();
        assert.deepEqual([note.hidden, note.textContent, note.dataset.tone], [false, 'Check failed', 'error']);
        assert.match(check.title, /fetch_error: no network/);
        assert.equal(said.textContent, check.title);
        // A passive read of the same cached check (the failure recorded no newer one) leaves the retry standing.
        await show({ managed: true, available: false, checked_at: 't1', update_channel: 'stable' });
        assert.equal(parts().note.hidden, false, 'the same stamp is the same check: no newer success');
        // An older cached stamp is not a newer success either: it never ends the failure.
        await show({ managed: true, available: false, checked_at: 't0', update_channel: 'stable' });
        assert.equal(parts().note.hidden, false, 'an older stamp never ends the failure');
        // A genuinely newer successful check — here or on another surface — ends it.
        await show({ managed: true, available: false, checked_at: 't2', update_channel: 'stable' });
        assert.equal(parts().note.hidden, true);
    });
});

test('a failure of one channel\'s selection does not stand on another\'s row', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't1', update_channel: 'stable' });
        parts().check.click();
        world.checks[0].resolve({ managed: true, available: false, check_ok: false, warnings: ['fetch_error:x'], update_channel: 'stable' });
        await settle();
        assert.equal(parts().note.hidden, false, 'its own selection keeps its failure');
        // The channel changed elsewhere (the settings path): the old selection's failure is not the new one's.
        await show({ managed: true, available: false, checked_at: 't1', update_channel: 'development' });
        assert.equal(parts().note.hidden, true, 'another selection owns the row now');
        assert.equal(parts().said.textContent, '', 'and nothing of the old failure is announced');
    });
});

test('a rapid retry replaces the standing answer, and the first result\'s timer never clears the new one', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    await withIndicator(async ({ parts, show, world }) => {
        const answer = async (status) => {
            parts().check.click();
            world.checks.at(-1).resolve({ managed: true, available: false, ...status });
            await settle();
        };
        await show({ managed: true, available: false, checked_at: 't0' });
        await answer({ check_ok: true, checked_at: 't1' });
        assert.deepEqual([parts().note.hidden, parts().note.textContent], [false, 'Up to date']);
        await answer({ check_ok: false, warnings: ['fetch_error:x'], checked_at: 't1' });
        assert.deepEqual([parts().note.textContent, parts().note.dataset.tone], ['Check failed', 'error']);
        t.mock.timers.tick(UP_TO_DATE_MS);
        assert.equal(parts().note.hidden, false, 'the first result\'s timer cleared only its own');
        assert.equal(parts().note.textContent, 'Check failed');
        // An Up to date that replaces another in its last millisecond lives its own whole life, past the old one's end.
        await answer({ check_ok: true, checked_at: 't2' });
        t.mock.timers.tick(UP_TO_DATE_MS - 1);
        await answer({ check_ok: true, checked_at: 't3' });
        t.mock.timers.tick(1);
        assert.deepEqual([parts().note.hidden, parts().said.textContent], [false, 'Up to date'], 'the old answer\'s end is not the new one\'s');
        t.mock.timers.tick(UP_TO_DATE_MS - 2);
        assert.equal(parts().note.hidden, false);
        t.mock.timers.tick(1);
        assert.deepEqual([parts().note.hidden, parts().said.textContent], [true, ''], 'the new answer ends at its own end');
    });
});

test('without the foot\'s row an older page keeps the capsule beside the version', async () => {
    const env = installDomDouble();
    try {
        const foot = env.el('div', { className: 'sidebar-foot' }, env.el('span', { attrs: { id: 'nav-version' }, text: VERSION }));
        env.doc.body.append(foot);
        const listeners = new Map();
        const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
        const controller = initUpdateStatus({ ws, readStatus: async () => ({ managed: true, available: true,
            local_changes: 'absent', current_version: '7.11.1', latest_version: '7.12.0' }) });
        await settle();
        const pill = env.doc.getElementById('update-pill');
        assert.deepEqual([pill.hidden, pill.textContent], [false, 'Update']);
        assert.equal(pill.parentElement.className, 'update-notice');
        assert.equal(pill.parentElement.parentElement, foot, 'the old page keeps the capsule in the version\'s own foot');
        assert.equal(env.doc.getElementById('nav-version').nextElementSibling, pill.parentElement,
            'beside the version, where it always stood');
        controller.dispose();
    } finally {
        env.restore();
    }
});

test('disposed, the row keeps its version as plain text and no check is left to press', async () => {
    const env = installDomDouble();
    try {
        const row = env.el('div', { className: 'sidebar-foot-meta' }, env.el('span', { attrs: { id: 'nav-version' }, text: VERSION }));
        env.doc.body.append(row);
        let checks = 0;
        const controller = initUpdateStatus({ readStatus: async () => ({ managed: true, available: false }),
            checkNow: async () => { checks += 1; return {}; } });
        await settle();
        controller.dispose();
        assert.equal(env.doc.getElementById('nav-version').parentElement, row);
        assert.equal(env.doc.getElementById('nav-version-check'), null);
        assert.equal(row.querySelector('.nav-check-note'), null);
        assert.equal(checks, 0);
    } finally {
        env.restore();
    }
});

// The R2 witnesses: one test per defect, in the same row world.

test('a notification read that overlapped a check answer is re-read once, not silently discarded', async () => {
    // The GET began before the press answered and returns after, carrying the server's newer attempt state (a
    // needed restart the check's own sample never saw) beside its older tip facts. Neither painting it over the
    // settled check nor dropping it whole is right: exactly one coalesced re-read observes the settled state.
    const env = installDomDouble();
    try {
        const settings = env.el('button', { className: 'nav-row', dataset: { navPage: 'settings' } });
        const row = env.el('div', { className: 'sidebar-foot-meta' }, env.el('span', { attrs: { id: 'nav-version' }, text: VERSION }));
        env.doc.body.append(env.el('nav', { attrs: { id: 'primary-sidebar' } }, settings, row));
        const listeners = new Map();
        const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
        const reads = [];
        const checks = [];
        const controller = initUpdateStatus({ ws,
            readStatus: () => new Promise((resolve) => reads.push(resolve)),
            checkNow: (selection) => new Promise((resolve, reject) => checks.push({ selection, resolve, reject })) });
        const $ = (id) => env.doc.getElementById(id);
        reads.shift()({ managed: true, available: false, checked_at: 't0' });  // the initial passive read
        await settle();
        assert.equal($('update-pill').hidden, true);
        // A progress notice begins a read; the owner presses while it is pending.
        listeners.get('update_progress_changed')();
        $('nav-version-check').click();
        checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't1' });
        await settle();
        // The overlapped read lands with the older tip but a newer attempt than the check sampled.
        reads.shift()({ managed: true, available: false, checked_at: 't0',
            update_progress: { operation_id: 'attempt-r', generation: 'server-a', result: 'restart_required',
                restart_required: true, active: false, stage: 'stopping_services', started_at: '2026-11-21T21:00:00Z' } });
        await settle();
        assert.equal($('update-pill').hidden, true, 'the overlapped answer paints nothing over the settled check');
        assert.equal(reads.length, 1, 'exactly one coalesced re-read is pending — no polling');
        // The re-read delivers the state the check left behind: the newer attempt survives the overlap.
        reads.shift()({ managed: true, available: false, checked_at: 't1',
            update_progress: { operation_id: 'attempt-r', generation: 'server-a', result: 'restart_required',
                restart_required: true, active: false, stage: 'stopping_services', started_at: '2026-11-21T21:00:00Z' } });
        await settle();
        assert.deepEqual([$('update-pill').hidden, $('update-pill').textContent, $('update-pill').title],
            [false, 'Restart', 'The update needs a restart to finish.'],
            'the newer attempt the GET fetched is not lost with the GET');
        controller.dispose();
    } finally {
        env.restore();
    }
});

test('a late check answer never overwrites equal-stamp checkout observations', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        // The row reads the channel at t1 with a clean checkout: the check is pressable.
        await show({ managed: true, available: false, check_ok: true, checked_at: 't1', local_changes: 'absent',
            update_channel: 'stable' });
        parts().check.click();
        // While the check runs, a notice's read observes the checkout at the same tip stamp: local work appeared.
        await show({ managed: true, available: true, check_ok: true, checked_at: 't1', local_changes: 'present',
            dirty: true, update_channel: 'stable' });
        let { pill } = parts();
        assert.ok(pill.classList.contains('has-local'), 'the row\'s later reading of the checkout stands');
        // The check's own answer for the same tip arrives late: its checkout sample predates the read above (the
        // stamp is the fetched tip, not the checkout's snapshot moment) and must not revert the later reading.
        world.checks[0].resolve({ managed: true, available: true, check_ok: true, checked_at: 't1',
            local_changes: 'absent', dirty: false, update_channel: 'stable' });
        await settle();
        ({ pill } = parts());
        assert.ok(pill.classList.contains('has-local'), 'an equal stamp does not revert the later checkout reading');
        assert.equal(pillGlyph(pill), CAVEAT_GLYPH, 'the older sample does not take the caveat\'s place');
        // A genuinely newer stamp is the check's own sample of the checkout and does own it.
        await show({ managed: true, available: false, check_ok: true, checked_at: 't2', local_changes: 'present',
            dirty: true, update_channel: 'stable' });
        assert.equal(parts().check.hidden, false, 'no capsule above it: the row\'s own check is back on its own');
        parts().check.click();
        world.checks[1].resolve({ managed: true, available: true, check_ok: true, checked_at: 't3',
            local_changes: 'absent', dirty: false, update_channel: 'stable' });
        await settle();
        ({ pill } = parts());
        assert.ok(!pill.classList.contains('has-local'), 'a newer stamp\'s own sample takes over');
        assert.equal(pillGlyph(pill), OFFER_GLYPH);
    });
});

test('the first confirmed stamp retires a failure that had no last good check to name', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        // An install whose only check failed: no good check ever completed, so the failure carries no stamp to
        // compare against. The passive status route proves a completed check by its cache-proven `checked_at`
        // alone and always carries `check_ok: null`; the row reads that shape, never a POST's flags.
        await show({ managed: true, available: false, check_ok: null, update_channel: 'stable' });
        parts().check.click();
        world.checks[0].resolve({ managed: true, available: false, check_ok: false,
            warnings: ['fetch_error: no network'], update_channel: 'stable' });
        await settle();
        let { note, said } = parts();
        assert.deepEqual([note.hidden, note.textContent, note.dataset.tone], [false, 'Check failed', 'error']);
        // Repeats with no confirmed stamp keep the failure: an un-stamped failure never retires itself.
        await show({ managed: true, available: false, check_ok: null, update_channel: 'stable' });
        ({ note } = parts());
        assert.equal(note.hidden, false, 'a repeat with no newer good check keeps the failure');
        // The first confirmed stamp where none stood before — the passive route's own timestamp, `check_ok`
        // null — retires the failure on the same channel, visible and announced alike.
        await show({ managed: true, available: false, check_ok: null, checked_at: 't5', update_channel: 'stable' });
        ({ note, said } = parts());
        assert.equal(note.hidden, true, 'the first confirmed check ends the un-stamped failure');
        assert.equal(said.textContent, '', 'nothing of the failure is announced anymore');
        // A failure that does name a last good stamp keeps it on the same stamp: only a newer one ends it.
        parts().check.click();
        world.checks[1].resolve({ managed: true, available: false, check_ok: false,
            warnings: ['fetch_error: still no network'], update_channel: 'stable' });
        await settle();
        await show({ managed: true, available: false, check_ok: null, checked_at: 't5', update_channel: 'stable' });
        assert.equal(parts().note.hidden, false, 'the same stamp is the same check: the failure stands');
        await show({ managed: true, available: false, check_ok: null, checked_at: 't6', update_channel: 'stable' });
        assert.equal(parts().note.hidden, true, 'a genuinely newer confirmed check ends it');
    });
});

test('a late check answer never revives an offer the row already read consumed at the same stamp', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        // Nothing on offer yet, so the version is the check; the owner presses.
        await show({ managed: true, available: false, check_ok: null, update_channel: 'stable' });
        parts().check.click();
        // The check completes at t1 and finds an update; before its answer arrives the update is consumed and
        // a notice's read recomputes availability at the same disclosed stamp: no offer anymore.
        await show({ managed: true, available: false, check_ok: null, checked_at: 't1', update_channel: 'stable' });
        assert.equal(parts().pill.hidden, true);
        // The delayed answer still carries its own older sample — the tip as it was when the check ran.
        world.checks[0].resolve({ managed: true, available: true, check_ok: true, checked_at: 't1',
            local_changes: 'absent', latest_version: '7.2.0', update_channel: 'stable' });
        await settle();
        assert.equal(parts().pill.hidden, true, 'the consumed offer is not revived by the older sample');
        assert.equal(parts().said.textContent, '', 'nothing of it is announced either');
    });
});

test('a transient Up to date retires with the selection its press answered for', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, check_ok: null, checked_at: 't1', update_channel: 'stable' });
        parts().check.click();
        world.checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't2',
            update_channel: 'stable' });
        await settle();
        let { note, said } = parts();
        assert.deepEqual([note.hidden, note.textContent], [false, 'Up to date']);
        assert.equal(said.textContent, 'Up to date');
        // The channel changed elsewhere; this row's next read names the new one: the old selection's
        // transient success — visible and announced alike — is not the new channel's word.
        await show({ managed: true, available: false, check_ok: null, update_channel: 'development' });
        ({ note, said } = parts());
        assert.equal(note.hidden, true, 'the success retires with its selection');
        assert.equal(said.textContent, '');
    });
});

test('a passive read that names another channel carries nothing of the one before it', async () => {
    await withIndicator(async ({ parts, show }) => {
        // Stable was checked at t9 and offers an update; the row holds that reading.
        await show({ managed: true, available: true, check_ok: null, checked_at: 't9', local_changes: 'absent',
            update_channel: 'stable', latest_version: '7.2.0' });
        assert.equal(parts().pill.hidden, false, 'the offer stands on the row that read it');
        // The channel changed elsewhere; the first Development read carries Development's own older cache
        // (checked at t2, nothing on offer). Stable's newer stamp, offer and checkout sample are not carried
        // into it: the new selection owns nothing until its own check runs.
        await show({ managed: true, available: false, check_ok: null, checked_at: 't2', local_changes: 'present',
            dirty: true, update_channel: 'development' });
        const { pill, note, said } = parts();
        assert.equal(pill.hidden, true, 'the old channel\'s offer never stands on the new one\'s row');
        assert.ok(!pill.classList.contains('has-local'), 'nor its checkout sample');
        assert.equal(note.hidden, true);
        assert.equal(said.textContent, '');
    });
});

test('a resolved POST that names another channel is not the pressing selection\'s answer', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, check_ok: null, checked_at: 't1', update_channel: 'stable' });
        parts().check.click();
        assert.equal(world.checks[0].selection, 'stable');
        const reads = world.reads;
        // The channel changed on the server after the press was sent, and the check ran on the new one: its
        // resolved answer names development and offers that channel's update.
        world.status = { managed: true, available: false, check_ok: null, update_channel: 'development' };
        world.checks[0].resolve({ managed: true, available: true, check_ok: true, checked_at: 't9',
            latest_version: '8.0.0', local_changes: 'absent', update_channel: 'development' });
        await settle();
        let { pill, note, said } = parts();
        assert.equal(pill.hidden, true, 'another channel\'s answer paints no offer on this row');
        assert.equal(note.hidden, true, 'and claims no outcome for the selection that pressed');
        assert.equal(said.textContent, '');
        // The row learns the state the parallel change left behind through one passive re-read — never a
        // second POST — and a press after it names the channel the row now holds.
        assert.equal(world.checks.length, 1, 'no extra POST');
        assert.equal(world.reads, reads + 1, 'exactly one passive re-read');
        assert.equal(parts().check.hidden, false, 'the new channel\'s row is at rest and checkable');
        parts().check.click();
        assert.equal(world.checks[1].selection, 'development');
        world.checks[1].resolve({ managed: true, available: false, check_ok: true, checked_at: 't9',
            update_channel: 'development' });
        await settle();
        assert.deepEqual([parts().note.hidden, parts().note.textContent], [false, 'Up to date'],
            'the new channel\'s own answer is the row\'s');
    });
});

test('a saved channel selection invalidates the old selection\'s outcomes and in-flight answers', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const channelSaved = () => globalThis.window.emit('ouro:settings-updated',
        { detail: { reason: 'setting saved', source: 'settings-row', row: 'OUROBOROS_UPDATE_CHANNEL',
            page: 'updates', keys: ['OUROBOROS_UPDATE_CHANNEL'] } });
    // A standing offer of the old selection, then the accepted channel save: the offer, its words and every
    // outcome kind are invalidated at once, and the row reads the new selection's own state.
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: true, check_ok: true, checked_at: 't1', local_changes: 'absent',
            update_channel: 'stable', latest_version: '7.2.0' });
        let { pill, note, said } = parts();
        assert.deepEqual([pill.hidden, pill.textContent], [false, 'Update']);
        const reads = world.reads, checks = world.checks.length;
        world.status = { managed: true, available: false, check_ok: true, checked_at: '', update_channel: 'development' };
        channelSaved();
        await settle();
        ({ pill, note, said } = parts());
        assert.equal(pill.hidden, true, 'the old selection\'s offer never stands on the new one\'s row');
        assert.equal(note.hidden, true, 'no outcome of the old selection is said');
        assert.equal(said.textContent, '', 'the ARIA reading is invalidated with the visible one');
        assert.equal(world.checks.length, checks, 'the save runs no check');
        assert.equal(world.reads, reads + 1, 'one read of the new selection\'s own state');
        assert.equal(parts().check.hidden, false, 'the new selection\'s row is at rest and checkable');
        // A press for the new selection answers normally: the invalidation does not break the row.
        parts().check.click();
        world.checks[world.checks.length - 1].resolve({ managed: true, available: false, check_ok: true,
            checked_at: 't9', update_channel: 'development' });
        await settle();
        assert.equal(parts().note.hidden, false, 'the new selection\'s own answer applies');
    });
    // A press in flight when the save lands: neither its response nor its rejection is the row's anymore.
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't1', update_channel: 'stable' });
        parts().check.click();
        world.status = { managed: true, available: false, check_ok: true, checked_at: '', update_channel: 'development' };
        globalThis.window.emit('ouro:settings-updated',
            { detail: { source: 'settings-row', row: 'OUROBOROS_UPDATE_CHANNEL', page: 'updates' } });
        world.checks[0].resolve({ managed: true, available: true, check_ok: true, checked_at: 't9',
            update_channel: 'stable', local_changes: 'absent', latest_version: '7.2.0' });
        await settle();
        assert.equal(parts().pill.hidden, true, 'a stale response on the old selection paints nothing');
        assert.equal(parts().note.hidden, true, 'and says no words');
        // The stale rejection of the old selection is not the new selection\'s failure either.
        parts().check.click();
        world.status = { managed: true, available: false, check_ok: true, checked_at: '', update_channel: 'beta' };
        globalThis.window.emit('ouro:settings-updated', { detail: { source: 'settings-row', keys: ['OUROBOROS_UPDATE_CHANNEL'] } });
        world.checks[1].reject(new Error('Server unavailable'));
        await settle();
        assert.equal(parts().note.hidden, true, 'a stale rejection is not attributed to the new selection');
        assert.equal(parts().said.textContent, '');
    });
});

test('the pill losing visibility hands focus to the visible check or the rail\'s Settings, only when it held it', async () => {
    await withIndicator(async ({ env, settings, main, parts, show }) => {
        await show({ managed: true, available: false,
            update_progress: { operation_id: 'a', generation: 'g', stage: 'applying', active: true } });
        const pill = parts().pill;
        pill.focus();
        assert.equal(env.doc.activeElement, pill);
        // The attempt concludes: the success has no capsule word, nothing is on offer, the pill goes away — and
        // the row\'s own visible check inherits the focus a keyboard reader held on the pill.
        await show({ managed: true, available: false,
            update_progress: { operation_id: 'a', generation: 'g', outcome: 'applied', result: 'applied',
                active: false, concluded_by: 'boot' } });
        assert.equal(parts().pill.hidden, true);
        assert.equal(env.doc.activeElement, parts().check, 'the row\'s visible check takes the focus the pill held');
        // Only the disappearing element\'s own focus moves: a pill that never held focus steals nothing.
        await show({ managed: true, available: false,
            update_progress: { operation_id: 'b', generation: 'g', stage: 'applying', active: true } });
        main.focus();
        await show({ managed: true, available: false,
            update_progress: { operation_id: 'b', generation: 'g', outcome: 'applied', result: 'applied',
                active: false, concluded_by: 'boot' } });
        assert.equal(env.doc.activeElement, main, 'focus that was elsewhere stays where it was');
    });
});

// The R3 witnesses: the two raced directions of the checkout axis, the accepted channel save, the two directions
// of a disappearing close, and the live region's authored source — one test each, in the same row world.

test('the first stamped Check supplies its own coherent checkout facts over the unstamped first read', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        // The row's first reading is the producer's unstamped passive GET (git_ops_updates.py: no check has completed,
        // so no checked_at) with its own live `dirty` sample — clean then.
        await show({ managed: true, available: false, check_ok: null, dirty: false,
            warnings: ['official_status_requires_check'], update_channel: 'stable' });
        parts().check.click();
        // The first completed Check mints the stamp and samples the checkout itself: uncommitted work appeared while
        // it ran. Its own coherent sample stands — the earlier unstamped reading cannot overwrite it.
        world.checks[0].resolve({ managed: true, available: true, check_ok: true, checked_at: 't1',
            dirty: true, local_changes: 'absent', safe_to_apply: false, latest_version: '7.2.0',
            update_channel: 'stable' });
        await settle();
        const { pill, note } = parts();
        assert.ok(pill.classList.contains('has-local'), 'the check\'s own sample keeps the amber caveat');
        assert.equal(pillGlyph(pill), CAVEAT_GLYPH, 'not the clean offer the first read implied');
        assert.equal(note.hidden, true);
    });
});

test('an old delayed failed POST never reverts the checkout a later passive read sampled', async () => {
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0', update_channel: 'stable' });
        parts().check.click();
        // While the pressed check is in flight, a notice's read samples the checkout at t1: an update is on offer
        // with uncommitted work in it (the amber caveat).
        await show({ managed: true, available: true, check_ok: null, checked_at: 't1', dirty: true,
            local_changes: 'absent', safe_to_apply: false, latest_version: '7.2.0', update_channel: 'stable' });
        assert.ok(parts().pill.classList.contains('has-local'), 'the read\'s later sample wears the caveat');
        // The delayed answer sampled before that read and failed besides: its stale `dirty: false` and its base
        // `available`/`safe_to_apply` never replace the dirt, local changes or safety the row read later.
        world.checks[0].resolve({ managed: true, available: false, check_ok: false, dirty: false,
            safe_to_apply: false, warnings: ['fetch_error: no network'], update_channel: 'stable' });
        await settle();
        const { pill } = parts();
        assert.ok(pill.classList.contains('has-local'), 'the later reading of the checkout stands');
        assert.equal(pillGlyph(pill), CAVEAT_GLYPH, 'not the clean offer the stale sample implied');
        assert.equal(pill.hidden, false);
    });
});

test('after an accepted channel save the version is plain until the row\'s own read names the selection', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const env = installDomDouble();
    try {
        const { row, settings } = mountSidebar(env);
        const listeners = new Map();
        const ws = { on(name, fn) { listeners.set(name, fn); return () => listeners.delete(name); } };
        const reads = [];
        const checks = [];
        const controller = initUpdateStatus({ ws,
            readStatus: () => new Promise((resolve, reject) => reads.push({ resolve, reject })),
            checkNow: (selection) => new Promise((resolve, reject) => checks.push({ selection, resolve, reject })) });
        const $ = (id) => env.doc.getElementById(id);
        const check = () => $('nav-version-check');
        const note = () => row.querySelector('.nav-check-note');
        const saved = (shape) => globalThis.window.emit('ouro:settings-updated',
            { detail: { reason: 'setting saved', source: 'settings-row', ...shape } });
        reads.shift().resolve({ managed: true, available: false, checked_at: 't1', update_channel: 'stable' });
        await settle();
        assert.deepEqual([check().hidden, $('nav-version').parentElement], [false, check()],
            'the stable row is at rest and checkable');
        // The Dashboard card's save is one entry (row); the Settings page's is the other (keys). While the save's own
        // read is pending, no press can name a selection the row cannot vouch for: the stale channel keys no POST.
        check().focus();
        saved({ row: 'OUROBOROS_UPDATE_CHANNEL', page: 'updates' });
        assert.deepEqual([check().hidden, $('nav-version').parentElement], [true, row],
            'the accepted save leaves the selection unknown: the version is the plain text it was');
        assert.equal(env.doc.activeElement, settings, 'the check that held the focus hands it to the row above the version');
        check().click();
        assert.equal(checks.length, 0, 'no POST keys the stale selection');
        // The read names the channel this install holds now — the only evidence a press keys.
        reads.shift().resolve({ managed: true, available: false, check_ok: null, update_channel: 'development' });
        await settle();
        assert.equal(check().hidden, false);
        check().click();
        assert.equal(checks[0].selection, 'development', 'the press names the read\'s selection');
        checks[0].resolve({ managed: true, available: false, check_ok: true, checked_at: 't2', update_channel: 'development' });
        await settle();
        assert.deepEqual([note().hidden, note().textContent], [false, 'Up to date']);
        // A save whose read fails proves nothing: the version stays plain, and a later read re-arms the row.
        saved({ keys: ['OUROBOROS_UPDATE_CHANNEL'] });
        assert.equal(check().hidden, true);
        check().click();
        assert.equal(checks.length, 1, 'still no POST without evidence');
        reads.shift().reject(new Error('offline'));
        await settle();
        assert.equal(check().hidden, true, 'a failed read leaves the channel unknown');
        listeners.get('update_status_ready')();
        await settle();
        reads.shift().resolve({ managed: true, available: false, check_ok: null, update_channel: 'beta' });
        await settle();
        assert.equal(check().hidden, false);
        check().click();
        assert.equal(checks[1].selection, 'beta');
        checks[1].resolve({ managed: true, available: false, check_ok: true, checked_at: 't3', update_channel: 'beta' });
        await settle();
        assert.deepEqual([note().hidden, note().textContent], [false, 'Up to date']);
        controller.dispose();
    } finally {
        env.restore();
    }
});

test('a press the save overtakes completes with no outcome, and the next press is the new selection\'s own', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't1', update_channel: 'stable' });
        parts().check.click();
        assert.equal(parts().check.getAttribute('aria-busy'), 'true');
        // The channel is saved while the press is in flight; the row reads the new selection before the answer lands.
        world.status = { managed: true, available: false, check_ok: null, update_channel: 'development' };
        globalThis.window.emit('ouro:settings-updated',
            { detail: { source: 'settings-row', row: 'OUROBOROS_UPDATE_CHANNEL', page: 'updates' } });
        world.checks[0].resolve({ managed: true, available: true, check_ok: true, checked_at: 't9',
            latest_version: '7.2.0', local_changes: 'absent', update_channel: 'stable' });
        await settle();
        let { check, pill, note, said } = parts();
        assert.equal(check.getAttribute('aria-busy'), null, 'the row repaints without the stale press\'s busy mark');
        assert.equal(check.hidden, false, 'the read re-armed the row');
        assert.equal(pill.hidden, true, 'the stale answer painted no offer');
        assert.equal(note.hidden, true, 'and wrote no outcome');
        assert.equal(said.textContent, '');
        // The next valid press is the new selection's own and completes normally.
        check.click();
        assert.equal(world.checks[1].selection, 'development');
        world.checks[1].resolve({ managed: true, available: false, check_ok: true, checked_at: 't2',
            update_channel: 'development' });
        await settle();
        ({ note, check } = parts());
        assert.deepEqual([note.hidden, note.textContent], [false, 'Up to date']);
        assert.equal(check.getAttribute('aria-busy'), null);
    });
});

test('the old selection\'s unanswered check neither blocks nor clears the new selection\'s press', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    // After an accepted save and the read that names the new selection, the version is the check again even though
    // the old press has not replied. That press belongs to the epoch the row left: its busy state is not this
    // selection's, and its late response or rejection writes no outcome and clears nothing of the newer press.
    for (const late of ['resolve', 'reject']) {
        await withIndicator(async ({ parts, show, world }) => {
            await show({ managed: true, available: false, checked_at: 't1', update_channel: 'stable' });
            parts().check.click();
            assert.equal(world.checks.length, 1);
            assert.equal(world.checks[0].selection, 'stable');
            assert.equal(parts().check.getAttribute('aria-busy'), 'true', 'A is in flight');
            // The channel is saved elsewhere while A is unanswered; the row stays plain until its own read names it.
            world.status = { managed: true, available: false, check_ok: null, update_channel: 'development' };
            globalThis.window.emit('ouro:settings-updated',
                { detail: { source: 'settings-row', row: 'OUROBOROS_UPDATE_CHANNEL', page: 'updates' } });
            assert.equal(parts().check.hidden, true, 'the accepted save leaves the selection unknown');
            await settle();  // the save\'s own read names B
            assert.equal(parts().check.hidden, false, 'the read names B: the version is the check again');
            assert.equal(parts().check.getAttribute('aria-busy'), null, 'A\'s pending press is not this selection\'s busy mark');
            // B is pressable while A has not replied: exactly one POST, naming B.
            parts().check.click();
            assert.equal(world.checks.length, 2, 'one press, one check');
            assert.equal(world.checks[1].selection, 'development');
            assert.equal(parts().check.getAttribute('aria-busy'), 'true', 'B is busy');
            assert.equal(parts().note.hidden, true, 'nothing is claimed while B checks');
            // A answers late: B keeps its busy state and no word of A reaches the row\'s visible or ARIA reading.
            if (late === 'resolve') {
                world.checks[0].resolve({ managed: true, available: true, check_ok: true, checked_at: 't9',
                    update_channel: 'stable', local_changes: 'absent', latest_version: '7.2.0' });
            } else {
                world.checks[0].reject(new Error('Server unavailable'));
            }
            await settle();
            assert.equal(parts().check.getAttribute('aria-busy'), 'true', 'B is still the check in flight');
            assert.equal(parts().pill.hidden, true, 'A painted no offer');
            assert.equal(parts().note.hidden, true, 'and wrote no outcome');
            assert.equal(parts().said.textContent, '', 'nothing of A is announced');
            parts().check.click();
            assert.equal(world.checks.length, 2, 'A did not clear B\'s busy state: the press coalesced');
            // B completes normally and owns the row\'s answer.
            world.checks[1].resolve({ managed: true, available: false, check_ok: true, checked_at: 't3',
                update_channel: 'development' });
            await settle();
            assert.equal(parts().check.getAttribute('aria-busy'), null);
            assert.deepEqual([parts().note.hidden, parts().note.textContent], [false, 'Up to date']);
            assert.equal(parts().said.textContent, 'Up to date');
        });
    }
});

test('the disappearing close hands focus to the capsule, the row\'s check or the rail\'s Settings, only when it held it', async () => {
    await withIndicator(async ({ env, row, settings, main, parts, show, close }) => {
        await show({ managed: true, available: false, update_progress: { ...refusal } });
        // A new attempt starts elsewhere while the reader's focus is on the ×: the notice becomes a stage.
        close().focus();
        assert.equal(env.doc.activeElement, close());
        await show({ managed: true, available: false,
            update_progress: { operation_id: 'b', generation: 'g', stage: 'applying', active: true } });
        assert.equal(close().hidden, true);
        assert.equal(env.doc.activeElement, parts().pill, 'the capsule the × stood beside inherits the focus');
        // The attempt concludes with nothing on offer: the pill goes away, and focus held elsewhere never moves.
        main.focus();
        await show({ managed: true, available: false,
            update_progress: { operation_id: 'b', generation: 'g', outcome: 'applied', result: 'applied',
                active: false, concluded_by: 'boot' } });
        assert.equal(env.doc.activeElement, main, 'no element steals focus it did not hold');
        // Explicit dismiss with nothing beneath: the row's own visible check is the landing, not the page.
        await show({ managed: true, available: false, update_progress: { ...refusal, operation_id: 'attempt-c' } });
        close().focus();
        close().click();
        assert.equal(env.doc.activeElement, parts().check, 'the row\'s visible check, the retry the failure left');
        // An install that offers no check has only the rail's own last row to land on: Settings, never Main.
        await show({ managed: false, available: false, update_progress: { ...refusal, operation_id: 'attempt-u' } });
        close().focus();
        close().click();
        assert.equal(env.doc.activeElement, settings, 'the rail\'s last row when the row offers nothing else');
        assert.notEqual(env.doc.activeElement, main);
        // A new attempt's × taken over while nothing else stands (no check here): the same landing.
        await show({ managed: false, available: false, update_progress: { ...refusal, operation_id: 'attempt-v' } });
        close().focus();
        await show({ managed: false, available: false, update_progress: { ...refusal, operation_id: 'attempt-v',
            outcome: 'applied', result: 'applied', concluded_by: 'boot', blockers: [], work_stop: '', reason: '' } });
        assert.deepEqual([parts().pill.hidden, close().hidden], [true, true]);
        assert.equal(env.doc.activeElement, settings, 'the × that went with its notice hands the focus to the rail\'s last row');
    });
});

test('a focused check or capsule that goes with nothing left in the row hands focus to Settings beside it', async () => {
    await withIndicator(async ({ env, row, settings, main, parts, show, world }) => {
        // Hidden checker: an accepted channel save leaves the selection unknown and the version plain text.
        await show({ managed: true, available: false, checked_at: 't0', update_channel: 'stable' });
        parts().check.focus();
        globalThis.window.emit('ouro:settings-updated', { detail: { source: 'settings-row', row: 'OUROBOROS_UPDATE_CHANNEL' } });
        assert.deepEqual([parts().check.hidden, parts().version.parentElement], [true, row]);
        assert.equal(env.doc.activeElement, settings, 'the hidden check hands its focus to the row above the version');
        await settle();
        // Switch to unmanaged by a passive read: the same.
        await show({ managed: true, available: false, checked_at: 't0', update_channel: 'stable' });
        assert.equal(parts().check.hidden, false);
        parts().check.focus();
        await show({ managed: false, available: false, update_channel: 'stable' });
        assert.deepEqual([parts().check.hidden, env.doc.activeElement], [true, settings]);
        // A capsule that held the focus on such an install, with no check to give it to, goes: the same, never Main.
        await show({ managed: false, available: false, update_progress: { operation_id: 'u', active: true, stage: 'applying' } });
        parts().pill.focus();
        await show({ managed: false, available: false, update_progress: { operation_id: 'u', active: false, outcome: 'applied',
            result: 'applied', concluded_by: 'boot' } });
        assert.equal(parts().pill.hidden, true);
        assert.equal(env.doc.activeElement, settings);
        assert.notEqual(env.doc.activeElement, main);
        // Focus elsewhere never moves: the landing is only for the control that held it.
        await show({ managed: true, available: false, checked_at: 't0', update_channel: 'stable' });
        assert.equal(parts().check.hidden, false);
        main.focus();
        globalThis.window.emit('ouro:settings-updated', { detail: { source: 'settings-row', row: 'OUROBOROS_UPDATE_CHANNEL' } });
        assert.equal(parts().check.hidden, true);
        assert.equal(env.doc.activeElement, main, 'a check that did not hold the focus takes none from Main');
        await settle();
        assert.equal(world.checks.length, 0, 'nothing here pressed the check');
    });
});

test('the live region dedupes by the authored source: a translation in place survives later visits', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    await withIndicator(async ({ parts, show, world }) => {
        await show({ managed: true, available: false, checked_at: 't0' });
        parts().check.click();
        world.checks[0].resolve({ managed: true, available: false, check_ok: false, warnings: ['fetch_error:x'] });
        await settle();
        let { said } = parts();
        assert.equal(said.textContent, 'Could not check the official update channel: fetch_error:x');
        // i18n's overlay rewrites the region's text in place (its MutationObserver watches characterData): the
        // authored source alone says whether the words changed, never the translated text.
        said.textContent = 'Не удалось проверить официальный канал обновлений: fetch_error:x';
        await show({ managed: true, available: false, checked_at: 't0' });
        assert.equal(said.textContent, 'Не удалось проверить официальный канал обновлений: fetch_error:x',
            'the same authored words write nothing over the translation');
        // A genuinely new authored reading still writes.
        parts().check.click();
        world.checks[1].resolve({ managed: true, available: false, check_ok: true, checked_at: 't1' });
        await settle();
        assert.equal(parts().said.textContent, 'Up to date');
    });
});

test('an unoffered install\'s static reason is authored once, not re-announced on every visit', async () => {
    await withIndicator(async ({ parts, show }) => {
        await show({ managed: false, available: false });
        const { said } = parts();
        assert.equal(said.textContent, 'Managed updates are unavailable for this checkout.');
        said.textContent = 'Управляемые обновления недоступны для этой рабочей копии.';  // the overlay translated it
        await show({ managed: false, available: false });
        await show({ managed: false, available: false, warnings: [] });
        assert.equal(said.textContent, 'Управляемые обновления недоступны для этой рабочей копии.',
            'repeat visits author the same reason and announce nothing');
    });
});

// Owner 8.12, «Метка в конце строки»: the capsule ends the version's line with a visible glyph and its shortest word, the
// state's own sentence its title. The short-window browser checks own the measured fit of the version beside it.
test('every state says its line word on the capsule, the state\'s own words staying its detail', () => {
    const outcome = (key, extra = {}) => updateAttemptView({ operation_id: key, outcome: key, active: false, ...extra });
    const cases = [
        [{ pill: 'Update', says: 'offer' }, 'Update'],
        [{ pill: 'Update', says: 'caveat' }, 'Update'],
        ...['draining_writers', 'stopping_workers', 'stopping_services', 'preparing', 'applying', 'checking', 'restart_requested', 'nope']
            .map((stage) => [updateAttemptView({ operation_id: stage, stage, active: true }), 'Updating…']),
        [updateAttemptView({ operation_id: 'rb', stage: 'rolling_back', active: true }), 'Restoring…'],
        [updateAttemptView({ operation_id: 'r', result: 'restart_required', restart_required: true, active: false }), 'Restart'],
        ...['not_applied', 'rolled_back', 'failed'].map((key) => [outcome(key), 'Failed']),
        [outcome('failed', { reason: 'rollback_incomplete' }), 'Failed'],
        [outcome('unknown'), 'Unclear'],
        [{ pill: 'Update not concluded', says: 'unresolved' }, 'Unfinished'],
        [{ pill: 'Resolving update…', says: 'stage' }, 'Updating…'],
        [{ pill: 'Confirming update…', says: 'stage' }, 'Updating…'],
    ];
    for (const [view, word] of cases) assert.equal(updatePillWord(view.pill, view.says), word, `${view.pill} (${view.says})`);
    // Keep the short English vocabulary bounded independently of CSS or translation.
    for (const [, word] of cases) assert.ok(word.length <= 'Restoring…'.length, word);
});

test('a failure\'s × lies inside its capsule; closed, the offer comes back in its own tone', async () => {
    await withIndicator(async ({ row, show, pill, close }) => {
        const failed = { ...refusal, operation_id: 'attempt-x', outcome: 'failed', result: 'failed', concluded_by: 'boot' };
        await show({ managed: true, available: true, local_changes: 'absent', checked_at: 't0', update_progress: failed });
        const notice = pill().parentElement;
        assert.deepEqual([pill().textContent, notice.dataset.tone], ['Failed', 'error']);
        assert.match(pill().title, /^The update did not complete\./);
        assert.equal(close().parentElement, notice, 'the × is a target inside the capsule\'s body, never beside it');
        assert.ok(notice.classList.contains('has-close') && !close().hidden);
        assert.equal(close().getAttribute('aria-label'), 'Hide this notice');
        assert.ok(close().classList.contains('btn') && close().classList.contains('btn-ghost'),
            'a quiet .btn: 24px with a mouse, the shared touch reach (44px) under a finger');
        assert.equal(row.lastElementChild === notice || notice.parentElement === row, true);
        close().click();
        await settle();
        assert.deepEqual([pill().hidden, pill().textContent, notice.dataset.tone, notice.classList.contains('has-close')],
            [false, 'Update', 'ok', false], 'closing a failure brings the offer back while one stands');
    });
});

const verifiedOffer = (sha, extra = {}) => ({
    managed: true, available: true, local_changes: 'absent', check_ok: null, from_cache: true,
    checked_at: '2026-12-09T04:00:00Z', checked_target_sha: sha, latest_sha: sha,
    current_sha: '0'.repeat(40), running_sha: '0'.repeat(40),
    current_version: '7.13.4-alpha.0', latest_version: '7.13.4-alpha.0', behind: 2,
    update_channel: 'development', warnings: ['official_status_requires_check'],
    update_tx: { active: false }, update_progress: {}, ...extra,
});
const seenRecord = (seen, channels = {}) => JSON.stringify({ seen, channels });
const seenList = (stored) => { const parsed = JSON.parse(stored.get(UPDATE_TOAST_SEEN_KEY) || '{}');
    return Array.isArray(parsed.seen) ? parsed.seen : []; };
const updateToastsIn = (doc) => [...doc.body.querySelectorAll('.toast')]
    .filter((node) => node.querySelector('.toast-words')?.textContent === 'An update to Ouroboros is available');

test('an arrival toast keeps one live update notice per window, replaces only on a new offer, clears when none stands, and never touches foreign toasts', async () => {
    // 1. Offer A -> same build re-render -> new build B replaces A -> no offer removes toast; foreign toasts stay untouched.
    await withIndicator(async ({ env, show, stored }) => {
        const toasts = () => [...env.doc.body.querySelectorAll('.toast')];
        const updateToasts = () => updateToastsIn(env.doc);
        const foreign = showToast('Foreign notice', 'warn', { ttl: 0, haptic: false });
        await show({ managed: true, available: false, checked_at: 't0' });
        assert.equal(updateToasts().length, 0, 'nothing on offer, nothing announced');
        assert.ok(toasts().includes(foreign), 'foreign toast stands untouched');

        const offerA = verifiedOffer('a'.repeat(40), { checked_at: 't1', update_channel: 'stable', latest_version: '7.14.0' });
        await show(offerA);
        assert.equal(updateToasts().length, 1);
        const toastA = updateToasts()[0];
        assert.deepEqual(seenList(stored), ['a'.repeat(40)], 'remembered per browser');

        // Re-render of the same build neither re-announces nor replaces the existing live toast.
        await show({ ...offerA, checked_at: 't2' });
        assert.equal(updateToasts().length, 1, 'the same target is never announced twice');
        assert.equal(updateToasts()[0], toastA, 're-render of the same build keeps the existing toast node');

        // A new build B replaces A's live toast instead of stacking a second one.
        const offerB = verifiedOffer('b'.repeat(40), { checked_at: 't3', update_channel: 'development' });
        await show(offerB);
        assert.equal(updateToasts().length, 1, 'a new build replaces the prior update toast: never stacks');
        const toastB = updateToasts()[0];
        assert.notEqual(toastB, toastA, 'the live toast belongs to the new build');
        assert.deepEqual(seenList(stored), ['a'.repeat(40), 'b'.repeat(40)]);
        assert.ok(toasts().includes(foreign), 'replacing the update toast never touches foreign toasts');

        // When no offer remains, the live update toast is removed while foreign toasts stay.
        await show({ managed: true, available: false, checked_at: 't4' });
        assert.equal(updateToasts().length, 0, 'clearing the offer removes the stale update toast');
        assert.ok(toasts().includes(foreign), 'removing the update toast never touches foreign toasts');
        foreign.dispose();
    });

    // 2. Manual close preserves dismissal across re-renders of the same build; a new build announces once; action opens Updates.
    await withIndicator(async ({ env, show, stored, opened }) => {
        const updateToasts = () => updateToastsIn(env.doc);
        const offerA = verifiedOffer('a'.repeat(40), { checked_at: 't1' });
        await show(offerA);
        assert.equal(updateToasts().length, 1);
        updateToasts()[0].querySelector('.toast-dismiss').click();
        assert.ok(updateToasts()[0].classList.contains('is-hiding'), 'manual close dismisses the toast');
        await new Promise((resolve) => setTimeout(resolve, 210));
        assert.equal(updateToasts().length, 0, 'the closed toast leaves the stack');

        // Re-render of the same build does not re-open a manually closed toast.
        await show({ ...offerA, checked_at: 't2' });
        assert.equal(updateToasts().length, 0, 'manual close is preserved across re-renders of the same build');

        // A genuinely new build announces one fresh toast, whose action opens Dashboard -> Updates.
        await show(verifiedOffer('b'.repeat(40), { checked_at: 't3' }));
        assert.equal(updateToasts().length, 1, 'a new build after manual close announces once');
        assert.deepEqual(seenList(stored), ['a'.repeat(40), 'b'.repeat(40)]);
        const action = updateToasts()[0].querySelector('.toast-action');
        assert.equal(action.textContent, 'Update');
        action.click();
        assert.deepEqual(opened, ['updates'], 'its action is the capsule\'s own door to Dashboard › Updates');
    });

    // 3. Active install removes the live update toast, and dispose() cleans up on teardown without touching foreign toasts.
    await withIndicator(async ({ env, show, dispose }) => {
        const toasts = () => [...env.doc.body.querySelectorAll('.toast')];
        const updateToasts = () => updateToastsIn(env.doc);
        const foreign = showToast('Still here', 'info', { ttl: 0, haptic: false });
        await show(verifiedOffer('d'.repeat(40), { checked_at: 't1' }));
        assert.equal(updateToasts().length, 1);

        // Active install clears the offer toast immediately.
        await show(verifiedOffer('d'.repeat(40), { checked_at: 't1',
            update_progress: { operation_id: 'install-1', active: true, stage: 'applying', current_generation: true } }));
        assert.equal(updateToasts().length, 0, 'active install removes the offer toast');
        assert.ok(toasts().includes(foreign), 'foreign toast survives active install');

        // A newer offer announces, then component teardown (dispose) removes it while keeping foreign toasts.
        await show(verifiedOffer('e'.repeat(40), { checked_at: 't2' }));
        assert.equal(updateToasts().length, 1);
        dispose();
        assert.equal(updateToasts().length, 0, 'dispose() removes the live update toast');
        assert.ok(toasts().includes(foreign), 'dispose() never removes foreign toasts');
        foreign.dispose();
    });

    // 4. Reload of a browser that already saw this target says nothing.
    await withIndicator(async ({ env, show, stored }) => {
        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord(['a'.repeat(40), 'c'.repeat(40)], { development: 'c'.repeat(40) }));
        await show(verifiedOffer('c'.repeat(40), { checked_at: 't1' }));
        assert.equal(env.doc.body.querySelectorAll('.toast').length, 0, 'reload suppresses seen target');
        assert.equal(env.doc.getElementById('update-pill').hidden, false, 'the capsule still stands');
    });
});

test('announceableTarget distinguishes verified offers from unverified/stale cached offers, active/failed targets, and same-version Development builds', () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    // Valid verified offers: passive cache-backed status and direct check_ok=true.
    assert.equal(announceableTarget(verifiedOffer(shaA)), shaA);
    assert.equal(announceableTarget({ managed: true, available: true, check_ok: true, checked_at: 't1',
        checked_target_sha: shaB, latest_sha: shaB, current_sha: '0'.repeat(40), behind: 1 }), shaB);
    // Same-version Development: identical version string, new checked SHA is still eligible.
    const dev1 = verifiedOffer(shaA, { current_version: '7.13.4-alpha.0', latest_version: '7.13.4-alpha.0', update_channel: 'development' });
    const dev2 = verifiedOffer(shaB, { current_version: '7.13.4-alpha.0', latest_version: '7.13.4-alpha.0', update_channel: 'development' });
    assert.deepEqual([announceableTarget(dev1), announceableTarget(dev2)], [shaA, shaB]);

    // Unverified / stale / mismatched / consumed / failed-check / blocked offers must never announce.
    const rejected = [
        ['missing checked_at and not check_ok', { managed: true, available: true, latest_sha: shaA, checked_target_sha: shaA }],
        ['official_status_requires_check without from_cache', { ...verifiedOffer(shaA), from_cache: false, check_ok: null }],
        ['from_cache without checked_target_sha', { ...verifiedOffer(shaA), checked_target_sha: '' }],
        ['from_cache without checked_at', { ...verifiedOffer(shaA), checked_at: '' }],
        ['passive without checked_target_sha', { managed: true, available: true, checked_at: 't1', latest_sha: shaA }],
        ['mismatched checked_target_sha vs latest_sha', { ...verifiedOffer(shaA), latest_sha: shaB }],
        ['empty latest_sha (consumed)', { ...verifiedOffer(shaA), latest_sha: '' }],
        ['check_ok false', { ...verifiedOffer(shaA), check_ok: false }],
        ['status_error warning', { ...verifiedOffer(shaA), warnings: ['status_error:index.lock'] }],
        ['boot_deferred on an unverified read', { managed: true, available: true, latest_sha: shaA, boot_deferred: true }],
        ['boot_deferred with a failed check', { ...verifiedOffer(shaA), check_ok: false, boot_deferred: true }],
        ['behind <= 0', { ...verifiedOffer(shaA), behind: 0 }],
        ['already current_sha', { ...verifiedOffer(shaA), current_sha: shaA }],
        ['already running_sha', { ...verifiedOffer(shaA), running_sha: shaA }],
        ['active update_tx gate_blocked', { ...verifiedOffer(shaB), update_tx: { active: true, phase: 'gate_blocked' } }],
        ['active update_progress', { ...verifiedOffer(shaB), update_progress: { operation_id: 'op-1', active: true, stage: 'applying', target_sha: shaA } }],
        ['restart_required current gen', { ...verifiedOffer(shaB), update_progress: { operation_id: 'op-1', active: false, outcome: 'failed', restart_required: true, current_generation: true, target_sha: shaA } }],
        ['failed attempt targeting same build A', { ...verifiedOffer(shaA), update_progress: { operation_id: 'op-1', active: false, outcome: 'failed', target_sha: shaA } }],
        ['applied attempt targeting same build A', { ...verifiedOffer(shaA), update_progress: { operation_id: 'op-1', active: false, outcome: 'applied', target_sha: shaA } }],
    ];
    for (const [label, status] of rejected) {
        assert.equal(announceableTarget(status), '', label);
    }
    // Astra (rl-20261210T095039) 3: a serving generation whose boot left Update alone still reports `boot_deferred` on
    // every status, an explicit check's included. That flag is restart reconciliation, not the offer's verification: a
    // freshly checked target, or a verified cached one, still announces.
    const freshCheck = { managed: true, available: true, check_ok: true, checked_at: 't9', checked_target_sha: shaB,
        latest_sha: shaB, current_sha: '0'.repeat(40), behind: 1, boot_deferred: true };
    assert.equal(announceableTarget(freshCheck), shaB, 'an explicit check in a boot-deferred generation announces');
    assert.equal(announceableTarget({ ...verifiedOffer(shaA), boot_deferred: true }), shaA, 'so does its verified cache');
    // Non-terminal attempt view (e.g. localRestart or unresolved) or shown unknown-target failure suppresses.
    assert.equal(announceableTarget(verifiedOffer(shaB), { terminal: false, pill: 'Restart needed', says: 'restart' }, true), '');
    assert.equal(announceableTarget(verifiedOffer(shaB), { terminal: true, pill: 'Update outcome unconfirmed', says: 'outcome' }, true), '');
    // Retained failure for A (target_sha = shaA) while new verified B arrives: B is eligible even when failure is shown!
    const failedA = { operation_id: 'op-a', active: false, outcome: 'failed', restart_required: false, target_sha: shaA };
    assert.equal(announceableTarget({ ...verifiedOffer(shaB), update_progress: failedA }, updateAttemptView(failedA), true), shaB);
    // Old generation restart_required after restart does not block genuinely new B.
    const oldRestartA = { ...failedA, restart_required: true, current_generation: false };
    assert.equal(announceableTarget({ ...verifiedOffer(shaB), update_progress: oldRestartA }, updateAttemptView(oldRestartA), true), shaB);
});

test('Stable A -> Dev B -> Stable A never repeats before or after reload, history stays bounded, and same-version Development new SHA announces once', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40), shaC = 'c'.repeat(40);
    const sharedStorage = new Map();
    const runSession = async (fn) => {
        await withIndicator(async (ctx) => {
            await fn({ ...ctx, getWrites: () => ctx.idb.writes });
        }, { stored: sharedStorage });
    };

    // Session 1: Stable A -> Dev B -> Stable A.
    await runSession(async ({ env, show, getWrites }) => {
        await show(verifiedOffer(shaA, { update_channel: 'stable', latest_version: '7.14.0', checked_at: 't1' }));
        assert.equal(updateToastsIn(env.doc).length, 1, 'Stable A announces once');
        await show(verifiedOffer(shaB, { update_channel: 'development', latest_version: '7.13.4-alpha.0', checked_at: 't2' }));
        assert.equal(updateToastsIn(env.doc).length, 1, 'Dev B announces once, replacing A');
        const writesAfterB = getWrites();
        await show(verifiedOffer(shaA, { update_channel: 'stable', latest_version: '7.14.0', checked_at: 't3' }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'returning to Stable A clears B and never repeats A');
        assert.equal(getWrites(), writesAfterB, 'already-seen build causes no extra storage write');
        assert.deepEqual(seenList(sharedStorage), [shaA, shaB]);
    });

    // Session 2 (after full reload): Stable A and Dev B stay silent; same-version Dev C announces once.
    await runSession(async ({ env, show }) => {
        await show(verifiedOffer(shaA, { update_channel: 'stable', latest_version: '7.14.0', checked_at: 't4' }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'Stable A stays silent after reload');
        await show(verifiedOffer(shaB, { update_channel: 'development', latest_version: '7.13.4-alpha.0', checked_at: 't5' }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'Dev B stays silent after reload');
        await show(verifiedOffer(shaC, { update_channel: 'development', current_version: '7.13.4-alpha.0',
            latest_version: '7.13.4-alpha.0', checked_at: 't6' }));
        assert.equal(updateToastsIn(env.doc).length, 1, 'same-version Development with a new checked SHA announces once');
        assert.deepEqual(seenList(sharedStorage), [shaA, shaB, shaC]);
    });

    // Bounded storage: 40 distinct builds evict oldest entries to the cap without growing unboundedly.
    await runSession(async ({ show }) => {
        for (let i = 0; i < 40; i += 1) {
            const sha = `${i.toString(16).padStart(8, '0')}${'f'.repeat(32)}`;
            await show(verifiedOffer(sha, { checked_at: `t-${i + 10}` }));
        }
        const stored = seenList(sharedStorage);
        assert.equal(stored.length, 32, 'persisted seen history stays strictly bounded');
        assert.equal(stored.at(-1), `${(39).toString(16).padStart(8, '0')}${'f'.repeat(32)}`);
    });
});

test('displayed old failed attempt A stays dismissible while verified new build B announces separately; failed target A never speaks as new', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    await withIndicator(async ({ env, show, pill, close, opened, world }) => {
        const failedA = { ...refusal, operation_id: 'attempt-fail-a', outcome: 'failed', result: 'failed',
            target_sha: shaA, restart_required: false, current_generation: true };
        // 1. Failed attempt A with server still offering A: dismissible failure stands, zero arrival toast.
        await show({ ...verifiedOffer(shaA, { checked_at: 't1' }), update_progress: failedA });
        assert.deepEqual([pill().hidden, pill().textContent, close().hidden], [false, 'Failed', false]);
        assert.equal(updateToastsIn(env.doc).length, 0, 'failed target A is never announced as a new arrival');

        // 2. Dismissing failure A reveals Update capsule for A, still without announcing failed target A.
        close().click();
        await settle();
        assert.deepEqual([pill().hidden, pill().textContent, close().hidden], [false, 'Update', true]);
        assert.equal(updateToastsIn(env.doc).length, 0, 'dismissing failure A still never announces failed target A');

        // 3. New undismissed failed attempt on A, then verified genuinely new build B arrives:
        //    dismissible failure A stays visible in footer AND build B announces separately via toast.
        const failedA2 = { ...failedA, operation_id: 'attempt-fail-a2' };
        await show({ ...verifiedOffer(shaA, { checked_at: 't2' }), update_progress: failedA2 });
        assert.deepEqual([pill().textContent, close().hidden, updateToastsIn(env.doc).length], ['Failed', false, 0]);

        await show({ ...verifiedOffer(shaB, { checked_at: 't3' }), update_progress: failedA2 });
        assert.deepEqual([pill().hidden, pill().textContent, close().hidden], [false, 'Failed', false],
            'dismissible failure A stays visible in the footer');
        assert.equal(updateToastsIn(env.doc).length, 1, 'genuinely new verified target B announces separately');

        // Toast action only opens Dashboard -> Updates, never triggers an install or check.
        const beforeChecks = world.checks.length;
        const toastB = updateToastsIn(env.doc)[0];
        toastB.querySelector('.toast-action').click();
        assert.ok(toastB.classList.contains('is-hiding'), 'clicking Update dismisses the toast');
        assert.deepEqual(opened, ['updates']);
        assert.equal(world.checks.length, beforeChecks, 'toast action never auto-installs or runs a check');
        await new Promise((resolve) => setTimeout(resolve, 210));
        assert.equal(updateToastsIn(env.doc).length, 0);

        // Dismissing failure A afterward restores Update capsule for B without duplicating B's toast.
        close().click();
        await settle();
        assert.deepEqual([pill().textContent, close().hidden], ['Update', true]);
        assert.equal(updateToastsIn(env.doc).length, 0, 'B was already announced and is not repeated after closing failure A');
    });
});

test('replacing a live update toast preserves focused Update or Dismiss without stealing unrelated focus', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40), shaC = 'c'.repeat(40), shaD = 'd'.repeat(40);
    await withIndicator(async ({ env, show, settings }) => {
        const foreign = showToast('Foreign toast', 'warn', { ttl: 0, haptic: false,
            action: { label: 'Open', run: () => {} } });

        // 1. Focused Update (.toast-action) on A transfers to B's Update button.
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        const toastA = updateToastsIn(env.doc)[0];
        toastA.querySelector('.toast-action').focus();
        assert.equal(env.doc.activeElement, toastA.querySelector('.toast-action'));
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        const toastB = updateToastsIn(env.doc)[0];
        assert.notEqual(toastB, toastA);
        assert.equal(env.doc.activeElement, toastB.querySelector('.toast-action'),
            'replacing a live toast preserves focus on the equivalent Update action');

        // 2. Focused Dismiss (.toast-dismiss) on B transfers to C's Dismiss button.
        toastB.querySelector('.toast-dismiss').focus();
        assert.equal(env.doc.activeElement, toastB.querySelector('.toast-dismiss'));
        await show(verifiedOffer(shaC, { checked_at: 't3' }));
        const toastC = updateToastsIn(env.doc)[0];
        assert.notEqual(toastC, toastB);
        assert.equal(env.doc.activeElement, toastC.querySelector('.toast-dismiss'),
            'replacing a live toast preserves focus on the equivalent Dismiss button');

        // 3. Unrelated focus (sidebar or foreign toast) is never stolen when C is replaced by D.
        const foreignBtn = foreign.querySelector('.toast-action');
        foreignBtn.focus();
        await show(verifiedOffer(shaD, { checked_at: 't4' }));
        assert.equal(env.doc.activeElement, foreignBtn, 'focus on a foreign toast is never stolen');

        // 4. Focus on an already-dismissing toast is not stolen when a later build arrives.
        const toastD = updateToastsIn(env.doc)[0];
        const dismissD = toastD.querySelector('.toast-dismiss');
        dismissD.focus();
        dismissD.click();
        settings.focus();
        await show(verifiedOffer('e'.repeat(40), { checked_at: 't5' }));
        assert.equal(env.doc.activeElement, settings, 'unrelated sidebar focus is never stolen');
        foreign.dispose();
    });
});

// Owner 8.12, the delivery's own memory: a hidden page waits for a visible one; the claim is one IndexedDB readwrite
// transaction that reads the shared record, so of two windows racing only the first transaction announces; without
// IndexedDB the fallback is this page's own list. The two-window race itself runs on a real browser's IndexedDB
// (tests/test_update_toast_delivery_browser.py); here the same guarantees are witnessed per page.
test('a hidden page defers its announcement and claims it when it becomes visible', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    // 1. Hidden: no toast, no claim written; visible again: the build no visible window claimed announces once.
    await withIndicator(async ({ env, show, stored }) => {
        env.doc.hidden = true;
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'a hidden page never shows the arrival toast');
        assert.equal(stored.has(UPDATE_TOAST_SEEN_KEY), false, 'a hidden page never claims the build');
        env.doc.hidden = false;
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 1, 'becoming visible claims what no visible window claimed');
        assert.deepEqual(seenList(stored), [shaA]);
        await show({ ...verifiedOffer(shaA, { checked_at: 't2' }) });
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 1, 'the claimed build keeps its one live toast');
    });
    // 2. A build a visible window already claimed is never re-announced after this page becomes visible.
    await withIndicator(async ({ env, show, stored }) => {
        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord([shaB], { development: shaB }));
        env.doc.hidden = true;
        await show(verifiedOffer(shaB, { checked_at: 't1' }));
        env.doc.hidden = false;
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 0, 'a claimed build stays silent even after visibilitychange');
    });
});

test('the claim is one transaction that reads the shared record, so the window that claimed first wins', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    await withIndicator(async ({ env, show, stored, idb, dispose }) => {
        idb.held = true;  // each transaction waits for the test: the order the engine itself would serialize
        // Two paints of the same build start one claim; a visible peer's transaction committed first wins.
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        await show({ ...verifiedOffer(shaA, { checked_at: 't1' }) });
        assert.equal(idb.queue.length, 1, 'a pending claim for the same build is not started twice');
        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord([shaA], { development: shaA }));  // the peer's claim, committed first
        await idb.step();
        assert.equal(updateToastsIn(env.doc).length, 0, 'the later claimant reads the record and stays silent');
        assert.equal(stored.get(UPDATE_TOAST_SEEN_KEY), seenRecord([shaA], { development: shaA }), 'and never writes a second one');
        // A page that hides while its claim waits never claims; visible again, it announces.
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        assert.equal(idb.queue.length, 1);
        env.doc.hidden = true;
        await idb.step();
        assert.equal(updateToastsIn(env.doc).length, 0, 'hidden before the transaction ran: no claim');
        assert.ok(!String(stored.get(UPDATE_TOAST_SEEN_KEY) || '').includes(shaB));
        env.doc.hidden = false;
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(idb.queue.length, 1, 'visibilitychange re-offers the deferred build');
        await idb.step();
        assert.equal(updateToastsIn(env.doc).length, 1, 'the deferred build announces once visible');
        assert.deepEqual(seenList(stored), [shaA, shaB]);
        // Disposed while its claim waits: nothing further is claimed, shown or written.
        await show(verifiedOffer('c'.repeat(40), { checked_at: 't3' }));
        dispose();
        await idb.step();
        assert.equal(updateToastsIn(env.doc).length, 0, 'a disposed page never claims or keeps its toast');
        assert.ok(!String(stored.get(UPDATE_TOAST_SEEN_KEY) || '').includes('c'.repeat(40)));
    });
});

test('without IndexedDB the fallback is this page\'s own memory: once per build, never a throw, never a second toast here', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    const silentThrice = async ({ env, show }) => {
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        assert.equal(updateToastsIn(env.doc).length, 1, 'the announcement still happens once');
        await show({ ...verifiedOffer(shaA, { checked_at: 't2' }) });
        assert.equal(updateToastsIn(env.doc).length, 1, 'the same build is never announced twice');
        await show(verifiedOffer(shaB, { checked_at: 't3' }));
        assert.equal(updateToastsIn(env.doc).length, 1, 'a new build replaces the live toast');
        await show(verifiedOffer(shaA, { checked_at: 't4' }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'A -> B -> A stays silent in this page\'s own memory');
    };
    // 1. No IndexedDB API: nothing is opened or written; the page's own list holds.
    await withIndicator(async (ctx) => {
        globalThis.indexedDB = undefined;
        await silentThrice(ctx);
        assert.deepEqual([ctx.stored.size, ctx.idb.transactions], [0, 0]);
    });
    // 2. Opening the database refused (a private window, a denied origin): the same.
    await withIndicator(async (ctx) => {
        ctx.idb.failOpen = true;
        await silentThrice(ctx);
        assert.deepEqual([ctx.stored.size, ctx.idb.transactions], [0, 0]);
    });
    // 3. A transaction that ends before its read (a refused or closing store) still announces this round.
    await withIndicator(async ({ env, show, stored, idb }) => {
        idb.held = true;
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        await idb.abort();
        assert.equal(updateToastsIn(env.doc).length, 1, 'never a silent loss');
        assert.equal(stored.size, 0, 'and nothing claimed for other windows');
    });
    // 4. A write that fails after the toast showed (quota, a closing store): the toast stands, nothing is announced a
    //    second time in this page, and the next build is claimed as before.
    await withIndicator(async ({ env, show, stored, idb }) => {
        idb.failCommit = true;
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        const toastA = updateToastsIn(env.doc)[0];
        assert.ok(toastA);
        assert.equal(stored.size, 0, 'the failed commit wrote nothing');
        await show({ ...verifiedOffer(shaA, { checked_at: 't2' }) });
        assert.deepEqual(updateToastsIn(env.doc), [toastA], 'this page remembers what it showed');
        idb.failCommit = false;
        await show(verifiedOffer(shaB, { checked_at: 't3' }));
        assert.equal(updateToastsIn(env.doc).length, 1);
        assert.deepEqual(seenList(stored), [shaB]);
    });
});

test('a waiting update is told to the menu button through html[data-update-mark] and one event per change', async () => {
    await withIndicator(async ({ env, show }) => {
        const marks = [];
        const prior = globalThis.window.dispatchEvent;
        globalThis.window.dispatchEvent = (event) => { if (event.type === 'ouro:update-mark') marks.push(event.detail.mark); return prior(event); };
        env.doc.documentElement ??= env.el('html');  // the double has no root element of its own
        const mark = () => env.doc.documentElement.dataset.updateMark;
        try {
            await show({ managed: true, available: true, local_changes: 'absent', checked_at: 't0' });
            assert.equal(mark(), 'ok');
            await show({ managed: true, available: true, local_changes: 'present', checked_at: 't0' });
            assert.equal(mark(), 'warn', 'local changes: the caveat\'s amber');
            await show({ managed: true, available: false, checked_at: 't0', update_progress: observed('applying').update_progress });
            assert.equal(mark(), undefined, 'work going on asks nothing of the owner');
            await show({ managed: true, available: false, checked_at: 't0',
                update_progress: { ...refusal, operation_id: 'r', outcome: '', result: 'restart_required', restart_required: true } });
            assert.deepEqual([mark(), env.doc.getElementById('update-pill').parentElement.dataset.tone], ['ok', 'neutral'],
                'a needed restart waits for the owner; its capsule stays neutral (the chosen B)');
            await show({ managed: true, available: false, checked_at: 't0',
                update_progress: { ...refusal, operation_id: 'f', outcome: 'failed', result: 'failed' } });
            assert.equal(mark(), 'error');
            await show({ managed: true, available: false, checked_at: 't0' });
            assert.equal(mark(), undefined);
            assert.deepEqual(marks, ['ok', 'warn', '', 'ok', 'error', ''], 'app.js hears each change once and renames the ☰');
        } finally {
            globalThis.window.dispatchEvent = prior;
        }
    });
});

// The second review of the chosen B (rl-20261209T074055) and wave-3 fixes: a window that cannot show a toast claims
// nothing, an unread status of the same channel and checkout preserves both a live toast and a pending target, a lost
// claim race retires the older toast, each supported channel retains its last verified target at constant size, legacy
// draft record shapes are ignored, and the phone's dot never shows green during a non-terminal local restart wait.
const recordIn = (stored) => {
    const parsed = JSON.parse(stored.get(UPDATE_TOAST_SEEN_KEY) || '{}');
    return { seen: parsed.seen || [], channels: parsed.channels || {} };
};

test('a window whose notice column cannot show claims nothing: a peer\'s claim stands, its own comes once the column is free', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40), shaC = 'c'.repeat(40);
    await withIndicator(async ({ env, show, stored, row }) => {
        const sheet = (id) => env.doc.getElementById(id);
        const release = async () => { globalThis.window.emit('ouro:toast-held', { detail: { held: false } }); await settle(); };
        appendHtml(env.doc.body, '<div aria-modal="true" id="first"></div>');
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'under a blocking surface no toast is mounted');
        assert.equal(stored.has(UPDATE_TOAST_SEEN_KEY), false, 'and the build is not claimed');
        // A window that could show claimed meanwhile; this one, let go, reads the record and stays silent.
        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord([shaA], { development: shaA }));
        sheet('first').remove();
        await release();
        assert.equal(updateToastsIn(env.doc).length, 0, 'a build a peer claimed is not announced by a late window');
        // A build nobody claimed while this window waited: let go, it claims that build once.
        appendHtml(env.doc.body, '<div aria-modal="true" id="again"></div>');
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'a build that arrives under a blocking surface is not claimed');
        sheet('again').remove();
        await release();
        assert.equal(updateToastsIn(env.doc).length, 1, 'released, the waiting window claims the unclaimed build');
        assert.deepEqual(recordIn(stored), { seen: [shaA, shaB], channels: { development: shaB } });
        // The column's own hold (toast.js keeps the page's notices under a sheet) is read the same way.
        const foreign = showToast('Foreign notice', 'warn', { ttl: 0, haptic: false });
        const stack = foreign.parentElement;
        stack.toggleAttribute('data-held', true);
        const toastB = updateToastsIn(env.doc)[0];
        await show(verifiedOffer(shaC, { checked_at: 't3' }));
        assert.equal(updateToastsIn(env.doc)[0], toastB, 'a held column claims nothing: the older toast is neither replaced nor doubled');
        assert.deepEqual(recordIn(stored).seen, [shaA, shaB], 'nothing written for the held column');
        assert.equal(row.querySelector('.update-notice').hidden, false, 'the capsule still says Update');
        stack.toggleAttribute('data-held', false);
        await release();
        assert.equal(updateToastsIn(env.doc).length, 1, 'the column let go claims the build');
        assert.deepEqual(recordIn(stored).seen, [shaA, shaB, shaC]);
        foreign.dispose();
    });
});

test('a read that could not say keeps the confirmed offer\'s toast; one that says ends it; nothing is written or repeated', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40), shaD = 'd'.repeat(40);
    await withIndicator(async ({ env, show, stored }) => {
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        const toastA = updateToastsIn(env.doc)[0];
        assert.ok(toastA, 'the confirmed offer announced');
        const written = stored.get(UPDATE_TOAST_SEEN_KEY);
        // A failed check, a status the server could not read: each leaves the toast standing (with or without the
        // generation's boot_deferred, which by itself says nothing about the offer).
        for (const unread of [{ check_ok: false }, { warnings: ['status_error:index.lock'] },
            { check_ok: false, boot_deferred: true }]) {
            assert.equal(announcementUnread({ ...verifiedOffer(shaA), ...unread }), true);
            await show({ ...verifiedOffer(shaA, { checked_at: 't2' }), ...unread });
            await show({ ...verifiedOffer(shaA, { checked_at: 't2' }), ...unread });
            assert.equal(updateToastsIn(env.doc)[0], toastA, 'a read that could not say removes no toast and adds none');
            assert.equal(updateToastsIn(env.doc).length, 1);
        }
        assert.equal(stored.get(UPDATE_TOAST_SEEN_KEY), written, 'an unread status writes nothing');
        // The same offer confirmed again: the same toast, no second announcement.
        await show(verifiedOffer(shaA, { checked_at: 't3' }));
        assert.equal(updateToastsIn(env.doc)[0], toastA, 'the same build keeps its one toast');
        // A newer verified build replaces it; a read that says the offer is gone ends it.
        await show(verifiedOffer(shaB, { checked_at: 't4' }));
        assert.notEqual(updateToastsIn(env.doc)[0], toastA);
        // A check that says no update ends it, also in a generation whose boot left Update alone (boot_deferred).
        await show({ managed: true, available: false, check_ok: true, checked_at: 't5', boot_deferred: true });
        assert.equal(updateToastsIn(env.doc).length, 0, 'a read that says the offer is gone clears the toast');
        // With nothing standing, an unread status announces nothing; work on the update is a saying read that clears.
        await show({ ...verifiedOffer(shaA, { checked_at: 't6' }), warnings: ['status_error:index.lock'] });
        assert.equal(updateToastsIn(env.doc).length, 0, 'nothing is announced on a read that could not say');
        await show(verifiedOffer(shaD, { checked_at: 't7' }));
        assert.equal(updateToastsIn(env.doc).length, 1);
        assert.equal(announcementUnread({ ...verifiedOffer(shaD), check_ok: false, update_tx: { active: true } }), false,
            'an update at work says, whatever its check');
        await show({ ...verifiedOffer(shaD, { checked_at: 't8' }), check_ok: false, update_tx: { active: true } });
        assert.equal(updateToastsIn(env.doc).length, 0, 'work on the update is no unread state: its toast goes');
    });
});

test('a passive read whose cache could not establish availability keeps the verified offer, live or pending; a read with its own proof ends it (Astra 3)', async () => {
    const shaA = 'a'.repeat(40);
    // The exact passive payload of a cache that could not say (git_ops_updates.py _initial_status + its passive branch),
    // read in a generation whose boot left Update alone; no `checked_at` or `checked_target_sha` of its own.
    const unverified = (extra = {}) => ({ managed: true, check_ok: null, available: false, latest_sha: '',
        warnings: ['official_status_requires_check'], current_sha: '0'.repeat(40), running_sha: '0'.repeat(40),
        current_version: '7.13.4-alpha.0', update_channel: 'development', update_tx: { active: false },
        update_progress: {}, boot_deferred: true, ...extra });
    const checkedA = (at) => verifiedOffer(shaA, { check_ok: true, from_cache: false, warnings: [], checked_at: at,
        boot_deferred: true });
    assert.equal(announceableTarget(unverified()), '', 'by itself it announces nothing');
    // Live: the toast stands through the read, then a cached read that proves itself current ends it.
    await withIndicator(async ({ env, show, stored }) => {
        await show(checkedA('2026-12-10T08:00:00Z'));
        const toastA = updateToastsIn(env.doc)[0];
        assert.ok(toastA, 'the explicit check announced A');
        const written = stored.get(UPDATE_TOAST_SEEN_KEY);
        await show(unverified());
        await show(unverified());
        assert.equal(updateToastsIn(env.doc)[0], toastA, 'a read that could not establish availability keeps A');
        assert.equal(updateToastsIn(env.doc).length, 1);
        assert.equal(stored.get(UPDATE_TOAST_SEEN_KEY), written, 'and writes nothing');
        await show(unverified({ from_cache: true, checked_at: '2026-12-10T09:00:00Z', warnings: [] }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'a cached read with its own stamp that says current ends A');
    });
    // Live: a verified check that says no update ends A.
    await withIndicator(async ({ env, show }) => {
        await show(checkedA('2026-12-10T08:00:00Z'));
        await show(unverified());
        assert.equal(updateToastsIn(env.doc).length, 1);
        await show(unverified({ check_ok: true, checked_at: '2026-12-10T09:00:00Z', warnings: [] }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'a completed check with no update ends A');
    });
    // Live: the same unproven read of another channel is that channel's own first reading and ends A.
    await withIndicator(async ({ env, show }) => {
        await show(checkedA('2026-12-10T08:00:00Z'));
        await show(unverified({ update_channel: 'stable' }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'another channel\'s read ends the old channel\'s toast');
    });
    // Pending under a dialog: the unproven read keeps the pending A, which is claimed once the dialog closes.
    await withIndicator(async ({ env, show, stored }) => {
        const release = async () => { globalThis.window.emit('ouro:toast-held', { detail: { held: false } }); await settle(); };
        appendHtml(env.doc.body, '<div aria-modal="true" id="sheet"></div>');
        await show(checkedA('2026-12-10T08:00:00Z'));
        assert.equal(updateToastsIn(env.doc).length, 0, 'under the dialog nothing mounts');
        await show(unverified());
        env.doc.getElementById('sheet').remove();
        await release();
        assert.equal(updateToastsIn(env.doc).length, 1, 'the pending A survived the unproven read and announces');
        assert.deepEqual(recordIn(stored).seen, [shaA]);
    });
    // Pending under a dialog: a verified no-update read retires the pending A for good.
    await withIndicator(async ({ env, show, stored }) => {
        const release = async () => { globalThis.window.emit('ouro:toast-held', { detail: { held: false } }); await settle(); };
        appendHtml(env.doc.body, '<div aria-modal="true" id="sheet"></div>');
        await show(checkedA('2026-12-10T08:00:00Z'));
        await show(unverified({ check_ok: true, checked_at: '2026-12-10T09:00:00Z', warnings: [] }));
        env.doc.getElementById('sheet').remove();
        await release();
        assert.equal(updateToastsIn(env.doc).length, 0, 'a check that said no update leaves nothing to announce');
        assert.equal(stored.has(UPDATE_TOAST_SEEN_KEY), false);
    });
});

// The unread read's own facts never replace a standing verified check: the row keeps the offer, and the reading it
// broadcasts to the other surfaces keeps the check's facts together, so none of them can say "Up to date" over an
// offer that still stands (Neon 1, run-8bb7d3e43305 §1).
test('an after-ready unread GET keeps the verified offer on the row and in its broadcast to every surface', async () => {
    const shaB = 'b'.repeat(40);
    await withIndicator(async ({ env, show, pill }) => {
        const shared = [];
        const priorDispatch = globalThis.window.dispatchEvent;
        globalThis.window.dispatchEvent = (event) => {
            if (event?.type === 'ouro:update-status-read') shared.push(event.detail);
            return priorDispatch(event);
        };
        await show(verifiedOffer(shaB, { checked_at: 't1' }));
        const toastB = updateToastsIn(env.doc)[0];
        assert.ok(toastB, 'the verified offer announced B');
        // The exact passive payload the producer answers when its cache could not say (git_ops_updates.py
        // _initial_status and its passive branch): `available: false` and an empty tip are its defaults, not findings,
        // and it carries no stamps of its own.
        await show({ managed: true, check_ok: null, available: false, latest_sha: '', latest_short_sha: '',
            latest_message: '', latest_version: '', ahead: 0, behind: 0, dirty: false,
            warnings: ['official_status_requires_check'], current_sha: '0'.repeat(40), running_sha: '0'.repeat(40),
            current_version: '7.13.4-alpha.0', update_channel: 'development', update_tx: { active: false },
            update_progress: {} });
        const offer = shared.filter((each) => each?.source === 'row').at(-1);
        assert.ok(offer, 'the row broadcast its merged reading');
        assert.equal(offer.status.available, true, 'the broadcast keeps the check\u2019s own finding, never the read\u2019s defaults');
        assert.equal(offer.status.checked_at, 't1');
        assert.equal(offer.status.checked_target_sha, shaB);
        assert.equal(offer.status.latest_sha, shaB);
        assert.deepEqual([pill().hidden, pill().textContent, pill().dataset.tone || 'ok'], [false, 'Update', 'ok'],
            'the row itself keeps the standing offer');
        assert.match(pill().title, /bbbbbbbb/, 'the capsule still names the checked target');
        assert.equal(updateToastsIn(env.doc)[0], toastB, 'the unread read keeps the live arrival toast');
        assert.equal(updateToastsIn(env.doc).length, 1);
    });
});

test('a Git checkout refusal withdraws the sidebar offer and is shared from both GET and Check', async () => {
    const sha = 'b'.repeat(40);
    const offer = verifiedOffer(sha, { current_version: '7.13.4-alpha.0', checked_at: 't1' });
    const refusal = { ...offer, available: false, safe_to_apply: false, current_sha: '', latest_sha: '',
        checked_at: '', checked_target_sha: '', check_ok: false, from_cache: false, warnings: ['git_checkout_unverified:proof unavailable'] };
    const restored = { ...offer, checked_at: 't4' };
    for (const fromCheck of [false, true]) await withIndicator(async ({ env, show, pill, parts, world }) => {
        const shared = [], dispatch = globalThis.window.dispatchEvent;
        globalThis.window.dispatchEvent = (event) => {
            if (event.type === 'ouro:update-status-read') shared.push(event.detail);
            return dispatch(event);
        };
        await show(offer);
        assert.equal(pill().hidden, false);
        assert.equal(updateToastsIn(env.doc).length, 1);
        const late = updateReadTicket();
        if (fromCheck) {
            // Check is reachable from the plain version, not the green Update capsule. An older GET can disclose
            // another offer while this Check is out, but the Check's own answer must still withdraw it.
            await show({ ...offer, available: false, checked_at: 't2' });
            const earlierGet = updateReadTicket();
            assert.equal(parts().check.hidden, false);
            parts().check.click();
            assert.equal(world.checks.length, 1);
            assert.equal(world.checks[0].selection, 'development');
            globalThis.window.emit('ouro:update-status-read', { detail: { status: { ...offer, checked_at: 't3' }, ticket: earlierGet, source: 'page' } });
            assert.equal(pill().hidden, false, 'the earlier GET disclosed an offer while the Check was pending');
            world.checks[0].resolve(refusal);
            await settle();
        } else await show(refusal);
        const received = shared.at(-1)?.status;
        assert.deepEqual([received?.available, received?.checked_at, received?.check_ok], [false, '', false]);
        assert.equal(pill().hidden, true);
        assert.equal(updateToastsIn(env.doc).length, 0);
        assert.equal(parts().check.hidden, false, 'the install can check again');
        world.status = restored;
        globalThis.window.emit('ouro:update-status-read', { detail: { status: offer, ticket: late, source: 'page' } });
        assert.equal(pill().hidden, true, 'an older read cannot resurrect the offer');
        await show(restored);
        assert.equal(pill().hidden, false, 'a new verified read can restore the offer');
        assert.equal(parts().note.hidden, true);
        globalThis.window.emit('ouro:update-status-read', { detail: { status: refusal, ticket: late, source: 'page' } });
        assert.equal(pill().hidden, false, 'an older refusal cannot invalidate newer evidence');
    });
});

// An ordinary failed check leaves the offer; it does not disprove the checkout that was used to find it.
test('a failed Check answer shared by the Updates page never erases the standing verified offer from the row', async () => {
    const shaB = 'b'.repeat(40);
    await withIndicator(async ({ env, show, pill }) => {
        await show(verifiedOffer(shaB, { check_ok: true, from_cache: false, warnings: [], checked_at: 't1' }));
        const toastB = updateToastsIn(env.doc)[0];
        assert.ok(toastB, 'the completed check announced B');
        // The page's failed explicit Check (the server's answer to a fetch that failed): no stamps, its own defaults, and
        // a live checkout sample that found uncommitted work — the standing offer keeps its finding and wears the caveat.
        globalThis.window.emit('ouro:update-status-read', { detail: { status: {
            managed: true, check_ok: false, available: false, latest_sha: '', behind: 0, dirty: true,
            warnings: ['fetch_error:could not resolve host'], current_sha: '0'.repeat(40),
            running_sha: '0'.repeat(40), current_version: '7.13.4-alpha.0', update_channel: 'development',
            update_tx: { active: false }, update_progress: {},
        }, ticket: updateReadTicket(), source: 'page' } });
        await settle();
        assert.equal(pill().classList.contains('has-local'), true,
            'the shared answer was taken: its live checkout sample reaches the capsule');
        assert.deepEqual([pill().hidden, pill().textContent, pill().dataset.tone || 'warn'], [false, 'Update', 'warn'],
            'a failed check ends no standing offer: the capsule still points at the verified update, caveat and all');
        assert.match(pill().title, /bbbbbbbb/);
        assert.equal(updateToastsIn(env.doc)[0], toastB, 'the failure keeps the live arrival toast standing');
        assert.equal(updateToastsIn(env.doc).length, 1);
    });
});

// The concluded attempt record names its own target: the arrival toast of the very build that failed retires — live
// or still pending — even when the unread read\u2019s empty check fields no longer name the standing target, while a
// genuinely newer verified build\u2019s toast survives the older attempt\u2019s failure (Neon 1 §2).
test('a terminal failure of the very build the toast announces retires it, live or pending, with empty unread check fields', async () => {
    const shaB = 'b'.repeat(40);
    // The page\u2019s failed-check record as it can carry the last good stamp with the failure\u2019s own empty tip
    // (updates.js keeps the last good checked_at beside a failed check): the standing SHA is gone from the read.
    const failedCheckOfB = (target) => ({
        managed: true, check_ok: false, available: false, latest_sha: '', checked_target_sha: '',
        checked_at: 't1', behind: 0, warnings: ['fetch_error:no route to host'], dirty: true,
        current_sha: '0'.repeat(40), running_sha: '0'.repeat(40), current_version: '7.13.4-alpha.0',
        update_channel: 'development', update_tx: { active: false },
        update_progress: { ...refusal, operation_id: 'attempt-b', outcome: 'failed', result: 'failed',
            target_sha: target, restart_required: false, current_generation: true, concluded_by: 'boot' },
    });
    // Live: B\u2019s own toast retires when the attempt for B concludes, whatever the read\u2019s empty fields say.
    await withIndicator(async ({ env, show, pill, close }) => {
        await show(verifiedOffer(shaB, { checked_at: 't1' }));
        assert.equal(updateToastsIn(env.doc).length, 1, 'B announced');
        globalThis.window.emit('ouro:update-status-read', { detail: { status: failedCheckOfB(shaB), ticket: updateReadTicket(), source: 'page' } });
        await settle();
        assert.deepEqual([pill().hidden, pill().textContent, close().hidden], [false, 'Failed', false],
            'the shared answer was taken: the failure\u2019s capsule is what remains');
        assert.equal(updateToastsIn(env.doc).length, 0, 'the failed attempt for its own build retires its toast');
    });
    // Pending under a dialog: the same conclusion ends the waiting announcement before it is ever claimed.
    await withIndicator(async ({ env, show, stored }) => {
        const release = async () => { globalThis.window.emit('ouro:toast-held', { detail: { held: false } }); await settle(); };
        appendHtml(env.doc.body, '<div aria-modal="true" id="sheet"></div>');
        await show(verifiedOffer(shaB, { checked_at: 't1' }));
        assert.equal(updateToastsIn(env.doc).length, 0, 'under the dialog nothing mounts');
        globalThis.window.emit('ouro:update-status-read', { detail: { status: failedCheckOfB(shaB), ticket: updateReadTicket(), source: 'page' } });
        await settle();
        env.doc.getElementById('sheet').remove();
        await release();
        assert.equal(updateToastsIn(env.doc).length, 0, 'the pending arrival of the failed build never claims');
        assert.equal(stored.has(UPDATE_TOAST_SEEN_KEY), false);
    });
});

test('a terminal failure of an older build never retires the newer verified build\u2019s toast, whatever the read names', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    const failedA = { ...refusal, operation_id: 'attempt-a', outcome: 'failed', result: 'failed',
        target_sha: shaA, restart_required: false, current_generation: true, concluded_by: 'boot' };
    await withIndicator(async ({ env, show, pill, close }) => {
        await show({ ...verifiedOffer(shaA, { checked_at: 't1' }), update_progress: failedA });
        assert.equal(updateToastsIn(env.doc).length, 0, 'failed target A never announces');
        await show({ ...verifiedOffer(shaB, { checked_at: 't2' }), update_progress: failedA });
        assert.equal(updateToastsIn(env.doc).length, 1, 'genuinely new verified B announces');
        const toastB = updateToastsIn(env.doc)[0];
        // The same unread failed-check record of A again, its empty fields naming no standing target at all.
        globalThis.window.emit('ouro:update-status-read', { detail: { status: {
            managed: true, check_ok: false, available: false, latest_sha: '', checked_target_sha: '',
            checked_at: 't2', behind: 0, warnings: ['fetch_error:no route to host'], dirty: true,
            current_sha: '0'.repeat(40), running_sha: '0'.repeat(40), current_version: '7.13.4-alpha.0',
            update_channel: 'development', update_tx: { active: false }, update_progress: failedA,
        }, ticket: updateReadTicket(), source: 'page' } });
        await settle();
        assert.equal(updateToastsIn(env.doc)[0], toastB, 'the older attempt\u2019s failure never ends the newer build\u2019s toast');
        assert.equal(updateToastsIn(env.doc).length, 1);
        assert.deepEqual([pill().hidden, pill().textContent, close().hidden], [false, 'Failed', false],
            'the older failure\u2019s capsule is what remains');
        // The shared answer was taken: dismissing the failure returns the capsule to the standing offer of B, its
        // live checkout sample wearing the caveat — an ignored share could show only the held clean offer.
        close().click();
        await settle();
        assert.deepEqual([pill().hidden, pill().textContent, pill().classList.contains('has-local')], [false, 'Update', true],
            'the standing offer of B is what the failure was hiding, caveat and all');
        assert.equal(updateToastsIn(env.doc)[0], toastB, 'B\u2019s own toast still stands');
    });
});

// The concluded attempt's effect is per target (Astra run-1a416c67a6c7): a terminal attempt names one build, and only
// that build's arrival ends. Here the mounted toast is the concluded attempt's own older build while a newer verified
// build waits pending on a hidden page — the mounted toast retires alone, and the pending target, its listeners and its
// unwritten record survive the older attempt's conclusion, so B announces exactly once when the page is seen again.
test('a concluded attempt for the mounted build retires its toast alone; the pending newer build still announces once', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    const failedA = { ...refusal, operation_id: 'attempt-a', outcome: 'failed', result: 'failed',
        target_sha: shaA, restart_required: false, current_generation: true, concluded_by: 'boot' };
    await withIndicator(async ({ env, show, stored, world }) => {
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        const toastA = updateToastsIn(env.doc)[0];
        assert.ok(toastA, 'A announced live');
        // A newer verified B arrives while the page is hidden: its claim waits, the older live toast stands.
        env.doc.hidden = true;
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        assert.equal(updateToastsIn(env.doc)[0], toastA, 'the pending B replaced nothing yet');
        // The unread failed check carrying A's terminal attempt: only A's own mounted toast retires.
        globalThis.window.emit('ouro:update-status-read', { detail: { status: {
            managed: true, check_ok: false, available: false, latest_sha: '', checked_target_sha: '',
            checked_at: 't2', behind: 0, warnings: ['fetch_error:no route to host'], dirty: true,
            current_sha: '0'.repeat(40), running_sha: '0'.repeat(40), current_version: '7.13.4-alpha.0',
            update_channel: 'development', update_tx: { active: false }, update_progress: failedA,
        }, ticket: updateReadTicket(), source: 'page' } });
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 0, 'the attempt for A concluded: A\u2019s own toast retires');
        assert.deepEqual(seenList(stored), [shaA], 'the pending B is still unclaimed');
        const reads = world.reads;
        env.doc.hidden = false;
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 1, 'the pending B survived the older attempt\u2019s conclusion');
        assert.notEqual(updateToastsIn(env.doc)[0], toastA, 'what announced is B, once');
        assert.deepEqual(seenList(stored), [shaA, shaB]);
        assert.equal(world.reads, reads, 'B claimed its waiting announcement without any new status read');
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 1, 'the claimed build never announces twice');
    });
});

// A failed read can still carry a conclusion naming the pending build. That build is never claimed; the read did
// not say whether the mounted build is still offered.
test('a concluded attempt for the pending build ends it unannounced; the mounted older toast stands', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    const failedB = { ...refusal, operation_id: 'attempt-b', outcome: 'failed', result: 'failed',
        target_sha: shaB, restart_required: false, current_generation: true, concluded_by: 'boot' };
    await withIndicator(async ({ env, show, stored }) => {
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        const toastA = updateToastsIn(env.doc)[0];
        assert.ok(toastA, 'A announced live');
        env.doc.hidden = true;
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        assert.equal(updateToastsIn(env.doc).length, 1, 'B waits on the hidden page; the older live toast stands');
        // The failed check carrying B's terminal attempt ends B's standing offer: the pending B ends with it.
        globalThis.window.emit('ouro:update-status-read', { detail: { status: {
            managed: true, check_ok: false, available: false, latest_sha: '', checked_target_sha: '',
            checked_at: 't2', behind: 0, warnings: ['fetch_error:no route to host'], dirty: true,
            current_sha: '0'.repeat(40), running_sha: '0'.repeat(40), current_version: '7.13.4-alpha.0',
            update_channel: 'development', update_tx: { active: false }, update_progress: failedB,
        }, ticket: updateReadTicket(), source: 'page' } });
        await settle();
        assert.equal(updateToastsIn(env.doc)[0], toastA, 'a conclusion of B never retires A\u2019s mounted toast');
        assert.equal(updateToastsIn(env.doc).length, 1);
        assert.deepEqual(seenList(stored), [shaA], 'the concluded pending build is never recorded');
        env.doc.hidden = false;
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(updateToastsIn(env.doc)[0], toastA, 'the ended pending claims nothing on its opportunity');
        assert.equal(updateToastsIn(env.doc).length, 1);
        assert.deepEqual(seenList(stored), [shaA], 'still only A: the concluded pending stays unclaimed');
    });
});

test('losing the claim race to a visible peer retires this window\'s older toast, and focus inside it lands on the capsule', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40), shaC = 'c'.repeat(40);
    await withIndicator(async ({ env, show, stored, idb, pill }) => {
        idb.held = true;
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        await idb.step();
        assert.equal(updateToastsIn(env.doc).length, 1, 'this window claimed A');
        // B arrives here too, but the peer's transaction commits first.
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        assert.equal(idb.queue.length, 1);
        assert.equal(updateToastsIn(env.doc).length, 1, 'the older toast stands while its claim waits');
        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord([shaA, shaB], { development: shaB }));
        const written = stored.get(UPDATE_TOAST_SEEN_KEY);
        updateToastsIn(env.doc)[0].querySelector('.toast-action').focus();
        await idb.step();
        assert.equal(updateToastsIn(env.doc).length, 0, 'the peer announced B: A\'s stale toast leaves this window');
        assert.equal(stored.get(UPDATE_TOAST_SEEN_KEY), written, 'the loser writes nothing');
        assert.equal(env.doc.activeElement, pill(), 'focus that stood in the retired toast lands on the offer\'s capsule');
        // Another read of the same claimed build adds nothing and starts no transaction; a third build is claimed here.
        await show(verifiedOffer(shaB, { checked_at: 't3' }));
        assert.deepEqual([updateToastsIn(env.doc).length, idb.queue.length], [0, 0]);
        await show(verifiedOffer(shaC, { checked_at: 't4' }));
        await idb.step();
        assert.equal(updateToastsIn(env.doc).length, 1, 'the next unclaimed build announces here');
        assert.deepEqual(recordIn(stored).seen, [shaA, shaB, shaC]);
    });
});

test('a channel association is written only inside the record\'s transaction, on its own read, and never for a target or channel left behind (Astra 2)', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40), shaC = 'c'.repeat(40);
    await withIndicator(async ({ env, show, stored, idb, dispose }) => {
        idb.held = true;
        const queued = idb.queue, step = idb.step;
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        await step();
        assert.deepEqual(recordIn(stored), { seen: [shaA], channels: { development: shaA } });
        // The same live build offered by QA: the association waits for its transaction (a peer may be appending).
        const before = idb.writes;
        await show(verifiedOffer(shaA, { update_channel: 'qa', checked_at: 't2' }));
        await show(verifiedOffer(shaA, { update_channel: 'qa', checked_at: 't2a' }));
        assert.equal(idb.writes, before, 'no write outside the transaction');
        assert.equal(queued.length, 1, 'the association waits for its transaction, asked once however often it is read');
        // Meanwhile the peer's transaction appends B; the association reads after it commits, so B survives.
        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord([shaA, shaB], { development: shaA }));
        await step();
        assert.deepEqual(recordIn(stored), { seen: [shaA, shaB], channels: { development: shaA, qa: shaA } },
            'the peer\'s append stands beside the association');
        // An association whose target the window left before its transaction ran is dropped.
        await show(verifiedOffer(shaA, { update_channel: 'stable', latest_version: '7.14.0', checked_at: 't3' }));
        await show(verifiedOffer(shaC, { checked_at: 't4' }));
        assert.equal(queued.length, 2);
        await step();
        assert.equal(recordIn(stored).channels.stable, undefined, 'a stale association writes nothing');
        await step();
        assert.deepEqual(recordIn(stored).seen, [shaA, shaB, shaC], 'the current build is claimed');
        // Back on Stable with A: the dropped association was never taken as written, so it is asked again and lands.
        await show(verifiedOffer(shaA, { update_channel: 'stable', latest_version: '7.14.0', checked_at: 't4c' }));
        assert.equal(queued.length, 1, 'a dropped association is asked again on return');
        await step();
        assert.equal(recordIn(stored).channels.stable, shaA, 'and the return writes it');
        // A new build whose claim waits while the same build becomes wanted on another channel: the claim, run in
        // its transaction, records the channel the window wants then, not the one it was asked on.
        const shaD = 'd'.repeat(40);
        await show(verifiedOffer(shaD, { checked_at: 't4a' }));
        await show(verifiedOffer(shaD, { update_channel: 'qa', checked_at: 't4b' }));
        assert.equal(queued.length, 1, 'one claim waits for its transaction');
        await step();
        assert.equal(recordIn(stored).channels.qa, shaD, 'the claim names the live channel');
        assert.equal(recordIn(stored).channels.development, shaC, 'the channel left behind keeps its own build');
        assert.equal(updateToastsIn(env.doc).length, 1);
        // One pending at dispose writes nothing either.
        await show(verifiedOffer(shaC, { update_channel: 'qa', checked_at: 't5' }));
        assert.equal(queued.length, 1);
        const settled = stored.get(UPDATE_TOAST_SEEN_KEY);
        dispose();
        await step();
        assert.equal(stored.get(UPDATE_TOAST_SEEN_KEY), settled, 'a disposed window writes nothing');
    });
});

test('a toast retired by an Apply begun elsewhere hands a held focus to the row after it is painted (Astra 4)', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    await withIndicator(async ({ env, show, pill, settings }) => {
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        const toast = updateToastsIn(env.doc)[0];
        toast.querySelector('.toast-action').focus();
        assert.equal(env.doc.activeElement, toast.querySelector('.toast-action'));
        await show({ ...verifiedOffer(shaA, { checked_at: 't2' }), update_tx: { active: true, phase: 'applying' },
            update_progress: { operation_id: 'op-1', generation: 'g', current_generation: true, active: true, stage: 'applying' } });
        assert.equal(updateToastsIn(env.doc).length, 0, 'work on the update retires the arrival');
        assert.equal(env.doc.activeElement, pill(), 'the keyboard reader lands on the capsule that now says Updating…');
        assert.equal(pill().hidden, false);
        // Focus that stood elsewhere is left alone when the next build's toast is retired the same way.
        await show({ managed: true, available: false, check_ok: true, checked_at: 't3' });
        await show(verifiedOffer(shaB, { checked_at: 't4' }));
        assert.equal(updateToastsIn(env.doc).length, 1);
        settings.focus();
        await show({ ...verifiedOffer(shaB, { checked_at: 't5' }), update_tx: { active: true, phase: 'applying' },
            update_progress: { operation_id: 'op-2', generation: 'g', current_generation: true, active: true, stage: 'applying' } });
        assert.equal(updateToastsIn(env.doc).length, 0);
        assert.equal(env.doc.activeElement, settings, 'unrelated focus stays where the reader left it');
    });
});

test('each supported channel retains its last verified target at constant size and drops draft record formats (C2, C3)', async () => {
    const shaA = 'a'.repeat(40);
    const shared = new Map();
    await withIndicator(async ({ env, show, idb }) => {
        let announcements = 0;
        const stamp = (minute) => new Date(Date.UTC(2026, 11, 10, 0, minute)).toISOString();
        const observe = async (status) => {
            const before = updateToastsIn(env.doc)[0] || null;
            await show(status);
            const after = updateToastsIn(env.doc)[0] || null;
            if (after && after !== before) announcements += 1;
        };
        // QA A -> Stable A -> 33 Development builds -> unchanged Stable A: 34 announcements for 34 distinct builds.
        await observe(verifiedOffer(shaA, { update_channel: 'qa', latest_version: '7.14.0', checked_at: stamp(0) }));
        assert.deepEqual(recordIn(shared), { seen: [shaA], channels: { qa: shaA } });
        await observe(verifiedOffer(shaA, { update_channel: 'stable', latest_version: '7.14.0', checked_at: stamp(1) }));
        assert.equal(announcements, 1, 'Stable offering the already-seen QA build announces nothing new');
        assert.deepEqual(recordIn(shared), { seen: [shaA], channels: { qa: shaA, stable: shaA } },
            'but records Stable as offering that already-seen target');
        for (let i = 0; i < 33; i += 1) {
            await observe(verifiedOffer(`${i.toString(16).padStart(8, '0')}${'f'.repeat(32)}`, { checked_at: stamp(i + 2) }));
        }
        assert.equal(announcements, 34, '34 distinct builds produce 34 announcements');
        const stored = recordIn(shared);
        assert.equal(stored.seen.length, 32, 'the seen list stays bounded');
        assert.equal(stored.seen.includes(shaA), false, 'A left the bounded seen list');
        assert.equal(Object.keys(stored.channels).length, 3, 'per-channel map stays constant size');
        assert.equal(stored.channels.stable, shaA);
        const before = [idb.writes, idb.transactions];
        await observe(verifiedOffer(shaA, { update_channel: 'stable', latest_version: '7.14.0', checked_at: stamp(50) }));
        assert.equal(announcements, 34, 'returning to unchanged Stable A announces nothing new');
        assert.equal(updateToastsIn(env.doc).length, 0);
        assert.deepEqual([idb.writes, idb.transactions], before, 'and is neither written nor read again');
    }, { stored: shared });
    // C3: readSeenRecord accepts only the current { seen, channels } shape; any other stored value reads as nothing.
    for (const foreign of [shaA, JSON.stringify([shaA]), JSON.stringify({ seen: [shaA] }), JSON.stringify({ seen: [shaA], stable: shaA })]) {
        const storage = new Map([[UPDATE_TOAST_SEEN_KEY, foreign]]);
        await withIndicator(async ({ env, show }) => {
            await show(verifiedOffer(shaA, { update_channel: 'stable', checked_at: '2026-12-10T01:00:00Z' }));
            assert.equal(updateToastsIn(env.doc).length, 1, `foreign shape ${foreign} is ignored`);
            assert.deepEqual(recordIn(storage), { seen: [shaA], channels: { stable: shaA } });
        }, { stored: storage });
    }
});

test('a hidden or modal-held pending SHA survives same-channel same-checkout status_error and retires on authoritative change (C1)', async () => {
    const shaA = 'a'.repeat(40);
    // 1. Hidden page learns A, receives same-checkout status_error, then becomes visible -> still announces A.
    await withIndicator(async ({ env, show, stored }) => {
        env.doc.hidden = true;
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        assert.equal(updateToastsIn(env.doc).length, 0);
        await show({ ...verifiedOffer(shaA, { checked_at: 't2' }), warnings: ['status_error:index.lock'] });
        assert.equal(stored.has(UPDATE_TOAST_SEEN_KEY), false);
        env.doc.hidden = false;
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 1, 'pending SHA survived same-checkout status_error');
        assert.deepEqual(seenList(stored), [shaA]);
    });
    // 2. Modal-held page learns A, receives same-checkout status_error, then modal closes -> still announces A.
    await withIndicator(async ({ env, show, stored }) => {
        appendHtml(env.doc.body, '<div aria-modal="true" id="modal-c1"></div>');
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        await show({ ...verifiedOffer(shaA, { checked_at: 't2' }), warnings: ['status_error:index.lock'] });
        env.doc.getElementById('modal-c1').remove();
        globalThis.window.emit('ouro:toast-held', { detail: { held: false } });
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 1, 'pending SHA and modal listener survived same-checkout status_error');
        assert.deepEqual(seenList(stored), [shaA]);
    });
    // 3. Channel or checkout change on status_error retires the pending SHA.
    await withIndicator(async ({ env, show }) => {
        env.doc.hidden = true;
        await show(verifiedOffer(shaA, { checked_at: 't1', update_channel: 'development', current_sha: '0'.repeat(40) }));
        await show({ managed: true, available: false, update_channel: 'stable', current_sha: '0'.repeat(40), warnings: ['status_error:index.lock'] });
        env.doc.hidden = false;
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 0, 'channel change retired the pending SHA');
    });
    await withIndicator(async ({ env, show }) => {
        env.doc.hidden = true;
        await show(verifiedOffer(shaA, { checked_at: 't1', current_sha: '0'.repeat(40) }));
        await show({ managed: true, available: false, update_channel: 'development', current_sha: '1'.repeat(40), warnings: ['status_error:index.lock'] });
        env.doc.hidden = false;
        env.doc.emit('visibilitychange');
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 0, 'checkout HEAD change retired the pending SHA');
    });
});

test('an unread read keeps the standing arrival only where the install still offers it and the attempt side is at rest (Astra+Neon 5)', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40);
    // The passive first read of an install that offers no in-app update (the unverified shape of Astra 3), each with
    // the flag the install itself states: an unmanaged checkout, an organization-managed deployment, and managed
    // updates this checkout cannot offer.
    const unoffered = (flags = {}) => ({ managed: true, available: false, check_ok: null, latest_sha: '', from_cache: false,
        warnings: ['official_status_requires_check'], current_sha: '0'.repeat(40), running_sha: '0'.repeat(40),
        current_version: '7.13.4-alpha.0', update_channel: 'development', update_tx: { active: false },
        update_progress: {}, boot_deferred: true, ...flags });
    // A status the server could not read (a failed Check's aftermath included), carrying one attempt state that says
    // for itself over the build the row still holds verified.
    const couldNotSay = (progress) => ({ ...verifiedOffer(shaB, { checked_at: 't2' }),
        warnings: ['status_error:index.lock'], update_progress: progress });
    const failedOver = (sha) => ({ operation_id: sha ? 'op-failed-known' : 'op-failed-unknown', active: false,
        result: 'failed', outcome: 'failed', current_generation: true, ...(sha ? { target_sha: sha } : {}) });
    const saying = [
        ['an unmanaged checkout', unoffered({ managed: false })],
        ['an unmanaged checkout with an older attempt', unoffered({ managed: false, update_progress: failedOver(shaA) })],
        ['a successful check with no update and an older attempt', { ...verifiedOffer(shaB, { checked_at: 't2' }),
            check_ok: true, from_cache: false, available: false, latest_sha: '', checked_target_sha: '',
            behind: 0, warnings: [], update_progress: failedOver(shaA) }],
        ['an organization-managed deployment', unoffered({ managed_by_deployment: true })],
        ['managed updates unavailable', unoffered({ warnings: ['official_status_requires_check', 'managed_updates_unavailable'] })],
        ['a restart this generation owes', couldNotSay({ operation_id: 'op-restart-owed', active: false, stage: 'checking',
            result: 'restart_required', restart_required: true, current_generation: true })],
        ['a later server\'s confirmation wait', couldNotSay({ operation_id: 'op-confirming', active: false, stage: 'checking',
            current_generation: false })],
        ['a concluded attempt over that very build', couldNotSay(failedOver(shaB))],
        ['a shown conclusion whose target is unknown', couldNotSay(failedOver(''))],
    ];
    // Live and pending alike: each saying state retires the arrival a read that could not say used to keep.
    for (const [label, shape] of saying) {
        await withIndicator(async ({ env, show }) => {
            await show(verifiedOffer(shaB, { checked_at: 't1' }));
            assert.equal(updateToastsIn(env.doc).length, 1, `${label}: the verified build first announced`);
            await show(shape);
            assert.equal(updateToastsIn(env.doc).length, 0, `${label}: retires the live toast`);
        });
        await withIndicator(async ({ env, show }) => {
            env.doc.hidden = true;
            await show(verifiedOffer(shaB, { checked_at: 't1' }));
            await show(shape);
            env.doc.hidden = false;
            env.doc.emit('visibilitychange');
            await settle();
            assert.equal(updateToastsIn(env.doc).length, 0, `${label}: retires the pending arrival a hidden page held`);
        });
    }
    // A failed Check left the read unread; the page's own Restore/Restart/Apply then owes its restart — the toast goes.
    await withIndicator(async ({ env, show }) => {
        const prior = globalThis.window.dispatchEvent;
        globalThis.window.dispatchEvent = (event) => globalThis.window.emit(event.type, { detail: event.detail });
        try {
            await show(verifiedOffer(shaB, { checked_at: 't1' }));
            await show(couldNotSay({}));
            assert.equal(updateToastsIn(env.doc).length, 1, 'the transient unread read alone still keeps the toast');
            shareLocalRestart({ state: 'restart_needed', headline: 'Restart needed', hint: 'Restart Ouroboros.' }, 'restart_needed');
            await settle();
            assert.equal(updateToastsIn(env.doc).length, 0, 'the page\'s own owed restart retires it');
        } finally {
            globalThis.window.dispatchEvent = prior;
        }
    });
    // A dismissed conclusion over that very build does not resurrect the arrival it ended.
    await withIndicator(async ({ env, show }) => {
        await show(verifiedOffer(shaB, { checked_at: 't1' }));
        dismissUpdateAttempt('op-failed-known');
        await show(couldNotSay(failedOver(shaB)));
        assert.equal(updateToastsIn(env.doc).length, 0, 'a dismissed failed attempt for that build still retires it');
    });
    // Positive controls. A transient unread of a managed checkout at rest keeps the standing arrival…
    await withIndicator(async ({ env, show }) => {
        await show(verifiedOffer(shaB, { checked_at: 't1' }));
        await show(couldNotSay({}));
        assert.equal(updateToastsIn(env.doc).length, 1, 'a read that could not say, of a managed checkout at rest, keeps it');
    });
    // …and so does one that arrives while an older distinct failure is displayed (its own word is the pill's).
    await withIndicator(async ({ env, show, pill }) => {
        const failedA = failedOver(shaA);
        await show({ ...verifiedOffer(shaB, { checked_at: 't1' }), update_progress: failedA });
        assert.deepEqual([pill().textContent, updateToastsIn(env.doc).length], ['Failed', 1],
            'the distinct failure shows while its newer build\'s toast stands');
        await show(couldNotSay(failedA));
        assert.equal(updateToastsIn(env.doc).length, 1, 'an unread read keeps the distinct build\'s standing arrival');
    });
    // The one decision, read directly: unread keeps, each saying state ends, a verified build still announces.
    const idle = { ...verifiedOffer(shaB), warnings: ['status_error:index.lock'] };
    assert.equal(arrivalReading(idle, null, false).keepsOffer, true, 'a managed checkout at rest keeps it');
    assert.equal(arrivalReading({ ...idle, managed: false }, null, false).keepsOffer, false, 'an unmanaged checkout ends it');
    assert.equal(arrivalReading(idle, updateAttemptView(failedOver('')), true).keepsOffer, false,
        'a shown conclusion of unknown target ends the standing arrival');
    assert.equal(arrivalReading(verifiedOffer(shaB), null, false).target, shaB, 'a verified build still announces');
    // An explicit Check of a boot-deferred generation (a Colab install's own press) still announces its fresh target.
    await withIndicator(async ({ env, show }) => {
        await show({ managed: true, available: true, check_ok: true, checked_at: 't9', checked_target_sha: shaB,
            latest_sha: shaB, latest_version: '7.13.4-alpha.0', current_sha: '0'.repeat(40), running_sha: '0'.repeat(40),
            current_version: '7.13.4-alpha.0', behind: 1, boot_deferred: true, update_tx: { active: false },
            update_progress: {}, update_channel: 'development', warnings: [] });
        assert.equal(updateToastsIn(env.doc).length, 1, 'a boot-deferred generation\'s explicit check announces');
    });
});

test('the closed-menu dot never turns green while a non-terminal local restart wait is shown (C5)', async () => {
    const shaB = 'b'.repeat(40);
    await withIndicator(async ({ env, show, pill }) => {
        env.doc.documentElement ??= env.el('html');
        globalThis.window.dispatchEvent = (event) => globalThis.window.emit(event.type, { detail: event.detail });
        const mark = () => env.doc.documentElement.dataset.updateMark;
        await show(verifiedOffer(shaB, { checked_at: 't1' }));
        assert.equal(mark(), 'ok');
        shareLocalRestart({ state: 'restarting', headline: 'Restarting…', hint: '' }, 'restarting');
        await settle();
        assert.deepEqual([pill().textContent, mark()], ['Updating…', undefined],
            'non-terminal localRestart.wait suppresses the green closed-menu dot even while latest.available is true');
        shareLocalRestart({ state: 'restart_needed', headline: 'Restart needed', hint: '' }, 'restart_needed');
        await settle();
        assert.deepEqual([pill().textContent, mark()], ['Restart', 'ok'],
            'an owed restart still surfaces the green dot because the owner must act');
        shareLocalRestart(null, '');
        await settle();
        assert.deepEqual([pill().textContent, mark()], ['Update', 'ok']);
    });
});

test('local restart wait keeps Updating… and no dot over retained applied, restart_required and dismissed failed, yielding only to a live current-generation stage', async () => {
    const shaB = 'b'.repeat(40);
    await withIndicator(async ({ env, show, pill }) => {
        env.doc.documentElement ??= env.el('html');
        globalThis.window.dispatchEvent = (event) => globalThis.window.emit(event.type, { detail: event.detail });
        const mark = () => env.doc.documentElement.dataset.updateMark;

        // 1. Retained historical applied attempt + available offer: wait beats it.
        await show(verifiedOffer(shaB, {
            checked_at: 't1',
            update_progress: {
                operation_id: 'prev-applied-1', generation: 'gen-0', current_generation: false,
                active: false, result: 'applied', outcome: 'applied', concluded_by: 'boot',
                base_sha: '1'.repeat(40), target_sha: '0'.repeat(40),
            },
        }));
        assert.deepEqual([pill().textContent, mark()], ['Update', 'ok']);
        shareLocalRestart({ state: 'restarting', headline: 'Restarting the server…', hint: '' }, 'restarting');
        await settle();
        assert.deepEqual([pill().textContent, mark()], ['Updating…', undefined],
            'retained applied progress must not override local restart wait');
        shareLocalRestart(null, '');
        await settle();

        // 2. Current-generation restart_required -> owner presses Restart now (wait: true): wait beats pre-restart record.
        await show({
            managed: true, available: false, checked_at: 't2',
            update_progress: {
                operation_id: 'curr-restart-req', generation: 'gen-1', current_generation: true,
                active: false, stage: 'checking', result: 'restart_required', restart_required: true,
            },
        });
        assert.deepEqual([pill().textContent, mark()], ['Restart', 'ok']);
        shareLocalRestart({ state: 'restarting', headline: 'Restarting the server…', hint: '' }, 'restarting');
        await settle();
        assert.deepEqual([pill().textContent, mark()], ['Updating…', undefined],
            'pre-restart restart_required must not override local restart wait or keep the green dot');
        shareLocalRestart(null, '');
        await settle();

        // 3. Dismissed failed attempt + available offer: wait beats it.
        dismissUpdateAttempt('dismissed-fail-1');
        await settle();
        await show(verifiedOffer(shaB, {
            checked_at: 't3',
            update_progress: {
                operation_id: 'dismissed-fail-1', generation: 'gen-1', current_generation: true,
                active: false, result: 'failed', outcome: 'failed', target_sha: 'a'.repeat(40),
            },
        }));
        shareLocalRestart({ state: 'restarting', headline: 'Restarting the server…', hint: '' }, 'restarting');
        await settle();
        assert.deepEqual([pill().textContent, mark()], ['Updating…', undefined],
            'dismissed failed attempt must not override local restart wait');

        // 4. Live current-generation stage (e.g. rolling_back or restart_requested) still takes precedence, with no dot.
        await show(verifiedOffer(shaB, {
            checked_at: 't4',
            update_progress: {
                operation_id: 'live-stage-1', generation: 'gen-1', current_generation: true,
                active: true, stage: 'rolling_back', started_at: '2026-12-09T04:05:00Z',
            },
        }));
        assert.deepEqual([pill().textContent, mark()], ['Restoring…', undefined],
            'live active current-generation stage still overrides local restart wait');
        await show(verifiedOffer(shaB, {
            checked_at: 't5',
            update_progress: {
                operation_id: 'live-restart-1', generation: 'gen-1', current_generation: true,
                active: false, stage: 'restart_requested', result: 'restart_requested',
                started_at: '2026-12-09T04:06:00Z',
            },
        }));
        assert.deepEqual([pill().textContent, pill().title, mark()], ['Updating…', 'Restart requested…', undefined],
            'server restart_requested of the current generation takes precedence without a dot');
        shareLocalRestart(null, '');
        await settle();
    });
});

test('the menu button\'s dot: a failure keeps its red, an old uncertain attempt\'s capsule leaves a confirmed offer green', async () => {
    const shaB = 'b'.repeat(40);
    await withIndicator(async ({ env, show, pill }) => {
        env.doc.documentElement ??= env.el('html');
        const mark = () => env.doc.documentElement.dataset.updateMark;
        const unclear = { ...refusal, operation_id: 'unclear-1', outcome: 'unknown', reason: 'no_completion_record', work_stop: '', blockers: [] };
        await show({ managed: true, available: false, checked_at: 't1', update_progress: unclear });
        assert.deepEqual([pill().textContent, mark()], ['Unclear', undefined], 'nothing on offer behind it: the dot says nothing');
        await show({ ...verifiedOffer(shaB, { checked_at: 't2' }), update_progress: unclear });
        assert.deepEqual([pill().textContent, mark()], ['Unclear', 'ok'], 'the capsule keeps the attempt; the dot says an update waits');
        const failed = { ...refusal, operation_id: 'failed-1', outcome: 'failed', result: 'failed', target_sha: 'a'.repeat(40) };
        await show({ ...verifiedOffer(shaB, { checked_at: 't3' }), update_progress: failed });
        assert.deepEqual([pill().textContent, mark()], ['Failed', 'error'], 'a real failure keeps the dot red');
        await show({ managed: true, available: false, checked_at: 't4', update_progress: applied });
        assert.equal(mark(), undefined);
    });
});

test('an earlier pending claim checks live wantedTarget and disposal before yielding or clearing a newer claim', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40), shaC = 'c'.repeat(40), shaD = 'd'.repeat(40), shaE = 'e'.repeat(40);
    await withIndicator(async ({ env, show, stored, idb, dispose, settings }) => {
        idb.held = true;
        // 1. A's transaction waits while wantedTarget advances to B: A's late decision never clears claimingTarget for B.
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        assert.equal(idb.queue.length, 2);
        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord([shaA], { development: shaA }));
        await idb.step();
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        assert.equal(idb.queue.length, 1, 'a stale decision for A did not clear B\'s pending claimingTarget');
        await idb.step();
        assert.equal(updateToastsIn(env.doc).length, 1, 'B announces once its own transaction runs');
        assert.deepEqual(recordIn(stored).seen, [shaA, shaB]);

        // 2. C's transaction ends (aborted before its read) after newer D has mounted: C's fallback never retires D.
        await show(verifiedOffer(shaC, { checked_at: 't3' }));
        await show(verifiedOffer(shaD, { checked_at: 't4' }));
        const [txC, txD] = idb.queue.splice(0);
        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord([shaA, shaB, shaC], { development: shaC }));
        txD.run();
        await settle();
        const toastD = updateToastsIn(env.doc)[0];
        assert.ok(toastD, 'newer D is the live arrival toast');
        txC.abort();
        await settle();
        assert.equal(updateToastsIn(env.doc)[0], toastD, 'C\'s stale fallback never retires D via yieldToClaimed');

        // 3. Disposing while a peer-claimed target E waits on its transaction never re-creates #update-pill or moves focus.
        await show(verifiedOffer(shaE, { checked_at: 't5' }));
        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord([shaA, shaB, shaC, shaD, shaE], { development: shaE }));
        settings.focus();
        dispose();
        assert.equal(env.doc.getElementById('update-pill'), null);
        await idb.step();
        assert.equal(env.doc.getElementById('update-pill'), null, 'disposed announcement never remounts #update-pill');
        assert.equal(env.doc.activeElement, settings, 'disposed announcement never moves focus');
    });
});

test('an ordinary page notice survives deferred update holds, peer yield, replacement, clearance, and disposal', async () => {
    const shaA = 'a'.repeat(40), shaB = 'b'.repeat(40), shaC = 'c'.repeat(40), shaD = 'd'.repeat(40);
    await withIndicator(async ({ env, show, stored, dispose }) => {
        const ordinary = showToast('Saved.', 'ok', { ttl: 0, haptic: false });
        const allToasts = () => [...env.doc.querySelectorAll('#toast-stack .toast:not(.is-hiding)')];
        appendHtml(env.doc.body, '<div aria-modal="true" id="hold-sheet"></div>');
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        assert.deepEqual([updateToastsIn(env.doc).length, allToasts()], [0, [ordinary]]);

        env.doc.getElementById('hold-sheet').remove();
        globalThis.window.emit('ouro:toast-held', { detail: { held: false } });
        await settle();
        assert.equal(updateToastsIn(env.doc).length, 1);
        assert.equal(ordinary.isConnected, true, 'ordinary notice survives deferred release');

        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        assert.equal(updateToastsIn(env.doc).length, 1);
        assert.equal(ordinary.isConnected, true, 'ordinary notice survives build replacement');

        stored.set(UPDATE_TOAST_SEEN_KEY, seenRecord([shaA, shaB, shaC], { development: shaC }));
        await show(verifiedOffer(shaC, { checked_at: 't3' }));
        assert.deepEqual([updateToastsIn(env.doc).length, allToasts()], [0, [ordinary]], 'peer yield retires only the update toast');

        await show(verifiedOffer(shaD, { checked_at: 't4' }));
        assert.equal(updateToastsIn(env.doc).length, 1);
        await show({ managed: true, available: false, checked_at: 't5' });
        assert.deepEqual([updateToastsIn(env.doc).length, allToasts()], [0, [ordinary]], 'offer clearance keeps ordinary notice');

        await show(verifiedOffer('f'.repeat(40), { checked_at: 't6' }));
        assert.equal(updateToastsIn(env.doc).length, 1);
        dispose();
        assert.deepEqual([updateToastsIn(env.doc).length, allToasts()], [0, [ordinary]], 'controller disposal keeps ordinary notice');
        ordinary.dispose();
    });
});

// The open Updates page and the arrival's record (#5441). The page's word is given by hand here: the real page says it,
// under both lists, in update_read_order.test.js.
const pageShows = (target) => updatesPageShows({ offer: () => ({ target, channel: 'development' }), measure: () => ({ visible: true }), watch() {} });
const pageOffersNothing = () => updatesPageShows({ offer: () => ({}), watch() {} });
const pageLeft = () => updatesPageShows(null);

test('an offer the Updates page showed is taken before the claims still waiting, though the page is left first: no toast here, after a reload or in another window', async () => {
    const [shaA, shaB, shaC] = ['a', 'b', 'c'].map((letter) => letter.repeat(40));
    const stored = new Map();
    await withIndicator(async ({ env, show, idb }) => {
        idb.held = true;
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        assert.equal(idb.queue.length, 2, 'the claims of the build before and of this one wait for their transactions');
        pageShows(shaB);
        pageLeft();
        await settle();
        while (idb.queue.length) await idb.step();
        assert.equal(updateToastsIn(env.doc).length, 0);
        assert.deepEqual(recordIn(stored), { seen: [shaB], channels: { development: shaB } }, 'only the build that was shown');
    }, { stored });
    await withIndicator(async ({ env, show, idb }) => {
        await show(verifiedOffer(shaB, { checked_at: 't3' }));
        assert.deepEqual([updateToastsIn(env.doc).length, idb.writes], [0, 0]);
        await show(verifiedOffer(shaC, { checked_at: 't4' }));
        assert.equal(updateToastsIn(env.doc).length, 1, 'the next build has its own');
    }, { stored });
});

test('a shown build survives a waiting claim reading all 32 older builds, on the same channel or after switching back', async () => {
    const [shaB, shaC, shaS] = ['b', 'c', '5'].map((letter) => letter.repeat(40));
    const old = Array.from({ length: 32 }, (_, i) => i.toString(16).padStart(40, '0'));
    for (const changedChannel of [false, true]) {
        const stored = new Map([[UPDATE_TOAST_SEEN_KEY, seenRecord(old, { development: old.at(-1) })]]);
        await withIndicator(async ({ env, show, idb }) => {
            const toasts = () => updateToastsIn(env.doc).length;
            idb.held = true;
            await show(verifiedOffer(changedChannel ? shaS : shaB, { update_channel: changedChannel ? 'stable' : 'development', checked_at: 't1' }));
            pageShows(shaB);
            pageLeft();
            await settle();
            assert.equal(idb.queue.length, 2, 'the toast claim reads before the page recording can write');
            await idb.step();
            assert.equal(toasts(), changedChannel ? 1 : 0, 'only a build the page did not show may announce');
            const before = [idb.transactions, idb.writes];
            await show(verifiedOffer(shaB, { checked_at: 't2' }));
            assert.deepEqual([toasts(), idb.transactions, idb.writes], [0, ...before], 'the local Development association held without another read');
            await idb.step();
            assert.deepEqual(recordIn(stored), changedChannel
                ? { seen: [...old.slice(2), shaS, shaB], channels: { development: shaB, stable: shaS } }
                : { seen: [...old.slice(1), shaB], channels: { development: shaB } });
            idb.held = false;
            for (const [at, sha] of old.entries()) {
                await show(verifiedOffer(sha, { checked_at: `t3-${String(at).padStart(2, '0')}` }));
                assert.equal(toasts(), 0, `previous build ${at + 1} stays quiet`);
            }
            await show(verifiedOffer(shaC, { checked_at: 't4' }));
            assert.equal(toasts(), 1, 'a new build still announces');
        }, { stored });
    }
});

test('over the open Updates page no arrival toast stands or mounts: a held focus lands on the capsule, and a build the page did not show is still due after it', async () => {
    const [shaA, shaB, shaC] = ['a', 'b', 'c'].map((letter) => letter.repeat(40));
    await withIndicator(async ({ env, show, pill, settings, stored, idb, dispose }) => {
        const toasts = () => updateToastsIn(env.doc).length;
        await show(verifiedOffer(shaA, { checked_at: 't1' }));
        updateToastsIn(env.doc)[0].querySelector('.toast-action').focus();
        pageOffersNothing();
        await settle();
        assert.equal(toasts(), 0);
        assert.equal(env.doc.activeElement, pill());
        // B's claim is asked in Main and decided over the page while that still loads: nothing is shown or recorded.
        pageLeft();
        idb.held = true;
        await show(verifiedOffer(shaB, { checked_at: 't2' }));
        pageOffersNothing();
        await idb.step();
        assert.deepEqual([toasts(), recordIn(stored).seen, idb.queue.length], [0, [shaA], 0]);
        pageLeft();
        await settle();
        await idb.step();
        assert.deepEqual([toasts(), recordIn(stored).seen], [1, [shaA, shaB]], 'asked again once the page is left');
        settings.focus();
        pageShows(shaB);
        await settle();
        assert.deepEqual([toasts(), idb.queue.length], [0, 0], 'a build already announced is not written again');
        assert.equal(env.doc.activeElement, settings, 'focus elsewhere is left alone');
        dispose();
        pageShows(shaC);
        await settle();
        assert.equal(idb.queue.length, 0, 'a disposed row hears nothing');
    });
});

test('an offer the Updates page painted under a blocking surface is recorded at that surface\'s end, though the row itself waits for nothing; a column held for want of room hides nothing of the page', async () => {
    const [shaA, shaB] = ['a', 'b'].map((letter) => letter.repeat(40));
    await withIndicator(async ({ env, stored }) => {
        env.doc.documentElement = env.el('html');
        appendHtml(env.doc.body, '<div aria-modal="true" id="question"></div>');
        const question = env.doc.getElementById('question');
        let sight, measures = 0;
        const page = {
            offer: () => ({ target: shaA, channel: 'development' }),
            measure: () => { measures += 1; return { visible: true }; },
            watch: (next) => { sight = next; },
        };
        updatesPageShows(page);
        await settle();
        assert.deepEqual([recordIn(stored).seen, sight?.covers, measures], [[], [question], 0], 'wait for the modal without a hit test');
        question.remove();
        updatesPageShows(page);  // the page's observer reports the modal left (exercised in update_read_order.test.js)
        await settle();
        assert.deepEqual([recordIn(stored), sight, measures], [{ seen: [shaA], channels: { development: shaA } }, null, 1]);
        const foreign = showToast('Foreign notice', 'warn', { ttl: 0, haptic: false });
        foreign.parentElement.toggleAttribute('data-held', true);
        pageShows(shaB);
        await settle();
        assert.deepEqual(recordIn(stored).seen, [shaA, shaB]);
        foreign.dispose();
    });
});
