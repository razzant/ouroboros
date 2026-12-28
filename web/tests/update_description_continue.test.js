// Regression: executes the candidate's real event binding, pure panel projector,
// and exact (unmodified) loadStatus closure. The HTTP transport is controlled to
// deliver a running snapshot after the successor's terminal WebSocket frame, and an
// explicit check's failure after a status notice queued behind it.
import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { lastObservedAttempt, updateVerdict } from '../modules/updates.js';
import { checkFailure, retainUnreadLetter, updateLetterView as projectLetter } from '../modules/update_letter_view.js';
import { bindUpdateRefreshEvents, heldStatusOutranks, statusReadFailed, updateCheckoutUnverified, updateReadTicket } from '../modules/update_status.js';

const source = readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
const start = source.indexOf('    let statusRefreshPromise = null;');
const end = source.indexOf('    // The Recovery list of earlier versions', start);
assert.ok(start >= 0 && end > start, 'the production status-loader boundaries must exist');
const loader = source.slice(start, end);
const loaderSha256 = createHash('sha256').update(loader).digest('hex');
// The loader's one way to keep an unread letter, taken from initUpdates as it is.
const keepUnread = source.match(/^    function keepUnreadLetter\(status\) \{\n[\s\S]*?\n    \}$/m)[0];
// The controller hands the projection the verdict of the status it paints.
const updateLetterView = (data = {}, phase = '', operation = {}) => projectLetter(data, phase, operation, updateVerdict(data, phase));
const requestTaskIds = new Function('latestStatus', 'unrefreshedReceipt',
    `return ${source.match(/^\s*getRequestTaskIds: \(\) => (\[[\s\S]*?\]\.filter\(Boolean\)),/m)[1]};`);
const key = { base_sha: 'a'.repeat(40), target_sha: 'b'.repeat(40) };
const status = (taskId, taskStatus) => ({
    managed: true, available: true, check_ok: true,
    running_sha: key.base_sha, checked_target_sha: key.target_sha,
    letter: { state: 'none', text: '', checked_key: key,
        request: { task_id: 'original', current_task_id: taskId, status: taskStatus,
            mode: 'write', key, saved: false } },
});
const tick = () => new Promise((resolve) => setImmediate(resolve));

// Only the surrounding UI plumbing is substituted. The entire async loader below is
// taken byte-for-byte from initUpdates (including coalescing), with the module's own
// checkFailure it calls and the readers' one order (heldStatusOutranks, statusReadFailed). `operation` is the panel's
// own: a press under way and its receipt.
function harness(apiClient, initialStatus, operation = {}) {
    return new Function('apiClient', 'initialStatus', 'checkFailure', 'retainUnreadLetter', 'lastObservedAttempt',
        'updateLetterView', 'updateVerdict', 'operation', 'updateReadTicket', 'heldStatusOutranks', 'statusReadFailed', 'updateCheckoutUnverified', `
        let latestStatus = initialStatus, latestTicket = 0;
        let phase = '';
        let restartNeeded = false;
        const checkQuestion = null; // No conflict or Replace dialog is open during these reads.
        let letterRefreshError = null;
        let unrefreshedReceipt = operation.receipt || null;
        const officialTagsDiv = { childElementCount: 1 };
        const versions = { renderReleases: () => {} };
        const render = () => {};
        const setPhase = (next) => { phase = next; };
        const tookRead = () => {}; // the page's sharing of a read it took (its listener's), outside the loader
        const noteCheckFailure = (record) => { letterRefreshError = record; }; // and its toast, outside the loader
        ${keepUnread}
        ${loader}
        return { loadStatus, getStatus: () => latestStatus, getPhase: () => phase,
            getRefreshError: () => letterRefreshError, view: () => updateLetterView(latestStatus, phase,
                { pending: operation.pending, taskId: unrefreshedReceipt?.taskId,
                    pressRevision: operation.pressRevision, replacesRevision: unrefreshedReceipt?.replacesRevision }) };
    `)(apiClient, initialStatus, checkFailure, retainUnreadLetter, lastObservedAttempt, updateLetterView, updateVerdict, operation, updateReadTicket,
        heldStatusOutranks, statusReadFailed, updateCheckoutUnverified);
}

function client(name) {
    const requests = [];
    const apiClient = {
        updateStatus() {
            return new Promise((resolve) => requests.push({ resolve }));
        },
        updateCheck() { assert.fail('a lifecycle cue must never perform a fetching Check'); },
        updateDescription() { assert.fail('a lifecycle cue must never start duplicate work'); },
        updateDescribeLatest() { assert.fail('a lifecycle cue must never start duplicate work'); },
    };
    const state = harness(apiClient, status('original', 'cancelled'));
    const listeners = new Map();
    const binding = bindUpdateRefreshEvents({
        ws: { on(event, fn) { listeners.set(event, fn); return () => listeners.delete(event); } },
        getPhase: state.getPhase,
        getRequestTaskIds: () => [updateLetterView(state.getStatus()).request?.taskId].filter(Boolean),
        reconcileRestart() { assert.fail('not a restart'); },
        loadStatus: state.loadStatus,
    });
    return { name, requests, binding, state,
        send(data) { listeners.get('log')({ type: 'log', data, chat_id: 1 }); },
        view() { return updateLetterView(state.getStatus()); },
    };
}

const admitted = { type: 'owner_continue_admitted', task_id: 'successor',
    predecessor_task_id: 'original', owner_visible: true };
const terminal = (outcome) => ({ type: 'task_done', task_id: 'successor',
    root_task_id: 'successor', status: outcome });

test('an unreadable letter on a status notice retains the text and task until a readable answer', async () => {
    const c = client('reader');
    try {
        c.send(admitted);
        const before = status('successor', 'running');
        Object.assign(before.letter, { text: 'Saved text.', key, revision: 3, written_at: '2026-11-17T09:00:00Z',
            author: { task_id: 'author' }, description_current: true });
        c.requests[0].resolve(before);
        await tick();
        c.send(terminal('completed'));
        c.requests[1].resolve({ ...before, safe_to_apply: true, letter: null, letter_unavailable: true,
            latest_version: 'new target' });
        await tick();
        assert.equal(c.state.getStatus().latest_version, 'new target');
        assert.equal(updateVerdict(c.state.getStatus()).state, 'available');
        assert.equal(updateVerdict(c.state.getStatus()).action.id, 'update');
        assert.equal(c.view().label, 'Saved description');
        assert.equal(c.view().rewrite, null);
        assert.deepEqual(c.state.getStatus().letter.author, before.letter.author);
        assert.equal(c.state.getStatus().letter.revision, 3);
        assert.equal(c.view().meta.writtenAt, before.letter.written_at);
        assert.equal(c.view().markdown, 'Saved text.');
        assert.equal(c.view().request.taskId, 'successor');
        assert.equal(c.view().request.status, 'unknown');
        assert.equal(c.view().descriptionCurrent, false);
        assert.match(c.view().note, /last readable description/);
        c.send(terminal('completed'));
        c.requests[2].resolve({ ...before, letter: null });
        await tick();
        assert.equal(c.view().markdown, '');
        assert.equal(c.view().request, null);
    } finally { c.binding.dispose(); }
});

test('an unread status keeps what the last read showed, never a press under way; an admitted replacement stays hidden', async () => {
    const feed = { update_channel: 'stable', target_ref: 'managed/main' };
    const earlier = { ...key, ...feed };
    const offer = { ...earlier, target_sha: 'c'.repeat(40) };
    const before = { ...status('original', 'cancelled'), ...feed,
        latest_sha: offer.target_sha, checked_target_sha: offer.target_sha,
        letter: { state: 'ready', relation: 'superseded', key: earlier, checked_key: offer, revision: 2,
            target_in_offer: true, text: 'Earlier text.', description_current: false } };
    const offline = { async updateStatus() { throw new Error('Offline'); } };
    // Update description is pressed: the earlier text gives way while the press runs. Its answer admitted nothing new
    // (a failed press, or another window's writer of that text's own range), so the unread status keeps the text.
    for (const receipt of [null, { taskId: 'older-writer' }]) {
        const operation = { pending: 'latest', pressRevision: 2, receipt };
        const state = harness(offline, before, operation);
        assert.equal(state.view().markdown, '');
        await state.loadStatus({ preservePhase: true });
        operation.pending = '';
        operation.pressRevision = undefined;
        const kept = state.view();
        assert.deepEqual([kept.markdown, kept.label, kept.rewrite, kept.action], ['Earlier text.', 'Saved description', null, null]);
        assert.match(kept.note, /covers an earlier update \(aaaaaaaa → bbbbbbbb\); changes found since are not in it/);
    }
    // This press's own admission is the replacement of the text it showed: the unread status does not bring it back.
    const admitted = harness(offline, before, { receipt: { taskId: 'new-writer', replacesRevision: 2 } });
    await admitted.loadStatus({ preservePhase: true });
    assert.deepEqual([admitted.view().markdown, admitted.view().action], ['', null]);
    // A receipt bound to an older revision cannot hide a text saved after admission.
    const late = harness(offline, before, { receipt: { taskId: 'old-writer', replacesRevision: 1 } });
    await late.loadStatus({ preservePhase: true });
    assert.equal(late.view().markdown, 'Earlier text.');
});


test('a Check that fetched nothing keeps the last observation: no hidden text returns and no action is granted', async () => {
    const feed = { update_channel: 'stable', target_ref: 'managed/main' };
    const earlier = { ...key, ...feed };
    const offer = { ...earlier, target_sha: 'c'.repeat(40) };
    // Another window's writer rewrites the earlier text, so the panel's own action was the plain Check.
    const writer = { task_id: 'rewrite-b', current_task_id: 'rewrite-b', mode: 'rewrite', key: earlier, status: 'running',
        saved: false, revision_at_request: 2 };
    const shown = { ...status('original', 'cancelled'), ...feed, latest_sha: offer.target_sha, checked_target_sha: offer.target_sha,
        safe_to_apply: true, checked_at: '2026-12-01T08:00:00Z', letter: { state: 'ready', relation: 'superseded', key: earlier,
            checked_key: offer, revision: 2, target_in_offer: true, text: 'Earlier text.', written_at: '2026-11-30T12:00:00Z',
            description_current: false, request: writer } };
    const installed = { ...shown, letter: { ...shown.letter, relation: 'applied', target_in_offer: false } };
    const successor = { ...writer, current_task_id: 'continued-b' };
    const outcomes = [
        ['held', { ...successor, stop_state: 'held' }, 'is on hold'],
        ['pausing', { ...successor, stop_state: 'pausing' }, 'is being paused'],
        ['stopping', { ...successor, cancel_state: 'pending' }, 'has been asked to stop'],
        ['ended', { ...successor, status: 'cancelled' }],
        ['cleared', null], ['thrown', null],
        ['replacing', { ...writer, key: offer, task_id: 'write-c', current_task_id: 'write-c', replaces_revision: 2 }, 'is writing'],
    ];
    for (const [before, text] of [[shown, 'Earlier text.'], [installed, '']]) {
        for (const [failure, request, words] of outcomes) {
            const checks = [], reads = [];
            const state = harness({ updateCheck: () => new Promise((resolve, reject) => checks.push({ resolve, reject })),
                updateStatus: () => new Promise((resolve) => reads.push({ resolve })) }, before);
            const done = state.loadStatus({ fetchRemote: true, preservePhase: true });
            // The remote failed, but the server could still read new local prose and the writer.
            if (failure === 'thrown') checks[0].reject(new Error('Failed to fetch'));
            else checks[0].resolve({ ...before, check_ok: false, available: false, latest_sha: '', checked_target_sha: undefined,
                warnings: ['fetch_error:offline'], letter: { ...before.letter, target_in_offer: false,
                    text: 'Unplaced text.', written_at: '2026-12-01T12:00:00Z', request } });
            await done;
            const view = state.view();
            const visible = failure === 'replacing' ? '' : text;
            assert.deepEqual([view.markdown, view.rewrite, view.action], [visible, null, null], failure);
            assert.equal(view.meta.writtenAt, visible ? before.letter.written_at : '');
            assert.equal(view.label, visible ? 'Saved description' : "What's new", failure);
            if (failure === 'thrown') {
                assert.equal(view.request.taskId, writer.task_id);
                assert.equal(view.request.unknown, true);
            } else {
                assert.equal(view.request?.taskId, request?.current_task_id);
                assert.equal(view.request?.status, request?.status);
            }
            if (words) assert.ok(view.note.includes(words), view.note);
            if (failure !== 'replacing') assert.doesNotMatch(view.note, /is writing/);
            assert.notEqual(updateVerdict(state.getStatus()).action?.id, 'update', 'no Apply from the last observation');
            assert.equal(state.getRefreshError().checkedAt, before.checked_at, 'the failure is said apart from the text');
            assert.deepEqual([checks.length, reads.length], [1, 0], 'nothing is read or asked again');
        }
    }
});


test('HTTP 200 with unreadable Git status keeps only visible prose and the fresh local writer', async () => {
    const feed = { update_channel: 'development', target_ref: 'managed/ouroboros' };
    const earlier = { ...key, ...feed }, offer = { ...earlier, target_sha: 'c'.repeat(40) };
    const shown = { ...status('original', 'cancelled'), ...feed, latest_sha: offer.target_sha, checked_target_sha: offer.target_sha,
        letter: { state: 'ready', key: earlier, checked_key: offer, revision: 2, target_in_offer: true,
            relation: 'superseded', text: 'Visible earlier text.' } };
    const hidden = { ...shown, letter: { ...shown.letter, relation: 'applied', target_in_offer: false } };
    const request = { ...status('retry', 'scheduled').letter.request, key: earlier, stop_state: 'held' };
    const failed = { ...feed, managed: true, running_sha: earlier.base_sha, latest_sha: '', check_ok: null,
        available: false, warnings: ['status_error:busy'], letter: { ...shown.letter, text: 'Unplaced text.', request } };
    const changed = { ...failed, update_channel: 'qa', target_ref: 'managed/stable' };
    const knownOffer = { ...shown, latest_sha: 'd'.repeat(40), checked_target_sha: 'd'.repeat(40),
        letter_unavailable: true, letter: null };
    for (const [before, next, expected] of [[shown, failed, 'Visible earlier text.'], [hidden, failed, ''],
        [null, failed, ''], [shown, changed, ''], [shown, knownOffer, '']]) {
        let reads = 0;
        const view = harness({ async updateStatus() { reads++; return next; },
            updateCheck() { assert.fail('passive status must not fetch'); } }, before);
        await view.loadStatus({ preservePhase: true });
        const seen = view.view();
        assert.equal(seen.markdown, expected);
        assert.equal(seen.rewrite, null);
        assert.equal(reads, 1);
        if (next !== knownOffer) {
            assert.equal(seen.action, null);
            assert.equal(seen.request.taskId, 'retry');
            assert.match(seen.note, /is on hold/);
            assert.equal(updateVerdict(view.getStatus()).action.id, 'check');
        }
    }
});


test('two whole status failures keep the description on its observed feed only', async () => {
    const development = { update_channel: 'development', target_ref: 'managed/ouroboros' };
    const qa = { update_channel: 'qa', target_ref: 'managed/ouroboros-stable' };
    const stable = { update_channel: 'stable', target_ref: 'refs/ouroboros-managed/tags/v7.13.1' };
    const partial = (feed) => {
        const earlier = { ...key, ...feed }, offer = { ...earlier, target_sha: 'c'.repeat(40) };
        return { ...status('original', 'cancelled'), ...feed, latest_sha: offer.target_sha,
            checked_target_sha: offer.target_sha, safe_to_apply: true,
            letter: { state: 'ready', key: earlier, checked_key: offer, revision: 2,
                target_in_offer: true, relation: 'superseded', text: 'Earlier text.' } };
    };
    const proposed = partial(development);
    // The saved text's own range is Development, but a successful level reading showed it as history on QA.
    const history = { ...proposed, ...qa, available: false, running_sha: key.target_sha,
        latest_sha: '', checked_target_sha: key.target_sha, letter: { ...proposed.letter,
            relation: 'applied', target_in_offer: false, text: 'Installed history.' } };
    const writer = { ...status('retry', 'scheduled').letter.request, stop_state: 'held' };
    for (const [before, feed, expected] of [
        [proposed, development, 'Earlier text.'],
        [proposed, qa, ''],
        [proposed, { ...development, target_ref: 'different/ouroboros' }, ''],
        [partial(stable), { ...stable, target_ref: 'refs/ouroboros-managed/tags/v7.13.2' }, 'Earlier text.'],
        [history, qa, 'Installed history.'],
        [history, development, ''],
    ]) {
        let reads = 0, checks = 0;
        const fail = () => { throw Object.assign(new Error('Unavailable'), { status: 503 }); };
        const panel = harness({
            async updateStatus() {
                if (++reads === 1) fail();
                return { ...feed, managed: true, check_ok: null, available: false, latest_sha: '',
                    warnings: ['status_error:busy'], letter: { ...before.letter, text: 'Unplaced text.', request: writer } };
            },
            async updateCheck(selection) {
                checks++;
                assert.equal(selection, undefined, 'an old observation does not select the channel for Check');
                fail();
            },
        }, before);
        const text = panel.view().markdown;
        assert.ok(text);
        for (const options of [{}, { fetchRemote: true }]) {
            await panel.loadStatus(options);
            const seen = panel.getStatus(), view = panel.view();
            assert.deepEqual([seen.update_channel, seen.target_ref, seen.available, seen.update_tx],
                [undefined, undefined, undefined, undefined]);
            assert.deepEqual([view.markdown, view.action, view.rewrite, view.writeKey], [text, null, null, null]);
            assert.notEqual(updateVerdict(seen).action?.id, 'update');
        }
        await panel.loadStatus();
        const view = panel.view();
        assert.deepEqual([view.markdown, view.action, view.rewrite, view.writeKey], [expected, null, null, null]);
        assert.equal(view.request.taskId, 'retry');
        assert.match(view.note, /is on hold/);
        assert.equal(panel.getStatus().update_channel, feed.update_channel);
        assert.notEqual(updateVerdict(panel.getStatus()).action?.id, 'update');
        assert.deepEqual([reads, checks], [2, 1]);
    }
});


test('a retried writer follows Pause settlement and release emitted under its original id', async () => {
    const reads = [], before = status('retry', 'running');
    before.letter.request.stop_state = 'pausing';
    const state = harness({ updateStatus: () => new Promise((resolve) => reads.push(resolve)) }, before);
    const listeners = new Map();
    const binding = bindUpdateRefreshEvents({ ws: { on(event, fn) { listeners.set(event, fn); return () => listeners.delete(event); } },
        getPhase: state.getPhase, loadStatus: state.loadStatus, reconcileRestart() { assert.fail('not a restart'); },
        getRequestTaskIds: () => requestTaskIds(state.getStatus(), null) });
    const send = (type, task_id) => listeners.get('log')({ data: { type, task_id, root_task_id: task_id } });
    try {
        send('owner_pause_settled', 'unrelated');
        assert.equal(reads.length, 0);
        send('owner_pause_settled', 'original');
        assert.equal(reads.length, 1);
        const held = status('retry', 'scheduled');
        held.letter.request.stop_state = 'held';
        reads[0](held);
        await tick();
        assert.match(state.view().note, /is on hold \(task retry\)/);
        send('owner_pause_released', 'original');
        assert.equal(reads.length, 2);
        reads[1](status('retry', 'running'));
        await tick();
        assert.match(state.view().note, /is writing the description \(task retry\)/);
        send('cancel_intent', 'retry');
        assert.equal(reads.length, 3);
        reads[2](status('retry', 'cancel_requested'));
        await tick();
        assert.match(state.view().note, /has been asked to stop/);
    } finally { binding.dispose(); }
});


test('ordinary two-client admission and terminal delivery uses passive reads only', async () => {
    const clients = [client('first'), client('second')];
    try {
        for (const c of clients) {
            c.send({ ...admitted, predecessor_task_id: 'other' });
            c.send({ ...admitted, _historical: true });
            assert.equal(c.requests.length, 0);
            c.send(admitted);
            assert.equal(c.requests.length, 1);
            c.requests[0].resolve(status('successor', 'running'));
        }
        await tick();
        for (const c of clients) {
            assert.equal(c.view().action, null, 'while it writes, the Check beside Update is the one that writes nothing');
            assert.equal(c.view().request.taskId, 'successor');
            c.send(terminal('cancelled'));
            assert.equal(c.requests.length, 2);
            c.requests[1].resolve(status('successor', 'cancelled'));
        }
        await tick();
        for (const c of clients) {
            assert.equal(c.view().request.status, 'cancelled');
            assert.deepEqual([c.view().action.id, c.view().action.mode], ['describe', 'offer']);
        }
        console.log(JSON.stringify({ scenario: 'ordinary', reads: clients.map(c => c.requests.length), loaderSha256 }));
    } finally { clients.forEach(c => c.binding.dispose()); }
});

for (const outcome of ['cancelled', 'completed']) {
    test(`a ${outcome} successor is still observed when its terminal arrives before the admission status response`, async () => {
        const fast = client('fast-response-client');
        const slow = client('delayed-response-client');
        try {
            fast.send(admitted);
            slow.send(admitted);
            // Both HTTP requests have already sampled the durable successor as
            // running. Only fast's response has reached the panel so far.
            const snapshot = status('successor', 'running');
            fast.requests[0].resolve(structuredClone(snapshot));
            await tick();
            // The successor ends (or is stopped in the other client). A fresh
            // logical root has root_task_id=successor, not the predecessor.
            fast.send(terminal(outcome));
            slow.send(terminal(outcome));
            assert.equal(fast.requests.length, 2, 'the settled fast client hears the same terminal');
            fast.requests[1].resolve(status('successor', outcome));
            slow.requests[0].resolve(structuredClone(snapshot));
            await tick();
            // If a follow-up read was requested, return the terminal truth.
            for (const pending of slow.requests.slice(1)) pending.resolve(status('successor', outcome));
            await tick();
            console.log(JSON.stringify({ scenario: 'terminal-during-admission-read', outcome, loaderSha256,
                fast: { reads: fast.requests.length, note: fast.view().note, action: fast.view().action?.id },
                slow: { reads: slow.requests.length, note: slow.view().note, action: slow.view().action?.id,
                    trackedTask: slow.view().request.taskId, trackedStatus: slow.view().request.status } }));
            assert.equal(slow.view().request.status, outcome,
                'terminal delivery must not be lost while HTTP refresh still exposes the predecessor');
            assert.equal(slow.view().action.id, 'describe');
        } finally { fast.binding.dispose(); slow.binding.dispose(); }
    });
}


test('a failed queued progress read releases the loading or checking phase and restores the plain recovery check', async () => {
    const recovery = { managed: true, update_tx: { active: true, phase: 'gate_blocked' } };
    for (const fetchRemote of [false, true]) {
        const calls = [];
        const request = method => new Promise((resolve, reject) => calls.push({ method, resolve, reject }));
        const state = harness({ updateStatus: () => request('GET'), updateCheck: () => request('POST') }, recovery);
        const events = new Map();
        const binding = bindUpdateRefreshEvents({
            ws: { on(name, handler) { events.set(name, handler); } }, getPhase: state.getPhase, loadStatus: state.loadStatus,
        });
        try {
            const finished = state.loadStatus({ fetchRemote });
            assert.equal(state.getPhase(), fetchRemote ? 'checking' : 'loading');
            events.get('update_progress_changed')();
            assert.equal(calls.length, 1);
            if (fetchRemote) calls[0].reject(new Error('Check interrupted'));
            else calls[0].resolve(recovery);
            await tick();
            assert.deepEqual(calls.map(c => c.method), [fetchRemote ? 'POST' : 'GET', 'GET']);
            calls[1].reject(new Error('HTTP 503'));
            await finished;
            const data = state.getStatus();
            assert.match(data.lastObservedAttempt.guidance, /Quit and reopen/);
            assert.deepEqual(updateVerdict(data, state.getPhase()).action, { id: 'check', label: 'Check again' });
        } finally { binding.dispose(); }
    }
});

// The writer's own start (agent.py's live task_started, the log frame task_done also rides) is read once, passively, so
// a request waiting to run reads as writing without a press; a host retry starts under its own id naming the request
// as its root. Another task's start, a child's or a replayed one reads nothing.
test('its own task_started reads the status once, waiting becoming writing without a press', async () => {
    const reads = [];
    const apiClient = { updateStatus: () => new Promise((resolve) => reads.push({ resolve })),
        updateCheck() { assert.fail('a lifecycle cue never checks'); },
        updateDescription() { assert.fail('a lifecycle cue never asks'); },
        updateDescribeLatest() { assert.fail('a lifecycle cue never asks'); } };
    const state = harness(apiClient, status('original', 'scheduled'));
    const listeners = new Map();
    const binding = bindUpdateRefreshEvents({
        ws: { on(event, fn) { listeners.set(event, fn); return () => listeners.delete(event); } },
        getPhase: state.getPhase, loadStatus: state.loadStatus, reconcileRestart() { assert.fail('not a restart'); },
        getRequestTaskIds: () => [updateLetterView(state.getStatus()).request?.taskId].filter(Boolean),
    });
    const send = (data) => listeners.get('log')({ type: 'log', data, chat_id: 1 });
    try {
        assert.equal(updateLetterView(state.getStatus()).note,
            'The description is not saved yet; its task is waiting to run (task original).');
        for (const data of [{ type: 'task_started', task_id: 'another' }, { type: 'task_started', task_id: 'original',
            _historical: true }, { type: 'task_started', task_id: 'helper', root_task_id: 'original', parent_task_id: 'x' }]) {
            send(data);
        }
        assert.equal(reads.length, 0, 'another task, a replayed frame or a child reads nothing');
        send({ type: 'task_started', task_id: 'original' });
        assert.equal(reads.length, 1);
        reads[0].resolve(status('original', 'running'));
        await tick();
        assert.equal(updateLetterView(state.getStatus()).note, 'Ouroboros is writing the description (task original).');
        send({ type: 'task_started', task_id: 'retry-1', root_task_id: 'original' });
        assert.equal(reads.length, 2, 'a host retry of the request starts under its own id');
        reads[1].resolve(status('original', 'running'));
        await tick();
    } finally { binding.dispose(); }
});

// An open panel whose writer waits or runs, through the frames the host really sends live to every window: a Pause
// requested and settled (supervisor/owner_pause_control.py), a park (events_budget.py), a Resume (budget_resume.py), a
// Stop requested (cancel_intents.py), the task's own start and end. Each of the writer's frames reads the status once,
// coalesced behind a read in flight; another task's frame or a replayed one reads nothing, and nothing is asked again.
test('the writer\'s Pause, Resume and Stop frames read its status, a Pause before dispatch included', async () => {
    const reads = [];
    const apiClient = { updateStatus: () => new Promise((resolve) => reads.push({ resolve })),
        updateCheck() { assert.fail('a lifecycle cue never checks'); },
        updateDescription() { assert.fail('a lifecycle cue never asks'); },
        updateDescribeLatest() { assert.fail('a lifecycle cue never asks'); } };
    const state = harness(apiClient, status('original', 'scheduled'));
    const listeners = new Map();
    const binding = bindUpdateRefreshEvents({
        ws: { on(event, fn) { listeners.set(event, fn); return () => listeners.delete(event); } },
        getPhase: state.getPhase, loadStatus: state.loadStatus, reconcileRestart() { assert.fail('not a restart'); },
        getRequestTaskIds: () => [updateLetterView(state.getStatus()).request?.taskId].filter(Boolean),
    });
    const send = (data) => listeners.get('log')({ type: 'log', data, chat_id: 1 });
    const note = () => updateLetterView(state.getStatus()).note;
    const answer = async (next) => { reads.at(-1).resolve(next); await tick(); };
    const writer = (taskStatus, facts = {}) => {
        const next = status('original', taskStatus);
        Object.assign(next.letter.request, facts);
        return next;
    };
    const own = { task_id: 'original', root_task_id: 'original' };
    const waiting = 'The description is not saved yet; its task is waiting to run (task original).';
    const writing = 'Ouroboros is writing the description (task original).';
    try {
        assert.equal(note(), waiting);
        for (const data of [{ type: 'owner_pause_requested', task_id: 'another', root_task_id: 'another' },
            { type: 'cancel_intent', event: 'requested', task_id: 'another' },
            { type: 'owner_pause_requested', ...own, _historical: true }]) {
            send(data);
        }
        assert.equal(reads.length, 0, 'another task or a replayed frame reads nothing');
        // Another window pauses the queued writer: the request and its settlement share one read in flight and one after.
        send({ type: 'owner_pause_requested', ...own, fence_id: 'f1', owner_visible: true });
        send({ type: 'owner_pause_settled', ...own, fence_id: 'f1', owner_visible: true });
        assert.equal(reads.length, 1);
        reads[0].resolve(writer('scheduled', { stop_state: 'pausing' }));
        await tick();
        assert.equal(reads.length, 2, 'the frame that arrived meanwhile owns the next read');
        await answer(writer('scheduled', { stop_state: 'held' }));
        assert.equal(note(), 'The description is not saved yet; its task is on hold (task original).');
        send({ type: 'owner_pause_resumed', ...own, fence_id: 'f1' });
        assert.equal(reads.length, 3);
        await answer(writer('scheduled'));
        assert.equal(note(), waiting);
        send({ type: 'task_started', task_id: 'original' });
        assert.equal(reads.length, 4);
        await answer(writer('running'));
        assert.equal(note(), writing);
        // A Pause of the running writer settles when it parks.
        send({ type: 'owner_pause_requested', ...own, fence_id: 'f2' });
        await answer(writer('running', { stop_state: 'pausing' }));
        assert.equal(note(), 'The description is not saved yet; its task is being paused (task original).');
        send({ type: 'budget_scope_paused', ...own, task_type: 'task' });
        await answer(writer('scheduled', { stop_state: 'held' }));
        assert.equal(note(), 'The description is not saved yet; its task is on hold (task original).');
        send({ type: 'owner_pause_resumed', ...own, fence_id: 'f2' });
        await answer(writer('running'));
        // A Stop from another window shows as the host carries it out, then the task's own end.
        send({ type: 'cancel_intent', event: 'requested', task_id: 'original', request_id: 'r1' });
        assert.equal(reads.length, 8);
        await answer(writer('running', { cancel_state: 'pending' }));
        assert.equal(note(), 'The description is not saved yet; its task has been asked to stop (task original).');
        send({ type: 'task_done', ...own, status: 'cancelled' });
        assert.equal(reads.length, 9);
        await answer(writer('cancelled'));
        assert.equal(note(), 'The last description task was stopped without saving a description.');
    } finally { binding.dispose(); }
});

// An explicit check that fails while a status notice queued behind it: the notice's newer read is shown (its writer
// included), and the check's own failure stays in the transient slot the panel says it from, until a later check
// that completes. Both a thrown failure and an answer that says check_ok:false.
for (const failure of ['thrown', 'check_ok:false']) {
    test(`an explicit check's ${failure} outcome outlives the status read queued behind it`, async () => {
        const checks = [];
        const reads = [];
        const apiClient = {
            updateCheck() { return new Promise((resolve, reject) => checks.push({ resolve, reject })); },
            updateStatus() { return new Promise((resolve) => reads.push({ resolve })); },
        };
        const before = { ...status('original', 'cancelled'), checked_at: '2026-11-17T08:00:00Z' };
        const state = harness(apiClient, before);
        const done = state.loadStatus({ fetchRemote: true, preservePhase: true });
        assert.equal(checks.length, 1);
        state.loadStatus({ fetchRemote: false, preservePhase: true }); // the WebSocket notice, queued behind the check
        if (failure === 'thrown') checks[0].reject(new Error('Failed to fetch'));
        else checks[0].resolve({ ...before, check_ok: false, available: false, warnings: ['fetch_error:offline'] });
        await tick();
        assert.equal(reads.length, 1, 'the queued notice still reads the status');
        reads[0].resolve({ ...status('successor', 'running'), checked_at: before.checked_at, check_ok: null });
        await done;
        // The newer read and its writer are shown; the check's failure stays said, about the last good check.
        assert.equal(updateLetterView(state.getStatus()).request.taskId, 'successor');
        const kept = state.getRefreshError();
        assert.equal(kept.text, failure === 'thrown' ? 'Failed to fetch' : 'fetch_error:offline');
        assert.equal(kept.checkedAt, before.checked_at);
        // A later explicit check that completes clears it.
        const again = state.loadStatus({ fetchRemote: true, preservePhase: true });
        checks[1].resolve({ ...status('successor', 'running'), checked_at: '2026-11-17T09:00:00Z', check_ok: true });
        await again;
        assert.equal(state.getRefreshError(), null);
        console.log(JSON.stringify({ scenario: 'explicit-check-failure', failure, loaderSha256, kept }));
    });
}
