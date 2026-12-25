// Restart Claudexor (Accounts): the button, what its confirmation says, and the refusal of a
// preview that no longer holds. Each guard asserts the case that fires and the case that stays quiet.
import assert from 'node:assert/strict';
import test from 'node:test';

import {
    RESTART_LABEL,
    createRestartController,
    restartClaudexor,
    restartConfirmCopy,
    restartFactSentence,
    restartOffered,
    restartOutcomeNote,
} from '../modules/claudexor_restart.js';
import { renderConfirmDialogDetails } from '../modules/confirm_dialog.js';
import { overlaid } from './helpers/overlay_page.js';
import { RESTART_ENDPOINT, STATUS_ENDPOINT, STATUS_READ_LIFETIME_MS, WAKE_ENDPOINT, createClaudexorStatusStore } from '../modules/claudexor_status_store.js';
import {
    destroyHarnessAccounts,
    initHarnessAccounts,
    serviceBannerLine,
} from '../modules/harness_accounts.js';
import { openConfirmDialog } from '../modules/confirm_dialog.js';
import { setup } from './dashboard_dom_fixture.js';

const fakeResponse = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => body });
const STATUS_UP = {
    daemon: { state: 'running', engine_version: '5.0.1', runtime: {} },
    config_dir: '/home/agent', harnesses: [], profiles: {}, quota: [],
    reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
};
const ENGINE = { state: 'serving', serving: { version: '5.0.1', build_sha: 'b'.repeat(40) },
    pin: { version: '5.0.1', build_sha: 'b'.repeat(40) }, direction: 'unchanged' };
const item = (run_id, owner, extra = {}) => ({ run_id, state: 'running', owner, task_id: owner === 'ouroboros' ? 'task-1' : '',
    kind: owner === 'ouroboros' ? 'subagent' : '', harness: 'codex', project: 'site', started_at: '2026-11-06T10:00:00Z', ...extra });

function preview({ total = 3, ouroboros = 2, other = 1, status = 'known', token = 'token-a', ...rest } = {}) {
    const items = status === 'known'
        ? [...Array(ouroboros || 0).keys()].map((n) => item(`own-${n}`, 'ouroboros'))
            .concat([...Array(other || 0).keys()].map((n) => item(`other-${n}`, 'other')))
        : [];
    return { engine: ENGINE, runs: { status, total, ouroboros, other, error: null, items, items_omitted: 0 },
        model_calls: { status: 'known', active: 1, queued: 0 }, warnings: [], token, ...rest };
}

const modelCalls = (active, queued, status = 'known') => ({ status, active, queued });
const CUT = 'Restarting stops active and queued model requests.';

test('Restart preview covers headers and body, releases the button, and needs a new press', async t => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    for (const phase of ['headers', 'body']) {
        const calls = [], tokens = [];
        let late, confirmations = 0;
        const controller = createRestartController({ store: { restart(token) {
            tokens.push(token);
            return { data: { restart: { stop: 'stopped', serving: true } } };
        } } });
        const deps = {
            fetchImpl: async (url, { signal, method = 'GET' }) => {
                calls.push({ url, method, signal });
                if (calls.length !== 1) return fakeResponse(200, preview({ token: 'fresh' }));
                const pending = new Promise(resolve => { late = resolve; });
                return phase === 'headers' ? pending : { ok: true, json: () => pending };
            },
            dialogImpl: async () => { confirmations += 1; return true; },
        };
        const first = controller.run(deps);
        await controller.run(deps);  // duplicate press while awaiting the preview
        t.mock.timers.tick(STATUS_READ_LIFETIME_MS);
        await first;
        assert.match(controller.note.text, /timed out\. Nothing was stopped\./);
        assert.equal(calls[0].signal.aborted, true);
        late(phase === 'headers' ? fakeResponse(200, preview()) : preview());
        await Promise.resolve();
        assert.deepEqual([calls.length, confirmations, tokens.length], [1, 0, 0]);
        await controller.run(deps);
        assert.deepEqual(calls.map(({ url, method }) => [url, method]), [[RESTART_ENDPOINT, 'GET'], [RESTART_ENDPOINT, 'GET']]);
        assert.deepEqual([confirmations, tokens, controller.note.text], [1, ['fresh'], 'Claudexor restarted.']);
    }
});
const PIN_WARNING = { code: 'engine_pin_below_serving', pin_version: '4.9.0', serving_version: '5.0.1',
    message: 'This Ouroboros version pins Claudexor 4.9.0, older than the serving 5.0.1. Engine data only moves forward: '
        + 'after the restart 4.9.0 may refuse the data 5.0.1 wrote, and then Claudexor does not start.' };

test('the confirmation says one fact: how many runs end and whose, and an uncounted engine is never zero', () => {
    assert.equal(restartFactSentence(preview()),
        'Restarting Claudexor ends 3 runs: 2 of Ouroboros, 1 of other programs.');
    assert.equal(restartFactSentence(preview({ total: 1, ouroboros: 0, other: 1 })),
        'Restarting Claudexor ends 1 run: 0 of Ouroboros, 1 of other programs.');
    assert.equal(restartFactSentence(preview({ total: 0, ouroboros: 0, other: 0 })),
        'Claudexor has no runs right now, so restarting it ends none.');

    const silent = preview({ status: 'unknown', total: null, ouroboros: 2, other: null,
        engine: { state: 'not_answering', serving: null, pin: ENGINE.pin, direction: 'unknown' } });
    assert.equal(restartFactSentence(silent), 'Claudexor is not answering, so its runs could not be counted. '
        + "If it is running, restarting ends every run on it, other programs' included. "
        + "Ouroboros's own records hold 2 runs open.");
    const unlisted = restartFactSentence(preview({ status: 'unknown', total: null, ouroboros: null, other: null }));
    assert.match(unlisted, /^Claudexor did not list its runs\. If it is running, restarting ends every run on it/);
    for (const text of [restartFactSentence(silent), unlisted]) assert.doesNotMatch(text, /\b0 runs|ends none|no runs/i);
    assert.match(restartFactSentence(preview({ status: 'unattributed', total: 4, ouroboros: null, other: null })),
        /^Restarting Claudexor ends 4 runs\. Ouroboros could not read its own run records/);
    assert.equal(restartFactSentence(preview({ engine: { state: 'not_started' }, total: 0, ouroboros: 0, other: 0 })),
        'Claudexor has not been started yet, so no runs end. This starts it.');
});

test('the dialog adds the pin warning only when the server sent one, and keeps the rest under details', () => {
    const plain = restartConfirmCopy(preview());
    assert.equal(plain.title, 'Restart Claudexor?');
    assert.equal(plain.confirmLabel, 'Restart Claudexor');
    assert.equal(plain.body, `Restarting Claudexor ends 3 runs: 2 of Ouroboros, 1 of other programs. ${CUT}`);
    assert.equal(plain.danger, true, 'ending runs is the destructive tone');
    assert.doesNotMatch(plain.body, /pins|5\.0\.1|task-1/, 'versions and run ids are details, not the sentence');

    const warned = restartConfirmCopy(preview({ warnings: [PIN_WARNING] }));
    assert.equal(warned.body, `${plain.body} ${PIN_WARNING.message}`);

    const rows = Object.fromEntries(plain.details.rows.map((row) => [row.label, row.value]));
    assert.equal(plain.details.summary, 'Engine and runs');
    assert.equal(rows['Serving engine'], '5.0.1 (bbbbbbbbbbbb)');
    assert.equal(rows['Engine this Ouroboros starts'], '5.0.1 (bbbbbbbbbbbb)');
    assert.equal(rows['Model calls in flight'], '1 active, 0 queued; they end too');
    const named = plain.details.rows.filter((row) => /run$/.test(row.label));
    assert.deepEqual(named.map((row) => row.label), ['Ouroboros run', 'Ouroboros run', 'Other program’s run']);
    assert.match(named[0].value, /^codex · site · running since .+ · subagent · task task-1 · own-0$/);
    assert.match(named[2].value, /^codex · site · running since .+ · other-0$/, 'another program has no task of ours');

    const idle = restartConfirmCopy(preview({ total: 0, ouroboros: 0, other: 0, model_calls: modelCalls(0, 0) }));
    assert.equal(idle.danger, false, 'nothing ends: an ordinary confirmation');
    const many = restartConfirmCopy(preview({ total: 20, ouroboros: 20, other: 0 }));
    assert.equal(many.details.rows.at(-1).value, '8 runs not listed here');
    assert.equal(restartConfirmCopy(preview({ status: 'unknown', total: null, ouroboros: null, other: null })).danger, true);
});

test('the dialog warns about model requests even when the serving engine is idle at preview', async () => {
    const UNKNOWN = 'Restarting stops active and queued model requests. The total is unknown.';
    const noRuns = (rest) => restartConfirmCopy(preview({ total: 0, ouroboros: 0, other: 0, ...rest }));
    const row = (copy) => copy.details.rows.find((entry) => entry.label === 'Model calls in flight')?.value;

    const idle = preview({ total: 0, ouroboros: 0, other: 0, model_calls: modelCalls(0, 0) });
    const { store, posts } = restartStore([fakeResponse(200, { status: STATUS_UP,
        restart: { stop: 'stopped', serving: true, runs: idle.runs } })]);
    let reads = 0, dialogs = 0;
    try {
        const note = await restartClaudexor({ store,
            fetchImpl: async () => { reads += 1; return fakeResponse(200, idle); },
            dialogImpl: async copy => {
                dialogs += 1;
                assert.match(copy.body, /model requests active or queued at restart will end/i);
                assert.deepEqual([copy.danger, row(copy)], [false, undefined]);
                return true;
            } });
        assert.deepEqual([reads, dialogs, posts()], [1, 1, [{ token: idle.token }]]);
        assert.equal(note.tone, 'ok');
    } finally { store.dispose(); }
    // The queue can be unread while the active count is known, and the reverse: unread is never zero.
    for (const [model_calls, sentence, value] of [
        [modelCalls(2, 0), CUT, '2 active, 0 queued; they end too'],
        [modelCalls(0, 3), CUT, '0 active, 3 queued; they end too'],
        [modelCalls(0, null), UNKNOWN, '0 active, unknown queued; they end too'],
        [modelCalls(null, 0, 'unknown'), UNKNOWN, undefined],
    ]) {
        const copy = noRuns({ model_calls });
        assert.equal(copy.body, `Claudexor has no runs right now, so restarting it ends none. ${sentence}`);
        assert.deepEqual([copy.danger, row(copy)], [true, value]);
    }
    // An engine never started has nothing to cut off, though nothing counted it.
    const unstarted = noRuns({ engine: { state: 'not_started' }, model_calls: modelCalls(null, null, 'unknown') });
    assert.equal(unstarted.body, 'Claudexor has not been started yet, so no runs end. This starts it.');
    assert.deepEqual([unstarted.danger, row(unstarted)], [false, undefined]);
});

// The engine facts of a status read after a start the server's short wait did not see serving.
const RECOVERS = { state: 'running', self_started: true, servingMode: 'recovery_only' };
const SILENT = { state: 'stale', self_started: true };
const GONE = { state: 'stale', self_started: false };
const RECOVERING_NOTE = { tone: 'muted', text: 'Claudexor restarted. 3 runs ended. It is still recovering and takes no new work yet.' };

test('the outcome note keeps the stop and the next start apart', () => {
    const runs = { status: 'known', total: 3, ouroboros: 2, other: 1 };
    const failed = 'daemon_spawn_failed: engine floor', late = 'daemon_recovery_only: still recovering';
    const same = 'Claudexor did not confirm that it stopped. An engine is answering; it may be the same process.';
    for (const [stop, serving, error, daemon, tone, text] of [
        ['stopped', true, null, undefined, 'ok', 'Claudexor restarted. 3 runs ended.'],
        ['nothing_to_stop', true, null, undefined, 'ok', 'Claudexor was not running. It is started now.'],
        ['unconfirmed', true, null, undefined, 'warn', same],
        // `serving: false` alone is no failed start: the engine facts read after it say what became of it.
        ['stopped', false, late, RECOVERS, RECOVERING_NOTE.tone, RECOVERING_NOTE.text],
        ['nothing_to_stop', false, late, RECOVERS, 'muted', 'Claudexor was not running. It is started now. It is still recovering and takes no new work yet.'],
        ['stopped', false, late, SILENT, 'muted', 'Claudexor restarted. 3 runs ended. It does not answer yet.'],
        ['stopped', false, late, { ...RECOVERS, servingMode: 'normal' }, 'ok', 'Claudexor restarted. 3 runs ended.'],
        ['unconfirmed', false, late, RECOVERS, 'warn', same],
        ['stopped', false, failed, GONE, 'error', `Claudexor stopped and did not start again: ${failed}.`],
        ['nothing_to_stop', false, failed, { state: 'foreign_daemon' }, 'error', `Claudexor did not start: ${failed}.`],
        ['unconfirmed', false, failed, GONE, 'error', `Claudexor did not confirm that it stopped, and no engine answers now: ${failed}.`],
        // Only the typed facts decide: an error that names recovery beside an engine that is gone is a failed start.
        ['stopped', false, late, GONE, 'error', `Claudexor stopped and did not start again: ${late}.`],
        // Facts nobody read say nothing of the start.
        ['stopped', false, failed, undefined, 'warn', `Claudexor stopped. Its new start is not confirmed yet: ${failed}.`],
        ['nothing_to_stop', false, null, { state: 'unreachable' }, 'warn', 'Claudexor was not running. Its new start is not confirmed yet.'],
        ['unconfirmed', false, failed, undefined, 'error', `Claudexor did not confirm that it stopped: ${failed}.`],
    ]) {
        assert.deepEqual(restartOutcomeNote({ stop, serving, error, runs }, daemon && { daemon }), { tone, text });
    }
});

function restartStore(answers) {
    const requests = [], world = { status: STATUS_UP };
    const store = createClaudexorStatusStore({
        fetchImpl: async (url, init = {}) => {
            requests.push({ method: init.method || 'GET', url, body: init.body ? JSON.parse(init.body) : null });
            if (url === RESTART_ENDPOINT && init.method === 'POST') return answers.shift();
            if (url.endsWith('/quota/refresh')) return fakeResponse(200, { snapshots: [], absences: [], refreshed_at: null });
            return fakeResponse(...(world.status ? [200, world.status] : [503, { error: 'offline' }]));
        },
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    const posts = () => requests.filter((r) => r.url === RESTART_ENDPOINT && r.method === 'POST').map((r) => r.body);
    return { store, posts, world };
}

test('a stale preview is refused and asked again with the fresh facts; nothing is sent without a confirmation', async () => {
    const fresh = preview({ total: 4, ouroboros: 2, other: 2, token: 'token-b' });
    const receipt = { stop: 'stopped', serving: true, error: null, runs: { status: 'known', total: 4, ouroboros: 2, other: 2 } };
    const { store, posts } = restartStore([
        fakeResponse(409, { error: 'What a restart would end has changed since it was shown.', code: 'restart_preview_stale', preview: fresh }),
        fakeResponse(200, { status: STATUS_UP, restart: receipt }),
    ]);
    const asked = [];
    const busy = [];
    try {
        const note = await restartClaudexor({ store, fetchImpl: async () => fakeResponse(200, preview()),
            dialogImpl: async (copy) => { asked.push(copy.body); return true; }, onBusy: (value) => busy.push(value) });
        assert.deepEqual(posts(), [{ token: 'token-a' }, { token: 'token-b' }], 'each POST echoes the preview on screen');
        assert.deepEqual(asked, [
            `Restarting Claudexor ends 3 runs: 2 of Ouroboros, 1 of other programs. ${CUT}`,
            `This changed while the question was open. Restarting Claudexor ends 4 runs: 2 of Ouroboros, 2 of other programs. ${CUT}`,
        ]);
        assert.equal(store.restarts, 1, 'the refused preview restarted nothing');
        assert.deepEqual(note, { tone: 'ok', text: 'Claudexor restarted. 4 runs ended.' });
        assert.deepEqual(busy, [true, false, true, false]);
        assert.equal(store.snapshot.daemon.engine_version, '5.0.1', 'the store committed the status the answer carried');
    } finally {
        store.dispose();
    }

    // Quiet side: the owner declines the fresh facts, so the old consent restarts nothing.
    const second = restartStore([
        fakeResponse(409, { error: 'changed', code: 'restart_preview_stale', preview: fresh }),
        fakeResponse(200, { status: STATUS_UP, restart: receipt }),
    ]);
    const answers = [true, false];
    try {
        const note = await restartClaudexor({ store: second.store, fetchImpl: async () => fakeResponse(200, preview()),
            dialogImpl: async () => answers.shift() });
        assert.equal(note, null);
        assert.deepEqual(second.posts(), [{ token: 'token-a' }], 'the refused token was never resent');
    } finally {
        second.store.dispose();
    }

    const none = restartStore([]);
    try {
        // Only a strict `true` confirms: the dialog's cancel, close and supersession all resolve false.
        for (const answer of [false, undefined, { confirmed: true }]) {
            assert.equal(await restartClaudexor({ store: none.store, fetchImpl: async () => fakeResponse(200, preview()),
                dialogImpl: async () => answer }), null);
        }
        assert.deepEqual(none.posts(), []);
        const unread = await restartClaudexor({ store: none.store, fetchImpl: async () => fakeResponse(503, { error: 'offline' }),
            dialogImpl: async () => assert.fail('no dialog without a preview') });
        assert.deepEqual(unread, { tone: 'error', text: 'Could not check what a restart would end: offline. Nothing was stopped.' });
        assert.deepEqual(none.posts(), []);
    } finally {
        none.store.dispose();
    }
});

// With the app's own dialog. The preview is read before the question: a newer question stays, and over a field of the page
// typed in meanwhile it opens on Cancel. The owner's own yes, found stale, is no newer question: the fresh facts are asked,
// or, once a form was opened since, the panel says that nothing was restarted.
test('a late preview restarts nothing under a newer question; a stale one is asked again unless a form was opened since', async (t) => {
    const { document } = setup(t);
    const shown = () => document.body.querySelector('[role="dialog"]');
    const press = (selector) => shown().parentElement.fire('click', { target: shown().querySelector(selector) });
    const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const stale = fakeResponse(409, { error: 'What a restart would end has changed since it was shown.', code: 'restart_preview_stale',
        preview: preview({ total: 4, ouroboros: 2, other: 2, token: 'token-b' }) });
    const receipt = { stop: 'stopped', serving: true, error: null, runs: { status: 'known', total: 4, ouroboros: 2, other: 2 } };
    let refuse;
    const { store, posts } = restartStore([stale, fakeResponse(200, { status: STATUS_UP, restart: receipt }),
        new Promise((resolve) => { refuse = resolve; })]);
    t.after(() => store.dispose());
    const start = () => restartClaudexor({ store, fetchImpl: async () => fakeResponse(200, preview()) });

    const late = start();
    const newer = openConfirmDialog({ title: 'Delete the note?' }), question = shown();
    assert.deepEqual([await late, shown() === question, posts()], [null, true, []]);
    await press('[data-confirm-cancel]');
    assert.equal(await newer, false);

    const restarted = start();
    document.body.appendChild(document.createElement('textarea')).focus();
    await settle();
    assert.equal(document.activeElement === shown().querySelector('[data-confirm-cancel]'), true);
    for (const total of [3, 4]) {
        assert.match(shown().querySelector('[data-confirm-body]').textContent, new RegExp(`ends ${total} runs`));
        await press('[data-confirm-ok]');
        await settle();
    }
    assert.equal((await restarted).tone, 'ok');
    assert.deepEqual(posts(), [{ token: 'token-a' }, { token: 'token-b' }]);

    const refused = start();
    await settle();
    await press('[data-confirm-ok]');
    await settle();
    const form = openConfirmDialog({ title: 'Rename', input: true }), sheet = shown();
    refuse(stale);
    assert.deepEqual(await refused, { tone: 'error', text: 'Claudexor was not restarted: What a restart would end has changed since it was shown.' });
    assert.deepEqual([shown() === sheet, posts().length], [true, 3]);
    await press('[data-confirm-cancel]');
    await form;
});

test('a typed refusal says nothing was restarted; a lost answer does not claim that', async () => {
    const typed = restartStore([fakeResponse(503, { error: 'owner_restart: The owning generation is restarting.', code: 'owner_restart' })]);
    const lost = restartStore([{ ok: false, status: 502, json: async () => { throw new Error('not json'); } }]);
    try {
        const deps = { fetchImpl: async () => fakeResponse(200, preview()), dialogImpl: async () => true };
        assert.deepEqual(await restartClaudexor({ store: typed.store, ...deps }),
            { tone: 'error', text: 'Claudexor was not restarted: owner_restart: The owning generation is restarting.' });
        assert.deepEqual(await restartClaudexor({ store: lost.store, ...deps }),
            { tone: 'error', text: 'The restart did not answer: HTTP 502. Claudexor may have stopped; its status is above.' });
        assert.deepEqual([typed.store.restarts, lost.store.restarts], [0, 1], 'a lost answer may hide a restart that ran');
    } finally {
        typed.store.dispose();
        lost.store.dispose();
    }
});

test('a start its answer left open is followed by the status reads to its end, and nothing is sent again', async () => {
    const statusOf = (daemon) => ({ ...STATUS_UP, daemon: { ...daemon, runtime: {} },
        ...(daemon.servingMode === 'recovery_only' && { reads: { catalog: 'failed', accounts: 'failed', quota: 'failed' } }) });
    const recovering = statusOf(RECOVERS), silent = statusOf(SILENT), gone = statusOf(GONE);
    // The same recovery when the read of the mode was lost: refused by the engine's own code, or timed out altogether.
    const modeUnread = (error) => ({ ...recovering, daemon: { ...recovering.daemon, servingMode: null },
        facets: { catalog: { error }, accounts: { error }, quota: { error } } });
    const refused = modeUnread('daemon_recovery_only'), unsaid = modeUnread('daemon_unreachable');
    const restarted = { tone: 'ok', text: 'Claudexor restarted. 3 runs ended.' };
    const slow = { tone: 'muted', text: 'Claudexor restarted. 3 runs ended. It does not answer yet.' };
    const fell = { tone: 'error', text: 'Claudexor started, then stopped before it was ready. Its status is above.' };
    const open = { tone: 'warn', text: 'Claudexor stopped. Its new start is not confirmed yet: late.' };
    const failed = { tone: 'error', text: 'Claudexor stopped and did not start again: late.' };
    // Each step: the status the store read (null: that read failed) and the note beside it. The first is the restart's own answer.
    for (const [name, ...steps] of [
        ['recovers for minutes, then serves', [recovering, RECOVERING_NOTE], [recovering, RECOVERING_NOTE],
            [STATUS_UP, restarted], [gone, restarted]],  // a later stop is the status line's news
        ['a lost status keeps the note', [recovering, RECOVERING_NOTE], [null, RECOVERING_NOTE], [STATUS_UP, restarted]],
        ['its mode goes unread while it recovers', [recovering, RECOVERING_NOTE], [refused, RECOVERING_NOTE], [unsaid, RECOVERING_NOTE],
            [STATUS_UP, restarted]],
        ['only its refusals say that it recovers', [refused, RECOVERING_NOTE], [unsaid, RECOVERING_NOTE], [STATUS_UP, restarted]],
        ['its first answer says nothing of the start', [unsaid, open], [refused, RECOVERING_NOTE], [STATUS_UP, restarted]],
        ['falls over before it serves', [silent, slow], [recovering, RECOVERING_NOTE], [gone, fell], [STATUS_UP, fell]],
        ['its status was not read', [STATUS_LOST, open], [recovering, RECOVERING_NOTE], [STATUS_UP, restarted]],
        ['its status was not read, and it never started', [STATUS_LOST, open], [gone, failed]],
    ]) {
        const [[answered, first], ...later] = steps;
        const { store, posts, world } = restartStore([fakeResponse(200, { status: answered,
            restart: { stop: 'stopped', serving: false, error: 'late', runs: { total: 3 } } })]);
        const controller = createRestartController({ store });
        const shown = () => {
            controller.paint(null, store.snapshot);
            return { tone: controller.note.tone, text: controller.note.text };
        };
        try {
            await store.refresh();  // the page holds the former engine's status, which says nothing of the new start
            world.status = null;  // the one read a lost status asks for by itself fails too
            await controller.run({ fetchImpl: async () => fakeResponse(200, preview()), dialogImpl: async () => true });
            await new Promise(setImmediate);
            assert.deepEqual(shown(), first, name);
            for (const [status, note] of later) {
                world.status = status;
                await store.refresh();
                assert.deepEqual(shown(), note, name);
            }
            assert.deepEqual(posts(), [{ token: 'token-a' }], `${name}: one press, one restart`);
        } finally {
            store.dispose();
        }
    }
});

// The start facts of the child the status names: its certificates and whether the Claude Code model source was given.
const statusWithCA = extra_ca => ({ ...STATUS_UP, daemon: { ...STATUS_UP.daemon, extra_ca, claude_model_source: { given: true } } });
const REFUSED_CA = { refused: 'file_unreadable', given: [], kept: [] };
const GIVEN_CA = { given: ['NODE_EXTRA_CA_CERTS'], kept: [] };
const certificateFact = (line) => (line.facts || []).find(([label]) => label === 'Extra certificates')?.[1];
const STATUS_LOST = { error: 'ClaudexorUnavailable: Claudexor status failed' };

for (const [name, response] of [
    ['HTTP 502', () => fakeResponse(502, { error: 'gateway disconnected' })],
    ['untyped HTTP 503', () => fakeResponse(503, { error: 'gateway disconnected' })],
    ['connection loss', () => { throw new Error('socket closed'); }],
]) {
    test(`a lost restart reply (${name}) retires startup evidence and reads once without reposting`, async () => {
        const calls = [], seen = [];
        let joined, release;
        const store = createClaudexorStatusStore({ doc: null, fetchImpl: async (url, init = {}) => {
            calls.push([init.method || 'GET', url]);
            if (url === RESTART_ENDPOINT) return response();
            if (calls.length === 1) return fakeResponse(200, statusWithCA(GIVEN_CA));
            return new Promise(resolve => { release = resolve; });
        } });
        store.subscribe(() => {
            seen.push([store.error, store.snapshot?.daemon?.extra_ca, store.snapshot?.daemon?.claude_model_source]);
            if (store.restarts && store.error) joined = store.refresh();
        });
        try {
            await store.refresh();
            assert.deepEqual(seen.at(-1).slice(1), [GIVEN_CA, { given: true }]);
            const note = await restartClaudexor({ store, fetchImpl: async () => fakeResponse(200, preview()), dialogImpl: async () => true });
            assert.match(note.text, /^The restart did not answer:/);
            assert.ok(seen.at(-1)[0]);
            assert.deepEqual(seen.at(-1).slice(1), [null, null]);
            assert.equal(store.refresh(), joined);
            release(fakeResponse(200, statusWithCA(REFUSED_CA)));
            await joined;
            assert.deepEqual(seen.at(-1), ['', REFUSED_CA, { given: true }]);
            assert.match(note.text, /may have stopped/, 'the later status did not supply the restart receipt');
            assert.deepEqual(calls, [['GET', STATUS_ENDPOINT], ['POST', RESTART_ENDPOINT], ['GET', STATUS_ENDPOINT]]);
        } finally { store.dispose(); }
    });
}

for (const phase of ['headers', 'body']) {
    test(`a restart stalled at ${phase} times out and joins one recovery GET`, async (t) => {
        t.mock.timers.enable({ apis: ['setTimeout'] });
        const calls = [], busy = [];
        let signal, finishHeaders, finishBody, finishRead, joined, note;
        const receipt = { stop: 'stopped', serving: true };
        const store = createClaudexorStatusStore({ doc: null, readLifetimeMs: 80, fetchImpl: async (url, init = {}) => {
            calls.push([init.method || 'GET', url]);
            if (url === RESTART_ENDPOINT) {
                signal = init.signal;
                return new Promise(resolve => { finishHeaders = resolve; });
            }
            if (calls.length === 1) return fakeResponse(200, statusWithCA(GIVEN_CA));
            return new Promise(resolve => { finishRead = resolve; });
        } });
        store.subscribe(() => {
            if (store.restarts && store.error) joined = store.refresh();
        });
        const flush = () => new Promise(setImmediate);
        try {
            await store.refresh();
            const finished = restartClaudexor({ store, fetchImpl: async () => fakeResponse(200, preview()),
                dialogImpl: async () => true, onBusy: value => busy.push(value) }).then(result => { note = result; });
            await flush();
            t.mock.timers.tick(40);
            if (phase === 'body') {
                finishHeaders({ ok: true, status: 200, json: () => new Promise(resolve => { finishBody = resolve; }) });
                await flush();
                assert.equal(typeof finishBody, 'function', 'the body started after part of the POST budget was spent');
            }
            assert.deepEqual(calls, [['GET', STATUS_ENDPOINT], ['POST', RESTART_ENDPOINT]]);
            assert.deepEqual(busy, [true]);
            t.mock.timers.tick(40);
            await flush();
            assert.match(note?.text || '', /timed out.*may have stopped/);
            assert.equal(signal.aborted, true, 'the client signals abort even though the fixture ignores it');
            await finished;
            assert.deepEqual(busy, [true, false]);
            assert.equal(store.restarts, 1);
            assert.deepEqual([store.snapshot.daemon.extra_ca, store.snapshot.daemon.claude_model_source], [null, null]);
            assert.ok(joined);
            assert.equal(store.refresh(), joined);
            finishRead(fakeResponse(200, statusWithCA(REFUSED_CA)));
            await joined;
            const late = { status: statusWithCA(GIVEN_CA), restart: receipt };
            if (phase === 'body') finishBody(late);
            else finishHeaders(fakeResponse(200, late));
            await flush();
            assert.deepEqual(store.snapshot.daemon.extra_ca, REFUSED_CA, 'late POST cannot overwrite recovery');
            assert.deepEqual(calls, [['GET', STATUS_ENDPOINT], ['POST', RESTART_ENDPOINT], ['GET', STATUS_ENDPOINT]]);
        } finally { store.dispose(); }
    });
}

for (const [name, oldCA, newCA, oldWords, newWords] of [
    ['refusal', REFUSED_CA, GIVEN_CA, /Could not read the PEM file/, /Given as NODE_EXTRA_CA_CERTS/],
    ['accepted bundle', GIVEN_CA, REFUSED_CA, /Given as NODE_EXTRA_CA_CERTS/, /Could not read the PEM file/],
]) {
    test(`a confirmed restart with missing status drops the old ${name} until a new status read`, async () => {
        let nextFull, finishPassive;
        let fullReads = 0;
        const calls = [];
        const store = createClaudexorStatusStore({ doc: null, fetchImpl: async (url, init = {}) => {
            const method = init.method || 'GET';
            calls.push([method, url]);
            if (url === RESTART_ENDPOINT) return fakeResponse(200, { status: STATUS_LOST,
                restart: { stop: 'stopped', serving: true, error: null, runs: { total: 3 } } });
            if (url === `${STATUS_ENDPOINT}?view=quota`) return new Promise(resolve => { finishPassive = resolve; });
            assert.equal(url, STATUS_ENDPOINT);
            if (++fullReads === 1) return fakeResponse(200, statusWithCA(oldCA));
            return new Promise(resolve => { nextFull = resolve; });
        } });
        const views = [[], []];
        for (const events of views) store.subscribe(() => events.push(serviceBannerLine(store)));
        const checkGap = () => {
            for (const events of views) {
                const gap = events.at(-1);
                assert.match(gap.text, /Claudexor status failed/);
                assert.doesNotMatch(gap.text, /Extra certificate bundle not used at startup/);
                assert.equal(certificateFact(gap), undefined);
            }
        };
        try {
            await store.refresh();
            assert.match(certificateFact(views[0].at(-1)), oldWords);
            // A passive read already in flight can arrive after the stop; it is not a new lifecycle observation.
            const passive = store.observe();
            const note = await restartClaudexor({ store, fetchImpl: async () => fakeResponse(200, preview()), dialogImpl: async () => true,
                onBusy: (busy) => { if (busy) assert.match(certificateFact(serviceBannerLine(store)), oldWords); } });
            assert.deepEqual(note, { tone: 'ok', text: 'Claudexor restarted. 3 runs ended.' });
            assert.equal(fullReads, 2, 'look for new status without waiting for another press or a poll');
            checkGap(); // both surfaces are notified without waiting for either GET to land
            finishPassive(fakeResponse(200, { view: 'quota', profiles: {}, quota: [], quota_absences: [],
                reads: { accounts: 'ok', quota: 'ok' } }));
            await passive;
            checkGap();
            assert.equal(store.snapshot.daemon.extra_ca, null);
            assert.equal(store.snapshot.daemon.claude_model_source, null, 'the former child\'s Claude Code start fact goes too');
            const refresh = store.refresh(); // a second view joins the recovery GET
            nextFull(fakeResponse(200, statusWithCA(newCA)));
            await refresh;
            for (const events of views) {
                assert.match(certificateFact(events.at(-1)), newWords);
                assert.doesNotMatch(events.at(-1).text, /Claudexor status failed/);
            }
            assert.deepEqual(calls, [['GET', STATUS_ENDPOINT], ['GET', `${STATUS_ENDPOINT}?view=quota`],
                ['POST', RESTART_ENDPOINT], ['GET', STATUS_ENDPOINT]]);
        } finally { store.dispose(); }
    });
}

test('a confirmed stop retires the old CA even when the engine did not start again', async () => {
    const calls = [];
    let complete;
    const store = createClaudexorStatusStore({ doc: null, fetchImpl: async (url, init = {}) => {
        calls.push([init.method || 'GET', url]);
        if (calls.length === 1) return fakeResponse(200, statusWithCA(GIVEN_CA));
        if (url === RESTART_ENDPOINT) return fakeResponse(200, { status: STATUS_LOST,
            restart: { stop: 'stopped', serving: false, error: 'daemon_spawn_failed' } });
        return new Promise(resolve => { complete = resolve; });
    } });
    try {
        await store.refresh();
        const note = await restartClaudexor({ store, fetchImpl: async () => fakeResponse(200, preview()), dialogImpl: async () => true });
        assert.match(note.text, /stopped\. Its new start is not confirmed yet: daemon_spawn_failed/, 'no status says it failed yet');
        assert.equal(certificateFact(serviceBannerLine(store)), undefined);
        assert.deepEqual(calls, [['GET', STATUS_ENDPOINT], ['POST', RESTART_ENDPOINT], ['GET', STATUS_ENDPOINT]]);
        const failedRead = store.refresh();
        complete(fakeResponse(503, { error: 'Status unavailable' }));
        await failedRead;
        assert.match(serviceBannerLine(store).text, /Status unavailable/);
        assert.equal(certificateFact(serviceBannerLine(store)), undefined);
        const read = store.refresh();
        complete(fakeResponse(200, { ...statusWithCA(null), daemon: { state: 'stale', extra_ca: null },
            reads: { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' } }));
        await read;
        assert.match(serviceBannerLine(store).text, /daemon is not running/);
        assert.equal(certificateFact(serviceBannerLine(store)), undefined);
        assert.deepEqual(calls.slice(3), [['GET', STATUS_ENDPOINT]]);
    } finally { store.dispose(); }
});

test('a refused restart, unconfirmed stop or ordinary wake refusal does not discard the held CA', async () => {
    const calls = [];
    const replies = [fakeResponse(200, statusWithCA(GIVEN_CA)), fakeResponse(409, { code: 'restart_in_progress', error: 'Busy' }),
        fakeResponse(200, { status: STATUS_LOST, restart: { stop: 'unconfirmed', serving: true } }),
        fakeResponse(503, { code: 'daemon_unreachable', error: 'Wake refused' })];
    const store = createClaudexorStatusStore({ doc: null, fetchImpl: async (url, init = {}) => {
        calls.push([init.method || 'GET', url]);
        return replies.shift();
    } });
    try {
        const held = await store.refresh();
        const actions = [() => store.restart('token-a'), () => store.restart('token-b'), () => store.wake()];
        for (const action of actions) {
            assert.equal((await action()).ok, false);
            assert.equal(store.snapshot, held);
            assert.equal(store.error, '');
            assert.match(certificateFact(serviceBannerLine(store)), /Given as NODE_EXTRA_CA_CERTS/);
        }
        assert.deepEqual(calls, [['GET', STATUS_ENDPOINT], ['POST', RESTART_ENDPOINT],
            ['POST', RESTART_ENDPOINT], ['POST', WAKE_ENDPOINT]]);
        assert.equal(store.restarts, 1, 'only the unconfirmed stop may have replaced the engine');
    } finally { store.dispose(); }
});

// ---- the button in the Accounts section ------------------------------------------------------

function fakeElement(id) {
    const el = { id, innerHTML: '', textContent: '', dataset: {}, offsetParent: {}, hidden: false, disabled: false,
        listeners: [], addEventListener(type, fn) { el.listeners.push([type, fn]); }, removeEventListener() {},
        querySelector: () => null, querySelectorAll: () => [], contains: () => false, closest: () => null };
    return el;
}

function mountSection() {
    const elements = {};
    for (const id of ['agents-service-banner', 'agents-service-version', 'harness-login-card', 'btn-harness-refresh',
        'btn-claudexor-restart', 'harness-accounts-error', 'harness-accounts-groups']) elements[id] = fakeElement(id);
    const doc = { hidden: false, activeElement: null, getElementById: (id) => elements[id] || null,
        addEventListener() {}, removeEventListener() {} };
    return { elements, doc, win: { addEventListener() {}, removeEventListener() {} } };
}

// The frame that holds the two buttons is the provider's page (web/tests/settings_accounts.test.js proves it there).
test('Restart Claudexor is offered, in words, once an owned engine was ever started', () => {
    assert.equal(RESTART_LABEL, 'Restart Claudexor');

    assert.equal(restartOffered(STATUS_UP), true);
    assert.equal(restartOffered({ daemon: { state: 'stale' } }), true, 'a sick or stopped engine is what the action is for');
    assert.equal(restartOffered({ daemon: { state: 'not_provisioned' } }), false);
    assert.equal(restartOffered({ daemon: { state: 'running', ownership_problem: 'foreign home' } }), false);
    assert.equal(restartOffered(null), false, 'not before this page read the engine');
});

test('a press previews, asks in the in-app dialog and restarts only on confirm', async () => {
    const { elements, doc, win } = mountSection();
    const prior = { document: globalThis.document, window: globalThis.window, confirm: globalThis.confirm };
    globalThis.document = doc;
    globalThis.window = win;
    globalThis.confirm = () => assert.fail('the native confirm is never used');
    const receipt = { stop: 'stopped', serving: true, error: null, runs: { status: 'known', total: 3, ouroboros: 2, other: 1 } };
    const { store, posts } = restartStore([fakeResponse(200, { status: STATUS_UP, restart: receipt })]);
    const asked = [];
    let answer = false;
    const restartDeps = {
        fetchImpl: async (url) => { assert.equal(url, RESTART_ENDPOINT); return fakeResponse(200, preview({ warnings: [PIN_WARNING] })); },
        dialogImpl: async (copy) => { asked.push(copy); return answer; },
    };
    const button = elements['btn-claudexor-restart'];
    const note = elements['harness-accounts-error'];
    try {
        assert.equal(await initHarnessAccounts({ store, restartDeps }), true);
        assert.equal(button.hidden, true, 'hidden until the engine was read');
        await store.refresh();
        assert.equal(button.hidden, false);
        assert.equal(button.textContent, 'Restart Claudexor');
        const click = button.listeners.filter(([type]) => type === 'click').map(([, fn]) => fn).at(-1);

        await click(); // the owner cancels
        assert.equal(asked.length, 1);
        assert.match(asked[0].body, /^Restarting Claudexor ends 3 runs: 2 of Ouroboros, 1 of other programs\. Restarting stops active and queued model requests\. This Ouroboros version pins Claudexor 4\.9\.0/);
        assert.deepEqual(posts(), [], 'a cancelled question restarts nothing');
        assert.equal(note.hidden, true);

        answer = true;
        await click(); // the owner confirms
        assert.deepEqual(posts(), [{ token: 'token-a' }]);
        assert.equal(note.hidden, false);
        assert.equal(note.textContent, 'Claudexor restarted. 3 runs ended.');
        assert.equal(note.dataset.tone, 'ok');
        assert.equal(button.textContent, 'Restart Claudexor');
        assert.equal(button.disabled, false);
        assert.equal(elements['agents-service-banner'].textContent, 'Claudexor ready', 'the panel shows the status read after the restart');

        // The note is the section's last outcome: the owner's next action here retires it.
        const refresh = elements['btn-harness-refresh'].listeners.filter(([type]) => type === 'click').map(([, fn]) => fn).at(-1);
        await refresh();
        assert.equal(note.hidden, true);
    } finally {
        await destroyHarnessAccounts();
        store.dispose();
        Object.assign(globalThis, prior);
    }
});

test('a run\'s project and ids and the engine\'s errors are never asked of the translator; the question\'s own words are', () => {
    const asks = preview({ status: 'known', total: 1, ouroboros: 1, other: 0 });
    asks.runs.items = [item('run-quill', 'ouroboros', { project: 'Settings', task_id: 'task-quill' })];
    asks.runs.error = 'quill: socket closed';
    const { page, asked } = overlaid(() => {
        const copy = restartConfirmCopy(asks);
        const notes = [{ stop: 'stopped', serving: false, error: 'quill: exit 1' }, { stop: 'none', serving: false }].map((receipt) => restartOutcomeNote(receipt, { daemon: GONE }).text);
        return renderConfirmDialogDetails(copy.details) + [copy.body, ...notes].map((line) => `<p>${line}</p>`).join('');
    });
    assert.deepEqual(asked.filter((key) => /quill|bbbb/i.test(key)), []);
    assert.match(page.querySelectorAll('dd').find((value) => value.textContent.includes('run-quill')).textContent, /^codex · Settings · running since .* · subagent · task task-quill · run-quill$/);
    for (const key of ['Ouroboros run', 'Serving engine', 'Why the runs are not counted', '{state} since {time}', 'running', 'task {id}',
        'Claudexor stopped and did not start again: {error}.', 'Claudexor did not start.']) assert.ok(asked.includes(key), `${key} is asked for`);
});
