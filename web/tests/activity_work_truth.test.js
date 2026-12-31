import assert from 'node:assert/strict';
import test from 'node:test';

// An answered root under the owner's Pause is a census-only Activity row whose census phase only guesses at a park
// (#2669). The confirmed work whose live episode it is says what is true (the server's work projection, shaped as
// `gateway/work_projection.works_snapshot` sends it): its word and line, the row's own outcome still leading, and only
// the controls that work lists. The browser suite tests/test_owner_pause_ended_members_browser.py renders the same rule
// over a backend-generated projection.
globalThis.document = globalThis.document || { createElement: () => ({}) };
const { initActivity, liveActivityRowHtml } = await import('../modules/activity.js');

const census = (phase, extra = {}) => ({ activity_id: 'root-1', kind: 'managed_task', phase, pause_cause: 'owner',
    status: 'completed', cancelable: true, can_resume: false, started_at: 0, ...extra });
const paused = { code: 'paused_by_owner', text: 'You paused it', since: '2026-11-04T01:00:00+00:00',
    by: { actor: 'owner', text: '', at: '2026-11-04T01:00:00+00:00' } };
const work = (activity, transition, tail, controls) => ({ work_id: 'root-1', room: 1,
    episode: { task_id: 'root-1', live: true }, activity, transition, live: activity === 'working', confirmed: true,
    because: [paused], tails: [tail], controls, release: activity === 'unknown' ? 'none' : 'mind' });
const unconfirmed = (id) => ({ code: 'external_runs_unconfirmed', text: '1 external run may still be running', count: 1,
    ids: [id], kind: 'run', state: 'unknown' });
const running = { code: 'delegated_running', text: '1 external run still working', count: 1, ids: ['run-leaf'],
    kind: 'run', state: 'live' };
const STOP = [{ action: 'stop', target: 'root-1', scope: 'cascade' }];
// The caller's outcome slot, made legible: the chip's word and its quieter second fact.
const slot = (view) => `<chip>${view.text}|${view.secondary || ''}</chip>`;

test('an ended work requires no census row and keeps only its exact projected control', () => {
    const snapshot = { ...work('unknown', 'none', unconfirmed('inv-1'), STOP), because: [], outcome: 'completed',
        name: 'Delivered report', work_id: 'series', episode: { task_id: 'root-1', live: false } };
    const row = liveActivityRowHtml(null, 0, slot, false, snapshot);
    assert.match(row, /Delivered report/);
    assert.match(row, /<chip>Done\|Activity unconfirmed<\/chip>.*1 external run may still be running/);
    assert.match(row, /data-id="root-1" data-root="1" data-tail-work="series"/);
    assert.doesNotMatch(row, /data-resume|data-budget-paused/);
    assert.doesNotMatch(liveActivityRowHtml(null, 0, slot, false, { ...snapshot, controls: [] }), /data-act=/);
    // Its word is the server's fold: `failed` is only a result that was not accepted, `cancelled` a stop or a cut-off.
    for (const [outcome, word] of [['failed', 'Failed'], ['cancelled', 'Stopped']]) {
        assert.match(liveActivityRowHtml(null, 0, slot, false, { ...snapshot, outcome }), new RegExp(`<chip>${word}\\|Activity unconfirmed</chip>`));
    }
});

test('a parked census row says its confirmed work, the outcome leading, never the census guess', () => {
    const row = liveActivityRowHtml(census('budget_paused'), 0, slot, false,
        work('unknown', 'none', unconfirmed('run-leaf'), STOP));
    assert.match(row, /<chip>Done\|Activity unconfirmed<\/chip> · <span data-i18n-skip>You paused it · [^·<]+ · 1 external run may still be running<\/span>/);
    assert.doesNotMatch(row, /Paused|Pausing/);
    assert.match(row, /data-act="task-control" data-id="root-1"/, 'its work lists Stop: the row offers it');
    // The run seen running: the work says the Pause is still settling.
    const live = liveActivityRowHtml(census('budget_pausing', { live: true }), 0, slot, false,
        work('working', 'pausing', running, [{ action: 'pause', target: 'root-1' }, ...STOP]));
    assert.match(live, /<chip>Done\|Pausing…<\/chip> · <span data-i18n-skip>You paused it · [^·<]+ · 1 external run still working<\/span>/);
});

test('a work that lists no control offers none: no trigger, so no generic Stop or Resume', () => {
    const row = liveActivityRowHtml(census('budget_paused'), 0, slot, false,
        work('unknown', 'none', unconfirmed('inv-1'), []));
    assert.match(row, /Activity unconfirmed/);
    assert.doesNotMatch(row, /data-act="task-control"/);
    // Positive control: without a confirmed work the row keeps its census word and the shared control.
    const unread = liveActivityRowHtml(census('budget_paused', { status: undefined }), 0, null);
    assert.match(unread, /<span data-i18n-skip>Paused<\/span>/);
    assert.match(unread, /data-act="task-control" data-id="root-1" data-root="1" data-budget-paused="1"/);
});

test('a late row takes its state and line from the work; rows that are not parked keep their census words', () => {
    const late = { title: 'Audit the release', answered_at: '' };
    const unknown = liveActivityRowHtml(census('budget_paused', { late_work: late }), 0, slot, false,
        work('unknown', 'none', unconfirmed('run-leaf'), STOP));
    // The work's line is already said in the owner's language (work_status.js): the page overlay never reads it again.
    assert.match(unknown, /Remaining work status unknown · answer delivered · <span data-i18n-skip>You paused it · [^·<]+ · 1 external run may still be running<\/span>/);
    assert.doesNotMatch(unknown, /Remaining work paused/);
    const live = liveActivityRowHtml(census('budget_pausing', { late_work: late }), 0, slot, false,
        work('working', 'pausing', running, STOP));
    assert.match(live, /Remaining work pausing · answer delivered · <span data-i18n-skip>You paused it · [^·<]+ · 1 external run still working<\/span>/);
    // A working direct turn is no parked guess: its census words stand, its work beside it unchanged.
    const turn = liveActivityRowHtml({ activity_id: 'turn', kind: 'direct_chat', phase: 'working', started_at: 0 }, 0,
        null, false, { ...work('working', 'none', running, STOP), episode: { task_id: 'turn', live: true } });
    assert.match(turn, /data-act="task-control" data-id="turn" data-root="1"/);
    assert.doesNotMatch(turn, /data-tail-work/);
    assert.match(turn, /<span class="ui-row-meta activity-sub"><span class="status-mark activity-mark"[^>]*>(?:<i><\/i>){3}<\/span><span data-i18n-skip>Working<\/span><\/span>/);
});

test('a work the server marks with an unbound start arms its Stop trigger with the truthful confirmation (#3428)', () => {
    const ended = { ...work('unknown', 'none', unconfirmed('inv-1'), STOP), because: [], outcome: 'completed',
        name: 'Delivered report', episode: { task_id: 'root-1-c', live: false } };
    assert.doesNotMatch(liveActivityRowHtml(null, 0, slot, false, ended), /data-unbound-start/,
        'without the server fact the ordinary bound-run confirmation stays');
    const row = liveActivityRowHtml(null, 0, slot, false, { ...ended, unbound_start: true });
    assert.match(row, /data-act="task-control" data-id="root-1-c"[^>]*data-tail-work="root-1" data-unbound-start="1"/);
    assert.match(row, /data-task-control-direct="1">Stop now<\/button>/, 'one projected Stop opens confirmation directly');
});

test('an incomplete work projection never proves the Activity list empty (#3428)', async (t) => {
    const { setup } = await import('./dashboard_dom_fixture.js');
    const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => data });
    const { mount, routes, ws } = setup(t);
    routes.set('/api/tasks?queue_only=1', response({ queue: { running: [], pending: [] } }));
    routes.set('/api/schedules', response({ tasks: [] }));
    routes.set('/api/services/kept', response({ services: [], complete: true }));
    const state = (extra) => response({ bg_consciousness_enabled: false, active_chat_activities: [],
        active_chat_activities_complete: true, works: [], ...extra });
    const queue = () => mount.querySelector('[data-activity-section="queue"]');
    const activity = initActivity({ mount, ws });

    routes.set('/api/state', state({ works_complete: true }));
    await activity.refresh();
    assert.match(queue().textContent, /Nothing running or queued/, 'both sources complete: the list proves empty');

    // The census is complete while the work projection is not (an unreadable delegated custody): an ended
    // task's unconfirmed helper may be missing from the empty works list, so "nothing" is not proven.
    routes.set('/api/state', state({ works_complete: false, works_gaps: [{ reason: 'delegated_custody_unavailable' }] }));
    await activity.refresh();
    assert.doesNotMatch(queue().textContent, /Nothing running or queued/);
    assert.match(queue().textContent, /Queue empty; work status unknown/);

    // An incomplete census keeps its own words, whatever the projection says.
    routes.set('/api/state', state({ active_chat_activities_complete: false, works_complete: true }));
    await activity.refresh();
    assert.match(queue().textContent, /Queue empty; live turns unknown/);
    activity.destroy();
});

/** Gives the page what a task's real menu needs of it (boxes, a viewport, its watcher). `press(button)` opens and answers it. */
function menusOf(t, { mount, document, window }) {
    const previousObserver = globalThis.IntersectionObserver, create = document.createElement;
    t.after(() => { globalThis.IntersectionObserver = previousObserver; });
    const rect = () => ({ top: 40, left: 40, right: 160, bottom: 70, width: 120, height: 30 });
    document.createElement = (tag) => Object.assign(create(tag), { getBoundingClientRect: rect, style: { setProperty() {} } });
    Object.assign(window, { innerWidth: 1024, innerHeight: 768, clearTimeout: globalThis.clearTimeout });
    globalThis.IntersectionObserver = class { observe() {} takeRecords() { return []; } disconnect() {} };
    const menu = () => document.body.querySelector('.task-control-menu');
    return { menu, press: async (button) => {
        button.getBoundingClientRect = rect;
        await mount.fire('click', { target: button });
        return menu();
    } };
}

test('Activity rechecks each work control against accepted state before queue repaint', async (t) => {
    const { setup } = await import('./dashboard_dom_fixture.js');
    const { closeTaskControlMenu } = await import('../modules/task_control_menu.js');
    let activity;
    t.after(() => { closeTaskControlMenu(); activity?.destroy(); });
    const { mount, routes, calls, ws, document, window } = setup(t);
    const { menu, press } = menusOf(t, { mount, document, window });

    const response = (data) => ({ ok: true, status: 200, json: async () => data });
    const queueUrl = '/api/tasks?queue_only=1';
    const queue = response({ queue: { running: [], pending: [] } });
    const stops = ['prior-two', 'prior-one'].map((target) => ({ action: 'stop', target, scope: 'cascade' }));
    const state = (pauseTarget, position) => response({ supervisor_ready: true, works_complete: true,
        bg_consciousness_enabled: false, bg_consciousness_state: { position },
        active_chat_activities: [], active_chat_activities_complete: true,
        works: [{ ...work('working', 'none', running, [{ action: 'pause', target: pauseTarget, scope: 'cascade' }, ...stops]),
            name: 'Report follow-up', work_id: 'report-work', outcome: 'completed', because: [],
            episode: { task_id: 'report-latest', live: false } }],
    });
    routes.set(queueUrl, queue);
    routes.set('/api/schedules', response({ tasks: [] }));
    routes.set('/api/services/kept', response({ services: [], complete: true }));
    routes.set('/api/tasks/report-latest', response({ status: 'completed' }));
    for (const { target } of stops) routes.set(`/api/tasks/${target}/cancel`, response({ ok: true }));
    activity = initActivity({ mount, ws });
    const anchor = () => mount.querySelector('[data-tail-work="report-work"]');
    const settle = () => new Promise((resolve) => setImmediate(resolve));

    const pressDuringRefresh = async (action, expected) => {
        routes.set('/api/state', state('prior-one', 'Initial state'));
        await activity.refresh();
        const button = anchor(), portal = await press(button);
        const item = portal?.querySelectorAll('[role="menuitem"]').find((row) => row.dataset.taskControl === action);
        assert.ok(item, `${action} is offered in the original menu`);

        let releaseRows;
        routes.set(queueUrl, new Promise((resolve) => { releaseRows = resolve; }));
        routes.set('/api/state', state('prior-two', 'Updated state'));
        const repaint = activity.refresh();
        try {
            await settle();
            assert.match(mount.querySelector('[data-activity-section="background"]').textContent, /Updated state/);
            assert.equal(anchor(), button, 'the queue row has not been repainted yet');
            assert.equal(menu(), portal, 'the original menu is still on screen');
            routes.set(queueUrl, queue); // release future reads, leaving this refresh blocked
            const since = calls.length;
            await item.fire('click', { stopPropagation() {} });
            await settle();
            assert.deepEqual(calls.slice(since).filter((url) => /\/(pause|cancel|resume)$/.test(url)), expected);
        } finally {
            releaseRows(queue);
            await repaint;
        }
    };
    await pressDuringRefresh('pause', []);
    await pressDuringRefresh('stop_now', ['/api/tasks/prior-two/cancel', '/api/tasks/prior-one/cancel']);
});

test('a queue row no work speaks for offers Pause while its task will go on by itself', async (t) => {
    const { setup } = await import('./dashboard_dom_fixture.js');
    const { closeTaskControlMenu } = await import('../modules/task_control_menu.js');
    let activity;
    t.after(() => { closeTaskControlMenu(); activity?.destroy(); });
    const { mount, routes, ws, document, window } = setup(t);
    const { press } = menusOf(t, { mount, document, window });
    const response = (data) => ({ ok: true, status: 200, json: async () => data });
    const id = 'root-1';
    // One helper nobody can confirm keeps the whole work unconfirmed: its controls are not offered, the root's own state is known.
    const show = (more) => routes.set('/api/state', response({ supervisor_ready: true, works_complete: true, active_chat_activities: [], active_chat_activities_complete: true,
        works: [{ ...work('unknown', 'none', running, []), confirmed: false, work_id: 'w', episode: { task_id: id, live: true },
            members: { ids: [id], states: { [id]: { activity: 'paused', confirmed: true, tails: [], turn: [], because: [{ code: 'spending_limit', text: 'Spending limit reached' }], ...more } } } }] }));
    routes.set('/api/tasks?queue_only=1', response({ queue: { running: [], pending: [{ id, task: { id } }] } }));
    routes.set('/api/schedules', response({ tasks: [] }));
    routes.set('/api/services/kept', response({ services: [], complete: true }));
    routes.set(`/api/tasks/${id}`, response({ status: 'scheduled' }));
    show({ returns_on: '2100-12-31T21:00:00+00:00' });
    activity = initActivity({ mount, ws });
    await activity.refresh();
    const button = () => mount.querySelector(`[data-act="task-control"][data-id="${id}"]`);
    assert.match(button().closest('.activity-row').textContent, /Monthly limit reached · goes on by itself on January 1/);
    const offered = (await press(button())).querySelectorAll('[role="menuitem"]').map((row) => row.dataset.taskControl);
    assert.deepEqual(offered, ['pause', 'stop_now']);
    closeTaskControlMenu();
    show({});
    await activity.refresh();
    assert.equal(button().textContent, 'Stop now', 'one that waits for a person is stopped by its one act, as today');
});

function setDictionary(applyPayload, payload) {
    const dom = globalThis.document;
    try { globalThis.document = undefined; applyPayload(payload); } finally { globalThis.document = dom; }
}

test('Activity says one translated duration while the clocks agree, both where they differ, none without an origin', async (t) => {
    const { setup } = await import('./dashboard_dom_fixture.js');
    const { applyPayload, currentPayload } = await import('../modules/i18n.js');
    const previous = currentPayload();
    let activity;
    t.after(() => { try { activity?.destroy(); } finally { setDictionary(applyPayload, previous); } });
    setDictionary(applyPayload, { language: 'ru', entries: {
        '{elapsed} elapsed · {execution} counted as execution': { text: 'прошло {elapsed} · засчитано как выполнение {execution}' },
        '{elapsed} elapsed · {execution} counted as execution, including earlier runs': { text: 'прошло {elapsed} · засчитано как выполнение {execution}, с прошлыми запусками' },
        '{n} min': { text: '{n} мин' }, '{n} h': { text: '{n} ч' }, '{n}s': { text: '{n} с' },
    } });
    const { mount, routes, ws } = setup(t);
    const response = (data) => ({ ok: true, status: 200, json: async () => data });
    const rows = (entries) => Object.entries(entries).map(([id, clocks]) => ({ id, ...clocks, task: { id } }));
    const recorded = { started_at: 1700000000, runtime_sec: 120, execution_sec: 0 };
    routes.set('/api/tasks?queue_only=1', response({ queue: {
        running: rows({ recorded, carried: { ...recorded, runtime_sec: 240, execution_sec: 7200 },
            same: { ...recorded, runtime_sec: 59.5, execution_sec: 59.496 }, negative: { ...recorded, execution_sec: -1 },
            legacy: { runtime_sec: 120, execution_sec: 7200 }, missing: { started_at: 0, runtime_sec: 0, execution_sec: 600 },
            invalid: { ...recorded, runtime_sec: null }, justStarted: { ...recorded, runtime_sec: 0 },
            // A malformed JSON clock that throws when coerced: absent, never a failed refresh.
            hostile: { ...recorded, execution_sec: { valueOf: null, toString: null } } }),
        pending: rows({ pending: recorded }),
    } }));
    routes.set('/api/state', response({ bg_consciousness_enabled: false }));
    routes.set('/api/schedules', response({ tasks: [] }));
    routes.set('/api/services/kept', response({ services: [], complete: true }));
    activity = initActivity({ mount, ws });
    await activity.refresh();
    const metadata = (id) => mount.querySelector(`[data-row-key="${id}"]`).querySelector('.activity-sub').textContent;
    // Both shown clocks keep their own number and unit together (a no-break space, #5506); the template's own
    // spaces are untouched.
    assert.match(metadata('recorded'), / · прошло 2\u00a0мин · засчитано как выполнение 0\u00a0с$/);
    assert.match(metadata('carried'), / · прошло 4\u00a0мин · засчитано как выполнение 2\u00a0ч, с прошлыми запусками$/);
    // Equal in words, a negative, malformed or legacy origin-less execution: the bare duration, as before (#4368).
    for (const [id, words] of [['same', '1 мин'], ['negative', '2 мин'], ['hostile', '2 мин'], ['legacy', '2 мин'], ['justStarted', '0 с']]) {
        assert.match(metadata(id), new RegExp(` · ${words}$`), id);
        assert.doesNotMatch(metadata(id), /прошло|выполнение/, id);
    }
    for (const id of ['missing', 'invalid', 'pending']) assert.doesNotMatch(metadata(id), /\d|прошло|выполнение/, id);
});

test('Activity uses only its own numbered wake title, without renaming a neighbour or a Continue', async (t) => {
    const { setup } = await import('./dashboard_dom_fixture.js');
    const { applyPayload, currentPayload } = await import('../modules/i18n.js');
    const previous = currentPayload();
    let activity;
    t.after(() => { try { activity?.destroy(); } finally { setDictionary(applyPayload, previous); } });
    setDictionary(applyPayload, { language: 'ru', entries: { 'code:task.title.own_time': { text: 'Своё время' } } });
    const { mount, routes, ws } = setup(t);
    const response = (data) => ({ ok: true, status: 200, json: async () => data });
    const queueTask = (id, attempt, suggested_name, metadata) => ({ id, attempt, type: 'task',
        task: { id, suggested_name, metadata } });
    const peer = queueTask('literal', 1, 'Own time');
    const next = queueTask('successor', 1, 'Continue: Own time',
        { continuation: { work_id: 'predecessor', work_name: 'Own time' } });
    const projected = { text: 'Own time', task_attempt: 1, own_time_title: true };
    const activityRow = (id, fields = {}) => census('working', { activity_id: id, task_attempt: 1,
        status: 'running', ...fields });
    routes.set('/api/schedules', response({ tasks: [] }));
    routes.set('/api/services/kept', response({ services: [], complete: true }));
    activity = initActivity({ mount, ws });
    const row = (id) => mount.querySelector(`[data-row-key="${id}"]`);
    const name = (id) => row(id).querySelector('.activity-name').textContent;
    const paint = async (attempt, changed = {}) => {
        routes.set('/api/tasks?queue_only=1', response({ queue: {
            running: [queueTask('wake', attempt, 'Wake order'), peer, next], pending: [],
        } }));
        routes.set('/api/state', response({ bg_consciousness_enabled: false, works: [], works_complete: true,
            active_chat_activities: [activityRow('wake', { run_title: projected, ...changed }),
                activityRow('literal'), activityRow('successor', { run_title: projected })],
            active_chat_activities_complete: true }));
        await activity.refresh();
    };

    await paint(1);
    assert.deepEqual(['wake', 'literal', 'successor'].map(name), ['Своё время', 'Own time', 'Own time']);
    const neighbourControl = row('literal').querySelector('[data-act="task-control"]');
    assert.equal(neighbourControl.getAttribute('data-id'), 'literal');
    assert.equal(row('literal').querySelector('.activity-name').hasAttribute('data-i18n-authored'), true);
    for (const attempt of [2, undefined]) {
        await paint(attempt);
        assert.equal(name('wake'), 'Wake order');
    }
    await paint(1, { run_title: { text: 'Own time', task_attempt: 1 } });
    assert.equal(name('wake'), 'Own time');
    assert.equal(name('literal'), 'Own time');
    assert.ok(row('literal').querySelector('[data-act="task-control"]') === neighbourControl);
});

test('Background shows a wake reason as a value, never in the text the page overlay offers', async (t) => {
    const { setup } = await import('./dashboard_dom_fixture.js');
    let activity;
    t.after(() => activity?.destroy());
    const { mount, routes, ws } = setup(t);
    const response = (data) => ({ ok: true, status: 200, json: async () => data });
    routes.set('/api/tasks?queue_only=1', response({ queue: { running: [], pending: [] } }));
    routes.set('/api/schedules', response({ tasks: [] }));
    routes.set('/api/services/kept', response({ services: [], complete: true }));
    activity = initActivity({ mount, ws });
    const reason = 'Pebble gate', error = 'Teapot ledger offline', time = '14:20';
    const sub = () => mount.querySelector('[data-activity-section="background"]').querySelector('.activity-sub');
    // What the overlay reads: everything outside [data-i18n-skip] (i18n.js EXCLUDE_SELECTOR).
    const offered = (node) => [...node.querySelectorAll('[data-i18n-skip]')]
        .filter((el) => !el.parentElement.closest('[data-i18n-skip]'))
        .reduce((text, el) => text.replace(el.textContent, ''), node.textContent);
    for (const [bg, value] of [
        [{ status: 'wake_rejected', last_wake_outcome: `rejected:${reason}`,
            detail: `The last wake-up was refused (${reason}); next attempt at ${time}.`,
            detail_notice: { code: 'wake_rejected', template: 'The last wake-up was refused ({reason}); next attempt at {time}.',
                values: { reason, time } } }, reason],
        [{ status: 'allowance_unknown', last_wake_outcome: 'skipped:allowance_unknown',
            detail: `The usage ledger could not be read (${error}); retry at ${time}.`,
            detail_notice: { code: 'allowance_unknown', template: 'The usage ledger could not be read ({reason}); retry at {time}.',
                values: { reason: error, time } } }, error],
        // A server without the notice: its English is shown as it is, still never offered.
        [{ status: 'owner_chat_unknown', last_wake_outcome: 'skipped:owner_chat_unknown',
            detail: `The owner chat could not be read (${error}); retry at ${time}.` }, error],
    ]) {
        routes.set('/api/state', response({ bg_consciousness_enabled: true, works: [], works_complete: true,
            active_chat_activities: [], active_chat_activities_complete: true,
            bg_consciousness_state: { position: 'Also on its own and in places', last_wake_at: '2026-12-06T10:00:00Z', ...bg } }));
        await activity.refresh();
        assert.ok(sub().textContent.includes(value), `${bg.status}: the reason is shown`);
        assert.ok(!offered(sub()).includes(value), `${bg.status}: the overlay is never offered it`);
    }
});

// Left open, Activity follows the state the page reads anyway (state_snapshots.js): the page's own reader and sequencer
// bring every body here, with no refresh, focus or page event of Activity's own.
const QUEUE = '/api/tasks?queue_only=1';
const busy = (id, name, extra = {}) => ({ ...work('working', 'none', running, STOP), work_id: id, name, because: [], tails: [],
    episode: { task_id: id, live: true }, members: { ids: [id], states: { [id]: { activity: 'working', transition: 'none' } } }, ...extra });
const REPORT = busy('report', 'Quarterly report'), LETTER = busy('letter', 'Letter'), NOTES = busy('notes', 'Release notes');

async function openActivity(t, first) {
    const { setup } = await import('./dashboard_dom_fixture.js');
    const { createStateSnapshotSequencer, readStateSnapshot } = await import('../modules/state_snapshots.js');
    const { closeTaskControlMenu: closeMenu } = await import('../modules/task_control_menu.js');
    let activity;
    t.after(() => { closeMenu(); activity.destroy(); });
    const { mount, routes, calls, ws, document, window } = setup(t);
    const snapshots = createStateSnapshotSequencer(() => {});
    const reply = (data) => ({ ok: true, status: 200, json: async () => structuredClone(data) });
    const settle = async () => { for (let i = 0; i < 4; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    let state, queue, held = null;
    // What the server knows now: its works and the rows of its published queue.
    const say = ({ works, rows = works, ...extra }) => {
        state = { supervisor_ready: true, works_complete: true, active_chat_activities: [], active_chat_activities_complete: true,
            bg_consciousness_enabled: false, running_count: rows.length, pending_count: 0, works, ...extra };
        queue = { queue: { pending: [], running: rows.map((row) => ({ id: row.work_id, attempt: 1, type: 'task', 
            task: { id: row.work_id, suggested_name: row.name } })) } };
    };
    const sent = (data) => { if (!data) throw new TypeError('offline'); return reply(data); };
    say(first);
    routes.set('/api/state', async () => sent(state));
    routes.set(QUEUE, () => { const now = queue; return held ? new Promise((go) => { held.push(() => go(reply(now))); }) : Promise.resolve(now).then(sent); });
    routes.set('/api/schedules', reply({ tasks: [] }));
    routes.set('/api/services/kept', reply({ services: [], complete: true }));
    routes.set('/api/tasks/report', reply({ status: 'running' }));
    activity = initActivity({ mount, ws, stateSnapshots: snapshots });
    await activity.refresh();
    calls.length = 0;
    const section = mount.querySelector('[data-activity-section="queue"]');
    return { activity, mount, ws, document, window, calls, section, settle, say, closeMenu,
        rows: () => section.querySelectorAll('.activity-row').map((row) => ['.activity-name', '.activity-sub'].map((part) => row.querySelector(part).textContent).join(': ')),
        status: () => section.querySelector('.activity-read-status').textContent,
        asked: () => calls.filter((url) => url === QUEUE).length,
        /** One state read of the page lands with `next` (null: it fails); `unread` leaves the queue unreadable. */
        hear: async (next, { unread = false } = {}) => {
            if (next) say(next); else state = null;
            if (unread) queue = null;
            await readStateSnapshot(snapshots, snapshots.begin());
            await settle();
        },
        /** The page asks for its state now and hears this answer only when the returned call lets it land. */
        slowState: (next) => {
            say(next);
            let land;
            const now = state, gate = new Promise((go) => { land = go; }), route = routes.get('/api/state');
            routes.set('/api/state', () => gate.then(() => reply(now)));
            const read = readStateSnapshot(snapshots, snapshots.begin());
            routes.set('/api/state', route);
            return async () => { land(); await read; await settle(); };
        },
        /** Queue reads wait from here on; `answer(n)` lets the oldest n go, each with the rows of the moment it was asked. */
        hold: () => { held = []; },
        answer: async (n = 1) => { held.splice(0, n).forEach((go) => go()); await settle(); } };
}

test('left open, Activity looks again at every state while something works, once more after it stopped, and then no more', async (t) => {
    const page = await openActivity(t, { works: [] });
    await page.hear({ works: [] });
    assert.equal(page.asked(), 0, 'nothing works: nothing is asked');
    await page.hear({ works: [REPORT] });
    assert.deepEqual([page.rows(), page.asked()], [['Quarterly report: Working'], 1]);
    await page.hear({ works: [{ ...REPORT, because: [{ code: 'no_progress', text: 'No recorded progress' }] }] });
    assert.deepEqual([page.rows(), page.asked()], [['Quarterly report: Working · No recorded progress'], 2]);
    await page.hear({ works: [] });
    assert.match(page.section.textContent, /Nothing running or queued\./);
    await page.hear({ works: [] });
    assert.equal(page.asked(), 3);
    assert.deepEqual(page.calls.filter((url) => url !== QUEUE), Array(5).fill('/api/state'),
        'schedules and kept services keep their own reads, and no state is read but the page’s own');
});

test('one queue read at a time: the states that come meanwhile make one more, and an answer is drawn with the newest of them', async (t) => {
    const page = await openActivity(t, { works: [REPORT] });
    page.hold();
    await page.hear({ works: [REPORT, LETTER] });
    await page.hear({ works: [REPORT, LETTER, NOTES] });
    await page.hear({ works: [{ ...LETTER, activity: 'waiting' }], rows: [LETTER] });
    assert.deepEqual([page.asked(), page.section.getAttribute('aria-busy')], [1, 'true']);
    await page.answer();
    assert.deepEqual([page.rows().at(-1), page.asked()], ['Letter: Waiting', 2], 'the row its rows still name says what is true by now');
    await page.answer();
    assert.deepEqual([page.rows(), page.asked(), page.section.hasAttribute('aria-busy')], [['Letter: Waiting'], 2, false]);
});

test('a read that fails ends no work: the rows stay, and the next good state looks', async (t) => {
    const page = await openActivity(t, { works: [REPORT] });
    await page.hear(null);
    assert.deepEqual([page.rows(), page.asked(), page.status()], [['Quarterly report: Working'], 0, '']);
    await page.hear({ works: [] }, { unread: true });
    assert.deepEqual([page.rows(), page.asked()], [['Quarterly report: Working'], 1]);
    assert.match(page.status(), /^Could not refresh\. Previously loaded values shown/);
    await page.hear({ works: [] });
    assert.deepEqual([page.rows(), page.asked(), page.status()], [[], 2, '']);
});

test('a closed socket, a host still starting or a list cut short never says that nothing runs over rows that stood', async (t) => {
    const page = await openActivity(t, { works: [REPORT] });
    const online = page.ws.isConnected;
    for (const [what, gap] of [['the socket is down', {}], ['still starting', { supervisor_ready: false }], ['works left out', { works_complete: false }]]) {
        if (what === 'the socket is down') page.ws.isConnected = () => false;
        await page.hear({ works: [], ...gap });
        assert.deepEqual(page.rows(), ['Quarterly report: Working'], what);
        assert.match(page.status(), /^Could not refresh\./, what);
        await page.activity.refresh();
        assert.deepEqual(page.rows(), ['Quarterly report: Working'], `${what}: nor does a full refresh`);
        page.ws.isConnected = online;
    }
    await page.hear({ works: [] });
    assert.deepEqual([page.rows(), page.status()], [[], '']);
    assert.match(page.section.textContent, /Nothing running or queued\./);
});

test('a full refresh takes the place of the read on its way, and a state it is newer than never draws over it', async (t) => {
    const page = await openActivity(t, { works: [REPORT] });
    page.hold();
    await page.hear({ works: [REPORT, LETTER] });
    page.say({ works: [LETTER] });
    const refreshed = page.activity.refresh();
    await page.settle();
    await page.answer();
    assert.deepEqual(page.rows(), ['Quarterly report: Working'], 'the older answer draws nothing');
    await page.answer();
    await refreshed;
    assert.deepEqual([page.rows(), page.asked()], [['Letter: Working'], 2]);
    // The page asked for a state before this refresh and hears it after: the refresh knew more.
    const late = page.slowState({ works: [REPORT] });
    page.say({ works: [NOTES] });
    const again = page.activity.refresh();
    await page.settle();
    await page.answer();
    await again;
    await late();
    await page.answer();
    assert.deepEqual(page.rows(), ['Release notes: Working']);
    // A work that only a refresh saw is no row for good.
    await page.hear({ works: [] });
    await page.answer();
    assert.deepEqual(page.rows(), []);
});

test('an open menu and its row stay under the pointer: what comes meanwhile is drawn by the first state after it closes', async (t) => {
    const offered = busy('report', 'Quarterly report', { controls: ['pause', 'stop'].map((action) => ({ action, target: 'report', scope: 'cascade' })) });
    const page = await openActivity(t, { works: [LETTER, offered] }), { press } = menusOf(t, page);
    const openMenu = async () => assert.ok(await press(page.section.querySelector('[data-act][data-id="report"]')), 'its menu is open');
    await openMenu();
    await page.hear({ works: [offered] });  // the work above it ends
    assert.deepEqual([page.rows(), page.asked()], [['Letter: Working', 'Quarterly report: Working'], 0]);
    page.closeMenu();
    await page.hear({ works: [offered] });
    assert.deepEqual([page.rows(), page.asked()], [['Quarterly report: Working'], 1]);
    // Opened while the queue is being read again, it holds its row as well.
    page.hold();
    await page.hear({ works: [NOTES, offered] });
    await openMenu();
    await page.answer();
    assert.deepEqual([page.rows(), page.section.hasAttribute('aria-busy')], [['Quarterly report: Working'], false]);
    page.closeMenu();
    await page.hear({ works: [NOTES, offered] });
    await page.answer();
    assert.deepEqual([page.rows(), page.asked()], [['Release notes: Working', 'Quarterly report: Working'], 3]);
});

test('out of sight Activity asks for nothing', async (t) => {
    const page = await openActivity(t, { works: [REPORT] });
    page.mount.setAttribute('data-leaving', '');  // its window folds away, the page still drawn
    await page.hear({ works: [] });
    page.mount.removeAttribute('data-leaving');
    page.mount.getClientRects = () => [];
    await page.hear({ works: [] });
    assert.deepEqual([page.rows(), page.asked()], [['Quarterly report: Working'], 0]);
});
