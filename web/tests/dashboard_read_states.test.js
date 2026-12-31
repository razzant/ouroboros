import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { applyPayload, CODE_PREFIX, createTranslator, pendingMisses, SCOPE_SEPARATOR } from '../modules/i18n.js';
import { hostLivePage, settingsShows } from '../modules/live_pages.js';
import { initActivity } from '../modules/activity.js';
import { initLogs } from '../modules/logs.js';
import { summarizeLogEvent } from '../modules/log_events.js';
import { initCosts } from '../modules/costs.js';
import { initDashboard } from '../modules/dashboard.js';
import { initStorage } from '../modules/storage.js';
import { createStateSnapshotSequencer } from '../modules/state_snapshots.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { countedFilterFaults } from './helpers/shared_parts.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => data });
const queueUrl = '/api/tasks?queue_only=1';
// Explicit gateway projection fixtures; Activity no longer re-derives stops from queue reason names.
const projectedWork = (id, activity = 'working', extra = {}) => ({ work_id: id, confirmed: true,
    activity, transition: 'none', because: [], tails: [], episode: { task_id: id, live: true },
    controls: activity === 'paused' ? [{ action: 'resume', target: id }] : [], ...extra });
const backgroundUrl = '/api/state';
const schedulesUrl = '/api/schedules';
const keptUrl = '/api/services/kept';
const logUrl = (name) => `/api/logs/${name}?view=compact&limit=150`;
const settle = () => new Promise((resolve) => setImmediate(resolve));
const section = (mount, name) => mount.querySelector(`[data-activity-section="${name}"]`);
const message = (node) => node.querySelector('.ui-status').textContent;

function emptyActivity(routes) {
    routes.set(queueUrl, response({ queue: { running: [], pending: [] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [], active_chat_activities_complete: true }));
    routes.set(schedulesUrl, response({ tasks: [] }));
    routes.set(keptUrl, response({ services: [], complete: true, note: '' }));
}

test('Activity task list waits for migration and refreshes itself after publication', async t => {
    const { mount, routes, ws, calls, toasts } = setup(t);
    emptyActivity(routes);
    routes.set(queueUrl, response({ reason_code: 'migrating' }, 503));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    assert.equal(message(section(mount, 'queue')), 'Saved tasks are being upgraded…');
    assert.deepEqual(toasts(), []);
    await new Promise(resolve => setTimeout(resolve, 750));
    assert.equal(calls.filter(url => url === queueUrl).length, 2);
    emptyActivity(routes);
    await new Promise(resolve => setTimeout(resolve, 750));
    assert.equal(calls.filter(url => url === queueUrl).length, 3);
    assert.equal(message(section(mount, 'queue')), '');
    assert.match(section(mount, 'queue').textContent, /Nothing running or queued/);
    await new Promise(resolve => setTimeout(resolve, 750));
    assert.equal(calls.filter(url => url === queueUrl).length, 3);
    routes.set(queueUrl, response({ reason_code: 'migrating' }, 503));
    await activity.refresh();
    activity.destroy();
    await new Promise(resolve => setTimeout(resolve, 750));
    assert.equal(calls.filter(url => url === queueUrl).length, 4, 'destroy cancels migration retries');
});

test('Activity, the Dashboard\'s first page, reads once it is in view after a navigation settles, and only then', async (t) => {
    const { mount, routes, ws, window, calls } = setup(t);
    emptyActivity(routes);
    const content = new NodeStub(); content.id = 'content'; mount.appendChild(content);
    const state = { activePage: 'chat', dashboardActiveSubtab: 'activity' };
    const layers = new Map();
    const dashboard = initDashboard({ state, layers: { push: (layer) => layers.set(layer.id, layer), remove: (id) => layers.delete(id) } });
    const panel = dashboard.page.querySelector('#dashboard-panel-activity');
    // Its panel has a box while the Dashboard is the page shown on it, beside the list (two panes) or opened as a level.
    let twoPanes = true;
    panel.getClientRects = () => (state.activePage === 'dashboard' && !panel.hidden
        && (twoPanes || dashboard.page.dataset.sectionView === 'page') ? [{ width: 1 }] : []);
    const activity = initActivity({ mount: panel, ws, state });  // the app's context, as app.js passes it
    const reads = () => calls.filter((url) => url === queueUrl).length;
    const settled = async () => { for (let i = 0; i < 8; i += 1) await settle(); };
    // One navigation as the shell commits it (app.js commitPage): the place is announced, then a jump names its page.
    const go = async (page, tab = '') => {
        state.activePage = page;
        window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } }));
        if (tab) dashboard.activateTab(tab);
        await settled();
    };
    await go('dashboard', 'activity');
    assert.equal(reads(), 1, 'a jump to Activity, already the page it opens on, reads once for its two events');
    assert.match(section(panel, 'queue').textContent, /Nothing running or queued/);
    await go('settings');
    await go('dashboard');
    assert.equal(reads(), 2, 'a visit with no tab event (the Dashboard pressed, or returned to) reads the page in front');
    await go('settings');
    await go('dashboard', 'costs');
    assert.equal(reads(), 2, 'a jump to Costs reads nothing for the Activity it passed on the way');
    await go('settings');
    await go('dashboard');
    window.dispatchEvent(new CustomEvent('ouro:page-shown'));  // an event with no detail says nothing either
    await settled();
    assert.equal(reads(), 2, 'Costs chosen earlier: a visit reads nothing for Activity');
    // One column: Back leaves the list alone, and a page has a box only once its row is pressed.
    twoPanes = false;
    layers.get('dashboard-level').onClose();
    const strip = dashboard.page.querySelector('[role="tablist"]');
    await strip.fire('keydown', { target: dashboard.page.querySelector('#dashboard-tab-costs'), key: 'Home', preventDefault() {} });
    await settled();
    assert.equal(state.dashboardActiveSubtab, 'activity');
    assert.equal(reads(), 2, 'Home selects Activity on one column\'s list without drawing it: nothing is read');
    await strip.fire('click', { target: dashboard.page.querySelector('#dashboard-tab-activity') });
    await settled();
    assert.equal(reads(), 3, 'pressed, its page opens and reads once');
    activity.destroy();
    await go('settings');
    await go('dashboard', 'activity');
    assert.equal(reads(), 3, 'a destroyed page hears nothing');
    dashboard.destroy();
});

test('Activity names known non-Project scope waits without implying a Project', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(queueUrl, response({ queue: { running: [], pending: [{ id: 'main', task: {
        title: 'Original work', _project_scope_none: true,
        project_admission_hold: { label: 'Waiting for task scope verification', detail: '<bindings unavailable>' },
    } }] } }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    assert.match(mount.textContent, /Waiting for task scope verification/);
    assert.doesNotMatch(mount.textContent, /Waiting for Project verification/);
    assert.match(mount.textContent, /&lt;bindings unavailable&gt;/);
});

test('Activity names a run as its card does, keeps the whole order behind Details, and refreshes without a word', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const order = 'Complete two confirmed recovery defects\nof the existing candidate <exact tree>.';
    routes.set(queueUrl, response({ queue: { running: [
        { id: 'named', type: 'task', runtime_sec: 60, task: { id: 'named', suggested_name: 'Complete two confirmed recovery defects', text: order } },
    ], pending: [{ task: { id: 'short', suggested_name: 'Continue the project', text: 'Continue the project.' } }] } }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const rows = section(mount, 'queue').querySelectorAll('.activity-row');
    assert.equal(rows[0].querySelector('.activity-name').textContent, 'Complete two confirmed recovery defects');
    const details = rows[0].querySelector('details');
    assert.equal(details.querySelector('summary').textContent, 'Details');
    assert.match(details.querySelector('.activity-order').textContent, /of the existing candidate &lt;exact tree&gt;\./);
    assert.doesNotMatch(rows[0].querySelector('.activity-name').textContent, /exact tree/, 'never the whole order as its title');
    assert.equal(rows[1].querySelector('details'), null, 'an order its name already says keeps no copy behind Details');
    // A refresh reads silently (aria-busy only): no line comes and goes under the heading and moves the rows.
    details.open = true;
    const again = activity.refresh();
    assert.equal(message(section(mount, 'queue')), '');
    await again;
    assert.equal(section(mount, 'queue').querySelector('.activity-row').querySelector('details').hasAttribute('open'), true, 'an open Details stays open');
});

test('Activity names a continued run by its work and a nameless one as such, by typed facts; days read as days; the word task goes', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    // A continuation's typed facts (its admission's stamp); a work nobody named carries its own id as its name.
    const continued = (id, workId, workName) => ({ id, root_task_id: id, title: `Continue: ${workName}`, suggested_name: `Continue: ${workName}`,
        metadata: { continuation: { predecessor_task_id: `${workId}-p`, work_id: workId, work_name: workName } } });
    routes.set(queueUrl, response({ queue: {
        running: [{ id: 'cont-named', type: 'task', runtime_sec: 325680, task: continued('cont-named', 'w1', 'Release notes') }],
        pending: [{ id: 'cont-unnamed', type: 'task', task: continued('cont-unnamed', 'aa5649a9', 'aa5649a9') },
            // An older row without the stamp: its census work (a later episode named by its work's id) says so.
            { id: 'cont-census', type: 'task', task: { id: 'cont-census', root_task_id: 'cont-census', title: 'Continue: bb11cc22' } },
            // A name that merely looks like an id is an author's name and stays.
            { id: 'hex-named', type: 'task', task: { id: 'hex-named', root_task_id: 'hex-named', suggested_name: 'a3f9c2d1' } },
            // Ordinary work an author named with the word themselves, beside the continuations: their words, as written.
            { id: 'authored', type: 'task', task: { id: 'authored', root_task_id: 'authored', suggested_name: 'Continue: French practice' } },
            { id: 'bare', type: 'task', task: { id: 'bare', root_task_id: 'bare', title: 'Continue:' } },
            { id: 'review-1', type: 'review', task: { id: 'review-1', root_task_id: 'review-1', suggested_name: 'Review the change' } }] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [], active_chat_activities_complete: true,
        works: [{ ...projectedWork('bb11cc22', 'queued'), name: 'bb11cc22', episode: { task_id: 'cont-census', live: true } },
            { ...projectedWork('hex-named', 'queued'), name: 'a3f9c2d1' }, { ...projectedWork('authored', 'queued'), name: 'French practice' }] }));
    await initActivity({ mount, ws }).refresh();
    const name = (id) => rowOf(mount, id).querySelector('.activity-name').textContent;
    const sub = (id) => rowOf(mount, id).querySelector('.activity-sub').textContent;
    assert.deepEqual(['cont-named', 'cont-unnamed', 'cont-census', 'hex-named', 'authored', 'bare', 'review-1'].map(name),
        ['Release notes', 'Continued task, not named yet', 'Continued task, not named yet', 'a3f9c2d1', 'Continue: French practice',
            'Continue:', 'Review the change']);
    for (const id of ['cont-named', 'cont-unnamed', 'cont-census']) {
        assert.doesNotMatch(rowOf(mount, id).textContent, /Continue:/, `${id}: the mechanism's prefix is never a continuation's name`);
    }
    assert.match(sub('cont-named'), / · 3 d 18 h$/, 'a run of days reads in days and hours');
    assert.doesNotMatch(section(mount, 'queue').textContent, /· task\b/, 'the generic type says nothing');
    assert.match(sub('review-1'), / · review$/, 'a type that says something stays');
});

test('Activity failed reads stay unknown; independent successful empty state stays empty', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(queueUrl, response({ error: 'offline' }, 503));
    routes.set(backgroundUrl, new Error('offline'));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    assert.match(message(section(mount, 'queue')), /Could not load.*unknown/);
    assert.doesNotMatch(section(mount, 'queue').textContent, /Nothing running/);
    assert.match(message(section(mount, 'background')), /Could not load/);
    assert.equal(section(mount, 'background').querySelectorAll('button').length, 0, 'unknown must not invent Turn on');
    assert.match(section(mount, 'schedules').textContent, /No scheduled tasks/);
    assert.equal(message(section(mount, 'schedules')), '');
    emptyActivity(routes);
    await activity.refresh();
    assert.match(section(mount, 'queue').textContent, /Nothing running or queued/);
    assert.equal(message(section(mount, 'queue')), '');
    assert.equal(section(mount, 'background').querySelector('button').textContent, 'Turn on');
});

test('Activity keeps last-known data and actions on refresh failure, then reconciles recovery', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(schedulesUrl, response({ tasks: [{ id: 'scheduled', name: 'Daily report', enabled: true }] }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const scheduled = section(mount, 'schedules');
    routes.set(schedulesUrl, response({}, 503));
    await activity.refresh();
    assert.match(scheduled.textContent, /Daily report/);
    assert.match(message(scheduled), /Previously loaded.*unknown/);
    assert.ok(scheduled.querySelectorAll('button').every((button) => !button.disabled), 'failed refresh does not remove existing capability');
    assert.equal(section(mount, 'background').querySelector('button').disabled, false);
    routes.set(schedulesUrl, response({ tasks: [{ id: 'scheduled', name: 'Daily report', enabled: false }] }));
    await activity.refresh();
    assert.equal(message(scheduled), '');
    assert.equal(scheduled.querySelector('button').textContent, 'Enable');
    assert.equal(scheduled.querySelector('button').disabled, false);
});

const lifecycleSchedules = [
    { id: 'active', name: 'Active schedule', enabled: true, status: 'active', task: { text: 'Inspect the results\nKeep the full instruction readable.' }, trigger: { type: 'cron', expr: '* * * * *' } },
    { id: 'disabled', name: 'Disabled schedule', enabled: false, status: 'disabled', trigger: { type: 'cron', expr: '* * * * *' } },
    { id: 'withdrawn', name: 'Withdrawn promise', enabled: false, status: 'delete_pending', withdrawal: { restorable: true, work_in_flight: false }, trigger: { type: 'cron', expr: '* * * * *' } },
    { id: 'consumed', name: 'Consumed once', enabled: false, status: 'consumed', consumed: true, retained: true, completed_at: '2026-09-21T00:00:00Z', trigger: { type: 'once', run_at: '2026-09-20T00:00:00Z' } },
];

test('Activity separates standing schedules from retained history and keeps Restore', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(schedulesUrl, response({ tasks: lifecycleSchedules }));
    await initActivity({ mount, ws }).refresh();
    const schedules = section(mount, 'schedules');
    const history = schedules.querySelector('[data-activity-history]');

    // Standing schedules are the list; history is one collapsed disclosure.
    const standing = [...schedules.querySelectorAll('.activity-row')].filter((row) => !history.contains(row));
    assert.equal(standing.length, 2);
    assert.match(standing[0].textContent, /Active schedule[\s\S]*active/);
    assert.equal(standing[0].querySelector('button').textContent, 'Disable');
    assert.equal(standing[0].querySelector('button').dataset.action, 'disable');
    assert.match(standing[1].textContent, /Disabled schedule[\s\S]*disabled/);
    assert.equal(standing[1].querySelector('button').textContent, 'Enable');
    assert.equal(standing[1].querySelector('button').dataset.action, 'restore');
    assert.equal(standing[1].querySelector('button').dataset.done, 'enabled', 'its outcome says the button\'s own word');

    assert.equal(history.hasAttribute('open'), false);
    assert.match(history.querySelector('summary').textContent, /withdrawn \(2\)/);
    const retained = history.querySelectorAll('.activity-row');
    assert.equal(retained.length, 2);
    assert.match(retained[0].textContent, /Withdrawn promise[\s\S]*withdrawn · restorable/);
    assert.equal(retained[0].querySelector('button').textContent, 'Restore');
    // A fired one-shot cannot be re-armed, so it offers no Enable — only Delete.
    assert.match(retained[1].textContent, /Consumed once[\s\S]*consumed/);
    assert.match(retained[1].textContent, /consumed once · history/);
    const consumedButtons = [...retained[1].querySelectorAll('button')].map((b) => b.dataset.act);
    assert.deepEqual(consumedButtons, ['schedule-delete']);
});

test('Activity with only retained rows says so instead of showing an empty list', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(schedulesUrl, response({ tasks: lifecycleSchedules.slice(2) }));
    await initActivity({ mount, ws }).refresh();
    const schedules = section(mount, 'schedules');
    assert.match(schedules.textContent, /No active or disabled schedules\./);
    assert.equal(schedules.querySelector('[data-activity-history]').querySelectorAll('.activity-row').length, 2);
});

test('Activity lifecycle buttons name their action to the one audited endpoint', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(schedulesUrl, response({ tasks: lifecycleSchedules }));
    const sent = [];
    for (const id of ['active', 'withdrawn']) {
        routes.set(`/api/schedules/${id}/action`, (url, init) => {
            sent.push({ url, body: JSON.parse(init.body) });
            return response({ ok: true, changed: true, status: 'updated', audit: 'recorded', running_or_queued: false });
        });
    }
    await initActivity({ mount, ws }).refresh();
    const schedules = section(mount, 'schedules');
    const history = schedules.querySelector('[data-activity-history]');
    await mount.fire('click', { target: schedules.querySelector('[data-act="schedule-toggle"][data-id="active"]') });
    await mount.fire('click', { target: history.querySelector('[data-act="schedule-toggle"][data-id="withdrawn"]') });
    assert.deepEqual(sent.map((entry) => [entry.url, entry.body.action]), [
        ['/api/schedules/active/action', 'disable'],
        ['/api/schedules/withdrawn/action', 'restore'],
    ]);
    // Every change carries a reason; nothing infers the command from that text.
    assert.ok(sent.every((entry) => typeof entry.body.reason === 'string' && entry.body.reason.length > 0));
    // No full-record round trip: a stale read can never overwrite runtime fields.
    assert.equal(sent.every((entry) => !('task' in entry.body) && !('enabled' in entry.body)), true);
});

test('Activity reports what a lifecycle action actually did, delete included', async (t) => {
    const { mount, routes, ws, toasts } = setup(t);
    emptyActivity(routes);
    routes.set(schedulesUrl, response({ tasks: lifecycleSchedules }));
    // Both buttons of the same row read the SAME outcome contract; a refused
    // delete must not read as a silent no-op just because it is a delete.
    const outcomes = [
        { ok: false, changed: false, status: 'not_found', audit: 'not_written' },
        { ok: false, changed: true, status: 'changed_audit_incomplete', audit: 'incomplete',
          detail: 'the change is durable; its audit outcome record could not be written' },
        { ok: true, changed: true, status: 'updated', audit: 'recorded', running_or_queued: true },
        { ok: true, changed: true, status: 'updated', audit: 'recorded', running_or_queued: null },
        { ok: true, changed: true, status: 'deleted', audit: 'recorded', running_or_queued: false },
    ];
    let next = 0;
    for (const id of ['active', 'disabled']) {
        routes.set(`/api/schedules/${id}/action`, () => response(outcomes[next++]));
    }
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const click = async (act, id) => {
        const target = section(mount, 'schedules').querySelector(`[data-act="${act}"][data-id="${id}"]`);
        await mount.fire('click', { target });
    };
    await click('schedule-toggle', 'active');
    assert.match(toasts().at(-1), /did not change anything: not_found/);
    await click('schedule-toggle', 'active');
    assert.match(toasts().at(-1), /audit record is incomplete: the change is durable/);
    await click('schedule-toggle', 'active');
    assert.match(toasts().at(-1), /queued or running and was not cancelled/);
    await click('schedule-toggle', 'active');
    assert.match(toasts().at(-1), /is unknown/);
    // A clean change with nothing in flight has nothing to disclose.
    routes.set('/api/schedules/disabled/action', () => response(outcomes[4]));
    await click('schedule-toggle', 'disabled');
    assert.equal(toasts().length, 4);
});

test('Activity does not call a schedule action applied without a positive changed receipt', async (t) => {
    const { mount, routes, ws, toasts } = setup(t);
    emptyActivity(routes);
    routes.set(schedulesUrl, response({ tasks: lifecycleSchedules }));
    const outcomes = [
        {},
        { ok: false, status: 'not_found' },
    ];
    let next = 0;
    routes.set('/api/schedules/active/action', () => response(outcomes[next++]));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const click = async () => {
        const target = section(mount, 'schedules').querySelector(
            '[data-act="schedule-toggle"][data-id="active"]');
        await mount.fire('click', { target });
    };
    await click();
    assert.match(toasts().at(-1), /server did not say what happened/);
    assert.doesNotMatch(toasts().at(-1), /did not change anything/);
    assert.doesNotMatch(toasts().at(-1), /applied/,
        'an empty success-shaped payload must not disclose an applied mutation');
    await click();
    assert.match(toasts().at(-1), /server did not say what happened/);
    assert.doesNotMatch(toasts().at(-1), /applied/,
        'ok=false without changed=true must not disclose an applied mutation');
});

test('Activity delete requires confirmation and reports the withdrawal receipt', async (t) => {
    const { mount, routes, ws, document, toasts } = setup(t);
    emptyActivity(routes);
    routes.set(schedulesUrl, response({ tasks: [{ ...lifecycleSchedules[0], source: 'skill_manifest', skill: 'demo' }] }));
    const sent = [];
    routes.set('/api/schedules/active/action', (_, init) => {
        sent.push(JSON.parse(init.body));
        return response({ ok: true, changed: true, status: 'withdrawn', audit: 'recorded', running_or_queued: false });
    });
    await initActivity({ mount, ws }).refresh();
    for (const confirmed of [false, true]) {
        const click = mount.fire('click', { target: mount.querySelector('[data-act="schedule-delete"]') });
        const dialog = document.body.querySelector('[role="dialog"]');
        assert.match(dialog.textContent, /stays restorable for a while/);
        assert.equal(sent.length, 0, 'nothing is sent before confirmation');
        await dialog.parentElement.fire('click', { target: dialog.querySelector(confirmed ? '[data-confirm-ok]' : '[data-confirm-cancel]') });
        await click;
        assert.equal(sent.length, confirmed ? 1 : 0);
    }
    assert.deepEqual(sent, [{ action: 'delete', reason: 'owner confirmed Delete from Activity', expected_hold_id: '' }]);
    assert.deepEqual(toasts(), ['Schedule withdrawn.']);
});

test('Activity keeps the retained-history disclosure and focus the owner left open', async (t) => {
    const { mount, routes, ws, calls } = setup(t);
    emptyActivity(routes);
    // A held withdrawal offers only its exact release; the unheld one offers Restore.
    const tasks = [...lifecycleSchedules, { id: 'held', name: 'Held promise', enabled: false, status: 'delete_pending',
        withdrawal: { restorable: false, work_in_flight: false }, trigger: { type: 'cron', expr: '* * * * *' },
        relation: 'related', followup_hold: { hold_id: 'hold-1', reason: 'origin_stopped' }, hold_persisted: true }];
    routes.set(schedulesUrl, response({ tasks }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const schedules = section(mount, 'schedules');
    assert.equal(schedules.querySelector('[data-activity-history]').hasAttribute('open'), false);

    // The owner opens the history and focuses a control inside it.
    const details = schedules.querySelector('[data-activity-history]');
    details.open = true;
    const restore = details.querySelectorAll('button').find((button) => button.textContent === 'Restore');
    restore.focus();

    // A poll rebuilds the markup; it must not re-collapse or drop the focus.
    await activity.refresh();
    const rebuilt = section(mount, 'schedules').querySelector('[data-activity-history]');
    assert.equal(rebuilt.hasAttribute('open'), true, 'a refresh must not close what the owner opened');
    assert.equal(globalThis.document.activeElement.dataset.id, 'withdrawn');
    assert.equal(globalThis.document.activeElement.dataset.act, 'schedule-toggle');
    assert.equal(globalThis.document.activeElement.textContent, 'Restore', 'withdrawal Restore must not become Restore hold');
    rebuilt.querySelector('[data-hold-id]').focus();
    await activity.refresh();
    assert.equal(globalThis.document.activeElement.dataset.holdId, 'hold-1');

    // Collapsing it again is equally durable across the next refresh.
    schedules.querySelector('[data-activity-history]').open = false;
    await activity.refresh();
    assert.equal(section(mount, 'schedules').querySelector('[data-activity-history]').hasAttribute('open'), false);
    const objective = schedules.querySelector('[data-schedule-text]');
    objective.open = true;
    objective.querySelector('summary').focus();
    const reads = calls.length;
    await mount.fire('click', { target: objective.querySelector('summary') });
    assert.equal(calls.length, reads, 'expanding authored text does not trigger a lifecycle action or refresh');
    await activity.refresh();
    assert.equal(schedules.querySelector('[data-schedule-text]').hasAttribute('open'), true);
    assert.equal(globalThis.document.activeElement.dataset.act, 'schedule-text');
    schedules.querySelector('[data-schedule-text]').open = false;
    await activity.refresh();
    assert.equal(schedules.querySelector('[data-schedule-text]').hasAttribute('open'), false);
});

test('Activity preserves disclosure and current focus as of render, not request start', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(schedulesUrl, response({ tasks: lifecycleSchedules }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();

    // A refresh is in flight. The owner changes both disclosure and focus while
    // waiting; a late render must preserve those current choices rather than
    // restoring the state captured when the request began.
    const details = section(mount, 'schedules').querySelector('[data-activity-history]');
    details.open = false;
    const oldControl = details.querySelector('[data-act="schedule-toggle"][data-id="withdrawn"]');
    oldControl.focus();
    let finishSchedules;
    routes.set(schedulesUrl, () => new Promise((resolve) => { finishSchedules = resolve; }));
    const pending = activity.refresh();
    const moved = new NodeStub('button');
    globalThis.document.body.appendChild(moved);
    moved.focus();
    details.open = true;
    section(mount, 'schedules').querySelector('[data-schedule-text]').open = true;
    finishSchedules(response({ tasks: lifecycleSchedules }));
    await pending;

    const rebuilt = section(mount, 'schedules').querySelector('[data-activity-history]');
    assert.equal(rebuilt.hasAttribute('open'), true,
        'a render must retain disclosure state changed while its request was pending');
    assert.equal(section(mount, 'schedules').querySelector('[data-schedule-text]').hasAttribute('open'), true);
    assert.equal(globalThis.document.activeElement, moved,
        'a render must not steal focus the owner moved while its request was pending');
    const returning = activity.refresh();
    mount.querySelector('[data-act="bg-open"]').focus();
    finishSchedules(response({ tasks: lifecycleSchedules }));
    await returning;
    assert.equal(globalThis.document.activeElement, mount.querySelector('[data-act="bg-open"]'),
        'a return that focuses its door during the read keeps that focus through the repaint');
});

test('Activity invalid success payload is unavailable and stale requests cannot replace newer state', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const deferred = [];
    routes.set(queueUrl, () => new Promise((resolve) => deferred.push(resolve)));
    const activity = initActivity({ mount, ws });
    const first = activity.refresh();
    const second = activity.refresh();
    deferred[1](response({ queue: { running: [{ id: 'current', task: { title: 'Current work' } }], pending: [] } }));
    await second;
    deferred[0](response({}, 503));
    await first;
    assert.equal(message(section(mount, 'queue')), '');
    assert.match(section(mount, 'queue').textContent, /Current work/);
    routes.set(queueUrl, response({ error: 'broken payload' }));
    await activity.refresh();
    assert.match(message(section(mount, 'queue')), /Could not refresh/);
    assert.match(section(mount, 'queue').textContent, /Current work/);
});

test('Activity unites live direct turns with queue identities and preserves queue controls', async (t) => {
    const { mount, routes, ws, calls } = setup(t);
    emptyActivity(routes);
    const now = Date.now;
    Date.now = () => 100000;
    t.after(() => { Date.now = now; });
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: true, works: [projectedWork('queued-1'), projectedWork('paused-1', 'paused')],
        active_chat_activities_complete: false, active_chat_activities: [
            { activity_id: 'direct-1', kind: 'direct_chat', phase: 'thinking', started_at: 88 },
            { activity_id: 'queued-1', kind: 'direct_chat', phase: 'thinking', started_at: 80 },
            { activity_id: 'paused-1', kind: 'managed_task', phase: 'running', started_at: 80 },
        ] }));
    routes.set(queueUrl, response({ queue: {
        running: [{ id: 'queued-1', type: 'task', runtime_sec: 9, task: { title: 'Queue title' } }],
        pending: [{ task: { id: 'paused-1', title: 'Paused work', _budget_pause: true } }],
    } }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const queue = section(mount, 'queue');
    const rows = queue.querySelectorAll('.activity-row');
    assert.equal(rows.length, 3, 'partial positive census adds exactly the missing direct identity');
    // The list reads by state: what works now first, then paused work collapsed under its count.
    assert.match(rows[0].textContent, /Queue title[\s\S]*Working · 9s/);
    const paused = queue.querySelector('details[data-open-key="paused"]');
    assert.equal(paused.querySelector('summary').textContent, 'Paused (1)');
    assert.equal(paused.hasAttribute('open'), true, 'open until the owner folds it: Resume stays one press away');
    assert.ok(paused.contains(rows[2]) && !paused.contains(rows[0]) && !paused.contains(rows[1]));
    assert.match(rows[2].textContent, /Paused work[\s\S]*Paused/);
    assert.equal(rows[2].querySelector('button').dataset.budgetPaused, '1');
    // A live census row says its state in the chip's own word (translated at its producer), never the census code.
    assert.equal(rows[1].querySelector('[data-i18n-skip]').textContent, 'Thinking');
    assert.match(rows[1].textContent, /Direct turn[\s\S]*· 12s/);
    assert.doesNotMatch(rows[1].textContent, /thinking/);
    assert.equal(rows[1].querySelector('button').dataset.id, 'direct-1');
    assert.equal(rows[1].querySelector('button').dataset.act, 'task-control');
    // Stop… is the neutral shared trigger on every row, never a danger button.
    assert.deepEqual(rows.map((row) => row.querySelector('button').className), Array(3).fill('btn btn-sm btn-default'));
    assert.doesNotMatch(queue.textContent, /Nothing running/);
    // Kept services are their own read (custody, one census): the state read is still not repeated.
    assert.deepEqual([...calls].sort(), [queueUrl, backgroundUrl, schedulesUrl, keptUrl].sort(),
        'one GET per endpoint (the state read reused, kept its own read), in any order');
    // A group the owner folded stays folded through the next refresh.
    paused.open = false;
    await activity.refresh();
    assert.equal(section(mount, 'queue').querySelector('details[data-open-key="paused"]').hasAttribute('open'), false);
});

test('Activity names work held by an application stop as held, never as a money pause', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(queueUrl, response({ queue: { running: [], pending: [
        { task: { id: 'saved-1', title: 'Saved before Quit', _budget_pause_hold: { reason: 'saved_work_hold' } } },
        { task: { id: 'restart-1', title: 'Held by Restart', _budget_pause_hold: { reason: 'owner_restart_hold' } } },
        { task: { id: 'released-1', title: 'Resumed already',
            _resume_selection: { selected_by: 'owner' } } },
    ] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, works: [
        projectedWork('saved-1', 'paused', { because: [{ code: 'saved_on_stop', text: 'Saved when the app stopped' }] }),
        projectedWork('restart-1', 'paused', { because: [{ code: 'after_restart', text: 'Held after a restart' }] }),
        projectedWork('released-1', 'queued')], active_chat_activities: [] }));
    await initActivity({ mount, ws }).refresh();
    const rows = section(mount, 'queue').querySelectorAll('.activity-row');
    assert.equal(rows.length, 3);
    // Queued work leads; the two held rows collapse under "Paused (2)", their order kept.
    assert.equal(section(mount, 'queue').querySelector('details[data-open-key="paused"]').querySelector('summary').textContent, 'Paused (2)');
    for (const row of rows.slice(1)) {
        assert.match(row.textContent, /Paused/);
        assert.doesNotMatch(row.textContent, /budget/);
        assert.equal(row.querySelector('button').dataset.budgetPaused, '1', 'the same Resume is offered');
    }
    assert.match(rows[1].textContent, /Saved before Quit/);
    // The owner's Resume released this hold: it is neither held nor paused any more.
    assert.doesNotMatch(rows[0].textContent, /Held after a restart|Paused/);
    assert.equal(rows[0].querySelector('button').dataset.budgetPaused, undefined);
});

test('Activity complete empty census differs from unknown and failed state preserves queue facts', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const activity = initActivity({ mount, ws });
    const queue = section(mount, 'queue');
    await activity.refresh();
    assert.match(queue.textContent, /Nothing running or queued/);
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false,
        active_chat_activities: [], active_chat_activities_complete: false }));
    await activity.refresh();
    assert.match(queue.textContent, /Queue empty; live turns unknown/);
    routes.set(backgroundUrl, response({}, 503));
    await activity.refresh();
    assert.match(queue.textContent, /Queue empty; live turns unknown/);
    assert.equal(message(queue), '');
    routes.set(queueUrl, response({ queue: { running: [{ id: 'running-1', task: { title: 'Still working' } }], pending: [] } }));
    await activity.refresh();
    assert.match(queue.textContent, /Still working/);
    assert.equal(message(queue), '');
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false,
        active_chat_activities: [{ activity_id: 'direct-2', kind: 'direct_chat', phase: 'thinking' }],
        active_chat_activities_complete: true }));
    routes.set(queueUrl, response({}, 503));
    await activity.refresh();
    assert.match(message(queue), /Could not refresh.*unknown/);
    assert.match(queue.textContent, /Still working/);
    assert.doesNotMatch(queue.textContent, /Nothing running/);
});

test('Logs reports partial history without losing live rows or deduplication, then clears the gap on reconnect', async (t) => {
    const { mount, routes, ws, calls } = setup(t);
    const live = { type: 'test_live_event', ts: '2026-09-09T12:00:00Z', message: 'live' };
    const earlier = { type: 'test_earlier_event', ts: '2026-09-09T11:59:00Z', message: 'earlier' };
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    let finishEvents;
    routes.set(logUrl('events'), () => new Promise((resolve) => { finishEvents = resolve; }));
    routes.set(logUrl('tools'), response({}, 503));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    ws.emit('log', { data: live });
    const entries = mount.querySelector('#log-entries');
    assert.equal(entries.children.length, 1, 'live delivery does not wait for backfill');
    finishEvents(response({ entries: [earlier, live] }));
    await settle();
    const status = mount.querySelector('.logs-history-status');
    assert.equal(entries.children.length, 2, 'backfill/live twin appears once');
    assert.match(status.textContent, /incomplete: tools could not be loaded/);
    assert.equal(status.dataset.tone, 'danger');
    assert.equal(status.hidden, false);
    await mount.querySelector('#btn-clear-logs').fire('click');
    assert.equal(entries.children.length, 0);
    assert.equal(status.hidden, false, 'Clear cannot hide missing-history evidence');
    routes.set(logUrl('events'), response({ entries: [earlier, live] }));
    routes.set(logUrl('tools'), response({ entries: [] }));
    ws.emit('open');
    await settle();
    assert.equal(status.hidden, true);
    assert.equal(status.textContent, '');
    assert.equal(entries.children.length, 0, 'existing exact dedupe survives Clear and reconnect');
    assert.equal(calls.length, 8, 'only existing init/reconnect backfill runs');
});

test('Logs reads oldest to newest, gives every event one anatomy, and shows the kinds chosen or, at rest, All', async (t) => {
    const { mount, routes, ws } = setup(t);
    // Local wall clocks (an ISO text without a zone is local time): the tooltip's day and clock in every time zone.
    const live = { type: 'test_live_event', ts: new Date('2026-09-09T12:00:00').toISOString(), message: 'live' };
    const earlier = { type: 'test_earlier_event', ts: new Date('2026-09-09T11:59:00').toISOString(), message: 'earlier' };
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    let finishEvents;
    routes.set(logUrl('events'), () => new Promise((resolve) => { finishEvents = resolve; }));
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'logs' };
    initLogs({ mount, ws, state });
    const empty = mount.querySelector('[data-log-empty]');
    assert.equal(empty.hidden, true, 'nothing is said about an empty list while its history loads');
    // While the first read is in flight no count is known: each chip's count is empty (ui.css gives it no room), never 0.
    const counts = mount.querySelectorAll('.filter-chip').map((chip) => chip.querySelector('.filter-count'));
    assert.ok(counts.length === 7 && counts.every((count) => count && count.textContent === ''), 'no count is said yet');
    assert.deepEqual(countedFilterFaults(mount), [], 'each chip writes its words and its count in the shared parts');
    ws.emit('log', { data: live });
    finishEvents(response({ entries: [earlier] }));
    await settle();
    const entries = mount.querySelector('#log-entries');
    // History that arrives after a live event takes its place by its own time (U035).
    assert.deepEqual(entries.children.map((entry) => entry.dataset.logTime), [String(Date.parse(earlier.ts)), String(Date.parse(live.ts))]);
    // One anatomy (U027, U028): the event is the shared fold, and its summary is its head: its name in words right after
    // the caret (an unknown event's type) and, at the line's end, its time in Main's clock, as a sidebar row ends in its
    // time, the exact moment to the second its tooltip; then its words in body text; opened, its facts and record.
    const [first] = entries.children;
    const head = first.children[0];
    assert.equal(first.tagName, 'details');
    assert.equal(first.className, 'ui-disclosure log-fold log-entry');
    assert.equal(head.tagName, 'summary');
    assert.deepEqual(head.children.map((part) => part.className), ['log-title', 'log-ts', 'log-line'], 'the head ends in its time');
    const time = head.querySelector('.log-ts');
    assert.match(time.textContent, /^(Yesterday, |[A-Z][a-z]{2} \d+, (\d{4}, )?)?\d\d:\d\d$/, 'Main\'s clock (a year off this one)');
    assert.equal(time.getAttribute('datetime'), earlier.ts, 'the exact moment stays with it');
    assert.match(time.getAttribute('title'), /^Sep 9, 2026 at 11:59:00$/, 'and is its tooltip, to the second, as a Main message\'s');
    assert.equal(head.querySelector('.log-name').textContent, 'Test earlier event');
    assert.equal(head.querySelector('.log-words').textContent, 'earlier');
    assert.equal(first.querySelectorAll('details').length, 0, 'one fold: no Record or Timeline fold inside it');
    assert.equal(first.querySelectorAll('summary').length, 1);
    // The record is one delegated component (logs_raw.js): the fold's toggle reaches the list, which reads the record.
    first.open = true;
    entries.dispatchEvent({ type: 'toggle', target: first });
    assert.equal(first.querySelector('.log-raw').hidden, false);
    assert.ok(first.querySelector('.log-facts').textContent.startsWith(time.getAttribute('title')), 'the same moment leads its facts');
    // The filter is the shared chips with one state model (U031), Skills' strip: All leads and is lit at rest, when every
    // kind shows; a kind pressed is lit beside the others chosen and All goes out; All pressed clears the choice. The
    // strip has no Clear of its own: its last item is the list's own action, Clear list.
    const chips = mount.querySelectorAll('.filter-chip');
    const label = (chip) => chip.textContent.slice(0, chip.textContent.length - chip.lastChild.textContent.length);
    assert.deepEqual(chips.map(label), ['All', 'Tools', 'LLM', 'Errors', 'Tasks', 'System', 'Consciousness']);
    // A kind's words are its label, its count beside them (forced colours underline the chosen one's words alone).
    assert.deepEqual(chips.map((chip) => chip.querySelector('.filter-chip-label').textContent), chips.map(label));
    // The shared filter whole (owner 14.11: every rule reused, not duplicated; 27.11: one look for a counted filter): the
    // chip and its count, the small mark (ui.css .filter-chip, .filter-count), no class borrowed from Skills and no chip
    // size, padding or touch rule of Logs' own. Each kind says how many entries the list holds of it, as "All 82" does on
    // Skills, and one it holds none of is hidden until chosen: at rest the strip says what the list holds, a failure too.
    // The chips stay mounted while the counts change, so the chosen filter, focus and the strip's scroll stay.
    assert.ok(chips.every((chip) => chip.className.replace(' active', '') === 'filter-chip' && chip.lastChild.className === 'filter-count'));
    assert.ok(chips.every((chip, at) => chip.lastChild === counts[at]), 'the mounted chips take their counts in place');
    assert.deepEqual(countedFilterFaults(mount), [], 'and each count, once known, stands in its mark');
    assert.ok(chips.every((chip) => /^\d+$/.test(chip.querySelector('.filter-count').textContent)), 'each kind says its count');
    const logsOwn = readFileSync(new URL('../style.css', import.meta.url), 'utf8').match(/[^{}]*\.logs-(?:filters|kinds)\b[^{]*\{[^}]*\}/g)
        .filter((rule) => !rule.includes('.skills-'));
    assert.ok(logsOwn.length && logsOwn.every((rule) => !/--control-|pointer: coarse/.test(rule)), logsOwn.join('\n'));
    const said = () => chips.filter((chip) => !chip.hidden).map((chip) => `${label(chip)} ${chip.lastChild.textContent}`);
    assert.deepEqual(said(), ['All 2', 'System 2']);
    const strip = mount.querySelector('.logs-filters');
    const actions = strip.children.at(-1);
    assert.equal(actions, strip.querySelector('.logs-actions'));
    assert.equal(actions.children.at(-1), mount.querySelector('#btn-clear-logs'), 'Clear list ends the strip');
    assert.equal(mount.querySelector('#btn-clear-logs').textContent, 'Clear');
    assert.equal(mount.querySelector('#log-filters').querySelectorAll('button').filter((button) => button.textContent === 'Clear').length, 0, 'no separate Clear for the filter');
    const lit = () => chips.filter((chip) => chip.classList.contains('active') && chip.getAttribute('aria-pressed') === 'true')
        .map(label);
    assert.deepEqual(lit(), ['All'], 'at rest All is lit');
    assert.ok(entries.children.every((entry) => !entry.hidden), 'at rest every kind shows');
    const [all, tools, , , , system] = chips;  // both events here are System's
    await tools.fire('click');
    assert.deepEqual(lit(), ['Tools'], 'a kind pressed is lit and All goes out');
    assert.deepEqual(said(), ['All 2', 'Tools 0', 'System 2'], 'a kind chosen stays in the strip with nothing in it');
    assert.equal(all.getAttribute('aria-pressed'), 'false');
    assert.ok(entries.children.every((entry) => entry.hidden), 'a chosen kind shows alone');
    assert.equal(empty.hidden, false);
    assert.match(empty.textContent, /The filters hide every event\./);
    await system.fire('click');
    assert.deepEqual(lit(), ['Tools', 'System'], 'several kinds may be chosen together');
    assert.ok(entries.children.every((entry) => !entry.hidden), 'a second chosen kind shows beside the first');
    assert.equal(empty.hidden, true);
    await all.fire('click');
    assert.deepEqual(lit(), ['All'], 'All clears the choice');
    assert.ok(entries.children.every((entry) => !entry.hidden));
    await tools.fire('click');
    await empty.fire('click', { target: empty.querySelector('[data-log-show-all]') });
    assert.ok(entries.children.every((entry) => !entry.hidden), 'Show all brings every event back');
    assert.equal(empty.hidden, true);
    assert.deepEqual(lit(), ['All']);
    // Clear list says when, and that new events appear (U033).
    await mount.querySelector('#btn-clear-logs').fire('click');
    assert.match(empty.textContent, /^Cleared at \d\d:\d\d\. New events appear here\.$/);
    assert.deepEqual(said(), ['All 0']);
    ws.emit('log', { data: { ...live, ts: '2026-09-09T12:01:00Z' } });
    assert.equal(empty.hidden, true);
});

test('Logs leads a failure\'s line of words with its chip, so name, chip and words share one left edge', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    ws.emit('log', { data: { type: 'test_broken_event', ok: false, message: 'it broke', ts: '2026-09-16T12:00:00Z' } });
    ws.emit('log', { data: { type: 'test_plain_event', message: 'all well', ts: '2026-09-16T12:00:01Z' } });
    ws.emit('log', { data: { type: 'worker_ready', ts: '2026-09-16T12:00:02Z' } });
    const [broken, plain, bare] = mount.querySelector('#log-entries').children.map((node) => node.children[0]);
    const line = (head) => head.querySelector('.log-line');
    const parts = (head) => line(head).children.map((part) => (part.hidden ? '' : part.textContent));
    // The chip is the line's first part, its words flow on after it: under the name, not beside it on the first line.
    assert.equal(broken.querySelector('.log-title').querySelector('.log-failure'), null, 'no chip beside the name');
    assert.deepEqual(parts(broken), ['Failed', 'it broke']);
    assert.equal(line(broken).hidden, false);
    // An event that did not fail has no chip: its line is its words alone, and with no words there is no line.
    assert.deepEqual(parts(plain), ['', 'all well']);
    assert.equal(line(plain).hidden, false);
    assert.equal(line(bare).hidden, true);
});

// The filter's choice lived in `state.activeFilters` as the kinds SHOWN (all six at rest, one turned off to narrow);
// the candidate reads it once as the kinds CHOSEN, so a narrowed view stays the view the owner had.
for (const [name, stored, lit, shown] of [
    ['a kind turned off keeps the other five chosen', { tools: false, llm: true, errors: true, tasks: true, system: true, consciousness: true },
        ['LLM', 'Errors', 'Tasks', 'System', 'Consciousness'], ['llm']],
    ['all six on is the rest', { tools: true, llm: true, errors: true, tasks: true, system: true, consciousness: true }, ['All'], ['tools', 'llm']],
    ['one kind on is that kind chosen', { tools: true }, ['Tools'], ['tools']],
    ['no stored choice is the rest', undefined, ['All'], ['tools', 'llm']],
]) {
    test(`Logs carries a stored filter over: ${name}`, async (t) => {
        const { mount, routes, ws } = setup(t);
        for (const log of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(log), response({ entries: [] }));
        const state = { activePage: 'dashboard', dashboardActiveSubtab: 'logs', ...(stored ? { activeFilters: { ...stored } } : {}) };
        initLogs({ mount, ws, state });
        await settle();
        ws.emit('log', { data: { type: 'tool_call_finished', tool: 'read_file', is_error: false, ts: '2026-09-16T12:00:00Z' } });
        ws.emit('log', { data: { type: 'llm_usage', model: 'm', ts: '2026-09-16T12:00:01Z' } });
        const chips = mount.querySelectorAll('.filter-chip');
        const label = (chip) => chip.textContent.replace(/\d+$/, '');
        assert.deepEqual(chips.filter((chip) => chip.classList.contains('active')).map(label), lit);
        assert.deepEqual(chips.filter((chip) => chip.getAttribute('aria-pressed') === 'true').map(label), lit);
        const entries = mount.querySelector('#log-entries').children;
        assert.deepEqual(entries.filter((entry) => !entry.hidden).map((entry) => entry.dataset.category), shown);
    });
}

test('Logs prints an event\'s name once; a task\'s whole id is a fact of its opened fold, never its head', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    ws.emit('log', { data: { type: 'worker_ready', ts: '2026-09-16T12:00:00Z' } });
    const entries = mount.querySelector('#log-entries');
    const plain = entries.children.find((node) => !node.dataset.taskGroup);
    assert.equal(plain.querySelector('.log-name').textContent, 'Worker ready', 'its name is what the event is, in words');
    assert.equal(plain.querySelector('.log-words').textContent, '', 'and is not printed again as its words (U028)');
    // An event of a task with no card of its own says what happened; the task it is about is named after it where the
    // state read holds the task's name (none here), and its id is a fact of the fold (owner 27.11.2026).
    ws.emit('log', { data: { type: 'storage_pack', task_id: '26e6d6ba00112233', ts: '2026-09-16T12:00:01Z' } });
    const own = entries.children.find((node) => node.dataset.category === 'system' && node !== plain);
    assert.deepEqual(['.log-name', '.log-task', '.log-count'].map((part) => own.querySelector(part).textContent), ['Storage pack', '', '']);
    assert.equal(own.querySelector('.log-title').children.map((part) => part.className).join(' '), 'log-name log-task log-count');
    assert.match(own.querySelector('.log-facts').textContent, / · task 26e6d6ba00112233$/, 'its whole id, where it opens');
    ws.emit('log', { data: { type: 'task_heartbeat', task_id: '55d180783850458f', phase: 'running', ts: '2026-09-16T12:00:02Z',
        runtime_sec: 61 } });
    const card = entries.children.find((node) => node.dataset.taskGroup === '55d180783850458f');
    assert.equal(card.querySelector('.log-name').textContent, 'Task');
    assert.equal(card.querySelector('.log-task').textContent, '', 'no id on its head');
    assert.equal(card.querySelector('.log-count').textContent, '1 event', 'a task\'s count is its events');
    assert.equal(card.querySelector('.log-facts').textContent, 'task 55d180783850458f', 'its whole id is its fold\'s one fact');
    // A Timeline's rows exist while it is open (logs.js): opened the way the browser does, its `toggle` reaching the list.
    card.open = true;
    entries.dispatchEvent({ type: 'toggle', target: card });
    const [row] = card.querySelector('.log-task-timeline').querySelectorAll('.log-task-event');
    assert.doesNotMatch(row.querySelector('.log-facts').textContent, /task=|55d18078/, 'an id is no fact of the list');
    assert.equal(row.querySelector('.log-count').textContent, '', 'a row in its task\'s timeline does not name the task again');
    // A machine reference stands in the record: the row is its own fold, which holds the full id.
    assert.equal(row.tagName, 'details');
    row.open = true;
    entries.dispatchEvent({ type: 'toggle', target: row });
    await settle();
    await settle();
    assert.match(row.querySelector('.log-raw').textContent, /"task_id": "55d180783850458f"/, 'the record keeps the full id');
    // An older frame delivered later (history after the live stream) neither dates the card back nor moves it.
    const shownAt = card.querySelector('.log-ts').textContent;
    ws.emit('log', { data: { type: 'task_heartbeat', task_id: '55d180783850458f', phase: 'running', ts: '2026-09-16T11:59:00Z' } });
    assert.equal(card.querySelector('.log-ts').textContent, shownAt);
    assert.equal(card.dataset.logTime, String(Date.parse('2026-09-16T12:00:02Z')));
});

test('Logs says what became of a stop in its own words and names a task by the name the state read holds; ids stay in the fold', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    // The newest state read: a named work, a helper of it (a member, never named by its root's name), a work named
    // only by its own id (nobody named it yet).
    const works = [{ work_id: 'root-1', name: 'Release notes', episode: { task_id: 'root-1', live: true }, members: { ids: ['helper-1'] } },
        { work_id: 'aa5649a9', name: 'aa5649a9', episode: { task_id: 'aa5649a9-c1', live: true } }];
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' }, stateSnapshots: { latest: () => ({ works }) } });
    await settle();
    const emit = (data, index) => ws.emit('log', { data: { ts: `2026-11-26T13:26:${String(index).padStart(2, '0')}Z`, ...data } });
    const head = (node) => ['.log-name', '.log-task'].map((part) => node.querySelector(part).textContent);
    const stops = [
        [{ type: 'cancel_intent', event: 'requested', task_id: 'root-1' }, ['Stop requested', 'Release notes']],
        [{ type: 'cancel_intent', event: 'claimed', task_id: 'helper-1' }, ['Stop picked up', '']],
        [{ type: 'cancel_intent', event: 'cascade_settle_deferred', task_id: 'aa5649a9-c1' }, ['Stop pending until everything it covers has stopped', '']],
        [{ type: 'cancel_intent', event: 'settled', outcome: 'cancelled', task_id: 'x1' }, ['Stop completed', '']],
        [{ type: 'cancel_intent', event: 'settle_refused', task_id: 'x2' }, ['Stop not completed: refused', '']],
        [{ type: 'cancel_intent', event: 'stop_policy_hardened', task_id: 'x3' }, ['Wrap up turned into Stop now', '']],
        [{ type: 'cancel_intent', event: 'scope_recorded', scope: 'cascade', task_id: 'x4' }, ['Stop covers its subagents too', '']],
        [{ type: 'cancel_intent', event: 'some_later_event', task_id: 'x5' }, ['Stop record: Some later event', '']],
        [{ type: 'task_cancel_subtree_snapshot', root_task_id: 'root-1', descendant_task_ids: ['helper-1', 'h2'], descendant_count: 2,
            resweep: true }, ['Stop recorded for a task and its 2 subagents', 'Release notes']],
    ];
    stops.forEach(([data], index) => emit(data, index));
    await settle();
    const rows = mount.querySelector('#log-entries').children;
    for (const [data, expected] of stops) {
        const row = rows.find((node) => node.querySelector('.log-name').textContent === expected[0]);
        assert.ok(row, expected[0]);
        assert.deepEqual(head(row), expected, data.event || data.type);
        // The id the record is about is a fact of the fold alone: the head never shows it.
        const id = data.task_id || data.root_task_id;
        assert.match(row.querySelector('.log-facts').textContent, new RegExp(`task ${id}$`), id);
        assert.ok(!row.querySelector('.log-head').textContent.includes(id), `${id} stays off the head`);
    }
    // Never one label for all: as many rows as records, each drawn with its own words.
    assert.equal(rows.length, stops.length);
    assert.equal(new Set(rows.map((node) => node.querySelector('.log-name').textContent)).size, rows.length);
    const snapshot = rows.find((node) => node.querySelector('.log-name').textContent.startsWith('Stop recorded'));
    assert.match(snapshot.querySelector('.log-facts').textContent, /some were already stopping/);
});

test('Logs calls a stop completed only when it cancelled its task: a settled record says its outcome, a failed read is no refused stop', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    // The records as ouroboros/cancel_intents.py writes them: settle_intent's outcomes, withdraw_intent's own (a Resume
    // dispatched the worker first: the closure is withdrawn and the task keeps running), the watchdog's failed read.
    const settled = (outcome, task) => ({ type: 'cancel_intent', event: 'settled', outcome, task_id: task, request_id: 'r', generation: 2 });
    const records = [
        [settled('cancelled', 'c1'), 'Stop completed', 'ok'],
        [settled('already_settled', 'c2'), 'Stop closed: the task had already ended', 'info'],
        [settled('not_found', 'c3'), 'Stop closed: nothing to stop was found', 'info'],
        [{ ...settled('withdrawn', 'c4'), detail: 'no longer parked' }, 'Stop withdrawn: the task was not stopped', 'info'],
        [settled('a_later_outcome', 'c5'), 'Stop closed: A later outcome', 'info'],
        [{ type: 'cancel_intent', event: 'projection_corrupt_refused', op: 'active_intents_row',
            error: 'malformed intent row(s): 940150a7aa11, 243eff70bb22' }, 'The stop records could not be read', 'warn'],
        [{ type: 'cancel_intent', event: 'projection_corrupt_refused', op: 'claim_intent', task_id: 'c6',
            error: 'projection file is malformed or is not an object' }, 'Stop refused: the stop records could not be read', 'warn'],
        [{ type: 'cancel_intent', event: 'claim_released', task_id: 'c7', error: 'worker survived kill escalation' }, 'Stop handed back', 'warn'],
    ];
    assert.deepEqual(records.map(([evt]) => [summarizeLogEvent(evt).headline, summarizeLogEvent(evt).phase]),
        records.map(([, words, phase]) => [words, phase]), 'only a cancellation is a completed stop');
    records.forEach(([evt], index) => ws.emit('log', { data: { ts: `2026-11-26T13:27:${String(index).padStart(2, '0')}Z`, ...evt } }));
    await settle();
    const rows = mount.querySelector('#log-entries').children;
    const row = (words) => rows.find((node) => node.querySelector('.log-name').textContent === words);
    assert.equal(rows.filter((node) => node.querySelector('.log-name').textContent === 'Stop completed').length, 1);
    // A refusal's diagnostic (its ids inside) waits for the opened row; a release's reason is its line.
    const read = row('The stop records could not be read');
    assert.equal(read.querySelector('.log-line').hidden, true, 'closed, the diagnostic is not on the line');
    assert.ok(!read.querySelector('.log-head').textContent.includes('940150a7aa11'), 'its ids stay off the closed head');
    read.open = true;
    mount.querySelector('#log-entries').dispatchEvent({ type: 'toggle', target: read });
    assert.deepEqual([read.querySelector('.log-line').hidden, read.querySelector('.log-words').textContent],
        [false, 'malformed intent row(s): 940150a7aa11, 243eff70bb22'], 'opened, it reads whole');
    assert.equal(row('Stop handed back').querySelector('.log-words').textContent, 'worker survived kill escalation');
});

test('Logs keeps a Stop request and its actual transitions through repeated passes, presses and reconnect', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    const works = [{ work_id: 'root-1', name: 'Release notes', episode: { task_id: 'root-1', live: false } }];
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' }, stateSnapshots: { latest: () => ({ works }) } });
    await settle();
    // Even two identical descriptions can share a clock stamp. Only a replay of the same record is a twin.
    let tick = 0;
    const record = (control_id, event, fields = {}) => ({ ts: '2026-12-13T10:00:00Z', cancel_record_id: `row-${++tick}`,
        type: 'cancel_intent', event, task_id: 'root-1', request_id: 'ci_r1', control_id, ...fields });
    const emit = (data) => ws.emit('log', { data });
    const wait = (control, waiting_for) => record(control, 'cascade_waiting', { waiting_for });
    const unknown = 'Stop pending: could not reach an engine to check its delegated runs';
    const refused = 'Stop pending: an engine refused to stop a delegated run';
    const first = wait('c1', 'delegated_engine_unavailable');
    const sent = [record('c1', 'requested'), record('c1', 'claimed'), first,
        record('c1', 'claimed'), record('c1', 'cascade_settle_deferred')];
    sent.forEach(emit);
    const entries = mount.querySelector('#log-entries');
    const part = (node, name) => node.querySelector(name).textContent;
    assert.equal(entries.children.length, 1);
    const [card] = entries.children;
    assert.deepEqual(['.log-name', '.log-task', '.log-count', '.log-facts'].map((name) => part(card, name)),
        [unknown, 'Release notes', '5 events', 'task root-1'], 'an in-flight pass cannot hide the reason');
    assert.equal(card.dataset.category, 'system', 'an unknown exit does not prove a refusal');
    card.open = true;
    entries.dispatchEvent({ type: 'toggle', target: card });
    const timeline = () => card.querySelector('.log-task-timeline').querySelectorAll('.log-task-event');
    const original = timeline().find((row) => part(row, '.log-name') === unknown);
    original.open = true;
    entries.dispatchEvent({ type: 'toggle', target: original });
    await settle();
    const late = [wait('c1', 'delegated_cancel_refused'), wait('c1', 'delegated_engine_unavailable')];
    emit(late[0]);
    assert.equal(part(card, '.log-name'), refused);
    assert.equal(card.dataset.category, 'errors');
    emit(late[1]);
    assert.equal(part(card, '.log-name'), unknown);
    assert.equal(card.dataset.category, 'errors', 'the refusal remains discoverable through Errors');
    assert.deepEqual(timeline().map((row) => part(row, '.log-name')).filter((name) => name === unknown || name === refused),
        [unknown, refused, unknown], 'A→B→A is three actual records');
    const second = [record('c2', 'claimed'), wait('c2', 'delegated_run'), record('c2', 'settled', { outcome: 'cancelled' }),
        wait('c1', 'delegated_engine_unavailable')];
    second.forEach(emit);
    assert.equal(entries.children.length, 1);
    assert.deepEqual(['.log-name', '.log-task', '.log-count'].map((name) => part(card, name)), ['Stop completed', 'Release notes', '11 events']);
    assert.match(part(timeline().find((row) => part(row, '.log-name') === 'Stop completed'), '.log-facts'), /Stop press c2/);
    // A record naming no control (an older build's ledger) proves no press: it stays its own row, joined by no id.
    ws.emit('log', { data: { ts: '2026-12-13T10:01:00.000001+00:00', type: 'cancel_intent', event: 'cascade_settle_deferred',
        task_id: 'root-1', request_id: 'ci_r1', outcome: 'already_settled' } });
    assert.equal(entries.children.length, 2);
    assert.deepEqual(['.log-name', '.log-count'].map((name) => part(entries.children.at(-1), name)),
        ['Stop pending until everything it covers has stopped', '']);
    // A reconnect enriches the live twin with a source without interrupting reading of the opened received event.
    routes.set(logUrl('supervisor'), response({ entries: [...sent, ...late, ...second].map((evt) => evt !== first ? evt :
        { ...evt, _raw: { ref: 'stored-original', source: { log: 'supervisor' } } }) }));
    ws.emit('open');
    await settle();
    assert.equal(entries.children.length, 2);
    assert.deepEqual([part(card, '.log-count'), part(card, '.log-name')], ['11 events', 'Stop completed']);
    assert.ok(timeline().includes(original));
    assert.match(part(original, '.log-raw-status'), /Received event/);
    assert.equal(JSON.parse(part(original, '.log-raw')).cancel_record_id, first.cancel_record_id);
});

test('Logs marks an open Stop as last observed when reconnect history misses its ending', async (t) => {
    const { mount, routes, ws, calls } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    const row = (n, event, fields = {}) => ({ type: 'cancel_intent', task_id: 'root', request_id: 'ci_request', control_id: 'press',
        cancel_record_id: `row-${n}`, ts: `2026-12-13T10:00:00.${String(n).padStart(6, '0')}Z`, event, ...fields });
    const emit = data => ws.emit('log', { data });
    const wait = row(1, 'cascade_waiting', { waiting_for: 'review_operation' });
    const ended = row(2, 'settled', { outcome: 'cancelled' });
    emit(wait);
    const entries = mount.querySelector('#log-entries');
    const [card] = entries.children;
    const name = () => card.querySelector('.log-name').textContent;
    const reason = 'Stop pending: a review it covers has not stopped yet';
    assert.equal(name(), reason);
    card.open = true;
    entries.dispatchEvent({ type: 'toggle', target: card });
    const [original] = card.querySelectorAll('.log-task-event');
    original.open = true;
    entries.dispatchEvent({ type: 'toggle', target: original });
    await settle();
    ws.emit('close');
    assert.equal(name(), `Last observed: ${reason}`);
    const stored = [wait, ended, ...Array.from({ length: 150 }, (_, i) => ({ type: 'unrelated', ts: row(i + 3).ts }))];
    routes.set(logUrl('supervisor'), response({ entries: stored.slice(-150) }));
    ws.emit('open', { previouslyConnected: true });
    await settle();
    assert.equal(entries.children.length, 151, 'the unrelated tail is drawn without evicting the old card');
    assert.equal(name(), `Last observed: ${reason}`);
    const note = () => card.querySelector('[data-log-timeline-note]').textContent;
    assert.match(note(), /connection gap.*logs\/supervisor\.jsonl · task root · request ci_request/);
    assert.ok(card.querySelectorAll('.log-task-event').includes(original), 'the open original stays in place');
    assert.deepEqual(JSON.parse(original.querySelector('.log-raw').textContent), wait);
    assert.equal(calls.length, 8, 'no additional history read');

    // An ending later recovered from a bounded read settles this exact request, even if the prior reason is not in that tail.
    routes.set(logUrl('supervisor'), response({ entries: [ended, ...stored.slice(2, -1)] }));
    ws.emit('close');
    ws.emit('open', { previouslyConnected: true });
    await settle();
    assert.equal(name(), 'Stop completed');
    emit(row(200, 'cascade_waiting', { waiting_for: 'delegated_run' }));
    assert.equal(name(), 'Stop completed', 'a later wait cannot reopen the witnessed end');
    assert.match(note(), /connection gap/, 'the end does not fill the history gap');
});

test('Logs needs clean supervisor overlap or a newer reason to stop qualifying an old Stop observation', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    const row = (n, event, waiting_for) => ({ type: 'cancel_intent', task_id: 'root', request_id: 'ci_request',
        cancel_record_id: `row-${n}`, ts: `2026-12-13T10:00:0${n}Z`, event, waiting_for });
    const older = row(1, 'cascade_waiting', 'review_operation');
    ws.emit('log', { data: older });
    const [card] = mount.querySelector('#log-entries').children;
    const name = () => card.querySelector('.log-name').textContent;
    const reconnect = async () => { ws.emit('close'); ws.emit('open', { previouslyConnected: true }); await settle(); };
    routes.set(logUrl('supervisor'), response({ entries: [older], skipped_rows: 1, gaps: ['torn_archive_line'] }));
    await reconnect();
    assert.match(name(), /^Last observed:.*review/);
    const claim = row(2, 'claimed');
    ws.emit('log', { data: claim });
    assert.match(name(), /^Last observed:.*review/, 'bookkeeping alone does not renew the reason');
    const newer = row(3, 'cascade_waiting', 'delegated_run');
    ws.emit('log', { data: newer });
    assert.equal(name(), 'Stop pending: a delegated run it covers has not stopped yet');
    routes.set(logUrl('supervisor'), response({ entries: [older, claim, newer], skipped_rows: 0, gaps: [] }));
    await reconnect();
    assert.equal(name(), 'Stop pending: a delegated run it covers has not stopped yet', 'exact, clean overlap bridges this reconnect');
    card.open = true;
    mount.querySelector('#log-entries').dispatchEvent({ type: 'toggle', target: card });
    assert.equal(card.querySelector('[data-log-timeline-note]').hidden, true, 'a clean tail reached the earlier gap too');
    assert.equal(card.querySelector('.log-count').textContent, '3 events', 'the replay did not duplicate the rows');
});

test('Logs reads clipped Stop history without inventing a press or replacing actual Raw rows', async (t) => {
    const { mount, routes, ws } = setup(t);
    let tick = 0;
    const record = (event, fields = {}) => ({ ts: `2026-12-13T10:00:${String(tick++).padStart(2, '0')}.000001+00:00`,
        type: 'cancel_intent', event, task_id: 'root-1', request_id: 'ci_r1', control_id: 'c1', ...fields });
    // The history's window opens after the press's request: its passes still say what the Stop waits for.
    const history = [1, 2].flatMap(() => [record('claimed', { claim_owner: 'supervisor', generation: tick }),
        record('cascade_waiting', { waiting_for: 'review_operation' })]);
    for (const name of ['events', 'tools', 'progress']) routes.set(logUrl(name), response({ entries: [] }));
    routes.set(logUrl('supervisor'), response({ entries: history }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    await settle();
    const entries = mount.querySelector('#log-entries');
    const part = (node, name) => node.querySelector(name).textContent;
    assert.equal(entries.children.length, 1);
    const [card] = entries.children;
    assert.deepEqual(['.log-name', '.log-task', '.log-count'].map((name) => part(card, name)),
        ['Stop pending: a review it covers has not stopped yet', '', '4 events']);
    card.open = true;
    entries.dispatchEvent({ type: 'toggle', target: card });
    const rows = card.querySelector('.log-task-timeline').querySelectorAll('.log-task-event');
    const waiting = 'Stop pending: a review it covers has not stopped yet';
    assert.deepEqual(rows.map((row) => part(row, '.log-name')), ['Stop picked up', waiting, 'Stop picked up', waiting]);
    rows[3].open = true;
    entries.dispatchEvent({ type: 'toggle', target: rows[3] });
    await settle();
    await settle();
    assert.equal(JSON.parse(rows[3].querySelector('.log-raw').textContent).ts, history[3].ts, 'its own record');
    // The same records arriving live are met once.
    history.forEach((data) => ws.emit('log', { data }));
    assert.equal(part(card, '.log-count'), '4 events');
    // A wait is said in its own words when this client knows its part, by its name when not, and as pending without one.
    const said = (waiting_for) => summarizeLogEvent({ type: 'cancel_intent', event: 'cascade_waiting', task_id: 'x', waiting_for });
    assert.deepEqual(['post_task_synthesis', 'some_new_part', ''].map((code) => [said(code).headline, said(code).phase]), [
        ['Stop pending: the task is still finalizing', 'info'], ['Stop pending: waiting for some new part', 'info'], ['Stop pending', 'info']]);
});

test('Logs keeps a witnessed wait above claim progress but discloses a real hand-back failure', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    let tick = 0;
    const emit = (event, fields = {}) => ws.emit('log', { data: { type: 'cancel_intent', task_id: 'root',
        request_id: 'ci_request', control_id: 'press', ts: `2026-12-13T10:00:0${tick++}Z`, event, ...fields } });
    emit('cascade_waiting', { waiting_for: 'review_operation' });
    const [card] = mount.querySelector('#log-entries').children;
    emit('claim_released', { waiting_for: 'review_operation', error: 'review operation still owns paid work' });
    emit('scope_recorded', { scope: 'cascade' });
    assert.equal(card.querySelector('.log-name').textContent, 'Stop pending: a review it covers has not stopped yet');
    emit('claim_released', { error: 'worker survived kill escalation' });
    assert.equal(card.querySelector('.log-name').textContent, 'Stop handed back');
    assert.equal(card.querySelector('.log-words').textContent, 'worker survived kill escalation');
});

test('Logs can open mid-wait on a current request without a press', async (t) => {
    const { mount, routes, ws } = setup(t);
    const row = (n, event, fields = {}) => ({ type: 'cancel_intent', task_id: 'root', request_id: 'ci_skill',
        cancel_record_id: `skill-row-${n}`, ts: `2026-12-13T10:00:00.${String(n).padStart(6, '0')}Z`, event, ...fields });
    const release = row(2, 'claim_released', { waiting_for: 'review_operation', error: 'review still owns work' });
    for (const name of ['events', 'tools', 'progress']) routes.set(logUrl(name), response({ entries: [] }));
    routes.set(logUrl('supervisor'), response({ entries: [row(1, 'claimed'), release, row(3, 'claimed')] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    const entries = mount.querySelector('#log-entries');
    assert.equal(entries.children.length, 1);
    const [card] = entries.children;
    const name = () => card.querySelector('.log-name').textContent;
    assert.equal(name(), 'Stop pending: a review it covers has not stopped yet');
    card.open = true;
    entries.dispatchEvent({ type: 'toggle', target: card });
    const handedBack = card.querySelectorAll('.log-task-event').find((item) => item.querySelector('.log-name').textContent === 'Stop handed back');
    assert.match(handedBack.querySelector('.log-facts').textContent, /review it covers/);
    assert.doesNotMatch(handedBack.querySelector('.log-facts').textContent, /Stop press|undefined/);
    const emit = (data) => ws.emit('log', { data });
    emit(row(4, 'cascade_waiting', { waiting_for: 'delegated_cancel_refused' }));
    emit(row(5, 'claim_released', { waiting_for: 'review_operation' }));
    assert.equal(name(), 'Stop pending: an engine refused to stop a delegated run');
    emit(row(6, 'settled', { outcome: 'cancelled' }));
    emit(row(7, 'claim_released', { waiting_for: 'review_operation' }));
    assert.equal(name(), 'Stop completed');
    assert.equal(entries.children.length, 1);
});

test('Logs explains an unverified review controller in its expanded release', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    const error = 'review controller liveness could not be confirmed';
    ws.emit('log', { data: { type: 'cancel_intent', event: 'claim_released', task_id: 'root', request_id: 'ci_review',
        control_id: 'press', ts: '2026-12-13T10:00:00Z', waiting_for: 'review_controller_unverified', error } });
    const entries = mount.querySelector('#log-entries'), [card] = entries.children;
    assert.equal(card.querySelector('.log-name').textContent, 'Stop pending: could not confirm whether a review has stopped');
    card.open = true;
    entries.dispatchEvent({ type: 'toggle', target: card });
    const [release] = card.querySelectorAll('.log-task-event');
    release.open = true;
    entries.dispatchEvent({ type: 'toggle', target: release });
    assert.equal(release.querySelector('.log-words').textContent, error);
});

test('Logs paints a late live Stop refusal in place with its Errors count and Raw', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    const press = { request_id: 'request', control_id: 'press' };
    const row = (n, event, fields = {}) => ({ type: 'cancel_intent', ...press, task_id: 'root', event,
        ts: `2026-12-13T10:00:00.00000${n}Z`, ...fields });
    const emit = (data) => ws.emit('log', { data });
    emit(row(1, 'requested'));
    emit({ type: 'task_cancel_subtree_snapshot', root_task_id: 'root', ...press,
        ts: '2026-12-13T10:00:00.000002Z', descendant_task_ids: ['child'], descendant_count: 1 });
    emit(row(4, 'claimed'));
    const entries = mount.querySelector('#log-entries');
    const [card] = entries.children;
    assert.equal(entries.children.length, 1, 'a bound membership snapshot is a timeline row of the Stop');
    emit(row(5, 'claimed', { task_id: 'other' }));
    const order = [...entries.children];
    const timestamp = card.querySelector('.log-ts').textContent;
    card.open = true;
    entries.dispatchEvent({ type: 'toggle', target: card });
    const refusal = row(3, 'cascade_waiting', { waiting_for: 'delegated_cancel_refused', reason: 'engine_refused' });
    emit(refusal);  // no later frames, retry, refresh or filter click to make this paint
    assert.deepEqual([...entries.children], order);
    assert.equal(card.querySelector('.log-ts').textContent, timestamp);
    assert.equal(card.querySelector('.log-name').textContent, 'Stop pending: an engine refused to stop a delegated run');
    assert.equal(card.querySelector('.log-failure').hidden, true, 'a pending Stop is not a failed Stop');
    assert.equal(card.dataset.category, 'errors');
    const errors = mount.querySelector('[data-log-kind="errors"]');
    assert.equal(errors.hidden, false);
    assert.equal(errors.querySelector('.filter-count').textContent, '1');
    const [, membership, late, claim] = card.querySelectorAll('.log-task-event');
    assert.match(membership.querySelector('.log-name').textContent, /its subagent/);
    assert.equal(late.querySelector('.log-failure-word').textContent, 'Failed');
    assert.match(late.querySelector('.log-facts').textContent, /engine_refused.*Stop press press/);
    assert.equal(claim.querySelector('.log-name').textContent, 'Stop picked up');
    late.open = true;
    entries.dispatchEvent({ type: 'toggle', target: late });
    await settle();
    assert.deepEqual(JSON.parse(late.querySelector('.log-raw').textContent), refusal);
});

for (const delivery of ['history', 'live with backfilled source']) {
    test(`Logs retains a Stop refusal and opens its Raw after the timeline clips (${delivery})`, async (t) => {
        const { mount, routes, ws, calls, window } = setup(t);
        let tick = 0;
        const row = (event, fields = {}) => ({ type: 'cancel_intent', task_id: 'root', request_id: 'ci_request', control_id: 'press',
            cancel_record_id: `row-${tick}`, ts: `2026-12-13T10:00:${String(tick++).padStart(2, '0')}Z`, event, ...fields });
        const refusal = row('cascade_waiting', { waiting_for: 'delegated_cancel_refused', reason: 'engine_refused' });
        const text = JSON.stringify(refusal), sha256 = 'a'.repeat(64), representation = 'stored';
        const source = { v: 1, kind: 'log_row', log: 'supervisor', start: 10, length: text.length, sha256 };
        const compact = { ...refusal, _raw: { ref: 'refusal-ref', source, representation } };
        const history = [compact, row('cascade_waiting', { waiting_for: 'delegated_run' })];
        for (let i = 0; i < 15; i++) history.push(row('claimed'), row('cascade_settle_deferred'));
        history.push(row('settled', { outcome: 'cancelled' }), row('claimed', { task_id: 'different-root' }));
        for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
        if (delivery === 'history') routes.set(logUrl('supervisor'), response({ entries: history }));
        const rawUrl = '/api/logs/supervisor/raw?ref=refusal-ref&offset=0&limit=65536';
        routes.set(rawUrl, response({ source, representation, offset: 0, next_offset: text.length,
            total_bytes: text.length, has_more: false, sha256, text }));
        initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
        await settle();
        if (delivery !== 'history') {
            [refusal, ...history.slice(1)].forEach((data) => ws.emit('log', { data }));
            routes.set(logUrl('supervisor'), response({ entries: history }));
            ws.emit('open');
            await settle();
        }
        const entries = mount.querySelector('#log-entries');
        const card = entries.children.find((node) => node.dataset.taskGroup === 'stop|root|ci_request');
        assert.equal(entries.children.length, 2, 'same request and press strings on another task do not join');
        assert.equal(card.dataset.category, 'errors');
        mount.querySelector('[data-log-kind="errors"]').dispatchEvent({ type: 'click' });
        assert.equal(card.hidden, false);
        assert.equal(card.querySelector('.log-name').textContent, 'Stop completed');
        assert.equal(card.querySelector('.log-count').textContent, '33 events');
        card.open = true;
        entries.dispatchEvent({ type: 'toggle', target: card });
        assert.match(card.querySelector('[data-log-timeline-note]').textContent, /Earlier records are omitted/);
        assert.match(card.querySelector('[data-log-timeline-note]').textContent, /logs\/supervisor\.jsonl · task root · request ci_request/);
        const rows = card.querySelectorAll('.log-task-event');
        assert.equal(rows.length, 31, 'the normal tail plus just one retained refusal');
        const retained = rows[0];
        assert.match(retained.querySelector('.log-name').textContent, /an engine refused/);
        assert.match(retained.querySelector('.log-facts').textContent, /engine_refused.*Stop press press/);
        retained.open = true;
        entries.dispatchEvent({ type: 'toggle', target: retained });
        await settle();
        assert.ok(calls.includes(rawUrl));
        assert.deepEqual(JSON.parse(retained.querySelector('.log-raw').textContent), refusal);
        t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
        const key = `${CODE_PREFIX}logs.stop.waiting_delegated_cancel_refused`;
        loadDictionary({ language: 'de', english: false, revision: 7, entries: { [key]: { text: 'Das Stoppen wurde abgelehnt' } } });
        window.dispatchEvent({ type: 'ouro:language-changed' });
        assert.equal(retained.querySelector('.log-name').textContent, 'Das Stoppen wurde abgelehnt');
        assert.ok(retained.open);
        assert.deepEqual(JSON.parse(retained.querySelector('.log-raw').textContent), refusal);
    });
}

test('Logs keeps the other task\'s id off a closed card: a message sent, a message received; the opened row says it', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    ws.emit('log', { data: { type: 'task_message_routed', task_id: 'author-1', target_task_id: 'recipient-0123', status: 'written', ts: '2026-11-26T13:00:00Z' } });
    ws.emit('log', { data: { type: 'task_message_injected', task_id: 'receiver-1', source_task_id: 'sender-4567', provenance: 'independent_task',
        text_preview: 'the notes are ready', ts: '2026-11-26T13:00:01Z' } });
    await settle();
    const entries = mount.querySelector('#log-entries');
    for (const [card, other, words, fact] of [['author-1', 'recipient-0123', 'Message sent to another task', 'to task recipient-0123'],
        ['receiver-1', 'sender-4567', 'Message from another task', 'from task sender-4567']]) {
        const node = entries.children.find((each) => each.dataset.taskGroup === card);
        assert.equal(node.querySelector('.log-words').textContent, words, card);
        assert.ok(!node.querySelector('.log-head').textContent.includes(other), `${other} stays off the closed card`);
        node.open = true;
        entries.dispatchEvent({ type: 'toggle', target: node });
        const row = node.querySelector('.log-task-timeline').children[0];
        assert.ok(row.querySelector('.log-facts').textContent.includes(fact), fact);
    }
});

test('Logs keeps a subagent\'s id off its closed card: its role, model and event lead, its id is a fact of the opened card', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    ws.emit('log', { data: { type: 'send_message', is_progress: true, task_id: 'abcd1234-child', subagent_task_id: 'abcd1234-child',
        subagent_event: 'running', subagent_role: 'Reviewer', model: 'example-model', text: 'Checking the notes', ts: '2026-11-26T13:00:00Z' } });
    await settle();
    const entries = mount.querySelector('#log-entries');
    const card = entries.children.find((node) => node.dataset.taskGroup === 'abcd1234-child');
    assert.equal(card.querySelector('.log-words').textContent, 'Reviewer · agent model example-model — running');
    assert.ok(!card.querySelector('.log-head').textContent.includes('abcd1234'), 'the closed card says no id');
    card.open = true;
    entries.dispatchEvent({ type: 'toggle', target: card });
    assert.equal(card.querySelector('.log-facts').textContent, 'task abcd1234-child', 'the opened card says it whole');
    const row = card.querySelector('.log-task-timeline').children[0];
    assert.equal(row.querySelector('.log-name').textContent, 'Reviewer · agent model example-model — running');
});

test('Logs says a place\'s event came from a place and names the task that sent it, never the unknown sentinel', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    // A peer's answer to a letter as the mailbox delivers it (gateway/peer_letters_api.py writes it with place_event
    // provenance and no sending task, owner_mailbox.deliver_task_message says "unknown") and the supervisor logs it.
    const reply = { type: 'task_message_injected', task_id: 'asking-task', source_task_id: 'unknown', provenance: 'place_event',
        relayed_from_task_id: '', text_preview: 'A peer reply', ts: '2026-11-26T13:00:00Z' };
    ws.emit('log', { data: reply });
    // An ordinary place arrival (place_intake.py): the same provenance, its source the task that took the arrival.
    ws.emit('log', { data: { ...reply, task_id: 'arrival-reader', source_task_id: 'arrival-task-17', text_preview: 'A place arrival',
        ts: '2026-11-26T13:00:01Z' } });
    ws.emit('log', { data: { ...reply, task_id: 'peer-reader', source_task_id: 'sender-9', provenance: 'peer_task', ts: '2026-11-26T13:00:02Z' } });
    await settle();
    const entries = mount.querySelector('#log-entries');
    const opened = (id) => {
        const card = entries.children.find((node) => node.dataset.taskGroup === id);
        card.open = true;
        entries.dispatchEvent({ type: 'toggle', target: card });
        const row = card.querySelector('.log-task-timeline').children[0];
        return [card.querySelector('.log-words').textContent, row.querySelector('.log-facts').textContent];
    };
    const [placeWords, placeFacts] = opened('asking-task');
    assert.equal(placeWords, 'Message received from a place');
    assert.doesNotMatch(placeFacts, /from task|unknown/, 'no task sent it: no task is named');
    assert.match(placeFacts, /provenance place_event$/);
    const [arrivalWords, arrivalFacts] = opened('arrival-reader');
    assert.equal(arrivalWords, 'Message received from a place');
    assert.match(arrivalFacts, / · from task arrival-task-17 · provenance place_event$/, 'the task that handed it on, by value');
    const [peerWords, peerFacts] = opened('peer-reader');
    assert.equal(peerWords, 'Message from another task');
    assert.match(peerFacts, / · from task sender-9 · provenance peer_task$/, 'a task that sent it is named by value');
});

test('Logs shows an executor\'s problem as it wrote it: on the closed card and in its opened row', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    const envelope = '{"type":"TOOL_ERROR","message":"cannot open `foo.py` or *bar* [docs](http://example.com)"}';
    ws.emit('log', { data: { type: 'send_message', is_progress: true, task_id: 'run-1', ts: '2026-11-26T13:00:01Z', delegated_activity: {
        run_id: 'r1', after_seq: 0, through_seq: 2, source: { kind: 'run_events', read_through: 2 },
        parts: [{ kind: 'problem', actor: 'claude/a01', label: 'Read', text: envelope, seq: 2 }], technical: { count: 0, labels: [], seqs: [] }, gaps: [] } } });
    await settle();
    const entries = mount.querySelector('#log-entries');
    const card = entries.children.find((node) => node.dataset.taskGroup === 'run-1');
    assert.equal(card.querySelector('.log-words').textContent, 'cannot open `foo.py` or *bar* [docs](http://example.com)');
    card.open = true;
    entries.dispatchEvent({ type: 'toggle', target: card });
    const row = card.querySelector('.log-task-timeline').children[0];
    row.open = true;
    entries.dispatchEvent({ type: 'toggle', target: row });
    assert.ok(row.querySelector('.log-words').textContent.includes(envelope), 'opened, the envelope as written');
});

test('Logs says its rows again in a language chosen, or a translation that arrives, after they were drawn', async (t) => {
    const { mount, routes, ws, window } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    // The dictionary alone, as the shell's own language event follows it (the stub DOM has no overlay walker).
    const load = (payload) => {
        const doc = globalThis.document;
        if (!doc) return applyPayload(payload);
        const { body } = doc;
        doc.body = null;
        try { return applyPayload(payload); } finally { doc.body = body; }
    };
    t.after(() => load({ language: '', english: true, entries: {} }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    ws.emit('log', { data: { type: 'cancel_intent', event: 'claimed', task_id: 'c1', ts: '2026-11-26T13:00:00Z' } });
    ws.emit('log', { data: { type: 'send_message', is_progress: true, task_id: 'run-1', ts: '2026-11-26T13:00:01Z', delegated_activity: {
        run_id: 'r1', after_seq: 0, through_seq: 2, source: { kind: 'run_events', read_through: 2 }, parts: [],
        technical: { count: 2, labels: [['Read', 2]], seqs: [[1, 2]] }, gaps: [] } } });
    await settle();
    const rows = mount.querySelector('#log-entries').children;
    const stop = rows.find((node) => !node.dataset.taskGroup), card = rows.find((node) => node.dataset.taskGroup === 'run-1');
    stop.open = true;
    mount.querySelector('#log-entries').dispatchEvent({ type: 'toggle', target: stop });
    const said = () => [stop.querySelector('.log-name').textContent, stop.querySelector('.log-facts').textContent.split(' · ').at(-1),
        card.querySelector('.log-words').textContent];
    assert.deepEqual(said(), ['Stop picked up', 'task c1', '2 technical events']);
    load({ language: 'de', english: false, revision: 7, entries: { [`${CODE_PREFIX}logs.stop.claimed`]: { text: 'Stopp übernommen' },
        '{count} technical events': { text: '{count} technische Ereignisse' }, 'task {id}': { text: 'Aufgabe {id}' } } });
    window.dispatchEvent({ type: 'ouro:language-changed' });
    assert.deepEqual(said(), ['Stopp übernommen', 'Aufgabe c1', '2 technische Ereignisse'], 'the rows drawn before say it again');
    assert.deepEqual([stop.open, rows.find((node) => !node.dataset.taskGroup)], [true, stop], 'in place, still open');
    load({ language: '', english: true, entries: {} });
    window.dispatchEvent({ type: 'ouro:language-changed' });
    assert.deepEqual(said(), ['Stop picked up', 'task c1', '2 technical events'], 'and back');
});

test('Logs repaints its empty state and the overlay never observes the already rendered clear time as English', async (t) => {
    const { mount, routes, ws, window } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    const en = { language: '', english: true, entries: {} };
    const load = (payload) => {
        const doc = globalThis.document;
        const body = doc?.body;
        if (doc) doc.body = null;  // dictionary and producer event; exercise the real overlay explicitly below
        try { applyPayload(payload); } finally { if (doc) doc.body = body; }
        if (doc) window.dispatchEvent({ type: 'ouro:language-changed' });
    };
    t.after(() => load(en));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    const empty = mount.querySelector('[data-log-empty]');
    assert.equal(empty.textContent, 'No events yet. New events appear here.');
    ws.emit('log', { data: { type: 'test_event', ts: '2026-09-09T13:00:00Z' } });
    await mount.querySelector('[data-log-kind="tools"]').fire('click');
    const button = empty.querySelector('[data-log-show-all]');
    button.focus();
    assert.match(empty.textContent, /The filters hide every event\. Show all/);
    const template = 'Cleared at {time}. New events appear here.';
    load({ language: 'de', english: false, revision: 5, entries: {
        [template]: { text: 'Gelöscht um {time}. Neue Ereignisse erscheinen hier.' },
        'The filters hide every event.': { text: 'Die Filter blenden alle Ereignisse aus.' },
        'Show all': { text: 'Alle anzeigen' },
    } });
    assert.equal(empty.textContent, 'Die Filter blenden alle Ereignisse aus. Alle anzeigen');
    assert.equal(empty.querySelector('[data-log-show-all]'), button);
    assert.equal(globalThis.document.activeElement, button);
    await empty.fire('click', { target: button });
    assert.equal(empty.hidden, true);
    await mount.querySelector('#btn-clear-logs').fire('click');
    const rendered = empty.textContent;
    assert.match(rendered, /^Gelöscht um \d\d:\d\d\. Neue Ereignisse erscheinen hier\.$/);
    const overlay = createTranslator();
    // The double stores text as a string. Exercise the real overlay's text-node path with the actual producer as parent.
    const producer = empty.querySelector('[data-log-empty-words]') || empty;
    overlay.applyTo({ nodeType: 3, nodeValue: rendered, parentElement: producer });
    assert.ok(!pendingMisses().includes(rendered));
    // Outside the mark too: a phrase `fmt` finished is no label; the same words nobody composed would be asked for.
    overlay.applyTo({ nodeType: 3, nodeValue: rendered, parentElement: new NodeStub('span') });
    assert.ok(!pendingMisses().some((key) => key.startsWith('Gelöscht')));
    overlay.applyTo({ nodeType: 3, nodeValue: 'Gelöscht, sagt niemand', parentElement: new NodeStub('span') });
    assert.ok(pendingMisses().includes('Gelöscht, sagt niemand'));
    load(en);
    assert.equal(empty.textContent, template.replace('{time}', rendered.match(/\d\d:\d\d/)[0]));
});

test('Logs catches unavailable and malformed sources while retaining later live events', async (t) => {
    const { mount, routes, ws } = setup(t);
    routes.set(logUrl('events'), response(null));
    routes.set(logUrl('tools'), new Error('offline'));
    routes.set(logUrl('progress'), response({}, 503));
    routes.set(logUrl('supervisor'), { ok: true, json: async () => { throw new Error('not JSON'); } });
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    await settle();
    assert.match(mount.querySelector('.logs-history-status').textContent, /events, tools, progress, supervisor/);
    ws.emit('log', { data: { type: 'test_after_failure', ts: '2026-09-09T13:00:00Z' } });
    assert.equal(mount.querySelector('#log-entries').children.length, 1);
});

test('an older failed backfill cannot overwrite a newer complete reconnect result', async (t) => {
    const { mount, routes, ws } = setup(t);
    const pending = [];
    routes.set(logUrl('events'), () => new Promise((resolve) => pending.push(resolve)));
    for (const name of ['tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    ws.emit('open');
    pending[1](response({ entries: [{ type: 'new_backfill', ts: '2026-09-09T14:00:00Z' }] }));
    await settle();
    const status = mount.querySelector('.logs-history-status');
    assert.equal(status.hidden, true);
    pending[0](response({}, 503));
    await settle();
    assert.equal(status.hidden, true);
    assert.equal(status.textContent, '');
    assert.equal(mount.querySelector('#log-entries').children.length, 1);
});

// The limits card's rows (names, help, saving, drafts across reads) are checked in costs_limits.test.js.

test('Costs reads the allowance from the consciousness snapshot, /api/state when that fails, and opens its doors', async (t) => {
    const { mount, routes, window } = setup(t);
    const tabs = [];
    initCosts({ mount, state: { activePage: 'dashboard' }, openDashboardTab: async (tab) => { tabs.push(tab); } });
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/settings', response({ TOTAL_BUDGET: 200, OUROBOROS_PER_TASK_COST_USD: 50, OUROBOROS_CONSCIOUSNESS_DAILY_USD: 390 }));
    routes.set('/api/consciousness', response({ error: 'busy' }, 503));
    routes.set('/api/state', response({ bg_consciousness_enabled: true, bg_consciousness_state: { status: 'wake_paused',
        live_wake_task_id: 'wake-1', live_wake_held: true, spent_24h_usd: 301.2, daily_usd: 390, allowance_status: 'available',
        live_wake_hold: { cause: 'allowance', ceiling_usd: 2.99 } } }));
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'costs' } }));
    await settle(); await settle(); await settle();
    assert.equal(mount.querySelector('#setting-OUROBOROS_CONSCIOUSNESS_DAILY_USD').value, '390');
    // The 24 hours as a meter in money beside a limit (storage_format.js formatLimitUsd): the spend rounded up, what is
    // left rounded down, a bar of the share; nothing is left out, so the note under it is empty and hidden.
    assert.equal(mount.querySelector('#costs-allowance-spent').textContent, '$302');
    assert.equal(mount.querySelector('#costs-allowance-of').textContent, 'of $390');
    assert.equal(mount.querySelector('#costs-allowance-left').textContent, '$88 left');
    const bar = mount.querySelector('#costs-allowance-bar');
    assert.equal(bar.hidden, false);
    assert.equal(bar.getAttribute('style'), '--spend-share: 77.2%');
    const note = mount.querySelector('#costs-allowance-spend');
    assert.equal(note.textContent, '');
    assert.equal(note.hidden, true);
    assert.equal(mount.querySelector('[data-costs-consciousness]').getAttribute('aria-label'), 'Open Consciousness');
    const state = mount.querySelector('#costs-allowance-state');
    // The fixture reads a node's own text before its children's: the order in the page is the browser lane's.
    assert.match(state.textContent, /The consciousness wake-up is paused at its allowance \(\$2\.99\)\./);
    assert.match(state.querySelector('.costs-allowance-note').textContent, /^No spending estimate is available for Resume\./,
        'what follows from the fact is quieter than the fact');
    const door = state.querySelector('[data-open-task]');
    assert.equal(door.dataset.openTask, 'wake-1', 'the held wake\'s card in Main');
    const opened = [];
    window.addEventListener('ouro:open-task', ({ detail: { opener, ...task } }) => opened.push(task));
    const card = mount.querySelector('.costs-meters');
    await card.fire('click', { target: door });
    assert.deepEqual(opened, [{ task_id: 'wake-1', chat_id: 1 }]);
    await card.fire('click', { target: mount.querySelector('[data-costs-consciousness]') });
    assert.deepEqual(tabs, ['consciousness']);
});

test('Costs rewords the whole Resume note and its focused task door without reading or remounting', async (t) => {
    const { mount, routes, window, document, calls } = setup(t);
    const short = 'Estimated room on Resume: {additional} from the allowance, {available} available now because the total budget has less left';
    const suffix = '; raising the limit alone resumes nothing. Stop now on its card ends it and frees the clock for its next check.';
    const dictionary = (entries) => loadDictionary({ language: 'fr', english: false, entries });
    t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
    dictionary({ [short]: { text: 'Seulement {available} sur {additional}' } });
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/settings', response({ TOTAL_BUDGET: 200 }));
    routes.set('/api/consciousness', response({ enabled: true, status: 'wake_paused', live_wake_task_id: 'wake-1',
        live_wake_held: true, spent_24h_usd: 20, daily_usd: 20, allowance_status: 'exhausted',
        model_route: { value: 'local', local: true, layer: 'consciousness' },
        live_wake_hold: { cause: 'allowance', ceiling_usd: 20, resume_additional_usd: 7, resume_available_usd: 3 } }));
    const costs = initCosts({ mount, state: { activePage: 'dashboard' } });
    try {
        window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'costs' } }));
        await settle(); await settle(); await settle();
        const host = mount.querySelector('#costs-allowance-state');
        const note = () => host.querySelectorAll('.costs-allowance-line').find(line => line.querySelector('[data-open-task]'))
            .querySelector('.costs-allowance-note');
        const button = () => host.querySelector('[data-open-task]');
        const [heldNote, door] = [note(), button()];
        assert.match(host.textContent, /Local model/);
        assert.equal(heldNote.textContent, short.replace('{available}', '$3.00').replace('{additional}', '$7.00') + suffix);
        assert.ok(heldNote.hasAttribute('data-i18n-fmt'));
        assert.ok(pendingMisses().includes(short + suffix));
        assert.ok(pendingMisses().includes(CODE_PREFIX + 'consciousness.open_main'));
        assert.ok(!pendingMisses().some(key => key.includes('Resume') && /\$(7|3)\.00/.test(key)));
        door.focus();
        const reads = calls.length;
        dictionary({ [short + suffix]: { text: 'Disponibles : {available} sur {additional}. La reprise est manuelle.' },
            [CODE_PREFIX + 'consciousness.open_main']: { text: 'Ouvrir dans Main' },
            [CODE_PREFIX + 'consciousness.model.local']: { text: 'Modèle local' } });
        window.dispatchEvent({ type: 'ouro:language-changed' });
        assert.equal(calls.length, reads);
        const kept = () => {
            assert.ok(note() === heldNote, 'the held note stayed mounted');
            assert.ok(button() === door && document.activeElement === door, 'the original door kept focus');
            assert.equal(door.textContent, 'Ouvrir dans Main ↗');
            assert.equal(heldNote.textContent, 'Disponibles : $3.00 sur $7.00. La reprise est manuelle.');
        };
        kept();
        window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings-row', page: 'costs', row: 'TOTAL_BUDGET' } }));
        await settle(); await settle(); await settle();
        assert.equal(calls.filter(url => url === '/api/consciousness').length, 2);
        assert.match(host.textContent, /Modèle local/, 'the read really changed the row beside the focused link');
        kept();
        const opened = [];
        window.addEventListener('ouro:open-task', ({ detail: { opener, ...task } }) => opened.push(task));
        await mount.querySelector('.costs-meters').fire('click', { target: door });
        assert.deepEqual(opened, [{ task_id: 'wake-1', chat_id: 1 }]);
    } finally { costs.destroy(); }
});

test('Costs switches the focused total-budget wake door to the catalog label and back', async (t) => {
    const { mount, routes, window, document, calls } = setup(t);
    const english = { language: '', english: true, entries: {} };
    t.after(() => loadDictionary(english));
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/settings', response({ TOTAL_BUDGET: 200 }));
    routes.set('/api/consciousness', response({ enabled: true, status: 'wake_paused', live_wake_task_id: 'wake-1',
        live_wake_held: true, live_wake_hold: { cause: 'total_budget' } }));
    const costs = initCosts({ mount, state: { activePage: 'dashboard' } });
    try {
        window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'costs' } }));
        await settle(); await settle(); await settle();
        const button = () => mount.querySelector('#cost-total-state').querySelector('[data-open-task]');
        const door = button();
        assert.equal(door.textContent, 'Open in Main ↗');
        door.focus();
        const reads = calls.length;
        const french = { language: 'fr', english: false,
            entries: { [CODE_PREFIX + 'consciousness.open_main']: { text: 'Ouvrir dans Main' } } };
        for (const [dictionary, label] of [[french, 'Ouvrir dans Main ↗'], [english, 'Open in Main ↗']]) {
            loadDictionary(dictionary);
            window.dispatchEvent({ type: 'ouro:language-changed' });
            assert.equal(button(), door);
            assert.equal(document.activeElement, door);
            assert.equal(door.textContent, label);
            assert.equal(calls.length, reads);
        }
    } finally { costs.destroy(); }
});

test('Costs moved between the Dashboard and Settings says its wake door in the new list\'s scope at once, not when the read that follows the move answers', async (t) => {
    const { mount, routes, window, calls } = setup(t);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'costs' };
    const level = new NodeStub('section');
    level.className = 'settings-live-page';  // the class of Settings' own host (settings.js `liveLevel`)
    mount.className = 'dashboard-panel';
    t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
    const held = response({ enabled: true, status: 'wake_paused', live_wake_task_id: 'wake-1', live_wake_held: true,
        live_wake_hold: { cause: 'total_budget' } });
    let out = null;  // the read a move starts, answered when the test says
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/settings', response({ TOTAL_BUDGET: 200 }));
    routes.set('/api/consciousness', () => out?.promise ?? held);
    // The one body stands under whichever list shows it: look where it is.
    const door = () => [mount, level].map((host) => host.querySelector('#cost-total-state')).find(Boolean).querySelector('[data-open-task]');
    const costs = initCosts({ mount, state });
    try {
        hostLivePage('costs', level);
        loadDictionary({ language: 'fr', english: false, entries: Object.fromEntries([['dashboard-panel', 'Ici ↗'], ['settings-live-page', 'Là ↗']]
            .map(([scope, text]) => [`Open in Main ↗${SCOPE_SEPARATOR}.${scope}`, { text, provenance: 'imported' }])) });
        window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'costs' } }));
        await settle(); await settle(); await settle();
        const first = door();
        assert.equal(first.textContent, 'Ici ↗', 'loaded under the Dashboard');
        const moves = [
            ['Settings', 'Là ↗', () => { Object.assign(state, { activePage: 'settings', settingsPath: 'costs' }); settingsShows('costs', 'opened'); }],
            ['the Dashboard', 'Ici ↗', () => { state.activePage = 'dashboard'; window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'costs' } })); }],
        ];
        for (const [list, words, move] of moves) {
            let answer;
            out = { promise: new Promise((resolve) => { answer = resolve; }) };
            const reads = calls.filter((url) => url === '/api/consciousness').length;
            move();
            await settle(); await settle();
            assert.equal(calls.filter((url) => url === '/api/consciousness').length, reads + 1, `${list}: its read is out`);
            assert.ok(door() === first, 'the same door');
            assert.equal(door().textContent, words, `${list}: said in its scope while the read is still out`);
            answer(held);
            out = null;
            await settle(); await settle(); await settle();
            assert.ok(door() === first && door().textContent === words, `${list}: and after the answer`);
        }
    } finally { costs.destroy(); }
});

test('Costs says its no-estimate Resume sentence in its pin scoped to .costs-allowance-note, before and after a global generated translation arrives', async (t) => {
    const { mount, routes, window } = setup(t);
    const sentence = 'No spending estimate is available for Resume. Raising the limit alone resumes nothing. Stop now on its card ends it and frees the clock for its next check.';
    t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/settings', response({ TOTAL_BUDGET: 200 }));
    routes.set('/api/consciousness', response({ enabled: true, status: 'wake_paused', live_wake_task_id: 'wake-1',
        live_wake_held: true, spent_24h_usd: 20, daily_usd: 20, allowance_status: 'exhausted',
        live_wake_hold: { cause: 'allowance', ceiling_usd: 20 } }));
    const costs = initCosts({ mount, state: { activePage: 'dashboard' } });
    try {
        window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'costs' } }));
        await settle(); await settle(); await settle();
        const note = mount.querySelector('[data-costs-wake-advice]');
        assert.equal(note.textContent, sentence);
        const pin = { [`${sentence}${SCOPE_SEPARATOR}.costs-allowance-note`]: { text: 'Pas d’estimation.', provenance: 'imported' } };
        loadDictionary({ language: 'fr', english: false, entries: pin });
        window.dispatchEvent({ type: 'ouro:language-changed' });
        assert.equal(note.textContent, 'Pas d’estimation.');
        loadDictionary({ language: 'fr', english: false, revision: 2,
            entries: { ...pin, [sentence]: { text: 'Estimation générale.', provenance: 'generated' } } });
        window.dispatchEvent({ type: 'ouro:language-changed' });
        assert.equal(note.textContent, 'Pas d’estimation.', 'the global generated words do not outrank the scoped pin');
        assert.ok(mount.querySelector('[data-costs-wake-advice]') === note, 'the node stays');
    } finally { costs.destroy(); }
});

test('Costs reads the window once more when the room time it gave passes, and only then', async (t) => {
    const { mount, routes, window } = setup(t);
    initCosts({ mount, state: { activePage: 'dashboard' } });
    let reads = 0;
    routes.set('/api/cost-breakdown', response({}, 503));
    routes.set('/api/settings', response({ TOTAL_BUDGET: 200, OUROBOROS_PER_TASK_COST_USD: 50, OUROBOROS_CONSCIOUSNESS_DAILY_USD: 10 }));
    routes.set('/api/consciousness', () => {
        reads += 1;
        return reads === 1
            ? response({ enabled: true, spent_24h_usd: 12.4, daily_usd: 10, allowance_status: 'exhausted',
                allowance_room_after: new Date(Date.now() + 50).toISOString() })
            : response({ enabled: true, spent_24h_usd: 4, daily_usd: 10, allowance_status: 'available' });
    });
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'costs' } }));
    await settle(); await settle(); await settle();
    assert.equal(reads, 1);
    assert.match(mount.querySelector('#costs-allowance-state').textContent, /Consciousness limit reached/);
    await new Promise((resolve) => setTimeout(resolve, 1300));
    await settle(); await settle(); await settle();
    assert.equal(reads, 2, 'one read when the time it gave passed');
    assert.doesNotMatch(mount.querySelector('#costs-allowance-state').textContent, /limit reached/, 'the old time does not stand');
    await new Promise((resolve) => setTimeout(resolve, 300));
    assert.equal(reads, 2, 'no polling after it');
});

test('Dashboard binds stored, keyboard and programmatic selection to the same named panels', async (t) => {
    const { mount, window } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.appendChild(content);
    const changes = [];
    window.addEventListener('ouro:dashboard-subtab-shown', (event) => changes.push(event.detail.tab));
    const state = { dashboardActiveSubtab: 'costs' };
    const dashboard = initDashboard({ state });
    const tabs = dashboard.page.querySelectorAll('[role="tab"]');
    const strip = dashboard.page.querySelector('[role="tablist"]');
    const assertSelected = (name) => {
        assert.equal(state.dashboardActiveSubtab, name);
        assert.deepEqual(tabs.filter((tab) => tab.getAttribute('aria-selected') === 'true').map((tab) => tab.dataset.dashboardTab), [name]);
        assert.deepEqual(tabs.filter((tab) => tab.tabIndex === 0).map((tab) => tab.dataset.dashboardTab), [name]);
        for (const tab of tabs) {
            const panel = dashboard.page.querySelector(`#${tab.getAttribute('aria-controls')}`);
            assert.equal(panel.getAttribute('aria-labelledby'), tab.id);
            assert.equal(panel.hidden, tab.dataset.dashboardTab !== name);
            assert.equal(panel.classList.contains('active'), tab.dataset.dashboardTab === name);
        }
    };
    assertSelected('costs');
    assert.deepEqual(changes, ['costs']);
    const costs = dashboard.page.querySelector('#dashboard-tab-costs');
    // The pages are a vertical list (aria-orientation="vertical"): the arrow down moves to the next.
    await strip.fire('keydown', { target: costs, key: 'ArrowDown', preventDefault() {} });
    assertSelected('updates');
    assert.equal(document.activeElement.id, 'dashboard-tab-updates');
    assert.deepEqual(changes, ['costs', 'updates'], 'one key gesture causes one domain load');
    dashboard.activateTab('evolution');
    assertSelected('evolution');
    const evolution = dashboard.page.querySelector('#dashboard-tab-evolution');
    // Home goes to the list's first row, Activity (owner 27.11.2026).
    await strip.fire('keydown', { target: evolution, key: 'Home', preventDefault() {} });
    assertSelected('activity');
    const count = changes.length;
    dashboard.activateTab('not-a-tab');
    assertSelected('activity');
    assert.equal(changes.length, count);
    dashboard.destroy();
    await strip.fire('click', { target: costs });
    assertSelected('activity');
});

test('Logs files a wake-up group under Consciousness with its label, from the origin fact on its frames', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    ws.emit('log', { data: { type: 'tool_call_finished', tool: 'read_file', is_error: false, task_id: 'wake-1',
        initiator: 'consciousness', ts: '2026-09-16T12:00:00Z' } });
    ws.emit('log', { data: { type: 'tool_call_finished', tool: 'read_file', is_error: false, task_id: 'turn-2',
        ts: '2026-09-16T12:00:01Z' } });
    // A later frame of the same wake without the stamp (a supervisor-rebuilt
    // row) keeps the group's label: the fact is sticky once seen.
    ws.emit('log', { data: { type: 'task_heartbeat', task_id: 'wake-1', phase: 'running', ts: '2026-09-16T12:00:02Z' } });
    await settle();
    const entries = mount.querySelector('#log-entries');
    const card = (id) => entries.children.find((node) => node.dataset.taskGroup === id);
    assert.equal(card('wake-1').dataset.category, 'consciousness');
    assert.equal(card('wake-1').querySelector('.log-name').textContent, 'Consciousness');
    assert.equal(card('turn-2').dataset.category, 'tasks');
    assert.equal(card('turn-2').querySelector('.log-name').textContent, 'Task');
    assert.deepEqual([card('turn-2').querySelector('.log-task').textContent, card('turn-2').querySelector('.log-facts').textContent], ['', 'task turn-2']);
});

test('Logs names a card by its work and keeps a wake\'s or a typed run\'s origin beside the name', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    const named = (id, name) => ({ work_id: id, name, episode: { task_id: id, live: true } });
    const works = [named('wake-1', 'Morning review of open work'), named('rev-1', 'Check the release'), named('turn-2', 'Release notes')];
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' }, stateSnapshots: { latest: () => ({ works }) } });
    ws.emit('log', { data: { type: 'task_heartbeat', task_id: 'wake-1', initiator: 'consciousness', phase: 'running', ts: '2026-09-16T12:00:00Z' } });
    ws.emit('log', { data: { type: 'task_heartbeat', task_id: 'rev-1', task_type: 'review', phase: 'running', ts: '2026-09-16T12:00:01Z' } });
    ws.emit('log', { data: { type: 'task_heartbeat', task_id: 'turn-2', task_type: 'task', phase: 'running', ts: '2026-09-16T12:00:02Z' } });
    await settle();
    const head = (id) => ['.log-name', '.log-task'].map((part) => mount.querySelector('#log-entries').children
        .find((node) => node.dataset.taskGroup === id).querySelector(part).textContent);
    // Under All a wake still says it is one, a review that it is one; the generic Task gives its place to the name.
    assert.deepEqual(head('wake-1'), ['Consciousness', 'Morning review of open work']);
    assert.deepEqual(head('rev-1'), ['Review', 'Check the release']);
    assert.deepEqual(head('turn-2'), ['Release notes', '']);
});

test('Logs heads follow the state read: a name that comes after the events, a rename, never lost to a retired read', async (t) => {
    const { mount, routes, ws } = setup(t);
    // The history arrives before the first state read has applied (a cold load, a reconnect).
    routes.set(logUrl('events'), response({ entries: [{ type: 'task_heartbeat', task_id: 'root-1', phase: 'running', ts: '2026-11-26T13:00:00Z' }] }));
    for (const name of ['tools', 'progress']) routes.set(logUrl(name), response({ entries: [] }));
    routes.set(logUrl('supervisor'), response({ entries: [{ type: 'cancel_intent', event: 'requested', task_id: 'root-1', ts: '2026-11-26T13:00:01Z' }] }));
    const reads = createStateSnapshotSequencer(() => {});
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' }, stateSnapshots: reads });
    for (let turn = 0; turn < 6; turn += 1) await settle();
    const rows = () => mount.querySelector('#log-entries').children;
    const card = () => rows().find((node) => node.dataset.taskGroup === 'root-1');
    const stop = () => rows().find((node) => !node.dataset.taskGroup);
    const heads = () => [card().querySelector('.log-name').textContent, stop().querySelector('.log-task').textContent];
    assert.deepEqual(heads(), ['Task', ''], 'no read has named the task yet');
    const opened = card();
    opened.open = true;
    mount.querySelector('#log-entries').dispatchEvent({ type: 'toggle', target: opened });
    opened.querySelector('summary').focus();
    const read = (name) => reads.apply(reads.begin(), { works: [{ work_id: 'root-1', name, episode: { task_id: 'root-1', live: true } }] });
    read('Release notes');
    assert.deepEqual(heads(), ['Release notes', 'Release notes'], 'the read names both heads in place');
    assert.equal(card(), opened, 'the same card');
    assert.equal(opened.open, true, 'still open');
    assert.equal(globalThis.document.activeElement, opened.querySelector('summary'), 'the focus stays');
    read('Release notes for 7.13');
    assert.deepEqual(heads(), ['Release notes for 7.13', 'Release notes for 7.13'], 'a rename is said');
    // A reconnect retires the read; an event meanwhile keeps the name it had.
    reads.retire();
    ws.emit('log', { data: { type: 'task_heartbeat', task_id: 'root-1', phase: 'running', ts: '2026-11-26T13:00:05Z' } });
    await settle();
    assert.deepEqual(heads(), ['Release notes for 7.13', 'Release notes for 7.13'], 'a retired read takes no name away');
});

test('Logs keeps the executor chip quiet and prints its detail sentence as text (#360 A)', async (t) => {
    const { mount, routes, ws } = setup(t);
    for (const name of ['events', 'tools', 'progress', 'supervisor']) routes.set(logUrl(name), response({ entries: [] }));
    initLogs({ mount, ws, state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' } });
    const evidence = { delegated_runs_started: 2, delegated_runs_settled: 2, delegated_runs_succeeded: 1,
        delegated_runs_failed: 1, subscription_cost_usd: null, harness_models: [] };
    ws.emit('log', { data: { type: 'send_message', is_progress: true, task_id: 'child-x', ts: '2026-09-16T12:00:00Z',
        content: 'done', executor_route: 'codex', execution_evidence: evidence } });
    // An ungrouped row keeps the same pair: a quiet chip and its sentence beside it.
    ws.emit('log', { data: { type: 'executor_note', executor_route: 'claude', ts: '2026-09-16T12:00:01Z' } });
    // A live child's sentence keeps its coordinator's route, provenance and billing beside the executor's.
    ws.emit('log', { data: { type: 'executor_note', executor_route: 'codex', task_id: 'child-c', subagent_task_id: 'child-c',
        delegation_role: 'subagent', coordinator_route: 'openai/gpt-6-astra', coordinator_billing: 'measured',
        coordinator_provenance: 'parent_fallback', ts: '2026-09-16T12:00:02Z' } });
    await settle();
    const entries = mount.querySelector('#log-entries');
    const card = entries.children.find((node) => node.dataset.taskGroup === 'child-x');
    const chip = card.querySelector('.log-executor-chip');
    assert.equal(chip.parentElement, card.querySelector('.log-facts'), 'the quiet chip stands among the card\'s facts');
    assert.match(chip.textContent, /Codex · 1 of 2 runs failed$/);
    const detail = card.querySelector('.log-executor-detail');
    assert.equal(detail.parentElement, card, 'its sentence opens with the card\'s fold');
    assert.equal(detail.hidden, false, 'the detail is visible text, not a hover-only title');
    assert.equal(detail.textContent, chip.getAttribute('title'), 'the sentence is the chip\'s own title, said as text');
    assert.match(detail.textContent, /2 runs settled \(1 ok, 1 failed\)/);
    const standalone = entries.children.find((node) => !node.dataset.taskGroup);
    assert.match(standalone.querySelector('.log-executor-chip').textContent, /Claude Code$/);
    assert.match(standalone.querySelector('.log-executor-detail').textContent, /^Dispatched to Claude Code/);
    assert.doesNotMatch(standalone.querySelector('.log-executor-detail').textContent, /Coordinator/, 'no route, no coordinator clause');
    const coordinated = [...entries.children].find((node) => node.querySelector('.log-executor-detail')?.textContent.includes('Codex —'));
    assert.equal(coordinated.querySelector('.log-executor-detail').textContent, 'Dispatched to Codex — run evidence arrives with the '
        + "terminal receipt. Coordinator: gpt-6-astra (parent's fallback) · bills as measured");
});

test('Activity treats skill provenance as an ordinary paused schedule', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(schedulesUrl, response({ tasks: [
        { id: 'held', name: 'Held skill', enabled: false, status: 'disabled', source: 'skill_manifest',
          skill: 'demo', trigger: { type: 'cron', expr: '* * * * *' } },
    ] }));
    await initActivity({ mount, ws }).refresh();
    const row = section(mount, 'schedules').querySelector('.activity-row');
    assert.equal(row.querySelector('[data-act="schedule-toggle"]').textContent, 'Enable');
    assert.match(row.textContent, /from skill demo/);
    assert.equal(row.querySelector('[data-act="schedule-delete"]').dataset.managed, undefined);
});

test('saved Pause with unreadable tree authority remains unknown in Activity and shared Restart', async (t) => {
    const { confirmAndSendRestart } = await import('../modules/chat_activity.js');
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(queueUrl, response({ queue: { running: [], pending: [{ id: 'held', task: {
        id: 'held', root_task_id: 'held', type: 'task', title: 'Saved work', _budget_pause: { reason: 'owner' },
    } }] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false,
        active_chat_activities: [{ activity_id: 'held', phase: 'unknown' }], active_chat_activities_complete: false }));
    await initActivity({ mount, ws }).refresh();
    assert.match(section(mount, 'queue').textContent, /Activity unconfirmed/);
    assert.doesNotMatch(section(mount, 'queue').textContent, /paused/);
    assert.equal(section(mount, 'queue').querySelector('[data-act="task-control"]').dataset.budgetPaused, undefined);
    let body = '';
    const result = await confirmAndSendRestart({ ws,
        openConfirmDialog: async (options) => { body = options.body; return false; } });
    assert.equal(result, 'cancelled');
    assert.match(body, /Pause status could not be read/);
});

test('Restart warns about a pausing child of a parked root, once, until it settles', async (t) => {
    const { confirmAndSendRestart } = await import('../modules/chat_activity.js');
    const { routes, ws } = setup(t);
    const root = { activity_id: 'root', phase: 'budget_paused' };
    const child = { activity: 'working', transition: 'pausing', confirmed: true };
    const snapshot = (members, extra = {}) => ({ active_chat_activities: [root],
        active_chat_activities_complete: true, works_complete: true,
        works: [projectedWork('root', 'paused', { members: { states: members } })], ...extra });
    const read = async (body) => {
        routes.set(backgroundUrl, response(body));
        let words;
        assert.equal(await confirmAndSendRestart({ ws,
            openConfirmDialog: async (options) => { words = options.body; return false; } }), 'cancelled');
        return words;
    };
    assert.match(await read(snapshot({ child })), /1 task is still pausing/);
    assert.match(await read(snapshot({ child }, { active_chat_activities: [root,
        { activity_id: 'child', phase: 'budget_pausing' }] })), /1 task is still pausing/);
    assert.match(await read(snapshot({ child, sibling: child })), /2 tasks are still pausing/);
    assert.doesNotMatch(await read(snapshot({ child: { ...child, activity: 'paused', transition: 'none' } })), /still pausing/);
    assert.match(await read(snapshot({ child: { ...child, confirmed: false } })), /Pause status could not be read/);
    assert.match(await read(snapshot({}, { works_complete: false })), /Pause status could not be read/);
});

test('Activity Resume follows the root census while owner Pause is settling', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(queueUrl, response({ queue: { running: [], pending: ['root', 'child'].map((id) => ({ id, task: {
        id, root_task_id: 'root', type: 'task', title: id, _budget_pause: { reason: 'owner' },
    } })) } }));
    const activity = initActivity({ mount, ws });
    for (const phase of ['budget_pausing', 'unknown', undefined, 'budget_paused']) {
        routes.set(backgroundUrl, response({ bg_consciousness_enabled: false,
            active_chat_activities: phase ? [{ activity_id: 'root', phase }] : [],
            active_chat_activities_complete: phase !== undefined,
            works: phase?.startsWith('budget_') ? [projectedWork('root', 'paused', {
                members: { states: { child: { activity: 'paused', confirmed: true } } } })] : [] }));
        await activity.refresh();
        for (const id of ['root', 'child']) {
            const button = section(mount, 'queue').querySelector(`[data-id="${id}"]`);
            assert.equal(button.dataset.budgetPaused, phase?.startsWith('budget_') ? '1' : undefined, `${id}: ${phase}`);
        }
    }
});

test('Activity names saved sleep without claiming a budget pause and preserves owner Pause precedence', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const queue = { running: [], pending: [{ id: 'sleeping-root', task: {
        id: 'sleeping-root', root_task_id: 'sleeping-root', type: 'task', title: 'Saved sleep',
        _budget_pause: { reason: 'sleep' },
    } }] };
    routes.set(queueUrl, response({ queue }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, works: [projectedWork('sleeping-root', 'waiting', {
        because: [{ code: 'sleeping', text: 'Sleeping until it is woken' }] })] }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    assert.match(section(mount, 'queue').textContent, /Sleeping/);
    assert.doesNotMatch(section(mount, 'queue').textContent, /paused \(budget\)/);
    assert.equal(section(mount, 'queue').querySelector('[data-act="task-control"]').dataset.budgetPaused, undefined);
    queue.budget_root_fences = [{ root_task_id: 'sleeping-root', status: 'paused', cause: 'owner_pause' }];
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false,
        works: [projectedWork('sleeping-root', 'paused')],
        active_chat_activities: [{ activity_id: 'sleeping-root', phase: 'budget_paused' }] }));
    await activity.refresh();
    assert.match(section(mount, 'queue').textContent, /Paused/);
    assert.doesNotMatch(section(mount, 'queue').textContent, /Sleeping|budget/);
});

// Census rows as gateway/state.py publishes them: the row's own stored status, axes and checkpoint.
const censusAxes = (status, execution) => ({ schema_version: 1, lifecycle: { status },
    execution: { status: execution, reason_code: execution === 'ok' ? 'final_message' : 'provider_unavailable' },
    artifacts: { status: 'not_applicable' }, objective: { status: 'not_evaluated', source: 'none' },
    review: { status: 'skipped', trigger: 'not_evaluated' } });
const outcomeRow = (activity_id, status, execution, phase, synthesis, extra = {}) => ({ activity_id, kind: 'managed_task',
    phase, status, outcome_axes: censusAxes(status, execution), root_phase_checkpoint: { post_task_synthesis: synthesis }, ...extra });
const chip = (row) => {
    const status = row.querySelector('[data-activity-phase]');
    const second = status?.nextElementSibling;
    return status && { text: status.textContent, phase: status.dataset.phase, label: status.getAttribute('aria-label'),
        secondary: second.hidden ? '' : second.textContent };
};
const rowOf = (mount, id) => section(mount, 'queue').querySelector(`[data-id="${id}"]`).parentElement.parentElement;

test('Activity shows a row\'s own known outcome first and its unfinished finalization beside it', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const now = Date.now;
    Date.now = () => 100000;
    t.after(() => { Date.now = now; });
    const running = (id, extra = {}) => ({ id, type: 'task', runtime_sec: 9, task: { id, root_task_id: id, title: `Work ${id}`, ...extra } });
    routes.set(queueUrl, response({ queue: {
        running: ['failed-root', 'done-root', 'warn-root', 'cancelled-root', 'live-root'].map((id) => running(id)).concat(
            running('child-1', { root_task_id: 'failed-root', parent_task_id: 'failed-root', title: 'Child of the failed root' })),
        pending: [{ id: 'queued-root', type: 'task', task: { id: 'queued-root', root_task_id: 'queued-root', title: 'Queued work' } }],
    } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities_complete: true,
        works: [...['failed-root', 'done-root', 'warn-root', 'cancelled-root', 'live-root'].map((id) => projectedWork(id, 'working')),
            projectedWork('queued-root', 'queued'), projectedWork('late-root', 'paused'),
            projectedWork('tree', 'working', { members: { states: { 'child-1': { activity: 'working', confirmed: true } } } })],
        active_chat_activities: [
            outcomeRow('failed-root', 'failed', 'infra_failed', 'finalizing', 'running'),
            outcomeRow('done-root', 'completed', 'ok', 'finalizing', 'pending_once'),
            outcomeRow('warn-root', 'completed', 'degraded', 'working', 'completed'),
            outcomeRow('cancelled-root', 'cancelled', 'cancelled', 'working', ''),
            { activity_id: 'live-root', kind: 'managed_task', phase: 'working', status: 'running', outcome_axes: censusAxes('running', 'ok') },
            { activity_id: 'queued-root', kind: 'managed_task', phase: 'queued' },
            outcomeRow('answered-direct', 'completed', 'ok', 'finalizing', 'running', { kind: 'direct_chat', started_at: 90 }),
            outcomeRow('late-root', 'completed', 'ok', 'budget_paused', 'paused', { pause_cause: 'owner' }),
            { activity_id: 'thinking-direct', kind: 'direct_chat', phase: 'thinking', started_at: 95 },
        ] }));
    await initActivity({ mount, ws }).refresh();
    const queue = section(mount, 'queue');
    assert.equal(queue.querySelectorAll('.activity-row').length, 10, 'every occupied row stays listed');
    assert.deepEqual(chip(rowOf(mount, 'failed-root')), { text: 'Stopped', phase: 'cancelled',
        label: 'Task status: Stopped, Finalizing…', secondary: 'Finalizing…' });
    assert.doesNotMatch(rowOf(mount, 'failed-root').textContent, /running/, 'the outcome replaces the occupancy word');
    assert.match(rowOf(mount, 'failed-root').textContent, / · 9s/);
    assert.deepEqual(chip(rowOf(mount, 'done-root')).text + chip(rowOf(mount, 'done-root')).secondary, 'DoneFinalizing…');
    assert.deepEqual(chip(rowOf(mount, 'warn-root')), { text: 'Done with warnings', phase: 'warn',
        label: 'Task status: Done with warnings', secondary: '' });
    assert.equal(chip(rowOf(mount, 'cancelled-root')).text, 'Stopped');
    // No known outcome: the queue's own words, exactly as before.
    for (const [id, word] of [['live-root', /Working · 9s/], ['queued-root', /Queued work[\s\S]*Queued/]]) {
        assert.equal(chip(rowOf(mount, id)), null, id);
        assert.match(rowOf(mount, id).textContent, word);
    }
    // A child never borrows its root's result, even while that root's census row is Stopped.
    assert.equal(chip(rowOf(mount, 'child-1')), null);
    assert.match(rowOf(mount, 'child-1').textContent, /Child of the failed root[\s\S]*Working/);
    assert.doesNotMatch(rowOf(mount, 'child-1').textContent, /Stopped/);
    // Census-only rows: a known answer with late work, a late Pause beside its Done, a plain turn.
    assert.deepEqual(chip(rowOf(mount, 'answered-direct')).text + '|' + chip(rowOf(mount, 'answered-direct')).secondary,
        'Done|Finalizing…');
    assert.match(rowOf(mount, 'answered-direct').textContent, /Direct turn[\s\S]*· 10s/);
    // The census's `owner` cause also covers Ouroboros's own Pause: without a work it never says who paused.
    assert.deepEqual(chip(rowOf(mount, 'late-root')), { text: 'Done', phase: 'done',
        label: 'Task status: Done, Paused', secondary: 'Paused' });
    assert.equal(chip(rowOf(mount, 'thinking-direct')), null);
    assert.equal(rowOf(mount, 'thinking-direct').querySelector('[data-i18n-skip]').textContent, 'Thinking');
    assert.match(rowOf(mount, 'thinking-direct').textContent, /· 5s/);
    // Known outcomes keep the shared chip in the cards' tones: Done with warnings green, Stopped neutral, whatever ended it.
    const look = (id) => {
        const status = rowOf(mount, id).querySelector('[data-activity-phase]');
        const mark = status.firstElementChild;
        return [status.dataset.chipTone, `${mark.dataset.shape}/${mark.dataset.hue}`];
    };
    assert.deepEqual(look('failed-root'), ['neutral', 'dot/neutral']);
    assert.deepEqual(look('warn-root'), ['ok', 'dot/ok']);
    assert.deepEqual(look('cancelled-root'), ['neutral', 'dot/neutral']);
    // Controls follow occupancy and the existing pause facts, never the outcome.
    const controls = Object.fromEntries(queue.querySelectorAll('[data-act="task-control"]').map((button) =>
        [button.dataset.id, [button.dataset.root, button.dataset.budgetPaused]]));
    assert.deepEqual(controls, {
        'failed-root': ['1', undefined], 'done-root': ['1', undefined], 'warn-root': ['1', undefined],
        'cancelled-root': ['1', undefined], 'live-root': ['1', undefined], 'child-1': [undefined, undefined],
        'queued-root': ['1', undefined], 'answered-direct': ['1', undefined], 'late-root': ['1', '1'],
        'thinking-direct': ['1', undefined],
    });
    assert.ok(queue.querySelectorAll('[data-activity-phase]').every((node) => node.closest('[data-i18n-skip]')),
        'chip words come from the translation seam, so the overlay leaves them alone');
});

test('Activity separates the pause word from confirmed work context and offers only declared controls', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const paused = (id, extra = {}) => outcomeRow(id, 'completed', 'ok', 'budget_paused', 'paused', { pause_cause: 'owner', ...extra });
    const pausedWork = (id, code, text, extra = {}) => ({ work_id: id, room: 1, activity: 'paused', confirmed: true,
        episode: { task_id: id, live: true }, because: [{ code, text }], tails: [], controls: [], ...extra });
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities_complete: true,
        active_chat_activities: [...['by-owner', 'by-mind', 'unnamed', 'unconfirmed'].map((id) => paused(id)),
            paused('reviewed', { finishing_reviews: true })],
        works: [pausedWork('by-owner', 'paused_by_owner', 'You paused it'),
            pausedWork('by-mind', 'paused_by_mind', 'Ouroboros: pause before the update'),
            pausedWork('unconfirmed', 'paused_by_owner', 'You paused it', { confirmed: false })], works_complete: true }));
    await initActivity({ mount, ws }).refresh();
    const rows = section(mount, 'queue').querySelectorAll('.activity-row');
    assert.equal(rows.length, 5, 'rows without controls remain visible');
    for (const text of ['You paused it', 'Ouroboros: pause before the update']) {
        const matches = rows.filter((row) => row.textContent.includes(text));
        assert.equal(matches.length, 1, text);
        const [row] = matches;
        assert.equal(chip(row).secondary, 'Paused', 'the chip keeps only the state word');
        assert.equal(row.querySelector('[data-act="task-control"]'), null, 'empty controls invent no action');
    }
    for (const id of ['unnamed', 'unconfirmed']) {
        const row = rowOf(mount, id);
        assert.equal(chip(row).secondary, 'Paused', id);
        assert.doesNotMatch(row.textContent, /You paused it|Ouroboros: pause before the update/);
    }
    assert.equal(chip(rowOf(mount, 'reviewed')).secondary, 'Paused · Review work finishing');
});

test('Activity keeps pause words for members and paints a host hold beside a known outcome as text', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const member = (id) => ({ id, task: { id, root_task_id: 'paused-root', parent_task_id: id === 'paused-root' ? '' : 'paused-root',
        type: 'task', title: id, _budget_pause: { reason: 'owner' } } });
    routes.set(queueUrl, response({ queue: { running: [], pending: [member('paused-root'), member('member-1')],
        budget_root_fences: [{ root_task_id: 'paused-root', status: 'paused', cause: 'owner_pause' }] } }));
    const hold = { label: '<img src=x onerror="globalThis.pwned=1">', detail: 'binding unavailable' };
    const activities = [outcomeRow('paused-root', 'completed', 'ok', 'budget_paused', 'paused', { pause_cause: 'owner' }),
        outcomeRow('held-root', 'failed', 'infra_failed', 'finalizing', 'running', { project_admission_hold: hold })];
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: activities,
        active_chat_activities_complete: false, works: [projectedWork('paused-root', 'paused', {
            members: { states: { 'member-1': { activity: 'paused', confirmed: true } } } })] }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    // The root's own row knows its answer; its member keeps the tree's pause word and Resume.
    assert.equal(chip(rowOf(mount, 'paused-root')).text, 'Done');
    assert.equal(chip(rowOf(mount, 'member-1')), null);
    assert.match(rowOf(mount, 'member-1').textContent, /Paused/);
    for (const id of ['paused-root', 'member-1']) {
        assert.equal(section(mount, 'queue').querySelector(`[data-id="${id}"]`).dataset.budgetPaused, '1', id);
    }
    // A partial census still describes its own rows; the host's hold text never becomes markup.
    assert.deepEqual(chip(rowOf(mount, 'held-root')).secondary, hold.label);
    assert.equal(section(mount, 'queue').querySelectorAll('img').length, 0);
    assert.doesNotMatch(section(mount, 'queue').textContent, /Nothing running/);
    // Without a census the rows stay visible, but their stop is unconfirmed.
    routes.set(backgroundUrl, response({}, 503));
    await activity.refresh();
    assert.equal(section(mount, 'queue').querySelectorAll('[data-activity-phase]').length, 0);
    assert.match(rowOf(mount, 'paused-root').textContent, /Activity unconfirmed/);
    assert.equal(section(mount, 'queue').querySelectorAll('.activity-row').length, 2);
});

test('Activity keeps a queue row\'s own wait beside its known outcome and shows no model-call telemetry', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const hold = { label: 'Waiting for Project verification', detail: 'binding unavailable' };
    const root = (id, title, extra = {}) => ({ id, type: 'task', task: { id, root_task_id: id, title, ...extra } });
    routes.set(queueUrl, response({ queue: {
        running: [
            { ...root('sleep-root', 'Sleeping answered work'), owner_wait: { state: 'waiting', reason: 'sleep', sleep: { mode: 'warm' } } },
            root('live-model', 'Finalizing with a model'),
            root('held-queue', 'Held work', { project_admission_hold: hold }),
        ],
        pending: [
            root('restart-root', 'Saved before Quit', { _budget_pause_hold: { reason: 'saved_work_hold' } }),
            root('pending-root', 'Requeued'),
        ],
    } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities_complete: true,
        works: [projectedWork('sleep-root', 'waiting', { because: [{ code: 'sleeping', text: 'Sleeping until it is woken' }] }),
            projectedWork('live-model'), projectedWork('held-queue'), projectedWork('restart-root', 'paused', {
                because: [{ code: 'saved_on_stop', text: 'Saved when the app stopped' }] }), projectedWork('pending-root', 'queued')],
        active_chat_activities: [
            outcomeRow('sleep-root', 'completed', 'ok', 'finalizing', 'running'),
            outcomeRow('live-model', 'completed', 'ok', 'working', 'running',
                { model_activity: { phase: 'awaiting_response', task_attempt: 1 } }),
            outcomeRow('held-queue', 'failed', 'infra_failed', 'finalizing', 'running', { project_admission_hold: hold }),
            outcomeRow('restart-root', 'completed', 'ok', 'budget_paused', 'completed', { pause_cause: 'restart' }),
            outcomeRow('pending-root', 'failed', 'infra_failed', 'queued', 'completed'),
        ] }));
    await initActivity({ mount, ws }).refresh();
    const pair = (id) => [chip(rowOf(mount, id)).text, chip(rowOf(mount, id)).secondary];
    // A queue wait outranks the census's merely active phase; the outcome still leads.
    assert.deepEqual(pair('sleep-root'), ['Done', 'Waiting']);
    assert.deepEqual(pair('restart-root'), ['Done', 'Paused']);
    assert.deepEqual(pair('pending-root'), ['Stopped', 'Queued']);
    assert.equal(chip(rowOf(mount, 'sleep-root')).label, 'Task status: Done, Waiting');
    // Activity carries no model-call telemetry: finalization stays a generic fact.
    assert.deepEqual(pair('live-model'), ['Done', 'Finalizing…']);
    assert.doesNotMatch(section(mount, 'queue').textContent, /request|response/i);
    // The queue line names its own hold once; the chip does not repeat it.
    assert.deepEqual(pair('held-queue'), ['Stopped', 'Finalizing…']);
    assert.equal(rowOf(mount, 'held-queue').textContent.split(hold.label).length, 2);
    // Resume stays exactly where the queue facts put it.
    const paused = Object.fromEntries(section(mount, 'queue').querySelectorAll('[data-act="task-control"]')
        .map((button) => [button.dataset.id, button.dataset.budgetPaused]));
    assert.deepEqual(paused, { 'sleep-root': undefined, 'live-model': undefined, 'held-queue': undefined,
        'restart-root': '1', 'pending-root': undefined });
});

test('A Project hold beside another reason: the visible line says each once, before and after Resume and past its deadline', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const hold = { reason: 'project_routing_fence_lookup_failed', label: 'Waiting for Project verification',
        detail: 'binding unavailable' };
    const admission = { code: 'project_admission', text: hold.label };
    const byOwner = { code: 'paused_by_owner', text: 'You paused it' };
    const root = (id) => ({ id, type: 'task', task: { id, root_task_id: id, title: `Held ${id}`, project_admission_hold: hold } });
    routes.set(queueUrl, response({ queue: { running: [], pending: ['before', 'after', 'expired'].map(root) } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [],
        active_chat_activities_complete: true, works: [
            // Before Resume: the owner's Pause speaks; the hold it will leave is its second reason.
            projectedWork('before', 'paused', { because: [byOwner, admission] }),
            // After Resume: the hold is said first (``classify_member``); the earlier attempt's helpers stay tails.
            projectedWork('after', 'waiting', { because: [admission, { code: 'earlier_work_unconfirmed',
                text: "Continue starts when the earlier attempt's work is confirmed finished" }],
            tails: [{ code: 'helpers_running', count: 2, text: '2 subagents still working' }] }),
            // Past its deadline the line says who paused it; the hold is not one of those reasons.
            projectedWork('expired', 'paused', { because: [{ code: 'deadline_expired', text: 'Deadline expired' }, byOwner,
                admission], controls: [{ action: 'stop', target: 'expired' }] })] }));
    await initActivity({ mount, ws }).refresh();
    const times = (id, words) => rowOf(mount, id).querySelector('.activity-sub').textContent.split(words).length - 1;
    for (const id of ['before', 'after', 'expired']) assert.equal(times(id, hold.label), 1, id);
    assert.equal(times('before', 'You paused it'), 1);
    assert.equal(times('expired', 'You paused it'), 1);
    assert.equal(times('expired', 'Deadline expired'), 1);
    assert.equal(times('after', '2 subagents still working'), 1);
    assert.equal(times('after', 'Continue starts'), 0, 'no start is promised while its Project check stands');
});

test('A Project hold its line already says, with no detail, adds no dangling separator', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const hold = { reason: 'project_routing_fence_lookup_failed', label: 'Waiting for Project verification' };
    routes.set(queueUrl, response({ queue: { running: [], pending: [{ id: 'bare', type: 'task',
        task: { id: 'bare', root_task_id: 'bare', title: 'Held bare', project_admission_hold: hold } }] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [],
        active_chat_activities_complete: true, works: [projectedWork('bare', 'waiting',
            { because: [{ code: 'project_admission', text: hold.label }] })] }));
    await initActivity({ mount, ws }).refresh();
    const text = rowOf(mount, 'bare').querySelector('.activity-sub').textContent;
    assert.equal(text.split(hold.label).length - 1, 1);
    assert.doesNotMatch(text, /(?:·|:)\s*$/);
});

test('A retried row says only what the read of its current attempt says, and keeps its control', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const run = (id, attempt, extra = {}) => ({ id, type: 'task', attempt, runtime_sec: 9,
        task: { id, root_task_id: id, title: `Work ${id}`, ...extra } });
    const stop = (id) => ({ controls: [{ action: 'stop', target: id }] });
    const thinking = (id, extra = {}) => projectedWork(id, 'working', { call: 'thinking', ...stop(id), ...extra });
    const counted = (id, attempt, phase = 'working') => ({ activity_id: id, kind: 'managed_task', phase, task_attempt: attempt });
    routes.set(queueUrl, response({ queue: { pending: [], running: [
        run('old-thinking', 2), run('old-ending', 2), run('old-paused', 2), run('agreed', 1), run('kept-ending', 1),
        run('ahead', 1), run('helper', 2, { root_task_id: 'agreed', parent_task_id: 'agreed', title: 'Helper of agreed' }),
    ] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities_complete: true,
        works: [thinking('old-thinking'), projectedWork('old-ending', 'working', stop('old-ending')),
            projectedWork('old-paused', 'paused'), projectedWork('kept-ending', 'working', stop('kept-ending')),
            thinking('ahead'), thinking('agreed', { members: { states: {
                helper: { activity: 'working', call: 'thinking', confirmed: true, mark: 'moving' } } } })],
        active_chat_activities: [counted('old-thinking', 1), counted('old-paused', 1, 'budget_paused'),
            counted('agreed', 1), counted('ahead', 2), ...['old-ending', 'kept-ending'].map((id) =>
                outcomeRow(id, 'completed', 'ok', 'finalizing', 'running', { task_attempt: 1 }))] }));
    await initActivity({ mount, ws }).refresh();
    const sub = (id) => rowOf(mount, id).querySelector('.activity-sub').textContent;
    const control = (id) => {
        const button = section(mount, 'queue').querySelector(`[data-id="${id}"]`);
        return [button.dataset.root, button.dataset.budgetPaused, button.dataset.resume, button.textContent];
    };
    // The census still describes attempt 1 of rows the queue already runs as attempt 2: neither that Thinking, that
    // Done · Finalizing… nor that Paused is the running attempt's state. Each row says it is unconfirmed beside the
    // running attempt's own time and ranks by the queue, so no Paused group forms.
    for (const id of ['old-thinking', 'old-ending', 'old-paused']) {
        assert.equal(sub(id), 'Activity unconfirmed · 9s', id);
        assert.equal(chip(rowOf(mount, id)), null, id);
    }
    assert.equal(section(mount, 'queue').querySelector('details[data-open-key="paused"]'), null);
    // Both reads name one attempt: the census's word or outcome and the queue's time stand together.
    assert.equal(sub('agreed'), 'Thinking · 9s');
    const kept = chip(rowOf(mount, 'kept-ending'));
    assert.deepEqual([kept.text, kept.secondary], ['Done', 'Finalizing…']);
    assert.match(sub('kept-ending'), / · 9s/);
    // The census already speaks for attempt 2 while the queue still times attempt 1: the word stays, the time goes.
    assert.equal(sub('ahead'), 'Thinking');
    // A legacy member has no attempt witness: keep its own phase without joining a clock or borrowing the root's attempt.
    assert.equal(sub('helper'), 'Thinking');
    assert.deepEqual(control('helper'), [undefined, undefined, undefined, 'Stop…']);
    // Every control keeps its target and rights: each running root's Stop, the paused row's Resume.
    for (const id of ['old-thinking', 'old-ending', 'kept-ending', 'ahead']) assert.deepEqual(control(id), control('agreed'), id);
    assert.deepEqual(control('old-paused').slice(0, 3), ['1', '1', '1']);
});

// ---------------------------------------------------------------------------
// Dashboard -> Storage: the real controller over the fixture's fetch, window and document.
// ---------------------------------------------------------------------------

const storageUrl = '/api/storage';
const measureUrl = '/api/storage/measure';
const cancelUrl = '/api/storage/measure/cancel';
const storageVolume = { free_bytes: 170e9, total_bytes: 4e12, observed_at: '2026-10-05T10:00:00Z' };
const storageBody = (overrides = {}) => ({ count: null, counting: null, error: null, volume: storageVolume, retention_days: 7, ...overrides });
const storageCounting = () => ({ started_at: '2026-10-05T10:00:00Z', place: 'model_calls', current: 'blobs', places_done: 0, places_total: 12,
    bytes: 1000, files: 1, done: [] });
const measuredBody = () => storageBody({ count: {
    started_at: '2026-10-05T10:00:00Z', finished_at: '2026-10-05T10:00:01Z', duration_seconds: 1, io_priority: 'utility', basis: 'allocated',
    bytes: 1400000, logical_bytes: 1400000, files: 3, unreadable: 0, volume: storageVolume,
    places: [{ id: 'task_results', group: 'work', roots: ['/data/task_results'], present: true, same_volume: true, bytes: 1400000,
        logical_bytes: 1400000, files: 3, unreadable: 0, parts: [], rest: { count: 0, bytes: 0 } }],
} });
const deferred = () => {
    const handle = {};
    handle.promise = new Promise((resolve, reject) => Object.assign(handle, { resolve, reject }));
    return handle;
};
const storageSummary = (mount) => `${mount.querySelector('[data-storage-summary]').textContent} ${mount.querySelector('[data-storage-status]').textContent}`;

/** Timers by hand: the poll is a scheduled callback the test can see, fire or see cleared. */
function manualTimers(t) {
    const pending = new Map();
    let next = 1;
    const realClear = globalThis.clearTimeout;
    globalThis.setTimeout = (fn, ms) => { pending.set(next, { fn, ms }); return next++; };
    globalThis.clearTimeout = (id) => { pending.delete(id); };
    t.after(() => { globalThis.clearTimeout = realClear; });
    return {
        polls: () => [...pending.values()].filter((timer) => timer.ms === 1000).length,
        async fire() {
            const due = [...pending.values()];
            pending.clear();
            for (const timer of due) await timer.fn();
        },
    };
}

function openStorage(t) {
    const fixture = setup(t);
    const timers = manualTimers(t);
    // The retention row's own settings read is dashboard_settings.test.js's; these flows count Storage's reads.
    const fetchStorage = globalThis.fetch;
    globalThis.fetch = async (url, init) => (url === '/api/settings' ? response({ OUROBOROS_GC_RETENTION_DAYS: 7 }) : fetchStorage(url, init));
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'storage' };
    const show = (tab) => {
        state.dashboardActiveSubtab = tab;
        fixture.window.dispatchEvent({ type: 'ouro:dashboard-subtab-shown', detail: { tab } });
    };
    return { ...fixture, timers, state, show, start: () => initStorage({ state, mount: fixture.mount }) };
}

test('Storage opens with one passive read; only the button measures, then polls while visible', async (t) => {
    const { mount, routes, calls, timers, start } = openStorage(t);
    routes.set(storageUrl, response(storageBody()));
    start();
    await settle();
    assert.deepEqual(calls, [storageUrl]);
    assert.match(storageSummary(mount), /Not measured yet/);
    assert.match(storageSummary(mount), /This disk: .* free of/, 'the free space is read before any count');
    assert.equal(timers.polls(), 0, 'nothing runs, so nothing is polled');
    assert.equal(mount.querySelector('[data-storage-places]').textContent, '', 'no list before a finished count');

    routes.set(measureUrl, (_url, init) => {
        assert.equal(init.method, 'POST');
        return response(storageBody({ counting: storageCounting(), started: true }), 202);
    });
    await mount.querySelector('[data-storage-action="measure"]').fire('click');
    await settle();
    assert.deepEqual(calls, [storageUrl, measureUrl]);
    assert.equal(timers.polls(), 1);
    assert.equal(mount.querySelector('[data-storage-action="stop"]').hidden, false, 'Stop is offered while a count runs');
    routes.set(storageUrl, response(measuredBody()));
    await timers.fire();
    await settle();
    assert.deepEqual(calls, [storageUrl, measureUrl, storageUrl]);
    assert.match(storageSummary(mount), /Space used by Ouroboros\s*1\.4 MB/);
    assert.equal(timers.polls(), 0, 'a finished count is not polled');
    assert.equal(mount.querySelector('[data-storage-panel]').hidden, false);
    assert.equal(mount.querySelector('[data-storage-action="stop"]').hidden, true);
});

test('Storage holds one count busy from the click to the finished walk, and names the count it holds on later reads', async (t) => {
    const { mount, routes, calls, timers, start } = openStorage(t);
    routes.set(storageUrl, response(storageBody()));
    start();
    await settle();
    const button = mount.querySelector('[data-storage-action="measure"]');
    const posted = deferred();
    routes.set(measureUrl, () => posted.promise);
    const click = button.fire('click');
    await settle();
    // The one button stays focusable (aria-disabled, never disabled) and a second click sends nothing.
    assert.equal(button.textContent, 'Measuring…');
    assert.equal(button.getAttribute('aria-disabled'), 'true');
    assert.equal(button.getAttribute('aria-busy'), 'true');
    assert.equal(button.disabled, false);
    await button.fire('click');
    assert.deepEqual(calls, [storageUrl, measureUrl]);

    posted.resolve(response(storageBody({ counting: storageCounting(), started: true }), 202));
    await click;
    await settle();
    assert.equal(button.getAttribute('aria-disabled'), 'true', 'a running count keeps it busy');
    await button.fire('click');
    assert.deepEqual(calls, [storageUrl, measureUrl]);
    assert.equal(timers.polls(), 1);

    routes.set(storageUrl, response(measuredBody()));
    await timers.fire();
    await settle();
    assert.equal(button.textContent, 'Refresh sizes');
    assert.equal(button.getAttribute('aria-disabled'), 'false');
    assert.equal(button.hasAttribute('aria-busy'), false);

    // A recount: the held count is named, and an answer without `count` keeps it on screen.
    routes.set(measureUrl, response({ ...measuredBody(), counting: storageCounting(), started: true }, 202));
    await button.fire('click');
    await settle();
    assert.match(storageSummary(mount), /1\.4 MB[\s\S]*Measuring/);
    const held = `${storageUrl}?count=${encodeURIComponent('2026-10-05T10:00:01Z')}`;
    routes.set(held, response({ counting: null, error: null, volume: storageVolume, retention_days: 7 }));
    await timers.fire();
    await settle();
    assert.equal(calls.at(-1), held);
    assert.match(storageSummary(mount), /1\.4 MB/);
    assert.doesNotMatch(storageSummary(mount), /Measuring/);
});

test('Storage says when a first count cannot be read, keeps polling and does not measure twice', async (t) => {
    const { mount, routes, calls, timers, start } = openStorage(t);
    routes.set(storageUrl, response(storageBody()));
    start();
    await settle();
    const button = mount.querySelector('[data-storage-action="measure"]');
    routes.set(measureUrl, response(storageBody({ counting: storageCounting(), started: true }), 202));
    await button.fire('click');
    await settle();
    assert.match(storageSummary(mount), /Measuring Model call records · blobs/);

    routes.set(storageUrl, response({ error: 'synthetic storage read refusal' }, 503));
    await timers.fire();
    await settle();
    assert.match(storageSummary(mount), /Measuring Model call records/);
    assert.match(storageSummary(mount), /Storage status could not be read\. Showing the last answer\./);
    assert.equal(timers.polls(), 1, 'the passive read is retried');
    assert.equal(button.getAttribute('aria-disabled'), 'true');
    await button.fire('click');
    await settle();
    assert.deepEqual(calls, [storageUrl, measureUrl, storageUrl], 'no second count');

    routes.set(storageUrl, response(measuredBody()));
    await timers.fire();
    await settle();
    assert.match(storageSummary(mount), /1\.4 MB/);
    assert.doesNotMatch(storageSummary(mount), /could not be read/);
    assert.equal(timers.polls(), 0);
    assert.equal(button.getAttribute('aria-disabled'), 'false');
});

test('Storage Stop asks the server to kill the count and keeps the saved count', async (t) => {
    const { mount, routes, calls, start } = openStorage(t);
    routes.set(storageUrl, response({ ...measuredBody(), counting: storageCounting() }));
    start();
    await settle();
    const stop = mount.querySelector('[data-storage-action="stop"]');
    assert.equal(stop.hidden, false);
    routes.set(cancelUrl, (_url, init) => {
        assert.equal(init.method, 'POST');
        return response({ ...measuredBody(), error: { at: 'x', message: 'Stopped before it finished.', stopped: true } }, 202);
    });
    await stop.fire('click');
    await settle();
    assert.deepEqual(calls, [storageUrl, cancelUrl]);
    assert.match(storageSummary(mount), /1\.4 MB[\s\S]*Stopped before it finished\. Showing the count from/);
    assert.equal(stop.hidden, true);
    assert.equal(mount.querySelector('[data-storage-action="measure"]').textContent, 'Refresh sizes');
});

test('Storage drops a read answered after its tab was left, and does not poll for it', async (t) => {
    const { mount, routes, calls, timers, show, start } = openStorage(t);
    const late = deferred();
    let signal = null;
    routes.set(storageUrl, (_url, init) => { signal = init.signal; return late.promise; });
    start();
    show('logs');
    assert.equal(signal.aborted, true, 'leaving the tab aborts its read');
    late.resolve(response(storageBody({ counting: storageCounting() })));  // a server that answered anyway
    await settle();
    assert.match(storageSummary(mount), /Loading/);
    assert.equal(timers.polls(), 0);
    assert.deepEqual(calls, [storageUrl]);
});

for (const outcome of ['answers', 'fails']) {
    test(`Storage reads nothing while hidden when a pending measure ${outcome} after the tab was left`, async (t) => {
        const { mount, routes, calls, timers, show, start, toasts } = openStorage(t);
        routes.set(storageUrl, response(storageBody()));
        start();
        await settle();
        const posted = deferred();
        routes.set(measureUrl, () => posted.promise);
        const click = mount.querySelector('[data-storage-action="measure"]').fire('click');
        await settle();
        show('logs');
        if (outcome === 'answers') posted.resolve(response(storageBody({ counting: storageCounting(), started: true }), 202));
        else posted.resolve(response({ error: 'The count could not be started.' }, 500));
        await click;
        await settle();
        assert.deepEqual(calls, [storageUrl, measureUrl], 'no read while the tab is hidden');
        assert.equal(timers.polls(), 0);
        if (outcome === 'fails') assert.deepEqual(toasts(), ['The count could not be started.']);

        routes.set(storageUrl, response(measuredBody()));
        show('storage');
        await settle();
        assert.deepEqual(calls, [storageUrl, measureUrl, storageUrl], 'showing the tab again reads once');
        assert.match(storageSummary(mount), /1\.4 MB/);
    });
}

test('Storage stops polling while the page is hidden and resumes when it returns', async (t) => {
    const { routes, calls, timers, document, start } = openStorage(t);
    routes.set(storageUrl, response(storageBody({ counting: storageCounting() })));
    start();
    await settle();
    assert.equal(timers.polls(), 1);
    document.hidden = true;
    document.dispatchEvent({ type: 'visibilitychange' });
    assert.equal(timers.polls(), 0, 'a hidden page keeps no poll');
    document.hidden = false;
    document.dispatchEvent({ type: 'visibilitychange' });
    await settle();
    assert.deepEqual(calls, [storageUrl, storageUrl]);
    assert.equal(timers.polls(), 1);
});

test('Storage destroy aborts its read and ignores late answers, tab events and clicks', async (t) => {
    const { mount, routes, calls, timers, show, start } = openStorage(t);
    const late = deferred();
    let signal = null;
    routes.set(storageUrl, (_url, init) => { signal = init.signal; return late.promise; });
    const storage = start();
    storage.destroy();
    assert.equal(signal.aborted, true);
    late.resolve(response(measuredBody()));
    await settle();
    assert.match(storageSummary(mount), /Loading/);
    show('storage');
    await mount.querySelector('[data-storage-action="measure"]').fire('click');
    await settle();
    assert.deepEqual(calls, [storageUrl]);
    assert.equal(timers.polls(), 0);
});

test('Activity keeps a held Continue blocker readable without offering Pause or Resume (#1721)', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    routes.set(queueUrl, response({ queue: { running: [], pending: [{ id: 'pred-1-s1', task: {
        id: 'pred-1-s1', root_task_id: 'pred-1-s1', title: 'Continue Friday report',
        _budget_pause_hold: { reason: 'continuation_writer_unsettled', selected: false, dispatchable: false,
            detail: "the interrupted task's own work is not proven settled; this Continue waits",
            predecessor_task_id: 'pred-1', blockers: [{ kind: 'delegated_run', task_id: 'pred-1', run_id: '',
                invocation_id: 'unbound', state: 'stop_unknown', stop_outcome: 'pending_invocation_unbound',
                source: 'delegated_subagent' }, { kind: 'process_exit_unconfirmed',
                detail: 'launch of process 424242 unobserved' }, { kind: 'process_custody_unreadable' }] } } }] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, works: [projectedWork('pred-1-s1', 'waiting', {
        because: [{ code: 'earlier_work_unconfirmed', text: "Continue starts when the earlier attempt's work is confirmed finished" }],
        controls: [{ action: 'stop', target: 'pred-1-s1' }] })] }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const row = section(mount, 'queue').querySelector('.activity-row');
    assert.equal(row.querySelector('.activity-sub').textContent,
        'Waiting · Continue starts when the earlier attempt&#39;s work is confirmed finished · '
        + 'a delegated start has an unknown outcome (no run was recorded); process exit has not been confirmed; '
        + 'its custody record could not be read');
    assert.ok(row.classList.contains('activity-held'), 'its cause wraps instead of ending in an ellipsis');
    assert.doesNotMatch(row.textContent, /paused \(budget\)/);
    const control = row.querySelector('[data-act="task-control"]');
    assert.equal(control.getAttribute('data-resume'), null, 'the wait releases itself');
    assert.equal(control.getAttribute('data-budget-paused'), null, 'a writer wait is not a Pause');
    // An older queue reply cannot keep displaying a blocker after the work moved on.
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false,
        works: [projectedWork('pred-1-s1', 'queued')] }));
    await activity.refresh();
    assert.equal(section(mount, 'queue').querySelector('.activity-sub').textContent, 'Queued');
    activity.destroy();
});

test('Activity keeps the preview through a repaint, then waits for the effective switch and refreshes schedules', async (t) => {
    // The preview read can take seconds on a large install; a repaint meanwhile (the tab shown again) is no reason to
    // look idle, and the turn still asks and sends once (review r2).
    const { mount, routes, ws, calls } = setup(t);
    emptyActivity(routes);
    const frames = [];
    let polls = 0;
    ws.send = (frame) => {
        frames.push(frame);
        routes.set(backgroundUrl, () => {
            polls += 1;
            if (polls === 1) return response({ bg_consciousness_enabled: true });
            if (polls === 2) return response({ bg_consciousness_enabled: null, bg_consciousness_state: {
                enabled: null, saved_enabled: true, status: 'starting', position: 'Saved switch: On',
            } });
            return response({ bg_consciousness_enabled: true, bg_consciousness_state: {
                enabled: true, status: 'sleeping', position: 'Also on its own',
            } });
        });
    };
    let release = () => {};
    routes.set('/api/consciousness?switch=on', () => new Promise((resolve) => {
        release = () => resolve(response({ lines: ['Ouroboros will also wake between your messages.'], places: [] }));
    }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const toggle = () => section(mount, 'background').querySelector('[data-act="bg-toggle"]');
    assert.equal(toggle().textContent, 'Turn on');
    const clicking = mount.fire('click', { target: toggle() });
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.deepEqual([toggle().textContent, toggle().disabled], ['Reading…', true]);
    await activity.refresh();
    assert.deepEqual([toggle().textContent, toggle().disabled], ['Reading…', true], 'a repaint keeps the read said');
    const scheduleReadsBefore = calls.filter((url) => url === schedulesUrl).length;
    release();
    await clicking;
    assert.deepEqual(frames, [{ type: 'command', cmd: '/bg start', ui_control: { name: 'consciousness_toggle' } }]);
    assert.equal(polls, 3, 'polls only state and reuses the confirming read for repaint');
    assert.equal(toggle().textContent, 'Turn off');
    assert.equal(calls.filter((url) => url === schedulesUrl).length, scheduleReadsBefore + 1);
    activity.destroy();
});

test('an Activity row whose markup is the same keeps its nodes through a read, its Details as the owner left them; a changed neighbour alone is drawn again', async (t) => {
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const weekly = { id: 'weekly', display_name: 'Weekly', enabled: true, status: 'active', task: { text: 'Read the long report whole.' },
        trigger: { type: 'cron', expr: '0 9 * * 1' } };
    const daily = { ...weekly, id: 'daily', display_name: 'Daily' };
    routes.set(schedulesUrl, response({ tasks: [daily, weekly] }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const rows = () => section(mount, 'schedules').querySelectorAll('.activity-schedule');
    const [first, second] = rows();
    const [name, lines] = [first.querySelector('.activity-name'), first.querySelector('.activity-lines')];
    await activity.refresh();
    assert.deepEqual(rows().map((row, at) => row === [first, second][at]), [true, true], 'an equal answer keeps every row');
    second.querySelector('details').open = true;
    routes.set(schedulesUrl, response({ tasks: [{ ...daily, last_error: 'It could not start.' }, weekly] }));
    await activity.refresh();
    // A schedule is its row: the changed one keeps its name and actions, and only its lines are drawn again.
    assert.deepEqual([rows()[0] === first, rows()[1] === second, first.querySelector('.activity-name') === name,
        first.querySelector('.activity-lines') === lines], [true, true, true, false]);
    assert.match(rows()[0].textContent, /It could not start/);
    assert.equal(second.querySelector('details').hasAttribute('open'), true, 'opening Details is no change of the row');
    activity.destroy();
});

test('a refused Activity confirmation, Consciousness included, reads nothing more and gives the focus to the control a read drew meanwhile', async (t) => {
    const { mount, routes, ws, document, calls } = setup(t);
    emptyActivity(routes);
    const weekly = { id: 'weekly', display_name: 'Weekly', enabled: true, status: 'active', trigger: { type: 'cron', expr: '0 9 * * 1' } };
    const kept = { launch_id: 'kept', name: 'Local preview', state: 'running' };
    routes.set(schedulesUrl, response({ tasks: [weekly] }));
    routes.set(keptUrl, response({ services: [kept], complete: true }));
    routes.set('/api/consciousness?switch=on', response({ lines: ['It will also wake between your messages.'],
        places: [{ place_id: 'ops', label: 'Ops', state: 'active', people: 2 }] }));
    const frames = [];
    ws.send = (frame) => frames.push(frame);
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const changed = {
        // What the row offers changes too, so its actions are drawn again.
        'schedule-delete': () => routes.set(schedulesUrl, response({ tasks: [{ ...weekly, last_error: 'It could not start.', assignment_revision: 'r2' }] })),
        'kept-stop': () => routes.set(keptUrl, response({ services: [{ ...kept, address: 'http://localhost:6006/' }], complete: true })),
        'bg-toggle': () => routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, bg_consciousness_state: { position: 'off' },
            active_chat_activities: [], active_chat_activities_complete: true })),
    };
    for (const [act, change] of Object.entries(changed)) {
        const control = () => mount.querySelector(`[data-act="${act}"]`);
        const opener = control();
        const click = mount.fire('click', { target: opener });
        let dialog = null;
        for (let turn = 0; turn < 50 && !dialog; turn += 1) { await settle(); dialog = document.body.querySelector('[role="dialog"]'); }
        assert.ok(dialog, act);
        const beforeRefresh = control();
        change();
        await activity.refresh();  // the read that was out when the question was asked
        if (act === 'bg-toggle') {
            assert.equal(control(), beforeRefresh, 'the same switch position keeps its button');
        } else {
            assert.notEqual(control(), beforeRefresh, `${act}: the refreshed row has a new button`);
        }
        const before = calls.length;
        await dialog.parentElement.fire('click', { target: dialog.querySelector('[data-confirm-cancel]') });
        await click;
        assert.ok(document.activeElement === control(), act);
        assert.deepEqual([control().disabled, calls.length - before, frames.length], [false, 0, 0], act);
    }
    assert.equal(mount.querySelector('[data-act="bg-toggle"]').textContent, 'Turn on');
    // A one-off fires while its Delete is asked about and goes into the folded Finished group: Escape gives the focus to
    // its Delete there, the group opened, and asks nothing. Another one joining Finished keeps the first one's name.
    const once = { id: 'once', display_name: 'Once', enabled: true, status: 'active', trigger: { type: 'once', run_at: '2026-09-20T00:00:00Z' } };
    const fired = (s) => ({ ...s, enabled: false, status: 'consumed', consumed: true, retained: true, completed_at: '2026-09-21T00:00:00Z' });
    routes.set(schedulesUrl, response({ tasks: [weekly, once] }));
    await activity.refresh();
    const deleteOnce = () => mount.querySelector('[data-act="schedule-delete"][data-id="once"]');
    const asking = mount.fire('click', { target: deleteOnce() });
    let question = null;
    for (let turn = 0; turn < 50 && !question; turn += 1) { await settle(); question = document.body.querySelector('[role="dialog"]'); }
    routes.set(schedulesUrl, response({ tasks: [weekly, fired(once)] }));
    await activity.refresh();
    const finished = section(mount, 'schedules').querySelector('[data-activity-history]');
    assert.deepEqual([Boolean(finished.open), finished.contains(deleteOnce())], [false, true], 'it went into Finished, folded');
    const before = calls.length;
    await question.fire('keydown', { target: question.querySelector('[data-confirm-cancel]'), key: 'Escape', preventDefault() {}, stopPropagation() {} });
    await asking;
    assert.deepEqual([document.activeElement === deleteOnce(), finished.open, calls.length - before, frames.length], [true, true, 0, 0]);
    const name = finished.querySelector('.activity-name');
    routes.set(schedulesUrl, response({ tasks: [weekly, fired(once), fired({ ...once, id: 'twice', display_name: 'Twice' })] }));
    await activity.refresh();
    const grown = section(mount, 'schedules').querySelector('[data-activity-history]');
    assert.deepEqual([grown === finished, grown.querySelector('summary').textContent, grown.querySelector('.activity-name') === name],
        [true, 'Finished (2)', true], 'a neighbour joining Finished keeps the name a reader may have selected');
    activity.destroy();
});

test('Activity marks a queued work\'s word and reason, the name it stands behind included, as already said', async (t) => {
    // Astra's second read (forgotten_touchpoints): the reason is said in the owner's language by work_status.js;
    // left in the row's scanned text, the page overlay would report it, the holder's name included, as a new key for
    // the generator. The queue row marks what it already said (its word, reason, facts, type and time) as the live row
    // marks its own (data-i18n-skip): no name stays in the text the overlay reads.
    const { mount, routes, ws } = setup(t);
    emptyActivity(routes);
    const load = (payload) => {  // the dictionary alone: the stub DOM has no overlay walker
        const doc = globalThis.document;
        if (!doc) return applyPayload(payload);
        const { body } = doc;
        doc.body = null;
        try { return applyPayload(payload); } finally { doc.body = body; }
    };
    t.after(() => load({ language: '', english: true, entries: {} }));
    load({ language: 'fr', english: false, revision: 2, entries: {
        'behind “{name}”': { text: 'à la suite de “{name}”', provenance: 'generated' },
        [CODE_PREFIX + 'task.chip.queued']: { text: 'En file d’attente', provenance: 'generated', source: 'Queued' } } });
    const behind = { task_id: 't9', lane: 'project', name: 'Add Ollama support' };
    routes.set(queueUrl, response({ queue: { running: [], pending: [
        { id: 'q1', type: 'task', task: { id: 'q1', root_task_id: 'q1', suggested_name: 'Release notes' } }] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [], active_chat_activities_complete: true,
        works: [{ ...projectedWork('q1', 'queued', { because: [{ code: 'queued', text: 'behind “\u2068Add Ollama support\u2069”', behind }] }),
            name: 'Release notes' }] }));
    await initActivity({ mount, ws }).refresh();
    const sub = rowOf(mount, 'q1').querySelector('.activity-sub');
    assert.deepEqual(sub.querySelectorAll('[data-i18n-skip]').map((node) => node.textContent),
        ['En file d’attente · à la suite de “\u2068Add Ollama support\u2069”']);
    assert.equal(sub._text, '', 'nothing of it is left in the text the overlay reads');
});

test('Activity says its queue again in a dictionary that arrives, from the reads it drew, folds and focus kept', async (t) => {
    // Astra's third read (forgotten_touchpoints, regression_surface): the queue's words are said here, never by the page
    // overlay, so a dictionary that arrives after the read says them again from the accepted queue and state with no
    // GET; a held Continue's blocker reads its own entry with its run put back locally; the listener leaves with the tab.
    const { mount, routes, ws, window, calls } = setup(t);
    emptyActivity(routes);
    const load = (payload) => {  // the dictionary alone: the stub DOM has no overlay walker
        const doc = globalThis.document;
        if (!doc) return applyPayload(payload);
        const { body } = doc;
        doc.body = null;
        try { return applyPayload(payload); } finally { doc.body = body; }
    };
    t.after(() => load({ language: '', english: true, entries: {} }));
    const behind = { task_id: 't9', lane: 'project', name: 'Atlas Nine' };
    routes.set(queueUrl, response({ queue: { running: [], pending: [
        { id: 'q1', type: 'task', task: { id: 'q1', root_task_id: 'q1', suggested_name: 'Release notes',
            description: 'Draft the release notes for the next version' } },
        { id: 'pred-1-s1', task: { id: 'pred-1-s1', root_task_id: 'pred-1-s1', title: 'Continue Friday report',
            _budget_pause_hold: { reason: 'continuation_writer_unsettled', selected: false, blockers: [
                { kind: 'delegated_run', task_id: 'pred-1', run_id: 'run-7', state: 'running' },
                { kind: 'delegated_run', task_id: 'pred-1', run_id: '', invocation_id: 'unbound', state: 'stop_unknown',
                    stop_outcome: 'pending_invocation_unbound' }] } } }] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [], active_chat_activities_complete: true,
        works: [{ ...projectedWork('q1', 'queued', { because: [{ code: 'queued', text: 'behind “\u2068Atlas Nine\u2069”', behind }] }),
            name: 'Release notes' },
        projectedWork('pred-1-s1', 'waiting', { because: [{ code: 'earlier_work_unconfirmed',
            text: "Continue starts when the earlier attempt's work is confirmed finished" }],
            controls: [{ action: 'stop', target: 'pred-1-s1' }] })] }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const sub = (id) => rowOf(mount, id).querySelector('.activity-sub').textContent;
    assert.equal(sub('q1'), 'Queued · behind “\u2068Atlas Nine\u2069”');
    rowOf(mount, 'q1').querySelector('[data-open-key="order:q1"]').open = true;
    rowOf(mount, 'q1').querySelector('[data-act="task-control"]').focus();
    const reads = calls.length;
    load({ language: 'fr', english: false, revision: 3, entries: {
        [CODE_PREFIX + 'task.chip.queued']: { text: 'En file d’attente', provenance: 'generated', source: 'Queued' },
        'behind “{name}”': { text: 'à la suite de “{name}”', provenance: 'generated' },
        'delegated run {id} is running': { text: 'exécution déléguée {id} en cours', provenance: 'generated' },
        'a delegated start has an unknown outcome (no run was recorded)': { text: 'un démarrage délégué à issue inconnue', provenance: 'generated' } } });
    window.dispatchEvent({ type: 'ouro:language-changed' });
    assert.equal(calls.length, reads, 'a dictionary that arrives reads nothing');
    assert.equal(sub('q1'), 'En file d’attente · à la suite de “\u2068Atlas Nine\u2069”');
    assert.match(sub('pred-1-s1'), / · exécution déléguée run-7 en cours; un démarrage délégué à issue inconnue$/);
    assert.equal(rowOf(mount, 'q1').querySelector('[data-open-key="order:q1"]').hasAttribute('open'), true, 'the fold stays open');
    assert.deepEqual([globalThis.document.activeElement.dataset.act, globalThis.document.activeElement.dataset.id], ['task-control', 'q1']);
    activity.destroy();
    assert.equal(window.events.get('ouro:language-changed')?.length, 0, 'the listener leaves with the tab');
});

// The dictionary alone, as the shell's own language event follows it (the stub DOM has no overlay walker).
const loadDictionary = (payload) => {
    const doc = globalThis.document;
    if (!doc) return applyPayload(payload);
    const { body } = doc;
    doc.body = null;
    try { return applyPayload(payload); } finally { doc.body = body; }
};

test('Activity keeps a stale switch disabled in a new language and restores the same position on a fresh read', async (t) => {
    let activity;
    t.after(() => activity?.destroy());  // Before the fixture restores window.
    const { mount, routes, ws, window, calls } = setup(t);
    emptyActivity(routes);
    t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
    const fresh = routes.get(backgroundUrl);
    activity = initActivity({ mount, ws });
    const toggle = () => section(mount, 'background').querySelector('[data-act="bg-toggle"]');
    const shown = () => [toggle().textContent, toggle().disabled, toggle().dataset.enabled];
    await activity.refresh();
    assert.deepEqual(shown(), ['Turn on', false, '0']);

    routes.set(backgroundUrl, response({ error: 'offline' }, 503));
    await activity.refresh();
    assert.match(message(section(mount, 'background')), /Previously loaded.*unknown/);
    assert.deepEqual(shown(), ['Turn on', true, '0']);
    const reads = calls.length, frames = [];
    ws.send = (frame) => frames.push(frame);
    loadDictionary({ language: 'fr', english: false, revision: 23, entries: {
        [CODE_PREFIX + 'consciousness.switch.on']: { text: 'Activer', provenance: 'generated', source: 'Turn on' },
    } });
    window.dispatchEvent({ type: 'ouro:language-changed' });
    assert.deepEqual(shown(), ['Activer', true, '0']);
    await mount.fire('click', { target: toggle() });
    assert.equal(calls.length, reads, 'a dictionary and a disabled press read nothing');
    assert.deepEqual(frames, []);

    routes.set(backgroundUrl, fresh);
    await activity.refresh();
    assert.equal(message(section(mount, 'background')), '');
    assert.deepEqual(shown(), ['Activer', false, '0']);
});

test('a dictionary that arrives mid-read says the queue Activity last drew with its own state, never a newer half, and leaves the doors as accepted', async (t) => {
    const { mount, routes, ws, window, calls } = setup(t);
    emptyActivity(routes);
    t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
    const token = 'a'.repeat(64);
    const release = { id: 'q1', type: 'task', task: { id: 'q1', root_task_id: 'q1', suggested_name: 'Release notes' } };
    const notes = { id: 'q2', type: 'task', task: { id: 'q2', root_task_id: 'q2', suggested_name: 'Meeting notes' } };
    const state = (works) => response({ bg_consciousness_enabled: false, active_chat_activities: [],
        active_chat_activities_complete: true, works });
    const queued = (id, name) => ({ ...projectedWork(id, 'queued'), name });
    const closable = { ...projectedWork('q1', 'paused', { controls: [{ action: 'stop', target: 'q1' },
        { action: 'close', target: 'q1', close_expired: token }] }), name: 'Release notes' };
    routes.set(queueUrl, response({ queue: { running: [], pending: [release] } }));
    routes.set(backgroundUrl, state([queued('q1', 'Release notes')]));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const queue = section(mount, 'queue');
    const names = () => queue.querySelectorAll('.activity-name').map((node) => node.textContent);
    const french = { language: 'fr', english: false, revision: 4, entries: {
        [CODE_PREFIX + 'task.chip.queued']: { text: 'En file d’attente', provenance: 'generated', source: 'Queued' } } };

    // The next queue is in, its state is not: the dictionary says the pair that was drawn, not the new rows beside the old state.
    const stateOut = deferred();
    routes.set(queueUrl, response({ queue: { running: [], pending: [release, notes] } }));
    routes.set(backgroundUrl, () => stateOut.promise);
    const reading = activity.refresh();
    await settle();
    const before = calls.length;
    loadDictionary(french);
    window.dispatchEvent({ type: 'ouro:language-changed' });
    assert.equal(calls.length, before, 'a dictionary reads nothing');
    assert.deepEqual(names(), ['Release notes'], 'the rows it drew, not the newer queue');
    assert.equal(rowOf(mount, 'q1').querySelector('.activity-sub').textContent, 'En file d’attente');
    assert.equal(queue.getAttribute('aria-busy'), 'true', 'the read still out is still said');
    stateOut.resolve(state([closable, queued('q2', 'Meeting notes')]));
    await reading;
    assert.deepEqual(names(), ['Meeting notes', 'Release notes']);
    assert.equal(rowOf(mount, 'q1').querySelector('[data-act="close-expired"]').dataset.closeExpired, token);

    // Now the state is in and the queue is not: the drawn pair is said again (its Close too), but the door reads the
    // state accepted since, which offers no Close, so a press sends nothing.
    const queueOut = deferred();
    routes.set(queueUrl, () => queueOut.promise);
    routes.set(backgroundUrl, state([queued('q1', 'Release notes'), queued('q2', 'Meeting notes')]));
    const again = activity.refresh();
    await settle();
    const quiet = calls.length;
    loadDictionary({ language: '', english: true, entries: {} });
    window.dispatchEvent({ type: 'ouro:language-changed' });
    assert.equal(calls.length, quiet, 'a dictionary reads nothing');
    assert.deepEqual(names(), ['Meeting notes', 'Release notes'], 'the rows it drew');
    assert.match(rowOf(mount, 'q1').querySelector('.activity-sub').textContent, /^Paused/, 'in the words of the pair it drew');
    const close = rowOf(mount, 'q1').querySelector('[data-act="close-expired"]');
    assert.equal(close.dataset.closeExpired, token, 'the drawn pair keeps its own Close');
    await mount.fire('click', { target: close });
    assert.equal(calls.length, quiet, 'the door asks the accepted state, which offers no Close');
    queueOut.resolve(response({ queue: { running: [], pending: [release, notes] } }));
    await again;
    assert.ok(rowOf(mount, 'q1').querySelector('[data-act="close-expired"]') === null);
    assert.equal(rowOf(mount, 'q1').querySelector('.activity-sub').textContent, 'Queued');
    activity.destroy();
});

test('a dictionary that arrives keeps the focus on the summary it was on, opens no fold, gives no focus where there was none and leaves a failed read failed', async (t) => {
    const { mount, routes, ws, window, document } = setup(t);
    emptyActivity(routes);
    t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
    const order = (id, name, description) => ({ id, type: 'task', task: { id, root_task_id: id, suggested_name: name, description } });
    routes.set(queueUrl, response({ queue: { running: [], pending: [order('q1', 'Release notes', 'Draft the release notes for the next version'),
        order('q2', 'Meeting notes', 'Sort the notes from Monday by topic')] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [], active_chat_activities_complete: true,
        works: [{ ...projectedWork('q1', 'queued'), name: 'Release notes' }, { ...projectedWork('q2', 'queued'), name: 'Meeting notes' }] }));
    routes.set(schedulesUrl, response({ tasks: [{ id: 'weekly', display_name: 'Weekly', enabled: true, status: 'active',
        trigger: { type: 'cron', expr: '0 9 * * 1' } }] }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    routes.set(schedulesUrl, response({}, 503));
    await activity.refresh();
    const failed = message(section(mount, 'schedules'));
    assert.match(failed, /Previously loaded/);
    const fold = (id) => rowOf(mount, id).querySelector('details[data-open-key]');
    const say = (language, queued) => {
        loadDictionary(queued ? { language, english: false, revision: 5, entries: {
            [CODE_PREFIX + 'task.chip.queued']: { text: queued, provenance: 'generated', source: 'Queued' },
            'Release notes': { text: 'Notes de version', provenance: 'generated' } } } : { language: '', english: true, entries: {} });
        window.dispatchEvent({ type: 'ouro:language-changed' });
    };

    say('fr', 'En file d’attente');
    assert.ok(document.activeElement === null, 'no focus is given where there was none');
    assert.equal(message(section(mount, 'schedules')), failed, 'a dictionary does not call a failed read fresh');
    assert.match(section(mount, 'schedules').textContent, /Weekly/, 'the rows it last drew stay');
    assert.equal(rowOf(mount, 'q1').querySelector('.activity-name').textContent, 'Release notes', 'a name stays as written');
    assert.equal(fold('q1').querySelector('.activity-order').textContent, 'Draft the release notes for the next version');

    // On a closed fold's summary: its row says its caption again, the focus stays on its summary, and the fold stays closed.
    const summary = fold('q1').querySelector('summary');
    summary.focus();
    say('de', 'Eingereiht');
    assert.ok(fold('q1').querySelector('summary') === summary, 'only the words that changed were drawn again');
    assert.ok(document.activeElement === fold('q1').querySelector('summary'));
    assert.equal(fold('q1').hasAttribute('open'), false, 'the focus opens no fold');

    // On an open fold's summary, with a neighbour's fold beside it: that same summary, still open.
    fold('q1').open = true;
    fold('q1').querySelector('summary').focus();
    say('', '');
    assert.ok(document.activeElement === fold('q1').querySelector('summary'));
    assert.notEqual(document.activeElement, fold('q2').querySelector('summary'));
    assert.deepEqual([fold('q1').hasAttribute('open'), fold('q2').hasAttribute('open')], [true, false]);
    assert.equal(rowOf(mount, 'q1').querySelector('.activity-sub').textContent, 'Queued');
    assert.equal(window.events.get('ouro:language-changed')?.length, 1, 'one listener');
    activity.destroy();
    assert.equal(window.events.get('ouro:language-changed')?.length, 0, 'and it leaves with the tab');
});

// The reader's selection as the engine reports it (kept_rows.test.js): where it starts and where it ends.
const selectFrom = (document, start, end = start) => {
    document.getSelection = () => ({ rangeCount: 1, isCollapsed: false, getRangeAt: () => ({ startContainer: start, endContainer: end }) });
};
// The nodes of `nodes` taken out of the document, as they go.
const watchTaken = (nodes) => {
    const taken = [];
    for (const node of nodes) {
        const remove = node.remove.bind(node);
        node.remove = () => { taken.push(node); remove(); };
    }
    return taken;
};

test('a dictionary that arrives says a work\'s caption again and keeps the name and open Details the reader selected, the fold and the focus too', async (t) => {
    const { mount, routes, ws, window, document, calls } = setup(t);
    emptyActivity(routes);
    t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
    const order = 'Compare the two dated notebook summaries, then return the useful difference.';
    const token = 'c'.repeat(64);
    routes.set(queueUrl, response({ queue: { running: [], pending: [
        { id: 'w1', type: 'task', task: { id: 'w1', root_task_id: 'w1', suggested_name: 'Ledger audit', description: order } },
        { id: 'w2', type: 'task', task: { id: 'w2', root_task_id: 'w2', suggested_name: 'Archive sweep' } }] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [], active_chat_activities_complete: true,
        works: [{ ...projectedWork('w1', 'queued'), name: 'Ledger audit' }, { ...projectedWork('w2', 'paused', {
            controls: [{ action: 'stop', target: 'w2' }, { action: 'close', target: 'w2', close_expired: token }] }), name: 'Archive sweep' }] }));
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const row = rowOf(mount, 'w1');
    const name = row.querySelector('.activity-name');
    const fold = row.querySelector('details[data-open-key="order:w1"]');
    const [summary, words] = [fold.querySelector('summary'), fold.querySelector('.activity-order')];
    fold.open = true;
    summary.focus();
    selectFrom(document, name, words);  // from the work's name into its order
    const taken = watchTaken([row, name, fold, summary, words]);
    const reads = calls.length;
    loadDictionary({ language: 'fr', english: false, revision: 7, entries: {
        [CODE_PREFIX + 'task.chip.queued']: { text: 'En file d’attente', provenance: 'generated', source: 'Queued' } } });
    window.dispatchEvent({ type: 'ouro:language-changed' });
    assert.equal(rowOf(mount, 'w1').querySelector('.activity-sub').textContent, 'En file d’attente', 'its caption is said again');
    assert.deepEqual([rowOf(mount, 'w1') === row, row.querySelector('.activity-name') === name, row.querySelector('.activity-order') === words],
        [true, true, true], 'the same row, name and order');
    assert.deepEqual([name.textContent, words.textContent], ['Ledger audit', order]);
    assert.deepEqual(taken, [], 'nothing the selection is in left the document');
    assert.deepEqual([fold.hasAttribute('open'), document.activeElement === summary], [true, true], 'the fold stays open, the focus on its summary');

    // A work past its deadline, in its group: its Close is said again beside its name, which stays and which it still names.
    const late = rowOf(mount, 'w2');
    const lateName = late.querySelector('.activity-name');
    selectFrom(document, lateName);
    const lateTaken = watchTaken([late, lateName]);
    loadDictionary({ language: 'fr', english: false, revision: 8, entries: {
        [CODE_PREFIX + 'task.control.close_expired']: { text: 'Fermer', provenance: 'generated', source: 'Close' } } });
    window.dispatchEvent({ type: 'ouro:language-changed' });
    const close = rowOf(mount, 'w2').querySelector('[data-act="close-expired"]');
    assert.deepEqual([close.textContent, close.dataset.closeExpired, close.getAttribute('aria-describedby')], ['Fermer', token, lateName.id]);
    assert.deepEqual([rowOf(mount, 'w2') === late, late.querySelector('.activity-name') === lateName, lateTaken.length], [true, true, 0]);
    assert.equal(calls.length, reads, 'a dictionary reads nothing');
    activity.destroy();
});

test('an open Paused or Expired group that gains or loses a neighbour keeps the reader\'s name, open Details and focus in the work they are on', async (t) => {
    const { mount, routes, ws, window, document } = setup(t);
    emptyActivity(routes);
    t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
    const activity = initActivity({ mount, ws });
    const order = 'Compare the two dated notebook summaries, then return the useful difference.';
    for (const [group, extra] of [['paused', () => ({})], ['expired', (id) => ({ controls: [{ action: 'stop', target: id },
        { action: 'close', target: id, close_expired: `${id}`.padEnd(64, 'c') }] })]]) {
        const read = async (...ids) => {
            routes.set(queueUrl, response({ queue: { running: [], pending: ids.map((id) => ({ id, type: 'task', task: {
                id, root_task_id: id, suggested_name: `Ledger ${id}`, description: `${order} (${id})` } })) } }));
            routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [], active_chat_activities_complete: true,
                works: ids.map((id) => ({ ...projectedWork(id, 'paused', extra(id)), name: `Ledger ${id}` })) }));
            await activity.refresh();
        };
        const groupOf = () => mount.querySelector(`details[data-open-key="${group}"]`);
        const ids = () => groupOf().querySelectorAll('.activity-row').map((each) => each.dataset.rowKey);
        await read('b2');
        const row = rowOf(mount, 'b2');
        const [name, fold] = [row.querySelector('.activity-name'), row.querySelector('details[data-open-key="order:b2"]')];
        const [summary, words, groupNode] = [fold.querySelector('summary'), fold.querySelector('.activity-order'), groupOf()];
        fold.open = true;
        summary.focus();
        selectFrom(document, name, words);
        const taken = watchTaken([row, name, fold, summary, words]);
        const kept = () => [rowOf(mount, 'b2') === row, row.querySelector('.activity-name') === name,
            row.querySelector('details[data-open-key="order:b2"]') === fold, fold.querySelector('summary') === summary,
            fold.querySelector('.activity-order') === words, fold.hasAttribute('open'), document.activeElement === summary, groupOf() === groupNode];
        const place = [true, true, true, true, true, true, true, true];
        const steps = [['a neighbour arrives before it', ['a1', 'b2']], ['and one after it', ['a1', 'b2', 'c3']],
            ['the first leaves', ['b2', 'c3']], ['it is alone again', ['b2']]];
        for (const [step, now] of steps) {
            await read(...now);
            assert.deepEqual(ids(), now, `${group}: ${step}`);
            assert.match(groupOf().querySelector('summary').textContent, new RegExp(`\\(${now.length}\\)$`), `${group}: its count`);
            assert.deepEqual(kept(), place, `${group}: ${step}, the reader stays where they were`);
            assert.deepEqual([name.textContent, words.textContent, taken.length], [`Ledger b2`, `${order} (b2)`, 0], `${group}: ${step}`);
        }
        // Its caption said in another language while a neighbour stands beside it: the same place.
        await read('b2', 'c3');
        loadDictionary({ language: 'fr', english: false, revision: 11, entries: {
            [CODE_PREFIX + 'task.chip.paused']: { text: 'En pause', provenance: 'generated', source: 'Paused' } } });
        window.dispatchEvent({ type: 'ouro:language-changed' });
        assert.match(rowOf(mount, 'b2').querySelector('.activity-sub').textContent, /En pause/, `${group}: said again`);
        assert.deepEqual([kept(), taken.length], [place, 0], `${group}: the dictionary keeps the reader's place`);
        // A neighbour's own name and order are its own: none of the reader's nodes went to it.
        const other = rowOf(mount, 'c3');
        assert.deepEqual([other.querySelector('.activity-name') === name, other.querySelector('.activity-name').textContent], [false, 'Ledger c3']);
        loadDictionary({ language: '', english: true, entries: {} });
        window.dispatchEvent({ type: 'ouro:language-changed' });
        await read();
    }
    activity.destroy();
});

test('a renamed or vanished work gives its name to no other row, even one with the same letters', async (t) => {
    const { mount, routes, ws, document } = setup(t);
    emptyActivity(routes);
    const activity = initActivity({ mount, ws });
    const read = async (...rows) => {
        routes.set(queueUrl, response({ queue: { running: [], pending: rows.map(([id, name]) => (
            { id, type: 'task', task: { id, root_task_id: id, suggested_name: name } })) } }));
        routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [], active_chat_activities_complete: true,
            works: rows.map(([id, name, state = 'queued']) => ({ ...projectedWork(id, state), name })) }));
        await activity.refresh();
    };
    const nameOf = (id) => rowOf(mount, id).querySelector('.activity-name');
    await read(['w1', 'Ledger audit'], ['w2', 'Garden plan']);
    const [first, firstName, secondName] = [rowOf(mount, 'w1'), nameOf('w1'), nameOf('w2')];
    selectFrom(document, firstName);
    await read(['w1', 'Garden plan'], ['w2', 'Garden plan']);
    assert.deepEqual([rowOf(mount, 'w1') === first, nameOf('w1') === firstName, firstName.parentElement], [true, false, null],
        'a renamed work keeps its row; its old name leaves');
    assert.equal(nameOf('w2'), secondName, 'the neighbour that already said those letters keeps its own');

    const second = rowOf(mount, 'w2');
    selectFrom(document, secondName);
    await read(['w1', 'Garden plan'], ['w3', 'Garden plan']);
    assert.deepEqual([second.parentElement, secondName.parentElement === second, rowOf(mount, 'w3') === second], [null, true, false],
        'a vanished work leaves with its row; the newcomer with its letters takes a new one');

    // In a group: a vanished work's row leaves with it, and the newcomer in its place takes a new one.
    await read(['p1', 'Ledger audit', 'paused']);
    const [held, heldName] = [rowOf(mount, 'p1'), nameOf('p1')];
    selectFrom(document, heldName);
    await read(['p2', 'Ledger audit', 'paused']);
    assert.deepEqual([held.parentElement, nameOf('p2') === heldName, nameOf('p2').textContent], [null, false, 'Ledger audit']);
    activity.destroy();
});

test('a Project hold says its closed sentence by its code and its detail as written, never in a key or in the text the overlay reads', async (t) => {
    const { mount, routes, ws, window } = setup(t);
    emptyActivity(routes);
    t.after(() => loadDictionary({ language: '', english: true, entries: {} }));
    const detail = 'Ledger room note 7: the morning list could not be read yet';  // the host's own words: any words
    const hold = { label: 'Waiting for Project verification', detail, reason: 'project_routing_fence_lookup_failed' };
    routes.set(queueUrl, response({ queue: { running: [], pending: [
        { id: 'h1', type: 'task', task: { id: 'h1', root_task_id: 'h1', suggested_name: 'Held work', project_admission_hold: hold } }] } }));
    routes.set(backgroundUrl, response({ bg_consciousness_enabled: false, active_chat_activities: [], active_chat_activities_complete: true,
        works: [{ ...projectedWork('h1'), name: 'Held work' }] }));
    loadDictionary({ language: 'fr', english: false, revision: 9, entries: {} });  // cold: what it lacks is asked for
    const activity = initActivity({ mount, ws });
    await activity.refresh();
    const sub = () => rowOf(mount, 'h1').querySelector('.activity-sub');
    const said = () => sub().querySelectorAll('[data-i18n-skip]').map((node) => node.textContent).at(-1);
    assert.equal(said(), ` · ${hold.label}: ${detail}`);
    assert.equal(sub()._text, '', 'nothing of it is in the text the overlay reads');
    assert.ok(pendingMisses().includes(CODE_PREFIX + 'work.because.project_admission'), 'its sentence is asked for by its code');
    assert.deepEqual(pendingMisses().filter((key) => key.includes('Ledger room')), [], 'its detail is no key');
    loadDictionary({ language: 'fr', english: false, revision: 10, entries: {
        [CODE_PREFIX + 'work.because.project_admission']: { text: 'En attente de la vérification du projet', provenance: 'generated', source: hold.label },
        [detail]: { text: 'Not these words', provenance: 'generated' } } });
    window.dispatchEvent({ type: 'ouro:language-changed' });
    assert.equal(said(), ` · En attente de la vérification du projet: ${detail}`);
    activity.destroy();
});
