import assert from 'node:assert/strict';
import test from 'node:test';
import { initActivity } from '../modules/activity.js';
import { initCosts } from '../modules/costs.js';
import { setup } from './dashboard_dom_fixture.js';

const response = (data) => ({ ok: true, status: 200, json: async () => data });

// The fixture has no native Range. A retained row must also stay attached, not be moved out and back.
function countRemovals(row) {
    const remove = row.remove.bind(row);
    let count = 0;
    row.remove = () => { count += 1; remove(); };
    return () => count;
}

test('Activity retains a surviving queue row’s painted chip when a preceding task leaves', async (t) => {
    let activity;
    t.after(() => activity?.destroy());
    const { mount, routes, ws, document } = setup(t);
    activity = initActivity({ mount, ws });
    routes.set('/api/schedules', response({ tasks: [] }));
    routes.set('/api/services/kept', response({ services: [], complete: true }));
    async function draw(ids, failed = false) {
        routes.set('/api/tasks?queue_only=1', response({ queue: {
            running: ids.map((id) => ({ id, type: 'task', runtime_sec: 9, task: { id, root_task_id: id, suggested_name: id } })),
            pending: [],
        } }));
        const status = failed ? 'failed' : 'completed';
        routes.set('/api/state', response({ works: [], works_complete: true, active_chat_activities_complete: true,
            active_chat_activities: ids.map((id) => ({ activity_id: id, kind: 'managed_task', phase: 'finalizing',
                status, root_phase_checkpoint: { post_task_synthesis: 'running' }, outcome_axes: {
                    schema_version: 1, lifecycle: { status }, execution: { status: failed ? 'failed' : 'ok' },
                    artifacts: { status: 'not_applicable' }, objective: { status: 'not_evaluated', source: 'none' },
                    review: { status: 'skipped', trigger: 'not_evaluated' },
                } })),
        }));
        await activity.refresh();
    }

    const row = () => mount.querySelector('[data-row-key="survivor"]');
    const chip = () => row().querySelector('[data-activity-phase]');
    await draw(['neighbour', 'survivor']);
    const keptRow = row(), keptChip = chip(), words = keptChip.lastChild;
    const rowRemovals = countRemovals(keptRow);
    assert.equal(words.data, 'Done');
    const control = keptRow.querySelector('[data-act="task-control"]');
    assert.equal(control.dataset.id, 'survivor');
    control.focus();

    await draw(['survivor']);
    assert.ok(mount.querySelector('[data-row-key="neighbour"]') === null);
    assert.ok(row() === keptRow && chip() === keptChip && chip().lastChild === words, 'chip and words are still mounted in the same row');
    assert.equal(rowRemovals(), 0);
    assert.equal(words.data, 'Done');
    assert.ok(row().querySelector('[data-act="task-control"]') === control);
    assert.ok(document.activeElement === control);

    await draw(['survivor'], true);
    assert.equal(chip(), keptChip);
    assert.equal(chip().lastChild, words);
    assert.equal(words.data, 'Stopped');
    assert.match(chip().getAttribute('aria-label'), /Stopped/);
});

test('Costs retains a route’s row, text and control across another route’s edit and Clear', async (t) => {
    let costs;
    t.after(() => costs?.destroy());
    const { mount, routes, ws, document } = setup(t);
    costs = initCosts({ mount, state: { activePage: 'dashboard' }, ws });
    const kept = { route: 'openrouter::demo/Z:floor', by: 'owner_words', why: 'Owner instruction',
        options: { only: ['First/Exact', 'Second-Provider'] } };
    const neighbour = { route: 'openrouter::demo/A:floor', by: 'agent', options: { only: ['Old'] } };
    const card = mount.querySelector('#costs-route-prefs');
    const list = card.querySelector('[data-costs-route-prefs]');
    const row = (route) => list.children.find((node) => node.dataset.prefRoute === route);
    const summary = (node) => node.querySelector('.costs-pref-summary');
    const clear = (node) => node.querySelector('[data-clear-route]');
    async function draw(route_preferences) {
        routes.set('/api/cost-breakdown', response({ route_preferences, total_calls: 0,
            accounting: { available: true, settled_usd: 0, confirmed_usd: 0, estimated_usd: 0, reserved_usd: 0,
                unresolved_upper_bound_usd: 0, unknown_unmetered: 0 } }));
        ws.emit('ui_preferences_changed', { keys: ['route_preferences'] });
        await new Promise((resolve) => setImmediate(resolve));
    }

    await draw([neighbour, kept]);
    const exactRoute = row(kept.route), exactSummary = summary(exactRoute), exactClear = clear(exactRoute);
    const rowRemovals = countRemovals(exactRoute);
    assert.equal(exactSummary.textContent, 'only: First/Exact, Second-Provider');
    assert.match(exactRoute.querySelector('.costs-pref-meta').textContent, /From your instruction/);
    exactClear.focus();
    const assertSurvivor = () => {
        assert.ok(row(kept.route) === exactRoute && summary(exactRoute) === exactSummary && clear(exactRoute) === exactClear,
            'unchanged route, its words and Clear stay mounted');
        assert.equal(rowRemovals(), 0);
        assert.ok(document.activeElement === exactClear);
        assert.equal(exactClear.dataset.clearRoute, kept.route);
    };

    await draw([{ ...neighbour, options: { only: ['New'] } }, kept]);
    assert.equal(summary(row(neighbour.route)).textContent, 'only: New');
    assertSurvivor();

    let cleared = false;
    routes.set(`/api/route-preferences?route=${encodeURIComponent(neighbour.route)}`, (_url, init) => {
        assert.equal(init.method, 'DELETE');
        cleared = true;
        return response({ route_preferences: [kept] });
    });
    await card.fire('click', { target: clear(row(neighbour.route)) });
    assert.equal(cleared, true);
    assert.equal(row(neighbour.route), undefined);
    assertSurvivor();
    assert.equal(exactSummary.textContent, 'only: First/Exact, Second-Provider');
});

test('Costs says why saved preferences were not read and asks before it starts them anew', async (t) => {
    let costs;
    t.after(() => costs?.destroy());
    const { mount, routes, ws } = setup(t);
    costs = initCosts({ mount, state: { activePage: 'dashboard' }, ws });
    const card = mount.querySelector('#costs-route-prefs');
    const list = card.querySelector('[data-costs-route-prefs]');
    routes.set('/api/cost-breakdown', response({ route_preferences: [], route_preferences_error: 'Nothing is sent. Repair the file.',
        total_calls: 0, accounting: { available: true, settled_usd: 0, confirmed_usd: 0, estimated_usd: 0, reserved_usd: 0,
            unresolved_upper_bound_usd: 0, unknown_unmetered: 0 } }));
    ws.emit('ui_preferences_changed', { keys: ['route_preferences'] });
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(card.hidden, false);
    assert.equal(list.children[0].querySelector('.costs-pref-summary').textContent, 'Nothing is sent. Repair the file.');
    const clear = list.children[0].querySelector('[data-clear-route]');
    assert.equal(clear.textContent, 'Clear all');
    let asked = '';
    routes.set('/api/route-preferences?route=*', (url) => { asked = url; return response({ route_preferences: [] }); });
    for (const answer of ['[data-confirm-cancel]', '[data-confirm-ok]']) {
        const pending = card.fire('click', { target: clear });
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(asked, '', 'one press deletes nothing');
        const button = document.body.querySelector(answer);
        const dialog = button.closest('[role="dialog"]');
        assert.match(dialog.textContent, /messages through OpenRouter may go to any provider/);
        await dialog.parentElement.fire('click', { target: button });
        await pending;
    }
    assert.equal(asked, '/api/route-preferences?route=*');
    assert.equal(card.hidden, true);
});
