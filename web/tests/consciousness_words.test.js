import assert from 'node:assert/strict';
import test from 'node:test';
import { normalizeConsciousness } from '../modules/consciousness_api.js';
import { authorWord, consciousnessMark, costsMove, deadlineWords, heldWake, heldWakeState, splitWakes, totalBudgetNow, wakeResumeRoomWords } from '../modules/consciousness_words.js';
import { createHeldWake, heldWakeView } from '../modules/consciousness_held_wake.js';
import { applyPayload, setMissTransport } from '../modules/i18n.js';
import { initActivity } from '../modules/activity.js';
import { setup } from './dashboard_dom_fixture.js';
import { overlayPage } from './helpers/overlay_page.js';

const now = Date.parse('2027-01-15T12:00:00Z');
const facts = { enabled: true, status: 'due', next_wake_at: '2027-01-15T11:50:00Z', appointment_at: '2027-01-15T11:30:00Z' };

// A wall clock in the device locale's digits (`14:30` in English).
const clock = (hours, minutes) => new Date(Date.UTC(2027, 0, 15, hours, minutes))
    .toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'UTC' });

for (const [zone, past, future] of [['UTC', clock(11, 30), clock(13, 0)], ['Europe/Moscow', clock(14, 30), clock(16, 0)]]) {
    test(`deadline words use the appointment and the viewer's clock in ${zone}`, (t) => {
        const prior = process.env.TZ;
        process.env.TZ = zone;
        t.after(() => { if (prior === undefined) delete process.env.TZ; else process.env.TZ = prior; });
        const snapshot = normalizeConsciousness(facts);
        assert.equal(snapshot.appointmentAt, facts.appointment_at);
        assert.equal(snapshot.liveWakeHeld, false);
        assert.equal(deadlineWords(snapshot, now), `since ${past}`);
        assert.equal(deadlineWords({ ...snapshot, nextWakeAt: new Date(now).toISOString() }, now), `since ${past}`);
        assert.equal(deadlineWords({ ...snapshot, nextWakeAt: '2027-01-15T13:00:00Z' }, now),
            future, 'a future retry is never since its old appointment');
        assert.equal(deadlineWords({ ...snapshot, appointmentAt: '' }, now), 'due');
        for (const override of [{ liveWakeTaskId: 'own' }, { liveWakeHeld: true }, { enabled: false }, { enabled: null }, { nextWakeAt: '' }]) {
            assert.equal(deadlineWords({ ...snapshot, ...override }, now), '');
        }
        for (const status of ['wake_failed', 'wake_rejected', 'wake_outcome_unknown', 'allowance_unknown', 'wake_paused', 'sleeping']) {
            assert.equal(deadlineWords({ ...snapshot, status }, now), '', 'a passed explained outcome adds no time');
            assert.equal(deadlineWords({ ...snapshot, status, nextWakeAt: '2027-01-15T13:00:00Z' }, now), future);
        }
        // A spent allowance names the clock's own next check, wherever the reset of the window shown beside it lies.
        for (const reset of ['2027-01-15T11:00:00Z', '2027-01-15T12:30:00Z', '2027-01-16T13:00:00Z']) {
            const spent = normalizeConsciousness({ ...facts, status: 'allowance_exhausted', allowance_resets_at: reset,
                next_wake_at: '2027-01-15T13:00:00Z' });
            assert.equal(deadlineWords(spent, now), future, reset);
        }
        assert.equal(deadlineWords({ ...snapshot, status: 'allowance_exhausted' }, now), '');
        const localMidnight = Date.parse(zone === 'UTC' ? '2027-01-15T00:01:00Z' : '2027-01-14T21:01:00Z');
        const appointmentAt = new Date(localMidnight - 120000).toISOString();
        const previousDay = new Date(appointmentAt).toLocaleDateString([], { month: 'short', day: 'numeric' });
        assert.equal(deadlineWords({ ...snapshot, appointmentAt, nextWakeAt: appointmentAt }, localMidnight),
            `since ${previousDay} ${clock(23, 59)}`);
        const tomorrow = new Date(localMidnight + 86400000).toISOString();
        const nextDay = new Date(tomorrow).toLocaleDateString([], { month: 'short', day: 'numeric' });
        assert.equal(deadlineWords({ ...snapshot, nextWakeAt: tomorrow }, localMidnight), `${nextDay} ${clock(0, 1)}`);
        assert.equal(deadlineWords({ ...snapshot, status: 'allowance_exhausted', nextWakeAt: tomorrow }, localMidnight),
            `${nextDay} ${clock(0, 1)}`);
    });
}

test('split wakes preserves each source order, with absent legacy cause treated as own', () => {
    const wakes = [{ taskId: 'place1', cause: 'focus' }, { taskId: 'own1', cause: 'own' },
        { taskId: 'legacy' }, { taskId: 'place2', cause: 'focus' }];
    assert.deepEqual(splitWakes(wakes), { own: [wakes[1], wakes[2]], places: [wakes[0], wakes[3]] });
    assert.deepEqual(splitWakes(null), { own: [], places: [] });
    assert.deepEqual(splitWakes([wakes[1]]), { own: [wakes[1]], places: [] });
    assert.deepEqual(splitWakes([wakes[0]]), { own: [], places: [wakes[0]] });
});

test('chip deadline words are registered with i18n', (t) => {
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'ru', english: false, entries: {
        'since {time}': { text: 'с {time}' }, 'code:consciousness.due': { text: 'пора' },
    } });
    t.after(() => applyPayload({ language: '', english: true, entries: {} }));
    assert.match(deadlineWords(normalizeConsciousness(facts), now), /^с /);
    assert.equal(deadlineWords(normalizeConsciousness({ ...facts, appointment_at: '' }), now), 'пора');
});

test('Activity refresh keeps the host sentence as its only clock and names own tasks', async (t) => {
    const prior = process.env.TZ;
    process.env.TZ = 'Europe/Moscow';
    t.after(() => { if (prior === undefined) delete process.env.TZ; else process.env.TZ = prior; });
    const cleanups = [];
    const { mount, routes, ws } = setup({ after: (cleanup) => cleanups.push(cleanup) });
    t.mock.method(Date, 'now', () => now);
    const response = (data) => ({ ok: true, status: 200, json: async () => data });
    routes.set('/api/tasks?queue_only=1', response({ queue: { running: [], pending: [] } }));
    routes.set('/api/schedules', response({ tasks: [] }));
    const activity = initActivity({ mount, ws });
    t.after(() => { activity.destroy(); cleanups.forEach((cleanup) => cleanup()); });
    for (const override of [
        { detail: 'Due since 11:30; the wake-up has not started yet.' },
        { live_wake_task_id: 'own', detail: 'Wake-up own is running.' },
        { live_wake_held: true, detail: 'Its own wake-up is paused or waiting in the queue; its card shows why.' },
        { appointment_at: '', detail: 'Due; the wake-up has not started yet.' },
        { next_wake_at: '2027-01-15T13:00:00Z', detail: 'Sleeping until 13:00.' },
    ]) {
        const bg = { ...facts, tasks_running: 1, max_tasks: 2, ...override };
        routes.set('/api/state', response({ bg_consciousness_enabled: true, bg_consciousness_state: bg }));
        await activity.refresh();
        const text = mount.querySelector('[data-activity-section="background"]').textContent;
        const said = override.detail.replace(/\.$/, '');  // inside the row's «·» list, without its closing period
        assert.equal(text.split(said).length - 1, 1);
        assert.equal(text.includes(override.detail), false, 'the row\'s list carries the sentence without its period');
        const rest = text.replace(said, '');
        // A clock in any script's digits (`١٤:٣٠` in Arabic), and none of the device's clocks for the facts' moments
        // (11:30, 11:50 and 13:00 UTC read 14:30, 14:50 and 16:00 in Moscow).
        assert.doesNotMatch(rest, /\p{Nd}{2}:\p{Nd}{2}|[Dd]ue|since|[Nn]ext wake/u);
        for (const local of [clock(14, 30), clock(14, 50), clock(16, 0)]) assert.equal(rest.includes(local), false, local);
        assert.match(text, /own tasks 1\/2/);
    }
});

test('a held own wake: its mark and word by the cause its records prove, and Costs only for a limit Costs edits', () => {
    const held = (cause, bg = {}) => normalizeConsciousness({ enabled: true, status: 'wake_paused', live_wake_task_id: 'w1',
        live_wake_held: true, live_wake_hold: { cause, ceiling_usd: null }, ...bg });
    assert.equal(heldWake(held('owner')), 'w1');
    for (const bg of [{ enabled: false }, { live_wake_held: false }, { live_wake_task_id: '' }, { status: 'thinking' }]) {
        assert.equal(heldWake(held('owner', bg)), '', JSON.stringify(bg));
    }
    const said = (cause) => { const { mark, word } = heldWakeState(held(cause)); return `${mark.shape}/${mark.hue} ${word}`; };
    assert.deepEqual(['total_budget', 'per_task_cap', 'restart', 'panic', 'owner', 'sleep', 'queued', 'technical',
        'technical_resume', 'safety_record_unwritable', ''].map(said),
    ['dot/owner Paused', 'dot/owner Paused', 'dot/owner Paused', 'dot/owner Paused', 'pause/ink Paused', 'still/ink Waiting',
        'still/ink Queued', 'ring/ink Paused', 'ring/ink Paused', 'ring/ink Paused', 'ring/ink State unknown']);
    // The allowance, the limit it started with and the total budget are edited in Costs; a work's own cap is raised in
    // chat and a fence of its own work is that work's, so neither leads to Costs.
    for (const [cause, move] of [['allowance', true], ['allowance_and_cap', true], ['launch_ceiling', true],
        ['total_budget', true], ['per_task_cap', false], ['per_task_fence', false], ['owner', false], ['', false]]) {
        assert.equal(costsMove(held(cause)), move, cause);
    }
    assert.equal(costsMove(normalizeConsciousness({ enabled: true, status: 'allowance_exhausted' })), true);
    assert.equal(costsMove(held('total_budget', { enabled: false })), false, 'Off holds no Costs step');
});

test('whether the total budget has room now comes from the same body\'s accounting; unknown claims neither', () => {
    assert.deepEqual(totalBudgetNow({ available: true, limit_usd: 62700, remaining_known_usd: 0 }),
        { room: false, words: 'The total budget has nothing left now: raise it in Costs, then Resume.' });
    assert.deepEqual(totalBudgetNow({ available: true, limit_usd: 62700, remaining_known_usd: 79.24 }),
        { room: true, words: 'The total budget has $79 left now: Resume continues it.' });
    for (const accounting of [null, undefined, { available: false, remaining_known_usd: 5 }, { available: true },
        { available: true, remaining_known_usd: null }]) {
        assert.deepEqual(totalBudgetNow(accounting), { room: null, words: '' }, JSON.stringify(accounting));
    }
});

test('while a monthly sum is the limit, the held wake names that money and its Costs door opens that number', () => {
    const month = { limit_usd: 40000 };
    assert.deepEqual(totalBudgetNow({ limit_usd: 40000, remaining_known_usd: 0, month }),
        { room: false, words: 'The monthly limit has nothing left now: raise it in Costs, then Resume.' });
    assert.equal(totalBudgetNow({ limit_usd: 40000, remaining_known_usd: 79.24, month }).words,
        'The monthly limit has $79 left now: Resume continues it.');
    const wake = (hold) => normalizeConsciousness({ enabled: true, status: 'wake_paused', live_wake_task_id: 'quill-7f3a',
        live_wake_held: true, live_wake_hold: hold });
    const row = (accounting) => heldWakeView(wake({ cause: 'total_budget' }), { accounting }).costsRow;
    assert.equal(row({ limit_usd: 40000, remaining_known_usd: 0, month }), 'OUROBOROS_MONTHLY_BUDGET_USD');
    for (const accounting of [undefined, { limit_usd: 200, remaining_known_usd: 0 }, { month: null }, { month: { limit_usd: null } }]) {
        assert.equal(row(accounting), 'TOTAL_BUDGET', `no monthly sum: ${JSON.stringify(accounting)}`);
    }
    const allowance = (accounting) => heldWakeView(wake({ cause: 'allowance', resume_additional_usd: 5, resume_available_usd: 2 }),
        { accounting }).sayAdvice({ closest: () => null });
    assert.match(allowance({ month }), /\$2\.00 available now because the monthly limit has less left/);
    assert.match(allowance({}), /\$2\.00 available now because the total budget has less left/);
    assert.equal(wakeResumeRoomWords({ holdAdditionalUsd: null, holdAvailableUsd: 0 }, { month: true }),
        'Estimated room on Resume: none now, the monthly limit has nothing left');
});

test('a wake the month\'s money stopped asks nothing of a person; one that waits for them keeps its step and its amber', () => {
    const wake = (hold) => normalizeConsciousness({ enabled: true, status: 'wake_paused', live_wake_task_id: 'quill-7f3a', live_wake_held: true,
        live_wake_hold: { cause: 'total_budget', ...hold }, detail: 'Its own wake-up stopped.', detail_note: 'What follows.' });
    const accounting = { limit_usd: 40000, remaining_known_usd: 0, month: { limit_usd: 40000 } };
    const said = (hold) => {
        const view = heldWakeView(wake(hold), { accounting });
        return [view.mark, view.word.source, view.note, view.sayAdvice?.({ closest: () => null }) ?? null, view.costs, view.costsLeads];
    };
    assert.deepEqual(said({ returns_on: '2026-12-31T21:00:00+00:00' }), [{ shape: 'pause', hue: 'ink' }, 'Paused', 'What follows.', null, true, false]);
    assert.deepEqual(said({}), [{ shape: 'dot', hue: 'owner' }, 'Paused', 'What follows.',
        'The monthly limit has nothing left now: raise it in Costs, then Resume.', true, true]);
    assert.equal(consciousnessMark(wake({ returns_on: '2026-12-31T21:00:00+00:00' })).hue, 'ink', 'the chip in the bar as well');
});

test('a wake the month refused rests: no amber and no red mark, and Costs, where the sum is raised, one press away', () => {
    const snapshot = normalizeConsciousness({ enabled: true, status: 'month_exhausted', detail: 'Rests with the month, until January 1.' });
    assert.deepEqual(consciousnessMark(snapshot), { shape: 'none', hue: 'ink' });
    assert.equal(costsMove(snapshot), true);
});

test('a held wake\'s sentence is asked for as the sentence it is, its amount a slot, and words saved while it was a code still answer', (t) => {
    const note = 'Raising the limit alone resumes nothing.';
    const page = overlayPage(t, { doc: setup(t).document, entries: { ['code:' + note]: { text: 'Поднять предел мало.', provenance: 'owner' } } });
    const snapshot = normalizeConsciousness({ enabled: true, status: 'wake_paused', live_wake_task_id: 'quill-7f3a', live_wake_held: true,
        live_wake_hold: { cause: 'allowance', ceiling_usd: 3.2 }, detail: 'Its own wake-up stopped at its allowance ($3.20).', detail_note: note });
    const held = createHeldWake(page.doc);
    page.doc.body.append(held.element);
    held.paint(heldWakeView(snapshot));
    page.read(page.doc.body);
    assert.deepEqual(['.cx-held-text', '.cx-held-note'].map((name) => held.element.querySelector(name).textContent),
        ['Its own wake-up stopped at its allowance ($3.20).', 'Поднять предел мало.']);
    assert.ok(page.asked().includes('Its own wake-up stopped at its allowance (${n}).'));
    assert.deepEqual(page.asked().filter((key) => /quill|^code:(Its own|Raising)|3\.20/.test(key)), []);
    held.destroy();
    // An author the page has no word for is a value of its own.
    assert.equal(authorWord('quill'), 'added by quill');
    assert.ok(page.asked().includes('added by {author}'));
});
