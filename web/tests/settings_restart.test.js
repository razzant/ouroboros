import test from 'node:test';
import assert from 'node:assert/strict';

import { readFileSync } from 'node:fs';

import { STATE_READ_LIFETIME_MS } from '../modules/api_client.js';
import { confirmAndSendRestart, restartConfirmBody } from '../modules/chat_activity.js';
import { openConfirmDialog } from '../modules/confirm_dialog.js';
import { summarizeChatLiveEvent } from '../modules/log_events.js';
import { openAddSourceDialog } from '../modules/skill_dialogs.js';
import { setup } from './dashboard_dom_fixture.js';

const noActivities = async () => [];

// #285 decision 16=A: the settings "Restart now" flow — confirm dialog, the
// exact /restart command, queue:false (a disconnected page must not queue a
// destructive command for a later reconnect), and honest outcomes.

test('Restart now confirm-and-send sends exactly one non-queueable /restart', async () => {
    const sent = [];
    const seenOptions = [];
    const outcome = await confirmAndSendRestart({
        openConfirmDialog: async (options) => {
            seenOptions.push(options);
            return true;
        },
        ws: { send: (msg, options) => { sent.push([msg, options]); return { status: 'sent' }; } },
        readActivities: noActivities,
    });
    assert.equal(outcome, 'sent');
    assert.equal(sent.length, 1);
    assert.deepEqual(sent[0][0], { type: 'command', cmd: '/restart', ui_control: { name: 'restart' } });
    assert.deepEqual(sent[0][1], { queue: false });
    assert.equal(seenOptions[0].danger, true);
    assert.equal(seenOptions[0].confirmLabel, 'Restart');
    // One line in the main view (U022); the policy is the dialog's Details, truthful about the server's owner
    // Restart (restart_retention.py): eligible saved work and the previously runnable queue return; existing pauses,
    // holds and limits are not released by Restart.
    assert.equal(seenOptions[0].body, 'Running tasks stop and continue after the restart.');
    const facts = seenOptions[0].details.rows.map((row) => `${row.label}: ${row.value}`).join('\n');
    assert.match(facts, /Running tasks: They stop, then eligible saved work resumes after the restart/);
    assert.match(facts, /already paused stay paused/);
    // What this door does that an Update does not: a sleeping task is held, and the tasks' own engine runs end.
    assert.match(facts, /Running tasks: [^\n]*Sleeping tasks wait for Resume\./);
    assert.match(facts, /Running tasks: [^\n]*Runs they started in Claudexor end\./);
    assert.match(facts, /Queued tasks: Runnable ones return to the queue/);
    assert.match(facts, /Existing holds and limits still apply/);
    // Live routing: resumed work that follows a role takes its current model; an explicit choice stays.
    assert.match(facts, /work that follows a model setting resumes on the current setting; task-specific choices stay\./);
    assert.doesNotMatch(`${seenOptions[0].body}\n${facts}`, /queued tasks stop|still pausing/);
});

test('Settings and the chat header share ONE restart confirmation (owner quiz 285597)', () => {
    const bar = readFileSync(new URL('../modules/chat_header.js', import.meta.url), 'utf8');
    const header = bar.slice(bar.indexOf("if (command === 'restart')"), bar.indexOf("if (command === 'panic')"));
    // The header no longer sends /restart directly: it runs the same dialog.
    assert.match(header, /await confirmAndSendRestart\(\{ openConfirmDialog, ws \}\)/);
    assert.doesNotMatch(header, /ws\.send/);
});

test('Restart confirmation warns about every still-pausing task, and about an unread census', async () => {
    let body = '';
    const outcome = await confirmAndSendRestart({
        openConfirmDialog: async (options) => { body = options.body; return false; },
        ws: { send: () => ({ status: 'sent' }) },
        readActivities: async () => [{ phase: 'budget_pausing' }, { phase: 'pausing' }, { phase: 'working' }],
    });
    assert.equal(outcome, 'cancelled');
    assert.match(body, /2 tasks are still pausing: a pause not saved when the restart stops it is interrupted/);
    assert.match(restartConfirmBody([{ phase: 'budget_pausing' }]), /1 task is still pausing/);
    // A census that cannot be read never reads as "nothing is pausing".
    let unread = '';
    await confirmAndSendRestart({
        openConfirmDialog: async (options) => { unread = options.body; return false; },
        ws: { send: () => ({ status: 'sent' }) },
        readActivities: async () => { throw new Error('offline'); },
    });
    assert.match(unread, /Pause status could not be read/);
});

test('Restart now cancel sends nothing', async () => {
    for (const resolution of [false, undefined, null, 0]) {
        const sent = [];
        const outcome = await confirmAndSendRestart({
            openConfirmDialog: async () => resolution,
            ws: { send: (msg) => { sent.push(msg); return { status: 'sent' }; } },
            readActivities: noActivities,
        });
        assert.equal(outcome, 'cancelled');
        assert.deepEqual(sent, []);
    }
});

test('Restart now on a disconnected socket reports not_connected, never queues', async () => {
    const outcome = await confirmAndSendRestart({
        openConfirmDialog: async () => true,
        ws: { send: (_msg, options) => (options?.queue === false ? { status: 'failed' } : { status: 'queued' }) },
        readActivities: noActivities,
    });
    assert.equal(outcome, 'not_connected');
});

// Restart reads the tasks before it asks: /api/state, which may answer late or never, up to its lifetime. The read, the
// question and the form below are the real ones; only the answer is held.
function pendingRestart(t) {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { document, routes } = setup(t);
    document.body.appendChild(document.createElement('button')).focus();  // Restart, pressed by the keyboard
    let answer;
    routes.set('/api/state', () => new Promise((resolve) => { answer = resolve; }));
    const sent = [];
    const outcome = confirmAndSendRestart({ openConfirmDialog, ws: { send: (...message) => { sent.push(message); return { status: 'sent' }; } } });
    const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const tasks = { active_chat_activities: [], active_chat_activities_complete: true, works: [], works_complete: true };
    const shown = () => document.body.querySelector('[role="dialog"]');
    return { document, sent, outcome, shown,
        press: (selector) => shown().parentElement.fire('click', { target: shown().querySelector(selector) }),
        answered: () => { answer({ ok: true, status: 200, json: async () => tasks }); return settle(); },
        expired: () => { t.mock.timers.tick(STATE_READ_LIFETIME_MS); return settle(); } };
}

for (const end of ['answered', 'expired']) {
    test(`a Restart whose task read ${end} after a form was opened leaves the form and what is typed in it`, async (t) => {
        const restart = pendingRestart(t);
        const added = openAddSourceDialog({ api: {} });
        const form = restart.shown(), revision = form.querySelector('[data-source-revision]');
        revision.value = 'release/2.0';
        revision.focus();
        await restart[end]();
        assert.deepEqual([restart.shown() === form, revision.value, restart.document.activeElement === revision], [true, 'release/2.0', true]);
        assert.deepEqual([await restart.outcome, restart.sent], ['cancelled', []]);
        await restart.press('[data-dialog-cancel]');
        assert.equal(await added, null);
    });
}

test('a form opened after the Restart press and closed again still outlives it: nothing is asked or sent', async (t) => {
    const restart = pendingRestart(t);
    const added = openAddSourceDialog({ api: {} });
    await restart.press('[data-dialog-cancel]');
    assert.equal(await added, null);
    await restart.answered();
    assert.deepEqual([restart.shown(), await restart.outcome, restart.sent], [null, 'cancelled', []]);
});

// The owner goes on with the keyboard while the tasks are read: an Enter meant for the control it has reached restarts
// nothing. Left where Restart was pressed, it confirms as ever.
for (const [moved, outcome, frames] of [[false, 'sent', 1], [true, 'cancelled', 0]]) {
    test(`Enter as a late Restart question opens, the keyboard ${moved ? 'moved to another control' : 'left on Restart'}: ${outcome}`, async (t) => {
        const restart = pendingRestart(t), { document } = restart;
        if (moved) document.body.appendChild(document.createElement('button')).focus();
        await restart.answered();
        await restart.shown().parentElement.fire('click', { target: document.activeElement });  // what Enter does to a button
        assert.deepEqual([await restart.outcome, restart.sent.length], [outcome, frames]);
    });
}

// A window opened by showModal() during that read, the keyboard in its control.
function openWindow(document, control) {
    document.querySelectorAll = (selector) => document.body.querySelectorAll(selector);
    const opened = document.createElement('dialog');
    const matches = opened.matches.bind(opened);
    opened.matches = (selector) => selector === ':modal' || matches(selector);
    opened.setAttribute('open', '');
    const held = document.body.appendChild(opened).appendChild(document.createElement(control));
    held.focus();
    return held;
}

test('a note being typed in a sheet opened during the read keeps the keyboard: Restart asks nothing and sends nothing', async (t) => {
    const restart = pendingRestart(t);
    const note = openWindow(restart.document, 'textarea');
    await restart.answered();
    assert.deepEqual([restart.shown(), restart.document.activeElement === note], [null, true]);
    assert.deepEqual([await restart.outcome, restart.sent], ['cancelled', []]);
});

test('an archive opened during the read is a window, not a question: Restart is asked over it, on Cancel, and sent once', async (t) => {
    const restart = pendingRestart(t);
    const archive = openWindow(restart.document, 'button').parentElement;
    await restart.expired();
    const question = restart.shown();
    assert.deepEqual([question?.parentElement.parentElement === archive, question?.querySelector('h3').textContent], [true, 'Restart agent']);
    assert.equal(restart.document.activeElement === question.querySelector('[data-confirm-cancel]'), true, 'a key meant for the archive restarts nothing');
    await restart.press('[data-confirm-ok]');
    assert.equal(await restart.outcome, 'sent');
    assert.deepEqual(restart.sent, [[{ type: 'command', cmd: '/restart', ui_control: { name: 'restart' } }, { queue: false }]]);
});

// #285 loud disclosure: the reload-failure event must be VISIBLE in the chat
// timeline (the default projection hides unknown types) with the honest story.
test('task_start_settings_reload_failed renders a visible warning row in chat', () => {
    const view = summarizeChatLiveEvent({
        type: 'task_start_settings_reload_failed',
        task_id: 't1',
        error: 'RuntimeError: settings.json unreadable',
    });
    assert.equal(view.visible, true);
    assert.equal(view.phase, 'warn');
    assert.match(view.headline, /Settings reload failed/);
    assert.match(view.body, /previously applied configuration/);
});

test('a per-task unknown pause is disclosed even in a returned census array', () => {
    assert.match(restartConfirmBody([{ phase: 'unknown' }]), /Pause status could not be read/);
});

const QUIET_RESTART_LINES = 1;  // the one line every confirmation says

test('Restart counts live inline Presence turns as interrupted, promising no return; nothing else adds the line', () => {
    const quiet = restartConfirmBody([]);
    assert.equal(quiet.split('\n').length, QUIET_RESTART_LINES);
    assert.doesNotMatch(quiet, /place conversation/);
    // Ordinary work reads as before: only a Presence row names this behaviour.
    for (const row of [{ phase: 'working', kind: 'direct_chat' }, { phase: 'working', kind: 'managed_task' }]) {
        assert.equal(restartConfirmBody([row]), quiet);
    }
    const one = restartConfirmBody([{ phase: 'working', kind: 'presence' }]);
    assert.notEqual(one, quiet);
    assert.ok(one.startsWith(quiet));
    assert.match(one, /^1 place conversation is mid-turn: the restart interrupts it and it does not resume by itself; a new message can start another turn\.$/m);
    // A turn still preparing is as live, and a second turn is counted, never a second line.
    const two = restartConfirmBody([{ phase: 'preparing', kind: 'presence' }, { phase: 'working', kind: 'presence' }]);
    assert.match(two, /^2 place conversations are mid-turn: the restart interrupts them and they do not resume by themselves;/m);
    assert.equal(two.split('\n').length, QUIET_RESTART_LINES + 1);
    // An unreadable census claims no count at all.
    assert.doesNotMatch(restartConfirmBody(null), /place conversation/);
    // Unknown and pausing work keep their own warnings beside it.
    const mixed = restartConfirmBody([{ phase: 'unknown', kind: 'presence' }, { phase: 'budget_pausing' }]);
    assert.match(mixed, /Pause status could not be read/);
    assert.match(mixed, /1 task is still pausing/);
    assert.match(mixed, /1 place conversation is mid-turn/);
    // A turn moved to a Project as text is saved and returned by the restart: no interruption warning for it,
    // while an unmoved one beside it is still counted.
    assert.equal(restartConfirmBody([{ phase: 'working', kind: 'presence', presence_pause: true }]), quiet);
    const beside = restartConfirmBody([{ phase: 'working', kind: 'presence', presence_pause: true },
        { phase: 'working', kind: 'presence' }]);
    assert.match(beside, /^1 place conversation is mid-turn/m);
    // Paused warm it stays that same work: its saved pause survives the restart, and no interruption is claimed.
    assert.equal(restartConfirmBody([{ phase: 'budget_paused', kind: 'presence', presence_pause: true }]), quiet);
});
