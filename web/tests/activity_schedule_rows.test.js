import assert from 'node:assert/strict';
import test from 'node:test';

globalThis.document = globalThis.document || { createElement: () => ({}) };
const { scheduleRowHtml } = await import('../modules/activity.js');
const { scheduleInstantHtml } = await import('../modules/activity_clock.js');
const { activityConsciousnessHtml, chipView } = await import('../modules/consciousness_status.js');

const standing = { id: 'daily', name: 'Daily check', enabled: true,
    trigger: { type: 'cron', expr: '0 9 * * *' }, relation: 'independent' };

test('Activity and the chip prefer the effective switch, with a legacy fallback', () => {
    const stale = { bg_consciousness_enabled: true, bg_consciousness_state: {
        enabled: false, status: 'disabled', detail: 'Stopped here; the saved switch still says on.',
    } };
    assert.equal(chipView(stale).snapshot.enabled, false);
    const render = (data) => activityConsciousnessHtml(data, { canTurn: true, canOpen: true });
    assert.match(render(stale), /the saved switch still says on/);
    assert.match(render(stale), /data-enabled="0">Turn on<\/button>/);
    const unread = { ...stale, bg_consciousness_state: { enabled: null, status: 'unknown' } };
    assert.equal(chipView(unread).snapshot.enabled, null);
    assert.doesNotMatch(render(unread), /data-act="bg-toggle"/);
    assert.match(render(unread), /Consciousness state unavailable/);
    assert.match(render({ bg_consciousness_enabled: true }), /data-enabled="1">Turn off<\/button>/);
});

test('schedule headings prefer the projected name and retain legacy fallbacks', () => {
    for (const [row, name] of [
        [{ ...standing, display_name: 'Check <results>' }, 'Check &lt;results&gt;'],
        [standing, 'Daily check'], [{ id: 'bare' }, 'bare'],
    ]) {
        assert.ok(scheduleRowHtml(row).includes(`<span class="ui-row-title activity-name" data-i18n-authored>${name}</span>`));
    }
});

test('a schedule that keeps the computer awake says so in its details, only while it can run', () => {
    const awake = /Keeps this computer from falling asleep on mains power/;
    const row = { ...standing, status: 'active', keeps_awake: true };
    assert.match(scheduleRowHtml(row, true, 'UTC'), awake);
    for (const other of [{ status: 'waiting' }, { status: 'disabled' }, { keeps_awake: undefined }]) {
        assert.doesNotMatch(scheduleRowHtml({ ...row, ...other }, true, 'UTC'), awake);
    }
});

test('task and note text is readable with a native disclosure for the complete instruction', () => {
    const text = 'Check <results>\nKeep the second line & its exact words.';
    for (const fields of [{ kind: 'task', task: { text } }, { kind: 'note', notification: { text } }]) {
        const html = scheduleRowHtml({ ...standing, ...fields });
        assert.match(html, /<details[^>]+data-schedule-text="daily">/);
        // The row's one Details holds the whole instruction; no sliced preview repeats the title (U041).
        assert.match(html, /<summary[^>]*>Details<\/summary>/);
        assert.doesNotMatch(html, /…/);
        assert.match(html, /Check &lt;results&gt;<br>Keep the second line &amp; its exact words\./);
        assert.doesNotMatch(html, /title=/);
        assert.match(scheduleRowHtml({ ...standing, ...fields }, true), /data-schedule-text="daily" open>/);
    }
    const short = scheduleRowHtml({ ...standing, task: { text: 'Read the report' } });
    assert.match(short, /<p class="activity-order" data-i18n-authored>Read the report<\/p>/);
    // A title that already is the instruction (the server's display name) keeps no copy of it in Details.
    const titled = scheduleRowHtml({ ...standing, display_name: 'Read the report.', task: { text: 'Read the report' } });
    assert.doesNotMatch(titled, /activity-order/);
    assert.match(titled, /<p class="activity-facts">cron 0 9 \* \* \*/, 'its codes still are');
    assert.doesNotMatch(scheduleRowHtml(standing), /activity-order/);
    const long = 'Read '.repeat(30);
    assert.ok(scheduleRowHtml({ ...standing, description: long }).includes(long.trim()), 'whole, never sliced');
});

test('waiting details are inline for the projected and legacy rows', () => {
    for (const fields of [
        { waiting_detail: { reason: 'workspace_unusable', detail: 'Choose <folder>' } },
        { waiting_detail: 'workspace_unusable: Choose <folder>' },
        { hold: { reason: 'workspace_unusable', detail: 'Choose <folder>' } },
    ]) {
        const html = scheduleRowHtml({ ...standing, ...fields });
        assert.match(html, /waiting: workspace_unusable: Choose &lt;folder&gt;<\/span>/);
        assert.doesNotMatch(html, /title=/);
    }
    assert.doesNotMatch(scheduleRowHtml(standing), /waiting:/);
    assert.match(scheduleRowHtml({ ...standing, followup_hold: { reason: 'origin_stopped', detail: 'Owner paused it' } }),
        /Original work stopped or restarted: Owner paused it/);
    // A follow-up waiting on its original work, as the projection sends it (no occurrence hold).
    const paused = { ...standing, waiting_detail: { reason: '', detail: '', followup_wait: 'origin_owner_paused' } };
    assert.match(scheduleRowHtml(paused), / · Original work is paused/);
    assert.doesNotMatch(scheduleRowHtml(paused), /waiting:/, 'a follow-up wait is not an occurrence hold');
    assert.doesNotMatch(scheduleRowHtml({ ...paused, waiting_detail: { reason: '', detail: '', followup_wait: '' } }),
        /Original work/);
});

test('kind, cadence and one zone lead the row; codes, zone and destination are its Details', () => {
    const row = { ...standing, kind: 'task', timezone: 'Europe/Moscow', cadence: 'Daily at 09:00',
        next_run_at: '2027-01-15T06:00:00Z', destination: { project_id: 'p<1>', chat_id: 0 } };
    const html = scheduleRowHtml(row, false, 'Europe/Moscow');
    // The cadence and the next run are said in the schedule's own zone, in one fixed format, never with a UTC twin.
    assert.match(html, /<span class="activity-sub">Task · Daily at 09:00 · next <time datetime="2027-01-15T06:00:00Z" title="2027-01-15T06:00:00Z">15 Jan at 09:00<\/time> · active<\/span>/);
    // A switched-off schedule has no next run, whatever its stale record still says.
    assert.doesNotMatch(scheduleRowHtml({ ...row, enabled: false, status: 'disabled' }, false, 'Europe/Moscow'), / · next /);
    assert.doesNotMatch(html, /UTC\)|GMT|\(Europe/, 'the viewer\'s own zone is not named on the main line');
    assert.match(scheduleRowHtml(row, false, 'Asia/Tokyo'), /Task · Daily at 09:00 \(Europe\/Moscow\) · next /,
        'a schedule in another zone names it beside its times');
    const facts = html.split('<p class="activity-facts">')[1];
    assert.match(facts, /^cron 0 9 \* \* \* · time zone Europe\/Moscow · Assignment author unknown · relation independent · project p&lt;1&gt; · chat 0<\/p>/);
    assert.match(scheduleRowHtml({ ...standing, cadence: '' }), /<span class="activity-sub">0 9 \* \* \* · active/,
        'a shape the server cannot say in words stays as written');
    assert.match(scheduleRowHtml({ ...standing, task: { chat_id: 4 } }), / · chat 4/);
    assert.doesNotMatch(scheduleRowHtml(standing), / · (project|chat) /);
    assert.match(scheduleRowHtml(standing), /server time zone/, 'a cron without a stored zone runs in the server\'s');
});

test('last-run outcomes keep settled words and use the canonical end time', () => {
    const ended = '2027-01-15T09:00:00Z';
    for (const state of ['completed', 'failed', 'cancelled', 'handed_off']) {
        const html = scheduleRowHtml({ ...standing, last_run_at: '2027-01-14T08:00:00Z',
            outcome: { task_id: 't1', state, ended_at: ended, line: 'Result <checked>' } });
        assert.ok(html.includes(`last run: ${state} · ${scheduleInstantHtml(ended, { includeYear: true })}`));
        assert.match(html, /Result &lt;checked&gt;/);
        assert.doesNotMatch(html, /2027-01-14|running/);
    }
    const untimed = scheduleRowHtml({ ...standing, last_run_at: ended,
        outcome: { state: 'completed', ended_at: null } });
    assert.match(untimed, /last run: completed<\/span>/);
    assert.doesNotMatch(untimed, /<time/);
});

test('the one task door opens the settled run in its own room, independent of the template', () => {
    // A quiet run's whole record (an older schedule's report included, #3687) is read on its card, never on this line.
    const run = { task_id: 'r<1>', state: 'completed', quiet: true, notice: false, line: '', chat_id: 1 };
    const door = '<button type="button" class="consciousness-inline-link ui-hit-area" data-open-task="r&lt;1&gt;">Open in Main ↗</button>';
    assert.ok(scheduleRowHtml({ ...standing, destination: { chat_id: null }, outcome: run })
        .includes(`last run: ran · no message ${door}</span>`));
    const refused = { ...run, state: 'failed', quiet: false, notice: true, line: 'Report not confirmed: refused.' };
    assert.ok(scheduleRowHtml({ ...standing, destination: { chat_id: 1 }, outcome: refused })
        .includes(`last run: failed · <span data-i18n-skip>notice: Report not confirmed: refused.</span> ${door}</span>`));
    assert.ok(scheduleRowHtml({ ...standing, destination: { chat_id: 424242 }, outcome: run }).includes(door));
    assert.match(scheduleRowHtml({ ...standing, destination: { chat_id: 1 }, outcome: { ...run, chat_id: 4132 } }),
        /data-open-task="r&lt;1&gt;" data-task-chat="4132">Open run ↗/);
    assert.doesNotMatch(scheduleRowHtml({ ...standing, destination: { chat_id: 1 }, outcome: { ...run, chat_id: null } }),
        /data-open-task/, 'unverified room is not inferred from the template');
    assert.doesNotMatch(scheduleRowHtml({ ...standing, outcome: { state: 'pending_observation', task_id: 'r1' } }),
        /data-open-task/, 'an unobserved run has no card to open yet');
});

test('a quiet completion shows the run\'s own sentence after ran · no message; a notice stays the host\'s', () => {
    // The server decides what the line is (a notice, the run's sentence, an answer's end); the row shows it as authored words.
    const quiet = { state: 'completed', quiet: true, notice: false, line: 'Checked: <nothing> changed.' };
    const html = scheduleRowHtml({ ...standing, outcome: quiet });
    assert.match(html, /last run: ran · no message · <span data-i18n-authored>Checked: &lt;nothing&gt; changed\.<\/span><\/span>/);
    assert.match(scheduleRowHtml({ ...standing, outcome: { ...quiet, line: '' } }), /last run: ran · no message<\/span>/);
    const notice = scheduleRowHtml({ ...standing,
        outcome: { ...quiet, quiet: false, notice: true, line: 'Unsettled <review>' } });
    assert.match(notice, /last run: completed · <span data-i18n-skip>notice: Unsettled &lt;review&gt;<\/span><\/span>/);
    assert.doesNotMatch(notice, /no message|delivered|data-i18n-authored>Unsettled/);
    const failed = scheduleRowHtml({ ...standing, outcome: { ...quiet, state: 'failed' } });
    assert.match(failed, /last run: failed/);
    assert.doesNotMatch(failed, /ran · no message/);
});

test('unobserved outcomes never imply liveness; only the explicit open-run fact says it is open', () => {
    const row = { ...standing, last_task_id: 't1', outcome: { state: 'pending_observation', task_id: 't1' } };
    assert.match(scheduleRowHtml(row), /last run: outcome not observed yet/);
    assert.doesNotMatch(scheduleRowHtml(row), /running|previous run still open/);
    assert.match(scheduleRowHtml({ ...row, previous_run_open: { task_id: 't<1>', since: '2027-01-15T09:00:00Z' } }),
        /previous run still open: t&lt;1&gt;/);
    assert.doesNotMatch(scheduleRowHtml({ ...standing, last_task_id: 't1' }), /last run:|running|previous run still open/);
});

test('Ouroboros\'s own row names its author and its own-time wait, and keeps Disable', () => {
    const row = { ...standing, kind: 'task', cadence: 'Daily at 09:00', next_run_at: new Date(Date.now() + 86_400_000).toISOString() };
    // My human's rows (and rows that record no author) read as before.
    for (const author of ['owner', '', undefined]) {
        assert.match(scheduleRowHtml({ ...row, author, status: 'active' }, false, 'UTC'), /<span class="activity-sub">Task · Daily at 09:00 · next .* · active<\/span>/);
    }
    const own = { ...row, author: 'own' };
    assert.match(scheduleRowHtml({ ...own, status: 'active' }, false, 'UTC'), /Ouroboros's task · Daily at 09:00 · next .* · active<\/span>/);
    // While the switch is on the row is active, and Details still says what it depends on.
    assert.match(scheduleRowHtml({ ...own, status: 'active', requires_consciousness: true }, true, 'UTC'),
        /Runs only while Consciousness is on/);
    const waiting = scheduleRowHtml({ ...own, status: 'waiting', own_time_wait: 'off',
        waiting_detail: { reason: '', detail: '', followup_wait: '' } }, false, 'UTC');
    assert.match(waiting, / · next .* · waiting · until Consciousness is on<\/span>/);
    assert.match(waiting, /data-action="disable">Disable<\/button>/, 'the owner keeps the row\'s control');
    assert.doesNotMatch(waiting, /waiting for existing control/);
    assert.match(scheduleRowHtml({ ...own, status: 'waiting', own_time_wait: 'panic' }, false, 'UTC'), / · waiting · held by Panic/);
    const unknownState = scheduleRowHtml({ ...own, status: 'waiting', own_time_wait: 'unknown' }, true, 'UTC');
    assert.match(unknownState, /waiting · Consciousness state unavailable/);
    assert.doesNotMatch(unknownState, /until Consciousness is on|held by Panic| · active/);
    assert.match(unknownState, /data-action="disable">Disable<\/button>/);
    assert.match(unknownState, /Ouroboros’s assignment/);
    assert.match(scheduleRowHtml({ ...row, author: 'owner' }, true, 'UTC'), /Your assignment/);
    assert.match(scheduleRowHtml({ ...row, author: 'unknown' }, true, 'UTC'), /Assignment author unknown/);
    // A due time it is kept at reads as due, not as a coming run; an accepted run's hold is not said twice.
    const due = scheduleRowHtml({ ...own, status: 'waiting', own_time_wait: 'off', next_run_at: '2000-01-01T09:00:00Z',
        waiting_detail: { reason: 'own_time_off', detail: 'own work waits while own time is off', followup_wait: '' } }, false, 'UTC');
    assert.match(due, / · due <time[^>]*>1 Jan at \d\d:\d\d<\/time> · waiting · until Consciousness is on/);
    assert.doesNotMatch(due, /waiting: own_time_off/);
    assert.match(scheduleRowHtml({ ...own, kind: 'note', status: 'waiting', own_time_wait: 'off' }, false, 'UTC'), /Ouroboros's reminder · /);
    // A follow-up wait keeps its own words and control, whoever wrote the row.
    const followup = scheduleRowHtml({ ...own, status: 'waiting', own_time_wait: 'off',
        waiting_detail: { reason: '', detail: '', followup_wait: 'origin_owner_paused' } }, false, 'UTC');
    assert.match(followup, /waiting for existing control/);
    assert.doesNotMatch(followup, /until Consciousness is on/);
});

test('an accepted earlier run keeps its wait after transfer; the enabled schedule can still be disabled', () => {
    const html = scheduleRowHtml({ ...standing, author: 'owner', status: 'waiting', requires_consciousness: false,
        occurrence: { phase: 'admitted', task_id: 'prior' },
        waiting_detail: { reason: 'own_time_off', followup_wait: '' } }, true, 'UTC');
    assert.match(html, /Earlier accepted run is held by its own Consciousness rule/);
    assert.match(html, /data-action="disable">Disable<\/button>/);
    assert.doesNotMatch(html, /Runs only while Consciousness is on|waiting for existing control/);
    const reminder = scheduleRowHtml({ ...standing, author: 'unknown', assignment_revision: 'old',
        kind: 'note', requires_consciousness: false }, true);
    assert.match(reminder, /Assignment author unknown/);
    const button = reminder.match(/<button\b[^>]*\bdata-act="schedule-assign"[^>]*>/)?.[0] || '';
    for (const fact of [/\bdata-revision="old"/, /\bdata-own-time="0"/, /\bdata-peer="0"/, /\bdata-note="1"/]) {
        assert.match(button, fact);
    }
});
