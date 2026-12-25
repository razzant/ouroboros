import assert from 'node:assert/strict';
import test from 'node:test';

globalThis.document = globalThis.document || { createElement: () => ({}) };
const { isRetainedSchedule, keptServiceRowHtml, keptStopConfirmBody, keptStopToast, scheduleOutcomeToast, scheduleRowHtml,
    scheduleStatus } = await import('../modules/activity.js');
const { scheduleInstantHtml } = await import('../modules/activity_clock.js');
const { activityConsciousnessHtml, chipView } = await import('../modules/consciousness_status.js');
const { overlayPage } = await import('./helpers/overlay_page.js');

// As it reads: a piece the page's translator leaves alone (a name, a reason) stands in a span of its own.
const plain = (html) => html.replace(/<\/?span[^>]*>/g, '');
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
    assert.match(plain(scheduleRowHtml({ ...standing, followup_hold: { reason: 'origin_stopped', detail: 'Owner paused it' } })),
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
    assert.match(html, /<span class="activity-sub">Task · Daily at 09:00 · no end · next <time datetime="2027-01-15T06:00:00Z" title="2027-01-15T06:00:00Z">15 Jan at 09:00<\/time> · active<\/span>/);
    // A switched-off schedule has no next run, whatever its stale record still says.
    assert.doesNotMatch(scheduleRowHtml({ ...row, enabled: false, status: 'disabled' }, false, 'Europe/Moscow'), / · next /);
    assert.doesNotMatch(html, /UTC\)|GMT|\(Europe/, 'the viewer\'s own zone is not named on the main line');
    assert.match(plain(scheduleRowHtml(row, false, 'Asia/Tokyo')), /Task · Daily at 09:00 \(Europe\/Moscow\) · no end · next /,
        'a schedule in another zone names it beside its times');
    const facts = plain(html.split('<p class="activity-facts">')[1]);
    assert.match(facts, /^cron 0 9 \* \* \* · time zone Europe\/Moscow · Assignment author unknown · relation independent · project p&lt;1&gt; · chat 0<\/p>/);
    assert.match(scheduleRowHtml({ ...standing, cadence: '' }), /<span class="activity-sub">0 9 \* \* \* · no end · active/,
        'a shape the server cannot say in words stays as written');
    assert.match(scheduleRowHtml({ ...standing, task: { chat_id: 4 } }), / · chat 4/);
    assert.doesNotMatch(scheduleRowHtml(standing), / · (project|chat) /);
    assert.match(scheduleRowHtml(standing), /server time zone/, 'a cron without a stored zone runs in the server\'s');
});

test('a recurring row says when it ends or that nothing ends it; past its end it is history with no way to press it back', () => {
    const year = new Date().toLocaleDateString('en-GB', { year: 'numeric', timeZone: 'Europe/Moscow' });
    const report = { id: 'report', name: 'Status report', kind: 'task', author: 'own', timezone: 'Europe/Moscow',
        trigger: { type: 'cron', expr: '*/5 * * * *' }, cadence: 'Every 5 minutes', relation: 'independent',
        next_run_at: `${year}-07-15T09:05:00Z`, until: `${year}-07-15T10:00:00+00:00`, status: 'active', enabled: true };
    const live = scheduleRowHtml(report, false, 'Europe/Moscow');
    assert.match(live, /Ouroboros's task · Every 5 minutes · until <time datetime="\d{4}-07-15T10:00:00\+00:00" title="\d{4}-07-15T10:00:00\+00:00">15 Jul at 13:00<\/time> · next <time[^>]*>15 Jul at 12:05<\/time> · active<\/span>/);
    // An end in another year names it: "until 15 Jan" would read as the coming one.
    assert.match(scheduleRowHtml({ ...report, until: '2099-01-15T10:00:00Z' }, false, 'Europe/Moscow'), / · until <time[^>]*>15 Jan 2099 at 13:00<\/time> · next /);
    assert.match(live, />Disable<\/button>/);
    const { until: _until, ...endless } = report;
    assert.match(scheduleRowHtml(endless, false, 'Europe/Moscow'), /Every 5 minutes · no end · next /);
    // One-time rows and watches keep their own words for what bounds them.
    assert.doesNotMatch(scheduleRowHtml({ ...endless, trigger: { type: 'once', run_at: report.next_run_at } }), /no end|until/);

    const finished = { ...report, status: 'consumed', enabled: false, next_run_at: '', completed_at: `${year}-07-15T09:55:01Z` };
    // Paused before its end came: the server's word is the same, and nothing was ever marked complete.
    for (const row of [finished, { ...finished, completed_at: undefined, next_run_at: report.next_run_at }]) {
        const html = scheduleRowHtml(row, true, 'Europe/Moscow');
        assert.equal(isRetainedSchedule(row), true);
        assert.match(html, / · until <time[^>]*>15 Jul at 13:00<\/time><\/span>/);
        assert.deepEqual(html.match(/\bended\b/g), ['ended']);
        assert.match(html, /<span class="activity-tag">ended · history<\/span>/);
        assert.match(html, /Ask Ouroboros for a later end to run it again/);
        assert.doesNotMatch(html, />Enable<|>Disable<|>Restore<| · next |consumed|already fired/);
        assert.match(html, /data-act="schedule-delete" data-id="report"/);
    }
    // An older payload without the lifecycle word is still read from the row's own facts.
    assert.equal(scheduleStatus({ ...finished, status: undefined }), 'consumed');
    assert.equal(scheduleStatus({ ...endless, status: undefined, completed_at: finished.completed_at }), 'active');
});

test('an ended series keeps its end visible beside exact origin-hold controls', () => {
    const row = { ...standing, id: 'held-report', kind: 'task', status: 'consumed', enabled: false, relation: 'related',
        until: '2000-01-15T09:30:00+00:00', next_run_at: '2000-01-15T10:00:00Z',
        followup_hold: { hold_id: 'origin-hold', reason: 'origin_stopped' } };
    const main = (html) => html.split('<details')[0];  // what is read before any press
    for (const [fields, control] of [
        [{ hold_persisted: true }, /data-action="restore" data-history-only="1" data-hold-id="origin-hold">Restore hold<\/button>/],
        [{ hold_persisted: true, relation: 'unknown' }, /<span class="activity-tag">resolve relationship in conversation<\/span>/],
    ]) {
        const html = scheduleRowHtml({ ...row, ...fields }, true, 'Asia/Tokyo');
        assert.match(main(html), / · until <time[^>]*>15 Jan 2000 at 18:30<\/time> \(your time\) · ended · Original work stopped or restarted · releasing the hold starts no new runs<\/span>/);
        assert.deepEqual(html.match(/\bended\b/g), ['ended']);
        assert.match(html, control);
        assert.equal(html.includes('>Restore hold<'), fields.relation !== 'unknown');
        assert.match(html, /Ask Ouroboros for a later end to run it again/);
        assert.doesNotMatch(html, />Enable<|>Disable<|>Restore<| · next |ended · history/);
    }
    // Observed but never saved, and nothing will save it on ended history: no pending promise and no release offered.
    for (const relation of ['related', 'unknown']) {
        const html = scheduleRowHtml({ ...row, relation, hold_persisted: false }, true, 'Asia/Tokyo');
        assert.match(main(html), / · Original work stopped or restarted · checked again if a later end is set<\/span>/);
        assert.match(html, /<span class="activity-tag">ended · history<\/span>/);
        assert.deepEqual(html.match(/\bended\b/g), ['ended']);
        assert.doesNotMatch(html, /persistence pending|Restore hold|releasing the hold|resolve relationship/);
    }
    // A live series still has a pass that saves the restriction.
    const live = scheduleRowHtml({ ...row, status: 'held', enabled: true, hold_persisted: false, until: '2099-01-15T09:30:00+00:00' });
    assert.match(live, /hold persistence pending/);
    assert.doesNotMatch(live, /releasing the hold|later end is set/);
    const heldOnce = scheduleRowHtml({ ...row, trigger: { type: 'once', run_at: row.next_run_at }, hold_persisted: true });
    assert.doesNotMatch(heldOnce, / · ended|ended · history|later end|releasing the hold/);
    assert.match(heldOnce, /data-hold-id="origin-hold">Restore hold/);
});

test('a withdrawn series past its end says before any press that Restore only returns it to Finished', () => {
    const row = { ...standing, id: 'gone', kind: 'task', status: 'delete_pending', enabled: false,
        until: '2000-01-15T09:30:00+00:00', withdrawal: { restorable: true, work_in_flight: false, ended: true } };
    const html = scheduleRowHtml(row, false, 'UTC');
    assert.match(html, / · until <time[^>]*>15 Jan 2000 at 09:30<\/time> \(your time\) · withdrawn · ended<\/span>/);
    assert.match(html, /data-done="restored to Finished"[^>]*data-action="restore" data-history-only="1">Restore to Finished<\/button>/);
    assert.doesNotMatch(html, />Restore<|restorable/);
    assert.match(scheduleRowHtml({ ...row, withdrawal: { ...row.withdrawal, work_in_flight: true } }),
        /deletion pending · work in flight[\s\S]*>Restore to Finished</);
    // An exact hold still comes first: its release neither restores the withdrawal nor starts a run.
    const held = scheduleRowHtml({ ...row, relation: 'related', hold_persisted: true,
        followup_hold: { hold_id: 'h', reason: 'origin_stopped' }, withdrawal: { restorable: false, ended: true } });
    assert.match(held, /releasing the hold starts no new runs/);
    assert.match(held, /data-history-only="1" data-hold-id="h">Restore hold</);
    assert.doesNotMatch(held, /Restore to Finished/);
    const observed = scheduleRowHtml({ ...row, relation: 'related', hold_persisted: false,
        followup_hold: { hold_id: 'h', reason: 'origin_stopped' }, withdrawal: { restorable: false, ended: true } });
    assert.match(observed, /checked again if a later end is set/);
    assert.doesNotMatch(observed, /persistence pending|Restore hold|Restore to Finished|data-history-only/);
    // Without the server's word the offer reads as before: the browser's clock never decides that a series ended.
    const ordinary = scheduleRowHtml({ ...row, withdrawal: { restorable: true } });
    assert.match(ordinary, /withdrawn · restorable[\s\S]*>Restore</);
    assert.doesNotMatch(ordinary, /data-history-only/);
});

test('only bounded next runs name the offset of a repeated wall time', () => {
    const row = { ...standing, timezone: 'Europe/Berlin', status: 'active', until: '2099-10-25T05:00:00Z' };
    for (const [next_run_at, offset] of [['2099-10-25T00:30:00Z', 2], ['2099-10-25T01:30:00Z', 1]]) {
        const bounded = scheduleRowHtml({ ...row, next_run_at }, false, 'Asia/Tokyo');
        assert.ok(bounded.includes(` · next <time datetime="${next_run_at}" title="${next_run_at}">25 Oct at 02:30 (UTC+${offset})</time>`));
        const ordinary = scheduleRowHtml({ ...row, until: '', next_run_at }, false, 'Asia/Tokyo');
        assert.match(ordinary, / · next <time[^>]+>25 Oct at 02:30<\/time>/);
    }
});

test('an end the host cannot read is said as unreadable, never as no end', () => {
    for (const until of [null, false, 0, 'after lunch']) {
        const html = scheduleRowHtml({ ...standing, until, until_unreadable: true, status: 'consumed' });
        assert.match(html, / · until unreadable<\/span>/, String(until));
        assert.doesNotMatch(html, /no end|<time/);
    }
});

test('a bounded server-time reminder names both clocks and lets only the server offer Restore', () => {
    const row = { ...standing, kind: 'note', cadence: 'Daily at 09:00',
        until: '2099-01-15T06:30:00.500000+00:00', next_run_at: '2099-01-15T06:00:00Z' };
    const live = scheduleRowHtml(row, false, 'Asia/Tokyo');
    assert.match(live, /Reminder · Daily at 09:00 \(server time\) · until <time datetime="2099-01-15T06:30:00\.500000\+00:00" title="2099-01-15T06:30:00\.500000\+00:00">15 Jan 2099 at 15:30:00\.5<\/time> \(your time\) · next <time datetime="2099-01-15T06:00:00Z"[^>]*>15 Jan at 15:00<\/time> \(your time\) · active/);
    assert.match(live, />Disable<\/button>/);
    const withdrawn = { ...row, until: '2000-01-15T06:30:00.000001+00:00', status: 'delete_pending', enabled: false };
    for (const restorable of [true, false, 'true']) {
        const html = scheduleRowHtml({ ...withdrawn, withdrawal: { restorable } }, true, 'Asia/Tokyo');
        assert.equal(isRetainedSchedule({ ...withdrawn, withdrawal: { restorable } }), true);
        assert.equal(html.includes('data-action="restore">Restore<'), restorable === true);
        assert.doesNotMatch(html, / · next |ended · history|Its end has passed/);
    }
});

test('a recurring row\'s end keeps the exact boundary the server stored and the year of the zone it is shown in', () => {
    const base = { id: 'report', name: 'Status report', kind: 'task', timezone: 'Europe/Moscow', trigger: { type: 'cron', expr: '*/5 * * * *' },
        cadence: 'Every 5 minutes', relation: 'independent', status: 'active', enabled: true };
    const until = (value, extra = {}) => scheduleRowHtml({ ...base, ...extra, until: value }, false, 'America/New_York');
    // Seconds and fractions below the minute are the boundary itself: «until 13:00» would promise a run at 12:59:59.
    const fine = until('2098-07-15T09:59:59.999999+00:00');
    assert.match(fine, / · until <time datetime="2098-07-15T09:59:59\.999999\+00:00" title="2098-07-15T09:59:59\.999999\+00:00">15 Jul 2098 at 12:59:59\.999999<\/time> · active/);
    assert.match(until('2098-07-15T10:00:30+00:00'), />15 Jul 2098 at 13:00:30<\/time>/);
    assert.match(until('2098-07-15T10:00:00.5+00:00'), />15 Jul 2098 at 13:00:00\.5<\/time>/);
    assert.match(until('2098-07-15T10:00:00+00:00'), />15 Jul 2098 at 13:00<\/time>/, 'a whole minute reads as before');
    // The year follows the schedule's zone: late on 31 Dec UTC is already next year in Moscow, whoever is looking.
    const moscowYear = Number(new Date().toLocaleDateString('en-GB', { year: 'numeric', timeZone: 'Europe/Moscow' }));
    assert.match(until(`${moscowYear}-12-31T21:30:00+00:00`), new RegExp(`>1 Jan ${moscowYear + 1} at 00:30<\\/time>`));
    assert.match(until(`${moscowYear}-06-15T09:00:00+00:00`), />15 Jun at 12:00<\/time>/);
    assert.match(until(`${moscowYear - 1}-06-15T09:00:00+00:00`, { status: 'consumed', enabled: false, completed_at: `${moscowYear - 1}-06-15T08:59:30Z` }),
        new RegExp(`>15 Jun ${moscowYear - 1} at 12:00<\\/time><\\/span>`));
    // One-time rows and endless series are untouched.
    assert.doesNotMatch(scheduleRowHtml({ ...base, trigger: { type: 'once', run_at: '2098-07-15T10:00:00Z' } }), /until|no end/);
    assert.match(scheduleRowHtml(base), / · no end · active/);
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
        assert.match(scheduleRowHtml({ ...row, author, status: 'active' }, false, 'UTC'), /<span class="activity-sub">Task · Daily at 09:00 · no end · next .* · active<\/span>/);
    }
    const own = { ...row, author: 'own' };
    assert.match(scheduleRowHtml({ ...own, status: 'active' }, false, 'UTC'), /Ouroboros's task · Daily at 09:00 · no end · next .* · active<\/span>/);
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
    assert.match(due, / · due <time[^>]*>1 Jan at 09:00<\/time> · waiting · until Consciousness is on/);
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

test('names, ids, reasons and addresses of a schedule or a kept service never reach the translator; the words beside them do', (t) => {
    const page = overlayPage(t);
    const schedule = { ...standing, kind: 'task', display_name: 'Settings', timezone: 'Asia/Tokyo', cadence: 'Daily at 09:00', skill: 'quill-skill',
        destination: { project_id: 'quill-room', chat_id: 4 }, billing_group: { billing_group_id: 'quill-7f3a', billing_group_limit_usd: 5 },
        waiting_detail: { reason: 'workspace_unusable', detail: '/Users/quill is gone' }, followup_hold: { reason: 'origin_stopped', detail: 'Quill paused it' },
        previous_run_open: { task_id: 'quill-81c2' }, last_error: 'Quill: 503', outcome: { state: 'completed', quiet: true, line: 'Settings' },
        withdrawal: { by: 'quill', reason: 'Quill asked', at: '2027-01-15T10:00:00Z' } };
    const service = { name: 'Settings', launch_id: 'l1', state: 'running', task_title: 'Quill banner', since: '2020-01-02T10:00:00Z', address: 'quill.local:6006' };
    const said = [keptStopConfirmBody('quill-web'), keptStopToast({ outcome: 'stopped', outputs: { state: 'incomplete', detail: 'quill.txt' } }, 'quill-web')[0],
        keptStopToast({ outcome: 'not_confirmed' }, 'quill-web')[0], scheduleOutcomeToast('restore', { changed: false, detail: 'Quill holds it' }, { word: 'включить' })[0]];
    const root = page.draw(scheduleRowHtml(schedule, true, 'Europe/Moscow') + keptServiceRowHtml(service) + said.map((words) => `<p>${words}</p>`).join(''));
    assert.deepEqual(root.querySelectorAll('.activity-name').map((name) => name.textContent), ['Settings', 'Settings'], 'a thing may be called Settings');
    assert.equal(root.querySelector('[data-act="kept-stop"]').getAttribute('aria-label'), 'Stop Settings');
    assert.match(root.textContent, /last run: ran · no message · Settings/);
    const asked = page.asked();
    assert.deepEqual(asked.filter((key) => /quill|Settings|Tokyo|включить|\d+ Jan\b/i.test(key)), []);
    for (const words of ['Disable', 'waiting: workspace_unusable: {detail}', 'project {id}', 'work {id}', 'from skill {skill}', 'by {who}', 'previous run still open: {task}',
        'last error: {error}', 'last run: {state}', 'from {task}', 'since {when}', 'Stop {name}', '{name} is not confirmed stopped: {detail}.', 'some processes may still run',
        'Schedule {action} did not change anything: {detail}']) assert.ok(asked.includes(words), words);
});
