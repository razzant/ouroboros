import assert from 'node:assert/strict';
import test from 'node:test';

// The watch rows of Activity › Scheduled, from synthetic `/api/schedules` rows; the rendered page is the browser lane's.
globalThis.document = globalThis.document || { createElement: () => ({}) };
const { initActivity, isRetainedSchedule, scheduleRowHtml } = await import('../modules/activity.js');
const { applyPayload, flushMisses, setMissTransport } = await import('../modules/i18n.js');
const { setup } = await import('./dashboard_dom_fixture.js');

const CHECKED = '2020-01-15T09:00:00Z';
const TRIGGERED = '2020-01-14T18:00:00Z';
const NEXT = '2099-01-15T09:15:00Z';
const DUE = '2099-01-15T10:00:00Z';

// `check` overrides the watch's last check (`watch_status`); every other field is the schedule row's own.
const watch = ({ trigger = {}, check = {}, ...row } = {}) => ({
    id: 'w-ci', name: 'CI watch', kind: 'task', author: 'own', status: 'active', enabled: true, relation: 'independent',
    task: { text: 'Look at the failed run and report' },
    trigger: { type: 'watch', tool: 'mcp_ci__get_run', mode: 'change', interval_minutes: 15, max_runs: 0,
        label: 'The CI result on main', path: ['runs', 0, 'conclusion'], ...trigger },
    watch_status: { state: 'ready', last_checked_at: CHECKED, last_success_at: CHECKED, next_check_at: NEXT,
        runs: 0, reason: '', ...check },
    ...row,
});

// What a reader sees of markup: each instant as its own UTC value, so no assertion depends on the machine's zone.
const plain = (html) => html.replace(/<time datetime="([^"]*)"[^>]*>[^<]*<\/time>/g, '[$1]').replace(/<[^>]+>/g, '')
    .replace(/&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ').trim();
const lines = (html) => html.split('activity-lines">')[1].split('</div>')[0]
    .split(/(?=<span class="activity-sub)/).map(plain).filter(Boolean);
const facts = (html) => plain(html.split('<p class="activity-facts">')[1].split('</p>')[0]);
// The facts a line must carry, each asserted on its own: wording and order may change, a lost fact fails.
const carries = (line, ...fragments) => {
    for (const fragment of fragments) {
        assert.ok(String(line).includes(fragment), `${JSON.stringify(String(line))} lacks ${JSON.stringify(fragment)}`);
    }
};

test('a watch says what it watches, how often it checks, how many tasks it may trigger and what comes next', () => {
    const html = scheduleRowHtml(watch({ check: { due_at: DUE } }));
    const [condition, summary, check] = lines(html);
    assert.equal(condition, 'The CI result on main');
    carries(summary, "Ouroboros's watch", 'checks every 15 min', 'when the field changes', 'matches grouped',
        'no task limit', '0 triggered', 'active');
    carries(check, `checked [${CHECKED}]`, `next check [${NEXT}]`, `task due [${DUE}]`);
    assert.match(html, /<span class="activity-sub" data-i18n-authored>The CI result on main<\/span>/);
    // The tool, the field and the advice are Details facts; the same controls as every schedule, no cron to show.
    carries(facts(html), 'source tool mcp_ci__get_run', 'field runs[0].conclusion',
        'Disable pauses this watch', 'relation independent');
    assert.match(html, /data-act="schedule-toggle" data-id="w-ci" data-action="disable">Disable</);
    assert.match(html, /data-act="schedule-delete" data-id="w-ci" data-note="">Delete</);
    assert.doesNotMatch(html, /cron|server time zone|ui-status/);
    // Its own words say the condition once.
    assert.doesNotMatch(scheduleRowHtml(watch({ display_name: 'The CI result on main.' })), /data-i18n-authored>The CI result on main<\/span><span/);
});

test('each mode and limit is said without promising a start, and a watch always starts a task', () => {
    for (const [trigger, check, fragments] of [
        [{ mode: 'equals', max_runs: 1, interval_minutes: 90 }, {},
            ['checks every 90 min', 'when it reaches the chosen value', '1 task max', '0 triggered']],
        [{ mode: 'key', max_runs: 5 }, { runs: 2 }, ['checks every 15 min', 'for new items', '5 tasks max', '2 triggered']],
        [{ mode: 'windows', interval_minutes: 1440 }, { runs: 3 },
            ['regular interval 1 d', 'when a window opens', 'until the window limit', '3 triggered']],
        // Whole hours read as a span; any other interval keeps its exact minutes.
        [{ interval_minutes: 1441 }, {}, ['checks every 1441 min', 'when the field changes', 'no task limit']],
        // A missing count is not zero.
        [{ max_runs: 1 }, { runs: undefined }, ['checks every 15 min', '1 task max']],
        // What the row does not carry is said as such; an unknown mode is not guessed.
        [{ mode: 'vibes', max_runs: undefined, interval_minutes: 0 }, { runs: undefined },
            ['check interval not reported', 'matches grouped', 'task limit not reported', 'active']],
    ]) {
        const line = lines(scheduleRowHtml(watch({ trigger, check })))[1];
        carries(line, ...fragments);
        // A missing count is not zero: only the cases that removed `runs` say no count at all.
        if (Object.hasOwn(check, 'runs') && check.runs === undefined) {
            assert.doesNotMatch(line, /triggered/, JSON.stringify([trigger, check]));
        }
        if (trigger.mode === 'vibes') assert.doesNotMatch(line, /when |window opens|for new items/, 'an unknown mode is not guessed');
    }
    const ownerLine = lines(scheduleRowHtml(watch({ author: 'owner' })))[1];
    carries(ownerLine, 'Watch', 'checks every 15 min', 'no task limit', '0 triggered');
    assert.doesNotMatch(ownerLine, /Ouroboros/, "the owner's watch is not Ouroboros's");
    assert.match(scheduleRowHtml(watch({ kind: 'note' })), /data-act="schedule-delete" data-id="w-ci" data-note="1">Delete</);
    const noteFacts = facts(scheduleRowHtml(watch({ kind: 'note', author: 'owner', trigger: { path: [] } })));
    carries(noteFacts, 'source tool mcp_ci__get_run', 'Your assignment', 'relation independent');
    assert.doesNotMatch(noteFacts, /field /);
});

test('a watch is work whatever kind an old row names: its limit, count and due time are a task\'s', () => {
    for (const kind of ['note', 'notify']) {
        const html = scheduleRowHtml(watch({ kind, check: { due_at: DUE, window_limit: 8, windows_used: 2 } }));
        carries(lines(html)[1], "Ouroboros's watch", 'no task limit', '0 triggered');
        carries(lines(html)[2], `checked [${CHECKED}]`, `next check [${NEXT}]`, `task due [${DUE}]`);
        assert.doesNotMatch(lines(html)[1] + lines(html)[2], /windows used/, kind);
        assert.doesNotMatch(html, /reminder/i, kind);
    }
});

test('time windows count the windows a task has started beside its tasks, in Details only', () => {
    const row = (trigger, check) => scheduleRowHtml(watch({ trigger: { mode: 'windows', ...trigger }, check }));
    const record = facts(row({}, { window_limit: 1024, windows_used: 3 }));
    carries(record, '3 of 1024 windows used', 'the watch ends at this limit', 'Extra checks near');
    assert.doesNotMatch(lines(row({}, { window_limit: 1024, windows_used: 3 })).join('\\n'), /windows used/);
    // One number without the other, a zero capacity or a non-number says nothing; another mode has no window record.
    for (const [trigger, check] of [[{}, {}], [{}, { window_limit: 1024 }], [{}, { windows_used: 0 }],
        [{}, { window_limit: 0, windows_used: 0 }], [{}, { window_limit: '1024', windows_used: 3 }],
        [{ mode: 'change' }, { window_limit: 1024, windows_used: 3 }]]) {
        assert.doesNotMatch(facts(row(trigger, check)), /windows used/, JSON.stringify([trigger, check]));
    }
});

test('a window watch shows the regular interval and puts extra check frequency in Details only', () => {
    const html = scheduleRowHtml(watch({ trigger: { mode: 'windows', interval_minutes: 60 } }));
    assert.match(lines(html)[1], /regular interval 1 h · when a window opens/);
    assert.doesNotMatch(lines(html).join('\n'), /checks every|30 seconds/);
    carries(facts(html), '30 seconds');
    const disabled = scheduleRowHtml(watch({ trigger: { mode: 'windows' }, status: 'disabled', enabled: false }));
    assert.match(lines(disabled)[1], /regular interval 15 min/);
    assert.doesNotMatch(disabled, /next check|Disable pauses/);
    assert.doesNotMatch(facts(scheduleRowHtml(watch())), /30 seconds/);
});

test('the watched field reads as one unambiguous path; an empty or unexpected one is not drawn', () => {
    const field = (path) => facts(scheduleRowHtml(watch({ trigger: { path } }))).match(/ · field (.*?) · Disable/)?.[1];
    assert.equal(field(['items', 0, 'a.b', '0', 'x y', -1]), 'items[0]["a.b"]["0"]["x y"][-1]');
    assert.equal(field([0, 'id']), '[0].id');
    assert.equal(field(['a', 'b']), 'a.b');
    assert.equal(field(['a.b']), '["a.b"]');
    for (const path of [[], undefined, 'run.conclusion', ['data', { token: 'x' }]]) {
        assert.equal(field(path), undefined, JSON.stringify(path));
    }
});

test('a failed check is never shown as current: why, the last good read and only a last known task time', () => {
    const failed = { state: 'unavailable', last_checked_at: '2020-01-15T11:00:00Z', reason: 'The source did not answer', due_at: DUE };
    const html = scheduleRowHtml(watch({ check: failed }));
    carries(lines(html)[2], 'last check failed: The source did not answer', `last good check [${CHECKED}]`,
        `next try [${NEXT}]`, `last known task time [${DUE}]`);
    assert.match(html, /data-tone="warn"[^>]*>last check failed/);
    assert.doesNotMatch(html, /next check|task due|checked \[/);
    const bare = lines(scheduleRowHtml(watch({ check: { ...failed, last_success_at: undefined, next_check_at: undefined, due_at: undefined } })))[2];
    carries(bare, 'last check failed: The source did not answer', 'no successful check yet');
    assert.doesNotMatch(bare, /last good check|next try|task time/);
    // Switched off, held, waiting or withdrawn, it promises nothing: no next check, task time, first check, pending
    // check or Disable advice, and the interval is only how it is set up.
    const unread = { state: 'pending', last_checked_at: undefined, last_success_at: undefined, due_at: DUE };
    for (const off of [{ status: 'disabled', enabled: false }, { status: 'held', followup_hold: { reason: 'origin_stopped' } },
        { status: 'waiting', own_time_wait: 'off' }, { status: 'waiting', followup_wait: 'origin_owner_paused' },
        { status: 'waiting', waiting_detail: { reason: 'capacity' } }, { waiting_detail: { reason: 'missing_folder' } },
        { status: 'delete_pending', withdrawal: { restorable: true } }]) {
        const why = JSON.stringify(off);
        const idle = scheduleRowHtml(watch({ ...off, check: { due_at: DUE } }));
        carries(lines(idle)[1], "Ouroboros's watch", 'every 15 min', 'when the field changes', 'no task limit', '0 triggered');
        assert.doesNotMatch(lines(idle)[1], /checks every/, why);
        assert.doesNotMatch(idle, /next check|task due|task time|check due|Disable pauses|check pending/, why);
        assert.doesNotMatch(scheduleRowHtml(watch({ ...off, check: unread })), /first check pending|next check|task due|task time/, why);
        const stale = scheduleRowHtml(watch({ ...off, check: failed }));
        assert.doesNotMatch(stale, /next try|task time|ui-status/, why);
        assert.match(stale, /last check failed: The source did not answer/, why);
    }
    assert.match(scheduleRowHtml(watch({ status: 'disabled', enabled: false })), /data-action="restore">Enable</);
});

test('a first check, an overdue one and an unreported state claim no more than they know', () => {
    const pending = watch({ check: { state: 'pending', last_checked_at: undefined, last_success_at: undefined } });
    carries(lines(scheduleRowHtml(pending))[2], 'first check pending', `next check [${NEXT}]`);
    const overdue = lines(scheduleRowHtml(watch({ check: { next_check_at: TRIGGERED } })))[2];
    carries(overdue, `checked [${CHECKED}]`, `check due [${TRIGGERED}]`);
    assert.doesNotMatch(overdue, /next check/);
    // In a state this page does not know, a task time is only the last one known.
    for (const state of ['mystery', undefined]) {
        const line = lines(scheduleRowHtml(watch({ check: { state, next_check_at: undefined, due_at: DUE } })))[2];
        carries(line, 'check state not reported', `checked [${CHECKED}]`, `last known task time [${DUE}]`);
        assert.doesNotMatch(line, /task due/);
    }
    assert.equal(lines(scheduleRowHtml({ ...watch(), watch_status: undefined }))[2], 'check state not reported');
});

test('an ended watch or one at its limit is history: no consumed once, already fired or Enable', () => {
    for (const [state, kind, max, runs, count, word] of [
        ['ended', 'task', 1, 0, ['1 task max', '0 triggered'], 'ended'],
        ['ended', 'task', 0, 4, ['no task limit', '4 triggered'], 'ended'],
        ['limit-reached', 'task', 3, 3, ['3 tasks max', '3 triggered'], 'task limit reached'],
    ]) {
        const row = watch({ kind, status: 'consumed', enabled: false, completed_at: TRIGGERED, trigger: { max_runs: max },
            watch_status: { state, runs, last_checked_at: CHECKED, next_check_at: NEXT, due_at: DUE, reason: '' } });
        assert.equal(isRetainedSchedule(row), true);
        const html = scheduleRowHtml(row);
        carries(lines(html)[1], "Ouroboros's watch", 'every 15 min', 'when the field changes', ...count, word);
        assert.doesNotMatch(lines(html)[1], /checks every/, state);
        assert.equal(lines(html)[2], `checked [${CHECKED}]`, state);
        assert.match(html, /<span class="activity-tag"><span data-i18n-skip>finished · history<\/span><\/span>/);
        assert.doesNotMatch(html, /consumed|already fired|checks every|data-act="schedule-toggle"|Disable pauses|next check|task due/);
        assert.match(html, /data-act="schedule-delete"/);
    }
    // A one-shot still says it fired.
    assert.match(scheduleRowHtml({ id: 'o', trigger: { type: 'once' }, status: 'consumed', completed_at: TRIGGERED }), /already fired/);
});

test('a limit-reached watch says which limit: its task cap, or the memory of started windows', () => {
    const consumed = (trigger, check) => scheduleRowHtml(watch({ status: 'consumed', enabled: false, completed_at: TRIGGERED,
        trigger: { interval_minutes: 15, ...trigger },
        watch_status: { state: 'limit-reached', runs: 0, last_checked_at: CHECKED, reason: '', ...check } }));
    // Windows mode with its memory full: it ends at the window limit whatever max_runs says.
    const full = consumed({ mode: 'windows', max_runs: 0 }, { runs: 4, window_limit: 1024, windows_used: 1024 });
    carries(lines(full)[1], 'window limit reached', 'until the window limit', '4 triggered');
    assert.doesNotMatch(lines(full)[1], /task limit reached/);
    carries(facts(full), '1024 of 1024 windows used');
    // Windows mode at its task cap is still the task limit; one number without the other leaves that word too.
    for (const check of [{ window_limit: 1024, windows_used: 3 }, { window_limit: 1024 }, { windows_used: 1024 }, {}]) {
        const line = lines(consumed({ mode: 'windows', max_runs: 2 }, { runs: 2, ...check }))[1];
        carries(line, 'task limit reached', '2 tasks max');
        assert.doesNotMatch(line, /window limit reached/, JSON.stringify(check));
    }
    // A watch that is not in windows mode keeps the task limit word.
    carries(lines(consumed({ mode: 'change', max_runs: 2 }, { runs: 2 }))[1], 'task limit reached');
});

test('a stale read awaiting a fresh check promises no old next check or task due: only the last known times stand', () => {
    // The host projects a stale observation as pending (an interval edit, a switch or a restart): the reader checks
    // at once, so a stored next check or task time is history, not a promise, and the row says so.
    const stale = scheduleRowHtml(watch({ check: { state: 'pending', last_checked_at: CHECKED, last_success_at: CHECKED,
        next_check_at: NEXT, due_at: DUE } }));
    const line = lines(stale)[2];
    carries(line, 'check pending', `last known check [${CHECKED}]`, `last known task time [${DUE}]`);
    assert.doesNotMatch(line, /first check pending|next check|task due/, 'the old times are not promised');
    // The host sends no next check and no due time while stale; the row still says the fresh check is owed.
    const bare = lines(scheduleRowHtml(watch({ check: { state: 'pending', last_checked_at: CHECKED,
        last_success_at: CHECKED, next_check_at: undefined } })))[2];
    carries(bare, 'check pending', `last known check [${CHECKED}]`);
    assert.doesNotMatch(bare, /next check|task due|task time|first check/);
    // A watch that was never checked keeps its first-check words and the next check the host set for it.
    const first = lines(scheduleRowHtml(watch({ check: { state: 'pending', last_checked_at: undefined,
        last_success_at: undefined } })))[2];
    carries(first, 'first check pending', `next check [${NEXT}]`);
    assert.doesNotMatch(first, /last known/);
    // Held or switched off, a pending row promises nothing and shows the check as the last known fact only.
    const held = scheduleRowHtml(watch({ status: 'disabled', enabled: false,
        check: { state: 'pending', last_checked_at: CHECKED, last_success_at: CHECKED } }));
    assert.doesNotMatch(held, /check pending|first check pending|next check|task due/);
    carries(lines(held)[2], `checked [${CHECKED}]`);
});

test('the previous result, the last trigger and the next check stay distinct, and a reason is said once', () => {
    const check = { runs: 1, last_triggered_at: TRIGGERED };
    carries(lines(scheduleRowHtml(watch({ check })))[2], `checked [${CHECKED}]`, `last triggered [${TRIGGERED}]`, `next check [${NEXT}]`);
    const ran = lines(scheduleRowHtml(watch({ check, outcome: { task_id: 't1', state: 'completed', ended_at: '2020-01-14T18:05:00Z' } })));
    carries(ran[2], `checked [${CHECKED}]`, `next check [${NEXT}]`);
    assert.doesNotMatch(ran[2], /last triggered/, 'the run line carries the time it ran');
    carries(ran[3], 'last run: completed', '[2020-01-14T18:05:00Z]');
    const reason = 'The source did not answer';
    const failed = scheduleRowHtml(watch({ check: { state: 'unavailable', reason }, last_error: reason }));
    assert.equal(failed.split(reason).length, 2, 'said once');
    assert.match(scheduleRowHtml(watch({ check: { state: 'unavailable', reason }, last_error: 'Not queued' })),
        /last error: Not queued/);
});

test('only the public watch fields are drawn, escaped, and the codes wait in Details', () => {
    const secret = 'sk-never-shown';
    const html = scheduleRowHtml(watch({
        trigger: { label: '<img onerror=x>', tool: 'mcp_<tool>', path: ['a', 'b"<c>'], args: { key: secret }, binding: secret, value: secret },
        check: { state: 'unavailable', reason: '<script>', value: secret, result: secret, arguments: secret },
        binding: secret,
    }));
    assert.doesNotMatch(html, new RegExp(secret));
    assert.doesNotMatch(html, /<img|<script|<c>|mcp_<tool>/);
    const [meta, details] = html.split('activity-row-actions');
    assert.doesNotMatch(meta, /mcp_|&lt;c&gt;/, 'the tool and field are Details facts, not the main line');
    assert.match(details, /source tool mcp_&lt;tool&gt; · field a\[/);
    assert.ok(facts(html).includes('field a["b\\"<c>"]'), facts(html));
    assert.match(html, /data-i18n-authored>&lt;img onerror=x&gt;<\/span>/);
});

test('a schedule in another zone names it beside its watch times', () => {
    const row = watch({ timezone: 'Asia/Tokyo' });
    assert.ok(lines(scheduleRowHtml(row, false, 'Europe/Moscow'))[2].endsWith(`next check [${NEXT}] (Asia/Tokyo)`));
    assert.ok(lines(scheduleRowHtml(row, false, 'Asia/Tokyo'))[2].endsWith(`next check [${NEXT}]`));
    assert.match(facts(scheduleRowHtml(row)), /time zone Asia\/Tokyo/);
});

test('a chosen language reaches every watch word, and no reason, tool, field or label is sent to translate', async (t) => {
    const take = (payload) => {
        const page = globalThis.document;
        globalThis.document = undefined;
        try { applyPayload(payload); } finally { globalThis.document = page; }
    };
    const sent = [];
    setMissTransport(({ items }) => { sent.push(...items); });
    t.after(() => take({ language: '', english: true, entries: {} }));
    take({ language: 'ru', english: false, revision: 1, entries: {
        'checks every {interval}': { text: 'проверяет раз в {interval}' },
        'last check failed: {reason}': { text: 'проверка не удалась: {reason}' },
    } });
    const reason = 'Adapter ValueError: bad cursor 4411';
    const html = scheduleRowHtml(watch({ check: { state: 'unavailable', reason } }));
    scheduleRowHtml(watch({ status: 'consumed', enabled: false, check: { state: 'ended', reason } }));
    assert.match(html, /проверяет раз в 15 min/);
    assert.match(html, /проверка не удалась: Adapter ValueError: bad cursor 4411/);
    // The overlay is kept off them too.
    assert.match(html, /<span class="activity-sub ui-status" data-tone="warn" data-i18n-skip>проверка не удалась/);
    assert.match(html, /<span data-i18n-skip>source tool mcp_ci__get_run · field runs\[0\]\.conclusion · /);
    assert.match(html, /data-i18n-authored>The CI result on main</);
    await flushMisses();
    const asked = sent.map(({ key }) => key);
    for (const key of ['every {interval}', 'when the field changes', 'matches grouped', 'no task limit', '{n} triggered', 'last good check {time}',
        'next try {time}', 'source tool {tool}', 'field {path}']) assert.ok(asked.includes(key), key);
    assert.doesNotMatch(JSON.stringify(sent), /ValueError|4411|mcp_ci|runs\[0\]|conclusion|CI result/);
});

test('a new read rewrites only what changed: the open Details and the focused control stay', async (t) => {
    let activity;
    t.after(() => activity?.destroy());
    const { mount, routes, ws, document } = setup(t);
    const response = (data) => ({ ok: true, status: 200, json: async () => data });
    let rows = [watch()];
    routes.set('/api/tasks?queue_only=1', response({ queue: { running: [], pending: [] } }));
    routes.set('/api/state', response({ bg_consciousness_enabled: true, active_chat_activities: [],
        active_chat_activities_complete: true, works: [], works_complete: true }));
    routes.set('/api/services/kept', response({ services: [], complete: true }));
    routes.set('/api/schedules', () => response({ tasks: rows }));
    activity = initActivity({ mount, ws });
    await activity.refresh();
    const row = () => mount.querySelector('[data-row-key="schedule:w-ci"]');
    const first = row(), details = first.querySelector('details'), disable = first.querySelector('[data-act="schedule-toggle"]');
    details.setAttribute('open', '');
    disable.focus();
    rows = [watch({ check: { state: 'unavailable', reason: 'The source did not answer', next_check_at: DUE } })];
    await activity.refresh();
    assert.equal(row(), first, 'the same row');
    assert.equal(row().querySelector('details'), details);
    assert.ok(details.hasAttribute('open'), 'the reader opened it');
    assert.equal(document.activeElement, disable);
    assert.equal(row().querySelector('.ui-status').getAttribute('data-tone'), 'warn');
    assert.match(row().querySelector('.ui-status').textContent, /last check failed: The source did not answer/);
});
