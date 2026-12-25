import assert from 'node:assert/strict';
import test from 'node:test';

// An answered root whose late work remains: its upkeep (which the owner's Pause ends at
// once, nothing saved) or a late review the Pause deferred. The delivered answer owns the
// card's chip; the late work states itself beside it, and the Activity census row offers
// Resume only while a deferred review waits.
globalThis.document = globalThis.document || { createElement: () => ({}) };
const { isTerminalTaskDetail, summarizeChatLiveEvent, taskDoneIsTerminal } = await import('../modules/log_events.js');
const { desiredLiveCardPhase } = await import('../modules/task_phase_chip.js');
const { liveActivityRowHtml } = await import('../modules/activity.js');

test('open upkeep keeps the answered card open; the Pause cutting it settles the card', () => {
    // `paused` is an earlier version's saved Pause: open until the maintenance pass ends it.
    for (const post_task_synthesis of ['pending_once', 'running', 'paused']) {
        for (const status of ['completed', 'failed']) {
            const record = { type: 'task_done', status, root_phase_checkpoint: { post_task_synthesis } };
            assert.equal(isTerminalTaskDetail(record), false, `${status}/${post_task_synthesis}`);
            assert.equal(taskDoneIsTerminal(record), false, `${status}/${post_task_synthesis}`);
            assert.equal(summarizeChatLiveEvent(record).observedOutcome, status === 'failed' ? 'cancelled' : 'done');
        }
    }
    // A late outcome of work still open revises the card's facts and ends nothing.
    const late = (post_task_synthesis) => summarizeChatLiveEvent({ type: 'task_outcome_updated', task_id: 't',
        current_outcome: { status: 'completed', root_phase_checkpoint: { post_task_synthesis } } });
    assert.equal(late('running').terminal, false);
    assert.equal(late('completed').terminal, true);
    // The Pause ends the upkeep `degraded` with its skip disclosed: the card closes like any settled phase.
    for (const post_task_synthesis of ['completed', 'degraded']) {
        assert.equal(isTerminalTaskDetail({ status: 'completed', root_phase_checkpoint: { post_task_synthesis } }), true);
    }
});

test('the outcome owns the chip and the late work is its quieter second fact', () => {
    const card = { finalizingHold: true, observedOutcome: 'done' };
    assert.deepEqual(desiredLiveCardPhase(card), {
        phase: 'done', text: 'Done', className: 'chat-live-phase done', secondary: 'Finalizing…',
        mark: 'none', tone: 'ok', owner: false, outcome: 'done' });
    // While the Pause ends the upkeep.
    assert.equal(desiredLiveCardPhase({ ...card, parkedPhase: 'budget_pausing' }).secondary, 'Pausing…');
    // A late review the Pause deferred waits for Resume beside the delivered answer.
    const paused = desiredLiveCardPhase({ ...card, parkedPhase: 'budget_paused' });
    assert.equal(paused.text, 'Done', 'the delivered answer stays Done');
    assert.equal(paused.secondary, 'Paused');
    assert.equal(desiredLiveCardPhase({ finalizingHold: true }).text, 'Finalizing…');
    // Terminal truth still wins once the late work settled.
    assert.equal(desiredLiveCardPhase({ ...card, parkedPhase: 'budget_paused', finished: true }, 'done').text, 'Done');
});

test('the census-only Activity row offers Resume only while deferred late work waits', () => {
    const now = 1_700_000_100_000;
    const paused = liveActivityRowHtml({ activity_id: 'late-root', kind: 'managed_task', phase: 'budget_paused',
        started_at: 1_700_000_000 }, now);
    assert.match(paused, /data-act="task-control" data-id="late-root" data-root="1" data-budget-paused="1"/);
    // The row says its state in the chip's words, never the census code.
    assert.match(paused, /<span data-i18n-skip>Paused<\/span><span data-i18n-skip> · 2 min<\/span>/, 'a running time reads in words, never as 100s');
    assert.doesNotMatch(paused, /budget_paused ·/);
    const pausing = liveActivityRowHtml({ activity_id: 'late-root', kind: 'managed_task', phase: 'budget_pausing' }, now);
    assert.doesNotMatch(pausing, /data-budget-paused/, 'the Pause is still ending sent work: Stop only, no Resume');
    assert.match(pausing, /data-root="1"/);
});

test('an answered root names its work and that only the work after the answer remains', () => {
    const row = (phase, late_work) => liveActivityRowHtml({ activity_id: 'late-root', kind: 'direct_chat', phase,
        started_at: 0, late_work }, 1_700_000_100_000);
    const pausing = row('budget_pausing', { title: 'Audit <the> release', answered_at: '2026-10-13T21:11:55Z' });
    // Its title is the task's own name: authored words the page's translation never takes.
    assert.match(pausing, /<span class="ui-row-title activity-name" data-i18n-authored>Audit &lt;the&gt; release<\/span>/);
    assert.match(pausing, /Remaining work pausing · answer delivered <time datetime="2026-10-13T21:11:55.000Z"[^>]*>[^<]+<\/time>/);
    assert.doesNotMatch(pausing, /Direct turn|budget_pausing|data-budget-paused/);
    const running = row('finalizing', { title: 'Audit', answered_at: 'not a time' });
    assert.match(running, /Remaining work running · answer delivered<\/span>/, 'an unknown answer time is omitted');
    const deferred = row('budget_paused', {});
    assert.match(deferred, /<span class="ui-row-title activity-name">Answered task<\/span>/);
    assert.match(deferred, /Remaining work paused · answer delivered/);
    assert.match(deferred, /data-budget-paused="1"/, 'a deferred late review keeps the shared Resume');
    // A continuation of a work nobody named is said so in every phase, its work by its typed facts (owner 27.11.2026,
    // #4368 item 5), never by the work's id; an ordinary answered root keeps its own name.
    const unnamed = { work_id: 'aa5649a9', name: 'aa5649a9', episode: { task_id: 'aa5649a9-c1', live: true }, activity: 'working',
        transition: 'none', confirmed: true, because: [], tails: [], controls: [] };
    for (const phase of ['working', 'finalizing', 'budget_paused']) {
        const continued = liveActivityRowHtml({ activity_id: 'aa5649a9-c1', kind: 'managed_task', phase, started_at: 0,
            late_work: { title: 'Continue: aa5649a9', answered_at: '' } }, 1_700_000_100_000, null, false, unnamed);
        assert.match(continued, /activity-name" data-i18n-authored>Continued task, not named yet<\/span>/, phase);
        assert.doesNotMatch(continued, />aa5649a9</, phase);
    }
    // Positive control: a live direct turn without late work keeps its plain census line, in the chip's word.
    assert.match(liveActivityRowHtml({ activity_id: 'turn', kind: 'direct_chat', phase: 'working', started_at: 0 }),
        /<span class="ui-row-title activity-name">Direct turn<\/span>\s*<span class="ui-row-meta activity-sub"><span class="status-mark activity-mark"[^>]*>(?:<i><\/i>){3}<\/span><span data-i18n-skip>Working<\/span><\/span>/);
});

test('Resume of deferred late work says it continues in place, never that it returns to the queue', async () => {
    const { resumeTaskAction } = await import('../modules/task_control_menu.js');
    const toasts = [];
    const toast = (message, tone) => toasts.push([message, tone]);
    await resumeTaskAction('late-root', { resume: async () => ({ ok: true, late_phase: 'resumed' }), toast });
    await resumeTaskAction('loop-root', { resume: async () => ({ ok: true, exact_continuation: true }), toast });
    assert.deepEqual(toasts, [
        ['Resuming: the work left after the delivered answer continues.', 'info'],
        ['Resuming: the task returns to the queue.', 'info'],
    ]);
});
