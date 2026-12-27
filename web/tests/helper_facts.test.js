// The time, the tokens and the price at the head of a helper's own card: at work, after its end and after a reload (helper_facts.js).
import assert from 'node:assert/strict';
import test from 'node:test';

import { noteEnd, noteRun, runWords } from '../modules/helper_facts.js';
import { at, epoch, helperRoom, lineage, member, rootRow } from './helpers/helper_room.js';

const kid = (extra = {}) => ({ groupId: 'kid', isSubagent: true, items: [], root: { dataset: {} }, ...extra });
const money = (extra = {}) => ({ scope: 'own', tracked_amount: 4.1, has_unpriced: false, tracked_final: true, accounting_open: false, has_rows: true, ...extra });
const working = (extra = {}) => member('working', { started_at: 1000, task_attempt: 1, ...extra });
const ended = (extra = {}) => ({ task_id: 'kid', status: 'completed', task_attempt: 1, started_at: '2026-12-26T09:00:00Z',
    terminal_time: { v: 1, occurred_at: '2026-12-26T09:36:00Z', source: 'executor_terminal' }, prompt_tokens: 1_100_000, completion_tokens: 90_000,
    cost_presentation: money(), cost_final: true, cost_accounting_status: 'available', ...extra });

test('a helper at work says how long, how many tokens and how much, the time going on with every paint', () => {
    const record = kid();
    noteRun(record, working({ usage: { total_tokens: 1_200_000, cost_presentation: money() } }), 1000);
    assert.deepEqual(runWords(record, 1000 + 36 * 60), ['36 min', '1.2M tokens', '$4.10']);
    assert.deepEqual(runWords(record, 1000 + 72 * 60), ['1 h 12 min', '1.2M tokens', '$4.10']);
    for (const [carrier, words] of [[money({ tracked_final: false, accounting_open: true }), 'up to $4.10'], [money({ has_unpriced: true }), 'Tracked: $4.10']]) {
        noteRun(record, working({ usage: { cost_presentation: carrier } }), 1000);
        assert.deepEqual(runWords(record, 1060), ['1 min', words]);
    }
});

test('what nobody stated is missing, never a 0: no queue time, no tokens of an open session, no words without an amount', () => {
    const record = kid();
    assert.deepEqual(runWords(record), []);
    noteRun(record, member('queued', { queue_attempt: 1 }), 1000);
    assert.deepEqual(runWords(record, 9000), [], 'a queued helper has not worked');
    noteRun(record, working(), 1000);
    assert.deepEqual(runWords(record, 1060), ['1 min'], 'an older server states no usage');
    for (const cost_presentation of [money({ has_rows: false, tracked_amount: null, accounting_open: true }), money({ tracked_amount: null, accounting_open: true, has_unpriced: true }), null]) {
        noteRun(record, working({ usage: { total_tokens: 0, cost_presentation } }), 1000);
        assert.deepEqual(runWords(record, 1060), ['1 min']);
    }
});

test('a body that no longer confirms the helper stops its clock; another attempt starts its own', () => {
    const record = kid();
    noteRun(record, working(), 1060);
    noteRun(record, { activity: 'unknown', confirmed: false }, 5000);
    assert.deepEqual(runWords(record, 9000), ['1 min'], 'only what was heard');
    record.cardAttempt = 2;
    assert.deepEqual(runWords(record, 9000), [], 'the time of the first attempt is not the second one\'s');
    noteRun(record, working({ task_attempt: 2, started_at: 8880 }), 9000);
    assert.deepEqual(runWords(record, 9000), ['2 min']);
});

test('the numbers survive the end: the recorded duration first, then the result, and the last ones heard until it is read', () => {
    const record = kid({ cardAttempt: 1 });
    noteRun(record, working({ usage: { total_tokens: 900_000, cost_presentation: money({ tracked_amount: 3, tracked_final: false }) } }), 1000 + 30 * 60);
    record.finished = true;
    assert.deepEqual(runWords(record, 99_000), ['30 min', '900k tokens', 'up to $3.00']);
    assert.equal(noteEnd(record, ended()), true);
    assert.deepEqual(runWords(record, 99_000), ['36 min', '1.2M tokens', '$4.10']);
    record.durationSec = 40 * 60;
    assert.deepEqual(runWords(record, 99_000), ['40 min', '1.2M tokens', '$4.10']);
    // After a reload there is only the result.
    const reloaded = kid({ finished: true });
    noteEnd(reloaded, ended({ started_at: Date.parse('2026-12-26T09:00:00Z') / 1000 }));
    assert.deepEqual(runWords(reloaded), ['36 min', '1.2M tokens', '$4.10']);
    noteEnd(reloaded, ended({ started_at: null, prompt_tokens: null, cost_presentation: null, cost_final: false }));
    assert.deepEqual(runWords(reloaded), [], 'a result that states none of it');
    assert.equal(noteEnd(kid(), ended({ status: 'running' })), false, 'a running record is no end');
    noteEnd(reloaded, ended({ task_attempt: 1 }));
    reloaded.cardAttempt = 2;
    assert.deepEqual(runWords(reloaded), [], 'the result of an earlier attempt');
});

test('once the result is read it alone speaks, and tokens stand only beside a price that is whole', () => {
    const told = (extra) => {
        const live = kid({ cardAttempt: 1 }), reloaded = kid({ cardAttempt: 1, finished: true });
        noteRun(live, working({ usage: { total_tokens: 23_000, cost_presentation: money({ tracked_amount: 2.75, tracked_final: false }) } }), 1060);
        live.finished = true;
        for (const record of [live, reloaded]) noteEnd(record, ended(extra));
        assert.deepEqual(runWords(live), runWords(reloaded), 'the same live as after a reload');
        return runWords(live);
    };
    assert.deepEqual(told({ cost_presentation: null, accounted_upper_bound_usd: 3, cost_final: false, prompt_tokens: null }), ['36 min'], 'no last estimate against it');
    for (const [carrier, price] of [[money({ has_unpriced: true, accounting_open: true }), 'Tracked: $4.10'], [money({ tracked_final: false }), 'up to $4.10'],
        [money({ accounting_open: true }), '$4.10'], [money({ has_unpriced: true }), 'Tracked: $4.10']]) {
        assert.deepEqual(told({ cost_presentation: carrier, cost_final: false }), ['36 min', price], JSON.stringify(carrier));
    }
    assert.deepEqual(told({ cost_presentation: null, accounted_upper_bound_usd: 1.25, cost_final: true }), ['36 min', '1.2M tokens', '$1.25'], 'a lead\'s own, settled');
    assert.deepEqual(told({ cost_presentation: null, accounted_upper_bound_usd: 1.25, cost_final: true, unknown_unmetered: 1 }), ['36 min']);
});

test('a lead\'s own spending is its settled amount, never its tree\'s and never Cost unknown', () => {
    const lead = (extra) => { const record = kid({ finished: true }); noteEnd(record, ended({ started_at: null, prompt_tokens: null, cost_presentation: null,
        accounted_upper_bound_usd: 1.25, accounted_upper_bound_usd_with_children: 9.5, ...extra })); return runWords(record); };
    assert.deepEqual(lead(), ['$1.25']);
    assert.deepEqual(lead({ cost_final: false }), []);
    assert.deepEqual(lead({ unknown_unmetered: 2 }), [], 'some of its steps have no price');
    assert.deepEqual(lead({ cost_presentation: money({ scope: 'root_tree', tracked_amount: 9.5 }), cost_final: false }), []);
});

test('in a room every body moves the numbers of the helper that is shown, and its result is read with Details closed', async (t) => {
    const room = helperRoom(t, () => ({ messages: [rootRow()] }), { kid: ended({ ...lineage('kid') }) });
    await room.refresh();
    room.chat({ role: 'assistant', is_progress: true, content: 'I start', text: 'I start', task_id: 'kid', ts: at(1), subagent_event: 'progress', task_attempt: 1, ...lineage('kid') });
    const usage = (total_tokens) => ({ usage: { total_tokens, cost_presentation: money() } });
    const body = (tokens) => room.state({ kid: member('working', { task_attempt: 1, started_at: epoch(0), ...usage(tokens) }) });
    body(1000);
    const record = room.record('kid');
    let painted = 0;
    const paint = record.paintMeta;
    record.paintMeta = () => { painted += 1; paint(); };
    body(2000);
    assert.equal(painted, 0, 'nobody looks at it');
    assert.equal(runWords(record)[1], '2k tokens');
    room.shown('kid');
    body(3000);
    assert.equal(painted, 1);
    const before = room.reads.filter((url) => url === '/api/tasks/kid').length;
    room.log({ type: 'task_done', task_id: 'kid', status: 'completed', ts: at(60), task_attempt: 1, ...lineage('kid') });
    for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(record.finished, true);
    assert.equal(room.reads.filter((url) => url === '/api/tasks/kid').length - before, 1, 'once');
    assert.deepEqual(runWords(record).slice(1), ['1.2M tokens', '$4.10']);
});

test('a bill that comes after the end is read once more when the helper shows, and a read that fails keeps what stood', async (t) => {
    const tasks = { kid: ended({ ...lineage('kid'), cost_presentation: money({ tracked_amount: 0.5, has_unpriced: true, accounting_open: true }), cost_final: false }) };
    let lost = false;
    const room = helperRoom(t, () => ({ messages: [rootRow()] }), tasks, (url) => (lost && url === '/api/tasks/kid' ? Promise.reject(new Error('offline')) : undefined));
    const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };
    const reads = () => room.reads.filter((url) => url === '/api/tasks/kid').length;
    const billed = () => room.log({ type: 'task_cost_finalized', task_id: 'kid', ts: at(90), root_task_id: 'root-1', cost_presentation: tasks.kid.cost_presentation });
    await room.refresh();
    room.chat({ role: 'assistant', is_progress: true, content: 'I start', text: 'I start', task_id: 'kid', ts: at(1), subagent_event: 'progress', task_attempt: 1, ...lineage('kid') });
    room.shown('kid');
    room.log({ type: 'task_done', task_id: 'kid', status: 'completed', ts: at(60), task_attempt: 1, ...lineage('kid') });
    await settle();
    const record = room.record('kid'), money2 = () => runWords(record).slice(1), first = reads();
    assert.deepEqual(money2(), ['Tracked: $0.50']);
    tasks.kid = ended({ ...lineage('kid'), cost_presentation: money({ tracked_amount: 2.5 }) });
    lost = true;
    room.shown('kid');   // its map, which nobody pressed here, puts it away with each paint
    billed();
    await settle();
    assert.deepEqual([money2(), reads() - first], [['Tracked: $0.50'], 1]);
    lost = false;
    room.shown('kid', false);
    billed();
    await settle();
    assert.deepEqual([money2(), reads() - first], [['Tracked: $0.50'], 1], 'nobody looks at it');
    room.shown('kid');
    billed();
    await settle();
    assert.deepEqual([money2(), reads() - first], [['1.2M tokens', '$2.50'], 2]);
});

test('at the foot of its own card a helper says its model as its row on the map does; the rest stands in Details', async (t) => {
    const room = helperRoom(t);
    await room.refresh();
    const says = (extra) => room.chat({ role: 'assistant', is_progress: true, content: 'I start', text: 'I start', task_id: 'kid', ts: at(1), subagent_event: 'progress', task_attempt: 1,
        executor_route: 'claude=claude-opus-5-6:high', requested_executor_route: { kind: 'agent_session', target_id: 'claude=claude-opus-5-6:high' },
        effort_level: 'high', effort_source: 'pin', ...lineage('kid'), ...extra });
    says();
    const record = room.record('kid'), foot = () => record.metaEl.innerHTML, face = (on) => { record.face = on ? { paint() {} } : null; record.paintMeta(); };
    assert.match(room.meta('kid'), /^Claude Code · requested claude-opus-5-6 · High/, 'any other card says it whole');
    face(true);
    assert.equal(room.meta('kid'), 'opus-5-6');
    assert.match(foot(), /role="img" aria-label="Claude Code · requested claude-opus-5-6" title="Claude Code · requested claude-opus-5-6"/);
    const facts = room.facts('kid');
    assert.match(facts, /Requested<\/dt><dd[^>]*>Claude Code · claude-opus-5-6</);
    assert.match(facts, /Dispatched to Claude Code, model claude-opus-5-6 \(requested\)/);
    assert.match(facts, /aria-label="Pinned effort High"><svg class="chat-live-effort-pin"/);
    // The clock the line said: its last words', and before any the start.
    assert.match(facts, /Updated</);
    Object.assign(record, { latestActivityRaw: '', latestActivityTs: '', startedAt: Date.parse(at(0)) });
    record.paintMeta();
    assert.match(room.facts('kid'), /Started<\/dt><dd[^>]*>[^<]*\d\d:\d\d</);
    Object.assign(record, { startedAt: 0 }).root.dataset.ts = String(Date.parse(at(0)));
    record.paintMeta();
    assert.match(room.facts('kid'), /Since<\/dt>/);
    // What changes the trust in the run follows the model.
    room.log({ type: 'task_done', task_id: 'kid', status: 'failed', ts: at(60), task_attempt: 1, executor_route: 'claude=claude-opus-5-6:high', ...lineage('kid') });
    face(true);
    assert.equal(room.meta('kid'), 'opus-5-6 · run outcome unknown');
});

test('an outage stops the helper\'s clock at the last body that confirmed it', async (t) => {
    const room = helperRoom(t);
    await room.refresh();
    room.chat({ role: 'assistant', is_progress: true, content: 'I start', text: 'I start', task_id: 'kid', ts: at(1), subagent_event: 'progress', task_attempt: 1, ...lineage('kid') });
    room.state({ kid: member('working', { task_attempt: 1, started_at: Date.now() / 1000 - 600 }) });
    const record = room.record('kid'), later = Date.now() / 1000 + 3600;
    assert.deepEqual(runWords(record, later), ['1 h 10 min']);
    room.offline();
    assert.deepEqual(runWords(record, later), ['10 min']);
});
