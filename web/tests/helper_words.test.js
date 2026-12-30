// A helper's line: its last words from whoever brings them, live, after a reload and after a reconnect (helper_words.js).
import assert from 'node:assert/strict';
import test from 'node:test';

import { appendDelegatedItem, newestMessage, reconcileDelegatedItems } from '../modules/delegated_activity.js';
import { endWords, executorWords, hearHelper, memberWords, offerWords, settleWords } from '../modules/helper_words.js';
import { adoptCardAttempt, selectCardAttempt } from '../modules/settled_card.js';
import { applyPayload } from '../modules/i18n.js';
import { applyCardWorkViews, emptyWorkState, reconcileWorkState, resayCardWorkView } from '../modules/work_status.js';
import { at, carrier, epoch, helperRoom, lineage, member, ROOT, rootRow, row, said, stateOf, UNENDED } from './helpers/helper_room.js';
import { SERVER_REASONS } from './work_fixture.js';

// A helper's card as this module sees it; `paints` is every text its line was given.
function helper(extra = {}) {
    const paints = [];
    let shown = '';
    const activityEl = { dataset: {}, isConnected: true, hasAttribute: () => false, removeAttribute() {},
        get textContent() { return shown; }, set textContent(text) { shown = text; paints.push(text); } };
    return { groupId: 'kid', isSubagent: true, items: [], activityEl, paints, ...extra };
}
// How a carrier says an ending: a plain Done by its status alone, any other with the axes its cause is read from.
const ended = (status, outcome, axes) => ({ task_terminal_status: status, outcome_phase: outcome, outcome_final: true,
    ...(axes && { outcome_axes: { lifecycle: { status }, ...axes } }) });
const orders = (list) => (list.length < 2 ? [list] : list.flatMap((item, i) => orders(list.toSpliced(i, 1)).map((rest) => [item, ...rest])));

test('the newest words stand, in whatever order a frame, the state and a carrier bring them', () => {
    const bring = {
        frame: (record, text, second) => hearHelper(record, { activityPreview: text, human: true, attempt: 1 }, at(second)),
        state: (record, text, second) => memberWords(record, { task_attempt: 1, started_at: epoch(0), last_line: text, last_line_at: at(second) }),
        carrier: (record, text, second) => offerWords(record, { text, at: at(second), attempt: 1, saved: true }),
    };
    for (const newest of Object.keys(bring)) {
        const lines = Object.keys(bring).map((who, i) => [who, `the ${who}'s words`, who === newest ? 9 : i + 1]);
        for (const order of orders(lines)) {
            const record = helper();
            for (const [who, text, second] of order) bring[who](record, text, second);
            assert.equal(record.collapsedActivity, `the ${newest}'s words`, order.map(([who]) => who).join(', '));
            assert.equal(record.activityEl.textContent, record.collapsedActivity);
            assert.equal(record.latestActivityRaw, at(9), 'and the card\'s clock is theirs');
        }
    }
});

test('the same words told again repaint nothing: only their time moves', () => {
    const record = helper({ cardAttempt: 1 });
    assert.equal(offerWords(record, { text: 'Reading the store.', at: at(1), attempt: 1 }), true);
    assert.equal(offerWords(record, { text: 'Reading the store.', at: at(4), attempt: 1 }), false);
    assert.deepEqual(record.paints, ['Reading the store.']);
    assert.equal(record.latestActivityRaw, at(4));
    // The saved copy of a line is that line, cut or not; the frame itself says it whole.
    const cut = helper();
    offerWords(cut, { text: 'Reading the st…', at: at(1), saved: true });
    assert.equal(offerWords(cut, { text: 'Reading the store.', at: at(1), attempt: 1 }), true);
    assert.equal(offerWords(cut, { text: 'Reading the st…', at: at(1), saved: true }), false);
    assert.equal(cut.collapsedActivity, 'Reading the store.');
    for (const nothing of [{ text: '' }, { text: '  \n ' }, {}]) assert.equal(offerWords(cut, { ...nothing, at: at(9) }), false, 'no words say nothing');
});

test('beside Finalizing… the line goes on saying why the work ended; what is said meanwhile waits under it', () => {
    const record = helper({ cardAttempt: 1, finalizingHold: true, observedOutcome: 'cancelled', observedCause: { outcome: 'cancelled', text: 'Stopped from the app' } });
    assert.equal(offerWords(record, { text: 'Writing it down.', at: at(3), attempt: 1 }), true);
    assert.deepEqual([record.activityEl.textContent, record.collapsedActivity], ['Stopped from the app', 'Writing it down.']);
});

test('a frame that comes late turns neither the line nor its clock back', async (t) => {
    const room = helperRoom(t);
    await room.refresh();
    room.chat(said('kid', 'I begin.', 60));
    room.chat(said('kid', 'The newest.', 600));
    const clock = room.meta('kid');
    room.chat(said('kid', 'Said before it.', 300));
    assert.deepEqual([room.line('kid'), room.meta('kid')], ['The newest.', clock]);
    room.chat(said('kid', 'The newest.', 900));
    assert.notEqual(room.meta('kid'), clock, 'the same words said later are later words');
    // The clock follows a thought too, which is no word: a line saved before it is newer than the one here, the clock is not.
    const saves = (text, second) => room.state({ kid: member('working', { task_attempt: 1, started_at: epoch(0), last_line: text, last_line_at: at(second) }) });
    saves('The newest.', 900);
    room.chat(said('kid', 'What next?', 1500, { reasoning: true }));
    const thought = room.meta('kid');
    saves('Saved before that thought.', 1200);
    assert.deepEqual([room.line('kid'), room.meta('kid')], ['Saved before that thought.', thought]);
    saves('Saved after it.', 2100);
    assert.equal(room.line('kid'), 'Saved after it.');
    assert.notEqual(room.meta('kid'), thought, 'and a state body moves the clock when nothing else on the card changed');
});

test('what one attempt said never stands on the next one', () => {
    const record = helper({ cardAttempt: 1, standingCause: 'Spending limit reached' });
    offerWords(record, { text: 'Almost done.', at: at(30), attempt: 1 });
    selectCardAttempt(record, 2);
    assert.deepEqual([record.collapsedActivity, record.activityEl.textContent, record.standingCause], ['', '', '']);
    // The last line its store kept names no attempt: its time against the start of the one at work does.
    const live = (extra) => memberWords(record, { task_attempt: 2, started_at: epoch(40), ...extra });
    live({ last_line: 'Almost done.', last_line_at: at(30) });
    assert.equal(record.collapsedActivity, '', 'saved before this attempt began');
    offerWords(record, { text: 'A late frame of the first.', at: at(41), attempt: 1 });
    assert.equal(record.collapsedActivity, '', 'a late frame of the earlier attempt');
    live({ last_line: 'From the beginning.', last_line_at: at(42) });
    assert.equal(record.collapsedActivity, 'From the beginning.');

    // A carrier can tell such a line before the state tells when the attempt began.
    const early = helper();
    adoptCardAttempt(early, 2);
    offerWords(early, { text: 'Almost done.', at: at(30), attempt: 2, saved: true });
    assert.equal(early.collapsedActivity, 'Almost done.');
    memberWords(early, { task_attempt: 2, started_at: epoch(40) });
    assert.equal(early.collapsedActivity, '');

    // A state body read before the attempt began can land after its start.
    const stale = helper({ cardAttempt: 2 });
    memberWords(stale, { task_attempt: 1, started_at: epoch(0), last_line: 'Almost done.', last_line_at: at(30) });
    assert.equal(stale.collapsedActivity, undefined);

    // The first number a card learns is that of the words it already shows.
    const first = helper();
    hearHelper(first, { activityPreview: 'I begin.', human: true }, at(1));
    adoptCardAttempt(first, 1);
    assert.equal(first.collapsedActivity, 'I begin.');
    selectCardAttempt(first, 2);
    assert.equal(first.collapsedActivity, '');
});

const start = (second, attempt) => said('kid', 'Subagent running.', second, { role: 'system', narration: false, system_type: 'subagent_started', subagent_event: 'running', task_attempt: attempt });

test('in a room too: late frames and a session\'s messages stay with the attempt they name', async (t) => {
    const room = helperRoom(t);
    await room.refresh();
    room.chat(said('kid', 'Almost done.', 30));
    room.chat(start(40, 2));
    assert.equal(room.line('kid'), '', 'the next attempt has said nothing yet');
    room.chat(said('kid', 'A late frame of the first.', 35));
    room.chat({ ...said('kid', 'run-9 @seq 3', 36), role: 'system', narration: false, delegated_activity: seqs(0, 3, [words('A late message of the first.', 3)]) });
    assert.equal(room.line('kid'), '');
    room.chat(said('kid', 'The second begins.', 41, { task_attempt: 2 }));
    assert.equal(room.line('kid'), 'The second begins.');
    // The end of a third whose start and words never came.
    room.chat(said('kid', 'Subagent completed.', 60, { role: 'system', narration: false, system_type: 'subagent_terminal_notice', subagent_event: 'completed', status: 'completed', task_attempt: 3 }));
    assert.deepEqual([room.chip('kid'), room.line('kid')], ['Done', '']);
});

test('after a reload the start of the next attempt takes the words before it off the line', async (t) => {
    const first = [said('kid', 'Almost done.', 10), { ...said('kid', 'run-9 @seq 4', 11), role: 'system', narration: false, delegated_activity: seqs(0, 4, [words('A message of the first.', 4)]) }];
    const room = helperRoom(t, () => ({ messages: [rootRow(), ...[...first, start(20, 2)].map((frame, i) => row(frame, 10 + i))] }));
    await room.refresh();
    assert.equal(room.line('kid'), '');
});

test('a finished helper keeps its report, or why it stopped, whatever is told after it', () => {
    const later = (record) => [offerWords(record, { text: 'A straggler.', at: at(90), attempt: 1 }),
        offerWords(record, { text: 'Its saved line.', at: at(91), saved: true })];
    const reported = helper({ cardAttempt: 1, finished: true, standingCause: 'Spending limit reached' });
    endWords(reported, { activityPreview: 'The report.', activityLead: 'Report to parent', attempt: 1 }, at(20));
    assert.deepEqual(later(reported), [false, false]);
    assert.equal(reported.standingCause, '', 'it stands no more');
    assert.deepEqual([reported.collapsedActivity, reported.collapsedActivityLead], ['The report.', 'Report to parent']);
    const stopped = helper({ cardAttempt: 1, finished: true, childFailure: { attempt: 1, priority: 2 } });
    assert.deepEqual(later(stopped), [false, false]);
    // One that stopped with no word of its own still shows the last words it said: they tell where.
    const silent = helper({ cardAttempt: 1 });
    offerWords(silent, { text: 'The last words.', at: at(5), attempt: 1 });
    silent.finished = true;
    endWords(silent, { activityPreview: '', attempt: 1, phase: 'cancelled' }, at(20));
    assert.equal(silent.collapsedActivity, 'The last words.');
    // Its next run is another attempt: the report of the one before leaves the line.
    selectCardAttempt(reported, 2);
    assert.deepEqual([reported.collapsedActivity, reported.collapsedActivityLead], ['', '']);
    assert.equal(settleWords(reported), false, 'once');
});

test('a closed card keeps the words that closed it; a wordless ending takes away only another ending\'s', async (t) => {
    // Only old records hold an ending and then a later attempt: a helper that has ended runs no more.
    const refused = said('kid', 'Subagent failed.', 6, { role: 'system', narration: false, system_type: 'subagent_terminal_notice', subagent_event: 'failed', status: 'failed',
        error: 'No disk.', outcome_axes: { lifecycle: { status: 'failed' } } });
    const again = [said('kid', 'Subagent running.', 9, { role: 'system', narration: false, system_type: 'subagent_started', subagent_event: 'running', task_attempt: 2 }),
        said('kid', 'The second try.', 10, { task_attempt: 2 })];
    let messages = [rootRow(), row(refused, 6), ...again.map((frame, i) => row(frame, 9 + i))];
    const room = helperRoom(t, () => ({ messages }));
    await room.refresh();
    assert.deepEqual([room.chip('kid'), room.line('kid')], ['Stopped', 'No disk.'], 'the word and why it stands belong together');
    messages = [rootRow(), carrier('kid', { task_attempt: 2, last_line: 'The second try.', last_line_at: at(10), ...ended('failed', 'cancelled') })];
    for (const when of ['the page', 'the same page again']) {
        await room.refresh();
        assert.deepEqual([room.chip('kid'), room.line('kid')], ['Stopped', 'The second try.'], when);
    }
    // An ending that named no attempt gives its line up to a later attempt's, which has nothing to say.
    room.chat({ ...refused, ...said('old', 'Subagent failed.', 6), task_attempt: undefined, role: 'system', narration: false, subagent_event: 'failed' });
    assert.deepEqual([room.chip('old'), room.line('old')], ['Stopped', 'No disk.']);
    room.log({ type: 'task_done', task_id: 'old', status: 'completed', ts: at(12), task_attempt: 2, outcome_axes: { lifecycle: { status: 'completed' } } });
    assert.deepEqual([room.chip('old'), room.line('old')], ['Done', '']);
    // A carrier has no time of its own, yet the later attempt it ends is no other telling of that one: both stay to read.
    room.chat({ ...refused, ...said('held', 'Subagent failed.', 6), task_attempt: undefined, role: 'system', narration: false, subagent_event: 'failed' });
    messages = [rootRow(), carrier('held', { task_attempt: 2, ...ended('completed', 'done') })];
    await room.refresh();
    room.open('held');
    assert.deepEqual(room.card('held').querySelector('[data-live-timeline]').children.map((line) => line.className.split(' ')[1]), ['cancelled', 'done']);
});

test('an ending the host words itself says why on the helper\'s line, whichever way it comes', async (t) => {
    // The summary row of a stopped helper, and the stored result that the reading of its plan review brings.
    const stop = { task_attempt: 1, outcome_axes: { lifecycle: { status: 'cancelled' } },
        cancel_origin: { source: 'http_single', scope: 'single', stop_policy: 'immediate' } };
    const revision = 'a'.repeat(64);
    const room = helperRoom(t, undefined, { reviewed: { task_id: 'reviewed', status: 'cancelled', updated_at: at(50), ...stop,
        plan_review_state: { current_attempt: { fingerprint: revision, status: 'closed' }, waves_omitted: 0,
            waves: [{ request_fingerprint: revision, aggregate: 'GREEN', closed: true }] } } });
    await room.refresh();
    for (const id of ['told', 'reviewed', 'clean']) room.chat(said(id, 'I read the store.', 40, { subagent_role: id }));
    room.chat({ role: 'system', system_type: 'task_summary', task_id: 'told', ts: at(50), content: 'Stopped.', task_terminal_status: 'cancelled', ...stop });
    room.chat({ role: 'system', system_type: 'review_reference', surface: 'plan_review', task_id: 'reviewed', state_revision: revision });
    for (let n = 0; n < 40 && room.chip('reviewed') !== 'Stopped'; n += 1) await new Promise((resolve) => setTimeout(resolve, 0));
    for (const id of ['told', 'reviewed']) assert.deepEqual([room.chip(id), room.line(id)], ['Stopped', 'Stopped from the app (Stop now)'], id);
    // A clean ending has no why: that nothing examined its result is said in Details alone.
    room.chat({ role: 'system', system_type: 'task_summary', task_id: 'clean', ts: at(50), content: 'Done.', task_terminal_status: 'completed', task_attempt: 1,
        outcome_axes: { lifecycle: { status: 'completed' }, objective: { status: 'not_evaluated', warnings: ['receipt_absent'] } } });
    assert.deepEqual([room.chip('clean'), room.line('clean')], ['Done', '']);
});

test('a helper that is done says no more than that until its report is read: its last words at work can be the opposite of it', async (t) => {
    let messages = [rootRow()];
    const room = helperRoom(t, () => ({ messages }), { kid: { task_id: 'kid', status: 'completed', task_attempt: 1, updated_at: at(50),
        result: 'I could not send it.', outcome_axes: { lifecycle: { status: 'completed' } } } });
    await room.refresh();
    room.chat(said('kid', 'I already sent it.', 5));
    // Its notice was missed: a page tells only that it is done, and rows of its work come late or again.
    const done = carrier('kid', ended('completed', 'done')), told = row(said('kid', 'I already sent it.', 5), 5);
    for (const rows of [[done], [{ ...told, ...ended('completed', 'done') }], [done]]) {
        messages = [rootRow(), ...rows];
        await room.refresh();
        assert.deepEqual([room.chip('kid'), room.line('kid')], ['Done', '']);
    }
    room.chat(said('kid', 'Sending it.', 6));
    assert.equal(room.line('kid'), '');
    assert.equal(room.reads.includes('/api/tasks/kid'), false, 'nothing is read for it');
    room.open('kid');
    for (let n = 0; n < 40 && !room.line('kid'); n += 1) await new Promise((resolve) => setTimeout(resolve, 0));
    assert.deepEqual([room.lead('kid'), room.line('kid')], ['Report to parent', 'I could not send it.']);
});

test('a root\'s line is none of this module\'s', () => {
    const root = helper({ isSubagent: false, collapsedActivity: 'The task\'s own words.' });
    for (const said of [offerWords(root, { text: 'A saved line.', at: at(5) }), settleWords(root)]) assert.equal(said, false);
    assert.equal(root.collapsedActivity, 'The task\'s own words.');
});

/* --- the session a helper watches --- */

const seqs = (after, through, parts, extra = {}) => ({ v: 1, task_id: 'kid', run_id: 'run-9', after_seq: after, through_seq: through,
    source: { kind: 'run_events', read_through: through, events: through - after }, parts, ...extra });
const words = (text, seq, extra = {}) => ({ kind: 'message', actor: 'claude/a01', text, seq, ...extra });
const piece = (text, seq, key = 'k1') => words(text, seq, { last_seq: seq, fragments: 1, delta: true, speech: { key, op: 'fragment' } });
const WATCHED = [
    ['its own narration', 'Watching the run.', said('kid', 'Watching the run.', 1)],
    ['the executor\'s first message', 'Tracing the consumer.', seqs(0, 5, [words('Tracing the consumer.', 4), { kind: 'thinking', actor: 'claude/a01', text: 'maybe', seq: 5 }])],
    ['tools alone', 'Tracing the consumer.', seqs(5, 8, [], { technical: { count: 3, labels: [['Read', 3]], seqs: [[6, 8]] } })],
    ['a failed step', 'Tracing the consumer.', seqs(8, 9, [{ kind: 'problem', actor: 'claude/a01', label: 'Bash', text: 'exit 1', seq: 9 }])],
    ['a range read again', 'Tracing the consumer.', seqs(0, 9, [words('Tracing the consumer.', 4)])],
    ['a draft as far as it goes', 'Now the', seqs(9, 10, [piece('Now the ', 10)])],
    ['its next piece', 'Now the producer', seqs(10, 11, [piece('producer', 11)])],
    ['its helper\'s own word', 'It reads the producer.', said('kid', 'It reads the producer.', 8)],
    ['that draft told whole: no newer word', 'It reads the producer.', seqs(11, 12, [words('Now the producer', 12, { last_seq: 12, speech: { key: 'k1', op: 'complete' } })])],
    ['two messages in one record', 'And the second.', seqs(12, 15, [words('The first.', 13), words('And the second.', 14)])],
    ['the answer', 'All checks pass.', seqs(15, 16, [words('All checks pass.', 16, { final: true })])],
].map(([when, line, given], i) => [when, line, given.task_id && given.v !== 1 ? given
    : { ...said('kid', `run-9 @seq ${given.through_seq}`, i + 1), role: 'system', narration: false, delegated_activity: given }]);

test('a helper\'s line says the newest message of the session it watches; its title stays its own', async (t) => {
    const room = helperRoom(t);
    await room.refresh();
    const title = 'reader';
    for (const [when, line, frame] of WATCHED) {
        room.chat(frame);
        assert.deepEqual([room.line('kid'), room.title('kid')], [line, title], when);
    }
});

test('the same words after a reload, wherever in the session it falls', async (t) => {
    for (let n = 1; n <= WATCHED.length; n += 1) {
        await t.test(WATCHED[n - 1][0], async (t) => {
            const room = helperRoom(t, () => ({ messages: [rootRow(), ...WATCHED.slice(0, n).map(([, , frame], i) => row(frame, 100 + i))] }));
            await room.refresh();
            assert.equal(room.line('kid'), WATCHED[n - 1][1]);
        });
    }
});

test('the page read again after a gap brings the words it missed, their time too, and nothing twice', async (t) => {
    let known = 2;
    const room = helperRoom(t, () => ({ messages: [rootRow(), ...WATCHED.slice(0, known).map(([, , frame], i) => row(frame, 100 + i))] }));
    await room.refresh();
    room.state({ kid: member('working', { task_attempt: 1 }) });
    const clock = room.meta('kid');
    known = WATCHED.length;
    await room.refresh();
    assert.equal(room.line('kid'), 'All checks pass.');
    assert.equal(room.meta('kid'), clock, 'the same minute reads the same');
    const paints = [];
    Object.defineProperty(room.lineEl('kid'), 'textContent', { configurable: true, get: () => 'All checks pass.', set: (text) => paints.push(text) });
    await room.refresh();
    assert.deepEqual(paints, []);
});

test('words a gap swallowed come with their time though later frames of another kind were heard', async (t) => {
    let messages = [rootRow(), row(said('kid', 'I begin.', 60), 100)];
    const room = helperRoom(t, () => ({ messages }));
    await room.refresh();
    room.log({ type: 'task_heartbeat', task_id: 'kid', phase: 'running', ts: at(900), ...lineage('kid') });
    const clock = room.meta('kid');
    messages = [...messages, row(said('kid', 'Said in the gap.', 600), 101)];
    await room.refresh();
    assert.equal(room.line('kid'), 'Said in the gap.');
    assert.notEqual(room.meta('kid'), clock);
});

test('an abandoned draft is no message, and the newest message names its own time and attempt', async (t) => {
    const items = [seqs(0, 2, [words('Reading.', 1)]), seqs(2, 3, [piece('I will rewri', 3, 'k2')]),
        seqs(3, 4, [], { speech_abandoned: [{ actor: 'claude/a01', key: 'k2', seq: 4 }] })]
        .map((activity, i) => ({ activity, attempt: 1, sourceTs: at(i) }));
    const { withdrawn, ...newest } = newestMessage({ items });
    assert.deepEqual([newest, withdrawn.size], [{ text: 'Reading.', at: at(0), attempt: 1 }, 1]);
    assert.equal(newestMessage({ items: [{ body: 'An ordinary row' }] }).text, undefined);
    const record = helper({ items, executorSpoke: true });
    assert.equal(executorWords(record), true);
    assert.equal(executorWords(record), false, 'nothing was said since');
    // Live, its words stood while it streamed: they leave with it, and the newest that survive come back, older as they are.
    const told = (activity, second) => ({ ...said('kid', `run-9 ${second}`, second), role: 'system', narration: false, delegated_activity: activity });
    const heard = [told(seqs(0, 1, [words('Reading.', 1)]), 1), told(seqs(1, 2, [piece('I will delete ', 2, 'k2')]), 2),
        said('kid', 'Retaining this file.', 3), told(seqs(2, 3, [piece('the backup', 3, 'k2')]), 4)];
    const gone = told(seqs(3, 4, [], { speech_abandoned: [{ actor: 'claude/a01', key: 'k2', seq: 4 }] }), 5);
    for (const [frames, streams, left] of [[heard.slice(0, 2), 'I will delete', 'Reading.'], [heard, 'I will delete the backup', 'Retaining this file.'],
        [heard.slice(1, 2), 'I will delete', ''], [heard.slice(0, 3), 'Retaining this file.', 'Retaining this file.']]) {
        await t.test(`${frames.length} frames, then "${left}"`, async (t) => {
            const room = helperRoom(t), lines = [];
            await room.refresh();
            for (const frame of [...frames, gone, gone]) { room.chat(frame); lines.push(room.line('kid')); }
            assert.deepEqual(lines.slice(-3), [streams, left, left]);
            room.chat(told(seqs(4, 5, [words('No change needed.', 5)]), 6));
            assert.equal(room.line('kid'), 'No change needed.');
        });
    }
});

test('a text that joins the blocks of an answer is read for the line before its rows are drawn again, and moves none of them', () => {
    const record = helper(), whole = 'Part one. Part two.';
    const arrive = (activity, second) => appendDelegatedItem(record, { activity, attempt: 1 }, { rawTs: at(second), syntheticKey: `run-9:${second}` });
    const views = () => record.items.map((item) => item.delegatedView);
    arrive(seqs(0, 1, [piece('Part one.', 1)]), 1);
    arrive(seqs(1, 2, [piece(' Part two.', 2, 'k2')]), 2);
    reconcileDelegatedItems(record, null);  // drawn
    let before = views();
    arrive(seqs(2, 3, [words(whole, 3, { last_seq: 3, speech: { key: 'k1', op: 'complete', joined: ['k1', 'k2'] } })]), 3);
    const newest = () => { const { withdrawn: _none, ...message } = newestMessage(record); return message; };
    assert.deepEqual(newest(), { text: whole, at: at(2), attempt: 1 }, 'the last block brought its latest words');
    assert.deepEqual(views(), [...before, undefined]);
    // The reader holds the first row, so the paint leaves the run's rows as drawn: the line goes on without them.
    reconcileDelegatedItems(record, { holds: (item) => item === record.items[0], defer() {} });
    before = views();
    arrive(seqs(3, 4, [words('Now the tests.', 4)]), 4);
    assert.deepEqual(newest(), { text: 'Now the tests.', at: at(4), attempt: 1 });
    assert.deepEqual(views(), [...before, undefined]);
    // The joined text's own event, read again without the keys it joined.
    const copy = [seqs(0, 1, [piece('Part one.', 1)]), seqs(1, 2, [piece(' Part two.', 2, 'k2')]), record.items[2].activity,
        seqs(2, 3, [words(whole, 3, { last_seq: 3 })])].map((activity, i) => ({ activity, attempt: 1, sourceTs: at(i + 1) }));
    assert.equal(newestMessage({ items: copy }).at, at(2));
});

/* --- why a helper stands --- */

test('a standing helper keeps why it stands, in words and without its state\'s own; one that works, or that nobody confirms, none', () => {
    const record = { groupId: 'kid', isSubagent: true };
    const read = (states, seen = emptyWorkState()) => { const state = reconcileWorkState(seen, states && stateOf(states), 1); applyCardWorkViews([record], state); return state; };
    const because = (...codes) => ({ because: codes.map((code) => ({ code, text: SERVER_REASONS[code][''] })), task_attempt: 1 });
    read({ kid: member('paused', because('spending_limit', 'paused_by_owner')) });
    assert.equal(record.standingCause, 'Spending limit reached', 'the first of its reasons');
    read({ kid: member('paused', { ...because('spending_limit'), returns_on: '2100-12-31T21:00:00+00:00' }) });
    assert.equal(record.standingCause, 'Monthly limit reached · goes on by itself on January 1', 'as its task\'s own line says it');
    read({ kid: member('waiting', { ...because('owner_answer'), turn: [{ kind: 'question', task_id: 'kid', quiz_id: 'q1' }] }) });
    assert.equal(record.standingCause, '', 'Waiting for your answer is the state\'s own word');
    read({ kid: member('waiting', because('sleeping')) });
    assert.equal(record.standingCause, 'Sleeping until it is woken');
    read({ kid: member('working', because('no_progress')) });
    assert.equal(record.standingCause, '', 'it works, however quietly');
    const held = read({ kid: member('paused', because('spending_limit')) });
    read({ kid: member('paused', { ...because('spending_limit'), confirmed: false }) });
    assert.equal(record.standingCause, '');
    read({ kid: member('paused', because('spending_limit')) });
    read(null, held);
    assert.equal(record.standingCause, '', 'a failed read confirms no reason');
    read({ kid: member('paused', because('spending_limit')) });
    selectCardAttempt(record, 2);
    assert.equal(record.standingCause, '', 'the next attempt was not held by it');
    read({ kid: member('paused', because('spending_limit')) });
    try {
        applyPayload({ language: 'ru', english: false, entries: { 'code:work.because.spending_limit': { text: 'Достигнут предел трат' } } });
        resayCardWorkView(record);
        assert.equal(record.standingCause, 'Достигнут предел трат', 'in the reader\'s language once it changes');
    } finally { applyPayload(null); }
});

/* --- the newest page --- */

const REFUSED = { execution: { status: 'ok' }, objective: { status: 'fail', source: 'task_acceptance_review', review_status: 'degraded', reason: 'review_degraded' },
    review: { status: 'degraded', acceptance_decision: { status: 'finalized_unaccepted', reason: 'review_degraded' } } };

test('after a reload each helper says its last words, who carries it out and how it ended, and reads nothing for it', async (t) => {
    const quiet = [
        carrier('kid-working', { last_line: 'Reading the store.', last_line_at: at(40), ...UNENDED }, 'one'),
        carrier('kid-mute', UNENDED, 'two'),
        carrier('kid-done', { ...ended('completed', 'done') }, 'three'),
        carrier('kid-warn', { ...ended('completed', 'warn', { execution: { status: 'best_effort' } }) }, 'four'),
        carrier('kid-error', { last_line: 'Trying again.', last_line_at: at(43), ...ended('completed', 'error', { objective: { status: 'fail' } }) }, 'five'),
        carrier('kid-cause', { last_line: 'Trying once more.', last_line_at: at(44), reason_code: 'provider_unavailable',
            ...ended('failed', 'cancelled', { execution: { status: 'failed', reason_code: 'provider_unavailable' } }) }, 'six'),
        carrier('kid-stop', { last_line: 'About to write.', last_line_at: at(45), ...ended('cancelled', 'cancelled', {}),
            cancel_origin: { source: 'http_single', scope: 'single', stop_policy: 'immediate' } }, 'seven'),
        carrier('lead', { last_line: 'I lead one.', last_line_at: at(46), ...UNENDED }, 'eight'),
        carrier('leaf', { last_line: 'I am led.', last_line_at: at(47), ...UNENDED }, 'nine', 'lead'),
    ];
    const room = helperRoom(t, () => ({ messages: [rootRow(), ...quiet],
        teams: { [ROOT]: quiet.slice(0, 8).map((helper) => helper.task_id), lead: ['leaf'] } }));
    const shown = () => Object.fromEntries(quiet.map(({ task_id: id }) => [id, [room.title(id), room.chip(id), room.line(id), room.card(id).dataset.finished]]));
    await room.refresh();
    const first = shown();
    assert.deepEqual(first, {
        'kid-working': ['one', 'Activity unconfirmed', 'Reading the store.', '0'],
        'kid-mute': ['two', 'Activity unconfirmed', '', '0'],
        'kid-done': ['three', 'Done', '', '1'],
        'kid-warn': ['four', 'Done with warnings', '', '1'],
        'kid-error': ['five', 'Failed', 'Trying again.', '1'],
        'kid-cause': ['six', 'Stopped', 'The task could not get a usable model answer, so it could not finish', '1'],
        'kid-stop': ['seven', 'Stopped', 'Stopped from the app (Stop now)', '1'],
        lead: ['eight', 'Activity unconfirmed', 'I lead one.', '0'],
        leaf: ['nine', 'Activity unconfirmed', 'I am led.', '0'],
    });
    assert.ok(room.card('lead').contains(room.card('leaf')), 'a helper of a helper stands in its lead\'s card');
    for (const { task_id: id } of quiet) {
        assert.match(room.meta(id), /^Claude Code · requested claude-opus-5-6 · Effort High/, id);
        assert.doesNotMatch(room.meta(id), /unknown/, 'what a carrier leaves in the result is no finding about the run');
        assert.equal(/run evidence arrives/.test(room.facts(id)), first[id][3] === '0', `${id}: only one that works is still owed its run's receipt`);
    }
    // The state confirms who works, with newer words and none of the page's older ones.
    room.state({ 'kid-working': member('working', { task_attempt: 1, started_at: epoch(1), last_line: 'Now the index.', last_line_at: at(60) }),
        'kid-mute': member('working', { task_attempt: 2, started_at: epoch(50) }), lead: member('waiting', { task_attempt: 1, because: [{ code: 'sleeping', text: SERVER_REASONS.sleeping[''] }] }),
        leaf: member('working', { task_attempt: 2, started_at: epoch(55) }) });
    assert.deepEqual([room.chip('kid-working'), room.line('kid-working')], ['Working', 'Now the index.']);
    assert.deepEqual([room.chip('lead'), room.line('lead')], ['Waiting', 'I lead one.']);
    assert.equal(room.line('leaf'), '', 'the attempt at work has said nothing yet');
    const live = shown(), settled = [];
    for (const { task_id: id } of quiet) Object.defineProperty(room.card(id).dataset, 'finished', { get: () => first[id][3], set: () => settled.push(id) });
    await room.refresh();
    assert.deepEqual(shown(), live, 'the same page again changes no word');
    assert.deepEqual(settled, [], 'and settles no helper anew');
    assert.deepEqual(room.reads.filter((url) => url.startsWith('/api/tasks/')), [], 'and no result was read for any of it');
});

test('a carrier\'s ending says the cause its facts name, as a full row does, and never that none was recorded', async (t) => {
    const cases = [['refused', ended('completed', 'error', REFUSED), 'The reviewers did not reach a verdict on this answer.'],
        ['cut', ended('failed', 'cancelled', { execution: { status: 'failed' } }), 'The last words.'],
        ['undescribed', { ...ended('failed', 'cancelled', { execution: { status: 'failed', reason_code: 'a_code_no_page_knows' } }), reason_code: 'a_code_no_page_knows' }, 'The last words.']];
    // Each stands on the page twice: by its carrier, and by a row of its own on which the page stamped the same ending.
    const room = helperRoom(t, () => ({ messages: [rootRow(), ...cases.map(([id, facts], i) => row({ ...said(`${id}-heard`, 'The last words.', 10 + i), ...facts }, 10 + i)),
        ...cases.map(([id, facts]) => carrier(`${id}-quiet`, { last_line: 'The last words.', last_line_at: at(40), ...facts }))] }));
    await room.refresh();
    for (const [id, , line] of cases) {
        assert.equal(room.chip(`${id}-quiet`), room.chip(`${id}-heard`), id);
        assert.equal(room.line(`${id}-quiet`), line, `${id}: the result may hold an error's own words`);
    }
    assert.equal(room.line('refused-heard'), room.line('refused-quiet'));
});

test('opening a helper that a carrier ended reads its result: its report, or why it failed, takes the line and stays', async (t) => {
    const endings = { done: ended('completed', 'done'), cut: ended('failed', 'cancelled', { execution: { status: 'failed' } }), refused: ended('completed', 'error', REFUSED) };
    const words = { done: { result: 'All 42 of them.' }, cut: { error: 'The disk was full.' }, refused: { result: 'About 40 of them.' } }, ids = Object.keys(endings);
    const room = helperRoom(t, () => ({ messages: [rootRow(), ...ids.map((id, i) => carrier(id, { ...(id !== 'done' && { last_line: `The last words of ${id}.`, last_line_at: at(41 + i) }), ...endings[id] }, id))] }),
        Object.fromEntries(ids.map((id) => [id, { task_id: id, status: endings[id].task_terminal_status, task_attempt: 1, ts: at(50), parent_task_id: ROOT, delegation_role: 'subagent',
            outcome_axes: endings[id].outcome_axes || { lifecycle: { status: 'completed' } }, ...words[id] }])));
    const shown = () => ids.map((id) => [room.chip(id), room.lead(id), room.line(id)]);
    await room.refresh();
    assert.deepEqual(shown(), [['Done', '', ''], ['Stopped', '', 'The last words of cut.'],
        ['Failed', '', 'The reviewers did not reach a verdict on this answer.']]);
    for (const id of ids) {
        room.open(id);
        for (let n = 0; n < 40 && !room.reads.includes(`/api/tasks/${id}`); n += 1) await new Promise((resolve) => setTimeout(resolve, 0));
        for (let n = 0; n < 5; n += 1) await new Promise((resolve) => setTimeout(resolve, 0));
    }
    const whole = [['Done', 'Report to parent', 'All 42 of them.'], ['Stopped', '', 'The disk was full.'], ['Failed', '', 'About 40 of them.']];
    assert.deepEqual(shown(), whole);
    await room.refresh();
    assert.deepEqual(shown(), whole, 'the same carriers again say less than the cards know');
    assert.deepEqual(ids.map((id) => room.reads.filter((url) => url === `/api/tasks/${id}`).length), [1, 1, 1], 'and ask for nothing');
});

test('a helper\'s end is one line of its card and keeps its report, whichever of its notice, a carrier and its result tells it first', async (t) => {
    const facts = { status: 'completed', result: 'All three hold.', outcome_axes: { lifecycle: { status: 'completed' } } };
    const quiet = [rootRow(), carrier('kid', { last_line: 'Reading.', last_line_at: at(5), ...ended('completed', 'done') })];
    for (const attempt of [1, undefined]) for (const order of [['notice', 'page', 'quiet', 'open'], ['quiet', 'page', 'quiet', 'open'], ['quiet', 'open', 'page', 'quiet']]) {
        await t.test(`${order} ${attempt}`, async (t) => {
            const notice = said('kid', 'Subagent done.', 20, { role: 'system', narration: false, system_type: 'subagent_terminal_notice',
                subagent_event: 'completed', ...facts, task_attempt: attempt });
            let messages = [rootRow()];
            const room = helperRoom(t, () => ({ messages }), { kid: { task_id: 'kid', task_attempt: 1, updated_at: at(20), ...facts } });
            const read = (rows) => { messages = rows; return room.refresh(); };
            const step = { notice: () => room.chat(notice), page: () => read([rootRow(), row(said('kid', 'Reading.', 5), 5), row(notice, 9)]), quiet: () => read(quiet),
                open: async () => { room.open('kid'); for (let n = 0; n < 30; n += 1) await new Promise((resolve) => setTimeout(resolve, 0)); } };
            await room.refresh();
            for (const name of order) await step[name]();
            const lines = room.card('kid').querySelector('[data-live-timeline]').children.filter((line) => line.classList.contains('done'));
            assert.deepEqual([lines.length, room.chip('kid'), room.lead('kid'), room.line('kid')], [1, 'Done', 'Report to parent', 'All three hold.']);
        });
    }
});

for (const [how, live] of [['live', true], ['after a reload', false]]) test(`a helper whose end carries its review ends once, ${how}, and the room goes on`, async (t) => {
    const end = { ...said('kid', '', 9), subagent_event: 'completed', status: 'completed', result: 'Two shelves are empty.',
        review_projection: { panels: [{ panel_id: 'p1', surface: 'task_acceptance', aggregate_signal: 'PASS', reason: 'It holds.', actors: [] }] } };
    const page = helperRoom(t, () => ({ messages: [rootRow(), row(said('kid', 'I count the shelves', 1), 2), ...(live ? [] : [row(end, 3)])] }));
    await page.refresh();
    if (live) page.chat(end);
    page.chat(said('next', 'I read the invoices', 10));
    const kid = page.record('kid');
    assert.deepEqual([kid.finished, page.chip('kid'), page.line('kid')], [true, 'Done', 'Two shelves are empty.']);
    assert.equal(kid.items.filter((item) => item.report).length, 1, 'told once');
    assert.equal(page.card('kid').querySelector('[data-live-review-summary]').textContent, 'Reviews 1');
    assert.equal(page.line('next'), 'I read the invoices');
});

test('an older server sends none of it: a helper says what this page heard, else its state', async (t) => {
    const room = helperRoom(t, () => ({ messages: [rootRow(), row(said('kid', 'I read the store.', 5, { task_attempt: undefined }), 5)] }));
    await room.refresh();
    room.chat({ ...said('mute', '', 6), content: 'Subagent running (reader).', narration: false, role: 'system', system_type: 'subagent_started', subagent_event: 'running' });
    // It numbers a retry by the queue alone: what was said before is the earlier attempt's, and no later frame brings it back.
    room.chat({ ...said('retried', 'run-9 @seq 4', 6, { task_attempt: undefined }), role: 'system', narration: false, delegated_activity: seqs(0, 4, [words('The first try.', 4)]) });
    for (const [queue, line] of [[1, 'The first try.'], [2, '']]) {
        room.state({ kid: member('working', { queue_attempt: 1 }), mute: member('waiting', { queue_attempt: 1 }), retried: member('working', { queue_attempt: queue }) });
        room.log({ type: 'task_heartbeat', task_id: 'retried', phase: 'running', ts: at(7 + queue), ...lineage('retried') });
        assert.deepEqual([room.chip('retried'), room.line('retried')], ['Working', line]);
    }
    assert.deepEqual([room.chip('kid'), room.line('kid')], ['Working', 'I read the store.']);
    assert.deepEqual([room.chip('mute'), room.line('mute')], ['Waiting', '']);
    room.chat(said('kid', 'And the index.', 9, { task_attempt: undefined }));
    assert.equal(room.line('kid'), 'And the index.');
    room.chat({ role: 'assistant', is_progress: false, content: 'The report.', ts: at(20), task_id: 'kid', ...lineage('kid') });
    const reported = () => [room.chip('kid'), room.lead('kid'), room.line('kid')];
    assert.deepEqual(reported(), ['Done', 'Report to parent', 'The report.']);
    // The ending that follows gives the card its first number: the report is that attempt's, and stays named as one.
    room.log({ type: 'task_done', task_id: 'kid', status: 'completed', ts: at(21), task_attempt: 1, outcome_axes: { lifecycle: { status: 'completed' } } });
    assert.deepEqual(reported(), ['Done', 'Report to parent', 'The report.']);
});
