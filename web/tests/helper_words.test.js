// A helper's line: its last words from whoever brings them, live, after a reload and after a reconnect (helper_words.js).
import assert from 'node:assert/strict';
import test from 'node:test';

import { newestMessage } from '../modules/delegated_activity.js';
import { endWords, executorWords, hearHelper, memberWords, offerWords, settleWords } from '../modules/helper_words.js';
import { adoptCardAttempt, selectCardAttempt } from '../modules/settled_card.js';
import { applyCardWorkViews, emptyWorkState, reconcileWorkState } from '../modules/work_status.js';
import { at, epoch, helperRoom, lineage, member, rootRow, row, said, stateOf } from './helpers/helper_room.js';
import { SERVER_REASONS } from './work_fixture.js';

// A helper's card as this module sees it; `paints` is every text its line was given.
function helper(extra = {}) {
    const paints = [];
    let shown = '';
    const activityEl = { dataset: {}, isConnected: true, hasAttribute: () => false, removeAttribute() {},
        get textContent() { return shown; }, set textContent(text) { shown = text; paints.push(text); } };
    return { groupId: 'kid', isSubagent: true, items: [], activityEl, paints, ...extra };
}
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

    // The first number a card learns is that of the words it already shows.
    const first = helper();
    hearHelper(first, { activityPreview: 'I begin.', human: true }, at(1));
    adoptCardAttempt(first, 1);
    assert.equal(first.collapsedActivity, 'I begin.');
    selectCardAttempt(first, 2);
    assert.equal(first.collapsedActivity, '');
});

test('a finished helper keeps its report, or why it stopped, whatever is told after it', () => {
    const later = (record) => [offerWords(record, { text: 'A straggler.', at: at(90), attempt: 1 }),
        offerWords(record, { text: 'Its saved line.', at: at(91), saved: true })];
    const reported = helper({ cardAttempt: 1, finished: true });
    endWords(reported, { activityPreview: 'The report.', activityLead: 'Report to parent', attempt: 1 }, at(20));
    assert.deepEqual(later(reported), [false, false]);
    assert.deepEqual([reported.collapsedActivity, reported.collapsedActivityLead], ['The report.', 'Report to parent']);
    const stopped = helper({ cardAttempt: 1, finished: true, childFailure: { attempt: 1, priority: 2 } });
    assert.deepEqual(later(stopped), [false, false]);
    // One that ended with no word of its own still shows the last words it said.
    const silent = helper({ cardAttempt: 1 });
    offerWords(silent, { text: 'The last words.', at: at(5), attempt: 1 });
    silent.finished = true;
    endWords(silent, { activityPreview: '', attempt: 1 }, at(20));
    assert.equal(silent.collapsedActivity, 'The last words.');
    // Its next run is another attempt: the report of the one before leaves the line.
    selectCardAttempt(reported, 2);
    assert.deepEqual([reported.collapsedActivity, reported.collapsedActivityLead], ['', '']);
    assert.equal(settleWords(reported), false, 'once');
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

test('an abandoned draft is no message, and the newest message names its own time and attempt', () => {
    const items = [seqs(0, 2, [words('Reading.', 1)]), seqs(2, 3, [piece('I will rewri', 3, 'k2')]),
        seqs(3, 4, [], { speech_abandoned: [{ actor: 'claude/a01', key: 'k2', seq: 4 }] })]
        .map((activity, i) => ({ activity, attempt: 1, sourceTs: at(i) }));
    assert.deepEqual(newestMessage({ items }), { text: 'Reading.', at: at(0), attempt: 1 });
    assert.equal(newestMessage({ items: [{ body: 'An ordinary row' }] }), null);
    const record = helper({ items, executorSpoke: true });
    assert.equal(executorWords(record), true);
    assert.equal(executorWords(record), false, 'nothing was said since');
});

/* --- why a helper stands --- */

test('a standing helper keeps why it stands, in words and without its state\'s own; one that works, or that nobody confirms, none', () => {
    const record = { groupId: 'kid', isSubagent: true };
    const read = (states, seen = emptyWorkState()) => { const state = reconcileWorkState(seen, states && stateOf(states), 1); applyCardWorkViews([record], state); return state; };
    const because = (...codes) => ({ because: codes.map((code) => ({ code, text: SERVER_REASONS[code][''] })), task_attempt: 1 });
    read({ kid: member('paused', because('spending_limit', 'paused_by_owner')) });
    assert.equal(record.standingCause, 'Spending limit reached', 'the first of its reasons');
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
});

test('an older server sends none of it: a helper says what this page heard, else its state', async (t) => {
    const room = helperRoom(t, () => ({ messages: [rootRow(), row(said('kid', 'I read the store.', 5, { task_attempt: undefined }), 5)] }));
    await room.refresh();
    room.chat({ ...said('mute', '', 6), content: 'Subagent running (reader).', narration: false, role: 'system', system_type: 'subagent_started', subagent_event: 'running' });
    room.state({ kid: member('working', { queue_attempt: 1 }), mute: member('waiting', { queue_attempt: 1 }) });
    assert.deepEqual([room.chip('kid'), room.line('kid')], ['Working', 'I read the store.']);
    assert.deepEqual([room.chip('mute'), room.line('mute')], ['Waiting', '']);
    room.chat(said('kid', 'And the index.', 9, { task_attempt: undefined }));
    assert.equal(room.line('kid'), 'And the index.');
    room.chat({ role: 'assistant', is_progress: false, content: 'The report.', ts: at(20), task_id: 'kid', ...lineage('kid') });
    assert.deepEqual([room.chip('kid'), room.line('kid')], ['Done', 'The report.']);
});
