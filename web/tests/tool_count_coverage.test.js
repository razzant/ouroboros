// What a work card's tool count may claim (docs/DESIGN.md "Conversation activity block", #5771 R5): a host total
// vouches only for the calls it can have counted, a missed-frame gap is paid only by proof the same attempt can stand
// behind, a proven zero is said in Details without a row, and the folded row's retirement neither flashes nor paints a
// card its room let go. Record-level: the room's seams (`toolHistory`, `write`, `alive`) are stubbed.
import assert from 'node:assert/strict';
import test from 'node:test';
import { applyToolObservation, noteToolHostMetrics, toolEvidenceView } from '../modules/tool_evidence.js';
import { nextRevisionOrder } from '../modules/chat_timeline_order.js';
import { createLiveCardTimelineRenderer, resayLiveCard, retireToolFoldRow, upsertToolFoldRow } from '../modules/chat_render_batch.js';
import { buildTimelineItemHtml } from '../modules/chat_activity.js';
import { cardMetricFacts, foldCardMetrics, noteCardGap, selectCardAttempt } from '../modules/settled_card.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';

const TASK = 'turn-r5', TS = '2026-12-21T12:00:00Z';
const tick = () => new Promise(setImmediate);
const settled = (n, from = 0) => Array.from({ length: n }, (_, i) => ({ key: `tool:${TASK}:c${from + i + 1}`,
    tool: 'read_file', fact: 'settled', status: 'ok' }));
const live = (record, type, id, extra = {}) => applyToolObservation(record, { key: `tool:${TASK}:${id}`, tool: 'read_file',
    ...(type === 'start' ? { status: 'calling', live: true } : { fact: 'settled', status: 'ok' }), attempt: 1, ...extra });
const wholeRead = { source: 'logs/tools.jsonl', live_size: 10, live_window: 10, archives: 0, archives_available: 0, shown: 3, matched: 3 };
const globally = { ...wholeRead, archives: 3, archives_available: 5, archives_bounded: true };

// A card that selected its first attempt; `owed` is the room's recovery still owed (chat.js `toolRecovery`), `pending`
// its read while it is out (chat.js `toolHistory`).
const card = (attempt = 1) => {
    const record = { groupId: TASK, items: [], write: fn => fn(), pending: null, owed: false };
    record.toolHistory = () => record.pending;
    record.toolRecovery = () => record.owed;
    selectCardAttempt(record, attempt, nextRevisionOrder());
    return record;
};
const fold = (record, row, order) => {
    const projection = foldCardMetrics(record, row, cardMetricFacts(row, order));
    if (projection?.summary) upsertToolFoldRow(record, projection.summary, '12:00:00', TS);
    return projection;
};
const liveTotal = (record, n) => fold(record, { task_id: TASK, type: 'task_metrics_event', task_attempt: 1, tool_calls: n });
const summary = (record, n, coverage, order, extra = {}) => fold(record, { task_id: TASK, role: 'system', system_type: 'task_summary',
    task_attempt: record.cardAttempt, tool_calls: n, tool_evidence: { observations: settled(n), legacy: { calls: 0 }, coverage }, ...extra }, order);
const progress = (record, observations, coverage, order, extra = {}) => fold(record, { task_id: TASK, role: 'system',
    system_type: 'task_evidence', task_attempt: 1, text: '', tool_evidence: { observations, legacy: { calls: 0 }, coverage }, ...extra }, order);
const said = record => [toolEvidenceView(record.toolFold).headline, record.toolCallsAtLeast];

// Astra R4: a running task's aggregate (230) over the newest 200 journal rows, then a distinct live invocation.
test('an aggregate stated before a live start stays a known minimum, and the start stays calling, until a total covers it', () => {
    const record = { groupId: TASK };
    const read = nextRevisionOrder();
    noteToolHostMetrics(record, { calls: 230, readOrder: read,
        evidence: { observations: settled(200, 30), coverage: { ...wholeRead, shown: 200, matched: 230 } } });
    assert.equal(toolEvidenceView(record.toolFold).headline, '230 tool calls', 'the newest listed calls are a bound');
    live(record, 'start', 'c231');
    let view = toolEvidenceView(record.toolFold);
    assert.deepEqual([view.headline, view.phase, view.atLeast], ['≥230 tool calls', 'calling', true],
        'the total may or may not count the new call: a minimum, and the call runs');
    live(record, 'settle', 'c231');
    view = toolEvidenceView(record.toolFold);
    assert.deepEqual([view.headline, view.phase], ['≥230 tool calls', 'result'], 'its settlement covers nothing');
    // The same aggregate again, in a read sent after it settled: it counts nothing new.
    noteToolHostMetrics(record, { calls: 230, readOrder: nextRevisionOrder(), evidence: { observations: [] } });
    assert.equal(toolEvidenceView(record.toolFold).headline, '≥230 tool calls', 'a repeated aggregate covers no later call');
    noteToolHostMetrics(record, { calls: 231 });
    assert.equal(toolEvidenceView(record.toolFold).headline, '231 tool calls', 'the attempt\'s live end-of-attempt total covers it');
    // Repeated ids never count twice, and a call a read carried stays covered by that read's total.
    live(record, 'start', 'c231'); live(record, 'start', 'c40');
    assert.equal(toolEvidenceView(record.toolFold).headline, '231 tool calls');
});

// The same through reads only (#5771 R5): a running aggregate counts delivered results, and the gateway joins it to
// the journal separately, so a later bounded read covers no call heard live, whether its value rises or its journal
// carries that call's settlement; its own rows that no live frame told of are its contract. The attempt's recorded
// total is its last word.
test('a later bounded read covers no call heard live, only its own rows; the recorded total covers all', () => {
    const record = { groupId: TASK };
    const bound = { ...wholeRead, shown: 200, matched: 232 };
    const read = (calls, observations = [], extra = {}) => noteToolHostMetrics(record, { calls, readOrder: nextRevisionOrder(),
        evidence: { observations, coverage: bound }, ...extra });
    read(230, settled(200, 30));
    live(record, 'start', 'c231'); live(record, 'settle', 'c231');
    read(231);
    assert.equal(toolEvidenceView(record.toolFold).headline, '≥231 tool calls', 'a rise alone covers nothing heard live');
    read(231, settled(200, 31));
    assert.equal(toolEvidenceView(record.toolFold).headline, '≥231 tool calls', 'nor does its journal carrying the settlement');
    live(record, 'start', 'c232');
    read(231, [{ key: `tool:${TASK}:c232`, tool: 'read_file', fact: 'started', status: 'unknown' }]);
    let view = toolEvidenceView(record.toolFold);
    assert.deepEqual([view.headline, view.phase], ['≥231 tool calls', 'calling'], 'nor a running call its journal started');
    read(231, [], { stated: true });
    view = toolEvidenceView(record.toolFold);
    assert.deepEqual([view.headline, view.atLeast], ['231 tool calls', false],
        'the attempt\'s recorded total covers it: its last word, the call among those it counts');
    // Either carrier order, when the task's scope agrees with the running scalar. A split read can exceed it (below).
    for (const carrierFirst of [false, true]) {
        const own = { groupId: TASK }, matching = matched => ({ ...bound, matched });
        noteToolHostMetrics(own, { calls: 230, readOrder: nextRevisionOrder(), evidence: { observations: settled(200, 30), coverage: matching(230) } });
        const order = nextRevisionOrder();
        const rows = [{ calls: 231, readOrder: order }, { readOrder: order, evidence: { observations: settled(1, 230), coverage: matching(231) } }];
        for (const row of carrierFirst ? rows : rows.reverse()) noteToolHostMetrics(own, row);
        assert.equal(toolEvidenceView(own.toolFold).headline, '231 tool calls', `its own new row counted (${carrierFirst ? 'count' : 'journal'} first)`);
    }
});

test('a total that identifies every call it counts keeps a later live start exact and calling', () => {
    const record = { groupId: TASK };
    noteToolHostMetrics(record, { calls: 3, readOrder: nextRevisionOrder(),
        evidence: { observations: settled(3), coverage: wholeRead } });
    live(record, 'start', 'c4');
    const view = toolEvidenceView(record.toolFold);
    assert.deepEqual([view.headline, view.phase, view.atLeast], ['4 tool calls', 'calling', false]);
});

// Parent R5 (#5771): c231 and c232 run past a bounded running aggregate and only c231 settles. A later bounded read
// raises the floor to 231 but cannot stand for c232, still running, nor for c231, heard live: the count stays a minimum
// and c232 calling, in either order of the first bound and the starts, until a terminal total or a whole read.
test('a bounded running read raises the floor but never covers a call heard live or still running, in either order', () => {
    const key = id => `tool:${TASK}:${id}`;
    const bound = (matched) => ({ ...wholeRead, shown: 200, matched });
    const read = (record, calls, observations, coverage) => noteToolHostMetrics(record,
        { calls, readOrder: nextRevisionOrder(), evidence: { observations, coverage } });
    const second = record => read(record, 231, [...settled(199, 32),
        { key: key('c232'), tool: 'read_file', fact: 'started', status: 'unknown' }], bound(232));
    const state = record => { const view = toolEvidenceView(record.toolFold); return [view.headline, view.phase]; };
    for (const startsFirst of [false, true]) {
        const label = startsFirst ? 'starts before the first bound' : 'starts after the first bound';
        const record = card();  // Same selected attempt; a newer ordinal must not be what keeps calling.
        if (startsFirst) { live(record, 'start', 'c231'); live(record, 'start', 'c232'); }
        read(record, 230, settled(200, 30), bound(230));
        if (!startsFirst) {
            assert.deepEqual(state(record), ['230 tool calls', 'result'], `${label}: the bound alone is exact`);
            live(record, 'start', 'c231'); live(record, 'start', 'c232');
        }
        assert.deepEqual(state(record), ['≥230 tool calls', 'calling'], `${label}: a running call is in no delivered count`);
        live(record, 'settle', 'c231');
        assert.deepEqual(state(record), ['≥230 tool calls', 'calling'], label);
        second(record);
        assert.deepEqual(state(record), ['≥231 tool calls', 'calling'], `${label}: the floor rises, c232 still runs`);
        assert.equal(record.toolFold.calls.get(key('c232')).status, 'calling');
        live(record, 'settle', 'c232');
        assert.deepEqual(state(record), ['≥231 tool calls', 'result'], `${label}: its settlement is in no count read before it`);
        noteToolHostMetrics(record, { calls: 232 });
        assert.deepEqual(state(record), ['232 tool calls', 'result'], `${label}: the live end-of-attempt total covers both`);
        live(record, 'settle', 'c231'); live(record, 'start', 'c100');
        assert.deepEqual(state(record), ['232 tool calls', 'result'], `${label}: a delayed frame of a known call adds nothing`);
    }
    // A whole read identifies every call: it is exact at once, a call still running included.
    const whole = card();
    read(whole, 230, settled(200, 30), bound(230));
    live(whole, 'start', 'c231'); live(whole, 'start', 'c232'); live(whole, 'settle', 'c231');
    second(whole);
    read(whole, 231, [...settled(231), { key: key('c232'), tool: 'read_file', fact: 'started', status: 'unknown' }],
        { ...wholeRead, shown: 232, matched: 232 });
    assert.deepEqual(state(whole), ['232 tool calls', 'calling'], 'a whole read counts every call, the running one too');
});

// Neon R4: a completed attempt's recorded total in a read sent since the gap proves it, even if the archive is bounded
// only globally; a read sent before the gap, a failed read and a retry do not.
test('a recorded single-attempt total read since a gap pays it under a global bound only', () => {
    const exact = card();
    progress(exact, settled(2), wholeRead);
    noteCardGap(exact);
    assert.deepEqual(said(exact), ['≥2 tool calls', 2]);
    summary(exact, 7, { ...globally, shown: 7, matched: 7 }, nextRevisionOrder());
    assert.deepEqual(said(exact), ['7 tool calls', null], 'the attempt recorded its whole count');

    const early = card();
    progress(early, settled(2), wholeRead);
    const before = nextRevisionOrder();
    noteCardGap(early);
    summary(early, 7, { ...globally, shown: 7, matched: 7 }, before);
    assert.deepEqual(said(early), ['≥7 tool calls', 7], 'a read sent before the gap proves nothing after it');

    const torn = card();
    progress(torn, settled(2), wholeRead);
    noteCardGap(torn);
    summary(torn, 7, { ...globally, shown: 7, matched: 7, gaps: ['torn_archive_line'] }, nextRevisionOrder());
    assert.equal(said(torn)[1], 7, 'a failed read is no proof');

    const retried = card(2);
    progress(retried, settled(2), wholeRead, nextRevisionOrder(), { task_attempt: 2 });
    noteCardGap(retried);
    summary(retried, 7, { ...globally, shown: 7, matched: 7 }, nextRevisionOrder());
    assert.equal(said(retried)[1], 7, 'after a retry one attempt\'s total covers no journal');
});

// Helium R4: a live total landing while the room's recovery is owed may belong to an attempt the gap superseded.
// Only this gap's held total, paid by a sound read since the gap that folds a row numbered with the card's attempt.
test('a live total during recovery is held for its gap until a sound same-attempt read since the gap', () => {
    const gapped = () => {
        const record = card();
        progress(record, settled(3), wholeRead);
        noteCardGap(record);
        record.owed = true;
        liveTotal(record, 3);
        return record;
    };
    const held = gapped();
    assert.deepEqual(said(held), ['≥3 tool calls', 3], 'recovery is still owed');
    held.owed = false;
    progress(held, settled(3), globally, nextRevisionOrder());
    assert.deepEqual(said(held), ['3 tool calls', null], 'the recovery read shows no newer attempt: the held total pays');

    const out = card();
    progress(out, settled(3), wholeRead);
    noteCardGap(out);
    out.pending = new Promise(() => {});
    liveTotal(out, 3);
    assert.deepEqual(said(out), ['≥3 tool calls', 3], 'without a recovery seam, a read out holds it too');

    const superseded = gapped();
    progress(superseded, settled(1, 3).map(row => ({ ...row, attempt: 2 })), globally, nextRevisionOrder(), { task_attempt: 2 });
    assert.equal(said(superseded)[1], 4, 'the recovery read shows attempt 2: the held total proves nothing');

    const torn = gapped();
    progress(torn, settled(3), { ...globally, gaps: ['torn_archive_line'] }, nextRevisionOrder());
    assert.equal(said(torn)[1], 3, 'a read whose scope failed pays nothing');

    const early = gapped();
    progress(early, settled(3), globally, early.toolFold.gap - 1);
    assert.equal(said(early)[1], 3, 'a read sent before the gap pays nothing');

    const unnumbered = gapped();
    progress(unnumbered, settled(3), globally, nextRevisionOrder(), { task_attempt: undefined });
    assert.equal(said(unnumbered)[1], 3, 'a row that names no attempt does not corroborate it');

    const renewed = gapped();
    renewed.owed = false;
    noteCardGap(renewed);
    progress(renewed, settled(3), globally, nextRevisionOrder());
    assert.equal(said(renewed)[1], 3, 'a total held for an earlier gap pays no later one');

    const quiet = card();
    progress(quiet, settled(3), wholeRead);
    noteCardGap(quiet);
    liveTotal(quiet, 3);
    assert.deepEqual(said(quiet), ['3 tool calls', null], 'nothing owed: a covering live total pays at once');
});

// Astra + Neon R4: an explicit zero of the card's own attempt after a gap with no prior journal, in both orders.
test('a proven zero after a gap is said in Details in either order, never as a row, and an unproven one is not', () => {
    const narrated = () => { const record = card(); noteCardGap(record); return record; };
    // Live zero first, while recovery is out; the read since is bounded only globally.
    const first = narrated();
    first.owed = true;
    liveTotal(first, 0);
    assert.deepEqual([first.attemptMetrics.toolCalls, first.toolCalls ?? null], [0, null], 'not yet proven');
    first.owed = false;
    summary(first, 0, { ...globally, shown: 0, matched: 0 }, nextRevisionOrder());
    assert.deepEqual([first.toolCalls, first.toolCallsAtLeast, first.items.length], [0, null, 0]);
    // The read first (the task still running, its scope only), then the live zero.
    const second = narrated();
    progress(second, [], { ...globally, shown: 0, matched: 0 }, nextRevisionOrder());
    assert.equal(second.toolCalls ?? null, null);
    liveTotal(second, 0);
    assert.deepEqual([second.toolCalls, second.toolCallsAtLeast, second.items.length], [0, null, 0]);
    // A retry's zero proves no journal.
    const retried = card(2);
    noteCardGap(retried);
    fold(retried, { task_id: TASK, type: 'task_metrics_event', task_attempt: 2, tool_calls: 0 });
    assert.equal(retried.toolCalls ?? null, null);
});

// Neon R4: a new attempt over a journal holding only a call proven not started retires the row, keeping the fold.
test('a new attempt over only a not-started call retires the folded row instead of saying history incomplete', async () => {
    const record = card();
    record.paintTimeline = () => {};
    liveTotal(record, 1);
    upsertToolFoldRow(record, toolEvidenceView(record.toolFold), '12:00:00', TS);
    applyToolObservation(record, { key: `tool:${TASK}:x1`, tool: 'read_file', fact: 'settled', status: 'interrupted',
        notStarted: true, attempt: 1 });
    assert.equal(record.items.length, 1);
    selectCardAttempt(record, 2, nextRevisionOrder());
    await tick();
    assert.deepEqual([record.items.length, record.toolFold.calls.size], [0, 1]);
});

test('a retiring row says its read in the current language, waits for no read once a zero is proven, and paints nothing for a card let go', async () => {
    const row = record => record.items.find(item => item.dedupeKey === `tools|${TASK}`);
    const make = () => {
        const record = { groupId: TASK, items: [], paints: 0, pending: null };
        record.toolHistory = () => record.pending;
        record.paintTimeline = () => { record.paints++; };
        record.paintNotes = () => {};
        noteToolHostMetrics(record, { calls: 2 });
        upsertToolFoldRow(record, toolEvidenceView(record.toolFold), '12:00:00', TS);
        return record;
    };
    // The placeholder follows a language change.
    const waiting = make();
    let release;
    waiting.pending = new Promise(resolve => { release = resolve; });
    retireToolFoldRow(waiting, { displayCount: null });
    assert.equal(row(waiting).fullBody, 'Loading saved history…');
    row(waiting).headline = row(waiting).fullBody = 'stale words';
    resayLiveCard(waiting, () => {}, toolEvidenceView);
    assert.deepEqual([row(waiting).headline, row(waiting).fullBody], ['Tool calls', 'Loading saved history…']);
    // A zero proven meanwhile retires it at once, before the read settles.
    retireToolFoldRow(waiting, { displayCount: 0 });
    await tick();
    assert.equal(row(waiting), undefined);
    release();
    // A proven zero never paints the placeholder.
    const proven = make();
    proven.pending = new Promise(() => {});
    const paints = proven.paints;
    retireToolFoldRow(proven, { displayCount: 0 });
    assert.notEqual(row(proven)?.fullBody, 'Loading saved history…');
    await tick();
    assert.deepEqual([row(proven), proven.paints], [undefined, paints + 1]);
    // A card its room let go leaves its model only.
    const gone = make();
    gone.alive = () => false;
    const before = gone.paints;
    retireToolFoldRow(gone, { displayCount: 0 });
    await tick();
    assert.deepEqual([row(gone), gone.paints], [undefined, before]);
});

test('R5: the running total of a retry never rests a distinct live start', () => {
    const make = () => {
        const record = card(2);
        progress(record, settled(1), { ...wholeRead, shown: 1, matched: 1 }, nextRevisionOrder(), { task_attempt: 2, tool_calls: 1 });
        return record;
    };
    const phase = record => toolEvidenceView(record.toolFold).phase;
    const start = record => live(record, 'start', 'c2', { attempt: 2 });
    const settles = make();
    start(settles);
    assert.equal(phase(settles), 'calling', 'was result under an A2 scalar of 1 and an unnumbered replayed settlement');
    live(settles, 'settle', 'c2', { attempt: 2 });
    assert.equal(phase(settles), 'result');
    const waits = make();
    start(waits);
    applyToolObservation(waits, { key: `tool:${TASK}:c2`, fact: 'wait_ended', attempt: 2 });
    assert.equal(phase(waits), 'result', 'its own wait has ended');
    const covered = make();
    start(covered);
    fold(covered, { task_id: TASK, type: 'task_metrics_event', task_attempt: 2, tool_calls: 2 });
    assert.equal(phase(covered), 'result', 'its own terminal total covers it');
    const failed = make();
    start(failed);
    applyToolObservation(failed, { key: `tool:${TASK}:c3`, tool: 'read_file', fact: 'settled', status: 'error', attempt: 2 });
    assert.equal(phase(failed), 'warn', 'a warning leads');
    const older = make();
    live(older, 'start', 'c0', { attempt: 1 });
    assert.equal(older.toolFold.calls.get(`tool:${TASK}:c0`).status, 'unknown');
    start(older);
    selectCardAttempt(older, 3, nextRevisionOrder());
    assert.equal(phase(older), 'result', 'a newer attempt rests the previously running call');
});

test('R5: a bounded running read that matched more than its total states a minimum', () => {
    const read = (matched, extra = {}) => {
        const record = card();
        noteToolHostMetrics(record, { calls: 230, readOrder: nextRevisionOrder(),
            evidence: { observations: settled(200, 30), coverage: { ...wholeRead, shown: 200, matched } }, ...extra });
        const view = toolEvidenceView(record.toolFold);
        return [view.headline, view.atLeast];
    };
    assert.deepEqual(read(231), ['≥230 tool calls', true], 'was exact 230; matched 231 does not mean 231 executions');
    assert.deepEqual(read(230), ['230 tool calls', false]);
    assert.deepEqual(read(231, { stated: true }), ['230 tool calls', false], 'an adequate recorded total counts executions');
});

test('R5: a running scalar over a short or torn journal stays a minimum after a distinct live call', () => {
    const short = { ...wholeRead, shown: 2, matched: 2 };
    for (const coverage of [short, { ...short, gaps: ['torn_archive_line'] }]) {
        const record = card();
        noteToolHostMetrics(record, { calls: 3, readOrder: nextRevisionOrder(), evidence: { observations: settled(2), coverage } });
        live(record, 'start', 'c4');
        const start = toolEvidenceView(record.toolFold);
        assert.deepEqual([start.headline, start.phase], ['≥3 tool calls', 'calling'], 'was exact 3 and result');
        live(record, 'settle', 'c4');
        const ended = toolEvidenceView(record.toolFold);
        assert.deepEqual([ended.headline, ended.phase], ['≥3 tool calls', 'result']);
        noteToolHostMetrics(record, { readOrder: nextRevisionOrder(), evidence: {
            observations: [...settled(2), ...settled(1, 3)], coverage: wholeRead } });
        assert.equal(toolEvidenceView(record.toolFold).headline, '≥3 tool calls', 'a journal by itself cannot replace that scalar’s scope');
        noteToolHostMetrics(record, { calls: 4 });
        assert.equal(toolEvidenceView(record.toolFold).headline, '4 tool calls');
    }
    const known = card();
    noteToolHostMetrics(known, { calls: 3, readOrder: nextRevisionOrder(), evidence: { observations: settled(3), coverage: wholeRead } });
    live(known, 'start', 'c4');
    const view = toolEvidenceView(known.toolFold);
    assert.deepEqual([view.headline, view.phase], ['4 tool calls', 'calling'], 'c1, c2, c3, then c4');
});

for (const attempt of [1, 2]) test(`R5: repeating a running scalar does not identify a missing settlement (attempt ${attempt})`, () => {
    const record = card(attempt), start = { key: `tool:${TASK}:c4`, tool: 'read_file', fact: 'started', status: 'unknown' };
    const read = (observations, total) => progress(record, observations,
        { ...wholeRead, shown: observations.length, matched: observations.length }, nextRevisionOrder(),
        { task_attempt: attempt, ...(total === undefined ? {} : { tool_calls: total }) });
    const shown = () => [record.toolCalls, record.toolCallsAtLeast, record.items[0]?.headline, record.items[0]?.phase];
    read(settled(2), 3);
    // Before c4, the first attempt can use the reported count. On retry an earlier attempt can add unseen work.
    assert.deepEqual(shown(), attempt === 1 ? [3, null, '3 tool calls', 'result'] : [3, 3, '≥3 tool calls', 'result']);
    upsertToolFoldRow(record, live(record, 'start', 'c4', { attempt }), '12:00:00', TS);
    const liveStart = shown();
    read([...settled(2), start], 3);
    assert.deepEqual([liveStart, shown()], [[3, 3, '≥3 tool calls', 'calling'], [3, 3, '≥3 tool calls', 'calling']],
        'the third journal entry is a start; neither observation identifies the missing settlement');

    read([...settled(3), start], 3);
    assert.deepEqual(shown(), [4, null, '4 tool calls', 'calling'], 'the covering read identifies c1–c3; c4 is still running');
    read([...settled(3), start]);
    assert.deepEqual(shown(), [4, null, '4 tool calls', 'calling'], 'a journal-only read keeps the aggregate’s existing proof');
});

test('R5: a settled earlier carrier proves the total, while a general terminal stamp cannot', () => {
    const completed = { task_terminal_status: 'completed', outcome_final: true,
        tool_errors: 0, routing_tool_calls: 0, completion_tool_calls: 0 };
    for (const [shape, row] of [['evidence', {}], ['progress', { system_type: '', is_progress: true, role: 'assistant' }]]) {
        const zero = extra => {
            const record = card();
            noteCardGap(record);
            progress(record, [], { ...globally, shown: 0, matched: 0 }, nextRevisionOrder(), { ...completed, ...row, tool_calls: 0, ...extra });
            return [record.toolCalls ?? null, record.toolCallsAtLeast ?? null, record.items.length];
        };
        assert.deepEqual(zero({}), [0, null, 0], `${shape}: proved zero in Details with no row`);
        for (const extra of [{ tool_errors: undefined }, { completion_tool_calls: undefined },
            { task_phase: 'finalizing', outcome_final: false }, { task_attempt: undefined }, { task_terminal_status: 'running' }]) {
            assert.deepEqual(zero(extra), [null, null, 0], `${shape}: no proof of zero (${JSON.stringify(extra)})`);
        }
        const paid = card();
        progress(paid, settled(2), wholeRead);
        noteCardGap(paid);
        progress(paid, settled(3), globally, nextRevisionOrder(), { ...completed, ...row, tool_calls: 3 });
        assert.deepEqual(said(paid), ['3 tool calls', null], `${shape}: final assistant bubble need not repeat the total`);
    }
});

test('R5: a sound same-attempt read pays a gap when a global archive bound leaves all of this task’s calls identified', () => {
    const afterGap = (observations, coverage, attempt = 1) => {
        const record = card(attempt);
        const earlier = { ...wholeRead, shown: 2, matched: 2 };
        progress(record, settled(2), earlier, nextRevisionOrder(), { task_attempt: attempt });
        noteCardGap(record);
        progress(record, observations, coverage, nextRevisionOrder(), { task_attempt: attempt, tool_calls: 3 });
        return record;
    };
    const exact = afterGap(settled(3), globally);
    assert.deepEqual(said(exact), ['3 tool calls', null]);
    assert.match(toolEvidenceView(exact.toolFold).fullBody, /^Only recent tool history was read\./);
    assert.equal(said(afterGap(settled(2), { ...globally, shown: 2 }))[1], 3, 'the task itself is short');
    assert.equal(said(afterGap(settled(3), { ...globally, gaps: ['torn_archive_line'] }))[1], 3, 'a failed read proves nothing');
    assert.equal(said(afterGap(settled(3), globally, 2))[1], 3, 'a selected total says nothing about earlier attempts');
});

test('R5: the stable tool line key scopes its ARIA body to each retained card', t => {
    const prior = installDom();
    t.after(() => restoreDom(prior));
    const item = { lineKey: `tools|${TASK}`, dedupeKey: `tools|${TASK}`, phase: 'result', headline: '2 tool calls',
        fullHeadline: '2 tool calls', body: '', fullBody: 'read_file ×2', bodyFormat: 'text' };
    const room = () => ({ groupId: TASK, expandedLineKeys: new Set([item.lineKey]), timelineEl: {} });
    const ids = record => {
        const html = buildTimelineItemHtml(item, record);
        return [html.match(/\saria-controls="([^"]+)"/)[1], html.match(/\sid="([^"]+)"/)[1]];
    };
    const main = room(), project = room();
    const [mainControl, mainBody] = ids(main), [projectControl, projectBody] = ids(project);
    assert.equal(mainControl, mainBody);
    assert.equal(projectControl, projectBody);
    assert.notEqual(mainBody, projectBody, 'the Project control cannot resolve to the retained Main body');
    assert.deepEqual(ids(main), [mainControl, mainBody], 'a repaint does not change the target');
});

test('R5: retiring a tool line while away owes Notes with the existing return paint', async () => {
    const owed = [];
    const make = away => {
        const record = { groupId: TASK, items: [], paints: 0, notes: 0 };
        record.paintTimeline = () => { record.paints++; };
        record.paintNotes = () => { record.notes++; };
        record.oweToolRetirement = () => { owed.push(record.items.length); return away; };
        noteToolHostMetrics(record, { calls: 2 });
        upsertToolFoldRow(record, toolEvidenceView(record.toolFold), '12:00:00', TS);
        return record;
    };
    const away = make(true);
    retireToolFoldRow(away, { displayCount: 0 });
    await tick();
    assert.deepEqual([away.items.length, away.paints, away.notes, owed], [0, 0, 0, [0]]);
    const present = make(false);
    retireToolFoldRow(present, { displayCount: 0 });
    await tick();
    assert.deepEqual([present.items.length, present.paints, present.notes], [0, 1, 1]);
    const renderer = createLiveCardTimelineRenderer({ withStableViewport: fn => fn(), buildTimelineItemHtml: () => '',
        isReplayActive: () => true });
    let delivered = 0;
    const kept = { timelineEl: { children: [] } };
    renderer.oweTimeline(kept, () => { delivered++; });
    renderer.oweTimeline(kept);
    renderer.drawOwedTimelines();
    renderer.drawOwedTimelines();
    assert.equal(delivered, 1, 'a plain second owe cannot discard Notes, and a second draw cannot repeat it');
    const released = { timelineEl: { children: [] } };
    renderer.oweTimeline(released, () => { delivered++; });
    renderer.releaseTimeline(released);
    renderer.drawOwedTimelines();
    assert.equal(delivered, 1, 'disposing a card drops its pending callback');
});
