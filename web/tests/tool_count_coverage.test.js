// What a work card's tool count may claim (docs/DESIGN.md "Conversation activity block", #5771 R5): a host total
// vouches only for the calls it can have counted, a missed-frame gap is paid only by proof the same attempt can stand
// behind, a proven zero is said in Details without a row, and the folded row's retirement neither flashes nor paints a
// card its room let go. Record-level: the room's seams (`toolHistory`, `write`, `alive`) are stubbed.
import assert from 'node:assert/strict';
import test from 'node:test';
import { applyToolObservation, noteToolHostMetrics, toolEvidenceView } from '../modules/tool_evidence.js';
import { nextRevisionOrder } from '../modules/chat_timeline_order.js';
import { resayLiveCard, retireToolFoldRow, upsertToolFoldRow } from '../modules/chat_render_batch.js';
import { cardMetricFacts, foldCardMetrics, noteCardGap, selectCardAttempt } from '../modules/settled_card.js';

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
    // A read's own rows, never heard live, are what its aggregate counts (the bounded contract), in either row order.
    for (const carrierFirst of [false, true]) {
        const own = { groupId: TASK };
        noteToolHostMetrics(own, { calls: 230, readOrder: nextRevisionOrder(), evidence: { observations: settled(200, 30), coverage: bound } });
        const order = nextRevisionOrder(), rows = [{ calls: 231, readOrder: order }, { readOrder: order, evidence: { observations: settled(1, 230), coverage: bound } }];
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
