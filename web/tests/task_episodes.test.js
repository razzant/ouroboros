// Continue episodes (task_episodes.js; owner QB = A): the host's admitted successor is the next episode of the SAME
// card. The chain is the host's explicit fact only; every episode is one meta line; the successor's card takes the
// predecessor's first name, and in Main (only there) its place; the predecessor folds away.
import assert from 'node:assert/strict';
import test, { after, before } from 'node:test';
import { episodeHead, admittedSuccessor, createTaskEpisodes, episodeSpan, namedFacts, noteEpisodeFacts, renderEpisodes } from '../modules/task_episodes.js';
import { acceptLiveFrame, closingLine, replayedTerminalRecords, selectCardAttempt, syncClosingSentence } from '../modules/settled_card.js';
import { renderLiveCardMeta } from '../modules/chat_activity.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';
import { insertTimelineNode } from '../modules/chat_render_batch.js';
import { anchorCard, nodePlace } from '../modules/chat_timeline_order.js';
import { applyPayload, setMissTransport } from '../modules/i18n.js';

// The browser's text serializer, as utils.escapeHtmlText reads it back.
let priorDocument;
before(() => {
    priorDocument = globalThis.document;
    globalThis.document = { createElement: () => ({ set textContent(value) {
        this.innerHTML = String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
    } }) };
});
after(() => { globalThis.document = priorDocument; });

test('only the host\'s explicit, admitted chain counts', () => {
    assert.equal(admittedSuccessor({ continued_by: { state: 'admitted', successor_task_id: 's-1' } }), 's-1');
    assert.equal(admittedSuccessor({ continuation_offer: { state: 'admitted', successor_task_id: 's-2' } }), 's-2');
    assert.equal(admittedSuccessor({ continuation_offer: { state: 'bound', successor_task_id: 's-3' } }), '',
        'a bound but unadmitted claim is not an episode yet');
    // The claim names its successor before admission (owner_continue.claim_on_predecessor): bound is pending.
    assert.equal(admittedSuccessor({ continued_by: { state: 'bound', successor_task_id: 's-4', action_nonce: 'n-4' } }), '',
        'a bound continued_by claim is not an episode either');
    assert.equal(admittedSuccessor({ continued_by: { successor_task_id: 's-5' } }), '', 'a claim without its state proves nothing');
    assert.equal(admittedSuccessor({ task_name: 'Continue: Audit' }), '', 'a name is not a chain');
    assert.equal(admittedSuccessor(null), '');
});

test('one attempt\'s facts: when it started, when and how it ended, its cause in the shared words', () => {
    let episode = noteEpisodeFacts({}, { terminal_time: { attempt: { started_at: '2026-10-10T17:33:00Z' } } });
    assert.equal(episode.started, '2026-10-10T17:33:00Z');
    episode = noteEpisodeFacts(episode, { system_type: 'task_summary', status: 'failed', ts: '2026-10-10T18:15:00Z',
        reason_code: 'provider_failure', terminal_time: { source: 'executor_terminal', occurred_at: '2026-10-10T18:15:00Z' } });
    assert.equal(episode.ended, '2026-10-10T18:15:00Z');
    assert.equal(episode.phase, 'cancelled');
    assert.equal(episode.cause, 'The model provider failed to answer, so the task could not finish');
    assert.deepEqual(episode.codes, [], 'a cause in words leaves nothing for the details');
    // Owner 2A: a code no sentence describes yet reads neutrally; its exact code rides for the card's details.
    const unknown = noteEpisodeFacts(episode, { system_type: 'task_summary', status: 'failed', reason_code: 'example_new_reason' });
    assert.deepEqual([unknown.cause, unknown.codes], ['The recorded reason has no description yet.', ['example_new_reason']]);
    // A fact that asks nothing of a person stays in the attempt's own Details, never beside its Done.
    const unchecked = noteEpisodeFacts({}, { system_type: 'task_summary', status: 'completed', wake_summary: 'The totals match.',
        outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' }, objective: { status: 'pass', warnings: ['receipt_absent'] } } });
    assert.deepEqual([unchecked.phase, unchecked.cause, unchecked.summary], ['done', '', 'The totals match.']);
    assert.equal(noteEpisodeFacts(episode, { suggested_name: 'Check totals' }).name, 'Check totals');
    assert.equal(noteEpisodeFacts({ name: 'Retained name' }, {}).name, 'Retained name');
    assert.deepEqual(noteEpisodeFacts({}, { suggested_name: 'A subject', wake_summary: 'Sent the partial status.' }),
        { name: 'A subject', summary: 'Sent the partial status.', started: '' }, 'the closing sentence is its own fact');
    // Only a row of the work's own record names it by its `title`: a links row's is its heading, another System row's its own.
    for (const own of [{ status: 'completed' }, { type: 'task_done' }, { system_type: 'task_summary' }, { system_type: 'task_evidence' }]) {
        assert.equal(noteEpisodeFacts({}, { title: 'Check totals', ...own }).name, 'Check totals', JSON.stringify(own));
    }
    for (const other of [{ msg_type: 'links' }, { msg_type: 'card' }, { system_type: 'acceptance_late_settlement' }]) {
        assert.equal(noteEpisodeFacts({}, { title: 'Export options', ...other }).name, undefined, JSON.stringify(other));
        assert.equal(noteEpisodeFacts({ name: 'Check totals' }, { title: 'Export options', ...other }).name, 'Check totals');
    }
});

test('an episode keeps its observed cancellation, explicit unknown or legacy receipt across replay', () => {
    const row = { status: 'cancelled', system_type: 'task_summary', started_at: '2026-10-10T17:00:00Z',
        ts: '2026-10-12T19:45:00Z' };
    const unknown = { ...row, terminal_time: { source: 'unknown', occurred_at: null } };
    const cancel = { ...row, terminal_time: { source: 'supervisor_cancel', occurred_at: '2026-10-10T18:00:00Z' } };
    const fold = (...rows) => rows.reduce(noteEpisodeFacts, {});
    const legacy = fold(row);
    assert.deepEqual([legacy.ended, legacy.endSource, legacy.addedAt], ['', 'unknown', row.ts],
        'the receipt time is not an occurred_at');
    const legacyLine = lines();
    renderEpisodes(legacyLine, [legacy, legacy]);
    assert.equal((legacyLine.innerHTML.match(/End time not recorded · added /g) || []).length, 2);
    assert.doesNotMatch(legacyLine.innerHTML, /since /);
    for (const gap of [unknown, { ...row, terminal_time: null }, { ...cancel, terminal_time: { ...cancel.terminal_time, occurred_at: 'bad' } }]) {
        for (const episode of [fold(row, gap), fold(gap, row)]) {
            assert.deepEqual([episode.ended, episode.endSource, episode.addedAt], ['', 'unknown', row.ts]);
            const el = lines();
            renderEpisodes(el, [episode, episode]);
            assert.equal((el.innerHTML.match(/End time not recorded · added /g) || []).length, 2);
            assert.doesNotMatch(el.innerHTML, /since /);
        }
    }
    for (const episode of [fold(unknown, cancel, row), fold(cancel, row, unknown)]) {
        assert.equal(episode.ended, cancel.terminal_time.occurred_at);
        const el = lines();
        renderEpisodes(el, [{}, episode]);
        assert.match(el.innerHTML, /Started .* · Cancelled /);
        assert.doesNotMatch(el.innerHTML, /since |added |Oct 12/);
    }
    for (const transient of [{ ...row, task_phase: 'finalizing' }, { ...row, outcome_final: false },
        { status: 'cancel_requested', ts: row.ts }]) assert.equal(fold(transient).finished, undefined);
    const reopened = noteEpisodeFacts(legacy, { type: 'task_started', task_attempt: 2,
        started_at: '2026-10-13T08:00:00Z' });
    assert.equal(reopened.started, '2026-10-13T08:00:00Z');
    for (const key of ['ended', 'endSource', 'addedAt', 'finished', 'phase']) {
        assert.equal(Object.hasOwn(reopened, key), false, `${key} belongs to the old attempt`);
    }
    assert.equal(noteEpisodeFacts(reopened, row), reopened, 'an unnumbered late replay restores none of it');
});

test('an episode\'s time reads as the chat clock does', () => {
    const at = (h, m, d = 10) => new Date(2026, 9, d, h, m).getTime();
    assert.equal(episodeSpan(at(17, 33), at(18, 15)), '17:33–18:15');
    assert.equal(episodeSpan(at(19, 42), at(2, 59, 11)), '19:42–02:59 next day');
    assert.equal(episodeSpan(at(19, 42), ''), 'since 19:42');
    assert.equal(episodeSpan('', ''), '');
});

test('only positive live evidence reopens an unnumbered terminal', () => {
    const finished = () => ({ isSubagent: false, finished: true, cardAttempt: undefined,
        replayedEnding: { attempt: undefined }, root: { dataset: { finished: '1' } } });
    const start = { type: 'task_started', task_id: 'retry', task_attempt: 2 };
    const current = finished();
    assert.equal(acceptLiveFrame(start, false, () => current), true);
    assert.deepEqual([current.finished, current.cardAttempt, current.root.dataset.finished], [false, 2, '0']);
    for (const [row, replayActive] of [
        [{ ...start, _historical: true }, false], [start, true], [{ ...start, task_attempt: undefined }, false],
    ]) {
        const doubtful = finished();
        assert.equal(acceptLiveFrame(row, replayActive, () => doubtful), true);
        assert.equal(doubtful.finished, true);
        assert.equal(doubtful.cardAttempt, undefined);
    }
    const same = finished();
    same.cardAttempt = 2;
    assert.equal(acceptLiveFrame(start, false, () => same), false, 'the same attempt is not positive evidence of a reopen');
    assert.equal(same.finished, true);
});

for (const [name, currentAttempt, currentTime, expectedEnd] of [
    ['a numbered current outcome keeps its own observed time', 2,
        { v: 1, source: 'executor_terminal', occurred_at: '2026-11-18T10:20:00Z',
            attempt: { task_attempt: 2, started_at: '2026-11-18T10:00:00Z' } }, '2026-11-18T10:20:00Z'],
    ['an unnumbered current outcome keeps its own observed time', undefined,
        { v: 1, source: 'executor_terminal', occurred_at: '2026-11-18T10:20:00Z',
            attempt: { started_at: '2026-11-18T10:00:00Z' } }, '2026-11-18T10:20:00Z'],
    ['an unnumbered current outcome with unknown time never borrows the publication\'s', undefined,
        { v: 1, source: 'unknown', occurred_at: null, attempt: {} }, ''],
]) test(`replay joins only one attempt's facts: ${name}`, () => {
    const oldTime = { v: 1, source: 'executor_terminal', occurred_at: '2026-11-18T09:00:00Z',
        attempt: { task_attempt: 1, started_at: '2026-11-18T08:00:00Z' } };
    const published = { task_id: 'retry', role: 'system', system_type: 'task_summary', task_attempt: 1,
        status: 'failed', task_terminal_status: 'failed', reason_code: 'tool_error', terminal_origin: 'host_notice',
        outcome_phase: 'error', outcome_final: true, wake_summary: 'Old closing sentence.', rounds: 4, tool_calls: 3,
        ts: '2026-11-18T09:30:00Z', terminal_time: oldTime };
    const current = { task_id: 'retry', status: 'completed', reason_code: 'final_message', terminal_origin: 'model_final',
        outcome_phase: 'done', wake_summary: 'New closing sentence.', revision: '2026-11-18T10:30:00Z', rounds: 17,
        ...(currentAttempt === undefined ? {} : { task_attempt: currentAttempt }), terminal_time: currentTime };
    const ending = replayedTerminalRecords([{ ...published, current_outcome: current }], new Map(), new Map()).get('retry');
    assert.ok(ending, 'the separate current outcome can settle the card');
    assert.equal(ending.detail.status, 'completed');
    assert.equal(ending.detail.task_attempt, currentAttempt);
    assert.equal(ending.detail.wake_summary, current.wake_summary);
    assert.equal(ending.detail.rounds, 17, 'the current result carries its own count, not the publication\'s four');
    assert.deepEqual(ending.detail.terminal_time, currentTime);
    const episode = noteEpisodeFacts({}, ending.detail);
    assert.equal(episode.ended, expectedEnd);
    assert.equal(episode.summary, current.wake_summary);
    assert.equal(episode.phase, 'done');
    assert.notEqual(episode.ended, oldTime.occurred_at);
});

test('a wholly unnumbered legacy pair keeps its original enrichment', () => {
    const unknownTime = { v: 1, source: 'unknown', occurred_at: null, attempt: {} };
    const published = { task_id: 'legacy', role: 'system', system_type: 'task_summary', status: 'failed',
        task_terminal_status: 'failed', outcome_phase: 'error', outcome_final: true, rounds: 4, tool_calls: 3,
        ts: '2026-11-18T09:30:00Z', terminal_time: unknownTime };
    const current = { task_id: 'legacy', status: 'completed', outcome_phase: 'done', revision: '2026-11-18T10:30:00Z',
        terminal_time: unknownTime };
    const ending = replayedTerminalRecords([{ ...published, current_outcome: current }], new Map(), new Map()).get('legacy');
    assert.equal(ending.detail.status, 'completed');
    assert.equal(ending.detail.rounds, 4, 'the legacy carrier keeps its old metrics beside the current outcome');
    assert.equal(ending.detail.tool_calls, 3);
    assert.deepEqual(ending.detail.terminal_time, unknownTime);
});

test('a receipt backs only a current outcome of its own attempt', () => {
    const frozen = { status: 'completed', phase: 'warn', task_attempt: 1, ts: '2026-11-18T09:30:00Z',
        provenance: 'canonical_task_result_after_finalization', wake_summary: 'Old closing sentence.' };
    const receipt = (current) => ({ task_id: 'retry', role: 'system', system_type: 'task_summary', task_attempt: 1,
        summary_kind: 'terminal_root_projection', ts: frozen.ts, historical_terminal: frozen,
        current_outcome: { task_id: 'retry', status: 'completed', outcome_phase: 'done', revision: '2026-11-18T10:30:00Z', ...current } });
    const settle = (current) => replayedTerminalRecords([receipt(current)], new Map(), new Map()).get('retry');
    const own = settle({ task_attempt: 1 });
    assert.deepEqual([own.phase, own.detail.wake_summary, own.detail.ts], ['done', frozen.wake_summary, frozen.ts]);
    // A stored result that names no attempt is not this receipt's attempt: nothing of the receipt is lent to it.
    const unknown = settle({});
    assert.deepEqual([unknown.phase, unknown.detail.status, unknown.detail.task_attempt], ['done', 'completed', undefined]);
    assert.deepEqual([unknown.detail.wake_summary, unknown.detail.ts, unknown.detail.provenance], [undefined, undefined, undefined]);
});

function lines() {
    let html = '';
    return { hidden: true, get innerHTML() { return html; }, set innerHTML(value) { html = value; } };
}

test('one episode is not a chain; several are one meta line each, the current one owning the chip', () => {
    const el = lines();
    assert.equal(renderEpisodes(el, [{ started: 1 }]), false);
    assert.equal(el.hidden, true);
    assert.equal(renderEpisodes(el, [
        { started: new Date(2026, 9, 10, 17, 33).getTime(), ended: new Date(2026, 9, 10, 18, 15).getTime(), phase: 'error',
            cause: 'The model provider failed' },
        { started: new Date(2026, 9, 10, 19, 42).getTime(), ended: '' },
    ]), true);
    assert.equal(el.hidden, false);
    assert.match(el.innerHTML, /Episode 1<\/span> · <span class="chat-live-episode-span">17:33–18:15<\/span> · <span class="chat-live-episode-outcome" data-tone="failed">Failed<\/span><span class="chat-live-episode-cause">: The model provider failed<\/span>/);
    assert.match(el.innerHTML, /data-episode="2" data-current="1"><span class="chat-live-episode-label">Episode 2<\/span> · <span class="chat-live-episode-span">since 19:42<\/span><\/div>/,
        'the current episode shows only its time: the chip is its');
    renderEpisodes(el, [{ started: 0, phase: 'error', cause: '<b>x</b>' }, {}]);
    assert.doesNotMatch(el.innerHTML, /<b>/, 'words are text, never markup');
    renderEpisodes(el, [{ name: '<b>old</b>' }, { name: 'Continue: check totals' }]);
    assert.match(el.innerHTML, /&lt;b&gt;old&lt;\/b&gt;/);
    assert.match(el.innerHTML, /chat-live-episode-name">Continue: check totals/);
    // A past episode keeps its closing sentence beside the work's stable name, once, and as authored text.
    renderEpisodes(el, [{ name: 'A subject', summary: '<i>Sent</i> the status.' }, { name: 'Continue: A subject', summary: 'Not yet history' }]);
    assert.match(el.innerHTML, /chat-live-episode-summary" data-i18n-authored>&lt;i&gt;Sent&lt;\/i&gt; the status\./);
    assert.doesNotMatch(el.innerHTML, /Not yet history/, 'the current episode has no past');
    renderEpisodes(el, [{ name: 'Same words', summary: 'Same words' }, {}]);
    assert.doesNotMatch(el.innerHTML, /chat-live-episode-summary/, 'a sentence that is the name is not said twice');
    // An earlier episode's outcome takes the chips' tones: warnings succeed, a stop is neutral, a failure red.
    renderEpisodes(el, [{ phase: 'warn' }, { phase: 'cancelled' }, { phase: 'timeout' }, {}]);
    assert.deepEqual([...el.innerHTML.matchAll(/episode-outcome" data-tone="(\w+)">([^<]+)</g)].map((m) => `${m[2]}:${m[1]}`),
        ['Done with warnings:ok', 'Stopped:neutral', 'Failed:failed']);
});

function card(id, ts, name) {
    return { groupId: id, isSubagent: false, finished: false, suggestedName: name,
        root: { dataset: { ts: String(ts) }, hidden: false }, titleEl: { textContent: name }, episodesEl: lines() };
}

test('the successor\'s card takes the work\'s first name and, where Main reanchors it, its first place; the predecessor folds away; either arrival order', () => {
    for (const successorFirst of [false, true]) {
        const records = new Map();
        const moves = [];
        const episodes = createTaskEpisodes({ records, reanchor: (record, time) => (moves.push([record.groupId, Number(time.ts)]), true),
            activity: () => ({ started_at: 1760117000 }) });
        const first = card('t-1', 1000, 'Audit the projects');
        const next = card('t-2', 5000, 'Continue: Audit the projects');
        const add = (record) => { records.set(record.groupId, record); episodes.sync(record); };
        if (successorFirst) add(next);
        add(first);
        episodes.note(first, { continued_by: { state: 'admitted', successor_task_id: 't-2' }, status: 'failed',
            system_type: 'task_summary', ts: '2026-10-10T18:15:00Z' });
        if (!successorFirst) add(next);
        assert.equal(first.root.hidden, true, 'the predecessor folds away');
        assert.equal(first.root.dataset.episodeOf, 't-2');
        assert.equal(next.titleEl.textContent, 'Audit the projects', 'the work keeps its first name');
        assert.equal(next.episodeName, 'Audit the projects');
        assert.deepEqual(moves.at(-1), ['t-2', 1000], 'the card stands where the work began');
        assert.equal(next.episodesEl.hidden, false);
        assert.match(next.episodesEl.innerHTML, /Episode 1.*Episode 2/s);
        assert.match(next.episodesEl.innerHTML, /chat-live-episode-name">Continue: Audit the projects/,
            'the successor keeps its own physical name separately from the work heading');
        assert.equal(episodes.sync({ groupId: 'other', isSubagent: false, root: { dataset: {} } }), false, 'not in a chain');
    }
});

// A feed of placed rows, ordered as the chat orders them (insertTimelineNode).
function feedOf(rows) {
    const feed = { children: [], insertBefore(node, before) {
        const from = this.children.indexOf(node);
        if (from !== -1) this.children.splice(from, 1);
        const at = this.children.indexOf(before);
        this.children.splice(at === -1 ? this.children.length : at, 0, node);
        node.parentNode = this;
    }, appendChild(node) { this.insertBefore(node, null); } };
    for (const row of rows) insertTimelineNode(feed, row);
    return feed;
}
const row = (id, dataset) => ({ id, dataset: { ...dataset }, parentNode: null });
const ids = (feed) => feed.children.map((node) => node.id);

test('a room keeps one card at its latest episode through two continuations in either arrival order', () => {
    for (const order of ['in order', 'successor first']) {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, activity: () => null });
        const [first, second, third] = [card('t-1', 1000, 'Audit'), card('t-2', 5000, 'Continue: Audit'), card('t-3', 9000, 'Continue: Audit')];
        for (const record of [first, second, third]) record.root.id = record.groupId;
        const feed = feedOf([first.root, row('meanwhile', { ts: '3000' }), second.root, row('again', { ts: '7000' }), third.root]);
        const add = (record) => { records.set(record.groupId, record); episodes.sync(record); };
        const link = (record, next) => episodes.note(record, { continued_by: { state: 'admitted', successor_task_id: next },
            status: 'failed', system_type: 'task_summary' });
        if (order === 'successor first') { add(third); add(second); }
        add(first);
        link(first, 't-2');
        add(second);
        assert.deepEqual([first.root.hidden, second.root.hidden], [true, false]);
        assert.equal(second.root.dataset.ts, '5000', 'its own episode\'s place, below what was said meanwhile');
        link(second, 't-3');
        add(third);
        assert.deepEqual([first.root.hidden, second.root.hidden, third.root.hidden], [true, true, false]);
        assert.equal(third.root.dataset.ts, '9000', 'the newest episode\'s place');
        for (const record of [first, second, third]) insertTimelineNode(feed, record.root);
        assert.deepEqual(ids(feed), ['t-1', 'meanwhile', 't-2', 'again', 't-3'], 'nothing moved: every row stays where it was said');
        assert.match(third.episodesEl.innerHTML, /Episode 1.*Episode 2.*data-episode="3" data-current="1"/s);
        assert.equal(third.titleEl.textContent, 'Audit', 'the work keeps its first name');
    }
});

test('Main keeps the request’s sub-millisecond time and history position when following a continuation', () => {
    const T = Date.parse('2026-10-10T12:00:00.123Z');
    for (const [label, request, start, reply] of [
        // The request and the work's start row inside one millisecond: only their decimal tails order them.
        ['tails', { ts: String(T), tsTail: '4', historySource: 'chat', historyOffset: '10' },
            { ts: String(T), tsTail: '8', historySource: 'chat', historyOffset: '11' },
            { ts: String(T), tsTail: '9', historySource: 'chat', historyOffset: '12' }],
        // One recorded time: only the history offsets order them.
        ['offsets', { ts: String(T), historySource: 'chat', historyOffset: '10' },
            { ts: String(T), historySource: 'chat', historyOffset: '11' },
            { ts: String(T), historySource: 'chat', historyOffset: '12' }],
    ]) {
        const records = new Map();
        const first = card('t-1', 0, 'Audit');
        const next = card('t-2', 0, 'Continue: Audit');
        first.root = { id: 't-1', dataset: { ...start }, hidden: false };
        next.root = { id: 't-2', dataset: { ts: String(T + 60000), historySource: 'chat', historyOffset: '40' }, hidden: false };
        const feed = feedOf([row('request', request), first.root, row('reply', reply), row('later', { ts: String(T + 5000) }), next.root]);
        // Main's reanchor: the chat's own anchorCard, then the card's place in the feed.
        const reanchor = (record, time, { at } = {}) => {
            const moved = anchorCard(record, time, at);
            if (moved) insertTimelineNode(feed, record.root);
            return moved;
        };
        const episodes = createTaskEpisodes({ records, reanchor, activity: () => null });
        records.set('t-1', first); records.set('t-2', next);
        episodes.note(first, { continued_by: { state: 'admitted', successor_task_id: 't-2' }, status: 'failed', system_type: 'task_summary' });
        assert.deepEqual(ids(feed), ['request', 't-1', 't-2', 'reply', 'later'], `${label}: the link stays at the request`);
        assert.deepEqual(nodePlace(next.root), nodePlace(first.root), `${label}: the whole place, not its millisecond`);
        episodes.sync(next);
        assert.deepEqual(ids(feed), ['request', 't-1', 't-2', 'reply', 'later'], `${label}: a repeated sync moves nothing`);
        // The millisecond alone, as before this change, put the link above the request or below the reply.
        const bare = { root: row('bare', { ts: String(T + 60000) }) };
        anchorCard(bare, T, false);
        insertTimelineNode(feed, bare.root);
        assert.notDeepEqual(ids(feed).filter((id) => id !== 't-2'), ['request', 't-1', 'bare', 'reply', 'later'],
            `${label}: the counter-check reproduces the lost place`);
    }
});

// #5096 Astra: A → B → C in Main after A's page left. B, still mounted, holds the work's place beside the request; C takes
// that exact place from B even at a true tie (one millisecond, no comparable history offset), where only the feed's own
// order says where the request stood. When B leaves too, C keeps the place and holds no pointer to B's node.
test('Main: a third episode takes the place its middle episode holds after the first one\'s page left, at a true tie', () => {
    const T = Date.parse('2026-10-10T12:00:00Z');
    const node = (id, ts) => ({ id, dataset: { ts: String(ts) }, hidden: false, parentNode: null,
        get nextElementSibling() { const kids = this.parentNode?.children; return kids?.[kids.indexOf(this) + 1] || null; } });
    const records = new Map();
    const [first, second, third] = [card('t-1', 0, 'Audit'), card('t-2', 0, 'Continue: Audit'), card('t-3', 0, 'Continue: Audit')];
    [first.root, second.root, third.root] = [node('t-1', T), node('t-2', T + 5000), node('t-3', T + 9000)];
    const feed = feedOf([node('request', T), first.root, node('tie', T), node('later', T + 3000), second.root, third.root]);
    const place = (record) => insertTimelineNode(feed, record.root, null, null, record.episodeAnchor);
    let episodes = null;
    episodes = createTaskEpisodes({ records, activity: () => null, show: (record) => episodes.sync(record, () => place(record)),
        reanchor: (record, time, { at, predecessor } = {}) => {  // chat.js reanchorTaskCard: anchorCard, then its place
            const moved = anchorCard(record, time, at, predecessor);
            if (moved) place(record);
            return moved;
        } });
    const link = (record, next) => episodes.note(record, { continued_by: { state: 'admitted', successor_task_id: next },
        status: 'failed', system_type: 'task_summary' });
    const leave = (record) => {  // its page left: its node, then its record (chat.js disposeLiveCard)
        feed.children.splice(feed.children.indexOf(record.root), 1);
        record.root.parentNode = null;
        letGoOf(episodes, records, record);
    };
    for (const record of [first, second]) records.set(record.groupId, record);
    link(first, 't-2');
    assert.deepEqual(ids(feed), ['request', 't-1', 't-2', 'tie', 'later', 't-3'], 'B stands beside the request');
    leave(first);
    assert.deepEqual(ids(feed), ['request', 't-2', 'tie', 'later', 't-3'], 'A\'s page left; B keeps the place');
    records.set(third.groupId, third);
    episodes.sync(third);
    link(second, 't-3');
    assert.deepEqual([second.root.hidden, third.root.hidden], [true, false], 'one visible card');
    assert.deepEqual(ids(feed), ['request', 't-2', 't-3', 'tie', 'later'], 'C takes the exact place B still knew');
    assert.deepEqual(nodePlace(third.root), nodePlace(second.root), 'the whole place, not its millisecond');
    leave(second);
    assert.equal(third.episodeAnchor, undefined, 'no pointer to a node that left');
    assert.deepEqual(ids(feed), ['request', 't-3', 'tie', 'later'], 'C keeps the place once B left');
});

test('a released card hands earlier episodes\' original content back, open Details included, to the work\'s next card', () => {
    const { prior } = installDom();
    try {
        const first = card('t-1', 1000, 'Audit the projects');
        const next = card('t-2', 5000, 'Continue: Audit the projects');
        first.timelineEl = document.createElement('div');
        next.episodeHistoryEl = document.createElement('div');
        const records = new Map([[first.groupId, first], [next.groupId, next]]);
        const episodes = createTaskEpisodes({ records, activity: () => null });
        episodes.note(first, { status: 'failed', system_type: 'task_summary',
            continued_by: { state: 'admitted', successor_task_id: next.groupId } });
        const disclosure = first.episodeDisclosure;
        disclosure.open = true;
        assert.equal(disclosure.parentNode, next.episodeHistoryEl);
        episodes.release(next);
        assert.equal(disclosure.parentNode, null, 'out of the released card, never released with it');
        assert.equal(first.timelineEl.parentNode, disclosure, 'its original content stays inside');
        const again = card('t-2', 5000, 'Continue: Audit the projects');
        again.episodeHistoryEl = document.createElement('div');
        records.set(again.groupId, again);
        episodes.sync(again);
        assert.equal(disclosure.parentNode, again.episodeHistoryEl, 'the work\'s card drawn again carries it');
        assert.equal(disclosure.open, true, 'as the reader left it');
    } finally { restoreDom(prior); }
});

test('an earlier episode unfolded from a released card keeps its own nodes and the Details state its reader left', () => {
    const { prior } = installDom();
    try {
        for (const open of [true, false]) {
            const shell = (id, ts, name) => {
                const record = card(id, ts, name);
                record.root = document.createElement('div');
                record.root.dataset.ts = String(ts);
                record.timelineEl = document.createElement('div');
                record.episodeHistoryEl = document.createElement('div');
                record.root.append(record.timelineEl, record.episodeHistoryEl);
                return record;
            };
            const first = shell('t-1', 1000, 'Audit the projects'), next = shell('t-2', 5000, 'Continue: Audit the projects');
            const records = new Map([[first.groupId, first], [next.groupId, next]]);
            const shown = [];
            // chat.js places the card again and sets its own expansion from the Details state the reader left.
            const episodes = createTaskEpisodes({ records, activity: () => null, show: (record) => shown.push(record.groupId),
                expanded: (record, state) => { record.root.dataset.expanded = state ? '1' : '0'; } });
            const link = { status: 'failed', system_type: 'task_summary', continued_by: { state: 'admitted', successor_task_id: 't-2' } };
            episodes.note(first, link);
            first.episodeDisclosure.open = open;
            const own = first.timelineEl;
            const kept = episodes.release(next);
            records.delete(next.groupId);
            kept();
            assert.deepEqual(shown, ['t-1'], 'the newest earlier episode this chat holds stands again');
            assert.equal(first.root.dataset.expanded, open ? '1' : '0', 'with the Details state its reader left');
            assert.equal(first.root.hidden, false);
            assert.equal(first.root.dataset.episodeOf, undefined);
            assert.equal(own.parentNode, first.root, 'its own timeline back on its own card');
            assert.equal(first.episodeDisclosure, undefined);
            // The newest episode's page is read again: the same nodes fold into its new card as the reader left them.
            const again = shell('t-2', 5000, 'Continue: Audit the projects');
            records.set(again.groupId, again);
            episodes.sync(again);
            assert.equal(first.root.hidden, true);
            assert.equal(first.episodeDisclosure.parentNode, again.episodeHistoryEl);
            assert.equal(own.parentNode, first.episodeDisclosure, 'the same original timeline, not a copy');
            assert.equal(first.episodeDisclosure.open, open);
        }
    } finally { restoreDom(prior); }
});

test('Continue inherits a clock title with its stamp, never translates the same author title', () => {
    const { prior } = installDom();
    setMissTransport(() => Promise.resolve(null));
    try {
        applyPayload({ language: 'ru', english: false, entries: { 'code:task.title.own_time': { text: 'Своё время' } } });
        const first = card('clock-origin', 1000, '');
        const next = card('clock-next', 5000, '');
        next.episodeHistoryEl = document.createElement('div');
        const records = new Map([[first.groupId, first], [next.groupId, next]]);
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        episodes.note(first, { suggested_name: 'Own time', own_time_title: true,
            continued_by: { state: 'admitted', successor_task_id: next.groupId } });
        episodes.rename(next, 'Own time');  // author of this episode chose the same words
        assert.equal(next.titleEl.textContent, 'Своё время');
        assert.equal(next.ownTimeTitle, true);
        assert.equal(next.episode.ownTimeTitle, false);
        assert.match(first.episodeDisclosure.firstElementChild.textContent, /Своё время/);
        assert.match(next.episodesEl.innerHTML, /Своё время.*Own time/s);
        episodes.rename(first, 'Own time');  // the authored replacement changes provenance, not bytes
        assert.equal(next.titleEl.textContent, 'Own time');
        assert.equal(next.ownTimeTitle, false);
        assert.doesNotMatch(next.episodesEl.innerHTML, /Своё время/);
    } finally { applyPayload({ language: '', english: true, entries: {} }); restoreDom(prior); }
});

test('held terminal names lend a stamp only when they lend the selected name', () => {
    const id = 'clock-frozen';
    const frozen = { task_id: id, suggested_name: 'Own time', own_time_title: true, task_attempt: 1, status: 'completed' };
    const row = { task_id: id, system_type: 'task_summary', role: 'assistant', task_attempt: 1,
        task_terminal_status: 'completed', outcome_final: true, ts: '2026-11-29T12:00:00Z' };
    const replay = (name) => replayedTerminalRecords([{ ...row, ...name }], new Map(), new Map([[id, frozen]])).get(id).detail;
    const kept = replay({});
    assert.equal(kept.suggested_name, 'Own time');
    assert.equal(kept.own_time_title, true);
    const authored = replay({ current_outcome: { status: 'completed', task_attempt: 1, suggested_name: 'Own time' } });
    assert.equal(authored.suggested_name, 'Own time');
    assert.notEqual(authored.own_time_title, true);
});

test('one name contract: the host stamp rides only its own name through the early buffer, an adoption, a replay and a portal', () => {
    const { prior } = installDom();
    setMissTransport(() => Promise.resolve(null));
    try {
        applyPayload({ language: 'ru', english: false, entries: { 'code:task.title.own_time': { text: 'Своё время' } } });
        // chat.js's early buffer folds a stamped task_named; a Continue's author then adopts the same words.
        const early = namedFacts(undefined, 'Own time', undefined, false, { own_time_title: true });
        assert.equal(episodeHead(early), 'Своё время');
        const adopted = namedFacts(early, 'Own time', 'Own time');
        assert.deepEqual([adopted.name, adopted.adopted, adopted.ownTimeTitle], ['Own time', 'Own time', false]);
        assert.equal(episodeHead(adopted), 'Own time', 'identical authored words are never translated');
        assert.equal(namedFacts(adopted, 'Own time', undefined, false, { own_time_title: true }).ownTimeTitle, false,
            'a later stamped announcement takes back neither the adoption nor its provenance');
        assert.deepEqual(namedFacts(early, 'Weekly totals'), { name: 'Weekly totals', ownTimeTitle: false }, 'a new value takes no old stamp');
        // A replayed row: a new attempt keeps the stamp with its name; the same words without the stamp retire it.
        const held = noteEpisodeFacts({}, { suggested_name: 'Own time', own_time_title: true, task_attempt: 1 });
        assert.equal(noteEpisodeFacts(held, { task_attempt: 2 }).ownTimeTitle, true);
        assert.equal(noteEpisodeFacts(held, { suggested_name: 'Own time', task_attempt: 1 }).ownTimeTitle, undefined);
        // A portal's head and a card's head read the stamp the same way; a lone card hears it even where words match.
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const portal = card('p', 1000, '');
        portal.root.dataset.portal = '1';
        records.set(portal.groupId, portal);
        episodes.rename(portal, 'Own time', undefined, { own_time_title: true });
        assert.deepEqual([portal.titleEl.textContent, portal.ownTimeTitle], ['Своё время', true]);
        applyPayload({ language: '', english: true, entries: {} });
        const lone = card('lone', 1000, '');
        records.set(lone.groupId, lone);
        episodes.rename(lone, 'Own time', undefined, { own_time_title: true });
        assert.deepEqual([lone.titleEl.textContent, lone.ownTimeTitle], ['Own time', true], 'English says the same words, still stamped');
        episodes.rename(lone, 'Own time');
        assert.equal(lone.ownTimeTitle, false);
    } finally { applyPayload({ language: '', english: true, entries: {} }); restoreDom(prior); }
});

test('an unnamed successor never takes the work\'s borrowed heading as its own episode name', () => {
    const records = new Map();
    const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
    const first = card('t-1', 1000, 'Audit the projects');
    const next = card('t-2', 5000, '');
    for (const record of [first, next]) { records.set(record.groupId, record); episodes.sync(record); }
    episodes.note(first, { status: 'failed', continued_by: { state: 'admitted', successor_task_id: 't-2' } });
    episodes.sync(next);  // a later sync reads the suggestedName the first one lent
    const own = () => next.episodesEl.innerHTML.split('data-episode="2"')[1];
    assert.equal(next.titleEl.textContent, 'Audit the projects', 'the work keeps its heading');
    assert.doesNotMatch(own(), /chat-live-episode-name/, 'the successor has no name of its own yet');
    episodes.rename(next, 'Continue: Audit the projects');
    assert.match(own(), /chat-live-episode-name">Continue: Audit the projects/);
    assert.equal(next.titleEl.textContent, 'Audit the projects');
    episodes.note(next, { status: 'cancelled', ts: '2026-10-12T19:45:00Z', terminal_time: { source: 'unknown' } });
    assert.match(own(), /End time not recorded/);
    assert.doesNotMatch(own(), /Started |since /, 'the card anchor is not an observed start of a finished episode');
});

test('a successor with no card here is handed on once admitted; a bound claim hands on and folds nothing', () => {
    const records = new Map();
    const handed = [];
    const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null,
        follow: (id, predecessor) => (handed.push([id, predecessor.groupId]), false) });
    const first = card('t-1', 1000, 'Audit the projects');
    records.set('t-1', first);
    const bound = { state: 'bound', successor_task_id: 't-2', action_nonce: 'n-1' };
    episodes.note(first, { status: 'failed', continued_by: bound, continuation_offer: { ...bound, eligible: false } });
    assert.deepEqual(handed, [], 'a bound claim is pending: nothing is handed on');
    assert.equal(first.root.hidden, false, 'and its card keeps its place');
    episodes.note(first, { status: 'failed', continued_by: { ...bound, state: 'admitted' } });
    assert.deepEqual(handed, [['t-2', 't-1']], 'the admitted successor, which has no card in this chat, is handed on');
    assert.equal(first.root.hidden, false, 'nothing folds before the successor has a card');
    // The successor's card is here (its frames reach this chat): the chain merges in place, nothing is handed on.
    const next = card('t-2', 5000, 'Continue: Audit the projects');
    next.root.isConnected = true;
    records.set('t-2', next);
    episodes.note(first, { status: 'failed', continued_by: { ...bound, state: 'admitted' } });
    assert.equal(handed.length, 1);
    assert.equal(first.root.hidden, true, 'the predecessor folds into the successor\'s card');
    assert.equal(next.titleEl.textContent, 'Audit the projects');
});

test('a bound claim never folds a card, even when the claimed successor\'s card is here; its admission does', () => {
    const records = new Map();
    const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
    const first = card('t-1', 1000, 'Audit the projects');
    const next = card('t-2', 5000, 'Continue: Audit the projects');
    for (const record of [first, next]) { records.set(record.groupId, record); episodes.sync(record); }
    const claim = { state: 'bound', successor_task_id: 't-2', action_nonce: 'n-1' };
    episodes.note(first, { status: 'failed', continued_by: claim });
    episodes.sync(next);
    assert.equal(first.root.hidden, false, 'a bound claim is pending: the work\'s card stays');
    assert.equal(next.titleEl.textContent, 'Continue: Audit the projects', 'and the claimed successor takes nothing');
    assert.equal(next.episodesEl.hidden, true);
    episodes.note(first, { status: 'failed', continued_by: { ...claim, state: 'admitted' } });
    assert.equal(first.root.hidden, true, 'admitted: the predecessor folds into the successor\'s card');
    assert.equal(next.titleEl.textContent, 'Audit the projects');
});

test('an unknown episode code is inside its disclosure, never in the summary, and updates without replacing content', () => {
    const { prior } = installDom();
    try {
        const first = card('t-1', 1000, 'Audit the projects');
        const next = card('t-2', 5000, 'Continue: Audit the projects');
        first.timelineEl = document.createElement('div');
        next.episodeHistoryEl = document.createElement('div');
        const records = new Map([[first.groupId, first], [next.groupId, next]]);
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        episodes.note(first, { status: 'failed', system_type: 'task_summary', reason_code: 'example_new_reason',
            started_at: '2026-10-10T17:00:00Z', ts: '2026-10-12T19:45:00Z', terminal_time: { source: 'unknown', occurred_at: null },
            continued_by: { state: 'admitted', successor_task_id: next.groupId } });
        const disclosure = first.episodeDisclosure;
        assert.match(disclosure.firstElementChild.textContent, /End time not recorded/);
        assert.doesNotMatch(disclosure.firstElementChild.textContent, /since |Oct 12/);
        assert.match(disclosure.firstElementChild.textContent, /The recorded reason has no description yet/);
        assert.doesNotMatch(disclosure.firstElementChild.textContent, /example_new_reason/);
        const codes = disclosure.querySelector('.chat-episode-codes');
        assert.equal(codes.textContent, 'Recorded reason: example_new_reason');
        assert.equal(codes.parentNode, disclosure);
        assert.equal(codes.hidden, false);
        assert.equal(first.timelineEl.parentNode, disclosure);
        episodes.note(first, { status: 'failed', system_type: 'task_summary', reason_code: 'provider_failure' });
        assert.equal(first.episodeDisclosure, disclosure);
        assert.equal(disclosure.querySelector('.chat-episode-codes'), codes);
        assert.equal(codes.hidden, true);
        assert.equal(codes.textContent, '');
        assert.equal(first.timelineEl.parentNode, disclosure);
    } finally { restoreDom(prior); }
});


test('an earlier episode paints its facts again when its heading or disclosed content moved, never on a quiet sync', () => {
    const { prior } = installDom();
    try {
        const first = card('t-1', 1000, 'Audit the projects');
        const next = card('t-2', 5000, 'Continue: Audit the projects');
        first.detailsEl = document.createElement('div');
        next.episodeHistoryEl = document.createElement('div');
        const records = new Map([[first.groupId, first], [next.groupId, next]]);
        const painted = [];
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null,
            meta: (record) => painted.push({ id: record.groupId, words: record.episodeHeadingWords,
                disclosed: record.detailsEl.parentNode === record.episodeDisclosure }) });
        episodes.note(first, { wake_summary: 'Checked three of five.',
            continued_by: { state: 'admitted', successor_task_id: next.groupId } });
        assert.deepEqual(painted, [{ id: 't-1', words: ['Audit the projects', 'Checked three of five.'], disclosed: true }],
            'its Details moved in, then its facts were painted with the heading\'s words known');
        episodes.sync(next);
        episodes.note(first, { wake_summary: 'Checked three of five.' });
        assert.equal(painted.length, 1, 'the same heading and the same content paint nothing');
        episodes.note(first, { wake_summary: 'Checked all five.' });
        assert.equal(painted.length, 2, 'a heading that says something else paints again');
        assert.deepEqual(painted[1].words, ['Audit the projects', 'Checked all five.']);
    } finally { restoreDom(prior); }
});

test('Details leave out only the closing sentence the heading above them says in exactly those words', () => {
    const { prior } = installDom();
    try {
        const sentence = 'Checked three of five.';
        const painted = (episodeHeadingWords, words = { wakeSummary: sentence, initiator: 'consciousness' }) => {
            const facts = { dataset: { liveFacts: '' }, innerHTML: '', hidden: true };
            renderLiveCardMeta({ groupId: 'e', items: [], finished: true, ...words,
                metaEl: { isConnected: true, innerHTML: '' }, root: { children: [facts] }, episodeHeadingWords });
            return facts.innerHTML;
        };
        assert.match(painted(undefined), /<dt>In its words<\/dt><dd><span data-i18n-authored>Checked three of five\.<\/span><\/dd>/,
            'a card with no heading above it says its sentence, with the authored mark');
        assert.match(painted(['Audit', 'Checked three of five']), /In its words/, 'a near miss is not the same words');
        assert.match(painted([]), /In its words/);
        assert.doesNotMatch(painted(['Audit', sentence]), /In its words/);
        assert.doesNotMatch(painted([sentence]), /In its words/, 'the heading may carry the sentence as the name');
        // They say the line the card says, whoever asks: its longer form beside its own sentence, held cause or not.
        const line = 'Проверил оба формата, в т. ч. таблицы.', cut = 'Проверил оба формата, в т.';
        for (const asks of [{ causeHeld: true }, { scheduleName: 'Weekly' }, { initiator: 'consciousness' }]) {
            const words = { wakeSummary: cut, wakeLine: line, ...asks };
            assert.ok(painted(undefined, words).includes(`<span data-i18n-authored>${line}</span>`), JSON.stringify(asks));
            assert.ok(painted(['Audit', cut], words).includes(`>${line}<`), 'a heading with the cut alone does not say the line');
            assert.doesNotMatch(painted(['Audit', cut, line], words), /In its words/, 'the heading says the line');
        }
        assert.ok(painted(undefined, { wakeSummary: cut, wakeLine: 'Another sentence.', causeHeld: true }).includes(`>${cut}<`),
            'a line of another sentence is not its longer form');
    } finally { restoreDom(prior); }
});

test('the original Reviews reading door follows its host, never the old work controls', () => {
    const { prior } = installDom();
    try {
        const first = card('t-1', 1000, 'Audit');
        const next = card('t-2', 5000, 'Continue: Audit');
        const third = card('t-3', 9000, 'Continue: publish');
        first.timelineEl = document.createElement('div');
        first.reviewSummaryEl = document.createElement('button');
        first.reviewsHostEl = document.createElement('div');
        first.footEl = document.createElement('div');
        const oldStop = document.createElement('button');
        oldStop.dataset.cancelRun = 't-1';
        first.footEl.append(first.reviewSummaryEl, oldStop);
        next.episodeHistoryEl = document.createElement('div');
        third.episodeHistoryEl = document.createElement('div');
        const records = new Map([first, next, third].map(record => [record.groupId, record]));
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        episodes.note(first, { status: 'failed', continued_by: { state: 'admitted', successor_task_id: next.groupId } });
        const disclosure = first.episodeDisclosure;
        const door = first.reviewSummaryEl;
        const host = first.reviewsHostEl;
        assert.deepEqual([...disclosure.children].slice(-3), [first.timelineEl, door, host]);
        assert.equal(oldStop.parentNode, first.footEl, 'old work control remains in its hidden physical shell');
        episodes.sync(next);
        assert.deepEqual([...disclosure.children].slice(-3), [first.timelineEl, door, host], 'sync never reorders or copies them');
        const late = document.createElement('p');
        host.appendChild(late);
        episodes.note(next, { status: 'failed', continued_by: { state: 'admitted', successor_task_id: third.groupId } });
        assert.equal(first.episodeDisclosure, disclosure);
        assert.equal(disclosure.parentNode, third.episodeHistoryEl);
        assert.equal(first.reviewSummaryEl, door);
        assert.equal(door.parentNode, disclosure);
        assert.equal(first.reviewsHostEl, host);
        assert.equal(late.parentNode, host, 'the original controller still owns late content');
        assert.equal(oldStop.parentNode, first.footEl);
    } finally { restoreDom(prior); }
});

test('a first episode named by its closing sentence yields the card title to the admitted subject', () => {
    const sentence = 'Partial totals sent; the full check went to a successor.';
    const card = (groupId) => ({ groupId, isSubagent: false, finished: groupId === 'origin', suggestedName: '',
        titleEl: { textContent: '' }, root: { dataset: {}, hidden: false, isConnected: true },
        episodesEl: { innerHTML: '', hidden: true, replaceChildren() {} } });
    const build = () => {
        const records = new Map([['origin', card('origin')], ['next', card('next')]]);
        return { records, episodes: createTaskEpisodes({ records, reanchor: () => false, activity: () => null }) };
    };
    const name = (origin, successor) => {
        const { records, episodes } = build();
        records.get('origin').episode = noteEpisodeFacts({}, origin);
        episodes.note(records.get('origin'), { continued_by: { state: 'admitted', successor_task_id: 'next' } });
        episodes.note(records.get('next'), { suggested_name: successor });
        episodes.sync(records.get('next'));
        return records.get('next').titleEl.textContent;
    };
    assert.equal(name({ suggested_name: sentence, wake_summary: sentence }, 'Continue: Continue: Why the weekly totals differ'), 'Why the weekly totals differ');
    assert.equal(name({ suggested_name: 'A name', wake_summary: sentence }, 'Continue: Why the weekly totals differ'), 'A name', 'a real name stays');
    assert.equal(name({ suggested_name: sentence, wake_summary: sentence }, 'Fresh title'), sentence, 'only the host\'s own title yields a subject');
});

test('legacy Continue copies of closing sentences do not outrank a new subject or an authored first name', () => {
    const sentence = 'Partial totals sent; the full check went to a successor.';
    const subject = 'Why the weekly totals differ';
    for (const originalName of [sentence, 'Authored report name']) {
        const card = (groupId) => ({ groupId, isSubagent: false, finished: groupId !== 'new', suggestedName: '',
            titleEl: { textContent: '' }, root: { dataset: {}, hidden: false, isConnected: true },
            episodesEl: { innerHTML: '', hidden: true, replaceChildren() {} } });
        const records = new Map(['origin', 'legacy', 'new'].map(id => [id, card(id)]));
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        records.get('origin').episode = noteEpisodeFacts({}, { suggested_name: originalName, wake_summary: sentence });
        episodes.note(records.get('origin'), { continued_by: { state: 'admitted', successor_task_id: 'legacy' } });
        episodes.note(records.get('legacy'), { suggested_name: 'Continue: ' + sentence,
            continued_by: { state: 'admitted', successor_task_id: 'new' } });
        episodes.note(records.get('new'), { suggested_name: 'Continue: ' + subject });
        episodes.sync(records.get('new'));
        assert.equal(records.get('new').titleEl.textContent, originalName === sentence ? subject : originalName);
        assert.equal(records.get('origin').episode.summary, sentence, 'the earlier closing sentence stays in history');
    }
});

test('a name that is its closing sentence shows the longer line once, in any order; any other name stays', () => {
    const line = 'Проверил оба формата, в т. ч. таблицы.';
    const cut = 'Проверил оба формата, в т.';
    const ending = { suggested_name: cut, wake_summary: cut, wake_line: line, status: 'completed' };
    const build = () => {
        const records = new Map();
        const renamed = [];
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null,
            renamed: (record) => renamed.push(record.titleEl.textContent) });
        return { records, episodes, renamed };
    };
    // The name then the ending, the ending then a raw task_named, and a same-name announcement after both: one head.
    for (const order of ['name-first', 'name-last', 'announced-again']) {
        const { records, episodes, renamed } = build();
        const lone = card('wake', 1000, '');
        records.set(lone.groupId, lone);
        if (order !== 'name-last') episodes.rename(lone, cut);
        episodes.note(lone, ending);
        if (order !== 'name-first') episodes.rename(lone, cut);
        assert.equal(lone.titleEl.textContent, line, order);
        assert.equal(lone.suggestedName, line, 'the card name its readers show (list row, portal, closing line)');
        assert.equal(lone.episode.name, cut, 'the work keeps its recorded name for its chain');
        assert.equal(renamed.at(-1), line, 'its headline owner hears the head');
    }
    // Another name, a line that belongs to another sentence, or no longer line: the name stays as written.
    for (const [name, row] of [
        ['Проверил оба формата', { ...ending, suggested_name: 'Проверил оба формата' }],
        [cut, { ...ending, wake_line: 'Another sentence entirely.' }],
        [cut, { ...ending, wake_line: undefined }],
    ]) {
        const { records, episodes } = build();
        const own = card('own', 1000, '');
        records.set(own.groupId, own);
        episodes.rename(own, name);
        episodes.note(own, row);
        assert.equal(own.titleEl.textContent, name, JSON.stringify(row));
    }
    // A later rename to another name, or a new attempt without a sentence, gives the card its name back.
    for (const later of [(e, r) => e.rename(r, 'Renamed by its author'), (e, r) => e.note(r, { task_attempt: 2, wake_summary: '' })]) {
        const { records, episodes } = build();
        const lone = card('wake', 1000, '');
        records.set(lone.groupId, lone);
        episodes.rename(lone, cut);
        episodes.note(lone, { ...ending, task_attempt: 1 });
        later(episodes, lone);
        assert.equal(lone.titleEl.textContent, lone.episode.name);
    }
});

test('a coined announcement keeps its own head instead of the equal clipped completion', () => {
    const name = 'Ready!', line = 'Ready! also checked the tables.';
    const terminal = { status: 'completed', task_attempt: 1, wake_summary: name, wake_line: line };
    for (const early of [false, true]) {
        const record = card('work', 1000, 'Checking the tables');
        const episodes = createTaskEpisodes({ records: new Map([[record.groupId, record]]), reanchor: () => false,
            activity: () => null });
        if (early) {
            record.episode = namedFacts(undefined, name, undefined, false, { model_coined: true });
            record.suggestedName = record.titleEl.textContent = record.episode.name;
        }
        episodes.note(record, terminal);
        if (!early) episodes.rename(record, name, undefined, { model_coined: true });
        episodes.rename(record, name); // a plain reannouncement must not discard the coined provenance
        episodes.rename(record, name, undefined, { model_coined: true }); // duplicate frame
        assert.deepEqual([record.titleEl.textContent, record.episode.line], [name, line], `early=${early}`);
    }
});

test('a lone card paints the title of its first own detail without a prior name frame', () => {
    const record = card('work', 1000, 'Checking the tables');
    const episodes = createTaskEpisodes({ records: new Map([[record.groupId, record]]), reanchor: () => false,
        activity: () => null });
    const detail = { title: 'Ready!', status: 'completed', wake_summary: 'Ready!', wake_line: 'Ready! also checked the tables.' };
    episodes.note(record, { ...detail, msg_type: 'document', title: 'Attachment heading' });
    assert.equal(record.titleEl.textContent, 'Checking the tables');
    episodes.note(record, detail);
    assert.deepEqual([record.titleEl.textContent, record.episode.line], [detail.title, detail.wake_line]);
    assert.equal(episodes.note(record, detail), false, 'the repeat changes no heading');
    episodes.rename(record, 'Adopted subject', 'Adopted subject');
    episodes.note(record, detail);
    assert.equal(record.titleEl.textContent, 'Adopted subject');
});

test('a name a Continue adopted, or a title with the same bytes, stays the head; a cut name announced again keeps the line', () => {
    const line = 'Ready! also checked the tables.';
    const cut = 'Ready!';
    const ending = { suggested_name: cut, wake_summary: cut, wake_line: line, status: 'completed' };
    const lone = () => {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const record = card('work', 1000, '');
        records.set(record.groupId, record);
        return { records, episodes, record };
    };
    // The sentence cut the name: an ordinary announcement of the same name (no title) keeps the line in its place.
    let { episodes, record } = lone();
    episodes.rename(record, cut);
    episodes.note(record, ending);
    episodes.rename(record, cut);
    assert.equal(record.titleEl.textContent, line);
    // The Continue's author adopts exactly that name (task_named with its title): at once, and it stays through a
    // later plain announcement and the ending read again.
    episodes.rename(record, cut, cut);
    assert.equal(record.titleEl.textContent, cut, 'adopted');
    episodes.rename(record, 'Earlier name');
    assert.equal(record.titleEl.textContent, cut, 'an old task_named with a different name');
    episodes.note(record, { ...ending, suggested_name: 'Earlier name', system_type: 'task_summary' });
    assert.equal(record.titleEl.textContent, cut, 'the earlier ending cannot retake the adopted name');
    assert.equal(record.episode.summary, cut, 'the closing sentence stays the episode\'s own');
    // A reload (its rows carry the record's title) and a title from the start (the live task_done carries it).
    for (const row of [{ ...ending, title: cut }, { ...ending, type: 'task_done', title: cut }]) {
        ({ episodes, record } = lone());
        episodes.rename(record, cut);
        episodes.note(record, row);
        assert.equal(record.titleEl.textContent, cut, JSON.stringify(row));
    }
    // All a reload knows of an adoption is the record's own pair; a late ordinary announcement takes nothing back.
    for (const row of [{ system_type: 'task_summary' }, { system_type: 'task_evidence' }, { is_progress: true }]) {
        ({ episodes, record } = lone());
        episodes.rename(record, cut);  // the replayed row's name, as chat.js renames the card before it notes the row
        episodes.note(record, { ...ending, title: cut, ...row });
        episodes.rename(record, 'Earlier name');
        assert.deepEqual([record.titleEl.textContent, record.episode.name], [cut, cut], JSON.stringify(row));
        episodes.rename(record, 'Adopted later', 'Adopted later');
        assert.equal(record.titleEl.textContent, 'Adopted later', 'an adoption still names it');
    }
    // A pair of two names is no adoption: the coined one moves on beside an owner's other title.
    ({ episodes, record } = lone());
    episodes.rename(record, 'Coined name');
    episodes.note(record, { suggested_name: 'Coined name', title: "Owner's title", is_progress: true });
    episodes.rename(record, 'Coined again');
    assert.equal(record.titleEl.textContent, 'Coined again');
    // An owner may title a work "Continue: …" itself: the words prove nothing of the host, so the title holds.
    ({ episodes, record } = lone());
    episodes.rename(record, 'Continue: Old subject');
    episodes.note(record, { suggested_name: 'Continue: Old subject', title: 'Continue: Old subject', is_progress: true });
    episodes.rename(record, 'Continue: New subject');
    assert.equal(record.titleEl.textContent, 'Continue: Old subject');
    // The host's own title is an admitted successor's, by the chain's fact: the claim it announces plain names it.
    {
        const records = new Map();
        const chain = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const first = card('first', 1000, ''), successor = card('successor', 5000, '');
        for (const one of [first, successor]) records.set(one.groupId, one);
        chain.note(first, { suggested_name: 'Weekly totals', title: 'Weekly totals', status: 'completed',
            continued_by: { state: 'admitted', successor_task_id: 'successor' } });
        chain.note(successor, { suggested_name: 'Continue: Weekly totals', title: 'Continue: Weekly totals', is_progress: true });
        chain.rename(successor, 'Continue: Why the totals differ');
        assert.equal(successor.episode.name, 'Continue: Why the totals differ');
    }
    // A links, card, document or other System row's `title` is its own words, not the work's authored name.
    for (const extra of [{ msg_type: 'links' }, { msg_type: 'card' }, { msg_type: 'document', suggested_name: undefined },
        { system_type: 'acceptance_late_settlement' }]) {
        ({ episodes, record } = lone());
        episodes.rename(record, cut);
        episodes.note(record, ending);
        episodes.note(record, { suggested_name: cut, title: cut, ...extra });
        assert.equal(record.titleEl.textContent, line, JSON.stringify(extra));
    }
    // The work's own record titled and named by nothing else (a task read of its `title` alone) is the author's name,
    // whatever its words: its sentence never stands in for it.
    ({ episodes, record } = lone());
    episodes.rename(record, cut);
    episodes.note(record, { title: cut, wake_summary: cut, wake_line: line, status: 'completed' });
    assert.deepEqual([record.titleEl.textContent, record.episode.title], [cut, cut]);
    // A titled work's other name is never its sentence's, whatever its words (project_naming.summary_stands_as_name).
    ({ episodes, record } = lone());
    episodes.rename(record, cut);
    episodes.note(record, { ...ending, title: 'Weekly report' });
    assert.equal(record.titleEl.textContent, cut);
    assert.equal(episodeHead({ name: cut, summary: cut, line, title: 'Weekly report' }), cut);
    assert.equal(episodeHead({ name: cut, summary: cut, line }), line);
    // The adopted first name is the work's: a later Continue's own subject does not replace it.
    const records = new Map();
    episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
    const origin = card('origin', 1000, '');
    const next = card('next', 5000, '');
    for (const one of [origin, next]) records.set(one.groupId, one);
    episodes.rename(origin, cut);
    episodes.note(origin, { ...ending, system_type: 'task_summary', continued_by: { state: 'admitted', successor_task_id: 'next' } });
    episodes.rename(origin, cut, cut);
    episodes.rename(next, 'Continue: Why the weekly totals differ');
    assert.equal(next.titleEl.textContent, cut);
});

test('names are compared whole as recorded: a shared opening of 80 characters makes neither a stand-in nor a repeat', () => {
    const opening = 'a'.repeat(79);
    const name = `${opening} first`, summary = `${opening} second.`, line = `${summary} and on.`;
    const records = new Map();
    const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
    const own = card('own', 1000, ''), next = card('next', 5000, '');
    for (const record of [own, next]) records.set(record.groupId, record);
    episodes.rename(own, name);
    episodes.note(own, { suggested_name: name, wake_summary: summary, wake_line: line, status: 'completed' });
    assert.equal(own.titleEl.textContent, name, 'no head from a shared opening');
    episodes.note(own, { system_type: 'task_summary', status: 'completed', wake_summary: summary, wake_line: line,
        continued_by: { state: 'admitted', successor_task_id: 'next' } });
    episodes.rename(next, 'Continue: Another subject');
    assert.equal(next.titleEl.textContent, name, 'nor a subject in its place');
    assert.ok(next.episodesEl.innerHTML.includes(line), 'the different line stays in the history');
    // Markdown alone is a different recorded name too.
    assert.equal(episodeHead({ name: 'Ready!', summary: '**Ready!**', line: '**Ready!** and on.' }), 'Ready!');
});

test('a Main portal shows its line in a name\'s place only on its mirror\'s frozen word, plain and once', () => {
    const raw = 'Итог\n\n**Готово**, в т.', folded = 'Итог Готово, в т.';
    const mirror = { system_type: 'project_completion_summary', task_name: folded, wake_summary: raw,
        wake_line: 'Итог\n\n**Готово**, в т. ч. таблицы.', named_by_summary: true, status: 'completed' };
    const build = (...rows) => {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const portal = card('p', 1000, '');
        portal.root.dataset.portal = '1';
        records.set(portal.groupId, portal);
        for (const row of rows) episodes.note(portal, row);
        return { records, episodes, portal, title: () => portal.titleEl.textContent };
    };
    const line = 'Итог Готово, в т. ч. таблицы.';
    // The frozen pair, with a raw task_named and an older row of the same raw name around it.
    const cut = build(mirror);
    for (const step of [() => {}, () => cut.episodes.rename(cut.portal, raw), () => cut.episodes.note(cut.portal, { suggested_name: raw, is_progress: true })]) {
        step();
        assert.equal(cut.title(), line);
    }
    // The work's own record titling it (all a reload knows of an adoption: its task read, the detail shape here) ends
    // the frozen stand-in in either order and after the mirror again, whether the title repeats the cut or not.
    const plain = { ...mirror, task_name: 'Ready!', wake_summary: 'Ready!', wake_line: 'Ready! and on.' };
    const detail = (name) => ({ task_id: 'p', status: 'completed', suggested_name: name, title: name, wake_summary: 'Ready!',
        wake_line: 'Ready! and on.', continued_by: { state: 'admitted', successor_task_id: 'next' } });
    for (const name of ['Ready!', 'A later name']) {
        for (const rows of [[detail(name), plain], [plain, detail(name)], [plain, detail(name), plain]]) {
            assert.equal(build(...rows).title(), name, JSON.stringify([name, rows.indexOf(plain), rows.length]));
        }
    }
    // A later name of the work is its own; an adoption said live is the author's.
    assert.equal(build(plain, { suggested_name: 'A later name', title: 'A later name', is_progress: true }).title(), 'A later name');
    const adopted = build(plain);
    adopted.episodes.rename(adopted.portal, 'Ready!', 'Ready!');
    adopted.episodes.rename(adopted.portal, 'Ready!');
    assert.equal(adopted.title(), 'Ready!');
    // A legacy or authored mirror says nothing: its name reads plain, whatever equal or shortened words it carries.
    for (const [row, name] of [[mirror, folded], [plain, 'Ready!'], [{ ...plain, task_name: `${'a'.repeat(79)}…`, wake_summary: `${'a'.repeat(90)}.`, wake_line: `${'a'.repeat(90)}. and on.` }, `${'a'.repeat(79)}…`]]) {
        const legacy = build({ ...row, named_by_summary: undefined }, { suggested_name: row.wake_summary, is_progress: true });
        legacy.episodes.rename(legacy.portal, row.task_name);
        assert.equal(legacy.title(), name);
    }
    // A linked legacy chain still takes the host's admitted subject by its first record's raw equality, mark or none.
    for (const word of [true, undefined]) {
        const chain = build({ ...plain, named_by_summary: word, continued_by: { state: 'admitted', successor_task_id: 'next' } });
        const next = card('next', 5000, '');
        next.root.dataset.portal = '1';
        chain.records.set('next', next);
        chain.episodes.rename(next, 'Continue: Another subject');
        assert.equal(next.titleEl.textContent, 'Another subject', String(word));
    }
    // The frozen word is this sentence's: another ending's sentence does not take the name's place.
    assert.equal(build(mirror, { system_type: 'task_summary', suggested_name: folded, wake_summary: 'Done.', wake_line: 'Done. and on.', status: 'completed' }).title(), folded);
});

test('a lone Main portal takes its completion row\'s name, which only `task_name` says, and says its sentence once', () => {
    const sentence = 'Проверка завершена.', long = `${'a'.repeat(90)}.`, presented = `${'a'.repeat(79)}…`;
    const cutWords = 'Проверил оба формата, в т.', fuller = 'Проверил оба формата, в т. ч. таблицы.';
    const mirror = { system_type: 'project_completion_summary', status: 'completed', outcome_final: true };
    const marked = { ...mirror, named_by_summary: true };
    // [the start row's name, what a live task_named said, the completion row, the head, the line beside it]
    for (const [start, live, row, head, line] of [
        ['Таблицы', '', { ...marked, task_name: sentence, wake_summary: sentence }, sentence, ''],
        ['', '', { ...marked, task_name: sentence, wake_summary: sentence }, sentence, ''],
        ['Таблицы', sentence, { ...marked, task_name: sentence, wake_summary: sentence }, sentence, ''],
        // Its presented name is cut at 80 characters, its sentence is not: one head, live and reopened.
        ['Таблицы', '', { ...marked, task_name: presented, wake_summary: long }, long, ''],
        ['Таблицы', long, { ...marked, task_name: presented, wake_summary: long }, long, ''],
        // A legacy row: its name plain; the same words are said once, others apart.
        ['Таблицы', '', { ...mirror, task_name: sentence, wake_summary: sentence }, sentence, ''],
        ['Таблицы', '', { ...mirror, task_name: presented, wake_summary: long }, presented, long],
        // An authored name, with or without a start row; a row that says no name leaves the start's.
        ['', '', { ...mirror, task_name: 'Ready!', wake_summary: 'Ready!', wake_line: 'Ready! and on.' }, 'Ready!', 'Ready! and on.'],
        ['Draft', '', { ...mirror, task_name: 'Ready!', wake_summary: 'Ready!', wake_line: 'Ready! and on.' }, 'Ready!', 'Ready! and on.'],
        ['Таблицы', '', { ...mirror, wake_summary: sentence }, 'Таблицы', sentence],
        // Settled from its own record with no mirror (a quiet or moved card): the record naming it, untitled, by that
        // sentence says the same, once; its title or another name says not.
        ['Таблицы', '', { status: 'completed', outcome_final: true, suggested_name: cutWords, wake_summary: cutWords, wake_line: fuller }, fuller, ''],
        ['Таблицы', '', { status: 'completed', outcome_final: true, suggested_name: cutWords, title: cutWords, wake_summary: cutWords, wake_line: fuller }, cutWords, fuller],
        ['Таблицы', '', { status: 'completed', outcome_final: true, suggested_name: 'Таблицы', wake_summary: cutWords, wake_line: fuller }, 'Таблицы', fuller],
    ]) {
        const renamed = [];
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null,
            renamed: (record) => renamed.push(record.titleEl.textContent) });
        const portal = card('p', 1000, start);  // bindRow writes the start row's name on the card, never on its episode
        portal.root.dataset.portal = '1';
        records.set(portal.groupId, portal);
        if (live) episodes.rename(portal, live);
        syncClosingSentence(portal, row);
        episodes.note(portal, row);
        portal.finished = true;
        const told = JSON.stringify([start, live, row]);
        assert.deepEqual([portal.titleEl.textContent, portal.suggestedName, closingLine(portal)], [head, head, line], told);
        if (portal.titleEl.textContent !== (live || start)) assert.equal(renamed.at(-1), head, 'its headline owner hears it');
        const writes = renamed.length;
        episodes.note(portal, row);
        assert.equal(renamed.length, writes, `the same row writes nothing: ${told}`);
    }
    // An adoption said live stays the author's through the row and its reading again.
    const records = new Map();
    const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
    const adopted = card('p', 1000, 'Таблицы');
    adopted.root.dataset.portal = '1';
    records.set(adopted.groupId, adopted);
    episodes.rename(adopted, 'Ready!', 'Ready!');
    episodes.note(adopted, { ...marked, task_name: sentence, wake_summary: sentence });
    assert.equal(adopted.titleEl.textContent, 'Ready!');
    // A mere suggestion from a row still uses the ordinary card's `rename` path.
    const ordinary = card('o', 1000, 'Таблицы');
    records.set(ordinary.groupId, ordinary);
    episodes.note(ordinary, { status: 'completed', suggested_name: 'Check totals' });
    assert.equal(ordinary.titleEl.textContent, 'Таблицы');
});

test('a first episode named by its closing sentence yields to a new subject, and its history says the line once', () => {
    const line = 'Проверил оба формата, в т. ч. таблицы.';
    const cut = 'Проверил оба формата, в т.';
    const subject = 'Why the weekly totals differ';
    for (const successor of [`Continue: ${subject}`, `Continue: ${cut}`, `Continue: ${line}`]) {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const origin = card('origin', 1000, '');
        const next = card('next', 5000, '');
        for (const record of [origin, next]) records.set(record.groupId, record);
        episodes.rename(origin, cut);
        episodes.note(origin, { suggested_name: cut, wake_summary: cut, wake_line: line, status: 'completed',
            system_type: 'task_summary', continued_by: { state: 'admitted', successor_task_id: 'next' } });
        episodes.rename(next, successor);
        const history = next.episodesEl.innerHTML.split('data-episode="2"')[0];
        assert.equal(next.titleEl.textContent, successor.endsWith(subject) ? subject : line,
            'a Continue of the sentence itself is no new subject');
        assert.match(history, new RegExp(`chat-live-episode-name">${line.replaceAll('.', '\\.')}</span>`));
        assert.doesNotMatch(history, /chat-live-episode-summary/, 'the line is not said twice');
        assert.equal(origin.episode.name, cut, 'the recorded name stays its own');
    }
});

test('a new attempt clears both forms of the portal closing line and keeps a line it never owned', () => {
    const line = 'Проверил оба формата, в т. ч. таблицы.', cut = 'Проверил оба формата, в т.';
    const portal = (extra = {}) => ({ groupId: 'p', isSubagent: false, finished: true, cardAttempt: 1,
        wakeSummary: cut, wakeLine: line, suggestedName: 'Export', titleEl: { textContent: 'Export' },
        root: { dataset: { portal: '1' } }, causeHeld: false, ...extra });
    const fromClosingLine = closingLine(portal()); // the value work_portal's dropLine writes
    assert.equal(fromClosingLine, line);
    const resay = (record) => syncClosingSentence(record, { task_attempt: 1, type: 'task_done',
        status: 'completed', wake_summary: 'Пересобрал таблицу.' });
    for (const transition of [(record) => selectCardAttempt(record, 2), resay]) {
        for (const [before, after] of [[fromClosingLine, ''], [cut, ''], ['Reading the logs', 'Reading the logs']]) {
            const record = portal({ collapsedActivity: before });
            transition(record);
            assert.equal(record.collapsedActivity, after, before);
        }
    }
    const held = portal({ causeHeld: true, collapsedActivity: 'The retry needs a decision' });
    selectCardAttempt(held, 2);
    assert.equal(held.collapsedActivity, '', 'a held cause still clears on its own');
});

test('the subject the host admitted stays the work\'s through a later episode that closes in the same words', () => {
    const sentence = 'Посчитал первую часть.', subject = 'Сверка экспорта.';
    for (const portal of [false, true]) {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const [origin, middle, next] = ['origin', 'middle', 'next'].map((id, index) => card(id, 1000 * (index + 1), ''));
        for (const record of [origin, middle, next]) {
            if (portal) record.root.dataset.portal = '1';
            records.set(record.groupId, record);
        }
        const ended = (words, successor_task_id) => ({ ...words, status: 'completed', continued_by: { state: 'admitted', successor_task_id } });
        episodes.rename(origin, sentence);
        episodes.note(origin, ended({ suggested_name: sentence, wake_summary: sentence, system_type: 'task_summary' }, 'middle'));
        episodes.rename(middle, `Continue: ${subject}`);
        assert.equal(middle.titleEl.textContent, subject);
        for (const words of [{ wake_summary: subject }, { wake_summary: 'Сверка', wake_line: subject }]) {
            episodes.note(middle, ended({ suggested_name: `Continue: ${subject}`, ...words, system_type: 'task_summary' }, 'next'));
            episodes.rename(next, `Continue: ${subject}`);
            assert.equal(next.titleEl.textContent, subject, JSON.stringify([portal, words]));
        }
    }
});

test('an unmarked mirror may repeat the exact sentence its own record proved without erasing the full portal head', () => {
    const cut = 'Проверил оба формата, в т.', line = 'Проверил оба формата, в т. ч. таблицы.';
    const own = { status: 'completed', outcome_final: true, task_attempt: 1, suggested_name: cut,
        wake_summary: cut, wake_line: line };
    const mirror = { system_type: 'project_completion_summary', status: 'completed', task_attempt: 1,
        task_name: cut, wake_summary: cut };
    // As chat.js noteTaskDetails reads each row: the card's closing sentence, then its episode.
    const build = (...rows) => {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const portal = card('p', 1000, '');
        portal.root.dataset.portal = '1';
        records.set(portal.groupId, portal);
        for (const row of rows) {
            syncClosingSentence(portal, row);
            episodes.note(portal, row);
        }
        portal.finished = true;
        return portal;
    };
    // One reading of the line: the head says it whole, and the closing line neither repeats nor shortens it.
    const shown = (portal) => [portal.titleEl.textContent, closingLine(portal)];
    for (const rows of [[own, mirror], [mirror, own]]) {
        const portal = build(...rows);
        assert.deepEqual(shown(portal), [line, ''], JSON.stringify(rows));
        assert.deepEqual(portal.episode.cut, { name: cut, summary: cut });
    }
    // Another attempt's mirror, or an ending of this attempt that owns its sentence and says none, is no repeat: the
    // older line leaves the head and the closing line alike, and a late repeat after that ending does not bring it back.
    const { wake_line: _line, ...bare } = own;
    for (const rows of [[own, { ...mirror, task_attempt: 2 }], [own, mirror, { ...bare, wake_summary: '' }],
        [own, { ...bare, wake_summary: '' }, mirror]]) {
        assert.deepEqual(shown(build(...rows)), [cut, ''], JSON.stringify(rows));
    }
    assert.equal(build(mirror).episode.cut, undefined, 'no origin inferred from a legacy row alone');
    for (const delta of [{ named_by_summary: false }, { task_name: 'Another title' },
        { wake_summary: 'Другая сверка.' }, { task_attempt: 2 }]) {
        const portal = build(own, { ...mirror, ...delta });
        assert.equal(portal.episode.cut, undefined, JSON.stringify(delta));
        assert.equal(portal.episode.line, undefined, 'the older line has no matching identity');
    }
    assert.equal(build({ ...own, title: cut }, mirror).titleEl.textContent, cut, 'equal words may be authored');
});

test('the host\'s word on its own record decides a stand-in where equal or unequal first sentences cannot', () => {
    const line = 'Ready! also checked the tables.', whole = 'Checked e.g. CSV.', subject = 'Why the totals differ';
    // Projected as the host shows them (completion_gist): a name its namer coined that is the first sentence (word
    // false), and an older name the whole one-sentence gist gave, longer than the first sentence (word true).
    const coined = { status: 'completed', outcome_final: true, task_attempt: 1, suggested_name: 'Ready!',
        wake_summary: 'Ready!', wake_line: line, named_by_summary: false };
    const older = { status: 'completed', outcome_final: true, task_attempt: 1, suggested_name: whole,
        wake_summary: 'Checked e.g.', wake_line: whole, named_by_summary: true };
    const { named_by_summary: _word, ...unworded } = coined;
    const mirror = { system_type: 'project_completion_summary', status: 'completed', task_attempt: 1,
        task_name: 'Ready!', wake_summary: 'Ready!' };  // an ordinary run's: its producer marks no origin
    const works = (portal, ...ids) => {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const cards = ids.map((id, index) => card(id, 1000 * (index + 1), ''));
        for (const one of cards) {
            if (portal) one.root.dataset.portal = '1';
            records.set(one.groupId, one);
        }
        return { episodes, cards };
    };
    for (const portal of [false, true]) {
        // The coined name stays the head with its longer line under it, through equal words without a word and
        // an unmarked mirror repeating them.
        for (const rows of [[coined], [coined, unworded], [coined, mirror]].slice(0, portal ? 3 : 2)) {
            const { episodes, cards: [work] } = works(portal, 'w');
            episodes.rename(work, 'Ready!');
            for (const row of rows) {
                syncClosingSentence(work, row);
                episodes.note(work, row);
            }
            work.finished = true;
            assert.deepEqual([work.titleEl.textContent, closingLine(work)], ['Ready!', line], JSON.stringify([portal, rows]));
        }
        // A Continue's subject takes the head of the work its sentence named, and only that one.
        for (const [first, head] of [[coined, 'Ready!'], [older, subject]]) {
            const { episodes, cards: [origin, next] } = works(portal, 'origin', 'next');
            episodes.rename(origin, first.suggested_name);
            episodes.note(origin, { ...first, continued_by: { state: 'admitted', successor_task_id: 'next' } });
            episodes.rename(next, `Continue: ${subject}`);
            assert.equal(next.titleEl.textContent, head, JSON.stringify([portal, first.suggested_name]));
        }
    }
});

test('a stamped Continue title does not pin the episode, and its stamp does not make the chain', () => {
    const workName = 'Таблицы ✨'.repeat(12);
    const hostTitle = `Continue: ${Array.from(workName).slice(0, 80).join('')}`.trimEnd();
    const detail = { status: 'completed', suggested_name: hostTitle, title: hostTitle,
        wake_summary: 'Продолжил сверку.',
        metadata: { continuation: { predecessor_task_id: 't-1', work_id: 't-1', work_name: workName } } };
    const linked = { status: 'failed', system_type: 'task_summary',
        continued_by: { state: 'admitted', successor_task_id: 't-2' } };
    for (const portal of [false, true]) for (const linkFirst of [false, true]) {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const first = card('t-1', 1000, 'Сверка'), next = card('t-2', 5000, hostTitle);
        for (const record of [first, next]) {
            if (portal) record.root.dataset.portal = '1';
            records.set(record.groupId, record);
        }
        if (linkFirst) episodes.note(first, linked);
        episodes.note(next, detail);
        assert.equal(next.episode.admission, Array.from(workName).slice(0, 80).join('').trimEnd(),
            'the host title proves the subject it admitted the Continue under, cut to 80 code points');
        if (!linkFirst) assert.deepEqual([first.root.hidden, next.episodesEl.hidden], [false, true]);
        episodes.rename(next, 'Continue: Новая тема');
        assert.equal(next.episode.name, 'Continue: Новая тема');
        if (!linkFirst) episodes.note(first, linked);
        assert.equal(next.titleEl.textContent, 'Сверка');
        assert.equal(first.root.hidden, true);
        assert.match(next.episodesEl.innerHTML, /chat-live-episode-name">Continue: Новая тема/);
    }
    for (const row of [{ ...detail, metadata: undefined },
        { ...detail, title: 'Continue: Авторское название', suggested_name: 'Continue: Авторское название' }]) {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const lone = card('lone', 1000, row.title);
        records.set(lone.groupId, lone);
        episodes.note(lone, row);
        episodes.rename(lone, 'Continue: Совсем новая');
        assert.equal(lone.episode.admission, '');
        assert.equal(lone.titleEl.textContent, row.title, 'a literal or separately authored title keeps its name');
    }
});

test('a linked Continue gives the work its admitted subject, not the episode’s later name', () => {
    const line = 'Проверил оба формата, в т. ч. таблицы.', cut = 'Проверил оба формата, в т.';
    const work = 'Сверка таблиц', hostTitle = `Continue: ${work}`;
    const echo = { status: 'completed', system_type: 'task_summary', suggested_name: hostTitle, title: hostTitle,
        wake_summary: 'Продолжил сверку.' };
    const typed = { status: echo.status, suggested_name: hostTitle, title: hostTitle, wake_summary: echo.wake_summary,
        metadata: { continuation: { predecessor_task_id: 't-1', work_id: 't-1', work_name: work } } };
    const ending = { status: 'completed', system_type: 'task_summary', suggested_name: cut,
        wake_summary: cut, wake_line: line };
    const link = { ...ending, continued_by: { state: 'admitted', successor_task_id: 't-2' } };
    for (const portal of [false, true]) for (const linkFirst of [false, true]) {
        const records = new Map();
        const episodes = createTaskEpisodes({ records, reanchor: () => false, activity: () => null });
        const first = card('t-1', 1000, ''), next = card('t-2', 5000, '');
        for (const record of [first, next]) {
            if (portal) record.root.dataset.portal = '1';
            records.set(record.groupId, record);
        }
        episodes.note(first, ending);
        if (linkFirst) episodes.note(first, link);
        episodes.note(next, typed);
        episodes.note(next, echo);
        episodes.rename(next, 'Continue: Новый отчёт');
        if (!linkFirst) episodes.note(first, link);
        const told = JSON.stringify([portal, linkFirst]);
        assert.equal(next.episode.admission, work, `the proof survives the echo: ${told}`);
        assert.deepEqual([next.titleEl.textContent, next.episodeName, next.suggestedName], [work, work, work],
            `the work keeps the subject its admission proved: ${told}`);
        assert.equal(first.root.hidden, true, told);
        assert.match(next.episodesEl.innerHTML, /chat-live-episode-name">Continue: Новый отчёт/,
            `the attempt keeps its own later name on its line: ${told}`);
    }
});

// #5096 third review. `linkChain` admits each card's successor the way its record says it (`continued_by`).
const linkChain = (episodes, chain) => chain.slice(0, -1).forEach((record, index) => episodes.note(record, { status: 'failed',
    system_type: 'task_summary', continued_by: { state: 'admitted', successor_task_id: chain[index + 1].groupId } }));
// chat.js disposeLiveCard: what its work keeps runs once the card has left the registry.
const letGoOf = (episodes, records, record) => { const kept = episodes.release(record); records.delete(record.groupId); kept?.(); };

// (2) A room's card stands where its own episode began even once the earlier episode's page has left, and stays drawn
// for the work with nothing but its summary.
test('a room places a continued card at its record\'s start after the earlier episode left, and it still stands for the work', () => {
    const records = new Map(), moves = [];
    const episodes = createTaskEpisodes({ records, isMain: false, activity: () => null,
        reanchor: (record, time) => (moves.push([record.groupId, time]), true) });
    const first = card('t-1', 1000, 'Audit'), next = card('t-2', 9000, 'Continue: Audit');
    for (const record of [first, next]) records.set(record.groupId, record);
    linkChain(episodes, [first, next]);
    letGoOf(episodes, records, first);
    moves.length = 0;
    episodes.note(next, { status: 'completed', system_type: 'task_summary', outcome_final: true,
        terminal_time: { v: 1, occurred_at: '2026-10-10T12:00:55Z', attempt: { started_at: '2026-10-10T12:00:40Z' } } });
    assert.deepEqual(moves, [['t-2', { ts: Date.parse('2026-10-10T12:00:40Z'), tsTail: '', exact: true }]], 'its record\'s start places it');
    assert.equal(next.titleEl.textContent, 'Audit', 'it keeps the work\'s name');
    assert.equal(episodes.represents(next), true, 'the work\'s card while its own row is loaded');
    assert.equal(episodes.represents(first), false, 'a card that left stands for nothing');
});

// (3) A late update of an episode whose page left draws its card again: it folds into the work's card still here, through
// a middle episode that left too, keeping every known episode's number.
test('an earlier episode drawn again after its page left folds into the newest card, through a released middle one', () => {
    const records = new Map();
    const episodes = createTaskEpisodes({ records, isMain: false, activity: () => null });
    const chain = [card('t-1', 1000, 'Audit'), card('t-2', 5000, 'Continue: Audit'), card('t-3', 9000, 'Continue: Audit')];
    for (const record of chain) records.set(record.groupId, record);
    linkChain(episodes, chain);
    letGoOf(episodes, records, chain[1]);
    letGoOf(episodes, records, chain[0]);
    const late = card('t-1', 1200, 'Audit');
    records.set(late.groupId, late);
    let placed = 0;
    episodes.sync(late, () => { placed += 1; });
    assert.equal(placed, 1, 'the late card is placed, as a folded shell');
    assert.deepEqual([late.root.hidden, late.root.dataset.episodeOf, chain[2].root.hidden], [true, 't-3', false], 'one card');
    assert.match(chain[2].episodesEl.innerHTML, /data-episode="1".*data-episode="3" data-current="1"/s, 'numbers kept');
    assert.doesNotMatch(chain[2].episodesEl.innerHTML, /data-episode="2"/, 'the released middle episode has no line');
});

// (3) An unnamed work whose earlier episodes all left keeps no line or Details of them.
test('an unnamed work\'s card drops the lines and Details of episodes whose pages left', () => {
    const { prior } = installDom();
    try {
        const shell = (id, ts) => Object.assign(card(id, ts, ''), { titleEl: { textContent: '' }, suggestedName: '',
            timelineEl: document.createElement('div'), episodeHistoryEl: document.createElement('div') });
        const first = shell('t-1', 1000), next = shell('t-2', 5000);
        const records = new Map([[first.groupId, first], [next.groupId, next]]);
        const episodes = createTaskEpisodes({ records, isMain: false, activity: () => null });
        linkChain(episodes, [first, next]);
        assert.equal(next.episodeName, undefined, 'the work has no name to keep');
        assert.deepEqual([next.episodesEl.hidden, next.episodeHistoryEl.hidden], [false, false]);
        letGoOf(episodes, records, first);
        episodes.sync(next);
        assert.deepEqual([next.episodesEl.hidden, next.episodesEl.innerHTML], [true, ''], 'no line of the episode that left');
        assert.equal(next.episodeHistoryEl.hidden, true, 'no empty Details');
    } finally { restoreDom(prior); }
});
