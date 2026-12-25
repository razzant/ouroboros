// The conversation activity block (docs/DESIGN.md "Conversation activity
// block"): one predicate over the record's facts decides whether a turn's block
// is in the transcript — always-shown kinds, open attention (a model wait, a
// pending stop, a host-attested Stop), children, reviews, content rows, a
// terminal outcome other than Done. A receipt row (a host-stamped addressing
// call, or the replay summary of a turn that ran only such calls) is not
// content. Presence is the same live, on reload and on reconnect; a wait-only
// block leaves with its wait and its resolved episode cannot reopen it; the
// header keeps the server room's word beside a block (a card never sets it).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test, { after } from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import {
    applyToolObservation, clearStickyCardState, noteToolCall, noteToolHostMetrics, toolEvidenceView,
} from '../modules/chat_activity.js';
import { mergeHistoricalTimelineItem } from '../modules/chat_history_replay.js';
import { nextRevisionOrder } from '../modules/chat_timeline_order.js';
import { upsertToolFoldRow } from '../modules/chat_render_batch.js';
import { adoptCardAttempt, cardMetricFacts, foldCardMetrics, selectCardAttempt } from '../modules/settled_card.js';
import * as settledCard from '../modules/settled_card.js';
import { summarizeChatLiveEvent } from '../modules/log_events.js';
import { clock } from '../modules/work_status.js';
import { ElementStub, installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';
import { socketListeners } from './helpers/socket_listeners.js';
import { projection, room, work } from './work_fixture.js';

// The folded row a sequence of observations produces, with no DOM in the way.
const fold = (...observations) => {
    const record = {};
    for (const observation of observations) noteToolCall(record, observation);
    return toolEvidenceView(record.toolFold);
};
// Modern host fixtures carry invocation identity; legacy independence is tested separately.
const invocation = row => row.tool_call_id ? { invocation_id: `host-${row.tool_call_id}` } : {};
const frame = (type, task, row) => summarizeChatLiveEvent({ type, task_id: task, _live_tool_frame: true, ...invocation(row), ...row });

// The flat fixture's querySelector does not descend; the status badge and
// card internals need a real descendant lookup.
const originalQuery = ElementStub.prototype.querySelector;
after(() => { ElementStub.prototype.querySelector = originalQuery; });
ElementStub.prototype.querySelector = function (selector) {
    const direct = originalQuery.call(this, selector);
    if (direct) return direct;
    for (const child of this.children) { const found = child.querySelector(selector); if (found) return found; }
    return null;
};

// The flat fixture parses markup into bare children; give each parsed child
// the markup from its own tag onward so a rendered row's text is assertable.
const innerHTMLDescriptor = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML');
Object.defineProperty(ElementStub.prototype, 'innerHTML', {
    configurable: true,
    get() { return innerHTMLDescriptor.get.call(this); },
    set(value) {
        innerHTMLDescriptor.set.call(this, value);
        const html = String(value || '');
        let cursor = 0;
        for (const child of this.children) {
            const index = html.indexOf(`<${child.tagName.toLowerCase()}`, cursor);
            if (index < 0) continue;
            child._innerHTML = html.slice(index);
            cursor = index + 1;
        }
    },
});

const TS = '2026-09-15T12:00:00Z';
const TASK = 'turn-a';

// `dom` passes installDom's options: `timelineText` gives timeline rows real text nodes, so a row the keyed patcher
// rewrites in place reads its new words (the flat parse keeps a row's first markup; neither models a class patch).
// `dom.historyGate`, set at any time, holds the answer of each history read asked meanwhile until it resolves.
function fixture(history = [], detail = { active_direct_turns: [] }, chatId = 1, dom = {}) {
    let historyReads = 0;
    const requests = [];
    const env = installDom(async (url) => {
        requests.push(String(url));
        const isHistory = String(url).startsWith('/api/chat/history');
        if (isHistory) historyReads++;
        if (isHistory && dom.historyGate) await dom.historyGate;
        return { ok: true, json: async () => isHistory
            ? { profile_scope: PREVIEW_SCOPE, messages: history, window: { complete: true } }
            : detail };
    }, dom);
    const handlers = socketListeners();
    let generation = 0;
    const instance = createChatInstance({
        ws: { on: handlers.on, isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, chatId, idPrefix: 'chat', mountEl: env.mount,
        stateSnapshots: { begin: () => ({ generation: ++generation, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
    });
    const messages = document.byId.get('chat-messages');
    const nodes = (node) => [node, ...(node?.children || []).flatMap(nodes)];
    return {
        instance, messages, requests, historyReads: () => historyReads,
        card: (id = TASK) => walkCard(messages, id),
        rows: (id = TASK) => nodes(walkCard(messages, id)).filter((n) => n.classList?.contains('chat-live-line')),
        meta: (id = TASK) => walkCard(messages, id)?.querySelector('[data-live-meta]')?.innerHTML || '',
        // The labelled facts beyond the compact line (tool calls, models, origin): the card's own details list.
        facts: (id = TASK) => walkCard(messages, id)?.querySelector('[data-live-facts]')?.innerHTML || '',
        status: () => env.mount.querySelector('.status-badge')?.textContent,
        typingHidden: () => messages.children
            .find((node) => String(node.className || '').includes('typing-bubble'))?.style.display === 'none',
        emit: (type, row) => handlers.get(type)({ chat_id: chatId, ts: TS, ...row }),
        log: (row) => handlers.get('log')({ chat_id: chatId, data: { task_id: TASK, ts: TS, ...invocation(row), ...row } }),
        // The census rows (the cards' facts) beside the server's room and works for them. Plain thinking or working
        // rows default to the room the server rolls up for them; any other state names its room and works.
        census: (rows, serverRoom = plainRoom(rows), works = rows.map((row) => work(row))) => instance.hydrateStateSnapshot({
            active_chat_activities: rows, active_chat_activities_complete: true, supervisor_ready: true,
            ...projection(chatId, works, serverRoom),
        }, Infinity, ++generation),
        close() { instance.destroy(); restoreDom(env.prior); },
    };
}

// The server's room for rows that only think or work: Working, or the one exact call they share.
function plainRoom(rows) {
    if (!rows.length || !rows.every((row) => ['thinking', 'working'].includes(row.phase) && !row.owner_wait
        && !row.required_question && !row.required_question_unavailable)) return null;
    const calls = new Set(rows.map((row) => row.phase));
    return room('working', { call: calls.size === 1 ? [...calls][0] : '' });
}
const asked = (row, extra = {}) => work(row, { activity: 'waiting', release: 'owner',
    because: [{ code: 'owner_answer', text: 'Waiting for your answer' }], turn: [{ kind: 'question', task_id: row.activity_id }], ...extra });
const askedRoom = (row) => room('waiting', { turn: [{ kind: 'question', task_id: row.activity_id }] });
const unconfirmed = (row) => work(row, { activity: 'unknown', confirmed: false });

const toolCarrier = (evidence, extra = {}) => ({ task_id: TASK, role: 'system', system_type: 'task_evidence',
    text: '', ts: TS, narration: false, tool_evidence: evidence, ...extra });

test('inert tool carrier restores a speechless card without invented narration or activity', async () => {
    const f = fixture([toolCarrier({ observations: [{ key: 'one', tool: 'read_file', fact: 'settled', status: 'ok' }] })]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.ok(f.card());
        assert.match(f.rows().map(row => row.innerHTML).join(' '), /1 tool call/);
        assert.equal(f.card().querySelector('[data-live-phase]').hidden, true, 'history alone confers no liveness');
        assert.match(f.meta(), /Activity unconfirmed/, 'the hidden chip is replaced by the meta label');
        assert.match(f.meta(), /1 tool call/);
        assert.equal(f.card().querySelector('[data-resume-run]'), null);
        assert.equal(f.card().querySelector('[data-cancel-run]'), null);
        assert.equal(f.card().querySelector('[data-live-title]').textContent, '');
        assert.equal(f.messages.children.filter(row => row.classList.contains('chat-bubble')
            && !row.classList.contains('typing-bubble')).length, 0);
    } finally { f.close(); }
});

test('empty incomplete tool evidence stays visible and never reads as zero calls', async () => {
    const f = fixture([toolCarrier({ observations: [], legacy: { calls: 0 }, coverage: {
        source: 'logs/tools.jsonl', live_size: 0, live_window: 0, archives_bounded: true,
        archives: 3, archives_available: 4, shown: 0, matched: 0, gaps: ['unreadable_source'] } })]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.ok(f.card());
        const text = f.rows().map(row => row.innerHTML).join(' ');
        assert.match(text, /Tool history incomplete/);
        assert.doesNotMatch(text, /0 tool calls/);
        assert.doesNotMatch(f.facts(), /<dt>Tool calls/);
        f.census([{ activity_id: TASK, chat_id: 1, kind: 'managed_task', phase: 'working' }]);
        assert.equal(f.historyReads(), 1, 'census updates never replay tool history');
    } finally { f.close(); }
});

test('a bounded physical window still settles all identified calls of a known task total', () => {
    const record = { groupId: 't' };
    const view = noteToolHostMetrics(record, { calls: 1, errors: 1, waits: ['one'], evidence: { observations: [
        { key: 'tool:t:one', tool: 'read_file', fact: 'wait_ended', status: 'unknown' },
        { key: 'tool:t:one', tool: 'read_file', fact: 'settled', status: 'ok' },
    ], coverage: { live_size: 1000, live_window: 500, source: 'logs/tools.jsonl' } } });
    assert.equal(view.errors, 0, 'verified late settlement retires the provisional wait error');
    assert.match(view.headline, /wait ended/);
    assert.doesNotMatch(view.fullBody, /incomplete/);
    assert.match(view.fullBody, /Only recent tool history was read/);
    assert.doesNotMatch(view.headline, /outcome unknown/);
    assert.equal(record.toolFold.coverage.live_window, 500, 'physical read bounds remain separate raw evidence');
});

// Only a wait the host counted and named (`wait_ended_invocation_ids`) retires, on its own invocation's settlement
// without an error: no other call, count, tool or time stands in for that identity.
test('a frozen error survives every tie the host did not name as its own settled wait', () => {
    const call = (id, ...facts) => facts.map(fact => ({ key: `tool:t:${id}`, tool: 'read_file', fact,
        status: fact !== 'settled' ? 'unknown' : id.startsWith('fail') ? 'error' : 'ok' }));
    const errors = (host, observations, coverage, legacy) => noteToolHostMetrics({ groupId: 't' },
        { calls: 2, errors: 1, ...host, evidence: { observations, coverage, legacy } }).errors;
    const settled = call('w', 'started', 'wait_ended', 'settled');
    assert.equal(errors({ waits: ['w'] }, settled), 0, 'its own named wait settled');
    assert.equal(errors({}, settled), 1, 'old summary with an incomplete journal');
    assert.equal(errors({ calls: 1 }, settled), 0, 'old summary with all calls settled');
    assert.equal(errors({ calls: 1, waits: [] }, settled), 1, 'the counted error was not a wait');
    const onlySuccess = call('w', 'settled');
    for (const waits of [['w'], ['foreign'], []]) {
        const view = noteToolHostMetrics({ groupId: 't' }, { calls: 1, errors: 1, waits, evidence: { observations: onlySuccess } });
        assert.equal(view.errors, waits.includes('w') ? 0 : 1);
        assert.equal(view.headline.includes('wait ended'), waits.length > 0);
    }
    assert.equal(errors({ waits: ['mine'] }, [...settled, ...call('mine', 'started', 'wait_ended')]), 1,
        'another attempt\'s settled wait never stands in for the named one');
    assert.equal(errors({ waits: ['w'] }, settled.map(row => ({ ...row, key: 'tool:kid:w' }))), 1,
        'a member\'s invocation is keyed by its own task');
    for (const coverage of [{ matched: 9, shown: 4 }, { gaps: ['torn_archive_line'] }]) {
        assert.equal(errors({ waits: ['w'] }, call('w', 'started', 'wait_ended'), coverage), 1, JSON.stringify(coverage));
    }
    assert.equal(errors({ waits: ['w'] }, [], undefined, { calls: 2, errors: 0, wait_ended: true }), 1, 'legacy rows never join');
    assert.equal(errors({ errors: 2, waits: ['w'] }, settled), 1, 'a separate admission error stays');
    assert.equal(errors({ waits: ['fail'] }, call('fail', 'started', 'wait_ended', 'settled')), 1, 'a late failure counts once');
    const stopped = settled.map(row => (row.fact === 'settled' ? { ...row, status: 'interrupted' } : row));
    assert.equal(errors({ waits: ['w'] }, stopped), 1, 'a control ending the call is no success');
    // One invocation retires once, by its name or by the superseded host error; that fallback needs complete evidence.
    const superseded = settled.map(row => (row.fact === 'settled' ? { ...row, hadHostError: true } : row));
    assert.equal(errors({ calls: 1, errors: 2, waits: ['w'] }, superseded), 1);
    assert.equal(errors({ calls: 1 }, superseded), 0);
    assert.equal(errors({ calls: 1 }, superseded, { matched: 3, shown: 1 }), 1);
});

// The names pair with the count that states them: a later count without names names none; a carrier stating
// no count keeps the pair it had.
test('a counted wait\'s name follows the count that states it', () => {
    const record = { groupId: 't' };
    const settled = ['wait_ended', 'settled'].map(fact => ({ key: 'tool:t:w', tool: 'read_file', fact,
        status: fact === 'settled' ? 'ok' : 'unknown' }));
    assert.equal(noteToolHostMetrics(record, { calls: 1, errors: 1, waits: ['w'], evidence: { observations: settled } }).errors, 0);
    assert.equal(noteToolHostMetrics(record, { calls: 1 }).errors, 0, 'no count stated: the pair stands');
    assert.equal(noteToolHostMetrics(record, { calls: 1, errors: 1, waits: [] }).errors, 1, 'a new count names none');
});

for (const archives of [0, 3, 4, 12]) test(`global tool read bounds preserve settled outcomes and receipt-only visibility: archives=${archives}`, async () => {
    const coverage = { source: 'logs/tools.jsonl', live_size: 1000, live_window: 500,
        archives: Math.min(archives, 3), archives_available: archives, archives_bounded: archives > 3, matched: 0, shown: 0 };
    const record = {};
    const view = noteToolHostMetrics(record, { calls: 2, evidence: { coverage, observations: ['one', 'two'].map(key =>
        ({ key, tool: 'route_to_project', fact: 'settled', status: 'ok', receipt: true })) } });
    assert.equal(view.headline, '2 tool calls');
    assert.equal(view.receipt, true);
    assert.match(view.fullBody, /Only recent tool history was read/);
    const f = fixture([{ role: 'assistant', task_id: TASK, text: 'Hello', ts: TS },
        toolCarrier({ coverage, observations: [] })]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.equal(f.card(), null, 'ordinary bounded history invents no tool-only card for speech');
    } finally { f.close(); }
});

// #2400: counted calls with no record read are unread behind a bound, missing after a failed or
// complete read; only an observed start, wait end or legacy start makes an outcome unknown.
test('host-counted calls without records stay counted, never unknown outcomes (#2400)', () => {
    const whole = { source: 'logs/tools.jsonl', live_size: 10, live_window: 10, archives: 0, archives_available: 0,
        shown: 0, matched: 0 };
    const view = (coverage, host = { calls: 14, errors: 0 }, observations = [], legacy) =>
        noteToolHostMetrics({}, { ...host, evidence: { coverage: { ...whole, ...coverage }, observations, legacy } });
    const archived = { archives_bounded: true, archives: 3, archives_available: 40 };
    for (const bound of [archived, { archives: 3, archives_available: 40 }, { live_size: 2000, live_window: 500 }]) {
        const row = view(bound);
        assert.deepEqual([row.headline, row.phase], ['14 tool calls', 'result'], JSON.stringify(bound));
        assert.match(row.fullBody, /^Only recent tool history was read\. Source: logs\/tools\.jsonl\./);
    }
    const newest = Array.from({ length: 200 }, (_, n) => ({ key: `c${n}`, tool: 'read_file', fact: 'settled', status: 'ok' }));
    const listed = view({ shown: 200, matched: 230 }, { calls: 230, errors: 0 }, newest);
    assert.equal(listed.headline, '230 tool calls', 'the newest listed calls are a bound, not unknown ones');
    assert.match(listed.fullBody, /^Only recent tool history was read\./);
    assert.equal(view(archived, { calls: 14, errors: 2 }).headline, '14 tool calls · 2 errors', 'host errors stay');
    const some = view(archived, { calls: 14, errors: 1 }, [{ key: 'one', tool: 'read_file', fact: 'settled', status: 'ok' }]);
    assert.equal(some.headline, '14 tool calls · 1 error', 'a partial read never retires the frozen error');
    for (const failed of [{ gaps: ['torn_archive_line'] }, { live_size: undefined }, {}]) {
        const row = view(failed);
        assert.equal(row.headline, '14 tool calls', `${JSON.stringify(failed)}: no outcome from the deficit`);
        assert.match(row.fullBody, /^Invocation evidence is incomplete\./);
    }
    assert.match(view({ ...archived, gaps: ['malformed_jsonl'] }).fullBody, /^Invocation evidence is incomplete\./,
        'a bound never hides a read failure');
    for (const fact of ['started', 'wait_ended']) {
        const row = view(archived, { calls: 14 }, [{ key: fact, tool: 'read_file', fact, status: 'unknown' }]);
        assert.match(row.headline, /outcome unknown/, `${fact} observed behind a bound`);
    }
    assert.match(view(archived, { calls: 14 }, [], { calls: 1, unknown: true }).headline, /outcome unknown/);
});

// The same reading on a real history response (tests/test_history_tool_carriers.py produces it):
// reload and a reconnect re-read both rebuild the finished card from host totals.
test('reload and reconnect keep a bounded card counted while a seen start stays unknown (#2400)', async () => {
    const produced = process.env.OURO_TEST_BOUNDED_TOOL_HISTORY;
    const bounded = { source: 'logs/tools.jsonl', live_size: 300, live_window: 300, archives: 3, archives_available: 5,
        archives_bounded: true, shown: 0, matched: 0, gaps: [] };
    const seen = { key: 'tool:started-run:s1', tool: 'read_file', fact: 'started', status: 'unknown', live: false };
    const history = produced ? JSON.parse(readFileSync(produced, 'utf8')).messages : [
        { task_id: 'archived-run', role: 'assistant', text: 'Health check done.', ts: TS, chat_id: 1 },
        { task_id: 'archived-run', role: 'system', system_type: 'task_summary', text: 'Checked.', ts: TS, chat_id: 1,
            tool_calls: 14, tool_errors: 0, tool_call_counts: { read_file: 10, run_command: 4 },
            tool_evidence: { observations: [], legacy: { calls: 0 }, coverage: bounded } },
        { task_id: 'started-run', role: 'system', system_type: 'task_summary', text: 'Stopped.', ts: TS, chat_id: 1,
            tool_calls: 1, tool_errors: 0,
            tool_evidence: { observations: [seen], legacy: { calls: 0 }, coverage: { ...bounded, shown: 1, matched: 1 } } },
    ];
    const f = fixture(history);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        for (const reconnect of [false, true]) {
            if (reconnect) { f.emit('open', { previouslyConnected: true }); await new Promise(setImmediate); }
            const archived = f.rows('archived-run').map(row => row.innerHTML).join(' ');
            assert.match(archived, /14 tool calls/);
            assert.doesNotMatch(archived, /outcome unknown|error/);
            assert.match(f.meta('archived-run'), /14 tool calls/);
            assert.match(f.rows('started-run').map(row => row.innerHTML).join(' '), /1 tool call · outcome unknown/);
        }
        assert.ok(f.historyReads() >= 2, 'the real reconnect handler refetched history');
    } finally { f.close(); }
});

for (const chatId of [1, 1234]) test(`canonical owner wait settles without a Project-pointer dependency in room ${chatId}`, async () => {
    const f = fixture([toolCarrier({ observations: [{ key: 'one', tool: 'read_file', fact: 'settled', status: 'ok' }] },
        { chat_id: chatId })], { active_direct_turns: [] }, chatId);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const row = { activity_id: TASK, chat_id: chatId, kind: 'managed_task', phase: 'working',
            required_question_unavailable: true, owner_wait: { owner_wait_state: 'waiting', quiz_state: 'open' } };
        f.census([row], askedRoom(row), [asked(row)]);
        assert.equal(f.card().querySelector('[data-live-phase]').textContent, 'Waiting for your answer');
        assert.equal(f.status(), 'Waiting for your answer');
        for (const owner_wait of [{ owner_wait_state: 'waiting', quiz_state: 'answered' },
            { owner_wait_state: 'resumed', quiz_state: 'open' }, { wait_ended_at: TS, quiz_state: 'open' }]) {
            f.census([{ ...row, owner_wait }], room('working', { call: 'working' }));
            assert.equal(f.card().querySelector('[data-live-phase]').textContent, 'Working');
            assert.equal(f.status(), 'Working');
        }
        f.census([{ ...row, owner_wait: undefined }], room('unknown'), [unconfirmed(row)]);
        assert.equal(f.status(), 'Activity unconfirmed');
        f.census([{ ...row, owner_wait: { quiz_state: 'unknown' }, required_question_unavailable: false }], room('unknown'),
            [unconfirmed(row)]);
        assert.equal(f.status(), 'Activity unconfirmed', 'unreadable wait facts do not imply resumed work');
        const sleeping = { ...row, phase: 'budget_paused', pause_cause: 'sleep' };
        f.census([sleeping], room('waiting'), [work(sleeping, { activity: 'waiting',
            because: [{ code: 'sleeping', text: 'Sleeping until it is woken' }] })]);
        assert.equal(f.card().querySelector('[data-live-phase]').textContent, 'Waiting');
        assert.equal(f.card().querySelector('[data-live-phase-secondary]').textContent, 'Sleeping until it is woken');
        assert.equal(f.status(), 'Waiting', 'a cold sleep waits; its reason stays on the row');
        f.census([{ ...row, owner_wait: undefined, required_question_unavailable: false }], room('working', { call: 'working' }));
        assert.equal(f.status(), 'Working', 'no quiz evidence invents no wait');
    } finally { f.close(); }
});

test('ordinary unfinished speech cannot settle the evidence card', async () => {
    const f = fixture([
        { role: 'assistant', task_id: TASK, text: 'I have started reading', ts: TS, task_phase: 'unfinished' },
        toolCarrier({ observations: [{ key: 'one', tool: 'read_file', fact: 'started', status: 'unknown' }] },
            { task_phase: 'unfinished' }),
    ]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.equal(f.card().dataset.finished, '0');
        assert.equal(f.card().querySelector('[data-live-phase]').hidden, true);
        const queued = { activity_id: TASK, chat_id: 1, kind: 'managed_task', phase: 'queued' };
        f.census([queued], room('queued'), [work(queued, { activity: 'queued' })]);
        assert.equal(f.card().querySelector('[data-live-phase]').textContent, 'Queued');
        assert.equal(f.status(), 'Queued');
    } finally { f.close(); }
});

test('a work\'s Resume control exposes the card\'s Resume with its cause and keeps a refusal visible', async () => {
    const f = fixture([toolCarrier({ observations: [{ key: 'one', tool: 'read_file', fact: 'settled', status: 'ok' }] })]);
    try {
        document.body = new ElementStub('body', document);
        await f.instance.refreshHistory({ revision: 1 });
        const row = { activity_id: TASK, chat_id: 1, kind: 'direct_chat', phase: 'budget_paused', pause_cause: 'owner' };
        const by = { actor: 'owner', text: '', at: TS };
        const paused = (controls) => work(row, { activity: 'paused',
            because: [{ code: 'paused_by_owner', text: 'You paused it', since: TS, by }], controls });
        const said = () => [f.card().querySelector('[data-live-phase]').textContent,
            f.card().querySelector('[data-live-phase-secondary]').textContent];
        // The census alone (a paused phase) offers no Resume: only the work's own control does.
        f.census([row], room('paused'), [paused([{ action: 'stop', target: TASK }])]);
        assert.equal(f.card().querySelector('[data-resume-run]'), null, 'a paused phase without the work\'s Resume control');
        f.census([row], room('paused'), [paused([{ action: 'resume', target: TASK }, { action: 'stop', target: TASK }])]);
        const button = f.card().querySelector('[data-resume-run]');
        assert.ok(button);
        assert.equal(button.textContent, 'Resume');
        assert.deepEqual(said(), ['Paused', `You paused it · ${clock(TS)}`]);
        await button.listeners.get('click')[0]({ stopPropagation() {} });
        assert.equal(f.requests.filter(url => url.endsWith(`/tasks/${TASK}/resume`)).length, 1);
        assert.deepEqual(said(), ['Paused', `You paused it · ${clock(TS)}`], 'a refusal invents no Running state');
        for (const phase of ['budget_pausing', 'queued', 'working', 'unknown']) {
            f.census([{ ...row, phase }], room('working'), [work({ ...row, phase }, { controls: [{ action: 'stop', target: TASK }] })]);
            assert.equal(f.card().querySelector('[data-resume-run]'), null, phase);
            assert.ok(f.card().querySelector('[data-cancel-run]'), `${phase}: positive current root remains stoppable`);
        }
        f.census([]);
        assert.equal(f.card().querySelector('[data-cancel-run]'), null, 'complete census absence revokes the new authority');
        await button.listeners.get('click')[0]({ stopPropagation() {} });
        assert.equal(f.requests.filter(url => url.endsWith(`/tasks/${TASK}/resume`)).length, 1, 'detached stale button cannot resume');
    } finally { f.close(); }
});

test('required answer, unavailable wait, and parallel active work keep separate header truth', async () => {
    const f = fixture([toolCarrier({ observations: [{ key: 'one', tool: 'read_file', fact: 'settled', status: 'ok' }] })]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const row = { activity_id: TASK, chat_id: 1, kind: 'managed_task', phase: 'working',
            required_question: { owner_wait_state: 'waiting', quiz_state: 'open' } };
        f.census([row], askedRoom(row), [asked(row)]);
        assert.equal(f.card().querySelector('[data-live-phase]').textContent, 'Waiting for your answer');
        assert.equal(f.status(), 'Waiting for your answer');
        const another = { activity_id: 'another', chat_id: 1, kind: 'managed_task', phase: 'working' };
        f.census([row, another], room('working', { turn: [{ kind: 'question', task_id: TASK }] }), [asked(row), work(another)]);
        assert.equal(f.status(), 'Working', 'one waiting task cannot hide another task working');
        f.census([{ ...row, required_question: null, required_question_unavailable: true }], room('unknown'), [unconfirmed(row)]);
        assert.equal(f.card().querySelector('[data-live-phase]').textContent, 'Activity unconfirmed');
        assert.equal(f.status(), 'Activity unconfirmed');
    } finally { f.close(); }
});

const direct = (id = TASK) => [{ activity_id: id, chat_id: 1, kind: 'direct_chat', phase: 'thinking' }];
const managed = (id = TASK) => [{ activity_id: id, chat_id: 1, kind: 'managed_task', phase: 'working' }];
const final = { task_id: TASK, role: 'assistant', content: 'Here is the answer.', text: 'Here is the answer.',
    task_terminal_status: 'completed', outcome_axes: { execution: { status: 'ok' } },
    accounted_upper_bound_usd: 0.12, cost_final: true, cost_accounting_status: 'available' };
const wait = (patch = {}) => ({ role: 'system', system_type: 'task_model_wait', task_id: TASK,
    wait_id: 'wait-main', revision: 1, task_attempt: 1, role_name: 'main', model: 'openai::gpt-5.5',
    reason: 'quota', state: 'waiting', auto_continue: true, ...patch });

test('a wait with zero tools opens a block with the controls and leaves with the wait; a stale revision cannot resurrect it', async () => {
    const f = fixture();
    try {
        f.census(direct());
        f.emit('chat', wait({ role: 'system' }));
        const card = f.card();
        assert.ok(card, 'the open wait is the block');
        assert.ok(card.querySelector('.model-waits'), 'the wait controls live inside it');
        assert.equal(card.dataset.modelWaiting, '1');
        // A card never sets the header: the wait frame asks for a fresh state, and the server's room says it.
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.ok(f.requests.some((url) => url.startsWith('/api/state')), 'the model wait frame re-read the state');
        assert.equal(f.status(), 'Thinking', 'until the server says otherwise the room keeps its word');
        f.census(direct(), room('waiting'), direct().map((row) => work(row, { activity: 'waiting',
            because: [{ code: 'model_wait', text: 'Waiting for the model to become available' }] })));
        assert.equal(f.status(), 'Waiting');
        f.emit('chat', wait({ role: 'system', revision: 2, state: 'resolved', resolution: 'quota_restored' }));
        assert.equal(f.card(), null, 'no block remains once the wait resolved');
        f.emit('chat', wait({ role: 'system', revision: 1 }));
        assert.equal(f.card(), null, 'the resolved episode never reopens');
        f.emit('chat', final);
        f.log({ ...final, type: 'task_done', status: 'completed' });
        assert.equal(f.card(), null, 'a done zero-tool turn keeps no block');
    } finally { f.close(); }
});

for (const delivery of ['live', 'history']) {
    test(`a ${delivery} wait card replaces Main's preceding System editor without a second state application`, async () => {
        const frame = wait({ requires_owner_action: true, ts: TS });
        const f = fixture(delivery === 'history' ? [frame] : []);
        try {
            const attention = { ...direct()[0], task_id: TASK, attention_reason: 'model_access',
                model_waits: { 'wait-main': { ...frame, role: 'main' } } };
            f.instance.hydrateStateSnapshot({ supervisor_ready: true, active_chat_activities: [],
                main_attention: [attention], main_attention_complete: true });
            const copy = f.messages.children.find(node => node.dataset?.ownerAction === TASK);
            assert.ok(copy?.querySelector('[data-wait-id="wait-main"]'));
            assert.equal(f.card(), null);
            if (delivery === 'live') f.emit('chat', frame);
            else await f.instance.refreshHistory({ revision: 1 });
            assert.equal(copy.isConnected, false);
            const own = f.card()?.querySelector('[data-wait-id="wait-main"]');
            assert.ok(own?.isConnected && !own.hidden && !own.inert);
        } finally { f.close(); }
    });
}

test('a tool frame mints the task card before any census lists the turn: a tool row is content', () => {
    const f = fixture();
    try {
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1', args: { path: 'README.md' }, _is_direct_chat: true });
        assert.ok(f.card(), 'the first tool call mints the block');
        assert.ok(f.card().querySelector('[data-turn-into-project]'), 'conversion is offered in Main from the first content row');
        assert.equal(f.card().querySelector('[data-live-phase]').textContent, 'Working', 'the chip says the running state');
        assert.equal(f.card().querySelector('[data-live-title]').textContent, '', 'no title repeats the chip on a running task card (#1369)');
        f.log({ type: 'tool_call_finished', tool: 'read_file', tool_call_id: 'c1', args: { path: 'README.md' }, duration_sec: 0.3, _is_direct_chat: true });
        f.census(direct());
        assert.equal(f.card().querySelector('[data-live-title]').textContent, '', 'the census lane fact does not change chrome');
        assert.ok(f.card().querySelector('[data-turn-into-project]'));
    } finally { f.close(); }
});

test('a tool-only direct turn offers Stop from its stamped tool frame, without a narration row', () => {
    const f = fixture();
    try {
        f.log({ type: 'llm_round_started', model: 'm', round: 1, _is_direct_chat: true });
        assert.equal(f.card(), null, 'a round frame is not content and carries no marker');
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1', args: { path: 'README.md' }, _is_direct_chat: true, cancelable: true });
        assert.ok(f.card(), 'the tool row mints the block');
        assert.ok(f.card().querySelector('[data-cancel-run]'), 'the host marker on the work frame offers Stop');
        assert.ok(f.card().querySelector('[data-turn-into-project]'), 'a tool row is work: conversion is offered');
        f.census(direct(), undefined, []);
        assert.ok(f.card().querySelector('[data-cancel-run]'), 'without a work projection, the census vouches for the stamped turn');
        f.log({ ...final, type: 'task_done', status: 'completed', _is_direct_chat: true });
        assert.equal(f.card()?.querySelector('[data-cancel-run]') ?? null, null, 'no Stop on a finished turn');
    } finally { f.close(); }
});

test('a direct turn with two successful tools is the task card: ONE evidence row live and the same row after a reload', async () => {
    const f = fixture();
    try {
        f.census(direct());
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1', args: { path: 'README.md' } });
        f.log({ type: 'tool_call_finished', tool: 'read_file', tool_call_id: 'c1', args: { path: 'README.md' }, duration_sec: 0.3 });
        f.log({ type: 'tool_call_started', tool: 'web_search', tool_call_id: 'c2', args: { query: 'ouroboros' } });
        f.log({ type: 'tool_call_finished', tool: 'web_search', tool_call_id: 'c2', args: { query: 'ouroboros' }, duration_sec: 1.2 });
        assert.ok(f.card(), 'the first tool call mints the block live');
        assert.ok(f.card().querySelector('[data-turn-into-project]'), 'a working direct turn is offered conversion in Main');
        assert.equal(f.card().querySelector('[data-live-title]').textContent, '', 'a running card without a name or narration has no title (#1369)');
        assert.equal(f.rows().length, 1, 'four frames about two calls are the block\'s one evidence row');
        // The stub cannot repaint an in-place patch; the producer states the folded row.
        const c1 = { tool: 'read_file', tool_call_id: 'c1', args: { path: 'README.md' } };
        const c2 = { tool: 'web_search', tool_call_id: 'c2', args: { query: 'ouroboros' } };
        const started = frame('tool_call_started', TASK, c1);
        const finished = frame('tool_call_finished', TASK, { ...c1, duration_sec: 0.3 });
        assert.equal(started.dedupeKey, finished.dedupeKey);
        assert.deepEqual([started.phase, started.visible, finished.phase, finished.dedupeKey],
            ['calling', true, 'ok', `tools|${TASK}`]);
        const row = fold(started.toolCall, finished.toolCall,
            frame('tool_call_finished', TASK, { ...c2, duration_sec: 1.2 }).toolCall);
        assert.deepEqual([row.headline, row.phase, row.body, row.fullBody, row.receipt],
            ['2 tool calls', 'result', '', 'read_file · web_search', false],
            'the closed row counts; the tool names wait behind its Details');
        f.emit('chat', { ...final, tool_calls: 2 });
        assert.equal(f.card().dataset.finished, '1');
        assert.match(f.meta(), /2 tool calls/);
        assert.match(f.meta(), /\$0\.12/);
    } finally { f.close(); }
    const g = fixture([
        { role: 'user', text: 'read the readme', ts: TS, chat_id: 1 },
        { ...final, ts: '2026-09-15T12:00:05Z', chat_id: 1, _is_direct_chat: true },
        { ...final, role: 'system', system_type: 'task_summary', text: 'Read the readme.', rounds: 2,
            tool_calls: 2, tool_errors: 0, tool_call_counts: { read_file: 1, web_search: 1 },
            _is_direct_chat: true, ts: '2026-09-15T12:00:06Z', chat_id: 1 },
    ]);
    try {
        await g.instance.refreshHistory({ revision: 1 });
        assert.ok(g.card(), 'the same turn shows the block after a reload');
        assert.ok(g.card().querySelector('[data-turn-into-project]'), 'conversion survives a reload');
        assert.notEqual(g.card().querySelector('[data-live-title]').textContent, '', 'a finished task card carries a title');
        // The replay row is the same row: the host's totals reach the same builder.
        assert.equal(g.rows().length, 2);
        assert.ok(g.rows().some((n) => /2 tool calls/.test(n.innerHTML)));
        assert.match(g.meta(), /2 tool calls/);
    } finally { g.close(); }
});

const orderTime = seconds => `2026-10-25T07:12:${String(seconds).padStart(2, '0')}Z`;
const feedOrder = f => f.messages.children.filter(node => node.classList.contains('chat-live-card')
    || (node.classList.contains('chat-bubble') && !node.classList.contains('typing-bubble')))
    .map(node => [node === f.card() ? 'card' : node.classList.contains('user') ? 'owner' : 'answer', Number(node.dataset.ts)]);

for (const [name, followUp, narration] of [
    ['speechless with intervening owner', true, null],
    ['speechless without intervening owner', false, null],
    ['root with earlier narration', true, 7],
    ['root with later narration', true, 16],
]) {
    test(`the whole work card keeps its earliest evidence anchor: ${name} (#949)`, async () => {
        const user = seconds => ({ role: 'user', text: `Owner at ${seconds}`, content: `Owner at ${seconds}`,
            ts: orderTime(seconds), history_id: `chat:${seconds}`, history_position: { source: 'chat', offset: seconds } });
        const answer = { ...final, ts: orderTime(41), history_id: 'chat:41', history_position: { source: 'chat', offset: 41 } };
        const progress = { task_id: TASK, role: 'assistant', is_progress: true, narration: true, text: 'Reading the logs.',
            content: 'Reading the logs.', ts: orderTime(narration), history_id: 'progress:1',
            history_position: { source: 'progress', offset: 1 } };
        const evidence = { observations: [
            { key: `tool:${TASK}:host-c1`, tool: 'read_file', fact: 'started', ts: orderTime(9) },
            { key: `tool:${TASK}:host-c1`, tool: 'read_file', fact: 'settled', status: 'ok', ts: orderTime(10) },
        ] };
        const carrier = toolCarrier(evidence, { ts: answer.ts, task_terminal_status: 'completed',
            _is_direct_chat: narration === null });
        const history = [user(5), ...(narration === null ? [] : [{ ...progress, tool_evidence: evidence }]),
            ...(followUp ? [user(21)] : []), answer, ...(narration === null ? [carrier] : [])];
        const expected = [['owner', Date.parse(orderTime(5))], ['card', Date.parse(orderTime(Math.min(narration ?? 9, 9)))],
            ...(followUp ? [['owner', Date.parse(orderTime(21))]] : []), ['answer', Date.parse(answer.ts)]];
        const live = fixture();
        try {
            live.emit('chat', user(5));
            if (narration !== null && narration < 9) live.emit('chat', progress);
            live.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1', ts: orderTime(9) });
            live.log({ type: 'tool_call_finished', tool: 'read_file', tool_call_id: 'c1', ts: orderTime(10) });
            if (narration !== null && narration > 9) live.emit('chat', progress);
            if (followUp) live.emit('chat', user(21));
            live.emit('chat', answer);
            assert.deepEqual(feedOrder(live), expected, 'live chronological position');
        } finally { live.close(); }
        const replay = fixture(history);
        try {
            await replay.instance.refreshHistory({ revision: 1 });
            assert.deepEqual(feedOrder(replay), expected, 'saved history keeps the whole card before the follow-up');
            const card = replay.card();
            const physicalPositions = () => replay.messages.children.filter(node => node.dataset.historyId)
                .map(node => [node.dataset.historyId, node.dataset.historySource, node.dataset.historyOffset]);
            const positions = physicalPositions();
            history.reverse();
            history.push(...history.slice());
            await replay.instance.refreshHistory({ revision: 2 });
            assert.deepEqual(feedOrder(replay), expected, 'duplicate and reordered replay stays chronological');
            assert.equal(replay.card(), card, 'replay retains the mounted card');
            assert.deepEqual(physicalPositions(), positions, 'source rows retain their physical history positions');
        } finally { replay.close(); }
    });
}

test('timestamp-free current work keeps page-end placement when its history is outside the page (#949)', async () => {
    const carrier = toolCarrier({ observations: [
        { key: 'old-call', tool: 'read_file', fact: 'started', ts: '2026-10-25T07:01:00Z' },
    ] }, { ts: '', task_terminal_status: '' });
    const history = [
        { role: 'user', text: 'A later question.', ts: orderTime(5) },
        { role: 'assistant', text: 'A later answer.', ts: orderTime(41) }, carrier,
    ];
    const f = fixture(history);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.deepEqual(feedOrder(f).map(([kind]) => kind), ['owner', 'answer', 'card']);
        assert.equal(f.card().dataset.ts, undefined, 'no inferred history position for current work');
        const card = f.card();
        await f.instance.refreshHistory({ revision: 2 });
        assert.equal(f.card(), card);
        assert.deepEqual(feedOrder(f).map(([kind]) => kind), ['owner', 'answer', 'card']);
    } finally { f.close(); }
});

for (const delivery of ['history', 'live']) {
test(`late earlier tool evidence reanchors a finished card without replacing it: ${delivery} (#949)`, async () => {
    const carrier = toolCarrier({ observations: [
        { key: 'later', tool: 'read_file', fact: 'started', ts: orderTime(26) },
    ] }, { ts: orderTime(41), task_terminal_status: 'completed' });
    const history = [
        { role: 'user', text: 'Read the logs.', ts: orderTime(5) },
        { role: 'user', text: 'Read the older log too.', ts: orderTime(21) },
        { ...final, ts: orderTime(41) }, carrier,
    ];
    const f = fixture(history);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const card = f.card();
        assert.equal(Number(card.dataset.ts), Date.parse(orderTime(26)));
        assert.deepEqual(feedOrder(f).map(([kind]) => kind), ['owner', 'owner', 'card', 'answer']);
        if (delivery === 'history') {
            carrier.tool_evidence.observations.push({ key: 'earlier', tool: 'read_file', fact: 'started', ts: orderTime(9) });
            await f.instance.refreshHistory({ revision: 2 });
        } else {
            f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'earlier', ts: orderTime(9) });
        }
        assert.equal(f.card(), card);
        assert.equal(card.dataset.finished, '1');
        assert.equal(Number(card.dataset.ts), Date.parse(orderTime(9)));
        assert.deepEqual(feedOrder(f).map(([kind]) => kind), ['owner', 'card', 'owner', 'answer']);
        assert.equal(f.rows().length, 1, 'late evidence updates the single folded row');
        assert.match(f.meta(), /2 tool calls/);
    } finally { f.close(); }
});
}

test('a greeting with zero tools shows nothing live and nothing on reload', async () => {
    const f = fixture();
    try {
        f.census(direct());
        f.log({ type: 'task_started' });
        f.log({ type: 'llm_round_started', model: 'm', round: 1 });
        f.emit('chat', { ...final, content: 'Hi!', text: 'Hi!' });
        f.log({ ...final, type: 'task_done', status: 'completed', _is_direct_chat: true });
        f.log({ type: 'task_metrics_event', tool_calls: 0, tool_errors: 0, tool_call_counts: {} });
        assert.equal(f.card(), null);
        assert.equal(f.messages.children.filter((n) => n.classList.contains('chat-live-card')).length, 0);
    } finally { f.close(); }
    const g = fixture([
        { role: 'user', text: 'привет', ts: TS, chat_id: 1 },
        { ...final, content: 'Привет!', text: 'Привет!', ts: '2026-09-15T12:00:02Z', chat_id: 1, _is_direct_chat: true },
        { ...final, role: 'system', system_type: 'task_summary', text: 'Greeted.', rounds: 1, tool_calls: 0,
            tool_errors: 0, tool_call_counts: {}, _is_direct_chat: true, ts: '2026-09-15T12:00:03Z', chat_id: 1 },
    ]);
    try {
        await g.instance.refreshHistory({ revision: 1 });
        assert.equal(g.card(), null);
        assert.ok(g.messages.children.some((n) => /Привет!/.test(n.innerHTML)), 'the reply is a plain bubble');
    } finally { g.close(); }
});

test('a managed Swarm root keeps the task card with Turn into project; an origin-bound root gets no button', () => {
    const f = fixture();
    try {
        f.census(managed());
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Planning the swarm.' });
        assert.ok(f.card());
        assert.ok(f.card().querySelector('[data-turn-into-project]'));
        assert.equal(f.status(), 'Working');
        globalThis.window.__ouroTaskBindings = { 'bound-root': { project_id: 'p1', chat_id: 7 } };
        f.census([...managed(), ...managed('bound-root')]);
        f.emit('chat', { task_id: 'bound-root', role: 'assistant', is_progress: true, content: 'Bound work.' });
        assert.ok(f.card('bound-root'));
        assert.equal(f.card('bound-root').querySelector('[data-turn-into-project]'), null);
    } finally { delete globalThis.window.__ouroTaskBindings; f.close(); }
});

test('lineage reclassifies a root-shaped shell: a child offers no conversion, whichever frame arrives first', () => {
    // A child's own frame can outrun the frame that names its parent (a
    // reconnecting socket, a partial window): the shell is minted root-shaped,
    // with the conversion control. A child is never a convertible unit — it
    // inherits its root's Project by lineage.
    const lineage = { delegation_role: 'subagent', parent_task_id: TASK, root_task_id: TASK, subagent_role: 'researcher' };
    const work = { task_id: 'kid-1', role: 'assistant', is_progress: true, content: 'Reading the registry.' };
    const scheduled = { ...lineage, task_id: TASK, role: 'assistant', is_progress: true, content: 'scheduled',
        subagent_event: 'scheduled', subagent_task_id: 'kid-1' };
    // Lineage on a frame that renders nothing: no row, no lifecycle event.
    const silent = { ...lineage, task_id: 'kid-1', role: 'assistant', is_progress: true, content: '' };
    const ownRow = (card) => card.children.find((node) => node.classList.contains('chat-live-actions'));
    // `rootFirst: false` — the child's frame is the first the client sees of the
    // whole tree: the root has no actions row of its own yet.
    for (const rootFirst of [true, false]) for (const order of [[work, scheduled], [scheduled, work], [work, silent]]) {
        const f = fixture();
        try {
            f.census(managed());
            if (rootFirst) f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Planning the swarm.' });
            for (const row of order) f.emit('chat', row);
            const kid = f.card('kid-1');
            assert.ok(kid, 'the reclassified child stays in the transcript');
            assert.equal(kid.dataset.subagent, '1');
            assert.equal(kid.dataset.parentTaskId, TASK);
            // Booleans, not nodes: a failed node comparison prints the whole stub graph.
            assert.equal(Boolean(kid.querySelector('[data-turn-into-project]')), false, 'a child offers no conversion');
            // The root's conversion sits on the root's OWN row, never on a row its child left behind.
            assert.ok(ownRow(f.card())?.querySelector('[data-turn-into-project]'), 'the root keeps its conversion');
        } finally { f.close(); }
    }
});

test('a child frame that outruns the first history load leaves no root control inside the child card', async () => {
    // Main opened mid-swarm: the child's tool frame lands before the history
    // that holds the root's own row and the lineage.
    const f = fixture([
        { role: 'assistant', is_progress: true, text: 'Planning the swarm.', content: 'Planning the swarm.', task_id: TASK, ts: TS, chat_id: 1,
            cancelable: true },
        { role: 'assistant', is_progress: true, text: 'scheduled', content: 'scheduled', task_id: TASK, ts: '2026-09-15T12:00:01Z',
            chat_id: 1, subagent_event: 'scheduled', subagent_task_id: 'kid-1', parent_task_id: TASK,
            root_task_id: TASK, delegation_role: 'subagent', subagent_role: 'researcher' },
    ]);
    try {
        f.census(managed());
        f.log({ type: 'tool_call_started', task_id: 'kid-1', tool: 'read_file', tool_call_id: 'k1' });
        await f.instance.refreshHistory({ revision: 1 });
        const kid = f.card('kid-1');
        assert.equal(kid.dataset.parentTaskId, TASK);
        for (const control of ['[data-turn-into-project]', '[data-cancel-run]']) {
            assert.equal(Boolean(kid.querySelector(control)), false, `no ${control} inside the child card`);
        }
        const own = f.card().children.find((node) => node.classList.contains('chat-live-actions'));
        assert.ok(own?.querySelector('[data-turn-into-project]'), 'the root holds its conversion on its own row');
    } finally { f.close(); }
});

for (const replay of [false, true]) {
    test(`optional child roles keep neutral titles, separate models and twin ids (${replay ? 'replay' : 'live'})`, async () => {
        const children = [
            ['omitted-child', {}, 'Subagent'],
            ['null-child', { subagent_role: null }, 'Subagent'],
            ['empty-child', { subagent_role: '' }, 'Subagent'],
            ['spaces-child', { subagent_role: ' \t ' }, 'Subagent'],
            ['named-child', { subagent_role: 'interface reviewer' }, 'interface reviewer'],
            ['historic-child', { subagent_role: 'researcher' }, 'researcher'],
        ];
        const frames = children.map(([id, role]) => ({
            role: 'system', system_type: 'subagent_started', is_progress: true,
            text: `Subagent ${id} running.`, content: `Subagent ${id} running.`,
            chat_id: 1, ts: TS, task_id: id, subagent_task_id: id,
            subagent_event: 'running', parent_task_id: TASK, root_task_id: TASK,
            delegation_role: 'subagent', model: 'openai/gpt-5.6-sol', ...role,
        }));
        const f = fixture(replay ? frames : []);
        try {
            if (replay) await f.instance.refreshHistory({ revision: 1 });
            else for (const frame of frames) f.emit('chat', frame);
            for (const [id, , role] of children) {
                const card = f.card(id);
                assert.ok(card, `child ${id} is rendered`);
                const title = role === 'Subagent' ? `${role} (${id.slice(0, 8)})` : role;
                assert.equal(card.querySelector('[data-live-title]').textContent, title);
                assert.match(f.meta(id), /gpt-5\.6-sol/, 'the compact line names the model');
                assert.match(f.facts(id), /<dt>Agent model<\/dt><dd>gpt-5\.6-sol<\/dd>/);
                assert.equal(card.dataset.parentTaskId, TASK);
            }
        } finally { f.close(); }
    });
}

test('a wake-up is an ordinary direct block: an empty frame mints nothing, a tool call mints the block', () => {
    const f = fixture();
    try {
        // No always-shown kind survives: origin does not buy a card.
        f.emit('chat', { task_id: 'wake-1', role: 'assistant', is_progress: true,
            content: '', initiator: 'consciousness' });
        assert.equal(f.card('wake-1'), null, 'an empty wake frame mints nothing');
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: '' });
        assert.equal(f.card(), null);
        f.log({ type: 'tool_call_started', task_id: 'wake-1', tool: 'read_file', tool_call_id: 'w1',
            initiator: 'consciousness' });
        assert.ok(f.card('wake-1'), 'a tool-only wake shows the same block any direct turn shows');
    } finally { f.close(); }
});

test('the header keeps the census verdict beside a block: Thinking… for a direct block, Working… for a managed card', () => {
    const f = fixture();
    try {
        f.census(direct());
        assert.equal(f.status(), 'Thinking');
        assert.equal(f.typingHidden(), false, 'a zero-tool turn shows the thinking indicator only');
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1' });
        assert.ok(f.card());
        assert.equal(f.status(), 'Thinking', 'a direct block is not a managed live card');
        assert.equal(f.typingHidden(), true, 'the block hosts its own running indicator');
        f.emit('chat', { ...final, tool_calls: 1 });
        f.census([]);
        assert.equal(f.status(), 'Online');
        f.census(managed('root-m'));
        f.emit('chat', { task_id: 'root-m', role: 'assistant', is_progress: true, content: 'Working on it.' });
        assert.equal(f.status(), 'Working');
        assert.equal(f.typingHidden(), true);
    } finally { f.close(); }
});

test('a recovered tool error on replay keeps a block that names the error', async () => {
    // The block's row names the error either way; the compact line repeats it only under a chip that warns (audit
    // 05.11, S2): a green Done already says the work recovered (DESIGN principle 7).
    for (const warned of [false, true]) {
        const outcome = warned ? { outcome_axes: { execution: { status: 'degraded' } } } : {};
        const f = fixture([
            { role: 'user', text: 'steer it', ts: TS, chat_id: 1 },
            { ...final, ...outcome, ts: '2026-09-15T12:00:05Z', chat_id: 1 },
            { ...final, ...outcome, role: 'system', system_type: 'task_summary', text: 'One step failed and was retried.',
                rounds: 3, tool_calls: 2, tool_errors: 1, tool_call_counts: { steer_task: 2 },
                ts: '2026-09-15T12:00:06Z', chat_id: 1 },
        ]);
        try {
            await f.instance.refreshHistory({ revision: 1 });
            assert.ok(f.card());
            assert.match(f.rows()[0].innerHTML, /2 tool calls · 1 error/);
            assert.ok(f.rows()[0].classList.contains('warn'));
            assert.equal(/1 error/.test(f.meta()), warned, `warned=${warned}`);
        } finally { f.close(); }
    }
});

// The old client forced a card whenever a terminal summary looked warn, error
// or cancelled (a sticky flag written from two places, live and on replay).
// The predicate needs no such writer: a terminal outcome other than Done is
// itself a reason to exist, so the honest chip survives every source.
test('a zero-tool turn that was cut off keeps its block live and after a reload', async () => {
    const failed = { ...final, task_terminal_status: 'failed',
        outcome_axes: { lifecycle: { status: 'failed' }, execution: { status: 'failed' } } };
    const phaseOf = (card) => card?.querySelector('[data-live-phase]')?.dataset?.phase;
    const f = fixture();
    try {
        f.census(direct());
        f.emit('chat', failed);
        f.log({ ...failed, type: 'task_done', status: 'failed' });
        assert.ok(f.card(), 'a terminal outcome other than Done is its own reason to exist');
        assert.equal(phaseOf(f.card()), 'cancelled');
        assert.equal(f.card().querySelector('[data-live-title]').textContent, '', 'a failed greeting keeps no title placeholder');
        assert.equal(f.card().querySelector('[data-turn-into-project]'), null, 'and offers no conversion: it did no work');
        assert.equal(f.rows().length, 1, 'only the terminal note, which the predicate never counts as content');
        assert.match(f.rows()[0].innerHTML, />Stopped</);
    } finally { f.close(); }
    const g = fixture([
        { role: 'user', text: 'run it', ts: TS, chat_id: 1 },
        { ...failed, ts: '2026-09-15T12:00:05Z', chat_id: 1 },
        { ...failed, role: 'system', system_type: 'task_summary', text: 'It failed.', rounds: 1,
            tool_calls: 0, tool_errors: 0, tool_call_counts: {}, ts: '2026-09-15T12:00:06Z', chat_id: 1 },
    ]);
    try {
        await g.instance.refreshHistory({ revision: 1 });
        assert.ok(g.card(), 'presence is the same on reload, with no replay-only force branch');
        assert.equal(phaseOf(g.card()), 'cancelled');
        assert.equal(g.card().querySelector('[data-turn-into-project]'), null);
    } finally { g.close(); }
});

test('an acceptance review row keeps a block for a zero-tool turn', () => {
    const f = fixture();
    try {
        f.census(direct());
        f.emit('chat', { ...final, review_projection: { panels: [
            { surface: 'task_acceptance', panel_id: 'p1', aggregate_signal: 'PASS', reason: 'Answer matches the ask.' },
        ] } });
        assert.ok(f.card(), 'the review is content the block stands on');
        assert.ok(f.card().querySelector('[data-turn-into-project]'), 'a review group is work: conversion is offered');
        assert.equal(f.card().dataset.finished, '1');
        assert.match(f.card().querySelector('[data-live-review-summary]')?.textContent || '', /Reviews 1/);
    } finally { f.close(); }
});

// Owner decision 11.09 (2A): a turn that only addressed work draws no block —
// the annotation on the owner's message is the receipt. The host stamps the
// call (`routing_action`) and counts it (`routing_tool_calls`); no client list.
const ownerRow = { role: 'user', content: 'Turn this into a project', text: 'Turn this into a project',
    client_message_id: 'owner-1', ts: TS, chat_id: 1 };
const receipt = { annotation_type: 'routing_ack', client_message_id: 'owner-1', action: 'promote_chat_to_task',
    status: 'scheduled', target: 'managed-root', target_title: 'Requested work' };
const promote = (row = {}) => ({ tool: 'promote_chat_to_task', routing_action: 'promote_chat_to_task', tool_call_id: 'p1', invocation_id: 'p1', ...row });

test('an addressing-only turn keeps no block live or on reload; the owner message carries the receipt', async () => {
    const f = fixture();
    try {
        f.census(direct());
        f.emit('chat', ownerRow);
        f.log({ type: 'tool_call_started', ...promote({ args: { objective: 'the project' } }) });
        f.emit('message_annotation', receipt);
        f.log({ type: 'tool_call_finished', ...promote({ duration_sec: 0.4 }) });
        f.emit('chat', { ...final, tool_calls: 1 });
        f.log({ ...final, type: 'task_done', status: 'completed', _is_direct_chat: true });
        f.log({ type: 'task_metrics_event', tool_calls: 1, tool_errors: 0, routing_tool_calls: 1, tool_call_counts: { promote_chat_to_task: 1 } });
        assert.equal(f.card(), null);
        assert.equal(f.messages.children.filter((n) => n.classList.contains('chat-live-card')).length, 0);
        const owner = f.messages.children.find((n) => n.dataset.clientMessageId === 'owner-1');
        assert.match(owner?.querySelector('.msg-routing-annotation')?.textContent || '', /Started task/);
    } finally { f.close(); }
    const g = fixture([
        { ...ownerRow, chat_annotation: receipt },
        { ...final, tool_calls: 1, ts: '2026-09-15T12:00:05Z', chat_id: 1, _is_direct_chat: true },
        { ...final, role: 'system', system_type: 'task_summary', text: 'Started the project task.', rounds: 2,
            tool_calls: 1, tool_errors: 0, routing_tool_calls: 1, tool_call_counts: { promote_chat_to_task: 1 },
            addressing_only: 'promote_chat_to_task', _is_direct_chat: true, ts: '2026-09-15T12:00:06Z', chat_id: 1 },
    ]);
    try {
        await g.instance.refreshHistory({ revision: 1 });
        assert.equal(g.card(), null, 'the replay summary of receipt-only calls is a receipt row');
        const owner = g.messages.children.find((n) => n.dataset.clientMessageId === 'owner-1');
        assert.match(owner?.querySelector('.msg-routing-annotation')?.textContent || '', /Started task/);
        assert.ok(g.messages.children.some((n) => /Here is the answer/.test(n.innerHTML)), 'the reply is a plain bubble');
    } finally { g.close(); }
});

test('addressing beside real work keeps the block: the addressing call joins the same row live and on reload', async () => {
    const f = fixture();
    try {
        f.census(direct());
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1', args: { path: 'README.md' } });
        f.log({ type: 'tool_call_started', ...promote() });
        assert.ok(f.card());
        assert.equal(f.rows().length, 1, 'both calls are counted by the block\'s one row');
        const row = fold(frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'c1' }).toolCall,
            frame('tool_call_started', TASK, promote()).toolCall);
        assert.deepEqual([row.headline, row.fullBody, row.receipt],
            ['2 tool calls', 'read_file · promote_chat_to_task', false],
            'the addressing call is counted and named, and real work keeps the row content');
    } finally { f.close(); }
    const g = fixture([
        { role: 'user', text: 'read it and start the work', ts: TS, chat_id: 1 },
        { ...final, ts: '2026-09-15T12:00:05Z', chat_id: 1, _is_direct_chat: true },
        { ...final, role: 'system', system_type: 'task_summary', text: 'Read and started.', rounds: 2,
            tool_calls: 2, tool_errors: 0, routing_tool_calls: 1, tool_call_counts: { read_file: 1, promote_chat_to_task: 1 },
            addressing_only: 'promote_chat_to_task', _is_direct_chat: true, ts: '2026-09-15T12:00:06Z', chat_id: 1 },
    ]);
    try {
        await g.instance.refreshHistory({ revision: 1 });
        assert.ok(g.card());
        assert.ok(g.rows().some((n) => /2 tool calls/.test(n.innerHTML)));
    } finally { g.close(); }
});

// The host states the turn's totals more than once (the metrics event, the
// terminal, a replayed summary) and each fact carries its own subset. They
// merge field-wise: a later fact that states a total says nothing about the
// routing or error count, so it can neither erase one nor reclassify the row.
test('a later partial host fact keeps the routing count, the error count and the tool names of a complete one', () => {
    const addressing = {};
    noteToolCall(addressing, { key: 'p1', status: 'ok', receipt: true, tool: 'promote_chat_to_task' });
    noteToolHostMetrics(addressing, { calls: 1, errors: 0, routing: 1, counts: { promote_chat_to_task: 1 } });
    const later = noteToolHostMetrics(addressing, { calls: 1, errors: null, routing: null, counts: undefined });
    assert.deepEqual([later.headline, later.fullBody, later.receipt],
        ['1 tool call', 'promote_chat_to_task', true],
        'the addressing-only turn keeps its receipt: the second fact states a total, not the absence of routing');
    // Cold replay: no live frame ever reached this record, so the host's own
    // memory is the only source the row can read.
    const cold = {};
    noteToolHostMetrics(cold, { calls: 4, errors: 1, routing: 0, counts: { read_file: 3, web_search: 1 } });
    const after = noteToolHostMetrics(cold, { calls: 5, errors: null, routing: null, counts: {} });
    assert.deepEqual([after.headline, after.phase, after.fullBody, after.receipt],
        ['5 tool calls · 1 error', 'warn', 'Invocation evidence is incomplete. read_file ×3 · web_search', false],
        'the new total lands; the known error count stays and an empty counts map never empties Expand');
});

test('a terminal that states the total alone keeps an addressing-only turn blockless when no call frame was seen', () => {
    const f = fixture();
    try {
        f.census(direct());
        f.emit('chat', ownerRow);
        f.emit('message_annotation', receipt);
        f.log({ type: 'task_metrics_event', tool_calls: 1, tool_errors: 0, routing_tool_calls: 1,
            tool_call_counts: { promote_chat_to_task: 1 } });
        assert.ok(!f.card(), 'the complete snapshot says the turn\'s one call addressed work');
        f.log({ ...final, type: 'task_done', status: 'completed', tool_calls: 1, _is_direct_chat: true });
        assert.ok(!f.card(), 'the terminal states a total; the routing fact it omits is still known');
        const owner = f.messages.children.find((n) => n.dataset.clientMessageId === 'owner-1');
        assert.match(owner?.querySelector('.msg-routing-annotation')?.textContent || '', /Started task/);
    } finally { f.close(); }
});

// V1: Stop stays reachable while a turn runs. A replayed progress row with the
// host-attested marker is "Activity unconfirmed" until a live source vouches
// for the root. A current work projection restores Stop through its explicit
// grant, on the managed card and on the direct block alike.
test('Stop stays reachable on a census-vouched root, managed card and direct block alike', async () => {
    const progress = { task_id: 'live-root', role: 'assistant', is_progress: true, text: 'Working on the big thing',
        content: 'Working on the big thing', cancelable: true, ts: TS, chat_id: 1 };
    for (const kind of ['managed_task', 'direct_chat']) {
        const f = fixture([progress]);
        try {
            await f.instance.refreshHistory({ revision: 1 });
            assert.ok(f.card('live-root'), 'the narration is content');
            assert.equal(f.card('live-root').querySelector('[data-cancel-run]'), null, 'unconfirmed until a live source answers');
            assert.match(f.meta('live-root'), /Activity unconfirmed/);
            const active = { activity_id: 'live-root', chat_id: 1, kind, phase: kind === 'managed_task' ? 'working' : 'thinking' };
            f.census([active], undefined, [work(active, { controls: [{ action: 'stop', target: 'live-root', scope: 'cascade' }] })]);
            const stop = f.card('live-root').querySelector('[data-cancel-run]');
            assert.ok(stop, `the census restores Stop on a ${kind} root`);
            assert.equal(stop.textContent, 'Stop…');
            assert.ok(f.card('live-root').querySelector('[data-turn-into-project]'), `narration is work on a ${kind} root`);
            assert.doesNotMatch(f.meta('live-root'), /unconfirmed|unavailable/);
            if (kind === 'managed_task') {
                const expired = { ...active, phase: 'budget_paused', deadline_expired: true, cancelable: false };
                f.census([expired], room('paused'), [work(expired, {
                    activity: 'paused', episode: { task_id: 'live-root', live: false },
                    because: [{ code: 'deadline_expired', text: 'Deadline expired' }],
                    controls: [{ action: 'close', target: 'live-root', scope: 'cascade', close_expired: 'a'.repeat(64) }],
                })]);
                assert.ok(f.card('live-root').querySelector('[data-close-expired-run]'));
                assert.equal(f.card('live-root').querySelector('[data-cancel-run]'), null, 'the earlier marker cannot override a current Close-only offer');
            }
        } finally { f.close(); }
    }
});

// Owner decision 16.09 (Q1=A): chrome follows content, not the lane. A block
// that exists only for open attention is compact; its first content row makes
// it the task card. The header pill keeps reading the lane fact (Thinking…).
test('a wait-only block carries no title and no conversion until its first row of work', () => {
    const f = fixture();
    try {
        f.census(direct());
        f.emit('chat', wait({ role: 'system' }));
        const card = f.card();
        assert.equal(card.querySelector('[data-live-title]').textContent, '', 'no placeholder title without work');
        assert.equal(card.querySelector('[data-turn-into-project]'), null, 'nothing to convert yet');
        f.emit('chat', wait({ role: 'system', revision: 2, state: 'resolved', resolution: 'quota_restored' }));
        assert.equal(f.card(), null, 'the block leaves with its attention');
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1', args: { path: 'README.md' } });
        assert.equal(f.card().querySelector('[data-live-title]').textContent, '', 'work arrived, but the chip already says Working (#1369)');
        assert.ok(f.card().querySelector('[data-turn-into-project]'));
        assert.equal(f.status(), 'Thinking', 'the header keeps the census verdict for a direct turn');
    } finally { f.close(); }
});

test('a managed root waiting for access before its first row shows its admission name and no conversion until work arrives', () => {
    const f = fixture();
    try {
        f.census(managed());
        f.emit('task_named', { task_id: TASK, suggested_name: 'Ship release' });
        f.emit('chat', wait({ role: 'system' }));
        const card = f.card();
        assert.equal(card.querySelector('[data-live-title]').textContent, 'Ship release', 'the admission name is still the title');
        assert.equal(card.querySelector('[data-turn-into-project]'), null);
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Working on it.' });
        assert.ok(card.querySelector('[data-turn-into-project]'));
        assert.equal(card.querySelector('[data-live-title]').textContent, 'Ship release');
    } finally { f.close(); }
});

test('a coined name titles a direct task card live and stays after its final', () => {
    const f = fixture();
    try {
        f.census(direct());
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1', args: { path: 'README.md' } });
        assert.equal(f.card().querySelector('[data-live-title]').textContent, '');
        f.emit('task_named', { task_id: TASK, suggested_name: 'Проверка карточки' });
        assert.equal(f.card().querySelector('[data-live-title]').textContent, 'Проверка карточки');
        f.emit('chat', { ...final, tool_calls: 1 });
        assert.equal(f.card().dataset.finished, '1');
        assert.equal(f.card().querySelector('[data-live-title]').textContent, 'Проверка карточки');
        assert.equal(f.card().querySelector('[data-live-phase]').textContent, 'Done', 'the Done chip is the card\'s own');
        assert.ok(f.card().querySelector('[data-turn-into-project]'));
    } finally { f.close(); }
});

// Promote-refusal placement (Q1=A): a refused addressing call inside a live
// turn is a FAILED call — an error row, content the block stands on — while
// the owner message carries the host's sentence (`cause`) as its receipt.
// Live and on reload the block holds exactly one error row.
test('a refused promote keeps a block with exactly one error row live and on reload; the owner message carries the cause', async () => {
    const cause = 'Not started: the working folder can\'t be used';
    const refused = { annotation_type: 'routing_ack', client_message_id: 'owner-1', action: 'promote_chat_to_task',
        status: 'needs_manual_target', target: 'never-started', target_label: 'Requested work', cause };
    const f = fixture();
    try {
        f.census(direct());
        f.emit('chat', ownerRow);
        f.log({ type: 'tool_call_started', ...promote({ args: { objective: 'the project' } }) });
        assert.equal(f.card(), null, 'still a receipt while the call runs');
        f.emit('message_annotation', refused);
        f.log({ type: 'tool_call_finished', ...promote({ is_error: true, error: 'workspace_unusable', duration_sec: 0.4 }) });
        assert.ok(f.card(), 'the failed call is content');
        assert.equal(f.rows().length, 2, 'the failure keeps its own row beside the folded count');
        assert.match(f.rows()[1].innerHTML, /promote_chat_to_task/);
        // The stub cannot repaint an in-place patch; the producer states the failed row.
        const started = summarizeChatLiveEvent({ type: 'tool_call_started', task_id: TASK, ...promote({ args: { objective: 'the project' } }) });
        const failure = summarizeChatLiveEvent({ type: 'tool_call_finished', task_id: TASK, ...promote({ is_error: true, error: 'workspace_unusable', duration_sec: 0.4 }) });
        assert.deepEqual([started.dedupeKey, failure.dedupeKey], [`tools|${TASK}`, `tool:${TASK}:p1`],
            'the start feeds the folded row; the failure keeps the call\'s own row');
        assert.equal(failure.toolCall.key, started.toolCall.key, 'both frames report the same invocation');
        assert.deepEqual([started.receipt, failure.phase, failure.visible, Boolean(failure.receipt)], [true, 'error', true, false]);
        const row = fold(started.toolCall, failure.toolCall);
        assert.deepEqual([row.headline, row.phase, row.receipt], ['1 tool call · 1 error', 'warn', false],
            'a failed call counts once in the total and once as the error it explains');
        const owner = f.messages.children.find((n) => n.dataset.clientMessageId === 'owner-1');
        assert.equal(owner?.querySelector('.msg-routing-annotation')?.textContent, cause);
        f.emit('chat', { ...final, tool_calls: 1, tool_errors: 1 });
        f.log({ ...final, type: 'task_done', status: 'completed', tool_calls: 1, tool_errors: 1, _is_direct_chat: true });
        f.log({ type: 'task_metrics_event', tool_calls: 1, tool_errors: 1, routing_tool_calls: 1, tool_call_counts: { promote_chat_to_task: 1 } });
        assert.ok(f.card());
        assert.equal(f.rows().length, 3, 'the folded count, the call\'s own error row and the terminal note');
        assert.equal(f.rows().filter((n) => /promote_chat_to_task/.test(n.innerHTML)).length, 1,
            'the failure is explained once; the fold only counts it');
        assert.doesNotMatch(f.meta(), /1 error/, 'a Done chip: the rows name the error, the compact line does not');
    } finally { f.close(); }
    const g = fixture([
        { ...ownerRow, chat_annotation: refused },
        { ...final, tool_calls: 1, ts: '2026-09-15T12:00:05Z', chat_id: 1, _is_direct_chat: true },
        { ...final, role: 'system', system_type: 'task_summary', text: 'The working folder could not be used.', rounds: 2,
            tool_calls: 1, tool_errors: 1, routing_tool_calls: 1, tool_call_counts: { promote_chat_to_task: 1 },
            addressing_only: 'promote_chat_to_task', _is_direct_chat: true, ts: '2026-09-15T12:00:06Z', chat_id: 1 },
    ]);
    try {
        await g.instance.refreshHistory({ revision: 1 });
        assert.ok(g.card(), 'a counted error is content, so the replay summary is not a receipt');
        const errorRows = g.rows().filter((n) => /1 tool call · 1 error/.test(n.innerHTML));
        assert.equal(errorRows.length, 1);
        assert.ok(errorRows[0].classList.contains('warn'));
        assert.doesNotMatch(g.meta(), /1 error/, 'a Done chip: the rows name the error, the compact line does not');
        const owner = g.messages.children.find((n) => n.dataset.clientMessageId === 'owner-1');
        assert.equal(owner?.querySelector('.msg-routing-annotation')?.textContent, cause);
    } finally { g.close(); }
});

// The fold is a per-invocation state map, not a pair of counters: the transport
// may deliver a call's frames twice, out of order, or interleaved with another
// call's, and the row must still read the turn correctly.
test('the fold counts one invocation once, whatever order and however many frames report it', () => {
    const observe = (key, status, tool) => ({ key, status, receipt: false, tool });
    const row = fold(observe('c1', 'ok', 'read_file'), observe('c1', 'calling', 'read_file'),
        observe('c1', 'ok', 'read_file'));
    assert.deepEqual([row.headline, row.phase, row.fullBody, row.calls],
        ['1 tool call', 'result', 'read_file', 1], 'a late start cannot reopen a finished call');
});

test('concurrent calls keep the row calling until the last one lands', () => {
    const record = {};
    const phase = () => toolEvidenceView(record.toolFold).phase;
    noteToolCall(record, { key: 'a', status: 'calling', receipt: false, tool: 'read_file' });
    noteToolCall(record, { key: 'b', status: 'calling', receipt: false, tool: 'web_search' });
    noteToolCall(record, { key: 'b', status: 'ok', receipt: false, tool: 'web_search' });
    assert.deepEqual([toolEvidenceView(record.toolFold).headline, phase()], ['2 tool calls', 'calling']);
    noteToolCall(record, { key: 'a', status: 'ok', receipt: false, tool: 'read_file' });
    assert.equal(phase(), 'result', 'the row rests only when nothing is in flight');
});

test('a timeout and a failure for one call are one error', () => {
    const observe = (status) => ({ key: 'a', status, receipt: false, tool: 'bash' });
    const row = fold(observe('calling'), observe('error'), observe('error'), observe('ok'));
    assert.deepEqual([row.headline, row.phase, row.errors], ['1 tool call · 1 error', 'warn', 1],
        'an error is counted once and no later frame can take it back');
});

test('a known minimum names its reason in the row\'s details; a whole read of the journal makes it exact', () => {
    const record = { toolsRetried: true };
    noteToolCall(record, { key: 'a', status: 'ok', receipt: false, tool: 'read_file' });
    let view = noteToolHostMetrics(record, { calls: 1, errors: 0 });
    assert.deepEqual([view.headline, view.atLeast, view.fullBody],
        ['≥1 tool call', true, 'Earlier attempts count only the calls seen here. read_file']);
    view = noteToolHostMetrics(record, { evidence: { observations: [], legacy: { calls: 0 }, coverage: {
        source: 'logs/tools.jsonl', live_size: 10, live_window: 10, archives: 0, archives_available: 0, shown: 2, matched: 2 } } });
    assert.deepEqual([view.headline, view.atLeast, view.fullBody], ['1 tool call', false, 'read_file']);
    const unread = {};  // one attempt, no host total, a read that stopped at a bound: the calls read are a minimum too
    view = noteToolHostMetrics(unread, { evidence: { observations: [{ key: 'b', tool: 'read_file', fact: 'settled', status: 'ok' }],
        coverage: { source: 'logs/tools.jsonl', live_size: 900, live_window: 300, archives: 0, archives_available: 0, shown: 1, matched: 1 } } });
    assert.deepEqual([view.headline, view.atLeast], ['≥1 tool call', true]);
    assert.match(view.fullBody, /^Only recent tool history was read\./);
});

test('overlapping reads keep each legacy fact at its largest window, never their sum', () => {
    const record = {};
    const read = (legacy, coverage = {}) => noteToolHostMetrics(record, { evidence: { observations: [], legacy, coverage: {
        source: 'logs/tools.jsonl', live_size: 10, live_window: 10, archives: 0, archives_available: 0, shown: 0, matched: 0, ...coverage } } });
    assert.equal(read({ calls: 3, errors: 1, wait_ended: true, unknown: false }).headline, '3 tool calls · 1 error · wait ended');
    const later = read({ calls: 2, errors: 0, wait_ended: false, unknown: true }, { live_size: 40 });  // an older legacy row fell out
    assert.deepEqual(record.toolFold.legacy, { calls: 3, errors: 1, wait_ended: true, unknown: true });
    assert.equal(later.headline, '≥3 tool calls · 1 error · wait ended · outcome unknown');
    read({ calls: 3, errors: 1, wait_ended: true, unknown: false });
    assert.equal(record.toolFold.legacy.calls, 3, 'the same rows read again are not counted again');
});

test('a counted call no list names is said beside the named ones, never dropped from the breakdown', () => {
    const record = {};
    noteToolCall(record, { key: 'a', status: 'ok', receipt: false, tool: 'read_file' });
    const view = noteToolHostMetrics(record, { calls: 4, evidence: { observations: [], legacy: { calls: 3, errors: 0, wait_ended: false,
        unknown: false }, coverage: { source: 'logs/tools.jsonl', live_size: 10, live_window: 10, archives: 0, archives_available: 0, shown: 4, matched: 4 } } });
    assert.deepEqual([view.headline, view.fullBody], ['4 tool calls', 'read_file · 3 more calls'], 'three legacy rows carry no tool name');
});

test('a later breakdown naming fewer calls keeps the richer one, and one naming as many corrects a name', () => {
    const record = {};
    assert.equal(noteToolHostMetrics(record, { calls: 3, counts: { read_file: 2, web_search: 1 } }).fullBody, 'read_file ×2 · web_search');
    assert.equal(noteToolHostMetrics(record, { calls: 3, counts: { read_file: 1 } }).fullBody, 'read_file ×2 · web_search');
    assert.equal(noteToolHostMetrics(record, { calls: 3, counts: { read_file: 2, list_dir: 1 } }).fullBody, 'read_file ×2 · list_dir');
    const seen = {};  // identified calls that cover the count outrank a host breakdown naming them otherwise
    noteToolCall(seen, { key: 'a', status: 'ok', receipt: false, tool: 'read_file' });
    assert.equal(noteToolHostMetrics(seen, { calls: 1, counts: { web_search: 1 } }).fullBody, 'read_file');
    const fewer = {};  // and a whole host breakdown outranks fewer identified calls
    noteToolCall(fewer, { key: 'a', status: 'ok', receipt: false, tool: 'read_file' });
    assert.equal(noteToolHostMetrics(fewer, { calls: 3, counts: { read_file: 2, web_search: 1 } }).fullBody, 'read_file ×2 · web_search');
});

test('a later attempt named after calls were seen repaints the folded row with the minimum the line says', () => {
    for (const [name, tell] of [['adopted', adoptCardAttempt], ['selected first', selectCardAttempt]]) {
        const record = { groupId: TASK, items: [] };
        noteToolCall(record, frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'u1' }).toolCall);
        upsertToolFoldRow(record, toolEvidenceView(record.toolFold), '12:00:00', TS);
        assert.equal(record.items[0].headline, '1 tool call', name);
        tell(record, 2);
        assert.deepEqual([record.items[0].headline, record.toolCallsAtLeast], ['≥1 tool call', 1], name);
    }
});

test('a switch to a new attempt rests the call the earlier one was making: its folded row no longer says calling', () => {
    const record = { groupId: TASK, items: [] };
    selectCardAttempt(record, 1);
    noteToolCall(record, frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'w1' }).toolCall);
    upsertToolFoldRow(record, toolEvidenceView(record.toolFold), '12:00:00', TS);
    assert.deepEqual([record.items[0].headline, record.items[0].phase], ['1 tool call', 'calling']);
    selectCardAttempt(record, 2);
    const [row] = record.items;
    assert.deepEqual([row.headline, row.phase, row.fullBody, record.toolCalls, record.toolCallsAtLeast],
        ['≥1 tool call · outcome unknown', 'result', 'Earlier attempts count only the calls seen here. read_file', 1, 1]);
    noteToolCall(record, frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'w1' }).toolCall);
    assert.equal(toolEvidenceView(record.toolFold).phase, 'result', 'a repeated start must not revive an old invocation');
    noteToolCall(record, frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'w2' }).toolCall);
    assert.equal(toolEvidenceView(record.toolFold).phase, 'calling', 'a distinct invocation is live');
});

test('a host routing scalar never turns an observed content call into a receipt', () => {
    const record = {};
    noteToolCall(record, { key: 'p1', status: 'ok', receipt: true, tool: 'promote_chat_to_task' });
    noteToolCall(record, { key: 'r1', status: 'ok', receipt: false, tool: 'read_file' });
    const view = noteToolHostMetrics(record, { calls: 2, errors: 0, routing: 2, completion: 0 });
    assert.deepEqual([view.headline, view.receipt], ['2 tool calls', false]);
});

test('a call refused before it started leaves the count and takes its name out of the folded row', () => {
    const record = { groupId: TASK, items: [] };
    const apply = row => {
        noteToolCall(record, frame(row.type, TASK, row).toolCall);
        upsertToolFoldRow(record, toolEvidenceView(record.toolFold), '12:00:00', TS);
    };
    apply({ type: 'tool_call_started', tool: 'read_label', tool_call_id: 'r1' });
    assert.deepEqual([record.items[0].headline, record.items[0].fullBody], ['1 tool call', 'read_label']);
    apply({ type: 'tool_call', tool: 'read_label', tool_call_id: 'r1', status: 'host_error', is_error: true, invocation_not_started: true });
    assert.deepEqual([record.items.length, record.items[0].headline, record.items[0].fullBody], [1, '0 tool calls · 1 error', '']);
    assert.equal(record.items[0].phase, 'warn', 'its error stays; the diagnostic row keeps the cause (log_events.js)');
});

test('a registry refusal that names a Pause is a call that ran and failed: one call, one error', () => {
    const view = fold(frame('tool_call', TASK, { tool: 'commit', tool_call_id: 'g1', status: 'blocked', is_error: true,
        result_preview: '⚠️ OWNER_PAUSE_NOT_STARTED: Commit NOT STARTED', tool_result_meta: { code: 'OWNER_PAUSE_NOT_STARTED' } }).toolCall);
    assert.deepEqual([view.calls, view.errors, view.headline], [1, 1, '1 tool call · 1 error'],
        'only the host\'s invocation_not_started fact takes a call out of the count, never a code or its words');
});

test('a recycled card counts no invocation from the cycle before it', () => {
    const record = { rounds: 8, toolCalls: 3 };
    applyToolObservation(record, { key: 'a', status: 'ok', receipt: false, tool: 'read_file', attempt: 1, direct: true });
    noteToolHostMetrics(record, { calls: 3, errors: 1, routing: 0, counts: { read_file: 3 },
        readOrder: record.toolsSince + 1, evidence: { coverage: { gaps: ['unreadable_source'] } } });
    assert.ok(record.zeroBased && record.toolFold.coverageOrder > record.toolsSince);
    clearStickyCardState(record);
    assert.equal(record.toolFold, null);
    assert.equal(record.rounds, null);
    assert.deepEqual([toolEvidenceView(record.toolFold).headline, record.toolCalls, record.toolErrors],
        ['0 tool calls', null, null]);
    selectCardAttempt(record, 1, 1);
    const view = noteToolHostMetrics(record, { calls: 1, readOrder: 1, evidence: { coverage: { gaps: ['new_cycle_gap'] } } });
    assert.equal(Boolean(record.toolsRetried), false, 'a new one-based work does not inherit a retry');
    assert.equal(view.headline, '≥1 tool call', 'only the new cycle’s failed read qualifies its count');
    assert.deepEqual(record.toolFold.coverage.gaps, ['new_cycle_gap'], 'new coverage is not fenced by the previous cycle');
});

test('a recycled card keeps no selection or coordinator from the cycle before it', () => {
    const record = { executorChip: { harness: 'codex', label: 'Codex' },
        requestedExecutor: { kind: 'agent_session', harness: 'codex', model: 'gpt-5.5' },
        coordinator: { route: 'gpt-6-astra', billing: 'measured', provenance: 'inherited' } };
    clearStickyCardState(record);
    assert.deepEqual([record.executorChip, record.requestedExecutor, record.coordinator], [null, null, null]);
});

for (const calls of [undefined, 0]) test(`rounds alone never manufacture tool evidence or a Done card: calls=${calls}`, async () => {
    const metrics = { rounds: 4, ...(calls === undefined ? {} : { tool_calls: calls }) };
    const f = fixture();
    try {
        f.log({ type: 'llm_round_finished', ...metrics });
        assert.equal(Boolean(f.card()), false, 'rounds are not a row of tool evidence');
        f.emit('chat', { ...final, ...metrics });
        f.log({ type: 'task_done', ...final, status: 'completed', ...metrics });
        assert.equal(Boolean(f.card()), false, 'a text-only Done leaves no card');
    } finally { f.close(); }
    const g = fixture([{ ...final, ...metrics, role: 'system', system_type: 'task_summary', ts: TS }]);
    try {
        await g.instance.refreshHistory({ revision: 1 });
        assert.equal(Boolean(g.card()), false, 'cold text-only Done leaves no card');
    } finally { g.close(); }
});

for (const snapshot of [0, 1]) test(`live tool evidence outgrows an attempt snapshot of ${snapshot}`, () => {
    const f = fixture();
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        const metric = { type: 'task_metrics_event', task_attempt: 1, tool_calls: snapshot,
            tool_call_counts: snapshot ? { read_file: 1 } : {} };
        f.log(metric);
        for (const [id, tool] of [['one', 'read_file'], ['two', 'web_search'], ['two', 'web_search']]) {
            f.log({ type: 'tool_call_started', tool, tool_call_id: id });
        }
        const check = () => {
            assert.match(f.meta(), /2 tool calls/);
            assert.doesNotMatch(f.facts(), /<dt>Tool calls<\/dt><dd>0/);
        };
        check();
        f.log(metric);  // the snapshot repeated late
        check();
    } finally { f.close(); }
});

test('an open attempt keeps the live count its journal states, then its own scalar', () => {
    const f = fixture();
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1' });
        assert.match(f.meta(), /1 tool call/, 'the selected attempt\'s empty store does not hide the running count');
        f.log({ type: 'tool_call_started', tool: 'web_search', tool_call_id: 'c2' });
        f.log({ type: 'tool_call_finished', tool: 'web_search', tool_call_id: 'c2', duration_sec: 0.4 });
        assert.match(f.meta(), /2 tool calls/, 'the line follows the invocation journal while the attempt runs');
        f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 7, rounds: 2 });
        assert.match(f.meta(), /7 tool calls/, 'the attempt\'s addressed scalar replaces the journal view');
        f.log({ type: 'task_started', task_attempt: 2 });
        assert.match(f.meta(), /2 tool calls/, 'the two observed invocations remain, not the earlier estimate of seven');
        f.log({ type: 'task_metrics_event', task_attempt: 2, tool_calls: 3 });
        assert.match(f.meta(), /3 tool calls/, 'a newer attempt\'s scalar fences the older attempt\'s numbers');
    } finally { f.close(); }
});

// A retry keeps the earlier attempt's invocations, not its estimate; the selected attempt's aggregate counts its own. Until a
// whole read of the task's journal shows every attempt, their greater is a known minimum, said alike on the line and the row.
const allCalls = Array.from({ length: 17 }, (_, n) => ({ key: `tool:${TASK}:host-c${n + 1}`,
    tool: n < 12 ? 'read_file' : 'web_search', fact: 'settled', status: 'ok' }));
const wholeRead = { source: 'logs/tools.jsonl', live_size: 10, live_window: 10, archives: 0, archives_available: 0,
    shown: 34, matched: 34 };
const exactly = n => new RegExp(`(^|[^≥])${n} tool calls`);
// The words of the card's rows as drawn now (a `timelineText` fixture), and of the folded tool row among them.
const lineTitles = f => f.rows().map(node => node.querySelector('.chat-live-line-title')?.textContent || '');
const foldedTitle = f => lineTitles(f).find(words => /tool call/.test(words)) || '';
test('a cold card shows a minimum when the bounded journal may outrun the running total', async () => {
    for (const lane of [{ _is_direct_chat: true }, { _is_direct_chat: true, source: 'presence' }, {}]) {
        const f = fixture([toolCarrier({ observations: allCalls.slice(0, 2), coverage: { ...wholeRead, live_size: 20 } },
            { ...lane, task_attempt: 1, tool_calls: 3 })], undefined, 1, { timelineText: true });
        try {
            await f.instance.refreshHistory({ revision: 1 });
            assert.match(f.meta(), /≥3 tool calls/);
            assert.match(foldedTitle(f), /≥3 tool calls/);
            assert.equal(f.card().querySelector('[data-cancel-run]'), null, 'count evidence does not authorize a Stop');
        } finally { f.close(); }
    }
});

test('an explicit direct start or its numbered invocation can establish a lower bound', () => {
    for (const start of [true, false]) {
        const f = fixture([], undefined, 1, { timelineText: true });
        try {
            if (start) f.log({ type: 'task_started', task_attempt: 1, direct_chat: true });
            f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'later-direct', task_attempt: 1,
                ...(!start && { _is_direct_chat: true }) });
            assert.match(f.meta(), /≥1 tool call/);
            assert.match(foldedTitle(f), /≥1 tool call/);
        } finally { f.close(); }
    }
    const record = { groupId: TASK, controlEpisode: { retained: true } };
    applyToolObservation(record, frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'later-direct',
        task_attempt: 1, _is_direct_chat: true }).toolCall);
    assert.deepEqual([record.cardAttempt, record.controlEpisode], [undefined, { retained: true }]);
});

test('a stale whole read adds its invocations without replacing newer coverage of the same retry', () => {
    const record = { groupId: TASK, items: [] };
    selectCardAttempt(record, 2, 10);
    const read = (order, observations, coverage) => {
        const row = toolCarrier({ observations, coverage }, { task_attempt: 2 });
        const { summary } = foldCardMetrics(record, row, cardMetricFacts(row, order));
        if (summary) upsertToolFoldRow(record, summary, '12:00:00', TS);
    };
    read(25, allCalls.slice(0, 1), { ...wholeRead, gaps: ['unreadable_source'] });
    read(30, [], { ...wholeRead, live_size: 20, matched: 0, shown: 0 });
    read(20, allCalls.slice(12, 13), wholeRead);
    assert.deepEqual([record.toolCalls, record.toolCallsAtLeast, record.items[0].headline], [2, 2, '≥2 tool calls']);
    assert.match(record.items[0].fullBody, /^Only recent tool history was read.*read_file · web_search/);
    read(40, [allCalls[0], allCalls[12]], wholeRead);
    assert.deepEqual([record.toolCalls, record.toolCallsAtLeast, record.items[0].headline], [2, null, '2 tool calls']);
});

test('a retried task says its known minimum until a whole journal read counts each call of every attempt once', async () => {
    const f = fixture([toolCarrier({ observations: allCalls, legacy: { calls: 0 }, coverage: wholeRead })], undefined, 1,
        { timelineText: true });
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1' });
        f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 12 });
        assert.match(f.meta(), exactly(12));
        assert.match(foldedTitle(f), exactly(12));
        f.log({ type: 'task_started', task_attempt: 2 });
        assert.match(f.meta(), /≥1 tool call(?!s)/, 'the estimate leaves with its attempt; the call seen stays, as a minimum');
        assert.match(foldedTitle(f), /≥1 tool call · outcome unknown/, 'the call the earlier attempt was making is no longer running');
        f.log({ type: 'task_metrics_event', task_attempt: 2, tool_calls: 5 });
        assert.match(f.meta(), /≥5 tool calls/);
        assert.match(foldedTitle(f), /≥5 tool calls/, 'one count in both projections');
        await f.instance.refreshHistory({ revision: 1 });
        assert.match(f.meta(), exactly(17), 'twelve and five: the call seen live is one of them, not an eighteenth');
        assert.match(foldedTitle(f), exactly(17));
        assert.doesNotMatch(foldedTitle(f), /outcome unknown/, 'the restored journal settles the call seen live');
        assert.equal(lineTitles(f).filter(words => /tool calls?/.test(words)).length, 1, 'still one evidence row');
    } finally { f.close(); }
});

test('a page that opens on a later attempt says the minimum before and after the earlier attempt\'s history arrives', async () => {
    const f = fixture([toolCarrier({ observations: allCalls.slice(0, 12), legacy: { calls: 0 }, coverage: { ...wholeRead,
        live_size: 900, live_window: 300 } })]);
    try {
        f.log({ type: 'task_started', task_attempt: 2 });
        f.log({ type: 'tool_call_started', tool: 'web_search', tool_call_id: 'c13' });
        f.log({ type: 'task_metrics_event', task_attempt: 2, tool_calls: 5 });
        assert.match(f.meta(), /≥5 tool calls/, 'a second attempt means a first one whose calls this page has not seen');
        await f.instance.refreshHistory({ revision: 1 });
        assert.match(f.meta(), /≥13 tool calls/, 'a bounded read of the journal adds what it read and stays a minimum');
    } finally { f.close(); }
});

test('a whole read before a retry no longer makes the count exact once the new attempt runs', async () => {
    const f = fixture([toolCarrier({ observations: allCalls.slice(0, 12), legacy: { calls: 0 }, coverage: wholeRead })],
        undefined, 1, { timelineText: true });
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        await f.instance.refreshHistory({ revision: 1 });
        assert.match(f.meta(), exactly(12), 'the whole read counts the first attempt exactly');
        assert.match(foldedTitle(f), exactly(12));
        f.log({ type: 'task_started', task_attempt: 2 });
        f.log({ type: 'task_metrics_event', task_attempt: 2, tool_calls: 5 });
        assert.match(f.meta(), /≥12 tool calls/, 'that read saw the journal before the second attempt\'s calls');
        assert.match(foldedTitle(f), /≥12 tool calls/);
    } finally { f.close(); }
});

test('a whole read asked before a retry and answered after it adds its calls, not its certainty', async () => {
    const dom = { timelineText: true };
    const f = fixture([toolCarrier({ observations: allCalls.slice(0, 12), legacy: { calls: 0 }, coverage: wholeRead })],
        undefined, 1, dom);
    try {
        let open;
        dom.historyGate = new Promise(resolve => { open = resolve; });
        f.log({ type: 'task_started', task_attempt: 1 });
        const read = f.instance.refreshHistory({ revision: 1 });
        await new Promise(setImmediate);  // asked, its order taken, before the retry is known
        f.log({ type: 'task_started', task_attempt: 2 });
        f.log({ type: 'task_metrics_event', task_attempt: 2, tool_calls: 5 });
        open();
        await read;
        assert.match(f.meta(), /≥12 tool calls/, 'its twelve calls count; its whole read predates the new attempt');
        assert.match(foldedTitle(f), /≥12 tool calls/);
    } finally { f.close(); }
});

test('a card whose first known attempt is a retry: a whole read asked before it knew that attempt counts no exact total', async () => {
    for (const late of [true, false]) {
        const dom = { timelineText: true };
        const f = fixture([toolCarrier({ observations: allCalls.slice(0, 12), legacy: { calls: 0 }, coverage: wholeRead })],
            undefined, 1, dom);
        try {
            let open = null;
            if (late) dom.historyGate = new Promise(resolve => { open = resolve; });
            const read = f.instance.refreshHistory({ revision: 1 });
            await (late ? new Promise(setImmediate) : read);  // asked, its order taken, before the attempt is known
            f.log({ type: 'task_started', task_attempt: 2 });  // no first attempt was ever shown here
            open?.();
            await read;
            const when = late ? 'answered after the attempt was selected' : 'answered first';
            assert.match(f.meta(), /≥12 tool calls/, `${when}: the read may predate the second attempt's calls`);
            assert.match(foldedTitle(f), /≥12 tool calls/, when);
        } finally { f.close(); }
    }
});

test('a lagging total under an incomplete read is a minimum, and a retry\'s refused start proves no zero', () => {
    const calls = Array.from({ length: 200 }, (_, n) => ({ key: `tool:${TASK}:lag-${n}`, tool: 'read_file', fact: 'settled', status: 'ok' }));
    for (const coverage of [{ ...wholeRead, matched: 201, shown: 200 }, { ...wholeRead, gaps: [{ reason: 'unreadable' }] }]) {
        const view = noteToolHostMetrics({ groupId: TASK }, { calls: 199, evidence: { observations: calls, coverage } });
        assert.deepEqual([view.calls, view.atLeast, view.headline], [200, true, '≥200 tool calls'], JSON.stringify(coverage));
    }
    const retried = { groupId: TASK, toolsRetried: true };
    noteToolCall(retried, { key: `tool:${TASK}:refused`, tool: 'read_file', fact: 'settled', status: 'error', hostError: true, notStarted: true });
    assert.deepEqual([toolEvidenceView(retried.toolFold).calls, toolEvidenceView(retried.toolFold).headline],
        [0, 'Tool history incomplete · 1 error'], 'an earlier attempt\'s calls may be unseen; the refusal still says its error');
});

test('a retry with one refused invocation hides an unproven zero in both card facts and Supervision', () => {
    for (const session of [false, true]) {
        const id = session ? CHILD : TASK;
        const f = fixture([], undefined, 1, { timelineText: true });
        try {
            if (session) {
                f.census(managed());
                f.emit('chat', childNote({ content: 'Reading the source.', model: 'coordinator', executor_route: 'claude' }));
            } else {
                f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Reading the source.' });
            }
            const log = row => f.log({ task_id: id, ...row });
            const start = task_attempt => log({ type: 'task_started', task_attempt });
            const count = task_attempt => log({ type: 'task_metrics_event', task_attempt, tool_calls: 0, rounds: 1 });
            start(1);
            count(1);
            assert.match(f.facts(id), session ? /<dt>Supervision<\/dt><dd>1 round · 0 tool calls/ : /<dt>Tool calls<\/dt><dd>0/);
            start(2);
            count(2);
            log({ type: 'tool_call', task_attempt: 2, tool: 'read_file', tool_call_id: 'refused-after-retry',
                status: 'host_error', is_error: true, invocation_not_started: true });
            assert.doesNotMatch(f.facts(id), /<dt>Tool calls<\/dt><dd>0|0 tool calls/);
            if (session) {
                assert.match(f.facts(id), /<dt>Supervision<\/dt><dd>1 round \(supervising agent/);
                // Child timelines draw on disclosure.
                f.card(id).querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
            }
            assert.ok(f.rows(id).some(row => row.querySelector('.chat-live-line-title')?.textContent === 'Tool history incomplete · 1 error'));
        } finally { f.close(); }
    }
});

test('a start keeps its own attempt: the switch that heals a missed task_started rests only what it supersedes', () => {
    const record = { groupId: TASK, items: [] };
    selectCardAttempt(record, 1);
    const start = (id, attempt) => applyToolObservation(record,
        frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: id, task_attempt: attempt }).toolCall);
    const status = id => record.toolFold.calls.get(`tool:${TASK}:host-${id}`).status;
    start('n1', 1);
    assert.equal(start('n2', 2).atLeast, true, 'a call of the next attempt shows at once that the journal spans attempts');
    assert.equal(record.cardAttempt, 1, 'a call never selects the attempt');
    selectCardAttempt(record, 2);
    assert.deepEqual([status('n1'), status('n2')], ['unknown', 'calling'], 'only the superseded start rests');
    start('n0', 1);
    assert.equal(status('n0'), 'unknown', 'a late start of the earlier attempt cannot say calling');
});

test('a journal read alone states no host total: a start of the selected attempt under it still says calling', () => {
    const record = { groupId: TASK, items: [] };
    selectCardAttempt(record, 2);
    applyToolObservation(record,
        frame('tool_call_started', TASK, { tool: 'web_search', tool_call_id: 'w1', task_attempt: 2 }).toolCall);
    const view = noteToolHostMetrics(record, { evidence: { observations: allCalls.slice(0, 1), coverage: wholeRead } });
    assert.equal(view.phase, 'calling', 'the read settles the calls it carries, not the one now running');
});

test('while the count is uncertain, the names seen here and the task\'s own breakdown both stay under their sources', () => {
    const record = { groupId: TASK };
    noteToolCall(record, { key: 'a', status: 'ok', receipt: false, tool: 'read_file' });
    const view = noteToolHostMetrics(record, { calls: 1, counts: { web_search: 1 },
        evidence: { observations: [], coverage: { ...wholeRead, gaps: [{ reason: 'unreadable' }] } } });
    assert.equal(view.headline, '1 tool call', 'one call is not counted twice for its two names');
    assert.equal(view.fullBody,
        'Invocation evidence is incomplete. Source: logs/tools.jsonl. Seen here: read_file. Task reports: web_search.');
});

test('the compact line keeps a failure its attempt showed under a lagging count, beside a late wait that succeeded', () => {
    const f = fixture();
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'g1', task_attempt: 1 });
        f.log({ type: 'tool_call_finished', tool: 'read_file', tool_call_id: 'g1', task_attempt: 1, is_error: true,
            error: 'missing', duration_sec: 0.1 });
        f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 1, tool_errors: 0 });
        assert.match(f.meta(), /\b1 error\b/, 'a zero names no waits and hides no failure this attempt showed');
        f.log({ type: 'tool_call_started', tool: 'web_search', tool_call_id: 'g2', task_attempt: 1 });
        f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 2, tool_errors: 1, wait_ended_invocation_ids: ['host-g2'] });
        f.log({ type: 'tool_call_finished', tool: 'web_search', tool_call_id: 'g2', task_attempt: 1, duration_sec: 3 });
        assert.match(f.meta(), /\b1 error\b/, 'the wait that succeeded retires; the other failure stays');
    } finally { f.close(); }
});

test('the compact line keeps the first attempt\'s failure when the second attempt counts no errors', () => {
    const f = fixture();
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'h1', task_attempt: 1 });
        f.log({ type: 'tool_call_finished', tool: 'read_file', tool_call_id: 'h1', task_attempt: 1, is_error: true,
            error: 'missing', duration_sec: 0.1 });
        f.log({ type: 'task_started', task_attempt: 2 });
        f.log({ type: 'task_metrics_event', task_attempt: 2, tool_calls: 1, tool_errors: 0 });
        assert.match(f.meta(), /\b1 error\b/, 'the second attempt\'s zero is its own; the work\'s failure stays on its line');
    } finally { f.close(); }
});

test('a switch that leaves only an estimate keeps the folded row its own pass folds again; with nothing folded it goes', async () => {
    const record = { groupId: TASK, items: [], expandedLineKeys: new Set() };
    selectCardAttempt(record, 1);
    noteToolHostMetrics(record, { calls: 7 });  // an aggregate only: the live starts were missed
    upsertToolFoldRow(record, toolEvidenceView(record.toolFold), '12:00:00', TS);
    const [row] = record.items;
    record.expandedLineKeys.add(row.lineKey);
    selectCardAttempt(record, 2);  // a reconnect's history selects the new attempt, then folds the calls it carries
    const view = noteToolHostMetrics(record, { evidence: { observations: allCalls.slice(0, 2),
        coverage: { ...wholeRead, gaps: [{ reason: 'unreadable' }] } } });
    upsertToolFoldRow(record, view, '12:01:00', TS);
    await Promise.resolve();
    assert.deepEqual([record.items.length, record.items[0] === row, record.expandedLineKeys.has(row.lineKey), row.headline],
        [1, true, true, '≥2 tool calls'], 'the same row, still open, says the new count');
    const gone = { groupId: TASK, items: [], expandedLineKeys: new Set() };
    selectCardAttempt(gone, 1);
    noteToolHostMetrics(gone, { calls: 7 });
    upsertToolFoldRow(gone, toolEvidenceView(gone.toolFold), '12:00:00', TS);
    selectCardAttempt(gone, 2);
    assert.equal(gone.items.length, 1, 'the retirement waits for the pass that selected');
    await Promise.resolve();
    assert.equal(gone.items.length, 0, 'nothing folded it again: the estimate row leaves');
});

test('an estimate row that leaves after its pass takes its place in the count of Notes with it', async () => {
    const f = fixture();
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 7 });  // an aggregate only: the starts were missed
        f.log({ type: 'llm_round_error', error: 'temporary provider error' });  // a note that is no tool call
        const count = f.card().querySelector('[data-live-count]');
        assert.equal(count.textContent, '2 notes', 'the estimate row beside the diagnostic');
        f.log({ type: 'task_started', task_attempt: 2 });
        assert.deepEqual([f.rows().length, count.textContent], [2, '2 notes'], 'the retirement waits for the pass that selected');
        await Promise.resolve();
        assert.equal(f.rows().length, 1, 'nothing folded it again: the estimate row leaves');
        assert.deepEqual([count.hidden, count.textContent], [true, ''], 'one note is not a list: the count follows the row out');
        assert.ok(f.card(), 'the diagnostic is still the work this card shows');
    } finally { f.close(); }
});

test('a child that runs again keeps its earlier calls as a minimum on its own card', () => {
    const f = fixture();
    try {
        f.census(managed());
        f.emit('chat', childNote({ content: 'Reading the spec.', narration: true }));
        f.log({ type: 'task_started', task_id: CHILD, task_attempt: 1 });
        f.log({ type: 'tool_call_started', task_id: CHILD, tool: 'read_file', tool_call_id: 'k1' });
        f.log({ type: 'task_metrics_event', task_id: CHILD, task_attempt: 1, tool_calls: 4 });
        assert.match(f.meta(CHILD), exactly(4));
        f.log({ type: 'task_started', task_id: CHILD, task_attempt: 2 });
        assert.match(f.meta(CHILD), /≥1 tool call(?!s)/);
        assert.doesNotMatch(f.meta(), /tool call/, 'the root counts none of its child\'s calls');
    } finally { f.close(); }
});

// The host records the facts of an attempt in a `task_summary` row after the worker has sent its own
// estimate; either may arrive first, and a measured zero must be what Details shows either way.
for (const attempt of [2, undefined]) {
    for (const order of ['estimate, then record', 'record, then estimate']) {
        test(`a recorded rounds count beats the attempt estimate: ${attempt === undefined ? 'unnumbered' : attempt}, ${order}`, () => {
            const f = fixture();
            try {
                const address = attempt === undefined ? {} : { task_attempt: attempt };
                const estimate = () => f.log({ type: 'task_metrics_event', ...address, tool_calls: 4, rounds: 2 });
                // The host facts row of the same attempt: this run got no usable model answer, so it recorded 0.
                const recorded = () => f.emit('chat', { task_id: TASK, role: 'system', system_type: 'task_summary',
                    ...address, text: '', tool_calls: 4, rounds: 0, outcome_final: false, summary_kind: 'host_task_facts' });
                if (order === 'estimate, then record') { estimate(); recorded(); } else { recorded(); estimate(); }
                assert.match(f.facts(), /<dt>Rounds<\/dt><dd>0 · usable solve responses<\/dd>/);
                assert.doesNotMatch(f.facts(), /<dt>Rounds<\/dt><dd>2/);
                assert.doesNotMatch(f.meta(), /round/);
            } finally { f.close(); }
        });
    }
}

test('the attempt keeps its live estimates until its record, and a later record stands', () => {
    const f = fixture();
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c1' });
        f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 4, rounds: 2 });
        assert.match(f.facts(), /<dt>Rounds<\/dt><dd>2 · usable solve responses<\/dd>/, 'a live estimate counts before any record');
        f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 4, rounds: 3 });
        assert.match(f.facts(), /<dt>Rounds<\/dt><dd>3 · usable solve responses<\/dd>/, 'the attempt keeps counting up while it runs');
        f.emit('chat', { task_id: TASK, role: 'system', system_type: 'task_summary', task_attempt: 1, text: '',
            tool_calls: 4, rounds: 3, outcome_final: false, summary_kind: 'host_task_facts' });
        assert.match(f.facts(), /<dt>Rounds<\/dt><dd>3 · usable solve responses<\/dd>/, 'an agreeing record changes nothing');
        f.emit('chat', { task_id: TASK, role: 'system', system_type: 'task_summary', task_attempt: 1, text: '',
            tool_calls: 4, rounds: 0, outcome_final: false, summary_kind: 'host_task_facts' });
        assert.match(f.facts(), /<dt>Rounds<\/dt><dd>0 · usable solve responses<\/dd>/, 'a later recorded statement stands');
    } finally { f.close(); }
});

test('a new attempt starts with no recorded count of its own', () => {
    const f = fixture();
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        f.emit('chat', { task_id: TASK, role: 'system', system_type: 'task_summary', task_attempt: 1, text: '',
            tool_calls: 4, rounds: 0, outcome_final: false, summary_kind: 'host_task_facts' });
        assert.match(f.facts(), /<dt>Rounds<\/dt><dd>0 · usable solve responses<\/dd>/);
        f.log({ type: 'task_started', task_attempt: 2 });
        assert.doesNotMatch(f.facts(), /<dt>Rounds/, 'the earlier attempt record does not follow the card');
        f.log({ type: 'task_metrics_event', task_attempt: 2, tool_calls: 4, rounds: 2 });
        assert.match(f.facts(), /<dt>Rounds<\/dt><dd>2 · usable solve responses<\/dd>/, 'the new attempt counts itself');
    } finally { f.close(); }
});

test('known zero stays in Details, missing counts stay absent, and replay cannot lower a current count', () => {
    const f = fixture();
    try {
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Reading the complete source.' });
        assert.doesNotMatch(f.facts(), /Tool calls|Rounds/);
        f.log({ type: 'task_metrics_event', tool_calls: 0, rounds: 0 });
        assert.doesNotMatch(f.meta(), /tool call|round/);
        assert.match(f.facts(), /<dt>Tool calls<\/dt><dd>0<\/dd>/);
        assert.match(f.facts(), /<dt>Rounds<\/dt><dd>0/);
        assert.equal(f.rows().some(n => /0 tool calls/.test(n.innerHTML)), false);
        f.log({ type: 'task_metrics_event', tool_calls: 31, rounds: 9 });
        f.log({ type: 'task_metrics_event', tool_calls: 3, rounds: 2, ts: '2026-09-15T11:00:00Z' });
        f.log({ ...final, type: 'task_done', status: 'completed', tool_calls: 2, rounds: 1 });
        assert.match(f.meta(), /31 tool calls/);
        assert.doesNotMatch(f.meta(), /round/);
        assert.match(f.facts(), /<dt>Rounds<\/dt><dd>9/);
        assert.doesNotMatch(f.facts(), /<dt>Tool calls/);
        assert.equal(f.card().querySelector('[data-live-counters]'), null);
    } finally { f.close(); }
});

for (const session of [false, true]) test(`a child's counts remain its own, session=${session}`, () => {
    const f = fixture();
    try {
        f.log({ type: 'task_metrics_event', tool_calls: 2, rounds: 1 });
        f.emit('chat', { role: 'assistant', is_progress: true, content: 'Checking the source.', task_id: 'counter-child',
            subagent_task_id: 'counter-child', parent_task_id: TASK, root_task_id: TASK,
            delegation_role: 'subagent', subagent_role: 'Reviewer', subagent_event: 'progress',
            model: 'coordinator', ...(session ? { executor_route: 'claude' } : {}) });
        f.log({ type: 'task_metrics_event', task_id: 'counter-child', tool_calls: 31, rounds: 9 });
        assert.match(f.meta(), /2 tool calls/);
        assert.doesNotMatch(f.meta(), /31 tool calls/);
        if (session) {
            assert.doesNotMatch(f.meta('counter-child'), /tool call|round/);
            assert.match(f.facts('counter-child'), /<dt>Supervision<\/dt><dd>9 rounds · 31 tool calls/);
            assert.doesNotMatch(f.facts('counter-child'), /<dt>Tool calls|<dt>Rounds/);
        } else {
            assert.match(f.meta('counter-child'), /31 tool calls/);
            assert.match(f.facts('counter-child'), /<dt>Rounds<\/dt><dd>9/);
        }
    } finally { f.close(); }
});

// Stationary row (owner decision): the evidence stays at the first call's place
// and time, so a burst of calls never walks it down past the narration.
test('the folded row keeps the place and the time of the first frame it counted', () => {
    const record = { groupId: 'g', items: [] };
    const view = (headline) => ({ phase: 'calling', headline, body: '', fullBody: '', receipt: false });
    upsertToolFoldRow(record, view('1 tool call'), '12:00:00', '2026-09-15T12:00:00Z');
    record.items.push({ dedupeKey: 'progress:note', headline: 'Inspecting the source.', ts: '12:00:30', count: 1 });
    const second = upsertToolFoldRow(record, view('2 tool calls'), '12:01:00', '2026-09-15T12:01:00Z');
    assert.deepEqual([second.timelineUpdate, second.patchIndex], ['patch-at', 0]);
    assert.deepEqual([record.items[0].headline, record.items[0].ts], ['2 tool calls', '12:00:00'],
        'the count moves with the turn, the timestamp does not');
    assert.equal(record.items.length, 2, 'and no second row appears');
});

test('the folded row is one item: the block counts notes, not tool calls', () => {
    const f = fixture();
    try {
        f.census(direct());
        for (const [id, tool] of [['c1', 'read_file'], ['c2', 'read_file'], ['c3', 'web_search']]) {
            f.log({ type: 'tool_call_started', tool, tool_call_id: id });
            f.log({ type: 'tool_call_finished', tool, tool_call_id: id, duration_sec: 0.2 });
        }
        assert.equal(f.rows().length, 1, 'six frames about three calls are one row');
        const count = f.card().querySelector('[data-live-count]');
        assert.equal(count.hidden, true, 'one item is not a list');
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Inspecting the source.' });
        assert.equal(f.rows().length, 2);
        assert.match(f.rows()[1].innerHTML, /Inspecting the source/, 'the narration lands after the stationary row');
        assert.equal(count.textContent, '2 notes', 'the fold counts as one note beside the narration');
    } finally { f.close(); }
});

// A child card reads the same voice fact its parent's card reads: the worker
// stamps every progress frame it emits, inside a child's turn as well, so a
// checkpoint or fallback note there is a visible row and nothing more.
const CHILD = 'child-1';
const childNote = (patch = {}) => ({ role: 'assistant', is_progress: true, task_id: CHILD,
    subagent_task_id: CHILD, parent_task_id: TASK, root_task_id: TASK, delegation_role: 'subagent',
    subagent_event: 'progress', subagent_role: 'scout', model: 'm', ...patch });

test('a host note inside a child leaves the child\'s collapsed line and title alone; the child\'s own notes lead', () => {
    const f = fixture();
    try {
        f.census(managed());
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Planning the swarm.' });
        f.emit('chat', childNote({ content: 'Reading the spec.', narration: true }));
        const card = f.card(CHILD);
        assert.ok(card, 'the child frame mints the child card');
        const activity = () => card.querySelector('[data-live-activity]').textContent;
        const title = () => card.querySelector('[data-live-title]').textContent;
        const lineage = title();
        assert.equal(activity(), 'Reading the spec.', 'the child\'s own note is its collapsed activity');
        f.emit('chat', childNote({ content: 'Falling back to the second model.', narration: false }));
        assert.equal(activity(), 'Reading the spec.', 'the host note inside the child claims nothing');
        assert.equal(title(), lineage, 'and the child keeps its lineage title');
        f.emit('chat', childNote({ content: 'Comparing the two runs.', narration: true }));
        assert.equal(activity(), 'Comparing the two runs.', 'the child\'s next note moves the line again');
        f.emit('chat', childNote({ content: 'A frame from before the fact existed.' }));
        assert.equal(activity(), 'A frame from before the fact existed.', 'an absent fact stays legacy narration');
        f.emit('chat', childNote({ subagent_event: 'completed', status: 'completed',
            result: 'Scouted the module.', narration: false }));
        assert.equal(activity(), 'Scouted the module.', 'the child\'s terminal is the host\'s own account and leads');
    } finally { f.close(); }
});

// A helper's narration is activity: only its lifecycle frames re-read the state (its work's members changed).
test('helper narration never re-reads the state; a helper lifecycle frame does', async () => {
    const f = fixture();
    try {
        f.census(managed());
        const reads = () => f.requests.filter((url) => url.startsWith('/api/state')).length;
        // Its first frame mints a card for a member the last body did not list: that one asks once.
        f.emit('chat', childNote({ content: 'Reading the spec.', narration: true }));
        await new Promise((resolve) => setTimeout(resolve, 0));
        const before = reads();
        for (const line of ['Comparing two runs.', 'Writing the summary.', 'Checking the result.']) {
            f.emit('chat', childNote({ content: line, narration: true }));
        }
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(reads(), before, 'three more narration lines, no state read');
        f.emit('chat', childNote({ subagent_event: 'completed', status: 'completed', result: 'Done.', narration: false }));
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.ok(reads() > before, 'the helper ended: its work changed members, so the state is read');
    } finally { f.close(); }
});

// Child cards fold their own live calls and host counters. Canonical child
// history is exercised separately below.
test('a child folds its own live calls and host counters', () => {
    const f = fixture();
    try {
        f.census(managed());
        f.emit('chat', childNote({ content: 'Reading the spec.', narration: true }));
        assert.ok(f.card(CHILD), 'the child card exists before its first call');
        f.log({ type: 'tool_call_started', task_id: CHILD, tool: 'read_file', tool_call_id: 'k1' });
        f.log({ type: 'tool_call_finished', task_id: CHILD, tool: 'read_file', tool_call_id: 'k1', duration_sec: 0.2 });
        f.log({ type: 'tool_call_started', task_id: CHILD, tool: 'web_search', tool_call_id: 'k2' });
        // A child card renders its timeline only while it is open.
        f.card(CHILD).querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        const folded = () => f.rows(CHILD).filter((n) => /tool call/.test(n.innerHTML));
        assert.equal(folded().length, 1, 'three frames about two calls are the child\'s one evidence row');
        assert.match(folded()[0].innerHTML, /2 tool calls/);
        f.log({ type: 'task_metrics_event', task_id: CHILD, tool_calls: 5, tool_errors: 0,
            tool_call_counts: { read_file: 5 } });
        assert.equal(folded().length, 1, 'host counters update the same folded row');
        assert.match(f.meta(CHILD), /5 tool calls/);
    } finally { f.close(); }
});

test('#931 a typed checkpoint is a real expanded row without stealing narration', () => {
    const f = fixture();
    try {
        f.census(managed());
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true,
            narration: true, content: 'Reading the source' });
        const card = f.card();
        const title = card.querySelector('[data-live-title]').textContent;
        f.log({ type: 'task_checkpoint', checkpoint_kind: 'context_view', round: 3 });
        if (card.dataset.expanded !== '1') {
            card.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        }
        assert.ok(f.rows().some((row) => row.innerHTML.includes('Context inspected')));
        assert.equal(card.querySelector('[data-live-title]').textContent, title);
        f.log({ type: 'task_checkpoint', checkpoint_kind: 'context_view', round: 3 });
        assert.equal(f.rows().filter((row) => row.innerHTML.includes('Context inspected')).length, 1);
        const count = f.rows().length;
        f.log({ type: 'worker_starting', worker_id: 0 });
        assert.equal(f.rows().length, count);
    } finally { f.close(); }
});


test('real Chat clears a provisional wait notice after durable successful settlement', async () => {
    const f = fixture();
    try {
        const identity = { tool: 'read_file', tool_call_id: 'call_0', invocation_id: 'real-i' };
        f.log({ type: 'tool_call_started', ...identity });
        f.log({ type: 'tool_call_timeout', ...identity });
        f.log({ ...final, type: 'task_done', status: 'completed', tool_calls: 1, tool_errors: 1, _is_direct_chat: true });
        f.log({ type: 'tool_call', ...identity, status: 'ok', is_error: false });
        const rows = f.rows().map(row => row.innerHTML).join(' ');
        assert.doesNotMatch(rows, /operation may still settle|One of the steps failed/);
        assert.match(rows, /1 tool call/);
    } finally { f.close(); }
});


for (const order of ['wait-first', 'settlement-first']) for (const failed of [false, true]) {
    test(`terminal child keeps independent tool facts: ${order}, error=${failed}`, () => {
        const f = fixture();
        try {
            f.emit('chat', { role: 'assistant', is_progress: true, content: 'Child working', task_id: TASK,
                subagent_event: 'scheduled', subagent_task_id: 'kid', parent_task_id: TASK,
                root_task_id: TASK, delegation_role: 'subagent', subagent_role: 'researcher' });
            const identity = { task_id: 'kid', tool: 'read_file', invocation_id: 'kid-call' };
            f.log({ type: 'tool_call_started', ...identity });
            f.emit('chat', { role: 'assistant', is_progress: true, content: 'Child finished', task_id: TASK,
                subagent_event: 'completed', subagent_task_id: 'kid', parent_task_id: TASK,
                root_task_id: TASK, delegation_role: 'subagent', subagent_role: 'researcher' });
            const wait = { type: 'tool_call_timeout', ...identity };
            const result = { type: 'tool_call', ...identity, status: failed ? 'error' : 'ok', is_error: failed };
            for (const row of order === 'wait-first' ? [wait, result] : [result, wait]) f.log(row);
            f.card('kid').querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
            const rows = f.rows('kid').map(row => row.innerHTML).join(' ');
            assert.match(rows, /1 tool call/);
            assert.match(rows, /wait ended/);
            assert.doesNotMatch(rows, /operation may still settle/);
            assert.equal(/1 error/.test(rows), failed);
            assert.equal(f.card('kid').dataset.finished, '1');
            assert.equal(Boolean(f.card('kid').querySelector('[data-cancel-run]')), false);
        } finally { f.close(); }
    });
}

test('a terminal child drops a late non-tool frame while its late tool fact still lands', () => {
    const f = fixture();
    const lineage = { task_id: TASK, subagent_task_id: 'kid', parent_task_id: TASK, root_task_id: TASK,
        delegation_role: 'subagent', subagent_role: 'researcher' };
    try {
        f.emit('chat', { role: 'assistant', is_progress: true, content: 'Child working', subagent_event: 'scheduled', ...lineage });
        f.emit('chat', { role: 'assistant', is_progress: true, content: 'Child finished', subagent_event: 'completed', ...lineage });
        f.log({ type: 'llm_round_error', task_id: 'kid', error: 'late child noise' });
        f.log({ type: 'tool_call_timeout', task_id: 'kid', tool: 'read_file', invocation_id: 'kid-late' });
        f.card('kid').querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        const rows = f.rows('kid').map(row => row.innerHTML).join(' ');
        assert.doesNotMatch(rows, /late child noise|Thinking step failed/);
        assert.match(rows, /wait ended/);
    } finally { f.close(); }
});

// Done with warnings for the counted timeout: the host's warning and phase, which no later settlement changes.
const warnedTimeout = { outcome_axes: { execution: { status: 'ok', unresolved_tool_errors: [{ tool: 'journal_write',
    status: 'timeout', exit_code: null, signal: null }] }, objective: { status: 'not_evaluated', warning: 'residual_tool_errors_without_review' } } };
const kidLineage = { delegation_role: 'subagent', parent_task_id: TASK, root_task_id: TASK, subagent_task_id: CHILD, subagent_role: 'scout' };
// One invocation's facts as a history read keeps them (tool_call_log.replay_evidence): [fact, status].
const journal = (id, key, tool, ...facts) => facts.map(([fact, status = 'unknown']) =>
    ({ key: `tool:${id}:${key}`, tool, receipt: false, live: false, fact, status }));
const errorWords = /\b\d+ errors?\b/;

test('a card adopting its first attempt keeps a legacy discount on the row alone', () => {
    const f = fixture();
    try {
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, narration: true, content: 'Working' });
        f.census([{ activity_id: TASK, chat_id: 1, kind: 'managed_task', phase: 'working', processing: { task_attempt: 2 } }]);
        const waited = { task_id: TASK, tool: 'journal_write', invocation_id: 'old-wait' };
        f.log({ ...waited, type: 'tool_call_timeout' });
        f.log({ ...waited, type: 'tool_call', status: 'ok' });
        f.log({ ...final, ...warnedTimeout, type: 'task_done', status: 'completed', task_attempt: 2,
            tool_calls: 1, tool_errors: 1, _is_direct_chat: true });
        assert.equal(f.card().querySelector('[data-live-phase]').dataset.phase, 'warn');
        assert.match(f.meta(), /\b1 error\b/);
        assert.match(f.rows().map(row => row.innerHTML).join(' '), /1 tool call · wait ended/);
    } finally { f.close(); }
});

// The summary names which of the errors it counted were waits (`wait_ended_invocation_ids`): that invocation's own
// late success retires its count on the evidence row and, under Done with warnings, on the compact line, in either
// order; the calls, the wait and the warning stay (the batch1 browser reload). Attempt 2 stands for a Resume whose
// trace carried the wait from attempt 1: its name retires it, not the attempt it started in.
for (const child of [false, true]) for (const attempt of [undefined, 2]) for (const missing of [false, true]) {
    test(`cold Chat retires the named wait its own settlement ended: child=${child}, attempt=${attempt}, missing wait=${missing}`, async () => {
        const id = child ? CHILD : TASK;
        const late = missing ? [['settled', 'ok']] : [['started'], ['wait_ended'], ['settled', 'ok']];
        const f = fixture([{ ...final, ...(child && kidLineage), ...(attempt && { task_attempt: attempt, ...warnedTimeout }),
            task_id: id, role: 'system', system_type: 'task_summary', text: 'Done', ts: TS, chat_id: 1, tool_calls: 3,
            tool_errors: 1, tool_call_counts: { read_file: 2, journal_write: 1 }, wait_ended_invocation_ids: ['real-i'],
            tool_evidence: { observations: [...journal(id, 'one', 'read_file', ['started'], ['settled', 'ok']),
                ...journal(id, 'two', 'read_file', ['started'], ['settled', 'ok']),
                ...journal(id, 'real-i', 'journal_write', ...late)] } }]);
        try {
            await f.instance.refreshHistory({ revision: 1 });
            if (child) f.card(id).querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
            const rows = f.rows(id).map(row => row.innerHTML).join(' ');
            assert.match(rows, /3 tool calls · wait ended/);
            assert.doesNotMatch(rows, /operation may still settle/);
            assert.doesNotMatch(rows, errorWords);
            if (attempt) assert.equal(f.card(id).querySelector('[data-live-phase]').dataset.phase, 'warn');
            assert.match(f.meta(id), /3 tool calls/);
            assert.doesNotMatch(f.meta(id), errorWords);
        } finally { f.close(); }
    });
}

// What the summary did not name as its own settled wait keeps its count on the row and the compact line.
for (const [name, named, observations, extra = []] of [
    ['a summary naming no wait (written before the name existed)', {},
        journal(TASK, 'w', 'journal_write', ['started'], ['wait_ended'], ['settled', 'ok'])],
    ['another attempt\'s settled wait beside its own other error', { wait_ended_invocation_ids: [] }, [
        ...journal(TASK, 'earlier', 'read_file', ['started'], ['wait_ended'], ['settled', 'ok']),
        ...journal(TASK, 'own', 'read_file', ['started'], ['settled', 'ok'])]],
    ['its named wait still unsettled while another settled', { wait_ended_invocation_ids: ['own'] }, [
        ...journal(TASK, 'earlier', 'read_file', ['started'], ['wait_ended'], ['settled', 'ok']),
        ...journal(TASK, 'own', 'journal_write', ['started'], ['wait_ended'])]],
    ['a name that is a member\'s own invocation', { wait_ended_invocation_ids: ['kid-call'] },
        journal(TASK, 'own', 'read_file', ['started'], ['settled', 'ok']),
        [{ ...kidLineage, task_id: CHILD, role: 'system', system_type: 'task_evidence', text: '', ts: TS, narration: false,
            tool_evidence: { observations: journal(CHILD, 'kid-call', 'read_file', ['started'], ['wait_ended'], ['settled', 'ok']) } }]],
    ['a separate admission error', { tool_errors: 2, wait_ended_invocation_ids: ['w'] },
        journal(TASK, 'w', 'journal_write', ['started'], ['wait_ended'], ['settled', 'ok'])],
    ['a late failure, counted once', { wait_ended_invocation_ids: ['w'] },
        journal(TASK, 'w', 'journal_write', ['started'], ['wait_ended'], ['settled', 'error'])],
]) test(`a numbered attempt keeps its recorded error: ${name}`, async () => {
    const f = fixture([...extra, { ...final, ...warnedTimeout, task_id: TASK, role: 'system', system_type: 'task_summary',
        text: 'Done', ts: TS, chat_id: 1, task_attempt: 1, tool_calls: 2, tool_errors: 1, ...named, tool_evidence: { observations } }]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.equal(f.card().querySelector('[data-live-phase]').dataset.phase, 'warn');
        assert.match(f.meta(), /\b1 error\b/);
        assert.match(f.rows().map(row => row.innerHTML).join(' '), /tool calls · 1 error\b/);
    } finally { f.close(); }
});

// Live, the same identity: the metrics name the counted wait, and its own settlement retires it before or after
// the ending (a late callback); a late failure keeps its one error. Attempt 2's Resume trace carried the wait from
// attempt 1, whose frames still say attempt 1.
for (const child of [false, true]) for (const late of [false, true]) for (const failed of [false, true]) {
    test(`live Chat retires a named wait only on its own success: child=${child}, ${late ? 'after' : 'before'} the ending, ${failed ? 'failure' : 'success'}`, () => {
        const f = fixture();
        const id = child ? CHILD : TASK;
        const lineage = child ? { ...kidLineage, task_id: TASK, subagent_role: 'researcher' } : {};
        try {
            if (child) f.emit('chat', { role: 'assistant', is_progress: true, content: 'Child working', subagent_event: 'scheduled', ...lineage });
            for (const invocation_id of ['one', 'two']) {
                f.log({ type: 'tool_call_started', task_id: id, task_attempt: 2, tool: 'read_file', invocation_id });
                f.log({ type: 'tool_call', task_id: id, task_attempt: 2, tool: 'read_file', invocation_id, status: 'ok', is_error: false });
            }
            const waited = { task_id: id, task_attempt: 1, tool: 'journal_write', invocation_id: 'w' };
            f.log({ type: 'tool_call_timeout', ...waited });
            const settle = () => f.log({ type: 'tool_call', ...waited, status: failed ? 'error' : 'ok', is_error: failed });
            if (!late) settle();
            f.log({ type: 'task_metrics_event', task_id: id, task_attempt: 2, tool_calls: 3, tool_errors: 1,
                tool_call_counts: { read_file: 2, journal_write: 1 }, wait_ended_invocation_ids: ['w'] });
            if (child) f.emit('chat', { role: 'assistant', is_progress: true, content: 'Child finished', subagent_event: 'completed_warn',
                task_attempt: 2, ...warnedTimeout, ...lineage });
            else f.log({ ...final, ...warnedTimeout, type: 'task_done', status: 'completed', task_attempt: 2, _is_direct_chat: true });
            if (late) {
                assert.match(f.meta(id), /\b1 error\b/, 'the counted wait stands until its own settlement');
                settle();
            }
            assert.equal(f.card(id).querySelector('[data-live-phase]').dataset.phase, 'warn', 'the host\'s warning stays');
            assert.equal((f.meta(id).match(errorWords) || [''])[0], failed ? '1 error' : '');
            assert.match(f.meta(id), /3 tool calls/);
            if (late || !failed) assert.doesNotMatch(f.rows(id).map(row => row.innerHTML).join(' '), /operation may still settle/);
            if (!child) return;  // a root's row is patched in place, which the stub cannot repaint; the unit cases above hold it
            f.card(id).querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
            const rows = f.rows(id).map(row => row.innerHTML).join(' ');
            assert.match(rows, /3 tool calls[^<]* · wait ended/);
            assert.equal((rows.match(errorWords) || [''])[0], failed ? '1 error' : '', 'a late failure counts once');
            assert.doesNotMatch(rows, /2 errors|operation may still settle/);
        } finally { f.close(); }
    });
}

for (const legacy of [false, true]) test(`Chat history keeps a known error when ${legacy ? 'legacy start' : 'partial replay'} lacks settlement`, async () => {
    const id = TASK;
    const evidence = legacy
        ? { observations: [], legacy: { calls: 1, errors: 0, unknown: true }, coverage: { complete: false } }
        : { observations: [{ key: `tool:${id}:partial`, tool: 'read_file', fact: 'started', status: 'unknown' }],
            legacy: { calls: 0, errors: 0 }, coverage: { complete: false } };
    const f = fixture([{ ...final, task_id: id, role: 'system', system_type: 'task_summary',
        content: '', text: '', ts: TS, chat_id: 1, _is_direct_chat: true,
        tool_calls: legacy ? 1 : 2, tool_errors: 1, routing_tool_calls: legacy ? 1 : 2,
        tool_evidence: evidence }]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.equal(f.historyReads(), 1);
        for (const reconnect of [false, true]) {
            if (reconnect) {
                f.emit('open', { previouslyConnected: true });
                await new Promise(setImmediate);
                assert.ok(f.historyReads() >= 2, 'the actual reconnect handler fetched history');
            }
            assert.ok(f.card(), 'an addressing-only row with a known error stays visible');
            assert.match(f.rows().map(row => row.innerHTML).join(' '), /1 error/);
            assert.doesNotMatch(f.meta(), /1 error/, 'under a Done chip the rows keep it, the compact line does not');
        }
    } finally { f.close(); }
});

test('terminal projection retires live calling without inventing settlement', () => {
    const record = {};
    noteToolCall(record, { key: 'interrupted', tool: 'read_file', fact: 'started', live: true });
    record.finished = true;
    const view = noteToolHostMetrics(record, {});
    assert.match(view.headline, /outcome unknown/);
    assert.equal(view.phase, 'result');
    assert.equal(record.toolFold.calls.get('interrupted').settlement, undefined);
});

test('replayed tool evidence on a latest accounting-wait checkpoint row still reaches the fold', async () => {
    const base = { key: `tool:${TASK}:before-wait`, tool: 'read_file', receipt: false, live: false };
    const f = fixture([
        { task_id: TASK, role: 'assistant', is_progress: true, content: 'Reading the file', ts: TS, chat_id: 1 },
        { task_id: TASK, role: 'system', is_progress: true, system_type: 'task_checkpoint', checkpoint_kind: 'usage_lock_wait',
            phase: 'entered', episode_id: 'wait-1', content: 'Waiting for accounting access', ts: '2026-09-15T12:00:05Z', chat_id: 1,
            tool_evidence: { observations: [{ ...base, fact: 'started', status: 'unknown' }, { ...base, fact: 'settled', status: 'ok' }] } },
    ]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const rows = f.rows().map(row => row.innerHTML).join(' ');
        assert.match(rows, /Waiting for accounting access/);
        assert.match(rows, /1 tool call/);
    } finally { f.close(); }
});

for (const kind of ['review', 'model-wait', 'model-wait-outcome', 'nested-review', 'lifecycle']) test(`reference carriers retain invocation evidence: ${kind}`, async () => {
    const base = { key: `tool:${TASK}:before-review`, tool: 'read_file', receipt: false, live: false };
    const produced = process.env.OURO_TEST_TOOL_HISTORY;
    const history = produced ? JSON.parse(readFileSync(produced, 'utf8')).messages : [
        { task_id: TASK, role: 'assistant', is_progress: true, content: 'Reading the file', ts: TS, chat_id: 1 },
        { task_id: TASK, role: 'system', is_progress: true, system_type: 'review_reference',
            surface: 'plan_review', presentation_owner_task_id: TASK, state_revision: 'plan-1',
            ts: '2026-09-15T12:00:05Z', chat_id: 1, tool_evidence: { observations: [
                { ...base, fact: 'started', status: 'unknown' }, { ...base, fact: 'wait_ended', status: 'unknown' },
                { ...base, fact: 'settled', status: 'ok' },
                { ...base, key: `tool:${TASK}:next`, fact: 'started', status: 'unknown' },
            ] } },
    ];
    const carrier = history.at(-1);
    const owner = kind === 'nested-review' ? 'review-owner' : TASK;
    if (kind.startsWith('model-wait')) Object.assign(carrier, wait({ is_progress: true }));
    if (kind === 'model-wait-outcome') carrier.outcome_axes = { execution: { status: 'ok' } };
    if (kind === 'lifecycle') {
        carrier.system_type = 'progress';
        carrier.progress_meta = { lifecycle: { kind: 'review', status: 'running', target: 'skill', job_id: 'job' } };
    }
    if (kind === 'nested-review') {
        carrier.system_type = 'progress';
        carrier.progress_meta = { review_reference: { surface: 'plan_review',
            presentation_owner_task_id: owner, state_revision: 'nested-plan' } };
    }
    const f = fixture(history, { task_id: owner, status: 'running', plan_review_state: {
        current_attempt: { fingerprint: 'plan-1', status: 'closed' }, waves_omitted: 0,
        waves: [{ request_fingerprint: 'plan-1', aggregate: 'GREEN', closed: true }],
    } });
    try {
        await f.instance.refreshHistory({ revision: 1 });
        await new Promise(setImmediate);
        for (const reconnect of [false, true]) {
            if (reconnect) { f.emit('open', { previouslyConnected: true }); await new Promise(setImmediate); }
            const rows = f.rows().map(row => row.innerHTML).join(' ');
            assert.match(rows, /2 tool calls.*wait ended.*outcome unknown/);
            assert.doesNotMatch(rows, /1 error|operation may still settle/);
            assert.equal(f.rows().filter(row => row.innerHTML.includes('2 tool calls')).length, 1);
            if (kind.startsWith('model-wait')) assert.equal(f.card().dataset.modelWaiting, '1');
            else if (kind !== 'lifecycle') assert.equal(f.card(owner).querySelector('[data-live-review-summary]')?.textContent, 'Reviews 1');
            if (owner !== TASK) assert.doesNotMatch(f.rows(owner).map(row => row.innerHTML).join(' '), /tool calls/);
        }
        assert.ok(f.historyReads() >= 2, 'the real reconnect handler refetched history');
        f.emit('chat', carrier);
        f.log({ ...carrier, type: carrier.system_type });
        assert.equal(f.rows().filter(row => row.innerHTML.includes('2 tool calls')).length, 1);
    } finally { f.close(); }
});

test('root and child narration and a child final report keep exact row addresses live and on reload; synthetic, tool, and stale rows stay unstamped', async () => {
    const lineage = {
        delegation_role: 'subagent', parent_task_id: TASK, root_task_id: TASK,
        subagent_task_id: CHILD, subagent_role: 'worker',
    };
    const rootProgress = {
        task_id: TASK, role: 'assistant', is_progress: true, narration: true,
        content: 'Coordinating.', text: 'Coordinating.', ts: TS, row_address: 'row:1@t0#root00000000',
    };
    const narr1 = {
        ...lineage, task_id: CHILD, role: 'assistant', is_progress: true, narration: true,
        subagent_event: 'progress', content: 'First child narration.', text: 'First child narration.',
        ts: '2026-09-15T12:00:02Z', row_address: 'row:1@t1#narr00000001',
    };
    const narr2 = {
        ...lineage, task_id: CHILD, role: 'assistant', is_progress: true, narration: true,
        subagent_event: 'progress', content: 'Second child narration.', text: 'Second child narration.',
        ts: '2026-09-15T12:00:04Z', row_address: 'row:1@t2#narr00000002',
    };
    const sysLine = {
        ...lineage, task_id: CHILD, role: 'system', system_type: 'host_progress',
        card_row: 'timeline', card_row_id: 'sys-1', card_row_revision: 1,
        content: 'Host warning on child.', text: 'Host warning on child.',
        ts: '2026-09-15T12:00:05Z', row_address: 'row:1@t4#syst00000004',
    };
    const childFinal = {
        ...lineage, task_id: CHILD, role: 'assistant', is_progress: false,
        content: 'Final child report.', text: 'Final child report.', task_terminal_status: 'completed',
        ts: '2026-09-15T12:00:06Z', row_address: 'row:1@t3#rprt00000003',
    };

    const directRows = (f, id = TASK) => f.card(id).querySelector('[data-live-timeline]').children
        .filter((row) => row.classList?.contains('chat-live-line'));
    const open = (history) => fixture(history, undefined, 1, { timelineText: true });

    const live = open();
    try {
        live.census(managed());
        live.emit('chat', rootProgress);
        live.emit('chat', { ...lineage, task_id: CHILD, role: 'system', is_progress: true,
            subagent_event: 'scheduled', content: 'Scheduled worker', ts: '2026-09-15T12:00:01Z', row_address: 'row:1@t1#life00000001' });
        live.emit('chat', narr1);
        live.emit('chat', narr2);
        live.log({ type: 'tool_call_started', task_id: CHILD, tool: 'read_file', tool_call_id: 'k1' });
        live.log({ type: 'tool_call_finished', task_id: CHILD, tool: 'read_file', tool_call_id: 'k1', duration_sec: 0.2 });
        live.emit('chat', sysLine);
        live.emit('chat', childFinal);
        live.card(CHILD).querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        const rootLine = directRows(live).find((row) => /Coordinating\./.test(row.textContent));
        // The root's own saved words are quoted by their own address, never the card's.
        assert.equal(rootLine?.dataset.rowAddress, rootProgress.row_address);
        assert.equal(rootLine?.dataset.workReplyRow, 'assistant');
        const rows = live.rows(CHILD);
        const byAddr = (addr) => rows.find((row) => row.dataset.rowAddress === addr);
        assert.equal(byAddr(narr1.row_address)?.dataset.workReplyRow, 'assistant', 'both saved lines keep separate Reply targets');
        assert.equal(byAddr(narr2.row_address)?.dataset.workReplyRow, 'assistant');
        assert.equal(byAddr(narr2.row_address)?.dataset.rowWords, undefined);
        assert.equal(byAddr(childFinal.row_address)?.dataset.workReplyRow, 'assistant');
        assert.equal(byAddr(childFinal.row_address)?.dataset.rowWords, undefined);
        assert.equal(byAddr(sysLine.row_address)?.dataset.workReplyRow, 'system');
        assert.equal(byAddr('row:1@t1#life00000001'), undefined, 'synthetic lifecycle rows stay unstamped');
        const toolRow = rows.find((row) => /1 tool call/.test(row.textContent));
        assert.ok(toolRow && toolRow.dataset.rowAddress === undefined && toolRow.dataset.workReplyRow === undefined);
    } finally { live.close(); }

    // Unsaved updates replace only the unsaved slot, never a saved source or its Reply target.
    const cleared = open();
    try {
        cleared.census(managed());
        cleared.emit('chat', rootProgress);
        cleared.emit('chat', narr1);
        cleared.emit('chat', { ...narr1, content: 'Temporary note.', text: 'Temporary note.',
            ts: '2026-09-15T12:00:03Z', row_address: '' });
        cleared.card(CHILD).querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        const oldRows = cleared.rows(CHILD), [saved, unsaved] = oldRows;
        assert.equal(oldRows.length, 2);
        assert.equal(saved.dataset.rowAddress, narr1.row_address);
        assert.match(saved.textContent, /First child narration\./);
        assert.match(unsaved.textContent, /Temporary note\./);
        cleared.emit('chat', { ...narr2, content: 'Unsaved newer note.', text: 'Unsaved newer note.', row_address: '' });
        const rows = cleared.rows(CHILD);
        assert.equal(rows.length, 2);
        assert.equal(rows[0], saved, 'the already mounted source stays in place');
        assert.equal(saved.dataset.rowAddress, narr1.row_address);
        assert.equal(saved.dataset.workReplyRow, 'assistant');
        assert.match(saved.textContent, /First child narration\./);
        assert.equal(rows[1], unsaved, 'the second unsaved note reuses only the unsaved slot');
        assert.match(unsaved.textContent, /Unsaved newer note\./);
        assert.doesNotMatch(unsaved.textContent, /Temporary note\./);
        assert.equal(unsaved.dataset.rowAddress, undefined);
        assert.equal(unsaved.dataset.workReplyRow, undefined);
    } finally { cleared.close(); }

    const replay = open([
        { ...rootProgress, history_id: 'progress:1', history_position: { source: 'progress', offset: 1 } },
        { ...narr1, history_id: 'progress:2', history_position: { source: 'progress', offset: 2 } },
        { ...narr2, history_id: 'progress:3', history_position: { source: 'progress', offset: 3 } },
        { ...sysLine, history_id: 'progress:4', history_position: { source: 'progress', offset: 4 } },
        { ...childFinal, history_id: 'chat:5', history_position: { source: 'chat', offset: 5 } },
        toolCarrier({ observations: [{ key: 'one', tool: 'read_file', fact: 'settled', status: 'ok' }] }, {
            ...lineage, task_id: CHILD, ts: '2026-09-15T12:00:07Z',
            history_id: 'chat:6', history_position: { source: 'chat', offset: 6 },
        }),
    ]);
    try {
        await replay.instance.refreshHistory({ revision: 1 });
        replay.card(CHILD).querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        const rootLine = directRows(replay).find((row) => /Coordinating\./.test(row.textContent));
        assert.equal(rootLine?.dataset.rowAddress, rootProgress.row_address);
        assert.equal(rootLine?.dataset.workReplyRow, 'assistant');
        const rows = replay.rows(CHILD);
        const byAddr = (addr) => rows.find((row) => row.dataset.rowAddress === addr);
        assert.equal(byAddr(narr1.row_address)?.dataset.workReplyRow, 'assistant');
        assert.equal(byAddr(narr2.row_address)?.dataset.workReplyRow, 'assistant');
        assert.equal(byAddr(sysLine.row_address)?.dataset.workReplyRow, 'system');
        assert.equal(byAddr(childFinal.row_address)?.dataset.workReplyRow, 'assistant');
        const toolRow = rows.find((row) => /1 tool call/.test(row.textContent));
        assert.ok(toolRow && toolRow.dataset.rowAddress === undefined);
    } finally { replay.close(); }

    // Older history rows must not attach their stale address onto newer evolving text.
    const evolving = { items: [{ dedupeKey: 'subagent-result:c1', phase: 'done', headline: 'worker',
        body: 'Newer report', fullBody: 'Newer report', sourceTs: '2026-09-15T12:00:10Z', ts: '12:00', lineKey: 'r1' }] };
    mergeHistoricalTimelineItem(evolving, { dedupeKey: 'subagent-result:c1', terminal: true, phase: 'done',
        headline: 'worker', body: 'Older report', replyAddress: 'row:1@old#1', replyRole: 'assistant' },
        { history_id: 'chat:1', ts: '2026-09-15T12:00:05Z', history_position: { source: 'chat', offset: 1 } }, '12:00');
    assert.equal(evolving.items[0].replyAddress, undefined);
});

// #5771 R2: the count is told of every attempt, whichever word comes first. The newest attempt it was told of is the
// producer's high-water mark: it moves the retry boundary once, rests the calls an earlier attempt numbered and bars
// their later starts, and a whole read asked since that mark proves an exact count, a zero included.
const c14 = { key: `tool:${TASK}:host-c14`, tool: 'web_search', fact: 'settled', status: 'ok' };
test('a retry whose call comes before its start says a minimum at once; a whole read since is exact, and the late start keeps it', async () => {
    const history = [toolCarrier({ observations: allCalls.slice(0, 12), legacy: { calls: 0 }, coverage: wholeRead })];
    const f = fixture(history, undefined, 1, { timelineText: true });
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 12 });
        await f.instance.refreshHistory({ revision: 1 });
        assert.match(f.meta(), exactly(12));
        assert.match(foldedTitle(f), exactly(12));
        // The second attempt's start and its first call (c13) are missed: its next call is the first word of it.
        f.log({ type: 'tool_call_started', tool: 'web_search', tool_call_id: 'c14', task_attempt: 2 });
        assert.match(f.meta(), /≥13 tool calls/, 'the read that counted twelve predates the second attempt');
        assert.match(foldedTitle(f), /≥13 tool calls/, 'one count in both projections');
        history[0] = toolCarrier({ observations: [...allCalls.slice(0, 13), c14], legacy: { calls: 0 }, coverage: wholeRead },
            { ts: '2026-09-15T12:00:09Z' });
        await f.instance.refreshHistory({ revision: 2 });
        assert.match(f.meta(), exactly(14), 'a whole read asked after the second attempt showed itself counts both');
        assert.match(foldedTitle(f), exactly(14));
        f.log({ type: 'task_started', task_attempt: 2 });
        assert.match(f.meta(), exactly(14), 'the late start is no new retry: the read since still proves the count');
        assert.match(foldedTitle(f), exactly(14));
    } finally { f.close(); }
});

test('a whole read asked before a retry\'s first call adds its calls, not its certainty, landing before or after the start', async () => {
    for (const late of [false, true]) {
        const dom = { timelineText: true };
        const f = fixture([toolCarrier({ observations: allCalls.slice(0, 12), legacy: { calls: 0 }, coverage: wholeRead })],
            undefined, 1, dom);
        try {
            f.log({ type: 'task_started', task_attempt: 1 });
            let open;
            dom.historyGate = new Promise(resolve => { open = resolve; });
            const read = f.instance.refreshHistory({ revision: 1 });
            await new Promise(setImmediate);  // asked, its order taken, before the second attempt showed itself
            f.log({ type: 'tool_call_started', tool: 'web_search', tool_call_id: 'c14', task_attempt: 2 });
            if (late) f.log({ type: 'task_started', task_attempt: 2 });
            open();
            await read;
            const when = late ? 'answered after the start' : 'answered before the start';
            assert.match(f.meta(), /≥13 tool calls/, when);
            assert.match(foldedTitle(f), /≥13 tool calls/, when);
            if (!late) {
                f.log({ type: 'task_started', task_attempt: 2 });
                assert.match(f.meta(), /≥13 tool calls/, 'the start that heals the missed one proves nothing either');
            }
        } finally { f.close(); }
    }
});

test('a cold card whose first numbered word is a later attempt\'s call says a minimum on both faces', async () => {
    const f = fixture([toolCarrier({ observations: allCalls.slice(0, 12), legacy: { calls: 0 }, coverage: wholeRead })],
        undefined, 1, { timelineText: true });
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.match(f.meta(), exactly(12), 'a whole read of a card that knows no attempt yet');
        f.log({ type: 'tool_call_started', tool: 'web_search', tool_call_id: 'c13', task_attempt: 2 });
        assert.match(f.meta(), /≥13 tool calls/, 'a second attempt\'s call proves the journal ran on after that read');
        assert.match(foldedTitle(f), /≥13 tool calls/);
    } finally { f.close(); }
});

test('an attempt-zero fact after attempt one was selected unproves a whole read taken before it', () => {
    for (const late of ['metric', 'call']) for (const lane of [{}, { _is_direct_chat: true }]) {
        const name = late + (lane._is_direct_chat ? ', its direct lane learned with it' : '');
        const record = { groupId: TASK, items: [] };
        selectCardAttempt(record, 1);
        // A read dispatched now (api_client.js `readOrder`); the facts below come after it.
        const read = toolCarrier({ observations: allCalls.slice(0, 12), coverage: wholeRead });
        upsertToolFoldRow(record, foldCardMetrics(record, read, cardMetricFacts(read, nextRevisionOrder())).summary, '12:00:00', TS);
        assert.deepEqual([record.toolCalls, record.toolCallsAtLeast, record.items[0].headline], [12, null, '12 tool calls'], name);
        if (late === 'metric') {
            const metric = { task_id: TASK, type: 'task_metrics_event', task_attempt: 0, tool_calls: 12, ...lane };
            foldCardMetrics(record, metric, cardMetricFacts(metric));
            assert.deepEqual([record.toolCallsAtLeast, record.items[0].headline], [12, '≥12 tool calls'], name);
        } else {
            const view = applyToolObservation(record,
                frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'z0', task_attempt: 0, ...lane }).toolCall);
            assert.deepEqual([record.toolCallsAtLeast, view.headline], [13, '≥13 tool calls · outcome unknown'], name);
        }
        assert.equal(record.cardAttempt, 1, `${name}: an earlier attempt's fact selects nothing`);
    }
});

test('a read whose own call names a newer attempt still proves the count it read whole: it never fences itself out', () => {
    const record = { groupId: TASK, items: [] };
    selectCardAttempt(record, 1);
    const read = toolCarrier({ observations: [allCalls[0], allCalls[1], { ...allCalls[2], attempt: 2 }], coverage: wholeRead });
    upsertToolFoldRow(record, foldCardMetrics(record, read, cardMetricFacts(read, nextRevisionOrder())).summary, '12:00:00', TS);
    assert.deepEqual([record.toolsAttempt, record.toolsRetried], [2, true], 'the read showed the retry');
    assert.deepEqual([record.toolCalls, record.toolCallsAtLeast, record.items[0].headline], [3, null, '3 tool calls'],
        'its retry boundary is its own dispatch, so its whole coverage stands');
});

test('an attempt whose own counts prove a call beyond its receipts is content, though that call\'s frame never came', () => {
    const record = { groupId: TASK };
    selectCardAttempt(record, 1);
    applyToolObservation(record, frame('tool_call_finished', TASK, { tool: 'tell_task', routing_action: 'tell_task',
        tool_call_id: 't1', task_attempt: 1, duration_sec: 0.2 }).toolCall);
    assert.equal(noteToolHostMetrics(record, { calls: 1, errors: 0, routing: 1, completion: 0 }).receipt, true,
        'an attempt that only addressed work is a receipt');
    selectCardAttempt(record, 2);  // its read_file frame is missed
    const view = noteToolHostMetrics(record, { calls: 1, errors: 0, routing: 0, completion: 0 });
    assert.deepEqual([view.receipt, view.headline], [false, '≥1 tool call'],
        'both addressing counts stated short of the total prove a call that was work');
    for (const host of [{ calls: 1, routing: 1 }, { calls: 1, routing: 1, completion: 0 }, { calls: 1 }]) {
        const kept = {};
        noteToolCall(kept, { key: 'p1', status: 'ok', receipt: true, tool: 'tell_task' });
        assert.equal(noteToolHostMetrics(kept, host).receipt, true, `${JSON.stringify(host)}: an omitted count proves nothing`);
    }
});

test('a retried direct turn whose second attempt counts a call that was no receipt keeps its block', () => {
    const f = fixture();
    try {
        f.census(direct());
        const tell = { tool: 'tell_task', routing_action: 'tell_task', tool_call_id: 't1', task_attempt: 0, _is_direct_chat: true };
        f.log({ type: 'tool_call_started', ...tell });
        f.log({ type: 'tool_call_finished', ...tell, duration_sec: 0.2 });
        f.log({ type: 'task_metrics_event', task_attempt: 0, tool_calls: 1, tool_errors: 0, routing_tool_calls: 1,
            completion_tool_calls: 0, _is_direct_chat: true });
        assert.equal(f.card(), null, 'a turn that only addressed work keeps no block');
        f.log({ type: 'task_started', task_attempt: 1, direct_chat: true });
        f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 1, tool_errors: 0, routing_tool_calls: 0,
            completion_tool_calls: 0, _is_direct_chat: true });
        assert.ok(f.card(), 'its one call was work: the read_file frame it never sent is still content');
    } finally { f.close(); }
});

test('a total that lags behind the calls running keeps the row calling; an error still leads, and a finished card calls no more', () => {
    const running = () => {
        const record = { groupId: TASK };
        selectCardAttempt(record, 1);
        for (const id of ['l1', 'l2']) applyToolObservation(record,
            frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: id, task_attempt: 1 }).toolCall);
        return record;
    };
    const record = running();
    assert.equal(noteToolHostMetrics(record, { calls: 1, errors: 0 }).phase, 'calling', 'a total sent while two calls ran');
    assert.equal(noteToolHostMetrics(running(), { calls: 1, errors: 1 }).phase, 'warn');
    record.finished = true;
    assert.equal(noteToolHostMetrics(record, {}).phase, 'result', 'the ending rests every call');
    applyToolObservation(record, frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'l1', task_attempt: 1 }).toolCall);
    assert.equal(toolEvidenceView(record.toolFold).phase, 'result', 'a repeated start cannot revive it');
});

test('a later attempt\'s call rests the calls an earlier one numbered, before any selection: none says calling again', () => {
    const record = { groupId: TASK, controlEpisode: { retained: true } };
    selectCardAttempt(record, 1);
    const call = (type, id, attempt, extra = {}) => applyToolObservation(record,
        frame(type, TASK, { tool: 'read_file', tool_call_id: id, task_attempt: attempt, ...extra }).toolCall);
    const status = id => record.toolFold.calls.get(`tool:${TASK}:host-${id}`).status;
    call('tool_call_started', 'h1', 1);
    call('tool_call_started', 'h2', 2);
    assert.equal(status('h1'), 'unknown', 'the newer attempt supersedes the call the earlier one was making');
    assert.equal(call('tool_call_finished', 'h2', 2, { duration_sec: 0.1 }).phase, 'result', 'nothing earlier says calling again');
    call('tool_call_started', 'h1', 1);  // its start repeated late
    call('tool_call_started', 'h3', 1);  // a start of the earlier attempt after the newer one ran
    assert.deepEqual([status('h1'), status('h3'), toolEvidenceView(record.toolFold).phase], ['unknown', 'unknown', 'result']);
    assert.deepEqual([record.cardAttempt, record.controlEpisode], [1, { retained: true }], 'a call selects no attempt or control');
    call('tool_call_timeout', 'h3', 1);
    call('tool_call_finished', 'h1', 1, { duration_sec: 2 });
    assert.deepEqual([status('h1'), status('h3')], ['ok', 'wait_ended'], 'a late wait and a late outcome still fold');
});

test('a first selection or adoption of a later attempt rests the calls an earlier one numbered, and only those', () => {
    for (const [name, tell] of [['selected first', selectCardAttempt], ['adopted', adoptCardAttempt]]) {
        const record = { groupId: TASK, items: [] };
        const start = (id, attempt) => applyToolObservation(record, frame('tool_call_started', TASK,
            { tool: 'read_file', tool_call_id: id, ...(attempt != null && { task_attempt: attempt }) }).toolCall);
        const status = id => record.toolFold.calls.get(`tool:${TASK}:host-${id}`).status;
        start('f1', 1);
        start('u1');
        tell(record, 2);
        assert.deepEqual([status('f1'), status('u1')], ['unknown', 'calling'], `${name}: an unnumbered call may be its own`);
        applyToolObservation(record, frame('tool_call_timeout', TASK, { tool: 'read_file', tool_call_id: 'f1', task_attempt: 1 }).toolCall);
        assert.equal(status('f1'), 'wait_ended', `${name}: its late wait still folds`);
    }
});

test('a retry can prove its zero on the first whole read, even without a prior gap row', async () => {
    const history = [];
    const f = fixture(history, undefined, 1, { timelineText: true });
    try {
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Reading the source.' });
        f.log({ type: 'task_started', task_attempt: 2 });
        f.log({ type: 'task_metrics_event', task_attempt: 2, tool_calls: 0, rounds: 1 });
        const zero = /<dt>Tool calls<\/dt><dd>0/;
        assert.doesNotMatch(f.facts(TASK), zero);
        history.push(toolCarrier({ observations: [], coverage: { ...wholeRead, matched: 0, shown: 0 } },
            { task_attempt: 2, ts: '2026-09-15T12:00:09Z' }));
        await f.instance.refreshHistory({ revision: 1 });
        assert.match(f.facts(TASK), zero);
        assert.equal(f.rows(TASK).some(row => /tool call|Tool history/.test(row.textContent)), false);
    } finally { f.close(); }
});

test('a previous attempt total cannot settle a new live call before the retry selection', () => {
    const record = { groupId: TASK, items: [] };
    selectCardAttempt(record, 1);
    noteToolHostMetrics(record, { calls: 12, errors: 0 });
    const next = frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'next', task_attempt: 2 });
    assert.equal(applyToolObservation(record, next.toolCall).phase, 'calling');
    assert.equal(record.cardAttempt, 1);
});

test('a retry\'s explicit zero stays hidden until a whole read since proves it: the gap row leaves, Details or Supervision say it', async () => {
    for (const session of [false, true]) {
        const id = session ? CHILD : TASK;
        const history = [];
        const f = fixture(history, undefined, 1, { timelineText: true });
        try {
            if (session) {
                f.census(managed());
                f.emit('chat', childNote({ content: 'Reading the source.', model: 'coordinator', executor_route: 'claude' }));
            } else {
                f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Reading the source.' });
            }
            const log = row => f.log({ task_id: id, ...row });
            const zero = session ? /<dt>Supervision<\/dt><dd>1 round · 0 tool calls/ : /<dt>Tool calls<\/dt><dd>0/;
            const titles = () => f.rows(id).map(node => node.querySelector('.chat-live-line-title')?.textContent || '');
            const toolRows = () => titles().filter(words => /tool call|Tool history/.test(words));
            const read = async (coverage, revision) => {
                history.splice(0, history.length, toolCarrier({ observations: [], coverage },
                    { task_id: id, task_attempt: 2, ts: `2026-09-15T12:00:0${revision}Z`, ...(session && kidLineage) }));
                await f.instance.refreshHistory({ revision });
                await new Promise(setImmediate);
            };
            log({ type: 'task_started', task_attempt: 1 });
            log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 0, rounds: 1 });
            assert.match(f.facts(id), zero);
            log({ type: 'task_started', task_attempt: 2 });
            log({ type: 'task_metrics_event', task_attempt: 2, tool_calls: 0, rounds: 1 });
            assert.doesNotMatch(f.facts(id), /<dt>Tool calls<\/dt><dd>0|0 tool calls/, 'the retry leaves the zero unproven');
            if (session) f.card(id).querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
            assert.deepEqual(toolRows(), [], 'an unproven zero draws no row');
            await read({ ...wholeRead, matched: 0, shown: 0, gaps: ['unreadable_source'] }, 1);
            assert.deepEqual(toolRows(), ['Tool history incomplete'], 'a failed read says its gap');
            await read({ ...wholeRead, matched: 0, shown: 0 }, 2);
            assert.deepEqual(toolRows(), [], 'the whole read since the retry heals the gap and draws no zero');
            assert.match(f.facts(id), zero, 'the proven zero is a fact of the card');
            if (!session) {
                f.log({ ...final, type: 'task_done', status: 'completed', task_attempt: 2, tool_calls: 0, rounds: 1 });
                assert.deepEqual(toolRows(), [], 'the ending draws no zero row either');
                assert.match(f.facts(id), zero);
            }
        } finally { f.close(); }
    }
});

test('a lane learned late repaints only a count it changes, and says whether it did', () => {
    const { noteCardLane } = settledCard;
    assert.equal(typeof noteCardLane, 'function');
    let writes = 0, painted = 0;
    const write = fn => { writes++; fn(); };
    const empty = { groupId: TASK, items: [], write };
    selectCardAttempt(empty, 1);
    assert.deepEqual([noteCardLane(empty, 1), writes], [false, 0], 'no count on the card: nothing to repaint');
    // An explicit zero of attempt one without a fold: the lane makes that attempt a retry, so the zero leaves Details.
    const zero = { groupId: TASK, items: [], write, paintMeta: () => { painted++; } };
    selectCardAttempt(zero, 1);
    const metric = { task_id: TASK, type: 'task_metrics_event', task_attempt: 1, tool_calls: 0 };
    foldCardMetrics(zero, metric, cardMetricFacts(metric));
    assert.deepEqual([zero.toolFold, zero.attemptMetrics.toolCalls], [undefined, 0]);
    assert.deepEqual([noteCardLane(zero, 1), writes, painted, zero.toolsRetried], [true, 1, 1, true]);
    assert.deepEqual([noteCardLane(zero, 1), noteCardLane(zero, 0), writes], [false, false, 1], 'a known lane and attempt return at once');
    // A known lane naming a newer attempt moves the boundary: a whole read before it no longer proves the count.
    const known = { groupId: TASK, items: [], write };
    selectCardAttempt(known, 1, 1);
    noteCardLane(known, 1, 2);
    const read = toolCarrier({ observations: allCalls.slice(0, 3), coverage: wholeRead });
    upsertToolFoldRow(known, foldCardMetrics(known, read, cardMetricFacts(read, 3)).summary, '12:00:00', TS);
    assert.deepEqual([known.toolCallsAtLeast, known.items[0].headline], [null, '3 tool calls']);
    assert.equal(noteCardLane(known, 2, 4), true);
    assert.deepEqual([known.toolCallsAtLeast, known.items[0].headline], [3, '≥3 tool calls']);
    const before = writes;
    assert.deepEqual([noteCardLane(known, 2, 5), writes], [false, before], 'the same attempt again changes nothing');
    // The first lane learned after a whole read: the attempt it assumed was the first is a retry, so the read proves no count.
    const assumed = { groupId: TASK, items: [], write };
    selectCardAttempt(assumed, 1);
    const whole = toolCarrier({ observations: allCalls.slice(0, 2), coverage: wholeRead });
    upsertToolFoldRow(assumed, foldCardMetrics(assumed, whole, cardMetricFacts(whole, nextRevisionOrder())).summary, '12:00:00', TS);
    assert.equal(assumed.items[0].headline, '2 tool calls');
    assert.deepEqual([noteCardLane(assumed, 1), assumed.toolCallsAtLeast, assumed.items[0].headline], [true, 2, '≥2 tool calls']);
});

test('a recycled card keeps no attempt high-water mark or census count from the cycle before it', () => {
    const record = { portalCalls: 9 };
    applyToolObservation(record, { key: 'a', status: 'calling', receipt: false, tool: 'read_file', attempt: 3, live: true });
    assert.equal(record.toolsAttempt, 3);
    clearStickyCardState(record);
    assert.deepEqual([record.toolsAttempt, record.portalCalls], [undefined, undefined]);
    applyToolObservation(record, { key: 'b', status: 'calling', receipt: false, tool: 'read_file', attempt: 1, live: true });
    const view = toolEvidenceView(record.toolFold);
    assert.deepEqual([view.phase, view.atLeast, record.toolsRetried], ['calling', false, null],
        'the new cycle\'s first attempt runs and is no retry');
});

// A gap in which the room may have missed frames (settled_card.js noteCardGap: a reconnect, a return to a room left
// unheld, a hold that shed frames) keeps the calls, reads and row it had; the count is a known minimum on both faces
// until fresh proof covers it: a whole read dispatched since, or within one attempt a live total that counts every call
// seen. A stale, failed or only globally bounded read, a saved row's total that a read sent since replays, a lower total
// or one kept from before is no proof.
test('a missed-frame gap keeps a count a minimum in its row until a whole read or a covering live total', () => {
    const { noteCardGap } = settledCard;
    const card = (attempt = 1) => {
        const record = { groupId: TASK, items: [], write: fn => fn() };
        selectCardAttempt(record, attempt, nextRevisionOrder());
        return record;
    };
    const fold = (record, row, order) => {
        const { summary } = foldCardMetrics(record, row, cardMetricFacts(row, order));
        if (summary) upsertToolFoldRow(record, summary, '12:00:00', TS);
    };
    const read = (record, n, coverage = wholeRead, order = nextRevisionOrder()) => fold(record, toolCarrier(
        { observations: allCalls.slice(0, n), legacy: { calls: 0 }, coverage }, { task_attempt: record.cardAttempt }), order);
    const total = (record, n, order) => fold(record, { task_id: TASK, type: 'task_metrics_event', task_attempt: record.cardAttempt, tool_calls: n }, order);
    const said = record => [record.items[0]?.headline, record.toolCallsAtLeast];
    const globally = { ...wholeRead, archives: 3, archives_available: 5, archives_bounded: true };

    // One attempt, a whole read and the host's total of 3: exact, until frames may have gone missing.
    const one = card();
    read(one, 3); total(one, 3);
    const row = one.items[0];
    assert.deepEqual(said(one), ['3 tool calls', null]);
    assert.equal(noteCardGap(one), true);
    assert.deepEqual(said(one), ['≥3 tool calls', 3], 'the same count, a known minimum on the line and the row');
    assert.equal(one.items[0], row, 'in the same row');
    read(one, 3, globally);
    assert.deepEqual(said(one), ['≥3 tool calls', 3], 'a window bounded only by other work since proves nothing new');
    total(one, 2);
    assert.deepEqual(said(one), ['≥3 tool calls', 3], 'a lower total since dates nothing');
    total(one, 3, nextRevisionOrder());
    assert.deepEqual(said(one), ['≥3 tool calls', 3], 'a read sent since replays saved rows, whose totals may predate the gap');
    read(one, 3, { ...wholeRead, gaps: ['logs/tools.jsonl'] });
    assert.deepEqual(said(one), ['≥3 tool calls', 3]);
    assert.match(one.items[0].fullBody, /^Invocation evidence is incomplete\./);
    total(one, 3);
    assert.deepEqual(said(one), ['3 tool calls', null], 'a live total that counts every call seen proves it');
    assert.equal(one.items[0], row);

    // A read sent before the gap and answered after it adds its calls, not its certainty; a whole read sent since proves.
    const stale = card();
    read(stale, 2);
    const before = nextRevisionOrder();
    noteCardGap(stale);
    read(stale, 3, wholeRead, before);
    assert.deepEqual(said(stale), ['≥3 tool calls', 3], 'an old whole read never asserts the total after a gap');
    read(stale, 3);
    assert.deepEqual(said(stale), ['3 tool calls', null]);

    // After a retry one attempt's total covers no journal: only a whole read sent since proves the count again.
    const retried = card(2);
    read(retried, 3);
    assert.deepEqual(said(retried), ['3 tool calls', null]);
    noteCardGap(retried);
    total(retried, 3);
    assert.deepEqual(said(retried), ['≥3 tool calls', 3]);
    read(retried, 3);
    assert.deepEqual(said(retried), ['3 tool calls', null]);

    // A zero Details stated leaves it at the gap, and a whole read since proves it again; no row either way.
    const zero = card();
    total(zero, 0);
    assert.equal(zero.attemptMetrics.toolCalls, 0);
    assert.equal(noteCardGap(zero), true);
    assert.deepEqual([toolEvidenceView(zero.toolFold).displayCount, zero.toolCalls, zero.items.length], [null, null, 0]);
    read(zero, 0);
    assert.deepEqual([zero.toolCalls, zero.toolCallsAtLeast, zero.items.length], [0, null, 0]);

    // Paid once: calls after the proof arrive live, so a later start keeps the count exact. A child's frames can go
    // missing too.
    const paid = card();
    read(paid, 3); total(paid, 3);
    noteCardGap(paid);
    total(paid, 3);
    applyToolObservation(paid, frame('tool_call_started', TASK, { tool: 'read_file', tool_call_id: 'c4', task_attempt: 1 }).toolCall);
    assert.deepEqual([toolEvidenceView(paid.toolFold).headline, paid.toolCallsAtLeast], ['4 tool calls', null]);
    const kid = Object.assign(card(), { isSubagent: true });
    read(kid, 2);
    assert.deepEqual([noteCardGap(kid), said(kid)], [true, ['≥2 tool calls', 2]]);

    // A finished card's count stands; a portal says its census's.
    const done = card(), portal = card();
    read(done, 2); read(portal, 2);
    done.finished = true;
    portal.root = { dataset: { portal: '1' } };
    assert.deepEqual([noteCardGap(done), noteCardGap(portal), said(done), said(portal)],
        [false, false, ['2 tool calls', null], ['2 tool calls', null]]);
});

// A host total settles only the calls it can be counting (tool_evidence.js `lagging`): with one attempt seen, or its
// attempt unknown, every execution, the journal's unnumbered ones included; a total of an unknown attempt settles no
// numbered start. A later start stays `calling` until its own settlement or a total that counts it.
test('a start after the settled history a total counted stays calling until it settles or a total counts it', () => {
    const call = (record, type, id, attempt) => applyToolObservation(record,
        frame(type, TASK, { tool: 'read_file', tool_call_id: id, ...(attempt == null ? {} : { task_attempt: attempt }) }).toolCall);
    const start = (record, id, attempt) => call(record, 'tool_call_started', id, attempt);
    // The selected attempt's total over its journal: c1 settled and counted, unnumbered as the journal keeps it.
    const numbered = { groupId: TASK, items: [] };
    selectCardAttempt(numbered, 1, nextRevisionOrder());
    noteToolHostMetrics(numbered, { calls: 1, evidence: { observations: [allCalls[0]] } });
    assert.equal(start(numbered, 'c2', 1).phase, 'calling');
    assert.equal(noteToolHostMetrics(numbered, { calls: 2 }).phase, 'result', 'a total that counts it settles it');
    // A total stated before the card knew its attempt, then a later attempt's start.
    for (const adopt of [false, true]) {
        const unknown = { groupId: TASK, items: [] };
        noteToolHostMetrics(unknown, { calls: 12 });
        if (adopt) adoptCardAttempt(unknown, 2, nextRevisionOrder());
        assert.equal(start(unknown, 'c2', 2).phase, 'calling', adopt ? 'adopted after the total' : 'no attempt known');
        assert.equal(call(unknown, 'tool_call_finished', 'c2', 2).phase, 'result', 'its own settlement settles it');
    }
    // An unnumbered total over the settled journal, then an unnumbered start: the total lags it, so it is calling.
    const history = { groupId: TASK, items: [] };
    noteToolHostMetrics(history, { calls: 2, evidence: { observations: allCalls.slice(0, 2) } });
    assert.equal(start(history, 'c3').phase, 'calling');
});

// A reconnect may have dropped frames: an earlier whole read and the calls seen live no longer prove the count. From
// the reconnect to a whole read sent since, it is a known minimum on both faces, a missed call and the next live start
// included, in the same row (R3 item 1, #5771).
test('a reconnect keeps the count a minimum through a held read and a missed call, then the read sent since proves it', async () => {
    const dom = { timelineText: true };
    const carrier = n => toolCarrier({ observations: allCalls.slice(0, n), legacy: { calls: 0 }, coverage: wholeRead }, { task_attempt: 1 });
    const history = [carrier(2)];
    const f = fixture(history, undefined, 1, dom);
    try {
        f.log({ type: 'task_started', task_attempt: 1 });
        await f.instance.refreshHistory({ revision: 1 });
        assert.match(f.meta(), exactly(2));
        assert.match(foldedTitle(f), exactly(2));
        const row = f.rows().find(node => /tool call/.test(node.querySelector('.chat-live-line-title')?.textContent || ''));
        let open;
        dom.historyGate = new Promise(resolve => { open = resolve; });
        f.emit('close', {});
        assert.equal(f.card().querySelector('[data-live-phase]').textContent, 'Activity unconfirmed', 'the room heard its socket close');
        f.emit('open', { previouslyConnected: true });
        await new Promise(setImmediate);
        assert.match(f.meta(), /≥2 tool calls/, 'the frames of the gap may hold calls');
        assert.match(foldedTitle(f), /≥2 tool calls/);
        // c3 ran unseen in the gap; the next start is seen live.
        f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'c4', task_attempt: 1 });
        assert.match(f.meta(), /≥3 tool calls/, 'the old whole read makes the calls seen no exact total');
        assert.match(foldedTitle(f), /≥3 tool calls/);
        history.splice(0, 1, carrier(4));
        open();
        for (let tick = 0; tick < 40 && !exactly(4).test(f.meta()); tick++) await new Promise(setImmediate);
        assert.match(f.meta(), exactly(4), 'the read sent since the reconnect proves the count');
        assert.match(foldedTitle(f), exactly(4));
        assert.ok(f.rows().includes(row), 'in the same row');
    } finally { f.close(); }
});

// A silent direct greeting retried once runs no tool. A history read whose coverage is bounded only by other tasks'
// rotated archives, or an empty whole read sent before the retry, proves no call and no zero: no card, no row, no zero
// in Details, even when the turn ends. A failed read of this task's own journal says its gap (R3 item 3, #5771).
test('a retried silent greeting draws nothing from a bound or a stale empty read, and keeps a failed read\'s gap', async () => {
    const archives = { source: 'logs/tools.jsonl', live_size: 300, live_window: 300, archives: 3, archives_available: 5,
        archives_bounded: true, shown: 0, matched: 0, gaps: [] };
    const coverage = { archives, stale: wholeRead, failed: { ...wholeRead, gaps: ['logs/tools.jsonl'] } };
    for (const read of ['archives', 'stale', 'failed']) {
        const dom = { timelineText: true };
        const f = fixture([toolCarrier({ observations: [], legacy: { calls: 0 }, coverage: coverage[read] },
            { task_attempt: read === 'stale' ? 0 : 1, tool_calls: 0, tool_errors: 0, _is_direct_chat: true })], undefined, 1, dom);
        try {
            f.census(direct());
            f.log({ type: 'task_started', task_attempt: 0, _is_direct_chat: true });
            let open = null, asked = null;
            if (read === 'stale') {
                dom.historyGate = new Promise(resolve => { open = resolve; });
                asked = f.instance.refreshHistory({ revision: 1 });
                await new Promise(setImmediate);  // its order taken before the retry
            }
            f.log({ type: 'task_started', task_attempt: 1, _is_direct_chat: true });
            f.log({ type: 'task_metrics_event', task_attempt: 1, tool_calls: 0, tool_errors: 0, tool_call_counts: {}, _is_direct_chat: true });
            if (open) { open(); await asked; } else await f.instance.refreshHistory({ revision: 1 });  // sent since the retry
            f.emit('chat', { ...final, content: 'Hi!', text: 'Hi!' });
            f.log({ ...final, type: 'task_done', status: 'completed', task_attempt: 1, _is_direct_chat: true });
            for (let tick = 0; tick < 4; tick++) await new Promise(setImmediate);
            if (read === 'failed') {
                assert.ok(f.card() && lineTitles(f).includes('Tool history incomplete'), 'its own failed read says its gap');
                assert.doesNotMatch(f.facts(), /<dt>Tool calls<\/dt><dd>0/);
            } else {
                assert.equal(f.card(), null, `${read}: a scope alone draws no activity`);
                assert.equal(f.messages.children.filter(node => node.classList.contains('chat-live-card')).length, 0);
            }
        } finally { f.close(); }
    }
});

// A call the host refused before it started (an interrupted invocation_not_started) is no execution: its diagnostic is
// the card's word, live and after a reload, and no aggregate row says 0 tool calls (R3 item 4, #5771).
test('an interrupted call that never started keeps its diagnostic live and on reload, with no zero row', async () => {
    const paused = { status: 'interrupted', control_reason: 'owner_pause',
        result_preview: '⚠️ TOOL_ERROR (read_file): NOT STARTED: paused by the owner' };
    const key = `tool:${TASK}:host-x1`;
    const carrier = toolCarrier({ observations: [
        { key, tool: 'read_file', receipt: false, fact: 'started', status: 'unknown', live: false },
        { key, tool: 'read_file', receipt: false, fact: 'settled', live: false, hostError: false, notStarted: true,
            status: 'interrupted', ts: TS, diagnostic: paused },
    ], legacy: { calls: 0 }, coverage: { ...wholeRead, shown: 1, matched: 1 } }, { task_attempt: 1, tool_calls: 0, tool_errors: 0 });
    for (const reload of [false, true]) {
        const dom = { timelineText: true };
        const f = fixture(reload ? [carrier] : [], undefined, 1, dom);
        try {
            if (reload) await f.instance.refreshHistory({ revision: 1 });
            else {
                f.log({ type: 'task_started', task_attempt: 1 });
                f.log({ type: 'tool_call_started', tool: 'read_file', tool_call_id: 'x1', task_attempt: 1 });
                f.log({ type: 'tool_call', tool: 'read_file', tool_call_id: 'x1', task_attempt: 1, is_error: true,
                    invocation_not_started: true, ...paused });
            }
            for (let tick = 0; tick < 4; tick++) await new Promise(setImmediate);
            assert.deepEqual(lineTitles(f), ['Interrupted by Pause · read_file'],
                `${reload ? 'after a reload' : 'live'}: the diagnostic stays and no row says 0 tool calls`);
        } finally { f.close(); }
    }
});

// A census read before the card exists tells the card its attempt as of that census's dispatch, so a whole read sent
// after the census proves the count and one sent before it does not (R3 item 5, #5771).
test('a cached census adoption dates its attempt by the census, so only a read sent after it proves the count', async () => {
    const retried = [{ ...managed()[0], processing: { task_attempt: 2 } }];
    const carrier = toolCarrier({ observations: allCalls.slice(0, 3), legacy: { calls: 0 }, coverage: wholeRead }, { task_attempt: 2 });
    for (const censusFirst of [true, false]) {
        const dom = { timelineText: true };
        const f = fixture([carrier], undefined, 1, dom);
        const hydrate = () => f.instance.hydrateStateSnapshot({ active_chat_activities: retried, active_chat_activities_complete: true,
            supervisor_ready: true, ...projection(1, retried.map(row => work(row)), plainRoom(retried)) }, Infinity, nextRevisionOrder());
        try {
            let open = null;
            if (censusFirst) hydrate();
            else dom.historyGate = new Promise(resolve => { open = resolve; });
            const read = f.instance.refreshHistory({ revision: 1 });
            if (!censusFirst) {
                await new Promise(setImmediate);  // the read's order taken before the census
                hydrate();
                open();
            }
            await read;
            const want = censusFirst ? exactly(3) : /≥3 tool calls/;
            assert.match(f.meta(), want, censusFirst ? 'a read sent after the census proves the count' : 'a read sent before it does not');
            assert.match(foldedTitle(f), want);
        } finally { f.close(); }
    }
});
