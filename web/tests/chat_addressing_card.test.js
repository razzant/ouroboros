// A turn's block is one predicate over facts the record already holds
// (docs/DESIGN.md "Conversation activity block"). An addressing call
// (promote_chat_to_task / route_to_project / steer_task) is stamped by the
// host on its live frames (`routing_action`) and counted in the task metrics
// (`routing_tool_calls`); its receipt is the typed routing annotation on the
// owner's message. Successful calls fold into the block's ONE evidence row, so
// that row is a RECEIPT exactly while every call it counts is an addressing
// act — rendered inside a block that exists for other reasons, never content
// the block stands on. A turn that ran only such calls, without error, keeps no
// block live or after a reload; a failed addressing call keeps its own error
// row, counts in the fold, and is therefore content. No client tool-name list
// decides any of this, and no sticky flag survives the facts.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { noteToolCall, noteToolHostMetrics, toolEvidenceView } from '../modules/chat_activity.js';
import { summarizeChatLiveEvent, taskTerminalSummary } from '../modules/log_events.js';
import { ElementStub, installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';

// The folded row a sequence of observations produces, with no DOM in the way.
const fold = (...observations) => {
    const record = {};
    for (const observation of observations) noteToolCall(record, observation);
    return toolEvidenceView(record.toolFold);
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

const TS = '2026-09-12T12:00:00Z';
const TASK = 'ordinary-turn';
const VERBS = ['promote_chat_to_task', 'route_to_project', 'steer_task'];

function fixture(history = [], chatId = 1) {
    const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: history, window: { complete: true } }
            : { active_direct_turns: [] } }));
    const handlers = new Map();
    const ws = { on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
        isConnected: () => true, send() {} };
    const instance = createChatInstance({ ws,
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, chatId, idPrefix: 'chat', mountEl: mount,
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
    });
    const messages = document.byId.get('chat-messages');
    const nodes = (node) => [node, ...(node?.children || []).flatMap(nodes)];
    return { instance, messages,
        card: () => walkCard(messages, TASK),
        rows: () => nodes(walkCard(messages, TASK)).filter((n) => n.classList?.contains('chat-live-line')),
        meta: () => walkCard(messages, TASK)?.querySelector('[data-live-meta]')?.innerHTML || '',
        // The labelled facts beyond the compact line (tool calls among them): the card's own details list.
        facts: () => walkCard(messages, TASK)?.querySelector('[data-live-facts]')?.innerHTML || '',
        owner: () => messages.children.find((node) => node.dataset.clientMessageId === 'owner-message'),
        answerVisible: () => messages.children.some((node) => /The task is scheduled/.test(node.innerHTML)),
        emit: (type, row) => handlers.get(type)({ chat_id: chatId, ts: TS, ...row }),
        log: (row) => handlers.get('log')({ chat_id: chatId, data: { task_id: TASK, ts: TS, ...row } }),
        close() { instance.destroy(); restoreDom(prior); },
    };
}

const ownerRow = { role: 'user', content: 'Please work on this', text: 'Please work on this',
    client_message_id: 'owner-message', ts: TS, chat_id: 1 };
const annotation = { annotation_type: 'routing_ack', client_message_id: 'owner-message',
    action: 'promote_chat_to_task', status: 'scheduled', target: 'managed-root',
    target_title: 'Requested work' };
const final = { task_id: TASK, role: 'assistant', content: 'The task is scheduled.',
    text: 'The task is scheduled.', task_terminal_status: 'completed', tool_calls: 1,
    outcome_axes: { execution: { status: 'ok' } }, reason_code: 'final_message',
    accounted_upper_bound_usd: 0.75, cost_final: true, cost_accounting_status: 'available' };
// The host stamps every frame of an addressing call with the action it represents.
const stamped = (tool, row = {}) => ({ tool, routing_action: tool,
    invocation_id: row.tool_call_id || `host-${tool}`, ...row });

for (const [room, chatId, destination, visible] of [
    ['Main', 1, 42, true], ['destination Project', 42, 42, false],
    ['string destination', 42, '42', false], ['another Project', 43, 42, true],
]) {
    test(`routing receipt in ${room} keeps its text and only offers navigation to another room`, async () => {
        // A Main-origin row can also be projected into its destination Project.
        const receipt = { ...annotation, project_id: 'requested-project', project_chat_id: destination,
            target_label: 'Requested Project › Requested work' };
        const history = [{ ...ownerRow, chat_annotation: receipt }];
        const f = fixture(history, chatId);
        try {
            f.emit('chat', { ...ownerRow, chat_id: chatId });
            f.emit('message_annotation', receipt);
            const owner = f.owner();
            const note = owner.querySelector('.msg-routing-annotation');
            // A receipt that names another room is ONE line: the owner's words, then the Project reference. In the destination
            // room itself it keeps its text and offers nothing.
            const references = () => note.children.filter((node) => node.classList?.contains('chat-quiz-project'));
            const reference = references()[0];
            assert.equal(note.classList.contains('has-reference'), visible);
            if (visible) assert.equal(note.children[0].textContent, 'Started as a task in');
            else assert.equal(note.textContent, 'Started task · Requested Project › Requested work');
            assert.equal(Boolean(reference), visible);
            assert.equal(owner.querySelector('.msg-routing-actions'), null, 'no second padded row');
            f.emit('message_annotation', receipt);
            assert.equal(references()[0], reference, 'same receipt keeps the same reference');
            for (const revision of [1, 2]) {
                await f.instance.refreshHistory({ revision });
                assert.equal(f.owner(), owner, 'history updates the canonical bubble in place');
                assert.equal(owner.querySelector('.msg-routing-annotation'), note);
                assert.equal(references().length, visible ? 1 : 0);
            }
        } finally { f.close(); }
        const replay = fixture(history, chatId);
        try {
            await replay.instance.refreshHistory({ revision: 1 });
            const cold = replay.owner().querySelector('.msg-routing-annotation');
            assert.equal(cold.children.some((node) => node.classList?.contains('chat-quiz-project')), visible, 'cold history uses its own room');
            if (visible) assert.equal(cold.children[0].textContent, 'Started as a task in');
            else assert.equal(cold.textContent, 'Started task · Requested Project › Requested work');
        } finally { replay.close(); }
    });
}

test('routing receipts address one physical owner row even when Main shows two equal client ids', async () => {
    const foreign = { ...ownerRow, chat_id: 8, row_address: 'row:8@a#114477aa' };
    const local = { ...ownerRow, chat_id: 1, row_address: 'row:1@b#225588bb' };
    const f = fixture([{ ...foreign, chat_annotation: annotation }, { ...local, chat_annotation: null }]);
    try {
        f.emit('chat', foreign);
        f.emit('chat', local);
        const [first, second] = f.messages.children.filter(node => node.dataset.clientMessageId === 'owner-message');
        assert.ok(first && second);
        f.emit('message_annotation', { ...annotation, chat_id: undefined });
        assert.ok(second.querySelector('.msg-routing-annotation'));
        assert.equal(first.querySelector('.msg-routing-annotation'), null);
        await f.instance.refreshHistory({ revision: 1 });
        assert.ok(first.querySelector('.msg-routing-annotation'));
        assert.equal(second.querySelector('.msg-routing-annotation'), null);
    } finally { f.close(); }
});

test('a routing receipt for one of two equal client ids in a room paints its exact row live and on reload', async () => {
    const rows = ['aaaabbbb1111', 'aaaabbbb2222'].map((hash, index) => ({
        ...ownerRow, role: 'user', text: 'Count the seeds', chat_id: 1, ts: TS,
        history_id: 'chat:' + index, row_address: 'row:1@' + TS + '#' + hash,
    }));
    const receipt = { ...annotation, chat_id: 1, source_row_address: rows[1].row_address };
    const f = fixture(rows);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const marks = () => rows.map(row => Boolean(f.messages.children.find(node =>
            node.dataset.rowAddress === row.row_address).querySelector('.msg-routing-annotation')));
        f.emit('message_annotation', { ...receipt, source_row_address: undefined });
        assert.deepEqual(marks(), [false, false]);
        f.emit('message_annotation', receipt);
        assert.deepEqual(marks(), [false, true]);
        rows[1].chat_annotation = receipt;
        await f.instance.refreshHistory({ revision: 2 });
        assert.deepEqual(marks(), [false, true]);
    } finally { f.close(); }
});

test('a relay read requires the seed row address even with only one matching bubble on screen', async () => {
    const row = { ...ownerRow, client_message_id: 'garden', role: 'user', text: 'Count the peas', chat_id: 1,
        history_id: 'chat:1', row_address: 'row:1@' + TS + '#aabbcc112233' };
    const receipt = { ...annotation, client_message_id: 'garden', chat_id: 1, action: 'steer_task', status: 'read' };
    const f = fixture([row]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const bubble = f.messages.children.find(node => node.dataset.rowAddress === row.row_address);
        for (const address of [undefined, 'row:1@' + TS + '#aabbcc445566']) {
            f.emit('message_annotation', { ...receipt, source_row_address: address });
            assert.equal(bubble.querySelector('.msg-routing-annotation'), null);
        }
        f.emit('message_annotation', { ...receipt, source_row_address: row.row_address });
        assert.ok(bubble.querySelector('.msg-routing-annotation'));
    } finally { f.close(); }
});

test('a receipt the host placed on no row wears no mounted bubble; an older frame naming no address keeps its client-id reading', async () => {
    const row = { ...ownerRow, client_message_id: 'seeds', role: 'user', text: 'Count the seeds', chat_id: 1,
        history_id: 'chat:1', row_address: 'row:1@' + TS + '#aabbcc112233' };
    const receipt = { ...annotation, client_message_id: 'seeds', chat_id: 1 };
    const f = fixture([row]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const bubble = f.messages.children.find(node => node.dataset.rowAddress === row.row_address);
        const note = () => bubble.querySelector('.msg-routing-annotation');
        f.emit('message_annotation', { ...receipt, source_row_address: '' });
        assert.equal(note(), null, 'an empty address is the host\'s "no row wears this", never a missing one');
        f.emit('message_annotation', { ...receipt, source_row_address: undefined });
        assert.ok(note(), 'an older frame that names no address is still read by its client id in its own room');
    } finally { f.close(); }
});

test('an open Project paints another room\'s receipt only on the bubble the host showed as exactly that message', async () => {
    // This Project shows a Main message (a work's origin) by its physical address, one of its own with the same client
    // id, the retained copy of another Main message that names its original's room and address, and an older copy that
    // names none. Another room's receipt wears a bubble only through the address the host stated.
    const origin = { role: 'user', text: 'Keep the old feed address', client_message_id: 'shared-id', ts: TS,
        row_address: 'row:1@then#origin' };
    const neighbour = { ...origin, text: 'Words written in this room', row_address: 'row:42@later#neighbour' };
    const copy = { role: 'user', text: 'Retained words', client_message_id: 'copy-id', ts: TS,
        origin_projected: true, origin_id: 'named-origin', chat_id: 1, source_row_address: 'row:1@then#copy' };
    const older = { role: 'user', text: 'Older retained words', client_message_id: 'older-copy-id', ts: TS,
        origin_projected: true, origin_id: 'unnamed-origin' };
    const f = fixture([origin, neighbour, copy, older], 42);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        const bubbles = () => f.messages.children.filter((node) => node.classList?.contains('chat-bubble'));
        const find = (pred) => bubbles().find(pred);
        const shown = find((node) => node.dataset.rowAddress === origin.row_address);
        const own = find((node) => node.dataset.rowAddress === neighbour.row_address);
        const named = find((node) => node.dataset.originId === 'named-origin');
        const unnamed = find((node) => node.dataset.originId === 'unnamed-origin');
        assert.ok(shown && own && named && unnamed);
        const before = bubbles().length;
        const note = (node) => node.querySelector('.msg-routing-annotation');
        f.emit('message_annotation', { ...annotation, client_message_id: 'shared-id', chat_id: undefined });
        assert.equal(note(shown), null, 'an older frame naming no room is no other room\'s, and not Main\'s by default');
        for (const address of [undefined, '']) {
            f.emit('message_annotation', { ...annotation, client_message_id: 'shared-id', chat_id: 1, source_row_address: address });
            assert.equal(note(shown), null, 'a mounted client id is no placement: another room\'s receipt needs the host\'s exact address');
        }
        f.emit('message_annotation', { ...annotation, client_message_id: 'shared-id', chat_id: 1, source_row_address: origin.row_address });
        assert.ok(note(shown), 'the Main message this Project shows reads its receipt live');
        assert.equal(note(own), null, 'this room\'s bubble with the same client id is another message');
        f.emit('message_annotation', { ...annotation, client_message_id: 'copy-id', chat_id: 1 });
        assert.equal(note(named), null, 'a retained copy needs its exact address too');
        f.emit('message_annotation', { ...annotation, client_message_id: 'copy-id', chat_id: 1, source_row_address: 'row:1@then#other' });
        assert.equal(note(named), null, 'another row\'s address is not this copy\'s');
        f.emit('message_annotation', { ...annotation, client_message_id: 'copy-id', chat_id: 1, source_row_address: copy.source_row_address });
        assert.ok(note(named), 'a copy naming its original\'s room and address is that message here');
        for (const room of [1, 42]) f.emit('message_annotation', { ...annotation, client_message_id: 'older-copy-id', chat_id: room });
        assert.equal(note(unnamed), null, 'a copy whose room the host never named gains nothing, here or from its room');
        f.emit('message_annotation', { ...annotation, client_message_id: 'never-shown', chat_id: 1 });
        assert.equal(bubbles().length, before, 'another room\'s receipt makes no bubble');
    } finally { f.close(); }
});

for (const tool of VERBS) {
    test(`${tool} alone is a receipt: no block live, the annotation on the owner message, the answer intact`, () => {
        const f = fixture();
        try {
            f.emit('chat', ownerRow);
            f.log({ type: 'task_started' });
            f.log({ type: 'tool_call_started', ...stamped(tool, { tool_call_id: 'call-1' }) });
            assert.equal(f.card(), null, 'a stamped addressing call is not content');
            f.emit('message_annotation', { ...annotation, action: tool });
            assert.ok(f.owner()?.querySelector('.msg-routing-annotation'), 'the receipt is on the original message');
            f.log({ type: 'tool_call_finished', ...stamped(tool, { tool_call_id: 'call-1', is_error: false, duration_sec: 0.4 }) });
            const finished = summarizeChatLiveEvent({ type: 'tool_call_finished', task_id: TASK, ...stamped(tool, { tool_call_id: 'call-1', duration_sec: 0.4 }) });
            assert.deepEqual([finished.visible, finished.receipt, finished.phase], [true, true, 'ok'], 'the frame exists for a block that has other reasons');
            assert.equal(finished.dedupeKey, `tools|${TASK}`, 'start and finish feed the block\'s one evidence row');
            const row = fold(finished.toolCall);
            assert.deepEqual([row.headline, row.phase, row.receipt], ['1 tool call', 'result', true]);
            // The final reports the total without the addressing breakdown: a
            // partial fact must not read as "no addressing calls" (astra A-M1).
            f.emit('chat', final);
            f.log({ ...final, type: 'task_done', status: 'completed' });
            f.log({ type: 'task_metrics_event', tool_calls: 1, tool_errors: 0, routing_tool_calls: 1, tool_call_counts: { [tool]: 1 } });
            assert.equal(f.card(), null, 'the completion note and the receipt summary add no reason to exist');
            assert.ok(f.answerVisible(), 'authored answer remains visible');
        } finally { f.close(); }
    });
}

test('read_file followed by promote keeps one block with one folded row, the full count and cost', () => {
    const f = fixture();
    try {
        f.log({ type: 'tool_call_started', tool: 'read_file', args: { path: 'docs/plan.md' } });
        const card = f.card();
        assert.ok(card);
        assert.equal(f.rows().length, 1, 'the call is evidence, not narration: one row');
        assert.match(f.rows()[0].innerHTML, /1 tool call/);
        f.log({ type: 'tool_call_started', ...stamped('promote_chat_to_task') });
        assert.equal(f.rows().length, 1, 'the addressing call joins the same row instead of minting one');
        const row = fold({ key: 'a', status: 'calling', receipt: false, tool: 'read_file' },
            { key: 'b', status: 'calling', receipt: true, tool: 'promote_chat_to_task' });
        assert.deepEqual([row.headline, row.fullBody, row.receipt, row.phase],
            ['2 tool calls', 'read_file · promote_chat_to_task', false, 'calling'],
            'one addressing call among real work leaves the row content');
        f.emit('chat', { ...final, tool_calls: 2 });
        assert.equal(f.card(), card);
        assert.equal(card.dataset.finished, '1');
        assert.match(f.meta(), /2 tool calls/);
        assert.match(f.meta(), /\$0\.75/);
    } finally { f.close(); }
});

test('a failed steer keeps its own error row beside the folded count, and the terminal keeps the failure', () => {
    const f = fixture();
    try {
        const started = summarizeChatLiveEvent({ type: 'tool_call_started', task_id: TASK, ...stamped('steer_task', { tool_call_id: 'steer-1' }) });
        f.log({ type: 'tool_call_started', ...stamped('steer_task', { tool_call_id: 'steer-1' }) });
        assert.equal(f.card(), null, 'still a receipt while it runs');
        f.log({ type: 'tool_call_finished', ...stamped('steer_task', { tool_call_id: 'steer-1', is_error: true, error: 'Target unavailable' }) });
        assert.ok(f.card(), 'a failure is content');
        assert.equal(f.rows().length, 2, 'the failure explains itself on its own row and still counts in the fold');
        assert.ok(f.rows().some((n) => /One of the steps failed/.test(n.innerHTML)), 'the error keeps its sentence');
        const failure = summarizeChatLiveEvent({ type: 'tool_call_finished', task_id: TASK, ...stamped('steer_task', { tool_call_id: 'steer-1', is_error: true, error: 'Target unavailable' }) });
        assert.equal(failure.dedupeKey, `tool:${TASK}:steer-1`, 'the error row keeps the call\'s own key');
        assert.equal(failure.toolCall.key, started.toolCall.key, 'both frames report the same invocation');
        assert.deepEqual([failure.phase, failure.visible, Boolean(failure.receipt)], ['error', true, false]);
        const row = fold(started.toolCall, failure.toolCall);
        assert.deepEqual([row.headline, row.phase, row.receipt], ['1 tool call · 1 error', 'warn', false]);
        f.log({ type: 'task_done', status: 'failed', reason_code: 'tool_failure',
            outcome_axes: { execution: { status: 'failed' } } });
        assert.equal(f.card().querySelector('[data-live-phase]').dataset.phase, 'cancelled');
    } finally { f.close(); }
});

for (const type of ['task_metrics_event', 'task_eval']) {
    test(`a late ${type} aggregate is a receipt for an addressing-only turn and content once real work is counted`, () => {
        const f = fixture();
        try {
            f.emit('chat', { ...final, tool_calls: undefined });
            assert.equal(f.card(), null, 'a final that reports no calls is a plain answer');
            f.log({ ...final, type, tool_calls: 1, tool_errors: 0, routing_tool_calls: 1, tool_call_counts: { promote_chat_to_task: 1 } });
            assert.equal(f.card(), null, 'the aggregate of one addressing call is a receipt');
            f.log({ ...final, type, tool_calls: 2, tool_errors: 0, routing_tool_calls: 1, outcome_axes: undefined,
                tool_call_counts: { promote_chat_to_task: 1, read_file: 1 } });
            assert.ok(f.card(), 'the aggregate is the only evidence of the real call');
            // The summary row beside the completion note the final already left
            // (the stub cannot repaint an in-place patch; the meta carries the count).
            assert.equal(f.rows().length, 2);
            assert.match(f.meta(), /2 tool calls/);
        } finally { f.close(); }
    });
}

test('a history rebuild keeps a live block whose evidence the window does not carry', async () => {
    const f = fixture([{ ...ownerRow, chat_annotation: annotation }]);
    try {
        f.log({ type: 'tool_call_started', tool: 'read_file' });
        await f.instance.refreshHistory({ revision: 1 });
        assert.ok(f.card(), 'the rebuilt transcript keeps the live rows');
        f.log({ type: 'task_metrics_event', tool_calls: 2 });
        assert.match(f.meta(), /2 tool calls/);
    } finally { f.close(); }
});

test('an aggregate that recorded a tool error keeps the error in view when the finish frame was missed', () => {
    const f = fixture();
    try {
        f.log({ type: 'tool_call_started', ...stamped('steer_task') });
        assert.equal(f.card(), null);
        f.log({ type: 'task_metrics_event', tool_calls: 1, tool_errors: 1, routing_tool_calls: 1 });
        assert.ok(f.card(), 'an error is content whatever the tool');
        assert.match(f.meta(), /1 error/);
    } finally { f.close(); }
});

test('ordinary authored progress and runtime failures stay visible beside a receipt row', () => {
    const f = fixture();
    try {
        f.log({ type: 'tool_call_started', ...stamped('promote_chat_to_task') });
        assert.equal(f.card(), null);
        f.emit('chat', { task_id: TASK, role: 'assistant', is_progress: true, content: 'Inspecting the source.' });
        assert.ok(f.card(), 'real narration is content');
        assert.equal(f.rows().length, 2, 'the receipt row renders inside the block narration opened');
        f.emit('chat', { role: 'system', system_type: 'terminal_incident', content: 'Provider outcome unknown.' });
        assert.ok(f.messages.children.some((node) => /Provider outcome unknown/.test(node.innerHTML)));
    } finally { f.close(); }
});

test('a window without the summary row keeps the annotation and the answer and mints no block', async () => {
    const history = [{ ...ownerRow, chat_annotation: annotation },
        { ...final, ts: TS, chat_id: 1, ephemeral_decision: true }];
    const f = fixture(history);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.equal(Boolean(f.card()), false);
        assert.ok(f.answerVisible());
        assert.ok(f.owner()?.querySelector('.msg-routing-annotation'));
        await f.instance.refreshHistory({ revision: 2 });
        assert.equal(Boolean(f.card()), false);
        assert.equal(f.messages.children.filter((node) => node.dataset.clientMessageId === 'owner-message').length, 1);
    } finally { f.close(); }
});

// A pruned result's frozen ending rides every row of its task (gateway/history: `_history_result_absent`), the
// answer bubble included: it settles a card other rows made and makes none of its own.
test('an answer carrying its task\'s frozen ending still mints no block in an addressing-only window', async () => {
    const frozen = { status: 'completed', phase: 'done', ts: TS, provenance: 'canonical_task_result_after_finalization' };
    const history = [{ ...ownerRow, chat_annotation: annotation },
        { ...final, ts: TS, chat_id: 1, historical_terminal: frozen }];
    const f = fixture(history);
    try {
        for (const revision of [1, 2]) {
            await f.instance.refreshHistory({ revision });
            assert.equal(Boolean(f.card()), false, `revision ${revision}: no block from the answer alone`);
            assert.ok(f.answerVisible());
            assert.ok(f.owner()?.querySelector('.msg-routing-annotation'));
        }
    } finally { f.close(); }
});

test('an old ephemeral marker cannot manufacture terminal status', () => {
    assert.equal(taskTerminalSummary({ type: 'task_done', task_id: TASK, ephemeral_decision: true }).terminal, false);
    assert.equal(taskTerminalSummary({ type: 'task_done', task_id: TASK, status: 'completed' }).terminal, true);
});

// Cold history: the summary row is a receipt exactly when the host counted
// every call as an addressing call and no error; otherwise it is the block's
// content, and a late aggregate with the same numbers changes nothing.
for (const [label, counts, total, routing, errors, row] of [
    ['promotion only', { promote_chat_to_task: 1 }, 1, 1, 0, null],
    ['several addressing calls', { promote_chat_to_task: 2, steer_task: 1 }, 3, 3, 0, null],
    ['read and promote', { read_file: 1, promote_chat_to_task: 1 }, 2, 1, 0, /2 tool calls/],
    ['failed steering', { steer_task: 1 }, 1, 1, 1, /1 tool call · 1 error/],
    ['unknown errors', { promote_chat_to_task: 1 }, 1, undefined, null, /1 tool call/],
    ['legacy summary', undefined, 1, undefined, undefined, /1 tool call/],
]) {
    test(`cold history: ${label} ${row ? 'shows the summary row and a late aggregate keeps it' : 'keeps no block; the receipt stays on the owner message'}`, async () => {
        const summary = { ...final, role: 'system', system_type: 'task_summary',
            text: 'Recorded task summary.', rounds: 2, tool_calls: total,
            ...(counts === undefined ? {} : { tool_call_counts: counts }),
            ...(routing === undefined ? {} : { routing_tool_calls: routing }),
            ...(errors === undefined ? {} : { tool_errors: errors }) };
        const f = fixture([{ ...ownerRow, chat_annotation: annotation }, final, summary]);
        try {
            await f.instance.refreshHistory({ revision: 1 });
            const expectCard = () => {
                if (!row) { assert.equal(f.card(), null); return; }
                assert.ok(f.card());
                assert.equal(f.card().dataset.finished, '1');
                assert.match(f.rows().map((n) => n.innerHTML).join('\n'), row);
            };
            expectCard();
            f.log({ ...summary, type: 'task_metrics_event' });
            expectCard();
            await f.instance.refreshHistory({ revision: 2 });
            expectCard();
            assert.ok(f.owner()?.querySelector('.msg-routing-annotation'));
            assert.ok(f.answerVisible());
            if (row) assert.match(f.meta(), /\$0\.75/);
            assert.equal(summary.tool_calls, total, 'presentation never rewrites the accounting aggregate');
        } finally { f.close(); }
    });
}

test('a zero-tool summary mints nothing on a cold client', async () => {
    const summary = { ...final, role: 'system', system_type: 'task_summary', text: 'Recorded.',
        rounds: 1, tool_calls: 0, tool_errors: 0, routing_tool_calls: 0, tool_call_counts: {} };
    const f = fixture([{ ...ownerRow, chat_annotation: annotation }, { ...final, tool_calls: 0 }, summary]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.equal(Boolean(f.card()), false);
        f.log({ ...summary, type: 'task_metrics_event' });
        assert.equal(Boolean(f.card()), false, 'a zero aggregate is not evidence of work');
    } finally { f.close(); }
});

test('recorded narration stays visible beside complete addressing-only counts', async () => {
    const f = fixture([
        { task_id: TASK, role: 'assistant', is_progress: true, text: 'Inspecting the source.', ts: TS },
        { ...final, role: 'system', system_type: 'task_summary', text: 'Recorded summary.',
            rounds: 2, tool_errors: 0, routing_tool_calls: 1, tool_call_counts: { promote_chat_to_task: 1 } },
    ]);
    try {
        await f.instance.refreshHistory({ revision: 1 });
        assert.ok(f.card());
    } finally { f.close(); }
});

for (const [status, phase] of [['completed', 'done'], ['failed', 'cancelled']]) {
    test(`late metrics update counts and cost on a finished ${status} block without moving its phase`, () => {
        const f = fixture();
        try {
            f.log({ type: 'tool_call_started', tool: 'read_file' });
            f.emit('chat', { ...final, task_terminal_status: status,
                outcome_axes: { execution: { status: status === 'failed' ? 'failed' : 'ok' } } });
            assert.equal(f.card().dataset.finished, '1');
            f.log({ type: 'task_metrics_event',
                outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } },
                tool_calls: 2, tool_errors: 0, routing_tool_calls: 1,
                tool_call_counts: { promote_chat_to_task: 1, read_file: 1 },
                accounted_upper_bound_usd: 0.75, cost_final: true, cost_accounting_status: 'available' });
            assert.equal(f.card().dataset.finished, '1');
            assert.equal(f.card().querySelector('[data-live-phase]').dataset.phase, phase, 'the final owns the phase');
            assert.match(f.meta(), /2 tool calls/);
            assert.match(f.meta(), /\$0\.75/);
        } finally { f.close(); }
    });
}

test('a late tool start after the final adds no row and cannot reopen the block', () => {
    const f = fixture();
    try {
        f.log({ type: 'tool_call_started', tool: 'read_file' });
        const failed = { ...final, task_terminal_status: 'failed', outcome_axes: { execution: { status: 'failed' } } };
        f.emit('chat', failed);
        f.log({ ...failed, type: 'task_done', status: 'failed' });
        for (const event of [{ type: 'tool_call_started', tool: 'read_file' },
            { type: 'task_metrics_event', tool_calls: 2, tool_errors: 0, tool_call_counts: { read_file: 2 } }]) {
            f.log(event);
            assert.equal(f.rows().filter((n) => !n.classList.contains('done') && !n.classList.contains('cancelled')).length, 1);
            assert.equal(f.card().querySelector('[data-live-phase]').dataset.phase, 'cancelled');
            assert.equal(f.card().dataset.finished, '1');
            assert.match(f.meta(), /\$0\.75/);
        }
    } finally { f.close(); }
});

// A field the host did not state is ABSENT, never zero: a terminal that carries
// `tool_calls` alone must not read as "no addressing calls" and turn a block
// that only addressed work into content (astra A-M1).
test('a partial terminal keeps the receipt classification the live frames established', () => {
    const record = {};
    noteToolCall(record, { key: 'p1', status: 'ok', receipt: true, tool: 'promote_chat_to_task' });
    assert.equal(toolEvidenceView(record.toolFold).receipt, true, 'one addressing call and nothing else');
    let view = noteToolHostMetrics(record, { calls: 1, errors: null, routing: null, counts: undefined });
    assert.deepEqual([view.headline, view.receipt], ['1 tool call', true], 'the total alone reclassifies nothing');
    view = noteToolHostMetrics(record, { calls: 1, errors: 0, routing: null, counts: { promote_chat_to_task: 1 } });
    assert.deepEqual([view.fullBody, view.receipt], ['promote_chat_to_task', true]);
    view = noteToolHostMetrics(record, { calls: 2, errors: 0, routing: 1, counts: { promote_chat_to_task: 1, read_file: 1 } });
    assert.deepEqual([view.headline, view.receipt], ['2 tool calls', false],
        'the complete snapshot names one addressing call out of two: the block has content');
});

test('a complete host snapshot owns the counts and the tool names; later frames cannot lower them', () => {
    const record = {};
    noteToolCall(record, { key: 'a', status: 'ok', receipt: false, tool: 'read_file' });
    const view = noteToolHostMetrics(record, { calls: 4, errors: 1, routing: 0, counts: { read_file: 3, web_search: 1 } });
    assert.deepEqual([view.headline, view.phase, view.body, view.fullBody, view.calls, view.errors],
        ['4 tool calls · 1 error', 'warn', '', 'read_file ×3 · web_search', 4, 1]);
    noteToolCall(record, { key: 'b', status: 'calling', receipt: false, tool: 'read_file' });
    const after = toolEvidenceView(record.toolFold);
    assert.deepEqual([after.headline, after.phase], ['4 tool calls · 1 error', 'warn'],
        'the host settled the turn; a straggling frame does not reopen it');
});

for (const [room, chatId] of [['Main', 1], ['Project', 42]]) {
    for (const tool of ['finish_task', 'presence_finish', 'task_acceptance_review']) {
        test(`${room}: successful host-stamped ${tool} is a completion receipt live, on reload and reconnect`, async () => {
            const counts = { tool_calls: 1, tool_errors: 0, routing_tool_calls: 0,
                completion_tool_calls: 1, tool_call_counts: { [tool]: 1 } };
            const answer = { ...final, chat_id: chatId, ...counts };
            const history = [answer, { ...answer, role: 'system', system_type: 'task_summary', text: '' }];
            const f = fixture(history, chatId);
            try {
                const stamp = { tool, invocation_id: 'finish-1', completion_control: true };
                f.log({ type: 'tool_call_started', ...stamp });
                assert.equal(f.card(), null, 'a local completion request starts no work card');
                f.log({ type: 'tool_call_finished', ...stamp, is_error: false });
                f.emit('chat', answer);
                f.log({ type: 'task_metrics_event', ...counts });
                assert.equal(f.card(), null);
                assert.ok(f.answerVisible(), 'the complete authored answer remains visible');
                await f.instance.refreshHistory({ revision: 1 });
                await f.instance.refreshHistory({ revision: 2 });
                assert.equal(f.card(), null, 'history/reconnect retain the receipt-only classification');
            } finally { f.close(); }
            const cold = fixture(history, chatId);
            try {
                await cold.instance.refreshHistory({ revision: 1 });
                assert.equal(cold.card(), null, 'aggregate-only cold replay mints no card');
                assert.ok(cold.answerVisible());
            } finally { cold.close(); }
        });
    }
}

// A read inside the post-task window projects the turn's answer and summary as still finalizing
// (`task_phase`, `outcome_final: false`); a later read projects them settled. Either projection is
// the turn's one outcome line, as it is live, never a line of work of its own: a receipt-only turn
// keeps no block, and a turn with work keeps its fold and one outcome line, whether the read lands
// before or after task_done.
for (const [room, chatId] of [['Main', 1], ['Project', 42]]) {
    for (const [kind, tool, completion] of [['receipt', 'finish_task', true], ['work', 'read_file', undefined]]) {
        for (const doneFirst of [false, true]) {
            test(`${room}: a ${kind} turn read while finalizing ${doneFirst ? 'after' : 'before'} task_done keeps its outcome one line`, async () => {
                const counts = { tool_calls: 1, tool_errors: 0, routing_tool_calls: 0,
                    completion_tool_calls: completion ? 1 : 0, tool_call_counts: { [tool]: 1 } };
                const answer = { ...final, chat_id: chatId, ...counts };
                const finalizing = { task_phase: 'finalizing', outcome_final: false, outcome_phase: 'working' };
                const at = (offset, second) => ({ history_id: `chat:${offset}`,
                    history_position: { source: 'chat', offset }, ts: `2026-09-12T12:00:0${second}Z` });
                const rows = (projection) => [{ ...answer, ...projection, ...at(924, 1) },
                    { ...answer, ...projection, role: 'system', system_type: 'task_summary', text: '', ...at(1904, 2) }];
                const history = rows(finalizing);
                const f = fixture(history, chatId);
                const settledShape = () => {
                    // Booleans only: a failing assertion on a DOM stub hangs the reporter.
                    if (kind === 'receipt') return assert.equal(Boolean(f.card()), false, 'a receipt-only turn keeps no block');
                    assert.equal(Boolean(f.card()), true, 'work keeps its block');
                    // Read by line keys (the stub cannot patch a line in place): no line is a history row's own.
                    const keys = f.rows().map((row) => row.dataset.liveLineKey || '');
                    assert.deepEqual([keys.length, keys.filter((key) => key.startsWith('history-')).length], [2, 0],
                        'the fold and one outcome line');
                };
                try {
                    const stamp = { tool, invocation_id: 'call-1', completion_control: completion, cancelable: true };
                    f.log({ type: 'tool_call_started', ...stamp });
                    f.log({ type: 'tool_call_finished', ...stamp, is_error: false, status: 'ok' });
                    f.emit('chat', { ...answer, ...finalizing, ts: at(924, 1).ts });
                    f.log({ type: 'task_metrics_event', ...counts });
                    const done = () => f.log({ type: 'task_done', status: 'completed', ...counts,
                        outcome_axes: { lifecycle: { status: 'completed' }, execution: { status: 'ok' } } });
                    if (doneFirst) done();
                    await f.instance.refreshHistory({ revision: 1 });
                    if (!doneFirst) done();
                    settledShape();
                    history.splice(0, history.length, ...rows({ outcome_final: true, outcome_phase: 'done' }));
                    await f.instance.refreshHistory({ revision: 2 });
                    settledShape();
                } finally { f.close(); }
            });
        }
    }
}

test('completion errors stay visible, while an unmarked tool name alone conveys no receipt authority', () => {
    for (const completion_control of [true, undefined]) {
        const f = fixture();
        try {
            f.log({ type: 'tool_call_started', tool: 'finish_task', invocation_id: 'finish-1', completion_control });
            assert.equal(Boolean(f.card()), completion_control !== true);
            f.log({ type: 'tool_call_finished', tool: 'finish_task', invocation_id: 'finish-1', completion_control,
                is_error: true, error: 'The selected answer is unavailable.' });
            f.log({ type: 'task_metrics_event', tool_calls: 1, tool_errors: 1, completion_tool_calls: 0 });
            assert.ok(f.card());
            assert.match(f.meta(), /1 error/);
            assert.ok(f.rows().some(row => /One of the steps failed/.test(row.innerHTML)));
        } finally { f.close(); }
    }
});

test('routing plus completion receipts keep actual counts, and work remains visible beside them', () => {
    const record = {};
    let view = noteToolHostMetrics(record, { calls: 2, errors: 0, routing: 1, completion: 1 });
    assert.equal(view.receipt, true);
    assert.equal(view.headline, '2 tool calls');
    view = noteToolHostMetrics(record, { calls: 2 });
    assert.equal(view.receipt, true, 'a partial snapshot retains both receipt totals');
    view = noteToolHostMetrics(record, { calls: 3, errors: 0, routing: 1, completion: 1 });
    assert.equal(view.receipt, false, 'the third call is real work');
});

test('successful completion settlement classifies an earlier unmarked start and a reordered start cannot undo it', () => {
    const record = {};
    noteToolCall(record, { key: 'finish', fact: 'started', status: 'calling', tool: 'finish_task', receipt: false });
    assert.equal(toolEvidenceView(record.toolFold).receipt, false);
    noteToolCall(record, { key: 'finish', fact: 'settled', status: 'ok', tool: 'finish_task', receipt: true });
    assert.equal(toolEvidenceView(record.toolFold).receipt, true);
    noteToolCall(record, { key: 'finish', fact: 'started', status: 'calling', tool: 'finish_task', receipt: false });
    assert.equal(toolEvidenceView(record.toolFold).receipt, true);
    const view = noteToolHostMetrics(record, { calls: 1, errors: 0, routing: 0 });
    assert.equal(view.receipt, true, 'an absent completion aggregate cannot erase complete observed receipt facts');
});
