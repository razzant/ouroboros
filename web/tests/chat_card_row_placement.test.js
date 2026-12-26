// The host's card placement (`card_row`) puts a task-keyed System row inside
// that task's card, live and on replay, as ONE content-only timeline item keyed
// by the host's row identity. A receipt that refers to work without a card stays
// standalone; its own placed progress may open the card.
import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { createChatInstance } from '../modules/chat.js';
import { childEndingSlot } from '../modules/chat_row_placement.js';
import { ElementStub, installDom, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';

const CUSTODY_ROW = {
    chat_id: 2, role: 'system', system_type: 'custody_notice',
    card_row: 'timeline', card_row_id: 'final:t1:abc:custody_notice', task_id: 't1',
    content: 'Open delegated execution: run-x.\nPending delegated invocations: none observed.',
    ts: '2026-09-16T00:05:00Z',
};

const systemBubbles = (messages) => messages.children.filter((node) => node.classList.contains('chat-bubble')
    && node.classList.contains('system') && !node.classList.contains('typing-bubble'));

const walkNodes = (node) => [node, ...(node?.children || []).flatMap(walkNodes)];
const timelineLines = (card) => walkNodes(card).filter((node) => node.classList.contains('chat-live-line'));
const phasedLines = (card, phase) => timelineLines(card).filter((node) => node.classList.contains(phase));

// The fixture parses innerHTML flat, so a rendered timeline line keeps its
// classes but not its text; read the markup the renderer built for it instead.
function captureRenderedLines() {
    const doc = globalThis.document;
    const create = doc.createElement.bind(doc);
    const built = [];
    doc.createElement = (tag) => { const node = create(tag); built.push(node); return node; };
    return () => built.map((node) => node.innerHTML).filter((html) => html.includes('class="chat-live-line '));
}

function openCardChat(fetchImpl, { proven = false, timelineText = false, main = false } = {}) {
    const { prior, mount } = installDom(fetchImpl, { timelineText });
    const handlers = new Map();
    const ws = {
        on(type, fn) { handlers.set(type, fn); return () => handlers.delete(type); },
        isConnected: () => true, send() {},
        ...(proven && { servingProfileScope: () => PREVIEW_SCOPE }),
    };
    const instance = createChatInstance({
        ws, state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
        chatId: main ? 1 : 2, idPrefix: 'chat', mountEl: mount, asPanel: !main,
    });
    const working = (taskId) => handlers.get('chat')({
        chat_id: 2, role: 'system', is_progress: true, task_id: taskId,
        content: 'reading the ledger', ts: '2026-09-16T00:00:00Z',
    });
    return { prior, instance, handlers, working,
        messages: () => globalThis.document.byId.get('chat-messages') };
}

test('a placement-stamped System row becomes one timeline item of its task card', () => {
    const { prior, instance, handlers, working, messages } = openCardChat();
    try {
        working('t1');
        const card = walkCard(messages(), 't1');
        assert.ok(card, 'the progress frame created the task card');
        const before = {
            phase: card.querySelector('[data-live-phase]')?.textContent,
            finished: card.dataset.finished,
            expanded: card.dataset.expanded,
            lines: timelineLines(card).length,
            bubbles: systemBubbles(messages()).length,
        };
        const renderedLines = captureRenderedLines();
        handlers.get('chat')(CUSTODY_ROW);
        assert.equal(systemBubbles(messages()).length, before.bubbles,
            'the stamped row raised no standalone System bubble');
        assert.equal(timelineLines(card).length, before.lines + 1,
            'the card gained exactly one timeline item');
        assert.equal(phasedLines(card, 'warn').length, 1, 'a custody fact reads as a warning line');
        const markup = renderedLines().join('');
        assert.match(markup, /chat-live-line-title[^>]*>Open delegated execution: run-x\.</,
            'the first line of the row is the item headline');
        assert.match(markup, /Pending delegated invocations: none observed\./,
            'the rest of the row is the item body');
        assert.equal(card.querySelector('[data-live-phase]')?.textContent, before.phase);
        assert.equal(card.dataset.finished, before.finished);
        assert.equal(card.dataset.expanded, before.expanded);
        // The host's row identity keys the item, so redelivery adds nothing.
        handlers.get('chat')(CUSTODY_ROW);
        assert.equal(timelineLines(card).length, before.lines + 1);
        assert.equal(systemBubbles(messages()).length, before.bubbles);
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('a placement-stamped row whose task has no card keeps its standalone System row', () => {
    const { prior, instance, handlers, messages } = openCardChat();
    try {
        handlers.get('chat')({ ...CUSTODY_ROW, task_id: 't9', card_row_id: 'final:t9:abc:custody_notice' });
        const bubbles = systemBubbles(messages());
        assert.equal(bubbles.length, 1, 'the fact the page cannot place is still shown');
        assert.match(bubbles[0].innerHTML, /Open delegated execution: run-x\./);
        assert.equal(walkCard(messages(), 't9'), null, 'and it minted no card of its own');
    } finally { instance?.destroy(); restoreDom(prior); }
});

// A key without money (owner 22.12.2026) comes as one card: the notice is Main's own System line, about a work it does not
// belong to, and only the room that shows that work's card keeps it there.
test('a refusal a work waits on is a line of that work\'s card where the card is, and an ordinary System row anywhere else', () => {
    const { prior, instance, handlers, working, messages } = openCardChat();
    try {
        working('t1');
        const notice = (about, id) => ({ chat_id: 2, role: 'system', system_type: 'model_capability_notice', task_id: '', about_work_task_id: about,
            delivery_id: id, row_address: `chat:${id}`, content: 'OpenRouter is refusing requests (HTTP 402).', ts: '2026-12-22T00:05:00Z' });
        const card = walkCard(messages(), 't1'), lines = timelineLines(card).length;
        handlers.get('chat')(notice('t1', 'api-connection:a'));
        assert.deepEqual([systemBubbles(messages()).length, timelineLines(card).length], [0, lines + 1]);
        handlers.get('chat')(notice('t9', 'api-connection:b'));
        assert.equal(systemBubbles(messages()).length, 1, 'the work is not in this room: the line stands');
        assert.equal(walkCard(messages(), 't9'), null, 'and it minted no card');
        handlers.get('chat')({ ...notice('', 'api-connection:c'), about_work_task_id: undefined });
        assert.equal(systemBubbles(messages()).length, 2, 'nothing waits on it: the line is all there is to read');
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('a Project work\'s portal in Main shows no lines, so the refusal it waits on stands beside it', () => {
    const { prior, instance, handlers, messages } = openCardChat(undefined, { main: true });
    try {
        const row = { chat_id: 1, role: 'system', ts: '2026-12-22T00:05:00Z' };
        handlers.get('chat')({ ...row, system_type: 'project_started', task_id: 'p1-work', project_id: 'p1', project_name: 'Alpha',
            task_name: 'Project work', content: 'Started in Alpha' });
        const portal = walkCard(messages(), 'p1-work'), bubbles = systemBubbles(messages()).length;
        assert.equal(portal?.dataset.portal, '1');
        handlers.get('chat')({ ...row, system_type: 'model_capability_notice', task_id: '', about_work_task_id: 'p1-work',
            delivery_id: 'api-connection:p', row_address: 'chat:p', content: 'OpenRouter is refusing requests (HTTP 402).' });
        assert.deepEqual([systemBubbles(messages()).length, timelineLines(portal).length], [bubbles + 1, 0]);
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('the first placed System warning stays one row through history before its save receipt', async () => {
    const warning = { chat_id: 2, task_id: 't1', role: 'system', is_progress: true, narration: false,
        system_type: 'host_progress', card_row: 'timeline', card_row_id: 't1:model_substitution:requested',
        ts: '2026-09-16T00:02:00Z', content: '💬 ⚠️ Example answered instead of the requested model.' };
    const pending = `pending:progress:2@${warning.ts}#${'7'.repeat(64)}`;
    const address = `row:2@${warning.ts}#123456789abc`;
    const saved = { ...warning, text: warning.content, history_id: 'progress:14', row_address: address,
        reply_author_label: 'System', history_position: { source: 'progress', offset: 14 } };
    for (const historyFirst of [false, true]) {
        let rows = historyFirst ? [saved] : [];
        const chat = openCardChat(async (url) => ({ ok: true, json: async () => String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: rows } : { active_direct_turns: [] } }));
        try {
            const markup = captureRenderedLines();
            await chat.instance.refreshHistory({ revision: 1 });
            if (!historyFirst) {
                assert.equal(walkCard(chat.messages(), 't1'), null);
                chat.handlers.get('log')({ chat_id: 2, data: { type: 'send_message', ...warning, chat_row_companion: true } });
                chat.handlers.get('chat')({ ...warning, pending_row: pending });
            }
            const card = walkCard(chat.messages(), 't1');
            expand(card);
            const [shown] = phasedLines(card, 'warn');
            assert.ok(shown);
            if (historyFirst) chat.handlers.get('chat')({ ...warning, pending_row: pending });
            else {
                assert.match(markup().at(-1), /data-pending-row="pending:progress:/);
                rows = [saved];
                await chat.instance.refreshHistory({ revision: 2 });
            }
            assert.deepEqual(timelineLines(card), [shown], 'the card line kept its DOM and no second warning was drawn');
            assert.equal(systemBubbles(chat.messages()).length, 0);
            assert.ok(markup().at(-1).includes(`data-row-address="${address}"`), 'only history named the saved source');
            assert.match(markup().at(-1), /data-source-history-id="progress:14"/);
            chat.handlers.get('chat_row_saved')({ ...saved, pending_row: pending, stored_history_id: 'progress:14' });
            assert.deepEqual(timelineLines(card), [shown]);
        } finally { chat.instance.destroy(); restoreDom(chat.prior); }
    }
});

test('an admission refusal quotes its own System row after save and reload without adopting the refused child', async () => {
    const task_id = 'parent', ts = '2026-09-16T00:02:00Z';
    const row = { chat_id: 2, role: 'system', system_type: 'subagent_admission_notice', is_progress: true,
        narration: false, task_id, parent_task_id: task_id, subagent_task_id: 'refused', delegation_role: 'subagent',
        subagent_event: 'rejected', status: 'failed', ts, content: 'The helper was not admitted.',
        requested_executor_route: { kind: 'agent_session', target_id: 'codex=gpt-6' } };
    const pending_row = `pending:progress:2@${ts}#${'7'.repeat(64)}`;
    const receipt = { chat_id: 2, task_id, pending_row, row_address: `row:2@${ts}#123456789abc`,
        stored_history_id: 'progress:14', reply_author_label: 'Admission desk' };
    let rows = [];
    const history = async url => ({ ok: true, json: async () => String(url).startsWith('/api/chat/history')
        ? { profile_scope: PREVIEW_SCOPE, messages: rows } : { active_direct_turns: [] } });
    const open = () => openCardChat(history, { proven: true, timelineText: true });
    const refusals = card => timelineLines(card).filter(node => node.textContent.includes(row.content));
    const chat = open();
    try {
        chat.working(task_id);
        chat.handlers.get('chat')({ ...row, pending_row });
        const card = walkCard(chat.messages(), task_id);
        expand(card);
        const shown = timelineLines(card).find(node => node.dataset.pendingRow === pending_row);
        assert.ok(shown, 'before saving, the System notice already owns its menu');
        assert.equal(shown.dataset.workReplyRow, 'system');
        assert.equal(shown.dataset.rowAddress, undefined);
        assert.equal(walkCard(chat.messages(), 'refused'), null);
        assert.notEqual(card.dataset.finished, '1');

        shown.focus();
        chat.handlers.get('chat_row_saved')({ ...receipt, pending_row: `pending:progress:2@${ts}#${'8'.repeat(64)}`,
            row_address: `row:2@${ts}#222222222222`, stored_history_id: 'progress:15' });
        assert.equal(shown.dataset.pendingRow, pending_row, 'a receipt at the same time for another write does not take this row');
        assert.equal(shown.dataset.rowAddress, undefined);
        chat.handlers.get('chat_row_saved')(receipt);
        assert.equal(timelineLines(card).find(node => node.dataset.rowAddress === receipt.row_address), shown);
        assert.equal(shown.dataset.pendingRow, undefined);
        assert.equal(document.activeElement, shown);
        assert.equal(shown.dataset.replyAuthor, receipt.reply_author_label);
        assert.equal(shown.dataset.rowWords, row.content, 'the requested executor is a display qualifier, not quoted words');

        rows = [{ ...row, text: row.content, row_address: receipt.row_address, history_id: receipt.stored_history_id,
            reply_author_label: receipt.reply_author_label, history_position: { source: 'progress', offset: 14 } }];
        await chat.instance.refreshHistory({ revision: 1 });
        chat.handlers.get('chat')({ ...row, ...receipt });
        const matches = refusals(card);
        assert.equal(matches.length, 1);
        assert.equal(matches[0], shown, 'save, replay and duplicate delivery converge to the existing physical row');
        assert.equal(shown.dataset.rowAddress, receipt.row_address);
        assert.equal(shown.dataset.historyId, receipt.stored_history_id);
        assert.equal(shown.dataset.replyAuthor, receipt.reply_author_label);
        assert.equal(walkCard(chat.messages(), 'refused'), null);
        assert.notEqual(card.dataset.finished, '1');
    } finally { chat.instance.destroy(); restoreDom(chat.prior); }

    const reload = open();
    try {
        await reload.instance.refreshHistory({ revision: 1 });
        const card = walkCard(reload.messages(), task_id);
        expand(card);
        const matches = refusals(card);
        assert.equal(matches.length, 1);
        const [saved] = matches;
        assert.equal(saved.dataset.rowAddress, receipt.row_address);
        assert.equal(saved?.dataset.historyId, receipt.stored_history_id);
        assert.equal(saved?.dataset.workReplyRow, 'system');
        assert.equal(saved?.dataset.replyAuthor, receipt.reply_author_label);
        assert.equal(walkCard(reload.messages(), 'refused'), null);
    } finally { reload.instance.destroy(); restoreDom(reload.prior); }
});

for (const held of [false, true]) test(`a ${held ? 'pending' : 'saved'} service-stop revision keeps the line, not its previous source`, async () => {
    const base = { type: 'task_checkpoint', system_type: 'task_checkpoint', role: 'system', chat_id: 2,
        task_id: 'service', checkpoint_kind: 'service_stop' };
    const checkpoint = (revision) => {
        const ts = `2026-09-16T00:02:0${revision}Z`;
        return { ...base, ts, card_row_revision: revision, row_address: `row:2@${ts}#${String(revision).repeat(12)}`,
            reply_author_label: 'System', text: `Stop result ${revision}`,
            service_stop: { launch_id: 'launch-a2', name: 'demo', process: { state: revision === 2 ? 'stopped' : 'unconfirmed' },
                journal: { state: 'unknown' }, outputs: [] } };
    };
    const older = checkpoint(1), current = checkpoint(2);
    let rows = [{ ...older, is_progress: true, history_id: 'progress:1', history_position: { source: 'progress', offset: 1 } }];
    const chat = openCardChat(async (url) => ({ ok: true, json: async () => String(url).startsWith('/api/chat/history')
        ? { profile_scope: PREVIEW_SCOPE, messages: rows } : { active_direct_turns: [] } }), { proven: true });
    try {
        const markup = captureRenderedLines();
        await chat.instance.refreshHistory({ revision: 1 });
        const card = walkCard(chat.messages(), 'service');
        expand(card);
        const [shown] = timelineLines(card);
        assert.ok(markup().at(-1).includes(`data-row-address="${older.row_address}"`));
        const pending_row = `pending:progress:2@${current.ts}#${'b'.repeat(64)}`;
        chat.handlers.get('log')({ chat_id: 2, data: held ? { ...current, row_address: undefined, pending_row }
            : { ...current, stored_history_id: 'progress:2' } });
        if (held) {
            assert.deepEqual(timelineLines(card), [shown]);
            assert.doesNotMatch(markup().at(-1), /data-row-address=/);
            assert.ok(markup().at(-1).includes(`data-pending-row="${pending_row}"`));
            chat.handlers.get('chat_row_saved')({ ...current, pending_row, stored_history_id: 'progress:2' });
        }
        assert.deepEqual(timelineLines(card), [shown]);
        assert.ok(markup().at(-1).includes(`data-row-address="${current.row_address}"`));
        assert.doesNotMatch(markup().at(-1), /data-source-history-id="progress:1"/);
        rows = [...rows, { ...current, is_progress: true, history_id: 'progress:2', history_position: { source: 'progress', offset: 2 } }];
        await chat.instance.refreshHistory({ revision: 2 });
        assert.deepEqual(timelineLines(card), [shown]);
        assert.match(markup().at(-1), /data-source-history-id="progress:2"/);
        chat.handlers.get('log')({ chat_id: 2, data: { ...base, checkpoint_kind: 'usage_lock_wait', phase: 'started',
            episode_id: 'wait', ts: '2026-09-16T00:03:00Z', row_address: current.row_address } });
        assert.equal(timelineLines(card).length, 2);
        assert.doesNotMatch(markup().at(-1), /data-row-address=|data-pending-row=/);
    } finally { chat.instance.destroy(); restoreDom(chat.prior); }
});

test('a reviews-placed row attaches to the card and asks the Reviews group to re-read once', async () => {
    const calls = [];
    const { prior, instance, handlers, working, messages } = openCardChat(async (url) => {
        calls.push(String(url));
        return { ok: true, json: async () => (String(url).startsWith('/api/chat/history')
            ? { messages: [] } : { id: 't1', active_direct_turns: [] }) };
    });
    const settlement = {
        chat_id: 2, role: 'system', system_type: 'acceptance_late_settlement',
        card_row: 'reviews', card_row_id: 'acceptance-late:k', task_id: 't1',
        content: 'Reviewers later passed this answer.\n- triad_one: PASS — Budget section is complete.',
        ts: '2026-09-16T00:06:00Z',
    };
    const detailReads = () => calls.filter((url) => url.startsWith('/api/tasks/t1')).length;
    const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
    try {
        working('t1');
        const card = walkCard(messages(), 't1');
        const before = { lines: timelineLines(card).length, reads: detailReads(),
            bubbles: systemBubbles(messages()).length };
        handlers.get('chat')(settlement);
        await settle();
        assert.equal(systemBubbles(messages()).length, before.bubbles,
            'the stamped row raised no standalone System bubble');
        assert.equal(timelineLines(card).length, before.lines + 1);
        assert.equal(phasedLines(card, 'result').length, 1, 'a settled review reads as a result line');
        assert.equal(detailReads(), before.reads + 1, 'the Reviews group was asked to re-read once');
        handlers.get('chat')(settlement);
        await settle();
        assert.equal(timelineLines(card).length, before.lines + 1);
        assert.equal(detailReads(), before.reads + 1, 'a repeated row asks for no second read');
    } finally { instance?.destroy(); restoreDom(prior); }
});

// A terminal receipt can land after its card settled (an evolution cleanup the campaign's Stop ran
// later): the card's collapsed line is its stored terminal line, so that row asks for one history
// read, the read a live completion already schedules. Other rows, a live card and a repeat ask none.
test('a terminal receipt landing live on a settled card asks for one history read', async () => {
    const calls = [];
    const { prior, instance, handlers, working, messages } = openCardChat(async (url) => {
        calls.push(String(url));
        return { ok: true, json: async () => (String(url).startsWith('/api/chat/history')
            ? { messages: [] } : { id: 't1', active_direct_turns: [] }) };
    });
    const receipt = {
        chat_id: 2, role: 'system', system_type: 'evolution_cleanup', card_row: 'timeline',
        card_row_id: 'evolution-cleanup:tx1', terminal_receipt: 'retained_work', task_id: 't1',
        content: 'Evolution cleanup moved local changes to a Git stash.\n\n- Repository: `/repo`',
        ts: '2026-09-16T00:09:00Z',
    };
    const historyReads = () => calls.filter((url) => url.startsWith('/api/chat/history')).length;
    const resync = () => new Promise((resolve) => setTimeout(resolve, 900));  // past the 700 ms debounce
    try {
        working('t1');
        const card = walkCard(messages(), 't1');
        handlers.get('chat')({ ...receipt, card_row_id: 'evolution-cleanup:tx0' });
        await resync();
        assert.notEqual(card.dataset.finished, '1');
        const live = historyReads();
        handlers.get('log')({ chat_id: 2, data: { type: 'task_done', task_id: 't1', status: 'cancelled',
            ts: '2026-09-16T00:08:00Z', outcome_axes: { lifecycle: { status: 'cancelled' } } } });
        await resync();
        assert.equal(card.dataset.finished, '1', 'the terminal settled the card');
        assert.ok(historyReads() >= live, 'the receipt on the live card asked for nothing of its own');
        const settled = historyReads();
        handlers.get('chat')(CUSTODY_ROW);
        await resync();
        assert.equal(historyReads(), settled, 'an ordinary card row on a settled card reads nothing');
        handlers.get('chat')(receipt);
        await resync();
        assert.equal(historyReads(), settled + 1, 'the late receipt asked for one read of the stored line');
        handlers.get('chat')(receipt);
        await resync();
        assert.equal(historyReads(), settled + 1, 'the same row again asks for no second read');
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('history replay places stamped rows on their cards and keeps unplaceable ones visible', async () => {
    const rows = [
        { task_id: 'r1', is_progress: true, text: '💬 reading the ledger', ts: '2026-09-16T00:00:00Z' },
        { task_id: 'r1', role: 'system', system_type: 'custody_notice', card_row: 'timeline',
          card_row_id: 'final:r1:abc:custody_notice', ts: '2026-09-16T00:01:00Z',
          history_id: 'h-r1-custody', history_position: { source: 'chat', offset: 2 },
          text: 'Open delegated execution: run-x.\nPending delegated invocations: none observed.' },
        { task_id: 'r1', role: 'assistant', text: 'The report is ready.', ts: '2026-09-16T00:02:00Z' },
        { task_id: 'r9', role: 'system', system_type: 'custody_notice', card_row: 'timeline',
          card_row_id: 'final:r9:zzz:custody_notice', ts: '2026-09-16T00:03:00Z',
          text: 'Open delegated execution: run-y.' },
    ];
    const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: rows } : { active_direct_turns: [] } }));
    const ws = { on() { return () => {}; }, isConnected: () => true, send() {} };
    let instance;
    try {
        instance = createChatInstance({ ws, state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
            updateUnreadBadge() {}, stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
                isCurrent: () => true, apply() {} }, chatId: 1, idPrefix: 'chat', mountEl: mount });
        await instance.refreshHistory({ revision: 1 });
        const messages = globalThis.document.byId.get('chat-messages');
        const card = walkCard(messages, 'r1');
        assert.ok(card, 'the replayed task kept its card');
        assert.equal(card.dataset.finished, '1', 'the untyped final still concludes the card');
        const bubbles = systemBubbles(messages);
        assert.equal(bubbles.length, 1, 'only the row with no card in this page stayed a System row');
        assert.match(bubbles[0].innerHTML, /Open delegated execution: run-y\./);
        if (card.dataset.expanded !== '1') {
            card.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
        }
        assert.equal(phasedLines(card, 'warn').length, 1,
            'the replayed custody row is a timeline item of its card');
        // The replayed item keeps its history identity, so it sorts by its source
        // position and leaves the card when its page is released.
        assert.equal(phasedLines(card, 'warn')[0].dataset.liveLineKey, 'history-h-r1-custody');
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('an older page places its content-only row inside the recent owner card', async () => {
    const recent = { task_id: 'r1', is_progress: true, text: 'Recent owner progress',
        ts: '2026-09-16T01:00:00Z', history_id: 'progress:90' };
    const receipt = { task_id: 'r1', role: 'system', system_type: 'host_progress',
        is_progress: true, narration: false, card_row: 'reviews', card_row_id: 'merge-receipt:source',
        card_row_revision: 3, text: 'PR #1347 merge: merged', ts: '2026-09-16T00:01:00Z',
        history_id: 'progress:0', history_position: { source: 'progress', offset: 0 } };
    const calls = [];
    const { prior, mount } = installDom(async url => {
        if (!String(url).startsWith('/api/chat/history')) return { ok: true, json: async () => ({ active_direct_turns: [] }) };
        const cursor = new URL(url, 'http://local').searchParams.get('cursor');
        calls.push(cursor);
        return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, messages: cursor ? [receipt] : [recent],
            page_cursor: cursor || 'page:0', next_cursor: cursor ? null : 'page:1', has_more: !cursor }) };
    });
    let instance;
    try {
        instance = createChatInstance({
            ws: { on() { return () => {}; }, isConnected: () => true, send() {} },
            state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
            stateSnapshots: { begin: () => ({ generation: 1 }), gate() { return Promise.resolve(this.begin()); },
                isCurrent: () => true, apply() {} }, chatId: 2, idPrefix: 'chat', mountEl: mount, asPanel: true,
        });
        await instance.refreshHistory({ revision: 1 });
        const messages = globalThis.document.byId.get('chat-messages');
        const button = messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
        for (const handler of button.listeners.get('click')) await handler({ target: button });
        const card = walkCard(messages, 'r1');
        assert.deepEqual(calls, [null, 'page:1']);
        assert.ok(card);
        assert.equal(phasedLines(card, 'result').filter(line => line.dataset.liveLineKey === 'history-progress-0').length, 1,
            'the exact supplying page must place its receipt inside the recent owner');
        assert.equal(systemBubbles(messages).length, 0, 'the receipt never falls back to an orphan bubble');
    } finally { instance?.destroy(); restoreDom(prior); }
});

// A subagent that ended through host salvage: the host stamps the receipt as a
// row of THAT child's card. Production-shaped rows — the gateway emits `text`,
// the live frame `content`, and every child row carries its lineage.
const CHILD = { delegation_role: 'subagent', subagent_task_id: 'kid-1', parent_task_id: 'root-1',
    root_task_id: 'root-1', subagent_role: 'researcher' };
const RECEIPT = '⚠️ A model-provider outage stopped this task before Ouroboros produced a complete answer. '
    + 'The full intermediate output and technical details are preserved in the task details.';
const CHILD_INCIDENT = { role: 'system', system_type: 'terminal_incident', task_id: 'kid-1', ...CHILD,
    card_row: 'timeline', card_row_id: 'final:kid-1:0123456789abcdef:terminal_incident' };
const lifecycle = (event, ts, chatId) => ({ chat_id: chatId, role: 'assistant', is_progress: true, task_id: 'root-1',
    text: event, content: event, subagent_event: event, ts, ...CHILD });
const expand = (card) => {
    if (card.dataset.expanded !== '1') {
        card.querySelector('[data-live-disclosure]').listeners.get('click')[0]({ detail: 0 });
    }
};

test('log-only child finalization and Chat withdrawal preview their own System words', () => {
    const chat = openCardChat(), task_id = CHILD.subagent_task_id;
    try {
        chat.working(CHILD.parent_task_id);
        const phrases = [
            ['finalization_grace', 'The task reached its deadline; it is wrapping up and stops after its grace window.'],
            ['finalization_withdrawn', 'The stop request was withdrawn because its condition no longer applies; if the task already read it, it may still wrap up.'],
        ];
        const markup = captureRenderedLines();
        // task_reaper.py sends both forms with ancestry, a System role and notice details,
        // but without subagent_event or a card_row. They can be the first line of this child's card.
        for (const [index, [code, text]] of phrases.entries()) {
            const ts = `2026-09-16T00:05:0${index + 1}Z`;
            const { delegation_role, parent_task_id, root_task_id } = CHILD;
            const msg = { delegation_role, parent_task_id, root_task_id, task_id,
                chat_id: 2, role: 'system', system_type: 'finalization_notice', is_progress: true,
                narration: false, ts, notice: { code, template: text, details: `internal-detail-${index}` },
                content: text, row_address: `row:2@${ts}#${String(index + 1).repeat(12)}`,
                stored_history_id: `progress:${40 + index}`, reply_author_label: 'System', reply_author_default: true };
            if (index === 0) chat.handlers.get('log')({ chat_id: 2, data: { ...msg, type: 'send_message', direction: 'out', text } });
            else chat.handlers.get('chat')(msg);
            const kid = walkCard(chat.messages(), task_id);
            assert.ok(kid?.classList.contains('subagent'), 'the fallback learned child ancestry without inventing a root');
            expand(kid);
            assert.equal(timelineLines(kid).length, index + 1);
            const rendered = markup().find(html => html.includes(`data-row-address="${msg.row_address}"`));
            assert.ok(rendered?.includes(`data-row-words="${text}"`), 'Reply on this line previews its own notice');
            assert.match(rendered, /data-work-reply-row="system"/);
            assert.doesNotMatch(rendered, /data-row-words="[^"]*internal-detail/);
        }
        assert.equal(systemBubbles(chat.messages()).length, 0);
    } finally { chat.instance.destroy(); restoreDom(chat.prior); }
});

async function replayChat(rows) {
    const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () =>
        String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: rows } : { active_direct_turns: [] } }));
    const ws = { on() { return () => {}; }, isConnected: () => true, send() {} };
    const instance = createChatInstance({ ws, state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} }, chatId: 1, idPrefix: 'chat', mountEl: mount });
    return { prior, instance, messages: () => globalThis.document.byId.get('chat-messages') };
}

test('a live child terminal incident is a row of the child card, not a System bubble', () => {
    const { prior, instance, handlers, working, messages } = openCardChat();
    try {
        working('root-1');
        handlers.get('chat')(lifecycle('running', '2026-09-16T00:00:01Z', 2));
        const kid = walkCard(messages(), 'kid-1');
        assert.ok(kid, 'the lifecycle frame minted the child card');
        expand(kid);
        const before = { lines: timelineLines(kid).length, finished: kid.dataset.finished,
            phase: kid.querySelector('[data-live-phase]')?.textContent };
        handlers.get('chat')({ ...CHILD_INCIDENT, chat_id: 2, content: RECEIPT, ts: '2026-09-16T00:02:00Z' });
        assert.equal(systemBubbles(messages()).length, 0, 'no standalone System bubble in the feed');
        assert.equal(timelineLines(kid).length, before.lines + 1, 'the child card gained exactly one row');
        assert.equal(phasedLines(kid, 'warn').length, 1);
        // The receipt is a fact beside the child's work: it concludes and relabels nothing.
        assert.equal(kid.dataset.finished, before.finished);
        assert.equal(kid.querySelector('[data-live-phase]')?.textContent, before.phase);
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('a live child terminal incident with no card record stays a System row and mints no card', () => {
    const { prior, instance, handlers, messages } = openCardChat();
    try {
        handlers.get('chat')({ ...CHILD_INCIDENT, chat_id: 2, content: RECEIPT, ts: '2026-09-16T00:02:00Z' });
        const bubbles = systemBubbles(messages());
        assert.equal(bubbles.length, 1, 'the fact the page cannot place is still shown');
        assert.match(bubbles[0].innerHTML, /model-provider outage/);
        assert.equal(walkCard(messages(), 'kid-1'), null, 'the receipt is not rendered as the child\'s answer');
        assert.equal(walkCard(messages(), 'root-1'), null, 'and it minted no parent shell');
    } finally { instance?.destroy(); restoreDom(prior); }
});

for (const [label, withScheduledRow] of [['after its card record', true], ['before its card record', false]]) {
    test(`history replay places a child terminal incident that arrives ${label}`, async () => {
        // The child's own rows can be outside the page while the parent's later
        // `failed` lifecycle row still mints the child's record in the same pass.
        const rows = [
            { task_id: 'root-1', role: 'assistant', is_progress: true, text: 'Planning the swarm.', ts: '2026-09-16T00:00:00Z' },
            ...(withScheduledRow ? [lifecycle('scheduled', '2026-09-16T00:00:01Z', 1)] : []),
            { ...CHILD_INCIDENT, text: RECEIPT, ts: '2026-09-16T00:02:00Z',
              history_id: 'h-kid-incident', history_position: { source: 'chat', offset: 3 } },
            lifecycle('failed', '2026-09-16T00:02:01Z', 1),
        ];
        const { prior, instance, messages } = await replayChat(rows);
        try {
            await instance.refreshHistory({ revision: 1 });
            assert.equal(systemBubbles(messages()).length, 0, 'the receipt is not a bubble beside the card');
            const kid = walkCard(messages(), 'kid-1');
            assert.ok(kid, 'the replayed child kept its card');
            expand(kid);
            assert.equal(phasedLines(kid, 'warn').filter((line) =>
                line.dataset.liveLineKey === 'history-h-kid-incident').length, 1);
        } finally { instance?.destroy(); restoreDom(prior); }
    });
}

test('a second history sync keeps a child System row that stays a bubble in its own node (#4549)', async () => {
    // No card record in the page: the escape row. A re-sync moves only a bubble replay now puts in a child's card
    // (childCardRow); a placed host row stays where it is, on screen or off, neither held back nor drawn again.
    const rows = [{ ...CHILD_INCIDENT, text: RECEIPT, ts: '2026-09-16T00:02:00Z',
        history_id: 'h-kid-incident', history_position: { source: 'chat', offset: 3 } }];
    const { prior, instance, messages } = await replayChat(rows);
    try {
        await instance.refreshHistory({ revision: 1 });
        const [first] = systemBubbles(messages());
        assert.ok(first, 'the first sync drew the standalone System row');
        for (const top of [900, 0]) {  // scrolled away, then on screen again
            first.getBoundingClientRect = () => ({ top, bottom: top + 20, left: 0, right: 100, width: 100, height: 20 });
            await instance.refreshHistory({ revision: top ? 2 : 3 });
            const bubbles = systemBubbles(messages());
            assert.equal(bubbles.length, 1, 'the row is still in the feed');
            assert.equal(bubbles[0], first, 'in the node the reader had');
            assert.match(bubbles[0].innerHTML, /model-provider outage/);
        }
    } finally { instance?.destroy(); restoreDom(prior); }
});

// Optional stdin fixture comes from the real Python outbox/dedup/history test.
// The standalone node lane uses the same adversarial revision/timestamp shape.
test('canonical receipt revisions keep one current row through live and history replay', async () => {
    const supplied = process.env.MERGE_RECEIPT_PROJECTION
        ? JSON.parse((await import('node:fs')).readFileSync(process.env.MERGE_RECEIPT_PROJECTION, 'utf8')) : null;
    const current = supplied?.expect || 'merge: merged';
    const base = { chat_id: 7, task_id: 'merge-task', role: 'system', system_type: 'host_progress',
        is_progress: true, narration: false, card_row: 'reviews', card_row_id: 'merge-receipt:r' };
    const merged = { ...base, card_row_revision: 3, content: 'PR #7 merge: merged', ts: '2026-09-16T00:01:00Z' };
    const queued = { ...base, card_row_revision: 2, content: 'PR #7 merge: queued', ts: '2026-09-16T00:02:00Z' };
    const live = supplied?.live || [merged, queued, merged];
    const history = supplied?.history || [merged, queued].map((row, i) => ({ ...row, text: row.content,
        history_id: `h-receipt-${i}`, history_position: { source: 'progress', offset: i } }));
    const opened = openCardChat();
    try {
        opened.working('merge-task');
        const markup = captureRenderedLines();
        for (const row of live) opened.handlers.get('chat')({ ...row, chat_id: 2 });
        // Older unversioned rows (e.g. an old outbox) cannot overwrite a revision either.
        opened.handlers.get('chat')({ ...live[0], card_row_revision: undefined, chat_id: 2,
            content: 'PR #7 merge: queued', ts: '2099-01-01T00:00:00Z' });
        assert.ok(markup().at(-1).includes(current), markup().at(-1));
        assert.equal(phasedLines(walkCard(opened.messages(), 'merge-task'), 'result').length, 1);
    } finally { opened.instance.destroy(); restoreDom(opened.prior); }
    for (const rows of [history, [...history].reverse()]) {
        const replay = await replayChat([{ task_id: 'merge-task', is_progress: true,
            text: 'Reading the PR.', ts: '2026-09-16T00:00:00Z' }, ...rows.map(row => ({ ...row, chat_id: 1 }))]);
        try {
            const markup = captureRenderedLines();
            await replay.instance.refreshHistory({ revision: 1 });
            assert.ok(markup().at(-1).includes(current), markup().at(-1));
            assert.equal(phasedLines(walkCard(replay.messages(), 'merge-task'), 'result').length, 1);
        } finally { replay.instance.destroy(); restoreDom(replay.prior); }
    }
});

// This test needs the real endpoint's bounded selection, not hand-reordered frames.
test('cold bounded receipt history renders canonical truth in a new Chat', {
    skip: !process.env.COLD_RECEIPT_PROJECTION,
}, async () => {
    const { payload, selected } = JSON.parse((await import('node:fs'))
        .readFileSync(process.env.COLD_RECEIPT_PROJECTION, 'utf8'));
    assert.equal(selected.length, 60);
    assert.deepEqual(selected.filter(row => row.card_row_id).map(row => row.card_row_revision), [2]);
    const replay = await replayChat(payload.messages);
    try {
        const markup = captureRenderedLines();
        await replay.instance.refreshHistory({ revision: 1 });
        assert.match(markup().join('\n'), /merge: merged/);
        assert.doesNotMatch(markup().join('\n'), /merge: queued/);
        assert.equal(phasedLines(walkCard(replay.messages(), 'merge-task'), 'result').length, 1);
    } finally { replay.instance.destroy(); restoreDom(replay.prior); }
});

// A row's task_id names its target, not its speaker or its end. A routing notice
// for a child is the issuing chat's own System row; the child's typed words are
// lines of its card and conclude nothing; only its final does; its photo stands
// alone. Words said again are said again: another line, live as on reload.
// tests/test_project_child_words_placement.py supplies the exact frames and
// history rows its real producers and the real history endpoint wrote.
const KID = { subagent_task_id: 'kid-1', root_task_id: 'root-1', parent_task_id: 'root-1',
    delegation_role: 'subagent', subagent_role: 'researcher' };
const childWords = () => {
    if (process.env.CHILD_WORDS_PROJECTION) {
        return JSON.parse(readFileSync(process.env.CHILD_WORDS_PROJECTION, 'utf8'));
    }
    const ts = (second) => `2026-10-11T12:00:${String(second).padStart(2, '0')}+00:00`;
    const said = (content) => ({ content, markdown: true, system_type: 'proactive_message', task_id: 'kid-1', ...KID });
    const live = [
        { is_progress: true, content: 'Reading the brief.', task_id: 'root-1', cancelable: true },
        { content: 'ROOT_ANSWER: the scout is on it.', task_id: 'root-1' },
        { is_progress: true, content: 'Listing the repository root.', task_id: 'kid-1', ...KID },
        // The same words again, right away and later on, as the producer test sends them.
        ...['CHILD_WORDS_1: halfway through.', 'CHILD_WORDS_2: found the README.', 'CHILD_WORDS_2: found the README.',
            'CHILD_WORDS_1: halfway through.'].map(said),
        { role: 'system', content: 'Task · Not delivered: that task is a helper of another task',
            system_type: 'steer_not_delivered', task_id: 'kid-1' },
        { content: 'CHILD_FINAL: root listed.', task_id: 'kid-1', ...KID },
    ].map((frame, index) => ({ type: 'chat', role: 'assistant', is_progress: false, narration: false, ...frame, ts: ts(index) }));
    const stored = ({ type, content, chat_id, ...row }, offset) => ({ ...row, text: content, system_type: row.system_type || '',
        history_id: `${row.is_progress ? 'progress' : 'chat'}:${offset}`,
        history_position: { source: row.is_progress ? 'progress' : 'chat', offset } });
    const photo = { role: 'assistant', is_progress: false, system_type: 'photo', msg_type: 'photo', mime: 'image/png',
        text: 'CHILD_PHOTO', caption: 'CHILD_PHOTO', download_url: `/api/tasks/kid-1/artifacts/chat-media-${'a'.repeat(64)}.png`,
        task_id: 'kid-1', ...KID, ts: ts(live.length - 1), history_id: 'chat:99', history_position: { source: 'chat', offset: 99 } };
    const history = live.map(stored);
    // Like the real producer, the photo precedes the final. A render failure
    // there must not leave the rest of a reload silently untested.
    history.splice(history.length - 1, 0, photo);
    return { live, history, running_history: live.slice(0, -1).map(stored) };
};
const feedBubbles = (messages, text) => messages.children.filter((node) => node.classList.contains('chat-bubble')
    && String(node.innerHTML).includes(text));
// A photo stays outside the card; its item-owned controls must render before the final.
const lineKeysOf = (history, test) => history.filter(test)
    .map((row) => `history-${row.history_id.replace(/[^A-Za-z0-9_-]/g, '-')}`);
const isPhoto = (row) => row.msg_type === 'photo';
const isWords = (row) => row.system_type === 'proactive_message';
// The child's words each mounted line of its card shows, in order, read from the markup
// last built for the line's key.
const wordsOn = (card, markup) => {
    const latest = new Map();
    for (const html of markup()) {
        for (const part of html.split('data-live-line-key="').slice(1)) latest.set(part.slice(0, part.indexOf('"')), part);
    }
    return timelineLines(card).map((line) => /CHILD_WORDS_\d: [^<]*/.exec(latest.get(line.dataset.liveLineKey) || '')?.[0])
        .filter(Boolean);
};

for (const ordering of ['history-first/live', 'live/history/redelivery']) {
    test(`child words: ${ordering} keeps one line per occurrence while the child is running`, async () => {
        const { live, history, running_history } = childWords();
        const frames = live.filter(isWords).map((frame) => ({ ...frame, chat_id: 2 }));
        const said = frames.map((frame) => frame.content);
        const sourceIds = running_history.filter(isWords).map((row) => row.history_id);
        assert.equal(new Set(sourceIds).size, said.length, 'each send has its own stored source row');
        assert.equal(new Set(frames.map((frame) => frame.ts)).size, said.length);
        let page = running_history;
        const { prior, instance, handlers, messages } = openCardChat(async (url) => ({ ok: true, json: async () =>
            (String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: page } : { active_direct_turns: [] }) }));
        try {
            const markup = captureRenderedLines();
            if (ordering.startsWith('live/')) {
                for (const frame of live.filter((row) => row.is_progress)) handlers.get('chat')({ ...frame, chat_id: 2 });
                for (const frame of frames) handlers.get('chat')(frame);
            }
            await instance.refreshHistory({ revision: 1 });
            const kid = walkCard(messages(), 'kid-1');
            expand(kid);
            assert.equal(kid.dataset.finished, '0', 'the read observes a running child');
            assert.deepEqual(wordsOn(kid, markup), said);
            const lines = timelineLines(kid);
            const adoptedIds = () => timelineLines(kid).map((line) => line.dataset.historyId)
                .filter((id) => sourceIds.includes(id));
            assert.deepEqual(adoptedIds(), sourceIds, 'source identity survives live adoption as well as history insertion');
            for (let delivery = 0; delivery < 2; delivery += 1) {
                for (const frame of frames) handlers.get('chat')({ ...frame });
                assert.deepEqual(wordsOn(kid, markup), said, 'the delayed or redelivered frame is the same occurrence');
                assert.deepEqual(timelineLines(kid), lines, 'redelivery preserves the mounted lines');
                assert.equal(kid.dataset.finished, '0');
            }
            await instance.refreshHistory({ revision: 2 });
            assert.deepEqual(wordsOn(kid, markup), said);
            assert.deepEqual(adoptedIds(), sourceIds);
            const final = live.find((frame) => String(frame.content).startsWith('CHILD_FINAL'));
            handlers.get('chat')({ ...final, chat_id: 2 });
            assert.equal(kid.dataset.finished, '1', 'only the final concludes it');
            assert.deepEqual(wordsOn(kid, markup), said, 'the final stands beside every occurrence');
            assert.ok(markup().some((html) => html.includes('CHILD_FINAL')));
            page = history;
            await instance.refreshHistory({ revision: 3 });
            const concludedLines = timelineLines(kid).length;
            for (const frame of frames) handlers.get('chat')({ ...frame });
            assert.deepEqual(wordsOn(kid, markup), said);
            assert.equal(timelineLines(kid).length, concludedLines);
            assert.equal(kid.dataset.finished, '1');
            assert.equal(feedBubbles(messages(), 'CHILD_WORDS').length, 0);
        } finally { instance?.destroy(); restoreDom(prior); }
    });
}

test('child words: a routing notice for a running child is neither its words nor its end', () => {
    const { live } = childWords();
    const frames = live.map((frame) => ({ ...frame, chat_id: 2 }));
    const { prior, instance, handlers, messages } = openCardChat();
    try {
        for (const frame of frames.filter((row) => row.is_progress)) handlers.get('chat')(frame);
        const kid = walkCard(messages(), 'kid-1');
        assert.ok(kid, 'the child\'s progress minted its card');
        expand(kid);
        const lines = timelineLines(kid).length;
        handlers.get('chat')(frames.find((row) => row.system_type === 'steer_not_delivered'));
        assert.equal(kid.dataset.finished, '0', 'the refused child is still working');
        assert.equal(timelineLines(kid).length, lines, 'and its card gained nothing');
        assert.equal(feedBubbles(messages(), 'Not delivered').length, 1, 'the notice is the issuing chat\'s own row');
        assert.ok(systemBubbles(messages()).some((node) => node.innerHTML.includes('Not delivered')));
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('child words: live, then a reconnect, keep a routing notice alone and the child\'s words in its card', async () => {
    const { live, history } = childWords();
    const frames = live.map((frame) => ({ ...frame, chat_id: 2 }));
    const at = (token) => frames.findIndex((frame) => String(frame.content).includes(token));
    const { prior, instance, handlers, messages } = openCardChat(async (url) => ({ ok: true, json: async () =>
        (String(url).startsWith('/api/chat/history') ? { messages: history } : { active_direct_turns: [] }) }));
    const deliver = (from, to) => frames.slice(at(from), to ? at(to) : undefined)
        .forEach((frame) => handlers.get('chat')(frame));
    try {
        const markup = captureRenderedLines();
        deliver('Reading the brief', 'CHILD_WORDS_1');
        const kid = walkCard(messages(), 'kid-1');
        assert.ok(kid, 'the child\'s progress minted its card');
        expand(kid);
        const lines = timelineLines(kid).length;
        const said = frames.filter(isWords).length;
        deliver('CHILD_WORDS_1', 'Not delivered');
        assert.equal(kid.dataset.finished, '0', 'the child\'s words conclude nothing');
        assert.equal(timelineLines(kid).length, lines + said, 'each of its words is a line of its card');
        assert.ok(['CHILD_WORDS_1', 'CHILD_WORDS_2'].every((token) => markup().some((html) => html.includes(token))));
        assert.equal(feedBubbles(messages(), 'CHILD_WORDS').length, 0, 'and none is a conversation bubble');
        deliver('Not delivered', 'CHILD_FINAL');
        assert.equal(feedBubbles(messages(), 'Not delivered').length, 1, 'the notice is the issuing chat\'s own row');
        assert.ok(systemBubbles(messages()).some((node) => node.innerHTML.includes('Not delivered')));
        assert.equal(kid.dataset.finished, '0', 'and it borrows nothing from the child it names');
        assert.equal(timelineLines(kid).length, lines + said);
        deliver('CHILD_FINAL');
        assert.equal(kid.dataset.finished, '1', 'only the child\'s final concludes its card');
        // This stream carries chat frames only, no task_done log frame: a reconnect adds the
        // child's stored terminal status as its lifecycle line, and nothing else.
        const content = (card) => timelineLines(card)
            .filter((line) => !String(line.dataset.liveLineKey).startsWith('terminal-subagent-lifecycle-'));
        const settled = content(kid).length;
        await instance.refreshHistory({ revision: 2 });
        const reread = walkCard(messages(), 'kid-1');
        expand(reread);
        assert.equal(content(reread).length, settled, 'the stored rows adopt their live lines');
        assert.equal(reread.dataset.finished, '1');
        assert.equal(feedBubbles(messages(), 'Not delivered').length, 1, 'the notice is drawn once');
        assert.equal(feedBubbles(messages(), 'CHILD_WORDS').length, 0);
        const photo = lineKeysOf(history, isPhoto);
        assert.equal(photo.length, 1);
        assert.ok(!timelineLines(reread).some((line) => photo.includes(line.dataset.liveLineKey)),
            'the child\'s photo is never a line of its card');
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('child words: words delivered after the child\'s final keep a line of their own, not its result', async () => {
    // The final-answer shortcut may ship a child's final ahead of its still-buffered words.
    const { live, history } = childWords();
    const frames = live.map((frame) => ({ ...frame, chat_id: 2 }));
    const late = frames.find((frame) => String(frame.content).startsWith('CHILD_WORDS_2'));
    const { prior, instance, handlers, messages } = openCardChat(async (url) => ({ ok: true, json: async () =>
        (String(url).startsWith('/api/chat/history') ? { messages: history } : { active_direct_turns: [] }) }));
    try {
        for (const frame of frames.filter((row) => row !== late)) handlers.get('chat')(frame);
        const kid = walkCard(messages(), 'kid-1');
        expand(kid);
        assert.equal(kid.dataset.finished, '1');
        const lines = timelineLines(kid).length;
        handlers.get('chat')(late);
        assert.equal(timelineLines(kid).length, lines + 1, 'a line of its own, beside the kept result and the same words said later');
        assert.equal(kid.dataset.finished, '1', 'the child stays concluded');
        assert.equal(feedBubbles(messages(), 'CHILD_WORDS').length, 0);
        const content = (card) => timelineLines(card)
            .filter((line) => !String(line.dataset.liveLineKey).startsWith('terminal-subagent-lifecycle-'));
        const settled = content(kid).length;
        await instance.refreshHistory({ revision: 2 });
        const reread = walkCard(messages(), 'kid-1');
        expand(reread);
        assert.equal(content(reread).length, settled, 'a reconnect draws nothing twice');
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('child words: a reload places the same rows the same way', async () => {
    const { history } = childWords();
    const { prior, instance, messages } = await replayChat(history.map((row) => ({ ...row, chat_id: 1 })));
    try {
        await instance.refreshHistory({ revision: 1 });
        const kid = walkCard(messages(), 'kid-1');
        assert.ok(kid, 'the replayed child kept its card');
        expand(kid);
        const words = lineKeysOf(history, (row) => String(row.text).startsWith('CHILD_WORDS'));
        assert.equal(words.length, 4);
        assert.deepEqual(timelineLines(kid).map((line) => line.dataset.liveLineKey).filter((key) => words.includes(key)),
            words, 'each stored word is one line of the child\'s card');
        assert.equal(feedBubbles(messages(), 'CHILD_WORDS').length, 0, 'never a conversation bubble');
        assert.equal(kid.dataset.finished, '1', 'the stored final concludes the child');
        const photos = feedBubbles(messages(), 'CHILD_PHOTO');
        assert.equal(photos.length, 1, 'the photo before the final was rendered, not skipped');
        const figure = photos[0].querySelector('.chat-gallery-item');
        assert.ok(figure?.querySelector('summary'), 'the photo menu belongs to its figure');
        assert.ok(figure.querySelector('[data-photo-action="open"]'));
        assert.equal(feedBubbles(messages(), 'Not delivered').length, 1, 'the notice stays a row of its own');
        assert.ok(systemBubbles(messages()).some((node) => node.innerHTML.includes('Not delivered')));
        const photo = lineKeysOf(history, isPhoto);
        assert.ok(!timelineLines(kid).some((line) => photo.includes(line.dataset.liveLineKey)),
            'the child\'s photo is never a line of its card');
        assert.equal(feedBubbles(messages(), 'ROOT_ANSWER').length, 1);
    } finally { instance?.destroy(); restoreDom(prior); }
});

test('child words: the same words said again are another line, live as on reload; a frame delivered again is not', async () => {
    const { live, history } = childWords();
    const frames = live.map((frame) => ({ ...frame, chat_id: 2 }));
    const said = frames.filter(isWords).map((frame) => String(frame.content).trim());
    assert.ok(new Set(said).size < said.length, 'the child said some of its words again');
    const final = frames.find((frame) => String(frame.content).startsWith('CHILD_FINAL'));
    const { prior, instance, handlers, messages } = openCardChat(async (url) => ({ ok: true, json: async () =>
        (String(url).startsWith('/api/chat/history') ? { messages: history } : { active_direct_turns: [] }) }));
    try {
        const markup = captureRenderedLines();
        for (const frame of frames.filter((row) => row !== final)) handlers.get('chat')(frame);
        const kid = walkCard(messages(), 'kid-1');
        expand(kid);
        assert.deepEqual(wordsOn(kid, markup), said, 'each time it spoke is one line, in the order it spoke');
        const lines = timelineLines(kid).length;
        for (const frame of frames.filter(isWords)) handlers.get('chat')({ ...frame });
        assert.equal(timelineLines(kid).length, lines, 'the same frame delivered again is no new words');
        handlers.get('chat')(final);
        assert.equal(kid.dataset.finished, '1');
        assert.deepEqual(wordsOn(kid, markup), said, 'its final keeps every line it spoke');
        const content = (card) => timelineLines(card)
            .filter((line) => !String(line.dataset.liveLineKey).startsWith('terminal-subagent-lifecycle-'));
        const settled = content(kid).length;
        await instance.refreshHistory({ revision: 2 });
        const reread = walkCard(messages(), 'kid-1');
        expand(reread);
        assert.equal(content(reread).length, settled, 'each stored row adopts its own live line');
        assert.deepEqual(wordsOn(reread, markup), said);
    } finally { instance?.destroy(); restoreDom(prior); }
    const reload = await replayChat(history.map((row) => ({ ...row, chat_id: 1 })));
    try {
        await reload.instance.refreshHistory({ revision: 1 });
        const kid = walkCard(reload.messages(), 'kid-1');
        expand(kid);
        const words = lineKeysOf(history, isWords);
        assert.equal(timelineLines(kid).filter((line) => words.includes(line.dataset.liveLineKey)).length, said.length,
            'a reload draws as many lines as were drawn live');
    } finally { reload.instance.destroy(); restoreDom(reload.prior); }
});

// A later review changes the passive projection, not the merge receipt's revision or row identity.
test('a retained merge row refreshes its later review and report without another card or message', async () => {
    const supplied = process.env.LATE_MERGE_PROJECTION
        ? JSON.parse(readFileSync(process.env.LATE_MERGE_PROJECTION, 'utf8')) : null;
    const old = supplied?.before || { task_id: 'merge-task', role: 'system', system_type: 'host_progress',
        is_progress: true, card_row: 'reviews', card_row_id: 'merge-receipt:r', card_row_revision: 2,
        history_id: 'h-receipt', ts: '2026-09-16T00:01:00Z',
        text: '⚠️ PR #7 merge: merged · earlier version reviewed\nThis review was for earlier code; it does not cover what merged.' };
    const current = supplied?.after || { ...old, text: old.text + '\nIts later review: FAIL.',
        late_evidence: { kind: 'merge_review', record_id: 'review', revision: 2, verdict: 'FAIL',
            review_source: { task_id: 'merge-task', record_id: 'review', seat_id: 'critic',
                role: 'response', part: 'change', sha256: 'a'.repeat(64) } } };
    const rows = [{ task_id: 'merge-task', is_progress: true, text: 'Reading the PR.',
        ts: '2026-09-16T00:00:00Z' }, { ...old, chat_id: 1 }];
    const replay = await replayChat(rows);
    try {
        const markup = captureRenderedLines();
        await replay.instance.refreshHistory({ revision: 1 });
        const card = walkCard(replay.messages(), 'merge-task');
        assert.doesNotMatch(markup().at(-1), /Its later review/);
        rows[1] = { ...current, chat_id: 1 };
        await replay.instance.refreshHistory({ revision: 2 });
        assert.equal(walkCard(replay.messages(), 'merge-task'), card);
        const rendered = markup().at(-1);
        assert.match(rendered, /Its later review: FAIL/);
        assert.match(rendered, /data-body-format="text"/, 'coverage and later review keep their visible line break');
        assert.match(rendered, /href="\/api\/tasks\/[^" ]+\/reviews\/[^" ]+"/);
        assert.match(rendered, /download="review\.txt"/, 'the report is saved under a name a program opens');
        assert.ok(rendered.indexOf('merge: merged') < rendered.indexOf('Its later review: FAIL'));
        const [head, detail] = old.text.replace(/^⚠️ /u, 'Warning: ').split('\n'); // the carrier badge becomes a severity word in the card
        assert.ok(rendered.includes(`class="chat-live-line-title">${head}</span>`), 'the receipt keeps its head');
        const label = head.split(' · ')[1];
        if (label) assert.equal(rendered.split(label).length - 1, 1, 'coverage is labelled once, in the head');
        if (detail) {
            assert.ok(rendered.indexOf('chat-live-line-body') < rendered.indexOf(detail), 'coverage stays in details');
            assert.ok(rendered.indexOf(detail) < rendered.indexOf('Its later review: FAIL'), 'the late FAIL follows coverage');
        }
        assert.equal(phasedLines(card, 'result').length, 1);
        assert.equal(systemBubbles(replay.messages()).length, 0);
        rows[1] = { ...current, chat_id: 1, text: old.text,
            late_evidence: { ...current.late_evidence, revision: current.late_evidence.revision + 1,
                verdict: 'PASS', review_source: undefined } };
        await replay.instance.refreshHistory({ revision: 3 });
        assert.doesNotMatch(markup().at(-1), /Its later review: FAIL|data-live-line-evidence/);
        rows[1] = { ...current, chat_id: 1 };
        await replay.instance.refreshHistory({ revision: 4 });
        assert.doesNotMatch(markup().at(-1), /Its later review: FAIL|data-live-line-evidence/, 'an older review cannot replace the newer read');
    } finally { replay.instance.destroy(); restoreDom(replay.prior); }
});

test('a displayed unaddressed merge projection adopts its equal-revision host address in place on live and replay without replacing its DOM node', async () => {
    const addr = 'row:1@2026-09-16T00:02:00Z#abcdef012345';
    const text = '⚠️ PR #7 merge: refused\nBranch protection rejected the merge.';
    const projected = {
        chat_id: 1, task_id: 'merge-task', role: 'system', system_type: 'host_progress',
        is_progress: true, card_row: 'reviews', card_row_id: 'merge-receipt:r', card_row_revision: 2,
        history_id: 'progress:1', history_position: { source: 'progress', offset: 1 },
        ts: '2026-09-16T00:01:00Z', text,
    };
    const genuine = {
        ...projected, history_id: 'progress:2', history_position: { source: 'progress', offset: 2 },
        ts: '2026-09-16T00:02:00Z', row_address: addr,
    };
    const seed = [{ chat_id: 1, task_id: 'merge-task', is_progress: true, text: 'Reading the PR.',
        history_id: 'progress:0', history_position: { source: 'progress', offset: 0 }, ts: '2026-09-16T00:00:00Z' }];

    // Live adoption on an already-rendered projected row keeps the exact DOM node and lineKey stable.
    let history = [...seed, projected].map((row) => ({ ...row, chat_id: 2 }));
    const liveChat = openCardChat(async (url) => ({ ok: true, json: async () =>
        (String(url).startsWith('/api/chat/history')
            ? { profile_scope: PREVIEW_SCOPE, messages: history } : { active_direct_turns: [] }) }));
    try {
        const markup = captureRenderedLines();
        await liveChat.instance.refreshHistory({ revision: 1 });
        const card = walkCard(liveChat.messages(), 'merge-task');
        expand(card);
        const line = phasedLines(card, 'result')[0];
        assert.ok(line, 'projected receipt line rendered');
        const lineKey = line.dataset.liveLineKey;
        assert.doesNotMatch(markup().at(-1), /data-row-address=/);
        assert.match(markup().at(-1), /data-source-history-id="progress:1"/);
        const beforeBad = markup().length;
        // Mismatched equal-revision live frame must be rejected (no re-render, no address).
        liveChat.handlers.get('chat')({
            ...genuine, chat_id: 2, history_id: undefined, history_position: undefined,
            content: '⚠️ PR #7 merge: refused\nDifferent reason.', text: '⚠️ PR #7 merge: refused\nDifferent reason.',
        });
        assert.equal(markup().length, beforeBad, 'mismatched equal-revision live frame is skipped');
        assert.equal(phasedLines(card, 'result')[0], line);
        // Genuine equal-revision live frame adopts address in place on the same DOM node and lineKey.
        liveChat.handlers.get('chat')({ ...genuine, chat_id: 2, history_id: undefined, history_position: undefined, content: text });
        assert.equal(phasedLines(card, 'result').length, 1);
        assert.equal(phasedLines(card, 'result')[0], line, 'same DOM node preserved in place');
        assert.match(markup().at(-1), new RegExp(`data-live-line-key="${lineKey}"`));
        assert.match(markup().at(-1), new RegExp(`data-row-address="${addr}"`));
        assert.match(markup().at(-1), /data-work-reply-row="system"/);
        // Subsequent replay of the canonical stored row reconciles sourceHistoryId on the same DOM node.
        history = [...seed, genuine].map((row) => ({ ...row, chat_id: 2 }));
        await liveChat.instance.refreshHistory({ revision: 2 });
        assert.equal(phasedLines(card, 'result')[0], line);
        assert.match(markup().at(-1), new RegExp(`data-live-line-key="${lineKey}"`));
        assert.match(markup().at(-1), new RegExp(`data-row-address="${addr}"`));
        assert.match(markup().at(-1), /data-source-history-id="progress:2"/);
    } finally { liveChat.instance?.destroy(); restoreDom(liveChat.prior); }

    // Replay adoption directly from projected history to genuine history preserves the DOM node and lineKey too.
    const replayRows = [...seed, projected];
    const replay = await replayChat(replayRows);
    try {
        const markup = captureRenderedLines();
        await replay.instance.refreshHistory({ revision: 1 });
        const card = walkCard(replay.messages(), 'merge-task');
        expand(card);
        const line = phasedLines(card, 'result')[0];
        const lineKey = line.dataset.liveLineKey;
        assert.doesNotMatch(markup().at(-1), /data-row-address=/);
        replayRows[1] = genuine;
        await replay.instance.refreshHistory({ revision: 2 });
        assert.equal(phasedLines(card, 'result').length, 1);
        assert.equal(phasedLines(card, 'result')[0], line, 'replay adoption keeps the same DOM node');
        assert.match(markup().at(-1), new RegExp(`data-live-line-key="${lineKey}"`));
        assert.match(markup().at(-1), new RegExp(`data-row-address="${addr}"`));
        assert.match(markup().at(-1), /data-work-reply-row="system"/);
        assert.match(markup().at(-1), /data-source-history-id="progress:2"/);
    } finally { replay.instance.destroy(); restoreDom(replay.prior); }
});

// #4549: a settled child's report whose own lifecycle and parent lie outside the page keeps its lineage
// (gateway/history.py): the reader's own card shows it, alone while its parent has no evidence here (A5), never a
// bubble of the conversation; the older page that brings the parent nests that card, its report shown once. These are
// the rows the real endpoint emits for that page (tests/test_chat_history_lineage_anchor.py).
const ENDED = { task_terminal_status: 'completed', outcome_phase: 'done', outcome_final: true,
    outcome_axes: { lifecycle: { status: 'completed' } } };
const readerReport = (n, offset) => ({ chat_id: 1, role: 'assistant', is_progress: false, system_type: '', markdown: false,
    text: `READER_${n}_REPORT: every finding, word for word.`, ts: `2026-06-05T00:00:1${n}Z`, task_id: `reader${n}`,
    subagent_task_id: `reader${n}`, parent_task_id: 'reader', root_task_id: 'root', delegation_role: 'subagent',
    subagent_role: 'reader', ...ENDED, row_address: `row:1@2026-06-05T00:00:1${n}Z#r${n}`, history_id: `chat:${offset}`,
    history_position: { source: 'chat', offset } });

// A child card's lines without its lifecycle line: each line of its words by its row, and its answer by the row it shows.
// Each attempt ends on one line at most (#6276).
const endingOf = (key, id) => String(key).match(new RegExp(`^terminal-subagent-lifecycle-${id}-([^-]+)-`))?.[1];
const wordLines = (card, id) => {
    const lines = timelineLines(card), endings = lines.map((line) => endingOf(line.dataset.liveLineKey, id)).filter(Boolean);
    assert.equal(new Set(endings).size, endings.length, `one ending line per attempt (${endings})`);
    return lines.filter((line) => !endingOf(line.dataset.liveLineKey, id))
        .map((line) => (line.dataset.sourceHistoryId ? `answer ${line.dataset.sourceHistoryId}` : line.dataset.liveLineKey));
};

test('a settled child\'s report below the floor is its own card, never a bubble; its parent on an older page nests it (#4549)', async () => {
    const digest = { chat_id: 1, role: 'assistant', is_progress: false, system_type: '', markdown: false, text: 'ROOT_DIGEST',
        ts: '2026-06-05T00:00:20Z', task_id: 'root', root_task_id: 'root', delegation_role: 'root', ...ENDED,
        row_address: 'row:1@2026-06-05T00:00:20Z#root', history_id: 'chat:300', history_position: { source: 'chat', offset: 300 } };
    // The older page holds the reader that delegated them (a child of the root), as its own lifecycle row.
    const parent = { chat_id: 1, role: 'assistant', is_progress: true, system_type: '', narration: false, task_id: 'reader',
        subagent_task_id: 'reader', parent_task_id: 'root', root_task_id: 'root', delegation_role: 'subagent',
        subagent_role: 'reader', subagent_event: 'cancelled', task_terminal_status: 'cancelled', text: 'reader cancelled',
        ts: '2026-06-05T00:00:09Z', history_id: 'progress:9', history_position: { source: 'progress', offset: 9 } };
    // Each reader's early words, a typed note and plain words: lines of its card, neither its ending.
    const early = [[1, 50, 'proactive_message'], [2, 60, '']].map(([n, offset, kind]) => {
        const { task_terminal_status: _status, outcome_phase: _phase, outcome_final: _final, outcome_axes: _axes, ...row }
            = readerReport(n, offset);
        return { ...row, system_type: kind, text: `READER_${n}_EARLY_WORDS`, ts: `2026-06-05T00:00:0${4 + n}Z`,
            row_address: `row:1@2026-06-05T00:00:0${4 + n}Z#e${n}` };
    });
    const calls = [];
    const { prior, mount } = installDom(async (url) => {
        if (!String(url).startsWith('/api/chat/history')) return { ok: true, json: async () => ({ active_direct_turns: [] }) };
        const cursor = new URL(url, 'http://local').searchParams.get('cursor');
        calls.push(cursor);
        return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE,
            messages: cursor ? [parent] : [...early, readerReport(1, 100), readerReport(2, 200), digest],
            page_cursor: cursor || 'page:0', next_cursor: cursor ? null : 'page:1', has_more: !cursor,
            window: { complete: false, truncated_by: ['quota'] } }) };
    });
    let instance;
    try {
        instance = createChatInstance({ ws: { on() { return () => {}; }, isConnected: () => true, send() {} },
            state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
            stateSnapshots: { begin: () => ({ generation: 1 }), gate() { return Promise.resolve(this.begin()); },
                isCurrent: () => true, apply() {} }, chatId: 1, idPrefix: 'chat', mountEl: mount });
        const markup = captureRenderedLines();
        await instance.refreshHistory({ revision: 1 });
        const messages = globalThis.document.byId.get('chat-messages');
        assert.equal(feedBubbles(messages, '_REPORT').length, 0, 'no report is a bubble of the conversation');
        assert.equal(feedBubbles(messages, '_EARLY_WORDS').length, 0, 'nor are the words before it');
        assert.equal(feedBubbles(messages, 'ROOT_DIGEST').length, 1, 'the root\'s digest is its one answer');
        assert.equal(walkCard(messages, 'reader'), null, 'the off-page parent has no card, Working or otherwise');
        const cards = [1, 2].map((n) => walkCard(messages, `reader${n}`));
        for (const card of cards) {
            assert.ok(card, 'each reader has its own card');
            assert.equal(card.parentNode, messages, 'shown on its own while its parent has no evidence here (A5)');
            assert.equal(card.dataset.finished, '1');
            assert.equal(card.querySelector('[data-live-phase]')?.dataset.phase, 'done');
            expand(card);
        }
        for (const [index, n] of [1, 2].entries()) {
            assert.ok(markup().some((html) => html.includes(`READER_${n}_REPORT: every finding, word for word.`)),
                'the whole report is in its card');
            assert.ok(markup().some((html) => html.includes(`READER_${n}_EARLY_WORDS`)), 'beside the words before it');
            assert.deepEqual(wordLines(cards[index], `reader${n}`), [`history-chat-${40 + n * 10}`, `answer chat:${n * 100}`],
                'the early words, typed or plain, are a line of their own; the one answer is the report');
        }
        const lines = cards.map((card) => timelineLines(card).length);
        const button = messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
        for (const handler of button.listeners.get('click')) await handler({ target: button });
        assert.deepEqual(calls, [null, 'page:1']);
        for (const [index, n] of [1, 2].entries()) {
            const card = walkCard(messages, `reader${n}`);
            assert.equal(card, cards[index], 'the card keeps its node');
            assert.equal(card.parentNode?.dataset?.subagentsFor, 'reader', 'and nests under its parent now');
            assert.equal(timelineLines(card).length, lines[index], 'its report is not drawn again');
        }
        assert.equal(feedBubbles(messages, '_REPORT').length, 0);
    } finally { instance?.destroy(); restoreDom(prior); }
});

// The same child through any reads: rows carry the facts of the page that brought them (the server ends a page's latest
// plain row only), and no read decides which row is the answer or takes a saved word away.
const PAR = { chat_id: 1, parent_task_id: 'par', root_task_id: 'root', delegation_role: 'subagent', subagent_role: 'reader' };
const kidRow = (offset, text, extra = {}) => ({ role: 'assistant', is_progress: false, system_type: '', markdown: false, text,
    task_id: 'kid', subagent_task_id: 'kid', ...PAR, ts: `2026-06-05T00:00:${offset}Z`, row_address: `row:1@2026-06-05T00:00:${offset}Z#${offset}`,
    history_id: `chat:${offset}`, history_position: { source: 'chat', offset }, ...extra });
const liveOf = ({ history_id: _id, history_position: _at, task_phase: _phase, ...row }) => ({ ...row, content: row.text });
async function kidRoom(read, act, stored = null) {
    const { prior, mount } = installDom(async (url) => {
        if (stored && String(url).startsWith('/api/tasks/kid')) return { ok: true, json: async () => stored };
        if (!String(url).startsWith('/api/chat/history')) return { ok: true, json: async () => ({ active_direct_turns: [] }) };
        const cursor = new URL(url, 'http://local').searchParams.get('cursor');
        return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, page_cursor: cursor || 'page:0', next_cursor: null,
            has_more: false, window: { complete: true, truncated_by: [] }, ...read(cursor) }) };
    });
    const handlers = new Map();
    let instance, revision = 0;
    try {
        instance = createChatInstance({ ws: { on(type, fn) { handlers.set(type, fn); return () => {}; }, isConnected: () => true, send() {} },
            state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
            stateSnapshots: { begin: () => ({ generation: 1 }), gate() { return Promise.resolve(this.begin()); },
                isCurrent: () => true, apply() {} }, chatId: 1, idPrefix: 'chat', mountEl: mount });
        const messages = globalThis.document.byId.get('chat-messages'), markup = captureRenderedLines();
        const card = () => walkCard(messages, 'kid');
        await act({ messages, card, markup, live: (row) => handlers.get('chat')(liveOf(row)),
            log: (data) => handlers.get('log')({ chat_id: 1, data }),
            refresh: () => instance.refreshHistory({ revision: ++revision }),
            census: (activities) => instance.hydrateStateSnapshot({ active_chat_activities: activities, active_chat_activities_complete: true,
                supervisor_ready: true }),
            older: async () => { const button = messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
                for (const handler of button.listeners.get('click')) await handler({ target: button }); },
            lines: () => { if (card().dataset.expanded !== '1') expand(card()); return wordLines(card(), 'kid'); },
            says: (text) => markup().some((html) => html.includes(text)), phase: () => card().querySelector('[data-live-phase]')?.dataset.phase });
        assert.equal(feedBubbles(messages, 'KID_').length, 0, 'none of its words is a bubble of the conversation');
    } finally { instance?.destroy(); restoreDom(prior); }
}
const EARLY = kidRow(10, 'KID_EARLY_WORDS'), REPORT = kidRow(20, 'KID_REPORT', ENDED);
const CARRIER = { ...kidRow(15, 'kid running', { ...ENDED, subagent_event: 'running' }), is_progress: true, history_id: 'progress:15',
    history_position: { source: 'progress', offset: 15 } };

for (const [name, pages] of [
    ['one page, its ending stamped on the report', [[EARLY, REPORT]]],
    ['one page, its ending on a lifecycle row and on neither', [[EARLY, CARRIER, kidRow(20, 'KID_REPORT')]]],
    ['the report, then an older page that ends the early words', [[REPORT], [{ ...EARLY, ...ENDED }]]],
    ['the early words alone, then a read that brings the report too', [[{ ...EARLY, ...ENDED }], null, [EARLY, REPORT]]],
    ['the early words alone, then a read of the report alone', [[{ ...EARLY, ...ENDED }], null, [REPORT]]],
]) test(`a settled child's early plain words stay a line beside its one answer: ${name} (#4549)`, async () => {
    let newest = pages[0];
    await kidRoom((cursor) => (cursor ? { messages: pages[1] }
        : { messages: newest, ...(pages[1] ? { next_cursor: 'page:1', has_more: true } : {}) }), async (room) => {
        await room.refresh();
        if (pages[1]) await room.older();
        if (pages[2]) { newest = pages[2]; await room.refresh(); }
        assert.deepEqual(room.lines().filter((line) => line !== 'history-progress-15'), ['history-chat-10', 'answer chat:20']);
        for (const text of ['KID_EARLY_WORDS', 'KID_REPORT']) assert.ok(room.says(text), `${text} is shown`);
        assert.equal(room.card().dataset.finished, '1');
        assert.equal(room.phase(), 'done');
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_REPORT', 'the collapsed line is its answer');
        // Reading the same rows again draws nothing twice.
        const settled = room.lines();
        await room.refresh();
        assert.deepEqual(room.lines(), settled);
    });
});

test('a child\'s live plain words and its live final are two lines, as on a reload (#4549)', async () => {
    let rows = [kidRow(5, 'KID_NOTE', { system_type: 'proactive_message' })];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        room.live(EARLY);
        room.live(kidRow(20, 'KID_REPORT'));
        const collapsed = () => room.card().querySelector('[data-live-activity]')?.textContent;
        assert.equal(room.lines().length, 3, 'the note, the early words and the answer');
        for (const text of ['KID_EARLY_WORDS', 'KID_REPORT']) assert.ok(room.says(text), `${text} is shown`);
        assert.equal(collapsed(), 'KID_REPORT', 'the collapsed line is its answer');
        rows = [...rows, EARLY, REPORT];
        await room.refresh();
        assert.equal(room.lines().length, 3, 'each saved row adopts its own line');
        assert.equal(collapsed(), 'KID_REPORT');
        // A host receipt naming the child, live or saved, is no row of its card: its answer stays the report.
        room.live(kidRow(30, 'HOST_RECEIPT', { role: 'system', system_type: 'cancel_receipt' }));
        rows = [...rows, kidRow(30, 'HOST_RECEIPT', { role: 'system', system_type: 'cancel_receipt' })];
        await room.refresh();
        assert.deepEqual(room.lines().length, 3);
        assert.equal(collapsed(), 'KID_REPORT');
    });
});

test('one saved row is one line while its ending is confirmed, lost and confirmed again; the same words elsewhere stay (#4549)', async () => {
    // `unfinished`: the answer-first gap or a read the store did not answer. Another row says the very same words.
    const twin = kidRow(12, 'KID_REPORT', { system_type: 'proactive_message' });
    const open = [twin, kidRow(20, 'KID_REPORT', { task_phase: 'unfinished' })], settled = [twin, REPORT];
    let rows = open;
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        assert.deepEqual(room.lines(), ['history-chat-12', 'history-chat-20'], 'unconfirmed: two lines, no answer');
        assert.notEqual(room.card().dataset.finished, '1');
        const line = timelineLines(room.card()).find((node) => node.dataset.liveLineKey === 'history-chat-20');
        rows = settled;
        await room.refresh();
        assert.equal(room.lines().length, 2, 'the row became the answer, and the same words of another row stay');
        assert.equal(timelineLines(room.card()).find((node) => node.dataset.liveLineKey === 'history-chat-20'), line,
            'in the line the reader already had');
        assert.equal(room.phase(), 'done');
        rows = open;
        await room.refresh();
        assert.equal(room.lines().length, 2, 'a read that did not answer adds no copy');
        assert.equal(room.phase(), 'done', 'and does not reopen the card');
        rows = settled;
        await room.refresh();
        assert.equal(room.lines().length, 2);
    });
    // Beside another row's answer: the row that concludes takes its own line alone, and the earlier answer becomes a line.
    const first = kidRow(15, 'KID_FIRST_ANSWER', ENDED);
    rows = [twin, first];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        assert.deepEqual(room.lines(), ['history-chat-12', 'answer chat:15']);
        rows = [twin, first, kidRow(20, 'KID_REPORT', { task_phase: 'unfinished' })];
        await room.refresh();
        assert.deepEqual(room.lines(), ['history-chat-12', 'answer chat:15', 'history-chat-20']);
        rows = [twin, first, REPORT];
        await room.refresh();
        assert.deepEqual(room.lines().length, 3, 'no row was lost and none was drawn twice');
        assert.ok(room.lines().includes('history-chat-15') && room.lines().includes('history-chat-12'));
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_REPORT');
    });
    // Live final first, then a read inside the answer-first gap, then the settled one.
    rows = [twin];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        room.live(kidRow(20, 'KID_REPORT'));
        assert.equal(room.lines().length, 2);
        for (rows of [open, settled]) {
            await room.refresh();
            assert.equal(room.lines().length, 2, 'the live answer is that row');
            assert.equal(room.card().dataset.finished, '1');
        }
    });
});

test('two saved rows of the same words, time and address are two rows: their ids tell them apart (#4549)', async () => {
    // The same words saved twice: their address hashes no position (chat_chain.py), each keeps its own history id.
    const said = (offset, extra = {}) => kidRow(offset, 'KID_SAID_TWICE', { ts: '2026-06-05T00:00:20Z',
        row_address: 'row:1@2026-06-05T00:00:20Z#same', ...extra });
    await kidRoom(() => ({ messages: [said(20), said(21, ENDED)] }), async (room) => {
        for (const read of ['first', 'again']) {
            await room.refresh();
            assert.deepEqual(room.lines(), ['history-chat-20', 'answer chat:21'], `${read}: the earlier one is a line beside the answer`);
        }
    });
});

test('live rows without a stored address are one row only by every fact they share, never by their time (CLIENT_CONTRACT §5)', async () => {
    const bare = (offset, text, extra) => kidRow(offset, text, { row_address: undefined, ts: '2026-06-05T00:00:20Z', ...extra });
    let rows = [kidRow(5, 'KID_NOTE', { system_type: 'proactive_message' })];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        room.live(bare(20, 'KID_REPORT'));
        room.live(bare(20, 'KID_REPORT'));
        assert.equal(room.lines().length, 2, 'the same frame again is the same row');
        room.live(bare(21, 'KID_OTHER_WORDS'));
        room.live(bare(22, 'KID_OTHER_WORDS', { system_type: 'proactive_message' }));
        assert.equal(room.lines().length, 4, 'other words, or another kind, at that time are other rows');
        for (const text of ['KID_REPORT', 'KID_OTHER_WORDS']) assert.ok(room.says(text), `${text} is shown`);
        rows = [...rows, bare(21, 'KID_OTHER_WORDS', ENDED)];
        await room.refresh();
        assert.equal(room.lines().length, 4, 'the saved row adopts the live one it equals in every fact');
    });
});

test('a failed child\'s untyped host notice never reads Done: by its own stamp, a lifecycle row\'s, or with no known ending (#4549)', async () => {
    const FAILED = { task_terminal_status: 'failed', outcome_phase: 'cancelled', outcome_final: true,
        outcome_axes: { lifecycle: { status: 'failed' } } };
    const notice = (extra = {}) => kidRow(20, 'KID_HOST_NOTICE', { role: 'system', ...extra });
    for (const [name, rows] of [['its own stamp', [notice(FAILED)]], ['a lifecycle row\'s', [{ ...CARRIER, ...FAILED }, notice()]]]) {
        await kidRoom(() => ({ messages: rows }), async (room) => {
            await room.refresh();
            assert.equal(room.card().dataset.finished, '1', name);
            assert.equal(room.phase(), 'cancelled', name);
            room.lines();
            assert.equal(phasedLines(room.card(), 'done').length, 0, `${name}: no line of it says Done either`);
            assert.ok(room.says('KID_HOST_NOTICE'));
        });
    }
    await kidRoom(() => ({ messages: [notice({ task_phase: 'unfinished' })] }), async (room) => {
        await room.refresh();
        assert.notEqual(room.card().dataset.finished, '1');
        assert.equal(room.card().dataset.inert, '1');
        assert.deepEqual(room.lines(), ['history-chat-20']);
    });
});

test('a saved row read before its live final stays one line: the final takes that line by its address (#4549)', async () => {
    let rows = [kidRow(20, 'KID_REPORT', { task_phase: 'unfinished' })];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        room.live(kidRow(20, 'KID_REPORT'));
        assert.deepEqual(room.lines(), ['answer chat:20'], 'the live final is that saved row');
        rows = [REPORT];
        await room.refresh();
        assert.deepEqual(room.lines(), ['answer chat:20'], 'and the settled read draws it once');
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_REPORT');
    });
});

test('the row that ends a child and the line of its words keep a key each: no redraw of its Details leaves a copy (#6373)', async () => {
    const step = (n) => kidRow(30 + n, `KID_STEP_${n}`, { is_progress: true, narration: true, history_id: `progress:${30 + n}`,
        history_position: { source: 'progress', offset: 30 + n } });
    let rows = [kidRow(20, 'KID_REPORT', { task_phase: 'unfinished' })];  // read just before its ending is saved
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        assert.deepEqual(room.lines(), ['history-chat-20']);
        rows = [REPORT];
        for (let n = 0; n <= 4; n += 1) {
            if (n) rows = [...rows, step(n)];
            await room.refresh();
            const keys = timelineLines(room.card()).map((line) => line.dataset.liveLineKey);
            assert.equal(new Set(keys).size, keys.length, `after ${n} steps every line has its own key (${keys})`);
            assert.equal(keys.length, 2 + n, `after ${n} steps: the report, its ending and each step once (${keys})`);
        }
    });
});

test('a finished child\'s earlier words delivered again leave its answer the collapsed line (#4549)', async () => {
    await kidRoom(() => ({ messages: [EARLY, REPORT] }), async (room) => {
        await room.refresh();
        room.live(EARLY);
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_REPORT');
        assert.deepEqual(room.lines(), ['history-chat-10', 'answer chat:20'], 'and its timeline is unchanged');
        assert.equal(room.phase(), 'done');
    });
});

test('another attempt\'s ending takes no earlier attempt\'s report for its answer (CLIENT_CONTRACT §5, #4549)', async () => {
    const failed = { task_id: 'kid', task_attempt: 2, task_terminal_status: 'failed', outcome_phase: 'cancelled',
        outcome_final: true, outcome_axes: { lifecycle: { status: 'failed' } } };
    const report = kidRow(20, 'KID_REPORT', { ...ENDED, task_attempt: 1, current_outcome: failed });
    await kidRoom(() => ({ messages: [report] }), async (room) => {
        for (const read of ['first', 'again']) {
            await room.refresh();
            const lines = room.lines();
            assert.equal(lines[0], 'history-chat-20', `${read}: the earlier report is a line of its own`);
            assert.equal(lines.length, 2, `${read}: beside the later attempt's ending, drawn once`);
            assert.deepEqual(phasedLines(room.card(), 'cancelled').map((line) => line.dataset.liveLineKey), [lines[1]],
                `${read}: the failure is that ending's own line, never the report's`);
            assert.equal(room.phase(), 'cancelled', `${read}: the card ends as the later attempt did`);
            assert.ok(room.says('KID_REPORT'));
        }
        // A still later attempt's final is no earlier attempt's words: it takes the answer.
        room.live(kidRow(40, 'KID_RETRY_REPORT', { task_attempt: 3 }));
        assert.equal(room.lines().length, 3);
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_RETRY_REPORT');
    });
});

test('a cancel receipt only names its subject: a System row, never a child\'s answer nor a parent\'s card (#4549)', async () => {
    const receipt = (offset, taskId, text) => ({ chat_id: 1, role: 'system', is_progress: false, system_type: 'cancel_receipt',
        text, task_id: taskId, ts: `2026-06-05T00:00:${offset}Z`, row_address: `row:1@2026-06-05T00:00:${offset}Z#${offset}`,
        history_id: `chat:${offset}`, history_position: { source: 'chat', offset } });
    let rows = [EARLY, REPORT];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        room.live(receipt(30, 'kid', 'HOST_RECEIPT_LIVE'));
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_REPORT', 'the answer stays');
        assert.equal(feedBubbles(room.messages, 'HOST_RECEIPT_LIVE').length, 1, 'the receipt is a System row');
        rows = [EARLY, REPORT, receipt(31, 'par', 'HOST_RECEIPT_PAR')];
        await room.refresh();
        assert.equal(walkCard(room.messages, 'par'), null, 'a receipt for the parent places no card of it');
        assert.equal(room.card().parentNode, room.messages, 'the child stays on its own');
        assert.equal(feedBubbles(room.messages, 'HOST_RECEIPT_PAR').length, 1);
    });
});

// Rows written before the store kept a child's lineage on each row: a later read's lifecycle row names the speaker.
const unbound = ({ subagent_task_id: _child, parent_task_id: _parent, root_task_id: _root, delegation_role: _role,
    subagent_role: _kind, ...row }) => row;
const SCHEDULED = { ...kidRow(5, 'kid scheduled', { subagent_event: 'scheduled' }), is_progress: true,
    history_id: 'progress:5', history_position: { source: 'progress', offset: 5 } };
const savedPreviewText = () => [...globalThis.localStorage.values.values()].join('\n');

test('a bubble a later read proves a child\'s moves into its card once, a legacy note of its words too (#4549)', async () => {
    const note = unbound(kidRow(12, 'KID_NOTE', { system_type: 'proactive_message' })), report = unbound(REPORT);
    let rows = [note, report];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        assert.equal(feedBubbles(room.messages, 'KID_REPORT').length, 1, 'unproven, it is a bubble of the conversation');
        for (const bubble of room.messages.children) {  // scrolled away: nothing holds it in place
            bubble.getBoundingClientRect = () => ({ top: 900, bottom: 920, left: 0, right: 100, width: 100, height: 20 });
        }
        rows = [SCHEDULED, note, report];
        await room.refresh();
        assert.deepEqual(room.lines().filter((line) => line !== 'history-progress-5'), ['history-chat-12', 'answer chat:20'],
            'each row is a line of its card once');
        assert.doesNotMatch(savedPreviewText(), /KID_/, 'and the saved preview keeps none of them');
    });
});

test('a bubble the reader holds stays here when an older page proves it a child\'s, and leaves the shared preview (#4549)', async () => {
    // The newest page sends a report without the lineage an open result lent it; the older page sends it again with it.
    const report = kidRow(20, 'HELD_REPORT', ENDED);  // the reader's bubble, still in the feed at the end
    await kidRoom((cursor) => (cursor ? { messages: [SCHEDULED, report] }
        : { messages: [unbound(report)], next_cursor: 'page:1', has_more: true }), async (room) => {
        await room.refresh();
        const bubble = feedBubbles(room.messages, 'HELD_REPORT')[0];
        assert.ok(bubble && savedPreviewText().includes('HELD_REPORT'), 'unproven: a bubble, and saved as one');
        await room.older();
        assert.equal(feedBubbles(room.messages, 'HELD_REPORT')[0], bubble, 'the bubble being read keeps its place');
        assert.doesNotMatch(savedPreviewText(), /HELD_REPORT/, 'another window paints no copy of it');
    });
});

// Third review of #4549 (R5): what replay moves, what an answer is, and what a row keeps when its role changes.
const drawnLine = (room, key) => room.markup().filter((html) => html.includes(`data-live-line-key="${key}"`)).at(-1) || '';

test('a child\'s Stop receipt the reader holds is no row of its card: its bubble and saved text stay, read after read (#4549)', async () => {
    const receipt = kidRow(30, 'HOST_STOP_RECEIPT', { role: 'system', system_type: 'cancel_receipt' });  // its lineage lent
    await kidRoom(() => ({ messages: [REPORT, receipt] }), async (room) => {
        await room.refresh();
        const [bubble] = feedBubbles(room.messages, 'HOST_STOP_RECEIPT');
        for (const read of ['first', 'again', 'once more']) {
            if (read !== 'first') await room.refresh();
            const bubbles = feedBubbles(room.messages, 'HOST_STOP_RECEIPT');
            assert.ok(bubbles.length === 1 && bubbles[0] === bubble, `${read}: the same bubble, on screen`);
            assert.match(savedPreviewText(), /HOST_STOP_RECEIPT/, `${read}: and the saved text keeps it`);
        }
        assert.deepEqual(room.lines(), ['answer chat:20']);
    });
});

test('an echo of the saved answer, twice, keeps its id and attempt; two saved rows at one address stay two (#4549)', async () => {
    const NUMBERED = { ...ENDED, task_attempt: 1 };
    const first = kidRow(20, 'KID_REPORT');
    const second = kidRow(21, 'KID_REPORT', { ts: first.ts, row_address: first.row_address, ...NUMBERED });
    await kidRoom((cursor) => (cursor ? { messages: [second] }
        : { messages: [{ ...first, ...NUMBERED }], next_cursor: 'page:1', has_more: true }), async (room) => {
        await room.refresh();
        room.live(first);
        room.live(first);  // the frame carries neither its row's id nor its attempt
        assert.deepEqual(room.lines(), ['answer chat:20'], 'still the saved answer of its own attempt');
        await room.older();
        assert.equal(room.lines().length, 2, 'the same words saved twice are two rows');
        assert.ok(room.lines().includes('history-chat-20'), 'the earlier one a line of its own');
        assert.match(drawnLine(room, 'terminal-subagent-result-kid'), /data-source-history-id="chat:21"/, 'the later one the answer');
    });
});

test('an answer a live final replaces keeps its saved row\'s identity, the line a reload draws (#4549)', async () => {
    await kidRoom(() => ({ messages: [REPORT] }), async (room) => {
        await room.refresh();
        room.live(REPORT);
        room.live(kidRow(33, 'KID_NEW_REPORT', ENDED));
        assert.deepEqual(room.lines().map((line) => (line.startsWith('line-') ? 'live' : line)), ['history-chat-20', 'live'],
            'the saved report a line by its id; the live answer has none yet');
        assert.match(drawnLine(room, 'history-chat-20'), /class="chat-live-line working/, 'an ordinary line, no ending of its own');
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_NEW_REPORT');
    });
});

test('a live answer a saved one replaces keeps its place and words, an ordinary line of a closed card (#4549)', async () => {
    let rows = [CARRIER];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        assert.equal(room.card().dataset.finished, '1', 'closed');
        room.live({ ...kidRow(20, 'KID_LIVE_ANSWER'), row_address: undefined });  // no saved row brings it again
        const [live] = room.lines();
        rows = [CARRIER, kidRow(30, 'KID_SAVED_ANSWER', ENDED)];
        await room.refresh();
        assert.deepEqual(room.lines(), [live, 'answer chat:30'], 'its line where it was, before the answer');
        assert.match(drawnLine(room, live), /class="chat-live-line working"[\s\S]*KID_LIVE_ANSWER/, 'its words, no ending');
        assert.doesNotMatch(drawnLine(room, live), /expandable|Report to parent/, 'nor the answer\'s report to expand');
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_SAVED_ANSWER');
    });
});

test('an answer is a row of its card\'s ending\'s attempt, whichever read brings that ending (CLIENT_CONTRACT §5, #4549)', async () => {
    const failed = (attempt) => ({ task_id: 'kid', ...(attempt === undefined ? {} : { task_attempt: attempt }),
        task_terminal_status: 'failed', outcome_phase: 'cancelled', outcome_final: true, outcome_axes: { lifecycle: { status: 'failed' } } });
    const numbered = (n, offset, text, extra = {}) => kidRow(offset, text, { ...ENDED, task_attempt: n, ...extra });
    // One side numbered, either side: the ending speaks for another attempt than the report's.
    for (const [publication, outcome] of [[{}, failed(2)], [{ task_attempt: 1 }, failed()]]) {
        await kidRoom(() => ({ messages: [{ ...REPORT, ...publication, current_outcome: outcome }] }), async (room) => {
            await room.refresh();
            assert.equal(room.lines()[0], 'history-chat-20', `${JSON.stringify(publication)}: the report is a line of its own`);
            assert.equal(room.phase(), 'cancelled');
        });
    }
    // A later read's ending of another attempt, without the report again: the answer it showed becomes a line.
    let rows = [numbered(1, 20, 'KID_REPORT')];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        assert.deepEqual(room.lines(), ['answer chat:20']);
        rows = [kidRow(25, '', { role: 'system', system_type: 'task_summary', ...ENDED, task_attempt: 1, current_outcome: failed(2) })];
        await room.refresh();
        assert.ok(room.lines().includes('history-chat-20'), 'the report, its own line');
        assert.ok(!room.lines().includes('answer chat:20'), 'no longer the answer of attempt 2\'s failure');
        assert.equal(room.phase(), 'cancelled');
    });
    // An earlier row of the ending's attempt takes the answer from a later row of another: time orders one attempt's rows.
    rows = [numbered(1, 30, 'KID_FIRST_TRY')];
    await kidRoom(() => ({ messages: rows }), async (room) => {
        await room.refresh();
        assert.deepEqual(room.lines(), ['answer chat:30']);
        rows = [numbered(2, 20, 'KID_SECOND_TRY'), numbered(1, 30, 'KID_FIRST_TRY')];
        await room.refresh();
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_SECOND_TRY');
        assert.ok(room.lines().includes('history-chat-30'), 'the other attempt\'s report is a line of its own');
    });
});

test('live words of another kind or source at the same time are another line, even unaddressed (CLIENT_CONTRACT §5)', async () => {
    const final = kidRow(20, 'KID_SAME_WORDS', { row_address: undefined });
    await kidRoom(() => ({ messages: [] }), async (room) => {
        await room.refresh();
        room.live({ ...final, system_type: 'proactive_message', source: 'tool' });
        room.live(final);
        assert.equal(room.lines().length, 2, 'a note and the final that says the same words');
        assert.equal(room.card().querySelector('[data-live-activity]')?.textContent, 'KID_SAME_WORDS');
    });
});

// Fourth review of #4549 (R6): a hold's mark, the newest copy a page brought, plain final words beside a numbered end, a
// later attempt's live end, a placed row's System bubble, one identity in either arrival order, a child card shown alone.
const offscreen = (node) => { node.getBoundingClientRect = () => ({ top: 900, bottom: 920, left: 0, right: 100, width: 100, height: 20 }); };
const collapsedOf = (room) => room.card().querySelector('[data-live-activity]')?.textContent;
const OWNER_OLDER = { chat_id: 1, role: 'user', is_progress: false, system_type: '', text: 'OWNER_OLDER_WORDS',
    ts: '2026-06-05T00:00:01Z', history_id: 'chat:1', history_position: { source: 'chat', offset: 1 } };
// A completed child's own terminal notice (supervisor/events_task_done.py): a progress System row numbered by the
// execution owner's attempt, beside the unnumbered final agent_task_pipeline.py writes.
const NOTICE = { ...kidRow(30, 'Subagent completed (reader).', { ...ENDED, task_attempt: 2 }), role: 'system', is_progress: true,
    system_type: 'subagent_terminal_notice', subagent_event: 'completed', status: 'completed', history_id: 'progress:30',
    history_position: { source: 'progress', offset: 30 } };

test('a report held while one older page proves it a child\'s lands in its card on the next page (#4549)', async () => {
    const report = kidRow(20, 'HELD_TWICE_REPORT', ENDED);
    await kidRoom((cursor) => (cursor === 'page:1' ? { messages: [SCHEDULED], next_cursor: 'page:2', has_more: true }
        : cursor === 'page:2' ? { messages: [OWNER_OLDER] }
            : { messages: [unbound(report)], next_cursor: 'page:1', has_more: true }), async (room) => {
        await room.refresh();
        const [bubble] = feedBubbles(room.messages, 'HELD_TWICE_REPORT');
        assert.ok(bubble, 'unproven: a bubble');
        await room.older();  // the lineage arrives while the bubble is read: it stays
        assert.equal(feedBubbles(room.messages, 'HELD_TWICE_REPORT')[0], bubble, 'held');
        offscreen(bubble);
        await room.older();  // another older page, the bubble scrolled away
        assert.equal(feedBubbles(room.messages, 'HELD_TWICE_REPORT').length, 0, 'it left the feed');
        assert.deepEqual(room.lines().filter((line) => line !== 'history-progress-5'), ['answer chat:20'], 'into its card, its answer');
        assert.ok(room.says('HELD_TWICE_REPORT'), 'its words are shown');
    });
});

test('a held bubble keeps the newest copy a page brought; its release elsewhere shows those facts (#4549)', async () => {
    const report = kidRow(20, 'HELD_DONE_REPORT', ENDED);
    const open = { ...unbound(kidRow(20, 'HELD_DONE_REPORT')), task_phase: 'unfinished' };  // the newest read, before the end
    await kidRoom((cursor) => (cursor === 'page:1' ? { messages: [SCHEDULED, report], next_cursor: 'page:2', has_more: true }
        : cursor === 'page:2' ? { messages: [OWNER_OLDER] }
            : { messages: [open], next_cursor: 'page:1', has_more: true }), async (room) => {
        await room.refresh();
        const [bubble] = feedBubbles(room.messages, 'HELD_DONE_REPORT');
        assert.ok(bubble, 'unproven: a bubble');
        await room.older();  // the lineage and the settled copy arrive while the bubble is read
        assert.equal(feedBubbles(room.messages, 'HELD_DONE_REPORT')[0], bubble, 'held');
        offscreen(bubble);
        await room.older();  // released by a page that does not bring it
        assert.equal(feedBubbles(room.messages, 'HELD_DONE_REPORT').length, 0, 'it left the feed');
        assert.deepEqual(room.lines().filter((line) => line !== 'history-progress-5'), ['answer chat:20'], 'the answer, as last read');
        assert.equal(room.card().dataset.finished, '1', 'its card closed by the settled copy');
        assert.equal(room.phase(), 'done');
    });
});

test('unmarked final words stay the answer beside a numbered terminal notice or carrier (agent_task_pipeline, #4549)', async () => {
    for (const [name, ending] of [['a numbered terminal notice', NOTICE], ['a numbered progress carrier', { ...CARRIER, task_attempt: 2 }]]) {
        await kidRoom(() => ({ messages: [kidRow(20, 'KID_PLAIN_FINAL'), ending] }), async (room) => {
            await room.refresh();
            const lines = room.lines();
            assert.ok(lines.includes('answer chat:20'), `${name}: the plain final is the answer (${lines})`);
            assert.equal(collapsedOf(room), 'KID_PLAIN_FINAL', `${name}: the collapsed line is that answer`);
            assert.equal(room.phase(), 'done', name);
        });
    }
    // Controls: a report saved with its own end, or numbered, stays the earlier attempt's line beside attempt 2's end.
    for (const [name, extra] of [['its own end, unnumbered', ENDED], ['numbered 1, unmarked', { task_attempt: 1 }],
        ['its own end, numbered 1', { ...ENDED, task_attempt: 1 }]]) {
        await kidRoom(() => ({ messages: [kidRow(20, 'KID_OTHER_ATTEMPT', extra), NOTICE] }), async (room) => {
            await room.refresh();
            const lines = room.lines();
            assert.ok(lines.includes('history-chat-20') && !lines.includes('answer chat:20'), `${name}: a line of its own (${lines})`);
            assert.ok(room.says('KID_OTHER_ATTEMPT'), name);
        });
    }
});

test('an end that names no attempt leaves the phase and the report of a card its numbered attempt has closed (#4549, #6276)', async () => {
    await kidRoom(() => ({ messages: [kidRow(20, 'KID_REPORT_SAME_ATTEMPT', { ...ENDED, task_attempt: 1 })] }), async (room) => {
        await room.refresh();
        assert.equal(room.phase(), 'done');
        assert.deepEqual(room.lines(), ['answer chat:20']);
        assert.equal(collapsedOf(room), 'KID_REPORT_SAME_ATTEMPT');
        room.log({ type: 'task_done', task_id: 'kid', status: 'failed', ts: '2026-06-05T00:00:40Z',
            outcome_final: true, outcome_phase: 'cancelled', outcome_axes: { lifecycle: { status: 'failed' } } });
        assert.equal(room.phase(), 'done', 'the numbered ending stands');
        assert.deepEqual(room.lines(), ['answer chat:20']);
        assert.equal(collapsedOf(room), 'KID_REPORT_SAME_ATTEMPT');
    });
});

test('that no cause was recorded is said last: of an attempt that left neither a report nor an error', async () => {
    const UNRECORDED = 'The task was cut off before it could finish, and no cause was recorded.';
    const frame = (offset, extra) => kidRow(offset, 'Subagent reader', { role: 'system', is_progress: true, system_type: 'subagent_terminal_notice',
        subagent_event: 'failed', status: 'failed', ...extra });
    const note = kidRow(10, 'Reading the second source.', { is_progress: true, narration: true, task_attempt: 1 });
    const words = { report: [{ result: 'Two of three sources were read.' }, 'Two of three sources were read.'],
        error: [{ error: 'The socket closed.' }, 'The socket closed.'] };
    for (const numbered of [{ task_attempt: 1 }, {}]) {
        const wordless = (room, seconds) => room.log({ type: 'task_done', task_id: 'kid', status: 'failed', ts: AT(seconds),
            outcome_axes: { lifecycle: { status: 'failed' } }, ...numbered });
        for (const started of [false, true]) await kidRoom(() => ({ messages: [note] }), async (room) => {
            await room.refresh();
            if (started) room.log({ type: 'task_started', task_id: 'kid', task_attempt: 1, ts: AT(5) });  // the card's attempt is known
            wordless(room, 40);
            assert.deepEqual([room.phase(), collapsedOf(room)], ['cancelled', UNRECORDED],
                `its last step is no reason ${JSON.stringify({ started, ...numbered })}`);
        });
        for (const [kind, [extra, said]] of Object.entries(words)) for (const first of [true, false]) {
            await kidRoom(() => ({ messages: [note] }), async (room) => {
                await room.refresh();
                const spoke = () => room.live(frame(30, { ...extra, task_attempt: 1 }));
                if (first) spoke();
                wordless(room, 40);
                if (!first) spoke();
                assert.equal(collapsedOf(room), said, `its ${kind} ${first ? 'before' : 'after'} a wordless end ${JSON.stringify(numbered)}`);
                wordless(room, 50);
                assert.equal(collapsedOf(room), said, `its ${kind}, the end told twice`);
            });
        }
    }
    // The next attempt's wordless end takes nothing from the one before it, whichever is told first and whether that one names its attempt.
    for (const task_attempt of [1, undefined]) for (const first of [true, false]) await kidRoom(() => ({ messages: [note] }), async (room) => {
        await room.refresh();
        const spoke = () => room.live(frame(30, { ...words.report[0], task_attempt }));
        if (first) spoke();
        room.log({ type: 'task_done', task_id: 'kid', status: 'failed', ts: AT(50), task_attempt: 2, outcome_axes: { lifecycle: { status: 'failed' } } });
        if (!first) spoke();
        assert.equal(collapsedOf(room), UNRECORDED, JSON.stringify({ task_attempt, first }));
        room.live(frame(30, words.report[0]));
        assert.equal(collapsedOf(room), UNRECORDED, `${JSON.stringify({ task_attempt, first })}, told again by a row that names no attempt`);
    });
});

test('a stop keeps its own words when an older notice of its attempt brings a partial report or an error', async () => {
    const note = kidRow(10, 'Reading the second source.', { is_progress: true, narration: true, task_attempt: 1 });
    const notice = (event, extra) => kidRow(30, 'Subagent reader', { role: 'system', is_progress: true, system_type: 'subagent_terminal_notice',
        subagent_event: event, status: event, task_attempt: 1, ...extra });
    for (const [own, says] of [[{ cancel_origin: { source: 'http_single' } }, /^Stopped from the app/], [{ error: 'Its parent stopped.' }, /^Its parent stopped/]])
    for (const late of [notice('cancelled', { result: 'Half of the first source.' }), notice('failed', { error: 'The socket closed.' }),
        notice('cancelled', { trace_summary: 'Opened one source.' })]) await kidRoom(() => ({ messages: [note] }), async (room) => {
        await room.refresh();
        room.log({ type: 'task_done', task_id: 'kid', status: 'cancelled', ts: AT(40), task_attempt: 1, ...own,
            outcome_axes: { lifecycle: { status: 'cancelled' } } });
        const stopped = collapsedOf(room);
        assert.match(stopped, says);
        room.live(late);
        assert.equal(collapsedOf(room), stopped, JSON.stringify(late.result || late.error || late.trace_summary));
    });
});

test('the first attempt\'s report never speaks for the second, whose own late report does', async () => {
    const notice = (offset, attempt, extra = {}) => kidRow(offset, 'Subagent reader', { role: 'system', is_progress: true,
        system_type: 'subagent_terminal_notice', subagent_event: 'failed', status: 'failed', task_attempt: attempt, ...extra });
    // The saved final names no attempt; its page's notice places it under the first.
    await kidRoom(() => ({ messages: [kidRow(20, 'KID_FIRST_REPORT'), { ...NOTICE, task_attempt: 1 }] }), async (room) => {
        await room.refresh();
        assert.equal(collapsedOf(room), 'KID_FIRST_REPORT');
        room.live(notice(50, 2));
        assert.match(collapsedOf(room), /no cause was recorded/, 'the second ended without a word');
        room.live(notice(45, 2, { result: 'The second attempt read one source.' }));
        assert.equal(collapsedOf(room), 'The second attempt read one source.');
    });
});

const lifecycleRow = (offset, event, task_attempt, extra) => ({ ...kidRow(offset, `Subagent ${event} (reader).`, { subagent_event: event, task_attempt, ...extra }),
    role: 'system', is_progress: true, narration: false, history_id: `progress:${offset}`, history_position: { source: 'progress', offset } });
const startOf = (offset, task_attempt) => lifecycleRow(offset, 'running', task_attempt, { system_type: 'subagent_started' });
const noticeOf = (offset, status, task_attempt, extra) => lifecycleRow(offset, status, task_attempt, { system_type: 'subagent_terminal_notice', status, ...extra });
const facesOf = (room) => {
    if (room.card().dataset.expanded !== '1') expand(room.card());
    const keys = timelineLines(room.card()).map(({ dataset }) => dataset.liveLineKey);
    assert.equal(new Set(keys).size, keys.length, `each line has a key of its own (${keys})`);
    return keys.map((key) => drawnLine(room, key)).map((html) => [html.match(/class="chat-live-line (\w+)/)?.[1], ...html.match(/KID_\w+/) || []].join(' '));
};

test('the next attempt takes away a start that got no end, and leaves the interruption it was told (#6373)', async () => {
    const end = noticeOf(30, 'completed', 2, { ...ENDED, result: 'KID_REPORT' });
    for (const [told, faces] of [[[], []], ...[1, undefined].map((attempt) => [[noticeOf(15, 'interrupted', attempt)], ['warn']])]) for (const atWork of [true, false]) {
        let messages = [startOf(10, 1), ...told, startOf(20, 2)];
        await kidRoom(() => ({ messages }), async (room) => {
            if (atWork) {
                await room.refresh();
                assert.deepEqual(facesOf(room), [...faces, 'working']);
            }
            messages = [...messages, end];
            await room.refresh();
            assert.deepEqual([room.phase(), collapsedOf(room), facesOf(room)], ['done', 'KID_REPORT', [...faces, 'done KID_REPORT']]);
        });
    }
});

test('a start is over by its number, whatever its time, and by its time beside a line that names no attempt (#6373)', () => {
    const waits = (attempt, sourceTs) => ({ dedupeKey: `subagent-lifecycle:kid:${attempt}`, phase: 'working', sourceTs });
    // A time that cannot be read takes nothing away; a queue entry told later (`unknown`) is not this attempt's.
    for (const [attempt, left] of [[2, ['3', 'unknown']], [undefined, ['0', '1', 'unknown']]]) {
        const card = { groupId: 'kid', items: [waits(0, ''), waits(1, AT(40)), waits(3, AT(10)), waits('unknown', AT(40))] };
        childEndingSlot(card, attempt, AT(20), true, { terminal: true, childCause: {} });
        assert.deepEqual(card.items.map((line) => line.dedupeKey.split(':')[2]), left);
    }
});

test('once a helper\'s end was told, only an interruption is news, or a start numbered above that end (#6373)', () => {
    // `end` is what a page or task_done told. Without it (the helper's record is gone) its notice that names no attempt tells by its time.
    for (const [end, noticed, attempt, phase, news] of [[{ attempt: 1 }, 10, 1, 'working', false], [{ attempt: 1 }, 10, 2, 'working', true],
        [{}, 10, 2, 'working', false], [{}, 10, 1, 'warn', true], [null, 10, 1, 'working', true], [null, 30, 1, 'working', false]]) {
        const card = { groupId: 'kid', replayedEnding: end, items: [{ dedupeKey: 'subagent-lifecycle:kid:unknown', childCause: {}, sourceTs: AT(noticed) }] };
        assert.equal(Boolean(childEndingSlot(card, attempt, AT(20), true, { phase })), news, JSON.stringify([end, noticed, attempt, phase]));
    }
});

// Around an old row a page may hold no row of the attempt that ended. The host then tells the end on the rows that name no attempt, here the
// queue entry, and if the store counted the tools, on an evidence row of that attempt which it dates by the first row of the page.
const queuedAt = (offset) => lifecycleRow(offset, 'scheduled', undefined, { system_type: 'task_scheduled', accepted: true });
const evidenceOf = (first, task_attempt, extra) => ({ ...PAR, role: 'system', system_type: 'task_evidence', text: '', is_progress: false, narration: false,
    task_id: 'kid', subagent_task_id: 'kid', ts: first.ts, task_attempt, ...extra });
test('a page around an old row of a retried helper tells its end and leaves no start running (#6373)', async () => {
    const queued = { ...queuedAt('05'), task_terminal_status: 'completed' };
    for (const [told, faces] of [[[], ['done']], [[noticeOf(15, 'interrupted', 1)], ['done', 'warn']]]) for (const counted of [true, false]) {
        const messages = [queued, startOf(10, 1), ...told, ...(counted ? [evidenceOf(queued, 2, ENDED)] : [])];
        await kidRoom(() => ({ messages }), async (room) => {
            for (const when of ['read', 'read again']) {
                await room.refresh();
                assert.deepEqual([room.phase(), facesOf(room).sort()], ['done', faces], `${JSON.stringify(faces)}, tools ${counted ? '' : 'not '}counted, ${when}`);
            }
        });
    }
});

test('two endings in different words are two lines, though one of them names no attempt (#6373)', async () => {
    const numbered = 'done KID_NUMBERED', wordless = 'done';
    for (const [attempt, plain, own, face] of [[1, 30, 50, numbered], [1, 50, 30, numbered], [0, 30, 50, numbered], [2, 30, 50, numbered], [2, 50, 30, numbered],
        [2, 30, 50, wordless]]) for (const said of ['result', 'error']) {
        const told = [noticeOf(plain, 'completed', undefined, { ...ENDED, [said]: 'KID_PLAIN' }),
            noticeOf(own, 'completed', attempt, { ...ENDED, [said]: face === numbered ? 'KID_NUMBERED' : '' })];
        for (const messages of [told, [...told].reverse()]) await kidRoom(() => ({ messages }), async (room) => {
            for (const when of ['read', 'read again']) {
                await room.refresh();
                assert.deepEqual(facesOf(room).sort(), [face, 'done KID_PLAIN'], JSON.stringify({ attempt, plain, own, face, said, when }));
            }
        });
    }
});

test('an end told without words is the line whose report was read under its number (#6373)', () => {
    const said = { result: 'Report\nKID_PLAIN' };
    // Another number, or none, proves nothing; words of its own that say something else are never put over that report.
    for (const [read, told, one] of [[2, undefined, true], [1, undefined, false], [3, undefined, false], [undefined, undefined, false],
        [2, said, true], [2, { result: 'Report\nKID_OTHER' }, false], [2, { error: 'Error\nKID_OTHER' }, false], [2, { trace: 'Trace\nKID_TRACE' }, false]]) {
        const card = { groupId: 'kid', items: [{ dedupeKey: 'subagent-lifecycle:kid:unknown', childCause: {}, sourceTs: AT(10), report: { attempt: read, ...said } }] };
        const { dedupeKey } = childEndingSlot(card, 2, AT(20), true, { terminal: true, childCause: {}, report: told });
        assert.equal(dedupeKey.endsWith(':unknown'), one, JSON.stringify([read, told]));
    }
});

// No row said before 25 December 2026 that its error was cut: only the line of dots tells. The record names the attempt since 28 September.
test('a long failure told before notices named an attempt is one line in Details (#6373)', async () => {
    const outcome = { outcome_axes: { lifecycle: { status: 'failed' } },
        terminal_time: { v: 1, source: 'executor_terminal', occurred_at: AT(29), attempt: { task_attempt: 1 } } };
    const end = noticeOf(30, 'failed', undefined, { ...outcome, task_terminal_status: 'failed', outcome_phase: 'cancelled', outcome_final: true,
        error: 'The provider refused\n...\nKID_REPORT' });
    await kidRoom(() => ({ messages: [startOf(10), end] }), async (room) => {
        await room.refresh();
        room.lines();
        for (let turn = 0; turn < 4; turn += 1) await new Promise(setImmediate);
        assert.deepEqual([room.phase(), facesOf(room)], ['cancelled', ['cancelled KID_REPORT']]);
    }, { ...outcome, task_id: 'kid', status: 'failed', task_attempt: 1, updated_at: AT(32), error: 'The provider refused every call. KID_REPORT' });
});

const UNAVAILABLE = { status: 'failed', outcome_phase: 'cancelled', reason_code: 'provider_unavailable' };
// One end per helper: a crash, a Restart or a wait starts the next attempt and leaves none for the one before. In whatever order a page,
// an older page, Details and live frames bring its rows, the card tells that end once, in its own words, with nothing left running.
// Before 24.11.2026 (#4090) a notice named no attempt; a Project room also saves the ending on a chat row, and a page counts those apart.
// A record that recovery closed has no time of its end (terminal_time.py). The report opens with marks, for each preview made of a preview
// would lose one more.
for (const [name, attempt, faces, tell, recorded, words = recorded ? { error: 'KID_REPORT' } : { result: '- # KID_REPORT' }] of [
    ['the first attempt left no ending', 2, ['done KID_REPORT'], ({ began, ended }) => [began(10, 1), began(20, 2), ended(30, 2)]],
    ['its queue entry and a first attempt without an ending stand before it', 2, ['done KID_REPORT'],
        ({ queued, began, ended }) => [queued('05'), began(10, 1), began(20, 2), ended(30, 2)]],
    ['its ending is saved too', 1, ['done KID_REPORT'], ({ began, ended, saved }) => [began(10, 1), ended(30, 1), saved(31, 1)]],
    ['its note and saved ending may stand on a page without the notice', 1, ['done KID_REPORT', 'working KID_NOTE'],
        ({ began, ended, noted, saved }) => [began(10, 1), ended(30, 1), noted(20, 1), saved(31, 1)]],
    ['an unnumbered ending', 1, ['done KID_REPORT'], ({ began, ended }) => [began(10), ended(30)]],
    ['an unnumbered ending of the second attempt', 2, ['done KID_REPORT'], ({ began, ended }) => [began(10, 1), began(20, 2), ended(30)]],
    ['the same, its record without the time of its end', 2, ['done KID_REPORT'],
        ({ began, ended }) => [began(10, 1), began(20, 2), ended(30)], { terminal_time: undefined }, { result: '- # KID_REPORT' }],
    ['an unnumbered ending, saved too', 2, ['done KID_REPORT'], ({ began, ended, saved }) => [began(10), began(20), ended(30), saved(31)]],
    ['an unnumbered failure its record tells in other words', 1, ['cancelled'], ({ began, ended }) => [began(10), ended(30)], UNAVAILABLE],
    ['an unnumbered failure of the second attempt, which left a trace alone', 2, ['cancelled'], ({ began, ended }) => [began(10), began(20), ended(30)],
        UNAVAILABLE, { trace_summary: 'KID_TRACE' }],
]) test(`a helper's card tells its one end in every reading order: ${name} (#6373)`, async () => {
    const { status, ...facts } = { status: 'completed', outcome_phase: 'done', outcome_final: true, ...recorded };
    const outcome = { ...facts, outcome_axes: { lifecycle: { status } } };
    const ending = { terminal_time: { v: 1, source: 'executor_terminal', occurred_at: AT(29), attempt: { task_attempt: attempt } }, ...outcome, task_terminal_status: status };
    const rows = tell({ queued: queuedAt, began: startOf,
        ended: (offset, task_attempt) => noticeOf(offset, status, task_attempt, { ...words, outcome_axes: outcome.outcome_axes, reason_code: recorded?.reason_code }),
        noted: (offset, task_attempt) => kidRow(offset, 'KID_NOTE', { system_type: 'proactive_message', task_attempt }),
        saved: (offset, task_attempt) => ({ ...kidRow(offset, 'completed. reader (child kid of par).', { ...ending, status, task_attempt,
            system_type: 'task_summary', summary_kind: 'terminal_result_projection' }), role: 'system' }) });
    // As gateway/history.py sends a page: the stored status on each progress row of no other attempt, the whole ending on the latest of them and,
    // if the store counted the tools (`counted`), an evidence row of its attempt unless the saved ending, or without one that latest row, names it.
    let counted;
    const page = (part) => {
        const last = part.findLast((row) => row.is_progress), carrier = part.findLast((row) => row.system_type === 'task_summary') || last;
        return [...part.map((row) => (!row.is_progress || (row.task_attempt ?? attempt) !== attempt ? row
            : { ...row, task_terminal_status: status, ...(row === last && ending) })),
        ...(counted && carrier?.task_attempt !== attempt ? [evidenceOf(part[0], attempt, ending)] : [])];
    };
    const record = { ...outcome, task_id: 'kid', status, task_attempt: attempt, updated_at: AT(32), ...(words.error ? { result: 'What it had read.' } : words) };
    let newest, older;
    const read = async (room, rowsNow) => { newest = rowsNow; await room.refresh(); };
    const pages = (cut, between = () => {}) => async (room) => {
        older = page(rows.slice(0, cut));
        await read(room, page(rows.slice(cut)));
        await between(room);
        await room.older();
    };
    const live = (count) => async (room) => {
        await read(room, rows.slice(0, count));  // nothing has ended in the store yet
        rows.slice(count).filter((row) => row.is_progress).forEach(room.live);
        await read(room, page(rows));
    };
    const open = async (room) => { room.lines(); for (let turn = 0; turn < 4; turn += 1) await new Promise(setImmediate); };
    const orders = [['one page', (room) => read(room, page(rows))], ...rows.flatMap((_row, at) => [[`live from row ${at}`, live(at)],
        ...(at ? [[`the older page second, cut at ${at}`, pages(at)], [`the same, its Details read between, cut at ${at}`, pages(at, open)]] : [])])];
    // The store numbers its counts since 21.12.2026, later than every ending that names no attempt.
    for (counted of rows.at(-1).task_attempt == null ? [false] : [true, false]) for (const [order, act] of orders) {
        older = null;
        await kidRoom((cursor) => (cursor ? { messages: older } : { messages: newest, ...(older && { next_cursor: 'page:1', has_more: true }) }), async (room) => {
            await act(room);
            for (const when of [`${order}, tools ${counted ? '' : 'not '}counted`, `${order}, read again`]) {
                assert.deepEqual([room.phase(), collapsedOf(room)],
                    [facts.outcome_phase, facts.reason_code ? 'The task could not get a usable model answer, so it could not finish' : 'KID_REPORT'], `${when}: folded`);
                assert.deepEqual(facesOf(room).sort(), faces, when);
                await room.refresh();
            }
        }, record);
    }
});

test('a later attempt\'s live end takes the earlier attempt\'s report off the answer, as a reload does (#4549)', async () => {
    await kidRoom(() => ({ messages: [kidRow(20, 'KID_REPORT', { ...ENDED, task_attempt: 1 })] }), async (room) => {
        await room.refresh();
        assert.deepEqual(room.lines(), ['answer chat:20']);
        room.log({ type: 'task_done', task_id: 'kid', task_attempt: 2, status: 'failed', ts: '2026-06-05T00:00:40Z',
            outcome_axes: { lifecycle: { status: 'failed' } } });
        assert.equal(room.phase(), 'cancelled', 'the card ends as attempt 2 did');
        const lines = room.lines();
        assert.ok(lines.includes('history-chat-20') && !lines.includes('answer chat:20'), `the report, a line by its row (${lines})`);
        assert.notEqual(collapsedOf(room), 'KID_REPORT', 'and no longer the collapsed answer');
        assert.ok(room.says('KID_REPORT'));
        assert.equal(room.card().dataset.finished, '1', 'closed, never reopened');
    });
});

// A child terminal incident placed in its card by the host (`card_row`), drawn as a System row while that card is absent.
const INCIDENT = { role: 'system', system_type: 'terminal_incident', task_id: 'kid-1', ...CHILD, card_row: 'timeline',
    card_row_id: 'final:kid-1:0123456789abcdef:terminal_incident', text: 'INCIDENT_RECEIPT model-provider outage',
    ts: '2026-09-16T00:02:00Z', history_id: 'h-kid-incident', history_position: { source: 'chat', offset: 3 } };
const kidScheduled = { chat_id: 1, role: 'assistant', is_progress: true, task_id: 'root-1', text: 'scheduled', content: 'scheduled',
    subagent_event: 'scheduled', ts: '2026-09-16T00:00:01Z', ...CHILD };

test('an incident\'s System row leaves when its card takes the row by its id; one being read waits (#4549)', async () => {
    for (const held of [false, true]) {
        let rows = [INCIDENT];
        const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () =>
            (String(url).startsWith('/api/chat/history') ? { profile_scope: PREVIEW_SCOPE, messages: rows } : { active_direct_turns: [] }) }));
        const instance = createChatInstance({ ws: { on() { return () => {}; }, isConnected: () => true, send() {} },
            state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
            stateSnapshots: { begin: () => ({ generation: 1 }), gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {} },
            chatId: 1, idPrefix: 'chat', mountEl: mount });
        const messages = globalThis.document.byId.get('chat-messages');
        const incidentLines = () => { const kid = walkCard(messages, 'kid-1'); if (!kid) return -1; expand(kid);
            return timelineLines(kid).filter((line) => line.dataset.liveLineKey === 'history-h-kid-incident').length; };
        try {
            await instance.refreshHistory({ revision: 1 });
            const [bubble] = systemBubbles(messages);
            assert.ok(bubble, 'no card yet: a System row of the conversation');
            if (!held) offscreen(bubble);
            rows = [kidScheduled, INCIDENT];
            await instance.refreshHistory({ revision: 2 });
            if (held) {
                assert.deepEqual(systemBubbles(messages), [bubble], 'held: the bubble being read stays');
                assert.equal(incidentLines(), 0, 'held: its card waits for it');
                offscreen(bubble);
                await instance.refreshHistory({ revision: 3 });
            }
            for (const read of ['taken', 'again']) {
                assert.equal(systemBubbles(messages).length, 0, `${held ? 'held' : 'away'} ${read}: no System row beside the card`);
                assert.equal(incidentLines(), 1, `${held ? 'held' : 'away'} ${read}: one row of its card`);
                await instance.refreshHistory({ revision: 4 });
            }
        } finally { instance.destroy(); restoreDom(prior); }
    }
});

test('a live answer and its unfinished saved row share one identity in either order; another id stays another row (#4549)', async () => {
    const saved = kidRow(20, 'KID_REPORT', { task_phase: 'unfinished' });
    const again = kidRow(21, 'KID_REPORT', { ts: saved.ts, row_address: saved.row_address, ...ENDED });  // same words, saved twice
    for (const order of ['live first', 'saved first']) {
        let rows = [];
        await kidRoom((cursor) => (cursor ? { messages: [again] } : { messages: rows, next_cursor: 'page:1', has_more: true }), async (room) => {
            await room.refresh();
            if (order === 'live first') { room.live(kidRow(20, 'KID_REPORT')); rows = [saved]; await room.refresh(); }
            else { rows = [saved]; await room.refresh(); room.live(kidRow(20, 'KID_REPORT')); }
            assert.equal(room.lines().length, 1, `${order}: one row`);
            await room.older();
            const lines = room.lines();
            assert.equal(lines.length, 2, `${order}: two saved rows are two (${lines})`);
            // The fixture keeps a reused node's parsed dataset; the markup last built for each line is what it shows.
            const drawn = (key) => room.markup().filter((html) => html.includes(`data-live-line-key="${key}"`)).at(-1) || '';
            assert.match(drawn('history-chat-20'), /data-history-id="chat:20"/, `${order}: the earlier one, a line by its id`);
            assert.doesNotMatch(drawn('history-chat-20'), /data-source-history-id/, `${order}: no longer an answer`);
            assert.match(drawn('terminal-subagent-result-kid'), /data-source-history-id="chat:21"/, `${order}: the later one, the answer`);
        });
    }
});

const READER_REPORT = (n, offset) => ({ chat_id: 1, role: 'assistant', is_progress: false, system_type: '', markdown: false,
    text: `READER_${n}_REPORT words`, ts: `2026-06-05T00:00:1${n}Z`, task_id: `reader${n}`, subagent_task_id: `reader${n}`,
    parent_task_id: 'reader', root_task_id: 'root', delegation_role: 'subagent', subagent_role: 'reader', ...ENDED,
    row_address: `row:1@2026-06-05T00:00:1${n}Z#r${n}`, history_id: `chat:${offset}`, history_position: { source: 'chat', offset } });
const OWNER_NEWER = { chat_id: 1, role: 'user', is_progress: false, system_type: '', text: 'OWNER_NEWER_WORDS', ts: '2026-06-05T00:00:15Z',
    history_id: 'chat:150', history_position: { source: 'chat', offset: 150 } };
const DIGEST = { chat_id: 1, role: 'assistant', is_progress: false, system_type: '', markdown: false, text: 'ROOT_DIGEST',
    ts: '2026-06-05T00:00:20Z', task_id: 'root', root_task_id: 'root', delegation_role: 'root', ...ENDED,
    row_address: 'row:1@2026-06-05T00:00:20Z#root', history_id: 'chat:300', history_position: { source: 'chat', offset: 300 } };
const READER_PARENT = { chat_id: 1, role: 'assistant', is_progress: true, system_type: '', narration: false, task_id: 'reader',
    subagent_task_id: 'reader', parent_task_id: 'root', root_task_id: 'root', delegation_role: 'subagent', subagent_role: 'reader',
    subagent_event: 'cancelled', task_terminal_status: 'cancelled', text: 'reader cancelled', ts: '2026-06-05T00:00:09Z',
    history_id: 'progress:9', history_position: { source: 'progress', offset: 9 } };

for (const [name, pages] of [
    // A delayed read: the newer owner row is already in the feed when the reports' read lands.
    ['a later read of the newest page', { newest: [[OWNER_NEWER, DIGEST], [READER_REPORT(1, 100), READER_REPORT(2, 120), OWNER_NEWER, DIGEST]] }],
    // Load older: the reports come with an older page, their parent with the next one.
    ['an older page, then their parent\'s', { newest: [[OWNER_NEWER, DIGEST]], older: [[READER_REPORT(1, 100), READER_REPORT(2, 120)], [READER_PARENT]] }],
]) test(`a child card shown alone stands at its own rows, before a newer owner row: ${name} (#4549)`, async () => {
    let read = 0;
    const { prior, mount } = installDom(async (url) => {
        if (!String(url).startsWith('/api/chat/history')) return { ok: true, json: async () => ({ active_direct_turns: [] }) };
        const cursor = new URL(url, 'http://local').searchParams.get('cursor');
        const older = pages.older || [];
        const index = cursor ? Number(cursor.split(':')[1]) - 1 : -1;
        const messages = cursor ? older[index] : pages.newest[Math.min(read++, pages.newest.length - 1)];
        const next = index + 1 < older.length ? `page:${index + 2}` : null;
        return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, messages, page_cursor: cursor || 'page:0',
            next_cursor: next, has_more: Boolean(next), window: { complete: false, truncated_by: ['quota'] } }) };
    });
    let instance;
    try {
        instance = createChatInstance({ ws: { on() { return () => {}; }, isConnected: () => true, send() {} },
            state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
            stateSnapshots: { begin: () => ({ generation: 1 }), gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {} },
            chatId: 1, idPrefix: 'chat', mountEl: mount });
        const messages = globalThis.document.byId.get('chat-messages');
        const top = (node) => { while (node && node.parentNode !== messages) node = node.parentNode; return messages.children.indexOf(node); };
        const older = async () => { const button = messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
            for (const handler of button.listeners.get('click')) await handler({ target: button }); };
        for (const _ of pages.newest) await instance.refreshHistory({ revision: read + 1 });
        if (pages.older) await older();
        const owner = top(feedBubbles(messages, 'OWNER_NEWER_WORDS')[0]);
        for (const n of [1, 2]) {
            const card = walkCard(messages, `reader${n}`);
            assert.ok(card && top(card) >= 0 && top(card) < owner, `reader${n} stands before the newer owner row (${top(card)} vs ${owner})`);
        }
        if (pages.older?.length > 1) {
            await older();
            assert.equal(walkCard(messages, 'reader1').parentNode?.dataset?.subagentsFor, 'reader', 'nested under its parent now');
            const owner2 = top(feedBubbles(messages, 'OWNER_NEWER_WORDS')[0]);
            assert.ok(top(walkCard(messages, 'reader1')) < owner2, 'its parent\'s place, before the newer owner row');
        }
    } finally { instance?.destroy(); restoreDom(prior); }
});

// Fifth review of #4549 (R8): a card's place is one row's, a row let go places nothing, words shown with their result's ending
// name its attempt, and a frame that ends nothing decides nothing.
const AT = (second) => `2026-06-05T00:00:${String(second).padStart(2, '0')}Z`;
const working = (kid, offset, second) => ({ ...kidRow(10, `${kid} working`, { subagent_event: 'running' }), task_id: kid, subagent_task_id: kid,
    is_progress: true, ts: AT(second), row_address: undefined, history_id: `progress:${offset}`, history_position: { source: 'progress', offset } });
const cardsAt = (room) => room.messages.children.filter((node) => node.classList.contains('chat-live-card'))
    .map(({ dataset }) => `${dataset.taskId} ${dataset.historySource}:${dataset.historyOffset}`);

test('a card shown alone stands at one row\'s time and position: a later report moves neither, an earlier row both (#4549)', async () => {
    const other = working('other', 1, 5), own = working('kid', 2, 5);
    // The call a later summary records at the card's very time is no row: the summary's position places nothing either.
    const summary = { ...kidRow(30, '', ENDED), role: 'system', system_type: 'task_summary', tool_calls: 1, tool_evidence: {
        observations: [{ key: 'tool:kid:1', ts: AT(5), fact: 'started', tool: 'read_file' }], coverage: { shown: 1, matched: 1 } } };
    for (const later of [REPORT, summary]) {
        let rows = [other, own];
        await kidRoom(() => ({ messages: rows }), async (room) => {
            await room.refresh();
            rows = [other, own, later];
            await room.refresh();
            assert.deepEqual(cardsAt(room), ['other progress:1', 'kid progress:2'], `${later.history_id} is no earlier row of its card`);
        });
        await kidRoom(() => ({ messages: rows }), async (room) => {
            await room.refresh();
            assert.deepEqual(cardsAt(room), ['other progress:1', 'kid progress:2'], 'nor for a client that reads them at once');
        });
    }
    await kidRoom((cursor) => (cursor ? { messages: [working('kid', 3, 5)] }
        : { messages: [working('other', 7, 5), REPORT], next_cursor: 'page:1', has_more: true }), async (room) => {
        await room.refresh();
        assert.deepEqual(cardsAt(room), ['other progress:7', 'kid chat:20']);
        await room.older();
        assert.deepEqual(cardsAt(room), ['kid progress:3', 'other progress:7'], 'an earlier row brings its time and its own position');
    });
});

test('a live call moves a card shown alone earlier, and no later row\'s position places it at that time (#4549)', async () => {
    const call = (second) => ({ type: 'tool_call_started', task_id: 'kid', ts: AT(second), tool: 'read_file', call_id: 'c', args: { path: 'a' } });
    await kidRoom(() => ({ messages: [working('other', 1, 5), REPORT] }), async (room) => {
        await room.refresh();
        const ids = () => cardsAt(room).map((card) => card.split(' ')[0]);
        assert.deepEqual(ids(), ['other', 'kid']);
        room.log(call(5));
        assert.deepEqual(ids(), ['other', 'kid'], 'at the other card\'s very time it keeps its arrival order: chat:20 is the report\'s');
        room.log(call(2));
        assert.deepEqual(ids(), ['kid', 'other'], 'an earlier call moves it');
    });
});

// Every row off the screen: the windows decide what leaves, never the viewport.
async function rowsAway(act) {
    const was = ElementStub.prototype.getBoundingClientRect;
    ElementStub.prototype.getBoundingClientRect = function () {
        const top = this.id === 'chat-messages' ? 0 : 900;
        return { top, bottom: top + 20, left: 0, right: 100, width: 100, height: 20 };
    };
    try { return await act(); } finally { ElementStub.prototype.getBoundingClientRect = was; }
}
const PAR_NOTE = { chat_id: 1, role: 'assistant', is_progress: false, system_type: 'proactive_message', markdown: false, text: 'PAR_NOTE',
    ts: AT(1), task_id: 'par', root_task_id: 'par', delegation_role: 'root', row_address: 'row:1@par#1', history_id: 'chat:1',
    history_position: { source: 'chat', offset: 1 } };
const PAR_WORK = { ...PAR_NOTE, ...ENDED, is_progress: true, system_type: '', narration: true, text: 'PAR_WORK', row_address: undefined,
    history_id: 'progress:1', history_position: { source: 'progress', offset: 1 } };
const LATER = [1, 2].map((n) => ({ ...PAR_NOTE, ...ENDED, system_type: '', text: `LATER_${n}`, ts: AT(40 + n), task_id: `later${n}`,
    root_task_id: `later${n}`, row_address: `row:1@later#${n}`, history_id: `chat:${100 + n}`, history_position: { source: 'chat', offset: 100 + n } }));

test('a parent\'s only row let go places no card of it later: the child stands alone, as in a fresh client (#4549)', async () => {
    const last = [REPORT, ...LATER];
    for (const [name, own] of [['a note', PAR_NOTE], ['a settled card\'s row', PAR_WORK]]) {
        // A settled card still shown when the report lands is its parent's real card; a note alone is none.
        for (const pages of [[[own, LATER[0]], LATER, last], ...(own === PAR_NOTE ? [[[own, LATER[0]], last]] : []), [last]]) {
            let rows;
            await rowsAway(() => kidRoom(() => ({ messages: rows }), async (room) => {
                for (rows of pages) await room.refresh();
                assert.equal(walkCard(room.messages, 'par'), null, `${name}, ${pages.length} reads: no parent card, Working or otherwise`);
                assert.equal(room.card().parentNode, room.messages, `${name}, ${pages.length} reads: its child alone`);
                assert.equal(room.phase(), 'done');
            }));
        }
        // Live after it left, and what still evidences it: the row in the window, or on a loaded older page.
        let rows = [own, LATER[0]];
        await rowsAway(() => kidRoom(() => ({ messages: rows }), async (room) => {
            await room.refresh(); rows = LATER; await room.refresh();
            room.live(kidRow(50, 'KID_LIVE_REPORT'));
            assert.equal(walkCard(room.messages, 'par'), null, `${name}: nor by a live frame`);
        }));
        rows = [own, LATER[0]];
        await rowsAway(() => kidRoom(() => ({ messages: rows }), async (room) => {
            await room.refresh(); rows = [own, ...last]; await room.refresh();
            assert.equal(room.card().parentNode?.dataset?.subagentsFor, 'par', `${name}: still in the window`);
        }));
        rows = [LATER[0]];
        await rowsAway(() => kidRoom((cursor) => (cursor ? { messages: [own] } : { messages: rows, next_cursor: 'page:1', has_more: true }), async (room) => {
            await room.refresh(); await room.older(); rows = [REPORT, LATER[0]]; await room.refresh();
            assert.equal(room.card().parentNode?.dataset?.subagentsFor, 'par', `${name}: on a loaded older page`);
        }));
    }
});

test('a parent\'s row the reader holds, or its live work, still places its card (#4549)', async () => {
    for (const pages of [[[PAR_NOTE, LATER[0]], LATER, [REPORT, ...LATER]], [[PAR_NOTE, LATER[0]], [REPORT, ...LATER]]]) {
        let rows;
        await rowsAway(() => kidRoom(() => ({ messages: rows }), async (room) => {
            const was = globalThis.getSelection;
            try {
                for (rows of pages) {
                    await room.refresh();
                    const [note] = feedBubbles(room.messages, 'PAR_NOTE');
                    globalThis.getSelection = () => ({ isCollapsed: false, rangeCount: 1, getRangeAt: () => ({ startContainer: note, startOffset: 0,
                        endContainer: note, endOffset: 0, intersectsNode: (node) => node === note }) });
                }
                assert.equal(feedBubbles(room.messages, 'PAR_NOTE').length, 1, `${pages.length} reads: selected, it stays`);
                assert.equal(room.card().parentNode?.dataset?.subagentsFor, 'par', `${pages.length} reads: and places its card`);
            } finally { globalThis.getSelection = was; }
        }));
    }
    await kidRoom(() => ({ messages: [REPORT, ...LATER] }), async (room) => {
        room.census([{ activity_id: 'par', chat_id: 1, kind: 'managed_task', phase: 'working', status: 'running' }]);
        await room.refresh();
        assert.equal(room.card().parentNode?.dataset?.subagentsFor, 'par', 'a live parent needs no row');
    });
});

test('words shown with their result\'s ending stay its attempt\'s answer when that attempt\'s notice loads (CLIENT_CONTRACT §5, #4549)', async () => {
    // As the endpoint emits them (tests/test_history_tool_carriers.py): `outcome_attempt` is the result's, null where none is recorded.
    const shown = (attempt) => kidRow(20, 'KID_REPORT', { ...ENDED, outcome_attempt: attempt });
    const notice = (attempt, extra = {}) => ({ ...NOTICE, task_attempt: attempt, ...extra });
    const failed = { task_terminal_status: 'failed', status: 'failed', subagent_event: 'failed', outcome_phase: 'cancelled',
        outcome_axes: { lifecycle: { status: 'failed' } } };
    for (const [name, newest, older] of [['its notice on the older page', shown(1), notice(1)], ['the report on the older page', notice(1), shown(1)],
        ['a result of no ordinal', shown(null), notice(1)], ['an earlier attempt\'s failure on the older page', shown(2), notice(1, failed)]]) {
        await kidRoom((cursor) => (cursor ? { messages: [older] } : { messages: [newest], next_cursor: 'page:1', has_more: true }), async (room) => {
            await room.refresh();
            await room.older();
            const lines = room.lines();
            assert.ok(lines.includes('answer chat:20') && !lines.includes('history-chat-20'), `${name}: still the answer (${lines})`);
            assert.equal(collapsedOf(room), 'KID_REPORT', name);
        });
    }
    // Another attempt stays another: a later end, live or read, and a report saved with its own unnumbered end.
    const end = { type: 'task_done', task_id: 'kid', status: 'failed', ts: AT(40), outcome_axes: { lifecycle: { status: 'failed' } } };
    for (const [name, report, act] of [['a live end of attempt 2', shown(1), (room) => room.log({ ...end, task_attempt: 2 })],
        ['its execution owner\'s attempt 2', shown(1), (room) => room.log({ ...end, execution_owner: { task_id: 'kid', task_attempt: 2 } })],
        ['attempt 2\'s notice', shown(1), (room) => room.older()],
        ['its own unnumbered end', kidRow(20, 'KID_REPORT', ENDED), (room) => room.older()]]) {
        await kidRoom((cursor) => (cursor ? { messages: [notice(2)] } : { messages: [report], next_cursor: 'page:1', has_more: true }), async (room) => {
            await room.refresh();
            assert.deepEqual(room.lines(), ['answer chat:20']);
            await act(room);
            const lines = room.lines();
            assert.ok(lines.includes('history-chat-20') && !lines.includes('answer chat:20'), `${name}: a line of its own (${lines})`);
            assert.ok(room.says('KID_REPORT'), name);
        });
    }
});

test('a live frame that ends nothing takes no report off the answer; an open card redraws a line its end demotes (#4549)', async () => {
    for (const attempt of [{ task_attempt: 1 }, { outcome_attempt: 1 }]) {
        for (const frame of [{ status: 'interrupted' }, { status: 'completed', outcome_final: false }]) {
            await kidRoom(() => ({ messages: [kidRow(20, 'KID_REPORT', { ...ENDED, ...attempt })] }), async (room) => {
                await room.refresh();
                room.log({ type: 'task_done', task_id: 'kid', ts: AT(40), ...frame });
                assert.deepEqual(room.lines(), ['answer chat:20'], `${JSON.stringify({ ...attempt, ...frame })}: no ordinal, no end`);
                assert.equal(collapsedOf(room), 'KID_REPORT');
            });
        }
    }
    await kidRoom(() => ({ messages: [kidRow(5, 'KID_NOTE', { system_type: 'proactive_message' })] }), async (room) => {
        await room.refresh();
        room.lines();  // open
        room.live({ ...kidRow(20, 'KID_LIVE_ANSWER', { task_attempt: 1 }), row_address: undefined });
        const drawn = () => room.markup().filter((html) => html.includes('KID_LIVE_ANSWER')).at(-1);
        const end = (attempt) => room.log({ type: 'task_done', task_id: 'kid', task_attempt: attempt, status: 'failed', ts: AT(40),
            outcome_axes: { lifecycle: { status: 'failed' } } });
        end(1);
        assert.match(drawn(), /class="chat-live-line done expandable/, 'attempt 1\'s answer');
        end(2);  // says nothing its own line does not already say
        assert.match(drawn(), /class="chat-live-line working"/, 'drawn at once as the earlier attempt\'s ordinary line');
    });
});

test('a saved #4549 report keeps its placement across a wordless retry, live echoes and the next history projection', async () => {
    // ElementStub parses a new node's dataset but does not patch it in place. Read the latest rendered
    // attributes for each still-mounted line, keeping DOM order and exact saved ids (and not its random key).
    const mountedRows = room => {
        room.lines();  // expand
        return timelineLines(room.card()).map(({ dataset: { liveLineKey: key } }) => ({ key, html: drawnLine(room, key) }));
    };
    // Each attempt's ending is a line of its own (#6276): a saved one is known by its key, a live one is named by the caller.
    const lines = (room, ...liveEndings) => mountedRows(room)
        .filter(({ key }) => !endingOf(key, 'kid') && !liveEndings.includes(key))
        .map(({ key, html }) => {
            const opening = html.split('>', 1)[0];
            assert.ok(opening, `renderer output for mounted line ${key}`);
            const answer = opening.match(/ data-source-history-id="([^"]+)"/)?.[1];
            const own = opening.match(/ data-history-id="([^"]+)"/)?.[1];
            return answer ? `answer ${answer}` : own ? `history-${own.replace(':', '-')}` : key;
        });
    const first = kidRow(20, 'KID_FIRST_REPORT: every finding in full.');
    const notice = { ...NOTICE, task_attempt: 1 };
    const failure = { task_terminal_status: 'failed', outcome_phase: 'cancelled', outcome_final: true,
        outcome_axes: { lifecycle: { status: 'failed' } } };
    const time = { v: 1, source: 'executor_terminal', occurred_at: AT(40), attempt: { task_attempt: 2 } };
    const endRetry = (room) => room.log({ type: 'task_done', task_id: 'kid', status: 'failed', ts: AT(40), task_attempt: 2,
        outcome_axes: failure.outcome_axes });
    const retryLine = (room) => {
        const shown = mountedRows(room).map(({ key }) => key);
        endRetry(room);
        const added = mountedRows(room).filter(({ key }) => key.startsWith('line-') && !shown.includes(key));
        assert.equal(added.length, 1, 'A2 ends on one line of its own');
        assert.match(added[0].html, /class="chat-live-line cancelled(?: |")/);
        assert.ok(!added[0].html.includes(first.text), 'that line is its status, not another report');
        return added[0].key;
    };
    for (const [saved, terminal_time] of [[first, undefined], [first, time], [{ ...first, task_attempt: 1 }, time]]) {
        const projected = { ...first, ...failure, outcome_attempt: 2, ...(terminal_time && { terminal_time }) };
        let rows = [saved, notice];
        await kidRoom(() => ({ messages: rows }), async (room) => {
            await room.refresh();
            assert.deepEqual(lines(room), ['answer chat:20']);
            assert.equal(collapsedOf(room), first.text);
            const ends = [retryLine(room)];
            assert.equal(room.phase(), 'cancelled');
            const wordless = collapsedOf(room);
            assert.notEqual(wordless, first.text);
            const firstStays = (when) => {
                assert.deepEqual(lines(room, ...ends), ['history-chat-20'], when);
                assert.equal(collapsedOf(room), wordless, when);
                assert.ok(drawnLine(room, 'history-chat-20').includes(first.text), `${when}: the ordinary line shows the whole report`);
            };
            firstStays('A2 has no answer of its own');
            room.live(first);
            firstStays('A1 echoed by address before refresh');

            rows = [projected];
            await room.refresh();
            firstStays(`same saved report with ${terminal_time ? 'known' : 'unknown'} end time`);
            room.live({ ...first, row_address: undefined });
            firstStays('A1 echoed by its live occurrence after refresh');

            // Row addresses need not distinguish two physical saves of the same words. Only the latter owns A2.
            const second = kidRow(45, first.text, { ...failure, task_attempt: 2, ts: first.ts, row_address: first.row_address });
            room.live(second);
            const before = lines(room, ...ends), [old, retry] = before;
            assert.equal(before.length, 2, 'an explicitly numbered A2 live answer is a new line');
            assert.equal(old, 'history-chat-20', 'A2 does not adopt the saved A1 id');
            assert.match(retry, /^line-/, 'the live A2 line is unsaved');
            const node = timelineLines(room.card()).find(line => line.dataset.liveLineKey === retry);
            assert.ok(node);
            await room.refresh();  // the page still knows only A1's saved id
            assert.deepEqual(lines(room, ...ends), ['history-chat-20', retry], 'exact A1 id beats the shared live A2 address');
            rows = [projected, second];
            await room.refresh();
            assert.deepEqual(lines(room, ...ends), ['history-chat-20', 'answer chat:45']);
            assert.ok(timelineLines(room.card()).includes(node), 'the live A2 line takes its own saved stamp in place');
            assert.equal(collapsedOf(room), first.text);
            await room.refresh();
            assert.deepEqual(lines(room, ...ends), ['history-chat-20', 'answer chat:45']);
        });
    }
    // The same transition before the answer has an id: retain the attempt read from its live execution owner.
    await kidRoom(() => ({ messages: [notice] }), async (room) => {
        await room.refresh();
        room.live({ ...first, execution_owner: { task_id: 'kid', task_attempt: 1 } });
        const [line] = lines(room);
        assert.equal(collapsedOf(room), first.text);
        const retry = retryLine(room);
        const wordless = collapsedOf(room);
        assert.notEqual(wordless, first.text);
        room.live(first);
        assert.deepEqual(lines(room, retry), [line], 'the unpersisted A1 stays in its original line');
        assert.equal(collapsedOf(room), wordless, 'the sparse echo does not answer A2');
        assert.ok(drawnLine(room, line).includes(first.text), 'the demoted live line shows the whole report');
    });
    // The worker's ordinary frame carries neither an ordinal nor a saved identity. Its first accepted live end does.
    const liveFirst = { ...first, row_address: undefined };
    const ownerAttempt = { execution_owner: { task_id: 'kid', task_attempt: 1 } };
    const endFirst = (room, attempt = ownerAttempt) => room.log({ type: 'task_done', task_id: 'kid', status: 'completed', ts: AT(30),
        ...attempt, outcome_axes: ENDED.outcome_axes });
    for (const [attempt, terminal_time] of [[ownerAttempt, undefined], [ownerAttempt, time], [{ task_attempt: 1 }, time]]) {
        let rows = [];
        await kidRoom(() => ({ messages: rows }), async (room) => {
            room.live(liveFirst);
            const [line] = lines(room);
            assert.deepEqual(lines(room), [line], 'only the report before any ending');
            assert.match(line, /^line-/);
            endFirst(room, attempt);
            assert.equal(collapsedOf(room), first.text, 'the accepted A1 end keeps its report');
            // The live lifecycle line starts with a generic key, unlike a line first created by a history page.
            // Identify it by the first wordless ending, never by dropping arbitrary line-* keys after the echo.
            const added = mountedRows(room).filter(({ key }) => key !== line);
            assert.equal(added.length, 1, 'A1 adds exactly one lifecycle line');
            const [{ key: lifecycle, html }] = added;
            assert.match(html, /class="chat-live-line done(?: |")/);
            assert.ok(!html.includes(first.text), 'the added line is status, not another report');
            const retry = retryLine(room);
            assert.equal(room.phase(), 'cancelled');
            const wordless = collapsedOf(room);
            assert.notEqual(wordless, first.text, 'A2 fails without reporting, before any history read');
            const assertWordless = when => {
                assert.deepEqual(mountedRows(room).map(row => row.key), [line, lifecycle, retry], when);
                assert.match(drawnLine(room, lifecycle), /class="chat-live-line done(?: |")/, when);
                assert.match(drawnLine(room, retry), /class="chat-live-line cancelled(?: |")/, when);
                assert.match(drawnLine(room, line), /class="chat-live-line working(?: |")/, when);
                assert.deepEqual(mountedRows(room).filter(row => row.html.includes(first.text)).map(row => row.key), [line], when);
                assert.equal(collapsedOf(room), wordless, when);
            };
            assertWordless('A2 ends without words: the demoted A1 report and each attempt\'s own ending are the mounted rows');
            endFirst(room, attempt);
            room.live(liveFirst);
            assert.equal(room.phase(), 'cancelled', 'the stale A1 end cannot replace A2');
            assertWordless('the stale end and identical frame neither add a line nor make the report current');

            rows = [{ ...first, ...failure, outcome_attempt: 2, ...(terminal_time && { terminal_time }) }];
            for (const _ of [1, 2]) {
                await room.refresh();
                const when = `the saved A1 line keeps its identity with ${terminal_time ? 'known' : 'unknown'} A2 time`;
                assert.deepEqual(lines(room, lifecycle, retry), ['history-chat-20'], when);
                assert.equal(collapsedOf(room), wordless, when);
                assert.deepEqual(mountedRows(room).filter(row => row.html.includes(first.text)).map(row => row.key), [line], when);
            }
        });
    }
    await kidRoom(() => ({ messages: [] }), async (room) => {
        room.live(liveFirst);
        const [line] = lines(room);
        endFirst(room);
        const next = kidRow(35, 'KID_SECOND_REPORT', { row_address: undefined });
        room.live(next);
        assert.equal(collapsedOf(room), next.text, 'new plain words are not an echo of A1');
        endFirst(room);  // same end, newly delivered after the next attempt's words
        endRetry(room);
        assert.equal(collapsedOf(room), next.text, 'only A2’s own end binds its report');
        const byWords = text => mountedRows(room).filter(row => row.html.includes(text));
        const [retry] = byWords(next.text);
        assert.ok(retry && retry.key !== line, 'A2 has its own mounted report');
        room.live(liveFirst);
        assert.deepEqual(byWords(first.text).map(row => row.key), [line], 'the A1 occurrence stays separate');
        assert.deepEqual(byWords(next.text).map(row => row.key), [retry.key], 'A2’s words stay on their own line');
        assert.equal(collapsedOf(room), next.text, 'a replay of A1 does not replace A2’s actual words');
    });
});
