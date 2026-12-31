import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { cardRowSummary } from '../modules/chat_row_placement.js';
import { mergeHistoricalTimelineItem } from '../modules/chat_history_replay.js';
import { updateLiveTimelineItem } from '../modules/chat_render_batch.js';
import { summarizeChatLiveEvent, summarizeLogEvent } from '../modules/log_events.js';
import { PREVIEW_SCOPE, installDom, restoreDom, walkCard } from './chat_dom_fixture.js';

const TASK = 'reasoning-task';
const stamp = index => `2026-10-21T08:00:0${index}Z`;
const text = count => `Earlier reasoning not replayed after ${count} history change${count === 1 ? '' : 's'} (${count * 2} turns).`;
const checkpoint = (count, main = true) => ({
    type: 'task_checkpoint', task_id: TASK, checkpoint_kind: 'prompt_prefix_break', round: count,
    reasoning_retired: { index: 2, cause: 'messages', turns: 2, blocks: 3 }, ts: stamp(count),
    ...(main ? { progress_row_emitted: true } : {}),
});
const progress = count => ({
    role: 'system', system_type: 'host_progress', is_progress: true, narration: false, task_id: TASK,
    card_row: 'timeline', card_row_id: `${TASK}:reasoning_retired`, text: text(count), content: text(count), ts: stamp(count),
});
const stored = (row, index) => ({ ...row, history_id: `progress:${index}`,
    history_position: { source: 'progress', offset: index } });

test('Main and helper retirement checkpoints are labelled only in Logs', () => {
    for (const main of [true, false]) {
        const event = checkpoint(1, main);
        const view = summarizeChatLiveEvent(event);
        assert.equal(view.visible, false);
        assert.equal(view.promote, false);
        assert.equal(view.human, false);
        assert.equal(view.terminal, false);
        assert.equal('receipt' in view, false);
        assert.equal(summarizeLogEvent(event).headline, 'Earlier reasoning not replayed (2 turns)');
        event.reasoning_retired.turns = 1;
        assert.equal(summarizeLogEvent(event).headline, 'Earlier reasoning not replayed (1 turn)');
    }
    const ordinary = { type: 'task_checkpoint', task_id: TASK, checkpoint_kind: 'prompt_prefix_break', round: 3 };
    assert.equal(summarizeChatLiveEvent(ordinary).visible, true);
    assert.equal(summarizeLogEvent(ordinary).headline, 'The request no longer continues the one before: the model reads it again from where they part');
    assert.notEqual(summarizeChatLiveEvent(checkpoint(1, false)).dedupeKey,
        summarizeChatLiveEvent({ ...checkpoint(1, false), task_id: 'another-task' }).dedupeKey);
});

test('the one retirement row keeps its latest cumulative count across ordered and reverse history reloads', () => {
    const live = { items: [] };
    for (const count of [1, 2]) {
        const row = progress(count), summary = cardRowSummary(row, 'working', row.ts);
        updateLiveTimelineItem(live, summary, { ts: row.ts, rawTs: row.ts, syntheticKey: summary.dedupeKey,
            headline: summary.headline, inPlaceByKey: true });
    }
    assert.equal(live.items.length, 1);
    assert.equal(live.items[0].headline, text(2));
    for (const order of [[1, 2], [2, 1], [1, 2, 1, 2]]) {
        const replay = { items: [] };
        for (const count of order) {
            const row = stored(progress(count), count);
            mergeHistoricalTimelineItem(replay, cardRowSummary(row, 'working', row.ts), row, row.ts);
        }
        assert.equal(replay.items.length, 1);
        assert.equal(replay.items[0].headline, text(2));
        assert.equal(replay.items[0].sourceHistoryId, 'progress:2');
    }
});

function fixture(t) {
    const handlers = new Map(), calls = [], pendingAsks = [], lookup = new Map();
    let rows = [], revision = 0;
    const env = installDom(async url => {
        calls.push(String(url));
        const { pathname, searchParams } = new URL(url, 'http://local');
        let data = { active_direct_turns: [] };
        if (pathname === '/api/chat/history') data = { messages: rows, window: { complete: true } };
        if (pathname === '/api/chat/receipts') {
            const keys = searchParams.getAll('pending');
            pendingAsks.push(keys);
            data = { receipts: keys.map(key => lookup.get(key)).filter(Boolean) };
        }
        return { ok: true, json: async () => ({ profile_scope: PREVIEW_SCOPE, ...data }) };
    }, { timelineText: true });
    document.defaultView = Object.assign(window, { innerWidth: 1000, getComputedStyle });
    const instance = createChatInstance({
        ws: { on(type, handler) { handlers.set(type, handler); return () => handlers.delete(type); },
            isConnected: () => true, servingProfileScope: () => PREVIEW_SCOPE, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
        stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }),
            gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {} },
        chatId: 1, idPrefix: 'chat', mountEl: env.mount,
    });
    t.after(() => { instance.destroy(); restoreDom(env.prior); });
    const feed = document.byId.get('chat-messages');
    const card = () => walkCard(feed, TASK);
    return {
        feed, card, lines: () => card().querySelector('.chat-live-timeline').children,
        readCount: () => calls.filter(url => String(url).startsWith('/api/chat/history')).length,
        pendingAsks, lookupReceipt: receipt => lookup.set(receipt.pending_row, { chat_id: 1, task_id: TASK, ...receipt }),
        refresh: messages => { rows = messages; return instance.refreshHistory({ revision: ++revision }); },
        reveal: instance.revealSource,
        log: row => handlers.get('log')({ chat_id: 1, data: { chat_id: 1, ...row } }),
        progress: row => handlers.get('chat')({ chat_id: 1, ...row }),
        save: receipt => handlers.get('chat_row_saved')({ chat_id: 1, task_id: TASK, ...receipt }),
    };
}

test('only Main updates one task row; interleaved helper checkpoints do not reset its count', t => {
    const f = fixture(t);
    f.progress({ role: 'assistant', is_progress: true, narration: true, task_id: TASK,
        text: 'Inspecting context', content: 'Inspecting context', ts: stamp(0) });
    const timeline = f.card().querySelector('.chat-live-timeline');
    const before = timeline.children.length;
    for (const count of [1, 2]) {
        f.progress(progress(count));
        f.log(checkpoint(count));
        f.log(checkpoint(1, false));
        assert.equal(timeline.children.length, before + 1);
        assert.ok(f.lines().at(-1).textContent.includes(text(count)));
        assert.equal(f.feed.querySelectorAll('.chat-bubble').filter(row => !row.classList.contains('typing-bubble')).length, 0);
        assert.equal(document.body.querySelectorAll('.toast').length, 0);
    }
});

// Different physical appends can share a millisecond and the same logical card row id.
const instant = count => `2026-10-21T08:00:01.000${String(count).padStart(3, '0')}Z`;
const savedAddress = count => `row:1@${instant(count)}#${String(count).repeat(12)}`;
const pendingKey = count => `pending:progress:1@${instant(count)}#${String(count).repeat(64)}`;
const liveSaved = count => ({ ...progress(count), ts: instant(count), row_address: savedAddress(count), stored_history_id: `progress:${count}` });
const held = count => ({ ...progress(count), ts: instant(count), pending_row: pendingKey(count) });
const confirm = count => ({ pending_row: pendingKey(count), row_address: savedAddress(count), stored_history_id: `progress:${count}` });
const descriptors = f => f.lines().map(({ dataset }) => [dataset.rowAddress, dataset.rowWords]);

test('a held cumulative edit waits for its exact save, keeps the pin and quotes its own words', async t => {
    const f = fixture(t);
    f.progress(liveSaved(1));
    const first = f.lines()[0];
    assert.equal((await f.reveal(savedAddress(1)))?.state, 'found');
    f.progress({ ...liveSaved(2), card_row_id: `${TASK}:neighbor`, text: 'Other checkpoint', content: 'Other checkpoint' });
    const reads = f.readCount();
    f.progress(held(4));
    f.progress(held(3));
    f.save(confirm(3));
    f.save({ ...confirm(4), pending_row: pendingKey(5) });
    assert.deepEqual(descriptors(f), [[savedAddress(1), text(1)], [savedAddress(2), 'Other checkpoint']]);
    f.save(confirm(4));
    assert.equal(f.lines()[0], first, 'the pasted address still lands on the pinned node');
    assert.deepEqual(descriptors(f), [[savedAddress(1), text(1)], [savedAddress(2), 'Other checkpoint'], [savedAddress(4), text(4)]]);
    assert.ok(f.lines()[2].textContent.includes(text(4)));
    assert.equal(f.readCount(), reads, 'the receipt performs no history read');

    const updated = f.lines()[2];
    for (const open of f.feed.listeners.get('contextmenu')) open({ target: updated, clientX: 40, clientY: 80, preventDefault() {} });
    const reply = document.body.querySelector('[data-row-action="reply"]');
    assert.equal(reply.disabled, false);
    for (const click of reply.listeners.get('click')) click({ target: reply, stopPropagation() {} });
    const staged = JSON.parse(sessionStorage.getItem(`ouro_chat_reply:${PREVIEW_SCOPE}`));
    assert.deepEqual([staged.address, staged.snippet, staged.role], [savedAddress(4), text(4), 'system']);
});

test('reverse history replay outranks a stale delayed edit and keeps the exact saved words', async t => {
    const f = fixture(t);
    f.progress(liveSaved(1));
    f.progress(held(2));
    const newest = { ...stored(liveSaved(3), 3), text: 'Corrected checkpoint', content: 'Corrected checkpoint' };
    assert.equal((await f.refresh([newest, stored(liveSaved(1), 1)])).painted, true);
    const latest = f.lines()[0], reads = f.readCount();
    f.save(confirm(2));
    assert.equal(f.lines()[0], latest);
    assert.deepEqual(descriptors(f), [[savedAddress(3), 'Corrected checkpoint']]);
    assert.equal(f.readCount(), reads);
});

test('a missed save uses the existing bounded lookup for the latest edit and updates the unpinned line in place', async t => {
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: Date.now() });
    const f = fixture(t);
    f.progress(liveSaved(1));
    const line = f.lines()[0], reads = f.readCount();
    f.progress(held(2));
    f.progress(held(3));
    f.lookupReceipt(confirm(3));
    t.mock.timers.tick(6000);
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(f.pendingAsks, [[pendingKey(3)]]);
    assert.equal(f.lines()[0], line);
    assert.deepEqual(descriptors(f), [[savedAddress(3), text(3)]]);
    assert.ok(line.textContent.includes(text(3)));
    assert.equal(f.readCount(), reads);
});
