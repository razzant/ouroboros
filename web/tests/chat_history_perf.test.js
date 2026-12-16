import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { historyIslandAtEdge } from '../modules/chat_history.js';
import { holdsHistory, indexHistoryNodes } from '../modules/chat_history_replay.js';
import { ElementStub, installDom, nextFrame, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';

const page = (messages, cursor = 'recent', next = null) => ({
    profile_scope: PREVIEW_SCOPE, messages, page_cursor: cursor, next_cursor: next, has_more: next !== null,
    window: { complete: next === null, truncated_by: next ? ['page'] : [] },
});
const progress = index => ({
    role: 'assistant', text: `Inspect source ${index}`, is_progress: true, task_id: 'busy-task',
    ts: new Date(Date.UTC(2026, 8, 12) + index * 1000).toISOString(),
    history_id: `progress:${index}`, history_position: { source: 'progress:r1', offset: index },
});
const message = index => ({
    role: 'assistant', text: `Message ${index}`, ts: '2026-09-11T12:00:00Z',
    history_id: `chat:${index}`, history_position: { source: 'chat:r1', offset: index },
});

function fixture(t, response, routes = new Map()) {
    const handlers = new Map();
    const counters = { timelineParses: 0, historyScans: 0 };
    const calls = [];
    const html = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'innerHTML');
    Object.defineProperty(ElementStub.prototype, 'innerHTML', { ...html, set(value) {
        if (/^\s*<div\s+class="chat-live-line\s/.test(String(value))) counters.timelineParses += 1;
        html.set.call(this, value);
    } });
    const { prior, mount, frames } = installDom(async url => {
        const cursor = new URL(String(url), 'http://local').searchParams.get('cursor');
        if (String(url).startsWith('/api/chat/history')) calls.push(cursor);
        return { ok: true, json: async () => String(url).startsWith('/api/chat/history')
            ? (cursor ? routes.get(cursor) : response) : { active_direct_turns: [] } };
    });
    const instance = createChatInstance({
        ws: { on(type, handler) { handlers.set(type, handler); return () => handlers.delete(type); },
            isConnected: () => true, send() {} },
        state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 },
        updateUnreadBadge() {}, stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }), gate() { return Promise.resolve(this.begin()); },
            isCurrent: () => true, apply() {} },
        chatId: 2, idPrefix: 'chat', mountEl: mount, asPanel: true,
    });
    const messages = document.byId.get('chat-messages');
    const query = messages.querySelectorAll.bind(messages);
    messages.querySelectorAll = selector => {
        if (selector === '[data-history-id]') counters.historyScans += 1;
        return query(selector);
    };
    t.after(() => {
        instance.destroy();
        restoreDom(prior);
        Object.defineProperty(ElementStub.prototype, 'innerHTML', html);
    });
    return {
        instance, messages, counters, frames, calls,
        emit: row => handlers.get('chat')({ chat_id: 2, ...row }),
        async older() {
            const button = messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
            for (const handler of button.listeners.get('click')) await handler({ target: button });
        },
    };
}

for (const count of [100, 500, 1000]) {
    test(`replaying ${count} rows builds each timeline item once and keeps live append incremental`, async t => {
        const f = fixture(t, page(Array.from({ length: count }, (_, index) => progress(index + 1))));
        assert.equal((await f.instance.refreshHistory({ revision: 1 })).painted, true);
        assert.equal(f.counters.timelineParses, count);
        const card = walkCard(f.messages, 'busy-task');
        const timeline = card.querySelector('.chat-live-timeline');
        assert.equal(timeline.children.length, count);
        const first = timeline.firstElementChild;
        f.counters.timelineParses = 0;
        await f.instance.refreshHistory({ revision: 2 });
        assert.equal(f.counters.timelineParses, 0, 'unchanged replay does not rebuild timeline markup');
        f.emit({ ...progress(count + 1), content: `A new live update ${count + 1}` });
        assert.equal(f.counters.timelineParses, 1, 'one live update appends one item after the batch flush');
        assert.equal(timeline.firstElementChild, first);
        assert.equal(timeline.children.length, count + 1);
    });
}

test('idle scrolling does not rescan retained history or repaint pager controls', async t => {
    const f = fixture(t, page(Array.from({ length: 1000 }, (_, index) => message(index))));
    await f.instance.refreshHistory({ revision: 1 });
    f.messages.scrollTop = 400;
    f.counters.historyScans = 0;
    const button = f.messages.querySelector('.chat-load-older').querySelector('.chat-load-older-btn');
    const text = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'textContent');
    let controlWrites = 0;
    Object.defineProperty(button, 'textContent', { ...text, set(value) {
        controlWrites += 1;
        text.set.call(this, value);
    } });
    // Each scroll is read on its frame, the room's other readers after it (the pager among them): those frames run.
    let framed = 0;
    for (let index = 0; index < 20; index += 1) {
        f.messages.scrollTop = 400 + index * 10;
        for (const handler of f.messages.listeners.get('scroll')) handler({ target: f.messages });
        framed += f.frames.size;
        nextFrame();
    }
    assert.ok(framed >= 20, 'every scroll asked for its frame');
    assert.equal(f.counters.historyScans, 0);
    assert.equal(controlWrites, 0);
});

test('a large newer-page island scans the feed once and measures its shared card once', () => {
    let scans = 0, cardScans = 0, cardMeasures = 0;
    const card = {
        querySelectorAll() { cardScans += 1; return rows; },
        getBoundingClientRect() { cardMeasures += 1; return { bottom: 500 }; },
    };
    const rows = Array.from({ length: 2688 }, (_, index) => ({
        dataset: { historyId: `chat:${index}` }, closest: () => card,
    }));
    const feed = {
        querySelectorAll() { scans += 1; return rows; },
        getBoundingClientRect() { return { top: 100, bottom: 500 }; },
    };
    assert.equal(historyIslandAtEdge(feed, new Set(rows.map(row => row.dataset.historyId))), true);
    assert.deepEqual({ scans, cardScans, cardMeasures }, { scans: 1, cardScans: 1, cardMeasures: 1 });
});

test('history lookup preserves alias and duplicate copies while only physical stamps certify a card edge', () => {
    const row = (historyId, bottom, versionHistory, card = null) => ({
        dataset: { historyId, versionHistory }, closest: () => card,
        querySelectorAll: () => [], getBoundingClientRect: () => ({ bottom }),
    });
    const card = { querySelectorAll: () => [caption, other], getBoundingClientRect: () => ({ bottom: 180 }) };
    const caption = row('chat:first', 170, 'chat:first chat:revision chat:revision', card);
    const other = row('chat:other', 180, '', card);
    const copy = row('chat:revision', 290, '');
    const rows = [caption, other, copy];
    const feed = { querySelectorAll: () => rows, getBoundingClientRect: () => ({ top: 100, bottom: 200 }) };
    const ids = new Set(['chat:first', 'chat:revision', 'chat:other', 'chat:missing']);
    const indexed = indexHistoryNodes(feed, ids);
    for (const id of ids) assert.deepEqual(indexed.get(id) || [], rows.filter(node => holdsHistory(node, id)));
    assert.equal(historyIslandAtEdge(feed, ids), false, 'the second copy is still beyond the newer edge');
    copy.getBoundingClientRect = () => ({ bottom: 280 });
    assert.equal(historyIslandAtEdge(feed, ids), true);
    rows.pop();
    assert.equal(historyIslandAtEdge(feed, new Set(['chat:revision', 'chat:other'])), false,
        'the alias finds the caption but does not replace its physical stamp in a mixed card');
    assert.equal(historyIslandAtEdge(feed, new Set(['chat:first']), ids), true,
        'a mixed card may straddle contiguous retained groups');
    assert.equal(historyIslandAtEdge(feed, new Set(['chat:first']), new Set(['chat:first'])), false,
        'a physically held but disconnected island does not certify the edge');
    assert.equal(historyIslandAtEdge(feed, new Set(['chat:missing'])), false);
    card.getBoundingClientRect = () => ({ bottom: 99 });
    assert.equal(historyIslandAtEdge(feed, ids), false, 'the island is entirely above the read edge');
});

test('an unexpanded card can mark a newer edge by its own saved placement without mounted lines', () => {
    const card = {
        dataset: { historySource: 'progress', historyOffset: '41' }, classList: new Set(['chat-live-card']),
        querySelectorAll: () => [], getBoundingClientRect: () => ({ bottom: 190 }),
    };
    card.classList.contains = key => card.classList.has(key);
    const feed = { children: [card], querySelectorAll: () => [], getBoundingClientRect: () => ({ top: 100, bottom: 200 }) };
    assert.equal(historyIslandAtEdge(feed, new Set(['progress:41'])), true);
    assert.equal(historyIslandAtEdge(feed, new Set(['progress:42'])), false, 'no inference from matching task or nearby position');
});

test('a newer wheel gesture pages only once its retained island reaches the edge', async t => {
    const rect = ElementStub.prototype.getBoundingClientRect;
    ElementStub.prototype.getBoundingClientRect = function () {
        if (this.dataset.historyId) return { top: 1000, bottom: 1020, width: 100, height: 20 };
        return rect.call(this);
    };
    t.after(() => { ElementStub.prototype.getBoundingClientRect = rect; });
    const recent = page([message(900)], 'page:recent', 'before:1');
    const first = page(Array.from({ length: 80 }, (_, index) => message(index + 101)), 'page:1', 'before:2');
    const routes = new Map([
        ['page:recent', recent], ['before:1', first],
        ['before:2', page([message(2)], 'page:2', 'before:3')], ['before:3', page([message(1)], 'page:3')],
    ]);
    const f = fixture(t, recent, routes);
    await f.instance.refreshHistory({ revision: 1 });
    for (let index = 0; index < 3; index += 1) await f.older();
    const wheel = timeStamp => {
        for (const handler of f.messages.listeners.get('wheel')) {
            handler({ type: 'wheel', deltaY: 1, target: f.messages, timeStamp });
        }
        nextFrame();
    };
    f.messages.scrollTop = 300;
    f.counters.historyScans = 0;
    wheel(1000);
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3']);
    assert.equal(f.counters.historyScans, 1);
    for (const node of f.messages.querySelectorAll('[data-history-id]')) {
        if (Number(node.dataset.historyId.split(':').at(-1)) >= 101) {
            node.getBoundingClientRect = () => ({ top: 2, bottom: 18, width: 100, height: 16 });
        }
    }
    wheel(1400);
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(f.calls, [null, 'before:1', 'before:2', 'before:3', 'page:recent']);
});

test('evicting an offscreen page removes all its task rows before rendering that card', async t => {
    const count = 100;
    const routes = new Map([
        ['before:1', page(Array.from({ length: count }, (_, index) => progress(index + 1)), 'page:1', 'before:2')],
        ...[2, 3, 4].map(index => [`before:${index}`, page([message(index)], `page:${index}`,
            index < 4 ? `before:${index + 1}` : null)]),
    ]);
    const f = fixture(t, page([message(0)], 'recent', 'before:1'), routes);
    await f.instance.refreshHistory({ revision: 1 });
    await f.older();
    const card = walkCard(f.messages, 'busy-task');
    const timeline = card.querySelector('.chat-live-timeline');
    assert.equal(timeline.children.length, count);
    // The page is outside the reading viewport, so it is eligible for release.
    const offscreen = node => {
        node.getBoundingClientRect = () => ({ top: -10000, bottom: -9990, width: 100, height: 10 });
        for (const child of node.children) offscreen(child);
    };
    offscreen(card);
    f.messages.scrollTop = 100;
    await f.older();
    await f.older();
    f.counters.timelineParses = 0;
    await f.older();
    assert.equal(f.counters.timelineParses, 0, 'removed rows are never parsed again during page release');
    assert.equal(timeline.children.length, 0);
    assert.equal(walkCard(f.messages, 'busy-task'), null);
});

// A page's rows look their prior bubble up only when one could be mounted (C5): the feed is scanned a fixed number of
// times per page, not once or more per row (frozen: four scans per row, O(rows²) per page).
test('replaying a page scans the feed a fixed number of times, however many rows it holds', async t => {
    const feedScans = new Map();
    for (const count of [50, 200]) {
        await t.test(`${count} rows`, async t => {
            const f = fixture(t, page(Array.from({ length: count }, (_, index) => message(index))));
            let scans = 0;
            const all = f.messages.querySelectorAll, one = f.messages.querySelector.bind(f.messages);
            f.messages.querySelectorAll = selector => { scans += 1; return all(selector); };
            f.messages.querySelector = selector => { scans += 1; return one(selector); };
            assert.equal((await f.instance.refreshHistory({ revision: 1 })).painted, true);
            assert.equal(f.messages.querySelectorAll('.chat-bubble[data-history-id]').length, count, 'every row mounted once');
            feedScans.set(count, scans - 1);
        });
    }
    assert.ok(feedScans.get(200) <= feedScans.get(50) + 4, `feed scans for 50 / 200 rows: ${[...feedScans.values()]}`);
});
