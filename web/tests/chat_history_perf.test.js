import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatInstance } from '../modules/chat.js';
import { historyIslandAtEdge } from '../modules/chat_history.js';
import { classifyHistoryStamps, holdsHistory, indexHistoryNodes, retireHistoryNodes } from '../modules/chat_history_replay.js';
import { protectedHistoryRows } from '../modules/chat_history_reveal.js';
import { ElementStub, installDom, nextFrame, PREVIEW_SCOPE, restoreDom, walkCard } from './chat_dom_fixture.js';
import { installDomDouble } from './dom_double.js';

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
        querySelectorAll(selector) { cardScans += 1; return selector === '[data-history-id]' ? rows : []; },
        getBoundingClientRect() { cardMeasures += 1; return { bottom: 500 }; },
    };
    const rows = Array.from({ length: 2688 }, (_, index) => ({
        dataset: { historyId: `chat:${index}` }, closest: (selector) => (selector === '.chat-live-card' ? card : null),
    }));
    const feed = {
        querySelectorAll(selector) { scans += 1; return selector === '[data-history-id]' ? rows : []; },
        getBoundingClientRect() { return { top: 100, bottom: 500 }; },
    };
    assert.equal(historyIslandAtEdge(feed, new Set(rows.map(row => row.dataset.historyId))), true);
    assert.deepEqual({ scans, cardScans, cardMeasures }, { scans: 1, cardScans: 1, cardMeasures: 1 });
});

test('history lookup preserves alias and duplicate copies while only physical stamps certify a card edge', () => {
    const row = (historyId, bottom, versionHistory, card = null) => ({
        dataset: { historyId, versionHistory }, closest: (selector) => (selector === '.chat-live-card' ? card : null),
        querySelectorAll: () => [], getBoundingClientRect: () => ({ bottom }),
    });
    const card = { querySelectorAll: selector => (selector === '[data-history-id]' ? [caption, other] : []), getBoundingClientRect: () => ({ bottom: 180 }) };
    const caption = row('chat:first', 170, 'chat:first chat:revision chat:revision', card);
    const other = row('chat:other', 180, '', card);
    const copy = row('chat:revision', 290, '');
    const rows = [caption, other, copy];
    const feed = { querySelectorAll: selector => (selector === '[data-history-id]' ? rows : []), getBoundingClientRect: () => ({ top: 100, bottom: 200 }) };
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
    const retired = [...timeline.children];
    let lineDisposals = 0, batchDisposals = 0;
    const all = ElementStub.prototype.querySelectorAll;
    t.mock.method(ElementStub.prototype, 'querySelectorAll', function (selector) {
        if (selector === '[data-chat-markdown-enhanced]') {
            if (retired.includes(this)) lineDisposals += 1;
            if (this.isDocumentFragment) batchDisposals += 1;
        }
        return all.call(this, selector);
    });
    const clear = t.mock.method(timeline, 'replaceChildren', function (...nodes) {
        for (const child of [...this.children]) child.remove();
        this.append(...nodes);
    });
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
    assert.deepEqual([lineDisposals, batchDisposals, clear.mock.callCount()], [0, 1, 1],
        'one resource walk and one native clear for a fully retired Notes list');
});

test('retiring mixed Notes keeps newer, focused, and selected lines in their original nodes', t => {
    const { prior, mount } = installDom();
    t.after(() => restoreDom(prior));
    const timeline = document.createElement('div');
    timeline.dataset.liveTimeline = '';
    timeline.getBoundingClientRect = () => ({ top: 100, bottom: 200 });
    mount.append(timeline);
    let measured = 0;
    const line = (id, stamp = 'historyId') => {
        const node = document.createElement('div');
        node.classList.add('chat-live-line');
        node.dataset[stamp] = id;
        node.closest = selector => selector === '[data-live-timeline]' ? timeline : null;
        node.getBoundingClientRect = () => { measured += 1; return { top: 120, bottom: 140 }; };
        timeline.append(node);
        return node;
    };
    const old = line('old'), focused = line('focused'), selected = line('selected'),
        retiredStatus = line('old-status', 'sourceHistoryId'), latest = line('latest', 'sourceHistoryId');
    const button = document.createElement('button');
    focused.append(button);
    button.focus();
    const range = { intersectsNode: node => node === selected };
    document.getSelection = () => ({ isCollapsed: false, rangeCount: 1, getRangeAt: () => range });
    const ids = new Set(['old', 'focused', 'selected', 'old-status', 'latest']);
    const retained = new Set(['latest']);
    const pending = new Set(['latest', 'old']);
    const seen = new Set([...ids].map(id => `history:${id}`));
    const stamps = classifyHistoryStamps(mount, ids, retained, stamps => protectedHistoryRows(mount, new Map(), stamps));
    const clear = t.mock.method(timeline, 'replaceChildren');
    const disposeLine = t.mock.fn(node => assert.equal(node.parentNode, timeline));
    const disposed = [];
    let batch;
    const released = retireHistoryNodes(ids, stamps, pending, seen, {
        release: () => assert.fail('a Notes line must not use ordinary bubble release'),
        disposeLine,
        dispose: fragment => {
            assert.equal(fragment.isDocumentFragment, true);
            assert.equal(fragment.contains(old) && fragment.contains(retiredStatus), true);
            assert.equal(fragment.contains(focused) || fragment.contains(selected) || fragment.contains(latest), false);
            disposed.push([...fragment.children]);
            batch = fragment;
        },
    });
    assert.deepEqual(disposed, [[old, retiredStatus]]);
    assert.deepEqual(disposeLine.mock.calls.map(({ arguments: [node] }) => node), [old, retiredStatus]);
    assert.deepEqual(released, new Set(['old', 'old-status']));
    assert.deepEqual(pending, new Set(['focused', 'selected']));
    assert.deepEqual(seen, new Set(['history:focused', 'history:selected', 'history:latest']));
    assert.deepEqual(timeline.children, [focused, selected, latest]);
    assert.equal(document.activeElement, button);
    assert.equal(document.getSelection().getRangeAt(0), range);
    assert.equal(clear.mock.callCount(), 0, 'no native clear can detach a surviving line');
    assert.equal(measured, 0, 'an empty Notes/feed intersection needs no per-line geometry');
    assert.equal(batch.childNodes.length, 0, 'the detached batch holds no line after its shared disposal');
});

test('a protected heading without a placement stamp holds its card\'s one actual source, then retires', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div'), root = env.el('div', { className: 'chat-live-card' });
        const head = env.el('div'), timeline = env.el('div', { dataset: { liveTimeline: '1' } });
        env.doc.body.append(feed); feed.append(root); root.append(head, timeline);
        const rect = (node, top, bottom) => {
            node.getBoundingClientRect = () => ({ top, bottom });
            node.getClientRects = () => [node.getBoundingClientRect()];
        };
        rect(feed, 100, 400); rect(head, 120, 150); rect(timeline, 160, 300);
        const folded = env.el('div', { className: 'chat-live-card' }), foldedHead = env.el('div');
        feed.append(folded); folded.append(foldedHead);
        rect(foldedHead, 125, 145);
        const record = { root, summaryButtonEl: head, historyIds: new Set(['progress:1', 'progress:2']), items: [
            { lineKey: 'a', historyId: 'progress:1' }, { lineKey: 'b', historyId: 'progress:2' }] };
        const released = { root: folded, summaryButtonEl: foldedHead, items: [{ lineKey: 'x' }],
            historyIds: new Set(['progress:7', 'progress:8']) };
        const records = new Map([['helper', record], ['folded', released]]);
        env.doc.getSelection = () => ({ isCollapsed: true });
        assert.deepEqual([...protectedHistoryRows(feed, records)].sort(), ['progress:1', 'progress:7'],
            'a held heading keeps an actual source of its card, not every line; released rows leave their saved id');
        rect(head, 420, 450); rect(foldedHead, 420, 450);
        assert.deepEqual([...protectedHistoryRows(feed, records)], [], 'the reader left: it retires');
    } finally { env.restore(); }
});

test('a nested helper heading with a retired placement keeps only a surviving row until leaving view', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div'), root = env.el('div', { className: 'chat-live-card subagent',
            dataset: { historySource: 'progress', historyOffset: '120' } });
        const team = env.el('div', { className: 'chat-subagents', dataset: { subagentsFor: 'parent' } }, root);
        const head = env.el('div'); root.append(head);
        env.doc.body.append(feed); feed.append(team);
        feed.getBoundingClientRect = () => ({ top: 100, bottom: 400 });
        let top = 120;
        head.getBoundingClientRect = () => ({ top, bottom: top + 30 });
        head.getClientRects = () => [head.getBoundingClientRect()];
        // After re-nesting the root keeps its old placement, while release only leaves these IDs in the card.
        const first = 'progress:122', second = 'progress:123', ids = new Set([first, second]);
        const records = new Map([['helper', { root, summaryButtonEl: head, historyIds: ids,
            items: [{ historyId: first }, { sourceHistoryId: second }] }]]);
        const pending = new Set();
        const retire = due => retireHistoryNodes(due, classifyHistoryStamps(feed, due, new Set(),
            stamps => protectedHistoryRows(feed, records, stamps)), pending, new Set(), {});
        const released = retire(ids);
        assert.deepEqual(released, new Set([second]), 'only the source not holding the visible heading is released');
        assert.deepEqual(pending, new Set([first]), 'the obsolete placement id cannot hold the current page');
        for (const id of released) ids.delete(id);
        top = 420;
        assert.deepEqual(retire([...pending]), new Set([first]), 'leaving the heading releases the pending source');
        assert.equal(pending.size, 0);
    } finally { env.restore(); }
});

test('a held selection of many delegated lines walks its card\'s rows once and covers the same spans', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        const card = env.el('div', { className: 'chat-live-card', dataset: { taskId: 'helper' } });
        const timeline = env.el('div', { dataset: { liveTimeline: '1' } });
        env.doc.body.append(feed); feed.append(card); card.append(timeline);
        const rect = (node, top, bottom) => {
            node.getBoundingClientRect = () => ({ top, bottom });
            node.getClientRects = () => [node.getBoundingClientRect()];
        };
        rect(feed, 100, 500); rect(card, 110, 490); rect(timeline, 120, 480);
        const run = 'run:1';
        const items = Array.from({ length: 300 }, (_, index) => ({ lineKey: `line:${index}`, historyId: `progress:${index}`,
            activity: { run_id: run, after_seq: index, source: { kind: 'run_events', read_through: index + 1, events: 1 } } }));
        // Thirty held lines of one run, each joining two exact sources ten rows apart: the rows between them
        // are covered through the span, never through the sources set itself.
        for (let index = 0; index < 300; index += 10) {
            items[index].delegatedView = { activity: items[index].activity, parts: [
                { from: items[index].activity, text: 'held' }, { from: items[index + 5].activity, text: 'words' }] };
        }
        const selected = new Set();
        for (const [index, item] of items.entries()) {
            const line = env.el('div', { dataset: { historyId: item.historyId, liveLineKey: item.lineKey } });
            // Only the selected line of each block is held directly. All are below the viewport.
            if (index % 10 === 0) selected.add(line);
            rect(line, 620, 640);
            timeline.append(line);
        }
        const range = { intersectsNode: node => selected.has(node) };
        env.doc.getSelection = () => ({ isCollapsed: false, rangeCount: 1, getRangeAt: () => range });
        let filters = 0;
        const record = { root: card, items: new Proxy(items, { get(target, key, receiver) {
            if (key === 'filter') filters += 1;
            return Reflect.get(target, key, receiver);
        } }) };
        const held = protectedHistoryRows(feed, new Map([['helper', record]]));
        assert.deepEqual([...held].sort(), items.filter((_, i) => i % 10 <= 5).map(item => item.historyId).sort());
        assert.ok(held.has('progress:0') && held.has('progress:5'), 'the joined sources themselves');
        assert.ok(held.has('progress:3'), 'a row between two exact sources of one held line');
        assert.ok(!held.has('progress:8') && !held.has('progress:299'), 'rows no held line spans are not held');
        assert.equal(filters, 1, 'one walk of the card\'s rows for every held line together (frozen prior: one per line)');
    } finally { env.restore(); }
});

test('a degenerate span keeps its exact predicate and view-less held lines never walk their card', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        env.doc.body.append(feed);
        const rect = (node, top, bottom) => {
            node.getBoundingClientRect = () => ({ top, bottom });
            node.getClientRects = () => [node.getBoundingClientRect()];
        };
        rect(feed, 100, 500);
        env.doc.getSelection = () => ({ isCollapsed: true });
        const mount = (taskId, rows) => {
            const card = env.el('div', { className: 'chat-live-card', dataset: { taskId } });
            const timeline = env.el('div', { dataset: { liveTimeline: '1' } });
            card.append(timeline); feed.append(card);
            rect(card, 110, 490); rect(timeline, 120, 480);
            const lines = rows.map(item => {
                const line = env.el('div', { dataset: { historyId: item.historyId, liveLineKey: item.lineKey } });
                rect(line, 130, 150);
                timeline.append(line);
                return line;
            });
            return { card, lines };
        };
        const odd = [
            { lineKey: 'odd:0', historyId: 'odd:0', activity: { run_id: 'odd-run', after_seq: 2, source: { read_through: 6 } } },
            { lineKey: 'odd:1', historyId: 'odd:1', activity: { run_id: 'odd-run', after_seq: 0, source: { read_through: 1 } } },
            { lineKey: 'odd:2', historyId: 'odd:2', activity: { run_id: 'odd-run', after_seq: 9, source: { read_through: 10 } } }];
        // A view whose read through precedes its after: the row crossing its window (after_seq < 3 while
        // read_through > 5) stays its source, its neighbour does not.
        const degenerate = { run_id: 'odd-run', after_seq: 5, source: { read_through: 3 } };
        odd[2].delegatedView = { activity: degenerate, parts: [{ from: degenerate, text: 'odd' }] };
        const oddMounted = mount('odd', odd);
        rect(oddMounted.lines[0], 620, 640);  // only the view's own line is on screen
        rect(oddMounted.lines[1], 620, 640);
        const plain = Array.from({ length: 20 }, (_, index) => ({ lineKey: `p:${index}`, historyId: `chat:${index}` }));
        const plainMounted = mount('plain', plain);
        const oddCount = { filters: 0 }, plainCount = { filters: 0 };
        const proxy = (rows, counter) => new Proxy(rows, { get(target, key, receiver) {
            if (key === 'filter') counter.filters += 1;
            return Reflect.get(target, key, receiver);
        } });
        const records = new Map([
            ['odd', { root: oddMounted.card, items: proxy(odd, oddCount) }],
            ['plain', { root: plainMounted.card, items: proxy(plain, plainCount) }]]);
        const held = protectedHistoryRows(feed, records);
        assert.ok(held.has('chat:3'), 'a view-less protected line holds its own stamp');
        assert.equal(plainCount.filters, 0, 'a card whose held lines carry no projection is never walked');
        assert.equal(oddCount.filters, 1, 'one walk');
        assert.ok(held.has('odd:0') && !held.has('odd:1'), 'the degenerate span holds exactly the row crossing its window');
    } finally { env.restore(); }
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
