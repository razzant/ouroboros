import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatHistoryPager } from '../modules/chat_history.js';
import { createHistoryReveal, protectedHistoryRows } from '../modules/chat_history_reveal.js';
import { installDomDouble } from './dom_double.js';

const recent = { messages: [{ history_id: 'chat:900', text: 'now' }], page_cursor: 'replay:recent', next_cursor: 'before:899',
    has_more: true, after_cursor: 'after:1', window: { complete: false } };
const around = (anchor = { state: 'found', task_id: 't-old', history_id: 'chat:100' }) => ({
    messages: [{ history_id: 'chat:99', text: 'before' }, { history_id: 'chat:100', text: 'the task', task_id: 't-old' }],
    page_cursor: 'replay:around', next_cursor: 'before:99', has_more: true, window: { complete: false }, anchor });

function harness(answer) {
    const calls = [], applied = [];
    let arrive = true;
    const pager = createChatHistoryPager({
        fetchPage: async (cursor, options) => { calls.push({ cursor, around: options.around }); return answer(cursor, options); },
        applyPage: (messages, descriptor) => applied.push({ messages, ...descriptor }),
        releasePage: () => {}, canArrive: () => arrive, applyArrivals: () => {},
    });
    pager.acceptRecent(recent);
    return { pager, calls, applied, stopArrivals: () => { arrive = false; } };
}

test('a read around one task lands as its own chain and leaves the present, its arrivals and Retry alone', async () => {
    const h = harness((cursor) => (cursor === 'after:1' ? { messages: [], after_cursor: 'after:2', window: {} } : around()));
    assert.equal(h.pager.pageOf('chat:900'), 'replay:recent', 'the recent page names its own replay cursor');
    const result = await h.pager.around('task:t-old', () => true);
    assert.equal(result.status, 'applied');
    assert.deepEqual(result.anchor, { state: 'found', task_id: 't-old', history_id: 'chat:100' });
    assert.deepEqual(h.calls.at(-1), { cursor: null, around: 'task:t-old' });
    assert.equal(h.applied.at(-1).direction, 'around', 'never `latest`: the jumped page is not the present');
    const state = h.pager.getState();
    assert.equal(state.firstPage.requestCursor, 'replay:around');
    assert.equal(state.canOlder, true);
    assert.equal(h.pager.pageOf('chat:900'), null, 'the left chain is no longer this chain');
    assert.equal(h.pager.pageOf('chat:100'), 'replay:around');
    // The window still reads only what arrived since its newest read: the jump did not forget where that starts.
    await h.pager.read();
    assert.equal(h.calls.at(-1).cursor, 'after:1');
});

test('a task with no place to land, a superseded read and a failed read change nothing', async () => {
    let answer = around({ state: 'absent', task_id: 't-none' });
    const h = harness(() => (typeof answer === 'function' ? answer() : answer));
    const before = h.pager.getState().firstPage;
    assert.deepEqual(await h.pager.around('task:t-none', () => true), { status: 'anchor', anchor: { state: 'absent', task_id: 't-none' } });
    answer = around();
    assert.deepEqual(await h.pager.around('task:t-old', () => false), { status: 'superseded' });
    answer = () => { throw Object.assign(new Error('503'), { status: 503 }); };
    assert.equal((await h.pager.around('task:t-old', () => true)).status, 'error');
    const after = h.pager.getState();
    assert.equal(after.firstPage, before, 'the reader keeps the chain they were reading');
    assert.equal(after.error, null, 'a navigation that failed is its own failure, never the window’s Retry');
    assert.equal(h.applied.length, 1, 'only the first recent read was ever applied');
    // The working path still lands.
    answer = around();
    assert.equal((await h.pager.around('task:t-old', () => true)).status, 'applied');
});

test('a newer navigation supersedes one still loading; a left page is read again by its own cursor', async () => {
    const waits = [];
    const h = harness((cursor, options) => new Promise((resolve) => waits.push(() => resolve(cursor === 'replay:recent'
        ? { ...recent, after_cursor: undefined } : around({ state: 'found', task_id: options.around.slice(5), history_id: 'chat:100' })))));
    const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
    const first = h.pager.around('task:t-a', () => true);
    await tick();  // the first read is in flight
    const second = h.pager.around('task:t-b', () => true);
    await tick();
    assert.deepEqual(h.calls.map((call) => call.around), ['task:t-a', 'task:t-b']);
    waits[0]();
    waits[1]();
    assert.equal((await first).status, 'disposed', 'an answer arriving for a superseded read is dropped');
    assert.equal((await second).anchor.task_id, 't-b');
    assert.equal(h.applied.length, 2, 'only the newer navigation applied');
    const back = h.pager.revisit('replay:recent', () => true);
    await tick();
    waits[2]();
    assert.equal((await back).status, 'applied');
    assert.equal(h.applied.at(-1).direction, 'revisit');
    assert.equal(h.pager.pageOf('chat:900'), 'replay:recent');
});

test('a navigation leaves the window’s Retry unless its page replaces the chain, and waits out a window read', async () => {
    let release = null;
    const h = harness((cursor, options) => {
        if (options.around) return around(options.around === 'task:t-none' ? { state: 'absent', task_id: 't-none' } : undefined);
        if (cursor === 'before:899') return Promise.reject(Object.assign(new Error('offline'), { status: 0 }));
        if (cursor === 'before:99') return new Promise((resolve) => { release = () => resolve({ messages: [{ history_id: 'chat:98' }],
            page_cursor: 'replay:98', next_cursor: 'before:97', has_more: true, window: {} }); });
        return { messages: [], after_cursor: 'after:2', window: {} };
    });
    assert.equal((await h.pager.older()).status, 'error');
    assert.ok(h.pager.getState().error, 'the older read failed: the window offers its Retry');
    assert.equal((await h.pager.around('task:t-none', () => true)).status, 'anchor');
    assert.ok(h.pager.getState().error, 'a navigation with nowhere to land leaves the window’s Retry');
    assert.equal((await h.pager.around('task:t-old', () => true)).status, 'applied');
    assert.equal(h.pager.getState().error, null, 'its page replaced the chain the failure belonged to');
    const older = h.pager.older();
    const jump = h.pager.around('task:t-again', () => true);  // a window read is in flight: the navigation waits, never “busy”
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(h.calls.at(-1).cursor, 'before:99', 'it has not asked yet');
    release();
    assert.equal((await older).status, 'applied');
    assert.equal((await jump).status, 'applied');
    assert.equal(h.calls.at(-1).around, 'task:t-again');
});

test('only a read of the present restarts the arrivals', async () => {
    const h = harness((cursor, options) => (options.around ? around()
        : cursor ? { messages: [], after_cursor: `${cursor}+`, window: {} } : { ...recent, after_cursor: 'after:9' }));
    await h.pager.around('task:t-old', () => true);
    assert.equal(h.pager.getState().away, true, 'the chain began at a navigation: it is not the present');
    assert.equal((await h.pager.latest()).status, 'applied');
    assert.equal(h.pager.getState().away, false);
    await h.pager.read();
    assert.equal(h.calls.at(-1).cursor, 'after:9', 'the newest read names where the next arrivals start');
});

test('a landing is the task’s card, else its own row, and nothing when the page holds none of it', async () => {
    const node = (data) => ({ isConnected: true, dataset: data });
    const card = node({ taskId: 't-card' }), reply = node({ taskId: 't-reply' }), stamped = node({ historyId: 'chat:7' });
    const feed = { querySelectorAll: (selector) => (selector === '[data-task-id]' ? [reply, card] : [reply, card, stamped]) };
    const records = new Map([['t-card', { root: card }], ['t-gone', { root: { isConnected: false, dataset: { taskId: 't-gone' } } }]]);
    let result = { status: 'applied', anchor: { state: 'found', history_id: 'chat:7' } };
    let atNewest = true;
    const reading = { stick: true, nearBottom: () => atNewest, claim: () => () => true };
    const pages = { 'chat:1': 'replay:here', 'progress:100': 'replay:card' };
    const pager = { around: async () => result, revisit: async () => result, pageOf: (id) => pages[id] ?? null };
    const reveal = createHistoryReveal({ pager, reading, feed, records, present: () => true });
    let reads = 0;
    pager.around = async () => { reads += 1; return result; };
    const { held, ...left } = reveal.departure({ historyId: 'chat:1' });
    assert.deepEqual(left, { anchor: { historyId: 'chat:1' }, cursor: 'replay:here', present: true });
    // At Back's time: whether a page of the chain still holds it (one let go is read again before a mere neighbour).
    assert.equal(held(), true);
    delete pages['chat:1'];
    assert.equal(held(), false, 'its page was let go');
    pages['chat:1'] = 'replay:here';
    // Held to the newest message but moved off it without a gesture (focus, find in page): a passage, not the present.
    atNewest = false;
    assert.equal(reveal.departure({ historyId: 'chat:1' }).present, false);
    reading.stick = false;
    atNewest = true;
    assert.equal(reveal.departure({ historyId: 'chat:1' }).present, false, 'a reader who let go of the newest is reading');
    // A collapsed card's header names no row: its page is the one holding the card's earliest row.
    const header = { historyId: '', cardChain: [{ node: { dataset: { taskId: 't-c', historySource: 'progress', historyOffset: '100' } } }] };
    assert.equal(reveal.departure(header).cursor, 'replay:card');
    assert.equal(reveal.departure({ historyId: '' }).cursor, null);
    // A helper's heading can inherit an outer history ID, which is not evidence for that helper.
    const child = { root: header.cardChain[0].node, isSubagent: true, historyIds: new Set(['progress:100']) };
    records.set('t-c', child);
    const heading = { ...header, cardChain: [{ ...header.cardChain[0], taskId: 't-c' }], historyId: 'chat:1' };
    assert.equal(reveal.departure(heading).cursor, 'replay:card');
    child.historyIds.clear();
    assert.equal(reveal.departure(heading).cursor, null, 'no sibling or ancestor replay for a heading without a source');
    assert.equal(reveal.departure({ ...heading, lineKey: 'drawn-line' }).cursor, 'replay:here', 'an actual line keeps its own ID');
    assert.equal((await reveal.task('t-card', () => true)).target, card);
    assert.equal((await reveal.task('t-reply', () => true)).target, reply);
    assert.equal((await reveal.task('t-gone', () => true)).target, stamped, 'a released card is not a landing');
    result = { status: 'applied', anchor: { state: 'found', history_id: 'chat:404' } };
    assert.deepEqual(await reveal.task('t-none', () => true), { state: 'unknown', left: true }, 'drawn, yet nothing of it shows');
    result = { status: 'error' };
    assert.deepEqual(await reveal.task('t-none', () => true), { state: 'unknown' });
    result = { status: 'anchor', anchor: { state: 'moved' } };
    assert.deepEqual(await reveal.task('t-none', () => true), { state: 'moved' }, 'a card drawn nowhere keeps the read, which says where the work is');
    reads = 0;
    result = { status: 'applied' };
    assert.deepEqual(await reveal.task('t-card', () => true), { target: card });
    assert.deepEqual(await reveal.task('t-reply', () => true), { target: reply });
    assert.equal(reveal.exact('task:t-reply'), null, 'an ordinary task reference still takes its canonical read');
    assert.equal(reveal.exact('task:t-none'), null, 'nothing drawn: the quote keeps its read');
    assert.equal(reads, 2, 'the history entry point reads; the work list opens its loaded card directly');
    assert.equal(await reveal.task('t-card', () => false), null, 'a navigation the reader left is dropped');
    result = { status: 'applied' };
    assert.equal(await reveal.revisit('replay:here', () => true), true);
    result = { status: 'error' };
    assert.equal(await reveal.revisit('replay:here', () => true), false);
    result = { status: 'error', error: { status: 503 } };
    assert.equal(await reveal.revisit('replay:here', () => true), false, 'a read that failed for now: try again');
    result = { status: 'error', error: { status: 409 } };
    assert.equal(await reveal.revisit('replay:here', () => true), 'gone', 'the room changed: that page is no longer there');
});

test('a visible card heading does not pin unrelated pages; a clipped row is protected if actually selected', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div'), root = env.el('div', { className: 'chat-live-card',
            dataset: { historySource: 'progress', historyOffset: '9' } });
        const head = env.el('div'), timeline = env.el('div', { dataset: { liveTimeline: '1' } });
        const hidden = env.el('div', { dataset: { historyId: 'progress:12' } });
        const line = env.el('div', { attrs: { tabindex: '-1' }, dataset: { historyId: 'progress:13' } });
        const rect = (node, top, bottom) => {
            node.getBoundingClientRect = () => ({ top, bottom });
            node.getClientRects = () => [node.getBoundingClientRect()];
        };
        env.doc.body.append(feed); feed.append(root); root.append(head, timeline); timeline.append(hidden, line);
        rect(feed, 100, 400); rect(head, 120, 150); rect(timeline, 160, 300);
        rect(hidden, 135, 155); rect(line, 200, 240);
        const records = new Map([['child', { root, summaryButtonEl: head, historyIds: new Set(['progress:9', 'progress:12', 'progress:13']) }]]);
        env.doc.getSelection = () => ({ isCollapsed: true });
        assert.deepEqual([...protectedHistoryRows(feed, records)].sort(), ['progress:13', 'progress:9']);
        env.doc.getSelection = () => ({ isCollapsed: false, rangeCount: 1,
            getRangeAt: () => ({ intersectsNode: candidate => hidden === candidate }) });
        assert.deepEqual([...protectedHistoryRows(feed, records)].sort(), ['progress:12', 'progress:13', 'progress:9']);
        root.dataset.laid = '1';
        rect(root, 500, 900);
        timeline.getBoundingClientRect = () => assert.fail('measured the contents of a sleeping card');
        assert.deepEqual([...protectedHistoryRows(feed, records)], ['progress:12'], 'a selection still holds its line');
        line.focus();
        assert.deepEqual([...protectedHistoryRows(feed, records)].sort(), ['progress:12', 'progress:13']);
        env.doc.getSelection = () => ({ isCollapsed: true });
        env.doc.body.focus();
        assert.deepEqual([...protectedHistoryRows(feed, records)], [], 'the unread card can retire');
    } finally { env.restore(); }
});

test('a task whose helper is read in its place holds its own rows while its card is on screen', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div'), root = env.el('div', { className: 'chat-live-card' }), head = env.el('div');
        env.doc.body.append(feed); feed.append(root); root.append(head);
        const boxed = (node, top, bottom) => Object.assign(node, { getBoundingClientRect: () => ({ top, bottom }), getClientRects: () => [1] });
        boxed(feed, 100, 400); boxed(root, 120, 300);
        Object.assign(head, { getBoundingClientRect: () => ({ top: 0, bottom: 0 }), getClientRects: () => [] });   // put away
        const records = new Map([['task', { root, summaryButtonEl: head, items: [], historyIds: new Set(['progress:9']) }]]);
        env.doc.getSelection = () => ({ isCollapsed: true });
        assert.deepEqual([...protectedHistoryRows(feed, records)], []);
        root.dataset.readingHelper = '1';
        assert.deepEqual([...protectedHistoryRows(feed, records)], ['progress:9']);
        // What its reader left there waits for the return: the line its Details stood at, the row its selected words are in.
        const line = env.el('div', { dataset: { historyId: 'progress:13' } }), words = env.el('b'), selected = env.el('div', { dataset: { historyId: 'progress:20' } }, words);
        const other = env.el('div', { dataset: { historyId: 'progress:21' } });
        const timeline = env.el('div', { dataset: { liveTimeline: '1' } }, line, selected, other);
        for (const node of [timeline, line, selected, other]) Object.assign(node, { getBoundingClientRect: () => ({ top: 0, bottom: 0 }), getClientRects: () => [] });
        root.append(timeline);
        records.get('task').left = { place: { child: line }, words: [words, 0, words, 4] };
        assert.deepEqual([...protectedHistoryRows(feed, records)].sort(), ['progress:13', 'progress:20', 'progress:9']);
        delete root.dataset.readingHelper;
        assert.deepEqual([...protectedHistoryRows(feed, records)], [], 'let go once they are back');
        root.dataset.readingHelper = '1';
        boxed(root, 500, 700);
        assert.deepEqual([...protectedHistoryRows(feed, records)], [], 'off the screen it can retire');
    } finally { env.restore(); }
});

test('Back to a heading prefers a page of its own, can revisit its live borrowed placement, and rejects a retired stamp', async () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        const root = env.el('div', { className: 'chat-live-card',
            dataset: { taskId: 'parent', historySource: 'progress', historyOffset: '300' } });
        const head = env.el('button', { dataset: { liveSummaryButton: '' } });
        const parent = { root, summaryButtonEl: head, historyIds: new Set(['progress:500']), items: [] };
        const helper = { historyIds: new Set(['progress:300']) };
        env.doc.body.append(feed); feed.append(root); root.append(head);
        const records = new Map([['parent', parent], ['helper', helper]]);
        const cursors = new Map([['progress:300', 'helper-page'], ['progress:500', 'parent-page'], ['chat:20', 'neighbour-page']]);
        const reads = [];
        const pager = { pageOf: id => cursors.get(id), revisit: async cursor => { reads.push(cursor); return { status: 'applied' }; } };
        const reveal = createHistoryReveal({ pager, feed, records, present: () => true, reading: { claim: () => () => true } });
        const stamp = { node: head, historyId: 'chat:20', cardChain: [{ node: root, taskId: 'parent' }], fallbacks: [{ historyId: 'chat:20' }] };
        assert.deepEqual([...protectedHistoryRows(feed, records)], ['progress:300'], 'hold the placement, not the later owned row');
        const own = reveal.departure(stamp);
        assert.equal(own.cursor, 'parent-page', 'its own row can restore the parent without the helper page');
        assert.equal(own.held(), true);
        cursors.delete('progress:500');
        assert.equal(own.held(), false);
        parent.historyIds.clear();
        const borrowed = reveal.departure(stamp);
        assert.equal(borrowed.cursor, 'helper-page', 'with no own page, the current placement is an eligible revisit');
        assert.equal(borrowed.anchor.historyId, '', 'without the card, exact Back cannot land on a row inherited by geometry');
        assert.equal(borrowed.held(), true);
        cursors.delete('progress:300');
        assert.equal(borrowed.held(), false);
        assert.equal(await reveal.revisit(borrowed.cursor, () => true), true);
        assert.deepEqual(reads, ['helper-page']);
        root.dataset.historyLater = '1';
        cursors.set('progress:300', 'helper-page');
        assert.equal(reveal.departure(stamp).cursor, null, 'a still-loaded source from before a time-only move is not the placement');
        delete root.dataset.historyLater;
        helper.historyIds.clear();
        assert.deepEqual([...protectedHistoryRows(feed, records)], [], 'an unowned retired stamp holds nothing');
        assert.equal(reveal.departure(stamp).cursor, null, 'do not replay an old placement or a neighbour');
    } finally { env.restore(); }
});

test('an exact reference cannot fall back to a task, portal, retained origin or folded repeat', async () => {
    const env = installDomDouble();
    try {
        const address = 'row:1@then#aaaaaaaaaaaa';
        const feed = env.el('div');
        env.doc.body.append(feed);
        const card = env.el('div', { className: 'chat-live-card', dataset: { taskId: 't-card' } });
        const retained = env.el('div', { dataset: { rowAddress: address, originProjected: '1' } });
        const portal = env.el('div', { dataset: { portal: '1' } }, env.el('div', { dataset: { historyId: 'chat:100' } }));
        feed.append(card, retained, portal);
        const records = new Map([['t-card', { groupId: 't-card', root: card, items: [{ historyId: 'chat:100' }] }]]);
        const hydrated = [];
        let mounted = false;
        const reveal = createHistoryReveal({ feed, records, present: () => true,
            reading: { claim: () => () => true },
            pager: { around: async () => ({ status: 'applied', anchor: { state: 'found', row_address: address, history_id: 'chat:100' } }) },
            expand(record) {
                if (mounted && record) card.append(env.el('div', { dataset: { historyId: 'chat:100' }, text: 'Exact line' }));
            }, hydrate: (record, wasOpen) => hydrated.push([record.groupId, wasOpen]) });
        assert.equal(reveal.exact(address), null);
        assert.deepEqual(await reveal.reference(address, () => true), { state: 'unavailable', left: true },
            'its page was drawn: the reader is no longer where they were');
        assert.deepEqual(hydrated, [], 'an unreachable source opens no detail read');
        mounted = true;
        const answer = await reveal.reference(address, () => true);
        assert.equal(answer.target.dataset.historyId, 'chat:100');
        assert.equal(answer.target.textContent, 'Exact line');
        assert.equal(await reveal.reference(address, () => false), null);
        assert.deepEqual(hydrated, [['t-card', false]], 'only the shown card is passed to the detail owner');
    } finally { env.restore(); }
});

test('after a reload a collapsed child card opens by its System line’s source row and lands on exactly the quoted line', () => {
    const env = installDomDouble();
    try {
        const quoted = 'row:5@then#aaaaaaaaaaaa', neighbor = 'row:5@then#bbbbbbbbbbbb';
        const feed = env.el('div');
        env.doc.body.append(feed);
        const card = env.el('div', { className: 'chat-live-card', dataset: { taskId: 'child', expanded: '0' } });
        feed.append(card);
        // The replayed line has no `historyId` (an evolving System line): its source row and reply address name it.
        const record = { groupId: 'child', root: card, items: [
            { sourceHistoryId: 'chat:200', replyAddress: neighbor }, { sourceHistoryId: 'chat:201', replyAddress: quoted }] };
        const lines = () => [neighbor, quoted].map((address, index) => env.el('div', {
            dataset: { rowAddress: address, sourceHistoryId: `chat:20${index}` }, text: `line ${index}` }));
        const opened = [];
        const reveal = createHistoryReveal({ feed, records: new Map([['child', record]]), present: () => true,
            reading: {}, pager: {}, expand(rec) { opened.push(rec); card.dataset.expanded = '1'; card.append(...lines()); } });
        const target = reveal.exact(quoted, 'chat:201');
        assert.deepEqual(opened, [record], 'the owning card was opened by the existing disclosure owner');
        assert.equal(target.dataset.rowAddress, quoted);
        assert.equal(target.textContent, 'line 1', 'the quoted line, never the one beside it');
        // An address the card does not hold stays unavailable, however its source row is named.
        assert.equal(reveal.exact('row:5@then#cccccccccccc', 'chat:201'), null, 'no node carries that exact address');
    } finally { env.restore(); }
});

test('a longer digest lands only through the host\'s read of all of it, on the row drawn under its 12 hex; a near miss nowhere', async () => {
    const env = installDomDouble();
    try {
        const drawn = 'row:7@2025-01-02T03:04:05+00:00#0123456789ab';
        const right = `${drawn}cdef`, near = `${drawn}f`;  // its first 12 hex, then the wrong 13th
        const feed = env.el('div');
        env.doc.body.append(feed);
        const row = env.el('div', { dataset: { rowAddress: drawn, historyId: 'chat:7' }, text: 'The full post' });
        feed.append(row);
        // As the host answers an exact read (gateway/history.py): it matches the whole digest (chat_chain.resolve_row),
        // echoes the address as asked and names the row it found; a digest that matches no row finds nothing.
        const reads = [];
        const reveal = createHistoryReveal({ feed, records: new Map(), present: () => true, reading: { claim: () => () => true },
            pager: { around: async (address) => {
                reads.push(address);
                return address === right ? { status: 'applied', anchor: { state: 'found', row_address: right, chat_id: 7, history_id: 'chat:7' } }
                    : { status: 'anchor', anchor: { state: 'absent', row_address: address, chat_id: 7 } };
            } } });
        assert.equal(reveal.exact(right), null, 'before the read nothing here answers to a longer digest');
        assert.equal(reveal.exact(near), null);
        assert.deepEqual(await reveal.reference(right, () => true), { target: row });
        assert.deepEqual(await reveal.reference(near, () => true), { state: 'absent', row_address: near, chat_id: 7 });
        assert.deepEqual(reads, [right, near], 'each read asks for the address exactly as written');
    } finally { env.restore(); }
});

test('a destination page prepared before switching joins the same pager without a second read', async () => {
    const h = harness(() => { throw new Error('a prepared page must not refetch'); });
    const data = around({ state: 'found', row_address: 'row:1@then#aaaaaaaaaaaa', chat_id: 1, history_id: 'chat:100' });
    assert.equal((await h.pager.around(data.anchor.row_address, () => true, data)).status, 'applied');
    assert.equal(h.calls.length, 0);
    assert.equal(h.pager.getState().away, true);
    assert.equal(h.pager.pageOf('chat:100'), 'replay:around');
});

test('an exact reference that could not be read passes the typed failure on, never a guess at its cause', async () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        env.doc.body.append(feed);
        const failure = Object.assign(new Error('HTTP 503'), { status: 503, body: { reason_code: 'history_source_unavailable' } });
        let read = { status: 'error', error: failure };
        const reveal = createHistoryReveal({ feed, records: new Map(), present: () => true, reading: { claim: () => () => true },
            pager: { around: async () => read } });
        assert.deepEqual(await reveal.reference('row:1@then#aaaaaaaaaaaa', () => true), { state: 'unknown', error: failure });
        read = { status: 'busy' };
        assert.deepEqual(await reveal.reference('row:1@then#aaaaaaaaaaaa', () => true), { state: 'unknown' });
        read = { status: 'anchor', anchor: { state: 'moved', task_id: 'work-1' } };
        assert.deepEqual(await reveal.reference('task:work-1', () => true), { state: 'moved', task_id: 'work-1' });
    } finally { env.restore(); }
});


test('an exact tucked relay remains a target for its deck owner; other hidden rows remain unavailable', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        env.doc.body.append(feed);
        const relay = env.el('div', { dataset: { rowAddress: 'row:42@a#1', deckTucked: '1' } });
        relay.getClientRects = () => [];
        feed.append(relay);
        const reveal = createHistoryReveal({ pager: {}, reading: {}, feed, records: new Map(), present: () => true });
        assert.equal(reveal.exact('row:42@a#1'), relay, 'the caller can surface this deck before jumping');
        delete relay.dataset.deckTucked;
        assert.equal(reveal.exact('row:42@a#1'), null);
        relay.dataset.deckTucked = '1';
        relay.hidden = true;
        assert.equal(reveal.exact('row:42@a#1'), null, 'an explicitly hidden row stays unavailable');
    } finally { env.restore(); }
});

test('around passes server anchor into applyPage and exact reveal never opens or focuses a different revision or adjacent card', async () => {
    const env = installDomDouble();
    try {
        const oldAddr = 'row:1@t1#aaaaaaaaaaaa', newAddr = 'row:1@t2#bbbbbbbbbbbb', neighborAddr = 'row:1@t1#cccccccccccc';
        const h = harness(() => around({ state: 'found', row_address: oldAddr, history_id: 'progress:10' }));
        const res = await h.pager.around(oldAddr, () => true);
        assert.equal(res.status, 'applied');
        assert.deepEqual(h.applied.at(-1).anchor, { state: 'found', row_address: oldAddr, history_id: 'progress:10' });

        // Collapsed card with only the later revision (even carrying a matching sourceHistoryId) must not open or match oldAddr.
        const feed = env.el('div');
        env.doc.body.append(feed);
        const targetCard = env.el('div', { className: 'chat-live-card', dataset: { taskId: 'child-1', expanded: '0' } });
        const neighborCard = env.el('div', { className: 'chat-live-card', dataset: { taskId: 'child-2', expanded: '0' } });
        feed.append(targetCard, neighborCard);
        const rec1 = { groupId: 'child-1', root: targetCard, items: [{ sourceHistoryId: 'progress:10', replyAddress: newAddr }] };
        const rec2 = { groupId: 'child-2', root: neighborCard, items: [{ sourceHistoryId: 'progress:11', replyAddress: neighborAddr }] };
        const opened = [];
        const reveal = createHistoryReveal({
            feed, records: new Map([['child-1', rec1], ['child-2', rec2]]), present: () => true,
            reading: { claim: () => () => true },
            pager: { around: async () => ({ status: 'applied', anchor: { state: 'found', row_address: oldAddr, history_id: 'progress:10' } }) },
            expand(rec) {
                opened.push(rec.groupId);
                rec.root.dataset.expanded = '1';
                for (const item of rec.items) {
                    rec.root.append(env.el('div', { dataset: { rowAddress: item.replyAddress, sourceHistoryId: item.sourceHistoryId }, text: item.headline || 'line' }));
                }
            },
        });
        assert.deepEqual(await reveal.reference(oldAddr, () => true), { state: 'unavailable', left: true });
        assert.deepEqual(opened, [], 'neither the evolved card nor an adjacent card is opened when the exact address is absent');

        // Once the anchored earlier revision is present in rec1.items beside the current revision, only rec1 opens and lands on oldAddr.
        rec1.items.unshift({ sourceHistoryId: 'progress:10', replyAddress: oldAddr, headline: 'Exact earlier update', anchoredCardRow: 'cardrow|sys-1' });
        const landed = await reveal.reference(oldAddr, () => true);
        assert.deepEqual(opened, ['child-1']);
        assert.equal(landed.target.dataset.rowAddress, oldAddr);
        assert.equal(landed.target.textContent, 'Exact earlier update');
        assert.equal(neighborCard.dataset.expanded, '0');
    } finally { env.restore(); }
});

test('a task whose card is an earlier Continue episode lands on the work\'s shown card, never on its hidden shell', async () => {
    const node = (data, extra = {}) => ({ isConnected: true, dataset: data, closest: () => null, ...extra });
    const shell = node({ taskId: 't-first', episodeOf: 't-cur' }, { hidden: true, closest: (s) => (s === '[hidden]' ? shell : null) });
    const shown = node({ taskId: 't-cur' }, { hidden: false });
    const feed = { querySelectorAll: () => [shell, shown] };
    const records = new Map([['t-first', { root: shell }], ['t-cur', { root: shown }]]);
    const reading = { stick: true, nearBottom: () => true, claim: () => () => true };
    const result = { status: 'applied', anchor: { state: 'found', history_id: 'chat:1' } };
    const pager = { around: async () => result, revisit: async () => result, pageOf: () => null };
    const make = (recs) => createHistoryReveal({ pager, reading, feed, records: recs, present: () => true });
    assert.equal((await make(records).task('t-first', () => true)).target, shown, 'the work\'s one card stands for its first attempt');
    assert.equal((await make(records).task('t-cur', () => true)).target, shown);
    // The shown card is not drawn: the shell is no landing, and the read says it shows nothing of it.
    const alone = new Map([['t-first', { root: shell }]]);
    assert.deepEqual(await make(alone).task('t-first', () => true), { state: 'unknown', left: true });
});

// The read's own fallback — the exact row it named — never lands inside that hidden shell either: the work's one
// shown card stands for a hidden anchor, and without it there is no landing at all.
test('a task landing whose named row stands in an earlier episode\'s hidden shell goes to the shown card, never the hidden anchor', async () => {
    const shown = { isConnected: true, hidden: false, dataset: {}, closest: () => null };
    const shell = { dataset: { episodeOf: 't-cur' }, closest: (sel) => (sel.includes('episode') ? shell : null) };
    const lateRow = { dataset: { historyId: 'r-late' }, closest: (sel) => (sel.includes('episode') ? shell : null) };
    const bySelector = { '[data-task-id]': [], '[data-history-id], [data-source-history-id]': [lateRow] };
    const feed = { querySelectorAll: (sel) => bySelector[sel] || [] };
    const reading = { stick: true, nearBottom: () => true, claim: () => () => true };
    const result = { status: 'applied', anchor: { state: 'found', history_id: 'r-late' } };
    const pager = { around: async () => result, revisit: async () => result, pageOf: () => null };
    const make = (recs) => createHistoryReveal({ pager, reading, feed, records: recs, present: () => true });
    // The registry holds no card of the episode asked for; the row its read named lives in the hidden shell.
    assert.equal((await make(new Map([['t-cur', { root: shown }]])).task('t-2', () => true)).target, shown,
        'the work\'s shown card stands for the hidden anchor');
    assert.deepEqual(await make(new Map()).task('t-2', () => true), { state: 'unknown', left: true },
        'no shown card to stand for it: no landing at all');
});

// A Main portal is the card quoted there, but never stands in for an exact row.
test('mounted task quotes focus the shown card without a read, including a portal; nested rows stay exact', async () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        env.doc.body.append(feed);
        const shown = env.el('div', { className: 'chat-live-card', dataset: { taskId: 't-cur', rowAddress: 'task:t-cur' }, text: 'The one card' });
        const shell = env.el('div', { dataset: { taskId: 't-first', rowAddress: 'task:t-first', episodeOf: 't-cur' } });
        shell.hidden = true;
        const portal = env.el('div', { className: 'chat-live-card', dataset: { taskId: 't-main', rowAddress: 'task:t-main', portal: '1' } });
        const gone = env.el('div', { className: 'chat-live-card', dataset: { taskId: 't-gone', episodeOf: 't-away' } });
        gone.hidden = true;
        feed.append(shown, shell, portal, gone);
        const records = new Map([['t-cur', { root: shown }], ['t-first', { root: shell }], ['t-main', { root: portal }], ['t-gone', { root: gone }]]);
        const reads = [];
        const reveal = createHistoryReveal({ feed, records, present: () => true, reading: { claim: () => () => true },
            pager: { around: async (address) => { reads.push(address); return { status: 'error', error: new Error('offline') }; } } });
        assert.equal(reveal.exact('task:t-first'), shown, 'the quote opens the card drawn in the shell\'s place');
        assert.equal(reveal.exact('task:t-cur'), shown, 'a current local card owns its stamped address');
        assert.equal(reveal.exact('task:t-main'), portal, 'a work-card quote in Main returns to its portal');
        assert.equal(reveal.exact('task:t-gone'), null, 'a shell whose successor is not drawn lands nowhere');
        assert.deepEqual(await reveal.task('t-gone', () => true), { state: 'unknown' });
        assert.deepEqual(reads, ['task:t-gone']);
        assert.equal(await reveal.task('t-first', () => false), null, 'a navigation the reader left is dropped');

        const address = 'row:9@then#aaaaaaaaaaaa';
        const group = env.el('div', { className: 'chat-live-card', dataset: { taskId: 'team', expanded: '0' } });
        const child = env.el('div', { className: 'chat-live-card', dataset: { taskId: 'helper', expanded: '0' } });
        group.append(child);
        feed.append(group);
        records.set('team', { groupId: 'team', root: group, items: [] });
        records.set('helper', { groupId: 'helper', root: child, isSubagent: true, parentGroupId: 'team', items: [{ replyAddress: address, sourceHistoryId: 'chat:9' }] });
        const opened = [];
        const lines = createHistoryReveal({ feed, records, present: () => true, reading: {},
            pager: { around: async () => ({ status: 'applied', anchor: { state: 'found', row_address: address, history_id: 'chat:9' } }) },
            expand(record) { opened.push(record.groupId); record.root.dataset.expanded = '1';
                if (record.groupId === 'helper') child.append(env.el('div', { dataset: { rowAddress: address }, text: 'The quoted line' })); } });
        assert.equal(lines.exact('task:helper'), child, 'a child reference opens the group and reaches that child');
        assert.deepEqual(opened.splice(0), ['team']);
        assert.equal(lines.exact(address, 'chat:9').textContent, 'The quoted line', 'the line itself, never the child or group card holding it');
        assert.deepEqual(opened.sort(), ['helper', 'team'], 'both collapsed owners open, outside in');
    } finally { env.restore(); }
});

test('a quote landing in a map member opens that member and an earlier episode\'s successor, never a card holding it only through the map', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        env.doc.body.append(feed);
        const card = (taskId, member = false) => env.el('div', { className: `chat-live-card${member ? ' subagent' : ''}`, dataset: { taskId, expanded: '0' } });
        const quoted = 'row:7@then#aaaaaaaaaaaa', older = 'row:7@then#bbbbbbbbbbbb';
        // A root's map holds A, whose own container holds B (task_map.js: a member's container has no map); B's line is quoted.
        const team = (rootId, address) => {
            const a = card(`${rootId}-a`, true), b = card(`${rootId}-b`, true);
            const line = env.el('div', { className: 'chat-live-line', dataset: { rowAddress: address }, text: 'B reported' });
            b.append(env.el('div', { className: 'chat-live-timeline' }, line));
            a.append(env.el('div', { className: 'chat-subagents', dataset: { subagentsFor: a.dataset.taskId } }, b));
            return { a, b, line, box: env.el('div', { className: 'chat-subagents', dataset: { map: '1', subagentsFor: rootId } }, a) };
        };
        const root = card('r'), now = team('r', quoted);
        root.append(now.box);
        // A collapsed member draws its lines once opened: until then its record alone names the quoted row.
        const later = 'row:7@then#cccccccccccc', cold = team('c', later), coldRoot = card('c');
        cold.line.remove();
        coldRoot.append(cold.box);
        // An earlier Continue episode's map rides in its successor's card, inside that episode's disclosure (task_episodes.js).
        const successor = card('s'), then = team('p', older);
        const episode = env.el('details', { className: 'chat-episode-history', dataset: { episodeTask: 'p' } }, then.box);
        successor.append(env.el('div', { className: 'chat-live-episode-history' }, episode));
        feed.append(root, successor, coldRoot);
        const records = new Map([[root, 'r'], [now.a, 'r'], [now.b, 'r-a'], [successor, ''], [then.a, 'p'], [then.b, 'p-a'],
            [coldRoot, ''], [cold.a, 'c'], [cold.b, 'c-a']]
            .map(([el, parent]) => [el.dataset.taskId, { groupId: el.dataset.taskId, root: el, parentGroupId: parent }]));
        records.get('c-b').items = [{ replyAddress: later }];
        const opened = [], hydrated = [];
        const reveal = createHistoryReveal({ feed, records, present: () => true, reading: {}, pager: {},
            expand(record) { opened.push(record.groupId); if (record.root === cold.b) cold.b.firstElementChild.append(cold.line); },
            hydrate: (record) => hydrated.push(record.groupId) });
        assert.equal(reveal.exact(quoted), now.line);
        assert.deepEqual([opened.splice(0), hydrated.splice(0)], [['r-b'], ['r-b']], 'the member, never A or the map\'s root');
        assert.equal(reveal.exact(older), then.line);
        assert.deepEqual([opened.splice(0), hydrated.splice(0), episode.open], [['p-b', 's'], ['p-b', 's'], true],
            'the member and its successor');
        assert.equal(reveal.exact(later), cold.line);
        assert.deepEqual([opened, hydrated], [['c-b'], ['c-b']], 'a line drawn by its opening: still the member alone');
    } finally { env.restore(); }
});

test('a landing among the words of a task whose helper is read asks its map for them before it asks whether they show', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div'), address = 'row:7@then#dddddddddddd', helpers = 'row:7@then#eeeeeeeeeeee';
        env.doc.body.append(feed);
        const line = env.el('div', { className: 'chat-live-line', dataset: { rowAddress: address } });
        const inner = env.el('div', { className: 'chat-live-line', dataset: { rowAddress: helpers } });
        const kid = env.el('div', { className: 'chat-live-card subagent', dataset: { taskId: 'k', expanded: '1' } }, inner);
        const root = env.el('div', { className: 'chat-live-card', dataset: { taskId: 't', expanded: '1', readingHelper: '1' } },
            env.el('div', { className: 'chat-live-timeline' }, line),
            env.el('div', { className: 'chat-subagents', dataset: { map: '1', subagentsFor: 't' } }, kid));
        feed.append(root);
        line.getClientRects = () => (root.dataset.readingHelper ? [] : [1]);
        const records = new Map([['t', { groupId: 't', root }], ['k', { groupId: 'k', root: kid, parentGroupId: 't', isSubagent: true }]]);
        const asked = [];
        const reveal = createHistoryReveal({ feed, records, present: () => true, reading: {}, pager: {}, expand() {}, hydrate() {},
            surface(node) { asked.push(node); if (node === line) delete root.dataset.readingHelper; return node; } });
        assert.equal(reveal.exact(helpers), inner);
        assert.deepEqual([asked.splice(0), root.dataset.readingHelper], [[inner], '1'], 'the helper read stays');
        assert.equal(reveal.exact(address), line);
        assert.equal(asked[0], line);
    } finally { env.restore(); }
});

test('Back to reading a line of a task whose helper is read brings the task\'s words back first', async () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div'), line = env.el('div', { className: 'chat-live-line', dataset: { liveLineKey: 'l1' } });
        const timeline = env.el('div', { className: 'chat-live-timeline', dataset: { liveTimeline: '1' } }, line);
        const kid = env.el('div', { className: 'chat-live-card subagent', dataset: { taskId: 'k' } });
        const root = env.el('div', { className: 'chat-live-card', dataset: { taskId: 't', expanded: '1', readingHelper: '1' } },
            timeline, env.el('div', { className: 'chat-subagents', dataset: { map: '1', subagentsFor: 't' } }, kid));
        env.doc.body.append(feed); feed.append(root);
        const record = { groupId: 't', root, timelineEl: timeline, items: [{ lineKey: 'l1' }] }, asked = [];
        const reveal = createHistoryReveal({ feed, records: new Map([['t', record]]), present: () => true, reading: {}, pager: {}, expand() {}, hydrate() {},
            surface(node) { asked.push(node); delete root.dataset.readingHelper; return node; } });
        const place = { anchor: { lineKey: 'l1', cardChain: [{ taskId: 't' }] } };
        assert.equal(await reveal.prepareReturn(place, () => true), true);
        assert.deepEqual([asked, root.dataset.readingHelper], [[timeline], undefined]);
        root.dataset.readingHelper = '1';
        assert.equal(await reveal.prepareReturn({ anchor: { cardChain: [{ taskId: 't' }] } }, () => true), true);
        assert.equal(asked.length, 1, 'a place on the card itself leaves its helper read');
    } finally { env.restore(); }
});

// Continue (task_episodes.js) and a team's map at once: the earlier attempt's quote lands on the work's shown card, its
// helper's on that helper's own card, read under the earlier map inside the successor's Details. A look (app.js asks it
// before it shows the room) says so first and opens, reads or picks nothing.
test('an earlier attempt and its helper land without a read: the look moves nothing, the reveal opens the successor alone', () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        env.doc.body.append(feed);
        const card = (taskId, member = false) => env.el('div', { className: `chat-live-card${member ? ' subagent' : ''}`, dataset: { taskId, expanded: '0' } });
        const drawn = 'row:7@then#bbbbbbbbbbbb', undrawn = 'row:7@then#cccccccccccc';
        const lead = card('p-a', true), helper = card('p-b', true);
        helper.append(env.el('div', { dataset: { rowAddress: drawn }, text: 'B reported' }));
        lead.append(env.el('div', { className: 'chat-subagents', dataset: { subagentsFor: 'p-a' } }, helper));
        const box = env.el('div', { className: 'chat-subagents', dataset: { map: '1', subagentsFor: 'p' } }, lead);
        const episode = env.el('details', { className: 'chat-episode-history', dataset: { episodeTask: 'p' } }, box);
        const history = env.el('div', { className: 'chat-live-episode-history' }, episode);
        const shell = card('p'), successor = card('s');
        Object.assign(shell.dataset, { rowAddress: 'task:p', episodeOf: 's' });
        shell.hidden = true;
        successor.append(history);
        feed.append(shell, successor);
        const records = new Map([[shell, ''], [successor, ''], [lead, 'p'], [helper, 'p-a']].map(([el, parent]) => [el.dataset.taskId,
            { groupId: el.dataset.taskId, root: el, parentGroupId: parent, isSubagent: el.classList.contains('subagent') }]));
        records.get('p-b').items = [{ replyAddress: undrawn }];
        const moved = [];
        const reveal = createHistoryReveal({ feed, records, present: () => true, reading: {}, pager: {},
            expand: (record) => moved.push(`open ${record.groupId}`), hydrate: (record) => moved.push(`read ${record.groupId}`),
            surface: (node) => { moved.push(`pick ${node.dataset.taskId}`); return node; } });
        assert.deepEqual(['task:p', 'task:p-b', drawn, undrawn].map((address) => reveal.draws(address)), [true, true, true, false],
            'the shell stands for its successor and the helper is drawn in it; a line drawn only by an opening asks a read');
        assert.deepEqual([moved, episode.open === true], [[], false], 'a look opens, reads and picks nothing');
        assert.equal(reveal.exact('task:p'), successor, 'the earlier attempt lands on the work\'s shown card');
        assert.deepEqual(moved.splice(0), ['pick s']);
        assert.equal(reveal.exact('task:p-b'), helper, 'its helper lands on its own card');
        assert.deepEqual([moved.splice(0), episode.open], [['open s', 'read s', 'pick p-b'], true],
            'the successor opens to show the episode; the lead holding the helper only through the map stays as it was');
        history.hidden = true;  // its earlier episodes' pages left (task_episodes.js)
        assert.deepEqual([reveal.draws('task:p-b'), reveal.exact('task:p-b'), reveal.draws('task:p')], [false, null, true]);
    } finally { env.restore(); }
});

// Main keeps no card of silent work (task_origin.js createQuietCards), only its record: whoever comes to the card, to a
// line or a helper in it, to its earlier attempt or back to where he read it, or had it below the line he read, finds it
// standing; a look asks for nothing.
test('a card out of the feed stands again for every landing in it, asked of the outermost one, and for no look', async () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        env.doc.body.append(feed);
        const line = 'row:7@then#bbbbbbbbbbbb';
        const helper = env.el('div', { className: 'chat-live-card subagent', dataset: { taskId: 'h' } });
        const wake = env.el('div', { className: 'chat-live-card', dataset: { taskId: 'w', rowAddress: 'task:w' } }, helper);
        const before = env.el('div', { className: 'chat-live-card', dataset: { taskId: 'e', rowAddress: 'task:e', episodeOf: 'w' } });
        before.hidden = true;
        const records = new Map([[wake, ''], [helper, 'w'], [before, '']].map(([root, parentGroupId]) => [root.dataset.taskId,
            { groupId: root.dataset.taskId, root, parentGroupId, isSubagent: root === helper, items: [], replyable: true }]));
        records.get('h').items = [{ replyAddress: line }];
        const asked = [];
        const reveal = createHistoryReveal({ feed, records, present: () => true, reading: { claim: () => () => true },
            pager: { around: async () => ({ status: 'applied', anchor: {} }) },
            expand: (record) => { if (record.groupId === 'h') helper.dataset.rowAddress = line; },
            show: (record) => { asked.push(record.groupId); feed.append(record.root); } });
        const lands = async (landing, target) => {
            wake.remove();
            assert.equal(await landing(), target);
            assert.deepEqual(asked.splice(0).filter((id) => id !== 'w'), [], 'the outermost card alone');
            assert.equal(wake.isConnected, true);
        };
        assert.deepEqual(['task:w', 'task:h', 'task:e'].map((address) => reveal.draws(address)), [true, true, true], 'its landings need no read');
        assert.deepEqual([asked, wake.isConnected], [[], false]);
        // One that left because nothing of its work is left to show keeps its address, and no landing finds it.
        records.get('w').replyable = false;
        assert.equal(reveal.draws('task:w'), false);
        records.get('w').replyable = true;
        await lands(() => reveal.exact('task:w'), wake);
        await lands(() => reveal.exact('task:h'), helper);
        await lands(() => reveal.exact('task:e'), wake);
        await lands(() => reveal.exact(line), helper);
        await lands(async () => (await reveal.task('w', () => true)).target, wake);
        await lands(() => reveal.prepareReturn({ anchor: { cardChain: [{ taskId: 'w' }] } }, () => true), true);
        const below = (className) => ({ anchor: { cardChain: [], fallbacks: [{ node: env.el('div', { className, dataset: { taskId: 'w' } }) }] } });
        await lands(() => reveal.prepareReturn(below('chat-live-card'), () => true), true);  // by its work: a page read again draws a new node
        // A message of that work he had below his line (its letter to another Ouroboros) stands by itself and brings no card.
        wake.remove();
        await reveal.prepareReturn(below('chat-bubble peer-letter-card'), () => true);
        assert.deepEqual([asked, wake.isConnected], [[], false]);
    } finally { env.restore(); }
});

// The same work once its current attempt moved to a Project: Main draws it as a portal (work_portal.js), the earlier
// attempt folded into it, and that attempt's team and lines live in the room. Only the portal's quote and the earlier
// attempt's own land on the portal; for anything it holds the read decides, before anything opens, reads or is picked,
// and a landing after that read never opens the portal either. A copy projected from another room is no landing.
test('a portal\'s earlier attempt and the portal land on it; what it holds asks a read before anything opens', async () => {
    const env = installDomDouble();
    try {
        const feed = env.el('div');
        env.doc.body.append(feed);
        const card = (taskId, member = false) => env.el('div', { className: `chat-live-card${member ? ' subagent' : ''}`, dataset: { taskId, expanded: '0' } });
        const drawn = 'row:7@then#bbbbbbbbbbbb', undrawn = 'row:7@then#cccccccccccc', own = 'row:7@then#dddddddddddd';
        const lead = card('p-a', true), helper = card('p-b', true);
        helper.append(env.el('div', { dataset: { rowAddress: drawn, historyId: 'chat:70' }, text: 'B reported' }));
        lead.append(env.el('div', { className: 'chat-subagents', dataset: { subagentsFor: 'p-a' } }, helper));
        const box = env.el('div', { className: 'chat-subagents', dataset: { map: '1', subagentsFor: 'p' } }, lead);
        const episode = env.el('details', { className: 'chat-episode-history', dataset: { episodeTask: 'p' } }, box);
        const shell = card('p'), portal = card('s');
        Object.assign(shell.dataset, { rowAddress: 'task:p', episodeOf: 's' });
        Object.assign(portal.dataset, { rowAddress: 'task:s', portal: '1' });
        shell.hidden = true;
        portal.append(env.el('div', { className: 'chat-live-episode-history' }, episode));
        const copy = env.el('div', { className: 'chat-bubble', dataset: { taskId: 'q', originProjected: '1' }, text: 'The request, kept' });
        feed.append(shell, portal, copy);
        const records = new Map([[shell, ''], [portal, ''], [lead, 'p'], [helper, 'p-a']].map(([el, parent]) => [el.dataset.taskId,
            { groupId: el.dataset.taskId, root: el, parentGroupId: parent, isSubagent: el.classList.contains('subagent') }]));
        records.get('p').episodeDisclosure = episode;
        records.get('p').items = [{ replyAddress: own }];        // the earlier attempt's line, drawn once its card opens
        records.get('p-b').items = [{ replyAddress: undrawn }];  // the helper's, likewise
        const moved = [], reads = [];
        let answer = { status: 'anchor', anchor: { state: 'moved', chat_id: 7 } };
        const reveal = createHistoryReveal({ feed, records, present: () => true, reading: { claim: () => () => true },
            pager: { around: async (address) => { reads.push(address); return answer; } },
            expand: (record) => moved.push(`open ${record.groupId}`), hydrate: (record) => moved.push(`read ${record.groupId}`),
            surface: (node) => { moved.push(`pick ${node.dataset.taskId}`); return node; } });
        const held = ['task:p-a', 'task:p-b', drawn, undrawn, own];
        const untouched = () => [moved.splice(0), episode.open === true, portal.dataset.expanded];
        assert.deepEqual(['task:s', 'task:p', ...held].map((address) => reveal.draws(address)), [true, true, false, false, false, false, false]);
        assert.deepEqual(held.map((address) => reveal.exact(address)), [null, null, null, null, null],
            'what the portal holds lands nowhere here without a read');
        assert.deepEqual(untouched(), [[], false, '0'], 'and nothing opened, read or picked before that read');
        // The read says where: another room (the press goes there), or a page drawn here, where nothing of it shows.
        assert.deepEqual(await reveal.reference('task:p-b', () => true), { state: 'moved', chat_id: 7 });
        answer = { status: 'applied', anchor: { state: 'found', task_id: 'p-b', history_id: 'chat:70' } };
        assert.deepEqual(await reveal.reference('task:p-b', () => true), { state: 'unavailable', left: true });
        assert.deepEqual(await reveal.task('p-b', () => true), { state: 'unknown', left: true });
        answer = { status: 'applied', anchor: { state: 'found', row_address: drawn, history_id: 'chat:70' } };
        assert.deepEqual(await reveal.reference(drawn, () => true), { state: 'unavailable', left: true });
        answer = { status: 'applied', anchor: { state: 'found', task_id: 'q', history_id: 'chat:404' } };
        assert.deepEqual(await reveal.task('q', () => true), { state: 'unknown', left: true }, 'a projected copy is no landing');
        assert.deepEqual(untouched(), [[], false, '0']);
        assert.deepEqual(reads, ['task:p-b', 'task:p-b', 'task:p-b', drawn, 'task:q']);
        // The portal's quote and the earlier attempt's land on the portal, with a read or without; its history stays shut.
        assert.equal(reveal.exact('task:s'), portal);
        assert.equal(reveal.exact('task:p'), portal);
        answer = { status: 'applied', anchor: { state: 'found', task_id: 'p', history_id: 'chat:60' } };
        assert.deepEqual(await reveal.task('p', () => true), { target: portal });
        assert.deepEqual(untouched(), [['pick s', 'pick s', 'pick s'], false, '0']);
    } finally { env.restore(); }
});
