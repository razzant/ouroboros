import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatHistoryPager } from '../modules/chat_history.js';
import { createHistoryReveal } from '../modules/chat_history_reveal.js';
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
    const records = new Map([['t-card', { root: card }], ['t-gone', { root: { isConnected: false } }]]);
    let result = { status: 'applied', anchor: { state: 'found', history_id: 'chat:7' } };
    let atNewest = true;
    const reading = { stick: true, nearBottom: () => atNewest, claim: () => () => true };
    const pages = { 'chat:1': 'replay:here', 'progress:100': 'replay:card' };
    const pager = { around: async () => result, revisit: async () => result, pageOf: (id) => pages[id] ?? null };
    const reveal = createHistoryReveal({ pager, reading, feed, records, present: () => true });
    assert.deepEqual(reveal.departure({ historyId: 'chat:1' }), { anchor: { historyId: 'chat:1' }, cursor: 'replay:here', present: true });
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
    assert.equal((await reveal.task('t-card', () => true)).target, card);
    assert.equal((await reveal.task('t-reply', () => true)).target, reply);
    assert.equal((await reveal.task('t-gone', () => true)).target, stamped, 'a released card is not a landing');
    result = { status: 'applied', anchor: { state: 'found', history_id: 'chat:404' } };
    assert.deepEqual(await reveal.task('t-none', () => true), { state: 'unknown', left: true }, 'drawn, yet nothing of it shows');
    result = { status: 'error' };
    assert.deepEqual(await reveal.task('t-none', () => true), { state: 'unknown' });
    result = { status: 'anchor', anchor: { state: 'moved' } };
    assert.deepEqual(await reveal.task('t-card', () => true), { state: 'moved' });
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
