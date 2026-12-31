import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatHistoryPager } from '../modules/chat_history.js';

function page(index, { last = 4, messages, chain = 'A' } = {}) {
    return {
        messages: messages || [{ history_id: `chat:${index}`, text: `Page ${chain}-${index}` }],
        page_cursor: `replay:${chain}:${index}`,
        next_cursor: index < last ? `before:${chain}:${index + 1}` : null,
        has_more: index < last,
        window: { complete: false },
    };
}

function harness({ fetch, maxPages = 3, rebaseOlderEdge, yieldBetweenPages } = {}) {
    const calls = [], applied = [], released = [], retirements = [], states = [], protectedIds = new Set();
    let live = true;
    const pager = createChatHistoryPager({
        fetchPage: (cursor, options) => {
            calls.push({ cursor, ...options });
            return fetch ? fetch(cursor, options)
                : page(Number(cursor.split(':').at(-1)), { chain: cursor.split(':')[1] });
        },
        applyPage: (messages, descriptor) => {
            applied.push({ messages, ...descriptor });
            return { conversation: messages.some(row => !row.is_progress), work: messages.some(row => row.is_progress) };
        },
        releasePages: descriptors => { retirements.push(descriptors); released.push(...descriptors); },
        isPageProtected: descriptor => protectedIds.has(descriptor.id),
        isAlive: () => live,
        onState: state => states.push(state),
        maxPages,
        rebaseOlderEdge,
        yieldBetweenPages,
    });
    return { pager, calls, applied, released, retirements, states, protectedIds, setAlive: value => { live = value; } };
}

for (const jump of ['around', 'revisit']) test(`partial latest rechains a ${jump} to present-based older paging`, async () => {
    const partial = { ...page(0, { chain: 'present' }),
        window: { latest_message: null, truncated_by: ['chat_projection_failed'] } };
    const h = harness({ fetch: (cursor, options) => options.around || cursor === 'jump'
        ? page(3, { chain: 'jump' }) : cursor ? page(1, { chain: 'present' }) : partial });
    h.pager.acceptRecent(page(0));
    await (jump === 'around' ? h.pager.around('task:old', () => true) : h.pager.revisit('jump', () => true));
    assert.equal(h.pager.getState().away, true);
    assert.equal((await h.pager.newer()).status, 'unavailable', 'a jumped chain cannot walk newer');
    await h.pager.latest(() => true);
    assert.equal(h.pager.getState().away, false);
    assert.equal(h.pager.getState().firstPage.requestCursor, partial.page_cursor);
    assert.equal(h.pager.getState().error, null, 'the partial response remains a useful page');
    await h.pager.older();
    assert.equal(h.calls.at(-1).cursor, 'before:present:1');
});

test('first recent read owns the frozen chain; a later live refresh does not replace it', () => {
    const h = harness();
    const recent = page(0);
    assert.equal(h.pager.acceptRecent(recent).status, 'applied');
    assert.equal(h.applied.length, 1);
    assert.equal(h.applied[0].direction, 'recent');
    assert.equal(h.applied[0].messages, recent.messages);
    assert.equal(h.pager.acceptRecent(page(0, { chain: 'new-live' })).status, 'ignored');
    const state = h.pager.getState();
    assert.equal(h.applied.length, 1);
    assert.equal(state.firstPage.requestCursor, recent.page_cursor);
    assert.equal(state.firstPage.nextCursor, recent.next_cursor);
    assert.equal(state.canOlder, true);
    assert.equal(state.canNewer, false);
    assert.equal(state.cachedPages.length, 1);
    assert.doesNotMatch(JSON.stringify(state), /Page A-0/, 'state/descriptors do not retain message bodies');
});

test('a successful sparse page advances its cursor even with no visible messages', async () => {
    const h = harness({ fetch: cursor => cursor === 'before:A:1'
        ? page(1, { messages: [] }) : page(2, { last: 2 }) });
    h.pager.acceptRecent(page(0));
    assert.equal((await h.pager.older()).status, 'applied');
    assert.deepEqual(h.applied.at(-1).messages, []);
    assert.equal(h.pager.getState().olderExhausted, false);
    await h.pager.older();
    assert.deepEqual(h.calls.map(call => call.cursor), ['before:A:1', 'before:A:2']);
    assert.equal(h.pager.getState().olderExhausted, true);
    assert.equal((await h.pager.older()).status, 'unavailable');
    assert.equal(h.calls.length, 2);
});

test('empty pages are walked over, never becoming a reading position or a newer gap', async () => {
    const h = harness({ fetch: cursor => {
        const index = Number(cursor.split(':').at(-1));
        return index < 4 ? page(index, { messages: [] }) : page(4);
    } });
    h.pager.acceptRecent(page(0));
    for (let n = 0; n < 3; n += 1) {
        await h.pager.older();
        const step = h.pager.getState();
        assert.equal(step.canNewer, false, 'an empty page above the window is not a gap');
        assert.equal(step.olderExhausted, false);
    }
    assert.deepEqual(h.pager.getState().cachedPages.map(item => item.index), [0],
        'an empty page leaves the cache at once: its descriptor alone holds the window');
    assert.deepEqual(h.released.map(item => item.index), [1, 2, 3]);
    await h.pager.older();
    const state = h.pager.getState();
    assert.deepEqual(state.cachedPages.map(item => [item.index, item.rows]), [[0, 1], [4, 1]]);
    assert.equal(state.pageCount, 5, 'walked-over empty pages keep their descriptors');
    assert.equal(state.canNewer, false);
    assert.equal(state.olderExhausted, true);
    const spent = h.calls.length;
    assert.equal((await h.pager.newer()).status, 'unavailable');
    assert.equal(h.calls.length, spent, 'walking back across empty pages costs no request');
});

test('edge walks past empty pages to the first rows, and reads the present first only when rebase asks', async () => {
    const reads = cursor => {
        if (!cursor) return page(0, { chain: 'P' });
        const [, chain, at] = cursor.split(':'), index = Number(at);
        return page(index, { chain, messages: index < 3 ? [] : undefined });
    };
    let asked = null;
    const walk = harness({ fetch: reads, rebaseOlderEdge: state => { asked = state; return false; } });
    walk.pager.acceptRecent(page(0));
    const walked = await walk.pager.edge('older', { tags: { reason: 'navigate' } });
    assert.equal(walked.status, 'applied');
    assert.equal(walked.messageCount, 1, 'the walk stops at the first page with rows');
    assert.deepEqual(walk.calls.map(call => call.cursor), ['before:A:1', 'before:A:2', 'before:A:3'],
        'one walk crosses every empty page; no present read without a rebase');
    assert.equal(asked.canOlder, true, 'rebase weighs the state the walk began from');

    const rebased = harness({ fetch: reads, rebaseOlderEdge: () => true });
    rebased.pager.acceptRecent(page(0));
    await rebased.pager.edge('older', { tags: { reason: 'read_receipt' } });
    assert.equal(rebased.calls[0].cursor, null, 'the present is read first');
    assert.deepEqual(rebased.calls[0].tags, { reason: 'read_receipt', mode: 'newest', decision: 'horizon_gap' });
    assert.deepEqual(rebased.calls.slice(1).map(call => call.cursor), ['before:P:1', 'before:P:2', 'before:P:3'],
        'then the walk goes on below the new present');
});

test('a re-read page keeps its frozen boundaries while its row count is refreshed', async () => {
    let zero = false;
    const h = harness({ fetch: cursor => cursor === 'replay:A:0'
        ? page(0, { messages: zero ? [] : undefined })
        : page(Number(cursor.split(':').at(-1))) });
    h.pager.acceptRecent(page(0));
    for (let n = 0; n < 3; n += 1) await h.pager.older();
    assert.equal(h.pager.getState().canNewer, true, 'a released NON-empty page is still a real gap');
    zero = true;
    await h.pager.newer();
    // The refreshed descriptor lives in the page list; its now-empty cache entry
    // is released at once, like any other empty page.
    assert.deepEqual({ ...h.pager.getState().firstPage },
        { id: 'history-page-1-0', chain: 1, index: 0, requestCursor: 'replay:A:0',
            nextCursor: 'before:A:1', hasMore: true, rows: 0, loaded: true, coverage: null });
    assert.equal(h.pager.getState().cachedPages.some(item => item.index === 0), false);
    assert.equal(h.pager.getState().pageCount, 4, 'a refreshed row count mints no extra descriptor');
    assert.equal(h.pager.getState().canNewer, false);
});

test('evicted newer and older pages replay their exact handles, including page zero', async () => {
    const h = harness();
    h.pager.acceptRecent(page(0));
    for (let n = 0; n < 3; n += 1) await h.pager.older();
    let state = h.pager.getState();
    assert.equal(state.cachedPages.length, 3);
    assert.deepEqual(state.cachedPages.map(item => item.index), [1, 2, 3]);
    assert.equal(state.canNewer, true);
    assert.equal(h.released[0].index, 0);
    await h.pager.newer();
    assert.equal(h.calls.at(-1).cursor, 'replay:A:0');
    state = h.pager.getState();
    assert.deepEqual(state.cachedPages.map(item => item.index).sort(), [0, 1, 2]);
    assert.equal(state.canNewer, false);
    await h.pager.older();
    assert.equal(h.calls.at(-1).cursor, 'replay:A:3');
    assert.equal(h.pager.getState().pageCount, 4, 'rereading does not mint another descriptor');
});

test('a protected page stays mounted without blocking navigation across evicted gaps', async () => {
    const h = harness();
    const initial = h.pager.acceptRecent(page(0));
    h.protectedIds.add(initial.page.id);
    for (let n = 0; n < 3; n += 1) await h.pager.older();
    assert.deepEqual(h.pager.getState().cachedPages.map(item => item.index), [0, 2, 3]);
    assert.equal(h.pager.getState().firstPage.index, 2);
    await h.pager.newer();
    assert.equal(h.calls.at(-1).cursor, 'replay:A:1');
    assert.ok(!h.released.some(item => item.id === initial.page.id));
    assert.deepEqual(h.pager.getState().cachedPages.map(item => item.index).sort(), [0, 1, 2]);
});

test('selection spanning pages may exceed the cache until explicit unpin and trim', async () => {
    const h = harness();
    h.protectedIds.add(h.pager.acceptRecent(page(0)).page.id);
    for (let n = 0; n < 4; n += 1) {
        const next = h.pager.getState().pageCount;
        h.protectedIds.add(`history-page-1-${next}`);
        await h.pager.older();
    }
    assert.equal(h.pager.getState().cachedPages.length, 5);
    assert.equal(h.released.length, 0);
    h.protectedIds.clear();
    assert.equal(h.pager.trim().length, 2);
    assert.deepEqual(h.pager.getState().cachedPages.map(item => item.index), [2, 3, 4]);
});

test('a failed read keeps content and its exact cursor for explicit retry', async () => {
    const error = Object.assign(new Error('The Project binding changed'), {
        status: 409, payload: { reason_code: 'history_view_changed' },
    });
    let fail = true;
    const h = harness({ fetch: () => { if (fail) throw error; return page(1); } });
    h.pager.acceptRecent(page(0));
    const result = await h.pager.older();
    assert.equal(result.error, error);
    assert.equal(result.status, 'error');
    assert.equal(h.pager.getState().error, error);
    assert.equal(h.pager.getState().retryDirection, 'older');
    assert.equal(h.pager.getState().retryCursor, 'before:A:1');
    assert.equal(h.pager.getState().loading, '');
    assert.equal(h.applied.length, 1);
    assert.equal(h.released.length, 0);
    h.pager.acceptRecent(page(0, { chain: 'different-live-snapshot' }));
    fail = false;
    assert.equal((await h.pager.retry()).status, 'applied');
    assert.deepEqual(h.calls.map(call => call.cursor), ['before:A:1', 'before:A:1']);
    assert.equal(h.pager.getState().error, null);
});

// A room's changed view refuses an older read's cursor (409 history_view_changed); the read around the oldest row shown
// (`edgeRows`) goes on in the new view.
function changedViewPager(fetchAround) {
    const reads = [], ROW = 'row:1@2026-12-01T00:00:00Z#0123456789ab';
    const refused = { status: 409, body: { reason_code: 'history_view_changed' } };
    const pager = createChatHistoryPager({
        fetchPage: (cursor, options) => {
            reads.push(options.around || cursor);
            if (!options.around) throw refused;
            return fetchAround();
        },
        applyPage(_rows, descriptor) { return { above: descriptor.anchor?.state === 'found' }; },
        releasePage() {}, edgeRows: () => [ROW],
    });
    pager.acceptRecent(page(0));
    const anchored = { ...page(2, { chain: 'B', messages: [{ history_id: 'chat:1' }, { history_id: 'chat:2' }] }),
        anchor: { state: 'found', history_id: 'chat:2' } };
    return { pager, reads, refused, ROW, anchored };
}

test('a cursor a changed view refused is never read again: an older read tells the refusal, the edge re-anchors at once', async () => {
    let anchored;
    const h = changedViewPager(() => anchored);
    anchored = h.anchored;
    const refused = await h.pager.older();
    assert.equal(refused.error, h.refused, 'its caller sees the refusal (a walk to a first unread reads the present, chat.js)');
    assert.deepEqual(await h.pager.older(), { status: 'error', error: h.refused, cursor: null });
    assert.deepEqual(h.reads, ['before:A:1'], 'asked again, it answers with the refusal and reads nothing');
    assert.equal((await h.pager.edge('older')).status, 'applied');
    assert.deepEqual(h.reads, ['before:A:1', h.ROW], 'the edge reads around the row shown, never the refused cursor');
    assert.equal(h.pager.getState().error, null);
});

test('a re-anchoring read that fails tells its own error in the refusal\'s place; its Retry re-anchors again', async () => {
    const unavailable = { status: 503, body: { reason_code: 'history_source_unavailable', project_registry: 'unavailable' } };
    let fail = true;
    const h = changedViewPager(() => { if (fail) throw unavailable; return h.anchored; });
    assert.equal((await h.pager.edge('older')).status, 'error');
    const told = h.pager.getState();
    assert.deepEqual([told.error, told.reanchors, told.loading], [unavailable, true, ''], 'the archive\'s refusal, not the stale 409');
    fail = false;
    assert.equal((await h.pager.retry()).status, 'applied');
    assert.deepEqual(h.reads, ['before:A:1', h.ROW, h.ROW]);
    assert.equal(h.pager.getState().error, null);
});

test('a re-anchoring that failed and then found no row of this room tells the refusal again: its cursor is read once', async () => {
    const unavailable = { status: 503, body: { reason_code: 'history_source_unavailable', project_registry: 'unavailable' } };
    let answer = () => { throw unavailable; };
    const h = changedViewPager(() => answer());
    assert.equal((await h.pager.edge('older')).status, 'error');
    answer = () => ({ anchor: { state: 'not_found' } });  // the row shown is no longer this room's
    assert.equal((await h.pager.retry()).status, 'anchor');
    const told = h.pager.getState();
    assert.deepEqual([told.error, told.reanchors, told.retryDirection], [h.refused, false, 'older'],
        'the view\'s refusal, whose way on is the present (Refresh history, chat.js), not the archive\'s last error');
    assert.deepEqual(h.reads, ['before:A:1', h.ROW, h.ROW], 'the refused cursor is never read again');
});

test('↓ pressed while a re-anchoring waits behind the room\'s newest read ends it: its next row never cancels ↓', async () => {
    const reads = [], rows = ['row:1@2026-12-01T00:00:00Z#0123456789ab', 'row:1@2026-12-01T00:00:01Z#0123456789ac'];
    let newest = null, releaseNewest;
    const pager = createChatHistoryPager({
        fetchPage: (cursor, options) => {
            reads.push(options.around || cursor);
            if (cursor) throw { status: 409, body: { reason_code: 'history_view_changed' } };
            if (!options.around) return page(0, { chain: 'present' });
            // The first row left this room; meanwhile the room reads its newest page on its own.
            newest = new Promise(resolve => { releaseNewest = resolve; });
            return { anchor: { state: 'moved', chat_id: 9 } };
        },
        applyPage() {}, releasePage() {}, edgeRows: () => rows, newestInFlight: () => newest,
    });
    pager.acceptRecent(page(0));
    const pressed = pager.edge('older');
    for (let n = 0; n < 50 && !(newest && pager.getState().loading === 'older'); n += 1) await null;
    assert.deepEqual([reads, pager.getState().loading], [['before:A:1', rows[0]], 'older'], 'the second row waits for the newest read');
    pager.toPresent();  // ↓ (chat.js showLatest), whose read of the present goes out at once
    const latest = pager.latest(() => true);
    newest = null;
    releaseNewest();
    assert.equal((await pressed).status, 'superseded');
    assert.equal((await latest).status, 'applied', 'the present lands');
    assert.deepEqual(reads, ['before:A:1', rows[0], null], 'the row left unasked is never read');
    assert.equal(pager.getState().away, false);
});

test('a chain read after the present replaces it; a present read after the chain takes its place back', async () => {
    const h = harness({ fetch: () => ({ ...page(3, { chain: 'B' }), readOrder: 2 }) });
    h.pager.acceptRecent({ ...page(0), readOrder: 1 });
    assert.equal(h.pager.getState().replaced, false, 'the chain is the present');
    await h.pager.around('task:old', () => true);
    assert.equal(h.pager.getState().replaced, true, 'a read around one place, asked for after the present');
    h.pager.acceptRecent({ ...page(0, { chain: 'C' }), readOrder: 3 });
    assert.equal(h.pager.getState().replaced, false, 'a read of the present asked for later answers for the window');
    h.pager.acceptRecent({ ...page(0, { chain: 'C' }), readOrder: 1 });
    assert.equal(h.pager.getState().replaced, false, 'an older answer landing late never makes the chain newer');
});

test('missing continuation facts fail visibly instead of inventing EOF', async () => {
    const h = harness({ fetch: () => ({ messages: [], page_cursor: 'replay:A:1' }) });
    h.pager.acceptRecent(page(0));
    assert.equal((await h.pager.older()).status, 'error');
    assert.equal(h.pager.getState().olderExhausted, false);
    assert.equal(h.pager.getState().retryCursor, 'before:A:1');
    assert.equal(h.applied.length, 1);
});

test('one in-flight navigation coalesces repeats and reports its loading direction', async () => {
    let resolve;
    const h = harness({ fetch: () => new Promise(done => { resolve = done; }) });
    h.pager.acceptRecent(page(0));
    const first = h.pager.older();
    assert.equal(h.pager.older(), first);
    assert.equal(h.pager.getState().loading, 'older');
    assert.equal((await h.pager.latest()).status, 'busy');
    await Promise.resolve();
    assert.equal(h.calls.length, 1);
    resolve(page(1));
    await first;
    assert.equal(h.pager.getState().loading, '');
    assert.equal(h.applied.length, 2);
});

test('latest starts a new frozen chain after success, retaining old protected content until unpin', async () => {
    const h = harness({ fetch: cursor => cursor === null ? page(0, { chain: 'B' })
        : page(1, { chain: cursor.split(':')[1] }) });
    const initial = h.pager.acceptRecent(page(0));
    await h.pager.older();
    h.protectedIds.add(initial.page.id);
    const latest = await h.pager.latest();
    assert.equal(h.calls.at(-1).cursor, null);
    assert.equal(latest.page.requestCursor, 'replay:B:0');
    assert.equal(h.applied.at(-1).direction, 'latest');
    assert.equal(h.pager.getState().pageCount, 1);
    assert.deepEqual(h.pager.getState().cachedPages.map(item => item.chain), [1, 2]);
    assert.ok(h.released.some(item => item.index === 1 && item.chain === 1));
    h.protectedIds.clear();
    assert.deepEqual(h.pager.trim(), [initial.page.id]);
    await h.pager.older();
    assert.equal(h.calls.at(-1).cursor, 'before:B:1');
});

test('a protected old page stays mounted after latest rebases the chain', async () => {
    const h = harness({ fetch: cursor => cursor === null ? page(0, { chain: 'B' })
        : page(Number(cursor.split(':').at(-1)), { chain: cursor.split(':')[1] }) });
    h.pager.acceptRecent(page(0));
    const old = await h.pager.older();
    h.protectedIds.add(old.page.id);
    await h.pager.latest();
    assert.equal(h.pager.getState().firstPage.requestCursor, 'replay:B:0');
    assert.ok(h.pager.getState().cachedPages.some(item => item.id === old.page.id),
        'the reader still sees it until they leave it');
});

test('a failed latest read leaves the old chain available and retries the same request', async () => {
    let fail = true;
    const error = new Error('History source unavailable');
    const h = harness({ fetch: () => { if (fail) throw error; return page(0, { chain: 'B' }); } });
    const initial = h.pager.acceptRecent(page(0));
    await h.pager.latest();
    assert.equal(h.pager.getState().firstPage.id, initial.page.id);
    assert.equal(h.released.length, 0);
    assert.equal(h.pager.getState().retryDirection, 'latest');
    fail = false;
    await h.pager.retry();
    assert.deepEqual(h.calls.map(call => call.cursor), [null, null]);
    assert.equal(h.pager.getState().firstPage.requestCursor, 'replay:B:0');
});

// ↓ returns to the present (DESIGN "History edges"): its `latest` carries its claim.
test('↓ makes an older page still loading yield before it lands: the window stays at the present it reads', async () => {
    const answers = new Map();
    const h = harness({ fetch: cursor => new Promise(resolve => answers.set(cursor, resolve)) });
    h.pager.acceptRecent(page(0));
    const older = h.pager.older();
    await Promise.resolve();
    const latest = h.pager.latest(() => true);
    assert.equal(h.calls[0].signal.aborted, true, 'the older read is stopped at once');
    assert.equal(h.pager.getState().loading, 'latest');
    await Promise.resolve();
    answers.get('before:A:1')(page(1));
    answers.get(null)(page(0, { chain: 'B' }));
    assert.equal((await older).status, 'disposed', 'a late older page never lands');
    assert.equal((await latest).status, 'applied');
    assert.deepEqual(h.applied.map(item => item.direction), ['recent', 'latest']);
    const state = h.pager.getState();
    assert.equal(state.away, false);
    assert.equal(state.firstPage.requestCursor, 'replay:B:0');
    h.pager.toPresent();
    assert.equal(h.pager.getState().loading, '', 'with nothing loading there is nothing to stop');
});

test('a read of the present already out serves every later asker: it lands while its latest claim holds', async () => {
    const answers = [];
    const h = harness({ fetch: () => new Promise(resolve => answers.push(resolve)) });
    h.pager.acceptRecent(page(0));
    let first = true, second = true;
    const one = h.pager.latest(() => first);
    await Promise.resolve();
    const two = h.pager.latest(() => second);
    assert.equal(two, one, 'a second ↓ joins the read already out');
    first = false;
    answers[0](page(0, { chain: 'B' }));
    assert.equal((await two).status, 'applied', 'the newer claim still holds: it lands');
    assert.equal(h.calls.length, 1);
    // A claim the reader left drops the answer, unless an asker without a claim (Refresh history) joined it.
    second = false;
    const three = h.pager.latest(() => second);
    await Promise.resolve();
    assert.equal(h.pager.latest(), three);
    answers[1](page(0, { chain: 'C' }));
    assert.equal((await three).status, 'applied');
    assert.equal(h.pager.getState().firstPage.requestCursor, 'replay:C:0');
    const four = h.pager.latest(() => second);
    await Promise.resolve();
    answers[2](page(0, { chain: 'D' }));
    assert.equal((await four).status, 'superseded', 'one the reader moved on from never replaces their chain');
    assert.equal(h.pager.getState().firstPage.requestCursor, 'replay:C:0');
    assert.equal(h.calls.length, 3);
});

test('a failed read of the present is the window\'s Retry while ↓ wants it; one the reader left leaves no failure', async () => {
    let wanted = true;
    const h = harness({ fetch: () => { throw new TypeError('offline'); } });
    h.pager.acceptRecent(page(0));
    assert.equal((await h.pager.latest(() => wanted)).status, 'error');
    assert.equal(h.pager.getState().retryDirection, 'latest');
    wanted = false;
    assert.equal((await h.pager.latest(() => wanted)).status, 'error');
    assert.equal(h.pager.getState().retryDirection, '', 'the reader moved on: nothing to retry');
});

test('only ↓\'s own failed read of the present is retried as ↓; an asker without a claim retries where it is', async () => {
    const h = harness({ fetch: () => { throw new TypeError('offline'); } });
    h.pager.acceptRecent(page(0));
    const retry = () => [h.pager.getState().retryDirection, h.pager.getState().retryReturn];
    assert.equal((await h.pager.latest(() => true)).status, 'error');
    assert.deepEqual(retry(), ['latest', true]);
    assert.equal((await h.pager.latest()).status, 'error');
    assert.deepEqual(retry(), ['latest', false], 'a refresh or a rebase reading the present is not the reader\'s ↓');
    assert.equal((await h.pager.older()).status, 'error');
    assert.deepEqual(retry(), ['older', false]);
});

test('↓ leaves a navigation\'s chain for the present: a navigation still loading yields, and the window is no longer away', async () => {
    const answers = [];
    const h = harness({ fetch: (cursor, { around }) => (around ? new Promise(resolve => answers.push(resolve))
        : page(0, { chain: 'B' })) });
    h.pager.acceptRecent(page(0));
    const navigation = h.pager.around('task:t-1', () => true);
    await Promise.resolve();
    assert.equal(h.pager.getState().loading, 'around');
    const latest = h.pager.latest(() => true);
    assert.equal(h.calls[0].signal.aborted, true);
    answers[0]({ ...page(5), anchor: { state: 'found' } });
    assert.equal((await navigation).status, 'disposed');
    assert.equal((await latest).status, 'applied');
    assert.equal(h.pager.getState().away, false);
    const jumped = harness({ fetch: (cursor, { around }) => (around ? { ...page(5), anchor: { state: 'found' } }
        : page(0, { chain: 'B' })) });
    jumped.pager.acceptRecent(page(0));
    assert.equal((await jumped.pager.around('task:t-1', () => true)).status, 'applied');
    assert.equal(jumped.pager.getState().away, true, 'a navigation began the chain away from the present');
    assert.equal((await jumped.pager.latest(() => true)).status, 'applied');
    assert.equal(jumped.pager.getState().away, false, '↓\'s latest begins the present\'s chain again');
});

test('suspension aborts a page without losing the chain, and an old answer cannot replace a new visit', async () => {
    const answers = [];
    const h = harness({ fetch: () => new Promise(resolve => answers.push(resolve)) });
    h.pager.acceptRecent(page(0));
    const old = h.pager.older();
    await Promise.resolve();
    assert.equal(h.pager.suspend(), false, 'an older page the reader asked for is no arrivals read');
    assert.equal(h.calls[0].signal.aborted, true);
    assert.equal(h.pager.getState().cachedPages.length, 1);
    assert.equal(h.released.length, 0);
    const next = h.pager.older();
    await Promise.resolve();
    answers[0](page(1, { chain: 'obsolete' }));
    assert.equal((await old).status, 'disposed');
    answers[1](page(1));
    assert.equal((await next).status, 'applied');
    assert.deepEqual(h.applied.map(p => p.messages[0].text), ['Page A-0', 'Page A-1']);
});

test('destroy aborts the read, releases cached pages once, and rejects late applies', async () => {
    let resolve;
    const h = harness({ fetch: () => new Promise(done => { resolve = done; }) });
    h.pager.acceptRecent(page(0));
    const loading = h.pager.older();
    await Promise.resolve();
    h.pager.destroy();
    h.pager.destroy();
    const states = h.states.length;
    assert.equal(h.calls[0].signal.aborted, true);
    assert.equal(h.released.length, 1);
    resolve(page(1));
    assert.equal((await loading).status, 'disposed');
    assert.equal(h.applied.length, 1);
    assert.equal(h.states.length, states);
    assert.deepEqual(h.pager.getState().cachedPages, []);
    assert.equal(h.pager.getState().initialized, false);
});

test('a dead chat instance cannot apply a completed read before explicit disposal', async () => {
    let resolve;
    const h = harness({ fetch: () => new Promise(done => { resolve = done; }) });
    h.pager.acceptRecent(page(0));
    const loading = h.pager.older();
    await Promise.resolve();
    h.setAlive(false);
    resolve(page(1));
    assert.equal((await loading).status, 'disposed');
    assert.equal(h.applied.length, 1);
    h.pager.destroy();
    assert.equal(h.released.length, 1);
});

for (const direction of ['recent', 'older', 'newer', 'around', 'revisit']) test(`partial projection remains a page: ${direction}`, async () => {
    const partial = data => ({ ...data, window: { latest_message: null, complete: false, truncated_by: ['chat_projection_failed'] } });
    let fault = direction !== 'newer';
    const h = harness({ fetch: cursor => { const data = page(Number(cursor?.split(':').at(-1)) || 0); return fault ? partial(data) : data; } });
    if (direction !== 'recent') h.pager.acceptRecent(page(0));
    if (direction === 'newer') { for (let n = 0; n < 3; n++) await h.pager.older(); fault = true; }
    const result = direction === 'recent' ? h.pager.acceptRecent(partial(page(0)))
        : direction === 'around' ? await h.pager.around('task:available', () => true)
        : direction === 'revisit' ? await h.pager.revisit('replay:A:1', () => true)
        : await h.pager[direction]();
    assert.equal(result.status, 'applied');
    assert.equal(h.pager.getState().error, null);
    assert.ok(h.applied.at(-1).window.truncated_by.includes('chat_projection_failed'));
    assert.ok(h.pager.getState().cachedPages.length <= 3);
});

const note = (index) => ({ history_id: `progress:${index}`, is_progress: true, narration: true });
const text = (index) => ({ history_id: `chat:${index}`, role: 'user' });
const chunk = (index, messages, { last = 40, moreInPage = false, chat = { from: 10 } } = {}) => ({
    ...page(index, { last, messages }), coverage: { spans: { chat } }, ...(moreInPage && { continues_page: true }),
});
const at = cursor => Number(cursor.split(':').at(-1));

test('an older gesture crosses a pending 32-chunk narration tail; eviction and cold newer use the whole group', async () => {
    const releasedWork = [], yielded = [];
    const h = harness({
        fetch: cursor => {
            const i = at(cursor);
            if (i > 33 || i === 0) return chunk(i, [text(i)]);
            const notes = Array.from({ length: 200 }, (_, offset) => note(i * 200 + offset));
            return chunk(i, i === 1 ? [text(1), ...notes] : notes, { moreInPage: i < 33 });
        },
        yieldBetweenPages: async () => { yielded.push(h.applied.at(-1).index); },
    });
    h.pager.acceptRecent(chunk(0, [text(0)]));
    await h.pager.edge('older');
    assert.deepEqual(h.calls.map(call => call.cursor), ['before:A:1'], 'a visible conversation row ends the first gesture');
    await h.pager.edge('older');
    assert.deepEqual(h.calls.map(call => at(call.cursor)), Array.from({ length: 34 }, (_, i) => i + 1));
    assert.equal(yielded.length, 32, 'each intermediate part yields after its atomic application');
    assert.equal(h.applied.at(-1).messages[0].history_id, 'chat:34');
    assert.equal(h.pager.getState().cachedPages.length, 35, '35 physical parts, but only three logical groups');
    await h.pager.edge('older');  // G2 stays. The first page of this view leaves.
    assert.equal(h.released[0].index, 0);
    await h.pager.edge('older');  // Every physical part in G1 leaves in the same mutation.
    releasedWork.push(...h.retirements.at(-1).map(item => item.index));
    assert.deepEqual(releasedWork, Array.from({ length: 33 }, (_, i) => i + 1));
    assert.equal(h.pager.pageOf('progress:953'), null, 'a saved cursor is not a held row');
    const reads = h.calls.length;
    await h.pager.edge('newer');
    assert.deepEqual(h.calls.slice(reads).map(call => call.cursor), Array.from({ length: 33 }, (_, i) => `replay:A:${33 - i}`));
    assert.equal(h.pager.pageOf('progress:953'), 'replay:A:4');
    assert.equal(h.pager.getState().firstPage.index, 1, 'the returned group is continuous, not an island');
    const [edge, contiguous] = h.pager.newerEdgeIds();
    assert.equal(edge.size, 6601);
    assert.equal(contiguous.has('chat:35'), true);
    assert.equal(contiguous.has('chat:0'), false, 'a different island is not part of the reading edge');
});

test('one older gesture finishes what the room owes at its beginning; a narration-only view lands on narration', async () => {
    for (const narrationOnly of [false, true]) {
        const chat = narrationOnly ? null : { from: 0 };
        const h = harness({ fetch: cursor => {
            const i = at(cursor);
            return chunk(i, i === 1 && !narrationOnly ? [text(i)] : [note(i)], { last: 3, moreInPage: i < 3, chat });
        } });
        h.pager.acceptRecent(chunk(0, [text(0)]));
        await h.pager.edge('older');
        assert.deepEqual(h.calls.map(call => at(call.cursor)), narrationOnly ? [1] : [1, 2, 3]);
        assert.equal(h.pager.getState().canOlder, narrationOnly);
    }
});

test('a newly opened progress-only group with work is a bounded landing, while empty groups are walked', async () => {
    const h = harness({ fetch: cursor => {
        const i = at(cursor);
        return chunk(i, i < 3 ? [] : i < 5 ? [note(i)] : [text(i)], { moreInPage: i === 1 || i === 3 });
    } });
    h.pager.acceptRecent(chunk(0, [text(0)]));
    await h.pager.edge('older');
    assert.deepEqual(h.calls.map(call => at(call.cursor)), [1, 2, 3, 4]);
    await h.pager.edge('older');
    assert.equal(h.applied.at(-1).messages[0].history_id, 'chat:5');
});

test('Retry continues a failed history gesture from that part, and a new navigation drops the old walk', async () => {
    let fail = true, hold = false, unpause, yielded;
    const gate = new Promise(resolve => { yielded = resolve; });
    const h = harness({
        fetch: (cursor, { around }) => {
            if (around) return page(0, { chain: 'jump' });
            const i = at(cursor);
            if (i === 2 && fail) throw new Error('offline');
            return chunk(i, i === 3 ? [text(i)] : [note(i)], { moreInPage: i === 1 });
        },
        yieldBetweenPages: () => hold ? new Promise(resolve => { unpause = resolve; yielded(); }) : Promise.resolve(),
    });
    h.pager.acceptRecent(chunk(0, [text(0)]));
    assert.equal((await h.pager.edge('older')).status, 'error');
    assert.equal(h.pager.getState().retryCursor, 'before:A:2');
    fail = false; hold = true;
    const retry = h.pager.retry();
    await gate;  // chunk 2 landed; the rest belongs to this gesture, not the next navigation.
    assert.equal(h.pager.getState().loading, 'older');
    await h.pager.around('task:other', () => true);
    unpause();
    assert.equal((await retry).status, 'superseded');
    assert.deepEqual(h.calls.map(call => call.cursor), ['before:A:1', 'before:A:2', 'before:A:2', null]);
    assert.equal(h.pager.getState().firstPage.requestCursor, 'replay:jump:0');
    assert.equal(h.pager.getState().error, null);
});

test('a repeated continuation cursor is a failed step, not an infinite or silently shortened gesture', async () => {
    const h = harness({ fetch: cursor => ({ ...chunk(1, [note(1)], { moreInPage: true }), next_cursor: cursor }) });
    h.pager.acceptRecent(chunk(0, [text(0)]));
    assert.equal((await h.pager.edge('older')).status, 'error');
    assert.equal(h.applied.length, 1);
    assert.equal(h.pager.getState().retryCursor, 'before:A:1');
});
