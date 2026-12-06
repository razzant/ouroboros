import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatHistoryPager, historyCoverage } from '../modules/chat_history.js';

const coverage = (from, to, upper = 100, extras = {}) => ({ v: 1, view: 'room',
    upper: { chat: upper, progress: 0 }, spans: {
        chat: { from, to, chain: 'retained', gaps: [], ...extras },
        progress: { from: 0, to: 0, chain: 'empty', gaps: [] },
    } });

test('page 3 at EOF plus recent is partial, despite overlapping row identities', () => {
    const recent = coverage(80, 100);
    assert.deepEqual(historyCoverage(recent, [coverage(0, 20)]), { complete: false, gaps: true, horizonGap: true });
    assert.equal(historyCoverage(recent, [coverage(0, 20), coverage(20, 80)]).complete, true);
    assert.equal(historyCoverage(recent, [coverage(20, 80)]).gaps, false, 'contiguous tail needs only ordinary load affordance');
});

test('read gaps, unknown metadata, disabled sources and incompatible coordinates never prove complete', () => {
    const recent = coverage(80, 100);
    for (const page of [coverage(0, 80, 100, { gaps: ['invalid_json'] }),
        coverage(0, 80, 100, { chain: 'replaced-prefix' }), { ...coverage(0, 80), view: 'other-view' }, null]) {
        const state = historyCoverage(recent, [page]);
        assert.equal(state.complete, false);
        assert.equal(state.gaps, true, 'unresolved bad metadata must remain disclosed at EOF');
    }
    assert.equal(historyCoverage({ ...recent, spans: { chat: null, progress: recent.spans.progress } }, []).complete, false);
    assert.equal(historyCoverage(null, [coverage(0, 100)]).complete, false);
});

test('a complete recent read cannot certify protected rows from a replaced archive chain', () => {
    const state = historyCoverage(coverage(0, 100), [coverage(0, 100, 100, { chain: 'replaced' })]);
    assert.equal(state.complete, false);
    assert.equal(state.gaps, true);
    const tainted = coverage(0, 50, 100, { gaps: ['invalid_json'] });
    assert.equal(historyCoverage(coverage(50, 100), [tainted]).gaps, true);
    assert.equal(historyCoverage(coverage(0, 100), [tainted]).complete, true, 'a clean reread heals its bytes');
});

test('a changed view that took over the rows on screen answers for itself: whole, it names no gap; partial, it keeps one', () => {
    const before = coverage(60, 100);  // the recent read of the view the room had
    const changed = (from, to, upper) => ({ ...coverage(from, to, upper), view: 'room-2' });
    // One read around the oldest row shown, after that recent, delivered the whole small room in its new view
    // (re-anchored Load more).
    assert.deepEqual(historyCoverage(before, [changed(0, 104, 104)], true), { complete: true, gaps: false, horizonGap: false });
    // Part of it: what lies below is ordinary older history; rows under its own horizon never delivered stay a gap.
    assert.deepEqual(historyCoverage(before, [changed(40, 104, 104)], true), { complete: false, gaps: false, horizonGap: false });
    assert.equal(historyCoverage(before, [changed(0, 90, 104)], true).gaps, true, 'rows above it in the new view were never delivered');
    assert.equal(historyCoverage(before, [changed(0, 104, 104), coverage(0, 60)], true).gaps, true,
        'a page of the old view left on screen still names one');
});

test('pages of another view read before the recent are no authority: they stay a gap under its horizon', () => {
    const present = { ...coverage(60, 120, 120), view: 'room-3' };  // a recent read of a newer view, after the pages
    const earlier = (from, to, upper) => ({ ...coverage(from, to, upper), view: 'room-2' });
    // Whole in the view they were read in, they still prove nothing of the present's: the window is not complete,
    // and Load more goes on from the present (`horizonGap`, chat.js rebaseOlderEdge).
    for (const pages of [[earlier(0, 104, 104)], [earlier(0, 40, 104), earlier(40, 104, 104)]]) {
        assert.deepEqual(historyCoverage(present, pages), { complete: false, gaps: true, horizonGap: true });
        assert.deepEqual(historyCoverage(present, pages, false), historyCoverage(present, pages));
    }
});

test('a newer recent horizon does not heal bytes beyond the frozen old snapshot', () => {
    const recent = coverage(180, 200, 200);
    assert.equal(historyCoverage(recent, [coverage(0, 100)]).horizonGap, true);
    assert.equal(historyCoverage(recent, [coverage(0, 100), coverage(100, 180, 200)]).complete, true);
});

test('the first write of a previously empty source does not invent a gap', () => {
    const empty = coverage(0, 0, 0, { chain: 'empty' });
    assert.equal(historyCoverage(coverage(0, 100), [empty]).complete, true);
    for (const span of [null, { ...empty.spans.chat, gaps: ['read_error'] },
        { ...empty.spans.chat, from: 20, to: 20 }]) {
        assert.equal(historyCoverage(coverage(0, 100), [{ ...empty, spans: { ...empty.spans, chat: span } }]).gaps, true);
    }
});

test('a retained empty source keeps its zero frontier when its first growth is read truncated', () => {
    const empty = coverage(0, 0, 0, { chain: 'empty' });
    const grown = (from, to) => coverage(from, to, 100, { chain: 'a' });
    assert.deepEqual(historyCoverage(grown(40, 100), [empty]), { complete: false, gaps: true, horizonGap: true },
        'bytes written below the truncated read and above the retained rows are an undelivered gap');
    assert.deepEqual(historyCoverage(grown(0, 100), [empty]), { complete: true, gaps: false, horizonGap: false },
        'a first growth read from zero is the whole source');
    assert.deepEqual(historyCoverage(grown(40, 100), [empty, grown(0, 40)]), { complete: true, gaps: false, horizonGap: false },
        'paging the new chain delivers those bytes');
    assert.deepEqual(historyCoverage(grown(40, 100), [grown(40, 100)]), { complete: false, gaps: false, horizonGap: false },
        'without a retained frontier the same tail is ordinary pagination');
});

test('a same-rowcount re-read refreshes the span it certifies', async () => {
    let current = coverage(0, 50, 100, { gaps: ['invalid_json'] });
    const pager = createChatHistoryPager({
        fetchPage: () => ({ messages: [], page_cursor: 'p', next_cursor: null, has_more: false, coverage: current }),
        applyPage() {}, releasePage() {},
    });
    await pager.latest();
    assert.equal(historyCoverage(current, pager.getState().coverage).complete, false);
    current = coverage(0, 100);
    await pager.latest();
    assert.equal(historyCoverage(current, pager.getState().coverage).complete, true);
    pager.destroy();
});

test('narration never decides coverage: older-page narration spans are ignored, a failed recent span is a gap', () => {
    const recent = coverage(80, 100);
    const olderPage = { ...coverage(0, 80), spans: { chat: coverage(0, 80).spans.chat, progress: null } };
    assert.deepEqual(historyCoverage(recent, [olderPage]), { complete: true, gaps: false, horizonGap: false });
    const failed = { ...recent, spans: { ...recent.spans, progress: { from: 0, to: 0, chain: 'empty', gaps: ['read_error'] } } };
    assert.equal(historyCoverage(failed, [olderPage]).gaps, true);
    const unknown = { ...recent, spans: { chat: recent.spans.chat } };
    assert.equal(historyCoverage(unknown, [olderPage]).gaps, true, 'an unreadable narration span stays disclosed');
});

test('rotation keeps earlier prefix witnesses; a replaced later archive cannot complete coverage', () => {
    // Each span lists rolling prefix witnesses through its trailing segments
    // (symbolic here). A page is compatible when its own last witness is still
    // listed by the newest recent read.
    const at = (from, to, upper, chain) => coverage(from, to, upper, { chain });
    const pages = [at(0, 40, 100, 'a.ab.abc'), at(40, 80, 100, 'a.ab.abc')];
    assert.equal(historyCoverage(at(80, 100, 100, 'a.ab.abc'), pages).complete, true);
    assert.deepEqual(historyCoverage(at(80, 140, 140, 'ab.abc.abcd'), pages),
        { complete: true, gaps: false, horizonGap: false }, 'the live segment rotated and a new one began');
    const replaced = historyCoverage(at(80, 140, 140, "ab'.ab'c.ab'cd"), pages);
    assert.equal(replaced.complete, false);
    assert.equal(replaced.gaps, true, 'bytes read before a later archive was replaced are disclosed');
    assert.equal(historyCoverage(at(80, 140, 140, 'ab.abc.abcd'), [at(0, 80, 100, 'abc.x')]).gaps, true,
        'only the span\'s own last witness proves its coordinates');
});

test('a changed view\'s present certifies the rows on screen: an older view\'s page they keep names no gap; a row of its own does', async () => {
    const view = (name, from, to) => ({ ...coverage(from, to), view: name });
    const read = (cov, ids) => ({ messages: ids.map(id => ({ history_id: id })), page_cursor: `p:${cov.view}:${ids[0]}`,
        next_cursor: null, has_more: false, coverage: cov });
    let next = null, mounted = new Set();
    const onScreen = new Set();  // chains whose pages hold a row the reader sees (prune keeps them)
    const pager = createChatHistoryPager({
        fetchPage: () => next, applyPage() {}, releasePage() {},
        isPageProtected: descriptor => onScreen.has(descriptor.chain),
        mountedIds: () => mounted,
    });
    // View A is the present; binding a task makes view B, whose page around the reader's row re-anchors Load more;
    // another makes view C, and ↓ reads the present in it. The same rows stay on screen throughout.
    next = read(view('A', 0, 100), ['a', 'b', 'c']);
    await pager.latest();
    onScreen.add(1);
    next = read(view('B', 0, 100), ['a', 'b', 'c']);
    await pager.around('row:1@2026-01-01T00:00:00+00:00#0123456789ab', () => true);
    onScreen.add(2);
    next = read(view('C', 0, 100), ['a', 'b', 'c']);
    mounted = new Set(['a', 'b', 'c']);
    await pager.latest();
    assert.equal(pager.getState().cachedPages.length, 3, 'the older views\' pages stay cached while their rows are seen');
    assert.deepEqual(historyCoverage(view('C', 0, 100), pager.getState().coverage), { complete: true, gaps: false, horizonGap: false },
        'they mount nothing the present does not hold: no gap is named after ↓');
    // A row only an older view's page holds is shown from that page: the window is not the present's, and says so.
    next = read(view('C', 0, 100), ['b', 'c']);
    await pager.latest();
    mounted = new Set(['a', 'b', 'c']);
    assert.equal(historyCoverage(view('C', 0, 100), pager.getState().coverage).gaps, true);
    pager.destroy();
});

test('islands of one view left on screen keep their gap: an older chain\'s page counts through the rows it mounts', async () => {
    const read = (from, to, ids) => ({ messages: ids.map(id => ({ history_id: id })), page_cursor: `p:${from}`,
        next_cursor: null, has_more: false, coverage: coverage(from, to) });
    let next = null, mounted = null;
    const pager = createChatHistoryPager({
        fetchPage: () => next, applyPage() {}, releasePage() {},
        isPageProtected: descriptor => descriptor.chain === 1,
        mountedIds: () => mounted,
    });
    next = read(0, 40, ['x', 'y']);
    await pager.around('row:1@2026-01-01T00:00:00+00:00#0123456789ab', () => true);
    next = read(60, 100, ['c', 'd']);
    mounted = new Set(['x', 'y', 'c', 'd']);
    await pager.latest();
    assert.equal(historyCoverage(coverage(60, 100), pager.getState().coverage).gaps, true, 'bytes 40-60 were never delivered');
    mounted = null;  // a window that cannot say what it mounts keeps every cached page, as before
    assert.equal(historyCoverage(coverage(60, 100), pager.getState().coverage).gaps, true);
    mounted = new Set(['c', 'd']);  // the island left the window: its page delivers nothing shown
    assert.equal(historyCoverage(coverage(60, 100), pager.getState().coverage).gaps, false);
    pager.destroy();
});
