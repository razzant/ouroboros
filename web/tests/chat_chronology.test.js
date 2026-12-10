import assert from 'node:assert/strict';
import test from 'node:test';

import {
    chatMediaMessageKey,
    durableChatMediaUrl,
    isNonTerminalMediaHistoryRow,
    rawTimestampEpoch,
    stampNodeTimestamp,
} from '../modules/chat_activity.js';
import { insertTimelineNode } from '../modules/chat_render_batch.js';
import { anchorCard } from '../modules/chat_timeline_order.js';
import { normalizeLogTs } from '../modules/log_events.js';

function makeNode(id, ts = null, { height = 20, top = 100 } = {}) {
    return {
        id,
        dataset: ts == null ? {} : { ts: String(ts) },
        parentNode: null,
        height,
        getBoundingClientRect: () => ({ top }),
    };
}

function makeTimeline(nodes = []) {
    const timeline = {
        children: [],
        scrollTop: 0,
        clientHeight: 80,
        get scrollHeight() {
            return this.children.reduce((total, node) => total + (node.height || 0), 0);
        },
        getBoundingClientRect: () => ({ top: 0 }),
        insertBefore(node, before) {
            const oldIndex = this.children.indexOf(node);
            if (oldIndex !== -1) this.children.splice(oldIndex, 1);
            const index = this.children.indexOf(before);
            this.children.splice(index === -1 ? this.children.length : index, 0, node);
            node.parentNode = this;
        },
        appendChild(node) {
            const oldIndex = this.children.indexOf(node);
            if (oldIndex !== -1) this.children.splice(oldIndex, 1);
            this.children.push(node);
            node.parentNode = this;
        },
    };
    nodes.forEach((node) => timeline.appendChild(node));
    return timeline;
}

function ids(timeline) {
    return timeline.children.map((node) => node.id);
}

test('history sync inserts t1 and t2 before an existing t3', () => {
    const typing = makeNode('typing');
    const timeline = makeTimeline([makeNode('t3', 3), typing]);
    insertTimelineNode(timeline, makeNode('t1', 1), typing);
    insertTimelineNode(timeline, makeNode('t2', 2), typing);
    assert.deepEqual(ids(timeline), ['t1', 't2', 't3', 'typing']);
});

test('equal timestamps preserve arrival order', () => {
    const typing = makeNode('typing');
    const timeline = makeTimeline([typing]);
    insertTimelineNode(timeline, makeNode('first', 1), typing);
    insertTimelineNode(timeline, makeNode('second', 1), typing);
    assert.deepEqual(ids(timeline), ['first', 'second', 'typing']);
});

test('an ordinary timestamp tie takes the ordinary order without copying the feed', () => {
    const typing = makeNode('typing');
    const timeline = makeTimeline([makeNode('existing', 1), typing]);
    timeline.children[Symbol.iterator] = () => assert.fail('a feed-wide copy was attempted');
    insertTimelineNode(timeline, makeNode('message', 1), typing);
    assert.deepEqual(ids(timeline), ['existing', 'message', 'typing']);
});

test('moving a mounted card to an earlier anchor keeps its open Record facts scroll', () => {
    const typing = makeNode('typing');
    const t2 = makeNode('t2', 2);
    const card = makeNode('card', 3);
    const timeline = makeTimeline([t2, card, typing]);
    const facts = { scrollTop: 60 };
    Object.assign(card, {
        isConnected: true,
        nextElementSibling: typing,
        classList: { contains: (name) => name === 'chat-live-card' },
        querySelectorAll: (selector) => selector === '[data-review-facts][open] > [data-review-attempt-detail]' ? [facts] : [],
    });
    const insertBefore = timeline.insertBefore.bind(timeline);
    let resetOnMove = false;
    timeline.insertBefore = (node, before) => {
        insertBefore(node, before);
        if (node === card) {
            facts.scrollTop = 0; // Model the browser's reset on reinsertion.
            resetOnMove = true;
        }
    };
    card.dataset.ts = '1';
    insertTimelineNode(timeline, card, typing);
    assert.deepEqual(ids(timeline), ['card', 't2', 'typing']);
    assert.equal(timeline.children[0], card);
    assert.equal(resetOnMove, true);
    assert.equal(facts.scrollTop, 60);
});

test('typing remains last and timestamp-free nodes keep append behavior', () => {
    const typing = makeNode('typing');
    const timeline = makeTimeline([makeNode('dated', 1), typing]);
    insertTimelineNode(timeline, makeNode('undated'), typing);
    assert.deepEqual(ids(timeline), ['dated', 'undated', 'typing']);
});

test('chronological insertion leaves viewport ownership to the chat boundary', () => {
    const typing = makeNode('typing', null, { height: 0 });
    const timeline = makeTimeline([makeNode('t3', 3, { height: 30, top: -10 }), typing]);
    timeline.scrollTop = 100;
    const result = insertTimelineNode(
        timeline,
        makeNode('t2', 2, { height: 24 }),
        typing,
    );
    assert.equal(result.before.id, 't3');
    assert.equal(timeline.scrollTop, 100);
});

test('raw source timestamps become numeric epoch values', () => {
    assert.equal(rawTimestampEpoch('2026-07-18T12:00:00Z'), Date.parse('2026-07-18T12:00:00Z'));
    assert.equal(rawTimestampEpoch(1234), 1234);
    assert.equal(Number.isNaN(rawTimestampEpoch('not-a-timestamp')), true);
});

test('timeline stamps normalize time zones; exact ties use physical position', () => {
    const saved = (id, ts, offset) => {
        const node = makeNode(id);
        stampNodeTimestamp(node, ts);
        Object.assign(node.dataset, { historySource: 'chat', historyOffset: String(offset) });
        return node;
    };
    const a = saved('first', '2026-11-04T12:40:00.123001+03:00', 3);
    const b = saved('tie', '2026-11-04T09:40:00.1230010Z', 4);
    const c = saved('third', '2026-11-04T09:40:00.123002Z', 1);
    const legacy = saved('legacy', '2026-11-04T09:40:00.123Z', 5);
    const timeline = makeTimeline([]);
    for (const node of [c, b, legacy, a]) insertTimelineNode(timeline, node);
    assert.deepEqual(ids(timeline), ['legacy', 'first', 'tie', 'third']);
    assert.equal(stampNodeTimestamp(c, '2026-11-04T09:40:00.123003Z', { anchor: true }), false);
    assert.equal(stampNodeTimestamp(c, '2026-11-04T09:40:00.123001Z', { anchor: true }), true);
    insertTimelineNode(timeline, c);
    assert.deepEqual(ids(timeline), ['legacy', 'third', 'first', 'tie']);
});

test('a card\'s time and position are one row\'s; a later row\'s position only names a page that holds it (#4549)', () => {
    const at = (source, offset) => ({ source, offset });
    const card = () => ({ root: makeNode('card') });
    const place = ({ root: { dataset }, historyPosition: own }) => `${dataset.ts} ${dataset.historySource}:${dataset.historyOffset}`
        + `${dataset.historyLater ? ' (page)' : ''}${own ? ` own ${own.source}:${own.offset}` : ''}`;
    const walk = (...steps) => { const record = card(); return steps.map(([ts, position]) => [anchorCard(record, ts, position), place(record)]); };
    // Its first row, a later one, the same time before and after it, an earlier one whose position is greater: cross-stream too.
    assert.deepEqual(walk([50, at('progress', 2)], [90, at('chat', 20)], [50, at('progress', 5)], [50, at('progress', 1)], [40, at('progress', 9)]), [
        [true, '50 progress:2 own progress:2'], [false, '50 progress:2 own progress:2'], [false, '50 progress:2 own progress:2'],
        [true, '50 progress:1 own progress:1'], [true, '40 progress:9 own progress:9']]);
    // A time no row gives: nothing to compare, and the known row stays the page's; the row of that time makes it its own again.
    assert.deepEqual(walk([90, at('chat', 20)], [50, null], [60, at('progress', 7)], [60, at('chat', 3)], [50, at('progress', 8)]), [
        [true, '90 chat:20 own chat:20'], [true, '50 chat:20 (page)'], [false, '50 chat:20 (page)'], [false, '50 chat:3 (page)'],
        [true, '50 progress:8 own progress:8']]);
    // Seen live first: a later saved row names a page, an earlier time leaves it one.
    assert.deepEqual(walk([50, null], [80, at('progress', 30)], [60, at('progress', 10)], [40, null], ['', at('chat', 1)]), [
        [false, '50 undefined:undefined'], [false, '50 progress:30 (page)'], [false, '50 progress:10 (page)'], [true, '40 progress:10 (page)'],
        [false, '40 progress:10 (page)']]);
    // At one time two cards order by their own rows; a page's position orders nothing, whichever arrived first stays first.
    const [first, second, third] = [card(), card(), card()];
    anchorCard(first, 50, at('progress', 4)); anchorCard(second, 50, at('progress', 2));
    anchorCard(third, 90, at('chat', 1)); anchorCard(third, 50, null);
    Object.assign(first.root, { id: 'first' }); Object.assign(second.root, { id: 'second' }); Object.assign(third.root, { id: 'third' });
    const timeline = makeTimeline([]);
    for (const { root } of [first, second, third]) insertTimelineNode(timeline, root);
    assert.deepEqual(ids(timeline), ['second', 'first', 'third']);
});

test('log timestamps include the date outside today', () => {
    // Local clocks, worded as the device's locale words them (`12:00:00`; `Jul 18, 2025, 10:00:00` in English).
    const now = new Date(2026, 6, 18, 12, 0);
    const clock = (hours, minutes = 0) => new Date(Date.UTC(2026, 6, 18, hours, minutes)).toLocaleTimeString([], { hour12: false, timeZone: 'UTC' });
    const dayOf = (year, date) => new Date(Date.UTC(year, 6, date)).toLocaleDateString([], { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' });
    const day = dayOf(2025, 18);
    assert.equal(normalizeLogTs(now.toISOString(), now), clock(12));
    for (const hours of [0, 10, 23]) {  // the first and last hours are another day in UTC, east or west of it
        assert.equal(normalizeLogTs(new Date(2025, 6, 18, hours).toISOString(), now), `${day}, ${clock(hours)}`);
    }
    // Neighbours across local midnight: 23:30 seen at 00:30 is yesterday here, though both share one UTC date anywhere
    // but near UTC itself; 00:30 seen at 23:30 is today here, though their UTC dates differ east and west of it.
    const justAfter = new Date(2026, 6, 18, 0, 30);
    assert.equal(normalizeLogTs(new Date(2026, 6, 17, 23, 30).toISOString(), justAfter), `${dayOf(2026, 17)}, ${clock(23, 30)}`);
    assert.equal(normalizeLogTs(justAfter.toISOString(), new Date(2026, 6, 18, 23, 30)), clock(0, 30));
});

test('durable chat media accepts only the closed task-artifact URL shape', () => {
    const good = `/api/tasks/task-1/artifacts/chat-media-${'a'.repeat(64)}.png`;
    assert.equal(durableChatMediaUrl(good), good);
    assert.equal(durableChatMediaUrl('/api/files/content?path=secret'), '');
    assert.equal(durableChatMediaUrl(`/api/tasks/task-1/artifacts/${'a'.repeat(64)}.png`), '');
});

test('media replay dedup key is stable across live base64 and durable history URL', () => {
    const common = { type: 'photo', task_id: 'task-photo', ts: '2026-08-21T00:00:00Z', caption: 'shot', mime: 'image/png' };
    const live = { ...common, image_base64: 'aGVsbG8=' };
    const replay = { ...common, msg_type: 'photo', download_url: `/api/tasks/t/artifacts/chat-media-${'b'.repeat(64)}.png` };
    assert.equal(chatMediaMessageKey(live), chatMediaMessageKey(replay));
    assert.notEqual(chatMediaMessageKey(live), chatMediaMessageKey({ ...live, task_id: 'parallel-task' }));
});

test('URL-less media history rows cannot finalize a live task card', () => {
    assert.equal(isNonTerminalMediaHistoryRow({ system_type: 'photo', task_id: 'running' }), true);
    assert.equal(isNonTerminalMediaHistoryRow({ system_type: 'video', task_id: 'running' }), true);
    assert.equal(isNonTerminalMediaHistoryRow({ system_type: 'task_summary', task_id: 'done' }), false);
});

test('a timeline move keeps the caret of a focused text control instead of clearing document ranges', () => {
    // Chromium mirrors a focused input's caret into the document Selection: the
    // range save/restore around a node move collapsed a typed draft's selection.
    const calls = [];
    const input = {
        tagName: 'INPUT', selectionStart: 2, selectionEnd: 8, selectionDirection: 'forward',
        setSelectionRange(start, end, direction) { calls.push(['set', start, end, direction]); this.selectionStart = start; this.selectionEnd = end; },
        focus() { calls.push(['focus']); },
    };
    const selection = {
        rangeCount: 1,
        getRangeAt: () => ({ startContainer: {}, startOffset: 0, endContainer: {}, endOffset: 0 }),
        removeAllRanges() { calls.push(['removeAllRanges']); input.selectionStart = input.selectionEnd = 0; },
        addRange() { calls.push(['addRange']); },
    };
    const typing = makeNode('typing');
    const timeline = makeTimeline([makeNode('t3', 3), typing]);
    timeline.ownerDocument = { activeElement: input, getSelection: () => selection, createRange: () => ({ setStart() {}, setEnd() {} }) };
    const moving = makeNode('t1', 1);
    moving.contains = () => false;
    moving.isConnected = true;  // mounted elsewhere in the feed: a move, not a new row
    insertTimelineNode(timeline, moving, typing);
    assert.deepEqual(ids(timeline), ['t1', 't3', 'typing']);
    assert.ok(!calls.some(([name]) => name === 'removeAllRanges'), calls);
    assert.deepEqual([input.selectionStart, input.selectionEnd], [2, 8]);
    assert.deepEqual(calls, [['set', 2, 8, 'forward']]);
});

test('rows a page moves keep the selection the page read once; each mounted move still restores it', () => {
    let reads = 0;
    const start = { isConnected: true }, end = { isConnected: true }, restored = [];
    const selection = {
        get rangeCount() { reads += 1; return 1; },
        getRangeAt: () => ({ startContainer: start, startOffset: 1, endContainer: end, endOffset: 3 }),
        removeAllRanges() {},
        addRange(range) { restored.push([range.start, range.end]); },
    };
    const typing = makeNode('typing');
    const timeline = makeTimeline([makeNode('t9', 9), typing]);
    timeline.ownerDocument = { activeElement: null, getSelection: () => selection,
        createRange: () => ({ setStart(node, offset) { this.start = [node, offset]; }, setEnd(node, offset) { this.end = [node, offset]; } }) };
    const kept = { active: null, caret: null, selection, ranges: [[start, 1, end, 3]] };
    for (const [id, ts] of [['t1', 1], ['t2', 2], ['t3', 3]]) {
        const moving = makeNode(id, ts);
        moving.isConnected = true;  // mounted elsewhere in the feed: a move
        insertTimelineNode(timeline, moving, typing, kept);
    }
    assert.deepEqual(ids(timeline), ['t1', 't2', 't3', 't9', 'typing']);
    assert.equal(reads, 0, 'no selection read per move');
    assert.equal(restored.length, 3, 'every move gives the selection back');
    assert.deepEqual(restored[2], [[start, 1], [end, 3]]);
    const alone = makeNode('t4', 4);
    alone.isConnected = true;
    insertTimelineNode(timeline, alone, typing);
    assert.equal(reads, 1, 'a move outside a page reads the selection itself');
});

test('moving an adopted bubble preserves the anchor and focus of its backward selection', () => {
    const timeline = makeTimeline([makeNode('other', 2), makeNode('adopted', 3)]);
    const bubble = timeline.children[1], words = { isConnected: true };
    const selection = { rangeCount: 1, anchorNode: words, anchorOffset: 6, focusNode: words, focusOffset: 2,
        getRangeAt: () => ({ startContainer: words, startOffset: 2, endContainer: words, endOffset: 6 }),
        removeAllRanges() { assert.fail('would lose direction'); },
        setBaseAndExtent(...points) { this.restored = points; } };
    timeline.ownerDocument = { getSelection: () => selection };
    bubble.isConnected = true;
    bubble.dataset.ts = '1';
    insertTimelineNode(timeline, bubble);
    assert.deepEqual(ids(timeline), ['adopted', 'other']);
    assert.deepEqual(selection.restored, [words, 6, words, 2]);
});

test('a move with more than one selection range still restores all ranges', () => {
    const other = makeNode('other', 2), bubble = makeNode('adopted', 3);
    const timeline = makeTimeline([other, bubble]);
    const a = { isConnected: true }, b = { isConnected: true }, restored = [];
    const selection = { rangeCount: 2, anchorNode: a, anchorOffset: 4, focusNode: b, focusOffset: 1,
        getRangeAt(index) {
            const text = [a, b][index];
            return { startContainer: text, startOffset: 1, endContainer: text, endOffset: 4 };
        },
        removeAllRanges() { restored.push('clear'); },
        addRange(range) { restored.push([range.start, range.end]); },
        setBaseAndExtent() { assert.fail('would collapse the selection to one range'); } };
    timeline.ownerDocument = { getSelection: () => selection,
        createRange: () => ({ setStart(node, offset) { this.start = [node, offset]; }, setEnd(node, offset) { this.end = [node, offset]; } }) };
    bubble.isConnected = true;
    bubble.dataset.ts = '1';
    insertTimelineNode(timeline, bubble);
    assert.deepEqual(restored, ['clear', [[a, 1], [a, 4]], [[b, 1], [b, 4]]]);
});

test('restamping a mounted node already before its target does not read the selection', () => {
    const mounted = makeNode('unchanged', 1), target = makeNode('target', 2);
    const timeline = makeTimeline([mounted, target]);
    mounted.isConnected = true;
    mounted.nextElementSibling = target;
    timeline.ownerDocument = { getSelection() { assert.fail('no move, no selection read'); } };
    assert.equal(insertTimelineNode(timeline, mounted).before, target);
    assert.deepEqual(ids(timeline), ['unchanged', 'target']);
});

// #5096 third review (1): a card drawn before it had any time stood last; its first time is a move, or a late first
// summary leaves it below what was said after it. A card not drawn yet has nothing to move.
test('a drawn card stamped with its first time reports the move that places it', () => {
    const typing = makeNode('typing');
    const card = makeNode('card');
    const timeline = makeTimeline([makeNode('later', 5), card, typing]);
    card.isConnected = true;
    assert.equal(anchorCard({ root: card }, 2, false), true, 'its first time moves it');
    insertTimelineNode(timeline, card, typing);
    assert.deepEqual(ids(timeline), ['card', 'later', 'typing']);
    assert.equal(anchorCard({ root: makeNode('loose') }, 2, false), false, 'an undrawn card only takes the time');
});

// #5096 third review (6): placing a mounted node again (a replay of an earlier episode shows its work's card) never
// swaps it with an exact tie: ties keep arrival order. A node that sorts earlier than a row above it still moves.
test('placing a mounted node again keeps its slot among exact ties', () => {
    const typing = makeNode('typing');
    const timeline = makeTimeline([typing]);
    const card = makeNode('card', 1), message = makeNode('message', 1);
    insertTimelineNode(timeline, card, typing);
    insertTimelineNode(timeline, message, typing);
    insertTimelineNode(timeline, card, typing);
    assert.deepEqual(ids(timeline), ['card', 'message', 'typing'], 'a replay does not flip it below the tie');
    insertTimelineNode(timeline, message, typing);
    assert.deepEqual(ids(timeline), ['card', 'message', 'typing'], 'nor the tie above it');
    insertTimelineNode(timeline, makeNode('first', 0), typing);
    insertTimelineNode(timeline, makeNode('last', 9), typing);
    message.dataset.ts = '3';
    card.dataset.ts = '2';
    insertTimelineNode(timeline, card, typing);
    assert.deepEqual(ids(timeline), ['first', 'card', 'message', 'last', 'typing'], 'a new time still in order stays');
    card.dataset.ts = '4';
    insertTimelineNode(timeline, card, typing);
    assert.deepEqual(ids(timeline), ['first', 'message', 'card', 'last', 'typing'], 'a row below now sorting above it moves it');
});
