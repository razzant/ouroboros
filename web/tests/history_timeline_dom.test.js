import assert from 'node:assert/strict';
import test from 'node:test';
import { bindLiveCardTimeline, buildTimelineItemHtml, selectionInside } from '../modules/chat_activity.js';
import { createLiveCardTimelineRenderer, createTimelineAnchors, timelineScroll, updateLiveTimelineItem } from '../modules/chat_render_batch.js';
import { copiedAnswer, historyNodeIsHeld, historyStamps, mergeHistoricalTimelineItem } from '../modules/chat_history_replay.js';
import { lineReplyFields } from '../modules/chat_row_placement.js';
import { createChatStatus } from '../modules/chat_status.js';
import { delegatedLineView, reconcileDelegatedItems } from '../modules/delegated_activity.js';
import { batch, measure } from '../modules/layout_batch.js';
import { createRemoteSessions } from '../modules/remote_sessions.js';
import { readLineFull } from '../modules/settled_card.js';
import { notifyRetainedSelectionReleased } from '../modules/selection_lifecycle.js';
import { createTaskMaps } from '../modules/task_map.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';
import { drawn } from './helpers/shared_parts.js';

// A real tree (including text nodes), with explicit removal effects on focus.
// The injected renderer builds JSON trees so this fixture needs no HTML parser.
class Node {
    constructor(doc, [name, attrs = {}, content = []]) {
        this.ownerDocument = doc;
        this.nodeName = name;
        this.nodeType = name === '#text' ? 3 : 1;
        this.attrs = { ...attrs };
        this.nodeValue = this.nodeType === 3 ? content : null;
        this.childNodes = this.nodeType === 3 ? [] : content.map((item) => new Node(doc, item));
        this.childNodes.forEach((child) => { child.parentNode = this; });
        this.parentNode = null;
        this.scrollTop = 0;
        this.clientHeight = 30;
    }
    get children() { return this.childNodes.filter((child) => child.nodeType === 1); }
    get firstElementChild() { return this.children[0]; }
    get lastElementChild() { return this.children.at(-1); }
    get lastChild() { return this.childNodes.at(-1); }
    get attributes() { return Object.entries(this.attrs).map(([name, value]) => ({ name, value })); }
    get dataset() { return { liveLineKey: this.attrs['data-live-line-key'], expanded: this.attrs['data-expanded'],
        rowAddress: this.attrs['data-row-address'], pendingRow: this.attrs['data-pending-row'] }; }
    get isConnected() { return this === this.ownerDocument.root || Boolean(this.parentNode?.isConnected); }
    get scrollHeight() { return this.children.length * 20; }
    // The fixture's geometry: a timeline is a scroll box and each of its lines 20px tall unless a test gives another
    // height (`heights`, by line key), drawn at its index less than the box's scroll top.
    getBoundingClientRect() {
        const parent = this.parentNode, line = parent && parent.children.includes(this);
        // The header of a Notes line starts at the same top unless the test supplies an inset.
        if (parent && parent.parentNode === this.ownerDocument.root) return parent.getBoundingClientRect();
        const height = line ? heights.get(this.dataset.liveLineKey) || 20 : this.clientHeight;
        const top = (line ? parent.children.indexOf(this) * 20 : 0) - (parent?.scrollTop || 0);
        return { top, bottom: top + height, height, left: 0, right: 600, width: 600 };
    }
    hasAttribute(name) { return name in this.attrs; }
    getAttribute(name) { return this.attrs[name] ?? null; }
    setAttribute(name, value) { this.attrs[name] = value; }
    removeAttribute(name) { delete this.attrs[name]; }
    contains(node) { return node === this || this.childNodes.some((child) => child.contains(node)); }
    focus() { this.ownerDocument.activeElement = this; }
    tuple() { return [this.nodeName, this.attrs, this.nodeType === 3 ? this.nodeValue : this.childNodes.map((child) => child.tuple())]; }
    get outerHTML() { return this.nodeType === 1 ? JSON.stringify(this.tuple()) : undefined; }
    set innerHTML(value) { this.childNodes = [new Node(this.ownerDocument, JSON.parse(value))]; this.childNodes[0].parentNode = this; }
    appendChild(node) { return this.insertBefore(node, null); }
    insertBefore(node, next) {
        node.remove();
        const index = this.childNodes.indexOf(next);
        this.childNodes.splice(index < 0 ? this.childNodes.length : index, 0, node);
        node.parentNode = this;
        return node;
    }
    replaceChild(next, current) { this.insertBefore(next, current); current.remove(); }
    remove() {
        if (!this.parentNode) return;
        if (this.contains(this.ownerDocument.activeElement)) this.ownerDocument.activeElement = null;
        this.parentNode.childNodes.splice(this.parentNode.childNodes.indexOf(this), 1);
        this.parentNode = null;
    }
    querySelector(selector) {
        const key = selector.match(/data-live-line-key="([^"]+)"/)?.[1];
        return key ? this.children.find((child) => child.dataset.liveLineKey === key) : null;
    }
}

const text = (value) => ['#text', {}, value];
const heights = new Map();
function rendererFixture(options = {}) {
    const doc = Object.assign(new EventTarget(), { activeElement: null, createElement: (name) => new Node(doc, [name]) });
    const timelineEl = new Node(doc, ['DIV']);
    doc.root = timelineEl;
    const record = { timelineEl, root: { dataset: { expanded: '1' } }, expandedLineKeys: new Set(), items: [] };
    const build = (item) => JSON.stringify(['DIV', { 'data-live-line-key': item.lineKey,
        ...(item.replyAddress && { 'data-row-address': item.replyAddress }),
        ...(item.pendingRow && { 'data-pending-row': item.pendingRow }),
        'data-expanded': record.expandedLineKeys.has(item.lineKey) ? '1' : '0' }, [
        ['DIV', { role: 'button', 'aria-expanded': String(record.expandedLineKeys.has(item.lineKey)) }, [
            ['SPAN', { class: 'title' }, [text(item.title || item.lineKey)]],
            ['SPAN', { class: 'time' }, [text(item.ts || '')]],
        ]],
        ['DIV', { class: 'body' }, [['P', {}, [text(item.body || 'Long narration')]]]],
    ]]);
    const renderer = createLiveCardTimelineRenderer({ withStableViewport: (fn) => fn(), buildTimelineItemHtml: (item, record) => { options.whileBuilding?.(item); return build(item, record); }, ...options });
    return { doc, record, ...renderer };
}

test('the retained timeline node reports both directions of a Reply identity change after its patch', () => {
    const old = 'row:1@2026-12-21T04:00:00Z#111111111111';
    const next = 'row:1@2026-12-21T04:01:00Z#222222222222';
    const changed = [];
    const f = rendererFixture({ addressed: node => changed.push([node, node.dataset.rowAddress || node.dataset.pendingRow]) });
    const item = { lineKey: 'service-stop:launch-a', title: 'Service stop', replyAddress: old };
    f.record.items.push(item);
    f.renderLiveCardTimeline(f.record);
    const [shown] = f.record.timelineEl.children;
    Object.assign(item, { replyAddress: '', pendingRow: 'pending:retry' });
    f.patchTimelineItemAt(item, f.record);
    Object.assign(item, { replyAddress: next, pendingRow: '' });
    f.renderLiveCardTimeline(f.record);
    assert.equal(f.record.timelineEl.firstElementChild, shown);
    assert.deepEqual(changed.map(([node, target]) => [node === shown, target]), [[true, 'pending:retry'], [true, next]]);
});

for (const kind of ['receipt', 'lifecycle', 'terminal', 'activity']) {
test(`a live ${kind} retains its physical page and exact row through canonical adoption`, () => {
    const evolving = kind !== 'activity';
    const prefix = { receipt: 'cardrow|', lifecycle: 'subagent-lifecycle:', terminal: 'task_done|', activity: 'progress:' }[kind];
    const summary = id => ({ headline: 'PR #7 merge: merged', body: 'Exact merge evidence. '.repeat(20),
        phase: 'done', dedupeKey: `${prefix}${id}`,
        ...(kind === 'receipt' ? { cardRowRevision: 3 } : {}), terminal: kind === 'terminal' });
    const row = offset => ({ history_id: `chat:${offset}`,
        history_position: { source: 'chat', offset }, ts: '2026-09-12T12:00:00Z' });
    const live = rendererFixture();
    for (const id of ['other-receipt', 'receipt']) updateLiveTimelineItem(live.record, summary(id), {
        ts: '12:00', rawTs: row(41).ts, syntheticKey: summary(id).dedupeKey,
        headline: summary(id).headline, inPlaceByKey: true,
    });
    const item = live.record.items[1], liveKey = item.lineKey;
    // Component-only line disclosure state: production receipts expose card
    // expansion, which the backend/browser regression exercises separately.
    live.record.expandedLineKeys.add(liveKey);
    live.renderLiveCardTimeline(live.record);

    // Real renderer nodes, with deterministic feed geometry. A cold row changes
    // both its DOM key and offset; an identical neighbour must not be restored.
    const box = (top, height) => ({ top, bottom: top + height, left: 0, right: 600, width: 600, height });
    const mount = (f, lineTops) => {
        const messages = new Node(f.doc, ['DIV']);
        const card = new Node(f.doc, ['DIV']);
        f.doc.root = messages;
        messages.appendChild(card); card.appendChild(f.record.timelineEl);
        messages.scrollTop = 200;
        messages.getBoundingClientRect = () => box(0, 400);
        // Node's dataset is synthesized from attributes; task identity belongs
        // to the card fixture, while the actual line datasets stay rendered.
        Object.defineProperty(card, 'dataset', { value: { taskId: 'owner', expanded: '1' } });
        card.classList = { contains: value => value === 'chat-live-card' };
        card.matches = () => false;
        card.getBoundingClientRect = () => box(-messages.scrollTop, 1200);
        card.getClientRects = () => [card.getBoundingClientRect()];
        card.querySelectorAll = selector => (String(selector).split(',').some(s => s.trim() === '.chat-live-line') ? f.record.timelineEl.children : []);
        f.record.timelineEl.querySelectorAll = selector => selector === '.chat-live-line' ? f.record.timelineEl.children : [];
        card.parentElement = messages;
        f.record.timelineEl.parentElement = card;
        for (const [index, line] of f.record.timelineEl.children.entries()) {
            line.parentElement = f.record.timelineEl;
            line.classList = { contains: value => value === 'chat-live-line' };
            line.matches = selector => selector === '.chat-live-line';
            line.closest = selector => selector === '.chat-live-card' ? card : null;
            line.getBoundingClientRect = () => box(lineTops[index] - messages.scrollTop, 80);
            line.getClientRects = () => [line.getBoundingClientRect()];
        }
        f.record.root = card; f.record.groupId = 'owner';
        const anchors = createTimelineAnchors({ messagesDiv: messages,
            liveCardRecords: new Map([['owner', f.record]]) });
        return { messages, card, anchors };
    };
    const mounted = mount(live, [100, 220]);
    const beforeReplay = mounted.anchors.serializeTimelineAnchor();

    const mountedLine = live.record.timelineEl.lastElementChild;
    const mountedHeader = mountedLine.firstElementChild;
    mountedHeader.focus();
    assert.equal(mergeHistoricalTimelineItem(live.record, summary('receipt'), row(41), '12:00'), true);
    live.renderLiveCardTimeline(live.record);
    assert.equal(live.record.items[1], item);
    assert.equal(item.lineKey, liveKey);
    assert.equal(item[evolving ? 'sourceHistoryId' : 'historyId'], 'chat:41');
    assert.equal(item[evolving ? 'historyId' : 'sourceHistoryId'], undefined, 'immutable and evolving source identities remain distinct');
    assert.equal(live.record.timelineEl.lastElementChild, mountedLine);
    assert.equal(live.doc.activeElement, mountedHeader);
    const saved = mounted.anchors.serializeTimelineAnchor();
    assert.equal(saved.lineExpanded, true);
    assert.equal(saved.offset, 20);
    assert.equal(saved.lineHistoryId, evolving ? '' : 'chat:41');
    assert.equal(saved.historyId, 'chat:41', 'the nested line must supply its own physical page, not a card-wide source');
    mounted.card.remove();

    // A rebuilt card (fresh DOM keys) finds the saved line by its row identity.
    const cold = rendererFixture();
    cold.record.groupId = 'owner';
    for (const [id, offset] of [['other-receipt', 40], ['receipt', 41]]) {
        mergeHistoricalTimelineItem(cold.record, summary(id), row(offset), '12:00');
    }
    cold.renderLiveCardTimeline(cold.record);
    const coldItem = cold.record.items[1];
    assert.notEqual(coldItem.lineKey, liveKey);
    assert.equal(coldItem[evolving ? 'sourceHistoryId' : 'historyId'], 'chat:41');
    const reopened = mount(cold, [280, 320]);
    assert.equal(reopened.anchors.restoreVisibleTimelineAnchor(saved, { exact: true }), true);
    assert.equal(reopened.messages.scrollTop, 300);
    assert.equal(cold.record.timelineEl.lastElementChild.getBoundingClientRect().top, saved.offset);
    assert.equal(reopened.anchors.serializeTimelineAnchor().historyId, 'chat:41');
    assert.equal(reopened.anchors.serializeTimelineAnchor().lineLifecycleKey, evolving ? `${prefix}receipt` : '');
    assert.equal(beforeReplay.lineLifecycleKey, evolving ? `${prefix}receipt` : '');
    assert.equal(saved.lineLifecycleKey, evolving ? `${prefix}receipt` : '');
});
}

test('older rows and timestamp patches preserve the mounted row, focused header and selected body', () => {
    const f = rendererFixture();
    f.record.items = [{ lineKey: 'newer', ts: '12:00' }];
    assert.equal(f.renderLiveCardTimeline(f.record), true);
    const row = f.record.timelineEl.firstElementChild;
    const [header, body] = row.children;
    const title = header.firstElementChild;
    const selectedText = body.firstElementChild.firstElementChild || body.firstElementChild.childNodes[0];
    header.focus();
    f.record.expandedLineKeys.add('newer');
    f.record.items.unshift({ lineKey: 'older' });
    f.record.items[1].ts = '12:01';
    assert.equal(f.renderLiveCardTimeline(f.record), true);
    assert.equal(f.record.timelineEl.children[1], row);
    assert.equal(row.firstElementChild, header);
    assert.equal(header.firstElementChild, title);
    assert.equal(row.children[1], body);
    assert.equal(body.contains(selectedText), true);
    assert.equal(f.doc.activeElement, header);
    assert.equal(header.getAttribute('aria-expanded'), 'true');
    assert.equal(f.renderLiveCardTimeline(f.record), false);
});

test('patching a timestamp keeps DOM additions made by markdown enhancement', () => {
    const f = rendererFixture();
    const item = { lineKey: 'one', ts: '12:00' };
    f.record.items = [item];
    f.appendTimelineItem(item, f.record);
    const row = f.record.timelineEl.firstElementChild;
    const body = row.children[1];
    const copy = new Node(f.doc, ['BUTTON', { 'aria-label': 'Copy' }, [text('Copy')]]);
    body.appendChild(copy);
    copy.focus();
    item.ts = '12:01';
    assert.equal(f.patchLastTimelineItem(item, f.record), true);
    assert.equal(body.lastElementChild, copy);
    assert.equal(f.doc.activeElement, copy);
    assert.equal(f.patchTimelineItemAt(item, f.record), false);
});

test('keyed reorder preserves header identity and restores focus; removed keys leave the timeline', () => {
    const f = rendererFixture();
    const a = { lineKey: 'a' }, b = { lineKey: 'b' };
    f.record.items = [a, b];
    f.renderLiveCardTimeline(f.record);
    const second = f.record.timelineEl.children[1];
    const header = second.firstElementChild;
    header.focus();
    f.record.items = [b, a];
    f.renderLiveCardTimeline(f.record);
    assert.equal(f.record.timelineEl.firstElementChild, second);
    assert.equal(f.doc.activeElement, header);
    f.record.items = [b];
    f.renderLiveCardTimeline(f.record);
    assert.equal(f.record.timelineEl.children.length, 1);
    assert.equal(f.doc.activeElement, header);
});

test('collapsed subagent defers DOM writes and reconciles when opened', () => {
    const f = rendererFixture();
    f.record.isSubagent = true;
    f.record.root.dataset.expanded = '0';
    f.record.items = [{ lineKey: 'one' }];
    assert.equal(f.renderLiveCardTimeline(f.record), false);
    assert.equal(f.record._timelineDirty, true);
    f.record.root.dataset.expanded = '1';
    assert.equal(f.renderLiveCardTimeline(f.record), true);
    assert.equal(f.record._timelineDirty, false);
});

// A delegated row as the card draws it: its words over a source link, or its folded slot.
const delegatedRow = (item) => {
    const view = item.activity && delegatedLineView(item);
    const attrs = { 'data-live-line-key': item.lineKey };
    if (view?.hidden) return JSON.stringify(['DIV', { ...attrs, hidden: '' }]);
    const said = view?.parts.map(part => part.text + (part.answer && !part.answer.folded ? ' (open)' : '')).join('');
    const count = view?.technical?.count;
    const shown = said ? said + (count ? `×${count}` : '') : item.headline;
    return JSON.stringify(['DIV', attrs, [['P', {}, [text(shown)]], ['A', {}, [text('Read source')]]]]);
};
for (const hold of ['selection', 'focus', 'retained selection']) {
test(`an older delegated fragment leaves the mounted completion under ${hold} until release`, async t => {
    const words = 'Exact completed words';
    let renders = 0, retained = null;
    const f = rendererFixture({ retainedRanges: () => retained, buildTimelineItemHtml(item) {
        renders += 1;
        return delegatedRow(item);
    } });
    const feed = new EventTarget();
    feed.ownerDocument = f.doc;
    t.after(f.bindHeldTimelines(feed, () => true));
    const add = (offset, op, after, through, text) => mergeHistoricalTimelineItem(f.record, {
        activity: { run_id: 'run-1', after_seq: after, through_seq: through,
            source: { kind: 'run_events', read_through: through, events: through - after },
            parts: [{ kind: 'message', actor: 'claude/a01', seq: after + 1, last_seq: through,
                text, delta: op === 'fragment', speech: { key: 'utterance', op } }] },
        phase: 'working', headline: 'Speech', dedupeKey: `delegated:run-1:${after}-${through}`,
    }, { history_id: `progress:${offset}`, history_position: { source: 'progress', offset },
        ts: `2026-12-15T00:00:0${offset}Z` }, '12:00');
    add(2, 'complete', 1, 2, words);
    f.renderLiveCardTimeline(f.record);
    const completed = f.record.items[0], painted = delegatedLineView(completed);
    const line = f.record.timelineEl.firstElementChild;
    const [paragraph, source] = line.children, leaf = paragraph.childNodes[0];
    let held = hold === 'selection';
    f.doc.getSelection = () => held ? { isCollapsed: false, rangeCount: 1,
        getRangeAt: () => ({ startContainer: leaf, endContainer: leaf, startOffset: 0, endOffset: 5,
            intersectsNode: node => node.contains(leaf) }) } : null;
    if (hold === 'focus') source.focus();
    if (hold === 'retained selection') {
        retained = [[leaf, 0, leaf, 5]];
        f.doc.createRange = () => ({ setStart() {}, setEnd() {}, collapsed: false,
            intersectsNode: node => node.contains(leaf) });
    }

    add(1, 'fragment', 0, 1, 'Draft');
    f.renderLiveCardTimeline(f.record);
    assert.equal(leaf.isConnected, true, 'the old completion is still mounted and readable');
    assert.equal(line.hasAttribute('hidden'), false);
    assert.equal(line.firstElementChild, paragraph);
    if (hold === 'focus') assert.equal(f.doc.activeElement, source);
    assert.deepEqual(f.record.items.map(row => row.historyId), ['progress:1', 'progress:2'], 'both source rows were admitted');
    reconcileDelegatedItems(f.record); // another reader can ask for the projection without painting it
    assert.equal(delegatedLineView(completed), painted, 'source readers see the same painted projection');
    const shown = () => f.record.timelineEl.children.filter(node => !node.hasAttribute('hidden'));
    assert.deepEqual(shown(), [line], 'the same utterance is not shown at both positions');
    f.record.items.push({ lineKey: 'ordinary', headline: 'Unrelated note' });
    f.renderLiveCardTimeline(f.record);
    const ordinary = f.record.timelineEl.lastElementChild;
    assert.equal(ordinary.dataset.liveLineKey, 'ordinary', 'a hold does not freeze the whole card');
    const beforeRetry = renders;
    const released = () => hold === 'retained selection' ? notifyRetainedSelectionReleased(f.doc)
        : (hold === 'focus' ? feed : f.doc).dispatchEvent(new Event(hold === 'focus' ? 'focusout' : 'selectionchange'));
    released();
    await Promise.resolve();
    assert.equal(renders, beforeRetry, 'events while the line is still held do not start another reconciliation');

    held = false;
    retained = null;
    f.doc.activeElement = null;
    released();
    await Promise.resolve();
    assert.equal(leaf.isConnected, false, 'release permits the pending remap without adding another source');
    assert.equal(line.hasAttribute('hidden'), true);
    assert.equal(shown().length, 2);
    assert.equal(shown()[0].firstElementChild.childNodes[0].nodeValue, words);
    assert.equal(shown()[1], ordinary);
    assert.equal(renders, beforeRetry + 3, 'one reconciliation visits the two physical rows and the ordinary note');
    released();
    await Promise.resolve();
    assert.equal(renders, beforeRetry + 3, 'a later release cannot repaint an already settled remap');
});
}

// One live frame of a run, drawn as chat.js draws it, or a page of its history, and the words its rows show.
function liveRun(f) {
    const { record } = f;
    const summarize = (parts, technical, from) => {
        const through = (parts.at(-1)?.[3]?.last_seq ?? parts.at(-1)?.[0] ?? from - 1) + technical;
        return { phase: 'working', headline: 'Count', dedupeKey: `delegated:run-1:${from}`, activity: { run_id: 'run-1',
            after_seq: from - 1, through_seq: through, source: { kind: 'run_events', read_through: through, events: through - from + 1 },
            parts: parts.map(([seq, words, speech, typed]) => ({ kind: 'message', actor: 'claude/a01', text: words, seq, last_seq: seq, speech, ...typed })),
            ...(technical && { technical: { count: 1, labels: [['Edit', 1]], seqs: [[through, through]] } }) } };
    };
    const hear = (parts, technical = 0, from = parts[0][0]) => {
        const summary = summarize(parts, technical, from);
        const { timelineUpdate } = updateLiveTimelineItem(record, summary,
            { ts: '12:00', rawTs: `2026-12-15T00:00:0${from}Z`, syntheticKey: summary.dedupeKey, headline: summary.headline });
        if (timelineUpdate === 'render') f.renderLiveCardTimeline(record);
        else f.appendTimelineItem(record.items.at(-1), record);
    };
    const page = (offset, parts, technical = 0, from = parts[0][0]) => {
        mergeHistoricalTimelineItem(record, summarize(parts, technical, from), { history_id: `progress:${offset}`,
            history_position: { source: 'progress', offset }, ts: `2026-12-15T00:00:0${offset}Z` }, '12:00');
        f.renderLiveCardTimeline(record);
    };
    // A page leaves with the rows it drew: a folded slot bears no address and stays for the next paint.
    const leave = (offset) => {
        const { lineKey } = record.items.find(item => item.historyId === `progress:${offset}`);
        record.timelineEl.children.find(node => node.dataset.liveLineKey === lineKey && !node.hasAttribute('hidden'))?.remove();
        record.items = record.items.filter(item => item.lineKey !== lineKey);
        f.renderLiveCardTimeline(record);
    };
    // A helper's closed card draws nothing until it opens.
    const closed = (arrive) => {
        [record.isSubagent, record.root.dataset.expanded] = [true, '0'];
        arrive();
        record.root.dataset.expanded = '1';
        f.renderLiveCardTimeline(record);
    };
    const shown = () => record.timelineEl.children.filter(node => !node.hasAttribute('hidden'))
        .map(node => node.firstElementChild.childNodes[0].nodeValue);
    const together = (arrive) => f.replayTimelines(arrive, () => {}), project = () => reconcileDelegatedItems(record);
    return { hear, page, leave, closed, together, project, shown };
}

// Live, the text that joins two drafts (`speech.joined`) changes rows the reader may hold: it takes the words of the second
// one's row, or completes the first one's in the frame that brings the second. A page back from hiding draws its frames at once.
for (const hold of ['', 'selection', 'focus', 'retained selection']) {
for (const [change, { count = 0, own = false, kept = false }] of [["takes the second one's row", {}],
    ["takes the second one's row with its count", { count: 1 }], ["completes the first one's row", { own: true }],
    ["completes the first one's row, drawn with a later frame", { own: true, kept: true }]]) {
test(`a live text joining two drafts ${change}${hold && `, held by ${hold}, once it is let go; what follows it shows at once`}`, async t => {
    let retained = null, selected = null;
    const f = rendererFixture({ retainedRanges: () => retained, buildTimelineItemHtml: delegatedRow });
    const feed = Object.assign(new EventTarget(), { ownerDocument: f.doc });
    t.after(f.bindHeldTimelines(feed, () => true));
    const { record } = f, { hear, shown } = liveRun(f);
    const second = [2, ' Part two.', { key: 'two', op: 'fragment' }];
    hear([[1, 'Part one.', { key: 'one', op: 'fragment' }]]);
    if (!own) hear([second], count);
    const line = record.timelineEl.lastElementChild, [paragraph, source] = line.children, leaf = paragraph.childNodes[0];
    const before = shown(), words = leaf.nodeValue;
    f.doc.getSelection = () => selected;
    f.doc.createRange = () => ({ setStart() {}, setEnd() {}, collapsed: false, intersectsNode: node => node.contains(leaf) });
    if (hold === 'selection') selected = { isCollapsed: false, rangeCount: 1, getRangeAt: () => ({ startContainer: leaf,
        endContainer: leaf, startOffset: 0, endOffset: 5, intersectsNode: node => node.contains(leaf) }) };
    if (hold === 'retained selection') retained = [[leaf, 0, leaf, 5]];
    if (hold === 'focus') source.focus();

    const arrive = () => {
        hear([...(own ? [second] : []), [4, 'Part one. Part two.', { key: 'one', op: 'complete', joined: ['one', 'two'] }]]);
        for (const [seq, piece] of [[5, 'Rea'], [6, 'ding'], [7, ' on.']]) hear([[seq, piece, { key: 'three', op: 'fragment' }]]);
        hear([[8, 'Bash failed.', undefined, { kind: 'problem', label: 'Bash' }]]);
        hear([[9, 'Done.', undefined, { final: true }]]);
    };
    if (kept) f.replayTimelines(arrive, () => {});
    else arrive();
    const later = ['Reading on.', 'Bash failed.', 'Done.'], joined = ['Part one. Part two.', ...(count ? ['Count'] : []), ...later];
    assert.deepEqual(shown(), hold ? [...before, ...later] : joined, 'a held row keeps its words, said nowhere else meanwhile');
    if (!hold) return;
    assert.deepEqual([leaf.isConnected, leaf.nodeValue, f.doc.activeElement], [true, words, hold === 'focus' ? source : null]);

    selected = retained = f.doc.activeElement = null;
    if (hold === 'retained selection') notifyRetainedSelectionReleased(f.doc);
    else (hold === 'focus' ? feed : f.doc).dispatchEvent(new Event(hold === 'focus' ? 'focusout' : 'selectionchange'));
    await Promise.resolve();
    assert.deepEqual(shown(), joined, 'let go, the rows read as if nobody had held them');
    assert.equal(line.hasAttribute('hidden'), !count && !own);
});
}
}

test('a row said while another is held goes on changing until the reader holds it too', () => {
    let selected = null;
    const f = rendererFixture({ buildTimelineItemHtml: delegatedRow }), { hear, shown } = liveRun(f);
    f.doc.getSelection = () => selected;
    hear([[1, 'One.', { key: 'one', op: 'fragment' }]]);
    hear([[2, ' Two.', { key: 'two', op: 'fragment' }]]);
    f.record.timelineEl.lastElementChild.lastElementChild.focus();
    hear([[3, 'One. Two.', { key: 'one', op: 'complete', joined: ['one', 'two'] }]]);
    hear([[4, 'Thr', { key: 'three', op: 'fragment' }]]);
    hear([[5, 'ee.', { key: 'three', op: 'fragment' }], [6, ' Four.', { key: 'four', op: 'fragment' }]]);
    assert.deepEqual(shown(), ['One.', ' Two.', 'Three.', ' Four.']);
    const leaf = f.record.timelineEl.children[3].firstElementChild.childNodes[0];
    selected = { isCollapsed: false, rangeCount: 1, getRangeAt: () => ({ startContainer: leaf, endContainer: leaf,
        startOffset: 0, endOffset: 5, intersectsNode: node => node.contains(leaf) }) };
    hear([[7, 'Three. Four.', { key: 'three', op: 'complete', joined: ['three', 'four'] }]]);
    hear([[8, 'Five.', { key: 'five', op: 'fragment' }]]);
    assert.deepEqual([leaf.isConnected, ...shown()], [true, 'One.', ' Two.', 'Three.', ' Four.', 'Five.']);

    selected = f.doc.activeElement = null;
    f.renderLiveCardTimeline(f.record);
    assert.deepEqual(shown(), ['One. Two.', 'Three. Four.', 'Five.']);
});

// The reader holds `A B `, the text that joined a draft of an older page, while C begins the next reply. The older page and
// what the run says then change no row he has seen: what a row shows leaves it for another only once the held one is let go.
const piece = (seq, words, key, typed) => [seq, words, { key, op: 'fragment' }, typed];
const joins = (seq, words, ...keys) => [seq, words, { key: keys[0], op: 'complete', joined: keys }];
const codex = { actor: 'codex/a01' };
const selectionOf = (nodes) => ({ isCollapsed: false, rangeCount: 1, removeAllRanges() {}, addRange() {}, getRangeAt: () => ({
    startContainer: nodes[0], endContainer: nodes.at(-1), startOffset: 0, endOffset: 1,
    intersectsNode: node => nodes.some(line => line.contains(node) || node.contains(line)) }) });
// The same arrivals beside a held row (focused, or a list of rows selected) and with nobody holding one, then that row let go.
const underHold = (draw, row, arrive, held, free) => {
    for (const hold of [true, false]) {
        const f = rendererFixture({ buildTimelineItemHtml: delegatedRow }), run = liveRun(f);
        let selected = null;
        f.doc.getSelection = () => selected;
        f.doc.createRange = () => ({ setStart() {}, setEnd() {} });
        draw(run);
        const lines = f.record.timelineEl.children;
        if (hold && Array.isArray(row)) selected = selectionOf(row.map(index => lines[index]));
        else if (hold) lines[row].lastElementChild.focus();
        arrive(run);
        assert.deepEqual(run.shown(), hold ? held : free);
        f.doc.activeElement = selected = null;
        f.renderLiveCardTimeline(f.record);
        assert.deepEqual(run.shown(), free, 'let go, the rows read as if nobody had held them');
    }
};
for (const [name, { first = () => {}, then, held, free }] of Object.entries({
    'words said since stay when a text joins them to held ones': {
        then({ hear }) { hear([piece(5, 'D ', 'd')]); hear([joins(6, 'C D ', 'c', 'd')]); },
        held: ['A B ', 'C ', 'D '], free: ['A B ', 'C D '] },
    'words said since stay when a text joins them to held ones, though others in their row begin alike': {
        then({ hear }) { hear([piece(5, 'D ', 'd'), piece(6, 'D too ', 'g', codex)]); hear([joins(7, 'C D ', 'c', 'd')]); },
        held: ['A B ', 'C ', 'D D too '], free: ['A B ', 'C D ', 'D too '] },
    'words that first come with the text joining them to held ones wait': {
        then({ hear }) { hear([piece(5, 'D ', 'd'), joins(6, 'C D ', 'c', 'd')]); },
        held: ['A B ', 'C '], free: ['A B ', 'C D '] },
    'the reply after a held one goes on growing': {
        then({ hear }) { hear([piece(5, 'D ', 'c'), piece(6, 'Rea', 'e')]); hear([piece(7, 'ding', 'e')]); hear([piece(8, ' on.', 'e')]); },
        held: ['A B ', 'C ', 'Reading on.'], free: ['A B ', 'C D ', 'Reading on.'] },
    'words said since stay when a lost frame comes back before them': {
        then({ hear }) { hear([piece(6, 'E ', 'c')]); hear([piece(5, 'D ', 'c')]); },
        held: ['A B ', 'C ', 'E '], free: ['A B ', 'C D E '] },
    'words said since stay when another reader projects the frame that takes them before the paint': {
        then({ hear, together, project }) { hear([piece(6, 'E ', 'c')]); together(() => { hear([piece(5, 'D ', 'c')]); project(); }); },
        held: ['A B ', 'C ', 'E '], free: ['A B ', 'C D E '] },
    'a draft said since settles to its whole text at once, and waits with one that corrects it': {
        then({ hear }) {
            for (const [seq, draft, whole] of [[5, 'D ', 'D'], [7, 'E ', 'F']]) {
                hear([piece(seq, draft, draft)]);
                hear([[seq + 1, whole, { key: draft, op: 'complete' }]]);
            }
        },
        held: ['A B ', 'C ', 'D', 'E '], free: ['A B ', 'C ', 'D', 'F'] },
    'a count said since stays when the held row before it gives its words away': {
        first({ hear }) { hear([piece(5, 'D ', 'd')], 1); },
        then({ hear }) { hear([], 1, 7); hear([joins(8, 'C D ', 'c', 'd')]); },
        held: ['A B ', 'C ', 'D ×1', 'Count'], free: ['A B ', 'C D ', 'Count'] },
    'a cut preview said since stays whole when an older read of its beginning waits': {
        then({ hear, page }) {
            hear([piece(5, 'D E F…', 'd', { last_seq: 7, cuts: [[6, 2], [7, 4]], truncated: true })]);
            page(2, [piece(5, 'D E ', 'd', { last_seq: 6, cuts: [[6, 2]] })]);
        },
        held: ['A B ', 'C ', 'D E F…'], free: ['A B ', 'D E ', 'C ', 'F…'] },
    // The space read alone beside D shows nothing yet: what it begins later takes neither D's place in the row nor the count's.
    'words said since stay when a text joins them to held ones and a space beside them begins another': {
        then({ hear }) {
            hear([piece(5, 'D ', 'd'), piece(6, ' ', 'f', codex)]);
            hear([joins(7, 'C D ', 'c', 'd'), piece(8, 'FF', 'f', codex)]);
        },
        held: ['A B ', 'C ', 'D '], free: ['A B ', 'C D ', ' FF'] },
    'words said since stay when a lost frame comes back with the text a space beside them begins': {
        then({ hear, together }) {
            hear([piece(6, 'D ', 'c'), piece(7, ' ', 'f')]);
            together(() => { hear([piece(5, 'X ', 'c')]); hear([piece(8, 'F ', 'f')]); });
        },
        held: ['A B ', 'C ', 'D '], free: ['A B ', 'C X D ', ' F '] },
    'a count said since stays when a page that says it first comes with the text a space beside it begins': {
        then({ hear, page, together }) {
            hear([piece(5, 'D ', 'd'), piece(6, ' ', 'f')], 1);
            together(() => { page(4, [], 1, 7); hear([piece(8, 'F ', 'f')]); });
        },
        held: ['A B ', 'C ', 'D ×1'], free: ['A B ', 'C ', 'Count', 'D  F '] },
    'an answer said since stays open when a page brings an earlier message of its author': {
        then({ hear, page }) { hear([[6, 'Done.', undefined, { ...codex, final: true }]]); page(5, [[5, 'Note.', undefined, codex]]); },
        held: ['A B ', 'C ', 'Done. (open)'], free: ['A B ', 'C ', 'Note.', 'Done.'] },
})) {
test(`beside a held row ${name}`, () => underHold((run) => {
    run.hear([piece(2, 'B ', 'b')]);
    run.hear([joins(3, 'A B ', 'a', 'b')]);
    run.hear([piece(4, 'C ', 'c')]);
    first(run);
}, 0, (run) => { run.page(1, [piece(1, 'A ', 'a')]); then(run); }, held, free));
}

// A plain frame projects the rows before their paint. An earlier piece of a draft, lost live and back since, gives its words to
// the new row: the held one may only grow, and what stood beside it is what the last paint drew, also when several frames come at once.
const twoDrafts = ({ hear }) => { hear([piece(1, 'A ', 'a')]); hear([piece(4, 'D ', 'd')]); };
test('a held row grows with its draft and keeps its words when an earlier piece comes back', () => {
    underHold(twoDrafts, 1, ({ hear }) => hear([piece(5, 'E ', 'd')]), ['A ', 'D E '], ['A ', 'D E ']);
    underHold(twoDrafts, 1, ({ hear }) => hear([piece(3, 'C ', 'd')]), ['A ', 'D '], ['A ', 'C D ']);
});

test('frames drawn together leave the rows beside a held one as they were drawn', () => underHold(twoDrafts, 0,
    ({ hear, together }) => together(() => { hear([piece(3, 'C ', 'd')]); hear([joins(5, 'A C D ', 'a', 'd')]); }),
    ['A ', 'D '], ['A C D ']));

test('an older page whose text says the held words again waits, though the run said that text later', () => {
    const f = rendererFixture({ buildTimelineItemHtml: delegatedRow }), { page, shown } = liveRun(f);
    f.doc.getSelection = () => null;
    page(9, [piece(1, 'A ', 'a')]);  // a frame lost live, delivered again at the run's end
    f.record.timelineEl.firstElementChild.lastElementChild.focus();
    page(2, [piece(2, 'B ', 'b'), joins(3, 'A B ', 'a', 'b')]);
    assert.deepEqual(shown(), ['A ']);
    f.doc.activeElement = null;
    f.renderLiveCardTimeline(f.record);
    assert.deepEqual(shown(), ['A B ']);
});

// Pages leave and come back beside a held row. What stands frozen still shows the words of a page that left.
const twoTexts = ({ page }) => {
    page(2, [piece(2, 'B ', 'b')]);
    page(3, [joins(3, 'A B ', 'a', 'b')]);
    page(5, [piece(5, 'C ', 'c')]);
    page(6, [piece(6, 'D ', 'd')]);
    page(7, [joins(7, 'C D ', 'c', 'd')]);
};
const older = ({ page }) => page(1, [piece(1, 'A ', 'a')]), back = ({ page }) => page(6, [piece(6, 'D ', 'd')]);
test('a page back beside a held row waits while a row still shows its words, though the page that joined them is away', () =>
    underHold(twoTexts, 0, (run) => { older(run); run.leave(7); run.leave(6); back(run); }, ['A B ', 'C D '], ['A B ', 'C ', 'D ']));

// In a closed card a folded slot outlives its page, and the page back finds it under its own key, yet nothing has drawn that row.
for (const [order, rows, arrive, held, free = held] of [
    ['after an older page', [0], (run) => { older(run); run.closed(() => { run.leave(6); back(run); }); }, ['A B ', 'C D ']],
    ['before an older page', [0], (run) => run.closed(() => { run.leave(6); back(run); older(run); }), ['A B ', 'C D ']],
    ['without the page that joined it, before a live frame and an older page', [0], (run) => run.closed(() => {
        run.leave(7); run.leave(6); back(run); run.hear([piece(8, 'E ', 'e')]); older(run);
    }), ['A B ', 'C D ', 'E '], ['A B ', 'C ', 'D ', 'E ']],
    ['under a selection across its slot', [2, 3, 4], (run) => run.closed(() => { run.leave(6); back(run); }), ['A B ', 'C D ']],
    ['under a selection across its slot, before a live frame', [2, 3, 4], (run) => run.closed(() => {
        run.leave(6); back(run); run.hear([piece(8, 'E ', 'e')]);
    }), ['A B ', 'C D ', 'E ']],
]) test(`a page back in a closed card ${order} says no words twice when the card opens`, () => underHold(twoTexts, rows, arrive, held, free));

// The child's own answer takes the report off the host's line, and gives it back when it leaves with its page
// (chat_history_replay.js shownLine). The card draws both together.
for (const hold of ['', 'toggle', 'selection', 'focus', 'retained selection']) {
test(`the host's copy of a report leaves when the answer joins it and returns when it goes${hold && `, under ${hold}`}`, async t => {
    let retained = null;
    const f = rendererFixture({ retainedRanges: () => retained, buildTimelineItemHtml(item, record) {
        const open = record.expandedLineKeys.has(item.lineKey);
        const words = !open ? 'Closed' : copiedAnswer(item, record) ? 'Trace' : item.said || 'Report';
        return JSON.stringify(['DIV', { 'data-live-line-key': item.lineKey, 'data-expanded': open ? '1' : '0' }, [
            ['DIV', { role: 'button' }, [text(item.lineKey)]],
            ['DIV', { class: 'body' }, [['P', {}, [text(words)]], ['A', {}, [text('Read source')]]]]]]);
    } });
    const feed = new EventTarget();
    feed.ownerDocument = f.doc;
    t.after(f.bindHeldTimelines(feed, () => true));
    const { record } = f, notice = { lineKey: 'notice', report: { copied: '1:final' } }, answer = { lineKey: 'answer', finalKey: '1:final' };
    record.isSubagent = true;
    record.items.push(notice);
    record.expandedLineKeys.add('notice');
    f.appendTimelineItem(notice, record);
    const line = record.timelineEl.firstElementChild, [toggle, body] = line.children, [paragraph, source] = body.children;
    const leaf = paragraph.childNodes[0], held = ['selection', 'focus', 'retained selection'].includes(hold);
    let selecting = false;
    f.doc.getSelection = () => selecting ? { isCollapsed: false, rangeCount: 1,
        getRangeAt: () => ({ startContainer: leaf, endContainer: leaf, startOffset: 0, endOffset: 5,
            intersectsNode: node => node.contains(leaf) }) } : null;
    f.doc.createRange = () => ({ setStart() {}, setEnd() {}, collapsed: false, intersectsNode: node => node.contains(leaf) });
    const take = () => {
        selecting = hold === 'selection';
        if (hold === 'retained selection') retained = [[leaf, 0, leaf, 5]];
        if (hold === 'toggle') toggle.focus();
        if (hold === 'focus') source.focus();
    };
    const letGo = async () => {
        selecting = false;
        retained = f.doc.activeElement = null;
        if (hold === 'retained selection') notifyRetainedSelectionReleased(f.doc);
        else (hold === 'focus' ? feed : f.doc).dispatchEvent(new Event(hold === 'focus' ? 'focusout' : 'selectionchange'));
        await Promise.resolve();
    };
    const shown = () => record.timelineEl.children.map(node => node.children[1].firstElementChild.childNodes[0].nodeValue);

    take();
    record.items.push(answer);
    f.appendTimelineItem(answer, record);
    assert.deepEqual(shown(), [held ? 'Report' : 'Trace', 'Report'], 'the answer opens where its copy was open');
    assert.equal(record.timelineEl.firstElementChild, line);
    if (hold === 'toggle') assert.equal(f.doc.activeElement, toggle, 'the row in focus is no hold on its body');
    if (hold === 'focus') assert.equal(f.doc.activeElement, source);
    assert.equal(leaf.isConnected, true);
    await letGo();
    assert.deepEqual(shown(), ['Trace', 'Report'], 'once let go, the report is said once');
    assert.equal(record.timelineEl.firstElementChild, line);

    // Without the answer the notice says the report again: words the reader holds in it wait for that until they are let go.
    take();
    record.items.pop();
    f.renderLiveCardTimeline(record);
    assert.deepEqual(shown(), [held ? 'Trace' : 'Report']);
    if (hold === 'toggle') assert.equal(f.doc.activeElement, toggle);
    if (hold === 'focus') assert.equal(f.doc.activeElement, source);
    notice.said = 'Newer report';
    f.patchTimelineItemAt(notice, record);
    assert.deepEqual(shown(), [held ? 'Trace' : 'Newer report'], 'another frame of the notice waits too');
    assert.equal(leaf.isConnected, true);
    await letGo();
    assert.deepEqual(shown(), ['Newer report'], 'let go, the notice says what is true now');
    assert.equal(record.timelineEl.firstElementChild, line);

    // Gone and back while its words are held, the answer leaves nothing owed; with it, once more only it says the report.
    record.items.push(answer);
    f.appendTimelineItem(answer, record);
    assert.deepEqual(shown(), ['Trace', 'Report']);
    take();
    record.items.pop();
    f.renderLiveCardTimeline(record);
    record.items.push(answer);
    f.appendTimelineItem(answer, record);
    assert.deepEqual(shown(), ['Trace', 'Report']);
    await letGo();
    assert.deepEqual(shown(), ['Trace', 'Report']);
    assert.equal(record.timelineEl.firstElementChild, line);
});
}

test('the reader\'s own press closes a notice row whose copy a selection still holds', () => {
    const f = rendererFixture({ buildTimelineItemHtml(item, record) {
        const open = record.expandedLineKeys.has(item.lineKey);
        return JSON.stringify(['DIV', { 'data-live-line-key': item.lineKey, 'data-expanded': open ? '1' : '0' }, [
            ['DIV', { role: 'button' }, [text('row')]], ['DIV', {}, [text(!open ? 'Done' : copiedAnswer(item, record) ? 'Trace' : 'Report')]]]]);
    } });
    const { record } = f;
    record.isSubagent = true;
    record.items.push({ lineKey: 'notice', report: { copied: '1:final' } });
    record.expandedLineKeys.add('notice');
    f.renderLiveCardTimeline(record);
    const line = record.timelineEl.firstElementChild, leaf = line.lastElementChild.childNodes[0];
    f.doc.getSelection = () => ({ isCollapsed: false, rangeCount: 1, getRangeAt: () => ({ startContainer: leaf, endContainer: leaf,
        startOffset: 0, endOffset: 3, intersectsNode: node => node.contains(leaf) }) });
    record.items.push({ lineKey: 'answer', finalKey: '1:final' });
    f.renderLiveCardTimeline(record);
    assert.equal(line.lastElementChild.childNodes[0].nodeValue, 'Report', 'the selected words stay');
    record.expandedLineKeys.delete('notice');
    f.renderLiveCardTimeline(record);
    assert.deepEqual([line.dataset.expanded, line.lastElementChild.childNodes[0].nodeValue], ['0', 'Done']);
});

test('timeline markup uses a selectable accessible header and exact history attribution', (t) => {
    const prior = globalThis.document;
    globalThis.document = { createElement: () => ({ textContent: '', get innerHTML() { return this.textContent; } }) };
    t.after(() => { globalThis.document = prior; });
    const html = buildTimelineItemHtml({ lineKey: 'one', historyId: 'source"1', phase: 'working', headline: '## Title\nNarration', fullHeadline: 'Full title', body: '## Body\nDetails' }, { expandedLineKeys: new Set(), groupId: 'task' });
    const row = drawn(html);
    const toggle = row.querySelector('[data-live-line-toggle]');
    assert.ok(toggle?.matches('div[role="button"][tabindex="0"]'));
    assert.equal(row.querySelector('button'), null);
    assert.equal(row.querySelector('[data-live-line-read]'), null);
    assert.match(html, /data-history-id="source&quot;1"/);
    assert.match(html, /aria-controls="chat-live-line-body-task-one"/);
    assert.match(html, /Title<\/strong><br>/);
    assert.match(html, /Body<\/strong><br>/);
    // An evolving line is released with its current source row, so visibility
    // protection must see it; that row may render elsewhere, so it is a locator.
    const receipt = buildTimelineItemHtml({ lineKey: 'terminal-receipt', dedupeKey: 'cardrow|merge-receipt:r',
        sourceHistoryId: 'progress:9', phase: 'result', headline: 'PR #7 merge: merged' }, { expandedLineKeys: new Set(), groupId: 'task' });
    assert.match(receipt, /data-source-history-id="progress:9"/);
    assert.doesNotMatch(receipt, /data-history-id/);
    const live = buildTimelineItemHtml({ lineKey: 'live', phase: 'working', headline: 'Live only' }, { expandedLineKeys: new Set(), groupId: 'task' });
    assert.doesNotMatch(live, /history-id/);
});

test('a refused child detail keeps recovered words and names only the outstanding visible parts', async t => {
    const reads = [];
    let response = { ok: false, json: async () => ({ error: 'Reader unavailable' }) };
    const { prior } = installDom(async url => { reads.push(url); return response; });
    t.after(() => restoreDom(prior));
    const report = { attempt: 1, copied: '1:final', result: 'Cut result', trace: 'Cut trace', error: 'Cut error',
        resultCut: true, traceCut: true, errorCut: true };
    const item = { report, lineKey: 'notice', fullRef: 'helper', headline: 'Stopped', truncated: true,
        fullBody: 'Cut result\n\nCut trace\n\nCut error', bodyFormat: 'text', fetchedParts: { trace: 'Complete trace' } };
    const answer = { finalKey: report.copied };
    const record = { items: [item, answer], expandedLineKeys: new Set([item.lineKey]) };
    const render = () => buildTimelineItemHtml(item, record);
    await readLineFull(item, () => assert.fail('a refused response has no report'));
    const refused = render();
    assert.match(refused, /Complete trace[\s\S]*Cut error[\s\S]*The full error details are unavailable\./);
    assert.doesNotMatch(refused, /saved report|full trace is unavailable|full result is unavailable|Reader unavailable/);
    assert.match(refused, /data-live-line-read="notice">Show full/);

    record.items.pop();  // after the author's page is released, the notice owes its result as well
    response = { ok: true, json: async () => ({ task_id: 'helper', task_attempt: 2 }) };
    await readLineFull(item, () => assert.fail('another attempt has no matching report'));
    const unpaired = render();
    assert.match(unpaired, /Cut result[\s\S]*Complete trace[\s\S]*The full result is unavailable\. The full error details are unavailable\./);
    assert.doesNotMatch(unpaired, /saved report|full trace is unavailable/);
    assert.deepEqual(reads, ['/api/tasks/helper', '/api/tasks/helper']);
});

test('a pending System note owns a row before save and keeps the pressed node through keyed confirmation', t => {
    const { prior } = installDom();
    t.after(() => restoreDom(prior));
    const ts = '2026-12-20T12:00:00Z', source = '1@' + ts;
    const frame = { role: 'system', is_progress: true, narration: false, system_type: 'owner_pause_notice',
        pending_row: `pending:progress:${source}#${'f'.repeat(64)}` };
    const address = `row:${source}#123456789abc`;
    const attrs = item => {
        const html = buildTimelineItemHtml({ ...item, headline: 'Review is finishing' }, { groupId: 'task', expandedLineKeys: new Set() });
        return Object.fromEntries([...html.matchAll(/(data-work-reply-row|data-pending-row|data-row-address)="([^"]+)"/g)]
            .map(([, key, value]) => [key, value]));
    };
    const f = rendererFixture({ buildTimelineItemHtml(item) {
        return JSON.stringify(['DIV', { ...attrs(item), 'data-live-line-key': item.lineKey }, [['DIV', {}, [text('Review is finishing')]]]]);
    } });
    const pending = lineReplyFields(frame);
    assert.deepEqual(attrs(pending), { 'data-work-reply-row': 'system', 'data-pending-row': frame.pending_row });
    for (const synthetic of [{ lifecycle_virtual: true }, { lifecycle: { kind: 'skill' } }, { origin_projected: true },
        { delegated_activity: { run_id: 'run' } }, { narration: true }, { system_type: 'subagent_terminal_notice' }]) {
        assert.deepEqual(attrs(lineReplyFields({ ...frame, row_address: address, ...synthetic })), {});
    }
    const item = { ...pending, lineKey: 'pause' };
    f.record.items.push(item);
    f.renderLiveCardTimeline(f.record);
    const mounted = f.record.timelineEl.firstElementChild, head = mounted.firstElementChild;
    mounted.setAttribute('data-row-menu-open', '1');
    head.focus();
    Object.assign(item, lineReplyFields({ ...frame, row_address: address, stored_history_id: 'progress:12' }));
    f.patchTimelineItemAt(item, f.record);
    assert.equal(f.record.timelineEl.firstElementChild, mounted);
    assert.equal(f.doc.activeElement, head);
    assert.equal(mounted.getAttribute('data-row-menu-open'), '1');
    assert.equal(mounted.getAttribute('data-row-address'), address);
    assert.equal(mounted.getAttribute('data-work-reply-row'), 'system');
    assert.equal(mounted.hasAttribute('data-pending-row'), false);
});

test('ported menus and gestures hold only their exact tile, beside focus and selection', () => {
    const ownerDocument = { activeElement: null };
    const wrapper = { isConnected: true, dataset: { rowMenuOpen: '1', rowPress: 'lift' }, ownerDocument, contains: () => true };
    const tile = { isConnected: true, ownerDocument, dataset: {}, parentElement: wrapper, contains: node => node === tile };
    assert.equal(historyNodeIsHeld(wrapper, null), true);
    assert.equal(historyNodeIsHeld(tile, null), false, 'the shared wrapper holds no sibling tile');
    for (const [key, value] of [['rowMenuOpen', '1'], ['rowPress', 'hold'], ['rowPress', 'lift'], ['rowSwipe', 'drag']]) {
        tile.dataset = { [key]: value };
        assert.equal(historyNodeIsHeld(tile, null), true, key);
    }
    tile.dataset = { rowPress: 'release', rowSwipe: 'settle' };
    assert.equal(historyNodeIsHeld(tile, null), false);
    ownerDocument.activeElement = tile;
    assert.equal(historyNodeIsHeld(tile, null), true);
    ownerDocument.activeElement = null;
    const selected = { isCollapsed: false, rangeCount: 1, getRangeAt: () => ({ intersectsNode: node => node === tile }) };
    assert.equal(historyNodeIsHeld(tile, selected), true);
});

test('history stamps pair each row and source-only locator with its node', () => {
    const row = { dataset: { historyId: 'progress:4' } }, terminal = { dataset: { sourceHistoryId: 'progress:4' } };
    const root = { querySelectorAll: selector => ({ '[data-history-id]': [row], '[data-source-history-id]': [terminal] })[selector] };
    assert.deepEqual(historyStamps(root), [['progress:4', row], ['progress:4', terminal]]);
});

test('reused team boxes schedule their map from actual direct children without querying descendants', t => {
    const { prior, mount, frames } = installDom();
    const root = document.createElement('article'), timelineEl = document.createElement('div');
    mount.appendChild(root);
    root.appendChild(timelineEl);
    const record = { groupId: 'root', root, timelineEl };
    const maps = createTaskMaps({ records: new Map([['root', record]]) });
    t.after(() => { maps.dispose(); restoreDom(prior); });
    const box = maps.container(record);
    const wrapped = document.createElement('div'), card = document.createElement('article');
    card.classList.add('chat-live-card', 'subagent');
    wrapped.appendChild(card);
    box.appendChild(wrapped);
    const findAll = box.querySelectorAll.bind(box);
    let descendantQueries = 0, popupQueries = 0;
    box.querySelectorAll = (selector) => {
        // The fixture contains no open popup. Its hold check is not a child-card lookup.
        if (selector === '[aria-haspopup][aria-expanded="true"]') { popupQueries++; return []; }
        descendantQueries++;
        return findAll(selector);
    };

    maps.container(record);
    assert.equal(frames.size, 0, 'nested markup is not its own child card');
    box.appendChild(card);
    for (let i = 0; i < 15; i++) maps.container(record);
    assert.equal(frames.size, 1, 'a direct child queues one paint');
    assert.equal(descendantQueries, 0, 'finding child cards does not search the subtree');
    assert.ok(popupQueries <= 1, `reusing a pending frame does not recheck the popup per row (saw ${popupQueries})`);
});

test('selection crossing a header is protected even with both endpoints outside', () => {
    const el = { contains: () => false };
    assert.equal(selectionInside(el, { isCollapsed: false, rangeCount: 1, getRangeAt: () => ({ intersectsNode: (node) => node === el }) }), true);
});

test('delegated header activation respects selection, nested controls and one keyboard activation', (t) => {
    const prior = globalThis.document;
    globalThis.document = {
        createElement: () => ({
            textContent: '', value: '',
            get innerHTML() { return this.textContent; },
            set innerHTML(value) { this.value = String(value ?? ''); },
        }),
    };
    t.after(() => { globalThis.document = prior; });
    const html = buildTimelineItemHtml({
        lineKey: 'one', phase: 'working', headline: 'See [ref](#ref)', body: 'Details', fullBody: 'Full details',
        truncated: true, fullRef: 'helper', report: { result: 'Cut', resultCut: true },
    }, { expandedLineKeys: new Set(['one']), groupId: 'task' });
    const owner = drawn(html);
    const doc = owner.ownerDocument;
    const line = owner.querySelector('.chat-live-line.expandable');
    const header = line.querySelector('[data-live-line-toggle="one"]');
    const words = header.querySelector('.chat-live-line-expand-label');
    const link = header.querySelector('a');
    assert.ok(link);
    const copyBtn = line.appendChild(doc.createElement('button'));
    copyBtn.setAttribute('data-live-line-copy', 'one');
    const copyWords = copyBtn.appendChild(doc.createElement('span'));
    const readBtn = line.querySelector('[data-live-line-read="one"]');
    const seen = [];
    bindLiveCardTimeline(owner, (key, _event, read) => seen.push([key, Boolean(read)]));
    let stopped = 0, prevented = 0;
    const makeEvent = (extra = {}) => ({
        ...extra,
        stopPropagation() { stopped += 1; this.stopped = true; },
        preventDefault() { prevented += 1; this.defaultPrevented = true; },
    });
    doc.selection = { isCollapsed: false, anchorNode: words };
    words.emit('click', makeEvent());
    assert.equal(seen.length, 0);
    doc.selection = null;
    words.emit('click', makeEvent());
    header.emit('keydown', makeEvent({ key: 'Enter' }));
    header.emit('keydown', makeEvent({ key: ' ' }));
    header.emit('keydown', makeEvent({ key: ' ', repeat: true }));
    assert.deepEqual(seen, [['one', false], ['one', false], ['one', false]]);
    assert.deepEqual([stopped, prevented], [4, 3]);
    link.emit('click', makeEvent());
    link.emit('keydown', makeEvent({ key: 'Enter' }));
    copyWords.emit('click', makeEvent());
    assert.equal(seen.length, 3);
    assert.deepEqual([stopped, prevented], [4, 3]);
    readBtn.emit('click', makeEvent());
    assert.deepEqual(seen.at(-1), ['one', true]);
    assert.deepEqual([stopped, prevented], [5, 3]);
});

test('a line disclosure or late full output keeps a pinned timeline where it is; a new newest line is followed', () => {
    const f = rendererFixture();
    f.record.items = [{ lineKey: 'one' }, { lineKey: 'two' }];
    f.renderLiveCardTimeline(f.record);
    assert.equal(f.record.timelineEl.scrollTop, 40, 'a fresh timeline opens at its newest line');
    f.record.timelineEl.scrollTop = 10; // still within the pinned band
    f.record.expandedLineKeys.add('one');
    assert.equal(f.renderLiveCardTimeline(f.record), true);
    assert.equal(f.record.timelineEl.scrollTop, 10, 'expanding the line being read does not scroll it away');
    f.record.items[0].body = 'The fetched full output';
    assert.equal(f.renderLiveCardTimeline(f.record), true);
    assert.equal(f.record.timelineEl.scrollTop, 10);
    f.record.items.push({ lineKey: 'three' });
    f.renderLiveCardTimeline(f.record);
    assert.equal(f.record.timelineEl.scrollTop, 60, 'a new newest line is followed');
});

test('an open timeline keeps the line it shows when older lines arrive before it or earlier lines are released', () => {
    const f = rendererFixture({ whileBuilding: item => { if (grow && item.lineKey === 'line-22') heights.set('line-22', 60); } }), el = f.record.timelineEl;
    const lines = (from, to) => Array.from({ length: to - from }, (_, index) => ({ lineKey: `line-${from + index}` }));
    const shown = timeline => timeline.children.find(line => line.getBoundingClientRect().bottom > 1)?.dataset.liveLineKey;
    let layouts = 0, grow = false;
    const lay = node => { const rect = node.getBoundingClientRect.bind(node); node.getBoundingClientRect = () => { layouts++; return rect(); }; };
    const render = record => { layouts = 0; f.renderLiveCardTimeline(record); };
    f.record.items = lines(0, 40);
    render(f.record);
    assert.equal(el.scrollTop, 800, 'a fresh timeline opens at its newest line');
    lay(el); el.children.forEach(lay);
    el.scrollTop = 410; // the lower half of line-20
    assert.equal(shown(el), 'line-20');
    // #5517 delivers a helper's Notes in portions: the next older portion lands before the line being read.
    f.record.items = [...lines(40, 45), ...f.record.items];
    render(f.record);
    const reads = layouts;
    assert.deepEqual([shown(el), el.scrollTop], ['line-20', 510]);
    assert.ok(reads <= 11, `bounded box and line reads, not one per line: ${reads}`);
    el.scrollTop = 530; // the lower half of line-21
    f.record.items.splice(0, 4); // four released lines before it
    render(f.record);
    assert.deepEqual([shown(el), el.scrollTop], ['line-21', 450]);
    // Losing the anchor keeps the old scroll; growing the kept line does not stop the prepend compensation.
    f.record.items.splice(22, 1);
    render(f.record);
    assert.equal(el.scrollTop, 450);
    assert.deepEqual([shown(el), el.scrollTop], ['line-22', 450]);
    f.record.items.unshift({ lineKey: 'older' });
    grow = true;
    render(f.record);
    assert.deepEqual([shown(el), el.scrollTop], ['line-22', 470]);
    heights.set('line-22', 75);
    f.record.items.find(item => item.lineKey === 'line-22').body = 'Expanded in place';
    f.renderLiveCardTimeline(f.record);
    assert.deepEqual([shown(el), el.scrollTop], ['line-22', 470]);
    heights.clear();
});

test('prepending Notes keeps the first line’s text at the same offset when it gains its separator', () => {
    for (const scale of [1, 1.5]) {
        const f = rendererFixture(), el = f.record.timelineEl;
        const box = (top, height, width = 240) => ({ top: top * scale, bottom: (top + height) * scale,
            height: height * scale, width: width * scale });
        const geometry = Node.prototype.getBoundingClientRect;
        // Width holds the wrapped words; only :first-child changes the spacing before these Notes.
        Node.prototype.getBoundingClientRect = function () {
            if (this === el) return box(0, 50);
            const line = this.parentNode === el ? this : this.parentNode?.parentNode === el ? this.parentNode : null;
            if (!line) return geometry.call(this);
            const index = el.children.indexOf(line), inset = index && 11;
            const top = index ? index * 63 - 11 : 0;
            return this === line ? box(top - el.scrollTop, 63 - 11 + inset)
                : box(top + inset - el.scrollTop, 52);
        };
        try {
            el.offsetHeight = el.clientHeight = 50;
            f.record.items = [{ lineKey: 'first' }, { lineKey: 'second' }, { lineKey: 'third' }];
            f.renderLiveCardTimeline(f.record);
            el.scrollTop = 6;
            const first = el.firstElementChild;
            const textTop = first.firstElementChild.getBoundingClientRect().top;
            f.record.items.unshift({ lineKey: 'older' });
            f.renderLiveCardTimeline(f.record);
            assert.equal(el.children[1], first);
            assert.equal(first.firstElementChild.getBoundingClientRect().top, textTop);
            f.record.items.shift();
            f.renderLiveCardTimeline(f.record);
            assert.equal(el.firstElementChild, first);
            assert.equal(first.firstElementChild.getBoundingClientRect().top, textTop);
        } finally { Node.prototype.getBoundingClientRect = geometry; }
    }
});

test('retiring stamps before reconciliation keeps the same visible line at non-unit scale', () => {
    const f = rendererFixture(), el = f.record.timelineEl;
    f.record.items = Array.from({ length: 40 }, (_, i) => ({ lineKey: String(i) }));
    f.renderLiveCardTimeline(f.record);
    el.scrollTop = 410;
    el.offsetHeight = el.clientHeight;
    for (const node of [el, ...el.children]) {
        const rect = node.getBoundingClientRect.bind(node);
        node.getBoundingClientRect = () => {
            const { top, bottom, height } = rect();
            return { top: top * 1.5, bottom: bottom * 1.5, height: height * 1.5 };
        };
    }
    const scroll = timelineScroll(f.record);
    assert.equal(scroll.child.dataset.liveLineKey, '20');
    f.record.items.splice(0, 5);
    el.children.slice(0, 5).forEach(node => node.remove());
    f.renderLiveCardTimeline(f.record, { scroll, retiring: true });
    assert.equal(el.scrollTop, 310);
    assert.equal(timelineScroll(f.record).child, scroll.child);
});

test('a timeline put away while a helper is read in its task\'s place says no scroll of its own', () => {
    const f = rendererFixture(), el = f.record.timelineEl;
    f.record.items = Array.from({ length: 40 }, (_, i) => ({ lineKey: String(i) }));
    f.renderLiveCardTimeline(f.record);
    assert.ok(timelineScroll(f.record));
    el.closest = (selector) => (selector.startsWith('[data-reading-helper]') ? el : null);
    el.getBoundingClientRect = () => assert.fail('measured a box that is not drawn');
    assert.equal(timelineScroll(f.record), null);
});

test('a timeline at its end stays there while older lines land above it, until a new newest line is followed', () => {
    const f = rendererFixture(), el = f.record.timelineEl;
    const lines = (from, to) => Array.from({ length: to - from }, (_, index) => ({ lineKey: `line-${from + index}` }));
    f.record.items = lines(0, 40);
    f.renderLiveCardTimeline(f.record);
    el.scrollTop = 770;
    f.record.items = [...lines(40, 45), ...f.record.items];
    f.renderLiveCardTimeline(f.record);
    assert.deepEqual([el.scrollTop, el.scrollHeight - el.clientHeight], [870, 870]);
    f.record.items.push({ lineKey: 'newest' });
    f.renderLiveCardTimeline(f.record);
    assert.equal(el.scrollTop, 920);
});

test('an expanded history timeline pins after the known remote label wraps the newest heading', async t => {
    const { prior, mount } = installDom();
    t.after(() => restoreDom(prior));
    const root = document.createElement('div'), timelineEl = document.createElement('div');
    root.dataset.expanded = '1';
    mount.appendChild(root);
    root.appendChild(timelineEl);
    const item = (lineKey, run_id) => ({ lineKey, activity: { run_id, gaps: [], utterances: [] } });
    const record = { root, timelineEl, items: [item('earlier', 'remote'), item('local', 'local')] };
    const records = new Map([['work', record]]);
    let reads = 0, workPaints = 0;
    const remote = createRemoteSessions({ page: mount, records, win: null,
        latest: () => ({ computers: { engines: [{ name: 'vps', label: 'build-box' }] } }),
        api: { engineConnections: async () => {
            reads++;
            return { stop_ledger_read: true, this_computer: 'This computer', connections: [], panic: [],
                sessions: [{ run_id: 'remote', invocation_id: 'inv-1', computer: 'vps' }],
                places: [{ run_id: 'remote', computer: 'vps' }, { run_id: 'local', computer: 'local' }] };
        } } });
    t.after(() => remote.destroy());
    const status = createChatStatus({ liveCardRecords: records,
        withStableViewport: write => batch(write, status.updateRoomWork),
        paintRoomWork: () => { workPaints++; remote.update(); } });
    const { renderLiveCardTimeline } = createLiveCardTimelineRenderer({ withStableViewport: write => write(),
        measureTimelinePin: status.measureTimelinePin,
        // Use the delegated header's DOM contract. A figure keeps this fixture parser's root and children together.
        buildTimelineItemHtml: row => `<figure class="chat-live-line" data-live-line-key="${row.lineKey}" data-run-id="${row.activity.run_id}">`
            + '<div class="chat-live-line-head"><span class="chat-live-line-time">12:00</span></div></figure>' });
    timelineEl.clientHeight = 30;
    let top = 0;
    const newestLabel = () => timelineEl.lastElementChild?.querySelector('.remote-run-place');
    Object.defineProperties(timelineEl, {
        scrollHeight: { get: () => timelineEl.children.length * 20 + (newestLabel()?.innerHTML.includes('build-box') ? 18 : 0), set() {} },
        scrollTop: { get: () => top, set: value => { top = Math.max(0, Math.min(value, timelineEl.scrollHeight - 30)); } },
    });
    renderLiveCardTimeline(record);
    remote.update();
    await new Promise(resolve => setImmediate(resolve));
    assert.match(timelineEl.children[0].querySelector('.remote-run-place').innerHTML, /build-box/);
    assert.match(newestLabel().innerHTML, /This computer/);
    timelineEl.scrollTop = timelineEl.scrollHeight;
    workPaints = 0;
    status.withHistoryRoomUpdate(() => status.withHistoryRoomUpdate(() => batch(() => {
        record.items.push(item('newest', 'remote'));
        measure(() => ({ scroll: timelineScroll(record) }), before => renderLiveCardTimeline(record, before));
    }, status.updateRoomWork)));
    assert.match(newestLabel().innerHTML, /build-box/);
    assert.deepEqual([timelineEl.scrollTop, timelineEl.scrollHeight, workPaints, reads], [48, 78, 1, 1]);
});
