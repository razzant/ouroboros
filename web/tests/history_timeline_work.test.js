import assert from 'node:assert/strict';
import test from 'node:test';
import { buildTimelineItemHtml } from '../modules/chat_activity.js';
import { compareHistoryPosition, mergeHistoricalTimelineItem } from '../modules/chat_history_replay.js';
import { captureLiveCardProjection, createLiveCardTimelineRenderer, liveCardProjectionChanged } from '../modules/chat_render_batch.js';
import { applyPayload, CODE_PREFIX } from '../modules/i18n.js';
import { updateLiveCardCount } from '../modules/task_phase_chip.js';
import { Element } from './helpers/card_dom.js';

const stamp = second => new Date(Date.UTC(2026, 11, 15, 0, 0, second)).toISOString();
const row = (id, offset, ts = stamp(Math.floor(offset / 2))) => ({ history_id: id, ts,
    history_position: offset == null ? null : { source: 'chat', offset } });
const add = (record, source) => mergeHistoricalTimelineItem(record,
    { headline: 'Progress', body: 'Preview', fullBody: 'Progress in full.' }, source, '00:00');
const legacySort = (a, b) => {
    const ta = Date.parse(a.sourceTs || ''), tb = Date.parse(b.sourceTs || '');
    return (Number.isFinite(ta) && Number.isFinite(tb) ? ta - tb : 0) || compareHistoryPosition(a.historyPosition, b.historyPosition);
};

test('each history row snapshots its own actions without searching the expanded card subtree', () => {
    let descendantReads = 0;
    const doc = { createElement: tag => new Element(tag, doc) };
    const root = doc.body = doc.createElement('article'), footEl = doc.createElement('div');
    const footEndEl = doc.createElement('div'), timeline = doc.createElement('div');
    root.append(footEl, timeline);
    footEl.appendChild(footEndEl);
    const record = { root, footEl, footEndEl };
    const actions = doc.createElement('div'), nested = doc.createElement('article');
    actions.classList.add('chat-live-actions');
    actions.textContent = 'Child only';
    nested.appendChild(actions);
    timeline.append(...Array.from({ length: 70 }, () => doc.createElement('div')), nested);
    const query = root.querySelector.bind(root);
    root.querySelector = selector => { descendantReads += 1; return query(selector); };

    const before = captureLiveCardProjection(record);
    actions.textContent = 'Nested action changed';
    for (let i = 0; i < 15; i++) {
        assert.equal(liveCardProjectionChanged(before, record), false, 'a descendant does not change its parent');
    }
    const own = doc.createElement('div');
    own.classList.add('chat-live-actions');
    own.textContent = 'Own action';
    footEndEl.appendChild(own);
    assert.equal(liveCardProjectionChanged(before, record), true, 'the own foot still reports a change');
    footEl.remove();
    root.insertBefore(own, timeline);
    assert.equal(liveCardProjectionChanged(before, record), true, 'the legacy shell reads its own direct action');
    assert.equal(descendantReads, 0, 'no per-event read of any retained timeline line');
});

test('repeated progress counts only direct child cards without a scoped subtree query', () => {
    let queries = 0;
    const doc = { createElement: tag => new Element(tag, doc) };
    const root = doc.createElement('article'), subagentsEl = doc.createElement('div'), countEl = doc.createElement('span');
    const card = () => {
        const node = doc.createElement('article');
        node.classList.add('chat-live-card', 'subagent');
        return node;
    };
    const child = card(), grandchild = card(), roster = doc.createElement('nav');
    child.append(...Array.from({ length: 70 }, () => doc.createElement('div')), grandchild);
    child.hidden = true; // a retained child still counts while the map shows another plate
    subagentsEl.append(roster, child);
    subagentsEl.querySelectorAll = () => { queries++; return [child]; };
    const record = { root, subagentsEl, countEl, items: [{}, {}] };

    for (let i = 0; i < 15; i++) updateLiveCardCount(record);
    assert.equal(countEl.textContent, '2 notes · 1 child');
    assert.equal(root.dataset.children, '1');
    child.remove();
    subagentsEl.querySelectorAll = () => { queries++; return []; };
    updateLiveCardCount(record);
    assert.equal(countEl.textContent, '2 notes');
    assert.equal(root.dataset.children, undefined);
    assert.equal(queries, 0);
});

test('mixed or reordered keys retain the legacy immediate timeline order', () => {
    const record = { items: [] };
    const other = [];
    for (const incoming of [row('new', 8), row('tied', 9), row('no-position', null, stamp(4)),
        row('earlier-tie', 1, stamp(4)), row('untimed', 0, ''), row('old', 3)]) {
        const source = { sourceTs: incoming.ts, historyPosition: incoming.history_position, historyId: incoming.history_id };
        other.push(source);
        other.sort(legacySort);
        add(record, incoming);
        assert.deepEqual(record.items.map(item => item.historyId), other.map(item => item.historyId));
    }
    // A placed revision can advance an item's timestamp without sorting. The next insertion must observe that update.
    const corrected = { items: [] }, evolving = { headline: 'Queued', dedupeKey: 'cardrow|status', cardRowRevision: 1 };
    add(corrected, row('old', 0));
    mergeHistoricalTimelineItem(corrected, evolving, row('r1', 2), '00:01');
    add(corrected, row('middle', 4));
    mergeHistoricalTimelineItem(corrected, { ...evolving, cardRowRevision: 2, headline: 'Landed' }, row('r2', 10), '00:05');
    add(corrected, row('next', 6));
    assert.deepEqual(corrected.items.map(item => item.historyId || item.sourceHistoryId), ['old', 'middle', 'next', 'r2']);
});

test('dense history portions parse only new lines; replay and live paints share the memo', (t) => {
    let parses = 0, sorts = 0;
    class TimelineElement extends Element {
        get outerHTML() { return this.serialize(); }
        get innerHTML() { return super.innerHTML; }
        set innerHTML(html) { parses += 1; super.innerHTML = html; }
        get lastElementChild() { return this.children.at(-1); }
        get lastChild() { return this.childNodes.at(-1); }
    }
    const doc = { createElement: tag => new TimelineElement(tag, doc) };
    // The markup builder uses document for text escaping; count only the renderer's actual innerHTML assignments.
    globalThis.document = { createElement: tag => new Element(tag, doc) };
    t.after(() => { delete globalThis.document; });
    const root = doc.body = doc.createElement('main'), timelineEl = doc.createElement('div');
    root.appendChild(timelineEl);
    const record = { groupId: 'work', root, timelineEl, items: [], expandedLineKeys: new Set() };
    Object.defineProperty(record.items, 'sort', { value(compare) { sorts += 1; return Array.prototype.sort.call(this, compare); } });
    const { renderLiveCardTimeline: render, appendTimelineItem: append, patchLastTimelineItem: patchLast,
        patchTimelineItemAt: patchAt } = createLiveCardTimelineRenderer({ withStableViewport: fn => fn(), buildTimelineItemHtml });

    for (let page = 3; page >= 0; page -= 1) {
        for (const k of [3, 2, 1, 0]) { const offset = page * 4 + k; add(record, row(`r${offset}`, offset)); }
        assert.equal(render(record), true);
        assert.equal(parses, (4 - page) * 4, 'only the new rows hit innerHTML');
    }
    assert.equal(sorts, 0, 'no per-row whole-array sorts on comparable saved keys');
    assert.deepEqual(timelineEl.children.map(node => node.dataset.historyId), Array.from({ length: 16 }, (_, index) => `r${index}`));

    const line = timelineEl.lastElementChild, item = record.items.at(-1);
    const toggle = line.querySelector('[data-live-line-toggle]'), body = line.querySelector('.chat-live-line-body');
    const button = doc.createElement('button');
    body.appendChild(button);  // renderer-owned markup is separate from mounted enhancements
    button.focus();
    item.ts = '00:01';
    assert.equal(patchLast(item, record), true);
    assert.equal(body.contains(button), true);
    assert.equal(doc.activeElement, button);
    assert.equal(patchAt(item, record), false);
    assert.equal(parses, 17);

    const live = { ...item, lineKey: 'arriving', historyId: undefined };
    record.items.push(live);
    assert.equal(append(live, record), true);
    assert.equal(render(record), false);
    assert.equal(parses, 18, 'a live append is already known at the replay paint door');

    record.expandedLineKeys.add(item.lineKey);
    assert.equal(patchAt(item, record), true);
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.equal(line.querySelector('.chat-live-line-body').textContent.trim(), 'Progress in full.');
    assert.equal(parses, 19, 'in-place disclosure changes still paint');
    try {
        applyPayload({ language: 'fr', entries: { [`${CODE_PREFIX}chat.live.details`]: { text: 'Détails', provenance: 'owner' } } });
        assert.equal(patchAt(item, record), true);
        assert.equal(line.querySelector('.chat-live-line-expand-label').textContent.trim(), 'Détails');
        assert.equal(line.querySelector('[data-live-line-toggle]'), toggle);
        assert.equal(parses, 20, 'markup must reflect the active dictionary');
    } finally { applyPayload({ language: 'en', english: true, entries: {} }); }
});
