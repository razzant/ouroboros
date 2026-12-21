// Timeline placement keys are shared by the canonical feed and the saved text preview.
// This leaf must not import UI or network modules: connection bootstrap reads the preview.

/** Convert a raw source timestamp to sortable epoch milliseconds. */
export function rawTimestampEpoch(raw) {
    if (raw == null || raw === '') return NaN;
    const epoch = typeof raw === 'number' ? raw : Date.parse(String(raw));
    return Number.isFinite(epoch) ? epoch : NaN;
}

/** Epoch seconds as a row's own coordinate: an ISO instant with its microsecond tail. As a fractional millisecond it
 *  would sort after every row of its millisecond (`compareTimelineTime` reads whole milliseconds, then the tail). */
export function epochIso(sec) {
    const [whole, tail] = Number(sec).toFixed(6).split('.');
    return `${new Date(whole * 1000).toISOString().slice(0, 19)}.${tail}Z`;
}

export function timelineTime(raw) {
    if (raw && typeof raw === 'object') {  // a placed node's own stamp (`nodePlace`): epoch ms and its normalized tail
        const ts = raw.ts == null || raw.ts === '' ? NaN : Number(raw.ts);
        return { ts, tsTail: Number.isFinite(ts) ? String(raw.tsTail || '') : '' };
    }
    const ts = rawTimestampEpoch(raw);
    const tsTail = typeof raw === 'string'
        ? (/:\d{2}\.\d{3}(\d+)(?:Z|[+-]\d{2}:?\d{2})?$/i.exec(raw.trim())?.[1] || '').replace(/0+$/, '') : '';
    return { ts, tsTail };
}

// Keep data-ts in milliseconds for elapsed time and labels. Normalized decimal tails compare lexically;
// a missing tail (including an older cached timestamp) means no precision past the stored millisecond.
const compareTail = (a = '', b = '') => a === b ? 0 : a > b ? 1 : -1;
function compareTimelineTime(a, b) {
    if (a?.ts == null || a.ts === '' || b?.ts == null || b.ts === '') return NaN;
    const delta = Number(a.ts) - Number(b.ts);
    return delta === 0 ? compareTail(a.tsTail, b.tsTail) : delta;
}

export function compareHistoryPosition(left, right) {
    if (!left || !right) return 0;
    const stream = String(left.source || '').localeCompare(String(right.source || ''));
    return stream || Number(left.offset) - Number(right.offset);
}

const positionOf = row => row.historySource ? { source: row.historySource, offset: row.historyOffset } : null;
const position = row => row.historyLater ? null : positionOf(row);

/** Where a placed node stands, whole, for another card to take (`anchorCard`'s `raw` and `at`): its time to the decimal
 *  tail and its own row's position, never a millisecond alone, which would sort it above rows of its own millisecond. */
export function nodePlace(node) {
    const dataset = node?.dataset || {};
    return { time: { ts: dataset.ts, tsTail: dataset.tsTail || '' }, at: position(dataset) };
}

/** Untimed rows do not compare; exact ties with no comparable position retain arrival order. */
export function compareTimelineOrder(a, b) {
    const time = compareTimelineTime(a, b);
    return time === 0 ? compareHistoryPosition(position(a), position(b)) : time;
}

/** The node `node` goes before (null: at the end, above `typing`), or `undefined` where it already stands in order. In Main a
 *  continued card ties with its predecessor (`predecessor`, its sorted coordinate): it stands right after it without a search.
 *  A mounted dated node already in order (nothing above it sorts after it, nothing below it before) keeps its slot: a
 *  replay never swaps it with an exact tie, which retains arrival order. */
export function timelineSlot(messages, node, typing = null, predecessor = null) {
    if (predecessor?.parentNode === messages && compareTimelineOrder(predecessor.dataset, node.dataset) === 0) {
        const next = predecessor.nextElementSibling;
        return next === node ? node.nextElementSibling : next;
    }
    const children = messages.children;
    let seen = false, stays = true;
    for (let index = 0; node?.dataset?.ts && index < children.length; index += 1) {
        const child = children[index];
        if (child === node) { seen = true; continue; }
        if (child === typing) { if (!seen) return null; continue; }
        const order = compareTimelineOrder(child.dataset, node.dataset);
        if (order > 0) return seen && stays ? undefined : child;
        if (seen && order < 0) stays = false;  // a row below it sorts above it
    }
    return seen && stays ? undefined : null;
}

// Anchor mode only moves a node's effective timestamp earlier so replay cannot teleport it downward.
export function stampNodeTimestamp(node, raw, { anchor = false } = {}) {
    if (!node) return false;
    const { ts, tsTail } = timelineTime(raw);
    if (!Number.isFinite(ts)) return false;
    const order = anchor ? compareTimelineTime({ ts, tsTail }, node.dataset) : NaN;
    if (order >= 0) return false;
    if (node.dataset.ts !== String(ts)) node.dataset.ts = String(ts);
    if (tsTail) node.dataset.tsTail = tsTail;
    else delete node.dataset.tsTail;
    return order < 0;
}

/** A card stands at its earliest row, whose time and physical position (`at`) are one coordinate: a row moves both or neither,
 * and an earlier time no row gives leaves no position to compare. The position of a later row only names a page that holds
 * the card (`historyLater`; chat_history_reveal.js departure). In Main a continued work's card also stands beside its earlier
 * episode's node (`predecessor`, read by `timelineSlot`). A proven Project episode start (`raw.exact`) replaces a
 * frame coordinate in either direction; an old position is still useful to locate the page, not to sort at that start.
 * Returns whether the card's place moved. */
export function anchorCard(record, raw, at, predecessor) {
    const tied = Boolean(predecessor) && record.episodeAnchor !== predecessor;
    if (tied) record.episodeAnchor = predecessor;
    const { dataset } = record.root, { ts, tsTail } = timelineTime(raw);
    if (!Number.isFinite(ts)) return tied;
    const order = compareTimelineTime({ ts, tsTail }, dataset), exact = raw?.exact === true;
    const moves = exact ? order !== 0 : !(order >= 0);  // or the card's first time
    const known = positionOf(dataset), own = position(dataset), before = at && (!known || compareHistoryPosition(at, known) < 0);
    const takes = at && (moves || (order === 0 ? !own || before : !own && before));
    if (moves) stampNodeTimestamp(record.root, raw);
    if (takes) Object.assign(dataset, { historySource: at.source, historyOffset: String(at.offset) });
    if (takes ? !exact && order > 0 : moves && known) dataset.historyLater = '1';
    else if (takes) delete dataset.historyLater;
    record.historyPosition = position(dataset);
    // A first time is a move for a drawn card (it stood last, undated) or one a row places.
    return tied || (moves ? Boolean(order < 0 || at || record.root.isConnected) : Boolean(takes && order === 0));
}

// This document's causal order: history reads versus live bubble revisions, and state dispatch versus Main's look.
// Wall-clock ties prove neither sequence; a later revision or look cannot borrow an earlier read's proof.
let revisionOrderClock = 0;
export function nextRevisionOrder() { return ++revisionOrderClock; }
