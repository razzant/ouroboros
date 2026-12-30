// One shell-level owner for stale document selection. Content remains selectable.
import { restoreFocusWithoutReveal } from './scroll_fade.js';

const EDITABLE = 'textarea, [contenteditable="true"], input:not([type]), input[type="text"], '
    + 'input[type="search"], input[type="url"], input[type="email"], input[type="tel"], '
    + 'input[type="password"], input[type="number"], input[type="date"]';

function editable(node) {
    if (node?.isContentEditable === true) return true;
    return Boolean(node?.closest?.(EDITABLE));
}

/** Whether what is typed goes to `node`, the focused element: a field, or a frame, whose own fields this page cannot see. */
export const takesTyping = (node) => editable(node) || node?.tagName === 'IFRAME';

/** Asked at a press whose answer may come late; the function it gives says, when it has come, whether the answer may
 *  still take the focus. A field the person has gone to since keeps it: what is typed must not land elsewhere. */
export function focusWaits(doc = globalThis.document) {
    const from = doc?.activeElement;
    return () => doc?.activeElement === from || !takesTyping(doc?.activeElement);
}

/** A room that a closing window still covers can take no focus yet: `land` runs once it is uncovered (room_retire.js
 * `cover`), else at once. */
export function onceUncovered(target, land) {
    const cover = target.closest?.('[data-covered]');
    if (cover) cover.addEventListener('ouro:room-covered', land, { once: true }); else land();
}

function chromeTarget(doc, target) {
    const element = target?.nodeType === 1 ? target : target?.parentElement;
    if (!element) return false;
    if (element.closest?.('button, a, select, summary, label, input')) return true;
    const style = doc.defaultView?.getComputedStyle?.(element);
    return style?.userSelect === 'none' || style?.webkitUserSelect === 'none';
}

function selectedEditable(selection, element) {
    if (!element || !selection) return false;
    const anchor = selection.anchorNode;
    const focus = selection.focusNode;
    return Boolean(anchor && focus && (element.contains?.(anchor) || element === anchor)
        && (element.contains?.(focus) || element === focus));
}

function selectablePoint(doc, event) {
    const x = Number(event?.clientX);
    const y = Number(event?.clientY);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return true;
    const caret = doc.caretRangeFromPoint?.(x, y)
        || (() => {
            const position = doc.caretPositionFromPoint?.(x, y);
            return position ? { startContainer: position.offsetNode } : null;
        })();
    if (!caret) return true;
    return caret.startContainer?.nodeType === 3;
}

function scrollbarPress(target, event) {
    const element = target?.nodeType === 1 ? target : target?.parentElement;
    if (!element) return false;
    const x = Number(event?.offsetX);
    const y = Number(event?.offsetY);
    if (element.scrollHeight > element.clientHeight && Number.isFinite(x) && x >= element.clientWidth) return true;
    if (element.scrollWidth > element.clientWidth && Number.isFinite(y) && y >= element.clientHeight) return true;
    return false;
}

function pointInSelection(selection, event) {
    const x = Number(event?.clientX);
    const y = Number(event?.clientY);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return false;
    for (let index = 0; index < (selection.rangeCount || 0); index += 1) {
        let rects;
        try { rects = selection.getRangeAt(index).getClientRects(); } catch { rects = []; }
        for (const rect of rects || []) {
            if (x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom) return true;
        }
    }
    return false;
}

/** A plain main-button press outside a scrollbar. Touch scrolling and handles remain native, so a touch or a coarse
 * pen is never one: this seam is mouse/pen only. */
export function ordinaryPress(event, doc = globalThis.document) {
    if (event?.isPrimary === false || (event?.button != null && event.button !== 0)) return false;
    if (event?.pointerType === 'touch'
        || (event?.pointerType === 'pen' && doc?.documentElement?.dataset?.pointer === 'coarse')) return false;
    if (event?.shiftKey || event?.ctrlKey || event?.metaKey || event?.altKey) return false;
    return !scrollbarPress(event?.target, event);
}

/** Dismiss stale selection before shell controls cancel native mousedown behavior. `onPress` hears every ordinary
 * press, also one the browser collapses natively: after it no selection kept from before may come back. */
export function bindDocumentSelectionDismissal(doc = globalThis.document, { onPress } = {}) {
    if (!doc?.addEventListener || !doc?.getSelection) return () => {};
    const handler = (event) => {
        // A selection's own action consumes it on click, after this capture listener.
        if (event.target?.closest?.('.chat-reply-selection-action') || !ordinaryPress(event, doc)) return;
        onPress?.();
        const selection = doc.getSelection?.();
        if (!selection || selection.isCollapsed || !selection.rangeCount) return;
        if (editable(doc.activeElement) && selectedEditable(selection, doc.activeElement)) return;
        // Selectable prose keeps native collapse/drag; chrome inside a spanning range clears.
        if (pointInSelection(selection, event) && !chromeTarget(doc, event?.target)
            && selectablePoint(doc, event)) return;
        selection.removeAllRanges?.();
    };
    doc.addEventListener('pointerdown', handler, true);
    return () => doc.removeEventListener?.('pointerdown', handler, true);
}

const RETAINED_SELECTION_RELEASED = 'ouro:retained-selection-released';
export function notifyRetainedSelectionReleased(doc) {
    // Let the shell restore the native range (or finish the pointer press) before resuming writes.
    queueMicrotask(() => doc?.dispatchEvent?.(new Event(RETAINED_SELECTION_RELEASED)));
}

// A focused text control keeps its own caret; Chromium mirrors it into the
// document Selection, so clearing and rebuilding document ranges around a
// timeline move collapses that caret (a typed wait-picker draft lost its
// selection on every reconnect). While such a control is focused, the document
// ranges are that mirror: leave them alone and restore the control's caret.
function textControlCaret(active) {
    const tag = String(active?.tagName || active?.nodeName || '').toUpperCase();
    if (tag !== 'INPUT' && tag !== 'TEXTAREA') return null;
    try {
        const { selectionStart, selectionEnd, selectionDirection } = active;
        if (selectionStart == null || selectionEnd == null) return null;
        return { selectionStart, selectionEnd, selectionDirection: selectionDirection || 'none' };
    } catch {
        return null; // input types without a caret (number, email, ...) throw on read
    }
}

function restoreTextControlCaret(active, caret) {
    if (!caret || typeof active?.setSelectionRange !== 'function') return;
    try {
        active.setSelectionRange(caret.selectionStart, caret.selectionEnd, caret.selectionDirection);
    } catch {
        // The control changed type or lost its value between capture and restore.
    }
}

const selectedRanges = selection => Array.from({ length: selection?.rangeCount || 0 }, (_, i) => selection.getRangeAt(i));

/** The focus, caret and selection a move of mounted nodes would lose, kept to give back after it. Reading the
 * selection lays the page out in Chromium: a write that moves nothing keeps nothing. */
export function keepSelection(doc) {
    const active = doc?.activeElement;
    const caret = textControlCaret(active);
    const selection = caret ? null : doc?.getSelection?.();
    // Sample the native selection once for the whole write. Reading it between card draws forces layout.
    const liveRanges = selectedRanges(selection);
    const ranges = liveRanges.map(range => [range.startContainer, range.startOffset, range.endContainer, range.endOffset]);
    const endpoints = ranges.length === 1 && selection.anchorNode && selection.focusNode
        ? [selection.anchorNode, selection.anchorOffset, selection.focusNode, selection.focusOffset] : null;
    return { active, caret, selection, ranges, endpoints, liveRanges };
}

function intactPoint(node, offset) {
    const length = (node?.nodeValue ?? node?.data)?.length ?? node?.childNodes?.length;
    return node?.isConnected && node.nodeType !== 10 && Number.isInteger(offset) && offset >= 0
        && (length == null || offset <= length);
}

export const intactRange = ([start, from, end, to]) => intactPoint(start, from) && intactPoint(end, to);

/** A saved range can outlive a rewrite; its coordinates, not just its nodes, must still exist. */
export function rangeFromEndpoints(doc, pair) {
    if (!intactRange(pair)) return null;
    const [start, from, end, to] = pair;
    const range = doc.createRange();
    range.setStart(start, from); range.setEnd(end, to);
    return range;
}

export function restoreSelection(doc, scope, saved, partial = false) {
    const { active, caret, selection, ranges, endpoints } = saved;
    if (active && scope.contains?.(active) && doc.activeElement !== active) restoreFocusWithoutReveal(active);
    if (caret) restoreTextControlCaret(active, caret);
    const connected = partial ? ranges.filter(intactRange) : ranges.every(intactRange) ? ranges : [];
    if (!connected.length) return;
    // Moving a selected node can collapse the old ranges. Restoration installs new ones.
    saved.liveRanges = null;
    if (endpoints && intactRange(endpoints) && typeof selection.setBaseAndExtent === 'function') {
        return selection.setBaseAndExtent(...endpoints);
    }
    selection.removeAllRanges();
    for (const pair of connected) selection.addRange(rangeFromEndpoints(doc, pair));
}

/** A focus or noncollapsed range in this scope, including a retained room selection. A range can cross a row without
 * either endpoint being inside it. Test against the mounted nodes before writing, without reading their geometry. */
export function heldWithin(scope, saved, retained) {
    const { active } = saved;
    const focused = active && scope.contains(active) ? active : null;
    const ranges = (saved.liveRanges ??= selectedRanges(saved.selection)).filter(range => !range.collapsed);
    for (const pair of retained || []) {
        const range = rangeFromEndpoints(scope.ownerDocument, pair);
        if (range && !range.collapsed) ranges.push(range);
    }
    const owned = ranges.filter(range => range.intersectsNode?.(scope));
    return focused || owned.length ? node => Boolean(node && (focused && node.contains(focused)
        || owned.some(range => range.intersectsNode(node)))) : null;
}

/** A burst of focus transitions during a native focus change must be read after the destination is known. */
export function bindInteractionRelease(scope, retry) {
    const doc = scope.ownerDocument;
    const events = ['selectionchange', 'visibilitychange', RETAINED_SELECTION_RELEASED];
    let pending = false, disposed = false;
    const focusOut = () => {
        if (pending) return;
        pending = true;
        queueMicrotask(() => { pending = false; if (!disposed) retry(); });
    };
    for (const event of events) doc.addEventListener(event, retry);
    scope.addEventListener('focusout', focusOut);
    return () => {
        disposed = true;
        for (const event of events) doc.removeEventListener(event, retry);
        scope.removeEventListener('focusout', focusOut);
    };
}

// Rich text replacement waits for both the document Selection and the room's retained copy of it.
export function writeUnselected(node, state, onDomWrite, write, stale = () => false) {
    const doc = node.ownerDocument;
    const events = ['selectionchange', 'visibilitychange', RETAINED_SELECTION_RELEASED];
    const stop = () => {
        if (state.deferred.delete(stop)) for (const event of events) doc.removeEventListener(event, paint);
    };
    const paint = () => {
        if (state.destroyed || stale() || node.isConnected === false) return stop();
        const selection = doc?.getSelection?.();
        const reaches = range => range && !range.collapsed && range.intersectsNode?.(node);
        if (doc?.hidden || state.keptSelection?.() || (state.retainedRanges?.() || []).some(pair => reaches(rangeFromEndpoints(doc, pair)))
            || (!selection?.isCollapsed && selectedRanges(selection).some(reaches))) {
            if (!state.deferred.has(stop)) {
                state.deferred.add(stop);
                for (const event of events) doc.addEventListener(event, paint);
            }
            return;
        }
        stop();
        onDomWrite(write);
    };
    paint();
}

function nearestMatch(text, words, near) {
    const left = text.lastIndexOf(words, near), right = text.indexOf(words, near);
    return left < 0 || (right >= 0 && right - near < near - left) ? right : left;
}

// A range crossing this Text also selects a reworded prefix or suffix, so matching all of its local words cannot work.
// Look for the longest unchanged context right next to the endpoint on either side, preferring the selected side on a
// tie. Bound the context and binary-search its length rather than diffing the log or trying all its substrings.
function keptEdge(before, after, at, startsInside, fallback) {
    const find = (left) => {
        let lo = 0, hi = Math.min(64, left ? at : before.length - at);
        const fragment = (length) => left ? before.slice(at - length, at) : before.slice(at, at + length);
        while (hi > lo) {
            const mid = Math.ceil((lo + hi) / 2);
            if (after.includes(fragment(mid))) lo = mid;
            else hi = mid - 1;
        }
        const shift = left ? lo : 0;
        return { length: lo, offset: lo ? nearestMatch(after, fragment(lo), at - shift) + shift : fallback };
    };
    const selected = find(!startsInside), other = find(startsInside);
    return (other.length > selected.length ? other : selected).offset;
}

// Unchanged head and tail keep their place; selected words in the middle are found again when possible. An endpoint
// outside this Text is `null` and stays where it is.
function keptOffsets(before, after, from, to, startsInside) {
    let head = 0;
    while (head < before.length && head < after.length && before[head] === after[head]) head += 1;
    let tail = 0;
    while (tail < before.length - head && tail < after.length - head
        && before[before.length - 1 - tail] === after[after.length - 1 - tail]) tail += 1;
    const place = (at, end = false) => {
        // At an insertion only a range starting on the unchanged suffix follows it.
        if (at === head && tail > 0 && head + tail === before.length && !end && from !== to) return after.length - tail;
        if (at <= head) return at;
        if (at >= before.length - tail) return at + after.length - before.length;
        return end ? after.length - tail : head;
    };
    if (from === null || to === null) {
        const at = from ?? to;
        // An insertion that repeats its neighbours (App → Apple’s App) fits several places: a start whose whole
        // suffix survives follows it. Text only added at the end is an append and moves nothing.
        const follows = startsInside && tail > 0 && head + tail === before.length && after.endsWith(before.slice(at));
        const fallback = follows ? at + after.length - before.length : place(at, !startsInside);
        const kept = at > head && at < before.length - tail ? keptEdge(before, after, at, startsInside, fallback) : fallback;
        return from === null ? [null, kept] : [kept, null];
    }
    if (from === to) return [place(from), place(to)];
    const [lo, hi] = from < to ? [from, to] : [to, from];
    let [start, end] = [place(lo), place(hi, true)];
    if (hi > head && lo < before.length - tail) {
        const words = before.slice(lo, hi), found = nearestMatch(after, words, start);
        if (found >= 0) [start, end] = [found, found + words.length];
    }
    return from < to ? [start, end] : [end, start];
}

/** A keyed batch sampled selection before its first write. Rebase that snapshot and any retained room ranges as
 * each selected text changes, so its later restoration does not undo the linguistic offset correction. */
export function rebaseSelectionText(node, value, saved, retained) {
    const before = node.nodeValue ?? node.data;
    const adjust = (pair, starts = pair[0] === node) => {
        const [first, from, last, to] = pair;
        if (first !== node && last !== node) return;
        if ((first === node && (from < 0 || from > before.length)) || (last === node && (to < 0 || to > before.length))) return;
        const [a, b] = keptOffsets(before, value, first === node ? from : null, last === node ? to : null, starts);
        pair[1] = a ?? from;
        pair[3] = b ?? to;
    };
    if (saved?.endpoints) adjust(saved.endpoints, saved.ranges[0]?.[0] === node);
    for (const pair of saved?.ranges || []) adjust(pair);
    for (const pair of retained || []) adjust(pair);
}

/** Write `value` as the one line of text `node` shows, in place (docs/DESIGN.md principle 6: fresh data rewrites only
 *  what changed and holds the reading place): an equal line is not written again, and while the document's one
 *  selection has an end in its text node, that end keeps the words it held, never an old character index. Other
 *  content is replaced whole. */
export function writeTextInPlace(node, value, retained) {
    if (node.textContent === value) return;
    const leaf = node.firstChild;
    if (leaf?.nodeType !== 3 || node.childNodes.length !== 1) { node.textContent = value; return; }
    writeTextNodeInPlace(leaf, value, node.ownerDocument, retained);
}

/** Reword a leading line while keeping its adjacent links or action buttons. */
export function writeLeadingText(node, value, retained) {
    if (!node) return;
    const first = node.firstChild;
    if (first?.nodeType === 3) writeTextNodeInPlace(first, value, node.ownerDocument, retained);
    else if (!first) writeTextInPlace(node, value, retained);
    else if (value) node.insertBefore(node.ownerDocument.createTextNode(value), first);
}

/** The same write for a Text beside other retained children, e.g. a headline's status mark. */
export function writeTextNodeInPlace(leaf, value, doc = leaf.ownerDocument, retained) {
    const before = leaf.data;
    if (before === value) return;
    const selection = doc?.getSelection?.();
    const anchor = selection?.anchorNode, focus = selection?.focusNode;
    const at = selection?.anchorOffset, to = selection?.focusOffset;
    const held = selection?.rangeCount === 1 && (anchor === leaf || focus === leaf);
    const startsInside = held && anchor !== focus && selection.getRangeAt?.(0)?.startContainer === leaf;
    if (retained?.length) rebaseSelectionText(leaf, value, null, retained);
    leaf.data = value;
    if (!held) return;
    const [base, extent] = keptOffsets(before, value, anchor === leaf ? at : null, focus === leaf ? to : null, startsInside);
    selection.setBaseAndExtent?.(anchor, base ?? at, focus, extent ?? to);
}
