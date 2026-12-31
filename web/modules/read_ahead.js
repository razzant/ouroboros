// One message shown in two rooms is read once (DESIGN "Unread"). A room's crimson count is its
// revision past the shared read cursor, less the revisions read in full in another room
// (`read_ahead_revisions`, recorded by the host); no cursor moves for them, so the room's other
// unseen messages stay unread. A room instance reports a message it showed whole: every part of it
// was inside the read band at some moment while the room was shown, by one view or by parts while
// scrolling; a resize starts its reading again, a node with no box shows nothing, and a folded or
// hidden part is never shown. A part that clips what it holds (a code block or table wider or
// taller than its box) shows only its viewport of it: all of its content must have been in view, by
// parts while it scrolls too. Rows an overlay lies over are not in view (`visibleRows`).
// Reported is the row history drew or adopted: a live frame's words earn no read (CLIENT_CONTRACT).

import { apiFetch, fetchJson, withinRequestLifetime } from './api_client.js';

const record = (value) => Boolean(value && typeof value === 'object' && !Array.isArray(value));
const readablePreferences = (prefs) => record(prefs) && prefs.unreadable !== true;
const completeSeenSnapshot = (prefs) => (prefs.main_seen_revision === null || Number.isSafeInteger(prefs.main_seen_revision))
    && record(prefs.project_seen_revision) && record(prefs.read_ahead_revisions);

function readPreferences(etag = '') {
    return withinRequestLifetime(async (signal) => {
        const response = await apiFetch('/api/ui/preferences', { cache: 'no-store', signal,
            headers: etag ? { 'If-None-Match': etag } : undefined });
        return { response, prefs: response.ok ? await response.json() : null };
    });
}

/** Boot restores widths once; its older response can contribute cursor facts, but never the poll validator. */
export function readInitialPreferences() {
    return readPreferences().then(({ prefs }) => readablePreferences(prefs) ? prefs : null, () => null);
}

/** Shared cursor polling is independent of boot; only a complete, applied poll can supply its validator. */
export function createSharedSeenReader(apply, canPoll) {
    let etag = '', pending = null, dispatched = false, trailing = false;
    function refresh() {
        if (pending) {
            trailing ||= dispatched && canPoll();
            return pending;
        }
        // Main and Projects can ask in the same snapshot's application. Let both join before dispatch.
        pending = Promise.resolve().then(async () => {
            if (!canPoll()) return null;
            dispatched = true;
            const sentTag = etag;
            const { response, prefs } = await readPreferences(sentTag);
            dispatched = false;
            const tag = response.headers.get('ETag');
            if (response.status === 304 && sentTag && tag === sentTag) return null;
            etag = '';
            if (!readablePreferences(prefs)) return null;
            apply(prefs);
            if (response.status === 200 && completeSeenSnapshot(prefs) && /^(W\/)?"[!#-~\x80-\xff]*"$/.test(tag || '')) etag = tag;
            return prefs;
        }).catch(() => { etag = ''; return null; }).finally(() => {
            const again = trailing;
            pending = null;
            dispatched = trailing = false;
            if (again && canPoll()) void refresh();
        });
        return pending;
    }
    return refresh;
}

let spans = {};  // {chat_id: [[from, to], ...]}: the host's answers, joined (a later answer may arrive first)
const listeners = new Set();

// The observer mode (DESIGN "Unread"): a view opened with `?observer=1` (the builtin browser on this installation's
// own UI page, or a script that asks for it) shows unread as it is and moves no read cursor. Its tab keeps the mode in
// session storage (a same-origin window it opens with an opener gets a copy) until it opens `?observer=0`; without
// storage, in this document only.
const OBSERVER_KEY = 'ouroboros.observer';
let observing = false;

const observerField = (field) => {
    try { return decodeURIComponent(field.split('=', 1)[0].replace(/\+/g, ' ')) === 'observer'; } catch { return false; }
};

/** Take `observer` from this view's address once, before any read: `1` starts the observer mode (beside a `0` too),
 * `0` ends it for the tab. Only that parameter leaves the address (the others, the hash and the history entry's state
 * stay as they were); an address without `observer=1` or `observer=0` is left as it is. */
export function captureObserverMode(where = globalThis.location, history = globalThis.history) {
    const href = String(where?.href || '');
    let asked = [];
    try { asked = new URL(href).searchParams.getAll('observer'); } catch {}
    if (!asked.includes('1') && !asked.includes('0')) return;
    observing = asked.includes('1');
    try {
        if (observing) globalThis.sessionStorage.setItem(OBSERVER_KEY, '1');
        else globalThis.sessionStorage.removeItem(OBSERVER_KEY);
    } catch {}
    const hashAt = href.indexOf('#'), head = hashAt < 0 ? href : href.slice(0, hashAt);
    const queryAt = head.indexOf('?');
    const kept = head.slice(queryAt + 1).split('&').filter((field) => !observerField(field));
    const address = head.slice(0, queryAt) + (kept.some(Boolean) ? `?${kept.join('&')}` : '')
        + (hashAt < 0 ? '' : href.slice(hashAt));
    try { history.replaceState(history.state, '', address); } catch {}
}

/** Whether this view's automatic reads are the owner's: never in the observer mode. */
export function ownerReads() {
    if (observing) return false;
    try { return globalThis.sessionStorage?.getItem(OBSERVER_KEY) !== '1'; } catch { return true; }
}

/** Unread standalone messages: the revisions past `seen`, less those read elsewhere. */
export function unreadCount(visible, seen, read = []) {
    const top = Math.max(0, Number(visible) || 0), floor = Math.max(0, Number(seen) || 0);
    let count = Math.max(0, top - floor);
    for (const [from, to] of Array.isArray(read) ? read : []) {
        count -= Math.max(0, Math.min(top, Number(to) || 0) - Math.max(floor + 1, Number(from) || 0) + 1);
    }
    return Math.max(0, count);
}

/** The read-ahead revisions of one room (Main is chat 1). */
export const readAheadFor = (chatId) => spans[String(Number(chatId) || 0)] || [];

// Closed revision intervals, joined as the host merges them (adjacent ones join, `merge`).
const joined = (list) => merge(list.filter((item) => Array.isArray(item) && Number.isSafeInteger(item[0])
    && Number.isSafeInteger(item[1]) && item[0] <= item[1]));

/**
 * Adopt the host's recorded read-ahead from a preferences answer; listeners repaint the counts. A record is a
 * durable fact the host drops only once that room's own cursor covers it (which a count never reads below), so
 * answers join: an older answer arriving after a newer one never takes back a message read in full.
 */
export function noteReadAhead(prefs) {
    const next = prefs && typeof prefs === 'object' ? prefs.read_ahead_revisions : undefined;
    if (!next || typeof next !== 'object') return;
    const merged = { ...spans };
    for (const [chat, list] of Object.entries(next)) {
        if (Array.isArray(list)) merged[chat] = joined([...(spans[chat] || []), ...list]);
    }
    if (JSON.stringify(merged) === JSON.stringify(spans)) return;
    spans = merged;
    for (const listener of [...listeners]) listener();
}

/** Repaint on every new read-ahead answer; returns its disposer. */
export function onReadAheadChange(listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

// Closed spans (a node's pixels, a room's revisions), merged; `covers` allows one pixel of rounding at each end.
function merge(list) {
    const out = [];
    for (const [lo, hi] of list.sort((a, b) => a[0] - b[0])) {
        if (out.length && lo <= out.at(-1)[1] + 1) out.at(-1)[1] = Math.max(out.at(-1)[1], hi);
        else out.push([lo, hi]);
    }
    return out;
}
const covers = (list, height) => list.length === 1 && list[0][0] <= 1 && list[0][1] >= height - 1;

// What lies over the feed. A modal layer makes the room under it inert (layers.js) and a modal dialog's backdrop
// covers the page: nothing of the room is in view. A toast, a menu, a hint, the scroll-to-latest button or the
// Project's side sheet over Main conceals the rows it lies over, taken across the whole width (a cut that errs
// safe): what it covered is read at a later reading moment, once it is gone. The sheet a room is shown in is not
// over that room.
const MODAL = '[aria-modal="true"]';
const OVER_ROWS = '.rw-shade, .toast, [role="menu"], .ui-hint, .chat-scroll-bottom-btn, .project-panel.open';
const drawn = (element) => Boolean(element.getClientRects?.().length);

// `{rows, over}`: the band's rows in view and what conceals the rest (an inert ancestor, a modal, an overlay).
function visibleRows(feed, { top, bottom }) {
    if (!(bottom > top)) return { rows: [], over: [] };
    const inert = feed.closest?.('[inert]');
    if (inert) return { rows: [], over: [inert] };
    const doc = feed.ownerDocument;
    if (!doc?.querySelectorAll) return { rows: [[top, bottom]], over: [] };
    const modal = [...doc.querySelectorAll(MODAL)].filter(drawn);
    if (modal.length) return { rows: [], over: modal };
    const { left, right } = feed.getBoundingClientRect();
    let rows = [[top, bottom]];
    const over = [];
    for (const element of doc.querySelectorAll(OVER_ROWS)) {
        if (!drawn(element) || element.contains?.(feed)) continue;
        const box = element.getBoundingClientRect();
        if (box.right <= left || box.left >= right || box.bottom <= top || box.top >= bottom) continue;
        over.push(element);
        rows = rows.flatMap(([lo, hi]) => [[lo, Math.min(hi, box.top)], [Math.max(lo, box.bottom), hi]])
            .filter(([lo, hi]) => hi > lo);
    }
    return { rows, over };
}

// The parts of a message that can clip what they hold (their computed overflow is not `visible`), read once per
// node and size; whether one clips now is read at each moment (a font that loads widens a line).
function overflowing(content) {
    return [content, ...content.querySelectorAll('*')].filter((part) => {
        const { overflowX, overflowY } = getComputedStyle(part);
        return overflowX !== 'visible' || overflowY !== 'visible';
    });
}
const clips = (part) => part.scrollWidth > part.clientWidth + 1 || part.scrollHeight > part.clientHeight + 1;

// A part's client area in the viewport: its box less its border, inside the feed's width and every part that clips
// it (a scrolling table inside a scrolling block shows only what both show).
function clientArea(part, outer, feedBox) {
    const box = part.getBoundingClientRect();
    const left = box.left + (part.clientLeft || 0), top = box.top + (part.clientTop || 0);
    let area = [Math.max(left, feedBox.left), top, Math.min(left + part.clientWidth, feedBox.right), top + part.clientHeight];
    for (const other of outer) {
        const [a, b, c, d] = clientArea(other, [], feedBox);
        area = [Math.max(area[0], a), Math.max(area[1], b), Math.min(area[2], c), Math.min(area[3], d)];
    }
    return area;
}

// Rectangles [x1, y1, x2, y2] of one part's content that were in view, joined where they touch along one axis so
// scrolling one way keeps one rectangle; at most RECTS kept (dropping the oldest only ever leaves a part unread).
const RECTS = 64;
function addRect(rects, rect) {
    if (rects.some(([a, b, c, d]) => a <= rect[0] && b <= rect[1] && c >= rect[2] && d >= rect[3])) return rects;
    let next = rect, kept = rects.filter(([a, b, c, d]) => !(rect[0] <= a && rect[1] <= b && rect[2] >= c && rect[3] >= d));
    for (let i = 0; i < kept.length;) {
        const [a, b, c, d] = kept[i];
        const rows = Math.abs(b - next[1]) <= 1 && Math.abs(d - next[3]) <= 1 && a <= next[2] + 1 && next[0] <= c + 1;
        const columns = Math.abs(a - next[0]) <= 1 && Math.abs(c - next[2]) <= 1 && b <= next[3] + 1 && next[1] <= d + 1;
        if (!rows && !columns) { i += 1; continue; }
        next = [Math.min(a, next[0]), Math.min(b, next[1]), Math.max(c, next[2]), Math.max(d, next[3])];
        kept = [...kept.slice(0, i), ...kept.slice(i + 1)];
        i = 0;
    }
    return [...kept, next].slice(-RECTS);
}

// Whether the rectangles cover a width x height content: every band between their edges is covered across.
function coversArea(rects, width, height) {
    const edges = [...new Set([0, height, ...rects.flatMap(([, y1, , y2]) => [y1, y2])])]
        .filter((y) => y >= 0 && y <= height).sort((a, b) => a - b);
    for (let i = 0; i + 1 < edges.length; i += 1) {
        const lo = edges[i], hi = edges[i + 1];
        if (hi - lo <= 1) continue;  // a pixel of rounding
        const across = rects.filter(([, y1, , y2]) => y1 <= lo + 1 && y2 >= hi - 1).map(([x1, , x2]) => [x1, x2]);
        if (!covers(merge(across), width)) return false;
    }
    return edges.length > 1;
}

/**
 * A room instance's record of shared messages it showed whole. `feed` holds the bubbles (each
 * stamped `data-row-address` and, for work speech, `data-room-revisions`); `band()` is the visible
 * reading area (`project_read_state.readBand`); `shown()` says the room is the one on screen.
 * With `moment` (chat.js: the room's receipt, project_read_state.js), a moment is a paint: `probe()`, at the callback
 * before it, takes what of the rows history drew is in view, and `sample(view, now)` reads that once the receipt's next
 * callback follows the paint; the tracker's own moments go to `moment`. Without one, `sample()` reads what is in view at
 * once, a live frame's rows too. Its own moments: a scroll in the feed (without `moment`, a part's alone) and what
 * concealed a message not read yet going away (its own listener and observer; `dispose` removes both), and `flush()`,
 * a part's scroll still waiting for its frame.
 */
export function createSharedReadTracker({ chatId, feed, band, shown, moment = null, post = postSharedRead }) {
    const room = String(Number(chatId) || 0);
    const seen = new Map();  // address -> {size, spans, parts: [{rects}], node, overflow}
    const sent = new Set();
    const offer = () => (moment || sample)();
    let watch = null;  // while something conceals a shared message not read yet: its end is a reading moment
    const unwatch = () => { watch?.disconnect(); watch = null; };
    function conceal(over) {
        if (watch || !over.length || typeof MutationObserver !== 'function') return;
        watch = new MutationObserver(() => {
            unwatch();
            // What it concealed is in no paint yet: the receipt follows the next one; without one, the next frame is the
            // moment. Still concealed: watched again.
            if (moment) moment(); else (globalThis.requestAnimationFrame || setTimeout)(() => sample());
        });
        for (const element of over) {
            watch.observe(element, { attributes: true, attributeFilter: ['inert', 'hidden', 'class', 'style'] });
            if (element.parentNode) watch.observe(element.parentNode, { childList: true });
        }
    }
    function unsent() {
        const shared = [];
        for (const node of feed.querySelectorAll('[data-room-revisions][data-row-address]')) {
            let rooms;
            try { rooms = Object.keys(JSON.parse(node.dataset.roomRevisions)); } catch { continue; }
            if (!sent.has(node.dataset.rowAddress) && rooms.some((key) => key !== room)) shared.push(node);  // else the cursor reads it
        }
        return shared;
    }
    const UNSHOWN = '.is-folded, [hidden], details:not([open]), [data-growing]';  // a folded part, a row still growing out of the dots
    const within = (rows, box) => rows.map(([top, bottom]) => [Math.max(top, box.top), Math.min(bottom, box.bottom)])
        .filter(([lo, hi]) => hi > lo);
    // What of each shared message not read yet is in view now, by node (two may carry one address), as the page stands:
    // its rows inside the band that nothing lies over, its top and, for each part that clips what it holds, where that
    // part's content lies and the area it shows it in. Taken at the callback before a paint, it is what that paint
    // shows. A row only a live frame drew is taken for `live` alone. Empty while the room is not the reader's.
    function look(live) {
        const view = new Map();
        if (!feed || !shown() || !ownerReads()) return view;
        const { rows, over } = visibleRows(feed, band());
        const shared = unsent().filter((node) => live || node.dataset.historyId);
        if (shared.length && over.length) conceal(over);
        if (!rows.length) return view;
        const feedBox = feed.getBoundingClientRect();
        for (const node of shared) {
            if (node.closest(UNSHOWN)) continue;
            const box = node.getBoundingClientRect(), inView = box.height > 0 ? within(rows, box) : [];
            if (!inView.length) continue;
            const content = node.querySelector(':scope > .message'), entry = seen.get(node.dataset.rowAddress);
            const overflow = content ? (entry?.node === node && entry.width === box.width && Math.abs(entry.height - box.height) <= 1 ? entry.overflow
                : overflowing(content)) : [];
            const clipping = overflow.filter(clips);
            view.set(node, { rows: inView, top: box.top, width: box.width, height: box.height, overflow,
                size: JSON.stringify([box.width, Math.round(box.height), clipping.map((part) => [part.scrollWidth,
                    part.scrollHeight, part.clientWidth, part.clientHeight])]),
                hides: Boolean(content?.querySelector('[hidden], details:not([open])')),
                parts: clipping.map((part) => {
                    const partBox = part.getBoundingClientRect();
                    return { width: part.scrollWidth, height: part.scrollHeight,
                        origin: [partBox.left + (part.clientLeft || 0) - part.scrollLeft, partBox.top + (part.clientTop || 0) - part.scrollTop],
                        area: clientArea(part, clipping.filter((other) => other !== part && other.contains?.(part)), feedBox) };
                }) });
        }
        return view;
    }
    // What `rows` of a node's view show, in its own coordinates: spans of its height and, for each part, rectangles of
    // the content under its client area (scrolling sideways never shows rows out of view).
    const inNode = (item, rows) => ({
        spans: rows.map(([lo, hi]) => [lo - item.top, hi - item.top]),
        parts: item.parts.map(({ origin: [x, y], area: [left, top, right, bottom] }) => rows.flatMap(([rowTop, rowBottom]) => {
            const lo = Math.max(top, rowTop), hi = Math.min(bottom, rowBottom);
            return hi > lo && right > left ? [[left - x, lo - y, right - x, hi - y]] : [];
        })),
    });
    // Reads `view` (`look`), less what lies outside `open` (the band's rows nothing lies over now) when given. A message
    // read in every part at one size is reported once history drew or adopted it; until history stamps a live frame's
    // row, what was read of it stays recorded, and revised words of another size are read anew.
    function credit(view, open = null) {
        for (const [node, item] of view) {
            const address = node.dataset.rowAddress;
            const rows = open ? item.rows.flatMap(([top, bottom]) => within(open, { top, bottom })) : item.rows;
            if (sent.has(address) || !rows.length) continue;
            let entry = seen.get(address);
            if (!entry || entry.size !== item.size || entry.node !== node) {  // a resize is a new reading
                entry = { size: item.size, width: item.width, height: item.height, node, overflow: item.overflow, spans: [],
                    parts: item.parts.map(() => ({ rects: [] })) };
            }
            const { spans, parts } = inNode(item, rows);
            entry.spans = merge([...entry.spans, ...spans]);
            parts.forEach((rects, index) => { for (const rect of rects) entry.parts[index].rects = addRect(entry.parts[index].rects, rect); });
            seen.set(address, entry);
            const whole = covers(entry.spans, entry.height) && !item.hides
                && item.parts.every((part, index) => coversArea(entry.parts[index].rects, part.width, part.height));
            if (whole && node.dataset.historyId) {
                sent.add(address);
                seen.delete(address);  // receipt identity is enough; retain no completed DOM subtree
                void post(address).then((ok) => { if (!ok) { sent.delete(address); seen.delete(address); } });
            }
        }
    }
    // What a node's view shows, to compare two takes: its size and what its rows and parts show of it.
    const shows = (item) => JSON.stringify([item.size, item.hides, inNode(item, item.rows)]);
    // A reading moment. With `view`, what the callback before a paint took (`probe`), the receipt's callback after it
    // has followed that paint: it is read less the rows something lies over now (an overlay another callback opened
    // before that paint) and the rows history let go since (`release`); true when `now`, what this callback took,
    // shows what `view` did not, so the paint after it is followed too: a view that holds still ends the following.
    // Without, what is in view now is read at once.
    function sample(view = null, now = null) {
        if (!(view instanceof Map)) { credit(look(true)); return false; }
        if (!feed || !shown() || !ownerReads()) return false;
        const kept = unsent();
        credit(new Map([...view].filter(([node]) => kept.includes(node))), visibleRows(feed, band()).rows);
        return now instanceof Map && [...now].some(([node, item]) => !view.has(node) || shows(view.get(node)) !== shows(item));
    }
    // A scroll moves what the feed shows; its event comes before the callbacks of the frame that paints it. With `moment`,
    // the feed's own scroll and a part's are a moment at once, so the receipt's first callback still comes before that
    // paint (the room's own note comes from a callback of that frame, too late to take it); nothing is laid out in the
    // event. Without one, the feed's own scroll is the receipt's moment, and a part inside the feed that scrolls (a wide
    // table, a long code block) is one offered on its frame, once, still before paint (laid out inside a scroll event,
    // WebKit can drop that part's own scroll anchoring). Only this standalone path has a pending frame to `flush`;
    // `dispose` drops it unmeasured.
    let frame = 0;
    const take = () => { frame = 0; offer(); };
    const drop = () => { if (frame && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(frame); frame = 0; };
    const inner = (event) => {
        if (moment) return void moment();
        if (event.target === feed || frame) return;
        if (typeof requestAnimationFrame === 'function') frame = requestAnimationFrame(take); else offer();
    };
    feed?.addEventListener?.('scroll', inner, { capture: true, passive: true });
    return {
        sample,
        probe: () => look(false),  // what of the rows history drew is in view, for the receipt to read once a paint followed
        flush() { if (frame) { drop(); offer(); } },
        release(node) {
            const address = node?.dataset?.rowAddress;
            if (seen.get(address)?.node === node) seen.delete(address);
            sent.delete(address);
        },
        dispose() {
            feed?.removeEventListener?.('scroll', inner, { capture: true });
            drop();
            unwatch();
            seen.clear();
            sent.clear();
        },
    };
}

async function postSharedRead(address) {
    try {
        noteReadAhead(await fetchJson('/api/ui/preferences', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ shared_read: [address] }),
        }));
        return true;
    } catch {
        return false;  // still unread elsewhere: the next whole showing offers it again
    }
}
