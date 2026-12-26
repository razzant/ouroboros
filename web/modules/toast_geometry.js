// What the page's notices take of the screen and what of one is seen, read from layout alone (toast.js decides where the
// column stands and who waits). A layout place is where a notice rests: its arrival, its glide into a freed place and a
// sticky close are drawn by a transform or a sticky offset and move none of these. A notice on its way out is `is-hiding`:
// it frees its place to the others at once, and nothing here counts it.

const leaving = (toast) => Boolean(toast.classList?.contains?.('is-hiding'));

/** The notices the column holds, without one on its way out. */
export const liveNotices = (stack) => [...(stack.children || [])].filter((toast) => !leaving(toast));

/** Where a notice ends in the column, where the last live one does, and where in the window the next follows. */
export const endOf = (toast) => (Number(toast?.offsetTop) || 0) + (Number(toast?.offsetHeight) || 0);
export const liveEnd = (stack) => endOf(liveNotices(stack).at(-1));
export const nextAt = (stack) => (stack.getBoundingClientRect?.()?.top || 0) + liveEnd(stack);

/**
 * The place the column's notices cover, from the column's top: without the padding that holds their shadow, which takes
 * no press (style.css). `waiting` is a box this returned for a notice that could not stand: an empty column gives it back
 * as that notice would stand there, so what is measured and what is restored are one place. `whole`: the column with its
 * padding, as it catches presses over all of it once its notices are cut and it scrolls.
 */
export function columnBox(stack, waiting = null, whole = false) {
    const raw = stack.getBoundingClientRect();
    const live = liveNotices(stack);
    const rtl = globalThis.getComputedStyle?.(stack)?.direction === 'rtl';
    let box = waiting;
    if (live.length) {
        const from = stack.clientLeft || 0;
        const lefts = live.map((toast) => from + (Number(toast.offsetLeft) || 0));
        const rights = live.map((toast, i) => lefts[i] + (Number(toast.offsetWidth) || raw.width));
        const left = Math.min(...lefts);
        const right = Math.max(...rights);
        // `inset`: how far the notices rest from the column's end, by the screen's edge.
        box = { width: right - left, height: liveEnd(stack) || raw.height, inset: rtl ? left : Math.max(0, raw.width - right),
            column: raw.width };
    }
    if (!box) return null;
    const { height, column } = box;
    const width = whole ? column : box.width;
    const inset = whole ? 0 : box.inset;
    const left = rtl ? raw.left + inset : raw.right - inset - width;
    return { width, height, inset, column, top: raw.top, bottom: raw.top + height, left, right: left + width };
}

/** What of a notice must show for it to be read and dismissed at all: its close (sticky, it stays in a cut column's
 *  window) with its reach under a finger (ui.css: 8px past its 28px, the 44px touch minimum; none for a mouse), and its
 *  first line, from the column's start. */
export function firstReach(toast) {
    const read = (el, pseudo) => (el ? globalThis.getComputedStyle?.(el, pseudo) : null);
    const words = read(toast.querySelector?.(':scope > .toast-words'));
    const close = toast.querySelector?.(':scope > .toast-dismiss');
    const reach = Math.max(0, -parseFloat(read(close, '::after')?.bottom) || 0);
    const height = parseFloat(words?.lineHeight);
    const line = String(words?.lineHeight).endsWith('px') ? height : (height || 1.2) * (parseFloat(words?.fontSize) || 0);
    return (Number(toast.offsetTop) || 0) + (parseFloat(read(toast)?.paddingTop) || 0)
        + Math.max((Number(close?.offsetHeight) || 0) + reach, (parseFloat(words?.paddingTop) || 0) + line);
}

// What an `onlyIfVisible` notice must show to count as shown: the boxes of its words and its one way on (an action).
function readableBoxes(toast) {
    return [':scope > .toast-words', ':scope > .toast-action'].map((part) => toast.querySelector?.(part)?.getBoundingClientRect?.())
        .filter((r) => r?.width > 0 && r?.height > 0);
}

/** The extent of a mounted notice's readable parts, from its top: read against the notice's own box, which carries the
 *  same arrival glide (a translation) as they do, so the glide cancels out. */
export function readableExtent(toast) {
    if (typeof toast?.getBoundingClientRect !== 'function') return 0;
    const { top } = toast.getBoundingClientRect();
    return Math.max(0, ...readableBoxes(toast).map((r) => r.bottom - top));
}

/** Whether a mounted notice's words and action do not lie whole in the column's visible window (its scrollport: the
 *  column clips at its padding box, so its shadow room below counts, never what is scrolled past). A notice a single
 *  pixel row of which shows, or whose action the column's end cuts, is not shown: no one read it or can press it.
 *  A laid-out notice in a column measured at no height (a window too short for any room) shows nothing; only a
 *  column or notice without a measured box at all (no layout to read) is taken as it stands. `lower`: that much under it. */
export function unreadableInScrollport(stack, toast, lower = 0) {
    if (typeof stack?.clientHeight !== 'number' || !(Number(toast?.offsetHeight) > 0)) return false;
    const viewH = stack.clientHeight;
    if (!(viewH > 0)) return true;
    const from = Number(stack.scrollTop) || 0;
    const top = (Number(toast.offsetTop) || 0) + lower;
    const end = top + readableExtent(toast);
    return top < from - 0.5 || end > from + viewH + 0.5;
}

/** Where those boxes stand (`lower`: that much under it), not where the notice's arrival glide (a translation, style.css
 *  `toast-in`) draws them now. */
export function readablePlace(toast, lower = 0) {
    let dx = 0, dy = 0;
    try {
        const m = new DOMMatrixReadOnly(globalThis.getComputedStyle(toast).transform);
        [dx, dy] = [m.m41 || 0, m.m42 || 0];
    } catch { /* no transform read: the boxes as drawn */ }
    return readableBoxes(toast).map((r) => ({ left: r.left - dx, right: r.right - dx, top: r.top - dy + lower,
        bottom: r.bottom - dy + lower, width: r.width, height: r.height }));
}

/** Whether any of that place lies outside the part of the window in sight, given in the same coordinates (none: all of it). */
export function outOfSight(place) {
    const { offsetLeft: x = 0, offsetTop: y = 0, width = Infinity, height = Infinity } = globalThis.window?.visualViewport || {};
    return place.some((r) => r.left < x - 0.5 || r.right > x + width + 0.5 || r.top < y - 0.5 || r.bottom > y + height + 0.5);
}
