import { haptic } from './haptics.js';
import { bootReadUnanswered, pendingBootRead, tr, translateNow } from './i18n.js';
import { SHELL_ICONS } from './page_icons.js';
import { isModalDialog, modalSurfaces, normalizeTone } from './ui_helpers.js';

const stackObservers = new WeakMap();

// While something blocks the page (ui_helpers `modalSurfaces`: a modal dialog, a portal that is `aria-modal`) a notice
// outside it is painted under its backdrop or scrim, where a press at its × lands on them (it cancels a question, it
// closes a sheet), and it would run out unread. Such a stack is held (hidden, no time running out) and shown, its time
// started again, once nothing is above it. One watch, only while a notice is mounted: the attributes that make a surface
// (`open`, `aria-modal`) anywhere, and what enters or leaves <body>, where every portal mounts: the feed's own rows are
// never watched. A portal removed without a close says nothing else: the notices it hosted leave with it. It also sees
// a layer's `inert` come or go, which changes whether a room sheet is seen beside the page's corner (`noticesBelow`).
let modalWatch = null, watchedDoc = null;
// The page's stack also waits while an open room sheet leaves its first notice no whole place below it and above its
// room's composer (`noticesBelow`); `pageCovered` is what the last sync found of a blocking surface over it, `pageHeld`
// whether the page's column currently waits (even before `#toast-stack` mounts), and `pendingFit` the box an
// `onlyIfVisible` notice needed when an open room sheet left it no whole place.
let pageCovered = false, roomless = false, pageHeld = false, pageWatches = 0, pendingFit = null, lastNatural = null, pendingOverflow = null;
const scrollWatched = new WeakSet();

function setPageHeld(held) {
    if (pageHeld === held) return;
    pageHeld = held;
    // The page's column tells its windows that it began or ended a wait (update_announcement.js claims no arrival there).
    if (typeof CustomEvent === 'function') {
        globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:toast-held', { detail: { held } }));
    }
}

// A stack held is hidden with its time held; let go, each notice's time starts anew.
function hold(stack, held) {
    if (stack.hasAttribute?.('data-held') !== held) {
        stack.toggleAttribute?.('data-held', held);
        for (const toast of stack.children || []) toast.rearm?.();
    }
    if (stack.id === 'toast-stack') setPageHeld(held);
}

/** Whether a notice the page's column would show now waits unseen: under a blocking surface (ui_helpers `modalSurfaces`) or
 *  held by its last sync (the column exists once a notice mounts). */
export function pageNoticesHeld(doc = globalThis.document) {
    return Boolean(doc?.getElementById?.('toast-stack')?.hasAttribute?.('data-held')) || modalSurfaces(doc).length > 0;
}

function anyToastMounted(doc) {
    for (const stack of doc?.querySelectorAll?.('.toast-stack') || []) {
        if (stack.firstElementChild) return true;
    }
    return false;
}

function disconnectModalWatch() {
    modalWatch?.disconnect();
    modalWatch = null;
    watchedDoc = null;
}

function connectModalWatch(doc) {
    if (modalWatch && watchedDoc !== doc) disconnectModalWatch();
    if (modalWatch || typeof MutationObserver !== 'function' || !doc?.documentElement) return;
    watchedDoc = doc;
    modalWatch = new MutationObserver((records) => {
        let sync = false, place = false;
        for (const record of records) {
            for (const node of record.removedNodes) if (!node.isConnected) disposeNotices(node);
            if (record.type === 'childList') { sync = true; continue; }
            if (record.attributeName === 'inert') { place = true; continue; }
            if (record.attributeName !== 'hidden') { sync = true; continue; }
            const target = record.target;
            const blocker = '[aria-modal="true"],dialog[open]';
            // A `hidden` change matters on the blocker itself or a box containing it, not on a child merely inside it.
            if (target?.matches?.(blocker) || target?.querySelector?.(blocker)) sync = true;
        }
        if (sync) syncHeld();
        if (place) placeSoon();
    });
    modalWatch.observe(doc.documentElement, { subtree: true, attributes: true,
        attributeFilter: ['open', 'aria-modal', 'hidden', 'inert'] });
    if (doc.body) modalWatch.observe(doc.body, { childList: true });
}

/** Keep the page's hold watch active while an unmounted arrival waits for the column to clear; returns its disposer. */
export function watchPageNoticesHeld() {
    const doc = globalThis.document;
    pageWatches += 1;
    pageCovered = modalSurfaces(doc).length > 0;
    pageHeld = pageNoticesHeld(doc);
    connectModalWatch(doc);
    let active = true;
    return () => {
        if (!active) return;
        active = false;
        if (pageWatches > 0) pageWatches -= 1;
        if (!pageWatches && pendingFit) {
            pendingFit = null;
            placeStack();
        }
        if (!pageWatches && !anyToastMounted(globalThis.document)) disconnectModalWatch();
    };
}

function syncHeld() {
    const doc = globalThis.document;
    const stacks = doc?.querySelectorAll?.('.toast-stack');
    if (!stacks) return;
    // Only the top surface's own notices may show. A modal dialog is the top layer, over every portal; of several, the one
    // holding focus (nothing under a modal can take it), and if none does, every stack waits: a guess could bare a
    // lower surface's ×.
    // ui_helpers `modalSurfaces` owns what actively blocks: an open modal dialog, a visible `aria-modal` portal. A
    // portal that stays hidden blocks nothing and must not hold the page; one concealed only while it asks a
    // confirmation returns to `modalSurfaces` the moment `hidden` lifts, which the watch below syncs before a paint.
    const surfaces = modalSurfaces(doc);
    const dialogs = surfaces.filter((el) => el.localName === 'dialog');
    const layer = dialogs.length ? dialogs : surfaces;
    const top = layer.length > 1 ? layer.find((el) => el.contains(doc.activeElement)) : layer[0];
    let mounted = false, sawPage = false;
    for (const stack of stacks) {
        const covered = surfaces.length > 0 && !top?.contains(stack);
        if (stack.firstElementChild) mounted = true;
        const page = stack.id === 'toast-stack';
        if (page) {
            sawPage = true;
            const uncovered = pageCovered && !covered;
            pageCovered = covered;
            // Uncovered, the page's notices are placed before they show: a surface closed by its ×, its Cancel or its
            // backdrop moves nothing else that would place them.
            if (uncovered) placeStack();
        }
        hold(stack, covered || (page && roomless));
    }
    if (!sawPage) {
        pageCovered = surfaces.length > 0;
        setPageHeld(pageCovered || roomless);
    }
    if (!(mounted || pageWatches > 0 || pendingOverflow) || typeof MutationObserver !== 'function') {
        disconnectModalWatch();
        return;
    }
    connectModalWatch(doc);
}

const openings = new WeakMap();  // a modal dialog -> whether its current opening has ended

// One watch per opening, whatever is asked in it, ended by the first change of `open` (a close, even if reopened at once).
// A portal is made for one opening and removed with it: it has ended once it leaves the page.
function openingEnded(surface) {
    if (surface.localName !== 'dialog') return () => !surface.isConnected;
    const known = openings.get(surface);
    if (known && !known()) return known;
    let over = false;
    let watch = null;
    const end = () => { over = true; watch?.disconnect(); };
    if (typeof MutationObserver === 'function') {
        watch = new MutationObserver(end);
        watch.observe(surface, { attributes: true, attributeFilter: ['open'] });
    }
    const ended = () => {
        if (!over && (watch?.takeRecords().length || !surface.open || surface.isConnected === false)) end();
        return over;
    };
    openings.set(surface, ended);
    return ended;
}

/** What an action at `origin` answers through. A press inside a blocking surface is answered in it (the page behind it is
 * inert, and its notices are held) for as long as that same opening stands; after it, or from outside one, through the
 * page's `page`. The origin is named when the press is made, never found again after an await. */
export function modalNotice(origin, page = showToast) {
    const surface = origin?.closest?.('dialog[open], [aria-modal="true"]');
    if (!surface || (surface.localName === 'dialog' && !isModalDialog(surface))) return page;
    const ended = openingEnded(surface);
    return (message, tone, options = {}) => (ended()
        ? page(message, tone, options)
        : showToast(message, tone, { ...options, host: surface }));
}

// A room's own sheet under its bar (its search, its work list, its consciousness sheet: `noticesBelow`) is the room's
// layer over the page's corner: while the page's stack would cross an open one that is what is seen there, the stack
// stands below it, and back at its own place once the sheet closes, shrinks, moves away or is covered. Measured where
// the stack stands of itself, so no placement feeds on its own result. One watch over every such sheet, the box it is
// laid out in and the room it belongs to: a sheet's box changes as it opens, closes or grows with its contents, and its
// room's as the window or a sidebar beside it resizes, which moves a sheet of a fixed width without resizing it. While
// the stack stands below a sheet the watch also holds that room's composers, which grow and shrink with a draft, a
// reply or files while no other box changes. Whatever arrives or leaves sliding (a sheet, a Project laid over Main) is
// read again where its motion ends, and a layer's inert where the page's watch above sees it.
const sheets = new Map();  // a room's sheet -> [the box it is laid out in, the room it belongs to]
const COMPOSERS = '#chat-input-area, .chat-input-area';
// What floats above a composer as its own controls (style.css, composer_fold.js): ↓ to the latest (Retry once a read
// of the latest failed), Back to reading on its baseline, a dictation's offer. ↓ comes and goes by opacity alone, its
// place laid out drawn or not, and that place is kept for it, as composer_fold.js keeps it: the column does not jump as
// the reader leaves the latest and returns. The other two count where they are shown when the stack is placed.
const FLOATS = '.chat-scroll-bottom-btn, .rw-back, .voice-offer';
const composers = new Set();  // the composers of the rooms the stack stands below now
const MOVES = ['resize', 'transitionend', 'animationend'];  // the window resizing, any motion ending
let sheetWatch = null, placing = false, lowered = false;

// A sheet holds the stack only where it is seen: not made inert by a layer (the phone's drawer) nor lying under one
// (a Project beside Main, slid over it), read where the sheet and the stack's own place cross.
function seen(sheet, box, at, stack) {
    if (!sheet.getClientRects().length || sheet.closest('[inert]')) return false;
    const doc = globalThis.document;
    if (typeof doc.elementsFromPoint !== 'function') return true;
    const x = (Math.max(box.left, at.left) + Math.min(box.right, at.right)) / 2;
    const y = (Math.max(box.top, at.top) + Math.min(box.bottom, at.bottom)) / 2;
    const over = doc.elementsFromPoint(x, y).find((node) => !stack.contains(node));
    return !over || sheet.contains(over);
}

function naturalBox(stack) {
    if (stack.firstElementChild) return stack.getBoundingClientRect();
    if (!pendingFit) return null;
    const raw = stack.getBoundingClientRect();
    const rtl = globalThis.getComputedStyle?.(stack)?.direction === 'rtl';
    const left = rtl ? raw.left : raw.right - pendingFit.width;
    return { top: raw.top, bottom: raw.top + pendingFit.height, left, right: left + pendingFit.width,
        width: pendingFit.width, height: pendingFit.height };
}

function placeStack() {
    placing = false;
    const stack = globalThis.document?.getElementById?.('toast-stack');
    if (!stack?.style || !(sheets.size || lowered)) return;
    // The reader's place in a cut column: the column measured at its own place is a larger window, whose shorter
    // scroll would clamp it; it is given back once the column stands where it goes.
    const read = stack.scrollTop;
    stack.style.setProperty('--toast-top', '');
    stack.style.setProperty('--toast-lift', '');
    const at = naturalBox(stack);
    const below = !at ? [] : [...sheets].map(([sheet, [, room]]) => [sheet, room, sheet.getBoundingClientRect()])
        .filter(([sheet, , box]) => box.left < at.right && at.left < box.right && box.top < at.bottom && at.top < box.bottom
            && seen(sheet, box, at, stack));
    lowered = below.length > 0;
    roomless = false;
    lastNatural = null;
    // The composers of the rooms of those sheets; a Project panel keeps its other rooms there, hidden.
    const areas = below.flatMap(([, room]) => [...(room?.querySelectorAll?.(COMPOSERS) || [])]);
    if (lowered) {
        // A notice never stands on the sheet (owner 30.11.2026: a sheet covers what lies under it while it owns the
        // interaction), nor on its room's composer shown below it (a notice leaves other available controls reachable:
        // the composer's capsules, field and Send, and what floats above it; a typing room's search ends right above its
        // composer). The column ends where the screen ends it (style.css: above the screen's bottom, a phone's keyboard)
        // or where that composer begins where it stands higher (--toast-lift), its later notices scrolling there; where
        // that leaves its first notice no whole place below the sheet, the stack waits, held as under a modal, until the
        // room returns: the keyboard goes down, the sheet shrinks, moves or closes, the composer shrinks, which resizes
        // what is watched.
        const top = Math.ceil(Math.max(...below.map(([, , box]) => box.bottom)));
        const own = at.top + parseFloat(globalThis.getComputedStyle?.(stack).maxHeight);
        const end = Math.min(own, ...areas.map((area) => composerStart(area, at, top)));
        stack.style.setProperty('--toast-top', `calc(${top}px + var(--space-2))`);
        if (own - end > 0) stack.style.setProperty('--toast-lift', `${own - end}px`);
        const first = [...stack.children].find((toast) => !toast.classList.contains('is-hiding'));
        if (first) pendingFit = null;
        const firstEnd = first ? first.offsetTop + first.offsetHeight : pendingFit?.first || 0;
        if (first) lastNatural = { width: at.width, height: at.height, first: firstEnd };
        roomless = firstEnd > 0 && stack.getBoundingClientRect().top + firstEnd > end + 0.5;
    }
    if (!roomless) pendingFit = null;
    watchComposers(areas);
    if (stack.scrollTop !== read) stack.scrollTop = read;
    hold(stack, pageCovered || roomless);
    // Its cut is measured again where it now stands: a room that changed only in the shadow's padding (style.css caps
    // it to the room) resizes no content box the stack's own watch sees, and a notice let go shows no edge of the
    // column it waited in.
    markCut(stack);
}

// Where a composer shown below the sheets (`top`, their bottom) begins for the column: its own top, or the top of a
// float of its own standing above it across the column (`at`). One wholly under the sheets is covered by them already;
// one that reaches from under them leaves the column no place below them (`top`).
function composerStart(area, at, top) {
    const box = area.getBoundingClientRect();
    if (!box.height || box.bottom <= top) return Infinity;
    const floats = [...area.querySelectorAll(FLOATS)]
        .filter((el) => el.getClientRects().length && globalThis.getComputedStyle?.(el)?.visibility !== 'hidden')
        .map((el) => el.getBoundingClientRect()).filter((f) => f.bottom > top && f.left < at.right && at.left < f.right);
    return Math.max(top, Math.min(box.top, ...floats.map((f) => f.top)));
}

// The watch holds the composers the stack stands below, and only while it does: one that comes is watched (its first
// report places the stack again, where it already stands), one that is no longer below is let go. Its border box: a
// keyboard closing in place gives the composer back its air while what it holds keeps its size.
function watchComposers(areas) {
    if (!sheetWatch) return;
    const now = new Set(areas);
    for (const area of composers) if (!now.has(area)) { sheetWatch.unobserve?.(area); composers.delete(area); }
    for (const area of now) if (!composers.has(area)) {
        sheetWatch.observe(area, { box: 'border-box' });
        composers.add(area);
    }
}

// Watches answer in the next frame, never inside their own delivery (a stack resized there is a resize loop), and only
// while there is something to place: a page notice beside the room sheets, or a stack still lowered.
function placeSoon() {
    if (placing || !(lowered || (sheets.size && (pendingFit || globalThis.document?.getElementById?.('toast-stack')?.firstElementChild)))) return;
    placing = true;
    requestAnimationFrame(placeStack);
}

/** The page's notices stand below `sheet`, a room's own sheet already placed in its room, while it is shown and they
 *  would cross it; the returned disposer ends that when the room goes. */
export function noticesBelow(sheet) {
    if (typeof ResizeObserver !== 'function') return () => {};
    if (!sheetWatch) {
        sheetWatch = new ResizeObserver(placeSoon);
        MOVES.forEach((type) => globalThis.window?.addEventListener?.(type, placeSoon));
    }
    // The search hangs beside its room's feed, the work list and the consciousness sheet in their bar's anchor: the
    // room is the page or the Project panel around either, as composer_fold.js and keyboard_viewport.js find it.
    const box = sheet.parentElement;
    const room = sheet.closest?.('#page-chat, .project-panel') || box;
    const watched = [...new Set([sheet, box, room])].filter(Boolean);
    sheets.set(sheet, [box, room]);
    watched.forEach((el) => sheetWatch.observe(el));
    return () => {
        sheets.delete(sheet);
        const kept = new Set([...sheets.values()].flat());
        watched.filter((el) => !kept.has(el)).forEach((el) => sheetWatch.unobserve?.(el));
        placeStack();
    };
}

/** Dispose the notices mounted in `host` (its modal closing): their timers and listeners leave with them. */
export function disposeNotices(host) {
    host?.querySelectorAll?.('.toast').forEach((toast) => toast.dispose?.());
}

function getStack(host = null) {
    let stack = host ? host.querySelector(':scope > .toast-stack--room') : document.getElementById('toast-stack');
    if (!stack) {
        stack = document.createElement('div');
        if (!host) stack.id = 'toast-stack';
        stack.className = host ? 'toast-stack toast-stack--room' : 'toast-stack';
        stack.setAttribute('aria-live', 'polite');
        stack.setAttribute('aria-relevant', 'additions');
        (host || document.body).appendChild(stack);
    }
    // A window that grows or shrinks cuts the column or releases it with no notice coming or going; as it
    // scrolls, its edge moves over the words. A kept notice that grows or rewraps inside a capped column
    // shifts every notice below it while the stack's own box stays fixed, so the same observer watches each
    // global notice too; a column that grows may come to cross an open room sheet (`noticesBelow`).
    if (!host && !scrollWatched.has(stack) && typeof stack.addEventListener === 'function') {
        scrollWatched.add(stack);
        stack.addEventListener('scroll', () => markCut(stack), { passive: true });
    }
    if (!host && !stackObservers.has(stack) && typeof ResizeObserver === 'function') {
        const observer = new ResizeObserver(() => { markCut(stack); placeSoon(); });
        observer.observe(stack);
        stackObservers.set(stack, observer);
    }
    return stack;
}

// What an `onlyIfVisible` notice must show to count as shown: its words and its one way on (an action).
function readableParts(toast) {
    return [toast.querySelector?.(':scope > .toast-words'), toast.querySelector?.(':scope > .toast-action')].filter(Boolean);
}

// The extent of a mounted notice's readable parts, from its top: read against the notice's own box, which carries the
// same arrival glide (a translation) as they do, so the glide cancels out.
function readableExtent(toast) {
    if (typeof toast?.getBoundingClientRect !== 'function') return 0;
    const box = toast.getBoundingClientRect();
    let end = 0;
    for (const part of readableParts(toast)) {
        const r = part.getBoundingClientRect?.();
        if (r && r.height > 0) end = Math.max(end, r.bottom - box.top);
    }
    return end;
}

// Whether a mounted notice's words and action lie whole in the column's visible window (its scrollport: the
// column clips at its padding box, so its shadow room below counts, never what is scrolled past). A notice a single
// pixel row of which shows, or whose action the column's end cuts, is not shown: no one read it or can press it.
// A laid-out notice in a column measured at no height (a window too short for any room) shows nothing; only a
// column or notice without a measured box at all (no layout to read) is taken as it stands.
function unreadableInScrollport(stack, toast) {
    if (typeof stack?.clientHeight !== 'number' || !(Number(toast?.offsetHeight) > 0)) return false;
    const viewH = stack.clientHeight;
    if (!(viewH > 0)) return true;
    const from = Number(stack.scrollTop) || 0;
    const top = Number(toast.offsetTop) || 0;
    const end = top + readableExtent(toast);
    return top < from - 0.5 || end > from + viewH + 0.5;
}

// Whether a notice that did not fit (`pendingOverflow.need`, the extent of its words and action) would now: it would
// stand after the last notice and the column's gap, and the column grows up to its max height around it (style.css),
// so it fits where that place lies in the window the column can show from where its reader left it. The same rule as
// the mount's own, so a window with only the shadow room's tail free never asks for another try. Its words rewrap
// when the window's width changes (a notice's width is a share of it), so the measured extent no longer holds then:
// that one real change asks for one try, whose own measure is kept again.
const pageWidth = () => Number(globalThis.document?.documentElement?.clientWidth) || 0;
function pendingFits(stack) {
    if (!stack || !pendingOverflow) return false;
    if (Math.abs(pageWidth() - pendingOverflow.width) > 0.5) return true;
    const last = [...(stack.children || [])].reverse().find((el) => !el.classList?.contains?.('is-hiding'));
    const style = globalThis.getComputedStyle?.(stack);
    const gap = parseFloat(style?.rowGap || '0') || 0;
    const top = last ? (Number(last.offsetTop) || 0) + (Number(last.offsetHeight) || 0) + gap : 0;
    const cap = parseFloat(style?.maxHeight);  // `none` or no style read: no cap; a cap of 0 holds nothing
    const view = Number.isFinite(cap) ? Math.max(cap, 0) : Infinity;
    const from = Number(stack.scrollTop) || 0;
    return top >= from - 0.5 && top + pendingOverflow.need <= from + view + 0.5;
}

// While a notice waits for room the window's size is watched as well: a column shorter than its cap keeps its box as
// the window grows, so the column's own watch says nothing then.
let overflowResize = null;
function setPendingOverflow(need) {
    pendingOverflow = need > 0 ? { need, width: pageWidth() } : null;
    const win = globalThis.window;
    if (pendingOverflow && !overflowResize && typeof win?.addEventListener === 'function') {
        overflowResize = () => {
            const stack = globalThis.document?.getElementById?.('toast-stack');
            if (stack) markCut(stack); else if (pendingOverflow) reconsiderOverflow(null);
        };
        win.addEventListener('resize', overflowResize);
        win.visualViewport?.addEventListener?.('resize', overflowResize);
    } else if (!pendingOverflow && overflowResize) {
        win?.removeEventListener?.('resize', overflowResize);
        win?.visualViewport?.removeEventListener?.('resize', overflowResize);
        overflowResize = null;
    }
}

// An `onlyIfVisible` notice whose words or action something laid over the column covers where they stand (a menu opened
// by a press over the column: it is what is seen and pressed there) is not shown either. It waits for that cover to
// leave, hide or move off the place it needed; a popup elsewhere covers nothing and holds nothing. The cover is the
// popup the hit lies in (ui.css `.ui-popup`), else the outermost box under <body> holding it, as a portal is.
let pendingCover = null;
let awaitingWords = false;  // an `onlyIfVisible` notice waits for the page's dictionary read (showToast)

function coverOf(stack, toast) {
    const doc = globalThis.document;
    if (typeof doc?.elementFromPoint !== 'function') return null;
    // Read where they stand, not where the notice's arrival glide (a translation, style.css `toast-in`) draws them now.
    let dx = 0, dy = 0;
    try {
        const m = new DOMMatrixReadOnly(globalThis.getComputedStyle(toast).transform);
        [dx, dy] = [m.m41 || 0, m.m42 || 0];
    } catch { /* no transform read: the boxes as drawn */ }
    const boxes = readableParts(toast).map((part) => part.getBoundingClientRect?.()).filter((r) => r?.width > 0 && r?.height > 0)
        .map((r) => ({ left: r.left - dx, right: r.right - dx, top: r.top - dy, bottom: r.bottom - dy,
            width: r.width, height: r.height }));
    for (const r of boxes) {
        const inset = Math.min(2, r.width / 2, r.height / 2);
        for (const fx of [0, 0.25, 0.5, 0.75, 1]) for (const fy of [0, 0.5, 1]) {
            const hit = doc.elementFromPoint(r.left + inset + (r.width - 2 * inset) * fx, r.top + inset + (r.height - 2 * inset) * fy);
            if (!hit || hit === doc.body || hit === doc.documentElement || stack.contains(hit)) continue;
            const popup = hit.closest?.('.ui-popup');
            let root = popup || hit;
            if (!popup) while (root.parentElement && root.parentElement !== doc.body) root = root.parentElement;
            // The places it needed are its words and its action, each its own box: the empty corner between them is
            // not one of them, so a cover that moves there has left.
            return { root, place: boxes };
        }
    }
    return null;
}

function coverGone() {
    const { root, place } = pendingCover;
    if (!root.isConnected || !root.getClientRects().length || root.closest('[hidden]')) return true;
    const r = root.getBoundingClientRect();
    return !place.some((p) => r.left < p.right && p.left < r.right && r.top < p.bottom && p.top < r.bottom);
}

// Watched while it waits: the cover's own attributes (a popup placed again writes its place there, a closing one its
// state), its parent's and <body>'s children (a popup closes by leaving), and the window's size.
function setPendingCover(cover) {
    pendingCover?.watch?.disconnect();
    if (pendingCover) globalThis.window?.removeEventListener?.('resize', refitCover);
    pendingCover = cover;
    if (!cover) return;
    globalThis.window?.addEventListener?.('resize', refitCover);
    if (typeof MutationObserver !== 'function') return;
    cover.watch = new MutationObserver(reconsiderCover);
    cover.watch.observe(cover.root, { attributes: true });
    for (const parent of new Set([cover.root.parentElement, globalThis.document?.body])) {
        if (parent) cover.watch.observe(parent, { childList: true });
    }
}

function offerAgain() {
    if (typeof CustomEvent === 'function') {
        globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:toast-held', { detail: { held: false } }));
    }
}

// The cover has gone from the place: the arrival is offered once more (no new status read).
function reconsiderCover() {
    if (pendingCover && coverGone()) refitCover();
}

// A new window size moves the column, not the popup: the place remembered no longer says where the notice would stand.
// The wait ends and the arrival is measured again where it now stands; still covered, it waits again. The offer is
// raised even under a blocking surface (a menu item that opened a dialog as the menu left): its owner then waits for
// that hold's end itself, and shows nothing under it.
function refitCover() {
    if (!pendingCover) return;
    setPendingCover(null);
    offerAgain();
}

/** The arrival that waited for room is no longer wanted (withdrawn, claimed by a peer, its owner disposed): its wait,
 *  and the window watch it kept, end. */
export function releasePendingArrival() {
    if (pendingOverflow) setPendingOverflow(0);
    if (pendingCover) setPendingCover(null);
}

function reconsiderOverflow(stack) {
    if (!pendingOverflow || pageNoticesHeld() || (stack && !pendingFits(stack))) return;
    setPendingOverflow(0);
    offerAgain();
}

const edged = new WeakSet();  // the columns whose words wear an edge now; one that fits has nothing to read or clear

// Words the column's edge cuts fade there, as any scroller's content does (docs/DESIGN.md principle 9, the shared
// `.scroll-fade-y` recipe in ui.css), and only they: the glass, the sticky close, its ring and the shadow stay whole.
// What counts is a word actually hidden, never the padding that holds the last shadow. The shared mask is laid over
// the column's window (style.css), so it ends at the screen's edge, not where the words end out of sight; the window
// is read from layout places (a toast arriving or gliding is displaced by its own transform).
function fadeCutWords(stack, scrolls) {
    if (!scrolls && !edged.has(stack)) return;
    const from = stack.scrollTop;
    const to = from + stack.clientHeight;
    let worn = false;
    for (const toast of stack.children || []) {
        const words = toast.firstElementChild;
        if (!words?.classList?.contains('toast-words') || toast.classList.contains('is-hiding')) continue;
        const box = words.getBoundingClientRect();
        const top = toast.offsetTop + box.top - toast.getBoundingClientRect().top;
        const bottom = top + box.height;
        const above = scrolls && top < from - 1 && bottom > from;
        const below = scrolls && bottom > to + 1 && top < to;
        words.toggleAttribute('data-scroll-above', above);
        words.toggleAttribute('data-scroll-below', below);
        if (above || below) {
            words.style.setProperty('--toast-view-top', `${from - top}px`);
            words.style.setProperty('--toast-view-height', `${to - from}px`);
            worn = true;
        } else {
            words.style.removeProperty('--toast-view-top');
            words.style.removeProperty('--toast-view-height');
        }
    }
    if (worn) edged.add(stack); else edged.delete(stack);
}

// The page's stack ends above the screen's bottom and scrolls past it (style.css); cut there, it is reached by
// keyboard too, as a wide table is (docs/DESIGN.md). Cut means its notices run past the column's window: the padding
// under the last one is its shadow's room, not words to scroll to. Only a cut column scrolls (style.css); one whose
// notices fit again is brought back to its start. Measured when a notice comes or goes, when the column's box changes
// size, where it is placed below a sheet and while it scrolls; room stacks keep their place.
function markCut(stack, { reconsider = true } = {}) {
    if (stack.id !== 'toast-stack') return;
    const last = [...(stack.children || [])].reverse().find((toast) => !toast.classList?.contains('is-hiding'));
    const cut = Boolean(last) && last.offsetTop + last.offsetHeight > stack.clientHeight + 0.5;
    if (!cut && stack.scrollTop > 0) stack.scrollTop = 0;
    fadeCutWords(stack, cut);
    if (cut !== stack.hasAttribute('tabindex')) {
        if (cut) {
            stack.tabIndex = 0;
            stack.setAttribute('role', 'region');
            stack.setAttribute('aria-label', 'Scrollable notices');
        } else {
            ['tabindex', 'role', 'aria-label'].forEach((name) => stack.removeAttribute(name));
        }
    }
    if (reconsider) {
        reconsiderOverflow(stack);
        reconsiderCover();
    }
}

/**
 * One toast (docs/DESIGN.md §4, owner 26.11 «A»): its words are only words, read and selected, and a press on them does
 * nothing; its close, on every toast, timed or kept, only hides it. `ttl` 0 keeps it until then. `action` ({label, run})
 * adds one button that dismisses the toast and runs: a notification's way to its source (notifications.js), a recovery
 * notice's way back (host_modules.js). `dismissLabel` names the close. Hover or focus pauses the auto-dismiss timer.
 * An error toast answers the owner's own action and plays Telegram's error haptic (haptics.js); a notice the owner did
 * not cause passes `{ haptic: false }`.
 * Optional `host` confines the stack to a room (above its composer) or to a blocking surface, whose page behind is inert.
 * Its owner calls the returned node's `dispose()` on teardown.
 */
export function showToast(message, tone = 'info', { ttl = 6000, action = null, haptic: felt = true, dismissLabel = '', host = null, onlyIfVisible = false, replace = null } = {}) {
    if (onlyIfVisible && !host && pageNoticesHeld()) return null;
    // Measured in the words the reader sees (`translateNow` below): while the page's own read of its dictionary has not
    // answered, those words are not known, and English ones may fit where the page's own would not. It waits for that
    // read and is offered once more then (no new status read).
    if (onlyIfVisible && !host && bootReadUnanswered()) {
        if (!awaitingWords) {
            awaitingWords = true;
            pendingBootRead()?.then(() => { awaitingWords = false; offerAgain(); });
        }
        return null;
    }
    const stack = getStack(host);
    const observer = host ? null : stackObservers.get(stack) || null;
    const toast = document.createElement('div');
    const cleanTone = normalizeTone(tone || 'info', 'info');
    if (felt && cleanTone === 'danger') haptic('error');
    toast.className = `toast toast-${cleanTone}`;
    toast.setAttribute('role', cleanTone === 'danger' ? 'alert' : 'status');
    // The words keep their own box beside the controls; the page column's shared edge masks only it.
    const words = document.createElement('span');
    words.className = 'toast-words scroll-fade-y';
    toast.append(words);
    words.textContent = message || '';
    let timer = 0;
    let removalTimer = 0;
    let hovered = false;
    let focused = false;
    let observed = false;
    const clear = () => { if (timer) { clearTimeout(timer); timer = 0; } };
    const dispose = ({ quiet = false } = {}) => {
        clear();
        clearTimeout(removalTimer);
        globalThis.window?.removeEventListener?.('pagehide', onPageHide);
        if (observed) {
            observed = false;
            observer.unobserve(toast);
        }
        toast.remove();
        if (quiet) return;
        syncHeld();
        markCut(stack);
        if (!host) placeStack();
    };
    const onPageHide = () => dispose();
    toast.dispose = dispose;
    const dismiss = () => {
        clear();
        globalThis.window?.removeEventListener?.('pagehide', onPageHide);
        if (toast.classList.contains('is-hiding')) return;
        // A control leaves with its notice: the surface hosting it keeps the focus, and with it its trap (a Tab from the
        // page's body would reach what lies under a sheet).
        if (host && toast.contains(globalThis.document?.activeElement)) host.focus?.({ preventScroll: true });
        // It fades where it stood, out of the column, while the toasts that stay glide into its place at once: the
        // shift is measured here, the glide is the stylesheet's (none with reduced motion).
        const stay = [...(stack.children || [])].filter((el) => el !== toast);
        const before = stay.map((el) => el.offsetTop);
        Object.assign(toast.style, { position: 'absolute', top: `${toast.offsetTop}px`, left: `${toast.offsetLeft}px`, width: `${toast.offsetWidth}px` });
        toast.classList.add('is-hiding');
        const moved = stay.filter((el, i) => {
            const shift = before[i] - el.offsetTop;
            if (shift) { el.style.setProperty('--toast-shift', `${shift}px`); el.setAttribute('data-gliding', ''); }
            return shift !== 0;
        });
        void stack.offsetHeight;  // the shifted places are where the glide starts
        moved.forEach((el) => el.removeAttribute('data-gliding'));
        removalTimer = setTimeout(dispose, 180);
    };
    // A held notice has no time running: `rearm` starts it when the notice can be seen.
    const arm = () => {
        clear();
        if (ttl > 0 && !hovered && !focused && !toast.classList?.contains?.('is-hiding') && !stack.hasAttribute?.('data-held')) {
            timer = setTimeout(dismiss, ttl);
        }
    };
    if (action?.label && typeof action.run === 'function') {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'btn btn-sm btn-default toast-action';
        button.textContent = action.label;
        // The notice leaves over 180 ms and its button takes another Enter meanwhile: one notice, one act.
        button.addEventListener('click', (event) => {
            event.stopPropagation();
            dismiss();
            action.run();
        }, { once: true });
        toast.append(button);
    }
    // Every notice has its own visible, keyboard-reachable way out: the quiet icon control (the shared small capsule
    // without a body, its reach a finger's minimum under a coarse pointer). It hides the notice and nothing else: it
    // answers no question and runs no action.
    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'btn btn-ghost btn-sm toast-dismiss';
    close.setAttribute('aria-label', dismissLabel || tr('toast.dismiss', 'Dismiss notice'));
    close.innerHTML = SHELL_ICONS.close;
    close.addEventListener('click', (event) => {
        event.stopPropagation();
        dismiss();
    });
    toast.append(close);
    const savedScroll = (!host && onlyIfVisible) ? (Number(stack.scrollTop) || 0) : 0;
    if (replace && replace.parentElement === stack) replace.dispose?.({ quiet: true });
    stack.appendChild(toast);
    // A notice measured as shown is measured in the words the reader sees: the overlay translates it now, not at its
    // next frame, where longer words could carry its action past the column's end after it was counted.
    if (!host && onlyIfVisible) translateNow(toast);
    if (observer) {
        observer.observe(toast);
        observed = true;
    }
    if (!host && onlyIfVisible && stack.scrollTop !== savedScroll) stack.scrollTop = savedScroll;
    syncHeld();
    markCut(stack, { reconsider: false });
    if (!host) placeStack();
    const held = onlyIfVisible && !host && Boolean(stack.hasAttribute?.('data-held'));
    const overflowed = onlyIfVisible && !host && !held && unreadableInScrollport(stack, toast);
    const covered = onlyIfVisible && !host && !held && !overflowed ? coverOf(stack, toast) : null;
    if (held || overflowed || covered) {
        if (held) pendingFit = lastNatural;
        const need = overflowed ? (readableExtent(toast) || Number(toast.offsetHeight) || 1) : 0;
        if (observed) {
            observed = false;
            observer.unobserve(toast);
        }
        toast.remove();
        if (stack.scrollTop !== savedScroll) stack.scrollTop = savedScroll;
        markCut(stack, { reconsider: false });
        if (overflowed) setPendingOverflow(need);
        setPendingCover(covered);
        return null;
    }
    if (!host && onlyIfVisible) {
        setPendingOverflow(0);
        setPendingCover(null);
    }
    if (ttl > 0) {
        toast.addEventListener('pointerenter', () => { hovered = true; clear(); });
        toast.addEventListener('pointerleave', () => { hovered = false; arm(); });
        toast.addEventListener('focusin', () => { focused = true; clear(); });
        toast.addEventListener('focusout', (event) => { focused = Boolean(toast.contains?.(event.relatedTarget)); arm(); });
        globalThis.window?.addEventListener?.('pagehide', onPageHide, { once: true });
        // Held or released: a hover or focus from before the modal says nothing about the notice now.
        toast.rearm = () => { hovered = false; focused = false; arm(); };
        arm();
    }
    return toast;
}
