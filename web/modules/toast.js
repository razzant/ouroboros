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
// a layer's `inert` come or go, which changes whether a room sheet or a composer is seen beside the page's column
// (`noticesBelow`, `composersAcross`), and Back to reading shown or hidden above a composer.
let modalWatch = null, watchedDoc = null;
// Last modal cover (`pageCovered`), current wait (`pageHeld`, even before the stack mounts) and a held `onlyIfVisible`
// notice's measured box (`pendingFit`). `placeStack` owns the available-room rules.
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

// An empty column can keep its last modal's marker after its watch stops; only room still owed can hold an empty column.
export function pageNoticesHeld(doc = globalThis.document) {
    const stack = doc?.getElementById?.('toast-stack');
    return Boolean((stack?.firstElementChild || roomless) && stack?.hasAttribute?.('data-held')) || modalSurfaces(doc).length > 0;
}

const anyToastMounted = (doc) => [...(doc?.querySelectorAll?.('.toast-stack') || [])].some((stack) => stack.firstElementChild);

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
            // A `hidden` change matters on the blocker itself or a box containing it, not on a child merely inside it;
            // on a float above a composer (Back to reading) it moves where the page's column ends.
            if (target?.matches?.(blocker) || target?.querySelector?.(blocker)) sync = true;
            else if (target?.matches?.(FLOATS)) place = true;
        }
        if (sync) syncHeld();
        if (place) placeNoticesSoon();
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
    if (mounted || pageWatches > 0 || pendingOverflow) connectModalWatch(doc);
    else disconnectModalWatch();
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

// A room's search, work list, consciousness sheet or outage strip under its bar (`noticesBelow`) has the corner
// while it is visible. The page's stack stands below what it would cross, and returns when that surface leaves,
// shrinks, moves away or is covered. Start at the column's own place so no placement feeds on its previous result.
// One watch over every such surface, its containing box and its room: a surface changes as it opens, closes or grows,
// and its room resizes with the window or sidebar, which can move a fixed-width surface without resizing it. The
// same watch holds the composers the column is placed against, which grow and shrink with a draft, a reply or files
// while no other box changes, and come back from nothing with their room. Whatever arrives or leaves sliding (a sheet,
// a Project laid over Main) is read again where its motion ends; ↓ where its class shows or hides it (`downMoved`); a
// layer's inert and Back's `hidden` where the page's watch above sees them; a dictation's offer where its composer says
// so (`ouro:composer-reserve`); the screen's height where the visible viewport resizes (a phone's keyboard).
// The outage strip and the history edge (chat_render_batch.js) cover nothing in their room. Only crossing the
// exposure boundary below a sheet or the bar, not each scroll, asks for placement beside the history edge.
const sheets = new Map();  // a room's surface -> [itself, the box it is laid out in, its room, its feed, `flow`]
const FEEDS = '#chat-messages, .chat-messages';
let viewWatch = null, viewTop;
const COMPOSERS = '#chat-input-area, .chat-input-area';
// What floats above a composer as its own controls (style.css, composer_fold.js): ↓ to the latest (Retry once a read
// of the latest failed), Back to reading on its baseline, a dictation's offer, each counted where it is shown when the
// stack is placed. ↓ comes and goes by opacity alone, its place laid out drawn or not: below a sheet that place is kept
// for it, as composer_fold.js keeps it, so the column does not jump as the reader leaves the latest and returns;
// elsewhere a ↓ not shown takes no room from the column, and where it would end the column is measured with the rest
// (`placed`), so showing or hiding it reads nothing (`downMoved`).
const FLOATS = '.chat-scroll-bottom-btn, .rw-back, .voice-offer';
const composers = new Set();  // the composers the column is placed against now, the hidden ones too
const MOVES = ['resize', 'ouro:host-chrome', 'transitionend', 'animationend'];
let sheetWatch = null, placing = false, lowered = false;
// Last placement for ↓: screen end (`own`), end without ↓ (`bare`), end at each ↓ (`downs`), column top (`from`),
// space its first notice needs (`need`) and lift already written (`lift`).
let placed = null;

// What of the room lies at a point for placement. A temporary menu portal or floating command does not replace the
// room beneath it. Actual notice coverage is checked separately by coverOf, using the unfiltered hit.
function roomAt(x, y, stack) {
    return globalThis.document.elementsFromPoint(x, y)
        .find((node) => !stack.contains(node)
            && !node.closest?.('.ui-popup, .btn-float, body > [role="menu"]:not(dialog, [aria-modal="true"])'));
}

// A sheet holds the stack only where it is seen: not made inert by a layer (the phone's drawer) nor lying under one
// (a Project beside Main, slid over it), read where the sheet and the stack's own place cross.
function seen(sheet, box, at, stack) {
    if (!sheet.getClientRects().length || sheet.closest('[inert]')) return false;
    const doc = globalThis.document;
    if (typeof doc.elementsFromPoint !== 'function') return true;
    const x = (Math.max(box.left, at.left) + Math.min(box.right, at.right)) / 2;
    const y = (Math.max(box.top, at.top) + Math.min(box.bottom, at.bottom)) / 2;
    const over = roomAt(x, y, stack);
    return !over || sheet.contains(over);
}

// Test what is still exposed before using its unscrolled place. The feed runs under the bar and its open sheets.
function standing(surface, feed, edge) {
    const { left, right, top, bottom } = surface.getBoundingClientRect();
    let scrolled = 0;
    if (feed) {
        const clip = feed.getBoundingClientRect();
        // At exact contact IntersectionObserver already counts the edge as intersecting, even on the way in.
        if (bottom < Math.max(edge, clip.top) || top > clip.bottom || right <= left || bottom <= top) return null;
        // The reading owner (chat_reading_position.js) draws this margin during a gesture instead of writing scrollTop.
        // Undo both, so exchanging the margin for scroll at rest does not change the reserved place.
        scrolled = feed.scrollTop - (parseFloat(feed.style.getPropertyValue('--feed-owed')) || 0);
    }
    return { left, right, top: top + scrolled, bottom: bottom + scrolled };
}

// The browser notifies placement at the same crossing as `standing`. On first paint or a change of window or insets,
// placement reads the current boxes itself; it need not wait for the observer's initial report.
function watchHistoryEdges(top) {
    if (viewWatch && viewTop === top) return;
    viewWatch?.disconnect();
    viewWatch = null;
    if (!Number.isFinite(top) || typeof IntersectionObserver !== 'function') return;
    const edges = [...sheets.values()].filter(([, , , feed]) => feed);
    if (!edges.length) return;
    viewTop = top;
    // Use this document's viewport also in a cross-origin host frame, where the implicit root ignores rootMargin.
    const rootMargin = `${-top}px 0px 0px`;
    try { viewWatch = new IntersectionObserver(placeNoticesSoon, { root: globalThis.document, rootMargin }); } catch (error) {
        if (!(error instanceof TypeError)) throw error;  // older engines accept only an Element root
        viewWatch = new IntersectionObserver(placeNoticesSoon, { rootMargin });
    }
    for (const [edge] of edges) viewWatch.observe(edge);
}

// The column's box where it stands of itself; an empty one as the notice waiting for room or sight would stand in it
// (held, too tall for the window it was given, or not seen there), so what it waits on is still read as it was given.
function naturalBox(stack) {
    if (stack.firstElementChild) return stack.getBoundingClientRect();
    const fit = pendingFit || pendingCover?.box || pendingOverflow?.box;
    if (!fit) return null;
    const raw = stack.getBoundingClientRect();
    const rtl = globalThis.getComputedStyle?.(stack)?.direction === 'rtl';
    const left = rtl ? raw.left : raw.right - fit.width;
    return { top: raw.top, bottom: raw.top + fit.height, left, right: left + fit.width, width: fit.width, height: fit.height };
}

// Try lower ends first: moving past one surface may put the column across another that the natural box did not reach,
// or across its still exposed part. The room beneath an overlay has no claim on the corner where it cannot take a press.
function surfacesBelow(stack, at, end, gap, boxes) {
    const trial = { left: at.left, right: at.right, top: at.top, bottom: at.bottom };
    const below = [];
    for (const entry of boxes.filter(([, , box]) => box).sort((a, b) => a[2].bottom - b[2].bottom)) {
        const [sheet, , box] = entry;
        if (trial.top >= trial.bottom) break;
        if (box.left >= trial.right || trial.left >= box.right || box.top >= trial.bottom || trial.top >= box.bottom
            || !seen(sheet, box, trial, stack)) continue;
        below.push(entry);
        trial.top = Math.ceil(box.bottom) + gap;
        trial.bottom = Math.min(trial.top + at.height, Number.isFinite(end) ? end : Infinity);
    }
    return below;
}

function roomClearance(stack, at, end) {
    if (!at || !sheets.size) { watchHistoryEdges(); return []; }
    const gap = parseFloat(globalThis.getComputedStyle?.(stack)?.getPropertyValue?.('--space-2')) || 0;
    const fixed = [], history = [];
    for (const entry of sheets.values()) (entry[3] ? history : fixed).push(entry);
    const boxes = fixed.map(([surface, , room, , flow]) => [surface, room, standing(surface), flow]);
    const baseline = surfacesBelow(stack, at, end, gap, boxes);
    // Measure exposure independently of the history reserve, which must not keep itself held or observed lower down.
    const floor = baseline.filter(([, , , flow]) => !flow).at(-1)?.[2].bottom ?? at.top;
    watchHistoryEdges(floor);
    const exposed = history.map(([surface, , room, feed, flow]) => [feed, room, standing(surface, feed, floor), flow]);
    return exposed.some(([, , box]) => box) ? surfacesBelow(stack, at, end, gap, boxes.concat(exposed)) : baseline;
}

// The composers the column crosses where it stands of itself: one shown across it, not made inert by a layer (the
// phone's drawer) nor lying under one (a Project slid over Main), read where its body and the column cross (`roomAt`).
// Every composer is returned for the watch: one in a hidden room comes back from nothing.
function composersAcross(at, stack) {
    const doc = globalThis.document;
    const bodies = [...(doc?.querySelectorAll?.('.chat-input-wrap') || [])].map((wrap) => [wrap.closest?.(COMPOSERS) || wrap, wrap]);
    const shown = bodies.filter(([area, wrap]) => {
        if (!area.getClientRects?.().length || area.closest?.('[inert]')) return false;
        const box = wrap.getBoundingClientRect();
        if (!(box.height > 0) || box.right <= at.left || at.right <= box.left) return false;
        if (typeof doc.elementsFromPoint !== 'function') return true;
        const x = (Math.max(box.left, at.left) + Math.min(box.right, at.right)) / 2;
        const over = roomAt(x, box.top + box.height / 2, stack);
        return !over || area.contains(over);
    });
    return { shown: shown.map(([area]) => area), all: bodies.map(([area]) => area) };
}

// What of a notice must show for it to be read and dismissed at all: its close (sticky, it stays in a cut column's
// window) with its reach under a finger (ui.css: 8px past its 28px, the 44px touch minimum; none for a mouse), and its
// first line, from the column's start. Read from layout, which a sticky close or a glide does not move.
function firstReach(toast) {
    const read = (el, pseudo) => (el ? globalThis.getComputedStyle?.(el, pseudo) : null);
    const words = read(toast.querySelector?.(':scope > .toast-words'));
    const close = toast.querySelector?.(':scope > .toast-dismiss');
    const reach = Math.max(0, -parseFloat(read(close, '::after')?.bottom) || 0);
    const height = parseFloat(words?.lineHeight);
    const line = String(words?.lineHeight).endsWith('px') ? height : (height || 1.2) * (parseFloat(words?.fontSize) || 0);
    return (Number(toast.offsetTop) || 0) + (parseFloat(read(toast)?.paddingTop) || 0)
        + Math.max((Number(close?.offsetHeight) || 0) + reach, (parseFloat(words?.paddingTop) || 0) + line);
}

function placeStack({ reconsider = true } = {}) {
    placing = false;
    const stack = globalThis.document?.getElementById?.('toast-stack');
    if (!stack?.style || typeof stack.getBoundingClientRect !== 'function') return;
    // The reader's place in a cut column: the column measured at its own place is a larger window, whose shorter
    // scroll would clamp it; it is given back once the column stands where it goes.
    const read = stack.scrollTop;
    stack.style.setProperty('--toast-top', '');
    stack.style.setProperty('--toast-lift', '');
    const at = naturalBox(stack);
    // Where the screen ends the column at its own place (style.css: above the screen's bottom, a phone's keyboard); a
    // column no engine lays out has no such end, and nothing is placed against it.
    const own = at ? at.top + parseFloat(globalThis.getComputedStyle?.(stack)?.maxHeight) : NaN;
    const below = roomClearance(stack, at, own);
    lowered = below.length > 0;
    const open = below.filter(([, , , flow]) => !flow);  // the sheets among them
    roomless = false;
    lastNatural = null;
    // The composers of the rooms of those sheets (a Project panel keeps its other rooms there, hidden), and those the
    // column crosses.
    const sheetAreas = open.flatMap(([, room]) => [...(room?.querySelectorAll?.(COMPOSERS) || [])]);
    const across = Number.isFinite(own) ? composersAcross(at, stack) : { shown: [], all: [] };
    // A notice never stands on the sheet (owner 30.11.2026: a sheet covers what lies under it while it owns the
    // interaction), nor on a composer it would cross (a notice leaves other available controls reachable: the
    // composer's capsules, field and Send, and what floats above it; a typing room's search ends right above its
    // composer). The column ends where the screen ends it or where such a composer begins where it stands higher
    // (--toast-lift), its later notices scrolling there. Below a sheet its first notice needs a whole place; elsewhere a
    // place to read and dismiss it (its close and first line), the rest of it scrolling in the column. Where even that is
    // not left, the stack waits, held as under a modal, until the room returns: the keyboard goes down, the window
    // grows, the sheet shrinks, moves or closes, the composer shrinks, which resizes what is watched.
    const top = lowered ? Math.ceil(below.at(-1)[2].bottom) : at?.top;
    const downs = new Map();
    const bare = Math.min(own, ...[...sheetAreas, ...across.shown].map((area) => composerStart(area, at, top, !open.length && downs)));
    const end = downsEnd({ bare, downs });
    if (lowered) stack.style.setProperty('--toast-top', `calc(${top}px + var(--space-2))`);
    const lift = own - end > 0 ? own - end : 0;
    if (lift) stack.style.setProperty('--toast-lift', `${lift}px`);
    const first = [...stack.children].find((toast) => !toast.classList.contains('is-hiding'));
    if (first) {
        pendingFit = null;
        lastNatural = { width: at.width, height: at.height, whole: first.offsetTop + first.offsetHeight, reach: firstReach(first) };
    }
    const fit = first ? lastNatural : pendingFit;
    const need = (open.length ? fit?.whole : fit?.reach) || 0;
    const from = need > 0 ? stack.getBoundingClientRect().top : NaN;
    roomless = need > 0 && from + need > end + 0.5;
    placed = { own, bare, downs, from, need, lift };
    if (!roomless) pendingFit = null;
    watchComposers([...new Set([...sheetAreas, ...across.all])]);
    if (stack.scrollTop !== read) stack.scrollTop = read;
    hold(stack, pageCovered || roomless);
    // Its cut is measured again where it now stands: a room that changed only in the shadow's padding (style.css caps
    // it to the room) resizes no content box the stack's own watch sees, and a notice let go shows no edge of the
    // column it waited in.
    markCut(stack, { reconsider });
}

// Where a composer begins for the column (`at`) whose place starts at `top` (the sheets' bottom, or its own top): its
// own top, or the top of a float of its own shown above it across the column. Below a sheet ↓ keeps its place shown or
// not; elsewhere (`downs`) each ↓ is set aside with where it would end the column, which `downsEnd` takes while it is
// shown. One wholly above that start leaves the column alone; one that reaches from above it leaves the column no place.
function composerStart(area, at, top, downs) {
    const box = area.getBoundingClientRect();
    if (!box.height || box.bottom <= top) return Infinity;
    let start = box.top;
    for (const el of area.querySelectorAll(FLOATS)) {
        if (!el.getClientRects().length || globalThis.getComputedStyle?.(el)?.visibility === 'hidden') continue;
        const f = el.getBoundingClientRect();
        if (f.bottom <= top || f.left >= at.right || at.left >= f.right) continue;
        if (downs && el.matches('.chat-scroll-bottom-btn')) downs.set(el, Math.max(top, f.top));
        else start = Math.min(start, f.top);
    }
    return Math.max(top, start);
}

// The column's end as each ↓ measured with it stands now: the lesser of its end without one and theirs that are shown.
function downsEnd({ bare, downs }) {
    return Math.min(bare, ...[...downs].filter(([down]) => down.classList.contains('visible')).map(([, start]) => start));
}

// ↓'s own fade moves nothing (`downMoved` placed the column as its class changed); every other motion's end does.
function moved(event) {
    if (!event?.target?.closest?.('.chat-scroll-bottom-btn')) placeNoticesSoon();
}

// One watch, made with the first room sheet or composer to place the column against.
function ensureWatch() {
    if (!sheetWatch && typeof ResizeObserver === 'function') {
        const win = globalThis.window;
        sheetWatch = new ResizeObserver(resizeAgainst);
        MOVES.forEach((type) => win?.addEventListener?.(type, moved));
        win?.visualViewport?.addEventListener?.('resize', placeNoticesSoon);
        // A composer's own word that what floats above it changed (an event that does not bubble passes the window on
        // its way in).
        win?.addEventListener?.('ouro:composer-reserve', placeNoticesSoon, true);
    }
    return sheetWatch;
}

// The watch leaves with the last room sheet and composer it holds, and the window's listeners with it.
function releaseWatch() {
    if (!sheetWatch) return;
    const win = globalThis.window;
    sheetWatch.disconnect();
    sheetWatch = null;
    viewWatch?.disconnect();
    viewWatch = null;
    MOVES.forEach((type) => win?.removeEventListener?.(type, moved));
    win?.visualViewport?.removeEventListener?.('resize', placeNoticesSoon);
    win?.removeEventListener?.('ouro:composer-reserve', placeNoticesSoon, true);
}

// The watch holds the composers the column is placed against, and only while there is a column to place: one that
// comes is watched (its first report places the stack again, where it already stands), one no longer there is let go
// unless a room sheet's watch holds it. Its border box: a keyboard closing in place gives the composer back its air
// while what it holds keeps its size.
function watchComposers(areas) {
    if (areas.length && !ensureWatch()) return;
    const now = new Set(areas);
    const kept = new Set([...sheets.values()].flat());
    let changed = false;
    for (const area of composers) if (!now.has(area)) {
        if (!kept.has(area)) sheetWatch?.unobserve?.(area);
        composers.delete(area);
        changed = true;
    }
    for (const area of now) if (!composers.has(area)) {
        sheetWatch.observe(area, { box: 'border-box' });
        composers.add(area);
        changed = true;
    }
    if (changed) watchDowns();
    if (!composers.size && !sheets.size) releaseWatch();
}

// ↓ comes and goes by its class alone (chat.js `updateScrollButton`; style.css draws it by opacity, at once under
// reduced motion), which resizes no box and, without a motion, ends none: the ↓ of each composer the column is placed
// against is watched for that class, and only while it is (`watchComposers`).
let downWatch = null;
function watchDowns() {
    downWatch?.disconnect?.();
    if (!composers.size || typeof MutationObserver !== 'function') return;
    downWatch ||= new MutationObserver(downMoved);
    for (const area of composers) {
        const down = area.querySelector?.('.chat-scroll-bottom-btn');
        if (down) downWatch.observe(down, { attributes: true, attributeFilter: ['class'] });
    }
}

// A write during resize delivery would change the page's column above a box already reported. Let go of its watch
// for the write; the first report when it is taken up again marks the column's cut but places nothing more.
let rewatch = 0, retaken = false;
function pauseStackWatch(stack) {
    const watch = stackObservers.get(stack);
    watch?.disconnect();
    if (watch && !rewatch) rewatch = requestAnimationFrame(() => {
        rewatch = 0;
        if (!stack.isConnected) return;
        [stack, ...stack.children].forEach((el) => watch.observe(el));
        retaken = true;
        requestAnimationFrame(() => { retaken = false; });
    });
}

// The composer lays out independently of the fixed page column. Re-place before paint when it resizes: ↓ can move
// without changing class, and a class change in the feed's own resize delivery may have used the previous geometry.
function resizeAgainst(entries) {
    const stack = globalThis.document?.getElementById?.('toast-stack');
    if (stack?.firstElementChild && entries.some(({ target }) => composers.has(target))) {
        pauseStackWatch(stack);
        placeStack();
    } else placeNoticesSoon();
}

// ↓ shown or hidden ends the column where the last placement measured it would (`placed`): shown, before the frame
// that shows it paints, so it is never drawn under the column; hidden, its room given back. Below a sheet its place is
// kept for it either way. Nothing is read here: the feed shows and hides ↓ as it scrolls, and a feed's scroll never
// forces layout (docs/development/11-design-system.md). A first notice left no room for its close and first line waits
// at once, as `placeStack` holds it (a hold reads nothing); one given its room back is let go where the next placement
// measures it. A feed can also show or hide ↓ during resize delivery, so pause the column's watch here too.
function downMoved() {
    const stack = globalThis.document?.getElementById?.('toast-stack');
    if (!placed?.downs.size || !stack?.style) return;
    const end = downsEnd(placed);
    const lift = placed.own - end > 0 ? placed.own - end : 0;
    if (lift === placed.lift) return;
    placed.lift = lift;
    pauseStackWatch(stack);
    stack.style.setProperty('--toast-lift', lift ? `${lift}px` : '');
    const cramped = placed.need > 0 && placed.from + placed.need > end + 0.5;
    if (cramped && !roomless) {
        roomless = true;
        hold(stack, true);
    } else if (!cramped && roomless) placeNoticesSoon();
}

// Deferred placement runs only for a page notice or one waiting for room or sight, beside room sheets or composers, or a
// stack still lowered. In particular, the column's own watch never re-places it inside its delivery.
export function placeNoticesSoon() {
    const stack = globalThis.document?.getElementById?.('toast-stack');
    if (placing || !(lowered || ((sheets.size || composers.size) && (pendingFit || pendingOverflow || pendingCover || stack?.firstElementChild)))) return;
    placing = true;
    requestAnimationFrame(() => placeStack());
}

/** Keep page notices clear of an existing room surface while shown; `flow` for one that lies in the room's own flow and
 *  covers nothing. Dispose it when that surface leaves. */
export function noticesBelow(sheet, { flow = false } = {}) {
    if (!ensureWatch()) return () => {};
    // The search hangs beside its room's feed, the work list and the consciousness sheet in their bar's anchor: the
    // room is the page or the Project panel around either, as composer_fold.js and keyboard_viewport.js find it.
    const box = sheet.parentElement;
    const room = sheet.closest?.('#page-chat, .project-panel') || box;
    // A history's top moves with its feed's reserve under the bar, which changes the feed's content box alone.
    const feed = flow ? sheet.closest?.(FEEDS) : null;
    const watched = [...new Set([sheet, box, room, feed])].filter(Boolean);
    sheets.set(sheet, [sheet, box, room, feed, flow]);
    watched.forEach((el) => sheetWatch.observe(el, { box: el === feed ? 'content-box' : 'border-box' }));
    if (feed) viewWatch?.observe(sheet);
    placeNoticesSoon();
    return () => {
        if (!sheets.delete(sheet)) return;
        viewWatch?.unobserve(sheet);
        const kept = new Set([...sheets.values()].flat());
        watched.filter((el) => !kept.has(el) && !composers.has(el)).forEach((el) => sheetWatch?.unobserve?.(el));
        placeStack();
        if (!sheets.size && !composers.size) releaseWatch();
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
        const observer = new ResizeObserver(() => { markCut(stack); if (!retaken) placeNoticesSoon(); });
        observer.observe(stack);
        stackObservers.set(stack, observer);
    }
    return stack;
}

// What an `onlyIfVisible` notice must show to count as shown: the boxes of its words and its one way on (an action).
function readableBoxes(toast) {
    return [':scope > .toast-words', ':scope > .toast-action'].map((part) => toast.querySelector?.(part)?.getBoundingClientRect?.())
        .filter((r) => r?.width > 0 && r?.height > 0);
}

// The extent of a mounted notice's readable parts, from its top: read against the notice's own box, which carries the
// same arrival glide (a translation) as they do, so the glide cancels out.
function readableExtent(toast) {
    if (typeof toast?.getBoundingClientRect !== 'function') return 0;
    const { top } = toast.getBoundingClientRect();
    return Math.max(0, ...readableBoxes(toast).map((r) => r.bottom - top));
}

// Where a notice ends in the column, where the last one not on its way out does, and where in the window the next follows.
const endOf = (toast) => (Number(toast?.offsetTop) || 0) + (Number(toast?.offsetHeight) || 0);
const liveEnd = (stack) => endOf([...(stack.children || [])].reverse().find((el) => !el.classList?.contains?.('is-hiding')));
const nextAt = (stack) => (stack.getBoundingClientRect?.()?.top || 0) + liveEnd(stack);

// Whether a mounted notice's words and action lie whole in the column's visible window (its scrollport: the
// column clips at its padding box, so its shadow room below counts, never what is scrolled past). A notice a single
// pixel row of which shows, or whose action the column's end cuts, is not shown: no one read it or can press it.
// A laid-out notice in a column measured at no height (a window too short for any room) shows nothing; only a
// column or notice without a measured box at all (no layout to read) is taken as it stands. `lower`: that much under it.
function unreadableInScrollport(stack, toast, lower = 0) {
    if (typeof stack?.clientHeight !== 'number' || !(Number(toast?.offsetHeight) > 0)) return false;
    const viewH = stack.clientHeight;
    if (!(viewH > 0)) return true;
    const from = Number(stack.scrollTop) || 0;
    const top = (Number(toast.offsetTop) || 0) + lower;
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
    if (Math.abs(pageWidth() - pendingOverflow.width) > 0.5) return true;
    const last = liveEnd(stack);
    const style = globalThis.getComputedStyle?.(stack);
    const gap = parseFloat(style?.rowGap || '0') || 0;
    const top = last ? last + gap : 0;
    const cap = parseFloat(style?.maxHeight);  // `none` or no style read: no cap; a cap of 0 holds nothing
    const view = Number.isFinite(cap) ? Math.max(cap, 0) : Infinity;
    const from = Number(stack.scrollTop) || 0;
    return top >= from - 0.5 && top + pendingOverflow.need <= from + view + 0.5;
}

// A wait's listener, kept while it stands (`on`) and let go with it; asked again, an engine still keeps one.
const listen = (on, target, type, hear) => target?.[on ? 'addEventListener' : 'removeEventListener']?.(type, hear);

// While a notice waits for room the window's size is watched as well: a column shorter than its cap keeps its box as
// the window grows, so the column's own watch says nothing then. The column's box with the notice (`box`) keeps the end
// it was given in place while it waits (`naturalBox`).
function overflowResize() {
    const stack = globalThis.document?.getElementById?.('toast-stack');
    if (stack) markCut(stack); else reconsiderOverflow(null);
}
function setPendingOverflow(need, box = null) {
    pendingOverflow = need > 0 ? { need, width: pageWidth(), box } : null;
    const win = globalThis.window;
    for (const target of [win, win?.visualViewport]) listen(pendingOverflow, target, 'resize', overflowResize);
}

// An `onlyIfVisible` notice whose words or action are not seen where they stand is not shown either, and waits. Where a
// pinch or a phone's keyboard leaves another part of the window in sight: until that part holds them whole. Under a box
// laid over the column (a menu opened by a press over it: it is what is seen and pressed there): until that cover
// (`root`) leaves, hides or moves off the place; a popup elsewhere covers nothing and holds nothing. The cover is the
// popup the hit lies in (ui.css `.ui-popup`), else the outermost box under <body> holding it, as a portal is.
let pendingCover = null;
let awaitingWords = false;  // an `onlyIfVisible` notice waits for the page's dictionary read (showToast)

// Where those boxes stand (`lower`: that much under it), not where the notice's arrival glide (a translation, style.css
// `toast-in`) draws them now.
function readablePlace(toast, lower = 0) {
    let dx = 0, dy = 0;
    try {
        const m = new DOMMatrixReadOnly(globalThis.getComputedStyle(toast).transform);
        [dx, dy] = [m.m41 || 0, m.m42 || 0];
    } catch { /* no transform read: the boxes as drawn */ }
    return readableBoxes(toast).map((r) => ({ left: r.left - dx, right: r.right - dx, top: r.top - dy + lower,
        bottom: r.bottom - dy + lower, width: r.width, height: r.height }));
}

// Whether any of that place lies outside the part of the window in sight, given in the same coordinates (none: all of it).
function outOfSight(place) {
    const { offsetLeft: x = 0, offsetTop: y = 0, width = Infinity, height = Infinity } = globalThis.window?.visualViewport || {};
    return place.some((r) => r.left < x - 0.5 || r.right > x + width + 0.5 || r.top < y - 0.5 || r.bottom > y + height + 0.5);
}

function coverOf(stack, toast) {
    const doc = globalThis.document, place = readablePlace(toast), box = lastNatural;
    if (outOfSight(place)) return { place, box };
    if (typeof doc?.elementFromPoint !== 'function') return null;
    for (const r of place) {
        const inset = Math.min(2, r.width / 2, r.height / 2);
        for (const fx of [0, 0.25, 0.5, 0.75, 1]) for (const fy of [0, 0.5, 1]) {
            const hit = doc.elementFromPoint(r.left + inset + (r.width - 2 * inset) * fx, r.top + inset + (r.height - 2 * inset) * fy);
            if (!hit || hit === doc.body || hit === doc.documentElement || stack.contains(hit)) continue;
            const popup = hit.closest?.('.ui-popup');
            let root = popup || hit;
            if (!popup) while (root.parentElement && root.parentElement !== doc.body) root = root.parentElement;
            // The places it needed are its words and its action, each its own box: the empty corner between them is
            // not one of them, so a cover that moves there has left.
            return { root, place, box };
        }
    }
    return null;
}

function coverGone() {
    const { root, place } = pendingCover;
    if (!root) return !outOfSight(place);
    if (!root.isConnected || !root.getClientRects().length || root.closest('[hidden]')) return true;
    const r = root.getBoundingClientRect();
    return !place.some((p) => r.left < p.right && p.left < r.right && r.top < p.bottom && p.top < r.bottom);
}

// Watched while it waits, beside the column (`markCut`): the window's size; with no cover, the visible part as it moves or
// changes size; else the cover's own attributes (a popup placed again writes its place there, a closing one its state)
// and its parent's and <body>'s children (a popup closes by leaving).
function setPendingCover(cover) {
    pendingCover?.watch?.disconnect();
    pendingCover = cover;
    const win = globalThis.window, root = cover?.root;
    listen(cover, win, 'resize', refitCover);
    for (const type of ['scroll', 'resize']) listen(cover && !root, win?.visualViewport, type, reconsiderCover);
    if (!root || typeof MutationObserver !== 'function') return;
    cover.watch = new MutationObserver(reconsiderCover);
    cover.watch.observe(root, { attributes: true });
    for (const parent of new Set([root.parentElement, globalThis.document?.body])) {
        if (parent) cover.watch.observe(parent, { childList: true });
    }
}

function offerAgain() {
    if (typeof CustomEvent === 'function') {
        globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:toast-held', { detail: { held: false } }));
    }
}

// The place is in sight, or the cover has gone from it: the arrival is offered once more (no new status read).
function reconsiderCover() {
    if (pendingCover && coverGone()) refitCover();
}

// A new window size moves the column, not the popup; a notice that comes, leaves or grows, or the column placed elsewhere,
// moves the arrival's place in it (`markCut`): the place remembered no longer says where the notice would stand. The wait
// ends and the arrival is measured again where it now stands; still covered, it waits again. The offer is raised even
// under a blocking surface (a menu item that opened a dialog as the menu left): its owner then waits for that hold's end
// itself, and shows nothing under it.
function refitCover() {
    if (!pendingCover) return;
    setPendingCover(null);
    offerAgain();
}

/** The arrival that waited for room or sight is no longer wanted (withdrawn, claimed by a peer, its owner disposed): its wait,
 *  and the window watch it kept, end, and the column is placed without it (the hold and the composers' watch it alone
 *  kept are let go). */
export function releasePendingArrival() {
    const waited = Boolean(pendingOverflow || pendingCover || pendingFit);
    if (pendingOverflow) setPendingOverflow(0);
    if (pendingCover) setPendingCover(null);
    pendingFit = null;
    if (waited) placeStack();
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
    const cut = liveEnd(stack) > stack.clientHeight + 0.5;
    if (!cut && stack.scrollTop > 0) stack.scrollTop = 0;
    fadeCutWords(stack, cut);
    for (const toast of stack.children || []) toast.keepTime?.();
    if (cut !== stack.hasAttribute('tabindex')) {
        if (cut) {
            stack.tabIndex = 0;
            stack.setAttribute('role', 'region');
            stack.setAttribute('aria-label', 'Scrollable notices');
        } else {
            ['tabindex', 'role', 'aria-label'].forEach((name) => stack.removeAttribute(name));
        }
    }
    if (!reconsider) return;
    reconsiderOverflow(stack);
    if (pendingCover && Math.abs(nextAt(stack) - pendingCover.at) > 0.5) refitCover(); else reconsiderCover();
}

/**
 * One toast (docs/DESIGN.md §4, owner 26.11 «A»): its words are only words, read and selected, and a press on them does
 * nothing; its close, on every toast, timed or kept, only hides it. `ttl` 0 keeps it until then. `action` ({label, run})
 * adds one button that dismisses the toast and runs: a notification's way to its source (notifications.js), a recovery
 * notice's way back (host_modules.js). `dismissLabel` names the close. Hover or focus pauses the auto-dismiss timer.
 * An error toast answers the owner's own action and plays Telegram's error haptic (haptics.js); a notice the owner did
 * not cause passes `{ haptic: false }`.
 * Optional `host` confines the stack to a room (above its composer) or to a blocking surface, whose page behind is inert.
 * Its owner calls the returned node's `dispose()` on teardown. `translate: false` keeps already composed words out of the overlay; `'server'` marks an answer of the server.
 */
export function showToast(message, tone = 'info', { ttl = 6000, action = null, haptic: felt = true, dismissLabel = '', host = null, onlyIfVisible = false, replace = null, translate = true } = {}) {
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
    if (onlyIfVisible && !host && replace?.parentElement === stack && !replace.classList.contains('is-hiding')) {
        // The new notice would stand after the column's last one, moved up by the room the older leaves. While that place,
        // whole in the column, is out of sight, the older stays, with the focus it may hold.
        const lower = liveEnd(stack) - endOf(replace), place = readablePlace(replace, lower);
        if (!unreadableInScrollport(stack, replace, lower) && outOfSight(place)) {
            setPendingCover({ place, at: nextAt(stack) });
            return null;
        }
    }
    const observer = host ? null : stackObservers.get(stack) || null;
    const toast = document.createElement('div');
    const cleanTone = normalizeTone(tone || 'info', 'info');
    if (felt && cleanTone === 'danger') haptic('error');
    toast.className = `toast toast-${cleanTone}`;
    toast.setAttribute('role', cleanTone === 'danger' ? 'alert' : 'status');
    // The words keep their own box beside the controls; the page column's shared edge masks only it.
    const words = document.createElement('span');
    words.className = 'toast-words scroll-fade-y';
    if (translate !== true) words.setAttribute(translate === 'server' ? 'data-i18n-server' : 'data-i18n-skip', '');
    toast.append(words);
    words.textContent = message || '';
    let timer = 0;
    let removalTimer = 0;
    let hovered = false;
    let focused = false;
    const clear = () => { if (timer) { clearTimeout(timer); timer = 0; } };
    const dispose = ({ quiet = false } = {}) => {
        clear();
        clearTimeout(removalTimer);
        globalThis.window?.removeEventListener?.('pagehide', onPageHide);
        if (toast.isConnected) observer?.unobserve(toast);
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
        // Return a departing control's focus to its host so Tab stays within the sheet's trap.
        if (host && toast.contains(globalThis.document?.activeElement)) host.focus?.({ preventScroll: true });
        // A narrower column can clear the surface that lowered it. Place it now, measuring both the column's and its
        // notices' motion, so the leaving notice stays pinned and the others glide directly to their final positions.
        const stay = [...(stack.children || [])].filter((el) => el !== toast && !el.classList.contains('is-hiding'));
        const place = !host && lowered && stay.length;
        const origin = () => {
            if (!place) return [0, 0];
            const { top, left } = stack.getBoundingClientRect();
            return [top + stack.clientTop - stack.scrollTop, left + stack.clientLeft - stack.scrollLeft];
        };
        const [y, x] = origin();
        const before = stay.map((el) => el.offsetTop);
        const { offsetTop: top, offsetLeft: left, offsetWidth: width } = toast;
        Object.assign(toast.style, { position: 'absolute', top: `${top}px`, left: `${left}px`, width: `${width}px` });
        toast.classList.add('is-hiding');
        if (place) placeStack();
        const [nextY, nextX] = origin();
        const dy = y - nextY, dx = x - nextX;
        if (dy || dx) Object.assign(toast.style, { top: `${top + dy}px`, left: `${left + dx}px` });
        const moved = stay.filter((el, i) => {
            const shift = before[i] - el.offsetTop + dy;
            if (shift) { el.style.setProperty('--toast-shift', `${shift}px`); el.setAttribute('data-gliding', ''); }
            return shift !== 0;
        });
        if (moved.length) void stack.offsetHeight;  // commit the shifted places before starting the CSS glide
        moved.forEach((el) => el.removeAttribute('data-gliding'));
        removalTimer = setTimeout(dispose, 180);
    };
    // `rearm` restarts a held notice on release; page notices also wait while their words or action are cut or scrolled
    // away (`keepTime`, measured by `markCut`).
    const runs = () => !hovered && !focused && !toast.classList?.contains?.('is-hiding') && !stack.hasAttribute?.('data-held')
        && (Boolean(host) || !unreadableInScrollport(stack, toast));
    const arm = () => {
        clear();
        if (ttl > 0 && runs()) timer = setTimeout(dismiss, ttl);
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
    // A hold ending during placement can mount a notice before the column's watch is taken up again.
    if (!rewatch) observer?.observe(toast);
    if (!host && onlyIfVisible && stack.scrollTop !== savedScroll) stack.scrollTop = savedScroll;
    syncHeld();
    markCut(stack, { reconsider: false });
    if (!host) placeStack({ reconsider: !onlyIfVisible });
    if (onlyIfVisible && !host) {
        const held = Boolean(stack.hasAttribute?.('data-held')), overflowed = !held && unreadableInScrollport(stack, toast);
        const covered = held || overflowed ? null : coverOf(stack, toast);
        const need = overflowed ? (readableExtent(toast) || Number(toast.offsetHeight) || 1) : 0;
        if (held) pendingFit = lastNatural; else setPendingOverflow(need, lastNatural);
        setPendingCover(covered);
        if (held || overflowed || covered) {
            dispose({ quiet: true });
            if (stack.scrollTop !== savedScroll) stack.scrollTop = savedScroll;
            markCut(stack, { reconsider: false });
            // The wait remembers the column as it stands without this try, whose own coming and leaving change nothing.
            if (covered) { placeStack({ reconsider: false }); covered.at = nextAt(stack); }
            return null;
        }
    }
    if (ttl > 0) {
        toast.addEventListener('pointerenter', () => { hovered = true; clear(); });
        toast.addEventListener('pointerleave', () => { hovered = false; arm(); });
        toast.addEventListener('focusin', () => { focused = true; clear(); });
        toast.addEventListener('focusout', (event) => { focused = Boolean(toast.contains?.(event.relatedTarget)); arm(); });
        globalThis.window?.addEventListener?.('pagehide', onPageHide, { once: true });
        // Held or released: a hover or focus from before the modal says nothing about the notice now.
        toast.rearm = () => { hovered = false; focused = false; arm(); };
        // Shown whole again or no longer: its time starts afresh or stops, a time already running runs on.
        toast.keepTime = () => { if (runs() !== Boolean(timer)) arm(); };
        arm();
    }
    return toast;
}
