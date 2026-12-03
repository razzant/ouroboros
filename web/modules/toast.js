import { haptic } from './haptics.js';
import { tr } from './i18n.js';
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
let modalWatch = null;
// The page's stack also waits while an open room sheet leaves its first notice no whole place below it and above its
// room's composer (`noticesBelow`); `pageCovered` is what the last sync found of a blocking surface over it.
let pageCovered = false, roomless = false;

// A stack held is hidden with its time held; let go, each notice's time starts anew.
function hold(stack, held) {
    if (stack.hasAttribute?.('data-held') === held) return;
    stack.toggleAttribute?.('data-held', held);
    for (const toast of stack.children || []) toast.rearm?.();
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
    let mounted = false;
    for (const stack of stacks) {
        const covered = surfaces.length > 0 && !top?.contains(stack);
        if (stack.firstElementChild) mounted = true;
        const page = stack.id === 'toast-stack';
        if (page) {
            const uncovered = pageCovered && !covered;
            pageCovered = covered;
            // Uncovered, the page's notices are placed before they show: a surface closed by its ×, its Cancel or its
            // backdrop moves nothing else that would place them.
            if (uncovered) placeStack();
        }
        hold(stack, covered || (page && roomless));
    }
    if (!mounted || typeof MutationObserver !== 'function') {
        modalWatch?.disconnect();
        modalWatch = null;
        return;
    }
    if (modalWatch) return;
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
    modalWatch.observe(doc.body, { childList: true });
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

function placeStack() {
    placing = false;
    const stack = globalThis.document?.getElementById?.('toast-stack');
    if (!stack?.style || !(sheets.size || lowered)) return;
    // The reader's place in a cut column: the column measured at its own place is a larger window, whose shorter
    // scroll would clamp it; it is given back once the column stands where it goes.
    const read = stack.scrollTop;
    stack.style.setProperty('--toast-top', '');
    stack.style.setProperty('--toast-lift', '');
    const at = stack.firstElementChild ? stack.getBoundingClientRect() : null;
    const below = !at ? [] : [...sheets].map(([sheet, [, room]]) => [sheet, room, sheet.getBoundingClientRect()])
        .filter(([sheet, , box]) => box.left < at.right && at.left < box.right && box.top < at.bottom && at.top < box.bottom
            && seen(sheet, box, at, stack));
    lowered = below.length > 0;
    roomless = false;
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
        roomless = Boolean(first) && stack.getBoundingClientRect().top + first.offsetTop + first.offsetHeight > end + 0.5;
    }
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
    if (placing || !(lowered || (sheets.size && globalThis.document?.getElementById?.('toast-stack')?.firstElementChild))) return;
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
    if (!host && !stackObservers.has(stack) && typeof ResizeObserver === 'function') {
        const observer = new ResizeObserver(() => { markCut(stack); placeSoon(); });
        observer.observe(stack);
        stackObservers.set(stack, observer);
        stack.addEventListener('scroll', () => markCut(stack), { passive: true });
    }
    return stack;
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
function markCut(stack) {
    if (stack.id !== 'toast-stack') return;
    const last = [...(stack.children || [])].reverse().find((toast) => !toast.classList?.contains('is-hiding'));
    const cut = Boolean(last) && last.offsetTop + last.offsetHeight > stack.clientHeight + 0.5;
    if (!cut && stack.scrollTop > 0) stack.scrollTop = 0;
    fadeCutWords(stack, cut);
    if (cut === stack.hasAttribute('tabindex')) return;
    if (cut) {
        stack.tabIndex = 0;
        stack.setAttribute('role', 'region');
        stack.setAttribute('aria-label', 'Scrollable notices');
    } else {
        ['tabindex', 'role', 'aria-label'].forEach((name) => stack.removeAttribute(name));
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
export function showToast(message, tone = 'info', { ttl = 6000, action = null, haptic: felt = true, dismissLabel = '', host = null } = {}) {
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
    const dispose = () => {
        clear();
        clearTimeout(removalTimer);
        globalThis.window?.removeEventListener?.('pagehide', dispose);
        if (observed) {
            observed = false;
            observer.unobserve(toast);
        }
        toast.remove();
        syncHeld();
        markCut(stack);
        if (!host) placeStack();
    };
    toast.dispose = dispose;
    const dismiss = () => {
        clear();
        globalThis.window?.removeEventListener?.('pagehide', dispose);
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
    stack.appendChild(toast);
    if (observer) {
        observer.observe(toast);
        observed = true;
    }
    syncHeld();
    markCut(stack);
    if (!host) placeStack();
    if (ttl > 0) {
        toast.addEventListener('pointerenter', () => { hovered = true; clear(); });
        toast.addEventListener('pointerleave', () => { hovered = false; arm(); });
        toast.addEventListener('focusin', () => { focused = true; clear(); });
        toast.addEventListener('focusout', (event) => { focused = Boolean(toast.contains?.(event.relatedTarget)); arm(); });
        globalThis.window?.addEventListener?.('pagehide', dispose, { once: true });
        // Held or released: a hover or focus from before the modal says nothing about the notice now.
        toast.rearm = () => { hovered = false; focused = false; arm(); };
        arm();
    }
    return toast;
}
