// Shared focus and menu behavior. Domain actions and overlay markup stay with
// their callers; each binding has an explicit, synchronous lifetime.

import { leaveAsPicture, motionMs } from './motion.js';
import { bindScrollFade, restoreFocusWithoutReveal } from './scroll_fade.js';

// A closed menu's picture shrinks a little toward where it grew from as it fades (ui.css ui-popup-in, reversed).
const POPUP_LEAVES = [{ opacity: 1, transform: 'none' }, { opacity: 0, transform: 'scale(0.96)' }];

// Native guest Main is a navigation, not a press on the overlay. Only its owner can dismiss it or say its
// remaining input would be lost on replacement. The same disposal that ends the overlay removes its entry.
const visitOverlays = new WeakMap();
export function bindVisitOverlay(doc, overlay) {
    if (!visitOverlays.has(doc)) visitOverlays.set(doc, new Set());
    const entries = visitOverlays.get(doc);
    entries.add(overlay);
    return () => entries.delete(overlay);
}
/** A dialog's existing close path, without restoring focus to the page being left. */
export function bindVisitDialog(doc, close, holdsWork = () => false) {
    return bindVisitOverlay(doc, { holdsWork, dismiss: () => { if (!holdsWork()) close({ restoreFocus: false }); } });
}
export function dismissVisitOverlays(doc = document) {
    const entries = visitOverlays.get(doc);
    for (const overlay of [...(entries || [])].reverse()) if (entries.has(overlay)) overlay.dismiss?.();
}
export const visitOverlaysHoldWork = (doc = document) => [...(visitOverlays.get(doc) || [])].some(overlay => overlay.holdsWork?.());

function available(element) {
    return element.isConnected && !element.matches(':disabled, [aria-disabled="true"]')
        && !element.closest('[hidden], [inert]') && element.getClientRects().length > 0
        && element.ownerDocument.defaultView.getComputedStyle(element).visibility !== 'hidden';
}

function focusable(root) {
    return Array.from(root.querySelectorAll(
        'a[href], button, input, select, textarea, summary, [tabindex], [contenteditable="true"]',
    )).filter((element) => element.tabIndex >= 0 && available(element));
}

/**
 * Install after mounting a dialog; dispose before removing it. Only boundary
 * Tab presses are intercepted, leaving native editing/radio behavior intact.
 * onEscape belongs to the caller's result contract (confirm/input/Project).
 * `preventScroll` returns focus without scrolling its container, for an opener
 * in a scrolled feed whose place must not move. `returnFocus` may be a function
 * read at close, for an opener a repaint may replace while the dialog is open;
 * it is asked only when focus goes back, so what it does to show the opener
 * happens for a real return alone.
 */
export function bindDialogFocus(dialog, {
    initialFocus,
    returnFocus = dialog.ownerDocument.activeElement,
    onEscape,
    bodyRegion = '',
    preventScroll = false,
} = {}) {
    const doc = dialog.ownerDocument;
    let disposed = false;
    const originalTabIndex = dialog.getAttribute('tabindex');
    if (originalTabIndex === null) dialog.tabIndex = -1;
    // The dialog's one scrolling body (every shared dialog mounts it) fades where its words wait past an edge.
    // The body keeps its own tabindex/role; the cue is decoration on the actual content, never the head or actions.
    const body = dialog.querySelector?.('.ui-modal-body');
    let disposeBodyFade = () => {};
    if (body) {
        body.classList.add('scroll-fade-y');
        disposeBodyFade = bindScrollFade(body, { region: bodyRegion });
    }
    const onKey = (event) => {
        if (disposed || !dialog.isConnected || event.defaultPrevented || event.isComposing
            || !dialog.contains(event.target)) return;
        // An independently mounted nested dialog owns its own keyboard cycle.
        if (event.target.closest('[aria-modal="true"]') !== dialog) return;
        if (event.key === 'Escape' && onEscape) {
            event.preventDefault();  // layers.back() relies on it: Back closes this dialog and keeps the layer under it
            event.stopPropagation();
            onEscape();
        } else if (event.key === 'Tab') {
            const items = focusable(dialog);
            const first = items[0];
            const last = items[items.length - 1];
            if (!first || (event.shiftKey && (doc.activeElement === first || doc.activeElement === dialog))
                || (!event.shiftKey && (doc.activeElement === last || doc.activeElement === dialog))) {
                event.preventDefault();
                (event.shiftKey ? last : first)?.focus();
                if (!first) dialog.focus();
            }
        }
    };
    dialog.addEventListener('keydown', onKey);
    const first = typeof initialFocus === 'function' ? initialFocus() : initialFocus;
    (first && dialog.contains(first) && available(first) ? first : focusable(dialog)[0] || dialog).focus();
    return ({ restoreFocus = true } = {}) => {
        if (disposed) return;
        disposed = true;
        dialog.removeEventListener('keydown', onKey);
        disposeBodyFade();
        const ownedFocus = dialog.contains(doc.activeElement) || doc.activeElement === doc.body;
        if (originalTabIndex === null) dialog.removeAttribute('tabindex');
        const target = !restoreFocus || !ownedFocus ? null : typeof returnFocus === 'function' ? returnFocus() : returnFocus;
        if (target && available(target)) target.focus({ preventScroll });
    };
}

/**
 * A message field's Enter presses its own Send button (DESIGN "Controls and
 * editable choices"), so that button's validation, disabled and pending state
 * decide what is sent. Shift+Enter keeps the native line break; Ctrl/Cmd/Alt
 * with Enter send like Enter. An Enter that commits an IME composition never
 * sends: WebKit ends the composition before that keydown and marks it only
 * with keyCode 229. A held key sends once. The touch keyboard labels the key
 * Send. The listener lives on the field; dispose only if the field outlives it.
 */
export function bindEnterSubmit(field, button, submit = () => { if (!button.disabled) button.click(); }) {
    const hint = field.enterKeyHint;
    field.enterKeyHint = 'send';
    const onKey = (event) => {
        if (event.key !== 'Enter' || event.shiftKey || event.defaultPrevented || event.isComposing
            || event.keyCode === 229 || !field.isConnected || field.disabled || field.readOnly) return;
        event.preventDefault();
        if (!event.repeat && button.isConnected) submit();
    };
    field.addEventListener('keydown', onKey);
    return () => {
        field.removeEventListener('keydown', onKey);
        field.enterKeyHint = hint;
    };
}

/**
 * Geometry only for a mounted, fixed-position popup. The owner provides CSS
 * consuming --ui-popup-{top,left,max-height,max-width,anchor-width}, including
 * overflow and bounded sizing, and portals outside any clipping ancestor.
 * point uses client coordinates; otherwise align to the anchor (start/end).
 * Scroll follows the anchor unless its owner supplies onAnchorScroll to close.
 * `field` protects the whole labelled field, bounds the popup to its scrollers, and scrolls it into room if needed.
 * No focus, keyboard, ARIA, DOM reparenting or action dispatch is installed.
 */
export function bindPopoverPosition(popup, { anchor, field, point, align = 'start', onAnchorScroll } = {}) {
    const doc = popup.ownerDocument;
    const win = doc.defaultView;
    let disposed = false;
    function reposition() {
        if (disposed || !popup.isConnected || (anchor && !anchor.isConnected)) return;
        const viewport = win.visualViewport;
        const margin = 8;
        // Below the screen's top inset (ui.css --ui-popup-inset-top; 0 where unregistered or none).
        const inset = parseFloat(win.getComputedStyle?.(popup)?.getPropertyValue?.('--ui-popup-inset-top')) || 0;
        let leftEdge = (viewport?.offsetLeft || 0) + margin;
        let topEdge = (viewport?.offsetTop || 0) + inset + margin;
        let rightEdge = (viewport?.offsetLeft || 0) + (viewport?.width || win.innerWidth) - margin;
        let bottomEdge = (viewport?.offsetTop || 0) + (viewport?.height || win.innerHeight) - margin;
        let scroller = null;
        for (let parent = field?.parentElement; parent && parent !== doc.body; parent = parent.parentElement) {
            if (!/(auto|scroll)/.test(win.getComputedStyle(parent).overflowY)) continue;
            const bounds = parent.getBoundingClientRect();
            leftEdge = Math.max(leftEdge, bounds.left + (parent.clientLeft || 0) + margin);
            rightEdge = Math.min(rightEdge, bounds.left + (parent.clientLeft || 0)
                + (parent.clientWidth ?? bounds.right - bounds.left) - margin);
            topEdge = Math.max(topEdge, bounds.top + (parent.clientTop || 0) + margin);
            bottomEdge = Math.min(bottomEdge, bounds.top + (parent.clientTop || 0) + parent.clientHeight - margin);
            if (!scroller && parent.scrollHeight > parent.clientHeight) scroller = parent;
        }
        const width = Math.max(0, rightEdge - leftEdge);
        const height = Math.max(0, bottomEdge - topEdge);
        let target = anchor?.getBoundingClientRect();
        let protectedBox = field?.getBoundingClientRect() || target;
        popup.style.setProperty('--ui-popup-max-width', `${width}px`);
        popup.style.setProperty('--ui-popup-max-height', `${height}px`);
        popup.style.setProperty('--ui-popup-anchor-width', `${target?.width || 0}px`);
        // Its laid-out size: the entrance (ui.css) scales it for a moment, which is not its size.
        const size = () => ({ width: popup.offsetWidth, height: popup.offsetHeight });
        let rect = size();
        let below = true;
        if (target && !point) {
            // Measured from the whole pixel the popup will stand on next to its anchor (its top below it, its foot above it;
            // the top is placed rounded, below): one that fills the space ends on the edge with a whole-pixel height, and
            // nothing at its far end moves when its anchor moves by a fraction of a pixel.
            const spaces = () => [Math.min(height, Math.max(0, bottomEdge - Math.round(protectedBox.bottom + 4))),
                Math.min(height, Math.max(0, Math.round(protectedBox.top - 4) - topEdge))];
            let [spaceBelow, spaceAbove] = spaces();
            if (scroller && rect.height > Math.max(spaceBelow, spaceAbove)) {
                // Move only the field's scroller, toward the side needing the least movement that can fit it.
                const wanted = Math.min(rect.height, Math.max(0, height - protectedBox.height - 8));
                const down = Math.min(wanted - spaceBelow, scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop);
                const up = Math.min(wanted - spaceAbove, scroller.scrollTop);
                const canBelow = spaceBelow + down >= wanted, canAbove = spaceAbove + up >= wanted;
                const useBelow = canBelow && (!canAbove || down <= up)
                    || !canAbove && spaceBelow + down >= spaceAbove + up;
                scroller.scrollTop += useBelow ? Math.max(0, down) : -Math.max(0, up);
                target = anchor.getBoundingClientRect();
                protectedBox = field.getBoundingClientRect();
                [spaceBelow, spaceAbove] = spaces();
            }
            below = rect.height <= spaceBelow || spaceBelow >= spaceAbove;
            popup.style.setProperty('--ui-popup-max-height', `${below ? spaceBelow : spaceAbove}px`);
            rect = size();
        }
        const x = point?.x ?? (target ? (align === 'end' ? target.right - rect.width : target.left) : leftEdge);
        const y = point?.y ?? (target ? (below ? protectedBox.bottom + 4 : protectedBox.top - rect.height - 4) : topEdge);
        const left = Math.max(leftEdge, Math.min(x, leftEdge + width - rect.width));
        const top = Math.max(topEdge, Math.min(y, topEdge + height - rect.height));
        popup.style.setProperty('--ui-popup-left', `${Math.round(left)}px`);
        popup.style.setProperty('--ui-popup-top', `${Math.round(top)}px`);
        // It grows from where it was opened: the press point, else the middle of the anchor's side it opens on.
        const clamp = (value, most) => Math.round(Math.max(0, Math.min(most, value)));
        const ox = (point?.x ?? (target ? target.left + target.width / 2 : left)) - left;
        const oy = point ? point.y - top : (below ? 0 : rect.height);
        popup.style.setProperty('--ui-popup-origin', `${clamp(ox, rect.width)}px ${clamp(oy, rect.height)}px`);
    }
    // A scroll is answered on its frame, once, still before paint: measured inside a scroller's scroll event, the page is
    // laid out there, which can turn WebKit's scroll anchoring off for that scroller.
    let scrollFrame = 0;
    const onScroll = (event) => {
        if (event.target?.nodeType && popup.contains(event.target)) return;
        scrollFrame ||= win.requestAnimationFrame(() => {
            scrollFrame = 0;
            if (disposed) return;
            if (onAnchorScroll) onAnchorScroll(event);
            else reposition();
        });
    };
    win.addEventListener('scroll', onScroll, true);
    win.addEventListener('resize', reposition);
    win.visualViewport?.addEventListener('resize', reposition);
    win.visualViewport?.addEventListener('scroll', reposition);
    reposition();
    return {
        reposition,
        destroy() {
            disposed = true;
            if (scrollFrame) win.cancelAnimationFrame(scrollFrame);
            win.removeEventListener('scroll', onScroll, true);
            win.removeEventListener('resize', reposition);
            win.visualViewport?.removeEventListener('resize', reposition);
            win.visualViewport?.removeEventListener('scroll', reposition);
        },
    };
}

/** Separate a popup's scrollport from its painted, focus/ARIA-owning shell. Reopening a menu keeps its rows. */
export function popupScrollBody(popup) {
    const first = popup.firstElementChild;
    if (first?.classList.contains('ui-popup-body')) return first;
    const body = popup.ownerDocument.createElement('div');
    body.className = 'ui-popup-body scroll-fade-y';
    body.append(...popup.childNodes);
    popup.append(body);
    return body;
}

/** Commit the exact option pressed in a live list whose rows can move before release.
 * Bind while the list is open. A pointer cancellation leaves scrolling native; an accessibility click addresses its own row. */
export function bindOptionPress(list, selector, choose) {
    let press = null;
    function releasedRow(x, y) {
        if (!press?.row || !list.contains(press.row)) return null;
        const atStart = x >= press.bounds.left && x <= press.bounds.right && y >= press.bounds.top && y <= press.bounds.bottom;
        const stationary = x === press.x && y === press.y;
        return stationary || atStart || press.row.contains(list.ownerDocument.elementFromPoint(x, y)) ? press.row : null;
    }
    function pick(row) {
        if (row && list.contains(row) && row.getAttribute('aria-disabled') !== 'true') choose(row);
    }
    const listeners = [
        ['pointerdown', event => {
            const row = event.target.closest(selector);
            press = { row, bounds: row?.getBoundingClientRect(), x: event.clientX, y: event.clientY };
            if (row) row.setPointerCapture(event.pointerId);
        }],
        ['pointerup', event => {
            if (press) press.row = releasedRow(event.clientX, event.clientY);
        }],
        ['pointercancel', () => { press = { row: null }; }],
        ['touchend', event => {
            if (event.touches.length || !press?.row) return;
            const touch = event.changedTouches[0], row = releasedRow(touch.clientX, touch.clientY);
            // The browser's compatibility click can target the row or control now under the finger.
            event.preventDefault(); press = null;
            pick(row);
        }, { passive: false }],
        ['click', event => {
            const row = event.detail && press ? press.row : event.target.closest(selector);
            press = null;
            pick(row);
        }],
    ];
    for (const [type, listener, options] of listeners) list.addEventListener(type, listener, options);
    return () => { for (const [type, listener] of listeners) list.removeEventListener(type, listener); };
}

/**
 * Bind an already mounted menu using the popup geometry above. Adapted from
 * Project row actions; close() notifies once, destroy() only cleans up.
 * `align` is the anchor edge the menu lines up with (default end).
 * `initialFocus: false` leaves focus where it is: a menu a pointer opened from
 * beside a field must not take the field's focus (a phone keeps its keyboard).
 * Focus handed back to the opener (or the caller's `focusTarget`) leaves every
 * scroller where the reader put it, the feed's and a faded list's (DESIGN
 * "Document reading": at the same place); only Tab on to another control
 * brings that control into view.
 */
export function bindMenu(menu, { anchor, point, onClose, align = 'end', initialFocus = true } = {}) {
    const doc = menu.ownerDocument;
    const disposeFade = bindScrollFade(popupScrollBody(menu));
    let disposed = false;
    const items = () => Array.from(menu.querySelectorAll('[role^="menuitem"]')).filter(available);
    const cleanup = () => {
        disposed = true;
        disposeVisit();
        doc.removeEventListener('pointerdown', onOutside, true);
        menu.removeEventListener('keydown', onKey);
        doc.defaultView.removeEventListener('blur', onBlur);
        position.destroy();
        disposeFade();
    };
    function close({ restoreFocus = false, reason = 'action', focusTarget = anchor } = {}) {
        if (disposed) return;
        // It leaves the way it came, toward where it grew from (ui.css), while the menu itself goes at once.
        const win = doc.defaultView;
        leaveAsPicture(menu, POPUP_LEAVES, { duration: motionMs('--motion-fade', win), win });
        cleanup();
        // Restore before the callback: an action may open a dialog of its own.
        if (restoreFocus && (menu.contains(doc.activeElement) || doc.activeElement === doc.body)
            && focusTarget && available(focusTarget)) {
            if (reason === 'tab' && focusTarget !== anchor) focusTarget.focus();
            else restoreFocusWithoutReveal(focusTarget);
        }
        onClose?.({ reason });
    }
    const onOutside = (event) => {
        if (!menu.contains(event.target) && !anchor?.contains(event.target)) close({ reason: 'outside' });
    };
    const onBlur = () => close({ reason: 'blur' });
    const onKey = (event) => {
        if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
        const options = items();
        const index = options.indexOf(doc.activeElement);
        let target;
        if (event.key === 'Escape') {
            event.preventDefault();
            event.stopPropagation();
            close({ restoreFocus: true, reason: 'escape' });
        } else if (event.key === 'Tab') {
            // Removing a portalled menu during native Tab loses the traversal
            // origin in WebViews. Resolve the next document control first.
            const outside = focusable(doc.body).filter((element) => !menu.contains(element));
            const origin = outside.indexOf(anchor);
            const next = origin < 0 ? anchor : outside[origin + (event.shiftKey ? -1 : 1)] || anchor;
            event.preventDefault();
            close({ restoreFocus: true, focusTarget: next, reason: 'tab' });
        } else if (event.key === 'ArrowDown') target = options[(index + 1) % options.length];
        else if (event.key === 'ArrowUp') target = options[(index < 0 ? options.length : index) - 1] || options.at(-1);
        else if (event.key === 'Home') target = options[0];
        else if (event.key === 'End') target = options.at(-1);
        if (target) {
            event.preventDefault();
            target.focus();
        }
    };
    doc.addEventListener('pointerdown', onOutside, true);
    menu.addEventListener('keydown', onKey);
    doc.defaultView.addEventListener('blur', onBlur);
    // The anchor's middle: a row that lifts under its long-press menu (style.css, a scale about its middle) keeps it.
    const middle = (box) => box && { x: box.left + (box.width || 0) / 2, y: box.top + (box.height || 0) / 2 };
    let openedAt = middle(anchor?.getBoundingClientRect());
    const position = bindPopoverPosition(menu, {
        anchor, point, align, onAnchorScroll: () => {
            const now = middle(anchor?.getBoundingClientRect());
            // A queued scroll event can arrive after opening without moving the trigger, and the feed's own reflow
            // under a lifted row scrolls without moving it. Only an actual anchor move invalidates this menu.
            if (!openedAt || !now || Math.abs(now.x - openedAt.x) > 0.5 || Math.abs(now.y - openedAt.y) > 0.5) {
                close({ reason: 'scroll' });
            }
        },
    });
    const disposeVisit = bindVisitOverlay(doc, { dismiss: () => close({ reason: 'visit' }) });
    if (initialFocus) items()[0]?.focus();
    // An owner that changed its own anchor places the menu again, from where the anchor stands now.
    const reposition = () => { position.reposition(); openedAt = middle(anchor?.getBoundingClientRect()); };
    return { close, reposition, destroy: cleanup };
}
