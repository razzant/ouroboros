/** Swipe a message to the left to reply (owner 19.10, 4A; docs/DESIGN.md "Replies"), as in Telegram.
 *
 * A finger that moves a row offering Reply (a saved bubble, a work card, a line of one that has its own address) to the
 * left takes the row with it, and a reply mark appears at the room's right side, filling as the row nears the reply
 * point; a line with no address offers none, so its finger is left alone. Crossing the point gives a
 * haptic (haptics.js `threshold`; again after pulling back under it), releasing past it replies exactly as the row's
 * Reply does, and the row settles back either way; past the point it gives like a rubber band. A rightward finger
 * stays the drawer's (drawer_drag.js); a field, a slider, media, selected words, anything that scrolls sideways and
 * an open menu keep their own finger. Every swipe has a visible double: Reply under the message, or in its menu.
 *
 * Touch Events, with every move cancelled once the axis is decided, so iOS cannot hand the finger to the feed's
 * scroll halfway (WebKit 203335). That listener sits on the feed from the start, because a listener added only when
 * the touch begins may be unable to cancel it on iOS (WebKit 184251), and only in the stack layout under a coarse
 * pointer, as the drawer's: elsewhere a touch on the feed never waits. A layout that leaves the stack mid-swipe ends it
 * without a reply. The gesture is tracked on the element it started on, which keeps receiving its touch after a
 * re-render removes it. The click that ends a swipe is not a tap on whatever lies under the finger (gesture_tail.js);
 * the next touch, pointer or key acts at once. */
import { BLOCKING_SELECTOR, FIELD_SELECTOR, SIDEWAYS_SELECTOR, chainKeepsGesture } from './drawer_drag.js';
import { createGestureTail } from './gesture_tail.js';
import { haptic } from './haptics.js';

export const SWIPE = Object.freeze({
    slop: 10,         // px before the axis is decided
    replyAt: 56,      // px of pull that replies on release (Telegram: 45–60 pt on iOS, 50 dp on Android)
    give: 0.5,        // past the reply point the row follows the finger damped...
    giveMax: 32,      // ...approaching this many px more, never reaching them
    settle: 220,      // ms back to rest (style.css)
    markGap: 12,      // px between the reply mark and the room's right edge
});

const MARK = 32;  // px, the reply mark (style.css)

/** How far the row moves for `d` px of finger: 1:1 up to the reply point, then a rubber band. */
export function pull(d) {
    const x = Math.max(0, Number(d) || 0);
    if (x <= SWIPE.replyAt) return x;
    const over = x - SWIPE.replyAt;
    return SWIPE.replyAt + (over * SWIPE.giveMax * SWIPE.give) / (SWIPE.giveMax + SWIPE.give * over);
}

const touchIn = (list, id) => {
    for (let i = 0; i < (list?.length || 0); i += 1) if (list[i]?.identifier === id) return list[i];
    return null;
};

/**
 * `feed` is the room's transcript, `rowOf(target)` and `replyRef(row)` the row menu's own target and reference,
 * and `reply(ref)` that Reply; `replyRowOf(row)` locks the row it quotes before a gallery can expand, while
 * `faceOf(row)` is what moves (a grouped photo's or file's bubble). `afterRelease` hears the ended drag. `icon`
 * is the reply glyph's markup. Returns the disposer.
 */
export function createRowSwipe({
    feed, rowOf, replyRef, reply, icon = '', faceOf = (row) => row, replyRowOf = (row) => row, afterRelease = () => {},
    isStack = () => false, isCoarse = () => false,
    // The layout owner's change notification (layout.js onLayoutChange): returns its disposer.
    onLayout = () => () => {},
    win = globalThis.window, doc = feed?.ownerDocument || globalThis.document,
    isBlocked = () => [...(doc?.querySelectorAll?.(BLOCKING_SELECTOR) || [])].some((el) => el.getClientRects?.().length),
    hasSelection = () => Boolean(String(win?.getSelection?.()?.toString?.() || '').length),
} = {}) {
    if (!feed || typeof rowOf !== 'function' || typeof replyRef !== 'function' || typeof reply !== 'function') return () => {};
    let g = null;
    let mark = null;
    const tail = createGestureTail(doc);
    const settling = new Map();  // row → the timer that ends its settle

    function eligible(target, row) {
        if (!row || row.dataset.selectText || faceOf(row)?.dataset.selectText || !feed.contains(row)) return false;
        if (target.closest?.(FIELD_SELECTOR) || target.closest?.(SIDEWAYS_SELECTOR) || hasSelection()) return false;
        if (isBlocked() || chainKeepsGesture(target, { win, doc })) return false;
        return true;
    }

    // The mark stands at the room's right side, level with the row (kept inside the visible feed).
    function showMark(row) {
        if (!mark) {
            mark = doc.createElement('div');
            mark.className = 'chat-row-reply-mark';
            mark.setAttribute('aria-hidden', 'true');
            mark.innerHTML = icon;
        }
        const room = feed.getBoundingClientRect();
        const r = row.getBoundingClientRect();
        const top = Math.min(Math.max(r.top + r.height / 2 - MARK / 2, room.top + 8), room.bottom - MARK - 8);
        mark.style.left = `${room.right - SWIPE.markGap - MARK}px`;
        mark.style.top = `${top}px`;
        mark.style.setProperty('--reply-k', '0');
        delete mark.dataset.armed;
        delete mark.dataset.leaving;
        doc.body.append(mark);
    }
    function hideMark() {
        if (!mark?.isConnected) return;
        const leaving = mark;
        leaving.dataset.leaving = 'true';
        setTimeout(() => { if (leaving.dataset.leaving === 'true') leaving.remove(); }, SWIPE.settle);
    }

    function settleRow(row) {
        clearTimeout(settling.get(row));
        row.dataset.rowSwipe = 'settle';
        row.style.setProperty('--row-swipe', '0px');
        settling.set(row, setTimeout(() => {
            settling.delete(row);
            if (row.dataset.rowSwipe !== 'settle') return;
            delete row.dataset.rowSwipe;
            row.style.removeProperty('--row-swipe');
        }, SWIPE.settle + 40));
    }

    function listen(target) {
        target.addEventListener('touchmove', onMove, { passive: false });
        target.addEventListener('touchend', onEnd);
        target.addEventListener('touchcancel', onCancel);
    }
    function end() {
        const gg = g;
        g = null;
        if (gg) {
            gg.target.removeEventListener('touchmove', onMove);
            gg.target.removeEventListener('touchend', onEnd);
            gg.target.removeEventListener('touchcancel', onCancel);
        }
        return gg;
    }

    function onStart(event) {
        const count = event.touches?.length || 0;
        // A second finger ends the swipe. A lone new touch means the old one's end never came: that finger, and any
        // click it could send, are gone, and this touch's click is its own.
        if (g) finish(false, count > 1);
        syncGuard();
        if (count !== 1 || !isStack() || !isCoarse()) return;
        const touch = event.changedTouches?.[0] || event.touches?.[0];
        const target = event.target;
        const row = rowOf(target);
        if (!touch || !eligible(target, row)) return;
        const source = replyRowOf(row);
        const ref = replyRef(source);
        if (!ref) return;
        g = { id: touch.identifier, target, row: faceOf(row) || row, source, ref, x0: touch.clientX, y0: touch.clientY, mode: 'wait',
            lockX: 0, armed: false };
        listen(target);
    }

    function onMove(event) {
        if (!g) return;
        if ((event.touches?.length || 0) > 1) { finish(false); return; }
        const touch = touchIn(event.changedTouches, g.id) || touchIn(event.touches, g.id);
        if (!touch) return;
        const dx = touch.clientX - g.x0;
        const dy = touch.clientY - g.y0;
        if (g.mode === 'wait') {
            if (Math.abs(dy) >= SWIPE.slop && Math.abs(dy) >= Math.abs(dx)) { end(); return; }  // the feed scrolls
            if (Math.abs(dx) < SWIPE.slop || Math.abs(dx) <= Math.abs(dy)) return;
            if (dx > 0) { end(); return; }  // rightwards: the drawer's
            if (event.cancelable === false) { end(); return; }  // the browser already scrolls: the finger is its
            if (isBlocked()) { end(); return; }  // a long press opened the row's menu under the still finger
            event.preventDefault();
            g.mode = 'drag';
            g.lockX = touch.clientX;
            clearTimeout(settling.get(g.row));
            g.row.dataset.rowSwipe = 'drag';
            if (g.source !== g.row) g.source.dataset.rowSwipe = 'drag';
            showMark(g.row);
            return;
        }
        if (event.cancelable !== false) event.preventDefault();
        const d = Math.max(0, g.lockX - touch.clientX);
        g.row.style.setProperty('--row-swipe', `${pull(d)}px`);
        mark?.style.setProperty('--reply-k', String(Math.min(1, d / SWIPE.replyAt)));
        const armed = d >= SWIPE.replyAt;
        if (armed !== g.armed) {
            g.armed = armed;
            if (mark) mark.dataset.armed = String(armed);
            if (armed) haptic('threshold');
        }
    }

    // The finger left: past the reply point it replies; the row settles back either way. `withTail`: the click a host
    // may still fire for this finger is swallowed.
    function finish(byFinger, withTail = true) {
        const gg = end();
        if (!gg || gg.mode !== 'drag') return;
        settleRow(gg.row);
        if (gg.source !== gg.row) delete gg.source.dataset.rowSwipe;
        hideMark();
        if (withTail) tail.arm();
        if (byFinger && gg.armed) {
            const ref = feed.contains(gg.source) ? replyRef(gg.source) : gg.ref;
            if (ref) reply(ref);
        }
        afterRelease();
    }
    function onEnd(event) {
        if (g && touchIn(event.changedTouches, g.id)) finish(true);
    }
    // The system took the touch: back to rest, no reply.
    function onCancel(event) {
        if (g && touchIn(event.changedTouches, g.id)) finish(false);
    }

    // The feed never scrolls under a swiped row (registered up front: see the module comment).
    function onFeedMove(event) {
        if (g?.mode === 'drag' && event.cancelable !== false) event.preventDefault();
    }
    let guarded = false;
    function syncGuard() {
        const want = Boolean(isStack() && isCoarse());
        if (want === guarded) return;
        guarded = want;
        if (want) feed.addEventListener('touchmove', onFeedMove, { passive: false });
        else { feed.removeEventListener('touchmove', onFeedMove); finish(false); }  // a docked room has no swipe
    }
    feed.addEventListener('touchstart', onStart, { passive: true });
    syncGuard();
    const unwatchLayout = onLayout(syncGuard);
    return () => {
        finish(false, false);
        tail.disarm();
        for (const [row, timer] of settling) {
            clearTimeout(timer);
            delete row.dataset.rowSwipe;
            row.style.removeProperty('--row-swipe');
        }
        settling.clear();
        mark?.remove();
        feed.removeEventListener('touchstart', onStart);
        feed.removeEventListener('touchmove', onFeedMove);
        guarded = false;
        unwatchLayout?.();
    };
}
