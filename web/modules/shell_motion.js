/** The shell's motion between places (docs/DESIGN.md §10 "Moving between places"; owner 20.10, 4A; 21.10 floating shell),
 * presentation only.
 *
 * On a phone the room is the card the drawer pushes aside. A place chosen in the open drawer selects its row at once
 * and changes inside that card as the drawer closes: the leaving room's words fade out and the arriving room fades in
 * with one breath while the drawer's own close brings the card home.
 *
 * `settled()` is the end of what the shell is doing: the room card's own transform transition (motion.js). The layer
 * stack waits for it before it makes the covered room inert, and the app before it puts away a room that was left.
 * The handover uses WAAPI on the real elements and ends in the stylesheet's own state, so a cancel (a new
 * navigation, a finger on the drawer, the layout switching, the motion preference changing, the page going away)
 * leaves nothing behind. It chooses no destination, writes no history and reads nothing from the server. Docked, the
 * panel's CSS arrival waits for text or the loading bound. `coversReading()` is what lies over every room now: the
 * drawer, a finger on it (`hold`, drawer_drag.js), the phone card's own motion, a blocking surface (`modals`: a modal
 * dialog's top layer makes the page inert without an `inert` attribute). `afterExposure()` offers the current room's
 * read (`offerRead`) after the shell and layers can release it; selection and mounted words alone are not an exposed
 * reading surface. A cover that lifts without a navigation (a finger let go where it started, the last blocking
 * surface gone) offers it again, joining an offer still pending. */

import { afterMotion, onReducedMotionChange, reducedMotion } from './motion.js';

export const MOTION = Object.freeze({
    out: 100,        // the leaving room's words fade (ease-in)
    inDelay: 60,     // then the arriving room starts …
    in: 220,         // … and materialises: opacity on `ease`, one breath of its content on the sheet curve
    breath: 0.97,    // the arriving content's starting scale
    reducedIn: 160,  // reduced motion: the arriving room's fade, nothing else
});
const SHEET = 'cubic-bezier(0.32, 0.72, 0, 1)';  // --ease-sheet's own value, where the token cannot be read
const PANEL_ARRIVAL_BOUND_MS = 300;

export function createShellMotion({ doc = globalThis.document, win = globalThis.window, content,
    isStack = () => true, projectRoom, modals = () => [], offerRead = () => {} } = {}) {
    const drawerIsPainted = () => Boolean(doc?.body?.classList.contains('nav-drawer-open'));
    let painted = drawerIsPainted();
    let lastScene = null;  // the scene the next handover will leave
    let wait = null;      // the motion settled() answers for: { done, cancel }
    let beat = null;      // the handover in flight; its cover can outlast the drawer's transform
    let arrival = null;   // the Project panel's current wait for words and its CSS entrance
    let exposure = null;  // only the most recent shell/layer release can offer a read
    let held = null;      // a finger on the drawer: whether the drawer was painted open when it took hold
    let modalWatch = null;  // what makes or conceals a blocking surface, watched from the first reading moment on
    let noModals = false;   // the last look found none, and nothing that makes one changed since
    let withheld = false;   // a blocking surface withheld a read: offered again once none is left
    let disposed = false;
    const ease = () => {
        try { return win.getComputedStyle(doc.documentElement).getPropertyValue('--ease-sheet').trim() || SHEET; } catch { return SHEET; }
    };
    const animatable = (el) => typeof el?.animate === 'function';

    // ---- the settle: the card's own transform transition
    function arm(next) {
        const previous = wait;
        wait = next;
        previous?.cancel();   // the latest motion is the one waited for
        next.done.then(() => { if (wait === next) wait = null; });
    }
    function settled() {
        const now = drawerIsPainted();
        if (now !== painted) {
            painted = now;
            if (content) arm(afterMotion(content, { property: 'transform', win }));
        }
        return wait ? wait.done : Promise.resolve('none');
    }

    // A place chosen in the open drawer changes inside the room card as the drawer closes (owner 20.10, 4A; 21.10).
    function handoverBetween(from, to, panel) {
        const room = (scene, other) => (scene.project
            ? (other.project ? projectRoom?.(scene.project) : panel)
            : doc.getElementById(`page-${scene.page}`));
        const arriving = room(to, from);
        const breathe = panel && arriving === panel ? [...panel.children].filter((el) => !el.classList.contains('room-veil')) : [arriving];
        return { leaving: [room(from, to)].filter(Boolean), arriving, breathe: breathe.filter(Boolean) };
    }

    /** Before the drawer class is painted, hand over to the selected scene. Report possible exposure changes even
     *  when the real navigation runs without animation. */
    function syncScene(scene, drawerOpen, panel) {
        const from = lastScene;
        lastScene = scene;
        const changed = from !== null && (from.page !== scene.page || from.project !== scene.project);
        const closing = drawerIsPainted() && !drawerOpen;
        if (changed && closing && isStack()) {
            if (scene.project && panel) {
                panel.hidden = false;
                panel.classList.add('open');
                void panel.offsetWidth;
            }
            handover(handoverBetween(from, scene, panel));
        } else if (changed) cancel();
        return changed || closing;
    }

    // While a docked room fetches, it lays out behind the edge. After paint (or the bound) the very same arrival
    // owns the CSS entrance. Switching rooms during the slide joins it; closing or replacing a not-yet-open room
    // cancels the old wait. Neither the wait nor its completion holds up the room's fetch or landing.
    function arrivePanel(panel, pid, hasWords) {
        if (arrival && (arrival.pid === pid || panel.classList.contains('open'))) return arrival.done;
        cancelArrival();
        if (panel.classList.contains('open')) return Promise.resolve();
        const since = win.performance.now();
        let frame, motion, resolve;
        const done = new Promise((end) => { resolve = end; });
        const mine = arrival = { pid, done, cancel: finishArrival };
        function finishArrival() {
            if (arrival !== mine) return;
            arrival = null;
            win.cancelAnimationFrame(frame);
            motion?.cancel();
            resolve();
        }
        function step() {
            if (arrival !== mine) return;
            if (panel.classList.contains('open')) return finishArrival();  // the phone's handover opened it
            const reduce = reducedMotion(win);
            if (!isStack() && !reduce && !hasWords() && win.performance.now() - since < PANEL_ARRIVAL_BOUND_MS) {
                frame = win.requestAnimationFrame(step);
                return;
            }
            panel.classList.add('open');
            motion = afterMotion(panel, { property: reduce ? 'opacity' : 'transform', win });
            motion.done.then(finishArrival);
        }
        frame = win.requestAnimationFrame(step);
        return done;
    }

    function cancelArrival() { arrival?.cancel(); }

    function afterExposure(motions = [], sample = offerRead) {
        // Register after the layer commit. A cancelled motion resolves too, but cannot spend its successor's offer.
        if (exposure?.frame) win.cancelAnimationFrame(exposure.frame);
        const offer = exposure = { frame: 0, motions: [...motions, beat?.done], sample };
        const current = () => !disposed && exposure === offer;
        Promise.all(offer.motions).then(() => {
            if (!current()) return;
            offer.frame = win.requestAnimationFrame(() => {
                if (!current()) return;
                offer.frame = win.requestAnimationFrame(() => {
                    if (!current()) return;
                    exposure = null;
                    sample();
                });
            });
        });
    }
    // An offer still pending is joined, its motions and its sample: a later release cannot spend it early.
    const reoffer = (motions = []) => afterExposure([...(exposure?.motions || []), ...motions], exposure?.sample);

    // A finger on the drawer covers the room from the moment its drag takes hold (drawer_drag.js `onHold`). Let go
    // where it started from closed, the room card settles home and its read is offered again; a commit is the
    // navigation's, which offers it itself, and a drawer left open still covers it.
    function hold(holding) {
        if (holding) {
            cancel();
            held = { from: drawerIsPainted() };
            return;
        }
        const home = Boolean(held) && !held.from && !drawerIsPainted();
        held = null;
        if (!home || disposed) return;
        if (content) arm(afterMotion(content, { property: 'transform', win }));
        reoffer([wait?.done]);
    }

    // A blocking surface lies over every room. Every reading moment asks, a scroll's frame included, so "none" is kept
    // until what makes or conceals one changes: `open`, `aria-modal` or `hidden` anywhere, a portal entering or leaving
    // <body> (toast.js watches the same). Once the last one that withheld a read is gone, that read is offered again.
    function modalCovers() {
        if (noModals) return false;
        watchModals();
        const up = modals().length > 0;
        noModals = !up && Boolean(modalWatch);
        withheld ||= up;
        return up;
    }
    function watchModals() {
        if (disposed || modalWatch || typeof win?.MutationObserver !== 'function' || !doc?.documentElement) return;
        modalWatch = new win.MutationObserver(() => {
            noModals = false;
            if (!withheld || modalCovers()) return;
            withheld = false;
            reoffer();
        });
        modalWatch.observe(doc.documentElement, { subtree: true, attributes: true, attributeFilter: ['open', 'aria-modal', 'hidden'] });
        if (doc.body) modalWatch.observe(doc.body, { childList: true });
    }

    // ---- one beat at a time: what it animates and marks, so the next navigation or its end undoes it all
    function newBeat() {
        finish();
        let uncover;
        const done = new Promise((resolve) => { uncover = resolve; });
        const b = { anims: [], covers: [], marks: [], done, uncover };
        b.animate = (el, frames, timing) => {
            if (!animatable(el)) return null;
            const anim = el.animate(frames, timing);
            b.anims.push(anim);
            return anim;
        };
        b.mark = (el) => { if (el && !el.hasAttribute('data-leaving')) { el.setAttribute('data-leaving', ''); b.marks.push(el); } };
        beat = b;
        return b;
    }
    function finish() {
        const b = beat;
        if (!b) return;
        beat = null;
        for (const anim of b.anims) { try { anim.cancel(); } catch { /* gone */ } }
        b.covers.forEach((node) => node.remove());
        b.marks.forEach((el) => el.removeAttribute('data-leaving'));
        b.uncover();
    }

    // A room's words fade. Main lies under every other room, so its words fade under a cover of the room's own
    // background inside it (the keyframes inverted) instead of by the page's opacity: animating the opacity of a room
    // of thousands of elements restyles all of them in WebKit. A room that lies over another fades itself, as the one
    // under it must show through.
    function fade(b, el, frames, timing) {
        if (!el || el.id !== 'page-chat') { b.animate(el, frames, timing); return; }
        const cover = doc.createElement('div');
        cover.className = 'shell-cover';
        cover.setAttribute('aria-hidden', 'true');
        el.append(cover);
        b.covers.push(cover);
        b.animate(cover, frames.map((f) => ({ opacity: 1 - f.opacity })), timing);
    }

    /** A place chosen in the open drawer. `leaving`: what holds the old room's words (a page, the Project panel, a
     * retired Project instance); `arriving`: the new room's element, `breathe`: what of it takes the breath (the
     * room itself, or the panel's content where the panel is the card). */
    function handover({ leaving = [], arriving = null, breathe = [] } = {}) {
        if (disposed || !isStack()) return;
        const b = newBeat();
        if (reducedMotion(win)) {
            fade(b, arriving, [{ opacity: 0 }, { opacity: 1 }], { duration: MOTION.reducedIn, easing: 'ease-out', fill: 'backwards' });
            Promise.all(b.anims.map((anim) => anim.finished.catch(() => null))).then(() => { if (beat === b) finish(); });
            return;
        }
        for (const el of leaving) {
            // A page that lost .active stays displayed for the handover.
            if (el?.classList?.contains('page') && !el.classList.contains('active')) b.mark(el);
            fade(b, el, [{ opacity: 1 }, { opacity: 0 }], { duration: MOTION.out, easing: 'ease-in', fill: 'forwards' });
        }
        const timing = { delay: MOTION.inDelay, duration: MOTION.in, fill: 'both' };
        fade(b, arriving, [{ opacity: 0 }, { opacity: 1 }], { ...timing, easing: 'ease' });
        for (const el of breathe) {
            b.animate(el, [{ transform: `scale(${MOTION.breath})` }, { transform: 'none' }], { ...timing, easing: ease() });
        }
        Promise.all(b.anims.map((anim) => anim.finished.catch(() => null))).then(() => {
            const done = () => { if (beat === b) finish(); };
            if (typeof win?.requestAnimationFrame === 'function') win.requestAnimationFrame(done);
            else done();
        });
    }

    /** Ends whatever runs, at once: animations to the stylesheet's state, covers and marks gone. */
    function cancel() {
        finish();
    }

    const disposeReduce = onReducedMotionChange(() => cancel(), win);
    const onPageHide = () => cancel();
    win?.addEventListener?.('pagehide', onPageHide);

    return {
        settled,
        syncScene,
        arrivePanel,
        cancelArrival,
        afterExposure,
        hold,
        panelExposed: (panel) => !arrival && panel?.hidden === false && panel.classList.contains('open'),
        coversReading: () => Boolean(held) || drawerIsPainted() || modalCovers() || (isStack() && Boolean(wait || beat)),
        cancel,
        destroy() {
            disposed = true;
            held = null;
            modalWatch?.disconnect();
            modalWatch = null;
            cancelArrival();
            if (exposure?.frame) win.cancelAnimationFrame(exposure.frame);
            exposure = null;
            cancel();
            wait?.cancel();
            disposeReduce();
            win?.removeEventListener?.('pagehide', onPageHide);
        },
    };
}
