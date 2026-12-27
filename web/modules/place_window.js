/** The window over everything (docs/DESIGN.md "Shell"): the six places that hold no conversation (Settings, Dashboard,
 * Circles, Files, Widgets, Extensions) open in one window over the rooms, the list and its icons. Nothing outside it can
 * be used while it is open; closed, everything is as it was.
 *
 * The box and its veil are made once, at start, beside what they cover, and every place mounts in the box then
 * (`placeMount`) and never moves again: a moved frame loads anew. Closed, the box keeps its layout, unseen (a widget
 * that goes on running needs one), and is inert and hidden from assistive technology, or the layer stack would take it
 * for an open dialog and send it every Escape and Back.
 *
 * `show(page)` hears the shell's one commit (app.js `commitPage`): a place opens, or takes the other's in the same window;
 * `chat` closes it. The window's layer (layers.js, a `container`) goes in or out right there, before the place hears that
 * it is shown: the levels, files and returns opened inside lie above it, and what the covered room owes waits under it.
 * What is covered hears it at the opening press, is inert and rests once the window stands (`arrived`: either write restyles
 * a whole room) and stays so until the window has gone (`gone`); only then does anything in it take the focus (`giveBack`).
 *
 * The window grows out of the icon that was pressed and folds back into the icon of the place it shows: its page is laid
 * out once, at full size, and only fades, while an empty sheet of the window's own paper behind it travels. Opened by a
 * key, a link or a start it fades in where it stands; on a phone the sheet itself comes from below. A press meanwhile turns
 * the motion round from where it is.
 *
 * ×, Escape, Back and a press outside ask the leave guards and find the room as it was; a way into a conversation closes
 * the window first and then lands there (page_navigation.js). The focus goes back to the very element that had it before
 * the press that opened the window. */

import { isCoarsePointer, placeIsSheet } from './layout.js';
import { motionMs, reducedMotion, sheetTiming } from './motion.js';
import { SHELL_ICONS } from './page_icons.js';
import { navRowFor, pageLabel } from './pages.js';
import { takesTyping } from './selection_lifecycle.js';
import { placeNoticesSoon } from './toast.js';

const LAYER = 'place';

/** Where a place mounts: the window's box; a document that has none (a test's page) keeps it in the room's column. */
export const placeMount = (doc = document) => doc.getElementById('place-window') || doc.getElementById('content');

/** `leave()` asks the guards and commits the room back (false: refused); `clearReturns()` lets go of the returns above the
 * window's layer; `room()` is the room on screen without it. */
export function createPlaceWindow({ app, layers, room, leave, clearReturns }) {
    const doc = app.ownerDocument, win = doc.defaultView, root = doc.documentElement;
    const scrim = doc.createElement('div'), box = doc.createElement('section');
    scrim.id = scrim.className = 'place-scrim';
    box.id = box.className = 'place-window';
    box.tabIndex = -1;
    box.setAttribute('role', 'dialog');
    box.setAttribute('data-layer-landing', '');  // its root takes the focus and draws no ring (style.css)
    // First in the box, as the drawer's × caps its rail: a keyboard meets the way out before the place's own controls.
    box.innerHTML = `<button class="shell-icon-control place-close" type="button" title="Close" aria-label="Close">${SHELL_ICONS.close}</button>`;
    const cross = box.querySelector('.place-close');
    // What grows and folds: an empty sheet of the box's own paper, there from the start, since a part put into the app as
    // the window opens has every room styled anew in the press's own frame.
    const paper = doc.createElement('div');
    paper.className = 'place-window';
    paper.setAttribute('aria-hidden', 'true');
    paper.style.pointerEvents = 'none';
    const parts = [scrim, box], under = [...app.children];
    const hide = (closed) => { if (closed) box.setAttribute('aria-hidden', 'true'); else box.removeAttribute('aria-hidden'); };
    hide(box.inert = true);
    app.append(scrim, paper, box);

    let page = '';         // the place shown, '' while none is
    let sheet = false;     // it opened as a sheet: the rooms under it rest until it closes, whatever the layout does meanwhile
    let motion = null;     // the window on its way in or out: { tracks, rate, settle, end }
    let entry = null;      // the way in of an open window, else null
    let exit = null;       // the way out of a closed window: a reopening voids it
    let covering = null;   // a closing whose room is still covered: { row, back, to, done, settle }
    let press = null;      // the pointer's last press outside an open window: what it was on, and what had the focus then
    let before = null;     // what had the focus as the window opened
    let overPopup = false; // the press now going on began while a menu was open, so it is that menu's

    const pageOf = (name) => doc.getElementById(`page-${name}`);
    const field = () => room()?.page.querySelector('.chat-field textarea');
    const usable = (node) => Boolean(node?.isConnected && node.getClientRects().length && !node.closest('[inert], [hidden]'));
    const settle = (uncovered) => { const closing = covering; covering = null; closing?.settle(uncovered); return closing; };
    const iconOf = (row) => app.querySelector(`.nav-rail [data-nav-page="${row}"]`);
    const drawAsLeaving = (on, shown = [...box.querySelectorAll('.page[data-leaving]')]) => {
        for (const part of [...parts, ...shown]) part?.toggleAttribute('data-leaving', on);
    };

    /** The window's way in, or `out`; the promise ends with it, or as a press turns it round. Asked before the window or its
     * page changes for it: what it measures then costs no layout of either. */
    function move(out, icon) {
        const before = motion, mine = motion = before || start(out, icon);
        if (before) {
            before.settle();
            mine.rate = -mine.rate;
            // Not `reverse()`: one whose first frame has not come yet would jump to its other end first.
            for (const track of mine.tracks) track.updatePlaybackRate(mine.rate);
        }
        const done = new Promise((settle) => { mine.settle = settle; });
        const frame = new Promise((next) => { win.requestAnimationFrame(next); });
        mine.end = () => {
            if (motion !== mine) return;
            motion = null;
            // What it leaves behind is the window as the stylesheet draws it, open or closed, in this same frame.
            for (const track of mine.tracks) track.cancel();
            paper.classList.remove('open');
            box.style.boxShadow = box.style.transform = box.style.contentVisibility = '';
            placeNoticesSoon();  // one placed below a row of the sheet on its way stands where that row was then (toast.js)
            mine.settle();
        };
        Promise.all([frame, ...mine.tracks.map((track) => track.finished.catch(() => null))]).then(mine.end);
        return done;
    }

    function start(out, icon) {
        const { open: opens, close: closes, ease } = sheetTiming(win), fades = motionMs('--motion-fade', win), tracks = [];
        const still = reducedMotion(win), rises = !still && icon && placeIsSheet(), from = !still && !rises && icon?.getBoundingClientRect();
        const duration = !rises && !from?.width ? fades : out ? closes : opens;
        const track = (el, frames, easing = 'linear', direction = out ? 'reverse' : 'normal') => {
            if (duration && el.animate) tracks.push(el.animate(frames, { duration, easing, direction, fill: 'both' }));
        };
        track(scrim, [{ opacity: 0 }, { opacity: 1 }]);
        if (rises) {
            // From where a finger has pulled it (drawer_drag.js), and off with the curve it came on, as the drawer.
            const way = [{ transform: 'translateY(100%)' }, { transform: box.style.transform || 'none' }];
            track(box, out ? way.reverse() : way, ease, 'normal');
        } else if (from?.width) {
            const at = box.getBoundingClientRect();
            paper.classList.add('open');
            Object.assign(paper.style, { inset: 'auto', margin: 0, left: `${box.offsetLeft}px`, top: `${box.offsetTop}px`, width: `${at.width}px`, height: `${at.height}px`, transformOrigin: '0 0' });
            box.style.boxShadow = 'none';  // the paper carries the one shadow meanwhile
            track(paper, [{ transform: `translate(${from.left - at.left}px, ${from.top - at.top}px) scale(${from.width / at.width}, ${from.height / at.height})` }, { transform: 'none' }], ease);
            // The page shows once the paper is four fifths on its way, some 90 ms in: earlier its words would stand beside
            // the paper, later the paper would be a large empty box.
            track(box, [{ opacity: 0 }, { opacity: 0, offset: 0.26 }, { opacity: 1 }]);
        } else track(box, [{ opacity: 0 }, { opacity: 1 }]);
        // Pressed on its icon, the window sets off before its page is laid out: on a slow computer the longest part of the press.
        if (!out && icon?.isConnected) {
            box.style.contentVisibility = 'hidden';
            win.requestAnimationFrame(() => win.requestAnimationFrame(() => { box.style.contentVisibility = ''; }));
        }
        return { tracks, rate: 1, settle: null, end: null };
    }

    // A press moves the focus to what is pressed, and in WebKit to nothing, before a click answers it. What had it as that
    // press began is what the window owes it back; a field pressed has it in its own right.
    function heldFocus() {
        const at = doc.activeElement;
        const moved = press && !takesTyping(at) && (at === doc.body || press.on.contains(at) || at.contains(press.on));
        const held = moved ? press.held : at, drawer = layers.get('drawer');
        // Pressed in the phone's drawer, which closes as the place opens: what the drawer itself owes its focus back to.
        return held === doc.body || box.contains(held) ? null : drawer?.el.contains(held) ? drawer.opener : held;
    }

    function show(next) {
        const place = next === 'chat' ? '' : next, was = page;
        if (place === was) return;
        page = place;
        if (!place) { shut(was); return; }
        box.setAttribute('aria-label', pageLabel(place));
        root.dataset.placeOpen = box.dataset.place = place;
        if (!was) open();
    }

    function open() {
        // Opened again on its way out, it still owes the focus it had not given back.
        before = heldFocus() || (covering?.back ? before : null);
        const icon = press?.on.closest?.('.nav-rail [data-nav-page]') || (placeIsSheet() ? press : null);
        press = null;
        sheet = placeIsSheet();
        exit = null;
        settle(false);
        const mine = entry = move(false, icon).then(() => {
            if (entry !== mine) return;
            entry = null;
            for (const part of under) part.setAttribute('data-still', '');  // its own motion rests (style.css)
        });
        drawAsLeaving(false);
        hide(box.inert = false);
        for (const part of parts) part.classList.add('open');
        layers.push({ id: LAYER, el: box, modal: true, container: true, live: [scrim], focus: false, opener: null, onClose: () => close() });
    }

    function shut(was) {
        const row = navRowFor(was), way = move(true, placeIsSheet() || iconOf(row));
        clearReturns();  // the window's own, while its layer still marks where they begin
        layers.remove(LAYER);
        hide(true);  // no dialog for the layer stack from now on; inert, which styles the whole page anew, waits for the end
        delete root.dataset.placeOpen;
        drawAsLeaving(true, [pageOf(was)]);  // drawn until the window has gone
        for (const part of parts) part.classList.remove('open');
        entry = null;
        const closing = covering = { row, back: false, to: null };
        closing.done = new Promise((done) => { closing.settle = done; });
        const mine = exit = way.then(() => {
            if (exit !== mine) return;
            exit = null;
            box.inert = true;
            drawAsLeaving(false);
            for (const part of under) part.removeAttribute('data-still');
        });
    }

    /** Closes the window and finds the room as it was; `to` takes the focus instead of what had it. False: refused. */
    async function close(to = null) {
        if (!page) return true;
        if (await leave() === false) return false;
        if (covering) Object.assign(covering, { back: true, to });
        return true;
    }

    /** The room is uncovered (app.js): the focus goes back to the very element that had it; if that is gone, to the unsent
     * message, never under a finger, where the keyboard would rise; else to the place's icon. A focus the person has placed
     * elsewhere since stays there, and `selected` words of a room take neither of the last two. Answers once whether the
     * window closed as it was opened (true) or for a way into a conversation (false); null: it did not close. */
    function giveBack(selected = false) {
        const closing = settle(true);
        if (closing?.back) focusBack(closing, selected);
        return closing && closing.back;
    }
    function focusBack(closing, selected, at = doc.activeElement) {
        if (at && at !== doc.body && !box.contains(at) && !at.closest('[inert]')) return;
        const draft = field(), icon = iconOf(closing.row);
        for (const target of [closing.to, before, ...(selected ? [] : [!isCoarsePointer() && draft?.value.trim() && draft, icon])]) {
            if (!target || !usable(target)) continue;
            const { scrollTop } = target;
            target.focus({ preventScroll: true });
            if (doc.activeElement !== target) continue;  // disabled meanwhile, or not seen
            if (target.scrollTop !== scrollTop) target.scrollTop = scrollTop;  // a long draft stays where it was read
            return;
        }
    }

    // In the Mac window an empty press in the native band drags the window (launcher_window_chrome.py asks the same two
    // lengths): there the veil is the title bar and closes nothing.
    const inTitleBar = ({ clientY }) => {
        const style = win.getComputedStyle(root), px = (name) => parseFloat(style.getPropertyValue(name)) || 0;
        const bar = px('--window-chrome-top'), row = px('scroll-padding-top');
        return clientY < (row > 0 ? Math.min(bar, row) : bar);
    };
    // On the window, before the pressed control takes the focus and before a menu hears the same press and closes.
    const onPress = ({ type, target, key }) => {
        // The keyboard waits for no motion: it ends there, and all that waits for its end is done before the focus moves on.
        if (key === 'Tab') motion?.end();
        if (!page) press = type === 'pointerdown' ? { on: target, held: doc.activeElement } : null;
        else overPopup = type === 'pointerdown' && (target === scrim || cross.contains(target)) && layers.hasPopup();
    };
    for (const type of ['pointerdown', 'keydown']) win.addEventListener(type, onPress, { capture: true, passive: true });
    // The second click of a double one (the first opened the window under it) closes nothing. While the window folds away
    // the veil still lies over the icons: a press on one is that icon's.
    const iconAt = ({ clientX: x, clientY: y }) => [...app.querySelectorAll('.nav-rail [data-nav-page]')].find((icon) => {
        const at = icon.getBoundingClientRect();
        return x >= at.left && x < at.right && y >= at.top && y < at.bottom;
    });
    scrim.addEventListener('click', (event) => {
        if (event.detail > 1 || overPopup || inTitleBar(event)) return;
        if (exit) iconAt(event)?.click(); else layers.back('scrim', LAYER);
    });
    cross.addEventListener('click', () => { if (!overPopup) layers.back('control', LAYER); });

    return {
        box, scrim, show, close, giveBack,
        isOpen: () => Boolean(page),
        asSheet: () => sheet,
        /** The window lies over the rooms: open, or closed and still on its way out. */
        covers: () => Boolean(page || exit),
        /** The way out of a closed window while it is still on it, else null. */
        gone: () => exit,
        /** The way in of an open window while it is still on it, else null: the covered rooms' `inert` waits for it. */
        arrived: () => entry,
        /** Settles once the room is uncovered (false: a place opened again), null where nothing covers it. */
        uncovered: () => covering?.done || null,
        /** The field in use lets go while its place still shows: a row of Settings saves itself, as whenever it is left. */
        letGo() { if (box.contains(doc.activeElement)) doc.activeElement.blur?.(); },
        /** A place opened or changed: the window takes the focus, unless the place gave it to what it was opened for. */
        takeFocus() { if (!box.contains(doc.activeElement)) box.focus({ preventScroll: true }); },
        /** The draft of the room under the window (contributions.js `draftPort`): words put into it from an open place close
         * the window, and stand there with the caret. */
        closingDraft: (draft) => ({ ...draft, insert(text) {
            const inserted = draft.insert(text);
            if (inserted) void close(field());
            return inserted;
        } }),
    };
}
