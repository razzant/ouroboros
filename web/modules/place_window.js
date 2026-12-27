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
 * What is covered is inert from the opening press until the window has gone (`gone`); only then does anything in it take
 * the focus (`giveBack`).
 *
 * ×, Escape, Back and a press outside ask the leave guards and find the room as it was; a way into a conversation closes
 * the window first and then lands there (page_navigation.js). The focus goes back to the very element that had it before
 * the press that opened the window. */

import { isCoarsePointer, placeIsSheet } from './layout.js';
import { afterMotion } from './motion.js';
import { SHELL_ICONS } from './page_icons.js';
import { navRowFor, pageLabel } from './pages.js';
import { takesTyping } from './selection_lifecycle.js';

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
    const parts = [scrim, box], under = [...app.children];
    const away = (closed) => { box.inert = closed; if (closed) box.setAttribute('aria-hidden', 'true'); else box.removeAttribute('aria-hidden'); };
    away(true);
    app.append(...parts);

    let page = '';         // the place shown, '' while none is
    let sheet = false;     // it opened as a sheet: the rooms under it rest until it closes, whatever the layout does meanwhile
    let exit = null;       // the way out of a closed window: a reopening voids it
    let covering = null;   // a closing whose room is still covered: { row, back, to, done, settle }
    let press = null;      // the pointer's last press outside an open window: what it was on, and what had the focus then
    let before = null;     // what had the focus as the window opened
    let overPopup = false; // the press now going on began while a menu was open, so it is that menu's

    const pageOf = (name) => doc.getElementById(`page-${name}`);
    const field = () => room()?.page.querySelector('.chat-field textarea');
    const usable = (node) => Boolean(node?.isConnected && node.getClientRects().length && !node.closest('[inert], [hidden]'));
    const settle = (uncovered) => { const closing = covering; covering = null; closing?.settle(uncovered); return closing; };
    // Nothing of the window is drawn any more: the marks of its way out go, and what lay under it moves again.
    const putAway = () => {
        for (const part of [...parts, ...box.querySelectorAll('.page[data-leaving]')]) part.removeAttribute('data-leaving');
        for (const part of under) part.removeAttribute('data-still');
    };

    // A press moves the focus to what is pressed, and in WebKit to nothing, before a click answers it. What had it as that
    // press began is what the window owes it back; a field pressed has it in its own right.
    function heldFocus() {
        const at = doc.activeElement;
        const moved = press && !takesTyping(at) && (at === doc.body || press.on.contains(at) || at.contains(press.on));
        const held = moved ? press.held : at, drawer = layers.get('drawer');
        // Pressed in the phone's drawer, which closes as the place opens: what the drawer itself owes its focus back to.
        return held === doc.body ? null : drawer?.el.contains(held) ? drawer.opener : held;
    }

    function show(next) {
        const place = next === 'chat' ? '' : next, was = page;
        if (place === was) return;
        if (place && !was) open();
        page = place;
        if (!place) { shut(was); return; }
        box.setAttribute('aria-label', pageLabel(place));
        root.dataset.placeOpen = place;
    }

    function open() {
        before = heldFocus();
        sheet = placeIsSheet();
        exit = null;
        settle(false);
        putAway();
        away(false);
        for (const part of parts) part.classList.add('open');
        for (const part of under) part.setAttribute('data-still', '');  // its own motion rests (style.css)
        layers.push({ id: LAYER, el: box, modal: true, container: true, live: [scrim], focus: false, opener: null, onClose: () => close() });
    }

    function shut(was) {
        clearReturns();  // the window's own, while its layer still marks where they begin
        layers.remove(LAYER);
        away(true);
        delete root.dataset.placeOpen;
        for (const part of [...parts, pageOf(was)]) part?.setAttribute('data-leaving', '');  // drawn until the window has gone
        for (const part of parts) part.classList.remove('open');
        const closing = covering = { row: navRowFor(was), back: false, to: null };
        closing.done = new Promise((done) => { closing.settle = done; });
        const mine = exit = Promise.all(['transform', 'opacity'].map((property) => afterMotion(box, { property, win }).done)).then(() => {
            if (exit !== mine) return;
            exit = null;
            putAway();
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
     * elsewhere since stays there, and `selected` words of a room take neither of the last two. */
    function giveBack(selected = false) {
        const closing = settle(true), at = doc.activeElement;
        if (!closing?.back || (at && at !== doc.body && !box.contains(at) && !at.closest('[inert]'))) return;
        const draft = field(), icon = app.querySelector(`.nav-rail [data-nav-page="${closing.row}"]`);
        const target = [closing.to, before, ...(selected ? [] : [!isCoarsePointer() && draft?.value.trim() && draft, icon])].find((node) => node && usable(node));
        if (!target) return;
        const { scrollTop } = target;
        target.focus({ preventScroll: true });
        if (target.scrollTop !== scrollTop) target.scrollTop = scrollTop;  // a long draft stays where it was read
    }

    // In the Mac window an empty press in the native band drags the window (launcher_window_chrome.py asks the same two
    // lengths): there the veil is the title bar and closes nothing.
    const inTitleBar = ({ clientY }) => {
        const style = win.getComputedStyle(root), px = (name) => parseFloat(style.getPropertyValue(name)) || 0;
        const bar = px('--window-chrome-top'), row = px('scroll-padding-top');
        return clientY < (row > 0 ? Math.min(bar, row) : bar);
    };
    // On the window, before the pressed control takes the focus and before a menu hears the same press and closes.
    const onPress = ({ type, target }) => {
        if (!page) press = type === 'pointerdown' ? { on: target, held: doc.activeElement } : null;
        else overPopup = target === scrim && layers.hasPopup();
    };
    for (const type of ['pointerdown', 'keydown']) win.addEventListener(type, onPress, { capture: true, passive: true });
    // The second click of a double one (the first opened the window under it) closes nothing.
    scrim.addEventListener('click', (event) => { if (event.detail < 2 && !overPopup && !inTitleBar(event)) layers.back('scrim', LAYER); });
    box.querySelector('.place-close').addEventListener('click', () => layers.back('control', LAYER));

    return {
        box, scrim, show, close, giveBack,
        isOpen: () => Boolean(page),
        asSheet: () => sheet,
        /** The window lies over the rooms: open, or closed and still on its way out. */
        covers: () => Boolean(page || exit),
        /** The way out of a closed window while it is still on it, else null. */
        gone: () => exit,
        /** What the covered rooms' `inert` waits for as the window opens; nothing moves in yet. */
        arrived: () => null,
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
