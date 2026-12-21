/** The window takes a file dragged from the desktop while a room is on screen (docs/DESIGN.md "Composer owner
 * controls", principle 2).
 *
 * Each room's composer offers its field here (`takeFileDrops`, from chat_media.js `bindComposerFileTargets`); one
 * listener set on the window serves them all and leaves with the last composer. A drag that carries files can be let go
 * anywhere in the window, the sidebar included: only the receiving room's field lights (`drag-active` on its input
 * area) and says in its own words where the file goes, the rest of the window softens (`html[data-file-drop]`,
 * style.css), and the drop goes to that room's own stager, so nothing uploads before Send.
 *
 * Who receives: the room under the pointer (a Project's bar stands beside its page in the panel, so the panel is the
 * Project's reach; a room leaving under the pointer takes nothing, and nobody takes it in its place); the Project
 * panel's scrim over Main is Main; anywhere else (the sidebar, shared chrome) the one room on screen, and with Main and
 * a docked Project both on screen the Project, whose row the sidebar shows as chosen. Beside a docked Project a Main
 * whose field cannot say where the file goes (the panel covers its words) is covered: it takes nothing and is no second
 * room, so the Project takes the file from anywhere. Nobody receives while no room is on screen or a dialog owns the
 * window: nothing lights and the drop effect is "none".
 *
 * A file drag is never left to the browser, which would open the file in place of the app; a place with its own drop
 * (Files) cancels the event before it reaches the window and keeps it, and a drag that carries no files (words, a link,
 * a Widgets card) is not touched.
 *
 * The drag's end is read from what the browser sends: a drop, or a `dragleave` of the element the drag is over with no
 * `dragenter` before it. Inside the window the engines enter the next element before they leave the last, so only a drag
 * that left the window, was cancelled (Escape, released elsewhere) or went into a frame, whose own document the page
 * cannot see, ends that way. That leave is heard on the element itself (`follow`): one taken out of the document
 * mid-drag (a row redrawn, a notice gone) still gets its leave, which no longer reaches the window. A desktop file sends
 * no `dragend`, and a drag can end without a word to the page (Chromium's own protocol cancels one so). So while a field
 * is lit, whatever says that no drag runs puts it out (`watch`): a press, or a pointer seen at two places with no button
 * down (the pointer is the drag's own for as long as it runs; one place is no move, because WebKit repeats the pointer's
 * last place by itself when the page moves under it), a key, the window losing focus. A drag that does still run lights
 * its field again at its next event. A room that closes, goes inert or is covered by a dialog mid-drag loses the light
 * at the next event, and at once when its composer is released.
 */
import { tr } from './i18n.js';
import { modalSurfaces } from './ui_helpers.js';

const rooms = new Set();
let listening = null;  // the window's drag listeners, while a composer stands
let watching = null;   // the listeners for what says no drag runs, while a field is lit
let lit = null;        // the room whose field is lit
let over = null;       // the element the drag is over, as the browser last said

export function isFileDrag(event) {
    return Array.from(event.dataTransfer?.types || []).includes('Files');
}

// What a field may say, the sentence first ("anywhere" is true only while one room is on screen), then the compact
// words that still name the room where the sentence does not fit.
function fieldWords(main, alone) {
    if (main) {
        return [alone ? tr('chat.file_drop_main_anywhere', 'Drop files anywhere to attach to Main')
            : tr('chat.file_drop_main', 'Drop files to attach to Main'),
        tr('chat.file_drop_main_compact', 'Attach to Main')];
    }
    return [alone ? tr('chat.file_drop_project_anywhere', 'Drop files anywhere to attach to this project')
        : tr('chat.file_drop_project', 'Drop files to attach to this project'),
    tr('chat.file_drop_project_compact', 'Attach to this project')];
}

/** Write into `room`'s field the first of its words that shows whole there, and say whether any does. The words keep
 *  to the part of the field that shows (Main's field runs under a docked Project's panel); each is tried on one line
 *  and then in two small lines (style.css draws both where the placeholder stands, and one small line beside a typed
 *  draft). An empty field whose placeholder's column cannot hold even the compact words (a narrow room beside the
 *  mic's Transcribing… and Cancel) gives them the small line a typed draft gives them, across its whole text row
 *  (`data-row`); `spill` false keeps them to that column (whether Main is covered reads its field as it stands).
 *  Measured as rendered, lit or not: another interface language's words are as long as they are. */
function say({ hint, main }, alone, spill = true) {
    hint.toggleAttribute('data-row', false);
    if (place(hint, main, alone, [false, true])) return true;
    if (!spill || !hint.previousElementSibling?.matches?.(':placeholder-shown')) return false;
    hint.toggleAttribute('data-row', true);
    return place(hint, main, alone, [false]);
}

// The first of the words that shows whole where the hint stands, in each of the forms given (`small`: two small lines).
function place(hint, main, alone, forms) {
    // The box they stand in: the draft's column over an empty field, the whole text row beside a draft (style.css).
    const box = (hint.offsetParent || hint.parentElement).getBoundingClientRect();
    const panel = main ? document.querySelector('#project-panel.open')?.getBoundingClientRect() : null;
    hint.style.setProperty('--file-drop-covered', `${panel ? Math.max(0, box.right - Math.max(box.left, panel.left)) : 0}px`);
    for (const words of fieldWords(main, alone)) {
        for (const small of forms) {
            if (hint.textContent !== words) hint.textContent = words;
            hint.toggleAttribute('data-wraps', small);
            if (hint.scrollWidth <= hint.clientWidth && hint.scrollHeight <= hint.clientHeight) return true;
        }
    }
    return false;
}

// Main keeps its box behind Settings. It stops accepting files as soon as the page changes.
const onScreen = (room) => !room.page.matches?.('#page-chat:not(.active)')
    && room.page.getClientRects().length > 0 && !room.page.closest('[inert]');

/** The room that takes a file let go at `at`, and whether it is the only room on screen. */
function receiver(at) {
    if (modalSurfaces(document).length) return {};
    const live = [...rooms].filter(onScreen);
    // Beside a docked Project, a Main whose field cannot say even its compact words is covered.
    const shown = live.length > 1 ? live.filter((room) => !room.main || say(room, false, false)) : live;
    const aimed = [...rooms].filter((room) => room.reach.contains(at));
    const room = aimed.length ? aimed.find((each) => shown.includes(each))
        : (at.closest?.('#project-panel-backdrop') && shown.find((each) => each.main)) || shown.find((each) => !each.main) || shown[0];
    return { room, alone: shown.length < 2 };
}

/** Light `room`'s field with its words (no room: nothing is lit) and say on the root which room receives. */
function light(room = null, alone = false) {
    if (lit !== room) {
        lit?.inputArea.classList.toggle('drag-active', false);
        room?.inputArea.classList.toggle('drag-active', true);
        const root = document.documentElement;
        if (room) root.dataset.fileDrop = room.main ? 'main' : 'project';
        else delete root.dataset.fileDrop;
        if (!room !== !lit) watch(Boolean(room));
        lit = room;
    }
    if (lit) say(lit, alone);
}

/** Remember the element the drag is over, and hear its leave on the element itself. */
function follow(at) {
    if (at === over) return;
    over?.removeEventListener('dragleave', onLeave);
    over = at;
    over?.addEventListener('dragleave', onLeave);
}

// A drag event's target as an element: where an engine names a text node, the element that holds it.
const elementOf = (node) => (node?.nodeType === 3 ? node.parentElement : node);

function onLeave(event) {
    if (elementOf(event.target) === over) end();
}

/** No drag runs: nothing is remembered and nothing is lit. */
function end() {
    follow(null);
    light();
}

/** While a field is lit, hear what says that no drag runs; at rest the window holds none of these listeners. */
function watch(on) {
    watching?.abort();
    watching = on ? new AbortController() : null;
    if (!on) return;
    const heard = { capture: true, passive: true, signal: watching.signal };
    let seen = null;  // where the pointer was last seen with no button down
    const moved = ({ buttons, clientX, clientY }) => {
        if (buttons) return;
        if (seen && (seen[0] !== clientX || seen[1] !== clientY)) end();
        else seen = [clientX, clientY];
    };
    window.addEventListener('pointerdown', end, heard);
    window.addEventListener('pointermove', moved, heard);
    window.addEventListener('keydown', end, heard);
    window.addEventListener('blur', end, { signal: watching.signal });  // the window's own: a field's blur does not bubble
}

function onDrag(event) {
    if (!isFileDrag(event)) return;
    const at = elementOf(event.target);
    const taken = event.defaultPrevented;  // a place with its own drop already took it
    const { room, alone } = taken ? {} : receiver(at);
    event.preventDefault();
    if (event.type === 'drop') {
        end();
        room?.stage(event.dataTransfer?.files || []);
        return;
    }
    follow(at);
    if (!taken && event.dataTransfer) event.dataTransfer.dropEffect = room ? 'copy' : 'none';
    light(room, alone);
}

/** A room's composer offers its field to the window's file drags: `page` the room, `inputArea` what carries the lit
 *  state, `hint` where the words go, `main` whether the room is Main, `stage(files)` its stager. Returns the release. */
export function takeFileDrops({ page, inputArea, hint, main, stage }) {
    const room = { page, inputArea, hint, main, stage, reach: page.closest?.('.project-panel') || page };
    rooms.add(room);
    if (!listening) {
        listening = new AbortController();
        for (const type of ['dragenter', 'dragover', 'drop']) window.addEventListener(type, onDrag, { signal: listening.signal });
    }
    return () => {
        rooms.delete(room);
        if (lit === room) end();
        if (rooms.size) return;
        listening?.abort();
        listening = null;
        follow(null);
    };
}
