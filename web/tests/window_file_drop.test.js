import assert from 'node:assert/strict';
import test from 'node:test';

import { takeFileDrops } from '../modules/window_file_drop.js';

// The window and the document as the module reads them: the window's listeners by type, the root's attributes, the
// modal surfaces open over the page, the open Project panel's box. `fire` sends one event as the browser does: to the
// listeners of the element it is fired at (an event at a text node reaches its element), then, unless that element has
// left the document (`gone`), to the window's. It returns the event: whether it was cancelled, and the drop effect it
// was left with ('unset': nobody wrote one).
function shell() {
    const listeners = new Map();
    const doc = { documentElement: { dataset: {} }, modals: [], panel: null, querySelectorAll: () => doc.modals,
        querySelector: () => (doc.panel ? { getBoundingClientRect: () => doc.panel } : null) };
    const win = {
        addEventListener(type, fn, options) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
            options?.signal?.addEventListener('abort', () => listeners.get(type).delete(fn));
        },
    };
    const prior = [globalThis.window, globalThis.document];
    [globalThis.window, globalThis.document] = [win, doc];
    return {
        doc,
        receives: () => doc.documentElement.dataset.fileDrop ?? null,
        hears: (type) => (listeners.get(type)?.size || 0) > 0,
        bound: () => [...listeners.values()].reduce((sum, set) => sum + set.size, 0),
        fire(type, target, { types = ['Files'], files = [], taken = false, buttons = 0, at = [0, 0] } = {}) {
            const event = { type, target, buttons, clientX: at[0], clientY: at[1], defaultPrevented: taken,
                dataTransfer: { types, files, dropEffect: taken ? 'copy' : 'unset' },
                preventDefault() { event.defaultPrevented = true; } };
            const element = target?.nodeType === 3 ? target.parentElement : target;
            element?.heard?.get(type)?.(event);
            if (!element?.gone) for (const fn of [...(listeners.get(type) || [])]) fn(event);
            return event;
        },
        restore() { [globalThis.window, globalThis.document] = prior; },
    };
}

// What lies under the pointer: an element inside `within` (a room's page, a Project's panel) or shared chrome, with the
// listeners put on the element itself (`heard`); `text` is a text node of an element.
function element({ within = null, id = '' } = {}) {
    const heard = new Map();
    return { nodeType: 1, within, heard, gone: false, closest: (selector) => (id && selector === `#${id}` ? {} : null),
        addEventListener: (type, fn) => heard.set(type, fn),
        removeEventListener: (type, fn) => { if (heard.get(type) === fn) heard.delete(type); } };
}
const inside = (within) => element({ within });
const chrome = (id = '') => element({ id });
const text = (parentElement) => ({ nodeType: 3, parentElement });
const holds = (box, node) => node === box || node?.within === box;

// A Project's panel: its bar and the pages of the rooms kept in it.
function projectPanel() {
    const panel = { pages: [], contains: (node) => holds(panel, node) || panel.pages.some((page) => holds(page, node)) };
    return panel;
}

// A room whose composer offered its field: shown and live until `page.shown` or `page.inert` says otherwise. Its
// words' box is `box`; `hint.fits(words, small)` says whether those words show whole there, on one line or (`small`)
// in two small lines (`hint.row`: on the line of their own across the text row), which is all the module reads of the
// rendered words.
function room({ main = false, panel = null, box = { left: 500, right: 900 } } = {}) {
    const lit = new Set(), staged = [];
    const page = { shown: true, inert: false,
        getClientRects: () => (page.shown ? [{}] : []),
        closest: (selector) => (selector === '[inert]' ? (page.inert ? page : null) : selector === '.project-panel' ? panel : null),
        contains: (node) => holds(page, node) };
    panel?.pages.push(page);
    const hint = { textContent: '', small: false, row: false, covered: null, fits: () => true, clientWidth: 100, clientHeight: 20,
        scrollHeight: 20, get scrollWidth() { return hint.fits(hint.textContent, hint.small) ? 100 : 101; },
        toggleAttribute(name, on) { if (name === 'data-wraps') hint.small = on; if (name === 'data-row') hint.row = on; },
        parentElement: { getBoundingClientRect: () => box }, style: { setProperty: (name, value) => { hint.covered = [name, value]; } } };
    const release = takeFileDrops({ page, hint, main, stage: (files) => staged.push(...files),
        inputArea: { classList: { toggle: (name, on) => (on ? lit.add(name) : lit.delete(name)) } } });
    return { page, hint, staged, release, lit: () => lit.has('drag-active') };
}

const FILE = new File(['x'], 'dropped.txt', { type: 'text/plain' });

test('with one room on screen a file let go anywhere in the window goes to that room', () => {
    const sh = shell();
    const main = room({ main: true });
    try {
        const sidebar = chrome();
        // A drag that carries no files is not the window's: never cancelled, nothing lit, no drop effect written.
        for (const type of ['dragenter', 'dragover', 'drop']) {
            const words = sh.fire(type, sidebar, { types: ['text/plain'], files: [FILE] });
            assert.deepEqual([words.defaultPrevented, words.dataTransfer.dropEffect, main.lit(), sh.receives()], [false, 'unset', false, null]);
        }
        assert.equal(main.staged.length, 0);
        // A file over the sidebar: Main's field lights and says where the file goes; the root says who receives.
        assert.equal(sh.fire('dragenter', sidebar).defaultPrevented, true);
        const over = sh.fire('dragover', sidebar);
        assert.deepEqual([over.defaultPrevented, over.dataTransfer.dropEffect], [true, 'copy']);
        assert.deepEqual([main.lit(), sh.receives(), main.hint.textContent], [true, 'main', 'Drop files anywhere to attach to Main']);
        // Let go there, it is staged in Main, and nothing stays lit.
        assert.equal(sh.fire('drop', sidebar, { files: [FILE] }).defaultPrevented, true);
        assert.deepEqual([main.staged.map((file) => file.name), main.lit(), sh.receives()], [['dropped.txt'], false, null]);
    } finally { main.release(); sh.restore(); }
});

test('with two rooms on screen the room under the pointer receives, and elsewhere the Project the sidebar shows', () => {
    const sh = shell();
    const panel = projectPanel();
    const main = room({ main: true }), project = room({ panel }), kept = room({ panel });
    kept.page.shown = false;  // another Project room kept hidden in the same panel
    try {
        const takes = (at) => { sh.fire('dragover', at); return [main.lit(), project.lit(), kept.lit(), sh.receives()]; };
        assert.deepEqual(takes(inside(project.page)), [false, true, false, 'project']);
        assert.equal(project.hint.textContent, 'Drop files to attach to this project');
        assert.deepEqual(takes(inside(panel)), [false, true, false, 'project'], "the Project's bar, beside its page in the panel");
        assert.deepEqual(takes(inside(main.page)), [true, false, false, 'main']);
        assert.equal(main.hint.textContent, 'Drop files to attach to Main');
        assert.deepEqual(takes(chrome('project-panel-backdrop')), [true, false, false, 'main'], "the Project's scrim over Main is Main");
        assert.deepEqual(takes(chrome()), [false, true, false, 'project'], 'the sidebar: the open Project, its chosen row');
        sh.fire('drop', chrome('project-panel-backdrop'), { files: [FILE] });
        sh.fire('drop', chrome(), { files: [FILE] });
        assert.deepEqual([main.staged.length, project.staged.length, kept.staged.length], [1, 1, 0]);
        // Alone on screen (Main covered by it, inert), the Project takes the file from anywhere and says so.
        main.page.inert = true;
        assert.deepEqual(takes(chrome()), [false, true, false, 'project']);
        assert.equal(project.hint.textContent, 'Drop files anywhere to attach to this project');
    } finally { for (const each of [main, project, kept]) each.release(); sh.restore(); }
});

test('beside a docked Project a Main whose field cannot say its words takes nothing and is no second room', () => {
    const sh = shell();
    const panel = projectPanel();
    const main = room({ main: true }), project = room({ panel });
    try {
        const strip = chrome('project-panel-backdrop'), sidebar = chrome();
        const takes = (at) => { const over = sh.fire('dragover', at);
            return [over.dataTransfer.dropEffect, main.lit(), project.lit(), sh.receives(), project.hint.textContent]; };
        // The panel covers Main's words: not even the compact ones show whole in what is left of its field.
        main.hint.fits = () => false;
        const anywhere = ['copy', false, true, 'project', 'Drop files anywhere to attach to this project'];
        assert.deepEqual(takes(strip), anywhere, "a file over Main's strip goes to the Project, whose field says so");
        assert.deepEqual(takes(sidebar), anywhere, 'and from the sidebar: the Project is the one room that takes files');
        sh.fire('drop', strip, { files: [FILE] });
        assert.deepEqual([main.staged.length, project.staged.length], [0, 1]);
        // A Main whose field shows its words, the compact ones at least, takes the strip's file and is the second room.
        main.hint.fits = (words) => words === 'Attach to Main';
        assert.deepEqual(takes(strip).slice(0, 4), ['copy', true, false, 'main']);
        assert.equal(main.hint.textContent, 'Attach to Main');
        assert.deepEqual(takes(sidebar), ['copy', false, true, 'project', 'Drop files to attach to this project']);
        sh.fire('drop', strip, { files: [FILE] });
        assert.deepEqual([main.staged.length, project.staged.length], [1, 1]);
        // Alone on screen, Main takes the file whatever its field can say: nobody else could.
        project.page.shown = false;
        main.hint.fits = () => false;
        assert.deepEqual(takes(sidebar).slice(0, 4), ['copy', true, false, 'main']);
    } finally { main.release(); project.release(); sh.restore(); }
});

test('nobody receives while no room is on screen or a dialog owns the window, and the browser never opens the file', () => {
    const sh = shell();
    const main = room({ main: true });
    try {
        const refused = (at) => {
            const seen = ['dragenter', 'dragover'].map((type) => sh.fire(type, at));
            const drop = sh.fire('drop', at, { files: [FILE] });
            return [...seen.map((event) => [event.defaultPrevented, event.dataTransfer.dropEffect]), drop.defaultPrevented,
                main.lit(), sh.receives(), main.staged.length];
        };
        const nobody = [[true, 'none'], [true, 'none'], true, false, null, 0];
        main.page.shown = false;  // Settings, Dashboard or Circles is the page shown
        assert.deepEqual(refused(chrome()), nobody);
        main.page.shown = true;
        sh.doc.modals = [{ localName: 'div', getClientRects: () => [{}] }];  // a confirmation over the room
        assert.deepEqual(refused(inside(main.page)), nobody);
        // The dialog gone, the room takes the file again.
        sh.doc.modals = [];
        assert.equal(sh.fire('dragover', inside(main.page)).dataTransfer.dropEffect, 'copy');
        assert.equal(main.lit(), true);
    } finally { main.release(); sh.restore(); }
});

test('a room kept for its return behind another page is laid out but unseen, and nobody receives', () => {
    const sh = shell();
    const main = room({ main: true });
    try {
        // Settings is the page shown; style.css keeps Main laid out behind it, hidden with visibility and
        // content-visibility. The window takes the file but no room lights up or stages it.
        let covered = true;
        main.page.matches = (selector) => covered && selector === '#page-chat:not(.active)';
        const refused = (at) => {
            const seen = ['dragenter', 'dragover'].map((type) => sh.fire(type, at));
            const drop = sh.fire('drop', at, { files: [FILE] });
            return [...seen.map((event) => [event.defaultPrevented, event.dataTransfer.dropEffect]), drop.defaultPrevented,
                main.lit(), sh.receives(), main.staged.length];
        };
        const nobody = [[true, 'none'], [true, 'none'], true, false, null, 0];
        assert.deepEqual(refused(chrome()), nobody, 'the hidden room is no room on screen');
        assert.deepEqual(refused(inside(main.page)), nobody, 'not even under its own pointer');
        // Back on the chat page the retention is gone and the engine sees Main again: it takes the file as before.
        covered = false;
        const over = sh.fire('dragover', chrome());
        assert.deepEqual([over.defaultPrevented, over.dataTransfer.dropEffect, main.lit(), sh.receives(), main.hint.textContent],
            [true, 'copy', true, 'main', 'Drop files anywhere to attach to Main']);
        sh.fire('drop', chrome(), { files: [FILE] });
        assert.deepEqual(main.staged.map((file) => file.name), ['dropped.txt']);
    } finally { main.release(); sh.restore(); }
});

test('a room leaving under the pointer takes nothing, and nobody takes the file in its place', () => {
    const sh = shell();
    const panel = projectPanel();
    const main = room({ main: true }), leaving = room({ panel });
    leaving.page.inert = true;  // its panel still slides away, its bar under the pointer
    try {
        const over = sh.fire('dragover', inside(panel));
        assert.deepEqual([over.defaultPrevented, over.dataTransfer.dropEffect, main.lit(), leaving.lit()], [true, 'none', false, false]);
        sh.fire('drop', inside(panel), { files: [FILE] });
        assert.deepEqual([main.staged.length, leaving.staged.length], [0, 0]);
        // Anywhere else Main, the one room on screen, takes it.
        sh.fire('dragover', chrome());
        assert.deepEqual([main.lit(), main.hint.textContent], [true, 'Drop files anywhere to attach to Main']);
    } finally { main.release(); leaving.release(); sh.restore(); }
});

test('a place with its own drop keeps its drag', () => {
    const sh = shell();
    const main = room({ main: true });
    try {
        sh.fire('dragover', chrome());
        assert.equal(main.lit(), true, 'the case: a field was lit before the file reached Files');
        // Files cancelled the event and wrote its drop effect before it bubbled to the window.
        const theirs = sh.fire('dragover', chrome(), { taken: true });
        assert.deepEqual([theirs.dataTransfer.dropEffect, main.lit(), sh.receives()], ['copy', false, null]);
        sh.fire('drop', chrome(), { taken: true, files: [FILE] });
        assert.equal(main.staged.length, 0);
    } finally { main.release(); sh.restore(); }
});

test('the light leaves when the drag leaves the element it is over, never on a crossing inside the window', () => {
    const sh = shell();
    const main = room({ main: true });
    try {
        const sidebar = chrome(), feed = inside(main.page);
        const lit = () => [main.lit(), sh.receives()];
        sh.fire('dragenter', sidebar);
        // A crossing: the browser enters the next element, then leaves the last; the drag's own events go on.
        sh.fire('dragenter', feed);
        sh.fire('dragleave', sidebar);
        sh.fire('dragover', feed);
        assert.deepEqual(lit(), [true, 'main']);
        // Out of the window, cancelled, or into a frame: the element it is over is left and nothing is entered.
        sh.fire('dragleave', feed);
        assert.deepEqual(lit(), [false, null]);
        // The element under the drag leaves the document (a row redrawn, a notice gone): its leave no longer reaches
        // the window, and still ends the drag.
        const row = inside(main.page);
        sh.fire('dragover', row);
        row.gone = true;
        assert.deepEqual(lit(), [true, 'main'], 'the case: lit over a row that is gone');
        sh.fire('dragleave', row);
        assert.deepEqual(lit(), [false, null]);
        // An engine that names a text node: it is remembered as its element, whichever of the two the leave names.
        const label = chrome(), words = text(label);
        for (const [entered, left] of [[words, label], [label, words]]) {
            sh.fire('dragenter', entered);
            sh.fire('dragover', entered);
            assert.deepEqual(lit(), [true, 'main']);
            sh.fire('dragleave', left);
            assert.deepEqual(lit(), [false, null]);
        }
        // A room that goes inert mid-drag loses the light at the next event.
        sh.fire('dragover', feed);
        assert.equal(main.lit(), true);
        main.page.inert = true;
        assert.equal(sh.fire('dragover', sidebar).dataTransfer.dropEffect, 'none');
        assert.deepEqual(lit(), [false, null]);
    } finally { main.release(); sh.restore(); }
});

test('what says that no drag runs puts the field out, and is heard only while a field is lit', () => {
    const sh = shell();
    const main = room({ main: true });
    try {
        const feed = inside(main.page);
        const signals = ['pointerdown', 'pointermove', 'keydown', 'blur'];
        const heard = () => signals.filter(sh.hears);
        const lit = () => [main.lit(), sh.receives(), heard()];
        assert.deepEqual(heard(), [], 'at rest the window hears none of them');
        // A drag that ended without a word to the page (cancelled, let go elsewhere): a press, a key or the window
        // losing focus ends what it left.
        for (const signal of ['pointerdown', 'keydown', 'blur']) {
            sh.fire('dragover', feed);
            assert.deepEqual(lit(), [true, 'main', signals]);
            sh.fire(signal, feed, { types: [] });
            assert.deepEqual(lit(), [false, null, []], signal);
        }
        // So does the pointer coming back with no button down, once it is seen at a second place. One place is no
        // move (an engine repeats the pointer's last place by itself when the page moves under it), and a pointer
        // that moves with a button down says nothing of the kind.
        sh.fire('dragover', feed);
        for (const move of [{ at: [300, 200] }, { at: [300, 200] }, { at: [340, 260], buttons: 1 }]) sh.fire('pointermove', feed, { types: [], ...move });
        assert.deepEqual(lit(), [true, 'main', signals]);
        sh.fire('pointermove', feed, { types: [], at: [301, 200] });
        assert.deepEqual(lit(), [false, null, []]);
        // The drag's own events never end it, and each drag starts the pointer's places anew.
        sh.fire('dragover', feed);
        sh.fire('pointermove', feed, { types: [], at: [301, 200] });
        sh.fire('dragenter', feed);
        sh.fire('dragover', feed);
        assert.deepEqual(lit(), [true, 'main', signals]);
    } finally { main.release(); sh.restore(); }
});

test('the field says the words that show whole in the part of it that shows: the sentence, else the compact words', () => {
    const sh = shell();
    const panel = projectPanel();
    const main = room({ main: true }), project = room({ panel });
    try {
        const strip = chrome('project-panel-backdrop');
        const says = (each) => [each.hint.textContent, each.hint.small, each.hint.covered];
        // Main's field runs under the docked Project's panel from 700: that much of its words' box is covered, and
        // there one line of the sentence does not fit: it stands in two small lines.
        sh.doc.panel = { left: 700, right: 1400 };
        main.hint.fits = (words, small) => small || words === 'Attach to Main';
        sh.fire('dragover', strip);
        assert.deepEqual(says(main), ['Drop files to attach to Main', true, ['--file-drop-covered', '200px']]);
        // The Project's own field lies in the panel: nothing of it is covered, and its sentence fits its line.
        sh.fire('dragover', inside(project.page));
        assert.deepEqual(says(project), ['Drop files to attach to this project', false, ['--file-drop-covered', '0px']]);
        // Where the sentence does not show whole in either form (beside a typed draft, a longer language, less of the
        // field), the compact words name the room: on one line where that fits, in two small lines where not.
        main.hint.fits = (words) => words === 'Attach to Main';
        sh.fire('dragover', strip);
        assert.deepEqual(says(main).slice(0, 2), ['Attach to Main', false]);
        main.hint.fits = (words, small) => words === 'Attach to Main' && small;
        sh.fire('dragover', strip);
        assert.deepEqual(says(main).slice(0, 2), ['Attach to Main', true]);
        project.hint.fits = (words) => words === 'Attach to this project';
        sh.fire('dragover', inside(project.page));
        assert.deepEqual(says(project).slice(0, 2), ['Attach to this project', false]);
        // The panel narrower (a wider window), Main's sentence fits one line again: the small mark leaves.
        sh.doc.panel = { left: 1000, right: 1400 };
        main.hint.fits = () => true;
        sh.fire('dragover', strip);
        assert.deepEqual(says(main), ['Drop files to attach to Main', false, ['--file-drop-covered', '0px']]);
        // Beside a typed draft the words stand in the whole text row, their offset parent (style.css): what the panel
        // covers is measured against that box, not against the draft's column (#5035).
        main.hint.offsetParent = { getBoundingClientRect: () => ({ left: 440, right: 940 }) };
        sh.doc.panel = { left: 700, right: 1400 };
        sh.fire('dragover', strip);
        assert.deepEqual(says(main)[2], ['--file-drop-covered', '240px']);
    } finally { main.release(); project.release(); sh.restore(); }
});

test('an empty field whose placeholder column holds no words gives them the line across its text row; who receives stays (#5035)', () => {
    const sh = shell();
    const panel = projectPanel();
    const main = room({ main: true }), project = room({ panel });
    try {
        // A narrow docked Project, its empty field beside the mic's Transcribing… and Cancel: no words show whole in the
        // placeholder's column; across the text row (the line a typed draft gives them) the compact ones do.
        let empty = true;
        project.hint.previousElementSibling = { matches: (selector) => selector === ':placeholder-shown' && empty };
        project.hint.fits = (words) => (project.hint.row || !empty) && words === 'Attach to this project';
        const says = (each) => [each.lit(), each.hint.textContent, each.hint.row, each.hint.small];
        sh.fire('dragover', inside(project.page));
        assert.deepEqual(says(project), [true, 'Attach to this project', true, false], 'the words on their own line, whole');
        assert.equal(sh.receives(), 'project');
        sh.fire('drop', inside(project.page), { files: [FILE] });
        assert.deepEqual([main.staged.length, project.staged.length], [0, 1], 'the Project the field named takes the file');
        // A typed draft gives the words that line anyway: no mark of the empty field's own.
        empty = false;
        sh.fire('dragover', inside(project.page));
        assert.deepEqual(says(project), [true, 'Attach to this project', false, false]);
        // Where the placeholder's column holds them (a wider room), they stand there as before.
        empty = true;
        project.hint.fits = () => true;
        sh.fire('dragover', inside(project.page));
        assert.deepEqual(says(project), [true, 'Drop files to attach to this project', false, false]);
        // Whether Main beside it is covered is read from its field's own column: a Main that could say its words only
        // on that line stays covered, and the Project takes the file from Main's strip.
        main.hint.previousElementSibling = { matches: () => true };
        main.hint.fits = (words) => main.hint.row && words === 'Attach to Main';
        sh.fire('dragover', chrome('project-panel-backdrop'));
        assert.deepEqual([main.lit(), main.hint.row, sh.receives(), project.hint.textContent],
            [false, false, 'project', 'Drop files anywhere to attach to this project']);
        sh.fire('drop', chrome('project-panel-backdrop'), { files: [FILE] });
        assert.deepEqual([main.staged.length, project.staged.length], [0, 2]);
    } finally { main.release(); project.release(); sh.restore(); }
});

test('a released composer leaves no light and, with the last one, no listener behind', () => {
    const sh = shell();
    const panel = projectPanel();
    const main = room({ main: true }), project = room({ panel });
    try {
        const feed = inside(project.page), sidebar = chrome();
        sh.fire('dragover', feed);
        assert.deepEqual([project.lit(), sh.receives()], [true, 'project']);
        project.release();  // the room closes mid-drag
        assert.deepEqual([project.lit(), sh.receives()], [false, null]);
        // Main still stands: the window still takes a file for it.
        sh.fire('dragover', sidebar);
        assert.deepEqual([main.lit(), sh.receives(), main.hint.textContent], [true, 'main', 'Drop files anywhere to attach to Main']);
        main.release();
        assert.deepEqual([main.lit(), sh.receives(), sh.bound(), feed.heard.size, sidebar.heard.size], [false, null, 0, 0, 0]);
        assert.equal(sh.fire('dragover', sidebar).defaultPrevented, false, 'nothing of the module hears the window');
    } finally { main.release(); project.release(); sh.restore(); }
});
