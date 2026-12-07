import assert from 'node:assert/strict';
import test from 'node:test';

import { takeFileDrops } from '../modules/window_file_drop.js';

// The window and the document as the module reads them: the window's listeners by type, the root's attributes, the
// modal surfaces open over the page, the open Project panel's box. `fire` sends one drag event, as the browser bubbles
// it to the window, and returns it: whether it was cancelled, and the drop effect it was left with ('unset': nobody
// wrote one).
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
        bound: () => [...listeners.values()].reduce((sum, set) => sum + set.size, 0),
        fire(type, target, { types = ['Files'], files = [], taken = false } = {}) {
            const event = { type, target, defaultPrevented: taken, dataTransfer: { types, files, dropEffect: taken ? 'copy' : 'unset' },
                preventDefault() { event.defaultPrevented = true; } };
            for (const fn of listeners.get(type) || []) fn(event);
            return event;
        },
        restore() { [globalThis.window, globalThis.document] = prior; },
    };
}

// What lies under the pointer: a node inside `within` (a room's page, a Project's panel), or shared chrome.
const inside = (within) => ({ within, closest: () => null });
const chrome = (id = '') => ({ closest: (selector) => (selector === `#${id}` ? {} : null) });
const holds = (box, node) => node === box || node?.within === box;

// A Project's panel: its bar and the pages of the rooms kept in it.
function projectPanel() {
    const panel = { pages: [], contains: (node) => holds(panel, node) || panel.pages.some((page) => holds(page, node)) };
    return panel;
}

// A room whose composer offered its field: shown and live until `page.shown` or `page.inert` says otherwise. Its
// words' box is `box`; `hint.scrollWidth` is what one line of the words needs, `hint.clientWidth` what the box gives.
function room({ main = false, panel = null, box = { left: 500, right: 900 } } = {}) {
    const lit = new Set(), staged = [];
    const page = { shown: true, inert: false,
        getClientRects: () => (page.shown ? [{}] : []),
        closest: (selector) => (selector === '[inert]' ? (page.inert ? page : null) : selector === '.project-panel' ? panel : null),
        contains: (node) => holds(page, node) };
    panel?.pages.push(page);
    const hint = { textContent: '', dataset: {}, covered: null, scrollWidth: 300, clientWidth: 400,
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
        sh.fire('dragenter', sidebar);
        // A crossing: the browser enters the next element, then leaves the last.
        sh.fire('dragenter', feed);
        sh.fire('dragleave', sidebar);
        assert.deepEqual([main.lit(), sh.receives()], [true, 'main']);
        // Out of the window, cancelled, or into a frame: the element it is over is left and nothing is entered.
        sh.fire('dragleave', feed);
        assert.deepEqual([main.lit(), sh.receives()], [false, null]);
        // A room that goes inert mid-drag loses the light at the next event.
        sh.fire('dragover', feed);
        assert.equal(main.lit(), true);
        main.page.inert = true;
        assert.equal(sh.fire('dragover', sidebar).dataTransfer.dropEffect, 'none');
        assert.deepEqual([main.lit(), sh.receives()], [false, null]);
        // A drag that ended without a word leaves the light until the next press: no drag runs under a new press.
        main.page.inert = false;
        sh.fire('dragover', feed);
        assert.equal(main.lit(), true);
        sh.fire('pointerdown', feed, { types: [] });
        assert.deepEqual([main.lit(), sh.receives()], [false, null]);
    } finally { main.release(); sh.restore(); }
});

test('the words keep to the part of the field that shows, in two small lines where one line does not fit', () => {
    const sh = shell();
    const panel = projectPanel();
    const main = room({ main: true }), project = room({ panel });
    try {
        // Main's field runs under the docked Project's panel from 700: that much of its words' box is covered.
        sh.doc.panel = { left: 700, right: 1400 };
        main.hint.scrollWidth = 230;
        main.hint.clientWidth = 196;
        sh.fire('dragover', chrome('project-panel-backdrop'));
        assert.deepEqual([main.hint.covered, 'wraps' in main.hint.dataset], [['--file-drop-covered', '200px'], true]);
        // The Project's own field lies in the panel: nothing of it is covered, and its words fit their line.
        sh.fire('dragover', inside(project.page));
        assert.deepEqual([project.hint.covered, 'wraps' in project.hint.dataset], [['--file-drop-covered', '0px'], false]);
        // The panel narrower (a wider window), Main's words fit one line again: the mark leaves.
        sh.doc.panel = { left: 1000, right: 1400 };
        main.hint.clientWidth = 396;
        sh.fire('dragover', chrome('project-panel-backdrop'));
        assert.deepEqual([main.hint.covered, 'wraps' in main.hint.dataset], [['--file-drop-covered', '0px'], false]);
    } finally { main.release(); project.release(); sh.restore(); }
});

test('a released composer leaves no light and, with the last one, no listener on the window', () => {
    const sh = shell();
    const panel = projectPanel();
    const main = room({ main: true }), project = room({ panel });
    try {
        sh.fire('dragover', inside(project.page));
        assert.deepEqual([project.lit(), sh.receives()], [true, 'project']);
        project.release();  // the room closes mid-drag
        assert.deepEqual([project.lit(), sh.receives()], [false, null]);
        assert.equal(sh.bound(), 5, 'Main still stands: one listener for each drag event and the press');
        main.release();
        assert.equal(sh.bound(), 0);
        assert.equal(sh.fire('dragover', chrome()).defaultPrevented, false, 'nothing of the module hears the window');
    } finally { main.release(); project.release(); sh.restore(); }
});
