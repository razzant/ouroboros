import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { jsonPost } from '../modules/api_client.js';
import { createLayerStack } from '../modules/layers.js';
import { filesPageTemplate } from '../modules/files.js';
import { editsChanged, readUnsaved, reloadWhenSaved, serverAway } from '../modules/tab_state.js';
import { keepWindowHandover } from '../modules/window_handover.js';
import { memoryStorage, PREVIEW_SCOPE } from './chat_dom_fixture.js';
import { Stub } from './helpers/settings_dom.js';
import { toneOf } from './helpers/button_html.js';

test('Files keeps location and actions in the band, with the filter first in its scrolling list', () => {
    const page = new Stub('div');
    page.innerHTML = filesPageTemplate();
    const band = page.querySelector('.files-band'), list = page.querySelector('.files-sidebar');
    for (const id of ['files-breadcrumb', 'files-new-file', 'files-new-dir', 'files-paste']) {
        assert.ok(band.contains(page.querySelector(`#${id}`)), id);
        assert.equal(list.contains(page.querySelector(`#${id}`)), false, id);
    }
    assert.ok(list.firstElementChild.contains(page.querySelector('#files-search')));
    assert.ok(list.contains(page.querySelector('#files-list')));
    assert.ok(list.classList.contains('scroll-fade-y'), 'the filter and entries fade together on their one scroller');
    assert.equal(page.querySelector('#files-list').classList.contains('scroll-fade-y'), false, 'no second mask on the inner list');
    assert.equal(band.contains(page.querySelector('#files-search')), false);
    assert.equal(page.querySelector('#files-search').getAttribute('type'), 'search', 'Escape can clear a filter before Back');
    assert.equal(page.querySelector('[data-files-back]'), null, 'a preview uses the shell slot too');
    // A file's Save is the save tone Settings' Save wears (DESIGN principle 4: green for save), never the primary crimson.
    assert.deepEqual([toneOf(page.querySelector('#files-save')), toneOf(page.querySelector('#files-discard'))], ['btn-save', 'btn-ghost']);
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
    assert.match(css, /\.files-layout \{[^}]*position: absolute;[^}]*inset: 0;/);
    const sidebar = css.match(/\.files-sidebar \{([^}]+)\}/)[1];
    assert.doesNotMatch(sidebar, /border-right:/, 'the scrolling mask does not erase the column divider');
    assert.match(css, /\.files-preview \{[^}]*border-left: 1px solid var\(--divider\)/);
    assert.match(css, /@container files \(max-width: 700px\) \{[^@]+?\.files-preview \{ border-left: 0; \}/,
        'a file shown alone has no column divider');
    assert.doesNotMatch(sidebar, /background:/, 'the column does not paint its own sheet');
    const ui = readFileSync(new URL('../ui.css', import.meta.url), 'utf8');
    assert.match(css, /\.files-layout\s+\.files-sidebar\s*\{\s*--scroll-fade-top-clear:\s*var\(--files-band-h,\s*0px\);\s*\}/,
        'Files supplies only its measured band height to the shared mask');
    const top = ui.match(/:where\(\.scroll-fade-y\[data-scroll-above\]\)\s*\{([^}]+)\}/)[1];
    assert.match(top, /--scroll-fade-inset:\s*min\(100%,\s*var\(--scroll-fade-top-clear\)\);/,
        'only a scrolled list clears the band, at most its own height');
    assert.match(top, /--scroll-fade-top:\s*var\(--scroll-fade-y-depth\);/,
        'the top fade runs one actual fade depth below the band');
    const vertical = ui.match(/:where\(\.scroll-fade-y,\s*\[data-fold-clipped\]\)\s*\{([^}]+)\}/)[1];
    assert.match(vertical, /--scroll-fade-y-depth:\s*min\(var\(--scroll-fade-edge\),\s*max\(0px,\s*\(100%\s*-\s*var\(--scroll-fade-inset\)\)\s*\*\s*var\(--scroll-fade-limit\)\)\);/,
        'the fade cannot take more than its share of the space left below the band');
    // The stops of the top end, whitespace collapsed: transparent through the band, then the curve (its values pinned in
    // scroll_fade.test.js) laid from the band's edge over one fade depth, opaque at its end.
    const image = vertical.match(/--scroll-fade-y-image:\s*linear-gradient\(([\s\S]+)\);/)[1].replace(/\s+/g, ' ');
    const stops = image.split(/,(?![^(]*\))/).map((stop) => stop.trim());
    assert.equal(stops[0], 'to bottom');
    assert.equal(stops[1], 'transparent var(--scroll-fade-inset)', 'the list is transparent through the band');
    const opaque = stops.indexOf('#000 calc(var(--scroll-fade-inset) + var(--scroll-fade-top))');
    assert.ok(opaque > 2, 'and opaque one fade depth below it');
    const ramp = stops.slice(2, opaque).map((stop) => stop.match(/calc\(var\(--scroll-fade-inset\) \+ var\(--scroll-fade-top\) \* ([\d.]+)\)$/));
    assert.ok(ramp.every(Boolean), 'every stop between lies on the band\'s edge plus a share of the depth');
    assert.ok(ramp.every((m, i) => i === 0 || Number(m[1]) > Number(ramp[i - 1][1])), 'in rising order: it fades in right below the band');
    // The band's location row takes the band's inset alone (a phone showed it 28px in, the rows 12px).
    assert.match(css, /\.files-band > \.files-browser-header \{ padding-inline: 0; \}/);
    assert.match(css, /\.app-page-tabs \{[^}]*padding: 0 var\(--page-header-padding-x\)/, 'the band itself keeps the page\'s inset');
    // With a return the rail keeps 14rem only while the band is wide: a tablet's column keeps its last action in it.
    assert.match(css, /html\[data-layout="docked"\] \.app-page-header\[data-lead\]\[data-return\] \{ grid-template-columns: minmax\(min\(14rem, 40%\), 1fr\) auto; \}/);
    assert.doesNotMatch(css, /minmax\(14rem, 1fr\)/, 'a fixed 14rem pushed Refresh past a 768px window\'s edge');
});

test('a file shown alone names its folder in the shell layer; beside the list it owes no level Back', () => {
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    const layers = createLayerStack({ win: null, doc: null });
    let closed = 0;
    const state = { path: '.' };
    const context = vm.createContext({ layers, state, FILE_LAYER: 'files-file', previewEl: null, closeFile: () => { closed++; } });
    vm.runInContext(source.match(/    function syncLayer\(open\) \{[\s\S]+?\n    \}/)[0], context);
    context.syncLayer(true);
    assert.equal(layers.page().back.label, 'Files');
    assert.equal(layers.page().back.title, 'Files', 'the root is "Back to Files", never "Files › ."');
    layers.back(); assert.equal(closed, 1); assert.equal(layers.size(), 0);
    state.path = 'notes/work';
    context.syncLayer(true);
    assert.equal(layers.page().back.label, 'work');
    assert.equal(layers.page().back.title, 'Files › notes/work');
    context.syncLayer(false);
    assert.equal(layers.size(), 0); assert.equal(closed, 1, 'wide layout takes no Back step');
    state.path = '/';
    context.syncLayer(true);
    assert.equal(layers.page().back.label, 'Files', 'the filesystem root has a name too');
    layers.destroy();
});

test('a file shown alone gives focus to its Back, unless the caller names a control: a new file\'s name', () => {
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    const node = (name) => ({ name, getClientRects: () => [1], focus() { context.document.activeElement = this; } });
    const back = node('back'), nameField = node('name'), previewEl = node('preview'), row = node('row');
    const context = vm.createContext({
        document: { activeElement: null, body: {} }, lastFocus: null, listScroll: 0, previewEl,
        layoutEl: { dataset: { filesView: 'list' }, contains: () => false }, sidebarEl: {},
        listEl: { querySelectorAll: () => [row] }, page: { querySelector: () => back, contains: () => false },
        placeStatus() {}, singlePane: () => true, syncLayer() {},
    });
    vm.runInContext(source.match(/    function showPane\(view, focusTarget = null\) \{[\s\S]+?\n    \}/)[0], context);
    context.showPane('file', previewEl);
    assert.equal(context.document.activeElement, back, 'an opened file: Back, where it leads');
    context.layoutEl.dataset.filesView = 'list';
    context.showPane('file', nameField);
    assert.equal(context.document.activeElement, nameField, '"+ File": its name field, where the owner types');
});

test('focus on the round Back goes to the file\'s row when both panes come back and the Back goes with its layer', () => {
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    let backShown = true;
    const node = (name, rects = () => [1]) => ({ name, getClientRects: rects, focus() { context.document.activeElement = this; } });
    const back = node('back', () => (backShown ? [1] : [])), row = node('row'), editor = node('editor');
    const pageNodes = new Set([back, row, editor]);
    const context = vm.createContext({
        document: { activeElement: back, body: {} }, lastFocus: null, listScroll: 0, previewEl: node('preview'),
        // Back stands in the page's header, outside the panes.
        layoutEl: { dataset: { filesView: 'file' }, contains: (el) => el === row || el === editor }, sidebarEl: {},
        listEl: { querySelectorAll: () => [row] },
        page: { querySelector: () => (backShown ? back : null), contains: (el) => backShown ? pageNodes.has(el) : el !== back && pageNodes.has(el) },
        placeStatus() {}, singlePane: () => false,
        // The wide layout owes no Back: its layer ends and the shell takes the button away.
        syncLayer(open) { if (!open) backShown = false; },
    });
    vm.runInContext(source.match(/    function showPane\(view, focusTarget = null\) \{[\s\S]+?\n    \}/)[0], context);
    context.showPane('file');
    assert.equal(context.document.activeElement, row, 'focus lands on a shown control, never on the page\'s body');
    // A control still in sight keeps its focus.
    context.document.activeElement = editor;
    context.showPane('file');
    assert.equal(context.document.activeElement, editor);
});

test('a Files dialog takes its tone from its caller, never from its words', async () => {
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    const asked = [];
    const context = vm.createContext({
        openConfirmDialog: async (options) => { asked.push(options); return false; },
        state: { editorDirty: false, path: '.', selectedPath: 'notes.md', entries: [{ path: 'notes.md', name: 'notes.md', type: 'file' }] },
    });
    for (const name of ['showModal', 'canLeaveEditor', 'createDirectory', 'deleteSelectedEntry'])
        vm.runInContext(source.match(new RegExp(`    async function ${name}\\([\\s\\S]+?\\n    \\}`))[0], context);
    await context.showModal({ title: 'Delete the note?', message: 'This cannot be undone.', confirmLabel: 'Delete' });
    await context.showModal({ title: 'Remove the note?', message: 'This cannot be undone.', confirmLabel: 'Remove', danger: true });
    assert.deepEqual(asked.splice(0).map((options) => options.danger), [false, true], 'the word Delete is not red and Remove is when the caller says so');
    // Each of the page's three dialogs, opened by its own action, says its tone: leaving unsaved edits and deleting are
    // destructive, a new folder is not (whatever their words).
    context.state.editorDirty = true;
    await context.canLeaveEditor();
    context.state.editorDirty = false;
    await context.createDirectory();
    await context.deleteSelectedEntry();
    assert.deepEqual(asked.map((options) => options.danger), [true, false, true]);
    assert.doesNotMatch(source, /danger:\s*\/[^/]+\/i?\.test\(/, 'no tone guessed from a label');
});

test('a Save the server has not answered leaves the editor unsaved: typed back, refused or unanswered, no edit is lost and none is written twice', async () => {
    // The page's own editor, its Save and its marker (files.js), over the real write gateway and the renewed window's
    // question and reload (tab_state.js, window_handover.js). Synthetic text only; no server, page or window runs.
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    const state = { path: '.', selectedPath: 'notes.md', selectedType: 'file', editorPath: 'notes.md', editorFilename: 'notes.md',
        editorOriginalFilename: 'notes.md', editorOriginal: 'A', editorValue: 'A', editorDirty: false, editorWritable: true,
        editorIsNew: false, editorSaving: false };
    const element = () => ({ listeners: {}, children: [], value: '', setAttribute() {}, focus() {},
        appendChild(child) { this.children.push(child); return child; }, addEventListener(type, fn) { this.listeners[type] = fn; } });
    let editor = null;
    const statuses = [];
    const context = vm.createContext({
        state, draftRevision: 0, document: { createElement: element, activeElement: {} }, release: null,
        previewContentEl: { querySelector: (selector) => (selector === '.files-editor' ? editor : null) },
        previewPathEl: {}, previewMetaEl: {}, saveBtn: {}, discardBtn: {}, downloadBtn: {}, openExternalBtn: {},
        markUnsaved() {}, editsChanged, readUnsaved, jsonPost, showStatus: (text) => { statuses.push(text); },
        metaLine: (...parts) => parts.filter(Boolean).join(' · '), formatBytes: (size) => `${size} B`, loadDirectory: async () => {},
    });
    for (const head of [/    function renderEditor\(content, options = \{\}\) \{[\s\S]+?\n    \}/,
        /    function updateEditorActions\(\) \{[\s\S]+?\n    \}/, /    async function saveCurrentFile\(\) \{[\s\S]+?\n    \}/]) {
        vm.runInContext(source.match(head)[0], context);
    }
    vm.runInContext(`release = ${source.match(/^    readUnsaved\(.*$/m)[0].trim()}`, context);
    editor = context.renderEditor('A', { isNew: false }).children[0];
    const type = (text) => { editor.value = text; editor.listeners.input(); };
    // The write as the server's gateway answers it: held until the test lets it answer, or fail with no answer at all.
    const posts = [], prior = globalThis.fetch;
    let answer = null;
    globalThis.fetch = async (_url, init = {}) => {
        posts.push(JSON.parse(init.body).content);
        return new Promise((resolve, reject) => { answer = { resolve, reject }; });
    };
    const written = { ok: true, status: 200, json: async () => ({ path: 'notes.md', name: 'notes.md', display_path: 'notes.md', size: 1 }) };
    // The macOS shell: its port, its question once the page takes no more input, and a reload for new code.
    const listeners = new Map();
    const win = { webkit: { messageHandlers: { ouroborosWindowTab: { postMessage() {} } } },
        addEventListener: (type, fn) => listeners.set(type, fn), removeEventListener: (type) => listeners.delete(type) };
    const doc = { querySelector: (selector) => (selector === 'meta[name="ouroboros-chat-preview-scope"]' ? { content: PREVIEW_SCOPE } : null) };
    const stop = keepWindowHandover({ win, doc, storage: () => memoryStorage(), notify: () => null });
    const ask = () => { const detail = { answer: '' }; listeners.get('ouro:window-unsaved')({ detail }); return detail.answer.split('\n')[0]; };
    let reloads = 0;
    const reload = () => { reloads += 1; };
    try {
        type('B');
        assert.deepEqual([ask(), reloadWhenSaved(reload, win)], ['unsaved', true], 'an edit: the sheet asks, the reload waits');
        // Refused before it was sent (a restart under way): the file is as it was, so typing back to it is no change.
        serverAway(true);
        await assert.rejects(context.saveCurrentFile(), (error) => error.body?.saved === false);
        serverAway(false);
        assert.deepEqual([posts, state.editorOriginal, state.editorDirty], [[], 'A', true]);
        type('A');
        assert.deepEqual([state.editorDirty, ask(), reloads], [false, 'clear', 1], 'clean again: the reload that waited goes');
        // A write in flight, and the text typed back (or undone) before it answers: the file may yet hold B.
        type('B');
        assert.equal(reloadWhenSaved(reload, win), true);
        const saving = context.saveCurrentFile();
        type('A');
        assert.deepEqual([posts, state.editorDirty, ask(), reloads], [['B'], true, 'unsaved', 1], 'never "clear" while the write may land');
        answer.resolve(written);
        await saving;
        assert.deepEqual([state.editorOriginal, state.editorValue, state.editorDirty, ask(), reloads], ['B', 'A', true, 'unsaved', 1]);
        assert.equal(statuses.at(-1), 'Saved. Newer edits are still unsaved.');
        // The owner's Save of A gets no answer (the server restarted): either text may be the file's until a Save is confirmed.
        const unanswered = context.saveCurrentFile();
        answer.reject(new TypeError('Load failed'));
        await assert.rejects(unanswered, TypeError);
        type('B');
        type('A');
        assert.deepEqual([posts, state.editorOriginal, state.editorDirty, ask(), reloads], [['B', 'A'], null, true, 'unsaved', 1],
            'nothing is written again by itself, and typing back proves nothing');
        const confirmed = context.saveCurrentFile();
        answer.resolve(written);
        await confirmed;
        assert.deepEqual([posts, state.editorOriginal, state.editorDirty, ask(), reloads, statuses.at(-1)],
            [['B', 'A', 'A'], 'A', false, 'clear', 2, 'Saved.'], 'only the owner\'s own confirmed Save settles it');
    } finally {
        stop();
        context.release();
        serverAway(false);
        editsChanged();
        globalThis.fetch = prior;
    }
});
