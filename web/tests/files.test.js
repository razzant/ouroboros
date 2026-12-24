import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { createLayerStack } from '../modules/layers.js';
import { filesPageTemplate } from '../modules/files.js';
import { factText, markNote, refreshFailed, requestFailed, say, sizeLine } from '../modules/files_say.js';
import { SHELL_ICONS } from '../modules/page_icons.js';
import { escapeHtmlAttr, keepLineBreaks } from '../modules/utils.js';
import { Stub } from './helpers/settings_dom.js';
import { toneOf } from './helpers/button_html.js';

test('Files keeps its location in the band and its actions in the header\'s row, with the filter first in its scrolling list', () => {
    const page = new Stub('div');
    page.innerHTML = filesPageTemplate();
    const band = page.querySelector('.files-band'), list = page.querySelector('.files-sidebar');
    const row = page.querySelector('.app-page-toolbar');
    assert.ok(band.contains(page.querySelector('#files-breadcrumb')) && !list.contains(page.querySelector('#files-breadcrumb')));
    // Owner decision 27.11.2026 (Files on a phone: two rows above the list): the actions stand in the header's row in
    // every layout, before Refresh, one row that scrolls sideways under the shared fade where they do not fit.
    assert.deepEqual(row.children.map((node) => node.id), ['files-paste', 'files-new-file', 'files-new-dir', 'files-refresh']);
    assert.ok(row.classList.contains('scroll-fade-x'));
    for (const id of ['files-new-file', 'files-new-dir', 'files-paste']) assert.equal(band.contains(page.querySelector(`#${id}`)), false, id);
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

// Owner decision 27.11.2026: Files opens on the folder's own entries, the hidden (dot) ones after them in the meta ink,
// with a quiet Hidden files switch; the names read in the body face; nothing chosen, the preview's sentence stands in
// the middle of its pane.
test('Files lists a folder\'s own entries first and its hidden ones after them; Hidden files off leaves those out and says so', () => {
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    const listEl = new Stub('div');
    const entry = (name, type = 'file') => ({ name, path: name, type, size: 1 });
    // The host's order: an older host, or the frozen read of a home, sends the dot folders first.
    const state = { entries: [entry('.cache', 'dir'), entry('Desktop', 'dir'), entry('.zshrc'), entry('notes.txt')],
        filter: '', showHidden: true, path: '.', parentPath: '.', selectedPath: '', editorIsNew: false, listing: { filter: '', cut: false } };
    const context = vm.createContext({ state, listEl, document: { createElement: (tag) => new Stub(tag) },
        escapeHtml: String, words: { sizes() {} }, entryIcon: () => '', SHELL_ICONS: { chevron: '' }, unsavedPath: () => '' });
    vm.runInContext(source.match(/^const hiddenEntry = .+$/m)[0], context);
    for (const name of ['filteredEntries', 'renderList']) vm.runInContext(source.match(new RegExp(`    function ${name}\\([\\s\\S]+?\\n    \\}`))[0], context);
    const shown = () => {
        context.renderList();
        return listEl.children.map((row) => row.dataset.path ?? (row.classList.contains('parent-link') ? '..' : row.textContent));
    };
    assert.deepEqual(shown(), ['Desktop', 'notes.txt', '.cache', '.zshrc'], 'the folder\'s own first, each group in the host\'s order');
    assert.deepEqual(listEl.children.map((row) => row.hasAttribute('data-hidden-entry')), [false, false, true, true]);
    state.filter = 'e';
    assert.deepEqual(shown(), ['Desktop', 'notes.txt', '.cache'], 'the filter keeps that order');
    Object.assign(state, { filter: '', showHidden: false });
    assert.deepEqual(shown(), ['Desktop', 'notes.txt'], 'Hidden files off leaves the hidden ones out');
    state.entries = [entry('.cache', 'dir'), entry('.zshrc')];
    assert.deepEqual(shown(), ['Only hidden files here.'], 'a folder of hidden files never reads as empty');
    state.filter = 'zsh';
    assert.deepEqual(shown(), ['Only hidden files match.']);
    state.showHidden = true;
    assert.deepEqual(shown(), ['.zshrc']);
    state.filter = 'nothing';
    assert.deepEqual(shown(), ['No matches in this folder.']);
    Object.assign(state, { filter: '', entries: [] });
    assert.deepEqual(shown(), ['Folder is empty.']);
    assert.ok(listEl.children[0].classList.contains('ui-empty'), 'the list\'s sentence is the shared empty state (owner 27.11.2026)');
    // Never listed (the first read failed, as the status says): the list concludes nothing, whatever the switch or filter.
    state.listing = null;
    for (const change of [{}, { showHidden: false }, { filter: 'zsh' }]) {
        Object.assign(state, change);
        assert.deepEqual(shown(), [], JSON.stringify(change));
    }
    Object.assign(state, { listing: { filter: '', cut: false }, showHidden: true, filter: '' });
    // Below the root the way up stays first and is never a hidden entry; what the list says stands under it.
    Object.assign(state, { path: 'docs', showHidden: false, entries: [entry('.git', 'dir')] });
    assert.deepEqual(shown(), ['..', 'Only hidden files here.']);
    assert.equal(listEl.children[0].hasAttribute('data-hidden-entry'), false);
});

test('the Hidden files switch, on, stands beside the filter as the one switch with its words; rows read in the body face', () => {
    const page = new Stub('div');
    page.innerHTML = filesPageTemplate();
    const toolbar = page.querySelector('.files-toolbar');
    // The filter is the one search capsule (ui.css .ui-search): the shared magnifier, then the field itself; beside it
    // the Hidden files switch with its words. Read from the page's DOM.
    const [capsule, switchField] = toolbar.children;
    assert.equal(toolbar.children.length, 2);
    assert.ok(capsule.classList.contains('ui-search') && switchField.classList.contains('ui-switch-field'));
    const [glyph, filter] = capsule.children;
    assert.equal(filter, page.querySelector('#files-search'));
    assert.equal(glyph.querySelector('path')?.getAttribute('d'), / d="([^"]+)"/.exec(SHELL_ICONS.search)[1], 'the shared magnifier');
    const hidden = page.querySelector('#files-hidden');
    assert.equal(hidden.getAttribute('role'), 'switch');
    assert.ok(hidden.hasAttribute('checked'), 'on by default: the hidden entries are listed, after the folder\'s own');
    assert.equal(switchField.textContent, 'Hidden files');
    assert.ok(page.querySelector('#files-preview-content').querySelector('.files-choose').classList.contains('ui-empty'),
        'nothing chosen: the centred note, the shared empty state');
    // The sheet read for what it says, spacing aside (the Files browser case measures the rows, the row and the centre).
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
    const read = (text) => text.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\s+/g, ' ').replace(/ ?([{}:;,>()]) ?/g, '$1');
    const sheet = read(css);
    const rule = (selector, from = sheet) => from.match(new RegExp(`(?:^|[{}])${selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\{([^}]*)\\}`))?.[1] ?? '';
    // `font` resets the size, so the body size follows it: their order is the meaning here.
    assert.match(rule('.files-entry'), /(?:^|;)font:inherit;(?:[^;]*;)*?font-size:var\(--type-body\)(?:;|$)/, 'a row is a button in the reading face, not the browser\'s 13.33px');
    assert.match(rule('.files-entry'), /(?:^|;)text-align:start(?:;|$)/);
    assert.match(rule('.files-entry[data-hidden-entry]'), /(?:^|;)color:var\(--text-meta\)(?:;|$)/);
    // A row too narrow for the filter's words beside the switch puts the switch on the next line: the filter is never cut.
    assert.match(rule('.files-toolbar'), /(?:^|;)flex-wrap:wrap(?:;|$)/);
    // The filter keeps room for its words in its own type and for the capsule's own chrome: one basis, declared once on
    // the page, for the list's head and the band. How it is spelled is the sheet's; the Files browser case measures the
    // example against the room an engine lays it in.
    assert.match(rule('#page-files'), /(?:^|;)--files-filter-basis:[^;]+/, 'one basis for the Files filter, on its page');
    assert.equal(sheet.match(/--files-filter-basis:/g)?.length, 1, 'declared once: no layout or pointer has a recipe of its own');
    assert.match(rule('.files-toolbar>.ui-search'), /(?:^|;)flex:1 1 var\(--files-filter-basis\)(?:;|$)/);
    assert.match(rule('.files-browser-header>.ui-search'), /(?:^|;)flex:0 1 var\(--files-filter-basis\)(?:;|$)/);
    const centre = rule('.files-preview-content:has(>.files-choose)');
    assert.match(centre, /(?:^|;)display:grid(?:;|$)/);
    assert.match(centre, /(?:^|;)place-items:center(?:;|$)/);
    // The order is the list's own, in the DOM: never a CSS order or a selector reading a path's first letter.
    assert.doesNotMatch(css, /\.files-entry[^{]*\{[^}]*\border:/);
    assert.doesNotMatch(css, /data-path\^=/);
    // One recipe for a switch with its words: ui.css draws it, for Skills' Official only and Files' Hidden files alike.
    const ui = read(readFileSync(new URL('../ui.css', import.meta.url), 'utf8'));
    assert.match(rule('.ui-switch-field', ui), /(?:^|;)display:inline-flex(?:;|$)/);
    assert.doesNotMatch(css, /skills-official-toggle/);
});

// Owner decision 27.11.2026 (#4375 item 3): in reading mode Files shows a file's text as Source does in the chat reader
// (the reader's own part: the same face, measure and spacing); editing and the empty state keep their own roles.
test('a file read only in part reads as the chat reader\'s Source; a whole text file opens in the editor', async () => {
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    const shown = [], rows = ['server.log', 'where/it/leads.log'].map((path) => ({ dataset: { path }, toggleAttribute(_name, on) { this.unsaved = on; } }));
    let reply = null;
    const context = vm.createContext({
        URLSearchParams, fileIcon: () => '', PAGE_ICONS: {}, viewRequest: 0, draftRevision: 0, previewEl: null,
        document: { createElement: (tag) => new Stub(tag), createTextNode: (text) => ({ nodeType: 3, textContent: text }) },
        state: { selectedPath: '', editorPath: '', editorSaving: false, rootPath: '/home/me' }, fetchJson: async () => reply,
        canLeaveEditor: async () => true, say, markNote, sizeLine, escapeHtmlAttr, renderEditor: (text) => ({ editor: text }),
        setPreview: (preview) => shown.push(preview), hideContextMenu() {}, renderList() {}, resetEditorState() {},
        saveBtn: {}, discardBtn: {}, downloadBtn: {}, openExternalBtn: {}, unsavedMark: '', showPane() {},
        listEl: { querySelectorAll: () => rows }, window: {}, shellBridgeApi: (win) => win.api,
    });
    // The module's own helpers as written, whatever their names (everything between its imports and its
    // first export), then the one way a file opens.
    const imports = [...source.matchAll(/^import [^;]+;\n/gm)];
    const helpersFrom = imports.at(-1).index + imports.at(-1)[0].length;
    vm.runInContext(source.slice(helpersFrom, source.indexOf('\nexport function filesPageTemplate')), context);
    for (const part of [/    const unsavedPath = [^\n]+/, /    function markUnsaved\(\) \{[\s\S]+?\n    \}/,
        /    function updateEditorActions\(\) \{[\s\S]+?\n    \}/, /    async function loadFile\(path, again = false\) \{[\s\S]+?\n    \}/]) vm.runInContext(source.match(part)[0], context);
    const open = async (data) => {
        Object.assign(context.state, { selectedPath: '', editorPath: '' });
        reply = { path: 'server.log', display_path: '/home/me/server.log', size: 9, is_text: true, ...data };
        await context.loadFile('server.log');
        return shown.at(-1);
    };
    // The host answers a link with the file it leads to: the row pressed stays the one selected, deleted and marked
    // unsaved, and Save, a button that answers there too, goes to the file whose text stands in the editor.
    await open({ path: 'where/it/leads.log', truncated: false, content: '' });
    assert.deepEqual([context.state.selectedPath, context.state.editorPath, context.saveBtn.disabled], ['server.log', 'where/it/leads.log', true]);
    context.state.editorDirty = true;
    context.updateEditorActions();
    assert.deepEqual([context.saveBtn.disabled, rows.map((row) => row.unsaved)], [false, [true, false]]);
    context.state.editorDirty = false;
    for (const text of ['line 001\n  <b>as written</b>\tand a tab\n', '', ' \n\t ']) {
        const preview = await open({ truncated: true, content: text });
        assert.equal(preview.node.tagName?.toLowerCase(), 'pre', 'the reader\'s Source, never a bare text in the preview');
        assert.equal(preview.node.className, 'document-reader-source');
        assert.equal(preview.node.textContent, text, 'the prefix as it is (markup literal, white space kept), an empty or blank one too');
        assert.equal(preview.node.dataset.i18nAuthored, '', 'the file\'s words are never interface text');
        assert.equal(preview.readOnly, true, 'the preview itself stays the keyboard region while the text overflows');
        assert.equal(factText(preview.meta), '9 bytes · preview truncated · read-only');
    }
    // The host's own reasons, in its words' place: signs it could not read, and a text cut short as well.
    const legacy = await open({ truncated: true, read_only: ['encoding'], content: '\ufffd' });
    assert.deepEqual([legacy.node.tagName?.toLowerCase(), factText(legacy.meta)], ['pre', '9 bytes · part of it is not readable as text · read-only']);
    assert.equal(factText((await open({ truncated: true, read_only: ['size', 'encoding'], content: '' })).meta),
        '9 bytes · preview truncated · part of it is not readable as text · read-only');
    const whole = await open({ truncated: false, read_only: [], content: 'notes' });
    assert.deepEqual([whole.node, whole.readOnly, factText(whole.meta)], [{ editor: 'notes' }, false, '9 bytes · editable'], 'editing keeps its own role');
    const binary = await open({ is_text: false });
    assert.equal(binary.node.className, 'ui-empty', 'a kind with no preview says so in the page\'s own sentence');
    assert.equal(binary.node.textContent, 'This kind of file has no preview here. Download it to open it.');
    context.window.api = {};
    assert.equal((await open({ is_text: false })).node.textContent, 'This kind of file has no preview here. Download it or open it externally.');
    assert.equal(factText(binary.meta), '9 bytes');
    // Every other kind says its meta the same way: facts for the fixed words, the media type as the host sent it.
    assert.equal(factText((await open({ is_text: false, is_image: true, content_url: '/image', media_type: 'image/x-{n}', size: 2048 })).meta), '2.0 KB · image/x-{n}');
    assert.equal(factText((await open({ is_text: false, is_pdf: true, content_url: '/paper', size: 12 })).meta), '12 bytes · PDF preview');
});

// A text field knows one line break, \n; a file has its own. What the person did not touch must come back byte for byte.
test('an edit keeps every line break outside it, whatever breaks the file mixes', () => {
    const shown = (text) => text.replace(/\r\n?/g, '\n');
    // A table saved by Excel: rows end in \r\n, a break inside a cell is a bare \n.
    const table = 'id;note\r\n1;"two\nlines";x\r\n2;"y";z\r\n';
    for (const [edited, saved] of [
        [shown(table), table],
        ['id;note\n1;"two\nLINES";x\n2;"y";z\n', 'id;note\r\n1;"two\nLINES";x\r\n2;"y";z\r\n'],
        ['id;note\n1;"two\nmore\nlines";x\n2;"y";z\n', 'id;note\r\n1;"two\nmore\nlines";x\r\n2;"y";z\r\n'],
        [`${shown(table)}3;"q";w\n`, `${table}3;"q";w\r\n`],
        ['', ''],
    ]) assert.equal(keepLineBreaks(table, edited), saved, JSON.stringify(edited));
    assert.equal(keepLineBreaks('', 'a\nb\n', 'x\r\ny'), 'a\r\nb\r\n', 'emptied and typed anew: the file\'s own break');
    assert.equal(keepLineBreaks('a\nb', 'a\nb\nc'), 'a\nb\nc');
    // A cell deleted with its own \n and brought back by undo: the file as it was read, nothing left to save.
    const cut = keepLineBreaks(table, shown(table).replace('two\nlines', ''), table);
    assert.equal(cut, table.replace('two\nlines', ''));
    assert.equal(keepLineBreaks(cut, shown(table), table), table);
    // The same with another edit standing, which no undo touched: the cell comes back with its own break, by undo or by a
    // paste further down; an Enter typed after it is a new row's.
    const memory = { cut: [] };
    let text = keepLineBreaks(table, shown(table).replace('id;', 'ID;'), table, memory);
    text = keepLineBreaks(text, shown(text).replace('two\nlines', ''), table, memory);
    assert.equal(keepLineBreaks(text, shown(table).replace('id;', 'ID;'), table, { ...memory, undone: true }), table.replace('id;', 'ID;'));
    assert.equal(keepLineBreaks(text, shown(text).replace('y', 'two\nlines'), table, memory), table.replace('id;', 'ID;').replace('two\nlines', '').replace('y', 'two\nlines'));
    text = keepLineBreaks(table, shown(table).replace('two\nlines', 'twolines'), table, memory);
    assert.equal(keepLineBreaks(text, shown(text).replace('twolines', 'two\nlines'), table, { ...memory, undone: true }), table);
    assert.equal(keepLineBreaks(text, `${shown(text)}\n`, table, memory), `${text}\r\n`);
    // Two row ends joined and undone one after the other; and a deletion undone after a Save, when the file read last has
    // one kind of break left.
    const joined = { cut: [] }, one = keepLineBreaks(table, shown(table).replace('note\n', 'note'), table, joined);
    const both = keepLineBreaks(one, shown(one).replace('two\n', 'two'), table, joined);
    const back = keepLineBreaks(both, shown(one), table, { ...joined, undone: true });
    assert.deepEqual([back, keepLineBreaks(back, shown(table), 'x', { ...joined, undone: true })], [one, table]);
    const past = { cut: [] }, saved = keepLineBreaks(table, shown(table).replace('two\nlines', ''), table, past);
    assert.equal(keepLineBreaks(saved, shown(table), saved, { ...past, undone: true }), table);
    // One stretch replaced anywhere (typing, a paste, a deletion): the text saved reads back as the text shown, and what
    // stands before and after the stretch is the file's own. The generator is seeded, so a failure repeats.
    let seed = 20261224;
    const roll = (n) => { seed = (seed * 48271) % 2147483647; return seed % n; };
    const breaks = ['\r\n', '\n', '\r'];
    for (let round = 0; round < 3000; round += 1) {
        const text = Array.from({ length: 1 + roll(7) }, (_, i) => `line ${i} ${roll(1e6)}${breaks[roll(3)]}`).join('');
        const units = text.match(/\r\n|[^]/g);
        const from = roll(units.length + 1), to = from + roll(units.length - from + 1);
        const [before, after] = [units.slice(0, from).join(''), units.slice(to).join('')];
        const put = ['', '#', '#one\n#two', '#\n'][roll(4)];
        const saved = keepLineBreaks(text, shown(before) + put + shown(after));
        assert.equal(shown(saved), shown(before) + put + shown(after), JSON.stringify([text, from, to, put]));
        if (put.startsWith('#')) assert.ok(saved.startsWith(before) && saved.endsWith(after), JSON.stringify([text, from, to, put, saved]));
        if (/\r(?!\n)/.test(text)) continue;  // a lone \r may come to stand against a \n, where the two would read as one
        // Several edits undone one by one: each step back is the text as it stood.
        const cut = [], stood = [text];
        for (let i = roll(5); i > 0; i -= 1) {
            const seen = shown(stood.at(-1)), at = roll(seen.length + 1);
            stood.push(keepLineBreaks(stood.at(-1), seen.slice(0, at) + ['', 'x', '\n', 'a\nb'][roll(4)] + seen.slice(at + roll(12)), text, { cut }));
        }
        for (let now = stood.pop(); stood.length; now = stood.pop()) {
            assert.equal(keepLineBreaks(now, shown(stood.at(-1)), text, { cut, undone: true }), stood.at(-1), JSON.stringify([text, now]));
        }
    }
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
    const steps = () => JSON.parse(JSON.stringify(layers.page().back.steps));  // the vm's arrays are another realm's
    assert.deepEqual(steps(), ['Files'], 'the root is "Back to Files", never "Files › ."');
    layers.back(); assert.equal(closed, 1); assert.equal(layers.size(), 0);
    state.path = 'notes/work';
    context.syncLayer(true);
    assert.equal(layers.page().back.label, 'work');
    assert.deepEqual(steps(), ['Files', { literal: 'notes/work' }], 'the product\'s word, then the path as one name');
    state.path = 'Settings › Files';
    context.syncLayer(true);
    assert.deepEqual(steps(), ['Files', { literal: 'Settings › Files' }], 'a name that holds the delimiter is still one name');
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
        placeStatus() {}, singlePane: () => true, syncLayer() {}, folderFilters: [{ hidden: false }, { hidden: false }],
    });
    vm.runInContext(source.match(/    function showPane\(view, focusTarget = null\) \{[\s\S]+?\n    \}/)[0], context);
    const filters = () => context.folderFilters.map((control) => control.hidden);
    context.showPane('file', previewEl);
    assert.equal(context.document.activeElement, back, 'an opened file: Back, where it leads');
    // No folder filter over a file shown alone (owner decision 27.11.2026: on a phone the filter and Hidden files stand
    // in the band and the header's row, outside the list's pane): the filter and the switch go with the list.
    assert.deepEqual(filters(), [true, true]);
    context.layoutEl.dataset.filesView = 'list';
    context.showPane('file', nameField);
    assert.equal(context.document.activeElement, nameField, '"+ File": its name field, where the owner types');
    context.showPane('list');
    assert.deepEqual(filters(), [false, false], 'the list again: its filter and switch with it');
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
        folderFilters: [{ hidden: true }, { hidden: true }],
    });
    vm.runInContext(source.match(/    function showPane\(view, focusTarget = null\) \{[\s\S]+?\n    \}/)[0], context);
    context.showPane('file');
    assert.equal(context.document.activeElement, row, 'focus lands on a shown control, never on the page\'s body');
    assert.deepEqual(context.folderFilters.map((control) => control.hidden), [false, false], 'a file beside its list: the filter stays');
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
    // Without a label of its own a Files dialog passes none (the shared dialog names its button), never an unasked "OK"
    // (the fallback no caller used went with the owner's decision of 27.11.2026, #4373 item 2; review N3).
    await context.showModal({ title: 'Proceed?', message: 'Check.' });
    assert.deepEqual(asked.map((options) => options.confirmLabel), ['Delete', 'Remove', undefined], 'the caller\'s label, or none');
    assert.deepEqual(asked.splice(0, 2).map((options) => options.danger), [false, true], 'the word Delete is not red and Remove is when the caller says so');
    asked.splice(0);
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

test('Save of a new file uploads it under its name, which a taken one refuses; only a file already open is written over', async () => {
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    const save = async (state) => {
        const sent = [];
        const context = vm.createContext({
            state: { editorWritable: true, editorDirty: true, editorSaving: false, ...state }, say, sizeLine, refreshFailed, FormData, File,
            document: { activeElement: null }, previewContentEl: { querySelector: () => null }, words: { path() {}, meta() {} },
            updateEditorActions() {}, showStatus() {}, loadDirectory: async () => {},
            fetchJson: async (url, { body }) => { sent.push([url, Object.fromEntries(body)]); return {}; },
            jsonPost: async (url, body) => { sent.push([url, { ...body }]); return {}; },
        });
        for (const pattern of [/    function putNew\([\s\S]+?\n    \}/, /    async function saveCurrentFile\([\s\S]+?\n    \}/])
            vm.runInContext(source.match(pattern)[0], context);
        await context.saveCurrentFile();
        assert.equal(sent.length, 1);
        return sent[0];
    };
    const [url, { path, name, file }] = await save({ editorIsNew: true, path: 'Reports', editorFilename: ' q1\\plan "a".txt ', editorValue: 'row\r\n' });
    assert.deepEqual([url, path, name, await file.text()], ['/api/files/upload', 'Reports/q1', 'plan "a".txt', 'row\r\n']);
    // A link was pressed and leads elsewhere by now: the text goes back to the file it was read from, the row stays pressed.
    const link = { editorIsNew: false, selectedPath: 'latest.csv', editorPath: 'january.csv', editorFilename: 'january.csv', editorValue: 'x' };
    assert.deepEqual(await save(link), ['/api/files/write', { path: 'january.csv', content: 'x' }]);
});

test('files dropped together: a taken name leaves the others their turn, and what did not land is named with its reason', async () => {
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    const drop = async (...names) => {
        const said = [], done = [], tried = [];
        const context = vm.createContext({
            say, requestFailed, viewRequest: 0, draftRevision: 0, state: { path: 'Reports' }, canLeaveEditor: async () => true,
            showStatus: (what, tone = 'muted', params = {}) => said.push([factText(typeof what === 'string' ? say(what, params) : what), tone]),
            finishFileOperation: async (_view, { message, path }) => done.push([factText(message), path]),
            putNew: async (folder, file) => {
                tried.push(file.name);
                if (file.name.startsWith('taken')) throw Object.assign(new Error('raw'), { status: 409, body: { code: 'path_already_exists', name: file.name } });
                return { path: `${folder}/${file.name}` };
            },
        });
        vm.runInContext(source.match(/    async function uploadFiles\([\s\S]+?\n    \}/)[0], context);
        const thrown = await context.uploadFiles(names.map((name) => ({ name }))).then(() => null, (error) => error);
        return { said: said.at(-1), done, tried, thrown };
    };
    assert.deepEqual(await drop('a', 'taken 1', 'b', 'taken 2'), {
        tried: ['a', 'taken 1', 'b', 'taken 2'], done: [['Uploaded 2 of 4.', 'Reports/b']], thrown: null,
        said: ['Not uploaded: taken 1, taken 2. File already exists: taken 1', 'error'],
    });
    assert.deepEqual((await drop('a', 'b')).done, [['Upload complete: a, b in Reports.', 'Reports/b']]);
    const none = await drop('taken 1', 'taken 2');
    assert.deepEqual([none.done, none.said[0]], [[], 'Not uploaded: taken 1, taken 2. File already exists: taken 1']);
    const alone = await drop('taken 1');
    assert.deepEqual([alone.thrown?.status, alone.done], [409, []], 'one file alone fails as it always did');
});

test('Delete names the row pressed, letter for letter, and the kind its question named', async () => {
    const source = readFileSync(new URL('../modules/files.js', import.meta.url), 'utf8');
    const sent = [];
    const context = vm.createContext({
        openConfirmDialog: async () => true, finishFileOperation: async () => {}, say, viewRequest: 0, draftRevision: 0,
        jsonPost: async (url, body) => { sent.push([url, { ...body }]); return {}; },
        state: { editorDirty: false, path: '.', selectedPath: 'note ', entries: [{ path: 'note ', name: 'note ', type: 'file' }] },
    });
    for (const name of ['showModal', 'canLeaveEditor', 'deleteSelectedEntry'])
        vm.runInContext(source.match(new RegExp(`    async function ${name}\\([\\s\\S]+?\\n    \\}`))[0], context);
    await context.deleteSelectedEntry();
    assert.deepEqual(sent.splice(0), [['/api/files/delete', { path: 'note ', type: 'file' }]]);
    // A link to a folder: the question speaks of the link alone, and so does the request.
    const asked = [], read = [];
    Object.assign(context.state, { selectedPath: 'link', entries: [{ path: 'link', name: 'link', type: 'dir', is_symlink: true }] });
    Object.assign(context, { showModal: async (question) => { asked.push(question.title, question.message); return { confirmed: true }; },
        loadDirectory: async (folder) => { read.push(folder); } });
    await context.deleteSelectedEntry();
    assert.deepEqual([sent.splice(0), asked], [[['/api/files/delete', { path: 'link', type: 'symlink' }]], ['Delete file?', 'Delete "{name}"? This cannot be undone.']]);
    // Refused: the folder is read again, unless the person is in another one by now, and the reason is said.
    context.jsonPost = async () => { throw new Error('no longer what the list showed'); };
    await assert.rejects(context.deleteSelectedEntry(), /no longer/);
    context.showModal = async () => { context.state.path = 'elsewhere'; return { confirmed: true }; };
    context.jsonPost = async () => { context.state.path = 'moved on'; throw new Error('gone'); };
    await assert.rejects(context.deleteSelectedEntry(), /gone/);
    assert.deepEqual(read, ['.']);
});
