import test from 'node:test';
import assert from 'node:assert/strict';
import { domDouble } from './dom_double.js';

// The whole Files page over a small disk: what its parts do to one another, which a part tested alone, with its
// neighbours stubbed out, does not show.
const { doc } = domDouble({ parseHtml: true });
const disk = { 'clients.csv': 'name;phone\nAnna;1\nBoris;2\n', 'january.csv': 'January' };
const links = { 'latest.csv': 'january.csv' }, folders = [];
let reading = null, writing = null, working = null, listing = null, why = [], most = Infinity, gone = '', during = '';
const opened = [], storage = { getItem: () => null, setItem() {}, removeItem() {} };
const win = Object.assign(doc.defaultView, {
    document: doc, window: doc.defaultView, localStorage: storage, sessionStorage: storage,
    location: { href: 'http://127.0.0.1:8765/', hash: '', origin: 'http://127.0.0.1:8765' }, navigator: {},
    requestAnimationFrame: (run) => setTimeout(run, 0), cancelAnimationFrame: clearTimeout, setTimeout, clearTimeout,
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }), getComputedStyle: () => ({ getPropertyValue: () => '' }),
    pywebview: { api: { show_file() {}, download_file_to_downloads() {}, open_listed_file: async (path) => { opened.push(path); return { ok: true }; } } },
    fetch: async (address, { body } = {}) => {
        const url = new URL(address, 'http://127.0.0.1:8765'), what = url.pathname.split('/').pop();
        if (what === 'state' && atWork.includes(null)) return Response.json({ error: 'busy' }, { status: 503 });
        if (what === 'state') return Response.json({ supervisor_ready: true, works_complete: true, works: atWork.map((id) => (
            { work_id: id, episode: { task_id: id, live: true }, activity: 'working', transition: 'none', members: { states: {} } })) });
        if (what === 'upload') {
            const { name, file } = Object.fromEntries(body);
            if (name in disk) return Response.json({ error: 'taken', code: 'path_already_exists', name }, { status: 409 });
            if (name.startsWith('big')) return Response.json({ error: 'The file is larger than 100 MB.' }, { status: 413 });
            disk[name] = await file.text();
            return Response.json({ path: name, name });
        }
        const sent = body ? JSON.parse(body) : {}, asked = sent.path ?? url.searchParams.get('path') ?? '.', path = links[asked] ?? asked;
        if (what === 'read') await reading?.();
        if (what === gone) return Response.json({ error: 'The disk is gone' }, { status: 500 });
        if (what === 'write') {
            const other = 'expected' in sent && ![sent.expected, sent.content].includes(disk[path]);
            if (!other) disk[path] = sent.content;
            await writing?.();
            if (other) return Response.json({ error: 'File was changed', code: 'file_changed', name: path }, { status: 409 });
        }
        if (what === 'delete' || what === 'transfer') {  // a big folder takes minutes: what the page says meanwhile
            const from = sent.path ?? sent.source_path, to = `copy of ${from}`;
            during = `${status()} ${pastes()}`;
            await working?.();
            if (what === 'delete') delete disk[from]; else disk[to] = disk[from];
            return Response.json({ ok: true, path: to, display_path: `/me/${to}`, type: 'file' });
        }
        if (what === 'list' && !folders.includes(path)) await listing?.();
        if (what === 'list' && folders.includes(path)) return Response.json({ root_path: '/me', path, parent_path: '.', breadcrumb: [], entries: [] });
        const cut = disk[path]?.length > most ? ['size'] : why;
        return Response.json(what === 'list'
            ? { root_path: '/me', path: '.', parent_path: '.', breadcrumb: [], entries: [...folders, ...Object.keys(disk), ...Object.keys(links)].map((name) => ({ name, path: name, type: folders.includes(name) ? 'dir' : 'file', size: 9, is_symlink: name in links })) }
            : { path, name: path, display_path: `/me/${path}`, size: disk[path].length, is_text: true, truncated: cut.includes('size'), read_only: cut, content: disk[path].slice(0, most) });
    },
});
Object.assign(globalThis, { document: doc, window: win, fetch: win.fetch, localStorage: storage, sessionStorage: storage, matchMedia: win.matchMedia,
    getComputedStyle: win.getComputedStyle, requestAnimationFrame: win.requestAnimationFrame });
const kind = Object.getPrototypeOf(doc.body);
kind.setSelectionRange = function setSelectionRange(selectionStart, selectionEnd) { Object.assign(this, { selectionStart, selectionEnd }); };
doc.createComment = () => doc.createElement('comment');
doc.body.append(Object.assign(doc.createElement('div'), { id: 'content' }));

const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((next) => setTimeout(next, 1)); };
const { initFiles } = await import('../modules/files.js');
const { createLayerStack } = await import('../modules/layers.js');
const { createStateSnapshotSequencer, readStateSnapshot } = await import('../modules/state_snapshots.js');
const snapshots = createStateSnapshotSequencer(() => {});
let atWork = [];
/** The page's own read of the state lands and names these works (null: it fails); nothing of Files is pressed, focused or shown for it. */
const works = async (...ids) => { atWork = ids; await readStateSnapshot(snapshots, snapshots.begin()); await settle(); };
let watching = () => {};  // what the page's own observer of its box does; a box observed anew says itself once
globalThis.ResizeObserver = class { constructor(run) { this.run = run; } observe(box) { if (box.matches('.files-layout')) queueMicrotask(watching = this.run); } disconnect() {} };
const layers = createLayerStack({ win: null, doc: null });
initFiles({ state: { activePage: 'files' }, stateSnapshots: snapshots, layers });
await settle();
const page = doc.getElementById('page-files');
page.classList.add('active');
const at = (selector) => page.querySelector(selector), status = () => at('#files-preview-status').textContent;
const row = (name) => page.querySelectorAll('.files-entry').find((entry) => entry.dataset.path === name);
/** How many of the two ways to paste are open: the button, and the menu over the folder's empty space. */
const pastes = () => {
    at('#files-list').emit('contextmenu', { clientX: 1, clientY: 1 });
    return [!at('#files-paste').disabled, !doc.querySelectorAll('.files-context-item').find((item) => item.dataset.action === 'paste').hidden].filter(Boolean).length;
};
const press = async (node) => { node.click(); await settle(); };
const type = (from, to, inputType = 'insertText') => {
    at('.files-editor').value = at('.files-editor').value.replace(from, to);
    at('.files-editor').emit('input', { inputType });
};
const back = async () => { win.emit('focus', {}); await settle(); };
/** Presses Save and answers what it asks; false: it asked nothing. */
const save = async (answer = 'ok') => {
    await press(at('#files-save'));
    const button = doc.body.querySelector(`[data-confirm-${answer}]`), asked = doc.body.querySelector('[data-confirm-body]')?.textContent ?? false;
    if (asked) assert.equal(doc.activeElement, doc.body.querySelector('[data-confirm-cancel]'), 'whoever types on after Cmd+S presses Cancel with the next space');
    if (button) await press(button);
    return asked;
};

test('a text opened through a link is saved with the button, into the file it was read from', async () => {
    await press(row('latest.csv'));
    type('January', 'January, corrected');
    assert.deepEqual([at('#files-save').disabled, row('latest.csv').hasAttribute('data-unsaved'), row('january.csv').hasAttribute('data-unsaved')], [false, true, false]);
    links['latest.csv'] = 'clients.csv';  // the link leads elsewhere by now
    await save();
    assert.deepEqual([status(), disk['january.csv'], disk['clients.csv'].slice(0, 4)], ['Saved.', 'January, corrected', 'name']);
});

test('Undo and Redo give every cell its own line breaks back, past a Save too', async () => {
    disk['cells.csv'] = '1;x\ny\r\n2;x\r\ny\r\n3;z\r\n';  // two cells that look alike, broken differently
    await press(at('#files-refresh'));
    await press(row('cells.csv'));
    const all = disk['cells.csv'].replaceAll('\r', '').replace('z', 'zz'), second = all.replace('x\ny', ''), none = second.replace('x\ny', '');  // as a text field shows it
    const step = (text, how) => type(at('.files-editor').value, text, how);
    step(all, 'insertText');
    step(second, 'deleteContentBackward');
    step(none, 'deleteContentBackward');
    step(second, 'historyUndo');
    step(none, 'historyRedo');
    step(second, 'historyUndo');
    await save();
    assert.equal(disk['cells.csv'], '1;\r\n2;x\r\ny\r\n3;zz\r\n');
    step(all, 'historyUndo');
    await save();
    assert.equal(disk['cells.csv'], '1;x\ny\r\n2;x\r\ny\r\n3;zz\r\n');
    delete disk['cells.csv'];
});

test('Open externally hands over the file itself, so back in front the page shows what the other program saved', async () => {
    await press(row('clients.csv'));
    await press(at('#files-open-external'));
    assert.deepEqual([opened, status()], [['clients.csv'], 'Opened clients.csv externally.']);
    await back();
    assert.equal(at('.files-editor').value, 'name;phone\nAnna;1\nBoris;2\n', 'nothing changed: nothing is read into the page');
    disk['clients.csv'] = disk['clients.csv'].replace('Boris;2', 'Boris;777');
    await back();
    type('Anna;1', 'Anna;111');
    let meanwhile = '';
    writing = async () => { await back(); meanwhile = status(); };  // the window comes in front while the page's own Save runs
    assert.equal(await save(), false, 'nobody else saved the file: nothing is asked');
    await settle();
    writing = null;
    assert.deepEqual([meanwhile, status()], ['Saving…', 'Saved.'], 'its own words are no other program\'s change');
    assert.equal(disk['clients.csv'], 'name;phone\nAnna;111\nBoris;777\n', 'both corrections');
});

const CHANGED = 'clients.csv was changed elsewhere; your draft does not have those changes.';
const ASKED = 'clients.csv was changed after it was read here. Your text will take the place of those changes.';
const EXCEL = 'saved in Excel', DRAFT = 'name;phone\nAnna;5\nBoris;777\n';

test('a draft over a file saved elsewhere stays, and Save asks before it replaces that file', async () => {
    type('Anna;111', 'Anna;5');
    disk['clients.csv'] = EXCEL;
    await back();
    assert.deepEqual([status(), at('.files-editor').value, disk['clients.csv']], [CHANGED, DRAFT, EXCEL]);
    await press(at('#files-refresh'));
    assert.deepEqual([status(), at('.files-editor').value], [CHANGED, DRAFT], 'Refresh looks at the open file too');
    type('Anna;5', 'Anna;55');
    type('Anna;55', 'Anna;5');
    assert.deepEqual([status(), await save('cancel')], ['', ASKED], 'whatever was said and wiped before it');
    assert.deepEqual([status(), at('.files-editor').value, disk['clients.csv'], at('#files-save').disabled],
        ['Not saved: clients.csv was changed elsewhere.', DRAFT, EXCEL, false]);
    let more = null;
    writing = () => { more ??= type('Anna;5', 'Anna;6') ?? true; };  // typed on while the answer is on its way
    assert.deepEqual([await save(), status(), disk['clients.csv']], [ASKED, 'Saved. Newer edits are still unsaved.', DRAFT], 'the text of the press, by the person\'s own choice');
    writing = null;
    gone = 'write';
    assert.deepEqual([await save(), status(), disk['clients.csv'], at('.files-editor').value],
        [false, 'Request failed: The disk is gone', DRAFT, DRAFT.replace('Anna;5', 'Anna;6')], 'a Save that failed asks nothing and replaced nothing');
    gone = '';
    // Put back by the other program as it was read here, there is nothing to replace.
    disk['clients.csv'] = EXCEL;
    await back();
    disk['clients.csv'] = DRAFT;
    assert.deepEqual([await save(), status()], [false, 'Saved.']);
});

test('what the person does while the page reads the file again comes first', async () => {
    // A file is read once; behind a link, where the link leads by now is read as well.
    links['latest.csv'] = 'clients.csv';
    const looks = [['clients.csv', 1], ['latest.csv', 1], ['latest.csv', 2]];
    // A letter typed during any of these reads is a draft: it stays, and Save asks.
    for (const [name, during] of looks) {
        await press(row(name));
        const before = at('.files-editor').value;
        let reads = 0;
        reading = () => { if (++reads === during) type('Anna', 'Anne'); };
        disk['clients.csv'] = EXCEL;
        await back();
        reading = null;
        assert.deepEqual([status(), at('.files-editor').value], [CHANGED, before.replace('Anna', 'Anne')], `${name}, read ${during}`);
        type('Anne', 'Anna;');
        assert.equal(await save('cancel'), ASKED, `${name}, read ${during}`);
        type('Anna;', 'Anna');  // as it was read: no draft
        disk['clients.csv'] = before;
        await back();
    }
    // Another file pressed meanwhile opens, and the words about the first one never stand over it.
    const far = async () => { await back(); await settle(); await settle(); };  // what is pressed in between has reads of its own
    for (const [name, during] of looks) {
        await press(row(name));
        disk['clients.csv'] = `${EXCEL} ${name} ${during}`;
        let reads = 0;
        reading = async () => {
            if (++reads !== during) return;
            reading = null;
            await press(row('january.csv'));
            type('January', 'My January');
        };
        await far();
        assert.deepEqual([at('.files-editor').value, status()], ['My January, corrected', ''], `${name}, read ${during}`);
        type('My January', 'January');
    }
    await press(row('clients.csv'));
    disk['clients.csv'] = EXCEL;
    reading = () => { reading = settle; row('january.csv').click(); };  // still being read when the first answer comes
    await far();
    reading = null;
    assert.equal(at('.files-editor').value, 'January, corrected');
    await press(row('clients.csv'));
    disk['clients.csv'] = `${EXCEL} again`;
    reading = () => { reading = null; at('#files-refresh').click(); };
    await far();
    assert.equal(at('.files-editor').value, `${EXCEL} again`, 'Refresh pressed meanwhile brings the open file along');
    disk['clients.csv'] = EXCEL;
    at('#files-refresh').click();
    reading = () => { reading = null; return settle(); };
    await press(row('january.csv'));  // before the list came, and read slowly: the file pressed last is the one that opens
    await settle();
    assert.equal(at('.files-editor').value, 'January, corrected');
    await press(row('clients.csv'));
    disk['clients.csv'] = EXCEL;
    await press(row('january.csv'));
    // Saved here meanwhile: the page's own words are no change of another program's.
    reading = async () => {
        reading = null;
        type('January', 'February');
        assert.equal(await save(), false);
        type('February', 'March');
    };
    await far();
    assert.deepEqual([at('.files-editor').value, disk['january.csv'], status()], ['March, corrected', 'February, corrected', '']);
    type('March', 'February');
});

test('a text that grew here past what the page is shown is still the page\'s own; Save compares all of it', async () => {
    await press(row('january.csv'));
    most = 30;
    type('February', 'February with many more rows');
    assert.deepEqual([await save(), status()], [false, 'Saved.']);
    await back();
    type('many', 'several');
    assert.deepEqual([status(), await save(), status()], ['', false, 'Saved.']);
    const mine = disk['january.csv'];
    disk['january.csv'] = mine.replace('corrected', 'corrupted');  // as long as before, past the beginning the page is shown
    await back();
    type('several', 'ten');
    assert.match(await save('cancel'), /^january\.csv was changed after it was read here\./);
    await press(at('#files-refresh'));
    assert.equal(status(), '', 'only the host sees it');
    disk['january.csv'] += '!';
    await press(at('#files-refresh'));
    assert.equal(status(), 'january.csv was changed elsewhere; your draft does not have those changes.');
    await save();
    most = Infinity;
});

test('a text only shown is read again when it changed, never at every return', async () => {
    await press(row('clients.csv'));
    // The same beginning of a file grown past what the page reads: no longer one to edit here.
    for (const reason of ['size', 'encoding']) {
        why = [reason];
        await back();
        assert.deepEqual([at('.files-editor'), at('#files-save').hidden], [null, true]);
        let reads = 0;
        reading = () => { reads += 1; };
        await back();
        reading = null;
        assert.equal(reads, 1, 'looked at, not shown anew: the place read to stays');
        why = [];
        await back();
        assert.equal(at('.files-editor').value, EXCEL);
    }
});

/** The disk and its hooks go back to what they were, however the test ends. */
const putBack = (t) => {
    const before = { ...disk };
    t.after(async () => {
        reading = null;
        page.hidden = false;
        Object.keys(disk).forEach((name) => delete disk[name]);
        Object.assign(disk, before);
        await works();
        await works();
        await back();
    });
};

test('while something works, and once more after it, the open file’s new text comes by itself: its reader where they were, a draft kept', async (t) => {
    putBack(t);
    await press(row('clients.csv'));
    let reads = 0;
    reading = () => { reads += 1; };
    await works();
    assert.equal(reads, 0, 'nothing works: nothing is read');
    await works('report');
    Object.assign(at('.files-editor'), { scrollTop: 240 }).setSelectionRange(9, 14);
    at('.files-editor').focus();
    /** Where the reader is: the scroll, the words selected, whether the text still has the keyboard. */
    const place = () => { const { value, scrollTop, selectionStart, selectionEnd } = at('.files-editor');
        return [scrollTop, value.slice(selectionStart, selectionEnd), doc.activeElement === at('.files-editor')]; };
    assert.deepEqual([reads, ...place()], [1, 240, 'Excel', true]);
    disk['clients.csv'] = `${EXCEL}, then by a work`;
    const list = page.querySelectorAll('.files-entry');
    await works('report');
    assert.deepEqual([reads, at('.files-editor').value, ...place()], [2, `${EXCEL}, then by a work`, 240, 'Excel', true]);
    assert.ok(list.every((entry, i) => entry === page.querySelectorAll('.files-entry')[i]), 'the list, and a focus in it, stay as they are');
    disk['clients.csv'] = `A new first line\n${disk['clients.csv']}`;
    await works(null);
    assert.equal(reads, 2, 'a state that could not be read asks nothing');
    await works();
    assert.deepEqual([reads, ...place()], [3, 240, 'Excel', true], 'the caret stays beside its words, not at its number');
    await works();
    assert.equal(reads, 3, 'and no more');
    type('new', 'newer');
    disk['clients.csv'] = EXCEL;
    await works('report');
    assert.deepEqual([at('.files-editor').value.split('\n')[0], status()], ['A newer first line', CHANGED]);
    type('newer', 'new');
    page.hidden = true;
    reads = 0;
    await works('report');
    assert.equal(reads, 0, 'another page is shown');
});

test('looks at the open file never overtake one another: what is asked during one is one more look after it', async (t) => {
    putBack(t);
    await press(row('clients.csv'));
    const held = [];
    reading = () => new Promise((go) => { held.push(go); });
    const land = async (text) => { disk['clients.csv'] = text; held.shift()(); await settle(); };
    await back();
    await works('report');
    await works();
    assert.equal(held.length, 1);
    await land('second');
    assert.deepEqual([at('.files-editor').value, held.length], ['second', 1]);
    await land('third');
    assert.deepEqual([at('.files-editor').value, held.length], ['third', 0]);
});

test('a look behind a link takes no turn from a file just chosen', async (t) => {
    putBack(t);
    links['latest.csv'] = 'january.csv';
    await press(row('latest.csv'));
    const held = [];
    reading = () => new Promise((go) => { held.push(go); });
    row('clients.csv').click();
    await settle();
    disk['january.csv'] = 'January, by a work';
    await works('report');
    const [chosen] = held.splice(0, 1);
    while (held.length) { held.shift()(); await settle(); }
    chosen();
    await settle();
    assert.equal(at('.files-editor').value, disk['clients.csv']);
});

test('of files dropped together the others land, and one line says how many, which did not and why', async () => {
    const drop = async (...names) => {
        await press(row('january.csv'));
        const files = names.map((name) => new File(['new'], name));
        page.emit('drop', { preventDefault() {}, stopPropagation() {}, dataTransfer: { files, types: ['Files'] } });
        await settle();
        return [status(), at('#files-preview-status').dataset.tone, at('#files-preview-meta').textContent];
    };
    assert.deepEqual(await drop('a.txt', 'clients.csv', 'b.txt', 'january.csv'),
        ['Uploaded 2 of 4. File already exists: clients.csv, january.csv', 'danger', ''], 'all of it over the list: a narrow page shows no other line');
    assert.ok(row('b.txt').classList.contains('selected'), 'the last one that landed is the one chosen');
    assert.deepEqual([disk['a.txt'], disk['b.txt'], disk['clients.csv'], Boolean(row('b.txt'))], ['new', 'new', 'saved in Excel', true]);
    assert.equal((await drop('c.txt', 'd.txt'))[0], 'Upload complete: c.txt, d.txt in ..');
    assert.equal((await drop('a.txt', 'b.txt'))[0], 'File already exists: a.txt, b.txt');
    assert.equal((await drop('a.txt'))[0], 'File already exists: a.txt', 'one alone fails as it always did');
    assert.equal((await drop('a.txt', 'big one.txt', 'f.txt', 'b.txt', 'big two.txt'))[0],
        'Uploaded 1 of 5. Not uploaded: big one.txt, big two.txt. Request failed: The file is larger than 100 MB. File already exists: a.txt, b.txt', 'every reason beside its own names');
    gone = 'list';  // landed, but the folder cannot be read again: what did not land is still said
    assert.match((await drop('e.txt', 'a.txt'))[0], /^Uploaded 1 of 2\. File already exists: a\.txt.*The disk is gone/);
    gone = '';
});

test('a delete, a copy and a move say that they are under way, and then what they did', async () => {
    disk['big.txt'] = 'big';
    await press(at('#files-refresh'));
    const choose = async (action) => {
        row('big.txt').emit('contextmenu', { clientX: 1, clientY: 1 });
        await press(doc.querySelectorAll('.files-context-item').find((item) => item.dataset.action === action));
    };
    for (const [action, meanwhile, done] of [['copy', 'Copying big.txt… 0', 'Copied /me/copy of big.txt.'], ['move', 'Moving big.txt… 0', 'Moved /me/copy of big.txt.']]) {
        await choose(action);
        await press(at('#files-paste'));
        assert.deepEqual([during, status()], [meanwhile, done], 'a second press would meet the name that the first one is taking');
    }
    gone = 'transfer';  // refused: what was copied can be pasted again
    await choose('copy');
    await press(at('#files-paste'));
    assert.deepEqual([status(), pastes()], ['Request failed: The disk is gone', 2]);
    gone = '';
    await choose('delete');
    await press(doc.body.querySelector('[data-confirm-ok]'));
    assert.deepEqual([during, status(), 'big.txt' in disk], ['Deleting big.txt… 2', 'File deleted: big.txt.', false]);
});

test('the list learns what a long copy brought, and what the person opened meanwhile stays open', async () => {
    disk['big.txt'] = 'big';
    folders.push('photos');
    let answer = null;
    const later = () => new Promise((next) => { answer = next; });
    /** What the list and the editor show once big.txt is copied, `meanwhile` done while the copy was under way. */
    const copy = async (meanwhile) => {
        delete disk['copy of big.txt'];
        await press(at('#files-refresh'));
        row('big.txt').emit('contextmenu', { clientX: 1, clientY: 1 });
        await press(doc.querySelectorAll('.files-context-item').find((item) => item.dataset.action === 'copy'));
        working = meanwhile;
        await press(at('#files-paste'));
        await settle();
        working = null;
        return shown();
    };
    const shown = () => [Boolean(row('copy of big.txt')), at('.files-editor')?.value ?? null];
    assert.deepEqual(await copy(() => press(row('january.csv'))), [true, disk['january.csv']], 'a file opened');
    reading = later;
    assert.equal((await copy(() => press(row('clients.csv'))))[0], true, 'a file still on its way');
    answer(reading = null);
    await settle();
    assert.deepEqual(shown(), [true, disk['clients.csv']], 'and it opens');
    const listed = async () => { await press(row('january.csv')); listing = later; };
    await copy(listed);
    await press(row('clients.csv'));
    answer(listing = null);
    await settle();
    assert.deepEqual(shown(), [true, disk['clients.csv']], 'a file opened while the list was on its way');
    await copy(listed);
    await press(row('photos'));
    answer(listing = null);
    await settle();
    assert.deepEqual(page.querySelectorAll('.files-entry').length, 1, 'another folder, opened before the list came: it holds the way back alone');
    await press(page.querySelector('.files-entry'));
    folders.length = 0;
    delete disk['copy of big.txt'];
});

test('on a phone a file that comes while the window folds away waits for the next opening: no Back, no focus, no read', async (t) => {
    putBack(t);
    const shell = (name) => { win.emit('ouro:page-shown', { detail: { page: name } }); };
    const view = () => at('.files-layout').dataset.filesView, panes = [at('.files-sidebar'), at('.files-preview')];
    panes.forEach((pane, i) => { pane.getClientRects = () => ((view() === 'file') === (i === 1) ? [pane.rect] : []); });
    t.after(() => { panes.forEach((pane) => { delete pane.getClientRects; }); page.removeAttribute('data-leaving'); shell('files'); });
    watching();
    const field = doc.body.appendChild(doc.createElement('textarea'));
    let answer, reads = 0;
    reading = () => { reads += 1; return new Promise((go) => { answer = go; }); };
    row('january.csv').click();
    await settle();
    page.setAttribute('data-leaving', '');  // place_window.js: the window folds away, its page still drawn
    shell('chat');
    field.focus();
    answer();
    await settle();
    assert.deepEqual([layers.ids(), doc.activeElement === field], [[], true], 'Back in the chat meets no unseen file');
    await works('report');
    assert.equal(reads, 1, 'the open file is not read again for a page that is left');
    page.removeAttribute('data-leaving');
    reading = null;
    shell('files');
    await settle();
    assert.deepEqual([view(), at('.files-editor').value, layers.ids()], ['file', disk['january.csv'], ['files-file']], 'and the file asked for stands there');
    field.remove();
});

test('a browser has no program to open a file in: Download stands alone', async () => {
    delete win.pywebview;
    await press(row('clients.csv'));
    assert.deepEqual([at('#files-open-external').hidden, at('#files-download').hidden], [true, false]);
});
