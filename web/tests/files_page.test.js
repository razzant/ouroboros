import test from 'node:test';
import assert from 'node:assert/strict';
import { domDouble } from './dom_double.js';

// The whole Files page over a small disk: what its parts do to one another, which a part tested alone, with its
// neighbours stubbed out, does not show.
const { doc } = domDouble({ parseHtml: true });
const disk = { 'clients.csv': 'name;phone\nAnna;1\nBoris;2\n', 'january.csv': 'January' };
const links = { 'latest.csv': 'january.csv' };
let reading = null, writing = null, cut = false;
const opened = [], storage = { getItem: () => null, setItem() {}, removeItem() {} };
const win = Object.assign(doc.defaultView, {
    document: doc, window: doc.defaultView, localStorage: storage, sessionStorage: storage,
    location: { href: 'http://127.0.0.1:8765/', hash: '', origin: 'http://127.0.0.1:8765' }, navigator: {},
    requestAnimationFrame: (run) => setTimeout(run, 0), cancelAnimationFrame: clearTimeout, setTimeout, clearTimeout,
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }), getComputedStyle: () => ({ getPropertyValue: () => '' }),
    pywebview: { api: { show_file() {}, download_file_to_downloads() {}, open_listed_file: async (path) => { opened.push(path); return { ok: true }; } } },
    fetch: async (address, { body } = {}) => {
        const url = new URL(address, 'http://127.0.0.1:8765'), what = url.pathname.split('/').pop();
        if (what === 'upload') {
            const { name, file } = Object.fromEntries(body);
            if (name in disk) return Response.json({ error: 'taken', code: 'path_already_exists', name }, { status: 409 });
            disk[name] = await file.text();
            return Response.json({ path: name, name });
        }
        const sent = body ? JSON.parse(body) : {}, asked = sent.path ?? url.searchParams.get('path') ?? '.', path = links[asked] ?? asked;
        if (what === 'write') disk[path] = sent.content;
        if (what === 'write') await writing?.();
        if (what === 'read') reading?.();
        return Response.json(what === 'list'
            ? { root_path: '/me', path: '.', parent_path: '.', breadcrumb: [], entries: [...Object.keys(disk), ...Object.keys(links)].map((name) => ({ name, path: name, type: 'file', size: 9, is_symlink: name in links })) }
            : { path, name: path, display_path: `/me/${path}`, size: disk[path].length, is_text: true, truncated: cut, read_only: cut ? ['size'] : [], content: disk[path] });
    },
});
Object.assign(globalThis, { document: doc, window: win, fetch: win.fetch, localStorage: storage, sessionStorage: storage, matchMedia: win.matchMedia,
    getComputedStyle: win.getComputedStyle, requestAnimationFrame: win.requestAnimationFrame });
const kind = Object.getPrototypeOf(doc.body), plain = kind.matches;  // the double's grammar has no #id
kind.matches = function matches(selector, scope) { return plain.call(this, selector.replace(/#([\w-]+)/g, '[id="$1"]'), scope); };
doc.createComment = () => doc.createElement('comment');
doc.body.append(Object.assign(doc.createElement('div'), { id: 'content' }));

const settle = async () => { for (let i = 0; i < 12; i += 1) await new Promise((next) => setTimeout(next, 1)); };
const { initFiles } = await import('../modules/files.js');
initFiles({ state: { activePage: 'files' } });
await settle();
const page = doc.getElementById('page-files');
page.classList.add('active');
const at = (selector) => page.querySelector(selector), status = () => at('#files-preview-status').textContent;
const row = (name) => page.querySelectorAll('.files-entry').find((entry) => entry.dataset.path === name);
const press = async (node) => { node.click(); await settle(); };
const type = (from, to) => {
    at('.files-editor').value = at('.files-editor').value.replace(from, to);
    at('.files-editor').emit('input', { inputType: 'insertText' });
};
const back = async () => { win.emit('focus', {}); await settle(); };

test('a text opened through a link is saved with the button, into the file it was read from', async () => {
    await press(row('latest.csv'));
    type('January', 'January, corrected');
    assert.deepEqual([at('#files-save').disabled, row('latest.csv').hasAttribute('data-unsaved'), row('january.csv').hasAttribute('data-unsaved')], [false, true, false]);
    links['latest.csv'] = 'clients.csv';  // the link leads elsewhere by now
    await press(at('#files-save'));
    assert.deepEqual([status(), disk['january.csv'], disk['clients.csv'].slice(0, 4)], ['Saved.', 'January, corrected', 'name']);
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
    await press(at('#files-save'));
    await settle();
    writing = null;
    assert.deepEqual([meanwhile, status()], ['Saving…', 'Saved.'], 'its own words are no other program\'s change');
    assert.equal(disk['clients.csv'], 'name;phone\nAnna;111\nBoris;777\n', 'both corrections');
    // Typed here already: the draft stays, and the page says what Save would do.
    type('Anna;111', 'Anna;5');
    disk['clients.csv'] = 'saved in Excel';
    await back();
    assert.deepEqual([status(), at('.files-editor').value], ['This file changed after this draft began; Save replaces those changes.', 'name;phone\nAnna;5\nBoris;777\n']);
    assert.equal(disk['clients.csv'], 'saved in Excel');
    // Taken back, there is nothing to keep: the page reads the file. A letter typed during either of its two reads is a
    // draft again, and the letters after it do not wipe the warning: it stands until the page saves or reads the file.
    for (const during of [1, 2]) {
        type('Anna;5', 'Anna;111');
        let reads = 0;
        reading = () => { if (++reads === during) type('Anna;111', 'Anna;7'); };
        await back();
        reading = null;
        type('Anna;7', 'Anna;5');
        assert.deepEqual([status(), at('.files-editor').value], ['This file changed after this draft began; Save replaces those changes.', 'name;phone\nAnna;5\nBoris;777\n'], `read ${during}`);
    }
    type('Anna;5', 'Anna;111');
    await back();
    assert.equal(at('.files-editor').value, 'saved in Excel');
    // The same beginning of a file grown past what the page reads: no longer one to edit here.
    cut = true;
    await back();
    assert.deepEqual([at('.files-editor'), at('#files-save').hidden], [null, true]);
    cut = false;
});

test('of files dropped together the others land, and one line says how many, which did not and why', async () => {
    const drop = async (...names) => {
        await press(row('january.csv'));
        const files = names.map((name) => new File(['new'], name));
        page.emit('drop', { preventDefault() {}, stopPropagation() {}, dataTransfer: { files, types: ['Files'] } });
        await settle();
        return [status(), at('#files-preview-meta').textContent];
    };
    assert.deepEqual(await drop('a.txt', 'clients.csv', 'b.txt', 'january.csv'),
        ['Uploaded 2 of 4. Not uploaded: clients.csv, january.csv. File already exists: clients.csv', ''], 'all of it over the list: a narrow page shows no other line');
    assert.deepEqual([disk['a.txt'], disk['b.txt'], disk['clients.csv'], Boolean(row('b.txt'))], ['new', 'new', 'saved in Excel', true]);
    assert.equal((await drop('c.txt', 'd.txt'))[0], 'Upload complete: c.txt, d.txt in ..');
    assert.equal((await drop('a.txt', 'b.txt'))[0], 'Not uploaded: a.txt, b.txt. File already exists: a.txt');
    assert.equal((await drop('a.txt'))[0], 'File already exists: a.txt', 'one alone fails as it always did');
});

test('a browser has no program to open a file in: Download stands alone', async () => {
    delete win.pywebview;
    await press(row('clients.csv'));
    assert.deepEqual([at('#files-open-external').hidden, at('#files-download').hidden], [true, false]);
});
