import test from 'node:test';
import assert from 'node:assert/strict';
import { domDouble } from './dom_double.js';

// The whole Files page over a small disk: what its parts do to one another, which a part tested alone, with its
// neighbours stubbed out, does not show.
const { doc } = domDouble({ parseHtml: true });
const disk = { 'clients.csv': 'name;phone\nAnna;1\nBoris;2\n', 'january.csv': 'January' };
const links = { 'latest.csv': 'january.csv' };
const opened = [], storage = { getItem: () => null, setItem() {}, removeItem() {} };
const win = Object.assign(doc.defaultView, {
    document: doc, window: doc.defaultView, localStorage: storage, sessionStorage: storage,
    location: { href: 'http://127.0.0.1:8765/', hash: '', origin: 'http://127.0.0.1:8765' }, navigator: {},
    requestAnimationFrame: (run) => setTimeout(run, 0), cancelAnimationFrame: clearTimeout, setTimeout, clearTimeout,
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }), getComputedStyle: () => ({ getPropertyValue: () => '' }),
    pywebview: { api: { show_file() {}, download_file_to_downloads() {}, open_listed_file: async (path) => { opened.push(path); return { ok: true }; } } },
    fetch: async (address, { body } = {}) => {
        const url = new URL(address, 'http://127.0.0.1:8765'), what = url.pathname.split('/').pop();
        const sent = body ? JSON.parse(body) : {}, asked = sent.path ?? url.searchParams.get('path') ?? '.', path = links[asked] ?? asked;
        if (what === 'write') disk[path] = sent.content;
        return Response.json(what === 'list'
            ? { root_path: '/me', path: '.', parent_path: '.', breadcrumb: [], entries: [...Object.keys(disk), ...Object.keys(links)].map((name) => ({ name, path: name, type: 'file', size: 9, is_symlink: name in links })) }
            : { path, name: path, display_path: `/me/${path}`, size: disk[path].length, is_text: true, truncated: false, read_only: [], content: disk[path] });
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
    await press(at('#files-save'));
    assert.equal(disk['clients.csv'], 'name;phone\nAnna;111\nBoris;777\n', 'both corrections');
    // Typed here already: the draft stays, and the page says what Save would do.
    type('Anna;111', 'Anna;5');
    disk['clients.csv'] = 'saved in Excel';
    await back();
    assert.deepEqual([status(), at('.files-editor').value], ['This file changed after this draft began; Save replaces those changes.', 'name;phone\nAnna;5\nBoris;777\n']);
    assert.equal(disk['clients.csv'], 'saved in Excel');
});
