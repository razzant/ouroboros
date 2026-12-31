import test from 'node:test';
import assert from 'node:assert/strict';
import { Element } from './helpers/card_dom.js';
import { mountLibraryReader } from '../modules/library_reader.js';
import { findOffsets as scanOffsets, readingRuns, presentText } from '../modules/library_reader_text.js';

function fixture(t) {
    const prior = globalThis.ResizeObserver;
    globalThis.ResizeObserver = class { observe() {} disconnect() {} };
    t.after(() => {
        if (prior) globalThis.ResizeObserver = prior;
        else delete globalThis.ResizeObserver;
    });
    const doc = new EventTarget();
    doc.createElement = tag => new Element(tag, doc);
    doc.body = doc.createElement('main');
    doc.body.getBoundingClientRect = () => ({ width: 900 });
    return { root: doc.body, get: selector => doc.body.querySelector(selector) };
}

const tick = () => new Promise(resolve => setImmediate(resolve));
function pending() {
    const calls = [];
    const send = options => new Promise((resolve, reject) => calls.push({ ...options, resolve, reject }));
    return { calls, send };
}

for (const kind of ['memory', 'context']) test(`${kind}: Cancel never requests even the private list`, t => {
    const { root, get } = fixture(t);
    let cancelled = 0;
    const service = pending();
    const dispose = mountLibraryReader(root, kind, { list: service.send, read: service.send, onCancel: () => { cancelled++; } });
    assert.match(root.textContent, kind === 'memory' ? /incomplete or mistaken/ : /private conversations/);
    get('[data-library-cancel]').onclick();
    dispose();
    assert.equal(cancelled, 1);
    assert.equal(service.calls.length, 0);
    assert.equal(root.textContent, '');
});

test('paging crosses empty pages, preserves a notice, and stale searches cannot replace the list', async t => {
    const { root, get } = fixture(t);
    const { calls, send } = pending();
    const dispose = mountLibraryReader(root, 'memory', { list: send, read: assert.fail });
    get('[data-library-continue]').onclick();
    calls[0].resolve({ items: [], next_cursor: 'after', notice: 'Some records unavailable.' });
    await tick();
    const more = get('[data-library-more]');
    assert.equal(more.hidden, false);
    void more.onclick({ detail: 1 });
    assert.equal(calls[1].cursor, 'after');
    assert.match(root.textContent, /Some records unavailable/);
    const search = get('[data-library-search]');
    search.value = ' orchard ';
    search.oninput();
    assert.equal(calls[1].signal.aborted, true);
    search.onkeydown({ key: 'Enter', preventDefault() {} });
    assert.equal(calls[2].query, 'orchard');
    assert.equal(calls[2].cursor, '');
    calls[2].resolve({ items: [{ id: '2', title: '<orchard>', group: 'Knowledge' }] });
    calls[1].resolve({ items: [{ id: '1', title: 'stale' }] });
    await tick();
    assert.equal(get('.section-row-title').textContent, '<orchard>');
    assert.equal(get('orchard'), null);
    assert.equal(get('.section-row-title').closest('[data-i18n-authored]'), get('.section-list'));
    assert.equal(more.hidden, true);
    dispose();
});

test('a previous selection, or a request that outlives the page, can never paint', async t => {
    const { root, get } = fixture(t);
    const items = ['first', 'second', 'last'].map(id => ({ id, title: id, ts: '2026-03-01T04:05:06Z' }));
    const { calls, send } = pending();
    const dispose = mountLibraryReader(root, 'context', { list: async () => ({ items }), read: send });
    get('[data-library-continue]').onclick();
    await tick();
    assert.equal(calls.length, 0);
    const choose = id => get(`[data-library-item="${id}"]`).onclick();
    choose('first');
    choose('second');
    assert.equal(calls[0].signal.aborted, true);
    assert.equal(calls[1].id, 'second');
    calls[1].resolve({ text: 'Chosen words', notice: 'An incomplete copy.' });
    calls[0].resolve({ text: 'Stale words' });
    await tick();
    const article = get('.library-article');
    assert.equal(article.textContent, 'Chosen words');
    assert.ok(article.hasAttribute('data-i18n-authored'));
    assert.match(root.textContent, /An incomplete copy/);
    choose('last');
    dispose();
    assert.equal(calls[2].signal.aborted, true);
    calls[2].resolve({ text: 'Too late' });
    await tick();
    assert.equal(root.textContent, '');
    assert.equal(article.textContent, '');
});

test('selecting a refreshed row with the same id rereads the document', async t => {
    const { root, get } = fixture(t);
    let reads = 0;
    const dispose = mountLibraryReader(root, 'memory', {
        list: async () => ({ items: [{ id: 'm', title: 'Note' }] }),
        read: async () => ({ text: ++reads === 1 ? 'First' : 'Corrected' }),
    });
    get('[data-library-continue]').onclick();
    await tick();
    get('[data-library-item]').onclick();
    await tick();
    get('[data-library-item]').onclick();
    assert.equal(reads, 1);
    get('[data-library-search]').onkeydown({ key: 'Enter', preventDefault() {} });
    await tick();
    get('[data-library-item]').onclick();
    await tick();
    assert.equal(get('.library-article').textContent, 'Corrected');
    dispose();
});

test('403 explains where the library is available, without reflecting private error details', async t => {
    const { root, get } = fixture(t);
    const dispose = mountLibraryReader(root, 'context', { list: async () => { throw Object.assign(new Error('private'), { status: 403 }); } });
    get('[data-library-continue]').onclick();
    await tick();
    assert.match(root.textContent, /directly on the computer running Ouroboros/);
    assert.doesNotMatch(root.textContent, /private/);
    dispose();
});

test('formatting quanta keep fenced code intact and Source includes the very last character past 1 MiB', t => {
    const { root } = fixture(t);
    const code = '````python\n' + 'if True:\n\n    pass\n```\n'.repeat(1000) + '````\n';
    const text = '# Chapter\n\n' + 'Letters to my brother.\n\n'.repeat(55000) + code + '\nTail 🎨';
    const runs = [...readingRuns(text)];
    assert.ok(runs.length > 10);
    assert.ok(runs.some(run => run.includes(code)));
    assert.equal(runs.join(''), text);
    let ready = false;
    const release = presentText(root, text, true, () => { ready = true; });
    assert.equal(ready, true);
    assert.equal(root.textContent, text);
    assert.deepEqual(findOffsets(root.textContent, 'tail 🎨'), [text.indexOf('Tail')]);
    release();
});

test('find offsets are literal, case insensitive and point to UTF-16 DOM positions', () => {
    const text = '🐍 След [a+b]? · СЛЕД [a+b]?';
    assert.deepEqual(findOffsets(text, 'след'), [2 + 1, text.indexOf('СЛЕД')]);
    assert.deepEqual(findOffsets(text, '[A+B]?'), [text.indexOf('['), text.lastIndexOf('[')]);
    assert.deepEqual(findOffsets(text, '.*'), []);
    assert.deepEqual(findOffsets(text, ''), []);
});

function findOffsets(text, query) {
    const scan = scanOffsets(text, query);
    const batch = scan.next();
    assert.ok(batch.done);
    return Array.from({ length: batch.value.length }, (_, i) => batch.value.offset(i));
}

test('frequent hits yield and are addressable in both directions across checkpoints', () => {
    const scan = scanOffsets('x?'.repeat(50000), '?');
    let batch = scan.next();
    assert.equal(batch.done, false);
    while (!batch.done) batch = scan.next();
    assert.equal(batch.value.length, 50000);
    for (const n of [49999, 8192, 256, 255, 0]) assert.equal(batch.value.offset(n), 2 * n + 1);
});

test('a removed cursor offers a fresh list with the same collection', async t => {
    const { root, get } = fixture(t);
    const { calls, send } = pending();
    const dispose = mountLibraryReader(root, 'memory', { list: send, read: assert.fail });
    get('[data-library-continue]').onclick();
    const collection = get('[data-library-group]');
    collection.value = 'People';
    collection.onchange();
    calls[1].resolve({ items: [], next_cursor: 'gone' });
    await tick();
    const more = get('[data-library-more]');
    void more.onclick({ detail: 1 });
    calls[2].reject({ status: 400 });
    await tick();
    assert.equal(more.textContent, 'Refresh list');
    void more.onclick({ detail: 1 });
    assert.equal(calls[3].cursor, '');
    assert.equal(calls[3].group, 'People');
    dispose();
});
