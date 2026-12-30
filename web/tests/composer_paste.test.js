// An image pasted into the composer's field (composer_paste.js). An older Linux WebKitGTK lists no screenshot in its
// paste event, so that one gesture is led into a rich target for a task; every other paste stays the window's own. The
// engine's own edit is played here by `lands`; real focus, caret and layout are in tests/test_composer_field_browser.py.
import assert from 'node:assert/strict';
import { getEventListeners } from 'node:events';
import test from 'node:test';
import { bindImagePaste } from '../modules/composer_paste.js';

const [A, B] = ['blob:http://local/1', 'blob:http://local/2'];
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=', 'base64');
const blob = (type = 'image/png') => new Blob([png], { type });
const listed = (type) => ({ kind: 'file', type, getAsFile: () => new File(['x'], 'x', { type }) });
const settle = async () => { for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setTimeout(resolve, 0)); };

class Box extends EventTarget {
    constructor(doc, tag = 'div') { super(); Object.assign(this, { ownerDocument: doc, tag, children: [], parent: null, textContent: '' }); }
    append(node) { this.children.push(node); node.parent = this; }
    remove() { this.parent.children = this.parent.children.filter((child) => child !== this); this.parent = null; }
    focus(options) { this.ownerDocument.activeElement = this; this.focused = options; }
    querySelectorAll(tag) { return this.children.filter((child) => child.tag === tag); }
    closest(selector) { return selector === `.${this.className}` ? this : this.parent?.closest(selector) || null; }
}

/** The field in a window whose bridge names `platform`; `blobs[address]()` answers the page's read of a pasted image. */
function rig({ platform = 'gtkwebkit2', blobs = {} } = {}) {
    const doc = Object.assign(new EventTarget(), { location: { origin: 'http://local' },
        defaultView: { pywebview: { platform } }, createElement: (tag) => new Box(doc, tag) });
    const field = Object.assign(new Box(doc), { className: 'chat-field' });
    const input = new Box(doc, 'textarea');
    field.append(input);
    input.focus();
    const seen = { log: [], staged: [], failures: [], inserted: [], reads: [], fetched: [], revoked: [] };
    const [fetch, revoke] = [globalThis.fetch, URL.revokeObjectURL];
    globalThis.fetch = async (url, { signal }) => {
        signal.throwIfAborted();
        seen.fetched.push(url);
        return new Response(await blobs[url]());
    };
    URL.revokeObjectURL = (url) => seen.revoked.push(url);
    const release = bindImagePaste(input, (files) => { seen.log.push('stage'); seen.staged.push(...files); }, {
        onPasting: (active) => seen.log.push(active),
        onFailure: (words) => { seen.log.push('failed'); seen.failures.push(words); },
        insertText: (...args) => seen.inserted.push(args),
    });
    return { ...seen, doc, field, input, release,
        presses: () => ['mousedown', 'keydown'].map((type) => getEventListeners(doc, type).length),
        press: (type, event) => doc.dispatchEvent(Object.assign(new Event(type), event)),
        paste({ items = [], types = [], text = '', isTrusted = true, defaultPrevented = false } = {}, at = input) {
            const event = { isTrusted, defaultPrevented, prevented: false, preventDefault() { event.prevented = true; },
                clipboardData: { items, types, getData: (type) => { seen.reads.push(type); return type === 'text/plain' ? text : ''; } } };
            getEventListeners(at, 'paste')[0](event);
            return event.prevented;
        },
        target: () => field.children.find((node) => node.className === 'composer-native-paste'),
        lands: (...sources) => sources.forEach((src) => doc.activeElement.append(Object.assign(new Box(doc, 'img'), { src }))),
        names: () => seen.staged.map((file) => file.name.replace(/\d+/, '#')),
        close() { release(); globalThis.fetch = fetch; URL.revokeObjectURL = revoke; } };
}
async function inWindow(options, act) {
    const f = rig(options);
    try { await act(f); } finally { f.close(); }
}

test('only a WebKitGTK window leads a screenshot its event does not list into the rich target', async () => {
    const platforms = { gtkwebkit2: true, webkit2: true, qtwebengine: false, cocoa: false, edgechromium: false, '': false };
    for (const [platform, redirected] of Object.entries(platforms)) {
        // The engine names no type at all, or `Files` for the image it cannot list.
        for (const types of [[], ['Files']]) {
            await inWindow({ platform }, (f) => {
                assert.equal(f.paste({ types }), false, 'the engine finishes its own paste');
                assert.equal(Boolean(f.target()), redirected, `${platform}: [${types}]`);
                assert.equal(f.doc.activeElement === f.input, !redirected, `${platform}: the field's focus`);
            });
        }
    }
});

test('all rooms share one pair of press listeners until the last room leaves', async () => {
    await inWindow({ platform: '' }, (f) => {
        f.press('mousedown', { button: 1 });
        const project = new Box(f.doc, 'textarea');
        project.focus();
        const staged = [];
        const release = bindImagePaste(project, (files) => staged.push(...files));
        const other = new EventTarget();
        const releaseOther = bindImagePaste(new Box(other, 'textarea'), () => {});
        other.dispatchEvent(new Event('keydown'));
        const listedPaste = () => f.paste({ items: [listed('image/png')] }, project);
        assert.deepEqual(f.presses(), [1, 1]);
        f.doc.defaultView.pywebview.platform = 'gtkwebkit2';
        f.release();
        f.release();
        assert.deepEqual(f.presses(), [1, 1]);
        assert.equal(listedPaste(), false, 'the new room knows about a middle click before the bridge was ready');
        f.press('keydown', { ctrlKey: true, key: 'v' });
        assert.equal(listedPaste(), true);
        assert.equal(staged.length, 1);
        f.press('mousedown', { button: 1 });
        release();
        assert.deepEqual(f.presses(), [0, 0]);
        assert.equal(getEventListeners(other, 'keydown').length, 1, 'another document has its own listeners');
        releaseOther();
        const unbind = bindImagePaste(project, () => {});
        assert.equal(listedPaste(), true, 'a fresh binding inherits no old press');
        unbind();
        assert.deepEqual(f.presses(), [0, 0]);
    });
});

test('any other gesture keeps its native paste and the field its focus', async () => {
    const cases = {
        words: (f) => f.paste({ items: [{ kind: 'string', type: 'text/plain' }], types: ['text/plain'] }),
        'words an X11 program offers under no type': (f) => f.paste({ text: 'first line\nsecond line' }),
        'a picture of a web page': (f) => f.paste({ types: ['Files', 'text/html'] }),
        'a copied document': (f) => f.paste({ items: [listed('application/pdf')], types: ['Files'] }),
        'a script': (f) => f.paste({ isTrusted: false }),
        'a handled paste': (f) => f.paste({ defaultPrevented: true }),
        'a composition under way': (f) => { f.press('keydown', { isComposing: true }); return f.paste(); },
        'another focus': (f) => { f.doc.activeElement = f.doc; return f.paste(); },
        'a field held by an upload': (f) => { f.input.readOnly = true; return f.paste(); },
        // It pastes the selection while the event shows the clipboard, so a screenshot there is not taken for it.
        'a middle click': (f) => { f.press('mousedown', { button: 1 }); return f.paste({ items: [listed('image/png')], types: ['Files'] }); },
    };
    for (const [name, act] of Object.entries(cases)) {
        await inWindow({}, (f) => {
            assert.equal(act(f), false, name);
            assert.deepEqual([f.target(), f.log, f.input.focused], [undefined, [], undefined], name);
            assert.deepEqual(f.reads.filter((type) => type !== 'text/plain'), [], `${name}: no other flavour is read`);
        });
    }
    await inWindow({}, (f) => {
        f.press('mousedown', { button: 1 });
        f.press('keydown', { key: 'v', ctrlKey: true });
        f.paste();
        assert.ok(f.target(), 'the keys after a middle click paste again');
    });
});

test('the target takes the focus inside the field for one task, and Send is held until the image is staged', async () => {
    await inWindow({ blobs: { [A]: () => blob() } }, async (f) => {
        f.paste();
        assert.deepEqual([f.target().contentEditable, f.target().focused, f.log], ['true', { preventScroll: true }, [true]]);
        f.lands(A);
        await settle();
        assert.deepEqual([f.target(), f.doc.activeElement === f.input, f.input.focused], [undefined, true, { preventScroll: true }]);
        assert.deepEqual([f.log, f.names(), f.staged[0].type], [[true, 'stage', false], ['clipboard-#.png'], 'image/png']);
        assert.deepEqual([f.inserted, f.revoked], [[], [A]]);
        f.paste();  // nothing on the clipboard
        await settle();
        assert.deepEqual(f.log.slice(3), [true, false], 'says nothing');
    });
});

test('what is no image of this page is refused in words, and Send is let go', async () => {
    const cases = { 'no image': [A, () => blob('text/html')], 'a failed read': [A, () => Promise.reject(new TypeError('Load failed'))],
        'empty': [A, () => new Blob([], { type: 'image/png' })],
        'other origin': ['blob:https://example.org/1'], 'malformed': ['blob:bad'],
        'SVG': [A, () => new Blob(['<svg/>'], { type: 'image/png' })],
        data: ['data:image/png;base64,iVBORw0KGgo='], 'a remote address': ['https://example.com/x.png'] };
    for (const [name, [src, answer]] of Object.entries(cases)) {
        await inWindow({ blobs: { [src]: answer } }, async (f) => {
            f.paste();
            f.lands(src);
            await settle();
            assert.deepEqual([f.log, f.fetched], [[true, 'failed', false], answer ? [src] : []], name);
            assert.ok(f.failures[0].trim(), name);
        });
    }
});

test('images are staged in the order of their gestures under one hold, and a failure among them is said last', async () => {
    let refuse;
    const blobs = { [A]: () => new Promise((_, reject) => { refuse = () => reject(new TypeError('Load failed')); }), [B]: () => blob() };
    await inWindow({ blobs }, async (f) => {
        f.paste();
        f.lands(A);
        await settle();
        f.paste();
        f.lands(B);
        f.input.focus();
        assert.equal(f.paste({ items: [listed('image/gif')], types: ['Files'] }), true);
        await settle();
        assert.deepEqual(f.log, [true], 'both wait for the first');
        refuse();
        await settle();
        assert.deepEqual([f.log, f.names()], [[true, 'stage', 'stage', 'failed', false], ['clipboard-#.png', 'clipboard-#.gif']]);
        assert.deepEqual(f.revoked, [A, B]);
        f.paste();
        f.lands(B);
        await settle();
        assert.deepEqual(f.log.slice(5), [true, 'stage', false], 'a later paste is not blamed for it');
    });
});

test('keys that reached the target go to the draft, and a focus moved meanwhile stays where it went', async () => {
    await inWindow({ blobs: { [A]: () => blob() } }, async (f) => {
        f.paste();
        f.lands(A);
        Object.assign(f.target(), { textContent: 'AB', innerText: 'A\nB' });
        await settle();
        f.paste();
        Object.assign(f.target(), { textContent: 'C', innerText: 'C' });
        f.doc.activeElement = f.doc;
        await settle();
        assert.deepEqual([f.inserted, f.names()], [[['A\nB', { focus: true }], ['C', { focus: false }]], ['clipboard-#.png']]);
        assert.equal(f.doc.activeElement, f.doc);
    });
});

test('only an edited line break beside an image replaces the draft selection', async () => {
    await inWindow({ blobs: { [A]: () => blob() } }, async (f) => {
        for (const edits of [['insertFromPaste'], ['insertLineBreak', 'deleteContentBackward'], ['insertLineBreak']]) {
            f.paste();
            f.lands(A);
            const target = f.target();
            target.append(new Box(f.doc, 'br'));
            target.innerText = '\n';
            for (const inputType of edits) target.dispatchEvent(Object.assign(new Event('input'), { inputType }));
            await settle();
            assert.equal(getEventListeners(target, 'input').length, 0);
            if (edits.at(-1) !== 'insertLineBreak') assert.deepEqual(f.inserted, [], 'an image may have a placeholder');
        }
        assert.deepEqual(f.inserted, [['\n', { focus: true }]]);
        assert.equal(f.staged.length, 3);
    });
});

test('the room\'s end drops the target, the reads and their addresses, and says nothing', async () => {
    let answer;
    await inWindow({ blobs: { [A]: () => new Promise((resolve) => { answer = () => resolve(blob()); }), [B]: () => blob() } }, async (f) => {
        f.paste();
        f.lands(A);
        await settle();
        f.paste();
        f.lands(B);
        Object.assign(f.target(), { textContent: 'late', innerText: 'late' });
        f.release();
        answer();
        await settle();
        assert.deepEqual([f.target(), f.log, f.inserted, f.fetched, f.revoked], [undefined, [true], [], [A], [A, B]]);
        assert.deepEqual([getEventListeners(f.input, 'paste').length, ...f.presses()], [0, 0, 0]);
    });
});

test('images the event lists are staged at once in any window, each under its own name', async () => {
    for (const platform of ['gtkwebkit2', '']) {
        await inWindow({ platform }, (f) => {
            const items = [listed('image/png'), { kind: 'string', type: 'text/plain' }, listed('image/svg+xml; charset=utf-8'),
                listed('application/pdf'), { kind: 'file', type: 'image/png', getAsFile: () => null }];
            assert.equal(f.paste({ items, types: ['Files'], isTrusted: false }), true);
            if (!platform) f.press('mousedown', { button: 1 });  // another engine's event shows what this click pastes
            f.paste({ items: [listed('image/png')], types: ['Files'] });
            assert.deepEqual([f.names(), f.log], [['clipboard-#.png', 'clipboard-#.svg+xml', 'clipboard-#.png'], ['stage', 'stage']],
                'no hold: nothing is left to read');
            assert.equal(new Set(f.staged.map((file) => file.name)).size, 3);
            assert.deepEqual(f.reads, []);
        });
    }
});
