// Node renders a failed identity check by inspecting the actual stub. That diagnostic should
// describe the node, not traverse its owner document and unrelated nodes.
import assert from 'node:assert/strict';
import test from 'node:test';
import { installDom, restoreDom } from './chat_dom_fixture.js';
import * as stand from './chat_dom_fixture.js';
import { domDouble } from './dom_double.js';

test('row-level DOM double keeps a diagnostic within the failed node’s subtree', () => {
    const { doc, el } = domDouble();
    const leaf = el('span');
    doc.body.append(el('aside', { text: 'unrelated-sibling' }), leaf);
    assert.ok(leaf.ownerDocument === doc && leaf.parentElement === doc.body);
    assert.ok(!Object.keys(leaf).includes('ownerDocument') && !Object.keys(leaf).includes('parent'));
    assert.throws(() => assert.equal(leaf, null), error =>
        error.code === 'ERR_ASSERTION' && !error.message.includes('unrelated-sibling'));
    leaf.remove();
    assert.equal(leaf.parentElement, null);
});

test('stub back-references work, stay non-enumerable, and keep a failing comparison bounded', () => {
    const { prior, mount } = installDom();
    try {
        const doc = globalThis.document;
        const sibling = doc.createElement('span');
        sibling.id = 'unrelated-sibling';
        sibling.textContent = 'unrelated-sibling';
        mount.append(sibling);
        const [a, b] = [doc.createElement('div'), doc.createElement('div')];
        a.id = 'leaf-a';
        b.id = 'leaf-b';
        mount.append(a, b);
        const text = doc.createTextNode('words');
        mount.append(text);

        // The references read back exactly, on an element and on a text node alike.
        assert.equal(a.parentNode, mount);
        assert.equal(a.parentElement, mount);
        assert.equal(a.ownerDocument, doc);
        assert.equal(text.parentNode, mount);
        assert.equal(text.parentElement, mount);
        // A parent manipulation keeps them exact: a move re-points them, a removal clears them.
        const moved = doc.createElement('p');
        moved.append(a);
        assert.equal(a.parentNode, moved);
        assert.equal(a.parentElement, moved);
        moved.removeChild(a);
        assert.equal(a.parentNode, null);
        assert.equal(a.parentElement, null);
        mount.append(a);
        assert.equal(a.parentNode, mount);
        // A text node removes itself through the same reference (TextStub.remove).
        text.remove();
        assert.equal(text.parentNode, null);

        // None of them is an enumerable own property, on either stub kind.
        for (const node of [a, text]) {
            const names = node.nodeType === 3 ? ['parentNode', 'parentElement']
                : ['parentNode', 'parentElement', 'ownerDocument'];
            for (const name of names) {
                const descriptor = Object.getOwnPropertyDescriptor(node, name);
                assert.equal(descriptor.enumerable, false, `${name} enumerable`);
                assert.equal(Object.keys(node).includes(name), false, `${name} in Object.keys`);
            }
        }

        // No user-supplied message: this exercises the generated Node assertion diagnostic.
        assert.throws(() => assert.equal(a, null), (error) => {
            assert.equal(error.code, 'ERR_ASSERTION');
            assert.match(error.message, /ElementStub/);
            assert.doesNotMatch(error.message, /unrelated-sibling|byId/);
            return true;
        });
    } finally {
        restoreDom(prior);
    }
});

// A page's animation frames as a browser runs them. A callback inside the asking code made `frame ??= request(...)`
// keep a handle whose frame had already run (chat_markdown.js scroll marks), and left nothing to cancel.
test('a frame runs after the code that asks for it, by a handle that cancels it; one a frame asks for runs next', async () => {
    const { prior } = installDom();
    const ran = [];
    try {
        let first = 0;
        first = requestAnimationFrame(() => {
            ran.push(['first', first]);
            cancelAnimationFrame(third);  // eslint-disable-line no-use-before-define
            requestAnimationFrame(() => ran.push('next'));
        });
        const second = requestAnimationFrame(() => ran.push('second'));
        const third = requestAnimationFrame(() => ran.push('third'));
        const gone = requestAnimationFrame(() => ran.push('gone'));
        assert.deepEqual(ran, [], 'nothing runs inside the asking code');
        assert.ok(first > 0 && second > first && third > second && gone > third, 'a handle is never 0 and never reused');
        cancelAnimationFrame(gone);
        stand.nextFrame();
        assert.deepEqual(ran, [['first', first], 'second'], 'the handle is kept by its frame; a callback cancelled before it runs is gone');
        stand.nextFrame();
        assert.deepEqual(ran.slice(2), ['next'], 'a frame asked for by a frame runs in the next one');
        requestAnimationFrame(() => ran.push('by itself'));
        await Promise.resolve();
        assert.equal(ran.at(-1), 'by itself', 'frames run by themselves once the asking code is done');
        assert.equal(globalThis.window.requestAnimationFrame, requestAnimationFrame, 'the window\'s frames are the page\'s');
        requestAnimationFrame(() => ran.push('dropped'));
    } finally { restoreDom(prior); }
    await Promise.resolve();
    assert.equal(ran.includes('dropped'), false, 'a page taken down drops its frames');
});

test('a page that asks a frame from every frame fails loudly instead of holding the test\'s thread', () => {
    const due = [], realQueue = globalThis.queueMicrotask;
    globalThis.queueMicrotask = (fn) => due.push(fn);
    try {
        const frames = stand.frameQueue(3);
        const loop = () => frames.request(loop);
        frames.request(loop);
        assert.throws(() => { while (due.length) due.shift()(); }, /a frame from each of 3 frames/);
        assert.equal(frames.size, 0, 'its frames are dropped');
    } finally { globalThis.queueMicrotask = realQueue; }
});
