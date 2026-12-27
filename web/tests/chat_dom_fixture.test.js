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
            cancelAnimationFrame(third);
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

test('domDouble matches #id, single-quoted attrs, :is(), :modal, :focus-visible, :scope and combinators while failing closed on invalid selectors', () => {
    const { doc, el } = domDouble();
    const btn = el('button', { className: 'act', attrs: { id: 'save-btn', 'data-live-line-action': 'save' } });
    const nonModalDlg = el('dialog', { attrs: { open: '' } });
    const modalDlg = el('dialog');
    const em = el('em', { text: 'word' });
    const innerOuter = el('div', { className: 'outer' }, em);
    const outerOuter = el('div', { className: 'outer' }, innerOuter);
    const host = el('div', { className: 'host' }, outerOuter);
    const wrap = el('div', { attrs: { id: 'wrap' } }, btn, nonModalDlg, modalDlg, host);
    doc.body.append(wrap);
    const otherBtn = el('button', { text: 'Other' });
    const textNode = doc.createTextNode('hi');
    assert.deepEqual([textNode.nodeType, textNode.nodeValue, textNode.textContent], [3, 'hi', 'hi']);
    wrap.append(otherBtn, textNode);
    assert.equal(wrap.querySelectorAll('*').includes(textNode), false);
    assert.equal(btn.localName, 'button');
    assert.equal(btn.matches('#save-btn'), true);
    assert.equal(btn.matches('#other-btn'), false);
    assert.equal(btn.matches('button, #42'), false);
    assert.equal(btn.matches('button, [data-key,]'), false);
    assert.equal(btn.matches(":not([data-live-line-action!='save'])"), false);
    assert.equal(btn.matches('[data-live-line-action=42]'), false);
    assert.equal(btn.matches("[data-live-line-action='save']"), true);
    assert.equal(btn.matches('[DATA-LIVE-LINE-ACTION="save"]'), true);
    assert.equal(btn.matches('[data-liveLineAction="save"]'), false);
    assert.equal(btn.matches('[data-live-line-action="foo\\"]'), false);
    const bs = el('button', { attrs: { 'data-x': 'foo\\' } });
    assert.equal(bs.matches('[data-x="foo\\\\"]'), true);
    assert.equal(bs.matches('[data-x="foo\\\\"], span'), true);
    assert.equal(btn.matches("[data-live-line-action='edit']"), false);
    assert.equal(btn.matches('*'), true);
    assert.equal(btn.matches(':scope'), true);
    assert.equal(btn.closest(':scope'), btn);
    assert.equal(btn.closest('#wrap :scope'), btn);
    assert.equal(btn.closest(':scope > button'), null);
    assert.equal(em.matches('.host > .outer em'), true);
    assert.equal(nonModalDlg.matches('dialog[open]'), true);
    assert.equal(nonModalDlg.open, true);
    assert.equal(nonModalDlg.matches(':modal'), false);
    assert.equal(modalDlg.matches(':modal'), false);
    assert.equal(modalDlg.open, false);
    modalDlg.showModal();
    assert.equal(modalDlg.matches(':modal'), true);
    assert.equal(modalDlg.open, true);
    assert.equal(modalDlg.hasAttribute('open'), true);
    modalDlg.remove();
    assert.equal(modalDlg.matches(':modal'), false);
    wrap.append(modalDlg);
    assert.equal(modalDlg.matches(':modal'), false);
    modalDlg.showModal();
    modalDlg.close();
    assert.equal(modalDlg.matches(':modal'), false);
    assert.equal(modalDlg.open, false);
    assert.equal(modalDlg.hasAttribute('open'), false);
    assert.equal(btn.matches(':modal'), false);
    assert.equal(btn.matches(':focus-visible'), false);
    assert.equal(btn.closest(':focus-visible'), null);
    btn.focus({ focusVisible: false });
    assert.equal(doc.activeElement, btn);
    assert.equal(btn.matches(':focus-visible'), false);
    btn.focus();
    assert.equal(doc.activeElement, btn);
    assert.equal(btn.matches(':focus-visible'), false);
    wrap.focus();
    assert.equal(doc.activeElement, btn);
    const frame = el('iframe'), hiddenFrame = el('iframe', { attrs: { hidden: '' } });
    wrap.append(frame, hiddenFrame);
    assert.equal(frame.tabIndex, 0);
    frame.focus();
    assert.equal(doc.activeElement, frame);
    hiddenFrame.focus();
    assert.equal(doc.activeElement, frame);
    otherBtn.focus();
    assert.equal(doc.activeElement, otherBtn);
    assert.equal(btn.matches(':focus-visible'), false);
    assert.equal(otherBtn.matches(':focus-visible'), true);
    btn.focus();
    assert.equal(doc.activeElement, btn);
    assert.equal(btn.matches(':focus-visible'), true);
    assert.equal(btn.matches(':not(:focus-visible)'), false);
    assert.equal(btn.matches(':is(.other, .act)'), true);
    assert.equal(btn.matches(':is(.other, .none)'), false);
    assert.equal(btn.matches(':is(:unknown-pseudo)'), false);
    assert.equal(btn.matches(':not(:is(:unknown-pseudo))'), false);
    assert.deepEqual([btn.tabIndex, wrap.tabIndex], [0, -1]);
    wrap.tabIndex = -1;
    assert.equal(wrap.getAttribute('tabindex'), '-1');
    wrap.removeAttribute('tabindex');
    btn.remove();
    wrap.append(btn);
    assert.equal(btn.matches(':focus-visible'), false);
    assert.equal(btn.matches(":not([data-live-line-action='edit'])"), true);
    assert.equal(btn.matches(":not([data-live-line-action='save'])"), false);
    assert.equal(btn.matches("[data-live-line-action*='av']"), false);
    assert.equal(btn.matches(':unknown-pseudo'), false);
    assert.equal(btn.matches(':not(:unknown-pseudo)'), false);
    assert.equal(btn.matches(':not(:has(*))'), false);
    assert.equal(btn.matches(':not([data-live-line-action*="av"])'), false);
    assert.equal(btn.matches(''), false);
    assert.equal(btn.matches('span,,div'), false);
    assert.equal(btn.matches('button, :unknown-pseudo'), false);
    const span = el('span');
    assert.equal(span.matches('span,,div'), false);
    assert.equal(span.matches('span, :unknown-pseudo'), false);
    span.classList.remove('absent');
    assert.deepEqual([span.hasAttribute('class'), span.matches('[class]')], [false, false]);
    // Reflected single truth across attribute and property writes/deletes.
    btn.setAttribute('class', 'a  b a');
    assert.deepEqual([btn.className, btn.getAttribute('class')], ['a  b a', 'a  b a']);
    btn.setAttribute('class', 'plain');
    assert.deepEqual([btn.matches('.act'), btn.matches('.plain'), btn.classList.contains('act')], [false, true, false]);
    btn.toggleAttribute('data-live-line-action', true);
    assert.equal(btn.getAttribute('data-live-line-action'), 'save');
    btn.setAttribute('disabled', '');
    assert.deepEqual([btn.disabled, btn.matches(':disabled')], [true, true]);
    delete btn.dataset.liveLineAction;
    assert.deepEqual([btn.hasAttribute('data-live-line-action'), btn.matches('[data-live-line-action]')], [false, false]);
});

test('timelineText nodes keep attributes and properties unified and query via matchSelector', () => {
    const { prior } = installDom(undefined, { timelineText: true });
    try {
        const card = globalThis.document.createElement('div');
        card.className = 'chat-live-card';
        const timeline = globalThis.document.createElement('div');
        const box = globalThis.document.createElement('div');
        box.innerHTML = '<div class="chat-live-line expandable" data-live-line-key="k1" hidden><div data-live-line-toggle="k1" aria-expanded="false" role="button"><span class="word">Hi</span></div><div class="chat-live-line-body chat-live-line-body-full">Full</div></div>';
        const line = box.firstElementChild;
        timeline.appendChild(line);
        card.appendChild(timeline);
        const header = line.firstElementChild;
        assert.deepEqual(timeline.querySelectorAll(':scope > .chat-live-line'), [line]);
        assert.deepEqual(timeline.querySelectorAll('button[data-live-line-toggle]'), []);
        assert.equal(line.closest('.chat-live-card'), card);
        assert.equal(line.getAttribute('hidden'), '');
        assert.equal(line.getAttribute('data-missing'), null);
        line.hidden = false;
        assert.deepEqual([line.hasAttribute('hidden'), line.matches('[hidden]')], [false, false]);
        assert.equal(header.matches('[aria-expanded="false"]'), true);
        header.setAttribute('aria-expanded', 'true');
        assert.equal(header.matches('[aria-expanded="false"]'), false);
        assert.equal(header.matches('[aria-expanded="true"]'), true);
        line.toggleAttribute('data-live-line-key', true);
        assert.equal(line.getAttribute('data-live-line-key'), 'k1');
        line.setAttribute('class', 'a  b a');
        assert.deepEqual([line.className, line.getAttribute('class')], ['a  b a', 'a  b a']);
        line.setAttribute('class', 'chat-live-line');
        assert.equal(line.matches('.chat-live-line.expandable'), false);
        assert.deepEqual(line.querySelectorAll('div[data-live-line-toggle]'), [header]);
        assert.deepEqual(line.querySelectorAll('button[data-live-line-toggle]'), []);
        delete header.dataset.liveLineToggle;
        header.removeAttribute('role');
        assert.equal(header.hasAttribute('data-live-line-toggle'), false);
        assert.equal(header.closest('.chat-live-line.expandable'), null);
        assert.equal(header.closest('[data-live-line-toggle]'), null);
        const dynBtn = globalThis.document.createElement('button');
        line.appendChild(dynBtn);
        assert.deepEqual(timeline.querySelectorAll('button'), [dynBtn]);
        assert.equal(line.querySelector(':scope > .chat-live-line-body-full')?.textContent, 'Full');
        box.innerHTML = '<div class="other" id="o1">text</div>';
        assert.equal(box.querySelector('.other')?.id, 'o1');
        assert.equal(box.querySelector('#o1')?.className, 'other');
    } finally {
        restoreDom(prior);
    }
});
