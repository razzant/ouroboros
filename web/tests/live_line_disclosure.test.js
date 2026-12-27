import assert from 'node:assert/strict';
import test from 'node:test';

import { liveLineRowToggleKey } from '../modules/chat_activity.js';
import { domDouble } from './dom_double.js';

function makeRow(lineKey = 'line-1') {
    const { el } = domDouble();
    const label = el('span', { text: 'Summary' });
    const header = el('div', {
        className: 'chat-live-line-toggle',
        attrs: { role: 'button', tabindex: '0' },
        dataset: { liveLineToggle: lineKey },
    }, label);
    const body = el('div', { className: 'chat-live-line-body', text: 'Details' });
    const line = el('div', {
        className: 'chat-live-line expandable',
        dataset: { liveLineKey: lineKey },
    }, header, body);
    return { el, line, header, label, body };
}

test('plain click on the row surface or toggle header toggles the line', () => {
    const { header, label, body } = makeRow('k1');
    assert.equal(liveLineRowToggleKey(body), 'k1');
    assert.equal(liveLineRowToggleKey(header), 'k1');
    assert.equal(liveLineRowToggleKey(label), 'k1');
});

test('click outside any expandable line does not toggle', () => {
    const { el } = makeRow('k1');
    assert.equal(liveLineRowToggleKey(el('div')), '');
    const plain = el('div', { className: 'chat-live-line', dataset: { liveLineKey: 'k1' } }, el('span', { text: 'Plain' }));
    assert.equal(liveLineRowToggleKey(plain.firstElementChild), '');
});

const interactiveCases = [
    ['<button>', (el) => el('button', { attrs: { type: 'button' } }, el('span', { text: 'Copy' }))],
    ['<a>', (el) => el('a', { attrs: { href: '#ref' } }, el('span', { text: 'Ref' }))],
    ['<input>', (el) => el('input', { attrs: { type: 'checkbox' } })],
    ['<textarea>', (el) => el('textarea')],
    ['<select>', (el) => el('select', {}, el('option', { text: 'One' }))],
    ['<label>', (el) => el('label', {}, el('span', { text: 'Flag' }))],
    ['<summary>', (el) => el('summary', {}, el('span', { text: 'More' }))],
    ['[contenteditable="true"]', (el) => el('div', { attrs: { contenteditable: 'true' } }, el('span', { text: 'Note' }))],
    ['sibling [role="button"]', (el) => el('span', { attrs: { role: 'button', tabindex: '0' } }, el('span', { text: 'Act' }))],
];

for (const [labelText, build] of interactiveCases) {
    test(`click on a nested ${labelText} keeps its own behavior (no toggle)`, () => {
        const { el, line, header } = makeRow('k1');
        const control = build(el);
        line.append(control);
        assert.equal(liveLineRowToggleKey(control.firstElementChild || control), '');
        const inHeader = build(el);
        header.append(inHeader);
        assert.equal(liveLineRowToggleKey(inHeader.firstElementChild || inHeader), '');
    });
}

test('an active text selection inside the line never toggles', () => {
    const { label, body } = makeRow('k1');
    const selection = { isCollapsed: false, anchorNode: label };
    assert.equal(liveLineRowToggleKey(body, selection), '');
});

test('a collapsed caret (no selection) still toggles', () => {
    const { label, body } = makeRow('k1');
    const selection = { isCollapsed: true, anchorNode: label };
    assert.equal(liveLineRowToggleKey(body, selection), 'k1');
});

test('a selection anchored OUTSIDE the line does not block the toggle', () => {
    const { el, body } = makeRow('k1');
    const outside = el('span', { text: 'Elsewhere' });
    const selection = { isCollapsed: false, anchorNode: outside };
    assert.equal(liveLineRowToggleKey(body, selection), 'k1');
});
