// kept_rows.js: a read writes only what it changed, and a row a reader's selection starts or ends in keeps its place.
// The engine's own Range over real nodes is checked in tests/test_dashboard_settings_browser.py; here, which rows move.
import assert from 'node:assert/strict';
import test from 'node:test';

import { patchMarkupRows, patchRows, rowFrom, writeText } from '../modules/kept_rows.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';

const ROW = {
    key: (item) => item.name,
    make: () => rowFrom('<div><b></b><i></i></div>'),
    write: (row, item) => [writeText(row.children[0], item.name), writeText(row.children[1], item.cost)].some(Boolean),
};
const items = (...names) => names.map((entry) => { const [name, cost = '1'] = entry.split(' '); return { name, cost }; });
const order = (host) => host.children.map((row) => row.children[0].textContent);

/** A drawn host, its rows by name, and which of them were taken out of the document since. */
function drawn(...names) {
    const host = new NodeStub();
    patchRows(host, items(...names), ROW);
    const taken = [];
    const row = (name) => host.children.find((each) => each.children[0].textContent === name);
    for (const each of host.children) {
        const remove = each.remove.bind(each);
        each.remove = () => { taken.push(each.children[0].textContent); remove(); };
    }
    return { host, row, taken };
}

/** The reader's selection, from a cell of one row to a cell of another. */
function select(document, from, to = from) {
    document.getSelection = () => ({ rangeCount: 1, isCollapsed: false,
        getRangeAt: () => ({ startContainer: from.children[0], endContainer: to.children[0] }) });
}

test('an equal read writes nothing and moves nothing; a changed cell alone is written', (t) => {
    setup(t);
    const { host, row, taken } = drawn('A', 'B', 'C');
    const [a, b, c] = ['A', 'B', 'C'].map(row);
    patchRows(host, items('A', 'B', 'C'), ROW);
    patchRows(host, items('A', 'B 2', 'C'), ROW);
    assert.deepEqual([host.children.length, [a, b, c].every((node, at) => host.children[at] === node), taken], [3, true, []]);
    assert.equal(b.children[1].textContent, '2');
});

test('a selected row whose own number changed and which moved up keeps its place: the others move around it', (t) => {
    const { document } = setup(t);
    const { host, row, taken } = drawn('A', 'B', 'C', 'D');
    const b = row('B');
    select(document, b);
    patchRows(host, items('D 9', 'B 8', 'A 1', 'C 1'), ROW);
    assert.deepEqual(order(host), ['D', 'B', 'A', 'C']);
    assert.equal(b.children[1].textContent, '8');
    patchRows(host, items('A 9', 'C 8', 'D 7', 'B 6'), ROW);
    assert.deepEqual(order(host), ['A', 'C', 'D', 'B'], 'and one that moved down');
    assert.equal(taken.includes('B'), false, 'it was never taken out of the document');
});

test('a selection over several rows holds both its ends; where they trade places, its start', (t) => {
    const { document } = setup(t);
    const first = drawn('A', 'B', 'C', 'D');
    select(document, first.row('B'), first.row('D'));
    patchRows(first.host, items('B 5', 'C 4', 'D 3', 'A 2'), ROW);
    assert.deepEqual(order(first.host), ['B', 'C', 'D', 'A']);
    assert.deepEqual(first.taken.filter((name) => 'BD'.includes(name)), []);
    const second = drawn('A', 'B', 'C');
    select(document, second.row('A'), second.row('C'));
    patchRows(second.host, items('C 5', 'B 4', 'A 3'), ROW);
    assert.deepEqual(order(second.host), ['C', 'B', 'A']);
    assert.equal(second.taken.includes('A'), false);
});

test('focus stays in a kept branch, even where the branch has to cross a selection, but not after removal', (t) => {
    const { document } = setup(t);
    const { host, row, taken } = drawn('A', 'B', 'C', 'D');
    const b = row('B');
    const control = b.children[1];
    const remove = b.remove.bind(b);
    b.remove = () => { remove(); if (document.activeElement === control) document.activeElement = document.body; };
    const refocus = [];
    control.focus();
    const focus = control.focus.bind(control);
    control.focus = (options) => { refocus.push(options); focus(); };
    select(document, row('D'));
    patchRows(host, items('A 2', 'C 2', 'B 2', 'D 2'), ROW);
    assert.deepEqual(order(host), ['A', 'C', 'B', 'D']);
    assert.deepEqual([document.activeElement === control, taken.includes('B'), refocus], [true, false, []]);
    patchRows(host, items('A 3', 'C 3', 'D 3', 'B 3'), ROW);
    assert.deepEqual(order(host), ['A', 'C', 'D', 'B']);
    assert.deepEqual([document.activeElement === control, taken.includes('D'), refocus], [true, false, [{ preventScroll: true }]]);
    patchRows(host, items('A', 'C', 'D'), ROW);
    assert.deepEqual([host.contains(control), document.activeElement === document.body, refocus.length], [false, true, 1]);
});

test('a row enters, one leaves, and a name said twice is drawn twice and goes away', (t) => {
    setup(t);
    const { host } = drawn('A', 'B');
    patchRows(host, items('N', 'A', 'A'), ROW);
    assert.deepEqual(order(host), ['N', 'A', 'A']);
    patchRows(host, items('A'), ROW);
    assert.deepEqual(order(host), ['A']);
    patchRows(host, [], ROW);
    assert.deepEqual(host.children, []);
});

test('a row of markup that names its key keeps each part it still says where it was, and its group\'s rows by their own keys', (t) => {
    setup(t);
    const host = new NodeStub();
    const row = (key, caption) => `<div data-row-key="${key}"><b>${key}</b><i>${caption}</i><details data-open-key="${key}"><summary>Details</summary><p>Read the whole note.</p><p>${caption}</p></details></div>`;
    const group = (count, rows) => `<details data-row-key="group" open><summary>Paused (${count})</summary><div>${rows.join('')}</div></details>`;
    patchMarkupRows(host, [group(1, [row('a', 'Queued')])]);
    const [kept] = host.children;
    const [summary, list] = kept.children;
    const [own] = list.children;
    const [name, caption, fold] = own.children;
    const [foldSummary, note] = fold.children;
    const same = () => [host.children[0] === kept, kept.children[1] === list, list.children.includes(own), own.children[0] === name,
        own.children[2] === fold, fold.children[0] === foldSummary, fold.children[1] === note];
    patchMarkupRows(host, [group(2, [row('n', 'Queued'), row('a', 'En file')])]);
    assert.deepEqual(same(), [true, true, true, true, true, true, true], 'a neighbour before it moves none of its parts');
    assert.deepEqual(list.children.map((each) => each.dataset.rowKey), ['n', 'a']);
    assert.deepEqual([kept.children[0].textContent, own.children[1].textContent, fold.children[2].textContent], ['Paused (2)', 'En file', 'En file']);
    assert.equal([summary, caption].some((node) => node.parentElement), false, 'what it no longer says has left');
    const before = [...own.children, ...fold.children];
    patchMarkupRows(host, [group(1, [row('a', 'En file')]).replace(' open>', '>')]);
    assert.deepEqual([same(), [...own.children, ...fold.children].every((node, at) => node === before[at])],
        [[true, true, true, true, true, true, true], true], 'a neighbour leaving, or a fold closed, changes none of it');
    patchMarkupRows(host, [group(1, [row('b', 'En file')])]);
    assert.deepEqual([list.children.length, list.children[0] === own, own.parentElement], [1, false, null], 'another key takes none of it');
    patchMarkupRows(host, ['<div><b>Ledger</b><i>Queued</i></div>']);
    const [unnamed] = host.children;
    patchMarkupRows(host, ['<div><b>Ledger</b><i>En file</i></div>']);
    assert.notEqual(host.children[0], unnamed, 'a row naming no key is the same row only while all of it is');
});

test('rows the page names by keys of its own go with those keys, though their words are alike, and no key enters the document', (t) => {
    setup(t);
    const host = new NodeStub();
    const head = '<div class="settings-head"><b>gpt-b</b><button>Remove</button></div>';
    patchMarkupRows(host, [head, head], ['gpt-b · 128000 #0', 'gpt-b · 0 #0']);
    const [wide, narrow] = host.children;
    patchMarkupRows(host, [head, head], ['gpt-b · 0 #0', 'gpt-b · 128000 #0']);
    assert.ok(host.children[0] === narrow && host.children[1] === wide, 'each row goes with its key');
    assert.deepEqual(wide.getAttributeNames(), ['class']);
    patchMarkupRows(host, [head], ['gpt-b · 32000 #0']);
    assert.ok(![wide, narrow].includes(host.children[0]), 'another key takes none of them');
});
