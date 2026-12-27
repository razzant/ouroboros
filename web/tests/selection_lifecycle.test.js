import assert from 'node:assert/strict';
import test from 'node:test';
import { bindDocumentSelectionDismissal, heldWithin, keepSelection, ordinaryPress, restoreSelection, writeTextInPlace } from '../modules/selection_lifecycle.js';

test('a history write checks every timeline without rereading the document selection', () => {
    const first = {}, second = {};
    const range = { collapsed: false, intersectsNode: node => node === first };
    const selection = { rangeCount: 1, getRangeAt: () => range };
    const saved = keepSelection({ getSelection: () => selection });
    for (const field of ['isCollapsed', 'rangeCount', 'getRangeAt']) {
        Object.defineProperty(selection, field, { get: () => assert.fail('selection read between card writes') });
    }
    assert.equal(heldWithin(first, saved)(first), true);
    assert.equal(heldWithin(second, saved), null);
    range.collapsed = true;
    assert.equal(heldWithin(first, saved), null, 'a collapsed range no longer holds a line');
});

test('a second timeline draw holds the restored selection after a move', () => {
    const line = { isConnected: true };
    const scope = {};
    const makeRange = () => ({ startContainer: line, endContainer: line, startOffset: 0, endOffset: 2,
        collapsed: false, intersectsNode: node => node === line || node === scope });
    let current = makeRange();
    const selection = { anchorNode: line, anchorOffset: 2, focusNode: line, focusOffset: 0,
        rangeCount: 1, getRangeAt: () => current, setBaseAndExtent: () => { current = makeRange(); } };
    const doc = { getSelection: () => selection };
    const saved = keepSelection(doc);
    current.collapsed = true; // detaching the selected line collapses the old native range
    restoreSelection(doc, scope, saved, true);
    assert.equal(heldWithin(scope, saved)?.(line), true);
});

function fixture({ target = {}, activeElement = null, rects = [] } = {}) {
    const listeners = new Map();
    let cleared = 0;
    const selection = {
        isCollapsed: false,
        rangeCount: 1,
        getRangeAt: () => ({ getClientRects: () => rects }),
        removeAllRanges: () => { cleared += 1; },
    };
    const doc = {
        activeElement,
        getSelection: () => selection,
        addEventListener: (name, handler, capture) => listeners.set(`${name}:${capture}`, handler),
        removeEventListener: (name, handler, capture) => {
            if (listeners.get(`${name}:${capture}`) === handler) listeners.delete(`${name}:${capture}`);
        },
    };
    return { doc, selection, target, listeners, cleared: () => cleared,
        press: (event = {}) => listeners.get('pointerdown:true')?.({
            button: 0, isPrimary: true, clientX: 500, clientY: 500, target, ...event,
        }) };
}

test('a primary press outside the selection clears it', () => {
    const f = fixture();
    const dispose = bindDocumentSelectionDismissal(f.doc);
    f.press();
    assert.equal(f.cleared(), 1);
    dispose();
});

test('secondary, Shift and editable presses preserve the selection', () => {
    const editable = { closest: (selector) => selector.includes('textarea') ? editable : null };
    const f = fixture({ target: editable, activeElement: editable });
    f.selection.anchorNode = editable;
    f.selection.focusNode = editable;
    const dispose = bindDocumentSelectionDismissal(f.doc);
    f.press({ button: 2 });
    f.press({ shiftKey: true });
    f.press();
    assert.equal(f.cleared(), 0);
    dispose();
});

test('touch presses stay native so scrolling and selection handles are preserved', () => {
    const f = fixture({ rects: [{ left: 0, top: 0, right: 100, bottom: 100 }] });
    const dispose = bindDocumentSelectionDismissal(f.doc);
    f.press({ pointerType: 'touch', clientX: 150, clientY: 150 });
    assert.equal(f.cleared(), 0);
    dispose();
});

test('a control inside the selected range dismisses the selection', () => {
    const button = { nodeType: 1, closest: (selector) => selector.includes('button') ? button : null };
    const f = fixture({ target: button, rects: [{ left: 0, top: 0, right: 1000, bottom: 1000 }] });
    const dispose = bindDocumentSelectionDismissal(f.doc);
    f.press({ clientX: 50, clientY: 50 });
    assert.equal(f.cleared(), 1);
    dispose();
});

test('a press inside the current range preserves the selection', () => {
    const f = fixture({ rects: [{ left: 0, top: 0, right: 100, bottom: 100 }] });
    const dispose = bindDocumentSelectionDismissal(f.doc);
    f.press({ clientX: 50, clientY: 50 });
    assert.equal(f.cleared(), 0);
    dispose();
});

test('the disposer removes the document listener', () => {
    const f = fixture();
    const dispose = bindDocumentSelectionDismissal(f.doc);
    dispose();
    f.press();
    assert.equal(f.cleared(), 0);
});

test('every ordinary press is heard, also one the browser collapses itself', () => {
    const f = fixture({ rects: [{ left: 0, top: 0, right: 100, bottom: 100 }] });
    let heard = 0;
    bindDocumentSelectionDismissal(f.doc, { onPress: () => { heard += 1; } });
    f.press({ pointerType: 'mouse' });
    assert.deepEqual([heard, f.cleared()], [1, 1], 'outside the selection: heard and cleared');
    f.press({ pointerType: 'mouse', clientX: 50, clientY: 50 });
    assert.deepEqual([heard, f.cleared()], [2, 1], 'inside it: heard, the native collapse is left alone');
    f.selection.isCollapsed = true;
    f.press({ pointerType: 'mouse' });
    assert.deepEqual([heard, f.cleared()], [3, 1], 'no selection left: still heard');
    for (const event of [{ pointerType: 'touch' }, { shiftKey: true }, { button: 2 }]) f.press(event);
    assert.equal(heard, 3, 'a touch, a modified or another button press keeps what rooms hold');
});

test('an ordinary press is a plain main-button mouse or fine pen press', () => {
    assert.equal(ordinaryPress({ button: 0, isPrimary: true, pointerType: 'mouse' }, {}), true);
    assert.equal(ordinaryPress({ button: 0, pointerType: 'pen' }, { documentElement: { dataset: { pointer: 'fine' } } }), true);
    assert.equal(ordinaryPress({ button: 0, pointerType: 'pen' }, { documentElement: { dataset: { pointer: 'coarse' } } }), false);
    assert.equal(ordinaryPress({ button: 0, pointerType: 'touch' }, {}), false);
    assert.equal(ordinaryPress({ button: 0, altKey: true }, {}), false);
});

// One line of words in one Text, and the document's one selection, which a browser collapses when the Text's data is
// written and the writer sets back: plain objects that count the writes and the setting back.
function line(words) {
    let data = words, writes = 0;
    const leaf = { nodeType: 3, get data() { return data; }, set data(value) { writes += 1; data = value; } };
    const selection = { rangeCount: 1, anchorNode: leaf, focusNode: leaf, anchorOffset: 0, focusOffset: 0, sets: 0,
        setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) {
            Object.assign(selection, { anchorNode, anchorOffset, focusNode, focusOffset });
            selection.sets += 1;
        } };
    const node = { firstChild: leaf, childNodes: [leaf], ownerDocument: { getSelection: () => selection }, get textContent() { return data; } };
    const select = (part, backward = false) => {
        const from = data.indexOf(part), to = from + part.length;
        Object.assign(selection, backward ? { anchorOffset: to, focusOffset: from } : { anchorOffset: from, focusOffset: to });
    };
    const ends = () => [selection.anchorOffset, selection.focusOffset];
    const selected = () => data.slice(Math.min(...ends()), Math.max(...ends()));
    return { node, selection, select, selected, ends, backward: () => selection.anchorOffset > selection.focusOffset,
        text: () => data, writes: () => writes };
}

test('a line written in place keeps the words its selection held, never an old character index', () => {
    const version = line('Up to date · 7.13.3');
    version.select('7.13.3');
    writeTextInPlace(version.node, 'Актуальна 7.13.3');
    assert.deepEqual([version.text(), version.selected(), version.backward()], ['Актуальна 7.13.3', '7.13.3', false]);
    version.select('7.13.3', true);
    writeTextInPlace(version.node, 'Up to date · 7.13.3');
    assert.deepEqual([version.selected(), version.backward()], ['7.13.3', true], 'a backward selection stays backward');

    const reason = line('Wake failed (E_DEMO "paper"); retry 14:27.');
    reason.select('E_DEMO "paper"');
    writeTextInPlace(reason.node, 'Сбой (E_DEMO "paper"); снова в 14:27.');
    assert.equal(reason.selected(), 'E_DEMO "paper"', 'a literal inside a reworded sentence is found again');

    const edge = line('Up to date · 7.13.3');
    const before = {};
    Object.assign(edge.selection, { anchorNode: before, anchorOffset: 3, focusOffset: edge.text().length });
    writeTextInPlace(edge.node, 'Актуальна 7.13.3');
    assert.deepEqual([edge.selection.anchorNode === before, ...edge.ends()], [true, 3, 'Актуальна 7.13.3'.length],
        'an end outside the line stays; the end at its end stays at its end');
});

test('an insertion before a selected suffix moves its start but leaves a range end and caret there', () => {
    const f = line('Window 1'), leaf = f.node.firstChild, outside = {};
    f.select('1', true);
    const kept = [[leaf, 7, leaf, 8], [leaf, 7, outside, 2], [outside, 2, leaf, 7], [leaf, 7, leaf, 7]];
    writeTextInPlace(f.node, 'Window number 1', kept);
    assert.deepEqual(f.ends(), [15, 14], 'the live selection stays backward');
    assert.deepEqual(kept.map(([, a, , b]) => [a, b]), [[14, 15], [14, 2], [2, 7], [7, 7]]);
});

test('a crossing start follows its whole suffix past an insertion that repeats its first letters', () => {
    const before = 'Take control of App Store?', after = 'Take control of Apple’s App Store?';
    const at = before.indexOf('App Store?'), moved = after.indexOf('App Store?'), outside = {};
    for (const backward of [false, true]) {
        const f = line(before), leaf = f.node.firstChild;
        Object.assign(f.selection, { getRangeAt: () => ({ startContainer: leaf }) }, backward
            ? { anchorNode: outside, anchorOffset: 2, focusOffset: at }
            : { anchorOffset: at, focusNode: outside, focusOffset: 2 });
        writeTextInPlace(f.node, after);
        assert.deepEqual(f.ends(), backward ? [2, moved] : [moved, 2]);
    }
});

test('a start before a later insertion, a range end, a caret and an append stay where they were', () => {
    const f = line('Take control of App Store?'), leaf = f.node.firstChild, outside = {};
    const at = f.text().indexOf('App');
    const kept = [[leaf, 5, outside, 2], [outside, 2, leaf, at], [leaf, at, leaf, at], [leaf, at, leaf, at + 3]];
    const expected = kept.map(([, a, , b]) => [a, b]);
    writeTextInPlace(f.node, 'Take control of Apple’s App Store?', kept);
    assert.deepEqual(kept.map(([, a, , b]) => [a, b]), expected);

    const appended = line('Retry'), text = appended.node.firstChild;
    const crossing = [[text, 0, outside, 2]];
    writeTextInPlace(appended.node, 'Retry Retry', crossing);
    assert.deepEqual(crossing[0].slice(1), [0, outside, 2], 'a repeated append is still an append');
});

test('a crossing selection follows a partial literal through rewording from either side in both directions', () => {
    const reason = 'E_DEMO "paper" & <literal>';
    const before = `Wake failed (${reason}); retry at 14:27.`, after = `Причина: ${reason}; повтор позднее.`;
    for (const startsInside of [false, true]) for (const backward of [false, true]) {
        const fixture = line(before), { node, selection } = fixture;
        const inside = node.firstChild, outside = { nodeType: 3, data: 'Neighbouring paragraph.' };
        const offset = before.indexOf('paper') + 2, expected = after.indexOf('paper') + 2;
        const [start, startOffset, end, endOffset] = startsInside ? [inside, offset, outside, 4] : [outside, 4, inside, offset];
        const [anchorNode, anchorOffset, focusNode, focusOffset] = backward
            ? [end, endOffset, start, startOffset] : [start, startOffset, end, endOffset];
        Object.assign(selection, { anchorNode, anchorOffset, focusNode, focusOffset,
            getRangeAt: () => ({ startContainer: start, endContainer: end }) });
        writeTextInPlace(node, after);
        assert.deepEqual([selection.anchorNode === anchorNode, selection.focusNode === focusNode, ...fixture.ends()],
            [true, true, anchorNode === inside ? expected : 4, focusNode === inside ? expected : 4]);
    }
});

test('the same words are not written again, and a line nobody selected is only written', () => {
    const same = line('Sleeping until 14:20.');
    same.select('14:20');
    writeTextInPlace(same.node, 'Sleeping until 14:20.');
    assert.deepEqual([same.writes(), same.selection.sets, same.selected()], [0, 0, '14:20']);
    const free = line('Sleeping until 14:20.');
    free.selection.rangeCount = 0;
    writeTextInPlace(free.node, 'Due');
    assert.deepEqual([free.text(), free.writes(), free.selection.sets], ['Due', 1, 0]);
});
