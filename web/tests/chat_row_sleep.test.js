import test from 'node:test';
import assert from 'node:assert/strict';

import { createRowSleep } from '../modules/chat_row_sleep.js';

// A feed of rows, its observers and its frames, by hand: a test fires what the browser would. A frame runs its
// callbacks, then the IntersectionObserver reports every row observed since the frame before, as the browser does once
// it laid them out: far, unless the test put the row in view. Held, it reports nothing (frames running back to back
// before the page is laid out, or a late report); a report a test makes itself is that row's report.
function stand() {
    const frames = [];
    const inView = new Set();
    const observers = { changes: null, root: null, size: null, near: null };
    const fonts = new Map();
    const doc = { fonts: { addEventListener: (type, fn) => fonts.set(type, fn), removeEventListener: (type) => fonts.delete(type) },
        documentElement: { nodeType: 1 } };
    // A row is a bubble unless told otherwise; `matches` answers for its class.
    const element = (tag = 'div', kind = tag === 'div' ? 'chat-bubble' : '') => {
        const attrs = new Map();
        const node = {
            nodeType: 1, tagName: tag.toUpperCase(), parentElement: null, children: [], ownerDocument: doc,
            listeners: new Map(), complete: true,
            matches: (selector) => Boolean(kind) && selector.split(',').some((part) => part.trim() === `.${kind}`),
            hasAttribute: (name) => attrs.has(name),
            setAttribute: (name, value) => { attrs.set(name, String(value)); },
            removeAttribute: (name) => { attrs.delete(name); },
            append(...kids) { for (const kid of kids) { kid.parentElement = node; node.children.push(kid); } },
            remove() {
                const parent = node.parentElement;
                if (parent) parent.children.splice(parent.children.indexOf(node), 1);
                node.parentElement = null;
            },
            querySelectorAll(selector) {
                const tags = selector.split(',').map((part) => part.trim());
                const found = [];
                const walk = (el) => { for (const kid of el.children) { if (tags.includes(kid.tagName.toLowerCase())) found.push(kid); walk(kid); } };
                walk(node);
                return found;
            },
            addEventListener(type, fn) { node.listeners.set(type, fn); },
            emit(type) { const fn = node.listeners.get(type); node.listeners.delete(type); fn?.(); },
        };
        return node;
    };
    const feed = element();
    feed.clientWidth = 0;
    const win = {
        requestAnimationFrame: (fn) => { frames.push(fn); return frames.length; },
        MutationObserver: class {
            constructor(callback) { this.callback = callback; this.connected = false; this.pending = []; }
            observe(target, options) {
                this.target = target; this.options = options; this.connected = true;
                if (target === doc.documentElement) observers.root = this; else observers.changes = this;
            }
            takeRecords() { return this.pending.splice(0); }
            disconnect() { this.connected = false; }
        },
        ResizeObserver: class {
            constructor(callback) { this.callback = callback; observers.size = this; this.connected = false; }
            observe() { this.connected = true; }
            disconnect() { this.connected = false; }
        },
        IntersectionObserver: class {
            constructor(callback, options) {
                this.options = options; this.watched = new Set(); this.unreported = new Set(); this.held = false;
                this.callback = (entries) => { for (const { target } of entries) this.unreported.delete(target); callback(entries, this); };
                observers.near = this;
            }
            observe(target) { if (!this.watched.has(target)) { this.watched.add(target); this.unreported.add(target); } }
            unobserve(target) { this.watched.delete(target); this.unreported.delete(target); }
            disconnect() { this.watched.clear(); this.unreported.clear(); }
            report() {
                if (this.held || !this.unreported.size) return;
                this.callback([...this.unreported].map((target) => ({ target, isIntersecting: inView.has(target) })));
            }
        },
    };
    const run = (count = 1) => {
        for (let i = 0; i < count; i += 1) { frames.splice(0).forEach((fn) => fn()); observers.near?.report(); }
    };
    const show = (width) => { feed.clientWidth = width; observers.size.callback([]); };
    const added = (...rows) => { feed.append(...rows); observers.changes.callback([{ target: feed, addedNodes: rows }]); };
    const changed = (node) => observers.changes.callback([{ target: node, addedNodes: [] }]);
    const laid = () => feed.children.map((row) => row.hasAttribute('data-laid'));
    return { feed, win, doc, fonts, observers, element, run, show, added, changed, laid, frames, inView };
}

test('rows sleep only once laid out at a shown feed\'s width, two frames after they arrive', () => {
    const s = stand();
    s.feed.append(s.element(), s.element());
    const sleep = createRowSleep({ feed: s.feed, win: s.win });
    s.run(5);
    assert.deepEqual(s.laid(), [false, false], 'a feed not shown lays nothing out: its rows stay awake');
    s.show(390);
    s.run(1);
    assert.deepEqual(s.laid(), [false, false], 'shown: laid out first');
    s.run(1);
    assert.deepEqual(s.laid(), [true, true]);
    const row = s.element();
    s.added(row);
    s.run(1);
    assert.equal(row.hasAttribute('data-laid'), false, 'a row that just arrived is laid out first');
    s.run(1);
    assert.equal(row.hasAttribute('data-laid'), true);
    assert.equal(s.frames.length, 0, 'nothing due: no frame is asked for');
    sleep.destroy();
    assert.equal(s.observers.changes.connected || s.observers.size.connected || s.observers.root.connected, false);
    assert.equal(s.observers.near.watched.size, 0);
    assert.equal(s.fonts.size, 0);
});

test('a row stays awake until its pictures arrive, then sleeps', () => {
    const s = stand();
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    const row = s.element(), picture = s.element('img');
    picture.complete = false;
    row.append(picture);
    s.added(row);
    s.run(4);
    assert.equal(row.hasAttribute('data-laid'), false, 'a picture still loading has no size yet');
    picture.complete = true;
    picture.emit('load');
    s.run(1);
    assert.equal(row.hasAttribute('data-laid'), false);
    s.run(1);
    assert.equal(row.hasAttribute('data-laid'), true, 'laid out with its picture, it sleeps');
});

test('a row that changes wakes at once and sleeps again once it held still', () => {
    const s = stand();
    const row = s.element(), text = s.element('p');
    row.append(text);
    s.feed.append(row);
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    s.run(2);
    assert.equal(row.hasAttribute('data-laid'), true);
    s.changed(text);
    assert.equal(row.hasAttribute('data-laid'), false, 'woken in the same task: it is laid out with what changed');
    s.run(20);
    s.changed(text);  // a streaming answer keeps changing: it stays awake
    s.run(29);
    assert.equal(row.hasAttribute('data-laid'), false);
    s.run(1);
    assert.equal(row.hasAttribute('data-laid'), true);
    assert.deepEqual(s.observers.changes.options.attributeFilter.includes('data-laid'), false,
        'its own mark is no change of the row');
});

test('the first laid-out batch takes the actual width, even before the scrollbar resize is reported', () => {
    const s = stand(), placed = [];
    const sleep = createRowSleep({ feed: s.feed, win: s.win, onRestyle: () => placed.push(s.laid()) });
    s.show(780);
    s.added(s.element(), s.element());
    s.feed.clientWidth = 774; // gutter reserved during layout; no ResizeObserver delivery yet
    s.run(2);
    assert.deepEqual(s.laid(), [true, true]);
    sleep.suspend();
    sleep.resume();
    s.show(774);
    assert.deepEqual(placed, []);
    assert.deepEqual(s.laid(), [true, true], 'no width change since the measurement');
    s.added(s.element());
    s.feed.clientWidth = 710;
    s.run(2);
    assert.deepEqual(placed, [[false, false, false]], 'a later unreported width change wakes the measured rows');
});

test('a new width wakes every row; they sleep again once the width held and the reading owner\'s mark is gone', () => {
    const s = stand();
    s.feed.append(s.element(), s.element(), s.element());
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    s.run(2);
    assert.deepEqual(s.laid(), [true, true, true]);
    s.feed.setAttribute('data-resizing', '');
    s.show(380);
    assert.deepEqual(s.laid(), [false, false, false], 'each row is laid out again at the new width');
    s.run(3);
    s.show(370);
    s.run(30);
    assert.deepEqual(s.laid(), [false, false, false], 'nothing sleeps while the width moves');
    s.feed.removeAttribute('data-resizing');
    s.run(11);
    assert.deepEqual(s.laid(), [false, false, false]);
    s.run(1);
    assert.deepEqual(s.laid(), [true, true, true], 'the width held: laid out at it, the rows sleep');
    s.show(0);
    s.show(370);
    assert.deepEqual(s.laid(), [true, true, true], 'hidden and shown again at its width: nothing to lay out again');
    s.fonts.get('loadingdone')();
    assert.deepEqual(s.laid(), [false, false, false], 'new fonts: every row is laid out again');
});

test('a row added while the feed is hidden sleeps only after the feed is shown', () => {
    const s = stand();
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    s.show(0);
    const row = s.element();
    s.added(row);
    s.run(10);
    assert.equal(row.hasAttribute('data-laid'), false, 'never laid out: its size is not known');
    assert.equal(s.frames.length, 0, 'and no frame is asked for while hidden');
    s.show(390);
    s.run(2);
    assert.equal(row.hasAttribute('data-laid'), true);
});

test('a write settles the rows it changed at once: the reader\'s place is measured with their new size', () => {
    const s = stand();
    const row = s.element(), text = s.element('p');
    row.append(text);
    s.feed.append(row);
    const sleep = createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    s.run(2);
    assert.equal(row.hasAttribute('data-laid'), true);
    s.observers.changes.pending.push({ target: text, addedNodes: [] });  // written, its record not delivered yet
    assert.equal(row.hasAttribute('data-laid'), true, 'until the observer\'s microtask, the row would keep its old size');
    sleep.flush();
    assert.equal(row.hasAttribute('data-laid'), false, 'flushed inside the write: laid out before the place is restored');
    assert.equal(s.observers.changes.pending.length, 0);
});

test('another theme, layout or language wakes every row; their own changes stay theirs', () => {
    const s = stand();
    s.feed.append(s.element(), s.element());
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    s.run(2);
    assert.deepEqual(s.laid(), [true, true]);
    assert.deepEqual(s.observers.root.options.attributeFilter, ['data-theme', 'data-layout', 'lang', 'dir']);
    s.observers.root.callback([{ target: s.doc.documentElement, attributeName: 'data-theme' }]);
    assert.deepEqual(s.laid(), [false, false], 'the dark theme\'s recorded answer has a line the light one has not');
    s.run(2);
    assert.deepEqual(s.laid(), [true, true], 'laid out in the new theme, they sleep again');
});

test('a row near the view never sleeps, one that leaves it sleeps again; only message rows sleep', () => {
    const s = stand();
    const row = s.element(), card = s.element('div', 'chat-live-card'), control = s.element('div', 'chat-load-older');
    s.feed.append(control, row, card);
    createRowSleep({ feed: s.feed, win: s.win });
    assert.equal(s.observers.near.options.root, s.feed);
    assert.deepEqual([...s.observers.near.watched], [row, card], 'a history control is never watched');
    s.show(390);
    s.observers.near.callback([{ target: row, isIntersecting: true }]);
    s.run(2);
    assert.deepEqual(s.laid(), [false, false, true], 'near the reader a row is not contained: the browser anchors on it');
    s.observers.near.callback([{ target: card, isIntersecting: true }]);
    assert.equal(card.hasAttribute('data-laid'), false, 'coming near, a sleeping row wakes at once');
    s.observers.near.callback([{ target: row, isIntersecting: false }]);
    s.run(2);
    assert.deepEqual(s.laid(), [false, true, false], 'left behind, it sleeps; the one now near does not');
    s.run(40);
    assert.equal(control.hasAttribute('data-laid'), false, 'the history control never sleeps (its touch area reaches past it)');
});

test('a row the observer has not reported is neither near nor far: it stays awake through any number of frames', () => {
    const s = stand();
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    const row = s.element();
    s.observers.near.held = true;
    s.added(row);
    s.run(40);
    assert.equal(row.hasAttribute('data-laid'), false, 'marked before its first layout, it would be skipped at the placeholder size');
    assert.equal(s.frames.length, 0, 'waiting for its report, it asks for no frame');
    s.observers.near.held = false;
    s.run(1);
    assert.equal(row.hasAttribute('data-laid'), false, 'reported far by the frame that laid it out');
    s.run(1);
    assert.equal(row.hasAttribute('data-laid'), true, 'it sleeps from the next frame');
});

test('a row first reported in view (the newest at the end the reader follows) never sleeps there', () => {
    const s = stand();
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    const row = s.element();
    s.inView.add(row);
    s.added(row);
    s.run(40);
    assert.equal(row.hasAttribute('data-laid'), false);
    s.observers.near.callback([{ target: row, isIntersecting: false }]);
    s.run(1);
    assert.equal(row.hasAttribute('data-laid'), false);
    s.run(1);
    assert.equal(row.hasAttribute('data-laid'), true, 'once the reader has left it behind, it sleeps');
});

test('a row put in again (a card moved to the end) is unknown until the observer reports it there', () => {
    const s = stand();
    const card = s.element('div', 'chat-live-card'), text = s.element('p'), other = s.element();
    card.append(text);
    s.feed.append(card, other);
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    s.run(2);
    assert.deepEqual(s.laid(), [true, true], 'far from the view, both sleep');
    s.observers.near.held = true;
    card.remove();
    s.added(card);
    s.changed(text);
    s.run(60);
    assert.deepEqual(s.laid(), [true, false], 'moved and changed, it is awake, and where it now is nobody has said yet');
    s.inView.add(card);
    s.observers.near.held = false;
    s.run(40);
    assert.deepEqual(s.laid(), [true, false], 'reported in view at the end: it stays awake there');
});

test('a sleeping row moved with nothing in it changed wakes at once, and sleeps again once reported far', () => {
    const s = stand();
    const card = s.element('div', 'chat-live-card'), other = s.element();
    s.feed.append(card, other);
    const sleep = createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    s.run(2);
    assert.deepEqual(s.laid(), [true, true], 'far from the view, both sleep');
    s.observers.near.held = true;
    card.remove();
    s.added(card);  // a card a late parent took in, or put at the end: only moved
    assert.deepEqual(s.laid(), [true, false], 'the size it kept is the old place\'s: awake at once, laid out where it now is');
    s.run(60);
    assert.deepEqual(s.laid(), [true, false], 'until the observer says where it now is, it stays awake');
    s.observers.near.held = false;
    s.run(2);
    assert.deepEqual(s.laid(), [true, true], 'reported far from the view, it sleeps again');
    // Moved inside the reading owner's write: the owner settles the move (`flush`) before it measures the passage.
    s.observers.near.held = true;
    card.remove();
    s.feed.append(card);
    s.observers.changes.pending.push({ target: s.feed, addedNodes: [card] });
    sleep.flush();
    assert.equal(card.hasAttribute('data-laid'), false, 'awake before the passage is measured');
    s.observers.near.held = false;
    s.run(2);
    assert.equal(card.hasAttribute('data-laid'), true);
});

test('without observers the module is inert, and a write may still ask it to settle', () => {
    const sleep = createRowSleep({ feed: {}, win: { requestAnimationFrame: () => 0 } });
    assert.doesNotThrow(() => { sleep.flush(); sleep.suspend(); sleep.resume(); sleep.destroy(); },
        'a page without MutationObserver keeps working');
    const s = stand();
    delete s.win.IntersectionObserver;
    s.feed.append(s.element());
    const blind = createRowSleep({ feed: s.feed, win: s.win });
    s.run(40);
    assert.deepEqual(s.laid(), [false], 'without an IntersectionObserver no row is known to be far');
    assert.equal(s.observers.changes, null, 'and nothing is observed');
    assert.doesNotThrow(() => { blind.wake(s.feed.children[0]); blind.flush(); blind.destroy(); });
});

test('a restyle wakes every row and asks the reading owner to place the passage again', () => {
    const s = stand();
    s.feed.append(s.element(), s.element());
    const placed = [];
    createRowSleep({ feed: s.feed, win: s.win, onRestyle: () => placed.push(s.laid()) });
    s.show(390);
    s.run(2);
    s.observers.root.callback([{ target: s.doc.documentElement, attributeName: 'data-theme' }]);
    assert.deepEqual(placed, [[false, false]], 'woken first, then placed: the passage is measured at the new sizes');
    s.run(2);
    s.fonts.get('loadingdone')();
    assert.deepEqual(placed, [[false, false], [false, false]], 'new fonts too');
    s.run(2);
    s.show(360);
    assert.deepEqual(placed, [[false, false], [false, false], [false, false]], 'a new width wakes and places at once');
});

test('a row removed before its frame is never marked; the row that stays still sleeps', () => {
    const s = stand();
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    const gone = s.element(), kept = s.element();
    s.added(gone, kept);
    gone.remove();  // a history page replaced, a row superseded
    s.run(2);
    assert.equal(gone.hasAttribute('data-laid'), false, 'out of the feed, it is not marked');
    assert.deepEqual(s.laid(), [true]);
});

test('a row holding a part sized by the window\'s height never sleeps; its neighbour does', () => {
    const s = stand();
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    const chart = s.element(), team = s.element(), plain = s.element();
    const holding = (part) => (selector) => (selector.split(',').some((each) => each.trim() === part) ? {} : null);
    chart.querySelector = holding('.widget-chart-canvas');
    team.querySelector = holding('.task-map-roster:not([hidden]) > .task-map-list');  // an open team list (task_map_roster.js)
    plain.querySelector = () => null;
    s.added(chart, team, plain);
    s.run(40);
    assert.deepEqual(s.laid(), [false, false, true], 'only the window\'s height changes the chart and the list: a size kept asleep would go stale');
});

test('a video sleeps only once its metadata has given it its size', () => {
    const s = stand();
    createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    const row = s.element(), clip = s.element('video');
    clip.readyState = 0;
    row.append(clip);
    s.added(row);
    s.run(4);
    assert.equal(row.hasAttribute('data-laid'), false, 'a video is 300x150 until its metadata arrives');
    clip.readyState = 1;
    clip.emit('loadedmetadata');
    s.run(2);
    assert.equal(row.hasAttribute('data-laid'), true);
});

test('a row without a box (a deck\'s tucked note) is never marked laid; drawn again, it sleeps like any row', () => {
    const s = stand();
    const tucked = s.element();
    let box = [];
    tucked.getClientRects = () => box;
    s.feed.append(tucked, s.element());
    const sleep = createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    s.run(2);
    assert.deepEqual(s.laid(), [false, true], 'nothing to remember: marked, it would open at the placeholder size');
    box = [{ width: 390, height: 120 }];
    s.changed(tucked);
    s.run(40);
    assert.equal(tucked.hasAttribute('data-laid'), true, 'once it has a box it sleeps');
    sleep.destroy();
});

test('a selection keeps just its rows awake and releases them when it moves or clears', () => {
    const s = stand();
    const [first, middle, last, other] = [s.element(), s.element(), s.element(), s.element()];
    s.feed.append(first, middle, last, other);
    first.nextElementSibling = middle;
    middle.nextElementSibling = last;
    last.nextElementSibling = other;
    s.feed.firstElementChild = first;
    // The room opens with an existing selection that began outside its feed.
    let change, range = { startContainer: s.element(), endContainer: middle,
        intersectsNode: node => [s.feed, first, middle].includes(node) };
    s.doc.addEventListener = (name, fn) => { if (name === 'selectionchange') change = fn; };
    s.doc.removeEventListener = (name, fn) => { if (name === 'selectionchange' && fn === change) change = null; };
    s.doc.getSelection = () => ({ isCollapsed: !range, rangeCount: range ? 1 : 0, getRangeAt: () => range });
    const sleep = createRowSleep({ feed: s.feed, win: s.win });
    s.show(400);
    s.run(4);
    assert.deepEqual(s.laid(), [false, false, true, true]);
    range = null;
    change();
    s.run(3);
    assert.deepEqual(s.laid(), [true, true, true, true]);
    range = { startContainer: first, endContainer: last, intersectsNode: node => node !== other };
    change?.();
    assert.deepEqual(s.laid(), [false, false, false, true]);
    s.changed(middle);
    s.run(35);
    assert.deepEqual(s.laid(), [false, false, false, true]);
    range = { startContainer: other, endContainer: other, intersectsNode: node => node === other || node === s.feed };
    change();
    s.run(3);
    assert.deepEqual(s.laid(), [true, true, true, false]);
    range = null;
    change();
    s.run(3);
    assert.deepEqual(s.laid(), [true, true, true, true]);
    sleep.destroy();
    assert.equal(change, null);
});

test('a caret read wakes its own row, which can sleep again even without another intersection report', () => {
    const s = stand();
    const row = s.element(), line = s.element();
    row.append(line);
    s.feed.append(row);
    const sleep = createRowSleep({ feed: s.feed, win: s.win });
    s.show(390);
    s.run(4);
    const other = stand(), elsewhere = createRowSleep({ feed: other.feed, win: other.win });
    elsewhere.wake(line);
    assert.deepEqual(s.laid(), [true], 'another feed cannot wake this row');
    elsewhere.destroy();
    sleep.wake(line);
    assert.deepEqual(s.laid(), [false]);
    s.run(3);
    assert.deepEqual(s.laid(), [true], 'the jump went past this row before the observer saw it near');
    sleep.destroy();
    sleep.wake(line);
    assert.deepEqual(s.laid(), [true], 'an owner that left cannot change the row');
    assert.equal(s.frames.length, 0);
});

test('a room away keeps its rows asleep and reads, writes or asks for nothing; back, only what changed meanwhile wakes', () => {
    const s = stand();
    const kept = s.element(), written = s.element(), text = s.element('p');
    written.append(text);
    s.feed.append(kept, written);
    const placed = [];
    const sleep = createRowSleep({ feed: s.feed, win: s.win, onRestyle: () => placed.push(s.laid()) });
    s.show(390);
    s.run(2);
    assert.deepEqual(s.laid(), [true, true]);
    sleep.suspend();
    assert.equal(s.observers.near.watched.size, 0, 'its observers of place and width stop');
    assert.equal(s.observers.size.connected, false);
    s.changed(text);  // written while away
    const late = s.element(), brief = s.element();
    s.added(late, brief);
    brief.remove();  // put in and taken out again while away
    sleep.flush();
    sleep.wake(text);
    s.run(5);
    assert.deepEqual(s.laid(), [true, true, false], 'nothing is woken or marked while away');
    assert.equal(s.frames.length, 0, 'and no frame is asked for');
    sleep.resume();
    assert.deepEqual(s.laid(), [true, false, false], 'back, the row written meanwhile wakes before anything lays it out');
    assert.deepEqual([...s.observers.near.watched], [kept, written, late], 'the rows there are watched afresh');
    assert.equal(s.observers.size.connected, true);
    s.show(390);  // the same width: nothing more wakes
    s.run(2);
    assert.deepEqual(s.laid(), [true, false, true], 'the row put in meanwhile sleeps once reported, like any new row');
    s.run(30);
    assert.deepEqual(s.laid(), [true, true, true], 'the written row once it held still');
    assert.deepEqual(placed, [], 'no restyle: the reading owner places its passage on its own return');
    sleep.suspend();
    sleep.destroy();
    sleep.resume();
    assert.equal(s.observers.size.connected || s.observers.near.watched.size > 0, false, 'destroyed away, it stays gone');
});

test('a restyle heard while away wakes every row on return; a new width wakes them once the feed reports it', () => {
    const s = stand();
    s.feed.append(s.element(), s.element());
    const placed = [];
    const sleep = createRowSleep({ feed: s.feed, win: s.win, onRestyle: () => placed.push(s.laid()) });
    s.show(390);
    s.run(2);
    sleep.suspend();
    s.observers.root.callback([{ target: s.doc.documentElement, attributeName: 'data-theme' }]);
    s.fonts.get('loadingdone')();
    assert.deepEqual(s.laid(), [true, true], 'away, a restyle only waits');
    assert.deepEqual(placed, []);
    sleep.resume();
    assert.deepEqual(s.laid(), [false, false], 'back, every row wakes before anything lays it out');
    s.show(390);
    s.run(2);
    assert.deepEqual(s.laid(), [true, true]);
    sleep.suspend();
    sleep.resume();
    s.show(360);  // the window changed while the room was away
    assert.deepEqual(placed, [[false, false]], 'the new width wakes every row and the reading owner places the passage');
});
