import assert from 'node:assert/strict';
import test from 'node:test';
import { createReviewHydrator, createReviewPresentationController } from '../modules/review_presentation.js';
import { createChatReadingPosition } from '../modules/chat_reading_position.js';
import { createLiveCardTimelineRenderer, createTimelineAnchors, timelineScroll } from '../modules/chat_render_batch.js';
import { ElementStub } from './chat_dom_fixture.js';
import { createChatStatus } from '../modules/chat_status.js';
import { rowsRide } from '../modules/motion.js';
import { room } from './work_fixture.js';

// The feed rests once two frames pass without a scroll, the last scroll's own frame not one of them; what the engine
// animates after a gesture (a key's page, a wheel's or a finger's glide) once twelve do, unless it has met the feed's
// limit (chat_reading_position.js HELD_FRAMES: WebKit's key animation stands still for up to five frames between steps).
// A rubber band rests on no count of frames: its apex stands still a few (APEX_FRAMES), or as long as a slow spring or a
// busy page keeps it (LONG_APEX). No `scrollend` is read: WebKit sends one with each step of an animation and none at an
// edge.
const SETTLE_FRAMES = 3, GLIDE_FRAMES = 13, APEX_FRAMES = 8, LONG_APEX = 40;

function fixture(t, exact = true, restoreTo = 80, onNavigate) {
    const previous = globalThis.requestAnimationFrame;
    const frames = [];
    globalThis.requestAnimationFrame = callback => frames.push(callback);
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    let ready = false, visible = true, restored = 0, changes = 0;
    // Dispatch topology: the feed hears only events targeted inside it; the document hears all.
    const target = () => { const listeners = new Map();
        return { listeners, addEventListener: (type, fn) => listeners.set(type, fn), removeEventListener: type => listeners.delete(type) }; };
    const ownerDocument = { ...target(), body: {}, documentElement: {} };
    const feed = { scrollTop: 0, scrollHeight: 300, clientHeight: 500, clientWidth: 400, ownerDocument, ...target(),
        contains: node => node === feed || Boolean(node?.inFeed), get offsetHeight() { return this.clientHeight; },
        getBoundingClientRect() { return { top: 0, height: this.clientHeight }; } };
    const dispatch = event => {
        if (feed.contains(event.target)) feed.listeners.get(event.type)?.(event);
        ownerDocument.listeners.get(event.type)?.(event);
    };
    const bookmark = { scrollTop: 2400, stick: false, historyAnchor: { historyId: 'chat:old', offset: 80 } };
    const reading = createChatReadingPosition({ feed, visible: () => visible, onNavigate,
        alive: () => true, ready: () => ready, anchors: { serialize: () => bookmark.historyAnchor, capture: () => null,
            restore: () => { restored++; if (restoreTo !== null) feed.scrollTop = restoreTo; return typeof exact === 'function' ? exact() : exact; } },
        changed() { changes++; }, afterWrite() {}, activity() {}, updateButton() {},
    });
    // A reader away from the bottom whose place awaits data (a window shown again).
    reading.top = bookmark.scrollTop; reading.stick = false; reading.request();
    return { reading, feed, frames, bookmark, gesture: event => dispatch({ target: feed, ...event }),
        ready: () => { ready = true; }, hide: () => { visible = false; },
        changed: () => changes, restored: () => restored, frame: () => { const work = frames.splice(0); work.forEach(callback => callback()); } };
}

test('a hand on the feed, and a landing, have its riding rows stand first', t => {
    const f = fixture(t), row = { inFeed: true, closest: () => null };
    t.after(f.reading.bindGestures(() => {}));
    f.ready(); f.reading.cancel();
    let ends = 0;
    const by = (event) => { const before = ends; rowsRide(f.feed, () => { ends += 1; }); f.gesture(event); f.gesture(event); return ends - before; };
    assert.equal(by({ type: 'wheel', deltaY: -40, timeStamp: 1 }), 1, 'once');
    assert.equal(by({ type: 'pointerdown', target: row, button: 0, pointerType: 'mouse', pointerId: 1 }), 1, 'words about to be selected, or a finger');
    f.gesture({ type: 'pointerup', pointerId: 1 });
    assert.equal(by({ type: 'keydown', key: 'PageUp', timeStamp: 2 }), 1);
    assert.equal(by({ type: 'keydown', key: 'a', timeStamp: 3 }), 0, 'a letter moves nothing');
    assert.equal(by({ type: 'pointerdown', target: {}, button: 0, pointerType: 'mouse', pointerId: 2 }), 0, 'nor does a press elsewhere');
    const token = f.reading.claim(true) && f.reading.arriving;
    let standing = false;
    rowsRide(f.feed, () => { standing = true; });
    f.reading.land(() => { assert.equal(standing, true, 'an opening lands by where they stand'); return 0; }, token);
    assert.equal(standing, true);
});

test('explicit navigation clears approximate position and immediately republishes status', t => {
    const f = fixture(t, false);
    f.ready(); f.reading.position(); f.frame(); f.frame();
    assert.equal(f.reading.approximate, true);
    assert.equal(f.changed(), 1);
    f.reading.cancel();
    assert.equal(f.reading.approximate, false);
    assert.equal(f.changed(), 2, 'the persistent notice clears without waiting for another history read');
});

test('explicit navigation supersedes even an unread opening still waiting for its cursor', t => {
    let moves = 0;
    const { reading } = fixture(t, true, 80, () => moves++);
    reading.claim(false, true);  // return or notification before the read cursor is known
    const arrival = reading.claim(true);
    assert.equal(moves, 0, 'neither automatic landing is a move by the reader');
    reading.claim();  // both the work list and the question button claim their landing
    assert.equal(moves, 1);
    assert.equal(arrival(), false);
});

test('a jump keeps its own reading intent when a later visit moves the same room', t => {
    const f = fixture(t, false, null);
    f.feed.scrollHeight = 5000;
    const restore = f.reading.capture();
    f.reading.cancel();
    f.reading.top = 3500;
    f.reading.request();
    assert.equal(f.reading.target.scrollTop, 3500);
    restore();
    assert.equal(f.reading.target.scrollTop, 2400, 'the earlier jump keeps the earlier passage');
    f.ready(); f.reading.position(); f.frame(); f.frame();
    assert.equal(f.feed.scrollTop, 2400);
    assert.equal(f.reading.pending, false);
});

test('an exact second positioning pass clears the earlier approximation', t => {
    let exact = false;
    const f = fixture(t, () => exact);
    f.ready(); f.reading.position(); f.frame();
    assert.equal(f.reading.approximate, true);
    exact = true;
    f.frame();
    assert.equal(f.reading.pending, false);
    assert.equal(f.reading.approximate, false);
});

test('a failed or delayed read schedules no layout polling and keeps the original target', t => {
    const f = fixture(t);
    f.reading.request();
    for (let i = 0; i < 100; i++) f.frame();
    assert.equal(f.frames.length, 0);
    assert.deepEqual(f.reading.target, f.bookmark);
    f.reading.mutate(() => { f.feed.scrollHeight = 400; });
    assert.equal(f.reading.stick, false, 'short/empty layout cannot opt the reader into follow');
    f.ready(); f.reading.position(); f.frame(); f.frame();
    assert.equal(f.reading.pending, false);
    assert.equal(f.reading.stick, false);
    assert.equal(f.restored(), 2);
});

test('wheel/latest/question cancellation wins even between positioning frames', t => {
    const f = fixture(t); f.ready(); f.reading.position(); f.frame();
    f.reading.cancel(); f.feed.scrollTop = 210;
    f.frame();
    assert.equal(f.feed.scrollTop, 210);
    assert.equal(f.reading.target, null);
    f.reading.followAfterLayout(); f.reading.cancel(); f.frame();
    assert.equal(f.feed.scrollTop, 210, 'a superseded latest layout cannot pull the reader');
});

test('hidden/disposed layout retains intent for a later data-aware show', t => {
    const f = fixture(t); f.ready(); f.reading.position(); f.hide(); f.frame();
    assert.deepEqual(f.reading.target, f.bookmark);
    assert.equal(f.restored(), 0);
});

test('only downward intent on a scrollable feed can resume follow', t => {
    const f = fixture(t), navigation = [];
    f.reading.bindGestures(direction => navigation.push(direction));
    f.gesture({ type: 'wheel', deltaY: 1 }); f.frame();
    assert.equal(f.reading.stick, false, 'empty/short geometry cannot opt into follow');
    f.feed.scrollHeight = 1000; f.feed.scrollTop = 500;
    f.gesture({ type: 'wheel', deltaY: -1 }); f.reading.scroll(); f.frame();
    assert.equal(f.reading.stick, false, 'upward intent at bottom stops follow');
    f.gesture({ type: 'wheel', deltaY: 1 }); f.frame();
    assert.equal(f.reading.stick, true);
    f.gesture({ type: 'keydown', key: ' ', shiftKey: true }); f.frame();
    assert.equal(f.reading.stick, false, 'Shift+Space is upward');
    f.gesture({ type: 'wheel', deltaY: 1 });
    f.gesture({ type: 'wheel', deltaY: -1 }); f.frame();
    assert.equal(f.reading.stick, false, 'latest gesture supersedes a queued downward frame');
    const generation = f.reading.generation;
    f.gesture({ type: 'keydown', key: ' ', target: { inFeed: true, closest: selector => selector.includes('button') ? {} : null } });
    f.gesture({ type: 'keydown', key: 'ArrowDown', defaultPrevented: true });
    f.frame();
    assert.equal(f.reading.generation, generation, 'control activation is not archive navigation');
    assert.deepEqual(navigation, [1, -1, 1, -1, -1]);
});

test('release of a detached touch reaches rest without scrollend, even with a downward tail', t => {
    for (const height of [300, 1000]) {
        const f = fixture(t, true, null), nav = [];
        f.feed.scrollHeight = height;
        f.reading.bindGestures(direction => nav.push(direction));
        const listeners = new Map();
        const target = { inFeed: true, addEventListener: (type, fn) => listeners.set(type, fn),
            removeEventListener: type => listeners.delete(type) };
        const frames = count => { for (let i = 0; i < count; i++) f.frame(); };
        const touch = y => [{ clientY: y, clientX: 180 }];
        f.gesture({ type: 'touchstart', target, touches: touch(400) });
        f.gesture({ type: 'touchmove', target, touches: touch(370) });
        let rested = [];
        f.reading.whenResting(() => { rested.push(f.feed.scrollTop); });
        frames(8);
        assert.deepEqual([rested, nav], [[], [1]], 'the finger can pause without ending the gesture');
        target.inFeed = false;
        listeners.get('touchend')?.({ target, touches: [] }); // neither the feed nor document hears it
        if (height > 500) {
            for (const top of [100, 120, 140]) {
                f.feed.scrollTop = top; f.reading.scroll(); f.frame();
                assert.deepEqual(rested, [], 'the last scroll samples still belong to the reader');
            }
        }
        frames(20);
        assert.deepEqual([rested, f.restored(), f.frames.length], [[height > 500 ? 140 : 0], 0, 0],
            'no second gesture, forced scroll, or idle polling');
        assert.equal(listeners.size, 0, 'detached target is no longer held');
    }
});

test('a write that keeps a node keeps it, not the line it would find passing; a follower keeps the end', () => {
    // A slot 100 px taller than its record opens above the read band; the row after it stood at feed y 800.
    let top = 700, height = 1200, after = 800;
    const feed = { get scrollTop() { return top; }, set scrollTop(value) { top = Math.max(0, Math.min(value, height - 500)); },
        get scrollHeight() { return height; }, clientHeight: 500, clientWidth: 400, offsetHeight: 500,
        contains: () => true, getBoundingClientRect: () => ({ top: 0, bottom: 500, height: 500 }) };
    const kept = { isConnected: true, getBoundingClientRect: () => ({ top: after - top, bottom: after - top + 20, height: 20 }) };
    const restored = [];
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        anchors: { capture: () => ({ line: true }), serialize: () => null,
            restore: (anchor) => {
                restored.push(anchor?.line ? 'line' : anchor?.node === kept ? 'kept' : 'none');
                if (anchor?.node) feed.scrollTop += anchor.node.getBoundingClientRect().top - anchor.offset;
                return true;
            } },
        changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
    reading.stick = false;
    const open = (options) => reading.mutate(() => { height -= 100; after -= 100; return true; }, options);
    open({ keep: kept });
    assert.deepEqual([restored, top, kept.getBoundingClientRect().top], [['kept'], 600, 100], 'what follows the slot stays put');
    open({ keep: { isConnected: false } });
    assert.deepEqual(restored, ['kept', 'line'], 'a node already gone keeps nothing: the line read does');
    reading.stick = true; top = height - 500;
    open({ keep: kept });
    assert.deepEqual([restored.length, top], [2, height - 500], 'a reader following the newest message keeps the end');
});

test('keys scroll the pressed feed or its focused control even though keydown never targets the feed', t => {
    const f = fixture(t), navigation = [];
    const control = { inFeed: true, closest: selector => selector.includes('button') ? {} : null };
    const body = f.feed.ownerDocument.body;
    f.reading.bindGestures(direction => navigation.push(direction));
    f.reading.request();
    f.gesture({ type: 'keydown', key: 'PageDown', target: body }); f.frame();
    assert.equal(f.reading.pending, true, 'keys after pressing elsewhere scroll another surface');
    f.gesture({ type: 'pointerdown', target: { inFeed: true } });
    assert.equal(f.reading.pending, true, 'pressing the text being read is not navigation');
    f.gesture({ type: 'keydown', key: 'PageDown', target: body }); f.frame();
    assert.equal(f.reading.pending, false, 'nothing focused: the last pressed feed scrolls');
    f.reading.request();
    f.gesture({ type: 'keydown', key: ' ', target: control }); f.frame();
    assert.equal(f.reading.pending, true, 'Space activates a focused control');
    f.gesture({ type: 'keydown', key: 'ArrowUp', target: control }); f.frame();
    assert.equal(f.reading.pending, false, 'arrow keys on a focused control scroll its feed');
    f.reading.request();
    f.gesture({ type: 'keydown', key: 'ArrowUp', target: { inFeed: true, closest: selector => selector.includes('textarea') ? {} : null } });
    f.gesture({ type: 'pointerdown', target: {} });
    f.gesture({ type: 'keydown', key: 'PageUp', target: body }); f.frame();
    assert.equal(f.reading.pending, true, 'editable caret keys and presses outside the feed keep the bookmark');
    assert.deepEqual(navigation, [1, -1]);
});

test('a bounded box that can still move absorbs wheel, touch and keys: no follow or paging, and a saved place yields to it', t => {
    const f = fixture(t, false), navigation = [];
    f.feed.ownerDocument.defaultView = { getComputedStyle: node => ({ overflowY: node.overflowY || 'visible' }) };
    // An overflowing but unscrollable card, a bounded full body, the text read in it.
    const card = { inFeed: true, parentElement: f.feed, scrollTop: 0, scrollHeight: 900, clientHeight: 600 };
    const body = { inFeed: true, parentElement: card, overflowY: 'auto', scrollTop: 200, scrollHeight: 1000, clientHeight: 400,
        getBoundingClientRect: () => ({ top: 20 }) };
    const text = { inFeed: true, parentElement: body };
    f.reading.bindGestures(direction => navigation.push(direction));
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 560, clientHeight: 400 }); // 40px above the end
    f.ready(); f.reading.position(); f.frame(); f.frame();
    assert.equal(f.reading.approximate, true);
    const changes = f.changed();
    f.feed.scrollTop = 560;
    f.gesture({ type: 'wheel', deltaY: 1, target: text }); f.frame();
    assert.equal(f.reading.approximate, false, 'the reader moved on: the approximation notice clears');
    assert.equal(f.changed(), changes + 1);
    assert.equal(f.reading.stick, false, 'scrolling the body down 40px above the end cannot turn on following');
    // A saved place still positioning: the reader's own box scrolling supersedes it.
    f.reading.request(); f.feed.scrollTop = 560;
    f.gesture({ type: 'touchstart', touches: [{ clientY: 100 }], target: text });
    f.gesture({ type: 'pointerdown', target: text });
    assert.equal(f.reading.pending, true, 'touching or pressing the box moves nothing');
    f.gesture({ type: 'touchmove', touches: [{ clientY: 60 }], target: text });
    assert.equal(f.reading.pending, false);
    f.frame(); f.frame();
    assert.equal(f.feed.scrollTop, 560, 'a superseded restore can no longer move the reader');
    f.reading.stick = true; f.feed.scrollTop = 600;
    f.gesture({ type: 'wheel', deltaY: 1, target: text }); f.frame();
    assert.equal(f.reading.stick, true, 'reading on down a box at the live edge keeps following');
    f.gesture({ type: 'wheel', deltaY: -1, target: text }); f.frame();
    assert.equal(f.reading.stick, false, 'turning back inside the box ends following: new replies cannot move it');
    f.reading.stick = true; f.feed.scrollTop = 20; // e.g. a programmatic reveal left the flag behind
    f.gesture({ type: 'wheel', deltaY: 1, target: text }); f.frame();
    assert.equal(f.reading.stick, false, 'away from the live edge a box gesture ends a stale follow');
    f.feed.scrollTop = 20;
    f.gesture({ type: 'wheel', deltaY: -1, target: text });
    f.gesture({ type: 'touchstart', touches: [{ clientY: 100 }], target: text });
    f.gesture({ type: 'touchmove', touches: [{ clientY: 140 }], target: text }); f.frame();
    f.gesture({ type: 'pointerdown', target: text });
    f.gesture({ type: 'keydown', key: 'PageUp', target: f.feed.ownerDocument.body });
    f.gesture({ type: 'keydown', key: 'ArrowUp', target: { inFeed: true, parentElement: body, closest: () => null } }); f.frame();
    assert.deepEqual(navigation, [], 'a body that can move up never pages the archive at the feed top');
    body.scrollTop = 0;
    f.gesture({ type: 'wheel', deltaY: -1, target: text }); f.frame();
    assert.deepEqual(navigation, [-1], 'at the body edge the gesture reaches the feed');
    body.scrollTop = 600; f.feed.scrollTop = 560;
    f.gesture({ type: 'keydown', key: 'PageDown', target: f.feed.ownerDocument.body }); f.frame();
    assert.equal(f.reading.stick, true, 'the last pressed body is at its end: keys scroll the feed');
    assert.deepEqual(navigation, [-1, 1]);
});

test('a wheel burst or touch stays with the box it began on, even at that box edge', t => {
    const f = fixture(t), navigation = [];
    f.feed.ownerDocument.defaultView = { getComputedStyle: node => ({ overflowY: node.overflowY || 'visible' }) };
    const body = { inFeed: true, parentElement: f.feed, overflowY: 'auto', scrollTop: 30, scrollHeight: 1000, clientHeight: 400 };
    const text = { inFeed: true, parentElement: body };
    f.reading.bindGestures(direction => navigation.push(direction));
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 0, clientHeight: 400 }); // the feed is at its archive edge
    f.gesture({ type: 'wheel', deltaY: -1, target: text, timeStamp: 1000 }); f.frame();
    body.scrollTop = 0; // the browser moved the box to its edge
    for (const at of [1016, 1032, 1150]) { f.gesture({ type: 'wheel', deltaY: -1, target: text, timeStamp: at }); f.frame(); }
    assert.deepEqual(navigation, [], 'trailing events of one burst stay with the box: no archive page');
    f.gesture({ type: 'wheel', deltaY: -1, target: text, timeStamp: 1400 }); f.frame();
    assert.deepEqual(navigation, [-1], 'a new burst over the box at its edge reaches the feed');
    body.scrollTop = 30;
    f.gesture({ type: 'wheel', deltaY: -1, target: text, timeStamp: 1450 }); f.frame();
    assert.deepEqual(navigation, [-1, -1], 'a burst that began on the feed stays with the feed');
    f.gesture({ type: 'touchstart', touches: [{ clientY: 100 }], target: text });
    f.gesture({ type: 'touchmove', touches: [{ clientY: 120 }], target: text }); f.frame();
    body.scrollTop = 0;
    f.gesture({ type: 'touchmove', touches: [{ clientY: 160 }], target: text }); f.frame();
    assert.deepEqual(navigation, [-1, -1], 'one touch that began in the box stays with it');
    f.gesture({ type: 'touchstart', touches: [{ clientY: 100 }], target: text });
    f.gesture({ type: 'touchmove', touches: [{ clientY: 140 }], target: text }); f.frame();
    assert.deepEqual(navigation, [-1, -1, -1], 'a new touch at the box edge reaches the feed');
    // Browsers may scroll the box before reporting the wheel: the event sees the box
    // already at its edge, then the box's own scroll event tells whose gesture it was.
    body.scrollTop = 0;
    f.gesture({ type: 'wheel', deltaY: -1, target: text, timeStamp: 3000 });
    f.gesture({ type: 'scroll', target: body, timeStamp: 3004 }); f.frame();
    f.gesture({ type: 'wheel', deltaY: -1, target: text, timeStamp: 3020 }); f.frame();
    assert.deepEqual(navigation, [-1, -1, -1], 'the box scrolled for it: no archive page, and its burst stays latched');
    assert.equal(f.reading.stick, false);
    f.gesture({ type: 'wheel', deltaY: -1, target: text, timeStamp: 3500 }); f.frame();
    assert.deepEqual(navigation, [-1, -1, -1, -1], 'an older box scroll proves nothing about a new burst');
});

for (const input of ['wheel', 'touch']) {
    test(`successive ${input} gestures inside a box keep their own movement through resizes`, t => {
        const previous = globalThis.requestAnimationFrame, frames = [];
        globalThis.requestAnimationFrame = callback => frames.push(callback);
        t.after(() => { globalThis.requestAnimationFrame = previous; });
        const listeners = new Map(), navigation = [];
        const doc = { addEventListener() {}, defaultView: { getComputedStyle: () => ({ overflowY: 'auto' }) } };
        const feed = { ownerDocument: doc, clientWidth: 390, offsetWidth: 390, clientHeight: 400, scrollHeight: 1000,
            scrollTop: 600, get offsetHeight() { return this.clientHeight; },
            getBoundingClientRect() { return { top: 0, height: this.clientHeight }; },
            contains: node => node === box && box.isConnected,
            addEventListener: (type, fn) => listeners.set(type, fn) };
        let boxY = 680, lineY = 140, captures = 0, boxReads = 0;
        const gestureReads = [];
        const restored = [];
        const box = { parentElement: feed, isConnected: true, clientHeight: 200, scrollHeight: 500, scrollTop: 100,
            getBoundingClientRect() { boxReads++; return { top: boxY - feed.scrollTop }; } };
        const line = { parentElement: box, getBoundingClientRect: () => ({ top: boxY - feed.scrollTop + lineY - box.scrollTop }) };
        const anchors = {
            capture() { captures++; return { node: line, offset: line.getBoundingClientRect().top }; },
            restore(anchor) {
                if (!anchor) return false;
                restored.push(anchor.node);
                feed.scrollTop += anchor.node.getBoundingClientRect().top - anchor.offset;
                return true;
            },
        };
        const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
            anchors, changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
        reading.bindGestures(direction => navigation.push(direction));
        reading.reflow(() => {}); // pinned height-only fast path, no bookmark or transcript scan
        assert.equal(captures, 0);
        const generation = reading.generation;
        const emit = (type, extra) => listeners.get(type)({ type, target: line, ...extra });
        const readBox = (start, steps) => {
            const before = boxReads;
            if (input === 'touch') emit('touchstart', { touches: [{ clientX: 150, clientY: 100 }] });
            for (let i = 0; i < steps; i++) {
                const at = start + i * 16;
                if (input === 'touch') emit('touchmove', { timeStamp: at, touches: [{ clientX: 150, clientY: 124 + i * 24 }] });
                else emit('wheel', { timeStamp: at, deltaY: -24 });
                box.scrollTop -= 24; // browser default runs AFTER the event reaches the reading owner
                listeners.get('scroll')({ target: box, timeStamp: at + 1 });
            }
            gestureReads.push(boxReads - before);
            frames.splice(0).forEach(callback => callback());
        };
        readBox(1000, 2);
        assert.deepEqual([reading.stick, reading.generation, feed.scrollTop, navigation], [false, generation, 600, []]);
        const at = line.getBoundingClientRect().top;
        reading.reflow(() => { feed.clientHeight -= 75; boxY -= 24; });
        assert.equal(line.getBoundingClientRect().top, at, 'the same line stays put after the box moves');
        assert.equal(box.scrollTop, 52, 'the gesture still moved the inner box; the outer feed did not undo it');
        reading.scroll();    // the app's first placement arrives as a feed scroll
        reading.reflow();    // a follow-up measurement must not select an inner line
        readBox(1400, 1);
        assert.deepEqual([feed.scrollTop, box.scrollTop, line.getBoundingClientRect().top], [576, 28, at + 24]);
        if (input === 'touch') {
            // A room grows: its clamp may notify before the ResizeObserver's placement.
            Object.assign(feed, { clientHeight: 435, scrollTop: 565 });
            reading.scroll();
        }
        reading.reflow(() => { if (input === 'wheel') feed.clientHeight -= 23; boxY -= 30; });
        assert.deepEqual([feed.scrollTop, box.scrollTop, line.getBoundingClientRect().top], [546, 28, at + 24],
            'the next resize compensates only the box geometry, not the second inner move');
        // The box is the place the owner keeps (its edge, whatever moves outside it): read once when a gesture hands the
        // place to it (its offset, then its place), when a reflow settles, restores and places it, and when the feed's
        // scroll is read in a box its reflow has laid out (the room that grows for a finger is read by that reflow);
        // never per gesture event.
        assert.deepEqual([gestureReads, boxReads, captures, reading.generation, navigation],
            [[2, 0], input === 'touch' ? 11 : 12, 0, generation, []],
            'geometry is read per hand-off, restoration and placement, neither a viewport scan nor a capture per gesture event');

        reading.mutate(() => { lineY += 18; return true; });
        assert.equal(restored.at(-1), line, 'a true content write still captures and restores the exact visible line');
        assert.deepEqual([feed.scrollTop, box.scrollTop, line.getBoundingClientRect().top], [564, 28, at + 24]);
    });
}

// A card timeline the reader scrolled inside, in a feed the keyboard resizes (style.css: its max-height follows the viewport).
// The box sits 680 px down the feed; its passage line 440 px down its own content; anchors capture the passing line.
function nestedRoom(t, { updateButton = () => {} } = {}) {
    const previous = globalThis.requestAnimationFrame, frames = [];
    globalThis.requestAnimationFrame = callback => frames.push(callback);
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    const target = () => { const heard = new Map();
        return { heard, addEventListener: (type, fn) => heard.set(type, fn), removeEventListener: type => heard.delete(type) }; };
    const doc = { ...target(), body: {}, documentElement: {}, defaultView: { getComputedStyle: () => ({ overflowY: 'auto' }) } };
    const clamped = { get scrollTop() { return this.top; },
        set scrollTop(value) { this.top = Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight)); } };
    const feed = Object.defineProperties({ ...target(), ownerDocument: doc, clientWidth: 390, offsetWidth: 390, clientHeight: 400,
        scrollHeight: 3000, top: 600, get offsetHeight() { return this.clientHeight; },
        getBoundingClientRect() { return { top: 0, height: this.clientHeight }; },
        contains: node => node === feed || node === box || node === line }, Object.getOwnPropertyDescriptors(clamped));
    const place = { boxY: 680, passing: true }; // `passing: false`: the write finds no line to hold (its row is being replaced)
    const box = Object.defineProperties({ parentElement: feed, isConnected: true, clientHeight: 65, scrollHeight: 500, top: 435,
        getBoundingClientRect: () => ({ top: place.boxY - feed.scrollTop }) }, Object.getOwnPropertyDescriptors(clamped));
    const line = { parentElement: box, getBoundingClientRect: () => ({ top: place.boxY - feed.scrollTop + 440 - box.scrollTop }) };
    const anchors = { capture: () => (place.passing ? { node: line, offset: line.getBoundingClientRect().top } : null),
        restore(anchor) { if (!anchor) return false; feed.scrollTop += anchor.node.getBoundingClientRect().top - anchor.offset; return true; } };
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        anchors, changed() {}, afterWrite() {}, activity() {}, updateButton });
    reading.bindGestures(() => {});
    reading.stick = false; reading.remember(true);
    let at = 1000;
    const emit = (node, type, extra) => {
        const event = { type, target: node, timeStamp: at += 16, ...extra };
        if (node === feed || feed.contains(node)) feed.heard.get(type)?.(event);
        doc.heard.get(type)?.(event);
    };
    // The browser moves the box after the event reached the reading owner, then reports the box's scroll.
    const moveBox = by => { box.scrollTop += by; emit(box, 'scroll'); };
    const swipeBox = by => {
        emit(line, 'touchstart', { touches: [{ clientX: 150, clientY: 100 }] });
        emit(line, 'touchmove', { touches: [{ clientX: 150, clientY: 100 - by }] });
        moveBox(by);
        frames.splice(0).forEach(callback => callback());
    };
    return { reading, feed, box, line, place, emit, moveBox, swipeBox, passage: () => line.getBoundingClientRect().top };
}

test('a box grown with the viewport keeps the passage its clamped scroll would drop, and gets its scroll back', t => {
    const { reading, feed, box, moveBox, swipeBox, passage } = nestedRoom(t);
    swipeBox(-24); // the reader reads up inside the timeline
    const read = passage();
    assert.deepEqual([box.scrollTop, feed.scrollTop, read], [411, 600, 109]);
    // The keyboard goes away: the feed and the timeline grow 65 -> 132 px; the timeline's own scroll clamps 411 -> 368.
    reading.reflow(() => { feed.clientHeight += 67; box.clientHeight = 132; box.scrollTop = box.scrollTop; });
    assert.equal(box.scrollTop, 368, 'the clamp is the box\'s own geometry');
    assert.equal(passage(), read, 'the outer feed lifts the box by the clamp: the passage stays');
    assert.equal(feed.scrollTop, 643);
    moveBox(0); // the clamp's own scroll arrives after the reflow
    reading.scroll();
    reading.reflow();
    assert.deepEqual([passage(), feed.scrollTop], [read, 643], 'a follow-up measurement keeps it');
    // The keyboard rises again: the box can reach its scroll again, and is unmoved since.
    reading.reflow(() => { feed.clientHeight -= 67; box.clientHeight = 65; });
    assert.deepEqual([box.scrollTop, feed.scrollTop, passage()], [411, 600, read], 'the box and its scroll are back');
    // A reader's move after a lift starts from where the box is.
    reading.reflow(() => { feed.clientHeight += 67; box.clientHeight = 132; box.scrollTop = box.scrollTop; });
    moveBox(0);
    swipeBox(-30);
    const moved = passage();
    assert.equal(moved, read + 30);
    reading.reflow(() => { feed.clientHeight -= 30; });
    assert.deepEqual([passage(), box.scrollTop], [moved, 338], 'the inner move is the reader\'s, the outer lift stays');
});

test('a state poll while the keyboard is away keeps the box\'s own scroll and its lift for the keyboard\'s return', t => {
    const { reading, feed, box, moveBox, swipeBox, passage } = nestedRoom(t);
    swipeBox(-24);
    const read = passage();
    reading.reflow(() => { feed.clientHeight += 67; box.clientHeight = 132; box.scrollTop = box.scrollTop; });
    moveBox(0);
    reading.scroll();
    reading.mutate(() => true); // /api/state polling while the keyboard is away
    assert.deepEqual([box.scrollTop, feed.scrollTop, passage()], [368, 643, read], 'the write moves nothing');
    reading.reflow(() => { feed.clientHeight -= 67; box.clientHeight = 65; });
    assert.deepEqual([box.scrollTop, feed.scrollTop, passage()], [411, 600, read], 'the box and its scroll are back');
    assert.ok(passage() < 680 - feed.scrollTop + box.clientHeight, 'the passage is inside the box, not under its edge');
});

for (const via of ['swipe', 'scrollbar']) {
    test(`a state poll during ${via === 'swipe' ? 'a lifted swipe\'s momentum' : 'a box scrollbar drag'} keeps the box, not the passing line`, t => {
        const { reading, feed, box, emit, moveBox, swipeBox, passage } = nestedRoom(t);
        if (via === 'swipe') swipeBox(-24);
        else { emit(box, 'pointerdown'); moveBox(-24); }
        reading.mutate(() => true); // /api/state polling every few seconds, or a live frame
        moveBox(-20); // momentum, or the drag going on
        reading.mutate(() => true);
        moveBox(-20);
        if (via === 'scrollbar') emit(box, 'pointerup');
        const top = feed.scrollTop, read = passage();
        assert.equal(box.scrollTop, 371);
        reading.reflow(() => { feed.clientHeight -= 75; }); // the keyboard rises
        assert.deepEqual([feed.scrollTop, passage()], [top, read], 'the next reflow does not undo the inner movement with the feed');
        box.isConnected = false; // the card re-rendered: the ordinary capture takes over
        reading.mutate(() => true);
        reading.reflow(() => { feed.clientHeight += 75; });
        assert.equal(feed.scrollTop, top);
    });
}

// A phone room 150 px high whose reader is not following: rows 100 px apart, the last one (M) 99 px down the feed, the
// feed at its end. Anchors keep the first row in sight at its offset, as chat_render_batch.js does.
function shortRoom() {
    const feed = { clientWidth: 390, offsetWidth: 390, clientHeight: 150, scrollHeight: 3000, top: 2850,
        get scrollTop() { return this.top; },
        set scrollTop(value) { this.top = Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight)); },
        get offsetHeight() { return this.clientHeight; },
        getBoundingClientRect() { return { top: 0, bottom: this.clientHeight, height: this.clientHeight }; },
        // The owner takes geometry back by as much, as an Element does (chat_reading_position.js settle).
        scrollTo({ top }) { this.scrollTop = top; },
        contains: node => node === feed || rows.includes(node) };
    const rows = Array.from({ length: 30 }, (_, i) => ({ historyId: `chat:${i}`, parentElement: feed, isConnected: true, y: 49 + 100 * i,
        getBoundingClientRect() { const top = this.y - feed.scrollTop; return { top, bottom: top + 100, width: 390, height: 100 }; } }));
    const shown = row => { const r = row.getBoundingClientRect(); return r.bottom > 0 && r.top < feed.clientHeight; };
    const anchors = { serialize: () => null,
        capture() { const node = rows.find(shown); return node ? { node, historyId: node.historyId, offset: node.getBoundingClientRect().top } : null; },
        restore(anchor) {
            if (!anchor?.node?.isConnected) return false;
            feed.scrollTop += anchor.node.getBoundingClientRect().top - anchor.offset;
            return true;
        } };
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        anchors, changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
    reading.stick = false; reading.remember(true);
    // The keyboard goes (+) or comes (-): the room's height moves and the browser clamps the feed to its new limit.
    const room = by => { feed.clientHeight += by; feed.scrollTop = feed.scrollTop; };
    return { reading, feed, rows, room, m: () => rows.at(-1).getBoundingClientRect().top };
}

for (const order of ['clamp-scroll-first', 'reflow-first']) for (const poll of [false, true]) {
    test(`a place the feed's scroll limit keeps it from is still the place when the room comes back (${order}${poll ? ', a state poll between' : ''})`, () => {
        const { reading, room, m } = shortRoom();
        assert.equal(m(), 99);
        // The keyboard goes: the room grows 420 px and the feed, at its end, cannot keep M where it was read.
        if (order === 'clamp-scroll-first') { room(420); reading.scroll(); reading.reflow(() => {}); }
        else { reading.reflow(() => room(420)); reading.scroll(); }
        assert.equal(m(), 519, 'the taller room shows the feed\'s end: nothing more can be done');
        if (poll) reading.mutate(() => true); // /api/state while the keyboard is away
        reading.reflow(() => room(-420)); // the keyboard comes back
        assert.equal(m(), 99, 'the message is back where it was read');
        reading.scroll();
        reading.reflow(() => room(-20)); // a second line in the composer
        assert.equal(m(), 99, 'and is an ordinary place again');
    });
}

test('a reply before reflow keeps the clamp of a taller desktop window, not a keyboard or content clamp', () => {
    for (const [layout, pointer, touch, grow, keepsClamp] of [
        ['docked', 'fine', 0, 'both', true],
        ['docked', 'fine', 0, 'neither', false],
        ['stack', 'fine', 0, 'both', true],
        ['stack', 'fine', 0, 'visual', false],
        ['stack', 'coarse', 1, 'visual', false],
        ['stack', 'coarse', 1, 'both', false],
        ['docked', 'coarse', 1, 'both', false],
    ]) {
        const { reading, feed, room, m } = shortRoom();
        const view = { innerWidth: 620, innerHeight: grow === 'visual' ? 570 : 150, navigator: { maxTouchPoints: touch },
            visualViewport: { height: 150, scale: 1 } };
        feed.ownerDocument = { documentElement: { dataset: { layout, pointer } }, defaultView: view };
        reading.remember(true);
        if (grow === 'both') view.innerHeight += 420;
        if (grow !== 'neither') view.visualViewport.height += 420;
        room(420);
        assert.equal(m(), 519);
        reading.mutate(() => {
            feed.scrollHeight += 200;
            reading.replyArrived({ parentElement: feed });
            return true;
        }, { remoteContent: true });
        assert.deepEqual([m(), reading.stick], [keepsClamp ? 519 : 319, false], `${layout}/${pointer}/${touch}/${grow}`);
        if (!keepsClamp) {
            if (grow === 'both') view.innerHeight -= 420;
            if (grow !== 'neither') view.visualViewport.height -= 420;
            reading.reflow(() => room(-420));
            assert.equal(m(), 99, 'the place the room held is reachable again');
        }
    }
});

for (const axis of ['width', 'height']) for (const live of [false, true]) test(`a desktop ${axis} clamp keeps the ${live ? 'unreconciled' : 'saved'} place until an ordinary reply lands`, () => {
    const { reading, feed, rows, room, m } = shortRoom();
    if (live) for (const row of rows) {
        delete row.historyId;
        row.matches = selector => selector.startsWith('.chat-bubble:is(.user,.assistant)');
    }
    const view = { innerWidth: 620, innerHeight: 150, navigator: { maxTouchPoints: 0 },
        visualViewport: { height: 150, scale: 1 } };
    feed.ownerDocument = { documentElement: { dataset: { layout: 'stack', pointer: 'fine' } }, defaultView: view };
    reading.remember(true);
    const resize = direction => {
        if (axis === 'height') {
            view.innerHeight += 420 * direction;
            view.visualViewport.height = view.innerHeight;
            room(420 * direction);
        } else {
            view.innerWidth += 200 * direction;
            // Fewer wraps shift these rows up 200 px and the end of the feed up 240 px.
            for (const row of rows) row.y -= 200 * direction;
            feed.scrollHeight -= 240 * direction;
            feed.scrollTop = feed.scrollTop;
        }
    };
    const visibleOffset = axis === 'height' ? 519 : 139;
    resize(1); reading.scroll(); reading.reflow();
    assert.equal(m(), visibleOffset);
    reading.mutate(() => true); // an intervening state poll
    reading.mutate(() => true, { remoteContent: true }); // an update, not a new reply
    resize(-1); reading.reflow(); reading.scroll();
    assert.equal(m(), 99, 'the pre-resize row comes back before any new reply');
    resize(1); reading.reflow(); reading.scroll();
    reading.mutate(() => {
        feed.scrollHeight += 200;
        reading.replyArrived({ parentElement: feed });
        return true;
    }, { remoteContent: true });
    assert.deepEqual([m(), reading.stick], [visibleOffset, false], 'the reply leaves the visible passage in place');
});

test('a reply after a desktop resize keeps the newly shown place of the work reached from the list', t => {
    const { feed, reading, addRow, feedHeard, box, lay, read } = sizeRoom(t, { scrollTop: 2700, rows: [-300, 400] });
    const view = feed.ownerDocument.defaultView;
    Object.assign(view, { innerWidth: 1000, innerHeight: 500 });
    const card = addRow({ classes: ['chat-live-card'], y: 3300, height: 160 });
    const details = { parentElement: card, inFeed: true };
    card.contains = node => node === card || node === details;
    const at = () => card.getBoundingClientRect().top;
    // room_work.js lands first, then focuses Details without another scroll.
    reading.claim();
    feed.scrollTop += at();
    reading.stick = false;
    reading.scroll(card);
    feed.ownerDocument.activeElement = details;
    feedHeard.get('focusin')({ target: details });
    read();
    const resize = by => { view.innerHeight += by; box(by); lay(); read(); };
    assert.equal(at(), 300);
    resize(100);
    reading.mutate(() => true, { remoteContent: true });
    resize(-100);
    assert.equal(at(), 300, 'a poll leaves the original landing for the return');
    resize(100);
    assert.equal(at(), 400, 'the feed ends before the original offset');
    reading.mutate(() => {
        reading.replyArrived(addRow({ y: 3500, height: 600 }));
        feed.scrollHeight += 600;
        return true;
    }, { remoteContent: true });
    assert.deepEqual([at(), reading.stick], [400, false], 'the new reply stays below the card');
    resize(-100);
    assert.equal(at(), 340, 'the focused card still fits above the lower edge');
});

test('a held place comes back as far as each smaller room allows, follows a reply in, and yields to the reader\'s own move', () => {
    let { reading, feed, room, m } = shortRoom();
    reading.reflow(() => room(420));
    reading.scroll();
    reading.reflow(() => room(-144)); // the keyboard half way up
    assert.equal(m(), 375, 'the feed gives back what the room took, px for px');
    reading.reflow(() => room(144));
    assert.equal(m(), 519);
    // A reply arrives below while the room is tall: the feed moves toward the place with it, as a follower's would.
    reading.mutate(() => { feed.scrollHeight += 200; return true; }, { remoteContent: true });
    assert.deepEqual([m(), reading.stick], [319, false]);
    reading.reflow(() => room(-420));
    assert.equal(m(), 99);
    // The reader's own scroll while the place is out of reach is the new place.
    ({ reading, feed, room, m } = shortRoom());
    reading.reflow(() => room(420));
    reading.scroll();
    feed.scrollTop -= 100; reading.scroll(); // read 100 px back in the tall room
    assert.equal(m(), 619);
    reading.mutate(() => true);
    reading.reflow(() => room(-420));
    assert.equal(m(), 619, 'the row the reader left in sight stays; nothing pulls the old place back');
});

test('a state poll while the feed\'s limit holds a lifted box back keeps the place for the keyboard\'s return', t => {
    const { reading, feed, box, place, moveBox, swipeBox, passage } = nestedRoom(t);
    feed.scrollHeight = 1000; // the timeline is the feed's last card: the feed is at its end
    swipeBox(-24);
    const read = passage();
    assert.deepEqual([feed.scrollTop, read], [600, 109]);
    // The keyboard goes: the feed grows 67 px and clamps to 533; the box clamps 411 -> 368 and the feed cannot lift it.
    const away = () => reading.reflow(() => { feed.clientHeight += 67; feed.scrollTop = feed.scrollTop; box.clientHeight = 132; box.scrollTop = box.scrollTop; });
    const back = () => reading.reflow(() => { feed.clientHeight -= 67; box.clientHeight = 65; });
    away();
    moveBox(0);
    reading.scroll();
    assert.deepEqual([feed.scrollTop, box.scrollTop, passage()], [533, 368, read + 110], 'at the limit the passage drops by what could not be applied');
    back();
    assert.deepEqual([feed.scrollTop, box.scrollTop, passage()], [600, 411, read], 'control: without a poll it comes back');
    away();
    moveBox(0);
    reading.scroll();
    reading.mutate(() => true); // one /api/state poll while the keyboard is away
    back();
    assert.deepEqual([feed.scrollTop, box.scrollTop, passage()], [600, 411, read], 'a poll that moved nothing rebases nothing');
    // A write that does move the box on screen (a row above it re-rendered 30 px taller, no passing line to hold) moves
    // the place by that much, with the box's own scroll and the lift standing in for its clamp untouched.
    away();
    moveBox(0);
    reading.scroll();
    place.passing = false;
    reading.mutate(() => { place.boxY += 30; feed.scrollHeight += 30; return true; });
    place.passing = true;
    assert.deepEqual([feed.scrollTop, passage()], [533, read + 140], 'the write moved the box 30 px down the screen');
    back();
    assert.deepEqual([box.scrollTop, passage()], [411, read + 30], 'the returning passage is those 30 px lower, no more');
});

test('replaying a finished card never clamps the feed below the timeline passage being read', t => {
    const { reading, feed, box, swipeBox, passage } = nestedRoom(t);
    let display;
    const displayWrites = [];
    const typing = { style: { get display() { return display; }, set display(next) {
        display = next;
        displayWrites.push(next);
        feed.scrollHeight = next === 'none' ? 964 : 1000;
        feed.scrollTop = feed.scrollTop;  // layout enforces the feed's limit as the typing row changes
    } } };
    feed.ownerDocument.createElement = () => typing;
    feed.appendChild = () => {};
    const status = createChatStatus({ ws: {}, hostStart: { ready: () => true, status: () => ({}) },
        workState: () => ({ room: room('working') }), liveCardRecords: new Map([['finished', { finished: true }]]),
        pendingSubmissions: new Set(), catchingUp: () => false, isAway: () => false,
        withStableViewport: (write, options) => reading.mutate(write, options), paintRoomWork() {} });
    status.mountTyping(feed, 'chat');
    status.syncChatStatus();
    feed.scrollTop = 600;
    swipeBox(-24);
    assert.deepEqual([feed.scrollTop, box.scrollTop, passage()], [600, 411, 109]);
    assert.equal(status.typingVisible(), true, 'another turn still needs the typing fallback');
    displayWrites.length = 0;

    // Each frame of a card asks for the status once the card is drawn: no temporary hide, in a replay or live.
    status.withHistoryRoomUpdate(() => reading.mutate(() => status.syncChatStatus()));
    assert.deepEqual([feed.scrollTop, box.scrollTop, passage(), displayWrites], [600, 411, 109, []]);
    reading.mutate(() => status.syncChatStatus());
    assert.deepEqual([feed.scrollTop, box.scrollTop, passage(), displayWrites], [600, 411, 109, []]);
});

test('a shrinking terminal and initially hidden typing share the original anchor and activity sample', t => {
    let active = false;
    const samples = [];
    const { reading, feed, box, swipeBox, passage } = nestedRoom(t, { updateButton() {
        samples.push([feed.scrollHeight, feed.scrollTop]);
        active &&= !reading.nearBottom(6);
    } });
    let body = 1000, display;
    const typing = { style: { get display() { return display; }, set display(next) {
        display = next;
        feed.scrollHeight = body + (display === 'none' ? 0 : 36);
        feed.scrollTop = feed.scrollTop;
    } } };
    feed.ownerDocument.createElement = () => typing;
    feed.appendChild = () => {};
    const card = { root: { isConnected: true }, finished: false };
    let badgePaints = 0, workPaints = 0;
    const badge = new ElementStub('span');
    const words = Object.getOwnPropertyDescriptor(ElementStub.prototype, 'textContent');
    Object.defineProperty(badge, 'textContent', {
        get() { return words.get.call(this); }, set(value) { badgePaints++; words.set.call(this, value); },
    });
    const status = createChatStatus({ statusBadge: badge,
        ws: {}, hostStart: { ready: () => true, status: () => ({}) }, workState: () => ({ room: room('working') }),
        liveCardRecords: new Map([['ending', card]]), pendingSubmissions: new Set(), catchingUp: () => false,
        isAway: () => false, withStableViewport: (write, options) => reading.mutate(write, options),
        paintRoomWork: () => workPaints++ });
    status.mountTyping(feed, 'chat');
    status.syncChatStatus();
    assert.equal(badge.textContent, 'Working');
    badgePaints = workPaints = 0;
    status.syncChatStatus();
    assert.deepEqual([badgePaints, workPaints], [0, 1], 'an equal poll still refreshes work, without replacing the badge word');
    swipeBox(-24);
    assert.deepEqual([display, feed.scrollTop, box.scrollTop, passage()], ['none', 600, 411, 109]);
    samples.length = badgePaints = workPaints = 0;
    active = true;
    status.withHistoryRoomUpdate(() => status.withHistoryRoomUpdate(() => reading.mutate(() => {
        card.finished = true;
        feed.scrollHeight = body = 980;  // terminal's closing sentence is shorter
        feed.scrollTop = feed.scrollTop;  // layout enforces the temporary limit
        assert.equal(feed.scrollTop, 580);
        status.syncChatStatus();
        return true;
    })));
    assert.deepEqual([display, feed.scrollTop, box.scrollTop, passage()], ['', 600, 411, 109]);
    assert.deepEqual(samples, [[1016, 600]], 'the activity button never samples the clamped interim feed');
    assert.equal(active, true);
    assert.deepEqual([badgePaints, workPaints], [0, 1], 'nested replay still paints work once, with no unchanged badge write');
});

test('a feed scrollbar drag follows where it leaves the feed and pages nothing', t => {
    const f = fixture(t), navigation = [];
    f.reading.bindGestures(direction => navigation.push(direction));
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    f.reading.stick = true;
    f.gesture({ type: 'pointerdown', target: f.feed });
    assert.equal(f.reading.stick, false, 'taking the feed scrollbar stops following');
    for (const [top, stick] of [[590, true], [300, false], [600, true]]) {
        f.feed.scrollTop = top; f.reading.scroll();
        assert.equal(f.reading.stick, stick, `dragged to ${top}`);
    }
    f.gesture({ type: 'pointerdown', target: { inFeed: true } });
    f.feed.scrollTop = 300; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'a press on content is no drag: later scroll events do not decide following');
    f.gesture({ type: 'pointerdown', target: f.feed });
    f.reading.cancel(); f.reading.stick = false;
    f.feed.scrollTop = 600; f.reading.scroll();
    assert.equal(f.reading.stick, false, 'explicit navigation ended the drag');
    f.gesture({ type: 'pointerdown', target: f.feed });
    f.ready(); f.reading.request(); f.frame(); f.frame();
    assert.equal(f.reading.pending, false);
    f.feed.scrollTop = 600; f.reading.scroll();
    assert.equal(f.reading.stick, false, 'a restored place is no drag either');
    assert.deepEqual(navigation, [], 'a scrollbar drag reads no archive page');
});

test('a feed scrollbar drag ends with its own last scroll: later scrolls do not resume following', t => {
    const f = fixture(t);
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 600, clientHeight: 400 });
    const drag = (release, scrolls) => {
        f.reading.stick = true; f.feed.scrollTop = 100;
        f.gesture({ type: 'pointerdown', target: f.feed });
        for (const top of scrolls) { f.feed.scrollTop = top; f.reading.scroll(); }
        f.gesture({ type: release, target: {} });
        return trailing => {
            for (const top of trailing) { f.feed.scrollTop = top; f.reading.scroll(); }
            for (let i = 0; i < SETTLE_FRAMES; i++) f.frame(); // frames pass without another of the drag's scrolls
        };
    };
    // Chromium reports the release before the drag's last scroll; WebKit before any.
    for (const [release, during, after] of [['pointerup', [400], [300]], ['pointercancel', [], [300]]]) {
        drag(release, during)(after);
        assert.equal(f.reading.stick, false, `${release}: released away from the live edge`);
        f.feed.scrollTop = 580; f.reading.scroll(); // a taller viewport clamps the feed near its end
        assert.equal(f.reading.stick, false, `after ${release} a resize-driven scroll decides nothing`);
    }
    drag('pointerup', [300])([600]);
    assert.equal(f.reading.stick, true, 'the last scroll a released drag owes reaches the live edge: follow');
    drag('pointerup', [])([600]);
    assert.equal(f.reading.stick, true, 'the same when every scroll arrives after the release');
    // The resize's own reflow ends the released drag before its frames do.
    drag('pointerup', [300]);
    f.reading.reflow();
    f.feed.scrollTop = 580; f.reading.scroll();
    assert.equal(f.reading.stick, false, 'a resize after the release decides nothing');
    f.reading.stick = false; f.feed.scrollTop = 600;
    f.gesture({ type: 'pointerup', target: {} });
    assert.equal(f.reading.stick, false, 'a release without a feed drag decides nothing');
});

test('a resize clamp that reaches the feed before reflow is no part of a released drag', t => {
    const f = fixture(t);
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    f.reading.stick = true;
    // WebKit can report the drag's last scroll while the thumb is still held: none follows the release.
    f.gesture({ type: 'pointerdown', target: f.feed });
    f.feed.scrollTop = 500; f.reading.scroll();
    f.gesture({ type: 'pointerup', target: {} });
    assert.equal(f.reading.stick, false, 'released 100px above the live edge');
    // A taller window clamps the feed to its end; that scroll arrives before the resize's reflow.
    Object.assign(f.feed, { clientHeight: 550, scrollTop: 450 }); f.reading.scroll();
    assert.equal(f.reading.stick, false, 'the clamp to the end decides nothing');
    const restored = f.restored();
    f.reading.reflow();
    assert.equal(f.restored(), restored + 1, 'reflow keeps the passage instead of writing the feed to its end');
    assert.equal(f.reading.stick, false);
    // In an unchanged box the drag's own last scroll, arriving after the release, still decides.
    f.gesture({ type: 'pointerdown', target: f.feed });
    f.feed.scrollTop = 200; f.reading.scroll();
    f.gesture({ type: 'pointerup', target: {} });
    f.feed.scrollTop = 450; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'released at the live edge: follow');
});

test('a released drag decides by its last scroll when WebKit delivers them in batches after the release', t => {
    const f = fixture(t);
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    f.gesture({ type: 'pointerdown', target: f.feed });
    f.gesture({ type: 'pointerup', target: {} });
    // The drag's scrolls arrive after the release in two batches, a frame without one between them.
    f.feed.scrollTop = 450; f.reading.scroll(); f.frame(); f.frame();
    f.feed.scrollTop = 600; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'its last batch reaches the live edge: follow');
    for (let i = 0; i < SETTLE_FRAMES; i++) f.frame();
    f.feed.scrollTop = 520; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'once two frames pass without another of its scrolls, a scroll decides nothing');
});

test('the app\'s own write while a drag is released leaves following as the release decided', t => {
    // An anchor that stays put: only the browser's clamp moves the feed.
    const f = fixture(t, true, null);
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    const release = () => {
        Object.assign(f.feed, { scrollHeight: 1200, scrollTop: 100, clientHeight: 400 });
        f.gesture({ type: 'pointerdown', target: f.feed });
        f.feed.scrollTop = 720; f.reading.scroll(); // released 80px above the live edge
        f.gesture({ type: 'pointerup', target: {} });
        assert.equal(f.reading.stick, false);
    };
    // A settled Main question copy below the passage retires (chat_decision.js removeMirror): the feed
    // shrinks and the browser clamps it to its end; that clamp's scroll comes after the write.
    const retire = () => f.reading.mutate(() => {
        Object.assign(f.feed, { scrollHeight: 1000, scrollTop: Math.min(f.feed.scrollTop, 600) });
        return true;
    });
    // The retirement lands while the released drag may still owe scrolls.
    release(); retire(); f.reading.scroll();
    assert.equal(f.reading.stick, false, 'the clamp a removal causes does not turn on following');
    // The drag's last scroll came before the release, and frames passed without another: the drag has ended.
    release(); for (let i = 0; i < 5; i++) f.frame();
    retire(); f.reading.scroll();
    assert.equal(f.reading.stick, false, 'nor much later');
    // A scroll the released drag still owes moves the feed: it still decides, after the app's write too.
    release(); f.reading.mutate(() => { f.feed.scrollHeight = 1300; return true; });
    f.feed.scrollTop = 880; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'its own last scroll at the live edge: follow');
});

test('a refresh that moves nothing before a released drag\'s queued scroll leaves that scroll deciding', t => {
    const f = fixture(t, true, null);
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    f.gesture({ type: 'pointerdown', target: f.feed });
    f.gesture({ type: 'pointerup', target: {} });
    assert.equal(f.reading.stick, false, 'the release still sees the feed where the drag began');
    // WebKit moves the feed to where the drag left it before that scroll event comes; an ordinary
    // census refresh (/api/state, a write that changes nothing here) runs in between.
    f.feed.scrollTop = 600;
    f.reading.mutate(() => false);
    f.reading.scroll();
    assert.equal(f.reading.stick, true, 'released at the live edge: follow');
});

test('an animated downward key or wheel follows where its own scrolls leave the feed', t => {
    const f = fixture(t);
    const body = f.feed.ownerDocument.body;
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    f.gesture({ type: 'pointerdown', target: { inFeed: true } });
    // The engine has only begun animating End when the gesture's frame runs.
    f.gesture({ type: 'keydown', key: 'End', target: body }); f.feed.scrollTop = 150; f.frame();
    assert.equal(f.reading.stick, false, 'still moving, not yet at the live edge');
    for (const top of [400, 600]) { f.feed.scrollTop = top; f.reading.scroll(); }
    assert.equal(f.reading.stick, true, 'its last scroll reaches the live edge: follow');
    f.gesture({ type: 'wheel', deltaY: -1 }); f.feed.scrollTop = 150; f.frame();
    f.gesture({ type: 'wheel', deltaY: 1 }); f.feed.scrollTop = 320; f.frame();
    for (const top of [380, 450]) { f.feed.scrollTop = top; f.reading.scroll(); }
    for (let i = 0; i < GLIDE_FRAMES; i++) f.frame();
    assert.equal(f.reading.stick, false, 'an animation that rests short of the edge does not follow');
    f.feed.scrollTop = 600; f.reading.scroll();
    assert.equal(f.reading.stick, false, 'once it rests, a scroll alone decides nothing');
    // An animated PageDown's steps, WebKit standing still for five frames between them (its own frame, then five).
    f.gesture({ type: 'wheel', deltaY: -1 }); f.feed.scrollTop = 100; f.frame();
    f.gesture({ type: 'keydown', key: 'PageDown', target: body }); f.frame();
    for (const top of [300, 500, 594]) { f.feed.scrollTop = top; f.reading.scroll(); for (let i = 0; i < 6; i++) f.frame(); }
    assert.equal(f.reading.stick, true, 'the step that lands at the live edge after such a pause still decides');
    for (let i = 0; i < GLIDE_FRAMES; i++) f.frame();
    f.feed.scrollTop = 300; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'once it rests, a scroll decides nothing');
    f.gesture({ type: 'keydown', key: 'PageUp', target: body }); f.frame();
    f.feed.scrollTop = 600; f.reading.scroll();
    assert.equal(f.reading.stick, false, 'an upward gesture owes no scrolls that could resume following');
});

test('a settled gesture ends only the scrolls it owed, not those a newer gesture has yet to deliver', t => {
    const f = fixture(t);
    const body = f.feed.ownerDocument.body;
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    f.gesture({ type: 'pointerdown', target: { inFeed: true } });
    // PageDown ends short of the live edge; End is pressed before that settle's frames run.
    f.gesture({ type: 'keydown', key: 'PageDown', target: body }); f.frame();
    f.feed.scrollTop = 300; f.reading.scroll();
    f.gesture({ type: 'keydown', key: 'End', target: body });
    f.frame(); f.frame(); f.frame();
    // End's own scrolls arrive only now.
    for (const top of [450, 600]) { f.feed.scrollTop = top; f.reading.scroll(); }
    assert.equal(f.reading.stick, true, 'End reaches the live edge: follow');
    f.reading.mutate(() => { f.feed.scrollHeight = 1100; }, { remoteContent: true });
    assert.equal(f.feed.scrollTop, 1100, 'a new reply is followed');
    for (let i = 0; i < SETTLE_FRAMES; i++) f.frame();  // End has met the feed's end: nothing more to move
    f.feed.scrollTop = 300; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'End\'s own settle still ends what it owed');
});

test('a resize while a downward key still animates neither writes under it nor ends it; it lays out once the scrolls rest', t => {
    const f = fixture(t);
    const body = f.feed.ownerDocument.body;
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    f.gesture({ type: 'pointerdown', target: { inFeed: true } });
    // End has only begun to move the feed when an image loads; the composer grows near its end.
    f.gesture({ type: 'keydown', key: 'End', target: body }); f.feed.scrollTop = 150; f.frame();
    const restored = f.restored();
    f.reading.reflow();
    f.feed.scrollTop = 400; f.reading.scroll(); f.frame();
    f.reading.mutate(() => true, { remoteContent: true });
    assert.deepEqual([f.feed.scrollTop, f.restored()], [400, restored], 'mutate while owed neither restores nor writes scrollTop');
    f.feed.scrollTop = 580; f.reading.scroll(); f.frame();
    f.reading.reflow();
    assert.deepEqual([f.feed.scrollTop, f.restored()], [580, restored], 'nothing writes under the animated scroll: a write stops it short');
    f.feed.scrollTop = 600; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'its own last scroll still reaches the live edge: follow');
    f.feed.scrollHeight = 1040;
    for (let i = 0; i < GLIDE_FRAMES - 1; i++) f.frame();
    assert.equal(f.feed.scrollTop, 600, 'not before its frames pass without another scroll');
    f.frame();
    assert.equal(f.feed.scrollTop, 1040, 'once its scrolls rest, the resize lays out at the live edge it follows');
    f.feed.scrollTop = 300; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'the resize is no part of the gesture: a later scroll decides nothing');
    // Once the owed scrolls rest short of the live edge, the resize lays out there.
    f.gesture({ type: 'keydown', key: 'PageUp', target: body }); f.feed.scrollTop = 500; f.frame();
    f.gesture({ type: 'keydown', key: 'PageDown', target: body }); f.feed.scrollTop = 520; f.frame();
    f.feed.scrollTop = 560; f.reading.scroll();
    f.reading.reflow(); for (let i = 0; i < GLIDE_FRAMES; i++) f.frame();
    assert.equal(f.restored(), restored + 1, 'resting short of the live edge, the place is kept');
    f.feed.scrollTop = 640; f.reading.scroll();
    assert.equal(f.reading.stick, false, 'a resize-driven scroll after it decides nothing');
});

test('a resize that waited on the owed scrolls keeps where they end; at rest it keeps the place read before it', t => {
    const previous = globalThis.requestAnimationFrame, frames = [];
    globalThis.requestAnimationFrame = callback => frames.push(callback);
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    const frame = () => frames.splice(0).forEach(callback => callback());
    const heard = new Map(), listen = (type, fn) => heard.set(type, fn);
    const ownerDocument = { body: {}, documentElement: {}, addEventListener: listen, removeEventListener() {} };
    const feed = { scrollTop: 100, scrollHeight: 1000, clientHeight: 400, clientWidth: 400, ownerDocument,
        addEventListener() {}, removeEventListener() {}, contains: node => node === feed || Boolean(node?.inFeed) };
    // The anchor is the place read: restoring it puts the feed back there.
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        anchors: { capture: () => ({ top: feed.scrollTop }), restore: anchor => { feed.scrollTop = anchor.top; return true; },
            serialize: () => null }, changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
    reading.bindGestures(() => {});
    reading.remember(true);
    heard.get('pointerdown')({ type: 'pointerdown', target: { inFeed: true } });
    heard.get('keydown')({ type: 'keydown', key: 'PageDown', target: ownerDocument.body }); feed.scrollTop = 150; frame();
    feed.clientWidth = 380; reading.reflow(); // the window narrows while PageDown animates
    for (const top of [300, 450]) { feed.scrollTop = top; reading.scroll(); frame(); }
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.equal(feed.scrollTop, 450, 'not pulled back to where the resize found the reader');
    feed.clientWidth = 360; feed.scrollTop = 470; reading.scroll(); // narrowed at rest: its rewrap moved the feed
    reading.reflow();
    assert.equal(feed.scrollTop, 450, 'at rest a resize keeps the place read before it');
});

test('a turn while a swipe still owes its scrolls reads no place in rows the new width has not laid out: at rest the passage read before it is back, travel after it kept', t => {
    // A phone turned within a swipe's animation window, released or with the finger still on the glass: the resize waits
    // on the animation (reflow), so until the feed rests its rows stand where the new width wrapped them. The engine
    // pulling the feed to the nearer end a wider width leaves, a scroll that moves nothing, or a write meanwhile is no
    // move of the reader's; the animation's own travel after the turn is, either way.
    const cases = [
        // name, the finger's move (340: toward older), how far the width moves the row read, the content's new height,
        // what follows the turn, the travel after it
        ['the end a wider width brings nearer pulls the feed in', 340, -600, 1300, 'pull', 0],
        ['a scroll that moves nothing', 260, 100, 3600, 'scroll', 0],
        ['a write while the finger stays on the glass', 260, 100, 3600, 'write', 0],
        ['the animation\'s travel toward older after the pull', 340, -600, 1300, 'pull', -60],
        ['the animation\'s travel toward newer after the turn', 260, 100, 3600, 'scroll', 60],
        // The finger's move is heard before the scroll it makes, and its gesture's frame runs before that scroll's.
        ['a new drag after the pull', 340, -600, 1300, 'drag', -40],
    ];
    const rested = [], wanted = [];
    for (const [name, move, wraps, content, then, travel] of cases) {
        const { feed, row, reading, frame, finger } = growthRoom(t);
        finger('touchstart', 300); finger('touchmove', move); frame();
        feed.scrollTop += move > 300 ? -100 : 100; reading.observe(); frame();
        if (then !== 'write') finger('touchend');
        const read = row.getBoundingClientRect().top;
        feed.clientWidth = feed.offsetWidth = wraps < 0 ? 700 : 300;
        row.y += wraps; feed.scrollHeight = content;  // the engine keeps the feed within its new end
        reading.reflow();
        if (then === 'write') { reading.mutate(() => true); finger('touchend'); } else { reading.observe(); frame(); }
        if (then === 'drag') {
            finger('touchstart', 300); finger('touchmove', 340);
            feed.scrollTop += travel; frame(); reading.observe(); frame();
            finger('touchend');
        } else if (travel) { feed.scrollTop += travel; reading.observe(); frame(); }
        const travelled = row.getBoundingClientRect().top;
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        rested.push([name, row.getBoundingClientRect().top]);
        wanted.push([name, travel ? travelled : read]);
    }
    assert.deepEqual(rested, wanted, 'at rest: the passage read before the turn, or where the travel after it left it');
});

test('a step a swipe took before the turn, read only after it, moves the place read before it: no row the new width wrapped is read', t => {
    // HTML runs a resize before the scroll steps, and chat.js hears the size a frame later: the scroll of a finger's last
    // step at the old width is read once the rows are wrapped anew, before any reflow lays them out. With a resize
    // already waiting on the animation (a header resized during the swipe) or none, the passage at rest is where that
    // step left it.
    const rested = [], wanted = [];
    for (const waiting of [true, false]) {
        const { feed, row, reading, frame, finger } = growthRoom(t);
        finger('touchstart', 300); finger('touchmove', 340); frame();
        feed.scrollTop -= 100; reading.observe(); frame();
        if (waiting) reading.reflow();
        finger('touchmove', 380); frame();
        feed.scrollTop -= 39;  // the last step: its scroll is not read yet
        finger('touchend');
        const read = row.getBoundingClientRect().top;
        feed.clientWidth = feed.offsetWidth = 700;
        row.y -= 300; feed.scrollHeight = 3000;  // the rows above it wrap shorter
        reading.observe(); frame();
        reading.reflow();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        rested.push([waiting, row.getBoundingClientRect().top]);
        wanted.push([waiting, read]);
    }
    assert.deepEqual(rested, wanted, 'at rest: the passage where the step left it, in the rows of the new width');
});

// The growth room with rows drawn at `rows` (their tops in the view) and a box that can change its height, the feed kept
// within its end as an engine does; `lay`: the room's layout of the new box, the composer taking `more` px past the end.
function sizeRoom(t, { scrollTop, rows: [above, at] }) {
    const room = growthRoom(t, { scrollTop }), { feed, picture, row, reading, frame } = room;
    endKept(feed);
    feed.getBoundingClientRect = () => ({ top: 0, bottom: feed.clientHeight, left: 0, right: 400, width: 400, height: feed.clientHeight });
    picture.y = scrollTop + above; row.y = scrollTop + at;
    reading.remember(true); frame();
    return { ...room, top: () => row.getBoundingClientRect().top,
        box: (by) => { feed.clientHeight += by; feed.offsetHeight += by; },
        lay: (more = 0) => reading.reflow(() => { feed.scrollHeight += more; }),
        read: () => { reading.observe(); frame(); }, rest: () => { for (let i = 0; i < GLIDE_FRAMES; i++) frame(); } };
}

test('a keyboard that leaves while a gesture still owes its scrolls keeps the passage for its return: the end\'s pull is no step of the reader\'s, a step after it is', t => {
    // A taller box brings the feed's end nearer: the engine pulls the feed in, and the composer then takes 18 px past
    // that end. The pull's own scroll is read before the box is laid out, or after it, wherever a frame puts them, and
    // writes that change nothing here (state polls) come before and while the resize waits for the gesture to end.
    // Far from the end nothing pulls: a step the engine has scrolled and the page not heard yet stays the reader's.
    const kept = [], wanted = [];
    for (const gesture of ['wheel', 'touch', 'key']) for (const order of ['laid out first', 'read first', 'written first', 'unheard step']) for (const step of [0, -60]) {
        const { feed, reading, frame, finger, wheel, key, top, box, lay, read, rest, grow } =
            sizeRoom(t, { scrollTop: order === 'unheard step' ? 2000 : 2700, rows: [-300, 40] });
        if (gesture === 'wheel') wheel(-20);
        else if (gesture === 'key') key('PageUp');
        else { finger('touchstart', 300); finger('touchmove', 340); finger('touchend'); }
        frame();
        feed.scrollTop -= 20; read();
        if (order === 'unheard step') feed.scrollTop -= 100;
        let at = top();
        box(400);
        if (order === 'read first') read();
        if (order === 'written first') reading.mutate(() => true);
        lay(18);
        if (order !== 'read first') read();
        reading.mutate(() => true);
        if (step) { feed.scrollTop += step; read(); at = top(); }
        rest();
        box(-400); lay(-18);
        const back = top();
        grow(30); reading.mutate(() => true);  // the line itself is held, not only the feed left alone
        kept.push([gesture, order, step, back, top()]);
        wanted.push([gesture, order, step, at, at]);
    }
    assert.deepEqual(kept, wanted, 'back in its box: the passage read before the keyboard left, or where the later step left it');
});

test('a write that chose the place keeps it though a taller box still waits on a gesture: a desktop reply, a line told where to stand, Home', t => {
    // DESIGN "Resizing": a reply in a taller desktop window keeps the passage shown at its arrival; a phone's goes on to
    // the one read before.
    for (const pointer of ['fine', 'coarse']) {
        const { feed, reading, wheel, frame, top, box, lay, read, rest } = sizeRoom(t, { scrollTop: 2900, rows: [-300, 40] });
        const { documentElement, defaultView: view } = feed.ownerDocument;
        documentElement.dataset = { layout: 'docked', pointer };
        Object.assign(view, { innerWidth: 620, innerHeight: 500, visualViewport: { height: 500, scale: 1 } });
        reading.remember(true);
        wheel(-20); frame(); feed.scrollTop -= 20; read();
        const before = top();
        view.innerHeight += 165; view.visualViewport.height += 165; box(165); lay(); read();
        const shown = top();
        reading.mutate(() => { feed.scrollHeight += 200; reading.replyArrived({ parentElement: feed }); return true; },
            { remoteContent: true });
        rest();
        assert.deepEqual([shown - before, top()], [45, pointer === 'fine' ? shown : before], pointer);
    }
    const line = sizeRoom(t, { scrollTop: 1000, rows: [100, 400] });
    line.wheel(-20); line.frame(); line.feed.scrollTop -= 20; line.read();
    line.box(100); line.lay();
    line.reading.mutate(() => { line.row.height += 180; line.feed.scrollHeight += 180; return true; }, { keep: line.row, keepViewportTop: 220 });
    line.rest();
    assert.equal(line.top(), 220, 'the line opened over the composer stands where its write put it');
    const start = sizeRoom(t, { scrollTop: 600, rows: [-500, -200] });
    start.key('Home'); start.frame(); start.feed.scrollTop = 300; start.read();
    start.box(100); start.lay();
    start.feed.scrollTop = 0; start.read();
    start.reading.mutate(() => { start.picture.y += 700; start.row.y += 700; start.feed.scrollHeight += 700; return true; });
    start.rest();
    assert.equal(start.feed.scrollTop, 0, 'an older page landing as Home rests leaves the feed at its start');
    // A diagram drawn inside the message read, above the words read, while the resize waits: they stay, with a step taken
    // in the new box before it or none.
    for (const step of [0, -20]) for (const laid of [false, true]) {
        const { feed, reading, frame, wheel, tall, above, line, below } = tallRoom(t);
        feed.getBoundingClientRect = () => ({ top: 0, bottom: feed.clientHeight, left: 0, right: 400, width: 400, height: feed.clientHeight });
        const read = () => { reading.observe(); frame(); };
        wheel(-20); frame(); feed.scrollTop -= 20; read();
        feed.clientHeight += 100; feed.offsetHeight += 100;
        if (laid) reading.reflow();
        if (step) { feed.scrollTop += step; read(); }
        const at = line.getBoundingClientRect().top;
        reading.mutate(() => { above.height += 120; line.dy += 120; below.dy += 120; tall.height += 120; feed.scrollHeight += 120; return true; });
        if (!laid) reading.reflow();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.equal(line.getBoundingClientRect().top, at, `step ${step}, ${laid ? 'laid out before' : 'laid out after'} the write`);
    }
});

test('rows are lazy only while the width keeps moving; once it holds, every row is laid out and the place re-applied', t => {
    const previous = globalThis.requestAnimationFrame, frames = [];
    globalThis.requestAnimationFrame = callback => frames.push(callback);
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    const frame = () => frames.splice(0).forEach(callback => callback());
    const marks = new Set(), settled = [];
    const feed = { scrollTop: 100, scrollHeight: 1000, clientHeight: 400, clientWidth: 385, offsetWidth: 400,
        ownerDocument: {}, addEventListener() {}, removeEventListener() {}, contains: node => node === feed,
        toggleAttribute: (name, on) => { if (on) marks.add(name); else marks.delete(name); return on; },
        dispatchEvent: event => { settled.push([event.type, event.bubbles, feed.scrollTop]); return true; } };
    const width = value => Object.assign(feed, { offsetWidth: value, clientWidth: value ? value - 15 : 0 });
    // Laying the rows out again at the held width moves the passage; restoring the place puts it back.
    let restores = 0;
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        anchors: { capture: () => ({ top: 100 }), restore: anchor => { restores++; feed.scrollTop = anchor.top; return true; },
            serialize: () => null }, changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
    reading.stick = false; reading.remember(true);
    const lazy = () => marks.has('data-resizing');
    feed.clientWidth = 400; reading.reflow();
    assert.equal(lazy(), false, 'a scrollbar coming or going changes only the content width: no move');
    width(380); reading.reflow(); frame();
    assert.equal(lazy(), false, 'one move (a window jump, a layout switch) is laid out at once');
    for (let i = 0; i < 3; i++) frame();
    assert.equal(frames.length, 0, 'and nothing keeps counting after it');
    assert.deepEqual(settled, [], 'nothing was skipped, so nothing waits to be measured');
    width(360); reading.reflow(); frame();
    width(340); reading.reflow();
    assert.equal(lazy(), true, 'the width keeps moving: rows off the screen keep their size');
    for (let i = 0; i < 6; i++) frame();
    width(320); reading.reflow(); // the drag goes on: the hold starts again
    for (let i = 0; i < 11; i++) frame();
    assert.equal(lazy(), true, 'still within the hold after the last move');
    feed.scrollTop = 140; // the rows above the passage were laid out at the new width
    const before = restores;
    frame();
    assert.equal(lazy(), false, 'the width held: every row is laid out again');
    assert.deepEqual([restores - before, feed.scrollTop], [1, 100], 'and the place is re-applied in that same frame');
    assert.deepEqual(settled, [['ouro:feed-width-settled', true, 100]],
        'then the rows are announced as laid out, once, for whatever measures them (the answer folds)');
    for (let i = 0; i < 20; i++) frame();
    assert.equal(frames.length, 0, 'nothing keeps counting at rest');
    // A feed hidden and shown again at another width (another room was open) is not a move.
    width(0); reading.reflow(); frame();
    width(300); reading.reflow(); frame();
    assert.equal(lazy(), false);
    // Following the newest message, the held width lands at the new bottom.
    reading.stick = true;
    width(310); reading.reflow(); frame();
    width(320); reading.reflow();
    assert.equal(lazy(), true);
    for (let i = 0; i < 11; i++) frame();
    feed.scrollHeight = 1300;
    frame();
    assert.deepEqual([lazy(), feed.scrollTop], [false, 1300]);
});

test('reading inside a box ends what an earlier feed gesture still owes, not a scrollbar still held', t => {
    const f = fixture(t);
    f.feed.ownerDocument.defaultView = { getComputedStyle: node => ({ overflowY: node.overflowY || 'visible' }) };
    const box = { inFeed: true, parentElement: f.feed, overflowY: 'auto', scrollTop: 200, scrollHeight: 1000, clientHeight: 400 };
    const text = { inFeed: true, parentElement: box };
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    let at = 0;
    const read = ({ inBox, beforeFrame = false }) => {
        Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
        // An animated wheel down the feed has only begun to move it.
        f.gesture({ type: 'wheel', deltaY: 1, timeStamp: at += 1000 }); f.feed.scrollTop = 250;
        if (!beforeFrame) f.frame();
        const generation = f.reading.generation;
        if (inBox) f.gesture({ type: 'wheel', deltaY: -1, target: text, timeStamp: at + 500 });
        const cancelled = f.reading.generation !== generation;
        f.frame();
        f.feed.scrollTop = 600; f.reading.scroll(); // the rest of the feed's animation
        const restored = f.restored();
        f.reading.mutate(() => { f.feed.scrollHeight = 1100; }, { remoteContent: true });
        return { stick: f.reading.stick, followed: f.feed.scrollTop === 1100, kept: f.restored() > restored, cancelled };
    };
    assert.deepEqual(read({ inBox: false }), { stick: true, followed: true, kept: false, cancelled: false },
        'control: the feed gesture\'s own last scroll reaches the live edge');
    assert.deepEqual(read({ inBox: true }), { stick: false, followed: false, kept: true, cancelled: false },
        'reading up inside a box ends the feed animation\'s claim; no layout is cancelled');
    assert.deepEqual(read({ inBox: true, beforeFrame: true }), { stick: false, followed: false, kept: true, cancelled: false },
        'the same before the feed gesture\'s own frame has run');
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100 });
    f.gesture({ type: 'pointerdown', target: f.feed });
    f.feed.scrollTop = 300; f.reading.scroll();
    f.gesture({ type: 'wheel', deltaY: -1, target: text, timeStamp: at += 1000 }); f.frame();
    f.feed.scrollTop = 600; f.reading.scroll();
    assert.equal(f.reading.stick, true, 'a scrollbar still held goes on deciding where it leaves the feed');
});

test('a box gesture supersedes a ↓ still awaiting history; with nothing pending it cancels nothing', t => {
    const f = fixture(t);
    f.feed.ownerDocument.defaultView = { getComputedStyle: node => ({ overflowY: node.overflowY || 'visible' }) };
    const body = { inFeed: true, parentElement: f.feed, overflowY: 'auto', scrollTop: 200, scrollHeight: 1000, clientHeight: 400,
        getBoundingClientRect: () => ({ top: 20 }) };
    const text = { inFeed: true, parentElement: body };
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    const current = f.reading.claim(); // ↓ pressed; its latest page is still loading
    f.reading.wait(current);
    f.reading.followAfterLayout(); f.frame(); f.frame();
    assert.equal(f.feed.scrollTop, f.feed.scrollHeight, 'the retained end is already reached');
    assert.equal(current(), true);
    f.gesture({ type: 'wheel', deltaY: 1, target: text, timeStamp: 1000 }); f.frame();
    assert.equal(current(), false, 'reading on inside a box keeps the reader where they are');
    assert.equal(f.reading.returning, false, 'the pending load loses its landing too');
    assert.equal(f.reading.stick, false, 'a shared read must not follow after the pending return was cancelled');
    // With no ↓ waiting, box scrolling leaves layout already on its way alone.
    const generation = f.reading.generation;
    f.gesture({ type: 'wheel', deltaY: 1, target: text, timeStamp: 2000 }); f.frame();
    assert.equal(f.reading.generation, generation);
    // A ↓ that reached the present releases its claim: a later box gesture
    // cannot cancel a follow a sent message started.
    const done = f.reading.claim();
    f.reading.followAfterLayout(); f.frame(); f.frame();
    assert.equal(done(), true);
    f.feed.scrollTop = 100; f.reading.followAfterLayout();
    f.gesture({ type: 'wheel', deltaY: 1, target: text, timeStamp: 3000 });
    f.frame(); f.frame();
    assert.equal(f.feed.scrollTop, f.feed.scrollHeight, 'the sent message is still followed');
});

test('an unread opening still owed yields to a box gesture after its claim reached the present, and lands only its own', t => {
    const f = fixture(t);
    f.feed.ownerDocument.defaultView = { getComputedStyle: node => ({ overflowY: node.overflowY || 'visible' }) };
    const body = { inFeed: true, parentElement: f.feed, overflowY: 'auto', scrollTop: 200, scrollHeight: 1000, clientHeight: 400 };
    const text = { inFeed: true, parentElement: body };
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    f.reading.claim(true);
    const stale = f.reading.arriving;
    f.reading.claim(true);  // opened again
    const token = f.reading.arriving;
    f.reading.land(() => -50, stale);
    assert.equal(f.reading.arriving, token, 'a superseded opening spends nothing');
    f.reading.followAfterLayout(); f.frame(); f.frame();  // the opening's ↓ reached the present
    f.gesture({ type: 'wheel', deltaY: 1, target: text, timeStamp: 1000 }); f.frame();
    assert.equal(f.reading.arriving, null, 'reading inside a box ends the opening still owed');
    f.feed.scrollTop = 100; f.reading.land(() => -50, token);
    assert.equal(f.feed.scrollTop, 100, 'its later landing moves no one');
});

test('↓ is drawn busy only while its own claim waits: a gesture or newer navigation ends it, a superseded end changes nothing', t => {
    const previous = globalThis.requestAnimationFrame;
    globalThis.requestAnimationFrame = () => {};
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    let drawn = 0, live = true;
    const feed = { scrollTop: 0, scrollHeight: 1000, clientHeight: 400, clientWidth: 400, offsetWidth: 400 };
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => live, ready: () => true,
        anchors: { serialize: () => null, capture: () => null, restore: () => true },
        changed() {}, afterWrite() {}, activity() {}, updateButton() { drawn++; } });
    const first = reading.claim();
    reading.wait(first);
    assert.deepEqual([reading.returning, drawn], [true, 1], 'drawn busy at once, before any read answers');
    reading.cancel();  // the reader's own gesture
    assert.deepEqual([reading.returning, drawn], [false, 2], 'and drawn idle the moment it is superseded');
    reading.wait(first, false);
    assert.equal(drawn, 2, 'its read settling later draws nothing');
    const second = reading.claim();
    reading.wait(second);
    const third = reading.claim();  // another navigation, or ↓ pressed again as a fresh Retry
    assert.equal(reading.returning, false);
    reading.wait(third);
    reading.wait(second, false);
    assert.equal(reading.returning, true, 'an older ↓ settling leaves the newer one busy');
    reading.wait(third, false);
    assert.equal(reading.returning, false);
    const fourth = reading.claim();
    live = false;  // destroyed meanwhile
    const before = drawn;
    reading.wait(fourth);
    assert.deepEqual([reading.returning, drawn], [false, before], 'a destroyed room is never drawn busy');
});

test('saved Review readiness distinguishes pending/error from confirmed absence and trails revisions', async () => {
    const reads = [], settled = [];
    const hydrator = createReviewHydrator({
        fetchDetail: id => new Promise((resolve, reject) => reads.push({ id, resolve, reject })),
        applyDetail: () => true,
        onSettled: id => settled.push([id, hydrator.ready(id)]),
    });
    const first = hydrator.hydrate('bookmark', 'a'.repeat(64));
    const unrelated = hydrator.hydrate('unrelated');
    assert.equal(hydrator.ready('bookmark'), false);
    assert.equal(hydrator.ready('no-detail-needed'), true);
    await Promise.resolve();
    reads[0].reject(new Error('temporarily unavailable'));
    await first;
    assert.equal(hydrator.ready('bookmark'), false, 'failure preserves the bookmark for Retry');
    const retry = hydrator.hydrate('bookmark', 'a'.repeat(64));
    const trailing = hydrator.hydrate('bookmark', 'b'.repeat(64));
    await Promise.resolve();
    reads[2].resolve({});
    await retry;
    assert.equal(hydrator.ready('bookmark'), false, 'a queued necessary revision is still pending');
    reads[3].resolve(null);
    await trailing;
    assert.equal(hydrator.ready('bookmark'), true, 'successful absence permits explicit fallback');
    assert.equal(hydrator.ready('unrelated'), false, 'unrelated detail is still held');
    assert.deepEqual(settled.filter(([id]) => id === 'bookmark'), [
        ['bookmark', false], ['bookmark', false], ['bookmark', true],
    ]);
    hydrator.clear();
    reads[1].resolve({});
    await unrelated;
    assert.equal(settled.some(([id]) => id === 'unrelated'), false, 'disposed requests cannot resume positioning');
});

test('a sideways finger (the drawer, a swipe to reply) is not reading; a vertical one past the slop is', t => {
    const f = fixture(t), navigation = [];
    f.reading.bindGestures(direction => navigation.push(direction));
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 600, clientHeight: 400 });
    f.reading.stick = true;
    // 80 px sideways with a thumb's 6 px of drift: the drawer's or the row swipe's, following stays on.
    f.gesture({ type: 'touchstart', touches: [{ clientX: 40, clientY: 300 }] });
    for (const [x, y] of [[44, 302], [60, 304], [90, 306], [120, 306]]) {
        f.gesture({ type: 'touchmove', touches: [{ clientX: x, clientY: y }] }); f.frame();
    }
    assert.equal(f.reading.stick, true, 'a sideways drag keeps following the newest message');
    // Decided sideways, it stays the drawer's even if the thumb then wanders down.
    f.gesture({ type: 'touchmove', touches: [{ clientX: 130, clientY: 380 }] }); f.frame();
    assert.equal(f.reading.stick, true);
    assert.deepEqual(navigation, []);
    // The same thumb moving down the feed past the slop reads back.
    f.gesture({ type: 'touchstart', touches: [{ clientX: 200, clientY: 300 }] });
    f.gesture({ type: 'touchmove', touches: [{ clientX: 202, clientY: 306 }] }); f.frame();
    assert.equal(f.reading.stick, true, 'the drift before the axis is decided is no reading');
    f.gesture({ type: 'touchmove', touches: [{ clientX: 203, clientY: 360 }] }); f.frame();
    assert.equal(f.reading.stick, false, 'a vertical move past the slop is reading back: following ends');
    assert.deepEqual(navigation, [-1]);
});

test('a second finger makes the touch a pinch: no reading, paging or dismissal until a new one-finger touch', t => {
    const f = fixture(t), navigation = [];
    f.reading.bindGestures(direction => navigation.push(direction));
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 600, clientHeight: 400 });
    f.reading.stick = true;
    const fingers = (...points) => points.map(([clientX, clientY]) => ({ clientX, clientY }));
    // Fingers spread apart vertically: the first one moves down the feed as a reading swipe would.
    f.gesture({ type: 'touchstart', touches: fingers([200, 300]) });
    f.gesture({ type: 'touchstart', touches: fingers([200, 300], [200, 420]) });
    for (const [a, b] of [[290, 440], [270, 470], [240, 500]]) {
        f.gesture({ type: 'touchmove', touches: fingers([200, a], [200, b]) }); f.frame();
    }
    // One finger lifted: the rest of the pinch is still no reading.
    f.gesture({ type: 'touchmove', touches: fingers([200, 300]) }); f.frame();
    f.gesture({ type: 'touchmove', touches: fingers([200, 380]) }); f.frame();
    assert.equal(f.reading.stick, true, 'a pinch only magnifies: following stays');
    assert.deepEqual(navigation, []);
    // A pinch that began as a one-finger read ends that read where the second finger lands.
    f.gesture({ type: 'touchstart', touches: fingers([200, 300]) });
    f.gesture({ type: 'touchmove', touches: fingers([200, 306]) }); f.frame();
    f.gesture({ type: 'touchmove', touches: fingers([200, 360]) }); f.frame();
    assert.deepEqual(navigation, [-1], 'a new one-finger touch reads again');
    f.reading.stick = true;
    f.gesture({ type: 'touchstart', touches: fingers([200, 360], [260, 200]) });
    f.gesture({ type: 'touchmove', touches: fingers([200, 420], [260, 150]) }); f.frame();
    assert.deepEqual(navigation, [-1]);
    assert.equal(f.reading.stick, true);
});

test('a write between a feed box change and its reflow keeps a reader following the newest message', async () => {
    // A keyboard room that shrinks leaves the feed short of its newest row until the resize's reflow, a frame later. A
    // write landing in that frame (a state poll's) found the reader "away" and ended the following for good.
    const { createChatReadingPosition: create } = await import('../modules/chat_reading_position.js');
    const feed = { clientWidth: 390, offsetWidth: 390, clientHeight: 253, scrollHeight: 1000, top: 0,
        get scrollTop() { return this.top; },
        set scrollTop(value) { this.top = Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight)); } };
    const state = create({ feed, visible: () => true, alive: () => true, ready: () => true, changed() {}, afterWrite() {},
        activity() {}, updateButton() {}, anchors: { capture: () => feed.scrollTop, restore: () => true, serialize: () => null } });
    state.reflow();
    assert.deepEqual([state.stick, feed.scrollTop], [true, 747], 'the room opens following its newest message');
    feed.clientHeight = 60;  // the room shrinks: the newest row is 193 px below until the reflow
    assert.equal(state.nearBottom(), false);
    assert.equal(state.mutate(() => true), true);
    assert.equal(state.stick, true, 'the write is no reading back');
    state.reflow();
    assert.deepEqual([state.stick, feed.scrollTop], [true, 940], 'the reflow brings the newest row back');
    // In the box the last reflow placed, a reader found away from the newest row is away: a write keeps the place.
    feed.scrollTop = 300;
    state.mutate(() => true);
    assert.deepEqual([state.stick, feed.scrollTop], [false, 300]);
});

test('the scroll of a place a reflow wrote, read after the next resize, searches no rows; a reader\'s own move is still read', t => {
    // A keyboard closing makes a follower's reflow write the newest row back. That write's scroll is read on its frame,
    // and the next resize can come first (the same task): the place was then searched for in every row of a long room.
    const previous = globalThis.requestAnimationFrame, frames = [];
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    const frame = () => frames.splice(0).forEach(fn => fn());
    // A box that grows clamps the scroll position, as an engine does.
    const feed = { clientWidth: 390, offsetWidth: 390, clientHeight: 400, scrollHeight: 3000, top: 0,
        get scrollTop() { return Math.max(0, Math.min(this.top, this.scrollHeight - this.clientHeight)); },
        set scrollTop(value) { this.top = Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight)); } };
    let searches = 0;
    const state = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        changed() {}, afterWrite() {}, activity() {}, updateButton() {},
        anchors: { capture: () => { searches++; return feed.scrollTop; }, restore: top => { feed.scrollTop = top; return true; },
            serialize: () => null } });
    state.reflow(); frame(); frame();
    assert.deepEqual([state.stick, feed.scrollTop], [true, 2600], 'the room opens following its newest message');
    // The composer lets go: the room's reserves grow the feed's end, and its reflow writes the newest row back.
    state.reflow(() => { feed.scrollHeight += 56; });
    assert.equal(feed.scrollTop, 2656);
    state.observe();  // that write's scroll, read on its frame
    const searched = searches;
    feed.clientHeight = 452; state.reflow(() => {});  // before that frame the room grows
    frame(); frame();
    assert.equal(searches, searched, 'no row searched for the place of a reader following the newest message');
    assert.deepEqual([state.stick, feed.scrollTop], [true, 2604]);
    // A reader's own move before a resize's reflow is still read there: the place it reached is the one kept.
    state.cancel(); state.stick = false;  // what a gesture does: the written place is forgotten
    feed.scrollTop = 1200; state.observe();
    feed.clientHeight = 500; state.reflow(() => {});
    frame(); frame();
    assert.equal(searches > searched + 1, true, 'the reader\'s move is remembered');
    assert.deepEqual([state.stick, feed.scrollTop], [false, 1200], 'and kept through the resize');
});

for (const supersede of [false, true]) for (const readBack of [false, true]) {
    test(`a return ${supersede ? 'superseded by ↓' : 'completed'} settles its box before ${readBack ? 'focus reads back' : 'more rows arrive'}`, t => {
        const previous = globalThis.requestAnimationFrame, frames = [];
        globalThis.requestAnimationFrame = fn => frames.push(fn);
        t.after(() => { globalThis.requestAnimationFrame = previous; });
        const frame = () => frames.splice(0).forEach(fn => fn());
        const feed = { clientWidth: 390, offsetWidth: 390, clientHeight: 0, scrollHeight: 1000, top: 0,
            get scrollTop() { return this.top; },
            set scrollTop(value) { this.top = Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight)); } };
        const state = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
            changed() {}, afterWrite() {}, activity() {}, updateButton() {},
            anchors: { capture: () => feed.scrollTop, restore: top => { feed.scrollTop = top; return true; }, serialize: () => null } });
        state.request(); // resume restores a follower even before its read finishes
        feed.clientHeight = 400;
        state.reflow(); // resize arrives while that restoration owns positioning
        if (supersede) { state.claim(); state.followAfterLayout(); }
        frame(); frame();
        assert.deepEqual([state.pending, feed.scrollTop], [false, 600]);
        // Tab can scroll a focused disclosure into view without a wheel/PageUp intent.
        if (readBack) { feed.scrollTop = 300; state.scroll(); }
        state.mutate(() => { feed.scrollHeight += 100; });
        const expected = [!readBack, readBack ? 300 : 700];
        assert.deepEqual([state.stick, feed.scrollTop], expected, 'the settled box distinguishes later reading from following');
        state.reflow();
        assert.deepEqual([state.stick, feed.scrollTop], expected, 'the following reflow keeps the same place');
    });
}

test('a 300 px disappearance above the viewport during a 60 px downward scroll keeps its unapplied shift across scroll()', t => {
    const previous = globalThis.requestAnimationFrame, frames = [];
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    const frame = () => frames.splice(0).forEach(fn => fn());
    const heard = new Map(), docHeard = new Map();
    const doc = { body: {}, documentElement: {}, addEventListener: (k, fn) => docHeard.set(k, fn), removeEventListener() {} };
    const feed = { clientWidth: 400, offsetWidth: 400, clientHeight: 500, offsetHeight: 500, scrollHeight: 3000, scrollTop: 1000,
        ownerDocument: doc, addEventListener: (k, fn) => heard.set(k, fn), removeEventListener() {}, style: owedStyle(),
        getBoundingClientRect: () => ({ top: 0, bottom: 500, left: 0, right: 400, width: 400, height: 500 }),
        scrollTo({ top }) { feed.scrollTop = top; },
        contains: node => node === feed || Boolean(node?.inFeed) };
    let rowY = 1390; // starts at +390 px when scrollTop = 1000
    const row = { inFeed: true, parentElement: feed, isConnected: true, historyId: 'chat:r',
        getBoundingClientRect: () => {
            const top = rowY - feed.scrollTop + feed.style.drawn;
            return { top, bottom: top + 100, width: 400, height: 100 };
        } };
    const anchors = {
        serialize: () => null,
        capture: () => ({ node: row, historyId: row.historyId, offset: row.getBoundingClientRect().top }),
        restore: a => { if (!a?.node) return false; feed.scrollTop += a.node.getBoundingClientRect().top - a.offset; return true; },
    };
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        anchors, changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
    reading.bindGestures(() => {});
    reading.stick = false; reading.remember(true);
    docHeard.get('pointerdown')({ type: 'pointerdown', target: { inFeed: true } });
    docHeard.get('keydown')({ type: 'keydown', key: 'PageDown', target: doc.body, timeStamp: 10 });
    frame();
    // While scrolling 60 px down, 300 px disappear above the viewport; the next scroll() updates viewportAnchor.
    reading.mutate(() => { rowY -= 300; feed.scrollHeight -= 300; return true; }, { remoteContent: true });
    assert.equal(feed.scrollTop, 1000, 'scrollTop is not written mid-animation');
    assert.deepEqual([row.getBoundingClientRect().top, feed.style.drawn], [390, 300], 'the shift is drawn: the row stays where it was seen');
    feed.scrollTop = 1060;
    reading.scroll();
    assert.equal(row.getBoundingClientRect().top, 330, 'the animation\'s 60 px alone move it');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.equal(feed.scrollTop, 760);
    assert.equal(feed.style.drawn, 0, 'written once the animation rests, the drawing gone in the same task');
    assert.equal(row.getBoundingClientRect().top, 330, 'row from +390 px lands at +330 px after 60 px scroll, not +30 px');
});

test('an unchanged repaint and two frames before End delivers its first scroll do not cancel End auto-follow', t => {
    const f = fixture(t, true, null);
    const body = f.feed.ownerDocument.body;
    f.reading.bindGestures(() => {});
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 1000, scrollTop: 100, clientHeight: 400 });
    f.gesture({ type: 'pointerdown', target: { inFeed: true } });
    f.gesture({ type: 'keydown', key: 'End', target: body, timeStamp: 20 });
    // Repaint with no shift and two frames pass before the engine's first scroll event of End arrives.
    f.reading.mutate(() => true, { remoteContent: true });
    f.frame(); f.frame();
    for (const top of [350, 600]) { f.feed.scrollTop = top; f.reading.scroll(); }
    f.frame(); f.frame();
    assert.equal(f.reading.stick, true, 'End reaches the live edge with auto-follow enabled');
    f.reading.mutate(() => { f.feed.scrollHeight = 1140; return true; }, { remoteContent: true });
    const clampedGap = Math.max(0, f.feed.scrollHeight - Math.min(f.feed.scrollTop, f.feed.scrollHeight - f.feed.clientHeight) - f.feed.clientHeight);
    assert.equal(clampedGap, 0, 'next 140 px reply leaves zero gap');
});

test('scrolling a nested card timeline by 60 px after PageDown and an empty repaint or reflow leaves the outer feed at 150 px', t => {
    const previous = globalThis.requestAnimationFrame, frames = [];
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    const frame = () => frames.splice(0).forEach(fn => fn());
    const feedHeard = new Map(), docHeard = new Map();
    const doc = { body: {}, documentElement: {}, defaultView: { getComputedStyle: () => ({ overflowY: 'auto' }) },
        addEventListener: (k, fn) => docHeard.set(k, fn), removeEventListener() {} };
    const feed = { clientWidth: 400, offsetWidth: 400, clientHeight: 500, offsetHeight: 500, scrollHeight: 2000, scrollTop: 150,
        ownerDocument: doc, addEventListener: (k, fn) => feedHeard.set(k, fn), removeEventListener() {},
        getBoundingClientRect: () => ({ top: 0, bottom: 500, left: 0, right: 400, width: 400, height: 500 }),
        contains: node => node === feed || node === timeline || node === line };
    const timeline = { parentElement: feed, isConnected: true, clientHeight: 200, scrollHeight: 600, scrollTop: 0,
        getBoundingClientRect: () => ({ top: 180 - feed.scrollTop, bottom: 380 - feed.scrollTop, width: 400, height: 200 }) };
    const line = { parentElement: timeline, isConnected: true,
        getBoundingClientRect: () => ({ top: 180 - feed.scrollTop + 20 - timeline.scrollTop, width: 400, height: 40 }) };
    const anchors = {
        serialize: () => null,
        capture: () => ({ node: line, offset: line.getBoundingClientRect().top }),
        restore: a => { if (!a?.node) return false; feed.scrollTop += a.node.getBoundingClientRect().top - a.offset; return true; },
    };
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        anchors, changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
    reading.bindGestures(() => {});
    reading.stick = false; reading.remember(true);

    for (const emptyStep of [() => reading.mutate(() => false), () => reading.reflow()]) {
        feed.scrollTop = 150; timeline.scrollTop = 0; reading.remember(true);
        docHeard.get('pointerdown')({ type: 'pointerdown', target: feed });
        docHeard.get('pointerup')({ type: 'pointerup', target: feed });
        docHeard.get('pointerdown')({ type: 'pointerdown', target: { inFeed: true, parentElement: feed } });
        docHeard.get('keydown')({ type: 'keydown', key: 'PageDown', target: doc.body, timeStamp: 100 });
        emptyStep();
        // Reader scrolls the inner card timeline by 60 px.
        feedHeard.get('wheel')({ type: 'wheel', deltaY: 60, target: line, timeStamp: 116 });
        timeline.scrollTop += 60;
        feedHeard.get('scroll')({ type: 'scroll', target: timeline, timeStamp: 118 });
        frame(); frame(); frame();
        assert.equal(feed.scrollTop, 150, 'outer feed stays at 150 px instead of shifting to 90 px');
    }
});

function runGestureSeries({ kind, count, spacingMs, setupFeed, mutateAfterFirst }) {
    const previous = globalThis.requestAnimationFrame, frames = [];
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    try {
        const frame = () => frames.splice(0).forEach(fn => fn());
        const feedHeard = new Map(), docHeard = new Map();
        const doc = { body: {}, documentElement: {}, addEventListener: (k, fn) => docHeard.set(k, fn), removeEventListener() {} };
        const { feed, anchors, targetRow } = setupFeed(doc, feedHeard);
        const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
            anchors: { serialize: () => null, capture: anchors.captureVisibleTimelineAnchor, restore: anchors.restoreVisibleTimelineAnchor },
            changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
        reading.bindGestures(() => {});
        reading.stick = false; reading.remember(true);

        const queue = [];
        let touchY = 500;
        if (kind === 'touch') {
            docHeard.get('pointerdown')({ type: 'pointerdown', target: targetRow, timeStamp: 98 });
            feedHeard.get('touchstart')({ type: 'touchstart', target: targetRow, touches: [{ clientX: 200, clientY: touchY }], timeStamp: 99 });
        }
        for (let i = 0; i < count; i++) {
            const at = i * spacingMs;
            queue.push({ at, order: 1, run: () => {
                if (kind === 'wheel') {
                    feedHeard.get('wheel')({ type: 'wheel', deltaY: 60, target: targetRow, timeStamp: 100 + at });
                } else {
                    touchY -= 60;
                    feedHeard.get('touchmove')({ type: 'touchmove', target: targetRow, touches: [{ clientX: 200, clientY: touchY }], timeStamp: 100 + at });
                }
                if (i === 0) {
                    const topBeforeMutate = feed.scrollTop;
                    mutateAfterFirst(reading);
                    assert.equal(feed.scrollTop, topBeforeMutate, 'mutate does not write scrollTop mid-gesture');
                    if (kind === 'touch') docHeard.get('pointercancel')({ type: 'pointercancel', target: targetRow, timeStamp: 100 + at });
                }
            } });
            queue.push({ at: at + 32, order: 2, run: () => { feed.scrollTop += 60; reading.scroll(); } });
        }
        const lastScrollAt = (count - 1) * spacingMs + 32;
        if (kind === 'touch') queue.push({ at: lastScrollAt, order: 3, run: () => docHeard.get('pointerup')({ type: 'pointerup', target: {}, timeStamp: 100 + lastScrollAt }) });
        for (let t = 16; t <= lastScrollAt + 16 * (GLIDE_FRAMES + 1); t += 16) queue.push({ at: t, order: 0, run: frame });
        queue.sort((a, b) => (a.at - b.at) || (a.order - b.order));
        for (const item of queue) item.run();
        return feed;
    } finally {
        globalThis.requestAnimationFrame = previous;
    }
}

// The feed's inline style as the reading owner draws a take-back on it: style.css moves the feed's content in its flow
// by `--feed-owed` (`drawn`, feed px), every row and the feed's end with them.
function owedStyle(changed = () => {}) {
    const values = new Map();
    return {
        setProperty: (name, value) => { values.set(name, String(value)); changed(); },
        removeProperty: (name) => { values.delete(name); changed(); },
        getPropertyValue: (name) => values.get(name) || '',
        get drawn() { return parseFloat(values.get('--feed-owed')) || 0; },
    };
}

// A feed as an engine lays it out: what is drawn moves its rows and its end (`scrollHeight`, the content's own height
// plus `drawn`), and its scroll stays within that end, pulled in at once when the end comes nearer.
function makeSeriesDom(doc, feedHeard, { scrollTop, scrollHeight = 5000, clientHeight = 750, flowTop = null }) {
    const children = [];
    let content = scrollHeight, top = scrollTop;
    const within = () => { top = Math.max(0, Math.min(top, content + feed.style.drawn - feed.clientHeight)); };
    const feed = {
        clientWidth: 400, offsetWidth: 400, clientHeight, offsetHeight: clientHeight, children,
        get scrollHeight() { return content + feed.style.drawn; },
        set scrollHeight(value) { content = value - feed.style.drawn; within(); },
        get scrollTop() { return top; },
        set scrollTop(value) { top = value; within(); },
        style: owedStyle(() => within()),
        ownerDocument: doc, addEventListener: (k, fn) => feedHeard.set(k, fn), removeEventListener() {},
        getBoundingClientRect: () => ({ top: 0, bottom: clientHeight, left: 0, right: 400, width: 400, height: clientHeight }),
        scrollTo({ top }) { feed.scrollTop = top; },
        contains: node => node === feed || Boolean(node?.inFeed),
        querySelectorAll: () => children.filter(c => c.dataset?.historyId),
    };
    const addRow = ({ classes = ['chat-bubble'], historyId = '', y, height }) => {
        const set = new Set(classes);
        const row = {
            inFeed: true, isConnected: true, parentElement: feed, y, height,
            dataset: historyId ? { historyId } : {},
            classList: { contains: c => set.has(c) },
            getBoundingClientRect: () => {
                const top = row.y - feed.scrollTop + feed.style.drawn;
                return { top, bottom: top + row.height, left: 0, right: 400, width: 400, height: row.height };
            },
            getClientRects: () => (row.height > 0 ? [row.getBoundingClientRect()] : []),
            get offsetHeight() { return Math.round(row.height); },
            closest: sel => (sel === '[data-history-id]' && row.dataset.historyId ? row : null),
            querySelectorAll: () => [],
        };
        children.push(row);
        return row;
    };
    const anchors = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: new Map(), flowTop });
    // The engine's rubber band: the feed drawn pulled past either limit, its scrollTop outside [0, end] until the
    // spring or the next write brings it back within.
    const stretch = (value) => { top = value; };
    return { feed, anchors, addRow, stretch };
}

test('wheel series of 2 and 5 events at 16-60 ms spacing keep owedShift when 300 px disappear above the reading line', () => {
    for (const count of [2, 5]) for (const spacingMs of [16, 48, 60]) {
        let readingLine, domFeed;
        runGestureSeries({
            kind: 'wheel', count, spacingMs,
            setupFeed: (doc, feedHeard) => {
                const { feed, anchors, addRow } = makeSeriesDom(doc, feedHeard, { scrollTop: 1000, clientHeight: 500, scrollHeight: 3500 });
                domFeed = feed;
                const topRow = addRow({ historyId: 'chat:top', y: 1020, height: 120 });
                readingLine = addRow({ historyId: 'chat:read', y: 1390, height: 100 }); // +390 px before scrolling
                readingLine._topRow = topRow;
                return { feed, anchors, targetRow: readingLine };
            },
            mutateAfterFirst: reading => reading.mutate(() => {
                readingLine._topRow.y -= 300;
                readingLine.y -= 300;
                return true;
            }, { remoteContent: true }),
        });
        const expected = 390 - count * 60; // +270 px for 2 events, +90 px for 5 events
        assert.deepEqual([readingLine.getBoundingClientRect().top, domFeed.style.drawn], [expected, 0],
            `wheel count=${count} spacing=${spacingMs}ms: the line where the wheel alone moved it, nothing left drawn`);
    }
});

test('wheel series of 2 and 5 events at 16-60 ms spacing keep owedShift across a 400 px card face change', () => {
    for (const count of [2, 5]) for (const spacingMs of [16, 48, 60]) {
        let card, nextRow, lowerRow, domFeed;
        runGestureSeries({
            kind: 'wheel', count, spacingMs,
            setupFeed: (doc, feedHeard) => {
                const { feed, anchors, addRow } = makeSeriesDom(doc, feedHeard, { scrollTop: 2000, clientHeight: 750, scrollHeight: 5000 });
                domFeed = feed;
                card = addRow({ classes: ['chat-bubble', 'chat-card-bubble'], historyId: 'card:face', y: 1500, height: 650 }); // [-500..+150]
                nextRow = addRow({ historyId: 'chat:next', y: 2154, height: 120 }); // +154 px
                lowerRow = addRow({ historyId: 'chat:lower', y: 2334, height: 120 }); // +334 px
                return { feed, anchors, targetRow: nextRow };
            },
            mutateAfterFirst: reading => reading.mutate(() => {
                card.height = 250; // 400 px face shrink
                nextRow.y -= 400;
                lowerRow.y -= 400;
                domFeed.scrollHeight -= 400;
                return true;
            }, { remoteContent: true }),
        });
        assert.equal(nextRow.getBoundingClientRect().top, 154 - count * 60, `nextRow wheel count=${count} spacing=${spacingMs}ms`);
        assert.equal(lowerRow.getBoundingClientRect().top, 334 - count * 60, `lowerRow wheel count=${count} spacing=${spacingMs}ms`);
        assert.equal(domFeed.style.drawn, 0, `wheel count=${count} spacing=${spacingMs}ms: nothing left drawn`);
    }
});

test('touchmove series of 2 and 5 events at 16-60 ms spacing keep owedShift for 300 px removal and 400 px card face change', () => {
    for (const count of [2, 5]) for (const spacingMs of [16, 48, 60]) {
        let readingLine;
        runGestureSeries({
            kind: 'touch', count, spacingMs,
            setupFeed: (doc, feedHeard) => {
                const { feed, anchors, addRow } = makeSeriesDom(doc, feedHeard, { scrollTop: 1000, clientHeight: 500, scrollHeight: 3500 });
                const topRow = addRow({ historyId: 'chat:top', y: 1020, height: 120 });
                readingLine = addRow({ historyId: 'chat:read', y: 1390, height: 100 });
                readingLine._topRow = topRow;
                return { feed, anchors, targetRow: readingLine };
            },
            mutateAfterFirst: reading => reading.mutate(() => {
                readingLine._topRow.y -= 300;
                readingLine.y -= 300;
                return true;
            }, { remoteContent: true }),
        });
        assert.equal(readingLine.getBoundingClientRect().top, 390 - count * 60,
            `touch 300px removal count=${count} spacing=${spacingMs}ms`);

        let card, nextRow, lowerRow, domFeed;
        runGestureSeries({
            kind: 'touch', count, spacingMs,
            setupFeed: (doc, feedHeard) => {
                const { feed, anchors, addRow } = makeSeriesDom(doc, feedHeard, { scrollTop: 2000, clientHeight: 750, scrollHeight: 5000 });
                domFeed = feed;
                card = addRow({ classes: ['chat-bubble', 'chat-card-bubble'], historyId: 'card:face', y: 1500, height: 650 });
                nextRow = addRow({ historyId: 'chat:next', y: 2154, height: 120 });
                lowerRow = addRow({ historyId: 'chat:lower', y: 2334, height: 120 });
                return { feed, anchors, targetRow: nextRow };
            },
            mutateAfterFirst: reading => reading.mutate(() => {
                card.height = 250;
                nextRow.y -= 400;
                lowerRow.y -= 400;
                domFeed.scrollHeight -= 400;
                return true;
            }, { remoteContent: true }),
        });
        assert.equal(nextRow.getBoundingClientRect().top, 154 - count * 60,
            `touch 400px card face nextRow count=${count} spacing=${spacingMs}ms`);
        assert.equal(lowerRow.getBoundingClientRect().top, 334 - count * 60,
            `touch 400px card face lowerRow count=${count} spacing=${spacingMs}ms`);
    }
});

test('an opening\'s saved-preview follow yields to a Reply that claimed the room and left the newest message', t => {
    const f = fixture(t);
    f.reading.cancel();
    Object.assign(f.feed, { scrollHeight: 2000, scrollTop: 0, clientHeight: 400 });
    // A Reply landed here first (chat_reply.reveal): its claim, and the newest message left.
    const reply = f.reading.claim(); f.reading.stick = false;
    f.reading.followAfterLayout(true); f.frame(); f.frame();
    assert.deepEqual([f.feed.scrollTop, f.reading.stick, reply()], [0, false, true], 'the opening moves nothing of the landing');
    // With no navigation, or one that keeps following (an unread opening, claim(true)), the opening follows.
    for (const stick of [true, false]) {
        f.feed.scrollTop = 0; f.reading.cancel(); f.reading.stick = stick;
        f.reading.followAfterLayout(true); f.frame(); f.frame();
        assert.equal(f.feed.scrollTop, f.feed.scrollHeight, `no navigation in charge (stick ${stick}): the opening follows`);
    }
    f.feed.scrollTop = 0; f.reading.claim(true);
    f.reading.followAfterLayout(true); f.frame(); f.frame();
    assert.equal(f.feed.scrollTop, f.feed.scrollHeight, 'an unread opening still starts from the newest message');
    // A follow asked for (↓, a sent message) never yields.
    f.feed.scrollTop = 0; f.reading.claim(); f.reading.stick = false;
    f.reading.followAfterLayout(); f.frame(); f.frame();
    assert.equal(f.feed.scrollTop, f.feed.scrollHeight);
});

// A reader placed on one row of a feed whose own layout and parents the test moves: `anchors` counts the searches
// for the row read and records where each restore puts it.
function placedFixture(t) {
    const previous = globalThis.requestAnimationFrame;
    globalThis.requestAnimationFrame = () => 0;  // a width that moves once settles in frames this test does not run
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    const page = { offsetTop: 0, offsetParent: null }, room = { offsetTop: 0, offsetParent: page };
    const feed = { scrollTop: 400, scrollHeight: 3000, clientHeight: 500, clientWidth: 375, offsetWidth: 375, offsetTop: 0,
        offsetParent: room, get offsetHeight() { return this.clientHeight; }, contains: node => node?.parentElement === feed,
        getBoundingClientRect() { return { top: 0, bottom: this.clientHeight, height: this.clientHeight }; } };
    const row = { isConnected: true, parentElement: feed, getBoundingClientRect: () => ({ top: 100, bottom: 160, width: 300, height: 60 }) };
    let searches = 0;
    const restored = [];
    const anchors = { capture: () => { searches++; return { node: row, offset: 100, historyId: 'chat:1' }; },
        restore: anchor => { restored.push(anchor.offset); return true; }, serialize: () => null };
    const reading = createChatReadingPosition({ feed, anchors, visible: () => true, alive: () => true, ready: () => true,
        changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
    reading.stick = false; reading.remember(true);
    return { reading, feed, row, page, room, restored, searches: () => searches };
}

test('a row put back stays the row read through a passing layout; a row gone is searched again', t => {
    // A rotation: the width changes and changes back. The row read before it is the one put back after it, not a
    // fresh search of the band, which would land the way back a line off.
    const f = placedFixture(t);
    f.feed.clientWidth = f.feed.offsetWidth = 667; f.reading.reflow();
    f.feed.clientWidth = f.feed.offsetWidth = 375; f.reading.reflow();
    assert.deepEqual([f.searches(), f.restored], [1, [100, 100]], 'the same row, at its own offset, both ways');
    f.row.isConnected = false;
    f.feed.clientWidth = f.feed.offsetWidth = 667; f.reading.reflow();
    assert.equal(f.searches(), 2, 'a row no longer placed yields to a fresh search');
});

test('the feed moved by a bar entering the flow outside its own parent shifts the place; an unmoved feed does not', t => {
    const f = placedFixture(t);
    f.reading.reflow();
    assert.deepEqual(f.restored, [100], 'nothing moved: the row is put back where it was');
    f.page.offsetTop = 56;  // a Project room's bar enters the flow above the room, outside the feed's own offsetParent
    f.reading.reflow();
    assert.deepEqual(f.restored, [100, 44], 'the feed moved down 56 px, so the row goes 56 px up in it and stays on the screen');
});

test('geometry nothing waits on changes at rest: no finger, no held scrollbar, no motion either way, no place pending', t => {
    const f = fixture(t);
    f.ready(); f.reading.position(); f.frame(); f.frame();  // the opening's place is reached: nothing pending
    f.reading.bindGestures(() => {});
    const ran = [];
    let done = false;
    f.reading.whenResting(() => { ran.push('task'); return done; });  // false: it waits for the rest after
    assert.equal(f.reading.resting, true);
    f.frame(); f.frame();
    assert.deepEqual(ran, ['task'], 'at rest it runs after two quiet frames');
    // A finger on the page holds the rest, even a still one; a write meanwhile looks again and waits.
    f.gesture({ type: 'touchstart', touches: [{ clientX: 10, clientY: 100 }] });
    assert.equal(f.reading.resting, false);
    f.reading.mutate(() => true);
    for (let i = 0; i < 4; i++) f.frame();
    assert.deepEqual(ran, ['task']);
    // Lifted, the feed may still fly, up or down: each scroll keeps the rest two frames away.
    f.gesture({ type: 'touchend', touches: [] });
    assert.equal(f.reading.resting, false, 'a fling may follow the finger');
    for (let i = 0; i < 3; i++) { f.frame(); f.reading.scroll(); }
    assert.deepEqual(ran, ['task'], 'still moving');
    done = true;
    f.frame(); f.frame(); f.frame();
    assert.deepEqual([ran, f.reading.resting], [['task', 'task'], true], 'two frames without a scroll: rest, and it is done');
    f.reading.mutate(() => true); f.frame(); f.frame();
    assert.equal(ran.length, 2, 'a done task never runs again');
    // A held feed scrollbar holds it until released and quiet; so does a reader's own wheel.
    f.reading.whenResting(() => { ran.push('bar'); });
    f.gesture({ type: 'pointerdown', target: f.feed });
    assert.equal(f.reading.resting, false);
    f.frame(); f.frame();
    f.gesture({ type: 'pointerup', target: f.feed });
    assert.equal(ran.length, 2, 'released, its last scrolls may still arrive');
    f.frame(); f.frame();
    assert.deepEqual(ran.slice(2), ['bar']);
    f.feed.scrollHeight = 1000; f.feed.scrollTop = 500;
    f.reading.whenResting(() => { ran.push('wheel'); });
    f.gesture({ type: 'wheel', deltaY: -1 }); f.reading.scroll();
    assert.equal(f.reading.resting, false);
    f.frame(); f.reading.scroll(); f.frame(); f.frame();
    assert.equal(ran.length, 3, 'the wheel\'s scrolls still arrive');
    for (let i = 0; i < GLIDE_FRAMES; i++) f.frame();
    assert.deepEqual(ran.slice(3), ['wheel'], 'a trackpad\'s glide comes as a wheel: at rest once it has stood still as long as any');
    // A place still being reached holds it; a hidden room runs nothing.
    f.reading.whenResting(() => { ran.push('place'); });
    f.reading.request();
    f.frame();
    assert.equal(ran.length, 4, 'not while a place is pending');
    f.frame(); f.frame(); f.frame();
    assert.deepEqual(ran.slice(4), ['place'], 'once it is reached');
    f.reading.whenResting(() => { ran.push('hidden'); });
    f.hide();
    for (let i = 0; i < 4; i++) f.frame();
    assert.equal(ran.length, 5, 'a room away changes nothing of its geometry');
});

test('a primary button held on what the feed shows holds the rest until released or cancelled; another button does not', t => {
    const f = fixture(t);
    f.ready(); f.reading.position(); f.frame(); f.frame();
    f.reading.bindGestures(() => {});
    const ran = [], text = { inFeed: true };
    f.reading.whenResting(() => { ran.push('press'); });
    f.gesture({ type: 'pointerdown', button: 0, target: text });
    assert.equal(f.reading.resting, false, 'the mouse held on the text read (selecting it, say)');
    for (let i = 0; i < 4; i++) f.frame();
    assert.deepEqual(ran, [], 'nothing changes under it');
    f.gesture({ type: 'pointerup', button: 0, target: text });
    assert.equal(f.reading.resting, true);
    f.frame(); f.frame();
    assert.deepEqual(ran, ['press'], 'released, the next two quiet frames run it');
    f.reading.whenResting(() => { ran.push('cancelled'); });
    f.gesture({ type: 'pointerdown', button: 0, target: text });
    f.frame(); f.frame();
    f.gesture({ type: 'pointercancel', target: text });
    f.frame(); f.frame();
    assert.deepEqual(ran, ['press', 'cancelled'], 'a press the engine cancels (a drag it took over) lets it go too');
    f.reading.whenResting(() => { ran.push('menu'); });
    f.gesture({ type: 'pointerdown', button: 2, target: text });
    f.frame(); f.frame();
    assert.deepEqual(ran.at(-1), 'menu', 'another button (a context menu) holds nothing');
    f.gesture({ type: 'pointerup', button: 2, target: text });
    f.reading.whenResting(() => { ran.push('outside'); });
    f.gesture({ type: 'pointerdown', button: 0, target: {} });
    f.frame(); f.frame();
    assert.deepEqual(ran.at(-1), 'outside', 'nor does a press outside the feed');
    // Two pointers at once (a touchscreen computer): a finger that taps and lifts while the mouse stays held lets go
    // of nothing; the mouse's own release does.
    f.reading.whenResting(() => { ran.push('mouse'); });
    f.gesture({ type: 'pointerdown', button: 0, pointerId: 1, pointerType: 'mouse', target: text });
    f.gesture({ type: 'touchstart', touches: [{ clientX: 10, clientY: 100 }], target: text });
    f.gesture({ type: 'pointerdown', button: 0, pointerId: 2, pointerType: 'touch', target: text });
    f.gesture({ type: 'pointerup', button: 0, pointerId: 2, pointerType: 'touch', target: text });
    f.gesture({ type: 'touchend', touches: [], target: text });
    for (let i = 0; i < 4; i++) f.frame();
    assert.deepEqual([ran.at(-1), f.reading.resting], ['outside', false], 'the finger lifted, the mouse still holds it');
    f.gesture({ type: 'pointerup', button: 0, pointerId: 1, pointerType: 'mouse', target: text });
    f.frame(); f.frame();
    assert.equal(ran.at(-1), 'mouse', 'the mouse let go, the next quiet frames run it');
    // A press the engine turns into a native drag (a link, an image): WebKit sends dragstart and dragend but neither
    // pointerup nor pointercancel, so the drag's start lets the press go.
    f.reading.whenResting(() => { ran.push('dragged'); });
    f.gesture({ type: 'pointerdown', button: 0, pointerId: 1, pointerType: 'mouse', target: text });
    f.frame(); f.frame();
    assert.deepEqual([ran.at(-1), f.reading.resting], ['mouse', false], 'pressed on a link, it waits');
    f.gesture({ type: 'dragstart', target: text });
    f.gesture({ type: 'dragend', target: text });
    f.frame(); f.frame();
    assert.equal(ran.at(-1), 'dragged', 'the drag took the press: the next quiet frames run it');
    // A context menu takes it over the same way: a Ctrl+click on macOS WebKit sends pointerdown and contextmenu, then
    // neither pointerup, pointercancel nor dragstart.
    f.reading.whenResting(() => { ran.push('ctrl-click'); });
    f.gesture({ type: 'pointerdown', button: 0, ctrlKey: true, pointerId: 1, pointerType: 'mouse', target: text });
    f.frame(); f.frame();
    assert.deepEqual([ran.at(-1), f.reading.resting], ['dragged', false], 'a Ctrl+click holds it as any primary press');
    f.gesture({ type: 'contextmenu', button: 0, ctrlKey: true, pointerId: 1, pointerType: 'mouse', target: text });
    f.frame(); f.frame();
    assert.deepEqual([ran.at(-1), f.reading.resting], ['ctrl-click', true], 'the menu took the press: the next quiet frames run it');
});

test('a node changes unseen only when nothing of it shows in the read band and its change moves no line that does', () => {
    const feed = { scrollTop: 1000, scrollHeight: 3000, clientHeight: 600, clientWidth: 400, offsetHeight: 600,
        contains: () => true, getBoundingClientRect: () => ({ top: 0, bottom: 600, height: 600 }) };
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        anchors: { capture: () => null, restore: () => true, serialize: () => null },
        changed() {}, afterWrite() {}, activity() {}, updateButton() {}, band: () => ({ top: 60, bottom: 480 }) });
    const at = (top, height) => ({ isConnected: true, getBoundingClientRect: () => ({ top, bottom: top + height, height }) });
    assert.equal(reading.unseen(at(100, 200)), false, 'in the read band it shows');
    assert.equal(reading.unseen(at(-300, 380)), false, 'one line of it in the band is enough');
    assert.equal(reading.unseen(at(-300, 340)), 'above', 'above the band a write keeps what follows it');
    assert.equal(reading.unseen(at(500, 300)), 'below', 'below the band (the composer\'s part included) with feed below it to spare');
    feed.scrollTop = 2400;  // the feed's end: the last 300 px going would pull every line down
    assert.equal(reading.unseen(at(500, 300)), false);
    assert.equal(reading.unseen(at(-300, 340)), 'above');
    // Above, the feed must scroll back by as much: near its top it cannot, and every line would drop.
    feed.scrollTop = 290;
    assert.equal(reading.unseen(at(-50, 100), 300), false, 'a 300 px change with 290 px of feed above the view');
    assert.equal(reading.unseen(at(-50, 100), 290), 'above');
    assert.equal(reading.unseen({ isConnected: false }), true, 'a node already gone');
    // Its share of the flow is what goes: the 14 px gap to the row after it too (read from where that row starts,
    // never a number). 307 px of feed below would let 300 go, not 314.
    const row = (top, height) => ({ ...at(top, height), getClientRects: () => [{}] });
    const last = row(500, 300), before = row(300, 186), tucked = { getClientRects: () => [] };
    Object.assign(last, { previousElementSibling: tucked });
    Object.assign(tucked, { previousElementSibling: before });
    feed.scrollTop = 2093;
    assert.equal(reading.unseen(last), false, 'the last row takes the gap above it with it');
    feed.scrollTop = 2086;
    assert.equal(reading.unseen(last), 'below');
    const middle = row(500, 300), after = row(814, 120);
    middle.nextElementSibling = after;
    feed.scrollTop = 2093;
    assert.equal(reading.unseen(middle), false, 'a row between others takes the gap after it');
    feed.scrollTop = 2086;
    assert.equal(reading.unseen(middle), 'below');
    assert.equal(reading.unseen(middle, 280), 'below', 'or the extent its owner names');
});

// The feed window's observers as a test delivers them by hand (`resized`: the ResizeObservers' targets after a layout,
// every one or `only` those whose size changed, as an engine reports them; `listed`: a box put in or taken out, to
// every MutationObserver of a list; `attributed`: an attribute set or removed, to those observing it), with what each
// one hears.
function observersFor(defaultView) {
    const sizes = [], lists = [], boxes = new Set();
    let handed = 0;
    defaultView.ResizeObserver = class { constructor(fn) { this.fn = fn; this.targets = new Set(); sizes.push(this); }
        observe(target, options) { handed++; this.targets.add(target); boxes.add(options?.box); }
        unobserve(target) { this.targets.delete(target); } disconnect() { this.targets.clear(); } };
    defaultView.MutationObserver = class { constructor(fn) { this.fn = fn; this.targets = new Map(); lists.push(this); }
        observe(target, options = {}) { this.targets.set(target, options); } disconnect() { this.targets.clear(); } };
    const observing = (o, wants) => [...o.targets].some(([node, options]) => wants(node, options));
    return {
        heard: () => new Set(sizes.flatMap(o => [...o.targets])),
        boxes: () => [...boxes],  // the box each target was observed by (`options.box`)
        handed: () => handed,  // how many times a target was handed to an observer
        resized: (only = null) => sizes.filter(o => o.targets.size).forEach(o => {
            const reported = [...o.targets].filter(target => !only || only.includes(target));
            if (reported.length) o.fn(reported.map(target => ({ target })));
        }),
        // As `resized`, each entry with its border box to the fraction, as every engine reports it.
        sized: (only = null) => sizes.filter(o => o.targets.size).forEach(o => {
            const reported = [...o.targets].filter(target => !only || only.includes(target));
            if (reported.length) o.fn(reported.map(target => ({ target, borderBoxSize: [{ blockSize: target.height }] })));
        }),
        listed: () => lists.filter(o => observing(o, (node, options) => options.childList)).forEach(o => o.fn([{ type: 'childList' }])),
        attributed: (target, name) => lists.filter(o => observing(o, (node, options) => options.attributes
            && (node === target || (options.subtree && node.contains?.(target)))
            && (!options.attributeFilter || options.attributeFilter.includes(name))))
            .forEach(o => o.fn([{ type: 'attributes', target, attributeName: name }])),
    };
}

// A room whose geometry the test moves by hand, as the feed's engine leaves it: style.css turns the engine's scroll
// anchoring off on the feed, so nothing but the reading owner keeps the place. `view` is the feed's window (`anchoring`:
// what it reports it supports and the feed's computed overflow-anchor, which the owner leans on nowhere), `writes` every
// take-back's scrollTo, by how much; `observers`: the window has ResizeObserver and MutationObserver, delivered by the test (observersFor);
// `measured`: the bookmark is handed the reading owner's measure, as chat.js hands it.
function growthRoom(t, { anchoring = 'none', scrollTop = 1000, afterScroll = () => {}, observers = false,
    measured = true, band = undefined, wakeRow, alive = () => true, menuAnchor } = {}) {
    let shown = true;
    const previous = globalThis.requestAnimationFrame, frames = [];
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    const feedHeard = new Map(), docHeard = new Map();
    const defaultView = anchoring === 'unsupported' ? { CSS: { supports: () => false } }
        : { CSS: { supports: (property, value) => (property === 'overflow-anchor' && value === 'auto')
                || property === 'selector(:has(*))' },
            getComputedStyle: () => ({ overflowAnchor: anchoring === 'auto' ? 'auto' : 'none' }) };
    const heard = observers ? observersFor(defaultView) : null;
    const doc = { body: {}, documentElement: {}, defaultView, addEventListener: (k, fn) => docHeard.set(k, fn), removeEventListener() {} };
    // The bookmark measures rows as the reading owner does (chat.js hands it the same `flowTop`).
    const { feed, anchors, addRow, stretch } = makeSeriesDom(doc, feedHeard, { scrollTop, clientHeight: 500, scrollHeight: 3500,
        flowTop: measured ? (node) => reading.flowTop(node) : null });
    const picture = addRow({ historyId: 'chat:photo', y: scrollTop - 300, height: 58 });
    const row = addRow({ historyId: 'chat:read', y: scrollTop + 390, height: 100 });
    const writes = [], to = feed.scrollTo, searched = { count: 0 };
    feed.scrollTo = ({ top }) => { writes.push(top - feed.scrollTop); to({ top }); };
    const reading = createChatReadingPosition({ feed, visible: () => shown, alive, wakeRow, menuAnchor, ready: () => true,
        anchors: { serialize: () => null, restore: anchors.restoreVisibleTimelineAnchor,
            capture: (...args) => { searched.count++; return anchors.captureVisibleTimelineAnchor(...args); } },
        changed() {}, afterWrite() {}, activity() {}, updateButton() {}, afterScroll, ...(band ? { band } : {}) });
    reading.bindGestures(() => {});
    reading.stick = false; reading.remember(true);
    const frame = () => frames.splice(0).forEach(fn => fn());
    frame();
    // The picture above the passage gets its bytes: everything after it moves down by its growth.
    const grow = by => { picture.height += by; row.y += by; feed.scrollHeight += by; };
    return { feed, row, picture, reading, writes, frame, grow, frames, feedHeard, docHeard, heard, addRow, anchors, searched,
        stretch,
        show: (value) => { shown = value; },  // the room shown or not (another room or page in front of it)
        // A finger on the row read at `y`, as the document and the feed hear it; `touchend` lifts it.
        finger: (type, y) => {
            const event = { type, target: row, timeStamp: 100, touches: type === 'touchend' ? [] : [{ clientX: 150, clientY: y }] };
            if (type !== 'touchmove') docHeard.get(type)(event);
            if (type !== 'touchend') feedHeard.get(type)(event);
        },
        // A margin above the passage: it moves down, no box changing size (out of the contract, never heard).
        margin: by => { row.y += by; feed.scrollHeight += by; },
        wheel: deltaY => feedHeard.get('wheel')({ type: 'wheel', deltaY, target: row, timeStamp: 100 }),
        // A key with nothing focused scrolls the box last pressed: the row read.
        key: name => {
            docHeard.get('pointerdown')({ type: 'pointerdown', target: row, button: 0, pointerType: 'mouse', pointerId: 1 });
            docHeard.get('pointerup')({ type: 'pointerup', target: row, pointerId: 1 });
            docHeard.get('keydown')({ type: 'keydown', key: name, target: doc.body, timeStamp: 100 });
        } };
}

test('the feed\'s own scroll event reads no layout: its frame reads the place once, then the room\'s other readers', t => {
    const seen = [];
    const room = growthRoom(t, { afterScroll: () => seen.push(room.reading.top) });
    const { feed, row, reading, frame } = room;
    // Every layout read of the feed and the row read while `on`: a box, a size, a scroll position.
    const reads = { on: false, names: [] };
    for (const key of ['scrollTop', 'scrollHeight', 'clientHeight', 'clientWidth', 'offsetHeight', 'offsetWidth']) {
        let value = feed[key];
        Object.defineProperty(feed, key, { configurable: true,
            get() { if (reads.on) reads.names.push(key); return value; }, set(next) { value = next; } });
    }
    for (const node of [feed, row]) {
        const rect = node.getBoundingClientRect;
        node.getBoundingClientRect = () => { if (reads.on) reads.names.push('getBoundingClientRect'); return rect(); };
    }
    // Three scroll events before a frame (a wheel's steps): each only notes the move, whatever moved meanwhile.
    for (let step = 0; step < 3; step++) {
        feed.scrollTop += 20;
        if (step === 1) room.grow(150);
        reads.on = true; reading.observe(); reads.on = false;
    }
    assert.deepEqual(reads.names, [], 'nothing laid out inside the scroll event');
    assert.deepEqual(seen, [], 'nothing read before its frame');
    reads.on = true; frame(); reads.on = false;
    assert.ok(reads.names.length > 0, 'the frame reads the place');
    assert.deepEqual(seen, [1210], 'one read for the frame\'s three scrolls, then the others see the place it read');
    assert.equal(row.getBoundingClientRect().top, 330, 'and the growth was taken back by as much: the wheel moved 60 px');
});

test('growth above the passage is the owner\'s to take back by as much, once, whatever the engine reports of its own anchoring', t => {
    // One owner (style.css: the feed's overflow-anchor is none): an engine reporting anchoring, or none, or without the
    // property, leaves the take-back to the owner alike; nothing waits on the engine, at the feed's top or below it.
    for (const anchoring of ['auto', 'none', 'unsupported']) for (const scrollTop of [1000, 0]) {
        const { row, reading, writes, frame, grow, feed, wheel } = growthRoom(t, { anchoring, scrollTop });
        const name = `${anchoring} at ${scrollTop}`, at = row.getBoundingClientRect().top;
        // An upward wheel step and, before its scroll event is read, a picture above grows by 150 px.
        if (scrollTop) { wheel(-20); frame(); feed.scrollTop -= 20; }
        grow(150);
        reading.observe(); frame(); frame();
        assert.deepEqual([writes, feed.style.drawn], scrollTop ? [[], -150] : [[150], 0], `${name}: drawn under the wheel, written at rest`);
        assert.equal(row.getBoundingClientRect().top, at + (scrollTop ? 20 : 0), `${name}: the row read moved by the wheel alone`);
        // Read again with nothing grown: nothing more to take back.
        if (scrollTop) feed.scrollTop -= 20;
        reading.observe(); frame(); frame();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([writes, feed.style.drawn], [[150], 0], `${name}: one write, by the growth, taken back once`);
        assert.equal(row.getBoundingClientRect().top, at + (scrollTop ? 40 : 0), `${name}: written, nothing moved`);
    }
});

test('growth under a downward animation, a key\'s or a wheel\'s, is drawn back at once and written once it ends, a load\'s reflow meanwhile included', t => {
    // The picture loads with the first of three animated steps (a scroll read notices it), or after the last step's read,
    // when only the load's reflow on the next frame (chat.js) notices it. A key's animation stops short at a write (WebKit's
    // PageDown): the take-back is drawn on the rows in the frame that finds it, the reflow waits
    // for the animation, and once it rests the drawing is written into the scroll in one task, nothing moving on screen.
    // A wheel is no other: a trackpad's glide comes as its steps, and WebKit left a blank band where a write crossed one.
    for (const input of ['PageDown', 'wheel']) for (const loadAfter of [1, 3]) {
        const { row, reading, writes, frame, grow, feed, wheel, key, feedHeard, frames } = growthRoom(t);
        const name = `${input} ${loadAfter}`;
        if (input === 'wheel') wheel(20); else key(input);
        frame();
        for (let step = 1; step <= 3; step++) {
            feed.scrollTop += 20;
            if (step === 1 && loadAfter === 1) { grow(150); frames.push(() => reading.reflow()); }
            reading.observe(); frame();
            if (step === 1 && loadAfter === 1) {
                assert.equal(row.getBoundingClientRect().top, 370, `${name}: in its frame the row read is where the step alone moved it`);
            }
        }
        if (loadAfter === 3) { grow(150); frames.push(() => reading.reflow()); frame(); }
        assert.deepEqual([writes, feed.style.drawn], [[], -150], `${name}: under the animation`);
        assert.equal(row.getBoundingClientRect().top, 330, `${name}: the row read where the 60 px scrolled alone moved it`);
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([writes, feed.style.drawn], [[150], 0], `${name}: the growth is put back once, by as much`);
        assert.equal(row.getBoundingClientRect().top, 330, `${name}: the row read moved by the 60 px scrolled alone`);
    }
});

test('an animation run on to the feed\'s end over growth drawn above meets the end it shows: written whole once it rests, nothing settles', t => {
    // What is drawn moves the feed's content in its flow, its end with it (style.css): a key's page or a fling that runs on
    // to the end while a picture above grew stops at the end it shows, no room below the last row, and once it rests the
    // whole take-back is written, the rows where they were seen.
    const { row, reading, frame, grow, feed, key, feedHeard, writes } = growthRoom(t, { scrollTop: 2900 });
    key('PageDown'); frame();
    feed.scrollTop += 20; grow(150); reading.observe(); frame();
    assert.deepEqual([writes, feed.style.drawn, feed.scrollHeight, row.getBoundingClientRect().top], [[], -150, 3500, 370],
        'drawn under the key: the end where it was, the row read where the step alone moved it');
    for (const step of [40, 40, 40]) { feed.scrollTop += step; reading.observe(); frame(); }
    assert.deepEqual([feed.scrollTop, row.getBoundingClientRect().top], [3000, 290], 'run on to the end it shows');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([writes, feed.style.drawn, feed.scrollTop, row.getBoundingClientRect().top], [[150], 0, 3150, 290],
        'written whole once it rests: nothing moved, nothing settles');
});

test('a part above shrinking under an animation near the feed\'s end: the end\'s own pull counts once, when drawn and when written', t => {
    // The shrink brings the end nearer, which pulls the scroll in before anything reads it: that much of the line's move is
    // taken back by the pull, the rest drawn, the end going back with the content. Run on to that end, the content put back
    // once it rests brings the end nearer again, and its pull is the write: none is written over it.
    const room = clampRoom(t, { gap: 100 }), { reading, writes, heard, frame, feed, key, feedHeard } = room;
    const seen = room.top();
    key('PageDown'); frame();
    feed.scrollTop += 20; reading.observe(); frame();
    room.shrink(300); heard.resized();  // pulled in by 220 of it
    assert.deepEqual([writes, feed.style.drawn, feed.scrollTop, room.top()], [[], 80, 2700, seen - 20],
        'the pull taken, the rest drawn: the row read where the step left it');
    for (const step of [40, 40, 40]) { feed.scrollTop += step; reading.observe(); frame(); }
    assert.deepEqual([feed.scrollTop, room.top()], [2780, seen - 100], 'run on to the end it shows');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([writes, feed.style.drawn, feed.scrollTop, room.top()], [[], 0, 2700, seen - 100],
        'put back: the end\'s pull alone, nothing written over it, nothing moved');
});

test('the feed\'s end coming nearer under an animation moves the line as at rest: nothing is drawn past the end', t => {
    // Under a key's page up a card above the line shrinks by 50 and what lies below it by 200, in one layout: the end
    // pulls the scroll in by 130 before anything reads it, the line comes down by 80 more than the card took (no feed
    // shows past its end), and the end holds it below its place (heldByLimit), as under a write; room below gives it
    // back. Drawn, the content moved would pull the end in again, frame after frame.
    const room = clampRoom(t, { gap: 100 }), { reading, writes, heard, frame, feed, key, feedHeard, row, picture } = room;
    const last = room.addRow({ historyId: 'chat:last', y: row.y + 150, height: 300 });
    reading.observe(); frame(); frame();
    const seen = room.top();
    key('PageUp'); frame();
    feed.scrollTop -= 20; reading.observe(); frame();
    picture.height -= 50; row.y -= 50; last.y -= 50; last.height -= 200; feed.scrollHeight -= 250; heard.resized();
    assert.deepEqual([writes, feed.style.drawn, feed.scrollTop, room.top()], [[], 0, 2750, seen + 100],
        'nothing drawn: the line where the end put it, the scroll where the end pulled it');
    for (let i = 0; i < 4; i++) { reading.observe(); frame(); }
    assert.deepEqual([writes, feed.style.drawn, feed.scrollTop, room.top()], [[], 0, 2750, seen + 100], 'nor in later frames');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([writes, feed.style.drawn, feed.scrollTop, room.top()], [[], 0, 2750, seen + 100], 'nor at rest');
    last.height += 200; feed.scrollHeight += 200; heard.resized([last]);
    assert.deepEqual([writes, room.top()], [[80], seen + 20], 'room below gives the line back to where the step left it');
});

test('a part above shrinking by more than lies above the view under an animation is drawn no further than the top: the line moves as at rest', t => {
    // Near the feed's top a key's page up, and a part above the line loses more than the feed can scroll above the view:
    // as a write at rest, the take-back reaches the top and no further (drawn past it, room would show above the first
    // row), the line moving up by what the top cannot take.
    // The part ends above the read band (its top 60 px below the feed's), so it is not the line.
    const { row, picture, reading, frame, feed, key, writes } = growthRoom(t, { scrollTop: 100,
        band: () => ({ top: 60, bottom: 480 }) });
    picture.y = 40; picture.height = 100;
    key('PageUp'); frame();
    feed.scrollTop -= 20; reading.observe(); frame();
    const seen = row.getBoundingClientRect().top;
    picture.height -= 90; row.y -= 90; feed.scrollHeight -= 90; reading.observe(); frame();
    assert.deepEqual([writes, feed.style.drawn, feed.scrollTop, row.getBoundingClientRect().top], [[], 80, 80, seen - 10],
        'drawn by what lay above the view: the line up by the rest');
});

test('a row only its padding brings across the band\'s top is no line: what grows at its end is taken back for the row after it', t => {
    // The band's top falls in the bottom padding of the row above the one read, its words and time ending above it: the
    // reader sees nothing of it there, and the first thing shown is the row after it. A block put in at the end of the
    // padded row's words moves that row down: taken back, as for any growth above the line, heard or written by the
    // app.
    for (const how of ['heard', 'written']) {
        const { feed, row, reading, frame, writes, addRow } = growthRoom(t, { band: () => ({ top: 60, bottom: 480 }) });
        const view = feed.ownerDocument.defaultView, styleOf = view.getComputedStyle;
        view.getComputedStyle = (box) => ({ ...styleOf(box), paddingBottom: `${box.pad || 0}px` });
        const up = addRow({ historyId: 'chat:up', y: 900, height: 166 }), next = addRow({ historyId: 'chat:next', y: 1080, height: 200 });
        up.pad = 12;  // its words end at 54, the band's top is at 60
        feed.children.sort((a, b) => a.y - b.y);
        reading.remember(true); frame();
        const block = () => { up.height += 150; next.y += 150; row.y += 150; feed.scrollHeight += 150; return true; };
        if (how === 'heard') { block(); reading.observe(); frame(); } else reading.mutate(block);
        assert.equal(next.getBoundingClientRect().top, 80, `${how}: the row shown first stays where it was`);
        if (how === 'heard') assert.deepEqual(writes, [150], 'by one take-back');
    }
});

test('room drawn above the first row is let go as a key\'s page runs up into it: the rows rest at the top, nothing moves at rest', t => {
    // A part above the line shrinks by 60 under a key's page up: drawn, the line stays. The page runs on up past where
    // the content now begins: no frame read shows room above the first row, the rows resting at the top as under a
    // written scroll, and the rest has nothing left to move (pay).
    const { row, picture, reading, frame, feed, key, feedHeard, writes } = growthRoom(t, { scrollTop: 400 });
    picture.y = 0; picture.height = 100;
    key('PageUp'); frame();
    feed.scrollTop -= 20; reading.observe(); frame();
    const seen = row.getBoundingClientRect().top;
    picture.height -= 60; row.y -= 60; feed.scrollHeight -= 60; reading.observe(); frame();
    assert.deepEqual([writes, feed.style.drawn, row.getBoundingClientRect().top], [[], 60, seen], 'drawn: the line stays');
    const room = [], tops = [];
    for (const step of [150, 150, 60, 40]) {
        feed.scrollTop -= step; reading.observe(); frame();
        room.push(Math.max(0, feed.style.drawn - feed.scrollTop)); tops.push(row.getBoundingClientRect().top);
    }
    assert.deepEqual([room, tops, feed.scrollTop], [[0, 0, 0, 0], [560, 710, 730, 730], 0], 'no room shown: the rows stop at the top');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([writes, feed.style.drawn, row.getBoundingClientRect().top], [[], 0, 730], 'at rest nothing written or moved');
});

test('a drawn take-back is written in the task its drawing goes: no frame shows the rows drawn back and the scroll unwritten', t => {
    {
        const { reading, frame, grow, feed, key } = growthRoom(t);
        let frames = 0;
        const log = [], { removeProperty } = feed.style, to = feed.scrollTo;
        feed.style.removeProperty = (name) => { log.push(['undrawn', frames, feed.scrollTop]); removeProperty(name); };
        feed.scrollTo = ({ top }) => { log.push(['written', frames, top - feed.scrollTop]); to({ top }); };
        const tick = () => { frames++; frame(); };
        key('PageDown'); tick();
        feed.scrollTop += 20; grow(150); reading.observe(); tick();
        assert.equal(feed.style.drawn, -150, 'drawn under the key');
        for (const step of [40, 30]) { feed.scrollTop += step; reading.observe(); tick(); }
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) tick();
        assert.deepEqual(log, [['undrawn', log[0]?.[1], 1090], ['written', log[0]?.[1], 150]], 'one task');
        assert.equal(feed.style.drawn, 0);
    }
});

test('a navigation under a drawn take-back writes it first: it starts from the place shown, and nothing stays drawn', t => {
    // ↓, a quote or a question claims the room under a key's animation whose take-back is still drawn; so does the
    // room's leaving, a place pending or Back's place. Each writes the drawing into the scroll in that task, the row
    // read where the reader saw it, and what it places next is placed over no drawing. A room left with the page
    // (another tab) is still laid out: written as it leaves. One not laid out (display: none) has no scroll to write:
    // it stays drawn until the room shows again, and is written then, before its place is read.
    for (const how of ['claim', 'request', 'capture', 'suspend', 'hidden', 'unlaid']) {
        const { row, reading, frame, grow, feed, key, writes, show } = growthRoom(t);
        key('PageDown'); frame();
        feed.scrollTop += 20; grow(150); reading.observe(); frame();
        const seen = row.getBoundingClientRect().top;
        assert.deepEqual([writes, feed.style.drawn], [[], -150], `${how}: drawn under the key`);
        if (how === 'claim') reading.claim();
        if (how === 'request') reading.request();
        if (how === 'capture') reading.capture();
        if (how === 'suspend') reading.suspend();
        if (how === 'hidden') { show(false); reading.suspend(); }
        if (how === 'unlaid') {
            show(false); feed.clientHeight = 0; reading.suspend();
            assert.deepEqual([writes, feed.style.drawn], [[], -150], `${how}: kept drawn while the room is not laid out`);
            feed.clientHeight = 500; show(true); reading.request();
        }
        assert.deepEqual([writes, feed.style.drawn, row.getBoundingClientRect().top], [[150], 0, seen], `${how}: written first`);
        if (how === 'claim') {
            feed.scrollTop = 2000; reading.scroll(); frame(); frame();  // the claim's own landing
            assert.deepEqual([writes, feed.style.drawn, row.getBoundingClientRect().top], [[150], 0, 1540 - 2000], `${how}: placed over no drawing`);
        }
    }
});

test('a feed pulled past either limit, its scrollTop outside what it reaches, draws nothing for a write that moved nothing and rests within', t => {
    // An engine's rubber band reports the feed past its start (a scrollTop below 0) or past its end, its rows drawn
    // with it, until the spring brings it back. Neither is a place the feed reaches nor a shift to take back: a state
    // poll in between leaves the passage alone, and the feed rests at the limit it ran into.
    {
        // A fling toward older messages bounces past the start.
        const { reading, frame, feed, writes, stretch, finger } = growthRoom(t);
        finger('touchstart', 300); finger('touchmove', 340); frame();
        feed.scrollTop -= 40; reading.observe(); frame();
        finger('touchend');
        for (const top of [500, 0]) { feed.scrollTop = top; reading.observe(); frame(); }
        stretch(-40); reading.observe(); frame();
        reading.mutate(() => true);
        assert.equal(feed.style.drawn, 0, 'past the start: nothing drawn');
        assert.equal(reading.fromStart, 0, 'and nothing above what the feed shows');
        stretch(-15); reading.observe(); frame();
        feed.scrollTop = 0; reading.observe(); frame();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([writes, feed.style.drawn, feed.scrollTop], [[], 0, 0], 'it rests at the start');
    }
    {
        // A pull past the end that turns back before the finger lifts.
        const { reading, frame, feed, writes, stretch, finger } = growthRoom(t, { scrollTop: 3000 });
        finger('touchstart', 300); finger('touchmove', 260); frame();
        stretch(3040); reading.observe(); frame();
        finger('touchmove', 270); frame();
        stretch(3030); reading.observe(); frame();
        reading.mutate(() => true);
        assert.equal(feed.style.drawn, 0, 'past the end: nothing drawn');
        finger('touchend');
        stretch(3010); reading.observe(); frame();
        feed.scrollTop = 3000; reading.observe(); frame();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([writes, feed.style.drawn, feed.scrollTop], [[], 0, 3000], 'it rests at the end');
    }
});

test('a follower\'s rubber band springing back with nothing grown moves the rows as the spring does and writes nothing', t => {
    // The control of the band tests below (bandRoom): with no end moved, every step of the spring is the engine's own.
    const { feed, reading, frame, last, writes, stretch, gap, touch } = bandRoom(t);
    const at = feed.scrollTop, top = () => last.getBoundingClientRect().top, drawn = top();
    touch('touchend');
    const path = [];
    for (const back of [30, 80, 120]) { stretch(at - back); reading.observe(); frame(); path.push(top() - drawn); }
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([path, writes, reading.stick, gap(), reading.resting], [[30, 80, 120], [], true, 0, true]);
});

test('how much lies above what the feed shows counts a take-back still drawn', t => {
    // History reads older rows once a gesture nears the start (chat.js): a take-back drawn is content above, not
    // reached.
    const { reading, frame, grow, feed, key } = growthRoom(t);
    key('PageUp'); frame();
    feed.scrollTop -= 100; grow(150); reading.observe(); frame();
    assert.deepEqual([feed.scrollTop, feed.style.drawn, reading.fromStart], [900, -150, 1050]);
});

test('Home lands on the feed\'s start: a take-back an earlier page left drawn is written as it begins, nothing on its way is kept', t => {
    const { reading, frame, grow, feed, key, writes } = growthRoom(t);
    key('PageUp'); frame();
    feed.scrollTop -= 100; grow(150); reading.observe(); frame();
    assert.deepEqual([writes, feed.style.drawn], [[], -150], 'drawn under the page up');
    key('Home');
    assert.deepEqual([writes, feed.style.drawn], [[150], 0], 'written as Home begins');
    feed.scrollTop = 500; reading.observe(); frame();
    grow(50);  // a picture above loads on Home's way
    feed.scrollTop = 0; reading.observe(); frame();
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([writes, feed.style.drawn, feed.scrollTop], [[150], 0, 0], 'at the start, nothing drawn or written after');
});

test('a reply written while a finger or a held press holds a follower keeps the passage until it lets go; then the end is followed', t => {
    // One follow policy for every path: a write under a hold keeps the passage as any reader's (mutate), as growth on
    // its own does (keepEdge), and the end is kept once the hold lets go.
    for (const hold of ['a finger', 'a held press']) {
        const { feed, reading, frame, addRow, docHeard } = growthRoom(t, { observers: true });
        const end = () => feed.scrollHeight - feed.scrollTop - feed.clientHeight;
        const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
        feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
        const at = last.getBoundingClientRect().top, top = feed.scrollTop;
        if (hold === 'a finger') docHeard.get('touchstart')({ type: 'touchstart', target: last, touches: [{}] });
        else docHeard.get('pointerdown')({ type: 'pointerdown', target: last, button: 0, pointerType: 'mouse', pointerId: 7 });
        reading.mutate(() => {
            addRow({ historyId: 'chat:reply', y: feed.scrollHeight, height: 200 }); feed.scrollHeight += 200; return true;
        }, { remoteContent: true });
        assert.deepEqual([feed.scrollTop, last.getBoundingClientRect().top, reading.stick], [top, at, true], `${hold}: kept under it`);
        if (hold === 'a finger') docHeard.get('touchend')({ type: 'touchend', target: last, touches: [] });
        else docHeard.get('pointerup')({ type: 'pointerup', target: last, pointerId: 7 });
        frame(); frame(); frame();
        assert.deepEqual([end(), reading.stick], [0, true], `${hold}: the end followed once it lets go`);
    }
});

test('a row menu holds its exact opener across growth, then resumes following on a quiet feed', t => {
    let opener = null;
    const { feed, reading, frame, addRow, heard } = growthRoom(t, { observers: true, menuAnchor: () => opener });
    const earlier = addRow({ historyId: 'chat:earlier', y: 3050, height: 100 });
    const selected = addRow({ historyId: 'chat:selected', y: 3300, height: 200 });
    const end = () => feed.scrollHeight - feed.clientHeight;
    feed.scrollTop = end(); reading.stick = true; reading.scroll(); frame();
    opener = selected;
    const top = selected.getBoundingClientRect().top;
    reading.mutate(() => {
        selected.y += 80;
        feed.scrollHeight += 240;  // 80 before the opener and 160 after it
    });
    assert.deepEqual([feed.scrollTop, selected.getBoundingClientRect().top, reading.stick, reading.ownMove],
        [end() - 160, top, true, false]);
    frame(); frame();
    // An image above the menu loads between writes: the reading owner's observer also keeps the opener.
    earlier.height += 40; selected.y += 40; feed.scrollHeight += 40;
    heard.resized(); frame();
    assert.deepEqual([feed.scrollTop, selected.getBoundingClientRect().top], [end() - 160, top]);
    opener = null;
    reading.releaseHold();
    for (let i = 0; i < SETTLE_FRAMES; i++) frame();
    assert.deepEqual([feed.scrollTop, reading.stick, reading.ownMove], [end(), true, false]);
});

test('a press on the feed\'s own background or scrollbar that moved nothing ends at its rest: growth after it is taken back, a follower kept at the end', t => {
    // A tap on the feed itself (its gutter, a gap between rows, a tap that stops a fling) decides nothing once the feed
    // rests: a picture that grows above the passage later is taken back as ever, and a follower's newest message
    // followed.
    for (const reader of ['mid-history', 'follower']) {
        const { row, writes, frame, grow, feed, heard, docHeard, addRow, reading } = growthRoom(t, { observers: true });
        const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
        if (reader === 'follower') {
            feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
        }
        docHeard.get('pointerdown')({ type: 'pointerdown', target: feed, button: 0, pointerType: 'mouse', pointerId: 3 });
        docHeard.get('pointerup')({ type: 'pointerup', target: feed, pointerId: 3 });
        for (let i = 0; i < 6; i++) frame();
        if (reader === 'mid-history') {
            const at = row.getBoundingClientRect().top;
            grow(150); heard.resized(); frame(); frame();
            assert.deepEqual([writes, row.getBoundingClientRect().top], [[150], at], `${reader}: taken back`);
        } else {
            last.height += 200; feed.scrollHeight += 200; heard.resized(); frame(); frame();
            assert.deepEqual([feed.scrollHeight - feed.scrollTop - feed.clientHeight, reading.stick], [0, true], `${reader}: followed`);
        }
    }
});

test('a navigation, the room left or its place captured reads the reader\'s last scroll first: its place and what that place reports', t => {
    // A scroll's place is read on its frame (observe). A navigation (cancel), a place pending (request), Back's place
    // (capture), the room's leaving (suspend) or an unread opening's landing (land) in between first runs that frame: the
    // passage kept and read (a read receipt, the bookmark) is the one the reader scrolled to, never one written after it.
    for (const how of ['cancel', 'request', 'capture', 'suspend', 'land']) {
        const seen = [];
        const room = growthRoom(t, { afterScroll: () => seen.push(room.feed.scrollTop) });
        const { feed, reading, frame } = room;
        frame();
        const token = how === 'land' ? (reading.claim(true), reading.generation) : null;
        // A scroll no gesture made (find in page, a focus brought into view): noted, its frame not run yet.
        feed.scrollTop += 200; reading.observe();
        if (how === 'cancel') reading.cancel();
        if (how === 'request') reading.request();
        if (how === 'capture') reading.capture();
        if (how === 'suspend') reading.suspend();
        if (how === 'land') reading.land(() => 0, token);
        assert.deepEqual(seen, [1200], `${how}: read where the reader scrolled, before it`);
        if (how === 'cancel') assert.equal(reading.top, 1200, `${how}: the place the navigation starts from`);
        if (how === 'request') assert.equal(reading.target.scrollTop, 1200, `${how}: the place kept`);
        frame(); frame();
        assert.deepEqual(seen, [1200], `${how}: and read once`);
    }
});

test('the app\'s own move is where it put the feed: growth before it is not taken back over it', t => {
    const { reading, writes, frame, grow, feed } = growthRoom(t);
    grow(150); feed.scrollTop = 1800; reading.scroll(); frame(); frame();
    assert.deepEqual(writes, [], 'a jump to a row keeps the place it chose');
    assert.equal(reading.top, 1800);
});

test('growth at rest is heard and taken back in its own frame: the next wheel step moves the passage by the step alone', t => {
    const { row, reading, writes, frame, grow, feed, wheel, heard } = growthRoom(t, { observers: true });
    frame();
    assert.ok(heard.heard().has(row), 'the rows are heard while the owner keeps the place');
    // Nothing tells the feed: no load, no write, no scroll. The layout's size change is delivered after it, before paint.
    grow(150); heard.resized();
    assert.deepEqual(writes, [150], 'taken back by as much, in the frame of the growth');
    assert.equal(row.getBoundingClientRect().top, 390);
    // The reader's next wheel step: the passage moves by the step, nothing older is taken back over it.
    wheel(-20); feed.scrollTop -= 20; reading.observe(); frame(); frame();
    assert.deepEqual(writes, [150]);
    assert.equal(row.getBoundingClientRect().top, 410, 'the wheel\'s 20 px alone');
});

test('a reader following the newest message keeps following what grows on its own, by as much; a gesture away or a finger decides first', t => {
    for (const anchoring of ['none', 'auto']) {
        const { feed, reading, writes, frame, heard, addRow, wheel, docHeard } = growthRoom(t, { observers: true, anchoring });
        const end = () => feed.scrollHeight - feed.scrollTop - feed.clientHeight;
        const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
        feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
        assert.ok(heard.heard().has(last), `${anchoring}: the rows are heard while following, an engine anchoring or not`);
        // The newest row's video learns its size: no load, no write, no scroll; the layout's size change is delivered.
        last.height += 250; feed.scrollHeight += 250; heard.resized();
        assert.deepEqual([writes, end(), reading.stick], [[250], 0, true], `${anchoring}: the end, by as much`);
        // The next reply is followed by the write itself.
        reading.mutate(() => { addRow({ historyId: 'chat:next', y: feed.scrollHeight, height: 120 }); feed.scrollHeight += 120; return true; });
        assert.ok(reading.stick && end() <= 0, `${anchoring}: still following the newest message`);
        feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.scroll(); frame(); frame();
        // A finger on the page holds the end where it is until it lifts; then the end is kept.
        docHeard.get('touchstart')({ type: 'touchstart', target: feed, touches: [{}] });
        last.height += 100; feed.scrollHeight += 100; heard.resized();
        assert.deepEqual([writes, end()], [[250], 100], `${anchoring}: nothing moves under a finger`);
        docHeard.get('touchend')({ type: 'touchend', target: feed, touches: [] });
        frame(); frame(); frame();
        assert.deepEqual([writes, end(), reading.stick], [[250, 100], 0, true], `${anchoring}: kept once the finger lifts`);
        // An upward wheel ends following before its scroll is read: what grows then is no end to keep.
        wheel(-20); frame();
        last.height += 80; feed.scrollHeight += 80; heard.resized(); frame();
        assert.deepEqual([writes, reading.stick], [[250, 100], false], `${anchoring}: a gesture away is not followed`);
    }
    // A follower is never held at a passage: what grows above it is followed to the end, not taken back to the line.
    const following = growthRoom(t, { observers: true });
    following.frame();
    following.reading.stick = true;
    following.grow(150); following.heard.resized(); following.frame();
    const { feed } = following;
    assert.deepEqual([following.writes, feed.scrollHeight - feed.scrollTop - feed.clientHeight], [[2150], 0],
        'a follower keeps following: the end, not the passage');
    // What the engine reports of its own anchoring changes nothing: the owner hears the place, so a picture's load owes
    // it no reflow (chat.js), a reader's passage or a follower's end alike. A follower's end is then kept as a finger or a
    // press allows (above), where the load's reflow would write under the finger.
    for (const scrollTop of [1000, 0]) {
        const anchored = growthRoom(t, { observers: true, anchoring: 'auto', scrollTop });
        anchored.frame();
        assert.ok(anchored.heard.heard().has(anchored.row), `${scrollTop}: heard whatever the engine reports`);
        assert.equal(anchored.reading.held, true, `${scrollTop}: a picture's load owes the passage no reflow`);
        anchored.grow(150); anchored.heard.resized(); anchored.frame();
        assert.deepEqual(anchored.writes, [150], `${scrollTop}: taken back by the owner`);
        const { feed } = anchored;
        feed.scrollTop = feed.scrollHeight - feed.clientHeight; anchored.reading.stick = true; anchored.reading.scroll();
        anchored.frame();
        assert.equal(anchored.reading.held, true, `${scrollTop}: nor a follower's end, its rows heard`);
    }
    // Without an observer the load still reflows the place.
    const unheard = growthRoom(t);
    unheard.frame();
    assert.equal(unheard.reading.held, false, 'nothing heard: the load reflows');
});

test('a downward wheel at the live end does not hide a reply arriving before its frame', t => {
    const { feed, reading, frame, wheel, gap } = followRoom(t);
    wheel(80);
    reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });
    frame(); frame();
    assert.equal(reading.stick, true);
    assert.equal(gap(), 0);
    wheel(-80);
    reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });
    frame(); frame();
    assert.equal(reading.stick, false, 'a gesture away still wins before its first scroll');
    assert.equal(gap(), 300);
});

test('a gesture that begins following at the end, with no scroll to read, hears what grows there from its own frame', t => {
    for (const anchoring of ['none', 'auto']) {
        const { feed, reading, writes, frame, heard, addRow, wheel } = growthRoom(t, { observers: true, anchoring });
        const end = () => feed.scrollHeight - feed.scrollTop - feed.clientHeight;
        const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
        // The reader stopped at the end without following (a gesture away came first), the place read there.
        feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = false; reading.scroll(); frame(); frame();
        // A wheel toward newer at the end moves nothing: no scroll is read, its own frame alone decides following.
        wheel(20); frame();
        assert.deepEqual([reading.stick, heard.heard().has(last)], [true, true], `${anchoring}: following, the rows heard`);
        // The newest row's video learns its size (in a browser: a block at its end growing by 240 px).
        last.height += 240; feed.scrollHeight += 240; heard.resized();
        assert.deepEqual([writes, end()], [[240], 0], `${anchoring}: the end, by as much`);
    }
});

// A reader stopped at the feed's very end without following (a box read up and down again, a gesture away), the last row
// (`last`, 200 px) in view; `reply(by)`: a reply `by` px tall lands below; `gap()`: how far the end lies below the view.
// The tests below run what arrives both before a gesture's frame and after it, and both must end alike.
function endRoom(t) {
    const room = growthRoom(t, { observers: true });
    const { feed, reading, frame, addRow } = room;
    const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
    feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = false; reading.scroll(); frame(); frame();
    return { ...room, last, gap: () => feed.scrollHeight - feed.clientHeight - feed.scrollTop,
        reply: by => reading.mutate(() => { feed.scrollHeight += by; return true; }, { remoteContent: true }) };
}

test('a gesture toward newer begun at the very end, the reader not following, follows what grows before its frame as after it', t => {
    for (const how of ['wheel', 'End']) for (const grows of ['a reply', 'a row that learns its size'])
    for (const order of ['before its frame', 'after it']) {
        const { reading, frame, heard, last, feed, gap, reply, wheel, key } = endRoom(t);
        if (how === 'wheel') wheel(20); else key('End');  // at the end it moves nothing
        if (order === 'after it') frame();
        if (grows === 'a reply') reply(300);
        else { last.height += 300; feed.scrollHeight += 300; }  // laid out at once, its size heard later
        frame(); heard.resized(); frame();
        assert.deepEqual([reading.stick, gap()], [true, 0], `${how}, ${grows}, ${order}`);
    }
});

test('a new wheel burst over a box read to its edge reaches the feed at its very end and follows a reply before its frame as after it, unless the box took the burst', t => {
    for (const took of [false, true]) for (const order of ['before its frame', 'after it']) {
        const { feed, reading, frame, feedHeard, addRow } = growthRoom(t, { observers: true });
        feed.ownerDocument.defaultView.getComputedStyle = node => ({ overflowAnchor: 'none', overflowY: node?.overflowY || 'visible' });
        // A timeline, the feed's last card: its box shows 65 px of its 500, the line read inside it.
        const card = addRow({ historyId: 'chat:timeline', y: feed.scrollHeight - 200, height: 200 });
        const rect = (top, height) => ({ top, bottom: top + height, left: 0, right: 400, width: 400, height });
        const box = { inFeed: true, isConnected: true, parentElement: card, overflowY: 'auto', clientHeight: 65, scrollHeight: 500,
            scrollTop: 435, getBoundingClientRect: () => rect(card.getBoundingClientRect().top + 60, 65),
            getClientRects: () => [box.getBoundingClientRect()], contains: node => node === box || node === text,
            querySelectorAll: () => [], closest: () => null };
        const text = { inFeed: true, isConnected: true, parentElement: box, closest: () => null,
            getBoundingClientRect: () => rect(box.getBoundingClientRect().top + 440 - box.scrollTop, 20),
            getClientRects: () => [text.getBoundingClientRect()] };
        const over = (deltaY, timeStamp) => feedHeard.get('wheel')({ type: 'wheel', deltaY, target: text, timeStamp });
        const boxScrolls = timeStamp => feedHeard.get('scroll')({ type: 'scroll', target: box, timeStamp });
        const gap = () => feed.scrollHeight - feed.clientHeight - feed.scrollTop;
        // Following at the feed's end, the reader reads up inside the box, then down again: to its edge, or 10 px short.
        feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
        over(-24, 1000); box.scrollTop -= 24; boxScrolls(1001); frame();
        over(24, 1400); box.scrollTop += took ? 14 : 24; boxScrolls(1401); frame();
        assert.deepEqual([reading.stick, gap()], [false, 0], 'reading up the box ended following, the feed still at its end');
        // A new burst finds the box at its edge, so the feed's. Unless the browser moved the box there for this burst before
        // reporting it: the box's own scroll then follows, and the burst was the box's.
        if (took) box.scrollTop += 10;
        over(24, 1800);
        if (took) boxScrolls(1804);
        if (order === 'after it') frame();
        reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });
        frame(); frame();
        assert.deepEqual([reading.stick, gap()], took ? [false, 300] : [true, 0], `${took ? 'the box' : 'the feed'}, ${order}`);
    }
});

test('on a feed too short to scroll a follower follows a reply before a downward gesture\'s frame as after it; a reader not following is not opted in', t => {
    for (const following of [true, false]) for (const order of ['before its frame', 'after it']) {
        const { feed, reading, frame, wheel, addRow, picture, row } = growthRoom(t, { observers: true });
        picture.y = 0; row.y = 100; addRow({ historyId: 'chat:last', y: 250, height: 200 });
        feed.scrollHeight = feed.clientHeight;  // everything fits: the end is the start
        reading.stick = following; reading.scroll(); frame(); frame();
        wheel(20);
        if (order === 'after it') frame();
        reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });
        frame(); frame();
        assert.deepEqual([reading.stick, feed.scrollHeight - feed.clientHeight - feed.scrollTop],
            following ? [true, 0] : [false, 300], `${following ? 'following' : 'not following'}, ${order}`);
    }
});

test('a gesture begun at the very end yields, before its frame as after it, to a turn away, a focus on an earlier line and a finger still down', t => {
    for (const order of ['before its frame', 'after it']) {
        for (const turns of [[-20], [20, -20]]) {
            const { reading, frame, wheel, gap, reply } = endRoom(t);
            for (const by of turns) wheel(by);
            if (order === 'after it') frame();
            reply(300); frame(); frame();
            assert.deepEqual([reading.stick, gap()], [false, 300], `turned away (${turns}), ${order}`);
        }
        {
            const { reading, frame, wheel, gap, reply, feed, feedHeard, last } = endRoom(t);
            wheel(20);
            feedHeard.get('focusin')({ type: 'focusin', target: last });  // Tab to a control on an earlier line
            feed.scrollTop -= 250; reading.observe();  // the engine brings it into view
            if (order === 'after it') frame();
            reply(300); frame(); frame();
            assert.deepEqual([reading.stick, gap()], [false, 550], `a focus on an earlier line, ${order}`);
        }
        {
            const { reading, frame, finger, gap, reply } = endRoom(t);
            finger('touchstart', 300); finger('touchmove', 260);  // a swipe toward newer, the finger still down
            if (order === 'after it') frame();
            reply(300); frame();
            assert.equal(gap(), 300, `no pull under a finger, ${order}`);
            finger('touchend');
            for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
            assert.deepEqual([reading.stick, gap()], [true, 0], `the end once it lets go, ${order}`);
        }
    }
});

test('a gesture that supersedes a ↓ still loading at the retained end follows the present arriving before its frame as after it', t => {
    for (const order of ['before its frame', 'after it']) {
        const { reading, frame, wheel, gap, reply } = endRoom(t);
        const current = reading.claim(); reading.wait(current);  // ↓ pressed: the retained end reached, the present loading
        reading.followAfterLayout(); frame(); frame();
        wheel(20);
        assert.deepEqual([current(), reading.returning], [false, false], 'the reader\'s own gesture supersedes ↓');
        if (order === 'after it') frame();
        reply(300); frame(); frame();
        assert.deepEqual([reading.stick, gap()], [true, 0], order);
    }
});

test('a wheel superseding ↓ before placement keeps the actual passage, even with the newest page loaded', t => {
    const { reading, feed, frame, wheel, gap, reply } = endRoom(t);
    feed.scrollTop -= 600; reading.observe(); frame();
    const current = reading.claim();
    reading.stick = true; reading.followAfterLayout();  // showLatest's confirmed present needs no wait
    wheel(20); feed.scrollTop += 20; reading.observe();
    reply(300);
    for (let i = 0; i <= GLIDE_FRAMES; i++) frame();
    assert.deepEqual([current(), reading.stick, gap()], [false, false, 880]);
});

test('a wheel interrupting an unread opening does not follow the temporary page as its outstanding read lands', t => {
    for (const before of [true, false]) {
        const { feed, reading, frame, wheel, last, gap } = followRoom(t);
        const current = reading.claim(true);
        reading.followAfterLayout(); frame(); frame();  // present read done, still looking for the unread message
        const at = last.getBoundingClientRect().top;
        wheel(1);
        if (!before) frame();
        reading.mutate(() => { feed.scrollHeight += 300; return true; });
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        assert.deepEqual([current(), last.getBoundingClientRect().top, gap()], [false, at, 300]);
        wheel(300); feed.scrollTop += 300; reading.observe(); frame();
        assert.equal(reading.stick, true, 'reaching the end now follows it');
    }
});

test('a resize before the frame of a gesture begun at the very end leaves what the resize and the reply alone leave', t => {
    const leaves = gesture => {
        const { reading, frame, wheel, gap, reply, feed, last } = endRoom(t);
        feed.getBoundingClientRect = () => ({ top: 0, bottom: feed.clientHeight, left: 0, right: 400, width: 400, height: feed.clientHeight });
        if (gesture) wheel(20);
        feed.clientHeight += 100; feed.offsetHeight += 100; feed.scrollTop = feed.scrollTop;  // a taller window: the end clamps the feed
        reply(300); frame(); frame();
        return [reading.stick, gap(), last.getBoundingClientRect().top];
    };
    const alone = leaves(false);
    assert.equal(alone[0], false, 'a resize clamp starts no following');
    assert.deepEqual(leaves(true), alone);
});

// A row taller than the read band, its top above the band: blocks inside it, the line read among them at the band's top.
function tallRoom(t, room = growthRoom(t, { observers: true })) {
    const { feed, addRow, reading, frame } = room;
    const tall = addRow({ historyId: 'chat:tall', y: feed.scrollTop + 520, height: 900 });
    // Moved by the test only: the row itself first in the band (the earlier ones scrolled above it).
    room.row.height = 0; room.row.y = -5000;
    const block = (dy, height) => {
        const node = { parentElement: tall, isConnected: true, inFeed: true, dy, height, children: [],
            getBoundingClientRect: () => {
                const top = tall.y + node.dy - feed.scrollTop + feed.style.drawn;
                return { top, bottom: top + node.height, left: 0, right: 400, width: 400, height: node.height };
            } };
        return node;
    };
    const above = block(0, 200), line = block(200, 300), below = block(500, 400);
    tall.children = [above, line, below];
    tall.contains = (node) => node === tall || tall.children.includes(node);
    feed.scrollTop += 800;  // the band's top (0) 80 px into `line`, the row's top 280 px above it
    reading.remember(true); frame();
    return { ...room, tall, above, line, below };
}

for (const kind of ['plain', 'inline', 'visible', 'empty range', 'scroller', 'picture']) {
    test(`a wrap holds the next line only when the words above it ended behind the header: ${kind}`, t => {
        let sleeping;
        const room = growthRoom(t, { observers: true,
            wakeRow: node => { if (node === sleeping || node.parentElement === sleeping) sleeping = null; } });
        const { feed, reading, frame, tall, line, below } = tallRoom(t, room);
        sleeping = tall;
        const doc = feed.ownerDocument;
        // The line ends 2 px inside the band. Its words end just above it, except in the visible case.
        line.height = 82;
        below.dy = 300;
        const text = { nodeType: 3, parentElement: line, data: 'Words' };
        Object.assign(line, { ownerDocument: doc, textContent: text.data, firstChild: text, childNodes: [text] });
        if (kind === 'inline' || kind === 'picture') {
            const part = { parentElement: line, getBoundingClientRect: () => ({ top: -19, bottom: -1, height: 18 }) };
            line.children = [part];
            line.firstElementChild = part;
            line.childNodes = kind === 'picture' ? [part] : [text, part];
            if (kind === 'picture') { line.firstChild = part; line.textContent = ''; }
            doc.defaultView.getComputedStyle = node => ({ display: node === part ? 'inline' : 'block' });
        }
        if (kind === 'scroller') {
            line.scrollHeight = 200; line.clientHeight = line.height;
            doc.defaultView.getComputedStyle = node => ({ overflowY: node === line ? 'auto' : 'visible' });
        }
        doc.createRange = () => ({
            selectNodeContents(node) {
                assert.equal(node, line);
                assert.ok(!['scroller', 'picture'].includes(kind), kind);
                assert.equal(sleeping, null, 'the row is awake before its words are measured');
            },
            getBoundingClientRect: () => kind === 'empty range' ? { width: 0, height: 0, bottom: 0 }
                : { width: 80, height: 18, bottom: kind === 'visible' ? 1 : -1 },
        });
        reading.remember(true); frame();
        const at = below.getBoundingClientRect().top;
        feed.clientWidth = feed.offsetWidth = 360;
        line.height += 24; below.dy += 24;
        reading.reflow(); frame();
        assert.equal(below.getBoundingClientRect().top - at, ['plain', 'inline'].includes(kind) ? 0 : 24, kind);
    });
}

test('a block inside the tall row read grows above the line read while one below shrinks: the line keeps its place', t => {
    const { reading, writes, frame, heard, tall, above, line, below } = tallRoom(t);
    const at = line.getBoundingClientRect().top;
    assert.ok(tall.getBoundingClientRect().top < 0 && at > -300, 'the row begins above the band; the line reaches into it');
    assert.ok(heard.heard().has(above) && heard.heard().has(below), 'the blocks beside the line are heard');
    // +120 above the line and -120 below it: the row keeps its height and its top; only the line moves.
    above.height += 120; line.dy += 120; below.dy += 120; below.height -= 120;
    heard.resized();
    assert.deepEqual(writes, [120], 'taken back by as much, in that frame');
    assert.equal(line.getBoundingClientRect().top, at, 'the line read stays');
    frame(); frame();
    assert.deepEqual(writes, [120], 'once');
    assert.ok(reading.held);
    reading.request();
    assert.equal(reading.held, false, 'a pending place is placed by the owner: a picture\'s load still reflows it');
});

test('a block put in above the line read, inside its row, is heard as it is put in and settled on the next frame', t => {
    const { writes, frame, heard, tall, above, line, below, feed } = tallRoom(t);
    const at = line.getBoundingClientRect().top;
    const put = { parentElement: tall, isConnected: true, inFeed: true, dy: 200, height: 80, children: [],
        getBoundingClientRect: () => ({ top: tall.y + 200 - feed.scrollTop, bottom: tall.y + 280 - feed.scrollTop, width: 400, height: 80 }) };
    tall.children = [above, put, line, below];
    line.dy += 80; below.dy += 80; below.height -= 80;  // the row's height unchanged: no size heard changes
    heard.listed(); frame();
    assert.deepEqual(writes, [80], 'the list change settles the line on the frame');
    assert.equal(line.getBoundingClientRect().top, at);
    frame();
    assert.ok(heard.heard().has(put), 'and what was put in is heard from then on');
    // Replaced by a block of its size, the count unchanged: the new one is heard in its place.
    const again = { ...put };
    tall.children = [above, again, line, below]; put.isConnected = false;
    heard.listed(); frame(); frame();
    assert.deepEqual([heard.heard().has(again), heard.heard().has(put), writes], [true, false, [80]], 'a block replaced is heard');
});

test('a width that moves wraps the row read anew: the passage read inside it stays where it was read, not the row\'s top', t => {
    // DESIGN "Resizing": narrower, the words above the line in its row take more lines, the row's top unmoved; the
    // passage read is put back where it was read.
    const { reading, frame, feed, tall, above, line, below } = tallRoom(t);
    const at = line.getBoundingClientRect().top, rowAt = tall.getBoundingClientRect().top;
    Object.assign(feed, { offsetWidth: 360, clientWidth: 360 });
    above.height += 120; line.dy += 120; below.dy += 120; tall.height += 120; feed.scrollHeight += 120;
    reading.reflow(); frame(); frame();
    assert.deepEqual([line.getBoundingClientRect().top, tall.getBoundingClientRect().top], [at, rowAt - 120]);
});

test('a gesture from rest takes back no change no size explains: a margin laid out before it is where it finds the passage', t => {
    const { row, reading, writes, frame, grow, feed, wheel, heard, margin } = growthRoom(t, { observers: true });
    frame(); heard.resized();
    // Out of the contract: a change no box's size explains, at rest, is never taken back at the next scroll.
    margin(60);
    wheel(-20);
    heard.resized();
    assert.deepEqual(writes, [], 'no write as the gesture begins, nor at a delivery after it');
    feed.scrollTop -= 20; reading.observe(); frame(); frame();
    assert.deepEqual(writes, [], 'nor at its scroll');
    const at = row.getBoundingClientRect().top;
    assert.equal(at, 390 + 60 + 20, 'the wheel\'s 20 px from where the passage was found');
    // What grows after that is taken back by itself alone.
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    grow(30); heard.resized();
    assert.deepEqual(writes, [30]);
    assert.equal(row.getBoundingClientRect().top, at);
});

test('growth laid out before a gesture begins, its size not heard yet, is still taken back as the gesture begins', t => {
    const { row, reading, writes, frame, grow, feed, wheel, heard } = growthRoom(t, { observers: true });
    frame(); heard.resized();
    // A picture's bytes arrive between two frames and the reader's wheel comes at the start of the next one (an engine
    // that dispatches input with its frame): the gesture's own reading lays the growth out before that frame delivers it.
    grow(150);
    wheel(-20);
    // The engine may have scrolled the wheel's first step before the page hears it: nothing is written across it.
    assert.deepEqual([writes, feed.style.drawn, row.getBoundingClientRect().top], [[], -150, 390],
        'taken back as the gesture begins, not taken for the reader\'s place');
    heard.resized();
    feed.scrollTop -= 20; reading.observe(); frame(); frame();
    assert.equal(row.getBoundingClientRect().top, 410, 'the wheel\'s 20 px alone');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([writes, feed.style.drawn, row.getBoundingClientRect().top], [[150], 0, 410], 'written once, at rest');
});

// An engine's scroll position in whole pixels: WebKit floors what a write leaves, Chromium rounds it
// (both engines, at device scale 1 to 3).
const QUANTIZE = { floor: Math.floor, round: (value) => Math.floor(value + 0.5) };
// The feed's sheet curve (ui.css --ease-sheet, cubic-bezier(0.32, 0.72, 0, 1)) at time fraction `x`.
function easeSheet(x) {
    const at = (a, b, s) => 3 * a * s * (1 - s) ** 2 + 3 * b * s * s * (1 - s) + s ** 3;
    let lo = 0, hi = 1;
    for (let i = 0; i < 40; i++) { const mid = (lo + hi) / 2; if (at(0.32, 0, mid) < x) lo = mid; else hi = mid; }
    return at(0.72, 1, (lo + hi) / 2);
}
// What a box changing by `total` px on that curve over `ms` changes in each frame of `hz`.
const easedSteps = (total, ms, hz) => {
    const steps = [];
    for (let k = 1, was = 0; was < 1; k++) {
        const now = easeSheet(Math.min(1, (k * 1000) / hz / ms));
        steps.push(total * (now - (steps.length ? easeSheet(Math.min(1, ((k - 1) * 1000) / hz / ms)) : 0)));
        was = Math.min(1, (k * 1000) / hz / ms);
    }
    return steps;
};

test('changes of a fraction above the line read add up to no drift, whichever way the engine keeps whole pixels', t => {
    // A box closing on the sheet curve (the settling slot's 280 ms), the same box opening, a picture decoded in steps
    // of a fraction: each frame, the change is laid out and delivered (settle), and a take-back's scroll is read on the
    // next frame. The line read ends where it began, within a pixel, never by the sum of what each step lost.
    const runs = { 'closing 240 px, 60 Hz': easedSteps(-240, 280, 60), 'opening 240 px, 60 Hz': easedSteps(240, 280, 60),
        'opening 120 px, 120 Hz': easedSteps(120, 280, 120), '0.3 px, 20 frames': Array(20).fill(0.3),
        '-0.4 px, 12 frames': Array(12).fill(-0.4) };
    for (const [quantize, round] of Object.entries(QUANTIZE)) for (const [name, steps] of Object.entries(runs)) {
        const { row, reading, frame, grow, feed, heard } = growthRoom(t, { observers: true });
        feed.scrollTo = ({ top }) => { feed.scrollTop = round(top); };
        frame(); heard.resized();
        const start = row.getBoundingClientRect().top;
        let wrote = false;
        for (const step of steps) {
            if (wrote) reading.observe();  // the take-back's scroll event, then its frame
            frame();
            const before = feed.scrollTop;
            grow(step); heard.resized();
            wrote = feed.scrollTop !== before;
        }
        if (wrote) reading.observe();
        frame(); frame();
        const drift = row.getBoundingClientRect().top - start;
        assert.ok(Math.abs(drift) < 1, `${quantize}, ${name}: drift ${drift.toFixed(3)} px`);
    }
});

test('the scroll of the owner\'s own take-back keeps its line and the part it carries; the row a reflow puts back moved with it', t => {
    // What grows is inside the row read, above its line, so the take-back moves the row's top. Its scroll keeps the
    // line (a next fraction adds to the part not yet written), and a height-only reflow after it (a keyboard) keeps the
    // passage: the row is not put back where it stood before the take-back.
    const { reading, writes, frame, heard, above, line, below, feed } = tallRoom(t);
    feed.scrollTo = ({ top }) => { writes.push(top - feed.scrollTop); feed.scrollTop = QUANTIZE.round(top); };
    const at = line.getBoundingClientRect().top;
    const growAbove = (by) => { above.height += by; line.dy += by; below.dy += by; below.height -= by; heard.resized(); };
    growAbove(120.4);
    reading.observe(); frame(); frame();  // the take-back's scroll event, then its frame
    growAbove(0.3);
    assert.deepEqual(writes, [120, 1], 'whole pixels, the part left carried through its own scroll');
    reading.observe(); frame(); frame();
    reading.reflow(() => { feed.clientHeight -= 30; });
    frame(); frame();
    const moved = line.getBoundingClientRect().top - at;
    assert.ok(Math.abs(moved) < 0.5, `the line read stays through the reflow: ${moved}`);
});

// Boxes laid out in a fake row: each `dy` below its parent's top, `height` tall, its `kids` in it; `picture`: an image
// whose bytes have not arrived (complete false). `origin()`: a box's top in the feed's content.
function boxesIn(feed, parent, specs) {
    parent.children = specs.map((spec) => {
        const node = { parentElement: parent, isConnected: true, inFeed: true, dy: spec.dy, height: spec.height, children: [],
            name: spec.name, origin: () => parent.origin() + node.dy,
            getBoundingClientRect: () => {
                const top = node.origin() - feed.scrollTop + (feed.style?.drawn || 0);
                return { top, bottom: top + node.height, left: 0, right: 400, width: 400, height: node.height };
            },
            get offsetHeight() { return Math.round(node.height); } };
        if (spec.picture) node.complete = false;
        if (spec.kids) boxesIn(feed, node, spec.kids);
        return node;
    });
    return parent.children;
}
const named = (box, name) => box.name === name ? box : box.children.map(kid => named(kid, name)).find(Boolean);
// A picture's bytes arrive: it grows by `by`, and so does every box holding it; what follows it moves down.
function pictureGrows(feed, picture, by) {
    picture.height += by;
    let box = picture;
    for (; box.parentElement !== feed; box = box.parentElement) {
        const kids = box.parentElement.children;
        for (const later of kids.slice(kids.indexOf(box) + 1)) later.dy += by;
        box.parentElement.height += by;
    }
    for (const later of feed.children.slice(feed.children.indexOf(box) + 1)) later.y += by;
    feed.scrollHeight += by;
}
// The generated DOM of a photo row (chat_media.js, chat_attachments.js) as boxes: the owner's
// words after their attachments, or a photo's message holding only its tile, the time below.
const PHOTO = (dy) => ({ name: 'tile', dy, height: 58, kids: [{ name: 'open', dy: 0, height: 58,
    kids: [{ name: 'img', dy: 0, height: 58, picture: true }] }] });
const MIXED_ROW = [{ name: 'sender', dy: 0, height: 20 },
    { name: 'attachments', dy: 26, height: 58, kids: [{ name: 'grid', dy: 0, height: 58, kids: [PHOTO(0)] }] },
    { name: 'words', dy: 98, height: 600 }, { name: 'time', dy: 704, height: 16 }];
const PHOTO_ROW = [{ name: 'sender', dy: 0, height: 20 },
    { name: 'message', dy: 26, height: 58, kids: [{ name: 'grid', dy: 0, height: 58, kids: [PHOTO(0)] }] },
    { name: 'time', dy: 90, height: 16 }];

test('a picture loading across the band\'s top in a row of words and photos: the words after it are the line read', t => {
    // The newest row (nothing after it to read instead): its photo across the band's top, the owner's words in the band.
    // The line is the words, not the button or tile holding the picture, whose top the picture's growth never moves.
    const room = growthRoom(t, { observers: true });
    const { feed, addRow, reading, frame, heard, writes } = room;
    room.row.height = 0; room.picture.height = 0;
    const mixed = addRow({ historyId: 'chat:mixed', y: feed.scrollTop - 60, height: 720 });
    mixed.origin = () => mixed.y;
    boxesIn(feed, mixed, MIXED_ROW);
    reading.remember(true); frame(); heard.resized();
    const words = named(mixed, 'words'), at = words.getBoundingClientRect().top;
    assert.ok(named(mixed, 'img').getBoundingClientRect().top < 0 && at > 0, 'the picture across the top, the words below it');
    pictureGrows(feed, named(mixed, 'img'), 145.75); heard.resized();
    assert.deepEqual(writes, [146], 'its growth taken back, in whole pixels');
    assert.ok(Math.abs(words.getBoundingClientRect().top - at) <= 0.5, 'the words read stay');
});

test('a photo\'s own tile read, its picture loading across the band\'s top: the line is what follows it, the time', t => {
    // A row keyed on its tile (chat_media.js: buildGallery moves tiles, each keeping its id) gives the tile as the place;
    // the tile holds nothing but its picture, so the line is the next box after it in the flow.
    const previous = globalThis.requestAnimationFrame, frames = [];
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    t.after(() => { globalThis.requestAnimationFrame = previous; });
    const doc = { body: {}, documentElement: {}, addEventListener() {}, removeEventListener() {}, defaultView: {} };
    const { feed, addRow } = makeSeriesDom(doc, new Map(), { scrollTop: 1000, clientHeight: 500, scrollHeight: 3500 });
    const writes = [], to = feed.scrollTo;
    feed.scrollTo = ({ top }) => { writes.push(top - feed.scrollTop); to({ top }); };
    const photo = addRow({ historyId: '', y: 1000 - 40, height: 106 });
    photo.origin = () => photo.y;
    boxesIn(feed, photo, PHOTO_ROW);
    const tile = named(photo, 'tile');
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true,
        anchors: { serialize: () => null, restore: () => true, capture: () => ({ node: tile, offset: tile.getBoundingClientRect().top }) },
        changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
    reading.stick = false; reading.remember(true);
    const time = named(photo, 'time'), at = time.getBoundingClientRect().top;
    pictureGrows(feed, named(photo, 'img'), 135.5);
    feed.scrollTop += 0;  // nothing scrolls: a gesture's own first reading lays the growth out
    reading.observe(); frames.splice(0).forEach(fn => fn());
    reading.scroll();  // read now: the growth is taken back before the place is read again
    assert.equal(writes.length, 1, 'taken back once');
    assert.ok(Math.abs(time.getBoundingClientRect().top - at) <= 0.5, 'the time below the photo stays');
});

test('the rows after the line read are not heard, and a gesture from an unmoved place reads no box\'s size', t => {
    const room = growthRoom(t, { observers: true });
    const { feed, addRow, reading, frame, heard, wheel } = room;
    const after = [addRow({ historyId: 'chat:after-1', y: feed.scrollTop + 520, height: 100 }),
        addRow({ historyId: 'chat:after-2', y: feed.scrollTop + 640, height: 100 })];
    reading.remember(true); frame(); heard.resized();
    assert.ok(heard.heard().has(room.row) && heard.heard().has(room.picture), 'the line\'s row and the rows before it');
    assert.ok(after.every(row => !heard.heard().has(row)), 'a row after the line\'s moves nothing before it: not heard');
    let reads = 0;
    for (const row of feed.children) {
        Object.defineProperty(row, 'offsetHeight', { configurable: true, get() { reads++; return Math.round(row.height); } });
    }
    wheel(-20);
    assert.equal(reads, 0, 'the place has not moved: no size read');
    // Moved by a size not heard yet, the gesture reads the sizes to tell that from a margin (and settles it).
    const moved = growthRoom(t, { observers: true });
    moved.frame(); moved.heard.resized();
    moved.grow(40); moved.wheel(-20);
    assert.deepEqual([moved.writes, moved.feed.style.drawn], [[], -40]);
});

test('a box first heard outside a frame (after the app\'s own move) has its size from then: a change before its first delivery is still settled', t => {
    // The app moves the feed (a jump to a row) and the place is read at once, so the line's boxes are handed to the
    // ResizeObserver outside a frame: its first delivery waits for the next one. A picture in a box above the line gets
    // its bytes, then the reader's wheel comes before that frame.
    const room = growthRoom(t, { observers: true });
    const { feed, addRow, reading, frame, heard, writes, wheel } = room;
    frame(); heard.resized();
    const tall = addRow({ historyId: 'chat:tall', y: 1800, height: 900 });
    tall.origin = () => tall.y;
    boxesIn(feed, tall, [{ name: 'photo', dy: 0, height: 120, kids: [{ name: 'img', dy: 0, height: 120 }] },
        { name: 'line', dy: 140, height: 400 }, { name: 'rest', dy: 560, height: 340 }]);
    feed.scrollTop = 1930; reading.scroll();  // the photo 10 px above the band, the line `line` 10 px into it
    const line = named(tall, 'line'), at = line.getBoundingClientRect().top;
    pictureGrows(feed, named(tall, 'img'), 60);
    wheel(-20);
    assert.deepEqual([writes, feed.style.drawn], [[], -60], 'settled as the gesture begins, not taken for the reader\'s place');
    assert.equal(line.getBoundingClientRect().top, at);
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([writes, feed.style.drawn, line.getBoundingClientRect().top], [[60], 0, at], 'and written at rest');
});

test('a reflow before the take-back\'s own scroll is read keeps the line it kept, and the part of a pixel it carries', t => {
    // Growth inside the row read, above its line, is taken back by moving the feed; a height-only reflow (the keyboard,
    // a bar) before that scroll's event was read once put the row's stale bookmark back, undoing the take-back.
    for (const [first, second] of [[120, 0], [120.4, 0.3]]) {
        const { reading, writes, frame, heard, above, line, below, feed } = tallRoom(t);
        feed.scrollTo = ({ top }) => { writes.push(top - feed.scrollTop); feed.scrollTop = QUANTIZE.round(top); };
        const at = line.getBoundingClientRect().top;
        const growAbove = (by) => { above.height += by; line.dy += by; below.dy += by; below.height -= by; heard.resized(); };
        growAbove(first);
        reading.reflow(() => { feed.clientHeight -= 30; });  // no scroll event read yet
        assert.ok(Math.abs(line.getBoundingClientRect().top - at) < 0.5, `${first}: the reflow keeps the line`);
        if (second) growAbove(second);
        reading.observe(); frame(); frame();
        const moved = line.getBoundingClientRect().top - at;
        assert.ok(Math.abs(moved) < 0.5, `${first} + ${second}: the line read stays: ${moved}`);
        assert.deepEqual(writes, second ? [120, 1] : [120], `${first} + ${second}: whole pixels, the part left carried`);
    }
});

// The feed's end, as every engine keeps it: a layout that takes more from the content than lies below the view pulls
// the scroll up to the new end before anything can read it (here at the first read after it). Returns that end.
function endKept(feed) {
    let top = feed.scrollTop;
    const end = () => Math.max(0, feed.scrollHeight - feed.clientHeight);
    Object.defineProperty(feed, 'scrollTop', { configurable: true,
        get() { top = Math.min(top, end()); return top; },
        set(value) { top = Math.max(0, Math.min(value, end())); } });
    return end;
}

// Read `gap` px from the feed's end (endKept), a card of `card` px lying above the line read; `shrink(by, below)`: the
// card loses `by` px and what lies below the view `below` px, in one layout.
function clampRoom(t, { gap = 100, scrollHeight = 3500, scrollTop = scrollHeight - 500 - gap, card = 1200, anchoring = 'none' } = {}) {
    const room = growthRoom(t, { observers: true, scrollTop, anchoring });
    const { feed, picture, row, reading, frame, heard } = room;
    feed.scrollHeight = scrollHeight;
    const end = endKept(feed);
    picture.y -= card; picture.height += card;
    reading.remember(true); frame(); heard.resized(); frame();
    room.writes.length = 0;
    const shrink = (by, below = 0) => { picture.height -= by; row.y -= by; feed.scrollHeight -= by + below; };
    return { ...room, end, shrink, top: () => row.getBoundingClientRect().top };
}

test('content that shrinks past the feed\'s end keeps the line read: the end\'s own pull is taken back once, never twice', t => {
    // The width_and_height replay session (a 5412 px jump): rows laid out again once a moving width held lost more
    // above the passage than lay below the view. The layout pulled the feed to its new end first; the take-back of the
    // line's move then scrolled the whole shrink again, and the bookmark kept that place. Here a card above collapses:
    // its size heard, or found as a reflow reads the place, before or after the scroll of that pull is read.
    for (const how of ['heard', 'reflow', 'heard, a reflow before its scroll', 'its scroll first'])
    for (const [gap, by, wrote] of [[100, 1000, [-100]], [100, 300, [-100]], [0, 500, []]]) {
        const room = clampRoom(t, { gap }), { reading, writes, heard, frame, searched } = room;
        const was = room.top(), found = searched.count, name = `${how}: ${by} px with ${gap} px below the view`;
        room.shrink(by);
        if (how === 'its scroll first') { reading.observe(); frame(); }
        if (how === 'reflow') reading.reflow(); else heard.resized();
        if (how === 'heard, a reflow before its scroll') reading.reflow();
        assert.deepEqual([writes, room.top()], [wrote, was], `${name}: by what the end's pull left`);
        reading.observe(); frame(); frame();  // the scroll of that pull and of the take-back, read on the next frame
        reading.reflow();
        assert.deepEqual([writes, room.top()], [wrote, was], `${name}: kept`);
        if (how !== 'its scroll first') assert.equal(searched.count, found, `${name}: the line kept, never searched again`);
    }
});

test('at the feed\'s end, content shrinking above the line read again and again moves nothing and leaves no debt', t => {
    // The end's pull alone keeps the line each time: nothing is written, and where the pull left the feed is where the
    // next change is measured from (from a stale place, the next pull would be taken back again, or hold the rows by it).
    const room = clampRoom(t, { gap: 0 }), { reading, writes, heard, frame, feed } = room;
    const was = room.top();
    for (const [by, read] of [[200, true], [150, false], [120, true]]) {
        room.shrink(by); heard.resized();
        if (read) { reading.observe(); frame(); frame(); }
    }
    assert.deepEqual([writes, room.top(), feed.scrollTop], [[], was, room.end()], 'the end\'s pull each time');
    room.grow(50); heard.resized();  // a picture above gets its bytes
    assert.deepEqual([writes, room.top()], [[50], was], 'by what grew alone');
    reading.observe(); frame(); frame();
    reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });  // a reply below
    reading.reflow();
    assert.deepEqual([writes, room.top()], [[50], was], 'a reply and a reflow keep it');
});

test('content shrinking past the end again before the take-back\'s scroll is read is taken back by as much again', t => {
    for (const read of ['each', 'once after three']) {
        const room = clampRoom(t, { gap: 100 }), { reading, writes, heard, frame } = room;
        const was = room.top();
        for (let i = 0; i < 3; i++) {
            room.shrink(300); heard.resized();
            if (read === 'each') { reading.observe(); frame(); frame(); }
        }
        if (read !== 'each') { reading.observe(); frame(); frame(); }
        reading.reflow();
        assert.deepEqual([writes, room.top()], [[-100, -100, -100], was], `its scroll read ${read}`);
    }
});

test('content shrinking above and below past the feed\'s end holds the line below its place until the feed has room again', t => {
    // 300 px above the line read and 200 px below the view, 100 px below it: the end pulls the feed 400 px up, 100 px more
    // than the line moved. Nothing scrolls past the end: the line stays 100 px below its place (heldByLimit), and the
    // bookmark keeps the place, which a reply below then brings back.
    const room = clampRoom(t, { gap: 100 }), { reading, writes, heard, frame, feed } = room;
    const was = room.top();
    room.shrink(300, 200); heard.resized();
    assert.deepEqual([writes, room.top() - was], [[], 100], 'held below its place by what the pull took past the line\'s move');
    reading.observe(); frame(); frame();
    reading.reflow();
    assert.deepEqual([writes, room.top() - was], [[], 100], 'nothing scrolls past the end');
    reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });
    assert.equal(room.top(), was, 'a reply below: the place, as the feed reaches it again');
});

test('content closing above and below in frames of a fraction at the feed\'s end holds the line by all it lost, no pixel dropped', t => {
    // A card above and what lies below the view close together while the feed stands at its end: each frame the end pulls
    // the feed up by both, the line moves up by the card's share, and the rest cannot be taken back. The rows stay held
    // by the sum of what each frame left, not by each frame's whole pixels; a reply below brings the line back.
    const runs = { '2.3 and 1.4 px, 10 frames': [Array(10).fill(2.3), Array(10).fill(1.4)],
        'closing 240 and 120 px, 60 Hz': [easedSteps(240, 280, 60), easedSteps(120, 280, 60)] };
    for (const [name, [above, below]] of Object.entries(runs)) {
        const room = clampRoom(t, { gap: 0 }), { reading, writes, heard, frame, feed } = room;
        const was = room.top(), lost = below.reduce((sum, by) => sum + by, 0);
        above.forEach((by, i) => { room.shrink(by, below[i]); heard.resized(); reading.observe(); frame(); });
        frame();
        assert.ok(writes.length === 0 && Math.abs(room.top() - was - lost) < 1e-6, `${name}: held by ${room.top() - was}`);
        reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });
        assert.ok(Math.abs(room.top() - was) < 0.5, `${name}: back at ${room.top() - was} from the place read`);
    }
});

test('a scroll read with what grew is the reader\'s: its place is read as any, a reflow keeps it, the take-back\'s scroll moves nothing', t => {
    // A scroll no gesture made (a focus brought into view, find in page) and a change above the line found as its frame
    // reads it: the change is taken back by as much, and the scroll stays the reader's, its place read (the row read
    // before may now lie outside the view), never kept as the take-back's own; the take-back's own scroll, read next,
    // moves nothing. A size heard between the scroll's event and its frame, or before that event, the same.
    for (const how of ['found as its frame reads it', 'heard before its frame', 'heard before its event']) {
        const room = clampRoom(t, { gap: 100 }), { reading, writes, heard, frame, feed, searched } = room;
        const was = room.top(), found = searched.count;
        feed.scrollTop -= 450;  // a page back: the row read goes below the view
        if (how !== 'heard before its event') reading.observe();
        room.shrink(30);
        if (how !== 'found as its frame reads it') heard.resized();
        if (how === 'heard before its event') reading.observe();
        frame(); frame();
        const read = searched.count;
        assert.deepEqual([writes, room.top() - was, read > found], [[-30], 450, true], `${how}: the reader's place read`);
        reading.observe(); frame(); frame();  // the take-back's own scroll
        if (how === 'found as its frame reads it') assert.equal(searched.count, read, `${how}: its own scroll moves nothing`);
        reading.reflow();
        assert.deepEqual([writes, room.top() - was], [[-30], 450], `${how}: a reflow keeps the reader's place`);
    }
});

test('a reader\'s move the feed\'s end ends in the same layout is lost at most: the line stays between the two places', t => {
    // The feed read at 1000 with its end at 1200; the reader moves (100 px up to 900, or 50 px down to 1050), and before
    // that scroll is read 500 px above the line go in one layout: the end is now 700 and the feed stands there. Nothing
    // read tells the end's pull from the reader's move, ended at that end: the line keeps a place between where it was
    // read and where the reader moved it, never beyond either (it lands where it was read, the reader's move lost).
    for (const move of [-100, 50]) {
        const room = clampRoom(t, { scrollHeight: 1700, scrollTop: 1000, card: 600 }), { reading, writes, heard, frame, feed } = room;
        const was = room.top(), reader = was - move;
        feed.scrollTop += move; reading.observe();
        room.shrink(500);
        frame(); heard.resized(); frame();
        const at = room.top();
        assert.ok(writes.length === 1 && at >= Math.min(was, reader) && at <= Math.max(was, reader),
            `${move}: ${writes} put the line at ${at}, between ${was} and ${reader}`);
        reading.observe(); frame(); frame();
        reading.reflow();
        assert.deepEqual([writes.length, room.top()], [1, at], `${move}: kept`);
    }
});

test('rows laid out again once a moving width holds keep the line read when they shrink past the feed\'s end', t => {
    // The width_and_height replay session's own path and numbers: while the Project panel's width moved, rows
    // off the screen kept their size ([data-resizing]); once it held, they were laid out at the new width, 6528 px less
    // above the passage and 264 px less below it, 1380 px lying below the view. The end pulled the feed 5412 px up in that
    // layout; the reflow that re-applies the place takes back the 1116 px left, once.
    const room = clampRoom(t, { gap: 1380, scrollHeight: 12000, card: 7000 }), { reading, writes, frame, feed } = room;
    const was = room.top();
    let laidOut = false;
    feed.toggleAttribute = (name, on) => { if (name === 'data-resizing' && !on && !laidOut) { laidOut = true; room.shrink(6528, 264); } };
    const width = (value) => Object.assign(feed, { offsetWidth: value, clientWidth: value });
    width(380); reading.reflow(); frame();
    width(360); reading.reflow();
    for (let i = 0; i < 16 && !laidOut; i++) frame();
    assert.ok(laidOut, 'the width held: every row laid out again');
    assert.deepEqual([writes, room.top()], [[-1116], was], 'what the end\'s pull left, once');
    reading.observe(); frame(); frame();
    assert.deepEqual([writes, room.top()], [[-1116], was]);
});

// The line read is a box scrolled on its own (a full output, a Review detail) across the band's top, 300 px tall with
// 900 px of content inside.
function boxRoom(t) {
    const room = tallRoom(t);
    const { reading, frame, line, feed } = room;
    feed.ownerDocument.defaultView.getComputedStyle = node => ({ overflowAnchor: 'none', overflowY: node?.overflowY || 'visible',
        position: 'static' });
    const content = { parentElement: line, isConnected: true, inFeed: true, children: [],
        getBoundingClientRect: () => { const box = line.getBoundingClientRect();
            return { top: box.top - line.scrollTop, bottom: box.top - line.scrollTop + 900, left: 0, right: 400, width: 400, height: 900 }; } };
    Object.assign(line, { overflowY: 'auto', scrollTop: 100, scrollHeight: 900, clientHeight: 300, children: [content],
        contains: node => node === line || node === content, getClientRects: () => [line.getBoundingClientRect()],
        closest: () => null, matches: () => false, querySelectorAll: () => [], querySelector: () => null, dataset: {},
        classList: { contains: () => false } });
    reading.remember(true); frame(); frame();
    return { ...room, content };
}

test('a box scrolled on its own is the line read, never entered: its own scroll moves nothing outside it, whoever scrolled it', t => {
    // The line was once found inside the box, so the box's scroll with no gesture of the reader's (an
    // autoscroll while text is selected, a focus) read as geometry, and the next state poll took it back from the feed.
    for (const scroll of ['by the reader\'s wheel', 'by nothing the reader did', 'with the box itself the bookmark']) {
        const { reading, writes, frame, heard, line, content, feed, feedHeard, anchors } = boxRoom(t);
        if (scroll === 'with the box itself the bookmark') {
            // chat_render_batch.js: an entered Review detail or full output is itself the anchor.
            anchors.captureVisibleTimelineAnchor = () => ({ node: line, offset: line.getBoundingClientRect().top, historyId: 'chat:tall' });
            reading.remember(true); frame(); frame();
        }
        assert.equal(heard.heard().has(content), false, `${scroll}: nothing inside the box is heard`);
        const before = feed.scrollTop;
        if (scroll === 'by the reader\'s wheel') feedHeard.get('wheel')({ type: 'wheel', deltaY: 120, target: content, timeStamp: 100 });
        line.scrollTop += 120; feedHeard.get('scroll')({ target: line, timeStamp: 101 });
        frame(); frame();
        reading.mutate(() => true);  // a state poll or a live frame that changes nothing
        heard.resized(); frame(); frame();
        assert.deepEqual([writes, feed.scrollTop - before, line.scrollTop], [[], 0, 220], `${scroll}: the feed stays`);
    }
});

test('a box the reader scrolls stays where it is drawn when what lies outside it grows, its own scroll untouched', t => {
    const { writes, frame, heard, line, content, tall, above, below, feed, feedHeard } = boxRoom(t);
    feedHeard.get('wheel')({ type: 'wheel', deltaY: 120, target: content, timeStamp: 100 });
    line.scrollTop += 120; feedHeard.get('scroll')({ target: line, timeStamp: 101 });
    frame(); frame();
    const at = line.getBoundingClientRect().top;
    // A block above the box, inside its row, grows: the box is moved down by as much, no size of its own changing.
    above.height += 120; line.dy += 120; below.dy += 120; tall.height += 120; feed.scrollHeight += 120;
    heard.resized();
    assert.deepEqual([writes, line.getBoundingClientRect().top - at, line.scrollTop], [[120], 0, 220]);
    frame(); frame();
    assert.deepEqual(writes, [120], 'once');
});

test('a box the reader scrolled, hidden just before the feed is moved, has no place: nothing is taken back for its empty box', t => {
    // A disclosure closed over a scrolled block of text: the block stays in the page with no box, its rectangle all zero at
    // the page's origin. Measured as the bookmark, that would draw the feed down by where the block stood.
    for (const how of ['PageUp', 'wheel']) {
        const { writes, frame, line, content, tall, feed, feedHeard, key } = boxRoom(t);
        feed.scrollTop -= 180; feedHeard.get('scroll')({ target: feed, timeStamp: 90 }); frame(); frame();
        feedHeard.get('wheel')({ type: 'wheel', deltaY: 120, target: content, timeStamp: 100 });
        line.scrollTop += 120; feedHeard.get('scroll')({ target: line, timeStamp: 101 });
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        const at = tall.getBoundingClientRect().top;
        assert.ok(line.getBoundingClientRect().top > 0, 'the box stands inside the band');
        line.getBoundingClientRect = () => ({ top: 0, bottom: 0, left: 0, right: 0, width: 0, height: 0 });
        line.getClientRects = () => [];
        if (how === 'PageUp') key('PageUp'); else feedHeard.get('wheel')({ type: 'wheel', deltaY: -20, target: tall, timeStamp: 900 });
        frame();
        assert.deepEqual([writes, feed.style.drawn, tall.getBoundingClientRect().top], [[], 0, at], `${how}: nothing drawn`);
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([writes, feed.style.drawn, tall.getBoundingClientRect().top], [[], 0, at], `${how}: nor written`);
    }
});

// A row read that a long press scales about its middle (style.css [data-row-press]: 0.985 held, 1.012 lifted under its
// menu): drawn smaller or larger, laid out where it was. `reported`: the engine's computed
// transform is there to read (getComputedStyle), as in every engine; without it the stub only draws the row scaled.
function pressRoom(t, height, reported, { measured = true } = {}) {
    const room = growthRoom(t, { observers: true, measured });
    const { row, feed, reading, frame } = room;
    row.height = height; feed.scrollHeight += height;
    let scale = 1;
    row.getBoundingClientRect = () => {
        const top = row.y - feed.scrollTop, middle = top + row.height / 2, half = row.height * scale / 2;
        return { top: middle - half, bottom: middle + half, left: 0, right: 400, width: 400, height: row.height * scale };
    };
    if (reported) {
        feed.ownerDocument.defaultView.getComputedStyle = node => node === row && scale !== 1
            ? { overflowAnchor: 'none', transform: `matrix(${scale}, 0, 0, ${scale}, 0, 0)`, transformOrigin: `200px ${row.height / 2}px` }
            : { overflowAnchor: 'none' };
    }
    reading.remember(true); frame(); frame();
    room.heard.resized();  // the row's own height, set above, reported
    return { ...room, press: value => { scale = value; }, middle: () => { const r = row.getBoundingClientRect(); return (r.top + r.bottom) / 2; } };
}

test('a press that scales the row read moves nothing in the feed; growth under it is taken back by what grew alone', t => {
    // A state poll in each phase of a long press once wrote the transform's offset (+1/-1 for a 100 px
    // row, +7/-12 for a 900 px one); a feed scroll cancels a waiting press and closes an open row menu.
    for (const reported of [false, true]) for (const height of [100, 900]) {
        const { reading, writes, frame, feed, press, middle, heard } = pressRoom(t, height, reported);
        const at = feed.scrollTop, was = middle();
        for (const scale of [0.985, 1.012, 1]) {  // held, lifted under the menu, let go
            press(scale);
            reading.mutate(() => true);  // a state poll or a live frame meanwhile
            if (reported) heard.resized();  // and a size heard (no stub size changes with a transform)
            frame(); frame();
        }
        assert.deepEqual([writes, feed.scrollTop - at, middle() - was], [[], 0, 0], `${reported ? 'reported' : 'drawn only'}, ${height} px`);
    }
    const { writes, frame, feed, press, middle, heard, grow, reading } = pressRoom(t, 900, true);
    const was = middle();
    press(0.985);
    grow(150); heard.resized();  // a picture above gets its bytes while the row is held
    assert.deepEqual([writes, middle() - was], [[150], 0], 'by what grew, not by the press');
    press(1); reading.mutate(() => true); heard.resized(); frame(); frame();
    assert.deepEqual([writes, middle() - was], [[150], 0], 'let go: nothing more');
    assert.equal(feed.scrollTop, 1150);
});

// A row turned in place (its press or swipe state set, or its transform still easing back) in a feed no engine anchors
// (style.css), as in the real page (Blink's own anchoring was lost under such a row, however
// long it stayed turned, which the reading owner then had to hand on and off). `press`/`swipe` set a row's state in a
// task, `records` delivers that task's mutation records before its frame is laid out, `tick` is a frame: its callbacks,
// then the sizes heard. `styled`: whatever the owner sets on the feed itself (an attribute, a style property) besides the
// take-back it draws: the feed is the stylesheet's.
function turnRoom(t, { inline = '' } = {}) {
    const room = growthRoom(t, { anchoring: 'auto', observers: true });
    const { feed, row, picture, reading, heard, frame } = room;
    const queued = [], styled = [];
    let easing = [];
    feed.toggleAttribute = (name, on) => { styled.push([name, on]); };
    const { setProperty, removeProperty } = feed.style;
    if (inline) setProperty('overflow-anchor', inline);  // set by another part of the page, never by the owner
    feed.style.setProperty = (name, value) => { if (name !== '--feed-owed') styled.push([name, value]); setProperty(name, value); };
    feed.style.removeProperty = (name) => { if (name !== '--feed-owed') styled.push([name, null]); removeProperty(name); };
    row.getAnimations = () => easing;
    const tick = () => { frame(); heard.resized(); };
    reading.remember(true); reading.observe(); tick(); tick();  // the place, and the feed's scroll, read
    const turn = key => (value, node = row) => {
        if (value) node.dataset[key] = value; else delete node.dataset[key];
        queued.push([node, key === 'rowPress' ? 'data-row-press' : 'data-row-swipe']);
    };
    return { ...room, styled, tick, press: turn('rowPress'), swipe: turn('rowSwipe'),
        top: () => row.getBoundingClientRect().top,
        records: () => queued.splice(0).forEach(([node, name]) => heard.attributed(node, name)),
        ease: (on) => { easing = on ? [{ transitionProperty: 'transform' }] : []; },
        // A picture above the passage gets its bytes: every row after it moves down, laid out on the next frame.
        growAbove: (amount) => {
            picture.height += amount; feed.scrollHeight += amount;
            for (const node of feed.children) if (node !== picture && node.y > picture.y) node.y += amount;
        } };
}

test('a row pressed or swiped keeps the passage: what grows above meanwhile is taken back once, in its frame, the feed left as the stylesheet draws it', t => {
    // In Blink, a transform on the row read (held 0.985, lifted 1.012 under its menu,
    // swiped) turned the engine's own anchoring off for what grew above it: a picture that got its bytes meanwhile moved
    // the passage by its whole height. With no engine anchoring on the feed a turned row is no case of its own: the owner
    // takes what grows back as anywhere, before, during and after the turn, and sets nothing on the feed for it.
    for (const [kind, value] of [['press', 'hold'], ['press', 'lift'], ['swipe', 'drag'], ['swipe', 'settle']]) {
        const room = turnRoom(t), was = room.top(), name = `${kind} ${value}`;
        room[kind](value); room.records();  // the row turns: its task's records
        room.tick(); room.tick();
        room.growAbove(150); room.tick();  // 60 ms later a picture above gets its bytes
        assert.deepEqual([room.writes, room.top() - was], [[150], 0], `${name}: taken back once`);
        room.tick(); room.tick();
        assert.deepEqual(room.writes, [150], `${name}: nothing more`);
        room[kind](''); room.records();  // let go: at rest
        for (let i = 0; i < 3; i++) room.tick();
        room.growAbove(80); room.tick(); room.tick();
        assert.deepEqual([room.writes, room.top() - was, room.styled], [[150, 80], 0, []], `${name}: let go, the same owner`);
    }
});

test('growth in the very task that turns the row read is taken back by the place read before that task, not kept as the place', t => {
    // A row's records arrive after a layout change of the same task; the bookmark read before
    // the task is the place, never the layout that task already moved.
    for (const [kind, value] of [['press', 'hold'], ['swipe', 'drag']]) {
        const room = turnRoom(t), was = room.top();
        room[kind](value); room.growAbove(150);  // one task: the row turns and a picture above gets its bytes
        room.records();
        room.tick(); room.tick();
        assert.deepEqual([room.writes, room.top() - was, room.styled], [[150], 0, []], `${kind}: by the bookmark, once`);
    }
});

test('a row held still or easing back is nothing the owner waits on: what grows above is taken back at once, every time', t => {
    // Two cases an earlier version left to the engine: a press held still long after its transition ended, and a menu
    // closed while the row's lift still eases back after its state is gone (Chromium keeps that transition running).
    const room = turnRoom(t), was = room.top();
    room.press('hold'); room.records();
    for (let i = 0; i < 30; i++) room.tick();  // held still, its transition long over
    room.growAbove(150); room.tick();
    assert.deepEqual([room.writes, room.top() - was], [[150], 0], 'held still');
    room.press('lift'); room.records(); room.tick();
    room.press('release'); room.records(); room.tick();
    room.press(''); room.ease(true); room.records(); room.tick(); room.tick();  // its state gone, its lift easing back
    room.growAbove(90); room.tick();
    assert.deepEqual([room.writes, room.top() - was], [[150, 90], 0], 'easing back');
    room.ease(false); room.tick(); room.tick();
    room.growAbove(40); room.tick(); room.tick();
    assert.deepEqual([room.writes, room.top() - was, room.styled], [[150, 90, 40], 0, []], 'at rest');
});

// A row below the passage turned while a finger pans the feed. `how`: held, then a pan that lets it go
// with a picture above getting its bytes in that task ('same task') or in its first frame ('next frame'); its menu closed
// and the row easing back as a new finger pans ('eased'); or the same pan with nothing turned ('nothing turned').
function panRoom(t, how) {
    const room = turnRoom(t), was = room.top(), card = room.addRow({ historyId: 'chat:card', y: 1700, height: 80 });
    const touch = {
        down() {
            room.docHeard.get('touchstart')({ type: 'touchstart', target: card, touches: [{}] });
            room.feedHeard.get('touchstart')({ type: 'touchstart', target: card, touches: [{ clientX: 0, clientY: 300 }], timeStamp: 100 });
        },
        pan: () => room.feedHeard.get('touchmove')({ type: 'touchmove', target: card, touches: [{ clientX: 0, clientY: 270 }], timeStamp: 116 }),
        up: () => room.docHeard.get('touchend')({ type: 'touchend', target: card, touches: [] }) };
    if (how === 'eased') {
        room.press('lift', card); room.records(); room.tick();
        room.press('release', card); room.records(); room.tick();
        card.getAnimations = () => [{ transitionProperty: 'transform' }];
        room.press('', card); room.records(); room.tick();  // its state gone, easing back
        touch.down(); touch.pan(); room.tick();
        room.growAbove(150); room.tick();
    } else {
        touch.down();
        if (how !== 'nothing turned') { room.press('hold', card); room.records(); room.tick(); }
        touch.pan(); room.press('', card);  // the pan lets the held row go in its task
        if (how === 'next frame') requestAnimationFrame(() => room.growAbove(150));
        else room.growAbove(150);
        room.records(); room.tick();
    }
    // The finger lifts (a fling goes on); then the row comes to rest and that fling's scrolls end.
    const rest = () => {
        card.getAnimations = () => [];
        for (let i = 0; i < GLIDE_FRAMES; i++) room.tick();
    };
    return { ...room, was, card, lift: touch.up, rest };
}

test('a finger panning, a row below the passage turned or not, keeps the passage: what grows above is drawn back under the finger and written once its fling rests', t => {
    // With Playwright's Chromium and synthetic touch the passage once stood 150 px lower under the finger until it
    // lifted, then jumped back. A write under the finger's drag or fling stops it (WebKit): the
    // take-back is drawn on the rows in the frame that finds it, the passage where the reader holds it, and written into
    // the scroll in the task the drawing goes, once nothing moves the feed: nothing moves on screen either time.
    for (const how of ['same task', 'next frame', 'eased', 'nothing turned']) {
        const room = panRoom(t, how);
        assert.deepEqual([room.writes, room.top() - room.was, room.feed.style.drawn], [[], 0, -150], `${how}: drawn under the finger`);
        room.lift(); room.rest();
        assert.deepEqual([room.writes, room.top() - room.was, room.feed.style.drawn], [[150], 0, 0], `${how}: written once it rests`);
    }
    // Lifted while the row still eases back, or with nothing turned (a recorded run: 150 px under the finger, 90 under
    // its fling, 90 left once it rested): what grows under its fling is drawn too, and the whole written once it ends.
    for (const how of ['eased', 'nothing turned']) {
        const room = panRoom(t, how);
        room.lift(); room.growAbove(90); room.tick();
        assert.deepEqual([room.writes, room.top() - room.was, room.feed.style.drawn], [[], 0, -240], `${how}: the fling goes on: drawn`);
        room.rest();
        assert.deepEqual([room.writes, room.top() - room.was, room.styled], [[240], 0, []], `${how}: written once, when it rests`);
    }
});

test('a turned row taken out or hidden, a room hidden or left, or a navigation pending leaves nothing on the feed: the next growth is taken back at once', t => {
    // What the owner once held and handed back around a turned row ([data-anchor-held]) is gone: no path through a turn,
    // the room's leaving or a navigation leaves a state on the feed or a debt behind.
    for (const how of ['taken out', 'hidden', 'room hidden', 'left', 'navigation pending']) {
        const room = turnRoom(t);
        const card = room.addRow({ historyId: 'chat:card', y: 1700, height: 80 });  // below the passage
        room.press('hold', card); room.records(); room.tick();
        if (how === 'taken out') { card.isConnected = false; card.inFeed = false; }  // its press still set
        else if (how === 'hidden') card.getClientRects = () => [];
        else if (how === 'room hidden') room.show(false);
        else if (how === 'left') {
            room.reading.cancel(); room.reading.request();  // chat.js leave: the place kept, the room suspended
            room.show(false); room.reading.suspend();
        } else room.reading.request();
        room.tick(); room.tick();
        room.show(true);
        // Shown again, the place is read again: the feed's box come back reflows (chat.js's resize observer), a room
        // returned to resumes its place (chat.js resume).
        if (how === 'room hidden') room.reading.reflow();
        if (how === 'left') room.reading.position();
        room.press('', card); room.records();
        for (let i = 0; i < 4; i++) room.tick();
        const was = room.top(), writes = room.writes.length;
        room.press('hold'); room.records(); room.tick();
        room.growAbove(150); room.tick();
        assert.deepEqual([room.writes.slice(writes), room.top() - was, room.styled], [[150], 0, []], `${how}: a press after it`);
    }
    const room = turnRoom(t);
    room.reading.stick = true;
    room.press('hold'); room.records(); room.tick();
    assert.deepEqual(room.styled, [], 'following the newest message: nothing set on the feed');
});

test('a row still turned when its place is read again keeps it as any: after a place pending, and after the room was left', t => {
    // A place pending (a document over the room closes: keepPlace), or a room left with a row still turned (lifted here;
    // Back gives an open menu its Escape before it pops the room, layers.js, so Back leaves it easing back) and shown
    // again with that row unchanged: once the place is read again (chat.js leave, resume), what grows above is taken back.
    for (const how of ['place pending', 'left and shown again']) {
        const room = turnRoom(t), was = room.top();
        room.press(how === 'place pending' ? 'hold' : 'lift'); room.records(); room.tick();
        if (how === 'place pending') room.reading.request();
        else {
            room.reading.cancel(); room.reading.request();  // leave(): the place kept, then the room suspended as it goes
            room.show(false); room.reading.suspend();
            room.tick(); room.tick();
            room.show(true); room.reading.position();  // stay, then resume: the place read again
        }
        for (let i = 0; i < 4; i++) room.tick();
        room.growAbove(150); room.tick();
        assert.deepEqual([room.writes, room.top() - was, room.styled], [[150], 0, []], `${how}: what grows above is taken back once`);
    }
});

test('an overflow-anchor set on the feed by another part of the page survives a row turned and let go: the owner writes its drawn take-back alone', t => {
    // The keyboard once set it inline for two frames (keyboard_viewport.js): the feed's own value is the stylesheet's or
    // whoever set it, the owner keeping the place before, during and after the press (in Blink, every case moved 0 px).
    const room = turnRoom(t, { inline: 'none' }), was = room.top();
    room.press('hold'); room.records(); room.tick();
    room.growAbove(150); room.tick();
    room.press(''); room.records();
    for (let i = 0; i < 3; i++) room.tick();
    room.growAbove(60); room.tick();
    assert.deepEqual([room.writes, room.top() - was, room.styled, room.feed.style.getPropertyValue('overflow-anchor')],
        [[150, 60], 0, [], 'none']);
});

test('a box\'s first report is spent in its batch whatever came before it: its next change, of a fraction, is heard and its part carried', t => {
    // In a batch whose first box changed, the first report of a box after it was once left due, so that box's
    // next change of less than a pixel was taken for its first report and not heard; a scroll read then kept the moved
    // line as the place, the part lost.
    const { feed, row, picture, writes, frame, heard, reading, addRow } = growthRoom(t, { observers: true });
    frame(); heard.resized();  // the first reports of the boxes handed over
    // A box put in above the line, filling a gap (nothing moves): handed over on the next frame, its first report due.
    const box = addRow({ y: picture.y + 200, height: 49.6 });
    feed.children.splice(feed.children.indexOf(box), 1); feed.children.splice(feed.children.indexOf(row), 0, box);
    heard.listed(); frame();
    assert.ok(heard.heard().has(box), 'the box put in is heard');
    const at = row.getBoundingClientRect().top;
    picture.height += 30; box.y += 30; row.y += 30; feed.scrollHeight += 30;
    heard.resized([picture, box]);  // one batch: the picture grew by 30 px, and the box's first report
    assert.deepEqual([writes, row.getBoundingClientRect().top - at], [[30], 0]);
    // The box grows by 0.4 px, its whole pixels unchanged (50): heard, the part carried.
    box.height += 0.4; row.y += 0.4; feed.scrollHeight += 0.4; heard.resized([box]); frame();
    feed.scrollTop += 20; reading.observe(); frame();  // the reader scrolls 20 px: the place read again
    box.height += 0.4; row.y += 0.4; feed.scrollHeight += 0.4; heard.resized([box]); frame();
    assert.deepEqual(writes, [30, 1], 'the two parts, 0.8 px, taken back as one pixel');
    assert.ok(Math.abs(row.getBoundingClientRect().top - (at - 20)) < 0.5, 'the line within half a pixel of its place');
});

test('a room left, shown or not, hears nothing at once; shown again, its boxes are handed over anew', t => {
    // A room left once kept its observers until their next report.
    for (const shown of [true, false]) {
        const { reading, frame, heard, show, row } = growthRoom(t, { observers: true });
        frame(); heard.resized();
        assert.ok(heard.heard().has(row));
        show(shown); reading.suspend();
        assert.equal(heard.heard().size, 0, `left ${shown ? 'shown' : 'hidden'}: nothing heard at once`);
        show(true); reading.reflow(); frame();
        assert.ok(heard.heard().has(row), 'shown again: heard again');
    }
});

test('a place pending hears nothing at once; read again, its boxes are handed over anew', t => {
    // A navigation pending once kept its observers until their next report.
    const { reading, frame, heard, row } = growthRoom(t, { observers: true });
    reading.observe(); frame();  // the feed's scroll read: the place a navigation returns to
    reading.request();
    assert.equal(heard.heard().size, 0, 'a place pending hears nothing at once');
    frame(); frame(); frame();
    assert.ok(heard.heard().has(row), 'the place read again: heard again');
    reading.capture()();
    assert.equal(heard.heard().size, 0, 'a captured place put back is pending: nothing heard');
    frame(); frame(); frame();
    assert.ok(heard.heard().has(row));
});

// A band that ends above what follows the line read in its row: nothing of it shows.
const shortBand = t => growthRoom(t, { observers: true, band: () => ({ top: 0, bottom: 200 }) });

test('a line read hidden, taken out or replaced has no geometry of its own: what followed it and shows stays, else the row; the line found again is heard', t => {
    // An all-zero hidden box must not read as moved (a write of 80 px), and a line taken out outside any write
    // (widgets.js patches a widget's parts in place) must leave the place heard. What followed the line in its row and
    // showed in the band is still the passage read: it stays where it was seen; with nothing of it shown, the row
    // stays.
    for (const shows of [true, false]) for (const how of ['hidden', 'taken out', 'replaced, its height kept']) {
        const { reading, writes, frame, heard, tall, above, line, below, picture, feed } = tallRoom(t, shows ? undefined : shortBand(t));
        const name = `${how}${shows ? '' : ', what followed it not shown'}`;
        const rowAt = tall.getBoundingClientRect().top, belowAt = below.getBoundingClientRect().top, scrollAt = feed.scrollTop;
        let next = below;
        if (how === 'hidden') {  // display: none, still connected: an all-zero box at the page's origin
            line.getBoundingClientRect = () => ({ top: 0, bottom: 0, left: 0, right: 0, width: 0, height: 0 });
            line.getClientRects = () => [];
            line.height = 0; below.dy -= 300; tall.height -= 300; feed.scrollHeight -= 300;
            heard.resized();
        } else {
            line.isConnected = false; line.inFeed = false; line.parentElement = null;
            if (how === 'taken out') {
                tall.children = [above, below]; below.dy -= 300; tall.height -= 300; feed.scrollHeight -= 300;
                heard.listed(); heard.resized();
            } else {
                next = { parentElement: tall, isConnected: true, inFeed: true, dy: line.dy, height: line.height, children: [],
                    getBoundingClientRect: () => ({ top: tall.y + next.dy - feed.scrollTop, bottom: tall.y + next.dy + next.height - feed.scrollTop,
                        left: 0, right: 400, width: 400, height: next.height }) };
                tall.children = [above, next, below];
                heard.listed();  // no size changes: only the list change is heard
            }
        }
        frame(); frame();
        if (shows && how !== 'replaced, its height kept') {
            assert.deepEqual([writes, below.getBoundingClientRect().top], [[-300], belowAt], `${name}: what followed it stays`);
        } else assert.deepEqual([writes, feed.scrollTop, tall.getBoundingClientRect().top], [[], scrollAt, rowAt], `${name}: nothing taken back`);
        assert.ok(heard.heard().has(next) && !heard.heard().has(line) || how === 'hidden', `${name}: the line found again is heard`);
        assert.ok(reading.held, `${name}: held, by a line heard`);
        const at = next.getBoundingClientRect().top, written = writes.length;
        picture.height += 150; tall.y += 150; feed.scrollHeight += 150; heard.resized();
        assert.deepEqual([writes.slice(written), next.getBoundingClientRect().top - at], [[150], 0], `${name}: growth above the line found again`);
    }
});

test('a write that grows a box inside the row read above its line keeps the line; a node it keeps or excludes as before; a line it takes out leaves what followed it', t => {
    // A wrapped write (a diagram refitting, chat.js onDomWrite through chat_markdown.js) must not put the row back: the
    // paragraph read below the diagram, in the same tall message, would move by the refit.
    {
        const { reading, tall, above, line, below, feed } = tallRoom(t);
        const at = line.getBoundingClientRect().top;
        reading.mutate(() => { above.height += 120; line.dy += 120; below.dy += 120; tall.height += 120; feed.scrollHeight += 120; return true; });
        assert.equal(line.getBoundingClientRect().top, at, 'the words below the diagram stay');
    }
    {
        const { reading, tall, line, below, feed } = tallRoom(t);
        below.getClientRects = () => [below.getBoundingClientRect()];
        const at = below.getBoundingClientRect().top;
        reading.mutate(() => { line.height += 50; below.dy += 50; tall.height += 50; feed.scrollHeight += 50; return true; }, { keep: below });
        assert.equal(below.getBoundingClientRect().top, at, 'the node a write keeps stays, the line read inside the row moving');
    }
    {
        const { reading, tall, above, line, below, feed } = tallRoom(t);
        line.contains = node => node === line;
        const rowAt = tall.getBoundingClientRect().top;
        reading.mutate(() => { above.height += 120; line.dy += 120; below.dy += 120; tall.height += 120; feed.scrollHeight += 120; return true; },
            { excludeAnchorNode: line });
        assert.equal(tall.getBoundingClientRect().top, rowAt, 'a line the write excludes is not kept: its row is put back');
    }
    for (const shows of [true, false]) {
        const { reading, tall, above, line, below, feed } = tallRoom(t, shows ? undefined : shortBand(t));
        const rowAt = tall.getBoundingClientRect().top, belowAt = below.getBoundingClientRect().top;
        reading.mutate(() => {
            line.isConnected = false; line.inFeed = false; line.parentElement = null;
            tall.children = [above, below]; below.dy -= 300; tall.height -= 300; feed.scrollHeight -= 300; return true;
        });
        if (shows) assert.equal(below.getBoundingClientRect().top, belowAt, 'a line the write takes out: what followed it and shows stays');
        else assert.equal(tall.getBoundingClientRect().top, rowAt, 'with nothing after it shown, its row is put back');
    }
});

test('growth under a key\'s, a finger\'s or a wheel\'s animation, up or down, is drawn back in its frame and written once it ends', t => {
    // When only a downward animation was owed, what grew under PageUp or an upward fling was written at once,
    // stopping the animation short; under a trackpad's glide, either way, it left the feed blank in WebKit (bug 262287).
    for (const input of ['PageUp', 'PageDown', 'finger up', 'finger down', 'wheel up', 'wheel down']) {
        const { row, reading, writes, frame, grow, feed, wheel, key, feedHeard, docHeard } = growthRoom(t);
        const direction = /up|Up/.test(input) ? -1 : 1, finger = input.startsWith('finger');
        if (input.startsWith('wheel')) wheel(20 * direction);
        else if (finger) {
            docHeard.get('touchstart')({ type: 'touchstart', target: row, touches: [{}] });
            feedHeard.get('touchstart')({ type: 'touchstart', target: row, touches: [{ clientX: 0, clientY: 300 }], timeStamp: 100 });
            feedHeard.get('touchmove')({ type: 'touchmove', target: row, touches: [{ clientX: 0, clientY: 300 - 30 * direction }], timeStamp: 116 });
        } else key(input);
        frame();
        for (let step = 1; step <= 3; step++) {
            feed.scrollTop += 20 * direction;
            if (step === 1) grow(150);
            reading.observe(); frame();
        }
        if (finger) docHeard.get('touchend')({ type: 'touchend', target: row, touches: [] });  // the fling goes on
        assert.deepEqual([writes, feed.style.drawn, row.getBoundingClientRect().top], [[], -150, 390 - 60 * direction], `${input}: under the animation`);
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual(writes, [150], `${input}: put back once, by as much`);
        assert.equal(row.getBoundingClientRect().top, 390 - 60 * direction, `${input}: the row read moved by the scroll alone`);
    }
});

test('an older page landing under a wheel on its way to the top opens as soon as the top is reached, the wheel still turning', t => {
    // Drawn back under the wheel, the page lies above where the scroll can go. Steps that turn on against the top move
    // nothing, so nothing waits for them to end: the page's room is written there and the next step goes on into it.
    const { row, reading, writes, frame, grow, feed, wheel } = growthRoom(t, { scrollTop: 60 });
    const step = by => {  // against the top an engine moves nothing and reports no scroll
        const top = Math.max(0, feed.scrollTop - by), moved = top !== feed.scrollTop;
        wheel(-20); feed.scrollTop = top; if (moved) reading.observe(); frame();
    };
    step(20);
    reading.mutate(() => { grow(700); return true; });
    assert.deepEqual([writes, feed.style.drawn, row.getBoundingClientRect().top], [[], -700, 410], 'drawn, the row read where the step left it');
    step(20); step(20);
    assert.deepEqual([feed.scrollTop, writes], [0, []], 'the top reached, still drawn');
    let turns = 0;
    while (feed.style.drawn && turns < GLIDE_FRAMES) { step(0); turns++; }
    assert.deepEqual([writes, feed.scrollTop, row.getBoundingClientRect().top], [[700], 700, 450], 'written, nothing moved on screen');
    assert.ok(turns <= 4, `within a few frames of a wheel still turning: ${turns}`);
    // That step's own frame comes after the rest that wrote the room: a wheel that stops on it owes nothing.
    reading.observe(); for (let i = 0; i < 4; i++) frame();
    assert.equal(reading.resting, true, 'a wheel that stops there leaves the feed at rest');
    grow(30); reading.observe(); frame(); frame();
    assert.deepEqual([writes, feed.style.drawn, row.getBoundingClientRect().top], [[700, 30], 0, 450], 'what grows next is written at once');
    step(20);
    assert.deepEqual([feed.scrollTop, row.getBoundingClientRect().top], [710, 470], 'one that goes on, goes on into the page');
});

test('an upward key from the newest message is not followed back while its first scrolls are near the end; what grows under it waits', t => {
    const room = growthRoom(t);
    const { feed, reading, frame, key, feedHeard, writes, addRow } = room;
    const end = addRow({ historyId: 'chat:end', y: 3200, height: 300 });
    feed.scrollTop = 3000; reading.stick = true; reading.scroll(); frame(); frame();
    key('PageUp'); frame();
    assert.equal(reading.stick, false, 'the key turns away from the newest message');
    for (let step = 1; step <= 3; step++) {
        feed.scrollTop -= 10;
        if (step === 2) { room.picture.height += 150; room.row.y += 150; end.y += 150; feed.scrollHeight += 150; }
        reading.observe(); frame();
        assert.equal(reading.stick, false, `${10 * step} px from the end: not followed back`);
    }
    assert.deepEqual(writes, [], 'nothing written under the key\'s animation');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([writes, reading.stick, end.getBoundingClientRect().top], [[150], false, 230],
        'what grew put back once it ends: the row read moved by the key\'s 30 px alone');
});

test('each box is handed to the observer once, by its border box; its first report of a size unchanged since is no layout', t => {
    const { reading, writes, frame, heard, margin } = growthRoom(t, { observers: true });
    frame();
    assert.deepEqual(heard.boxes(), ['border-box'], 'the box a transform never changes');
    const handed = heard.handed();
    reading.mutate(() => true); frame(); frame();
    assert.equal(heard.handed(), handed, 'the place read again among the same boxes hands nothing over again');
    // An observer reports each box once as it is handed over. A margin meanwhile, which no size explains, is no
    // geometry to take back on that report.
    margin(60); heard.resized();
    assert.deepEqual(writes, [], 'a first report of an unchanged size takes nothing back');
});

test('a room not shown hears nothing; shown again, the place is put back and heard again', t => {
    const { row, reading, writes, frame, heard, grow, show } = growthRoom(t, { observers: true });
    frame(); heard.resized();
    const at = row.getBoundingClientRect().top;
    show(false); heard.resized();  // the observer's next report finds the room not shown
    assert.equal(heard.heard().size, 0, 'nothing heard in a room not shown');
    grow(150);  // a picture above gets its bytes meanwhile
    assert.deepEqual(writes, []);
    show(true); reading.reflow();  // shown again, the room's box reflows
    assert.equal(row.getBoundingClientRect().top, at, 'the place put back');
    frame();
    assert.ok(heard.heard().has(row), 'and heard again');
    grow(30); heard.resized();
    assert.equal(row.getBoundingClientRect().top, at);
});

test('a line replaced in place by a box of its size leaves what followed it the passage, and what grows in the new box above it is taken back', t => {
    const { writes, frame, heard, feed, tall, above, line, below } = tallRoom(t);
    const at = below.getBoundingClientRect().top;
    const copy = { parentElement: tall, isConnected: true, inFeed: true, dy: line.dy, height: line.height, children: [],
        getBoundingClientRect: () => ({ top: tall.y + copy.dy - feed.scrollTop, bottom: tall.y + copy.dy + copy.height - feed.scrollTop,
            left: 0, right: 400, width: 400, height: copy.height }) };
    tall.children = [above, copy, below];
    Object.assign(line, { isConnected: false, inFeed: false, parentElement: null });
    heard.listed(); frame(); frame();
    assert.deepEqual([writes, below.getBoundingClientRect().top], [[], at], 'replaced with no move: nothing written');
    copy.height += 60; below.dy += 60; tall.height += 60; feed.scrollHeight += 60; heard.resized();
    assert.deepEqual([writes, below.getBoundingClientRect().top], [[60], at], 'the new box grows above what followed: taken back');
});

test('a press on the feed itself: growth before it moves the feed is taken back and carried with the press; once it drags, nothing on its way is', t => {
    const { row, feed, reading, writes, frame, heard, grow, docHeard } = growthRoom(t, { observers: true });
    frame(); heard.resized();
    const at = row.getBoundingClientRect().top;
    docHeard.get('pointerdown')({ type: 'pointerdown', target: feed, button: 0, pointerType: 'mouse', pointerId: 3 });
    grow(60); heard.resized();
    assert.deepEqual([writes, row.getBoundingClientRect().top], [[60], at], 'taken back: the press has moved nothing yet');
    reading.observe(); frame();  // the take-back's own scroll is no drag
    feed.scrollTop -= 100; reading.observe(); frame();  // the scrollbar dragged up
    grow(40); heard.resized();
    assert.deepEqual([writes, row.getBoundingClientRect().top], [[60], at + 140], 'the drag decides where the feed is');
    docHeard.get('pointerup')({ type: 'pointerup', target: feed, pointerId: 3 });
    for (let i = 0; i < SETTLE_FRAMES; i++) frame();
    assert.deepEqual([writes, reading.stick], [[60], false], 'nor once it lets go');
});

// A reader at the feed's top, the line read just below the band's top (`text`, under `lead`), flung there by a finger;
// `grow` makes `lead` taller, everything after it moving down.
function topRoom(t, alive = () => true) {
    const room = growthRoom(t, { observers: true, alive, band: () => ({ top: 110, bottom: 500 }) });
    const { feed, reading, frame, heard, addRow, finger, picture, row } = room;
    const lead = addRow({ historyId: 'chat:lead', y: 0, height: 40 }), text = addRow({ historyId: 'chat:text', y: 120, height: 200 });
    const grow = by => { lead.height += by; for (const box of [text, picture, row]) box.y += by; feed.scrollHeight += by; };
    frame(); heard.resized();
    finger('touchstart', 300); finger('touchmove', 340); frame();
    feed.scrollTop -= 40; reading.observe(); frame();
    finger('touchend');
    for (const top of [500, 0]) { feed.scrollTop = top; reading.observe(); frame(); }
    return { ...room, lead, text, grow };
}

test('Home under a rubber band writes what was drawn and lands on the start; a room disposed under one leaves no frame', t => {
    for (const apex of [APEX_FRAMES, LONG_APEX]) for (const how of ['Home', 'disposed']) {
        let living = true;
        const { feed, reading, writes, frame, frames, heard, stretch, key, lead, grow } = topRoom(t, () => living);
        grow(150); heard.resized([lead]);  // drawn: the fling still moves the feed
        stretch(-40); reading.observe();
        for (let i = 0; i < apex; i++) frame();  // its apex, still out of range
        if (how === 'Home') {
            key('Home'); frame();
            feed.scrollTop = 0; reading.observe();  // the key's own glide to the start
        } else { living = false; stretch(-20); reading.observe(); }
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([writes, feed.style.drawn, frames.length], [how === 'Home' ? [150] : [], how === 'Home' ? 0 : -150, 0],
            `${how}, its apex ${apex} frames`);
    }
});

// A reader following the newest message (`last`, the feed's last row, 200 px) at the feed's end (3000 of 3500).
// `hold(how)`: a finger on the page, or a primary button held on what the feed shows (text being selected), until
// `release(how)`; `gap()`: how far the feed's end lies below the view.
const HOLDS = ['a finger', 'a held press'];
function followRoom(t, options = {}) {
    const room = growthRoom(t, { observers: true, ...options });
    const { feed, reading, frame, addRow, docHeard } = room;
    const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
    feed.scrollTop = feed.scrollHeight - feed.clientHeight;
    reading.stick = true; reading.scroll(); frame(); frame();
    const touch = how => how === 'a finger';
    return { ...room, last,
        gap: () => feed.scrollHeight - feed.clientHeight - feed.scrollTop,
        hold: how => (touch(how)
            ? docHeard.get('touchstart')({ type: 'touchstart', target: last, touches: [{ clientX: 150, clientY: 300 }] })
            : docHeard.get('pointerdown')({ type: 'pointerdown', target: last, button: 0, pointerType: 'mouse', pointerId: 7 })),
        release: how => (touch(how)
            ? docHeard.get('touchend')({ type: 'touchend', target: last, touches: [] })
            : docHeard.get('pointerup')({ type: 'pointerup', target: last, pointerId: 7 })) };
}

test('a move that is no gesture ends following once it leaves the end by more than 48 px, whatever grew meanwhile', t => {
    for (const [up, grows, stays] of [[48, 0, true], [49, 100, false]]) {
        const { feed, reading, frame, heard, last, writes } = followRoom(t);
        feed.scrollTop -= up; reading.observe();  // find in page, a focus brought into view
        const near = reading.nearBottom();  // the end's own pull, read before its sizes
        last.height += grows; feed.scrollHeight += grows;
        frame(); heard.resized();
        assert.deepEqual([near, reading.stick, writes], [stays, stays, []], `${up} px up, the end ${grows} px further`);
    }
});

test('focus revealing an earlier line before a downward wheel frame wins over follow', t => {
    const { feed, reading, frame, wheel, last, gap, feedHeard } = followRoom(t);
    wheel(80);
    feedHeard.get('focusin')({ type: 'focusin', target: last });
    feed.scrollTop -= 250; reading.observe();
    frame(); frame();
    reading.mutate(() => { feed.scrollHeight += 120; return true; }, { remoteContent: true });
    assert.deepEqual([reading.stick, gap()], [false, 370]);
});

test('a finger starting between rows keeps the live edge through a downward gesture', t => {
    const { feed, reading, frame, gap, docHeard, feedHeard } = followRoom(t);
    const pointer = { target: feed, pointerId: 7, pointerType: 'touch', button: 0 };
    docHeard.get('pointerdown')({ ...pointer, type: 'pointerdown' });
    const start = { type: 'touchstart', target: feed, touches: [{ clientY: 300, clientX: 100 }] };
    docHeard.get('touchstart')(start); feedHeard.get('touchstart')(start);
    feedHeard.get('touchmove')({ type: 'touchmove', target: feed, touches: [{ clientY: 220, clientX: 100 }] });
    docHeard.get('pointercancel')({ ...pointer, type: 'pointercancel' });
    reading.mutate(() => { feed.scrollHeight += 120; return true; }, { remoteContent: true });
    frame();
    assert.equal(gap(), 120, 'no pull under a held finger');
    docHeard.get('touchend')({ type: 'touchend', target: feed, touches: [] });
    for (let i = 0; i < 16; i++) frame();
    assert.deepEqual([reading.stick, gap()], [true, 0]);
});

test('a focus brought into view leaves the end at once, whatever grows with it', t => {
    const { feed, reading, frame, heard, last, writes, gap, feedHeard } = followRoom(t);
    feedHeard.get('focusin')?.({ type: 'focusin', target: last });  // Tab to a control in the last row
    feed.scrollTop -= 30; reading.observe();  // the engine brings it into view
    last.height += 120; feed.scrollHeight += 120;
    frame(); heard.resized();
    assert.deepEqual([reading.stick, writes, gap()], [false, [], 150]);
});

// ---- Regressions: each test below fails on an earlier version of the module and passes on this one.

test('a row turned again and again while the feed\'s end holds the line below its place keeps the hold once, never doubled', t => {
    // Each press or swipe once took the hold for the turning task's own move and kept it as held too
    // (100, 200, 400 px); a reply below then lifted the line past its place by all of it. The hold is the owner's alone.
    for (const [kind, value] of [['press', 'hold'], ['swipe', 'drag']]) {
        const room = turnRoom(t), { feed, reading, writes, tick, records } = room;
        // At the feed's end what lies below the view goes: the end pulls the feed up 100 px, the line 100 px below its place.
        feed.scrollHeight = feed.scrollTop + feed.clientHeight;
        endKept(feed);
        const was = room.top();
        feed.scrollHeight -= 100; reading.observe(); tick(); tick();
        assert.equal(room.top() - was, 100, `${kind}: held below its place`);
        for (let turn = 0; turn < 3; turn++) {
            room[kind](value); records(); tick(); tick();
            room[kind](''); records();
            for (let i = 0; i < 3; i++) tick();
        }
        assert.deepEqual([writes, room.top() - was, room.styled], [[], 100, []], `${kind}: still held by 100 px`);
        reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });  // a reply below
        assert.equal(room.top(), was, `${kind}: a reply below brings the line to its place, not past it`);
    }
});

test('the end\'s hold passes through a row turned and let go: room below given back under the turn and after it; a reader\'s move ends the rest', t => {
    // The take-backs and the end's hold are one owner's, so a turn between two releases neither doubles nor
    // drops the hold; the reader's own wheel step ends what is left, with no jump when room appears later.
    const room = turnRoom(t), { feed, reading, writes, tick, records, addRow, row, heard, wheel } = room;
    const last = addRow({ historyId: 'chat:last', y: row.y + 110, height: 100 });
    feed.scrollHeight = feed.scrollTop + feed.clientHeight;
    endKept(feed);
    reading.observe(); tick(); tick();
    const was = room.top();
    feed.scrollHeight -= 100; reading.observe(); tick(); tick();
    room.press('hold'); records(); tick();
    last.height += 40; feed.scrollHeight += 40; heard.resized([last]);
    assert.deepEqual([writes, room.top() - was], [[40], 60], 'under the turn: as far as the room below reaches');
    room.press(''); records();
    for (let i = 0; i < 3; i++) tick();
    last.height += 30; feed.scrollHeight += 30; heard.resized([last]);
    assert.deepEqual([writes, room.top() - was, room.styled], [[40, 30], 30, []], 'let go: the rest as room appears');
    wheel(-20); feed.scrollTop -= 20; reading.observe(); tick(); tick();
    last.height += 100; feed.scrollHeight += 100; heard.resized([last]);
    assert.deepEqual([writes, room.top() - was], [[40, 30], 50], 'the reader\'s move ends the hold: nothing jumps');
});

test('a pressed row is measured where it lies: polls under the press at the feed\'s end, a reflow after a take-back under it, a reply, move nothing', t => {
    // The end's hold, a row still placed and a take-back's bookmark once read the row as drawn while it was
    // scaled. At the feed's end a poll under the press held the line by the transform's offset and a reply below lifted
    // it by as much; a take-back under the press left the bookmark where the row was drawn, which a reflow put back.
    {
        const { reading, writes, frame, feed, press, middle, heard, row } = pressRoom(t, 900, true);
        feed.scrollHeight = row.y + row.height + 10;  // the row read ends the feed
        feed.scrollTop = feed.scrollHeight - feed.clientHeight;
        endKept(feed);
        reading.observe(); frame(); frame(); heard.resized();
        const at = feed.scrollTop, was = middle();
        for (const scale of [0.985, 1.012, 1]) { press(scale); reading.mutate(() => true); heard.resized(); frame(); frame(); }
        reading.reflow();
        reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });
        assert.deepEqual([writes, feed.scrollTop - at, middle() - was], [[], 0, 0], 'at the feed\'s end');
    }
    {
        const { reading, writes, press, middle, heard, grow } = pressRoom(t, 900, true);
        const was = middle();
        press(0.985); grow(150); heard.resized();
        press(1); reading.reflow();
        assert.deepEqual([writes, middle() - was], [[150], 0], 'a reflow after the press');
    }
});

test('the bookmark measures a pressed row by the reading owner\'s measure: without it a poll under the press moves the passage once let go', t => {
    // The narrow negative control of the one measure (chat.js hands the bookmark `reading.flowTop`): a bookmark that reads
    // the row as drawn, captured by a poll while it is held, puts the row back by the press's offset at the next reflow.
    for (const measured of [true, false]) {
        const { reading, writes, frame, press, middle, heard } = pressRoom(t, 900, true, { measured });
        const was = middle();
        press(0.985); reading.mutate(() => true); heard.resized(); frame(); frame();
        press(1); reading.reflow();
        const moved = middle() - was;
        assert.deepEqual(writes, [], `measured ${measured}`);
        if (measured) assert.equal(moved, 0, 'one measure: nothing moves');
        else assert.ok(Math.abs(moved - 6.75) < 1e-6, `the bookmark as drawn: the press's offset, ${moved}`);
    }
});

test('growth inside the tall row read, in the task that turns that row, is taken back by the line read before that task', t => {
    // In a paired Chromium check, a block above the line read grew 180 px in the very task that turned its
    // row; the bookmark's row kept its top, so nothing was taken back and the line read moved by the growth.
    for (const [kind, value] of [['press', 'hold'], ['swipe', 'drag']]) {
        const room = tallRoom(t, turnRoom(t)), { reading, writes, tick, records, tall, above, line, below, feed } = room;
        reading.observe(); tick(); tick();  // the place read where the engine anchors the feed
        const at = line.getBoundingClientRect().top;
        room[kind](value, tall);
        above.height += 180; line.dy += 180; below.dy += 180; tall.height += 180; feed.scrollHeight += 180;  // that task
        records(); tick(); tick();
        assert.deepEqual([writes, line.getBoundingClientRect().top - at], [[180], 0], `${kind}: the line read stays`);
        room[kind]('', tall); records();
        for (let i = 0; i < 3; i++) tick();
        assert.deepEqual([writes, line.getBoundingClientRect().top - at, room.styled], [[180], 0, []], `${kind}: let go`);
    }
});

test('a reader following the newest message keeps following through a poll before what grew is heard, and under a finger or a press until it lets go', t => {
    // Following was once read again from the gap at each write: the newest row grew 200 px before a state
    // poll, and the poll ended following with no move of the reader's (under a still finger or a held press, the same).
    for (const anchoring of ['none', 'auto']) for (const hold of ['nothing', 'a finger', 'a held press']) {
        const { feed, reading, writes, frame, heard, addRow, docHeard } = growthRoom(t, { observers: true, anchoring });
        const end = () => feed.scrollHeight - feed.scrollTop - feed.clientHeight, name = `${anchoring}, ${hold}`;
        const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
        feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
        if (hold === 'a finger') docHeard.get('touchstart')({ type: 'touchstart', target: last, touches: [{}] });
        if (hold === 'a held press') {
            docHeard.get('pointerdown')({ type: 'pointerdown', target: last, button: 0, pointerType: 'mouse', pointerId: 7 });
        }
        last.height += 200; feed.scrollHeight += 200;  // its video learns its size
        reading.mutate(() => true);  // a state poll before that size is heard
        assert.equal(reading.stick, true, `${name}: still following`);
        heard.resized();
        assert.deepEqual([writes, end()], hold === 'nothing' ? [[200], 0] : [[], 200], `${name}: the end`);
        if (hold === 'a finger') docHeard.get('touchend')({ type: 'touchend', target: last, touches: [] });
        if (hold === 'a held press') docHeard.get('pointerup')({ type: 'pointerup', target: last, pointerId: 7 });
        frame(); frame(); frame();
        assert.deepEqual([writes, end(), reading.stick], [[200], 0, true], `${name}: kept`);
    }
});

test('a move away from the end that no gesture made ends following once it is read: a write, a reflow, a load or a saved place keep the passage', t => {
    // Find in page or a focus brought into view moves the feed with no gesture, back from the end or on short of an end
    // that moved first: from that move's own frame the end is no longer kept, and whatever comes next keeps the passage
    // where the reader was moved (as a reader short of the end at a write always was: chat_instance_dom.test.js).
    // When only a write ended it, a reflow before one (a picture's load, a refit) sent the reader back to
    // the end, and a place saved meanwhile (the room left, Back) returned there.
    for (const anchoring of ['none', 'auto']) for (const move of [-600, 300]) {
        for (const then of ['growth and a write', 'a reflow', 'a picture\'s load', 'a place pending', 'a place saved']) {
            const { feed, reading, writes, frame, heard, addRow } = growthRoom(t, { observers: true, anchoring });
            addRow({ historyId: 'chat:older', y: 2500, height: 150 });
            const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
            feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
            heard.resized();
            if (move > 0) { last.height += 600; feed.scrollHeight += 600; }  // the end moves on, not heard yet
            feed.scrollTop += move; reading.observe(); frame();
            const at = feed.scrollTop, name = `${anchoring}, ${move}, ${then}`;
            assert.equal(reading.stick, false, `${name}: read as leaving the end`);
            if (then === 'growth and a write') {
                last.height += 200; feed.scrollHeight += 200; heard.resized();
                assert.deepEqual([writes, feed.scrollTop], [[], at], `${name}: not pulled back to the end`);
                reading.mutate(() => true);
            }
            if (then === 'a reflow') reading.reflow();
            if (then === 'a picture\'s load' && !reading.held) reading.reflow();  // as chat.js's load listener
            if (then === 'a place pending') {
                reading.cancel(); reading.request();  // the room left (chat.js keepPlace)
                assert.equal(reading.target?.stick, false, `${name}: saved as read`);
            }
            if (then === 'a place saved') {
                const back = reading.capture();  // Back's place (page_navigation.js)
                feed.scrollTop = 0; reading.observe(); frame();
                back();
            }
            frame(); frame(); frame();
            assert.deepEqual([reading.stick, feed.scrollTop, writes], [false, at, []], `${name}: following ended, the place kept`);
        }
    }
});

test('following outlives what moves the feed without leaving the end, and an app\'s landing stays the app\'s; ↓ follows again', t => {
    // The neighbours of a move away: the end pulled nearer by what shrank there and a resize's own move are
    // no reader's move, read before their reflow or after; a landing the app makes and reads (reading.scroll) is where
    // the app put the feed, no gesture of the reader's; ↓ after a move away follows the end again. (What grows at the end
    // on its own, a still finger or press and a gesture away: the tests before this one.)
    const end = feed => feed.scrollHeight - feed.scrollTop - feed.clientHeight;
    for (const anchoring of ['none', 'auto']) {
        {
            const { feed, reading, frame, heard, addRow } = growthRoom(t, { observers: true, anchoring });
            const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 400, height: 400 });
            feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
            last.height -= 300; feed.scrollHeight -= 300; feed.scrollTop = feed.scrollHeight - feed.clientHeight;  // the clamp
            reading.observe(); frame(); heard.resized(); frame();
            reading.reflow();
            assert.deepEqual([reading.stick, end(feed) <= 0], [true, true], `${anchoring}: the end pulled nearer`);
        }
        {
            // The shrink heard before the clamp's scroll is read, and the newest row grown again before that read.
            const { feed, reading, frame, heard, addRow } = growthRoom(t, { observers: true, anchoring });
            const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 400, height: 400 });
            feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
            last.height -= 300; feed.scrollHeight -= 300; feed.scrollTop = feed.scrollHeight - feed.clientHeight;  // the clamp
            heard.resized();
            last.height += 200; feed.scrollHeight += 200; heard.resized();
            reading.observe(); frame();
            assert.deepEqual([reading.stick, end(feed) <= 0], [true, true], `${anchoring}: grown again before the clamp is read`);
        }
        for (const read of ['before', 'after']) {
            const { feed, reading, frame, addRow } = growthRoom(t, { observers: true, anchoring });
            addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
            feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
            // A rotation: the rows laid out at another width, the feed moved with them, not at its end until the reflow.
            feed.clientWidth = feed.offsetWidth = 700; feed.scrollHeight -= 900; feed.scrollTop -= 1200;
            if (read === 'before') { reading.observe(); frame(); }
            reading.reflow();
            if (read === 'after') { reading.observe(); frame(); }
            assert.deepEqual([reading.stick, end(feed) <= 0], [true, true], `${anchoring}: a resize read ${read} its reflow`);
        }
        {
            const { feed, reading, frame } = growthRoom(t, { observers: true, anchoring });
            feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
            const claim = reading.claim(), generation = reading.generation;
            reading.stick = false; feed.scrollTop = 1200; reading.scroll(); frame();  // a quote's or a question's landing
            assert.deepEqual([reading.ownMove, reading.stick, reading.generation, claim(), feed.scrollTop],
                [false, false, generation, true, 1200], `${anchoring}: the app's landing, its claim kept`);
        }
        {
            const { feed, reading, writes, frame, heard, addRow } = growthRoom(t, { observers: true, anchoring });
            const last = addRow({ historyId: 'chat:last', y: feed.scrollHeight - 200, height: 200 });
            feed.scrollTop = feed.scrollHeight - feed.clientHeight; reading.stick = true; reading.scroll(); frame(); frame();
            feed.scrollTop -= 600; reading.observe(); frame();
            reading.claim(); reading.stick = true; reading.followAfterLayout(); frame(); frame();  // ↓
            feed.scrollTop = Math.min(feed.scrollTop, feed.scrollHeight - feed.clientHeight);  // the engine's clamp
            reading.observe(); frame();
            last.height += 150; feed.scrollHeight += 150; heard.resized();
            assert.deepEqual([reading.stick, end(feed) <= 0, writes.at(-1)], [true, true, 150], `${anchoring}: ↓ follows again`);
        }
    }
});

test('the line the feed\'s end holds below its place comes back as room appears below it, whoever keeps the place', t => {
    // In Chromium, the rows after the line read were once not heard while the end held it, so a row below that
    // grew and made 282 px of room left the passage 32 px off; where an engine anchors, nothing heard it at all.
    for (const anchoring of ['none', 'auto']) {
        const room = clampRoom(t, { gap: 100, anchoring }), { reading, writes, heard, frame, feed, row } = room;
        const last = room.addRow({ historyId: 'chat:last', y: row.y + 150, height: 100 });
        reading.observe(); frame(); frame();
        const was = room.top();
        room.shrink(300, 200); heard.resized();
        reading.observe(); frame(); frame(); heard.resized();
        assert.deepEqual([writes, room.top() - was], [[], 100], `${anchoring}: held 100 px below its place`);
        last.height += 40; feed.scrollHeight += 40; heard.resized([last]);
        assert.deepEqual([writes, room.top() - was], [[40], 60], `${anchoring}: as far as the room below reaches`);
        last.height += 80; feed.scrollHeight += 80; heard.resized([last]);
        assert.deepEqual([writes, room.top() - was], [[40, 60], 0], `${anchoring}: back at its place`);
        last.height += 50; feed.scrollHeight += 50; heard.resized([last]);
        assert.deepEqual(writes, [40, 60], `${anchoring}: no further`);
    }
});

test('growth above and room below in one layout come back in one take-back, whatever the engine reports of its own anchoring', t => {
    for (const anchoring of ['none', 'auto']) {
        const room = clampRoom(t, { gap: 100, anchoring }), { reading, writes, heard, frame, feed, row, picture } = room;
        const last = room.addRow({ historyId: 'chat:last', y: row.y + 150, height: 100 });
        reading.observe(); frame(); frame();
        const was = room.top();
        room.shrink(300, 200); heard.resized(); reading.observe(); frame(); frame(); heard.resized();
        picture.height += 50; row.y += 50; last.y += 50; last.height += 282; feed.scrollHeight += 332;
        heard.resized([picture, last]);
        reading.observe(); frame(); frame();
        assert.deepEqual([writes, room.top() - was], [[150], 0], `${anchoring}: one take-back`);
    }
});

// The row read replaced by its keyed copy (a repaint that rebuilds the row: the same history id, the same place).
function swapRow(room, old) {
    const copy = room.addRow({ historyId: old.dataset.historyId, y: old.y, height: old.height });
    const kids = room.feed.children;
    kids.splice(kids.indexOf(copy), 1); kids.splice(kids.indexOf(old), 1, copy);
    Object.assign(old, { isConnected: false, inFeed: false, parentElement: null });
    return copy;
}

test('a line taken out or a row replaced before the reader\'s scroll is read keeps the reader\'s step; what grows next is taken back', t => {
    // A line taken out of its row (a widget's part patched in place) before the frame that reads the reader's step must
    // not put the bookmark back, taking the step (±100 px) back; nor may a keyed copy of the row. What followed the
    // line and showed stays where the step left it; with nothing of it shown, the row does.
    for (const shows of [true, false]) for (const how of ['wheel down', 'wheel up', 'PageUp']) {
        const { reading, frame, heard, tall, above, line, below, feed, wheel, key, writes, picture } = tallRoom(t, shows ? undefined : shortBand(t));
        const name = `${how}${shows ? '' : ', what followed it not shown'}`;
        const step = how === 'wheel down' ? 100 : -100;
        if (how === 'PageUp') key('PageUp'); else wheel(Math.sign(step) * 20);
        frame();
        const rowAt = tall.getBoundingClientRect().top;
        feed.scrollTop += step; reading.observe();  // the reader's step, its scroll still unread
        const belowAt = below.getBoundingClientRect().top;
        line.isConnected = false; line.inFeed = false; line.parentElement = null;
        tall.children = [above, below]; below.dy -= 300; tall.height -= 300; feed.scrollHeight -= 300;
        frame(); frame();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        if (shows) assert.deepEqual([writes, below.getBoundingClientRect().top], [[-300], belowAt], `${name}: the step kept, what followed with it`);
        else assert.deepEqual([writes, tall.getBoundingClientRect().top], [[], rowAt - step], `${name}: the reader's step kept`);
        const at = below.getBoundingClientRect().top, written = writes.length;
        picture.height += 150; tall.y += 150; feed.scrollHeight += 150; heard.resized();
        assert.deepEqual([writes.slice(written), below.getBoundingClientRect().top - at], [[150], 0], `${name}: what grows next is taken back`);
    }
    const room = growthRoom(t, { observers: true }), { reading, frame, heard, feed, row, wheel, writes, picture } = room;
    frame(); heard.resized();
    const at = row.getBoundingClientRect().top;
    wheel(20); frame();
    feed.scrollTop += 100; reading.observe();
    const copy = swapRow(room, row);
    heard.listed(); frame(); frame();
    assert.deepEqual([writes, copy.getBoundingClientRect().top], [[], at - 100], 'a keyed copy: the reader\'s step kept');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    picture.height += 150; copy.y += 150; feed.scrollHeight += 150; heard.resized();
    assert.deepEqual([writes, copy.getBoundingClientRect().top], [[150], at - 100], 'and what grows next is taken back');
});

test('a line or a row replaced under a gesture together with growth above it, the feed not moved: the row stays where it was', t => {
    // Nothing that followed the line shows, so the bookmark's row is the passage. It is found again and measured; put back
    // by a write it would cross the gesture, read anew where the growth left it the passage would be lost.
    for (const how of ['wheel down', 'wheel up', 'PageUp', 'heard by the gesture itself']) for (const swapped of ['the line', 'the row']) {
        const room = tallRoom(t, shortBand(t)), { reading, writes, frame, heard, tall, above, line, below, picture, feed, wheel, key } = room;
        const name = `${how}, ${swapped}`, rowAt = tall.getBoundingClientRect().top, first = how === 'heard by the gesture itself';
        const begin = () => { if (how === 'PageUp') key('PageUp'); else wheel(how === 'wheel down' ? 20 : -20); };
        if (!first) { begin(); frame(); }
        let shown = tall;
        if (swapped === 'the row') {
            shown = swapRow(room, tall);
            for (const block of [above, line, below]) Object.assign(block, { isConnected: false, inFeed: false });
        } else {
            Object.assign(line, { isConnected: false, inFeed: false, parentElement: null });
            const next = { parentElement: tall, isConnected: true, inFeed: true, dy: line.dy, height: line.height, children: [],
                getBoundingClientRect: () => {
                    const top = tall.y + next.dy - feed.scrollTop + feed.style.drawn;
                    return { top, bottom: top + next.height, left: 0, right: 400, width: 400, height: next.height };
                } };
            tall.children = [above, next, below];
        }
        picture.height += 120; shown.y += 120; feed.scrollHeight += 120;
        if (first) begin(); else { heard.listed(); heard.resized(); frame(); }
        assert.deepEqual([writes, feed.style.drawn, shown.getBoundingClientRect().top], [[], -120, rowAt], `${name}: drawn back`);
        for (let i = 0; i < GLIDE_FRAMES + 2; i++) frame();
        assert.deepEqual([writes, feed.style.drawn, shown.getBoundingClientRect().top], [[120], 0, rowAt], `${name}: written at rest`);
    }
});

test('a row read replaced by its keyed copy at rest: the copy is the place, heard, and what grows above it next is taken back', t => {
    // The place once stayed on the row taken out, nothing heard, so the next growth above moved the passage.
    const room = growthRoom(t, { observers: true }), { reading, writes, frame, heard, feed, picture, row } = room;
    frame(); heard.resized();
    const at = row.getBoundingClientRect().top;
    const copy = swapRow(room, row);
    heard.listed(); frame(); frame();
    assert.deepEqual([writes, copy.getBoundingClientRect().top], [[], at], 'nothing taken back');
    assert.ok(heard.heard().has(copy) && !heard.heard().has(row) && reading.held, 'the copy heard, the place held');
    heard.resized();  // the copy's first report
    picture.height += 120; copy.y += 120; feed.scrollHeight += 120; heard.resized();
    assert.deepEqual([writes, copy.getBoundingClientRect().top], [[120], at], 'what grows above the copy next is taken back');
});

test('a size reported again unchanged moves nothing: a margin before it is where the line lies; a size and a margin in one layout go back together', t => {
    // A margin no size explains moved the line with no event; the next report of an unchanged size, whenever it came,
    // once took that margin back as geometry, a jump long after it.
    const { row, reading, writes, frame, heard, margin, picture, feed } = growthRoom(t, { observers: true });
    frame(); heard.sized();  // the first reports
    margin(60);
    heard.sized();  // a size reported again unchanged (another box's layout)
    assert.deepEqual([writes, row.getBoundingClientRect().top], [[], 450], 'no take-back long after the margin');
    picture.height += 30; row.y += 30; feed.scrollHeight += 30; heard.sized([picture]);
    assert.deepEqual([writes, row.getBoundingClientRect().top], [[30], 450], 'what grows next, alone');
    // Nothing tells a margin from a size heard in the same layout: both are taken back (the bound the contract names).
    margin(40); picture.height += 1; row.y += 1; feed.scrollHeight += 1; heard.sized([picture]);
    assert.deepEqual([writes, row.getBoundingClientRect().top], [[30, 41], 450], 'a margin with a size: together');
    // A size of a fraction is heard and carried, offsetHeight's whole pixels aside.
    for (let i = 0; i < 2; i++) { picture.height += 0.4; row.y += 0.4; feed.scrollHeight += 0.4; heard.sized([picture]); }
    assert.deepEqual(writes, [30, 41, 1], 'two parts of 0.4 px taken back as one pixel');
    assert.ok(Math.abs(row.getBoundingClientRect().top - 450) < 0.5);
    reading.observe(); frame(); frame();
    assert.deepEqual(writes, [30, 41, 1], 'the take-back\'s own scroll moves nothing');
});

test('a write under a held follower moves its end once: let go, it follows the newest message', t => {
    for (const how of HOLDS) {
        const { feed, reading, frame, heard, picture, row, last, addRow, writes, gap, hold, release } = followRoom(t);
        hold(how);
        // A picture above loads and a reply arrives in one write: the passage kept moves the feed 60 px.
        reading.mutate(() => {
            picture.height += 60; row.y += 60; last.y += 60;
            addRow({ historyId: 'chat:reply', y: feed.scrollHeight + 60, height: 100 }); feed.scrollHeight += 160;
            return true;
        }, { remoteContent: true });
        reading.observe(); frame(); heard.resized();
        const kept = reading.stick;
        release(how);
        for (let i = 0; i < SETTLE_FRAMES; i++) frame();
        assert.deepEqual([kept, gap(), reading.stick, writes], [true, 0, true, [100]], how);
    }
});

test('a follower who leaves with the end still owed is not pulled to it once a later gesture stops near the end', t => {
    const { feed, reading, frame, heard, last, writes, finger, wheel } = followRoom(t);
    finger('touchstart', 300);
    last.height += 100; feed.scrollHeight += 100; heard.resized();  // owed until the finger lifts
    finger('touchmove', 340); frame();  // up: following ends
    feed.scrollTop -= 40; reading.observe(); frame();
    finger('touchend');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    wheel(20); frame();  // down, stopping 30 px from the end
    feed.scrollTop += 110; reading.observe(); frame();
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([writes, feed.scrollTop, reading.stick], [[], 3070, true]);
});

test('a page down that comes near the end follows the newest message, though what grows there moves the end away before it lands', t => {
    const { feed, reading, frame, heard, addRow, writes, key } = growthRoom(t, { observers: true });
    const last = addRow({ historyId: 'chat:last', y: 3300, height: 200 });
    feed.scrollTop = 2900; reading.scroll(); frame(); frame();
    key('PageDown'); frame();
    feed.scrollTop += 60; reading.observe(); frame();  // its glide within 48 px of the end
    const began = reading.stick;
    last.height += 200; feed.scrollHeight += 200; heard.resized();
    feed.scrollTop += 20; reading.observe(); frame();  // it lands short of the new end
    const kept = reading.stick;
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([began, kept, feed.scrollHeight - feed.clientHeight - feed.scrollTop, reading.stick, writes],
        [true, true, 0, true, [220]]);
});

test('the end\'s pull read before the size that caused it, with a later growth already laid out, ends no following', t => {
    // HTML's frame: scroll events and animation frames, then layout, then the resize observers. A forced layout clamps
    // the feed to a shrunk end; before the frame reads that scroll, the end grows past it.
    const { feed, reading, frame, heard, last, writes, gap } = followRoom(t);
    last.height -= 30; feed.scrollHeight -= 30;  // the end's pull: 30 px
    reading.observe();
    last.height += 120; feed.scrollHeight += 120;
    frame();
    const kept = reading.stick;
    heard.resized();
    assert.deepEqual([kept, writes, gap()], [true, [120], 0]);
});

test('a focus that moved nothing is forgotten on its frame: the end\'s pull read later ends no following', t => {
    const { feed, reading, frame, heard, last, writes, gap, feedHeard } = followRoom(t);
    feedHeard.get('focusin')?.({ type: 'focusin', target: last });  // a control in view focused: no scroll
    frame();
    last.height -= 30; feed.scrollHeight -= 30; reading.observe();  // the end's pull, read before its size
    last.height += 120; feed.scrollHeight += 120;
    frame(); heard.resized();
    assert.deepEqual([reading.stick, writes, gap()], [true, [120], 0]);
});

test('a wheel toward newer begun at the very end follows a reply that lands before its frame, however far its first step moved into it', t => {
    // Each step once had to begin at the very end, and the frame to find the reader still there: a step that had moved
    // into the reply first, or a frame after it, left the reply below and the wheel stuck short of the new end.
    for (const step of ['before the next step', 'after it', 'with no next step']) {
        const { feed, reading, frame, wheel, gap, reply } = endRoom(t);
        const moves = () => { feed.scrollTop += 40; reading.observe(); };  // the first step's scroll, into the reply
        wheel(20);  // at the end it moves nothing
        reply(300);
        if (step !== 'after it') moves();
        if (step !== 'with no next step') wheel(20);
        if (step === 'after it') moves();
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        assert.deepEqual([reading.stick, gap()], [true, 0], `its first scroll ${step}`);
    }
});

test('a swipe toward newer begun at the very end follows a reply that lands before its frame, through its later moves and its release', t => {
    // Its first scroll into the reply once left the swipe short of the end it had begun at: nothing followed it, under
    // the finger or after it lifted.
    const { feed, reading, frame, finger, gap, reply, writes } = endRoom(t);
    finger('touchstart', 300); finger('touchmove', 260);  // at the end it moves nothing
    reply(300);
    feed.scrollTop += 80; reading.observe(); frame();  // its first scroll, into the reply
    finger('touchmove', 200); feed.scrollTop += 60; reading.observe(); frame();
    const held = [gap(), [...writes]];  // nothing pulled under the finger
    finger('touchend');
    for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
    assert.deepEqual([held, reading.stick, gap()], [[160, []], true, 0]);
});

test('a focus revealing a control just above the end a follower wheels toward holds it as a reply lands, before its scroll is heard, before its frame or after it', t => {
    // Within 48 px of the end such a reveal was taken for the end's own pull, and while its scroll was still to come a
    // write found the follower at the end: the reply took the control off screen.
    for (const order of ['before its scroll is heard', 'reflow before scroll', 'before its frame', 'after it']) {
        const { feed, reading, frame, wheel, gap, addRow, feedHeard, last } = followRoom(t);
        const control = addRow({ historyId: 'chat:control', y: feed.scrollTop - 30, height: 30 });
        feed.children.splice(feed.children.indexOf(last), 0, feed.children.pop());  // drawn above the newest message
        const reply = () => reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });
        wheel(20);
        feedHeard.get('focusin')({ type: 'focusin', target: control });  // Tab to it
        feed.scrollTop -= 30;  // the engine brings it into view at once, its scroll event later
        if (order === 'reflow before scroll') reading.reflow(() => {});
        if (order === 'before its scroll is heard') reply();
        reading.observe();
        if (order === 'after it') frame();
        if (order !== 'before its scroll is heard') reply();
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        assert.deepEqual([reading.stick, gap(), control.getBoundingClientRect().top], [false, 330, 0], order);
    }
});

test('a focus revealing an earlier control as the keyboard rises holds it through a reply and the resize\'s reflow, before its scroll is heard, before its frame or after it', t => {
    // A box that changed made a move away no move: the follower followed on, and the reply, or the reflow once the
    // wheel's glide rested, took the control off screen.
    for (const above of [30, 250]) for (const order of ['before its scroll is heard', 'before its frame', 'after it']) {
        const { feed, reading, frame, wheel, gap, addRow, feedHeard, last } = followRoom(t);
        feed.getBoundingClientRect = () => ({ top: 0, bottom: feed.clientHeight, left: 0, right: 400, width: 400, height: feed.clientHeight });
        const control = addRow({ historyId: 'chat:control', y: feed.scrollTop - above, height: 30 });
        feed.children.splice(feed.children.indexOf(last), 0, feed.children.pop());
        const reply = () => reading.mutate(() => { feed.scrollHeight += 300; return true; }, { remoteContent: true });
        wheel(20);
        feedHeard.get('focusin')({ type: 'focusin', target: control });
        feed.scrollTop -= above;
        feed.clientHeight -= 20; feed.offsetHeight -= 20;  // the keyboard's first 20 px, laid out before the feed's reflow
        if (order === 'before its scroll is heard') reply();
        reading.observe();
        if (order === 'after it') frame();
        if (order !== 'before its scroll is heard') reply();
        frame(); frame();
        const shown = control.getBoundingClientRect().top;
        reading.reflow(() => {});  // the resize (chat.js), put off while the wheel's glide may still move the feed
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        assert.deepEqual([reading.stick, gap(), shown, control.getBoundingClientRect().top], [false, above + 320, 0, 0],
            `${above} px above, ${order}`);
    }
});

test('a wheel toward newer begun within 48 px of the end follows a reply before its frame as after it; a reader passing by, or turning back, is not taken along', t => {
    // A gesture's own end is read within 48 px of the feed's end, but only one begun at its very end stood there: within
    // those 48 px the same reply was followed after the frame and left below before it.
    for (const [how, moves, follows] of [['a wheel toward newer', [20], true], ['no gesture', [], false],
        ['a wheel back', [-20], false], ['a wheel toward newer turned back', [20, -20], false]]) {
        for (const order of ['before its frame', 'after it']) {
            const { feed, reading, frame, wheel, gap, reply } = endRoom(t);
            feed.scrollTop -= 20; reading.observe(); frame(); frame();  // 20 px short of the end, not following
            for (const by of moves) wheel(by);
            if (order === 'after it') frame();
            reply(300); frame(); frame();
            assert.deepEqual([reading.stick, gap()], follows ? [true, 0] : [false, 320], `${how}, ${order}`);
        }
    }
});

test('the next step of a wheel begun at the very end follows a reply that landed between them, unless a navigation, a resize, a box\'s own gesture or the room left came between', t => {
    // The next step once had to begin at the very end itself, which the reply had moved away.
    const expected = { 'nothing': [true, 0, [300]], 'a resize': [false, 320, []] };
    for (const between of ['nothing', 'a navigation', 'a resize', 'a box\'s own gesture', 'the room left']) {
        const { feed, reading, frame, wheel, gap, reply, writes, feedHeard, row, last, show } = endRoom(t);
        wheel(20);
        reply(300);
        if (between === 'a navigation') reading.cancel();
        if (between === 'a resize') {
            feed.getBoundingClientRect = () => ({ top: 0, bottom: feed.clientHeight, left: 0, right: 400, width: 400, height: feed.clientHeight });
            feed.clientHeight -= 20; feed.offsetHeight -= 20;
        }
        if (between === 'a box\'s own gesture') {  // a box in the newest message that can still scroll takes a wheel
            feed.ownerDocument.defaultView.getComputedStyle = node => ({ overflowAnchor: 'none', overflowY: node?.overflowY || 'visible' });
            const rect = (top, height) => ({ top, bottom: top + height, left: 0, right: 400, width: 400, height });
            const box = { inFeed: true, isConnected: true, parentElement: last, overflowY: 'auto', clientHeight: 65, scrollHeight: 500,
                scrollTop: 0, getBoundingClientRect: () => rect(last.getBoundingClientRect().top + 60, 65),
                getClientRects: () => [box.getBoundingClientRect()], contains: node => node === box || node === text,
                querySelectorAll: () => [], closest: () => null };
            const text = { inFeed: true, isConnected: true, parentElement: box, closest: () => null,
                getBoundingClientRect: () => rect(box.getBoundingClientRect().top + 10, 20), getClientRects: () => [text.getBoundingClientRect()] };
            feedHeard.get('wheel')({ type: 'wheel', deltaY: 20, target: text, timeStamp: 400 });
        }
        if (between === 'the room left') {
            reading.cancel(); reading.request(); show(false); frame();  // chat.js keepPlace, another room shown
            show(true); reading.shown();
        }
        feedHeard.get('wheel')({ type: 'wheel', deltaY: 20, target: row, timeStamp: 1000 });  // the feed's next step
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        assert.deepEqual([reading.stick, gap(), writes], expected[between] || [false, 300, []], between);
    }
});

test('focusing a visible control during forward travel does not cancel the remaining glide into a reply', t => {
    const { feed, reading, frame, wheel, gap, reply, feedHeard, last } = endRoom(t);
    wheel(20); reply(300); wheel(20); frame();
    feedHeard.get('focusin')({ type: 'focusin', target: last });
    feed.scrollTop += 40; reading.observe();
    for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
    assert.deepEqual([reading.stick, gap()], [true, 0]);
});

test('a third wheel keeps following through unreported forward travel into a reply, but a reversal leaves the end', t => {
    for (const [travel, direction] of [[40, 20], [40, -20], [-40, 20]]) {
        const { feed, reading, frame, wheel, gap, reply, writes } = endRoom(t);
        wheel(20); reply(300); wheel(20); frame();  // following, with native travel still owed
        assert.deepEqual([reading.stick, gap(), writes], [true, 300, []]);
        feed.scrollTop += travel;  // the engine already moved, but has not sent scroll
        wheel(direction);
        reading.observe(); frame();
        const follows = travel > 0 && direction > 0;
        assert.deepEqual([reading.stick, gap(), writes], [follows, 300 - travel, []], `${travel}, then wheel ${direction}`);
        if (direction < 0) { feed.scrollTop -= 20; reading.observe(); }
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        assert.deepEqual([reading.stick, gap(), writes], follows ? [true, 0, [260]]
            : [false, 300 - travel + (direction < 0 ? 20 : 0), []]);
    }
});

test('a focus revealing an earlier control under the glide a downward step still owes ends following there: neither the glide\'s rest nor a reply takes it off screen', t => {
    // The next step toward newer followed a reply landed between two steps begun at the very end; Shift+Tab to a control
    // above meanwhile was read as that glide's own scroll: following stood at the control, and the glide's rest pulled
    // the reader back to the end.
    for (const how of ['wheel', 'PageDown']) for (const above of [30, 250]) {
        const { feed, reading, frame, wheel, key, gap, reply, addRow, feedHeard, last, writes } = endRoom(t);
        const control = addRow({ historyId: 'chat:control', y: feed.scrollTop - above, height: 30 });
        feed.children.splice(feed.children.indexOf(last), 0, feed.children.pop());  // drawn above the newest message
        const step = () => (how === 'wheel' ? wheel(20) : key('PageDown'));
        step(); reply(300); step(); frame();  // its glide toward the reply still owed
        const began = reading.stick;
        feedHeard.get('focusin')({ type: 'focusin', target: control });  // Shift+Tab to it
        feed.scrollTop -= above; reading.observe(); frame();  // the engine reveals it
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        reply(300); frame(); frame();
        assert.deepEqual([began, reading.stick, gap(), control.getBoundingClientRect().top, writes],
            [true, false, above + 600, 0, []], `${how}, ${above} px above`);
    }
});

test('a wheel toward newer gliding on to the very end follows a reply, unless a focus reveals a control just above it: read before the glide rests or with its last step, following ends there', t => {
    // The glide's scrolls followed wherever they reached: the focus revealed within 48 px of the end was taken for one of
    // them, and following stood, or began, at the control; the reply then took it off screen.
    const expected = { 'none': [true, true, 0, -330] };
    for (const focus of ['none', 'before the glide rests', 'after it rests', 'read with its last step']) {
        const { feed, reading, frame, wheel, gap, reply, addRow, feedHeard, last } = endRoom(t);
        const control = addRow({ historyId: 'chat:control', y: feed.scrollTop - 30, height: 30 });
        feed.children.splice(feed.children.indexOf(last), 0, feed.children.pop());
        feed.scrollTop -= 200; reading.observe(); frame(); frame();  // 200 px short of the end, not following
        const glide = by => { feed.scrollTop += by; reading.observe(); frame(); };
        wheel(20); frame(); glide(100);
        if (focus === 'read with its last step') feed.scrollTop += 100;  // at the end, its scroll still to come
        else glide(100);  // at the end: following begins
        if (focus === 'after it rests') for (let i = 0; i < SETTLE_FRAMES; i++) frame();
        const landed = reading.stick;
        if (focus !== 'none') {
            feedHeard.get('focusin')({ type: 'focusin', target: control });
            feed.scrollTop -= 30; reading.observe(); frame();
        }
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        reply(300); frame(); frame();
        assert.deepEqual([landed, reading.stick, gap(), control.getBoundingClientRect().top],
            expected[focus] || [focus !== 'read with its last step', false, 330, 0], focus);
    }
});

test('a reflow before the backward focus scroll keeps the revealed control and retires a pending wheel or glide', t => {
    for (const motion of ['pending', 'gliding', 'third wheel']) for (const movedFirst of [false, true]) {
        const { feed, reading, frame, wheel, gap, reply, addRow, feedHeard, last } = endRoom(t);
        wheel(20);
        if (motion !== 'pending') {
            reply(300); wheel(20); frame();  // following, but the wheel still owes travel
            if (motion === 'third wheel') { feed.scrollTop += 40; wheel(20); }
            else { feed.scrollTop += 290; reading.observe(); frame(); }
            assert.equal(reading.stick, true);
        }
        const beforeReveal = gap();
        const control = addRow({ historyId: 'chat:control', y: feed.scrollTop - 30, height: 30 });
        feed.children.splice(feed.children.indexOf(last), 0, feed.children.pop());
        if (movedFirst) feed.scrollTop -= 30;
        feedHeard.get('focusin')({ type: 'focusin', target: control });
        if (!movedFirst) feed.scrollTop -= 30;
        if (motion === 'third wheel') { feed.clientHeight -= 20; feed.offsetHeight -= 20; }
        reading.reflow(() => {});
        assert.equal(control.getBoundingClientRect().top, 0, 'reflow cannot put the old line back over the control');
        frame();  // the focus frame runs before the scroll event is delivered
        reading.observe(); frame();
        for (let i = 0; i <= GLIDE_FRAMES; i++) frame();
        reply(300);
        assert.deepEqual([reading.stick, gap(), control.getBoundingClientRect().top],
            [false, beforeReveal + 330 + (motion === 'third wheel' ? 20 : 0), 0], `${motion}, movedFirst=${movedFirst}`);
    }
});

test('a wheel landing on the old end before its scroll event follows a same-turn reply', t => {
    for (const [how, expected] of [
        ['scroll event after reply', [true, 0]], ['scroll read before reply', [true, 0]],
        ['next wheel lands before its frame', [true, 0]], ['next wheel stops short', [false, 400]],
        ['glide stops short', [false, 400]], ['resize reaches end', [false, 300]],
        ['navigation reaches end', [false, 300]], ['wheel reversed', [false, 420]],
    ]) {
        const { feed, reading, frame, wheel, gap, reply } = endRoom(t);
        feed.scrollTop -= 200; reading.observe(); frame();
        wheel(20); frame();
        feed.scrollTop += 100; reading.observe(); frame();
        assert.deepEqual([reading.stick, gap()], [false, 100], how);
        if (how.startsWith('next wheel')) wheel(100);  // supersedes the old glide; still no frame or scroll event
        if (how === 'resize reaches end') feed.clientHeight += 100;
        else if (how === 'wheel reversed') { wheel(-20); feed.scrollTop -= 20; }
        else if (!how.endsWith('stops short')) {
            if (how === 'navigation reaches end') reading.claim();
            feed.scrollTop += 100;
            if (how === 'scroll read before reply') { reading.observe(); frame(); }
        }
        reply(300);
        reading.observe(); frame();
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        assert.deepEqual([reading.stick, gap()], expected, how);
    }
});

// A follower's room (followRoom), kept scrollable or made too short to scroll (`short`: everything fits, the end is the
// start). `reply(by)`: a reply `by` px tall lands below; `step(by)`: the feed's own scroll by `by`, heard on its frame;
// `touch(type, y, target)`: a finger on `target` (the row read unless given), as the document and the feed hear it.
function swipeRoom(t, short) {
    const room = followRoom(t);
    const { feed, reading, frame, picture, row, last, docHeard, feedHeard } = room;
    if (short) {
        picture.y = 0; row.y = 100; last.y = 250; feed.scrollHeight = feed.clientHeight;
        reading.stick = true; reading.scroll(); frame(); frame();
    }
    return { ...room,
        reply: by => reading.mutate(() => { feed.scrollHeight += by; return true; }, { remoteContent: true }),
        step: by => { feed.scrollTop += by; reading.observe(); frame(); },
        touch: (type, y, target = row) => {
            const event = { type, target, timeStamp: 100, touches: type === 'touchend' ? [] : [{ clientX: 150, clientY: y }] };
            if (type !== 'touchmove') docHeard.get(type)(event);
            if (type !== 'touchend') feedHeard.get(type)(event);
        } };
}

test('a wheel on a short feed preserves a follower through native travel into asynchronous growth', t => {
    for (const following of [true, false]) {
        const { feed, reading, frame, wheel, heard, last, gap } = swipeRoom(t, true);
        reading.stick = following; reading.scroll(); frame();
        wheel(20);
        last.height += 300; feed.scrollHeight += 300;  // a picture resizes outside a viewport write
        feed.scrollTop += 20; reading.observe(); frame();
        heard.resized();
        for (let i = 0; i <= GLIDE_FRAMES; i++) frame();
        assert.deepEqual([reading.stick, gap()], following ? [true, 0] : [false, 280]);
    }
});

test('a swipe toward newer from a followed end follows a reply that lands after its frame, through the finger\'s later moves and its lift, on a feed too short to scroll as well', t => {
    // At the end it owed no glide, so its first scroll into the reply was read as no gesture's: a move away from the end,
    // as find in page's. Following ended under the finger, and the reply stayed below once it lifted.
    for (const short of [false, true]) {
        for (const sixty of ['heard before its touchmove', 'heard after it', 'moved before it, heard after it']) {
            const { feed, reading, frame, gap, writes, reply, step, touch } = swipeRoom(t, short);
            touch('touchstart', 300); touch('touchmove', 260); frame();  // at the end it moves nothing
            reply(300);  // under the finger: nothing pulled
            step(80);  // its scroll into the reply
            if (sixty === 'heard before its touchmove') { step(60); touch('touchmove', 200); }
            if (sixty === 'heard after it') { touch('touchmove', 200); step(60); }
            if (sixty === 'moved before it, heard after it') {
                feed.scrollTop += 60; touch('touchmove', 200); reading.observe(); frame();
            }
            const held = [reading.stick, gap(), [...writes]];
            touch('touchend');
            for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
            assert.deepEqual([held, reading.stick, gap()], [[true, 160, []], true, 0],
                `${short ? 'a short feed' : 'a scrollable one'}, the next 60 px ${sixty}`);
        }
    }
});

test('a swipe released before the reply scroll is read follows at rest, unless it turned back or focus took over', t => {
    for (const [how, expected] of [
        ['release before frame', [true, 0, [220]]], ['release before scroll event', [true, 0, [220]]],
        ['release after frame', [true, 0, [220]]], ['reversal', [false, 280, []]], ['focus', [false, 280, []]],
    ]) {
        const { feed, reading, frame, gap, writes, reply, touch, last, feedHeard } = swipeRoom(t, false);
        touch('touchstart', 300); touch('touchmove', 260); frame();
        reply(300);
        feed.scrollTop += 80;
        if (how !== 'release before scroll event') reading.observe();
        if (how === 'release after frame') frame();
        assert.deepEqual([gap(), writes], [220, []], `${how}: no write under the finger`);
        if (how === 'reversal' || how === 'focus') {
            if (how === 'reversal') touch('touchmove', 320);
            else feedHeard.get('focusin')({ type: 'focusin', target: last });
            feed.scrollTop -= 60; reading.observe();
        }
        touch('touchend');
        if (how === 'release before scroll event') reading.observe();
        for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
        assert.deepEqual([reading.stick, gap(), writes], expected, how);
        assert.equal(reading.resting, true);
    }
});

test('a swipe from a followed end, a reply landed under it, leaves that end as it turns toward older, reverses, is a box\'s own or is followed by a focus revealing a control above; held still, it follows once it lifts', t => {
    // The neighbours of the test before: only a finger's own move toward newer reads on toward the end.
    for (const short of [false, true]) {
        for (const how of ['held still', 'toward older', 'toward newer, then back', 'a box\'s own',
            'a control revealed above where it reached', 'a control revealed above where it began']) {
            if (short && how === 'a control revealed above where it began') continue;  // nothing lies above the start
            const { feed, reading, frame, gap, last, addRow, feedHeard, reply, step, touch } = swipeRoom(t, short);
            const control = how.startsWith('a control') ? addRow({ historyId: 'chat:control',
                y: feed.scrollTop + (how.endsWith('reached') ? 50 : -30), height: 30 }) : null;
            if (control) feed.children.splice(feed.children.indexOf(last), 0, feed.children.pop());
            let box = null, text;
            if (how === 'a box\'s own') {  // a box in the newest message that can still scroll
                feed.ownerDocument.defaultView.getComputedStyle = node => ({ overflowAnchor: 'none', overflowY: node?.overflowY || 'visible' });
                const rect = (top, height) => ({ top, bottom: top + height, left: 0, right: 400, width: 400, height });
                box = { inFeed: true, isConnected: true, parentElement: last, overflowY: 'auto', clientHeight: 65, scrollHeight: 500,
                    scrollTop: 0, getBoundingClientRect: () => rect(last.getBoundingClientRect().top + 60, 65),
                    getClientRects: () => [box.getBoundingClientRect()], contains: node => node === box || node === text,
                    querySelectorAll: () => [], closest: () => null };
                text = { inFeed: true, isConnected: true, parentElement: box, closest: () => null,
                    getBoundingClientRect: () => rect(box.getBoundingClientRect().top + 10, 20), getClientRects: () => [text.getBoundingClientRect()] };
            }
            const boxStep = by => { box.scrollTop += by; feedHeard.get('scroll')({ type: 'scroll', target: box, timeStamp: 200 }); frame(); };
            touch('touchstart', 300, text);
            if (how !== 'held still') touch('touchmove', how === 'toward older' ? 340 : 260, text);
            frame();
            reply(300);
            if (how === 'toward older') { step(-80); touch('touchmove', 400); step(-60); }
            if (how === 'toward newer, then back') { step(80); touch('touchmove', 320); step(-60); }
            if (how === 'a box\'s own') { boxStep(80); touch('touchmove', 200, text); boxStep(60); }
            if (control) {
                step(80);
                feedHeard.get('focusin')({ type: 'focusin', target: control });
                feed.scrollTop = control.y; reading.observe(); frame();  // the engine reveals it
            }
            touch('touchend', 0, text);
            for (let i = 0; i < GLIDE_FRAMES + 3; i++) frame();
            const want = { 'held still': [true, 0], 'toward older': [false, short ? 300 : 440],
                'toward newer, then back': [false, 280], 'a box\'s own': [false, 300],
                'a control revealed above where it reached': [false, 250, 0],
                'a control revealed above where it began': [false, 330, 0] }[how];
            const seen = [reading.stick, gap(), ...(control ? [control.getBoundingClientRect().top] : [])];
            assert.deepEqual(seen, want, `${short ? 'a short feed' : 'a scrollable one'}, ${how}`);
        }
    }
});

test('a held press that carries a follower toward newer, a reply landed under it, follows that reply once it lets go, on a feed too short to scroll as well', t => {
    // As a finger's: its move into the reply (a selection dragged below the feed) was read as a move away from the end.
    for (const short of [false, true]) {
        const { reading, frame, gap, writes, hold, release, reply, step } = swipeRoom(t, short);
        hold('a held press'); frame();
        reply(300); step(80); step(60);
        const held = [reading.stick, gap(), [...writes]];
        release('a held press');
        for (let i = 0; i < SETTLE_FRAMES; i++) frame();
        assert.deepEqual([held, reading.stick, gap()], [[true, 160, []], true, 0], short ? 'a short feed' : 'a scrollable one');
    }
});

test('the end\'s pull farther than 48 px, no farther than a box above shrank before it was heard, ends no following', t => {
    const { feed, reading, frame, heard, row, last, writes, gap } = followRoom(t);
    row.height -= 80; last.y -= 80; feed.scrollHeight -= 80;  // a card above collapses: the end pulls the feed 80 px
    reading.observe();
    last.height += 150; feed.scrollHeight += 150;  // the reply grows past it
    frame(); heard.resized();
    assert.deepEqual([reading.stick, writes, gap()], [true, [150], 0]);
});

test('a rubber band at the feed\'s top writes nothing while it holds, at its apex too, however long: what grew is written once it is back', t => {
    for (const apex of [APEX_FRAMES, LONG_APEX]) for (const [how, owed] of [['grown at its apex', 60], ['owed before it', 150], ['nothing owed', 0]]) {
        const { feed, reading, writes, frame, frames, heard, stretch, lead, text, grow } = topRoom(t);
        const at = text.getBoundingClientRect().top, name = `${how}, its apex ${apex} frames`;
        if (how === 'owed before it') { grow(150); heard.resized([lead]); }
        stretch(-40); reading.observe();
        for (let i = 0; i < apex; i++) frame();  // its apex: no scroll
        // A band standing longer than any glide is no rest, and no frame waits on it: its spring's scroll looks again.
        const apexHeld = [reading.resting, frames.length > 0];
        if (how === 'grown at its apex') { grow(60); stretch(-40); heard.resized([lead]); stretch(-40); }
        else { stretch(-30); reading.observe(); for (let i = 0; i < SETTLE_FRAMES; i++) frame(); }  // on its way back
        assert.deepEqual([apexHeld, writes, feed.style.drawn, reading.resting], [[false, apex < GLIDE_FRAMES], [], owed ? -owed : 0, false],
            `${name}: drawn while it holds`);
        feed.scrollTop = 0; reading.observe();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([writes, feed.scrollTop, feed.style.drawn, text.getBoundingClientRect().top, frames.length, reading.resting],
            [owed ? [owed] : [], owed, 0, at, 0, true], name);
    }
});

test('a rubber band past the feed\'s end, its apex however long, leaves a follower following what grows under it and once it is back', t => {
    // Pulled there by a fling from above the end or by a finger at it; what grows as it springs back reaches past the
    // 48 px a follower's end is read within (nearBottom), or just to them.
    for (const from of ['above', 'the end']) for (const apex of [SETTLE_FRAMES, LONG_APEX])
    for (const under of [0, 30]) for (const grows of [48, 49, 100]) {
        const { feed, reading, frame, frames, heard, last, writes, finger, stretch, gap } = followRoom(t);
        finger('touchstart', 300);
        if (from === 'above') { last.height += 60; feed.scrollHeight += 60; heard.resized(); }  // owed under the finger
        finger('touchmove', 260); frame();  // down: to the end and past it
        if (from === 'above') { feed.scrollTop += 60; reading.observe(); frame(); }
        const limit = feed.scrollHeight - feed.clientHeight;
        stretch(limit + 120); reading.observe(); frame();  // pulled 120 px past the end
        finger('touchend');
        if (under) { last.height += under; feed.scrollHeight += under; stretch(limit + 120); heard.resized(); }
        for (let i = 0; i < apex; i++) frame();  // its apex: no scroll
        const apexHeld = [reading.resting, frames.length > 0];
        feed.scrollTop = limit + under; reading.observe();  // sprung back to the end
        last.height += grows; feed.scrollHeight += grows;
        frame(); heard.resized();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([apexHeld, reading.stick, gap(), writes, frames.length], [[false, apex < GLIDE_FRAMES], true, 0, [grows], 0],
            `from ${from}, its apex ${apex} frames, ${under} px grown under it, ${grows} px once back`);
    }
});

test('a rubber band past the feed\'s end that what grows under it takes in, no scroll after, leaves a follower following', t => {
    // The end moves past where the band drew the feed: no spring comes and no scroll tells, and the end lies up to the
    // 48 px a follower's end is read within (nearBottom), or farther, past where the feed stands.
    for (const from of ['above', 'the end']) for (const apex of [SETTLE_FRAMES, LONG_APEX])
    for (const past of [30, 120]) for (const beyond of [0, 48, 49, 100]) {
        const { feed, reading, frame, frames, heard, last, writes, finger, stretch, gap } = followRoom(t);
        finger('touchstart', 300);
        if (from === 'above') { last.height += 60; feed.scrollHeight += 60; heard.resized(); }  // owed under the finger
        finger('touchmove', 260); frame();
        if (from === 'above') { feed.scrollTop += 60; reading.observe(); frame(); }
        stretch(feed.scrollHeight - feed.clientHeight + past); reading.observe(); frame();
        finger('touchend');
        for (let i = 0; i < apex; i++) frame();  // its apex: no scroll
        last.height += past + beyond; feed.scrollHeight += past + beyond;
        frame(); heard.resized();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        const taken = [reading.resting, reading.stick, gap(), writes.slice(), frames.length], before = writes.length;
        last.height += 20; feed.scrollHeight += 20;  // and it grows on
        frame(); heard.resized();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([taken, [reading.resting, reading.stick, gap(), writes.slice(before), frames.length]],
            [[true, true, 0, beyond ? [beyond] : [], 0], [true, true, 0, [20], 0]],
            `from ${from}, its apex ${apex} frames, ${past} px past, the end ${beyond} px beyond the feed`);
    }
});

test('a feed standing up to two pixels past the end its sizes give is at its end, however long: it rests there and follows on', t => {
    // The end is told by two sizes, each rounded to a whole pixel, and the engine's own can lie past it (a fractional
    // device pixel ratio): a fling that lands there stands still, and no spring takes it back.
    for (const past of [1.5, 2]) {
        const { feed, reading, frame, frames, heard, last, writes, finger, stretch, gap } = followRoom(t);
        finger('touchstart', 300); finger('touchmove', 260); frame();
        stretch(3000 + past); reading.observe(); frame();
        finger('touchend');
        for (let i = 0; i < LONG_APEX; i++) frame();
        assert.deepEqual([reading.resting, frames.length], [true, 0], `${past} px past: at rest where it stands, no frame left`);
        last.height += 40; feed.scrollHeight += 40;  // a line more of the newest message, still within the end's reach
        frame(); heard.resized();
        assert.deepEqual([reading.stick, gap(), writes], [true, 0, [40 - past]], `${past} px past`);
    }
});

test('a scrollTop past a limit that no scroll of the motion reported is no rubber band: the feed rests on its frames', t => {
    // An engine keeps what the page writes within the feed's range and reports its own band by scrolling; a page that
    // keeps nothing there (a test's DOM, as the history suite's room read up from past its end) stands where written.
    const { reading, frame, frames, stretch, wheel } = growthRoom(t, { scrollTop: 3000 });
    stretch(3160); wheel(-1);
    for (let i = 0; i < GLIDE_FRAMES + SETTLE_FRAMES; i++) frame();
    assert.deepEqual([reading.resting, frames.length], [true, 0]);
});

// A follower a finger pulls `past` px beyond the feed's end, its touch moving to `to` ([x, y] from [150, 300]; up 40 px
// is a drag down the feed). `touch(type, x, y)` as the document and the feed hear it; `spring()`: the band back at the
// end, then its glide's frames; `written()`: a write's records and sizes delivered, every frame of its apex read.
function bandRoom(t, { past = 120, to = [150, 260] } = {}) {
    const room = followRoom(t);
    const { feed, reading, frame, stretch, last, heard, docHeard, feedHeard } = room;
    const touch = (type, x = 150, y = 300) => {
        const event = { type, target: last, timeStamp: 100, touches: type === 'touchend' ? [] : [{ clientX: x, clientY: y }] };
        if (type !== 'touchmove') docHeard.get(type)(event);
        if (type !== 'touchend') feedHeard.get(type)(event);
    };
    touch('touchstart'); touch('touchmove', ...to); frame();
    stretch(feed.scrollHeight - feed.clientHeight + past); reading.observe(); frame();
    const spring = () => {
        const end = feed.scrollHeight - feed.clientHeight;
        if (feed.scrollTop > end) { feed.scrollTop = end; reading.observe(); }
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    };
    const written = (read) => {
        const path = [read()];
        heard.listed();
        for (let i = 0; i < APEX_FRAMES; i++) { frame(); if (!i) heard.resized(); path.push(read()); }
        return path;
    };
    return { ...room, touch, spring, written };
}

test('a reply arriving while a rubber band draws a follower past the feed\'s end moves no row: the band springs back to the end it moved', t => {
    // The incoming route (chat.js withRemoteActivity -> withStableViewport -> mutate): what the write adds below moves
    // the end the band springs back to, no row as drawn, whether it leaves the band shorter or takes it in, under the
    // finger or just lifted. The line read is the newest message's row, a paragraph in it, or that row drawn anew. Every
    // frame of its apex is checked; once nothing holds the follower, it follows the end.
    for (const read of ['its row', 'a paragraph in it', 'its row drawn anew']) for (const grows of [60, 200])
    for (const lifted of [false, true]) {
        const room = bandRoom(t);
        const { feed, reading, writes, stretch, gap, addRow, touch, spring, written } = room;
        let { last } = room;
        if (read === 'a paragraph in it') {
            last.origin = () => last.y + feed.style.drawn;
            boxesIn(feed, last, [{ dy: 0, height: 100 }, { dy: 100, height: 100 }]);
            last.contains = (node) => node === last || last.children.includes(node);
        }
        if (lifted) touch('touchend');
        const at = feed.scrollTop, top = () => last.getBoundingClientRect().top, drawn = top();
        reading.mutate(() => {
            if (read === 'its row drawn anew') {
                Object.assign(last, { isConnected: false, inFeed: false });
                feed.children.splice(feed.children.indexOf(last), 1);
                last = addRow({ historyId: 'chat:last', y: last.y, height: last.height });
            }
            addRow({ historyId: 'chat:reply', y: last.y + last.height, height: grows });
            feed.scrollHeight += grows; stretch(at);  // the engine keeps the feed where the band drew it
            return true;
        }, { remoteContent: true });
        const path = written(top);  // its apex: no scroll
        // Lifted, a band taken in leaves nothing holding the follower: on its next rest it follows the end.
        const holds = !lifted || grows < 120, name = `${read}, ${grows} px below, ${lifted ? 'lifted' : 'under the finger'}`;
        assert.deepEqual([path.slice(0, holds ? path.length : 1).every((y) => y === drawn), feed.style.drawn,
            holds ? [writes.slice(), feed.scrollTop] : []], [true, 0, holds ? [[], at] : []], `${name}: as drawn while held`);
        if (!lifted) touch('touchend');
        spring();
        assert.deepEqual([reading.stick, gap(), writes, reading.resting], [true, 0, grows > 120 ? [grows - 120] : [], true],
            `${name}: the end, once back`);
    }
});

test('the composer\'s room taken or given while a rubber band draws the feed past its end writes nothing under it', t => {
    // chat.js reflowViewport: reading.reflow(updateMessagesPadding), the feed's end spacer written inside it as the
    // composer's capsule row folds or comes back. A write under the band would cut its spring short; what moved is the
    // end the band springs back to, laid out once it is back. Taken in once lifted, nothing holds the follower.
    for (const by of [40, -40, 200]) for (const lifted of [false, true]) {
        const { feed, reading, frame, writes, stretch, gap, last, touch, spring } = bandRoom(t);  // no box is put in or resized
        if (lifted) touch('touchend');
        const at = feed.scrollTop, top = () => last.getBoundingClientRect().top, drawn = top();
        reading.reflow(() => { feed.scrollHeight += by; stretch(at); });
        const path = [top()];
        for (let i = 0; i < APEX_FRAMES; i++) { frame(); path.push(top()); }
        const free = lifted && by > 120, name = `${by} px, ${lifted ? 'lifted' : 'under the finger'}`;
        assert.deepEqual(free ? [reading.stick, gap()] : [path.every((y) => y === drawn), writes, feed.scrollTop],
            free ? [true, 0] : [true, [], at], `${name}: ${free ? 'followed at once' : 'as drawn while held'}`);
        if (!lifted) touch('touchend');
        spring();
        assert.deepEqual([reading.stick, gap(), reading.resting], [true, 0, true], `${name}: the end, once back`);
    }
});

test('a finger read as no drag of the feed, sideways or under its slop, that the engine draws past the end holds that band through its lift', t => {
    // drawer_drag.js decides a touch's axis (DRAG.slop, DRAG.axisRatio): a thumb's arc is sideways, a short touch has
    // none, and the feed scrolls under either. The band is that touch's motion's: its apex is no rest, and a reply then
    // moves nothing.
    for (const how of ['sideways', 'short']) for (const then of ['its apex', 'a reply']) {
        const past = how === 'sideways' ? 40 : 8;
        const { feed, reading, writes, stretch, gap, last, addRow, touch, spring, written } = bandRoom(t,
            { past, to: how === 'sideways' ? [185, 270] : [150, 293] });
        touch('touchend');
        const at = feed.scrollTop, top = () => last.getBoundingClientRect().top, drawn = top();
        if (then === 'a reply') reading.mutate(() => {
            addRow({ historyId: 'chat:reply', y: last.y + last.height, height: past / 2 });
            feed.scrollHeight += past / 2; stretch(at);
            return true;
        }, { remoteContent: true });
        const path = written(top);  // its apex: no scroll yet
        assert.deepEqual([reading.resting, feed.scrollTop, path.every((y) => y === drawn), writes], [false, at, true, []],
            `${how}, ${then}: held`);
        spring();
        assert.deepEqual([reading.stick, gap(), reading.resting], [true, 0, true], `${how}, ${then}: the end, once back`);
    }
});

test('what grows under a still finger\'s rubber band past the feed\'s end, heard with no scroll, moves no row a reflow reads after it', t => {
    // A picture's bytes or a live part of the newest message laid out under the band (heard: no write, no scroll), then a
    // reflow with no geometry of its own (a refit, a row's restyle: chat.js). What grew moved the end the band springs
    // back to, no row as drawn, whether it took the band in or left it shorter, its apex a part of a pixel past, or after
    // a take-back drawn under the band (the owner's own move of the end); once let go, the follower follows the end.
    for (const how of ['taken in', 'left shorter', 'its apex a part of a pixel past', 'after a take-back drawn under it']) {
        const past = how === 'its apex a part of a pixel past' ? 120.5 : 120;
        const { feed, reading, frame, heard, picture, row, last, writes, stretch, gap, touch, spring } = bandRoom(t, { past });
        const at = feed.scrollTop, top = () => last.getBoundingClientRect().top;
        if (how === 'after a take-back drawn under it') {
            // A part above shrinks under the band: taken back, drawn, and the engine keeps the feed where the band drew
            // it through that layout too.
            const set = feed.style.setProperty;
            feed.style.setProperty = (...args) => { const raw = feed.scrollTop; set(...args); stretch(raw); };
            picture.height -= 30; row.y -= 30; last.y -= 30; feed.scrollHeight -= 30; stretch(at); heard.resized();
        }
        const drawn = top(), owed = feed.style.drawn;
        const grows = { 'left shorter': 40, 'its apex a part of a pixel past': 119 }[how] ?? 200;
        last.height += grows; feed.scrollHeight += grows; stretch(at); heard.resized();
        reading.reflow();
        const path = [top()];
        for (let i = 0; i < APEX_FRAMES; i++) { frame(); path.push(top()); }
        assert.deepEqual([path.every((y) => y === drawn), writes, feed.scrollTop, feed.style.drawn], [true, [], at, owed],
            `${how}: as drawn while held`);
        touch('touchend');
        spring();
        assert.deepEqual([reading.stick, gap(), reading.resting], [true, 0, true], `${how}: the end, once back`);
    }
});

test('a finger\'s pull in the frame a rubber band\'s end moved, and its drag back, move the rows as the finger does', t => {
    // Only what moved the end while the feed stood where its place was measured is carried (reband): a scroll since is
    // read as one, here a pull past where the band drew the feed in the frame the newest message grew, then a drag back.
    // Nothing is written under either, nor by the reflows after them, nor once the feed rests.
    const { feed, reading, frame, heard, last, writes, stretch, touch } = bandRoom(t);
    const at = feed.scrollTop, top = () => last.getBoundingClientRect().top, drawn = top();
    last.height += 200; feed.scrollHeight += 200; stretch(at);
    touch('touchmove', 150, 230); stretch(at + 30); reading.observe();  // pulled 30 px on in that frame
    heard.resized(); reading.reflow();
    const pulled = [top(), feed.scrollTop, writes.slice()];
    touch('touchmove', 150, 280); stretch(at - 20); reading.observe(); frame();  // dragged 50 px back
    reading.reflow();
    assert.deepEqual([pulled, [top(), feed.scrollTop, writes.slice()]], [[drawn - 30, at + 30, []], [drawn + 20, at - 20, []]]);
    touch('touchend');
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([top(), writes, reading.resting], [drawn + 20, [], true], 'at rest');
});

test('an engine that takes a rubber band in by pulling the scroll to the end that moved, before that scroll is read, has nothing written over it', t => {
    // The other engine of the reply and the composer's room above (makeSeriesDom's own clamp, no stretch): the layout
    // that moved the end 60 or 40 px into a band of 120 also pulled the scroll to it. The band is carried where it was
    // measured (reband), the pull read as the engine's: nothing moves the newest message from where the pull drew it.
    for (const how of ['a reply', 'the composer\'s room']) {
        const { feed, reading, frame, last, addRow, writes, gap, touch, spring, written } = bandRoom(t);
        const by = how === 'a reply' ? 60 : 40, top = () => last.getBoundingClientRect().top;
        const native = top() + 120 - by, path = [];  // the band less what the end moved: where the engine's pull leaves it
        if (how === 'a reply') {
            reading.mutate(() => {
                addRow({ historyId: 'chat:reply', y: last.y + last.height, height: by }); feed.scrollHeight += by;
                return true;
            }, { remoteContent: true });
            path.push(...written(top));
        } else {
            reading.reflow(() => { feed.scrollHeight += by; });
            path.push(top());
            for (let i = 0; i < APEX_FRAMES; i++) { frame(); path.push(top()); }
        }
        assert.deepEqual([path.every((y) => y === native), gap(), writes], [true, 0, []], `${how}: as the engine left it`);
        touch('touchend'); spring();
        assert.deepEqual([top(), reading.stick, gap(), writes, reading.resting], [native, true, 0, [], true], `${how}: at rest`);
    }
});

test('what grows under a rubber band in the layout the spring or the finger moved the feed a pixel, reflowed before that scroll is read, takes the band in with no jump', t => {
    // The band is carried at the scroll it was measured at (reband), whatever moved the feed since. A reflow before
    // that scroll is read keeps the place read, as for any scroll still unread: that pixel at most, never the band.
    for (const by of [-1, 1]) {
        const { feed, reading, frame, heard, last, writes, stretch, gap, touch, spring } = bandRoom(t);
        const at = feed.scrollTop, top = () => last.getBoundingClientRect().top, drawn = top();
        last.height += 200; feed.scrollHeight += 200; stretch(at + by); heard.resized();
        reading.reflow();
        const path = [top()];
        reading.observe();  // that scroll's event, then its frame and the apex's
        for (let i = 0; i < APEX_FRAMES; i++) { frame(); path.push(top()); }
        assert.deepEqual([path.every((y) => Math.abs(y - drawn) <= 1), Math.abs(feed.scrollTop - at) <= 1, writes,
            feed.style.drawn], [true, true, [], 0], `${by} px: as drawn while held`);
        touch('touchend'); spring();
        assert.deepEqual([reading.stick, gap(), reading.resting], [true, 0, true], `${by} px: the end, once back`);
    }
});

test('a take-back drawn under a rubber band, the band then taken in, keeps the line where it is drawn as what lies above shrinks under the end\'s pull; let go, the end is followed', t => {
    // Where the owner leaves the feed is where the band lets what it drew reach (settle): the engine's pull to the end
    // that came nearer (120 px) is its own, the take-back the rest of the 200 px gone above. Nothing left the end: the
    // pull moves the edge the follower stands at once (heardMove), and once let go the end is followed.
    const { feed, reading, frame, heard, picture, row, last, writes, stretch, touch, spring, gap } = bandRoom(t);
    const at = feed.scrollTop, top = () => last.getBoundingClientRect().top, drawn = top();
    const set = feed.style.setProperty;  // the engine keeps the feed where the band drew it through the take-back's layout
    feed.style.setProperty = (...args) => { const raw = feed.scrollTop; set(...args); stretch(raw); };
    picture.height -= 30; row.y -= 30; last.y -= 30; feed.scrollHeight -= 30; stretch(at); heard.resized();
    last.height += 200; feed.scrollHeight += 200; stretch(at); heard.resized();
    picture.height -= 200; row.y -= 200; last.y -= 200; feed.scrollHeight -= 200; heard.resized();
    const shrunk = [top(), writes.slice()];
    reading.observe(); frame();
    const kept = reading.stick;
    touch('touchend'); spring();
    assert.deepEqual([shrunk, kept, top(), writes, reading.stick, gap()],
        [[drawn, [-80]], true, drawn - 80, [-80, -30, 80], true, 0]);
});

test('what lies above shrinking under a rubber band, the scroll pulled in to the end that came nearer, moves the rows as that pull does: no band grown past the end is taken back', t => {
    // The engine's own clamp (makeSeriesDom, no stretch) takes the band of 120 px in with what shrank above, 200 or
    // 60 px: the newest message is then drawn 300 px down the view, where the band springs back to, as with no owner at
    // all. The pull counts once (settle): heard before its scroll is read or after it, or in a write that shrinks the part
    // (mutate), nothing is written or drawn over it, and the follower is followed on.
    for (const by of [200, 60]) for (const how of ['heard, then its scroll read', 'its scroll read, then heard', 'written']) {
        const { feed, reading, frame, heard, picture, row, last, writes, gap, touch, spring } = bandRoom(t);
        const top = () => last.getBoundingClientRect().top, name = `${by} px, ${how}`;
        const shrink = () => { picture.height -= by; row.y -= by; last.y -= by; feed.scrollHeight -= by; };
        if (how === 'written') reading.mutate(() => { shrink(); return true; }, { remoteContent: true });
        else shrink();
        const path = [top()];
        if (how === 'heard, then its scroll read') { heard.resized(); path.push(top()); reading.observe(); }
        else if (how === 'its scroll read, then heard') { reading.observe(); frame(); path.push(top()); heard.resized(); }
        else { heard.listed(); reading.observe(); }
        for (let i = 0; i < APEX_FRAMES; i++) { frame(); if (!i) heard.resized(); path.push(top()); }
        assert.deepEqual([path.every((y) => y === 300), feed.style.drawn, writes, gap()], [true, 0, [], 0],
            `${name}: as the pull left it`);
        touch('touchend'); spring();
        assert.deepEqual([top(), reading.stick, gap(), writes, reading.resting], [300, true, 0, [], true], `${name}: at rest`);
    }
});

test('a held follower\'s end pulled nearer by what shrank above, after the newest message grew, counts that pull once: let go, the end and the next reply are followed', t => {
    // The newest message grows 80 px under the hold, then a part above shrinks 200 px and the engine pulls the scroll
    // 120 px up to the end that came nearer. Held, the passage is kept (80 px taken back) and the pull is the end's: it
    // moves the edge the follower stands at once, heard before its scroll is read or after (heardMove, settle). A finger
    // that moved the feed away first has left the end: nothing that grows or shrinks brings it back.
    for (const how of [...HOLDS, 'a finger that left first']) for (const order of ['heard first', 'its scroll read first']) {
        const { feed, reading, frame, heard, picture, row, last, writes, gap, hold, release, finger, addRow } = followRoom(t);
        const left = how === 'a finger that left first', name = `${how}, ${order}`;
        if (left) {
            finger('touchstart', 300); finger('touchmove', 340); frame();  // up: following ends
            feed.scrollTop -= 150; reading.observe(); frame();
        } else hold(how);
        const at = last.getBoundingClientRect().top;
        last.height += 80; feed.scrollHeight += 80; heard.resized(); frame();
        picture.height -= 200; row.y -= 200; last.y -= 200; feed.scrollHeight -= 200;
        if (order === 'heard first') { heard.resized(); reading.observe(); frame(); }
        else { reading.observe(); frame(); heard.resized(); }
        const held = [reading.stick, last.getBoundingClientRect().top, gap()];
        if (left) finger('touchend'); else release(how);
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        const rest = [reading.stick, gap()];
        reading.mutate(() => {
            addRow({ historyId: 'chat:next', y: feed.scrollHeight, height: 100 }); feed.scrollHeight += 100; return true;
        }, { remoteContent: true });
        assert.deepEqual([held, rest, reading.stick, gap()], left ? [[false, at, 230], [false, 230], false, 330]
            : [[true, at, 80], [true, 0], true, 0], name);
    }
});

test('a reply arriving below while a finger holds the feed past its start moves no row: that band is the start\'s', t => {
    const { feed, reading, frame, heard, writes, finger, stretch, addRow, text } = topRoom(t);
    finger('touchstart', 300); finger('touchmove', 340); frame();
    stretch(-40); reading.observe(); frame();  // pulled 40 px past the start
    const top = () => text.getBoundingClientRect().top, drawn = top();
    reading.mutate(() => {
        addRow({ historyId: 'chat:reply', y: feed.scrollHeight, height: 200 }); feed.scrollHeight += 200; stretch(-40);
        return true;
    }, { remoteContent: true });
    heard.resized(); reading.reflow(); frame();
    assert.deepEqual([top(), writes, feed.style.drawn, feed.scrollTop], [drawn, [], 0, -40], 'as drawn while held');
    finger('touchend'); feed.scrollTop = 0; reading.observe();  // its spring back to the start
    for (let i = 0; i < GLIDE_FRAMES; i++) frame();
    assert.deepEqual([top(), writes, reading.resting], [drawn - 40, [], true], 'back at the start');
});

test('a follower held through a reflow keeps the passage, and follows the newest message once let go', t => {
    for (const how of HOLDS) {
        const { feed, reading, frame, heard, picture, row, last, writes, gap, hold, release } = followRoom(t);
        hold(how);
        last.height += 150; feed.scrollHeight += 150; heard.resized();  // the newest message grows under the hold
        picture.height += 60; row.y += 60; last.y += 60; feed.scrollHeight += 60; heard.resized();  // a picture above
        reading.observe(); frame();
        const at = last.getBoundingClientRect().top;
        reading.reflow(() => { feed.clientHeight -= 30; });  // a header or the keyboard
        assert.deepEqual([writes, last.getBoundingClientRect().top], [[60], at], `${how}: the passage kept`);
        release(how);
        for (let i = 0; i < SETTLE_FRAMES; i++) frame();
        assert.deepEqual([reading.stick, gap(), writes], [true, 0, [60, 180]], `${how}: the end once let go`);
    }
});

test('a follower held through a change of the viewport alone keeps the passage, and the end once let go', t => {
    for (const how of HOLDS) {
        const { feed, reading, frame, last, writes, gap, hold, release } = followRoom(t);
        hold(how);
        const at = last.getBoundingClientRect().top;
        reading.reflow(() => { feed.clientHeight -= 30; });
        assert.deepEqual([writes, last.getBoundingClientRect().top], [[], at], `${how}: the passage kept`);
        release(how);
        for (let i = 0; i < SETTLE_FRAMES; i++) frame();
        assert.deepEqual([reading.stick, gap(), writes], [true, 0, [30]], `${how}: the end once let go`);
    }
});

test('a follower whose place a reflow let go has the passage read as a hold begins: what grows above it is taken back', t => {
    for (const how of HOLDS) {
        const { feed, reading, frame, heard, picture, row, last, writes, gap, hold, release } = followRoom(t);
        reading.reflow(() => { feed.clientHeight -= 30; });  // followed: no row is the place
        reading.observe(); frame();
        hold(how);
        const at = last.getBoundingClientRect().top;
        picture.height += 60; row.y += 60; last.y += 60; feed.scrollHeight += 60; heard.resized();
        assert.deepEqual([writes, last.getBoundingClientRect().top], [[60], at], how);
        release(how);
        for (let i = 0; i < SETTLE_FRAMES; i++) frame();
        assert.deepEqual([reading.stick, gap()], [true, 0], how);
    }
});

test('a room whose place is put back hears what grows from that frame on', t => {
    const { row, reading, writes, frame, heard, grow } = growthRoom(t, { observers: true });
    reading.observe(); frame(); heard.resized();
    const at = row.getBoundingClientRect().top;
    reading.request(); frame(); frame();  // the place put back (the room shown again)
    grow(150);  // a picture loads before the next frame
    frame(); heard.resized();
    assert.deepEqual([writes, row.getBoundingClientRect().top], [[150], at]);
});

test('a height that changes with a box sized by it keeps the passage for the reflow it owes, which puts it back', t => {
    const { feed, row, picture, reading, writes, frame, heard } = growthRoom(t, { observers: true });
    frame(); heard.resized();
    const at = row.getBoundingClientRect().top;
    // The keyboard rises: the feed 100 px shorter, a picture sized by the viewport (vh) 40 px shorter, heard before the
    // feed's own resize is.
    feed.clientHeight -= 100; picture.height -= 40; row.y -= 40; feed.scrollHeight -= 40;
    heard.resized();
    assert.deepEqual(writes, [], 'nothing written while the reflow is owed');
    reading.reflow(() => {});
    assert.equal(row.getBoundingClientRect().top, at, 'the reflow puts the passage back');
    reading.observe(); frame(); reading.reflow();
    assert.equal(row.getBoundingClientRect().top, at, 'and keeps it');
});

test('a line the feed\'s end holds below its place keeps that line and that hold through a wrap, whichever is read first', t => {
    for (const how of ['heard first', 'its scroll first', 'held through a wrap']) {
        const { feed, reading, frame, heard, tall, above, line, below } = tallRoom(t);
        feed.scrollHeight = 2420;  // the row reaches the feed's end, 120 px below the view
        endKept(feed); frame(); heard.resized();
        const at = line.getBoundingClientRect().top;
        below.height -= 200; tall.height -= 200; feed.scrollHeight -= 200;  // the end pulls the feed 80 px up
        if (how === 'its scroll first') { reading.observe(); frame(); heard.resized(); }
        else { heard.resized(); reading.observe(); frame(); frame(); }
        assert.equal(line.getBoundingClientRect().top, at + 80, `${how}: held 80 px below its place`);
        if (how === 'its scroll first') {
            below.height += 80; tall.height += 80; feed.scrollHeight += 80;  // room below given back
            heard.resized(); reading.observe(); frame(); frame();
            assert.equal(line.getBoundingClientRect().top, at, `${how}: put back`);
        }
        // A narrower width wraps the row anew: 20 px more above the line and, but held through a wrap, the room below back.
        feed.clientWidth = feed.offsetWidth = 360;
        above.height += 20; line.dy += 20; below.dy += 20; tall.height += 20; feed.scrollHeight += 20;
        if (how !== 'held through a wrap') { below.height += 200; tall.height += 200; feed.scrollHeight += 200; }
        reading.reflow(); frame(); frame();
        if (how === 'held through a wrap') {
            assert.equal(line.getBoundingClientRect().top, at + 80, `${how}: held still`);
            reading.observe(); frame();
            below.height += 100; tall.height += 100; feed.scrollHeight += 100;
            heard.resized(); reading.observe(); frame(); frame();
        }
        assert.equal(line.getBoundingClientRect().top, at, how);
    }
});

// A long paragraph of plain words (WORDS of them, `perLine` to a 20 px line at the feed's width) read across the band's
// top, in a bubble whose last line ends with an inline link (`display`: or a block in its place, a quote or a code
// block after the words); the engine's caret finds the first word of the line at a point, and a range's box is the
// line its word lies on.
function paragraphRoom(t, { bottom, display = 'inline', wakeRow }) {
    const room = growthRoom(t, { observers: true, band: () => ({ top: 0, bottom }), wakeRow });
    const { feed, addRow } = room;
    room.row.height = 0; room.row.y = -5000;
    const doc = feed.ownerDocument, WORDS = 200;
    const perLine = () => Math.floor((feed.clientWidth - 40) / 40), lines = () => Math.ceil(WORDS / perLine());
    const bubble = addRow({ historyId: 'chat:paragraph', y: feed.scrollTop - 100, height: 0 });
    Object.defineProperty(bubble, 'height', { get: () => (lines() + 1) * 20, set() {} });  // its words, then its time
    const top = () => bubble.getBoundingClientRect().top;
    const box = (at, height, width = 400) => ({ top: at, bottom: at + height, left: 0, right: width, width, height });
    const p = { parentElement: bubble, isConnected: true, inFeed: true, getBoundingClientRect: () => box(top(), lines() * 20) };
    const text = { nodeType: 3, length: WORDS, isConnected: true, parentElement: p };
    const link = { parentElement: p, isConnected: true, inFeed: true, children: [],
        getBoundingClientRect: () => box(top() + (lines() - 1) * 20, 20, 120) };
    Object.assign(p, { children: [link], childNodes: [text, link], contains: node => [p, text, link].includes(node) });
    bubble.children = [p];
    doc.caretPositionFromPoint = (x, y) => {
        const index = Math.floor((y - top()) / 20);
        return index >= 0 && index < lines() ? { offsetNode: text, offset: index * perLine() } : null;
    };
    doc.createRange = () => {
        let at = 0;
        return { setStart: (node, offset) => { at = offset; }, setEnd() {},
            getBoundingClientRect: () => box(top() + Math.floor(at / perLine()) * 20, 20, 10) };
    };
    doc.defaultView.getComputedStyle = node => ({ overflowAnchor: 'none', display: node === link ? display : 'block' });
    return { ...room, bubble, wordTop: index => top() + Math.floor(index / perLine()) * 20 };
}

test('a jump reaches a sleeping paragraph before its observer and still keeps the word through a wrap', t => {
    let sleeping;
    const { feed, reading, frame, bubble, wordTop } = paragraphRoom(t, { bottom: 300,
        wakeRow: node => { if (node === sleeping || node.parentElement === sleeping) sleeping = null; } });
    const doc = feed.ownerDocument, caret = doc.caretPositionFromPoint;
    sleeping = bubble;
    doc.caretPositionFromPoint = (x, y) => sleeping ? { offsetNode: bubble, offset: 0 } : caret(x, y);
    reading.remember(true); frame();
    feed.clientWidth = feed.offsetWidth = 300; feed.scrollHeight += 220;
    reading.reflow(); frame();
    assert.equal(wordTop(45), 0, 'the caret found the word inside the row before it wrapped');
});

test('a narrower width that wraps a long paragraph anew keeps the words read at the band\'s top, not a part below them', t => {
    for (const [display, bottom] of [['inline', 300], ['inline', 500], ['block', 300]]) {
        const { feed, reading, frame, heard, wordTop } = paragraphRoom(t, { bottom, display });
        reading.remember(true); frame(); heard.resized();
        assert.equal(wordTop(45), 0, 'the line at the band\'s top begins with the 46th word');
        feed.clientWidth = feed.offsetWidth = 300; feed.scrollHeight += 220;  // 6 words a line, not 9
        reading.reflow(); frame(); frame();
        assert.equal(wordTop(45), 0, `an ${display} part last, the band's bottom at ${bottom}`);
    }
});

test('a hidden history write keeps the words on the first show after they wrap', t => {
    for (const scrollEcho of [false, true]) {
        const { feed, reading, frame, heard, bubble, wordTop, show, addRow } = paragraphRoom(t, { bottom: 300 });
        reading.remember(true); frame(); heard.resized();
        assert.equal(wordTop(45), 0);
        const top = feed.scrollTop;
        show(false);
        const appended = reading.mutate(() => {
            feed.scrollHeight += 30;
            return addRow({ historyId: 'chat:new', y: bubble.y + bubble.height, height: 30 });
        }, { remoteContent: true });
        const oldHeight = bubble.height;
        feed.clientWidth = feed.offsetWidth = 300;
        feed.scrollHeight += bubble.height - oldHeight;
        appended.y += bubble.height - oldHeight;
        if (scrollEcho) reading.reflow();  // resize already notified the owner of the new width, but while hidden
        frame(); frame();
        assert.equal(feed.scrollTop, top, 'the hidden write and resize did not scroll');
        assert.equal(wordTop(45), 40, 'the same word moved down by two lines before restoration');
        if (scrollEcho) reading.observe();  // a layout scroll event with no reader motion, still unread on show
        show(true); reading.shown();
        assert.equal(wordTop(45), 0, 'return puts back the same word before the next frame');
        frame(); frame();
        assert.equal(wordTop(45), 0, 'later frames keep it there');
        assert.equal(reading.pending, false, 'the live passage is not a saved bookmark');
    }
});

test('under an open place the words read stay those through every width, though a point of the band shows the window', t => {
    const { feed, reading, frame, heard, bubble, wordTop } = paragraphRoom(t, { bottom: 300 }), doc = feed.ownerDocument;
    reading.remember(true); frame(); heard.resized();
    assert.equal(wordTop(45), 0, 'the line at the band\'s top begins with the 46th word');
    const caret = doc.caretPositionFromPoint;
    let looked = 0;
    feed.closest = selector => (selector === '[data-covered]' ? feed : null);  // room_retire.js `cover`
    doc.caretPositionFromPoint = () => { looked += 1; return { offsetNode: doc.body, offset: 0 }; };  // the window's own text
    for (const width of [300, 240, 360, 400]) {
        const was = bubble.height;
        feed.clientWidth = feed.offsetWidth = width; feed.scrollHeight += bubble.height - was;
        reading.reflow(); frame(); frame();
        assert.equal(wordTop(45), 0, `at ${width} px`);
    }
    assert.equal(looked, 0, 'no word is looked for through the window');
    feed.closest = () => null; doc.caretPositionFromPoint = caret;
    feed.scrollTop += 40; reading.observe(); frame();  // the window gone, the reader reads on two lines
    feed.clientWidth = feed.offsetWidth = 300; feed.scrollHeight += 220;
    reading.reflow(); frame(); frame();
    assert.equal(wordTop(63), 0, 'a move of the reader\'s finds the words anew');
});

test('a key pressed in an open place is no reading of the room under it', t => {
    const f = fixture(t), moved = [], body = f.feed.ownerDocument.body;
    f.reading.bindGestures(direction => moved.push(direction));
    f.gesture({ type: 'pointerdown', target: { inFeed: true } });  // the feed was pressed last before the place opened
    f.reading.request();
    f.feed.closest = selector => (selector === '[data-covered]' ? f.feed : null);
    f.gesture({ type: 'keydown', key: 'PageDown', target: body }); f.frame();
    assert.deepEqual([f.reading.pending, moved], [true, []], 'the saved place waits');
    f.feed.closest = () => null;
    f.gesture({ type: 'keydown', key: 'PageDown', target: body }); f.frame();
    assert.deepEqual([f.reading.pending, moved], [false, [1]]);
});

test('a paragraph removed by a hidden write falls back to its live row', t => {
    const { feed, reading, frame, heard, bubble, show } = paragraphRoom(t, { bottom: 300 });
    reading.remember(true); frame(); heard.resized();
    const rowTop = bubble.getBoundingClientRect().top, scrollTop = feed.scrollTop;
    show(false);
    reading.mutate(() => {
        const [paragraph] = bubble.children;
        paragraph.isConnected = paragraph.childNodes[0].isConnected = false;
        bubble.children = [];
        bubble.y += 25; feed.scrollHeight += 25;
    });
    assert.equal(feed.scrollTop, scrollTop, 'a missing paragraph never writes while hidden');
    show(true); reading.shown();
    assert.equal(bubble.getBoundingClientRect().top, rowTop, 'the surviving row keeps its old top');
    frame(); frame();
    assert.equal(feed.scrollTop, scrollTop + 25, 'there was one correction, with no bookmark pending');
    assert.equal(reading.pending, false);
});

test('the words read move with a step read only after a turn, and stay those through the widths after it', t => {
    // A swipe's last step (two lines toward older) is read only once the phone has turned (HTML runs the resize first):
    // the words read before it are moved by as much, not found anew in lines no reflow has laid out. Those words stay
    // the place through each later width, and the first width puts back the words the band's top showed at the turn.
    for (const [then, word, at] of [[240, 27, 40], [400, 9, 0]]) {
        const { feed, reading, frame, heard, bubble, finger, wordTop } = paragraphRoom(t, { bottom: 300 });
        reading.remember(true); frame(); heard.resized();
        finger('touchstart', 300); finger('touchmove', 340); frame();
        feed.scrollTop -= 40; reading.observe(); frame();  // words 27 to 35 at the band's top
        finger('touchmove', 380); frame();
        feed.scrollTop -= 40; finger('touchend');  // words 9 to 17, the step's scroll still unread
        assert.equal(wordTop(9), 0, 'the band\'s top shows the 10th word as the phone turns');
        const width = (to) => {
            const was = bubble.height;
            feed.clientWidth = feed.offsetWidth = to; feed.scrollHeight += bubble.height - was;
        };
        width(300); reading.observe(); frame(); reading.reflow();
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.equal(wordTop(27), 40, 'at rest the words read lie where the step left them');
        width(then); reading.reflow(); frame(); frame();
        assert.equal(wordTop(word), at, `then ${then} px`);
    }
});

test('a handle dragged a step at a time keeps the same words read, not the words each new line at the band\'s top begins with', t => {
    const { feed, reading, frame, heard, bubble, wordTop } = paragraphRoom(t, { bottom: 300 });
    reading.remember(true); frame(); heard.resized();
    assert.equal(wordTop(45), 0, 'the line at the band\'s top begins with the 46th word');
    // 8, 7, 6 and 5 words a line: each wrap puts the 46th word inside a line that begins earlier (40, 42, 42), and a
    // place found anew from there would walk back a line a step.
    for (const width of [360, 320, 280, 240]) {
        const was = bubble.height;
        feed.clientWidth = feed.offsetWidth = width; feed.scrollHeight += bubble.height - was;
        reading.reflow(); frame(); frame();
        assert.equal(wordTop(45), 0, `at ${width} px`);
    }
    feed.scrollTop += 40; reading.observe(); frame();  // the reader reads on two lines (words 55 to 59 at the top)
    feed.clientWidth = feed.offsetWidth = 400; feed.scrollHeight -= 340;
    reading.reflow(); frame(); frame();
    assert.equal(wordTop(55), 0, 'a move of the reader\'s finds the words anew');
});

// The reading owner and the card's renderer in one write (chat_render_batch.js keepPlace): older Notes are prepended to an open
// timeline, or released from above the line read, while the reader is inside it. The renderer keeps the line shown where it was
// by scrolling the box; the outer feed then has nothing to take back. A scroll of the box the reader made stays the reader's.
function timelineRoom(t, { noteInset = 0 } = {}) {
    const prior = { frame: globalThis.requestAnimationFrame, rect: ElementStub.prototype.getBoundingClientRect,
        matches: ElementStub.prototype.matches, closest: ElementStub.prototype.closest, queryAll: ElementStub.prototype.querySelectorAll };
    const frames = [];
    globalThis.requestAnimationFrame = callback => frames.push(callback);
    t.after(() => { globalThis.requestAnimationFrame = prior.frame; ElementStub.prototype.getBoundingClientRect = prior.rect;
        ElementStub.prototype.matches = prior.matches; ElementStub.prototype.closest = prior.closest;
        ElementStub.prototype.querySelectorAll = prior.queryAll; });
    const doc = { body: {}, documentElement: {}, addEventListener() {}, removeEventListener() {}, byId: new Map(), createElement: tag => new ElementStub(tag, doc),
        defaultView: { getComputedStyle: box => ({ overflowY: box?.isBox ? 'auto' : '' }) } };
    // A selector as the page's own parts use them here: a class, or a data attribute with or without its value.
    ElementStub.prototype.matches = function (selector) {
        return selector.split(',').some((part) => {
            const data = /^\[data-([a-z-]+)(?:="([^"]*)")?\]$/.exec(part.trim());
            if (data) { const key = data[1].replace(/-([a-z])/g, (_all, char) => char.toUpperCase());
                return Object.hasOwn(this.dataset, key) && (data[2] === undefined || this.dataset[key] === data[2]); }
            return part.trim().startsWith('.') && this.classList.contains(part.trim().slice(1));
        });
    };
    ElementStub.prototype.closest = function (selector) {
        for (let node = this; node; node = node.parentElement) if (node.matches?.(selector)) return node;
        return null;
    };
    // The page's combined selectors (a card's parts, its transient notes) as a browser reads them: any one of their parts.
    ElementStub.prototype.querySelectorAll = function (selector) {
        if (!selector.includes(',')) return prior.queryAll.call(this, selector);
        const all = this.children.filter(child => child.nodeType !== 3).flatMap(child => [child, ...child.querySelectorAll('*')]);
        return all.filter(node => selector.split(',').some(part => node.matches?.(part.trim())));
    };
    const feed = new ElementStub('div', doc);
    feed.isConnected = true;
    // A Notes line gains leading space when it stops being :first-child, as in style.css.
    const inset = node => node.classList.contains('chat-live-line') && node.previousElementSibling ? noteInset : 0;
    const height = node => node === feed ? node.clientHeight : node.modelHeight
        ?? (node.classList.contains('chat-live-line') ? 100 + inset(node) : 0);
    ElementStub.prototype.getBoundingClientRect = function () {
        const parent = this.parentElement, before = parent ? parent.children.slice(0, parent.children.indexOf(this)) : [];
        const top = (parent ? parent.getBoundingClientRect().top - parent.scrollTop + inset(parent) : 0)
            + before.filter(node => node.nodeType !== 3).reduce((sum, node) => sum + height(node), 0);
        return { top, bottom: top + height(this), left: 0, right: 390, width: 390, height: height(this) };
    };
    const mount = (parent, h, box = false) => {
        const node = new ElementStub('div', doc);
        node.modelHeight = h; node.isBox = box;
        node.clientHeight = node.offsetHeight = h;
        Object.defineProperty(node, 'scrollHeight', { get: () => box ? node.children.reduce((sum, child) => sum + height(child), 0) : h, set() {} });
        let top = 0;
        Object.defineProperty(node, 'scrollTop', { get: () => top,
            set: value => { top = Math.max(0, Math.min(value, Math.max(0, node.scrollHeight - node.clientHeight))); } });
        parent.appendChild(node);
        return node;
    };
    feed.clientHeight = feed.offsetHeight = 400;
    feed.clientWidth = feed.offsetWidth = 390;
    feed.getBoundingClientRect = () => ({ top: 0, bottom: 400, height: 400, left: 0, right: 390, width: 390 });
    Object.defineProperty(feed, 'scrollHeight', { get: () => feed.children.reduce((sum, child) => sum + height(child), 0), set() {} });
    let scrolled = 0;
    Object.defineProperty(feed, 'scrollTop', { get: () => Math.min(scrolled, feed.scrollHeight - feed.clientHeight), set: value => { scrolled = Math.max(0, value); } });
    mount(feed, 200);
    const card = mount(feed, 600);
    mount(card, 100);
    const timeline = mount(card, 300, true);
    timeline.dataset.liveTimeline = ''; card.classList.add('chat-live-card'); mount(card, 200); mount(feed, 1600);
    card.dataset.expanded = card.dataset.taskId = '1';
    const records = new Map([['1', { root: card, timelineEl: timeline, items: [] }]]);
    const record = records.get('1');
    const plain = createTimelineAnchors({ messagesDiv: feed, liveCardRecords: records, flowTop: node => reading.flowTop(node) });
    const anchors = { capture: (...args) => plain.captureVisibleTimelineAnchor(...args),
        restore: (anchor, ...args) => plain.restoreVisibleTimelineAnchor(anchor, ...args), serialize: () => plain.serializeTimelineAnchor() };
    const reading = createChatReadingPosition({ feed, visible: () => true, alive: () => true, ready: () => true, anchors,
        changed() {}, afterWrite() {}, activity() {}, updateButton() {} });
    reading.stick = false;
    const renderer = createLiveCardTimelineRenderer({ withStableViewport: fn => fn(),
        // ElementStub preserves nested markup under a figure root.
        buildTimelineItemHtml: item => `<figure class="chat-live-line" data-live-line-key="${item.key}"><div class="chat-live-line-head">${item.key}</div></figure>` });
    const line = key => timeline.children.find(node => node.dataset.liveLineKey === key);
    const render = (keys, before) => {
        record.items = keys.map(key => ({ lineKey: key, key }));
        return renderer.renderLiveCardTimeline(record, before);
    };
    render(['l1', 'l2', 'l3', 'l4', 'l5']);
    reading.bindGestures(() => {});
    return { feed, timeline, reading, render, plain, line,
        append: key => { const item = { lineKey: key, key }; record.items.push(item); return renderer.appendTimelineItem(item, record); },
        retire: key => {
            const scroll = timelineScroll(record);
            line(key).remove();
            // The layout has already clamped the scroll before the renderer's deferred pass can restore it.
            timeline.scrollTop = timeline.scrollTop;
            return render(record.items.map(item => item.key).filter(item => item !== key), { scroll, retiring: true });
        },
        // The reader scrolls the box: its scroll is heard, and read on the frame after.
        scrollBox: by => { timeline.scrollTop += by; feed.listeners.get('scroll')[0]?.({ target: timeline, timeStamp: 1000 }); frames.splice(0).forEach(fn => fn()); } };
}

for (const pending of [false, true]) for (const step of [0, 24]) {
    test(`a disclosure pressed ${pending ? 'before' : 'after'} a wheel scroll is reported keeps its place until another step (${step}px)`, t => {
        const { feed, reading, frame, wheel, line, below, writes } = tallRoom(t);
        const scroll = by => { feed.scrollTop += by; reading.observe(); frame(); };
        wheel(-30);
        feed.scrollTop -= 30;
        if (!pending) { reading.observe(); frame(); frame(); }
        const top = () => below.getBoundingClientRect().top, at = top();
        reading.mutate(() => true, { keep: below, fromPress: true });
        if (pending || step) scroll(step);
        reading.mutate(() => { line.height += 21; below.dy += 21; });
        const expected = at - step + (step ? 21 : 0);
        assert.deepEqual([top(), feed.style.drawn, writes], [expected, step ? 0 : -21, []], 'no write during a possible glide');
        for (let i = 0; i < GLIDE_FRAMES; i++) frame();
        assert.deepEqual([top(), feed.style.drawn, writes], [expected, 0, step ? [] : [21]], 'pay once at rest');
    });
}

test('Record facts takes the reading place from Notes through late detail, until the reader scrolls Notes again', async t => {
    const { feed, timeline, reading, scrollBox } = timelineRoom(t);
    const card = timeline.parentElement, facts = new ElementStub('details'), summary = new ElementStub('summary');
    timeline.before(facts); facts.appendChild(summary);
    facts.modelHeight = summary.modelHeight = 24;
    Object.defineProperty(facts, 'open', {
        get() { return facts.modelHeight > 24; }, set(open) { facts.modelHeight = open ? 153 : 24; },
    });
    createReviewPresentationController({ host: card, onDomWrite: reading.mutate });
    feed.scrollTop = 186; timeline.scrollTop = 136;
    const wheel = deltaY => {
        feed.listeners.get('wheel')[0]({ type: 'wheel', target: timeline, deltaY, timeStamp: 1000 });
        scrollBox(deltaY);
    };
    wheel(64);
    const top = node => node.getBoundingClientRect().top;
    const press = () => card.listeners.get('click')[0]({ cancelable: true, preventDefault() {},
        target: { closest: selector => selector === '[data-review-facts] > summary' ? summary : null } });
    await press();
    assert.deepEqual([top(summary), facts.modelHeight, timeline.scrollTop], [114, 153, 200]);
    reading.mutate(() => true); // A state poll before the delayed answer.
    reading.mutate(() => { card.firstElementChild.modelHeight += 21; facts.modelHeight += 16; });
    assert.equal(top(summary), 114, 'the reason wraps above the button and in the detail below it');
    reading.reflow(); // The composer is measured again before the next detail arrives.
    reading.mutate(() => { card.firstElementChild.modelHeight += 21; facts.modelHeight += 16; });
    assert.equal(top(summary), 114, 'remeasuring the feed keeps the pressed control');
    wheel(-64);
    const at = top(timeline);
    reading.mutate(() => true, { keep: summary }); // A one-write layout constraint is not a press.
    reading.mutate(() => { facts.modelHeight += 16; });
    assert.deepEqual([top(timeline), timeline.scrollTop], [at, 136], 'the newer gesture owns the passage');

    timeline.remove(); // Notes goes away. Reselect the ordinary passage, even though the disclosure survives.
    reading.reflow();
    const first = top(card);
    reading.mutate(() => { card.firstElementChild.modelHeight += 20; });
    assert.equal(top(card), first, 'reflow after leaving Notes cannot revive the old press');
    facts.after(timeline);

    feed.scrollTop = 150; reading.scroll();
    await press();
    const header = card.firstElementChild, before = top(header);
    feed.listeners.get('focusin')[0]({ target: header });
    reading.mutate(() => { header.modelHeight += 20; });
    assert.equal(top(header), before, 'Tab to another control releases the earlier press even without a scroll');

    await press();
    reading.mutate(() => true, { forceFollow: true });
    reading.reflow();
    reading.mutate(() => { feed.children.at(-1).modelHeight += 100; });
    assert.deepEqual([reading.stick, reading.nearBottom(0)], [true, true], '↓ resumes following through later growth');
});

test('older Notes prepended to an open timeline keep the reader\'s line and the outer feed still', t => {
    const room = timelineRoom(t), line = () => room.line('l1');
    room.feed.scrollTop = 250; room.timeline.scrollTop = 40; room.reading.remember(true);
    const read = line().getBoundingClientRect().top;
    room.reading.mutate(() => {
        room.render(['old1', 'l1', 'l2', 'l3', 'l4', 'l5']);
        room.render(['old2', 'old1', 'l1', 'l2', 'l3', 'l4', 'l5']);
    });
    assert.deepEqual([room.timeline.scrollTop, line().getBoundingClientRect().top], [240, read], 'the box takes the prepended lines');
    assert.equal(room.feed.scrollTop, 250, 'the feed takes nothing back that the box already took');
    // Released again: the box gives back what it took, as far as it can, and the feed still has nothing to take back.
    room.reading.mutate(() => room.render(['l1', 'l2', 'l3', 'l4', 'l5']));
    assert.deepEqual([room.timeline.scrollTop, room.feed.scrollTop, line().getBoundingClientRect().top], [40, 250, read]);
});

for (const release of [false, true]) {
    test(`Notes first-child inset: ${release ? 'release' : 'prepend'} keeps the words and the outer feed`, t => {
        const room = timelineRoom(t, { noteInset: 11 });
        const next = ['old', 'l1', 'l2', 'l3', 'l4', 'l5'];
        if (release) room.render(next);
        room.timeline.scrollTop = release ? 111 : 0;
        room.feed.scrollTop = release ? 289 : 300;
        room.reading.remember(true);
        const anchor = room.plain.captureVisibleTimelineAnchor(), line = room.line('l1');
        assert.equal(anchor.node, line);
        assert.equal(anchor.scrollBox, room.timeline);
        assert.equal(line.getBoundingClientRect().top, 0, 'l1 starts on the feed boundary');
        const head = line.firstElementChild, top = head.getBoundingClientRect().top;
        assert.equal(top, release ? 11 : 0, 'the first-child rule positions the words inside the line');
        room.reading.mutate(() => release ? room.retire('old') : room.render(next));
        assert.equal(room.line('l1'), line, 'l1 stays mounted');
        assert.deepEqual([room.timeline.scrollTop, room.feed.scrollTop, head.getBoundingClientRect().top],
            [release ? 0 : 111, release ? 289 : 300, top], 'the box absorbs only its own layout change');
    });
}

test('a box the reader scrolled keeps its scroll through a prepended portion, and the feed does not move', t => {
    const room = timelineRoom(t), line = () => room.line('l3');
    room.feed.scrollTop = 250; room.timeline.scrollTop = 100; room.reading.remember(true);
    room.scrollBox(60);
    const read = line().getBoundingClientRect().top;
    room.reading.mutate(() => room.render(['old1', 'l1', 'l2', 'l3', 'l4', 'l5']));
    assert.equal(room.timeline.scrollTop, 260, "the reader's 160 px stay, above the 100 px the box takes for the portion");
    assert.deepEqual([room.feed.scrollTop, line().getBoundingClientRect().top], [250, read]);
});

for (const [path, newest] of [
    ['append', room => room.append('l6')],
    ['reconciliation', room => room.render(['l1', 'l2', 'l3', 'l4', 'l5', 'l6'])],
    ['reconciliation with older lines', room => room.render(['old1', 'l1', 'l2', 'l3', 'l4', 'l5', 'l6'])],
]) {
    test(`a pinned Notes timeline follows a new line on ${path} without pulling the outer feed`, t => {
        const room = timelineRoom(t);
        room.feed.scrollTop = 350; room.timeline.scrollTop = 200; room.reading.remember(true);
        const anchor = room.plain.captureVisibleTimelineAnchor();
        const y = anchor.node.getBoundingClientRect().top;
        assert.equal(anchor.scrollBox, room.timeline, 'the outer feed really anchors a line in the timeline');
        room.reading.mutate(() => newest(room));
        assert.equal(room.timeline.scrollTop, room.timeline.scrollHeight - room.timeline.clientHeight);
        assert.equal(room.feed.scrollTop, 350);
        assert.equal(anchor.node.getBoundingClientRect().top, y - 100, 'the old line moves inside the timeline');
    });
}

test('pinned Notes retirement counts an early scroll clamp toward keeping the line', t => {
    const room = timelineRoom(t);
    room.feed.scrollTop = 350; room.timeline.scrollTop = 200; room.reading.remember(true);
    const anchor = room.plain.captureVisibleTimelineAnchor();
    const y = anchor.node.getBoundingClientRect().top;
    assert.equal(anchor.scrollBox, room.timeline);
    room.reading.mutate(() => room.retire('l1'));
    assert.deepEqual([room.timeline.scrollTop, room.feed.scrollTop, anchor.node.getBoundingClientRect().top], [100, 350, y]);
});

test('real inner scroll during a write leaves compensation for geometry outside Notes only', t => {
    const room = timelineRoom(t);
    room.feed.scrollTop = 330; room.timeline.scrollTop = 100; room.reading.remember(true);
    const anchor = room.plain.captureVisibleTimelineAnchor();
    const y = anchor.node.getBoundingClientRect().top;
    assert.equal(anchor.scrollBox, room.timeline);
    room.reading.mutate(() => {
        room.feed.firstElementChild.modelHeight += 35;
        room.timeline.scrollTop += 60;
    });
    assert.deepEqual([room.timeline.scrollTop, room.feed.scrollTop, anchor.node.getBoundingClientRect().top], [160, 365, y - 60]);
});
