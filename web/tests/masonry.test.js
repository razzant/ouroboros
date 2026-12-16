import test from 'node:test';
import assert from 'node:assert/strict';

import { applyMasonry, planMasonryLayout } from '../modules/masonry.js';

// Widgets lifecycle phase 3: masonry packs the cards in the caller's KEY order
// and writes the plan back only as custom properties — no generated <style>,
// no DOM moves, one idempotent disposer per container.

function fakeItem(key, { height = 100, span = 1 } = {}) {
    const props = new Map();
    return {
        dataset: { widgetKey: key },
        offsetHeight: height,
        classList: { contains: (name) => span === 2 && name === 'widgets-card-span-2' },
        style: {
            setProperty: (name, value) => props.set(name, value),
            removeProperty: (name) => props.delete(name),
        },
        props,
    };
}

function fakeContainer(items, width = 600) {
    const props = new Map();
    return {
        items,
        clientWidth: width,
        dataset: {},
        querySelectorAll(selector) {
            assert.equal(selector, '.widgets-card');
            return this.items.slice();
        },
        contains(item) { return this.items.includes(item); },
        style: {
            setProperty: (name, value) => props.set(name, value),
            removeProperty: (name) => props.delete(name),
        },
        props,
    };
}

// Browser globals the module reaches for at call time (never at import time).
function installGlobals() {
    const frames = new Map();
    let nextFrame = 1;
    const counters = { resizeObservers: 0, mutationObservers: 0, disconnects: 0, cancelled: 0 };
    class FakeResizeObserver {
        constructor() { counters.resizeObservers += 1; }
        observe() {}
        unobserve() {}
        disconnect() { counters.disconnects += 1; }
    }
    class FakeMutationObserver {
        constructor() { counters.mutationObservers += 1; }
        observe() {}
        disconnect() { counters.disconnects += 1; }
    }
    globalThis.ResizeObserver = FakeResizeObserver;
    globalThis.MutationObserver = FakeMutationObserver;
    globalThis.requestAnimationFrame = (callback) => {
        frames.set(nextFrame, callback);
        return nextFrame++;
    };
    globalThis.cancelAnimationFrame = (id) => {
        if (frames.delete(id)) counters.cancelled += 1;
    };
    // Any reach for the document is the old generated-stylesheet shape.
    globalThis.document = {
        head: { appendChild() { throw new Error('masonry must not append a <style> element'); } },
        createElement() { throw new Error('masonry must not create elements'); },
        getElementById() { throw new Error('masonry must not look up a style element'); },
    };
    const flush = () => {
        const callbacks = Array.from(frames.values());
        frames.clear();
        callbacks.forEach((callback) => callback());
    };
    return { counters, flush, pending: () => frames.size };
}

test('layout follows the key order, not the DOM order, and writes only custom properties', () => {
    const { flush } = installGlobals();
    const a = fakeItem('demo:a');
    const b = fakeItem('demo:b');
    const c = fakeItem('demo:c');
    const container = fakeContainer([a, b, c]);
    const dispose = applyMasonry(container, { order: ['demo:c', 'demo:a', 'demo:b'] });
    assert.equal(typeof dispose, 'function');
    flush();
    // 600px, 280px min column, 14px gap → two 293px columns. Sorted: c, a, b.
    assert.deepEqual(Object.fromEntries(c.props), { '--masonry-w': '293px', '--masonry-x': '0px', '--masonry-y': '0px' });
    assert.deepEqual(Object.fromEntries(a.props), { '--masonry-w': '293px', '--masonry-x': '307px', '--masonry-y': '0px' });
    assert.deepEqual(Object.fromEntries(b.props), { '--masonry-w': '293px', '--masonry-x': '0px', '--masonry-y': '114px' });
    assert.deepEqual(Object.fromEntries(container.props), { '--masonry-h': '214px' });
    // Nothing else was written: no generated id on the container, no attribute.
    assert.deepEqual(container.dataset, {});
    dispose();
});

test('keys the order does not name keep their DOM order after the named ones', () => {
    const { flush } = installGlobals();
    const a = fakeItem('demo:a');
    const b = fakeItem('demo:b');
    const c = fakeItem('demo:c');
    const container = fakeContainer([a, b, c], 320);
    const dispose = applyMasonry(container, { order: ['demo:c'] });
    flush();
    // One column: c first (named), then a, b in DOM order.
    assert.equal(c.props.get('--masonry-y'), '0px');
    assert.equal(a.props.get('--masonry-y'), '114px');
    assert.equal(b.props.get('--masonry-y'), '228px');
    dispose();
});

test('a later call with a new order relayouts in place without rebinding; an empty list clears the height', () => {
    const { counters, flush } = installGlobals();
    const a = fakeItem('demo:a');
    const b = fakeItem('demo:b');
    const container = fakeContainer([a, b], 320);
    const dispose = applyMasonry(container, { order: ['demo:a', 'demo:b'] });
    flush();
    assert.equal(a.props.get('--masonry-y'), '0px');
    assert.equal(b.props.get('--masonry-y'), '114px');
    const bound = { ...counters };
    const again = applyMasonry(container, { order: ['demo:b', 'demo:a'] });
    assert.equal(again, dispose, 'every call returns the one disposer of the container');
    flush();
    assert.equal(b.props.get('--masonry-y'), '0px');
    assert.equal(a.props.get('--masonry-y'), '114px');
    assert.deepEqual({ ...counters }, bound, 'no observer is created twice for one container');
    container.items = [];
    applyMasonry(container);
    flush();
    assert.equal(container.props.has('--masonry-h'), false);
    dispose();
});

test('triggers before a frame coalesce into one layout; the disposer cancels the pending frame', () => {
    const { counters, flush, pending } = installGlobals();
    let layouts = 0;
    const item = fakeItem('demo:a');
    item.style.setProperty = (name) => { if (name === '--masonry-y') layouts += 1; };
    const container = fakeContainer([item], 320);
    const dispose = applyMasonry(container, { order: ['demo:a'] });
    applyMasonry(container);
    applyMasonry(container);
    assert.equal(pending(), 1);
    flush();
    assert.equal(layouts, 1);
    applyMasonry(container);
    assert.equal(pending(), 1);
    dispose();
    assert.equal(pending(), 0);
    assert.equal(counters.cancelled >= 1, true);
    flush();
    assert.equal(layouts, 1, 'a cancelled frame never lays out');
});

test('`now` lays out within the call; a board that follows its scroller, within the report of a new width; by default a frame later', () => {
    const { flush, pending } = installGlobals();
    // ResizeObservers that keep their callback and targets, so the case can report a box.
    const observers = [];
    globalThis.ResizeObserver = class {
        constructor(callback) { this.callback = callback; this.targets = []; observers.push(this); }
        observe(target, options) { this.targets.push([target, options]); }
        unobserve() {}
        disconnect() { this.targets = []; }
    };
    let layouts = 0;
    const item = fakeItem('demo:a');
    item.style.setProperty = (name) => { if (name === '--masonry-y') layouts += 1; };
    const container = fakeContainer([item], 320);
    // A board that follows nothing: a layout a frame later; shown again, at once, the pending frame cancelled.
    const plain = applyMasonry(container, { order: ['demo:a'] });
    assert.equal(observers.length, 2);
    assert.equal([layouts, pending()].join('/'), '0/1');
    applyMasonry(container, { now: true });
    assert.equal([layouts, pending()].join('/'), '1/0');
    plain();
    // A board that follows its scroller watches that box's border box.
    const scroller = {};
    const follows = applyMasonry(container, { order: ['demo:a'], followWidthOf: scroller });
    const watcher = observers.find((observer) => observer.targets.some(([target]) => target === scroller));
    assert.deepEqual(watcher.targets, [[scroller, { box: 'border-box' }]]);
    flush();
    assert.equal(layouts, 2);
    // A report that brings no new width (the scroller's height, a scroll bar) lays nothing out.
    watcher.callback();
    assert.equal([layouts, pending()].join('/'), '2/0');
    // A new width is laid out within the report, which comes before that frame paints; a frame already asked for is
    // cancelled.
    container.clientWidth = 640;
    applyMasonry(container);
    assert.equal(pending(), 1);
    watcher.callback();
    assert.equal([layouts, pending()].join('/'), '3/0');
    // Out of sight, a new width is neither measured nor laid out.
    container.checkVisibility = () => false;
    container.clientWidth = 700;
    watcher.callback();
    assert.equal([layouts, pending()].join('/'), '3/0');
    follows();
    assert.deepEqual(watcher.targets, [], 'the disposer disconnects it');
});

test('a board out of sight is neither measured nor laid out; shown again, it is', () => {
    const { flush } = installGlobals();
    let layouts = 0;
    const item = fakeItem('demo:a');
    item.style.setProperty = (name) => { if (name === '--masonry-y') layouts += 1; };
    const container = fakeContainer([item], 320);
    // Its hidden page may keep the box it had (style.css): a width read there would lay out what that page skips.
    let visible = false;
    container.checkVisibility = () => visible;
    Object.defineProperty(container, 'clientWidth', {
        get() { if (!visible) throw new Error('measured out of sight'); return 320; },
    });
    const dispose = applyMasonry(container, { order: ['demo:a'] });
    flush();
    applyMasonry(container, { now: true });
    assert.equal(layouts, 0);
    visible = true;
    applyMasonry(container, { now: true });
    assert.equal(layouts, 1);
    dispose();
});

test('the disposer disconnects both ResizeObservers and the MutationObserver, once, and forgets the container', () => {
    const { counters } = installGlobals();
    const container = fakeContainer([fakeItem('demo:a')], 320);
    const dispose = applyMasonry(container, { order: ['demo:a'] });
    assert.equal(counters.resizeObservers, 2);
    assert.equal(counters.mutationObservers, 1);
    dispose();
    assert.equal(counters.disconnects, 3);
    dispose();
    assert.equal(counters.disconnects, 3, 'idempotent');
    // Forgotten: the next call binds afresh (new observers, a new disposer).
    const next = applyMasonry(container, { order: ['demo:a'] });
    assert.notEqual(next, dispose);
    assert.equal(counters.resizeObservers, 4);
    assert.equal(counters.mutationObservers, 2);
    next();
    assert.equal(counters.disconnects, 6);
});

test('applyMasonry without a container is a no-op that still returns a disposer', () => {
    installGlobals();
    const dispose = applyMasonry(null);
    assert.equal(typeof dispose, 'function');
    dispose();
});

test('planMasonryLayout is unchanged: columns from width, wide cards span two tracks', () => {
    const plan = planMasonryLayout(600, [{ span: 1, height: 100 }, { span: 2, height: 50 }, { span: 1, height: 100 }]);
    assert.equal(plan.columnCount, 2);
    assert.equal(plan.columnWidth, 293);
    assert.deepEqual(plan.placements.map((placement) => [placement.span, placement.left, placement.top]), [
        [1, 0, 0], [2, 0, 114], [1, 0, 178],
    ]);
});
