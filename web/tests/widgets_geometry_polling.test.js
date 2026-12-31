import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
    WIDGET_BOARD_FRAME_BORDER_RESERVE,
    WIDGET_FRAME_BORDER_RESERVE,
    WIDGET_FRAME_DEFAULT_HEIGHT,
    WIDGET_FRAME_MAX_HEIGHT,
    frameCatch,
    frameFitAfter,
    frameRequest,
    mountTabInto,
} from '../modules/widgets.js';
import {
    moduleResizeScript,
} from '../modules/widget_frame.js';
import { boardFrameGeometry, mountModuleWidget } from '../modules/widget_module.js';
import { draggedWidgetHeight, WIDGET_HEIGHT_KEY_STEP } from '../modules/widget_size.js';
import { installCardDom } from './helpers/card_dom.js';
import { overlayPage } from './helpers/overlay_page.js';
import { joinFrame } from './helpers/fake_channel.js';
import {
    classifyWidgetJobStatus,
    isRetryableWidgetError,
    readWidgetJobStatus,
    withWidgetRequestTimeout,
} from '../modules/widget_job.js';

function resizeHarness({
    floor = WIDGET_FRAME_DEFAULT_HEIGHT,
    maxHeight = 1000,
    borderReserve = WIDGET_FRAME_BORDER_RESERVE,
    initialHeight = 600,
    paddingBottom = 12,
    borderBottom = 4,
    bodyTop = 0,
    marginBottom = 0,
    childMargins = 0,
    wholeDocument = false,
    // The stop a card keeps and the height the host gives its frame (widget_module.js bakes both from the card's memory
    // and geometry, the stop with the height and window it was said at, as frameRequest gives them); unset, the frame's
    // first window. `script`: the reporter as a host baked it into a frame's document.
    heldExcess = 0,
    hostFrame = null,
    script = null,
    // A body whose own height or min-height (100vh, 100%) makes it this tall; content taller than it still stretches it.
    imposedBodyHeight = 0,
    // The same, as 100vh: as tall as the frame's viewport, whatever that is.
    imposedFollowsViewport = false,
    // Margins the content's children keep inside the body only while its overflow is hidden (they collapse through it).
    marginsCollapseWhenReleased = false,
    // A root that follows the frame's viewport (height: 100%, 100vh): its height is the window's; `rootOf(innerHeight)`
    // any other relation (half of it, an offset).
    followsViewport = false,
    rootOf = followsViewport ? (height) => height : null,
    innerHeight = 768,
    // The window's width (unset: a case where it never changes).
    innerWidth = undefined,
    // Declarations an author set on the body's own style attribute before the reporter ran.
    bodyInline = {},
    // The host's mark after the module's entry (widget_module.js), given at once unless a case withholds it.
    entryRan = true,
    // Boxes the root holds, placed absolutely against the body (the root is not positioned): { top, height, children }
    // in document pixels, `top` a number or a function of the frame's height (a bar at its bottom); a child is placed
    // against its parent box and lies in that box's overflow.
    placed = [],
    // The document's running animations (document.getAnimations()); none unless a case has some.
    animations = () => [],
    // Whether the frame has a box from the start (false: its page hides it, as Chromium leaves a kept frame).
    boxed = true,
} = {}) {
    const state = { height: initialHeight };
    const messages = [];
    const sequence = [];
    const disposeCallbacks = [];
    const viewportCallbacks = [];
    const listeners = new Map();
    const documentListeners = new Map();
    const styleWrites = { set: 0, remove: 0 };
    let observerCallback = null;
    let observerDisconnects = 0;
    let mutationCallback = null;
    let mutationRecords = [];
    let frameId = 0;
    const frames = new Map();
    // Every box and computed style the reporter reads (not the presence check of the root's box below).
    let geometryReads = 0;
    // Whether the page shows the frame: one it hides (Widgets left, the frame kept running) has no box.
    let rendered = boxed;
    const flushFrame = () => {
        const pending = [...frames.values()];
        frames.clear();
        pending.forEach((callback) => callback());
    };
    // The reporter's timers (window.setTimeout), run only when a case says so: all at once, as a frame out of view sees
    // them (`flushTimers`), or each when it is due as the document's clock goes on (`pass`).
    let clock = 1000;
    let timerId = 0;
    const timers = new Map();
    const timerDelays = [];
    const flushTimers = () => {
        const pending = [...timers.values()];
        timers.clear();
        pending.forEach(({ callback }) => callback());
    };
    const pass = (ms) => {
        const until = clock + ms;
        for (;;) {
            const [id, timer] = [...timers].sort(([, one], [, other]) => one.due - other.due)[0] || [];
            if (!timer || timer.due > until) break;
            clock = timer.due;
            timers.delete(id);
            timer.callback();
        }
        clock = until;
    };
    // The reporter owns overflow-y and writes nothing else: any other declaration it set would fail here.
    const queueStyleChange = (target) => {
        if (mutationCallback) mutationRecords.push({ type: 'attributes', attributeName: 'style', target });
    };
    const createStyle = (label, initial = {}) => {
        const declarations = new Map();
        if (initial.value) declarations.set('overflow-y', initial);
        return {
            declarations,
            present: Boolean(initial.value),
            getPropertyValue(name) { return declarations.get(name)?.value || ''; },
            getPropertyPriority(name) { return declarations.get(name)?.priority || ''; },
            setProperty(name, value, priority = '') {
                assert.equal(name, 'overflow-y', `${label}: the reporter wrote ${name}`);
                this.present = true;
                declarations.set(name, { value, priority });
                styleWrites.set += 1;
                sequence.push(`${label}:set:${value}:${priority}`);
                queueStyleChange(label === 'html' ? documentElement : body);
            },
            removeProperty(name) {
                assert.equal(name, 'overflow-y', `${label}: the reporter removed ${name}`);
                declarations.delete(name);
                styleWrites.remove += 1;
                sequence.push(`${label}:remove`);
                queueStyleChange(label === 'html' ? documentElement : body);
            },
        };
    };
    const documentElement = { style: createStyle('html'), getClientRects: () => (rendered ? [{}] : []) };
    const follow = { rootOf };
    const contentHeight = () => (follow.rootOf ? follow.rootOf(window.innerHeight) : state.height);
    // An element of this stand-in: its box, its scrollable overflow (its children's boxes), the siblings the reporter
    // reads backwards, and its computed style.
    const element = (box, style, children = []) => {
        const node = {
            nodeType: 1, clientTop: 0, children, style: null, computed: { display: 'block', overflowY: 'visible',
                marginBottom: '0px', ...style },
            get lastElementChild() { return children.at(-1) || null; },
            previousElementSibling: null,
            getBoundingClientRect: () => {
                geometryReads += 1;
                const { top, height } = box();
                return { top, height, bottom: top + height };
            },
            get scrollHeight() {
                const { top, height } = box();
                return Math.max(height, ...children.map((child) => child.getBoundingClientRect().top + child.scrollHeight - top));
            },
        };
        children.forEach((child, index) => { child.previousElementSibling = children[index - 1] || null; });
        return node;
    };
    const placedBox = ({ top, height, children = [] }, parentTop = 0) => {
        const at = () => parentTop + (typeof top === 'function' ? top(window.innerHeight) : top);
        return element(() => ({ top: at(), height }), { position: 'absolute' }, children.map((child) => placedBox(child, 0)));
    };
    const root = element(() => ({ top: bodyTop, height: contentHeight() }), { position: 'static' },
        placed.map((box) => placedBox(box)));
    // The root's own scroll height is its content; what is placed against the body lies outside it.
    Object.defineProperty(root, 'scrollHeight', { get: () => contentHeight() });
    Object.defineProperty(root, 'clientHeight', { get: () => contentHeight() });
    const hidden = () => documentElement.style.getPropertyValue('overflow-y') === 'hidden';
    const imposed = () => (imposedFollowsViewport ? window.innerHeight : imposedBodyHeight);
    const heldHeight = () => contentHeight() + (marginsCollapseWhenReleased && !hidden() ? 0 : childMargins);
    const sized = imposedFollowsViewport || imposedBodyHeight > 0 || 'height' in bodyInline || 'min-height' in bodyInline;
    const body = {
        style: Object.assign(createStyle('body'), {}),
        scrollHeight: 0,
        clientHeight: 0,
        children: [root],
        childNodes: [root],
        // The body's box holds the content, its bottom spacing and the margins the content's children keep inside it;
        // its own height or min-height (`imposed`) can make it taller.
        getBoundingClientRect: () => {
            geometryReads += 1;
            const height = Math.max(imposed(), heldHeight() + paddingBottom + borderBottom);
            return { top: bodyTop, bottom: bodyTop + height, height };
        },
        // Typed computed values, as both engines give them: auto and a zero min-height unless the body is sized.
        computedStyleMap: () => new Map([
            ['height', { value: sized && !imposedFollowsViewport ? imposed() || 1 : 'auto' }],
            ['min-height', { value: sized ? imposed() || 1 : 0 }],
        ]),
    };
    // The style attribute as an engine serializes it; the author's own script may set it (`authorAttribute`), the
    // reporter never does.
    const serialize = () => [...body.style.declarations]
        .map(([name, { value, priority }]) => `${name}: ${value}${priority ? ' !important' : ''};`).join(' ');
    const setAuthorAttribute = (text) => {
        body.style.present = text !== null;
        body.style.declarations.clear();
        for (const part of String(text ?? '').split(';').map((item) => item.trim()).filter(Boolean)) {
            const [key, ...rest] = part.split(':');
            const raw = rest.join(':').trim();
            const important = raw.endsWith('!important');
            body.style.declarations.set(key.trim(), { value: important ? raw.slice(0, -10).trim() : raw, priority: important ? 'important' : '' });
        }
    };
    body.getAttribute = (name) => (name === 'style' && body.style.present ? serialize() : null);
    if (Object.keys(bodyInline).length) {
        setAuthorAttribute(Object.entries(bodyInline).map(([name, raw]) => `${name}: ${raw}`).join('; '));
    }
    const document = {
        body,
        documentElement,
        // The browser tab's visibility (document.hidden), the same in every frame of the page.
        hidden: false,
        getElementById: (id) => (id === 'root' ? root : null),
        getAnimations: () => animations(),
        addEventListener(type, listener) { documentListeners.set(type, listener); },
        removeEventListener(type, listener) {
            if (documentListeners.get(type) === listener) documentListeners.delete(type);
        },
    };
    const overflowState = () => Object.fromEntries(
        [['html', documentElement], ['body', body]].map(([label, element]) => [label, {
            value: element.style.getPropertyValue('overflow-y'),
            priority: element.style.getPropertyPriority('overflow-y'),
        }]),
    );
    const window = {
        innerHeight,
        innerWidth,
        requestAnimationFrame(callback) { frames.set(++frameId, callback); return frameId; },
        cancelAnimationFrame(id) { frames.delete(id); },
        performance: { now: () => clock },
        setTimeout(callback, delay) {
            timers.set(++timerId, { callback, due: clock + delay });
            timerDelays.push(delay);
            return timerId;
        },
        clearTimeout(id) { timers.delete(id); },
        // The bridge's channel, which the resize reporter posts through.
        __ouroWidgetReport(message) {
            messages.push(message);
            sequence.push('message');
        },
        addEventListener(type, listener) { listeners.set(type, listener); },
        removeEventListener(type, listener) {
            if (listeners.get(type) === listener) listeners.delete(type);
        },
        __ouroWidgetOnDispose(callback) { disposeCallbacks.push(callback); },
        // The bridge hands the reporter a Widgets card's floor and ceiling (ouro-widget-viewport).
        __ouroWidgetOnViewport(callback) { viewportCallbacks.push(callback); },
    };
    class FakeResizeObserver {
        constructor(callback) { observerCallback = callback; }
        observe(target) { assert.equal(target, root); }
        disconnect() { observerDisconnects += 1; }
    }
    // The document's own changes, noticed when a case makes them (`mutate`).
    class FakeMutationObserver {
        constructor(callback) { mutationCallback = callback; }
        observe() {}
        disconnect() { mutationCallback = null; mutationRecords = []; }
        takeRecords() { const records = mutationRecords; mutationRecords = []; return records; }
    }
    let resizedTo = innerHeight;
    let observedHeight = contentHeight();
    const getComputedStyle = (target) => {
        geometryReads += 1;
        if (target !== body) return target.computed;
        return {
            display: 'block',
            position: 'static',
            overflowY: hidden() ? 'hidden' : 'visible',
            // The used content height, as an engine resolves it: an imposed height, else what the body holds.
            height: `${Math.max(imposed() - paddingBottom - borderBottom, heldHeight())}px`,
            paddingBottom: `${paddingBottom}px`,
            borderBottomWidth: `${borderBottom}px`,
            marginBottom: `${marginBottom}px`,
        };
    };
    Function(
        'document',
        'window',
        'ResizeObserver',
        'getComputedStyle',
        'MutationObserver',
        script ?? moduleResizeScript(floor, maxHeight, borderReserve, { wholeDocument, frame: hostFrame ?? innerHeight,
            asked: heldExcess > 0
                ? frameRequest({ natural: hostFrame ?? innerHeight, held: heldExcess, at: hostFrame ?? innerHeight }) : null }),
    )(document, window, FakeResizeObserver, getComputedStyle, FakeMutationObserver);
    if (entryRan) window.__ouroWidgetEntryRan?.();
    return {
        messages,
        sequence,
        overflowState,
        styleWrites,
        bodyStyle: () => Object.fromEntries(body.style.declarations),
        bodyAttribute: () => body.getAttribute('style'),
        // The author's own script changes the body's style attribute.
        authorAttribute(text) { setAuthorAttribute(text); queueStyleChange(body); },
        listeners,
        documentListeners,
        observerDisconnects: () => observerDisconnects,
        pendingFrames: () => frames.size,
        flushFrame,
        pendingTimers: () => timers.size,
        timerDelays,
        flushTimers,
        pass,
        geometryReads: () => geometryReads,
        notify(height) { state.height = height; observerCallback(); },
        // In the order a browser keeps: the document changes itself (a mutation, or the event of an image that got its
        // size), which is noticed at once; the page gives the frame a height, which the document reads from then on;
        // then a rendering update, a frame of 16 ms: the resize its frame got (`onResize`: what the document's own
        // listener does), the animation frames, the root's new size.
        mutate(height = state.height, event = [{ type: 'childList' }]) {
            state.height = height;
            if (Array.isArray(event)) mutationCallback?.(event);
            else documentListeners.get(event.type)?.(event);
        },
        give(height) { window.innerHeight = height; },
        update(onResize = () => {}) {
            pass(16);
            if (window.innerHeight !== resizedTo) {
                resizedTo = window.innerHeight;
                listeners.get('resize')?.();
                onResize();
            }
            flushFrame();
            if (contentHeight() !== observedHeight) {
                observedHeight = contentHeight();
                observerCallback();
            }
        },
        resize(height) {
            state.height = height;
            observerCallback();
            flushFrame();
        },
        // The root's relation to the frame changes at a standing frame (a resize of real content under a follower).
        setRootOf(next) { follow.rootOf = next; observerCallback(); flushFrame(); },
        dispose() { disposeCallbacks.forEach((callback) => callback()); },
        entryRan() { window.__ouroWidgetEntryRan?.(); },
        viewport(next) { viewportCallbacks.forEach((callback) => callback(next)); },
        // Widgets is left with the frame kept running: the page hides it, so it has no box and runs no animation frame.
        // Its window keeps its size (as Chromium and WebKit keep it), or has none (`zeroWindow`, which reportOnce
        // also allows for).
        hide({ zeroWindow = false } = {}) {
            rendered = false;
            if (zeroWindow) {
                window.innerHeight = 0;
                listeners.get('resize')?.();
            }
        },
        // Widgets is shown again: the frame has its box and its window back. A case runs its animation frame (in view)
        // or only its timers (below the fold).
        show(height) {
            rendered = true;
            if (height !== window.innerHeight) {
                window.innerHeight = height;
                listeners.get('resize')?.();
            }
        },
        // The browser tab is hidden or shown again (visibilitychange).
        pageHidden(hidden) {
            document.hidden = hidden;
            documentListeners.get('visibilitychange')?.();
        },
        // The parent applies a frame height: the window follows it (and fires resize), and a root that follows it
        // resizes. Then an animation frame runs, or below the fold only timers (`timers`). `width`: the frame's width
        // changes with it (a zoom change, the board's columns).
        frame(height, { timers = false, width = window.innerWidth } = {}) {
            if (height === window.innerHeight && width === window.innerWidth) return;
            window.innerHeight = height;
            window.innerWidth = width;
            listeners.get('resize')?.();
            if (follow.rootOf) observerCallback();
            if (timers) flushTimers();
            else flushFrame();
        },
    };
}

test('resize observer defers layout writes, coalesces updates, and cancels on dispose', () => {
    const harness = resizeHarness();
    harness.notify(1200);
    harness.notify(1300);
    assert.equal(harness.pendingFrames(), 1);
    assert.deepEqual(harness.styleWrites, { set: 2, remove: 0 });
    assert.deepEqual(harness.messages.map((item) => item.height), [616]);
    harness.flushFrame();
    assert.deepEqual(harness.messages.map((item) => item.height), [616, 1316]);
    assert.deepEqual(harness.styleWrites, { set: 2, remove: 2 });
    harness.notify(500);
    assert.equal(harness.pendingFrames(), 1);
    harness.dispose();
    assert.equal(harness.pendingFrames(), 0);
    harness.flushFrame();
    harness.notify(400);
    assert.equal(harness.pendingFrames(), 0);
    assert.deepEqual(harness.messages.map((item) => item.height), [616, 1316]);
    assert.deepEqual(harness.styleWrites, { set: 2, remove: 2 });
});

test('a board frame out of view (no animation frame) reports after a short timer, once; a frame in a message keeps the frame alone', () => {
    // A board card below the fold: the browser runs no animation frame in it, only timers. A root that grows
    // (ResizeObserver), and a board document whose placed box moves with no change to the root's size (a layout cue).
    let boxTop = 40;
    for (const [label, harness, change] of [
        ['root resize', resizeHarness({ wholeDocument: true, maxHeight: 8192 }), (harness) => harness.notify(1200)],
        ['document change', resizeHarness({ wholeDocument: true, maxHeight: 8192, placed: [{ top: () => boxTop, height: 20 }] }),
            (harness) => { boxTop = 1400; harness.documentListeners.get('transitionend')(); }],
    ]) {
        harness.flushFrame();
        const before = harness.messages.length;
        change(harness);
        assert.equal(harness.pendingTimers(), 1, label);
        assert.ok(harness.timerDelays.every((delay) => delay > 16 && delay <= 200), label);
        harness.flushTimers();
        assert.equal(harness.messages.length, before + 1, label);
        assert.ok(harness.messages.at(-1).height > 1200, label);
        assert.equal(harness.pendingFrames(), 0, `${label}: the timer cancels the frame it raced`);
        harness.flushFrame();
        assert.equal(harness.messages.length, before + 1, label);
    }
    // In view the frame comes first and reports alone; its timer is cleared. Dispose before either fires cancels both.
    const visible = resizeHarness({ wholeDocument: true, maxHeight: 8192 });
    const shown = visible.messages.length;
    visible.notify(1200);
    visible.flushFrame();
    assert.equal(visible.pendingTimers(), 0);
    visible.flushTimers();
    assert.equal(visible.messages.length, shown + 1);
    visible.notify(1300);
    assert.equal(visible.pendingTimers(), 1);
    visible.dispose();
    assert.equal(visible.pendingFrames(), 0);
    assert.equal(visible.pendingTimers(), 0);
    assert.equal(visible.messages.length, shown + 1);
    // A frame in a message is measured in its animation frame only, as before.
    const message = resizeHarness();
    message.notify(1200);
    assert.equal(message.pendingTimers(), 0);
    message.flushFrame();
    assert.deepEqual(message.messages.map((item) => item.height), [616, 1216]);
});

test('a board frame its page hides reads nothing, and shown again below the fold is measured, then and later', () => {
    for (const zeroWindow of [false, true]) {
        const label = zeroWindow ? 'no window' : 'no box';
        let boxTop = 40;
        const harness = resizeHarness({ wholeDocument: true, maxHeight: 8192, placed: [{ top: () => boxTop, height: 20 }] });
        harness.flushFrame();
        const shown = harness.messages.length;
        // Changes queued in view, then Widgets is left (the frame kept running) before either callback runs; then more
        // changes while it is hidden. Its timers fire there: they read nothing, post nothing and arm nothing again.
        harness.notify(900);
        harness.documentListeners.get('transitionend')();
        harness.hide({ zeroWindow });
        const reads = harness.geometryReads();
        harness.flushTimers();
        boxTop = 1400;
        harness.notify(1000);
        harness.documentListeners.get('pointerover')();
        harness.flushTimers();
        assert.equal(harness.geometryReads(), reads, `${label}: nothing is measured while hidden`);
        assert.equal(harness.messages.length, shown, label);
        assert.equal(harness.pendingTimers(), 0, `${label}: nothing is armed again`);
        // Widgets is shown again with the card below the fold: no animation frame runs there, and the board sends the
        // same bounds again. The document is measured as it is now, once.
        harness.show(768);
        harness.viewport({ floor: WIDGET_FRAME_DEFAULT_HEIGHT, ceiling: 8192 });
        harness.flushTimers();
        assert.equal(harness.messages.length, shown + 1, label);
        assert.ok(harness.messages.at(-1).height >= 1420, `${label}: ${JSON.stringify(harness.messages)}`);
        harness.flushTimers();
        assert.equal(harness.messages.length, shown + 1, `${label}: one report`);
        // A later change there is measured too (still below the fold, timers only): nothing is left waiting on an
        // animation frame that cannot come.
        boxTop = 1600;
        harness.documentListeners.get('transitionend')();
        harness.flushTimers();
        assert.equal(harness.messages.length, shown + 2, label);
        assert.ok(harness.messages.at(-1).height >= 1620, `${label}: ${JSON.stringify(harness.messages)}`);
    }
});

test('widget frame contract keeps the bounded host geometry', () => {
    assert.equal(WIDGET_FRAME_DEFAULT_HEIGHT, 320);
    assert.equal(WIDGET_FRAME_MAX_HEIGHT, 8192);
    assert.equal(WIDGET_FRAME_BORDER_RESERVE, 2);
    // A board frame has no border (style.css), so nothing is added to what its content reports.
    assert.equal(WIDGET_BOARD_FRAME_BORDER_RESERVE, 0);
});

test('module auto-height owns only vertical overflow across cap transitions', () => {
    const harness = resizeHarness();
    assert.deepEqual(harness.overflowState(), {
        html: { value: 'hidden', priority: 'important' },
        body: { value: 'hidden', priority: 'important' },
    });
    assert.deepEqual(harness.styleWrites, { set: 2, remove: 0 });
    assert.deepEqual(harness.messages.map((item) => item.height), [616]);
    assert.deepEqual(harness.sequence.slice(0, 3), [
        'html:set:hidden:important', 'body:set:hidden:important', 'message',
    ]);

    harness.resize(600);
    assert.deepEqual(harness.styleWrites, { set: 2, remove: 0 });
    assert.equal(harness.messages.length, 1);

    harness.resize(1200);
    assert.deepEqual(harness.overflowState(), {
        html: { value: '', priority: '' }, body: { value: '', priority: '' },
    });
    assert.deepEqual(harness.styleWrites, { set: 2, remove: 2 });
    assert.deepEqual(harness.messages.map((item) => item.height), [616, 1216]);

    harness.resize(1200);
    assert.deepEqual(harness.styleWrites, { set: 2, remove: 2 });
    assert.equal(harness.messages.length, 2);

    harness.resize(500);
    assert.deepEqual(harness.overflowState(), {
        html: { value: 'hidden', priority: 'important' },
        body: { value: 'hidden', priority: 'important' },
    });
    assert.deepEqual(harness.styleWrites, { set: 4, remove: 2 });
    assert.deepEqual(harness.messages.map((item) => item.height), [616, 1216, 516]);
});

test('module overflow ownership covers floor equality, fixed-height no-op, and cleanup', () => {
    const floorCap = resizeHarness({ maxHeight: WIDGET_FRAME_DEFAULT_HEIGHT, initialHeight: 100 });
    assert.deepEqual(floorCap.overflowState(), {
        html: { value: '', priority: '' }, body: { value: '', priority: '' },
    });
    assert.deepEqual(floorCap.styleWrites, { set: 2, remove: 2 });

    const harness = resizeHarness();
    harness.dispose();
    assert.deepEqual(harness.overflowState(), {
        html: { value: '', priority: '' }, body: { value: '', priority: '' },
    });
    assert.deepEqual(harness.styleWrites, { set: 2, remove: 2 });
    assert.equal(harness.observerDisconnects(), 1);
    assert.equal(harness.listeners.has('load'), false);

    // Page host plus the framed mounts split out of it: the resize bridge wiring
    // lives in widget_module.js; the negative pin must hold across both files. What
    // the host bakes is read in the baked document's behaviour, below.
    const framedSource = ['widgets.js', 'widget_module.js']
        .map((name) => readFileSync(new URL(`../modules/${name}`, import.meta.url), 'utf8'))
        .join('\n');
    assert.doesNotMatch(framedSource, /scrolling="no"|syncModuleFrameScrolling/);
});

test('widget job retry classification distinguishes transport from terminal errors', () => {
    assert.equal(isRetryableWidgetError({ status: 408 }), true);
    assert.equal(isRetryableWidgetError({ status: 429 }), true);
    assert.equal(isRetryableWidgetError({ status: 503 }), true);
    assert.equal(isRetryableWidgetError({ name: 'TypeError' }), true);
    assert.equal(isRetryableWidgetError({ status: 400 }), false);
    assert.equal(isRetryableWidgetError({ status: 404 }), false);
    assert.equal(isRetryableWidgetError({ status: 200, retryable: false }), false);
    assert.equal(isRetryableWidgetError({ name: 'AbortError', retryable: true }), false);
});

test('widget jobs bound unknown status and reject a missing status', () => {
    assert.equal(classifyWidgetJobStatus('queued'), 'pending');
    assert.equal(classifyWidgetJobStatus('running'), 'pending');
    assert.equal(classifyWidgetJobStatus('done'), 'success');
    assert.equal(classifyWidgetJobStatus('failed'), 'failure');
    assert.equal(classifyWidgetJobStatus(''), 'invalid');
    assert.equal(classifyWidgetJobStatus(123), 'invalid');
    assert.equal(classifyWidgetJobStatus({}), 'invalid');
    assert.equal(classifyWidgetJobStatus([]), 'invalid');
    assert.equal(classifyWidgetJobStatus('mystery'), 'pending');
});

test('widget job status selection preserves explicit falsy status values', () => {
    assert.equal(readWidgetJobStatus({ status: 0, state: 'running' }), 0);
    assert.equal(readWidgetJobStatus({ status: false, state: 'running' }), false);
    assert.equal(readWidgetJobStatus({ status: '', state: 'running' }), '');
    assert.equal(readWidgetJobStatus({ state: 'running' }), 'running');
});

test('widget request timeout aborts the request and remains retryable', async () => {
    const controller = new AbortController();
    await assert.rejects(
        withWidgetRequestTimeout(
            (signal) => new Promise((_, reject) => {
                signal.addEventListener('abort', () => {
                    const error = new Error('aborted');
                    error.name = 'AbortError';
                    reject(error);
                }, { once: true });
            }),
            controller,
            5,
        ),
        (error) => error.code === 'WIDGET_REQUEST_TIMEOUT' && error.retryable === true,
    );
    assert.equal(controller.signal.aborted, true);
});

test('widget request timeout stays terminal when the task swallows abort', async () => {
    const controller = new AbortController();
    await assert.rejects(
        withWidgetRequestTimeout(
            () => new Promise((resolve) => setTimeout(() => resolve('late result'), 20)),
            controller,
            5,
        ),
        (error) => error.code === 'WIDGET_REQUEST_TIMEOUT' && error.retryable === true,
    );
    assert.equal(controller.signal.aborted, true);
});

test('a board ceiling decides overflow again for the same content height, and reports nothing new', () => {
    // 600 px of content (616 with the body's bottom spacing) under the author's 1000: hidden, the frame grows.
    const harness = resizeHarness({ floor: 0, maxHeight: 1000 });
    assert.equal(harness.overflowState().html.value, 'hidden');
    assert.deepEqual(harness.messages.map((item) => item.height), [616]);
    // The owner's 400 px: the frame stops there and its document scrolls, though no content changed.
    harness.viewport({ floor: 0, ceiling: 400 });
    assert.deepEqual(harness.overflowState(), { html: { value: '', priority: '' }, body: { value: '', priority: '' } });
    assert.deepEqual(harness.messages.map((item) => item.height), [616], 'an unchanged height is not reported again');
    // Show all: the author's ceiling again; the document hides its scrollbar while the frame grows to fit.
    harness.viewport({ floor: 0, ceiling: 8192 });
    assert.equal(harness.overflowState().body.value, 'hidden');
    assert.equal(harness.messages.length, 1);
    // Content that grows past the owner's ceiling is still reported (Show all counts it), and scrolls.
    harness.viewport({ floor: 0, ceiling: 400 });
    harness.resize(900);
    assert.deepEqual(harness.messages.map((item) => item.height), [616, 916]);
    assert.equal(harness.overflowState().html.value, '');
    // Paired: shrinking under the ceiling hides the scrollbar again.
    harness.resize(200);
    assert.equal(harness.overflowState().html.value, 'hidden');
    assert.deepEqual(harness.messages.map((item) => item.height), [616, 916, 216]);
});

test('a remount at a remembered owner height scrolls from its first report, with no message from the parent', () => {
    // Baked ceiling 400 (the owner's height) under 600 px of content: released at once, without any resize event.
    const harness = resizeHarness({ floor: 0, maxHeight: 400 });
    assert.deepEqual(harness.overflowState(), { html: { value: '', priority: '' }, body: { value: '', priority: '' } });
    assert.deepEqual(harness.styleWrites, { set: 2, remove: 2 });
    assert.deepEqual(harness.messages.map((item) => item.height), [616]);
    // Its negative control: the same content under the author's ceiling keeps the scrollbar hidden.
    assert.equal(resizeHarness({ floor: 0, maxHeight: 8192 }).overflowState().html.value, 'hidden');
});

test('a board frame counts the margins its content sits between; a frame in a message keeps its measure', () => {
    // 18 px of text whose paragraph keeps 16 px margins inside a body with the default 8 px margins: 66 px of document.
    const page = { floor: 0, initialHeight: 18, paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8, childMargins: 32 };
    assert.deepEqual(resizeHarness({ ...page, wholeDocument: true }).messages.map((item) => item.height), [66]);
    // The frame in a message (no floor removed there) keeps reporting the body box it always reported.
    assert.deepEqual(resizeHarness(page).messages.map((item) => item.height), [18]);
});

// The parent's side of a board frame, round after round: each report becomes the frame's height (plus `reserve`),
// under `ceiling` (the owner's height, or the author's ceiling while shown all). An echo is looked at twice, one
// animation frame apart.
function settleBoard(harness, reserve, rounds = 6, ceiling = Infinity) {
    for (let round = 0; round < rounds; round += 1) {
        harness.frame(Math.min(ceiling, harness.messages.at(-1).height + reserve));
        harness.flushFrame();
    }
    return harness.messages.map((item) => item.height);
}

test('content that follows its board frame with nothing outside it rests at the frame it has', () => {
    const page = { floor: 0, maxHeight: 8192, wholeDocument: true, followsViewport: true, innerHeight: 320,
        paddingBottom: 0, borderBottom: 0, borderReserve: WIDGET_BOARD_FRAME_BORDER_RESERVE };
    // #root { height: 100% } or min-height: 100vh at the 320 px loading height: its report is the frame it has.
    assert.deepEqual(settleBoard(resizeHarness(page), WIDGET_BOARD_FRAME_BORDER_RESERVE), [320]);
    // Negative control: the message frame's 2 px on the border-less board frame climbs 2 px every report.
    assert.deepEqual(settleBoard(resizeHarness({ ...page, borderReserve: 2 }), 2), [320, 322, 324, 326, 328, 330, 332]);
});

test('content that follows its frame with space outside it stops growing and scrolls where it stands', () => {
    const heights = (harness) => harness.messages.map((item) => item.height);
    const follower = { floor: 0, wholeDocument: true, followsViewport: true, paddingBottom: 0, borderBottom: 0,
        bodyTop: 8, marginBottom: 8 };
    // Each report asks for 16 px more than the frame it got. The second time the same extra is confirmed at a height the
    // frame answered exactly, the reporter stops asking, says so once, and lets the document scroll where it stands.
    const free = resizeHarness({ ...follower, maxHeight: 8192, innerHeight: 320 });
    const climbed = settleBoard(free, 0, 8);
    assert.deepEqual(climbed.slice(0, 3), [336, 352, 352]);
    assert.equal(climbed.length, 3, 'nothing more is reported once it stopped');
    assert.equal(free.messages.at(-1).held, 16);
    assert.deepEqual(free.overflowState(), { html: { value: '', priority: '' }, body: { value: '', priority: '' } }, 'released: it scrolls');
    // A new look at the same height (a resize that changed nothing) stays stopped and still scrolls.
    free.flushFrame();
    free.notify(500);
    free.flushFrame();
    assert.equal(heights(free).length, 3);
    assert.equal(free.overflowState().html.value, '');
    // The owner's height is exact and the reporter's stop plays no part under it: the frame stays at 240, reported once.
    const owned = resizeHarness({ ...follower, maxHeight: 240, innerHeight: 240 });
    assert.deepEqual(settleBoard(owned, 0, 6, 240), [256]);
    assert.equal(owned.overflowState().html.value, '', 'at its ceiling: it scrolls');
    // Show all: free again, the follower stops two echoes later, without running to any ceiling.
    owned.viewport({ floor: 0, ceiling: 8192 });
    settleBoard(owned, 0, 12, 8192);
    assert.deepEqual(heights(owned).slice(-2), [272, 272]);
    assert.equal(owned.messages.at(-1).height, 272);
    assert.equal(owned.messages.at(-1).held, 16);
    assert.equal(owned.overflowState().html.value, '');
    // Back: the owner's 240 px again, one report at it, then quiet, scrolling.
    owned.viewport({ floor: 0, ceiling: 240 });
    owned.frame(240);
    const after = heights(owned).length;
    settleBoard(owned, 0, 6, 240);
    assert.equal(heights(owned).at(-1), 256);
    assert.equal(heights(owned).length, after, 'nothing reported at the owner height');
    assert.equal(owned.overflowState().html.value, '');
});

test('a document whose extra grows with its frame stops at the second echo too, and scrolls', () => {
    const page = { floor: 0, maxHeight: 8192, wholeDocument: true, innerHeight: 320, paddingBottom: 0, borderBottom: 0 };
    // #root{height:110vh} (no margins), the same in vh padding, and 105vh between 8 px margins: the extra is never the
    // same twice, and growing never brings it nearer. Each stops two echoes past the loading height, released.
    for (const [label, extra] of [['110vh', { rootOf: (inner) => Math.ceil(inner * 1.1) }],
        ['105vh with margins', { rootOf: (inner) => Math.ceil(inner * 1.05), bodyTop: 8, marginBottom: 8 }]]) {
        const harness = resizeHarness({ ...page, ...extra });
        const climbed = settleBoard(harness, 0, 12);
        assert.ok(climbed.length <= 4 && climbed.at(-1) < 480, `${label}: ${climbed}`);
        assert.ok(harness.messages.at(-1).held > 0, `${label}: it says it stopped`);
        assert.equal(harness.overflowState().html.value, '', `${label}: released, it scrolls`);
        // Remembered: its next document at the stop height stays there, its first measure that stop.
        const again = resizeHarness({ ...page, ...extra, innerHeight: climbed.at(-1), heldExcess: harness.messages.at(-1).held });
        assert.deepEqual(again.messages, [{ type: 'ouro-widget-resize', window: climbed.at(-1), height: climbed.at(-1),
            held: harness.messages.at(-1).held }], `${label}: no growth on return`);
    }
    // Paired: an extra that shrinks at each echo converges and is followed to its height (inner/2 + 300 rests at 600),
    // step after step; only its last whole pixel, where the extra no longer shrinks, may be left to scroll.
    const converging = resizeHarness({ ...page, rootOf: (inner) => Math.ceil(inner / 2 + 300) });
    const settled = settleBoard(converging, 0, 16);
    assert.ok(settled.length >= 7 && Math.abs(settled.at(-1) - 600) <= 2, `${settled}`);
});

// Board documents (no border reserve): one without margins, a list between 8 px margins (its root `initialHeight` px),
// and one that follows its frame (100vh between them: 16 px more in every frame it is given).
const boardPage = { floor: 0, maxHeight: 8192, wholeDocument: true, paddingBottom: 0, borderBottom: 0,
    borderReserve: WIDGET_BOARD_FRAME_BORDER_RESERVE };
const boardList = { ...boardPage, bodyTop: 8, marginBottom: 8 };
const boardFollower = { ...boardList, followsViewport: true };

// The sidebar dragged while a follower settles: the frame's width changes at every report, echo and look. An echo is
// the height asked in any width, and a look before the frame has that height answers nothing, so it stops where a still
// board stops it (counted per width, every step was a new request: 110vh grew to its ceiling, 100vh + 1 px a pixel a step).
test('a follower whose frame keeps changing width stops where it stops on a still board', () => {
    for (const [label, extra, stop] of [['110vh', { rootOf: (inner) => Math.ceil(inner * 1.1) }, [352, 388, 388]],
        ['100vh between 8 px margins', { followsViewport: true, bodyTop: 8, marginBottom: 8 }, [336, 352, 352]],
        ['100vh + 1 px', { rootOf: (inner) => inner + 1 }, [321, 322, 322]]]) {
        const page = { ...boardPage, innerHeight: 320, innerWidth: 620, ...extra };
        const still = resizeHarness(page);
        assert.deepEqual(settleBoard(still, 0, 12), stop, label);
        for (const looks of [1, 2, 3, 5]) {
            const dragged = resizeHarness(page);
            let width = 620;
            for (let round = 0; round < 12; round += 1) {
                const height = dragged.messages.at(-1).height;
                for (let look = 0; look < looks; look += 1) dragged.frame(height, { width: width -= 3 });
            }
            assert.deepEqual(dragged.messages, still.messages, `${label}, ${looks} looks a height`);
            assert.ok(dragged.messages.at(-1).held > 0, `${label}, ${looks} looks: it says it stopped`);
            assert.equal(dragged.overflowState().html.value, '', `${label}, ${looks} looks: released, it scrolls`);
        }
    }
});

test('an echo, or its confirmation, at which the document fits ends its episode: later growth is not held on it', () => {
    const page = { floor: 0, wholeDocument: true, maxHeight: 8192, innerHeight: 100, initialHeight: 100, paddingBottom: 0,
        borderBottom: 0 };
    // 20 px arrive as the frame answers (an echo asking 20 px more) and are gone at its confirmation, in that window (a
    // placeholder removed): the document fits there and says so (120 px from a second window), so the confirmation is
    // not given. 20 px that arrive there again are a new request, not that confirmation, which taken late stopped a list
    // that goes on loading at its next echo, a step short.
    const list = resizeHarness(page);
    list.resize(120);
    list.notify(140);
    list.frame(120);
    list.resize(120);
    list.notify(140);
    list.flushFrame();
    list.notify(160);
    list.frame(140);
    list.flushFrame();
    assert.deepEqual(list.messages.map((item) => [item.height, item.held]),
        [[100, undefined], [120, undefined], [120, undefined], [140, undefined], [160, undefined]]);
    const harness = resizeHarness(page);
    // 20 px arrive while the frame answers the report: one confirmed echo asking for 20 px, then the frame fits it, and
    // says so once (the card forgets the echo).
    harness.resize(120);
    harness.notify(140);
    harness.frame(120);
    harness.flushFrame();
    harness.frame(140);
    harness.flushFrame();
    // It shrinks, and as the frame answers 60 px more arrive: a new episode's first echo, followed, not held, and where
    // the frame fits it said once more.
    harness.resize(100);
    harness.notify(160);
    harness.frame(100);
    harness.flushFrame();
    harness.frame(160);
    harness.flushFrame();
    assert.deepEqual(harness.messages.map((item) => [item.height, item.echoed]), [[100, undefined], [120, undefined],
        [140, 20], [140, undefined], [100, undefined], [160, undefined], [160, undefined]]);
    assert.equal(harness.messages.every((item) => item.held === undefined), true);
    assert.equal(harness.overflowState().html.value, 'hidden');
});

// Recorded in a native WKWebView at 110 % on the return to Widgets: the card's new document shows 131 px of a list
// still loading, the frame shrinks from its old 631 px to that, the list reaches 211 px, the frame follows while the
// board's columns widen it 620 -> 626, and the list ends at 632 px. The shrink to the height asked counted as an echo,
// so the growth after it made the stop: the card stopped at 211 px (held 422). Only a frame grown to it echoes (the
// end of that growth, where the list fits, is said once more).
test('a shrink is not an echo: a list that loads while its frame follows, widened or not, is followed whole', () => {
    for (const widens of [true, false]) {
        const harness = resizeHarness({ ...boardPage, innerHeight: 631, innerWidth: 620, initialHeight: 131 });
        harness.notify(211);
        harness.frame(130);
        harness.flushFrame();
        harness.notify(632);
        harness.frame(210, { width: widens ? 626 : 620 });
        harness.flushFrame();
        harness.frame(631);
        harness.flushFrame();
        assert.deepEqual(harness.messages.map((item) => item.height), [131, 211, 632, 632], `widens: ${widens}`);
        assert.equal(harness.messages.every((item) => item.held === undefined), true, `widens: ${widens}`);
    }
});

// What the host takes of a kept frame's reports from the moment Widgets shows it again with fit number `fit`
// (widget_module.js): only those that carry that number. Nothing it reported while its page was hidden is taken.
const takenSince = (messages, from, fit) => messages.slice(from).filter((message) => (message.fit || 0) >= fit);
// The outcome of each case on one line (JSON: no `held` reads null), so a comparison names every case that differs:
// every case is read before any is compared, so each one's own outcome shows.
const byCase = (cases) => Object.fromEntries(Object.entries(cases).map(([name, outcome]) => [name, JSON.stringify(outcome)]));

// Recorded on a stand board in a native WKWebView: 110 % -> 125 % while Widgets is hidden. The kept frame measures
// 638 px in the window its hidden page leaves it (436 x 444); back on the board, at the 632 px the host last gave it,
// it is 495 px wide and its document 763 px. Its window comes back before or after it hears it is shown: either way
// the host takes the height measured there, and a list that goes on loading is followed, not stopped (where it fits,
// that is said once more). Paired: a frame
// the host had already given the 638 px its list measured: its return there answers nothing it asked.
test('a frame shown again is measured there, whether its window or the word comes first', () => {
    for (const before of [632, 638]) {
        for (const wordFirst of [true, false]) {
            const label = `${before} px, word first: ${wordFirst}`;
            const harness = resizeHarness({ ...boardPage, innerHeight: before, innerWidth: 620, initialHeight: before });
            harness.notify(638);
            harness.frame(444, { width: 436 });
            harness.notify(763);
            const shown = harness.messages.length;
            const word = () => harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: before, fit: 1 });
            if (wordFirst) word();
            harness.frame(before, { width: 495 });
            if (!wordFirst) word();
            harness.flushFrame();
            assert.deepEqual(takenSince(harness.messages, shown, 1),
                [{ type: 'ouro-widget-resize', window: before, height: 763, fit: 1 }], label);
            harness.notify(888);
            harness.frame(763);
            harness.flushFrame();
            harness.frame(888);
            harness.flushFrame();
            assert.deepEqual(takenSince(harness.messages, shown, 1).map((item) => [item.height, item.held]),
                [[763, undefined], [888, undefined], [888, undefined]], label);
        }
    }
});

test('a frame drawn a pixel short of the height it asked for (110 %) is not a new request: nothing is armed', () => {
    const harness = resizeHarness({ ...boardPage, innerHeight: 320, initialHeight: 400 });
    harness.frame(399);
    assert.equal(harness.pendingFrames(), 0, 'no confirmation scheduled');
    // It fits there: the same height from a second window, said once more.
    assert.deepEqual(harness.messages.map((item) => [item.window, item.height]), [[320, 400], [399, 400]]);
    // Its followers still stop: 1 or 2 px outside a frame drawn whole ask again at every echo.
    for (const extra of [1, 2]) {
        const follower = resizeHarness({ ...boardPage, innerHeight: 320, rootOf: (inner) => inner + extra });
        const climbed = settleBoard(follower, 0, 8);
        assert.deepEqual(climbed, [320 + extra, 320 + 2 * extra, 320 + 2 * extra], `+${extra}`);
        assert.equal(follower.messages.at(-1).held, extra);
    }
});

test('a frame Widgets shows again reports its height once more, unchanged too: the host took none while it was hidden', () => {
    const harness = resizeHarness({ ...boardPage, innerHeight: 400, initialHeight: 400 });
    // Its content grows while its page hides it (a WebKit frame keeps a box to measure in): the report is not applied.
    harness.resize(500);
    // The same bounds without the word (an owner's refit) measure anew and say nothing new.
    harness.viewport({ floor: 0, ceiling: 8192 });
    harness.flushFrame();
    assert.deepEqual(harness.messages.map((item) => item.height), [400, 500]);
    harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 400, fit: 1 });
    harness.flushFrame();
    assert.deepEqual(harness.messages.map((item) => [item.height, item.fit]), [[400, undefined], [500, undefined], [500, 1]]);
    // Given it, the frame fits: said once more from that window (its own height), then nothing.
    harness.frame(500);
    harness.notify(500);
    harness.flushFrame();
    assert.deepEqual(harness.messages.slice(3), [{ type: 'ouro-widget-resize', window: 500, height: 500, fit: 1 }]);
});

// A frame kept running at 110 % while Widgets is hidden measures in its box divided by the zoom (WebKit): a follower
// stopped at 352 px finds 320 px there and asks 336 px, which the host does not take. Back at 352 px it stands again in
// any order of window, word and look, and says the stop again with the word's fit: the word names no stop, so what the
// card keeps after a return is what the document says then (taken off in the hidden window, the stop let the card grow
// two steps a return).
test('a stop stands again on each return from its hidden window, said again with each', () => {
    for (const order of ['word first', 'window first', 'a look between']) {
        const follower = resizeHarness({ ...boardFollower, innerHeight: 320, innerWidth: 620 });
        assert.deepEqual(settleBoard(follower, 0, 8), [336, 352, 352]);
        // Widgets shows the frame again, fit number `fit`: what the host takes from then on.
        const comeBack = (fit) => {
            const shown = follower.messages.length;
            const word = () => follower.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 352, fit });
            if (order !== 'window first') word();
            if (order === 'a look between') follower.flushTimers();
            follower.frame(352, { width: 620 });
            if (order === 'window first') word();
            follower.flushFrame();
            follower.flushTimers();
            return takenSince(follower.messages, shown, fit);
        };
        for (const round of [1, 2, 3]) {
            follower.frame(320, { timers: true, width: 564 });
            assert.deepEqual(comeBack(round), [{ type: 'ouro-widget-resize', window: 352, height: 352, held: 16, fit: round }],
                `${order}, return ${round}: it stands`);
            assert.equal(follower.overflowState().html.value, '', `${order}, return ${round}: it scrolls where it stands`);
        }
        // The stop is of that extra only: a document that holds more now (it grew while hidden) is followed.
        follower.frame(320, { timers: true, width: 564 });
        follower.setRootOf(() => 500);
        assert.deepEqual(comeBack(4).map((item) => [item.height, item.held]), [[516, undefined]], order);
    }
});

// Standing again, the stop makes its own height the one last asked again, not the 336 px its hidden window asked. A
// real change in its window, here to exactly those 336 px, is then reported after the stop is said again; a last-asked
// height left at 336 px hid it, and the frame stayed 16 px taller than its content.
test('a stop that stands again after its hidden window leaves no real change unsaid', () => {
    for (const wordFirst of [true, false]) {
        const follower = resizeHarness({ ...boardFollower, innerHeight: 320, innerWidth: 620 });
        assert.deepEqual(settleBoard(follower, 0, 8), [336, 352, 352]);
        follower.frame(320, { timers: true, width: 564 });
        const shown = follower.messages.length;
        const word = () => follower.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 352, fit: 1 });
        if (wordFirst) word();
        follower.frame(352, { width: 620 });
        if (!wordFirst) word();
        follower.flushFrame();
        follower.setRootOf(() => 320);
        assert.deepEqual(takenSince(follower.messages, shown, 1).map((item) => [item.height, item.held]),
            [[352, 16], [336, undefined]], `word first: ${wordFirst}`);
    }
});

test('after a fresh fit every report carries its number; before it none does', () => {
    const harness = resizeHarness({ floor: 0, wholeDocument: true, maxHeight: 8192, innerHeight: 480, initialHeight: 180,
        paddingBottom: 0, borderBottom: 0 });
    assert.deepEqual(harness.messages, [{ type: 'ouro-widget-resize', window: 480, height: 180 }]);
    // Natural height: fresh fit number 1 at the 320 px loading height. Nothing from the old window, then the report
    // at 320 and every later one carry it.
    harness.viewport({ floor: 0, ceiling: 8192, frame: 320, fit: 1 });
    harness.resize(181);
    assert.equal(harness.messages.length, 1, 'no report from the old window');
    harness.frame(320);
    harness.frame(181);
    harness.resize(381);
    assert.deepEqual(harness.messages.slice(1), [{ type: 'ouro-widget-resize', window: 320, height: 181, fit: 1 },
        { type: 'ouro-widget-resize', window: 181, height: 181, fit: 1 },
        { type: 'ouro-widget-resize', window: 181, height: 381, fit: 1 }]);
    // New bounds without a fresh fit keep the number.
    harness.viewport({ floor: 0, ceiling: 300 });
    harness.resize(400);
    assert.equal(harness.messages.at(-1).fit, 1);
});

test('real content that changes under a held frame takes the hold off, and a hold is only remembered if it still fits', () => {
    const follower = { floor: 0, wholeDocument: true, followsViewport: true, paddingBottom: 0, borderBottom: 0,
        bodyTop: 8, marginBottom: 8, maxHeight: 8192, innerHeight: 320 };
    const held = resizeHarness(follower);
    settleBoard(held, 0, 8);
    assert.equal(held.messages.at(-1).held, 16);
    // The document now holds 200 px of its own: at the same frame the extra differs, so it measures on and the frame follows.
    held.setRootOf(() => 200);
    assert.deepEqual(held.messages.map((item) => item.height).slice(-1), [216]);
    assert.equal(held.messages.at(-1).held, undefined);
    assert.equal(held.overflowState().html.value, 'hidden', 'hidden again: it fits and the frame follows');
    // A new document of the same card remembers the stop: the same extra at the remembered height, nothing moves; its
    // first measure is that stop.
    const remounted = resizeHarness({ ...follower, innerHeight: 352, heldExcess: 16 });
    assert.deepEqual(remounted.messages, [{ type: 'ouro-widget-resize', window: 352, height: 352, held: 16 }],
        'no growth: the card stands where it stood');
    assert.equal(remounted.overflowState().html.value, '', 'and its document scrolls');
    // A different extra (it holds more than when it stopped): the memory is dropped and it measures as usual.
    const grown = resizeHarness({ ...follower, innerHeight: 352, heldExcess: 16, rootOf: () => 500 });
    assert.deepEqual(grown.messages.map((item) => item.height), [516]);
    assert.equal(grown.messages.at(-1).held, undefined);
    // Under a ceiling it no longer fits below (the owner's 360 px), the kept stop is not taken up: it asks, and scrolls.
    const capped = resizeHarness({ ...follower, maxHeight: 360, innerHeight: 352, heldExcess: 16 });
    assert.deepEqual(capped.messages.map((item) => [item.height, item.held]), [[368, undefined]]);
    assert.equal(capped.overflowState().html.value, '');
});

// A finite animation as an engine gives it, with its own clock; a case acts on it by setting these fields.
function scriptMotion(endTime = 300) {
    return { playState: 'running', playbackRate: 1, currentTime: 0,
        effect: { getComputedTiming: () => ({ endTime }) } };
}

for (const [extra, endBetween] of [[3, true], [2, false]]) {
    test(`a placed box finishes easing ${endBetween ? 'between echoes' : 'before the last confirmation'}`, () => {
        const ease = scriptMotion();
        let bottom = 240 - 2 * extra;
        let running = endBetween ? [ease] : [];
        const frame = resizeHarness({ ...boardPage, initialHeight: 100, innerHeight: 100,
            placed: [{ top: () => bottom - 20, height: 20 }], animations: () => running });
        bottom += extra;
        frame.frame(240 - 2 * extra);
        frame.flushFrame();
        assert.equal(frame.messages.at(-1).echoed, extra);
        bottom = 240;
        running = endBetween ? [] : [ease];
        frame.frame(240 - extra);
        running = [];
        frame.documentListeners.get('transitionend')();
        frame.flushFrame();
        settleBoard(frame, 0);
        assert.equal(frame.messages.at(-1).height, bottom);
        assert.equal(frame.messages.at(-1).held, undefined);
        assert.equal(frame.overflowState().html.value, 'hidden');
    });
}

// A short CSS transition can finish between samples of getAnimations(), or the API can be absent.
// The event pair still brackets a confirmed echo. A later transition cannot spend a second look.
function transitionCue(frame, target, type, propertyName = 'height') {
    frame.documentListeners.get(type)?.({ type, target, propertyName, pseudoElement: '' });
}

for (const afterHold of [false, true]) {
    test(`a placed box whose motion was not sampled finishes ${afterHold ? 'after the stop' : 'before confirmation'}`, () => {
        const panel = {};
        const extra = afterHold ? 4 : 3;
        let bottom = 240 - 2 * extra;
        const frame = resizeHarness({ ...boardPage, initialHeight: 100, innerHeight: 100,
            placed: [{ top: () => bottom - 20, height: 20 }] });
        transitionCue(frame, panel, 'transitionstart');
        bottom += extra;
        frame.frame(240 - 2 * extra);
        frame.flushFrame();
        assert.equal(frame.messages.at(-1).echoed, extra);
        bottom = 240;
        frame.frame(240 - extra);
        if (afterHold) {
            frame.flushFrame();
            assert.equal(frame.messages.at(-1).held, extra);
        }
        transitionCue(frame, panel, 'transitionend');
        frame.flushFrame();
        settleBoard(frame, 0);
        assert.equal(frame.messages.at(-1).height, 240);
        assert.equal(frame.messages.at(-1).held, undefined);
        assert.equal(frame.overflowState().html.value, 'hidden');
    });
}

test('only a transition spanning the stop can give a follower one last look', () => {
    const panel = {};
    const frame = resizeHarness({ ...boardFollower, innerHeight: 320 });
    const end = (target, property) => {
        transitionCue(frame, target, 'transitionend', property);
        frame.flushFrame();
        settleBoard(frame, 0);
    };
    transitionCue(frame, panel, 'transitionstart');
    transitionCue(frame, panel, 'transitionstart', 'width');
    settleBoard(frame, 0);
    end({}, 'height');
    end(panel, 'opacity');
    assert.deepEqual(frame.messages.map(row => row.height), [336, 352, 352]);
    end(panel, 'height');
    assert.deepEqual(frame.messages.map(row => row.height), [336, 352, 352, 368, 368]);
    end(panel, 'width');  // A second transition spanned the first stop too. Its look has already been spent.
    transitionCue(frame, panel, 'transitionstart');
    end(panel, 'height');
    assert.equal(frame.messages.at(-1).height, 368);
    assert.equal(frame.messages.at(-1).held, 16);
});

test('a cancelled transition drops its mark and one begun at a stop cannot reopen it', () => {
    const panel = {};
    const frame = resizeHarness({ ...boardFollower, innerHeight: 320 });
    transitionCue(frame, panel, 'transitionstart');
    frame.frame(336);
    transitionCue(frame, panel, 'transitioncancel');
    frame.flushFrame();
    settleBoard(frame, 0);
    transitionCue(frame, panel, 'transitionend');
    transitionCue(frame, panel, 'transitionstart');
    transitionCue(frame, panel, 'transitionend');
    frame.flushFrame();
    settleBoard(frame, 0);
    assert.deepEqual(frame.messages.map(row => row.height), [336, 352, 352]);
});

test('a fade over before the first confirmation gives a follower no extra step', () => {
    let running = [scriptMotion()];
    const frame = resizeHarness({ ...boardFollower, innerHeight: 320, animations: () => running });
    frame.frame(336);
    running = [];
    frame.flushFrame();
    settleBoard(frame, 0);
    assert.deepEqual(frame.messages.map(row => row.height), [336, 352, 352]);
    assert.equal(frame.messages.at(-1).held, 16);
});

test('a stop made while an animation runs stands until nothing moves, then looks once more and stays', () => {
    const fade = scriptMotion();
    let running = [fade];
    const harness = resizeHarness({ floor: 0, wholeDocument: true, followsViewport: true, paddingBottom: 0,
        borderBottom: 0, bodyTop: 8, marginBottom: 8, maxHeight: 8192, innerHeight: 320, animations: () => running });
    const heights = () => harness.messages.map((item) => item.height);
    // An animation that moves nothing: the follower stops where it would without it and stands still while it runs.
    settleBoard(harness, 0, 8);
    assert.deepEqual(heights(), [336, 352, 352]);
    assert.equal(harness.messages.at(-1).held, 16);
    harness.documentListeners.get('pointerover')();
    harness.flushFrame();
    settleBoard(harness, 0, 6);
    assert.deepEqual(heights(), [336, 352, 352], 'still while it runs');
    // It ends, a layout cue: the document gets what it asks for once, asks again there, and stays.
    running = [];
    harness.documentListeners.get('animationend')();
    harness.flushFrame();
    settleBoard(harness, 0, 8);
    assert.deepEqual(heights().slice(3), [368, 368]);
    assert.equal(harness.messages.at(-1).held, 16);
    // That stop is for good: a later animation and its end change nothing, and the document scrolls.
    running = [fade];
    harness.documentListeners.get('transitionend')();
    harness.flushFrame();
    running = [];
    harness.documentListeners.get('animationend')();
    harness.flushFrame();
    settleBoard(harness, 0, 6);
    assert.deepEqual(heights().slice(3), [368, 368]);
    assert.equal(harness.overflowState().html.value, '');
});

test('a stop made while an animation runs, which ends while its page hides it, is looked at once more when shown', () => {
    const fade = scriptMotion();
    // Widgets is left with the frame kept running, its page leaving it no box or a window smaller by the zoom (WebKit),
    // and the animation ends there. Shown again in any order of window, word and look, the stop is looked at once in its
    // own window (looked at only on a cue there, it stood unlooked when the word came first).
    const seen = {};
    const wanted = {};
    for (const [label, hide, show, orders] of [
        ['no box', (harness) => harness.hide(), (harness) => harness.show(352), ['window first']],
        ['a zoomed window', (harness) => harness.frame(320, { timers: true, width: 564 }),
            (harness) => harness.frame(352, { timers: true, width: 620 }), ['word first', 'window first', 'a look between']],
    ]) {
        for (const order of orders) {
            const at = `${label}, ${order}`;
            let running = [fade];
            const harness = resizeHarness({ ...boardFollower, innerHeight: 320, innerWidth: 620, animations: () => running });
            settleBoard(harness, 0, 8);
            assert.deepEqual(harness.messages.map((item) => item.height), [336, 352, 352], at);
            assert.equal(harness.messages.at(-1).held, 16, at);
            // The animation ends while hidden: nothing is looked at there (a report the hidden page made, it does not take).
            hide(harness);
            const left = harness.messages.length;
            running = [];
            harness.documentListeners.get('animationend')();
            harness.flushTimers();
            assert.equal(harness.messages.length, left, at);
            // Shown again below the fold (timers only): the document gets the height it asks for once, asks again there and
            // stops for good. The host takes what carries the word's fit and gives the frame each height it takes.
            const word = () => harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 352, fit: 1 });
            if (order !== 'window first') word();
            if (order === 'a look between') harness.flushTimers();
            show(harness);
            if (order === 'window first') word();
            harness.flushTimers();
            const taken = () => takenSince(harness.messages, left, 1);
            for (let round = 0; round < 6; round += 1) {
                if (taken().length) harness.frame(taken().at(-1).height, { timers: true });
                harness.flushTimers();
            }
            const looked = taken().map((item) => [item.height, item.held]);
            running = [fade];
            harness.documentListeners.get('transitionend')();
            harness.flushTimers();
            running = [];
            harness.documentListeners.get('animationend')();
            harness.flushTimers();
            // One height more, then for good (nothing after a later animation), scrolling where it stands.
            seen[at] = { looked, after: taken().length, overflow: harness.overflowState().html.value };
            wanted[at] = { looked: [[368, undefined], [368, 16]], after: 2, overflow: '' };
        }
    }
    assert.deepEqual(byCase(seen), byCase(wanted));
});

// The look once more is one step, then for good (a pixel at a time too), and arms nothing it does not use: a document
// that asks nothing more once nothing moves stands with nothing armed and says the stop is off at the same height
// (unsaid, the card kept it for a list loaded meanwhile); asking again later, it stops two echoes on, as on a still
// board (a look armed early stopped it at its first confirmation).
test('a stop is looked at once after its animation ends: one step, then for good, and nothing left armed', () => {
    const fade = scriptMotion();
    for (const [label, extra, stop] of [['16 px outside', { bodyTop: 8, marginBottom: 8 }, [368, 368]],
        ['a pixel outside', { rootOf: (inner) => inner + 1 }, [323, 323]]]) {
        let running = [fade];
        const harness = resizeHarness({ ...boardPage, followsViewport: true, innerHeight: 320, animations: () => running,
            ...extra });
        settleBoard(harness, 0, 8);
        const before = harness.messages.length;
        assert.ok(harness.messages.at(-1).held > 0, label);
        running = [];
        harness.documentListeners.get('animationend')();
        harness.flushFrame();
        harness.documentListeners.get('pointerover')();
        harness.flushFrame();
        settleBoard(harness, 0, 8);
        assert.deepEqual(harness.messages.slice(before).map((item) => item.height), stop, label);
        assert.ok(harness.messages.at(-1).held > 0, `${label}: stopped there`);
    }
    let running = [fade];
    let extra = 16;
    const harness = resizeHarness({ ...boardPage, innerHeight: 320, animations: () => running,
        rootOf: (inner) => inner + extra });
    settleBoard(harness, 0, 8);
    assert.deepEqual(harness.messages.map((item) => [item.height, item.held]), [[336, undefined], [352, undefined],
        [352, 16]]);
    running = [];
    extra = 0;
    harness.documentListeners.get('animationend')();
    harness.flushFrame();
    settleBoard(harness, 0, 4);
    assert.deepEqual(harness.messages.slice(3).map((item) => [item.height, item.held]), [[352, undefined]],
        'nothing more asked: it stands, the stop said off');
    const stood = harness.messages.length;
    extra = 16;
    harness.setRootOf((inner) => inner + extra);
    settleBoard(harness, 0, 8);
    assert.deepEqual(harness.messages.slice(stood).map((item) => [item.height, item.held]),
        [[368, undefined], [384, undefined], [384, 16]]);
});

// 100vh + 1 px under its own 323 px max-height stops at 322 px while a fade runs, looks once more when it ends and fits
// at 323 px (asked from 322 px, said again there); its layout then converges (inner / 2 + 300) and is followed to 600 px
// (a look that fit a pixel past its stop stayed armed, and the first confirmation of the later layout made a stop of it
// at 462 px).
test('a look once more that fits a pixel past its stop arms nothing: a layout that converges later is followed', () => {
    const fade = scriptMotion();
    let running = [fade];
    const capped = resizeHarness({ ...boardPage, innerHeight: 320, animations: () => running,
        rootOf: (inner) => Math.min(inner + 1, 323) });
    assert.deepEqual(settleBoard(capped, 0, 8), [321, 322, 322]);
    running = [];
    capped.documentListeners.get('animationend')();
    capped.flushFrame();
    assert.deepEqual(settleBoard(capped, 0, 4).slice(3), [323, 323], 'one look, then it fits, said where it fits');
    capped.setRootOf((inner) => Math.ceil(inner / 2 + 300));
    const converged = settleBoard(capped, 0, 16);
    assert.ok(Math.abs(converged.at(-1) - 600) <= 2, `${converged}`);
});

// A list that grows by itself, 20 px a row between 8 px margins and 8 ms later a change that moves nothing (its
// counter), in a browser's order (the harness's mutate, give and update): a row each 120 ms, after `quiet` updates of
// 16 ms. A `late` row comes before the frame has answered for the row before it: the frame gets exactly the height last
// asked and finds 20 px more there, an echo as a follower makes it. Any other row finds the frame at rest.
const growRows = (frame, { from, to, late, event, quiet = 4 }) => {
    for (let row = from; row <= to; row += 1) {
        for (let update = 0; update < quiet; update += 1) frame.update();
        frame.mutate(20 * row, event);
        if (late(row)) frame.give(frame.messages.at(-1).height);
        frame.pass(8);
        frame.mutate(20 * row, event);
        frame.update();
        frame.update();
        if (!late(row + 1)) frame.give(frame.messages.at(-1).height);
        frame.update();
    }
};
// 640 ms in which the page answers every report by the next update.
const rest = (frame, { onResize, onUpdate = () => {} } = {}) => {
    for (let update = 0; update < 40; update += 1) {
        frame.give(frame.messages.at(-1).height);
        onUpdate();
        frame.update(onResize);
    }
};
const said = (frame, from = 0) => frame.messages.slice(from).map(({ height, window, echoed, held }) => (
    `${height} in ${window}${echoed ? ` echoed ${echoed}` : ''}${held ? ` held ${held}` : ''}`));
const armed = (frame) => [frame.pendingFrames(), frame.pendingTimers()];
const tenRows = { ...boardList, innerHeight: 216, initialHeight: 200 };

// No document event says that a script paused, slowed, ended or cancelled its animation: one found running defers the
// look for the time it had left then, once. An infinite one never does.
test('a finite animation defers the last look no longer than it had left, whatever its script does to it', () => {
    for (const [name, act] of Object.entries({
        paused: (fade) => { fade.playState = 'paused'; },
        slowed: (fade) => { fade.playbackRate = 0.001; },
        ended: (fade) => { fade.playState = 'finished'; },
        cancelled: (fade) => { Object.assign(fade, { playState: 'idle', currentTime: null }); },
    })) {
        const fade = scriptMotion();
        const frame = resizeHarness({ ...tenRows, animations: () => [fade, scriptMotion(Infinity)] });
        growRows(frame, { from: 11, to: 13, late: (row) => row > 11 });
        // The stop's rows have had their time (144 ms): the fade is found running, and its script acts.
        frame.pass(112);
        frame.update();
        act(fade);
        const stopped = frame.messages.length;
        frame.pass(299);
        assert.deepEqual([said(frame, stopped), armed(frame)], [[], [0, 1]], `${name}: nothing before that`);
        frame.pass(1);
        rest(frame);
        assert.deepEqual(said(frame, stopped), ['276 in 256 echoed 20', '276 in 276'], name);
        assert.equal(frame.overflowState().html.value, 'hidden', name);
        assert.deepEqual([frame.timerDelays.filter((delay) => delay !== 100), armed(frame)], [[144, 300], [0, 0]],
            name);
    }
    // Found as a follower stops, and running on past its time: one step, then for good.
    const follower = resizeHarness({ ...boardFollower, innerHeight: 320, animations: () => [scriptMotion()] });
    rest(follower);
    assert.deepEqual(said(follower), ['336 in 320', '352 in 336 echoed 16', '352 in 352 held 16',
        '368 in 352 echoed 16', '368 in 368 held 16']);
    assert.deepEqual([follower.timerDelays.filter((delay) => delay !== 100), armed(follower)], [[300], [0, 0]]);
    assert.equal(follower.overflowState().html.value, '', 'the follower scrolls');
});

test('retiring a stop ends its wait for an animation, and a carried echo cannot buy a new look on remount', () => {
    for (const retire of ['dispose', 'fit']) {
        const frame = resizeHarness({ ...boardFollower, innerHeight: 320, animations: () => [scriptMotion()] });
        settleBoard(frame, 0);
        assert.deepEqual([said(frame).at(-1), armed(frame)], ['352 in 352 held 16', [0, 1]]);
        if (retire === 'dispose') frame.dispose();
        else frame.viewport({ floor: 0, ceiling: 360, frame: 352, fit: 1 });
        assert.deepEqual(armed(frame), [0, 0], retire);
    }
    const fade = scriptMotion();
    const frame = resizeHarness({ ...boardFollower, innerHeight: 368, animations: () => [fade],
        script: moduleResizeScript(0, 8192, 0,
            { wholeDocument: true, frame: 368, asked: { height: 368, window: 352, echoed: 16 } }) });
    frame.flushFrame();
    rest(frame, { onResize: () => frame.mutate() });
    fade.playState = 'finished';
    frame.documentListeners.get('animationend')({ type: 'animationend' });
    rest(frame);
    assert.deepEqual(said(frame), ['368 in 368 held 16']);
    assert.deepEqual(armed(frame), [0, 0]);
});

// The order in which CI's stream_interval can end at 256 px of 276 (WebKit, #5008): its last two rows each came before
// the frame had answered for the one before, two echoes of 20 px that nothing told from a follower's, and no row came
// after them to end the stop.
test('a stop that rows made as the frame answered is looked at once no more come: the last row is shown', () => {
    const frame = resizeHarness(tenRows);
    growRows(frame, { from: 11, to: 13, late: (row) => row > 11 });
    assert.deepEqual(said(frame), ['216 in 216', '236 in 216', '256 in 236 echoed 20', '256 in 256 held 20']);
    assert.equal(frame.overflowState().html.value, '', 'it stands and scrolls meanwhile');
    // One timer that is not an animation frame's (100 ms): as long again as since row 12, 120 ms and the 24 ms to the
    // stop. A row that kept coming would be here by then.
    assert.deepEqual([armed(frame), frame.timerDelays.filter((delay) => delay !== 100)], [[0, 1], [144]]);
    const stopped = frame.messages.length;
    frame.pass(144 - 2 * 16 - 1);
    assert.deepEqual([said(frame, stopped), armed(frame)], [[], [0, 1]], 'nothing before that');
    frame.pass(1);
    rest(frame);
    assert.deepEqual(said(frame, stopped), ['276 in 256 echoed 20', '276 in 276']);
    assert.equal(frame.overflowState().html.value, 'hidden');
    assert.deepEqual(armed(frame), [0, 0]);
});

// The last look of a list of thirteen rows, asked (276 px, in 256) of a page that has not answered yet; `row` draws
// one more and gives the document's height with it.
const lastLook = () => {
    const frame = resizeHarness(tenRows);
    growRows(frame, { from: 11, to: 13, late: (row) => row > 11 });
    assert.equal(said(frame).at(-1), '256 in 256 held 20');
    frame.pass(112);
    frame.update();
    assert.equal(said(frame).at(-1), '276 in 256 echoed 20');
    let height = 260;
    return { frame, from: frame.messages.length, row: () => { frame.mutate(height += 20); return height + 16; } };
};

test('rows drawn before the page answers correct the last look each time, measured before it does or after', () => {
    const twice = ['296 in 256 echoed 20', '316 in 296 echoed 20', '316 in 316'];
    for (const [name, meanwhile, words] of [
        ['one, measured after the answer', ({ frame, row }) => { row(); frame.give(276); },
            ['296 in 276 echoed 20', '296 in 296']],
        ['one, measured before it', ({ frame, row }) => { row(); frame.update(); },
            ['296 in 256 echoed 20', '296 in 296']],
        ['one, and one more after the answer', ({ frame, row }) => { row(); frame.give(276); row(); },
            ['316 in 276 echoed 20', '316 in 316']],
        ['one measured, then one not', ({ frame, row }) => { row(); frame.update(); row(); }, twice],
        ['the same, the first request answered then', ({ frame, row }) => { row(); frame.update(); row();
            frame.give(276); frame.update(); }, twice],
        ['one measured, then one where the first request was answered', ({ frame, row }) => { row(); frame.update();
            frame.give(276); frame.update(); row(); }, twice],
        ['one, its page having hidden it in a smaller window meanwhile', ({ frame, row }) => { frame.frame(233);
            frame.frame(256); row(); }, ['296 in 276 echoed 20', '296 in 296']],
    ]) {
        const look = lastLook();
        meanwhile(look);
        rest(look.frame);
        assert.deepEqual([said(look.frame, look.from), look.frame.overflowState().html.value, armed(look.frame)],
            [words, 'hidden', [0, 0]], name);
    }
});

// Every order of five steps: a row (0), a frame (1), the page's answer to its oldest request and a frame (2). Only a
// row between an answer and the first measure at it looks like a document that answers its size (the next test).
test('a list ends whole however its rows and the page\'s answers fall while its last look is asked', () => {
    const seen = {};
    const wanted = {};
    for (let choice = 0; choice < 3 ** 5; choice += 1) {
        const { frame, from, row } = lastLook();
        const name = choice.toString(3).padStart(5, '0');
        let whole = 276;
        let answered = from - 1;
        for (const step of name) {
            if (step === '2' && answered < frame.messages.length) frame.give(frame.messages[answered++].height);
            if (step === '0') whole = row();
            else frame.update();
        }
        rest(frame);
        seen[name] = [said(frame).at(-1), frame.overflowState().html.value, armed(frame)];
        wanted[name] = [`${whole} in ${whole}`, 'hidden', [0, 0]];
    }
    assert.deepEqual(byCase(seen), byCase(wanted));
});

// A document that answers its size, here by a row at each resize, gets what it drew by itself before and no more: the
// next stop is for good.
test('rows drawn as the frame resizes renew no last look', () => {
    for (const [name, meanwhile, words] of [
        ['none by itself', () => {}, ['276 in 276 held 20']],
        ['two by itself, both measured', ({ frame, row }) => { row(); frame.update(); row(); frame.update(); },
            ['296 in 256 echoed 20', '316 in 256 echoed 20', '316 in 316 held 20']],
        ['two, one measured', ({ frame, row }) => { row(); frame.update(); row(); },
            ['296 in 256 echoed 20', '336 in 296 echoed 20', '336 in 336 held 20']],
        ['two, one gone as the first request is answered', ({ frame, row }) => { row(); frame.update(); row();
            frame.give(276); frame.mutate(280); frame.update(); }, ['296 in 256 echoed 20', '296 in 296 held 40']],
        ['one, and one more as the first request is answered', ({ frame, row }) => { row(); frame.update();
            frame.give(276); frame.update(row); }, ['296 in 256 echoed 20', '296 in 296 held 40']],
    ]) {
        const look = lastLook();
        meanwhile(look);
        rest(look.frame, { onResize: look.row });
        assert.deepEqual([said(look.frame, look.from), look.frame.overflowState().html.value, armed(look.frame)],
            [words, '', [0, 0]], name);
    }
});

// Nothing is measured in a hidden tab. A row drawn there while the last look is asked is seen as the tab is shown, in
// the window the look was asked from, whether or not a timer gave its measure up. Where the page has answered by then,
// nothing tells that row from a follower's extra, and the stop is for good.
test('a row drawn in a hidden tab while the last look is asked counts once shown, unless the page has answered', () => {
    const shownAfter = (away) => {
        const { frame, from, row } = lastLook();
        frame.pageHidden(true);
        const reads = frame.geometryReads();
        row();
        away(frame);
        assert.equal(frame.geometryReads(), reads, 'nothing is measured while hidden');
        frame.pageHidden(false);
        rest(frame);
        return [said(frame, from), frame.overflowState().html.value, armed(frame)];
    };
    const whole = [['296 in 276 echoed 20', '296 in 296'], 'hidden', [0, 0]];
    assert.deepEqual({
        'its timer still to come': shownAfter((frame) => frame.pass(50)),
        'its timer given up': shownAfter((frame) => frame.pass(300000)),
        'the page has answered': shownAfter((frame) => { frame.give(276); frame.pass(300000); }),
    }, {
        'its timer still to come': whole,
        'its timer given up': whole,
        'the page has answered': [['276 in 276 held 20'], '', [0, 0]],
    });
});

test('an unchanged document is not measured while its last look waits for the page, asked once or again', () => {
    const { frame, from, row } = lastLook();
    for (const words of [[], ['296 in 256 echoed 20']]) {
        if (words.length) row();
        frame.update();
        frame.update();
        const reads = frame.geometryReads();
        for (let update = 0; update < 10; update += 1) frame.update();
        assert.equal(frame.geometryReads(), reads, 'nothing changed: nothing measured');
        frame.mutate();
        frame.update();
        assert.deepEqual([said(frame, from), armed(frame)], [words, [0, 0]], 'written anew at its size: nothing said');
    }
});

// The price of that correction: a follower that also grew by itself before the answer gets one step for each growth,
// and that stop is for good; written anew where an older request was answered, or in a hidden tab, it gets none. Its
// next document stops on the echo carried.
test('a follower that grows by itself while its last look is asked gains one step, and none over a remount', () => {
    for (const [name, meanwhile, words] of [
        ['once, measured after the answer', (frame, grow) => grow(), ['404 in 368 echoed 16', '404 in 404 held 36']],
        ['twice, once measured before it', (frame, grow) => { grow(); frame.flushFrame(); grow(); },
            ['388 in 352 echoed 16', '444 in 388 echoed 16', '444 in 444 held 56']],
        ['once, written anew where the first request was answered', (frame, grow) => { grow(); frame.flushFrame();
            frame.frame(368); frame.mutate(); }, ['388 in 352 echoed 16', '388 in 388 held 36']],
        ['never, written anew in a hidden tab', (frame) => { frame.pageHidden(true); frame.mutate();
            frame.pageHidden(false); }, ['368 in 368 held 16']],
    ]) {
        let own = 0;
        let running = [scriptMotion()];
        const page = { ...boardList, rootOf: (inner) => inner + own, animations: () => running };
        const frame = resizeHarness({ ...page, innerHeight: 320 });
        settleBoard(frame, 0);
        running = [];
        frame.documentListeners.get('animationend')({ type: 'animationend' });
        frame.flushFrame();
        const from = frame.messages.length - 1;
        meanwhile(frame, () => { own += 20; frame.mutate(); });
        settleBoard(frame, 0);
        assert.deepEqual(said(frame, from), ['368 in 352 echoed 16', ...words], name);
        assert.deepEqual([frame.overflowState().html.value, armed(frame)], ['', [0, 0]], name);
        own = 0;
        const { height, window: at, echoed } = frame.messages.at(-2);
        const again = resizeHarness({ ...page, innerHeight: height, script: moduleResizeScript(0, 8192, 0,
            { wholeDocument: true, frame: height, asked: { height, window: at, echoed } }) });
        again.flushFrame();
        settleBoard(again, 0);
        assert.deepEqual(said(again), [`${height} in ${height} held 16`], `${name}, mounted again`);
    }
});

test('five minutes in a hidden tab between echoes do not lengthen the quiet interval', () => {
    const frame = resizeHarness(tenRows);
    const late = (row) => row > 11;
    growRows(frame, { from: 11, to: 12, late });
    assert.equal(said(frame).at(-1), '256 in 236 echoed 20');
    assert.deepEqual(armed(frame), [0, 0], 'no measurement is waiting for the tab');
    frame.pageHidden(true);
    frame.pass(300000);
    frame.pageHidden(false);
    growRows(frame, { from: 13, to: 13, late });
    assert.equal(said(frame).at(-1), '256 in 256 held 20');
    assert.deepEqual(frame.timerDelays.filter((delay) => delay !== 100), [144]);
    rest(frame);
    assert.deepEqual([said(frame).at(-1), frame.overflowState().html.value, armed(frame)], ['276 in 276', 'hidden', [0, 0]]);
});

test('a stop that ends through content growth or a new fit cancels its quiet timer immediately', () => {
    for (const end of ['new content', 'new fit']) {
        const frame = resizeHarness(tenRows);
        growRows(frame, { from: 11, to: 13, late: (row) => row > 11 });
        assert.deepEqual(armed(frame), [0, 1]);
        if (end === 'new content') {
            frame.resize(280);
            frame.frame(296);
        } else {
            frame.viewport({ floor: 0, ceiling: 8192, frame: 256, fit: 1 });
            frame.frame(276);
        }
        frame.flushFrame();
        assert.deepEqual(armed(frame), [0, 0], end);
    }
});

test('scrollbar writes discard their own mutation records and preserve an earlier author style change', () => {
    for (const authorChanged of [false, true]) {
        const frame = resizeHarness({ ...boardFollower, innerHeight: 320 });
        settleBoard(frame, 0);
        assert.deepEqual(said(frame), ['336 in 320', '352 in 336 echoed 16', '352 in 352 held 16']);
        if (authorChanged) frame.authorAttribute('color: red;');
        // A resize observation rechecks the held document with its scrollbar hidden, then releases it again.
        frame.resize(320);
        assert.deepEqual(armed(frame), authorChanged ? [1, 1] : [0, 0]);
        frame.flushFrame();
        assert.deepEqual(armed(frame), [0, 0]);
        assert.equal(said(frame).length, 3, 'a style change that moves nothing asks for no height');
    }
});

// The frame answers row 11 five seconds late, with row 12. A digit that changes in place meanwhile and is measured to
// move nothing is not one of the rows: the stop stands as long with it as without it, as long again as since row 12
// (144 ms in frames of 16 ms; 1056 ms in frames of 130 ms, where the 100 ms timers measure first).
test('a change that moves nothing, measured before a late answer, does not lengthen how long a stop of rows stands', () => {
    const late = (row) => row > 11;
    const seen = {};
    const wanted = {};
    for (const [every, stands] of [[16, 144], [130, 1056]]) {
        for (const digit of [false, true]) {
            const harness = resizeHarness(tenRows);
            const frame = { ...harness, update: (onResize) => { harness.pass(every - 16); harness.update(onResize); } };
            growRows(frame, { from: 11, to: 11, late });
            if (digit) frame.mutate(220, [{ type: 'characterData' }]);
            frame.update();
            frame.pass(5000);
            growRows(frame, { from: 12, to: 13, late });
            const stopped = said(frame).at(-1);
            const timers = frame.timerDelays.filter((delay) => delay !== 100);
            rest(frame);
            const name = `frames of ${every} ms, ${digit ? 'a digit' : 'no digit'}`;
            seen[name] = [stopped, timers, said(frame).slice(-2), frame.overflowState().html.value, armed(frame)];
            wanted[name] = ['256 in 256 held 20', [stands], ['276 in 256 echoed 20', '276 in 276'], 'hidden', [0, 0]];
        }
    }
    assert.deepEqual(byCase(seen), byCase(wanted));
});

// Every choice of late rows among the last seven of eighteen: rows, images that get their size (no mutation), and rows
// that come faster after the third (a stop's time still runs when the next is made). A stop is ended by the row after
// it, never looked at between two rows, or is looked at after the last (the 18 choices that end on a stop left that row
// outside).
test('a list ends whole whichever of its rows came as the frame answered, and however many did', () => {
    const seen = {};
    const wanted = {};
    for (const [kind, growth] of [['rows', {}], ['images', { event: { type: 'load' } }], ['faster rows', { quiet: 22 }]]) {
        for (let choice = 0; choice < 1 << 7; choice += 1) {
            const frame = resizeHarness(tenRows);
            const late = (row) => row > 11 && Boolean(choice >> (row - 12) & 1);
            growRows(frame, { ...growth, from: 11, to: 13, late });
            growRows(frame, { ...growth, from: 14, to: 18, late, quiet: 4 });
            const looks = frame.messages.filter((message, at) => message.echoed && frame.messages[at - 1].held).length;
            rest(frame);
            const name = `${kind}, late ${choice.toString(2).padStart(7, '0')}`;
            seen[name] = [looks, said(frame).at(-1), frame.overflowState().html.value, armed(frame)];
            wanted[name] = [0, '376 in 376', 'hidden', [0, 0]];
            if (choice === 0b1111111) {
                assert.deepEqual(said(frame), ['216 in 216', '236 in 216', '256 in 236 echoed 20', '256 in 256 held 20',
                    '296 in 256', '316 in 296 echoed 20', '316 in 316 held 20', '356 in 316', '376 in 356 echoed 20',
                    '376 in 376'], name);
            }
        }
    }
    assert.deepEqual(byCase(seen), byCase(wanted));
});

// The look is one step and then for good for a document that never ends: one that writes itself anew or adds a row at
// each answer makes the stop a list makes. One that changes nothing itself (CSS), not before each of the two echoes, or
// only what was measured to move nothing, stops where it did, whatever the pointer and the focus do.
test('a document that changes itself at each answer gains one step, any other none, and nothing stays armed', () => {
    const cue = (frame) => ['pointerover', 'focusin'].forEach((type) => frame.documentListeners.get(type)({ type }));
    const rows = { ...boardList, innerHeight: 320, initialHeight: 320 };
    const seen = {};
    const wanted = {};
    for (const [name, page, change, heights] of [
        ['written anew at each answer', boardFollower, (frame) => ({ onResize: () => frame.mutate() }),
            [336, 352, 352, 368, 368]],
        ['written anew in every frame', boardFollower, (frame) => ({ onUpdate: () => frame.mutate() }),
            [336, 352, 352, 368, 368]],
        ['written anew in every frame, its page slow', boardFollower, (frame) => { const { give } = frame;
            let calls = 0;
            frame.give = (height) => { if (++calls % 3 === 0) give(height); };
            return { onUpdate: () => frame.mutate() }; }, [336, 352, 352, 368, 368]],
        ['a row added at each answer', rows, (frame) => { let height = 320;
            return { onResize: () => frame.mutate(height += 20) }; }, [336, 356, 356, 376, 376]],
        ['100vh between margins', boardFollower, () => ({}), [336, 352, 352]],
        ['110vh', { ...boardPage, rootOf: (inner) => Math.ceil(inner * 1.1) }, () => ({}), [352, 388, 388]],
        ['100vh + 1 px', { ...boardPage, rootOf: (inner) => inner + 1 }, () => ({}), [321, 322, 322]],
        ['pointer and focus in every frame', boardFollower, (frame) => ({ onUpdate: () => cue(frame) }), [336, 352, 352]],
        ...[0, 1].map((answer) => [`written anew at answer ${answer + 1} alone`, boardFollower, (frame) => { let at = 0;
            return { onResize: () => { if (at++ === answer) frame.mutate(); } }; }, [336, 352, 352]]),
        ['written anew and measured before each answer', boardFollower, (frame) => { const { give } = frame; let at = 320;
            frame.give = (height) => { if (height !== at) { frame.mutate(); frame.update(); } give(at = height); };
            return {}; }, [336, 352, 352]],
    ]) {
        const frame = resizeHarness({ innerHeight: 320, ...page });
        const changes = change(frame);
        rest(frame, changes);
        frame.mutate();
        cue(frame);
        rest(frame, changes);
        frame.update();
        seen[name] = [frame.messages.map((message) => message.height), frame.messages.at(-1).held > 0,
            frame.overflowState().html.value, armed(frame)];
        wanted[name] = [heights, true, '', [0, 0]];
    }
    assert.deepEqual(byCase(seen), byCase(wanted));
});

// The look waits on its cue where it cannot be taken: a page or a browser tab that hides the frame, a fade still running.
// What the page was away does not count in how long the stop stands (300 s here), and nothing is left once disposed.
test('a stop keeps its look over a hidden page, a hidden tab and a fade, and stands no longer for time away', () => {
    const shown = (frame) => {
        frame.show(256);
        frame.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 256, fit: 1 });
    };
    let running = [];
    const seen = {};
    for (const [name, last, hide, show] of [
        ['page', 13, (frame) => frame.hide(), shown],
        ['page, left between the two echoes', 12, (frame) => { frame.hide(); frame.mutate(260); }, shown],
        ['tab', 13, (frame) => frame.pageHidden(true), (frame) => frame.pageHidden(false)],
        ['fade', 13, () => { running = [scriptMotion(600000)]; },
            (frame) => { running = []; frame.documentListeners.get('animationend')({ type: 'animationend' }); }],
    ]) {
        const frame = resizeHarness({ ...tenRows, animations: () => running });
        growRows(frame, { from: 11, to: last, late: (row) => row > 11 });
        const left = frame.messages.length;
        hide(frame);
        frame.pass(300000);
        if (name === 'fade') frame.update();
        assert.deepEqual(said(frame, left), [], `${name}: nothing said meanwhile`);
        show(frame);
        rest(frame);
        seen[name] = [said(frame).at(-1), frame.overflowState().html.value, armed(frame)];
    }
    const whole = ['276 in 276', 'hidden', [0, 0]];
    assert.deepEqual(byCase(seen), byCase({ page: whole, 'page, left between the two echoes': whole, tab: whole, fade: whole }));
    const frame = resizeHarness(tenRows);
    growRows(frame, { from: 11, to: 13, late: (row) => row > 11 });
    frame.dispose();
    assert.deepEqual(armed(frame), [0, 0], 'disposed: nothing waits');
});

test('a board frame measures nothing for its timers while the browser tab is hidden, and once when it is shown', () => {
    let boxTop = 40;
    const harness = resizeHarness({ wholeDocument: true, maxHeight: 8192, placed: [{ top: () => boxTop, height: 20 }] });
    harness.flushFrame();
    const shown = harness.messages.length;
    harness.pageHidden(true);
    boxTop = 1400;
    harness.documentListeners.get('transitionend')();
    const reads = harness.geometryReads();
    harness.flushTimers();
    assert.equal(harness.geometryReads(), reads, 'nothing is measured in a hidden tab');
    assert.equal(harness.pendingTimers(), 0);
    harness.pageHidden(false);
    harness.flushTimers();
    assert.equal(harness.messages.length, shown + 1);
    assert.ok(harness.messages.at(-1).height >= 1420, JSON.stringify(harness.messages));
    harness.pageHidden(true);
    harness.pageHidden(false);
    harness.flushTimers();
    assert.equal(harness.messages.length, shown + 1, 'shown again with nothing owed: nothing is measured');
    harness.dispose();
    assert.equal(harness.documentListeners.has('visibilitychange'), false);
});

test('a board frame with no box when its entry has run measures nothing then, and is measured when shown', () => {
    const harness = resizeHarness({ wholeDocument: true, maxHeight: 8192, boxed: false });
    assert.equal(harness.geometryReads(), 0, 'nothing read with no box');
    assert.deepEqual(harness.messages, []);
    assert.deepEqual(harness.styleWrites, { set: 0, remove: 0 }, 'its scrollbar is left as it was');
    harness.show(768);
    harness.viewport({ floor: WIDGET_FRAME_DEFAULT_HEIGHT, ceiling: 8192 });
    harness.flushTimers();
    assert.equal(harness.messages.length, 1);
    assert.ok(harness.messages[0].height >= 600, JSON.stringify(harness.messages));
});

test('a follower whose confirmation is given up while hidden (its page, or the tab) finishes it once shown', () => {
    const follower = { floor: 0, wholeDocument: true, followsViewport: true, paddingBottom: 0, borderBottom: 0,
        bodyTop: 8, marginBottom: 8, maxHeight: 8192, innerHeight: 320 };
    // Below the fold: timers only. The parent applies each report; then the timers run.
    const settle = (harness, rounds) => {
        for (let round = 0; round < rounds; round += 1) {
            harness.frame(harness.messages.at(-1).height, { timers: true });
            harness.flushTimers();
        }
        return harness.messages.map((item) => [item.height, item.held ?? null]);
    };
    const reference = settle(resizeHarness(follower), 8);
    assert.deepEqual(reference, [[336, null], [352, null], [352, 16]]);
    const finished = {};
    // Widgets shows the frame again as the host does: the same bounds, the word and its fit number.
    for (const [label, hide, show] of [
        ['its page', (h) => h.hide(), (h) => { h.show(336); h.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 336, fit: 1 }); }],
        ['the tab', (h) => h.pageHidden(true), (h) => h.pageHidden(false)],
    ]) {
        const harness = resizeHarness(follower);
        // The frame takes 336: the document asks for 352 there and looks once more before asking (a confirmation).
        harness.frame(336, { timers: true });
        assert.equal(harness.pendingTimers(), 1, `${label}: the confirmation is on its way`);
        hide(harness);
        harness.flushTimers();
        assert.deepEqual(harness.messages.map((item) => item.height), [336], `${label}: nothing while hidden`);
        show(harness);
        harness.flushTimers();
        finished[label] = settle(harness, 8);
    }
    assert.deepEqual(finished, { 'its page': reference, 'the tab': reference }, 'the same stop as without the hiding');
});

// A follower's confirmation on its way when Widgets is left, its frame kept in a window smaller by the zoom (WebKit at
// 110 %), where its document asks another height the host does not take. Back at the height its frame was given, in any
// order of window, word and look, it goes on and stops where a still board stops it, whichever step it was left at
// (given up in the hidden window, it grew 368 -> 384; what the hidden window asked taken as the last request, it stopped
// at 368 px). Paired at each: content changed meanwhile, grown or shrunk, before the word or after it, is followed whole
// (an episode set aside came back and held a list at 352 px); new bounds and Natural height measure anew.
test('a confirmation on its way when its page shrinks the window by the zoom goes on at the height its frame was given', () => {
    const follower = { ...boardFollower, innerHeight: 320, innerWidth: 620 };
    // The host once Widgets shows the frame again: it gives the frame each height it takes (fit `fit` or later), up to
    // the ceiling.
    const shownFrom = (harness, from, fit, ceiling = Infinity) => {
        for (let round = 0; round < 8; round += 1) {
            const taken = takenSince(harness.messages, from, fit);
            if (taken.length) harness.frame(Math.min(ceiling, taken.at(-1).height));
            harness.flushFrame();
            harness.flushTimers();
        }
        return takenSince(harness.messages, from, fit).map((item) => [item.height, item.held]);
    };
    // Given `given` px, its confirmation on its way there (drawn) or that height asked and not drawn yet, its page
    // hides it in a window of `hidden` px.
    const leftAt = (given, hidden, drawn = true) => {
        const harness = resizeHarness(follower);
        if (given === 352 || drawn) harness.frame(336);
        if (given === 352) {
            harness.flushFrame();
            if (drawn) harness.frame(352);
        }
        assert.equal(harness.pendingFrames(), drawn ? 1 : 0, `${given}: its confirmation is on its way, if drawn`);
        harness.frame(hidden, { timers: true, width: 564 });
        return harness;
    };
    const seen = {};
    const wanted = {};
    for (const [label, given, hidden, drawn, rest] of [['first echo', 336, 305, true, [[352, undefined], [352, 16]]],
        ['second echo', 352, 320, true, [[352, 16]]], ['its next height given, not drawn', 352, 320, false, [[352, 16]]],
        ['its first height given, not drawn', 336, 305, false, [[352, undefined], [352, 16]]]]) {
        // Its content as it was: it stops where a still board stops it, and scrolls where it stands. Or holding a
        // height of its own now, 500 or 200 px, measured in the hidden window (after the word too, while the window
        // the word names has not come yet): followed whole from the height it is shown at, and said once more where
        // the frame fits it.
        const whole = (height) => [[[height, undefined], [height, undefined]], 'hidden'];
        for (const [content, own, outcome, afterWord = false] of [['', 0, [rest, '']],
            [', grown meanwhile', 500, whole(516)],
            [', shrunk meanwhile', 200, whole(216)],
            [', grown after the word', 500, whole(516), true],
            [', shrunk after the word', 200, whole(216), true]]) {
            for (const order of ['word first', 'window first', 'a look between']) {
                if (afterWord && order === 'window first') continue;
                const at = `${label}, ${order}${content}`;
                const harness = leftAt(given, hidden, drawn);
                if (own && !afterWord) harness.setRootOf(() => own);
                const shown = harness.messages.length;
                const word = () => harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: given, fit: 1 });
                if (order !== 'window first') word();
                if (afterWord) harness.setRootOf(() => own);
                if (order === 'a look between') harness.flushTimers();
                harness.frame(given, { width: 620 });
                if (order === 'window first') word();
                seen[at] = [shownFrom(harness, shown, 1), harness.overflowState().html.value];
                wanted[at] = outcome;
            }
        }
    }
    // The owner's height set meanwhile (new bounds): measured at it, asking past it, scrolling there.
    const owned = leftAt(352, 320);
    const ownedShown = owned.messages.length;
    owned.viewport({ floor: 0, ceiling: 336, shown: true, frame: 336, fit: 1 });
    owned.frame(336, { width: 620 });
    seen['new bounds: it scrolls at the owner\'s height'] = [shownFrom(owned, ownedShown, 1, 336),
        owned.overflowState().html.value];
    wanted['new bounds: it scrolls at the owner\'s height'] = [[[352, undefined]], ''];
    // Natural height meanwhile: from the loading height, the episode its first frame height had is not taken up again at
    // that height (its echo at 352 px is confirmed first: on its way), and it stops where it stops from the start.
    const fitted = leftAt(352, 320);
    const fittedShown = fitted.messages.length;
    fitted.viewport({ floor: 0, ceiling: 8192, frame: 320, fit: 1 });
    fitted.frame(320, { width: 620 });
    fitted.flushFrame();
    fitted.frame(takenSince(fitted.messages, fittedShown, 1).at(-1).height);
    fitted.flushFrame();
    fitted.frame(takenSince(fitted.messages, fittedShown, 1).at(-1).height);
    const confirmed = fitted.pendingFrames();
    seen['Natural height'] = [confirmed, shownFrom(fitted, fittedShown, 1)];
    wanted['Natural height'] = [1, [[336, undefined], [352, undefined], [352, 16]]];
    assert.deepEqual(byCase(seen), byCase(wanted));
});

// Widgets left and shown again after a follower's first echo, its next height asked and not yet given: the page that
// hid it answered nothing, so shown it goes on, the frame given that height before the word (the host took the report)
// or after it (said again with the word's fit). It stops where a still board stops it, no step further.
test('a follower shown again while its report is on its way stops where a still board stops it', () => {
    const page = { ...boardPage, innerHeight: 320, rootOf: (inner) => Math.ceil(inner * 1.1) };
    const word = (harness, frame) => harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame, fit: 1 });
    for (const [label, comeBack] of [
        ['the frame first', (harness) => { harness.show(388); harness.flushFrame(); word(harness, 388); harness.flushFrame(); }],
        ['the word first', (harness) => { harness.show(352); word(harness, 352); harness.flushFrame(); harness.frame(388); }],
    ]) {
        const harness = resizeHarness(page);
        harness.frame(352);
        harness.flushFrame();
        assert.deepEqual(harness.messages.map((item) => item.height), [352, 388], label);
        harness.hide();
        comeBack(harness);
        harness.flushFrame();
        assert.deepEqual(harness.messages.at(-1), { type: 'ouro-widget-resize', window: 388, height: 388, held: 39, fit: 1 },
            label);
        assert.equal(Math.max(...harness.messages.map((item) => item.height)), 388, `${label}: no step further`);
        assert.equal(harness.overflowState().html.value, '', `${label}: it scrolls where it stands`);
    }
});

// Widgets shows a stopped frame its page hid (no box) again: the stop is said with the word's fit, whether the host
// took it before (its report may have been on its way when Widgets was left, or sent before the fit it is shown with)
// or baked it into this document from the card's memory, which the new document stands on, its first measure.
test('a stop is said again when Widgets shows the frame, one from the card\'s memory too', () => {
    const comeBack = (harness) => {
        const shown = harness.messages.length;
        harness.hide();
        harness.flushTimers();
        harness.show(352);
        harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 352, fit: 1 });
        harness.flushFrame();
        harness.flushTimers();
        return takenSince(harness.messages, shown, 1);
    };
    const stopped = resizeHarness({ ...boardFollower, innerHeight: 320 });
    assert.deepEqual(settleBoard(stopped, 0, 8), [336, 352, 352]);
    const remembered = resizeHarness({ ...boardFollower, innerHeight: 352, heldExcess: 16 });
    assert.deepEqual(remembered.messages, [{ type: 'ouro-widget-resize', window: 352, height: 352, held: 16 }],
        'its first measure: the stop it stands on');
    for (const [label, harness] of [['stopped here', stopped], ['from the card\'s memory', remembered]]) {
        assert.deepEqual(comeBack(harness), [{ type: 'ouro-widget-resize', window: 352, height: 352, held: 16, fit: 1 }],
            label);
        assert.equal(harness.overflowState().html.value, '', `${label}: it stands and scrolls`);
    }
});

// Stop and Start of a card kept running while Widgets is hidden: its new document first measures in the window its
// hidden page leaves it (320 px at 110 %), where a 320 px list between 8 px margins asks, by chance, the 16 px extra the
// card keeps at 352 px. Shown again in either order, a follower stands at 352 px, saying so with the word's fit, and a
// list is taken whole, said once more where the frame fits it (bound to the first window it measured in, the stop hid
// 164 px of a list grown after its window came back). Each case: what it says shown, [height, held], the frame given
// the first; and what it asks at an owner's 560 px with its window back before the word (the host's test below).
const newDocumentShownAgain = { ...boardList, innerHeight: 320 };
const newDocuments = [['a list that grew', { initialHeight: 320 }, (h) => h.notify(500), [[516, 0], [516, 0]], [[516, 0]]],
    ['the same list', { initialHeight: 320 }, () => {}, [[336, 0], [336, 0]], [[336, 0]]],
    ['a follower', { followsViewport: true }, () => {}, [[352, 16]], [[576, 0]]]];
test('a new document first measured in its hidden page is measured at the height the host gives it when shown', () => {
    for (const [label, shape, meanwhile, said] of newDocuments) {
        for (const wordFirst of [true, false]) {
            const at = `${label}, word first: ${wordFirst}`;
            const harness = resizeHarness({ ...newDocumentShownAgain, ...shape, hostFrame: 352, heldExcess: 16 });
            if (!wordFirst) harness.frame(352);
            meanwhile(harness);
            harness.flushFrame();
            const shown = harness.messages.length;
            harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 352, fit: 1 });
            harness.flushTimers();
            if (wordFirst) harness.frame(352);
            harness.flushFrame();
            harness.frame(takenSince(harness.messages, shown, 1)[0].height);
            assert.deepEqual(takenSince(harness.messages, shown, 1).map((item) => [item.height, item.held || 0]), said, at);
            assert.equal(harness.overflowState().html.value, said.at(-1)[1] ? '' : 'hidden', `${at}: whole, or scrolls`);
        }
    }
});

// The real host around a card's frame (widget_module.js): the page's DOM, the widget's fetches and the frame's side of
// the channel are doubles; the host and what it bakes into the frame's document are not. `run` gets the card's tab.
async function withWidgetHost(run) {
    const dom = installCardDom();
    const prior = globalThis.fetch;
    const lease = { token: 'L'.repeat(43), base_url: `/api/widget-resources/${'L'.repeat(43)}/`, expires_in: 120, renew_after: 40 };
    globalThis.fetch = async (url) => (String(url).startsWith('/api/widgets/asset-leases')
        ? { ok: true, status: 200, json: async () => (url === '/api/widgets/asset-leases' ? lease : { ok: true }) }
        : { ok: true, status: 200, statusText: 'OK', headers: new Headers(), body: null, text: async () => '// module' });
    try {
        await run({ key: 'clock:face', skill: 'clock', tab_id: 'face', revision: '1', generation: 'g1', ws_prefix: 'ext:clock:' });
    } finally {
        globalThis.fetch = prior;
        dom.restore();
    }
}

// The reporter the host baked into a frame's document: exactly one of its scripts (none found would leave the harness
// running a reporter of its own making, which says nothing about what the host baked).
function bakedReporter(frame) {
    const reporters = [...frame.srcdoc.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(([, body]) => body)
        .filter((body) => body.includes('const wholeDocument'));
    assert.equal(reporters.length, 1, 'the frame\'s document holds one baked reporter');
    return reporters[0];
}

// A card mounted by the real host as a page mounts it (`board`, or `inline` in a message): its frame, the frame's end
// of the channel (joinFrame), the reporter baked into its document and the height the host gives the frame. With a
// `page`, the frame runs that document with the baked reporter (`harness`, at that height unless the page names its
// window) and `exchange` carries what either side said since. `stop` disposes of it as a page does, the frame
// acknowledging; a mount left running keeps its lease renewal alive.
async function mountCard(tab, render, { board = null, inline = null, page = null } = {}) {
    const card = document.createElement('div');
    card.setAttribute('data-widget-key', tab.key);
    card.innerHTML = '<div data-widget-status hidden></div><div data-widget-mount></div>';
    const mount = card.querySelector('[data-widget-mount]');
    const dispose = await mountModuleWidget(mount, tab, render, null, new Set(), inline, board);
    const frame = mount.querySelector('iframe');
    frame.contentWindow = { postMessage() {} };
    const own = joinFrame(frame, (event) => window.emit('message', event));
    const mounted = {
        frame, own, dispose,
        applied: () => Number.parseInt(frame.style.getPropertyValue('--widget-frame-height'), 10),
        async stop() {
            const stopped = dispose();
            own.send({ type: 'ouro-widget-disposed' });
            await stopped;
        },
    };
    try {
        mounted.reporter = bakedReporter(frame);
    } catch (error) {
        await mounted.stop();
        throw error;
    }
    if (page) {
        mounted.harness = resizeHarness({ innerHeight: mounted.applied(), ...page, script: mounted.reporter });
        mounted.exchange = wire(mounted.harness, own);
    }
    return mounted;
}

// The frame's side of the channel for a harness running the baked reporter: what it reported goes to the host, and the
// bounds the host sent come to it.
function wire(harness, own) {
    let sent = 0;
    let heard = 0;
    return () => {
        while (sent < harness.messages.length) own.send(harness.messages[sent++]);
        for (; heard < own.replies.length; heard += 1) {
            if (own.replies[heard].type === 'ouro-widget-viewport') harness.viewport(own.replies[heard]);
        }
    };
}

// Rounds of a shown board: what the frame said reaches the host, the frame gets the height the host gives it, and its
// next animation frame runs (an echo is looked at twice).
function settleCard(card, rounds = 6) {
    for (let round = 0; round < rounds; round += 1) {
        card.exchange();
        card.harness.frame(card.applied());
        card.harness.flushFrame();
    }
    card.exchange();
}

// A card's memory through the real host, as Widgets keeps it (frameFitAfter, frameRequest), under the owner's choice
// (`place`: h, expanded), with every content height the host took, the window it names and its stop (`accepted`).
const cardBoard = (render, memory = null, place = {}) => {
    const board = { memory, place, accepted: [], isShown: true, refit: null, starting() {}, shown: () => board.isShown,
        asked: () => frameRequest(board.memory),
        geometry: () => boardFrameGeometry(render, { ...board.place, natural: board.memory?.natural || 0 }),
        measured(natural, held = 0, at = 0, echoed = 0) {
            board.accepted.push([natural, at, held]);
            board.memory = frameFitAfter(board.memory, { natural, held, at, echoed, revision: '1' });
        },
        attach(next) { board.refit = next; return () => {}; } };
    return board;
};

// What the host bakes into a frame's document, read in what the document does (the reporter it baked, run as the frame
// runs it). A Widgets card's frame: its board bounds, the height it gives the frame and the stop its card keeps there (a
// follower stands at it, its first measure, and scrolls while the stop fits below the ceiling, and asks past a ceiling
// it no longer fits below), no border reserve (a document a pixel under the ceiling fits) and the whole document (its margins
// counted). A frame in a message: the author's ceiling and the frame's 2 px border (a document a pixel under it scrolls),
// its body's own box.
test('a host bakes a board frame its bounds, height and card\'s stop, and a frame in a message the author\'s ceiling', async () => {
    await withWidgetHost(async (tab) => {
        const margined = { initialHeight: 18, paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8, childMargins: 32 };
        const plain = (height) => ({ initialHeight: height, paddingBottom: 0, borderBottom: 0 });
        for (const [label, place, shape, said, scrolls] of [
            ['a stop under the author\'s ceiling', { height: 352, ceiling: 8192, held: 16 }, boardFollower, [352], true],
            ['a stop under an owner\'s height', { height: 352, ceiling: 560, held: 16 }, boardFollower, [352], true],
            ['a stop that no longer fits below the ceiling', { height: 560, ceiling: 560, held: 16 }, boardFollower, [576],
                true],
            ['a document a pixel under the ceiling', { height: 560, ceiling: 560, held: 0 }, plain(559), [559], false],
            ['margins inside the body', { height: 320, ceiling: 8192, held: 0 }, margined, [66], false],
        ]) {
            // The card's memory of a stop: its height, said in the window the frame is given.
            const memory = place.held ? { natural: place.height, held: place.held, at: place.height } : null;
            const board = { starting() {}, shown: () => true, asked: () => frameRequest(memory),
                geometry: () => ({ auto: true, height: place.height, ceiling: place.ceiling, floor: 0, hidden: 0,
                    expandable: false }),
                measured() {}, attach() { return () => {}; } };
            const { harness, stop } = await mountCard(tab, { kind: 'module', entry: 'widget.js' }, { board, page: shape });
            try {
                assert.deepEqual(harness.messages.map((item) => item.height), said, label);
                assert.equal(harness.overflowState().html.value, scrolls ? '' : 'hidden', label);
            } finally {
                await stop();
            }
        }
        for (const [label, shape, said, scrolls] of [['a document a pixel under the author\'s ceiling', plain(399), [399], true],
            ['margins inside the body, in a message', margined, [18], false]]) {
            const inline = { fit() {}, fault() {} };
            const { harness, stop } = await mountCard(tab, { kind: 'module', entry: 'widget.js', max_height: 400 },
                { inline, page: { ...shape, innerHeight: 400 } });
            try {
                assert.deepEqual(harness.messages.map((item) => item.height), said, label);
                assert.equal(harness.overflowState().html.value, scrolls ? '' : 'hidden', label);
            } finally {
                await stop();
            }
        }
    });
});

// The same return through the real host: nothing measured in the window the hidden page leaves the frame is taken, what
// is measured at the height the host gives it is (its window back before the word too), and the card's memory keeps
// what the baked reporter says. An owner's 560 px cleared in another window meanwhile, read after the word and before
// the first measure, gives the frame its memory's height in the same bounds (unnamed, the frame waited for 560 px for
// good, 164 px of the grown list below it).
test('the host takes a new document\'s height at the frame it gives it when Widgets shows it again', async () => {
    await withWidgetHost(async (tab) => {
        const seen = {};
        const wanted = {};
        for (const [label, shape, meanwhile, said, atOwner] of newDocuments) {
            for (const [wordFirst, owner] of [[true, 0], [false, 0], [true, 560], [false, 560]]) {
                // Back before the word under the owner's height, the document is measured there as on a shown board:
                // what it asks at that ceiling is the card's (a follower's 576 px, which then scrolls at 560 px).
                const taken = !wordFirst && owner ? atOwner : said;
                const render = { kind: 'module', entry: 'widget.js', ...(owner ? { max_height: owner } : {}) };
                const board = cardBoard(render, { natural: 352, held: 16, at: 352, revision: '1' }, { h: owner });
                board.isShown = false;
                const card = await mountCard(tab, render, { board, page: { ...newDocumentShownAgain, ...shape } });
                const { harness, exchange, applied } = card;
                try {
                    const backAt = () => { harness.frame(applied()); exchange(); };
                    exchange();
                    if (!wordFirst) backAt();
                    meanwhile(harness);
                    harness.flushFrame();
                    exchange();
                    board.isShown = true;
                    board.refit({ shown: true });
                    exchange();
                    if (owner) {
                        board.place.h = 0;
                        board.refit();
                        backAt();
                    }
                    harness.flushTimers();
                    exchange();
                    if (wordFirst) backAt();
                    harness.flushFrame();
                    exchange();
                    backAt();
                    const at = `${label}, word first: ${wordFirst}, owner's height ${owner}`;
                    // The word first, what the host takes is what the document says once shown; the window back first,
                    // what it measured there before the word too, and the last is the same. Nothing from 320 px.
                    const naturals = board.accepted.map(([natural, , held]) => [natural, held]);
                    const [last, held] = taken.at(-1);
                    seen[at] = [board.accepted.some(([, window]) => window === 320), wordFirst ? naturals : naturals.slice(-1),
                        applied(), board.memory.natural, board.memory.held, harness.overflowState().html.value];
                    wanted[at] = [false, wordFirst ? taken : taken.slice(-1), Math.min(owner || 8192, last), last, held,
                        held || last >= (owner || 8192) ? '' : 'hidden'];
                } finally {
                    await card.stop();
                }
            }
        }
        assert.deepEqual(byCase(seen), byCase(wanted));
    });
});

// Show all, or the owner's height cleared in another window: the owner's choice the next two cases lift.
const lifts = [['Show all', { expanded: true }], ['the owner\'s height cleared in another window', { h: 0 }]];

// Lifted before the document has measured anything (its module still loading), the frame is laid out at the height the
// card remembers (1273 px under an owner's 560 px), which the host names with the new bounds, so what the document then
// draws (900 px) is followed. Unnamed, the reporter took 1273 px for another window and stayed silent for good, the
// frame 373 px too tall.
test('new bounds name the height the host lays the frame out at, followed by a document not measured yet', async () => {
    await withWidgetHost(async (tab) => {
        for (const [label, lift] of lifts) {
            const render = { kind: 'module', entry: 'widget.js' };
            const board = cardBoard(render, { natural: 1273, held: 0, at: 1273, revision: '1' }, { h: 560 });
            // Its root still empty between 8 px margins: nothing drawn, nothing measured.
            const card = await mountCard(tab, render, { board, page: { ...boardList, initialHeight: 0 } });
            const { harness, exchange, applied } = card;
            const naturals = () => board.accepted.map(([natural]) => natural);
            try {
                assert.equal(applied(), 560, `${label}: the owner's height`);
                exchange();
                Object.assign(board.place, lift);
                board.refit();
                exchange();
                assert.equal(applied(), 1273, `${label}: laid out at the height the card remembers`);
                harness.frame(1273);
                harness.resize(884);
                exchange();
                assert.deepEqual(naturals(), [900], label);
                harness.frame(applied());
                exchange();
                // It fits there and says so once more (its own height).
                assert.deepEqual([applied(), naturals()], [900, [900, 900]], `${label}: the frame follows what it drew`);
            } finally {
                await card.stop();
            }
        }
    });
});

// New bounds that cross a report on its way: the host names the height they lay out, then takes the report and answers
// it at the height it asked, which no word names. Waiting only for the height named, the reporter took that answer for
// the window of a page hiding the frame and said nothing more: the frame stood at 700 px under an 800 px list.
test('new bounds that cross a report on its way are followed where the host answers it', async () => {
    await withWidgetHost(async (tab) => {
        for (const [label, lift] of lifts) {
            const render = { kind: 'module', entry: 'widget.js' };
            const board = cardBoard(render, { natural: 600, held: 0, at: 560, revision: '1' }, { h: 560 });
            // A list between 8 px margins, 600 px in all, scrolling in the 560 px the owner gave it.
            const card = await mountCard(tab, render, { board, page: { ...boardList, initialHeight: 584 } });
            const { harness, exchange, applied } = card;
            try {
                harness.flushFrame();
                exchange();
                const state = () => [applied(), board.memory.natural];
                assert.deepEqual(state(), [560, 600], `${label}: measured and taken`);
                // Rows arrive (700 px) and are reported; before the report reaches the host, the bounds change.
                harness.resize(684);
                Object.assign(board.place, lift);
                board.refit();
                assert.equal(applied(), 600, `${label}: laid out at the height the card remembers`);
                exchange();
                assert.deepEqual(state(), [700, 700], `${label}: the report taken after the word`);
                harness.frame(applied());
                harness.resize(784);
                exchange();
                assert.deepEqual(state(), [800, 800], `${label}: more rows followed`);
            } finally {
                await card.stop();
            }
        }
    });
});

// A frame Widgets leaves is heard while the page disposes of it, before it acknowledges, at the height its host applied:
// a follower's stop on its way is the card's (dropped as heard while hidden, the next document grew 368 -> 384; what it
// then does is the next case's). What the frame says of the window its hidden page leaves it (a report, a stop at
// another height) is not taken.
test('a stop on its way when Widgets is left is taken while its frame is disposed, nothing said of another window', async () => {
    await withWidgetHost(async (tab) => {
        const render = { kind: 'module', entry: 'widget.js' };
        const board = cardBoard(render);
        const card = await mountCard(tab, render, { board, page: boardFollower });
        try {
            // The host takes each report and gives the frame its height: 320 -> 336 -> 352, where the follower stops.
            for (let round = 0; round < 2; round += 1) {
                card.exchange();
                card.harness.frame(card.applied());
                card.harness.flushFrame();
            }
            assert.deepEqual(card.harness.messages.map((item) => [item.height, item.held]),
                [[336, undefined], [352, undefined], [352, 16]]);
            assert.deepEqual([card.applied(), board.memory.natural, board.memory.held], [352, 352, 0]);
            board.isShown = false;
            const stopped = card.dispose();
            card.own.send({ type: 'ouro-widget-resize', window: 320, height: 336 });
            card.own.send({ type: 'ouro-widget-resize', window: 320, height: 320, held: 16 });
            assert.deepEqual([board.memory.natural, board.memory.held], [352, 0], 'what it measured elsewhere is not taken');
            card.exchange();
            card.own.send({ type: 'ouro-widget-disposed' });
            await stopped;
            assert.deepEqual([board.memory.natural, board.memory.held], [352, 16], 'the stop at the height it was given');
        } finally {
            await card.stop();
        }
    });
});

// An Auto card's frame is stopped whenever Widgets is left and mounted again on return. A follower (320 -> 336 -> 352,
// stop), 110vh (352 -> 388, stop) or 100vh + 1 px (321 -> 322, stop) is left after any step, its page hiding it first
// in a window smaller by the zoom (110 %), visit after visit: its next document goes on from the request its card
// keeps, so no visit gives it more than a still board does and a whole one ends standing there, scrolling (started
// over, it grew a step a visit; carried only for the same extra, 110vh did still). Paired: fixed content (500 px)
// stands at its height on every visit; content grown while Widgets was away (600 px) is followed whole. The limit
// (docs/WIDGET_HOST_PROTOCOL.md, Size): content asking exactly the extra carried (368 px, unmeasured between) stands at
// 352 px, scrolling, until its height changes again.
test('a growth left at any step, visit after visit, goes on and stops where it would have', async () => {
    await withWidgetHost(async (tab) => {
        const render = { kind: 'module', entry: 'widget.js' };
        const list = (height) => ({ ...boardList, initialHeight: height - 16 });
        // One visit of `steps` steps (what the frame said reaches the host; the frame gets the height the host gives
        // it; its next animation frame), then Widgets left: the most the frame was given, and whether it scrolled.
        const visit = async (board, page, steps, beforeStep = () => {}) => {
            const card = await mountCard(tab, render, { board, page });
            const { harness, exchange } = card;
            let most = card.applied();
            try {
                const step = [exchange, () => harness.frame(card.applied()), () => harness.flushFrame()];
                for (let at = 0; at < steps; at += 1) {
                    beforeStep(at, harness);
                    step[at % 3]();
                    most = Math.max(most, card.applied());
                }
                const scrolls = harness.overflowState().html.value === '';
                board.isShown = false;
                harness.frame(Math.round(card.applied() / 1.1), { timers: true });
                const stopped = card.dispose();
                harness.dispose();
                exchange();
                card.own.send({ type: 'ouro-widget-disposed' });
                await stopped;
                board.isShown = true;
                return { most: Math.max(most, card.applied()), scrolls };
            } finally {
                await card.stop();
            }
        };
        const kept = (board) => [board.memory?.natural ?? null, board.memory?.held ?? null];
        const seen = {};
        const wanted = {};
        // Leave after the host accepts the last look but before the child sees its new height.
        for (const steps of [7, 18]) {
            const board = cardBoard(render);
            let running = [scriptMotion()];
            const fading = { ...boardFollower, animations: () => running };
            const first = await visit(board, fading, steps, at => { if (at === 4) running = []; });
            const back = await visit(board, boardFollower, 18);
            assert.deepEqual([first.most, back.most, ...kept(board), back.scrolls], [368, 368, 368, 16, true],
                `the single step after a fade survives leaving after ${steps} steps`);
        }
        // The end may also arrive after the stop. Leave as soon as the parent accepts that last height.
        for (const steps of [10, 18]) {
            const board = cardBoard(render);
            const panel = {};
            const first = await visit(board, boardFollower, steps, (at, frame) => {
                if (at === 0) transitionCue(frame, panel, 'transitionstart');
                if (at === 7) transitionCue(frame, panel, 'transitionend');
            });
            const back = await visit(board, boardFollower, 18);
            assert.deepEqual([first.most, back.most, ...kept(board), back.scrolls], [368, 368, 368, 16, true],
                `the last height after a delayed transition end survives leaving after ${steps} steps`);
        }
        // A follower that writes itself anew at each answer gets that one step too, never one a visit; left before its
        // look is asked (from step 3 on: its next document stops on the echo carried), it stands at the stop kept.
        for (const [steps, stop] of [[2, 368], [3, 352], [11, 352], [12, 368]]) {
            const board = cardBoard(render);
            const rewrites = (at, frame) => { if (at % 3 === 2) { frame.mutate(); frame.pass(30); } };
            const most = [];
            for (let left = 0; left < 4; left += 1) most.push((await visit(board, boardFollower, steps, rewrites)).most);
            const whole = await visit(board, boardFollower, 18, rewrites);
            assert.deepEqual([Math.max(...most, whole.most), ...kept(board), whole.scrolls], [stop, stop, 16, true],
                `a follower written anew at each answer, left after ${steps} steps`);
        }
        const grower = { ...boardPage, rootOf: (inner) => Math.ceil(inner * 1.1) };
        // calc(100vh + 160px) under its own 799 px max-height: 480, 640, then 799, an extra a pixel short of 160 px.
        const capped = { ...boardPage, rootOf: (inner) => Math.min(inner + 160, 799) };
        for (let steps = 0; steps <= 7; steps += 1) {
            // Four visits left after `steps` steps, then a whole one: the most any gave it, what the card keeps.
            for (const [name, page, stop] of [['a follower', boardFollower, [352, 352, 16, true]],
                ['110vh', grower, [388, 388, 39, true]], ['100vh + 1 px', { ...boardPage, rootOf: (inner) => inner + 1 },
                    [322, 322, 1, true]], ['100vh + 160 px up to 799 px', capped, [799, 799, 0, false]]]) {
                const board = cardBoard(render);
                const most = [];
                for (let left = 0; left < 4; left += 1) most.push((await visit(board, page, steps)).most);
                const whole = await visit(board, page, 18);
                seen[`${name} left after ${steps} steps`] = [Math.max(...most, whole.most), ...kept(board), whole.scrolls];
                wanted[`${name} left after ${steps} steps`] = stop;
            }
            const fixed = cardBoard(render);
            const stood = [];
            for (let left = 0; left < 4; left += 1) stood.push((await visit(fixed, list(500), steps)).most);
            seen[`500 px left after ${steps} steps`] = [...stood, ...kept(fixed)];
            wanted[`500 px left after ${steps} steps`] = [500, 500, 500, 500, 500, 0];
            const grown = cardBoard(render);
            await visit(grown, boardFollower, steps);
            seen[`600 px after a follower left after ${steps} steps`] = [(await visit(grown, list(600), 18)).most,
                ...kept(grown)];
            wanted[`600 px after a follower left after ${steps} steps`] = [600, 600, 0];
        }
        const board = cardBoard(render);
        await visit(board, boardFollower, 3);
        const card = await mountCard(tab, render, { board, page: list(368) });
        try {
            settleCard(card);
            const stands = [card.applied(), ...kept(board)];
            card.harness.resize(384);
            settleCard(card);
            seen['368 px after a follower left after 3 steps, then 400 px'] = [stands, [card.applied(), ...kept(board)]];
            wanted['368 px after a follower left after 3 steps, then 400 px'] = [[352, 352, 16], [400, 400, 0]];
        } finally {
            await card.stop();
        }
        assert.deepEqual(byCase(seen), byCase(wanted));
    });
});

// A stop taken off at the same height (its document fits there now), then a list loaded while Widgets was hidden (no
// box: nothing measured) that asks exactly that extra at that height when Widgets shows the frame again. Unsaid, or said
// and still on its way when the word showing the frame came (the host takes nothing older than that word), the stop the
// card kept made the list stand, scrolling. The document's own word is newer than the card's: the list is followed whole.
test('a stop taken off at its own height stays off, however late the card hears it', async () => {
    await withWidgetHost(async (tab) => {
        const render = { kind: 'module', entry: 'widget.js' };
        const seen = {};
        for (const late of [false, true]) {
            const board = cardBoard(render);
            const card = await mountCard(tab, render, { board, page: boardFollower });
            const { harness, exchange } = card;
            const state = () => [card.applied(), board.memory.natural, board.memory.held];
            try {
                settleCard(card, 3);
                assert.deepEqual(state(), [352, 352, 16], 'stopped');
                // 336 px of its own between the margins: 352 px, which fit the frame.
                harness.setRootOf(() => 336);
                if (!late) {
                    exchange();
                    assert.deepEqual(state(), [352, 352, 0], 'said off');
                }
                // Widgets is left (no box), the list grows to 352 px between the margins, Widgets shows the frame again.
                board.isShown = false;
                harness.hide();
                harness.setRootOf(() => 352);
                board.isShown = true;
                board.refit({ shown: true });
                exchange();
                harness.show(352);
                harness.flushFrame();
                settleCard(card, 1);
                seen[late ? 'said off late' : 'said off'] = [...state(), harness.overflowState().html.value];
            } finally {
                await card.stop();
            }
        }
        assert.deepEqual(byCase(seen), byCase({ 'said off': [368, 368, 0, 'hidden'], 'said off late': [368, 368, 0, 'hidden'] }));
    });
});

// A growth that ended where its document fits went unsaid at that same height, so the card kept the request it was
// measured for: after an echo (320 -> 480 -> 640), the echo it followed; a first growth with none (320 -> a fixed
// 480), its window. After Stop and Start the next document (an 820 px list; content of 600 px that takes 760 px once
// its window is 600) took its first measure for that request's echo and stood, scrolling, at 640 or 600 px. Said
// once where it ends, the next document is followed whole.
test('a growth that ends at the height it asked is said, so the next document does not go on from it', async () => {
    await withWidgetHost(async (tab) => {
        const render = { kind: 'module', entry: 'widget.js' };
        const seen = {};
        for (const [label, first, next] of [
            ['after an echo', { ...boardPage, rootOf: (inner) => Math.min(inner + 160, 640) }, { ...boardList, initialHeight: 804 }],
            ['a first growth', { ...boardPage, initialHeight: 480 }, { ...boardPage, rootOf: (inner) => (inner < 600 ? 600 : 760) }],
        ]) {
            const board = cardBoard(render);
            seen[label] = [];
            for (const page of [first, next]) {
                const card = await mountCard(tab, render, { board, page });
                try {
                    settleCard(card);
                    seen[label].push([card.applied(), board.memory.held, card.harness.overflowState().html.value]);
                } finally {
                    await card.stop();
                }
            }
        }
        assert.deepEqual(byCase(seen), byCase({ 'after an echo': [[640, 0, 'hidden'], [820, 0, 'hidden']],
            'a first growth': [[480, 0, 'hidden'], [760, 0, 'hidden']] }));
    });
});

// The same asked a pixel short: a 478, 479 or 480 px document, measured in its frame, grows to 480 px. From 479 px its
// request (480 px in a 479 px window) ended a pixel past that window and went unsaid, as if measured in it: the card
// kept the request, and the next document (600 px, 760 px once its window is 600) took its first measure for that
// request's echo and stood at 600 px, scrolling. Said where it ends, the card keeps that window (a pixel apart is no
// second window: no catch), and the next document says its first measure whole and is followed.
test('a growth asked a pixel short is said where it ends, and a pixel apart is no second window', async () => {
    await withWidgetHost(async (tab) => {
        const render = { kind: 'module', entry: 'widget.js' };
        const seen = {};
        const firsts = {};
        for (const height of [478, 479, 480]) {
            const board = cardBoard(render);
            const first = await mountCard(tab, render, { board, page: { ...boardPage, initialHeight: height } });
            try {
                settleCard(first);
                first.harness.setRootOf(() => 480);
                settleCard(first);
                seen[`from ${height} px`] = [first.applied(), frameRequest(board.memory).window, frameCatch(board.memory)];
            } finally {
                await first.stop();
            }
            const next = await mountCard(tab, render, { board,
                page: { ...boardPage, rootOf: (inner) => (inner < 600 ? 600 : 760) } });
            try {
                settleCard(next);
                seen[`from ${height} px`].push(next.applied(), next.harness.overflowState().html.value);
                firsts[`from ${height} px`] = next.harness.messages[0];
            } finally {
                await next.stop();
            }
        }
        assert.deepEqual(byCase(seen), byCase({ 'from 478 px': [480, 0, 480, 760, 'hidden'],
            'from 479 px': [480, 480, 0, 760, 'hidden'], 'from 480 px': [480, 0, 480, 760, 'hidden'] }));
        const whole = { type: 'ouro-widget-resize', window: 480, height: 600 };
        assert.deepEqual(firsts, { 'from 478 px': whole, 'from 479 px': whole, 'from 480 px': whole });
    });
});

// Widgets shown again, or Start: the card's new document has said nothing yet, and the page learns its new frame's content
// height, and whether that reaches the ceiling, only from it. Its first measure is said whole even where the card keeps
// just that (a list measured at that height, or at two; a stop): silent, a remounted list's frame got neither. The card
// keeps what it kept.
test('a new document says its first measure whole, whatever its card keeps', async () => {
    await withWidgetHost(async (tab) => {
        const render = { kind: 'module', entry: 'widget.js' };
        const list = { ...boardList, initialHeight: 484 };
        for (const [label, memory, page, said] of [
            ['a list measured at that height', { natural: 500, held: 0, at: 500 }, list, { height: 500 }],
            ['a list measured at two', { natural: 500, held: 0, at: 0 }, list, { height: 500 }],
            ['a stop', { natural: 352, held: 16, at: 352 }, boardFollower, { height: 352, held: 16 }],
        ]) {
            const board = cardBoard(render, { ...memory, revision: '1' });
            const card = await mountCard(tab, render, { board, page });
            try {
                card.exchange();
                assert.deepEqual(card.harness.messages, [{ type: 'ouro-widget-resize', window: said.height, ...said }], label);
                assert.deepEqual([card.frame.dataset.widgetContentHeight, card.frame.dataset.widgetFrameCapped],
                    [String(said.height), 'false'], label);
                assert.deepEqual(board.memory, { ...memory, echoed: 0, revision: '1' }, label);
            } finally {
                await card.stop();
            }
        }
    });
});

// A frame that fills its window, measured at 560 px, whose report was on its way when the owner previewed 600 px,
// arrived once the frame had 600: read as its height measured in a second window, it said the content keeps 560 px at
// any height (frameCatch), and a small drag back at 560 px cleared the owner's height. A board frame's
// report says the window it was measured in, and that window is the card's. Paired: measured at 600 px, it is a second.
test('a report on its way when its frame changes height is the card\'s at the window it was measured in', async () => {
    await withWidgetHost(async (tab) => {
        const render = { kind: 'module', entry: 'widget.js' };
        const board = cardBoard(render, { natural: 560, held: 0, at: 560, revision: '1' });
        const fill = { wholeDocument: true, followsViewport: true, paddingBottom: 0, borderBottom: 0 };
        const card = await mountCard(tab, render, { board, page: fill });
        try {
            // Its new document says its first measure whole: 560 px at 560 px, as the card keeps it.
            assert.deepEqual(card.harness.messages, [{ type: 'ouro-widget-resize', window: 560, height: 560 }]);
            const onItsWay = { type: 'ouro-widget-resize', window: 560, height: 560 };
            board.place.h = 600;
            board.refit();
            assert.equal(card.applied(), 600, 'the owner previews 600 px');
            card.own.send(onItsWay);
            board.place.h = 0;
            board.refit();
            const memory = () => [card.applied(), board.memory.natural, board.memory.at, frameCatch(board.memory)];
            assert.deepEqual(memory(), [560, 560, 560, 0], 'one window: nothing said of any other');
            card.own.send({ ...onItsWay, window: 600 });
            assert.deepEqual(memory(), [560, 560, 0, 560], 'measured again at 600 px: its own height');
        } finally {
            await card.stop();
        }
    });
});

// The fill widget at an owner's 560 px: 600 px previewed and cancelled (Escape) while the frame's report from 600 px is
// on its way, delivered before or after the cancel. One height said in one window is no catch (a filler says one at
// every height): ArrowDown at 560 px gives 600 px, where a catch of 600 px cleared the owner's height. Paired: a 500 px
// list, measured at both heights, is caught.
test('one height said in one window is no catch, whichever side of a cancelled preview it lands', async () => {
    await withWidgetHost(async (tab) => {
        const render = { kind: 'module', entry: 'widget.js' };
        const seen = {};
        for (const late of [false, true]) {
            const board = cardBoard(render, null, { h: 560 });
            const card = await mountCard(tab, render, { board });
            try {
                card.own.send({ type: 'ouro-widget-resize', window: 560, height: 560 });
                board.place.h = 600;
                board.refit();
                const preview = { type: 'ouro-widget-resize', window: 600, height: 600 };
                if (!late) card.own.send(preview);
                board.place.h = 560;
                board.refit();
                if (late) card.own.send(preview);
                const caught = frameCatch(board.memory);
                seen[`a filler, its report ${late ? 'after' : 'before'} Escape`] =
                    [card.applied(), caught, draggedWidgetHeight(card.applied(), WIDGET_HEIGHT_KEY_STEP, caught)];
            } finally {
                await card.stop();
            }
        }
        const board = cardBoard(render, null, { h: 560 });
        const card = await mountCard(tab, render, { board, page: { ...boardPage, initialHeight: 500 } });
        try {
            for (const h of [600, 560]) {
                card.exchange();
                board.place.h = h;
                board.refit();
                card.harness.frame(h);
            }
            card.exchange();
            seen['a 500 px list'] = [card.applied(), frameCatch(board.memory)];
        } finally {
            await card.stop();
        }
        assert.deepEqual(byCase(seen), byCase({ 'a filler, its report before Escape': [560, 0, 600],
            'a filler, its report after Escape': [560, 0, 600], 'a 500 px list': [560, 500] }));
    });
});

test('a module that draws before its entry returns, which returns while its page hides it, is reported when shown', () => {
    // A delayed entry: its root is drawn and measured (no report: the entry has not run), then the page is left.
    const harness = resizeHarness({ wholeDocument: true, maxHeight: 8192, entryRan: false, initialHeight: 400 });
    harness.documentListeners.get('transitionend')();
    harness.flushTimers();
    assert.deepEqual(harness.messages, []);
    harness.hide();
    harness.entryRan();
    assert.deepEqual(harness.messages, [], 'no box: nothing yet');
    harness.show(768);
    harness.viewport({ floor: WIDGET_FRAME_DEFAULT_HEIGHT, ceiling: 8192 });
    harness.flushTimers();
    assert.equal(harness.messages.length, 1, JSON.stringify(harness.messages));
    assert.ok(harness.messages[0].height >= 400, JSON.stringify(harness.messages));
    assert.equal(harness.overflowState().html.value, 'hidden', 'it fits: its document does not scroll');
});

test('an animation frame delivered after the page hid a board frame reads nothing, and showing it measures', () => {
    let boxTop = 40;
    const harness = resizeHarness({ wholeDocument: true, maxHeight: 8192, placed: [{ top: () => boxTop, height: 20 }] });
    harness.flushFrame();
    const shown = harness.messages.length;
    boxTop = 1400;
    harness.documentListeners.get('transitionend')();
    harness.hide();
    const reads = harness.geometryReads();
    harness.flushFrame();
    assert.equal(harness.geometryReads(), reads, 'no box: nothing is measured');
    assert.equal(harness.messages.length, shown);
    harness.show(768);
    harness.viewport({ floor: WIDGET_FRAME_DEFAULT_HEIGHT, ceiling: 8192 });
    harness.flushFrame();
    assert.equal(harness.messages.length, shown + 1);
    assert.ok(harness.messages.at(-1).height >= 1420, JSON.stringify(harness.messages));
});

test('new bounds end a hold, and a fresh start measures only once the frame has the height it was given', () => {
    const heights = (harness) => harness.messages.map((item) => item.height);
    const follower = { floor: 0, wholeDocument: true, followsViewport: true, paddingBottom: 0, borderBottom: 0,
        bodyTop: 8, marginBottom: 8, maxHeight: 8192, innerHeight: 320 };
    const harness = resizeHarness(follower);
    settleBoard(harness, 0, 8);
    assert.deepEqual(heights(harness), [336, 352, 352]);
    // Natural height / Reset: the host forgets the fit and takes the frame back to the loading height. Until the window
    // has that height the reporter stays quiet (the window it has now is not the one it was given).
    harness.viewport({ floor: 0, ceiling: 8192, frame: 320, fit: 1 });
    harness.flushFrame();
    assert.deepEqual(heights(harness), [336, 352, 352], 'no report from the old window');
    harness.frame(320);
    settleBoard(harness, 0, 6);
    assert.deepEqual(heights(harness).slice(3), [336, 352, 352], 'the same stop from the same start, no drift');
    assert.equal(harness.messages.at(-1).held, 16);
    // The same bounds again (Widgets shows a frame it kept running) measure anew and keep the stop.
    const stopped = harness.messages.length;
    harness.viewport({ floor: 0, ceiling: 8192 });
    settleBoard(harness, 0, 4);
    assert.equal(harness.messages.length, stopped, 'the stop stands');
    // A newer change of bounds supersedes the wait: nothing stays stuck waiting for a height that will never come.
    harness.viewport({ floor: 0, ceiling: 8192, frame: 320, fit: 2 });
    harness.viewport({ floor: 0, ceiling: 400 });
    harness.frame(400);
    harness.flushFrame();
    assert.equal(heights(harness).at(-1), 416, 'measured at the frame it was given');
    // New bounds forget the windows the frame was given before them, which would pass its first echo by: stopped at
    // 352 px, the owner's 336 px, then Show all, the frame back at 352 px. It stops two echoes on from 336 px, as a
    // still board stops it.
    const owned = resizeHarness(follower);
    settleBoard(owned, 0, 8);
    owned.viewport({ floor: 0, ceiling: 336 });
    owned.frame(336);
    owned.viewport({ floor: 0, ceiling: 8192 });
    settleBoard(owned, 0, 6);
    assert.deepEqual(owned.messages.slice(3).map((item) => [item.height, item.held]),
        [[368, undefined], [352, undefined], [368, undefined], [368, 16]]);
});

test('an ordinary root that grows in the same step as Show all is reported whole', () => {
    // 240 px of content under the owner's 120 px, released; it grows to 360 px exactly as Show all lifts the cap and the
    // frame takes the last natural 240 px: the reporter has no state to hold it back.
    const harness = resizeHarness({ floor: 0, maxHeight: 120, wholeDocument: true, innerHeight: 120, initialHeight: 240,
        paddingBottom: 0, borderBottom: 0 });
    assert.deepEqual(harness.messages.map((item) => item.height), [240]);
    harness.notify(360);
    harness.viewport({ floor: 0, ceiling: 8192 });
    harness.frame(240);
    assert.deepEqual(harness.messages.map((item) => item.height), [240, 360]);
});

test('growth that keeps changing is never held: rows arriving between looks, an honest grow on the echo', () => {
    const ordinary = { floor: 0, wholeDocument: true, paddingBottom: 0, borderBottom: 0, bodyTop: 0, marginBottom: 0, maxHeight: 8192 };
    // Rows arriving every frame: the frame answers, and more arrives before the second look at the same height.
    const stream = resizeHarness({ ...ordinary, innerHeight: 100, initialHeight: 100 });
    let rows = 100;
    for (let round = 0; round < 12; round += 1) {
        const asked = stream.messages.at(-1)?.height ?? 100;
        rows += 20;
        stream.notify(rows);
        stream.frame(asked);
        rows += 20;
        stream.notify(rows);
        stream.flushFrame();
    }
    assert.equal(stream.messages.every((item) => item.held === undefined), true, 'a stream is not stopped');
    assert.equal(stream.overflowState().html.value, 'hidden');
    stream.frame(rows);
    stream.flushFrame();
    assert.equal(stream.messages.at(-1).height, rows);
    // Rows that also arrive before the frame answers (a look at the old height asking another): new content, so the
    // next echo starts the count over, though each echo finds as many more rows as the one before.
    const early = resizeHarness({ ...ordinary, innerHeight: 100, initialHeight: 100 });
    let more = 100;
    for (let round = 0; round < 12; round += 1) {
        early.resize(more += 20);
        const asked = early.messages.at(-1).height;
        early.notify(more += 20);
        early.frame(asked);
        early.flushFrame();
    }
    assert.equal(early.messages.every((item) => item.held === undefined), true, 'rows before the answer: not stopped');
    assert.equal(early.messages.at(-1).height, more);
    // A skeleton that becomes 500 px exactly when the frame answers its first report: grown once, whole, not stopped
    // (said once more where the frame fits it).
    const skeleton = resizeHarness({ ...ordinary, innerHeight: 320, initialHeight: 116 });
    assert.deepEqual(skeleton.messages.map((item) => item.height), [116]);
    skeleton.notify(500);
    skeleton.frame(116);
    skeleton.flushFrame();
    skeleton.frame(500);
    skeleton.flushFrame();
    assert.deepEqual(skeleton.messages.map((item) => [item.window, item.height, item.held]),
        [[320, 116, undefined], [116, 500, undefined], [500, 500, undefined]]);
});

test('ordinary growth in steps and a root that follows half of its frame both settle on their height', () => {
    // An ordinary root grown to exactly its frame (8 px margins) twice running: counted whole both times, each height
    // said once more where the frame fits it.
    const ordinary = resizeHarness({ floor: 0, wholeDocument: true, innerHeight: 216, initialHeight: 216,
        paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8 });
    ordinary.frame(232);
    ordinary.resize(232);
    for (const [content, frame] of [[300, 248], [400, 316], [401, 416]]) {
        ordinary.frame(frame);
        ordinary.resize(content);
    }
    assert.deepEqual(ordinary.messages.map((item) => [item.window, item.height]), [[216, 232], [232, 232], [232, 248],
        [248, 248], [248, 316], [316, 316], [316, 416], [416, 416], [416, 417]]);
    // inner/2 + 50 px between 8 px margins rests at 132 px (133 with whole pixels).
    const half = resizeHarness({ floor: 0, wholeDocument: true, innerHeight: 320, rootOf: (inner) => inner / 2 + 50,
        paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8 });
    const settled = settleBoard(half, 0, 12);
    assert.ok(Math.abs(settled.at(-1) - 132) <= 1, `${settled}`);
});

test('a board body as tall as the frame by its own height or min-height (100vh) counts what it holds', () => {
    // A 100vh body (min-height or height) at a 320 px frame holding 40 px between 8 px margins: 56 px of document.
    const imposed = resizeHarness({ floor: 0, wholeDocument: true, innerHeight: 320, imposedFollowsViewport: true,
        initialHeight: 40, paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8,
        bodyInline: { 'min-height': '100vh' } });
    assert.deepEqual(imposed.messages.map((item) => item.height), [56]);
    // Measured as it is laid out: the body's style attribute holds the author's declaration and the reporter's
    // overflow, the only property it writes (on the root element and the body, once each).
    assert.equal(imposed.bodyAttribute(), 'min-height: 100vh; overflow-y: hidden !important;');
    assert.deepEqual(imposed.styleWrites, { set: 2, remove: 0 });
    // Stable there: at its own 56 px the 100vh body is again as tall as the frame, and still 56 px of document (said
    // once more from that window: its own height).
    imposed.frame(56);
    imposed.resize(40);
    assert.deepEqual(imposed.messages.map((item) => [item.window, item.height]), [[320, 56], [56, 56]]);
    // Content that outgrows the 100vh body still grows the frame (the body no longer holds it).
    imposed.resize(400);
    assert.deepEqual(imposed.messages.map((item) => item.height), [56, 56, 416]);
    // An author's !important declarations come back with their priority and order, and a body with no style attribute
    // at all keeps having none.
    imposed.authorAttribute('height: 100vh !important; color: red;');
    imposed.resize(300);
    assert.equal(imposed.bodyAttribute(), 'height: 100vh !important; color: red;');
    imposed.authorAttribute(null);
    imposed.resize(200);
    assert.equal(imposed.bodyAttribute(), null);
});

test('a box placed against an authored 500 px body counts where it is drawn, not where a 20 px root ends', () => {
    // body{height:500px;position:relative;margin:0} #root{height:20px} with a control placed at the body's bottom
    // (480 px down, 20 px tall): the document ends at the control, 500 px.
    const page = { floor: 0, wholeDocument: true, innerHeight: 320, imposedBodyHeight: 500, initialHeight: 20,
        paddingBottom: 0, borderBottom: 0 };
    const anchored = resizeHarness({ ...page, placed: [{ top: 480, height: 20 }] });
    assert.deepEqual(anchored.messages.map((item) => item.height), [500]);
    assert.deepEqual(anchored.styleWrites, { set: 2, remove: 0 }, 'nothing but overflow is written to measure it');
    // Its negative control: with nothing placed in it the same body holds its 20 px root; its own 500 px are not content.
    assert.deepEqual(resizeHarness(page).messages.map((item) => item.height), [20]);
    // A placed box's own placed box lies in its overflow and counts there (a panel 400 px tall below a 20 px bar).
    const nested = resizeHarness({ ...page, placed: [{ top: 0, height: 20, children: [{ top: 20, height: 400 }] }] });
    assert.deepEqual(nested.messages.map((item) => item.height), [420]);
    // A body with no height of its own: a box placed against it below the root counts too (8 px margins around).
    const unsized = resizeHarness({ floor: 0, wholeDocument: true, initialHeight: 20, paddingBottom: 0, borderBottom: 0,
        bodyTop: 8, marginBottom: 8, placed: [{ top: 108, height: 300 }] });
    assert.deepEqual(unsized.messages.map((item) => item.height), [416]);
});

test('what a board document places at its frame\'s bottom follows the frame, and margins outside it stop the growth', () => {
    // A 100vh body (no margins) with a 20 px bar placed at its bottom: the bar ends where the frame ends, so the
    // document rests at the frame it has, measured again whenever the frame resizes.
    const flush = resizeHarness({ floor: 0, wholeDocument: true, innerHeight: 320, imposedFollowsViewport: true,
        initialHeight: 40, paddingBottom: 0, borderBottom: 0, placed: [{ top: (inner) => inner - 20, height: 20 }] });
    assert.deepEqual(settleBoard(flush, 0), [320]);
    // The default 8 px margins outside the body put the bar 8 px below the frame, with 8 px under it: growing cannot
    // reach it, so after two equal asks the frame stops and the document scrolls, the bar reachable.
    const margined = resizeHarness({ floor: 0, wholeDocument: true, maxHeight: 8192, innerHeight: 320,
        imposedFollowsViewport: true, initialHeight: 40, paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8,
        placed: [{ top: (inner) => 8 + inner - 20, height: 20 }] });
    const climbed = settleBoard(margined, 0, 12);
    assert.deepEqual(climbed.slice(0, 3), [336, 352, 352]);
    assert.equal(climbed.length, 3);
    assert.equal(margined.messages.at(-1).held, 16);
    assert.equal(margined.overflowState().html.value, '', 'stopped: it scrolls');
    // Only a board frame listens for its frame's resize, until it is disposed.
    assert.equal(margined.listeners.has('resize'), true);
    // and for what changes it with no change to the root's size: a transition or an animation ending, a loaded image.
    assert.deepEqual([...margined.documentListeners.keys()].sort(), ['animationend', 'focusin', 'focusout', 'load', 'loadedmetadata', 'pointerout', 'pointerover',
        'transitioncancel', 'transitionend', 'transitionstart', 'visibilitychange']);
    margined.dispose();
    assert.equal(margined.listeners.has('resize'), false);
    assert.equal(margined.documentListeners.size, 0);
    assert.equal(resizeHarness().listeners.has('resize'), false);
    assert.equal(resizeHarness().documentListeners.size, 0);
});

test('an ordinary board body that happens to be as tall as the frame keeps its margins', () => {
    // Content grown to exactly the frame (216 px of root under a 216 px frame, 8 px margins): 232 px, its bottom
    // margin and the content's last 8 px included, not the frame's own 216.
    const fits = resizeHarness({ floor: 0, wholeDocument: true, innerHeight: 216, initialHeight: 216,
        paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8 });
    assert.deepEqual(fits.messages.map((item) => item.height), [232]);
    // A frame in a message keeps its measure (the root's box) for the same documents.
    assert.deepEqual(resizeHarness({ floor: 320, innerHeight: 216, initialHeight: 216, paddingBottom: 0, borderBottom: 0,
        bodyTop: 8, marginBottom: 8 }).messages.map((item) => item.height), [216]);
});

test('a board document released at its ceiling is measured with its scrollbar hidden once it might fit', () => {
    // body margin 20px 8px 0 over a 210 px paragraph with 16 px margins, which collapse through the body while its
    // overflow is released: 262 px hidden, 230 px measured released. The owner's 240 px releases it at once.
    const harness = resizeHarness({ floor: 0, maxHeight: 240, wholeDocument: true, initialHeight: 210, bodyTop: 20,
        paddingBottom: 0, borderBottom: 0, childMargins: 32, marginsCollapseWhenReleased: true });
    assert.deepEqual(harness.messages.map((item) => item.height), [262]);
    assert.equal(harness.overflowState().html.value, '');
    // Show all: the released document looks short enough, so it is measured hidden, where it is 262 px: no new
    // (shorter) height, and the frame, already at 262 px, keeps the paragraph's last margin.
    harness.viewport({ floor: 0, ceiling: 8192 });
    assert.equal(harness.overflowState().html.value, 'hidden');
    assert.deepEqual(harness.messages.map((item) => item.height), [262]);
    // Back: released again without a report.
    harness.viewport({ floor: 0, ceiling: 240 });
    assert.equal(harness.overflowState().html.value, '');
    assert.deepEqual(harness.messages.map((item) => item.height), [262]);
    // Paired shrink while released: 150 px of paragraph is 202 px hidden (170 released), reported hidden.
    harness.resize(150);
    assert.equal(harness.overflowState().html.value, 'hidden');
    assert.deepEqual(harness.messages.map((item) => item.height), [262, 202]);
    // And growing past the ceiling again releases it, with the hidden measure reported.
    harness.resize(400);
    assert.equal(harness.overflowState().html.value, '');
    assert.deepEqual(harness.messages.map((item) => item.height), [262, 202, 452]);
});

test('a board frame keeps its loading height until something is drawn, however short, and shrinks back after', () => {
    const page = { floor: 0, maxHeight: 8192, wholeDocument: true, paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8 };
    // An empty document (a classic entry that has not drawn yet, or never will) measures 16 px of margins: not a report.
    const empty = resizeHarness({ ...page, initialHeight: 0 });
    assert.deepEqual(empty.messages, []);
    empty.resize(0);
    assert.deepEqual(empty.messages, []);
    // What it draws later is reported as it appears.
    empty.resize(180);
    assert.deepEqual(empty.messages.map((item) => item.height), [196]);
    // Once drawn, a document may empty out again and is measured as such.
    empty.resize(0);
    assert.deepEqual(empty.messages.map((item) => item.height), [196, 16]);
    // A box placed against the body with nothing in the root counts as drawn.
    const placed = resizeHarness({ ...page, initialHeight: 0, placed: [{ top: 10, height: 30 }] });
    assert.deepEqual(placed.messages.map((item) => item.height), [48]);
});

test('a board frame reports nothing before the module\'s entry has run; a frame in a message reports at once', () => {
    // The host's empty page before the entry: 0 px of root between 8 px margins measures 16 px, and is not the widget.
    const page = { floor: 0, maxHeight: 8192, initialHeight: 0, paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8 };
    const board = resizeHarness({ ...page, wholeDocument: true, entryRan: false });
    board.resize(0);
    board.viewport({ floor: 0, ceiling: 600 });
    assert.deepEqual(board.messages, [], 'the frame keeps its loading height');
    // Until then its document scrolls in that height: what a module draws before its top-level await ends is reachable.
    board.resize(900);
    assert.deepEqual(board.messages, []);
    assert.deepEqual(board.overflowState(), { html: { value: '', priority: '' }, body: { value: '', priority: '' } });
    assert.deepEqual(board.styleWrites, { set: 0, remove: 0 });
    // The entry drew 300 px synchronously, then the host's mark: measured from there on, its scrollbar hidden as it fits.
    board.notify(300);
    board.entryRan();
    assert.deepEqual(board.messages.map((item) => item.height), [316]);
    assert.equal(board.overflowState().html.value, 'hidden');
    board.entryRan();
    board.resize(120);
    assert.deepEqual(board.messages.map((item) => item.height), [316, 136], 'genuinely short content shrinks it after');
    // A frame in a message (320 px floor) reports from the start, mark or not.
    const message = resizeHarness({ ...page, floor: 320, initialHeight: 40, entryRan: false });
    assert.deepEqual(message.messages.map((item) => item.height), [40]);
});

// A card's memory of its frame's reports (widgets.js `frameNatural`, which frameFitAfter writes at each report) and the
// catch the bottom edge takes from it (frameCatch): a content height is the content's own once said in two windows (an
// Auto list at an owner's 560 px, then 760 px; or remounted there), and then at every height. One height said in one
// window is none, at any height: a filler says one in every window. New content, a stop and nothing known start over.
test('a content height said in two windows is caught at every height; one window, new content or a stop is not', () => {
    const caught = (reports) => frameCatch(reports.reduce((known, [natural, at, held = 0]) => frameFitAfter(known,
        { natural, held, at, revision: '1' }), null));
    assert.equal(caught([[900, 560], [900, 760]]), 900, 'said in two windows');
    assert.equal(caught([[900, 560], [900, 760], [900, 760], [900, 560]]), 900, 'said again anywhere');
    assert.equal(caught([[900, 560]]), 0, 'said in one window');
    assert.equal(caught([[900, 560], [900, 561]]), 0, 'a pixel apart is the same window');
    assert.equal(caught([[900, 560], [900, 760], [950, 760]]), 0, 'new content: said in one window again');
    assert.equal(caught([[900, 560], [900, 760], [900, 760, 16]]), 0, 'a stop: no catch');
    assert.equal(caught([[900, 560], [900, 760], [900, 760, 16], [900, 760]]), 0, 'after a stop');
    assert.equal(frameCatch(null), 0, 'nothing known yet');
});

test('what the Widgets page says of a failure is its own phrase around the reason; a widget\'s name and kind are never asked for', async (t) => {
    const page = overlayPage(t);
    const mount = page.doc.createElement('div');
    await mountTabInto(mount, { skill: 'quill', render: { kind: 'quill-board' } });
    page.read(mount);
    assert.equal(mount.textContent, 'Widget render kind quill-board is not supported yet.');
    assert.deepEqual(page.asked(), ['Widget render kind <1></1> is not supported yet.']);
    const source = readFileSync(new URL('../modules/widgets.js', import.meta.url), 'utf8');
    for (const words of ['Failed to load widgets: {error}', 'widget failed: {error}', 'The card was not removed: {error}', 'Chat visibility was not saved: {error}']) {
        assert.ok(source.includes(`fmt('${words}'`), words);
    }
    // A body that scrolls is named after its widget (bindScrollFade): marked first, as the title in its head is.
    assert.match(source, /mount\.setAttribute\('data-i18n-skip-attrs', ''\);[^\n]*\n\s*const disposeFade = bindScrollFade\(mount, \{ region: tab\.title/);
});
