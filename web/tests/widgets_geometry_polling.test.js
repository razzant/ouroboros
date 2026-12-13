import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
    WIDGET_BOARD_FRAME_BORDER_RESERVE,
    WIDGET_FRAME_BORDER_RESERVE,
    WIDGET_FRAME_DEFAULT_HEIGHT,
    WIDGET_FRAME_MAX_HEIGHT,
    frameFitAfter,
} from '../modules/widgets.js';
import {
    moduleResizeScript,
} from '../modules/widget_frame.js';
import { boardFrameGeometry, mountModuleWidget } from '../modules/widget_module.js';
import { installCardDom } from './helpers/card_dom.js';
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
    // and geometry); unset, the frame's first window. `script`: the reporter as a host baked it into a frame's document.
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
    // The reporter's timers (window.setTimeout), run only when a case says so, as a frame out of view sees them.
    let timerId = 0;
    const timers = new Map();
    const timerDelays = [];
    const flushTimers = () => {
        const pending = [...timers.values()];
        timers.clear();
        pending.forEach((callback) => callback());
    };
    // The reporter owns overflow-y and writes nothing else: any other declaration it set would fail here.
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
            },
            removeProperty(name) {
                assert.equal(name, 'overflow-y', `${label}: the reporter removed ${name}`);
                declarations.delete(name);
                styleWrites.remove += 1;
                sequence.push(`${label}:remove`);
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
        setTimeout(callback, delay) { timers.set(++timerId, callback); timerDelays.push(delay); return timerId; },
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
        script ?? moduleResizeScript(floor, maxHeight, borderReserve, { wholeDocument, frame: hostFrame ?? innerHeight, heldExcess }),
    )(document, window, FakeResizeObserver, getComputedStyle);
    if (entryRan) window.__ouroWidgetEntryRan?.();
    return {
        messages,
        sequence,
        overflowState,
        styleWrites,
        bodyStyle: () => Object.fromEntries(body.style.declarations),
        bodyAttribute: () => body.getAttribute('style'),
        // The author's own script changes the body's style attribute.
        authorAttribute: setAuthorAttribute,
        listeners,
        documentListeners,
        observerDisconnects: () => observerDisconnects,
        pendingFrames: () => frames.size,
        flushFrame,
        pendingTimers: () => timers.size,
        timerDelays,
        flushTimers,
        geometryReads: () => geometryReads,
        notify(height) { state.height = height; observerCallback(); },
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
    // lives in widget_module.js; the negative pin must hold across both files.
    const framedSource = ['widgets.js', 'widget_module.js']
        .map((name) => readFileSync(new URL(`../modules/${name}`, import.meta.url), 'utf8'))
        .join('\n');
    // A Widgets card bakes its board floor and ceiling; a frame in a message keeps the author's ceiling.
    assert.match(framedSource, /const resizeBridge = !autoHeight \? '' : placed\s*\? moduleResizeScript\(placed\.floor, placed\.ceiling, WIDGET_BOARD_FRAME_BORDER_RESERVE,\s*\{ wholeDocument: true, frame: placed\.height, heldExcess: board\.held\(\) \}/);
    assert.match(
        framedSource,
        /moduleResizeScript\(WIDGET_FRAME_DEFAULT_HEIGHT,\s*maxHeight,\s*WIDGET_FRAME_BORDER_RESERVE\)/,
    );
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
        // Remembered: its next document at the stop height stays there.
        const again = resizeHarness({ ...page, ...extra, innerHeight: climbed.at(-1), heldExcess: harness.messages.at(-1).held });
        assert.deepEqual(again.messages, [], `${label}: no growth on return`);
    }
    // Paired: an extra that shrinks at each echo converges and is followed to its height (inner/2 + 300 rests at 600),
    // step after step; only its last whole pixel, where the extra no longer shrinks, may be left to scroll.
    const converging = resizeHarness({ ...page, rootOf: (inner) => Math.ceil(inner / 2 + 300) });
    const settled = settleBoard(converging, 0, 16);
    assert.ok(settled.length >= 7 && Math.abs(settled.at(-1) - 600) <= 2, `${settled}`);
});

// The sidebar dragged while a follower settles: its frame's width changes between every report, its echo, the look at
// the echo, and as often as it likes while the report is on its way. An echo is the height asked in any width, and a
// look before the frame has that height, the document asking it still, answers nothing (the window a pixel's request is
// asked from, within a pixel of it, neither), so it stops where a still board stops it (an echo only in the width the
// height was asked in, or such a look ending the episode, made every step a new request: 110vh grew to its ceiling,
// 100vh + 1 px a pixel a step).
test('a follower whose frame keeps changing width stops where it stops on a still board', () => {
    for (const [label, extra, stop] of [['110vh', { rootOf: (inner) => Math.ceil(inner * 1.1) }, [352, 388, 388]],
        ['100vh between 8 px margins', { followsViewport: true, bodyTop: 8, marginBottom: 8 }, [336, 352, 352]],
        ['100vh + 1 px', { rootOf: (inner) => inner + 1 }, [321, 322, 322]]]) {
        const page = { floor: 0, maxHeight: 8192, wholeDocument: true, innerHeight: 320, innerWidth: 620, paddingBottom: 0,
            borderBottom: 0, ...extra };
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
    // placeholder removed): the document fits, so the confirmation is not given. 20 px that arrive there again are a new
    // request, not that confirmation, which taken late stopped a list that goes on loading at its next echo, a step short.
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
        [[100, undefined], [120, undefined], [140, undefined], [160, undefined]]);
    const harness = resizeHarness(page);
    // 20 px arrive while the frame answers the report: one confirmed echo asking for 20 px, then the frame fits it.
    harness.resize(120);
    harness.notify(140);
    harness.frame(120);
    harness.flushFrame();
    harness.frame(140);
    harness.flushFrame();
    // It shrinks, and as the frame answers 60 px more arrive: a new episode's first echo, followed, not held.
    harness.resize(100);
    harness.notify(160);
    harness.frame(100);
    harness.flushFrame();
    harness.frame(160);
    harness.flushFrame();
    assert.deepEqual(harness.messages.map((item) => item.height), [100, 120, 140, 100, 160]);
    assert.equal(harness.messages.every((item) => item.held === undefined), true);
    assert.equal(harness.overflowState().html.value, 'hidden');
});

// Recorded in a native WKWebView at 110 % on the return to Widgets: the card's new document shows 131 px of a list
// still loading, the frame shrinks from its old 631 px to that, the list reaches 211 px, the frame follows while the
// board's columns widen it 620 -> 626, and the list ends at 632 px. The shrink to the height asked counted as an echo,
// so the growth after it made the stop: the card stopped at 211 px (held 422). Only a frame grown to it echoes.
test('a shrink is not an echo: a list that loads while its frame follows, widened or not, is followed whole', () => {
    for (const widens of [true, false]) {
        const harness = resizeHarness({ floor: 0, wholeDocument: true, maxHeight: 8192, innerHeight: 631, innerWidth: 620,
            initialHeight: 131, paddingBottom: 0, borderBottom: 0, borderReserve: WIDGET_BOARD_FRAME_BORDER_RESERVE });
        harness.notify(211);
        harness.frame(130);
        harness.flushFrame();
        harness.notify(632);
        harness.frame(210, { width: widens ? 626 : 620 });
        harness.flushFrame();
        harness.frame(631);
        harness.flushFrame();
        assert.deepEqual(harness.messages.map((item) => item.height), [131, 211, 632], `widens: ${widens}`);
        assert.equal(harness.messages.every((item) => item.held === undefined), true, `widens: ${widens}`);
    }
});

// What the host takes of a kept frame's reports from the moment Widgets shows it again with fit number `fit`
// (widget_module.js): only those that carry that number. Nothing it reported while its page was hidden is taken.
const takenSince = (messages, from, fit) => messages.slice(from).filter((message) => (message.fit || 0) >= fit);

// Recorded on a stand board in a native WKWebView: 110 % -> 125 % while Widgets is hidden. The kept frame measures
// 638 px in the window its hidden page leaves it (436 x 444); back on the board, at the 632 px the host last gave it,
// it is 495 px wide and its document 763 px. Its window comes back before or after it hears it is shown: either way
// the host takes the height measured there, and a list that goes on loading is followed, not stopped. Paired: a frame
// the host had already given the 638 px its list measured: its return there answers nothing it asked.
test('a frame shown again is measured there, whether its window or the word comes first', () => {
    for (const before of [632, 638]) {
        for (const wordFirst of [true, false]) {
            const label = `${before} px, word first: ${wordFirst}`;
            const harness = resizeHarness({ floor: 0, wholeDocument: true, maxHeight: 8192, innerHeight: before,
                innerWidth: 620, initialHeight: before, paddingBottom: 0, borderBottom: 0,
                borderReserve: WIDGET_BOARD_FRAME_BORDER_RESERVE });
            harness.notify(638);
            harness.frame(444, { width: 436 });
            harness.notify(763);
            const shown = harness.messages.length;
            const word = () => harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: before, fit: 1 });
            if (wordFirst) word();
            harness.frame(before, { width: 495 });
            if (!wordFirst) word();
            harness.flushFrame();
            assert.deepEqual(takenSince(harness.messages, shown, 1), [{ type: 'ouro-widget-resize', height: 763, fit: 1 }],
                label);
            harness.notify(888);
            harness.frame(763);
            harness.flushFrame();
            harness.frame(888);
            harness.flushFrame();
            assert.deepEqual(takenSince(harness.messages, shown, 1).map((item) => [item.height, item.held]),
                [[763, undefined], [888, undefined]], label);
        }
    }
});

test('a frame drawn a pixel short of the height it asked for (110 %) is not a new request: nothing is armed', () => {
    const harness = resizeHarness({ floor: 0, wholeDocument: true, maxHeight: 8192, innerHeight: 320, initialHeight: 400,
        paddingBottom: 0, borderBottom: 0, borderReserve: WIDGET_BOARD_FRAME_BORDER_RESERVE });
    harness.frame(399);
    assert.equal(harness.pendingFrames(), 0, 'no confirmation scheduled');
    assert.deepEqual(harness.messages.map((item) => item.height), [400]);
    // Its followers still stop: 1 or 2 px outside a frame drawn whole ask again at every echo.
    for (const extra of [1, 2]) {
        const follower = resizeHarness({ floor: 0, wholeDocument: true, maxHeight: 8192, innerHeight: 320,
            paddingBottom: 0, borderBottom: 0, rootOf: (inner) => inner + extra });
        const climbed = settleBoard(follower, 0, 8);
        assert.deepEqual(climbed, [320 + extra, 320 + 2 * extra, 320 + 2 * extra], `+${extra}`);
        assert.equal(follower.messages.at(-1).held, extra);
    }
});

test('a frame Widgets shows again reports its height once more, unchanged too: the host took none while it was hidden', () => {
    const harness = resizeHarness({ floor: 0, wholeDocument: true, maxHeight: 8192, innerHeight: 400, initialHeight: 400,
        paddingBottom: 0, borderBottom: 0, borderReserve: WIDGET_BOARD_FRAME_BORDER_RESERVE });
    // Its content grows while its page hides it (a WebKit frame keeps a box to measure in): the report is not applied.
    harness.resize(500);
    // The same bounds without the word (an owner's refit) measure anew and say nothing new.
    harness.viewport({ floor: 0, ceiling: 8192 });
    harness.flushFrame();
    assert.deepEqual(harness.messages.map((item) => item.height), [400, 500]);
    harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 400, fit: 1 });
    harness.flushFrame();
    assert.deepEqual(harness.messages.map((item) => [item.height, item.fit]), [[400, undefined], [500, undefined], [500, 1]]);
    harness.frame(500);
    harness.flushFrame();
    assert.equal(harness.messages.length, 3);
});

// Kept running at 110 % while Widgets is hidden, a WebKit frame measures in its box divided by the page zoom (a stand
// board in a native WKWebView): a follower stopped at 352 px finds 320 px there and asks 336 px, which the host does
// not take. The stop is its window's: back at 352 px it stands again, whether its window or the word comes first, or
// the word and a look while the window is still hidden (asking nothing again from there), and it is said again when
// the card does not remember it (the host did not take its first report of it). Taken off in another window, it grew
// the card two steps at such returns; asked again from the hidden window after the word, the card shrank and grew back.
test('a stop stands again on each return from its hidden window, said again unless the card remembers it', () => {
    for (const remembers of [true, false]) {
        for (const order of ['word first', 'window first', 'a look between']) {
            const label = `${remembers ? 'remembered' : 'not taken'}, ${order}`;
            const follower = resizeHarness({ floor: 0, wholeDocument: true, followsViewport: true, paddingBottom: 0,
                borderBottom: 0, bodyTop: 8, marginBottom: 8, maxHeight: 8192, innerHeight: 320, innerWidth: 620 });
            assert.deepEqual(settleBoard(follower, 0, 8), [336, 352, 352]);
            const { held } = follower.messages.at(-1);
            let remembered = remembers;
            // Widgets shows the frame again, fit number `fit`: what the host takes from then on.
            const comeBack = (fit) => {
                const shown = follower.messages.length;
                const word = () => follower.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 352, fit,
                    ...(remembered ? { held } : {}) });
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
                const said = remembered ? [] : [{ type: 'ouro-widget-resize', height: 352, held: 16, fit: round }];
                assert.deepEqual(comeBack(round), said, `${label}, return ${round}: it stands`);
                assert.equal(follower.overflowState().html.value, '', `${label}, return ${round}: it scrolls where it stands`);
                remembered = true;
            }
            // The stop is of that extra only: a document that holds more now (it grew while hidden) is followed.
            follower.frame(320, { timers: true, width: 564 });
            follower.setRootOf(() => 500);
            assert.deepEqual(comeBack(4).map((item) => [item.height, item.held]), [[516, undefined]], label);
        }
    }
});

// Standing again, the stop makes its own height the one last asked again, not the 336 px its hidden window asked. A
// real change in its window, here to exactly those 336 px, is then reported after the stop is said again; a last-asked
// height left at 336 px hid it, and the frame stayed 16 px taller than its content.
test('a stop that stands again after its hidden window leaves no real change unsaid', () => {
    for (const wordFirst of [true, false]) {
        const follower = resizeHarness({ floor: 0, wholeDocument: true, followsViewport: true, paddingBottom: 0,
            borderBottom: 0, bodyTop: 8, marginBottom: 8, maxHeight: 8192, innerHeight: 320, innerWidth: 620 });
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
    assert.deepEqual(harness.messages, [{ type: 'ouro-widget-resize', height: 180 }]);
    // Natural height: fresh fit number 1 at the 320 px loading height. Nothing from the old window, then the report
    // at 320 and every later one carry it.
    harness.viewport({ floor: 0, ceiling: 8192, frame: 320, fit: 1 });
    harness.resize(181);
    assert.equal(harness.messages.length, 1, 'no report from the old window');
    harness.frame(320);
    harness.frame(181);
    harness.resize(381);
    assert.deepEqual(harness.messages.slice(1), [{ type: 'ouro-widget-resize', height: 181, fit: 1 },
        { type: 'ouro-widget-resize', height: 381, fit: 1 }]);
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
    // A new document of the same card remembers the stop: the same extra at the remembered height, nothing moves.
    const remounted = resizeHarness({ ...follower, innerHeight: 352, heldExcess: 16 });
    assert.deepEqual(remounted.messages, [], 'no growth, no report: the card already stands there');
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

test('a stop made while an animation runs stands until nothing moves, then looks once more and stays', () => {
    const fade = { playState: 'running', effect: { getTiming: () => ({ iterations: 1 }) } };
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
    const fade = { playState: 'running', effect: { getTiming: () => ({ iterations: 1 }) } };
    // Widgets is left with the frame kept running: its page leaves it no box (its cue finds nothing to measure in), or
    // a window smaller by the page zoom (WebKit), measured there without the stop, which is looked at in its own window.
    for (const [label, hide, show] of [
        ['no box', (harness) => harness.hide(), (harness) => harness.show(352)],
        ['a zoomed window', (harness) => harness.frame(320, { timers: true, width: 564 }),
            (harness) => harness.frame(352, { timers: true, width: 620 })],
    ]) {
        let running = [fade];
        const harness = resizeHarness({ floor: 0, wholeDocument: true, followsViewport: true, paddingBottom: 0,
            borderBottom: 0, bodyTop: 8, marginBottom: 8, maxHeight: 8192, innerHeight: 320, innerWidth: 620,
            animations: () => running });
        const heights = () => harness.messages.map((item) => item.height);
        settleBoard(harness, 0, 8);
        assert.deepEqual(heights(), [336, 352, 352], label);
        assert.equal(harness.messages.at(-1).held, 16, label);
        // The animation ends while hidden: nothing is looked at there (a report the hidden page made, it does not take).
        hide(harness);
        const left = harness.messages.length;
        running = [];
        harness.documentListeners.get('animationend')();
        harness.flushTimers();
        assert.equal(harness.messages.length, left, label);
        // Shown again below the fold (timers only), the board sends the same bounds: the stop is looked at once more, the
        // document gets the height it asks for once, asks again there and stops for good.
        show(harness);
        harness.viewport({ floor: 0, ceiling: 8192 });
        harness.flushTimers();
        for (let round = 0; round < 6; round += 1) {
            harness.frame(harness.messages.at(-1).height, { timers: true });
            harness.flushTimers();
        }
        assert.deepEqual(heights().slice(left), [368, 368], label);
        assert.equal(harness.messages.at(-1).held, 16, label);
        running = [fade];
        harness.documentListeners.get('transitionend')();
        harness.flushTimers();
        running = [];
        harness.documentListeners.get('animationend')();
        harness.flushTimers();
        assert.deepEqual(heights().slice(left), [368, 368], `${label}: for good`);
    }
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

// Widgets left and shown again after a follower's first echo, its next height asked and not yet given: the page that
// hid it answered nothing, so shown it goes on, the frame given that height before the word (the host took the report)
// or after it (said again with the word's fit). It stops where a still board stops it, no step further.
test('a follower shown again while its report is on its way stops where a still board stops it', () => {
    const page = { floor: 0, maxHeight: 8192, wholeDocument: true, innerHeight: 320, paddingBottom: 0, borderBottom: 0,
        rootOf: (inner) => Math.ceil(inner * 1.1) };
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
        assert.deepEqual(harness.messages.at(-1), { type: 'ouro-widget-resize', height: 388, held: 39, fit: 1 }, label);
        assert.equal(Math.max(...harness.messages.map((item) => item.height)), 388, `${label}: no step further`);
        assert.equal(harness.overflowState().html.value, '', `${label}: it scrolls where it stands`);
    }
});

// A stop the host did not take (its report on its way when Widgets was left, or sent before the fit it is shown with)
// is said again with the word, so the card learns it: the frame stands. One found again from the card's memory is the
// host's already: nothing is said.
test('a stop the host did not take is said again when Widgets shows the frame; one from the card\'s memory is not', () => {
    const follower = { floor: 0, wholeDocument: true, followsViewport: true, paddingBottom: 0, borderBottom: 0,
        bodyTop: 8, marginBottom: 8, maxHeight: 8192 };
    const comeBack = (harness, held) => {
        const shown = harness.messages.length;
        harness.hide();
        harness.flushTimers();
        harness.show(352);
        harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 352, fit: 1, ...(held ? { held } : {}) });
        harness.flushFrame();
        harness.flushTimers();
        return takenSince(harness.messages, shown, 1);
    };
    const stopped = resizeHarness({ ...follower, innerHeight: 320 });
    assert.deepEqual(settleBoard(stopped, 0, 8), [336, 352, 352]);
    assert.deepEqual(comeBack(stopped), [{ type: 'ouro-widget-resize', height: 352, held: 16, fit: 1 }]);
    assert.equal(stopped.overflowState().html.value, '', 'it stands and scrolls');
    const remembered = resizeHarness({ ...follower, innerHeight: 352, heldExcess: 16 });
    assert.deepEqual(comeBack(remembered, 16), []);
    assert.deepEqual(remembered.messages, [], 'nothing said: the card already stands there');
});

// Stop and Start of a card kept running while Widgets is hidden: its new document first measures in the window its
// hidden page leaves it (320 px at 110 %), and a 320 px list between 8 px margins asks there, by chance, the 16 px extra
// the card keeps at the 352 px the host gives the frame. The stop is the host's at that height: back at 352 px a
// follower stands, and a list that grows before Widgets shows it (its window back already, or not yet), or never asked
// any extra, is taken when shown, whether the window or the word comes first. Bound to the first window it measured in,
// the stop silenced the list grown after its window came back: 164 px of it lay below a frame that hid its scrollbar.
const newDocumentShownAgain = { floor: 0, wholeDocument: true, maxHeight: 8192, paddingBottom: 0, borderBottom: 0,
    bodyTop: 8, marginBottom: 8, innerHeight: 320 };
const newDocuments = [['a list that grew', { initialHeight: 320 }, (h) => h.notify(500), [516]],
    ['the same list', { initialHeight: 320 }, () => {}, [336]], ['a follower', { followsViewport: true }, () => {}, []]];
test('a new document first measured in its hidden page is measured at the height the host gives it when shown', () => {
    for (const [label, shape, meanwhile, taken] of newDocuments) {
        for (const wordFirst of [true, false]) {
            const harness = resizeHarness({ ...newDocumentShownAgain, ...shape, hostFrame: 352, heldExcess: 16 });
            if (!wordFirst) harness.frame(352);
            meanwhile(harness);
            harness.flushFrame();
            const shown = harness.messages.length;
            harness.viewport({ floor: 0, ceiling: 8192, shown: true, frame: 352, held: 16, fit: 1 });
            harness.flushTimers();
            if (wordFirst) harness.frame(352);
            harness.flushFrame();
            const heights = takenSince(harness.messages, shown, 1).map((item) => item.height);
            assert.deepEqual(heights, taken, `${label}, word first: ${wordFirst}`);
            if (taken.length) harness.frame(taken[0]);
            assert.equal(takenSince(harness.messages, shown, 1).length, taken.length, `${label}: nothing more`);
            assert.equal(harness.overflowState().html.value, taken.length ? 'hidden' : '', `${label}: whole, or scrolls`);
        }
    }
});

// The same return through the real host: mountModuleWidget bakes the card's stop with the frame's height, the frame's
// hello opens the channel, its page hides it (nothing taken), Widgets shows it again (refit) and the board's memory
// (frameFitAfter, boardFrameGeometry) keeps what the reporter baked into the document says. Only the layout and the
// channel are doubles. An owner's height at the author's ceiling (560 px), cleared in another window meanwhile, is read
// after the word and before the first measure: the host gives the frame its memory's height within the same bounds,
// which unnamed left the frame waiting for 560 px for good (164 px of the grown list below it, its scrollbar hidden).
test('the host takes a new document\'s height at the frame it gives it when Widgets shows it again', async () => {
    const dom = installCardDom();
    const prior = globalThis.fetch;
    const lease = { token: 'L'.repeat(43), base_url: `/api/widget-resources/${'L'.repeat(43)}/`, expires_in: 120, renew_after: 40 };
    globalThis.fetch = async (url) => (String(url).startsWith('/api/widgets/asset-leases')
        ? { ok: true, status: 200, json: async () => (url === '/api/widgets/asset-leases' ? lease : { ok: true }) }
        : { ok: true, status: 200, statusText: 'OK', headers: new Headers(), body: null, text: async () => '// module' });
    const tab = { key: 'clock:face', skill: 'clock', tab_id: 'face', revision: '1', generation: 'g1', ws_prefix: 'ext:clock:' };
    try {
        for (const [label, shape, meanwhile, taken] of newDocuments) {
            for (const [wordFirst, owner] of [[true, 0], [false, 0], [true, 560], [false, 560]]) {
                const render = { kind: 'module', entry: 'widget.js', ...(owner ? { max_height: owner } : {}) };
                let h = owner;
                let memory = { natural: 352, held: 16, at: 352, revision: '1' };
                const accepted = [];
                let shown = false;
                let refit = null;
                const board = { starting() {}, shown: () => shown, held: () => memory.held,
                    geometry: () => boardFrameGeometry(render, { h, natural: memory.natural }),
                    measured(natural, held = 0, at = 0) {
                        accepted.push(natural);
                        memory = frameFitAfter(memory, { natural, held, at, revision: '1' });
                    },
                    attach(next) { refit = next; return () => {}; } };
                const card = document.createElement('div');
                card.setAttribute('data-widget-key', tab.key);
                card.innerHTML = '<div data-widget-status hidden></div><div data-widget-mount></div>';
                const mount = card.querySelector('[data-widget-mount]');
                const dispose = await mountModuleWidget(mount, tab, render, null, new Set(), null, board);
                const frame = mount.querySelector('iframe');
                frame.contentWindow = { postMessage() {} };
                const own = joinFrame(frame, (event) => window.emit('message', event));
                // Disposed whatever the outcome: a mount left running keeps its lease renewal alive.
                try {
                    const script = [...frame.srcdoc.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(([, body]) => body)
                        .find((body) => body.includes('const wholeDocument'));
                    const harness = resizeHarness({ ...newDocumentShownAgain, ...shape, script });
                    let sent = 0;
                    let heard = 0;
                    const exchange = () => {
                        while (sent < harness.messages.length) own.send(harness.messages[sent++]);
                        for (; heard < own.replies.length; heard += 1) {
                            if (own.replies[heard].type === 'ouro-widget-viewport') harness.viewport(own.replies[heard]);
                        }
                    };
                    const applied = () => Number.parseInt(frame.style.getPropertyValue('--widget-frame-height'), 10);
                    const backAt = () => { harness.frame(applied()); exchange(); };
                    exchange();
                    if (!wordFirst) backAt();
                    meanwhile(harness);
                    harness.flushFrame();
                    exchange();
                    shown = true;
                    refit({ shown: true });
                    exchange();
                    if (h) {
                        h = 0;
                        refit();
                        backAt();
                    }
                    harness.flushTimers();
                    exchange();
                    if (wordFirst) backAt();
                    harness.flushFrame();
                    exchange();
                    backAt();
                    const at = `${label}, word first: ${wordFirst}, owner's height ${owner}`;
                    assert.deepEqual(accepted, taken, at);
                    assert.deepEqual([applied(), memory.natural, memory.held],
                        taken.length ? [taken[0], taken[0], 0] : [352, 352, 16], at);
                    assert.equal(harness.overflowState().html.value, taken.length ? 'hidden' : '', at);
                } finally {
                    const stopped = dispose();
                    own.send({ type: 'ouro-widget-disposed' });
                    await stopped;
                }
            }
        }
    } finally {
        globalThis.fetch = prior;
        dom.restore();
    }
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
    harness.viewport({ floor: 0, ceiling: 8192, frame: 320 });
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
    harness.viewport({ floor: 0, ceiling: 8192, frame: 320 });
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
    // A skeleton that becomes 500 px exactly when the frame answers its first report: grown once, whole, not stopped.
    const skeleton = resizeHarness({ ...ordinary, innerHeight: 320, initialHeight: 116 });
    assert.deepEqual(skeleton.messages.map((item) => item.height), [116]);
    skeleton.notify(500);
    skeleton.frame(116);
    skeleton.flushFrame();
    skeleton.frame(500);
    skeleton.flushFrame();
    assert.deepEqual(skeleton.messages.map((item) => item.height), [116, 500]);
    assert.equal(skeleton.messages.at(-1).held, undefined);
});

test('ordinary growth in steps and a root that follows half of its frame both settle on their height', () => {
    const heights = (harness) => harness.messages.map((item) => item.height);
    // An ordinary root grown to exactly its frame (8 px margins) twice running: counted whole both times.
    const ordinary = resizeHarness({ floor: 0, wholeDocument: true, innerHeight: 216, initialHeight: 216,
        paddingBottom: 0, borderBottom: 0, bodyTop: 8, marginBottom: 8 });
    ordinary.frame(232);
    ordinary.resize(232);
    for (const [content, frame] of [[300, 248], [400, 316], [401, 416]]) {
        ordinary.frame(frame);
        ordinary.resize(content);
    }
    assert.deepEqual(heights(ordinary), [232, 248, 316, 416, 417]);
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
    // Stable there: at its own 56 px the 100vh body is again as tall as the frame, and still 56 px of document.
    imposed.frame(56);
    imposed.resize(40);
    assert.deepEqual(imposed.messages.map((item) => item.height), [56]);
    // Content that outgrows the 100vh body still grows the frame (the body no longer holds it).
    imposed.resize(400);
    assert.deepEqual(imposed.messages.map((item) => item.height), [56, 416]);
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
    assert.deepEqual([...margined.documentListeners.keys()].sort(), ['animationend', 'focusin', 'focusout', 'load', 'loadedmetadata', 'pointerout', 'pointerover', 'transitionend',
        'visibilitychange']);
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

// A card's memory of its frame's report (widgets.js `frameNatural`): `at`, the frame's height when that content height
// came, stays the height at which it first came. A frame that reports it again (a remount, or a return, when the host
// took nothing while hidden) has outlived a change of its frame, so the bottom edge keeps its catch at the content.
test('a content height reported again keeps the frame height it first came at; new content or a stop takes its own', () => {
    const fit = (natural, at, held = 0) => ({ natural, held, at, revision: '1' });
    assert.deepEqual(frameFitAfter(fit(600, 600), fit(600, 944)), fit(600, 600), 'the same content at another frame height');
    assert.deepEqual(frameFitAfter(fit(600, 600), fit(610, 944)), fit(610, 944), 'new content');
    assert.deepEqual(frameFitAfter(fit(600, 600), fit(600, 944, 16)), fit(600, 944, 16), 'a stop');
    assert.deepEqual(frameFitAfter(fit(600, 600, 16), fit(600, 944)), fit(600, 944), 'after a stop');
    assert.deepEqual(frameFitAfter(null, fit(600, 944)), fit(600, 944), 'nothing known yet');
});
