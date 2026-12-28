import assert from 'node:assert/strict';
import test from 'node:test';
import { bindKeyboardViewport } from '../modules/keyboard_viewport.js';

class Target {
    listeners = new Map();
    addEventListener(type, fn, options) {
        const key = `${type}:${typeof options === 'object' ? Boolean(options?.capture) : Boolean(options)}`;
        if (!this.listeners.has(key)) this.listeners.set(key, new Set());
        this.listeners.get(key).add(fn);
    }
    removeEventListener(type, fn, options) {
        this.listeners.get(`${type}:${typeof options === 'object' ? Boolean(options?.capture) : Boolean(options)}`)?.delete(fn);
    }
    count(type, capture) {
        return [...this.listeners].filter(([key]) => (!type || key.startsWith(`${type}:`))
            && (capture === undefined || key.endsWith(`:${capture}`))).reduce((n, [, set]) => n + set.size, 0);
    }
    emit(type, init = {}) {
        const event = { type, currentTarget: this, target: this, ...init };
        for (const [key, set] of this.listeners) if (key.startsWith(`${type}:`)) for (const fn of [...set]) fn(event);
        return event;
    }
}

const classList = () => {
    const names = new Set();
    return {
        names,
        contains: (n) => names.has(n),
        remove: (n) => names.delete(n),
        toggle: (n, on = !names.has(n)) => { if (on) names.add(n); else names.delete(n); return on; },
    };
};

function world() {
    const frames = new Map(), timers = new Map();
    let now = 0, ids = 0, reads = 0;
    class Element {}
    const makeField = () => Object.assign(new Element(), {
        closest() { return this; }, matches: () => true, disabled: false, readOnly: false, blur() { doc.activeElement = doc.body; },
    });
    const field = makeField(), otherField = makeField();
    // An embedded frame: not a field of this page, though one inside it may hold a keyboard.
    const iframe = Object.assign(new Element(), { closest: () => null, matches: () => false });
    const head = { children: [], appendChild(node) { this.children.push(node); node.parent = this; } };
    const doc = Object.assign(new Target(), {
        head,
        body: { classList: classList() },
        activeElement: null,
        documentElement: {
            dataset: { layout: 'stack', pointer: 'coarse' },
            classList: classList(),
            clientWidth: 390,
            clientHeight: 844,
        },
        createElement: () => ({ textContent: '', remove() { head.children = head.children.filter((n) => n !== this); } }),
    });
    let vvHeight = 844;
    const vv = Object.assign(new Target(), { width: 390 });
    Object.defineProperty(vv, 'height', { get() { reads++; return vvHeight; }, set(v) { vvHeight = v; } });
    const win = Object.assign(new Target(), {
        innerHeight: 844,
        innerWidth: 390,
        scrollY: 0,
        visualViewport: vv,
        document: doc,
        scrollTo(_x, y) { this.scrollY = y; },
    });
    const globals = {
        window: win,
        document: doc,
        Element,
        requestAnimationFrame: (fn) => { frames.set(++ids, fn); return ids; },
        cancelAnimationFrame: (id) => frames.delete(id),
        setTimeout: (fn, ms) => { timers.set(++ids, { fn, at: now + ms }); return ids; },
        clearTimeout: (id) => timers.delete(id),
        performance: { now: () => now },
        getComputedStyle: (el) => el.style || {},
    };
    const prior = Object.fromEntries(Object.keys(globals).map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
    for (const [key, value] of Object.entries(globals)) {
        Object.defineProperty(globalThis, key, { configurable: true, writable: true, value });
    }
    const restore = () => {
        for (const [key, descriptor] of Object.entries(prior)) {
            if (descriptor) Object.defineProperty(globalThis, key, descriptor); else delete globalThis[key];
        }
    };
    const frame = () => {
        for (const [id, fn] of [...frames]) { frames.delete(id); fn(); }
    };
    const run = (ms) => {
        frame();
        frame();
        const end = now + ms;
        for (let next; (next = [...timers].sort((a, b) => a[1].at - b[1].at)[0]) && next[1].at <= end;) {
            timers.delete(next[0]);
            now = next[1].at;
            next[1].fn();
            frame();
            frame();
        }
        now = end;
    };
    const focus = (on, relatedTarget = null) => {
        doc.activeElement = on ? field : (relatedTarget || doc.body);
        doc.emit(on ? 'focusin' : 'focusout', { target: field, relatedTarget });
    };
    return { win, doc, vv, head, field, otherField, iframe, frames, timers, frame, run, focus, reads: () => reads, restore };
}

const postBlurReads = (doc) => ['pointerdown', 'touchstart', 'scroll'].reduce((n, type) => n + doc.count(type, true), 0);

const read = (w) => {
    const css = w.head.children[0]?.textContent || '';
    const px = (name) => Number(css.match(new RegExp(`${name}:(\\d+)px`))?.[1]);
    return { css, vvh: px('--vvh'), cap: px('--chat-viewport-input-cap'), open: w.doc.body.classList.contains('keyboard-open') };
};

test('teardown releases every listener, layout subscription, pending settle and mounted style', () => {
    const w = world();
    try {
        const release = bindKeyboardViewport({ shownRoom: () => null });
        assert.equal(typeof release, 'function');
        assert.equal(w.head.children.length, 1);
        w.focus(true);
        w.vv.height = 508;
        w.vv.emit('resize');
        assert.ok(w.doc.documentElement.classList.contains('keyboard-open'));
        assert.equal(w.doc.count('touchmove'), 1);
        w.focus(false);
        assert.equal(postBlurReads(w.doc), 3);
        assert.ok(w.frames.size > 0);
        w.frame();
        w.frame();
        assert.ok(w.timers.size > 0);
        release.dispose();
        assert.equal(w.win.count() + w.doc.count() + w.vv.count(), 0);
        assert.equal(w.frames.size + w.timers.size, 0);
        assert.equal(w.head.children.length, 0);
        assert.equal(w.doc.body.classList.names.size + w.doc.documentElement.classList.names.size, 0);
        release.dispose();
        assert.equal(w.win.count() + w.doc.count() + w.vv.count(), 0);
    } finally { w.restore(); }
});

test('room height follows visualViewport across events, two animation frames, one settle timer, and the first post-blur input', () => {
    for (const signal of ['pointerdown', 'touchstart', 'scroll']) {
        const w = world();
        try {
            const release = bindKeyboardViewport({ shownRoom: () => null });
            assert.deepEqual(read(w), { css: ':root{--vvh:844px;--chat-viewport-input-cap:140px}', vvh: 844, cap: 140, open: false });

            // Focus schedules two animation frames and one settle timer.
            w.focus(true);
            w.vv.height = 520;
            w.frame();
            assert.equal(read(w).vvh, 520, 'first animation frame re-reads');
            w.vv.height = 508;
            w.frame();
            assert.equal(read(w).vvh, 508, 'second animation frame re-reads');
            assert.equal(w.frames.size, 0);
            w.vv.height = 500;
            w.run(300);
            assert.equal(read(w).vvh, 500, 'short settle timer re-reads');
            assert.equal(w.timers.size, 0);
            assert.equal(read(w).open, true);

            // Blur keeps keyboard-open for the synchronous click task, then clears on frame 1, runs frame 2 + settle timer,
            // and waits for one post-blur input.
            w.focus(false);
            assert.equal(read(w).open, true, 'tap targets do not shift mid-press before click lands');
            w.frame();
            assert.equal(read(w).open, false, 'cleared on the next animation frame');
            w.run(300);
            assert.equal(w.frames.size + w.timers.size, 0);
            assert.equal(postBlurReads(w.doc), 3);

            w.vv.height = 844; // silent restore after the settle timer
            const before = w.reads();
            w.doc.emit(signal);
            // A scroll is read on its frame, never inside its event (a layout there can drop WebKit's scroll anchoring).
            if (signal === 'scroll') { assert.equal(read(w).vvh, 500, 'not inside the scroll event'); w.frame(); }
            assert.equal(read(w).vvh, 844, signal);
            assert.equal(postBlurReads(w.doc), 0, `${signal} disarms the one-shot listener`);
            const afterFirst = w.reads();
            w.doc.emit(signal);
            assert.equal(w.reads(), afterFirst, 'subsequent touches do not re-read on their own');
            assert.ok(afterFirst > before);
            release.dispose();
        } finally { w.restore(); }
    }
});

// A scroll is no touch: the feed scrolls itself, and the owner's drag toward older messages is what put the keyboard away
// (chat.js), its momentum still scrolling while the keyboard closes.
test('a post-blur scroll ends the watch at a settled height and keeps a keyboard-short one a close in flight until a touch', () => {
    for (const settled of [true, false]) {
        const w = world();
        try {
            const release = bindKeyboardViewport({ shownRoom: () => null });
            w.focus(true);
            w.vv.height = 500;
            w.run(300);
            w.focus(false);
            w.run(300);
            assert.equal(postBlurReads(w.doc), 3);
            w.vv.height = settled ? 844 : 430;
            w.vv.emit('resize');
            w.run(1200); // past the quick refocus: only the watch still holds a short viewport as a close in flight
            assert.equal(read(w).vvh, settled ? 844 : 430);
            const css = read(w).css;
            w.doc.emit('scroll');
            w.frame();
            assert.deepEqual({ css: read(w).css, watch: postBlurReads(w.doc) }, { css, watch: settled ? 0 : 3 },
                settled ? 'the settled height ends the watch' : 'a short viewport stays a close in flight');
            if (!settled) {
                w.doc.emit('scroll');
                w.frame();
                assert.equal(postBlurReads(w.doc), 3);
                w.doc.emit('touchstart');
                assert.deepEqual({ vvh: read(w).vvh, open: read(w).open, watch: postBlurReads(w.doc) },
                    { vvh: 844, open: false, watch: 0 }, 'a touch ends the close and the stale height takes the layout one');
            }
            release.dispose();
        } finally { w.restore(); }
    }
});

test('a paired keyboard close survives a scroll during a pause and stops reading after restoration', () => {
    for (const pause of [424, 508, 620, 844]) {
        const w = world();
        try {
            const release = bindKeyboardViewport();
            w.focus(true);
            w.win.innerHeight = w.vv.height = 508;
            w.run(300);
            assert.equal(read(w).open, true);
            w.focus(false);
            w.win.innerHeight = w.vv.height = pause;
            w.vv.emit('resize');
            w.run(500);
            w.doc.emit('scroll');
            w.frame();
            assert.equal(read(w).vvh, pause);
            assert.equal(postBlurReads(w.doc), pause === 844 ? 0 : 3, `scroll at ${pause}`);
            w.win.innerHeight = w.vv.height = 844;  // no event for the last part of the restore
            w.doc.emit('touchstart');
            assert.equal(read(w).vvh, 844);
            assert.equal(postBlurReads(w.doc), 0);
            release.dispose();
        } finally { w.restore(); }
    }
});

test('document scroll resets to 0 on stack viewport events while leaving pinch zoom untouched', () => {
    const w = world();
    try {
        const release = bindKeyboardViewport({ shownRoom: () => null });
        for (const [target, event] of [
            [w.win, 'scroll'],
            [w.vv, 'scroll'],
            [w.vv, 'resize'],
            [w.win, 'orientationchange'],
            [w.win, 'ouro:host-viewport'],
            [w.win, 'ouro:host-chrome'],
        ]) {
            w.win.scrollY = 220;
            target.emit(event);
            assert.equal(w.win.scrollY, 0, event);
        }

        // Magnified pinch keeps its pan and room height, while still releasing keyboard-open on blur.
        w.focus(true);
        w.vv.height = 508;
        w.vv.emit('resize');
        assert.equal(read(w).open, true);
        w.vv.width = 195;
        w.win.scrollY = 90;
        w.vv.emit('resize');
        assert.equal(w.win.scrollY, 90, 'pinch pan is preserved');
        assert.equal(read(w).vvh, 508, 'room height stays untouched during pinch');
        w.focus(false);
        w.frame();
        assert.equal(read(w).open, false, 'blur clears cosmetic keyboard-open even while pinched');
        w.vv.width = 390;
        w.vv.emit('resize');
        w.vv.height = 844; // silent restore after pinch ends
        w.doc.emit('pointerdown');
        assert.equal(read(w).vvh, 844);
        release.dispose();
    } finally { w.restore(); }
});

// The pinch path closes the keyboard without resizing the room: one room change (the composer remeasured, then the room
// reflowed with the keyboard closed), whose place the reading owner keeps (tests/test_phone_keyboard_recovery_browser.py,
// pinch). The feed has no engine anchoring to hold (style.css): its style, an inline value too, is left as it is.
for (const inline of ['', 'auto']) test(`a keyboard closed under a pinch is one room change that leaves the feed's style as it is${inline ? ', an inline value too' : ''}`, () => {
    const w = world();
    try {
        const props = new Map(inline ? [['overflow-anchor', [inline, 'important']]] : []);
        const written = [];
        const style = {
            getPropertyValue: (name) => props.get(name)?.[0] || '',
            getPropertyPriority: (name) => props.get(name)?.[1] || '',
            setProperty: (name, value, priority = '') => { written.push(name); props.set(name, [value, priority]); },
            removeProperty: (name) => { written.push(name); props.delete(name); },
        };
        const anchoring = () => props.get('overflow-anchor') || null;
        const steps = [];
        const page = { querySelector: (selector) => (selector === '#chat-messages, .chat-messages' ? { style } : null),
            hasAttribute: () => false, toggleAttribute() {} };
        const room = { page, composer: { remeasureInput: (fn) => { steps.push(['remeasure', read(w).open]); fn(); } },
            reflowViewport() { steps.push(['reflow', read(w).open]); } };
        const release = bindKeyboardViewport({ shownRoom: () => room });
        const before = anchoring();

        // Under a pinch the room keeps its height: the blur's close is the room's one change.
        w.focus(true);
        w.vv.height = 508;
        w.vv.emit('resize');
        assert.equal(read(w).open, true);
        w.vv.width = 195;
        w.vv.emit('resize');
        steps.length = 0;
        w.focus(false);
        w.frame();
        assert.equal(read(w).open, false, 'the blur closes the keyboard while pinched');
        assert.deepEqual(steps.slice(-2), [['remeasure', true], ['reflow', false]],
            'the composer remeasured around the close, then the room reflowed with it closed');
        w.frame(); w.frame();
        assert.deepEqual({ written, anchoring: anchoring() }, { written: [], anchoring: before }, 'the feed\'s style is untouched');
        release.dispose();
        assert.deepEqual({ written, anchoring: anchoring() }, { written: [], anchoring: before }, 'and so at disposal');
    } finally { w.restore(); }
});

test('keyboard-open is never set on a fine pointer and resets on width change, Telegram mode change, and pageshow', () => {
    const w = world();
    try {
        const release = bindKeyboardViewport({ shownRoom: () => null });

        // Fine pointer: never keyboard-open, even when visual or paired height shrinks.
        w.doc.documentElement.dataset.pointer = 'fine';
        w.focus(true);
        w.vv.height = 480;
        w.vv.emit('resize');
        assert.deepEqual(read(w), { css: ':root{--vvh:480px;--chat-viewport-input-cap:120px}', vvh: 480, cap: 120, open: false });

        // Coarse pointer: paired shrink opens, Telegram mode change resets the captured focus height.
        w.doc.documentElement.dataset.pointer = 'coarse';
        w.doc.documentElement.dataset.telegramFullscreen = 'active';
        w.win.innerHeight = w.vv.height = 844;
        w.win.emit('ouro:host-chrome');
        w.focus(false);
        w.focus(true);
        w.win.innerHeight = w.vv.height = 508;
        w.win.emit('resize');
        assert.equal(read(w).open, true);

        // Moving focus directly to another editable keeps the captured focus height.
        w.focus(false, w.otherField);
        w.doc.emit('focusin', { target: w.otherField });
        assert.equal(read(w).open, true);

        // Telegram mode change resets focusHeight: expanded at 760 is not open, and a subsequent shrink in expanded opens.
        w.doc.documentElement.dataset.telegramFullscreen = 'expanded';
        w.win.innerHeight = w.vv.height = 760;
        w.win.emit('ouro:host-chrome');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 760, open: false });
        w.win.innerHeight = w.vv.height = 440;
        w.win.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 440, open: true });

        // Android Back restores height while keeping focus, then width change (rotation) with hidden keyboard stays closed.
        w.win.innerHeight = w.vv.height = 760;
        w.win.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 760, open: false });
        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 667;
        w.win.innerHeight = w.vv.height = 375;
        w.win.emit('orientationchange');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 375, open: false });

        // pageshow from bfcache resets focusHeight and reads current viewport.
        w.win.innerHeight = w.vv.height = 200;
        w.win.emit('resize');
        assert.equal(read(w).open, true);
        w.win.emit('pagehide', { persisted: true });
        assert.equal(w.frames.size + w.timers.size + postBlurReads(w.doc), 0);
        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 390;
        w.win.innerHeight = w.vv.height = 844;
        w.win.emit('pageshow', { persisted: true });
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 844, open: false });

        // Docked under a finger the room still follows the visual viewport and its keyboard; docked with a mouse or a
        // trackpad it is 100dvh and keyboard-open clears.
        w.doc.documentElement.dataset.layout = 'docked';
        w.win.emit('ouro:layout-changed');
        assert.deepEqual(read(w), { css: ':root{--vvh:844px;--chat-viewport-input-cap:140px}', vvh: 844, cap: 140, open: false });
        w.vv.height = 500;
        w.vv.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 500, open: true });
        w.doc.documentElement.dataset.pointer = 'fine';
        w.win.emit('ouro:layout-changed');
        assert.deepEqual(read(w), { css: ':root{--vvh:100dvh}', vvh: Number.NaN, cap: Number.NaN, open: false });

        release.dispose();
    } finally { w.restore(); }
});

test('shownRoom remeasures the composer and reflows the reading place synchronously on height and class changes', () => {
    const w = world();
    try {
        const calls = [];
        // A short room and the floating controls' band use separate DOM attributes.
        const attrs = new Map();
        const bar = { getBoundingClientRect: () => ({ height: 93, bottom: 93 }) };
        const page = {
            ownerDocument: w.doc,
            getBoundingClientRect: () => ({ height: 210 }),
            querySelector: (selector) => (selector.includes('.chat-page-header') ? bar : null),
            hasAttribute: (name) => attrs.has(name),
            getAttribute: (name) => attrs.get(name) ?? null,
            setAttribute: (name, value) => { attrs.set(name, value); calls.push(`set:${name}=${value}`); },
            removeAttribute: (name) => { attrs.delete(name); calls.push(`remove:${name}`); },
        };
        const room = {
            page,
            composer: { remeasureInput(fn) { calls.push('remeasure:start'); fn(); calls.push('remeasure:end'); } },
            reflowViewport() { calls.push(`reflow:${read(w).vvh}:${read(w).open}`); },
        };
        const release = bindKeyboardViewport({ shownRoom: () => room });
        calls.length = 0;
        w.focus(true);
        w.vv.height = 210;
        w.vv.emit('resize');
        assert.deepEqual(calls, ['remeasure:start', 'set:data-short-room=', 'remeasure:end', 'reflow:210:true']);
        assert.equal(page.getAttribute('data-short-room'), '');

        // Identical geometry writes nothing and triggers no redundant reflow.
        calls.length = 0;
        w.vv.emit('resize');
        assert.deepEqual(calls, []);
        release.dispose();
    } finally { w.restore(); }
});

test('under an open place the keyboard decision measures its page with the air around the window, never the room', () => {
    const w = world();
    try {
        // Docked under a finger (a tablet). Settings is open in its window; Main stays laid out under it.
        let covered = true, reflows = 0;
        const chatPage = {
            getClientRects: () => [{}],
            closest: (selector) => ((selector === '[data-covered]' ? covered : selector.includes('#page-chat')) ? chatPage : null),
            querySelector: (selector) => (selector.includes('.chat-page-header') ? { getBoundingClientRect: () => ({ height: 20 }) } : null),
        };
        const room = { page: chatPage, composer: { remeasureInput: (fn) => fn() }, reflowViewport() { reflows++; } };
        const release = bindKeyboardViewport({ shownRoom: () => room });
        // The Settings page on screen: its header and the focused field's line (22px of a one-line input), in a window that
        // leaves 48px of the app above and below it.
        const settings = { closest: () => ({ offsetHeight: 704, parentElement: { clientHeight: 800 } }),
            querySelector: (selector) => (selector.includes('.app-page-header') ? { getBoundingClientRect: () => ({ height: 60 }) } : null) };
        w.doc.querySelector = (selector) => (selector === '.page.active' ? settings : null);
        w.field.getBoundingClientRect = () => ({ height: 22 });
        w.doc.documentElement.dataset.layout = 'docked';
        w.win.emit('ouro:layout-changed');
        w.focus(true);

        // 90px fits the room but not Settings (60 and 22, and the tenth or so its window leaves around it): let the
        // browser pan to the caret.
        w.vv.height = 90;
        w.vv.emit('resize');
        assert.deepEqual(read(w), { css: ':root{--vvh:100dvh}', vvh: Number.NaN, cap: Number.NaN, open: false });

        // A height that holds the open place still follows, though it is short of the 96px of air it had without a
        // keyboard: the air shrinks with the app.
        w.vv.height = 96;
        w.vv.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 96, open: true });

        // The window gone, the engine sees the room again, and its own smaller bar is what fits.
        assert.equal(reflows, 0);
        covered = false;
        w.vv.height = 70;
        w.vv.emit('resize');
        assert.equal(read(w).vvh, 70);
        release.dispose();
    } finally { w.restore(); }
});

test('paired keyboard sequence 1: rotating 360x640 -> 360x380 -> 640x180 with keyboard open keeps keyboard-open', () => {
    const w = world();
    try {
        w.doc.documentElement.dataset.telegramFullscreen = 'expanded';
        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 360;
        w.win.innerHeight = w.vv.height = 640;
        const release = bindKeyboardViewport({ shownRoom: () => null });

        w.focus(true);
        w.win.innerHeight = w.vv.height = 380;
        w.win.emit('resize');
        w.vv.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 380, open: true });

        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 640;
        w.win.innerHeight = w.vv.height = 180;
        w.win.emit('resize');
        w.vv.emit('resize');
        w.win.emit('orientationchange');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 180, open: true });
        release.dispose();
    } finally { w.restore(); }
});

test('paired keyboard sequence 2: switching Telegram expanded -> fullscreen (360x568 -> 360x216 -> 360x288) keeps keyboard-open', () => {
    const w = world();
    try {
        w.doc.documentElement.dataset.telegramFullscreen = 'expanded';
        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 360;
        w.win.innerHeight = w.vv.height = 568;
        const release = bindKeyboardViewport({ shownRoom: () => null });

        w.focus(true);
        w.win.innerHeight = w.vv.height = 216;
        w.win.emit('resize');
        w.vv.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 216, open: true });

        w.doc.documentElement.dataset.telegramFullscreen = 'active';
        w.win.emit('ouro:host-chrome');
        w.win.innerHeight = w.vv.height = 288;
        w.win.emit('resize');
        w.vv.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 288, open: true });
        release.dispose();
    } finally { w.restore(); }
});

test('paired keyboard sequence 3: next-frame blur and refocus at 360x236 while keyboard stays up keeps keyboard-open', () => {
    const w = world();
    try {
        w.doc.documentElement.dataset.telegramFullscreen = 'active';
        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 360;
        w.win.innerHeight = w.vv.height = 640;
        const release = bindKeyboardViewport({ shownRoom: () => null });

        w.focus(true);
        w.win.innerHeight = w.vv.height = 236;
        w.win.emit('resize');
        w.vv.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 236, open: true });

        w.focus(false);
        w.frame(); // frame 1 clears the old focus session
        assert.equal(read(w).open, false);
        w.focus(true); // refocus on the next frame while IME height 236 still stands
        w.run(300);
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 236, open: true });
        release.dispose();
    } finally { w.restore(); }
});

test('paired keyboard sequence 4: late Telegram SDK mode report and initial pageshow at 360x236 keep keyboard-open', () => {
    const w = world();
    try {
        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 360;
        w.win.innerHeight = w.vv.height = 600;
        const release = bindKeyboardViewport({ shownRoom: () => null });

        w.focus(true);
        w.win.innerHeight = w.vv.height = 236;
        w.win.emit('resize');
        w.vv.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 236, open: true });

        w.doc.documentElement.dataset.telegramFullscreen = 'expanded';
        w.win.emit('ouro:host-chrome');
        w.win.emit('pageshow', { persisted: false });
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 236, open: true });
        release.dispose();
    } finally { w.restore(); }
});

test('paired keyboard negative 1: Android Back with focus kept (viewport grows back) clears keyboard-open', () => {
    const w = world();
    try {
        w.doc.documentElement.dataset.telegramFullscreen = 'active';
        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 360;
        w.win.innerHeight = w.vv.height = 640;
        const release = bindKeyboardViewport({ shownRoom: () => null });

        // Direct open then Android Back restore at 360x640.
        w.focus(true);
        w.win.innerHeight = w.vv.height = 236;
        w.win.emit('resize');
        assert.equal(read(w).open, true);
        w.win.innerHeight = w.vv.height = 640;
        w.win.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 640, open: false });

        // Hold open across rotation (360x640 -> 360x380 -> 640x180), then Android Back restores 640x360 with focus kept.
        w.win.innerHeight = w.vv.height = 380;
        w.win.emit('resize');
        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 640;
        w.win.innerHeight = w.vv.height = 180;
        w.win.emit('resize');
        assert.equal(read(w).open, true);

        w.win.innerHeight = w.vv.height = 360;
        w.win.emit('resize');
        w.vv.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 360, open: false });

        // Reopening at 640x180 still works without blurring.
        w.win.innerHeight = w.vv.height = 180;
        w.win.emit('resize');
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 180, open: true });
        release.dispose();
    } finally { w.restore(); }
});

test('paired keyboard negative 2: quick refocus after the keyboard really closed does not reopen', () => {
    const w = world();
    try {
        w.doc.documentElement.dataset.telegramFullscreen = 'active';
        w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = 360;
        w.win.innerHeight = w.vv.height = 640;
        const release = bindKeyboardViewport({ shownRoom: () => null });

        w.focus(true);
        w.win.innerHeight = w.vv.height = 236;
        w.win.emit('resize');
        assert.equal(read(w).open, true);
        w.focus(false);
        w.run(50);
        w.win.innerHeight = w.vv.height = 640;
        w.win.emit('resize');
        w.focus(true);
        w.run(300);
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 640, open: false },
            'quick refocus after real keyboard close does not reopen');

        // Same negative when the viewport silently grew back before focusin fired.
        w.win.innerHeight = w.vv.height = 236;
        w.win.emit('resize');
        assert.equal(read(w).open, true);
        w.focus(false);
        w.frame();
        w.win.innerHeight = w.vv.height = 640;
        w.focus(true);
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 640, open: false },
            'silent restore before quick refocus also drops recent-open memory');

        // Timeout (> 1000 ms), width change, or mode change also drop quick-refocus memory.
        w.win.innerHeight = w.vv.height = 236;
        w.win.emit('resize');
        assert.equal(read(w).open, true);
        w.focus(false);
        w.run(1100);
        w.focus(true);
        assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 236, open: false },
            'refocus after timeout starts a fresh baseline');

        release.dispose();
    } finally { w.restore(); }
});

// The device (iOS 26.5, iPhone 17, Safari): a long draft typed in portrait (402x714) with the keyboard up (340), turned
// to landscape where the shell docks (874 wide) and Done closes the keyboard, turned back: orientationchange still at
// 874x292, the visual then the layout viewport at 402x714, then WebKit's late visual-viewport resize to 340.
test('after a rotation a keyboard-short visual viewport with nothing focused is no keyboard; a focused field or frame and a closing keyboard keep it', () => {
    for (const holder of ['field', 'frame', 'nothing']) {
        const w = world();
        try {
            const size = (width, height, layout) => {
                w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = width;
                w.win.innerHeight = w.vv.height = height;
                w.doc.documentElement.dataset.layout = layout;
            };
            size(402, 714, 'stack');
            const release = bindKeyboardViewport({ shownRoom: () => null });
            w.focus(true);
            w.vv.height = 340;
            w.vv.emit('resize');
            w.run(300);
            assert.deepEqual(read(w), { css: ':root{--vvh:340px;--chat-viewport-input-cap:85px}', vvh: 340, cap: 85, open: true });
            size(874, 292, 'docked');
            w.win.emit('orientationchange');
            w.win.emit('resize');
            w.win.emit('ouro:layout-changed');
            // Done in the docked landscape: a finger's docked room closes its keyboard as the phone's does, its close in
            // flight (settle, post-blur watch) until the turn back to the stack ends it.
            w.focus(false);
            w.run(300);
            assert.deepEqual({ css: read(w).css, open: read(w).open },
                { css: ':root{--vvh:292px;--chat-viewport-input-cap:73px}', open: false });
            assert.equal(postBlurReads(w.doc), 3, 'the docked close watches for its silent restore');
            w.win.emit('orientationchange');
            size(402, 714, 'stack');
            w.vv.emit('resize');
            w.win.emit('resize');
            w.win.emit('ouro:layout-changed');
            assert.equal(read(w).vvh, 714);
            assert.equal(postBlurReads(w.doc) + w.frames.size + w.timers.size, 0, 'the turn ended the docked close');

            if (holder === 'field') {
                // The field taken again: its keyboard rises and the room follows it.
                w.focus(true);
                w.vv.height = 340;
                w.vv.emit('resize');
                assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 340, open: true }, 'a focused field keeps 340');
                // Its close in flight still sets the room frame by frame: the settle frames and timer, then the watch.
                w.focus(false);
                w.frame();
                assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 340, open: false }, 'frame 1 of the close');
                w.vv.height = 520;
                w.vv.emit('resize');
                assert.equal(read(w).vvh, 520, 'the closing keyboard during the settle');
                w.run(300);
                assert.equal(read(w).vvh, 520);
                assert.equal(postBlurReads(w.doc), 3);
                w.vv.height = 430;
                w.vv.emit('resize');
                assert.equal(read(w).vvh, 430, 'a close paused while the post-blur watch is up');
                w.vv.height = 714; // silent restore
                w.doc.emit('pointerdown');
                assert.deepEqual({ vvh: read(w).vvh, watch: postBlurReads(w.doc) }, { vvh: 714, watch: 0 });
            } else if (holder === 'frame') {
                // An embedded frame's own field holds the keyboard: this page sees the frame focused, never the field.
                w.doc.activeElement = w.iframe;
                w.doc.emit('focusin', { target: w.iframe });
                w.vv.height = 340;
                w.vv.emit('resize');
                assert.deepEqual(read(w), { css: ':root{--vvh:340px;--chat-viewport-input-cap:85px}', vvh: 340, cap: 85, open: false },
                    'a focused frame keeps 340');
            } else {
                // Nothing focused and no close in flight: the late 340 is no keyboard, the room keeps the layout height.
                w.vv.height = 340;
                w.vv.emit('resize');
                assert.deepEqual(read(w), { css: ':root{--vvh:714px;--chat-viewport-input-cap:140px}', vvh: 714, cap: 140, open: false },
                    'nothing focused: the room keeps the layout height');
                // The field taken again opens the keyboard room as before.
                w.focus(true);
                assert.deepEqual({ vvh: read(w).vvh, open: read(w).open }, { vvh: 340, open: true });
            }
            release.dispose();
        } finally { w.restore(); }
    }
});

// A phone held sideways (874x402: iOS 26.5 Safari, iPhone 17) or a tablet (about 1180x820) under a finger is docked: its
// content column is the room a soft keyboard shortens, as the phone's is; a mouse or a trackpad never meets one there.
const docked = (w, width, height, pointer) => {
    w.win.innerWidth = w.vv.width = w.doc.documentElement.clientWidth = width;
    w.win.innerHeight = w.vv.height = height;
    Object.assign(w.doc.documentElement.dataset, { layout: 'docked', pointer });
};
// A custom property's value in the runtime rule, however the rule spaces its declarations (null where it leaves it out).
const declared = (css, name) => css.match(new RegExp(`${name}\\s*:\\s*([^;}]*)`))?.[1]?.trim() ?? null;
// The room's two custom properties and the keyboard state.
const room = (w) => {
    const css = w.head.children[0]?.textContent || '';
    return { vvh: declared(css, '--vvh'), cap: declared(css, '--chat-viewport-input-cap'),
        open: w.doc.body.classList.contains('keyboard-open') };
};

test('the room\'s properties are read however the runtime rule spaces or orders them; a wrong value stays wrong', () => {
    const spaced = ':root{--vvh: 150px ;--chat-viewport-input-cap :37px}';
    const reordered = ':root{--chat-viewport-input-cap:37px;--vvh:150px}';
    for (const [css, label] of [[spaced, 'spaced'], [reordered, 'reordered']]) {
        assert.deepEqual([declared(css, '--vvh'), declared(css, '--chat-viewport-input-cap')], ['150px', '37px'], label);
    }
    assert.equal(declared(':root{--vvh:151px;--chat-viewport-input-cap:37px}', '--vvh'), '151px', 'a wrong value as written');
    assert.equal(declared(':root{--vvh:100dvh}', '--chat-viewport-input-cap'), null, 'a property left out');
});

test('docked under a finger the room takes the visible height while a field is focused; with a mouse it stays 100dvh', () => {
    // 110 of 402 px is less than a keyboard's shrink: the room follows it as a phone's does, without the typing form.
    for (const [width, height, visible, keyboard] of [[874, 402, 150, true], [874, 402, 292, false], [1180, 820, 420, true]]) {
        for (const pointer of ['coarse', 'fine']) {
            const w = world();
            const label = `${width}x${height}, ${visible}px visible, ${pointer}`;
            try {
                docked(w, width, height, pointer);
                const release = bindKeyboardViewport({ shownRoom: () => null });
                assert.equal(room(w).vvh, pointer === 'coarse' ? `${height}px` : '100dvh', `${label}: at rest`);
                w.focus(true);
                w.vv.height = visible;
                w.vv.emit('resize');
                w.run(300);
                const cap = Math.max(28, Math.min(140, Math.floor(visible / 4)));
                assert.deepEqual(room(w), pointer === 'coarse' ? { vvh: `${visible}px`, cap: `${cap}px`, open: keyboard }
                    : { vvh: '100dvh', cap: null, open: false }, label);
                w.focus(false);
                w.vv.height = height;
                w.run(300);
                assert.deepEqual({ vvh: room(w).vvh, open: room(w).open },
                    { vvh: pointer === 'coarse' ? `${height}px` : '100dvh', open: false }, `${label}: the keyboard down`);
                release.dispose();
            } finally { w.restore(); }
        }
    }
});

test('docked under a finger a late keyboard-short viewport with nothing focused leaves the room the window\'s height', () => {
    const w = world();
    try {
        docked(w, 874, 402, 'coarse');
        const release = bindKeyboardViewport({ shownRoom: () => null });
        w.vv.height = 150;
        w.vv.emit('resize');
        assert.deepEqual(room(w), { vvh: '402px', cap: '100px', open: false }, 'nothing focused and nothing closing: no keyboard');
        w.focus(true);
        assert.deepEqual({ vvh: room(w).vvh, open: room(w).open }, { vvh: '150px', open: true }, 'a field taken: its keyboard');
        release.dispose();
    } finally { w.restore(); }
});

// A room on screen: its bar and its message field, which the world's field is (a textarea of 23.2px lines and 5px padding).
const roomOnScreen = (w, bar = 64) => {
    Object.assign(w.field, { matches: (selector) => selector.split(',').map((part) => part.trim()).includes('textarea'),
        style: { lineHeight: '23.2px', paddingTop: '5px', paddingBottom: '5px', borderTopWidth: '0px', borderBottomWidth: '0px' } });
    const header = { getBoundingClientRect: () => ({ height: bar }) };
    const page = { getClientRects: () => [1], closest: () => null,
        querySelector: (selector) => (selector.includes('textarea') ? w.field : selector.includes('header') ? header : null) };
    return { page, composer: { remeasureInput: (fn) => fn() }, reflowViewport() {} };
};

// Safari with several tabs leaves 16px over a sideways phone's keyboard (the chair's device check): no room fits there.
test('docked under a finger a visible height short of the room\'s bar and a field line leaves the page to the browser; 150px is a room', () => {
    for (const layout of ['docked', 'stack']) {
        const w = world();
        try {
            docked(w, layout === 'docked' ? 874 : 390, layout === 'docked' ? 402 : 844, 'coarse');
            w.doc.documentElement.dataset.layout = layout;
            const shown = roomOnScreen(w);
            const release = bindKeyboardViewport({ shownRoom: () => shown });
            w.focus(true);
            w.vv.height = 16;
            w.vv.emit('resize');
            w.run(300);
            // 16px cannot hold a 64px bar and a 33.2px line (23.2 and its padding): docked, the page stays the window's.
            assert.deepEqual(room(w), layout === 'docked' ? { vvh: '100dvh', cap: null, open: false }
                : { vvh: '16px', cap: '28px', open: true }, `${layout}: 16px visible`);
            w.vv.height = 150;
            w.vv.emit('resize');
            w.run(300);
            assert.deepEqual(room(w), { vvh: '150px', cap: '37px', open: true }, `${layout}: 150px visible holds the room`);
            release.dispose();
        } finally { w.restore(); }
    }
});

// The composer around the room's field as a short keyboard room lays it out: the air over the field, the text row's padding.
const composerAround = (w, { air = 4, row = 4 } = {}) => {
    const area = { style: { paddingTop: `${air}px` } };
    const textRow = { style: { paddingTop: `${row}px` }, closest: (selector) => (selector.includes('input-area') ? area : null) };
    const own = w.field.closest;
    w.field.closest = (selector) => (selector.includes('chat-text-row') ? textRow : own.call(w.field, selector));
};

// Between the bar's bottom and the field's first line lie the composer's air, the text row's padding and the field's own:
// 64px of bar, 4 + 4 + 5px over a 23.2px line make 100.2px (review D3: 98px clipped the line's last 1.6px).
test('docked under a finger the room takes over only where the field\'s first line fits whole under its bar', () => {
    const w = world();
    try {
        docked(w, 874, 402, 'coarse');
        const shown = roomOnScreen(w);
        composerAround(w);
        const release = bindKeyboardViewport({ shownRoom: () => shown });
        w.focus(true);
        const at = (visible) => { w.vv.height = visible; w.vv.emit('resize'); w.run(300); return room(w); };
        for (const visible of [98, 100]) {
            assert.deepEqual(at(visible), { vvh: '100dvh', cap: null, open: false }, `${visible}px: the line would be cut`);
        }
        assert.deepEqual(at(101), { vvh: '101px', cap: '28px', open: true }, '101px: the whole line fits');
        assert.deepEqual(at(100), { vvh: '100dvh', cap: null, open: false }, 'and back at 100px');
        release.dispose();
    } finally { w.restore(); }
});

// A tablet with a hardware keyboard: its window made shorter as a whole, visual and layout viewports together.
test('docked under a finger a window that shrinks as a whole is no keyboard; a visual viewport short of the layout one is', () => {
    const w = world();
    try {
        docked(w, 1180, 820, 'coarse');
        const release = bindKeyboardViewport({ shownRoom: () => null });
        w.focus(true);
        w.win.innerHeight = w.vv.height = 420;
        w.win.emit('resize');
        w.vv.emit('resize');
        w.run(300);
        assert.deepEqual(room(w), { vvh: '420px', cap: '105px', open: false }, 'the whole window shorter: no keyboard');
        w.win.innerHeight = w.vv.height = 820;
        w.win.emit('resize');
        w.run(300);
        w.vv.height = 420;
        w.vv.emit('resize');
        w.run(300);
        assert.deepEqual(room(w), { vvh: '420px', cap: '105px', open: true }, 'the visual viewport alone shorter: a keyboard');
        release.dispose();
    } finally { w.restore(); }
});

test('a sideways drag over a row that scrolls sideways scrolls it; the boundary lock keeps every other one-finger move', () => {
    const w = world();
    try {
        const release = bindKeyboardViewport({ shownRoom: () => null });
        w.focus(true);
        w.vv.height = 180;
        w.vv.emit('resize');
        assert.equal(read(w).open, true);
        // A short room's staged files: one row, 900 px of files in 600 px, nothing above it scrolls up or down.
        const row = { style: { overflowX: 'auto', overflowY: 'hidden', direction: 'ltr' }, parentElement: w.doc.body,
            scrollWidth: 900, clientWidth: 600, scrollLeft: 0, scrollHeight: 60, clientHeight: 60, scrollTop: 0 };
        const file = { style: { overflowX: 'visible', overflowY: 'visible' }, parentElement: row,
            scrollWidth: 280, clientWidth: 280, scrollHeight: 54, clientHeight: 54, scrollTop: 0 };
        const drag = (target, dx, dy) => {
            w.doc.emit('touchstart', { target, touches: [{ clientX: 300, clientY: 100 }] });
            let cancelled = false;
            w.doc.emit('touchmove', { target, touches: [{ clientX: 300 + dx, clientY: 100 + dy }],
                preventDefault: () => { cancelled = true; } });
            return cancelled;
        };
        assert.equal(drag(file, -60, 0), false, 'a drag toward the files offscreen scrolls the row');
        assert.equal(drag(file, -60, 25), false, 'a drag mostly sideways too');
        assert.equal(drag(file, 60, 0), true, 'nothing lies before the first file: the lock holds');
        assert.equal(drag(file, -20, 40), true, 'vertical travel keeps the lock: nothing scrolls up or down here');
        row.scrollLeft = 300;
        assert.equal(drag(file, -60, 0), true, 'past the last file the lock holds');
        assert.equal(drag(file, 60, 0), false, 'back toward the first file');
        // Right to left the row starts at the right: its offscreen files lie to the left, scrollLeft runs negative.
        Object.assign(row, { scrollLeft: 0 });
        row.style.direction = 'rtl';
        assert.equal(drag(file, 60, 0), false, 'right to left, a drag toward the files offscreen scrolls the row');
        assert.equal(drag(file, -60, 0), true, 'right to left, nothing lies before the first file');
        row.scrollLeft = -300;
        assert.equal(drag(file, 60, 0), true, 'right to left, past the last file the lock holds');
        // A row whose content fits does not scroll sideways: the lock holds.
        Object.assign(row, { scrollWidth: 600, scrollLeft: 0 });
        row.style.direction = 'ltr';
        assert.equal(drag(file, -60, 0), true, 'a row that fits keeps the lock');
        release.dispose();
    } finally { w.restore(); }
});

test('a scroller that starts at its foot takes the vertical drags it can scroll; the lock keeps the rest', () => {
    const w = world();
    try {
        const release = bindKeyboardViewport({ shownRoom: () => null });
        w.focus(true);
        w.vv.height = 180;
        w.vv.emit('resize');
        assert.equal(read(w).open, true);
        // A short room's staged reply and files scrolling together above the field's line: 164 px in 120, column-reverse,
        // so it starts at its foot (scrollTop 0) and runs negative toward the files above.
        const wrap = { style: { display: 'flex', flexDirection: 'column-reverse', overflowX: 'hidden', overflowY: 'auto' },
            parentElement: w.doc.body, scrollHeight: 164, clientHeight: 120, scrollTop: 0 };
        const files = { style: { overflowX: 'auto', overflowY: 'hidden' }, parentElement: wrap,
            scrollWidth: 600, clientWidth: 600, scrollHeight: 60, clientHeight: 60, scrollTop: 0 };
        const drag = (dy) => {
            w.doc.emit('touchstart', { target: files, touches: [{ clientX: 300, clientY: 100 }] });
            let cancelled = false;
            w.doc.emit('touchmove', { target: files, touches: [{ clientX: 300, clientY: 100 + dy }],
                preventDefault: () => { cancelled = true; } });
            return cancelled;
        };
        assert.equal(drag(40), false, 'at its foot a drag down brings the files above into sight');
        assert.equal(drag(-40), true, 'nothing lies below its foot: the lock holds');
        wrap.scrollTop = -44;
        assert.equal(drag(40), true, 'at its top nothing lies above: the lock holds');
        assert.equal(drag(-40), false, 'back toward its foot');
        // The same scroller laid out from its top counts its offset from there.
        Object.assign(wrap, { scrollTop: 0 });
        wrap.style.flexDirection = 'column';
        assert.equal(drag(40), true, 'a scroller at its top keeps the lock for a drag down');
        assert.equal(drag(-40), false, 'and scrolls toward its end');
        release.dispose();
    } finally { w.restore(); }
});
