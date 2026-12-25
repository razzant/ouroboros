// The message field's sizing contract (chat_input_sizing.js): one selected mode for CSS
// and script, chosen by what the engine's content sizing does with a placeholder; content
// sizing without height writes; and the measured fallback's cap, box conversion,
// hidden/reveal, re-measure triggers (unrounded width, fonts, placeholder), scroll rules
// and disposal. Real engines, wrapping and scrollbars: tests/test_chat_input_sizing_browser.py.
import test from 'node:test';
import assert from 'node:assert/strict';

import { attachChatInputSizing, caretRowShown, chatInputSizingMode, revealCaret } from '../modules/chat_input_sizing.js';

const LINE = 23.2;
const CHAR = 8;
const SCROLLBAR = 6;

/* A textarea whose text wraps at its width, whose scrollHeight is a rounded integer and
   whose capped (overflow: auto) state takes a classic scrollbar's width. */
class Field {
    constructor({ width = 400, style = {} } = {}) {
        this.width = width;
        this.charWidth = CHAR;  // the face's advance; a wider face wraps sooner
        this.computed = { maxHeight: '140px', minHeight: '32px', boxSizing: 'border-box', paddingTop: '5px',
            paddingBottom: '5px', borderTopWidth: '0px', borderBottomWidth: '0px', ...style };
        // The used border-box width, unrounded; `auto` when the field is not rendered.
        Object.defineProperty(this.computed, 'width', { get: () => (this.width ? `${this.width}px` : 'auto') });
        this.dataset = {};
        this.value = '';
        this.selectionStart = 0;
        this.selectionEnd = 0;
        this._scrollTop = 0;
        this.props = new Map();
        this.writes = [];
        this.style = {
            setProperty: (name, value) => { this.props.set(name, value); this.writes.push([name, value]); },
            removeProperty: (name) => { this.props.delete(name); },
            getPropertyValue: (name) => this.props.get(name) || '',
        };
    }
    type(value, caret = value.length) { this.value = value; this.selectionStart = this.selectionEnd = caret; }
    get pad() { return parseFloat(this.computed.paddingTop) + parseFloat(this.computed.paddingBottom); }
    get frame() { return parseFloat(this.computed.borderTopWidth) + parseFloat(this.computed.borderBottomWidth); }
    // A whole-pixel clientWidth over a layout width that may be fractional.
    get innerWidth() { return this.width ? this.width - (this.dataset.sizing === 'capped' ? SCROLLBAR : 0) : 0; }
    get clientWidth() { return Math.round(this.innerWidth); }
    get rows() {
        const perLine = Math.max(1, Math.floor((this.innerWidth - 8) / this.charWidth));
        return this.value.split('\n').reduce((sum, line) => sum + Math.max(1, Math.ceil(line.length / perLine)), 0);
    }
    get borderBox() {
        const set = this.props.get('--chat-input-height');
        const contentBox = this.computed.boxSizing !== 'border-box';
        const auto = LINE + this.pad + this.frame;  // rows="1"
        const declared = set ? parseFloat(set) + (contentBox ? this.pad : 0) : auto;
        const max = parseFloat(this.computed.maxHeight);
        return Math.min(Number.isNaN(max) ? Infinity : max + (contentBox ? this.pad : 0), Math.max(32, declared));
    }
    get clientHeight() { return this.width ? Math.round(this.borderBox - this.frame) : 0; }
    get scrollHeight() { return this.width ? Math.round(Math.max(this.borderBox - this.frame, this.rows * LINE + this.pad)) : 0; }
    get scrollTop() { return this._scrollTop; }
    // A write that moves the scroll owes a `scroll` event, as an engine sends one after the task that wrote it.
    set scrollTop(value) {
        const top = Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight));
        if (top !== this._scrollTop) this.scrollOwed = true;
        this._scrollTop = top;
    }
}

/* A probe textarea laid out like an engine's content sizing: `a a` is two 10px lines
   with 2px padding at either edge. `placeholder` says what that engine does with a
   placeholder-only field: `text` sizes it like the same text; `webkit` (26) to its lines
   alone, without padding or max-height. */
function probeDocument(placeholder = 'text') {
    const doc = { probes: [], body: { children: new Set(), append: (el) => doc.body.children.add(el) } };
    doc.createElement = (tag) => {
        const probe = { tag, value: '', placeholder: '', style: { cssText: '', maxHeight: '' },
            remove: () => doc.body.children.delete(probe) };
        Object.defineProperty(probe, 'offsetHeight', { get: () => {
            assert.ok(doc.body.children.has(probe), 'measured only while in the document');
            const lines = 2 * 10;
            const max = parseFloat(probe.style.maxHeight) || Infinity;
            if (!probe.value && placeholder === 'webkit') return lines;
            return Math.min(max, lines + 4);
        } });
        doc.probes.push(probe);
        return probe;
    };
    return doc;
}

function installEngine({ fieldSizing = false, placeholder = 'text', fontsStatus = 'loaded' } = {}) {
    const prior = { CSS: globalThis.CSS, ResizeObserver: globalThis.ResizeObserver, getComputedStyle: globalThis.getComputedStyle,
        requestAnimationFrame: globalThis.requestAnimationFrame, cancelAnimationFrame: globalThis.cancelAnimationFrame,
        document: globalThis.document, MutationObserver: globalThis.MutationObserver };
    const fontListeners = new Set();
    globalThis.document = Object.assign(probeDocument(placeholder), { fonts: {
        status: fontsStatus,
        ready: Promise.resolve(),
        addEventListener: (type, fn) => type === 'loading' && fontListeners.add(fn),
        removeEventListener: (type, fn) => type === 'loading' && fontListeners.delete(fn),
    } });
    const mutations = [];
    globalThis.MutationObserver = class {
        constructor(callback) { this.callback = callback; this.targets = []; mutations.push(this); }
        observe(target, options) { this.targets.push([target, options]); }
        disconnect() { this.targets = []; this.disconnected = true; }
    };
    const observers = [];
    const frames = new Map();
    let nextFrame = 1;
    globalThis.CSS = { supports: (property, value) => fieldSizing && property === 'field-sizing' && value === 'content' };
    globalThis.ResizeObserver = class {
        constructor(callback) { this.callback = callback; this.targets = []; observers.push(this); }
        observe(target) { this.targets.push(target); }
        disconnect() { this.targets = []; this.disconnected = true; }
    };
    globalThis.getComputedStyle = (el) => el.computed;
    globalThis.requestAnimationFrame = (fn) => { frames.set(nextFrame, fn); return nextFrame++; };
    globalThis.cancelAnimationFrame = (id) => frames.delete(id);
    return {
        observers,
        mutations,
        // The field's placeholder attribute is rewritten (the language dictionary arriving).
        rewritePlaceholder: () => mutations.forEach((o) => o.targets.some(([, options]) =>
            options.attributeFilter?.includes('placeholder')) && o.callback([{ attributeName: 'placeholder' }])),
        report: () => observers.forEach((o) => o.targets.length && o.callback([])),
        // A loading period: `loading`, then `ready` settles.
        fontsLoaded: async () => { fontListeners.forEach((fn) => fn()); await globalThis.document.fonts.ready; await null; },
        fontListeners,
        flush: () => { const queued = [...frames.values()]; frames.clear(); queued.forEach((fn) => fn()); },
        pending: () => frames.size,
        restore: () => Object.assign(globalThis, prior),
    };
}

const lines = (count, word = 'line') => Array.from({ length: count }, (_, n) => `${word} ${n + 1}`).join('\n');

test('content sizing is chosen only where it sizes a placeholder like the same text', () => {
    const supports = { supports: () => true };
    assert.equal(chatInputSizingMode(supports, probeDocument('text')), 'content');
    // WebKit 26: a wrapped placeholder is sized without its padding and past max-height.
    assert.equal(chatInputSizingMode(supports, probeDocument('webkit')), 'measured');
    const unsupported = probeDocument();
    assert.equal(chatInputSizingMode({ supports: () => false }, unsupported), 'measured');
    assert.equal(unsupported.probes.length, 0, 'no probe without field-sizing');
    assert.equal(chatInputSizingMode(undefined, probeDocument()), 'measured');
    assert.equal(chatInputSizingMode(supports, {}), 'measured', 'no body to lay a probe out in');
    const doc = probeDocument();
    chatInputSizingMode(supports, doc);
    chatInputSizingMode(supports, doc);
    assert.equal(doc.probes.length, 1, 'one probe per document: an engine fact');
    assert.equal(doc.body.children.size, 0, 'the probe is removed');
});

test('the selected mode is what the stylesheet keys on', (t) => {
    for (const fieldSizing of [true, false]) {
        const engine = installEngine({ fieldSizing });
        t.after(engine.restore);
        const field = new Field();
        const sizing = attachChatInputSizing(field);
        assert.equal(sizing.mode, fieldSizing ? 'content' : 'measured');
        assert.equal(field.dataset.sizing, fieldSizing ? 'content' : 'fit');
        engine.restore();
    }
});

test('content sizing writes no height and observes nothing; edits keep the right line in view', (t) => {
    const engine = installEngine({ fieldSizing: true });
    t.after(engine.restore);
    const field = new Field();
    // The engine sizes the field; this model stands in for it at the cap.
    field.props.set('--chat-input-height', '140px');
    const sizing = attachChatInputSizing(field);
    assert.equal(engine.observers.length, 0);
    field.type(lines(9));
    sizing.sync();
    assert.equal(field.scrollTop, field.scrollHeight - field.clientHeight, 'a caret at the end keeps the last line in view');
    field.scrollTop = 0;
    field.type(`Z${lines(9)}`, 1);
    sizing.sync();
    assert.equal(field.scrollTop, 0, 'an edit at the start does not snap to the end');
    field.scrollTop = 20;
    field.type('');
    sizing.sync();
    assert.equal(field.scrollTop, 0, 'an empty field shows its placeholder from the top');
    assert.deepEqual(field.writes, [], 'no height or custom-property writes');
    assert.equal(field.dataset.sizing, 'content');
});

test('the measured fallback fits its text below the computed cap and scrolls at it', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field();
    const sizing = attachChatInputSizing(field);
    field.type(lines(5));
    sizing.sync();
    // Five rows are 126px: under the one CSS cap of 140px (the former script cap was 120px).
    assert.equal(field.style.getPropertyValue('--chat-input-height'), '126px');
    assert.equal(field.dataset.sizing, 'fit');
    assert.equal(field.scrollHeight - field.clientHeight, 0);
    field.type(lines(9));
    sizing.sync();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), '140px');
    assert.equal(field.dataset.sizing, 'capped');
    assert.ok(field.scrollTop > 0 && field.scrollTop === field.scrollHeight - field.clientHeight);
    field.type('short');
    sizing.sync();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), '33px');
    assert.equal(field.dataset.sizing, 'fit');
    assert.equal(field.scrollTop, 0);
    // The cap is whatever the stylesheet computes, not a number in script.
    field.computed.maxHeight = '200px';
    field.type(lines(7));
    sizing.sync();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), '172px');
    assert.equal(field.dataset.sizing, 'fit');
    field.computed.maxHeight = 'none';
    field.type(lines(30));
    sizing.sync();
    assert.equal(field.dataset.sizing, 'fit', 'no max-height never caps');
});

test('the row around the measured field keeps its height while the field is measured, then gets its own back', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    // Where the field lies in the feed's own flow (a question card's answer), its one-row instant would shorten the feed
    // and WebKit clamps the feed's scroll to that length: the passage being read would move.
    const props = new Map([['min-height', '20px']]);
    const row = { offsetHeight: 57, style: { setProperty: (n, v) => props.set(n, v), removeProperty: (n) => props.delete(n),
        getPropertyValue: (n) => props.get(n) || '' } };
    const field = new Field();
    field.parentElement = row;
    const seen = [];
    const measured = Object.getOwnPropertyDescriptor(Field.prototype, 'scrollHeight').get;
    Object.defineProperty(field, 'scrollHeight', { get() { seen.push(props.get('min-height')); return measured.call(this); } });
    const sizing = attachChatInputSizing(field);
    field.type(lines(3));
    sizing.sync();
    assert.equal(seen[0], '57px', 'the measuring read happens while the row is held at its height');
    assert.equal(props.get('min-height'), '20px', 'its own min-height is back');
    props.delete('min-height');
    field.type(lines(4));
    sizing.sync();
    assert.equal(props.has('min-height'), false, 'a row without one gets none');
    // A field with no row (a detached measure) still measures.
    const alone = new Field();
    attachChatInputSizing(alone).sync();
    assert.equal(alone.dataset.sizing, 'fit');
});

test('the measured height converts to the declared box', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const contentBox = new Field({ style: { boxSizing: 'content-box' } });
    attachChatInputSizing(contentBox).sync();
    assert.equal(contentBox.style.getPropertyValue('--chat-input-height'), '23px', 'padding is outside a content box');
    const bordered = new Field({ style: { borderTopWidth: '1px', borderBottomWidth: '1px' } });
    const sizing = attachChatInputSizing(bordered);
    bordered.type(lines(2));
    sizing.sync();
    assert.equal(bordered.style.getPropertyValue('--chat-input-height'), `${Math.round(2 * LINE + 10) + 2}px`);
});

test('a hidden field pins nothing and its reveal measures; only a new width re-measures', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field({ width: 0 });
    const sizing = attachChatInputSizing(field);
    field.type(lines(3, 'a longer line of draft text'));
    sizing.sync();
    assert.deepEqual(field.writes, [], 'a hidden draft is not collapsed to a zero-height box');
    field.width = 400;  // the panel is shown
    engine.report();
    assert.deepEqual(field.writes, [], 'the write waits for the next frame');
    engine.report();
    assert.equal(engine.pending(), 1, 'reports coalesce into one frame');
    engine.flush();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), '80px');
    const written = field.writes.length;
    engine.report();  // the height just written reports back at the same width
    engine.flush();
    assert.equal(field.writes.length, written, 'a height-only report is ignored');
    field.width = 120;  // e.g. the busy Send label narrows the field
    engine.report();
    engine.flush();
    assert.ok(parseFloat(field.style.getPropertyValue('--chat-input-height')) > 80);
});

test('a field laid out at attach is measured in its first frame, with no observer report', async (t) => {
    // An engine may send no first report for a field already laid out: Linux WebKit left Main's empty field at its
    // unmeasured 33.2 px until the model strip opened, and the composer moved 0.2 px then. Attach asks one frame itself,
    // once its caller has finished building.
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field();
    attachChatInputSizing(field);
    assert.equal(field.borderBox, 33.2, 'unmeasured, one row is its line height and padding');
    assert.equal(engine.pending(), 0, 'nothing is asked while the caller is still building');
    await null;
    assert.equal(engine.pending(), 1, 'attach asks one frame');
    engine.flush();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), '33px', 'the first frame writes the whole-pixel height');
    engine.report();
    engine.flush();
    assert.equal(field.writes.filter(([name]) => name === '--chat-input-height').length, 1,
        'a later report at the same width writes nothing');
});

test('a draft measured at attach is not written again by the first frame', async (t) => {
    // A restored draft is measured by sync() before the microtask: the first frame then finds the same width and cap.
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field();
    const sizing = attachChatInputSizing(field);
    field.type(lines(3));
    sizing.sync();
    await null;
    engine.flush();
    assert.equal(field.writes.filter(([name]) => name === '--chat-input-height').length, 1, 'one write for the draft');
});

test('a content-sized field and a hidden one ask no first frame', async (t) => {
    // The first frame is the measured mode's alone: in content mode a measurement would pin a height the engine keeps
    // growing, and a hidden field has no width to wrap at until its reveal reports.
    for (const [label, options, field] of [['content', { fieldSizing: true }, new Field()],
        ['hidden', {}, new Field({ width: 0 })]]) {
        const engine = installEngine(options);
        try {
            attachChatInputSizing(field);
            await null;
            assert.equal(engine.pending(), 0, `${label}: no frame is asked`);
            engine.flush();
            assert.deepEqual(field.writes, [], `${label}: nothing is written`);
        } finally { engine.restore(); }
    }
});

test('a font that finishes loading re-measures the same width once, in a frame', async (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field();
    const sizing = attachChatInputSizing(field);
    field.type('a line that fits the proportional face');
    sizing.sync();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), '33px');
    engine.flush();
    const written = field.writes.length;
    field.charWidth = 3 * CHAR;  // the loaded face is wider: the same text wraps to three rows
    await engine.fontsLoaded();
    await engine.fontsLoaded();
    assert.equal(engine.pending(), 1, 'one frame for any number of loading periods before it');
    engine.flush();
    assert.equal(field.writes.length, written + 1);
    assert.equal(field.style.getPropertyValue('--chat-input-height'), `${Math.round(3 * LINE + 10)}px`);
    sizing.dispose();
    assert.equal(engine.fontListeners.size, 0, 'dispose removes the font listener');
});

test('a loading period that settles after dispose schedules nothing', async (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field();
    const sizing = attachChatInputSizing(field);
    let settle;
    globalThis.document.fonts.ready = new Promise((resolve) => { settle = resolve; });
    engine.fontListeners.forEach((fn) => fn());
    sizing.dispose();
    settle();
    await null;
    await null;
    assert.equal(engine.pending(), 0);
    assert.deepEqual(field.writes, []);
});

test('content sizing adds no font listener or observer', (t) => {
    const engine = installEngine({ fieldSizing: true, fontsStatus: 'loading' });
    t.after(engine.restore);
    attachChatInputSizing(new Field());
    assert.equal(engine.fontListeners.size, 0);
    assert.equal(engine.observers.length, 0);
    assert.equal(engine.mutations.length, 0);
});

test('an engine whose content sizing cuts a placeholder measures', (t) => {
    const engine = installEngine({ fieldSizing: true, placeholder: 'webkit' });
    t.after(engine.restore);
    const field = new Field();
    const sizing = attachChatInputSizing(field);
    assert.equal(sizing.mode, 'measured');
    assert.equal(field.dataset.sizing, 'fit');
    field.type(lines(3));
    sizing.sync();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), `${Math.round(3 * LINE + 10)}px`);
});

test('a font loading period already running when the field attaches re-measures as it settles', async (t) => {
    const engine = installEngine({ fontsStatus: 'loading' });
    t.after(engine.restore);
    let settle;
    globalThis.document.fonts.ready = new Promise((resolve) => { settle = resolve; });
    const field = new Field();
    const sizing = attachChatInputSizing(field);
    field.type('a line that fits the proportional face');
    sizing.sync();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), '33px');
    field.charWidth = 3 * CHAR;  // the face that was loading is wider
    settle();
    await null;
    await null;
    assert.equal(engine.pending(), 1);
    engine.flush();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), `${Math.round(3 * LINE + 10)}px`);
});

test('a placeholder rewritten in place re-measures in a frame; dispose stops it', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field();
    const sizing = attachChatInputSizing(field);
    sizing.sync();
    engine.flush();
    const written = field.writes.length;
    engine.rewritePlaceholder();
    assert.equal(engine.pending(), 1, 'the write waits for the next frame');
    engine.flush();
    assert.equal(field.writes.length, written + 1, 'the same width, measured again');
    sizing.dispose();
    assert.ok(engine.mutations[0].disconnected);
    engine.rewritePlaceholder();
    assert.equal(engine.pending(), 0);
});

test('a sub-pixel width change that keeps clientWidth still rewraps', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field({ width: 400.4 });
    const sizing = attachChatInputSizing(field);
    field.type('x'.repeat(49));  // 49 advances fit 392.4px of text width, not 391.8px
    sizing.sync();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), '33px');
    field.width = 399.8;  // e.g. a window narrowed by one device pixel at 125%
    assert.equal(field.clientWidth, 400, 'the rounded width did not change');
    engine.report();
    engine.flush();
    assert.equal(field.style.getPropertyValue('--chat-input-height'), `${Math.round(2 * LINE + 10)}px`);
});

test('a width change keeps a capped selection and its scroll place', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field();
    const sizing = attachChatInputSizing(field);
    field.type(lines(12));
    sizing.sync();
    field.selectionStart = 2;
    field.selectionEnd = 6;
    field.scrollTop = 0;
    field.width = 300;
    engine.report();
    engine.flush();
    assert.equal(field.dataset.sizing, 'capped');
    assert.deepEqual([field.selectionStart, field.selectionEnd, field.scrollTop], [2, 6, 0]);
    // An edit with the caret mid-text keeps the place the engine scrolled to.
    field.scrollTop = 40;
    field.type(`x${lines(12)}`, 3);
    sizing.sync();
    assert.equal(field.scrollTop, 40);
});

test('dispose disconnects, cancels a queued frame and makes later calls inert', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const field = new Field();
    const sizing = attachChatInputSizing(field);
    field.width = 300;
    engine.report();
    assert.equal(engine.pending(), 1);
    sizing.dispose();
    assert.equal(engine.pending(), 0);
    assert.ok(engine.observers[0].disconnected);
    field.type(lines(4));
    sizing.sync();
    engine.report();
    engine.flush();
    assert.deepEqual(field.writes, []);
    sizing.dispose();
});

test('a caret-following field hears caret moves without an edit while attached, and only then', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const heard = () => { const set = new Map();
        return { set, addEventListener: (type, fn) => set.set(type, fn), removeEventListener: (type, fn) => set.get(type) === fn && set.delete(type) }; };
    const doc = heard(), field = Object.assign(new Field(), heard(), { ownerDocument: doc });
    const plain = Object.assign(new Field(), heard(), { ownerDocument: heard() });
    attachChatInputSizing(plain).dispose();
    assert.equal(plain.set.size + plain.ownerDocument.set.size, 0, 'a field that follows no caret hears none of it');
    const sizing = attachChatInputSizing(field, { followCaret: true });
    assert.deepEqual([[...field.set.keys()].sort(), [...doc.set.keys()]], [['keyup', 'pointerup', 'scroll'], ['selectionchange']]);
    doc.set.get('selectionchange')(); // nothing focused: nothing to note, nothing thrown
    sizing.dispose();
    assert.equal(field.set.size + doc.set.size, 0, 'dispose removes every caret listener');
});

test('a viewport resize that moves the cap re-measures the same width in a frame, one that moves nothing writes nothing', (t) => {
    const priorWindow = globalThis.window;
    t.after(() => { globalThis.window = priorWindow; });
    const resizable = () => ({ heard: new Set(),
        addEventListener(type, fn) { if (type === 'resize') this.heard.add(fn); },
        removeEventListener(type, fn) { if (type === 'resize') this.heard.delete(fn); },
        resize() { this.heard.forEach((fn) => fn()); } });
    for (const fieldSizing of [false, true]) {
        const engine = installEngine({ fieldSizing });
        t.after(engine.restore);
        globalThis.window = Object.assign(resizable(), { visualViewport: resizable() });
        const field = new Field();
        const sizing = attachChatInputSizing(field);
        if (fieldSizing) {
            assert.equal(globalThis.window.heard.size + globalThis.window.visualViewport.heard.size, 0,
                'the engine sizes a content field: nothing to hear');
            engine.restore();
            continue;
        }
        field.type(lines(5));
        sizing.sync();
        assert.equal(field.dataset.sizing, 'fit');
        // A resize that moves neither the width nor the cap writes nothing.
        const quiet = field.writes.length;
        globalThis.window.visualViewport.resize();
        engine.flush();
        assert.equal(field.writes.length, quiet, 'nothing moved: nothing measured');
        // The phone keyboard rises in a short viewport: a quarter of it caps the field, the width unchanged.
        field.computed.maxHeight = '62px';
        globalThis.window.visualViewport.resize();
        globalThis.window.resize();
        assert.equal(engine.pending(), 1, 'one frame for both sources');
        engine.flush();
        assert.equal(field.dataset.sizing, 'capped');
        assert.equal(field.style.getPropertyValue('--chat-input-height'), '62px');
        sizing.dispose();
        assert.equal(globalThis.window.heard.size + globalThis.window.visualViewport.heard.size, 0);
        engine.restore();
    }
});

test('a fold narrowing the field around a middle caret lays out once a frame, and only through the caret\'s line', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const doc = globalThis.document;
    // The caret probe: text wrapped at the probe's width; the caret's top is the rows wrapped above it.
    const rowsAbove = (text, width) => {
        const perLine = Math.max(1, Math.floor(width / CHAR)), parts = text.split('\n'), last = parts.pop();
        return parts.reduce((sum, line) => sum + Math.max(1, Math.ceil(line.length / perLine)), 0)
            + Math.floor(last.length / perLine);
    };
    const laid = [];
    let probe = null;
    const create = doc.createElement;
    doc.createElement = (tag) => (tag !== 'div' ? create(tag) : (probe = Object.assign(create(tag),
        { append() {}, getBoundingClientRect: () => ({ top: 0 }) })));
    doc.createTextNode = (data) => { laid.push(data.length); return { data }; };
    doc.createRange = () => ({ setStart(node, offset) { this.before = node.data.slice(0, offset); }, collapse() {},
        getBoundingClientRect() { return { top: rowsAbove(this.before, parseFloat(probe.style.width)) * LINE }; } });
    const heard = new Map();
    const field = Object.assign(new Field({ style: { lineHeight: `${LINE}px`, paddingLeft: '4px', paddingRight: '4px' } }),
        { ownerDocument: doc, addEventListener: (type, fn) => heard.set(type, fn), removeEventListener: (type) => heard.delete(type) });
    doc.activeElement = field;
    const sizing = attachChatInputSizing(field, { followCaret: true });
    // Seven lines above the caret, each a little shorter: one more of them takes a third row at each narrower width.
    const long = [96, 94, 90, 88, 86, 84, 80];
    const draft = Array.from({ length: 40 }, (_, n) => `${String(n).padStart(2, '0')} ${n < long.length ? 'w'.repeat(long[n] - 3) : 'word '.repeat(12)}`).join('\n');
    const at = draft.indexOf('\n20 ') + 11, lineEnd = draft.indexOf('\n', at) + 1;
    field.type(draft, at);
    sizing.sync();
    // The caret's line the last in view: every row added above it takes it out, and the frame scrolls it back.
    field.scrollTop = 5 + rowsAbove(draft.slice(0, at), field.clientWidth - 8) * LINE + LINE + 5 - field.clientHeight;
    heard.get('scroll')();
    field.scrollOwed = false;
    const perFrame = [];
    let corrections = 0;
    for (const width of [390, 380, 370, 360, 350, 340, 330]) { // the capsule row folding over 300 ms
        const before = laid.length;
        field.width = width;
        engine.report();
        engine.flush();
        perFrame.push(laid.length - before);
        const top = 5 + rowsAbove(draft.slice(0, at), field.clientWidth - 8) * LINE;
        assert.ok(top >= field.scrollTop - 1 && top + LINE <= field.scrollTop + field.clientHeight + 1, `caret in view at ${width}`);
        // The frame's own correction scrolled the field: its scroll event arrives before the next frame.
        if (field.scrollOwed) { field.scrollOwed = false; corrections += 1; heard.get('scroll')(); }
    }
    assert.equal(corrections, 7, 'each narrower width scrolls the field to keep the caret');
    assert.deepEqual(perFrame, [2, 1, 1, 1, 1, 1, 1], 'the old width\'s line is the frame before\'s measurement, a correction\'s own scroll or not');
    assert.ok(laid.every((length) => length === lineEnd), 'the text through the caret\'s line, not the whole draft');
    sizing.dispose();
});

test('a program giving the field its focus back shows the caret\'s line once; a later read stays the reader\'s (#4636)', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const doc = globalThis.document;
    const heard = new Map();
    const field = Object.assign(new Field({ style: { lineHeight: `${LINE}px` } }),
        { ownerDocument: doc, addEventListener: (type, fn) => heard.set(type, fn), removeEventListener: (type) => heard.delete(type) });
    const sizing = attachChatInputSizing(field, { followCaret: true });
    field.type('A draft\nwith a second line\nand a third');
    sizing.sync();  // read back: the field unfocused, its three lines whole under the resting cap
    const tailShown = () => field.scrollTop + field.clientHeight >= field.scrollHeight - 5 - 1;
    // Reply's focus comes back as the typing room caps the field, and WebKit announces no caret for it: the frame
    // alone leaves the field at its first line.
    doc.activeElement = field;
    field.computed.maxHeight = '33px';
    engine.report();
    engine.flush();
    assert.deepEqual([field.dataset.sizing, field.scrollTop, tailShown()], ['capped', 0, false]);
    revealCaret(field);
    engine.flush();
    assert.ok(tailShown(), 'the caret\'s line in sight once the program asks');
    // The reader then reads the draft's first line: later frames leave the field where they put it.
    field.scrollTop = 0;
    heard.get('scroll')();
    engine.report();
    engine.flush();
    assert.equal(field.scrollTop, 0, 'no snap back to the caret');
    // A field without the focus, and a disposed one, ask nothing.
    doc.activeElement = null;
    revealCaret(field);
    engine.flush();
    assert.equal(field.scrollTop, 0);
    sizing.dispose();
    revealCaret(field);
    assert.equal(engine.pending(), 0);
});

test('the caret\'s line is shown while half of its line box is inside the field', () => {
    const view = { top: 911, height: 33 };
    // Linux Chromium's own reveal: the caret's shorter box at the top edge, its line box 1.3 px above it.
    assert.equal(caretRowShown(view, 909.7, LINE), true);
    assert.equal(caretRowShown(view, 911 - LINE / 2, LINE), true, 'half above the top edge');
    assert.equal(caretRowShown(view, 911 - LINE / 2 - 1, LINE), false, 'more than half above it');
    assert.equal(caretRowShown(view, 911 + 33 - LINE / 2 + 1, LINE), false, 'more than half below the bottom edge');
    assert.equal(caretRowShown(view, 911 + 33, LINE), false, 'wholly below');
});

test('a middle caret the engine revealed by its own box, its line just above the top edge, is kept as the field narrows', (t) => {
    const engine = installEngine();
    t.after(engine.restore);
    const doc = globalThis.document;
    const rowsAbove = (text, width) => {
        const perLine = Math.max(1, Math.floor(width / CHAR)), parts = text.split('\n'), last = parts.pop();
        return parts.reduce((sum, line) => sum + Math.max(1, Math.ceil(line.length / perLine)), 0)
            + Math.floor(last.length / perLine);
    };
    let probe = null;
    const create = doc.createElement;
    doc.createElement = (tag) => (tag !== 'div' ? create(tag) : (probe = Object.assign(create(tag),
        { append() {}, getBoundingClientRect: () => ({ top: 0 }) })));
    doc.createTextNode = (data) => ({ data });
    doc.createRange = () => ({ setStart(node, offset) { this.before = node.data.slice(0, offset); }, collapse() {},
        getBoundingClientRect() { return { top: rowsAbove(this.before, parseFloat(probe.style.width)) * LINE }; } });
    const heard = new Map();
    const field = Object.assign(new Field({ style: { lineHeight: `${LINE}px`, paddingLeft: '4px', paddingRight: '4px' } }),
        { ownerDocument: doc, addEventListener: (type, fn) => heard.set(type, fn), removeEventListener: (type) => heard.delete(type) });
    doc.activeElement = field;
    const sizing = attachChatInputSizing(field, { followCaret: true });
    const draft = [...Array.from({ length: 8 }, () => 'w'.repeat(90)), ...Array.from({ length: 20 }, (_, n) => `Line ${n}.`)].join('\n');
    const at = draft.indexOf('Line 9.');
    field.type(draft, at);
    sizing.sync();
    const lineTop = (width) => 5 + rowsAbove(draft.slice(0, at), width - 8) * LINE;
    field.scrollTop = lineTop(field.clientWidth) + 1.3;
    heard.get('scroll')();
    const revealed = field.scrollTop;
    field.width = 330;  // the busy Send narrows the row: the long lines above take more rows
    engine.report();
    engine.flush();
    const top = lineTop(field.clientWidth);
    assert.ok(top > revealed + field.clientHeight, 'the narrower wrap took it out of the old place');
    assert.ok(top >= field.scrollTop - 1 && top + LINE <= field.scrollTop + field.clientHeight + 1, 'scrolled back, whole');
    sizing.dispose();
});

test('the keyboard going away without a resize gives a capped draft its resting cap back in a frame', (t) => {
    // When the keyboard layout releases its cap the CSS limit returns to 140px with no resize. This owner's
    // written 62px does not itself notify a ResizeObserver; the viewport owner decides when to release the cap.
    for (const fieldSizing of [false, true]) {
        const engine = installEngine({ fieldSizing });
        t.after(engine.restore);
        const body = globalThis.document.body;
        const hears = () => engine.mutations.filter((o) => o.targets.some(([target, options]) => target === body
            && options.attributeFilter?.includes('class')));
        const field = new Field({ style: { maxHeight: '62px' } });
        const sizing = attachChatInputSizing(field);
        if (fieldSizing) {
            assert.equal(hears().length, 0, 'the engine sizes a content field to its live cap: nothing to hear');
            engine.restore();
            continue;
        }
        field.type(lines(12));
        sizing.sync();
        assert.equal(field.style.getPropertyValue('--chat-input-height'), '62px');
        assert.equal(hears().length, 1, 'a measured field hears the body class that scopes its cap');
        field.computed.maxHeight = '140px';
        hears()[0].callback([{ attributeName: 'class' }]);
        engine.flush();
        assert.equal(field.dataset.sizing, 'capped');
        assert.equal(field.style.getPropertyValue('--chat-input-height'), '140px', 'the resting cap, without an edit');
        // A class change that moves no cap (the drawer, a Project) writes nothing.
        const quiet = field.writes.length;
        hears()[0].callback([{ attributeName: 'class' }]);
        engine.flush();
        assert.equal(field.writes.length, quiet);
        const observer = hears()[0];
        sizing.dispose();
        assert.ok(observer.disconnected, 'dispose stops listening');
        engine.restore();
    }
});
