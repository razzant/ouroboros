// The row of capsules folds while the owner reads back through a room's history (composer_fold.js, owner 19.10 2A):
// a run of reading back folds it and ☰ lands on the field's last line beside "+", whatever the folded field's height and
// a reply staged inside the field; the way down, the latest, the field's focus, an open capsule, another layout and the end of
// the room bring it back; a focused field keeps it; history paged in or let go, rows arriving or growing and a hidden
// typing row move nothing, and a press on another control is that control's. Unless the owner's own gesture took the room
// off its newest row (not a swipe begun in a card's frame, which the feed never sees, nor the app's own navigation such
// as the waiting pill's jump) no scroll is the owner reading back. A short keyboard room folds it with the field focused
// (owner 9.11) until the keyboard goes down or the room grows; an open capsule keeps it.
// Real frames are in the browser lane (tests/test_composer_fold_browser.py).
import assert from 'node:assert/strict';
import test from 'node:test';
import { FOLD, composerHeightAtRest, createComposerFold, shortRoom, syncShortRoom } from '../modules/composer_fold.js';

function rig({ stack = true } = {}) {
    const timers = new Map();
    let timerId = 0;
    const listeners = new Map();
    const on = (target) => (type, fn) => listeners.set(`${target}:${type}`, fn);
    const off = (target) => (type, fn) => { if (listeners.get(`${target}:${type}`) === fn) listeners.delete(`${target}:${type}`); };
    // The newest row lies 90px under the visible bottom: the owner has read back a little already.
    const rowAt = (bottom) => ({ bottom, getClientRects: () => [1], getBoundingClientRect() { return { bottom: this.bottom }; } });
    const newest = rowAt(900);
    const rows = [newest];  // every row a scroll moves
    const typing = { getClientRects: () => [], getBoundingClientRect: () => ({ bottom: 0 }), previousElementSibling: newest };
    const feed = {
        lastElementChild: typing, scrollHeight: 6000, clientHeight: 810, scrollTop: 5190,
        getBoundingClientRect: () => ({ bottom: 810 }), addEventListener: on('feed'), removeEventListener: off('feed'),
    };
    // The field's box (.chat-field) lies the wrap's gap (8px) under the line; a staged reply's strip makes it taller.
    const field = { top: 725, height: 52, getBoundingClientRect() { return { top: this.top, height: this.height }; },
        get offsetHeight() { return this.height; } };
    // "+" rides on the field's last line: its centre 24px above the field's bottom, whatever the field holds.
    const plus = { getBoundingClientRect: () => ({ top: field.top + field.height - 24 - 18, height: 36 }) };
    const input = { name: 'textarea' };  // the field the owner writes in
    const menu = { getBoundingClientRect: () => ({ top: 685, height: 32 }), contains: (el) => el === menu };
    const swarm = { name: 'swarm' };  // a capsule of the row, hidden while it is folded
    const props = new Map();
    // The row's line as it stands: its box and its bottom margin (both mid-motion while the line comes back).
    const line = { top: 685, height: 32, margin: 0 };
    const row = {
        dataset: {}, open: false,
        getBoundingClientRect: () => ({ top: line.top, height: line.height }),
        contains: (el) => el === menu || el === swarm,
        querySelector(selector) {
            if (selector.includes('composer-menu')) return menu;
            if (selector.includes('data-open')) return this.open ? {} : null;
            return null;
        },
    };
    const wrap = {
        dataset: {}, offsetHeight: 120, inside: new Set([field]),
        style: { setProperty: (k, v) => props.set(k, v), removeProperty: (k) => props.delete(k) },
        contains(el) { return this.inside.has(el); },
        querySelector: (selector) => ({ '.chat-field': field, '[data-composer-plus]': plus, textarea: input })[selector] || null,
        addEventListener: on('wrap'), removeEventListener: off('wrap'),
    };
    const keys = new Set();
    const doc = { activeElement: null, body: { classList: { contains: (c) => keys.has(c) } } };
    const observers = [];
    const win = {
        requestAnimationFrame: (fn) => { fn(); return 0; },
        cancelAnimationFrame: () => {},
        setTimeout: (fn, ms) => { timerId += 1; timers.set(timerId, fn); return timerId; },
        clearTimeout: (id) => { timers.delete(id); },
        getComputedStyle: (el) => (el === row ? { marginBottom: `${line.margin}px` } : { rowGap: '8px' }),
        ResizeObserver: class {
            constructor(fn) { this.fn = fn; this.targets = new Set(); observers.push(this); }
            observe(el) { this.targets.add(el); }
            disconnect() { this.targets.clear(); }
        },
    };
    // A layout pass changed `el`'s size: its observers hear of it.
    const resize = (el) => { for (const o of observers) if (o.targets.has(el)) o.fn([{ target: el }]); };
    const env = { stack, layout: null, readingBack: true, short: false };
    const fold = createComposerFold({ feed, wrap, row, win, doc, isStack: () => env.stack,
        onLayout: (fn) => { env.layout = fn; return () => { env.layout = null; }; }, readingBack: () => env.readingBack,
        short: () => env.short });
    // The owner's finger moves the feed: reading back brings every row further down and the scroll off its end.
    const scroll = (down, by = 30) => {
        for (const r of rows) r.bottom += down ? by : -by;
        feed.scrollTop -= down ? by : -by;
        listeners.get('feed:scroll')?.();
    };
    // A row becomes the newest one with a box (a message or a newer page arriving, the newest page let go), and the
    // feed's content changes by `grow` px; no scroll is the owner's.
    const newestIs = (r, grow) => { rows.push(r); typing.previousElementSibling = r; feed.scrollHeight += grow; };
    const runTimers = () => { for (const [id, fn] of [...timers]) { timers.delete(id); fn(); } };
    return { fold, feed, wrap, row, line, field, input, menu, swarm, newest, rowAt, newestIs, props, doc, keys, env,
        listeners, scroll, runTimers, resize, observers };
}

test('reading back folds the row, ☰ lands on the field\'s last line, and the way down brings it back', () => {
    const r = rig();
    r.scroll(true);  // the first read is the baseline
    r.scroll(true);
    assert.equal('folded' in r.wrap.dataset, false, 'one step of 30px is not a run');
    r.scroll(true);
    assert.equal(r.fold.folded(), true, 'a run of 60px folds it');
    assert.equal('folded' in r.wrap.dataset, true);
    assert.equal(r.props.get('--fold-row-h'), '32px', 'the line collapses from its own height');
    assert.equal(r.props.get('--fold-menu-dy'), `${52 - 24 - 16}px`, 'down to the field\'s last line, less its own centre on the line');
    r.scroll(false);
    assert.equal(r.fold.folded(), true, 'one step back is not a run');
    r.scroll(false);
    assert.equal(r.fold.folded(), false, 'a run toward the latest brings it back');
    assert.equal('fold' in r.wrap.dataset, true, 'and holds its height until the motion is over');
    r.runTimers();
    assert.equal('fold' in r.wrap.dataset, false);
    assert.equal(r.props.size, 0, 'then lets go of it');
    assert.ok(FOLD.run <= 60 && FOLD.away < 90, 'the fixture reads past both bounds');
});

test('folded, ☰ waits on the field\'s last line whatever its height, a reply staged inside the field included', () => {
    const r = rig();
    for (let i = 0; i < 3; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true);
    assert.equal(r.props.get('--fold-menu-dy'), '12px', 'a field of one line: down to its line, less ☰\'s centre on the line');
    // Folded, the field is narrower by ☰'s place: a draft of several lines wraps into one more, its bottom staying.
    r.field.height = 75;
    r.resize(r.field);
    assert.equal(r.props.get('--fold-menu-dy'), `${75 - 24 - 16}px`, '☰ follows the field\'s last line, beside "+"');
    r.scroll(false);
    r.scroll(false);
    r.field.height = 52;
    r.resize(r.field);
    r.runTimers();
    assert.equal(r.fold.folded(), false);
    assert.equal(r.props.has('--fold-menu-dy'), false, 'back, the row is ☰\'s line again');
    // A reply staged: its strip (56px) is the field's first line, so the field is taller and still right under the line.
    r.field.height = 52 + 56;
    for (let i = 0; i < 3; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true);
    assert.equal(r.props.get('--fold-menu-dy'), `${52 + 56 - 24 - 16}px`, 'past the strip, down to the last line');
    r.field.height = 75 + 56;
    r.resize(r.field);
    assert.equal(r.props.get('--fold-menu-dy'), `${75 + 56 - 24 - 16}px`);
});

test('a reply cancelled or staged while the line is still held: the next fold reads the field again', () => {
    const r = rig();
    r.field.height = 52 + 56;  // a reply staged: its strip (56px) is the field's first line
    for (let i = 0; i < 3; i += 1) r.scroll(true);
    assert.equal(r.props.get('--fold-menu-dy'), `${52 + 56 - 24 - 16}px`);
    // × on the strip: the strip goes and the field takes the focus (chat_reply.js), which brings the row back.
    const back = () => {
        r.doc.activeElement = r.input;
        r.listeners.get('wrap:focusin')({ target: r.input });
        assert.equal(r.fold.folded(), false);
        r.doc.activeElement = null;  // and the owner leaves the field again
    };
    back();
    // Reading back before FOLD.settle (no timer runs): the line is still held and comes back mid-motion (20px of its 32,
    // a margin of -3px); the field, without the strip now, lies right under it.
    Object.assign(r.line, { height: 20, margin: -3 });
    Object.assign(r.field, { top: 685 + 20 - 3 + 8, height: 52 });
    for (let i = 0; i < 3; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true);
    assert.equal('fold' in r.wrap.dataset, true, 'the line is still the held one');
    assert.equal(r.props.get('--fold-menu-dy'), `${52 - 24 - 16}px`, 'the strip is gone: down to the one line, not past a strip');
    // A reply staged inside the hold: the field is taller again.
    back();
    r.field.height = 52 + 56;
    for (let i = 0; i < 3; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true);
    assert.equal(r.props.get('--fold-menu-dy'), `${52 + 56 - 24 - 16}px`, 'past the new strip, to the last line');
});

test('at the latest the row stays; a wobble, older history above and the hidden typing row move nothing', () => {
    const r = rig();
    r.feed.scrollTop = r.feed.scrollHeight - r.feed.clientHeight - 2;  // at the end
    for (let i = 0; i < 4; i += 1) { r.newest.bottom += 30; r.listeners.get('feed:scroll')(); }
    assert.equal(r.fold.folded(), false, 'at the latest the row is always there');
    r.feed.scrollTop = 4000;
    r.scroll(true, 0);
    for (let i = 0; i < 6; i += 1) r.scroll(i % 2 === 0, 20);
    assert.equal(r.fold.folded(), false, 'reading back and forth by a little never folds it');
    // Older history prepended above: the scroll position jumps, the newest row stays where it was.
    for (let i = 0; i < 3; i += 1) { r.feed.scrollTop += 900; r.feed.scrollHeight += 900; r.listeners.get('feed:scroll')(); }
    assert.equal(r.fold.folded(), false, 'history added above moves nothing');
    r.scroll(true, 50);
    assert.equal(r.fold.folded(), true, 'the reader is read through the hidden typing row, from the newest row with a box');
});

test('while the owner writes, the field holds the focus or a capsule is worked the row stays; the field\'s focus brings it back', () => {
    const r = rig();
    r.keys.add('keyboard-open');
    for (let i = 0; i < 4; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), false, 'writing (the keyboard up): the row stays');
    r.keys.delete('keyboard-open');
    r.doc.activeElement = r.input;
    for (let i = 0; i < 4; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), false, 'the field holding the focus, keyboard or not: the row stays');
    r.doc.activeElement = r.swarm;
    for (let i = 0; i < 4; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), false, 'a focused capsule, which the fold would hide: the row stays');
    r.doc.activeElement = r.menu;
    for (let i = 0; i < 2; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true, '☰ stays in sight folded: its focus keeps nothing');
    r.listeners.get('wrap:focusin')({ target: r.menu });
    assert.equal(r.fold.folded(), true, 'nor does a focus or press on ☰ (or ↓, 📎, Send) move the row under the finger');
    assert.equal(r.listeners.has('wrap:pointerdown'), false, 'a press elsewhere in the composer is its control\'s own');
    r.listeners.get('wrap:focusin')({ target: r.input });
    assert.equal(r.fold.folded(), false, 'the field\'s focus brings it back');
    r.doc.activeElement = null;
    r.row.dataset.ownerSolo = 'effort';
    for (let i = 0; i < 4; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), false, 'a strip open alone: the row stays');
    delete r.row.dataset.ownerSolo;
    for (let i = 0; i < 4; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true);
});

test('history paged in or let go, rows arriving or growing are not the owner\'s reading; the owner\'s own still is', () => {
    const r = rig();
    for (let i = 0; i < 3; i += 1) r.scroll(true, 400);
    assert.equal(r.fold.folded(), true, 'reading back deep into the history folds it');
    // The pager lets the newest page go under the screen: the newest row is now one 1000px higher, still under it.
    r.newestIs(r.rowAt(r.newest.bottom - 1000), -1000);
    assert.ok(r.newest.bottom - 1000 > 810 + 80, 'the fixture: still deep in the history');
    r.scroll(true, 10);
    assert.equal(r.fold.folded(), true, 'a page let go under the screen brings nothing back');
    r.scroll(false);
    r.scroll(false);
    assert.equal(r.fold.folded(), false, 'the way down still brings it back');
    // While the owner heads down, a message (or a newer page) arrives under the screen, then grows.
    const arrived = r.rowAt(r.newest.bottom + 2000);
    r.newestIs(arrived, 2000);
    r.scroll(false, 10);
    assert.equal(r.fold.folded(), false, 'a row arriving under the screen folds nothing');
    arrived.bottom += 160;
    r.feed.scrollHeight += 160;
    r.scroll(false, 10);
    assert.equal(r.fold.folded(), false, 'nor does a row growing (a live card, a long reply)');
    for (let i = 0; i < 3; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true, 'and the owner reading back folds it again');
});

test('only the owner\'s own reading back folds the row: not a frame\'s swipe, not the app\'s navigation', () => {
    const r = rig();
    // A swipe begun in a card's frame (the frame takes the touches, so the feed saw no gesture of the owner's and the room
    // still follows its newest row), or the app's own jump (the waiting pill to a question): the browser moves the feed.
    r.env.readingBack = false;
    for (let i = 0; i < 4; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), false, 'a run of 90px read back without the owner\'s own gesture folds nothing');
    assert.equal('fold' in r.wrap.dataset, false, 'and holds no height for a resize to lay the feed out by');
    r.env.readingBack = true;  // the owner's own gesture on the feed ends following
    for (let i = 0; i < 3; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true, 'the owner\'s own reading back folds it');
    r.env.readingBack = false;  // the waiting pill's next jump, ↓ or a Send
    r.scroll(true);
    assert.equal(r.fold.folded(), false, 'the app\'s navigation brings the row (and the pill on it) back');
});

test('only on a phone; another layout brings the row back; the end of the room clears it', () => {
    const docked = rig({ stack: false });
    for (let i = 0; i < 4; i += 1) docked.scroll(true);
    assert.equal(docked.fold.folded(), false, 'a desk never folds it');
    const r = rig();
    for (let i = 0; i < 4; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true);
    r.env.layout();
    assert.equal(r.fold.folded(), false, 'a layout change brings it back');
    for (let i = 0; i < 4; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true);
    r.fold.destroy();
    assert.equal('folded' in r.wrap.dataset || 'fold' in r.wrap.dataset, false);
    assert.equal(r.props.size, 0);
    assert.equal(['feed:scroll', 'wrap:focusin', 'wrap:pointerdown'].some((k) => r.listeners.has(k)), false, 'no listener stays');
    assert.equal(r.env.layout, null, 'nor the layout watch');
    assert.equal(r.observers.some((o) => o.targets.size), false, 'nor the field\'s observer');
});

test('a short keyboard room folds the row, the field keeping the focus; the keyboard down or more room brings it back', () => {
    const r = rig();
    r.env.short = true;  // the room alone is short (the feed's box says so), with no keyboard
    r.resize(r.feed);
    assert.equal(r.fold.folded(), false, 'without the keyboard a short room keeps the row');
    r.keys.add('keyboard-open');
    r.doc.activeElement = r.input;
    r.resize(r.feed);
    assert.equal(r.fold.folded(), true, 'the keyboard up in a short room folds it, the field keeping the focus');
    assert.equal(r.props.get('--fold-row-h'), '32px', 'from the line\'s own height');
    assert.equal(r.props.get('--fold-menu-dy'), '12px', '☰ to the field\'s last line, beside "+"');
    for (let i = 0; i < 4; i += 1) r.scroll(i % 2 === 1);
    r.listeners.get('wrap:focusin')({ target: r.input });
    assert.equal(r.fold.folded(), true, 'there the feed\'s scroll and the field\'s focus bring nothing back');
    r.env.short = false;  // the keyboard still up, the room taller
    r.resize(r.feed);
    assert.equal(r.fold.folded(), false, 'a roomier keyboard brings it back');
    r.env.short = true;
    r.resize(r.feed);
    assert.equal(r.fold.folded(), true);
    r.keys.delete('keyboard-open');
    r.doc.activeElement = null;
    r.resize(r.feed);
    assert.equal(r.fold.folded(), false, 'the keyboard down brings it back');
    r.row.open = true;  // a capsule open when the keyboard comes up in the short room
    r.keys.add('keyboard-open');
    r.doc.activeElement = r.input;
    r.resize(r.feed);
    assert.equal(r.fold.folded(), false, 'an open capsule is never folded away');
    // Model's Search: its field inside the row holds the focus under the keyboard, its list floating outside the
    // composer. The row is being worked, so it stays for as long as the capsule is open.
    r.doc.activeElement = r.swarm;
    r.resize(r.feed);
    r.listeners.get('feed:scroll')?.();
    assert.equal(r.fold.folded(), false, 'a search typed in the row never loses the row under the keyboard');
    r.doc.activeElement = r.input;
    r.row.open = false;  // closed by a press on the field, which keeps its focus: no focus, scroll or resize follows
    r.fold.sync();       // the capsules' owner asks once the capsule has settled closed
    assert.equal(r.fold.folded(), true, 'a capsule settled closed folds the short room\'s row again');
    r.fold.destroy();
    assert.equal(r.observers.some((o) => o.targets.size), false, 'the feed\'s observer goes too');
});

test('docked under a finger a short keyboard room folds the row too; reading back there never does', () => {
    const r = rig({ stack: false });
    r.env.short = true;
    r.keys.add('keyboard-open');  // a docked room is keyboard-open only under a finger (keyboard_viewport.js)
    r.doc.activeElement = r.input;
    r.resize(r.feed);
    assert.equal(r.fold.folded(), true, 'the keyboard up in a short docked room folds it, the field keeping the focus');
    r.env.short = false;
    r.resize(r.feed);
    assert.equal(r.fold.folded(), false, 'a roomier keyboard brings it back');
    r.keys.delete('keyboard-open');
    r.doc.activeElement = null;
    for (let i = 0; i < 4; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), false, 'reading back folds nothing docked');
});

test('docked, the hidden ☰ holds no place; a turn to the stack folds the short room with ☰ beside "+"', () => {
    const r = rig({ stack: false });
    const shown = r.menu.getBoundingClientRect;
    r.menu.getBoundingClientRect = () => ({ top: 0, height: 0 });  // docked ☰ is not drawn (style.css .mobile-nav-toggle)
    r.env.short = true;
    r.keys.add('keyboard-open');
    r.doc.activeElement = r.input;
    r.resize(r.feed);
    assert.equal(r.fold.folded(), true, 'the short docked room folds its row');
    assert.equal(r.props.has('--fold-menu-dy'), false, 'with no ☰ drawn there is no way down to write');
    // The phone turned upright at once, within the fold's settle: the stack draws ☰, and its short room folds again.
    r.env.stack = true;
    r.menu.getBoundingClientRect = shown;
    r.env.layout();
    assert.equal('fold' in r.wrap.dataset, false, 'another layout lets go of the held fold at once');
    r.resize(r.feed);
    assert.equal(r.fold.folded(), true);
    assert.equal(r.props.get('--fold-menu-dy'), '12px', '☰ measured afresh: down to the field\'s last line, beside "+"');
});

test('docked under a finger a typing room short by height says so; the keyboard down clears it', () => {
    const prior = globalThis.document;
    globalThis.document = { documentElement: { dataset: { layout: 'docked', pointer: 'coarse' } } };
    try {
        const keys = new Set(['keyboard-open']);
        const attrs = new Map();
        // A phone held sideways: 150px of room under a 56px bar leaves 94px, under the 164px a row and a line need.
        const room = { getBoundingClientRect: () => ({ height: 150 }),
            querySelector: (selector) => (selector.includes('page-header') ? { getBoundingClientRect: () => ({ height: 56 }) } : null),
            hasAttribute: (name) => attrs.has(name), getAttribute: (name) => (attrs.has(name) ? attrs.get(name) : null),
            setAttribute: (name, value) => attrs.set(name, value), removeAttribute: (name) => attrs.delete(name),
            ownerDocument: { body: { classList: { contains: (c) => keys.has(c) } }, defaultView: {} } };
        assert.equal(syncShortRoom(room), true, 'the docked keyboard room is short');
        assert.equal(room.getAttribute('data-short-room'), '');
        keys.clear();
        assert.equal(syncShortRoom(room), true, 'the keyboard down: no short room');
        assert.equal(room.getAttribute('data-short-room'), null);
    } finally {
        globalThis.document = prior;
    }
});

test('a typing room, short or not, says when what floats above its composer has no band under its bar, wherever ↓ itself stands; with the band or the keyboard down it does not', () => {
    const prior = globalThis.document;
    globalThis.document = { documentElement: { dataset: { layout: 'docked', pointer: 'coarse' } } };
    try {
        const keys = new Set(['keyboard-open']);
        const attrs = new Map();
        // What floats stands ↓'s 44px and --space-2's 8px above the composer's top: at 16px, inside the bar's 64px band,
        // where ↓ floats too (a short room).
        const place = { room: 150, wrapTop: 68, downTop: 16 };
        const bar = { getBoundingClientRect: () => ({ height: 64, bottom: 64 }) };
        const down = { getBoundingClientRect: () => ({ top: place.downTop, height: 44 }) };
        const wrap = { getBoundingClientRect: () => ({ top: place.wrapTop }),
            querySelector: (selector) => (selector.includes('scroll-bottom') ? down : null) };
        const room = { getBoundingClientRect: () => ({ height: place.room }),
            querySelector: (selector) => (selector.includes('input-wrap') ? wrap : selector.includes('page-header') ? bar : null),
            hasAttribute: (name) => attrs.has(name), getAttribute: (name) => (attrs.has(name) ? attrs.get(name) : null),
            setAttribute: (name, value) => attrs.set(name, value), removeAttribute: (name) => attrs.delete(name),
            ownerDocument: { body: { classList: { contains: (c) => keys.has(c) } },
                defaultView: { getComputedStyle: () => ({ getPropertyValue: (name) => (name === '--space-2' ? ' 8px' : '') }) } } };
        const marks = () => [attrs.get('data-short-room') ?? null, attrs.get('data-floats-in-bar') ?? null];
        syncShortRoom(room);
        assert.deepEqual(marks(), ['', ''], 'no band under the bar');
        Object.assign(place, { wrapTop: 130, downTop: 78 });  // the composer lower: what floats stands below the bar
        syncShortRoom(room);
        assert.deepEqual(marks(), ['', null], 'the band back');
        // A taller room (172px under the bar: not short) whose staged reply raised its wide docked composer, ↓ among its
        // capsules below the bar: Back to reading and an offer would stand at 40px, in the bar's band; ↓ stays.
        Object.assign(place, { room: 236, wrapTop: 92, downTop: 98 });
        syncShortRoom(room);
        assert.deepEqual(marks(), [null, 'beside'], 'taller, no band; ↓ among the capsules');
        place.downTop = 40;  // a narrower composer: ↓ above it, in the band too
        syncShortRoom(room);
        assert.deepEqual(marks(), [null, ''], 'taller, no band; ↓ above the composer');
        keys.clear();  // the keyboard down
        syncShortRoom(room);
        assert.deepEqual(marks(), [null, null], 'the keyboard down');
    } finally {
        globalThis.document = prior;
    }
});

test('a room keeps a waiting dictation offer whose sheet would reach under its bar to the band there, in one row, typing or at rest', () => {
    const prior = globalThis.document;
    globalThis.document = { documentElement: { dataset: { layout: 'docked', pointer: 'coarse' } } };
    try {
        const keys = new Set(['keyboard-open']);
        const attrs = new Map(), props = new Map();
        // A tablet typing at 295px, its field at its cap (#4683): the offer's baseline 120px under the bar's bottom,
        // its ordinary sheet 132px tall above it; its row, once drawn, only as tall as its actions. Laid out as a sheet
        // again, a body whose words fit there loses the place the reader scrolled it to (as an engine clamps it).
        let barReads = 0;
        const bar = { getBoundingClientRect: () => { barReads += 1; return { height: 56, bottom: 56 }; } };
        const place = { bottom: 176 };  // the offer's baseline, where the composer's top leaves it
        const frame = { width: 420, getBoundingClientRect() { return { width: this.width }; } };
        const words = { scrollTop: 0 };
        const offerOf = (sheet) => ({ offsetParent: frame, querySelector: (selector) => (selector.includes('voice-offer-text') ? words : null),
            getBoundingClientRect: () => {
                const height = attrs.has('data-offer-row') ? 44 : sheet;
                return { top: place.bottom - height, bottom: place.bottom, height };
            } });
        const offer = offerOf(132);
        let waiting = offer, sheets = 0;
        const room = { getBoundingClientRect: () => ({ height: 295 }),
            querySelector: (selector) => (selector.includes('voice-offer') ? waiting : selector.includes('page-header') ? bar : null),
            hasAttribute: (name) => attrs.has(name), getAttribute: (name) => (attrs.has(name) ? attrs.get(name) : null),
            setAttribute: (name, value) => attrs.set(name, value),
            removeAttribute: (name) => { if (name === 'data-offer-row' && attrs.has(name)) { sheets += 1; words.scrollTop = 0; } attrs.delete(name); },
            toggleAttribute: (name, on) => { if (on) attrs.set(name, ''); else room.removeAttribute(name); return on; },
            style: { getPropertyValue: (name) => props.get(name) ?? '', setProperty: (name, value) => props.set(name, value),
                removeProperty: (name) => props.delete(name) },
            ownerDocument: { body: { classList: { contains: (c) => keys.has(c) } }, defaultView: {} } };
        const marks = () => [attrs.has('data-short-room'), attrs.has('data-offer-row'), props.get('--float-band') ?? null];
        syncShortRoom(room);
        assert.deepEqual(marks(), [false, true, '120px'], 'its sheet would reach under the bar: one row in the band');
        words.scrollTop = 30;  // the reader scrolls the row's words to their end, then types on
        syncShortRoom(room);
        assert.deepEqual(marks(), [false, true, '120px'], 'read again from its sheet as it was laid out: the same row');
        assert.deepEqual([sheets, words.scrollTop], [0, 30], 'the live row is never laid out as a sheet while the owner types');
        frame.width = 400;  // a rotation, a split screen: the sheet is read again, its words' place kept
        syncShortRoom(room);
        assert.deepEqual(marks(), [false, true, '120px']);
        assert.deepEqual([sheets, words.scrollTop], [1, 30], 'laid out as a sheet once, the reader\'s place given back');
        waiting = offerOf(100);  // a shorter transcription: its sheet holds below the bar
        syncShortRoom(room);
        assert.deepEqual(marks(), [false, false, null], 'the ordinary sheet');
        waiting = offer;
        syncShortRoom(room);
        waiting = null;  // the offer closed
        syncShortRoom(room);
        assert.deepEqual(marks(), [false, false, null], 'no offer waits');
        waiting = offer;
        syncShortRoom(room);
        keys.clear();  // the keyboard down, the resting composer leaving the offer the same band (#4683)
        syncShortRoom(room);
        assert.deepEqual(marks(), [false, true, '120px'], 'the keyboard down: the same row, never a sheet under the bar');
        place.bottom = 260;  // a taller room at rest: the composer lower, its sheet holds below the bar
        syncShortRoom(room);
        assert.deepEqual(marks(), [false, false, null], 'the ordinary sheet where the band holds it');
        waiting = null;  // no offer at rest: nothing to place, the bar not even read
        const reads = barReads;
        syncShortRoom(room);
        assert.deepEqual([...marks(), barReads], [false, false, null, reads], 'a resting room without an offer');
    } finally {
        globalThis.document = prior;
    }
});

test('a resize of the room leaves a fold of the owner\'s reading back', () => {
    const r = rig();
    for (let i = 0; i < 3; i += 1) r.scroll(true);
    assert.equal(r.fold.folded(), true);
    r.resize(r.feed);
    assert.equal(r.fold.folded(), true, 'only the owner\'s scroll, the field\'s focus or another layout ends it');
    r.scroll(false);
    r.scroll(false);
    assert.equal(r.fold.folded(), false);
});

test('shortRoom measures the room height left below its bar without relying on @property', () => {
    const room = (height, bar = 0) => ({
        getBoundingClientRect: () => ({ height }),
        querySelector: () => (bar ? { getBoundingClientRect: () => ({ height: bar }) } : null),
    });
    assert.equal(shortRoom(room(250, 93)), true, 'Telegram fullscreen at 250px leaves 157px under its 93px band');
    assert.equal(shortRoom(room(340, 93)), false, '340px under the 93px band keeps 247px for the row and feed');
    assert.equal(shortRoom(room(250, 56)), false, '250px with an ordinary 56px bar keeps 194px');
    assert.equal(shortRoom(room(210, 56)), true, '210px with a 56px bar drops under 164px');
    assert.equal(shortRoom({}), false);
    assert.equal(shortRoom(null), false);
});

test('a taller typing room is short for staged files, a reply with them or not, its composer cannot hold with a line and the feed\'s 60px', () => {
    const prior = globalThis.document;
    globalThis.document = { documentElement: { dataset: { layout: 'stack' } } };
    try {
        const keys = new Set(['keyboard-open']);
        // 300px of room under a 56px bar: 244px, of which the composer may take 184 and keep the feed's 60. The field's
        // one line is 33.2px (its line-height and padding).
        const strip = { on: true, height: 60, getBoundingClientRect() { return { height: this.height }; } };
        const reply = {};
        const field = { offsetHeight: 33.2 };
        const area = { height: 180, getBoundingClientRect() { return { height: this.height }; },
            querySelector: (selector) => (selector.includes('attachment-preview') ? strip.on && strip
                : selector.includes('chat-quote--composer') ? area.reply : selector === 'textarea' ? field : null) };
        area.reply = reply;
        const bar = { getBoundingClientRect: () => ({ height: 56 }) };
        const attrs = new Map();
        const room = { height: 300, getBoundingClientRect() { return { height: this.height }; },
            querySelector: (selector) => (selector.includes('page-header') ? bar : area),
            hasAttribute: (name) => attrs.has(name),
            getAttribute: (name) => (attrs.has(name) ? attrs.get(name) : null),
            setAttribute: (name, value) => attrs.set(name, value), removeAttribute: (name) => attrs.delete(name),
            ownerDocument: { body: { classList: { contains: (c) => keys.has(c) } },
                defaultView: { getComputedStyle: () => ({ lineHeight: '23.2px', paddingTop: '5px', paddingBottom: '5px',
                    borderTopWidth: '0px', borderBottomWidth: '0px' }) } } };
        const mark = () => room.getAttribute('data-short-room');
        assert.equal(syncShortRoom(room), false, 'a composer of 180px fits the 184 it may take');
        assert.equal(mark(), null);
        area.height = 230;
        field.offsetHeight = 80;
        assert.equal(syncShortRoom(room), false, 'a field of three lines gives way to its one line first: 183.2px then');
        assert.equal(mark(), null);
        area.height = 235;
        field.offsetHeight = 33.2;
        assert.equal(syncShortRoom(room), true, 'a reply and files make it 235px with one field line: short for them');
        assert.equal(mark(), 'staged');
        area.height = 168;
        assert.equal(syncShortRoom(room), false, 'its short-room form (168px) cannot show the need: the room stays short');
        assert.equal(mark(), 'staged');
        area.reply = null;
        assert.equal(syncShortRoom(room), false, 'the reply cancelled: the files it was short for stay, and so does the room');
        assert.equal(mark(), 'staged');
        area.reply = reply;
        area.height = 235;
        syncShortRoom(room);
        room.height = 400;
        area.height = 168;
        assert.equal(syncShortRoom(room), true, 'the room grows: it asks again from the composer as laid out');
        assert.equal(mark(), null);
        strip.on = false;
        room.height = 300;
        area.height = 235;
        assert.equal(syncShortRoom(room), false, 'a reply without staged files is not short for them');
        assert.equal(mark(), null);
        strip.on = true;
        area.reply = null;
        // Files alone, their strip where its clamp keeps it (style.css: 72px in this room, above its one-row floor): the
        // composer, 1.2px over the 104px that clamp counts for it, still holds them, as their strip gives way first.
        area.height = 185.2;
        strip.height = 72;
        assert.equal(syncShortRoom(room), false, 'files alone whose strip can still give way to one row are held');
        assert.equal(mark(), null);
        // A lower room: their strip at its one row (60px), the composer still over what the room may give it.
        room.height = 280;
        area.height = 173.2;
        strip.height = 60;
        assert.equal(syncShortRoom(room), true, 'staged files alone its composer cannot hold with one row make it short (#4683)');
        assert.equal(mark(), 'staged');
        room.height = 210;
        assert.equal(syncShortRoom(room), true, 'a room short by height is short whatever it holds');
        assert.equal(mark(), '');
        keys.clear();
        assert.equal(syncShortRoom(room), true, 'the keyboard down: no short room');
        assert.equal(mark(), null);
    } finally {
        globalThis.document = prior;
    }
});

test('a room short for its staged reply and files asks again when its composer widens or holds fewer files', () => {
    const prior = globalThis.document;
    globalThis.document = { documentElement: { dataset: { layout: 'stack' } } };
    try {
        // 300px of room under a 56px bar: the composer may take 184px and keep the feed's 60.
        const strip = { files: 4,
            querySelectorAll: (selector) => (selector === '.attach-badge' ? new Array(strip.files).fill({}) : []) };
        const reply = {};
        const area = { height: 235, width: 375,
            getBoundingClientRect() { return { height: this.height, width: this.width }; },
            querySelector: (selector) => (selector.includes('attachment-preview') ? strip
                : selector.includes('chat-quote--composer') ? reply : null) };
        const bar = { getBoundingClientRect: () => ({ height: 56 }) };
        const attrs = new Map();
        const room = { height: 300, getBoundingClientRect() { return { height: this.height }; },
            querySelector: (selector) => (selector.includes('page-header') ? bar : area),
            hasAttribute: (name) => attrs.has(name),
            getAttribute: (name) => (attrs.has(name) ? attrs.get(name) : null),
            setAttribute: (name, value) => attrs.set(name, value), removeAttribute: (name) => attrs.delete(name),
            ownerDocument: { body: { classList: { contains: (c) => c === 'keyboard-open' } }, defaultView: {} } };
        const mark = () => room.getAttribute('data-short-room');
        assert.equal(syncShortRoom(room), true, 'a composer of 235px with four files: short for them');
        area.height = 168;  // the short room's form it takes
        area.width = 360;
        strip.files = 5;
        assert.equal(syncShortRoom(room), false, 'a narrower composer or more files keep the room short');
        assert.equal(mark(), 'staged');
        area.width = 640;
        assert.equal(syncShortRoom(room), true, 'a wider composer (a split screen widened) asks again');
        assert.equal(mark(), null);
        area.height = 180;
        assert.equal(syncShortRoom(room), false, 'there the ordinary composer holds them in 180px: not short for them');
        assert.equal(mark(), null);
        area.width = 375;
        area.height = 235;
        assert.equal(syncShortRoom(room), true, 'narrow again, the ordinary composer cannot hold the five files');
        area.height = 168;
        strip.files = 4;
        assert.equal(syncShortRoom(room), true, 'a file removed asks again');
        assert.equal(mark(), null);
        area.height = 235;
        assert.equal(syncShortRoom(room), true, 'four files still overfill the ordinary composer: short again');
        assert.equal(mark(), 'staged');
        area.height = 168;
        strip.files = 1;
        assert.equal(syncShortRoom(room), true, 'three files removed ask again');
        area.height = 150;
        assert.equal(syncShortRoom(room), false, 'the one file left lies in the ordinary composer: not short for it');
        assert.equal(mark(), null);
    } finally {
        globalThis.document = prior;
    }
});

test('at rest staged files take their floor from the field first, then make the room short for them (#4683)', () => {
    const prior = globalThis.document;
    globalThis.document = { documentElement: { dataset: { layout: 'docked', pointer: 'coarse' } } };
    try {
        const keys = new Set();
        // A phone held sideways at rest, 420px under a 64px bar: its composer capped under the bar's band at 328px with
        // a reply, four files (92px of them in their strip) and a long draft at the field's 140px; one line is 33.2px.
        const strip = { on: true, height: 28.9, scrollHeight: 92,
            getBoundingClientRect() { return { height: this.height }; } };
        const wrap = { scrollHeight: 288, clientHeight: 288 };
        const field = { offsetHeight: 140, getBoundingClientRect() { return { height: this.offsetHeight }; } };
        const parts = { textarea: field, '.chat-input-wrap': wrap };
        const area = { height: 328, folded: false, getBoundingClientRect() { return { height: this.height }; },
            querySelector: (selector) => (selector.includes('attachment-preview') ? strip.on && strip
                : selector.includes('chat-quote--composer') ? {} : selector.includes('data-fold') ? area.folded && {}
                    : parts[selector] ?? null) };
        const bar = { getBoundingClientRect: () => ({ height: 64 }) };
        const attrs = new Map(), props = new Map();
        const room = { height: 420, getBoundingClientRect() { return { height: this.height }; },
            querySelector: (selector) => (selector.includes('page-header') ? bar
                : selector.includes('input-area') ? area : null),
            hasAttribute: (name) => attrs.has(name), getAttribute: (name) => (attrs.has(name) ? attrs.get(name) : null),
            setAttribute: (name, value) => attrs.set(name, value), removeAttribute: (name) => attrs.delete(name),
            style: { getPropertyValue: (name) => props.get(name) ?? '',
                setProperty: (name, value) => props.set(name, value), removeProperty: (name) => props.delete(name) },
            ownerDocument: { body: { classList: { contains: (c) => keys.has(c) } },
                defaultView: { getComputedStyle: () => ({ lineHeight: '23.2px', paddingTop: '5px', paddingBottom: '5px',
                    borderTopWidth: '0px', borderBottomWidth: '0px' }) } } };
        const marks = () => [room.getAttribute('data-short-room'), props.get('--composer-chrome') ?? null];
        const lay = (height, fieldHeight, stripHeight, over = 0) => {
            area.height = height;
            field.offsetHeight = fieldHeight;
            strip.height = stripHeight;
            wrap.scrollHeight = wrap.clientHeight + over;
        };
        assert.equal(syncShortRoom(room), true, 'its files lack 31.1px of their floor, which its field gives first');
        assert.deepEqual(marks(), [null, '219px'], 'not short: the composer beside its field, files at their floor');
        lay(328.1, 109, 60);  // the field at its cap (style.css), the files at their floor
        assert.equal(syncShortRoom(room), false, 'the field and the strip traded height: nothing moves');
        area.folded = true;  // reading back folds the row: a shorter composer leaves the field's cap as it was
        lay(288.1, 109, 60);
        assert.equal(syncShortRoom(room), false, 'a fold moves nothing');
        assert.deepEqual(marks(), [null, '219px']);
        area.folded = false;
        room.height = 320;  // a lower room: the composer capped at 236px, its strip at 6px and its wrap 9px over
        lay(236, 80, 6, 9);
        assert.equal(syncShortRoom(room), true, 'one line would still leave the files lacking: short for them');
        assert.deepEqual(marks(), ['rest', '219px'], 'its short-room form keeps the field to a line (style.css)');
        lay(183, 33.2, 46);
        strip.scrollHeight = 46;
        assert.equal(syncShortRoom(room), false, 'its short-room form cannot show the need: the room stays short');
        keys.add('keyboard-open');
        assert.equal(syncShortRoom(room), true, 'the fold hears keyboard entry even with the same boxes and files');
        assert.deepEqual(marks(), ['staged', '219px']);
        keys.clear();
        assert.equal(syncShortRoom(room), true, 'the fold hears keyboard exit without waiting for a resize');
        assert.deepEqual(marks(), ['rest', '219px']);
        room.height = 420;  // the room grows: it asks again from the composer as laid out
        lay(328.1, 109, 60);
        strip.scrollHeight = 92;
        assert.equal(syncShortRoom(room), true);
        assert.deepEqual(marks(), [null, '219px']);
        strip.on = false;  // the last file cleared: its strip and the gap above it gone
        lay(260.1, 109, 0);
        assert.equal(syncShortRoom(room), true, 'the field may take back what the strip had');
        assert.deepEqual(marks(), [null, '151px']);
        keys.add('keyboard-open');  // typing: the keyboard's rules cap the field (chat.js reads its chrome)
        lay(200, 109, 0);
        assert.equal(syncShortRoom(room), false);
        assert.deepEqual(marks(), [null, '151px'], 'the resting chrome is left as it was while typing');
    } finally {
        globalThis.document = prior;
    }
});

test('composerHeightAtRest matches offsetHeight across fractional reply-strip motion frames', () => {
    const prior = globalThis.getComputedStyle;
    let margins = { marginTop: '0px', marginBottom: '0px' };
    globalThis.getComputedStyle = () => margins;
    try {
        const strip = {
            dataset: { motion: 'open' },
            height: 0,
            style: { getPropertyValue: (k) => (k === '--reply-room' ? '54.984375px' : '') },
            getBoundingClientRect() { return { height: this.height }; },
        };
        const area = {
            rectHeight: 129.1875,
            get offsetHeight() { return Math.round(this.rectHeight); },
            getBoundingClientRect() { return { height: this.rectHeight }; },
            querySelectorAll: () => (strip.dataset.motion ? [strip] : []),
        };
        assert.equal(composerHeightAtRest(area), 184, 'held at 0px on frame 0: already equals final offsetHeight');
        strip.height = 11.78125;
        margins = { marginTop: '1.8503px', marginBottom: '-0.92515px' };
        area.rectHeight = 129.1875 + 11.78125 + 1.8503 - 0.92515;
        assert.equal(composerHeightAtRest(area), 184, 'mid-motion fractional box rounds to the same rest integer');
        delete strip.dataset.motion;
        area.rectHeight = 129.1875 + 54.984375;
        assert.equal(composerHeightAtRest(area), 184, 'settled offsetHeight matches with zero end-of-motion step');
    } finally {
        globalThis.getComputedStyle = prior;
    }
});

test('a composer at its cap keeps its height through a reply strip\'s motion: its staged files\' strip takes the change', () => {
    const prior = globalThis.getComputedStyle;
    const margins = { marginTop: '0px', marginBottom: '0px' };
    globalThis.getComputedStyle = (el) => (el.maxHeight ? { maxHeight: el.maxHeight } : margins);
    try {
        // At rest under the bar's band (#4683) the composer stays at 291px: its files' strip, 136px at most, shows
        // 84px of its 200px of files. The reply's whole 48px would stay in the feed's reserve, the composer not moving.
        const files = { maxHeight: '136px', scrollHeight: 200, clientHeight: 84 };
        const reply = { dataset: { motion: 'open' }, height: 0, getBoundingClientRect() { return { height: this.height }; },
            style: { getPropertyValue: (k) => (k === '--reply-room' ? '48px' : '') } };
        const area = { offsetHeight: 291, getBoundingClientRect: () => ({ height: 291 }),
            querySelectorAll: () => (reply.dataset.motion ? [reply] : []),
            querySelector: (selector) => (selector.includes('attachment-preview') ? files : null) };
        assert.equal(composerHeightAtRest(area), 291, 'a reply opening: the strip gives way, the composer stays');
        reply.dataset.motion = 'shut';
        reply.height = 48;
        assert.equal(composerHeightAtRest(area), 291, 'a reply closing: the strip takes back the 52px it lacks');
        files.clientHeight = 116;  // the strip lacks only 20px
        assert.equal(composerHeightAtRest(area), 263, 'beyond what the strip lacks the composer shrinks');
        files.clientHeight = 136;  // a composer under its cap moves with the reply as before
        assert.equal(composerHeightAtRest(area), 243);
    } finally {
        globalThis.getComputedStyle = prior;
    }
});
