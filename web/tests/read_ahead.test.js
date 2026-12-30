import assert from 'node:assert/strict';
import test from 'node:test';

import { createProjectReadReceipt } from '../modules/project_read_state.js';
import { createSharedReadTracker, noteReadAhead, onReadAheadChange, readAheadFor, unreadCount } from '../modules/read_ahead.js';

test('a room counts its revisions past the cursor less those read in full elsewhere', () => {
    assert.equal(unreadCount(3, 0, []), 3);
    assert.equal(unreadCount(3, 0, [[3, 3]]), 2);              // m3 read in Main: p1 and p2 stay unread
    assert.equal(unreadCount(3, 2, [[1, 3]]), 0);              // spans below the cursor change nothing
    assert.equal(unreadCount(10, 4, [[2, 6], [9, 12]]), 2);    // clipped to (seen, visible]: 5-6 and 9-10
    assert.equal(unreadCount(5, 7, [[6, 6]]), 0);
    assert.equal(unreadCount('3', null, undefined), 3);
});

test('read-ahead follows the host answer and repaints its listeners only on change', () => {
    let repaints = 0;
    const dispose = onReadAheadChange(() => { repaints += 1; });
    noteReadAhead({ read_ahead_revisions: { 1: [[4, 4]], 5551: [[3, 3]] } });
    noteReadAhead({ read_ahead_revisions: { 1: [[4, 4]], 5551: [[3, 3]] } });
    noteReadAhead({ main_seen_revision: 2 });                  // an answer without the record keeps it
    assert.deepEqual(readAheadFor(5551), [[3, 3]]);
    assert.deepEqual(readAheadFor(1), [[4, 4]]);
    assert.deepEqual(readAheadFor(77), []);
    assert.equal(repaints, 1);
    dispose();
    noteReadAhead({ read_ahead_revisions: {} });
    assert.equal(repaints, 1);
});

// Computed overflow of the fake content parts below (the browser's getComputedStyle in the module).
globalThis.getComputedStyle = (part) => ({ overflowX: part.overflowX || 'visible', overflowY: part.overflowY || 'visible' });

// A feed of bubbles with a scrollable band: each bubble's box moves with `scroll`. `parts` are the
// elements inside its `.message` content (a clipping code block is {overflowX: 'auto', scrollWidth > clientWidth}),
// each drawn `at` px below its bubble's top, `clientHeight` tall and `clientWidth` wide, scrolled by `scrollLeft`.
// History drew each bubble (`historyId`); a `live` one only a frame drew.
function feedOf(nodes, band = { top: 100, bottom: 500 }) {
    const state = { scroll: 0 };
    const elements = nodes.map(({ address, revisions, top, height, folded = false, growing = false, parts = [], hiddenPart = false, live = false }) => {
        const content = { overflowX: 'visible', overflowY: 'visible', scrollWidth: 600, clientWidth: 600,
            scrollHeight: height, clientHeight: height,
            querySelector: (selector) => (hiddenPart && selector.includes('[hidden]') ? {} : null),
            querySelectorAll: () => parts };
        const node = {
            dataset: { rowAddress: address, roomRevisions: JSON.stringify(revisions), ...(live ? {} : { historyId: `chat:${top}` }) },
            height, top, width: 600,
            querySelector: (selector) => (selector === ':scope > .message' ? content : null),
            growing, closest: (selector) => (folded && selector.includes('.is-folded') || node.growing && selector.includes('[data-growing]') ? node : null),
            getBoundingClientRect: () => ({ top: node.top - state.scroll, bottom: node.top - state.scroll + node.height,
                height: node.height, width: node.width, left: 0, right: node.width }),
        };
        for (const part of parts) {
            Object.assign(part, { scrollLeft: part.scrollLeft || 0, scrollTop: part.scrollTop || 0, clientLeft: 0, clientTop: 0,
                contains: (other) => other === part });
            part.getBoundingClientRect = () => {
                const partTop = node.top - state.scroll + (part.at || 0);
                return { top: partTop, bottom: partTop + part.clientHeight, left: 0, right: part.clientWidth,
                    height: part.clientHeight, width: part.clientWidth };
            };
        }
        return node;
    });
    const feed = { querySelectorAll: () => elements, getBoundingClientRect: () => ({ left: 0, right: 600 }) };
    return { state, band: () => band, feed, elements };
}

test('a long message is read by parts while scrolling; seeing only its bottom never counts', async () => {
    const posted = [];
    const view = feedOf([{ address: 'row:1@a#long', revisions: { 1: 7, 5551: 3 }, top: 200, height: 1000 }]);
    const tracker = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => true,
        post: async (address) => { posted.push(address); return true; } });
    view.state.scroll = 750;  // its bottom 350px (650-1000 of the message) is in the band
    tracker.sample();
    assert.deepEqual(posted, []);
    view.state.scroll = 0; tracker.sample();      // its top 300px: 300-650 never shown yet
    assert.deepEqual(posted, []);
    view.state.scroll = 350; tracker.sample();    // the middle: every part has now been shown
    assert.deepEqual(posted, ['row:1@a#long']);
    tracker.sample();
    assert.deepEqual(posted, ['row:1@a#long'], 'one record per message');
});

test('a row only a live frame drew is read by parts as usual and reported once history adopts it', () => {
    const posted = [];
    const post = async (address) => { posted.push(address); return true; };
    const view = feedOf([{ address: 'row:1@l#live', revisions: { 1: 30, 5551: 20 }, top: 200, height: 1000, live: true }]);
    const tracker = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => true, post });
    for (const scroll of [0, 350, 750]) { view.state.scroll = scroll; tracker.sample(); }
    assert.deepEqual(posted, [], 'every part was shown, of words only a frame drew');
    view.elements[0].dataset.historyId = 'chat:30';  // history adopts the same bubble: the parts read count
    tracker.sample();
    assert.deepEqual(posted, ['row:1@l#live']);
    const short = feedOf([{ address: 'row:1@v#revised', revisions: { 1: 31, 5551: 21 }, top: 150, height: 100, live: true }]);
    const revised = createSharedReadTracker({ chatId: 1, feed: short.feed, band: short.band, shown: () => true, post });
    revised.sample();                                  // whole, from a frame
    Object.assign(short.elements[0], { height: 1000 });
    short.elements[0].dataset.historyId = 'chat:31';   // history revised it longer: its top alone is in view
    revised.sample();
    assert.deepEqual(posted, ['row:1@l#live'], 'revised words of another size are read anew');
});

test('a row that still grows out of the dots is not read; as it stands it is', () => {
    const posted = [];
    const view = feedOf([{ address: 'row:1@g#grows', revisions: { 1: 7, 5551: 3 }, top: 150, height: 200, growing: true }]);
    const tracker = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => true,
        post: async (address) => { posted.push(address); return true; } });
    tracker.sample();
    assert.deepEqual(posted, []);
    view.elements[0].growing = false;
    tracker.sample();
    assert.deepEqual(posted, ['row:1@g#grows']);
});

test('a resize starts the reading again; folded, hidden and own-room-only rows are never recorded', () => {
    const posted = [];
    const view = feedOf([
        { address: 'row:1@b#resized', revisions: { 1: 8, 5551: 4 }, top: 150, height: 300 },
        { address: 'row:1@c#folded', revisions: { 1: 9, 5551: 5 }, top: 150, height: 200, folded: true },
        { address: 'row:5551@d#own', revisions: { 5551: 6 }, top: 150, height: 100 },
    ]);
    const tracker = createSharedReadTracker({ chatId: 5551, feed: view.feed, band: view.band, shown: () => true,
        post: async (address) => { posted.push(address); return true; } });
    view.state.scroll = 0;
    view.elements[0].height = 600;                 // grew: 150..750, band 100..500 shows its top part only
    tracker.sample();
    view.elements[0].height = 300;                 // a new size: the earlier part does not carry over
    view.state.scroll = 300;                       // 150..450 -> box -150..150: only its lower half
    tracker.sample();
    assert.deepEqual(posted, []);
    view.state.scroll = 0; tracker.sample();       // whole at one size
    assert.deepEqual(posted, ['row:1@b#resized']);
    const hidden = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => false,
        post: async (address) => { posted.push(address); return true; } });
    hidden.sample();
    assert.deepEqual(posted, ['row:1@b#resized']);
});

test('a failed record is offered again only after the message is shown whole again', async () => {
    let ok = false;
    const posted = [];
    const view = feedOf([{ address: 'row:1@e#retry', revisions: { 1: 10, 5551: 7 }, top: 150, height: 100 }]);
    const tracker = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => true,
        post: async (address) => { posted.push(address); return ok; } });
    tracker.sample();
    await new Promise((resolve) => setTimeout(resolve, 0));
    ok = true;
    tracker.sample();
    assert.deepEqual(posted, ['row:1@e#retry', 'row:1@e#retry']);
});

test('words a part clips are not shown by its box: a clipped code block seen at one place, or a hidden part, records nothing', () => {
    const posted = [];
    const wide = { overflowX: 'auto', overflowY: 'visible', scrollWidth: 1400, clientWidth: 560, scrollHeight: 40, clientHeight: 40 };
    const fits = { overflowX: 'auto', overflowY: 'visible', scrollWidth: 560, clientWidth: 560, scrollHeight: 40, clientHeight: 40 };
    const view = feedOf([
        { address: 'row:1@f#clipped', revisions: { 1: 11, 5551: 8 }, top: 150, height: 120, parts: [wide] },
        { address: 'row:1@g#hidden', revisions: { 1: 12, 5551: 9 }, top: 280, height: 60, hiddenPart: true },
        { address: 'row:1@h#fits', revisions: { 1: 13, 5551: 10 }, top: 350, height: 100, parts: [fits] },
    ]);
    const tracker = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => true,
        post: async (address) => { posted.push(address); return true; } });
    tracker.sample();
    tracker.sample();
    assert.deepEqual(posted, ['row:1@h#fits']);  // whole boxes all three; only the one hiding nothing is read
});

const recorder = () => {
    const posted = [];
    return { posted, post: async (address) => { posted.push(address); return true; } };
};
const wideBlock = (extra = {}) => ({ overflowX: 'auto', overflowY: 'visible', scrollWidth: 1400, clientWidth: 560,
    scrollHeight: 200, clientHeight: 200, at: 20, ...extra });

test('a wide block is read once every part of it was in view: by parts while it scrolls sideways', () => {
    const { posted, post } = recorder();
    const block = wideBlock();
    const view = feedOf([{ address: 'row:1@w#wide', revisions: { 1: 21, 5551: 11 }, top: 150, height: 260, parts: [block] }]);
    const tracker = createSharedReadTracker({ chatId: 5551, feed: view.feed, band: view.band, shown: () => true, post });
    tracker.sample();                              // the bubble whole, the block's first 560 of 1400 columns
    assert.deepEqual(posted, []);
    block.scrollLeft = 500; tracker.sample();       // 500-1060
    assert.deepEqual(posted, []);
    block.scrollLeft = 840; tracker.sample();       // 840-1400: every column of every row has been in view
    assert.deepEqual(posted, ['row:1@w#wide']);
});

test('sideways scrolling never shows the rows of a block that lie outside the read band', () => {
    const { posted, post } = recorder();
    const block = wideBlock();
    // The bubble 150..410 and the block 170..370 in the feed; the band ends at 300: rows 130-200 of the block are below it.
    const view = feedOf([{ address: 'row:1@x#half', revisions: { 1: 22, 5551: 12 }, top: 150, height: 260, parts: [block] }],
        { top: 100, bottom: 300 });
    const tracker = createSharedReadTracker({ chatId: 5551, feed: view.feed, band: view.band, shown: () => true, post });
    for (const left of [0, 500, 840]) { block.scrollLeft = left; tracker.sample(); }
    view.state.scroll = 120; block.scrollLeft = 840; tracker.sample();   // the bubble's bottom rows, at the block's right end
    assert.deepEqual(posted, [], 'the lower rows were in view only at their right end');
    for (const left of [500, 0]) { block.scrollLeft = left; tracker.sample(); }
    assert.deepEqual(posted, ['row:1@x#half']);
});

test('rows an overlay lies over are not read: a toast over the last lines, a menu; a modal layer or dialog hides the room', () => {
    const { posted, post } = recorder();
    const view = feedOf([{ address: 'row:1@t#toasted', revisions: { 1: 23, 5551: 13 }, top: 150, height: 300 }]);
    const overlays = { '.toast': [], '[role="menu"]': [], '.ui-hint': [], '[aria-modal="true"]': [] };
    const drawnBox = (box) => ({ getClientRects: () => [box], getBoundingClientRect: () => box });
    view.feed.ownerDocument = { querySelectorAll: (selector) => selector.split(', ').flatMap((one) => overlays[one] || []) };
    let inert = false;
    view.feed.closest = (selector) => (inert && selector === '[inert]' ? {} : null);
    const tracker = createSharedReadTracker({ chatId: 5551, feed: view.feed, band: view.band, shown: () => true, post });
    overlays['.toast'] = [drawnBox({ top: 400, bottom: 460, left: 20, right: 580 })];  // over the bubble's last 50px
    tracker.sample();
    assert.deepEqual(posted, []);
    overlays['.toast'] = [drawnBox({ top: 400, bottom: 460, left: 620, right: 900 })];  // beside the feed: hides nothing
    overlays['[role="menu"]'] = [drawnBox({ top: 380, bottom: 420, left: 0, right: 200 })];
    tracker.sample();
    assert.deepEqual(posted, [], 'the menu still covers rows 230-270');
    overlays['[role="menu"]'] = [];
    inert = true; tracker.sample();                 // a modal layer over the room (layers.js makes it inert)
    inert = false;
    overlays['[aria-modal="true"]'] = [drawnBox({ top: 0, bottom: 900, left: 0, right: 900 })];
    tracker.sample();
    assert.deepEqual(posted, []);
    overlays['[aria-modal="true"]'] = [];
    tracker.sample();                               // gone: the next reading moment shows the rows it covered
    assert.deepEqual(posted, ['row:1@t#toasted']);
});

test('a part that scrolls inside the feed is a reading moment; dispose ends it', () => {
    const { posted, post } = recorder();
    const block = wideBlock({ scrollWidth: 700 });
    const view = feedOf([{ address: 'row:1@s#scrolled', revisions: { 1: 24, 5551: 14 }, top: 150, height: 260, parts: [block] }]);
    const listeners = [];
    view.feed.addEventListener = (type, listener, options) => listeners.push({ type, listener, options });
    view.feed.removeEventListener = (type, listener) => {
        const at = listeners.findIndex((item) => item.type === type && item.listener === listener);
        if (at >= 0) listeners.splice(at, 1);
    };
    const tracker = createSharedReadTracker({ chatId: 5551, feed: view.feed, band: view.band, shown: () => true, post });
    assert.equal(listeners.length, 1);
    assert.equal(listeners[0].type, 'scroll');
    assert.equal(listeners[0].options.capture, true, 'a scroll does not bubble: the feed captures its parts\' scrolls');
    tracker.sample();
    block.scrollLeft = 140;
    listeners[0].listener({ target: view.feed });   // the feed's own scroll is the receipt's moment, not this one
    assert.deepEqual(posted, []);
    listeners[0].listener({ target: block });
    assert.deepEqual(posted, ['row:1@s#scrolled']);
    tracker.dispose();
    assert.equal(listeners.length, 0);
});

// Laid out inside a scroll event, WebKit can drop that part's own scroll anchoring: the part's scroll is read on its
// frame, once for the scrolls before it. A room that hides or goes first (chat.js leave, destroy) takes that moment as
// it begins, while it still shows; what it says then is the room's (`shown`, as chat.js answers it: false once it has
// left), so a room already out of sight is credited nothing. Disposal reads nothing.
test('a part\'s scroll is read on its frame, once; a room leaving takes it while it still shows, and disposal reads nothing', () => {
    const frames = new Map();
    let ids = 0;
    const prior = [globalThis.requestAnimationFrame, globalThis.cancelAnimationFrame];
    globalThis.requestAnimationFrame = (fn) => { frames.set(++ids, fn); return ids; };
    globalThis.cancelAnimationFrame = (id) => frames.delete(id);
    try {
        for (const [ending, read] of [['frame', true], ['leaving', true], ['out of sight', false], ['disposed', false]]) {
            const { posted, post } = recorder();
            const block = wideBlock({ scrollWidth: 700 });
            const view = feedOf([{ address: 'row:1@s#scrolled', revisions: { 1: 24, 5551: 14 }, top: 150, height: 260, parts: [block] }]);
            const listeners = [];
            view.feed.addEventListener = (type, listener) => listeners.push(listener);
            view.feed.removeEventListener = () => listeners.splice(0);
            let shows = true, measured = 0;
            const rect = view.feed.getBoundingClientRect;
            view.feed.getBoundingClientRect = () => { measured++; return rect(); };
            const tracker = createSharedReadTracker({ chatId: 5551, feed: view.feed, band: view.band, shown: () => shows, post });
            tracker.sample();
            block.scrollLeft = 140;
            listeners[0]({ target: view.feed });
            assert.equal(frames.size, 0, 'the feed\'s own scroll is the receipt\'s moment');
            listeners[0]({ target: block });
            listeners[0]({ target: block });
            assert.deepEqual({ posted, frames: frames.size }, { posted: [], frames: 1 }, 'nothing is read inside the event');
            const before = measured;
            if (ending === 'frame') for (const [id, fn] of [...frames]) { frames.delete(id); fn(); }
            if (ending === 'leaving') { tracker.flush(); shows = false; }
            if (ending === 'out of sight') { shows = false; tracker.flush(); }
            if (ending === 'disposed') tracker.dispose();
            assert.deepEqual({ posted, frames: frames.size }, { posted: read ? ['row:1@s#scrolled'] : [], frames: 0 }, ending);
            if (!read) assert.equal(measured, before, `${ending}: nothing measured`);
            tracker.dispose();
        }
    } finally { [globalThis.requestAnimationFrame, globalThis.cancelAnimationFrame] = prior; }
});

test('an older preferences answer arriving last never takes back a message read in full', () => {
    const dispose = onReadAheadChange(() => {});
    noteReadAhead({ read_ahead_revisions: { 1: [[30, 30]], 7001: [[5, 5]] } });   // the newer answer (m3 read)
    noteReadAhead({ read_ahead_revisions: { 1: [[30, 30]] } });                  // an older state GET, answered late
    assert.deepEqual(readAheadFor(7001), [[5, 5]]);
    assert.equal(unreadCount(5, 2, readAheadFor(7001)), 2, 'p1, p2 stay unread; m3 stays read');
    noteReadAhead({ read_ahead_revisions: { 7001: [[6, 6]] } });
    assert.deepEqual(readAheadFor(7001), [[5, 6]]);
    dispose();
});

test('a room under a modal layer reads nothing, and its end is a reading moment without a scroll', async () => {
    const { posted, post } = recorder();
    const view = feedOf([{ address: 'row:1@m#modal', revisions: { 1: 25, 5551: 15 }, top: 150, height: 200 }]);
    const room = { inert: true, parentNode: {} };
    view.feed.closest = (selector) => (selector === '[inert]' && room.inert ? room : null);
    const observers = [];
    globalThis.MutationObserver = class {
        constructor(callback) { this.callback = callback; this.targets = []; observers.push(this); }
        observe(target, options) { this.targets.push({ target, options }); }
        disconnect() { this.targets = []; this.disconnected = true; }
    };
    try {
        const tracker = createSharedReadTracker({ chatId: 5551, feed: view.feed, band: view.band, shown: () => true, post });
        tracker.sample();
        assert.deepEqual(posted, [], 'the whole message lies under the layer');
        assert.equal(observers.length, 1);
        assert.ok(observers[0].targets.some(({ target, options }) => target === room && options.attributeFilter.includes('inert')));
        tracker.sample();
        assert.equal(observers.length, 1, 'one watch at a time');
        room.inert = false;                      // the layer closed: the room is the reader's again
        observers[0].callback([]);
        assert.equal(observers[0].disconnected, true);
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(posted, ['row:1@m#modal']);
        tracker.sample();
        assert.equal(observers.length, 1, 'nothing left unread: no watch');
        const again = createSharedReadTracker({ chatId: 5551, feed: view.feed, band: view.band, shown: () => true, post });
        room.inert = true;
        view.elements[0].dataset.rowAddress = 'row:1@n#other';
        again.sample();
        assert.equal(observers.length, 2);
        again.dispose();
        assert.equal(observers[1].disconnected, true, 'dispose ends the watch');
    } finally {
        delete globalThis.MutationObserver;
    }
});

test('the Project sheet over Main hides Main; the room inside the sheet still reads', () => {
    const { posted, post } = recorder();
    const main = feedOf([{ address: 'row:1@p#under-sheet', revisions: { 1: 26, 5551: 16 }, top: 150, height: 200 }]);
    const room = feedOf([{ address: 'row:1@q#in-sheet', revisions: { 1: 27, 5551: 17 }, top: 150, height: 200 }]);
    const open = { value: true };
    const sheet = { getClientRects: () => (open.value ? [{}] : []),
        getBoundingClientRect: () => ({ top: 0, bottom: 900, left: 420, right: 600 }),
        contains: (node) => node === room.feed };
    const doc = { querySelectorAll: (selector) => (selector.includes('.project-panel.open') ? [sheet] : []) };
    main.feed.ownerDocument = doc;
    room.feed.ownerDocument = doc;
    const underneath = createSharedReadTracker({ chatId: 1, feed: main.feed, band: main.band, shown: () => true, post });
    const inside = createSharedReadTracker({ chatId: 5551, feed: room.feed, band: room.band, shown: () => true, post });
    underneath.sample();
    inside.sample();
    assert.deepEqual(posted, ['row:1@q#in-sheet'], 'Main lies under the sheet; the sheet holds its own room');
    open.value = false;                              // closed: Main is the reader's again
    underneath.sample();
    assert.deepEqual(posted, ['row:1@q#in-sheet', 'row:1@p#under-sheet']);
});


test('width-only reflow resets partial reading even when the message height does not change', () => {
    const { posted, post } = recorder();
    const view = feedOf([{ address: 'row:1@r#reflow', revisions: { 1: 28, 5551: 18 }, top: 150, height: 600 }]);
    const tracker = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => true, post });
    tracker.sample();                               // first 350px, in the original layout
    assert.deepEqual(posted, []);
    view.elements[0].width = 640;
    view.state.scroll = 250;
    tracker.sample();                               // lower 400px of a different word layout
    assert.deepEqual(posted, [], 'partial coverage of the narrower layout cannot fill the unseen top');
    view.state.scroll = 0;
    tracker.sample();
    assert.deepEqual(posted, ['row:1@r#reflow']);
    tracker.dispose();
});

test('a non-modal room work list conceals a shared message until its dismissal triggers sampling', async () => {
    const { posted, post } = recorder();
    const view = feedOf([{ address: 'row:1@r#work-list', revisions: { 1: 29, 5551: 19 }, top: 150, height: 100 }]);
    let open = true, observer;
    const sheet = { parentNode: {}, getClientRects: () => open ? [{}] : [],
        getBoundingClientRect: () => ({ top: 100, bottom: 300, left: 0, right: 600 }) };
    view.feed.ownerDocument = { querySelectorAll: (selector) => selector.split(', ').includes('.rw-shade') ? [sheet] : [] };
    globalThis.MutationObserver = class {
        constructor(callback) { this.callback = callback; observer = this; }
        observe() {}
        disconnect() {}
    };
    const tracker = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => true, post });
    try {
        tracker.sample();
        assert.deepEqual(posted, []);
        assert.ok(observer, 'the existing overlay watcher must watch the work list too');
        open = false;
        observer.callback([]);
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual(posted, ['row:1@r#work-list']);
    } finally {
        tracker.dispose();
        delete globalThis.MutationObserver;
    }
});


// The room's receipt (project_read_state.js) follows its paints by their callbacks, run as the browser runs them before
// each paint (`frame`: those queued before it begins, in order, the ones they queue left for the next; `next`: the
// oldest queued; `settle`: until none is): what one callback takes is what the paint after it shows, read once the next
// callback follows that paint. Reading moments wait for it: a scroll edge or a discrete change (chat.js `note`), a
// scroll in the feed (`moment`), a part's scroll flushed (`flush`). A scroll's event comes before the callbacks of the
// frame that paints it: `scrollTo` scrolls the feed as chat.js hears it, its event first (the tracker's listener is the
// feed's first), then its place noted from a callback of that frame (reading.observe, readFrame, afterScroll: `note`);
// `pan` scrolls a part. `listed`: the work list lies over the band's rows 100-300; `overlays` lie over rows by selector.
function followed(nodes, { listed = false, overlays = {} } = {}) {
    const frames = new Map(), prior = [globalThis.requestAnimationFrame, globalThis.cancelAnimationFrame];
    let ids = 0;
    globalThis.requestAnimationFrame = (fn) => { frames.set(++ids, fn); return ids; };
    globalThis.cancelAnimationFrame = (id) => frames.delete(id);
    const next = () => { const [[id, fn]] = frames; frames.delete(id); fn(); };
    const frame = () => {
        for (const id of [...frames.keys()]) { const fn = frames.get(id); if (fn) { frames.delete(id); fn(); } }
    };
    const settle = () => { for (let i = 0; i < 20 && frames.size; i += 1) next(); };
    const { posted, post } = recorder();
    const view = feedOf(nodes);
    const list = { open: listed };
    const sheet = { parentNode: {}, getClientRects: () => list.open ? [{}] : [],
        getBoundingClientRect: () => ({ top: 100, bottom: 300, left: 0, right: 600 }) };
    view.feed.ownerDocument = { querySelectorAll: (selector) => selector.split(', ')
        .flatMap((one) => (one === '.rw-shade' ? [sheet] : overlays[one] || [])) };
    const scrolls = [];
    view.feed.addEventListener = (type, listener) => scrolls.push(listener);
    view.feed.removeEventListener = () => scrolls.splice(0);
    let receipt;
    const tracker = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => true, post,
        moment: (fresh) => receipt.sample(fresh) });
    receipt = createProjectReadReceipt({ isShown: () => true, isCoverageCurrent: () => true, isReadingLatest: () => true,
        onNote: tracker.sample, probe: tracker.probe, read: async () => true });
    const moments = () => { receipt.note(); receipt.note({ discrete: true }); scrolls[0]({ target: {} }); tracker.flush(); };
    const scrollTo = (top) => {
        view.state.scroll = top;
        scrolls[0]({ target: view.feed });
        globalThis.requestAnimationFrame(() => receipt.note());
    };
    const pan = (part, left) => { part.scrollLeft = left; scrolls[0]({ target: part }); };
    const restore = () => { tracker.dispose(); [globalThis.requestAnimationFrame, globalThis.cancelAnimationFrame] = prior; };
    return { frames, frame, next, settle, posted, list, receipt, moments, scrollTo, pan, restore, view };
}
const underList = () => followed([{ address: 'row:1@r#under-list', revisions: { 1: 31, 5551: 21 }, top: 150, height: 100 }],
    { listed: true });

for (const via of ['a reading moment', 'a history read']) {
    test(`a shared row the work list covered at the first callback is read only after a paint that showed it (${via})`, async () => {
        const { frames, next, posted, list, receipt, moments, restore } = underList();
        try {
            receipt.drew();  // history draws the row under the open list
            const ack = via === 'a history read' ? receipt.refresh({ revision: 2 }) : receipt.note();
            for (let i = 0; i < 20 && !frames.size; i += 1) await Promise.resolve();
            next(); list.open = false; next();  // Escape with motion off closes the list between the callbacks of one paint
            await ack;
            assert.deepEqual([posted, frames.size], [[], 1], 'that paint showed the list over the row; the next one is followed');
            moments();
            assert.deepEqual([posted, frames.size], [[], 1], 'a reading moment meanwhile reads nothing: it joins that wait');
            next();
            assert.deepEqual([posted, frames.size], [['row:1@r#under-list'], 0], 'read once the paint that showed it whole is followed');
        } finally { restore(); }
    });
}

// A room that already painted under this attention, the list over the row: the list going away (its watch) is a reading
// moment, not a read. Until a paint that showed the row is followed, no reading moment reads it.
test('a work list gone from over a shared row lets it be read only after a new pair of frames', () => {
    const observers = [];
    globalThis.MutationObserver = class {
        constructor(callback) { this.callback = callback; observers.push(this); }
        observe() {}
        disconnect() {}
    };
    const { frames, next, posted, list, receipt, moments, restore } = underList();
    try {
        receipt.note();
        next(); next();
        assert.deepEqual([posted, frames.size, observers.length], [[], 0, 1], 'painted under the list: its end is watched');
        list.open = false;
        observers[0].callback([]);
        assert.deepEqual([posted, frames.size], [[], 1], 'a new pair begins');
        moments();
        assert.deepEqual([posted, frames.size], [[], 1], 'no reading moment reads what no paint showed');
        next();
        moments();
        assert.deepEqual([posted, frames.size], [[], 1], 'a callback runs before its frame paints');
        next();
        assert.deepEqual([posted, frames.size], [['row:1@r#under-list'], 0], 'read after a paint that showed it whole');
    } finally {
        restore();
        delete globalThis.MutationObserver;
    }
});

// Owner 28.10 (DESIGN "Unread"): shown whole means every part was on screen at some moment, a moment counting only in a
// focused paint. A tall row the reader scrolls through is read from every paint that showed a part of it, a part one
// paint alone showed included (a 900px row through a 400px band: 0-400, 250-650, then 500-900 to stay); a part no paint
// showed leaves it unread.
test('a tall shared row is read from every paint that showed a part of it, one paint alone too', () => {
    const tall = { address: 'row:1@a#tall', revisions: { 1: 32, 5551: 22 }, top: 100, height: 900 };
    const scrolled = followed([tall]);
    try {
        const { frames, frame, settle, posted, receipt, scrollTo } = scrolled;
        receipt.note(); settle();               // at rest, 0-400 of it in the band (100-500), followed
        receipt.drew();                         // history draws an older page above meanwhile
        scrollTo(250);
        frame();                                // the callbacks before the one paint that shows 250-650
        scrollTo(500);                          // the reader moves on before the next frame
        frame();
        assert.deepEqual([posted, frames.size], [[], 1], '500-900 is in no paint yet: the paint after this frame is followed');
        frame();
        assert.deepEqual([posted, frames.size], [[tall.address], 0], '0-400, 250-650 and 500-900 were each in a focused paint');
        receipt.note(); settle();
        assert.deepEqual(posted, [tall.address], 'reported once');
    } finally { scrolled.restore(); }
    const jumped = followed([{ ...tall, address: 'row:1@b#jumped' }]);
    try {
        const { settle, posted, receipt, scrollTo } = jumped;
        receipt.note(); settle();
        scrollTo(500); settle();
        receipt.note(); settle();
        assert.deepEqual(posted, [], 'a jump from 0-400 to 500-900: 400-500 was in no paint');
    } finally { jumped.restore(); }
});

// A part that clips what it holds is read by what each paint showed of it too, the columns one paint alone showed
// included: what the callback before a paint took of it is read, however the reader pans it before the next callback.
test('a wide block panned between two callbacks is read from the columns each paint showed', () => {
    const block = wideBlock();
    const wide = { address: 'row:1@w#panned', revisions: { 1: 33, 5551: 23 }, top: 150, height: 260, parts: [block] };
    const panned = followed([wide]);
    try {
        const { frames, frame, settle, posted, receipt, pan } = panned;
        receipt.note(); settle();   // at rest, the bubble whole, the block's columns 0-560
        pan(block, 420);
        frame();                    // the callbacks before the one paint that shows columns 420-980
        pan(block, 840);            // the reader pans on before the next frame
        frame();
        assert.deepEqual([posted, frames.size], [[], 1], 'columns 840-1400 are in no paint yet: the paint after this frame is followed');
        frame();
        assert.deepEqual([posted, frames.size], [[wide.address], 0], 'columns 0-560, 420-980 and 840-1400 were each in a focused paint');
    } finally { panned.restore(); }
    const other = wideBlock();
    const jumped = followed([{ ...wide, address: 'row:1@w#jumped', parts: [other] }]);
    try {
        const { settle, posted, receipt, pan } = jumped;
        receipt.note(); settle();
        pan(other, 840); settle();
        receipt.note(); settle();
        assert.deepEqual(posted, [], 'a pan from columns 0-560 to 840-1400: 560-840 was in no paint');
    } finally { jumped.restore(); }
});

// The room's own moments (a jump it makes, a show, a settle: chat.js `note`) read nothing at once, however long ago a
// paint was followed: what they show is read once a paint after them is, and not if the attention ends first.
test('a moment the room makes itself reads only what a paint after it showed under the same attention', () => {
    const tall = { address: 'row:1@j#jumped-to', revisions: { 1: 34, 5551: 24 }, top: 100, height: 900 };
    const { frames, settle, posted, receipt, view, restore } = followed([tall]);
    try {
        receipt.note(); settle();                           // 0-400, followed long since
        view.state.scroll = 250; receipt.note(); settle();  // 250-650
        view.state.scroll = 500; receipt.note({ discrete: true });  // the room scrolls itself to 500-900
        assert.deepEqual([posted, frames.size], [[], 1], 'in no paint yet');
        receipt.attentionChanged();                         // the window loses focus before that paint is followed
        settle();
        assert.deepEqual(posted, [], 'a paint the attention did not last through reads nothing');
        receipt.attentionChanged(); receipt.note({ discrete: true });  // focused again
        settle();
        assert.deepEqual(posted, [tall.address]);
    } finally { restore(); }
});

// In the room's receipt history must first take the row (DESIGN "Unread"): what paints showed of a live frame's row
// counts for nothing there; once history adopts it, its paints from then on are read.
test('in the room\'s receipt a live frame\'s row is read only from paints after history took it', () => {
    const live = { address: 'row:1@l#live-first', revisions: { 1: 35, 5551: 25 }, top: 150, height: 200, live: true };
    const { settle, posted, receipt, view, restore } = followed([live]);
    try {
        receipt.note(); settle();                           // whole in a followed paint, as a live frame drew it
        view.elements[0].dataset.historyId = 'chat:35';     // history adopts the same bubble
        receipt.drew();
        view.state.scroll = 150; receipt.note(); settle();  // its lower half alone, adopted
        assert.deepEqual(posted, [], 'its upper half was painted only as a live frame');
        view.state.scroll = 0; receipt.note(); settle();
        assert.deepEqual(posted, [live.address]);
    } finally { restore(); }
});

// The following ends once the view holds still, whatever its record holds: two bubbles of one message (their
// record is one, kept for one of them), both in part in view, queue no callback after it (ARCH: no hidden frame loop).
test('a view that holds still ends the following, two bubbles of one message in view too', () => {
    const twice = { revisions: { 1: 37, 5551: 27 }, height: 300 };
    const { frames, settle, posted, receipt, restore } = followed([{ ...twice, address: 'row:1@t#twice', top: 50 },
        { ...twice, address: 'row:1@t#twice', top: 350 }]);
    try {
        receipt.note(); settle();
        assert.deepEqual([posted, frames.size], [[], 0], 'neither whole in a paint; nothing more to follow');
        receipt.note(); settle();
        assert.equal(frames.size, 0);
    } finally { restore(); }
});

// An overlay over a row at the callback after a paint (another callback may have opened it before that paint) withholds
// those rows of that paint; they are read once a paint shows them clear.
test('rows an overlay lies over at the callback after a paint are not read from that paint', () => {
    const toasts = [];
    const row = { address: 'row:1@o#toasted', revisions: { 1: 36, 5551: 26 }, top: 150, height: 100 };
    const { next, settle, posted, receipt, restore } = followed([row], { overlays: { '.toast': toasts } });
    try {
        receipt.note();
        next();                                             // whole in the band at the callback before the paint
        const box = { top: 200, bottom: 260, left: 20, right: 580 };
        toasts.push({ getClientRects: () => [box], getBoundingClientRect: () => box });  // over its lower half by the next
        settle();
        assert.deepEqual(posted, [], 'its lower half may have lain under the toast in that paint');
        toasts.length = 0;                                  // gone (its watch: a reading moment)
        receipt.note(); settle();
        assert.deepEqual(posted, [row.address]);
    } finally { restore(); }
});

test('completed and released partial messages retain no DOM subtrees', () => {
    const { post } = recorder();
    const view = feedOf([
        { address: 'row:1@retention#whole', revisions: { 1: 40, 5551: 30 }, top: 150, height: 100 },
        { address: 'row:1@retention#partial', revisions: { 1: 41, 5551: 31 }, top: 280, height: 1000 },
    ]);
    const NativeMap = globalThis.Map, stores = [];
    let tracker;
    globalThis.Map = class extends NativeMap {
        constructor(...args) { super(...args); stores.push(this); }
    };
    try {
        tracker = createSharedReadTracker({ chatId: 1, feed: view.feed, band: view.band, shown: () => true, post });
    } finally {
        globalThis.Map = NativeMap;
    }
    try {
        tracker.sample();
        assert.equal(stores.length, 1);
        assert.deepEqual([...stores[0].keys()], ['row:1@retention#partial'], 'a receipt retains identity, not the completed node');
        tracker.release(view.elements[1]);
        assert.equal(stores[0].size, 0, 'history page retirement drops its partial reading state');
        tracker.release(view.elements[0]);
        tracker.release({ dataset: {} });
        assert.equal(stores[0].size, 0);
    } finally {
        tracker.dispose();
    }
});

// The observer mode (DESIGN "Unread"): `?observer=1` takes the tab out of the owner's reading until `?observer=0`.
// Each case takes its own instance of the module (a query in the specifier), so one case's mode never reaches another.
let viewInstances = 0;
const freshView = () => import(`../modules/read_ahead.js?observer-case-${++viewInstances}`);

// One tab's session storage (`broken`: a document that may not use it) and its history.
function tab(href, held = new Map(), { broken = false } = {}) {
    const writes = [], refuse = () => { if (broken) throw new Error('SecurityError'); };
    globalThis.sessionStorage = {
        setItem(key, value) { refuse(); held.set(key, String(value)); },
        getItem(key) { refuse(); return held.has(key) ? held.get(key) : null; },
        removeItem(key) { refuse(); held.delete(key); },
    };
    const history = { state: { layer: 'drawer' }, replaceState: (...args) => writes.push(args) };
    return { where: { href }, history, writes, held };
}

test('observer=1 keeps the tab out of the owner\'s reading until it opens observer=0; only that parameter leaves', async () => {
    try {
        const view = await freshView();
        const opened = tab('http://127.0.0.1:8765/?a=b%20c&observer=1&flag#/projects/p1?x=1');
        view.captureObserverMode(opened.where, opened.history);
        assert.equal(view.ownerReads(), false);
        // The other parameters keep their spelling; the hash and the entry's state stay.
        assert.deepEqual(opened.writes, [[{ layer: 'drawer' }, '', 'http://127.0.0.1:8765/?a=b%20c&flag#/projects/p1?x=1']]);
        const reloaded = await freshView();  // the same tab reloaded: a new document, the same session storage
        const again = tab('http://127.0.0.1:8765/?a=b%20c&flag#/projects/p1?x=1', opened.held);
        reloaded.captureObserverMode(again.where, again.history);
        assert.deepEqual(again.writes, []);
        assert.equal(reloaded.ownerReads(), false);
        const left = await freshView();  // the tab opens observer=0: a view that reads for the owner again
        const exit = tab('http://127.0.0.1:8765/?observer=0&a=b%20c#/projects/p1', opened.held);
        left.captureObserverMode(exit.where, exit.history);
        assert.equal(left.ownerReads(), true);
        assert.deepEqual([...opened.held], []);
        assert.deepEqual(exit.writes, [[{ layer: 'drawer' }, '', 'http://127.0.0.1:8765/?a=b%20c#/projects/p1']]);
    } finally {
        delete globalThis.sessionStorage;
    }
});

test('an address without observer=1 or observer=0 is left as it is; observer=1 beside observer=0 still asks', async () => {
    try {
        for (const href of ['http://127.0.0.1:8765/#/projects', 'http://127.0.0.1:8765/?observer=true',
            'http://127.0.0.1:8765/?observers=1', 'http://127.0.0.1:8765/?observer=']) {
            const view = await freshView();
            const opened = tab(href);
            view.captureObserverMode(opened.where, opened.history);
            assert.equal(view.ownerReads(), true, href);
            assert.deepEqual([opened.writes, [...opened.held]], [[], []], href);
        }
        const view = await freshView();
        const both = tab('http://127.0.0.1:8765/?observer=0&observer=1');  // any observer=1 asks; every observer field leaves
        view.captureObserverMode(both.where, both.history);
        assert.equal(view.ownerReads(), false);
        assert.equal(both.writes[0][2], 'http://127.0.0.1:8765/');
    } finally {
        delete globalThis.sessionStorage;
    }
});

test('without session storage the mode lives in this document only', async () => {
    try {
        const view = await freshView();
        const opened = tab('http://127.0.0.1:8765/?observer=1', new Map(), { broken: true });
        view.captureObserverMode(opened.where, opened.history);
        assert.equal(view.ownerReads(), false);
        assert.equal(opened.writes[0][2], 'http://127.0.0.1:8765/');
        const reloaded = await freshView();  // a reload of that tab: nothing kept the mode (disclosed limitation)
        const again = tab('http://127.0.0.1:8765/', new Map(), { broken: true });
        reloaded.captureObserverMode(again.where, again.history);
        assert.equal(reloaded.ownerReads(), true);
    } finally {
        delete globalThis.sessionStorage;
    }
});

test('a message shown whole is recorded in a view that reads for the owner and not in an observer view', async () => {
    try {
        for (const [href, expected] of [['http://127.0.0.1:8765/', ['row:1@o#shared']],
            ['http://127.0.0.1:8765/?observer=1', []]]) {
            const view = await freshView();
            const opened = tab(href);
            view.captureObserverMode(opened.where, opened.history);
            const { posted, post } = recorder();
            const shown = feedOf([{ address: 'row:1@o#shared', revisions: { 1: 4, 5551: 2 }, top: 150, height: 100 }]);
            const tracker = view.createSharedReadTracker({ chatId: 1, feed: shown.feed, band: shown.band, shown: () => true, post });
            tracker.sample();
            tracker.dispose();
            assert.deepEqual(posted, expected, href);
        }
    } finally {
        delete globalThis.sessionStorage;
    }
});
