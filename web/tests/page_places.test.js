// What the owner scrolled keeps its place while hidden (page_places.js): a box shown again after `display: none`
// starts at the top in WebKit, so it is put back when its page, Dashboard tab or room is shown again. A room's feed
// and the Logs list keep their own place and are left alone.
import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

import { initDashboard } from '../modules/dashboard.js';
import { initPagePlaces } from '../modules/page_places.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';

function world() {
    const listeners = { doc: new Map(), win: new Map() };
    const on = (where) => (type, fn) => listeners[where].set(type, fn);
    const pages = new Map();
    const doc = { addEventListener: on('doc'), getElementById: (id) => pages.get(id) || null };
    const frames = [];
    const win = { addEventListener: on('win'), requestAnimationFrame: (fn) => frames.push(fn), cancelAnimationFrame() {} };
    const restore = initPagePlaces({ doc, win });
    const box = (root, { owned = false } = {}) => {
        const node = { nodeType: 1, isConnected: true, scrollTop: 0, scrollLeft: 0, matches: () => owned };
        root.boxes.add(node);
        return node;
    };
    const page = (id) => {
        const root = { boxes: new Set(), contains: (node) => root.boxes.has(node) };
        pages.set(id, root);
        return root;
    };
    const scrolled = (node, top, left = 0) => {
        node.scrollTop = top;
        node.scrollLeft = left;
        listeners.doc.get('scroll')({ target: node });
        frames.splice(0).forEach((fn) => fn());  // the frame that follows a scroll event comes before any later task
    };
    return { doc, win, listeners, page, box, scrolled, restore };
}

test('a box scrolled on a page goes back when the page or its tab is shown again; another page is untouched', () => {
    const w = world();
    const settings = w.page('page-settings'), tab = w.page('dashboard-panel-activity');
    const list = w.box(settings), panel = w.box(tab);
    w.scrolled(list, 400, 12);
    w.scrolled(panel, 90);
    list.scrollTop = 0; list.scrollLeft = 0; panel.scrollTop = 0;  // hidden and shown: WebKit starts at the top
    w.listeners.win.get('ouro:page-shown')({ detail: { page: 'settings' } });
    assert.deepEqual([list.scrollTop, list.scrollLeft, panel.scrollTop], [400, 12, 0]);
    w.listeners.win.get('ouro:dashboard-subtab-shown')({ detail: { tab: 'activity' } });
    assert.equal(panel.scrollTop, 90);
});

// Laid out inside a scroll event, WebKit can drop the scrolled box's own scroll anchoring: a scroll is read
// on its frame. A box out of sight by then reads 0, so it keeps the place it had; whatever reads the places first takes
// a box still waiting.
test('a scroll is read on its frame; a box hidden before it keeps its place; a page read before it takes it', () => {
    const listeners = new Map(), frames = new Map();
    let ids = 0, reads = 0, raw = 0, shown = true;
    const box = { nodeType: 1, isConnected: true, scrollLeft: 0, scrollHeight: 2000, matches: () => false,
        get scrollTop() { reads += 1; return shown ? raw : 0; }, set scrollTop(value) { if (shown) raw = value; },
        getClientRects: () => (shown ? [{}] : []) };
    const root = { contains: (node) => node === box, matches: () => false, querySelectorAll: () => [] };
    const win = { addEventListener() {}, requestAnimationFrame: (fn) => { frames.set(++ids, fn); return ids; },
        cancelAnimationFrame: (id) => frames.delete(id) };
    const restore = initPagePlaces({ doc: { addEventListener: (type, fn) => listeners.set(type, fn) }, win, later() {} });
    const scrolled = (top) => { raw = top; listeners.get('scroll')({ target: box }); };
    const frame = () => { for (const [id, fn] of [...frames]) { frames.delete(id); fn(); } };
    const away = () => { shown = false; raw = 0; };  // display: none, as WebKit shows it again: at the top
    scrolled(400);
    scrolled(600);
    assert.deepEqual({ reads, frames: frames.size }, { reads: 0, frames: 1 }, 'nothing is read inside the scroll event');
    frame();
    away(); shown = true; restore(root);
    assert.equal(raw, 600, 'taken on its frame');
    scrolled(800);
    away();
    frame();
    shown = true; restore(root);
    assert.equal(raw, 600, 'hidden before its frame: the place it had, never the 0 a hidden box reads');
    scrolled(700);
    restore.capture(root);
    assert.equal(frames.size, 0, 'read before its frame: taken there');
    away(); shown = true; restore(root);
    assert.equal(raw, 700);
    // A page or a Dashboard tab hidden by a click before the scroll's frame once lost its last scroll.
    // What hides it reads the scrolls still waiting first (app.js commitPage, dashboard.js showTab).
    scrolled(900);
    restore.take();
    away();
    frame();
    shown = true; restore(root);
    assert.deepEqual([raw, frames.size], [900, 0], 'taken by what hides it, before it is hidden');
});

test('a page shown in place of another, and a Dashboard tab in place of another, read the waiting scrolls before hiding', (t) => {
    // The two owners of hiding read what still waits while the page or tab going still shows. app.js is a boot script,
    // so its page switch and the line that hands the Dashboard the places run here lifted out of its source.
    const app = readFileSync(new URL('../app.js', import.meta.url), 'utf8').replace(/\r\n?/g, '\n');
    const from = app.search(/\nfunction commitPage\(/), until = app.indexOf('\n}\n', from + 1);
    const handed = app.indexOf('\ndashboardControls = initDashboard(');
    assert.ok(from >= 0 && until > from && handed >= 0, 'commitPage and the Dashboard\'s start are top-level in app.js');
    const shown = new Set(['chat']), taken = [], restorePlaces = { take: () => taken.push([...shown]) };
    const pages = new Map(['chat', 'files'].map((name) => [`page-${name}`,
        { classList: { add: () => shown.add(name), remove: () => shown.delete(name) } }]));
    const context = vm.createContext({
        state: { activePage: 'chat' }, navState: { activeProjectId: null }, projectInstances: new Map(), restorePlaces,
        roomsOnScreen: () => [], coverRooms() {}, placeWindow: { show() {}, takeFocus() {} }, supersedeLandings() {},
        document: { querySelectorAll: () => [...pages.values()], getElementById: (id) => pages.get(id) || null },
        window: { dispatchEvent() {} }, CustomEvent: class { constructor(type, init) { Object.assign(this, { type, ...init }); } },
        updateUnreadBadge() {}, enterMain() {}, closeProjectPanel() {}, syncNavigationState() {},
        ctx: {}, layers: null, dashboardControls: null, initDashboard: ({ places }) => places,
    });
    vm.runInContext(app.slice(from + 1, until + 2) + app.slice(handed + 1, app.indexOf('\n', handed + 1) + 1), context);
    context.commitPage('files');
    assert.deepEqual([taken, [...shown]], [[['chat']], ['files']], 'a page: read while the page going still shows');
    assert.equal(context.dashboardControls, restorePlaces, 'the Dashboard is handed the places');

    const { mount } = setup(t);
    const content = new NodeStub(); content.id = 'content'; mount.append(content);
    const seen = [];
    let dashboard = null;
    const layers = new Map();
    const open = () => ['logs', 'costs', 'activity'].filter((name) => !dashboard.page.querySelector(`#dashboard-panel-${name}`).hidden);
    dashboard = initDashboard({ state: { activePage: 'dashboard', dashboardActiveSubtab: 'logs' },
        layers: { push: (layer) => layers.set(layer.id, layer), remove: (id) => layers.delete(id) },
        places: { take: () => { if (dashboard) seen.push([dashboard.page.dataset.sectionView, open()]); } } });
    try {
        dashboard.activateTab('costs');
        assert.deepEqual([seen, open()], [[['auto', ['logs']]], ['costs']], 'a Dashboard tab: read while the tab going still shows');
        dashboard.activateTab('activity');
        seen.length = 0;
        layers.get('dashboard-level').onClose();  // its own Back keeps the same place, so app.js does not flush it
        assert.deepEqual(seen, [['page', ['activity']]], 'take Activity’s pending scroll while its pane still shows');
        assert.equal(dashboard.page.dataset.sectionView, 'auto', 'one column returns to the list');
    } finally { dashboard.destroy(); }
});

test('a kept room\'s inner box returns with the room; its feed and the Logs list own their place; a removed box is forgotten', () => {
    const w = world();
    const room = w.page('room');
    const timeline = w.box(room), feed = w.box(room, { owned: true });
    w.scrolled(timeline, 30);
    w.scrolled(feed, 700);
    timeline.scrollTop = 0; feed.scrollTop = 0;
    w.restore(room);
    assert.deepEqual([timeline.scrollTop, feed.scrollTop], [30, 0], 'the feed is its reading owner\'s');
    timeline.isConnected = false;
    timeline.scrollTop = 0;
    w.restore(room);
    assert.equal(timeline.scrollTop, 0, 'gone from the page: nothing to put back');
    assert.doesNotThrow(() => w.restore(null));
});

test('a forward landing resets the page, keeps the list beside it and leaves a captured return intact', () => {
    const w = world(), root = w.page('page-settings');
    const rail = w.box(root), pane = w.box(root), hidden = w.box(root), feed = w.box(root, { owned: true });
    Object.assign(root, { matches: () => false, getClientRects: () => [1],
        querySelectorAll: selector => selector === '*' ? [...root.boxes] : [],
        querySelector: selector => selector === ':scope > .section-pane' ? pane : null });
    rail.matches = selector => selector === '.section-rail';
    rail.closest = selector => selector === '.section-shell' ? root : null;
    for (const box of root.boxes) Object.assign(box, { getClientRects: () => [1],
        scrollHeight: 1000, clientHeight: 100, scrollWidth: 700, clientWidth: 100 });
    hidden.getClientRects = () => [];
    w.scrolled(rail, 120); w.scrolled(pane, 320, 80); w.scrolled(hidden, 220); w.scrolled(feed, 600);
    const back = w.restore.capture(root);
    rail.scrollTop = 535;  // Settings just revealed Extensions for a jump to Browse. Its scroll event is still due.
    w.restore.land(root);
    assert.deepEqual([rail.scrollTop, pane.scrollTop, pane.scrollLeft, hidden.scrollTop, feed.scrollTop], [535, 0, 0, 220, 600]);
    w.restore(root);
    assert.deepEqual([rail.scrollTop, pane.scrollTop], [535, 0], 'a repaint cannot resurrect the stale arrival');
    back();
    assert.deepEqual([rail.scrollTop, pane.scrollTop, pane.scrollLeft, hidden.scrollTop, feed.scrollTop], [120, 320, 80, 220, 600]);
    pane.getClientRects = () => [];
    w.restore.land(root);
    assert.equal(rail.scrollTop, 0, 'in one column the visible list itself is the destination');
});

test('a return within its fade\'s depth goes to the top, and a list beside its open page shows the row naming it', () => {
    const w = world(), root = w.page('page-settings');
    w.win.getComputedStyle = () => ({ getPropertyValue: (name) => (name === '--scroll-fade-edge' ? '32px' : ''), overflowY: 'auto' });
    const box = (top, fades = true) => ({ isConnected: true, scrollTop: top, scrollLeft: 0, scrollHeight: 2000, clientHeight: 600,
        scrollWidth: 100, clientWidth: 100, clientTop: 0, matches: (selector) => fades && selector === '.scroll-fade-y',
        ownerDocument: { defaultView: w.win }, getBoundingClientRect: () => ({ top: 0, bottom: 600, left: 0, right: 100 }) });
    const rail = box(0), pane = box(12), deep = box(240), plain = box(12, false);
    // The row naming the open page lies under the rail's lower edge: the owner had scrolled the list away from it. The
    // sheets decide whether the page's column is drawn beside it (the Dashboard's automatic view names no column).
    let columns = 2;
    const column = { getClientRects: () => (columns === 2 ? [1] : []) };
    const shell = { querySelector: (selector) => (selector === ':scope > .section-pane' ? column : null) };
    const row = { parentElement: rail, getClientRects: () => [1], getBoundingClientRect: () => ({ top: 700, bottom: 748 }),
        closest: (selector) => (selector === '.section-shell' ? shell : null) };
    let beside = false;
    Object.assign(root, { matches: () => false, parentElement: null,
        querySelectorAll: (selector) => (selector === '*' ? [rail, pane, deep, plain] : beside ? [row] : []) });
    const back = w.restore.capture(root);
    back();
    assert.deepEqual([rail.scrollTop, pane.scrollTop, deep.scrollTop, plain.scrollTop], [0, 0, 240, 12],
        'a few pixels under a fade go to the top; a real place, or a box without a fade, keeps its pixels');
    beside = true;
    columns = 1;
    back();
    assert.equal(rail.scrollTop, 0, 'a list standing alone names no page: its chosen row stays where the list was left');
    columns = 2;
    back();
    assert.equal(rail.scrollTop, 748 - (600 - 32), 'the naming row comes in just past the lower fade');
    // The pressed row's own reveal (scroll_fade.js, on its focus) moves its list a few pixels: the top wins.
    const pressed = { isConnected: true, parentElement: root, matches: () => true, closest: () => null,
        getClientRects: () => [1], focus: () => { pane.scrollTop = 19; } };
    root.contains = (node) => node === pressed;
    w.restore.capture(root, pressed)();
    assert.equal(pane.scrollTop, 0, 'a reveal that leaves the list within its fade\'s depth settles at the top');
    // The pressed row lies in the same list. Near the naming row, both come into view; too far from it to share the
    // view, the list stays where the owner left it and the pressed row keeps its view.
    rail.contains = (node) => node === pressed;
    // A pressed row whose sub-pixel height crosses the lower fade by less than a pixel still shares the view.
    for (const [at, expected] of [[520, 748 - (600 - 32)], [100, 40], [180 + 600 - 32 - 48 + 0.4, 748 - (600 - 32)]]) {
        pressed.getBoundingClientRect = () => ({ top: at - rail.scrollTop, bottom: at + 48 - rail.scrollTop });
        row.getBoundingClientRect = () => ({ top: 700 - rail.scrollTop, bottom: 748 - rail.scrollTop });
        pressed.focus = () => {};
        rail.scrollTop = 40;  // the naming row lies under the lower edge, the pressed row in view
        const later = w.restore.capture(root, pressed);
        later();
        assert.ok(Math.abs(rail.scrollTop - expected) <= 1, `${at}: ${rail.scrollTop}`);
    }
});

test('disposal releases a room\'s places even before another page restore', () => {
    const w = world(), room = w.page('room');
    const box = w.box(room);
    w.scrolled(box, 120);
    w.restore.forget(room);
    box.scrollTop = 0;
    w.restore(room);
    assert.equal(box.scrollTop, 0);
});

test('each return restores its own nested scrolls and pressed row, falling back when that row is removed', () => {
    const w = world(), root = w.page('page-files');
    const box = w.box(root);
    Object.assign(root, { matches: () => false, querySelectorAll: () => [box] });
    Object.assign(box, { scrollHeight: 1000, clientHeight: 100, scrollWidth: 700, clientWidth: 100 });
    let focused;
    const anchor = (name) => ({ isConnected: true, parentElement: root, matches: () => true,
        closest: () => null, getClientRects: () => [1], focus: () => { focused = name; } });
    const row = anchor('pressed'), next = anchor('next');
    root.boxes.add(row); row.nextElementSibling = next;
    box.scrollTop = 320; box.scrollLeft = 80;
    const restore = w.restore.capture(root, row);
    box.scrollTop = 640; box.scrollLeft = 180;
    const later = w.restore.capture(root, row);
    restore();
    assert.deepEqual([box.scrollTop, box.scrollLeft, focused], [320, 80, 'pressed']);
    row.isConnected = false;
    later();
    assert.deepEqual([box.scrollTop, box.scrollLeft, focused], [640, 180, 'next']);
});

test('a returned row takes focus for either input, but only a keyboard return paints its ring', () => {
    const w = world(), root = w.page('page-files');
    Object.assign(root, { matches: () => false, querySelectorAll: () => [] });
    const handlers = new Map(), attrs = new Map();
    let focused = 0;
    const row = { isConnected: true, parentElement: root, matches: () => true, closest: () => null,
        getClientRects: () => [1], focus: () => focused++, setAttribute: (key, value) => attrs.set(key, value),
        removeAttribute: key => attrs.delete(key), addEventListener: (key, fn) => handlers.set(key, fn),
        removeEventListener: key => handlers.delete(key) };
    root.boxes.add(row);
    const restore = w.restore.capture(root, row);
    for (const keyboard of [false, true, false]) {
        restore({ keyboard });
        assert.equal(attrs.get('data-return-focus'), keyboard ? 'keyboard' : 'pointer');
        handlers.get('blur')();
        assert.equal(attrs.has('data-return-focus'), false);
    }
    assert.equal(focused, 3);
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
    assert.match(css, /:root \[data-return-focus="pointer"\]:focus \{ outline: none; \}/,
        'the return input overrides button.settings-row:focus-visible as well as section rows');
    assert.match(css, /:root \[data-return-focus="keyboard"\]:focus \{ outline: 2px solid var\(--focus-accent-border\)/);
});

test('Logs owns its actual scroller; generic page restoration still restores other boxes', () => {
    const w = world(), tab = w.page('dashboard-panel-logs');
    // Match the real IDs against the production selector rather than pre-answering `matches` as owned.
    const byId = (id) => ({ nodeType: 1, isConnected: true, scrollTop: 0, scrollLeft: 0,
        matches: (selector) => selector.split(',').some(part => part.trim() === `#${id}`) });
    const logs = byId('page-logs'), other = byId('activity-list');
    tab.boxes.add(logs); tab.boxes.add(other);
    w.scrolled(logs, 900); w.scrolled(other, 40);
    logs.scrollTop = 0; other.scrollTop = 0;
    w.listeners.win.get('ouro:dashboard-subtab-shown')({ detail: { tab: 'logs' } });
    assert.deepEqual([logs.scrollTop, other.scrollTop], [0, 40], 'only logs.js restores #page-logs');
});

test('a jump from a closed popup returns focus to its surviving trigger, not a hidden row', () => {
    const w = world(), root = w.page('page-chat');
    Object.assign(root, { matches: () => false, querySelectorAll: () => [] });
    const popup = { id: 'room-shade' };
    let open = true, focused;
    const row = { isConnected: true, closest: (selector) => selector.includes('role=') ? popup : open ? null : popup,
        getClientRects: () => open ? [1] : [], focus: () => { focused = 'row'; }, matches: () => true };
    const trigger = { isConnected: true, getAttribute: () => 'room-shade', getClientRects: () => [1],
        closest: () => null, matches: () => true, focus: () => { focused = 'trigger'; } };
    w.doc.querySelectorAll = () => [trigger];
    const restore = w.restore.capture(root, row);
    restore(); assert.equal(focused, 'row');
    open = false;
    restore(); assert.equal(focused, 'trigger');
});

// A repaint keeps the reading place: WebKit holds a box in a size container to what remains while a part with an <svg>
// is drawn again (page_places.js). The change is seen after it lands, before the frame is painted. Boxes stand on an
// Element whose `scrollTop` the platform owns (`raw`), as a browser's do: a write is held to what the box can reach, a
// box out of sight reads 0 for its scroll and its heights and takes no write, and the platform's scroll methods and
// `scrollIntoView` do not pass through `scrollTop`. `engine` is what the engine's one probe answers; it is asked
// after the scroll event that first needs it, which `scrolled` lets pass.
function repaintWorld({ engine = true } = {}) {
    let notify = null;
    let observed = false;
    let asked = 0;
    const afterEvent = [];
    const scrollListeners = [];
    class Element {}
    const land = (box, top) => { if (box.rendered) box.raw = Math.max(0, Math.min(Number(top) || 0, box.scrollHeight - box.clientHeight)); };
    Object.defineProperty(Element.prototype, 'scrollTop', { configurable: true,
        get() { return this.rendered ? this.raw : 0; }, set(value) { land(this, value); } });
    Object.defineProperty(Element.prototype, 'scrollHeight', { configurable: true,
        get() { return this.rendered ? this.holds : 0; }, set(value) { this.holds = value; } });
    Object.defineProperty(Element.prototype, 'clientHeight', { configurable: true, get() { return this.rendered ? 500 : 0; } });
    Element.prototype.scrollTo = function scrollTo({ top }) { land(this, top); };
    Element.prototype.scroll = function scroll(left, top) { land(this, top); };
    Element.prototype.scrollBy = function scrollBy(left, top) { land(this, this.raw + top); };
    Element.prototype.scrollIntoView = function scrollIntoView() { land(this.parentElement, this.at); };
    const platformIntoView = Element.prototype.scrollIntoView;
    const element = (parent, { container = false, height = 2000, owned = false, at = 0 } = {}) => {
        const node = Object.assign(Object.create(Element.prototype), { nodeType: 1, parentElement: parent, isConnected: true,
            rendered: true, raw: 0, scrollLeft: 0, holds: height, container, owned, at,
            getClientRects() { return this.rendered ? [{}] : []; },
            contains(other) { for (let n = other; n; n = n.parentElement) if (n === this) return true; return false; },
            closest() { for (let n = this; n; n = n.parentElement) if (n.owned) return n; return null; },
            matches() { return this.owned; } });
        return node;
    };
    const content = element(null);
    const doc = { body: content, getElementById: () => content, addEventListener: (type, fn) => scrollListeners.push(fn) };
    const pageShown = [];
    const win = { Element, addEventListener: (type, fn) => { if (type === 'ouro:page-shown') pageShown.push(fn); },
        getComputedStyle: (el) => ({ containerType: el.container ? 'inline-size' : 'normal' }),
        MutationObserver: class { constructor(fn) { notify = fn; }
            observe(root, options) { assert.equal(root, content); assert.ok(options.childList && options.subtree); observed = true; } } };
    let inEvent = false;
    initPagePlaces({ doc, win, later: (run) => afterEvent.push(run),
        drops: () => { assert.ok(!inEvent, 'the engine is not asked inside a scroll event'); asked += 1; return engine; } });
    // The owner scrolls: the platform moves the box, then says so. The engine's drop moves it and says nothing yet.
    const scrolled = (box, top) => {
        box.raw = top;
        inEvent = true;
        scrollListeners.forEach((fn) => fn({ target: box }));
        inEvent = false;
        afterEvent.splice(0).forEach((run) => run());
    };
    const dropped = (box, to = 0) => { box.raw = to; };
    const changed = (...targets) => { assert.ok(observed, 'the document is watched'); notify(targets.map((target) => ({ target }))); };
    return { content, element, scrolled, dropped, changed, shown: () => pageShown.forEach((fn) => fn({ detail: { page: 'any' } })),
        watched: () => observed, asked: () => asked, intoViewIsPlatforms: () => Element.prototype.scrollIntoView === platformIntoView };
}

test('a box a repaint dropped goes back where the owner left it, in a size container only', () => {
    const w = repaintWorld();
    const page = w.element(w.content, { container: true });
    const box = w.element(page), under = w.element(page, { height: 4000 }), plain = w.element(w.content);
    w.scrolled(box, 480); w.scrolled(under, 2500); w.scrolled(plain, 480);
    w.dropped(box); w.dropped(plain);  // WebKit: the part drawn again held an <svg>
    w.dropped(under, 910);             // part of the way: 1410 px of cards stand above the part drawn again
    w.changed(w.element(box), w.element(under), w.element(plain));
    assert.deepEqual([box.scrollTop, under.scrollTop, plain.scrollTop], [480, 2500, 0]);
});

test('a change outside a size container costs the box no layout read; inside one the box is read and put back', () => {
    const w = repaintWorld();
    const page = w.element(w.content, { container: true });
    const box = w.element(page), plain = w.element(w.content);
    w.scrolled(box, 300); w.scrolled(plain, 300);
    const reads = new Map([[box, 0], [plain, 0]]);
    for (const each of [box, plain]) Object.defineProperty(each, 'scrollHeight', { get() { reads.set(each, reads.get(each) + 1); return 2000; } });
    w.dropped(box); w.dropped(plain);
    w.changed(w.element(box), w.element(plain));
    assert.equal(reads.get(plain), 0);
    assert.ok(reads.get(box) > 0);
    assert.equal(box.scrollTop, 300);
});

test('a box that lost only what it no longer holds is where it should be; one that lost more goes to its place or its new end', () => {
    const w = repaintWorld();
    const page = w.element(w.content, { container: true });
    const top = w.element(page), kept = w.element(page), end = w.element(page), on = w.element(page);
    w.scrolled(top, 0); w.scrolled(kept, 1000); w.scrolled(end, 1500); w.scrolled(on, 480);
    kept.scrollHeight = 1700; w.dropped(kept, 700);  // a card above the reader went: the engine kept the row, 300 up
    end.scrollHeight = 1972; w.dropped(end);         // read to its end, one row fewer, and dropped
    w.dropped(on, 700);                              // the owner scrolled on; the platform has not said so yet
    w.changed(w.element(top), w.element(kept), w.element(end), w.element(on));
    assert.deepEqual([top.scrollTop, kept.scrollTop, end.scrollTop, on.scrollTop], [0, 700, 1472, 700]);
    // Where each was left is its place now: the next drop puts it back there.
    w.dropped(kept); w.dropped(on);
    w.changed(w.element(kept), w.element(on));
    assert.deepEqual([kept.scrollTop, on.scrollTop], [700, 700]);
    // A list read to its end that loses a few rows at a time follows its end, however much it has lost in all.
    for (const height of [1700, 1440]) {
        end.scrollHeight = height; w.dropped(end);
        w.changed(w.element(end));
        assert.equal(end.scrollTop, height - 500);
    }
});

test('something else shown in the box is not sent to the old place; the same thing a little longer is', () => {
    const w = repaintWorld();
    const page = w.element(w.content, { container: true });
    const folder = w.element(page), list = w.element(page), grown = w.element(page);
    for (const each of [folder, list, grown]) w.scrolled(each, 480);
    folder.scrollHeight = 5000;  // another folder: much more than it held
    list.scrollHeight = 2300;    // the same list with a few more rows
    w.dropped(folder); w.dropped(list);
    w.changed(w.element(folder), w.element(list));
    assert.deepEqual([folder.scrollTop, list.scrollTop], [0, 480]);
    // A list that grows through repaints that leave it in place: each tells what it holds now.
    for (const height of [2400, 2800, 3200]) { grown.scrollHeight = height; w.changed(w.element(grown)); }
    w.dropped(grown);
    w.changed(w.element(grown));
    assert.equal(grown.scrollTop, 480);
});

test('a feed and what it holds are its owner\'s; their neighbour goes back', () => {
    const w = repaintWorld();
    const page = w.element(w.content, { container: true });
    const feed = w.element(page, { owned: true }), box = w.element(page);
    const inFeed = w.element(feed);  // a long code block inside a message
    w.scrolled(feed, 480); w.scrolled(inFeed, 480); w.scrolled(box, 480);
    w.dropped(feed); w.dropped(inFeed); w.dropped(box);
    w.changed(w.element(feed), w.element(inFeed), w.element(box));
    assert.deepEqual([feed.scrollTop, inFeed.scrollTop, box.scrollTop], [0, 0, 480]);
});

test('a page that moves a remembered box itself moves its place: a repaint in the same moment keeps that move', () => {
    const w = repaintWorld();
    const page = w.element(w.content, { container: true });
    const box = w.element(page);
    w.scrolled(box, 480);
    box.scrollTop = 0;  // a new circle's form, shown from the top, drawn in the same moment
    w.changed(w.element(box));
    assert.equal(box.scrollTop, 0);
    box.scrollTo({ top: 300 });
    w.dropped(box);  // WebKit: then a repaint drops it
    w.changed(w.element(box));
    assert.equal(box.scrollTop, 300);
    box.scrollTo({ top: 0 });
    w.changed(w.element(box));
    assert.equal(box.scrollTop, 0);
    w.scrolled(box, 480);
    w.element(box, { at: 120 }).scrollIntoView();  // a found row is brought into view, above where the owner was
    w.changed(w.element(box));
    assert.equal(box.scrollTop, 120);
    for (const [move, lands] of [[() => box.scroll(0, 60), 60], [() => box.scrollBy(0, -400), 80]]) {
        w.scrolled(box, 480);
        move();
        w.changed(w.element(box));
        assert.equal(box.scrollTop, lands);
    }
});

test('a write that does not land keeps the place: a box out of sight, and content that is not there yet', () => {
    const w = repaintWorld();
    const page = w.element(w.content, { container: true });
    const tab = w.element(page), away = w.element(page), late = w.element(page);
    w.scrolled(tab, 300); w.scrolled(away, 300); w.scrolled(late, 300);
    tab.rendered = false;                       // another tab is chosen: this one is out of sight
    away.rendered = false;                      // its page was left
    late.scrollHeight = 500; late.raw = 0;      // its rows are being read again
    w.shown();                                  // the page is shown again: every box under it is asked back
    away.scrollTop = away.scrollTop;            // a page drawing again while away puts back what it read: 0
    w.changed(w.element(away), w.element(tab)); // and what it drew is seen while it is out of sight
    assert.deepEqual([tab.scrollTop, away.scrollTop, late.scrollTop], [0, 0, 0]);
    for (const each of [tab, away]) { each.rendered = true; each.raw = 0; }  // shown again, each starts at its top (WebKit)
    late.scrollHeight = 2000;                   // the rows arrived
    w.shown();
    assert.deepEqual([tab.scrollTop, away.scrollTop, late.scrollTop], [300, 300, 300]);
});

test('an engine that keeps the place is left alone; one that drops it is asked once, at the first scroll', () => {
    const keeps = repaintWorld({ engine: false }), drops = repaintWorld();
    assert.deepEqual([keeps.asked(), drops.asked()], [0, 0]);
    const boxes = [keeps, drops].map((w) => {
        const box = w.element(w.element(w.content, { container: true }));
        w.scrolled(box, 480); w.scrolled(box, 500);
        return box;
    });
    assert.deepEqual([keeps.asked(), drops.asked()], [1, 1]);
    assert.deepEqual([keeps.watched(), drops.watched()], [false, true]);
    assert.deepEqual(boxes.map((box) => Object.prototype.hasOwnProperty.call(box, 'scrollTop')), [false, true]);
    assert.deepEqual([keeps.intoViewIsPlatforms(), drops.intoViewIsPlatforms()], [true, false]);
});
