import test from 'node:test';
import assert from 'node:assert/strict';
import { bindDialogLayer, clearReloadParams, createLayerStack, shellLayers } from '../modules/layers.js';

test('a destination level sits under its jump; its named parent control closes that level alone', () => {
    const layers = createLayerStack({ doc: null, win: null }), closed = [];
    layers.push({ id: 'jump', page: true, returnTo: {}, onClose: () => closed.push('jump') });
    layers.push({ id: 'level', page: true, before: 'jump', onClose: () => closed.push('level') });
    assert.deepEqual(layers.ids(), ['level', 'jump']);
    layers.back('control', 'level');
    assert.deepEqual(closed, ['level']);
    assert.deepEqual(layers.ids(), ['jump']);
    layers.back('history');
    assert.deepEqual(closed, ['level', 'jump']);
    assert.equal(layers.size(), 0);
    layers.destroy();
});

test('boot hints are consumed by the history owner without erasing a layer or a page address', () => {
    const state = { ouroborosLayer: true }, calls = [];
    const win = { location: { href: 'https://local/?room=2&_ouro_reason=refresh&_ouro_refresh=1#settings' },
        history: { state, replaceState: (...args) => calls.push(args) } };
    clearReloadParams(win);
    assert.equal(calls.length, 1);
    assert.equal(calls[0][0], state);
    assert.equal(String(calls[0][2]), 'https://local/?room=2#settings');
    win.location.href = 'https://local/?room=2#settings';
    clearReloadParams(win);
    assert.equal(calls.length, 1, 'ordinary addresses take no write');
});

// The layer stack (P2): one dismiss for every layer, one history entry while any is open, inert outside a modal
// layer, focus into the layer and back to the opener. A fake DOM small enough to read: nodes with parents,
// children, `inert`, `contains` and `focus`; a window with listeners; a history that records its calls.

function makeDoc() {
    const doc = { activeElement: null };
    function node(tag, parent) {
        const n = {
            tagName: tag.toUpperCase(), children: [], parentElement: null, inert: false, isConnected: true, attrs: {},
            tabIndex: null, ownerDocument: doc,
            hasAttribute(name) { return name in this.attrs; },
            setAttribute(name, value) { this.attrs[name] = value; },
            contains(other) { for (let x = other; x; x = x.parentElement) if (x === this) return true; return false; },
            closest(selector) {
                if (!selector.includes('[inert]')) return null;
                for (let x = this; x; x = x.parentElement) if (x.inert) return x;
                return null;
            },
            focus() { doc.activeElement = this; },
            querySelector() { return null; },
            getClientRects() { return this.shown === false ? [] : [{}]; },
            dispatchEvent(event) { for (let x = this; x; x = x.parentElement) x.onkey?.(event); return !event.defaultPrevented; },
        };
        if (parent) { n.parentElement = parent; parent.children.push(n); }
        return n;
    }
    doc.body = node('body');
    doc.body.querySelector = () => null;
    doc.querySelector = (selector) => (selector === 'dialog[open]' && doc.dialogOpen ? {} : null);
    doc.dialogs = [];
    doc.querySelectorAll = () => doc.dialogs;
    doc.activeElement = doc.body;
    return { doc, node };
}

function makeWin() {
    const listeners = new Map();
    const history = { calls: [], pushState(state, title) { this.calls.push(['push', state, title]); }, back() { this.calls.push(['back']); } };
    const win = {
        history, listeners,
        addEventListener(type, fn) { if (!listeners.has(type)) listeners.set(type, new Set()); listeners.get(type).add(fn); },
        removeEventListener(type, fn) { listeners.get(type)?.delete(fn); if (!listeners.get(type)?.size) listeners.delete(type); },
        fire(type, event = {}) { for (const fn of [...(listeners.get(type) || [])]) fn(event); },
        KeyboardEvent: class {
            constructor(type, init) { Object.assign(this, { type, defaultPrevented: false }, init); }
            preventDefault() { this.defaultPrevented = true; }
        },
        Event: class { constructor(type, init) { Object.assign(this, { type }, init); } },
    };
    return win;
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

function world() {
    const { doc, node } = makeDoc();
    const app = node('div', doc.body);
    const sidebar = node('nav', app);
    const content = node('main', app);
    const panel = node('aside', app);
    const toast = node('div', doc.body);
    const win = makeWin();
    const layers = createLayerStack({ win, doc, history: win.history });
    return { doc, node, app, sidebar, content, panel, toast, win, layers };
}

test('push, top, size, pop through the owner, remove is idempotent', () => {
    const w = world();
    const closed = [];
    assert.equal(w.layers.size(), 0);
    w.layers.push({ id: 'drawer', el: w.sidebar, onClose: (reason) => { closed.push(['drawer', reason]); w.layers.remove('drawer'); } });
    w.layers.push({ id: 'project', el: w.panel, modal: false, onClose: (reason) => closed.push(['project', reason]) });
    assert.deepEqual(w.layers.ids(), ['drawer', 'project']);
    assert.equal(w.layers.top(), 'project');
    assert.equal(w.layers.pop('escape'), true);
    // The owner that forgot to call remove is removed by the stack itself; the owner that did is not removed twice.
    assert.deepEqual(closed, [['project', 'escape']]);
    assert.equal(w.layers.size(), 1);
    assert.equal(w.layers.pop('scrim'), true);
    assert.deepEqual(w.layers.ids(), []);
    assert.equal(w.layers.pop(), false, 'nothing to pop');
    assert.equal(w.layers.remove('drawer'), false);
    // Pushing a known id keeps its place and takes new facts.
    w.layers.push({ id: 'a', el: w.sidebar, onClose() {} });
    w.layers.push({ id: 'b', el: w.panel, onClose() {} });
    w.layers.push({ id: 'a', el: w.sidebar, modal: false, onClose() {} });
    assert.deepEqual(w.layers.ids(), ['a', 'b']);
    w.layers.destroy();
});

test('Escape clears search first; shortcut, mouse and host Back dismiss the popup before the page layer, and root is quiet', () => {
    for (const input of ['shortcut', 'mouse', 'host']) {
        const w = world(), closed = [];
        let routed = 0;
        for (const button of [0, 1, 2, 3, 4]) w.win.fire('pointerdown', { button, stopPropagation() { routed++; } });
        assert.equal(routed, 2, 'only browser history buttons bypass click-away handlers');
        const field = w.node('input', w.content);
        field.matches = selector => selector.includes('search');
        field.value = 'words'; field.focus();
        w.layers.push({ id: 'return', page: true, modal: false, focus: false, onClose: () => closed.push('page') });
        w.win.fire('keydown', { key: 'Escape', preventDefault() {} });
        assert.equal(field.value, ''); assert.equal(w.layers.size(), 1);
        const popup = w.node('div', w.doc.body);
        popup.onkey = event => { if (event.key === 'Escape') { event.preventDefault(); closed.push('popup'); w.doc.dialogs = []; } };
        w.doc.dialogs = [popup];
        const press = () => input === 'host' ? w.layers.back('host-back')
            : input === 'mouse' ? (w.win.fire('auxclick', { button: 3, preventDefault() {} }), w.win.fire('popstate'))
                : w.win.fire('keydown', { key: '[', metaKey: true, preventDefault() {} });
        press(); assert.deepEqual(closed, ['popup']); assert.equal(w.layers.size(), 1);
        press(); assert.deepEqual(closed, ['popup', 'page']);
        press(); assert.deepEqual(closed, ['popup', 'page'], 'at root nothing is dismissed');
        w.layers.destroy(); assert.equal(w.win.listeners.size, 0);
    }
});

test('a new layer waits for consumption of the old sentinel before arming its own', async () => {
    const w = world();
    w.layers.push({ id: 'old', focus: false }); await tick();
    w.layers.remove('old'); await tick();
    w.layers.push({ id: 'new', focus: false }); await tick();
    assert.deepEqual(w.win.history.calls.map(call => call[0]), ['push', 'back']);
    w.win.fire('popstate'); await tick();
    assert.deepEqual(w.layers.ids(), ['new']);
    assert.deepEqual(w.win.history.calls.map(call => call[0]), ['push', 'back', 'push']);
    w.layers.destroy();
});

test('a page reloaded with a layer open owes no blank Back: its entry serves the layer that opens anew, else it is given up', async () => {
    for (const opens of [true, false]) {
        const w = world();
        w.layers.destroy();
        w.win.history.state = { ouroLayers: 1 };  // the entry the reload stands on
        const layers = createLayerStack({ win: w.win, doc: w.doc, history: w.win.history });
        layers.batch(() => { if (opens) layers.push({ id: 'place', focus: false }); });  // app.js, once the start knows its page
        await tick();
        assert.deepEqual([w.win.history.calls.map((call) => call[0]), layers.historyArmed()], opens ? [[], true] : [['back'], false]);
        layers.destroy();
    }
});

test('at another interface size the entry a reload stands on is kept for the next layer: going back takes the page\'s scale away', async () => {
    const w = world();
    w.layers.destroy();
    w.win.history.state = { ouroLayers: 1 };
    w.doc.documentElement = { ...w.doc.documentElement, style: { getPropertyValue: (name) => (name === '--interface-scale' ? '0.799' : '') } };
    const layers = createLayerStack({ win: w.win, doc: w.doc, history: w.win.history });
    layers.batch(() => {});
    await tick();
    assert.deepEqual(w.win.history.calls, []);
    layers.push({ id: 'place', focus: false });
    await tick();
    assert.deepEqual([w.win.history.calls, layers.historyArmed()], [[], true], 'the layer stands on it');
    layers.destroy();
});

test('Escape closes the top layer unless something inside took the key or a native dialog is open', () => {
    const w = world();
    const closed = [];
    w.layers.push({ id: 'drawer', el: w.sidebar, onClose: () => closed.push('drawer') });
    const prevented = { key: 'Escape', defaultPrevented: true, preventDefault() {} };
    w.win.fire('keydown', prevented);
    assert.deepEqual(closed, [], 'a menu that prevented default owns its Escape');
    w.doc.dialogOpen = true;
    w.win.fire('keydown', { key: 'Escape', defaultPrevented: false, preventDefault() {} });
    assert.deepEqual(closed, [], 'a native <dialog> owns Escape until it adapts');
    w.doc.dialogOpen = false;
    const event = { key: 'Escape', defaultPrevented: false, prevented: false, preventDefault() { this.prevented = true; } };
    w.win.fire('keydown', event);
    assert.deepEqual(closed, ['drawer']);
    assert.equal(event.prevented, true);
    assert.equal(w.layers.size(), 0);
    w.win.fire('keydown', { key: 'Escape', defaultPrevented: false, preventDefault() { throw new Error('nothing open'); } });
    w.layers.destroy();
});

test('one same-URL history entry while any layer is open; popstate pops one; a programmatic close consumes it', async () => {
    const w = world();
    const closed = [];
    const drawer = { id: 'drawer', el: w.sidebar, onClose: (reason) => { closed.push(['drawer', reason]); w.layers.remove('drawer'); } };
    const project = { id: 'project', el: w.panel, onClose: (reason) => { closed.push(['project', reason]); w.layers.remove('project'); } };
    w.layers.push(drawer);
    w.layers.push(project);
    await tick();
    assert.deepEqual(w.win.history.calls, [['push', { ouroLayers: 1 }, '']], 'two layers, one entry');
    assert.equal(w.layers.historyArmed(), true);
    // The system Back closes the top layer, and the entry is re-armed while the other stays open.
    w.win.fire('popstate');
    assert.deepEqual(closed, [['project', 'history']]);
    await tick();
    assert.deepEqual(w.win.history.calls.slice(1), [['push', { ouroLayers: 1 }, '']]);
    // Closing the last layer from a button consumes the entry; the popstate that causes is not a dismiss.
    w.layers.pop('close');
    assert.deepEqual(closed.at(-1), ['drawer', 'close']);
    await tick();
    assert.deepEqual(w.win.history.calls.at(-1), ['back']);
    assert.equal(w.layers.historyArmed(), false);
    w.win.fire('popstate');
    assert.equal(closed.length, 2, 'the swallowed popstate closed nothing');
    // "Close the drawer, open the Project" within one task leaves the one entry in place: no back, no extra push.
    const before = w.win.history.calls.length;
    w.layers.push(drawer);
    await tick();
    w.layers.remove('drawer');
    w.layers.push(project);
    await tick();
    assert.deepEqual(w.win.history.calls.slice(before), [['push', { ouroLayers: 1 }, '']]);
    assert.equal(w.layers.historyArmed(), true);
    // A document whose history refuses: layers still open and close.
    w.win.history.pushState = () => { throw new Error('sandboxed'); };
    w.layers.remove('project');
    await tick();
    w.layers.push(drawer);
    await tick();
    assert.equal(w.layers.size(), 1);
    w.layers.destroy();
});

test('browser Back retains a pending asynchronous close and a refusal; a stale completion cannot remove a new layer', async () => {
    const w = world();
    let decide, attempts = 0;
    const decision = new Promise(resolve => { decide = resolve; });
    w.layers.push({ id: 'return', page: true, modal: false, focus: false,
        onClose: () => { attempts++; return decision; } });
    await tick();
    w.win.fire('popstate');
    await tick();
    assert.equal(w.layers.top(), 'return');
    assert.equal(w.layers.historyArmed(), true, 'browser Back is re-armed while the owner decides');
    w.layers.pop('escape');
    w.win.fire('popstate');
    await tick();
    assert.equal(w.layers.historyArmed(), true, 'a repeated browser Back is also re-armed while pending');
    assert.equal(attempts, 1, 'another dismiss does not start the same leave again');
    decide(false);
    await tick();
    assert.equal(w.layers.top(), 'return', 'refused navigation keeps the return');
    let finish;
    w.layers.push({ id: 'return', onClose: () => new Promise(resolve => { finish = resolve; }) });
    w.layers.pop('escape');
    w.layers.remove('return');
    w.layers.push({ id: 'return', page: true, modal: false, focus: false });
    finish(true);
    await tick();
    assert.equal(w.layers.top(), 'return', 'the old close cannot retire its replacement');
    w.layers.destroy();
});

test('a second Back or Escape during a pending jump is held for the returned level, with one history entry', async () => {
    for (const second of ['history', 'escape']) {
        const w = world();
        let resolve, closed = 0;
        w.layers.push({ id: 'page-return-1', page: true, modal: false, focus: false,
            onClose: () => new Promise(done => { resolve = done; }).then(() => {
                w.layers.batch(() => {
                    w.layers.remove('page-return-1');
                    w.layers.push({ id: 'tools', page: true, modal: false, focus: false, onClose: () => { closed++; } });
                });
            }) });
        await tick();
        w.layers.back('control');
        if (second === 'history') w.win.fire('popstate');
        else w.win.fire('keydown', { key: 'Escape', preventDefault() {} });
        await tick();
        assert.equal(w.layers.historyArmed(), true, 'pending return still owns browser Back');
        assert.equal(closed, 0, 'the second press waits for arrival');
        resolve(); await tick();
        assert.equal(closed, 1, 'the held press closes the returned level exactly once');
        assert.equal(w.layers.size(), 0);
        assert.equal(w.layers.historyArmed(), false, 'the last level consumes the sole sentinel');
        assert.equal(w.win.history.calls.filter(([kind]) => kind === 'back').length, 1);
        w.layers.destroy();
    }
});

test('a modal layer makes everything outside it inert; a non-modal one leaves the sidebar live', () => {
    const w = world();
    w.toast.inert = true;  // the page had already made this inert: the stack leaves it alone
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });
    assert.equal(w.sidebar.inert, false);
    assert.equal(w.content.inert, true);
    assert.equal(w.panel.inert, true);
    assert.equal(w.app.inert, false, 'the ancestor of the layer stays live');
    w.layers.remove('drawer');
    assert.equal(w.content.inert, false);
    assert.equal(w.panel.inert, false);
    assert.equal(w.toast.inert, true, 'what the page inerted stays inert');
    w.layers.push({ id: 'project', el: w.panel, modal: false, onClose() {} });
    assert.equal(w.sidebar.inert, false);
    assert.equal(w.content.inert, false);
    // The phone: the drawer (modal) opens over the Project layer; the panel below goes inert, the drawer stays
    // live, and so does what the layer names as live beside it (its scrim).
    const scrim = w.node('div', w.app);
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, live: [scrim], onClose() {} });
    assert.equal(w.panel.inert, true);
    assert.equal(w.sidebar.inert, false);
    assert.equal(scrim.inert, false, 'the scrim stays tappable under the modal drawer');
    // A layer above a modal one stays live.
    w.layers.remove('drawer');
    w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} });
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: false, onClose() {} });
    assert.equal(w.sidebar.inert, false);
    assert.equal(w.content.inert, true);
    w.layers.destroy();
    assert.equal(w.content.inert, false, 'destroy releases what it inerted');
});

test('a page layer opened while the drawer is open lies under it: Escape closes the drawer, then the file', () => {
    // Files' file shown alone on a phone (files.js) is pushed when its read lands, which may be after the drawer opened.
    const w = world();
    const file = w.node('section', w.content);
    const closed = [];
    const drawer = { id: 'drawer', el: w.sidebar, modal: true, onClose: () => { closed.push('drawer'); w.layers.remove('drawer'); } };
    const page = { id: 'files-file', el: file, page: true, modal: false, focus: false, opener: null,
        onClose: () => { closed.push('file'); w.layers.remove('files-file'); } };
    w.layers.push(drawer);
    w.layers.push(page);
    assert.deepEqual(w.layers.ids(), ['files-file', 'drawer']);
    assert.equal(w.layers.top(), 'drawer');
    assert.equal(w.content.inert, true, 'the file under the modal drawer stays in the inert room');
    w.layers.push(page);  // a re-sync keeps its place
    assert.deepEqual(w.layers.ids(), ['files-file', 'drawer']);
    w.win.fire('keydown', { key: 'Escape', preventDefault() {} });
    assert.deepEqual(closed, ['drawer']);
    assert.deepEqual(w.layers.ids(), ['files-file']);
    assert.equal(w.content.inert, false);
    w.win.fire('keydown', { key: 'Escape', preventDefault() {} });
    assert.deepEqual(closed, ['drawer', 'file']);
    // Opened first, the file stays under a drawer opened over it; a layer without `page` still goes on top.
    w.layers.push(page);
    w.layers.push(drawer);
    w.layers.push({ id: 'menu', el: w.panel, modal: false, onClose() {} });
    assert.deepEqual(w.layers.ids(), ['files-file', 'drawer', 'menu']);
    w.layers.destroy();
});

test('page parts opened over a container lie in it, and it alone is asked for them; without one they lie in the page', () => {
    // A room opened by a jump and a box over it; then two levels, a jump with its landing level, a sheet, a file whose
    // slow read ends under the sheet, and a level that names the jump under the box.
    const facts = { 'jump-a': { returnTo: {} }, room: { page: false }, box: { page: false }, 'jump-b': { returnTo: {} },
        landing: { before: 'jump-b' }, sheet: { page: false }, stray: { before: 'jump-a' } };
    for (const [container, first, stack, last] of [
        [true, [undefined, undefined, []], ['jump-a', 'room', 'box', 'level-1', 'level-2', 'landing', 'jump-b', 'file', 'stray', 'sheet'],
            ['stray', 'jump-b', ['jump-b']]],
        [undefined, ['jump-a', 'jump-a', ['jump-a']], ['stray', 'jump-a', 'level-1', 'level-2', 'landing', 'jump-b', 'file', 'room', 'box', 'sheet'],
            ['file', 'jump-b', ['jump-a', 'jump-b']]],
    ]) {
        const { layers } = world(), closed = [];
        const asked = () => [layers.page()?.id, layers.returnPage()?.id, layers.returns().map((layer) => layer.id)];
        const open = (...ids) => ids.forEach((id) => layers.push({ id, page: true, modal: false, focus: false, ...facts[id],
            ...(id === 'box' && { container }), onClose: () => { closed.push(id); } }));
        open('jump-a', 'room', 'box');
        assert.deepEqual(asked(), first, 'the way back of the room under a container is not the container\'s');
        open('level-1', 'level-2', 'jump-b', 'landing', 'sheet', 'file', 'stray');
        assert.deepEqual([layers.ids(), asked()], [stack, last]);
        while (layers.has('box')) layers.back('escape');
        assert.deepEqual(closed, stack.slice(stack.indexOf('box')).reverse(), 'each press closes one, what a container holds before it');
        assert.equal(layers.returnPage().id, container ? 'jump-a' : 'jump-b', 'the container gone, the page is asked again');
        layers.destroy();
    }
});

test('a popup drawn over the stack is told from the layers\' own dialogs and from what is put away', () => {
    const { layers, node, app, doc } = world();
    const box = node('section', app), menu = node('div', box), left = node('div', app);
    layers.push({ id: 'box', el: box, focus: false });
    for (const [dialogs, answer, what] of [[[], false, 'nothing'], [[box], false, 'the layer itself'], [[box, menu], true, 'a menu inside it'], [[left], false, 'one under an inert part']]) {
        doc.dialogs = dialogs;
        assert.equal(layers.hasPopup(), answer, what);
    }
    menu.shown = false; doc.dialogs = [menu];
    assert.equal(layers.hasPopup(), false, 'a closed one that stays in the page');
    layers.destroy();
});

// Every write of `inert` restyles the node's whole subtree (the room: ≈130 ms on a long feed in WebKit, owner 20.10 3A).
function countInertWrites(n) {
    let value = n.inert;
    const writes = [];
    Object.defineProperty(n, 'inert', { configurable: true, get: () => value, set: (v) => { writes.push(v); value = v; } });
    return writes;
}

test('a sync that keeps the same modal picture writes no inert; only what changes flips, another owner\'s stays theirs', () => {
    const w = world();
    w.toast.inert = true;  // the page's own: never written by the stack
    const content = countInertWrites(w.content);
    const panel = countInertWrites(w.panel);
    const toast = countInertWrites(w.toast);
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });
    assert.deepEqual([content, panel], [[true], [true]]);
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });  // the owner re-syncs, twice
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });
    assert.deepEqual([content, panel], [[true], [true]], 'the same picture writes nothing');
    // The Project opens over Main while the drawer closes: the room stays inert throughout, the panel turns live.
    w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} });
    w.layers.remove('drawer');
    assert.deepEqual(content, [true], 'the room under both never flickered');
    assert.deepEqual(panel, [true, false]);
    assert.equal(w.sidebar.inert, true, 'the closed drawer is outside the Project now');
    w.layers.remove('project');
    assert.deepEqual(content, [true, false]);
    assert.deepEqual(toast, [], 'what the page inerted is never written');
    assert.equal(w.toast.inert, true);
    w.layers.destroy();
});

test('a sibling on the layer\'s own path that another owner made inert stays theirs through push, pop and destroy', () => {
    const w = world();
    const theirs = w.node('section', w.app);  // inside the shell, beside the room: the stack walks past it
    theirs.inert = true;
    const writes = countInertWrites(theirs);
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });
    assert.deepEqual([w.content.inert, w.panel.inert], [true, true], 'the ordinary siblings turn inert');
    w.layers.pop('escape');
    assert.deepEqual([w.content.inert, w.panel.inert], [false, false], 'and are released');
    assert.equal(theirs.inert, true, 'theirs stays inert');
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });
    w.layers.destroy();
    assert.deepEqual([w.content.inert, theirs.inert, writes], [false, true, []], 'never written: destroy releases only its own');
});

test('a batch settles once: one snapshot, one history entry, focus once; a replaced drawer leaves the room inert throughout', async () => {
    const w = world();
    const seen = [];
    w.layers.onChange((snapshot) => seen.push(snapshot.ids.join(',')));
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });
    await tick();
    const content = countInertWrites(w.content);
    w.layers.batch(() => {
        w.layers.remove('drawer');
        w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} });
    });
    assert.deepEqual(seen, ['drawer', 'project'], 'one snapshot for the replacement: Telegram\'s Back never blinks');
    assert.deepEqual(content, [], 'the room under the drawer and then the Project was never released');
    assert.equal(w.doc.activeElement, w.panel, 'focus once, into the layer the batch opened');
    await tick();
    assert.deepEqual(w.win.history.calls.map((c) => c[0]), ['push'], 'one history entry throughout');
    // A batch that throws still settles what it changed, and the error reaches its caller.
    assert.throws(() => w.layers.batch(() => { w.layers.remove('project'); throw new Error('owner failed'); }), /owner failed/);
    assert.equal(seen.at(-1), '');
    assert.deepEqual(content, [false]);
    w.layers.destroy();
});

test('with inertAfter the stack, history, Back and a live focus change at once; inert and the focus it frees, after the motion', async () => {
    const w = world();
    const opener = w.node('button', w.content);
    opener.focus();
    const seen = [];
    w.layers.onChange((snapshot) => seen.push(snapshot.size));
    let opened;
    w.layers.batch(() => w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} }),
        { inertAfter: new Promise((resolve) => { opened = resolve; }) });
    assert.deepEqual(seen, [1], 'Telegram\'s Back shows from the first frame');
    assert.equal(w.layers.has('drawer'), true, 'Escape and Back find the drawer at once');
    assert.equal(w.doc.activeElement, w.sidebar, 'the drawer is live: focus goes in at once');
    assert.equal(w.content.inert, false, 'the room is not written while the drawer moves');
    await tick();
    assert.deepEqual(w.win.history.calls.map((c) => c[0]), ['push']);
    opened();
    await tick();
    assert.equal(w.content.inert, true, 'the room is inert once the drawer has settled');
    // Closing: the opener sits in the room the pending difference releases, so focus returns after the motion.
    let closed;
    w.layers.batch(() => w.layers.remove('drawer'), { inertAfter: new Promise((resolve) => { closed = resolve; }) });
    assert.deepEqual(seen, [1, 0]);
    assert.equal(w.content.inert, true, 'still inert while the card glides home');
    w.sidebar.inert = true;  // the owner made the closed drawer inert at once; its focus is lost
    w.doc.activeElement = w.doc.body;
    closed();
    await tick();
    assert.equal(w.content.inert, false);
    assert.equal(w.doc.activeElement, opener, 'and focus is back on the opener');
    w.layers.destroy();
});

test('Tab while the inert difference waits applies it first, so focus never walks into the covered room', async () => {
    const w = world();
    let opened;
    w.layers.batch(() => w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} }),
        { inertAfter: new Promise((resolve) => { opened = resolve; }) });
    assert.equal(w.content.inert, false, 'the room is not written while the drawer moves');
    w.win.fire('keydown', { key: 'a' });
    assert.equal(w.content.inert, false, 'other keys leave it to the motion');
    w.win.fire('keydown', { key: 'Tab' });
    assert.equal(w.content.inert, true, 'Tab applies it before the focus moves');
    const content = countInertWrites(w.content);
    opened();
    await tick();
    assert.deepEqual(content, [], 'the motion\'s end finds it applied and writes nothing again');
    w.win.fire('keydown', { key: 'Tab' });
    assert.deepEqual(content, [], 'nothing is pending any more');
    w.layers.destroy();
    assert.equal(w.win.listeners.size, 0);
});

test('a commit that moves no focus keeps the focus a superseded commit still owes; one that moves its own replaces it', async () => {
    const w = world();
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });
    const row = w.node('button', w.sidebar);
    row.focus();  // the Project's row, tapped in the drawer
    let beat;
    w.layers.batch(() => {
        w.layers.remove('drawer');
        w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} });
    }, { inertAfter: new Promise((resolve) => { beat = resolve; }) });
    assert.equal(w.doc.activeElement, row, 'the panel lies in the room the drawer made inert: its focus waits');
    w.sidebar.inert = true;  // the owner made the closed drawer inert at once; the row's focus is lost
    w.doc.activeElement = w.doc.body;
    // The paint at the end of the beat commits the same stack again, for the close that follows.
    let close;
    w.layers.batch(() => w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} }),
        { inertAfter: new Promise((resolve) => { close = resolve; }) });
    beat();
    await tick();
    assert.equal(w.doc.activeElement, w.doc.body, 'the superseded commit places nothing');
    close();
    await tick();
    assert.equal(w.panel.inert, false);
    assert.equal(w.doc.activeElement, w.panel, 'the focus it owed lands once the motion has ended');
    w.layers.destroy();
    // The other direction: a later commit that moves focus itself wins over the owed one.
    const v = world();
    const menuButton = v.node('button', v.content);
    menuButton.focus();
    v.layers.push({ id: 'drawer', el: v.sidebar, modal: true, onClose() {} });
    v.node('button', v.sidebar).focus();
    v.layers.batch(() => {
        v.layers.remove('drawer');
        v.layers.push({ id: 'project', el: v.panel, modal: true, onClose() {} });
    }, { inertAfter: new Promise(() => {}) });
    v.doc.activeElement = v.doc.body;
    v.layers.batch(() => v.layers.remove('project'));  // closed before its motion ended
    assert.equal(v.doc.activeElement, menuButton, 'focus goes back to the ☰, the closed Project is never focused');
    v.layers.destroy();
});

test('a layer that replaces another in one commit returns focus where the replaced one would have', () => {
    const w = world();
    const menuButton = w.node('button', w.content);
    menuButton.focus();
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });
    const row = w.node('button', w.sidebar);
    row.focus();  // the Project's row, tapped in the drawer
    w.layers.batch(() => {
        w.layers.remove('drawer');
        w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} });
    });
    assert.equal(w.doc.activeElement, w.panel);
    w.sidebar.inert = true;  // the closed drawer, as the owner leaves it
    w.layers.remove('project');
    assert.equal(w.doc.activeElement, menuButton, 'back on the room\'s ☰, not lost in the closed drawer');
    // An ordinary push keeps the focused control as its opener.
    const other = w.node('button', w.content);
    other.focus();
    w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} });
    w.layers.remove('project');
    assert.equal(w.doc.activeElement, other);
    w.layers.destroy();
});

test('a drawer and its replaced room hand focus back through both retired openers', () => {
    const w = world();
    const mainMenu = w.node('button', w.content);
    mainMenu.focus();
    w.layers.push({ id: 'drawer', el: w.sidebar, onClose() {} });
    const row = w.node('button', w.sidebar);
    row.focus();
    w.layers.batch(() => {
        w.layers.remove('drawer');
        w.layers.push({ id: 'project', el: w.panel, onClose() {} });
    });
    const roomMenu = w.node('button', w.panel);
    roomMenu.focus();
    w.layers.push({ id: 'drawer', el: w.sidebar, onClose() {} });
    row.focus();
    w.layers.batch(() => {
        w.layers.remove('drawer');
        w.layers.remove('project');
        w.layers.push({ id: 'project', el: w.panel, onClose() {} });
    });
    assert.equal(w.doc.activeElement, w.panel, 'the replacement room receives the keys');
    roomMenu.isConnected = false;  // the replaced chat instance is destroyed
    w.layers.pop('escape');
    assert.equal(w.doc.activeElement, mainMenu, 'the surviving opener receives them on close');
    w.layers.destroy();
});

test('a replacement keeps a focus held outside what it retired, and an opener its owner names', () => {
    const w = world();
    const row = w.node('button', w.sidebar);
    row.focus();
    w.layers.push({ id: 'project', el: w.panel, modal: false, onClose() {} });
    const field = w.node('textarea', w.content);  // Main's composer beside the docked Project
    field.focus();
    const replace = (facts = {}) => w.layers.batch(() => {
        w.layers.remove('project');
        w.layers.push({ id: 'project', el: w.panel, modal: false, onClose() {}, ...facts });
    });
    replace();
    w.layers.pop('escape');
    assert.equal(w.doc.activeElement, field, 'the live focus it was given, not the retired room\'s row');
    w.layers.push({ id: 'project', el: w.panel, modal: false, onClose() {} });
    const named = w.node('button', w.content);
    replace({ opener: named });
    w.layers.pop('escape');
    assert.equal(w.doc.activeElement, named, 'an opener the owner names wins over the chain');
    w.layers.destroy();
});

test('a later commit supersedes a pending inert difference; one without inertAfter applies now; destroy drops it', async () => {
    const w = world();
    let first;
    w.layers.batch(() => w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} }),
        { inertAfter: new Promise((resolve) => { first = resolve; }) });
    let second;
    w.layers.batch(() => w.layers.remove('drawer'), { inertAfter: new Promise((resolve) => { second = resolve; }) });
    first();
    await tick();
    assert.equal(w.content.inert, false, 'the open that was overtaken writes nothing');
    second();
    await tick();
    assert.equal(w.content.inert, false);
    // A pending difference, then a commit with nothing to wait for: applied now, the pending one retired.
    let late;
    w.layers.batch(() => w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} }),
        { inertAfter: new Promise((resolve) => { late = resolve; }) });
    w.layers.push({ id: 'drawer', el: w.sidebar, modal: true, onClose() {} });
    assert.equal(w.content.inert, true, 'applied at once');
    w.layers.batch(() => w.layers.remove('drawer'), { inertAfter: new Promise(() => {}) });
    w.layers.destroy();
    late();
    await tick();
    assert.equal(w.content.inert, false, 'destroy released it and the late promise applies nothing');
    // A rejected promise counts as the motion's end.
    const v = world();
    v.layers.batch(() => v.layers.push({ id: 'drawer', el: v.sidebar, modal: true, onClose() {} }),
        { inertAfter: Promise.reject(new Error('motion gone')) });
    await tick();
    assert.equal(v.content.inert, true);
    v.layers.destroy();
});

test('a sync nested in a jump\'s batch keeps its motion: the covered room turns inert when the motion ends', async () => {
    const w = world();
    let arrived;
    // page_navigation.js pushes the return and commits the destination in one batch; the shell's sync inside it
    // (app.js syncNavigationState) names the motion that covers the room.
    w.layers.batch(() => {
        w.layers.push({ id: 'page-return-1', page: true, modal: false, focus: false, opener: null, returnTo: {}, onClose() {} });
        w.layers.batch(() => w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} }),
            { inertAfter: new Promise((resolve) => { arrived = resolve; }) });
    });
    assert.deepEqual(w.layers.ids(), ['page-return-1', 'project']);
    assert.equal(w.content.inert, false, 'the room is not written while the panel comes in');
    arrived();
    await tick();
    assert.equal(w.content.inert, true, 'inert once the panel has arrived');
    // A nested sync that names no motion (null) applies at once, as its own commit would.
    w.layers.batch(() => w.layers.batch(() => w.layers.remove('project'), { inertAfter: null }));
    assert.equal(w.content.inert, false);
    // Even inside a jump that named a motion still under way: the nested sync's explicit null is the commit's.
    w.layers.batch(() => w.layers.batch(() => w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} }),
        { inertAfter: null }), { inertAfter: new Promise(() => {}) });
    assert.equal(w.content.inert, true, 'inert at once, though the outer motion never ends');
    w.layers.destroy();
});

test('what is opened over the shell beside it (a dialog, a menu, a toast) stays live under a modal layer', () => {
    const w = world();
    const reconnect = w.node('div', w.doc.body);  // mounted before the layer opens
    w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} });
    assert.equal(w.content.inert, true, 'the rest of the shell is inert');
    assert.equal(reconnect.inert, false);
    const dialog = w.node('div', w.doc.body);  // mounted while it is open, then the owner re-syncs its layer
    w.layers.push({ id: 'project', el: w.panel, modal: true, onClose() {} });
    assert.equal(dialog.inert, false);
    assert.equal(w.content.inert, true);
    w.layers.destroy();
});

test('Back gives a dialog over the layers its Escape and keeps the layer; with no dialog it pops', async () => {
    const w = world();
    const closed = [];
    w.layers.push({ id: 'drawer', el: w.sidebar, onClose: () => { closed.push('drawer'); w.layers.remove('drawer'); } });
    await tick();
    const dialog = w.node('div', w.doc.body);
    const field = w.node('input', dialog);
    const keys = [];
    dialog.onkey = (event) => { keys.push(event.key); event.preventDefault(); w.doc.dialogs = []; };
    w.doc.dialogs = [dialog];
    field.focus();
    w.win.fire('popstate');
    assert.deepEqual(keys, ['Escape'], 'the dialog, from its focused field, took the press');
    assert.deepEqual(closed, [], 'the drawer under it stays');
    await tick();
    assert.deepEqual(w.win.history.calls.at(-1), ['push', { ouroLayers: 1 }, ''], 'the entry is re-armed');
    // A hidden dialog is not on top; a bare native dialog that nothing answers is closed as its Escape would.
    const hidden = w.node('div', w.doc.body);
    hidden.shown = false;
    const native = w.node('dialog', w.doc.body);
    native.close = () => { native.closed = true; w.doc.dialogs = []; };
    w.doc.dialogs = [native, hidden];
    w.layers.back('host-back');
    assert.equal(native.closed, true);
    assert.deepEqual(closed, []);
    w.layers.back('host-back');
    assert.deepEqual(closed, ['drawer']);
    w.layers.destroy();
});

// What the page shows, in document order: a popup that answers its Escape, and a window as its module keeps it: mounted
// last at each opening, its layer bound there and dropped in its one close, which a save in flight refuses.
function shown(w, name, log, tag, parent = w.doc.body) {
    const el = w.node(tag, parent);
    el.name = name;
    w.doc.dialogs = [...w.doc.dialogs, el];
    return { el, gone() { w.doc.dialogs = w.doc.dialogs.filter((other) => other !== el); log.push(name); } };
}
function popup(w, name, log, parent) {
    const { el, gone } = shown(w, name, log, 'div', parent);
    el.onkey = (event) => { if (event.key === 'Escape') { event.preventDefault(); gone(); } };
}
function openWindow(w, name, log, { tag = 'dialog', parent, stays = () => false, onClose = () => {} } = {}) {
    const { el, gone } = shown(w, name, log, tag, parent);
    const release = bindDialogLayer(el, () => { if (stays()) return; release(); gone(); onClose(); }, w.layers);
    return { el, release };
}

test('a window over the page is one layer from its opening to its close, for Back alone; opened again it is a new one', async () => {
    const w = world(), log = [], sizes = [];
    const field = w.node('textarea', w.content);
    field.focus();
    w.layers.onChange((snapshot) => sizes.push(snapshot.size));
    const first = openWindow(w, 'document', log);
    assert.deepEqual([w.layers.size(), w.layers.get(w.layers.top()).el === first.el], [1, true]);
    assert.deepEqual([w.doc.activeElement === field, w.app.inert, w.content.inert], [true, false, false],
        'the window moves the focus and holds the page itself');
    await tick();
    w.win.fire('popstate');
    assert.deepEqual([log, w.layers.size()], [['document'], 0], 'the system Back closes it');
    openWindow(w, 'document', log);
    first.release();  // the first opening's own, spent
    assert.equal(w.layers.size(), 1, 'a late release of the first opening leaves the second its layer');
    await tick();
    w.layers.back('host-back');
    await tick();
    assert.deepEqual([log, sizes], [['document', 'document'], [1, 0, 1, 0]]);
    assert.deepEqual(w.win.history.calls.map(([kind]) => kind), ['push', 'push', 'back'], 'and it leaves no history entry behind');
    w.layers.destroy();
});

test('a window opened from any door joins the shell\'s stack; a page without one opens and closes it all the same', () => {
    const layers = createLayerStack({ win: null, doc: null, shell: true });
    let closed = 0;
    const release = bindDialogLayer({}, () => { closed++; release(); });
    assert.equal(layers.size(), 1);
    layers.back('host-back');
    assert.deepEqual([closed, layers.size()], [1, 0]);
    layers.destroy();
    assert.equal(shellLayers(), null);
    assert.doesNotThrow(bindDialogLayer({}, () => {}));
});

test('a window that stays (a save in flight) keeps its layer and every way Back; the press after it closes the window', async () => {
    const w = world(), log = [];
    let saving = true;
    openWindow(w, 'form', log, { stays: () => saving });
    await tick();
    w.win.fire('popstate');
    await tick();
    assert.deepEqual([log, w.layers.size(), w.layers.historyArmed()], [[], 1, true], 'the system Back is armed again');
    w.layers.back('host-back');
    assert.deepEqual([log, w.layers.size()], [[], 1]);
    saving = false;
    w.layers.back('host-back');
    assert.deepEqual([log, w.layers.size()], [['form'], 0]);
    w.layers.destroy();
});

test('one Back takes what the page shows last: a menu, the window it is in, what lies under that window, one press each', () => {
    const w = world(), log = [];
    w.layers.push({ id: 'project', el: w.panel, onClose: () => { log.push('project'); } });
    popup(w, 'menu under the sheet', log);
    const sheet = openWindow(w, 'sheet', log);
    const question = openWindow(w, 'question', log, { tag: 'div', parent: sheet.el });  // confirm_dialog.js mountQuestion
    popup(w, 'menu in the question', log, question.el);
    w.layers.push({ id: 'drawer', el: w.sidebar, onClose: () => { log.push('drawer'); } });  // a room arrives under the open windows
    const order = ['menu in the question', 'question', 'sheet', 'menu under the sheet', 'drawer', 'project'];
    const layers = () => w.layers.ids().map((id) => w.layers.get(id).el.name || id);
    const left = () => [...new Set([...layers(), ...w.doc.dialogs.map((el) => el.name)])].sort();
    for (const [press, taken] of order.entries()) {
        w.layers.back('host-back');
        assert.deepEqual([log.at(-1), left()], [taken, order.slice(press + 1).sort()], `press ${press + 1} takes one thing`);
    }
    w.layers.destroy();
});

test('what comes to the page while a native window is open lies under it: Back takes the window first', () => {
    const w = world(), log = [];
    openWindow(w, 'document', log);
    popup(w, 'menu', log);  // the read it waited for ended after the document opened (dictation_chooser.js)
    w.layers.back('host-back');
    assert.deepEqual([log, w.layers.size()], [['document'], 0]);
    w.layers.back('host-back');
    assert.deepEqual(log, ['document', 'menu']);
    w.layers.destroy();
});

test('a leave guard that asks: the next Back answers its question, and the place stays with its own Back', async () => {
    const w = world(), log = [];
    let asked = 0;
    w.layers.push({ id: 'page-return-1', page: true, modal: false, focus: false, onClose: () => new Promise((resolve) => {
        asked++;
        openWindow(w, 'question', log, { onClose: () => resolve(false) });
    }) });
    await tick();
    w.win.fire('popstate');
    await tick();
    assert.deepEqual([w.layers.size(), w.layers.historyArmed()], [2, true], 'the question is a layer over the place it guards');
    w.win.fire('popstate');
    await tick();
    assert.deepEqual([log, asked, w.layers.ids(), w.layers.historyArmed()], [['question'], 1, ['page-return-1'], true]);
    w.layers.destroy();
});

test('focus goes into the layer on open and back to the opener on close', () => {
    const w = world();
    const opener = w.node('button', w.content);
    opener.focus();
    w.layers.push({ id: 'drawer', el: w.sidebar, onClose() {} });
    assert.equal(w.sidebar.tabIndex, -1, 'a plain container becomes focusable');
    assert.equal(w.doc.activeElement, w.sidebar);
    assert.ok('data-layer-landing' in w.sidebar.attrs, 'a landing point, never a control: it draws no ring (U122)');
    w.layers.remove('drawer');
    assert.equal(w.doc.activeElement, opener);
    // A custom focus target, and an opener the page itself made inert meanwhile is not focused.
    const field = w.node('input', w.panel);
    w.layers.push({ id: 'project', el: w.panel, modal: false, focus: () => field.focus(), onClose() {} });
    assert.equal(w.doc.activeElement, field);
    assert.equal('data-layer-landing' in w.panel.attrs, false, 'a layer that names its own focus target is not marked');
    w.content.inert = true;
    w.layers.remove('project');
    assert.equal(w.doc.activeElement, field, 'no focus into an inert opener');
    w.layers.destroy();
});

test('closing a layer leaves a focus the person moved beside it, and places a lost one', () => {
    const w = world();
    const row = w.node('button', w.sidebar);
    row.focus();
    w.layers.push({ id: 'project', el: w.panel, modal: false, onClose() {} });
    assert.equal(w.doc.activeElement, w.panel);
    const field = w.node('textarea', w.content);  // Main's composer beside the docked Project
    field.focus();
    w.layers.pop('escape');
    assert.equal(w.doc.activeElement, field, 'the Project closed; the field keeps the focus it was given');
    w.layers.push({ id: 'project', el: w.panel, modal: false, onClose() {} });
    w.doc.activeElement = w.doc.body;  // its room was put away under the focus
    w.layers.remove('project');
    assert.equal(w.doc.activeElement, field, 'a lost focus goes back to the opener');
    w.layers.destroy();
});

test('onChange reports the stack after every change and returns a disposer', () => {
    const w = world();
    const seen = [];
    const off = w.layers.onChange((snapshot) => seen.push([snapshot.size, snapshot.top]));
    w.layers.push({ id: 'a', el: w.sidebar, onClose() {} });
    w.layers.push({ id: 'b', el: w.panel, onClose() {} });
    w.layers.pop();
    w.layers.remove('a');
    assert.deepEqual(seen, [[1, 'a'], [2, 'b'], [1, 'a'], [0, null]]);
    off();
    w.layers.push({ id: 'a', el: w.sidebar, onClose() {} });
    assert.equal(seen.length, 4);
    w.layers.destroy();
    assert.equal(w.win.listeners.size, 0, 'destroy releases the window listeners');
});
