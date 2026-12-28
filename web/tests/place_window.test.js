// The window over everything (place_window.js): the one box the six places open in, its layer, its ways out and what takes
// the focus back. Over dom_double.js and the real layer stack; what a person sees is tests/test_place_window_browser.py's.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createLayerStack } from '../modules/layers.js';
import { createPlaceWindow, placeMount } from '../modules/place_window.js';
import { domDouble } from './dom_double.js';

const settle = async () => { for (let i = 0; i < 12; i += 1) await Promise.resolve(); };

/** The shell around the window: the list with its icons, Main with an unsent message, a Project's panel. `frames()` runs the
 * frames that end the window's way in or out; `leave` answers as app.js `leavePlace` does. With `motion` the engine animates:
 * `s.tracks` are the animations made so far, `s.ended()` lets the running ones reach their end. */
function shell(t, { layout = 'docked', pointer = 'fine', draft = '', motion = false, reduce = false } = {}) {
    const env = domDouble({ parseHtml: true }), { doc, el } = env, win = doc.defaultView, queue = [], prior = [globalThis.document, globalThis.window];
    globalThis.document = doc; globalThis.window = win;
    t.after(() => { [globalThis.document, globalThis.window] = prior; });
    const css = { '--window-chrome-top': '58px', 'scroll-padding-top': '44px',
        ...(motion ? { '--motion-open': '340ms', '--motion-close': '280ms', '--motion-fade': '180ms', '--ease-sheet': 'sheet' } : {}) };
    win.matchMedia = () => ({ matches: reduce });
    Object.assign(win, { document: doc, requestAnimationFrame: (fn) => queue.push(fn), cancelAnimationFrame() {},
        getComputedStyle: () => ({ transitionProperty: 'all', transitionDuration: '0s', transitionDelay: '0s', getPropertyValue: (name) => css[name] || '' }) });
    doc.documentElement = el('html', { dataset: { layout, pointer } });
    const icons = Object.fromEntries(['circles', 'files', 'widgets', 'dashboard', 'settings'].map((id) => [id, el('button', { className: 'nav-row', dataset: { navPage: id } })]));
    const input = Object.assign(el('textarea'), { value: draft, scrollTop: 0 }), page = el('section', { className: 'page', attrs: { id: 'page-chat' } }, el('div', { className: 'chat-field' }, input));
    const list = el('nav', {}, el('div', { className: 'nav-rail' }, ...Object.values(icons))), content = el('main', { attrs: { id: 'content' } }, page), panel = el('aside');
    const app = el('div', { attrs: { id: 'app' } }, list, content, panel);
    doc.body.append(app);
    const reflect = (node) => Object.defineProperty(node, 'inert', { get: () => node.attrs.has('inert'), set: (on) => (on ? node.attrs.set('inert', '') : node.attrs.delete('inert')) });
    [list, content, panel].forEach(reflect);
    const layers = createLayerStack({ win, doc, history: null }), asked = [], cleared = [];
    let allow = true;
    const create = doc.createElement, tracks = [];
    const animate = (node) => { node.animate = (frames, timing) => {
        const track = { node, frames, ...timing, rate: 1, cancelled: false, cancel() { this.cancelled = true; }, updatePlaybackRate(rate) { this.rate = rate; } };
        track.finished = new Promise((end) => { track.end = end; });
        tracks.push(track);
        return track;
    }; };
    doc.createElement = (tag) => { const node = create(tag); if (tag === 'section') reflect(node); if (motion) animate(node); return node; };
    const w = createPlaceWindow({ app, layers, room: () => ({ page }), clearReturns: () => cleared.push(layers.ids()),
        leave: async () => { asked.push(layers.ids()); if (!allow) return false; layers.batch(() => w.show('chat'), { inertAfter: Promise.all([w.gone()]).then(() => w.gone()) }); return true; } });
    doc.createElement = create;
    const places = Object.fromEntries(['settings', 'files', 'skills'].map((id) => {
        const place = el('section', { className: 'page', attrs: { id: `page-${id}` } }, el('input', { attrs: { type: 'text' } }));
        placeMount(doc).append(place);
        return [id, place];
    }));
    const frames = async () => { for (let i = 0; i < 4; i += 1) { queue.splice(0).forEach((fn) => fn()); await settle(); } };
    const open = (id) => { layers.batch(() => { w.show(id); layers.batch(() => {}, { inertAfter: w.arrived() }); }); w.takeFocus(); };
    const ended = async () => { tracks.forEach((track) => track.end()); await frames(); };
    // A pointer's press as an engine sends it: Chromium moves the focus to the pressed control, WebKit to nothing.
    const press = (node, { engine = 'chromium', detail = 1, clientY = 400 } = {}) => {
        win.emit('pointerdown', { target: node }); node.emit('pointerdown', {});
        if (engine === 'chromium' && ['BUTTON', 'TEXTAREA', 'INPUT'].includes(node.tagName)) doc.activeElement = node;
        else doc.activeElement = doc.body;
        node.emit('click', { detail, clientY });
    };
    return { ...env, win, app, list, content, panel, page, input, icons, places, layers, w, asked, cleared, tracks, frames, ended, open, press, refuse: () => { allow = false; },
        /** The rooms are released, as app.js says it once the window has gone. */
        released: async (selected) => { await frames(); w.giveBack(selected); await settle(); } };
}

test('closed, the window is no dialog for anybody; a document without one keeps its places in the room\'s column', (t) => {
    const s = shell(t), { box } = s.w;
    assert.deepEqual(s.app.children, [s.list, s.content, s.panel, s.w.scrim, s.app.children[4], box], 'made once, beside what it covers');
    assert.deepEqual([box.getAttribute('role'), box.inert, box.getAttribute('aria-hidden'), box.classList.contains('open')], ['dialog', true, 'true', false]);
    assert.equal(box.getAttribute('aria-modal'), null, 'the page\'s notices and a place\'s own keys go on');
    assert.equal(s.places.settings.parentElement, box);
    assert.equal(s.layers.hasPopup(), false, 'the stack takes no closed box for an open popup');
    assert.equal(s.w.isOpen() || s.w.covers(), false);
    const bare = domDouble();
    bare.doc.body.append(bare.el('main', { attrs: { id: 'content' } }));
    assert.equal(placeMount(bare.doc).id, 'content');
});

test('a place opens in the one window, another takes its room in it, and closed it covers until it has gone', async (t) => {
    const s = shell(t), { w, layers } = s, { box, scrim } = w;
    const under = () => [s.list, s.content, s.panel].map((node) => [node.inert, node.hasAttribute('data-still')]);
    s.open('settings');
    assert.deepEqual([layers.ids(), box.getAttribute('aria-label'), box.getAttribute('aria-hidden'), box.inert], [['place'], 'Settings', null, false]);
    assert.equal(s.doc.documentElement.dataset.placeOpen, 'settings');
    assert.deepEqual(under(), [[false, false], [false, false], [false, false]], 'the press\'s own frame styles no room anew');
    await s.frames();
    assert.equal(w.arrived(), null);
    assert.deepEqual(under(), [[true, true], [true, true], [true, true]], 'nothing outside it can be used, and what moved there rests');
    assert.equal(scrim.hasAttribute('inert'), false, 'the veil takes the press outside');
    assert.equal(s.doc.activeElement, box, 'the window has the focus');
    layers.push({ id: 'level', page: true, focus: false });
    s.open('files');
    assert.deepEqual([layers.ids(), box.getAttribute('aria-label'), s.cleared], [['place', 'level'], 'Files', []], 'the same window, and nothing of it is spent');
    layers.remove('level');

    layers.batch(() => w.show('chat'), { inertAfter: w.gone() });
    const gone = w.gone();
    assert.deepEqual([layers.ids(), s.cleared], [[], [['place']]], 'its returns went while its layer still said where they begin');
    assert.deepEqual([box.getAttribute('aria-hidden'), w.isOpen(), w.covers(), Boolean(gone)], ['true', false, true, true]);
    assert.deepEqual([box, scrim, s.places.files, s.places.settings].map((node) => node.hasAttribute('data-leaving')), [true, true, true, false], 'the page last shown is drawn until then');
    assert.equal(s.content.hasAttribute('data-still'), true);
    await s.frames();
    await gone;
    assert.deepEqual([w.gone(), w.covers(), box.inert], [null, false, true]);
    assert.deepEqual([box, scrim, s.places.files, s.content].map((node) => node.hasAttribute('data-leaving') || node.hasAttribute('data-still')), [false, false, false, false]);
});

test('a place opened again on the way out voids it: the room is not told it is uncovered', async (t) => {
    const s = shell(t);
    let told = 'nothing yet';
    s.open('settings'); await s.frames();
    await s.w.close();
    void s.w.uncovered().then((uncovered) => { told = uncovered; });
    s.open('files');
    await settle();
    assert.equal(told, false);
    await s.frames();
    assert.deepEqual([s.w.isOpen(), s.w.gone(), s.w.box.hasAttribute('data-leaving'), s.places.settings.hasAttribute('data-leaving')], [true, null, false, false]);
    assert.equal(s.content.hasAttribute('data-still'), true, 'the end of the voided way out moves nothing under the open window');
    assert.equal(s.w.uncovered(), null, 'nothing covered waits while a place is open');
});

test('×, Escape and a press outside each ask once and close; a refusal keeps the window and its layer', async (t) => {
    const s = shell(t), { w } = s, cross = w.box.querySelector('.place-close');
    for (const [how, out] of Object.entries({
        cross: () => cross.emit('click', {}), veil: () => s.press(w.scrim),
        escape: () => s.win.emit('keydown', { key: 'Escape' }), back: () => s.layers.back('host-back'),
    })) {
        s.asked.length = 0;
        s.open('settings');
        out(); await settle();
        assert.deepEqual([s.asked.length, w.isOpen(), s.layers.ids()], [1, false, []], how);
        await s.released();
    }
    s.refuse();
    s.open('settings');
    s.layers.back('escape'); await settle();
    assert.deepEqual([w.isOpen(), s.layers.ids(), await w.close()], [true, ['place'], false]);
});

test('the veil keeps the second click of a double one, the press that closed a menu and the Mac window\'s title band', async (t) => {
    const s = shell(t), { w } = s;
    s.open('settings');
    const kept = async (what, fn) => { fn(); await settle(); assert.equal(w.isOpen(), true, what); };
    await kept('the first click of a double one opened the window under it', () => s.press(w.scrim, { detail: 2 }));
    await kept('the lights\' row drags the app', () => s.press(w.scrim, { clientY: 43 }));
    const menu = s.el('div', { attrs: { role: 'menu' } });
    s.doc.body.append(menu);
    w.scrim.addEventListener('pointerdown', () => menu.remove(), { once: true });  // a menu closes as it hears a press outside it
    await kept('that press was the menu\'s', () => s.press(w.scrim));
    s.press(w.scrim, { clientY: 44 }); await settle();
    assert.equal(w.isOpen(), false, 'the next one closes, right under the row');
});

test('the press on × that closed a menu closed the menu alone; a key on × and the next press close the window', async (t) => {
    for (const next of ['the next press', 'a key']) {
        const s = shell(t), { w } = s, cross = w.box.querySelector('.place-close'), glyph = s.el('span'), menu = s.el('div', { attrs: { role: 'menu' } });
        cross.append(glyph);
        s.open('files');
        s.doc.body.append(menu);
        s.win.emit('pointerdown', { target: glyph });
        menu.remove();  // a menu closes as it hears a press outside it
        cross.emit('click', { detail: 1 }); await settle();
        assert.equal(w.isOpen(), true, 'the press was the menu\'s');
        if (next === 'a key') { s.win.emit('keydown', { key: 'Enter', target: cross }); cross.emit('click', { detail: 0 }); } else s.press(cross);
        await settle();
        assert.equal(w.isOpen(), false, next);
    }
});

test('the focus goes back to the very element that had it before the press that opened the window', async (t) => {
    for (const engine of ['chromium', 'webkit']) {
        const s = shell(t);
        s.input.scrollTop = 80;
        s.input.focus = function focus() { this.scrollTop = 0; s.doc.activeElement = this; };  // an engine may show the caret
        s.doc.activeElement = s.input;
        s.press(s.icons.settings, { engine });
        s.open('settings');
        await s.w.close(); await s.released();
        assert.deepEqual([s.doc.activeElement === s.input, s.input.scrollTop], [true, 80], `${engine}: the message keeps the caret and its place`);
        s.doc.activeElement = s.icons.files;
        s.win.emit('keydown', { key: 'Enter' });
        s.open('files');
        await s.w.close(); await s.released();
        assert.equal(s.doc.activeElement, s.icons.files, `${engine}: a key's press leaves it on the icon`);
        s.press(s.input, { engine: 'chromium' });  // a field pressed has the focus in its own right
        s.open('files');
        await s.w.close(); await s.released();
        assert.equal(s.doc.activeElement, s.input);
    }
});

test('that element gone, the unsent message takes it, never under a finger; else the icon; marked words take neither', async (t) => {
    for (const [what, options, { gone = true, selected = false, place = 'settings' }, expected] of [
        ['a draft', { draft: 'half a sentence' }, {}, 'input'],
        ['an empty message', { draft: '  ' }, {}, 'settings'],
        ['a draft under a finger', { draft: 'half a sentence', pointer: 'coarse' }, {}, 'settings'],
        ['Extensions, whose icon is Settings\'', {}, { place: 'skills' }, 'settings'],
        ['nothing had it', { draft: 'half a sentence' }, { gone: false }, 'input'],
        ['words marked in the room', { draft: 'half a sentence' }, { selected: true }, 'body'],
    ]) {
        const s = shell(t, options), search = s.el('input', { attrs: { type: 'search' } });
        s.content.append(search);
        if (gone) s.doc.activeElement = search;
        s.press(s.icons.settings);
        s.open(place);
        search.remove();
        await s.w.close(); s.doc.activeElement = s.doc.body;  // an engine takes it out of what is inert
        await s.released(selected);
        assert.equal(s.doc.activeElement, { input: s.input, settings: s.icons.settings, body: s.doc.body }[expected], what);
    }
});

test('an element that takes no focus does not end the search for one', async (t) => {
    const s = shell(t, { draft: 'half a sentence' }), answer = s.el('input', { attrs: { type: 'text' } });
    s.content.append(answer);
    s.doc.activeElement = answer;
    s.press(s.icons.settings);
    s.open('settings');
    answer.focus = () => {};  // a question's field, disabled since the connection went
    await s.w.close(); s.doc.activeElement = s.doc.body;
    await s.released();
    assert.equal(s.doc.activeElement, s.input);
});

test('a way into a conversation gives nothing back, a focus placed meanwhile stays, and a named one comes first', async (t) => {
    const s = shell(t, { draft: 'half a sentence' });
    s.doc.activeElement = s.input;
    s.open('settings');
    s.layers.batch(() => s.w.show('chat'));  // app.js commits the room for a jump itself
    s.doc.activeElement = s.doc.body;
    const waits = s.w.uncovered();
    await s.released();
    assert.deepEqual([await waits, s.doc.activeElement], [true, s.doc.body], 'the landing owns the focus; it hears that the room is free');
    s.doc.activeElement = s.input;
    s.open('settings');
    await s.w.close();
    s.doc.activeElement = s.icons.circles;
    await s.released();
    assert.equal(s.doc.activeElement, s.icons.circles);
    s.open('files');
    await s.w.close(s.input);
    await s.released();
    assert.equal(s.doc.activeElement, s.input);
});

test('pressed in the phone\'s drawer, the focus goes to what the drawer owed it', async (t) => {
    const s = shell(t, { layout: 'stack', pointer: 'coarse' }), menu = s.el('button');
    s.page.append(menu);
    s.layers.push({ id: 'drawer', el: s.list, opener: menu, focus: false });
    s.doc.activeElement = s.list;
    s.press(s.icons.settings);
    s.layers.batch(() => { s.w.show('settings'); s.layers.remove('drawer'); });
    s.w.takeFocus();
    s.list.inert = true;  // the closed drawer lies under the room
    await s.w.close(); await s.released();
    assert.equal(s.doc.activeElement, menu);
});

test('a window that opened as a sheet stays one for the rooms under it, whatever the layout does meanwhile', async (t) => {
    const s = shell(t), root = s.doc.documentElement;
    const tell = (layout, telegram) => {
        root.dataset.layout = layout;
        if (telegram) root.dataset.telegramFullscreen = telegram; else delete root.dataset.telegramFullscreen;
    };
    for (const [layout, telegram, sheet] of [['docked', undefined, false], ['stack', undefined, true], ['docked', 'expanded', true]]) {
        tell(layout, telegram);
        s.open('settings');
        assert.equal(s.w.asSheet(), sheet, `${layout}, Telegram ${telegram}`);
        tell(sheet ? 'docked' : 'stack');
        s.open('files');
        assert.equal(s.w.asSheet(), sheet, 'turned or resized under it');
        await s.w.close(); await s.released();
    }
});

test('words put into the draft from an open place close the window and take the caret; refused or with none open, they do not', async (t) => {
    const s = shell(t), said = [];
    let taken = true;
    const draft = s.w.closingDraft({ text: () => 'kept', insert: (text) => { if (taken) said.push(text); return taken; } });
    assert.deepEqual([draft.text(), draft.insert('at rest'), s.asked.length], ['kept', true, 0]);
    s.open('settings');
    taken = false;
    assert.deepEqual([draft.insert('no field'), s.w.isOpen()], [false, true]);
    taken = true;
    assert.equal(draft.insert('from a place'), true, 'the answer waits for nothing');
    await settle(); await s.released();
    assert.deepEqual([said, s.w.isOpen(), s.doc.activeElement], [['at rest', 'from a place'], false, s.input]);
});

/** What moves now, one word a part: the paper by its transform, the box and the veil by theirs. */
const moves = (s) => s.tracks.filter((track) => !track.cancelled).map(({ node, frames, duration, direction, easing, rate }) => ({
    part: node === s.w.box ? 'box' : node === s.w.scrim ? 'veil' : 'paper', by: Object.keys(frames[0]).filter((key) => key !== 'offset').join(), duration, direction, easing, rate }));

test('the window grows out of the pressed icon, its page after its paper, and folds back into the icon of the place it shows', async (t) => {
    const s = shell(t, { motion: true }), { w } = s, paper = s.app.children[4];
    s.icons.settings.rect = { left: 8, top: 700, width: 36, height: 36, right: 44, bottom: 736 };
    s.icons.files.rect = { left: 8, top: 108, width: 36, height: 36, right: 44, bottom: 144 };
    w.box.rect = { left: 168, top: 48, width: 720, height: 360, right: 888, bottom: 408 };
    const measured = [], measure = w.box.getBoundingClientRect;
    w.box.getBoundingClientRect = function box() { measured.push(this.className); return measure.call(this); };
    s.press(s.icons.settings);
    s.open('settings');
    const at = { direction: 'normal', duration: 340, rate: 1 };
    assert.deepEqual(moves(s), [{ part: 'veil', by: 'opacity', easing: 'linear', ...at }, { part: 'paper', by: 'transform', easing: 'sheet', ...at }, { part: 'box', by: 'opacity', easing: 'linear', ...at }]);
    assert.deepEqual(s.tracks[1].frames, [{ transform: 'translate(-160px, 652px) scale(0.05, 0.1)' }, { transform: 'none' }]);
    assert.deepEqual(s.tracks[2].frames.map(({ opacity, offset }) => [opacity, offset]), [[0, undefined], [0, 0.26], [1, undefined]], 'laid out at full size, the page only fades');
    assert.equal(w.box.style.boxShadow, 'none', 'one shadow, the paper\'s');
    assert.deepEqual([measured, w.box.style.contentVisibility], [['place-window'], 'hidden'], 'measured before anything of it changed, its page laid out later');
    assert.equal(s.content.inert || s.content.hasAttribute('data-still'), false, 'the room waits for the end');
    await s.frames();
    assert.deepEqual([s.content.inert, w.box.style.contentVisibility], [false, ''], 'frames alone end nothing, and the second lays the page out');
    await s.ended();
    assert.deepEqual([moves(s), paper.classList.contains('open'), w.box.style.boxShadow, w.arrived()], [[], false, '', null], 'nothing of the motion is left');
    assert.equal(s.content.inert && s.content.hasAttribute('data-still'), true);

    s.open('files');
    assert.deepEqual(moves(s), [], 'another place takes the window it stands in');
    await w.close();
    assert.deepEqual(moves(s).map(({ part, duration, direction }) => [part, duration, direction]), [['veil', 280, 'reverse'], ['paper', 280, 'reverse'], ['box', 280, 'reverse']]);
    assert.deepEqual(s.tracks.at(-2).frames[0], { transform: 'translate(-160px, 60px) scale(0.05, 0.1)' }, 'into the icon of Files');
    assert.deepEqual([measured.at(-1), w.box.dataset.place], ['place-window open', 'files'], 'the same on the way out; the box still says whose it is');
    assert.equal(Boolean(w.gone()) && s.content.inert && !w.box.inert, true);
    await s.ended();
    assert.deepEqual([w.gone(), moves(s), w.box.inert], [null, [], true]);
});

test('opened by a key, a door or a start it fades in where it stands, and under reduced motion always', async (t) => {
    const fade = [['veil', 'opacity', 180], ['box', 'opacity', 180]], said = (s) => moves(s).map(({ part, by, duration }) => [part, by, duration]);
    const s = shell(t, { motion: true });
    s.open('settings');
    assert.deepEqual(said(s), fade, 'a start');
    await s.ended(); await s.w.close(); await s.ended();
    s.press(s.icons.settings);
    s.win.emit('keydown', { key: ',' });
    s.open('settings');
    assert.deepEqual(said(s), fade, 'a key after a press that opened nothing');
    await s.ended(); await s.w.close(); await s.ended();
    s.press(s.icons.settings);
    s.open('settings');
    await s.ended(); await s.w.close(); await s.ended();
    s.open('files');
    assert.deepEqual(said(s), fade, 'code, long after an icon opened another');
    await s.ended(); await s.w.close(); await s.ended();
    s.press(s.input);
    s.open('dashboard');
    assert.deepEqual(said(s), fade, 'a door in the chat');
    const r = shell(t, { motion: true, reduce: true });
    r.press(r.icons.settings);
    r.open('settings');
    assert.deepEqual(said(r), fade, 'reduced motion');
    await r.ended(); await r.w.close();
    assert.deepEqual([said(r), moves(r)[0].direction], [fade, 'reverse']);
});

test('on a phone the sheet itself comes from below, and leaves from where a finger has pulled it', async (t) => {
    const s = shell(t, { layout: 'stack', pointer: 'coarse', motion: true }), sheet = () => s.tracks.at(-1);
    s.press(s.icons.settings);
    s.open('settings');
    assert.deepEqual([sheet().node, sheet().frames, sheet().duration, sheet().easing], [s.w.box, [{ transform: 'translateY(100%)' }, { transform: 'none' }], 340, 'sheet']);
    await s.ended();
    s.w.box.style.transform = 'translateY(120px)';
    await s.w.close();
    assert.deepEqual([sheet().frames, sheet().duration, sheet().direction], [[{ transform: 'translateY(120px)' }, { transform: 'translateY(100%)' }], 280, 'normal']);
    await s.ended();
    assert.equal(s.w.box.style.transform, '', 'the next one opens in its place');
});

test('a press on the way turns the motion round from where it is, and what waited for its end goes on', async (t) => {
    const s = shell(t, { motion: true }), { w } = s;
    s.doc.activeElement = s.input;
    s.press(s.icons.settings);
    s.open('settings');
    let arrived = false;
    void w.arrived().then(() => { arrived = true; });
    await s.frames();
    await w.close();
    assert.deepEqual([s.tracks.length, moves(s).map(({ rate }) => rate), arrived], [3, [-1, -1, -1], true], 'the same three, backwards');
    assert.equal(s.content.inert || s.content.hasAttribute('data-still'), false, 'a room it had not reached is never made inert');
    s.press(s.w.scrim, { clientY: 400 });
    let gone = false;
    void w.gone().then(() => { gone = true; });
    s.icons.files.rect = { left: 8, top: 390, width: 36, height: 36, right: 44, bottom: 426 };
    s.icons.files.addEventListener('click', () => s.open('files'));
    w.scrim.emit('click', { detail: 1, clientX: 20, clientY: 400 });
    await settle();
    assert.deepEqual([w.isOpen(), s.doc.documentElement.dataset.placeOpen, moves(s).map(({ rate }) => rate), gone], [true, 'files', [1, 1, 1], true], 'the veil still over it, the icon answers');
    await s.ended();
    assert.deepEqual([w.box.inert, w.box.hasAttribute('data-leaving'), s.content.inert, moves(s)], [false, false, true, []]);
    await w.close(); await s.ended(); await s.released();
    assert.equal(s.doc.activeElement, s.input, 'the focus it had not given back is still owed');
});

test('Tab waits for no motion: the way in or out ends there, with all that waits for its end, before the focus moves on', async (t) => {
    const s = shell(t, { motion: true }), { w } = s, tab = async () => { s.win.emit('keydown', { key: 'Tab' }); await settle(); };  // no frame, no end of a track
    s.doc.activeElement = s.input;
    s.press(s.icons.settings);
    s.open('settings');
    assert.equal(s.content.inert, false);
    await tab();
    assert.deepEqual([w.arrived(), s.content.inert, s.content.hasAttribute('data-still'), w.box.style.contentVisibility, moves(s)], [null, true, true, '', []],
        'the window stands, its page laid out for the key');
    await w.close();
    assert.deepEqual([w.covers(), w.box.inert, s.content.inert], [true, false, true]);
    const said = [];
    void w.gone().then(() => said.push(w.giveBack(), w.giveBack()));  // app.js, once the rooms are released
    await tab();
    assert.deepEqual([w.covers(), w.box.inert, w.box.hasAttribute('data-leaving'), s.content.inert, s.doc.activeElement === s.input], [false, true, false, false, true],
        'the window has gone, the room is free and has its focus: the key goes on from there');
    assert.deepEqual(said, [true, null], 'closed as it was opened, and that is said once');
});
