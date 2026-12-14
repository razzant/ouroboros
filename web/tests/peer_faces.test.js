// The faces beside Main (peer_faces.js; owner 13.12.2026, №9; DESIGN "Navigation"): one face is the card's right seat,
// two or more a row that scrolls sideways (wheel, arrows, one Tab stop), on a phone a face or a fold at the composer
// row's end; a page a face opened shows the way home and wears the face its home draws for it under its own address;
// leaving a page that holds unsent files or the microphone asks first, in both directions.
import assert from 'node:assert/strict';
import test from 'node:test';

import { PLACES_CHANGED_EVENT, normalizePlacesResponse } from '../modules/consciousness_api.js';
import { ownerReads, peerAway } from '../modules/read_ahead.js';
import { COMPOSER_ROW_REFIT } from '../modules/composer_owner_controls.js';
import { faceSvg } from '../modules/ouroboros_face.js';
import { addressHtml, bindPeerVisit, facesView, mountPeerFaces } from '../modules/peer_faces.js';
import { domDouble } from './dom_double.js';

const SCOPE = '0123456789abcdef';
const raw = (id, label, linkId, created) => ({ place_id: id, connector: 'ouroboros', provider: 'ouroboros', label, state: 'active',
    account_id: `install-${id}`, revision: 1, notes: [], wakes: [], owner_accounts: [], peer: { mine: true, may_start: true },
    link: { link_id: linkId, code: '1', code_check: 'confirmed', peer_install_id: `install-${id}`, created_at: created, revoked_at: '',
        remote_may_start: true, remote_unknown_at: '' }, rooms: [], last_activity_at: '' });
const places = (...rows) => normalizePlacesResponse({ connectors: [], circles: [], places: rows }).places;
const VELM = raw('velm', 'Velm', 'link-velm', '2026-12-01T10:00:00Z');
const TAREL = raw('tarel', 'Tarel', 'link-tarel', '2026-12-02T10:00:00Z');
const SAVED = { 'ouroboros.peer-ui.v1': JSON.stringify({ [`${SCOPE}\u001flink-velm`]: { peer: 'install-velm', origin: 'https://velm.example' } }) };
function rendered(doc, html) {
    const host = doc.createElement('div');
    host.innerHTML = html;
    return host;
}
const button = (host, name) => host.querySelectorAll('button').find(node => node.getAttribute('aria-label') === name);
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
function delayed() { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; }

function storage(entries = {}) {
    const map = new Map(Object.entries(entries));
    return { map, getItem: (key) => (map.has(key) ? map.get(key) : null), setItem: (key, value) => map.set(key, String(value)),
        removeItem: (key) => map.delete(key) };
}

/** The sidebar's head with Ouroboros's card, Main's composer row, and a window with a browser's facts. */
function shell({ href = 'https://a.example/', local = {}, state = null, length = 2 } = {}) {
    const { doc, el } = domDouble({ parseHtml: true });
    const label = el('span', { className: 'nav-row-label', text: 'Main Chat' });
    const work = el('span', { className: 'nav-ouro-work' });
    work.hidden = true;
    const card = el('button', { className: 'nav-ouro active' }, el('span', { className: 'nav-ouro-text' },
        el('span', { className: 'nav-ouro-line1' }, el('span', { className: 'nav-ouro-name', text: 'Ouroboros' }), label), work));
    const head = el('div', { className: 'sidebar-head' }, el('div', { className: 'nav-projects-header' }), card);
    const row = el('div', { className: 'chat-toolbar-row' }, el('button', { className: 'mobile-nav-toggle' }), el('button', { className: 'chat-capsule' }));
    const title = el('h2', { className: 'app-page-title', text: 'Main Chat' });
    const bar = el('div', { className: 'app-page-header chat-page-header' }, el('div', { className: 'app-page-title-row' }, title));
    doc.body.append(head, el('section', { attrs: { id: 'page-chat' } }, bar, row));
    doc.documentElement = el('html');
    doc.querySelector = (selector) => doc.body.querySelector(selector);
    const calls = [], opened = [];
    const url = new URL(href);
    const win = Object.assign(doc.defaultView, {
        document: doc, calls, opened,
        location: { href, origin: url.origin, host: url.host, pathname: url.pathname, search: url.search, assign: (to) => calls.push(['assign', to]) },
        history: { state, length, replaceState() {}, go: (delta) => calls.push(['go', delta]) },
        localStorage: storage(local), sessionStorage: storage(),
        navigator: { userAgent: 'Mozilla/5.0' },
        CustomEvent: class { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
        dispatchEvent: (event) => opened.push(event),
    });
    doc.querySelectorAll = (selector) => doc.body.querySelectorAll(selector);
    doc.createElement = ((make) => (tag) => {
        const node = make(tag);
        if (tag === 'a') node.click = () => calls.push(['click', node.href, node.rel]);
        return node;
    })(doc.createElement);
    const meta = { content: SCOPE };
    const query = doc.querySelector;
    doc.querySelector = (selector) => (selector.includes('ouroboros-chat-preview-scope') ? meta : query(selector));
    return { doc, win, head, row, card, label, title };
}

test('the view: one face is a seat saying what a press does, two or more a row, a visit only the way home', () => {
    const { win, doc } = shell({ local: SAVED });
    assert.deepEqual(facesView([], null, { win }), { mode: '', head: '', strip: '' });
    const one = facesView(places(VELM), null, { win });
    assert.equal(one.mode, 'one');
    const seat = button(rendered(doc, one.head), 'Open Velm here');
    assert.equal(seat.dataset.peerLink, 'link-velm');
    assert.equal(seat.getAttribute('title'), 'Velm · velm.example');
    assert.equal(seat.querySelector('.peer-seat-name').textContent, 'Velm');
    assert.equal(seat.querySelector('.peer-seat-line').textContent, 'velm.example');
    assert.equal(seat.querySelector('.peer-address-port'), null, 'a named host is written as it is');
    assert.equal(seat.querySelector('.peer-face').getAttribute('aria-hidden'), 'true');
    const letters = facesView(places(TAREL), null, { win });
    const letter = button(rendered(doc, letters.head), 'Tarel: your letters');
    assert.equal(letter.querySelector('.peer-seat-name').textContent, 'Tarel');
    assert.equal(letter.querySelector('.peer-seat-line').textContent, 'Letters');
    const many = facesView(places(TAREL, VELM), null, { win });
    assert.equal(many.mode, 'many');
    const desktop = rendered(doc, many.head).querySelector('[role="toolbar"]');
    assert.deepEqual(desktop.querySelectorAll('button').map(node => [node.dataset.peerLink, node.getAttribute('aria-label')]),
        [['link-velm', 'Open Velm here'], ['link-tarel', 'Tarel: your letters']], 'oldest first');
    const phone = rendered(doc, many.strip);
    assert.equal(phone.querySelector('[role="toolbar"]').hidden, true);
    assert.equal(button(phone, 'Your other Ouroboroses').getAttribute('aria-expanded'), 'false');
    const visit = { link: 'link-velm', guest: false, back: 1 };
    win.history.state = { ouroPeerArrival: 'link-velm', ouroPeerBack: 1 };
    const home = facesView(places(VELM, TAREL), visit, { win });
    assert.equal(home.mode, 'home');
    const back = button(rendered(doc, home.head), 'Back to Velm');
    assert.equal(back.hasAttribute('data-peer-home'), true);
    assert.equal(back.querySelector('.peer-seat-name').textContent, 'Velm');
    assert.equal(back.querySelector('.peer-seat-line').textContent, 'Home');
    assert.ok(home.head.includes(faceSvg('', 36, { own: true })), 'Home wears the app icon, as its own card does there');
    for (const [html, name] of [[home.strip, 'Back to Velm'], [one.strip, 'Open Velm here']]) {
        const iconOnly = button(rendered(doc, html), name);
        assert.equal(iconOnly.querySelector('.peer-cell-name'), null, 'single phone controls name their destination without a second word on the row');
        assert.equal(iconOnly.querySelector('.peer-face').getAttribute('aria-hidden'), 'true');
    }
    win.history.state = null;
    assert.equal(facesView(places(VELM, TAREL), visit, { win }).mode, 'home', 'no way back in history: the address saved here');
    const bare = shell().win;
    assert.equal(facesView(places(VELM, TAREL), visit, { win: bare }).mode, '', 'no way home known');
    const native = facesView(places(VELM), { link: 'link-other', guest: true, back: 0 }, { win });
    assert.ok(button(rendered(doc, native.head), 'Back')?.hasAttribute('data-peer-home'), 'native Back is independent of the roster');
});

test('a face without an address opens the letters; with one, a page holding unsent files asks before it leaves', async () => {
    const { win, head, row } = shell({ local: SAVED });
    const asked = [];
    let pending = true, answer = false;
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: null, read: async () => ({ places: places(TAREL) }),
        askConfirm: async (spec) => { asked.push(spec); return answer; }, unsent: () => pending });
    await settle();
    assert.equal(head.getAttribute('data-peer-faces'), 'one');
    assert.equal(head.querySelector('.peer-main-short'), null, 'the ordinary local seat keeps its own label');
    const seat = head.querySelector('.peer-seat');
    seat.click();
    assert.deepEqual(win.opened.map((event) => [event.type, event.detail.place]), [['ouro:open-circles', 'tarel']]);
    assert.equal(win.opened[0].detail.choiceCurrent(), true);
    assert.equal(row.querySelector('.peer-strip .peer-cell').tabIndex, 0, 'the phone\'s one face is a Tab stop');
    dispose();
    assert.equal(head.getAttribute('data-peer-faces'), null);
    assert.equal(head.querySelector('.peer-faces'), null);
    assert.equal(row.querySelector('.peer-strip'), null);

    const again = mountPeerFaces({ head, win, doc: win.document, visit: null, read: async () => ({ places: places(VELM) }),
        askConfirm: async (spec) => { asked.push(spec); return answer; }, unsent: () => pending });
    await settle();
    head.querySelector('.peer-seat').click();
    await settle();
    assert.equal(asked.length, 1);
    assert.equal(asked[0].title, 'Open {name} here?');
    assert.match(asked[0].body, /Staged files and messages still preparing to send may be lost/);
    assert.match(asked[0].body, /Unconfirmed messages may already be saved/);
    assert.deepEqual(win.calls, [], 'declined: the page stays');
    answer = true;
    head.querySelector('.peer-seat').click();
    await settle();
    assert.deepEqual(win.calls, [['click', 'https://velm.example/?_ouro_visit=link-velm', 'noreferrer']]);
    pending = false;
    head.querySelector('.peer-seat').click();
    await settle();
    assert.equal(asked.length, 2, 'nothing to lose: no question');
    again();
});

test('link and pending attachments are read together after a roster read, before opening from a formerly clean page', async () => {
    const { win, head } = shell({ local: SAVED });
    const later = delayed(), asked = [];
    let read = 0, staged = false;
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: null,
        read: () => ++read === 1 ? { places: places(VELM) } : later.promise,
        unsent: () => staged, askConfirm: spec => { asked.push(spec); return false; } });
    await settle();
    win.emit(PLACES_CHANGED_EVENT);
    await settle();
    head.querySelector('.peer-seat').click();
    await settle();
    assert.deepEqual(asked, []);
    assert.deepEqual(win.calls, []);
    staged = true;
    later.resolve({ places: places(VELM) });
    await settle();
    assert.equal(asked.length, 1);
    assert.match(asked[0].body, /Staged files.*may be lost/);
    assert.deepEqual(win.calls, [], 'declining after files were staged leaves this document as it was');
    dispose();
});

test('a new risk during confirmation needs consent, and a changed address cannot consume that consent', async () => {
    const { win, head } = shell({ local: SAVED });
    const answers = [delayed(), delayed()], asked = [], notices = [];
    let staged = false;
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: null, read: () => ({ places: places(VELM) }),
        hasMic: () => true, unsent: () => staged, notify: words => notices.push(words),
        askConfirm: spec => { asked.push(spec.body); return answers[asked.length - 1].promise; } });
    await settle();
    head.querySelector('.peer-seat').click();
    assert.deepEqual(asked, ['The microphone on this page stops.']);
    staged = true;
    answers[0].resolve(true);
    await settle();
    assert.match(asked[1], /Staged files.*may be lost/);
    win.localStorage.setItem('ouroboros.peer-ui.v1', SAVED['ouroboros.peer-ui.v1'].replace('velm.example', 'other.example'));
    answers[1].resolve(true);
    await settle();
    assert.deepEqual(win.calls, [], 'that press did not consent to a different installation address');
    assert.equal(notices.length, 1);
    dispose();
});

test('Letters beats a peer press waiting for the roster, and a later destination beats one waiting for consent', async () => {
    const { win, doc, head } = shell({ local: SAVED });
    const roster = delayed(), confirmation = delayed();
    let reads = 0, prompts = 0, navigation = 0;
    const dispose = mountPeerFaces({ head, win, doc, visit: null, unsent: () => true,
        claimNavigation: () => { const opened = ++navigation; return () => navigation === opened; },
        read: () => ++reads === 1 ? { places: places(VELM, TAREL) } : roster.promise,
        askConfirm: () => { prompts += 1; return confirmation.promise; } });
    try {
        await settle();
        win.emit(PLACES_CHANGED_EVENT);
        await settle();
        button(head, 'Open Velm here').click();
        button(head, 'Tarel: your letters').click();
        roster.resolve({ places: places(VELM, TAREL) });
        await settle();
        assert.equal(prompts, 0, 'a superseded press does not even ask');
        const [{ detail }] = win.opened;
        assert.equal(detail.place, 'tarel');
        assert.equal(detail.choiceCurrent(), true);

        button(head, 'Open Velm here').click();
        assert.equal(detail.choiceCurrent(), false, 'earlier Letters also yields to a newer face');
        assert.equal(prompts, 1);
        ++navigation;
        confirmation.resolve(true);
        await settle();
        assert.deepEqual(win.calls, []);
    } finally { dispose(); }
});

test('one origin-store snapshot supplies every face of a render', () => {
    const { win, doc } = shell({ local: SAVED });
    const get = win.localStorage.getItem;
    let reads = 0;
    win.localStorage.getItem = (key) => { if (key === 'ouroboros.peer-ui.v1') reads += 1; return get(key); };
    const many = facesView(places(VELM, TAREL, ...Array.from({ length: 20 }, (_, i) =>
        raw(`peer-${i}`, `Peer ${i}`, `link-${i}`, '2026-12-03T10:00:00Z'))), null, { win });
    assert.equal(many.mode, 'many');
    assert.ok(button(rendered(doc, many.head), 'Open Velm here'));
    assert.equal(reads, 1);
});

test('a row of faces is one Tab stop: arrows, Home and End move along it, and a mouse wheel turns it sideways', async () => {
    const { win, head } = shell();
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: null, read: async () => ({ places: places(VELM, TAREL, { ...raw('iris', 'Iris', 'link-iris', '2026-12-03T10:00:00Z') }) }) });
    await settle();
    assert.equal(head.getAttribute('data-peer-faces'), 'many');
    const cells = head.querySelectorAll('.peer-cells > .peer-cell');
    assert.deepEqual(cells.map((cell) => cell.tabIndex), [0, -1, -1]);
    cells[0].focus();
    cells[0].emit('keydown', { key: 'ArrowRight' });
    assert.equal(win.document.activeElement, cells[1]);
    assert.deepEqual(cells.map((cell) => cell.tabIndex), [-1, 0, -1]);
    cells[1].emit('keydown', { key: 'End' });
    assert.equal(win.document.activeElement, cells[2]);
    cells[2].emit('keydown', { key: 'Home' });
    assert.equal(win.document.activeElement, cells[0]);
    const list = head.querySelector('.peer-cells');
    Object.assign(list, { scrollWidth: 300, clientWidth: 120, scrollLeft: 0 });
    const down = cells[1].emit('wheel', { deltaX: 0, deltaY: 40, deltaMode: 0 });
    assert.equal(down.defaultPrevented, true);
    assert.equal(list.scrollLeft, 40);
    const lines = cells[1].emit('wheel', { deltaX: 0, deltaY: 2, deltaMode: 1 });
    assert.equal(lines.defaultPrevented, true);
    assert.equal(list.scrollLeft, 72);
    const sideways = cells[1].emit('wheel', { deltaX: 30, deltaY: 4, deltaMode: 0 });
    assert.equal(sideways.defaultPrevented, undefined, 'a trackpad\'s own sideways scroll stays native');
    dispose();
});

test('on a phone a few faces fold; unfolded they cover the composer\'s line and fold back where they were', async () => {
    const { win, head, row } = shell();
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: null, read: async () => ({ places: places(VELM, TAREL) }) });
    await settle();
    const toggle = row.querySelector('.peer-toggle');
    const list = row.querySelector('.peer-row');
    assert.equal(list.hidden, true);
    assert.equal(row.querySelectorAll('.peer-stack .peer-face').length, 2);
    toggle.click();
    assert.equal(list.hidden, false);
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.equal(row.dataset.peerOpen, 'true');
    list.scrollLeft = 64;
    const refits = [];
    row.addEventListener(COMPOSER_ROW_REFIT, () => refits.push(row.dataset.peerOpen));
    list.querySelector('.peer-cell').focus();
    list.querySelector('.peer-cell').emit('keydown', { key: 'Escape' });
    assert.equal(list.hidden, true);
    assert.equal(row.dataset.peerOpen, undefined);
    assert.deepEqual(refits, [undefined], 'the same close gesture refits the uncovered composer');
    assert.equal(win.document.activeElement, toggle);
    list.scrollLeft = 0;
    toggle.click();
    assert.equal(list.scrollLeft, 64, 'unfolded where it was left');
    win.emit('ouro:layout-changed', { detail: { layout: 'docked' } });
    assert.equal(row.dataset.peerOpen, undefined, 'the desktop does not keep the phone controls hidden');
    assert.equal(list.hidden, true);
    dispose();
    assert.equal(row.dataset.peerOpen, undefined);
});

test('a page a face opened wears its home\'s face for it under its own address and goes home in one press, asking first', async () => {
    const { win, head, label, title } = shell({ href: 'https://velm.example:9443/', state: { ouroPeerArrival: 'link-home', ouroPeerBack: 1 } });
    const home = raw('home', 'Home One', 'link-home', '2026-12-01T10:00:00Z');
    const asked = [], links = [];
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: { link: 'link-home', guest: false, back: 1, key: '' },
        read: async () => ({ places: places(home, VELM) }), readOwnLink: async (link) => {
            links.push(link); return { linkId: link, codeCheck: 'confirmed', ownInstallId: 'install-velm' };
        },
        askConfirm: async (spec) => { asked.push(spec); return true; }, unsent: () => true });
    await settle();
    assert.equal(head.getAttribute('data-peer-faces'), 'home');
    assert.deepEqual(links, ['link-home'], 'this side\'s own record of the link, read here');
    const root = win.document.documentElement;
    assert.equal(root.getAttribute('data-peer-here'), '');
    assert.equal(root.css.get('--peer-here-face'), `url("data:image/svg+xml,${encodeURIComponent(faceSvg('install-velm', 96))}")`,
        'the face its home draws from the same id');
    const cardName = head.querySelector('.nav-ouro-name');
    assert.equal(cardName.textContent, 'velm.example:9443');
    assert.equal(cardName.getAttribute('title'), 'velm.example:9443', 'a clipped name remains available in full');
    assert.equal(title.textContent, 'velm.example:9443');
    for (const node of [head.querySelector('.nav-ouro-name'), title]) assert.equal(node.querySelector('.peer-address-port'), null, 'a named host with its port');
    assert.equal(label.textContent, 'Main Chat', 'the card keeps its line');
    const shortMain = head.querySelector('.peer-main-short');
    assert.equal(shortMain.textContent, 'Main');
    assert.equal(shortMain.getAttribute('aria-hidden'), 'true', 'the short rendering does not rename the control');
    assert.equal(shortMain.previousElementSibling, head.querySelector('.nav-ouro-work'), 'the compact idle word follows the ordinary work line');
    assert.equal(head.querySelectorAll('[data-peer-link]').length, 0, 'a visit shows no faces of its own');
    head.querySelector('[data-peer-home]').click();
    await settle();
    assert.equal(asked[0].title, 'Back to {name}?');
    assert.deepEqual(win.calls.at(-1), ['go', -1]);
    dispose();
    assert.equal(root.getAttribute('data-peer-here'), null);
    assert.equal(root.css.has('--peer-here-face'), false);
    assert.equal(head.querySelector('.nav-ouro-name').textContent, 'Ouroboros');
    assert.equal(cardName.hasAttribute('title'), false);
    assert.equal(head.querySelector('.peer-main-short'), null);
    assert.equal(title.textContent, 'Main Chat');
    assert.equal(title.hasAttribute('data-i18n-authored'), false);
    // A link that never recorded this side's id: the address names it, the picture stays (no face is made up).
    const bare = mountPeerFaces({ head, win, doc: win.document, visit: { link: 'link-home', guest: false, back: 1, key: '' },
        read: async () => ({ places: places(home) }), readOwnLink: async () => { throw new Error('unreadable'); } });
    await settle();
    assert.equal(head.getAttribute('data-peer-faces'), 'home');
    assert.equal(root.getAttribute('data-peer-here'), null);
    assert.equal(title.textContent, 'velm.example:9443');
    bare();
});

test('a loopback address with a port is written as its host and its port, its text whole; any other as it is', async () => {
    const { doc } = shell();
    for (const [host, parts] of [['127.0.0.1:49353', ['127.0.0.1', ':49353']], ['localhost:8765', ['localhost', ':8765']],
        ['[::1]:8765', ['[::1]', ':8765']], ['127.0.0.1', null], ['localhost', null], ['velm.example:9443', null],
        ['velm.example', null], ['localhost.example:80', null], ['1127.0.0.1:80', null]]) {
        const node = rendered(doc, addressHtml(host));
        assert.equal(node.textContent, host, host);
        assert.deepEqual(parts && [node.querySelector('.peer-address-host').textContent, node.querySelector('.peer-address-port').textContent],
            parts, host);
        if (!parts) assert.equal(node.querySelector('.peer-address-port'), null, host);
    }
    // A visit at a loopback address names its card and the phone's title so, and gives both back whole on leaving.
    const { win, head, title } = shell({ href: 'http://127.0.0.1:49353/', state: { ouroPeerArrival: 'link-home', ouroPeerBack: 1 } });
    const home = raw('home', 'Home One', 'link-home', '2026-12-01T10:00:00Z');
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: { link: 'link-home', guest: false, back: 1, key: '' },
        read: async () => ({ places: places(home) }), readOwnLink: async (link) => ({ linkId: link, codeCheck: 'confirmed', ownInstallId: 'install-velm' }) });
    await settle();
    for (const node of [head.querySelector('.nav-ouro-name'), title]) {
        assert.equal(node.textContent, '127.0.0.1:49353');
        assert.equal(node.querySelector('.peer-address-port').textContent, ':49353');
    }
    dispose();
    assert.equal(head.querySelector('.nav-ouro-name').textContent, 'Ouroboros');
    assert.equal(title.textContent, 'Main Chat');
    for (const node of [head.querySelector('.nav-ouro-name'), title]) assert.equal(node.querySelector('.peer-address-port'), null);
});

test('a browser return through known history still works while its reciprocal roster is unreadable', async () => {
    const { win, head } = shell({ href: 'https://velm.example/', state: { ouroPeerArrival: 'link-home', ouroPeerBack: 1 } });
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: { link: 'link-home', guest: false, back: 1 },
        read: () => new Promise(() => {}) });
    await settle();
    head.querySelector('[data-peer-home]').click();
    assert.deepEqual(win.calls, [['go', -1]], 'history owns this route, not the reciprocal link read');
    dispose();
});

test('native guest return has no renderer wait; only the can-leave check answers for volatile work', async () => {
    const { win, head, title } = shell({ href: 'https://velm.example:9443/' });
    const visibility = [], questions = [];
    let files = false, mic = false, edit = false, volatile = false;
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: { link: 'link-unknown', guest: true },
        read: async () => { throw new Error('unreadable roster'); }, onVisibility: detail => visibility.push([detail, ownerReads()]),
        editorDirty: () => edit, unsent: () => files, hasMic: () => mic, guestEdits: () => volatile,
        askConfirm: spec => { questions.push(spec); return false; } });
    const witness = () => {
        const detail = {}, event = win.emit('ouro-peer-can-leave', { detail });
        return [detail.safe, Boolean(event.defaultPrevented)];
    };
    assert.deepEqual(witness(), [true, false]);
    files = true; assert.deepEqual(witness(), [false, true]); files = false;
    mic = true; assert.deepEqual(witness(), [false, true]); mic = false;
    volatile = true; assert.deepEqual(witness(), [false, true]); volatile = false;
    edit = true; assert.deepEqual(witness(), [false, true]);
    assert.equal(win.emit('ouro-peer-can-leave').defaultPrevented, true, 'an older native caller still gets the dirty veto');
    win.emit('ouro-peer-visibility', { detail: { away: true } });
    assert.equal(peerAway(), true, 'the native mark is independent of document.hidden');
    win.emit('ouro-peer-visibility', { detail: { away: false, main: true } });
    assert.equal(peerAway(), false);
    assert.deepEqual(visibility, [[{ away: true, main: false }, false], [{ away: false, main: true }, true]]);
    assert.equal(title.textContent, 'velm.example:9443');
    assert.equal(head.querySelector('[data-peer-home]').getAttribute('aria-label'), 'Back');
    head.querySelector('[data-peer-home]').click();
    assert.deepEqual(win.calls, [['assign', 'https://velm.example:9443/?_ouro_home=1']]);
    assert.deepEqual(questions, []);
    dispose();
    assert.deepEqual(witness(), [undefined, false], 'no listener never positively proves a clean page');
});

test('the shell hands warm guest re-entry to Main and guards work in retired rooms too', async () => {
    const { win, doc, head } = shell({ href: 'https://velm.example:9443/' });
    const calls = [];
    const room = { closeTransient: () => calls.push('reader'), search: { close: () => calls.push('search') } };
    let pending = true, draft = false, queued = false;
    const retiring = { hasPendingWork: () => pending, composer: { hasVolatileDraft: () => draft } };
    const dispose = bindPeerVisit({ win, doc, head, ws: { hasQueuedChat: () => queued },
        visit: { link: 'link-home', guest: true }, read: async () => ({ places: [] }),
        roomInstances: () => [room], retiringRooms: () => [retiring], invalidateProjectNavigation: () => calls.push('invalidate'),
        onWindowVisibility: () => calls.push('refresh'), showPage: async (page, options) => calls.push([page, options.peerMain, options.map, options.current()]) });
    try {
        const safety = () => {
            const detail = {};
            win.emit('ouro-peer-can-leave', { detail });
            return detail.safe;
        };
        assert.equal(safety(), false);
        pending = false;
        draft = true;
        assert.equal(safety(), false);
        draft = false;
        queued = true;
        assert.equal(safety(), false, 'a queued chat command need not appear in a room’s pending-echo list');
        queued = false;
        assert.equal(safety(), true);
        win.emit('ouro-peer-visibility', { detail: { away: true, main: true } });
        assert.deepEqual(calls, []);
        win.emit('ouro-peer-visibility', { detail: { away: false } });
        assert.deepEqual(calls, ['refresh'], 'plain reveal is not a return to Main');
        calls.length = 0;
        win.emit('ouro-peer-visibility', { detail: { away: false, main: true } });
        await settle();
        assert.deepEqual(calls, ['invalidate', 'reader', 'search', ['chat', true, true, true], 'refresh']);
    } finally { dispose(); }
});

test('only the native replacement refusal can prompt; cancel keeps it and a deliberate retry sends true', async () => {
    const { win, head } = shell({ local: SAVED });
    const calls = [], questions = [], notices = [];
    let confirm = false, ordinaryRefusal = false;
    win.pywebview = { api: { open_peer_ui: async (...args) => {
        calls.push(args);
        if (ordinaryRefusal) return { ok: false, error: 'Confirm the link on this computer.' };
        return args[3] ? { ok: true } : { ok: false, confirm_replace: true };
    } } };
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: null, read: async () => ({ places: places(VELM) }),
        askConfirm: async spec => { questions.push(spec); return confirm; }, notify: words => notices.push(words) });
    await settle();
    head.querySelector('.peer-seat').click();
    await settle();
    const initial = ['link-velm', 'install-velm', 'https://velm.example'];
    assert.deepEqual(calls, [initial]);
    assert.equal(questions.length, 1);
    assert.match(questions[0].body, /staged files.*will be lost/);
    assert.match(questions[0].body, /Unconfirmed messages may already be saved/);
    confirm = true;
    head.querySelector('.peer-seat').click();
    await settle();
    assert.deepEqual(calls, [initial, initial, [...initial, true]]);
    ordinaryRefusal = true;
    head.querySelector('.peer-seat').click();
    await settle();
    assert.deepEqual(notices, ['Confirm the link on this computer.']);
    assert.equal(questions.length, 2);
    dispose();
});

test('same-window invalidation and a concurrent reconnect coalesce; an older roster cannot repaint the face', async () => {
    const { win, head } = shell();
    const listeners = new Map(), reads = [];
    const dispose = mountPeerFaces({ head, win, doc: win.document, visit: null,
        ws: { on: (name, fn) => { listeners.set(name, fn); return () => listeners.delete(name); } },
        read: () => new Promise(resolve => reads.push(resolve)) });
    await settle();
    reads[0]({ places: places(VELM) });
    await settle();
    assert.equal(head.querySelectorAll('[data-peer-link]').length, 1);
    win.emit(PLACES_CHANGED_EVENT, { detail: { placeId: 'velm' } });
    await settle();
    listeners.get('extension_lifecycle')({ skill: 'ouroboros', action: 'place_changed' });
    listeners.get('open')({ previouslyConnected: true });
    assert.equal(reads.length, 2, 'no parallel reads while a snapshot is in flight');
    reads[1]({ places: places(VELM, TAREL) });
    await settle();
    assert.equal(reads.length, 3, 'one trailing read covers both notices');
    assert.equal(head.querySelectorAll('[data-peer-link]').length, 1, 'no stale addition was painted');
    reads[2]({ places: [] });
    await settle();
    assert.equal(head.querySelectorAll('[data-peer-link]').length, 0);
    dispose();
    assert.equal(listeners.size, 0);
});
