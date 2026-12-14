// Entering another Ouroboros of the owner's in this window (peer_door.js; owner 13.12.2026, №9; DESIGN "Navigation"):
// the address the owner typed, kept per data profile, link and installation; which host may open it and how; and the
// way back from the page a face opened, in one press, past a sign-in, never further than the page it was pressed on.
import assert from 'node:assert/strict';
import test from 'node:test';

import { normalizePlacesResponse } from '../modules/consciousness_api.js';
import { clearReloadParams, createLayerStack } from '../modules/layers.js';
import { ORIGINS_CHANGED, captureVisit, doorHost, eligibleLink, enterPeer, goHome, homeRoute, originChoice, originRefusal,
    originSnapshot, peerOrigin, removeRetiredOrigin, retiredOriginHolders, savedOrigin, signInDestination, storeOrigin, visitPlace } from '../modules/peer_door.js';
import { WS } from '../modules/ws.js';

const SCOPE = '0123456789abcdef';
const raw = (link = {}, fields = {}) => ({ place_id: 'p-velm', connector: 'ouroboros', provider: 'ouroboros', label: 'Velm', state: 'active',
    account_id: 'install-velm', revision: 1, notes: [], wakes: [], owner_accounts: [], peer: { mine: true, may_start: true },
    link: { link_id: 'link-1', code: '418207', code_check: 'confirmed', peer_install_id: 'install-velm', created_at: '', revoked_at: '',
        remote_may_start: true, remote_unknown_at: '', ...link }, rooms: [], last_activity_at: '', ...fields });
const placeOf = (link, fields) => normalizePlacesResponse({ connectors: [], circles: [], places: [raw(link, fields)] }).places[0];

function storage(entries = {}) {
    const map = new Map(Object.entries(entries));
    return { map, getItem: (key) => (map.has(key) ? map.get(key) : null), setItem: (key, value) => map.set(key, String(value)),
        removeItem: (key) => map.delete(key) };
}

/** A window enough for the door: an address, a history with its entries, both storages and the document's facts. */
function fakeWin({ href = 'https://a.example/', referrer = '', state = null, length = 2, entries = null, index = 0, agent = 'Mozilla/5.0',
    scope = SCOPE, session = {}, local = {}, pywebview, telegram = false, navType = 'navigate', listen = false } = {}) {
    const calls = [], events = [], listeners = {};
    const win = {
        calls, events, pywebview,
        location: {
            assign: (url) => calls.push(['assign', url]),
            reload: () => calls.push(['reload', win.location.href]),
            replace(url) { win.goTo(url); win.history.state = null; calls.push(['replaceDocument', url]); },
        },
        history: {
            state, length,
            replaceState(next, _title, url) { this.state = next; if (url) win.goTo(String(url)); calls.push(['replace', next]); },
            pushState(next) { this.state = next; calls.push(['push', next]); },
            go: (delta) => calls.push(['go', delta]),
        },
        sessionStorage: storage(session),
        localStorage: storage(local),
        navigator: { userAgent: agent },
        Telegram: telegram ? { WebApp: { initData: 'x' } } : undefined,
        document: {
            referrer,
            documentElement: { dataset: {} },
            querySelector: (selector) => (selector.includes('ouroboros-chat-preview-scope') ? { content: scope } : null),
            createElement: () => ({ click() { calls.push(['click', this.href, this.rel]); }, remove() {} }),
            body: { append() {} },
        },
        CustomEvent: class { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
        dispatchEvent: (event) => events.push(event.type),
        goTo(url) {
            const next = new URL(url, win.location.href || href);
            Object.assign(win.location, { href: next.href, origin: next.origin, host: next.host, pathname: next.pathname, search: next.search });
        },
    };
    win.goTo(href);
    win.performance = { getEntriesByType: (type) => (type === 'navigation' ? [{ type: navType }] : []) };
    if (listen) {
        win.addEventListener = (type, fn) => (listeners[type] ||= []).push(fn);
        win.fire = (type, init = {}) => (listeners[type] || []).forEach((fn) => fn({ type, ...init }));
    }
    if (entries) {
        win.navigation = { entries: () => entries.map((key) => ({ key })), get currentEntry() { return { key: entries[index], index }; } };
    }
    return win;
}

test('an address is the root of an HTTPS site or HTTP at a literal loopback address, as typed', () => {
    for (const [typed, origin] of [
        ['https://velm.example', 'https://velm.example'],
        ['  HTTPS://Velm.Example/  ', 'https://velm.example'],
        ['https://velm.example:443', 'https://velm.example'],
        ['https://velm.example:9443/', 'https://velm.example:9443'],
        ['https://velm.example:00443/', 'https://velm.example'],
        ['http://127.0.0.1:8765', 'http://127.0.0.1:8765'],
        ['http://127.0.0.2:8765/', 'http://127.0.0.2:8765'],
        ['http://[::1]:8765', 'http://[::1]:8765'],
        ['http://[0:0:0:0:0:0:0:1]:8765', 'http://[::1]:8765'],
        ['https://[2001:DB8:0:0::2]', 'https://[2001:db8::2]'],
    ]) assert.equal(peerOrigin(typed), origin, typed);
    for (const typed of ['', 'velm.example', 'https:velm.example', 'https:/velm.example', 'https://velm.example/p/..', 'https://velm.example//',
        'https://velm.example/?q', 'https://velm.example/#x', 'https://user:pw@velm.example', 'https://velm.example:0',
        'https://velm.example:65536', 'http://127.1', 'http://2130706433', 'http://0x7f.0.0.1', 'http://127.000.0.1',
        'https://[::ffff:7f00:1]', 'https://-velm.example', 'https://velm-.example', 'https://velm..example', 'https://velm.example.',
        'https://velm.111', 'https://velm.0x', `https://${'a'.repeat(64)}.example`,
        'http://localhost:8765', 'http://velm.example', 'ftp://velm.example', 'https://ve lm.example', 'https://velm.example\\']) {
        assert.equal(peerOrigin(typed), '', typed);
    }
});

test('a saved address belongs to this data profile, this link and the installation behind it', () => {
    const win = fakeWin(), place = placeOf();
    assert.equal(eligibleLink(place), true);
    assert.equal(storeOrigin(place, 'https://velm.example', { win }), true);
    assert.deepEqual(win.events, [ORIGINS_CHANGED]);
    assert.equal(savedOrigin(place, { win }), 'https://velm.example');
    assert.equal(savedOrigin(placeOf({ peer_install_id: 'install-other' }), { win }), '', 'another installation behind the link');
    assert.equal(savedOrigin(place, { win: fakeWin({ local: Object.fromEntries(win.localStorage.map), scope: 'fedcba9876543210' }) }), '');
    assert.equal(savedOrigin(place, { win: fakeWin({ local: Object.fromEntries(win.localStorage.map), scope: 'not proven' }) }), '');
    for (const link of [{ code_check: 'pending' }, { revoked_at: '2026-12-01T00:00:00Z' }, { remote_unknown_at: '2026-12-01T00:00:00Z' }]) {
        assert.equal(savedOrigin(placeOf(link), { win }), '', JSON.stringify(link));
    }
    assert.equal(storeOrigin(place, '', { win }), true);
    assert.equal(win.localStorage.getItem('ouroboros.peer-ui.v1'), null, 'the last address gone takes the store');
});

test('browser host conflicts cannot save or open; old addresses can still be edited, native stores are independent', async () => {
    const velm = placeOf(), coda = placeOf({ link_id: 'link-2', peer_install_id: 'install-coda' });
    const first = 'https://shared.example:8443', second = 'https://shared.example:9443';
    const other = 'https://coda.example:9443';
    const legacy = { [`${SCOPE}\u001flink-1`]: { peer: 'install-velm', origin: first },
        [`${SCOPE}\u001flink-2`]: { peer: 'install-coda', origin: second } };
    const win = fakeWin();
    assert.equal(storeOrigin(velm, first, { win }), true);
    assert.equal(storeOrigin(coda, 'HTTPS://SHARED.EXAMPLE:9443/', { win }), false);
    assert.equal(storeOrigin(coda, 'https://a.example:9443', { win }), false, 'cannot claim the current browser host');
    assert.deepEqual(win.events, [ORIGINS_CHANGED], 'refused saves do not rewrite the store');

    win.localStorage.setItem('ouroboros.peer-ui.v1', JSON.stringify(legacy));
    let reads = 0;
    const getItem = win.localStorage.getItem;
    win.localStorage.getItem = (key) => { reads += 1; return getItem(key); };
    const snapshot = originSnapshot(win);
    for (const [place, origin] of [[velm, first], [coda, second]]) {
        assert.deepEqual(originChoice(place, { win, snapshot }), { origin, refusal: 'peer-host' });
        assert.equal(savedOrigin(place, { win, snapshot }), '');
    }
    assert.equal(reads, 1, 'both decisions shared one address parse and hostname index');
    assert.deepEqual(await enterPeer(velm, first, { win }), { ok: false, reason: 'unavailable' });
    const visit = { link: 'link-1', guest: false, back: 0 };
    assert.equal(homeRoute(visit, velm, { win, snapshot }), '');
    assert.equal(goHome(visit, velm, { win }), false, 'an address fallback obeys the same current conflict');
    assert.deepEqual(win.calls, [], 'neither blocked decision left this page');
    assert.equal(storeOrigin(coda, other, { win }), true, 'editing the old address resolves the conflict');
    assert.equal(savedOrigin(velm, { win }), first);
    const removedCoda = placeOf({ link_id: 'link-2', peer_install_id: 'install-coda', revoked_at: 'now' });
    assert.equal(storeOrigin(removedCoda, '', { win }), true, 'a revoked link can clear its own address');
    assert.deepEqual(await enterPeer(coda, other, { win }), { ok: false, reason: 'unavailable' }, 'a stale prepared address stays unused');
    assert.equal(goHome(visit, velm, { win }), true);
    assert.deepEqual(win.calls, [['click', `${first}/`, 'noreferrer']]);

    const native = fakeWin({ href: 'https://a.example/?_ouro_desktop=1' });
    assert.equal(storeOrigin(velm, first, { win: native }), true);
    assert.equal(storeOrigin(coda, second, { win: native }), true);
    assert.equal(savedOrigin(velm, { win: native }), first);
    assert.equal(savedOrigin(coda, { win: native }), second);
});

test('an address with no place in the list keeps holding its host name until its exact stored entry is removed', () => {
    const velm = placeOf(), coda = placeOf({ link_id: 'link-2', peer_install_id: 'install-coda' });
    const first = 'https://shared.example:8443', second = 'https://shared.example:9443';
    const win = fakeWin();
    assert.equal(storeOrigin(velm, first, { win }), true);
    // A second address on the same host name is a save today's browser refuses: both saved says both links were listed
    // when they were (the place of one went from the list afterwards and left its address behind).
    win.localStorage.setItem('ouroboros.peer-ui.v1', JSON.stringify({
        [`${SCOPE}\u001flink-1`]: { peer: 'install-velm', origin: first },
        [`${SCOPE}\u001flink-2`]: { peer: 'install-coda', origin: second } }));
    // The place gone from the current list (disconnected here, or introduced again as another installation).
    assert.deepEqual(retiredOriginHolders(first, [coda], { win }), [{ linkId: 'link-1', peer: 'install-velm', origin: first }]);
    // A listed link's own entry is never retired; the host stays theirs to share or clear.
    assert.deepEqual(retiredOriginHolders(first, [velm, coda], { win }), []);
    assert.deepEqual(retiredOriginHolders(first, [coda], { win: fakeWin({ href: 'https://a.example/?_ouro_desktop=1',
        local: { 'ouroboros.peer-ui.v1': JSON.stringify({ [`${SCOPE}\u001flink-1`]: { peer: 'install-velm', origin: first } }) } }) }), [],
        'a native view holds no host names');
    assert.deepEqual(retiredOriginHolders(first, [coda], { win: fakeWin({ scope: 'not proven',
        local: { 'ouroboros.peer-ui.v1': JSON.stringify({ [`${SCOPE}\u001flink-1`]: { peer: 'install-velm', origin: first } }) } }) }), [],
        'no data profile: nothing is retired');
    // Removing it frees the host name for the installation that stayed.
    assert.equal(removeRetiredOrigin({ linkId: 'link-1', peer: 'install-velm', origin: first }, [coda], { win }), true);
    assert.equal(win.events.at(-1), ORIGINS_CHANGED);
    assert.equal(savedOrigin(coda, { win }), second);
    assert.equal(JSON.parse(win.localStorage.getItem('ouroboros.peer-ui.v1'))[`${SCOPE}\u001flink-2`].origin, second,
        'only the leftover entry is gone; the listed link\'s address stays');
    assert.deepEqual(retiredOriginHolders(first, [coda], { win }), []);
    // The link introduced again before the press: its entry is not removed.
    const again = fakeWin({ local: { 'ouroboros.peer-ui.v1': JSON.stringify({
        [`${SCOPE}\u001flink-1`]: { peer: 'install-velm', origin: first },
        [`${SCOPE}\u001flink-2`]: { peer: 'install-coda', origin: second } }) } });
    assert.equal(removeRetiredOrigin({ linkId: 'link-1', peer: 'install-velm', origin: first }, [velm, coda], { win: again }), false);
    assert.deepEqual(JSON.parse(again.localStorage.getItem('ouroboros.peer-ui.v1'))[`${SCOPE}\u001flink-1`], { peer: 'install-velm', origin: first },
        'the entry is untouched');
    // A store rewritten since the row was drawn is never removed, whoever asks.
    const rewritten = fakeWin({ local: { 'ouroboros.peer-ui.v1': JSON.stringify(
        { [`${SCOPE}\u001flink-1`]: { peer: 'install-velm', origin: 'https://shared.example:7443' } }) } });
    assert.equal(removeRetiredOrigin({ linkId: 'link-1', peer: 'install-velm', origin: first }, [], { win: rewritten }), false);
    assert.equal(rewritten.localStorage.getItem('ouroboros.peer-ui.v1') !== null, true, 'the rewritten entry stays');
});

test('the host decides how a face opens; the user agent can only take the door away', () => {
    assert.equal(doorHost(fakeWin()), 'browser');
    assert.equal(doorHost(fakeWin({ href: 'https://a.example/?_ouro_desktop=1' })), 'desktop');
    assert.equal(doorHost(fakeWin({ session: { 'ouroboros.desktop-shell': '1' } })), 'desktop');
    assert.equal(doorHost(fakeWin({ pywebview: { api: {} } })), 'desktop', 'an older app without the mark');
    assert.equal(doorHost(fakeWin({ telegram: true })), 'none');
    assert.equal(doorHost(fakeWin({ agent: 'Mozilla/5.0 (Linux; Android 15; Pixel 9; wv) AppleWebKit/537.36' })), 'none');
    assert.equal(doorHost(fakeWin({ agent: 'Mozilla/5.0 (Linux; Android 15; Pixel 9) Chrome/140 Mobile' })), 'browser');
    assert.equal(doorHost(fakeWin({ agent: 'pywebview desktop' })), 'browser');
    assert.equal(doorHost(fakeWin({ href: 'https://b.example/?_ouro_visit=link-1&_ouro_guest=1', pywebview: { api: {} } })), 'none');
    assert.equal(doorHost(fakeWin({ session: { 'ouroboros.peer-visit': '{"link":"link-1","guest":true}' }, pywebview: { api: {} } })), 'none');
    const browser = fakeWin({ href: 'https://a.example:8765/' });
    assert.equal(originRefusal('https://a.example:8765', browser), 'self');
    assert.equal(originRefusal('https://a.example:9443', browser), 'same-host', 'one host name shares its cookies across ports');
    assert.equal(originRefusal('https://velm.example', browser), '');
    assert.equal(originRefusal('https://a.example:9443', fakeWin({ href: 'https://a.example:8765/?_ouro_desktop=1' })), '');
    const app = fakeWin({ href: 'http://127.0.0.1:8765/?_ouro_desktop=1' });
    assert.equal(originRefusal('http://127.0.0.2:8765', app), 'self', 'the local launcher owns its loopback port');
    assert.equal(originRefusal('http://[::1]:8765', app), 'self');
    assert.equal(originRefusal('http://[::1]:8766', app), '');
});

test('the desktop app opens the face in its own view and a browser goes there in this tab, telling it nothing', async () => {
    const asked = [], place = placeOf(), origin = 'https://velm.example';
    const enter = (win) => {
        assert.equal(storeOrigin(place, origin, { win }), true);
        return enterPeer(place, origin, { win });
    };
    const desktop = fakeWin({ pywebview: { api: { open_peer_ui: async (...args) => { asked.push(args); return { ok: true }; } } } });
    assert.deepEqual(await enter(desktop), { ok: true });
    assert.deepEqual(asked, [['link-1', 'install-velm', 'https://velm.example']]);
    assert.deepEqual(desktop.calls, [], 'a desktop view never navigates itself');
    const refusing = fakeWin({ pywebview: { api: { open_peer_ui: async () => ({ ok: false, error: 'peer_ui_unreachable' }) } } });
    assert.deepEqual(await enter(refusing), { ok: false, reason: 'refused', detail: 'peer_ui_unreachable' });
    assert.deepEqual(await enter(fakeWin({ pywebview: { api: {} } })),
        { ok: false, reason: 'bridge', detail: 'old' });
    const late = fakeWin({ href: 'https://a.example/?_ouro_desktop=1' });
    assert.deepEqual(await enter(late), { ok: false, reason: 'bridge', detail: 'missing' });
    assert.deepEqual(late.calls, []);
    const browser = fakeWin();
    assert.deepEqual(await enter(browser), { ok: true });
    assert.deepEqual(browser.calls, [['click', 'https://velm.example/?_ouro_visit=link-1', 'noreferrer']]);
    assert.deepEqual(await enterPeer(placeOf(), 'https://velm.example', { win: fakeWin({ telegram: true }) }), { ok: false, reason: 'host' });
});

test('only a confirmed retry adds the replacement argument; a bridge exception returns no raw text', async () => {
    const calls = [];
    const win = fakeWin({ pywebview: { api: { open_peer_ui: async (...args) => {
        calls.push(args);
        if (args.length === 3) return { ok: false, confirm_replace: true };
        throw new Error('bridge-internal /private/path');
    } } } });
    const place = placeOf(), origin = 'https://velm.example';
    assert.equal(storeOrigin(place, origin, { win }), true);
    assert.deepEqual(await enterPeer(place, origin, { win }), { ok: false, reason: 'replace' });
    assert.deepEqual(await enterPeer(place, origin, { win, replace: true }), { ok: false, reason: 'unavailable' });
    assert.deepEqual(await enterPeer(placeOf({ revoked_at: 'now' }), origin, { win, replace: true }), { ok: false, reason: 'unavailable' });
    assert.deepEqual(calls, [['link-1', 'install-velm', origin], ['link-1', 'install-velm', origin, true]]);
    assert.deepEqual(win.calls, []);
});

const PLACES = [placeOf({}, { place_id: 'p-home', label: 'Home One' })];

test('a page a face opened goes back one entry to it, and keeps that way across a reload, never after it is left', () => {
    const win = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1&_ouro_reason=x', state: { kept: 1 }, length: 4 });
    const visit = captureVisit(win);
    assert.deepEqual({ link: visit.link, guest: visit.guest, back: visit.back }, { link: 'link-1', guest: false, back: 1 });
    const firstEntry = win.history.state;
    assert.deepEqual(firstEntry, { kept: 1, ouroPeerArrival: 'link-1', ouroPeerBack: 1 }, 'the arrival entry owns its distance');
    assert.equal(win.location.search, '?_ouro_reason=x', 'only the door marks leave the address');
    assert.equal(visitPlace(visit, PLACES)?.id, 'p-home');
    assert.equal(homeRoute(visit, visitPlace(visit, PLACES), { win }), 'history');
    assert.equal(goHome(visit, visitPlace(visit, PLACES), { win }), true);
    assert.deepEqual(win.calls.at(-1), ['go', -1]);
    // A reload of the arrival entry keeps the visit; a layer's entry (layers.js) keeps the arrival's mark and counts
    // itself, so Home goes past it too, a stale one a reload left below a new one included.
    const session = () => Object.fromEntries(win.sessionStorage.map);
    const reloaded = fakeWin({ href: 'https://b.example/', state: win.history.state, session: session() });
    assert.equal(captureVisit(reloaded)?.link, 'link-1');
    for (const depth of [1, 2]) {
        const layered = fakeWin({ href: 'https://b.example/', state: { ...firstEntry, ouroLayers: depth }, length: 50, session: session() });
        const kept = captureVisit(layered);
        assert.equal(goHome(kept, visitPlace(kept, PLACES), { win: layered }), true);
        assert.deepEqual(layered.calls.at(-1), ['go', -(1 + depth)], `${depth} layer entries, whatever the tab's length`);
    }
    // Sign-in replaces the later entry. Its success must not change the first entry or the next handoff from it.
    const layered = fakeWin({ href: 'https://b.example/', state: { ...firstEntry, ouroLayers: 1 }, length: 3, session: session() });
    const next = signInDestination(layered.location.href, layered), key = 'ouroboros.peer-sign-in';
    const handoff = JSON.parse(layered.sessionStorage.getItem(key));
    assert.deepEqual(handoff, { link: 'link-1', next: '/?_ouro_visit=link-1', back: 2 });
    const signedIn = fakeWin({ href: `https://b.example${next}`, length: 3, referrer: 'https://b.example/auth/login',
        session: { ...Object.fromEntries(layered.sessionStorage.map), [key]: JSON.stringify({ ...handoff, signedIn: true }) } });
    assert.equal(goHome(captureVisit(signedIn), null, { win: signedIn }), true);
    assert.deepEqual(signedIn.calls.at(-1), ['go', -2], 'Home on the reauthenticated entry crosses the full distance');
    const earlier = fakeWin({ href: 'https://b.example/', state: firstEntry, length: 3, session: Object.fromEntries(signedIn.sessionStorage.map) });
    assert.equal(goHome(captureVisit(earlier), null, { win: earlier }), true);
    assert.deepEqual(earlier.calls.at(-1), ['go', -1], 'Back and reload reveal the first entry, which is one step from Home');
    assert.equal(signInDestination(earlier.location.href, earlier), next);
    assert.equal(JSON.parse(earlier.sessionStorage.getItem(key)).back, 1, 'the earlier entry also owns a new sign-in handoff');
    // A typed URL or a replacement without saved entry state does not prove how many entries to traverse.
    for (const query of ['', '?_ouro_refresh=1']) {
        const fresh = fakeWin({ href: `https://b.example/${query}`, state: null, length: 3, session: session() });
        assert.equal(captureVisit(fresh), null);
        assert.equal(fresh.sessionStorage.getItem('ouroboros.peer-visit'), null);
    }
});

test('an asset refresh over an open Project preserves the exact Home distance without Navigation API', async (t) => {
    const before = globalThis.window;
    t.after(() => { globalThis.window = before; });
    const win = globalThis.window = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1&keep=yes#main', state: { kept: 1 }, length: 4 });
    captureVisit(win);
    const layers = createLayerStack({ win, doc: win.document });
    layers.push({ id: 'project', modal: false, focus: false });
    await Promise.resolve();
    const state = win.history.state;
    assert.deepEqual(state, { kept: 1, ouroPeerArrival: 'link-1', ouroPeerBack: 1, ouroLayers: 1 });

    new WS('ws://unused')._refreshWindow('sha-change');
    const url = new URL(win.location.href);
    assert.deepEqual(win.calls.slice(-2), [['replace', state], ['reload', url.href]], 'the cache URL replaces state in place, then reloads');
    assert.equal(url.origin, 'https://b.example');
    assert.equal(url.searchParams.get('keep'), 'yes');
    assert.match(url.searchParams.get('_ouro_refresh'), /^\d+$/);
    assert.equal(url.searchParams.get('_ouro_reason'), 'sha-change');
    assert.equal(url.hash, '#main');
    layers.destroy();

    const boot = fakeWin({ href: url.href, state: win.history.state, length: 4, session: Object.fromEntries(win.sessionStorage.map) });
    const visit = captureVisit(boot), place = visitPlace(visit, PLACES);
    clearReloadParams(boot);
    assert.equal(boot.location.href, 'https://b.example/?keep=yes#main');
    assert.deepEqual(boot.history.state, state, 'consuming the hints must keep the layer entry state');
    assert.equal(goHome(visit, place, { win: boot }), true);
    assert.deepEqual(boot.calls.at(-1), ['go', -2], 'one step would reach the guest arrival instead of Home');

    const reopened = createLayerStack({ win: boot, doc: boot.document });
    reopened.push({ id: 'project', modal: false, focus: false });
    await Promise.resolve();
    assert.equal(goHome(visit, place, { win: boot }), true);
    assert.deepEqual(boot.calls.at(-1), ['go', -3], 'a newly opened layer stands above the restored entry');
    reopened.destroy();
});

test('a reload that loses its entry state keeps the visit only from the handoff that same entry left', () => {
    const KEY = 'ouroboros.peer-departure';
    const win = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1&kept=1#main', state: { kept: 1 }, length: 4, listen: true });
    captureVisit(win);
    win.history.state = { ...win.history.state, ouroLayers: 1 }; // an open Project's entry (layers.js)
    win.fire('pagehide');
    const left = JSON.parse(win.sessionStorage.getItem(KEY));
    assert.deepEqual(left, { link: 'link-1', next: '/?kept=1&_ouro_visit=link-1#main', back: 2 }, 'its link, address and distance only');
    const session = () => Object.fromEntries(win.sessionStorage.map);
    // The reloaded document comes back without the entry's state (a redirect to sign-in drops it, and so may an engine).
    const reloaded = fakeWin({ href: 'https://b.example/?kept=1&_ouro_refresh=7#main', length: 4, session: session(), navType: 'reload' });
    const visit = captureVisit(reloaded);
    assert.equal(visit?.link, 'link-1');
    assert.deepEqual(reloaded.history.state, { ouroPeerArrival: 'link-1', ouroPeerBack: 2 }, 'the entry is marked again with its own distance');
    assert.equal(reloaded.sessionStorage.getItem(KEY), null, 'the next page takes the handoff at once');
    assert.equal(goHome(visit, null, { win: reloaded }), true);
    assert.deepEqual(reloaded.calls.at(-1), ['go', -2]);
    // Another entry, address or visit never inherits it: the clean page stays an ordinary one.
    for (const [why, options] of [
        ['a new entry', { navType: 'navigate' }],
        ['a traversal to another entry', { navType: 'back_forward' }],
        ['another address', { navType: 'reload', href: 'https://b.example/?kept=2#main' }],
        ['another visit', { navType: 'reload', session: { ...session(), 'ouroboros.peer-visit': JSON.stringify({ link: 'link-2', back: 1 }) } }],
    ]) {
        const other = fakeWin({ href: 'https://b.example/?kept=1#main', length: 4, session: session(), ...options });
        assert.equal(captureVisit(other), null, why);
        assert.equal(other.sessionStorage.getItem('ouroboros.peer-visit'), null, why);
        assert.equal(other.sessionStorage.getItem(KEY), null, why);
    }
    const short = fakeWin({ href: 'https://b.example/?kept=1#main', length: 2, session: session(), navType: 'reload' });
    const kept = captureVisit(short);
    assert.equal(homeRoute(kept, null, { win: short }), '', 'a distance this tab cannot hold is no way back');
    // A marked arrival takes its own way back; a page restored from the back/forward cache takes its handoff back.
    const arrival = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', length: 3, session: session(), navType: 'reload', listen: true });
    assert.equal(captureVisit(arrival).back, 1);
    assert.equal(arrival.sessionStorage.getItem(KEY), null);
    arrival.fire('pagehide', { persisted: true });
    assert.equal(JSON.parse(arrival.sessionStorage.getItem(KEY)).back, 1);
    arrival.fire('pageshow', { persisted: true });
    assert.equal(arrival.sessionStorage.getItem(KEY), null);
    // Outside a visit a page leaves nothing behind.
    const plain = fakeWin({ href: 'https://b.example/', listen: true, session: { [KEY]: JSON.stringify(left) } });
    assert.equal(captureVisit(plain), null);
    plain.fire('pagehide');
    assert.equal(plain.sessionStorage.getItem(KEY), null);
});

test('refresh keeps the old replacement outside a marked visit or when entry state cannot be preserved', (t) => {
    const before = globalThis.window;
    t.after(() => { globalThis.window = before; });
    const peer = { href: 'https://b.example/?_ouro_visit=link-1' };
    for (const [input, reason, write] of [
        [{}, 'sha-change', 'ordinary page'],
        [peer, 'profile-change', 'new data profile'],
        [{ ...peer, entries: ['arrival'] }, 'sha-change', 'Navigation API'],
        [peer, 'sha-change', 'unavailable replaceState'],
        [peer, 'sha-change', 'refused replaceState'],
    ]) {
        const win = globalThis.window = fakeWin(input);
        captureVisit(win);
        if (write === 'unavailable replaceState') delete win.history.replaceState;
        if (write === 'refused replaceState') win.history.replaceState = () => { throw new Error('unwritable entry'); };
        const count = win.calls.length;
        new WS('ws://unused')._refreshWindow(reason);
        assert.deepEqual(win.calls.slice(count), [['replaceDocument', win.location.href]], write);
        assert.equal(new URL(win.location.href).searchParams.get('_ouro_reason'), reason, write);
        assert.equal(win.history.state, null, write);
        if (write !== 'Navigation API') assert.equal(captureVisit(win), null, write);
    }
});

test('with the Navigation API the way back counts this site\'s run of entries, and only from where it began', () => {
    // Straight from the face, then a layer's entry above the arrival: two back.
    const straight = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', entries: ['k-arrival'], index: 0, length: 6 });
    const visit = captureVisit(straight);
    assert.equal(visit.back, 1);
    straight.navigation = { entries: () => [{ key: 'k-arrival' }, { key: 'k-layer' }], currentEntry: { key: 'k-layer', index: 1 } };
    straight.history.state = { ...straight.history.state, ouroLayers: 1 };
    goHome(visit, visitPlace(visit, PLACES), { win: straight });
    assert.deepEqual(straight.calls.at(-1), ['go', -2]);
    // Past a native sign-in: the form and a wrong password's page before the arrival; the visit's own sign-in replaced
    // its form with the arrival, one back.
    const signedIn = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', referrer: 'https://b.example/auth/login',
        entries: ['k-form', 'k-wrong', 'k-arrival'], index: 2, length: 9,
        session: { 'ouroboros.peer-sign-in': JSON.stringify({ link: 'link-1' }) } });
    assert.equal(captureVisit(signedIn).back, 3);
    assert.equal(captureVisit(fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', referrer: 'https://b.example/?_ouro_visit=link-1',
        entries: ['k-arrival'], index: 0, session: { 'ouroboros.peer-sign-in': JSON.stringify({ link: 'link-1' }) } })).back, 1);
    // A typed address after this site's own pages, or a link from a third site, knows no way back.
    assert.equal(captureVisit(fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', entries: ['k-old', 'k-new'], index: 1 })).back, 0);
    assert.equal(captureVisit(fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', referrer: 'https://elsewhere.example/',
        entries: ['k'], index: 0 })).back, 0);
    // The run no longer begins where it began (its first entries dropped): no history way, never an overshoot.
    const shifted = fakeWin({ href: 'https://b.example/', session: { 'ouroboros.peer-visit': JSON.stringify({ link: 'link-1', back: 3, key: 'k-arrival' }) },
        entries: ['k-arrival', 'k-later'], index: 1 });
    const kept = captureVisit(shifted);
    assert.equal(homeRoute(kept, visitPlace(kept, PLACES), { win: shifted }), '');
    // Left behind (its key gone from the run): the visit ends.
    const left = fakeWin({ href: 'https://b.example/', session: { 'ouroboros.peer-visit': JSON.stringify({ link: 'link-1', back: 1, key: 'k-arrival' }) },
        entries: ['k-new'], index: 0 });
    assert.equal(captureVisit(left), null);
});

test('without the Navigation API the built-in sign-in\'s mark says it gave its entry to the page: Home is one back', () => {
    const mark = (link = 'link-1') => ({ 'ouroboros.peer-sign-in': JSON.stringify({ link }) });
    const win = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', referrer: 'https://b.example/?_ouro_visit=link-1', length: 50, session: mark() });
    const visit = captureVisit(win);
    assert.equal(visit.back, 1, 'nothing counted: a full tab says the same');
    assert.equal(win.sessionStorage.getItem('ouroboros.peer-sign-in'), null, 'the mark is taken once');
    assert.equal(goHome(visit, visitPlace(visit, PLACES), { win }), true);
    assert.deepEqual(win.calls.at(-1), ['go', -1]);
    for (const [session, why] of [[mark('link-2'), 'another visit\'s mark'], [{}, 'no mark: a native sign-in is not counted']]) {
        const other = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', referrer: 'https://b.example/auth/login', length: 7, session });
        const visit = captureVisit(other);
        assert.equal(visit.back, 0, why);
        assert.equal(homeRoute(visit, visitPlace(visit, PLACES), { win: other }), '', why);
    }
    // A boot without a visit still takes a mark it finds, so a later visit never reads a stale one.
    const plain = fakeWin({ href: 'https://b.example/', session: mark() });
    assert.equal(captureVisit(plain), null);
    assert.equal(plain.sessionStorage.getItem('ouroboros.peer-sign-in'), null);
});

test('with no history way back, Home takes the address saved here; the desktop app\'s guest goes home through the app', () => {
    const local = { 'ouroboros.peer-ui.v1': JSON.stringify({ [`${SCOPE}\u001flink-1`]: { peer: 'install-velm', origin: 'https://a.example' } }) };
    const win = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', referrer: 'https://elsewhere.example/', local });
    const visit = captureVisit(win);
    assert.equal(homeRoute(visit, visitPlace(visit, PLACES), { win }), 'origin');
    goHome(visit, visitPlace(visit, PLACES), { win });
    assert.deepEqual(win.calls.at(-1), ['click', 'https://a.example/', 'noreferrer']);
    const guest = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1&_ouro_guest=1', pywebview: { api: {} } });
    const stay = captureVisit(guest);
    assert.equal(stay.guest, true);
    assert.equal(guest.location.search, '');
    assert.equal(homeRoute(stay, visitPlace(stay, PLACES), { win: guest }), 'app');
    goHome(stay, visitPlace(stay, PLACES), { win: guest });
    assert.deepEqual(guest.calls.at(-1), ['assign', 'https://b.example/?_ouro_home=1']);
    assert.equal(visitPlace(stay, [placeOf({ code_check: 'pending' })]), null, 'only a link confirmed here names the way home');
    assert.equal(goHome(stay, null, { win: guest }), true, 'a native guest can always go Back');
    assert.deepEqual(guest.calls.at(-1), ['assign', 'https://b.example/?_ouro_home=1']);
});

test('a marked visit in a fresh tab cannot go back; an unmarked typed address is not a visit', () => {
    for (const config of [{}, { entries: ['arrival'], index: 0 }]) {
        const win = fakeWin({ ...config, href: 'https://b.example/?_ouro_visit=link-1&return=https://not-our-home.example/', length: 1 });
        const visit = captureVisit(win);
        assert.equal(visit.back, 0);
        assert.equal(homeRoute(visit, visitPlace(visit, PLACES), { win }), '');
        assert.equal(goHome(visit, null, { win }), false, 'a query never supplies a destination');
    }
    const ordinary = fakeWin({ href: 'https://b.example/', length: 12 });
    assert.equal(captureVisit(ordinary), null);
    const arrived = fakeWin({ href: 'https://b.example/?_ouro_visit=link-1', length: 2 });
    assert.equal(goHome(captureVisit(arrived), null, { win: arrived }), true, 'normal marked history needs no reciprocal write');
    assert.deepEqual(arrived.calls.at(-1), ['go', -1]);
});
