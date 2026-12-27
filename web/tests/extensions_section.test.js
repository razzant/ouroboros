// Extensions (docs/DESIGN.md §10 "A section with pages"):
// Skills, MCP servers, Browse and Sources are the rows of one list, opened by the levels Settings opens its pages with
// (section_levels.js). The old Settings addresses of these pages lead here, with Back to the Settings page they were
// pressed on; a page's late read asks whether its own path is the one on screen; an explicit request overrides the page
// this device last left the section on.
import assert from 'node:assert/strict';
import test from 'node:test';

import { createExtensions, extensionsPageOf, installedAnswer, mcpServersAnswer } from '../modules/extensions.js';
import { applyPayload, flushMisses, setMissTransport } from '../modules/i18n.js';
import { refreshStatus } from '../modules/mcp_settings.js';
import { initSettings } from '../modules/settings.js';
import { homeAnswers, searchEntries, searchSettings } from '../modules/settings_home.js';
import { registerSettingsPage, settingsPageFor } from '../modules/settings_pages.js';
import { HOME_ROWS, rowById, rowsOf } from '../modules/settings_rows.js';
import { canLeavePage, capturePagePlace, createPageNavigation } from '../modules/page_navigation.js';
import { settle, Stub, world } from './helpers/settings_dom.js';

function memoryStorage(t) {
    const saved = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
    const store = new Map();
    Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
        getItem: (key) => (store.has(key) ? store.get(key) : null), setItem: (key, value) => store.set(key, String(value)) } });
    t.after(() => { if (saved) Object.defineProperty(globalThis, 'localStorage', saved); else delete globalThis.localStorage; });
    return store;
}

test('the addresses of Extensions\' pages, and the one door Settings keeps to it', () => {
    assert.deepEqual(['installed', 'tools', 'tools/slack', 'tools/new', 'skill', 'skill/telegram', 'skill-sources', 'browse', 'sources']
        .map(extensionsPageOf), ['installed', 'tools', 'tools', 'tools', 'installed', 'installed', 'sources', 'browse', 'sources']);
    for (const settings of ['', 'models', 'accounts', 'computer/advanced', 'toolsx', 'skills']) assert.equal(extensionsPageOf(settings), '', settings);
    // One door in Connections, found by the names its pages and the old Skills and Tools rows had.
    const door = HOME_ROWS.find((row) => row.to === 'page:skills');
    assert.equal(door.name, 'Extensions');
    assert.equal(HOME_ROWS.some((row) => row.to === 'tools'), false, 'Settings has no Tools page row');
    for (const words of ['Skills', 'Tools', 'MCP servers']) {
        assert.ok(searchSettings(words).some((hit) => hit.id === 'home:skills'), words);
    }
    // The global tool timeout is one row of Host computer › Advanced; the MCP wait stays with the servers.
    assert.equal(rowById('OUROBOROS_TOOL_TIMEOUT_SEC').page, 'computer/advanced');
    assert.equal(rowById('MCP_TOOL_TIMEOUT_SEC').page, 'tools');
    assert.equal(rowsOf('tools').some((row) => row.id === 'tools:door:skills'), false, 'Skills is the page beside it');
    // A row of a page of Extensions says where it lives now and is a door there.
    const entry = searchEntries({ forms: [] }).find((each) => each.id === 'MCP_ENABLED');
    assert.deepEqual([entry.to, entry.where], ['skills:tools', 'Extensions › MCP servers']);
    const folder = searchEntries({ forms: [] }).find((each) => each.id === 'OUROBOROS_SKILLS_REPO_PATH');
    assert.equal(folder.to, 'skills:skill-sources');
    const timeout = searchEntries({ forms: [] }).find((each) => each.id === 'OUROBOROS_TOOL_TIMEOUT_SEC');
    assert.equal(timeout.to, 'computer/advanced');
});

test('the rows\' answers say both kinds by their own names, and the owner\'s move', () => {
    assert.equal(installedAnswer({ installed: null }), null);
    assert.deepEqual(installedAnswer({ installed: 9, needs: 2 }), { text: '9 installed · 2 need you', owner: true });
    assert.deepEqual(installedAnswer({ installed: 4, needs: 0 }), { text: '4 installed', owner: false });
    const servers = [{ enabled: true, tool_count: 3 }, { enabled: true, tool_count: 0, sign_in: { state: 'sign_in_required' } }, { enabled: false }];
    assert.deepEqual(mcpServersAnswer({ enabled: true, servers }), { text: '2 of 3 on · 1 needs sign-in', owner: true });
    servers.push({ enabled: true, tool_count: 0 }, { enabled: true, tool_count: 0, code: 'MCP_CONFIG_ERROR' },
        { enabled: true, tool_count: 0, code: 'MCP_ID_AMBIGUOUS', configured_count: 2 });
    const tools = { enabled: true, servers };
    assert.deepEqual(mcpServersAnswer(tools), { text: '2 servers stopped · 3 of 7 on · 1 needs sign-in', owner: true });
    assert.deepEqual(homeAnswers({ tools })['page:skills'], { text: '2 servers stopped · 3 of 7 MCP servers on · 1 needs sign-in', owner: true });
    assert.deepEqual(mcpServersAnswer({ enabled: false, servers }), { text: 'Off', owner: false });
    assert.deepEqual(mcpServersAnswer(null), { text: 'Not checked', owner: false });
    // A failed listing and a call that got no answer are the owner's move, the one server named first: a row has two lines.
    const failed = { id: 'slack', name: 'Slack', enabled: true, tool_count: 11, last_error: 'HTTP 502', latest_attempt: { ok: false, error: 'HTTP 502' } };
    const silent = { id: 'docs', name: 'Docs', enabled: true, tool_count: 2, latest_call: { ok: false, code: 'MCP_TIMEOUT', at: '2026-12-20T10:00:00Z' } };
    const signedOut = { enabled: true, tool_count: 1, sign_in: { state: 'sign_in_required', reason: 'signed_out' } };
    assert.deepEqual(mcpServersAnswer({ enabled: true, servers: [failed, signedOut] }), { text: 'Stopped: Slack · 2 of 2 on', owner: true });
    assert.equal(homeAnswers({ tools: { enabled: true, servers: [failed] } })['page:skills'].text, 'Slack stopped · 1 of 1 MCP server on', 'the wider row of Settings');
    assert.deepEqual(mcpServersAnswer({ enabled: true, servers: [failed, silent, signedOut] }), { text: '2 servers stopped · 3 of 3 on', owner: true });
    // Signing out on purpose is no need, and a note on a list that did arrive is a fact no press mends.
    const noted = { enabled: true, tool_count: 3, last_error: 'MCP_SCHEMA_OPTIONAL_DROPPED: search', latest_attempt: { ok: true, error: '' } };
    assert.deepEqual(mcpServersAnswer({ enabled: true, servers: [noted, signedOut] }), { text: '2 of 2 on · 1 failing', owner: false });
});

// Real page-navigation and section owners; only the DOM, geometry and page data are fixtures. Browser tests
// exercise the same paths in app.js with real history, focus and the 40rem container query.
function sectionWorld(t, { wide = false, draft = false, realTools = false } = {}) {
    const store = memoryStorage(t), history = [];
    const base = world(t, { history: { pushState: () => history.push('push'), back: () => history.push('back') } });
    const { env, state, layers } = base;
    // A language test below leaves the overlay's translator standing for the process: in this fixture it finds no text.
    env.document.createTreeWalker = () => ({ nextNode: () => null });
    const previousObserver = Object.getOwnPropertyDescriptor(globalThis, 'ResizeObserver'), observers = [];
    globalThis.ResizeObserver = class {
        constructor(callback) { this.callback = callback; this.targets = new Set(); observers.push(this); }
        observe(target) { this.targets.add(target); }
        disconnect() { this.targets.clear(); }
    };
    t.after(() => { if (previousObserver) Object.defineProperty(globalThis, 'ResizeObserver', previousObserver); else delete globalThis.ResizeObserver; });
    const originals = new Map(['tools', 'skill'].map(path => [path, settingsPageFor(path)]));
    t.after(() => originals.forEach((value, path) => registerSettingsPage(path, value)));
    const bodies = new Map(), contexts = new Map(), mounted = [], gone = [], views = [];
    const fake = title => ({ title, mount(body, { path, ctx }) {
        mounted.push(path); bodies.set(path, body); contexts.set(path, ctx);
        body.innerHTML = '<input data-draft><button data-door>Accounts</button>';
        return { unsaved: () => draft && Boolean(body.querySelector('[data-draft]').value), unmount: () => gone.push(path) };
    } });
    if (!realTools) registerSettingsPage('tools', fake(path => path === 'tools' ? 'MCP servers' : path.split('/').at(-1)));
    registerSettingsPage('skill', fake('Skill form'));
    registerSettingsPage('test-accounts', fake('Accounts'));
    registerSettingsPage('test-voice', fake('Voice'));
    let settings, section;
    // commitPage is synchronous in app.js: the page on top, the returns (`turn`), then the page hears that it is shown.
    // Restore does not go through navigation or recapture an origin.
    const commitPage = (name, options = {}, turn = () => {}) => {
        const changing = state.activePage !== name;
        state.activePage = name;
        turn();
        if (changing) {
            env.window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: name, reveal: Boolean(options.reveal) } }));
        }
        options.enter?.();
    };
    env.document.querySelector = (selector) => {
        const layerMatch = selector.match(/^\[data-shell-back\]\[data-page-layer="([^"]+)"\]$/);
        if (layerMatch) {
            return env.document.body.querySelectorAll('[data-shell-back]')
                .find((node) => node.dataset?.pageLayer === layerMatch[1]) || null;
        }
        return env.document.body.querySelector(selector);
    };
    let lands = 0;
    const land = () => {
        lands += 1;
        for (const box of [section.page.querySelector('.skills-scroll'), section.page.querySelector('.section-rail'),
            ...section.page.querySelectorAll('.settings-page')]) {
            if (box) box.scrollTop = box.scrollLeft = 0;
        }
    };
    const beforeLeave = [];
    const setBeforePageLeave = (handler) => {
        if (typeof handler !== 'function') return () => {};
        beforeLeave.push(handler);
        return () => {
            const idx = beforeLeave.indexOf(handler);
            if (idx >= 0) beforeLeave.splice(idx, 1);
        };
    };
    const navigation = createPageNavigation({ layers, doc: env.document, page: () => state.activePage, canLeave: (key) => canLeavePage(key, state, beforeLeave), land,
        capture: opener => capturePagePlace({ state, navState: {}, settingsControls: settings, skillsControls: section, rooms: { settle() {} },
            doc: env.document, commitPage, restorePlaces: { capture: (_root, target) => () => target?.focus?.() } }, opener) });
    const showPage = (name, options = {}) => navigation.go(options.key || name, (turn) => commitPage(name, options, turn), options);
    // As with the real socket, both sections hear the same open event object, in registration order.
    const opens = new Set();
    const ws = { ...env.ws, on(type, fn) {
        if (type !== 'open') return env.ws.on(type, fn);
        opens.add(fn);
        return () => opens.delete(fn);
    } };
    const socketOpen = (previouslyConnected) => {
        const event = { previouslyConnected };
        opens.forEach((fn) => fn(event));
    };
    settings = initSettings({ state, layers, showPage, ws, setBeforePageLeave, openExtensions: (...args) => section.open(...args) });
    section = createExtensions({ ctx: { state, layers, showPage, ws, setBeforePageLeave, openSettings: settings.open },
        viewsHtml: '<div class="skills-scroll"><button data-view-link>Other view</button></div>',
        views: { show: view => views.push(view), hide: () => views.push('hidden') },
        facts: () => ({ installed: 3, needs: 1, sources: 2 }) });
    settings.page.getBoundingClientRect = () => ({ width: wide ? 1000 : 390 });
    section.page.getBoundingClientRect = () => ({ width: state.activePage === 'skills' ? (wide ? 1000 : 390) : 0 });
    for (const page of [settings.page, section.page]) {
        page.querySelector('.section-rail').getClientRects = () => wide || page.dataset.sectionView === 'home' ? [{}] : [];
    }
    const pulseResize = async () => { observers.forEach(observer => observer.callback()); await settle(); };
    const resize = async value => { wide = value; await pulseResize(); };
    const back = () => (state.activePage === 'skills' ? section.page : settings.page).querySelector('[data-shell-back]');
    const close = async method => {
        if (method === 'window') commitPage('chat');  // the window's own ×, Escape or a press outside (app.js leavePlace)
        else if (method === 'button') await back().fire('click', { detail: 1 });
        else if (method === 'history') env.window.dispatchEvent({ type: 'popstate' });
        else layers.back('escape');
        await settle();
    };
    const current = () => section.page.querySelectorAll('[data-extensions-open]')
        .filter(row => row.getAttribute('aria-current') === 'page').map(row => row.dataset.extensionsOpen);
    // destroy() takes the section's listeners off the globals it mounted with; the fixture's after hooks
    // run in registration order, so those globals may already be restored by then. Put the world's own
    // back for the teardown, as world() does for its pagehide (helpers/settings_dom.js).
    t.after(() => {
        navigation.destroy();
        const kept = { window: globalThis.window, document: globalThis.document };
        Object.assign(globalThis, { window: env.window, document: env.document });
        try { section.destroy(); } finally { Object.assign(globalThis, kept); }
    });
    return { ...base, store, history, settings, section, navigation, showPage, resize, pulseResize, close, back, current, bodies, contexts, mounted, gone, views, socketOpen, lands: () => lands };
}

test('old addresses and Settings search doors forward into Extensions without callback navigation', async t => {
    const w = sectionWorld(t);
    await w.settings.open('test-voice', { map: true }); await settle();
    for (const path of ['tools/slack', 'skill/example', 'skill-sources']) {
        assert.equal(await w.settings.open(path), true); await settle();
        assert.equal(w.state.activePage, 'skills');
        assert.equal(w.back().getAttribute('aria-label'), 'Back to Settings › Voice');
        await w.close('button');
        assert.equal(w.state.settingsPath, 'test-voice');
    }
    await w.settings.open('page:skills'); await settle();
    assert.equal(w.state.activePage, 'skills');
    assert.equal(w.back().getAttribute('aria-label'), 'Back to Settings › Voice');
});

test('return announces only the restored Settings level, including a return within Settings', async t => {
    const w = sectionWorld(t);
    await w.settings.open('test-voice', { map: true });
    await w.settings.open('tools/new');
    await w.settings.open('test-accounts');
    const paths = [];
    w.env.window.addEventListener('ouro:settings-page-shown', (e) => { if (e.detail.place === 'settings') paths.push(e.detail.path); });
    await w.close('escape');
    await w.close('escape');
    assert.deepEqual(paths, ['test-voice']);
    await w.settings.open('test-accounts');
    paths.length = 0;
    await w.close('escape');
    assert.deepEqual(paths, ['test-voice']);
});

test('local pages share levels, visibility and reading place; a sibling replaces the previous clean editor', async t => {
    const w = sectionWorld(t, { wide: true });
    await w.section.open('', { map: true }); await settle();
    assert.deepEqual(w.current(), ['installed']);
    assert.equal(w.back(), null);
    w.section.go('tools/slack'); await settle();
    assert.equal(w.contexts.get('tools/slack').onScreen('tools/slack'), true);
    assert.equal(w.contexts.get('tools').onScreen('tools'), false);
    assert.equal(w.back().getAttribute('aria-label'), 'Back to MCP servers');
    assert.equal(w.views.at(-1), 'hidden');
    w.section.go('tools/files'); await settle();
    assert.deepEqual(w.gone, ['tools/slack']);
    await w.close('button');
    assert.deepEqual(w.gone, ['tools/slack', 'tools/files']);
    assert.equal(w.contexts.get('tools').onScreen('tools'), true);
    assert.equal(w.back(), null);
    assert.equal(w.store.get('ouroboros.extensions.last-page'), 'tools');
    await w.section.open('browse', { map: true }); await settle();
    assert.deepEqual(w.current(), ['browse']);
    assert.equal(w.views.at(-1), 'browse');
    w.section.paintAnswers();
    const answer = id => w.section.page.querySelector(`[data-extensions-open="${id}"]`).querySelector('[data-extensions-answer]').textContent;
    assert.deepEqual([answer('installed'), answer('sources')], ['3 installed · 1 needs you', '2 connected']);
    await w.resize(false);
    await w.close('button');
    assert.equal(w.section.page.dataset.sectionView, 'home');
    assert.equal(w.back(), null);
});

for (const wide of [false, true]) for (const method of ['button', 'escape', 'history']) {
    test(`a live return survives ${wide ? 'wide to narrow' : 'narrow to wide'} landing (${method})`, async t => {
        const w = sectionWorld(t, { wide });
        await w.settings.open('test-voice', { map: true }); await settle();
        // An explicit blank landing chooses Skills even when it needs an asynchronous resize frame.
        await w.section.open(''); await settle();
        const jump = w.layers.returnPage().id;
        const changes = [];
        const off = w.layers.onChange(snapshot => changes.push(snapshot.ids));
        const pushes = w.history.filter(item => item === 'push').length;
        await w.resize(!wide);
        assert.equal(w.layers.page().id, jump);
        assert.equal(w.back().getAttribute('aria-label'), 'Back to Settings › Voice');
        assert.ok(changes.every(ids => ids.includes(jump)), 'resize cannot expose an empty stack');
        assert.equal(w.history.filter(item => item === 'push').length, pushes);
        off();
        await w.close(method);
        assert.equal(w.state.activePage, 'settings');
        assert.equal(w.state.settingsPath, 'test-voice');
        assert.equal(w.layers.returnPage(), null);
    });
}

test('a cold wide landing keeps its return; a later child closes before it and list choices keep it', async t => {
    const w = sectionWorld(t, { wide: true });
    await w.settings.open('test-voice', { map: true }); await settle();
    await w.section.open('tools'); await settle();
    const jump = w.layers.returnPage().id;
    assert.equal(w.layers.page().id, jump);
    w.section.go('tools/slack'); await settle();
    assert.notEqual(w.layers.page().id, jump, 'a child opened after landing goes above the return');
    await w.close('escape');
    assert.equal(w.state.activePage, 'skills');
    assert.equal(w.layers.page().id, jump);
    await w.section.page.querySelector('[data-extensions-rail]').fire('click', {
        target: w.section.page.querySelector('[data-extensions-open="browse"]') });
    assert.equal(w.layers.returnPage().id, jump, 'a section choice is not a map choice');
    await w.close('button');
    assert.equal(w.state.activePage, 'settings');
});

test('a remembered landing and an explicit page request have separate meanings', async t => {
    const w = sectionWorld(t, { wide: true });
    await w.section.open('tools', { map: true }); await settle();
    assert.equal(w.store.get('ouroboros.extensions.last-page'), 'tools');
    await w.showPage('chat', { map: true });
    await w.section.open('installed'); await settle();
    assert.deepEqual(w.current(), ['installed']);
    assert.equal(w.views.at(-1), 'installed');
    assert.deepEqual([w.back(), w.layers.returnPage()], [null, null], 'opened from a room it owes no way back: its window closes');
});

test('a failed passive MCP read clears the Extensions count and dot; only the newest request paints', async t => {
    const w = sectionWorld(t, { wide: true });
    const needed = { enabled: true, servers: [{ id: 'docs', enabled: true, tool_count: 0, sign_in: { state: 'sign_in_required' } }] };
    const reply = (body, status = 200) => ({ ok: status === 200, status, json: async () => body });
    w.env.routes.set('/api/mcp/status', () => reply(needed));
    await w.section.open('', { map: true }); await settle();
    const row = w.section.page.querySelector('[data-extensions-open="tools"]');
    const mark = row.querySelector('.extensions-mark');
    const view = () => [row.querySelector('[data-extensions-answer]').textContent, mark.dataset.hue, mark.hidden];
    assert.deepEqual(view(), ['1 of 1 on · 1 needs sign-in', 'owner', false]);

    let finishOld;
    const holdOld = () => {
        w.env.routes.set('/api/mcp/status', () => new Promise(resolve => { finishOld = resolve; }));
        return refreshStatus();
    };
    const before = w.env.calls.length;
    const oldSuccess = holdOld();
    w.env.routes.set('/api/mcp/status', () => reply({}, 503));
    await refreshStatus();
    assert.deepEqual(view(), ['Not checked', 'ink', true]);
    finishOld(reply(needed));
    await oldSuccess;
    assert.deepEqual(view(), ['Not checked', 'ink', true]);

    const oldFailure = holdOld();
    w.env.routes.set('/api/mcp/status', () => reply(needed));
    await refreshStatus();
    finishOld(reply({}, 503));
    await oldFailure;
    assert.deepEqual(view(), ['1 of 1 on · 1 needs sign-in', 'owner', false]);
    assert.deepEqual(w.env.calls.slice(before), Array(4).fill('/api/mcp/status'));
    assert.deepEqual(w.posts, []);
});

test('a room\'s button opens one MCP server\'s page from Main with its first step; it owes no way back, and the opening posts nothing', async t => {
    const w = sectionWorld(t, { realTools: true });
    const reply = (body) => ({ ok: true, status: 200, json: async () => body });
    w.env.routes.set('/api/settings', () => reply({ MCP_ENABLED: true,
        MCP_SERVERS: [{ id: 'notes', name: 'Notes', enabled: true, transport: 'streamable_http', url: 'https://mcp.example.test/notes' }] }));
    w.env.routes.set('/api/mcp/status', () => reply({ enabled: true, sdk_available: true, servers: [{ id: 'notes', enabled: true,
        tool_count: 0, sign_in_supported: true, sign_in: { state: 'sign_in_required', reason: 'expired' } }] }));
    const opener = w.env.document.createElement('a');  // the room's button (chat_media.js)
    w.env.document.body.appendChild(opener);
    opener.focus();
    assert.equal(w.state.activePage, 'chat');
    assert.equal(await w.section.open('tools/notes', { opener }), true);  // what skills.js does with `ouro:open-skills`
    await settle();
    assert.equal(w.state.activePage, 'skills');
    const card = w.section.page.querySelector('[data-mcp-card]');
    assert.equal(card?.dataset.entryId, 'notes');
    assert.equal(card.querySelectorAll('[data-mcp-sign-in-action]').find((node) => node.dataset.mcpSignInAction === 'begin')?.textContent, 'Sign in again');
    assert.equal(card.querySelector('[data-mcp-state]').textContent, 'Stopped · the sign-in expired', 'the page leads with the cause');
    assert.deepEqual([w.back().getAttribute('aria-label'), w.layers.returnPage()], ['Back to MCP servers', null], 'its own level; closing the window is the way back');
    assert.deepEqual(w.posts, []);
    assert.deepEqual(w.env.calls.filter((url) => ['/api/mcp/sign-in', '/api/mcp/refresh', '/api/mcp/test'].includes(url)), []);
    await w.close('window');
    // A previous answer still says Sign in. Neither it nor a flight that began before the press may offer that step.
    const requests = [];
    w.env.routes.set('/api/mcp/status', (_url, init) => new Promise(resolve => requests.push({ resolve, signal: init.signal })));
    const old = refreshStatus();
    await w.section.open('tools/notes', { opener });
    await settle();
    assert.equal(requests.length, 2);
    const visible = () => w.section.page.querySelector('[data-mcp-card]')?.querySelectorAll('[data-mcp-sign-in-action]')
        .some(button => !button.hidden && !button.closest('[data-mcp-sign-in]')?.hidden);
    assert.equal(visible(), false);
    requests[0].resolve(reply({ enabled: true, servers: [] }));
    await old; await settle();
    assert.equal(visible(), false);
    requests[1].resolve(reply({ enabled: true, sdk_available: true, servers: [{ id: 'notes', enabled: true,
        tool_count: 3, sign_in_supported: true, sign_in: { state: 'signed_in' } }] }));
    await settle();
    assert.equal(visible(), true);
    assert.equal(w.section.page.querySelector('[data-mcp-card]').querySelector('[data-mcp-sign-in-action]').textContent, 'Sign in again');
    assert.deepEqual(w.posts, []);
});

test('passive MCP mounts and reconnects share a fresh status request, never a pre-reconnect flight', async t => {
    const w = sectionWorld(t, { wide: true, realTools: true });
    const requests = [];
    const reply = (body) => ({ ok: true, status: 200, json: async () => body });
    const status = (needsSignIn) => ({ enabled: true, sdk_available: true, servers: [{ id: 'fixture', enabled: true, tool_count: 0,
        ...(needsSignIn ? { sign_in: { state: 'sign_in_required' } } : {}) }] });
    w.env.routes.set('/api/settings', () => reply({ MCP_ENABLED: true,
        MCP_SERVERS: [{ id: 'fixture', name: 'Fixture', enabled: true, url: 'https://example.test/mcp' }] }));
    w.env.routes.set('/api/mcp/status', (_url, init) => new Promise(resolve => requests.push({ resolve, signal: init.signal })));
    const row = w.section.page.querySelector('[data-extensions-open="tools"]');
    const answer = () => row.querySelector('[data-extensions-answer]').textContent;

    await w.section.open('tools/fixture', { map: true });
    await settle();
    assert.equal(requests.length, 1, 'Extensions, MCP list, editor and shown signal coalesce');
    w.socketOpen(false);
    assert.equal(requests.length, 1, 'the first open is not a reconnect');
    w.socketOpen(true);
    await settle();
    assert.equal(requests.length, 2, 'one post-reconnect GET while the earlier one is still unanswered');
    assert.equal(requests[0].signal.aborted, true);
    requests[1].resolve(reply(status(false)));
    await settle();
    assert.equal(answer(), '1 of 1 on');
    requests[0].resolve(reply(status(true)));  // simulate an earlier transport whose reply arrives despite abort
    await settle();
    assert.equal(answer(), '1 of 1 on');

    await w.settings.open('', { map: true });
    await settle();
    assert.equal(requests.length, 3);
    w.socketOpen(true);
    await settle();
    assert.equal(requests.length, 4, 'the Settings list also needs a post-reconnect read, and the hidden section adds none');
    assert.equal(requests[2].signal.aborted, true);
    requests[3].resolve(reply(status(true)));
    requests[2].resolve(reply(status(false)));
    await settle();
    assert.ok(w.settings.page.querySelector('[data-needs="mcp-server"]'));

    await w.section.open('tools', { map: true });
    await settle();
    assert.equal(requests.length, 5);
    await w.showPage('chat', { map: true });
    w.socketOpen(true);
    assert.equal(requests.length, 5, 'no GET starts with both sections away');
    assert.equal(requests[4].signal.aborted, true);
    await w.section.open('tools', { map: true });
    await settle();
    assert.equal(requests.length, 6, 'return does not join a request predating an off-screen reconnect');
    requests[5].resolve(reply(status(false)));
    requests[4].resolve(reply(status(true)));
    await settle();
    assert.equal(answer(), '1 of 1 on');
    assert.deepEqual(w.posts, []);
});

test('the MCP card reached from Main keeps its visit across a socket reopen and a hidden provider reply, then forgets it as the window closes', async t => {
    const w = sectionWorld(t, { realTools: true }), { document, routes, window } = w.env;
    const reply = body => ({ ok: true, status: 200, json: async () => body });
    const url = 'https://provider.example.test/authorize', redirect_uri = 'https://ouroboros.example.test/return';
    const sent = [], opened = [];
    window.open = address => opened.push(address);
    let begun = false, reads = 0, finishBegin;
    routes.set('/api/settings', () => reply({ MCP_ENABLED: true, _meta: { tokens: { MCP_SERVERS: 'fixture@1' } },
        MCP_SERVERS: [{ id: 'fixture', name: 'Fixture', enabled: true, url: 'https://example.test/mcp' }] }));
    routes.set('/api/mcp/status', () => {
        reads++;
        return reply({ enabled: true, sdk_available: true, server_list_token: 'fixture@1', servers: [{ id: 'fixture', enabled: true,
            sign_in_supported: true, tool_count: 0, sign_in: { state: 'sign_in_required', pending: begun } }] });
    });
    routes.set('/api/mcp/refresh', () => { sent.push('refresh'); return reply({ ok: true, complete: true, published: true, tool_count: 0 }); });
    routes.set('/api/mcp/sign-in', () => {
        sent.push('sign-in');
        return sent.length === 2 ? reply({ ok: false, reason: 'no_self_registration', redirect_uri })
            : new Promise(resolve => { finishBegin = () => { begun = true; resolve(reply({ ok: true, url })); }; });
    });
    await w.section.open('tools/fixture');
    await settle();
    const find = selector => w.section.page.querySelector(selector);
    const slot = () => find('[data-mcp-sign-in]');
    const begin = () => { const button = find('[data-mcp-sign-in-action="begin"]'); return button.fire('click', { target: button }); };
    const listed = () => find('[data-mcp-refresh-result]').textContent;
    const signIn = () => find('[data-mcp-sign-in-result="begin"]').textContent;
    const register = () => find('[data-mcp-sign-in-register]');
    await find('[data-mcp-refresh]').fire('click');
    await begin(); await settle();
    const before = reads;
    w.socketOpen(true);
    await settle();
    assert.ok(reads > before, 'the reconnect still reads');
    assert.equal(listed(), 'Listed again. 0 tools discovered. No tool was called.');
    assert.match(signIn(), /^Register an app with this provider/);
    assert.equal(register().querySelector('code').textContent, redirect_uri);

    await begin(); await settle();
    assert.ok(finishBegin, 'the second Begin is waiting for its provider reply');
    document.hidden = true;
    document.dispatchEvent({ type: 'visibilitychange' });
    finishBegin(); await settle();
    assert.deepEqual(opened, [], 'no provider is opened over a hidden tab');
    document.hidden = false;
    document.dispatchEvent({ type: 'visibilitychange' });
    await settle();
    assert.match(signIn(), /^Finish signing in with the provider/);
    assert.equal(slot().querySelector('[data-mcp-sign-in-link]').getAttribute('href'), url);
    assert.match(listed(), /^Listed again/);

    await w.close('window');
    await w.section.open('tools/fixture'); await settle();
    assert.deepEqual([signIn(), listed()], ['', '']);
    assert.deepEqual(sent, ['refresh', 'sign-in', 'sign-in'], 'the three gestures are the only POSTs');
});

test('an MCP sign-in answered after its window closed opens no provider; its card opened again has the link to that same sign-in', async t => {
    const w = sectionWorld(t, { realTools: true }), { routes, window } = w.env;
    const reply = body => ({ ok: true, status: 200, json: async () => body });
    const url = 'https://provider.example.test/authorize', sent = [], opened = [];
    window.open = address => opened.push(address);
    let begun = false, finishBegin;
    routes.set('/api/settings', () => reply({ MCP_ENABLED: true, _meta: { tokens: { MCP_SERVERS: 'fixture@1' } },
        MCP_SERVERS: [{ id: 'fixture', name: 'Fixture', enabled: true, url: 'https://example.test/mcp' }] }));
    routes.set('/api/mcp/status', () => reply({ enabled: true, sdk_available: true, server_list_token: 'fixture@1', servers: [{ id: 'fixture',
        enabled: true, sign_in_supported: true, tool_count: 0, sign_in: { state: 'sign_in_required', pending: begun } }] }));
    routes.set('/api/mcp/sign-in', () => {
        sent.push('sign-in');
        return new Promise(resolve => { finishBegin = () => { begun = true; resolve(reply({ ok: true, url })); }; });
    });
    const find = selector => w.section.page.querySelector(selector);
    const press = target => find('[data-mcp-sign-in]').fire('click', { target, preventDefault() {} });
    await w.section.open('tools/fixture');
    await settle();
    await press(find('[data-mcp-sign-in-action="begin"]'));
    await settle();
    await w.close('window');
    finishBegin();
    await settle();
    assert.deepEqual(opened, [], 'nothing opens over the room the owner went back to');

    await w.section.open('tools/fixture');
    await settle();
    const link = find('[data-mcp-sign-in-link]');
    assert.deepEqual([link.getAttribute('href'), link.hidden, find('[data-mcp-sign-in-result="begin"]').textContent], [url, false, '']);
    await press(link);
    await settle();
    assert.deepEqual([opened, sent], [[url], ['sign-in']]);
});

test('the MCP list clears its own Contacting line after visiting a server, including when Begin answers later', async t => {
    const w = sectionWorld(t, { realTools: true });
    const reply = body => ({ ok: true, status: 200, json: async () => body });
    const fixture = { id: 'fixture', enabled: true, url: 'https://example.test/mcp' };
    w.env.routes.set('/api/settings', () => reply({ MCP_ENABLED: true, MCP_SERVERS: [fixture] }));
    w.env.routes.set('/api/mcp/status', () => reply({ enabled: true, sdk_available: true, servers: [{ ...fixture, tool_count: 0,
        sign_in_supported: true, sign_in: { state: 'sign_in_required' } }] }));
    let finish, posts = 0;
    w.env.routes.set('/api/mcp/sign-in', () => { posts++; return new Promise(resolve => { finish = resolve; }); });
    await w.section.open('tools'); await settle();
    const list = () => w.section.page.querySelector('[data-tools-add]').closest('.settings-page-body');
    const result = () => list().querySelector('[data-entry-result]').textContent;
    await list().fire('click', { target: list().querySelector('[data-entry-sign-in]') });
    await settle();
    try {
        assert.equal(result(), 'Contacting the provider...');
        w.section.go('tools/fixture'); await settle();
        await w.close('button');
        assert.equal(result(), '');
    } finally { finish?.(reply({ ok: false, reason: 'no_self_registration' })); await settle(); }
    assert.equal(result(), '');
    assert.equal(posts, 1);
});

for (const draft of [false, true]) for (const wide of [false, true]) {
    test(`S → Accounts → T restores the same ${draft ? 'draft' : 'clean'} S across 40rem (${wide})`, async t => {
        const w = sectionWorld(t, { wide, draft });
        await w.section.open('tools', { map: true }); await settle();
        const localOpener = w.bodies.get('tools').querySelector('[data-door]');
        w.section.go('tools/S', { opener: localOpener }); await settle();
        const original = w.bodies.get('tools/S'), opener = original.querySelector('[data-door]');
        original.querySelector('[data-draft]').value = draft ? 'kept words' : '';
        opener.focus();
        await w.settings.open('test-accounts'); await settle();
        const originJump = w.layers.returnPage().id;
        await w.settings.open('tools/T'); await settle();
        assert.equal(w.gone.includes('tools/S'), false, 'the origin owns its clean nodes while T occupies the same section');
        await w.resize(!wide);
        await w.close('escape');
        assert.equal(w.state.activePage, 'settings');
        assert.equal(w.layers.page().id, originJump);
        await w.close('button');
        assert.equal(w.state.activePage, 'skills');
        assert.equal(w.bodies.get('tools/S'), original, 'restoration does not mount a replacement form');
        assert.equal(w.mounted.filter(path => path === 'tools/S').length, 1);
        assert.equal(original.querySelector('[data-draft]').value, draft ? 'kept words' : '');
        assert.equal(w.env.document.activeElement, opener);
        assert.equal(w.layers.returnPage(), null);
        assert.equal(w.back().getAttribute('aria-label'), 'Back to MCP servers');
        await w.close('button');
        assert.equal(w.env.document.activeElement, localOpener, 'the restored level still owes its original local opener');
    });
    test(`map choice releases the held ${draft ? 'draft only after its save' : 'clean form'} (${wide})`, async t => {
        const w = sectionWorld(t, { wide, draft });
        await w.section.open('tools/S', { map: true }); await settle();
        const original = w.bodies.get('tools/S');
        original.querySelector('[data-draft]').value = draft ? 'kept words' : '';
        await w.settings.open('test-accounts'); await settle();
        await w.settings.open('tools/T'); await settle();
        await w.showPage('chat', { map: true }); await settle();
        assert.equal(w.layers.returnPage(), null);
        assert.equal(w.gone.includes('tools/S'), !draft, 'map releases a clean held form; unsaved words keep their existing policy');
        await w.section.open('tools/S', { map: true }); await settle();
        assert.equal(w.bodies.get('tools/S') === original, draft);
        if (draft) {
            original.querySelector('[data-draft]').value = ''; // the registered page reports its save
            w.section.go('tools/T'); await settle();
            assert.equal(w.gone.includes('tools/S'), true);
        }
    });
}

test('a pointer origin is captured before the asynchronous leave check, including WebKit event dispatch', async t => {
    const w = sectionWorld(t);
    await w.settings.open('test-voice', { map: true }); await settle();
    const button = w.bodies.get('test-voice').querySelector('[data-door]');
    const previousFocus = w.bodies.get('test-voice').querySelector('[data-draft]');
    previousFocus.focus();
    const click = { type: 'click', eventPhase: 1, detail: 1, target: button };
    w.env.document.dispatchEvent(click);
    const opened = w.settings.open('skill/example');
    click.eventPhase = 0;
    await opened; await settle();
    await w.close('button');
    assert.equal(w.env.document.activeElement, button);
    assert.equal(w.state.settingsPath, 'test-voice');
});

test('a link between Extensions views owes its own return; a rail row just replaces the page', async t => {
    const w = sectionWorld(t, { wide: true });
    await w.section.open('installed', { map: true }); await settle();
    const link = w.section.page.querySelector('[data-view-link]');
    await w.section.open('browse', { opener: link });
    assert.deepEqual(w.current(), ['browse']);
    assert.equal(w.back().getAttribute('aria-label'), 'Back to Extensions › Skills');
    await w.close('button');
    assert.deepEqual(w.current(), ['installed']);
    assert.equal(w.env.document.activeElement, link);
    await w.section.page.querySelector('[data-extensions-rail]').fire('click', {
        target: w.section.page.querySelector('[data-extensions-open="browse"]'),
    });
    assert.deepEqual(w.current(), ['browse']);
    assert.equal(w.layers.returnPage(), null);
});

test('a view left before its last scroll event came returns where it stood; a box shown at 0 after the section was away is no place', async t => {
    const w = sectionWorld(t, { wide: true });
    await w.section.open('browse', { map: true }); await settle();
    const shell = w.section.page.querySelector('.extensions-shell');
    const scroller = w.section.page.querySelector('.skills-scroll');
    const row = async (id) => {
        await w.section.page.querySelector('[data-extensions-rail]').fire('click', { target: w.section.page.querySelector(`[data-extensions-open="${id}"]`) });
        await settle();
    };
    scroller.scrollTop = 1684;
    await shell.fire('scroll', { target: scroller });
    // Moved on, and Sources chosen before the engine reported the move (its scroll event comes with the next frame).
    scroller.scrollTop = 2020;
    await row('sources');
    assert.deepEqual(w.current(), ['sources']);
    assert.equal(scroller.scrollTop, 0, 'Sources stands at its own place');
    await row('browse');
    assert.equal(scroller.scrollTop, 2020, 'Browse comes back where the reader left it, not where its last event said');

    // While the section is away WebKit shows the shared scroller at 0: arriving on another view does not keep that 0.
    await w.showPage('chat', { map: true }); await settle();
    scroller.scrollTop = 0;
    await w.section.open('sources', { map: true }); await settle();
    await row('browse');
    assert.equal(scroller.scrollTop, 2020, 'Browse keeps the place it was left at');
});

for (const wide of [false, true]) {
    test(`revisiting Extensions via Settings’ door preserves retained levels and keeps local Back over Settings (wide=${wide})`, async t => {
        const w = sectionWorld(t, { wide, draft: true });
        await w.section.open('tools', { map: true }); await settle();
        w.section.go('tools/slack'); await settle();
        const original = w.bodies.get('tools/slack');
        original.querySelector('[data-draft]').value = 'kept across revisit';
        const scroller = original.closest('.settings-page');
        scroller.scrollTop = 100;
        await w.section.page.querySelector('.extensions-shell').fire('scroll', { target: scroller });
        await w.pulseResize();
        // Scroll to 420 just before leaving (captured by offLeave before hide), then simulate delayed 0 scroll + resize while hidden.
        scroller.scrollTop = 420;
        await w.showPage('chat', { map: true }); await settle();

        await w.settings.open('', { map: true }); await settle();
        await settle();
        scroller.scrollTop = 0;
        await w.section.page.querySelector('.extensions-shell').fire('scroll', { target: scroller });
        await w.pulseResize();
        const landsBefore = w.lands();
        const doorRow = w.settings.page.querySelector('[data-settings-open="page:skills"]');
        assert.ok(doorRow, 'Settings renders the Extensions door row');
        doorRow.focus();
        const pointer = { type: 'click', target: doorRow, detail: 1, eventPhase: 1 };
        w.env.document.dispatchEvent(pointer);
        await w.settings.page.querySelector('.section-rail').fire('click', { target: doorRow });
        pointer.eventPhase = 0;
        await settle();

        assert.equal(w.state.activePage, 'skills');
        assert.equal(w.lands(), landsBefore, 'ordinary door revisit does not invoke land() and reset scroll');
        assert.equal(scroller.scrollTop, 420, 'revisit preserves editor scrollTop');
        assert.equal(w.env.document.activeElement !== w.back(), true, 'pointer revisit does not force focus onto Back');
        assert.equal(w.section.page.dataset.extensionsDepth, '2');
        assert.equal(w.bodies.get('tools/slack'), original, 'revisit through Settings’ door must not unmount retained editor');
        assert.equal(original.querySelector('[data-draft]').value, 'kept across revisit');
        assert.equal(w.back().getAttribute('aria-label'), 'Back to MCP servers');

        await w.close('button');
        assert.equal(w.state.activePage, 'skills');
        assert.deepEqual(w.current(), ['tools']);
        assert.equal(w.section.page.dataset.extensionsDepth, '1');
        if (!wide) {
            assert.equal(w.back().getAttribute('aria-label'), 'Back to Extensions');
            await w.close('button');
            assert.deepEqual(w.current(), []);
            assert.equal(w.section.page.dataset.extensionsDepth, '0');
            assert.equal(w.section.page.dataset.sectionView, 'home');
            assert.equal(w.back().getAttribute('aria-label'), 'Back to Settings');
            for (const id of ['browse', 'sources']) {
                assert.ok(w.section.page.querySelector(`[data-extensions-open="${id}"]`), `${id} is reachable from list`);
            }
            await w.section.page.querySelector('[data-extensions-rail]').fire('click', {
                target: w.section.page.querySelector('[data-extensions-open="browse"]') });
            assert.deepEqual(w.current(), ['browse']);
            assert.equal(w.back().getAttribute('aria-label'), 'Back to Extensions');
            await w.close('button');
            assert.equal(w.section.page.dataset.sectionView, 'home');
        }
        assert.equal(w.back().getAttribute('aria-label'), 'Back to Settings');

        await w.close('button');
        assert.equal(w.state.activePage, 'settings');
        assert.equal(w.env.document.activeElement === doorRow, true, 'Back from Extensions returns focus to Settings’ calling row');
        assert.equal(w.layers.returnPage(), null);

        // Imperative open('page:skills'), explicit empty request, and search result marker keep collapse/landing semantics.
        for (const kind of ['imperative', 'empty', 'search']) {
            await w.showPage('chat', { map: true }); await settle();
            await w.section.open('tools', { map: true }); await settle();
            w.section.go('tools/slack'); await settle();
            const slackScroller = w.bodies.get('tools/slack').closest('.settings-page');
            slackScroller.scrollTop = 420;
            await w.section.page.querySelector('.extensions-shell').fire('scroll', { target: slackScroller });
            const landsBefore = w.lands();
            if (kind === 'search') {
                await w.settings.open('', { map: true }); await settle();
                const search = w.settings.page.querySelector('#settings-search');
                search.value = 'Extensions';
                await search.fire('input');
                const hit = w.settings.page.querySelector('[data-settings-result="home:skills"]');
                assert.ok(hit, 'Settings search renders home:skills result');
                await w.settings.page.querySelector('.section-rail').fire('click', { target: hit });
                await settle();
            } else if (kind === 'imperative') {
                await w.settings.open('', { map: true }); await settle();
                await w.settings.open('page:skills'); await settle();
            } else {
                await w.section.open(''); await settle();
            }
            assert.deepEqual(w.current(), wide ? ['tools'] : []);
            assert.equal(w.section.page.dataset.extensionsDepth, wide ? '1' : '0');
            if (!wide) assert.equal(w.section.page.dataset.sectionView, 'home');
            if (kind !== 'empty') {
                assert.equal(w.lands(), landsBefore + 1, `${kind} still resets landing scroll via land()`);
            }
        }
    });

    test(`Enter on Settings’ door focuses the active layer’s Back instead of body (wide=${wide})`, async t => {
        const w = sectionWorld(t, { wide, draft: true });
        await w.section.open('tools', { map: true }); await settle();
        w.section.go('tools/slack'); await settle();
        const scroller = w.bodies.get('tools/slack').closest('.settings-page');
        scroller.scrollTop = 420;
        await w.section.page.querySelector('.extensions-shell').fire('scroll', { target: scroller });
        await w.settings.open('', { map: true }); await settle();

        const doorRow = w.settings.page.querySelector('[data-settings-open="page:skills"]');
        doorRow.focus();
        const keyPress = { type: 'click', target: doorRow, detail: 0, eventPhase: 1 };
        w.env.document.dispatchEvent(keyPress);
        await w.settings.page.querySelector('.section-rail').fire('click', { target: doorRow });
        keyPress.eventPhase = 0;
        await settle();

        assert.equal(w.back().getAttribute('aria-label'), 'Back to MCP servers');
        assert.equal(w.env.document.activeElement === w.back(), true, 'Enter focuses active header Back on retained editor');
        assert.equal(scroller.scrollTop, 420);

        await w.close('button');
        assert.deepEqual(w.current(), ['tools']);
        if (!wide) {
            await w.settings.open('', { map: true }); await settle();
            doorRow.focus();
            const narrowKey = { type: 'click', target: doorRow, detail: 0, eventPhase: 1 };
            w.env.document.dispatchEvent(narrowKey);
            await w.settings.page.querySelector('.section-rail').fire('click', { target: doorRow });
            narrowKey.eventPhase = 0;
            await settle();
            assert.equal(w.back().getAttribute('aria-label'), 'Back to Extensions');
            assert.equal(w.env.document.activeElement === w.back(), true, 'Enter focuses Back to Extensions on narrow 1st level');
            await w.close('button');
        }
        assert.equal(w.back().getAttribute('aria-label'), 'Back to Settings');
        await w.close('button');
        assert.equal(w.state.activePage, 'settings');
        assert.equal(w.env.document.activeElement === doorRow, true);
    });
}

// A level put aside with unsaved words stands outside the document while the language changes, where the overlay does not
// reach (an English switch restores `document.body` only): reopened, it says its fixed words in the language of now, as the
// same nodes with the same draft. The fixture walks no text, so the page's accessible name stands for the form's fixed words.
const LANGUAGES = {
    ru: { language: 'ru', revision: 1, entries: { 'Server form': { text: 'Форма сервера' } } },
    de: { language: 'de', revision: 1, entries: { 'Server form': { text: 'Serverformular' } } },
    en: { language: 'en', english: true, revision: 1, entries: {} },
};
// The overlay's own pass, with no `ouro:language-changed` for the other listeners of the world.
function say(name) {
    const kept = globalThis.window;
    globalThis.window = undefined;
    try { applyPayload(LANGUAGES[name]); } finally { globalThis.window = kept; }
}
for (const [leg, before, away, expected] of [
    ['English comes while it is away', 'ru', 'en', 'Server form'],
    ['another language comes while it is away', 'en', 'de', 'Serverformular'],
]) {
    test(`a form kept aside with unsaved words returns in the language of now, as the same nodes (${leg})`, async t => {
        const w = sectionWorld(t, { draft: true });
        w.env.document.documentElement = new Stub('html');
        setMissTransport(() => Promise.resolve(null));
        try {
            await w.section.open('tools', { map: true }); await settle();
            w.section.go('tools/slack'); await settle();
            const original = w.bodies.get('tools/slack'), page = original.closest('.settings-page');
            original.querySelector('[data-draft]').value = 'kept words';
            // A stub element does not say it is one: the overlay reads a root's own attributes only for an element.
            Object.assign(page, { nodeType: 1 });
            page.setAttribute('aria-label', 'Server form');
            const words = () => page.getAttribute('aria-label');
            say(before);
            const left = before === 'ru' ? 'Форма сервера' : 'Server form';
            assert.equal(words(), left, 'the page on screen is said by the overlay');
            await w.close('button');
            assert.equal(page.parentElement, null, 'put aside, outside the document');
            say(away);
            assert.equal(words(), left, 'the overlay does not reach a page outside the document');
            w.section.go('tools/slack'); await settle();
            assert.equal(page.parentElement !== null, true);
            assert.equal(words(), expected, 'back in the document it says its words in the language of now');
            assert.equal(w.bodies.get('tools/slack'), original, 'the form is not mounted again');
            assert.equal(w.mounted.filter(path => path === 'tools/slack').length, 1);
            assert.equal(w.gone.includes('tools/slack'), false);
            assert.equal(original.querySelector('[data-draft]').value, 'kept words');
        } finally { say('en'); await flushMisses(); }
    });
}

test('a page named after its server says that name as written in the head; a page of the section’s own keeps its label', async t => {
    const w = sectionWorld(t, { wide: true });
    const lead = () => w.section.page.querySelector('[data-extensions-lead-name]');
    await w.section.open('tools', { map: true }); await settle();
    assert.deepEqual([lead().textContent, lead().hasAttribute('data-i18n-authored')], ['MCP servers', false]);
    await w.section.open('tools/settings'); await settle();
    w.contexts.get('tools/settings').setLiteralTitle('Settings');
    assert.deepEqual([lead().textContent, lead().hasAttribute('data-i18n-authored')], ['Settings', true]);
});
