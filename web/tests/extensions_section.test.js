// Extensions, a page of Settings (docs/DESIGN.md §10 "A section with pages"): its rows lead to a service's page, Skills and
// Browse, its search to MCP servers and Sources, each a level over it. A fresh address stands on the pages it lies over, drawn
// unseen; a page opened from a page goes back to the control that was pressed. The skill pages stay mounted (settings.js
// `hold`), and their module hears which of them is on screen; a page's late read asks whether its own path is. What the sheet
// itself says is extensions_sheet.test.js.
import assert from 'node:assert/strict';
import test from 'node:test';

import { sayExtensions } from '../modules/service_facts.js';
import { applyPayload, flushMisses, setMissTransport } from '../modules/i18n.js';
import { openMcpImportDialog } from '../modules/mcp_import_dialog.js';
import { refreshStatus } from '../modules/mcp_settings.js';
import { initSettings } from '../modules/settings.js';
import { homeAnswers, searchSettings } from '../modules/settings_home.js';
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

test('Settings\' list has one row for Extensions, found by the names its pages and the old Skills and Tools rows had', () => {
    const row = HOME_ROWS.find((each) => each.to === 'extensions');
    assert.deepEqual([row.id, row.name, row.group], ['home:skills', 'Extensions', 'Connections']);
    assert.equal(HOME_ROWS.some((each) => ['tools', 'page:skills'].includes(each.to)), false, 'and no row or door beside it');
    for (const words of ['Skills', 'Tools', 'MCP servers']) {
        assert.ok(searchSettings(words).some((hit) => hit.id === 'home:skills'), words);
    }
    // The global tool timeout is one row of Host computer › Advanced; the MCP wait stays with the servers.
    assert.equal(rowById('OUROBOROS_TOOL_TIMEOUT_SEC').page, 'computer/advanced');
    assert.equal(rowById('MCP_TOOL_TIMEOUT_SEC').page, 'tools');
    assert.equal(rowsOf('tools').some((each) => each.id === 'tools:door:skills'), false, 'Skills is the page beside it');
});

test('the row of Extensions in Settings\' list names the server that stopped first, then counts, and says what is the owner\'s move', () => {
    const answer = (tools) => homeAnswers({ tools }).extensions;
    const servers = [{ enabled: true, tool_count: 3 }, { enabled: true, tool_count: 0, sign_in: { state: 'sign_in_required' } }, { enabled: false }];
    assert.deepEqual(answer({ enabled: true, servers }), { text: '2 of 3 MCP servers on · 1 needs sign-in', owner: true });
    servers.push({ enabled: true, tool_count: 0 }, { enabled: true, tool_count: 0, code: 'MCP_CONFIG_ERROR' },
        { enabled: true, tool_count: 0, code: 'MCP_ID_AMBIGUOUS', configured_count: 2 });
    assert.deepEqual(answer({ enabled: true, servers }), { text: '2 servers stopped · 3 of 7 MCP servers on · 1 needs sign-in', owner: true });
    // A failed listing and a call that got no answer are the owner's move, the one server named first: a row has two lines.
    const failed = { id: 'slack', name: 'Slack', enabled: true, tool_count: 11, last_error: 'HTTP 502', latest_attempt: { ok: false, error: 'HTTP 502' } };
    const silent = { id: 'docs', name: 'Docs', enabled: true, tool_count: 2, latest_call: { ok: false, code: 'MCP_TIMEOUT', at: '2026-12-20T10:00:00Z' } };
    const signedOut = { enabled: true, tool_count: 1, sign_in: { state: 'sign_in_required', reason: 'signed_out' } };
    assert.deepEqual(answer({ enabled: true, servers: [failed, signedOut] }), { text: 'Slack stopped · 2 of 2 MCP servers on', owner: true });
    assert.deepEqual(answer({ enabled: true, servers: [failed, silent, signedOut] }), { text: '2 servers stopped · 3 of 3 MCP servers on', owner: true });
    // Signing out on purpose is no need, and a note on a list that did arrive is a fact no press mends.
    const noted = { enabled: true, tool_count: 3, last_error: 'MCP_SCHEMA_OPTIONAL_DROPPED: search', latest_attempt: { ok: true, error: '' } };
    assert.deepEqual(answer({ enabled: true, servers: [noted, signedOut] }), { text: '2 of 2 MCP servers on · 1 failing', owner: false });
});

// The real page navigation and Settings; only the DOM, geometry, the skill pages and page data are fixtures. Browser tests
// exercise the same paths in app.js with real history, focus and the 40rem container query.
function settingsWorld(t, { wide = false, draft = false, realTools = false } = {}) {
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
    const bodies = new Map(), contexts = new Map(), mounted = [], gone = [], shows = [], says = [];
    const fake = title => ({ title, mount(body, { path, ctx }) {
        mounted.push(path); bodies.set(path, body); contexts.set(path, ctx);
        body.innerHTML = '<input data-draft><button data-door>Accounts</button>';
        return { unsaved: () => draft && Boolean(body.querySelector('[data-draft]').value), unmount: () => gone.push(path) };
    } });
    if (!realTools) registerSettingsPage('tools', fake(path => path === 'tools' ? 'MCP servers' : path.split('/').at(-1)));
    registerSettingsPage('skill', fake('Skill form'));
    registerSettingsPage('test-accounts', fake('Accounts'));
    registerSettingsPage('test-voice', fake('Voice'));
    let settings;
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
    const beforeLeave = [];
    const setBeforePageLeave = (handler) => { beforeLeave.push(handler); return () => beforeLeave.splice(beforeLeave.indexOf(handler), 1); };
    const navigation = createPageNavigation({ layers, doc: env.document, page: () => state.activePage, canLeave: (key) => canLeavePage(key, state, beforeLeave),
        capture: opener => capturePagePlace({ state, navState: {}, settingsControls: settings, rooms: { settle() {} },
            doc: env.document, commitPage, restorePlaces: { capture: (_root, target) => () => target?.focus?.() } }, opener) });
    const showPage = (name, options = {}) => navigation.go(options.key || name, (turn) => commitPage(name, options, turn), options);
    const opens = new Set();
    const ws = { ...env.ws, on(type, fn) {
        if (type !== 'open') return env.ws.on(type, fn);
        opens.add(fn);
        return () => opens.delete(fn);
    } };
    const socketOpen = (previouslyConnected) => opens.forEach((fn) => fn({ previouslyConnected }));
    settings = initSettings({ state, layers, showPage, ws, setBeforePageLeave });
    const skillPage = (name) => `<section class="settings-live-page" data-settings-page="extensions/${name}" tabindex="-1" hidden><div class="skills-scroll scroll-fade-y"><button data-link="${name}">Go on</button></div></section>`;
    const { go } = settings.hold({ pagesHtml: ['skills', 'browse', 'sources'].map(skillPage).join(''), actionsHtml: '<button id="skills-refresh">Refresh</button>',
        shows: path => shows.push(path), dispose: () => shows.push('disposed') });
    sayExtensions({ facts: () => ({ installed: 3, needs: 1, sources: 2 }), shown: () => shows.push('rows'), showSide() {} });
    t.after(() => sayExtensions({ facts: () => ({}), shown() {} }));
    env.window.addEventListener('ouro:settings-page-shown', ({ detail }) => says.push(detail.passive ? `${detail.path} again` : detail.path));
    const { page } = settings;
    page.getBoundingClientRect = () => ({ width: wide ? 1000 : 390 });
    page.querySelector('.section-rail').getClientRects = () => (wide || page.dataset.sectionView === 'home' ? [{}] : []);
    const pulseResize = async () => { observers.forEach(observer => observer.callback()); await settle(); };
    const resize = async value => { wide = value; await pulseResize(); };
    const back = () => page.querySelector('[data-shell-back]');
    const close = async method => {
        if (method === 'window') commitPage('chat');  // the window's own ×, Escape or a press outside (app.js leavePlace)
        else if (method === 'button') await back().fire('click', { detail: 1 });
        else if (method === 'history') env.window.dispatchEvent({ type: 'popstate' });
        else layers.back('escape');
        await settle();
    };
    /** The levels that stand, as a return to them would name the way; then the one on screen. */
    const stack = () => settings.capture().title;
    const drawn = () => ['.settings-page', '.settings-live-page'].flatMap((kind) => page.querySelectorAll(kind)).filter((el) => el.dataset.settingsPage);
    const onScreen = () => drawn().filter((el) => !el.hidden).map((el) => el.dataset.settingsPage);
    const press = async (root, node) => { await root.fire('click', { target: node }); await settle(); };
    const listRow = to => page.querySelectorAll('[data-settings-open]').find((row) => row.dataset.settingsOpen === to && !row.dataset.settingsResult);
    const listed = to => press(page.querySelector('.section-rail'), listRow(to));
    const row = path => page.querySelector(`[data-extensions-open="${path}"]`);
    const level = path => drawn().find((el) => el.dataset.settingsPage === path);
    const chosen = () => page.querySelectorAll('[data-settings-open]').filter((each) => each.getAttribute('aria-current') === 'page').map((each) => each.dataset.settingsOpen);
    t.after(() => navigation.destroy());
    return { ...base, store, history, settings, page, go, navigation, showPage, resize, pulseResize, close, back, bodies, contexts, mounted, gone, shows, says, socketOpen,
        stack, onScreen, listRow, listed, row, pressRow: path => press(level('extensions').querySelector('.settings-page-body'), row(path)), level, chosen,
        open: async (path, options) => { const opened = await settings.open(path, options); await settle(); return opened; },
        name: () => page.querySelector('[data-settings-lead-name]').textContent, goes: () => back()?.getAttribute('aria-label') ?? '' };
}

test('every address opens its page over the pages it lies over: they are drawn unseen, and only the page asked for is shown, said and focused', async t => {
    for (const [address, path, stack, back, shown] of [
        ['page:skills', 'extensions', 'Settings › Extensions', 'Back to Settings', ''],
        ['installed', 'extensions/skills', 'Settings › Extensions › Skills', 'Back to Extensions', 'extensions/skills'],
        ['skills:browse', 'extensions/browse', 'Settings › Extensions › Browse', 'Back to Extensions', 'extensions/browse'],
        ['sources', 'extensions/sources', 'Settings › Extensions › Sources', 'Back to Extensions', 'extensions/sources'],
        ['skills:tools', 'tools', 'Settings › Extensions › MCP servers', 'Back to Extensions', ''],
        ['tools/slack', 'tools/slack', 'Settings › Extensions › slack › slack', 'Back to slack', ''],
        ['skill', 'skill', 'Settings › Extensions › Skill form', 'Back to Extensions', ''],
        ['skill/telegram', 'skill/telegram', 'Settings › Extensions › Skills › Skill form', 'Back to Skills', ''],
        ['skill-sources', 'skill-sources', 'Settings › Extensions › Sources › Skill sources', 'Back to Sources', ''],
    ]) {
        await t.test(address, async sub => {
            const w = settingsWorld(sub);
            await w.open('test-voice', { map: true });
            w.says.length = w.shows.length = 0;
            w.env.document.activeElement = w.env.document.body;  // the page left is gone, and its focus with it
            // From outside, and from a page of Settings: one mapping, asked first by both.
            assert.equal(await w.open(address, { map: true }), true);
            assert.deepEqual([w.state.activePage, w.state.settingsPath, w.stack(), w.goes(), w.onScreen()], ['settings', path, stack, back, [path]]);
            assert.deepEqual([w.says.splice(0), w.shows.splice(0)], [[path], path === 'extensions' ? ['rows'] : shown ? [shown] : []], 'no page under it is said or shown');
            assert.equal(w.env.document.activeElement, w.level(path));
            // Back goes up one page at a time to the list; the list's row is Extensions' all the way.
            for (const way = stack.split(' › '); way.length > 1; way.pop()) {
                assert.equal(w.stack(), way.join(' › '));
                await w.close('button');
            }
            assert.deepEqual([w.state.settingsPath, w.back(), w.env.document.activeElement], ['', null, w.listRow('extensions')]);
            w.contexts.get('test-voice').openSettings(address);
            assert.equal(w.state.settingsPath, path, 'pressed on a page');
        });
    }
});

test('a door pressed on a page goes back to that page and to the control that was pressed, however deep, also where it leads to a page open under it', async t => {
    const w = settingsWorld(t, { wide: true });
    await w.open('test-voice', { map: true });
    await w.listed('extensions');
    assert.deepEqual([w.chosen(), w.goes()], [['extensions'], ''], 'the page stands beside the list');
    await w.pressRow('extensions/skills');
    assert.deepEqual([w.name(), w.goes(), w.shows.at(-1)], ['Skills', 'Back to Extensions', 'extensions/skills']);
    // A menu's item is gone by the time Back comes: its opener is asked then.
    const menu = w.level('extensions/skills').querySelector('[data-link]');
    w.go('test-accounts', { row: 'KEY', opener: () => menu });
    assert.deepEqual([w.stack(), w.goes(), w.shows.at(-1)], ['Settings › Extensions › Skills › Accounts', 'Back to Skills', '']);
    await w.close('button');
    assert.deepEqual([w.state.settingsPath, w.env.document.activeElement, w.shows.at(-1)], ['extensions/skills', menu, 'extensions/skills']);
    // Skills → Browse → a skill's form, back the same way; Browse leads to Skills, which lies under it too.
    w.go('browse', { opener: menu });
    const link = w.level('extensions/browse').querySelector('[data-link]');
    w.go('skill/telegram', { opener: link });
    assert.equal(w.stack(), 'Settings › Extensions › Skills › Browse › Skill form');
    await w.close('escape');
    assert.deepEqual([w.state.settingsPath, w.env.document.activeElement], ['extensions/browse', link]);
    w.go('extensions/skills', { opener: link });
    assert.deepEqual([w.stack(), w.onScreen(), w.shows.at(-1)],
        ['Settings › Extensions › Skills › Browse › Skills', ['extensions/skills'], 'extensions/skills']);
    w.go('extensions/skills', { opener: link });
    assert.equal(w.stack(), 'Settings › Extensions › Skills › Browse › Skills', 'the page on screen is not opened over itself');
    await w.close('button');
    assert.deepEqual([w.onScreen(), w.env.document.activeElement, w.shows.at(-1)], [['extensions/browse'], link, 'extensions/browse']);
    await w.close('escape');
    assert.deepEqual([w.stack(), w.onScreen(), w.env.document.activeElement, w.shows.at(-1)],
        ['Settings › Extensions › Skills', ['extensions/skills'], menu, 'extensions/skills']);
    // Reached from Extensions, Browse leads to a Skills page over it, and Back is Browse.
    await w.listed('extensions');
    assert.equal(w.stack(), 'Settings › Extensions', 'the chosen row returns to its page');
    await w.pressRow('extensions/browse');
    w.go('extensions/skills', { opener: link });
    assert.equal(w.goes(), 'Back to Browse');
    await w.close('escape');
    assert.deepEqual([w.state.settingsPath, w.env.document.activeElement], ['extensions/browse', link]);
    await w.close('button');
    assert.equal(w.env.document.activeElement, w.row('extensions/browse'), 'and the row that opened it');
});

test('a new server\'s page takes the place of its Add form; another page of Settings lies over a server', async t => {
    const w = settingsWorld(t, { wide: true });
    await w.open('tools', { map: true });
    const ctx = w.contexts.get('tools');
    ctx.openSettings('tools/+new'); await settle();
    assert.equal(w.goes(), 'Back to MCP servers');
    ctx.openSettings('tools/slack', { instead: true }); await settle();
    assert.deepEqual([w.stack(), w.gone], ['Settings › Extensions › MCP servers › slack', ['tools/+new']]);
    assert.deepEqual([ctx.onScreen('tools'), ctx.onScreen('tools/slack'), ctx.ownsRoute('tools/slack')], [false, true, true]);
    ctx.openSettings('test-accounts'); await settle();
    assert.equal(w.stack(), 'Settings › Extensions › MCP servers › slack › Accounts');
    ctx.openSettings('tools');  // a server removed, or its page's way to every server
    assert.deepEqual([w.stack(), w.gone.slice(1)], ['Settings › Extensions › MCP servers', ['test-accounts', 'tools/slack']]);
    assert.equal(ctx.onScreen('tools'), true);
});

test('the skill pages\' module hears which of them is on screen and nothing twice: covered, left, put away with the window, returned to; their actions stand over them alone', async t => {
    const w = settingsWorld(t);
    const actions = () => !w.page.querySelector('.settings-lead-actions').hidden;
    const heard = () => w.shows.splice(0);
    await w.open('extensions', { map: true });
    assert.deepEqual([heard(), actions()], [['rows'], false]);
    await w.pressRow('extensions/browse');
    assert.deepEqual([heard(), actions(), w.level('extensions/browse').hidden], [['extensions/browse'], true, false]);
    await w.pulseResize();
    w.env.window.dispatchEvent(new CustomEvent('ouro:language-changed'));
    assert.deepEqual(heard(), [], 'the same page, drawn again');
    w.go('skill-sources');
    assert.deepEqual([heard(), actions()], [[''], false]);
    await w.close('escape');
    assert.deepEqual([heard(), actions()], [['extensions/browse'], true]);
    await w.close('window');
    assert.deepEqual([heard(), actions()], [[''], true], 'the page folds away as it stood');
    await w.showPage('settings', { map: true }); await settle();
    assert.deepEqual([heard(), w.state.settingsPath], [['extensions/browse'], 'extensions/browse'], 'the icon opens Settings where it was left');
    await w.showPage('dashboard'); await settle();
    assert.deepEqual(heard(), ['']);
    await w.close('escape');
    assert.deepEqual(heard(), ['extensions/browse'], 'a jump\'s return');
    w.go('extensions/sources');
    assert.deepEqual(heard(), ['extensions/sources'], 'one of them over another');
    w.env.window.dispatchEvent({ type: 'pagehide', persisted: false });
    assert.equal(heard().at(-1), 'disposed');
});

test('a jump into Extensions returns where it was made, from another page of Settings too, and announces only the page returned to', async t => {
    const w = settingsWorld(t);
    await w.open('test-voice', { map: true });
    for (const path of ['tools/slack', 'skill/example', 'page:skills', 'browse']) {
        assert.equal(await w.open(path), true);
        assert.equal(w.goes(), 'Back to Settings › Voice');
        w.says.length = 0;
        await w.close('button');
        assert.deepEqual([w.state.settingsPath, w.says], ['test-voice', ['test-voice']]);
    }
    await w.open('tools/new');
    await w.open('test-accounts');
    w.says.length = 0;
    await w.close('escape');
    await w.close('escape');
    assert.deepEqual([w.says, w.layers.returnPage()], [['tools/new', 'test-voice'], null]);
});

for (const wide of [false, true]) for (const method of ['button', 'escape', 'history']) {
    test(`a jump's return survives ${wide ? 'wide to narrow' : 'narrow to wide'} (${method})`, async t => {
        const w = settingsWorld(t, { wide });
        await w.open('test-voice', { map: true });
        await w.open('extensions');
        const jump = w.layers.returnPage().id;
        const changes = [];
        const off = w.layers.onChange(snapshot => changes.push(snapshot.ids));
        const pushes = w.history.filter(item => item === 'push').length;
        await w.resize(!wide);
        assert.equal(w.layers.page().id, jump);
        assert.equal(w.goes(), 'Back to Settings › Voice');
        assert.ok(changes.every(ids => ids.includes(jump)), 'resize cannot expose an empty stack');
        assert.equal(w.history.filter(item => item === 'push').length, pushes);
        off();
        await w.close(method);
        assert.deepEqual([w.state.activePage, w.state.settingsPath, w.layers.returnPage()], ['settings', 'test-voice', null]);
    });
}

test('a page opened after a jump\'s landing closes before its return; the list\'s choices keep the return', async t => {
    const w = settingsWorld(t, { wide: true });
    await w.open('test-voice', { map: true });
    await w.open('tools');
    const jump = w.layers.returnPage().id;
    assert.equal(w.layers.page().id, jump, 'the pages under the landing lie under its return');
    w.contexts.get('tools').openSettings('tools/slack');
    assert.notEqual(w.layers.page().id, jump, 'a child opened after landing goes above the return');
    await w.close('escape');
    assert.deepEqual([w.state.settingsPath, w.layers.page().id], ['tools', jump]);
    await w.listed('extensions');
    assert.deepEqual([w.stack(), w.layers.returnPage().id], ['Settings › Extensions', jump], 'a choice in the list is not a map choice');
    await w.close('button');
    assert.equal(w.state.settingsPath, 'test-voice');
});

test('the icon opens Settings where it was left, Extensions and its unsaved words too; a reload remembers no page of Extensions', async t => {
    const w = settingsWorld(t, { wide: true, draft: true });
    await w.open('test-voice', { map: true });
    assert.equal(w.store.get('ouroboros.settings.last-page'), 'test-voice');
    await w.open('tools/slack', { map: true });
    w.bodies.get('tools/slack').querySelector('[data-draft]').value = 'kept words';
    await w.close('window');
    await w.showPage('settings', { map: true }); await settle();
    assert.deepEqual([w.stack(), w.goes(), w.mounted.filter(path => path === 'tools/slack').length], ['Settings › Extensions › slack › slack', 'Back to slack', 1]);
    assert.equal(w.bodies.get('tools/slack').querySelector('[data-draft]').value, 'kept words');
    for (const path of ['extensions', 'browse', 'tools', 'skill/telegram']) await w.open(path, { map: true });
    assert.deepEqual([...w.store], [['ouroboros.settings.last-page', 'test-voice']], 'neither they nor their list are stored');
    // Opened from a room it owes no way back: its window closes.
    await w.close('window');
    await w.open('installed');
    assert.deepEqual([w.state.settingsPath, w.goes(), w.layers.returnPage()], ['extensions/skills', 'Back to Extensions', null]);
});

test('the sheet of Extensions is repainted in place: a failed MCP read says so and offers no step, and only the newest request paints', async t => {
    const w = settingsWorld(t, { wide: true });
    const needed = { enabled: true, servers: [{ id: 'docs', enabled: true, tool_count: 0, sign_in: { state: 'sign_in_required' } }] };
    const reply = (body, status = 200) => ({ ok: status === 200, status, json: async () => body });
    w.env.routes.set('/api/settings', () => reply({ MCP_SERVERS: [{ id: 'docs', enabled: true, url: 'https://docs.example.test/mcp' }], _meta: {} }));
    w.env.routes.set('/api/mcp/status', () => reply(needed));
    await w.open('extensions', { map: true });
    const row = w.row('extensions/server/docs'), sheet = w.level('extensions');
    const view = () => [row === w.row('extensions/server/docs'), Boolean(sheet.querySelector('[data-connect]')), sheet.querySelector('[data-connections-note]').hidden];
    assert.deepEqual(view(), [true, true, true], 'its first sign-in is offered in its row');

    let finishOld;
    const holdOld = () => {
        w.env.routes.set('/api/mcp/status', () => new Promise(resolve => { finishOld = resolve; }));
        return refreshStatus();
    };
    const before = w.env.calls.length;
    const oldSuccess = holdOld();
    w.env.routes.set('/api/mcp/status', () => reply({}, 503));
    await refreshStatus();
    assert.deepEqual(view(), [true, false, false]);
    finishOld(reply(needed));
    await oldSuccess;
    assert.deepEqual(view(), [true, false, false]);

    const oldFailure = holdOld();
    w.env.routes.set('/api/mcp/status', () => reply(needed));
    await refreshStatus();
    finishOld(reply({}, 503));
    await oldFailure;
    assert.deepEqual(view(), [true, true, true]);
    assert.deepEqual(w.env.calls.slice(before), Array(4).fill('/api/mcp/status'));
    assert.deepEqual(w.posts, []);
});

test('a room\'s button opens one MCP server\'s page from Main with its first step; it owes no way back, and the opening posts nothing', async t => {
    const w = settingsWorld(t, { realTools: true });
    const reply = (body) => ({ ok: true, status: 200, json: async () => body });
    w.env.routes.set('/api/settings', () => reply({ MCP_ENABLED: true,
        MCP_SERVERS: [{ id: 'notes', name: 'Notes', enabled: true, transport: 'streamable_http', url: 'https://mcp.example.test/notes' }] }));
    w.env.routes.set('/api/mcp/status', () => reply({ enabled: true, sdk_available: true, servers: [{ id: 'notes', enabled: true,
        tool_count: 0, sign_in_supported: true, sign_in: { state: 'sign_in_required', reason: 'expired' } }] }));
    const opener = w.env.document.createElement('a');  // the room's button (chat_media.js)
    w.env.document.body.appendChild(opener);
    opener.focus();
    assert.equal(w.state.activePage, 'chat');
    assert.equal(await w.open('tools/notes', { opener }), true);  // what skills.js does with `ouro:open-skills`
    assert.deepEqual([w.state.activePage, w.state.settingsPath, w.name()], ['settings', 'tools/notes', 'Notes']);
    const card = w.page.querySelector('[data-mcp-card]');
    assert.equal(card?.dataset.entryId, 'notes');
    assert.equal(card.querySelectorAll('[data-mcp-sign-in-action]').find((node) => node.dataset.mcpSignInAction === 'begin')?.textContent, 'Sign in again');
    assert.equal(card.querySelector('[data-mcp-state]').textContent, 'Stopped · the sign-in expired', 'the page leads with the cause');
    assert.deepEqual([w.stack(), w.goes(), w.layers.returnPage()], ['Settings › Extensions › Notes › Notes', 'Back to Notes', null], 'its service\'s page lies under it; closing the window is the way back');
    assert.deepEqual(w.posts, []);
    assert.deepEqual(w.env.calls.filter((url) => ['/api/mcp/sign-in', '/api/mcp/refresh', '/api/mcp/test'].includes(url)), []);
    await w.close('window');
    // A previous answer still says Sign in. Neither it nor a flight that began before the press may offer that step.
    const requests = [];
    w.env.routes.set('/api/mcp/status', (_url, init) => new Promise(resolve => requests.push({ resolve, signal: init.signal })));
    const old = refreshStatus();
    await w.open('tools/notes', { opener });
    assert.equal(requests.length, 2);
    const visible = () => w.page.querySelector('[data-mcp-card]')?.querySelectorAll('[data-mcp-sign-in-action]')
        .some(button => !button.hidden && !button.closest('[data-mcp-sign-in]')?.hidden);
    assert.equal(visible(), false);
    requests[0].resolve(reply({ enabled: true, servers: [] }));
    await old; await settle();
    assert.equal(visible(), false);
    requests[1].resolve(reply({ enabled: true, sdk_available: true, servers: [{ id: 'notes', enabled: true,
        tool_count: 3, sign_in_supported: true, sign_in: { state: 'signed_in' } }] }));
    await settle();
    assert.equal(visible(), true);
    assert.equal(w.page.querySelector('[data-mcp-card]').querySelector('[data-mcp-sign-in-action]').textContent, 'Sign in again');
    assert.deepEqual(w.posts, []);
});

test('the list, the sheet of Extensions, a service\'s page and its server\'s share one fresh status request; never a pre-reconnect flight', async t => {
    const w = settingsWorld(t, { wide: true, realTools: true });
    const requests = [];
    const reply = (body) => ({ ok: true, status: 200, json: async () => body });
    const status = (needsSignIn) => ({ enabled: true, sdk_available: true, servers: [{ id: 'fixture', enabled: true, tool_count: 0,
        ...(needsSignIn ? { sign_in: { state: 'sign_in_required' } } : {}) }] });
    w.env.routes.set('/api/settings', () => reply({ MCP_ENABLED: true,
        MCP_SERVERS: [{ id: 'fixture', name: 'Fixture', enabled: true, url: 'https://example.test/mcp' }] }));
    w.env.routes.set('/api/mcp/status', (_url, init) => new Promise(resolve => requests.push({ resolve, signal: init.signal })));
    const answer = () => w.listRow('extensions').querySelector('.section-row-answer').textContent;

    await w.open('tools/fixture', { map: true });
    assert.equal(requests.length, 1, 'the list beside, the sheet and the service under the page, the editor and the shown signal coalesce');
    w.socketOpen(false);
    assert.equal(requests.length, 1, 'the first open is not a reconnect');
    w.socketOpen(true);
    await settle();
    assert.equal(requests.length, 2, 'one post-reconnect GET while the earlier one is still unanswered');
    assert.equal(requests[0].signal.aborted, true);
    requests[1].resolve(reply(status(false)));
    await settle();
    assert.match(answer(), /1 of 1 MCP server on$/);
    requests[0].resolve(reply(status(true)));  // simulate an earlier transport whose reply arrives despite abort
    await settle();
    assert.match(answer(), /1 of 1 MCP server on$/);

    await w.showPage('chat', { map: true });
    w.socketOpen(true);
    assert.equal(requests.length, 2, 'no GET starts with Settings away');
    await w.open('extensions', { map: true });
    assert.equal(requests.length, 3);
    await w.showPage('chat', { map: true });
    w.socketOpen(true);
    assert.equal(requests[2].signal.aborted, true);
    await w.open('extensions', { map: true });
    assert.equal(requests.length, 4, 'a return does not join a request predating an off-screen reconnect');
    requests[3].resolve(reply(status(true)));
    requests[2].resolve(reply(status(false)));
    await settle();
    assert.match(answer(), /1 of 1 MCP server on · 1 needs sign-in$/);
    assert.ok(w.page.querySelector('[data-needs="mcp-server"]'), 'and Ouroboros\'s card says so');
    assert.deepEqual(w.posts, []);
});

test('the MCP card reached from Main keeps its visit across a socket reopen and a hidden provider reply, then forgets it as the window closes', async t => {
    const w = settingsWorld(t, { realTools: true }), { document, routes, window } = w.env;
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
    await w.open('tools/fixture');
    const find = selector => w.page.querySelector(selector);
    const slot = () => find('[data-mcp-sign-in]');
    const begin = () => { const button = find('[data-mcp-sign-in-action="begin"]'); return button.fire('click', { target: button }); };
    const listed = () => find('[data-mcp-refresh-result]').textContent;
    const signIn = () => find('[data-mcp-sign-in-result="begin"]').textContent;
    const register = () => find('[data-mcp-sign-in-register]');
    await find('[data-mcp-refresh]').fire('click');
    await begin(); await settle();
    const before = reads;
    w.says.length = 0;
    w.socketOpen(true);
    await settle();
    assert.ok(reads > before, 'the reconnect still reads');
    assert.deepEqual(w.says, ['tools/fixture again'], 'the same visit, seen again');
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

    // Covered by another page and returned to, it is a visit of its own, as one after the window was closed.
    for (const away of [() => w.contexts.get('test-accounts') || w.open('test-accounts').then(() => w.close('button')), () => w.close('window').then(() => w.open('tools/fixture'))]) {
        await away(); await settle();
        assert.deepEqual([signIn(), listed()], ['', '']);
    }
    assert.deepEqual(sent, ['refresh', 'sign-in', 'sign-in'], 'the three gestures are the only POSTs');
});

test('an MCP sign-in answered after its window closed opens no provider; its card opened again has the link to that same sign-in', async t => {
    const w = settingsWorld(t, { realTools: true }), { routes, window } = w.env;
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
    const find = selector => w.page.querySelector(selector);
    const press = target => find('[data-mcp-sign-in]').fire('click', { target, preventDefault() {} });
    await w.open('tools/fixture');
    await press(find('[data-mcp-sign-in-action="begin"]'));
    await settle();
    await w.close('window');
    finishBegin();
    await settle();
    assert.deepEqual(opened, [], 'nothing opens over the room the owner went back to');

    await w.open('tools/fixture');
    const link = find('[data-mcp-sign-in-link]');
    assert.deepEqual([link.getAttribute('href'), link.hidden, find('[data-mcp-sign-in-result="begin"]').textContent], [url, false, '']);
    await press(link);
    await settle();
    assert.deepEqual([opened, sent], [[url], ['sign-in']]);
});

test('the MCP list clears its own Contacting line after visiting a server, including when Begin answers later', async t => {
    const w = settingsWorld(t, { realTools: true });
    const reply = body => ({ ok: true, status: 200, json: async () => body });
    const fixture = { id: 'fixture', enabled: true, url: 'https://example.test/mcp' };
    w.env.routes.set('/api/settings', () => reply({ MCP_ENABLED: true, MCP_SERVERS: [fixture] }));
    w.env.routes.set('/api/mcp/status', () => reply({ enabled: true, sdk_available: true, servers: [{ ...fixture, tool_count: 0,
        sign_in_supported: true, sign_in: { state: 'sign_in_required' } }] }));
    let finish, posts = 0;
    w.env.routes.set('/api/mcp/sign-in', () => { posts++; return new Promise(resolve => { finish = resolve; }); });
    await w.open('tools');
    const list = () => w.page.querySelector('[data-tools-add]').closest('.settings-page-body');
    const result = () => list().querySelector('[data-entry-result]').textContent;
    await list().fire('click', { target: list().querySelector('[data-entry-sign-in]') });
    await settle();
    try {
        assert.equal(result(), 'Contacting the provider...');
        await list().fire('click', { target: list().querySelector('[data-entry-open]') });
        await settle();
        assert.equal(w.goes(), 'Back to MCP servers');
        await w.close('button');
        assert.equal(result(), '');
    } finally { finish?.(reply({ ok: false, reason: 'no_self_registration' })); await settle(); }
    assert.equal(result(), '');
    assert.equal(posts, 1);
});

for (const [place, leave] of [['another page of Settings', w => w.open('test-voice')], ['another place', w => w.close('window')]]) {
    test(`the dialog that imports servers ends when its page is left for ${place}, and stays while the page is seen again`, async t => {
        const w = settingsWorld(t, { realTools: true });
        await w.open('tools', { map: true });
        let answer = 'open';
        void openMcpImportDialog({ draftServers: () => [], draftFreshness: () => '', onApply: () => 'applied' }).then((value) => { answer = value; });
        w.socketOpen(true);
        await settle();
        assert.equal(answer, 'open');
        await leave(w); await settle();
        assert.equal(answer, null);
    });
}

for (const draft of [false, true]) for (const wide of [false, true]) {
    test(`S → Accounts → T restores the same ${draft ? 'draft' : 'clean'} S across 40rem (${wide})`, async t => {
        const w = settingsWorld(t, { wide, draft });
        await w.open('tools', { map: true });
        const localOpener = w.bodies.get('tools').querySelector('[data-door]');
        w.contexts.get('tools').openSettings('tools/S', { opener: localOpener }); await settle();
        const original = w.bodies.get('tools/S'), opener = original.querySelector('[data-door]');
        original.querySelector('[data-draft]').value = draft ? 'kept words' : '';
        opener.focus();
        await w.open('test-accounts');
        const originJump = w.layers.returnPage().id;
        await w.open('tools/T');
        assert.equal(w.gone.includes('tools/S'), false, 'the origin owns its clean nodes while T occupies the same pane');
        await w.resize(!wide);
        await w.close('escape');
        assert.equal(w.state.settingsPath, 'test-accounts');
        assert.equal(w.layers.page().id, originJump);
        await w.close('button');
        assert.equal(w.state.settingsPath, 'tools/S');
        assert.equal(w.bodies.get('tools/S'), original, 'restoration does not mount a replacement form');
        assert.equal(w.mounted.filter(path => path === 'tools/S').length, 1);
        assert.equal(original.querySelector('[data-draft]').value, draft ? 'kept words' : '');
        assert.equal(w.env.document.activeElement, opener);
        assert.equal(w.layers.returnPage(), null);
        assert.equal(w.goes(), 'Back to MCP servers');
        await w.close('button');
        assert.equal(w.env.document.activeElement, localOpener, 'the restored level still owes its original local opener');
    });
    test(`map choice releases the held ${draft ? 'draft only after its save' : 'clean form'} (${wide})`, async t => {
        const w = settingsWorld(t, { wide, draft });
        await w.open('tools/S', { map: true });
        const original = w.bodies.get('tools/S');
        original.querySelector('[data-draft]').value = draft ? 'kept words' : '';
        await w.open('test-accounts');
        await w.open('tools/T');
        await w.showPage('chat', { map: true }); await settle();
        assert.equal(w.layers.returnPage(), null);
        assert.equal(w.gone.includes('tools/S'), !draft, 'map releases a clean held form; unsaved words keep their existing policy');
        await w.open('tools/S', { map: true });
        assert.equal(w.bodies.get('tools/S') === original, draft);
        if (draft) {
            original.querySelector('[data-draft]').value = ''; // the registered page reports its save
            await w.open('tools/T', { map: true });
            assert.equal(w.gone.includes('tools/S'), true);
        }
    });
}

test('a pointer origin is captured before the asynchronous leave check, including WebKit event dispatch', async t => {
    const w = settingsWorld(t);
    await w.open('test-voice', { map: true });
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

test('each skill page stands where it was left: its last scroll event not come yet, covered, closed, or put away with the window', async t => {
    const w = settingsWorld(t, { wide: true });
    const shell = w.page.querySelector('.settings-shell'), names = ['skills', 'browse', 'sources'];
    // As WebKit: a hidden box has no layout, reads 0, takes no scroll and starts at its top when it is shown again.
    const box = Object.fromEntries(names.map((name) => {
        const section = w.level(`extensions/${name}`), scroller = section.querySelector('.skills-scroll');
        const shown = () => !section.hidden && w.state.activePage === 'settings';
        let at = 0;
        scroller.getClientRects = () => (shown() ? [{}] : []);
        Object.defineProperty(scroller, 'scrollTop', { get: () => (shown() ? at : at = 0), set: (value) => { if (shown()) at = value; } });
        return [name, scroller];
    }));
    const forget = () => names.forEach((name) => box[name].scrollTop);
    await w.open('browse', { map: true });
    box.browse.scrollTop = 1684;
    await shell.fire('scroll', { target: box.browse });
    // Moved on, and another page chosen before the engine reported the move (its scroll event comes with the next frame).
    box.browse.scrollTop = 2020;
    w.go('extensions/sources');
    await shell.fire('scroll', { target: box.browse });  // the hidden box's own late event says nothing
    assert.equal(box.sources.scrollTop, 0, 'Sources stands at its own place');
    box.sources.scrollTop = 300;
    await w.close('escape');
    assert.equal(box.browse.scrollTop, 2020, 'Back returns where the reader left it, not where its last event said');
    box.browse.scrollTop = 2100;
    await w.close('escape');
    assert.equal(w.state.settingsPath, 'extensions');
    forget();
    await w.pressRow('extensions/browse');
    assert.equal(box.browse.scrollTop, 2100, 'closed and opened again');
    w.go('extensions/sources');
    assert.equal(box.sources.scrollTop, 300);
    // While the window is closed a box reads 0: opened on another page, that 0 is no place.
    await w.close('window');
    forget();
    await w.open('installed', { map: true });
    await w.open('browse', { map: true });
    assert.equal(box.browse.scrollTop, 2100, 'Browse keeps the place it was left at');
});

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
        const w = settingsWorld(t, { draft: true });
        w.env.document.documentElement = new Stub('html');
        setMissTransport(() => Promise.resolve(null));
        try {
            await w.open('tools', { map: true });
            const ctx = w.contexts.get('tools');
            ctx.openSettings('tools/slack'); await settle();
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
            ctx.openSettings('tools/slack'); await settle();
            assert.equal(page.parentElement !== null, true);
            assert.equal(words(), expected, 'back in the document it says its words in the language of now');
            assert.equal(w.bodies.get('tools/slack'), original, 'the form is not mounted again');
            assert.equal(w.mounted.filter(path => path === 'tools/slack').length, 1);
            assert.equal(w.gone.includes('tools/slack'), false);
            assert.equal(original.querySelector('[data-draft]').value, 'kept words');
        } finally { say('en'); await flushMisses(); }
    });
}

test('a page named after its server says that name as written in the head, and takes back its own words; a page of the product keeps its label', async t => {
    const w = settingsWorld(t, { wide: true });
    const lead = w.page.querySelector('[data-settings-lead-name]'), said = () => [lead.textContent, lead.hasAttribute('data-i18n-authored')];
    await w.open('tools', { map: true });
    assert.deepEqual(said(), ['MCP servers', false]);
    await w.open('tools/settings', { map: true });
    const ctx = w.contexts.get('tools/settings');
    ctx.setLiteralTitle('Settings');
    assert.deepEqual(said(), ['Settings', true]);
    ctx.setLiteralTitle(undefined);
    w.level('tools/settings').setAttribute('aria-label', 'as it was read before');
    ctx.refreshTitle('tools/settings');
    assert.deepEqual([said(), w.level('tools/settings').getAttribute('aria-label')], [['settings', false], 'settings']);
    ctx.refreshTitle('tools');
    assert.deepEqual(said(), ['settings', false], 'a late read of a page under it names nothing');
});

test('a page opened while the window itself has the focus gives it to its row on Back, not to the window', async t => {
    const w = settingsWorld(t);
    await w.open('');
    w.env.document.activeElement = w.page;
    await w.open('extensions', { map: true });
    await w.close('button');
    assert.deepEqual([w.state.settingsPath, w.env.document.activeElement], ['', w.listRow('extensions')]);
});

test('Back says the name the page under the open one learned late, as a person wrote it', async t => {
    const w = settingsWorld(t);
    const before = settingsPageFor('extensions/server/slack');
    t.after(() => registerSettingsPage('extensions/server', before));
    let under;
    registerSettingsPage('extensions/server', { title: (path) => path.split('/').at(-1), mount(_body, { ctx }) { under = ctx; } });
    await w.open('tools/slack', { map: true });
    assert.equal(w.goes(), 'Back to slack');
    under.setLiteralTitle('Team chat › Slack');
    assert.deepEqual([w.goes(), w.name()], ['Back to Team chat › Slack', 'slack'], 'the open page keeps its own');
    await w.close('button');
    assert.deepEqual([w.state.settingsPath, w.name(), w.goes()], ['extensions/server/slack', 'Team chat › Slack', 'Back to Extensions']);
});
