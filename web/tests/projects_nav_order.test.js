import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { applyPayload, pendingMisses, setMissTransport } from '../modules/i18n.js';
import { createProjectsNav, listOrder, whenWords } from '../modules/projects_nav.js';
import { SHELL_ICONS, controlIcon } from '../modules/page_icons.js';
import { createStateSnapshotSequencer, readStateSnapshot } from '../modules/state_snapshots.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';

// The Projects list's order (docs/DESIGN.md "Navigation", owner 2026-11-07): the pins, then the newest message, the
// server's own order (projects_summary: time, then id, newest first) also where times are equal; unread is no rank.

const order = (rows) => [...rows].sort(listOrder).map((row) => row.id);

test('pins lead, then the newest message; equal times by id as the server lists them, unread no rank', () => {
    const archived = '2026-10-01T00:00:00Z';  // imported history keeps second-resolution times: equal times are real
    assert.deepEqual(order([
        { id: 'room-a', last_message_at: archived }, { id: 'room-c', last_message_at: archived },
        { id: 'pin', pinned: true, last_message_at: '2020-01-01T00:00:00Z' }, { id: 'room-b', last_message_at: archived },
        { id: 'newer', last_message_at: '2026-10-02T00:00:00Z' },
        { id: 'unread', last_message_at: '2026-09-01T00:00:00Z', _unread: true, visible_revision: 9 },
    ]), ['pin', 'newer', 'room-c', 'room-b', 'room-a', 'unread']);
});

test('an undated store orders by activity; rows with no time at all follow, by id as well', () => {
    assert.deepEqual(order([
        { id: 'b', last_active_at: '2026-01-02T00:00:00Z' }, { id: 'x' }, { id: 'a', last_active_at: '2026-01-03T00:00:00Z' },
        { id: 'y' },
    ]), ['a', 'b', 'y', 'x']);
});

// Where the keyboard goes when what held it inside the list is gone (a Project deleted or archived from its row menu,
// or closed while its row left a find's result): the list's first control, Find a project, or New project when the
// field is not shown; never the page body (the Projects header's toggle, the old target, is no longer drawn).
const appSource = readFileSync(new URL('../app.js', import.meta.url), 'utf8').replace(/\r\n?/g, '\n');
function liftApp(name) {
    const from = appSource.search(new RegExp(`\\n(?:async )?function ${name}\\(`));
    const until = appSource.indexOf('\n}\n', from + 1);
    assert.ok(from >= 0 && until > from, `${name} is a top-level function in app.js`);
    return appSource.slice(from + 1, until + 2);
}

test('the list\'s keyboard home is Find a project, or New project without the field; app.js sends a lost focus there', (t) => {
    const { document } = setup(t);
    const header = new NodeStub('div');
    const add = new NodeStub('button');
    add.id = 'nav-projects-add';
    header.append(add);
    header.prepend = function prepend(node) { this.insertBefore(node, this.children[0] || null); };
    const list = new NodeStub('div');
    list.id = 'nav-projects-list';
    const nav = createProjectsNav({ header, list, feed: () => [], feedOrder: () => 0, nextOrder: () => 1,
        reserved: () => [], listableCount: () => 0, activeId: () => null, isUnread: () => false,
        readList: async () => ({ projects: [], complete: true }), onListRead() {}, onShown() {}, open() {}, openMenu() {}, pin() {} });
    const input = header.querySelector('input');
    assert.equal(nav.keyboardHome(), input, 'the field leads the list');
    input.fire('focus');
    assert.equal(header.querySelector('.nav-projects-find').hasAttribute('data-focused'), true);
    input.fire('blur');
    assert.equal(header.querySelector('.nav-projects-find').hasAttribute('data-focused'), false);
    input.getClientRects = () => [];
    assert.equal(nav.keyboardHome(), add, 'a field not shown hands it to New project');
    input.getClientRects = () => [{ width: 1, height: 1 }];

    assert.match(appSource, /if \(shownProjectId && !activeProjectId\) focusAfterProjectClosed\(shownProjectId, focused\);/);
    const panel = new NodeStub('aside');
    const inPanel = new NodeStub('button');
    panel.append(inPanel);
    document.body.append(list, panel);
    const context = vm.createContext({ document, projectsNav: nav, projectPanel: panel, navProjectsList: list,
        focusedProjectRow: null });
    vm.runInContext(liftApp('focusAfterProjectClosed'), context);
    // No row ever held focus: a pointer reference to an unlisted room then × leaves WebKit's body alone.
    document.activeElement = document.body;
    context.focusAfterProjectClosed('p1', document.body);
    assert.equal(document.activeElement, document.body, 'a pointer reference must not summon Find or the keyboard');
    // Closed with a pointer while its row is still listed (WebKit focuses no pressed row, so the layer has no opener):
    // the focus is left where it fell, never put into the field.
    const row = new NodeStub('li');
    row.dataset.navProjectId = 'p1';
    row.setAttribute('data-nav-project-id', 'p1');
    list.append(row);
    for (const lost of [document.body, inPanel]) {
        document.activeElement = lost;
        context.focusAfterProjectClosed('p1', lost);
        assert.equal(document.activeElement, lost, `row listed, from ${lost.tagName}`);
    }
    // Establish the lost focus, rather than treating body focus as proof: this very row held it and was removed.
    const button = new NodeStub('button');
    Object.defineProperty(button, 'isConnected', { get: () => document.body.contains(button) });
    row.append(button);
    button.focus();
    assert.equal(document.activeElement, button);
    const focusBinding = appSource.match(/document.addEventListener\('focusin',[\s\S]*?\n\}\);/)[0];
    let rememberFocus;
    document.addEventListener = (type, listener) => { if (type === 'focusin') rememberFocus = listener; };
    vm.runInContext(focusBinding, context);
    rememberFocus({ target: button });
    row.remove();
    assert.equal(button.isConnected, false);
    document.activeElement = document.body; // the browser's result of removing its focused node
    context.focusAfterProjectClosed('p1', document.body);
    assert.equal(document.activeElement, input);
    context.focusedProjectRow = null;
    document.activeElement = inPanel;
    context.focusAfterProjectClosed('p1', inPanel);
    assert.equal(document.activeElement, input, 'a panel control whose opener row disappeared also goes home');
    // The focus that found a place of its own (the row back in the list, another control) is left where it is.
    const elsewhere = new NodeStub('button');
    document.body.append(elsewhere);
    document.activeElement = elsewhere;
    context.focusAfterProjectClosed('p1', inPanel);
    assert.equal(document.activeElement, elsewhere);
    // The stack layout's closed drawer is inert: nothing in it takes the focus.
    const sidebar = new NodeStub('nav');
    sidebar.setAttribute('inert', '');
    sidebar.append(header);
    document.activeElement = document.body;
    context.focusAfterProjectClosed('p1', inPanel);
    assert.equal(document.activeElement, document.body);

    // The row menu's fallback is the same place (app.js openProjectMenu hands it to project_create.js), and its line
    // under the state is what the row's own time stands for, read from the row as the menu opens.
    let fallback;
    let when;
    const menuRow = { id: 'p1', chat_id: 7, lifecycle: 'active', last_message_at: '2026-11-28T20:40:00Z', last_message_source: 'created' };
    const menuContext = vm.createContext({
        projectsNav: { row: () => menuRow, keyboardHome: () => input },
        projectActivityIndex: { byChat: new Map() }, IDLE_SUMMARY: { mark: '', owner: '' },
        openProjectRowMenu: (_project, options) => { fallback = options.fallbackFocus; when = options.when; return true; },
        apiClient: {}, markView: () => ({}), markWords: () => '', whenWords, projectPin: { saving: () => false },
    });
    vm.runInContext(liftApp('openProjectMenu'), menuContext);
    const item = new NodeStub('li');
    item.dataset.navProjectId = 'p1';
    assert.equal(menuContext.openProjectMenu(item), true);
    assert.equal(fallback, input);
    assert.match(when, /^Created \w{3}, Nov 2[89](, 2026)?, \d\d:\d\d$/, 'the menu says what the time is, from the row\'s own fact');
    nav.destroy();
});

test('pressing an already open Project closes its drawer, while callers may keep the drawer', async () => {
    const calls = [];
    const context = vm.createContext({ projectNavigationGeneration: 0,
        navState: { activeProjectId: 'p1', mobileDrawerOpen: true },
        setMobileDrawerOpen: (open) => { calls.push(open); context.navState.mobileDrawerOpen = open; },
        closeProjectPanel: () => calls.push('project'), placeWindow: { isOpen: () => false },
    });
    vm.runInContext(liftApp('openProjectPanel'), context);
    await context.openProjectPanel({ id: 'p1' }, { openOnly: true });
    assert.equal(context.navState.mobileDrawerOpen, false);
    assert.deepEqual(calls, [false]);
    calls.length = 0;
    context.navState.mobileDrawerOpen = true;
    await context.openProjectPanel({ id: 'p1' }, { openOnly: true, closeDrawer: false });
    assert.equal(context.navState.mobileDrawerOpen, true);
    assert.deepEqual(calls, []);
});

test('the Project close control and scrim both use the shared Back, including a jump return', () => {
    const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8');
    const calls = [], pressed = [];
    const button = { addEventListener: (_type, callback) => pressed.push(callback) };
    const context = vm.createContext({ document: { getElementById: () => button }, projectPanelBackdrop: button,
        layers: { back: reason => calls.push(reason) } });
    for (const line of source.split('\n').filter(line => line.includes("addEventListener('click'")
            && (line.includes("'project-panel-close'") || line.startsWith('projectPanelBackdrop?')))) {
        vm.runInContext(line, context);
    }
    assert.equal(pressed.length, 2);
    pressed.forEach(press => press());
    assert.deepEqual(calls, ['control', 'scrim']);
});

// Show more says how many rooms it adds wherever that is known (the owner's sweep of 14.11: one control, one wording):
// before the complete list is read too, from the state's count of listable rooms. Only a state that counts none (an
// older server) leaves the number unsaid. A find with no match offers its two different ways back each with its own
// glyph: Clear search the field's ×, Show all projects the chevron Show more opens the list with.
function listOf(t, { listableCount = 3, reserved = [], readList = null, messagesRevision = () => null, nextOrder = () => 1 } = {}) {
    const { document } = setup(t);
    // What the list's painting asks of a node beyond the shared stub, for this test's life.
    const added = {
        insertAdjacentHTML(_where, html) {
            const glyph = new NodeStub('svg');
            glyph.html = html;
            this.insertBefore(glyph, this.children[0] || null);
        },
        prepend(node) { this.insertBefore(node, this.children[0] || null); },
        toggleAttribute(name, on) { if (on) this.setAttribute(name, ''); else this.removeAttribute(name); return on; },
        getBoundingClientRect() { return { top: 0, bottom: 48, left: 0, right: 300, width: 300, height: 48 }; },
    };
    for (const [name, fn] of Object.entries(added)) {
        if (name in NodeStub.prototype) continue;
        NodeStub.prototype[name] = fn;
        t.after(() => { delete NodeStub.prototype[name]; });
    }
    const header = new NodeStub('div');
    header.prepend = function prepend(node) { this.insertBefore(node, this.children[0] || null); };
    const list = new NodeStub('div');
    list.getBoundingClientRect = () => ({ top: 0, bottom: 600, left: 0, right: 300, width: 300, height: 600 });
    const feed = ['a', 'b', 'c'].map((id, at) => ({ id, name: `Room ${id}`, chat_id: 10 + at,
        last_message_at: `2026-11-1${at}T00:00:00Z` }));
    const nav = createProjectsNav({ header, list, feed: () => feed, feedOrder: () => 0, nextOrder,
        reserved: () => reserved, listableCount: () => listableCount, activeId: () => null, isUnread: () => false,
        readList: readList || (async () => ({ projects: feed, complete: true })), onListRead() {}, onShown() {}, open() {}, openMenu() {}, pin() {},
        isPinPending: () => false, messagesRevision });
    t.after(() => nav.destroy());
    const commands = () => list.children.filter((node) => node.className.includes('nav-projects-more'))
        .map((node) => [node.textContent.trim(), node.firstElementChild?.html || ''].filter(Boolean));
    return { nav, header, commands, document, list, feed };
}

for (const mode of ['Find', 'Show more']) {
    test(`${mode} refreshes on reconnect without splitting the app-first shared state read`, async (t) => {
        let stateReads = 0, listReads = 0, registryOrder = 0, stateOrder = 0;
        const stateSnapshots = createStateSnapshotSequencer((_data, _at, order) => { stateOrder = order; });
        const { nav, header, list } = listOf(t, { listableCount: 4,
            nextOrder: () => { registryOrder = stateSnapshots.begin().generation; return registryOrder; },
            readList: async () => {
                listReads += 1;
                return { projects: [{ id: 'outside', name: 'Beyond the feed', chat_id: 31 }], complete: true };
            } });
        nav.paint();
        if (mode === 'Find') {
            const input = header.querySelector('input');
            input.value = 'Beyond';
            input.dispatchEvent({ type: 'input' });
        } else await list.children.find((node) => node.className.includes('nav-projects-more')).fire('click');
        const turn = () => new Promise((resolve) => setImmediate(resolve));
        await turn();
        assert.equal(listReads, 1, 'the real list is beyond the capped feed');

        const priorFetch = globalThis.fetch;
        globalThis.fetch = async (path) => {
            assert.equal(path, '/api/state');
            stateReads += 1;
            return { ok: true, status: 200, json: async () => ({ sha: 'on-open' }) };
        };
        t.after(() => { globalThis.fetch = priorFetch; });
        let pageOpen;
        const context = vm.createContext({ ws: { on(_event, fn) { pageOpen = fn; } }, stateSnapshots, projectsNav: nav,
            readStateSnapshot, markProjectActivityUnknown() {}, queueMicrotask,
            pendingBootRead: () => Promise.resolve(), refreshDictionary() {}, loadVersion() {},
            destroyed: false, leaving: false, document: { hidden: false } });
        const listener = appSource.match(/^ws\.on\('open',[\s\S]*?(?=^ws\.on\('close')/m);
        assert.ok(listener);
        const reader = readFileSync(new URL('../modules/chat.js', import.meta.url), 'utf8')
            .match(/async function refreshHeaderControlState\([^]*?\n    \}/);
        assert.ok(reader, 'the room header reader in chat.js');
        vm.runInContext(`let activitySocketDisconnected; ${liftApp('refreshProjectsNav')}\n${listener[0]}\n${reader[0]}`, context);
        let wire;
        const openEvent = { offerStateRead(initial) { wire = initial(() => true); } };
        pageOpen(openEvent);
        const room = context.refreshHeaderControlState(openEvent);  // the room registered after app.js
        delete openEvent.offerStateRead;  // like WS, end the offer before any deferred work
        const [answer] = await Promise.all([wire, room]);
        await turn();
        assert.equal(answer.state.sha, 'on-open');
        assert.equal(listReads, 2, 'registry recovery still reads the complete list');
        assert.equal(stateReads, 1, 'the room and the socket share the first GET');
        assert.ok(stateOrder < registryOrder, 'the registry keeps its own, later request order');
    });
}

test('Project actions publishes and clears its focus for the coarse-pointer row mark', async (t) => {
    const { nav, list } = listOf(t);
    nav.paint();
    const control = list.querySelector('.nav-project-kebab');
    assert.equal(control.hasAttribute('data-focused'), false);
    await control.fire('focus');
    assert.equal(control.hasAttribute('data-focused'), true);
    await control.fire('blur');
    assert.equal(control.hasAttribute('data-focused'), false);
});

test('a row leaving the feed hands lost keyboard focus to Find, while kept rows and live focus retain it', (t) => {
    const { nav, header, document, list, feed } = listOf(t);
    const elsewhere = new NodeStub('textarea');
    document.body.append(header, list, elsewhere);
    nav.paint();
    const input = header.querySelector('input');
    const first = list.querySelector('.nav-project-row');
    first.focus();
    nav.paint();
    assert.equal(document.activeElement, first, 'an unchanged feed keeps its row and keyboard');

    for (const movedTo of [document.body, elsewhere]) {
        const item = list.children.find((node) => node.dataset.navProjectId);
        const button = item.querySelector('.nav-project-row');
        Object.defineProperty(button, 'isConnected', { get: () => document.body.contains(button) });
        button.focus();
        const remove = item.remove.bind(item);
        item.remove = () => { remove(); document.activeElement = movedTo; };
        feed.splice(feed.findIndex((row) => row.id === item.dataset.navProjectId), 1);
        nav.paint();
        assert.equal(button.isConnected, false);
        assert.equal(document.activeElement, movedTo === document.body ? input : elsewhere,
            movedTo === document.body ? 'the removed row must not leave focus on the body' : 'live focus wins');
    }
    elsewhere.focus();
    feed.length = 0;
    nav.paint();
    assert.equal(document.activeElement, elsewhere, 'a read never steals the keyboard from another control');
});

test('a key\'s Show more whose read failed hands the keyboard to Try again; a press leaves it to Find', async (t) => {
    for (const key of [true, false]) {
        const { nav, header, list, document } = listOf(t, { listableCount: 60, readList: async () => { throw new Error('offline'); } });
        document.body.append(header, list);
        nav.paint();
        const more = list.children.find((node) => node.className.includes('nav-projects-more'));
        Object.defineProperty(more, 'isConnected', { get: () => document.body.contains(more) });
        more.focus();
        await more.fire('click', { detail: key ? 0 : 1 });
        for (let turn = 0; turn < 6; turn += 1) await new Promise((resolve) => setImmediate(resolve));
        const retry = list.children.find((node) => node.textContent.trim() === 'Try again');
        assert.ok(retry && !more.isConnected, 'the read failed: Try again stands where Show more was');
        assert.equal(document.activeElement, key ? retry : header.querySelector('input'),
            key ? 'the key that asked keeps going on Try again' : 'a press that loses its control goes to Find');
    }
});

test('Show more names how many it adds before the list is read, as after', (t) => {
    const count = (options) => { const { nav, commands } = listOf(t, options); nav.paint(); return commands().map(([words]) => words); };
    assert.deepEqual(count({ listableCount: 60 }), ['Show 50 more'], 'a page of fifty');
    assert.deepEqual(count({ listableCount: 5 }), ['Show 2 more'], 'the last two');
    assert.deepEqual(count({ listableCount: 3 }), [], 'nothing beyond the feed');
    assert.deepEqual(count({ listableCount: null, reserved: [10, 11, 12, 13] }), ['Show more'], 'a state that counts no rooms');
});

test('a find with no match offers Clear search with ×, and Show all projects with the chevron', async (t) => {
    const { nav, header, commands } = listOf(t);
    const input = header.querySelector('input');
    input.value = 'zzqxw';
    input.dispatchEvent({ type: 'input' });
    await new Promise((resolve) => setTimeout(resolve, 0));
    nav.paint();
    const [clear, all] = commands();
    assert.equal(clear[0], 'Clear search');
    assert.equal(clear[1], SHELL_ICONS.close, 'the field\'s own ×');
    assert.equal(all[0], 'Show all projects');
    assert.equal(all[1], controlIcon('chevron', 18), 'the chevron Show more opens the list with');
});

// A time said by the calendar follows a day that changed under an open window: the next state read patches the rows
// (app.js patches them on every read), with no read of its own and no timer per row; each row's name ends with what its
// time is (owner 28.11, T1 and T3).
test('an open list says a new day with the next state read, and each row\'s name says what its time is', (t) => {
    const prior = process.env.TZ;
    t.after(() => { if (prior === undefined) delete process.env.TZ; else process.env.TZ = prior; });
    process.env.TZ = 'Europe/Moscow';
    t.mock.timers.enable({ apis: ['Date'], now: Date.parse('2026-11-28T20:59:00Z') });  // 23:59 in Moscow
    const { nav, list, feed } = listOf(t);
    feed.splice(0, feed.length,
        { id: 'late', name: 'Late room', chat_id: 21, last_message_at: '2026-11-28T20:40:00Z', last_message_source: 'message' },
        { id: 'empty', name: 'Empty room', chat_id: 22, last_message_at: '2026-11-28T20:50:00Z', last_message_source: 'created' });
    nav.paint();
    nav.patch({ byChat: new Map() });
    const row = (id) => list.children.find((node) => node.dataset.navProjectId === id);
    const time = (id) => row(id).querySelector('.nav-project-time').textContent;
    assert.deepEqual([time('late'), time('empty')], ['23:40', '23:50']);
    assert.match(row('late').querySelector('.nav-project-row').getAttribute('aria-label'), / · Last message Sat, Nov 28, 23:40$/);
    assert.match(row('empty').querySelector('.nav-project-row').title, / · Created Sat, Nov 28, 23:50$/);
    t.mock.timers.setTime(Date.parse('2026-11-28T21:01:00Z'));  // 00:01: midnight passed under the open window
    nav.patch();
    assert.deepEqual([time('late'), time('empty')], ['Yesterday', 'Yesterday']);
    assert.match(row('late').querySelector('.nav-project-row').title, / · Last message Sat, Nov 28, 23:40$/);
});

// A find that shows a room the feed does not carry knows that room only from the complete list: once the rooms' dates
// and what each is move (a first message stamped in its room's creation second moves nothing else) it reads that list
// again, once per move, and the row's name says what its time now is; a state read whose revision stands reads
// nothing, nor does a find of the feed's own rooms, which the feed itself brings (owner 28.11, T3).
test('a find showing a room beyond the feed reads the list again once per moved revision, and only then', async (t) => {
    let revision = 'one';
    let reads = 0;
    const old = { id: 'z', name: 'Room z', chat_id: 90, last_message_at: '2026-01-05T10:00:00Z', last_message_source: 'created' };
    const { nav, header, list, feed } = listOf(t, { listableCount: 4, messagesRevision: () => revision,
        readList: async () => { reads += 1; return { projects: [...feed, { ...old }], complete: true }; } });
    const settle = async () => { for (let turn = 0; turn < 6; turn += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const input = header.querySelector('input');
    const find = async (words) => { input.value = words; input.dispatchEvent({ type: 'input' }); await settle(); };
    const name = () => list.children.find((node) => node.dataset.navProjectId === 'z')
        ?.querySelector('.nav-project-row').getAttribute('aria-label');
    nav.paint();
    await find('room z');
    nav.patch({ byChat: new Map() });
    assert.equal(reads, 1, 'the find read the complete list as it started');
    assert.match(name(), /^Room z · Created /);
    nav.paint();
    await settle();
    assert.equal(reads, 1, 'a state read whose revision stands reads nothing');
    old.last_message_source = 'message';  // its first message, in its creation's second: only what the time is moved
    revision = 'two';
    nav.paint();
    await settle();
    nav.patch();
    assert.equal(reads, 2, 'the moved revision reads the list again');
    assert.match(name(), /^Room z · Last message /);
    nav.paint();
    await settle();
    assert.equal(reads, 2, 'once per move');
    await find('room a');  // the feed's own room: the feed tells its dates
    revision = 'three';
    nav.paint();
    await settle();
    assert.equal(reads, 2, 'a find of the feed\'s rooms reads nothing when the revision moves');
});

// The overlay never enters a row (i18n.js USER_CONTENT): its name for readers says the interface language's own words
// around the room's name and time, and the memory is asked only for its templates, never for a room's name or a date.
test('a row\'s name keeps its room\'s name and time and says the rest in the interface language', (t) => {
    // The list's clock is the page's: frozen on the stand's day, so this calendar year holds the message's.
    t.mock.timers.enable({ apis: ['Date'], now: Date.parse('2026-11-29T09:00:00Z') });
    setMissTransport(() => Promise.resolve(null));
    // The memory taken with no document to walk (an earlier stub may linger): only the producers ask it here.
    const take = (payload) => {
        const page = globalThis.document;
        globalThis.document = undefined;
        try { applyPayload(payload); } finally { globalThis.document = page; }
    };
    take({ language: 'art-x-test', english: false, revision: 1, entries: {
        Pinned: { text: 'Pïññëð' }, 'Last message {time}': { text: 'Läšt mëššåǧë {time}' } } });
    t.after(() => take({ language: '', english: true, entries: {} }));
    const { nav, list, feed } = listOf(t);
    feed.splice(0, feed.length, { id: 'g', name: 'Garden notes', chat_id: 31, pinned: true,
        last_message_at: '2026-11-28T20:40:00Z', last_message_source: 'message' },
    { id: 'd', name: 'Draft room', chat_id: 32, lifecycle: 'deleting', last_message_at: '2026-11-27T20:40:00Z' });
    nav.paint();
    nav.patch({ byChat: new Map() });
    const button = list.children.find((node) => node.dataset.navProjectId === 'g').querySelector('.nav-project-row');
    assert.match(button.getAttribute('aria-label'), /^Garden notes · Pïññëð · Läšt mëššåǧë \w{3}, Nov 2[89], \d\d:\d\d$/);
    assert.equal(button.title, button.getAttribute('aria-label'));
    const going = list.children.find((node) => node.dataset.navProjectId === 'd').querySelector('.nav-project-row');
    assert.match(going.getAttribute('aria-label'), /^Draft room — Deleting…/);
    const asked = pendingMisses();
    assert.ok(asked.includes('Deleting…') && asked.includes('Actions for {name}'), asked);
    assert.deepEqual(asked.filter((key) => /Garden|Draft|Nov|\d\d:\d\d/.test(key)), [], 'templates only');
});

// Another interface language or dictionary (i18n.js applyPayload announces it; app.js repaints the list then) is said
// again by the list's own paint, in place: the rows' times and names, their Pin's and ⋯'s words and the list's own
// commands, the rows' nodes kept and the room's name as it was given.
test('a new interface language is said again in place by the list\'s paint, with no read of its own', (t) => {
    const prior = process.env.TZ;
    t.after(() => { if (prior === undefined) delete process.env.TZ; else process.env.TZ = prior; });
    process.env.TZ = 'Europe/Moscow';
    t.mock.timers.enable({ apis: ['Date'], now: Date.parse('2026-11-29T09:00:00Z') });
    setMissTransport(() => Promise.resolve(null));
    const take = (payload) => {
        const page = globalThis.document;
        globalThis.document = undefined;  // the producers alone: no overlay walks this stub
        try { applyPayload(payload); } finally { globalThis.document = page; }
    };
    t.after(() => take({ language: '', english: true, entries: {} }));
    let reads = 0;
    const readList = async () => { reads += 1; return { projects: [], complete: true }; };
    const { nav, list, feed } = listOf(t, { listableCount: 60, readList });
    feed.splice(0, feed.length, { id: 'g', name: 'Pin', chat_id: 31, pinned: true,
        last_message_at: '2026-11-28T08:40:00Z', last_message_source: 'message' });
    const working = { byChat: new Map([['31', { mark: 'moving', owner: false, word: 'Working', note: '', line: '',
        name: '', focus: '', label: 'Working' }]]) };
    const repaint = (activity) => { nav.paint(); nav.patch(activity); };
    repaint(working);
    const item = list.children.find((node) => node.dataset.navProjectId === 'g');
    const kebab = item.querySelector('.nav-project-kebab');
    const said = () => ({ time: item.querySelector('.nav-project-time').textContent,
        name: item.querySelector('.nav-project-row').getAttribute('aria-label'),
        label: item.querySelector('.nav-row-label').textContent,
        pin: item.querySelector('.nav-project-pin').getAttribute('aria-label'),
        kebab: [kebab.getAttribute('aria-label'), kebab.title],
        more: list.children.find((node) => node.className.includes('nav-projects-more'))?.textContent.trim() });
    assert.deepEqual(said(), { time: 'Yesterday', name: 'Pin · Pinned · Working · Last message Sat, Nov 28, 11:40',
        label: 'Pin', pin: 'Unpin Pin', kebab: ['Actions for Pin', 'Project actions'], more: 'Show 50 more' });
    take({ language: 'art-x-test', english: false, revision: 2, entries: {
        'code:time.yesterday': { text: 'Ÿëšţëřðåÿ' }, Pinned: { text: 'Pïññëð' }, Pin: { text: 'Ṗïñ' },
        'Unpin {name}': { text: 'Üñṗïñ {name}' }, 'Last message {time}': { text: 'Läšt mëššåǧë {time}' },
        'Actions for {name}': { text: 'Ačtïöñš fõr {name}' }, 'Show {n} more': { text: 'Šhõw {n} mõřë' },
        'code:project.kebab_title': { text: 'Ṗřöĵëčţ åčţïöñš' } } });
    // The rooms' words come said again with the index app.js reads anew from the same facts.
    repaint({ byChat: new Map([['31', { ...working.byChat.get('31'), word: 'Ẅöřķïñǧ', label: 'Ẅöřķïñǧ' }]]) });
    assert.deepEqual(said(), { time: 'Ÿëšţëřðåÿ', name: 'Pin · Pïññëð · Ẅöřķïñǧ · Läšt mëššåǧë Sat, Nov 28, 11:40',
        label: 'Pin', pin: 'Üñṗïñ Pin', kebab: ['Ačtïöñš fõr Pin', 'Ṗřöĵëčţ åčţïöñš'], more: 'Šhõw 50 mõřë' },
    'the room\'s name stays as it was given');
    assert.equal(list.children.find((node) => node.dataset.navProjectId === 'g'), item, 'the row keeps its node');
    assert.equal(item.querySelector('.nav-project-kebab'), kebab, 'and its ⋯');
    take({ language: '', english: true, entries: {} });
    repaint(working);
    assert.deepEqual(said().kebab, ['Actions for Pin', 'Project actions'], 'English again');
    assert.equal(reads, 0, 'nothing is read to say it');
});

// HTTP 200 with `complete: false` (CLIENT_CONTRACT §6) is a legal answer that could not read every row: it proves no
// Project absent. Rows of the same data profile it omits stay as last read, a row it names takes what it says (a
// rename, a deletion begun), a find never says no name matches, and the list says so beside Try again, with the time
// of the read that left the rows it kept (never its own); nothing reads again by itself (no timer, no loop), the time
// said follows midnight at the next state read, Try again and Show more read and show as ever, and the next complete
// answer is the registry's word again.
const inMoscow = (t, at) => {
    const prior = process.env.TZ;
    t.after(() => { if (prior === undefined) delete process.env.TZ; else process.env.TZ = prior; });
    process.env.TZ = 'Europe/Moscow';
    t.mock.timers.enable({ apis: ['Date'], now: Date.parse(at) });
};

test('an unchanged Projects poll leaves keyed rows alone; the same row is dated again after midnight', (t) => {
    inMoscow(t, '2026-11-28T20:59:00Z');
    const { nav, list, feed } = listOf(t);
    feed.splice(0, feed.length, { id: 'g', name: 'Garden notes', chat_id: 31,
        last_message_at: '2026-11-28T20:40:00Z', last_message_source: 'message' });
    nav.paint();
    nav.patch();  // The list creates the row; its first state patch supplies the facts under test.
    const button = list.querySelector('.nav-project-row');
    const says = button.querySelector('.nav-project-says');
    const time = button.querySelector('.nav-project-time');
    const names = [];
    const kinds = [];
    const set = button.setAttribute.bind(button);
    button.setAttribute = (key, value) => { if (key === 'aria-label') names.push(value); set(key, value); };
    let title = button.title;
    Object.defineProperty(button, 'title', {
        get: () => title, set: value => { names.push(value); title = value; },
    });
    says.dataset = new Proxy(says.dataset, {
        set(target, key, value) { kinds.push(value); return Reflect.set(target, key, value); },
    });
    assert.equal(time.textContent, '23:40');
    nav.patch();
    assert.deepEqual(names, []);
    assert.deepEqual(kinds, []);
    t.mock.timers.setTime(Date.parse('2026-11-28T21:01:00Z'));
    nav.patch();
    assert.equal(list.querySelector('.nav-project-row'), button);
    assert.equal(time.textContent, 'Yesterday');
    assert.deepEqual(names, [], 'the accessible timestamp still names the same dated moment');
    nav.patch({ byChat: new Map([['31', { mark: 'moving', word: 'Working', label: 'Working' }]]) });
    assert.equal(says.textContent, 'Working');
    assert.deepEqual(kinds, ['live']);
    assert.match(button.getAttribute('aria-label'), /^Garden notes · Working · Last message /);
    assert.equal(button.title, button.getAttribute('aria-label'));
});

test('an answer that could not read every row keeps the rows it omits, says so, and never claims no match', async (t) => {
    inMoscow(t, '2026-11-28T20:40:00Z');  // Saturday 23:40 in Moscow
    const old = (id, name) => ({ id, name, chat_id: 80 + id.length, last_message_at: '2026-01-05T10:00:00Z' });
    const answers = [];
    let reads = 0;
    const { nav, header, list, feed, commands } = listOf(t, { listableCount: 6,
        readList: async () => { reads += 1; return answers.shift(); } });
    const settle = async () => { for (let turn = 0; turn < 6; turn += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const input = header.querySelector('input');
    const find = async (words) => { input.value = words; input.dispatchEvent({ type: 'input' }); await settle(); };
    const shown = () => list.children.filter((node) => node.dataset.navProjectId).map((node) => node.dataset.navProjectId);
    const note = () => list.children.find((node) => node.className === 'nav-projects-note')?.textContent || '';
    const press = async (words) => { list.children.find((node) => node.textContent.trim() === words)
        .fire('click', { detail: 1 }); await settle(); };
    nav.paint();
    answers.push({ projects: [...feed, old('garden', 'Garden notes'), old('gardens', 'Gardens in winter')], complete: true,
        profile_scope: 'p1' });
    await find('garden');
    assert.deepEqual(shown(), ['gardens', 'garden'], 'the complete answer found both (equal times: by id, newest first)');
    // A registry change reads again at 23:55; this answer could not read one row and renamed another.
    t.mock.timers.setTime(Date.parse('2026-11-28T20:55:00Z'));
    answers.push({ projects: [...feed, { ...old('garden', 'Garden notes, winter') }], complete: false, profile_scope: 'p1' });
    nav.refresh();
    await settle();
    assert.deepEqual(shown(), ['gardens', 'garden'], 'the row the answer could not read stays where it stood');
    assert.equal(list.children.find((node) => node.dataset.navProjectId === 'garden').querySelector('.nav-row-label').textContent,
        'Garden notes, winter', 'the row it names takes its new name');
    assert.equal(note(), 'Some projects could not be read again. Older rows are as read at 23:40.',
        'the rows it kept are as the 23:40 read left them, not as this one');
    assert.ok(commands().some(([words]) => words === 'Try again'), 'the way to read it again');
    // Midnight under the open window: the next state read says that read's day, with no read of the list.
    t.mock.timers.setTime(Date.parse('2026-11-28T21:10:00Z'));  // Sunday 00:10
    nav.patch();
    assert.equal(note(), 'Some projects could not be read again. Older rows are as read at Nov 28, 23:40.');
    assert.equal(reads, 2, 'the day is said again without a read');
    await find('gardenz');
    assert.deepEqual(shown(), []);
    assert.equal(note(), 'Some projects could not be read, so their names were not searched.', 'no false no-match');
    assert.ok(!commands().some(([words]) => words === 'Clear search'), 'no no-match commands while nothing is proven');
    nav.paint();
    nav.patch();
    await settle();
    assert.equal(reads, 2, 'an incomplete answer reads nothing again by itself');
    // Try again: this answer is complete and no longer lists `gardens` (deleted meanwhile): absence is proven now.
    answers.push({ projects: [...feed, old('garden', 'Garden notes, winter')], complete: true, profile_scope: 'p1' });
    await press('Try again');
    assert.equal(reads, 3, 'Try again reads');
    assert.equal(note(), 'No project names contain “gardenz”.', 'a complete answer may say no name matches');
    await find('garden');
    assert.deepEqual(shown(), ['garden'], 'the complete answer is the registry\'s word');
});

test('a browse over an incomplete answer keeps its rows, says so, and Show more and Try again still work', async (t) => {
    const olds = Array.from({ length: 60 }, (_, index) => ({ id: `old-${String(index).padStart(2, '0')}`,
        name: `Old ${index}`, chat_id: 200 + index, last_message_at: `2026-01-${String(1 + (index % 28)).padStart(2, '0')}T10:00:00Z` }));
    inMoscow(t, '2026-11-28T20:40:00Z');  // Saturday 23:40 in Moscow
    const answers = [];
    let reads = 0;
    const { nav, list, feed, commands } = listOf(t, { listableCount: 63,
        readList: async () => { reads += 1; const next = answers.shift(); if (next instanceof Error) throw next; return next; } });
    const note = () => list.children.find((node) => node.className === 'nav-projects-note')?.textContent;
    const settle = async () => { for (let turn = 0; turn < 6; turn += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const shown = () => list.children.filter((node) => node.dataset.navProjectId).map((node) => node.dataset.navProjectId);
    const press = async (start) => { list.children.find((node) => node.textContent.trim().startsWith(start))
        .fire('click', { detail: 1 }); await settle(); };
    nav.paint();
    answers.push({ projects: [...feed, ...olds], complete: true, profile_scope: 'p1' });
    await press('Show 50 more');
    assert.equal(shown().length, 53, 'the feed and a page');
    const page = shown();
    t.mock.timers.setTime(Date.parse('2026-11-28T20:55:00Z'));  // 23:55
    answers.push({ projects: [...feed, ...olds.slice(20)], complete: false, profile_scope: 'p1' });
    nav.refresh();
    await settle();
    assert.deepEqual(shown(), page, 'the rows the answer could not read stay where they stood');
    assert.deepEqual(commands().map(([words]) => words), ['Try again', 'Show 10 more']);
    assert.equal(note(), 'Some projects could not be read again. Older rows are as read at 23:40.', 'they are shown, as then');
    await press('Show 10 more');
    assert.equal(shown().length, 63, 'Show more brings the rest it holds');
    assert.equal(reads, 2, 'Show more of a held list reads nothing');
    // A failed read after it keeps the rows and the time of the read that left the oldest of them; midnight turns it.
    answers.push(new Error('Synthetic list outage'));
    await press('Try again');
    assert.equal(reads, 3);
    assert.equal(shown().length, 63);
    assert.equal(note(), 'Could not read all projects again: Synthetic list outage. Older rows are as read at 23:40.');
    t.mock.timers.setTime(Date.parse('2026-11-28T21:10:00Z'));  // Sunday 00:10
    nav.patch();
    assert.equal(note(), 'Could not read all projects again: Synthetic list outage. Older rows are as read at Nov 28, 23:40.');
    assert.equal(reads, 3, 'the day is said again without a read');
    // Another data profile's answer is not this one's: its omissions keep none of the held rows, so none is older and
    // the Projects it could not read are not here.
    answers.push({ projects: [...feed], complete: false, profile_scope: 'p2' });
    await press('Try again');
    assert.equal(reads, 4);
    assert.deepEqual(shown(), ['c', 'b', 'a'], 'rows of another profile are no rows of this one: the feed alone');
    assert.equal(note(), 'Some projects could not be read, so they are not listed.');
});

// Show more owes its page until an answer reads every row: one that could not (CLIENT_CONTRACT §6) proves no room absent
// and pays only the rows it brought, so Try again's complete answer brings the room it missed with no second Show more.
test('a room Show more owes outlives an incomplete answer that brought none and comes with Try again', async (t) => {
    const answers = [];
    let reads = 0;
    const { nav, list, feed, commands } = listOf(t, { listableCount: 51,
        readList: async () => { reads += 1; return answers.shift(); } });
    // Fifty rooms in the feed, all on screen; the fifty-first only the registry lists.
    for (let index = 0; feed.length < 50; index += 1) {
        feed.push({ id: `f-${String(index).padStart(2, '0')}`, name: `Feed ${index}`, chat_id: 100 + index,
            last_message_at: new Date(Date.UTC(2026, 10, 1, index)).toISOString() });
    }
    const missed = { id: 'old', name: 'Old room', chat_id: 400, last_message_at: '2026-01-05T10:00:00Z' };
    const note = () => list.children.find((node) => node.className === 'nav-projects-note')?.textContent;
    const settle = async () => { for (let turn = 0; turn < 6; turn += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const shown = () => list.children.filter((node) => node.dataset.navProjectId).map((node) => node.dataset.navProjectId);
    const words = () => commands().map(([said]) => said);
    const press = async (exact) => { list.children.find((node) => node.textContent.trim() === exact)
        .fire('click', { detail: 1 }); await settle(); };
    nav.paint();
    assert.equal(shown().length, 50, 'the feed\'s fifty rows');
    assert.deepEqual(words(), ['Show 1 more'], 'one room beyond them');
    // The read could not read the room beyond the feed: no row comes, none is proven absent.
    answers.push({ projects: [...feed], complete: false, profile_scope: 'p1' });
    await press('Show 1 more');
    assert.equal(reads, 1);
    assert.equal(shown().length, 50, 'nothing new was read');
    assert.equal(note(), 'Some projects could not be read, so they are not listed.');
    assert.deepEqual(words(), ['Try again']);
    // Try again reads every row: the room still owed comes with it, with no second Show 1 more.
    answers.push({ projects: [...feed, missed], complete: true, profile_scope: 'p1' });
    await press('Try again');
    assert.equal(reads, 2, 'Try again reads');
    assert.equal(shown().length, 51, 'every project');
    assert.ok(shown().includes('old'), 'the room the incomplete answer missed');
    assert.deepEqual(words(), [], 'Show 1 more is not offered again');
});

// One data profile's reads are held together (CLIENT_CONTRACT §6 `profile_scope`; none named, as a core without a scoped
// generation or an older one answers, is one more). A read asked before a Project changed here (a deletion begun, a
// pin) that answers for another profile keeps nothing of the list held before it: not the row changed after it was
// asked, newer though it is, not one under the same id. An answer that says neither its profile nor `complete` proves
// no absence: no row it omits leaves, no find says no name matches; the rows it names (a rename, a deletion begun) are
// what it says, and a complete answer of the same profile is the registry's word. Nothing is read beyond what is asked.
test('a list held for one data profile keeps nothing of it for another, a newer change or the same id included', async (t) => {
    inMoscow(t, '2026-11-28T20:40:00Z');  // Saturday 23:40 in Moscow
    let order = 0, reads = 0;
    const pending = [];
    const readList = () => { reads += 1; return new Promise((resolve) => pending.push(resolve)); };
    const { nav, header, list, feed, commands } = listOf(t, { listableCount: 5, readList, nextOrder: () => { order += 1; return order; } });
    const settle = async () => { for (let turn = 0; turn < 6; turn += 1) await new Promise((resolve) => setImmediate(resolve)); };
    const answer = async (body) => { await settle(); pending.shift()(body); await settle(); };  // asked on a microtask
    const input = header.querySelector('input');
    const find = async (words) => { input.value = words; input.dispatchEvent({ type: 'input' }); await settle(); };
    const shown = () => list.children.filter((node) => node.dataset.navProjectId).map((node) => node.dataset.navProjectId);
    const named = (id) => list.children.find((node) => node.dataset.navProjectId === id)?.querySelector('.nav-row-label').textContent;
    const note = () => list.children.find((node) => node.className === 'nav-projects-note')?.textContent || '';
    const status = () => header.querySelector('.nav-find-status').textContent;
    const room = (id, name, extra = {}) => ({ id, name, chat_id: 80 + id.length, last_message_at: '2026-01-05T10:00:00Z', ...extra });
    nav.paint();
    await find('garden');
    await answer({ projects: [...feed, room('garden', 'Garden notes'), room('gardens', 'Gardens in winter')], complete: true,
        profile_scope: 'p1' });
    assert.deepEqual(shown(), ['gardens', 'garden']);
    // The registry announces a change: while that read is out, a deletion begins here and another row is pinned.
    nav.refresh();
    nav.noteChange('garden', { lifecycle: 'deleting' });
    nav.noteChange('gardens', { pinned: true });
    assert.deepEqual(shown(), ['gardens', 'garden'], 'the changes stand while the read is out');
    // It answers for another data profile, with a Project of its own under one of those ids, and could not read all.
    await answer({ projects: [...feed, room('garden', 'Garden of the other profile')], complete: false, profile_scope: 'p2' });
    assert.deepEqual(shown(), ['garden'], 'the row pinned here after the read was asked is no row of this profile');
    assert.equal(named('garden'), 'Garden of the other profile', 'the same id is this profile\'s row, not the deletion begun there');
    assert.equal(nav.row('garden').lifecycle, undefined);
    assert.equal(nav.row('gardens'), null, 'its menu would find no row either');
    assert.equal(note(), 'Some projects could not be read, so their names were not searched.', 'nothing older is kept');
    // A core that names neither its profile nor `complete` (an unscoped generation, an older core): one more profile.
    nav.refresh();
    await answer({ projects: [...feed, room('garden', 'Garden notes'), room('gardens', 'Gardens in winter')] });
    assert.deepEqual(shown(), ['garden', 'gardens'], 'its rows, none of the other profile\'s (a new match joins the find\'s end)');
    assert.equal(named('garden'), 'Garden notes');
    await find('gardenz');
    assert.deepEqual([shown(), note()], [[], 'Some projects could not be read, so their names were not searched.'],
        'an answer that does not say it is complete proves no name absent');
    assert.ok(!commands().some(([words]) => words === 'Clear search'), 'no no-match commands');
    // Again with no profile named: the same one, so a row it omits stays as the read before left it, and the row it
    // names going away is going away.
    await find('garden');
    t.mock.timers.setTime(Date.parse('2026-11-28T20:55:00Z'));  // 23:55
    nav.refresh();
    await answer({ projects: [...feed, room('garden', 'Garden notes', { lifecycle: 'deleting' })] });
    assert.deepEqual(shown(), ['gardens', 'garden'], 'the row it could not read stays');
    assert.equal(nav.row('garden').lifecycle, 'deleting', 'the deletion it names is shown');
    assert.equal(note(), 'Some projects could not be read again. Older rows are as read at 23:40.');
    assert.equal(status(), '2 projects found');
    // The registry's complete word for that profile: what it omits is gone, and a find may say no name matches.
    nav.refresh();
    await answer({ projects: [...feed, room('garden', 'Garden notes', { lifecycle: 'deleting' })], complete: true });
    assert.deepEqual(shown(), ['garden']);
    assert.equal(note(), '', 'a complete answer says nothing of a gap');
    await find('gardenz');
    assert.equal(note(), 'No project names contain “gardenz”.');
    nav.paint();
    nav.patch();
    await settle();
    assert.deepEqual([reads, pending.length], [5, 0], 'one read for the find and one for each announced change, none more');
});

test('a deletion that failed names its reason as the server wrote it; one under way is said in the page\'s own words', (t) => {
    const { nav, list, feed } = listOf(t);
    feed.splice(0, feed.length, { id: 'd', name: 'Draft room', chat_id: 32, lifecycle: 'deleting' },
        { id: 'q', name: 'Quill room', chat_id: 33, lifecycle: 'deleting', delete_error: '/Users/quill/keep is busy' });
    nav.paint();
    const said = (id) => {
        const status = list.children.find((node) => node.dataset.navProjectId === id).querySelector('.nav-project-deleting-status');
        return [status.textContent, status.title, status.hasAttribute('data-i18n-skip-attrs')];
    };
    assert.deepEqual(said('d'), ['Deleting…', 'Cancellation and cleanup are in progress', false]);
    assert.deepEqual(said('q'), ['Deleting…', '/Users/quill/keep is busy', true]);
});
