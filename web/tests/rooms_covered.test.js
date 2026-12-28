// What the shell tells its two rooms on screen at every navigation (app.js `covered`, `mayLive`, `coverRooms`): an open place
// covers both, a Project that takes the whole column Main alone; and which of them go on living there: every room under a
// place's window, none under a phone's sheet. app.js is a boot script, so its functions run here lifted out of its source,
// over the real owner of the rooms' lives.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { createRoomRetirement } from '../modules/room_retire.js';

const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8').replace(/\r\n?/g, '\n');
const lift = (name) => source.match(new RegExp(`^function ${name}\\([^\\n]*\\{[\\s\\S]*?^}`, 'm'))[0];

test('each navigation tells the rooms on screen what covers them, and which of them rest under it', () => {
    const back = [], left = [], room = (id) => ({ id, page: { hidden: false, dataset: {}, contains: () => false },
        ws: { paused: false, pause() { this.paused = true; }, resume() { this.paused = false; } }, leave: (under) => left.push([id, under]) });
    const mainChat = room('main'), nova = room('nova'), projectInstances = new Map([['nova', nova]]);
    const context = vm.createContext({ state: {}, navState: { mobileDrawerOpen: false }, mainChat, projectInstances,
        rooms: createRoomRetirement({ instances: projectInstances }), roomCoversMain: () => context.column,
        enterMain: (how) => back.push(['main', how]), freshProjectRow: (row) => row, landInProject: (row) => back.push([row.id, 'lands']),
        // The window (place_window.js): it covers until its way out has ended, and may have opened as a sheet.
        placeWindow: { isOpen: () => context.state.activePage !== 'chat', covers: () => placeOpen() || context.fading, asSheet: () => context.sheet,
            gone: () => null, arrived: () => null, giveBack() {} },
        document: { hidden: false, body: { classList: { toggle() {} } }, querySelectorAll: () => [] },
        // The rest of the same sync, not asked about here.
        shellMotion: { syncRoom: () => false, settled: () => null }, layers: { batch() {} }, projectsNav: { markPinGroup() {} },
        isStackLayout: () => false, syncDrawerScrim() {}, syncSidebarInert() {}, updateUnreadBadge() {}, shownRoom: () => null,
        focusAfterProjectClosed() {}, primarySidebar: null, projectPanel: null, shownProjectId: null, syncs: 0, fading: false, sheet: false });
    const placeOpen = () => context.state.activePage !== 'chat';
    vm.runInContext(['syncNavigationState', 'syncMainLifetime', 'syncProjectLifetime', 'roomsOnScreen', 'underProject', 'covered', 'mayLive',
        'coverRooms'].map(lift).join('\n'), context);
    for (const [what, page, project, { column = false, sheet = false, fading = false }, covered, resting, returned = []] of [
        ['Main alone', 'chat', null, {}, [], []],
        ['a Project beside Main', 'chat', 'nova', {}, [], []],
        ['a window over both', 'settings', 'nova', {}, ['main', 'nova'], []],
        ['closed, on its way out', 'chat', 'nova', { fading: true }, ['main', 'nova'], []],
        ['gone: both went on living, and nothing returns', 'chat', 'nova', {}, [], []],
        ['a Project that takes the column', 'chat', 'nova', { column: true }, ['main'], ['main']],
        ['a window over that Project', 'settings', 'nova', { column: true }, ['main', 'nova'], ['main']],
        ['another place in the same window', 'files', 'nova', { column: true }, ['main', 'nova'], ['main']],
        ['the Project again', 'chat', 'nova', { column: true }, ['main'], ['main']],
        ['a sheet over the Project', 'settings', 'nova', { column: true, sheet: true }, ['main', 'nova'], ['main', 'nova']],
        ['the Project back from under it', 'chat', 'nova', { column: true, sheet: true }, ['main'], ['main'], [['nova', 'lands']]],
        ['Main again', 'chat', null, { column: true }, [], [], [['main', 'return']]],
        ['a sheet over Main', 'settings', null, { sheet: true }, ['main'], ['main']],
        ['Main back from under it', 'chat', null, { sheet: true }, [], [], [['main', 'return']]],
    ]) {
        context.state.activePage = page; context.navState.activeProjectId = project;
        Object.assign(context, { column, sheet, fading });
        context.syncNavigationState();
        const named = (says) => [mainChat, nova].filter(says).map(({ id }) => id);
        assert.deepEqual([named(({ page: root }) => root.dataset.covered !== undefined), named(({ ws }) => ws.paused), back.splice(0)],
            [covered, resting, returned], what);
    }
    assert.deepEqual(left, [['main', 'room'], ['nova', 'place'], ['main', 'place']],
        'each hears once a rest what it rests under: a place keeps more of the room than a Project does (chat.js)');
});

test('what came to a living Main under a window is met once as the window has gone: the start\'s landing, or a return', async () => {
    for (const [what, { closed, unread = 2, came = true, opening = false, project = null, sheet = false }, entered, stillOpening] of [
        ['a revision came', { closed: true }, ['return'], false],
        ['unread since before the place opened: it stands as it was, and nothing is asked', { closed: true, came: false }, [], false],
        ['the start\'s own landing waited', { closed: true, opening: true }, ['land'], true],  // enterMain ends it
        ['nothing came: nothing is asked', { closed: true, unread: 0, opening: true }, [], true],
        ['a jump lands by itself', { closed: false, opening: true }, [], false],
        ['no window closed', { closed: null, opening: true }, [], true],
        ['a Project over Main', { closed: true, project: 'nova' }, [], false],
        ['a sheet, under which Main rested and has returned', { closed: true, sheet: true }, [], false],
    ]) {
        const mainChat = { id: 'main', page: { dataset: {} } }, nova = { id: 'nova' }, how = [], projectInstances = new Map([['nova', nova]]);
        const context = vm.createContext({ state: { activePage: 'chat', mainVisibleRevision: 9 }, revisionUnder: came ? 7 : 9, navState: { mobileDrawerOpen: false, activeProjectId: project }, mainChat, projectInstances,
            enterMain: (each) => how.push(each), mainUnreadCount: () => unread, roomCoversMain: () => false,
            placeWindow: { isOpen: () => false, covers: () => false, asSheet: () => sheet, gone: () => null, arrived: () => null, giveBack: () => closed },
            document: { hidden: false, body: { classList: { toggle() {} } }, querySelectorAll: () => [] },
            shellMotion: { syncRoom: () => false, settled: () => null, afterExposure() {} }, layers: { batch() {} }, projectsNav: { markPinGroup() {} },
            rooms: { exits: () => [], rememberSelection() {}, restoreSelection() {} }, isStackLayout: () => false, syncMainLifetime() {}, syncProjectLifetime() {}, coverRooms() {},
            syncDrawerScrim() {}, syncSidebarInert() {}, updateUnreadBadge() {}, shownRoom: () => (project ? nova : mainChat), focusAfterProjectClosed() {},
            primarySidebar: null, projectPanel: null });
        vm.runInContext(`let shownProjectId = null, syncs = 0, mainOpening = ${opening}; globalThis.opening = () => mainOpening;\n${lift('syncNavigationState')}`, context);
        context.syncNavigationState();
        await new Promise((done) => setImmediate(done));
        assert.deepEqual([how, context.opening()], [entered, stillOpening], what);
    }
});

// A door into a conversation syncs twice while its place folds away: the way back to the room, then the jump in it. The second
// commit supersedes the first one's inert release (layers.js), and a focus asked for before that release lands nowhere.
test('a room is uncovered once, by the last navigation on the way, after the inert it lay under is released', async () => {
    let gone; const out = new Promise((done) => { gone = done; }), said = [];
    const mainChat = { id: 'main', page: { dataset: {} } };
    const context = vm.createContext({ state: { activePage: 'chat' }, navState: {}, mainChat, projectInstances: new Map(), mainUnreadCount: () => 0, roomCoversMain: () => false,
        placeWindow: { isOpen: () => false, covers: () => false, asSheet: () => true, gone: () => out, arrived: () => null, giveBack: () => (said.push('focus'), false) },
        document: { hidden: false, body: { classList: { toggle() {} } }, querySelectorAll: () => [] },
        shellMotion: { syncRoom: () => false, settled: () => null, afterExposure() {} }, projectsNav: { markPinGroup() {} },
        layers: { batch(_, { inertAfter }) { const mine = this.last = {}; void inertAfter.then(() => { if (this.last === mine) said.push('released'); }); } },
        rooms: { exits: () => [], rememberSelection() {}, restoreSelection() {} }, isStackLayout: () => true, syncMainLifetime() {}, syncProjectLifetime() {},
        coverRooms: () => said.push('uncovered'), syncDrawerScrim() {}, syncSidebarInert() {}, updateUnreadBadge() {}, shownRoom: () => mainChat,
        focusAfterProjectClosed() {}, primarySidebar: null, projectPanel: null });
    vm.runInContext(`let shownProjectId = null, syncs = 0, mainOpening = false;\n${lift('syncNavigationState')}`, context);
    context.syncNavigationState();
    context.syncNavigationState();
    said.length = 0;  // each sync says it once at its own start, when the window covers still
    gone();
    await new Promise((done) => setImmediate(done));
    assert.deepEqual(said, ['released', 'uncovered', 'focus']);
});

test('a room under setup earns no read, and the shell is asked of the cover it has to give the read back for', () => {
    // Setup makes the whole app inert (onboarding_overlay.js). The shell offers a withheld read again only when it was
    // the one that withheld it (shell_motion.js `modalCovers`), so it is asked first.
    let up = true, asked = 0;
    const page = { isConnected: true, hidden: false, closest: () => (up ? {} : null) };
    const context = vm.createContext({ state: { activePage: 'chat' }, navState: {}, mainChat: { page }, projectPanel: null,
        shellMotion: { coversReading: () => { asked += 1; return up; } } });
    vm.runInContext(lift('isReadExposed'), context);
    assert.deepEqual([context.isReadExposed(page), asked], [false, 1]);
    up = false;
    assert.equal(context.isReadExposed(page), true);
});

test('every way into a place keeps the words marked in the room; another press ends them', () => {
    const block = (start) => { const from = source.indexOf(`\n${start}`); return source.slice(from + 1, source.indexOf('\n', source.indexOf('}, { capture: true', from))); };
    const line = source.match(/^bindDocumentSelectionDismissal\(.*$/m)[0];
    const kept = [], ended = [], room = {};
    let press, dismissed;
    const context = vm.createContext({ document: { addEventListener: (_type, run) => { press = run; } }, roomsOnScreen: () => [room], mainChat: room,
        ordinaryPress: ({ pointerType }) => pointerType === 'mouse', bindDocumentSelectionDismissal: (_doc, { onPress }) => { dismissed = onPress; },
        rooms: { rememberSelection: (each) => kept.push(each), forgetShownSelections: () => ended.push(1) } });
    vm.runInContext(`${block('let placePressed')}\n${line}`, context);
    for (const [selector, pointerType, keeps] of [
        ['[data-nav-page="settings"]', 'mouse', true], ['[data-mobile-nav-toggle]', 'mouse', true], ['.chat-budget-pill', 'mouse', true],
        ['[data-mobile-nav-toggle]', 'touch', true], ['[data-nav-page="chat"]', 'mouse', false], ['[data-project-id]', 'mouse', false]]) {
        const names = selector.startsWith('[data-nav-page') ? ['[data-nav-page]'] : [selector];
        const control = { matches: (asked) => asked.split(', ').some((each) => (each.includes(':not(') ? selector === '[data-nav-page="settings"]' : names.includes(each))) };
        press({ pointerType, target: { closest: (asked) => (asked.split(', ').some((each) => names.includes(each)) ? control : null) } });
        if (pointerType === 'mouse') dismissed();
        assert.deepEqual([kept.splice(0).length, ended.splice(0).length], keeps ? [1, 0] : [0, 1], `${selector} by ${pointerType}`);
    }
});
