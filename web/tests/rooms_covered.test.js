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
        focusAfterProjectClosed() {}, primarySidebar: null, projectPanel: null, shownProjectId: null, fading: false, sheet: false });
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
