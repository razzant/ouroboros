// What the shell tells its two rooms on screen at every navigation (app.js `covered`, `mayLive`, `coverRooms`): an open place
// covers both, a Project that takes the whole column Main alone. app.js is a boot script, so its functions run here lifted
// out of its source, over the real owner of the rooms' lives.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { createRoomRetirement } from '../modules/room_retire.js';

const source = readFileSync(new URL('../app.js', import.meta.url), 'utf8').replace(/\r\n?/g, '\n');
const lift = (name) => source.match(new RegExp(`^function ${name}\\([^\\n]*\\{[\\s\\S]*?^}`, 'm'))[0];

test('each navigation tells the rooms on screen what covers them, and Main rests under it', () => {
    const room = (id) => ({ id, page: { hidden: false, dataset: {}, contains: () => false },
        ws: { paused: false, pause() { this.paused = true; }, resume() { this.paused = false; } } });
    const mainChat = room('main'), nova = room('nova'), projectInstances = new Map([['nova', nova]]);
    const context = vm.createContext({ state: {}, navState: { mobileDrawerOpen: false }, mainChat, projectInstances,
        rooms: createRoomRetirement({ instances: projectInstances }), roomCoversMain: () => context.column, enterMain() {},
        document: { hidden: false, body: { classList: { toggle() {} } }, querySelectorAll: () => [] },
        // The rest of the same sync, not asked about here.
        shellMotion: { syncScene: () => false, settled: () => null }, layers: { batch() {} }, projectsNav: { markPinGroup() {} },
        isStackLayout: () => false, syncDrawerScrim() {}, navRowFor: (page) => page, updateUnreadBadge() {},
        focusAfterProjectClosed() {}, primarySidebar: null, projectPanel: null, shownProjectId: null });
    vm.runInContext(['syncNavigationState', 'syncMainLifetime', 'covered', 'mayLive', 'coverRooms'].map(lift).join('\n'), context);
    for (const [what, page, project, column, covered, resting] of [
        ['Main alone', 'chat', null, false, [], []],
        ['a Project beside Main', 'chat', 'nova', false, [], []],
        ['a Project that takes the column', 'chat', 'nova', true, ['main'], ['main']],
        ['a place over that Project', 'settings', 'nova', true, ['main', 'nova'], ['main']],
        ['a place over Main', 'settings', null, true, ['main', 'nova'], ['main']],  // a room away hears nothing more
        ['the Project again', 'chat', 'nova', true, ['main'], ['main']],
        ['Main again', 'chat', null, true, [], []],
    ]) {
        context.state.activePage = page; context.navState.activeProjectId = project; context.column = column;
        context.syncNavigationState();
        const named = (says) => [mainChat, nova].filter(says).map(({ id }) => id);
        assert.deepEqual([named(({ page: root }) => root.dataset.covered !== undefined), named(({ ws }) => ws.paused)],
            [covered, resting], what);
    }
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
