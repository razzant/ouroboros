import { pageLabel } from './pages.js';

// What a key names (capturePagePlace): a room is Main's page or a Project over it; every other key is a place, which opens
// in the window over the rooms (place_window.js).
const pageOf = (key) => (key.startsWith('project:') ? 'chat' : key.split(':')[0]);
const isRoom = (key) => pageOf(key) === 'chat';

/** A jump is a page layer, never another history. The shell supplies the page on top (`page`), the current retained place,
 * the leave guard and `leave`, which keeps what the room on screen holds (its selection) before a jump's blur would end
 * it; the destination commits synchronously with its return, after that guard has allowed the move. A place opened from a
 * room owes no return: closing its window is the way back. `uncovered()` settles once a room that a closing window still
 * covers can take the focus. */
export function createPageNavigation({ layers, page = () => 'chat', capture, canLeave, land = () => {}, leave = () => {},
    uncovered = () => null, doc = document } = {}) {
    let serial = 0;
    let pressed = null;
    const onPress = (event) => { pressed = event; };
    doc.addEventListener('click', onPress, true);

    function clear() {
        const returns = layers.returns();
        for (const layer of returns) layers.remove(layer.id);
        for (const layer of returns) layer.returnTo.release?.();
    }

    // A jump out of the window closes it, with the returns made in it: they go along and come back with their place.
    function takeReturns(origin) {
        const inner = layers.returns();
        if (!inner.length) return origin;
        for (const layer of inner) layers.remove(layer.id);
        const held = [origin, ...inner.map((layer) => layer.returnTo)];
        return { ...origin, retains: (el) => held.some((each) => each.retains?.(el)), release: () => held.forEach((each) => each.release?.()),
            restore: () => origin.restore(() => inner.forEach((layer) => layers.push(layer))) };
    }

    const currentPlace = (opener) => {
        // WebKit checkpoints microtasks between click listeners without focusing the pressed button.
        const target = pressed?.eventPhase ? pressed.target : null;
        return capture(opener || target?.closest?.('button, a, [role="button"], [role="tab"]') || target || doc.activeElement);
    };
    // The sidebar clears returns, and a place opened from a room owes none. Don't measure the entire outgoing page for a
    // bookmark it will never use.
    async function go(key, commit, { map = false, row = '', opener, origin, current = () => true, resume = false, continues = null } = {}) {
        const owes = map !== true && !(isRoom(page()) && !isRoom(key));
        origin = owes ? origin || currentPlace(opener) : null;
        const fromKey = pressed?.eventPhase ? pressed.detail === 0 : false;  // a key's click (Enter, Space) counts none
        // A source owns its claim until this commit; covering its room then transfers ownership to the destination.
        if (await canLeave(key) === false || !current()) return false;
        // A jump that continues another (`continues`: its claim, app.js; a door's landing following its row into another
        // room) is that one jump: its Back returns where the first was pressed, never through the room between. Only
        // the return layer that jump pushed is its own; one it found on screen belongs to an earlier visit.
        const through = continues?.layer && !map && layers.returnPage?.()?.id === continues.layer ? layers.returnPage() : null;
        const skipped = through ? origin : null;
        if (through) origin = through.returnTo;
        // A jump lets go of the page it leaves. A map choice is pressed in the sidebar or drawer, which stays: its row
        // keeps the focus, the opener a layer the commit opens gives it back to (layers.js), and the room it leaves
        // keeps its selection (WebKit drops a selection with the focus a blur takes from its room); a jump's room keeps
        // its own before that blur. A place opened over a room takes the focus itself.
        const left = owes && origin.key !== key;
        if (left) { leave(); doc.activeElement?.blur?.(); }
        let id = null, turned = false;
        // The returns change where the window stands as the destination needs it: the commit calls this once its layer is in
        // the stack or out of it, before the place hears that it is shown (one that moves no window need not). So a map
        // choice clears what the window holds, never what the room under it owes, and a place's own levels land above the
        // return it owes.
        const turn = () => {
            if (turned) return;
            turned = true;
            if (map === true) clear(); // sidebar/drawer; a section's own list and tabs keep the visit
            else if (!map && left) {
                id = `page-return-${++serial}`;
                layers.push({ id, page: true, modal: false, focus: false, opener: null,
                    returnTo: origin, destination: key, back: { label: origin.label, title: origin.title },
                    onClose: async (reason) => {
                        if (await canLeave(origin.key) === false) return false;
                        leave();
                        doc.activeElement?.blur?.();
                        const restored = layers.batch(() => {
                            layers.remove(id);
                            return origin.restore();
                        });
                        origin.release?.();
                        restored?.({ keyboard: ['keyboard', 'escape', 'shortcut'].includes(reason) });
                        return true;
                    } });
            }
            if (continues) continues.layer = id;
        };
        layers.batch(() => {
            if (through) layers.remove(through.id);  // its return is this jump's now
            if (left && !map && isRoom(key) && !isRoom(page())) origin = takeReturns(origin);
            commit(turn);
            turn();
            // A room stands as it was left, its draft and a wide block's sideways place with it; who jumps there places what it needs.
            if (!map && (left || !owes) && !row && !resume && !isRoom(key)) land();
        });
        skipped?.release?.();
        if (through && !id) origin.release?.();  // it came back where the first was pressed: nothing to return to
        // A jump made from a key leaves focus on the active layer's round Back (a row it asked for keeps its own), a
        // room's as soon as a closing window has uncovered it; a pointer's jump leaves focus where the page puts it.
        if (fromKey && id && !row) {
            const backId = layers.page?.()?.id || id, covered = uncovered();
            const toBack = () => doc.querySelector?.(`[data-shell-back][data-page-layer="${backId}"]`)?.focus?.({ preventScroll: true });
            if (covered) void covered.then((free) => free && toBack()); else toBack();
        }
        return true;
    }
    return { go, clear, capture: currentPlace, destroy: () => doc.removeEventListener('click', onPress, true) };
}

/** Capture what is on top, an open place or the room, from the existing page, level and reading owners; each return holds
 * its own retained snapshot. A place comes back over the room it lay over. */
export function capturePagePlace({ state, navState, settingsControls, dashboardControls, skillsControls,
    projectInstances, projectPanelTitle, rooms, mainChat, logsControls, restorePlaces, commitPage, doc = document }, opener) {
    const page = state.activePage, projectId = navState.activeProjectId, inRoom = page === 'chat';
    const settings = page === 'settings' ? settingsControls?.capture(opener) : null;
    const dashboard = page === 'dashboard' ? dashboardControls?.capture() : null;
    const skills = page === 'skills' ? skillsControls?.capture(opener) : null;
    const project = projectId ? { id: projectId, name: projectPanelTitle.textContent } : null;
    const root = inRoom && project ? projectInstances.get(projectId)?.page : doc.getElementById(`page-${page}`);
    const reading = restorePlaces.capture(root, opener);
    const feed = inRoom ? (project ? projectInstances.get(projectId) : mainChat)?.captureReading()
        : state.dashboardActiveSubtab === 'logs' && page === 'dashboard' ? logsControls?.captureReading() : null;
    const label = (inRoom && project?.name) || settings?.label || dashboard?.label || skills?.label || (inRoom ? 'Main' : pageLabel(page));
    return { key: inRoom && project ? `project:${projectId}` : settings ? `settings:${state.settingsPath}`
        : dashboard ? `dashboard:${state.dashboardActiveSubtab}` : skills?.key || page, label, title: settings?.title || dashboard?.title || skills?.title || label,
        retains: settings?.retains || skills?.retains, release: settings?.release || skills?.release,
        restore(turn) {
            // The room itself, or the one the place lay over where another is on screen now: that one goes first.
            const room = inRoom || navState.activeProjectId !== projectId;
            commitPage(page, { reveal: true, closeProject: room, enter: () => {
                settings?.restore();
                dashboard?.restore();
                skills?.restore();
                if (!inRoom) rooms.settle(projectId, undefined, false);  // still on its way out: the same room stays
                if (room && project && projectInstances.has(projectId)) {
                    navState.activeProjectId = projectId;
                    projectPanelTitle.textContent = projectPanelTitle.title = project.name;
                    projectInstances.get(projectId).page.hidden = false;
                    if (inRoom) rooms.show(projectId);  // under a place the shell's sync wakes it, where it may live there
                }
            } }, turn);
            return (input) => { reading(input); feed?.(); };
        } };
}

/** The boot fragment names an injected page, once; navigation never writes a route back into the address. */
export function openInitialPage(showPage, current, win = window, doc = document) {
    const name = String(win.location.hash || '').replace(/^#/, '').trim();
    if (name && name !== current && doc.getElementById(`page-${name}`)) showPage(name, { map: true });
}

/** Section levels stay with their owner; crossing pages asks each registered leave guard in order. */
export async function canLeavePage(key, state, handlers) {
    const to = pageOf(key);
    if (to === state.activePage) return true;
    for (const handler of handlers) if (await handler({ from: state.activePage, to }) === false) return false;
    return true;
}
