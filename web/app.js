/** Web UI orchestrator: shared state, navigation, page init, WS startup. */

import { createWS } from './modules/ws.js';
import { apiClient, apiFetch, fetchJson } from './modules/api_client.js';
import { documentScope, forgetProjectPreviews, forgetUnlistedProjectPreviews, previewsRefused, provenScope } from './modules/chat_preview.js';
import { loadVersion } from './modules/utils.js';
import { bindScrollFade, replaceScrollFade } from './modules/scroll_fade.js';
import { initChat, createChatInstance } from './modules/chat.js';
import { bindChatSearchKeys } from './modules/chat_search.js';
import { createStateSnapshotSequencer, heldProjectChatIds, readStateSnapshot } from './modules/state_snapshots.js';
import { IDLE_SUMMARY, buildProjectActivityIndex, markWords, pictureOwner, reconcileProjectRooms } from './modules/project_activity.js';
import { markView, paintStatusMark, syncMarkPhases } from './modules/status_mark.js';
import { createProjectsNav, whenWords } from './modules/projects_nav.js';
import { bindRowMenuGesture } from './modules/row_menu_gesture.js';
import { initFiles } from './modules/files.js';
import { initCircles } from './modules/circles.js';
import { draftPort, getContributions, widgetCardOf } from './modules/contributions.js';
import { modelCatalog } from './modules/model_catalog_store.js';
import { bridgeContributedActions } from './modules/message_actions.js';
import { registerMessageShare } from './modules/message_share.js';
import { startHostModules } from './modules/host_modules.js';
import { getHolds, reportFoundHolds } from './modules/holds.js';
import { startVoice } from './modules/voice_controls.js';
import { projectRoomOptions, startConversations } from './modules/conversation_controls.js';
import { createNotificationActivation, getNotifier } from './modules/notifications.js';
import { showToast } from './modules/toast.js';
import { captureObserverMode, noteReadAhead, onReadAheadChange, ownerReads, peerAway, readAheadFor, unreadCount } from './modules/read_ahead.js';
import { bindPeerVisit } from './modules/peer_faces.js';
import { openNewProjectDialog, openProjectRowMenu, repositionProjectRowMenu } from './modules/project_create.js';

import { initLogs } from './modules/logs.js';
import { initEvolution } from './modules/evolution.js';
import { initSettings } from './modules/settings.js';
import { initCosts } from './modules/costs.js';
import { initSkills } from './modules/skills.js';
import { initWidgets } from './modules/widgets.js';
import { initUpdates } from './modules/updates.js';
import { initActivity } from './modules/activity.js';
import { initConsciousnessDashboard } from './modules/consciousness_dashboard.js';
import { initUpdateStatus } from './modules/update_status.js';
import { getInterfaceSize } from './modules/interface_size.js';
import { initDashboard } from './modules/dashboard.js';
import { initStorage } from './modules/storage.js';
import { SHELL_ICONS } from './modules/page_icons.js';
import { leadHeadWithFind, mountNavRail, navRowFor, pageById, renderNavRows, renderProjectsHeader } from './modules/pages.js';
import { bindPageBack, renderPageHeader } from './modules/page_header.js';
import { createRoomHeader, panicButtonHtml } from './modules/chat_header.js';
import { bindKeyboardViewport } from './modules/keyboard_viewport.js';
import { isCoarsePointer, isStackLayout, measurePinnedBars, onLayoutChange, roomCoversMain } from './modules/layout.js';
import { createLayerStack } from './modules/layers.js';
import { afterMotion, reducedMotion } from './modules/motion.js';
import { createShellMotion } from './modules/shell_motion.js';
import { createRoomRetirement, roomSocket } from './modules/room_retire.js';
import { initPagePlaces } from './modules/page_places.js';
import { capturePagePlace, createPageNavigation, canLeavePage, openInitialPage } from './modules/page_navigation.js';
import { setupResizablePanels } from './modules/panel_widths.js';
import { createTelegramHost } from './modules/host_telegram.js';
import { DRAWER_DRAG, bindDrawerDrag } from './modules/drawer_drag.js';
import { haptic } from './modules/haptics.js';

import { fmt, markBootRead, pendingBootRead, refreshDictionary, setLanguage, storedLanguage, tr } from './modules/i18n.js';
import { initOnboardingOverlay } from './modules/onboarding_overlay.js';
import { installAltMenuSuppression, installDesktopShellLinkInterceptor } from './modules/ui_helpers.js';
import { bindDocumentSelectionDismissal, ordinaryPress } from './modules/selection_lifecycle.js';
import { watchSegmentFills } from './modules/segment_fill.js';

// A view opened with `?observer=1` reads nothing for the owner (read_ahead.js; DESIGN "Unread"): taken before any read.
captureObserverMode();

const state = {
    messages: [],
    logs: [],
    dashboard: {},
    activeFilters: { tools: true, llm: true, errors: true, tasks: true, system: true, consciousness: true },
    // Main's number (DESIGN "Unread"): its room revision from each state snapshot against the shared read cursor,
    // null until known; the comparison a Project row makes (owner Q1 = B, 19.10.2026).
    mainVisibleRevision: null,
    mainSeenRevision: null,
    mainSeenLoaded: false,
    activePage: 'chat',
    settingsPath: '',
    dashboardActiveSubtab: 'activity',  // the Dashboard's first page until one is chosen (dashboard.js DASHBOARD_TABS)
    // Project-thread isolation SSOT for the live WS fan-out. Initialized to an
    // empty Set (never undefined) so chat.js::isMyThread is deterministic before
    // the first /api/state response; populated by renderProjectsNav.
    projectChatIds: new Set(),
    // Number of active/deleting registry Projects; null when the serving core cannot provide it.
    projectListableCount: null,
};

// Connect only after modules register listeners.
const ws = createWS();
// Loopback-only debug hook: the Playwright leak test counts live ws listeners
// through this handle (the module-scoped `ws` is unreachable from page.evaluate).
window.__ouroWs = ws;
const beforePageLeaveHandlers = [];
let settingsControls = null;
let dashboardControls = null;
let logsControls = null;
let skillsControls = null;
const navState = {
    activeProjectId: null,
    mobileDrawerOpen: false,
};
let projectNavigationGeneration = 0;
// The one stack of layers over the room (layers.js): the drawer and the Project panel register here, so Escape,
// the scrim, ×, the system Back and Telegram's Back all close exactly one layer, the top one. It is the shell's: a
// place's sheet, opened from any page, joins it too (`shellLayers()`).
const layers = createLayerStack({ shell: true });
// Loopback-only debug hook, like __ouroWs: browser tests read the stack through it.
window.__ouroLayers = layers;
// Every moving mark on the page rides one wave (status_mark.js), for the page's life.
syncMarkPhases(document);
// What the owner scrolled keeps its place while hidden (page_places.js), registered before any page's own show handler.
const restorePlaces = initPagePlaces();
const pageNavigation = createPageNavigation({ layers, capture: opener => capturePagePlace({
    state, navState, settingsControls, dashboardControls, skillsControls, projectInstances, projectPanelTitle,
    rooms, mainChat, logsControls, restorePlaces, commitPage,
}, opener), canLeave: key => canLeavePage(key, state, beforePageLeaveHandlers), land: () => restorePlaces.land(document.querySelector('.page.active')),
leave: () => rooms.rememberSelection(shownRoom()) });
bindPageBack({ layers, currentHeader: () => navState.activeProjectId
    ? document.querySelector('.project-panel-bar') : document.querySelector(`#page-${state.activePage} > .app-page-header`) });
const primarySidebar = document.getElementById('primary-sidebar');
// The phone shell's motion between places (shell_motion.js): presentation only.
const shellMotion = createShellMotion({ content: document.getElementById('content'),
    isStack: () => isStackLayout() });
// The places come from the one registry (pages.js): Main into the pinned head, the tools into the rail beside the
// Projects (owner 24.11), and the version row into the column's own one-line foot after the Projects list (owner
// 25.11): the version never wraps the rail's glyphs. Nothing below looks a row up before this.
primarySidebar?.querySelector('.sidebar-head')?.insertAdjacentHTML('beforeend', renderNavRows('head'));
// The rail holds the sections at its top and the system rows at its foot; a document that holds a rail, a retained
// foot or a version row gets it composed by mountNavRail (pages.js) — the retained version row moves into the
// column's foot after the Projects, v7.7.0's replaced Utilities group leaves: one set stands.
if (primarySidebar?.querySelector('.nav-rail, .sidebar-foot, #nav-version')) mountNavRail(primarySidebar);
leadHeadWithFind(primarySidebar);  // Find a project and + lead the head before it is measured (pages.js)
measurePinnedBars(primarySidebar);  // a short window's row scroll margin under its pinned head
// A short window scrolls the whole column: rows that wait past a pinned bar fade under it (style.css), as the list's do.
if (primarySidebar) bindScrollFade(primarySidebar);
const navProjectsHeader = primarySidebar?.querySelector('.nav-projects-header');
if (navProjectsHeader) navProjectsHeader.innerHTML = renderProjectsHeader();
const navDrawerBackdrop = document.getElementById('nav-drawer-backdrop');
const projectPanelBackdrop = document.getElementById('project-panel-backdrop');
const projectPanel = document.getElementById('project-panel');
// The Project panel's bar is the page header (DESIGN "Page header"): name · status, consciousness chip … Panic ×.
projectPanel?.insertAdjacentHTML('afterbegin', renderPageHeader({
    title: '',
    titleId: 'project-panel-title',
    named: false,
    showMobileNav: false,
    variant: 'project',
    className: 'project-panel-bar project-inspector-header',
    roomEdge: true,
    trailingHtml: `${panicButtonHtml()}<button id="project-panel-close" class="shell-icon-control project-panel-close" type="button" title="Close project thread" aria-label="Close project thread">${SHELL_ICONS.close}</button>`,
}));
const projectHeader = createRoomHeader({ bar: projectPanel?.querySelector('.project-panel-bar'), ws, openDashboardTab, refreshState: refreshProjectsNav });
const projectPanelBody = document.getElementById('project-panel-body');
const projectPanelTitle = document.getElementById('project-panel-title');
projectPanelTitle?.setAttribute('dir', 'auto');  // its own direction: an RTL interface keeps an LTR name's start
const navProjects = document.getElementById('nav-projects');
const navProjectsList = document.getElementById('nav-projects-list');
const navMainRow = primarySidebar?.querySelector('.nav-row-main');
// The Projects list is the column's one scroller: rows that wait past an edge fade under it (style.css .scroll-fade-y).
navProjectsList?.classList.add('scroll-fade-y');
if (navProjectsList) bindScrollFade(navProjectsList);
// A Project row holds messages past the shared cursor, less those read in another room (DESIGN "Unread").
const projectUnread = (row) => unreadCount(row.visible_revision, state.projectSeenRevision?.[row.id], readAheadFor(row.chat_id)) > 0;
// The Projects list (projects_nav.js): the feed's rows as renderProjectsNav decides them (with their state read's
// generation and the state's complete set of Project rooms), and, when the owner asks, every older Project by its
// name or by Show more; a row opens through openProjectPanel. Its own list reads and confirmed changes take their
// order from the same sequencer (`begin()` only numbers; it starts no read). An older room a find or browse shows is
// counted while shown (its row's mark and the ☰'s; `onShown` reads nothing) and another client's read of it is asked
// after.
const projectsNav = createProjectsNav({ header: navProjectsHeader, list: navProjectsList,
    feed: () => lastProjectRows, feedOrder: () => projectsFeedOrder,
    nextOrder: () => stateSnapshots.begin().generation,
    reserved: () => state.projectChatIds, listableCount: () => state.projectListableCount,
    activeId: () => navState.activeProjectId, messagesRevision: () => state.projectMessagesRevision,
    readList: readProjectList,
    isUnread: projectUnread,
    onListRead: () => { mergeProjectSeenRevisions(); if (projectsNav.unreadRows().length) refreshSharedProjectSeen(); },
    onShown: () => { patchProjectActivityMarkers(); },
    open: (project, { pointer }) => openProjectPanel(project, { openOnly: true, pointer, map: true }), openMenu: openProjectMenu,
    pin: setProjectPin, isPinPending: (id) => pendingProjectPins.has(id) });
const projectInstances = new Map();
const projectPaintRequests = new Map();
// The question reveal the current showing is still making (revealProjectQuestion):
// no read decides during it. A close or another showing retires it.
const projectReveals = new Map();
let knownProjectsJson = '';
let lastProjectRows = [];
let projectsFeedOrder = 0;  // the generation of the state read that carried `projects`, set with those rows
const pendingProjectPins = new Set();
let projectRooms = new Map();
// The facts the rooms were last read from (`{}` while unconfirmed), read again for a new interface language (below): not
// the sequencer's latest(), which a confirmed pin's retire() clears while the rooms stand.
let projectRoomFacts = {};
let projectActivityIndex = buildProjectActivityIndex();
let activitySocketDisconnected = false;
const navToggleNames = new WeakMap();  // each ☰'s last written name (paintNavToggles)
const MAIN_ROW_TITLE = pageById('chat').hint;  // the card's own tooltip (pages.js), under what its dot adds
let mainRowTitle = MAIN_ROW_TITLE;  // the tooltip last written on Ouroboros's card (paintMainRow)
let shownProjectId = null;  // the Project the last navigation sync showed, so a close is told from no change
let focusedProjectRow = null;
document.addEventListener('focusin', (event) => {
    focusedProjectRow = event.target.closest?.('[data-nav-project-id]') ? event.target : null;
});
// The place the last navigation sync showed: the room a handover leaves (shell_motion.js).
let lastScene = { page: 'chat', project: null };
// The running exit of a closed Project's panel: every sync during it waits for this one motion; an open, or a new layout
// (its own motion), voids it, and a voided exit puts nothing away.
let panelExit = null;
let releaseMobileKeyboardForDrawer = () => {};

// The room on screen when the chat page shows: the open Project's, else Main.
const shownRoom = () => (navState.activeProjectId ? projectInstances.get(navState.activeProjectId) : mainChat);

function setMobileDrawerOpen(open, { sync = true } = {}) {
    const nextOpen = Boolean(open);
    if (nextOpen) {  // the room keeps its selection before the drawer makes it inert; the keyboard is released
        rooms.rememberSelection(shownRoom());
        releaseMobileKeyboardForDrawer();
    }
    navState.mobileDrawerOpen = nextOpen;
    if (sync) syncNavigationState();
}

async function showPage(name, options = {}) {
    const pageName = String(name || '').trim();
    if (!document.getElementById(`page-${pageName}`)) return false;
    const navigation = options.closeProject === false ? projectNavigationGeneration : ++projectNavigationGeneration;
    return pageNavigation.go(options.key || pageName, () => commitPage(pageName, options), {
        ...options, current: () => navigation === projectNavigationGeneration && (options.current?.() ?? true),
    });
}

function commitPage(pageName, options = {}) {
    const changingPage = state.activePage !== pageName;
    if (changingPage) {
        // Main behind another page: a document it opened closes, what it plays goes on; a Project over it keeps its
        // selection now, as the page shown next takes focus (which ends a selection in WebKit).
        if (state.activePage === 'chat') { mainChat?.closeTransient?.(); rooms.suspend(mainChat); rooms.rememberSelection(projectInstances.get(navState.activeProjectId)); }
        restorePlaces.take();  // the scrolls of the page going, still waiting for their frame (page_places.js)
        document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
        document.getElementById(`page-${pageName}`)?.classList.add('active');
        state.activePage = pageName;
    }
    if (changingPage || options.peerMain === true) window.dispatchEvent(new CustomEvent('ouro:page-shown', {
        detail: { page: pageName, reveal: Boolean(options.reveal), ...(options.peerMain === true ? { peerMain: true } : {}) },
    }));
    if (changingPage) updateUnreadBadge();  // Main's number shows only away from Main
    // Main pressed again while it is the page shown is an opening; shown from elsewhere it is a return (enterMain).
    if (pageName === 'chat' && !changingPage && options.closeProject !== false && !options.reveal) enterMain('land');
    if (options.closeProject !== false) closeProjectPanel({ sync: false, reveal: options.reveal });
    if (options.closeDrawer !== false) navState.mobileDrawerOpen = false;
    options.enter?.();
    if (options.sync !== false) syncNavigationState();
}

async function openSettings(path = '', options = {}) {
    return settingsControls ? settingsControls.open(path, options) : showPage('settings');
}
const openExtensions = (path = '', options = {}) => (skillsControls ? skillsControls.open(path, options) : showPage('skills'));

async function openDashboardTab(tabName, options = {}) {
    return showPage('dashboard', { ...options, key: `dashboard:${tabName}`,
        enter: () => dashboardControls?.activateTab(tabName, options) });
}
// A line elsewhere that points at a Dashboard tab (a quiet place's sheet at Consciousness) asks for it by this event.
window.addEventListener('ouro:open-dashboard', (event) => { void openDashboardTab(String(event.detail?.tab || 'activity')); });
window.addEventListener('ouro:update-mark', () => paintNavToggles());

// Main's unread standalone messages, the count a Project's revision gives; unknown counts none.
function mainUnreadCount() {
    const { mainVisibleRevision: revision, mainSeenRevision: seen } = state;
    return Number.isSafeInteger(revision) && Number.isSafeInteger(seen) ? unreadCount(revision, seen, readAheadFor(1)) : 0;
}

// Main is the room on screen only while its page is shown with no Project over it: a covered or dimmed Main's new
// messages count on its row and in ☰'s dot (DESIGN "Shell"), where the owner sees them from the Project.
function mainOnScreen() {
    return state.activePage === 'chat' && !navState.activeProjectId;
}

function updateUnreadBadge() {
    const btn = document.querySelector('[data-nav-page="chat"]');
    let badge = btn?.querySelector('.unread-badge');
    const count = mainOnScreen() ? 0 : mainUnreadCount();
    btn?.toggleAttribute('data-main-unread', count > 0);
    if (count > 0) {
        if (!badge) {
            badge = document.createElement('span');
            badge.className = 'unread-badge';
            (btn.querySelector('.nav-ouro-line1') || btn).appendChild(badge);
        }
        badge.textContent = count > 99 ? '99+' : String(count);
    } else if (badge) {
        badge.remove();
    }
    paintNavToggles();
}

// Main's first known snapshot seeds a never-set cursor; arrivals after it still need a covering paint.
let mainBaselineRevision = null, mainSeedWrite = null;
let mainOpening = true;  // the app's start opens Main once, unless the reader moved it first (DESIGN "Unread")
function observeMainRevision(revision) {
    if (Number.isSafeInteger(revision)) state.mainVisibleRevision = revision;
    if (!Number.isSafeInteger(state.mainVisibleRevision)) return;
    mainBaselineRevision ??= state.mainVisibleRevision;
    if (document.hidden || document.hasFocus?.() === false) return void updateUnreadBadge();
    // A cursor no read has answered yet is unknown, not unset: read it again, set nothing.
    if (!state.mainSeenLoaded) { refreshSharedProjectSeen(); return; }
    if (state.mainSeenRevision === null) void seedMainCursor();
    else if (mainUnreadCount() > 0) {
        refreshSharedProjectSeen();
        if (mainOpening) enterMain('land'); else void acknowledgeMainAfterPaint();
    }
    mainOpening = false;
    updateUnreadBadge();
}

// Every way onto Main but a reveal (a task's place, its own anchor) passes here (DESIGN "Unread"). An opening (`land`:
// the app's start, Main pressed again while shown) lands an unread Main on its newest arrival; a notification leads to
// the present, unread on that arrival. A return (from another page, a Project closed over it, a window shown again) is
// chat.js `resume`: left following, that same landing; left in older history, its place, ↓ marked and unread.
function enterMain(how = 'return', offerRead = true) {
    const shown = mainOnScreen(), unread = shown && mainUnreadCount() > 0;
    // A return keeps its place (owner, 7 Nov 2026): `|| (how === 'return' && unread)` appended here would land every
    // unread return instead, as #2911 alone did; a window shown again keeps its place either way.
    const lands = how === 'land' || how === 'notification';
    if (!lands) void mainChat?.resume?.(unread);
    else if (unread || how === 'notification') void mainChat?.showLatest?.({ arrive: unread });
    // Its read is offered only while Main is the room on screen. Back from away, its return read is still out: a paint
    // now would decide before what came is drawn, so the read waits for its reader at the newest message (chat.js).
    if (shown && offerRead) void acknowledgeMainAfterPaint();
}

// The shared cursor only moves forward here (a stale answer never revives a read number). Only an answer that
// carries the key knows it: a failed read leaves it unknown, and an unknown cursor is never initialized.
function mergeMainSeenRevision(prefs) {
    if (!prefs || typeof prefs !== 'object' || !('main_seen_revision' in prefs)) return false;
    noteReadAhead(prefs);  // what the owner read in full in another room (read_ahead.js)
    state.mainSeenLoaded = true;
    const value = prefs.main_seen_revision;
    const advanced = Number.isSafeInteger(value) && value > (state.mainSeenRevision ?? -1);
    if (advanced) state.mainSeenRevision = value;
    updateUnreadBadge();
    return advanced;
}

async function markMainViewed(revision) {
    if (!ownerReads() || document.hidden || document.hasFocus?.() === false || mainChat?.archiveOpen?.()) return false;
    try {
        const prefs = await fetchJson('/api/ui/preferences', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ main_seen_revision: Math.max(0, Number(revision) || 0) }),
        });
        return mergeMainSeenRevision(prefs);
    } catch {
        return false;  // still unread here: the next snapshot or arrival offers the same revision again
    }
}

function seedMainCursor() {
    if (!state.mainSeenLoaded || state.mainSeenRevision !== null || !Number.isSafeInteger(mainBaselineRevision)) return;
    mainSeedWrite ||= markMainViewed(mainBaselineRevision).then((advanced) => {
        if (advanced && mainUnreadCount() > 0) void acknowledgeMainAfterPaint();
    }).finally(() => { mainSeedWrite = null; });
    return mainSeedWrite;
}

// Main reads as a Project room does (DESIGN "Unread"): a revision is acknowledged only once a history read covering it
// was painted while Main is the room on screen (no Project over it) and its reader is at the newest message.
let mainPaintRequest = null;
async function acknowledgeMainAfterPaint() {
    const revision = state.mainVisibleRevision;
    if (!ownerReads() || document.hidden || document.hasFocus?.() === false || !mainOnScreen() || mainChat?.archiveOpen?.()
        || !mainChat?.refreshHistory || !Number.isSafeInteger(revision)) return;
    if (!Number.isSafeInteger(state.mainSeenRevision)) return seedMainCursor();
    if (revision <= state.mainSeenRevision) return;
    if (mainPaintRequest && mainPaintRequest.revision >= revision) return mainPaintRequest.promise;
    const promise = (async () => {
        let paint = null;
        try { paint = await mainChat.refreshHistory({ revision }); } catch (err) {
            console.error('Main history paint failed:', err);
        }
        if (paint?.read && Number(paint.revision) === revision && mainOnScreen()) await markMainViewed(revision);
    })().finally(() => { if (mainPaintRequest?.promise === promise) mainPaintRequest = null; });
    mainPaintRequest = { revision, promise };
    return promise;
}

// The scrim fades with the drawer (style.css): shown at once when the drawer opens, put away when the drawer's motion
// has run, unless it opened again or a finger took it meanwhile (drawer_drag.js then puts the scrim away itself).
function syncDrawerScrim(painted, settled) {
    if (!navDrawerBackdrop) return;
    if (painted || navDrawerBackdrop.hidden) { navDrawerBackdrop.hidden = !painted; return; }
    settled.then(() => {
        if (!navState.mobileDrawerOpen && !navDrawerBackdrop.classList.contains('dragging')) {
            navDrawerBackdrop.hidden = true;
        }
    });
}

// What a place picked in the open drawer hands over inside the room card (shell_motion.js): the leaving and arriving
// rooms (a page, the Project panel, a Project room in it) and what of it takes the breath.
function handoverBetween(from, to) {
    const room = (scene, other) => (scene.project
        ? (other.project ? (rooms.retiring.get(scene.project) || projectInstances.get(scene.project))?.page : projectPanel)
        : document.getElementById(`page-${scene.page}`));
    const arriving = room(to, from);
    const breathe = arriving === projectPanel ? [...projectPanel.children].filter((el) => !el.classList.contains('room-veil')) : [arriving];
    return { leaving: [room(from, to)].filter(Boolean), arriving, breathe: breathe.filter(Boolean) };
}

function syncNavigationState() {
    const focused = document.activeElement; // before a closing layer hides or restores its focus
    const activeProjectId = navState.activeProjectId;
    syncMainLifetime();
    const drawerOpen = Boolean(navState.mobileDrawerOpen);
    // A place chosen in the open drawer changes inside the room card as the drawer closes (owner 20.10, 4A; 21.10).
    const scene = { page: state.activePage, project: activeProjectId || null };
    const handingOver = document.body.classList.contains('nav-drawer-open') && !drawerOpen && isStackLayout()
        && (scene.page !== lastScene.page || scene.project !== lastScene.project);
    if (handingOver) {
        if (activeProjectId && projectPanel) {
            projectPanel.hidden = false;
            projectPanel.classList.add('open');
            void projectPanel.offsetWidth;
        }
        shellMotion.handover(handoverBetween(lastScene, scene));
    }
    lastScene = scene;
    document.body.classList.toggle('nav-drawer-open', drawerOpen);
    primarySidebar?.classList.toggle('open', drawerOpen);
    document.querySelectorAll('[data-mobile-nav-toggle]').forEach((button) => {
        button.setAttribute('aria-expanded', drawerOpen ? 'true' : 'false');
    });
    // The end of the room card's motion: the covered room's inert, the scrim and a room that was left wait for it.
    const settled = shellMotion.settled();
    syncDrawerScrim(drawerOpen, settled);
    // In the stack layout the closed drawer lies under the room: inert and out of the tab order, from the tap.
    const sidebarInert = isStackLayout() && !drawerOpen;
    if (primarySidebar && primarySidebar.inert !== sidebarInert) primarySidebar.inert = sidebarInert;

    // The chosen place's class and `aria-current`, a page's or a Project's row; a row standing for the place shown
    // behind its door is the current one of the set, not the page itself.
    const choose = (button, chosen, current = 'page') => {
        button.classList.toggle('active', chosen);
        if (chosen) button.setAttribute('aria-current', current);
        else button.removeAttribute('aria-current');
    };
    // A place behind a door (Extensions) has no row: the row of the place that holds its door stands chosen (pages.js).
    const chosenRow = navRowFor(state.activePage);
    const current = chosenRow === state.activePage ? 'page' : 'true';
    document.querySelectorAll('[data-nav-page]').forEach((button) => choose(button, !activeProjectId && button.dataset.navPage === chosenRow, current));
    // One chosen row at a time: the open Project's row (owner Q6).
    document.querySelectorAll('[data-project-id]').forEach((button) => choose(button, button.dataset.projectId === activeProjectId));
    let exit = Promise.resolve();
    let arrived = Promise.resolve();
    let leaving = false;  // a closed Project is still on its way out: in every sync until its panel is hidden
    if (projectPanel) {
        if (activeProjectId) {
            panelExit = null;
            projectPanel.hidden = false;
            if (projectPanelBackdrop) projectPanelBackdrop.hidden = false;
            // A frame later the scrim shows, if the Project is still the one open (a close in between keeps it clear).
            requestAnimationFrame(() => navState.activeProjectId === activeProjectId && projectPanelBackdrop?.classList.add('open'));
            arrived = arrivePanel(activeProjectId, performance.now());
        } else if (!projectPanel.hidden) {
            // The panel leaves with its room in it and is hidden once its own motion has run (motion.js): docked it
            // slides home, on a phone or with reduced motion it fades. A sync during the exit waits for that same
            // motion: a wait armed again on a property that has already ended would run out its whole duration.
            leaving = true;
            if (!panelExit) {
                projectPanel.classList.remove('open');
                projectPanelBackdrop?.classList.remove('open');
                const mine = panelExit = Promise.all(['transform', 'opacity'].map((property) => afterMotion(projectPanel, { property }).done)).then(() => {
                    if (panelExit !== mine || navState.activeProjectId) return;
                    panelExit = null;
                    projectPanel.hidden = true;
                    if (projectPanelBackdrop) projectPanelBackdrop.hidden = true;
                });
            }
            exit = panelExit;
        }
        document.body.classList.toggle('project-panel-open', Boolean(activeProjectId));
    }
    // A Project room that was left is put away once the motion that shows it leaving has run.
    const leftNow = rooms.exits();
    if (leftNow.length) Promise.all([settled, exit]).then(() => leftNow.forEach(([pid, inst, at]) => rooms.settle(pid, inst, true, at)));
    // One commit for both layers (layers.js), after the panel's unhide so focus can go into it: the drawer, and the
    // Project panel's layer, modal only where it covers the room (the phone's card, a finger's docked column, where the
    // sidebar beside it stays live); only the covered room's inert (the whole room restyles) waits for the motion that
    // covers it, the phone's card or the docked panel's arrival. Another Project is a new layer: its room takes the focus.
    // A leaving Project keeps the room it covered inert until its exit has ended, in whichever sync runs meanwhile (each
    // waits for that one `exit`): a press where its × stood reaches nothing of Main (#4814, owner 2026-12-08, 1A).
    const covers = roomCoversMain();
    rooms.rememberSelection(mainChat);  // Main beside a docked panel: WebKit's focus handover can clear its range.
    layers.batch(() => {
        if (drawerOpen) {
            layers.push({ id: 'drawer', el: primarySidebar, modal: true, live: [navDrawerBackdrop].filter(Boolean),
                onClose: () => setMobileDrawerOpen(false) });
        } else layers.remove('drawer');
        if (activeProjectId !== shownProjectId) layers.remove('project');
        if (activeProjectId) layers.push({ id: 'project', el: projectPanel, modal: covers,
            live: [projectPanelBackdrop, covers && !isStackLayout() ? primarySidebar : null].filter(Boolean),
            onClose: (reason) => {
                const jump = layers.returnPage();
                return jump?.destination === `project:${activeProjectId}` ? jump.onClose(reason) : closeProjectPanel();
            }, focus: focusProjectRoom });
    }, { inertAfter: leaving ? Promise.all([settled, exit]) : isStackLayout() ? settled : covers ? arrived : null });
    // The layer's inert release is registered first. A delayed read behind the drawer keeps its notice pending.
    Promise.all([settled, exit]).then(() => {
        if (navState.mobileDrawerOpen) return;
        const room = navState.activeProjectId ? projectInstances.get(navState.activeProjectId)
            : state.activePage === 'chat' ? mainChat : null;
        const selected = room?.keptRanges ? room : state.activePage === 'chat' && !roomCoversMain() ? mainChat : room;
        rooms.restoreSelection(selected);
        room?.showHistoryNotice?.();
    });
    // Last: the list's pin group and an open row menu settle, and a closed Project's focus finds its place.
    projectsNav.markPinGroup();
    if (shownProjectId && !activeProjectId) focusAfterProjectClosed(shownProjectId, focused);
    shownProjectId = activeProjectId;
    // Main's count and ☰'s dot follow whether Main is the room on screen, which an open or a close just changed; a
    // room's composer mounted since the last paint carries its ☰ too.
    updateUnreadBadge();
}

// Only a lost row focus or a closing panel control without its row needs the list's keyboard home. Body focus alone
// proves nothing: WebKit leaves it there when a pointer opens a reference to an unlisted Project and presses ×.
function focusAfterProjectClosed(closedId, focused) {
    const at = document.activeElement;
    const previous = focused === document.body ? focusedProjectRow : focused;
    const row = previous?.closest?.('[data-nav-project-id]');
    const lostRow = row?.dataset.navProjectId === closedId && (!previous.isConnected || previous.closest('[hidden]'));
    const lostPanel = projectPanel?.contains(previous)
        && ![...(navProjectsList?.children || [])].some((el) => el.dataset?.navProjectId === closedId);
    if (!lostRow && !lostPanel) return;
    if (at && at !== document.body && at.isConnected && !projectPanel?.contains(at) && !at.closest('[hidden]')) return;
    focusedProjectRow = null;
    const home = projectsNav.keyboardHome();
    if (home && !home.closest('[inert]')) home.focus({ preventScroll: true });
}

// Docked, the panel comes in from the window's edge with its room in it (owner 20.10, Q2 A): it starts once the room
// has painted (its saved text too, chat_preview.js), or at a slow read's bound, when it comes in with its loading row
// (a read seen to take seconds). Its promise is the panel's arrival (its motion's end, at once when it was already in):
// a room that covers Main makes it inert only then.
const PANEL_ARRIVAL_BOUND_MS = 300;
let panelArrival = Promise.resolve();  // the running arrival's end: a sync again mid-slide waits for the same one
function arrivePanel(pid, since) {
    return new Promise((resolve) => {
        const step = () => requestAnimationFrame(() => {
            if (navState.activeProjectId !== pid) { resolve(); return; }
            if (projectPanel.classList.contains('open')) { panelArrival.then(() => resolve()); return; }
            const waits = !isStackLayout() && !reducedMotion() && !projectInstances.get(pid)?.hasPaintedWords?.();
            if (waits && performance.now() - since < PANEL_ARRIVAL_BOUND_MS) { step(); return; }
            projectPanel.classList.add('open');
            const property = reducedMotion() ? 'opacity' : 'transform';
            panelArrival = afterMotion(projectPanel, { property }).done;
            panelArrival.then(() => resolve());
        });
        step();
    });
}

// Keys scroll what is being read: an opened Project focuses its room's feed (out of the tab order; the panel only until
// the room mounts), so End, PageDown and the arrows move the messages (#1998). Whether that focus shows is set by the
// opening (openProjectPanel's `pointer`) and then by the room itself (chat.js, its focus corners).
function focusProjectRoom() {
    const feed = projectInstances.get(navState.activeProjectId)?.page?.querySelector('.chat-messages') || projectPanel;
    if (!feed.hasAttribute('tabindex')) feed.tabIndex = -1;
    try { feed.focus({ preventScroll: true }); } catch { /* detached */ }
}

// Crossing the switch (or a new primary input): a drawer has no place in the docked layout; the Project layer changes
// its modality.
onLayoutChange((layout) => {
    if (layout === 'docked') navState.mobileDrawerOpen = false;
    shellMotion.cancel();
    panelExit = null;  // a leaving panel now runs the new layout's motion: the exit waits for that one
    syncNavigationState();
});

// A page pressed in the sidebar. A section with levels pressed while it is shown (`pressedAgain`: Settings, and
// Extensions where the registry gives it a row; today it opens through Settings' door, pages.js): beside the list a
// first-level page stays as it stands and a deeper level returns to its section's first-level page; in one column the
// list comes back. Pressed in the open drawer it closes the drawer, as every other place pressed there does.
function pressNavPage(name) {
    const section = name === 'dashboard' ? dashboardControls
        : state.activePage === name ? { settings: settingsControls, skills: skillsControls }[name] : null;
    void showPage(name, { map: true, enter: () => section?.pressedAgain() });
}
document.querySelectorAll('[data-nav-page]').forEach(btn => {
    btn.addEventListener('click', () => pressNavPage(btn.dataset.navPage));
});
document.addEventListener('click', (event) => {
    const toggle = event.target.closest('[data-mobile-nav-toggle]');
    if (!toggle) return;
    setMobileDrawerOpen(!navState.mobileDrawerOpen);
});
// Save before a navigation control takes focus or its drawer makes the current room inert. An ordinary press is left
// to the selection's dismissal (selection_lifecycle.js): the owner's click ends the selection.
document.addEventListener('pointerdown', (event) => {
    if (ordinaryPress(event)
        || !event.target.closest('[data-mobile-nav-toggle], [data-nav-page], [data-project-id], #project-panel-close')) return;
    rooms.rememberSelection(mainChat); rooms.rememberSelection(shownRoom());
}, { capture: true, passive: true });
navDrawerBackdrop?.addEventListener('click', () => setMobileDrawerOpen(false));
// On a phone the room is the card the drawer pushes aside (style.css, owner 19.10 1A): Main, and a Project open over
// it, move with the drawer, and a veil of each room's own fades its words (one box per frame: --drawer-p is not
// inherited, so neither a child nor a pseudo-element of the room could follow the finger).
const roomEl = document.getElementById('content');
const roomVeils = new Map([roomEl, projectPanel].filter(Boolean).map((room) => {
    const veil = document.createElement('div');
    veil.className = 'room-veil';
    veil.setAttribute('aria-hidden', 'true');
    room.append(veil);
    return [room, veil];
}));
const movingRooms = () => [roomEl, projectPanel?.classList.contains('open') ? projectPanel : null]
    .filter(Boolean).flatMap((room) => [room, roomVeils.get(room)]);
// The drawer follows a finger (drawer_drag.js; DRAWER_DRAG switches it off); ☰ and × remain its controls.
const disposeDrawerDrag = DRAWER_DRAG ? bindDrawerDrag({
    sidebar: primarySidebar, scrim: navDrawerBackdrop, also: movingRooms,
    isOpen: () => navState.mobileDrawerOpen, setOpen: (open) => setMobileDrawerOpen(open),
    isStack: () => isStackLayout(), isCoarse: () => isCoarsePointer(),
    onGrab: () => shellMotion.cancel(), onLayout: (sync) => onLayoutChange(() => sync()), onSnap: () => haptic('snap'),
}) : () => {};
const navDrawerClose = document.getElementById('nav-drawer-close');
if (navDrawerClose) {
    navDrawerClose.innerHTML = SHELL_ICONS.close;
    navDrawerClose.addEventListener('click', () => setMobileDrawerOpen(false));
}

// While a Project panel paints, Main defers first hydration (bounded in chat.js).
let projectPanelOpeningSince = 0;
let mainChat;
const roomInstances = () => [mainChat, ...projectInstances.values()];
let evolution = null;  // Dashboard → Evolution, which takes every sequenced snapshot too (its campaign controls)
const stateSnapshots = createStateSnapshotSequencer((data, requestedAt, generation, carried) => {
    data = data && typeof data === 'object' ? data : {};
    // A complete REST body cannot prove absence while the socket is in a
    // disconnect episode. Keep the previous rooms and render them unknown until
    // a post-reconnect snapshot is sequenced.
    projectRoomFacts = activitySocketDisconnected ? {} : data;
    projectRooms = reconcileProjectRooms(projectRooms, projectRoomFacts).rooms;
    const projectListableCount = data.project_listable_count;
    state.projectListableCount = Number.isSafeInteger(projectListableCount) && projectListableCount >= 0
        ? projectListableCount : null;
    if (Array.isArray(data.projects)) state.projectMessagesRevision = data.project_messages_revision ?? null;
    const chatIds = heldProjectChatIds(data, state);  // null or absent keeps a complete set the page holds
    projectActivityIndex = buildProjectActivityIndex(projectRooms, chatIds, data.projects || lastProjectRows);
    // A `deleting` row is the registry's word as this body brings it (`carried`: never one held or carried from an
    // earlier body), and takes saved text under the profile proven as it is admitted; no repaint hears it again.
    forgetProjectPreviews(carried.filter(p => p?.lifecycle === 'deleting').map(p => p.id), registryScope());
    renderProjectsNav(data.projects || lastProjectRows, chatIds, projectActivityIndex,
        Array.isArray(data.projects) ? generation : 0);
    // Main draws a bound task as its Project portal from this same snapshot (`hydrateOpenChatsFromState` below);
    // legacy readers need the truthy global gate. Null leaves the last bindings unchanged.
    if (data.task_bindings) window.__ouroTaskBindings = data.task_bindings;
    hydrateOpenChatsFromState(data, requestedAt, generation);
    evolution?.hydrateStateSnapshot(data);
    projectHeader?.update(data);
    settingsControls?.stateApplied(data);
    observeMainRevision(data.main_visible_revision);
}, undefined, (requestedAt) => {
    markProjectActivityUnknown();
    hydrateOpenChatsFromState(null, requestedAt);
    evolution?.hydrateStateSnapshot(null);
});
projectHeader?.followState(stateSnapshots);  // its failed reads and retired bodies, beside the bodies applied above

const ctx = {
    ws,
    state,
    showPage,
    onReadingLatest: () => void acknowledgeMainAfterPaint(),
    openSettings, openExtensions,
    openDashboardTab,
    isProjectOpening: () => projectPanelOpeningSince > 0,
    stateSnapshots,
    revealQuotedSource,
    setBeforePageLeave: (handler) => {
        if (typeof handler !== 'function') return () => {};
        beforePageLeaveHandlers.push(handler);
        return () => {
            const idx = beforePageLeaveHandlers.indexOf(handler);
            if (idx >= 0) beforePageLeaveHandlers.splice(idx, 1);
        };
    },
};

// Subscribe once on the shell socket: a room can be destroyed on navigation, but live notifications must still arrive.
getNotifier().attach({
    ws,
    ownerVisibleChat: (chatId) => chatId === 1 || state.projectChatIds.has(chatId),
    onUnknownRoom: () => refreshProjectsNav(true),  // a frame of a room not learned yet: one state read, then it is heard
});
getNotifier().configure({
    showToast,
    onActivate: createNotificationActivation({
        resolveProject: async (chatId) => {
            const data = await fetchJson(`/api/projects?chat_id=${encodeURIComponent(chatId)}`);
            return data?.projects?.length === 1 ? data.projects[0] : null;
        },
        // A notification leads to what arrived (DESIGN "History edges"): it outranks the place a room was left at.
        openProject: (project, options) => {
            closeRoomReaders();
            return openProjectPanel(project, { ...options, latest: true });
        },
        unavailable: () => showToast('This notification’s destination is unavailable.'),
        openMain: async () => {
            closeRoomReaders();
            if (await showPage('chat')) enterMain('notification');
        },
    }),
});

// A notification or warm re-entry must uncover the destination, even on a return to the same page.
function closeRoomReaders() { roomInstances().forEach(room => room?.closeTransient?.()); }

mainChat = initChat({ ...ctx, ws: roomSocket(ws) });
// The start's opening ends at the reader's own first move in Main's feed or its ↓: a key, wheel, touch or press (DESIGN "Unread").
for (const id of ['chat-messages', 'chat-scroll-bottom']) for (const type of ['wheel', 'touchstart', 'pointerdown', 'keydown']) document.getElementById(id)?.addEventListener(type, () => { mainOpening = false; }, { passive: true });
// Ctrl+F or Cmd+F searches the room in front (chat_search.js): Main while the focus is in it, else the open Project,
// else Main while it is the page shown. Any other page, the drawer, a dialog or a menu keeps the key.
bindChatSearchKeys({ room: () => {
    const main = state.activePage === 'chat' ? mainChat : null, project = projectInstances.get(navState.activeProjectId);
    if (navState.mobileDrawerOpen) return null;
    return main?.page.contains(document.activeElement) && !main.page.closest('[inert]') ? main : project || main;
} });
initFiles({ ...ctx, layers });
// Skills' contributions (CLIENT_CONTRACT §11): one store, read now and on every lifecycle change; their message
// actions join the row registry, and their page modules mount unless this start skips them (host_modules.js). Voice
// (voice_controls.js) reads their speech engines: the dictation mic, "+" → Add dictation… and Read aloud.
const contributions = getContributions();
contributions.attach({ ws }); modelCatalog.attach({ ws });  // and another window's pinned model reaches every Model sheet
const visibleDraft = draftPort(() => projectInstances.get(navState.activeProjectId) || mainChat);
bridgeContributedActions({ store: contributions, draft: visibleDraft });
registerMessageShare();
startVoice({ hosts: startHostModules({ store: contributions, draft: visibleDraft }) });
startConversations({ hosts: startHostModules(), openSettings, roomOptions: projectRoomOptions({ rows: () => lastProjectRows, nav: navState, state, title: projectPanelTitle, freshProjectRow, openProjectPanel, showPage, putAway: (pid) => rooms.putAway(pid) }) });
// The starts the previous page did not outlive are named in the chat that owns each item (holds.js, POST /api/ui/holds).
reportFoundHolds(getHolds(), (payload) => apiClient.reportUiHolds(payload));

// Every room is offered the snapshot; a room away takes none and reads the state again on its return (chat.js).
function hydrateOpenChatsFromState(data, snapshotRequestedAt) {
    for (const room of roomInstances()) room?.hydrateStateSnapshot?.(data, snapshotRequestedAt);
}

// Project panels use registered chat_ids from /api/state. One navigation state owns page,
// project and mobile drawer, so Utilities and Projects cannot be active together.
// One Project room is on screen; the rooms left stay away, whole and quiet, and only what the host can give back is ever
// let go (room_retire.js; owner 2026-11-03: a return in this page session finds the room as left, with an honest catch-up).

// A cancelled paint can no longer read, so its request is retired with it: a
// room back from away must start its own read, never join that one.
function cancelProjectPaint(pid, inst) {
    inst?.cancelHistoryPaint?.();
    projectPaintRequests.delete(pid);
}

// A Project room that is left keeps its content while it leaves and while it is away (room_retire.js); app.js says when.
const rooms = createRoomRetirement({ instances: projectInstances, cancelPaint: cancelProjectPaint, restorePlaces, latestState: () => stateSnapshots.latest?.() });

// Main is away while nothing of it shows (behind another page, covered by a Project); back, it returns. A hidden window
// changes neither: Main shown in it stays live (chat.js reconciles it quietly once shown), Main away waits to be shown.
function syncMainLifetime(how = 'return') {
    if (state.activePage !== 'chat' || (navState.activeProjectId && roomCoversMain())) rooms.suspend(mainChat);
    else if (!document.hidden && mainChat.ws.paused) {
        rooms.restore(mainChat);
        enterMain(how, false);
    }
}
function onWindowVisibility() {
    if (peerAway()) return;
    syncMainLifetime('window');
    if (document.hidden) return;
    // The Project shown stayed live; its inner boxes take back a place an engine dropped while hidden.
    rooms.restore(projectInstances.get(navState.activeProjectId));
    // Back on screen the live selection is the rooms' own; a copy kept for a room away would undo its later end. A room
    // under the drawer holds none: its copy waits for the drawer to close.
    rooms.forgetShownSelections([mainChat], { keepCovered: true });
    // Hidden, the page reads no state; shown again it reads once.
    refreshProjectsNav(true);
}
document.addEventListener('visibilitychange', onWindowVisibility);

function closeProjectPanel({ sync = true, reveal = false } = {}) {
    projectNavigationGeneration += 1;
    projectReveals.clear();
    const activeId = navState.activeProjectId;
    navState.activeProjectId = null;
    // Anything left is a room away (room_retire.js): hidden, quiet, its paint cancelled when it was put away.
    if (activeId) rooms.retire(activeId);
    const beside = !mainChat?.ws?.paused;  // docked beside the room, Main stayed live
    if (sync) syncNavigationState();
    // Leaving a Project for Main is a return (enterMain), made here beside it; covered, it is Main's coming back
    // (syncMainLifetime, in the sync above or here). A reveal keeps its anchor.
    if (!activeId || state.activePage !== 'chat' || reveal) return;
    if (beside) { enterMain(); return; }
    if (!sync) syncMainLifetime();
    void acknowledgeMainAfterPaint();  // Main is the room on screen again: what came while it was covered is read now
}

async function openProjectPanel(project, { closeDrawer = true, openOnly = false, taskId = '', quizId = '', sourceReveal = null, answer = null, pointer = false, latest = false, map = false } = {}) {
    if (sourceReveal && !sourceReveal.current()) return null;
    // A reference may carry a stale deleting/closed projection. It still names an id that must be checked against the
    // registry before we decide whether to stay put; rejecting it here would skip the exact lookup and hide the reason.
    if (!project?.id) return;
    const navigation = ++projectNavigationGeneration;
    // A door's jump (`answer`) and the reveal it starts are one navigation, by its claim: the generation it holds and the
    // return layer it pushed (page_navigation.js `continues`). A row that moved continues it and takes it over here.
    const claim = sourceReveal?.continues || (answer ? { navigation, layer: null } : null);
    if (claim) claim.navigation = navigation;
    if (navState.activeProjectId === project.id) {
        if (map) layers.batch(() => pageNavigation.clear());
        if (closeDrawer && navState.mobileDrawerOpen) setMobileDrawerOpen(false);
        if (!openOnly) { layers.back('project-toggle'); return; }
        if (!sourceReveal && !answer && !latest && !(taskId && quizId)) return;
        const inst = projectInstances.get(project.id);
        // A notification also supersedes an older reveal and its paint in the room already on screen.
        if (latest && !sourceReveal && !(taskId && quizId)) { projectReveals.delete(project.id); cancelProjectPaint(project.id, inst); }
        return landInProject(freshProjectRow(project), inst, { taskId, quizId, latest, sourceReveal, answer, navigation, claim });
    }
    const origin = pageNavigation.capture();
    // The room is the registry's. A row that names its room is its caller's own answer (or the row pressed in the list)
    // and opens as it stands; a reference names only {id, name} and is read by its id first, whatever an older feed row
    // says. Until then the room on screen stays as it is.
    if (!(Number.isSafeInteger(project.chat_id) && project.chat_id > 1)) project = await resolveProjectRoom(project, navigation);
    if (!project) return;
    projectReveals.clear();
    // perf2 P4.2: signal chat.js that a panel open is in flight so Main's
    // deferred first hydration yields the CPU to this build/paint.
    projectPanelOpeningSince = Date.now();
    try {
        // One paint for the whole step (the sync below): a handover leaves the room that was on screen.
        let inst, built = false;
        const movedToChat = await showPage('chat', { map, origin, key: `project:${project.id}`, closeProject: false, closeDrawer: false, sync: false,
            continues: claim, current: () => navigation === projectNavigationGeneration && (!sourceReveal || sourceReveal.current()),
            enter: () => {
        // A document Main had open (a modal over the whole app) closes rather than sit over the room. Covered (a phone,
        // a finger's docked column), Main leaves with it; docked beside the room it stays on screen and live.
        rooms.rememberSelection(mainChat);
        mainChat?.closeTransient?.();
        if (roomCoversMain()) rooms.suspend(mainChat);
        navState.activeProjectId = project.id;
        projectPanelTitle.textContent = projectPanelTitle.title = project.name || project.id;  // whole name on hover too
        // Every OTHER room is put away (room_retire.js) before the target is created or
        // shown; the one on screen, left from the open phone drawer, is retired to fade out inside the card.
        rooms.settle(project.id, undefined, false);
        const handingOver = isStackLayout() && navState.mobileDrawerOpen && closeDrawer;
        for (const pid of [...projectInstances.keys()]) {
            if (pid !== project.id) (handingOver ? rooms.retire : rooms.putAway)(pid);
        }
        inst = projectInstances.get(project.id);
        if (!inst) {
            built = true;
            inst = createChatInstance({
                ...ctx, ws: roomSocket(ws),
                chatId: project.chat_id,
                projectId: project.id,
                idPrefix: `pchat-${project.id}`,
                mountEl: projectPanelBody,
                asPanel: true,
                title: project.name || project.id,
                // Retry reads, paints and acknowledges the newest revision.
                onHistoryRetry: () => acknowledgeProjectAfterPaint(freshProjectRow(project), null, { forcePaint: true, why: { reason: 'retry' } }),
                // Arriving at the newest messages retries a withheld acknowledgement.
                onReadingLatest: () => acknowledgeProjectAfterPaint(freshProjectRow(project)),
            });
            projectInstances.set(project.id, inst);
        }
        inst.page.hidden = false;  // every other room is away now
        rooms.show(project.id);  // a room back from away hears its frames again and catches up
        if (closeDrawer) navState.mobileDrawerOpen = false;
        inst.quietFocus?.(pointer);  // pressed open by a pointer: the room's focus corners wait for a key
        syncNavigationState();
        } });
        if (movedToChat === false || navigation !== projectNavigationGeneration) return;
        return await landInProject(project, inst, { taskId, quizId, latest, sourceReveal, answer, navigation, claim,
            forcePaint: !inst.hasPaintedHistory?.(), why: built ? { reason: 'open' } : null });
    } finally {
        projectPanelOpeningSince = 0;
    }
}

// Once visible, the room returns where it was left; following the newest message, unread lands on what arrived last
// (DESIGN "Unread"); left reading older history, it is put back there (chat.js `resume`); a notification lands latest.
async function landInProject(project, inst, { taskId, quizId, latest, sourceReveal, answer = null, navigation, claim = null, forcePaint = false, why = null }) {
    if (sourceReveal) {
        const reveal = {};
        projectReveals.set(project.id, reveal);
        cancelProjectPaint(project.id, inst);
        try {
            // The reveal claims the navigation it begins in, this one (chat_reply.js `reveal`): a later one drops its
            // landing; the reading claim it holds is the room's own.
            return await inst.revealSource(sourceReveal.address, undefined, sourceReveal.page, { locate: sourceReveal.locate });
        } finally {
            if (projectReveals.get(project.id) === reveal) projectReveals.delete(project.id);
        }
    }
    if (answer?.address || answer?.task_id) return landOnAnswer(project, inst, answer, navigation, claim, { forcePaint, why });
    if (taskId && quizId) return revealProjectQuestion(project, inst, taskId, quizId);
    void (latest ? inst?.showLatest?.({ arrive: projectUnread(project) }) : inst?.resume?.(projectUnread(project)));
    void inst?.revealQuestion?.();  // a plain landing cancels any pending question reveal
    // ACK the exact painted revision; chat.js owns the receipt and skips redundant reads.
    await acknowledgeProjectAfterPaint(project, inst, { forcePaint, why });
}

// A Main completion copy's door (DESIGN "Project completion mirror"): the answer's own saved row, landed like an exact
// quote from inside its Project (another room's row is followed there once). A copy naming no row, or a row the room
// cannot show, lands on the work it ended and says so in that room, above its composer; with neither, the room opens
// as it would. A door that names only its work (an ending without an authored answer) says just that this work could
// not be shown. A gesture or a later navigation drops the rest of it (`null`), toasts included.
async function landOnAnswer(project, inst, { address = '', task_id: taskId = '', shown = false }, navigation, claim, plain) {
    const current = () => navigation === projectNavigationGeneration;
    const reveal = {};
    projectReveals.set(project.id, reveal);
    cancelProjectPaint(project.id, inst);
    let result = null, work = null;
    try {
        // Each reveal is the room's own, as a quote's jump is (chat_reply.js `reveal`: a gesture, a newer reveal or the
        // room leaving the screen drops it), and the door's by its `claim` alone: any other navigation drops its landing
        // and what it would say, never the live edge of a reader who was following it. A row that moved is followed into
        // its room by a navigation that continues the door's jump (that claim), so one Back returns where the door was
        // pressed; it takes the claim over, and this landing's own generation guards the rest.
        if (address) {
            result = await inst.revealSource(address, undefined, null, { continues: claim });
            if (!result || result.state === 'found' || !current()) return result;
        }
        if (taskId) {
            work = await inst.revealSource(`task:${taskId}`, undefined, null, { continues: claim });
            if (!work || !current()) return work;
        }
    } finally {
        if (projectReveals.get(project.id) === reveal) projectReveals.delete(project.id);
    }
    const name = project.name || project.id, landed = work?.state === 'found';
    const said = address ? (landed ? 'Could not show this answer in “{name}”. Showing its work.' : 'Could not show this answer in “{name}”.')
        : shown ? (landed ? 'This answer’s exact place in “{name}” is not known. Showing its work.' : 'This answer’s exact place in “{name}” is not known.')
            : landed ? '' : 'Could not show this work in “{name}”.';
    if (said) showToast(fmt(said, { name }), 'info', { host: inst?.page });
    if (landed || work?.left || result?.left) return work || result;
    void inst?.resume?.(projectUnread(project));
    await acknowledgeProjectAfterPaint(project, inst, plain);
    return work || result;
}

// The data profile a registry answer speaks for (CLIENT_CONTRACT §6): the one it names, else this document's where its
// current socket is connected and has proved that profile (ws.js servingProfileScope; the paint gate,
// canShowSavedProfile, is open before any socket spoke and proves nothing), else none. Its word that a Project is gone
// takes only that profile's saved text of it (chat_preview.js); the same Project id in another profile keeps its own.
function registryScope(answer) {
    if (answer?.profile_scope) return provenScope(answer.profile_scope);
    const scope = documentScope(document);
    return scope && ws.isConnected?.() !== false && ws.servingProfileScope?.() === scope ? scope : '';
}

// The registry's row for `id` in its exact answer (`?id=`), else null. No row, or one `deleting`, is its word that the
// Project is gone or going, which takes its rooms' saved text (registryScope); an answer it cannot read says nothing.
function projectAnswer(id, answer) {
    const rows = answer?.projects, row = Array.isArray(rows) && rows.length === 1 && rows[0]?.id === id ? rows[0] : null;
    if (Array.isArray(rows) && (!rows.length || row?.lifecycle === 'deleting')) forgetProjectPreviews([id], registryScope(answer));
    return row;
}

// A Project named by its id alone (a reference, a portal, a completion row, a row older than the feed) opens its own
// room or none: the registry's row for that id (CLIENT_CONTRACT §6). A later navigation, a close or another page
// supersedes the read; a missing, deleting or unreadable answer keeps the room on screen and says so. Never Main.
async function resolveProjectRoom(project, navigation) {
    const name = project.name || project.id;
    let answer = null, error = '';
    try { answer = await apiClient.projectById(project.id); } catch (err) { error = err?.message || 'unknown error'; }
    const rows = answer?.projects, room = projectAnswer(project.id, answer);
    if (navigation !== projectNavigationGeneration) return null;
    const valid = room && Number.isSafeInteger(room.chat_id) && room.chat_id > 1;
    if (valid && room.lifecycle === 'active') return room;
    if (!error && !(Array.isArray(rows) && (rows.length === 0 || (valid && room.lifecycle === 'deleting')))) {
        error = fmt('the answer could not be read');
    }
    showToast(error ? fmt('Could not open “{name}”: {error}', { name, error })
        : rows.length ? fmt('“{name}” is being deleted.', { name }) : fmt('“{name}” is no longer available.', { name }),
    error ? 'error' : 'warn');
    return null;
}

// Resolve and read the exact destination before switching; failed lookups retain room/composer state. A jump is the
// navigation it was pressed in (`continues`: its claim, minted at the press by `claim` below): a later one drops it.
async function revealQuotedSource(address, chatId, isCurrent, locate = null, continues = null) {
    const navigation = continues ? continues.navigation : projectNavigationGeneration;
    const origin = pageNavigation.capture();
    const current = () => navigation === projectNavigationGeneration && isCurrent();
    if (!current()) return null;
    let project = null, page = null;
    if (chatId !== 1) {
        const data = await fetchJson(`/api/projects?chat_id=${encodeURIComponent(chatId)}`);
        if (!current()) return null;
        project = data?.projects?.length === 1 ? data.projects[0] : null;
        if (!project || project.lifecycle !== 'active' || Number(project.chat_id) !== chatId) return { state: 'unavailable' };
    }
    // A work card Main already draws is its destination without a read: it stands before its task's first
    // message gives around-history a row to find.
    if (chatId !== 1 || !address.startsWith('task:') || !mainChat.drawsSource(address)) {
        // A current refusal takes the saved text and every copy painted from it, as a room's own reads do.
        page = await apiClient.chatHistory({ chatId, around: address, tags: { reason: 'navigate', mode: 'around' } })
            .catch((error) => { if (current()) previewsRefused(error); throw error; });
        if (!current()) return null;
        if (page?.anchor?.state !== 'found') return page?.anchor || { state: 'unknown' };
        const matches = address.startsWith('task:') ? page.anchor.task_id === address.slice(5)
            : page.anchor.row_address === address && page.anchor.chat_id === chatId;
        if (!matches) return { state: 'unknown' };
        if (project) return openProjectPanel(project, { openOnly: true, sourceReveal: { address, page, current: isCurrent, locate, continues } });
    }
    if (await showPage('chat', { reveal: true, origin, continues }) === false) return null;
    return mainChat.revealSource(address, undefined, page, { locate });  // it claims the navigation it begins in, this one
}
// A reveal's claim (chat_reply.js `reveal`): the navigation it belongs to, and the return layer its jump pushes. A press
// (a quote's or a row link's jump) begins its own, which supersedes one still on its way (a door awaiting its room);
// `current` says whether a later navigation superseded a claim, a door's or a press's alike.
revealQuotedSource.claim = (press = false) => ({ navigation: press ? ++projectNavigationGeneration : projectNavigationGeneration, layer: null });
revealQuotedSource.current = (claim) => claim.navigation === projectNavigationGeneration;

window.addEventListener('ouro:open-task', async ({ detail }) => {
    if (!detail?.task_id || !Number.isSafeInteger(detail.chat_id) || detail.chat_id < 1) return;
    if (detail.chat_id === 1 && !await showPage('chat', { reveal: true })) return;
    try {
        const result = await revealQuotedSource(`task:${detail.task_id}`, detail.chat_id,
            () => detail.chat_id !== 1 || state.activePage === 'chat');
        if (result && result.state !== 'found') showToast(tr('consciousness.task_unavailable', 'This task is unavailable.'), 'warn');
    } catch { showToast(tr('consciousness.task_unavailable', 'This task is unavailable.'), 'warn'); }
});

// The registry's row for a Project: the sidebar's, unless the caller read a newer revision of it (a notification).
function freshProjectRow(project) {
    const row = lastProjectRows.find((row) => row.id === project.id);
    return row && !(Number(project.visible_revision) > Number(row.visible_revision)) ? row : project;
}

// A question opened from Main is revealed BEFORE the read decision: landing on it
// is not reading the newer messages below it. The reveal is one transaction: the
// addressed question owns the viewport before either history or detail I/O (its
// chat-owned generation yields to later navigation), its paint supersedes any
// request in flight, and no acknowledgement decides until the reveal has ended,
// when this one does (DESIGN "Unread") — unless a close or a later
// showing retired it meanwhile: that navigation owns the room's read instead.
async function revealProjectQuestion(project, inst, taskId, quizId) {
    const reveal = {};
    let current = false;
    projectReveals.set(project.id, reveal);
    try {
        const revealed = inst?.revealQuestion?.(taskId, quizId);
        await acknowledgeProjectAfterPaint(project, inst, { forcePaint: true, paintOnly: true });
        await revealed;
    } finally {
        current = projectReveals.get(project.id) === reveal;
        if (current) projectReveals.delete(project.id);
    }
    if (current) await acknowledgeProjectAfterPaint(freshProjectRow(project), inst);
}

// A Project can receive a new visible revision while its panel remains open.
// Coalesce polling updates per Project, but never acknowledge a newer revision
// until a history read covering it has been painted while the reader is at the
// newest messages (DESIGN "Unread"); `paintOnly` paints without that decision.
async function acknowledgeProjectAfterPaint(project, instance = null, { forcePaint = false, paintOnly = false, why = null } = {}) {
    if (globalThis.document?.hidden || !project?.id || navState.activeProjectId !== project.id) return;
    const inst = instance || projectInstances.get(project.id);
    if (!inst || inst.page.hidden) return;
    const revision = Math.max(0, Number(project.visible_revision) || 0);
    const alreadySeen = Math.max(0, Number(state.projectSeenRevision?.[project.id]) || 0);
    if (!forcePaint && revision <= alreadySeen) return;

    // A question paint never joins an acknowledging request (it would inherit its
    // decision); a request may join a question paint. One that overlaps a question
    // reveal paints but decides nothing.
    const current = projectPaintRequests.get(project.id);
    if (current && current.revision >= revision && (current.paintOnly || !paintOnly)) return current.promise;
    inst.cancelHistoryPaint?.();
    const revealing = projectReveals.has(project.id);
    const promise = (async () => {
        let paint = null;
        // A failed read is drawn by the instance itself (error + Retry in its
        // history control) and resolves unpainted. A rejection here is a defect,
        // not a slow network: it is reported, and still never acknowledged.
        try { paint = await inst.refreshHistory?.({ revision, why }); } catch (err) {
            console.error('Project history paint failed:', err);
        }
        if (
            !paintOnly && !revealing && !projectReveals.has(project.id) && paint?.read
            && Number(paint.revision) === revision
            && navState.activeProjectId === project.id
            && projectInstances.get(project.id) === inst
            && !inst.page.hidden
            // A destroyed instance's page reports hidden===false but is detached;
            // a late paint must never ACK a revision nobody saw (GPT#15).
            && inst.page.isConnected
        ) {
            await markProjectViewed(project.id, revision);
        }
    })().finally(() => {
        if (projectPaintRequests.get(project.id)?.promise === promise) {
            projectPaintRequests.delete(project.id);
        }
    });
    projectPaintRequests.set(project.id, { revision, promise, paintOnly });
    return promise;
}

// Close and the scrim dismiss the Project's own layer and nothing else: pressed again while it leaves, they do nothing.
document.getElementById('project-panel-close')?.addEventListener('click', () => layers.back('control', 'project'));
projectPanelBackdrop?.addEventListener('click', () => layers.back('scrim', 'project'));
// While a closed Project leaves, no press is the Mac window's title bar either: an unclaimed plain press in its band
// (launcher_window_chrome.py) would drag the window, and a second one zoom or minimize it.
document.addEventListener('mousedown', (event) => {
    if (!navState.activeProjectId && projectPanel && !projectPanel.hidden) event.preventDefault();
});

// The registry's list of every Project (Find a project, Show more: projects_nav.js): one that says it is complete
// under the profile it names takes that profile's saved text of the Projects it omits (chat_preview.js).
async function readProjectList(options) {
    const asked = Date.now(), data = await apiClient.projectList(options);
    forgetUnlistedProjectPreviews(data, asked);
    return data;
}

function renderProjectsNav(projects, projectChatIds, activityIndex = projectActivityIndex, readOrder = 0) {
    const all = projects || [];
    // Isolation fan-out SSOT: recognize EVERY registered project chat_id (incl.
    // file-less / no-activity / beyond the sidebar summary cap), matching the
    // backend reserved_project_chat_ids, so chat.js::isMyThread never treats a
    // project frame as a main-thread frame on the live WS path. Prefer the
    // COMPLETE /api/state `project_chat_ids` (uncapped); fall back to the (capped)
    // projects array only before one was held (heldProjectChatIds). Sidebar visibility is a
    // SEPARATE concern (the filtered `rows` below).
    const completeChatIds = Array.isArray(projectChatIds)
        ? projectChatIds
        : all.map(p => Number(p && p.chat_id) || 0);
    state.projectChatIds = new Set(completeChatIds.map(Number).filter(Boolean));
    // Every active Project is visible, including a newly-created empty room. Unread is a monotonic revision
    // comparison, never a timestamp race. The list's order is projects_nav.js's (pins, then the newest message).
    const rows = all
        .filter(p => p && p.id && ['active', 'deleting'].includes(String(p.lifecycle || 'active')))
        .map(p => ({
            ...p,
            _unread: String(p.lifecycle || 'active') === 'active' && projectUnread(p),
        }));
    if (rows.some(p => p.id === navState.activeProjectId && p.lifecycle === 'deleting')) {
        closeProjectPanel();
    }
    // A row going away retires a room kept away (also one leaving now, or holding work until it ends: every read asks
    // again); absence from this bounded list never does. Its saved text leaves only as a state read admits the word.
    const going = rows.filter(p => p.lifecycle === 'deleting').map(p => p.id);
    rooms.forget(...going);
    const json = JSON.stringify([state.projectMessagesRevision, ...rows.map(p => [p.id, p.name, p.chat_id, p.lifecycle,
        p.visible_revision, p._unread, p.delete_error, p.pinned === true, p.last_message_at, p.last_message_source])]);  // a moved time repaints
    if (readOrder) projectsFeedOrder = readOrder;  // with its rows: nothing reads the one under the other's order
    // Activity is a projection over the existing census and must not rebuild
    // the keyed menu: replacing rows here would steal focus from an open menu,
    // rename action or keyboard navigation. Patch marker attributes in place.
    if (json === knownProjectsJson) {
        patchProjectActivityMarkers(activityIndex);
    } else {
        knownProjectsJson = json;
        lastProjectRows = rows;
        paintProjectsNav();
        syncNavigationState();
    }
    if (projectsNav.unreadRows().length) refreshSharedProjectSeen();
    // Every snapshot that still shows the open room unread offers the read decision
    // again, so an acknowledgement whose POST failed is retried by the next poll
    // while its reader stays at the newest message; the receipt still decides.
    const active = rows.find((project) => project.id === navState.activeProjectId);
    if (active?._unread && active.lifecycle === 'active') {
        acknowledgeProjectAfterPaint(active);
    }
}

// A transport or state-read failure cannot prove that an observed activity has
// ended. Retain its row for the next complete census, but stop motion and make
// the marker explicitly unknown rather than quietly showing stale liveness.
function markProjectActivityUnknown() {
    projectRoomFacts = {};
    projectRooms = reconcileProjectRooms(projectRooms, projectRoomFacts).rooms;
    projectActivityIndex = buildProjectActivityIndex(projectRooms, [...state.projectChatIds], lastProjectRows);
    patchProjectActivityMarkers(projectActivityIndex);
}

// Every sidebar mark from the server's rooms (docs/DESIGN.md "Status marks"): a Project row's from its room and its
// unread fact (projects_nav.js), Main's row and the ☰ (paintMainRow, paintNavToggles). Nodes are painted in place, so
// focus and menus stay.
function patchProjectActivityMarkers(activityIndex = projectActivityIndex) {
    projectsNav.patch(activityIndex);
    paintMainRow();
    paintNavToggles();
    projectsNav.markPinGroup();
}

// Main's row carries its room's mark in the ink of the row; its own new messages stay its number badge
// (updateUnreadBadge). Ouroboros's picture on it carries the amber dot while a Project the list holds waits for the
// owner (owner 15.11, 6A: the list may hold that Project's row out of sight); Main's own wait is its room's mark alone,
// one mark for one request (owner 27.11.2026). Never the crimson of new messages: Main's count and each row's own mark
// say those. Its words are a text for readers inside the row, so the row keeps the name the interface's language gives
// its label (a Project row is named by its owner, so its name is an attribute); they say a Project's wait too, since
// the dot is decorative.
function paintMainRow() {
    const summary = projectRooms.get('1') || IDLE_SUMMARY;
    const waits = pictureOwner(projectRooms, projectActivityIndex);
    paintStatusMark(navMainRow?.querySelector('.nav-mark'), markView({ mark: summary.mark, owner: summary.owner }));
    paintStatusMark(navMainRow?.querySelector('.nav-ava-mark'), markView({ owner: waits.projects }));
    const words = navMainRow?.querySelector('.nav-row-words');
    const said = [summary.label, waits.projects ? tr('nav.projects_wait', 'Something in a project waits for you') : '']
        .filter(Boolean);
    const text = said.length ? ` · ${said.join(' · ')}` : '';
    if (words && words.textContent !== text) words.textContent = text;
    // The card's tooltip says that something waits behind it (Main's own question or a Project's), as the ☰'s name
    // does; written only when it changes.
    const title = waits.any ? `${MAIN_ROW_TITLE} · something waits for you` : MAIN_ROW_TITLE;
    if (navMainRow && mainRowTitle !== title) navMainRow.title = mainRowTitle = title;
    // The card's second line: what Main is doing now, the title of its running work, paused or not (its two bars and
    // the card's words say Paused); none while it rests.
    const work = navMainRow?.querySelector('.nav-ouro-work');
    if (work) {
        const busy = summary.mark !== 'none' && summary.mark !== 'ring';
        const line = busy ? (summary.name || summary.focus || summary.line || '') : '';
        if (work.textContent !== line) work.textContent = line;
        work.hidden = !line;
    }
}

// The ☰ tells what waits behind it (owner 19.10, 3A): an amber dot while Main or a Project waits for the owner, else a
// crimson dot while one has new messages, else an update's dot (owner 8.12: green, red after a failed one), else
// nothing; its name says the same. Both placements (a page
// header's, a room's composer row) are painted; a composer that mounted later is painted by the navigation sync.
function paintNavToggles() {
    const owner = pictureOwner(projectRooms, projectActivityIndex).any;
    const unread = (!mainOnScreen() && mainUnreadCount() > 0) || projectsNav.unreadRows().length > 0;
    // update_status.js sets html[data-update-mark]; it takes the dot only where nothing else does.
    const update = owner || unread ? '' : document.documentElement?.dataset?.updateMark || '';
    const view = markView({ owner, unread, outcome: update === 'error' ? 'error' : update ? 'done' : '' });
    const name = owner ? 'Open navigation · something waits for you' : unread ? 'Open navigation · new messages'
        : update === 'error' ? 'Open navigation · the last update failed'
            : update ? 'Open navigation · an update is waiting' : 'Open navigation';
    for (const toggle of document.querySelectorAll('[data-mobile-nav-toggle]')) {
        paintStatusMark(toggle.querySelector('.status-mark'), view);
        // Written only when it changes, so the interface language's overlay is not asked to translate it again.
        if (navToggleNames.get(toggle) !== name) {
            navToggleNames.set(toggle, name);
            toggle.setAttribute('aria-label', name);
        }
    }
}

// ACK exactly the revision painted. The server max-merges and clamps the cursor,
// so stale tabs cannot move it backwards or acknowledge unseen future output; the
// cursors it answers with, never the requested number, become this client's.
async function markProjectViewed(projectId, revision) {
    if (!projectId || !ownerReads()) return false;  // the observer mode reads nothing
    const seen = Math.max(0, Number(revision) || 0);
    let prefs;
    try {
        prefs = await fetchJson('/api/ui/preferences', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ project_seen_revision: { [projectId]: seen } }),
        });
    } catch {
        // The room was painted, but the durable monotonic ACK failed. Keep it
        // unread locally so polling or the next open retries the same revision.
        return false;
    }
    mergeProjectSeenRevisions(prefs?.project_seen_revision);
    return true;
}

// Shared read cursors only move forward here, so a late or stale answer can
// clear a dot another client read but never revive one.
function mergeProjectSeenRevisions(cursors) {
    state.projectSeenRevision = state.projectSeenRevision || {};
    let advanced = false;
    for (const [projectId, value] of Object.entries(cursors || {})) {
        const seen = Math.max(0, Number(value) || 0);
        if (seen <= (Number(state.projectSeenRevision[projectId]) || 0)) continue;
        state.projectSeenRevision[projectId] = seen;
        advanced = true;
    }
    if (!Array.isArray(lastProjectRows)) return advanced;  // a read-ahead answer reaches here with no cursor moved
    let changed = false;
    for (const row of lastProjectRows) {
        const unread = row._unread && projectUnread(row);
        if (row._unread !== unread) { row._unread = unread; changed = true; }
    }
    if (changed) paintProjectsNav();
    else patchProjectActivityMarkers();  // a cursor moved within an unread room
    return advanced;
}

// Another client may already have read what this one still shows unread. Each state snapshot
// or complete list that shows unread, in any row the list counts, re-reads the shared cursors, one read at a time.
let sharedSeenRead = null;
function refreshSharedProjectSeen() {
    sharedSeenRead ||= fetchJson('/api/ui/preferences', { cache: 'no-store' })
        .then((prefs) => { mergeMainSeenRevision(prefs); return mergeProjectSeenRevisions(prefs?.project_seen_revision); },
            () => false)
        .finally(() => { sharedSeenRead = null; });
}

// The feed changed: the list repaints its keyed rows (projects_nav.js), so focus and menu anchors survive a reorder.
function paintProjectsNav() {
    navProjects.hidden = false;
    projectsNav.paint();
    patchProjectActivityMarkers(projectActivityIndex);
}

// A Project row's one menu (project_create.js), from its ⋯ or by the row gesture bound once on the list below (a
// right-click, a long press, Shift+F10 or the ContextMenu key). It reads the row's Project as the menu opens, never a
// copy a closure kept, and opens with the row's mark and its words, then what its time stands for, read again from the
// row each time the open menu follows it (a first message, work that starts). Only the ⋯ says it has a popup. Says
// whether it opened.
function openProjectMenu(item, { anchor = null, point = null } = {}) {
    const id = item?.dataset.navProjectId;
    const project = projectsNav.row(id);
    if (!project || String(project.lifecycle || 'active') !== 'active') return false;
    // What the menu says of its row as now read: its name (renamed meanwhile in another window, the same id), its mark
    // and its words, and what its time stands for.
    const said = (row) => {
        const summary = projectActivityIndex.byChat.get(String(row.chat_id)) || IDLE_SUMMARY;
        return { name: String(row.name || ''), status: { view: markView({ mark: summary.mark, owner: summary.owner,
            unread: row._unread }), word: summary.word, text: markWords(summary, row._unread) }, when: whenWords(row) };
    };
    const kebab = item.querySelector('.nav-project-kebab');
    return openProjectRowMenu(project, {
        apiClient, anchorEl: anchor || item.querySelector('.nav-project-row'), point,
        menuButton: anchor === kebab ? kebab : null, fallbackFocus: projectsNav.keyboardHome(),
        ...said(project), follow: () => { const row = projectsNav.row(id); return row && said(row); },
        isPinPending: () => pendingProjectPins.has(project.id),
        onPin: (pinned) => setProjectPin(project, pinned),
        onChanged: (change = {}) => {
            if (change.optimistic && change.projectId) {
                const row = lastProjectRows.find(p => p.id === change.projectId);
                if (row) { row.lifecycle = 'deleting'; row._unread = false; }
                projectsNav.noteChange(change.projectId, { lifecycle: 'deleting' });
                if (navState.activeProjectId === change.projectId) closeProjectPanel();
                paintProjectsNav();
            } else refreshProjectsNav();
            // A delete the core answered is going away even if it is gone before a read shows it `deleting`.
            if (change.authoritative && change.lifecycle === 'deleting') forgetProjectPreviews([change.projectId], registryScope());
            projectsNav.refresh();  // a row beyond the feed takes its new name or lifecycle from the registry's list
            knownProjectsJson = '';
        },
    });
}
const disposeProjectRowGesture = navProjectsList ? bindRowMenuGesture({
    root: navProjectsList,
    rowOf: (node) => {
        const item = node?.closest?.('.nav-project-item');
        return item && navProjectsList.contains(item) && !item.classList.contains('is-deleting') ? item : null;
    },
    open: openProjectMenu,
}) : () => {};

// Pin or Unpin, in the row's menu or its own glyph, asks for the state its label named, so
// one shown before another window changed the pin never flips it back. The row moves only once saved.
async function setProjectPin(project, pinned) {
    if (pendingProjectPins.has(project.id)) return;
    pendingProjectPins.add(project.id);
    const focused = document.activeElement;
    try {
        paintProjectsNav();  // menu and glyph read the same in-flight save; neither predicts its result
        const { project: saved } = await apiClient.projectUpdate(project.id, { pinned });
        if (saved?.id !== project.id || saved.pinned !== pinned) throw new Error('Pin state was not confirmed');
        // Pre-response reads cannot overwrite this confirmation. The next forced
        // read shares the existing sequencer; only pinned is merged into the summary.
        stateSnapshots.retire();
        const row = lastProjectRows.find(p => p.id === project.id);
        if (row) row.pinned = saved.pinned;
        projectsNav.noteChange(project.id, { pinned: saved.pinned });  // a row beyond the feed too, newest now
        knownProjectsJson = '';
        renderProjectsNav(lastProjectRows, Array.from(state.projectChatIds));
        let keyboard = false;
        try { keyboard = focused?.matches(':focus-visible') === true; } catch { /* older selector support */ }
        if (keyboard && focused === document.activeElement && focused?.isConnected
                && focused.closest('.nav-project-item')?.dataset.navProjectId === project.id) {
            focused.scrollIntoView({ block: 'nearest', inline: 'nearest' });
            const head = primarySidebar.querySelector('.sidebar-head');
            if (head && getComputedStyle(head).position === 'sticky') {
                const overlap = head.getBoundingClientRect().bottom - focused.getBoundingClientRect().top;
                if (overlap > 0) primarySidebar.scrollTop -= overlap;
            }
        }
    } catch (err) {
        showToast(fmt('Could not save project pin: {error}', { error: err?.body?.error || err.message }), 'error');
    } finally {
        pendingProjectPins.delete(project.id);
        paintProjectsNav();
        refreshProjectsNav();
    }
}

function noteCreatedProject(project) {
    // Fan-out learns the confirmed room even when the original press no longer owns its landing.
    if (Number(project.chat_id)) state.projectChatIds.add(Number(project.chat_id));
    knownProjectsJson = '';
    return refreshProjectsNav();
}

let newProjectRefresh; // A parked dialog keeps its creation callback when reopened.
document.getElementById('nav-projects-add')?.addEventListener('click', async (event) => {
    event.stopPropagation();
    const navigation = projectNavigationGeneration;
    const project = await openNewProjectDialog({ apiClient, onCreated: (created) => { newProjectRefresh = noteCreatedProject(created); } });
    if (!project?.id) return;
    await newProjectRefresh;
    if (!peerAway() && navigation === projectNavigationGeneration) void openProjectPanel(project);
});

// Callers that must observe a read taken AFTER their own change (or after a
// socket open) force one, coalesced behind an in-flight read; the boot prefetch
// and the periodic poll join whatever page-wide read is in flight. Every read
// settles within its lifetime, so the boot's socket connect never waits forever.
async function refreshProjectsNav(force = true) {
    const request = await stateSnapshots.gate(force);
    if (request) await readStateSnapshot(stateSnapshots, request);
}

window.addEventListener('ouro:project-conversion', async ({ detail }) => {
    const navigation = ++projectNavigationGeneration;
    const payload = await detail.result.catch(() => null);  // the card owns any refusal
    if (!payload) return;
    await noteCreatedProject(payload.project);
    if (!peerAway() && navigation === projectNavigationGeneration) void openProjectPanel(payload.project);
});

// A Project reference (project_reference.js) asks to open its Project. It names the Project by id and name; fields a
// reference copied when it was drawn may be stale, so the open resolves the room itself (openProjectPanel).
window.addEventListener('ouro:open-project', (event) => {
    const project = event?.detail?.project;
    if (!project?.id) return;
    openProjectPanel({ id: String(project.id), name: project.name }, { openOnly: true, taskId: event.detail.task_id || '',
        quizId: event.detail.quiz_id || '', pointer: event.detail.pointer === true, answer: event.detail.answer || null });
});

// A contribution's `open.tab` or a placed card's door (contributions.js): the Widgets page, at the card it names once
// it is drawn (the tab its key names; a skill alone, that skill's first card).
window.addEventListener('ouro:open-widgets', async (event) => {
    const named = { skill: String(event?.detail?.skill || ''), key: String(event?.detail?.key || '') };
    const page = document.getElementById('page-widgets');
    if (!named.skill || !page || !await showPage('widgets')) return;
    const card = () => widgetCardOf(page, named);
    if (card()) return card().scrollIntoView({ block: 'nearest' });
    const observer = new MutationObserver(() => {
        if (!card()) return;
        observer.disconnect();
        card().scrollIntoView({ block: 'nearest' });
    });
    observer.observe(page, { childList: true, subtree: true });
    setTimeout(() => observer.disconnect(), 10000);  // a card that never comes leaves the page as it is
});

onReadAheadChange(() => { updateUnreadBadge(); mergeProjectSeenRevisions(); });  // a message read in full elsewhere
apiFetch('/api/ui/preferences', { cache: 'no-store' })
    .then((r) => (r.ok ? r.json() : null))
    .then((prefs) => {
        mergeProjectSeenRevisions(prefs?.project_seen_revision);
        mergeMainSeenRevision(prefs);
        observeMainRevision(null);
        setupResizablePanels(prefs || {});
        // Re-evaluate unread now that revision cursors are known.
        if (Array.isArray(lastProjectRows)) { knownProjectsJson = null; renderProjectsNav(lastProjectRows, Array.from(state.projectChatIds || [])); }
    })
    .catch(() => setupResizablePanels({}));

// The interface language is an install-wide setting, not a UI preference: the gateway
// answers the chosen tag and the memory the overlay paints from at /api/ui/i18n. Other
// clients learn about a change from the frames below; the settings save path broadcasts
// nothing, so these are the only cross-client signals.
markBootRead(apiClient.uiI18n()
    .then((i18n) => setLanguage(i18n.language, i18n).then(() => i18n))
    .catch(() => setLanguage(storedLanguage()).then(() => null)));
ws.on('ui_language_changed', () => { refreshDictionary(); });
ws.on('ui_i18n_updated', () => { refreshDictionary(); });
// Another interface language or dictionary (i18n.js applyPayload) is said again in the sidebar's own words, in place and
// from what it last read: the rooms' states, the Projects' rows, an open row's menu, Ouroboros's card and the ☰.
window.addEventListener('ouro:language-changed', () => {
    projectRooms = reconcileProjectRooms(projectRooms, projectRoomFacts).rooms;
    projectActivityIndex = buildProjectActivityIndex(projectRooms, [...state.projectChatIds], lastProjectRows);
    projectsNav.paint();
    patchProjectActivityMarkers(projectActivityIndex);
});

ws.on('open', () => {
    activitySocketDisconnected = false;
    stateSnapshots.retire();
    markProjectActivityUnknown();
    refreshProjectsNav(true); // the in-flight read predates the socket: one coalesced post-open read
    projectsNav.refresh();    // a find or browse in progress may have missed a change while the socket was down
    pendingBootRead().then(refreshDictionary); // every open, the first too: a frame sent before this subscription was missed (behind the boot read, whose older answer must not land last)
    loadVersion(); // a page the reload decision keeps may now face a core of another version
});
ws.on('close', () => {
    activitySocketDisconnected = true;
    stateSnapshots.retire();
    markProjectActivityUnknown();
});
// A backend-created project (e.g. the agent's promote_chat_to_task tool) pushes
// this so the live WS fan-out learns the new project chat_id immediately, instead
// of waiting for the periodic poll and misrouting early frames into the main chat.
// Add the chat_id SYNCHRONOUSLY from the payload so fan-out is correct before the
// async /api/state refresh returns; then refresh the full nav/list.
ws.on('projects_changed', (msg) => {
    const cid = Number(msg && msg.chat_id) || 0;
    if (cid) state.projectChatIds.add(cid);
    const openId = navState.activeProjectId;
    const navigation = projectNavigationGeneration;
    if (openId) {
        // A complete-list refresh may not include the open room. Re-read its exact registry row so a deletion started
        // elsewhere cannot leave a panel with a title for a room that no longer exists. Read failures keep the panel:
        // an unavailable answer is not proof of deletion.
        void apiClient.projectById(openId).then((data) => {
            const row = projectAnswer(openId, data);
            if (navigation !== projectNavigationGeneration || navState.activeProjectId !== openId) return;
            if (!row || row.lifecycle === 'deleting') closeProjectPanel();
        }).catch(() => {});
    }
    refreshProjectsNav();
    projectsNav.refresh();
});
// While shown: poll rooms every 3 s, other pages every 20 s, and refresh once on return (onWindowVisibility).
// Native hiding need not change document visibility, so it also needs the peer-away guard.
setInterval(function pollShownRoomState() { if (state.activePage === 'chat' && !document.hidden && !peerAway()) refreshProjectsNav(false); }, 3000);
setInterval(() => { if (!document.hidden && !peerAway() && state.activePage !== 'chat') refreshProjectsNav(false); }, 20000);
settingsControls = initSettings({ ...ctx, layers });
dashboardControls = initDashboard({ ...ctx, layers, places: restorePlaces });
logsControls = initLogs({ ...ctx, mount: document.getElementById('dashboard-panel-logs'), setControls: dashboardControls.setControls });
evolution = initEvolution({ ...ctx, mount: document.getElementById('dashboard-panel-evolution') });
const tabAnswer = (tab) => (answer) => dashboardControls.setTabAnswer(tab, answer);
initUpdates({ ...ctx, mount: document.getElementById('dashboard-panel-updates'), onTabAnswer: tabAnswer('updates') });
initActivity({ ...ctx, mount: document.getElementById('dashboard-panel-activity') });
initConsciousnessDashboard({ ...ctx, mount: document.getElementById('dashboard-panel-consciousness') });
const costs = initCosts({ ...ctx, mount: document.getElementById('dashboard-panel-costs'), setControls: dashboardControls.setControls, onTabAnswer: tabAnswer('costs') });
const disposeStorage = initStorage({ ...ctx, mount: document.getElementById('dashboard-panel-storage'), onTabAnswer: tabAnswer('storage') });
skillsControls = initSkills({ ...ctx, layers });
initWidgets(ctx);
initCircles(ctx);
const disposePeerFaces = bindPeerVisit({ ws, head: primarySidebar?.querySelector('.sidebar-head'), roomInstances,
    retiringRooms: () => rooms.retiring.values(), editorDirty: () => state.filesState?.editorDirty,
    claimNavigation: () => { const pressed = ++projectNavigationGeneration; return () => pressed === projectNavigationGeneration; },
    invalidateProjectNavigation: () => { projectNavigationGeneration += 1; }, showPage, onWindowVisibility });
const updateStatus = initUpdateStatus({ ...ctx, onStatus: dashboardControls.noteUpdateStatus });
// The interface size's one controller: the desktop keys work on every page, the slider lives in Settings.
getInterfaceSize();

const fadedScrollers = Array.from(document.querySelectorAll('.scroll-fade-y'), (el) => (bindScrollFade(el), el));
// Inside Telegram the host's chrome follows the shell (host_telegram.js); a no-op elsewhere.
const telegramHost = createTelegramHost({ layers });
telegramHost.bind();
window.addEventListener('pagehide', (event) => {
    if (event.persisted) return;
    evolution.dispose();
    updateStatus.dispose();
    costs.destroy();
    disposeStorage?.destroy();
    fadedScrollers.forEach((el) => replaceScrollFade(el));  // what is live on each, not the binding made at start (Files swaps its preview's)
    telegramHost.dispose();
    releaseMobileKeyboardForDrawer.dispose?.();
    disposeDrawerDrag();
    disposeProjectRowGesture();
    projectsNav.destroy();
    disposePeerFaces();
    ws.disposePeerVisibility();
});
loadVersion();
syncNavigationState();
openInitialPage(showPage, state.activePage);
// A new, unconfigured profile keeps the tab's About handback through the setup reload.
initOnboardingOverlay({ onReady: () => { void settingsControls.returnResetAbout(); } });

releaseMobileKeyboardForDrawer = bindKeyboardViewport({ telegramHost, shownRoom });

// Windows Alt / Layout Switch Menu-lock suppression (shared installer — the
// onboarding wizard document installs the same guard on its own iframe window).
installAltMenuSuppression();

// Desktop-shell link parity: one delegated interceptor + window.open shim that
// routes target="_blank"/download/data:/blob: intents over the pywebview
// bridge. Installs only when the bridge announces itself; inert in browsers.
installDesktopShellLinkInterceptor();
// Selection dismissal is document-wide; install it with other shell-level listeners,
// not per-room chat instances, so closing a Project room cannot remove Main's behavior.
bindDocumentSelectionDismissal(document, { onPress: () => rooms.forgetShownSelections([mainChat]) });
// Every strip (.ui-segment-group) on every page gets the one travelling fill, wherever its markup came from.
watchSegmentFills(document.body);

// Populate the project-thread isolation set BEFORE opening the socket so the live
// fan-out never misclassifies an early project frame as main-chat traffic during
// startup (chat.js::isMyThread relies on state.projectChatIds). Connect even if
// the prefetch fails, then ws.on('open') keeps it fresh.
refreshProjectsNav(false).finally(() => ws.connect());
