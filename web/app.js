/** Web UI orchestrator: shared state, navigation, page init, WS startup. */

import { createWS } from './modules/ws.js';
import { apiClient, fetchJson } from './modules/api_client.js';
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
import { draftPort, getContributions } from './modules/contributions.js';
import { modelCatalog } from './modules/model_catalog_store.js';
import { bridgeContributedActions } from './modules/message_actions.js';
import { registerMessageShare } from './modules/message_share.js';
import { startHostModules } from './modules/host_modules.js';
import { getHolds, reportFoundHolds } from './modules/holds.js';
import { startVoice } from './modules/voice_controls.js';
import { projectRoomOptions, startConversations } from './modules/conversation_controls.js';
import { createNotificationActivation, getNotifier } from './modules/notifications.js';
import { showToast } from './modules/toast.js';
import { captureObserverMode, createSharedSeenReader, noteReadAhead, onReadAheadChange, ownerReads, readAheadFor, readInitialPreferences, unreadCount } from './modules/read_ahead.js';
import { openNewProjectDialog, openProjectRowMenu, repositionProjectRowMenu } from './modules/project_create.js';
import { createProjectPin } from './modules/project_pin.js';

import { initLogs } from './modules/logs.js';
import { initEvolution } from './modules/evolution.js';
import { initSettings } from './modules/settings.js';
import { isDoorId, settingsAddress } from './modules/settings_pages.js';
import { initCostsPage } from './modules/cost_levels.js';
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
import { leadHeadWithFind, mountNavRail, pageById, renderNavRows, renderProjectsHeader } from './modules/pages.js';
import { bindPageBack, renderPageHeader } from './modules/page_header.js';
import { createRoomHeader, panicButtonHtml } from './modules/chat_header.js';
import { bindKeyboardViewport } from './modules/keyboard_viewport.js';
import { isCoarsePointer, isStackLayout, measurePinnedBars, onLayoutChange, roomCoversMain } from './modules/layout.js';
import { createLayerStack } from './modules/layers.js';
import { afterMotion } from './modules/motion.js';
import { createShellMotion } from './modules/shell_motion.js';
import { createRoomRetirement, roomSocket } from './modules/room_retire.js';
import { initPagePlaces } from './modules/page_places.js';
import { capturePagePlace, createPageNavigation, canLeavePage, openInitialPage } from './modules/page_navigation.js';
import { createPlaceWindow } from './modules/place_window.js';
import { setupResizablePanels } from './modules/panel_widths.js';
import { createTelegramHost } from './modules/host_telegram.js';
import { bindTelegramReopen } from './modules/telegram_reopen.js';
import { DRAWER_DRAG, bindDrawerDrag } from './modules/drawer_drag.js';
import { haptic } from './modules/haptics.js';

import { fmt, markBootRead, pendingBootRead, refreshDictionary, setLanguage, storedLanguage, tr } from './modules/i18n.js';
import { initOnboardingOverlay } from './modules/onboarding_overlay.js';
import { installAltMenuSuppression, installDesktopShellLinkInterceptor, modalSurfaces } from './modules/ui_helpers.js';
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
const navState = {
    activeProjectId: null,
    mobileDrawerOpen: false,
};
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
// The one window the five places open in, over everything: made before any of them mounts (place_window.js).
const placeWindow = createPlaceWindow({ app: document.getElementById('app'), layers, room: () => shownRoom(), leave: leavePlace,
    clearReturns: () => pageNavigation.clear() });
const pageNavigation = createPageNavigation({ layers, page: () => state.activePage, capture: opener => capturePagePlace({
    state, navState, settingsControls, dashboardControls, projectInstances, projectPanelTitle,
    rooms, mainChat, logsControls, restorePlaces, commitPage,
}, opener), canLeave: key => canLeavePage(key, state, beforePageLeaveHandlers), land: () => restorePlaces.land(document.querySelector('.page.active')),
leave: () => rooms.rememberSelection(shownRoom()), uncovered: () => placeWindow.uncovered() });
// Back stands in the header on top: an open place's, else the open Project's, else Main's.
bindPageBack({ layers, currentHeader: () => state.activePage === 'chat' && navState.activeProjectId
    ? document.querySelector('.project-panel-bar') : document.querySelector(`#page-${state.activePage} > .app-page-header`) });
const primarySidebar = document.getElementById('primary-sidebar');
// The shell's motion and exposure (shell_motion.js): presentation only; what it uncovers is offered to the room shown.
const shellMotion = createShellMotion({ content: document.getElementById('content'),
    isStack: () => isStackLayout(), modals: () => modalSurfaces(document),
    projectRoom: (id) => (rooms.retiring.get(id) || projectInstances.get(id))?.page,
    offerRead: () => { const room = shownRoom(); if (room?.readExposed?.()) room.offerExposedRead?.(); } });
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
// Pin and Unpin of a Project (project_pin.js), made before the list that offers them.
const projectPin = createProjectPin({ sidebar: primarySidebar, nav: () => projectsNav, rows: () => lastProjectRows,
    snapshots: () => stateSnapshots, paint: paintProjectsNav, refresh: refreshProjectsNav,
    repaint: () => { knownProjectsJson = ''; renderProjectsNav(lastProjectRows, Array.from(state.projectChatIds)); } });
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
    pin: projectPin.save, isPinPending: projectPin.saving });
const projectInstances = new Map();
const projectPaintRequests = new Map();
// The question reveal the current showing is still making (revealProjectQuestion):
// no read decides during it. A close or another showing retires it.
const projectReveals = new Map();
let knownProjectsJson = '';
let lastProjectRows = [];
let projectsFeedOrder = 0;  // the generation of the state read that carried `projects`, set with those rows
let projectRooms = new Map();
// The facts the rooms were last read from (`{}` while unconfirmed), read again for a new interface language (below): not
// the sequencer's latest(), which a confirmed pin's retire() clears while the rooms stand.
let projectRoomFacts = {};
let projectActivityIndex = buildProjectActivityIndex();
let activitySocketDisconnected = false;
const navToggleNames = new WeakMap();  // each ☰'s last written name (paintNavToggles)
const MAIN_ROW_TITLE = pageById('chat').hint;  // the card's own tooltip (pages.js), under what its dot adds
let mainRowTitle = MAIN_ROW_TITLE;  // the tooltip last written on Ouroboros's card (paintMainRow)
let shownProjectId = null, syncs = 0;  // the Project the last navigation sync showed, so a close is told from no change
let focusedProjectRow = null;
document.addEventListener('focusin', (event) => {
    focusedProjectRow = event.target.closest?.('[data-nav-project-id]') ? event.target : null;
});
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
    const pageName = String(name || '').trim(), moved = settingsAddress(`page:${pageName}`);
    if (!isDoorId(moved)) return openSettings(moved, options);  // a place that is a page of Settings now (`#skills`)
    if (!document.getElementById(`page-${pageName}`)) return false;
    return pageNavigation.go(options.key || pageName, turn => commitPage(pageName, options, turn), options);
}

// `state.activePage` is what is on top: a place open in the window over the rooms, else 'chat'. `turn` changes the returns
// (page_navigation.js), once the window's layer is in the stack or out of it and before the place hears that it is shown.
function commitPage(pageName, options = {}, turn = () => {}) {
    const changingPage = state.activePage !== pageName;
    if (changingPage) {
        // What a room opened over the whole app closes under a place; the field in use in a place lets go while it shows.
        if (state.activePage === 'chat') { revisionUnder = state.mainVisibleRevision; for (const room of roomsOnScreen()) room.closeOver?.(); } else placeWindow.letGo();
        restorePlaces.take();  // the scrolls of the page going, still waiting for their frame (page_places.js)
        state.activePage = pageName;
        // Before the window takes the focus, which ends a selection in WebKit; and both measure before a page is shown for them.
        if (pageName !== 'chat') coverRooms();
        placeWindow.show(pageName);
        document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
        document.getElementById(`page-${pageName}`)?.classList.add('active');
    }
    turn();
    if (changingPage) {
        window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: pageName, reveal: Boolean(options.reveal) } }));
    }
    // Main pressed again while it is the page shown is an opening; shown from elsewhere it is a return (enterMain).
    if (pageName === 'chat' && !changingPage && options.closeProject !== false && !options.reveal) enterMain('land');
    // A place leaves the open Project under it; Main's page closes it.
    if (options.closeProject ?? pageName === 'chat') closeProjectPanel({ sync: false, reveal: options.reveal });
    else if (pageName !== 'chat') supersedeLandings();
    if (options.closeDrawer !== false) navState.mobileDrawerOpen = false;
    options.enter?.();
    if (options.sync !== false) syncNavigationState();
    if (changingPage && pageName !== 'chat') placeWindow.takeFocus();
}

// Every way of closing the window but a way into a conversation (place_window.js): the guards are asked, a landing still on
// its way lands nowhere, and the rooms stand as they were left, the open Project with them.
async function leavePlace() {
    if (await canLeavePage('chat', state, beforePageLeaveHandlers) === false) return false;
    supersedeLandings();
    layers.batch(() => commitPage('chat', { closeProject: false }));
    return true;
}

async function openSettings(path = '', options = {}) {
    return settingsControls ? settingsControls.open(path, options) : showPage('settings');
}

async function openDashboardTab(tabName, options = {}) {
    return showPage('dashboard', { ...options, key: `dashboard:${tabName}`,
        enter: () => dashboardControls?.activateTab(tabName, options) });
}
// A line elsewhere that points at a Dashboard tab (a quiet place's sheet at Consciousness) asks for it by this event.
window.addEventListener('ouro:open-dashboard', (event) => { void openDashboardTab(String(event.detail?.tab || 'activity'), { row: event.detail?.row }); });
window.addEventListener('ouro:update-mark', () => paintNavToggles());

// Main's unread standalone messages, the count a Project's revision gives; unknown counts none.
function mainUnreadCount() {
    const { mainVisibleRevision: revision, mainSeenRevision: seen } = state;
    return Number.isSafeInteger(revision) && Number.isSafeInteger(seen) ? unreadCount(revision, seen, readAheadFor(1)) : 0;
}

// Main is the room on screen only while no place is open and no Project over it.
function mainOnScreen() {
    return state.activePage === 'chat' && !navState.activeProjectId;
}

// Selection commits before the drawer, inert layer and arriving room finish moving. A feed may load underneath;
// only its exposure can earn read credit, never under an open place or a window still on its way out. Main beside an open
// non-covering Project shows; a leaving one still hides it.
function isReadExposed(page) {
    if (state.activePage !== 'chat' || !page.isConnected || page.hidden) return false;
    // Asked before `inert`: the shell offers a read again only for a cover it was asked about (setup's makes the app inert).
    if (shellMotion.coversReading() || navState.mobileDrawerOpen || page.closest('[inert], [data-leaving], [data-covered]')) return false;
    if (page !== mainChat?.page) return page === shownRoom()?.page && shellMotion.panelExposed(projectPanel);
    return projectPanel?.hidden !== false || (Boolean(navState.activeProjectId) && !roomCoversMain());
}

// Its new messages count on its row and in ☰'s dot (DESIGN "Shell") while a Project is the room chosen; a place chooses none.
const awayMainUnread = () => (navState.activeProjectId ? mainUnreadCount() : 0);

function updateUnreadBadge() {
    const btn = document.querySelector('[data-nav-page="chat"]');
    let badge = btn?.querySelector('.unread-badge');
    const count = awayMainUnread();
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
let mainOpening = true, revisionUnder = null;  // the app's start opens Main once, unless the reader moved it first (DESIGN "Unread"); its revision as a place opened
function observeMainRevision(revision, reconcile = true) {
    if (Number.isSafeInteger(revision)) state.mainVisibleRevision = revision;
    if (!Number.isSafeInteger(state.mainVisibleRevision)) return;
    mainBaselineRevision ??= state.mainVisibleRevision;
    if (document.hidden) return void updateUnreadBadge();
    const focused = document.hasFocus?.() !== false, unread = mainUnreadCount() > 0;
    // A visible window can observe another client's reads without offering an ACK of its own.
    if (reconcile && (!state.mainSeenLoaded || unread || (state.mainSeenRevision === null && (!focused || !ownerReads())))) {
        refreshSharedProjectSeen();
    }
    if (focused && state.mainSeenLoaded) {
        if (state.mainSeenRevision === null) void seedMainCursor();
        else if (unread) void (mainOpening ? enterMain('land') : acknowledgeMainAfterPaint());
        if (state.activePage === 'chat' || !unread) mainOpening = false;  // else it waits until Main can be seen, or its reader moves
    }
    updateUnreadBadge();
}

// Every way onto Main but a reveal (a task's place, its own anchor) passes here (DESIGN "Unread"). An opening (`land`:
// the app's start, Main pressed again while shown) lands an unread Main on its newest arrival; a notification leads to
// the present, unread on that arrival. A return (from another page, a Project closed over it, a window shown again) is
// chat.js `resume`: left following, that same landing; left in older history, its place, ↓ marked and unread.
function enterMain(how = 'return') {
    const shown = mainOnScreen(), unread = shown && mainUnreadCount() > 0;
    // A return keeps its place (owner, 7 Nov 2026): `|| (how === 'return' && unread)` appended here would land every
    // unread return instead, as #2911 alone did; a window shown again keeps its place either way.
    const lands = how === 'land' || how === 'notification';
    if (!lands) void mainChat?.resume?.(unread);
    else if (unread || how === 'notification') void mainChat?.showLatest?.({ arrive: unread, automatic: true });
    // Its read is offered only while Main is the room on screen.
    if (shown) { mainOpening = false; void acknowledgeMainAfterPaint(); }
}

// The shared cursor only moves forward here (a stale answer never revives a read number). Only an answer that
// carries the key knows it: a failed read leaves it unknown, and an unknown cursor is never initialized.
function mergeMainSeenRevision(prefs) {
    const value = prefs?.main_seen_revision;
    if (prefs?.unreadable === true || (value !== null && !Number.isSafeInteger(value))) return false;
    noteReadAhead(prefs);  // what the owner read in full in another room (read_ahead.js)
    state.mainSeenLoaded = true;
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
    if (document.hidden || document.hasFocus?.() === false || !mainOnScreen() || mainChat?.archiveOpen?.()
        || !mainChat?.refreshHistory || !Number.isSafeInteger(revision)) return;
    if (!Number.isSafeInteger(state.mainSeenRevision)) return seedMainCursor();
    if (revision <= state.mainSeenRevision) return;
    if (mainPaintRequest && mainPaintRequest.revision >= revision) return mainPaintRequest.promise;
    const promise = (async () => {
        let paint = null;
        try { paint = await mainChat.refreshHistory({ revision }); } catch (err) {
            console.error('Main history paint failed:', err);
        }
        if (paint?.read && Number(paint.revision) === revision && mainOnScreen() && mainChat.readExposed?.() !== false) {
            await markMainViewed(revision);
        }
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

// The closed drawer lies under the room: inert and out of the tab order, from the tap. Docked, an open place holds the
// sidebar inert until its window has gone (layers.js).
function syncSidebarInert() {
    const shut = isStackLayout() && !navState.mobileDrawerOpen;
    if (primarySidebar && primarySidebar.inert !== shut && (shut || !placeWindow.covers())) primarySidebar.inert = shut;
}

function syncNavigationState(resample = false) {
    const focused = document.activeElement; // before a closing layer hides or restores its focus
    const activeProjectId = navState.activeProjectId, turn = ++syncs;
    syncMainLifetime();
    syncProjectLifetime();
    coverRooms();
    const drawerOpen = Boolean(navState.mobileDrawerOpen), placeOpen = placeWindow.isOpen();
    const uncovering = placeWindow.gone();  // a closed window's way out: it covers the rooms until then
    const exposureChanged = shellMotion.syncRoom(activeProjectId || '', drawerOpen, projectPanel);
    document.body.classList.toggle('nav-drawer-open', drawerOpen);
    primarySidebar?.classList.toggle('open', drawerOpen);
    document.querySelectorAll('[data-mobile-nav-toggle]').forEach((button) => {
        button.setAttribute('aria-expanded', drawerOpen ? 'true' : 'false');
    });
    // The end of the room card's motion: the covered room's inert, the scrim and a room that was left wait for it.
    const settled = shellMotion.settled();
    syncDrawerScrim(drawerOpen, settled);
    syncSidebarInert();

    // One chosen row at a time, the row of the room on screen: the open Project's (owner Q6), else Main's. A place opens in a
    // window over it and chooses none.
    const choose = (button, chosen) => {
        button.classList.toggle('active', chosen);
        if (chosen) button.setAttribute('aria-current', 'page');
        else button.removeAttribute('aria-current');
    };
    document.querySelectorAll('[data-nav-page]').forEach((button) => choose(button, !activeProjectId && button.dataset.navPage === 'chat'));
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
            arrived = shellMotion.arrivePanel(projectPanel, activeProjectId, () => projectInstances.get(activeProjectId)?.hasPaintedWords?.());
        } else if (!projectPanel.hidden) {
            shellMotion.cancelArrival();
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
        if (activeProjectId) layers.push({ id: 'project', el: projectPanel, modal: covers, before: 'place',
            live: [projectPanelBackdrop, covers && !isStackLayout() ? primarySidebar : null].filter(Boolean),
            onClose: (reason) => {
                const jump = layers.returnPage();
                if (jump?.destination !== `project:${activeProjectId}`) return closeProjectPanel();
                // Back to a place that lay over this very Project: it stays open under the window, its layer with it.
                return jump.onClose(reason).then(() => navState.activeProjectId !== activeProjectId);
            }, focus: focusProjectRoom });
    }, { inertAfter: placeOpen ? placeWindow.arrived() : leaving || uncovering ? Promise.all([settled, exit, uncovering])
        : isStackLayout() ? settled : covers ? arrived : null });
    // The inert release is registered first, the last sync's (layers.js): it alone uncovers. A read behind the drawer keeps its notice.
    Promise.all([settled, exit, uncovering]).then(() => {
        if (turn !== syncs || navState.mobileDrawerOpen || placeWindow.covers()) return;
        syncSidebarInert();
        coverRooms();
        const room = shownRoom(), selected = room?.keptRanges || roomCoversMain() ? room : mainChat;
        const closed = placeWindow.giveBack(Boolean(selected?.keptRanges));
        rooms.restoreSelection(selected);
        // What came to a Main that went on living under the window is met now, as on any return; a jump lands by itself.
        if (closed && room === mainChat && !placeWindow.asSheet() && mainUnreadCount() > 0 && (mainOpening || state.mainVisibleRevision !== revisionUnder)) enterMain(mainOpening ? 'land' : 'return');
        else if (closed === false) mainOpening = false;
        room?.showHistoryNotice?.();
    });
    if (exposureChanged || leaving || uncovering || resample) shellMotion.afterExposure([settled, exit, arrived, uncovering]);
    // Last: the list's pin group and an open row menu settle, and a closed Project's focus finds its place.
    projectsNav.markPinGroup();
    if (shownProjectId && !activeProjectId) focusAfterProjectClosed(shownProjectId, focused);
    shownProjectId = activeProjectId;
    // Main's count and ☰'s dot follow the room chosen; a composer mounted since the last paint carries its ☰ too.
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
    syncNavigationState(true);
});

// A page pressed in the sidebar: Main, or a place in its window, as it was left. Pressed in the open drawer it closes that.
document.querySelectorAll('[data-nav-page]').forEach(btn => {
    btn.addEventListener('click', () => void showPage(btn.dataset.navPage, { map: true }));
});
document.addEventListener('click', (event) => {
    const toggle = event.target.closest('[data-mobile-nav-toggle]');
    if (!toggle) return;
    setMobileDrawerOpen(!navState.mobileDrawerOpen);
});
// Save before a navigation control takes focus or its drawer makes the current room inert. An ordinary press is left
// to the selection's dismissal (selection_lifecycle.js): the owner's click ends the selection, but not a click on the way
// into a place (its icon, ☰ before it, the budget), whose window leaves the rooms as they were.
let placePressed = false;
document.addEventListener('pointerdown', (event) => {
    const control = event.target.closest('[data-mobile-nav-toggle], [data-nav-page], [data-project-id], #project-panel-close, .chat-budget-pill');
    placePressed = Boolean(control?.matches('[data-nav-page]:not([data-nav-page="chat"]), [data-mobile-nav-toggle], .chat-budget-pill'));
    if (!control || (ordinaryPress(event) && !placePressed)) return;
    for (const room of roomsOnScreen()) rooms.rememberSelection(room);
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
// The drawer follows a finger (drawer_drag.js; DRAWER_DRAG switches it off), never under an open place; ☰ and × remain.
const disposeDrawerDrag = DRAWER_DRAG ? bindDrawerDrag({
    sidebar: primarySidebar, scrim: navDrawerBackdrop, also: movingRooms, sheet: placeWindow,
    isOpen: () => navState.mobileDrawerOpen, setOpen: (open) => setMobileDrawerOpen(open),
    isStack: () => isStackLayout() && !placeWindow.covers(), isCoarse: () => isCoarsePointer(),
    onHold: shellMotion.hold, onLayout: (sync) => onLayoutChange(() => sync()), onSnap: () => haptic('snap'),
}) : () => {};
const navDrawerClose = document.getElementById('nav-drawer-close');
if (navDrawerClose) {
    navDrawerClose.innerHTML = SHELL_ICONS.close;
    navDrawerClose.addEventListener('click', () => setMobileDrawerOpen(false));
}

// While a Project panel paints, Main defers first hydration (bounded in chat.js).
let projectPanelOpeningSince = 0;
let mainChat;
let evolution = null;  // Dashboard → Evolution, which takes every sequenced snapshot too (its campaign controls)
const stateSnapshots = createStateSnapshotSequencer((data, requestedAt, generation, carried, dispatchOrder) => {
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
    if (data.task_bindings) applyTaskBindings(data.task_bindings);  // null: unchanged, never filled here
    hydrateOpenChatsFromState(data, requestedAt, dispatchOrder);
    evolution?.hydrateStateSnapshot(data);
    projectHeader?.update(data);
    settingsControls?.stateApplied(data);
    observeMainRevision(data.main_visible_revision);
}, undefined, (requestedAt, _generation, dispatchOrder) => {
    markProjectActivityUnknown();
    hydrateOpenChatsFromState(null, requestedAt, dispatchOrder);
    evolution?.hydrateStateSnapshot(null);
});
projectHeader?.followState(stateSnapshots);  // its failed reads and retired bodies, beside the bodies applied above

const ctx = {
    ws,
    state,
    showPage,
    isReadExposed,
    onReadingLatest: () => void acknowledgeMainAfterPaint(),
    openSettings,
    openDashboardTab,
    uncovered: () => placeWindow.uncovered(),  // settles once a room a closing window still covers can take the focus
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

// Notifications: ONE notifier and ONE subscription per client. A room that the
// owner left is hidden and quiet, and some are destroyed, so the subscription
// cannot live inside a room — it would go silent
// in exactly the case notifications exist for. app.js owns only the click
// destination, the in-app fallback surface and which chats are the owner's;
// every rule lives in modules/notifications.js.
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
            closeNotificationReaders();
            return openProjectPanel(project, { ...options, latest: true });
        },
        capture: (at = projectNavigationGeneration) => ({ origin: pageNavigation.capture(), current: () => at === projectNavigationGeneration }),
        unavailable: () => showToast('This notification’s destination is unavailable.'),
        openMain: async () => {
            closeNotificationReaders();
            if (await showPage('chat')) enterMain('notification');
        },
    }),
});

function closeNotificationReaders() {
    // A resolved notification leads to its message, with no document over it.
    mainChat?.closeTransient?.();
    for (const inst of projectInstances.values()) inst.closeTransient?.();
}

// Main's first gesture or explicit navigation (including both ways to a question) beats a late read cursor.
mainChat = initChat({ ...ctx, ws: roomSocket(ws), onNavigate: () => { mainOpening = false; } });
for (const id of ['chat-messages', 'chat-scroll-bottom']) for (const type of ['wheel', 'touchstart', 'pointerdown', 'keydown']) document.getElementById(id)?.addEventListener(type, () => { mainOpening = false; }, { passive: true });
// Ctrl+F or Cmd+F searches the room in front (chat_search.js): Main while the focus is in it, else the open Project,
// else Main. An open place, the drawer, a dialog or a menu keeps the key.
bindChatSearchKeys({ room: () => {
    if (navState.mobileDrawerOpen || placeWindow.covers()) return null;
    const inMain = mainChat.page.contains(document.activeElement) && !mainChat.page.closest('[inert]');
    return inMain ? mainChat : projectInstances.get(navState.activeProjectId) || mainChat;
} });
const disposeFiles = initFiles({ ...ctx, layers });
// Skills' contributions (CLIENT_CONTRACT §11): one store, read now and on every lifecycle change; their message
// actions join the row registry, and their page modules mount unless this start skips them (host_modules.js). Voice
// (voice_controls.js) reads their speech engines: the dictation mic, "+" → Add dictation… and Read aloud.
const contributions = getContributions();
contributions.attach({ ws }); modelCatalog.attach({ ws });  // and another window's pinned model reaches every Model sheet
const visibleDraft = placeWindow.closingDraft(draftPort(() => projectInstances.get(navState.activeProjectId) || mainChat));
bridgeContributedActions({ store: contributions, draft: visibleDraft });
registerMessageShare();
startVoice({ hosts: startHostModules({ store: contributions, draft: visibleDraft, ws }) });
startConversations({ hosts: startHostModules(), openSettings, roomOptions: projectRoomOptions({ rows: () => lastProjectRows, nav: navState, state, title: projectPanelTitle, freshProjectRow, openProjectPanel, showPage, putAway: (pid) => rooms.putAway(pid) }) });
// The starts the previous page did not outlive are named in the chat that owns each item (holds.js, POST /api/ui/holds).
reportFoundHolds(getHolds(), (payload) => apiClient.reportUiHolds(payload));

// Every room is offered the snapshot; a room away takes none and reads the state again on its return (chat.js).
function hydrateOpenChatsFromState(data, snapshotRequestedAt, dispatchOrder) {
    for (const room of [mainChat, ...projectInstances.values()]) room?.hydrateStateSnapshot?.(data, snapshotRequestedAt, dispatchOrder);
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
const rooms = createRoomRetirement({ instances: projectInstances, cancelPaint: cancelProjectPaint, restorePlaces, latestSnapshot: stateSnapshots.latestSnapshot });

// The rooms on screen, Main and the open Project, and two questions about each. Does something cover it: an open place,
// until its window has gone, or over Main a Project that takes its whole column, the phone's card or a finger's
// (`covered`)? May it go on living there (`mayLive`)? Under a window it does, so closing it finds the room as it went on;
// under a place that opened as a phone's sheet, and Main under such a Project, it rests.
function roomsOnScreen() {
    return [mainChat, projectInstances.get(navState.activeProjectId)].filter(Boolean);
}
function underProject(room) {
    return room === mainChat && Boolean(navState.activeProjectId) && roomCoversMain();
}
function covered(room) {
    return state.activePage !== 'chat' || placeWindow.covers() || underProject(room);
}
function mayLive(room) {
    return !underProject(room) && (state.activePage === 'chat' || !placeWindow.asSheet());
}
// Both hear whether something covers them (room_retire.js `cover`); one away hears it as it is shown again.
function coverRooms() {
    for (const room of roomsOnScreen()) rooms.cover(room, covered(room));
}

// Main is away while it may not live; back, it returns. A hidden window changes neither: Main shown in it stays live
// (chat.js draws what it kept once shown), Main away waits to be shown.
function syncMainLifetime(how = 'return', showEvent) {
    if (!mayLive(mainChat)) rooms.suspend(mainChat, state.activePage === 'chat' ? 'room' : 'place');
    else if (!document.hidden && mainChat.ws.paused) {
        rooms.restore(mainChat, showEvent);
        enterMain(how);
    }
}
// So is the open Project under a sheet; back, it lands as at its own opening.
function syncProjectLifetime() {
    const id = navState.activeProjectId, project = projectInstances.get(id);
    if (!project) return;
    if (!mayLive(project)) rooms.suspend(project, 'place');
    else if (!document.hidden && project.ws.paused) {
        rooms.restore(project);
        void landInProject(freshProjectRow({ id, chat_id: project.chatId }), project, {});
    }
}
document.addEventListener('visibilitychange', (event) => {
    syncMainLifetime('window', event);
    if (document.hidden) return;
    // The Project shown stayed live; its inner boxes take back a place an engine dropped while hidden. One that rests
    // under an open place waits for it to close.
    const project = projectInstances.get(navState.activeProjectId);
    if (mayLive(project)) rooms.restore(project);
    // Back on screen the live selection is the rooms' own; a copy kept for a room away would undo its later end. A room
    // under the drawer holds none: its copy waits for the drawer to close.
    rooms.forgetShownSelections([mainChat], { keepCovered: true });
    // Share this show's read with any room that replayed state-changing frames.
    refreshProjectsNav(true, event);
});

let projectNavigationGeneration = 0;
// What every navigation of the rooms does, whether or not it closes a Project: a lookup, a jump or a reveal still on its
// way lands nowhere.
function supersedeLandings() {
    projectNavigationGeneration += 1;
    projectReveals.clear();
}
function closeProjectPanel({ sync = true, reveal = false } = {}) {
    supersedeLandings();
    const activeId = navState.activeProjectId;
    navState.activeProjectId = null;
    // Anything left is a room away (room_retire.js): hidden, quiet, its paint cancelled when it was put away.
    if (activeId) rooms.retire(activeId);
    const beside = !mainChat?.ws?.paused;  // docked beside the room, Main stayed live
    if (sync) syncNavigationState();
    // Leaving a Project for Main is a return (enterMain), made here beside it; covered, it is Main's coming back
    // (syncMainLifetime, in the sync above or here). A reveal keeps its anchor.
    if (!activeId || state.activePage !== 'chat' || reveal) return;
    if (beside) enterMain();
    else if (!sync) syncMainLifetime();
}

async function openProjectPanel(project, { closeDrawer = true, openOnly = false, taskId = '', quizId = '', sourceReveal = null, answer = null, pointer = false, latest = false, map = false, origin = null } = {}) {
    if (sourceReveal && !sourceReveal.current()) return null;
    // A reference may carry a stale deleting/closed projection. It still names an id that must be checked against the
    // registry before we decide whether to stay put; rejecting it here would skip the exact lookup and hide the reason.
    if (!project?.id) return;
    const navigation = ++projectNavigationGeneration;
    // A door's jump (`answer`) and the reveal it starts are one navigation, by its claim: the generation it holds and the
    // return layer it pushed (page_navigation.js `continues`). A row that moved continues it and takes it over here.
    const claim = sourceReveal?.continues || (answer ? { navigation, layer: null } : null);
    if (claim) claim.navigation = navigation;
    const current = () => navigation === projectNavigationGeneration && (!sourceReveal || sourceReveal.current());
    // What the press leaves, held before anything below is read; a lookup before this call hands its own (`origin`).
    const left = () => (map === true ? null : origin || pageNavigation.capture());
    if (navState.activeProjectId === project.id) {
        const veiled = placeWindow.isOpen();
        if (veiled) {  // over this very room: the window closes first, and the room's header names the place left
            if (await showPage('chat', { map, origin: left(), key: `project:${project.id}`, closeProject: false, continues: claim, current }) === false || !current()) return;
            void placeWindow.uncovered()?.then((free) => { if (free && document.activeElement === document.body) focusProjectRoom(); });
        } else if (map) layers.batch(() => pageNavigation.clear());
        if (closeDrawer && navState.mobileDrawerOpen) setMobileDrawerOpen(false);
        if (!openOnly && !veiled) { layers.back('project-toggle'); return; }
        if (!sourceReveal && !answer && !latest && !(taskId && quizId)) return;
        const inst = projectInstances.get(project.id);
        // A notification also supersedes an older reveal and its paint in the room already on screen.
        if (latest && !sourceReveal && !(taskId && quizId)) { projectReveals.delete(project.id); cancelProjectPaint(project.id, inst); }
        return landInProject(freshProjectRow(project), inst, { taskId, quizId, latest, sourceReveal, answer, navigation, claim });
    }
    const from = left();
    // A registry row opens directly; resolve a reference by id before changing rooms. Only jumps need a return.
    if (!(Number.isSafeInteger(project.chat_id) && project.chat_id > 1)) project = await resolveProjectRoom(project, navigation);
    if (!project) return;
    state.projectChatIds.add(project.chat_id);  // known from here: a refused send's notice carries no stamp (gateway/ws.py)
    projectReveals.clear();
    // perf2 P4.2: signal chat.js that a panel open is in flight so Main's
    // deferred first hydration yields the CPU to this build/paint.
    projectPanelOpeningSince = Date.now();
    try {
        // One paint for the whole step (the sync below): a handover leaves the room that was on screen.
        let inst, built = false;
        const movedToChat = await showPage('chat', { map, origin: from, key: `project:${project.id}`, closeProject: false, closeDrawer: false, sync: false,
            continues: claim, current,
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
async function revealQuotedSource(address, chatId, isCurrent, locate = null, continues = null, origin = pageNavigation.capture()) {
    const navigation = continues ? continues.navigation : projectNavigationGeneration;
    const current = () => navigation === projectNavigationGeneration && isCurrent();
    if (!current()) return null;
    let project = null, page = null;
    if (chatId !== 1) {
        const data = await fetchJson(`/api/projects?chat_id=${encodeURIComponent(chatId)}`);
        if (!current()) return null;
        project = data?.projects?.length === 1 ? data.projects[0] : null;
        if (!project || project.lifecycle !== 'active' || Number(project.chat_id) !== chatId) return { state: 'unavailable' };
    }
    // Main may draw a task from tool evidence alone, before around-history has a message to find.
    // Use a drawn card at once; otherwise let the room's own return draw it before looking up the address.
    const task = chatId === 1 && address.startsWith('task:');
    const returning = task && !mainChat.drawsSource(address) && mainChat.forJump?.();
    if (returning && (!(await returning) || !current())) return null;
    if (!task || !mainChat.drawsSource(address)) {
        // A current refusal takes the saved text and every copy painted from it, as a room's own reads do.
        page = await apiClient.chatHistory({ chatId, around: address, tags: { reason: 'navigate', mode: 'around' } })
            .catch((error) => { if (current()) previewsRefused(error); throw error; });
        if (!current()) return null;
        if (page?.anchor?.state !== 'found') return page?.anchor || { state: 'unknown' };
        const matches = address.startsWith('task:') ? page.anchor.task_id === address.slice(5)
            : page.anchor.row_address === address && page.anchor.chat_id === chatId;
        if (!matches) return { state: 'unknown' };
        // A letter's words too long for its card are read before the room changes too (peer_letter_card.js `letterLocator`).
        if (locate?.ready) {
            await locate.ready(page, (project ? projectInstances.get(project.id) : mainChat)?.page);
            if (!current()) return null;
        }
        if (project) return openProjectPanel(project, { openOnly: true, origin, sourceReveal: { address, page, current: isCurrent, locate, continues } });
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
    // What the door leaves is held at its press: Main shows at once and is read in place, a Project only after two reads.
    const inMain = detail.chat_id === 1, origin = pageNavigation.capture(detail.opener);
    if (inMain && !await showPage('chat', { reveal: true, origin })) return;
    try {
        const result = await revealQuotedSource(`task:${detail.task_id}`, detail.chat_id,
            () => !inMain || state.activePage === 'chat', null, null, inMain ? undefined : origin);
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
            && !globalThis.document?.hidden && globalThis.document?.hasFocus?.() !== false
            && inst.readExposed?.() !== false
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
    const unread = awayMainUnread() > 0 || projectsNav.unreadRows().length > 0;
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

function applySharedSeen(prefs) {
    const firstMainRead = !state.mainSeenLoaded;
    mergeMainSeenRevision(prefs);
    mergeProjectSeenRevisions(prefs.project_seen_revision);
    // Whichever GET first supplies the cursor can finish the opening, but does not demand another GET.
    if (firstMainRead && state.mainSeenLoaded) observeMainRevision(null, false);
}

// Reconcile against other clients on the existing state/list cadence, one read at a time.
const refreshSharedProjectSeen = createSharedSeenReader(applySharedSeen, () => !document.hidden);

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
        return { name: String(row.name || ''), name_is_fallback: row.name_is_fallback, status: { view: markView({ mark: summary.mark, owner: summary.owner,
            unread: row._unread }), word: summary.word, text: markWords(summary, row._unread) }, when: whenWords(row) };
    };
    const kebab = item.querySelector('.nav-project-kebab');
    return openProjectRowMenu(project, {
        apiClient, anchorEl: anchor || item.querySelector('.nav-project-row'), point,
        menuButton: anchor === kebab ? kebab : null, fallbackFocus: projectsNav.keyboardHome(),
        ...said(project), follow: () => { const row = projectsNav.row(id); return row && said(row); },
        isPinPending: () => projectPin.saving(project.id),
        onPin: (pinned) => projectPin.save(project, pinned),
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

document.getElementById('nav-projects-add')?.addEventListener('click', async (event) => {
    event.stopPropagation();
    const project = await openNewProjectDialog({
        apiClient,
        onCreated: () => { knownProjectsJson = ''; refreshProjectsNav(); },
    });
    if (project?.id) {
        // Fan-out learns the new thread immediately; then open its room.
        if (Number(project.chat_id)) state.projectChatIds.add(Number(project.chat_id));
        await refreshProjectsNav();
        openProjectPanel(project);
    }
});

// Callers that must observe a read taken AFTER their own change (or after a
// socket open) force one, coalesced behind an in-flight read; the boot read
// and the periodic poll join whatever page-wide read is in flight.
async function refreshProjectsNav(force = true, showEvent) {
    const request = await stateSnapshots.gate(force, undefined, showEvent);
    if (request) await readStateSnapshot(stateSnapshots, request);
}

// A task bound to a project is ALREADY a project task. Main's chat instance owns
// what that means for its card (the card becomes the work's portal: chip, latest
// line, meta, its controls and the Project reference footer); it reads the same
// /api/state snapshot through hydrateStateSnapshot. The global stays for readers
// that only need the truthy gate.
function applyTaskBindings(bindings) {
    window.__ouroTaskBindings = bindings || {};
}

window.addEventListener('ouro:project-created', async (event) => {
    const project = event?.detail?.project;
    knownProjectsJson = '';
    await refreshProjectsNav();
    if (project?.id) openProjectPanel(project);  // the answer that made or adopted it, never an older feed row
});

// A Project reference (project_reference.js) asks to open its Project. It names the Project by id and name; fields a
// reference copied when it was drawn may be stale, so the open resolves the room itself (openProjectPanel).
window.addEventListener('ouro:open-project', (event) => {
    const project = event?.detail?.project;
    if (!project?.id) return;
    openProjectPanel({ id: String(project.id), name: project.name }, { openOnly: true, taskId: event.detail.task_id || '',
        quizId: event.detail.quiz_id || '', pointer: event.detail.pointer === true, answer: event.detail.answer || null });
});

onReadAheadChange(() => { updateUnreadBadge(); mergeProjectSeenRevisions(); });  // a message read in full elsewhere
readInitialPreferences()
    .then((prefs) => {
        setupResizablePanels(prefs || {});
        if (prefs) applySharedSeen(prefs);
    })
    .catch((error) => console.error('UI preferences setup failed:', error));

// The interface language is an install-wide setting, not a UI preference: the gateway
// answers the chosen tag and the memory the overlay paints from at /api/ui/i18n. Other
// clients learn about a change from the frames below; the settings save path broadcasts
// nothing, so these are the only cross-client signals.
markBootRead(apiClient.uiI18n(storedLanguage())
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

ws.on('open', ({ offerStateRead } = {}) => {
    activitySocketDisconnected = false;
    stateSnapshots.retire();
    markProjectActivityUnknown();
    if (offerStateRead) offerStateRead(stateSnapshots.readForOpen, stateSnapshots.readForRecovery); else refreshProjectsNav();
    queueMicrotask(projectsNav.refresh);  // let all open listeners join before Find/Show more numbers its list read
    pendingBootRead().then(refreshDictionary); // every open, behind the boot dictionary read
    loadVersion();
});
ws.on('close', () => {
    activitySocketDisconnected = true;
    // A first connection that fails ended nothing: over HTTP the page still learns its Projects and budget.
    if (ws.previouslyConnected()) stateSnapshots.retire();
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
    const openId = navState.activeProjectId, room = projectInstances.get(openId);
    if (openId) {
        // A complete-list refresh may not include the open room. Re-read its exact registry row so a deletion started
        // elsewhere cannot leave a panel with a title for a room that no longer exists. Read failures keep the panel, an
        // answer without its list too: neither proves a deletion. The answer is about this room, so it holds while the
        // very same room is the open one, whatever else was navigated meanwhile.
        void apiClient.projectById(openId).then((data) => {
            const row = projectAnswer(openId, data);
            if (navState.activeProjectId !== openId || projectInstances.get(openId) !== room) return;
            if (row?.lifecycle === 'deleting' || (Array.isArray(data?.projects) && !data.projects.length)) closeProjectPanel();
        }).catch(() => {});
    }
    refreshProjectsNav();
    projectsNav.refresh();
});
// The page's state read, only while the page is shown: every 3 s while a room is on screen (Main or a Project), every
// 20 s on any other page; none while hidden, and once when shown again (the visibilitychange listener above).
setInterval(function pollShownRoomState() { if (state.activePage === 'chat' && !document.hidden) refreshProjectsNav(false); }, 3000);
setInterval(() => { if (!document.hidden && state.activePage !== 'chat') refreshProjectsNav(false); }, 20000);
settingsControls = initSettings({ ...ctx, layers });
dashboardControls = initDashboard({ ...ctx, layers, places: restorePlaces });
logsControls = initLogs({ ...ctx, mount: document.getElementById('dashboard-panel-logs'), setControls: dashboardControls.setControls });
evolution = initEvolution({ ...ctx, mount: document.getElementById('dashboard-panel-evolution') });
const tabAnswer = (tab) => (answer) => dashboardControls.setTabAnswer(tab, answer);
initUpdates({ ...ctx, mount: document.getElementById('dashboard-panel-updates'), onTabAnswer: tabAnswer('updates') });
initActivity({ ...ctx, mount: document.getElementById('dashboard-panel-activity') });
initConsciousnessDashboard({ ...ctx, mount: document.getElementById('dashboard-panel-consciousness'), onTabAnswer: tabAnswer('consciousness') });
const costs = initCostsPage({ ...ctx, layers, mount: document.getElementById('dashboard-panel-costs'), setControls: dashboardControls.setControls, onTabAnswer: tabAnswer('costs') });
const disposeStorage = initStorage({ ...ctx, mount: document.getElementById('dashboard-panel-storage'), onTabAnswer: tabAnswer('storage') });
initSkills({ ...ctx, hold: settingsControls.hold });
initWidgets(ctx);
initCircles(ctx);
const updateStatus = initUpdateStatus({ ...ctx, onStatus: dashboardControls.noteUpdateStatus });
// The interface size's one controller: the desktop keys work on every page, the slider lives in Settings.
getInterfaceSize();

const fadedScrollers = Array.from(document.querySelectorAll('.scroll-fade-y'), (el) => (bindScrollFade(el), el));
// Inside Telegram the host's chrome follows the shell (host_telegram.js); a no-op elsewhere.
const telegramHost = createTelegramHost({ layers });
telegramHost.bind();
const telegramReopen = bindTelegramReopen({ ws });
window.addEventListener('pagehide', (event) => {
    if (event.persisted) return;
    evolution.dispose();
    updateStatus.dispose();
    costs.destroy();
    disposeStorage?.destroy();
    disposeFiles?.();
    fadedScrollers.forEach((el) => replaceScrollFade(el));  // what is live on each, not the binding made at start (Files swaps its preview's)
    telegramHost.dispose();
    telegramReopen.dispose();
    releaseMobileKeyboardForDrawer.dispose?.();
    disposeDrawerDrag();
    disposeProjectRowGesture();
    projectsNav.destroy();
});
loadVersion();
syncNavigationState();
openInitialPage(showPage, state.activePage); layers.batch(() => {});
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
bindDocumentSelectionDismissal(document, { onPress: () => { if (!placePressed) rooms.forgetShownSelections([mainChat]); } });
// Every strip (.ui-segment-group) on every page gets the one travelling fill, wherever its markup came from.
watchSegmentFills(document.body);

// The socket waits for no state read. Until a body names the Projects, the server's own stamp (`project_thread`) keeps
// their rows out of Main (chat_activity.js mainThreadAccepts); the boot read serves a page whose socket cannot open.
refreshProjectsNav(false);
ws.connect();
