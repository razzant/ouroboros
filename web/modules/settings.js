/** Settings: the shell (docs/DESIGN.md "Settings"). The home (settings_home.js) holds Ouroboros's card, search and six
 * groups of rows; a row opens a page, which its module draws into the body the shell gives it (settings_pages.js), or
 * leaves Settings by its door. Consciousness, Evolution, Costs, Updates and Storage are pages both lists show
 * (live_pages.js): a level here holds the one body while its row is open, and the Dashboard takes it back when it shows
 * the page. Skills, Browse and Sources of Extensions are drawn once by skills.js and stay mounted here (`hold`). Every
 * row saves itself (settings_controls.js): nothing here keeps a draft or a Save.
 *
 * What Settings shows is `state.settingsPath` ('' is the home), in memory only: no URL is written and a reload starts
 * at the home (in two panes beside the first-level page last opened on this device, kept in localStorage; Extensions is
 * never kept). An address that moved is followed first (settings_pages.js `settingsAddress`). One no page registers (a
 * skill written for the tabs Settings had) never shows an empty page: the home opens with the address's last part
 * searched, its hyphens and underscores read as spaces (`local-model` searches "local model"), and search says where the
 * thing lives now. Pages open in levels. One opened from the home, search or outside stands on the pages its address lies
 * over (`settingsParent`), drawn unseen; one opened from a page lies over that page. The shell names the top page layer's
 * Back: the parent level, Settings, or a jump's origin.
 *
 * The page box's width decides the layout (settings.css `@container sectionplace`). Narrow: one level alone, each one
 * `page: true` layer of the shell's stack (layers.js), so Escape, the browser's or Android's Back and Telegram's Back
 * close exactly one level, as Back does; a field that holds focus is left first, so its row commits. Wide: the home
 * beside the level; every level below the first is still a layer. A level under another keeps its place, the home
 * its scroll.
 *
 * `ouro:settings-page-shown` (`detail.path`) says which page is visible: when one opens or is returned to, when
 * Settings is shown, after a reconnect and when the window is seen again. A page reads and repaints on it for its own
 * path; the row helper never rewrites a field that holds focus or typed text. */

import { currentLayout, isShown as visible, sectionHoldsTwoPanes } from './layout.js';
import { doorLivePage, hostLivePage, isLivePage, landLivePages, livePart, settingsShows, watchLivePage } from './live_pages.js';
import { renderPageHeader } from './page_header.js';
import { placeMount } from './place_window.js';
import { revealPastFade, bindScrollFade } from './scroll_fade.js';
import { focusWaits } from './selection_lifecycle.js';
import { readSettings } from './settings_controls.js';
import { isDoorId, mountSettingsHome, settingsTitle } from './settings_home.js';
import { refreshStatus, retireMcpStatusRead } from './mcp_settings.js';
import { settingsAddress, settingsPageFor, settingsParent, settingsRoot } from './settings_pages.js';
import { createSectionLevels } from './section_levels.js';
import { resetSecretReveals } from './settings_secrets.js';
import { noticesBelow } from './toast.js';
// The page modules: each registers its family when it is imported (settings_pages.js).
import './settings_ui.js';
import './settings_accounts.js';
import './settings_computers.js';
import './subagents_settings.js';
import './settings_models.js';
import './settings_local_model.js';
import './settings_extension_forms.js';
import './extensions_sheet.js';
import './service_page.js';

// The first-level page last opened on this device (docs/DESIGN.md "Settings": a section lands on its first page the
// first time, later on the last one opened on the device). A stored page no longer registered falls back to Models.
const LAST_PAGE_KEY = 'ouroboros.settings.last-page';
const RETURN_RESET_ABOUT = 'ouroboros.settings.return-reset-about';
function readLastFirst() {
    try { return String(globalThis.localStorage?.getItem(LAST_PAGE_KEY) || ''); } catch { return ''; }
}

const quoted = (value) => String(value).replace(/["\\]/g, '\\$&');

export function initSettings(ctx = {}) {
    const { state, ws, layers = null, setBeforePageLeave, showPage, openDashboardTab, stateSnapshots } = ctx;
    state.settingsPath = '';
    const page = document.createElement('div');
    page.id = 'page-settings';
    page.className = 'page app-page-glass section-place';
    // The header over the columns (docs/DESIGN.md "Page header"): no `Settings` word in the band (the sidebar's row
    // names the place). Over the list (and over the home alone) stands its search field; over a page, its name in the
    // header's one title style, after the one Back where Back leads to a level not on screen (settings.css lays the
    // lead on the shell's own columns). A phone's home has one band, `☰ Settings`; its search starts the list.
    const leadHtml = `<div class="settings-lead section-lead" data-settings-lead>
            <span class="settings-lead-col settings-lead-rail section-lead-col section-lead-rail" data-settings-search-slot></span>
            <span class="settings-lead-col settings-lead-page section-lead-col section-lead-page"><span class="app-page-return" data-page-return></span><h2 class="app-page-lead-title" data-settings-lead-name></h2></span>
        </div>`;
    page.dataset.sectionView = 'home';
    page.innerHTML = `${renderPageHeader({ page: 'settings', leadHtml })}
        <div class="settings-shell section-shell" data-settings-view="home" data-section-view="home">
            <div class="settings-home section-rail scroll-fade-y" data-settings-home></div>
            <div class="settings-levels section-pane"></div>
        </div>`;
    placeMount().appendChild(page);
    const shell = page.querySelector('.settings-shell');
    const header = page.querySelector('.app-page-header');
    const homeEl = page.querySelector('[data-settings-home]');
    const levelsEl = page.querySelector('.settings-levels');
    const leadName = page.querySelector('[data-settings-lead-name]');
    const places = new WeakMap();  // a column's scroller → where it was scrolled while visible
    let opening = false;
    let landedBy = null;  // the return of the jump landing now: the levels it shows stay under it
    let besideBefore = false;
    let pendingChoice = false;  // a choice in one column waits for the list to stand beside its page
    const shown = () => state.activePage === 'settings';
    const beside = () => levels.length > 0 && visible(homeEl);
    const pageCtx = { openSettings: (path, options) => go(path, options), openDashboardTab, showPage, layers, ws, state, readSettings,
        onScreen: (path) => sectionLevels.onScreen(path), ownsRoute: (path) => sectionLevels.ownsRoute(path),
        pageHandle: (path) => sectionLevels.handleFor(path), releaseAside: (path) => sectionLevels.releasePage(path),
        // A later read (a Retry among them) may name a page after its first drawing has settled.
        refreshTitle(path) {
            if (!sectionLevels.onScreen(path)) return;
            top().el.setAttribute('aria-label', settingsTitle(path));
            paintLead();
        },
        stateSnapshots, uncovered: ctx.uncovered };
    // A page both lists show is a level Settings holds and never draws: its one body stands in it while Settings shows it.
    const liveLevels = new Map();
    function liveLevel(path) {
        if (!isLivePage(path)) return null;
        if (!liveLevels.has(path)) {
            const el = document.createElement('section');
            el.className = 'settings-live-page';
            el.id = `settings-live-${path}`;
            el.dataset.settingsPage = path;
            el.tabIndex = -1;
            el.setAttribute('aria-label', settingsTitle(path));
            hostLivePage(path, el);
            // The page's body is its scroller, where the keyboard stands in the page (`paint`). While Settings shows the
            // page, the body takes the focus as a group that says the level's name, in whatever language the level says
            // it, and the level stays the page's one landmark; shown here no longer, the body is the plain box its
            // Dashboard panel holds, as its module drew it.
            const nameBody = (on) => {
                const body = el.firstElementChild;
                if (!body) return;
                if (on) { body.tabIndex = -1; body.setAttribute('role', 'group'); body.setAttribute('aria-labelledby', el.id); }
                else ['tabindex', 'role', 'aria-labelledby'].forEach((each) => body.removeAttribute(each));
            };
            liveLevels.set(path, { el, off: watchLivePage(path, null, { shown: () => nameBody(true), hidden: () => nameBody(false), turned: paintLead }) });
        }
        return liveLevels.get(path);
    }
    // The pages one module draws once and keeps mounted (skills.js), each a level with a scroller of its own, and their
    // actions, which stand at the band's end over them alone. `shows(path)` hears which of them is on screen, '' when none
    // is: covered by a level, left, or put away with Settings. Answers the pages and what opens a page from one of them.
    let held = null;
    function hold({ pagesHtml, actionsHtml, shows, dispose }) {
        const drawn = document.createElement('div');
        drawn.innerHTML = pagesHtml;
        const actions = Object.assign(document.createElement('span'), { className: 'app-page-toolbar app-page-actions settings-lead-actions', innerHTML: actionsHtml, hidden: true });
        page.querySelector('.settings-lead-page').append(actions);
        held = { pages: new Map(), actions, shows, dispose, on: '' };
        const pages = [...drawn.children];
        pages.forEach((el) => held.pages.set(el.dataset.settingsPage, { el, scroller: el.querySelector('.scroll-fade-y') }));
        levelsEl.append(...pages);
        return { go, pages };
    }
    const sectionLevels = createSectionLevels({ pane: levelsEl, layers, shown, ctx: pageCtx,
        title: settingsTitle, own: (path) => liveLevel(path) || held?.pages.get(path), onTitled: (level) => { if (level === top()) paintLead(); else syncLayers(); } });
    // Which level stands on screen, said whenever it may have changed (the levels change without an event of their own),
    // and whether it was opened now or is returned to: Settings shown again, a level over it closed.
    const tellPages = (how) => {
        const path = shown() ? state.settingsPath : '', on = held?.pages.has(path) ? path : '';
        settingsShows(path, how);
        if (held && held.on !== on) held.shows(held.on = on);
    };
    const { levels, top, arrive, revealRow } = sectionLevels;
    const boxOf = (level) => level.own?.scroller || level.el;
    // Landing (owner 13.11, "1. C"): from 40rem the list and an open page always stand together, never an empty pane;
    // a second press of the chosen row keeps its page when that page is on top, and returns to it from a deeper level
    // (the chosen row is the open page's own: a door from one page of the list to another chooses the other).
    let ownChosen = false;   // the owner pressed the list's Ouroboros row: his page stays until another row is pressed
    let lastFirst = readLastFirst();  // the first-level page last opened on this device
    const pressed = (path, options = {}) => {
        ownChosen = !path;
        const at = path && !options.row && beside() ? levels.findIndex((level) => level.path === path) : -1;
        if (at >= 0) {
            doorLivePage(path);
            if (levels.length > at + 1) closeLevels(at + 1);
            else {
                landLivePages(levels[at].el, null);  // this door names no row
                sectionLevels.cancelReveal();
            }
            return true;
        }
        return go(path, { ...options, fresh: true });
    };
    const home = mountSettingsHome(homeEl, { open: pressed, ctx: pageCtx });
    // The same search field, with its listeners and query, follows the list between its home and header.
    const searchField = homeEl.querySelector('.settings-search');
    const searchSlot = page.querySelector('[data-settings-search-slot]');
    // From a 40rem box Settings always shows two panes; when the list's Ouroboros row is chosen its pane holds
    // Ouroboros's card. Below 40rem the list is one column.
    const card = homeEl.querySelector('[data-settings-card]');
    const cardHome = card?.parentElement || null;
    const overviewRow = homeEl.querySelector('[data-settings-overview]');
    // The overview pane is drawn the first time two panes show it.
    let overviewEl = null;
    let disposeOverviewFade = () => {};
    function overviewPane() {
        if (overviewEl) return overviewEl;
        overviewEl = document.createElement('section');
        overviewEl.className = 'settings-page scroll-fade-y';
        overviewEl.dataset.settingsPage = '';
        overviewEl.dataset.settingsOverview = '';
        overviewEl.setAttribute('aria-label', 'Ouroboros');
        overviewEl.hidden = true;
        overviewEl.innerHTML = '<div class="settings-column"><div class="settings-page-body"></div></div>';
        levelsEl.append(overviewEl);
        disposeOverviewFade = bindScrollFade(overviewEl);
        return overviewEl;
    }
    const panes = () => sectionHoldsTwoPanes(page);
    function placeSearch() {
        const inHome = currentLayout() === 'stack';
        page.dataset.searchPlace = inHome ? 'list' : 'band';
        const parent = inHome ? cardHome : searchSlot;
        if (!searchField || !parent) return;
        header.toggleAttribute('data-search-in-home', inHome);
        if (searchField.parentElement === parent && (!inHome || parent.firstChild === searchField)) return;
        const active = searchField.contains(document.activeElement) ? document.activeElement : null;
        if (inHome) parent.insertBefore(searchField, parent.firstChild);
        else parent.append(searchField);
        if (active?.isConnected && document.activeElement !== active) active.focus?.({ preventScroll: true });
    }
    // With two panes and no page open, the page last seen on this device comes back (Models on a first visit, or
    // when that page is no longer there).
    let landing = false;
    const ensurePage = async () => {
        if (!panes() || levels.length || ownChosen || opening || !shown() || landing) return;
        landing = true;
        const saved = lastFirst;
        let target = 'models';
        try {
            const registered = !isDoorId(saved) && settingsRoot(saved) !== 'extensions' && (isLivePage(saved) ? {} : settingsPageFor(saved));
            if (registered && (!registered.exists || await registered.exists(saved))) target = saved;
        } catch { /* An unread registry cannot establish that the stored page still exists. */ }
        landing = false;
        if (!panes() || levels.length || ownChosen || opening || !shown() || saved !== lastFirst) return;
        // Open a resolved page directly: unknown-path search paints the home and queues ensurePage again.
        // Landing never overwrites the device's choice, including while its registry cannot be read. Settings entered
        // from the sidebar or drawer takes the focus into the page it lands on (Back returns it to the row); a row of
        // its own that holds the focus (one a return gave back) keeps it.
        open(target, { under: 0, remember: false, quiet: page.contains(document.activeElement) });
    };
    let panesBefore = null;
    // CSS can show the list beside a page before the resize frame restores it. Keep a new scroll,
    // but ignore WebKit's zero and a saved position clamped to the list's temporary end.
    function rememberHome() {
        const at = homeEl.scrollTop;
        if (levels.length && !besideBefore) {
            if (at <= 0 || !visible(homeEl)) return;
            const saved = places.get(homeEl) ?? 0;
            if (at < saved && at >= homeEl.scrollHeight - homeEl.clientHeight - 1) return;
            if (at !== saved) pendingChoice = false;  // even the first scroll takes precedence over the pending choice
        } else if (!at && !visible(homeEl)) return;
        places.set(homeEl, at);
    }

    function placeOverview(level) {
        const on = panes();
        panesBefore = on;
        const showing = on && !level;
        if (on) overviewPane();
        if (card) {
            const body = overviewEl?.querySelector('.settings-page-body');
            if (on && card.parentElement !== body) body.append(card);
            else if (!on && cardHome && card.parentElement !== cardHome) cardHome.prepend(card);
        }
        if (overviewRow) {
            overviewRow.hidden = !on;
            const row = overviewRow.querySelector('[data-settings-overview-row]');
            if (showing) row.setAttribute('aria-current', 'page'); else row.removeAttribute('aria-current');
        }
        if (overviewEl) {
            if (showing && overviewEl.hidden) arrive(overviewEl);
            overviewEl.hidden = !showing;
        }
        return showing;
    }

    // A door uses the shell's ordinary jump: no return callback belongs to a link.
    async function leave(door, { row = '', ...options } = {}) {
        const [kind, name] = door.split(':');
        if (kind === 'dashboard') return openDashboardTab?.(name, { row, ...options });
        return showPage?.(kind === 'main' ? 'chat' : name, options);
    }

    // `view` is what a door asks its page to show first (Permissions' Reviewers: the Agents list on its reviewers); `instead`
    // says that the page open now goes for it: the same entry under its saved address.
    // A row of Settings that names a page both lists show by its Dashboard door (`dashboard:costs`) opens it here.
    function go(path = '', { row = '', fresh = false, opener = null, view = '', instead = false } = {}) {
        const asked = settingsAddress(path, row);
        const target = asked.startsWith('dashboard:') && isLivePage(asked.slice(10)) ? asked.slice(10) : asked;
        if (isDoorId(target)) return leave(target, { row });
        if (target && !settingsPageFor(target) && !isLivePage(target)) {
            ownChosen = true; // an explicit unknown address keeps its search, rather than re-entering landing
            closeLevels(0);
            home.search((target.split('/').filter(Boolean).pop() || '').replace(/[-_]+/g, ' ').trim());
            return true;
        }
        // A page open under this one is returned to; a page its module keeps lies over it again (Skills → Browse → Skills), so
        // Back still leads to the control pressed.
        const at = fresh ? -1 : top()?.path === target ? levels.length - 1
            : held?.pages.has(target) ? -1 : levels.findIndex((level) => level.path === target);
        if (!target) closeLevels(0);
        else if (at >= 0) { doorLivePage(target, row); closeLevels(at + 1, { row }); }
        else open(target, { row, under: fresh ? 0 : levels.length - (instead ? 1 : 0), opener, view });
        return true;
    }

    // A page that stays mounted loses its place as it is hidden: it is asked first, its last scroll may not have been said
    // yet (onScroll). Settings shown from outside has not put its boxes back.
    function keepPlace() {
        const box = top()?.own?.scroller;
        if (!opening && visible(box)) places.set(box, box.scrollTop);
    }

    // `opener` is the control that opened the level, where focus returns: WebKit does not focus a pressed button.
    // A jump-owned or unsaved level comes back as left; a closed clean page is drawn anew. A fresh address (`under` 0) stands
    // on the pages it lies over: they are drawn unseen, and only the page asked for is shown, said and focused.
    function open(path, { row, under, opener, view = '', remember = true, quiet = false }) {
        keepPlace();
        const way = [path];
        for (let over = under ? '' : settingsParent(path); over && settingsPageFor(over); over = settingsParent(over)) way.unshift(over);
        if (remember && !under && ![lastFirst, 'extensions'].includes(way[0])) {
            lastFirst = way[0];
            try { globalThis.localStorage?.setItem(LAST_PAGE_KEY, lastFirst); } catch { /* storage blocked: kept for this load */ }
        }
        doorLivePage(path, row);
        way.forEach((each) => {
            const last = each === path;
            sectionLevels.open(each, { row: last ? row : '', under: under++, opener, view: last ? view : '', jump: landedBy });
        });
        // Automatic landing on widening must not reveal a different row over the reader's choice.
        pendingChoice = remember || !places.has(homeEl);
        paint({ row, opened: top(), quiet });
    }

    function closeLevels(keep, { row = '', quiet = false } = {}) {
        keepPlace();
        const left = sectionLevels.closeLevels(keep);
        paint({ row, returned: left, quiet });
    }

    // The header's lead follows the open level: its name, and Back only where it leads to a level not on screen (one
    // column: its open page; two panes: a deeper level). The shell paints Back from the layer stack.
    function paintLead() {
        const level = top();
        const overview = !level && Boolean(overviewEl && !overviewEl.hidden);
        const inner = level ? livePart(level.path)?.title() : '';  // a level the page itself has open (live_pages.js)
        page.dataset.sectionView = level || overview ? 'page' : 'home';
        // Ouroboros's own pane is named by its card: the band over it holds no title.
        if (leadName) {
            const literal = level?.literalTitle;
            leadName.toggleAttribute('data-i18n-authored', literal !== undefined);
            leadName.textContent = literal ?? (inner || (level ? settingsTitle(level.path) : ''));
        }
        page.dataset.settingsDepth = String(levels.length + (inner ? 1 : 0));
        if (held) held.actions.hidden = !held.pages.has(level?.path);
    }

    function backFrom(level) {
        if (level !== top()) return;
        closeLevels(levels.length - 1);
    }

    function paint({ row = '', opened = null, returned = null, quiet = false } = {}) {
        const level = top();
        state.settingsPath = level?.path || '';
        // A column this paint hides is asked its place first: its last scroll may not have been said yet (onScroll).
        const before = [homeEl, overviewEl, ...levels.map(boxOf)].filter(visible).map((box) => [box, box.scrollTop]);
        const overview = placeOverview(level);
        placeSearch();
        shell.dataset.settingsView = shell.dataset.sectionView = level || overview ? 'page' : 'home';
        if (!level) queueMicrotask(ensurePage);
        paintLead();
        sectionLevels.showTop();
        before.forEach(([box, at]) => { if (!visible(box)) places.set(box, at); });
        const column = level ? boxOf(level) : overview ? overviewEl : homeEl;
        column.scrollTop = places.get(column) || 0;
        besideBefore = beside();
        if (besideBefore || !level) homeEl.scrollTop = places.get(homeEl) || 0;
        home.mark(levels.map((each) => each.path).reverse());  // the open page's own row, else the nearest under it
        // Reveal once, after the card and Search have moved. Back to the list alone ends the choice.
        if ((pendingChoice && besideBefore) || (overview && !quiet)) revealInRail();
        if (besideBefore || !level) pendingChoice = false;
        syncLayers();
        // A page both lists show is put back where Settings left it before a row of it is revealed: the reveal has the
        // last word on the page's place, as under the Dashboard (dashboard.js showTab), and waits for a page still on its
        // way to this level (live_pages.js).
        tellPages(opened ? 'opened' : 'returned');
        if (!quiet) {
            if (level && !row) { landLivePages(level.el, null); sectionLevels.cancelReveal(); }
            if (row && level) {
                const free = focusWaits();
                if (!landLivePages(level.el, () => revealRow(level, row, free))) revealRow(level, row, free);
            } else if (opened) {  // beside the home too: a keyboard reaches the page at once, and Back returns to the row
                opened.el.focus({ preventScroll: true });
                // A page both lists show scrolls in its body, not in its level: the keyboard goes on into the body (named
                // and focusable while Settings shows it, `liveLevel`), so Page Down reads the page down. A body still on
                // its way takes the focus when it has arrived, and only from the level: a focus the person made
                // meanwhile stays.
                const body = () => {
                    if (document.activeElement === opened.el) opened.el.firstElementChild?.focus({ preventScroll: true });
                };
                if (isLivePage(opened.path) && !landLivePages(opened.el, body)) body();
            } else if (returned) {
                const opener = typeof returned.opener === 'function' ? returned.opener() : returned.opener;
                const to = visible(opener) ? opener
                    : level ? level.el
                        : homeEl.querySelector(`[data-settings-open="${quoted(settingsRoot(returned.path))}"]`);
                to?.focus?.({ preventScroll: true });
            }
            announce();
        }
    }

    function revealInRail() {
        const chosen = homeEl.querySelector('[aria-current="page"]');
        if (!chosen) return;
        revealPastFade(homeEl, chosen);
        places.set(homeEl, homeEl.scrollTop);
    }

    function syncLayers() { sectionLevels.layer(beside(), backFrom); }

    // The home reads its answers when it comes on screen (Settings shown, the window seen again, a reconnect, one column
    // back on the list, a width that brings it beside the page), not at a press beside it; off screen its reads are
    // dropped. A page reads on the signal for its own path.
    let listOn = false;
    function look(again = false) {
        const on = shown() && !document.hidden && visible(homeEl);
        if (on && (again || !listOn)) void home.refresh();
        else if (!on && listOn) home.hide();
        listOn = on;
    }
    // `passive`: the same visit seen again, not a new one (section_levels.js).
    function announce({ again = false, passive = false } = {}) {
        if (!shown()) return;
        sectionLevels.announce(passive);
        look(again);
    }

    // From outside Settings (app.js `openSettings`): Settings is shown first, and refused when the page left vetoes.
    // A path already open keeps its level and its place (a Dashboard tab's Back returns there); any other starts anew.
    async function openFromOutside(path = '', { row = '', ...options } = {}) {
        const target = settingsAddress(path, row);
        if (isDoorId(target)) return leave(target, { row, ...options });
        opening = true;
        try {
            return await showPage('settings', { ...options, row, key: `settings:${target}`, enter: () => {
                // An old button of a room asks for a server as it is now: a status read begun after the press, which the page joins.
                if (target.startsWith('tools/')) void refreshStatus();
                const jump = layers?.returnPage?.();
                landedBy = jump?.destination === `settings:${target}` ? jump.id : null;
                const at = sectionLevels.indexOf(target);
                if (landedBy) levels.slice(0, at + 1).forEach((level) => { level.jump = landedBy; });
                try {
                    if (at >= 0) doorLivePage(target, row);
                    if (!target || at >= 0) closeLevels(target ? at + 1 : 0, { row });
                    else go(target, { row, fresh: true, view: options.view });
                } finally { landedBy = null; }
            } });
        } finally { opening = false; }
    }

    // A column that is not shown says no place: an engine says a box's scroll with a later frame, for a box hidden by then as 0.
    const onScroll = (event) => {
        const box = event.target;
        if (box === homeEl) return rememberHome();
        if ((box === overviewEl || levels.some((level) => boxOf(level) === box)) && visible(box)) places.set(box, box.scrollTop);
    };
    const onPageShown = (event) => {
        // Settings opened from outside syncs its layers once its landing is known (openFromOutside's `enter`).
        if (event.detail?.page === 'settings' && (opening || event.detail.reveal)) return;
        // Widened while away: finish the choice now, before the reader can scroll the restored list.
        if (shown() && pendingChoice && beside()) {
            paint({ quiet: true });
            announce();
            return;
        }
        syncLayers();
        if (event.detail?.page !== 'settings') { sectionLevels.cancelReveal(); look(); }
        else {
            if (places.has(homeEl) && visible(homeEl)) homeEl.scrollTop = places.get(homeEl);
            besideBefore = beside();  // The width may have changed while away. This list is already restored.
            announce();
            ensurePage();
        }
        tellPages('returned');
    };
    const onVisible = () => (document.hidden ? look() : announce({ passive: true }));
    const offReconnect = ws?.on?.('open', (event) => {
        retireMcpStatusRead(event);
        // The first display after a reconnect cannot join a settings read made on the old connection.
        const models = state.settingsPath === 'models' || state.settingsPath.startsWith('models/role/');
        if (event?.previouslyConnected && shown() && (models || listOn)) void readSettings({ acceptedOnly: true }).catch(() => {});
        announce({ again: Boolean(event?.previouslyConnected), passive: true });
    });
    // A width that puts the home beside the page, or takes it away: the layers follow, the home comes back where it
    // was left, and reads when it comes on screen.
    const resized = () => {
        if (!shown()) return;  // Hiding Settings gives it zero width. Keep its layout until it is shown.
        if (panes() !== panesBefore || beside() !== besideBefore) paint({ quiet: true });
        else placeSearch();
        look();
    };
    // A new shell width or root font can move the two panes' 40rem. Repaint at the next frame: moving Search
    // between the header and list changes these observed boxes again, which a resize callback must not do.
    let frame = 0;
    const resize = typeof ResizeObserver === 'function' ? new ResizeObserver(() => {
        frame ||= requestAnimationFrame(() => { frame = 0; resized(); });
    }) : null;
    [shell, levelsEl, homeEl.querySelector('[data-settings-list]')].forEach((box) => box && resize?.observe(box));
    const disposeFade = bindScrollFade(homeEl);
    // On a phone the search heads the list right under the bar: the page's notices stand below it.
    const releaseNotices = searchField ? noticesBelow(searchField, { flow: true }) : null;
    shell.addEventListener('scroll', onScroll, { capture: true, passive: true });
    window.addEventListener('ouro:page-shown', onPageShown);
    document.addEventListener('visibilitychange', onVisible);
    // Leaving Settings puts every revealed secret away again.
    setBeforePageLeave?.(({ from }) => {
        if (from === 'settings') {
            // The rail's last scroll event can arrive after the shell has hidden it.
            rememberHome();
            resetSecretReveals(page);
        }
        return true;
    });
    window.addEventListener('pagehide', (event) => {
        resetSecretReveals(page);
        if (event.persisted) return;
        // A confirmed profile change may reopen About in this same tab. No page data or receipt crosses the reload.
        if (ws?.foreignProfile?.() && shown() && state.settingsPath === 'computer/about') {
            try { globalThis.sessionStorage?.setItem(RETURN_RESET_ABOUT, '1'); } catch { /* settings stay reachable manually */ }
        }
        resize?.disconnect();
        if (frame) cancelAnimationFrame(frame);
        disposeFade();
        releaseNotices?.();
        disposeOverviewFade?.();
        offReconnect?.();
        sectionLevels.destroy();
        liveLevels.forEach((level) => level.off());
        held?.dispose();
        window.removeEventListener('ouro:page-shown', onPageShown);
        document.removeEventListener('visibilitychange', onVisible);
        home.dispose();
    });

    // Loopback-only debug hook, like app.js's __ouroWs: Settings has no URL, so browser tests open a path through it.
    window.__ouroSettings = { open: openFromOutside };
    return { page, open: openFromOutside, hold, stateApplied: (data) => home.stateApplied(data),
        returnResetAbout() {
            try {
                const session = globalThis.sessionStorage;
                if (session?.getItem(RETURN_RESET_ABOUT) !== '1') return;
                session.removeItem(RETURN_RESET_ABOUT);
            } catch { return; }
            return openFromOutside('computer/about').then((opened) => {
                const about = top();
                if (opened && about?.path === 'computer/about') {
                    about.el.querySelector('[data-settings-fold]')?.setAttribute('open', '');
                }
                return opened;  // About reads the serving profile's Reset receipt itself.
            });
        },
        capture(opener) {
            const snapshot = sectionLevels.capture(), own = ownChosen, inner = livePart(top()?.path)?.capture();
            const origin = homeEl.contains(opener) ? [] : levels;
            return { label: origin.length ? settingsTitle(origin.at(-1).path) : 'Settings',
                title: ['Settings', ...origin.map((level) => settingsTitle(level.path))].join(' › '),
                retains: snapshot.retains, release: snapshot.release,
                restore() {
                    snapshot.restore();
                    inner?.();
                    ownChosen = own;
                    paint({ quiet: true });
                    announce();
                } };
        } };
}
