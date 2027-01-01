import { tr } from './i18n.js';
import { bindTabStrip, markPageControls, renderPageHeader } from './page_header.js';
import { sectionHoldsTwoPanes } from './layout.js';
import { LIVE_LEVEL, LIVE_PAGES, doorLivePage, landLivePages, livePageShown, livePart, sayLivePage, watchLivePage } from './live_pages.js';
import { fluentIcon } from './page_icons.js';
import { placeMount } from './place_window.js';
import { bindScrollFade } from './scroll_fade.js';
import { focusWaits, writeTextInPlace } from './selection_lifecycle.js';
import { bindSettingRows, paintWithRow, readSettings, settingsRow } from './settings_controls.js';
import { homeAnswers, homeFactsSeen } from './settings_home.js';
import { rowsOf } from './settings_rows.js';
import { paintStatusMark, statusMarkHtml } from './status_mark.js';
import { escapeHtmlAttr as escape, setRowMeta } from './ui_primitives.js';
import { installOutranks, newerStamp, sameDashboardInstall, sameHead } from './update_status.js';
import { updateReadingForDashboard, updateVerdict } from './updates.js';

// By importance and expected use (docs/DESIGN.md §5): what runs now first and by default (owner 27.11.2026), then
// the log, what Ouroboros does on its own (consciousness and its places) and what it costs, then
// updates, the owner-measured Storage and Evolution (off by default). A page whose row knows no answer says under its
// name what it holds (`purpose`), so Activity and Logs read apart.
const DASHBOARD_TABS = [
    { value: 'activity', label: 'Activity', purpose: 'Running, queued and scheduled work' },
    { value: 'logs', label: 'Logs', purpose: 'Recorded events and errors' },
    { value: 'consciousness', label: 'Consciousness' },
    { value: 'costs', label: 'Costs' },
    { value: 'updates', label: 'Updates' },
    { value: 'storage', label: 'Storage' },
    { value: 'evolution', label: 'Evolution' },
];
const FIRST_TAB = DASHBOARD_TABS[0].value;
// Static guard markers: rowHtml emits data-dashboard-tab="activity",
// data-dashboard-tab="logs", data-dashboard-tab="consciousness", data-dashboard-tab="costs",
// data-dashboard-tab="updates", data-dashboard-tab="storage", and
// data-dashboard-tab="evolution" from DASHBOARD_TABS at runtime.
const LEVEL_LAYER = 'dashboard-level';
// Each page's glyph (Fluent Filled, as the Settings rows that lead to the same pages wear).
const ROW_GLYPHS = {
    logs: 'document-text',
    activity: 'timeline',
    consciousness: 'brain-circuit',
    costs: 'wallet',
    updates: 'arrow-circle-up',
    storage: 'hard-drive',
    evolution: 'branch-fork',
};
const IN_ICON = fluentIcon('chevron-right', 14, 'regular');

/** One page of the Dashboard as a row of the app's section list (ui.css "The section list"), a tab of its vertical
 *  tablist: its glyph, its name, its answer line (filled where Settings already knows one) and its end. */
function rowHtml({ value, label }, active) {
    return `<button type="button" class="section-row dashboard-tab${active ? ' active' : ''}" role="tab" id="dashboard-tab-${value}"`
        + ` aria-controls="dashboard-panel-${value}" aria-selected="${active}" tabindex="${active ? 0 : -1}" data-dashboard-tab="${value}">`
        + `<span class="section-row-glyph" aria-hidden="true">${fluentIcon(ROW_GLYPHS[value], 18)}</span>`
        + `<span class="section-row-words"><span class="section-row-title">${escape(label)}</span>`
        + `<span class="section-row-answer" data-dashboard-answer></span></span>`
        + `<span class="section-row-end" aria-hidden="true">${statusMarkHtml('dashboard-row-mark')}${IN_ICON}</span></button>`;
}

/**
 * A tab's settings: its rows of settings_rows.js (page `<tab>`), each saving itself, drawn once into `host`,
 * which lies outside every region the tab repaints. `cards` are the objects they stand in, `{ title, lead, label, rows,
 * fold, solo }`: `rows` names a card's rows by id (one card without it takes the rest), `fold` names the fold of its
 * rare rows, and a `solo` card is one row drawn as the card itself (its name the title, its meta the lead, its control
 * the body). Without `cards` the rows go straight into `host`, a part of a card the tab already has. The rows are read
 * when the tab comes on screen under either list (live_pages.js), painted after a save on any page and read again after
 * one of their own. `custom(row, named)` draws a custom control (settingsRow), `openDoor(row)` takes a door's press,
 * `onSaved(rowId)` hears this tab's own saves, and `words(settings)` says what a row adds from the last read:
 * `{ [rowId]: { caption, value } }`, the caption in its meta line and a door's value before its chevron. Answers
 * `{ paint, dispose }`: `paint` says the words again from the last settings read (a tab whose words also draw on its own
 * read calls it after that read).
 */
export function mountTabSettings(host, tab, { state, cards = null, custom = null, openDoor = null, words = null, onPaint = null, onSaved = null } = {}) {
    const page = tab;
    const ctx = { custom, openDoor };
    const named = new Set((cards || []).flatMap((card) => card.rows || []));
    const draw = (card, inFold) => rowsOf(page, { fold: inFold }).filter((row) => (card.rows ? card.rows.includes(row.id) : !named.has(row.id)))
        .map((row) => settingsRow(row, ctx)).join('');
    const body = (card) => {
        const folded = draw(card, true);
        return `${card.title ? `<h3 class="dashboard-card-title">${escape(card.title)}</h3>` : ''}`
            + `${card.lead ? `<p class="dashboard-settings-lead">${escape(card.lead)}</p>` : ''}${draw(card, false)}`
            + (folded ? `<details class="ui-disclosure dashboard-settings-fold" data-settings-fold><summary>${escape(card.fold)}</summary>${folded}</details>` : '');
    };
    host.innerHTML = cards ? cards.map((card) => `<section class="ui-card dashboard-settings"${card.solo ? ' data-solo' : ''}`
        + ` aria-label="${escape(card.label || card.title)}">${body(card)}</section>`).join('') : body({});
    const shown = () => !document.hidden && Boolean(livePageShown(tab));
    let reads = 0;
    // A row's own words from the last read: made once, then only their text changes; a value that is a name (`authored`),
    // never a word of the page, stays as written.
    const say = (node, kind, text, authored = false) => {
        let span = node.querySelector(`[data-row-${kind}]`);
        if (!span && text) {
            span = host.ownerDocument.createElement('span');
            span.className = `settings-row-${kind}`;
            span.setAttribute(`data-row-${kind}`, '');
            const box = node.querySelector(kind === 'caption' ? '.ui-row-meta' : '.ui-row-actions');
            box.insertBefore(span, kind === 'caption' ? null : box.firstChild);  // a caption ends the meta line
        }
        if (kind === 'caption') setRowMeta(span, text || '');  // the meta line's words: the row says when it has none
        else if (span && span.textContent !== (text || '')) span.textContent = text || '';
        span?.toggleAttribute('data-i18n-authored', authored);
    };
    // A card whose every row is left out (a managed deployment's channel) takes no room, whichever read painted its rows.
    const fit = () => (cards ? Array.from(host.children) : [host]).forEach((card) => {
        card.hidden = !Array.from(card.querySelectorAll('[data-setting-row]')).some((node) => !node.hidden);
    });
    const rows = bindSettingRows(host, { ...ctx, onPaint: (settings, row, node) => {
        if (row.control?.kind === 'custom') onPaint?.(settings);
        const said = settings && words?.(settings)?.[row.id];
        say(node, 'caption', said?.caption);
        say(node, 'value', said?.value, said?.authored === true);
    } });
    // The card is fitted right after each row that can be left out is painted, whatever that row's own control holds (a
    // custom control's painter waits while its write is out or unsettled, but the row is left out all the same).
    const offFit = rowsOf(page).filter((row) => row.hiddenWhen).map((row) => paintWithRow(row.id, fit));
    const paint = () => { rows.paint(); fit(); };
    const read = async () => {
        const mine = ++reads;
        try { await readSettings(); } catch { /* each row keeps what it showed */ }
        if (mine === reads) paint();
    };
    const onUpdated = (event) => {
        const { source, page: home, row } = event.detail || {};
        if (source === 'settings-row' && home === page) { onSaved?.(row); paint(); void read(); }
        else if (source === 'settings-row') paint();
        else if (shown()) void read();
    };
    const offShown = watchLivePage(tab, state, { shown: () => (document.hidden ? rows.leave() : void read()), hidden: () => rows.leave() });
    window.addEventListener('ouro:settings-updated', onUpdated);
    paint();
    if (shown()) void read();
    return {
        paint,
        dispose() {
            rows.dispose();
            offFit.forEach((off) => off());
            offShown();
            window.removeEventListener('ouro:settings-updated', onUpdated);
        },
    };
}

/** Bring a row of the panel into view and its control under the focus, while that is `free` to go there: a row behind a
 *  fold opens it first. */
export function focusSettingRow(panel, id, free = focusWaits()) {
    const node = Array.from(panel.querySelectorAll('[data-setting-row]')).find((row) => row.dataset.settingRow === id);
    if (!node) return false;
    const fold = node.closest('details');
    if (fold) fold.open = true;
    node.scrollIntoView?.({ block: 'center' });
    const control = node.matches('[data-setting-door]') ? node : node.querySelector('[data-setting-control], [data-setting-value]') || node.querySelector('button');
    if (free()) control?.focus?.({ preventScroll: true });
    return true;
}

/**
 * The Dashboard: a place with seven pages, drawn as Settings is (ui.css "The section list"). Its pages are the rows of
 * one list, a vertical tablist whose rows keep the `[data-dashboard-tab]` hooks; the open page is that row's panel.
 * The place's box decides the layout: from 40rem the list stands beside the open page (never an empty page: the one
 * last shown, Activity the first time), named by its chosen row; narrower, the Dashboard opens as
 * its list, and a pressed row opens its page as a level (`☰` gives way to Back, then the page's name, in one row),
 * one `page: true` layer, so Escape, the system's Back and Telegram's Back return to the list. A page opened from a
 * jump gets the shell's return (the round Back) instead. Each row says its
 * page's answer from its own loaded view or what the app and Settings home already know; if none, its purpose.
 */
export function initDashboard({ state, ws, layers = null, openSettings = null, stateSnapshots = null, places = null }) {
    const active = DASHBOARD_TABS.some((tab) => tab.value === state.dashboardActiveSubtab) ? state.dashboardActiveSubtab : FIRST_TAB;
    const page = document.createElement('div');
    page.id = 'page-dashboard';
    page.className = 'page app-page-glass section-place';
    page.dataset.sectionView = 'auto';
    // The page column owns the return and controls; its heading stays accessible when the list names it.
    const leadHtml = `<div class="section-lead dashboard-lead">
            <span class="section-lead-col section-lead-rail"></span>
            <span class="section-lead-col section-lead-page"><span class="app-page-return" data-page-return></span><h2 class="app-page-lead-title" data-dashboard-lead-name></h2></span>
        </div>`;
    page.innerHTML = `
        ${renderPageHeader({ page: 'dashboard', named: false, leadHtml })}
        <div class="dashboard-shell section-shell" data-section-view="auto">
            <nav class="dashboard-rail section-rail scroll-fade-y" aria-label="Dashboard">
                <div class="section-list"><section class="section-group">
                    <div class="ui-card section-rows dashboard-tabs" role="tablist" aria-orientation="vertical" aria-label="Dashboard views">
                        ${DASHBOARD_TABS.map((tab) => rowHtml(tab, tab.value === active)).join('')}
                    </div>
                </section></div>
            </nav>
            <div class="dashboard-panels section-pane">
                ${DASHBOARD_TABS.map((tab) => `<section class="dashboard-panel"
                    data-dashboard-panel="${tab.value}" id="dashboard-panel-${tab.value}"
                    role="tabpanel" aria-labelledby="dashboard-tab-${tab.value}" hidden></section>`).join('')}
            </div>
        </div>
    `;
    placeMount().appendChild(page);

    const shell = page.querySelector('.dashboard-shell');
    const rail = page.querySelector('.dashboard-rail');
    const list = page.querySelector('.dashboard-tabs');
    const panelsEl = page.querySelector('.dashboard-panels');
    const panels = Array.from(page.querySelectorAll('.dashboard-panel'));
    const rows = Array.from(list.querySelectorAll('[data-dashboard-tab]'));
    const leadName = page.querySelector('[data-dashboard-lead-name]');
    const header = page.querySelector('.app-page-header');
    const tabStrip = bindTabStrip(list, { dataAttr: 'data-dashboard-tab', onChange: (name) => { doorLivePage(name); showTab(name, { asLevel: panes() }); } });
    const disposeFade = bindScrollFade(rail);
    // Two panes from a 40rem box where the engine draws them (ui.css @container sectionplace), as Settings.
    const panes = () => sectionHoldsTwoPanes(page);
    let level = false;   // a page is open, chosen or read beside the list; one column then shows it in the list's place
    let layered = false;
    let paneShown = false;   // the open page has a box: one column's list hides it
    const tabAnswers = new Map();
    let updateFromHeader;
    // The closed row has separate clocks for the channel's check and the installation's own attempt. Only the
    // header can change the known channel. The open page still shows its own pending or failed read.
    let headerUpdate = null;
    let updateReading = null;
    let updateInstall = null;
    const sameAnswer = (a, b) => (a?.key ?? a?.text) === (b?.key ?? b?.text) && a?.owner === b?.owner
        && a?.ticket === b?.ticket && a?.checkedAt === b?.checkedAt && sameHead(a?.head, b?.head) && a?.channel === b?.channel && a?.state === b?.state
        && a?.checkoutUnverified === b?.checkoutUnverified && a?.localRestart === b?.localRestart
        && sameDashboardInstall(a?.install, b?.install);
    const olderCheckoutReading = (held, answer) => (held?.checkoutUnverified || answer.checkoutUnverified)
        && held?.ticket > answer.ticket;
    // A reading that names no channel, or only says a read is under way or did not arrive, is not the channel's.
    const passing = (reading) => !reading.channel || ['loading', 'checking', 'status_unavailable'].includes(reading.state);
    // Whether the channel's reading the row holds outranks an arriving one, which then changes nothing: an older check
    // of the same installed revision (sameHead) never speaks; a reading of another revision speaks unless asked before the
    // held one (`ticket`); a reading of the channel keeps the row against one that is passing, against an unstamped one
    // when it is a check, and, both unstamped, as a failed first check against a read that made none ("not checked", or
    // "unknown" when its git status failed). Another channel's reading is that channel's.
    function readingOutranks(held, answer) {
        if (!held || (held.channel && answer.channel && held.channel !== answer.channel)) return false;
        if (answer.checkoutUnverified) return false; // a refusal has no stamped check to order
        if (!sameHead(held.head, answer.head)) return answer.ticket > 0 && held.ticket > answer.ticket;
        if (newerStamp(held.checkedAt, answer.checkedAt)) return true;
        if (passing(held)) return false;
        return passing(answer) || Boolean(held.checkedAt && !answer.checkedAt)
            || (!held.checkedAt && !answer.checkedAt && held.state === 'check_failed' && ['unchecked', 'unknown'].includes(answer.state));
    }
    function takeUpdate(answer, byHeader = false) {
        if (olderCheckoutReading(updateReading, answer)) return;
        if (answer.install && !installOutranks(updateInstall?.install, answer.install)) updateInstall = answer;
        const left = !byHeader && answer.channel && headerUpdate?.channel && answer.channel !== headerUpdate.channel;
        // An unlabelled header snapshot is an accepted selection change, not a panel read of the last channel.
        if (byHeader && updateReading?.channel && updateReading.channel !== answer.channel) updateReading = null;
        if (left || answer.localRestart || readingOutranks(updateReading, answer)) return;
        if (answer.install?.show && !(answer.checkoutUnverified || updateReading?.checkoutUnverified)) return;
        updateReading = answer;
    }

    function syncLayer() {
        if (!layers) return;
        const wanted = level && state.activePage === 'dashboard' && !panes() && !layers.returnPage?.();
        if (wanted === layered) return;
        layered = wanted;
        if (wanted) layers.push({ id: LEVEL_LAYER, el: panelsEl, page: true, modal: false, focus: false, opener: null, back: { label: 'Dashboard' }, before: LIVE_LEVEL, onClose: () => closeLevel() });
        else layers.remove(LEVEL_LAYER);
    }

    function paint() {
        // A page read beside its list is the page open: it stays when a narrower box leaves room for one of the two.
        if (state.activePage === 'dashboard' && panes()) level = true;
        // The container query shows the automatic page beside its list. Keeping that intent independent of width
        // leaves the rail rendered even before a layout event or ResizeObserver can report a narrower box.
        const view = level ? 'page' : 'auto';
        page.dataset.sectionView = view;
        shell.dataset.sectionView = view;
        const controls = header.querySelectorAll('[data-dashboard-controls]');
        const part = livePart(state.dashboardActiveSubtab);
        controls.forEach((node) => { node.hidden = node.dataset.dashboardControls !== state.dashboardActiveSubtab || part?.bare() === true; });
        // The one fact the band's layout reads; whether the band is empty in two panes is the sheets' (style.css).
        markPageControls(header);
        const tab = DASHBOARD_TABS.find((each) => each.value === state.dashboardActiveSubtab);
        const inner = part?.title() || '';  // a page's own level names itself: the chosen row names only the page
        if (leadName) leadName.textContent = inner || tab?.label || '';
        page.toggleAttribute('data-level-named', Boolean(inner));
        const wasShown = paneShown;
        paneShown = state.activePage === 'dashboard' && panelsEl.getClientRects().length > 0;  // measured for its own opening alone
        if (wasShown !== paneShown) paintAnswers();
        syncLayer();
        // The open page lost its box while the Dashboard stays (one column's Back): no tab or page event says it.
        // Leaving the Dashboard is `ouro:page-shown`'s.
        if (wasShown && !paneShown && state.activePage === 'dashboard') {
            window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-hidden', { detail: { tab: state.dashboardActiveSubtab } }));
        }
    }

    // While the meter is visible, Costs uses its amount instead of the independent header poll. The attention
    // mark comes from state. Storage keeps its observation; Updates uses its open panel, otherwise its newer reading.
    // A reading may say its words again in the current dictionary; its identity and precedence do not depend on it.
    function paintAnswers() {
        const seen = homeFactsSeen();
        const facts = { ...seen, state: stateSnapshots?.latest?.() || seen.state, update: updateFromHeader ?? seen.update };
        let answers = {};
        try { answers = homeAnswers(facts); } catch { /* a row keeps what it showed */ }
        rows.forEach((row) => {
            const tab = row.dataset.dashboardTab;
            const fallback = tab === 'updates' && !updateReading && facts.update
                ? updateReadingForDashboard(facts.update) : answers[tab];
            const own = tabAnswers.get(tab);
            // Open: on screen in this pane, or under Settings' list, whose row then says this same answer (live_pages.js).
            const open = (paneShown && state.dashboardActiveSubtab === tab) || livePageShown(tab) === 'settings';
            const answer = tab === 'costs' ? (own && open ? { ...own, owner: fallback?.owner } : fallback)
                : tab === 'updates' ? (updateReading?.checkoutUnverified && !(own?.ticket >= updateReading.ticket) && updateReading)
                    || ((open || own?.localRestart) && own)
                    || (updateReading?.checkoutUnverified && updateReading)
                    || (updateInstall?.install.show && updateInstall) || updateReading || fallback : own || fallback;
            const words = row.querySelector('[data-dashboard-answer]');
            const said = answer?.say ? answer.say(words) : answer?.text;
            const purpose = said ? '' : DASHBOARD_TABS.find((each) => each.value === tab)?.purpose;
            if (purpose) words.dataset.i18nFmt = `dashboard.purpose.${tab}`; else delete words.dataset.i18nFmt;
            if (answer?.say || answer?.composed) words.setAttribute('data-i18n-skip', '');
            else words.removeAttribute('data-i18n-skip');
            writeTextInPlace(words, said || (purpose ? tr(`dashboard.purpose.${tab}`, purpose) : ''));
            paintStatusMark(row.querySelector('.dashboard-row-mark'), answer?.owner ? { shape: 'dot', hue: 'owner' } : {});
        });
    }

    function openLevel() {
        const wasHome = !panes() && !level;
        level = true;
        places?.take();  // the list's scrolls, still waiting for their frame, before one column hides it (page_places.js)
        paint();
        if (!panes()) panelsEl.focus?.({ preventScroll: true });
        // Selecting the same row does not change the tab, but does reveal its hidden page. Its reader restores
        // only after that reveal: WebKit loses a hidden scroller's position, even when its tab stayed selected.
        if (wasHome) window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: state.dashboardActiveSubtab } }));
    }

    function closeLevel() {
        if (!level) return;
        level = false;
        places?.take();  // the page's scrolls, still waiting for their frame, before one column hides it (page_places.js)
        paint();
        // Back returns to the chosen row even when the reader scrolled away before narrowing.
        tabStrip.select(state.dashboardActiveSubtab, { focus: true });
    }

    // Pressing even the already selected row chooses its page, so it stays open if the list later gives way.
    list.addEventListener('click', (event) => {
        const row = event.target.closest?.('[data-dashboard-tab]');
        if (!row || !rows.includes(row)) return;
        doorLivePage(row.dataset.dashboardTab);
        openLevel();
    });

    const onPageShown = (event) => {
        paint();
        if (event.detail?.page === 'dashboard') paintAnswers();
    };
    const onShownTab = () => paintAnswers();
    window.addEventListener('ouro:page-shown', onPageShown);
    window.addEventListener('ouro:dashboard-subtab-shown', onShownTab);
    window.addEventListener('ouro:settings-page-shown', onShownTab);
    // Repaint only the short words from the accepted facts; this is not a fresh observation from either reader.
    const onLanguage = () => { tabAnswers.forEach((answer) => answer?.repaint?.()); paintAnswers(); };
    window.addEventListener('ouro:language-changed', onLanguage);
    const offTurned = LIVE_PAGES.map((name) => watchLivePage(name, null, { turned: () => paint() }));
    // A reconnect reads the settings again for the page on screen, under either list (live_pages.js); Costs reads its own
    // limits then, as its page is drawn (costs.js).
    const offReconnect = ws?.on?.('open', (event) => {
        const shown = event?.previouslyConnected && !document.hidden && LIVE_PAGES.find((name) => name !== 'costs' && livePageShown(name));
        if (shown && rowsOf(shown).some((row) => row.keys.length)) void readSettings().catch(() => {});
    });
    // The answers follow the state the app already reads (every 20 s, faster while a room shows): no read of their own.
    const answerTimer = setInterval(() => { if (state.activePage === 'dashboard' && !document.hidden) paintAnswers(); }, 5000);
    answerTimer?.unref?.();  // a test runner's clock is never kept alive by it
    // The place's box repaints at once. A change of the root font moves the two panes' 40rem while the box keeps its
    // width: the pane gains or loses the list beside it and the list's rows resize, and those repaint at the next frame
    // (the repaint resizes them again, a loop the observer would refuse).
    // A box that brings the open page into view (one column widened to two, the list beside it again) shows that page
    // as a choice does: its tab is announced, so a page that draws only while it has a box (Logs) draws now.
    let frame = 0;
    const repaint = () => {
        const hidden = !paneShown;
        paint();
        if (hidden && paneShown && state.activePage === 'dashboard') {
            window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: state.dashboardActiveSubtab } }));
        }
    };
    const resize = typeof ResizeObserver === 'function' ? new ResizeObserver((entries) => {
        if (entries.some((entry) => entry.target === page)) repaint();
        else frame ||= requestAnimationFrame(() => { frame = 0; repaint(); });
    }) : null;
    [page, panelsEl, list].forEach((box) => resize?.observe(box));

    /** Show a tab's page. `row` reveals its control. `asLevel`: in one column
     *  the page is shown as a level, made visible before its row is revealed (a hidden pane scrolls and focuses
     *  nothing). */
    function showTab(tabName, { row = '', asLevel = false } = {}) {
        const name = tabName || FIRST_TAB;
        if (!tabStrip.select(name)) return false;
        const panel = panels.find((candidate) => candidate.dataset.dashboardPanel === name);
        // One change of the layer stack: a level that Back to Settings replaces at once is never pushed and removed
        // first (Telegram's Back would show, hide and show again).
        const steps = () => {
            places?.take();  // the scrolls of the tab going, still waiting for their frame (page_places.js)
            panels.forEach((each) => {
                const on = each.dataset.dashboardPanel === name;
                each.classList.toggle('active', on);
                each.hidden = !on;
            });
            state.dashboardActiveSubtab = name;
            if (asLevel) level = true;  // an outside door keeps its page open when two panes narrow to one
            paint();
            window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: name } }));
        };
        if (layers?.batch) layers.batch(steps); else steps();
        // A row of a page still on its way to this panel (live_pages.js) is revealed when the page has arrived; a door
        // that names no row withdraws the row an earlier door asked of that page.
        const free = focusWaits();
        if (!row || !focusSettingRow(panel, row, free)) landLivePages(panel, row ? () => focusSettingRow(panel, row, free) : null);
        return true;
    }

    /** From outside the list (a deep link, a Settings row): the page is shown, as a level in one column. */
    function activateTab(tabName, options = {}) {
        doorLivePage(tabName || FIRST_TAB, options.row);
        showTab(tabName, { ...options, asLevel: true });
    }

    showTab(active);
    paintAnswers();
    return {
        page,
        activateTab,
        setTabAnswer(tab, answer) {
            if (sameAnswer(tabAnswers.get(tab), answer)) return;
            tabAnswers.set(tab, answer);
            sayLivePage(tab, answer);  // the row of Settings' list says it while Settings shows the page
            if (tab === 'updates') takeUpdate(answer);
            if (state.activePage === 'dashboard') paintAnswers();
        },
        // `ticket` orders the header's read among the page's (installOutranks); `checkFailed`: its check of this channel
        // failed, answered or not, so the row no longer says "not checked" (updateVerdict).
        noteUpdateStatus(status, { ticket = 0, checkFailed = false } = {}) {
            let answer;
            try { if (status) answer = updateReadingForDashboard(status, updateVerdict(status, '', '', checkFailed), '', ticket); } catch { return; }
            if (!answer || olderCheckoutReading(headerUpdate, answer) || olderCheckoutReading(updateReading, answer)
                || sameAnswer(headerUpdate, answer)) return;
            updateFromHeader = status;
            headerUpdate = answer;
            takeUpdate(answer, true);
            if (state.activePage === 'dashboard') paintAnswers();
        },
        setControls(tab, node) {
            node.dataset.dashboardControls = tab;
            header.querySelector('.section-lead-page').appendChild(node);
            paint();
        },
        capture() {
            const tab = state.dashboardActiveSubtab, opened = level, inner = livePart(tab)?.capture();
            const label = DASHBOARD_TABS.find((item) => item.value === tab)?.label;
            // Named as Settings names its levels: the section, then the page (a return reads "Back to Dashboard › Costs").
            return { label: label || 'Dashboard', title: label ? `Dashboard › ${label}` : 'Dashboard',
                restore() { level = opened; inner?.(); showTab(tab); paint(); } };
        },
        destroy() {
            offReconnect?.();
            offTurned.forEach((off) => off());
            tabStrip.destroy();
            disposeFade();
            resize?.disconnect();
            if (frame) cancelAnimationFrame(frame);
            clearInterval(answerTimer);
            if (layered) layers?.remove(LEVEL_LAYER);
            window.removeEventListener('ouro:page-shown', onPageShown);
            window.removeEventListener('ouro:dashboard-subtab-shown', onShownTab);
            window.removeEventListener('ouro:settings-page-shown', onShownTab);
            window.removeEventListener('ouro:language-changed', onLanguage);
            tabAnswers.clear();
        },
    };
}

/** A plain answer (a row's, a page's summary) is one line rewritten in place, its selection keeping its words. */
export { writeTextInPlace as setDashboardAnswerText };
