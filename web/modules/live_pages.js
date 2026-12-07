/** The pages two lists show (docs/DESIGN.md "Settings"): Consciousness, Evolution, Costs, Updates and Storage are pages
 * of the Dashboard that a row of Settings opens under Settings' own list. Each is ONE mounted body (its fields, its live
 * state, its listeners and timers), drawn once by its module into its Dashboard panel; the list that shows it holds it.
 * This module moves the body there and is the one answer to whether such a page is on screen, and under which list.
 *
 * Each list says what it shows. The Dashboard already announces the page it shows (`ouro:dashboard-subtab-shown`) and
 * the one that lost its box while the Dashboard stays (`ouro:dashboard-subtab-hidden`); returned to (the shell's
 * `ouro:page-shown`) it shows the page its state names (`dashboardActiveSubtab`). Settings, whose levels change without
 * an event, says which of its levels stands on screen (`settingsShows`): that begins or ends its own showing and asks
 * nothing of the Dashboard. Either way a page is on screen only while the app's page is that list's (`activePage`) and
 * its body has a box: a list that stands alone holds its page undrawn, and a page that is not drawn reads nothing. The
 * listeners are bound when the first page is mounted or watched, after its sections' own, so the Dashboard has chosen
 * list or page by the time its page is asked.
 *
 * A page that changes hands is left first (`hidden`: its reads end, its frames are told to stop), then its body moves,
 * once whatever must end before a move has ended (`settle`: a frame still stopping would reload in its new place),
 * stands where it was scrolled to under that list, and is shown (`shown`). A showing told twice in one transition (a
 * section's page, then the page its return restores) is one showing; the Dashboard showing its open page again later
 * is told again. The control a page keeps in its band (Costs' Refresh) stands in the band of the section that shows the
 * page, and in none while no list does.
 *
 * A door that opens a place also lands there: its named row is revealed, or the place starts at its top. A page whose
 * body is still on its way (`settle`) has nothing to land on yet, so what the door asked waits here for the arrival
 * (`landLivePages`) and is done once the page is shown under that list; if the lists show something else first it is
 * dropped, and never comes late to a page the person has left. */

import { markPageControls } from './page_header.js';

export const LIVE_PAGES = Object.freeze(['consciousness', 'evolution', 'costs', 'updates', 'storage']);
export const isLivePage = (name) => LIVE_PAGES.includes(name);

const pages = new Map();  // name → { name, state, body, control, settle, hosts, tops, at, shown, fresh, landing, watchers }
let heard = null;         // the window whose announcements are heard: another document holds nothing of this one
let tab = null;           // the page the Dashboard said it shows; null since a place was shown: the one its state names
let dark = '';            // the page the Dashboard said lost its box
let inSettings = '';      // the level Settings says stands on screen

const onPlace = () => { tab = null; dark = ''; sync(); };
const onTabShown = (event) => { tab = String(event?.detail?.tab || ''); dark = ''; sync(tab); };
const onTabHidden = (event) => { dark = String(event?.detail?.tab || ''); sync(); };

function page(name, state) {
    const win = globalThis.window;
    if (heard !== win) {
        heard?.removeEventListener?.('ouro:page-shown', onPlace);
        heard?.removeEventListener?.('ouro:dashboard-subtab-hidden', onTabHidden);
        heard?.removeEventListener?.('ouro:dashboard-subtab-shown', onTabShown);
        pages.clear();
        tab = null;
        dark = inSettings = '';
        heard = win;
        win.addEventListener('ouro:page-shown', onPlace);
        win.addEventListener('ouro:dashboard-subtab-hidden', onTabHidden);
        win.addEventListener('ouro:dashboard-subtab-shown', onTabShown);
    }
    if (!pages.has(name)) {
        pages.set(name, { name, state, body: null, control: null, settle: null, hosts: {}, tops: {}, at: '', shown: '', fresh: false, landing: null, watchers: new Set() });
    }
    const held = pages.get(name);
    if (state) held.state = state;
    return held;
}

/** The list that says it shows the page ('' for neither). */
function namedBy({ name, state }) {
    if (state?.activePage === 'dashboard') return (tab ?? state.dashboardActiveSubtab) === name && dark !== name ? 'dashboard' : '';
    return state?.activePage === 'settings' && inSettings === name ? 'settings' : '';
}

const tell = (held, kind) => [...held.watchers].forEach((watcher) => watcher[kind]?.());

/** The page's control stands in the band over its body (the page column's lead of that section), shown while the page is. */
function placeControl(held, shown) {
    const { control } = held;
    if (!control) return;
    const from = control.closest?.('.app-page-header');
    const lead = held.body.closest?.('.section-place')?.querySelector('.section-lead-page');
    if (lead && control.parentElement !== lead) lead.append(control);
    control.hidden = !shown;
    const band = control.closest?.('.app-page-header');
    if (from !== band) markPageControls(from);
    markPageControls(band);
}

function leave(held) {
    if (!held.shown) return;
    held.shown = '';
    placeControl(held, false);
    tell(held, 'hidden');
}

function show(held, section) {
    held.shown = section;
    // Under this list the page stands where it was left under it: a box that moved, or was put away, starts at its top,
    // and what follows a box's scroll (page_places.js, the edge's fade) hears its place now.
    if (held.body) {
        held.body.scrollTop = held.tops[section] || 0;
        held.body.dispatchEvent(new Event('scroll'));
    }
    placeControl(held, true);
    held.fresh = true;
    queueMicrotask(() => { held.fresh = false; });
    tell(held, 'shown');
    // What a door asked of the page that has just arrived (`landLivePages`), once: after its place under this list was
    // put back, so the door has the last word on where the page stands.
    const { landing } = held;
    held.landing = null;
    landing?.land(held.body);
}

function sync(again = '', bySettings = false) {
    for (const held of pages.values()) {
        const section = namedBy(held);
        if (held.landing?.section !== section) held.landing = null;  // the lists show something else: nothing lands late
        // What Settings says begins or ends its own showing. Where the Dashboard stands is asked at its announcements
        // alone: Settings hears a place change before the Dashboard has chosen list or page.
        if (bySettings && section !== 'settings') {
            if (held.shown === 'settings') leave(held);
            continue;
        }
        const host = held.body && held.hosts[section];
        if (host && held.body.parentElement !== host) {
            // A field that holds focus is left first, so its row commits, as when a level closes (section_levels.js).
            const at = globalThis.document?.activeElement;
            if (at && held.body.contains(at)) at.blur?.();
            leave(held);
            const settling = held.settle?.();
            if (settling) {
                settling.then(() => { if (pages.get(held.name) === held) sync(); });
                continue;
            }
            host.append(held.body);
            held.at = section;
        }
        const now = section && (!held.body || held.body.getClientRects().length > 0) ? section : '';
        if (now !== held.shown) {
            leave(held);
            if (now) show(held, now);
        } else if (now && again === held.name && !held.fresh) tell(held, 'shown');
    }
}

/**
 * A page's module gives its one `body`, already standing in its Dashboard panel (the Dashboard's place for it),
 * `control`, the one control its band holds, and `settle()`, which answers a promise while something of the page must
 * end before its body may move (null when nothing must). `state` is the app's. Answers the disposer.
 */
export function mountLivePage(name, { state, body, control = null, settle = null }) {
    const held = page(name, state);
    Object.assign(held, { body, control, settle, at: 'dashboard' });
    held.hosts.dashboard = body.parentElement;
    control?.setAttribute('data-dashboard-controls', name);
    placeControl(held, false);
    const onScroll = () => { held.tops[held.at] = body.scrollTop; };
    body.addEventListener('scroll', onScroll, { passive: true });
    sync();
    held.fresh = false;  // where its state already puts it: no showing anyone was told
    return () => {
        body.removeEventListener('scroll', onScroll);
        if (pages.get(name) === held) pages.delete(name);
    };
}

/** Settings' place for a page: the element of the level that holds its body while Settings shows it. */
export function hostLivePage(name, host) {
    page(name).hosts.settings = host;
}

/** Settings says which of its levels stands on screen ('' when none does, or Settings is away). */
export function settingsShows(path) {
    inSettings = String(path || '');
    sync('', true);
}

/** The list a page is on screen under: 'dashboard', 'settings', or '' while neither shows it or the window is hidden.
 *  A place the app has already left answers '' before its announcement comes. */
export function livePageShown(name) {
    const held = pages.get(name);
    return held?.shown && !globalThis.document?.hidden && namedBy(held) === held.shown ? held.shown : '';
}

/** A door landed on `root` (a section, a panel, a level) while a page it shows there was still on its way: `land(body)`
 *  is kept for each such page and runs once its body has arrived and the page is shown; a later door replaces it, and
 *  the lists showing anything else first drops it. A later door to the same place that asks nothing (`land` null) drops
 *  what an earlier one asked: the earlier door's row never takes the keyboard from where the later one left it.
 *  Answers whether a page waits for `land` (false: the caller's landing is done, or nothing was asked). */
export function landLivePages(root, land) {
    let waits = false;
    for (const held of pages.values()) {
        const section = namedBy(held);
        const host = held.body && held.hosts[section];
        if (!host || host === held.body.parentElement || !root?.contains?.(host)) continue;
        held.landing = land ? { section, land } : null;
        waits = Boolean(land);
    }
    return waits;
}

/** A door from one of these pages to another opens it under the list the person is in (`openSettings` and
 *  `openDashboardTab` are the app's); every door to them from elsewhere opens the Dashboard. */
export const liveDoor = ({ state, openSettings, openDashboardTab }) => (name, options) =>
    (state?.activePage === 'settings' && isLivePage(name) ? openSettings : openDashboardTab)?.(name, options);

/** Hear a page come on screen (`shown`) and leave it (`hidden`), under either list. Answers the disposer. */
export function watchLivePage(name, state, watcher) {
    const fresh = !pages.has(name) || heard !== globalThis.window;
    const held = page(name, state);
    if (fresh) {  // where its state already puts it, before this watcher could be told
        sync();
        held.fresh = false;
    }
    held.watchers.add(watcher);
    return () => held.watchers.delete(watcher);
}
