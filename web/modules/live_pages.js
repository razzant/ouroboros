/** The pages two lists show (docs/DESIGN.md "Settings"): Consciousness, Evolution, Costs, Updates and Storage are pages
 * of the Dashboard that a row of Settings opens under Settings' own list. Each is ONE mounted body (its fields, its live
 * state, its listeners and timers), drawn once by its module into its Dashboard panel; the list that shows it holds it.
 * This module moves the body there and is the one answer to whether such a page is on screen, and under which list.
 *
 * Each list says what it shows, and its word is passed on to the page as it was said. The Dashboard names a page
 * (`ouro:dashboard-subtab-shown`: a row chosen, a door, a level opened, a box regained) and the page hears
 * `shown('opened')`; returned to with that page still open (the shell's `ouro:page-shown`, a visit no tab event
 * announces) the page hears `shown('returned')`; a page that lost its box while the Dashboard stays
 * (`ouro:dashboard-subtab-hidden`), or that its list names no longer, hears `hidden()`. Settings, whose levels change
 * without an event, says which of its levels stands on screen and whether it was opened or returned to
 * (`settingsShows`). A page told two showings in one transition (its list shown, then a door naming it) decides itself
 * what the second means, as it did when it heard the events (costs.js, updates.js). One column's Dashboard, returned
 * to, comes back as its list and still names its open page, which it holds undrawn: the page is told all the same, and
 * a read that waits for a box asks its own (costs.js `pageDrawn`, updates.js `readInView`); Settings' list alone names no
 * page. The Dashboard's announcements are heard from the first page whose module says where the app stands (`state`),
 * so after the Dashboard's own listeners, which have chosen list or page by then; Settings' home, mounted before the
 * Dashboard, watches without it.
 *
 * A page that changes hands is left first (`hidden`: its reads end, its frames are told to stop), then its body moves,
 * once whatever must end before a move has ended (`settle`: a frame still stopping would reload in its new place),
 * stands where it was scrolled to under that list, and is shown. The control a page keeps in its band (Costs' Refresh)
 * goes with the body to the band of the list that shows the page, and shows there only while the page does. A list that
 * closes with its window (place_window.js) folds away as it stood: the control keeps its band, whose height the page
 * stands under, until a place opens again.
 *
 * A door that opens a place also lands there: its named row is revealed, or the place starts at its top. A page whose
 * body is still on its way has nothing to land on yet, so what the door asked rides with the move (`landLivePages`) and
 * is done once, when the page has arrived and is shown; a list that names the page no longer ends the move and what
 * rode on it, so nothing comes late to a page the person has left.
 *
 * A page may have one level of its own over its first (Costs' Full breakdown, cost_levels.js). The page's own owner opens
 * and closes it (`partLivePage`); the lists only say that a door names the page, with a row of it or none (`doorLivePage`),
 * ask what the band says there (`livePart`), hear it turn (`turned`) and keep their own layers under its layer (`LIVE_LEVEL`).
 *
 * What a page says for its row is kept where it was (dashboard.js `setTabAnswer`) and handed over here
 * (`sayLivePage`), so the row of the list that shows the page says the same answer (`liveAnswer`). */

import { markPageControls } from './page_header.js';

export const LIVE_PAGES = Object.freeze(['consciousness', 'evolution', 'costs', 'updates', 'storage']);
export const isLivePage = (name) => LIVE_PAGES.includes(name);
/** The layer of a page's own level: one page is on screen at a time. */
export const LIVE_LEVEL = 'live-page-level';

const pages = new Map();  // name → { name, state, body, control, settle, hosts, tops, at, shown, coming, answer, watchers }
let heard = null;         // the window these pages stand in: another document holds nothing of this one
let bound = false;        // the Dashboard's announcements are heard there

const known = (name) => (heard === globalThis.window ? pages.get(name) : undefined);
// Each watcher hears on its own, as each listener of an event does: one that throws is reported, and the next still hears.
const tell = (held, kind, word) => [...held.watchers].forEach((watcher) => {
    try { watcher[kind]?.(word); } catch (error) { (globalThis.reportError || console.error)(error); }
});
/** Where the app's state already puts a page before any list has said so: no showing anyone is told. */
const stated = (name, state) => (state?.activePage === 'dashboard' && state.dashboardActiveSubtab === name ? 'dashboard' : '');
/** The list `section` shows the page, or its body is on its way there. */
const stands = (held, section) => held.shown === section || held.coming?.section === section;

function onTabShown(event) {
    const tab = String(event?.detail?.tab || '');
    for (const held of pages.values()) {
        if (held.name === tab && held.state?.activePage === 'dashboard') take(held, 'dashboard', 'opened');
        else if (stands(held, 'dashboard')) leave(held);
    }
}
function onTabHidden(event) {
    const held = pages.get(String(event?.detail?.tab || ''));
    if (held && stands(held, 'dashboard')) leave(held);
}
function onPlace() {
    for (const held of pages.values()) {
        const { state } = held;
        if (state?.activePage === 'dashboard' && state.dashboardActiveSubtab === held.name) take(held, 'dashboard', 'returned');
        else if (stands(held, 'dashboard') || (stands(held, 'settings') && state?.activePage !== 'settings')) leave(held);
        else if (!held.shown && state?.activePage !== 'chat') placeControl(held, false);  // it stayed as its window closed
    }
}
const HEARD = [['ouro:page-shown', onPlace], ['ouro:dashboard-subtab-shown', onTabShown], ['ouro:dashboard-subtab-hidden', onTabHidden]];

function page(name, state) {
    const win = globalThis.window;
    if (heard !== win) {
        if (bound) HEARD.forEach(([type, hear]) => heard.removeEventListener?.(type, hear));
        pages.clear();
        heard = win;
        bound = false;
    }
    if (!pages.has(name)) {
        pages.set(name, { name, state: null, body: null, control: null, settle: null, part: null, hosts: {}, tops: {}, at: '', shown: '', coming: null, answer: null, watchers: new Set() });
    }
    const held = pages.get(name);
    if (state && held.state !== state) Object.assign(held, { state, shown: stated(name, state) });
    if (state && !bound) {
        bound = true;
        HEARD.forEach(([type, hear]) => win.addEventListener(type, hear));
    }
    return held;
}

/** The page's control stands in the band over its body (the page column's lead of that section), shown while the page is. */
function placeControl(held, shown) {
    const { control } = held;
    if (!control || !held.body) return;
    const from = control.closest?.('.app-page-header');
    const lead = held.body.closest?.('.section-place')?.querySelector('.section-lead-page');
    if (lead && control.parentElement !== lead) lead.append(control);
    control.hidden = !shown || held.part?.bare() === true;
    const band = control.closest?.('.app-page-header');
    if (from !== band) markPageControls(from);
    markPageControls(band);
}

function leave(held) {
    held.coming = null;
    if (!held.shown) return;
    held.shown = '';
    if (held.state?.activePage !== 'chat') placeControl(held, false);
    tell(held, 'hidden');
}

function show(held, section, how, moved = false) {
    held.shown = section;
    // Under this list the page stands where it was left under it: a box that moved, or was put away, starts at its top,
    // and what follows a box's scroll (page_places.js, the edge's fade) hears its place now.
    const top = held.tops[section] || 0;
    if (held.body && (moved || held.body.scrollTop !== top)) {
        held.body.scrollTop = top;
        held.body.dispatchEvent(new Event('scroll'));
    }
    placeControl(held, true);
    tell(held, 'shown', how);
}

/** The list `section` names the page: it is shown there, once its body stands there. */
function take(held, section, how) {
    const { body } = held;
    const host = held.hosts[section];
    if (!body || !host || body.parentElement === host) {  // nothing to move: a page not mounted yet is only told
        held.coming = null;
        show(held, section, how);
        return;
    }
    if (held.coming?.section === section) {  // already on its way here: a door after a return is the stronger word
        if (how === 'opened') held.coming.how = how;
        return;
    }
    // A field that holds focus is left first, so its row commits, as when a level closes (section_levels.js).
    const at = globalThis.document?.activeElement;
    if (at && body.contains(at)) at.blur?.();
    leave(held);
    const coming = held.coming = { section, how, land: null };
    const arrive = () => {
        if (held.coming !== coming) return;  // another list, or none, names the page now
        held.coming = null;
        host.append(body);
        held.at = section;
        show(held, section, coming.how, true);
        // What a door asked of the page that has just arrived, after its place under this list was put back: the door
        // has the last word on where the page stands.
        coming.land?.(body);
    };
    const settling = held.settle?.();
    if (settling) settling.then(arrive); else arrive();
}

/**
 * A page's module gives its one `body`, already standing in its Dashboard panel (the Dashboard's place for it),
 * `control`, the one control its band holds, and `settle()`, which answers a promise while something of the page must
 * end before its body may move (null when nothing must). `state` is the app's. Answers the disposer.
 */
export function mountLivePage(name, { state, body, control = null, settle = null }) {
    const held = page(name, state);
    Object.assign(held, { body, control, settle, at: 'dashboard', shown: stated(name, state) });
    held.hosts.dashboard = body.parentElement;
    placeControl(held, Boolean(held.shown));
    // A body without a box says no place: an engine says a scroll with a later frame, for a body its list hid by then as 0,
    // and a body put back undrawn (one column's list) reads 0 too. The place it last said with a box stays.
    const onScroll = () => { if (body.getClientRects().length) held.tops[held.at] = body.scrollTop; };
    body.addEventListener('scroll', onScroll, { passive: true });
    return () => {
        body.removeEventListener('scroll', onScroll);
        if (held.body === body) Object.assign(held, { body: null, control: null, settle: null, shown: '', coming: null });
    };
}

/** The level a page has over its first: `door(row)` a door names the page (that row of it, or '' for the page itself),
 *  `title()` the band's words while the level is open ('' on the first), `bare()` the page's control has nothing to do on
 *  what shows now, `capture()` answers what puts the level back as it stood. */
export function partLivePage(name, part) {
    page(name).part = part;
}
export const livePart = (name) => known(name)?.part || null;
/** Said before the list lands there, so that the row it reveals is drawn. */
export const doorLivePage = (name, row = '') => livePart(name)?.door(row);

/** The page's own level turned: under either list it stands at `top` from now on, and the lists say the band again. */
export function turnedLivePage(name, top) {
    const held = known(name);
    if (!held) return;
    if (top !== undefined) {
        for (const section of Object.keys(held.hosts)) held.tops[section] = top;
        if (held.body && held.body.scrollTop !== top) held.body.scrollTop = top;
    }
    if (held.shown) placeControl(held, true);
    tell(held, 'turned');
}

/** Settings' place for a page: the element of the level that holds its body while Settings shows it. */
export function hostLivePage(name, host) {
    page(name).hosts.settings = host;
}

/** Settings says which of its levels stands on screen ('' when none does, or Settings is away), `opened` now or
 *  `returned` to. A level already shown is told again only when it was opened again. */
export function settingsShows(path, how = 'returned') {
    if (heard !== globalThis.window) return;
    for (const held of pages.values()) {
        if (path && held.name === path) {
            if (how === 'opened' || !stands(held, 'settings')) take(held, 'settings', how);
        } else if (stands(held, 'settings')) leave(held);
    }
}

/** The list that shows a page: 'dashboard', 'settings', or '' while neither does. A place or a page the app's state has
 *  already left answers '' before its announcement comes; a hidden window is the asker's own to weigh. */
export function livePageShown(name) {
    const { shown, state } = known(name) || {};
    return shown && state?.activePage === shown && (shown === 'dashboard' ? state.dashboardActiveSubtab : state.settingsPath) === name ? shown : '';
}

/** A door landed on `root` (a section, a panel, a level) while a page it shows there was still on its way: `land(body)`
 *  rides with each such page and runs once its body has arrived and the page is shown; a later door replaces it, and
 *  one that asks nothing (`land` null) withdraws what an earlier one asked: the earlier door's row never takes the
 *  keyboard from where the later one left it. Answers whether a page waits for `land` (false: the caller's landing is
 *  done, or nothing was asked). */
export function landLivePages(root, land) {
    let waits = false;
    if (heard !== globalThis.window) return waits;
    for (const { coming, hosts } of pages.values()) {
        if (!coming || !root?.contains?.(hosts[coming.section])) continue;
        coming.land = land;
        waits = Boolean(land);
    }
    return waits;
}

/** The Dashboard hands over what a page said for its row; the list that shows the page hears it (`said`). */
export function sayLivePage(name, answer) {
    if (!isLivePage(name)) return;
    const held = page(name);
    held.answer = answer;
    tell(held, 'said');
}

/** What the row of a page says under the list that shows it: the page's own answer while the page is on screen, whose
 *  move it is taken from the list's own fact where the page says none; `fallback`, the list's own answer, otherwise. A
 *  restart the page itself owes or asked for (`localRestart`) is no reading a list could have made: the row says it
 *  while the page is away too, as its Dashboard row does (dashboard.js paintAnswers). */
export function liveAnswer(name, fallback = null) {
    const held = known(name)?.answer;
    const answer = (livePageShown(name) || held?.localRestart) && held;
    return answer ? { owner: fallback?.owner, ...answer } : fallback;
}

/** A door from one of these pages to another opens it under the list the person is in (`openSettings` and
 *  `openDashboardTab` are the app's); every door to them from elsewhere opens the Dashboard. */
export const liveDoor = ({ state, openSettings, openDashboardTab }) => (name, options) =>
    (state?.activePage === 'settings' && isLivePage(name) ? openSettings : openDashboardTab)?.(name, options);

/** Hear a page come on screen (`shown(how)`: 'opened' or 'returned'), leave it (`hidden`) and say something new for its
 *  row (`said`) or turn its own level (`turned`), under either list. Answers the disposer. */
export function watchLivePage(name, state, watcher) {
    const held = page(name, state);
    held.watchers.add(watcher);
    return () => held.watchers.delete(watcher);
}
