// Entering another Ouroboros of the owner's in this window (owner 13.12.2026, №9; DESIGN "Navigation"): its face
// beside Main opens that installation's own interface here, its Main and Projects, under its own sign-in; its Home face
// brings the owner back to where they were typing. The link must be confirmed here, with the address the owner typed
// in Circles, kept in this browser profile for this data profile, that link and that installation. A new introduction
// or a different peer starts empty. Nothing is inferred from SSH, the link's permissions or its letters; the visit
// carries a link id, never the local roster, words or key.
// Without an address, or where this host cannot show another site (the Android app, Telegram), a face opens the letters.
//
// Hosts: the desktop app shows the other interface in its own view through its bridge (`open_peer_ui`); a browser goes
// there in this tab and comes back with one press of Home or Back. A desktop view never falls back to browser
// navigation, even while its bridge is late or missing (an older app). The user agent may only take the door away.
import { documentScope, provenScope } from './chat_preview.js';
import { isTelegramHost } from './host_telegram.js';
import { shellBridgeApi } from './ui_helpers.js';
import { isPeerPlace } from './peer_links_api.js';
import { historyLayerDepth, replaceHistoryEntry } from './layers.js';

export const DESKTOP_PARAM = '_ouro_desktop';
export const VISIT_PARAM = '_ouro_visit';
export const GUEST_PARAM = '_ouro_guest';
export const HOME_PARAM = '_ouro_home';
export const STORE = 'ouroboros.peer-ui.v1';
const DESKTOP_KEY = 'ouroboros.desktop-shell';
const VISIT_KEY = 'ouroboros.peer-visit';
// What the sign-in form leaves for the entry it replaced (server_auth.py `_END_OF_SESSION_SCRIPT`): its link,
// destination and the Back distance from that entry, never the other installation's address.
const SIGN_IN_KEY = 'ouroboros.peer-sign-in';
// The same three facts a page of a visit leaves as it goes, for a reload of its own entry only.
const DEPARTURE_KEY = 'ouroboros.peer-departure';
const departing = new WeakSet();
/** An address or its data-profile binding changed; another tab hears address writes via `storage`. */
export const ORIGINS_CHANGED = 'ouro:peer-origins-changed';
const SEP = '\u001f';
const servingScopes = new WeakMap();

const local = (win) => { try { return win.localStorage || null; } catch { return null; } };
const session = (win) => { try { return win.sessionStorage || null; } catch { return null; } };
const params = (win) => { try { return new URL(win.location.href).searchParams; } catch { return new URLSearchParams(); } };
const readJson = (storage, key) => { try { return JSON.parse(storage?.getItem(key) || 'null'); } catch { return null; } };
const forget = (win, key) => { try { session(win)?.removeItem(key); } catch {} };

/** A loopback address written as a literal: 127.0.0.0/8 or [::1]. A name such as `localhost` is not one. */
function literalLoopback(host) {
    if (host === '[::1]') return true;
    const parts = host.split('.');
    return parts.length === 4 && parts[0] === '127' && parts.every((part) => /^\d{1,3}$/.test(part) && Number(part) <= 255);
}

// Keep the same spelling rules as launcher_peer.ui_origin: the browser parser only canonicalizes the literal IPv6
// address and port. It must not turn a non-IP spelling into IPv4 or accept a non-DNS name.
const TYPED_ORIGIN = /^https?:\/\/(\[[0-9a-f:.]+\]|[a-z0-9.-]{1,253})(?::(\d{1,5}))?\/?$/i;
const DNS_LABEL = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;
const IPV4 = /^(?:\d{1,3}\.){3}\d{1,3}$/;

/** The origin of an address the owner typed for another installation's interface, or '': the root of an HTTPS site,
 *  or plain HTTP at a literal loopback address, written as the address it is: no name and password, path, query or
 *  fragment, and no host the URL parser would read as another (`127.1`, `2130706433`, `0x7f.0.0.1`). */
export function peerOrigin(text) {
    const raw = String(text ?? '').trim();
    const typed = TYPED_ORIGIN.exec(raw);
    if (!typed || (typed[2] && !(Number(typed[2]) >= 1 && Number(typed[2]) <= 65535))) return '';
    let url;
    try { url = new URL(raw); } catch { return ''; }
    const host = typed[1].toLowerCase();
    if (host.startsWith('[')) {
        if (url.hostname.startsWith('[::ffff:')) return ''; // IPv4-mapped IPv6 is not an accepted address.
    } else {
        const labels = host.split('.');
        if (url.hostname !== host || !labels.every(label => DNS_LABEL.test(label))
            || (/^(?:0x[0-9a-f]*|\d+)$/.test(labels.at(-1)) && !IPV4.test(host))) return '';
    }
    return url.protocol === 'https:' || literalLoopback(url.hostname) ? url.origin : '';
}

/** A locally confirmed peer link with a recorded identity, neither revoked nor marked remote-unknown. */
export function eligibleLink(place) {
    const link = place?.link;
    return Boolean(isPeerPlace(place) && link?.linkId && link.peerInstallId && link.codeCheck === 'confirmed'
        && !link.revokedAt && !link.remoteUnknownAt);
}

function readStore(win) {
    const value = readJson(local(win), STORE);
    return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
}
const storeKey = (scope, linkId) => `${scope}${SEP}${linkId}`;
const originScope = (win) => servingScopes.get(win) ?? documentScope(win?.document);

/** The current socket binds an unstamped page, or blocks the old document once a mismatch is proved. */
export function bindOriginScope(win, value, { blocked = false } = {}) {
    if (!win || (!blocked && documentScope(win.document))) return;
    const scope = blocked ? '' : provenScope(value);
    if (scope === originScope(win)) return;
    if (scope || blocked) servingScopes.set(win, scope); else servingScopes.delete(win);
    win.dispatchEvent?.(new win.CustomEvent(ORIGINS_CHANGED, { detail: { binding: true } }));
}

/** One addressed data-profile snapshot per synchronous paint; activation always reads afresh. */
export function originSnapshot(win = globalThis.window, all) {
    const scope = originScope(win);
    const host = doorHost(win), rows = new Map(), hosts = new Map();
    if (scope) for (const [key, entry] of Object.entries(all ?? readStore(win))) {
        if (!key.startsWith(`${scope}${SEP}`) || typeof entry?.peer !== 'string' || !entry.peer) continue;
        const origin = peerOrigin(entry.origin);
        if (!origin) continue;
        rows.set(key.slice(scope.length + 1), { peer: entry.peer, origin });
        if (host !== 'browser') continue;
        const hostname = new URL(origin).hostname;
        const known = hosts.get(hostname);
        // null means two or more distinct installations already use this host; all those addresses remain editable.
        hosts.set(hostname, known === undefined || known === entry.peer ? entry.peer : null);
    }
    return { scope, host, rows, hosts };
}

/** Why this address cannot open, including conflicts with the other saved addresses of this profile. */
export function addressRefusal(place, origin, { win = globalThis.window, snapshot = originSnapshot(win) } = {}) {
    if (snapshot.host === 'none') return 'host';
    const reason = originRefusal(origin, win, snapshot.host);
    if (reason) return reason;
    const peer = snapshot.host === 'browser' ? snapshot.hosts.get(new URL(origin).hostname) : undefined;
    return peer === undefined || peer === place.link.peerInstallId ? '' : 'peer-host';
}

/** Circles shows and lets the owner correct or clear saved addresses even when they cannot be used. */
export function originChoice(place, { win = globalThis.window, snapshot = originSnapshot(win) } = {}) {
    const entry = isPeerPlace(place) && snapshot.rows.get(place.link?.linkId);
    if (!entry || entry.peer !== place.link.peerInstallId) return { origin: '', refusal: '' };
    const refusal = eligibleLink(place) ? addressRefusal(place, entry.origin, { win, snapshot }) : 'link';
    return { origin: entry.origin, refusal };
}

/** The usable address saved for this link and installation in this data profile, else ''. */
export function savedOrigin(place, options) {
    const { origin, refusal } = originChoice(place, options);
    return refusal ? '' : origin;
}

/** Keep (an origin) or forget ('') the address of one link; true once it is stored as asked. */
export function storeOrigin(place, origin, { win = globalThis.window } = {}) {
    const storage = local(win);
    if (!storage || !isPeerPlace(place) || !place.link?.linkId || !place.link.peerInstallId) return false;
    const all = readStore(win), snapshot = originSnapshot(win, all);
    if (!snapshot.scope || snapshot.host === 'none') return false;
    const key = storeKey(snapshot.scope, place.link.linkId);
    if (origin) {
        const canonical = peerOrigin(origin);
        if (!eligibleLink(place) || !canonical || addressRefusal(place, canonical, { win, snapshot })) return false;
        all[key] = { peer: place.link.peerInstallId, origin: canonical };
    } else {
        if (all[key]?.peer !== place.link.peerInstallId) return false;
        delete all[key];
    }
    try {
        if (Object.keys(all).length) storage.setItem(STORE, JSON.stringify(all)); else storage.removeItem(STORE);
    } catch { return false; }
    win.dispatchEvent?.(new win.CustomEvent(ORIGINS_CHANGED));
    return true;
}

/** The saved addresses on this origin's host name that no place in `places` owns: their link has no place in the
 *  current list (its place was disconnected here, or the link was introduced again as another installation), so no
 *  row in Circles can clear them, while in a browser they still hold the host name. A listed link's own entry is
 *  never retired. */
export function retiredOriginHolders(origin, places, { win = globalThis.window, snapshot = originSnapshot(win) } = {}) {
    if (!snapshot.scope || snapshot.host !== 'browser') return [];
    const canonical = peerOrigin(origin);
    if (!canonical) return [];
    const hostname = new URL(canonical).hostname;
    const listed = new Map();
    for (const place of places || []) {
        if (isPeerPlace(place) && place.link?.linkId && !listed.has(place.link.linkId)) {
            listed.set(place.link.linkId, String(place.link.peerInstallId || ''));
        }
    }
    const holders = [];
    for (const [linkId, row] of snapshot.rows) {
        if (new URL(row.origin).hostname !== hostname || listed.get(linkId) === row.peer) continue;
        holders.push({ linkId, peer: row.peer, origin: row.origin });
    }
    return holders;
}

/** Remove one retired address (its Remove press in Circles): only while the store still holds exactly the entry the
 *  row showed, for a link no place in the current list owns — a store written since (the link introduced again, the
 *  address rewritten) is never removed. */
export function removeRetiredOrigin(holder, places, { win = globalThis.window } = {}) {
    const storage = local(win);
    if (!storage || !holder?.linkId || !holder.peer || !holder.origin) return false;
    const all = readStore(win), snapshot = originSnapshot(win, all);
    if (!snapshot.scope || snapshot.host !== 'browser') return false;
    const held = retiredOriginHolders(holder.origin, places, { snapshot }).some((entry) =>
        entry.linkId === holder.linkId && entry.peer === holder.peer && entry.origin === holder.origin);
    if (!held) return false;
    const key = storeKey(snapshot.scope, holder.linkId), entry = all[key];
    if (!entry || entry.peer !== holder.peer || entry.origin !== holder.origin) return false;
    delete all[key];
    try {
        if (Object.keys(all).length) storage.setItem(STORE, JSON.stringify(all)); else storage.removeItem(STORE);
    } catch { return false; }
    win.dispatchEvent?.(new win.CustomEvent(ORIGINS_CHANGED));
    return true;
}

/** Whether this view is the desktop app's: its mark, or the webview bridge an older, unmarked app still injects. */
export function inDesktopApp(win = globalThis.window) {
    if (!win) return false;
    let marked = params(win).get(DESKTOP_PARAM) === '1';
    try { marked ||= session(win)?.getItem(DESKTOP_KEY) === '1'; } catch {}
    return marked || Boolean(win.pywebview || win.webkit?.messageHandlers?.jsBridge || win.chrome?.webview);
}

export function isNativeGuest(win = globalThis.window) {
    return params(win).get(GUEST_PARAM) === '1' || readVisitRecord(win)?.guest === true;
}

/** How this view may open another interface: `desktop` (the app's own view), `browser` (this tab) or `none` (a host
 *  that cannot show another site, or a page the desktop app shows as a guest of another installation). */
export function doorHost(win = globalThis.window) {
    if (!win || isTelegramHost({ win, doc: win.document })) return 'none';
    if (isNativeGuest(win)) return 'none';
    if (inDesktopApp(win)) return 'desktop';
    const agent = String(win.navigator?.userAgent || '');
    return /\bAndroid\b/.test(agent) && /;\s*wv\)/.test(agent) ? 'none' : 'browser';
}

/** Why a canonical address cannot open from here: the local installation (including its loopback port in the app),
 *  or in a browser the same host name (cookies tell sites apart by host name, not port). */
export function originRefusal(origin, win = globalThis.window, host = doorHost(win)) {
    let here;
    try { here = new URL(win.location.href); } catch { return host === 'none' ? 'host' : ''; }
    if (origin === here.origin) return 'self';
    const target = new URL(origin);
    const port = url => url.port || (url.protocol === 'https:' ? '443' : '80');
    if (host === 'desktop' && literalLoopback(here.hostname) && literalLoopback(target.hostname) && port(here) === port(target)) return 'self';
    return host === 'browser' && target.hostname === here.hostname ? 'same-host' : '';
}

/** Go to an address in this tab without telling it where from: no Referer, no `document.referrer` there. */
export function leaveTo(url, { win = globalThis.window } = {}) {
    const doc = win.document;
    const link = doc.createElement('a');
    link.href = url;
    link.rel = 'noreferrer';
    link.hidden = true;
    doc.body.append(link);
    link.click();
    link.remove();
}

/** Open an eligible face's installation in this window. `replace` asks the owner before losing a different guest;
 *  only that affirmative choice adds the fourth bridge argument. Only structured refusals carry the host's words. */
export async function enterPeer(place, address, { win = globalThis.window, replace = false } = {}) {
    const snapshot = originSnapshot(win), { host } = snapshot;
    if (host === 'none') return { ok: false, reason: 'host' };
    const origin = peerOrigin(address);
    if (!origin || savedOrigin(place, { win, snapshot }) !== origin) return { ok: false, reason: 'unavailable' };
    if (host === 'desktop') {
        const api = shellBridgeApi(win);
        if (typeof api?.open_peer_ui !== 'function') return { ok: false, reason: 'bridge', detail: api ? 'old' : 'missing' };
        const args = [place.link.linkId, place.link.peerInstallId, origin];
        if (replace === true) args.push(true);
        let answer;
        try { answer = await api.open_peer_ui(...args); } catch { return { ok: false, reason: 'unavailable' }; }
        if (answer?.ok === true) return { ok: true };
        if (answer?.ok === false && answer.confirm_replace === true) return { ok: false, reason: 'replace' };
        return answer?.ok === false && typeof answer.error === 'string' && answer.error.trim()
            ? { ok: false, reason: 'refused', detail: answer.error } : { ok: false, reason: 'unavailable' };
    }
    leaveTo(`${origin}/?${VISIT_PARAM}=${encodeURIComponent(place.link.linkId)}`, { win });
    return { ok: true };
}

// ---- the other side: a page opened by a face ------------------------------------------------------------------------

function readVisitRecord(win) {
    const value = readJson(session(win), VISIT_KEY);
    return value && typeof value.link === 'string' && value.link ? value : null;
}

/** Whether this history entry and its tab record name the same peer arrival. This is not authentication. */
export function hasPeerArrival(win) {
    const visit = readVisitRecord(win);
    return Boolean(visit && win.history?.state?.ouroPeerArrival === visit.link);
}

function takeSignIn(win) {
    const mark = readJson(session(win), SIGN_IN_KEY);
    forget(win, SIGN_IN_KEY);
    // New forms bind the one-use result to this exact destination. An unfinished login is not an arrival.
    if (mark?.next !== undefined && (mark.signedIn !== true || mark.next !== visitAddress(new URL(win.location.href)))) return null;
    return typeof mark?.link === 'string' ? mark : null;
}

// Where the page before this one was: '' (none said: a face's door, a typed address), `self` (this site: its sign-in),
// or `other`.
function cameFrom(win) {
    const referrer = String(win.document?.referrer || '');
    if (!referrer) return '';
    try { return new URL(referrer).origin === win.location.origin ? 'self' : 'other'; } catch { return 'other'; }
}

// A marked arrival with no referrer can follow the face, and the built-in sign-in can attest replacing itself. A
// fresh tab has no way back; history.length only rules that out, never determines the distance to the prior entry.
function arrivalSteps(win, signedIn) {
    const via = cameFrom(win);
    if (via === 'other' || (via === 'self' && !signedIn)) return 0;
    const index = win.navigation?.currentEntry?.index;
    const steps = Number.isInteger(index) && index >= 0 ? (via === '' && index !== 0 ? 0 : index + 1) : 1;
    return win.history?.length > steps ? steps : 0;
}

// How many entries back the owner's own page stands from here (0: not known from here). The current entry owns its
// base distance; a layer copies it and adds its own depth. Sign-in replaces only that entry, not its predecessors.
// An unmarked entry needs Navigation API proof that this site's run of entries still begins where the visit began.
function homeSteps(visit, win) {
    if (!visit) return 0;
    const state = win.history?.state;
    const nav = win.navigation;
    if (state?.ouroPeerArrival === visit.link) {
        const back = state.ouroPeerBack;
        if (!Number.isSafeInteger(back) || back <= 0) return 0;
        const steps = back + historyLayerDepth(state), index = nav?.currentEntry?.index;
        return steps < win.history.length && (!Number.isInteger(index) || index + 1 === steps) ? steps : 0;
    }
    if (!(visit.back > 0)) return 0;
    if (typeof nav?.entries === 'function' && visit.key) {
        let arrival = -1;
        try { arrival = nav.entries().findIndex((entry) => entry.key === visit.key); } catch {}
        const here = nav.currentEntry?.index;
        return arrival === visit.back - 1 && Number.isInteger(here) && here >= arrival ? here + 1 : 0;
    }
    return 0;
}

// Whether this tab still stands in the visit its record describes: the app's guest view always; a browser tab while
// its arrival entry is in this site's run of entries, or without the Navigation API while this entry carries the
// arrival's mark. A reload keeps it; a fresh URL and a session record alone are not evidence that the arrival is below.
function stillVisiting(visit, win) {
    if (visit.guest || win.history?.state?.ouroPeerArrival === visit.link) return true;
    const nav = win.navigation;
    if (typeof nav?.entries === 'function' && visit.key) {
        try { return nav.entries().some((entry) => entry.key === visit.key); } catch { return false; }
    }
    return false;
}

const visitAddress = (url) => `${url.pathname}${url.search}${url.hash}`;

// The address that resumes an entry: without refresh hints and, for a visit, with its marks.
function resumeAddress(href, visit = null) {
    const url = new URL(href);
    url.searchParams.delete('_ouro_refresh');
    url.searchParams.delete('_ouro_reason');
    if (visit) {
        url.searchParams.set(VISIT_PARAM, visit.link);
        if (visit.guest) url.searchParams.set(GUEST_PARAM, '1');
    }
    return visitAddress(url);
}

// What leaving this entry keeps for it: its visit's link, the address that resumes it and the proven distance home,
// never a home URL; null outside a visit.
function entryHandoff(visit, href, win) {
    return visit && stillVisiting(visit, win)
        ? { link: visit.link, next: resumeAddress(href, visit), back: homeSteps(visit, win) } : null;
}

/** The same-origin login destination, without refresh hints. Only a live handoff carries current history proof. */
export function signInDestination(href, win = null) {
    const visit = win && (params(win).has(VISIT_PARAM) ? captureVisit(win) : readVisitRecord(win));
    const handoff = entryHandoff(visit, href, win);
    if (handoff) { try { session(win)?.setItem(SIGN_IN_KEY, JSON.stringify(handoff)); } catch {} }
    return handoff ? handoff.next : resumeAddress(href);
}

// A reload can bring this entry back without its history state: a redirect drops it (the 303 to a selected sign-in
// page), and so may an engine. So each page of a visit leaves its handoff as it goes. The next page of this tab takes
// it at once: a shell at its boot or return from the back/forward cache, a sign-in form unless it resumes the same
// entry. Only a reload of the same address may use it, so it never stands for another entry or a later visit.
function leaveHandoffOnExit(win) {
    if (departing.has(win) || typeof win.addEventListener !== 'function') return;
    departing.add(win);
    win.addEventListener('pagehide', () => {
        const handoff = entryHandoff(readVisitRecord(win), win.location.href, win);
        try { if (handoff) session(win)?.setItem(DEPARTURE_KEY, JSON.stringify(handoff)); else forget(win, DEPARTURE_KEY); } catch {}
    });
    win.addEventListener('pageshow', (event) => { if (event.persisted) forget(win, DEPARTURE_KEY); });
}

// The distance a reload of this entry keeps from the handoff its page left, else undefined.
function reloadedBack(visit, left, win) {
    const back = left?.back;
    if (left?.link !== visit.link || !Number.isSafeInteger(back) || back < 0 || left.next !== resumeAddress(win.location.href, visit)
        || win.performance?.getEntriesByType?.('navigation')?.[0]?.type !== 'reload') return undefined;
    const index = win.navigation?.currentEntry?.index;
    return back > 0 && back < win.history.length && (!Number.isInteger(index) || index + 1 === back) ? back : 0;
}

/** Take this tab's marks from the address once, at boot, and answer the visit this page is part of, else null. The
 *  desktop app's mark is kept for the tab's life (a reload or a page of its own may not carry it). A visit's marks: the
 *  link it names (only to find this side's own record of that link; never authority), whether the desktop app shows
 *  this page as a guest, and how far back the owner's own page stands from the marked entry. The tab record keeps
 *  visit identity and a Navigation API anchor for entries without a mark; a reload that lost the mark resumes from the
 *  handoff its page left as it went. The address loses every mark but the desktop app's; `_ouro_home` too, which the
 *  app takes before any page loads. */
export function captureVisit(win = globalThis.window) {
    const asked = params(win);
    if (asked.get(DESKTOP_PARAM) === '1') { try { session(win)?.setItem(DESKTOP_KEY, '1'); } catch {} }
    const signedIn = takeSignIn(win);
    const left = readJson(session(win), DEPARTURE_KEY);
    forget(win, DEPARTURE_KEY);
    leaveHandoffOnExit(win);
    const link = asked.get(VISIT_PARAM);
    const signIn = signedIn?.link === link ? signedIn : null;
    let visit, back;
    if (link) {
        const index = win.navigation?.currentEntry?.index;
        back = Number.isSafeInteger(signIn?.back)
            ? (signIn.back > 0 && win.history?.length > signIn.back
                && (!Number.isInteger(index) || index + 1 === signIn.back) ? signIn.back : 0)
            : arrivalSteps(win, Boolean(signIn));
        visit = { link, guest: asked.get(GUEST_PARAM) === '1', back,
            key: String(win.navigation?.currentEntry?.key || '') };
        try { session(win)?.setItem(VISIT_KEY, JSON.stringify(visit)); } catch {}
    } else {
        visit = readVisitRecord(win);
        if (visit && !stillVisiting(visit, win)) {
            back = reloadedBack(visit, left, win);
            if (back === undefined) { forget(win, VISIT_KEY); visit = null; }
        }
    }
    const marks = [VISIT_PARAM, GUEST_PARAM, HOME_PARAM].filter((name) => asked.has(name));
    const state = win.history?.state;
    const stamp = visit && (link || state?.ouroPeerArrival !== visit.link);
    if (!marks.length && !stamp) return visit;
    try {
        const url = new URL(win.location.href);
        for (const name of marks) url.searchParams.delete(name);
        const kept = stamp ? { ...(state && typeof state === 'object' ? state : {}), ouroPeerArrival: visit.link,
            ouroPeerBack: back ?? homeSteps(visit, win) } : state;
        // The new base distance includes all preceding entries, so new layers start counting from it.
        if (stamp) delete kept.ouroLayers;
        replaceHistoryEntry(win, url, kept);
    } catch {}
    return visit;
}

/** The eligible place this side keeps for the visit's link, or null; no return route is inferred from eligibility. */
export function visitPlace(visit, places) {
    if (!visit?.link) return null;
    return (places || []).find((place) => eligibleLink(place) && place.link.linkId === visit.link) || null;
}

/** How Home goes back from this page ('' when no one-press way is known): the app's own navigation, this tab's
 *  history back to the page the face was pressed on, or the address the owner saved here for that installation. */
export function homeRoute(visit, place, { win = globalThis.window, snapshot } = {}) {
    if (!visit) return '';
    if (visit.guest) return 'app';
    if (homeSteps(visit, win) > 0) return 'history';
    return returnOrigin(visit, place, { win, snapshot }) ? 'origin' : '';
}

function returnOrigin(visit, place, { win, snapshot = originSnapshot(win) }) {
    return snapshot.host === 'browser' && place?.link?.linkId === visit.link ? savedOrigin(place, { win, snapshot }) : '';
}

/** Go home by the route `homeRoute` finds now; false when there is none any more (the faces repaint). */
export function goHome(visit, place, { win = globalThis.window } = {}) {
    if (visit?.guest) { win.location.assign(`${win.location.origin}/?${HOME_PARAM}=1`); return true; }
    const steps = homeSteps(visit, win);
    if (steps) { win.history.go(-steps); return true; }
    const origin = visit && returnOrigin(visit, place, { win });
    if (origin) { leaveTo(`${origin}/`, { win }); return true; }
    return false;
}
