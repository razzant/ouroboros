// The faces beside Main (DESIGN "Navigation"): the owner's other Ouroboroses whose links are confirmed here,
// oldest first as Circles lists them. One makes Ouroboros's card a pair: this installation's seat on
// the left, the face's on the right, its name over what a press does. Two or more lie in a row of faces over the card's
// words, right of its picture, that scrolls sideways (wheel, trackpad, swipe, arrow keys). On a phone they end Main's
// composer row: one face with its name in its accessible label only, or folded faces that unfold over the line. A face whose
// address the owner saved in Circles opens that installation's own interface in this window (peer_door.js); without
// one, or where this host cannot, it opens the letters with it (Circles, the place sheet). A visit wears its own
// host's name. It shows Home when the local link names it, or a neutral Back when only the route is known.
// The facts are local (`/api/places`, the link's own record and this browser's saved addresses): nothing is asked of
// the other installation.
import { faceHtml, faceSvg } from './ouroboros_face.js';
import { fmt, tr } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { fluentIcon } from './page_icons.js';
import { PLACES_CHANGED_EVENT, readPlaces } from './consciousness_api.js';
import { withinRequestLifetime } from './api_client.js';
import { readLink } from './peer_links_api.js';
import { isPlaceChange } from './contributions.js';
import { ownOrder, peerName } from './own_ouroboroses.js';
import { ORIGINS_CHANGED, STORE, captureVisit, doorHost, eligibleLink, enterPeer, goHome, homeRoute, originRefusal,
    originSnapshot, savedOrigin, visitPlace } from './peer_door.js';
import { captureAwayMode, peerAway } from './read_ahead.js';
import { bindScrollFade } from './scroll_fade.js';
import { currentHolder } from './media_capture.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { showToast } from './toast.js';
import { openCircles } from './place_sheet.js';
import { COMPOSER_ROW_REFIT } from './composer_owner_controls.js';
import { onLayoutChange } from './layout.js';
import { dismissVisitOverlays, visitOverlaysHoldWork } from './ui_interactions.js';

export const faceSeed = (place) => place.accountId || place.link?.peerInstallId || place.id;
const FOLD_ICON = fluentIcon('dismiss', 16, 'regular');

/** What one face does from this view: `enter` with the address saved for it, else `letters`. */
export function faceDoor(place, { win = globalThis.window, snapshot } = {}) {
    const origin = savedOrigin(place, { win, snapshot }), host = doorHost(win);
    return origin && host !== 'none' && !originRefusal(origin, win, host) ? { kind: 'enter', origin } : { kind: 'letters', origin: '' };
}

function faceWords(place, door) {
    const name = peerName(place);
    if (door.kind === 'enter') {
        const where = new URL(door.origin).host;
        return { name, line: where, address: true, label: fmt('Open {name} here', { name }), title: `${name} · ${where}` };
    }
    const label = fmt('{name}: your letters', { name });
    return { name, line: tr('peer.face.letters', 'Letters'), label, title: label };
}

const homeWords = (place) => {
    if (!place) {
        const back = tr('peer.face.back', 'Back');
        return { name: back, line: '', label: back, title: back };
    }
    const name = peerName(place), label = fmt('Back to {name}', { name });
    return { name, line: tr('peer.face.home', 'Home'), label, title: label };
};

// These attributes and their children are already rendered from templates above. The overlay must not learn the
// owner's names, their addresses or complete sentences that contain them.
const attrs = (words) => ` aria-label="${escapeHtml(words.label)}" title="${escapeHtml(words.title)}" data-i18n-authored`;
const linkAttr = (place) => ` data-peer-link="${escapeHtml(place.link.linkId)}"`;

// Home's face is this installation's own picture, the app icon, as its own card shows it there.
const homeFace = (size) => faceHtml('', size, { own: true });

// Installations on one computer share a loopback host and differ by port: such an address is written as its host and
// its port, and style.css shows the port. Its text stays the whole address; any other address is written as it is.
const LOOPBACK_WITH_PORT = /^(localhost|127(?:\.\d{1,3}){3}|\[::1\])(:\d{1,5})$/i;
export function addressHtml(host) {
    const part = LOOPBACK_WITH_PORT.exec(host);
    return part ? `<span class="peer-address-host">${escapeHtml(part[1])}</span><span class="peer-address-port">${escapeHtml(part[2])}</span>`
        : escapeHtml(host);
}

/** A seat of the pair: the name over its line (an address written by addressHtml), the face (`face`, its markup) at its end. */
function seatHtml(face, words, hook) {
    const line = words.line ? `<span class="peer-seat-line">${words.address ? addressHtml(words.line) : escapeHtml(words.line)}</span>` : '';
    return `<button type="button" class="peer-seat"${hook}${attrs(words)}>`
        + `<span class="peer-seat-text"><span class="peer-seat-name">${escapeHtml(words.name)}</span>${line}</span>${face}</button>`;
}

/** A face of a row with its name; on a phone, one face or the way back is its face alone, its words in its label. */
function cellHtml(face, words, hook, named = true) {
    return `<button type="button" class="peer-cell"${hook}${attrs(words)} tabindex="-1">${face}`
        + `${named ? `<span class="peer-cell-name">${escapeHtml(words.name)}</span>` : ''}</button>`;
}

/** What the head and the phone's row show: `mode` (`one`, `many`, `home` or '') and their markup. */
export function facesView(places, visit, { win = globalThis.window } = {}) {
    const none = { mode: '', head: '', strip: '' };
    const snapshot = originSnapshot(win);
    if (visit) {
        // The history or native route belongs to the visit, not to a link's status or address on this side.
        const own = visitPlace(visit, places);
        if (!homeRoute(visit, own, { win, snapshot })) return none;
        const words = homeWords(own);
        return { mode: 'home', head: seatHtml(homeFace(36), words, ' data-peer-home'),
            strip: cellHtml(homeFace(32), words, ' data-peer-home', false) };
    }
    const list = ownOrder((places || []).filter(eligibleLink));
    if (!list.length) return none;
    const words = list.map((place) => faceWords(place, faceDoor(place, { win, snapshot })));
    const face = (place, size) => faceHtml(faceSeed(place), size);
    if (list.length === 1) {
        const hook = linkAttr(list[0]);
        return { mode: 'one', head: seatHtml(face(list[0], 36), words[0], hook), strip: cellHtml(face(list[0], 32), words[0], hook, false) };
    }
    const row = (size) => list.map((place, i) => cellHtml(face(place, size), words[i], linkAttr(place))).join('');
    const stack = list.slice(0, 2).map((place) => face(place, 22)).join('');
    return {
        mode: 'many',
        head: `<div class="peer-cells scroll-fade-x" data-scroll-x data-peer-roving role="toolbar">${row(26)}</div>`,
        strip: `<div class="peer-row scroll-fade-x" data-scroll-x data-peer-roving role="toolbar" hidden>${row(24)}</div>`
            + `<button type="button" class="peer-toggle" aria-expanded="false" aria-label="${escapeHtml(tr('peer.faces', 'Your other Ouroboroses'))}" data-i18n-authored>`
            + `<span class="peer-stack">${stack}</span><span class="peer-fold">${FOLD_ICON}</span></button>`,
    };
}

const failure = (result) => ({
    bridge: result.detail === 'old' ? tr('peer.open.old_app', 'This version of the app cannot open another Ouroboros. Update the app.')
        : tr('peer.open.not_ready', 'The app is still starting. Try again in a moment.'),
    refused: result.detail,
    replace: tr('peer.open.replace_again', 'The last visit was kept. Try opening the other installation again.'),
}[result.reason] || tr('peer.open.unavailable', 'Could not open that installation here. Check its link and address in Circles.'));

// Some sends are still being prepared here; an unconfirmed send may already be in the host's history.
const UNSENT_WORDS = 'Staged files and messages still preparing to send may be lost. Unconfirmed messages may already be saved; check the conversation before sending them again.';
const LEAVE_WORDS = {
    mic: 'The microphone on this page stops.',
    unsent: UNSENT_WORDS,
    both: `The microphone on this page stops. ${UNSENT_WORDS}`,
};

/** Step the focus along a row of faces (one Tab stop): arrows by one, Page keys by a view, Home and End to its ends. */
function rove(event, win) {
    const cell = event.target.closest?.('[data-peer-roving] > .peer-cell');
    if (!cell || event.altKey || event.ctrlKey || event.metaKey) return;
    const row = cell.parentElement, cells = [...row.children];
    const at = cells.indexOf(cell), back = win.getComputedStyle?.(row)?.direction === 'rtl' ? -1 : 1;
    const page = Math.max(1, Math.floor(row.clientWidth / cell.offsetWidth) || 1);
    const to = { ArrowRight: at + back, ArrowLeft: at - back, Home: 0, End: cells.length - 1, PageDown: at + page, PageUp: at - page }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    const next = cells[Math.max(0, Math.min(cells.length - 1, to))];
    for (const item of cells) item.tabIndex = item === next ? 0 : -1;
    next.focus({ preventScroll: true });
    const from = row.getBoundingClientRect(), toBox = next.getBoundingClientRect();
    const shift = Math.min(0, toBox.left - from.left) || Math.max(0, toBox.right - from.right);
    if (shift) row.scrollLeft += shift;
}

// A mouse wheel turns a row of faces sideways; a trackpad's or a tilted wheel's own sideways scroll stays native.
function turn(event, win) {
    const row = event.target.closest?.('[data-peer-roving]');
    if (!row || event.ctrlKey || row.scrollWidth - row.clientWidth <= 1) return;
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? row.clientWidth : 1;
    const dx = event.deltaX * unit, dy = event.deltaY * unit;
    if (Math.abs(dx) >= Math.abs(dy)) return;
    event.preventDefault();
    row.scrollLeft += win.getComputedStyle?.(row)?.direction === 'rtl' ? -dy : dy;
}

/**
 * At boot: takes this tab's marks from the address (peer_door.captureVisit) unless given a `visit`, holds this page's
 * reads while the desktop app shows another installation (read_ahead.captureAwayMode), and puts the faces into the
 * sidebar's head (`head`, beside its `.nav-ouro` card) and the end of Main's composer row. They are read again when a
 * place changes (this page's writes, the host's notice, a reconnect) and when the owner saves an address (here or in
 * another tab). `unsent()` checks staged files and send custody; `guestEdits()` checks other work a cold replacement
 * could lose. `readOwnLink(linkId)` reads this side's record of a visit's link (its own id). Returns the disposer.
 */
export function mountPeerFaces({ ws = null, head, win = globalThis.window, doc = globalThis.document, visit = captureVisit(win),
    read = (init) => readPlaces(init, { peerHistory: false }), readOwnLink = readLink, notify = showToast, askConfirm = openConfirmDialog, unsent = () => false,
    editorDirty = () => false, guestEdits = () => false, onVisibility = () => {}, hasMic = currentHolder,
    claimNavigation = () => () => true } = {}) {
    let choice = 0;
    const disposeAway = captureAwayMode(win, ({ away, main }) => {
        if (away) ++choice;
        onVisibility({ away, main: visit?.guest === true && main === true && !away });
        if (!away && head) void refresh();
    });
    if (!head) return disposeAway;
    let places = [], destroyed = false, busy = false, open = false, kept = 0, shown = { mode: '', head: '', strip: '' };
    let reading = null, invalidated = false, rosterCurrent = false;
    let ownId = '';  // this installation's own id as the visit's link records it ('' until read, or never recorded)
    const lifetime = new AbortController();
    const renamed = new Map(), entering = new WeakMap();
    const fades = new Map();
    const box = doc.createElement('div');
    box.className = 'peer-faces';
    const strip = doc.createElement('div');
    strip.className = 'peer-strip';
    // Leave the ordinary Main Chat label with the room's reader words. The short word is visual only.
    const workLine = visit && head.querySelector('.nav-ouro .nav-ouro-work');
    const shortMain = workLine ? doc.createElement('span') : null;
    if (shortMain) {
        shortMain.className = 'nav-row-label peer-main-short';
        shortMain.setAttribute('aria-hidden', 'true');
        shortMain.setAttribute('data-i18n-authored', '');
        workLine.after(shortMain);
    }
    for (const node of [box, strip]) {
        node.setAttribute('role', 'group');
        node.setAttribute('data-i18n-authored', '');
    }
    const toolbar = () => doc.querySelector('#page-chat .chat-toolbar-row');

    // A repaint writes only what changed and keeps the face that had focus (or was the row's Tab stop) and the row's
    // scroll where they were.
    function write(node, html) {
        const focused = node.contains(doc.activeElement) ? doc.activeElement : null;
        const stop = focused || node.querySelector('[data-peer-roving] > [tabindex="0"]');
        const key = stop?.dataset?.peerLink ?? (stop?.hasAttribute?.('data-peer-home') ? '' : null);
        const position = stop?.hasAttribute?.('data-peer-link') ? [...stop.parentElement.children].indexOf(stop) : 0;
        const left = node.querySelector('[data-peer-roving]')?.scrollLeft || 0;
        fades.get(node)?.();
        fades.delete(node);
        node.innerHTML = html;
        const row = node.querySelector('[data-peer-roving]');
        if (row) {
            row.scrollLeft = left;
            fades.set(node, bindScrollFade(row, { axis: 'x', sideways: true }) || (() => {}));
            const cells = [...row.children];
            const first = cells.find((cell) => cell.dataset.peerLink === key) || cells[Math.min(position, cells.length - 1)];
            for (const cell of cells) cell.tabIndex = cell === first ? 0 : -1;
        } else {
            for (const cell of node.querySelectorAll('.peer-cell')) cell.tabIndex = 0;
        }
        if (!focused) return;
        const fallback = node.querySelector('[data-peer-roving] > [tabindex="0"], [data-peer-home], [data-peer-link]');
        const again = key === null ? node.querySelector('.peer-toggle') : key
            ? [...node.querySelectorAll('[data-peer-link]')].find(item => item.dataset.peerLink === key) : node.querySelector('[data-peer-home]');
        return () => (again || row?.querySelector('[tabindex="0"]') || fallback)?.focus({ preventScroll: true });
    }

    // The phone's folded faces: unfolded, the row of faces covers the composer's line (its other controls step aside,
    // ☰ and ↓ latest stay) and the same place folds it, back where it was scrolled.
    function setOpen(next, { focus = false } = {}) {
        const wasOpen = open;
        const row = strip.querySelector('.peer-row'), toggle = strip.querySelector('.peer-toggle');
        open = Boolean(next && row && toggle);
        if (row && !row.hidden && !open) kept = row.scrollLeft;
        if (row && row.hidden === open) {
            row.hidden = !open;
            if (open) row.scrollLeft = kept;
        }
        toggle?.setAttribute('aria-expanded', String(open));
        if (open) strip.dataset.open = 'true'; else delete strip.dataset.open;
        const line = toolbar();
        if (line && open) line.dataset.peerOpen = 'true'; else if (line) delete line.dataset.peerOpen;
        if (wasOpen && !open) line?.dispatchEvent(new Event(COMPOSER_ROW_REFIT));
        if (focus) (open ? row?.querySelector('[tabindex="0"]') : toggle)?.focus({ preventScroll: true });
    }

    // A page a face opened wears what its home shows of this installation: the face drawn there for this installation's
    // own id (this side's record of the link names it: the same id, the same face; none recorded, the picture stays) on
    // its card, the phone's ☰ and Main's bar (style.css `--peer-here-face`), and its own address where the card says
    // Ouroboros and the bar Main Chat. Nothing it shows comes from the home.
    function markHere(on) {
        const root = doc.documentElement;
        if (on && ownId) {
            root?.style?.setProperty('--peer-here-face', `url("data:image/svg+xml,${encodeURIComponent(faceSvg(ownId, 96))}")`);
            root?.setAttribute('data-peer-here', '');
        } else {
            root?.style?.removeProperty('--peer-here-face');
            root?.removeAttribute('data-peer-here');
        }
        if (!on) {
            for (const [node, was] of renamed) {
                node.textContent = was.text;
                if (!was.authored) node.removeAttribute('data-i18n-authored');
                if (was.title === null) node.removeAttribute('title');
                else if (was.title !== undefined) node.setAttribute('title', was.title);
            }
            renamed.clear();
            return;
        }
        const host = win.location.host, split = LOOPBACK_WITH_PORT.test(host);
        const card = head.querySelector('.nav-ouro .nav-ouro-name');
        for (const node of [card, doc.querySelector('#page-chat .chat-page-header .app-page-title')]) {
            if (!node) continue;
            if (!renamed.has(node)) renamed.set(node, { text: node.textContent, authored: node.hasAttribute('data-i18n-authored'),
                title: node === card ? node.getAttribute('title') : undefined });
            node.setAttribute('data-i18n-authored', '');
            if (node.textContent !== host || split !== Boolean(node.querySelector('.peer-address-port'))) node.innerHTML = addressHtml(host);
            if (node === card && node.getAttribute('title') !== host) node.setAttribute('title', host);
        }
    }

    function paint() {
        if (destroyed) return;
        const next = facesView(places, visit, { win });
        const name = visit ? tr('peer.faces.return', 'Return') : tr('peer.faces', 'Your other Ouroboroses');
        if (next.mode) head.setAttribute('data-peer-faces', next.mode); else head.removeAttribute('data-peer-faces');
        if (visit) markHere(true);
        if (shortMain) {
            const label = tr('peer.face.main', 'Main');
            if (shortMain.textContent !== label) shortMain.textContent = label;
        }
        const focusHead = next.head !== shown.head && write(box, next.head);
        if (next.head && box.parentElement !== head) head.append(box);
        else if (!next.head) box.remove();
        const line = toolbar();
        if (open) kept = strip.querySelector('.peer-row')?.scrollLeft ?? kept;
        const focusStrip = next.strip !== shown.strip && write(strip, next.strip);
        if (line && next.strip && strip.parentElement !== line) line.append(strip);
        else if (!next.strip) strip.remove();
        strip.dataset.mode = next.mode;
        setOpen(open && next.mode === 'many');
        if (focusHead) focusHead();
        if (focusStrip) focusStrip();
        for (const node of [box, strip]) node.setAttribute('aria-label', name);
        shown = next;
    }

    function refresh() {
        invalidated = true;
        rosterCurrent = false;
        reading ||= Promise.resolve().then(async () => {
            while (invalidated && !destroyed) {
                invalidated = false;
                let view;
                try { view = await withinRequestLifetime(signal => read({ signal }), { signal: lifetime.signal }); }
                catch { continue; }  // a failed read is not an empty list
                if (invalidated || destroyed) continue;
                places = view.places || [];
                rosterCurrent = true;
                const own = visitPlace(visit, places);
                if (!own) ownId = '';
                paint();
                if (!own || ownId) continue;
                const link = await withinRequestLifetime(signal => readOwnLink(visit.link, signal), { signal: lifetime.signal }).catch(() => null);
                if (!invalidated && !destroyed && link?.linkId === visit.link && link.codeCheck === 'confirmed' && !link.revokedAt) {
                    ownId = link.ownInstallId || '';
                    paint();
                }
            }
        }).finally(() => { reading = null; if (invalidated && !destroyed) void refresh(); });
        return reading;
    }

    // Resolve the target and test the page in the same turn as the actual departure. A roster read or an open
    // question can outlive the last clean check, or the link it authorized. Files also has its own unload guard.
    async function depart(resolve, action, { title, name, confirmLabel, waitForRoster = true, current = () => !destroyed }) {
        if (waitForRoster && !reading && !rosterCurrent && current()) void refresh();
        let agreed = 0;
        while (current()) {
            if (waitForRoster && reading) { await reading; continue; }
            const target = resolve();
            if (!target) return { ok: false, reason: 'unavailable' };
            const risk = doorHost(win) === 'browser' ? Number(Boolean(hasMic())) + 2 * Number(Boolean(unsent())) : 0;
            if ((risk & ~agreed) === 0) return action(target);
            const body = LEAVE_WORDS[risk === 3 ? 'both' : risk === 1 ? 'mic' : 'unsent'];
            if (await askConfirm({ title, titleParams: { name }, body, confirmLabel }) !== true) break;
            agreed = risk;
        }
        return { ok: true }; // cancel or disposal, no navigation
    }

    async function enter(place, origin, button, current) {
        entering.set(button, current);
        button.setAttribute('aria-busy', 'true');
        try {
            const target = () => {
                const current = rosterCurrent && places.find(item => eligibleLink(item) && item.link.linkId === place.link.linkId);
                return current?.link.peerInstallId === place.link.peerInstallId && savedOrigin(current, { win }) === origin ? current : null;
            };
            const press = (replace = false) => depart(target, current => enterPeer(current, origin, { win, replace }), {
                title: 'Open {name} here?', name: peerName(place), confirmLabel: tr('peer.open.confirm', 'Open'), current,
            });
            let result = await press();
            if (current() && result.reason === 'replace') {
                const confirmed = await askConfirm({ title: 'Replace the last visit?',
                    body: 'Any staged files in the last visit will be lost. Drafts or other unsaved edits may be lost. Unconfirmed messages may already be saved; check before sending them again.',
                    confirmLabel: tr('peer.open.replace', 'Replace visit'), danger: true });
                if (confirmed !== true) return;
                result = await press(true);
            }
            if (current() && !result.ok) notify(failure(result), 'warn');
        } catch {
            if (current()) notify(failure({}), 'warn');
        } finally {
            if (entering.get(button) === current) { entering.delete(button); button.removeAttribute('aria-busy'); }
        }
    }

    async function home() {
        const own = visitPlace(visit, places);
        if (visit?.guest) { goHome(visit, own, { win }); return; }
        if (busy) return;
        busy = true;
        try {
            const route = homeRoute(visit, own, { win });
            const origin = route === 'origin' ? savedOrigin(own, { win }) : '';
            const result = await depart(() => {
                const place = visitPlace(visit, places);
                if (!route || homeRoute(visit, place, { win }) !== route) return null;
                if (route === 'origin' && (!rosterCurrent || place?.link.peerInstallId !== own?.link.peerInstallId
                    || !origin || savedOrigin(place, { win }) !== origin)) return null;
                return { place };
            }, ({ place }) => ({ ok: goHome(visit, place, { win }) }), {
                title: own ? 'Back to {name}?' : 'Go back?', name: own ? peerName(own) : '',
                confirmLabel: tr('peer.home.confirm', 'Go back'), waitForRoster: route === 'origin',
            });
            if (!destroyed && !result.ok) { paint(); notify(failure(result), 'warn'); }
        } finally { busy = false; }
    }

    const onClick = (event) => {
        if (event.target.closest?.('.peer-toggle')) { setOpen(!open, { focus: event.detail === 0 }); return; }
        const button = event.target.closest?.('[data-peer-link], [data-peer-home]');
        if (!button || button.disabled) return;
        if (button.hasAttribute('data-peer-home')) { void home(); return; }
        if (entering.get(button)?.()) return;
        const place = places.find((item) => eligibleLink(item) && item.link.linkId === button.dataset.peerLink);
        if (!place) return;
        const door = faceDoor(place, { win });
        const pressed = ++choice;
        const choiceCurrent = () => !destroyed && choice === pressed;
        if (door.kind === 'enter') {
            const navigationCurrent = claimNavigation();
            void enter(place, door.origin, button, () => choiceCurrent() && navigationCurrent());
        } else openCircles({ place: place.id, choiceCurrent }, win);
    };
    const onKeydown = (event) => {
        if (event.key === 'Escape' && open && strip.contains(event.target)) { event.preventDefault(); setOpen(false, { focus: true }); return; }
        rove(event, win);
    };
    const onWheel = (event) => turn(event, win);
    const onStorage = (event) => { if (!event.key || event.key === STORE) paint(); };
    const onShown = () => { if (!doc.hidden && !peerAway()) void refresh(); };
    const canLeaveGuest = event => {
        const safe = !unsent() && !hasMic() && !editorDirty() && !guestEdits();
        if (!safe) event.preventDefault();
        if (event.detail && typeof event.detail === 'object') event.detail.safe = safe;
    };
    const offLayout = onLayoutChange(layout => { if (layout !== 'stack' && open) setOpen(false); }, { w: win });
    const offNotice = ws?.on?.('extension_lifecycle', (frame) => { if (isPlaceChange(frame)) void refresh(); });
    const offOpen = ws?.on?.('open', refresh);
    for (const node of [box, strip]) {
        node.addEventListener('click', onClick);
        node.addEventListener('keydown', onKeydown);
        node.addEventListener('wheel', onWheel, { passive: false });
    }
    if (visit?.guest) win.addEventListener('ouro-peer-can-leave', canLeaveGuest);
    win.addEventListener(PLACES_CHANGED_EVENT, refresh);
    win.addEventListener(ORIGINS_CHANGED, paint);
    win.addEventListener('storage', onStorage);
    win.addEventListener('ouro:language-changed', paint);
    doc.addEventListener('visibilitychange', onShown);
    if (visit) paint();  // Back and the host's name do not wait for a readable or reciprocal roster.
    void refresh();
    return () => {
        destroyed = true;
        lifetime.abort();
        disposeAway();
        offLayout();
        for (const undo of fades.values()) undo();
        offNotice?.();
        offOpen?.();
        for (const node of [box, strip]) {
            node.removeEventListener('click', onClick);
            node.removeEventListener('keydown', onKeydown);
            node.removeEventListener('wheel', onWheel);
        }
        win.removeEventListener('ouro-peer-can-leave', canLeaveGuest);
        win.removeEventListener(PLACES_CHANGED_EVENT, refresh);
        win.removeEventListener(ORIGINS_CHANGED, paint);
        win.removeEventListener('storage', onStorage);
        win.removeEventListener('ouro:language-changed', paint);
        doc.removeEventListener('visibilitychange', onShown);
        setOpen(false);
        markHere(false);
        shortMain?.remove();
        head.removeAttribute('data-peer-faces');
        box.remove();
        strip.remove();
    };
}

/** Connect the visit to the shell's room and page owners. Native Home never waits for this view to answer. */
export function bindPeerVisit({ roomInstances, retiringRooms, editorDirty, invalidateProjectNavigation, showPage,
    onWindowVisibility, ...view }) {
    const visitingRooms = () => [...roomInstances(), ...retiringRooms()];
    return mountPeerFaces({ ...view, editorDirty,
        unsent: () => view.ws?.hasQueuedChat?.() || visitingRooms().some(room => room?.hasPendingWork?.()),
        guestEdits: () => visitOverlaysHoldWork(view.doc) || visitingRooms().some(room => room?.composer?.hasVolatileDraft?.()),
        onVisibility: ({ away, main }) => {
            if (main) {
                invalidateProjectNavigation();
                dismissVisitOverlays(view.doc);
                for (const room of roomInstances()) {
                    room?.closeTransient?.();
                    room?.search.close();
                }
                void showPage('chat', { map: true, peerMain: true, current: () => !peerAway() }).then(onWindowVisibility);
            } else if (!away) onWindowVisibility();
        } });
}
