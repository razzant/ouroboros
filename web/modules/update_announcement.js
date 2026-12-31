import { fmt } from './i18n.js';
import { pageNoticesHeld, releasePendingArrival, showToast, watchPageNoticesHeld } from './toast.js';
import { modalSurfaces } from './ui_helpers.js';

/** The one toast of a press whose check Git answered and Ouroboros could not save. It speaks from that press's own
 * answer, or from the refusal that followed it, and names it as this check's finding: the surfaces keep showing the
 * last saved check (older or newer), never this answer. `then` says what became of the description the press asked for. */
export function sayUnsavedCheck(answer, then = '') {
    const sha = String(answer?.latest_short_sha || ''), name = String(answer?.latest_version || '');
    const found = answer?.available === true
        ? fmt('This check found update {version} but could not save it. The last saved check stays shown.',
            { version: name && sha ? `${name} (${sha})` : name || sha })
        : fmt('This check found no newer update but could not save it. The last saved check stays shown.');
    showToast(then ? `${found} ${then}` : found, 'warn', { ttl: 15000, translate: false });  // both sentences are said above, a commit and a task in them
}

// Arrival toast memory (owner 8.12): the builds this browser announced, one record in IndexedDB shared by its
// same-origin windows. A claim is one readwrite transaction on that record: its read, the decision, the toast and its
// write all happen in the read's success event, so the engine itself serializes two windows' claims and the later one
// reads the earlier one's commit. (A Web Lock around localStorage did not: WebKit let the second holder read the
// previous record after the first had written the new one, and two windows announced one build.) Where IndexedDB is
// missing, refused, or fails before a claim was decided, the window decides on its own memory alone: each build at most
// once in this page, no promise across windows or a reload. A write that fails after the toast showed leaves this
// page's memory to keep it from repeating; another window may then hear that build once more.
export const UPDATE_TOAST_DB = 'ouroboros.update-toast';
export const UPDATE_TOAST_STORE = 'arrivals';
export const UPDATE_TOAST_SEEN_KEY = 'ouroboros.update-toast-seen';
const SUPPORTED_CHANNELS = ['stable', 'qa', 'development'];
const NOTHING_SEEN = { seen: [], channels: {} };
const UPDATE_TOAST_SEEN_LIMIT = 32;

// The record is one object: `seen`, a bounded list of announced target SHAs, and `channels`, a constant-size map of each
// supported channel's last verified already-announced target so switching across channels after many Development builds
// never re-announces an unchanged target. A missing or foreign shape reads as nothing announced.
function readSeenRecord(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw) || !Array.isArray(raw.seen)
        || !raw.channels || typeof raw.channels !== 'object' || Array.isArray(raw.channels)) {
        return NOTHING_SEEN;
    }
    const channels = {};
    for (const name of SUPPORTED_CHANNELS) {
        if (typeof raw.channels[name] === 'string' && raw.channels[name]) channels[name] = raw.channels[name];
    }
    return { seen: raw.seen.filter((x) => typeof x === 'string' && x).slice(-UPDATE_TOAST_SEEN_LIMIT), channels };
}

const withSeen = (record, target, channel) => ({
    seen: [...record.seen.filter((x) => x !== target), target].slice(-UPDATE_TOAST_SEEN_LIMIT),
    channels: SUPPORTED_CHANNELS.includes(channel) ? { ...record.channels, [channel]: target } : record.channels,
});

// One connection a page, opened on the first claim (an idle view opens nothing). A refused or failed open answers null
// for the page's life: its windows' memory is then its own.
let connection = null, connectionFactory;
function openRecordStore() {
    const factory = globalThis.indexedDB;
    if (connection && connectionFactory === factory) return connection;
    connectionFactory = factory;
    const opened = new Promise((resolve) => {
        let request = null;
        try { request = factory?.open(UPDATE_TOAST_DB, 1) || null; } catch { request = null; }
        if (!request) return void resolve(null);
        request.onupgradeneeded = () => { request.result.createObjectStore(UPDATE_TOAST_STORE); };
        request.onsuccess = () => {
            const db = request.result;
            const drop = () => { if (connection === opened) connection = null; };
            db.onversionchange = () => { db.close(); drop(); };
            db.onclose = drop;
            resolve(db);
        };
        request.onerror = () => resolve(null);
    });
    connection = opened;
    return opened;
}

// Runs `decide(record)` exactly once: inside the record's readwrite transaction, synchronously in its read's success
// event, writing what it returns there; or, where the store cannot answer before it ran, on nothing shared (its return
// is then dropped). Nothing is retried: a failed write after `decide` leaves only what the page itself remembered.
function withRecord(decide) {
    let decided = false;
    const once = (record) => { if (decided) return null; decided = true; return decide(record); };
    const alone = () => void once(NOTHING_SEEN);
    openRecordStore().then((db) => {
        if (!db) return alone();
        try {
            const tx = db.transaction(UPDATE_TOAST_STORE, 'readwrite');
            tx.onabort = alone;
            const store = tx.objectStore(UPDATE_TOAST_STORE);
            const read = store.get(UPDATE_TOAST_SEEN_KEY);
            read.onsuccess = () => {
                const next = once(readSeenRecord(read.result));
                if (next) store.put(next, UPDATE_TOAST_SEEN_KEY);
            };
        } catch {
            connection = null;  // a closing connection: the next claim opens anew
            alone();
        }
    }, alone);
}

const documentVisible = () => {
    const d = globalThis.document;
    return !d || (d.hidden !== true && (typeof d.visibilityState !== 'string' || d.visibilityState === 'visible'));
};

let hearUpdatesPage = null;  // this window's announcement

/**
 * The Updates page's word that what it has on screen under either list may have changed (updates.js). `offer()` gives
 * null while away, otherwise the current paint's `{ target, channel }` of the enabled Update, or `{}` if there is none.
 * `measure()` checks whether Update is reachable where it stands; only an unannounced offer in a visible tab needs it.
 * `watch(sight)` observes what could show that offer; `watch(null)` ends the wait. Opening the page dismisses its arrival
 * toast. An offer seen here is announced; a build the page did not show is still due once the page is left.
 */
export function updatesPageShows(page) { hearUpdatesPage?.(page); }

/**
 * One-time per-build arrival announcement for one window. A hidden tab, or one whose page notice column waits under a
 * blocking surface, an open room sheet, or a retained overflowing notice (`toast.js`), mounts and claims nothing: it
 * keeps `toast.js`'s hold watch armed while deferred and re-evaluates on `visibilitychange` or `ouro:toast-held`. A build
 * is recorded when its toast visibly mounts, inside the record's transaction (`withRecord`), or when the open Updates page
 * shows its offer with nothing blocking the page (`yieldToPage`), never for being known or painted alone.
 */
export function createUpdateAnnouncement({ openUpdates, onRetireFocus } = {}) {
    // A queued transaction can read a full record from before this page showed a build. Keep the last shared
    // reading and the page's recent decisions separately bounded, so reading one cannot evict the other.
    const seenTargets = new Set();
    const seenChannels = new Map();
    let lastShared = NOTHING_SEEN;
    let updateToast = null, updateToastTarget = '', wantedTarget = '', claimingTarget = '';
    let wantedChannel = '', wantedHead = '', wantedRunning = '';
    let stopHoldWatch = null, disposed = false, associating = '';
    let updatesPage = null;

    const isLiveToast = (t) => Boolean(t?.isConnected && !t.classList?.contains?.('is-hiding'));
    const holdsFocus = (t) => isLiveToast(t) && Boolean(t?.contains?.(globalThis.document?.activeElement));
    // A toast whose control held the focus has gone: after the status that retired it is painted (this turn's own
    // render of the row), the keyboard reader lands on what survives, unless something else took the focus meanwhile.
    const retireFocus = () => {
        const land = () => {
            if (disposed) return;
            const active = globalThis.document?.activeElement;
            if (active && active !== globalThis.document?.body && active.isConnected !== false) return;
            onRetireFocus?.();
        };
        if (typeof queueMicrotask === 'function') queueMicrotask(land); else Promise.resolve().then(land);
    };
    const pageOffer = () => updatesPage?.offer();
    const canAnnounce = () => documentVisible() && !pageOffer() && !pageNoticesHeld();
    const releaseHoldWatch = () => { stopHoldWatch?.(); stopHoldWatch = null; };
    const clearUpdateToast = () => { updateToast?.dispose?.(); updateToast = null; updateToastTarget = ''; };
    const hasSeen = (sha) => Boolean(sha) && (seenTargets.has(sha) || lastShared.seen.includes(sha)
        || [...seenChannels.values()].includes(sha) || Object.values(lastShared.channels).includes(sha));
    const pageWaits = (target) => Boolean(target) && documentVisible() && !hasSeen(target);
    const tookRecord = (record) => {
        if (record === NOTHING_SEEN) return;
        lastShared = record;
        if (!pageWaits(pageOffer()?.target)) updatesPage?.watch(null);
    };
    const sameContext = (channel, head, running) => (!channel || !wantedChannel || channel === wantedChannel)
        && (!head || !wantedHead || head === wantedHead)
        && (!running || !wantedRunning || running === wantedRunning);

    function rememberLocal(sha, channel = '') {
        if (!sha) return;
        seenTargets.delete(sha);
        seenTargets.add(sha);
        while (seenTargets.size > UPDATE_TOAST_SEEN_LIMIT) seenTargets.delete(seenTargets.values().next().value);
        if (SUPPORTED_CHANNELS.includes(channel)) seenChannels.set(channel, sha);
    }
    function syncHoldWatch() {
        const pending = !disposed && documentVisible() && wantedTarget && !hasSeen(wantedTarget)
            && !(isLiveToast(updateToast) && updateToastTarget === wantedTarget) && !pageOffer();
        if (pending && pageNoticesHeld()) stopHoldWatch ??= watchPageNoticesHeld();
        else releaseHoldWatch();
        // A wait for room in the column (toast.js) is this arrival's alone: it ends once nothing is pending here.
        if (!pending) releasePendingArrival();
    }

    function showUpdateToast(target) {
        const active = isLiveToast(updateToast) ? globalThis.document?.activeElement : null;
        const focusRole = active && updateToast.contains?.(active)
            ? (active.classList?.contains?.('toast-action') ? '.toast-action'
                : active.classList?.contains?.('toast-dismiss') ? '.toast-dismiss' : '')
            : '';
        const prior = updateToast;
        const next = showToast('An update to Ouroboros is available', 'info', {
            ttl: 0, haptic: false, onlyIfVisible: true, replace: prior,
            action: { label: 'Update', run: () => openUpdates?.() },
        });
        if (!next) {
            if (prior && !isLiveToast(prior)) {
                updateToast = null;
                updateToastTarget = '';
                if (focusRole) retireFocus();
            }
            return false;
        }
        updateToast = next;
        updateToastTarget = target;
        if (prior && prior !== next && prior.isConnected) prior.dispose?.();
        if (focusRole) next.querySelector?.(focusRole)?.focus?.({ preventScroll: true });
        return true;
    }

    // A peer's claim of the build this window waited for retires its own toast of an older build: one live arrival a browser.
    function yieldToClaimed(target) {
        if (!updateToastTarget || updateToastTarget === target) return;
        retireUpdateToast();
    }

    // Retires this window's toast; a keyboard reader inside it lands on what survives (retireFocus).
    function retireUpdateToast() {
        const held = holdsFocus(updateToast);
        clearUpdateToast();
        if (held) retireFocus();
    }

    // A channel's association with a target this browser already announced, written inside the record's transaction on
    // its own read; dropped if this window was disposed or has moved to another target or channel by the time it runs.
    // This page's map changes only when the association was decided, so one dropped is asked again on a return.
    function associateChannel(target, channel) {
        if (!target || !SUPPORTED_CHANNELS.includes(channel)) return;
        const key = `${channel} ${target}`;
        // Already this page's last reading of the record, or that same association waits for its transaction: nothing
        // to start on every repeated read.
        if ((seenChannels.get(channel) ?? lastShared.channels[channel]) === target || associating === key) return;
        associating = key;
        withRecord((record) => {
            if (associating === key) associating = '';
            if (disposed || wantedTarget !== target || wantedChannel !== channel) return null;
            tookRecord(record);
            seenChannels.set(channel, target);
            return record.channels[channel] === target ? null
                : { seen: record.seen, channels: { ...record.channels, [channel]: target } };
        });
    }

    // Runs in the record's transaction (or on nothing shared, `withRecord`) and returns what to write. The channel is the
    // window's live one, never the one captured when the claim was asked for: the same build may have become wanted on
    // another channel meanwhile (its claim was not asked again).
    function claimAnnouncement(target, record) {
        const channel = wantedChannel;
        try {
            if (disposed || wantedTarget !== target) return null;
            tookRecord(record);
            if (hasSeen(target)) {
                yieldToClaimed(target);
                if (!SUPPORTED_CHANNELS.includes(channel)) return null;
                seenChannels.set(channel, target);
                return record.channels[channel] === target ? null
                    : { seen: record.seen, channels: { ...record.channels, [channel]: target } };
            }
            if (!canAnnounce() || !showUpdateToast(target)) return null;
            rememberLocal(target, channel);
            return withSeen(record, target, channel);
        } finally {
            if (claimingTarget === target) claimingTarget = '';
            syncHoldWatch();
        }
    }

    function sync(target, { unread = false, channel = '', head = '', running = '', attemptTarget = '' } = {}) {
        if (disposed) return;
        if (attemptTarget && updateToastTarget === attemptTarget) retireUpdateToast();
        // A failed read at the same checkout ends no offer. Its attempt record can still end its own pending build;
        // the other target and the checkout identity survive. An authoritative non-offer clears both regardless.
        if (!target && unread && sameContext(channel, head, running)) {
            if (attemptTarget && wantedTarget === attemptTarget) wantedTarget = '';
            return void syncHoldWatch();
        }
        [wantedTarget, wantedChannel, wantedHead, wantedRunning] = [target, channel, head, running];
        if (isLiveToast(updateToast) && updateToastTarget === target) {
            associateChannel(target, channel);
            return void syncHoldWatch();
        }
        if (hasSeen(target)) {
            associateChannel(target, channel);
            yieldToClaimed(target);
            return void syncHoldWatch();
        }
        if (!target) {
            retireUpdateToast();
            return void syncHoldWatch();
        }
        if (claimingTarget !== target && canAnnounce()) {
            claimingTarget = target;
            return void withRecord((record) => claimAnnouncement(target, record));
        }
        syncHoldWatch();
    }

    // The open page retires this window's toast at once (one already leaving keeps its motion). Its offer counts only where
    // it can be seen. A modal blocks Update without any hit test; we watch the modal itself, since closing it need not
    // release a notice column that also waits for room. A counted build is remembered at once, so a claim still waiting
    // for its transaction finds it even when the page is left first, and is recorded for other windows and a reload.
    function yieldToPage() {
        const shown = pageOffer();
        if (shown && isLiveToast(updateToast)) retireUpdateToast();
        const { target, channel } = shown || {};
        if (!pageWaits(target)) return void updatesPage?.watch(null);
        const covers = modalSurfaces(globalThis.document);
        const sight = covers.length ? { covers } : updatesPage.measure();
        if (!sight.visible) return void updatesPage.watch(sight);
        updatesPage.watch(null);
        rememberLocal(target, channel);
        withRecord((record) => withSeen(record, target, channel));
    }

    const onOpportunity = (event) => {
        if (disposed || event?.detail?.held === true) return;
        yieldToPage();
        if (wantedTarget) sync(wantedTarget, { channel: wantedChannel, head: wantedHead, running: wantedRunning });
        else if (stopHoldWatch) syncHoldWatch();
    };
    const onPage = (page) => {
        if (updatesPage !== page) updatesPage?.watch(null);
        updatesPage = page;
        onOpportunity();
    };
    hearUpdatesPage = onPage;
    globalThis.document?.addEventListener?.('visibilitychange', onOpportunity);
    globalThis.window?.addEventListener?.('ouro:toast-held', onOpportunity);

    return {
        sync,
        dispose() {
            disposed = true;
            wantedTarget = '';
            wantedChannel = '';
            wantedHead = '';
            wantedRunning = '';
            claimingTarget = '';
            releaseHoldWatch();
            releasePendingArrival();
            if (hearUpdatesPage === onPage) hearUpdatesPage = null;
            updatesPage?.watch(null);
            updatesPage = null;
            globalThis.document?.removeEventListener?.('visibilitychange', onOpportunity);
            globalThis.window?.removeEventListener?.('ouro:toast-held', onOpportunity);
            clearUpdateToast();
        },
    };
}
