// Living cards in the chat feed (docs/DESIGN.md "Living cards"; docs/CLIENT_CONTRACT.md §5 "Living cards"). A card
// row is built one way live (the `card` frame) and on replay (a `msg_type: "card"` history row): both carry only the
// card's identity `{card_id, kind, title, revision}` and its plain `fallback_text`. The body is read from
// `GET /api/cards/{id}` (cached by revision); while it loads, or when it cannot be read, the card shows the fallback
// text — never an empty box. A `card_state` frame re-reads a card whose revision grew and takes new presses in place.
//   components → card_components.js (presses go to the card's `card:` decisions);
//   widget     → the live skill's tab from `GET /api/widgets`, inline: declarative through the Widgets page's own
//                declarative host, module/iframe in a frame under the message's size policy; never registered on
//                the Widgets page, so leaving that page disposes nothing here: the feed disposes it with its row;
//   app        → card_frames.js, an opaque frame that cannot fetch or load; its submit fills the owner's draft.
// Frames mount lazily near the viewport, at most three live at once; a far one becomes a static face with Open. A
// running frame has Close; a closed card, and one whose last start the page did not outlive (the start ledger,
// holds.js), rests as its face until Open, on this device.
import { apiClient, apiFetch, fetchJson, withinRequestLifetime } from './api_client.js';
import { createCardPresses, mountCardComponents, setCardPinned } from './card_components.js';
import { isPlaceChange } from './contributions.js';
import { fmt, tx, withPassiveLookups } from './i18n.js';
import { createInlineFit, mountCardApp } from './card_frames.js';
import { getHolds, HELD_LINES, settleAfterFrameLoad, START_SETTLE_MS } from './holds.js';
import { failureValue } from './harness_presentation.js';
import { escapeHtmlText as escapeHtml } from './utils.js';
import { widgetCodeHoldKey } from './widget_card.js';
import { requestWidgetCards, widgetPublication } from './widget_list.js';
import { frameHeight, mountModuleWidget, mountRouteIframeWidget } from './widget_module.js';
import { endReplacedCardSession, mountDeclarativeWidget } from './widgets.js';

export const MAX_LIVE_CARD_FRAMES = 3;
const NEAR_MARGIN = '240px 0px';
// Quiet animation frames before viewport-driven face ↔ frame switches apply after a scroll: changing a card's height
// mid-scroll writes `scrollTop` (or clamps the feed at its edge), which cancels WebKit's animated scroll mid-flight.
const SCROLL_REST_FRAMES = 4;
const SCROLL_EVENTS = ['scroll', 'wheel', 'touchmove'];
const MAKE_SKILL = (title) => `Turn the card «${title}» into a skill so I can keep it on Widgets.`;

// Shared by every room on the page: a card's current body by id, an app's bytes by hash, the live widget list, and
// each card's press ledger (a row drawn again keeps the retry ids of presses still owed).
const bodies = new Map();
const appTexts = new Map();
const presses = new Map();
let widgetTabs = null;

// An answer whose JSON was cut is a failed read, never a card.
const fetchCardBody = (url) => withinRequestLifetime((signal) => fetchJson(url, { cache: 'no-store', signal }, { requireBody: true }));
const CARD_PATH = '/api/cards/';
const cardUrl = (cardId) => `${CARD_PATH}${encodeURIComponent(cardId)}`;
const cardOf = (url) => decodeURIComponent(url.slice(CARD_PATH.length));
// History names the saved text; a live publication carries the same words as its fallback.
export const cardPublicationWords = (msg) => String(msg.text ?? msg.fallback_text ?? '');
// A `card_state` can leave the declaration's revision as it was (a press recorded or read), so a body read before it
// is found by receipts: `signals` counts a card's frames, each once however many rooms hear it (`counted`: a room away
// hears it again on its return). Each dispatched GET has one stamp, shared by all readers joining it: the count at
// dispatch and any pin notice heard live after it (one kept for a return marks none: `lifecycle`). A queued reader
// has no snapshot for a notice to correct yet. `asked` is the read's place among all the page has sent, given at dispatch
// (a queued read's own is provisional): a room back from away knows by it an answer asked since (`unsure`), its own or
// one it joined, though the read that sent it was queued before that return.
const signals = new Map();
const counted = new WeakSet();
const stamps = new WeakMap();
let asks = 0;
const heard = (cardId) => signals.get(cardId) || 0;
const sentAt = (promise, cardId) => stamps.get(promise)?.signal ?? heard(cardId);
const sentBefore = (cardId, promise) => sentAt(promise, cardId) < heard(cardId);
// Anyone joins a body that arrived or is on its way, sent after the card's last receipt. One still queued is its
// queue's alone (`owner`): its room may hold it until it shows.
const joins = (cardId, held, revision, read) => held && !held.failed && held.revision >= revision
    && (held.owner ? held.owner === read : !sentBefore(cardId, held.promise));
// A row drawn now, or a room back from away, may have missed a replacement: its history row names the revision first
// published, so a body older than the card can look current. Only a GET an open room still waits for is safe to join
// (`awaited`, `load`): that room hears the next replacement and asks again. An arrived body, Share's GET and one whose
// room or row left are dropped instead.
const dropUnawaited = (cardId) => { if (!bodies.get(cardId)?.awaited?.()) bodies.delete(cardId); };
// A body asked for before the room came back confirms nothing there, whoever waits for it.
const dropAskedBefore = ({ id, returned }) => { if (!(stamps.get(bodies.get(id)?.promise)?.asked > returned)) bodies.delete(id); };

// A return, a reconnect or a long history page can ask for many bodies at once. A room sends at most two at a time,
// the latest asked first, and a body asked again before it was sent goes once: the browser keeps six HTTP/1.1
// connections to this host, and the history read that brings the room's new messages must not wait behind cards
// (each shows its words meanwhile). A body whose turn comes while its row cannot paint stays unsent, owed to the
// room's next ask (`wanted` false); a row gone ends it (`wanted` null, `drop`), so nothing waits on it. A read whose
// turn comes takes the body another reader has sent or received since; one it sends is cached for any room's queued
// read of the card.
export const MAX_CARD_READS = 2;
const RELEASED = Object.freeze({ name: 'AbortError', message: 'The card left the feed before its body was read.' });
function queueReads(read, wanted = () => true, max = MAX_CARD_READS) {
    // url -> [promise, settle, cached] of a read not yet sent, the latest asked last (`cached`: its readCardBody entry)
    const waiting = new Map();
    const owed = new Map();  // the same, kept unsent until it is asked again
    let active = 0;
    const send = (url, [, settle, cached]) => {
        active += 1;
        cached.owner = null;
        cached.asked = ++asks;
        cached.signal = heard(cardOf(url));
        settle(read(url).finally(() => { active -= 1; next(); }));
    };
    const end = (url) => {
        const entry = waiting.get(url) || owed.get(url);
        waiting.delete(url);
        owed.delete(url);
        return entry;
    };
    const next = () => {
        while (active < max && waiting.size) {
            const [url, entry] = [...waiting].at(-1);
            waiting.delete(url);
            const id = cardOf(url), held = bodies.get(id), cached = entry[2];
            if (held !== cached && joins(id, held, cached.revision)) {
                stamps.set(cached.promise, stamps.get(held.promise));
                entry[1](held.promise);
                continue;
            }
            const want = wanted(url);
            if (want) {
                bodies.set(id, cached);
                send(url, entry);
            } else if (want === false) owed.set(url, entry);
            else entry[1](Promise.reject(RELEASED));
        }
    };
    const ask = (url, cached) => {
        let entry = end(url), settle;
        if (!entry) entry = [new Promise((resolve) => { settle = resolve; }), settle];
        entry[2] = cached;
        // With a read free nothing waits, so the one asked now goes now.
        if (active < max) send(url, entry);
        else {
            cached.owner = ask;
            waiting.set(url, entry);
        }
        return entry[0];
    };
    ask.drop = (url) => {
        const entry = end(url);
        entry?.[1](Promise.reject(RELEASED));
        return Boolean(entry);
    };
    return ask;
}

/**
 * The current body of a card, read again only when `revision` is newer than the one held. A read still queued in a
 * room is that room's alone (`joins`); once sent, or arrived, it is every reader's (a new row's: `dropUnawaited`).
 */
export function readCardBody(cardId, revision = 0, read = fetchCardBody) {
    const held = bodies.get(cardId);
    if (joins(cardId, held, revision, read)) return held.promise;
    const cached = { revision, signal: heard(cardId), asked: ++asks };
    // A read that a newer one replaced while it was in flight leaves the newer entry alone. Once settled it is awaited by
    // no one: its place outlives it (`stamps`), and `awaited` would hold every row its return read for.
    const promise = cached.promise = read(cardUrl(cardId), cached).then((body) => {
        cached.awaited = null;
        if (bodies.get(cardId)?.promise === promise) bodies.set(cardId, { revision: Number(body?.revision) || revision, promise });
        return body;
    }, (error) => {
        cached.awaited = null;
        if (bodies.get(cardId)?.promise === promise) bodies.set(cardId, { revision, promise, failed: true });
        throw error;
    });
    stamps.set(promise, cached);
    bodies.set(cardId, cached);
    return promise;
}

/** An app card's HTML (`GET /api/cards/{id}/app`, the `app.url` of its body), read once per app bytes. */
export function readAppText(url, sha256) {
    if (!appTexts.has(sha256)) {
        appTexts.set(sha256, apiFetch(url, { cache: 'no-store' }).then((response) => {
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            return response.text();
        }).catch((error) => { appTexts.delete(sha256); throw error; }));
    }
    return appTexts.get(sha256);
}

function liveWidgetTabs() {
    if (widgetTabs) return widgetTabs;
    const list = widgetTabs = requestWidgetCards(apiClient, new AbortController()).then((data) => data.ui_tabs)
        .catch((error) => { if (widgetTabs === list) widgetTabs = null; throw error; });
    return list;
}

/** What a skill's widget card draws from; another value draws it again (the board's rule, widget_list.js). */
function chatWidgetSignature(tab) {
    return JSON.stringify([tab.revision, widgetPublication(tab), tab.render]);
}

const pressLedger = (cardId) => {
    if (!presses.has(cardId)) presses.set(cardId, createCardPresses({ cardId }));
    return presses.get(cardId);
};

/**
 * At most `max` live frames: `near(record, isNear)` follows the viewport (a frame that drifts far unmounts, a near
 * one mounts while there is room and `canStart(record)` allows it), `open(record)` mounts one at the owner's request
 * (the oldest other live frame makes room), `forget(record)` drops a released row, `fill()` looks again at the near
 * ones `canStart` held back.
 */
export function createFrameBudget({ max = MAX_LIVE_CARD_FRAMES, mount, unmount, canStart = () => true }) {
    const live = new Set();
    const nearby = new Set();
    const start = (record) => {
        if (live.has(record)) return;
        live.add(record);
        mount(record);
    };
    const stop = (record) => {
        if (!live.delete(record)) return;
        unmount(record);
    };
    const fill = () => {
        for (const record of nearby) if (live.size < max && canStart(record)) start(record);
    };
    return {
        fill,
        isNear: (record) => nearby.has(record),
        live: () => [...live],
        near(record, isNear) {
            if (isNear) nearby.add(record);
            else { nearby.delete(record); stop(record); }
            fill();
        },
        open(record) {
            if (!live.has(record) && live.size >= max) stop([...live].find((other) => !nearby.has(other)) || [...live][0]);
            start(record);
        },
        forget(record) { nearby.delete(record); stop(record); fill(); },
    };
}

const button = (label, data) => `<button type="button" class="btn btn-default btn-sm chat-card-action" ${data}>${escapeHtml(label)}</button>`;
const loading = () => tx('Loading the card…');
function say(node, text) {
    if (!node || node.textContent === text) return false;
    node.textContent = text;
    return true;
}

/**
 * One room's card rows. `frameNode(msg, node)` wraps a node in an Ouroboros bubble (sender, time, row address);
 * `decorate(bubble, msg, text, describe)` gives it Copy (the fallback text), Reply and Share, which reads the card as
 * `describe()` answers it now (`{id, revision, title, words, node}`, null once the row is released or drawn again);
 * `composer()` is the room's composer, whose
 * draft an app's submit and "Make it a skill" fill; `onDomWrite(write)` keeps the reading position; `visit()` captures
 * the room's visit (chat.js `captureCardVisit`): every body or widget read started outside a return paints only while
 * that visit lasts, history rows included; `holds` is the start ledger and `settleMs` its settle second (a test seam).
 */
export function createChatCards({ frameNode, decorate = () => {}, composer = () => null, onDomWrite = (write) => write(),
    visit = () => undefined, holds = getHolds(), settleMs = START_SETTLE_MS }) {
    const records = new Map();
    const byBubble = new WeakMap();
    const messageHandlers = new Set();
    const pendingBodies = new Set();
    const pendingWidgets = new Set();
    // A body's turn: sent while its row can paint; otherwise parked like a read that landed then, for the next ask.
    const readBody = queueReads(fetchCardBody, (url) => {
        const read = !destroyed && records.get(cardOf(url))?.read;
        if (!read) return null;
        if (!read.parked && read.current?.() !== false) return true;
        read.parked = true;
        return false;
    });
    let replay = null;
    let sweep = null;
    let destroyed = false;
    // The room knows of a newer body than the one drawn: nothing of the drawn one starts any more.
    const stale = (record) => record.revision > (Number(record.data?.revision) || 0);
    // Back from away, the room may have missed a replacement of any card it holds, so nothing starts, restarts or is
    // drawn from the body it had until a read asked since that return answers. What runs or is drawn stays meanwhile.
    const unsure = (record) => record.asked <= record.returned;
    // Its body is here and nothing of it shows yet: a widget waiting for its list, a frame still starting.
    const undrawn = ({ data, start, widgetSignature }) => data
        && (start === 'pending' || (data.kind === 'widget' && widgetSignature === undefined));
    // Its tab is being checked against the list (`checkWidget`). The tab it has may name an ended publication, whose
    // lease the core refuses, though the bytes are the same: no frame starts from it until the list answers or is lost.
    const relisting = (record) => Boolean(record.widgetRead);
    // The owner's Close is this card's; a start hold belongs to the code (an app's bytes, a skill widget's revision).
    const closeKey = (record) => `card:${record.id}`;
    const codeHold = (record) => (record.framedKind === 'app'
        ? { key: `app:${record.id}`, rev: String(record.data?.app?.sha256 || '') }
        : { key: widgetCodeHoldKey(record.widget?.tab), rev: String(record.widget?.tab.revision ?? '') });
    const heldReason = (record) => {
        if (holds.reason(closeKey(record)) === 'owner') return 'owner';
        const code = codeHold(record);
        return holds.reason(code.key, code.rev);
    };
    const budget = createFrameBudget({
        mount: (record) => startLive(record),
        unmount: (record) => { record.framed?.(); record.framed = null; showFace(record); write(() => paintActions(record)); },
        canStart: (record) => !stale(record) && !unsure(record) && !relisting(record) && !heldReason(record),
    });
    const startLive = (record) => { record.framed = startFrame(record); write(() => paintActions(record)); };
    const pendingNear = new Map();
    const openFrame = (record) => {
        // A card held after a start the page did not outlive starts without the state it saved: that may be the cause.
        const reason = heldReason(record);
        holds.release(closeKey(record));
        holds.release(codeHold(record).key);
        record.fresh = reason === 'start' || reason === 'all';
        const wasNear = pendingNear.get(record) === true;
        pendingNear.delete(record);
        budget.open(record);
        if (wasNear) budget.near(record, true);
    };
    // An Open that must wait asks for the card from the start and is kept for the draw that follows.
    const openLater = (record, press) => {
        if (unsure(record)) dropAskedBefore(record);
        startOver(record);
        record.press = { ...press, draw: record.draw + 1 };
        load(record, record.revision);
    };
    // Open pressed on an unconfirmed card, or while its tab is checked (`onClick`), counts once, when the answer first
    // draws the card and it is still in view (a list asked for again by then is waited for too): for the revision, the
    // widget's code and the visit it was pressed in, unless its copy was closed since. Another draw of the card (a read
    // that was lost, then Retry) is not the one it was pressed for.
    const near = (record, isNear) => {
        const { press } = record;
        record.press = null;
        if (press && isNear && !stale(record) && !unsure(record) && press.draw === record.draw
            && press.revision === record.data.revision && press.code === record.widgetSignature
            && press.current?.() !== false && heldReason(record) !== 'owner') {
            if (relisting(record)) { openLater(record, press); return; }
            openFrame(record);
        }
        // One whose check was lost is checked again as it comes into view: nothing else asks, and it may not start.
        const lost = isNear && !budget.isNear(record) && unsure(record) && !record.read && !sweep?.remaining.includes(record);
        budget.near(record, isNear);
        if (!lost) return;
        dropAskedBefore(record);
        load(record, record.revision, { quiet: true });
    };
    let scrollRoot = null;
    let scrolling = false;
    let lastScrollTop = 0;
    let restFrames = 0;
    let restRaf = 0;
    const flushNear = () => {
        const queued = [...pendingNear.entries()];
        pendingNear.clear();
        for (const [record, isNear] of queued) {
            if (record.framedKind && records.get(record.id) === record) near(record, isNear);
        }
        if (scrollRoot) lastScrollTop = scrollRoot.scrollTop || 0;
    };
    const restTick = () => {
        restRaf = 0;
        if (destroyed) return;
        const top = scrollRoot?.scrollTop || 0;
        if (top !== lastScrollTop) { lastScrollTop = top; restFrames = 0; }
        else restFrames += 1;
        if (restFrames < SCROLL_REST_FRAMES) { restRaf = requestAnimationFrame(restTick); return; }
        scrolling = false;
        if (pendingNear.size) flushNear();
        budget.fill();
    };
    // Only noted here: the place is read on the frame (restTick), once however many scroll events the engine sends it,
    // and no layout is read inside a scroll event (a read there would lay the page out again at each of them).
    const noteScroll = () => {
        if (destroyed || typeof requestAnimationFrame !== 'function') return;
        scrolling = true;
        restFrames = 0;
        if (!restRaf) restRaf = requestAnimationFrame(restTick);
    };
    const unbindScrollRoot = () => {
        if (!scrollRoot) return;
        for (const type of SCROLL_EVENTS) scrollRoot.removeEventListener(type, noteScroll);
        scrollRoot = null;
    };
    const bindScrollRoot = (bubble) => {
        const root = bubble?.parentElement;
        if (!root || root === scrollRoot) return;
        unbindScrollRoot();
        scrollRoot = root;
        lastScrollTop = root.scrollTop || 0;
        for (const type of SCROLL_EVENTS) root.addEventListener(type, noteScroll, { passive: true });
    };
    const observeBubble = (bubble) => { if (!observer) return; bindScrollRoot(bubble); observer.observe(bubble); };
    const observer = typeof IntersectionObserver === 'function'
        ? new IntersectionObserver((entries) => entries.forEach((entry) => {
            const record = byBubble.get(entry.target);
            if (!record?.framedKind || records.get(record.id) !== record) return;
            bindScrollRoot(record.bubble);
            if (scrollRoot && (scrollRoot.scrollTop || 0) !== lastScrollTop) noteScroll();
            if (scrolling) pendingNear.set(record, entry.isIntersecting);
            else near(record, entry.isIntersecting);
        }), { rootMargin: NEAR_MARGIN })
        : null;

    // Every change to a card's height goes through the room's viewport write, so a room reading its newest message
    // keeps following it (a late growth outside it would leave that message under the composer).
    const write = (fn) => (destroyed ? undefined : onDomWrite(fn));
    const insertLine = (line) => {
        const room = composer();
        if (!room?.input) return false;
        const at = room.input.selectionStart ?? room.input.value.length;
        const before = room.input.value.slice(0, at);
        room.insertAtCursor(`${before && !before.endsWith('\n') ? '\n' : ''}${line}`);
        return true;
    };
    // `text` is the words, or a function that says them again: another interface language repaints a mounted card.
    const words = (text) => (typeof text === 'function' ? text() : text);
    const setStatus = (record, text, tone = 'muted', retry = false) => {
        record.statusText = text;
        const line = words(text);
        record.status.hidden = !line && !retry;
        say(record.statusWords, retry && line ? `${line} ` : line);
        record.status.dataset.tone = tone;
        const action = record.status.querySelector('[data-card-retry]');
        if (!retry) action?.remove();
        else if (!action) record.status.insertAdjacentHTML('beforeend', button(tx('Retry'), 'data-card-retry'));
    };
    const showFallback = (record, note = '', tone = 'muted', retry = false) => write(() => {
        record.body.innerHTML = `<p class="chat-card-fallback">${escapeHtml(record.fallback)}</p>`;
        setStatus(record, note, tone, retry);
    });
    // Every disposal starts a new draw: a draw still resolving (the widget list, a widget's first paint) finds its
    // generation passed and mounts nothing, so overlapping draws never both mount and a later draw always wins.
    const disposeBody = (record) => {
        record.draw += 1;
        record.widgetRead = null;
        pendingWidgets.delete(record);
        pendingNear.delete(record);
        observer?.unobserve(record.bubble);
        record.mounted?.dispose?.();
        record.mounted = null;
        record.fit?.dispose();
        record.fit = null;
        if (record.framedKind) budget.forget(record);
        // Expand went with the size policy of the body that is gone: what comes next shows it again if it needs it.
        if (!record.toggle.hidden) write(() => { record.toggle.hidden = true; });
        record.framedKind = '';
        record.widget = null;
        record.widgetSignature = undefined;  // null is a list without the tab: not the same as nothing drawn
    };

    // The card is asked for from the start: its words and loading, no body.
    const startOver = (record) => {
        record.data = null;
        disposeBody(record);
        showFallback(record, loading);
    };

    // The foot: "Ouroboros made this", then what the owner can do with it — keep a component card on Widgets (and
    // take it off again), or ask Ouroboros to make an app into a skill. A widget card is a skill's: nothing to keep.
    const keepFailure = ({ pinned, error }) => pinned ? fmt('Not kept: {error}', { error }) : fmt('Not removed: {error}', { error });
    function paintActions(record, justPinned = false) {
        const body = record.data;
        record.pinFailure = null;
        let html = '';
        if (body?.kind === 'components') {
            html = body.pinned
                ? `<span class="ui-status" data-card-kept data-tone="ok">${escapeHtml(tx('Kept on Widgets'))}</span> ${justPinned
                    ? button(tx('Undo'), 'data-card-unpin data-card-undo') : button(tx('Remove'), 'data-card-unpin')}`
                : button(tx('Keep on Widgets'), 'data-card-pin');
        } else if (body?.kind === 'app') html = button(tx('Make it a skill'), 'data-card-make-skill');
        if (record.framed) html = `${html} ${button(tx('Close'), 'data-card-close')}`.trim();
        record.actions.innerHTML = html;
    }

    async function setPinned(record, pinned) {
        record.actions.querySelectorAll('button').forEach((node) => { node.disabled = true; });
        const result = await setCardPinned(record.id, pinned);
        if (destroyed || records.get(record.id) !== record) return;
        if (result.ok && record.data) record.data = { ...record.data, pinned };
        write(() => {
            paintActions(record, pinned && result.ok);
            if (!result.ok) {
                record.pinFailure = { pinned, error: result.error };
                record.actions.insertAdjacentHTML('afterbegin', `<span class="ui-status" data-card-pin-error data-tone="danger">${escapeHtml(keepFailure(record.pinFailure))}</span> `);
            }
        });
    }

    function showFace(record) {
        const line = HELD_LINES[heldReason(record)] || '';
        write(() => {
            record.body.innerHTML = `<div class="chat-card-face"><p class="chat-card-fallback">${escapeHtml(record.fallback)}</p>${button(tx('Open'), 'data-card-open')}</div>`;
            record.toggle.hidden = true;
            setStatus(record, () => tx(line));
        });
    }

    // One live frame (an app, or a framed widget): mounts into the body and returns its disposer.
    function startFrame(record) {
        // The host reserves the frame's height from the start, so the frame arriving later moves nothing.
        const host = document.createElement('div');
        host.className = 'chat-card-frame-host';
        const controller = new AbortController();
        let sizing = null;
        write(() => { record.body.replaceChildren(host); setStatus(record, ''); sizing = createInlineFit(host, record.toggle); });
        // This frame's own size policy and fault line. A stopped frame reaches neither the frame that replaced it nor
        // the shared Expand: a module widget answers until its ordered stop ends, and a mount can resolve late.
        const untilStopped = (fn) => (value) => { if (!controller.signal.aborted) fn(value); };
        const fit = { fit: untilStopped((height) => write(() => sizing.fit(height))), dispose: () => sizing?.dispose() };
        record.fit = fit;
        let dispose = null;
        // The ledger entry stands before the frame's first byte runs; the frame's load and one host second clear it.
        const code = codeHold(record);
        const settle = holds.starting(code.key, code.rev);
        let cancelSettle = () => {};
        record.start = 'pending';  // no frame yet: its lease, text or page is on its way ('failed' once that was lost)
        const done = (fn) => {
            if (controller.signal.aborted) { fn?.(); return; }
            record.start = '';
            dispose = fn;
            cancelSettle = settleAfterFrameLoad(host, settle, { delay: settleMs });
        };
        const fail = (text) => {
            settle();
            if (controller.signal.aborted) return;
            record.start = 'failed';
            showFallback(record, text, 'danger', true);
        };
        const fault = untilStopped((text) => write(() => setStatus(record, text, 'danger')));
        const body = record.data;
        const fresh = record.fresh === true;
        record.fresh = false;
        if (record.framedKind === 'app') {
            readAppText(body.app.url, body.app.sha256).then((html) => done(write(() => mountCardApp(host, {
                cardId: record.id, title: body.title, sha256: body.app.sha256, html, fit, fresh, onFault: fault,
                onSubmit: (line) => insertLine(line),
                onLeave: () => {
                    pendingNear.delete(record);
                    budget.forget(record);
                    write(() => setStatus(record, () => tx('The app tried to open a page and was stopped.'), 'danger'));
                },
            }))), (error) => fail(() => fmt('The app could not be read: {error}', { error: error.message || error })));
        } else {
            const { tab, ref } = record.widget;
            const hooks = { fit: fit.fit, fault, ...(Object.hasOwn(ref, 'input') ? { input: ref.input } : {}) };
            Promise.resolve().then(() => (tab.render.kind === 'module'
                ? mountModuleWidget(host, tab, tab.render, controller.signal, messageHandlers, hooks)
                : mountRouteIframeWidget(host, tab, tab.render, controller.signal, hooks, messageHandlers))).then((fn) => {
                if (tab.render.kind !== 'module') {
                    host.querySelector('iframe')?.style.removeProperty('--widget-frame-height');
                    fit.fit(frameHeight(tab.render));
                }
                done(fn);
            }, (error) => fail(() => fmt('The widget could not start: {error}', { error: error.message || error })));
        }
        return () => {
            controller.abort();
            record.start = '';
            cancelSettle();
            settle();
            const stopping = dispose?.();
            if (stopping?.then) stopping.catch(() => {});
            fit.dispose();
            if (record.fit === fit) record.fit = null;
        };
    }

    // A near card that had to wait starts now, or once the feed rests (`restTick`).
    const startWaiting = () => { if (!scrolling) budget.fill(); };

    // A check of a card still `unsure` is owed until its answer (`load`): the tab it finds would draw the old body. One
    // that is `early` looks at the list before that, so the frame of a skill turned off goes whatever becomes of the
    // card's read: once a quiet check was lost, on a skill's event, and when an interrupted check goes on. `why` lasts
    // until the check is done, over visits: an 'event' that finds a new tab asks for the card too ('changed'), and
    // losing that answer ends the frame of the old code.
    function checkWidget(record, current, draw = false, why = '', early = false) {
        const prior = record.widgetRead;
        draw ||= prior?.draw === true;
        why ||= prior?.why || '';
        const owed = current?.() === false || (unsure(record) && !early);
        const read = { list: owed ? null : liveWidgetTabs(), current, draw, why };
        if (!prior?.parked && prior?.list === read.list && prior.current === current && prior.draw === draw) return;
        record.widgetRead = read;
        pendingWidgets.add(record);
        if (!read.list) return;
        const finish = (retry) => {
            if (destroyed || record.widgetRead !== read) return false;
            if (current?.() === false) { read.parked = true; return false; }
            if (retry || (unsure(record) && !early)) { checkWidget(record, current, draw, why, early); return false; }
            record.widgetRead = null;
            pendingWidgets.delete(record);
            return true;
        };
        read.list.then((tabs) => {
            if (!finish(widgetTabs !== read.list)) return;
            const ref = record.data?.widget;
            const tab = tabs.find((item) => item.skill === ref?.skill && item.tab_id === ref?.tab_id && !item.pinned_card) || null;
            // A replaced card draws from its new body, still on its way; what runs of the old one goes with its skill.
            if (stale(record)) {
                if (!tab && record.widgetSignature) startOver(record);
                return;
            }
            const signature = tab ? chatWidgetSignature(tab) : null;
            if (!draw && signature === record.widgetSignature) {
                if (!tab || !record.widget) return;
                // What runs stays; its next start names the publication listed now, which its signature may leave out. A
                // start on its way from an ended one is made again, once its card is confirmed; a lost one waits for Retry.
                const restart = record.framed && record.start === 'pending' && tab.generation !== record.widget.tab.generation;
                if (restart && unsure(record)) { checkWidget(record, current); return; }
                record.widget.tab = tab;
                if (restart) { record.framed(); startLive(record); }
                return;
            }
            if (tab && unsure(record)) {
                checkWidget(record, current, draw, why && 'changed');
                if (!why) return;
                dropAskedBefore(record);
                load(record, record.revision);
                return;
            }
            if (!draw) {
                disposeBody(record);
                write(() => paintActions(record));
            }
            record.widgetSignature = signature;
            mountWidget(record, ref, tab);
        }, (error) => {
            if (!finish(widgetTabs && widgetTabs !== read.list) || stale(record)) return;
            if (unsure(record)) { checkWidget(record, current, draw, why); return; }
            if (!draw) return;
            console.warn('widget list read failed', error);
            showFallback(record, () => fmt('The widget list could not be read. {error}', { error: failureValue(error) }), 'danger', true);
        }).then(startWaiting);
    }

    async function mountWidget(record, ref, tab) {
        const draw = record.draw;
        const sameDraw = () => !destroyed && records.get(record.id) === record && record.draw === draw;
        if (!tab) { showFallback(record, () => tx('This skill is off.')); return; }
        if (tab.render?.kind === 'declarative') {
            // Under the message's size policy like a frame: the content is measured, its box is capped (fading where it
            // is cut), Expand lifts the cap. The declarative host paints its first frame synchronously: inside this write.
            const host = document.createElement('div');
            host.className = 'chat-card-widget';
            const content = document.createElement('div');
            host.append(content);
            let inline = null;
            const mounting = write(() => {
                record.body.replaceChildren(host);
                setStatus(record, '');
                inline = createInlineFit(host, record.toggle, { fade: true, region: record.title ? `${record.title} content` : 'Card content' });
                return mountDeclarativeWidget(content, { ...tab, key: closeKey(record) }, tab.render,
                    { input: ref.input, card: { skill: ref.skill, tab_id: ref.tab_id, revision: Number(record.data.revision) || 0 } });
            });
            const resized = typeof ResizeObserver === 'function' ? new ResizeObserver(() => record.fit?.fit(content.offsetHeight)) : null;
            record.fit = {
                fit: (height) => write(() => inline.fit(height)),
                dispose: () => { resized?.disconnect(); inline.dispose(); },
            };
            resized?.observe(content);
            record.fit.fit(content.offsetHeight);
            const dispose = await mounting;
            if (!sameDraw()) dispose?.();
            else record.mounted = { dispose };
            return;
        }
        if (!['module', 'iframe'].includes(tab.render?.kind)) { showFallback(record, () => tx('This widget cannot be shown in a message.')); return; }
        record.framedKind = 'widget';
        record.widget = { tab, ref };  // the tab is the list's, shared by every card that names it; the input is this card's
        // The frame replaces the form even when it is out of view or waiting for a slot.
        endReplacedCardSession({ key: closeKey(record) }, ref, Number(record.data.revision) || 0, true);
        showFace(record);
        observeBubble(record.bubble);
    }

    function drawBody(record, current) {
        const body = record.data;
        disposeBody(record);
        write(() => paintActions(record));
        if (body.kind === 'components') {
            write(() => {
                const host = document.createElement('div');
                host.className = 'chat-card-components';
                record.body.replaceChildren(host);
                setStatus(record, '');
                record.mounted = mountCardComponents(host, body, { presses: pressLedger(record.id), write, onStale: (revision) => load(record, revision) });
            });
        } else if (body.kind === 'widget') {
            showFallback(record, loading);
            checkWidget(record, current, true);
        } else if (body.kind === 'app' && body.app?.url) {
            record.framedKind = 'app';
            showFace(record);
            observeBubble(record.bubble);
        } else {
            showFallback(record, () => tx('This card cannot be shown here.'));
        }
    }

    // Copy, Share and the card's face follow the current body. Reply still names the original publication.
    function retitle(record, body) {
        const title = String(body?.title ?? record.title);
        const fallback = String(body?.fallback_text ?? record.fallback);
        if (title === record.title && fallback === record.fallback) return;
        record.title = title;
        record.fallback = fallback;
        write(() => {
            record.heading.textContent = title;
            record.node.setAttribute('aria-label', title || tx('Card'));
            record.bubble.dataset.rowWords = fallback;
        });
    }

    // `quiet`: a re-read that fails keeps the body already drawn (a reconnect's check is not the card failing).
    // A read started during a return or its sweep belongs to it (`batch`): one it sends is fresh, so the sweep neither
    // sends it again nor replaces it; one that joins another reader's GET the sweep's check follows (`refresh`).
    function load(record, revision, { quiet = false, current = replay ? replay.current : visit(), batch = replay || sweep } = {}) {
        const previous = record.read;
        // A parked body is owed, never joined: the next ask for its card (a show, an open, a frame) reads again.
        if (previous?.parked && bodies.get(record.id)?.promise === previous.promise) bodies.delete(record.id);
        const held = bodies.get(record.id);
        // Joining its own read does not replace its right to paint, even sent before a receipt: finishRead reads again
        // once it lands. A return that retires the old read does so in recover.
        if (previous && held?.promise === previous.promise && !held.failed && held.revision >= revision) return previous.done;
        const promise = readCardBody(record.id, revision, readBody);
        const read = record.read = { promise, current, quiet, batch };
        if (held?.promise !== promise) {
            batch?.fresh.add(record);
            bodies.get(record.id).awaited = () => !destroyed && records.get(record.id)?.read === read && current?.() !== false;
        }
        pendingBodies.add(record);
        const finishRead = () => {
            if (destroyed || records.get(record.id) !== record || record.read !== read) return false;
            // A visit that ended, or cannot paint yet, parks the read: it stays owed until its card is asked for again.
            if (current?.() === false) { read.parked = true; return false; }
            record.read = null;
            pendingBodies.delete(record);
            if (!read.parked && !sentBefore(record.id, promise)) return true;
            // A receipt arrived after this GET was sent (its own, or one it joined, as Share's), or a return's pin notice
            // parked it (`lifecycle`): rather than draw its older snapshot, take a read sent since (Share's, another
            // room's) or send one.
            return load(record, record.revision, { quiet, current, batch });
        };
        read.done = promise.then((body) => {
            const finished = finishRead();
            if (finished !== true) return finished;
            // An earlier read never draws a body older than the revision the feed already knows.
            const loadedRevision = Number(body.revision) || 0;
            if (loadedRevision < record.revision) return;
            record.revision = loadedRevision;
            endReplacedCardSession({ key: closeKey(record) }, body.widget, loadedRevision);
            retitle(record, body);
            // A pin notice heard while this body was out is newer than the body (another window's Keep or Remove).
            // The room draws the notice; the shared body it outranks goes, as a notice drops a drawn one (`lifecycle`).
            const stamp = stamps.get(promise);
            if (stamp.pinned !== undefined && body.kind === 'components' && body.pinned !== stamp.pinned) {
                body = { ...body, pinned: stamp.pinned };
                if (stamps.get(bodies.get(record.id)?.promise) === stamp) bodies.delete(record.id);
            }
            const sameBody = record.data && record.data.revision === body.revision && record.data.kind === body.kind;
            const updateComponents = body.kind === 'components' && record.data?.kind === 'components' && record.mounted;
            record.data = body;
            record.asked = stamp.asked;
            // Only the component host can reconcile an actual new declaration and its live drafts. Frames still remount.
            if (updateComponents || (sameBody && body.kind !== 'components')) {
                write(() => {
                    paintActions(record);
                    if (updateComponents) {
                        setStatus(record, '');
                        record.mounted.update(body);
                    }
                });
                // What waited for this answer: the widget's list check, then a start.
                if (pendingWidgets.has(record)) checkWidget(record, current);
                else startWaiting();
            } else drawBody(record, current);
        }, (error) => {
            const finished = finishRead();
            if (finished !== true) return finished;
            // A quiet check keeps the current body; the read of a newer one is no check, whoever asked last, nor is one
            // that a widget waits for to be drawn at all, or from its skill's new code.
            if (quiet && record.data && !stale(record) && !(unsure(record) && (undrawn(record) || record.widgetRead?.why === 'changed'))) {
                if (pendingWidgets.has(record)) checkWidget(record, current, false, '', true);
                return;
            }
            const drop = () => {
                record.data = null;
                disposeBody(record);
                write(() => paintActions(record));
            };
            if (error?.status === 404) {
                drop();
                showFallback(record, () => tx('This card is no longer available.'));
            } else if (record.data?.kind === 'components' && record.mounted) {
                // A failed read did not replace the declaration. Its drafts stay until a new body arrives.
                write(() => setStatus(record, () => fmt('The card could not be loaded. {error}', { error: failureValue(error) }), 'danger', true));
            }
            // The shared failure words (U131); the raw text is the log's.
            else {
                console.warn('card read failed', error);
                drop();
                showFallback(record, () => fmt('The card could not be loaded. {error}', { error: failureValue(error) }), 'danger', true);
            }
        });
        return read.done;
    }

    function onClick(record, event) {
        const target = event.target.closest?.('button');
        if (!target || target.disabled) return;
        if (target.hasAttribute('data-card-retry')) {
            bodies.delete(record.id);
            widgetTabs = null;
            if (record.data?.kind === 'components' && record.mounted) {
                write(() => setStatus(record, loading));
            } else startOver(record);
            load(record, record.revision);
        } else if (target.hasAttribute('data-card-open') && (stale(record) || unsure(record) || relisting(record))) {
            holds.release(closeKey(record));  // the card's own; the hold on the old body's code is not this press's
            // A replaced card was not the one pressed; one that is confirmed as it was opens on this press (`near`).
            openLater(record, { revision: record.data?.revision, code: record.widgetSignature, current: visit() });
        } else if (target.hasAttribute('data-card-open')) openFrame(record);
        else if (target.hasAttribute('data-card-close')) {
            pendingNear.delete(record);
            holds.stop(closeKey(record));
            budget.forget(record);
        } else if (target.hasAttribute('data-card-pin')) setPinned(record, true);
        else if (target.hasAttribute('data-card-unpin')) setPinned(record, false);
        else if (target.hasAttribute('data-card-make-skill')) insertLine(MAKE_SKILL(record.title));
    }

    /** The bubble for a card row (live frame or history row), or null without a card id. */
    function buildCard(msg) {
        const card = msg?.card || {};
        const id = String(card.card_id || '');
        if (destroyed || !id) return null;
        const title = String(card.title || '');
        const fallback = cardPublicationWords(msg);
        const node = document.createElement('section');
        node.className = 'chat-card';
        node.dataset.cardId = id;
        node.dataset.cardKind = String(card.kind || '');
        node.setAttribute('aria-label', title || tx('Card'));
        node.innerHTML = `<div class="chat-card-title" role="heading" aria-level="3">${escapeHtml(title)}</div>
            <div class="chat-card-body" data-card-body><p class="chat-card-fallback">${escapeHtml(fallback)}</p></div>
            <div class="chat-card-status ui-status" data-tone="muted" role="status" aria-live="polite"><span data-card-status-words>${escapeHtml(loading())}</span></div>
            <button type="button" class="btn btn-ghost btn-sm chat-card-expand" aria-expanded="false" hidden>${escapeHtml(tx('Expand'))}</button>
            <div class="chat-card-foot"><span class="chat-card-made">${escapeHtml(tx('Ouroboros made this'))}</span><span class="chat-card-actions" data-card-actions></span></div>`;
        const bubble = frameNode(msg, node);
        bubble.classList.add('chat-card-bubble');
        bubble.dataset.cardId = id;
        // A card shown before its row was written takes the address its receipt names in place (chat_row_receipts.js).
        if (typeof msg.pending_row === 'string') bubble.dataset.pendingRow = msg.pending_row;
        bubble.dataset.rowWords = bubble.dataset.publicationWords = fallback;
        const prior = records.get(id);
        if (prior) release(prior.bubble);
        const record = {
            id, title, fallback, node, bubble, revision: Number(card.revision) || 0, heading: node.querySelector('.chat-card-title'),
            body: node.querySelector('[data-card-body]'), status: node.querySelector('.chat-card-status'), statusWords: node.querySelector('[data-card-status-words]'),
            toggle: node.querySelector('.chat-card-expand'), actions: node.querySelector('[data-card-actions]'),
            data: null, mounted: null, framed: null, framedKind: '', start: '', fit: null, widget: null, draw: 0, press: null,
            asked: 0, returned: -1,  // the place (`asks`) of the read its body came by, and of the room's last return
            statusText: loading, pinFailure: null,
        };
        node.addEventListener('click', (event) => onClick(record, event));
        records.set(id, record);
        byBubble.set(bubble, record);
        const describe = () => (!destroyed && records.get(id) === record
            ? { id, revision: record.revision, title: record.title, words: record.fallback, node: record.body } : null);
        decorate(bubble, msg, fallback, describe);
        dropUnawaited(id);
        load(record, record.revision);
        return bubble;
    }

    /** A `card_state` frame: a newer revision is read again; recorded presses update the drawn card in place. */
    function applyCardState(msg) {
        const record = records.get(String(msg?.card?.card_id || ''));
        if (!record) return false;
        const revision = Number(msg.card.revision) || 0;
        if (revision && revision < record.revision) return true;
        if (!counted.has(msg)) {
            counted.add(msg);
            signals.set(record.id, heard(record.id) + 1);
        }
        record.revision = Math.max(record.revision, revision);
        // A frame that runs stays until the new body is here. One still starting would show the old body only now, and
        // one that failed keeps nothing.
        if (record.start && stale(record)) {
            budget.forget(record);
            showFallback(record, loading);
        }
        if (!record.data || revision > record.data.revision) {
            load(record, record.revision);
            return true;
        }
        // The press is drawn in place. The shared cache keeps only bodies the host sent: no read (a queued or returning
        // check, another room's, Share's) takes this room's copy for the card's current body.
        record.data = { ...record.data, submissions_summary: msg.submissions_summary || [] };
        write(() => record.mounted?.update?.(record.data));
        return true;
    }

    /** `extension_lifecycle`: a kept card's pin, or a skill's widget that changed or left (a place notice is neither). */
    function lifecycle(msg) {
        if (isPlaceChange(msg)) return;
        if (msg?.skill === '_cards') {
            const id = String(msg.data?.card_id || ''), record = records.get(id), read = record?.read;
            const pinned = msg.action === 'card_pinned';
            if (!replay) {
                // Heard live, the notice is newer than every GET already sent: the one this room reads, and the one it
                // may be about to join (e.g. Share's).
                for (const request of [read, bodies.get(id)]) {
                    const stamp = stamps.get(request?.promise);
                    if (stamp && !stamp.owner) stamp.pinned = pinned;
                }
            } else if (!replay.fresh.has(record)) {
                // Kept for this return, it is older than every GET the return sends: the host's answer stands there. One
                // sent before the return may be older or newer, so nobody joins it now and this room asks again
                // (`recover`). A read still queued is sent later anyway.
                bodies.delete(id);
                if (read && !stamps.get(read.promise).owner) read.parked = true;
            }
            // The echo of this room's own Keep / Undo changes nothing; another window's does.
            if (record?.data?.kind === 'components' && record.data.pinned !== pinned) {
                record.data = { ...record.data, pinned };
                bodies.delete(record.id);
                write(() => paintActions(record, false));
            }
            return;
        }
        widgetTabs = null;
        if (replay) replay.widgetsChanged = 'event';
        else checkWidgets(visit());
    }

    // An event is followed at once, heard live or kept for a show. A return that checks its cards reads them first.
    function checkWidgets(current, { widgetsChanged, needsRefresh = false } = { widgetsChanged: 'event' }) {
        const event = widgetsChanged === 'event';
        for (const record of records.values()) if (record.data?.kind === 'widget') checkWidget(record, current, false, event ? 'event' : '', event && !needsRefresh);
    }

    // Another interface language: a mounted card says its host words again in place. Its frame and the
    // widget's own state are untouched, and a resay reports no missing entry.
    const resay = () => write(() => withPassiveLookups(() => {
        let changed = false;
        for (const record of records.values()) {
            const { node, toggle } = record;
            for (const [selector, english] of [['.chat-card-made', 'Ouroboros made this'], ['[data-card-open]', 'Open'],
                ['[data-card-retry]', 'Retry'], ['[data-card-kept]', 'Kept on Widgets'], ['[data-card-pin]', 'Keep on Widgets'],
                ['[data-card-unpin]', node.querySelector('[data-card-undo]') ? 'Undo' : 'Remove'],
                ['[data-card-make-skill]', 'Make it a skill'], ['[data-card-close]', 'Close']]) {
                changed = say(node.querySelector(selector), tx(english)) || changed;
            }
            changed = say(toggle, tx(toggle.getAttribute('aria-expanded') === 'true' ? 'Collapse' : 'Expand')) || changed;
            const line = words(record.statusText);
            changed = say(record.statusWords, line && record.status.querySelector('[data-card-retry]') ? `${line} ` : line) || changed;
            if (record.pinFailure) changed = say(node.querySelector('[data-card-pin-error]'), keepFailure(record.pinFailure)) || changed;
            const label = record.title || tx('Card');
            if (node.getAttribute('aria-label') !== label) { node.setAttribute('aria-label', label); changed = true; }
        }
        return changed;
    }));
    const languageWindow = typeof globalThis.window?.addEventListener === 'function' ? globalThis.window : null;
    languageWindow?.addEventListener('ouro:language-changed', resay);

    // Missing same-revision presses are a quiet check. Let the caller begin returning the room first, then
    // issue one card read at a time. A plain show can resume the unstarted part of an earlier sweep.
    function refresh(current, batch) {
        const remaining = batch.needsRefresh ? [...records.values()] : sweep?.remaining;
        if (!remaining?.length) return;
        const run = sweep = { remaining, current, fresh: batch.fresh };
        queueMicrotask(async () => {
            while (remaining.length) {
                if (destroyed || sweep !== run || current?.() === false) return;
                // Cards near the view go first: a face there waits for its check to start (`unsure`).
                const near = remaining.findLast(budget.isNear);
                if (near) remaining.push(...remaining.splice(remaining.indexOf(near), 1));
                const record = remaining.at(-1), read = record.read;
                if (records.get(record.id) !== record || batch.fresh.has(record)) { remaining.pop(); continue; }
                // A read this return took from another reader (a Project's, sent after the receipt it replayed) draws
                // first; the quiet check follows it. One asked before the return is replaced; one another room has sent
                // since is taken.
                if (read?.batch?.fresh === batch.fresh && !read.parked) { await read.done; continue; }
                remaining.pop();
                dropAskedBefore(record);
                await load(record, record.revision, { quiet: true, current });
            }
            if (sweep === run) sweep = null;
        });
    }

    // A read is owed as soon as it starts. A second show can therefore replace the first visit's read even if
    // its response has yet to arrive, and asks again for one that arrived while its visit could not paint (parked).
    // An uneventful show looks only at work already in flight or interrupted.
    function recover(current, batch) {
        if (destroyed || current?.() === false) return;
        const interrupted = [...pendingWidgets].filter(({ widgetRead: read }) => !read.list || read.parked || read.current?.() === false);
        if (widgetTabs && interrupted.some((record) => record.widgetRead.list === widgetTabs)) widgetTabs = null;
        // Every card is marked first (`unsure`), so a place one start gives back starts no other old card. A card not
        // drawn yet has nothing to keep and is asked for at once. This is no quiet check: a failure shows.
        if (batch.needsRefresh) {
            for (const record of records.values()) record.returned = batch.since;
            for (const record of records.values()) if (undrawn(record)) {
                startOver(record);
                dropUnawaited(record.id);
                load(record, record.revision, { current, batch });
            }
        }
        for (const record of pendingBodies) {
            const read = record.read;
            if (!read.parked && read.current?.() !== false) continue;
            if (bodies.get(record.id)?.promise === read.promise) bodies.delete(record.id);
            if (batch.needsRefresh) dropUnawaited(record.id);
            load(record, record.revision, { quiet: read.quiet, current, batch });
        }
        if (batch.widgetsChanged) checkWidgets(current, batch);
        else for (const record of interrupted) if (pendingWidgets.has(record)) checkWidget(record, current, false, '', !batch.needsRefresh);
    }

    function returnReads(current, batch) {
        if (current?.() === false) {
            // A resumed Project hears open before its parent panel is laid out. Keep debt if this visit ends,
            // and let the synchronous navigation finish before deciding whether this visit can start its reads.
            if (batch.widgetsChanged) checkWidgets(current, batch);
            queueMicrotask(() => recover(current, batch));
        } else recover(current, batch);
        if (batch.needsRefresh || sweep?.current?.() === false) refresh(current, batch);
    }

    // A return owns reads started during its synchronous release. An open within that release joins the sweep;
    // a cached read or one from an earlier turn cannot cover it, even if it started in the same microtask. The sweep
    // replaces a read the room asked before its return, and follows one the return took from another reader.
    function replayCards(current, releaseFrames, { refresh: needsRefresh = false } = {}) {
        const previous = replay;
        const batch = replay = { current, needsRefresh, fresh: new Set(), since: asks };
        let opened;
        try { opened = releaseFrames(); } finally { replay = previous; }
        returnReads(current, batch);
        return opened;
    }

    function releaseRecord(record) {
        pendingBodies.delete(record);
        readBody.drop(cardUrl(record.id));
        disposeBody(record);
        // The card and its presses can change while this room has no row: a row drawn again reads its own body, or joins
        // a GET another open room still waits for. The row leaves first, so its own GET counts as nobody's.
        records.delete(record.id);
        dropUnawaited(record.id);
    }

    /** The rows inside a released subtree give back everything they hold. */
    function release(root) {
        for (const record of [...records.values()]) {
            if (root === record.bubble || root?.contains?.(record.bubble)) releaseRecord(record);
        }
    }

    return {
        buildCard,
        applyCardState,
        lifecycle,
        reconnect() {
            widgetTabs = null;
            if (replay) { replay.needsRefresh = true; replay.widgetsChanged ||= true; }
            else returnReads(visit(), { needsRefresh: true, widgetsChanged: true, fresh: new Set(), since: asks });
        },
        replayCards,
        /** Every socket message, for module widgets that listen to their skill's events. */
        relay(msg) { messageHandlers.forEach((handler) => handler(msg)); },
        release,
        destroy() {
            if (destroyed) return;
            sweep = null;
            if (restRaf && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(restRaf);
            restRaf = 0;
            pendingNear.clear();
            unbindScrollRoot();
            languageWindow?.removeEventListener('ouro:language-changed', resay);
            for (const record of records.values()) releaseRecord(record);
            observer?.disconnect();
            messageHandlers.clear();
            destroyed = true;
        },
    };
}
