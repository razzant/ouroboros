/**
 * App Cast on a running task's card: one quiet look at the moving window the exact task works in, closed by default
 * and opened only by the owner's press in the desktop app. While Ouroboros points at a target without clicking, the
 * view holds the snapshot it pointed on and marks the target there with its label, so the hint always lies over the
 * image it was meant for.
 *
 * Offer. A card offers its `Window` door only while the latest accepted state names the view for that card: its own
 * member state in a confirmed work of this room (`works[].members.states[task_id]`) is confirmed, `working` or
 * `waiting` with no transition, names its `task_attempt` (the attempt the card shows) and its view's session
 * (`window_preview`: 32 lower hex), and the work is not a Presence turn; never on a portal, a finished card, a failed
 * read or another card's member, and only where the desktop bridge can issue the view's ticket
 * (`pywebview.api.window_preview_ticket`). Anything else withdraws the door and ends an open view; a new session or
 * attempt ends it too and leaves the door closed.
 *
 * Stream. One view at a time in the page. Opening asks the bridge for a ticket (64 lower hex; '' is its refusal), then
 * reads frames one at a time, `GET /api/tasks/{task}/window-preview` (readWindowPreview), at most one request every
 * 200 ms from start to start; a ticket is renewed after 45 s, so none outlives its 60 s, and closing drops it. A 200
 * is a PNG painted once decoded and checked against its header (`X-Window-Frame`: the session, the size); while the
 * header names a `point` the picture is the snapshot the agent pointed on, which may be older than the last live frame
 * (a lower `seq` included). A 204 is the same picture with new facts (its age, a moved or cleared point); one that
 * names another picture blanks it until the whole frame comes. 409: the view ended. 503: the window cannot be seen
 * now, so the pixels go and the view asks again. A 403 soon after a ticket was issued is that ticket still on its way
 * to the core: the pixels go and it is asked once more, then the view stops. Closing,
 * leaving the room, a hidden page, a portal, a finished card, a disposed card or a changed target ends the view at
 * once: its request is cancelled, the canvas is blanked, and nothing that answers late is painted.
 *
 * DOM contract (the parent's selectors): the door `[data-window-preview-toggle]` with `aria-expanded`, the panel
 * `[data-window-preview]`, the picture `[data-window-preview-frame]` (a canvas), the passive target mark
 * `[data-window-preview-point]` and the caption `[data-window-preview-status]`.
 */
import { apiFetch, withinRequestLifetime } from './api_client.js';
import { documentScope } from './chat_preview.js';
import { isTelegramHost } from './host_telegram.js';
import { fmt, tr } from './i18n.js';
import { controlIcon } from './page_icons.js';
import { shellBridgeApi } from './ui_helpers.js';

const SESSION = /^[0-9a-f]{32}$/;
const TICKET = /^[0-9a-f]{64}$/;
// The largest side a frame may claim: a canvas is allocated from the header's size.
const MAX_SIDE = 16384;
// The picture's box keeps one shape whatever the window's size, so the card never moves while frames arrive.
const BOX_ASPECT = 16 / 10;
export const WINDOW_PREVIEW_TIMING = Object.freeze({
    cadenceMs: 200,       // the floor between two requests' starts
    renewMs: 45_000,      // a ticket is renewed this old; the core lets it live 60 s
    propagationMs: 2_000, // a 403 this soon after issuance is the ticket still on its way
    retryMs: 250,         // the next ask after such a 403
    unavailableMs: 1_000, // the next ask after a 503 or an unreachable core
    readMs: 10_000,       // one request and its body
    bridgeMs: 10_000,     // one ticket from the desktop bridge
    behindMs: 3_000,      // a live frame this old says its age instead of Live
});

/**
 * One read of a task's window, request and body within one lifetime: `{status, meta, blob}`, `meta` the parsed
 * `X-Window-Frame` (null when absent or malformed), `blob` the PNG of a 200. Rejects with the transport's error or
 * `StateReadEnded` (withinRequestLifetime) when cancelled or out of time.
 */
export function readWindowPreview({ taskId, attempt, room, session, after = 0, ticket, signal = null,
    lifetimeMs = WINDOW_PREVIEW_TIMING.readMs }) {
    // All four are always sent; `after` is the shown frame's `seq`, 0 while none is shown.
    const query = new URLSearchParams({ attempt: String(attempt), room: String(room), session,
        after: String(Number.isSafeInteger(after) && after >= 0 ? after : 0) });
    const url = `/api/tasks/${encodeURIComponent(taskId)}/window-preview?${query}`;
    return withinRequestLifetime(async (transport) => {
        const resp = await apiFetch(url, { cache: 'no-store', signal: transport, headers: {
            'X-Window-Preview': ticket, 'X-Profile-Scope': documentScope(globalThis.document) } });
        const meta = parseWindowFrame(resp.headers?.get?.('X-Window-Frame'));
        const png = resp.status === 200 && /^image\/png\b/i.test(resp.headers?.get?.('Content-Type') || 'image/png');
        return { status: resp.status, meta, blob: png ? await resp.blob() : null };
    }, { signal, lifetimeMs });
}

const count = (value, min = 0) => (Number.isSafeInteger(value) && value >= min ? value : null);

/** The `X-Window-Frame` header's facts, or null when it is absent or does not hold together. A `point` outside the
 *  picture, or not a point, keeps the frame a guide snapshot (`guide`) without a mark (`point: null`). */
export function parseWindowFrame(text) {
    let raw;
    try { raw = JSON.parse(String(text ?? '')); } catch { return null; }
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const session = typeof raw.session_id === 'string' && SESSION.test(raw.session_id) ? raw.session_id : '';
    const seq = count(raw.seq), width = count(raw.image_width, 1), height = count(raw.image_height, 1);
    if (!session || seq === null || !width || !height || width > MAX_SIDE || height > MAX_SIDE) return null;
    const spot = raw.point;
    const inside = spot && typeof spot === 'object' && [spot.x, spot.y].every(Number.isFinite)
        && spot.x >= 0 && spot.y >= 0 && spot.x <= width && spot.y <= height;
    return {
        session, seq, width, height,
        age: Number.isFinite(raw.frame_age_ms) && raw.frame_age_ms >= 0 ? raw.frame_age_ms : null,
        app: typeof raw.app === 'string' ? raw.app.replace(/\s+/g, ' ').trim().slice(0, 80) : '',
        guide: spot != null,
        point: inside ? { x: spot.x, y: spot.y,
            label: typeof spot.label === 'string' ? spot.label.replace(/\s+/g, ' ').trim().slice(0, 120) : '' } : null,
    };
}

/** A PNG decoded to something a canvas draws, its size its own (`width`/`height`). */
async function decodeFrame(blob) {
    if (typeof globalThis.createImageBitmap === 'function') return globalThis.createImageBitmap(blob);
    const url = URL.createObjectURL(blob);
    try {
        const image = new Image();
        image.src = url;
        await image.decode();
        return Object.assign(image, { close() {} });
    } finally { URL.revokeObjectURL(url); }
}

const sizeOf = (picture) => [picture?.width ?? picture?.naturalWidth, picture?.height ?? picture?.naturalHeight];

/**
 * The view's stream for one target (`{taskId, attempt, room, session}`), DOM-free: it asks `issue(target)` for a
 * ticket, reads with `read`, decodes with `decode` and hands the result on: `paint(picture, meta)` (null blanks),
 * `note(meta)` (new facts for the picture shown) and `say(code)` (`refused`, `unavailable`, `unreachable`, `ended`,
 * `failed`; a view that ended by itself keeps its words until it is closed). `stillShown()` is asked before every
 * request and after every await: once it is false the stream ends, nothing it was waiting for is handed on, and
 * `gone()` is called once; after `end()` nothing is handed on either.
 */
export function createWindowStream({ target, issue, read = readWindowPreview, decode = decodeFrame, paint, note, say,
    stillShown = () => true, gone = () => {}, timing = WINDOW_PREVIEW_TIMING, clock = Date.now,
    schedule = (run, ms) => setTimeout(run, ms), unschedule = (handle) => clearTimeout(handle) }) {
    let over = false, timer = null, abort = null, ticket = '', issuedAt = 0, shown = null, retried = false;
    const end = () => {
        if (over) return;
        over = true;
        unschedule(timer);
        timer = null;
        abort?.abort();
        abort = null;
        ticket = '';  // a closed view keeps no ticket
    };
    const stop = (code) => {
        if (over) return;
        end();
        paint(null);
        say(code);
    };
    const live = () => {
        if (over) return false;
        if (stillShown()) return true;
        end();
        gone();
        return false;
    };
    const next = (ms) => { if (!over) timer = schedule(step, Math.max(0, ms)); };
    const withinBridge = (answer) => Promise.race([answer, new Promise((resolve) => {
        const handle = schedule(() => resolve(''), timing.bridgeMs);
        const clear = () => unschedule(handle);
        Promise.resolve(answer).then(clear, clear);
    })]);
    const blankAnd = (code, ms) => {
        shown = null;
        paint(null);
        say(code);
        next(ms);
    };

    async function step() {
        timer = null;
        if (!live()) return;
        if (!ticket || clock() - issuedAt >= timing.renewMs) {
            let answer = '';
            try { answer = await withinBridge(issue(target)); } catch { answer = ''; }
            if (!live()) return;
            if (typeof answer !== 'string' || !TICKET.test(answer)) return stop('refused');
            ticket = answer;
            issuedAt = clock();
            retried = false;  // each ticket may be asked once more while it reaches the core
        }
        const started = clock();
        abort = new AbortController();
        let answer;
        try {
            answer = await read({ ...target, after: shown ? shown.seq : 0, ticket, signal: abort.signal,
                lifetimeMs: timing.readMs });
        } catch {
            abort = null;
            if (!live()) return;
            return blankAnd('unreachable', timing.unavailableMs);
        }
        abort = null;
        if (!live()) return;
        const { status, meta, blob } = answer || {};
        if (status === 409) return stop('ended');
        if (status === 403) {
            if (retried || clock() - issuedAt >= timing.propagationMs) return stop('refused');
            retried = true;
            return blankAnd('opening', timing.retryMs);
        }
        if (status === 503) return blankAnd('unavailable', timing.unavailableMs);
        if ((status === 200 || status === 204) && meta && meta.session !== target.session) return stop('ended');
        if (status === 200 && meta && blob) {
            let picture = null;
            try { picture = await decode(blob); } catch { picture = null; }
            if (!live()) return void picture?.close?.();
            const [width, height] = sizeOf(picture);
            if (!picture || width !== meta.width || height !== meta.height) {
                picture?.close?.();
                return blankAnd('unavailable', timing.unavailableMs);
            }
            paint(picture, meta);
            picture.close?.();
            shown = { seq: meta.seq, width, height };
        } else if (status === 204) {
            // The same picture with new facts: a point moved or cleared, an age. Facts that are missing or name another
            // picture are never laid over this one: it goes, and the next ask takes the whole frame.
            const same = meta && shown && meta.seq === shown.seq && meta.width === shown.width && meta.height === shown.height;
            if (same) note(meta);
            else if (shown) return blankAnd('opening', timing.cadenceMs - (clock() - started));
        } else {
            return stop('failed');
        }
        next(timing.cadenceMs - (clock() - started));
    }

    next(0);
    return { end, get over() { return over; } };
}

// ---- The card's door and panel -----------------------------------------------------------------------------------

const bridge = () => {
    const api = shellBridgeApi(globalThis);
    return typeof api?.window_preview_ticket === 'function' ? api : null;
};
// A desktop window around this page, its bridge injected or not yet (desktop_shell.js readShellInfo).
const desktopWindow = () => {
    try { return Boolean(globalThis.pywebview || (globalThis.parent !== globalThis && globalThis.parent?.pywebview)); }
    catch { return false; }
};

const OFFERED_ACTIVITIES = new Set(['working', 'waiting']);

/** The view a card may offer in one reconciled work state (work_status.js reconcileWorkState), or null. `presence`
 *  holds the task ids the same body's census names as Presence turns. */
export function windowPreviewTarget(record, state, room, presence = new Set()) {
    const id = String(record?.groupId || '');
    if (!id || !record.root || record.finished || record.root.dataset?.portal === '1') return null;
    if (state?.memberReadFailed || !(state?.memberStates instanceof Map) || !Number.isSafeInteger(room)) return null;
    const work = (Array.isArray(state.works) ? state.works : []).find((entry) => entry?.confirmed === true
        && entry.members?.states && typeof entry.members.states === 'object' && Object.hasOwn(entry.members.states, id));
    const member = work?.members.states[id];
    if (!member || member.confirmed !== true || member !== state.memberStates.get(id)) return null;
    if (member.transition !== 'none' || !OFFERED_ACTIVITIES.has(member.activity)) return null;
    const session = member.window_preview, attempt = member.task_attempt;
    if (typeof session !== 'string' || !SESSION.test(session) || !Number.isSafeInteger(attempt) || attempt < 0) return null;
    if (record.cardAttempt != null && record.cardAttempt !== attempt) return null;
    if (presence.has(id) || presence.has(String(work.episode?.task_id || ''))) return null;
    return { taskId: id, attempt, room, session };
}

const sameTarget = (a, b) => Boolean(a && b) && a.taskId === b.taskId && a.attempt === b.attempt
    && a.room === b.room && a.session === b.session;

let open = null;  // the one open view: { record, stream }
// Rooms whose latest follow had offers but no bridge yet, by their record map, with those offers alone: pywebview
// injects the bridge after the page loads, and its `pywebviewready` applies them once. A room that is left or
// destroyed is taken off (closeWindowPreviews); its next state follows anew.
const awaiting = new Map();
let listening = false;

function bridgeArrived() {
    listening = false;
    const rooms = [...awaiting];
    awaiting.clear();
    for (const [records, { offers, viewport }] of rooms) {
        const write = () => applyOffers(records, offers, viewport);
        if (viewport) viewport(write);
        else write();
    }
}

function dropWait(records) {
    awaiting.delete(records);
    if (listening && !awaiting.size) {
        globalThis.removeEventListener('pywebviewready', bridgeArrived);
        listening = false;
    }
}

function onHidden() {
    if (globalThis.document?.hidden) closeView();
}

function closeView() {
    const current = open;
    if (!current) return;
    open = null;
    globalThis.document?.removeEventListener?.('visibilitychange', onHidden);
    current.stream.end();
    const view = current.record.windowPreview;
    if (!view) return;
    const write = () => {
        blank(view);
        view.panel.hidden = true;
        view.toggle.setAttribute('aria-expanded', 'false');
        return true;
    };
    (view.viewport || ((run) => run()))(write);
}

function blank(view) {
    view.canvas.width = 0;
    view.canvas.height = 0;
    view.canvas.removeAttribute('aria-label');
    view.point.hidden = true;
    view.shown = null;
}

const ageWords = (ms) => {
    const seconds = Math.floor((ms || 0) / 1000);
    if (seconds < 1) return tr('window_preview.age.now', 'just now');
    if (seconds < 60) return fmt('window_preview.age.seconds', { n: seconds }, '{n} s ago');
    return fmt('window_preview.age.minutes', { n: Math.floor(seconds / 60) }, '{n} min ago');
};

const STATUS_WORDS = Object.freeze({
    opening: ['window_preview.opening', 'Opening the window…'],
    unavailable: ['window_preview.unavailable', 'Window unavailable · retrying'],
    unreachable: ['window_preview.unreachable', 'No response · retrying'],
    ended: ['window_preview.ended', 'This window view has ended'],
    refused: ['window_preview.refused', 'The window view isn’t available here'],
    failed: ['window_preview.failed', 'The window view couldn’t be read'],
});

function sayStatus(view, code) {
    const [key, english] = STATUS_WORDS[code] || STATUS_WORDS.failed;
    view.status.textContent = tr(key, english);
    view.status.dataset.state = code;
}

// What the picture is, in the caption and the canvas's name: a guide snapshot says so with its age; a live frame says
// Live, or its age once it is behind.
function sayFrame(view, meta) {
    const guide = meta.guide;
    const behind = !guide && meta.age !== null && meta.age >= WINDOW_PREVIEW_TIMING.behindMs;
    const lead = guide ? tr('window_preview.guide', 'Guide · snapshot, no click')
        : behind ? fmt('window_preview.behind', { age: ageWords(meta.age) }, 'Last frame {age}')
            : tr('window_preview.live', 'Live');
    const rest = [guide && meta.age !== null ? ageWords(meta.age) : '', meta.app].filter(Boolean);
    const word = view.status.ownerDocument.createElement('span');
    word.className = 'chat-live-window-lead';
    word.textContent = lead;
    view.status.replaceChildren(word, ...(rest.length ? [` · ${rest.join(' · ')}`] : []));
    view.status.dataset.state = guide ? 'guide' : behind ? 'behind' : 'live';
    const label = meta.point?.label;
    view.canvas.setAttribute('aria-label', guide
        ? (label ? fmt('window_preview.name.guide_label', { label }, 'Snapshot where Ouroboros points at “{label}” without clicking')
            : tr('window_preview.name.guide', 'Snapshot where Ouroboros points without clicking'))
        : tr('window_preview.name.live', 'The task’s window'));
}

function placePoint(view, meta) {
    const spot = meta.point;
    view.point.hidden = !spot;
    if (!spot) return;
    const x = spot.x / meta.width, y = spot.y / meta.height;
    view.point.style.left = `${x * 100}%`;
    view.point.style.top = `${y * 100}%`;
    view.point.dataset.side = x > 0.6 ? 'start' : 'end';
    view.point.dataset.lift = y > 0.75 ? 'above' : 'below';
    view.pointLabel.textContent = spot.label;
    view.pointLabel.hidden = !spot.label;
}

// The picture's place inside the fixed box: contained, centred, never drawn larger than its own pixels.
function fitStage(view, width, height) {
    const ratio = width / height;
    const wide = ratio >= BOX_ASPECT;
    Object.assign(view.stage.style, {
        width: wide ? '100%' : `${(ratio / BOX_ASPECT) * 100}%`,
        height: wide ? `${(BOX_ASPECT / ratio) * 100}%` : '100%',
        maxWidth: `${width}px`, maxHeight: `${height}px`,
    });
}

function paintPicture(view, picture, meta) {
    if (!picture) return blank(view);
    if (view.canvas.width !== meta.width || view.canvas.height !== meta.height) {
        view.canvas.width = meta.width;
        view.canvas.height = meta.height;
        fitStage(view, meta.width, meta.height);
    }
    const context = view.canvas.getContext('2d');
    context?.clearRect(0, 0, meta.width, meta.height);  // a translucent frame replaces the last, never lies over it
    context?.drawImage(picture, 0, 0);
    view.shown = meta.seq;
    placePoint(view, meta);
    sayFrame(view, meta);
}

function mount(record) {
    const doc = record.root.ownerDocument || globalThis.document;
    const make = (tag, className, attrs = {}) => {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
        return node;
    };
    const panelId = `chat-live-window-${String(record.groupId).replace(/[^A-Za-z0-9_-]/g, '-')}`;
    const toggle = doc.createElement('button');
    toggle.className = 'chat-live-window-toggle btn btn-sm btn-ghost';
    toggle.type = 'button';
    toggle.setAttribute('data-window-preview-toggle', '');
    toggle.setAttribute('aria-expanded', 'false');
    toggle.setAttribute('aria-controls', panelId);
    toggle.textContent = tr('window_preview.door', 'Window');
    const glyph = make('span', 'chat-live-window-glyph', { 'aria-hidden': 'true' });
    glyph.innerHTML = controlIcon('monitor', 14);
    toggle.prepend(glyph);
    toggle.append(make('span', 'ui-caret', { 'aria-hidden': 'true' }));
    const panel = make('div', 'chat-live-window', { id: panelId, 'data-window-preview': '', role: 'group',
        'aria-label': tr('window_preview.panel', 'The task’s window') });
    panel.hidden = true;
    const box = make('div', 'chat-live-window-box');
    const stage = make('div', 'chat-live-window-stage');
    const canvas = make('canvas', 'chat-live-window-frame', { 'data-window-preview-frame': '', role: 'img' });
    canvas.width = canvas.height = 0;
    const point = make('div', 'chat-live-window-point', { 'data-window-preview-point': '', 'aria-hidden': 'true' });
    point.hidden = true;
    const pointLabel = make('span', 'chat-live-window-point-label', { 'data-i18n-skip': '' });
    point.append(make('span', 'chat-live-window-point-ring'), pointLabel);
    stage.append(canvas, point);
    box.append(stage);
    const status = make('p', 'chat-live-window-status', { 'data-window-preview-status': '' });
    panel.append(box, status);
    // Where the view cannot open (a browser tab), a card it was offered on says where it can, quietly, in the door's place.
    const note = make('span', 'chat-live-window-note', { 'data-window-preview-note': '' });
    note.textContent = tr('window_preview.desktop_only', 'Its window shows in the desktop app');
    note.hidden = true;
    const view = { toggle, note, panel, stage, canvas, point, pointLabel, status, target: null, viewport: null, shown: null };
    toggle.addEventListener('click', (event) => {
        event.stopPropagation?.();  // the card's own press is its Details'; this one is the view's
        if (open?.record === record) closeView();
        else openView(record);
    });
    (record.metaEl || record.modelEl)?.after(toggle, note);
    record.footEl?.after(panel);
    record.windowPreview = view;
    return view;
}

function eligible(record) {
    const view = record.windowPreview;
    return Boolean(view?.target) && !view.toggle.hidden && !record.finished && record.root?.isConnected
        && record.root.dataset?.portal !== '1' && !globalThis.document?.hidden && Boolean(bridge());
}

function openView(record) {
    const view = record.windowPreview;
    if (!view?.target || !eligible(record)) return;
    closeView();
    const target = view.target;
    const api = bridge();
    const stream = createWindowStream({
        target,
        issue: ({ taskId, attempt, room, session }) => api.window_preview_ticket(String(taskId), Number(attempt), Number(room), session),
        paint: (picture, meta) => paintPicture(view, picture, meta),
        note: (meta) => { placePoint(view, meta); sayFrame(view, meta); },
        say: (code) => sayStatus(view, code),
        stillShown: () => open?.stream === stream && sameTarget(view.target, target) && eligible(record),
        gone: () => { if (open?.stream === stream) closeView(); },
    });
    open = { record, stream };
    globalThis.document?.addEventListener?.('visibilitychange', onHidden);
    const write = () => {
        blank(view);
        sayStatus(view, 'opening');
        view.panel.hidden = false;
        view.toggle.setAttribute('aria-expanded', 'true');
        return true;
    };
    (view.viewport || ((run) => run()))(write);
}

/** One card's door from its target (windowPreviewTarget): shown and current, or withdrawn with its view ended; with
 *  no target, `note` says instead that the view opens in the desktop app. */
export function followWindowPreview(record, target, { viewport = null, note = false } = {}) {
    let view = record?.windowPreview;
    if (!target && !note && !view) return false;
    view ||= mount(record);
    if (viewport) view.viewport = viewport;
    if (open?.record === record && !sameTarget(view.target, target)) closeView();
    view.target = target || null;
    const before = [view.toggle.hidden, view.note.hidden];
    view.toggle.hidden = !target;
    view.note.hidden = Boolean(target) || !note;
    return before[0] !== view.toggle.hidden || before[1] !== view.note.hidden;
}

/** Every card of a room after one accepted state (chat.js hydrateStateSnapshot): `room` is the room's chat id, `census`
 *  the state body it came from (its Presence turns, `active_chat_activities[].kind`, are never offered) and `viewport`
 *  the room's stable-viewport seam for the writes that change a card's height. The door stands only where the desktop
 *  bridge can issue a ticket; in a browser tab an offered card says that quietly, never in Telegram; while a desktop
 *  window has not injected its bridge yet nothing is said, and `pywebviewready` applies the room's offers. */
export function followWindowPreviews(records, state, { room, census = null, viewport = null } = {}) {
    const presence = new Set((Array.isArray(census?.active_chat_activities) ? census.active_chat_activities : [])
        .filter((row) => row?.kind === 'presence').map((row) => String(row.activity_id)));
    const offers = new Map();
    for (const record of records?.values?.() || []) {
        const offer = windowPreviewTarget(record, state, room, presence);
        if (offer) offers.set(record, offer);
    }
    return applyOffers(records, offers, viewport);
}

function applyOffers(records, offers, viewport) {
    const ready = Boolean(bridge());
    if (!ready && offers.size) {
        awaiting.set(records, { offers, viewport });
        if (!listening && typeof globalThis.addEventListener === 'function') {
            listening = true;
            globalThis.addEventListener('pywebviewready', bridgeArrived, { once: true });
        }
    } else dropWait(records);
    const elsewhere = !ready && !desktopWindow() && !isTelegramHost();
    let changed = false;
    for (const record of records?.values?.() || []) {
        const offer = offers.get(record) || null;
        changed = followWindowPreview(record, ready ? offer : null, { viewport, note: Boolean(offer) && elsewhere }) || changed;
    }
    return changed;
}

/** Ends the open view when its card is one of `records` (a room left, covered or destroyed); its next state's follow
 *  offers the door again. */
export function closeWindowPreviews(records) {
    dropWait(records);
    if (open && [...(records?.values?.() || [])].includes(open.record)) closeView();
}

/** A card let go (chat.js disposeLiveCard): its view ends and its nodes go with the card. */
export function disposeWindowPreview(record) {
    if (open?.record === record) closeView();
    if (record?.windowPreview) record.windowPreview.target = null;
}
