/**
 * App Cast's wire, DOM-free: the reads and commands of one window view, their answers and the stream that paces them.
 *
 * Reads. `GET /api/tasks/{task}/window-preview?attempt&room&session&after` with the view's ticket (`X-Window-Preview`)
 * and the page's profile scope (`X-Profile-Scope`) answers 200 with a PNG or 204 for the same picture, both with
 * `X-Window-Frame` (parseWindowFrame); a blank 204 has `X-Window-Preview-Hold` instead, with the session, app,
 * hold and optional Guide. 409 the view ended, 403 the
 * ticket is not (yet) known, 503 the window cannot be seen now (with `X-Window-Preview-State: withheld` the window
 * itself said that its pictures must go). A GET may name where Ouroboros points (`guide`:
 * the snapshot's `seq` and the point on it), where it just acted (`action`) and whether the owner holds the window's
 * input (`input_held`), and if that hold still needs confirmation (`input_pending: true`).
 *
 * Commands. `POST` to the same address with the same headers and a JSON body `{op, seq?, x?, y?}`: `guide` with the
 * guide's `seq` answers that snapshot like a read (a PNG and its facts, its `point` on it); `locate` with a frame's
 * `seq` and a pixel of that frame, `take`, `verify`, `give` and `clear` answer JSON (parseWindowAnswer).
 * Give and Verify carry the observed `hold_generation`. A locate success names
 * that frame and its control or explicitly names a separate observation at selection. A producer's refusal is a 200
 * with `ok: false`; 400 the request did not hold; 409, 403 and 503 as for a read, each with
 * `X-Window-Preview-State: unconfirmed` when the command left for the window and the core got no whole answer. A
 * command whose answer never came, to the core or to this page, is not known to have happened or not: it is never
 * sent again by itself, and the next reads say what holds.
 */
import { apiFetch, withinRequestLifetime } from './api_client.js';
import { documentScope } from './chat_preview.js';

export const SESSION = /^[0-9a-f]{32}$/;
export const TICKET = /^[0-9a-f]{64}$/;
// The largest side a frame may claim: a canvas is allocated from the header's size.
export const MAX_SIDE = 16384;
export const WINDOW_PREVIEW_TIMING = Object.freeze({
    cadenceMs: 200,       // the floor between two requests' starts
    renewMs: 45_000,      // a ticket is renewed this old; the core lets it live 60 s
    propagationMs: 2_000, // a 403 this soon after issuance is the ticket still on its way
    retryMs: 250,         // the next ask after such a 403
    unavailableMs: 1_000, // the next ask after a 503 or an unreachable core
    graceMs: 3_000,       // such a miss says nothing until the last answered read is this old
    idleMs: 600,          // a view out of sight looks again this often, asking nothing meanwhile
    readMs: 10_000,       // one request and its body
    bridgeMs: 10_000,     // one ticket from the desktop bridge
    behindMs: 3_000,      // a live picture last confirmed this long ago says that age instead of Live
});
export const WINDOW_COMMANDS = Object.freeze(['guide', 'locate', 'take', 'verify', 'give', 'clear']);
export const controlCommand = (op) => op === 'take' || op === 'verify' || op === 'give';

const previewUrl = ({ taskId, attempt, room, session, after }) => {
    // All four are always sent; `after` is the shown frame's `seq`, 0 while none is shown.
    const query = new URLSearchParams({ attempt: String(attempt), room: String(room), session,
        after: String(Number.isSafeInteger(after) && after >= 0 ? after : 0) });
    return `/api/tasks/${encodeURIComponent(taskId)}/window-preview?${query}`;
};
const previewHeaders = (ticket, extra = {}) => ({ 'X-Window-Preview': ticket,
    'X-Profile-Scope': documentScope(globalThis.document), ...extra });
const isPng = (resp) => /^image\/png\b/i.test(resp.headers?.get?.('Content-Type') || 'image/png');
const withheld = (resp) => resp.status === 503 && resp.headers?.get?.('X-Window-Preview-State') === 'withheld';
// Whatever the status, the core says that the command left and the window may still carry it out.
const unconfirmed = (resp) => resp.headers?.get?.('X-Window-Preview-State') === 'unconfirmed';

/**
 * One read of a task's window: `meta` the parsed `X-Window-Frame`, `blank` the control facts of a blank 204,
 * `blob` the PNG of a 200. Rejects with the transport's error or
 * `StateReadEnded` (withinRequestLifetime) when cancelled or out of time.
 */
export function readWindowPreview({ taskId, attempt, room, session, after = 0, ticket, signal = null,
    lifetimeMs = WINDOW_PREVIEW_TIMING.readMs }) {
    return withinRequestLifetime(async (transport) => {
        const resp = await apiFetch(previewUrl({ taskId, attempt, room, session, after }),
            { cache: 'no-store', signal: transport, headers: previewHeaders(ticket) });
        const meta = parseWindowFrame(resp.headers?.get?.('X-Window-Frame'));
        const blank = resp.status === 204 && resp.headers?.get?.('X-Window-Preview-State') === 'blank'
            ? blankOf(resp.headers?.get?.('X-Window-Preview-Hold'), session) : null;
        return { status: resp.status, meta, blank,
            blob: resp.status === 200 && isPng(resp) ? await resp.blob() : null, withheld: withheld(resp) };
    }, { signal, lifetimeMs });
}

/**
 * One command (`op` of WINDOW_COMMANDS, with `seq`, `x`, `y` where it takes them): `{status, meta, blob, answer}`,
 * `blob` the PNG a `guide` answers with, `answer` the parsed JSON of the others (parseWindowAnswer; null when absent
 * or malformed). Rejects as readWindowPreview does; a rejection, or `unconfirmed`, says nothing about whether the
 * command took effect.
 */
export function postWindowPreview({ taskId, attempt, room, session, after = 0, ticket, op, seq, x, y,
    holdGeneration, signal = null,
    lifetimeMs = WINDOW_PREVIEW_TIMING.readMs }) {
    const body = { op };
    for (const [name, value] of Object.entries({ seq, x, y })) if (Number.isSafeInteger(value) && value >= 0) body[name] = value;
    if (op === 'verify' || op === 'give') {
        if (count(holdGeneration) === null) return Promise.resolve({ status: 400, meta: null, blob: null, answer: null });
        body.hold_generation = holdGeneration;
    }
    return withinRequestLifetime(async (transport) => {
        const resp = await apiFetch(previewUrl({ taskId, attempt, room, session, after }), { method: 'POST',
            cache: 'no-store', signal: transport, headers: previewHeaders(ticket, { 'Content-Type': 'application/json' }),
            body: JSON.stringify(body) });
        const meta = parseWindowFrame(resp.headers?.get?.('X-Window-Frame'));
        const type = resp.headers?.get?.('Content-Type') || '';
        if (resp.status === 200 && /^image\/png\b/i.test(type)) return { status: 200, meta, blob: await resp.blob(), answer: null };
        let answer = null;
        if (resp.status !== 204 && /json/i.test(type || 'application/json')) {
            try { answer = parseWindowAnswer(await resp.json(), op); } catch { answer = null; }
        }
        return { status: resp.status, meta, blob: null, answer, withheld: withheld(resp),
            unconfirmed: unconfirmed(resp) };
    }, { signal, lifetimeMs });
}

const count = (value, min = 0) => (Number.isSafeInteger(value) && value >= min ? value : null);
const jsonOf = (text) => { try { return JSON.parse(String(text ?? '')); } catch { return null; } };
function holdOf(raw, scope = null) {
    if (!raw || typeof raw.input_held !== 'boolean') return null;
    const held = raw.input_held, holdGeneration = count(raw.hold_generation);
    if (holdGeneration === null || (held && holdGeneration === 0)
        || ('input_pending' in raw && (!held || raw.input_pending !== true))) return null;
    const hold = { held, holdGeneration, pending: raw.input_pending === true };
    if (held && typeof scope === 'string' && /^[0-9a-f]{64}$/.test(scope)) hold.holdScope = scope;
    return hold;
}
// Words that came from the window's app (an accessibility name, a label): one line of plain text, bounded; they are
// data the app chose, shown as text and never read as anything else.
export const appWords = (value, max) => (typeof value === 'string'
    ? value.replace(/[\u0000-\u001f\u007f-\u009f\u2028\u2029]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, max) : '');
const spotOf = (raw, withSeq) => {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw) || ![raw.x, raw.y].every(Number.isFinite)) return null;
    if (raw.x < 0 || raw.y < 0 || raw.x > MAX_SIDE || raw.y > MAX_SIDE) return null;
    const seq = count(raw.seq);
    if (withSeq && seq === null) return null;
    return { ...(withSeq ? { seq } : {}), x: raw.x, y: raw.y, label: appWords(raw.label, 120) };
};
// Where Ouroboros acted, by the action's own number: two alike at one spot are two. Some have a name and no place.
function actionOf(raw) {
    const number = count(raw?.number, 1);
    const spot = raw?.seq === null && raw.x === null && raw.y === null && typeof raw.label === 'string'
        ? { seq: null, x: null, y: null, label: appWords(raw.label, 120) } : spotOf(raw, true);
    return number !== null && spot ? { number, ...spot } : null;
}
function blankOf(text, session) {
    const raw = jsonOf(text);
    if (!raw || raw.session_id !== session || typeof raw.app !== 'string') return null;
    const hold = holdOf(raw, raw.hold_scope);
    const guide = spotOf(raw.guide, true);
    return hold && (!Object.hasOwn(raw, 'guide') || guide) ? { ...hold, app: appWords(raw.app, 80), guide } : null;
}
const captureTime = (value) => {
    const ms = typeof value === 'string' ? Date.parse(value) : Number.isFinite(value) && value > 1e12 ? value : NaN;
    return Number.isFinite(ms) ? ms : null;
};

/** The `X-Window-Frame` header's facts, or null when it is absent or does not hold together. `point` is where a guide
 *  snapshot's point lies on it (only inside the picture); `guide` and `action` name a snapshot by its `seq` and a
 *  pixel of that snapshot; `held` says the owner holds the window's input; `captured` is the capture time when the
 *  wire states it; `windowId` the window the frame shows (null when not stated), so a point on an older frame of
 *  another window is never confirmed by the window shown now. `confirmedAge` is how long ago the capture last
 *  reported that the window shows this picture, null when not stated. */
export function parseWindowFrame(text) {
    const raw = jsonOf(text);
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const session = typeof raw.session_id === 'string' && SESSION.test(raw.session_id) ? raw.session_id : '';
    const seq = count(raw.seq), width = count(raw.image_width, 1), height = count(raw.image_height, 1);
    if (!session || seq === null || !width || !height || width > MAX_SIDE || height > MAX_SIDE) return null;
    const hold = holdOf(raw, raw.hold_scope);
    if (!hold) return null;
    const point = spotOf(raw.point, false);
    return {
        session, seq, width, height,
        age: Number.isFinite(raw.frame_age_ms) && raw.frame_age_ms >= 0 ? raw.frame_age_ms : null,
        confirmedAge: Number.isFinite(raw.confirmed_age_ms) && raw.confirmed_age_ms >= 0 ? raw.confirmed_age_ms : null,
        captured: captureTime(raw.captured_at),
        app: appWords(raw.app, 80),
        windowId: count(raw.window_id, 1),
        point: point && point.x <= width && point.y <= height ? point : null,
        guide: spotOf(raw.guide, true),
        action: actionOf(raw.action),
        ...hold,
    };
}

const CONTROL_WORDS = Object.freeze(['role', 'label', 'identifier']);
const CONTROL_TEXT_LIMIT = 256;  // the gateway's public text bound, in Unicode code points
const CONTROL_CHARACTERS = /[\p{Cc}\p{Cf}\p{Cs}\u2028\u2029]/u;

function pixelBounds(value) {
    if (!Array.isArray(value) || value.length !== 4
        || !value.every((n) => Number.isFinite(n) && n >= 0 && n <= MAX_SIDE)) return null;
    const [x, y, width, height] = value;
    return width > 0 && height > 0 && x + width <= MAX_SIDE && y + height <= MAX_SIDE ? value.slice() : null;
}

// Null is an explicit absence, undefined is malformed. Keep whole names or null in the facts; only the caption
// uses appWords' display projection. A control with no readable name can still have confirmed bounds.
function controlOf(box) {
    if (box === null) return null;
    if (!box || typeof box !== 'object' || Array.isArray(box)) return undefined;
    const bounds = pixelBounds(box.bounds);
    if (!bounds) return undefined;
    const original = {};
    for (const name of CONTROL_WORDS) {
        if (!Object.hasOwn(box, name)) continue;
        const value = box[name];
        if (value !== null && (typeof value !== 'string' || CONTROL_CHARACTERS.test(value))) return undefined;
        original[name] = value !== null && [...value].length > CONTROL_TEXT_LIMIT ? null : value;
    }
    original.bounds = bounds;
    return { original, role: appWords(original.role, 40), label: appWords(original.label, 160),
        identifier: appWords(original.identifier, 160), bounds };
}

function observationOf(raw, seq) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw) || seq === null || !Object.hasOwn(raw, 'control')) return null;
    const control = controlOf(raw.control);
    const liveSeq = count(raw.live_seq, seq);
    const ms = count(raw.observed_at_ms, 1);
    if (control === undefined || liveSeq === null || ms === null || !Number.isFinite(new Date(ms).getTime())) return null;
    const hasContext = Object.hasOwn(raw, 'context_bounds');
    const contextBounds = hasContext ? pixelBounds(raw.context_bounds) : null;
    if (hasContext && !contextBounds) return null;
    return { control, liveSeq, ms, contextBounds };
}

/** A command's JSON answer, or null when it is not an answer. On locate success `seq`, `input_held` and `control`
 *  are required. `control` describes the requested frame, while `observation` describes a separate live read and
 *  requires explicit null in the frame's control field. A malformed answer supplies neither description. */
export function parseWindowAnswer(raw, op = '') {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw) || typeof raw.ok !== 'boolean') return null;
    const seq = count(raw.seq);
    const hold = holdOf(raw);
    if (raw.ok && controlCommand(op) && (!hold || hold.pending || hold.held === (op === 'give'))) return null;
    const hasControl = Object.hasOwn(raw, 'control');
    const hasObservation = Object.hasOwn(raw, 'observation');
    const control = hasControl ? controlOf(raw.control) : undefined;
    const observation = hasObservation && raw.ok && control === null ? observationOf(raw.observation, seq) : null;
    const malformed = (hasControl && control === undefined)
        || (hasObservation && (!observation || (op !== '' && op !== 'locate')))
        || (raw.ok && (op === 'locate' || hasObservation) && (!hasControl || seq === null || !hold));
    return {
        ok: raw.ok,
        reason: typeof raw.reason === 'string' ? raw.reason.replace(/[^a-z0-9_.-]+/gi, '_').slice(0, 64) : '',
        seq, ...(hold || { held: null, holdGeneration: null, pending: false }),
        control: malformed ? null : control ?? null,
        observation: malformed ? null : observation,
        malformed,
    };
}

/** A PNG decoded to something a canvas draws, its size its own (`width`/`height`). */
export async function decodeFrame(blob) {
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

/** Lanes by key: `lanes(key)(run)` starts `run()` once every earlier run of that key has settled. Keyed by a window's
 *  session, as the core's own single flight is: two views of one session (one card in two rooms) are never two
 *  requests at once (the core answers a second with 503), while every other session, the same member's included,
 *  runs beside them and never waits behind another's slow request. A run that was cancelled while it waited starts
 *  and settles at once (withinRequestLifetime). */
export function createRequestLanes() {
    const tails = new Map();
    return (key) => (run) => {
        const turn = (tails.get(key) || Promise.resolve()).then(() => run());
        const tail = turn.then(() => {}, () => {});
        tails.set(key, tail);
        tail.then(() => { if (tails.get(key) === tail) tails.delete(key); });
        return turn;
    };
}

/**
 * The view's stream for one target (`{taskId, attempt, room, session}`), DOM-free: it asks `issue(target)` for a
 * ticket, reads with `read`, sends commands with `post`, decodes with `decode` and hands the result on:
 * `paint(picture, meta)` (null blanks), `note(meta)` (new facts for the picture shown), `guide(picture, meta)` (the
 * guide snapshot the facts name, null when there is none) and `say(code)` (`opening`, `blank`, `refused`,
 * `unavailable`, `unreachable`, `ended`, `failed`; a view that ended by itself keeps its words until it is closed).
 * A read that misses (a 503 that does not withhold, or no answer) changes nothing until `graceMs` have passed since
 * the last answered one. Live goes blank then, also while a request is merely still out or its picture is still being
 * decoded, so that what the view says of control is never older; while a command has the turn only that word goes, and
 * the pictures and the point stay.
 * Every span is the larger of `clock`'s and `steady`'s. A view out of sight asks nothing and is left as it is.
 * The `age` of those facts is the picture's when it is handed on, counted from the start of its request, since the
 * core measured it at an unknown moment before the answer came. `confirmedAge` is counted alike, from the last report
 * that the window shows the picture (an answer alone is none), for Live and for a Guide; it is null where no answer
 * stated one. Every time the view shows counts from it, from `age` only without it. `stillShown()`
 * is asked before every request and after every await: once it is false the stream ends, nothing it was waiting for
 * is handed on, and `gone()` is called once; after `end()` nothing is handed on either. While `paused()` (out of
 * sight) it asks for no frame. `lane(run)` serializes its requests with other views of the same session. The guide is
 * extra: a snapshot that cannot be had now (503, no answer) is asked for again a while later, Live reading on at its
 * own pace meanwhile.
 * `guide(null, null)` says the Guide is gone (the facts name none, or it was cleared), and the owner's point on it goes
 * too; `guide(null, null, false)` only takes a snapshot down (another replaces it, or the stream stops) and the point
 * stays. `guideHeld` says the view already holds such a point when the stream opens.
 *
 * `hold(facts)` says who holds the window's input as a Live read found it (null: not known now). `holdStamp()` is
 * compared across that read: when it is null or has changed, a handoff or a change of sight fell in between and the
 * read's word on the hold is dropped. `guideNote(guide)` hands on the mark a blank read names, as `note(meta)` does
 * with a picture. `ageChanged(age, guideAge)` is told whenever an age caption would change, also while an answer is
 * awaited: Live's age and the Guide's, null for a picture that is not shown. Blank reads in a row blank Live once.
 * `picturesWithheld()` says the pictures may not be kept: the view lets them, the point, its
 * crop and an open Take question go.
 *
 * `command(op, fields)` sends one command as the stream's next request and resolves with `{status, answer}`:
 * `ok` or `declined` (the producer's `{ok:false, reason}`), `invalid` (400), `ended` (409, the view ends too),
 * `refused` (403), `busy` (503), `unreachable` (no answer, or the core's word that the window gave it none: whether
 * the command took effect is not known), `failed` (an answer that is none of these) or `closed` (the view ended
 * before it went). It is never sent twice. `end()` does not cancel a Take, Check or Give back that has left: its
 * answer still reaches the caller.
 */
export function createWindowStream({ target, issue, read = readWindowPreview, post = postWindowPreview,
    decode = decodeFrame, paint, note, say, guide = () => {}, stillShown = () => true, paused = () => false,
    hold = () => {}, holdStamp = () => 0, picturesWithheld = () => {}, guideNote = () => {}, ageChanged = null,
    gone = () => {}, lane = (run) => run(), guideHeld = false, timing = WINDOW_PREVIEW_TIMING, clock = Date.now,
    steady = clock === Date.now ? () => performance.now() : clock,  // an injected clock is the only one unless both are
    schedule = (run, ms) => setTimeout(run, ms), unschedule = (handle) => clearTimeout(handle) }) {
    let over = false, timer = null, abort = null, ticket = '', issuedAt = null, shown = null, retried = false;
    let busy = false, guideShown = null, guideWanted = null;
    let ageTimer = null, blanked = false;  // `blanked`: Live already shows a blank read
    let answeredAt = null, missTimer = null, missCode = 'unreachable';  // the last answered read, what a blank after it says
    let rested = false;  // out of sight since that read: the next request owes no blank of its own
    let commanding = false;  // a command has the turn: no read is answered meanwhile
    let guideMissedAt = null;  // a wanted guide that could not be had is asked for again `unavailableMs` after this
    const commands = [];
    // An instant holds both clocks, and a span is the larger of what they counted: a wall clock set back counts
    // nothing, and performance.now can stand still while a Mac sleeps.
    const mark = () => ({ wall: clock(), steady: steady() });
    const since = (then) => Math.max(clock() - then.wall, steady() - then.steady);
    const back = (then, ms) => ({ wall: then.wall - ms, steady: then.steady - ms });
    const cancelAge = () => {
        if (ageTimer !== null) unschedule(ageTimer);
        ageTimer = null;
    };
    const cancelMiss = () => {
        if (missTimer !== null) unschedule(missTimer);
        missTimer = null;
    };
    // A picture's time counts from the last confirmation of it, from its sampling only where no answer stated one.
    const ageOf = (picture) => Math.max(0, since(picture.confirmedBase ?? picture.ageBase));
    const untilNextAge = (age) => { const unit = age < 60_000 ? 1_000 : 60_000; return unit - age % unit; };
    const refreshAge = () => {
        cancelAge();
        if (!ageChanged || !(shown || guideShown) || over || paused()) return;
        const age = shown ? ageOf(shown) : null, guideAge = guideShown ? ageOf(guideShown) : null;
        ageChanged(age, guideAge);
        // One timer for both captions: whichever changes next, Live's or the Guide's.
        const delay = Math.min(
            !shown ? Infinity : age < timing.behindMs ? timing.behindMs - age : untilNextAge(age),
            guideShown ? untilNextAge(guideAge) : Infinity);
        ageTimer = schedule(refreshAge, Math.max(1, delay));
    };
    // A prepared response can be delayed after measuring its ages. Start from its request time, conservatively.
    const captureBound = (meta, askedAt) => back(askedAt, meta.age ?? 0);
    const confirmedBound = (meta, askedAt) => (meta.confirmedAge === null ? null
        : back(askedAt, Math.min(meta.confirmedAge, meta.age ?? meta.confirmedAge)));  // a picture confirms itself
    // The longer ago and the more recent of two instants; `later` takes a null as no instant.
    const earlier = (a, b) => (since(a) >= since(b) ? a : b);
    const later = (a, b) => (a && b ? (since(a) <= since(b) ? a : b) : a || b);
    // The facts with their ages as of now, counted from those bounds; `confirmedAge` stays null where none was stated.
    const aged = (meta, picture) => ({ ...meta,
        age: meta.age === null ? null : Math.max(0, since(picture.ageBase)),
        confirmedAge: picture.confirmedBase ? Math.max(0, since(picture.confirmedBase)) : null });
    const settleCommands = () => { for (const entry of commands.splice(0)) entry.resolve({ status: 'closed', answer: null }); };
    const end = () => {
        if (over) return;
        over = true;
        cancelAge();
        cancelMiss();
        unschedule(timer);
        timer = null;
        abort?.abort();
        abort = null;
        ticket = '';  // a closed view keeps no ticket
        settleCommands();
    };
    // The snapshot comes down while the owner's point on it stays: another replaces it, or the stream stops, and then
    // `say` decides about the point (an ended or refused view lets it go, one that could not be read keeps it).
    const takeDownGuide = () => {
        guideShown = null;
        guideHeld = true;
        guide(null, null, false);
        refreshAge();
    };
    // The Guide is gone: the owner's point on it goes too, also when its snapshot came down before.
    const dropGuide = () => {
        guideWanted = null;
        if (!guideShown && !guideHeld) return;
        guideShown = null;
        guideHeld = false;
        guide(null, null);
        refreshAge();
    };
    const stop = (code) => {
        if (over) return;
        end();
        hold(null);
        paint(null);
        if (guideShown) takeDownGuide();
        say(code);
    };
    const live = () => {
        if (over) return false;
        if (stillShown()) return true;
        end();
        gone();
        return false;
    };
    const next = (ms) => { if (!over) timer = schedule(step, Math.max(0, commands.length ? 0 : ms)); };
    const withinBridge = (answer) => Promise.race([answer, new Promise((resolve) => {
        const handle = schedule(() => resolve(''), timing.bridgeMs);
        const clear = () => unschedule(handle);
        Promise.resolve(answer).then(clear, clear);
    })]);
    const goBlank = (code) => {
        cancelMiss();
        shown = null;
        blanked = false;
        refreshAge();
        hold(null);
        paint(null);
        say(code);
    };
    const blankAnd = (code, ms) => {
        goBlank(code);
        next(ms);
    };
    // `graceMs` after the last answered read Live goes blank, whether what was asked since missed or is still out, or
    // that read's own picture is still being decoded (`code` is what the blank says then). A command that has the turn
    // then loses only the word on control: a slow Point keeps its pictures to land on, and the next read is judged by
    // its own answer. True while that moment is ahead.
    const owe = (code = '') => {
        if (answeredAt === null) return false;
        const left = timing.graceMs - since(answeredAt);
        if (left <= 0) { hold(null); return false; }  // it can run out between a slow decode and the next request
        missTimer ??= schedule(() => {
            missTimer = null;
            if (!live()) return;
            if (commanding) hold(null);
            else goBlank(code || missCode);
        }, left);
        return true;
    };
    // A read that missed says nothing until then.
    const missed = (code) => {
        if (!owe()) return blankAnd(code, timing.unavailableMs);
        missCode = code;
        next(timing.unavailableMs);
    };
    const withholdPictures = () => {
        picturesWithheld();
        guideHeld = false;  // the view has just let its point go
        dropGuide();
        return blankAnd('unavailable', timing.unavailableMs);
    };
    // A request through the member's lane with the current ticket; the ticket first when it is missing or old.
    async function send(run, keep = false) {
        if (!rested) owe();  // whatever goes out may hang
        if (!ticket || since(issuedAt) >= timing.renewMs) {
            let answer = '';
            try { answer = await withinBridge(issue(target)); } catch { answer = ''; }
            if (!live()) return { gone: true };
            if (typeof answer !== 'string' || !TICKET.test(answer)) { stop('refused'); return { gone: true }; }
            ticket = answer;
            issuedAt = mark();
            retried = false;  // each ticket may be asked once more while it reaches the core
        }
        abort = new AbortController();
        const signal = abort.signal;
        let sent = false;  // the request left: a lane run whose signal was already aborted settles without one
        try {
            const answer = await lane(() => {
                sent = !signal.aborted;
                if (sent && keep) abort = null;  // it has left: closing the view no longer cancels it
                return run({ ...target, ticket, signal, lifetimeMs: timing.readMs });
            });
            return live() ? { answer } : { gone: true, sent, answer };
        } catch {
            return live() ? { unreachable: true } : { gone: true, sent };
        } finally { if (abort?.signal === signal) abort = null; }
    }
    // A command's answer as its caller hears it. One the window never answered stays unknown, whatever its status says
    // about the view.
    const commandStatus = ({ status, answer, unconfirmed }) => (unconfirmed ? 'unreachable'
        : status === 409 ? 'ended' : status === 403 ? 'refused'
            : status === 200 && answer ? (answer.ok ? 'ok' : 'declined') : status === 400 ? 'invalid'
                : status === 503 ? 'busy' : 'failed');
    // A 403: early, the ticket is still on its way (asked once more; Live goes blank meanwhile, the Guide and the
    // owner's point stay); a second or a later one refuses the view, and they all go.
    const forbidden = () => {
        if (retried || since(issuedAt) >= timing.propagationMs) return stop('refused');
        retried = true;
        return blankAnd('opening', timing.retryMs);
    };

    async function runCommand(entry, started) {
        const { op, fields } = entry;
        commanding = true;
        const outcome = await send((args) => post({ ...args, after: shown ? shown.seq : 0, op, ...fields }),
            controlCommand(op));
        commanding = false;
        if (outcome.gone) {
            // The view ended meanwhile: an answer that came is still the command's; one that left without an answer
            // is not known to have happened or not.
            const came = outcome.answer;
            return entry.resolve(came ? { status: commandStatus(came), answer: came.answer || null }
                : { status: outcome.sent ? 'unreachable' : 'closed', answer: null });
        }
        if (outcome.unreachable) {
            entry.resolve({ status: 'unreachable', answer: null });
            return next(timing.cadenceMs - since(started));
        }
        const { status, answer, withheld } = outcome.answer || {};
        entry.resolve({ status: commandStatus(outcome.answer || {}), answer: answer || null });
        if (status === 409) return stop('ended');
        if (status === 403) return forbidden();
        if (status === 503 && withheld) return withholdPictures();
        // Each poll follows this answer. A new Guide can reuse the very same still frame between polls.
        if (op === 'clear' && status === 200 && answer?.ok) dropGuide();
        next(timing.cadenceMs - since(started));
    }

    async function fetchGuide(seq, started) {
        let askedAt;
        const outcome = await send((args) => {
            askedAt = mark();
            return post({ ...args, after: 0, op: 'guide', seq });
        });
        if (outcome.gone) return;
        const { status, meta, blob, withheld } = outcome.answer || {};
        if (status === 503 && withheld) return withholdPictures();
        if (outcome.unreachable || status === 503) {
            // Not now: Live goes on at its own pace, and the guide is asked for again a while later.
            guideMissedAt = mark();
            return next(timing.cadenceMs - since(started));
        }
        if (status === 409) return stop('ended');
        if (status === 403) return forbidden();
        if (meta && meta.session !== target.session) return stop('ended');
        if (guideWanted !== seq) return next(0);  // a newer guide was named meanwhile
        if (status === 200 && blob && meta?.seq === seq) {
            let picture = null;
            try { picture = await decode(blob); } catch { picture = null; }
            if (!live()) return void picture?.close?.();
            const [width, height] = sizeOf(picture);
            if (picture && width === meta.width && height === meta.height && guideWanted === seq) {
                guideWanted = null;
                const taken = meta.captured === null ? captureBound(meta, askedAt) : back(mark(), clock() - meta.captured);
                guideShown = { seq, width, height, point: meta.point, ageBase: taken,
                    confirmedBase: confirmedBound(meta, askedAt) };
                guide(picture, aged(meta, guideShown));
                picture.close?.();
                refreshAge();
                return next(timing.cadenceMs - since(started));
            }
            picture?.close?.();
        }
        // Keep reading Live. Only ask for this snapshot again if Live still names it after a short backoff.
        guideWanted = seq;
        guideMissedAt = mark();
        next(timing.cadenceMs - since(started));
    }

    // What a read's facts say about the guide: a new one is asked for, a cleared one goes. Another mark on the same
    // snapshot can stand for newer dates: it is asked for again and stays until that answer comes.
    function followGuide(meta) {
        const named = meta?.guide;
        if (!named) return dropGuide();
        const same = guideShown?.seq === named.seq;
        if (same && ['x', 'y', 'label'].every((key) => named[key] === guideShown.point?.[key])) { guideWanted = null; return; }
        if (guideShown && !same) takeDownGuide();
        if (guideWanted !== named.seq) guideMissedAt = null;  // a guide named anew is asked for at once
        guideWanted = named.seq;
    }

    async function step() {
        timer = null;
        if (!live() || busy) return;
        busy = true;
        try { await turn(); } finally { busy = false; }
    }

    async function turn() {
        const started = mark();
        if (commands.length) return runCommand(commands.shift(), started);
        if (guideWanted !== null && !paused() && (guideMissedAt === null || since(guideMissedAt) >= timing.unavailableMs)) {
            return fetchGuide(guideWanted, started);
        }
        if (paused()) { rested = true; hold(null); return next(timing.idleMs); }
        const stamp = holdStamp();
        const observeHold = (facts) => hold(stamp !== null && stamp === holdStamp() && !paused() ? facts : null);
        let askedAt;
        const outcome = await send((args) => {
            askedAt = mark();
            return read({ ...args, after: shown ? shown.seq : 0 });
        });
        if (outcome.gone) return;
        if (outcome.unreachable) return missed('unreachable');
        const { status, meta, blank, blob, withheld } = outcome.answer || {};
        if (status === 409) return stop('ended');
        if (status === 403) return forbidden();
        if (status === 503) return withheld ? withholdPictures() : missed('unavailable');
        if ((status === 200 || status === 204) && meta && meta.session !== target.session) return stop('ended');
        if (status === 200 || status === 204) { answeredAt = mark(); missCode = 'unreachable'; rested = false; cancelMiss(); }
        if (status === 204 && !meta && blank) {
            // Only entering the blank blanks Live: repeating it would drop and restore the control words every poll.
            if (!blanked) {
                blanked = true;
                shown = null;
                refreshAge();
                paint(null);
                say('blank');
            }
            followGuide(blank);
            guideNote(blank.guide);
            observeHold(blank);
            return next(timing.cadenceMs - since(started));
        }
        if (status === 200 && meta && blob) {
            observeHold(meta);  // at once: decoding can outlast the three seconds for which this word stands
            owe('blank');
            let picture = null;
            try { picture = await decode(blob); } catch { picture = null; }
            if (!live()) return void picture?.close?.();
            cancelMiss();
            const [width, height] = sizeOf(picture);
            if (!picture || width !== meta.width || height !== meta.height) {
                picture?.close?.();
                return blankAnd('unavailable', timing.unavailableMs);
            }
            blanked = false;
            shown = { seq: meta.seq, width, height, windowId: meta.windowId, ageBase: captureBound(meta, askedAt),
                confirmedBase: confirmedBound(meta, askedAt) };
            paint(picture, aged(meta, shown));
            picture.close?.();
            refreshAge();
            followGuide(meta);
        } else if (status === 204) {
            // The same picture with new facts: an age, a guide, an action, the input. Facts that are missing or name
            // another picture are never laid over this one: it goes, and the next ask takes the whole frame.
            const same = meta && shown && meta.seq === shown.seq && meta.windowId === shown.windowId
                && meta.width === shown.width && meta.height === shown.height;
            if (same) {
                shown.ageBase = earlier(shown.ageBase, captureBound(meta, askedAt));
                shown.confirmedBase = later(shown.confirmedBase, confirmedBound(meta, askedAt));
                note(aged(meta, shown));
                refreshAge(); followGuide(meta); observeHold(meta);
            }
            else if (shown) return blankAnd('opening', timing.cadenceMs - since(started));
            else hold(null);
        } else {
            return stop('failed');
        }
        next(timing.cadenceMs - since(started));
    }

    next(0);
    return {
        end, refreshAge,
        get over() { return over; },
        /** Sends one command next (see above); resolves, never rejects. */
        command(op, fields = {}) {
            if (over || !WINDOW_COMMANDS.includes(op) || op === 'guide') return Promise.resolve({ status: 'closed', answer: null });
            return new Promise((resolve) => {
                commands.push({ op, fields, resolve });
                if (!busy && timer !== null) { unschedule(timer); timer = null; next(0); }
            });
        },
    };
}
