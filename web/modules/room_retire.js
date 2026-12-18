/** A Project room that is left keeps its content while it leaves and stays whole while it is away (docs/DESIGN.md §10
 * "Moving between places"; owner 2026-11-03: a return within this page session finds the room where it was left).
 *
 * `retire(pid)` takes the room on screen out of the live instances and marks it leaving: inert, `data-leaving` (the
 * stylesheet lays it over the arriving room), and `leave()` (chat.js: its place kept, no read receipt, not shown). A room
 * already hidden has nothing to show leaving and is put away at once. `settle(pid, inst, put, turn)` ends that once its
 * exit has run (`put`: put away) or when it is reopened meanwhile (`put` false: back among the instances, the same
 * room); a room another one replaced meanwhile is destroyed. Each exit is its own turn (`exits()`): a room reopened and
 * left again is leaving anew, and the end of its earlier exit settles nothing.
 *
 * Away, a room is hidden and quiet: its socket view (`roomSocket`) carries only its own sends' custody, no state
 * snapshot reaches it (chat.js), its reads have stopped and no late read is drawn (chat.js), while its DOM, draft,
 * staged files, disclosures and place stay. A Project room another place replaces (`retire`, `putAway`) also closes the
 * reader or file dialog it opened and pauses what it plays, as when such rooms were destroyed; a room merely suspended
 * (`suspend`: Main behind another page or a Project) keeps both, its caller closing what would cover the next place. A
 * hidden window suspends nothing: the room shown in it stays live, its socket view keeping what comes undrawn
 * (`hold`) for its return (chat.js). The
 * owner's selection in a room is kept here when it leaves (the page has one selection: the next room's would replace it)
 * and given back when it returns. `show(pid)` brings a kept room back: the selection, its frames, and a catch-up read
 * of what it missed, as after a reconnect.
 *
 * Every room visited in this page session stays away, whole, and returns at once (parent decision 2026-11-04: no
 * eviction, no snapshot, no remount): its own owners keep its forms, draft and place. Only the registry's word that its
 * project is going away (`forget`) or the page's end lets one go: at once when it is away, when its exit settles, or on
 * a later projects read once the work only it can finish has ended (staged files, an upload in flight, a send not yet
 * saved: `hasPendingWork`, marked `data-pending-work`). Memory grows with the rooms visited, not with the rooms whose
 * work runs. app.js owns when; this owns what leaving and being away are. */

import { notifyRetainedSelectionReleased, rangeFromEndpoints } from './selection_lifecycle.js';
import { heldOwnerReceipt, isRoutingAck, routingAckBubble } from './chat_history_replay.js';

function keptRanges(page) {
    const selection = page.ownerDocument?.getSelection?.();
    const inside = (node) => Boolean(node && page.contains(node));
    if (!selection?.rangeCount || selection.isCollapsed || !inside(selection.anchorNode) || !inside(selection.focusNode)) return null;
    const ranges = Array.from({ length: selection.rangeCount }, (_, index) => {
        const range = selection.getRangeAt(index);
        return [range.startContainer, range.startOffset, range.endContainer, range.endOffset];
    });
    const [, , end, to] = ranges[0];
    return { ranges, backward: ranges.length === 1 && selection.anchorNode === end && selection.anchorOffset === to };
}

function giveBackRanges(page, ranges, backward) {
    const doc = page.ownerDocument;
    const native = ranges.map(pair => page.contains(pair[0]) && page.contains(pair[2]) && rangeFromEndpoints(doc, pair));
    // Stale, collapsed or out-of-bounds coordinates cannot hold rich repaint forever. Leave the live selection alone.
    if (!native.length || native.some(range => !range || range.collapsed)) return true;
    const selection = doc?.getSelection?.();
    if (!selection) return false;
    if (backward && selection.setBaseAndExtent) {
        const [start, from, end, to] = ranges[0];
        selection.setBaseAndExtent(end, to, start, from);
    } else {
        selection.removeAllRanges();
        for (const range of native) selection.addRange(range);
    }
    return selection.rangeCount > 0 && !selection.isCollapsed;
}

export function createRoomRetirement({ instances, cancelPaint = () => {}, restorePlaces = () => {}, latestState = () => null }) {
    const retiring = new Map();  // pid → the instance leaving the screen
    const turns = new Map();     // pid → which exit that is
    const forgotten = new Set(); // pids the registry says are going away, until their room is let go
    let turn = 0;
    const rememberSelection = (inst) => {
        const saved = inst && !inst.page.hidden && keptRanges(inst.page);
        if (saved) { inst.keptRanges = saved.ranges; inst.keptRangeBackward = saved.backward; }
    };
    const releaseSelection = inst => {
        if (!inst.keptRanges) return;
        inst.keptRanges = null;
        inst.keptRangeBackward = false;
        notifyRetainedSelectionReleased(inst.page.ownerDocument);
    };
    const restoreSelection = (inst) => {
        if (!inst?.keptRanges) return;
        // The shell first exposes the room and releases its layer's inert. WebKit cannot select inside either.
        if (inst.page.closest?.('[inert]') || inst.page.getClientRects && !inst.page.getClientRects().length) return;
        if (giveBackRanges(inst.page, inst.keptRanges, inst.keptRangeBackward)) releaseSelection(inst);
    };
    // A room on screen keeps no copy: its live selection is its own. An ordinary press (selection_lifecycle.js) ends
    // the copies of every shown room; the window shown again (`keepCovered`) those of the rooms no layer covers, as a
    // room under an inert layer holds no live selection and its copy waits for the layer's release. A room away keeps
    // the one it left with.
    const forgetShownSelections = (others = [], { keepCovered = false } = {}) => {
        for (const inst of [...instances.values(), ...others]) {
            if (!inst || inst.ws?.paused || inst.page?.hidden) continue;
            if (!keepCovered || !inst.page?.closest?.('[inert]')) releaseSelection(inst);
        }
    };
    // A room leaving the screen: the selection in it is kept, then it leaves (chat.js), its socket view goes away.
    const leave = (inst) => {
        if (!inst || inst.ws?.paused) return;
        rememberSelection(inst);
        inst.leave?.();
        inst.ws?.pause?.();
    };
    // Main has the same lifetime as a retained Project, but the shell owns its visibility (also while covered).
    const show = (inst) => {
        if (!inst) return;
        delete inst.page.dataset.pendingWork;
        inst.stay?.();
        restorePlaces(inst.page);
        // The shell restores selection after its layer has released inert and returned focus. Restoring here
        // loses it again when WebKit handles that focus change (Main can be visible behind a docked Project).
        if (!inst.ws?.paused) return;
        inst.ws.resume();
        inst.page.dispatchEvent?.(new Event('ouro:feed-width-settled', { bubbles: true }));
        const state = latestState();
        if (state) inst.hydrateStateSnapshot?.(state, 0);
    };
    const setLeaving = (inst, leaving) => {
        // WebKit drops a range when its room becomes inert. Keep the place and selection before that write.
        if (leaving) leave(inst);
        inst.page.inert = leaving;
        if (leaving) inst.page.dataset.leaving = ''; else { delete inst.page.dataset.leaving; inst.stay?.(); }
    };
    const destroy = (pid) => {
        const inst = instances.get(pid);
        instances.delete(pid);
        forgotten.delete(pid);
        cancelPaint(pid, inst);
        restorePlaces.forget?.(inst?.page);
        inst?.destroy?.();
    };
    // Every room going away that is away now (not leaving, not shown) and holds no work only it can finish is let go;
    // one still leaving waits for its exit to settle, a pid with no room any more is done.
    const release = () => {
        for (const pid of forgotten) {
            const inst = instances.get(pid);
            if (!inst && !retiring.has(pid)) forgotten.delete(pid);
            else if (inst?.page.hidden && !inst.hasPendingWork?.()) destroy(pid);
        }
    };
    // Another place replaces the room on screen: the reader or file dialog it opened closes and what it plays pauses.
    const replaced = (inst) => {
        rememberSelection(inst);
        inst.closeTransient?.(true);
    };
    // A room that has left the screen: hidden and kept for its return, its boxes' scrolls still waiting for their frame
    // read first (page_places.js: a box out of sight reads none).
    const away = (inst) => {
        restorePlaces.take?.();
        inst.page.hidden = true;
        if (inst.hasPendingWork?.()) inst.page.dataset.pendingWork = '1';
    };
    const rooms = {
        suspend: leave,
        restore: show,
        rememberSelection,
        restoreSelection,
        forgetShownSelections,
        retiring,
        exits: () => [...retiring].map(([pid, inst]) => [pid, inst, turns.get(pid)]),
        retire(pid) {
            const inst = instances.get(pid);
            if (!inst?.page || inst.page.hidden) { rooms.putAway(pid); return; }
            instances.delete(pid);
            cancelPaint(pid, inst);
            replaced(inst);
            setLeaving(inst, true);
            retiring.set(pid, inst);
            turns.set(pid, ++turn);
        },
        settle(pid, inst = retiring.get(pid), put = true, at = turns.get(pid)) {
            if (!inst || retiring.get(pid) !== inst || turns.get(pid) !== at) return;
            retiring.delete(pid);
            turns.delete(pid);
            if (instances.has(pid)) {
                restorePlaces.forget?.(inst.page);
                inst.destroy?.();
            } else if (!put) {
                instances.set(pid, inst);
                setLeaving(inst, false);
            } else {
                instances.set(pid, inst);
                // Put away straight from its exit: still left (no `stay`), no longer drawn as leaving.
                inst.page.inert = false;
                delete inst.page.dataset.leaving;
                away(inst);
            }
            release();  // a room whose project went away during its exit is let go now
        },
        // A room on screen leaves without motion; one already away stays as it is.
        putAway(pid) {
            const inst = instances.get(pid);
            if (!inst) return;
            cancelPaint(pid, inst);
            if (inst.page.hidden) return;
            replaced(inst);
            leave(inst);
            away(inst);
        },
        // Back on screen (app.js, once it is shown): its inner boxes' scroll, its selection, then its frames and the
        // catch-up read. A room shown is wanted again: a going-away word before this no longer lets it go.
        show(pid) {
            forgotten.delete(pid);
            show(instances.get(pid));
        },
        // The registry says these projects are going away (app.js, on every projects read; never mere absence from a
        // bounded list): a room kept for one has nothing to return to. Called with none, it lets go the rooms said
        // earlier whose exit or work has ended since. The only release before the page ends.
        forget(...pids) {
            for (const pid of pids) forgotten.add(pid);
            release();
        },
    };
    return rooms;
}

/** A room back on screen or reconnected reads what it missed (DESIGN "History edges"). A read still out after the
 * bound a loading state waits for (300 ms) is said in the room's status (`active`, then `changed()`): the last known
 * state is not passed as now. `begin(current, read)` arms the bound for `read` (`current()` false: the room left
 * meanwhile). `reading` shares that work and `settled(current)` waits it out, a later reconnect's read too; `owed`
 * separately survives failure and the interval before begin. Leaving, disconnecting and beginning a reconnect record
 * the latest requested history version. Only an admitted newer read that was not cut short (`confirmWindow` takes its
 * answer: a refused source or a projection fault leaves rows out, CLIENT_CONTRACT "Reading history") discharges that
 * absence, however a page bounds it; a late pre-disconnect response cannot. A disconnect, and the read beginning a
 * reconnect or a return (a room away on a live connection hears no start or end frame either), mark the sends still
 * waiting: only a later admitted read carrying the host's own row for one (`answeredOwnerIds`) ends that wait; in a
 * window that missed nothing the live start does. An older page can answer for its exact send without
 * confirming freshness of the window. `confirmWindow` returns whether the read was
 * whole; a fault owes repair even without an absence. `end` ends only the matching read's
 * feedback; `cancel` records absence. `retry` distinguishes an unconfirmed attempt from absence alone. */
const cutWindow = ({ reason_code: refused, window } = {}) => Boolean(refused)
    || Boolean(window?.truncated_by?.some?.(cause => String(cause).endsWith('_projection_failed')));
const degradedWindow = (data = {}) => cutWindow(data)
    || Boolean(data.window?.truncated_by?.some?.(cause => String(cause).endsWith('_source_unavailable')));

/** Local owner rows in a drawn history window by which the host answers for a pending send: its dispatch entered
 * (`ingress_dispatched`), or, its process having ended, no dispatch fact at all, an outcome unknown that the bubble says
 * as its delivery doubt (chat_attachments.js `settle`). `ingress_pending` is no answer: the running host still owes the
 * start, and its live frame ends the wait. */
export function answeredOwnerIds(rows, pending, { chatId, sessionId, localOwnerRow }) {
    if (!pending?.size || !Array.isArray(rows)) return [];
    const matched = [];
    for (const row of rows) {
        if (row?.role !== 'user' || row.is_progress || row.declared_author) continue;
        if (row.ingress_accepted !== true || row.ingress_pending === true) continue;
        const id = String(row.client_message_id || '');
        const entry = id && pending.get(id);
        if (!entry || !localOwnerRow(row)) continue;
        if (row.chat_id != null && Number(row.chat_id) !== chatId) continue;
        if (row.source && row.source !== 'web') continue;
        if (row.sender_session_id != null && row.sender_session_id !== sessionId) continue;
        if (entry.rowAddress && row.row_address != null && row.row_address !== entry.rowAddress) continue;
        matched.push(id);
    }
    return matched;
}

export function createCatchUp(changed, bound = 300, pending = null, owner = null) {
    let timer = null, active = false, reading = null, gate = null, after = null, failed = false, awaited = null;
    let readVersion = 0, newestRequest = 0;
    const stop = () => { clearTimeout(timer); timer = null; };
    const wake = () => { const current = gate; gate = null; current?.resolve(); };
    const arm = (read) => {
        wake();
        if (!read) return;
        let resolve;
        const promise = new Promise((done) => { resolve = done; });
        gate = { promise, resolve };
        if (typeof read.then === 'function') read.then(() => { if (reading === read) wake(); }, () => { if (reading === read) wake(); });
    };
    const markDisconnected = (requested) => {
        if (!pending) return;
        for (const entry of pending.values()) {
            if (!entry.queued) entry.disconnectedAfter = Math.max(entry.disconnectedAfter ?? -1, requested);
        }
    };
    const settleSends = (version, confirmedIds = null) => {
        if (!pending || !(version > 0) || !confirmedIds) return false;
        const confirmed = confirmedIds instanceof Set ? confirmedIds : new Set(confirmedIds);
        if (!confirmed.size) return false;
        let settled = false;
        for (const id of confirmed) {
            const entry = pending.get(id);
            if (entry && entry.disconnectedAfter != null && version > entry.disconnectedAfter) {
                pending.delete(id);
                settled = true;
            }
        }
        return settled;
    };
    const confirmSends = ({ recentVersion }, rows) =>
        settleSends(recentVersion, owner ? answeredOwnerIds(rows, pending, owner()) : rows);
    return {
        stampRead(newest) {
            readVersion += 1;
            if (newest) newestRequest = readVersion;
            return readVersion;
        },
        get newestRequest() { return newestRequest; },
        get active() { return active; },
        get reading() { return reading; },
        get wait() { return gate?.promise || null; },
        // A jump may need the return's paint. Leave the reader where a later gesture or focus change took them.
        forJump(position) {
            if (!gate) return null;
            const at = position.generation, focus = document.activeElement;
            return gate.promise.then(() => position.generation === at && document.activeElement === focus);
        },
        // A real reconnect's own whole read, still to come or out: the room's other reads wait for it, then read only
        // what is left (a return shares its paint receipt's read instead).
        get reconnecting() { return awaited && awaited === reading ? gate?.promise || null : null; },
        get owed() { return after !== null; },
        get retry() { return after !== null && failed && !reading; },
        wouldConfirm(data = {}) {
            return !cutWindow(data) && (after === null || (!degradedWindow(data) && data.recentVersion > after));
        },
        trackSend(id, queued = false) {
            if (!pending || !id) return;
            pending.set(id, { clientMessageId: id, timestamp: Date.now(), queued: Boolean(queued) });
        },
        flushSend(id) {
            const entry = pending?.get(String(id || ''));
            if (entry) entry.queued = false;
        },
        confirmPage(data, rows) { if (!degradedWindow(data) && confirmSends(data, rows)) changed(); },
        confirmWindow(data = {}, rows = null) {
            const { recentVersion } = data;
            const cut = cutWindow(data);
            const degraded = degradedWindow(data);
            if (cut) after = Math.max(after ?? 0, recentVersion);
            else if (!degraded && recentVersion > after) after = null;
            failed = after !== null;
            if (!degraded) confirmSends(data, rows);
            return !cut && !(degraded && after !== null);
        },
        async settled(current) { while (current() && gate) await gate.promise; },
        begin(current, read = null, requested = readVersion, reconnect = false) {
            stop();
            after = requested;
            reading = read;
            awaited = reconnect ? read : null;
            markDisconnected(requested);  // a return on a live connection missed the same frames
            arm(read);
            timer = setTimeout(() => { timer = null; if (current()) { active = true; changed(); } }, bound);
        },
        end(read = null) {
            if (read !== reading) return;
            stop(); reading = null; awaited = null; wake();
            if (read) failed = after !== null;
            if (active || read && failed) { active = false; changed(); }
        },
        cancel(requested = readVersion, disconnected = false) {
            stop(); failed ||= Boolean(reading); active = false; reading = null; awaited = null; wake(); after = requested;
            if (disconnected) markDisconnected(requested);
        },
    };
}

// What a room away still hears: the outcome of its own sends (the socket queue wrote or dropped one, the host echoed
// and saved one, a restart asks for a send again, the socket closed before one was saved) and its tasks' incidents,
// which toast once page-wide and are never drawn away (chat.js). Everything else waits for its return; what it heard
// is drawn then too.
const CUSTODY = {
    outbound_sent: () => true,
    outbound_dropped: () => true,
    close: () => true,
    chat: (msg) => msg?.role === 'user' || msg?.system_type === 'initialization_notice'
        || Boolean(msg?.is_progress && msg.task_incident),
};

// A room in a hidden window (`hold`) keeps, once per frame, what its own handlers would draw (`admits`, the room's own
// routing, asked before anything is counted), up to a bound past which it keeps only the socket's own `open` and
// `connection_profile`, in their order. Its sends' outcome it hears at once, the host's echo of a sent row too
// (`receipt`: settled, not drawn, so a close cannot doubt a saved send); a close ends what it kept (the reconnect after
// it reads the whole newest page). A frame not proven of the socket and serving profile it is shown on (no socket, no
// scope, another one) is never given to the room: like the bound, it leaves a gap its next read covers.
const HOLD_FRAMES = 500, HOLD_CHARS = 4_000_000;
const AT_ONCE = new Set(['outbound_sent', 'outbound_dropped', 'close']);
const LIFECYCLE = new Set(['open', 'connection_profile']);
const weigh = (msg) => { try { return JSON.stringify(msg)?.length || 0; } catch { return HOLD_CHARS; } };

/** What a room shown in a hidden window keeps for its return (`roomSocket.hold`), asked before anything is counted:
 * only what its own handlers would draw. Its thread's rows, deliveries and typing (`thread`: chatThreadAccepts, with
 * Main's legacy and portal routes), its tasks' log frames (`log`), a change to a card or question it shows or kept
 * during this hold (`seen`, the hold's own), by identity. Another room's frames and the relay to module widgets
 * (`message`) are not kept, as when a hidden window suspended the room. What it could not keep but owes a read for (a
 * question changed elsewhere, a state snapshot: `owe`) it reads once on its return (`owed`). */
export function createHeldAdmission({ feed, chatId = 1, thread, log, showsQuestion, row = () => {}, routingSend = () => false }) {
    let owed = false;
    const question = (msg) => JSON.stringify([String(msg?.task_id || ''), String(msg?.quiz?.quiz_id || msg?.quiz_id || '')]);
    return {
        admits(event, msg, seen = {}) {
            const cards = seen.cards ||= new Set(), questions = seen.questions ||= new Set();
            switch (event) {
            case 'message': return false;
            // A row naming a question it draws (its card, Main's pointer to a Project's) keeps that question's changes too.
            case 'chat': case 'quiz':
                if (!thread(msg)) return false;
                if (msg.role === 'user') heldOwnerReceipt(seen, msg, chatId, true);
                row(msg, seen);
                if (msg?.quiz_id || msg?.quiz?.quiz_id) questions.add(question(msg));
                return true;
            case 'typing': case 'photo': case 'video': case 'document': case 'links': return thread(msg);
            case 'card': return thread(msg) && Boolean(cards.add(String(msg?.card?.card_id || '')));
            case 'card_state': {
                const id = String(msg?.card?.card_id || '');
                return Boolean(id) && (cards.has(id) || [...feed.querySelectorAll('[data-card-id]')].some(n => n.dataset.cardId === id));
            }
            case 'quiz_state': return questions.has(question(msg)) || showsQuestion(msg) || (owed = true, false);
            case 'log': return Boolean(msg?.data) && log(msg, seen);
            case 'message_annotation': {
                if (!isRoutingAck(msg)) return false;
                const own = thread(msg);
                if (!own && chatId === 1) return false;
                return Boolean(routingAckBubble(feed, msg, chatId, own)) || (own && routingSend(msg))
                    || ((own || msg.source_row_address && Number.isInteger(msg.chat_id) && msg.chat_id > 0)
                        && heldOwnerReceipt(seen, msg, chatId));
            }
            default: return true;
            }
        },
        owe() { owed = true; },
        owed() { const was = owed; owed = false; return was; },
    };
}

/** A window's look-aways (chat.js). A hide, show, blur or focus ends a look (`look`, chat_decision). A hide, or a blur out
 * of the page (not into a frame of it), starts a look-away; the show or the focus that ends it reads once (`back`, told
 * whether the kept frames gave an open): a focus after a show, or a hide after a blur, adds none. */
export function createLookAway({ look, back }) {
    let away = false, frameBlur = null;
    const cancel = () => { clearTimeout(frameBlur); frameBlur = null; };
    const end = (opened) => { if (away) { away = false; back(opened); } };
    return {
        hide() { cancel(); away = true; look(); },
        show(opened) { cancel(); look(); away = true; end(opened); },
        blur(doc) {
            cancel();
            const lost = () => { if (!away && doc.hasFocus?.() !== true) { away = true; look(); } };
            // Check after the focus dispatch: a selected frame does not prove the top document kept focus.
            if (doc.activeElement?.tagName === 'IFRAME') frameBlur = setTimeout(lost, 0);
            else lost();
        },
        focus(doc) { cancel(); look(); if (!doc.hidden) end(false); },
        reset() { cancel(); away = false; },
    };
}

/** A Project room's own view of the page's one socket (app.js). Away (`pause`), its subscriptions are released but for
 * its sends' custody; back (`resume`), they are taken again and, with the socket open, the room hears `open` as after a
 * reconnect (`previouslyConnected`), marked `resumed` so the return's paint request can share its catch-up read. A
 * real socket reconnect has no such mark and still owes a read newer than one it interrupted. In a hidden window
 * (`hold(admits)`) the room draws nothing; shown (`release`), what it kept reaches its handlers in order, before any
 * read (chat.js `handleVisibility`), and it says whether the room heard an open. */
export function roomSocket(ws) {
    const subscriptions = new Set();
    // held: { frames: [[event, msg, socket, scope]], chars, gap, admits, last, seen }
    let paused = false, held = null;
    const proof = () => [ws.ws, ws.servingProfileScope?.() || ''];
    const start = (admits, receipt) => ({ frames: [], chars: 0, gap: false, admits, receipt, last: null, seen: {} });
    const keep = (event) => (msg) => {
        // Every subscription of one event hears the same frame: it is asked about and counted once.
        if (!held || held.last?.[0] === event && held.last[1] === msg) return;
        held.last = [event, msg];
        if (event === 'chat' && (msg?.role === 'user' || msg?.system_type === 'initialization_notice')) held.receipt?.(msg);
        if (!LIFECYCLE.has(event)) {
            if (held.gap || !held.admits(event, msg, held.seen)) return;
            held.chars += weigh(msg);
            if (held.frames.length >= HOLD_FRAMES || held.chars > HOLD_CHARS) {
                held.frames = held.frames.filter(([kept]) => LIFECYCLE.has(kept)); held.gap = true; return;
            }
        }
        held.frames.push([event, msg, ...proof()]);
    };
    const attach = (sub) => {
        const custody = paused ? CUSTODY[sub.event] : null;
        const fn = custody ? (msg) => custody(msg) && sub.fn(msg)
            : !held || !AT_ONCE.has(sub.event) ? (held ? keep(sub.event) : sub.fn)
                : sub.event === 'close' ? (msg) => { if (held) held = start(held.admits, held.receipt); sub.fn(msg); } : sub.fn;
        sub.off = paused && !custody ? null : ws.on(sub.event, fn);
    };
    const reattach = () => {
        for (const sub of subscriptions) { sub.off?.(); attach(sub); }
    };
    return {
        get ws() { return ws.ws; },
        get socket() { return ws; },  // the page's own socket, for what outlives the room's view of it (a live call)
        get paused() { return paused; },
        get holding() { return Boolean(held); },
        send: (...args) => ws.send(...args),
        isConnected: () => !paused && ws.isConnected?.() !== false,
        serverAnswersWhileDown: () => !paused && ws.serverAnswersWhileDown?.() === true,
        previouslyConnected: () => ws.previouslyConnected?.() === true,  // the page's history, never paused
        // The page's profile proofs, never paused: without them the per-room gates in chat.js
        // (history paint, live frames, reads, the saved text preview) read false through the room's own socket view
        // (#3294; the preview's gate went dark when only the page socket learned it, #4149).
        foreignProfile: () => ws.foreignProfile?.() === true,
        servingProfileScope: () => ws.servingProfileScope?.() || '',
        canShowSavedProfile: () => ws.canShowSavedProfile?.() === true,
        on(event, fn) {
            const sub = { event, fn, off: null };
            subscriptions.add(sub);
            attach(sub);
            return () => { sub.off?.(); subscriptions.delete(sub); };
        },
        pause() {
            held = null;
            if (paused) return;
            paused = true;
            reattach();
        },
        // Armed away too (a return while hidden: chat.js `stay` precedes `resume`); a later pause drops it.
        hold(admits = () => true, receipt = null) {
            if (held) return;
            held = start(admits, receipt);
            reattach();
        },
        release() {
            if (!held) return false;
            const { frames } = held;
            let { gap } = held, opened = false;
            held = null;
            reattach();
            if (ws.foreignProfile?.() === true) return false;  // another profile serves now: the page reloads
            const [socket, scope] = proof();
            for (const [event, msg, from, as] of frames) {
                // Only a positive match is given: the socket it came on is the one shown on, under the same serving profile.
                // No socket or no scope proves nothing (a live frame of an unscoped page still passes, ws.js); an open precedes
                // its socket's profile: that socket's own, whatever scope it came under.
                if (!from || from !== socket || event !== 'open' && (as !== scope || !as && !LIFECYCLE.has(event))) {
                    gap = true; continue;
                }
                opened ||= event === 'open';
                for (const sub of [...subscriptions]) if (sub.event === event && subscriptions.has(sub)) sub.fn(msg);
            }
            // An open it gives reads the whole newest page now. A room that hears none but lost frames (past its bound, or
            // of another socket or profile) returns as from away, reading what it missed once.
            if (gap && !opened && ws.isConnected?.() !== false) {
                opened = true;
                for (const sub of [...subscriptions]) if (sub.event === 'open') sub.fn({ previouslyConnected: true, resumed: true });
            }
            return opened;
        },
        resume() {
            if (!paused) return;
            paused = false;
            reattach();
            if (ws.isConnected?.() === false) return;
            const open = { previouslyConnected: true, resumed: true };
            if (held) return void held.frames.push(['open', open, ...proof()]);  // heard when shown (`release`)
            for (const sub of [...subscriptions]) if (sub.event === 'open') sub.fn(open);
        },
    };
}
