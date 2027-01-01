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
 * Away, a room is hidden and quiet: its socket view (`roomSocket`) carries only its own sends' custody and keeps, undrawn
 * for its return, the rows the host showed before writing them and their receipts (chat.js `keeps`), no state
 * snapshot reaches it (chat.js), its reads have stopped and no late read is drawn (chat.js), while its DOM, draft,
 * staged files, disclosures and place stay. Main, the room returned to most, also keeps undrawn what it would draw
 * (`keeps`, as in a hidden window): back, it draws that at once and reads only what it could not keep, what failed or
 * what it still owed (chat.js `back`). A Project room another place replaces
 * (`retire`, `putAway`) also closes the
 * reader or file dialog it opened and pauses what it plays, as when such rooms were destroyed. A room only covered
 * (`suspend`: Main under a Project, either room under a phone's open place) stays where it was on screen and keeps both,
 * its caller closing what would lie over the app; a Project covered so keeps every delivery, as Main does, and what was
 * opened in a room stays open under a place (`'place'`). Really left while it rests so, it becomes an ordinary room away. A
 * hidden window suspends nothing: the room shown in it stays live, its socket view keeping what comes undrawn
 * (`hold`) for its return (chat.js). The
 * owner's selection in a room is kept here when it leaves (the page has one selection: the next room's would replace it)
 * and given back when it returns. `show(pid)` brings a kept room back: the selection, its frames, and a catch-up read
 * of what it missed, as after a reconnect.
 *
 * A room on screen can also lie under something: an open place, or, Main, a Project that takes its whole column. That is
 * said to it (`cover`) apart from whether it goes on living there (`suspend`, `restore`; app.js answers both).
 *
 * Every room visited in this page session stays away, whole, and returns at once (parent decision 2026-11-04: no
 * eviction, no snapshot, no remount): its own owners keep its forms, draft and place. Only the registry's word that its
 * project is going away (`forget`) or the page's end lets one go: at once when it is away, when its exit settles, or on
 * a later projects read once the work only it can finish has ended (staged files, an upload in flight, a send not yet
 * saved: `hasPendingWork`, marked `data-pending-work`). Memory grows with the rooms visited, not with the rooms whose
 * work runs. app.js owns when; this owns what leaving and being away are. */

import { notifyRetainedSelectionReleased, rangeFromEndpoints } from './selection_lifecycle.js';
import { addressedRoomIds } from './chat_activity.js';
import { heldOwnerReceipt, isRoutingAck, pendingRowKey, routingAckBubble } from './chat_history_replay.js';
import { isRowReceipt } from './chat_row_receipts.js';
import { isChatProgressCompanion } from './log_events.js';
import { nextRevisionOrder } from './chat_timeline_order.js';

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

export function createRoomRetirement({ instances, cancelPaint = () => {}, restorePlaces = () => {}, latestSnapshot = () => null }) {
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
    // the one it left with, a covered one the one it was covered with: a press elsewhere on the page is none in it.
    const forgetShownSelections = (others = [], { keepCovered = false } = {}) => {
        for (const inst of [...instances.values(), ...others]) {
            if (!inst || inst.ws?.paused || inst.page?.hidden || inst.page?.dataset?.covered !== undefined) continue;
            if (!keepCovered || !inst.page?.closest?.('[inert]')) releaseSelection(inst);
        }
    };
    // A room leaving the screen: the selection in it is kept, then it leaves (chat.js), its socket view goes away but for
    // the frames it keeps (`keeps`): its usual deliveries where something only covers it (`under`), or, a Project another
    // place replaces, its pending rows and their save receipts, also when it rested covered until then (`rests`).
    const leave = (inst, under = '') => {
        if (!inst || (inst.ws?.paused && (under || !inst.rests))) return;
        rememberSelection(inst);
        inst.rests = Boolean(under);
        inst.leave?.(under);
        const keeps = under ? inst.keeps : inst.keeps?.pending;
        inst.ws?.pause?.(keeps?.admits, keeps?.receipt);
    };
    // Main has the same lifetime as a retained Project, but the shell owns its visibility (also while covered).
    const show = (inst, showEvent) => {
        if (!inst) return;
        delete inst.page.dataset.pendingWork;
        inst.stay?.();
        restorePlaces(inst.page);
        // The shell restores selection after its layer has released inert and returned focus. Restoring here
        // loses it again when WebKit handles that focus change (Main can be visible behind a docked Project).
        if (!inst.ws?.paused) return;
        inst.ws.resume();
        inst.back?.(showEvent);  // kept frames draw before the census below (chat.js)
        inst.page.dispatchEvent?.(new Event('ouro:feed-width-settled', { bubbles: true }));
        const snapshot = latestSnapshot();
        if (snapshot?.data) inst.hydrateStateSnapshot?.(snapshot.data, 0, snapshot.dispatchOrder);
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
        suspend: (inst, under = 'room') => leave(inst, under),
        restore: show,
        rememberSelection,
        restoreSelection,
        forgetShownSelections,
        retiring,
        exits: () => [...retiring].map(([pid, inst]) => [pid, inst, turns.get(pid)]),
        // Something came to lie over a room on screen, or it lifted. Only a changed answer is told: `data-covered` on the
        // room's page and, from there, `ouro:room-covered` to its own modules, which listen at that root. Its selection is
        // kept first, as what covers the room takes the focus (which ends one in WebKit); nothing in it closes.
        cover(inst, covered) {
            if (!inst || (inst.page.dataset.covered !== undefined) === covered) return;
            if (covered) rememberSelection(inst);
            if (covered) inst.page.dataset.covered = ''; else delete inst.page.dataset.covered;
            inst.page.dispatchEvent?.(new CustomEvent('ouro:room-covered', { bubbles: true }));
        },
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
 * bound a loading state waits for (300 ms) is said in the room's status (`active`, then `changed()`) when recovering.
 * `begin(current, read)` arms that bound; `track` shares a quiet check without claiming a gap. Both provide `reading`,
 * and `settled(current)` waits it out, a later reconnect's read too. `noteUnread` keeps ↓ pending for known arrivals
 * without claiming the reader moved. `owed`
 * and the debt's reconnect cause survive failure and the interval before begin. Leaving, disconnecting and beginning
 * a reconnect record the latest requested history version. Only an admitted newer read (`confirmWindow` takes its
 * answer: a refused source or a projection fault leaves rows out, CLIENT_CONTRACT "Reading history") discharges that
 * absence, however a page bounds it; a late pre-disconnect response cannot. A disconnect, and the read beginning a
 * reconnect or recovery (a Project left behind can miss start and end frames even on a live socket), mark the sends still
 * waiting: only a later admitted read carrying the host's own row for one (`answeredOwnerIds`) ends that wait; in a
 * window that missed nothing the live start does. An older page can answer for its exact send without
 * confirming freshness of the window. `confirmWindow` returns whether the read was
 * whole; a fault owes repair even without an absence. `end` ends only the matching read's
 * feedback; `cancel` records absence. `retry` distinguishes an unconfirmed attempt from absence alone. */
const cutWindow = ({ reason_code: refused, window } = {}) => Boolean(refused)
    || Boolean(window?.truncated_by?.some?.(cause => String(cause).endsWith('_projection_failed')));
const degradedWindow = (data = {}) => cutWindow(data)
    || Boolean(data.window?.truncated_by?.some?.(cause => String(cause).endsWith('_source_unavailable')));

// Keep individual ids up to this bound. One more is enough to owe the shared read even if every retained card arrives:
// forgetting the oldest id instead could hide the only work still missing when a long outage ends.
const UNSEEN_WORK_MAX = 200;

/** The transport owns the occurrence of a gap; the card owns what that means for its count (`note`) and whether it still
 * waits for proof (`owes`). Running work in the census (`active`: id → its row) and no card here waits for it too: its
 * frames may have been missed, and only the journal counts them. The census counts a call once its result is delivered,
 * so work still in its first call says 0, also while a budget pause waits for that result. A row of late work alone does
 * not establish that its stored answer is on the newest page, so it asks for nothing; the fresh final of work seen
 * running before can still be there, among its own transcript rows. `read` comes from an open that sends no covering
 * read of its own (createRoomHistoryReturn). It asks for the episode's one quiet read, again for each later card or
 * census with something to prove, until `claim` takes it. `ran` keeps the id of all such work until then: with no socket
 * to say so, the next census can drop its row or list only late work, and a card drawn for it answers for itself unless
 * its page was cut and left it a minimum (`waits`). A census before the page's first open is kept as well, for the one
 * that names a failed setup; any other lets it go. */
export function roomToolGaps(ws, cards, note, write, owes, active) {
    const ran = new Set();
    let order, proof = null;
    const drop = () => { proof = null; ran.clear(); };
    // Listed work waits while it has no card here, or one whose count is still a minimum: a cut page asked for after the
    // gap draws that card without its journal and marks it by its own order (`covered`), which is not this gap's.
    const waits = (id) => { const card = cards.get(id); return !card || owes(card, card.toolsGap); };
    const look = () => {
        for (const [id, work] of active()) {
            if (ran.size > UNSEEN_WORK_MAX) break;
            if (waits(id) && !work.late_work
                && (work.tool_calls > 0 || ['working', 'budget_pausing'].includes(work.phase))) ran.add(id);
        }
    };
    const unseen = () => ran.size > UNSEEN_WORK_MAX || [...ran].some(waits);
    const owing = () => Boolean(proof) && ([...cards.values()].some(card => owes(card, order)) || unseen());
    const mark = (read = null) => {
        order = nextRevisionOrder();
        if (read) { proof = read; look(); } else drop();
        write(() => {
            let changed = false;
            for (const card of cards.values()) changed = note(card, order) || changed;
            return changed;
        });
    };
    return { mark, recovering: () => Boolean(order), owing,
        // Taken as the read is sent, not when another is asked for: a ↓ the reader dropped proved nothing. An opening read
        // sent after the gap (`sent`) spends it even with nothing to prove yet, as a cold room's first read does.
        claim(sent = false) {
            const due = owing();
            if (due || sent) drop();
            return due;
        },
        // An open that reads for itself (no `read`) takes the place of an attempt not yet spent, and one that missed
        // nothing has nothing to prove.
        open(deliveryGap, read) { if (deliveryGap && !ws.replayingGap) mark(read); else drop(); },
        // Existing cards keep their own debt. A cold card drawn from post-gap bytes does not inherit it; whether the read
        // that drew it (`drawnBy`) brought its journal is known once that page is drawn (`covered`). One that older bytes
        // draw already ended keeps its exact count; whether it owes (a wait left open) is weighed once it is whole.
        created(card, terminal, readOrder) {
            if (readOrder > (order ?? 0)) { if (!terminal) card.drawnBy = readOrder; }
            else if (order) { if (!terminal) note(card, order); proof?.(); }
        },
        listed() {
            if (!proof && ws.previouslyConnected?.() !== false) return;
            look();
            if (proof && unseen()) proof();
        },
        // The admitted newest page (`newest`) closes this delivery episode for future cards, not their journal proofs; no
        // other page does. One that left rows out closes nothing, and a card any page drew without its task's journal
        // (`rows`) counts a minimum until a later read or its end proves more. That debt is the card's own, not this
        // episode's: by itself it asks for no read, only once a census has listed its work as running (`waits`).
        covered(data, rows = [], newest = true) {
            if (!degradedWindow(data)) {
                if (newest && data.readOrder > order) { order = undefined; drop(); }
                return;
            }
            const told = new Set(rows.filter(row => row.tool_evidence?.coverage).map(row => row.task_id));
            for (const card of cards.values()) {
                if (card.drawnBy === data.readOrder && !told.has(card.groupId)) note(card, data.readOrder);
            }
        },
    };
}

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
    let timer = null, active = false, reading = null, gate = null, after = null, failed = false, reconnectOwed = false;
    let readVersion = 0, newestRequest = 0;
    const unread = new Set();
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
    const track = (read) => { stop(); reading = read; arm(read); };
    const settled = async (current) => { while (current() && gate) await gate.promise; };
    const owe = (requested = readVersion, reconnect = false) => {
        after = Math.max(after ?? 0, requested);
        reconnectOwed ||= reconnect;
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
        newestAfter(requested) { return newestRequest > Math.max(requested, after ?? 0); },
        get active() { return active; },
        get reading() { return reading; },
        get wait() { return gate?.promise || null; },
        // A jump may need the return's paint. Leave the reader where a later gesture or focus change took them.
        forJump(position, pending, stillHere = () => true) {
            if (!gate && !pending) return null;
            const at = position.generation, focus = document.activeElement;
            const current = () => stillHere() && position.generation === at && document.activeElement === focus;
            return (gate ? settled(current) : Promise.resolve(pending).then(() => settled(current))).then(current);
        },
        get unreadPending() { return unread.size > 0; },
        // ↓ tells the reader about a known arrival while its coverage is being read. This isn't a viewport claim.
        noteUnread(read) {
            if (!read || unread.has(read)) return;
            unread.add(read);
            if (unread.size === 1) changed();
            const done = () => { if (unread.delete(read) && !unread.size) changed(); };
            read.then(done, done);
        },
        // A real reconnect's own whole read, still to come or out: the room's other reads wait for it, then read only
        // what is left (a return shares its paint receipt's read instead).
        get reconnecting() { return reconnectOwed ? gate?.promise || null : null; },
        get reconnectOwed() { return reconnectOwed; },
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
            if (cut) owe(recentVersion);
            else if (!degraded && recentVersion > after) { after = null; reconnectOwed = false; }
            failed = after !== null;
            if (!degraded) confirmSends(data, rows);
            return !cut && !(degraded && after !== null);
        },
        // An unread opening lands once, on what its receipt can vouch for: when its read ends with a recovery still out,
        // it waits here for that recovery to end, answered or not (chat.js `readReceipt`). Other receipts do not wait.
        settled,
        owe,  // require newer bytes without treating a not-yet-started recovery as an attempt
        track,  // a quiet return or initial opening shares its read without creating a gap
        begin(current, read = null, requested = readVersion, reconnect = false) {
            owe(requested, reconnect);
            markDisconnected(requested);  // a return on a live connection missed the same frames
            track(read);
            timer = setTimeout(() => { timer = null; if (current()) { active = true; changed(); } }, bound);
        },
        end(read = null) {
            if (read !== reading) return;
            stop(); reading = null; wake();
            if (read) failed = after !== null;
            if (active || read && failed) { active = false; changed(); }
        },
        cancel(requested = readVersion, disconnected = false, kept = false) {
            if (!kept || after !== null && reading) { failed ||= Boolean(reading); owe(requested); }
            stop(); active = false; reading = null; wake(); unread.clear();
            reconnectOwed ||= disconnected;
            if (disconnected) markDisconnected(requested);
        },
    };
}

/** History at a connection or look boundary: what a room asks for then, one canonical read at most. */
export function createRoomHistoryReturn({ ws, connected, isHidden, catchUp, toolGaps, profile, visit, succeeded, inFlight, read, whenIdle }) {
    let heardOpen = false, seenSocket = connected(), closed = false, deferredOpen = null;
    // An absence before the first socket cannot be settled by HTTP alone. Keep the obligation on the first
    // open, separate from ordinary catch-up debt so restoring scroll cannot start a duplicate newest read.
    let missedBeforeOpen = false;
    const unopened = () => !seenSocket && ws.previouslyConnected?.() === false;
    const canRead = () => !closed && connected() && !isHidden();
    // A transport reconnect owns the pager's recovery gate. A same-connection check can share a newer whole read.
    const check = (reason, current) => read({ fromReconnect: reason === 'reconnect', whole: true, reason, current });
    const start = (run, current, recovery = '', opening = false) => {
        let pending;
        const wanted = () => current() && canRead() && (!pending || catchUp.reading === pending);
        const invoke = () => wanted() && run(wanted);
        const done = () => catchUp.end(pending);
        // A replayed open and a gap wait for the whole batch of frames; quiet paint has already returned from replay.
        const answer = opening || recovery ? Promise.resolve().then(invoke) : invoke();
        pending = Promise.resolve(answer).then(done, done);
        if (recovery) catchUp.begin(() => current() && canRead(), pending, undefined, recovery === 'reconnect');
        else catchUp.track(pending);
        return pending;
    };
    // The quiet read is owed like a reconnect's from the moment it is sent: one that fails, leaves rows out or is
    // abandoned waits for ↓ Retry or the next return, never for a second read by itself.
    const claim = () => {
        const due = toolGaps.claim();
        if (due) catchUp.owe(undefined, true);
        return due;
    };
    // A newest page already on its way may bring the proof first.
    const prove = (wanted) => toolGaps.owing() && Promise.resolve(inFlight() || whenIdle())
        .then(() => wanted() && claim() && check('reconnect', wanted));
    // An opening read that failed before the open is asked again at it, after the gap: that is the episode's quiet read,
    // owed like one, and its failure waits for Retry too. Compared around this one call, so a ↓ sent and dropped meanwhile
    // is never taken for it.
    const hydrate = () => {
        const asked = catchUp.newestRequest, read = profile.awaitInitialHydration();
        if (catchUp.newestRequest > asked && toolGaps.claim(true)) catchUp.owe(asked, true);
        return read;
    };
    // One look for a batch of cards or census rows, once the read under way ends and cards have their roles (portals too).
    let looking = false;
    const cover = async () => {
        if (looking) return;
        looking = true;
        const here = visit();
        await catchUp.settled(here);
        looking = false;
        if (here() && canRead() && toolGaps.owing()) start(prove, here);
    };
    return {
        unopened, canRead,
        left(kept) {
            catchUp.cancel(undefined, false, kept);
            if (unopened() && catchUp.newestRequest) missedBeforeOpen = true;
        },
        disconnected() {
            // A first connection that failed is no absence: the room stayed, and its opening over HTTP goes on as it was.
            // What no socket brought meanwhile is weighed at the first open, which names that failure (`failedSetup`).
            if (unopened()) return false;
            closed = true;
            catchUp.cancel(undefined, true);
            return true;
        },
        open(event, replaying) {
            const current = visit(), before = catchUp.newestRequest, first = !heardOpen;
            const reconnect = typeof event?.previouslyConnected === 'boolean' ? event.previouslyConnected : !first;
            const reopened = !event?.resumed || closed;
            const reason = reopened || catchUp.reconnectOwed ? 'reconnect' : 'resume';
            const deliveryGap = (event?.deliveryGap ?? reconnect) || missedBeforeOpen || closed;
            const recover = deliveryGap || reconnect || catchUp.reconnectOwed || replaying && before > 0;
            closed = missedBeforeOpen = false;
            heardOpen = seenSocket = true;
            // Begin the independent preferences read in this turn; only history waits for the frame batch.
            void profile.refreshPreferences();
            const flight = start(wanted => {
                if (deferredOpen === flight) deferredOpen = null;
                // The proof belongs to this flight: a jump waiting for the opening waits for it too.
                if (!recover) return profile.waitForHydrationWindow().then(() => wanted() && hydrate())
                    .then(() => prove(wanted));
                if (reason === 'resume' && catchUp.newestAfter(before)) return inFlight() || whenIdle();
                return check(reason, wanted);
            }, current, recover || replaying ? reason : '', true);
            deferredOpen = recover ? flight : null;
            // Mark missed calls before the first live frame, even in a room mounted after the failed attempt. If the
            // opening read is yet to start, it can supply the proof itself. Only an earlier read may need a quiet follow-up.
            // Text saved between that earlier read and this open waits for the next arrivals read. Main may defer it
            // without focus or when another client has advanced the shared cursor (app.js acknowledgeMainAfterPaint):
            // `early` leaves it to the first return at the latest (chat.js `asked`).
            toolGaps.open(deliveryGap || event?.failedSetup === true, recover || !before ? null : cover);
            return { first, reconnect, reopened, flight, current, early: before > 0 && !recover };
        },
        // Whether a whole newest page answers this return: one begun for it (or owed to the first open), or a recovery's,
        // owed until it lands. A page asked for before it may be older than what was asked since, and a hide drops the
        // quiet read that waits behind it.
        back() {
            if (!catchUp.newestRequest) return true;  // the first snapshot itself will be new enough
            // A return during connection setup leaves its debt for the first open. One already deferred from
            // replay or before focus has not asked for bytes yet and can cover the updated boundary itself.
            if (unopened()) { missedBeforeOpen = true; return true; }
            if (deferredOpen && catchUp.reading === deferredOpen) { catchUp.owe(); return true; }
            if (!canRead()) return false;
            const gap = catchUp.owed, proof = claim();  // a quiet read not yet sent goes as this one, and stays quiet
            // Kept frames are the present, as in a room that stayed on screen, while the socket is heard: only what was
            // missed or failed is read. A newest page still on its way answers for itself unless it fails.
            const kept = !gap && !proof && ws.heardLately?.() !== false, out = inFlight(), page = kept && out;
            if (kept && !page && succeeded()) return false;
            const reason = catchUp.reconnectOwed ? 'reconnect' : 'resume', read = current => check(reason, current);
            start(page ? current => page.then(() => succeeded() || current() && read(current)) : read, visit(), gap ? reason : '');
            return !out || catchUp.owed;
        },
    };
}

// What a room away still hears: the outcome of its own sends (the socket queue wrote or dropped one, the host echoed
// and saved one, a restart asks for a send again, the socket closed before one was saved) and its tasks' incidents,
// which toast once page-wide and are never drawn away (chat.js). Everything else waits for its return; what it heard
// is drawn then too. Main away hears these at once as well, and keeps them with the rest for its return.
const CUSTODY = {
    outbound_sent: () => true,
    outbound_dropped: () => true,
    close: () => true,
    chat: (msg) => msg?.role === 'user' || msg?.system_type === 'initialization_notice'
        || Boolean(msg?.is_progress && msg.task_incident),
};

// A room in a hidden window (`hold`), and Main away (`pause(admits)`), keeps, once per frame, what its own handlers would
// draw (`admits`, the room's own routing, asked before anything is counted), up to a bound. To fit dialogue, release
// replaceable inline media bytes before losing rows. If rows must go, the work's flood (logs, routine progress,
// typing without a send) goes first. Kept frames stay in order. Once dialogue fills the bound, only socket
// `open` and `connection_profile` can be added; a frame larger than the whole bound even after compaction pushes
// nothing out. Its sends' outcome it hears at once, the host's echo of a sent row too (`receipt`: settled, not
// drawn, so a close cannot doubt a saved send; away, its
// custody does that); a close ends what it kept (the reconnect after it reads the whole newest page). A frame not proven
// of the socket and serving profile it is shown on (no socket, no scope, another one) is never given to the room: like
// what the bound let go, it leaves a gap its next read covers.
const HOLD_FRAMES = 500, HOLD_CHARS = 4_000_000;
const AT_ONCE = new Set(['outbound_sent', 'outbound_dropped', 'close']);
const LIFECYCLE = new Set(['open', 'connection_profile']);
const DROPPED_TOOL_EVIDENCE = Symbol('dropped room tool evidence');
const TOOL_INVOCATION_LOG = new Set(['tool_call_started', 'tool_call_finished', 'tool_call', 'tool_call_timeout', 'tool_timeout']);
const toolEvidenceLog = evt => Boolean(evt?.task_id || evt?.subagent_task_id || evt?.task?.id)
    && !isChatProgressCompanion(evt)
    && (TOOL_INVOCATION_LOG.has(evt.type || evt.event) || evt.tool_evidence || Number.isInteger(evt.tool_calls));

const weigh = (msg) => { try { return JSON.stringify(msg)?.length || 0; } catch { return Infinity; } };
const frameRow = (event, msg) => event === 'log' ? msg?.data : msg;
const flood = (event, msg) => event === 'typing' && !msg?.client_message_id
    || (event === 'log' || event === 'chat' && msg?.is_progress && !msg.task_incident) && !pendingRowKey(frameRow(event, msg));

// Only the hold's wrapper changes; other subscribers can still use the original frame and bytes.
function compactMedia(frame) {
    const inline = frame[6];
    if (!inline) return 0;
    const saved = frame[1][inline].length;
    frame[1] = { ...frame[1], [inline]: '' };
    frame[4] -= saved;
    frame[6] = '';
    return saved;
}

/** What a room shown in a hidden window keeps for its return (`roomSocket.hold`), asked before anything is counted:
 * only what its own handlers would draw. Its thread's rows, deliveries and typing (`thread`: chatThreadAccepts, with
 * Main's legacy and portal routes), its tasks' log frames (`log`), a change to a card or question it shows or kept
 * during this hold (`seen`, the hold's own), by identity. Another room's frames and the relay to module widgets
 * (`message`) are not kept, as when a hidden window suspended the room. What it could not keep but owes a read for (a
 * question changed elsewhere, a state snapshot: `owe`) it reads once on its return (`owed`). A photo or video whose
 * inline bytes also lie in the stored, content-addressed copy the frame names (`stored`: chat_activity.js
 * durableChatMediaUrl) can lose those bytes under pressure and still draw the same media. The host's echo of
 * the room's own sent row, or its refusal, is settled at once (`receipt`: `outcome`, chat_send_receipts.js).
 * A Project away (`pending.admits`) keeps only rows yet to be written and their save receipts through this same routing. */
export function createHeldAdmission({ feed, chatId = 1, thread, log, showsQuestion, learnQuestion = () => {}, row = () => {}, routingSend = () => false,
    stored = () => '', foreign = () => false, outcome = () => false, census }) {
    let owed = false, afterCensus = null;
    const takeOwed = () => { const was = owed; owed = false; return was; };
    const question = (msg) => JSON.stringify([String(msg?.task_id || ''), String(msg?.quiz?.quiz_id || msg?.quiz_id || '')]);
    const admit = (event, msg, seen, remember, pendingOnly) => {
        if (pendingOnly && !(event === 'chat_row_saved' ? isRowReceipt(msg) : pendingRowKey(frameRow(event, msg)))) {
            // An away Project leaves its own invocation evidence to history. Another room's logs do not leave a gap here.
            const evt = event === 'log' && msg?.data;
            return toolEvidenceLog(evt) && log(msg, seen) ? DROPPED_TOOL_EVIDENCE : false;
        }
        switch (event) {
        case 'message': return false;
        // A row naming a question it draws (its card, Main's pointer to a Project's) keeps that question's changes too.
        case 'chat': case 'quiz':
            if (!thread(msg)) return false;
            remember(() => {
                if (msg.role === 'user') heldOwnerReceipt(seen, msg, chatId, true);
                row(msg, seen);
                if (msg?.quiz_id || msg?.quiz?.quiz_id) (seen.questions ||= new Set()).add(question(msg));
            });
            return true;
        case 'chat_row_saved': case 'typing': case 'photo': case 'video': case 'document': case 'links': return thread(msg);
        case 'card':
            if (!thread(msg)) return false;
            remember(() => (seen.cards ||= new Set()).add(String(msg?.card?.card_id || '')));
            return true;
        case 'card_state': {
            const id = String(msg?.card?.card_id || '');
            return !pendingOnly && Boolean(id) && (seen.cards?.has(id) || [...feed.querySelectorAll('[data-card-id]')].some(n => n.dataset.cardId === id));
        }
        // Of a question no card shows yet its state is learned at once, as on screen: a page on its way may bring it as it was.
        case 'quiz_state': return !pendingOnly && (seen.questions?.has(question(msg)) || showsQuestion(msg) || (learnQuestion(feed, msg), owed = true, false));
        case 'log': return Boolean(msg?.data) && !isChatProgressCompanion(msg.data) && log(msg, seen);
        case 'message_annotation': {
            if (pendingOnly || !isRoutingAck(msg)) return false;
            const own = thread(msg);
            if (!own && chatId === 1) return false;
            return Boolean(routingAckBubble(feed, msg, chatId, own)) || (own && routingSend(msg))
                || ((own || msg.source_row_address && Number.isInteger(msg.chat_id) && msg.chat_id > 0)
                    && heldOwnerReceipt(seen, msg, chatId));
        }
        default: return !pendingOnly;
        }
    };
    // A server-backed inline field can fall back to its stored copy. Record identities only once the socket
    // has room for the frame, so oversized deliveries do not widen the hold's view or its indexes.
    const admission = (pendingOnly) => (event, msg, seen = {}, remember = fn => fn()) => {
        const kept = admit(event, msg, seen, remember, pendingOnly);
        if (kept === DROPPED_TOOL_EVIDENCE) return kept;
        const inline = !kept ? '' : event === 'photo' ? 'image_base64' : event === 'video' ? 'video_base64' : '';
        return inline && typeof msg[inline] === 'string' && msg[inline] && stored(msg.download_url) ? inline : Boolean(kept);
    };
    return {
        admits: admission(false),
        // Only this narrower admission can be indexed by address. Main and hidden windows keep their full routing.
        pending: { admits: Object.assign(admission(true), { projectChatId: chatId }) },
        receipt: (msg) => !foreign() && thread(msg) && outcome(msg, msg.role === 'user'),
        owe() { owed = true; },
        owed: takeOwed,
        // Question changes and linked send receipts in the same replay wait for one census after the rows paint.
        reread(open, done) {
            if (!afterCensus) { void census(open).then(done); return; }
            owed = true;
            if (done) afterCensus.push(done);
        },
        replay(draw, back, showEvent) {
            const done = afterCensus = [];
            try { return draw(); }
            finally {
                afterCensus = null;
                if (takeOwed() || back) void census(undefined, showEvent).then(() => done.forEach(settle => settle()));
            }
        },
    };
}

/** A window's look-aways (chat.js), from its own events (`watch`, heard while the room is not away: `left`). A hide,
 * show, blur or focus ends a look (`look`, chat_decision). A hide, or a blur out of the page (not into a frame of it),
 * starts a look-away; the show or the focus that ends it is one return (`back`, told whether the kept frames gave an open):
 * a focus after a show, or a hide after a blur, adds none. The room's own steps follow a hide (`hidden`) and make a show
 * (`shown`, which ends with `show`); a read the hidden window holds back waits for that show or for the room's leaving
 * (`whenShown`, `wake`). */
export function createLookAway({ look, back }) {
    let away = false, frameBlur = null, waiting = null, resolve = null;
    const cancel = () => { clearTimeout(frameBlur); frameBlur = null; };
    const end = (opened) => { if (away) { away = false; back(opened); } };
    const looks = {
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
        whenShown: () => waiting ||= new Promise((done) => { resolve = done; }),
        wake() { const done = resolve; waiting = resolve = null; done?.(); },
        watch(doc, win, { left, hidden, shown, focused }) {
            const visibility = (event) => left() || (doc.hidden ? (looks.hide(), hidden()) : shown(event));
            const focus = (e) => left() || (e?.type !== 'focus' ? looks.blur(doc) : (looks.focus(doc), focused()));
            doc.addEventListener('visibilitychange', visibility);
            win.addEventListener?.('focus', focus); win.addEventListener?.('blur', focus);
            return () => {
                looks.reset();
                doc.removeEventListener('visibilitychange', visibility);
                win.removeEventListener?.('focus', focus); win.removeEventListener?.('blur', focus);
            };
        },
    };
    return looks;
}

// One listener per type on the page socket for all Projects away. Look up only the addressed views before
// custody, flood checks and admission. Only a reconnect and its profile proof belong to every waiting room.
const projectRoutes = new WeakMap();
function projectRoute(ws, event) {
    const rooms = new Map();
    const off = ws.on(event, msg => {
        const ids = LIFECYCLE.has(event) ? rooms.keys() : addressedRoomIds(msg, event === 'log');
        const targets = [];  // snapshot before dispatch, as in ws.js
        for (const id of ids) {
            const views = rooms.get(id);
            if (views) targets.push(...views);
        }
        for (const receive of targets) receive(msg);
    });
    return { rooms, off };
}

function listenForProject(ws, event, chatId, receive) {
    let events = projectRoutes.get(ws);
    if (!events) projectRoutes.set(ws, events = new Map());
    let route = events.get(event);
    if (!route) events.set(event, route = projectRoute(ws, event));
    let views = route.rooms.get(chatId);
    if (!views) route.rooms.set(chatId, views = new Set());
    views.add(receive);
    return () => {
        views.delete(receive);
        if (!views.size) route.rooms.delete(chatId);
        if (!route.rooms.size) { route.off(); events.delete(event); }
    };
}

/** A room's view of the page's one socket (app.js). Away, send custody acts and `pause(admits)` can keep frames
 * undrawn (Main's deliveries, a Project's pending rows and receipts). In a hidden window `hold(admits)` keeps the
 * selected room's usual frames. `resume` reattaches; when a hold exists the room's `back` leaves it to `present`.
 * `release` replays the same socket/profile's frames in order and sends at most one recovery `open` for a gap or debt.
 * This `resumed` open shares return history; a real reconnect needs a read newer than one it interrupted. */
export function roomSocket(ws) {
    const subscriptions = new Set(), keepers = new Map();
    // held: { frames: [[event, msg, socket, scope, weight, flood, replaceableInlineField]], chars, gap, full, ... }
    let paused = false, keeping = false, held = null, replayingGap = false;
    const proof = () => [ws.ws, ws.servingProfileScope?.() || ''];
    const start = (admits, receipt) => ({ frames: [], chars: 0, gap: false, full: false, admits, receipt, seen: {} });
    const shedFlood = () => {
        held.frames = held.frames.filter(frame => {
            if (!frame[5]) return true;
            held.gap = true;
            held.chars -= frame[4];
            return false;
        });
    };
    const keep = (event, msg) => {
        if (!held) return;
        if (!paused && event === 'chat' && (msg?.role === 'user' || msg?.system_type === 'initialization_notice')) held.receipt?.(msg);
        if (LIFECYCLE.has(event)) return void held.frames.push([event, msg, ...proof(), 0, false]);
        const noise = flood(event, msg);
        if (held.full || noise && held.gap) return;
        let remember;
        const admitted = held.admits(event, msg, held.seen, note => { remember = note; });
        if (admitted === DROPPED_TOOL_EVIDENCE) return void (held.gap = true);
        if (!admitted) return;
        const inline = admitted === true ? '' : admitted;
        // The host emits standard base64 (no JSON escapes). Weigh without copying it into a large JSON string.
        const weight = inline ? weigh({ ...msg, [inline]: '' }) + msg[inline].length : weigh(msg);
        const frame = [event, msg, ...proof(), weight, noise, inline];
        if (frame[4] > HOLD_CHARS) compactMedia(frame);
        if (frame[4] > HOLD_CHARS) return void (held.gap = true);  // never kept, pushes nothing out
        const countOver = () => held.frames.length >= HOLD_FRAMES;
        const charsOver = () => held.chars + frame[4] > HOLD_CHARS;
        if (noise && (countOver() || charsOver())) {
            shedFlood();
            return void (held.gap = true);
        }
        if (countOver()) shedFlood();  // releasing inline bytes cannot create a frame slot
        if (!countOver() && charsOver()) {
            for (const kept of held.frames) {
                held.chars -= compactMedia(kept);
                if (!charsOver()) break;
            }
            if (charsOver()) compactMedia(frame);
            if (charsOver()) shedFlood();
        }
        if (countOver() || charsOver()) return void (held.gap = held.full = true);
        held.chars += frame[4];
        held.frames.push(frame);
        remember?.();
    };
    const attach = (sub) => {
        const { event, fn } = sub;
        const custody = paused && CUSTODY[event];
        const own = custody ? (msg) => custody(msg) && fn(msg) : fn;
        if (!held || paused && !keeping) return !paused || custody ? ws.on(event, own) : null;
        // The page also emits each parsed frame on this generic relay. Widgets alone listen there; it is never replayed.
        if (event === 'message') return null;
        if (event === 'close') return ws.on(event, (msg) => { if (held) held = start(held.admits, held.receipt); own(msg); });
        if (AT_ONCE.has(event)) return ws.on(event, own);
        // One keeper per typed event, no per-frame dedupe job. Replay still reaches all of the room's handlers in order.
        let keeper = keepers.get(event);
        if (!keeper) {
            const subscribers = new Set();
            const project = paused && held.admits.projectChatId;
            const receive = msg => {
                try {
                    if (custody && custody(msg)) for (const listener of [...subscribers]) listener.fn(msg);
                    keep(event, msg);
                } catch (error) {
                    if (!project) throw error;
                    // Let the other destinations hear the frame. Only this room owes recovery on return.
                    if (held) held.gap = true;
                    console.warn('Room frame delivery failed', { event });
                }
            };
            const off = project ? listenForProject(ws, event, project, receive) : ws.on(event, receive);
            keepers.set(event, keeper = { subscribers, off });
        }
        keeper.subscribers.add(sub);
        return () => {
            keeper.subscribers.delete(sub);
            if (!keeper.subscribers.size) { keeper.off(); keepers.delete(event); }
        };
    };
    const reattach = () => {
        for (const sub of subscriptions) sub.off?.();
        for (const sub of subscriptions) sub.off = attach(sub);
    };
    return {
        get ws() { return ws.ws; },
        get socket() { return ws; },  // the page's own socket, for what outlives the room's view of it (a live call)
        get paused() { return paused; },
        get holding() { return Boolean(held); },
        get replayingGap() { return replayingGap; },
        send: (...args) => ws.send(...args),
        isConnected: () => !paused && ws.isConnected?.() !== false,
        serverAnswersWhileDown: () => !paused && ws.serverAnswersWhileDown?.() === true,
        previouslyConnected: () => ws.previouslyConnected?.() === true,  // the page's history, never paused
        heardLately: () => ws.heardLately?.() !== false,
        // The page's profile proofs, never paused: without them the per-room gates in chat.js
        // (history paint, live frames, reads, the saved text preview) read false through the room's own socket view
        // (#3294; the preview's gate went dark when only the page socket learned it, #4149).
        foreignProfile: () => ws.foreignProfile?.() === true,
        servingProfileScope: () => ws.servingProfileScope?.() || '',
        canShowSavedProfile: () => ws.canShowSavedProfile?.() === true,
        on(event, fn) {
            const sub = { event, fn };
            subscriptions.add(sub);
            sub.off = attach(sub);
            return () => { if (subscriptions.delete(sub)) sub.off?.(); };
        },
        pause(admits = null, receipt = null) {
            keeping = Boolean(admits);
            held = keeping ? { ...(held || start(admits, receipt)), admits, receipt } : null;
            paused = true;
            reattach();
        },
        // A return while hidden switches admission without dropping frames (`stay` precedes `resume`).
        hold(admits = () => true, receipt = null) {
            if (held?.admits === admits && held.receipt === receipt) return;
            held = held ? { ...held, admits, receipt } : start(admits, receipt);
            reattach();
        },
        release(owed = false, draw = (replay) => replay(), noteGap = () => {}) {
            if (!held) return false;
            const { frames } = held;
            let { gap } = held, opened = false;
            held = null;
            reattach();
            if (ws.foreignProfile?.() === true) return false;  // another profile serves now: the page reloads
            const [socket, scope] = proof();
            // Tell the painter about known losses before a surviving terminal can settle its card.
            const eligible = frames.filter(([event, , from, as]) => from && from === socket
                && (event === 'open' || as === scope && (as || LIFECYCLE.has(event))));
            gap ||= eligible.length < frames.length;
            let failures = 0;
            const dispatch = (event, msg) => {
                const before = failures;
                let delivered = false;
                for (const sub of [...subscriptions]) {
                    if (sub.event !== event || !subscriptions.has(sub)) continue;
                    try { sub.fn(msg); delivered = true; } catch { failures += 1; gap = true; }
                }
                return delivered && failures === before;
            };
            try {
                draw(() => {
                    if (gap) { noteGap(); replayingGap = true; }
                    for (const [event, msg] of eligible) {
                        const open = event === 'open';
                        if (dispatch(event, open && gap ? { ...msg, deliveryGap: true } : msg) && open) opened = true;
                    }
                });
            } catch {
                // A grouped draw can fail after its frames returned. It leaves the same recovery debt as a handler.
                failures += 1;
                gap = true;
            }
            // A delivered open already asks for history. Otherwise a gap returns through the ordinary catch-up path.
            if ((gap || owed) && !opened && ws.isConnected?.() !== false) {
                opened = dispatch('open', { previouslyConnected: true, resumed: true, deliveryGap: gap });
            }
            replayingGap = false;
            // A thrown value can itself contain private frame data; report the failure count only.
            if (failures) console.warn('Room frame replay failed', { failures });
            return opened;
        },
        resume() {
            if (!paused) return;
            const kept = keeping && Boolean(held);  // the room's `back` releases the hold
            paused = keeping = false;
            reattach();
            if (kept || ws.isConnected?.() === false) return;
            const open = { previouslyConnected: true, resumed: true };
            if (held) return void held.frames.push(['open', open, ...proof(), 0, false]);  // heard when shown (`release`)
            for (const sub of [...subscriptions]) if (sub.event === 'open') sub.fn(open);
        },
    };
}
