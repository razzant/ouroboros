/**
 * App Cast on a running task's card: a look at the windows the exact task works in, closed by default and opened only
 * by the owner's press in the desktop app. Several cards can show their windows at once, a helper's card its own, and
 * one card every window its member has.
 *
 * Offer. A card offers its door while the latest accepted state names windows for that card: its own member state in
 * a confirmed work of this room (`works[].members.states[task_id]`) is confirmed, `working` or `waiting` with no
 * transition, names its `task_attempt` (the attempt the card shows) and its windows' sessions (`window_previews`: an
 * array of 32 lower hex), and the work is not a Presence turn; never on a portal, a finished card or another card's
 * member. A state that could not be read, an incomplete one that leaves the member unconfirmed, and `null` in place of
 * that array (the host could not look for windows this time) keep the offer as it stood.
 * The door reads `Window`, or `{n} windows`, and, open or closed, adds `you have control` for a hold a read
 * confirmed with no Give back sent since, else `check control` while a hold is open: a Take or a Give back not yet
 * settled, `input_pending`, or the window that showed it no longer offered, until every window offered now has answered
 * a read since. Only the desktop bridge issues a view's ticket
 * (`pywebview.api.window_preview_ticket`): in a browser tab an offered card says the windows show in the desktop app,
 * in a desktop app older than the view it says to update it, in Telegram it says nothing, and none of them asks the
 * core for anything. While a desktop window has not injected its bridge yet, nothing is said. `pywebview` itself may
 * arrive late, so an offer also waits where the page reads as a browser: `pywebviewready` applies the room's offers,
 * replacing that note.
 *
 * Views. Opening the door opens one view per window (window_preview_view.js), each with its own stream and ticket
 * (window_preview_wire.js); one session's requests go one at a time, as the core's single flight does, and every
 * other window's beside them, so no window waits behind another's slow request. A window that the
 * state stops naming goes, a new one joins an open panel, another attempt or a withdrawn offer closes it. A view out of
 * sight asks for no frame; a hidden page, or an open place over the room, ends every stream and blanks its pixels, and
 * showing them again opens them anew. Leaving the room, a Project over it, a disposed card or a finished one closes the
 * panel.
 *
 * Reply. A view's Add to reply and Attach crop stage a Reply to the card's root work (a helper's card goes to its root,
 * chat_reply.js `cardRef`/`start`) in the room's composer, keeping the typed words, their caret and a reply already
 * staged to the same work; with a reply to another message staged, nothing is added. Nothing is ever sent.
 *
 * Words. The page's translator leaves cards alone, so when the language or its dictionary changes the room has each
 * card say its door, note, panel and open views again (`resayWindowPreview`, from chat.js resayHistory).
 *
 * DOM contract (B5's selectors): the door `[data-window-preview-toggle]` (`aria-expanded`, `aria-controls`,
 * `data-count`), the note `[data-window-preview-note]` (`data-reason` browser|launcher), the panel
 * `[data-window-preview]` (`data-task-id`), and each view's (window_preview_view.js).
 */
import { isTelegramHost } from './host_telegram.js';
import { catalogLabel, fmt, tr } from './i18n.js';
import { controlIcon } from './page_icons.js';
import { writeTextInPlace } from './selection_lifecycle.js';
import { shellBridgeApi } from './ui_helpers.js';
import { appendBlock } from './window_preview_point.js';
import { createWindowView } from './window_preview_view.js';
import { SESSION, controlCommand, createRequestLanes, createWindowStream } from './window_preview_wire.js';

export { WINDOW_PREVIEW_TIMING, createWindowStream, parseWindowAnswer, parseWindowFrame, postWindowPreview,
    readWindowPreview } from './window_preview_wire.js';

const bridge = () => {
    const api = shellBridgeApi(globalThis);
    return typeof api?.window_preview_ticket === 'function' ? api : null;
};
// A desktop window around this page, its bridge injected or not yet (desktop_shell.js readShellInfo).
const desktopWindow = () => {
    try { return Boolean(globalThis.pywebview || (globalThis.parent !== globalThis && globalThis.parent?.pywebview)); }
    catch { return false; }
};
let announced = false;  // the desktop bridge said it is ready (`pywebviewready`) in this page
// Where the windows can show: `ready`, `waiting` (a desktop window whose bridge is not injected yet), `launcher` (a
// desktop app older than the view: its bridge has no ticket), `browser` or `telegram`.
function bridgeState() {
    if (bridge()) return 'ready';
    if (!desktopWindow()) return isTelegramHost() ? 'telegram' : 'browser';
    const api = shellBridgeApi(globalThis);
    return api && (announced || typeof api.shell_info === 'function') ? 'launcher' : 'waiting';
}

const OFFERED_ACTIVITIES = new Set(['working', 'waiting']);

/** The windows a card may offer in one reconciled work state (work_status.js reconcileWorkState), in the state's
 *  order, each `{taskId, attempt, room, session}`; empty when it offers none. Only a complete body proves absence: a
 *  state that could not be read, or an incomplete one that leaves the member unconfirmed, keeps the last follow's
 *  offer (`record.windowOffer`). `presence` holds the task ids the same body's census names as Presence turns. */
export function windowPreviewTargets(record, state, room, presence = new Set()) {
    const id = String(record?.groupId || '');
    if (!id || !record.root || record.finished || record.root.dataset?.portal === '1') return [];
    if (!Number.isSafeInteger(room)) return [];
    const readable = !state?.memberReadFailed && state?.memberStates instanceof Map;
    const work = (readable && Array.isArray(state.works) ? state.works : []).find((entry) => entry?.confirmed === true
        && entry.members?.states && typeof entry.members.states === 'object' && Object.hasOwn(entry.members.states, id));
    const member = work?.members.states[id];
    if (!member || member.confirmed !== true || member !== state.memberStates.get(id)) {
        return readable && state.complete === true ? [] : (record.windowOffer || [])
            .filter((target) => record.cardAttempt == null || target.attempt === record.cardAttempt);
    }
    if (member.transition !== 'none' || !OFFERED_ACTIVITIES.has(member.activity)) return [];
    const attempt = member.task_attempt;
    const unread = member.window_previews === null;  // nobody could look: the offers stand as they were
    if (!(unread || Array.isArray(member.window_previews)) || !Number.isSafeInteger(attempt) || attempt < 0) return [];
    if (record.cardAttempt != null && record.cardAttempt !== attempt) return [];
    if (presence.has(id) || presence.has(String(work.episode?.task_id || ''))) return [];
    if (unread) return (record.windowOffer || []).filter((target) => target.attempt === attempt);
    const sessions = [...new Set(member.window_previews.filter((session) => typeof session === 'string' && SESSION.test(session)))];
    return sessions.map((session) => ({ taskId: id, attempt, room, session }));
}

const lanes = createRequestLanes();
const openCards = new Set();  // records whose panel is open
const doors = new Set();  // records whose card offers windows
// What the page knows of the owner's holds, per task attempt, by the hold's number: an app's name is no key, as two
// runs of one program share it. A Take has no number until a read gives it one, so it stands under its window.
// `confirmed` is a read's word that nothing has put in doubt since; every other claim is open. `windows` are the
// sessions the claim came from; `gone`, once none of them is offered, the sessions that have answered a read since.
// `scope` links reminders for the same PID in this tool loop across server replacements.
const claims = new Map();
const memberKey = (target) => JSON.stringify([target.taskId, target.attempt]);
function claimsOf(target) {
    const key = memberKey(target);
    if (!claims.has(key)) claims.set(key, new Map());
    return claims.get(key);
}
// Only a newer hold of the same scope settles a missing window's old number. A name alone tells us nothing.
function noteHold(target, facts) {
    const mine = claimsOf(target), number = facts.holdGeneration, scope = facts.holdScope;
    for (const [key, claim] of mine) {
        const replaced = claim.gone && scope && claim.scope === scope && key < number;
        if (replaced || (key === number ? !facts.held : claim.windows.has(target.session))) mine.delete(key);
        else claim.gone?.add(target.session);  // this window has answered since those went
    }
    if (!facts.held) return;
    const known = mine.get(number);
    const windows = known?.windows || new Set();
    mine.set(number, { scope: scope ?? known?.scope, windows: windows.add(target.session),
        confirmed: !facts.pending && !facts.giveUnconfirmed });
}
// A Take or a Give back puts its hold in doubt as it is pressed, for every window of the task. Answers with the way back
// for a request that never left: what was known then stands again, still open if its window has gone meanwhile.
function noteSent(target, op, number) {
    if (op === 'verify') return () => {};  // it only asks about a hold that is open already
    const mine = claimsOf(target), key = op === 'give' ? number : target.session;
    const before = mine.get(key);
    const doubt = { scope: before?.scope, confirmed: false,
        windows: new Set([...(before?.windows || []), target.session]) };
    mine.set(key, doubt);
    return () => {
        if (mine.get(key) !== doubt) return;  // something newer has been said of it
        if (!before) mine.delete(key);
        else mine.set(key, doubt.gone ? { ...before, confirmed: false, gone: doubt.gone } : before);
    };
}
// Its answer, which may come after the panel has closed: a Give that released ends the claim, a Take that the window
// declined, or that never got to it (400), leaves none. Anything else stays open until a read: the core looks at the
// task once more after the window has answered, so its 403, 409 or 503 can follow a Take that was carried out.
function noteAnswer(target, op, number, { status, answer }) {
    const mine = claimsOf(target);
    const released = status === 'ok' || (status === 'declined' && ['not_held', 'given_back'].includes(answer?.reason));
    if (op === 'give' && released) mine.delete(number);
    if (op === 'take' && ['declined', 'invalid'].includes(status) && answer?.reason !== 'take_unconfirmed') {
        mine.delete(target.session);
    }
}
// A claim none of whose windows is offered is open, not forgotten.
function loseWindows(member, offered) {
    for (const claim of claims.get(memberKey(member))?.values() || []) {
        if (offered.some((target) => claim.windows.has(target.session))) continue;
        claim.confirmed = false;
        claim.gone ||= new Set();  // filled by the reads answered from now on
    }
}
// Such a claim asks only while a window offered now has not answered since: a later one may be the held app's.
const asks = (claim, targets) => !claim.gone || targets.some((target) => !claim.gone.has(target.session));
function doorWords(targets) {
    const words = targets.length > 1 ? fmt('code:window_preview.doors', { n: targets.length }, '{n} windows')
        : tr('window_preview.door', 'Window');
    const mine = targets.length
        ? [...(claims.get(memberKey(targets[0]))?.values() || [])].filter((claim) => asks(claim, targets)) : [];
    if (!mine.length) return words;
    return `${words} · ${mine.some((claim) => claim.confirmed) ? tr('window_preview.door_held', 'you have control')
        : tr('window_preview.door_check', 'check control')}`;
}
// Every card at once: one task's card can stand in two rooms, and a closed panel's answer still counts.
function writeDoors() {
    for (const record of doors) {
        const card = record.windowPreview;
        const words = doorWords(card.targets);
        if (card.label && card.label.textContent !== words) {
            viewportOf(card)(() => { card.label.textContent = words; return true; });
        }
    }
}
const handoffs = new Map();  // views of one task attempt share a causal boundary, never their individual hold facts
const invalidateHold = (entry) => {
    entry.sightStamp = Symbol();
    entry.view.hold(null);
};
const forgetHandoffs = (entry) => {
    if (!entry.handoff.peers.size && !entry.handoff.pending && !entry.handoff.lostGives.size) handoffs.delete(entry.member);
};
// A Give that got no answer can still land after its request settled here. Its hold's number alone names it: in this
// attempt no take gets a number twice, also after the window server was started again, while two sessions of one app
// can show different names. While Live shows that hold, no view of the attempt may say to type on it, one opened later
// included. The numbers are never cleared: a released hold does not come back, and the window refuses an old Give for
// a newer one.
function observedHold(entry, facts) {
    if (!facts) return null;
    const unsure = facts.held && entry.handoff.lostGives.has(facts.holdGeneration);
    return unsure ? { ...facts, giveUnconfirmed: true } : facts;
}
// Rooms whose latest follow had offers but no bridge yet, by their record map, with those offers alone: pywebview
// (`globalThis.pywebview` included) may be injected after the page loads, and its `pywebviewready` applies them once.
// A room that is left or destroyed is taken off (closeWindowPreviews); its next state follows anew.
const awaiting = new Map();
let listening = false;

function bridgeArrived() {
    listening = false;
    announced = true;
    const rooms = [...awaiting];
    awaiting.clear();
    for (const [records, { offers, viewport, room }] of rooms) {
        const write = () => applyOffers(records, offers, viewport, room);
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

// ---- What a view's sight and the page's visibility do ---------------------------------------------------------

let sight = null;
const sightOf = new WeakMap();
function watchSight(entry) {
    if (typeof globalThis.IntersectionObserver !== 'function') return;
    sight ||= new globalThis.IntersectionObserver((rows) => {
        for (const row of rows) {
            const watched = sightOf.get(row.target);
            if (watched && watched.inSight !== row.isIntersecting) {
                watched.inSight = row.isIntersecting;
                invalidateHold(watched);
                watched.stream?.refreshAge();
            }
        }
    }, { rootMargin: '160px 0px' });
    sightOf.set(entry.view.node, entry);
    sight.observe(entry.view.node);
}
function unwatchSight(entry) {
    sight?.unobserve(entry.view.node);
    sightOf.delete(entry.view.node);
}

function onVisibility() {
    for (const record of [...openCards]) {
        const hidden = unseen(record);
        for (const entry of record.windowPreview.views.values()) {
            if (hidden) {
                entry.stream?.end();
                entry.stream = null;
                if (!entry.view.stopped) entry.view.rest();
            } else if (!entry.view.stopped) startStream(record, entry);
        }
    }
}
const listenVisibility = (on) => ['visibilitychange', 'ouro:room-covered'].forEach((type) =>
    globalThis.document?.[on ? 'addEventListener' : 'removeEventListener']?.(type, onVisibility));

// ---- The Reply and the attachment a view hands over ------------------------------------------------------------

function rootRecord(record, records) {
    let current = record;
    const seen = new Set();
    while (current?.isSubagent && current.parentGroupId && !seen.has(current)) {
        seen.add(current);
        const parent = records?.get?.(current.parentGroupId);
        if (!parent) return null;
        current = parent;
    }
    return current || null;
}

// Where a view's words and files go: the composer, with a Reply to the card's root work staged or to be staged. An
// upload makes the field read-only: words wait for it, a file is still offered and the composer says why it waits.
function replyTarget(record, { file = false } = {}) {
    const room = record.windowPreview?.room || {};
    const composer = typeof room.composer === 'function' ? room.composer() : room.composer;
    const replies = room.replies;
    if (!composer?.input || typeof replies?.cardRef !== 'function' || typeof replies.start !== 'function') return { outcome: 'unavailable' };
    const root = rootRecord(record, room.records);
    const ref = root ? replies.cardRef(root) : null;
    if (!ref?.address) return { outcome: 'unavailable' };
    const staged = replies.echoRow?.()?.reply_to || null;
    if (staged && staged.address !== ref.address) return { outcome: 'other' };
    if (composer.input.disabled || (!file && composer.input.readOnly)) return { outcome: 'unavailable' };
    return { outcome: 'ok', composer, replies, ref, staged };
}

function stageReply(record, block) {
    const to = replyTarget(record);
    if (to.outcome !== 'ok') return to.outcome;
    const { input } = to.composer;
    const [start, end] = [input.selectionStart, input.selectionEnd];
    if (!to.staged) to.replies.start(to.ref);  // keeps the typed words
    const before = input.value;
    to.composer.setDraft(appendBlock(before, block));
    to.composer.focus();
    // The caret goes back where the owner left it, so the sentence being typed goes on; into an empty draft, after it.
    const keep = before.trim() && Number.isSafeInteger(start) && Number.isSafeInteger(end);
    input.setSelectionRange?.(keep ? start : input.value.length, keep ? end : input.value.length);
    return 'ok';
}

function stageFile(record, file) {
    const to = replyTarget(record, { file: true });
    if (to.outcome !== 'ok') return to.outcome;
    if (typeof to.composer.stageFiles !== 'function') return 'unavailable';
    if (to.composer.stageFiles([file]) === false) return 'refused';  // it has said why; no Reply is started
    if (!to.staged) to.replies.start(to.ref);
    return 'ok';
}

// The owner's yes before a view's Take control: `signal` withdraws the question (the view ended or went meanwhile),
// `app` is the window's app as the title names it ('' when not known: the title then says "this app", by its own
// catalogue code). The dialog fills the title from its template and reads the parameters anew each time, so all its
// words are said again when the language changes while it waits.
async function confirmTake(returnFocus, signal = null, app = '') {
    const { openConfirmDialog } = await import('./confirm_dialog.js');
    if (signal?.aborted) return false;
    return (await openConfirmDialog({
        title: app ? 'Take control of {app}?' : undefined,
        titleParams: app ? { app } : null,
        composed: true,
        recompose: ({ title, body, confirmLabel }) => ({
            title: app ? undefined : catalogLabel(title, 'window_preview.take_title', 'Take control of this app?'),
            body: catalogLabel(body, 'window_preview.take_body', 'This task pauses its window actions across the app until you give control back. Other tasks and tools can still act. Wait for confirmation, then work in the app itself.'),
            confirmLabel: catalogLabel(confirmLabel, 'window_preview.take', 'Take control'),
        }),
        returnFocus,
        focusCancel: true,
        signal,
    })) === true;
}

// ---- The card's door and panel ---------------------------------------------------------------------------------

const panelName = () => tr('window_preview.panel_all', 'The task’s windows');

function mount(record) {
    const doc = record.root.ownerDocument || globalThis.document;
    const make = (tag, className, attrs = {}) => {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
        return node;
    };
    const panelId = `chat-live-window-${String(record.groupId).replace(/[^A-Za-z0-9_-]/g, '-')}`;
    const toggle = make('button', 'chat-live-window-toggle btn btn-sm btn-ghost ui-hit-area', { type: 'button',
        'data-window-preview-toggle': '', 'aria-expanded': 'false', 'aria-controls': panelId, 'data-count': '0' });
    const glyph = make('span', 'chat-live-window-glyph', { 'aria-hidden': 'true' });
    glyph.innerHTML = controlIcon('monitor', 14);
    const label = make('span', 'chat-live-window-door');
    label.textContent = tr('window_preview.door', 'Window');
    toggle.append(glyph, label, make('span', 'ui-caret', { 'aria-hidden': 'true' }));
    toggle.hidden = true;
    const panel = make('div', 'chat-live-window', { id: panelId, 'data-window-preview': '', 'data-task-id': String(record.groupId),
        role: 'group', 'aria-label': panelName() });
    panel.hidden = true;
    // Where the view cannot open, a card it was offered on says where it can, quietly, in the door's place.
    const note = make('span', 'chat-live-window-note', { 'data-window-preview-note': '' });
    note.hidden = true;
    const card = { toggle, label, note, panel, targets: [], views: new Map(), open: false, attempt: null,
        viewport: null, room: null };
    toggle.addEventListener('click', (event) => {
        event.stopPropagation?.();  // the card's own press is its Details'; this one is the view's
        if (card.open) closePanel(record);
        else openPanel(record);
    });
    (record.metaEl || record.modelEl)?.after(toggle, note);
    record.footEl?.after(panel);
    record.windowPreview = card;
    return card;
}

const viewportOf = (card) => card.viewport || ((run) => run());

// Nobody sees the card: the page is hidden, or an open place lies over its room (room_retire.js `cover`).
const unseen = (record) => Boolean(globalThis.document?.hidden || record.root?.closest?.('[data-covered]'));

function eligible(record) {
    const card = record.windowPreview;
    return Boolean(card?.targets.length) && !card.toggle.hidden && !record.finished && Boolean(record.root?.isConnected)
        && record.root.dataset?.portal !== '1' && !unseen(record) && Boolean(bridge());
}

function startStream(record, entry) {
    const card = record.windowPreview;
    if (entry.stream || !card?.open || !eligible(record)) return;
    const api = bridge();
    const { view } = entry;
    const target = view.target;
    const stream = createWindowStream({
        target,
        issue: ({ taskId, attempt, room, session }) => api.window_preview_ticket(String(taskId), Number(attempt), Number(room), session),
        paint: view.paint,
        note: view.note,
        guide: view.guide,
        guideHeld: view.holdsGuidePoint(),
        guideNote: view.noteGuide,
        ageChanged: view.updateAges,
        say: (code) => view.say(code),
        hold: (facts) => {
            const observed = view.hold(observedHold(entry, facts));
            if (!observed) return;
            noteHold(target, observed);
            writeDoors();
        },
        picturesWithheld: view.picturesWithheld,
        holdStamp: () => entry.inSight && !entry.handoff.pending ? entry.sightStamp : null,
        stillShown: () => entry.stream === stream && card.open && card.views.get(target.session) === entry && eligible(record),
        paused: () => !entry.inSight,
        gone: () => {
            if (entry.stream === stream) entry.stream = null;
            if (card.open && !unseen(record) && !eligible(record)) closePanel(record);
        },
        lane: lanes(target.session),
    });
    entry.stream = stream;
    view.say('opening');
}

function endEntry(entry) {
    entry.stream?.end();
    entry.stream = null;
    unwatchSight(entry);
    entry.handoff.peers.delete(entry);
    forgetHandoffs(entry);
    entry.view.dispose();
}

function makeEntry(record, target) {
    const card = record.windowPreview;
    const member = JSON.stringify([target.taskId, target.attempt]);
    const handoff = handoffs.get(member) || { peers: new Set(), pending: 0, lostGives: new Set() };
    handoffs.set(member, handoff);
    const entry = { view: null, stream: null, inSight: true, member, handoff, sightStamp: Symbol() };
    entry.view = createWindowView({ doc: record.root.ownerDocument || globalThis.document, target, host: {
        command: async (op, fields) => {
            const stream = entry.stream;
            if (!stream || stream.over) return { status: 'closed', answer: null };
            if (!controlCommand(op)) return stream.command(op, fields);
            handoff.pending += 1;
            handoff.peers.forEach(invalidateHold);  // before queueing, even while another view is decoding a frame
            const takeBack = noteSent(target, op, fields.holdGeneration);
            writeDoors();
            try {
                const result = await stream.command(op, fields);
                // The window's own answer settles a Give; a request that never left changed nothing. One that left
                // and got no answer, here or (as the core says) behind it, can still land.
                if (op === 'give' && ['unreachable', 'failed'].includes(result.status)) handoff.lostGives.add(fields.holdGeneration);
                if (result.status === 'closed') takeBack();
                else noteAnswer(target, op, fields.holdGeneration, result);
                writeDoors();
                return result;
            } finally {
                handoff.pending -= 1;
                handoff.peers.forEach(invalidateHold);  // on settlement, including a lost response
                forgetHandoffs(entry);
            }
        },
        memberTitle: () => String(record.titleEl?.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 200),
        reply: (block) => stageReply(record, block),
        attach: (file) => stageFile(record, file),
        confirmTake,
        viewport: (write) => viewportOf(card)(write),
        clock: () => Date.now(),
    } });
    handoff.peers.add(entry);
    return entry;
}

// The open panel's views follow the card's windows: gone ones end, new ones join, each in the state's order.
function syncViews(record) {
    const card = record.windowPreview;
    if (!card?.open) return;
    viewportOf(card)(() => {
        const wanted = new Set(card.targets.map((target) => target.session));
        for (const [session, entry] of card.views) {
            if (wanted.has(session)) continue;
            endEntry(entry);
            card.views.delete(session);
        }
        card.targets.forEach((target, index) => {
            let entry = card.views.get(target.session);
            if (!entry) {
                entry = makeEntry(record, target);
                card.views.set(target.session, entry);
            }
            entry.view.setIndex(index, card.targets.length);
            const at = card.panel.children[index] || null;
            if (at !== entry.view.node) card.panel.insertBefore(entry.view.node, at);
            if (!entry.sighted) { entry.sighted = true; watchSight(entry); }
            if (!entry.view.stopped) startStream(record, entry);
        });
        return true;
    });
}

function openPanel(record) {
    const card = record.windowPreview;
    if (!card || card.open || !eligible(record)) return;
    card.open = true;
    card.attempt = card.targets[0]?.attempt ?? null;
    if (!openCards.size) listenVisibility(true);
    openCards.add(record);
    viewportOf(card)(() => {
        card.panel.hidden = false;
        card.toggle.setAttribute('aria-expanded', 'true');
        return true;
    });
    syncViews(record);
}

function closePanel(record) {
    const card = record?.windowPreview;
    if (!card?.open) return;
    card.open = false;
    openCards.delete(record);
    if (!openCards.size) listenVisibility(false);
    viewportOf(card)(() => {
        for (const entry of card.views.values()) endEntry(entry);
        card.views.clear();
        card.panel.hidden = true;
        card.toggle.setAttribute('aria-expanded', 'false');
        return true;
    });
}

const NOTE_WORDS = Object.freeze({
    browser: ['window_preview.desktop_only', 'Its window shows in the desktop app'],
    launcher: ['window_preview.update_app', 'Update the desktop app to see its window here'],
});

/** One card's door from its windows (windowPreviewTargets): shown and current, or withdrawn with its panel closed;
 *  with no windows to open here, `note` (`browser` or `launcher`) says where they can. `room` is what a view hands
 *  over to: `{records, replies, composer}`. Answers whether a write changed the card's height. */
export function followWindowPreview(record, targets, { viewport = null, note = '', room = null } = {}) {
    let card = record?.windowPreview;
    const list = Array.isArray(targets) ? targets : [];
    if (!list.length && !note && !card) return false;
    card ||= mount(record);
    if (viewport) card.viewport = viewport;
    if (room) card.room = room;
    if (card.open && (!list.length || list[0].attempt !== card.attempt)) closePanel(record);
    const member = list[0] || card.targets?.[0];
    if (member) loseWindows(member, list);
    card.targets = list;
    if (list.length) doors.add(record);
    else doors.delete(record);
    const words = doorWords(list);
    const before = [card.toggle.hidden, card.note.hidden, card.note.dataset?.reason, card.label?.textContent];
    card.toggle.hidden = !list.length;
    if (card.toggle.dataset) card.toggle.dataset.count = String(list.length);
    if (card.label && card.label.textContent !== words) card.label.textContent = words;
    const said = !list.length && NOTE_WORDS[note] ? note : '';
    card.note.hidden = !said;
    if (said && card.note.dataset?.reason !== said) {
        card.note.dataset.reason = said;
        card.note.textContent = tr(...NOTE_WORDS[said]);
    }
    if (card.open) syncViews(record);
    return before[0] !== card.toggle.hidden || before[1] !== card.note.hidden || before[2] !== card.note.dataset?.reason
        || before[3] !== card.label?.textContent;
}

/** Every card of a room after one accepted state (chat.js hydrateStateSnapshot): `room` is the room's chat id, `census`
 *  the state body it came from (its Presence turns, `active_chat_activities[].kind`, are never offered), `viewport`
 *  the room's stable-viewport seam for the writes that change a card's height, and `replies` and `composer` (a getter)
 *  where a view's Reply and crop go. */
export function followWindowPreviews(records, state, { room, census = null, viewport = null, replies = null,
    composer = null } = {}) {
    const presence = new Set((Array.isArray(census?.active_chat_activities) ? census.active_chat_activities : [])
        .filter((row) => row?.kind === 'presence').map((row) => String(row.activity_id)));
    const offers = new Map();
    for (const record of records?.values?.() || []) {
        const offer = windowPreviewTargets(record, state, room, presence);
        record.windowOffer = offer;  // what a state that cannot be read leaves standing
        if (offer.length) offers.set(record, offer);
    }
    return applyOffers(records, offers, viewport, { records, replies, composer });
}

function applyOffers(records, offers, viewport, room) {
    const where = bridgeState();
    if (offers.size && where !== 'ready' && where !== 'launcher') {
        awaiting.set(records, { offers, viewport, room });
        if (!listening && typeof globalThis.addEventListener === 'function') {
            listening = true;
            globalThis.addEventListener('pywebviewready', bridgeArrived, { once: true });
        }
    } else dropWait(records);
    const note = where === 'browser' || where === 'launcher' ? where : '';
    let changed = false;
    for (const record of records?.values?.() || []) {
        const offer = offers.get(record) || [];
        changed = followWindowPreview(record, where === 'ready' ? offer : [], { viewport, room,
            note: offer.length ? note : '' }) || changed;
    }
    return changed;
}

/** One card's words again after a change of language or dictionary, on the nodes that stand: nothing opens or closes,
 *  and no window is asked for anything. `retained` are the ranges a room that is not shown keeps selected. */
export function resayWindowPreview(record, retained) {
    const card = record.windowPreview;
    if (!card) return;
    writeTextInPlace(card.label, doorWords(card.targets), retained);
    const { reason } = card.note.dataset;  // a hidden note's too: it comes back without being said anew
    if (NOTE_WORDS[reason]) writeTextInPlace(card.note, tr(...NOTE_WORDS[reason]), retained);
    card.panel.setAttribute('aria-label', panelName());
    card.targets.forEach(({ session }, index) => {
        const view = card.views.get(session)?.view;
        view?.setIndex(index, card.targets.length, retained);
        view?.resay(retained);
    });
}

/** Closes the open panels of `records` (a room left, covered or destroyed); its next state's follow offers the doors
 *  again, closed. */
export function closeWindowPreviews(records) {
    dropWait(records);
    for (const record of records?.values?.() || []) {
        doors.delete(record);  // its next follow writes its door anew
        if (openCards.has(record)) closePanel(record);
    }
}

/** A card let go (chat.js disposeLiveCard): its views end and its nodes go with the card. */
export function disposeWindowPreview(record) {
    closePanel(record);
    doors.delete(record);
    if (record?.windowPreview) record.windowPreview.targets = [];
}
