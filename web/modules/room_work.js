/**
 * The room's work status in its bar (DESIGN "Room work status"). The bar's one status control, right after
 * the room's title, paints the word, tone and mark the chat's producer gives it (the room in the server's work
 * projection, work_status.roomStatusView; status_mark.js draws the mark) and opens this room's work as one floating
 * list under the bar's capsules, in Main and a Project alike. Presentation only, over the chat instance's own owners;
 * it keeps no task state, phase vocabulary, poller, pager, question index or permission:
 *   membership  this room's works (`works()`, the instance's reconciled projection: one row per work, helpers and
 *               Continue episodes inside it), the owner's unconfirmed sends (`pendingSubmissions`); a Project with
 *               nothing else keeps its latest represented root card
 *   words       work_status.workRowView: the work's word, its line beside it and its mark
 *   controls    the work's own controls (work_status.openWorkControls), offered only while the current projection
 *               confirms them; a loaded card stops through its own card path
 *   question    the instance's revealQuestion (chat_decision.js); it navigates and never answers
 *   reading     the instance's reading intent and timeline anchors (`Back to reading`); an unloaded row reads
 *               the page around its task through the instance's pager (`around`), Back its own page (`revisit`)
 *               unless a moved work's portal stands for it (the work facts, through the instance's Continue links)
 *   commands    the list's last group, Room commands: the room's `search` (chat_search.js) first, then what a narrow
 *               bar keeps here (page_header.js: Main's Restart and budget; Telegram's row: the consciousness chip)
 */
import { fetchTaskDetail, fetchTaskDetailStrict } from './api_client.js';
import { bindContentButton, confirmAndSendRestart, observedCauseOf } from './chat_activity.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { createStartFailure, startFailureCause, startHeld, startingStatus } from './host_starting_status.js';
import { compareTimelineOrder } from './chat_timeline_order.js';
import { anchorTaskId } from './chat_history_reveal.js';
import { readBand } from './project_read_state.js';
import { catalogChrome, chromeTextSource, fmt, isEnglish, patchChromeAttribute, patchChromeText, refreshScopedChrome, tr, translateNow, translateString, tx } from './i18n.js';
import { verifiedRunTitle, workTitle } from './task_episodes.js';
import { questionPresentation, questionWords } from './question_presentation.js';
import { taskCancelPending } from './log_events.js';
import { desiredLiveCardPhase, replayTerminalPhase } from './task_phase_chip.js';
import { createStatusMark, markView, paintStatusMark } from './status_mark.js';
import { closeTaskControlMenu, createTaskCloseButton, createTaskResumeButton, requestStop, taskControlBusy } from './task_control_menu.js';
import {
    OUTCOME_TONES, amberNote, behindWords, clock, openWorkControls, resumeAttemptWords, workCloseOffer, workControls,
    workMenuActions, workMenuTargetGuard, workMenuTargets, workQuestion, workRowView,
} from './work_status.js';
import { noticesBelow, showToast } from './toast.js';
import { failureValue } from './harness_presentation.js';
import { motionMs, reducedMotion } from './motion.js';
import { isCoarsePointer, isStackLayout, roomCoversMain } from './layout.js';
import { closingLine } from './settled_card.js';
import { bindScrollFade } from './scroll_fade.js';
import { closeModelSheet } from './model_sheet.js';
import { compactBar } from './page_header.js';
import { QUESTION_ICON, SHELL_ICONS } from './page_icons.js';
import { createRemoteSessions } from './remote_sessions.js';

// The closed list rises back as it fades (room_work.css rw-unfold, reversed).
const SHADE_FOLDS = [{ opacity: 1, transform: 'none' }, { opacity: 0, transform: 'translateY(-6px)' }];
const NAME_CHARS = 160;
const REPLY_CHARS = 60;
const GROUP_RANK = { needs: 0, progress: 1, waiting: 2, unconfirmed: 3, latest: 4 };
const clean = (value) => String(value ?? '').replace(/\s+/g, ' ').trim();
const listOf = (value) => (Array.isArray(value) ? value : []);
const clip = (text, max) => (text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text);
let sequence = 0;
// A status sentence's own dot speaks only at rest (Online beside its green dot) and for a failed start (its red dot),
// each only where the owner's move does not stand: the owner's move comes first (DESIGN "One mark per place").
const AT_REST = Object.freeze({ shape: 'dot', hue: 'ok' }), START_FAILED = Object.freeze({ shape: 'dot', hue: 'failed' });
// What the producer names as a question waiting for the owner (work_status.roomAmber); an action only the owner takes
// and an answer whose delivery is unknown are not questions. A room waiting on its own question says so by its tone.
const ASKS = ['question', 'unanswered'];

/** The latest represented root card: the newest unfinished one, else the newest of all. */
export function latestRepresentedRoot(records = []) {
    const roots = records.filter((record) => !record.isSubagent && drawnCard(record))
        .sort((a, b) => compareTimelineOrder(a.root.dataset || {}, b.root.dataset || {}));
    return roots.filter((record) => !record.finished).at(-1) || roots.at(-1) || null;
}

/** A card drawn where the reader sees it: neither a folded earlier episode's hidden shell nor inside one. */
const drawnCard = (record) => {
    const root = record?.root;
    return Boolean(root?.isConnected) && !root.hidden && !root.closest?.('[hidden]');
};

/** A card's own words as a row's view (a settled row, the Project's latest root): a known outcome keeps its tone and
 *  its dot; any other state of a card is unconfirmed here (a ring). The owner's move is a work's turn, never a card's. */
export function cardRowView(view = {}, { settled = false, closing = '' } = {}) {
    const outcome = OUTCOME_TONES[view.phase] ? String(view.phase) : '';
    return { word: String(view.text || ''), secondary: String(view.secondary || ''),
        tone: OUTCOME_TONES[outcome] || (settled ? 'ended' : 'unknown'), mark: outcome ? 'none' : 'ring', owner: false,
        outcome, focus: String(closing || '') };
}

/** The card a work's row goes to: its current episode's, else another of its episodes' root cards that is shown
 *  (Continue episodes share one card, task_episodes.js). */
export function workCard(work, records) {
    for (const id of [work?.episode?.task_id, work?.work_id, ...listOf(work?.members?.ids)]) {
        const record = records?.get?.(String(id || ''));
        // A folded earlier episode keeps a hidden shell: the successor card shown in its place is the work's card.
        const owner = !record?.isSubagent && record?.root?.dataset?.episodeOf && records?.get?.(record.root.dataset.episodeOf);
        const shown = record && !record.isSubagent ? owner || record : null;
        if (shown && !shown.isSubagent && drawnCard(shown)) return shown;
    }
    return null;
}

const menuActionKey = (controls, cancelPending) => JSON.stringify([...workMenuTargets(controls, { cancelPending })]);

/**
 * Mount the status control and its list for one chat instance. The caller passes its own owners by their
 * names; `update()` repaints on the next frame after any of them changed.
 */
/**
 * A list hung under a bar's capsules (room_work.css): from the status capsule's start to the far side of the bar's
 * last visible control (a toolbar's own box reaches past its capsules), in the bar's writing direction (left to right
 * their right edges, right to left their left ones; a bar of its title alone lends its own end), below the capsule.
 * Measured where the bar really laid them out and written as three custom properties on the list's anchor (its
 * physical sides). A control inside a list (this room's work, or the consciousness chip's) is never the bar's edge.
 */
export function hangUnderCapsules(bar, anchor) {
    const titleRow = bar?.querySelector('.app-page-title-row');
    if (!titleRow || !anchor?.isConnected) return;
    const edge = anchor.getBoundingClientRect();
    const capsule = titleRow.getBoundingClientRect();
    const side = globalThis.getComputedStyle?.(bar)?.direction === 'rtl' ? 'left' : 'right';
    const ends = [...bar.querySelectorAll('button, summary')]
        .filter((node) => node.getClientRects().length && !titleRow.contains(node) && !node.closest('.rw-shade-anchor'))
        .map((node) => node.getBoundingClientRect()[side]);
    const end = ends.length ? Math[side === 'left' ? 'min' : 'max'](...ends) : edge[side];
    const [left, right] = side === 'left' ? [end, capsule.right] : [capsule.left, end];
    const px = (value) => `${Math.round(value)}px`;
    anchor.style.setProperty('--rw-left', px(Math.max(0, left - edge.left)));
    anchor.style.setProperty('--rw-right', px(Math.max(0, edge.right - right)));
    anchor.style.setProperty('--rw-top', px(capsule.bottom - edge.top));
}

// What a press on an unloaded row found out about where its message is (DESIGN "Room work status").
function whereText(row) {
    const ended = row.settled || Boolean(row.view.outcome);
    return { loading: tr('room_work.lookup.loading', 'Loading its message…'),
        absent: ended ? tr('room_work.lookup.absent_ended', 'No message saved in this chat.') : tr('room_work.lookup.absent', 'No message yet.'),
        moved: tr('room_work.lookup.moved', 'This work is in another room.'),
        unknown: tr('room_work.lookup.unknown', 'Its message could not be checked.') }[row.lookup] || '';
}

/** A row's details, label and words per line (DESIGN "Room work status"). */
export function rowDetailLines(row) {
    const lines = [];
    if (row.settled && !row.latest) lines.push(row.outcomeKnown
        ? [tr('room_work.detail.finished', 'Finished'),
            tr('room_work.detail.finished_text', 'Its recorded outcome is shown above. This row stays until the list closes.')]
        : [tr('room_work.detail.activity', 'Activity'),
            tr('room_work.detail.ended_text', 'No longer listed as active; its outcome is not known here. This row stays until the list closes.')]);
    const where = whereText(row);
    if (where) lines.push([tr('room_work.detail.where', 'Where'), where]);
    const uncontrolled = !row.confirmed && !row.canMenu && !row.resume && !row.settled && !row.latest;
    if (uncontrolled) lines.push([tr('room_work.detail.why', 'Why no controls'),
        tr('room_work.detail.why_text', 'The latest update did not confirm this work, so nothing here can be paused or stopped.')]);
    // The work's latest refused Resume, or its own refused start, in the door's words (its line keeps the date).
    const attempt = row.confirmed ? resumeAttemptWords(row.work?.last_resume) : '';
    if (attempt) lines.push([row.work.last_resume.by?.actor === 'host' ? tr('room_work.detail.last_start', 'Last start')
        : tr('room_work.detail.last_resume', 'Last Resume'), attempt]);
    // The work a queued one stands behind now: its id and the lane (its line names it); never on an ended row.
    const behind = row.confirmed && !row.settled ? behindWords(row.work) : '';
    if (behind) lines.push([tr('room_work.detail.behind', 'Behind'), behind]);
    const what = row.kind === 'pending' ? tr('room_work.what.pending', 'Your message, being sent')
        : row.kind === 'question' ? tr('room_work.what.question', 'A question that waits for you')
        : row.kind === 'direct' ? (row.cmid ? tr('room_work.what.reply', 'A reply to your message')
            : tr('room_work.what.turn', 'A turn in this chat'))
            : tr('room_work.what.task', 'A task');
    lines.push([tr('room_work.detail.what', 'What'), what]);
    return lines;
}

export function createRoomWork({
    page, asPanel = false, ws = null, statusBadge, messagesDiv, reading, stateSnapshots = null, revealQuestion = null,
    works = () => null, liveCardRecords: records = new Map(),
    pendingSubmissions: pending = new Map(), pendingSuggestedNames: names = new Map(),
    cancelRunFromCard = null, refreshHeaderControlState = async () => {},
    captureVisibleTimelineAnchor = () => null, restoreVisibleTimelineAnchor = () => false, hostReady = () => true, hostBoot = () => null,
    historyReveal: history = null, showLatest = null, search = null,
    episodes: { predecessorOf = () => undefined, successorOf = () => undefined } = {},
} = {}) {
    if (!page || !statusBadge || !messagesDiv) return null;
    // A card's task with the episodes this chat saw Continue link to it (task_episodes.js keeps a host-admitted link
    // after its cards leave), both ways.
    const chained = (id) => {
        const ids = new Set([id]);
        for (const step of [predecessorOf, successorOf]) for (let at = step(id); at && !ids.has(at); at = step(at)) ids.add(at);
        return ids;
    };
    const readingEpisodes = anchor => [anchorTaskId(anchor), ...listOf(anchor?.cardChain).map(link => link?.taskId)]
        .flatMap(id => id ? [...chained(String(id))] : []);
    const doc = page.ownerDocument;
    const uid = `room-work-${(sequence += 1)}`;
    const scope = asPanel ? 'project' : 'main';
    const frame = globalThis.requestAnimationFrame || ((fn) => setTimeout(fn, 16));
    // The one freshness predicate: the socket today; a shared connection epoch replaces it here.
    const connected = () => ws?.isConnected?.() !== false;
    const serverAnswers = () => !connected() && ws?.serverAnswersWhileDown?.() === true;  // ws.js: an observation
    const refresh = () => refreshHeaderControlState(true);
    const element = (tag, className = '', text = '') => {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        if (text) node.textContent = text;
        return node;
    };
    const decorative = (node) => { node.setAttribute('aria-hidden', 'true'); return node; };

    // ---- the status control: the room's real status badge inside one disclosure button
    const trigger = element('button', 'rw-trigger ui-chrome-control ui-hit-area');
    trigger.type = 'button';
    trigger.dataset.scope = scope;
    trigger.setAttribute('aria-haspopup', 'dialog');
    trigger.setAttribute('aria-expanded', 'false');
    trigger.setAttribute('aria-controls', `${uid}-surface`);
    // The status's one mark follows its word, as on the sidebar's rows.
    const mark = createStatusMark(doc);
    // A narrow bar draws a question waiting for the owner as the question glyph in the owner's dot's place (paintTrigger).
    const question = decorative(element('span', 'rw-question'));
    question.innerHTML = QUESTION_ICON;
    question.hidden = true;
    // Said as well as drawn: what waits for the owner, where the word does not say it (paintTriggerTitle names it).
    const waitNote = element('span', 'rw-sr');
    const badgeParent = statusBadge.parentNode;
    const badgeNext = statusBadge.nextSibling || null;
    const panel = asPanel ? page.closest?.('.project-panel') || null : null;
    // One bar per room: the Project panel bar, or Main's header. The status follows the room's own title in the
    // bar's title row, so a changing word takes the title's room and never moves a neighbour.
    const bar = panel?.querySelector?.('.project-panel-bar') || (asPanel ? null : page.querySelector('.chat-page-header'));
    // A room mounted without a bar (a bare instance in a panel of its own) has no frosted edge, so its first row's reserve
    // is the measured one alone (style.css --chat-top-reserve).
    if (!bar) page.style?.setProperty?.('--edge-reach', '0px');
    trigger.append(statusBadge, mark, question, waitNote);
    const titleRow = bar?.querySelector('.app-page-title-row');
    if (titleRow) titleRow.appendChild(trigger);
    else badgeParent?.insertBefore(trigger, badgeNext);
    // A Project's name in its bar: one line that may end in an ellipsis (room_work.css), whole at the list's head.
    const name = panel && bar?.querySelector('.app-page-title');

    // ---- the surface: one floating list in every room, hung under the room's bar (room_work.css)
    const surface = element('div', 'rw-surface rw-shade');
    surface.id = `${uid}-surface`;
    surface.hidden = true;
    surface.tabIndex = -1;  // where a pointer open lands: a landing point, never a control
    surface.dataset.scope = scope;
    surface.setAttribute('role', 'dialog');
    // Names are authored text: the chrome in here is translated at the producer, so the overlay never walks it.
    surface.setAttribute('data-i18n-authored', '');
    // A Project's list starts with the room's whole name, which its title in the bar may cut (DESIGN "Shell").
    const head = name ? element('p', 'rw-title') : null;
    const list = element('div', 'rw-list');
    const note = element('p', 'rw-note');
    note.hidden = true;
    // The room's commands, the list's last group under its label (never a control): Search this chat at every width,
    // with the composer's "+" words and action, then what a narrow bar keeps here (Main's Restart and budget:
    // page_header.js); empty, it takes no room.
    const commands = element('div', 'rw-group rw-commands');
    commands.id = `${uid}-commands`;
    const extras = element('div', 'rw-extras');
    extras.setAttribute('role', 'group');
    extras.setAttribute('aria-labelledby', commands.id);
    const searchRow = search ? element('button', 'rw-command') : null;
    if (searchRow) {
        searchRow.type = 'button';
        searchRow.dataset.roomCommand = 'search';
        extras.append(searchRow);
    }
    // A failed start heads the list: the same state the capsule says, with Restart beside it (host_starting_status.js).
    const failure = createStartFailure(doc, { restart: () => confirmAndSendRestart({ openConfirmDialog, ws }) });
    const scroll = element('div', 'rw-shade-body scroll-fade-y');
    scroll.tabIndex = -1;  // where a pointer open lands: the inner scrollport, never a control
    scroll.append(...[head, failure.el, list, note, commands, extras].filter(Boolean));
    surface.append(scroll);
    // A zero-height anchor under the bar: the list follows the bar's real height at every width. Main's
    // header floats over the transcript, so its anchor is the header's own last child at its bottom edge.
    const shadeAnchor = element('div', 'rw-shade-anchor');
    shadeAnchor.appendChild(surface);
    if (bar) bar.appendChild(shadeAnchor);
    else if (asPanel) page.querySelector('.chat-panel-statusbar')?.insertAdjacentElement('afterend', shadeAnchor);
    else page.appendChild(shadeAnchor);
    // The element that says "open" for CSS: the Project panel, or Main's header. Every Project's room shares the panel,
    // so the marker names the list that set it, and a list takes back only its own (at its fade's end, at its teardown):
    // a Project left while its list fades never uncovers the next one's open list.
    const openHost = panel || (asPanel ? null : bar);
    const cover = () => openHost?.setAttribute('data-rw-open', surface.id);
    const uncover = () => {
        if (openHost?.getAttribute('data-rw-open') === surface.id) openHost.removeAttribute('data-rw-open');
    };

    // The list hangs under the bar's capsules, measured again whenever the open list paints.
    function placeSurface() {
        if (bar) hangUnderCapsules(bar, shadeAnchor);
    }

    // ---- Back to reading: one explicit return to the passage a navigation left
    const back = element('button', 'rw-back');
    back.type = 'button';
    back.hidden = true;
    const backGlyph = decorative(element('span', 'rw-back-glyph'));
    backGlyph.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 14 4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-3"/></svg>';
    const backLabel = element('span', 'rw-back-label', 'Back to reading');
    back.append(backGlyph, backLabel);
    const live = element('span', 'rw-sr');
    live.setAttribute('role', 'status');
    (page.querySelector('.chat-input-wrap') || page).appendChild(back);
    page.appendChild(live);

    // ---- state
    let open = false;
    let destroyed = false;
    let rows = [];
    let frozen = null;          // key -> { row, slot } while open: order and slots hold until close
    let order = [];
    let backAnchor = null;
    let backPlace = null;       // where Back returns when the passage was let go: its page, or the present
    let backTimer = 0;
    let focusTimer = 0;
    let outsideClickTimer = 0;
    let outsideClick = null;
    let scheduled = 0;
    let lastInside = false;
    let pressing = false;       // a pointer press until its click: focus moves meanwhile change no row
    let latestLabel = null;
    let detailSequence = 0;
    let menuIntent = 0;
    let navigationIntent = 0;
    const expanded = new Set();  // keys whose details are open (cleared on close)
    const lookups = new Map();   // id -> what a press found for an unloaded row, and for which census facts (cleared on close)
    const views = new Map();     // key -> painted row
    const detailNames = new Map();
    const detailReads = new Set();
    const disposers = [];
    disposers.push(bindScrollFade(scroll), noticesBelow(surface));  // the page's notices stand below the open list
    // Helper sessions on another computer: their cards' facts and the outage line under this room's bar.
    const remote = createRemoteSessions({ page, records, ws: ws?.socket ?? ws, latest: () => stateSnapshots?.latest?.() });
    disposers.push(() => remote.destroy());
    const listen = (target, type, fn, options) => {
        if (!target?.addEventListener) return;
        target.addEventListener(type, fn, options);
        disposers.push(() => target.removeEventListener?.(type, fn, options));
    };
    if (titleRow) {
        listen(titleRow, 'click', (event) => {
            if (!trigger.disabled && !trigger.hidden && !event.target?.closest?.('.rw-trigger')) trigger.click();
        });
    }

    // ---- model
    // The owner's own message for a direct turn or an unconfirmed send, by its exact client id.
    function bubbleFor(cmid) {
        if (!cmid) return null;
        for (const bubble of messagesDiv.querySelectorAll('.chat-bubble.user')) {
            if (bubble.dataset?.clientMessageId === cmid) return bubble;
        }
        return null;
    }

    // `text` is the bounded visible name; `full` is the whole one, for the accessible name and the details.
    // Its card's name first; a root without a card can use the same census's proven run name. The work's own
    // name follows (never a Continue's "Continue: …" title).
    function nameOf(item, bubble) {
        const named = (full, source) => ({ text: clip(full, NAME_CHARS), full, source });
        const coinedOnCard = clean(item.record?.suggestedName);
        if (coinedOnCard) return named(workTitle(coinedOnCard, item.record.ownTimeTitle), 'card');
        const early = names.get(item.episode);
        const runName = item.runTitle;
        if (runName && !early?.adopted && !early?.coinedName) return named(workTitle(runName.text, runName.own_time_title), 'work');
        const work = clean(item.work?.name);
        if (work) return named(work, 'work');
        const own = clean(item.record?.titleEl?.textContent);
        if (own) return named(own, 'card');
        // Before a first root has a census name, the early notification can name it in its own right.
        const coined = clean(early?.name);
        if (coined) return named(workTitle(coined, early.ownTimeTitle && item.id === item.episode
            && (item.attempt == null || item.attempt <= 1)), 'task_named');
        const read = clean(detailNames.get(item.id));
        if (read) return named(read, 'task_detail');
        const said = clean(bubble?.querySelector?.('.message')?.textContent);
        if (said) return { text: fmt('Reply to “{text}”', { text: clip(said, REPLY_CHARS) }),
            full: fmt('Reply to “{text}”', { text: said }), source: 'owner_message' };
        if (item.kind === 'question') {
            // The question's own words name its row; a row that carries none (Main's own question) keeps a plain name.
            // Its opening words, plain and bounded: the card it leads to holds the whole question.
            const words = questionWords(item.said?.question, REPLY_CHARS);
            return words ? { text: words, full: words, source: 'question' }
                : named(tr('room_work.name.question', 'Question'), 'neutral');
        }
        const when = clock(item.startedAt);
        if (item.kind === 'task') return named(when ? fmt('Task started {time}', { time: when }) : tr('room_work.name.task', 'Task'), 'neutral');
        // A turn with no owner message of its own (a consciousness wake-up) is not a reply.
        if (!item.cmid) return named(when ? fmt('Turn started {time}', { time: when }) : tr('room_work.name.turn', 'Turn in this chat'), 'neutral');
        return named(tr('room_work.name.earlier', 'Reply to an earlier message'), 'neutral');
    }

    // The current work of this room, by its id: what a press re-checks before any effect.
    const workOf = (id) => listOf(works()?.works).find((work) => String(work.work_id) === id) || null;

    function collect() {
        // A closed socket or a host that is not ready proves nothing current: each work stays, unconfirmed (a ring)
        // and without controls, as an incomplete body leaves it.
        const current = connected() && hostReady();
        const state = works() || {};
        const items = [];
        for (const work of listOf(state.works)) {
            const id = String(work.work_id || '');
            if (!id) continue;
            const episode = String(work.episode?.task_id || id);
            const shown = current ? work : { ...work, activity: 'unknown', because: [], tails: [], last_resume: undefined,
                turn: [], confirmed: false, mark: 'ring' };
            const view = workRowView(shown, { stopping: records.get(episode)?.cancelPendingPolicy || '' });
            const attempt = state.attempts?.get(episode) ?? null;
            const memberAttempt = state.memberStates?.get(episode)?.queue_attempt;
            const runTitle = current && work.confirmed !== false && work.episode?.live === true && id === episode
                && (memberAttempt == null || memberAttempt === attempt)
                ? verifiedRunTitle(state.runTitles?.get(episode), episode, attempt) : null;
            items.push({ id, kind: work.kind === 'task' ? 'task' : 'direct', work, record: workCard(work, records), view,
                episode, attempt, runTitle, activity: current ? String(work.activity || '') : 'unknown',
                online: current, confirmed: current && work.confirmed !== false, cmid: String(work.client_message_id || ''),
                startedAt: Number(work.since) || 0 });
        }
        for (const [cmid, sent] of pending) {
            items.push({ id: `pending:${cmid}`, kind: 'pending', work: null, record: null, confirmed: true, cmid,
                startedAt: Math.floor((Number(sent?.timestamp) || 0) / 1000), episode: '', attempt: null, activity: 'pending',
                view: { word: tr('room_work.sending', 'Sending…'), secondary: '', tone: 'live', mark: 'moving', owner: false,
                    outcome: '', focus: '' } });
        }
        // Every question of the room's turn is reachable from the list: a confirmed work's row leads to its first one
        // (decorate), and each further question of that work, one whose work is unconfirmed (its row offers no way
        // there) or one no listed work holds (its work ended), has its own row.
        const linked = new Set(listOf(state.works).filter((work) => work.confirmed !== false)
            .map((work) => workQuestion(work)).filter(Boolean).map((ask) => `${ask.taskId}:${ask.quizId}`));
        for (const entry of current ? listOf(state.room?.turn) : []) {
            if (!['question', 'open_question'].includes(entry?.kind) || !entry.task_id) continue;
            if (entry.work_id ? !entry.quiz_id : entry.kind !== 'open_question') continue;
            const ask = { taskId: String(entry.task_id), quizId: String(entry.quiz_id || '') };
            const key = `${ask.taskId}:${ask.quizId}`;
            if (linked.has(key) || items.some((item) => item.id === `question:${key}`)) continue;
            // The question's own row, held with its item (work_status.reconcileWorkState): its card's words say its
            // state here too, never new ones.
            const said = state.questions?.get?.(key);
            // Without its row, a question its task stands on waits for the answer and an answer whose delivery is
            // unknown says so (the item's code); any other is plainly unanswered.
            const fallback = entry.kind === 'question' ? { quiz_state: 'open', wait_for_answer: true }
                : entry.code === 'delivery_unknown'
                    ? { quiz_state: 'answered', question_delivery: { state: 'owed', reason_code: 'late_answer_delivery_unknown' } }
                    : { quiz_state: 'open' };
            items.push({ id: `question:${key}`, kind: 'question', work: null, record: null,
                confirmed: true, online: true, cmid: '', startedAt: 0, episode: ask.taskId, attempt: null,
                activity: 'waiting', ask, said,
                view: { word: questionPresentation(said || fallback).status, secondary: '', tone: 'held',
                    mark: 'none', owner: true, outcome: '', focus: '' } });
        }
        // A Project with no work listed keeps its way to the latest represented root card, beside any question row.
        if (asPanel && !items.some((item) => item.kind !== 'question')) {
            const latest = latestRepresentedRoot([...records.values()]);
            if (latest) items.push({ id: latest.groupId, kind: 'task', work: null, record: latest, latest: true,
                view: cardRowView(desiredLiveCardPhase(latest, replayTerminalPhase(latest)), { settled: latest.finished,
                    closing: latest.finished ? closingLine(latest) : observedCauseOf(latest) }),
                confirmed: false, cmid: '', startedAt: 0, episode: latest.groupId, attempt: null, activity: '' });
        }
        return items.map(decorate);
    }

    function decorate(item) {
        const { view, record, work } = item;
        const card = drawnCard(record) ? record.root : null;
        const bubble = item.cmid && !card ? bubbleFor(item.cmid) : null;
        const name = nameOf(item, bubble);
        const finished = Boolean(item.latest && record?.finished);
        // The owner's turn first, then moving work, then work that waits; unconfirmed work last.
        const group = item.latest ? 'latest' : view.tone === 'unknown' ? 'unconfirmed'
            : view.owner ? 'needs' : view.tone === 'live' ? 'progress' : 'waiting';
        const sub = { queued: 1, waiting: 2, paused: 3 }[item.activity] || 0;
        // The server's controls for a work it lists, even one it could not confirm (Stop stays offered); a work kept
        // from an incomplete body and every work over a closed socket has none.
        const controls = work && item.online ? workControls(work) : null;
        return {
            key: item.id, id: item.id, kind: item.kind, name: name.text, fullName: name.full, nameSource: name.source,
            view, group, slot: group, rank: GROUP_RANK[group] * 10 + sub, confirmed: item.confirmed,
            latest: Boolean(item.latest), settled: finished, outcomeKnown: finished, episode: item.episode,
            attempt: item.attempt, activity: item.activity, work,
            card: Boolean(card), target: card || bubble, loaded: Boolean(card || bubble),
            startedAt: item.startedAt, cmid: item.cmid, controls,
            canMenu: Boolean(controls && workMenuActions(controls).length), resume: controls?.resume || '',
            question: item.confirmed ? item.ask || workQuestion(work) : null, tone: view.tone,
        };
    }

    // A press's answer (loading|absent|moved|unknown) holds while the work's facts stay as they were:
    // work that changed may have a message now, so its row claims nothing again until a press asks.
    const lookupFacts = (row) => `${row.activity}|${row.episode}|${row.attempt ?? ''}|${row.cmid || ''}`;
    function lookupOf(row) {
        const found = lookups.get(row.id);
        if (found && found.state !== 'loading' && found.facts !== lookupFacts(row)) lookups.delete(row.id);
        return lookups.get(row.id)?.state || '';
    }

    // Work that left the projection while the list is open: its row stays, settled, until close. Finish withdraws
    // the controls, never the way to its name, card or details; the word is its card's own final one, if known.
    function settled(row) {
        const record = records.get(row.episode) || records.get(row.id);
        const outcome = record?.finished ? desiredLiveCardPhase(record, replayTerminalPhase(record)) : null;
        const card = workCard({ episode: { task_id: row.episode }, work_id: row.id }, records)?.root || null;
        const target = card || (row.cmid ? bubbleFor(row.cmid) : null);
        const view = outcome ? cardRowView(outcome, { settled: true, closing: closingLine(record) })
            : { word: tr('room_work.ended', 'No longer listed as active'), secondary: '', tone: 'ended', mark: 'ring',
                owner: false, outcome: '', focus: '' };
        const name = nameOf({ ...row, record }, target);
        const refreshedName = name.source === 'neutral' ? {} : { name: name.text, fullName: name.full, nameSource: name.source };
        return { ...row, ...refreshedName, view, group: 'ended', settled: true, outcomeKnown: Boolean(outcome), canMenu: false,
            controls: null, resume: '', question: null, card: Boolean(card), target, loaded: Boolean(target),
            tone: view.tone };
    }

    const sorter = (a, b) => (a.rank - b.rank) || (b.startedAt - a.startedAt) || a.key.localeCompare(b.key);

    // While open, order and each row's slot hold; words, verbs and motion update in place, so no existing
    // node moves under the keyboard or the pointer. New rows append.
    function arrange(collected) {
        if (!open || !frozen) return [...collected].sort(sorter);
        const byKey = new Map(collected.map((row) => [row.key, row]));
        const out = [];
        for (const key of [...order]) {
            const kept = frozen.get(key);
            let fresh = byKey.get(key);
            if (!fresh && kept.row.kind === 'pending' && kept.row.cmid) {
                // The owner's send that the host turned into a turn takes the same place.
                // A progress card may already own the turn's slot before its census arrives.
                // In that case keep that view; the old send settles normally until close.
                fresh = [...byKey.values()].find((row) => row.kind !== 'pending'
                    && row.cmid === kept.row.cmid && !order.includes(row.key));
                if (fresh) {
                    order[order.indexOf(key)] = fresh.key;
                    frozen.delete(key);
                    // Identity changes, not the reader's node: preserve selection and focus in this slot.
                    const view = views.get(key);
                    if (view) { views.delete(key); views.set(fresh.key, view); }
                }
            }
            if (fresh) { byKey.delete(fresh.key); out.push({ ...fresh, slot: kept.slot }); } else out.push(settled(kept.row));
        }
        for (const row of [...byKey.values()].sort(sorter)) { order.push(row.key); out.push(row); }
        for (const row of out) if (!row.settled || !frozen.has(row.key)) frozen.set(row.key, { row, slot: row.slot });
        return out;
    }

    // ---- rows
    function viewFor(row) {
        let view = views.get(row.key);
        if (view) return view;
        const el = element('div', 'rw-row');
        el.dataset.id = row.id;
        // main: the row's one primary target, the way to its card or (no card loaded) its details
        const main = element('div', 'rw-main');
        const nameEl = element('span', 'rw-name');
        nameEl.id = `${uid}-name-${(detailSequence + 1)}`;
        const state = element('span', 'rw-state');
        const mark = createStatusMark(doc);
        const word = element('span', 'rw-word');
        const secondary = element('span', 'rw-secondary');
        const where = element('span', 'rw-where');
        const chev = decorative(element('span', 'rw-chev'));
        where.append(chev);
        state.append(mark, word, secondary, where);
        // The episode's own focus line, quieter, under the state (work_status.workRowView's `focus`).
        const focus = element('span', 'rw-focus');
        focus.hidden = true;
        main.append(nameEl, state, focus);
        const verb = element('span', 'rw-verb');
        const moreSlot = element('span', 'rw-more-slot');
        const detail = element('div', 'rw-detail');
        detail.id = `${uid}-detail-${(detailSequence += 1)}`;
        detail.hidden = true;
        el.append(main, verb, moreSlot, detail);
        view = { el, main, nameEl, mark, word, secondary, focus, where, chev, verb, moreSlot,
            detail, question: null, resume: null, resumeTarget: '', more: null, row: null, full: null, detailKey: '',
            episode: undefined };
        // The name stays selectable text: a drag that selected it does not navigate.
        bindContentButton(main, () => activateRow(view.row), () => rowIsTarget(view.row));
        // Keyboard focus shows the whole name (CSS unclamps it), and only the row keyboard reads shows it. Not
        // :focus-within, and a press changes no row: nothing in the list moves under a pointer. A row folding on
        // the focus a press gives it, or on the blur a press elsewhere causes, would move the pressed row (or
        // the ⋯ a menu opens from) before mouse-up; a grown row folds when keyboard focus reads another row or
        // the list closes.
        main.addEventListener('focus', () => {
            if (pressing) return;
            let keyboard = false;
            try { keyboard = main.matches?.(':focus-visible') === true; } catch { /* an engine without the selector */ }
            if (keyboard) for (const other of views.values()) if (other !== view) other.el.dataset.reading = '0';
            el.dataset.reading = keyboard ? '1' : '0';
        });
        main.addEventListener('blur', () => { if (!pressing) el.dataset.reading = '0'; });
        views.set(row.key, view);
        return view;
    }

    const rowIsTarget = (row) => Boolean(row) && (Boolean(row.target?.isConnected) || row.kind !== 'pending');

    function activateRow(row) {
        if (!row) return;
        // A question's own row leads where its View question does: it is no task whose message history could find.
        if (row.kind === 'question') { if (row.question) void viewQuestion(row); return; }
        if (row.target?.isConnected) navigate(row);
        else if (row.kind === 'pending') return;
        else if (history && !['absent', 'moved', 'loading'].includes(row.lookup)) void reveal(row);
        else toggleDetail(row.key);
    }

    function toggleDetail(key) {
        if (expanded.has(key)) expanded.delete(key); else expanded.add(key);
        const row = rows.find((candidate) => candidate.key === key);
        if (row) paintRow(row);
    }

    function paintRow(row) {
        const view = viewFor(row);
        view.row = row;
        const { el, main } = view;
        const asks = row.kind === 'question' && Boolean(row.question);
        const navigable = asks || Boolean(row.target?.isConnected);
        // An unloaded row asks the room's history on its press: until then it claims nothing about where its message is.
        const lookable = !navigable && !['pending', 'question'].includes(row.kind) && Boolean(history)
            && !['absent', 'moved'].includes(row.lookup);
        // Opened details survive a census change; a press then asks again where its message is.
        const detailable = !navigable && row.kind !== 'pending' && (!history || Boolean(row.lookup) || expanded.has(row.key));
        const isOpen = detailable && expanded.has(row.key);
        Object.assign(el.dataset, {
            id: row.id,
            slot: row.slot, kind: row.kind, tone: row.tone, settled: row.settled ? '1' : '0', open: isOpen ? '1' : '0',
        });
        const full = row.fullName || row.name;
        // Every row says its state under its name (5A); where an unloaded row's message is, its press finds out.
        const state = [row.view.word, row.view.secondary].filter(Boolean).join(' · ');
        if (navigable || lookable || detailable) {
            main.setAttribute('role', 'button');
            main.tabIndex = 0;
            main.setAttribute('aria-label', asks ? fmt('View question: {name}, {state}', { name: full, state })
                : navigable ? fmt(row.card ? 'Go to task: {name}, {state}' : 'Go to message: {name}, {state}', { name: full, state })
                : lookable ? fmt('Open: {name}, {state}', { name: full, state })
                    : fmt('Details: {name}, {state}', { name: full, state }));
            if (row.lookup === 'loading') main.setAttribute('aria-busy', 'true');
            else main.removeAttribute('aria-busy');
            if (detailable) {
                main.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
                main.setAttribute('aria-controls', view.detail.id);
            } else {
                main.removeAttribute('aria-expanded');
                main.removeAttribute('aria-controls');
            }
        } else {
            for (const name of ['role', 'tabindex', 'aria-label', 'aria-expanded', 'aria-controls', 'aria-busy']) main.removeAttribute(name);
        }
        main.dataset.target = asks ? 'question' : navigable ? 'card' : lookable ? 'history' : detailable ? 'details' : 'none';
        // The whole name is in the DOM; CSS clamps it to two lines, focus and open details show it whole.
        if (view.full !== full) { view.full = full; view.nameEl.textContent = full; }
        // The work's shape in its word's ink; something in it that waits for the owner takes the owner's hue as
        // status_mark.js markView draws it (a pause is not the owner's move), and a known outcome is a dot in the
        // outcome's tone beside its word.
        paintStatusMark(view.mark, markView({ mark: row.view.mark, owner: row.view.owner, outcome: row.view.outcome }));
        if (view.word.textContent !== row.view.word) view.word.textContent = row.view.word;
        const secondary = String(row.view.secondary || '');
        if (view.secondary.textContent !== secondary) view.secondary.textContent = secondary;
        view.secondary.hidden = !secondary;
        const focus = String(row.view.focus || '');
        if (view.focus.textContent !== focus) view.focus.textContent = focus;
        view.focus.hidden = !focus;
        view.chev.hidden = !detailable;
        view.where.hidden = !detailable;
        view.detail.hidden = !isOpen;
        if (isOpen) {
            const lines = rowDetailLines(row);
            const key = lines.map((line) => line.join('\u0000')).join('\u0001');
            if (view.detailKey !== key) {
                view.detailKey = key;
                view.detail.textContent = '';
                for (const [label, text] of lines) {
                    const line = element('p', 'rw-detail-line');
                    line.append(element('span', 'rw-detail-label', label), element('span', '', text));
                    view.detail.appendChild(line);
                }
            }
        }
        // A new episode (or a new attempt of it) never inherits a menu opened for the previous one.
        const episode = `${row.episode}|${row.attempt ?? ''}`;
        if (view.episode !== undefined && view.episode !== episode
            && view.more?.getAttribute('aria-expanded') === 'true') {
            menuIntent += 1;
            closeTaskControlMenu();
        }
        view.episode = episode;
        reconcileActions(view, row);
    }

    function reconcileActions(view, row) {
        const keepFocus = (node, fallback) => {
            if (node && doc.activeElement === node) (fallback || view.more || view.main).focus?.({ preventScroll: true });
        };
        const full = row.fullName || row.name;
        const wantQuestion = Boolean(row.question) && !row.settled;
        if (wantQuestion && !view.question) {
            const button = element('button', 'rw-action rw-pill rw-pill-question', tr('room_work.view_question', 'View question'));
            button.type = 'button';
            button.addEventListener('click', (event) => {
                event?.stopPropagation?.();
                if (view.row?.question) void viewQuestion(view.row);
            });
            view.question = button;
            view.verb.prepend(button);
        } else if (!wantQuestion && view.question) {
            keepFocus(view.question);
            view.question.remove();
            view.question = null;
        }
        // It goes to the question; it never sends, selects or fills in an answer.
        view.question?.setAttribute('aria-label', fmt('View question: {name}', { name: full }));
        if (view.question) {
            const label = tr('room_work.view_question', 'View question');
            if (view.question.textContent !== label) view.question.textContent = label;
        }
        // Resume stands only where the work's own Resume control names its exact target.
        const wantResume = row.settled ? '' : row.resume;
        // Close stands only where the work's own Close names this row's exact episode, found among all its controls
        // (a Stop for the same task may come first): a helper's Close sits on that helper's own card and Activity row.
        const closeNow = (current) => (currentControls(current) ? workCloseOffer(workOf(current.id), current.episode) : '');
        const wantClose = row.settled ? '' : closeNow(row);
        if (view.close && (view.close.offer !== wantClose || view.close.targetId !== row.episode)) {
            keepFocus(view.close); view.close.remove(); view.close = null;
        }
        if (wantClose && !view.close) {
            const button = createTaskCloseButton(row.episode, { onSettled: refresh, nameId: view.nameEl.id,
                tokenNow: () => (closeNow(view.row) === wantClose && view.row.episode === row.episode ? wantClose : ''),
            });
            button.offer = wantClose;
            button.targetId = row.episode;
            // The same neutral capsule as Resume beside it: closing a tail is not urgent.
            button.classList.add('rw-action', 'rw-pill', 'rw-pill-resume');
            view.close = button;
            view.verb.append(button);
        }
        if (view.resume && view.resumeTarget !== wantResume) {
            keepFocus(view.resume);
            view.resume.remove();
            view.resume = null;
        }
        if (wantResume && !view.resume) {
            // The shared button re-checks the work's control at press time; its target never changes.
            view.resume = createTaskResumeButton(wantResume, {
                canResume: () => currentControls(view.row)?.resume === wantResume, onSettled: refresh,
            });
            view.resume.classList.add('rw-action', 'rw-pill', 'rw-pill-resume');
            view.resumeTarget = wantResume;
            view.verb.append(view.resume);
        }
        if (view.resume) {
            const label = tr('task.control.resume', 'Resume');
            if (view.resume.textContent !== label) view.resume.textContent = label;
        }
        // The ⋯ is the one door to every other action: the work's own controls, each aimed at its exact target.
        const wantMore = row.canMenu && !row.settled;
        const actionKey = wantMore ? menuActionKey(row.controls,
            Boolean(records.get(row.episode)?.cancelPendingPolicy)) : '';
        // A row may keep its menu door while the actions behind it change (Working → Paused),
        // or while an action's target changes under the same label (e.g. an earlier root's Pause).
        // Withdraw the old portal immediately, not just its ability to dispatch stale actions.
        if (view.actionKey !== actionKey && view.more?.getAttribute('aria-expanded') === 'true') {
            menuIntent += 1;
            closeTaskControlMenu();
        }
        view.actionKey = actionKey;
        if (wantMore && !view.more) {
            const button = element('button', 'rw-more');
            button.type = 'button';
            button.innerHTML = SHELL_ICONS.more;  // the shell's one ⋯ (page_icons.js)
            button.setAttribute('aria-haspopup', 'menu');
            button.setAttribute('aria-expanded', 'false');
            button.addEventListener('click', (event) => {
                event?.stopPropagation?.();
                if (view.row?.canMenu) void openControls(view.row, button);
            });
            view.more = button;
            view.moreSlot.append(button);
        } else if (!wantMore && view.more) {
            if (view.more.getAttribute('aria-expanded') === 'true') {
                menuIntent += 1;
                closeTaskControlMenu();
            }
            keepFocus(view.more, view.main.tabIndex >= 0 ? view.main : null);
            view.more.remove();
            view.more = null;
        }
        if (view.more) view.more.dataset.id = row.episode;  // Pause reads its exact target here, never the nearest card
        view.more?.setAttribute('aria-label', fmt('Task actions: {name}', { name: full }));
        view.el.dataset.verb = view.question ? 'question' : (view.resume || view.close) ? 'resume' : '';
        // Whether the row has its ⋯: a question's row without one gives View question the row's end (room_work.css).
        view.el.dataset.more = view.more ? '1' : '0';
    }

    // The work's current controls, only while the list is shown over a live connection and the projection still
    // lists the same episode (and attempt): a press re-checks them before any effect.
    function currentControls(row, work = row ? workOf(row.id) : null) {
        const current = open && !destroyed && !page.hidden && page.isConnected && connected() && hostReady()
            && work && String(work.episode?.task_id || work.work_id) === row.episode
            && (works()?.attempts?.get?.(row.episode) ?? null) === row.attempt;
        return current ? workControls(work) : null;
    }

    // A loaded card stops through its own card path, so its chip follows at once; a row without a card first
    // reads the durable record, as Activity does, so a stop already pending is not offered again as a fresh Wrap up.
    async function openControls(row, anchor) {
        const intent = ++menuIntent;
        if (!currentControls(row)) return;
        const loaded = (id) => { const record = records.get(id); return record && !record.finished && cancelRunFromCard ? record : null; };
        let cancelPending = Boolean(records.get(row.episode)?.cancelPendingPolicy);
        if (!loaded(row.episode)) {
            let stored = null;
            try { stored = await fetchTaskDetailStrict(row.episode); } catch (exc) {
                if (exc?.status !== 404) {
                    console.warn('task state read failed', exc);
                    // The shared failure words (U131); the raw text is the log's.
                    return void showToast(fmt('Task state did not refresh. {reason}', { reason: failureValue(exc) }), 'error');
                }
            }
            if (intent !== menuIntent || !anchor.isConnected || !currentControls(row)) return;
            cancelPending = taskCancelPending(stored);
        }
        const openedWork = workOf(row.id);
        const opened = currentControls(row, openedWork);
        if (!opened) return;
        const stillOffered = workMenuTargetGuard(opened, { cancelPending });
        const canAct = (action) => {
            const current = currentControls(row);
            if (intent !== menuIntent || !anchor.isConnected || !current || taskControlBusy(row.episode)) return false;
            return stillOffered(action, current, {
                cancelPending: cancelPending || Boolean(records.get(row.episode)?.cancelPendingPolicy),
            });
        };
        const stopOne = (target, action) => (loaded(target) ? cancelRunFromCard(loaded(target), action) : requestStop(target, action));
        if (openWorkControls(anchor, openedWork, { cancelPending, canAct, stopOne, afterAction: () => refresh() })) {
            const view = views.get(row.key);
            if (view) view.actionKey = menuActionKey(opened, Boolean(records.get(row.episode)?.cancelPendingPolicy));
        }
    }

    // ---- paint
    function render() {
        if (destroyed) return;
        // Main mounts before the install's language arrives; the authored subtree has no overlay.
        const label = asPanel ? tr('room_work.scope.project', 'Work in this project')
            : tr('room_work.scope.main', 'Work in this chat');
        if (surface.getAttribute('aria-label') !== label) surface.setAttribute('aria-label', label);
        rows = arrange(collect()).map((row) => Object.assign(row, { lookup: lookupOf(row) }));
        placeChip();
        // Search this chat is the composer's "+" words, read through their own source translation here, where the
        // overlay never walks (data-i18n-authored); the group's label is this list's own.
        for (const [node, text] of [[commands, tr('room_work.commands', 'Room commands')],
            [searchRow, tx('Search this chat')]]) if (node && node.textContent !== text) node.textContent = text;
        commands.hidden = !extras.children.length;
        paintTrigger();
        paintNote();
        if (!open) return;
        placeSurface();
        if (head) {
            const whole = clean(name.textContent);
            if (head.textContent !== whole) head.textContent = whole;
            head.hidden = !whole;
        }
        const keys = new Set(rows.map((row) => row.key));
        for (const [key, view] of views) {
            if (!keys.has(key)) { view.el.remove(); views.delete(key); expanded.delete(key); }
        }
        const children = [];
        rows.forEach((row, index) => {
            prefetchName(row);
            paintRow(row);
            const { el } = views.get(row.key);
            el.style.setProperty('--rw-i', String(Math.min(index, 6)));
            // Only the Project's latest root is labelled, so it never reads as current work.
            if (row.slot === 'latest' && !children.includes(latestLabel)) {
                latestLabel ||= element('div', 'rw-group');
                const label = tr('room_work.latest', 'Latest task');
                if (latestLabel.textContent !== label) latestLabel.textContent = label;
                children.push(latestLabel);
            }
            children.push(el);
        });
        if (latestLabel && !children.includes(latestLabel)) latestLabel.remove();
        // Nodes move only where the sequence differs, so a focused row is never detached.
        children.forEach((node, index) => {
            if (list.children[index] !== node) list.insertBefore(node, list.children[index] || null);
        });
    }

    // DESIGN "Page header": a phone's capsule (the stack layout under a finger) is the room's name and its mark in
    // every state, so it keeps one width and measures no word. Elsewhere (a desk's narrow window too), and in Telegram's
    // row, drop a cut step, then the whole word, in one task before paint. With no mark drawn (Starting…) the word is all
    // the capsule says: it stays, cut if it must be. The control's name keeps the full status. Observe the capsule's width
    // AFTER fitting to avoid a hide/show loop.
    // A cut Project name takes the chip's word (not its accessible state) where the room covers Main; on a desk only a
    // name showing no start does (showsStart), then the bar tightens if still needed (#5001). Panic never yields.
    // In Telegram, if Main's title won't fit beside the mark, or a Project's name shows no start beside a word with no
    // mark, give the capsule to the status and retry its whole word.
    let fittedInputs = [], fittedWidth = null, fitNeeded = false, narrow = false, prefixInk;
    // Whether a box that ellipsizes its line cuts it, to the fraction of a pixel: an ellipsis shows for any overflow,
    // while scrollWidth rounds a word a fraction too wide down to its box (a "Sendi…" measured as fitting on a 393 pt
    // phone). The box's whole width is read by letting it take that width for a moment (room_work.css .rw-measure-whole),
    // in the same task, so nothing paints between.
    function cuts(box) {
        if (!box) return false;
        if (box.scrollWidth > box.clientWidth + 1) return true;
        if (!box.getClientRects?.().length) return false;
        const given = box.getBoundingClientRect().width;
        box.classList.add('rw-measure-whole');
        const whole = box.getBoundingClientRect().width;
        box.classList.remove('rw-measure-whole');
        return whole > given + 0.01;
    }
    // Whether a cut name shows its first three characters and an ellipsis (a shorter name all of itself; three is an
    // implementation choice), in its own font, as the composer measures a capsule's prefix (composer_owner_controls.js).
    function showsStart(box) {
        const style = globalThis.getComputedStyle?.(box);
        const ink = prefixInk ??= doc.createElement('canvas').getContext?.('2d');
        if (!style || !ink) return true;
        ink.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
        const letters = Array.from(box.textContent.trim());
        const start = letters.length > 3 ? `${letters.slice(0, 3).join('')}…` : letters.join('');
        return box.getBoundingClientRect().width >= ink.measureText(start).width;  // A fraction short drops a letter.
    }
    // A Project's consciousness chip in its bar (not the row it becomes in Telegram's shared row).
    const barChip = () => name && [...bar.querySelectorAll('.cx-chip')].find((node) => !extras.contains(node));
    function fitWord() {
        if (destroyed || page.hidden) return;  // Every Project shares one bar: a room away writes none of its fits.
        fitNeeded = false;
        delete trigger.dataset.word;
        delete trigger.dataset.step;
        if (titleRow) delete titleRow.dataset.title;
        const chip = barChip();
        if (chip) delete chip.dataset.fit;
        if (name) delete bar.dataset.fit;
        const cut = () => { renderWord(); return cuts(statusBadge); };
        const marked = !mark.hidden || !question.hidden;
        const fold = () => { trigger.dataset.word = marked ? 'off' : 'cut'; };
        const shell = { root: doc.documentElement };
        if (marked && titleRow && isStackLayout(shell) && isCoarsePointer(shell) && !inSharedRow()) fold();
        else {
            let clipped = cut();
            if (clipped && statusBadge.dataset.step) {
                trigger.dataset.step = 'off';
                clipped = cut();
            }
            if (clipped) fold();
            const title = inSharedRow() && titleRow?.querySelector('.app-page-title');
            if (title && (name ? trigger.dataset.word === 'cut' && !showsStart(title) : cuts(title))) {
                titleRow.dataset.title = 'off';
                delete trigger.dataset.word;
                if (cut()) fold();
            }
        }
        // The chip yields first, then the bar's gaps and insets (room_work.css). On a desk both are judged beside a cut word's
        // least width in every state, so a status change moves neither the chip nor Panic.
        const covers = roomCoversMain(shell), word = trigger.dataset.word;
        if (name && !covers) trigger.dataset.word = 'cut';
        const yields = cuts(name) && (covers || !showsStart(name));
        if (chip && yields) chip.dataset.fit = 'mark';
        if (yields && !covers && !showsStart(name)) bar.dataset.fit = 'tight';
        if (word) trigger.dataset.word = word; else delete trigger.dataset.word;
        fittedWidth = titleRow?.clientWidth;
        refreshTriggerWords();  // Keep the rendered word in its resulting scope as well as its source.
        fittedInputs = fitInputs();
    }

    // In Telegram's shared row (style.css "Telegram's shared row") the bar keeps the room's name and Panic beside
    // Telegram's own controls, and the consciousness chip becomes a row of the commands that close the work list, before
    // Restart and the budget, as those two leave a narrow bar (page_header.js). One node: it returns to the bar's end group
    // when the row is the page's own again or the room leaves the screen.
    function inSharedRow() {
        const root = doc.documentElement;
        return root?.dataset?.telegramFullscreen === 'active' && root.dataset.layout === 'stack';
    }
    function chipHome() {
        return [...(bar?.children || [])].find((node) => node.classList?.contains('app-page-actions')
            || node.classList?.contains('app-page-trailing')) || null;
    }
    function placeChip() {
        if (destroyed || !bar) return;
        const listed = inSharedRow() && !page.hidden && page.isConnected;
        const chip = listed ? [...bar.querySelectorAll('.cx-chip')].find((node) => !extras.contains(node))
            : extras.querySelector('.cx-chip');
        if (!chip) return;
        if (listed) {
            if (chip.parentNode !== extras) { delete chip.dataset.fit; if (searchRow) searchRow.after(chip); else extras.prepend(chip); }
        } else {
            const home = chipHome();
            if (home && chip.parentNode !== home) home.prepend(chip);
        }
        // While the chip is a row of the list, the room's capsule is the drawn way to its sheet and names that sheet too,
        // so a return from a page the sheet opened (page_places.js follows aria-controls) lands on the capsule, not on the
        // folded row or the sheet's empty anchor.
        const controls = listed ? `${uid}-surface ${chip.getAttribute('aria-controls') || ''}`.trim() : `${uid}-surface`;
        if (trigger.getAttribute('aria-controls') !== controls) trigger.setAttribute('aria-controls', controls);
    }

    function paintTrigger() {
        const step = clean(statusBadge.dataset.step);
        // A Project's list always has its head, the room's whole name, so its title opens it even with no work; a room's
        // commands (Search this chat) open it too; a failed start always has its line and Restart, a start its sentence of
        // what runs, and a socket the server answers around its sentence.
        const failed = startFailureCause({ badge: statusBadge, ready: hostReady(), latest: stateSnapshots?.latest?.() }) !== null;
        const starting = connected() && !hostReady();
        const listed = Boolean(head) || failed || starting || serverAnswers() || rows.length > 0 || extras.children.length > 0;
        // Word, tone, mark and what waits for the owner come together from the chat's producer
        // (work_status.roomStatusView via setStatus); the control paints them and never ranks row tones or reads a
        // class name for a second opinion. Before the producer's first answer the room is not online yet: an unknown
        // tone paints as offline.
        const tone = statusBadge.dataset.tone || 'offline';
        if (trigger.disabled !== !listed) trigger.disabled = !listed;
        if (trigger.dataset.tone !== tone) trigger.dataset.tone = tone;
        if (trigger.dataset.open !== (open ? '1' : '0')) trigger.dataset.open = open ? '1' : '0';
        if (trigger.getAttribute('aria-expanded') !== String(open)) trigger.setAttribute('aria-expanded', String(open));
        // The question glyph's own measure (below). A bar out of sight has no width and decides nothing: it keeps its last
        // answer until it has one, as its placement keeps its controls (page_header.js).
        if (bar?.clientWidth !== 0) narrow = compactBar(bar);
        // The work's shape in the word's ink; while something in the room waits for the owner (a question, or an action
        // only the owner takes) the mark takes the owner's hue as status_mark.js markView draws it, and the word keeps
        // its own ink: Working with a question elsewhere stays Working. A pause by the owner or by Ouroboros is not the
        // owner's move. The room at rest says Online beside its green dot.
        const owner = statusBadge.dataset.owner === '1';
        const view = tone === 'failed' && !owner ? START_FAILED
            : tone === 'online' && !owner ? AT_REST : markView({ mark: statusBadge.dataset.mark, owner });
        // On a narrow bar the owner's dot for a question the producer says waits is the question glyph; moving dots keep
        // their shape, and an action only the owner takes keeps the dot.
        const asks = narrow && view.shape === 'dot' && view.hue === 'owner'
            && (tone === 'wait' || ASKS.includes(statusBadge.dataset.amber));
        if (question.hidden !== !asks) question.hidden = !asks;
        const reshaped = paintStatusMark(mark, asks ? { shape: 'none' } : view);
        // The owner's move said in words too, where the word does not already say it.
        const amber = statusBadge.dataset.amber;
        const note = catalogChrome(say => amberNote(amber, say));
        if (waitNote.hidden !== !note.text) waitNote.hidden = !note.text;
        patchChromeText(waitNote, note.text, note.catalog, note.source);
        refreshTriggerWords();
        if (fitNeeded || reshaped || fitInputs().some((value, i) => value !== fittedInputs[i])) fitWord();
        paintTriggerTitle(step);
        if (!listed && open) close({ restoreFocus: false });
    }

    // Equal folded words can come from different sources or scopes and differ when unfolded. So can the shown room's Project
    // chip word, hidden for the name: its change (tomorrow's date dropped at midnight) moves no box a resize would report.
    const fitInputs = () => [chromeTextSource(statusBadge), statusBadge.statusTitle?.code, statusBadge.statusTitle?.source,
        statusBadge.textContent, statusBadge.className, statusBadge.dataset.step, statusBadge.dataset.tone,
        statusBadge.dataset.mark, statusBadge.dataset.owner, statusBadge.dataset.amber, open,
        !page.hidden && barChip()?.querySelector('.cx-chip-word')?.textContent];
    // The overlay doesn't watch the facts, disclosure or fit attributes; only a scoped source needs a recheck.
    function refreshTriggerWords() {
        for (const leaf of [statusBadge, waitNote]) { refreshScopedChrome(leaf); refreshScopedChrome(leaf, 'title'); }
    }

    // The rendered word, not the English waiting for the overlay's next frame.
    function renderWord() {
        if (statusBadge.statusTitle?.code) refreshScopedChrome(statusBadge);
        else translateNow(statusBadge.firstChild);
    }

    function paintTriggerTitle(step = clean(statusBadge.dataset.step)) {
        const badgeWord = clean(chromeTextSource(statusBadge));
        const { source = null, code } = statusBadge.statusTitle || {};
        // A title has its own scope. Resolve it now, even when the previous dictionary owned the badge word.
        let words = [source ?? badgeWord, badgeWord, code];
        if (step) {  // A known whole phrase wins. Otherwise give each part as its producer said it.
            const label = code ? statusBadge.textContent : isEnglish() ? badgeWord : translateString(badgeWord, statusBadge);
            words = [source, [clean(label), step].filter(Boolean).join(' · ')];
        }
        patchChromeAttribute(trigger, 'title', ...words);
        // The control's name says the badge's own rendered word (the title's scope can translate it otherwise), its step and
        // what waits for the owner, whatever the bar draws of them.
        renderWord();
        if (!waitNote.hidden) translateNow(waitNote);
        const said = [statusBadge.textContent, step, waitNote.hidden ? '' : waitNote.textContent];
        patchChromeAttribute(trigger, 'aria-label', null, said.map(clean).filter(Boolean).join(' · '));
    }

    function paintNote() {
        const latest = stateSnapshots?.latest?.();
        // The failed start the bar says, or the producer says under work words, so the list never says "starting" (U003).
        const cause = startFailureCause({ badge: statusBadge, ready: hostReady(), latest });
        failure.paint(cause, startHeld(hostBoot()));
        // Only the current complete, supervisor-ready projection over an open socket proves the room has no work
        // (work_status.js reconcileWorkState); a read without the projection, an incomplete one or a failed one (none
        // held) leaves the list unconfirmed.
        const proven = latest?.supervisor_ready === true && Array.isArray(latest.works) && latest.works_complete === true;
        const message = !connected() ? (serverAnswers()
            ? tr('room_work.note.server_answers', 'The server answers, but live updates cannot connect. Retrying automatically. If you use a proxy, check WebSocket forwarding and the server log.')
            : tr('room_work.note.reconnecting', 'Reconnecting — showing the last known state.'))
            : cause !== null ? '' : !hostReady() ? (startingStatus(hostBoot()).detail || tr('room_work.note.starting', 'Ouroboros is starting…'))
                : !proven ? tr('room_work.note.partial', 'Not all current work could be confirmed; this list may be incomplete.')
                    // A list that opened with nothing listed (a Project on its name, any room for its commands) says so
                    // in Activity's words.
                    : !rows.length ? tr('room_work.note.empty', 'Nothing running or queued.') : '';
        if (note.textContent !== message) note.textContent = message;
        note.hidden = !message || !open;
    }

    // ---- behaviour
    // The list folds away the way it unfolded: closed at once (its state, its focus), it stays drawn, inert, until its
    // motion ends; opened again meanwhile, it stops folding where it is. Its host keeps the open sheet's layer over the
    // composer (room_work.css) until then, so the fading list never slips under it.
    let folding = null;
    function foldAway() {
        const ms = motionMs('--motion-fade');
        if (!ms || reducedMotion() || typeof surface.animate !== 'function') {
            surface.hidden = true;
            uncover();
            return;
        }
        surface.inert = true;
        const fold = surface.animate(SHADE_FOLDS, { duration: ms, easing: 'ease-in', fill: 'forwards' });
        folding = fold;
        fold.finished.then(() => { if (folding === fold && !open) surface.hidden = true; }, () => {}).finally(() => {
            if (folding !== fold) return;
            folding = null;
            surface.inert = false;
            fold.cancel();
            if (!open) uncover();
        });
    }

    function firstControl() {
        const enabled = (node) => Boolean(node) && !node.hidden && !node.disabled;
        const restart = !failure.el.hidden ? failure.el.querySelector('.btn') : null;
        if (enabled(restart)) return restart;
        for (const row of list.children) {
            if (row.hidden) continue;
            const main = row.querySelector('.rw-main');
            if (enabled(main) && main.tabIndex === 0 && main.getAttribute('role') === 'button') return main;
            const action = [...row.querySelectorAll('.rw-action')].find(enabled);
            if (action) return action;
            const more = row.querySelector('.rw-more');
            if (enabled(more)) return more;
        }
        return [...extras.children].find((node) => enabled(node) && (node.tagName === 'BUTTON' || node.tabIndex >= 0)) || null;
    }

    function openSurface(viaKeyboard = false) {
        if (open || destroyed || trigger.disabled || trigger.hidden) return;
        open = true;
        frozen = new Map();
        order = [];
        if (folding) { const fold = folding; folding = null; surface.inert = false; fold.cancel(); }
        surface.hidden = false;
        cover();
        render();
        // A pointer open lands on the (ring-less) inner scrollport so PageDown scrolls it at once;
        // a keyboard open enters the first enabled control.
        const first = viaKeyboard ? firstControl() : null;
        (first || scroll).focus?.({ preventScroll: true });
    }

    function close({ restoreFocus = true } = {}) {
        menuIntent += 1;
        if (!open) return;
        open = false;
        closeTaskControlMenu();
        foldAway();
        frozen = null;
        order = [];
        expanded.clear();
        for (const view of views.values()) view.el.dataset.reading = '0';  // it reopens at rest
        // A list dismissed while a row still looks drops that look: the reader left before it answered.
        if ([...lookups.values()].some((found) => found.state === 'loading')) { navigationIntent += 1; live.textContent = ''; }
        lookups.clear();
        // Reconcile against the closed-list policy before restoring focus. The final retained
        // Main row may just have ended; disabling its trigger on the next frame would strand focus.
        render();
        if (restoreFocus && trigger.isConnected && !trigger.hidden) {
            if (!trigger.disabled) trigger.focus?.({ preventScroll: true });
            else (page.querySelector('#chat-input') || page.querySelector('.chat-input'))?.focus?.({ preventScroll: true });
        }
    }

    function prefetchName(row) {
        if (row.nameSource !== 'neutral' || row.kind !== 'task' || detailReads.has(row.id)) return;
        detailReads.add(row.id);
        fetchTaskDetail(row.id)
            .then((detail) => { if (!destroyed) detailNames.set(row.id, clean(detail?.suggested_name || detail?.title)); })
            .catch(() => {})
            .finally(() => schedule());
    }

    function scrollToNode(node) {
        if (reading.claim) reading.claim(); else reading.cancel();
        // A row lands below the bar and its frosted edge (readBand), in Main below its error note too (the measured
        // reserve); a Project's in-flow status bar already clears the feed.
        const clear = readBand(messagesDiv, bar, null).top - messagesDiv.getBoundingClientRect().top;
        const reserve = asPanel ? clear : Math.max(clear, parseFloat(page.style?.getPropertyValue?.('--chat-header-reserve')) || 0);
        messagesDiv.scrollTop += node.getBoundingClientRect().top - messagesDiv.getBoundingClientRect().top - reserve;
        reading.stick = false;
        reading.scroll();
    }

    // Where a work's card stands: a Project keeps its one merged card at the current episode (task_episodes.js);
    // Main keeps its portal at the original request, so its jump stays the work's own id.
    const placeId = (row) => (asPanel && row.kind === 'task' && row.episode ? row.episode : row.id);

    // Going to a card closes the list: the reader came to read it. Back to reading undoes the trip.
    function navigate(row) {
        const target = row?.target;
        if (!drawnCard({ root: target })) return;
        navigationIntent += 1;
        arrive(target, departure());
    }

    const captureReturnAnchor = () => captureVisibleTimelineAnchor(null, { inPlace: false });
    const departure = () => (history ? history.departure(captureReturnAnchor())
        : { anchor: captureReturnAnchor(), present: reading?.stick === true && reading.nearBottom?.() === true });

    function arrive(target, place) {
        close({ restoreFocus: false });
        history?.surface?.(target);
        scrollToNode(target);
        showBack(place.anchor, place);
        // The card's one control of its own, "Details", takes the keyboard; a portal (which hides it) takes it itself.
        // The episode the reader actually reached can differ from the row's work and current episode IDs.
        const owner = records.get(target.dataset?.taskId);
        const disclosure = owner?.root === target ? owner.disclosureEl : null;
        const focus = disclosure?.getClientRects?.().length ? disclosure : target;
        if (focus === target && !target.hasAttribute?.('tabindex')) target.setAttribute('tabindex', '-1');
        focus.focus?.({ preventScroll: true });
    }

    // An unloaded row: the chat reads the page around its task and lands there (DESIGN "Room work status"); the
    // list stays open while it looks, and a history with no message of it here, or a read that cannot tell, says so.
    async function reveal(row) {
        const intent = ++navigationIntent;
        const place = departure();
        lookups.set(row.id, { state: 'loading', intent });
        expanded.add(row.key);
        live.textContent = tr('room_work.lookup.loading', 'Loading its message…');
        schedule();
        const placed = placeId(row);
        const current = () => intent === navigationIntent;
        let found = await history.task(placed, current);
        // A new episode may not have written a row yet. Only a confirmed absence warrants trying the work's first row.
        if (found?.state === 'absent' && placed !== row.id && current()) found = await history.task(row.id, current);
        if (!found) {
            if (intent === navigationIntent) live.textContent = '';
            if (lookups.get(row.id)?.intent === intent) { lookups.delete(row.id); expanded.delete(row.key); schedule(); }
            return;
        }
        lookups.delete(row.id);
        if (found.target) { arrive(found.target, place); return; }
        if (found.left) showBack(place.anchor, place);  // its page was drawn yet shows nothing of it: Back undoes that
        // The owner's own message is a message: a row that carries one is never told it has none.
        const state = found.state === 'absent' && row.cmid ? 'unknown' : found.state;
        lookups.set(row.id, { state, facts: lookupFacts(row) });
        live.textContent = whereText({ ...row, lookup: state });
        schedule();
    }

    // Goes to the exact waited question and focuses the question itself, never its answer field.
    async function viewQuestion(row) {
        const intent = ++navigationIntent;
        const place = departure();
        close({ restoreFocus: false });
        // The task that asked (a Continue or a helper), never the work's first root.
        const shown = await revealQuestion?.(row.question.taskId || row.id, row.question.quizId, { focus: 'question' });
        // Its Back returns to the passage (a card that left the feed stands again), or to the present the reader followed;
        // it never reads a let-go page again (DESIGN "Room work status"): only a work's own Back has a page to revisit.
        if (shown && !destroyed && intent === navigationIntent && !page.hidden && page.isConnected) {
            showBack(place.anchor, place.present ? { present: true } : { anchor: place.anchor });
        }
    }

    function showBack(anchor, place = null) {
        backAnchor = anchor || null;
        backPlace = backAnchor ? place : null;
        clearTimeout(backTimer);
        backLabel.textContent = 'Back to reading';
        back.hidden = !backAnchor;
    }

    function hideBack() {
        // Hand focus to the passage, without moving it. A later dismissal must not steal focus
        // from a reader who already moved elsewhere while the missing-passage notice was shown.
        if (doc.activeElement === back && !destroyed && !page.hidden && page.isConnected) {
            if (!messagesDiv.hasAttribute('tabindex')) messagesDiv.setAttribute('tabindex', '-1');
            messagesDiv.focus?.({ preventScroll: true });
        }
        back.hidden = true;
    }

    async function goBack() {
        if (!backAnchor) return;
        const anchor = backAnchor, place = backPlace;
        const intent = ++navigationIntent;
        clearTimeout(backTimer);
        // The reader was following the present: Back is the return to it.
        if (place?.present && showLatest) { backAnchor = backPlace = null; hideBack(); await showLatest(); return; }
        const claim = reading.claim?.();
        if (!claim) reading.cancel();
        const current = () => intent === navigationIntent && (!claim || claim());
        const retry = () => { live.textContent = 'The earlier reading place could not be read. Try again.'; };
        // The work left went on in a Project after its page was let go: its portal here (its Project's, so a landing
        // opens and reads nothing under it) stands for the saved cards when the work facts tie it to them (a work's first
        // root or current episode, as the room's snapshot lists it or the portal kept it once listed, so also after that
        // episode ended) or the Continue links this chat saw (task_episodes.js); one such card only, never by that page's
        // cursor, a neighbour or a name.
        const portal = () => {
            const ids = new Set(readingEpisodes(anchor));
            const found = new Set([...(works()?.episodes?.values?.() || [])]
                .filter((work) => ids.has(String(work.work_id)) || ids.has(String(work.episode?.task_id || '')))
                .map((work) => String(work.episode?.task_id || '')));
            for (const [id, record] of records) {
                if (record.root?.dataset?.portal === '1' && drawnCard(record) && (ids.has(id) || ids.has(record.portalWork))) found.add(id);
            }
            const card = found.size === 1 ? records.get([...found][0])?.root : null;
            return card?.dataset?.portal === '1' && drawnCard({ root: card }) ? card : null;
        };
        const exact = async () => {
            if (place?.exact?.() === false) return false; // a surviving key can now show different words
            const ready = place?.anchor ? await history?.prepareReturn(place, current) : undefined;
            if (!current() || ready === null) return null;
            if (ready === 'retry') return ready;
            return ready !== false && restoreVisibleTimelineAnchor(anchor, { exact: true });
        };
        // A mounted passage remains usable even when the pager replaced its chain; a proven moved-work portal
        // remains a near landing whether or not that old chain is held. Other fallbacks follow a needed replay.
        let restored = await exact();
        if (!current() || restored === null) return;
        if (restored === 'retry') return retry();
        let returned = restored ? 'exact' : '';
        const moved = !returned && portal();
        if (moved && restoreVisibleTimelineAnchor({ node: moved, offset: anchor.cardChain?.at(-1)?.offset ?? anchor.offset },
            { cardOnly: true })) returned = 'near';
        if (!returned && (place?.held?.() !== false && place?.exact?.() !== false)
            && restoreVisibleTimelineAnchor(anchor, { cardOnly: true, neighbours: false })) returned = 'near';
        if (!returned && place?.cursor && history) {
            const drawn = await history.revisit(place.cursor, current);
            if (!current() || drawn === null) return;
            if (drawn === false) return retry();
            if (drawn === true) {
                restored = await exact();
                if (!current() || restored === null) return;
                if (restored === 'retry') return retry();
                if (restored) returned = 'exact';
            }
        }
        if (!returned && restoreVisibleTimelineAnchor(anchor, { cardOnly: true, work: portal })) returned = 'near';
        reading.stick = false;
        reading.scroll();
        backAnchor = backPlace = null;
        if (!returned) {
            backLabel.textContent = 'Earlier place is no longer loaded';
            live.textContent = 'The earlier reading place is no longer loaded.';
            backTimer = setTimeout(hideBack, 4000);
            return;
        }
        live.textContent = returned === 'exact' ? 'Returned to where you were reading.' : 'Returned to the nearest loaded place.';
        hideBack();
    }

    // ---- wiring
    const scheduleFit = () => { fitNeeded = true; schedule(); };
    // Dictionaries can change a hidden variant; shell changes can also move the chip and Main's title.
    for (const event of ['ouro:language-changed', 'ouro:layout-changed', 'ouro:host-chrome']) {
        listen(globalThis.window, event, scheduleFit);
    }
    // A click with detail 0 is Enter or Space on the focused control: a keyboard open lands in the list.
    listen(trigger, 'click', (event) => { if (open) close(); else openSurface(event?.detail === 0); });
    listen(trigger, 'keydown', (event) => {
        if ((event.key === 'ArrowDown' || event.key === 'ArrowUp') && !open && !trigger.disabled) {
            event.preventDefault();
            openSurface(true);
        }
    });
    listen(back, 'click', goBack);
    // Search this chat ends this look on the status, which the search then takes as the place its Escape returns to,
    // also when it was already open (chat_search.js), and hands it the keyboard.
    if (searchRow) listen(searchRow, 'click', () => { close(); search.open({ returnTo: trigger }); });
    // A command chosen in the Shade is the end of this look (Restart asks its own question, the budget opens Costs).
    listen(extras, 'click', () => close({ restoreFocus: false }));
    listen(doc, 'pointerdown', (event) => {
        // A press lasts until the click its release makes (a touch's mouse events follow its pointerup), so a
        // focus move inside it, its own or a closing menu handing focus back, folds nothing under the pointer.
        pressing = true;
        const target = event.target;
        // The shared task-controls menu is a portal outside the list but part of its interaction.
        if (target?.closest?.('.task-control-menu')) return;
        lastInside = surface.contains(target) || trigger.contains(target) || Boolean(titleRow?.contains(target));
        if (!open || lastInside) return;
        close({ restoreFocus: false });
        // The first outside press only dismisses the list: a press on the dimmed Main must not also close the room.
        if (target?.closest?.('#project-panel-backdrop')) {
            if (outsideClick) doc.removeEventListener('click', outsideClick, true);
            clearTimeout(outsideClickTimer);
            outsideClick = (click) => { click.stopPropagation(); click.preventDefault(); };
            doc.addEventListener('click', outsideClick, { capture: true, once: true });
            outsideClickTimer = setTimeout(() => {
                doc.removeEventListener('click', outsideClick, true);
                outsideClick = null;
                outsideClickTimer = 0;
            }, 600);
        }
    }, true);
    // A press that makes no click (a cancelled touch, a release outside the window) ends at the next key or
    // press, so keyboard reading never waits on it.
    const endPress = () => { pressing = false; };
    listen(doc, 'click', endPress, true);
    listen(doc, 'pointercancel', endPress, true);
    listen(doc, 'keydown', endPress, true);
    listen(doc, 'focusin', (event) => {
        if (!event.target?.closest?.('.task-control-menu')) lastInside = surface.contains(event.target) || trigger.contains(event.target);
    }, true);
    // Some engines (WebKit) do not focus a pressed button, so after a press in the list the document holds
    // focus: the list still owns Escape when the reader's last press or focus was in it.
    listen(doc, 'keydown', (event) => {
        if (event.key !== 'Escape' || !open || event.defaultPrevented) return;
        const active = doc.activeElement;
        const nowhere = !active || active === doc.body;
        if (!surface.contains(active) && active !== trigger && !(nowhere && lastInside)) return;
        event.preventDefault();
        close();
    });
    listen(surface, 'focusout', (event) => {
        if (!open) return;
        const next = event.relatedTarget;
        // Tabbing out of the list (not into its own task-controls menu) dismisses it, like any dropdown.
        if (next && !surface.contains(next) && !trigger.contains(next) && !next.closest?.('.task-control-menu')) {
            close({ restoreFocus: false });
            return;
        }
        // A focused verb can vanish under the keyboard (Resume disables itself while its request runs and
        // Chromium drops focus to the document): keep the reader in the same row, else on the control.
        const lost = event.target;
        const rowEl = lost?.closest?.('.rw-row');
        if (next || !rowEl) return;
        clearTimeout(focusTimer);
        focusTimer = setTimeout(() => {
            focusTimer = 0;
            if (!open || destroyed) return;
            const active = doc.activeElement;
            if ((active && active !== doc.body) || (lost.isConnected && !lost.disabled)) return;
            const view = [...views.values()].find((candidate) => candidate.el === rowEl);
            const stop = [view?.more, view?.main].find((node) => node?.isConnected && !node.disabled && node.tabIndex >= 0);
            (stop || trigger).focus?.({ preventScroll: true });
        }, 0);
    });
    listen(surface, 'keydown', (event) => {
        if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
        const stops = [...surface.querySelectorAll('.rw-main[tabindex="0"]')];
        if (!stops.length) return;
        event.preventDefault();
        const index = stops.indexOf(event.target?.closest?.('.rw-main'));
        const step = event.key === 'ArrowDown' ? 1 : -1;
        const next = stops[index < 0 ? (step > 0 ? 0 : stops.length - 1) : Math.max(0, Math.min(stops.length - 1, index + step))];
        next?.focus?.({ preventScroll: true });
        next?.scrollIntoView?.({ block: 'nearest' });
    });
    // The Project panel's own close dismisses a list that lives outside the room's page.
    listen(doc, 'click', (event) => {
        if (open && event.target?.closest?.('#project-panel-close')) close({ restoreFocus: false });
    }, true);

    // A room hidden without being destroyed (a Project kept for its pending files) takes its control along.
    const Observer = globalThis.MutationObserver;
    const watcher = typeof Observer === 'function' ? new Observer(() => {
        const away = Boolean(page.hidden) || !page.isConnected;
        if (away) { navigationIntent += 1; close({ restoreFocus: false }); showBack(null); }
        trigger.hidden = away;
        placeChip();
        // Once the room it replaces has hidden its own status in the shared row (its observer may run after this one).
        if (!away) queueMicrotask(() => { if (!destroyed) { refreshTriggerWords(); fitWord(); paintTriggerTitle(); } });
    }) : null;
    watcher?.observe(page, { attributes: true, attributeFilter: ['hidden'] });
    // A Project chip's word changes in place: the room shown fits again if it differs from the fitted one (fitInputs); a
    // room away leaves the shared bar alone and fits on its return (above).
    const chipWord = barChip()?.querySelector?.('.cx-chip-word');
    const wordWatch = chipWord && typeof Observer === 'function' ? new Observer(() => !page.hidden && schedule()) : null;
    wordWatch?.observe(chipWord, { childList: true, characterData: true, subtree: true });
    const Resize = globalThis.ResizeObserver;
    const sizer = bar && typeof Resize === 'function' ? new Resize((entries) => {
        if (entries.some(entry => entry.target === bar) || titleRow?.clientWidth !== fittedWidth) {
            // Use the existing paint frame: resizing an observed capsule inside delivery
            // would produce an undelivered-notifications loop warning in WebKit.
            scheduleFit();
        } else if (open) schedule();  // another capsule of the bar moved: the open list follows its edges
    }) : null;
    sizer?.observe(bar);
    if (titleRow) sizer?.observe(titleRow);
    for (const node of bar?.children || []) if (node !== shadeAnchor && node !== titleRow) sizer?.observe(node);

    function schedule() {
        if (destroyed || scheduled) return;
        scheduled = -1;
        const handle = frame(() => { scheduled = 0; render(); });
        if (scheduled) scheduled = handle || -1;  // a synchronous frame (the node fixture) has already rendered
    }

    render();
    return {
        update() { schedule(); remote.update(); },
        // After page_header.js places the returning bar, fit existing facts before resize delivery and paint.
        fit() { if (!destroyed) { fitNeeded = true; paintTrigger(); } },
        holdsReadingEpisode: id => !backPlace?.present && readingEpisodes(backAnchor).includes(id),
        extras,
        close: () => close({ restoreFocus: false }),
        // The room leaves the screen: the list closes, a Model sheet its composer or a card opened closes, and the saved
        // passage no longer applies.
        leave() {
            navigationIntent += 1;
            // Main stays mounted behind a Project. Cancel the shared reading claim too, so an
            // outstanding canonical question read cannot scroll or focus that obscured room.
            reading.cancel();
            close({ restoreFocus: false });
            closeModelSheet({ within: page });
            showBack(null);
        },
        isOpen: () => open,
        destroy() {
            if (destroyed) return;
            if (open) closeTaskControlMenu();
            destroyed = true;
            menuIntent += 1;
            navigationIntent += 1;
            if (scheduled > 0) globalThis.cancelAnimationFrame?.(scheduled);
            clearTimeout(backTimer);
            clearTimeout(focusTimer);
            clearTimeout(outsideClickTimer);
            if (outsideClick) doc.removeEventListener('click', outsideClick, true);
            watcher?.disconnect();
            wordWatch?.disconnect();
            sizer?.disconnect();
            for (const dispose of disposers.splice(0)) dispose();
            uncover();
            // The badge returns where the product put it, and the consciousness chip to its bar (a Project's bar outlives
            // its rooms); this module's nodes go.
            if (badgeParent?.isConnected) badgeParent.insertBefore(statusBadge, badgeNext?.parentNode === badgeParent ? badgeNext : null);
            const listedChip = extras.querySelector('.cx-chip');
            if (listedChip) chipHome()?.prepend(listedChip);
            trigger.remove();
            (shadeAnchor || surface).remove();
            back.remove();
            live.remove();
            views.clear();
        },
    };
}
