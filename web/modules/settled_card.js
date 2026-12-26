// The settled task card's one seam: its Files row (result_files.js), its Continue action (task_continue.js) and its
// Details' `Model handover` row (stored details only) follow the same settled task detail; the work's review-gate
// field (review_gate_card.js) follows every detail, live ones too. It also owns the reads that reach that detail (one
// per card: the census's read and a reveal join it), a line's own read of its full output (readLineFull) and how a
// child's own terminal source is presented to the subagent lifecycle (terminalChildFrame).
// A replayed history row settles its card from the terminal facts it froze (historicalTerminalFacts).

import { syncResultFilesItem } from './result_files.js';
import { syncReviewGateItem } from './review_gate_card.js';
import { cardMetaKeys, closingWords, isReplayEvidenceRow, positiveTaskTerminalFact, readCandidateRemainder, renderLiveCardMeta,
    TERMINAL_SUBAGENT_EVENTS, TERMINAL_TASK_STATUSES } from './chat_activity.js';
import { anchorCard, placedAttempt, referencesTaskOnly } from './chat_row_placement.js';
import { resetToolFoldRow, retireToolFoldRow } from './chat_render_batch.js';
import { awaitsNamedWait, noteToolAttempt, noteToolCount, noteToolGap, noteToolHostMetrics, noteZeroBased, toolEvidenceIncomplete, toolEvidenceView } from './tool_evidence.js';
import { childCauseFacts, childFailureText, childLineCause, isTerminalTaskDetail, taskCancelPending, taskDoneIsTerminal, taskFellShort, taskTerminalPhase } from './log_events.js';
import { selectedRoute } from './harness_presentation.js';
import { endWords, settleWords } from './helper_words.js';
import { isoMicros, plainCauseText } from './utils.js';
import { READ_EPOCH, syncContinueAction } from './task_continue.js';
import { noteOrigin } from './task_origin.js';
import { addsOnlyRetry, attestedOutcome, bindStandardRetry, noteStandardRetry, saysStandardRetry } from './standard_retry.js';
import { measure } from './layout_batch.js';
import { noteRouting } from './model_routing.js';
import { captureLiveCardPhaseState, observeChildStart, restoreLiveCardPhaseState, retireUnstartedAttempt, setLiveCardPhase, updateLiveCardCount } from './task_phase_chip.js';
import { apiFetch, fetchTaskDetailStrict, withinRequestLifetime } from './api_client.js';
import { CHILD_REPORT_PARTS, childEndingSlot } from './chat_history_replay.js';
import { tr } from './i18n.js';

function handoverAttempt(detail) {
    const stamp = detail?.task_attempt ?? detail?._attempt;
    return Number.isSafeInteger(stamp) && stamp > 0 ? stamp : null;
}

/** An applied stored terminal read, not a partial terminal hint or a GET of a previous attempt. */
function hasSettledCardDetail(record) {
    return record.settledDetailAttempt === (record.handoverAttempt ?? 1);
}

const detailsOpen = record => record.episodeDisclosure?.open ?? (record.root.dataset.expanded === '1');

/** Only settled stored detail says what handover history is available. A newer attempt retires it; a late GET or
 *  cost-only frame cannot. A running snapshot of the same attempt is not evidence against a saved result. */
function syncModelHandover(record, detail, stored) {
    if (!record || (detail?.type || detail?.event) === 'task_cost_finalized') return false;
    const before = record.handoverRows;
    const attempt = handoverAttempt(detail);
    // An unnumbered legacy result cannot speak for a known second or later attempt.
    const known = record.handoverAttempt ?? 1;
    const late = (attempt ?? 1) < known;
    if (attempt !== null && attempt > known) record.handoverRows = undefined;
    if (attempt !== null && !late) record.handoverAttempt = attempt;
    if (stored && !late && isTerminalTaskDetail(detail)) {
        record.settledDetailAttempt = attempt ?? 1;
        // An omitted field adds no fact for this attempt; only a supplied array can replace the rows.
        const rows = detail.authoring_handovers;
        if (Array.isArray(rows) && JSON.stringify(rows) !== JSON.stringify(record.handoverRows)) {
            record.handoverRows = rows.length ? rows : undefined;
        }
    }
    return record.handoverRows !== before;
}

/** A durable terminal publication can follow an early answer that already closed the card. It is a read hint,
 *  not the history itself. Join the existing detail hydrator; a prior read may have seen the running record. */
function needsSettledCardDetail(record, detail) {
    if (!record || record.root.dataset.portal === '1' || detail?.task_phase === 'finalizing'
            || detail?.outcome_final === false) return false;
    const summary = detail?.system_type === 'task_summary';
    const archived = summary && detail.historical_terminal;
    const terminal = (detail?.type || detail?.event) === 'task_done'
        || ((summary || detail?.history_id) && detail.outcome_final === true) || archived;
    if (!terminal || !taskDoneIsTerminal(archived || detail)) return false;
    const known = record.handoverAttempt ?? 1;
    return !hasSettledCardDetail(record) && (handoverAttempt(detail) ?? known) >= known
        && detailsOpen(record);
}

/** The card's one GET of its task detail for its current attempt, numbered as it is sent (`record.readEpoch`) so an
 *  answer can be told from a later one. A read for the same attempt that is in flight is joined, whoever asks; `after`
 *  joins only one sent after that number. The GET is bounded by its own lifetime, not by a joiner's: a reader that gives
 *  up leaves it for the next. A read is no snapshot of its sending: the answer names the attempt the store holds now.
 *  So a read for a retired attempt still speaks when its answer names the attempt the card has now — that is the
 *  newer attempt's own evidence, and no second read is owed for it. A read sent before one that already answered, an
 *  answer naming a retired attempt (or none), and a retired read's failure resolve `undefined`: they speak for no
 *  one, so a late answer or error never replaces a newer result, offers what a retired attempt claimed, nor shows
 *  that attempt's Retry. It owes no read of its own: the frame that named the newer attempt asks again when it
 *  still needs the detail. */
function cardDetailGet(record, after = 0, signal = null) {
    const attempt = record.handoverAttempt ?? 1, shared = record.detailGet;
    if (shared?.attempt === attempt && shared.epoch > after) { shared.peers = true; return { get: shared, joined: true }; }
    const get = { attempt, epoch: record.readEpoch = (record.readEpoch ?? 0) + 1 };
    // The initiator's `signal` ends the GET only while no one else has joined it; a joiner's never does.
    const own = signal && new AbortController(), cancel = () => { if (!get.peers) own.abort(); };
    if (signal?.aborted) own.abort(); else signal?.addEventListener('abort', cancel, { once: true });
    const answered = () => (record.answeredEpoch ?? 0) > get.epoch;
    const retired = () => (record.handoverAttempt ?? 1) !== get.attempt;
    const speaksNow = detail => !retired() || (handoverAttempt(detail) ?? 1) === (record.handoverAttempt ?? 1);
    get.done = withinRequestLifetime(transport => fetchTaskDetailStrict(record.groupId, { signal: transport }), { signal: own?.signal })
        .then(detail => {
            if (answered() || !speaksNow(detail)) return undefined;
            record.answeredEpoch = get.epoch;
            if (detail && typeof detail === 'object') detail[READ_EPOCH] = get.epoch;
            return detail;
        }, error => { if (answered() || retired()) return undefined; throw error; })
        .finally(() => { signal?.removeEventListener('abort', cancel); if (record.detailGet === get) delete record.detailGet; });
    record.detailGet = get;
    return { get, joined: false };
}

/** The card's task detail (null: absent; undefined: superseded; rejects: unread). A joined read began before this
 *  request: when its answer is not `satisfied` (a running snapshot, an offer not yet settled) one authoritative read
 *  follows, and no more. `fresh`: the answer must come from a read sent now (a press just changed the store). */
export async function readCardDetail(record, { satisfied = null, fresh = false, after = 0, signal = null, deliver = detail => detail } = {}) {
    const { get, joined } = cardDetailGet(record, Math.max(after, fresh ? record.readEpoch ?? 0 : 0), signal);
    const detail = await get.done;
    if (!joined || !detail || !satisfied || satisfied(detail)) return deliver(detail, get.epoch);
    const later = cardDetailGet(record, get.epoch, signal).get;
    return deliver(await later.done, later.epoch);
}

/** The review hydrator's reader: a card's detail is its one read; a review revision this page has not seen needs a
 *  newer one; a task with no card is read plain. */
export const cardDetailReader = (records, plain) => (id, { signal, revision } = {}) => records.has(id)
    ? readCardDetail(records.get(id), { fresh: Boolean(revision), signal }) : plain(id, { signal });

/** One owner of the join decision: when the census's read of this card can still apply (`current()`),
 *  hydrate through it instead of racing a second concurrent GET for the same attempt — both reads apply
 *  through the same stored-detail seam. Only an answer that left `needed` unsatisfied (a running snapshot,
 *  a miss, a failure — the read's own catch settles it) earns one top-up read; the hydrator owns its
 *  error surface and Retry after that. */
function hydrateJoiningCensusRead(record, hydrate, needed) {
    const read = record.managedDetail;
    if (!read?.current()) { hydrate(record.groupId, null, needed); return; }
    void read.done.then(() => {
        const stillNeeded = () => read.current() && needed();
        if (stillNeeded()) hydrate(record.groupId, null, stillNeeded);
    });
}

export function refreshSettledCardDetail(record, detail, hydrate) {
    const needed = () => needsSettledCardDetail(record, detail);
    if (needed()) hydrateJoiningCensusRead(record, hydrate, needed);
}

// The fact one read can answer for this card: its settled terminal detail, or a cancellation the host proved
// (`cancel_state: pending`). Census-first shows the latter as Cancelling from the read it already made; a joined
// Details read must not spend a second GET on the same fact, and dropping it would leave the card silent on a stop.
const settledOrCancelling = detail => isTerminalTaskDetail(detail) || taskCancelPending(detail);

// The census may already be reading this card's detail when the terminal frame arrives. Wait for its
// application, not just the GET: only the stored terminal fact for this attempt satisfies the disclosure.
// `report('error' | 'idle')` hands the read's outcome to the Details' one status owner (the hydrator): an open card's
// failed read shows its ordinary Retry, and an applied read retires a failure an earlier read left. It joins no GET
// sent before the card's latest busy fact (`markBusy`): that ending would be late (`lateEnding`) and put the close off
// to the next census. It joins one sent since, yet an ending such a GET brings is late too when the GET left before the
// departure: one read sent after it follows. A portal keeps its own proof fence.
export function readMissingCardDetail(record, shown, apply, report = () => {}) {
    const portal = portalCard(record), after = Math.max(record.portalProof?.epoch ?? 0, portal ? 0 : record.busyAfter ?? 0);
    const satisfied = detail => settledOrCancelling(detail) && (portal || !lateEnding(record, detail));
    const prior = record.managedDetail;
    if (prior?.current() && prior.after >= after) return;
    const attempt = record.handoverAttempt ?? 1;
    const current = () => shown() && (record.handoverAttempt ?? 1) === attempt;
    const read = { after, current, done: readCardDetail(record, { after, satisfied, deliver: (detail, epoch) => {
            if (record.managedDetail === read && current() && detail !== undefined && (detail === null || (handoverAttempt(detail) ?? 1) >= attempt)) {
                apply(detail, epoch); report('idle');
            }
        } }).catch(() => {  // Failure is not absence; a later snapshot or terminal hint can read again.
            if (record.managedDetail === read && current() && detailsOpen(record)) report('error');
        })
        .finally(() => { if (record.managedDetail === read) delete record.managedDetail; }) };
    record.managedDetail = read;
}

/** A work card line's Show full: its own read of the task it names (`fullRef`), never the card's detail read. A
 *  candidate's remainder, a scheduled run's saved report or a child's result (`summarize`: the card's frame summarizer)
 *  becomes what the line shows (`fetchedFull` or `fetchedParts`); a child refusal marks `fullReadError` for rendering.
 *  Answers whether the same report is still held: a retired response touches nothing, a newer read's latch included. */
export async function readLineFull(item, summarize) {
    const { report, childCause: basis, fullField, fullRef } = item;
    item.fullReadError = '';
    let data, ok = false;
    try {
        const resp = await apiFetch(`/api/tasks/${encodeURIComponent(fullRef)}`, { cache: 'no-store' });
        data = resp && typeof resp.json === 'function' ? await resp.json() : resp;
        ok = resp?.ok !== false;
    } catch { /* The line keeps the words it already holds. */ }
    if (item.report !== report) return false;
    const full = fullField === 'candidate_remainder' ? readCandidateRemainder(item, data, ok)
        : ok && fullField === 'schedule_report' && typeof data?.result === 'string' ? data.result : '';
    if (full) item.fetchedFull = full;
    else if (fullField !== 'candidate_remainder' && !(ok && savedChildReport(item, basis, data, summarize))) {
        item.fullReadError = report ? true : tr('schedule.report_unavailable', 'The saved report is unavailable.');
    }
    item._fetchingFull = false;
    return true;
}

/** A saved detail can fill each cut separately, for its own attempt and, where stated, the final that this line copies. */
function savedChildReport(item, basis, data, summarize) {
    const { report: held, fullRef } = item;
    const attempt = attemptOf(data, true);
    if (!held || !data || String(data.task_id || fullRef) !== fullRef || attempt !== held.attempt) return false;
    const { report: saved, childCause } = summarize({ ...data, task_attempt: attempt, subagent_event: data.status, task_id: fullRef }, fullRef) || {};
    if (held.copied && held.copied !== saved?.copied) return false;
    const parts = CHILD_REPORT_PARTS.filter(part => saved?.[part] && !saved[`${part}Cut`]);
    item.fetchedParts = { ...item.fetchedParts, ...Object.fromEntries(parts.map(part => [part, saved[part]])) };
    item.fetchedCause = { ...basis, ...childCause };
    item.fetchedCauseBasis = basis;
    return true;
}

// Any opening can join a GET sent while the task was running — the hydrator's own in-flight read, and
// an in-flight census read of the same attempt too: racing that with a second concurrent GET would spend
// a request on the very detail it already applies here. Follow either once only if the reader still needs
// terminal detail for that attempt. A repeat landing in current Details needs no GET. A census read that
// can no longer apply (its card left, its attempt superseded) is not joined — the opening's own GET is
// then the only effective read, not a duplicate.
export function hydrateRevealedCard(record, wasOpen, hydrate, ready) {
    if (wasOpen && record.finished && hasSettledCardDetail(record) && ready(record.groupId)) return;
    const attempt = record.handoverAttempt ?? 1;
    hydrateJoiningCensusRead(record, hydrate, () => (record.handoverAttempt ?? 1) === attempt
        && record.finished && detailsOpen(record) && !hasSettledCardDetail(record));
}

// CSS owns child visibility, including running descendants. Read it with this mutation's other layout reads.
export function hydrateOpenSettledChild(record, hydrate) {
    if (!record?.finished || record.root.dataset.expanded !== '1') return;
    const needed = () => record.root.isConnected && record.root.dataset.expanded === '1'
        && !hasSettledCardDetail(record) && record.root.getClientRects().length > 0;
    measure(needed, visible => { if (visible) hydrate(record.groupId, null, needed); });
}

export function hydrateRevealedChildren(record, records, hydrate) {
    const host = record.episodeDisclosure || record.root;
    for (const child of host.querySelectorAll('.chat-live-card.subagent[data-expanded="1"][data-finished="1"]')) {
        hydrateOpenSettledChild(records.get(child.dataset.taskId), hydrate);
    }
}

// A read can name a failure beside a published report, add words a closed card lacks or, dated, revise its ending by that date. Another attempt's cannot.
const selectedChildAttempt = record => Math.max(record.cardAttempt ?? -1, record.childAttempt ?? -1,
    attemptOf(record.answerRow) ?? -1);
export function reconcileFailedChildDetail(record, id, detail, settleChildFrom) {
    const attempt = attemptOf(detail, true) ?? -1;
    if (!record?.isSubagent || detail?.task_id !== id || !isTerminalTaskDetail(detail)
            || attempt !== selectedChildAttempt(record)) return false;
    if (record.shortEnding) return settleChildFrom(id, detail);  // a carrier told it in short: this is the whole of it
    const prior = record.childFailure?.attempt === attempt ? record.childFailure : null;
    const next = childLineCause({ ...detail, subagent_event: detail.status }).failure;
    const sameEnding = record.finished && record.phaseEl?.dataset.phase === taskTerminalPhase(detail);
    if (next === undefined && !(sameEnding ? detail.result || detail.trace_summary || detail.error : record.finished)) return false;
    const enrich = sameEnding && (!next || prior && (next.priority < prior.priority
            || next.priority === prior.priority && next.source.kind === prior.source.kind
                && next.source.value === prior.source.value));
    return settleChildFrom(id, detail, enrich || (next === undefined ? !detail.updated_at : !acceptLiveFrame({ ...detail,
        ts: detail.terminal_time?.occurred_at || detail.updated_at || detail.ts }, false, () => record)));
}

function noteChildFailure(record, evt, summary) {
    const selected = selectedChildAttempt(record), failure = summary.childFailure;
    // An unnumbered end names no attempt's failure; words that name no cause (priority 0) it may say of the card's own.
    const attempt = attemptOf(evt) ?? (failure?.priority === 0 ? selected : -1);
    if (!summary.terminal || attempt < selected) return;
    if (failure === undefined || record.childFailure?.attempt !== attempt) record.childFailure = null;
    if (evt.result || evt.trace_summary) record.childReport = attempt;
    if (failure && failure.priority >= (record.childFailure?.priority || 0)) {
        record.childFailure = { attempt, priority: failure.priority, source: failure.source };
    }
}

/** Whether the child's own answer on its card stands for this attempt: one that names no other, nor was placed under it. */
const answeredBy = (record, attempt) => {
    const answer = record.answerRow, placed = placedAttempt(answer);
    return Boolean(answer) && ((placed == null ? attemptOf(answer) : attemptOf(answer, true) ?? placed) ?? attempt) === attempt;
};
const reportedBy = (record, attempt) => record.childReport === attempt || answeredBy(record, attempt);

/** The ending that stands says no more than that no cause was recorded: an older frame or a read of the same attempt lends
 *  the card's line the report or the error it brings. Answers whether the line now says it. */
function lendEarlierWords(record, { report, childFailure: failure, phase, activityPreview, activityLead }, attempt) {
    const selected = selectedChildAttempt(record), held = record.childFailure;
    if (!report || (attempt ?? -1) !== selected || held?.attempt !== selected || held.priority !== 0
            || reportedBy(record, selected) || record.phaseEl?.dataset.phase !== phase) return false;
    if (report.result || report.trace) record.childReport = selected;
    if (failure?.priority) record.childFailure = { attempt: selected, priority: failure.priority, source: failure.source };
    endWords(record, { activityPreview, activityLead, attempt });
    return true;
}

export function childFailureLine(record) {
    const failure = record.childFailure, attempt = selectedChildAttempt(record);
    // Words that name no cause are said last: the attempt's own report, a row or a result, stands before them.
    const reported = reportedBy(record, attempt);
    return record.isSubagent && record.finished && record.phaseEl?.dataset.phase !== 'done'
        && failure?.attempt === attempt && (failure.priority || !reported) ? childFailureText(failure.source) : null;
}

export const SUBAGENT_LIFECYCLE_EVENTS = new Set(['scheduled', 'running', 'interrupted', ...TERMINAL_SUBAGENT_EVENTS]);

// On an unnumbered notice, the host projects these facts with the current attempt's clock, beside the older words.
const projectedNoticeFacts = (row, strip = false) => Object.fromEntries([
    'task_terminal_status', 'outcome_phase', 'outcome_final', 'outcome_axes', 'reason_code', 'cancel_origin',
    'completion_notice', 'finalization_recovery', 'terminal_delivery', 'delegated_runs_unreconciled',
].filter(key => Object.hasOwn(row, key)).map(key => [key, strip ? undefined : row[key]]));

/** Apply the same lifecycle projection for live, replayed and stored child endings. The caller owns room placement. */
export function childLifecycleWriter({ registerChild, routeSubagentProgressToCard, summarizeSubagentCardFrame, isReplayActive,
    subagentTerminalChildren, getSubagentCardRecord, attachTaskDetailReviews, queueTaskLiveUpdate }) {
    return function write(evt, tsValue) {
        const child = registerChild(evt);
        if (!child) return undefined;  // not a subagent frame: callers fall through
        const { childId, parentId, role } = child;
        const event = String(evt.subagent_event || '').toLowerCase();
        // Worker narration also carries subagent_event="progress": activity, not a lifecycle row. Its key keeps a later
        // terminal frame from overwriting the only full narration disclosure.
        if (!SUBAGENT_LIFECYCLE_EVENTS.has(event)) {
            return routeSubagentProgressToCard(childId, evt);
        }
        const rawTs = tsValue || (isReplayActive() ? '' : new Date().toISOString());  // a carrier's ending is not dated
        const attempt = attemptOf(evt, true);
        const projected = evt.system_type === 'subagent_terminal_notice' && attempt !== attemptOf(evt);
        const facts = { task_attempt: attempt, ...(projected && projectedNoticeFacts(evt, true)) };
        let summary = summarizeSubagentCardFrame(evt, childId, facts, rawTs);
        if (!summary) return false;
        const record = getSubagentCardRecord(childId, parentId, role, rawTs);
        anchorCard(record, rawTs);
        const current = !evt.enrichChildOutput && (attempt == null && (!summary.terminal || !summary.report && !record.finished)
            || (attempt ?? -1) >= selectedChildAttempt(record));
        const slot = childEndingSlot(record, attempt, rawTs, current, summary, answeredBy(record, attempt));
        if (!slot) { observeChildStart(record, evt); record.paintMeta?.(); return false; }
        const filled = slot.childCauseTs && write({ ...evt, enrichChildOutput: true }, rawTs);  // an older frame's words fill its line first
        if (slot.lentCause) summary = summarizeSubagentCardFrame(evt, childId, { ...facts, ...slot.lentCause }, rawTs);
        Object.assign(summary, slot, { attempt }, slot.childCauseTs && { report: undefined, fullOutput: '', truncated: false });
        // What a carrier leaves out is no finding: the run's receipt and a cause it does not name are in the result.
        if (evt.told_in_short) Object.assign(summary, { executorChip: undefined, ...(!summary.childFailure?.priority && { childFailure: undefined }) });
        if (slot.timelineOnly) {
            summary.lent = lendEarlierWords(record, summary, attempt);
            return Boolean(summary.report && queueTaskLiveUpdate(summary, childId, rawTs));
        }
        if (summary.terminal) { subagentTerminalChildren.add(childId); record.shortEnding = evt.told_in_short === true; }
        if (evt.system_type === 'subagent_started' && !isReplayActive()) noteChildStartAttempt(record, evt.task_attempt);
        observeChildStart(record, evt);
        noteChildFailure(record, evt, summary);
        const reviewsChanged = attachTaskDetailReviews(childId, evt);
        return Boolean(queueTaskLiveUpdate(summary, childId, summary.childCauseTs || rawTs) || filled || reviewsChanged);
    };
}

// The carrier of a helper that has no row on its page (`task_evidence` with no tool evidence, CLIENT_CONTRACT §5) tells its
// ending in short: the status, the host's own phase and the reason. Its report, its run's receipt and what else its cause
// says stay in its result. Where it leaves the axes there too, the card reads that phase as the axes it stands for; a
// Stopped one is read from its status.
const toldInShort = (evt) => evt.system_type === 'task_evidence' && !evt.tool_evidence;
const SHORT_AXES = { done: { lifecycle: { status: 'completed' } }, error: { objective: { status: 'fail' } },
    warn: { lifecycle: { status: 'completed' }, execution: { status: 'best_effort' } } };

// Present a child's own terminal source through the existing subagent lifecycle path. The frame carries the
// cause facts the source actually stated and only the text it actually carries: a fact or a word the source did
// not give is never invented here, and each truncation flag travels beside the text it truncates.
export function terminalChildFrame(childId, info, evt, phase = taskTerminalPhase(evt)) {
    const status = String(evt.status || '').toLowerCase();
    const attempt = attemptOf(evt, true);
    const event = status === 'interrupted' ? 'interrupted'
        : phase === 'error' || (phase === 'cancelled' && taskFellShort(evt)) ? 'failed' : phase === 'cancelled' ? 'cancelled'
            : status === 'rejected_duplicate' ? 'rejected' : phase === 'warn' ? 'completed_warn' : 'completed';
    return { ...childCauseFacts(evt),
        delegation_role: 'subagent', parent_task_id: info.parentId, subagent_task_id: childId,
        subagent_role: info.role, subagent_event: event, review_projection: evt.review_projection,
        model_execution: evt.model_execution,
        result_truncated: evt.result_truncated, trace_summary_truncated: evt.trace_summary_truncated, error_truncated: evt.error_truncated,
        // The result copies a child's final only of the attempt its own source states.
        copied_final_delivery_id: evt.task_attempt === attempt ? evt.copied_final_delivery_id : undefined,
        // Only the text this frame carries.
        ...Object.fromEntries(['result', 'trace_summary', 'error'].filter((key) => evt[key]).map((key) => [key, evt[key]])),
        ...cardMetaKeys(evt),
        ...(toldInShort(evt) && { told_in_short: true, outcome_axes: evt.outcome_axes || SHORT_AXES[phase] }),
        task_attempt: attempt, enrichChildOutput: evt.enrichChildOutput,
        // The host projects the selection from the frozen snapshot, in history and in a missed frame's detail.
        requested_executor_route: selectedRoute(evt.requested_executor_route) || undefined,
        execution_evidence: evt.execution_evidence || evt.subagent_envelope?.execution_evidence,
        actual_substrate: evt.actual_substrate || evt.subagent_envelope?.actual_substrate };
}

/** Paint handover evidence through the caller's viewport seam. A census row can only advance the attempt; a stored read
 *  also supplies that attempt's terminal history, and takes a child's card back from an attempt that never started. */
export function noteHandoverAttempt(record, detail, write, stored = false) {
    if (stored) retireUnstartedAttempt(record, attemptOf(detail, true), detail[READ_EPOCH]);
    if (syncModelHandover(record, detail, stored)) write(() => renderLiveCardMeta(record));
}

/** The finished root's closing line, shared by its card, room row and portal. */
export function closingLine(record, title = record?.titleEl?.textContent || record?.suggestedName || '') {
    if (!record?.finished) return '';
    if (record.causeHeld) return record.collapsedActivity || '';
    const line = !record.isSubagent && closingWords(record) || '';
    return line && plainCauseText(line, 0) !== plainCauseText(title, 0) ? line : '';  // unless the title says it
}

/** @param {{write?: Function, stored?: boolean}=} options `stored`: the detail is the task's stored record (the hydrator's read)
 *  @returns {boolean} whether the card's timeline items (the Files row), its handover row or what its model rules did changed */
export function syncSettledItems(record, detail, options) {
    // A late offer read joins the card's one detail read, or is not needed once its settled detail is in; it writes
    // through the caller's viewport seam.
    syncContinueAction(record, detail, { ...options, read: !record || hasSettledCardDetail(record) ? null
        : () => readCardDetail(record, { satisfied: isTerminalTaskDetail }) });
    const gate = syncReviewGateItem(record, detail);
    const handover = syncModelHandover(record, detail, options?.stored);
    const routed = noteRouting(record, detail);
    return syncResultFilesItem(record, detail) || gate || handover || routed;
}

/** Absence is meaningful on the task's own ending, not on a status stamp or late review. */
export function ownsClosingSentence(detail) {
    if (!detail || detail.outcome_final === false || ['finalizing', 'unfinished'].includes(detail.task_phase)) return false;
    const type = detail.type || detail.event;
    return detail.system_type === 'task_summary' || (type === 'task_done' ? taskDoneIsTerminal(detail)
        : !type && !detail.system_type && !Object.hasOwn(detail, 'task_terminal_status') && isTerminalTaskDetail(detail));
}

// An ending may have left the older cut or the words closingLine actually showed.
const ownsOutgoingLine = (record) => record.collapsedActivity === record.wakeSummary
    || record.collapsedActivity === closingWords(record);

/** An unmarked Main mirror of the same attempt repeating the exact name and sentence its work's own record tied
 *  (`episode.cut`): it confirms that tie and establishes none (task_episodes.js). */
export function repeatsTiedSentence(episode, row) {
    const cut = episode?.cut;
    return Boolean(cut) && row?.system_type === 'project_completion_summary' && !Object.hasOwn(row, 'named_by_summary')
        && (attemptOf(row) ?? null) === (episode.attempt ?? null) && String(row.wake_summary || '').trim() === cut.summary
        && [cut.name, cut.summary].includes(String(row.suggested_name || row.task_name || '').trim());
}

/** Such a repeat says the held sentence without its longer line (its producer writes none): the line stays, one
 *  decision for the card's closing line and its episode alike. */
export const keepsHeldLine = (episode, row, held) => repeatsTiedSentence(episode, row) && !Object.hasOwn(row, 'wake_line')
    && String(row.wake_summary || '').trim() === String(held || '').trim();

export function syncClosingSentence(record, detail) {
    const attempt = attemptOf(detail);
    if (record?.cardAttempt != null && attempt !== record.cardAttempt) return false;
    const reset = ownsClosingSentence(detail)
        || (Number.isSafeInteger(attempt) && attempt !== record?.summaryAttempt);
    const said = detail && 'wake_summary' in detail;
    const sentence = said ? detail.wake_summary : reset ? '' : record?.wakeSummary;
    const held = said && keepsHeldLine(record?.episode, detail, record?.wakeSummary) ? record.wakeLine || '' : '';
    const line = said ? String(detail.wake_line || '') || held : reset ? '' : record?.wakeLine || '';
    const words = record && (record.wakeSummary !== sentence || (record.wakeLine || '') !== line);
    if (record && Number.isSafeInteger(attempt)) record.summaryAttempt = attempt;
    if (words) {
        if (ownsOutgoingLine(record)) record.collapsedActivity = '';
        Object.assign(record, { wakeSummary: sentence, wakeLine: line });
    }
    return Boolean(words);
}

// The words a settled card reads from its ending: its sentence and line, the host's word on whether that sentence
// named the run, its name, schedule and place.
const ENDING_WORDS = ['wake_summary', 'wake_line', 'named_by_summary', 'suggested_name', 'title', 'schedule_name', 'place_origin', 'initiator', 'continue_requester', 'convertible_to_project', 'main_message_sent', 'schedule_report_only'];

function takeOwnTimeTitle(facts, source) {
    if (source?.own_time_title === true) facts.own_time_title = true;
    else delete facts.own_time_title;
}

/** The terminal facts a replayed history row froze for its card (chat.js `historicalTerminals`, settled through
 *  `noteTaskDetails`): its durable terminal, the current outcome's phase, and its ending's words. */
export function historicalTerminalFacts(row) {
    const frozen = row.historical_terminal;
    const current = row.current_outcome;
    const attempt = attemptOf(frozen);
    const sameAttempt = attemptOf(row) === attempt;
    const facts = { ...frozen, phase: (attempt === attemptOf(current) && current?.outcome_phase) || frozen.phase,
        ...(sameAttempt && Object.fromEntries(ENDING_WORDS.filter(key => row[key] != null).map(key => [key, row[key]]))) };
    if (sameAttempt && row.suggested_name != null) takeOwnTimeTitle(facts, row);
    return facts;
}

export function attemptOf(row, sourceOnly = false) {
    const witness = row?.terminal_time?.attempt;
    // The normal supervisor task_done frame names its physical owner instead of flattening its ordinal.
    const owner = row?.execution_owner;
    const ownerAttempt = row?.task_id && owner?.task_id === row.task_id ? owner.task_attempt : undefined;
    // A child's words saved without an end name the attempt whose ending their page shows on them (CLIENT_CONTRACT §5).
    // A projected clock (or outcome_attempt on legacy words) names today's ending, never the older report.
    return [row?.task_attempt, row?._attempt, !sourceOnly && witness?.task_attempt, !sourceOnly && witness?._attempt,
        ownerAttempt, !sourceOnly && row?.outcome_attempt]
        .find(attempt => Number.isSafeInteger(attempt) && attempt >= 0);
}

// The known minimum's mark changed: the folded row and the count the card's line reads say it at once, alike. A row
// left with nothing to say (a proven zero, toolEvidenceView `visible`) retires through the selection's seam. `view` is
// the fold's projection when its caller has just computed it.
function sayToolCount(record, view = record.toolFold && toolEvidenceView(record.toolFold)) {
    if (!record.toolFold) return;
    noteToolCount(record, view);
    if (view.visible) resetToolFoldRow(record, view); else retireToolFoldRow(record, view);
}

// What the card shows of its count: the folded row, or without one the line's count, which can be its one attempt's
// explicit zero (`attemptMetrics`) that a retry learned now leaves unproven (chat_activity.js renderLiveCardMeta).
const showsToolCount = record => Boolean(record.toolFold) || record.toolCalls != null || record.attemptMetrics?.toolCalls != null;
const sameToolView = (a, b) => ['headline', 'fullBody', 'phase', 'visible', 'displayCount'].every(key => a[key] === b[key]);

const followsRun = (record, attempt) => attempt > (record.zeroBased ? 0 : 1);
/** The lane on an addressed task row may arrive after its count: a host-stamped direct or Presence turn begins at
 *  attempt 0, so an attempt already counted can turn out to be a retry, and a later stamp can name a newer attempt
 *  than any the count was told of. Repaint both projections without selecting an attempt. Returns whether a shown
 *  projection changed; a lane and attempt already known return at once, and one that finds no count on the card or
 *  leaves its row as it was writes nothing. */
export function noteCardLane(record, attempt, order) {
    const ordinal = Number.isSafeInteger(attempt) && attempt >= 0 ? attempt : undefined;
    if (record.isSubagent || record.zeroBased && !(ordinal > (record.toolsAttempt ?? -1))) return false;
    const before = record.toolFold && toolEvidenceView(record.toolFold);
    const learned = noteZeroBased(record, ordinal, order);
    if (!(noteToolAttempt(record, ordinal, { order }) || learned) || !showsToolCount(record)) return false;
    const view = record.toolFold && toolEvidenceView(record.toolFold);
    if (before && sameToolView(before, view)) return false;
    (record.write || (write => write()))(() => { sayToolCount(record, view); record.paintMeta?.(); });
    return true;
}

/** The room may have missed this card's frames (tool_evidence.js noteToolGap): a count it shows becomes a known minimum
 *  on both faces until fresh proof, in the same row. A portal says its census's count; a finished card's count stands. */
export function noteCardGap(record, order) {
    if (record.finished || portalCard(record)) return false;
    const shown = showsToolCount(record), before = shown && toolEvidenceView(record.toolFold);
    noteToolGap(record, shown, order);
    const view = shown && toolEvidenceView(record.toolFold);
    if (!shown || sameToolView(before, view)) return false;
    (record.write || (write => write()))(() => { sayToolCount(record, view); record.paintMeta?.(); });
    return true;
}

/** Whether a card marked by such a gap still waits for that proof, however many calls it has shown (none included) and
 *  even if it has ended since. One that had ended before the gap keeps its count unmarked, but a wait it left open may
 *  have settled unheard, so it asks too. One that became a portal after the mark says its census's count. */
export const owesToolProof = (record, order) => order != null && !portalCard(record)
    && (record.toolsGap === order || record.finished && awaitsNamedWait(record.toolFold, order));

// A numbered ending/metric owns only its presentation. The task's anchor, money, history and review receipts
// survive a new physical attempt of the same task. An unnumbered carrier cannot assert a metric for it.
// `order` is the history read that carried the selection (api_client.js `readOrder`); a read sampled before a
// switch adds its facts but no longer proves coverage (tool_evidence.js noteToolHostMetrics).
export function selectCardAttempt(record, attempt, order) {
    if (attempt == null || (record.cardAttempt != null && attempt <= record.cardAttempt)) return;
    if (record.cardAttempt != null) {
        record.modelExecution = null;  // the previous attempt's receipt
        record.controlEpisode = {};  // invalidate open commands even before a new state body
        if (record.root?.dataset?.portal === '1') {
            record.portalOutcome = null;
            Object.assign(record, { observedOutcome: '', observedCause: null, finalizingHold: false });
        }
    }
    if (record.causeHeld || ownsOutgoingLine(record)) record.collapsedActivity = '';
    // Keep observed invocations, not the previous attempt's scalar estimates, as the running count. A later attempt is a
    // retry even as the first one a card selects (its earlier attempt never shown here). An attempt the count was
    // already told of (its own calls can come before its start) moves no boundary: a read that proved the count since
    // still does, and the calls an earlier attempt numbered rested when it was told (tool_evidence.js noteToolRetry).
    const switched = record.cardAttempt != null, retrying = switched || followsRun(record, attempt);
    const told = noteToolAttempt(record, attempt, { order, switched });
    const prior = record.toolFold?.host;
    if (prior) record.toolFold.host = null;
    const observed = record.toolFold?.calls.size || record.toolFold?.legacy?.calls;
    const journal = observed || toolEvidenceIncomplete(record.toolFold?.coverage) ? toolEvidenceView(record.toolFold) : null;
    if (prior || (switched && record.toolFold)) {
        // Only an estimate left: the row waits for this reconciliation, which may fold the new attempt's calls into it.
        // A journal with nothing to say (only calls proven not started) keeps its fold and retires the row; each such
        // call's own diagnostic stays.
        if (!journal) { record.toolFold = null; retireToolFoldRow(record); }
        else if (journal.visible) resetToolFoldRow(record, journal); else retireToolFoldRow(record, journal);
        updateLiveCardCount(record);
    } else if (retrying || told) sayToolCount(record);  // a first selection of a later attempt: the calls seen so far are a minimum
    bindStandardRetry(record, attempt);  // a repeat said before any attempt was known belongs to the first one selected
    Object.assign(record, { cardAttempt: attempt, attemptMetrics: {}, rounds: null, roundsRecorded: false, durationSec: null,
        toolCalls: record.portalActivity?.tool_calls ?? (observed ? journal.displayCount : null), toolErrors: journal?.errors ?? null,
        toolCallsAtLeast: observed && journal.atLeast ? journal.calls : null, standingCause: '',
        quietEffective: false, spokeElsewhere: false, causeHeld: false, materialCauseHeld: undefined, mainMessageSent: false, wakeSummary: '', wakeLine: '' });
    settleWords(record);
}

/** A live card that missed its start (the page opened while its work ran) is told its attempt by the first live body that
 *  names one (work_status.js). What it already holds is that attempt's own — an observed journal, a held cause, its
 *  outgoing line — so it adopts the number and starts an attempt-local metric slot without clearing what it observed.
 *  A repeat said before any attempt was known binds to this one, as to the first one selected. */
export function adoptCardAttempt(record, attempt, order) {
    if (!record || record.cardAttempt != null || !Number.isSafeInteger(attempt) || attempt < 0) return false;
    bindStandardRetry(record, attempt);
    // A later attempt is a retry learned by the body that named it (`order`: its read's dispatch, so a cached census
    // adopted by a later card leaves a full read sent after that census proving): a whole read sampled before it no
    // longer proves the count, unless the count was already told of this attempt, and a call an earlier attempt
    // numbered rests (noteToolRetry).
    if (noteToolAttempt(record, attempt, { order }) || followsRun(record, attempt)) sayToolCount(record);
    record.cardAttempt = attempt;
    record.attemptMetrics = {};
    settleWords(record);
    return true;
}

/** P5 Stop authority (chat.js `cancelableTaskIds`): task ids whose progress carried supervisor's host-attested
 *  `cancelable` marker (queue tasks the cancel endpoint reaches), from live frames or replay, maybe before the card,
 *  each with the newest attempt that granted it. An unnumbered marker speaks for the card's own attempt. Neither an
 *  older attempt's marker nor one of an attempt whose Stop census or detail already retired (`revokeStop`) grants it. */
export function grantStop(grants, record, id, attempt) {
    const at = attempt ?? record?.cardAttempt ?? 0;
    if (attempt < record?.cardAttempt || at <= (record?.stopRevokedAt ?? -1)) return false;
    grants.set(id, Math.max(at, grants.get(id) ?? 0));
    return true;
}

/** A read for a task the census no longer lists retires its Stop when it is missing or holds the outcome for
 *  publication (Finalizing…); a pending cancel keeps its own presentation. */
export const retiresStop = detail => detail === null || detail?.task_phase === 'finalizing' && !taskCancelPending(detail);

/** A live fact about the card's task (a census listing, a held queue, its own live frame) is newer than every detail
 *  read sent before it (`busyAfter`, as `admittedAfter` is for an admission), and takes back an earlier departure
 *  (`leftAfter`, `revokeStop`). Returns the record for its caller. */
export function markBusy(record) {
    if (record) Object.assign(record, { busyAfter: record.readEpoch ?? 0, leftAfter: null });
    return record;
}

const portalCard = record => record.root?.dataset?.portal === '1';
const isEnding = detail => taskDoneIsTerminal(detail) || detail?.task_phase === 'finalizing';

/** A stored ending (an outcome, or one held for publication) that a read sent before such a fact returns, or one whose
 *  task its caller vouches is still active, cannot settle an open card: its reviews attach, while its Continue, files,
 *  model waits and close wait for a later read. A first direct launch (physical 0) and the attempt that goes on with
 *  it share one handover attempt, and the store may still hold the first one's ending after the census lists the
 *  other's work: a read sent after that listing cannot tell them apart, so the listing vouches for the census read and
 *  the review hydrator's alike. Nor can a read sent after that listing and before the task's departure (`leftAfter`):
 *  only a read sent after the departure settles the card (a child settles through its own readers). An ending of an
 *  attempt older than the one the card knows is late whenever it was read. A pending cancellation is no ending, and a
 *  live frame (no read number) is never late. */
export const lateEnding = (record, detail, vouched) => !record?.finished && !taskCancelPending(detail)
    && (vouched || detail?.[READ_EPOCH] <= (attemptOf(detail) < record?.cardAttempt ? Infinity
        : (record?.isSubagent ? null : record?.leftAfter) ?? record?.busyAfter)) && isEnding(detail);

/** A Stop answered 404 stopped nothing, and the card has newer work than that press: a live fact since the 404 took its
 *  grant (`markBusy` cleared `leftAfter`), one that left again before the read that follows returned (its ending is
 *  late, `lateEnding`), or a Stop granted since (`granted`) to an attempt that read does not end. What that read holds
 *  then says nothing about this work, unless it is a pending cancellation. */
export const outlivesStop = (record, granted, detail) => !portalCard(record) && !taskCancelPending(detail)
    && (record.leftAfter === null || lateEnding(record, detail) || granted > (isEnding(detail) ? attemptOf(detail) ?? -1 : -1));

/** Taken at a Stop press: says later whether a live fact has named a newer attempt since (the card's own, its grant's or
 *  its census listing's), or its controls became another attempt's. A 404 then speaks of the attempt the press named, so
 *  it is no departure of the work that goes on. Only a rise counts: a listing already there may be the queue's 1 over a
 *  first launch's 0 (`first_launch_continued`), which its own ending still closes. A portal keeps its own proof fence. */
export function newerSince(record, grants, activity) {
    const { controlEpisode } = record;
    const newest = () => portalCard(record) ? 0
        : Math.max(record.cardAttempt ?? 0, grants.get(record.groupId) ?? 0, attemptOf(activity(record)) ?? 0);
    const asked = newest();
    return () => record.controlEpisode !== controlEpisode || newest() > asked;
}

/** Take back the Cancelling… a press put on an open card: `prior` is the phase to restore. Another mark since (the next
 *  attempt's own press, or a cancellation its record proved) is not this press's to take (`stopMark`). */
export function releaseStop(record, btn, mark, prior = captureLiveCardPhaseState(record)) {
    if (record.finished || record.stopMark !== mark) return false;
    if (btn) btn.disabled = false;
    const view = restoreLiveCardPhaseState(record, prior);
    return setLiveCardPhase(record, view.phase, view.text, view.className, view.secondary);
}

/** Census absence or a read that `retiresStop` retires the grant. A read that ends nothing keeps it, and so does a
 *  grant newer than the attempt that read ended: it is its successor's own. The card keeps the newest of the attempt
 *  it was granted for and the one the read names; without a numbered read, the attempt it shows, else its grant's,
 *  else the state body's queue number (`controlQueueAttempt`), which otherwise counts only above 1, where it is the
 *  physical attempt: a first direct launch (physical 0) shares queue 1 with the attempt that goes on with it
 *  (`first_launch_continued`), whose Stop must stay. A card that opened mid-run may know its attempt only from the
 *  grant or the census, and one restored from history only from that read: a delayed echo of that attempt, numbered or
 *  not, on either live channel, cannot grant Stop again, while a newer attempt or a census listing the task can. A
 *  read that names no attempt cannot tell an older attempt's stored document from the newer one's, so it keeps a
 *  grant newer than the card's last revocation (after a Stop answered 404: the one granted during the read). Without a
 *  read it is the departure itself (a census miss, a Stop answered 404): a card seen live keeps the first one's place
 *  among its reads (`leftAfter`), so a later miss never outdates the read that departure sent. */
export function revokeStop(grants, record, id, detail) {
    if (detail !== undefined && !retiresStop(detail)) return record;
    if (detail === undefined && record?.busyAfter != null) record.leftAfter ??= record.readEpoch ?? 0;
    const granted = grants.get(id), ended = attemptOf(detail), queue = record?.controlQueueAttempt ?? 0;
    if (granted > ended || ended === undefined && detail && granted > record?.stopRevokedAt) return record;
    if (record) record.stopRevokedAt = Math.max(record.stopRevokedAt ?? 0, granted ?? 0,
        ended ?? Math.max(record.cardAttempt ?? granted ?? queue, queue > 1 ? queue : 0));
    grants.delete(id);
    return record;
}

// Either the worker's chat note or the log start can arrive first. A numbered start rules out earlier
// snapshots even when the card has never seen a number. The child's own lifecycle decides when it ends.
function noteChildStartAttempt(card, attempt) {
    if (card.finished || !Number.isSafeInteger(attempt) || attempt < 0) return;
    if (card.cardAttempt == null) {
        if (attempt < card.standardRetry?.attempt) return;
        adoptCardAttempt(card, attempt);
    } else if (attempt > card.cardAttempt) selectCardAttempt(card, attempt);
    else return;
    card.paintMeta?.();
}

export function applyCardEnding(record, stamp, order) {
    if (stamp.directChat) noteCardLane(record, stamp.attempt, order);
    selectCardAttempt(record, stamp.attempt, order);
    record.replayedEnding = stamp;
}

const knownCount = value => Number.isInteger(value) && value >= 0 ? value : null;
// A read's scope alone qualifies only a count it can settle: a card's fold, its retry or a gap still to prove.
export const scopeQualifies = (record, facts) => Boolean(facts?.evidence?.coverage
    && (record?.toolFold || record?.toolsRetried || record?.toolsGap));
// `readOrder`: the history read carrying `row`, if any; a live frame has none.
export function cardMetricFacts(row, readOrder) {
    const { tool_evidence: evidence } = row;
    const duration = row.duration_sec != null ? Number(row.duration_sec) : NaN;
    const rounds = knownCount(row.rounds);
    const [calls, errors, routing, completion] = ['tool_calls', 'tool_errors', 'routing_tool_calls', 'completion_tool_calls']
        .map(key => knownCount(row[key]));
    const journal = Boolean(evidence?.observations?.length || evidence?.legacy?.calls || toolEvidenceIncomplete(evidence?.coverage));
    const hasMetrics = journal || rounds !== null || calls !== null || errors > 0 || Number.isFinite(duration);
    if (hasMetrics || row._is_direct_chat === true || evidence?.coverage) {
        // `waits`: which of the counted errors were waits, by invocation (task_tool_metrics); [] means none, absent means unspecified.
        const waits = Array.isArray(row.wait_ended_invocation_ids) ? row.wait_ended_invocation_ids : undefined;
        return { evidence, journal, hasMetrics, duration, rounds, calls, errors, routing, completion, counts: row.tool_call_counts, waits,
            ...(Number.isFinite(readOrder) ? { readOrder } : {}) };
    }
    return null;
}

// The result's completed_tool_metrics travel on the same-attempt history carrier, which can predate the final bubble
// (gateway/history.py 454–466, 599–611). Progress rows do not copy tool metric fields; the four numeric counts are the
// completed bundle (post_task_synthesis.py). Outcome on its own is only a lifecycle stamp, and a legacy unnumbered
// total can be a task-wide maximum. Neither can make a running estimate (including zero) the attempt's final total.
const terminalCarrier = (row, facts, attempt) => Number.isFinite(facts.readOrder) && Boolean(facts.evidence)
    && (row.is_progress || row.system_type === 'task_evidence') && Number.isSafeInteger(attempt)
    && [facts.calls, facts.errors, facts.routing, facts.completion].every(Number.isInteger)
    && TERMINAL_TASK_STATUSES.has(row.task_terminal_status) && row.outcome_final !== false
    && !['finalizing', 'unfinished'].includes(row.task_phase);

/** Fold an addressed scalar only into its attempt. Invocation evidence is the task's whole journal. */
export function foldCardMetrics(record, row, facts, selectedAttempt, recorded = false) {
    const attempt = attemptOf(row);
    // The gateway marks every row of a task whose stored result is still open `unfinished`, so the phase
    // alone is not a frozen ending. Only a summary row is one: the recorded ending of an attempt that is
    // not the current execution. It never selects the card's attempt; of another attempt it owns no
    // counters at all, while a summary of the card's own attempt still states that attempt's count. Its
    // invocation evidence still folds below — the journal is the task's, not one attempt's. The open
    // attempt's own live carriers (progress, evidence, narration) keep folding exactly as before.
    const frozenEnding = row.task_phase === 'unfinished' && row.system_type === 'task_summary';
    if (row._is_direct_chat === true) noteCardLane(record, attempt, facts.readOrder);
    if (facts.hasMetrics) selectCardAttempt(record, selectedAttempt ?? (frozenEnding ? null : attempt), facts.readOrder);
    if (row.system_type === 'task_evidence') noteOrigin(record, row);
    const ownAttempt = attempt === record.cardAttempt;
    // Every numbered row tells the count its attempt (tool_evidence.js noteToolAttempt): an older attempt's row after a
    // later one, or a later attempt's before its selection, shows the journal spans attempts, and the count says so at once.
    if (facts.hasMetrics && noteToolAttempt(record, attempt, { order: facts.readOrder }) && showsToolCount(record)) {
        sayToolCount(record);
        record.paintMeta?.();
    }
    const owned = !frozenEnding && ownAttempt;
    // A `task_summary` row and the host's selected ending (`recorded`) state what an attempt recorded — a
    // measured zero included; any other carrier that states a count is the worker's own end-of-attempt
    // figure. Either may arrive first: the recorded count replaces the fold, and an estimate never raises
    // a count its attempt has already recorded. A frozen ending of the card's own attempt still states
    // that attempt's count; of another attempt it states nothing here.
    const stated = ownAttempt && (recorded || row.system_type === 'task_summary' || terminalCarrier(row, facts, attempt));
    // A retry's first whole read can prove an explicit zero even when no row preceded it. Keep its scope whether
    // it arrives before, with or after the zero. A scope alone is not a count and does not mint a Notes row.
    const coverageOnly = scopeQualifies(record, facts);
    if (!coverageOnly && (!facts.hasMetrics || !owned && !stated && !facts.journal)) return null;
    const { rounds, duration, calls, errors } = facts;
    if (rounds !== null) {
        if (stated) { record.rounds = rounds; record.roundsRecorded = true; }
        else if (owned && !record.roundsRecorded) record.rounds = Math.max(record.rounds ?? 0, rounds);
    }
    if (owned) {
        if (Number.isFinite(duration)) record.durationSec = duration;
        const counts = record.attemptMetrics || record;
        if (calls !== null) counts.toolCalls = Math.max(counts.toolCalls ?? 0, calls);
        if (errors !== null) counts.toolErrors = errors;
    }
    const showRow = facts.journal || owned && (calls > 0 || errors > 0);
    // An explicit zero of the card's own attempt folds whenever its count is qualified (a read's scope, a gap to pay),
    // so a gap it pays shows that zero in Details as soon as it is proven, in either arrival order (tool_evidence.js).
    const summary = showRow || coverageOnly || owned && calls === 0 && (record.toolFold?.coverage || record.toolsGap)
        ? noteToolHostMetrics(record, owned ? { ...facts, stated, owned: Number.isSafeInteger(attempt) }
            : { evidence: facts.evidence, readOrder: facts.readOrder }) : null;
    if (summary) {
        // A zero the fold proves is the count Details and Supervision say; the row has nothing left to say. An unproven
        // one (displayCount null) leaves the count unsaid.
        if (summary.calls > 0 || record.toolCalls != null || record.toolFold.calls.size
            || summary.displayCount === 0 && record.attemptMetrics?.toolCalls === 0) {
            noteToolCount(record, summary);
        }
        record.toolErrors = summary.errors;
        if (!summary.visible) retireToolFoldRow(record, summary);
        else if (!showRow) resetToolFoldRow(record, summary);
    }
    // Journal evidence goes on to its diagnostics even when the aggregate draws no row (an interrupted call never started).
    return { owned, summary: showRow ? summary : null };
}

/** A known attempt comes first. Two lifecycles within it are two endings, and the later statement is the task's
 * last word, whatever the earlier one knew. Of one lifecycle a revised outcome, a published ending, recorded detail and
 * a bare stamp carry progressively less authority. Time orders equivalent sources. */
function olderEnding(next, known) {
    if (!known) return false;
    if (next.attempt !== known.attempt) return next.attempt == null || next.attempt < known.attempt;
    const earlier = Number.isFinite(known.time) && !(next.time >= known.time);
    if (next.lifecycle && known.lifecycle && next.lifecycle !== known.lifecycle) return earlier;
    return next.rank === known.rank ? earlier : next.rank < known.rank;
}

// The repeat on Standard is its attempt's fact, not its ending's: an ending, or a frame, that the ordering refused still adds it
// to the card of that very physical attempt (never one that shows another or none yet), and moves nothing of the ending, its
// time, its words or its receipt (standard_retry.js).
export function addAttemptRetry(card, attempt) {
    if (attempt != null && attempt === card?.cardAttempt && noteStandardRetry(card, attempt)) card.paintMeta?.();
}
const addEndingRetry = (card, source) => saysStandardRetry(source?.model_execution) && addAttemptRetry(card, attemptOf(source));

// The lifecycle a terminal statement claims; an older task_done spelling reads as its settled status.
function lifecycleOf(detail) {
    const status = String(detail?.task_terminal_status || detail?.status || detail?.outcome_axes?.lifecycle?.status || '')
        .toLowerCase();
    return { done: 'completed', cancel_requested: 'cancelled' }[status] || status;
}

function hasOutcomeDetails(detail) {
    return detail && (detail.reason_code || detail.review_projection || detail.review_status?.status || detail.cancel_origin || detail.artifact_status
        || detail.artifact_bundle?.status || detail.task_completion || detail.finalization_recovery || detail.terminal_delivery
        || Object.entries(detail.outcome_axes || {}).some(([key, axis]) =>
            key !== 'lifecycle' && axis && typeof axis === 'object' && Object.keys(axis).length));
}

function endingStamp(detail, current, frozen, matchesPhase = true) {
    const facts = hasOutcomeDetails(detail);
    const published = frozen || (detail.outcome_final === true && detail.outcome_phase) || (facts && detail.type === 'task_done');
    const rank = current && (hasOutcomeDetails(current) || current.outcome_phase) ? 5
        : published ? (facts && matchesPhase ? 4 : 3) : facts ? 2 : detail.outcome_phase ? 1 : 0;
    return { rank, attempt: attemptOf(detail), lifecycle: lifecycleOf(detail),
        ...(detail._is_direct_chat === true ? { directChat: true } : {}),
        time: isoMicros(current?.revision || (detail.type === 'task_done' && detail.revision) || detail.ts || detail.timestamp) };
}

// A known outcome need not be a replayed ending. The same evidence rank keeps a bare lifecycle
// from replacing richer facts of that lifecycle while the episode can still be open.
export function observePortalOutcome(record, source, outcome, current = null) {
    if (!outcome) return record.portalOutcome?.outcome || record.observedOutcome || '';
    const { lifecycle, rank } = endingStamp(source, current);
    const prior = record.portalOutcome;
    if (!prior || lifecycle !== prior.lifecycle || rank >= prior.rank) {
        record.portalOutcome = { lifecycle, rank, outcome };
    }
    return record.observedOutcome = record.portalOutcome.outcome;
}

/** Whether a history row draws its task's completion on the card: a settled summary, or the progress or evidence
 *  carrier on which the host stamped the outcome of a summary outside the page. An answer bubble and a receipt settle
 *  the phase and draw no completion row (DESIGN "Conversation activity block": the completion note is not content). */
function drawsCompletion(row) {
    if (['finalizing', 'unfinished'].includes(row.task_phase) || row.outcome_final === false) return false;
    if (row.system_type === 'task_summary') return !isReplayEvidenceRow(row);
    return Boolean((row.is_progress || row.system_type === 'task_evidence') && row.task_terminal_status && hasOutcomeDetails(row));
}

/** Select a live start/ending before any presentation fields or counters are applied. */
export function acceptLiveFrame(row, replayActive, getCard, noteWords) {
    if (!replayActive && !row._historical && (row.type || row.event) === 'task_started' && attemptOf(row) != null) {
        const card = getCard(), attempt = attemptOf(row), ended = card.replayedEnding?.attempt;
        if (card.isSubagent) {
            if (attempt < card.cardAttempt) return false;
            noteChildStartAttempt(card, attempt);
            return true;
        }
        if (attempt < card.cardAttempt || attempt === ended) return false;
        const advances = ended == null ? card.cardAttempt == null || attempt > card.cardAttempt : attempt > ended;
        if (card.finished && !advances) return false;  // a live numbered start may reopen an unnumbered ending
        if (card.cardAttempt == null && attempt > 1) card.controlEpisode = {};
        if (row._is_direct_chat === true || row.direct_chat === true) noteCardLane(card, attempt);
        selectCardAttempt(card, attempt);
        if (card.finished) {
            Object.assign(card, { finished: false, finalizingHold: false, observedOutcome: '', observedCause: null, historicalTerminal: null });
            card.root.dataset.finished = '0';
        }
        return true;
    }
    const late = row?.current_outcome;
    if (replayActive || row.outcome_final === false || ['finalizing', 'unfinished'].includes(row.task_phase)
            || !(row.system_type === 'task_summary' || row.outcome_final === true || taskDoneIsTerminal(late || row))) return true;
    const card = getCard();
    const stamp = endingStamp(late ? { ...row, ...late } : row, late, false);
    // The caller already checked a late result's revision against the displayed outcome. A legacy review can
    // revise that outcome, but it cannot make its unnumbered time, words or counters into attempt evidence.
    if (late) stamp.attempt = attemptOf(late) ?? card.cardAttempt;
    // The legacy unnumbered carrier can still conclude the first attempt (as its task detail can).
    if (stamp.attempt == null && card.cardAttempt === 1) stamp.attempt = 1;
    if (card.cardAttempt != null && (stamp.attempt == null || stamp.attempt < card.cardAttempt)) return false;
    const known = card.replayedEnding;
    if (olderEnding(stamp, known)) {
        addEndingRetry(card, late ? attestedOutcome(row) : row);
        // A sparse own terminal notice at the same occurrence can clear its sentence, not replace the richer ending.
        if (!late && !row._historical && !row.wake_summary && ownsClosingSentence(row) && stamp.lifecycle
                && stamp.attempt === known.attempt && stamp.lifecycle === known.lifecycle && stamp.time === known.time) {
            noteWords?.(card, { task_attempt: stamp.attempt, wake_summary: '' });
        }
        return false;
    }
    applyCardEnding(card, stamp);
    return true;
}

/** The card keeps the selected attempt, source and time across page reads. The page owns the row contents: an ending
 *  settles only a card other rows made, with its facts (`rich`) and, where one is recorded, its completion row (`drawn`). */
export function replayedTerminalRecords(messages, cards, historicalTerminals) {
    const endings = new Map();
    const retried = new Set();  // this page's task and attempt pairs that an ending of its own says the repeat of, winner or not
    const rows = messages.filter(row => row.task_id && row.role !== 'user' && !referencesTaskOnly(row)
        && (!row.system_type || row.is_progress || positiveTaskTerminalFact(row) || row.system_type === 'task_evidence'));
    // A receipt may follow the summary whose phase it records, even on this page.
    const completions = new Set();  // task and attempt pairs whose completion row this page holds
    for (const row of rows) {
        const id = row.task_id;
        if (drawsCompletion(row)) completions.add(`${id}\u0000${attemptOf(row)}`);
        if (!row.historical_terminal) continue;
        const frozen = historicalTerminalFacts(row);
        const known = historicalTerminals.get(id);
        const revision = attemptOf(frozen) === attemptOf(row.current_outcome) && row.current_outcome?.revision;
        if (revision) frozen.revision = revision;
        if (known && known.ts === frozen.ts && known.task_attempt === frozen.task_attempt) {
            if (frozen.suggested_name == null && known.suggested_name != null) takeOwnTimeTitle(frozen, known);
            for (const key of ENDING_WORDS) frozen[key] ??= known[key];
            if (known.revision && (!revision || isoMicros(revision) < isoMicros(known.revision))) {
                frozen.phase = known.phase;
                frozen.revision = known.revision;
            }
        }
        const older = olderEnding({ attempt: attemptOf(frozen), time: isoMicros(frozen.ts) },
            known && { attempt: attemptOf(known), time: isoMicros(known.ts) });
        if (!older) historicalTerminals.set(id, frozen);
    }
    for (const row of rows) {
        const id = row.task_id;
        const own = row.historical_terminal;
        const notice = row.system_type === 'subagent_terminal_notice';
        const projected = attemptOf(notice ? { ...row, outcome_attempt: undefined } : row);
        const rowAttempt = (notice ? attemptOf(row, true) : projected) ?? attemptOf(row.task_outcome);
        const current = attemptOf(row.current_outcome) < rowAttempt ? null : row.current_outcome;
        const outcome = current || row.task_outcome;
        const outcomeAttempt = attemptOf(outcome);
        // A numbered publication and an unnumbered current result are different too; only two legacy unknowns share.
        const fromOtherAttempt = current ? rowAttempt !== outcomeAttempt : notice && rowAttempt !== projected;
        if (['finalizing', 'unfinished'].includes(row.task_phase) ||
            (row.outcome_final === false && !(fromOtherAttempt && row.current_outcome))) continue;
        const stated = outcome?.task_terminal_status || outcome?.status || outcome?.outcome_axes?.lifecycle?.status
            || (typeof outcome === 'string' && outcome) || row.task_terminal_status
            || ((row.system_type === 'task_summary' || row.outcome_final === true) && (row.status || row.outcome_axes?.lifecycle?.status));
        // A retained phase can travel on the summary itself after its task result was pruned.
        // A copy on narration alone still awaits the census and the task detail lookup.
        const hasEnding = stated || row.summary_kind === 'terminal_root_projection'
            || (own && row.summary_kind === 'terminal_result_projection') || row.outcome_final === true;
        // Another attempt's result is backed only by a receipt of its own attempt: when that attempt is unknown it
        // never falls back to this row's publication, whose status, words and clock belong to the row.
        const attempt = fromOtherAttempt ? (current ? outcomeAttempt : projected) : outcomeAttempt ?? rowAttempt ?? attemptOf(own);
        const historical = hasEnding && [historicalTerminals.get(id), own].find(fact => fact && attemptOf(fact) === attempt);
        const status = stated || historical?.status;
        if (!status) continue;
        // A newer result piggybacked on an old row does not gain its time, story, metrics or history placement.
        const source = fromOtherAttempt ? { ...historical, task_id: id, task_attempt: attempt, terminal_time: null,
            ...(!current && projectedNoticeFacts(row)) }
            : { ...row, ...historical };
        const detail = { ...source, ...(typeof outcome === 'object' && outcome), status, task_terminal_status: status };
        // A late outcome that adds only the repeat leaves the ending's own model and receipt as they were; a full carrier is its own.
        if (source.model_execution && outcome?.model_execution && addsOnlyRetry(outcome.model_execution)) {
            detail.model_execution = saysStandardRetry(outcome.model_execution)
                ? { ...source.model_execution, standard_retry: true } : source.model_execution;
        }
        const named = [outcome, historical, !fromOtherAttempt && row].find((item) => item?.suggested_name != null);
        takeOwnTimeTitle(detail, detail.suggested_name != null ? named : null);
        if (current?.outcome_phase && !current.terminal_delivery) delete detail.terminal_delivery;
        if (detail.outcome_final === false || !taskDoneIsTerminal(detail)) continue;
        // A receipt can retain a delivery warning that its lifecycle alone cannot reproduce.
        // When the recorded details explain the same phase, keep them for the expanded card.
        const measured = taskTerminalPhase(detail);
        const published = current?.outcome_phase || (!hasOutcomeDetails(current) &&
            (historical?.phase || (detail.outcome_final === true && detail.outcome_phase)));
        const recorded = hasOutcomeDetails(detail);
        const phase = published || (recorded ? measured : detail.outcome_phase || measured);
        const stamp = endingStamp(detail, current, historical, phase === measured);
        if (stamp.attempt != null && saysStandardRetry(detail.model_execution)) retried.add(`${id}\u0000${stamp.attempt}`);
        const card = cards.get(id);
        const known = endings.get(id)?.stamp || card?.replayedEnding;
        // Told in short, the very ending a helper's card shows adds nothing, and must not stand over what the card knows of it.
        const shown = toldInShort(row) && card?.isSubagent && card.finished && card.phaseEl?.dataset.phase === phase
            && (stamp.attempt ?? -1) === selectedChildAttempt(card);
        if (shown || (card?.cardAttempt != null && (stamp.attempt == null || stamp.attempt < card.cardAttempt)) || olderEnding(stamp, known)) {
            addEndingRetry(card, detail);  // the repeat is the attempt's, not the ending's
            if (!endings.has(id)) endings.set(id, null);  // the already displayed ending wins this page
        } else {
            const newAttempt = stamp.attempt != null && stamp.attempt !== card?.replayedEnding?.attempt;
            // A detail that explains its phase is applied (`rich`). Its completion row is drawn where this page records
            // the completion, where a revision states it, or where the card already shows one that must not keep an
            // older ending's words (`drawn`).
            const drawn = completions.has(`${id}\u0000${stamp.attempt}`)
                || Boolean(current?.outcome_phase)
                || Boolean(card?.items?.some(item => item.dedupeKey?.startsWith('task_done|')));
            endings.set(id, { detail, phase, stamp, rich: phase === measured && (recorded || drawn || newAttempt), drawn });
        }
    }
    for (const [id, ending] of endings) {
        // The repeat is its attempt's, not its ending's: another ending of that very attempt on this page, in either order, lends
        // the one that won the mark alone, never its receipt, and no other attempt's.
        if (ending?.stamp.attempt != null && retried.has(`${id}\u0000${ending.stamp.attempt}`) && !saysStandardRetry(ending.detail.model_execution)) {
            ending.detail.model_execution = { ...ending.detail.model_execution, standard_retry: true };
        }
        const frozen = historicalTerminals.get(id);
        if (!ending || !frozen) continue;
        if (ending.stamp.attempt !== attemptOf(frozen)) {
            // Old compact receipts could omit the ordinal. An identical usable solve call can corroborate the quiet
            // flag of the selected publication; it cannot lend that publication an attempt, time, words or counters.
            const solve = ending.detail.model_execution, retained = frozen.model_execution;
            if (attemptOf(frozen) == null && ending.detail.system_type === 'task_summary'
                    && frozen.provenance === 'canonical_task_result_after_finalization'
                    && frozen.phase === ending.phase && lifecycleOf(frozen) === ending.stamp.lifecycle
                    && solve?.source === 'usable_solve_response' && retained?.source === solve.source
                    && solve.llm_call_id && solve.llm_call_id === retained.llm_call_id
                    && typeof frozen.quiet_effective === 'boolean') ending.detail.quiet_effective ??= frozen.quiet_effective;
            continue;
        }
        // The host's stamp is lent only with the very name it stamps; the record's title and line keep their own keys.
        if (ending.detail.suggested_name == null && frozen.suggested_name != null) {
            takeOwnTimeTitle(ending.detail, frozen);
        }
        for (const key of [...ENDING_WORDS, 'quiet_effective', 'spoke_elsewhere']) {
            if (frozen[key] != null && ending.detail[key] == null) ending.detail[key] = frozen[key];
        }
    }
    return endings;
}
