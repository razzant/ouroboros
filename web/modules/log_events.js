import { accountedUpperBound, accountedUpperBoundWithChildren, isoMicros, machineWords, plainCauseText, projectMarkdownLines, savedTerminalRowNote } from './utils.js';
import { formatUsd } from './storage_format.js';
import { compactTokens } from './cost_period.js';
import { cancelCauseClauses, ownerStopEnding, stopRecordView } from './cancel_presentation.js';
import { DETAIL_ONLY_WARNINGS, TASK_CAUSE_PHRASES, UNSTARTED_REASONS, taskReasonPhrase, describedCause, reasonCodesNote, residualToolErrorsPhrase,
    handledRefusalHeadline, heldCallPhrase, heldCallsLine, deliveredAnswerCause, resourceRefusalCause, refusedByStop, refusedStepPhrase, configuredActorCauseKey, firstAttemptClauseKey, refusedSendWords, toolStartFailurePhrase } from './task_reason_words.js';
export { taskReasonPhrase, reasonCodesNote } from './task_reason_words.js';
import { checkpointHasProgressRow, checkpointHasWords, checkpointLabelFacts, serviceCheckpointFacts, serviceStopCardRow, taskCheckpointIdentity, taskCheckpointLabel, waitEpisode } from './task_checkpoints.js';
export { taskCheckpointLabel, serviceOutputLinksHtml } from './task_checkpoints.js';
import { compactModel, displayApiModelTarget, recordedCoordinator, routeEngine, routeIdentity } from './harness_presentation.js';
import { OBSERVED_OUTCOME_STATUSES, TERMINAL_TASK_DETAIL_STATUSES, admissionRefusalText, executorChip, normalizeTaskTerminalRecord, requestedExecutor } from './executor_card_facts.js';
import { acceptanceIncidentClauses } from './acceptance_incident_presentation.js';
import { fmt, tr, tx } from './i18n.js';
import { historyRetentionView } from './history_retention.js';
import { attestedOutcome } from './standard_retry.js';
import { checkFailureView, redCheckPhrase, toolStepDiagnostic } from './verification_presentation.js';
import { hostRowDisplayText, noticeBody, noticeLine, taskMessagePresentation, toolErrorDisplayText } from './host_notice_text.js';
export { agentNoteSignature } from './host_notice_text.js';
import { effortEvidenceText } from './effort_evidence.js';
import { delegatedActivityView } from './delegated_activity.js';
import { workerShaLogView, workerShaRelation } from './worker_sha_presentation.js';
import {
    classifyReviewLifecycle,
    classifyReviewLifecyclePointer,
    formatReviewProjection,
} from './review_presentation.js';

const REVIEW_LIFECYCLE_ERROR_STATUSES = new Set([
    'failed', 'interrupted', 'timeout', 'error',
]);

export { formatReviewProjection } from './review_presentation.js';

// The Logs kinds and their filter labels. A kind is a filter, never a hue: only a failure has a chip (logs.js).
export const LOG_CATEGORIES = { tools: 'Tools', llm: 'LLM', errors: 'Errors', tasks: 'Tasks', system: 'System', consciousness: 'Consciousness' };

// A row failed by its typed phase, or by its own fact (`failed`): a task cut off reads Stopped, one whose files were lost
// Done with warnings, and both are failures still. The Errors filter and the row's chip follow this fact on live and replay rows, never the chip's colour.
const FAILED_LOG_PHASES = new Set(['error', 'timeout', 'lifecycle_error']);
export const logRowFailed = view => view?.failed ?? FAILED_LOG_PHASES.has(String(view?.phase || ''));

export function categorizeLogEvent(evt, view = summarizeLogEvent(evt)) {
    const t = evt.type || evt.event || '';
    // A wake-up's rows carry the turn's origin label (`initiator`).
    const wake = evt.initiator === 'consciousness';
    if (evt.is_progress) {
        return wake ? 'consciousness' : 'tasks';
    }
    // Severity comes from the typed projection, never from the event name; the
    // name substrings below only pick the domain family of a non-error row.
    if (logRowFailed(view)) return 'errors';
    if (wake) return 'consciousness';
    if (t.includes('llm') || t.includes('model') || t === 'provider_content_refusal') return 'llm';
    if (t.includes('tool') || evt.tool) return 'tools';
    if (t === 'history_retention' || t.includes('task') || t.includes('evolution') || t.includes('review')) return 'tasks';
    if (t.includes('consciousness') || t.includes('bg_')) return 'consciousness';
    return 'system';
}

export function normalizeLogTs(isoStr, now = new Date()) {
    if (!isoStr) return '';
    try {
        const d = new Date(isoStr);
        if (Number.isNaN(d.getTime())) return '';
        const time = d.toLocaleTimeString([], { hour12: false });
        if (d.toDateString() === now.toDateString()) return time;
        const date = d.toLocaleDateString([], { year: 'numeric', month: 'short', day: 'numeric' });
        return `${date}, ${time}`;
    } catch {
        return '';
    }
}

function shortText(text, maxLen = 180) {
    const s = String(text || '').replace(/\s+/g, ' ').trim();
    if (!s) return '';
    return s.length > maxLen ? s.slice(0, maxLen - 3) + '...' : s;
}

// For markdown narration, the line-anchored markers (headings with ` — ` before
// the text under them, bullets, table rows) are projected BEFORE the newlines
// collapse into the one-line preview: afterwards no line-anchored rule could tell
// a heading or a list item from prose. Typed text (shell commands, errors, traces)
// is never markdown: a `# comment` stays one. Marker-only text keeps its source,
// and `full` stays the source text either way.
function describeText(text, maxLen = 180, { markdown = false } = {}) {
    const full = String(text || '').trim();
    if (!full) return { preview: '', full: '' };
    const lined = markdown ? projectMarkdownLines(full) : full;
    const previewSource = (lined.trim() ? lined : full).replace(/\s+/g, ' ');
    return {
        preview: previewSource.length > maxLen ? previewSource.slice(0, maxLen - 3) + '...' : previewSource,
        full,
    };
}

// The timeline keeps the stored row and the slot it speaks in, apart from the displayed words.
export function noticeCardWords({ row, slot, tail, refusalExecutor, checkpoint, terminalReason }) {
    if (terminalReason) {
        const body = terminalBody(terminalReason, renderTaskReason(terminalReason));
        return { activityPreview: renderTaskReason(terminalReason.line), body, fullBody: body };
    }
    if (checkpoint) {
        const stop = checkpoint.service_stop && serviceCheckpointFacts(checkpoint);
        if (stop) return { headline: stop.headline, fullHeadline: stop.headline, body: stop.body, fullBody: stop.full };
        const headline = taskCheckpointLabel(checkpoint);
        return { headline, fullHeadline: headline };
    }
    const line = noticeLine(row);
    if (!line) return {};
    if (slot === 'placed') {
        const [first, ...rest] = line.split('\n');
        return { headline: first.trim(), fullHeadline: first.trim(), body: rest.join('\n').trim() };
    }
    const { preview, full } = describeText(admissionRefusalText(line, refusalExecutor), 240);
    return slot === 'child' ? { body: preview, fullBody: [full, tail].filter(Boolean).join('\n\n') }
        : { headline: preview, fullHeadline: full };
}

function subagentId(evt) {
    return String(evt.subagent_task_id || evt.task_id || '').trim();
}

function isSubagentEvent(evt) {
    return String(evt.delegation_role || '').toLowerCase() === 'subagent' || Boolean(evt.subagent_task_id);
}

// The child card's headline is its identity, not its status: `role · model`
// (or `Subagent · model` when the role is unknown). The status lives in the
// card's chip, so no ` — Done` suffix, and the task id is never part of the
// compact form — chat.js appends it for twins at render time. Logs keep the
// full form (`role · agent model … — status`); there too the task's id is a fact
// of the opened card, never on a line (owner 27.11.2026).
function subagentHeadline(role = '', label = '', model = '', { full = false } = {}) {
    const cleanRole = String(role || '').trim() || 'Subagent';
    const suffix = full && label ? ` — ${label}` : '';
    // Show the resolved model compactly NEXT TO the role (e.g. "planning-scout · gemini-3.5-flash").
    const modelPart = full && compactModel(model) ? ` · agent model ${compactModel(model)}` : '';
    return `${cleanRole}${modelPart}${suffix}`;
}

export function childReportLabel(childStatus) {
    return ['completed', 'completed_warn'].includes(String(childStatus || '').toLowerCase())
        ? tr('subagent.report_to_parent', 'Report to parent') : '';
}

// One final of a child's attempt, by the ids the host stamps on the answer and on the notice that copies it (CLIENT_CONTRACT
// §5). An attempt the row does not state itself proves nothing.
const childFinalKey = (evt, childId, delivery) => delivery && String(evt.task_id || '') === childId
    && Number.isSafeInteger(evt.task_attempt) && evt.task_attempt >= 0 ? `${evt.task_attempt}:${delivery}` : '';

// Keep Show full's cause facts separate from its saved report and trace.
export function childCauseFacts(evt) {
    const fields = ['status', 'task_terminal_status', 'subagent_event', 'task_id', 'subagent_task_id', 'parent_task_id', 'root_task_id',
        'reason_code', 'reason_detail', 'outcome_axes', 'terminal_plan_review_open', 'delegated_runs_unreconciled', 'task_completion',
        'cancel_origin', 'review_status', 'artifact_status', 'terminal_origin', 'terminal_delivery', 'finalization_recovery',
        'completion_notice', '_result_text_present'];
    const facts = Object.fromEntries(fields.filter(key => evt[key] !== undefined).map(key => [key, evt[key]]));
    if (evt.artifact_bundle?.status !== undefined) facts.artifact_bundle = { status: evt.artifact_bundle.status };
    if (Object.hasOwn(evt, 'result')) facts._result_text_present = typeof evt.result === 'string' && Boolean(evt.result);
    if (resourceRefusalCause(evt, 'resource_refusal_no_resend') === 'subscription_window_exhausted') facts.card_quota_refusal = true;
    return facts;
}

// Only a selected catalogue key or the short English host incident can be said again in another language.
// An error, receipt explanation or mixed fallback is already literal; its words never go through tx/tr.
export function childFailureText({ kind, value }) {
    return kind === 'code' ? taskReasonPhrase(value) : kind === 'incident' ? tx(value) : value;
}

const childEvent = evt => String(evt.subagent_event || '').toLowerCase();
// A `failed` frame ends by its own word, which a missing or contrary status never overrides.
const statedEnding = evt => childEvent(evt) === 'failed' && !['completed', 'failed'].includes(evt.status) ? { ...evt, status: 'failed' } : evt;

// A helper's ending by the fold every card reads, '' for a frame that ends nothing.
function childOutcome(evt) {
    const event = childEvent(evt);
    if (!['completed', 'completed_warn', 'failed'].includes(event)) return event === 'cancelled' ? event : '';
    const outcome = taskOutcome(statedEnding(evt));
    return outcome === 'done' && event === 'completed_warn' ? 'warn' : outcome;
}

export function childLineCause(frame) {
    const evt = statedEnding(frame), event = childEvent(evt), debt = evt.delegated_runs_unreconciled;
    const outcome = childOutcome(evt), stop = outcome === 'cancelled', cancelled = evt.cancel_origin && stop;
    // An origin-less cancel still names its cause when the frame records the earlier stop (#1061): the child's own
    // lineage rides along in `evt`, so this clause proves the parent relation instead of the swept root.
    const earlier = evt.outcome_axes?.execution?.earlier_stop;
    const originless = !evt.cancel_origin && typeof earlier === 'string' && Boolean(earlier) && stop;
    const stopped = (evt.task_completion ?? evt.outcome_axes?.execution?.task_completion)?.action === 'stop';
    const failed = FELL_SHORT.includes(outcome), lostFiles = outcome === ARTIFACT_FAILURE_CAUSE;
    const composed = cancelled || originless || stopped || taskStoppedWithSummary(evt) || evt.terminal_plan_review_open === true
        || evt.outcome_axes?.execution?.plan_review || failed || (['completed', 'completed_warn'].includes(event) && (evt.outcome_axes || debt !== undefined))
        || (event === 'cancelled' && Array.isArray(debt));  // an origin-less stop folds its custody debt; a stated list, [] too, answers the stamp — no actor
    const record = cancelled && event === 'cancelled' && taskOutcome(evt) !== 'cancelled'
        ? { ...evt, task_terminal_status: 'cancelled', outcome_axes: { ...evt.outcome_axes, lifecycle: { status: 'cancelled' } } } : evt;
    const codes = [];
    const { detail: cause, primary } = composed ? taskReasonView(record, codes) : { detail: evt.reason_code
        ? taskReasonPhrase(configuredActorCauseKey(resourceRefusalCause(evt, evt.reason_code), evt.outcome_axes?.execution)) : '' };
    const lead = cancelled || originless || stopped || UNSTARTED_REASONS.has(String(evt.reason_code || '')) ? cause : '';
    // Beside its own error text a helper never says that no cause was recorded; with no words at all it says just that.
    const error = shortText(evt.error, 220), unrecorded = Boolean(error) && cause === taskReasonPhrase('cause_unrecorded');
    const fallback = failed ? lead || error || (evt.result || evt.trace_summary ? '' : cause) : '';
    // The cause its own line keeps, null when none is recorded; undefined for an ending that owes its line no cause. Words
    // that name none have priority 0: this frame knows no better, its attempt may (childFailureLine).
    const failure = failed || lostFiles ? primary || (fallback ? {
        text: fallback, priority: lead ? 2 : error ? 1 : 0, source: { kind: 'literal', value: fallback },
    } : null) : undefined;
    return { detail: [unrecorded ? '' : cause, reasonCodesNote(codes)].filter(Boolean).join('\n\n'), lead: failure?.text || lead, failure };
}

// A cost in Logs reads as every call's cost on the Dashboard (storage_format.formatUsd); a zero says nothing and is
// not shown (an absent amount neither), so only a real cost takes a place on the event's line.
export function formatLogMoney(value) {
    return value !== null && value !== undefined && value !== '' && Number(value) ? formatUsd(value) : '';
}

export function formatLogDuration(sec) {
    const num = Number(sec);
    if (!Number.isFinite(num) || num < 0) return '';
    if (num >= 60) return `${Math.floor(num / 60)}m ${Math.round(num % 60)}s`;
    return `${num < 10 ? num.toFixed(1) : Math.round(num)}s`;
}

// A token flow, input → output, in the Costs page's counts (cost_period.js compactTokens): "545k → 391 tokens".
const tokenFlow = (prompt, completion) => `${prompt} \u2192 ${completion} tokens`;

// task_done ledger totals: a sum no row reported (null) is '?', never 0.
function formatLogTokens(evt) {
    const count = (n) => (n === null ? '?' : Number(n || 0));
    const prompt = count(evt.prompt_tokens), completion = count(evt.completion_tokens);
    if (![prompt, completion].some((n) => n !== '?' && n)) return '';
    return tokenFlow(...[prompt, completion].map((n) => (n === '?' ? n : compactTokens(n))));
}

// Usage rows only (#1578): v2 null = not reported, 0 = a reported zero; an unstamped/v1 zero stays ambiguous (LEGACY_RULE).
// A session's input_token_usage total is its whole input, as a direct call's prompt_tokens; its harness's own
// prompt_tokens may count only the uncached rest, so a split without a total shows the input as unknown.
function formatUsageTokens(evt) {
    const count = (n) => (!Number.isSafeInteger(n) || n < 0 ? '?' : n === 0 && evt.record_contract_version !== 2 ? '0?' : compactTokens(n));
    const split = evt.input_token_usage && typeof evt.input_token_usage === 'object' ? evt.input_token_usage : null;
    const prompt = count(split ? split.total_tokens : evt.prompt_tokens), completion = count(evt.completion_tokens);
    if (prompt === '?' && completion === '?') return 'tokens not reported';
    return `${tokenFlow(prompt, completion)}${[prompt, completion].includes('0?') ? ' (legacy 0 may be unreported)' : ''}`;
}

function compactJson(value, maxLen = 220) {
    if (value == null) return '';
    try {
        return shortText(JSON.stringify(value), maxLen);
    } catch {
        return shortText(String(value), maxLen);
    }
}

// Legacy observations lack host identity: retain them separately rather than
// guessing a call from a reused provider id, tool name or target.
const legacyToolObservations = new WeakMap();
let nextLegacyToolObservation = 0;
function toolCallKey(evt, groupId) {
    if (evt.invocation_id) return `tool:${groupId}:${evt.invocation_id}`;
    if (evt.history_id) return `tool:${groupId}:history:${evt.history_id}`;
    if (evt.event_id) return `tool:${groupId}:event:${evt.event_id}`;
    if (!legacyToolObservations.has(evt)) legacyToolObservations.set(evt, ++nextLegacyToolObservation);
    return `tool:${groupId}:observation:${legacyToolObservations.get(evt)}`;
}

const toolObservation = (evt, groupId, status) => ({
    key: toolCallKey(evt, groupId), status, receipt: Boolean(evt.routing_action) || evt.completion_control === true, tool: evt.tool || '',
    fact: (evt.type || evt.event) === 'tool_call_started' ? 'started'
        : ['tool_call_timeout', 'tool_timeout'].includes(evt.type || evt.event) ? 'wait_ended' : 'settled',
    hostError: evt.status === 'host_error', live: evt._live_tool_frame === true,
    ...(evt.invocation_id && evt.invocation_not_started === true ? {notStarted: true} : {}),
    // An invocation without an ordinal does not borrow its carrier's. The host's lane fact can still say where it began.
    ...(Number.isSafeInteger(evt.task_attempt) && evt.task_attempt >= 0
        ? { attempt: evt.task_attempt } : {}),
    ...(evt._is_direct_chat === true ? { direct: true } : {}),
});

function describeStartupChecks(checks) {
    return shortText(Object.entries(checks || {}).filter(([, check]) => check?.status)
        .map(([key, { status }]) => `${key}:${status === 'unchecked' ? 'not checked' : status}`).join(' | '), 240);
}

/** Start checks that could not look at all (a Git that did not answer): not a problem found, and not a clean start. */
const uncheckedCount = (evt) => Object.values(evt.checks || {}).filter((check) => check?.status === 'unchecked').length;

// Typed pending-cancel projection (phase A cancel redesign): a durable cancel
// intent is open and the supervisor teardown has not settled yet. This is NOT a
// terminal severity — the status stays running/scheduled and the record carries
// cancel_state="pending"; the card shows an interim "Cancelling…" and resolves
// on the settled task_done (Cancelled, or Completed when the run finished first).
export function taskCancelPending(record) {
    const status = String(record?.status || '').toLowerCase();
    const settled = ['completed', 'failed', 'cancelled', 'rejected_duplicate'].includes(status);
    return !settled && String(record?.cancel_state || '') === 'pending';
}

// S3 (Q1/Q2): the pending soft stop — same typed pending projection, but the
// durable intent's policy is finalize_then_cancel, so the card honestly shows
// "Finalizing…" (a bounded final turn is running) instead of "Cancelling…".
export function taskSoftStopPending(record) {
    return taskCancelPending(record) && String(record?.stop_policy || '') === 'finalize_then_cancel';
}

// A Wrap up's answer is a SUCCESSFUL soft stop, not a warning: the headline stays "Done"
// while the details carry this marker; so does an older record, which names no button.
export const OWNER_STOP_DETAIL_MARKER = "summary at the owner's request — best available result";

export function taskStoppedWithSummary(evt) {
    return ownerStopEnding(normalizeTaskTerminalRecord(evt))[1] === 'summary';
}

// Twin of outcomes._advisory_procedural_refusal: an old task-acceptance FAIL that was only the
// Advisory host declining a second panel over a verdict that was not FAIL reads best_effort.
function advisoryProceduralRefusal(record) {
    const { objective, review, execution } = record?.outcome_axes || {};
    const decision = review?.acceptance_decision;
    const signals = Array.isArray(review?.aggregate_signals) ? review.aggregate_signals.map((s) => String(s).toUpperCase()) : [];
    const ready = Object.hasOwn(record, 'result') ? typeof record.result === 'string' && Boolean(record.result)
        : record._result_text_present === true;
    return ready
        && ['', 'model_final'].includes(record.terminal_origin ?? '')
        && execution?.status === 'ok' && objective?.status === 'fail' && objective.source === 'task_acceptance_review'
        && objective.reason === 'identical_acceptance_refused' && decision?.reason === objective.reason
        && decision.status === 'finalized_unaccepted' && decision.enforcement === 'advisory'
        && review.status === 'degraded' && !signals.includes('FAIL');
}

// The card's one sentence about a delivery the host could not confirm: an exhausted delivery names
// the saved copy when one exists and says so when it does not. Twin: project_dialogue.terminal_delivery_clause.
export function terminalDeliveryClause(delivery) {
    const state = String(delivery?.state || '');
    if (state === 'unknown' && delivery.registry === 'unreadable') {
        return tr('task.cause.terminal_delivery_unknown', 'Delivery of the final answer could not be confirmed because the delivery registry could not be read. The result is in task details.');
    }
    if (state === 'exhausted' && delivery.scope === 'task') {
        return tr('task.delivery.unidentified', 'Delivery of a terminal message from this task could not be confirmed. The affected answer is unknown.');
    }
    if (!TASK_CAUSE_PHRASES[`terminal_delivery_${state}`]) return '';
    const path = String(delivery?.preserved_path || '');
    const cause = state === 'exhausted' && delivery.reason === 'first_send_unconfirmed'
        ? tr('task.delivery.first_send_unconfirmed', 'The first attempt to send the final answer could not be confirmed')
        : taskReasonPhrase(`terminal_delivery_${state}`);
    return cause + (state !== 'exhausted' ? ''
        : delivery.preserved_path === null ? '; the saved copy for this answer could not be verified.'
        : path ? `; a copy of the answer is saved at ${path}.` : '; no copy of the answer could be saved.');
}

// The cause lookup the shared acceptance presenter receives: no second path reads the table.
const causePhraseLookup = (key) => (TASK_CAUSE_PHRASES[String(key || '')] ? taskReasonPhrase(key) : '');

// The debt is the record's current delegated_runs_unreconciled list, never its reason (#1583): only a nonempty
// list states debt beside the cause; absence proves no reconciliation. Live task_done carries it too
// (_custody_debt_event_fields); an older row's custody stamp is read beneath, from its typed execution reason.
// Twin: _completion_verdict in project_dialogue.py; other codes pass unchanged.
const CUSTODY_DEBT_REASON = 'delegated_custody_unreconciled';

function custodyDebtReason(record) {
    const word = (value) => (typeof value === 'string' ? value : '');  // an array never coerces to a matching code
    const raw = word(record?.reason_code);
    const typed = word(record?.outcome_axes?.execution?.reason_code);  // a stamp read back names no cause
    const debt = record?.delegated_runs_unreconciled;
    return [
        raw === CUSTODY_DEBT_REASON ? (typed === CUSTODY_DEBT_REASON ? '' : typed) : raw,
        Array.isArray(debt) && debt.length ? CUSTODY_DEBT_REASON : '',
    ];
}

// The headline's objective warning: a nonempty current debt list warns, and an older row's custody warning
// stops counting once that list is known empty; other warnings, and one beside an absent list, keep the word;
// a detail-only fact asks nothing of the owner (9 Nov 2026). Twin: outcomes.objective_warned.
function objectiveWarned(record) {
    const objective = record?.outcome_axes?.objective || {};
    const debt = record?.delegated_runs_unreconciled;
    if (Array.isArray(debt) && debt.length) return true;
    return [objective.warning, ...(Array.isArray(objective.warnings) ? objective.warnings : [])].some((code) => code
        && !DETAIL_ONLY_WARNINGS.includes(code) && !(Array.isArray(debt) && code === CUSTODY_DEBT_REASON));
}

// outcome_axes.execution.plan_review picks its sentence by lookup, never by its spelling; absent classes keep fallback.
// After the author's stop a class saying the work went on yields to terminal_plan_review_open. Twin: _plan_review_key.
function planReviewKey(record, fallback, stopped = false) {
    const key = `plan_review_${String(record?.outcome_axes?.execution?.plan_review || '')}`;
    if (!Object.hasOwn(TASK_CAUSE_PHRASES, key)) return fallback;
    return stopped && PLAN_REVIEW_WENT_ON.has(key) ? 'terminal_plan_review_open' : key;
}

// The browser twin of project_dialogue._join_cause_clauses: one line, one
// clause per distinct fact; a clause that is not last drops its own full stop.
function joinCauseClauses(clauses) {
    const kept = [];
    for (const clause of clauses) if (clause && !kept.includes(clause)) kept.push(clause);
    return kept
        .map((clause, index) => (index < kept.length - 1 && clause.endsWith('.')
            ? clause.slice(0, -1) : clause))
        .join(' · ');
}

// Keep the candidate warning's count (null for unknown) between the already resolved clauses.
// Only this typed slot is reworded, not the surrounding prose or an opaque terminal frame.
function renderTaskReason({ clauses, punctuate }) {
    const line = joinCauseClauses(clauses.map(part => {
        if (typeof part === 'string') return part;
        const n = part.remainderCount;
        return n === null ? tx('Uncommitted files in the saved candidate could not be checked')
            : fmt(n === 1 ? '{n} uncommitted file remains in the saved candidate' : '{n} uncommitted files remain in the saved candidate', { n });
    }));
    return punctuate && line && !/[.!?…)\u2026]$/.test(line) ? `${line}.` : line;
}

// The explicit author stop (TZ-2 C4): the typed author_stop, or the structured stop recorded under its TRUE
// cause when the review rounds ran out. The twin of review_records.recorded_author_stop.
const explicitAuthorStop = (d) => d?.reason === 'author_stop' || (d?.reason === 'review_cycles_exhausted'
    && d.author_action === 'stop' && d.author_disposition?.action === 'stop');
// Its AUTHOR's reason (a stop's, or an acceptance the reviewers did not approve; never reviewer prose). Twin: project_dialogue._author_stop_rationale.
// An author's finish without sign-off named by what it went over (review.author_finish_over; only `unsent` beside a
// NOT_DISPATCHED says that wave was never sent); an older record keeps its stored reason, which never names a verdict.
// Twin of project_completion_facts.finish_cause; FINISH_DELIVERY follows it.
const FINISH_DELIVERY = ['answer_sent', 'answer_delivery_unconfirmed'];
function finishCause(cause, over) {
    const kind = cause === 'author_finish' && over && typeof over === 'object' ? over.kind : '';
    if (kind === 'earlier_version') return ['PASS', 'FAIL'].includes(over.verdict) ? 'author_finish_revised'
        : over.verdict === 'NOT_DISPATCHED' && over.unsent === true ? 'author_finish_revised_unsent' : 'author_finish_revised_unjudged';
    return kind === 'same_answer' && over.verdict === 'FAIL' ? 'author_finish_over_fail'
        : kind === 'before_verdict' ? 'author_finish_pending' : cause;
}
const authorStopRationale = (d) => (explicitAuthorStop(d) || ['author_finish', 'author_finish_pending'].includes(d?.reason) ? String(d.author_disposition?.rationale || '').split(/\s+/).filter(Boolean).join(' ') : '');

// Recorded standing limitations: deferred children and terminal_plan_review_open, worded by its class when present.
// Twin: project_dialogue._terminal_limitations. Open classes exclude the merely awaited case; all but unreadable (an
// unknown state) say the work went on, which after the author's stop no clause says.
const PLAN_REVIEW_WENT_ON = new Set(['plan_review_unanswered', 'plan_review_none_answered', 'plan_review_answered_open', 'plan_review_objections_open']);
const PLAN_REVIEW_OPEN_CLASSES = new Set([...PLAN_REVIEW_WENT_ON, 'plan_review_unreadable']);

function terminalLimitations(record, reason, held = false, stopped = false) {
    const deferred = Number(record?.outcome_axes?.objective?.deferred_count || 0) > 0;
    const planKey = reason === 'plan_review_advisory' && !stopped ? reason : 'terminal_plan_review_open';
    // The class rides the live event and the replayed row where the result-only flag does not;
    // a HELD task states the hold as its primary cause and never a limitation of work that went on.
    const open = !held && (record?.terminal_plan_review_open === true
        || PLAN_REVIEW_OPEN_CLASSES.has(`plan_review_${String(record?.outcome_axes?.execution?.plan_review || '')}`));
    return [deferred ? taskReasonPhrase('child_results_deferred') : '', open ? taskReasonPhrase(planReviewKey(record, planKey, stopped)) : ''];
}

// Independent functional causes precede review provenance, never replacing it.
// Twin of project_dialogue._completion_verdict; neither renderer mutates health.
export function taskReasonCodes(evt) {
    const codes = [];
    taskReasonDetail(evt, codes);
    return codes;
}

export function taskReasonDetail(evt, codes = [], options = {}) {
    return taskReasonView(evt, codes, options).detail;
}

// Endings that share a displayed word with another: `cut` ended before a result by nobody's decision (Stopped, like a
// person's or an author's `cancelled`; its cause tells them apart), lost files leave a delivered answer its warning.
const ARTIFACT_FAILURE_CAUSE = 'artifacts_unavailable';
const severityOf = outcome => ({ cut: 'cancelled', [ARTIFACT_FAILURE_CAUSE]: 'warn' })[outcome] || outcome;

// includeDetails=false keeps the detail-only warnings and an accepted earlier revision out of the line: they ask nothing of a
// person, so a card says them in Details and its line stays the work's own closing words (owner 24.12, A).
// leftoverFiles=false the known count of files a work left; ``primary`` (the failure this attempt names) is the same either way.
function taskReasonView(evt, codes, { includeDetails = true, leftoverFiles = true } = {}) {
    const phrase = (code) => describedCause(code, codes);
    const record = normalizeTaskTerminalRecord(evt);
    const canonicalReview = record.outcome_axes?.review, decision = canonicalReview != null
        ? canonicalReview.acceptance_decision : record.review_status?.acceptance_decision;  // the legacy carrier is read only when the canonical axis is absent
    const outcome = taskOutcome(evt, record), severity = severityOf(outcome), stop = outcome === 'cancelled';
    const decisionCause = String(decision?.reason || '');
    // The review axis's own verdict: the reviewers rejected the result (#6073). Twin: _completion_verdict's review_axis_failed.
    const reviewAxisFailed = String(record.outcome_axes?.review?.status || record.review_status?.status || '').toLowerCase() === 'fail';
    const { objective, execution } = record.outcome_axes || {};
    const completion = record.task_completion ?? record.outcome_axes?.execution?.task_completion;
    const [storedReason, custody] = custodyDebtReason(record);
    const typedReason = typeof execution?.reason_code === 'string' ? execution.reason_code : '';
    const earlier = stop ? execution?.earlier_stop : null;
    const reason = ((['', 'final_message'].includes(storedReason) && typedReason !== CUSTODY_DEBT_REASON)
        || (typedReason === 'cancelled' && storedReason === earlier)  // a pre-start control's code yields to its typed cause:
        || (['cancelled', 'finalize_requested'].includes(storedReason) && canonicalReview?.trigger === 'before_task_start'))
        ? (typedReason || storedReason) : storedReason;
    const origin = record.cancel_origin;
    const held = severity === 'error' && String(objective?.source || '').startsWith('plan_review_');
    const authorStop = completion?.action === 'stop' && record.outcome_axes?.execution?.status !== 'cancelled' && !Object.keys(origin || {}).length;
    const reviewCause = !taskStoppedWithSummary(evt) && decision?.status
        && (decision.status !== 'accepted' || Object.hasOwn(TASK_CAUSE_PHRASES, decisionCause))
        && (['done', 'warn'].includes(severity) || explicitAuthorStop(decision)
            || ((FELL_SHORT.includes(outcome) || (stop && authorStop)) && decision.status !== 'accepted' && !custody
                // #6073: an `error` ending BY ITS REVIEW is a result checked and not accepted; its
                // rejection speaks even when the record also names a technical cause beside it.
                && ((outcome === 'error' && reviewAxisFailed) || ['', 'final_message'].includes(reason)))
            ) ? decisionCause : '';
    const bypass = { budget_exhausted: 'acceptance_bypassed_budget_exhausted', round_limit: 'acceptance_bypassed_round_limit',
        finalization_grace: 'acceptance_bypassed_deadline', deadline_local: 'acceptance_bypassed_deadline',
        provider_unavailable: 'acceptance_bypassed_provider_unavailable', context_overflow: 'acceptance_bypassed_context_overflow',
        children_unabsorbed: 'acceptance_bypassed_children_unabsorbed', owner_requested_finalization: 'acceptance_bypassed_owner_requested_finalization' };
    let clause = '', firstAttempt = '', priority = 0, source;  // firstAttempt is a separate fact, never the primary cause
    if (reason === 'foreign_install_root' && record.reason_detail) {
        clause = String(record.reason_detail);
        priority = 2;
    } else if ((stop || ownerStopEnding(record)[1] === 'stop') && origin && typeof origin === "object"
        && !Array.isArray(origin) && Object.keys(origin).length) {
        clause = joinCauseClauses(cancelCauseClauses(origin, record));
    } else if (record.reason_code === 'owner_requested_finalization') clause = '';  // its answer carries its own marker; a stop names its origin
    else if (held) {
        const key = String(objective.reason || '');
        clause = phrase(key);
        if (Object.hasOwn(TASK_CAUSE_PHRASES, key)) {
            priority = 2;
            source = { kind: 'code', value: key };
        }
    } else if (!reason || reason === 'final_message' || (stop && reason === 'cancelled')
        || (authorStop && reason === 'plan_review_advisory')) {
        // A stop is the primary cause; the plan clause its exit stamped stands among the limitations below.
        clause = authorStop ? taskReasonPhrase('author_stop')
            : severity === 'done' && record.outcome_axes?.execution?.plan_review === 'awaiting' ? taskReasonPhrase('plan_review_awaiting') : '';
        const firstTerminal = execution?.actor_first_terminal;
        if (firstTerminal?.reason === 'initial_execution_display_only') firstAttempt = phrase(firstAttemptClauseKey(reason, execution));
    } else {
        const veto = objective?.receipt_veto;
        const receipt = veto?.reason === reason && typeof veto.detail === 'string' && veto.detail.trim().replace(/\s+/g, ' ');
        const candidate = record.completion_notice?.provider_incident;
        const incident = FELL_SHORT.includes(outcome) && ['provider_unavailable', 'context_capacity'].includes(reason)
            && typeof candidate === 'string' && candidate.trim();
        const key = configuredActorCauseKey(reason === 'plan_review_advisory' ? planReviewKey(record, reason)
            : deliveredAnswerCause(record, reason) || resourceRefusalCause(record, reason), execution);
        // A late reader can enrich the same attempt; a thinner copy cannot replace a more specific cause.
        if (receipt) {
            clause = receipt;
            priority = 4;
        } else if (incident) {
            // provider_incident_line supplies just the host's short sentence, never the provider's raw diagnostics.
            source = { kind: 'incident', value: candidate };
            clause = childFailureText(source);
            priority = 3;
        } else {
            clause = phrase(key);
            if (Object.hasOwn(TASK_CAUSE_PHRASES, key)) {
                source = { kind: 'code', value: key };
                priority = 2;
            }
        }
        firstAttempt = phrase(firstAttemptClauseKey(reason, execution));
    }
    if (reviewCause && (reason === reviewCause || bypass[reason] === reviewCause)) clause = '';
    const excluded = ['', 'delegated_custody_unreconciled', 'terminal_delivery_unknown', 'terminal_delivery_exhausted',
        ...FINISH_DELIVERY, ...(includeDetails ? [] : DETAIL_ONLY_WARNINGS)];
    const warnings = [...(Array.isArray(objective?.warnings) ? objective.warnings : []), objective?.warning || ''];
    // The failure the record holds, in owner words; a record without the fact keeps its code's sentence.
    const named = { residual_tool_errors_without_review: residualToolErrorsPhrase(execution), verification_red_unreconciled: redCheckPhrase(objective) };
    const warningClauses = warnings.filter(w => !excluded.includes(w)).map(w => (Object.hasOwn(named, w) && named[w]) || taskReasonPhrase(w));
    const artifacts = record.artifact_bundle?.status || record.artifact_status || record.outcome_axes?.artifacts?.status;
    const artifactCause = outcome === ARTIFACT_FAILURE_CAUSE ? taskReasonPhrase(outcome) : '';
    if (artifactCause || ['failed', 'missing'].includes(artifacts)) warningClauses.push(artifactCause || taskReasonPhrase(ARTIFACT_FAILURE_CAUSE));
    if (decision?.open_obligations?.length) warningClauses.push(taskReasonPhrase('open_obligations'));
    if (objective?.status === 'best_effort' && !clause && !objective.deferred_count && !taskStoppedWithSummary(evt)
        && ['', 'previous_revision_accepted'].includes(reviewCause)) warningClauses.push(taskReasonPhrase('partial_result'));
    const rationale = completion?.action === 'stop' ? plainCauseText(completion.rationale, 0) : authorStopRationale(decision);
    const remainder = record.outcome_axes?.execution?.mutation_attribution?.uncommitted_remainder;
    const count = remainder?.count;
    const remainderSlot = remainder?.state === 'unknown' ? { remainderCount: null }
        : leftoverFiles && remainder?.state === 'known' && Number.isInteger(count) && count > 0 ? { remainderCount: count } : '';
    const cleanupClause = String(record.outcome_axes?.execution?.evolution_cleanup?.line || '');  // the host's stored words
    const context = typeof earlier === 'string' && earlier
        ? [fmt('Earlier recorded stop: {cause}', { cause: phrase(earlier) })] : [];
    if (stop && execution?.cancel_policy_reason === 'evolution_disabled_in_light_mode') {
        context.unshift(phrase('evolution_disabled_in_light_mode'));
    }
    const shownReviewCause = !includeDetails && reviewCause === 'previous_revision_accepted' ? '' : reviewCause;
    const finishClause = phrase(finishCause(shownReviewCause, canonicalReview?.author_finish_over));
    // #6073: since #6071 an `error` ending says only that this result was checked and not accepted. When the
    // record also names a technical cause beside that rejection, the rejection is named FIRST and the technical
    // cause after it: the review's own cause when its decision names one, the table's rejection phrase otherwise.
    const rejectedByReview = outcome === 'error' && reviewAxisFailed && record.reason_code !== 'owner_requested_finalization';
    const rejection = rejectedByReview && !['', 'final_message'].includes(reason)
        ? (finishClause || taskReasonPhrase('review_rejected')) : '';
    const clauses = [rejection, clause, firstAttempt, ...context, ...warningClauses, finishClause,
        ...FINISH_DELIVERY.filter((code) => warnings.includes(code)).map((code) => taskReasonPhrase(code)), rationale, remainderSlot, cleanupClause,
        ...acceptanceIncidentClauses(decision, reason, causePhraseLookup),
        ...terminalLimitations(record, reason, held, authorStop), custody ? taskReasonPhrase(custody) : '',
        terminalDeliveryClause(record.terminal_delivery)].filter(Boolean);  // the host twin appends the delivery clause last too
    if (outcome === 'cut' && !clauses.length) clauses.push(taskReasonPhrase('cause_unrecorded'));  // never a bare Stopped
    const projection = { clauses, punctuate: stop || !!(remainderSlot || cleanupClause) };
    const primary = clause && priority ? { text: clause, priority, source: source ?? { kind: 'literal', value: clause } }
        // Lost files lead a helper's line only where no more specific cause does.
        : artifactCause && !clause && !reviewCause && !shortText(record.error)
            ? { text: artifactCause, priority: 1, source: { kind: 'code', value: ARTIFACT_FAILURE_CAUSE } } : null;
    return { detail: renderTaskReason(projection), primary, remainderReason: remainderSlot ? projection : null };
}

// S3 (HQ1): the ONE shared projection of a typed owner_hurry event for the
// task-detail/card surfaces. Never a chat message: chat.js renders only a
// compact task-card status from this, and the timeline summarizer hides the
// family (visible=false).
export function ownerHurryProjection(evt) {
    const phase = String(evt?.phase || '');
    return {
        taskId: String(evt?.task_id || ''),
        phase,
        applied: phase === 'applied',
        label: phase === 'applied' ? 'Owner hurry applied'
            : phase === 'requested' ? 'Owner hurry requested'
                : `Owner hurry ${phase || 'event'}`,
    };
}

export function taskOutcomeSeverity(evt) {
    return severityOf(taskOutcome(evt));
}

/** No accepted result, and nobody's decision to stop: its cause is owed on every surface, whatever its colour. */
const FELL_SHORT = ['error', 'cut'];
export const taskFellShort = evt => FELL_SHORT.includes(taskOutcome(evt));

// The one classification of an ending; Python twin outcome_ending.outcome_ending, pinned by outcome_phase_parity.json.
function taskOutcome(evt, record = normalizeTaskTerminalRecord(evt)) {
    const lifecycle = String(record.outcome_axes?.lifecycle?.status || record.status || '').toLowerCase();
    // v6.82 (P5): cancellation is Stopped, neither Done nor Failed. Checked first:
    // forced teardown's failure-shaped side facts (e.g. missing workspace artifacts)
    // must not relabel an owner-requested cancellation as a failure.
    // 'cancel_requested' as a STATUS is legacy replay only (phase A moved cancel
    // intent to the durable cancel_state projection); old task_done frames and
    // pre-redesign history rows keep resolving as cancelled.
    const [command, ending] = ownerStopEnding(record);  // Stop now is Stopped whatever it kept
    if (lifecycle === 'cancelled' || lifecycle === 'cancel_requested' || command === 'stop_now') {
        return 'cancelled';
    }
    const execution = String(record.outcome_axes?.execution?.status || '').toLowerCase();
    const objective = advisoryProceduralRefusal(record) ? 'best_effort'
        : String(record.outcome_axes?.objective?.status || '').toLowerCase();
    const review = String(record.outcome_axes?.review?.status || record.review_status?.status || '').toLowerCase();
    const authorFinished = objective === 'pass' && record.outcome_axes?.objective?.source === 'author_acceptance';
    const authorStopped = record.outcome_axes?.objective?.source === 'task_completion'
        && record.outcome_axes?.objective?.reason === 'author_stop';
    // Failed is only a result that was checked and not accepted.
    if ((objective === 'fail' && !authorStopped) || (review === 'fail' && !authorFinished)) return 'error';
    const delivered = Boolean(deliveredAnswerCause(record));  // only the lifecycle and infrastructure legs yield to it
    if (execution === 'failed' || (!delivered && (lifecycle === 'failed' || execution === 'infra_failed'))) {
        return ending ? 'cancelled' : 'cut';  // its own reason is a person's Wrap up or Stop that got no answer
    }
    if (authorStopped) return 'cancelled';
    const artifactStatus = String(record.artifact_bundle?.status || record.artifact_status || '').toLowerCase();
    const artifacts = String(record.outcome_axes?.artifacts?.status || artifactStatus).toLowerCase();
    if (['failed', 'missing'].includes(artifacts) || artifactStatus === 'failed') return ARTIFACT_FAILURE_CAUSE;
    // A Wrap up's answer is a best_effort SUCCESS, not "Done with warnings".
    if (taskStoppedWithSummary(evt)) {
        return 'done';
    }
    if (
        lifecycle === 'rejected_duplicate'
        || ['degraded', 'best_effort'].includes(execution)
        || ['degraded', 'best_effort'].includes(objective)
        || review === 'degraded' || (authorFinished && ['fail', 'awaiting'].includes(review))  // an unapproved author acceptance is always flagged
        || objectiveWarned(record)
    ) {
        return 'warn';
    }
    return 'done';
}

// v6.82 (P5): one shared severity→card-phase mapping for terminal task frames,
// so live task_done, history task_summary rows, and the terminal-status replay
// fallback all resolve a cancelled root to the same honest 'cancelled' phase.
export function taskTerminalPhase(evt) {
    const severity = taskOutcomeSeverity(evt);
    if (severity === 'cancelled') return 'cancelled';
    if (severity === 'error') return 'error';
    if (severity === 'warn') return 'warn';
    return 'done';
}

const OPEN_POST_TASK_SYNTHESIS_STATUSES = new Set(['pending_once', 'running', 'paused']);

export function isTerminalTaskDetail(record) {
    const status = String(record?.status || '').toLowerCase();
    const synthesis = String(record?.root_phase_checkpoint?.post_task_synthesis || '').toLowerCase();
    return TERMINAL_TASK_DETAIL_STATUSES.has(status)
        && !(['completed', 'failed'].includes(status)
            && (record?.task_phase === 'finalizing' || OPEN_POST_TASK_SYNTHESIS_STATUSES.has(synthesis)));
}

// An outcome whose post-task work is still open ends nothing.
const outcomeStillOpen = (outcome) => Boolean(outcome?.root_phase_checkpoint) && !taskDoneIsTerminal(outcome);

// A task_done normally mirrors durable task detail. Keep the detail predicate
// as the terminality authority; the two aliases below exist only on old event
// frames, not in durable detail (`done`, and the pre-cancel-redesign settled
// `cancel_requested` event spelling).
export function taskDoneIsTerminal(evt) {
    const record = normalizeTaskTerminalRecord(evt);
    const status = String(record?.status || '').toLowerCase();
    return isTerminalTaskDetail(record) || status === 'done' || status === 'cancel_requested';
}

/** Whether an ending's label says it told nobody anything: a silent finish (`quiet_effective`, which alone decides who is
 *  notified and what leaves Main), unless that work answered someone in another place. Reads a frame, a view or a card. */
export function toldNobody(facts = {}) {
    const quiet = facts.quietEffective ?? facts.quiet_effective ?? facts.historicalTerminal?.quiet_effective;
    const spoke = facts.spokeElsewhere ?? facts.spoke_elsewhere ?? facts.historicalTerminal?.spoke_elsewhere;
    return quiet === true && spoke !== true;
}

// One factual phase -> presentation vocabulary for task chips and terminal
// headlines. Technical outcome and terminality truth stay in their existing
// reducers; this translator never inspects event payloads or infers completion.
export function taskPresentation(phase = 'working', quietEffective = false) {
    const normalizedPhase = typeof phase === 'string' && phase.trim() ? phase.trim() : 'working';
    const word = normalizedPhase === 'done' ? 'done'
        : normalizedPhase === 'warn' ? 'warn'
            : normalizedPhase === 'cancelled' ? 'cancelled'
                : ['error', 'timeout', 'lifecycle_error'].includes(normalizedPhase) ? 'error'
                    : 'working';
    const english = { done: 'Done', warn: 'Done with warnings', cancelled: 'Stopped', error: 'Failed', working: 'Working' }[word];
    // The English twin of project_dialogue.OUTCOME_PHASE_HEADLINE; an install language reads it by code.
    return { phase: normalizedPhase, headline: quietEffective === true && word === 'done'
        ? tr('task.headline.quiet', 'Done · no message') : tr(`task.headline.${word}`, english) };
}

function taskOutcomeMeta(evt) {
    const axes = evt.outcome_axes || {};
    return [
        axes.lifecycle?.status ? `lifecycle ${axes.lifecycle.status}` : '',
        axes.execution?.status ? `execution ${axes.execution.status}` : '',
        axes.objective?.status ? `objective ${axes.objective.status}` : '',
        axes.review?.status ? `review ${axes.review.status}` : '',
        axes.review?.acceptance_decision?.status ? `acceptance ${axes.review.acceptance_decision.status}` : '',
    ].filter(Boolean);
}

export function summarizeLogEvent(evt) {
    const t = evt.type || evt.event || 'unknown';
    // An event's name (`headline`: what it is, in words, `about` the model or tool it concerns; empty where its words
    // say it), its words (`body`; `full` their whole text where the list shows a cut, `markdown` for authored prose) and
    // its facts (`meta`). A machine reference (an id, a hash, a path, a run's source) is neither: its record has it.
    const view = (phase, headline, { body = '', full = '', meta = [], markdown = false } = {}) => ({
        phase, headline, body, full, meta: meta.filter(Boolean), markdown,
    });
    const about = (name, subject) => [name, subject].filter(Boolean).join(' · ');

    if (evt.is_progress || t === 'send_message') {
        // A delegated run's observation reads from its typed fields (delegated_activity.js), never from its text: what
        // its executor said (or its count of technical events) is the words; who said it (an attempt's id), the run,
        // its range, its journal's sequence numbers and its source stay in its record.
        const delegated = delegatedActivityView(evt, { seq: false });
        if (delegated) {  // its line in owner words; the raw problem, the kinds and the gaps in its whole text, plain text
            return view('progress', '', { body: delegated.logBody || 'Progress update',
                full: delegated.logFull === delegated.logBody ? '' : delegated.logFull });
        }
        // A host note loses only the opening its producer marks it with (host_notice_text.js), as in a chat's timeline.
        const narration = describeText(hostRowDisplayText({ ...evt, text: String(evt.content || evt.text || '').replace(/^💬\s*/, '') }),
            240, { markdown: true });
        const words = { body: narration.preview || 'Progress update', full: narration.full === narration.preview ? '' : narration.full, markdown: true };
        if (isSubagentEvent(evt)) {
            const event = String(evt.subagent_event || 'update').toLowerCase();
            const role = String(evt.subagent_role || '').trim();
            return view(event === 'completed' ? 'done' : event === 'failed' || event === 'rejected' ? 'warn' : 'progress',
                subagentHeadline(role, { cut: 'stopped', cancelled: 'stopped', error: 'failed' }[childOutcome(evt)] || event, evt.model, { full: true }), { ...words, body: narration.preview,
                    meta: [evt.write_surface ? `write surface ${evt.write_surface}` : ''] });  // its role and model: its name
        }
        return view('progress', '', words);
    }

    if (t === 'task_started') {
        return view('start', `Started ${evt.task_type || 'task'}`, {
            body: shortText(evt.task_text, 220),
            meta: [evt.direct_chat ? 'chat' : 'queued'],
        });
    }

    if (t === 'task_received') {
        const task = evt.task || {};
        return view('queued', `Received ${task.type || 'task'}`, {
            body: shortText(task.text, 220),
            meta: [task.text_len ? `${task.text_len} chars` : ''],
        });
    }

    if (t === 'context_building_started') {
        return view('context', 'Building context');
    }

    if (t === 'context_building_finished') {
        return view('ready', 'Context ready', {
            meta: [
                evt.message_count != null ? `${evt.message_count} msgs` : '',
                Number.isFinite(Number(evt.budget_remaining_usd)) ? `$${Number(evt.budget_remaining_usd).toFixed(2)} left` : '',
            ],
        });
    }

    if (t === 'task_heartbeat') {
        return view(evt.phase || 'alive', 'Still working', { meta: [formatLogDuration(evt.runtime_sec)] });
    }

    if (t === 'llm_round_started') {
        return view('calling', `Calling ${compactModel(evt.model) || 'model'}`, {
            meta: [
                evt.round ? `r${evt.round}` : '',
                evt.attempt ? `try ${evt.attempt}` : '',
                evt.reasoning_effort || '',
                evt.use_local ? 'local' : '',
            ],
        });
    }

    if (t === 'llm_round_finished' || t === 'llm_round') {
        return view('done', about(`LLM round ${evt.round || ''} finished`.trim(), compactModel(evt.model)), {
            body: effortEvidenceText(evt),
            meta: [
                formatUsageTokens(evt),
                // Backfill uses accounted upper bounds; live frames may carry cost.
                formatLogMoney(accountedUpperBound(evt) ?? evt.cost),
                evt.response_kind === 'tool_calls' ? `${evt.tool_call_count || 0} tool calls` : evt.response_kind || '',
            ],
        });
    }

    if (t === 'llm_round_empty' || t === 'llm_empty_response' || t === 'provider_content_refusal') {
        const refused = t === 'provider_content_refusal';  // no content, the filter's finish; its words are the provider's
        const name = refused ? "The provider's content filter stopped this request" : 'Model returned empty response';
        return view('empty', about(name, compactModel(evt.model)), {
            body: refused && evt.provider_message ? `The provider said: "${shortText(evt.provider_message, 260)}"` : '',
            meta: [evt.round ? `r${evt.round}` : '', refused ? evt.response_provider || '' : ''],
        });
    }

    if (t === 'llm_round_error' || t === 'llm_api_error') {
        return view('error', about('LLM call failed', compactModel(evt.model)), {
            body: [refusedSendWords(evt), shortText(evt.error, 260)].filter(Boolean).join(' · '),  // a refused send's counts first
            meta: [evt.round ? `r${evt.round}` : ''],
        });
    }

    if (t === 'llm_usage') {
        return view('usage', about('LLM usage recorded', compactModel(evt.model)), {
            body: effortEvidenceText(evt),
            meta: [
                formatUsageTokens(evt),
                formatLogMoney(accountedUpperBound(evt) ?? evt.cost),
            ],
        });
    }

    const tool = machineWords(evt.tool || 'tool');  // a tool's name in words, as an event's: "Run command started"
    if (t === 'tool_call_started') {  // processing began; a replayed start alone is no liveness claim
        return view('start', `${tool} started`, {
            body: compactJson(evt.args, 260),
            meta: [evt.timeout_sec ? `timeout ${evt.timeout_sec}s` : ''],
        });
    }

    if (t === 'tool_call_timeout' || t === 'tool_timeout') {
        return view('timeout', `${tool} timed out`, {
            body: compactJson(evt.args, 220),
            meta: [evt.timeout_sec ? `limit ${evt.timeout_sec}s` : '', formatLogDuration(evt.duration_sec)],
        });
    }

    if (t === 'tool_call' || t === 'tool_call_finished' || (evt.tool && t === 'unknown')) {
        // The durable tools.jsonl row (replay/backfill) carries the same typed
        // failure facts as the live tool_call_finished frame — is_error plus the
        // signal/exit facts — so a failed call reads the same after a reload.
        const signalDeath = Boolean(evt.signal) || (typeof evt.exit_code === 'number' && evt.exit_code < 0);
        // A refusal of further work cannot hide the current call's failure.
        const refusal = refusedStepPhrase(evt);
        const held = heldCallPhrase(evt.tool, evt.status) || (evt.status === 'blocked' && refusal);
        const handled = handledRefusalHeadline(evt);
        const failed = !held && (Boolean(evt.is_error) || signalDeath);
        const finished = t === 'tool_call_finished';
        const label = signalDeath ? `killed (${evt.signal || evt.exit_code})` : evt.status === 'interrupted'
            ? `interrupted (${evt.control_reason || 'control'})` : failed ? 'failed' : finished ? 'finished' : 'result';
        return view(refusedByStop(evt) ? 'info' : held || handled ? 'warn' : evt.status === 'interrupted' ? 'info' : failed ? 'error' : finished ? 'done' : 'result', held || handled || toolStartFailurePhrase(evt) || `${tool} ${label}`, {
            body: shortText([!held && refusal,
                toolErrorDisplayText(evt, evt.result_preview) || (finished ? '' : compactJson(evt.args, 220))].filter(Boolean).join(' '), 260),
            meta: [formatLogDuration(evt.duration_sec)],
        });
    }

    if (t === 'task_start_settings_reload_failed') {
        // #285 disclosure, same valence as the Chat card: the task runs on the
        // previously applied configuration — a warning, not an unresolved error.
        return view('warn', 'Settings reload failed at task start', {
            body: shortText(evt.error, 260),
            meta: ['runs on the previously applied configuration'],
        });
    }

    if (t === 'history_retention') {
        const retention = historyRetentionView(evt);
        if (retention) return view(retention.phase, retention.headline, { body: retention.body, meta: retention.meta });
    }

    if (t === 'owner_hurry') {
        // S3 (HQ1): the typed non-chat control family. The LOGS tab is a
        // diagnostic surface, so the row renders here; chat stays silent (see
        // the explicit visible=false branch in summarizeChatLiveEvent).
        const proj = ownerHurryProjection(evt);
        return view('info', proj.label, {
            body: shortText(evt.detail, 220),
            meta: [evt.effect ? `effect ${evt.effect}` : '', evt.status || ''],
        });
    }

    if (t === 'task_message_injected') {
        // Group by the receiving task; its sender task's id and the delivery's exact framing are facts of the opened row.
        const { headline, task } = taskMessagePresentation(evt);
        return view('info', headline, {
            body: shortText(evt.text_preview, 200),
            meta: [task ? fmt('from task {id}', { id: task }) : '', evt.provenance ? `provenance ${evt.provenance}` : ''],
        });
    }

    if (t === 'task_message_routed') {
        // The recipient's read can settle delivery without confirming the writer's append.
        const written = evt.status === 'written', read = evt.status === 'read';
        const unconfirmed = evt.status === 'unconfirmed';
        const headline = read ? tr('logs.message.read', 'Message read by another task')
            : written ? tr('logs.message.sent', 'Message sent to another task')
            : unconfirmed ? tr('logs.message.unconfirmed', 'Delivery to another task not confirmed')
            : tr('logs.message.refused', 'Message to another task refused');
        const reasonInDetails = unconfirmed && evt.reason === 'mailbox_write_unconfirmed';
        return view(written || read ? 'info' : 'warn', headline, {
            body: written || read || reasonInDetails ? '' : shortText(evt.reason, 160),
            meta: [evt.target_task_id ? fmt('to task {id}', { id: String(evt.target_task_id) }) : '', evt.status || '',
                reasonInDetails ? evt.reason : evt.mailbox_write_status === 'unconfirmed' ? 'mailbox_write_unconfirmed' : ''],
        });
    }

    if (t === 'task_metrics_event' || t === 'task_eval') {
        return view('metrics', 'Task metrics', {
            meta: [
                ...taskOutcomeMeta(evt),
                modelExecutionLabel(evt.model_execution),
                evt.reason_code || '',
                formatLogDuration(evt.duration_sec),
                evt.tool_calls != null ? `${evt.tool_calls} tools` : '',
                evt.tool_errors ? `${evt.tool_errors} errors` : '',
                evt.response_len ? `${evt.response_len} chars` : '',
            ],
        });
    }

    if (t === 'task_done') {
        const terminal = taskDoneIsTerminal(evt), outcome = taskOutcome(evt);
        const failed = FELL_SHORT.includes(outcome) || outcome === ARTIFACT_FAILURE_CAUSE;  // files lost beside a delivered answer too
        const presentation = taskPresentation(terminal || failed ? taskTerminalPhase(evt) : 'working', terminal && toldNobody(evt));
        const reasonCode = evt.reason_code ? String(evt.reason_code) : '';
        const artifactStatus = evt.artifact_bundle?.status || evt.artifact_status || '';
        const reviewDetails = formatReviewProjection(evt.review_projection);
        const unavailable = evt.cost_accounting_status === 'unavailable';
        // C13: the SHARED accessor and its null policy — same alias precedence as
        // chat.js and the Python seams, and a REAL $0 prints instead of vanishing.
        const ownValue = accountedUpperBound(evt) ?? (evt.cost ?? null);
        const money = formatLogMoney(ownValue);
        const ownCost = unavailable ? 'cost unavailable' : money && `${money}${evt.cost_final === false ? ' (pending)' : ''}`;
        return Object.assign(view(presentation.phase, presentation.headline, {
            body: [failed && taskReasonDetail(evt), reviewDetails].filter(Boolean).join('\n'),  // its cause tells a cut from a person's Stop
            meta: [
                ...taskOutcomeMeta(evt),
                modelExecutionLabel(evt.model_execution),
                // №8/Q3: the owner-requested soft stop shows the honest marker
                // instead of the raw machine reason code.
                taskStoppedWithSummary(evt) ? OWNER_STOP_DETAIL_MARKER : reasonCode,
                artifactStatus ? `artifacts ${artifactStatus}` : '',
                ownCost,
                // v6.57.0 (P6b): show the recursive cost incl. children when it adds up to
                // more than this task's own spend, so a parent isn't under-reported.
                (accountedUpperBoundWithChildren(evt) ?? -1) > (ownValue ?? 0)
                    ? `with children ${formatLogMoney(accountedUpperBoundWithChildren(evt))}${evt.cost_with_children_partial ? ' (partial)' : ''}`
                    : '',
                evt.total_rounds ? `${evt.total_rounds} rounds` : '',
                formatLogTokens(evt),
            ],
        }), { failed });
    }

    if (t === 'task_cost_finalized') {
        const unavailable = evt.cost_accounting_status === 'unavailable';
        const ownCost = unavailable ? 'cost unavailable' : formatLogMoney(accountedUpperBound(evt));
        const subtreeCost = unavailable ? '' : formatLogMoney(accountedUpperBoundWithChildren(evt));
        return view(unavailable ? 'warn' : 'metrics', 'Task cost finalized', {
            meta: [ownCost, subtreeCost ? `with children ${subtreeCost}` : '', evt.post_task_status || ''],
        });
    }

    return summarizeHostLogEvent(evt, t, view, about, tool);
}

function summarizeHostLogEvent(evt, t, view, about, tool) {
    if (t === 'cancel_intent' || t === 'task_cancel_subtree_snapshot') {  // what became of a stop, in its own words
        // A record's reason is its line; a refusal's diagnostic (the host's own, ids inside) is said where it opens.
        const stop = stopRecordView(evt), error = String(evt.error || '');
        return { ...view(stop.phase, stop.headline, { body: stop.diagnosed ? '' : shortText(error, 260), full: stop.diagnosed ? error : '',
            meta: stop.pending ? [stop.pending, ...stop.meta] : stop.meta }), subject: stop.subject, pending: stop.pending };
    }
    if (t === 'startup_verification') {
        const unchecked = uncheckedCount(evt);
        return view(Number(evt.issues_count || 0) > 0 || unchecked ? 'warn' : 'ok', 'Startup verification', {
            body: describeStartupChecks(evt.checks),
            meta: [`${evt.issues_count || 0} issues`, unchecked ? `${unchecked} not checked` : ''],
        });
    }

    // One row per worker-lifecycle frame, naming the fields it carries: the two
    // readiness frames fell through to the unknown-name remainder and rendered as a
    // bare event name with no fields, so a stalled spawn wave was unreadable (#1073).
    if (t === 'worker_spawn_start') return view('start', `Spawning ${evt.count || '?'} workers`, { meta: [evt.start_method || ''] });
    if (t === 'worker_starting') return view('start', 'Worker starting', { meta: [
        evt.worker_id != null ? `worker ${evt.worker_id}` : '', evt.pid ? `pid ${evt.pid}` : '', evt.phase ? `phase ${evt.phase}` : ''] });
    if (t === 'worker_ready_window_extended') return view('warn', 'Worker readiness window extended', { meta: [
        Array.isArray(evt.worker_ids) && evt.worker_ids.length ? `workers ${evt.worker_ids.join(', ')}` : '',
        evt.attempt != null ? `attempt ${evt.attempt}` : '', evt.window_sec != null ? `window ${evt.window_sec}s` : '',
        evt.ceiling_sec != null ? `ceiling ${evt.ceiling_sec}s` : ''] });

    if (t === 'worker_sha_verify') {
        const result = workerShaLogView(evt);
        return view(result.phase, result.headline, result);
    }

    if (t === 'worker_boot') return view('boot', 'Worker booted', { meta: [evt.pid ? `pid ${evt.pid}` : ''] });

    if (t === 'deps_sync_ok') {
        return view('ok', 'Dependencies in sync', { meta: [evt.reason || '', shortText(evt.source, 60)] });
    }

    if (t === 'reset_unsynced_rescued_then_reset') {
        return view('warn', 'Recovered dirty worktree before restart', {
            meta: [
                evt.reason || '',
                evt.dirty_count != null ? `${evt.dirty_count} dirty` : '',
                evt.unpushed_count != null ? `${evt.unpushed_count} unpushed` : '',
            ],
        });
    }

    if (t === 'task_checkpoint' || t === 'context_reclaim') {
        const stop = serviceCheckpointFacts(evt);  // a service stop's Logs row is its launch's typed receipt, links and all
        if (stop) return { ...view('info', stop.headline, stop), serviceStop: stop };
        return view(['context_fit_low_retry', 'service_finalization_error'].includes(evt.checkpoint_kind) ? 'warn' : 'thinking', taskCheckpointLabel(evt), {
            meta: [evt.model ? compactModel(evt.model) : '', evt.round ? `r${evt.round}` : '',
                evt.context_tokens ? `~${evt.context_tokens} tok` : '',
                formatLogMoney(evt.task_cost), checkpointHasWords(evt.checkpoint_kind) ? '' : evt.checkpoint_kind],
        });
    }

    if (t === 'swarm_fanout') {
        const n = evt.requested_count ?? (Array.isArray(evt.task_ids) ? evt.task_ids.length : 0);
        // #318: a delegated harness run rides the same telemetry with the host
        // constant role="delegated_run"; it is not a subagent.
        const headline = evt.role === 'delegated_run'
            ? 'swarm fan-out: delegated run requested'
            : `swarm fan-out: ${n} subagent(s) requested`;
        return view('info', headline, {
            meta: [
                evt.role ? `role ${evt.role}` : '',
                evt.requested_model_lane ? `lane ${evt.requested_model_lane}` : '',
                evt.depth != null ? `depth ${evt.depth}` : '',
                ('fanout_interval_sec' in evt ? evt.fanout_interval_sec : evt.inter_wave_latency_sec) != null
                    ? `since previous fan-out ${'fanout_interval_sec' in evt ? evt.fanout_interval_sec : evt.inter_wave_latency_sec}s` : '',
            ],
        });
    }

    // Typed severity carried by host/extension frames (`ok`, logging `level`) outranks the
    // event name. The name-substring test that follows is the NON-EXPANDING remainder for an
    // unknown name that carries no typed fact: it keeps a genuine producer-side failure with
    // only a name visible under Errors, and it is pinned as a remainder, not a taxonomy.
    const level = String(evt.level || '').toLowerCase();
    const name = about(machineWords(t), evt.tool ? tool : compactModel(evt.model));  // its subject: the tool, else the model
    const refusal = refusedSendWords(evt);
    const body = refusal || shortText(  // a refused send's own row says its two counts whole
        evt.error || evt.message || evt.text || evt.result_preview || effortEvidenceText(evt) || compactJson(evt.args || evt.task || evt.checks, 260), 260,
    );
    if (evt.ok === true) return view('ok', name, { body });
    if (refusal || evt.ok === false || level === 'error' || level === 'critical' || level === 'fatal') return view('error', name, { body });
    if (level === 'warning' || level === 'warn') return view('warn', name, { body });
    if (['extension_companion_exhausted', 'extension_companion_restart_failed', 'extension_companion_refresh_failed'].includes(t)) return view('error', name, { body });
    if (t.includes('error') || t.includes('crash') || t.includes('fail')) return view('error', name, { body });
    return view('info', name, { body, meta: [evt.tool ? compactModel(evt.model) : '', formatLogMoney(accountedUpperBound(evt) ?? evt.cost)] });
}

function chatView({
    phase = 'working',
    headline = '',  // no placeholder: a frame naming nothing has none; the chip says Working (#1369)
    body = '',
    fullBody = '',
    fullHeadline = '',
    activityPreview,
    activityLead = '',  // an inline label the collapsed activity line draws before its text
    visible = false,
    promote = false,
    terminal = false,
    human = false,
    dedupeKey = '',
    meta = [],
    fullRef = '',
    truncated = false,
    chip = null,
    model = '',
    receipt = false,
    hostRefusedStep = false,
    toolCall = null,
    waitEpisode = null,
} = {}) {
    const out = { phase, headline, body, visible, promote, terminal, human, dedupeKey };
    // Receipt rows render inside existing blocks but cannot create one.
    if (receipt) out.receipt = true;
    if (hostRefusedStep) out.hostRefusedStep = true;
    if (toolCall) out.toolCall = toolCall;  // folded into the block's one evidence row
    if (waitEpisode) out.waitEpisode = waitEpisode;  // folded into the block's one row per wait kind
    if (fullBody) out.fullBody = fullBody;
    if (fullHeadline) out.fullHeadline = fullHeadline;
    // Explicit emptiness is part of the presentation contract: a review-only
    // frame has no activity and must not fall back to its disclosure body.
    if (activityPreview !== undefined) out.activityPreview = String(activityPreview || '');
    if (activityLead) out.activityLead = activityLead;
    if (Array.isArray(meta) && meta.length) out.meta = meta.filter(Boolean);
    // P3 uniform contract: when the WS body was truncated server-side, carry a
    // fetch ref (a task id -> GET /api/tasks/{id}) so the bubble can load the
    // genuinely-full output on demand instead of showing only the capped preview.
    if (fullRef) out.fullRef = String(fullRef);
    if (truncated) out.truncated = true;
    if (model) out.model = model;
    // Phase 6: the executor chip rides the projection so live and replay routes
    // paint the same fact; absent stays absent (no placeholder chip).
    if (chip) out.executorChip = chip;
    return out;
}

const terminalBody = ({ prefix, notes }, cause) => [prefix, cause, ...notes].filter(Boolean).join('\n');

// Final chat, task_done and replay share one logical completion note.
export function taskTerminalSummary(evt = {}) {
    const terminal = evt.task_phase !== 'finalizing' && evt.outcome_final !== false
        && (evt.outcome_final === true || evt.system_type === 'task_summary'
            || taskDoneIsTerminal(evt));
    const outcome = taskTerminalPhase(evt);
    // Outcome and terminality differ (#1110): a known failure belongs in the title
    // while post-task finalization still runs, not in the frame's phase.
    // The stamp (`task_terminal_status`/`status`) is the producer's word; a row
    // that carries only the canonical axes still knows its lifecycle, so a
    // settled `outcome_axes.lifecycle.status` counts too (as taskOutcomeSeverity
    // already reads it) — an unstamped finalizing replay of a Failed root must
    // not hide the Failed behind "Finalizing…".
    const record = normalizeTaskTerminalRecord(evt);
    const knownStatus = String(record?.status || record?.outcome_axes?.lifecycle?.status || '').toLowerCase();
    const observedOutcome = OBSERVED_OUTCOME_STATUSES.has(knownStatus) ? outcome : '';
    const quiet = terminal && toldNobody(evt) && outcome === 'done';  // a quiet run that ended otherwise keeps its cause
    const presentation = taskPresentation(terminal ? outcome : 'working', quiet);
    const codes = [], reason = !quiet && taskReasonView(evt, codes);
    const tail = reason && { prefix: taskStoppedWithSummary(evt) ? OWNER_STOP_DETAIL_MARKER : '',
        notes: [reasonCodesNote(codes), heldCallsLine(record?.outcome_axes?.execution), terminal ? savedTerminalRowNote(evt) : ''].filter(Boolean) };
    const body = tail ? terminalBody(tail, reason.detail) : '';
    const line = taskReasonView(evt, [], { includeDetails: false });
    const cause = terminal && reason ? line.detail : '';
    const materialCause = terminal && Boolean(line.detail);
    // An ending known before its wrap-up closes says its cause at once, unless it is a success.
    const observedCause = !terminal && ['error', 'cancelled'].includes(observedOutcome) ? line.detail : '';
    return {
        ...chatView({
            phase: presentation.phase, headline: presentation.headline, body,
            visible: true, promote: true, terminal,
            dedupeKey: `task_done|${evt.task_id || ''}`,
            // A task that ends with a cause states it on the collapsed line (DESIGN, activity block).
            ...(cause ? { activityPreview: cause } : {}),
        }),
        ...(terminal || reason?.remainderReason ? { hostProjection: {
            ...(terminal ? { terminalQuiet: toldNobody(evt) } : {}),
            ...(reason?.remainderReason ? { terminalReason: { ...reason.remainderReason, line: line.remainderReason, ...tail } } : {}),
        } } : {}),
        ...(terminal ? { materialCause } : {}),
        ...(observedOutcome ? { observedOutcome } : {}),
        ...(observedCause ? { observedCause } : {}),
        ...(cause && taskFellShort(evt) && record.completion_notice?.provider_incident ? { providerIncident: true } : {}),
        ...(terminal && evt.schedule_report_only === true && evt.task_id && { fullRef: String(evt.task_id), truncated: true, fullField: 'schedule_report' }),
        ...(typeof evt.quiet_effective === 'boolean' ? { quietEffective: evt.quiet_effective } : {}),
        ...(evt.spoke_elsewhere === true ? { spokeElsewhere: true } : {}),
        ...(evt.model_execution && typeof evt.model_execution === 'object'
            ? { modelExecution: evt.model_execution } : {}),
        ...(Number.isInteger(evt.tool_calls) ? { toolCalls: evt.tool_calls } : {}),
        ...originLabels(evt),
    };
}

// Requested route, usable solve route and provider-reported name are distinct. `model` is set only when a usable solve response
// observed it; an unobserved execution keeps its sentence and names no model as the one that ran. Each `(local)` mark is its
// recorded lane (`requested_use_local`, `used_local`), never a word in it. A request differs by its route (routeIdentity: two
// spellings of one are one) or lane. A helper's card (`child`) names no local API connection (displayApiModelTarget); its records keep it.
export function modelExecutionView(fact, child = false) {
    if (!fact || typeof fact !== 'object') return null;
    const requested = compactModel(fact.requested_model || '', fact.requested_use_local);
    const engineOf = (id, local) => (local ? '' : routeEngine(id));
    const unplaced = (text, local) => (local ? text.replace(/^claudexor@[^:]*::/, 'claudexor::') : text);
    if (fact.source !== 'usable_solve_response') {
        return { observed: false, model: '', label: '',
            value: requested ? `Requested ${engineOf(fact.requested_model, fact.requested_use_local) ? displayApiModelTarget(fact.requested_model) : requested} · execution not observed` : 'Execution not observed' };
    }
    const used = String(fact.used_model || '');
    const reported = String(fact.reported_model || '');
    const short = compactModel(reported || used, fact.used_local), shown = (id) => (child ? displayApiModelTarget(id) : id);
    const requestDiffers = unplaced(routeIdentity(fact.requested_model), fact.requested_use_local) !== unplaced(routeIdentity(used), fact.used_local)
        || (fact.requested_use_local ?? fact.used_local) !== (fact.used_local ?? fact.requested_use_local);  // an unstated lane is no switch
    // Where the short names agree with the request's, or a report under the used route's short name names another model of
    // the provider that served it, Details say the answer by the qualified id that answered (the reported one, else the
    // used route), the used route beside a different report, so no two such answers read alike; the line keeps the short name.
    const served = routeIdentity(used).split('::')[0], reportedId = routeIdentity(reported.includes('::') ? reported : `${served}::${reported}`);
    const reportCollides = reported && compactModel(reported, false) === compactModel(used, false) && reportedId !== routeIdentity(used);
    const qualified = (requested && requestDiffers && requested === short || reportCollides) && unplaced(shown((reported || used).replace(/ \(local\)$/i, '')), fact.used_local);
    const answered = qualified ? `${qualified}${fact.used_local ? ' (local)' : ''}` : short;
    const initial = requested && requestDiffers ? ` (initial request: ${engineOf(fact.requested_model, fact.requested_use_local) ? displayApiModelTarget(fact.requested_model)
        : unplaced(requested === short ? routeIdentity(fact.requested_model) : requested, fact.requested_use_local)})` : '';
    const route = (reported && reported !== used) || (engineOf(used, fact.used_local) && !qualified) ? unplaced(shown(used), fact.used_local) : '';
    return { observed: true, model: short, label: 'Last solve response',
        value: [`${answered}${initial}`, fact.provider || '', route && `route: ${route}`].filter(Boolean).join(' · ') };
}

export function modelExecutionLabel(fact) {
    const view = modelExecutionView(fact);
    return !view ? '' : view.label ? `${view.label}: ${view.value}` : view.value;
}

// The turn's origin label, the place that called it and its Continue's requester ride every frame of the turn, so
// whichever frame minted the card names them; the projection branches below stay label-blind.
const originLabels = (evt) => ({ ...(evt?.initiator && { initiator: String(evt.initiator) }), ...(evt?.place_origin && { placeOrigin: evt.place_origin }),
    ...(evt?.continue_requester && { continueRequester: String(evt.continue_requester) }),
    ...(typeof evt?.convertible_to_project === 'boolean' && { convertibleToProject: evt.convertible_to_project }),
    ...(evt?.main_message_sent === true && { mainMessageSent: true }),
    ...(evt?.schedule_report_only === true && { scheduleReportOnly: true }),
    ...(evt?.schedule_name && { scheduleName: String(evt.schedule_name) }) });
export function summarizeChatLiveEvent(evt, known = null) {
    // A child's selection and its recorded coordinator facts ride each frame stating them; the card keeps both (chat.js)
    // and hands its kept selection back (`known`) for the executor chip of a frame that repeats none.
    const view = summarizeChatLiveEventView(evt, known), requested = requestedExecutor(evt), coordinator = recordedCoordinator(evt);
    return view && Object.assign(view, originLabels(evt), requested ? { requestedExecutor: requested } : {}, coordinator ? { coordinator } : {});
}

/** The bus also publishes this progress as Chat; its log copy remains available to Logs. */
export const isChatProgressCompanion = evt => evt?.type === 'send_message' && evt.is_progress === true
    && evt.chat_row_companion === true;

function summarizeChatLiveEventView(evt, known) {
    const t = evt.type || evt.event || 'unknown';
    const groupId = getLogTaskGroupId(evt);
    const storedText = String(evt.content || evt.text || '').replace(/^💬\s*/, '');
    const row = { role: evt.role, system_type: evt.system_type, text: storedText, notice: evt.notice,
        narration: evt.narration, provenance: evt.provenance, declared_author: evt.declared_author };
    const line = noticeLine(row);
    const hostProjection = line ? { row, ...(evt.refusalExecutor && { refusalExecutor: evt.refusalExecutor }) } : null;
    const progressText = describeText(line ? admissionRefusalText(line, evt.refusalExecutor) : storedText, 240, { markdown: !line });
    const key = (...parts) => [t, groupId, ...parts].join(':');

    if (t === 'history_retention') return chatView({ visible: false, dedupeKey: key(evt.status || '') });

    if (t === 'owner_hurry') {
        // S3 (HQ1) EXPLICIT hide branch: the typed hurry control family never renders a chat
        // timeline row or bubble — chat.js paints only a compact card status from
        // ownerHurryProjection, and the durable facts live in the task detail. Explicit (not
        // the fallthrough) so a future default change cannot silently surface it in chat.
        return chatView({ visible: false, dedupeKey: key(evt.phase || '', evt.request_id || '') });
    }

    if (evt.lifecycle && typeof evt.lifecycle === 'object') {
        const lifecycle = evt.lifecycle;
        const status = String(lifecycle.status || '').toLowerCase();
        // Earlier review notices marked long runs stale by age alone.
        const stale = Boolean(lifecycle.stale) && (lifecycle.kind !== 'review'
            || ['heartbeat_stale', 'owner_process_exited'].includes(lifecycle.stale_reason));
        const phase = status === 'succeeded' ? 'done'
            : status === 'cancelled' ? 'cancelled'
                : REVIEW_LIFECYCLE_ERROR_STATUSES.has(status) ? 'lifecycle_error'
                    : stale ? 'warn'
                        : 'working';
        const label = lifecycle.phase || status || 'working';
        const target = lifecycle.target ? `\`${lifecycle.target}\`` : 'skill';
        const headline = progressText.preview || `Skill ${lifecycle.kind || 'operation'}: ${target} — ${label}`;
        const details = noticeBody(evt).fullBody || '', body = stale  // a notice's raw facts open from the row, not its line
            ? (lifecycle.recovery_hint || 'Progress stopped updating. Check the job details.')
            : details ? '' : (lifecycle.error || lifecycle.message || '');
        return Object.assign(chatView({
            phase,
            headline,
            body: shortText(body, 220),
            fullHeadline: progressText.full || headline,
            fullBody: [body, details].filter(Boolean).join('\n\n'),
            activityPreview: progressText.preview || shortText(headline, 240),
            visible: true,
            promote: true,
            terminal: ['done', 'lifecycle_error', 'cancelled'].includes(phase),
            human: true,
            dedupeKey: lifecycle.id ? `lifecycle:${lifecycle.id}:${status}:${label}:${stale ? 'stale' : 'fresh'}` : key(status, label),
        }), hostProjection && { hostProjection: { ...hostProjection, slot: 'lifecycle' }, bodyFormat: 'text' });
    }

    const delegated = delegatedActivityView(evt); // a delegated run's typed observation, root or child
    if (delegated) return Object.assign(chatView({ ...delegated, chip: executorChip(evt, known), model: evt.model }), { activity: delegated.activity });
    // The model's display reasoning (typed `reasoning` on its own narration), root or child: a `Thinking` row inside
    // Details, its preview telling one thought from the next and Expand holding the whole text. Never a title or
    // collapsed line (`activityPreview` stays explicitly empty). Absent = ordinary speech, legacy rows included.
    if (evt.is_progress && evt.narration === true && evt.reasoning === true) {
        return Object.assign(chatView({ headline: progressText.full ? tr('task.progress.thinking', 'Thinking') : '',
            body: progressText.preview, fullBody: progressText.full, visible: Boolean(progressText.full), activityPreview: '', chip: executorChip(evt, known),
            model: evt.model,
            // A stored thought keys on its physical row so the history page and the delayed live echo are one line.
            dedupeKey: evt.stored_history_id ? `history:${evt.stored_history_id}` : `reasoning:${progressText.full}` }), { reasoning: true });
    }
    if ((evt.is_progress || t === 'send_message') && isSubagentEvent(evt)) {
        const note = evt.system_type === 'subagent_terminal_notice' ? { full: '', preview: '' }  // the supervisor's typed notice is recorded fact, never current speech
            : line ? progressText : describeText(hostRowDisplayText({ ...evt, text: progressText.full }), 240, { markdown: true });
        const sid = subagentId(evt);
        const rawEvent = childEvent(evt);
        const role = String(evt.subagent_role || '').trim();
        const status = String(evt.status || '').trim();
        const resultText = describeText(evt.result || '', 320, { markdown: true });
        const traceText = describeText(evt.trace_summary || '', 320);
        const errorText = describeText(evt.error || '', 220);
        const { detail, lead, failure } = childLineCause(evt);
        // Outcome axes give a terminal frame its phase. Rejected admission remains a warning and interruption is retryable.
        const terminal = ['completed', 'completed_warn', 'failed', 'cancelled', 'rejected'].includes(rawEvent);
        const phase = terminal ? severityOf(childOutcome(evt)) || 'warn' : rawEvent === 'interrupted' ? 'warn'
            : rawEvent === 'scheduled' ? (evt.accepted === true ? 'queued' : 'start') : 'working';
        // Only a completed child's result reads as a report to its parent; another ending can carry host text.
        const reportLabel = resultText.full && terminal && rawEvent !== 'rejected'
            ? childReportLabel({ done: 'completed', warn: 'completed_warn' }[phase]) : '';
        // The child's own final. A frame's `report`: whose words they are (the attempt the frame states, the final a host's notice
        // copies), its labelled parts and whether the row calls each one cut, if it says so at all. What Show full reads belongs to it.
        const finalKey = (note.full || resultText.full) && evt.role === 'assistant' && evt.terminal_origin === 'model_final'
            && childFinalKey(evt, sid, evt.delivery_id);
        const report = { attempt: evt.task_attempt, copied: childFinalKey(evt, sid, evt.copied_final_delivery_id), preview: resultText.preview,
            result: resultText.full ? `${reportLabel ? `## ${reportLabel}` : '[RESULT]'}\n${resultText.full}` : '',  // a timeline label line
            trace: traceText.full ? `[TRACE]\n${traceText.full}` : '',
            error: errorText.full ? `[ERROR]\n${errorText.full}` : '',
            resultCut: evt.result_truncated, traceCut: evt.trace_summary_truncated, errorCut: evt.error_truncated };
        const fullOutput = [note.full, report.result, report.trace, report.error].filter(Boolean).join('\n\n');
        const terminalCause = terminal ? lead : '';
        // A child's own note carries the same voice fact (the progress branch below): a host
        // note inside the child's turn is a visible row that never claims the card's collapsed
        // line. The lifecycle, result and error frames state no voice, so they keep leading.
        const promoted = terminal || evt.narration === true || evt.narration === undefined;
        // The compact activity line describes the child's work/result; review
        // evidence is rendered separately by the owning card's Reviews section.
        const activity = terminal && failure !== undefined && errorText.full ? errorText
            : !terminal && note.full ? note
                : [resultText, errorText, traceText].find(text => text.full) || (terminal ? note : traceText);
        const fullBody = [fullOutput, detail, noticeBody(evt).fullBody].filter(Boolean).join('\n\n');
        return Object.assign(chatView({
            phase,
            headline: subagentHeadline(role),
            body: terminalCause || activity.preview || '',
            fullBody,
            activityPreview: failure?.priority === 0 ? '' : terminalCause || activity.preview || '',
            activityLead: !terminalCause && activity === resultText ? reportLabel : '',
            visible: true,
            promote: promoted,
            human: promoted,
            terminal,
            // P3: the WS result/trace were capped at 4000 server-side; expose the
            // subagent task id so "show full" can fetch the genuinely-full output.
            fullRef: sid,
            truncated: report.resultCut || report.traceCut || report.errorCut,
            // «ТУТ … субагент на codex» — the child's own executor chip.
            chip: executorChip(evt, known),
            model: evt.model,
            dedupeKey: `subagent:${sid}:${phase}:${status}:${storedText.trim() || resultText.full || errorText.full || ''}`,
        }), { fullOutput, outputPreview: activity.preview || '', childCause: terminal ? childCauseFacts(evt) : undefined,
            childFailure: terminal ? failure : undefined,
            ...(finalKey && { finalKey }),
            ...((report.result || report.trace || report.error) && { report }),
            ...(hostProjection && !terminal && activity === note
                ? { hostProjection: { ...hostProjection, slot: 'child', tail: fullBody.slice(note.full.length).trimStart() } } : {}) });
    }

    if (evt.is_progress || t === 'send_message') {
        // A row with its typed `lifecycle` fact was read above; an older skill lifecycle row ends at the word after its dash.
        const ended = String(evt.task_id || '').startsWith('skill_lifecycle_')
            ? (/\s—\s(completed|failed)\b/i.exec(progressText.full)?.[1] || '').toLowerCase() : '';
        // Voice, not wording (P5): the worker stamps `narration` on every note; a
        // host note is a typed fact, never a text match. Both stay visible rows; only
        // narration is promoted (title, collapsed line). ABSENT = predates the fact.
        const narration = !line && (evt.narration === true || evt.narration === undefined);
        const note = line ? progressText : describeText(hostRowDisplayText({ ...evt, text: progressText.full }), 240, { markdown: true });
        return Object.assign(chatView({  // a notice's raw details open from its line as plain text, never its toast; new details, new row
            phase: ended === 'failed' ? 'lifecycle_error' : ended ? 'done' : 'working',
            // An empty note is no narration: a placeholder would become the card title as if said (#1369).
            headline: note.preview || '',
            fullHeadline: note.full || '',
            activityPreview: note.preview || '',
            visible: Boolean(note.preview),
            promote: narration,
            human: narration,
            // «ТУТ бабл … на codex» — an ordinary progress bubble carries the chip
            // too whenever the frame disclosed a delegated executor.
            chip: executorChip(evt, known),
            model: evt.model,
            // A refusal keys on its source notice; a frame naming its stored row keys on that physical row
            // (the history page's own line, whichever of the two arrived first); unstored frames key on stored
            // words, never localized copy.
            dedupeKey: evt.refusalKey ? `cardrow|admission-refusal:${evt.refusalKey}`
                : evt.stored_history_id ? `history:${evt.stored_history_id}`
                : storedText ? [`progress:${storedText}`, noticeBody(evt).fullBody].filter(Boolean).join('\n') : `progress:${evt.task_id || ''}`,
        }), noticeBody(evt), hostProjection && { hostProjection });
    }

    if (t === 'llm_usage') {
        // A helper call can share the task id. Only the task's own loop
        // supplies its coordinating model.
        const ownLoop = Number.isInteger(evt.round);
        return chatView({ model: ownLoop ? evt.model : '', visible: false, dedupeKey: key(evt.round || '') });
    }

    if (t === 'task_started' || t === 'task_received') {
        return chatView({ headline: tr('task.progress.working_on_it', 'Working on it'), dedupeKey: key() });
    }

    if (t === 'context_building_started') {
        return chatView({ headline: tr('task.progress.getting_ready', 'Getting ready'), dedupeKey: key() });
    }

    if (t === 'context_building_finished') {
        return chatView({ headline: tr('task.progress.looking_through_context', 'Looking through the context'), dedupeKey: key() });
    }

    if (t === 'task_heartbeat') {
        return chatView({ headline: tr('task.progress.still_working', 'Still working'), dedupeKey: key(evt.phase || '') });
    }

    if (t === 'llm_round_started') {
        return chatView({ phase: 'thinking', headline: tr('task.progress.thinking', 'Thinking'), dedupeKey: key(evt.round || '', evt.attempt || '') });
    }

    if (t === 'task_message_injected') {
        // A visible row in the receiver's block (owner 5=A).
        const { headline, senderKey } = taskMessagePresentation(evt, { localized: true });
        const preview = String(evt.text_preview || '');
        return chatView({
            phase: 'info',
            headline,
            body: shortText(preview, 200),
            fullBody: preview,
            visible: true,
            dedupeKey: key(senderKey, evt.ts || ''),
        });
    }

    if (t === 'tool_call_started' || (['tool_call_finished', 'tool_call'].includes(t) && !evt.is_error)) {
        // A successful call is execution evidence, not narration: start and finish feed the
        // block's ONE folded row (counts; tools behind Expand), a receipt while every counted
        // call is a host-stamped routing or completion act. Failures keep their own row; so does a
        // completed check whose criterion failed, while its call still counts once as `ok`. `done`
        // is the TASK's phase; a finished CALL is `ok`.
        const started = t === 'tool_call_started';
        const refusal = !started && handledRefusalHeadline(evt);
        const status = started ? (evt._live_tool_frame ? 'calling' : 'unknown') : refusal ? evt.status : 'ok';
        const callKey = toolCallKey(evt, groupId);
        return chatView({
            phase: status, headline: '', visible: true, dedupeKey: `tools|${groupId}`,
            receipt: Boolean(evt.routing_action) || evt.completion_control === true,
            ...(!started && (refusal ? toolStepDiagnostic(evt, callKey) : checkFailureView(evt, callKey))),
            toolCall: toolObservation(evt, groupId, status),
        });
    }

    if (t === 'task_checkpoint' || t === 'context_reclaim') {
        // Visible in the expanded timeline, with no narration/title promotion; a host wait's
        // episodes fold into one receipt row per kind (task_checkpoints.foldWaitRow).
        const lowRetry = evt.checkpoint_kind === 'context_fit_low_retry';
        const wait = waitEpisode(evt);
        const stopRow = serviceStopCardRow(evt);  // the checkpoint family's own card-row projection
        return stopRow || Object.assign(chatView({
            phase: lowRetry || evt.checkpoint_kind === 'service_finalization_error' ? 'warn' : 'thinking',
            headline: taskCheckpointLabel(evt),
            visible: !checkpointHasProgressRow(evt) && !(evt.checkpoint_kind === 'prompt_prefix_break' && evt.reasoning_retired),
            dedupeKey: wait ? key('wait', wait.kind) : key(evt.checkpoint_kind || '', taskCheckpointIdentity(evt)),
            receipt: Boolean(wait), waitEpisode: wait,
        }), wait ? {} : { hostProjection: { checkpoint: checkpointLabelFacts(evt) } });
    }

    if (t === 'llm_round_error' || t === 'llm_api_error') {
        const errorText = describeText(evt.error, 220);
        return chatView({
            phase: 'error',
            headline: tr('task.fault.thinking_step_failed', 'Thinking step failed'),
            body: errorText.preview,
            fullBody: errorText.full,
            visible: true,
            dedupeKey: key(evt.round || ''),
        });
    }
    if (t === 'task_start_settings_reload_failed') {
        // #285 loud disclosure: the task runs on the previously applied
        // configuration — the owner must see that in the chat timeline, not
        // only on the Logs tab.
        const errorText = describeText(evt.error, 220);
        return chatView({
            phase: 'warn',
            headline: tr('task.fault.settings_reload_failed', 'Settings reload failed at task start'),
            body: tr('task.fault.settings_reload_failed_body', 'This task runs on the previously applied configuration.')
                + (errorText.preview ? ` (${errorText.preview})` : ''),
            fullBody: errorText.full,
            visible: true,
            dedupeKey: key(),
        });
    }
    if (t === 'tool_call_timeout' || t === 'tool_timeout') {
        return chatView({
            phase: 'warn',
            headline: tx('Tool wait ended; operation may still settle') + (evt.tool ? ` · ${evt.tool}` : ''),
            visible: true,
            dedupeKey: toolCallKey(evt, groupId),
            toolCall: toolObservation(evt, groupId, 'wait_ended'),
        });
    }
    if (['tool_call_finished', 'tool_call'].includes(t) && evt.is_error) {
        const held = heldCallPhrase(evt.tool, evt.status) || (evt.status === 'blocked' && refusedStepPhrase(evt));
        return chatView({
            ...toolStepDiagnostic(evt, toolCallKey(evt, groupId)),
            toolCall: toolObservation(evt, groupId, held ? 'held' : evt.status === 'interrupted' ? 'interrupted' : 'error'),
        });
    }

    if (t === 'task_done') return taskTerminalSummary(evt);
    // An in-place revision carries the same outcome as a history reload.
    if ((t === 'review_late_result' || t === 'task_outcome_updated') && evt.current_outcome) return { ...taskTerminalSummary({ ...attestedOutcome(evt), task_id: evt.task_id, outcome_final: !outcomeStillOpen(evt.current_outcome) }), currentOutcome: true };
    if (t === 'task_cost_finalized') {
        const unavailable = evt.cost_accounting_status === 'unavailable';
        const ownCost = unavailable ? 'cost unavailable' : formatLogMoney(accountedUpperBound(evt));
        const subtreeCost = unavailable ? '' : formatLogMoney(accountedUpperBoundWithChildren(evt));
        // A cost checkpoint is bookkeeping, never the task's conclusion: only the settled
        // task_done resolves the card. On the blocking lane this frame precedes task_done;
        // treating it as terminal closed the card early — a live card mid-"Finalizing…" absorbs it.
        return chatView({
            phase: unavailable ? 'warn' : 'usage',
            visible: false,
            terminal: false,
            meta: [ownCost, subtreeCost ? `subtree=${subtreeCost}` : ''].filter(Boolean),
            dedupeKey: key('task-cost-finalized', evt.post_task_status || ''),
        });
    }

    return chatView({ dedupeKey: key() });
}

export function duplicateLogEventKey(evt) {
    const t = evt.type || evt.event || '';
    if (t === 'startup_verification') return `${t}:${evt.git_sha || ''}:${evt.issues_count || 0}:${uncheckedCount(evt)}`;
    if (t === 'worker_sha_verify') return `${t}:${evt.expected_sha || ''}:${evt.observed_sha || ''}:${workerShaRelation(evt)}`;
    if (t === 'deps_sync_ok') return `${t}:${evt.reason || ''}:${evt.source || ''}`;
    return '';
}

export function prettyLogEvent(evt) {
    try {
        return JSON.stringify(evt, null, 2);
    } catch {
        return String(evt);
    }
}

export function getLogTaskGroupId(evt) {
    const pointer = classifyReviewLifecyclePointer(evt);
    // A duplicate lifecycle pointer is an acknowledgement for an existing
    // owner card, never task lineage. Logs may show it as a compact standalone
    // row, but must not create a synthetic task group from its outer task_id.
    if (pointer.classification !== 'not_pointer') return '';
    const review = classifyReviewLifecycle(evt);
    if (review.classification === 'source_complete') {
        return String(review.group.presentationOwnerTaskId || '');
    }
    if (review.classification === 'source_incomplete') return '';
    if (evt.subagent_task_id) return String(evt.subagent_task_id);
    if (evt.task_id) return String(evt.task_id);
    const task = evt.task;
    if (task && typeof task === 'object' && task.id) return String(task.id);
    return '';
}

// Order the stored revision, not this frame's later publication time.
export function lateOutcomeIsCurrent(record, evt, confirmedAttempt = record?.cardAttempt) {
    const outcome = evt?.current_outcome, revision = isoMicros(outcome?.revision);
    // An open outcome revises no live card; a repeat it proves reaches the card on its own (standard_retry_notes.js `heard`).
    if (record && !record.finished && outcomeStillOpen(outcome)) return false;
    if ((evt?.type || evt?.event) === 'task_outcome_updated') {
        // May overtake task_done, but must not create a card or revise a different attempt.
        return Boolean(record && revision && evt.task_id === outcome?.task_id && Number.isInteger(evt.task_attempt)
            && evt.task_attempt >= 0 && evt.task_attempt === outcome.task_attempt
            && (confirmedAttempt === evt.task_attempt || (confirmedAttempt == null && !record.finished
                && !(revision < isoMicros(record.latestSourceTs))))
            && !(revision < record.replayedEnding?.time));
    }
    return Boolean(record?.finished) && !(isoMicros(outcome?.revision || evt?.ts) < isoMicros(record.latestSourceTs));
}

export function isGroupedTaskEvent(evt) {
    const groupId = getLogTaskGroupId(evt);
    if (!groupId) return false;
    const t = evt.type || evt.event || '';
    return (
        evt.is_progress
        || t.startsWith('task_')
        || t.startsWith('llm_')
        || t.startsWith('tool_')
        || t === 'context_building_started' || t === 'context_building_finished' || t === 'send_message'
        || (t === 'review_late_result' && Boolean(evt.current_outcome))  // only one that carries its task's outcome
    );
}
