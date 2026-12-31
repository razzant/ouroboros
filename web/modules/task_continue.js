// Owner Batch4: "Continue" on a card whose root task was interrupted or stopped by its author as unfinished.
//
// The server decides what a settled card may offer (`continuation_offer` on the
// task detail: a Continue after a technical interruption or an author's stop, or
// the successor this task already has). The press carries ONE random action nonce kept in local
// storage per task, so a retry or a reload after a lost answer returns the SAME
// admission instead of starting a second task; a timeout is never read as "not
// continued". The card then points to its successor (a stale card never offers
// a second Continue — new work goes through the conversation).

import { continueTask, fetchTaskDetail } from './api_client.js';
import { announceMembershipGap, heldWorkFacts } from './task_control_menu.js';
import { ensureLiveActionsEl, ownLiveActionsEl } from './chat_activity.js';
import { fmt, tr, tx } from './i18n.js';
import { taskDoneIsTerminal, taskReasonPhrase } from './log_events.js';
import { showToast } from './toast.js';
import { setInlineStatus } from './ui_primitives.js';
import { failureValue } from './harness_presentation.js';

const NONCE_KEY = 'ouro_continue_nonce:';
const inFlight = new Set();
const sessionNonces = new Map();
// Cards whose full task detail was read once for the server's offer.
const offerReads = new WeakSet();
/** The number of the detail read that stated an offer (settled_card.js numbers them as it sends them). */
export const READ_EPOCH = Symbol('task detail read epoch');

/** One Continue action per task. Unavailable storage limits retention to this page. */
export function continueNonce(taskId, storage, retainedNonce = '') {
    const key = `${NONCE_KEY}${taskId}`;
    let nonce = retainedNonce || sessionNonces.get(key);
    try {
        storage ??= globalThis.localStorage;
        nonce ||= storage?.getItem?.(key);
    } catch { /* even accessing localStorage can throw */ }
    nonce ||= (globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`)
        .replace(/[^A-Za-z0-9_-]/g, '');
    sessionNonces.set(key, nonce);
    try { storage?.setItem?.(key, nonce); } catch { /* best effort */ }
    return nonce;
}

/** @returns {{kind: 'offer'|'retry'|'successor'|'refusal'|'none', successorId?: string, cause?: string, refusal?: string, actionNonce?: string}} */
export function continueOfferView(detail) {
    const offer = detail?.continuation_offer;
    if (!offer || typeof offer !== 'object') return { kind: 'none' };
    if (offer.state === 'bound') return offer.action_nonce
        ? { kind: 'retry', actionNonce: String(offer.action_nonce) } : { kind: 'none' };
    if (offer.successor_task_id) return { kind: 'successor', successorId: String(offer.successor_task_id) };
    if (offer.eligible === false && offer.refusal === 'hard_limit_reached') {
        return { kind: 'refusal', cause: String(offer.cause || offer.refusal) };
    }
    // The `cause` of these is the interruption's, so the note names what stands in the way instead.
    if (offer.eligible === false && Object.hasOwn(REFUSAL_PHRASES, offer.refusal)) {
        return { kind: 'refusal', refusal: offer.refusal };
    }
    return offer.eligible ? { kind: 'offer', cause: String(offer.cause || '') } : { kind: 'none' };
}

/** Why Continue starts nothing, on the card and after a press: the host refuses rather than guess a limit or lose words. */
const REFUSAL_PHRASES = {
    execution_budget_unknown: () => tr('task.continue.budget_unknown',
        "The time left in this task's execution budget could not be read from its saved clock, so no new task starts."),
    deadline_unknown: () => tr('task.continue.deadline_unknown',
        "This task's saved deadline could not be read, so no new task starts."),
    owner_source_missing: () => tr('task.continue.owner_words_missing',
        'Some of your earlier words to this task could not be read in full, so no new task starts without them.'),
    // It saves no point to continue from: Continue would start an ordinary task under its name.
    deep_review_restart_required: () => tr('task.continue.deep_review_restart',
        'A deep self-review keeps no saved point to continue from; send /review to start a new one.'),
};

function refusalPhrase(view) {
    return REFUSAL_PHRASES[view.refusal] ? REFUSAL_PHRASES[view.refusal]() : taskReasonPhrase(view.cause);
}

/**
 * Press Continue: one request under the persisted nonce; the answer names the
 * successor (a replay of an earlier press answers the same one).
 * @returns {Promise<string>} the successor task id, or '' when refused
 */
export async function continueTaskAction(taskId, { request = continueTask, storage, toast = showToast, actionNonce = '' } = {}) {
    const id = String(taskId || '').trim();
    if (!id || inFlight.has(id)) return '';
    inFlight.add(id);
    try {
        const ack = await request(id, continueNonce(id, storage, actionNonce));
        const successor = ack?.ok === true && typeof ack.successor_task_id === 'string'
            ? ack.successor_task_id.trim() : '';
        // A resolved body is not an acknowledgement (fetchJson resolves a
        // malformed 200 as {error}): without the server's ok + successor the
        // admission is unconfirmed, and the same nonce stays for the retry.
        if (!successor) {
            const reason = typeof ack?.error === 'string' && ack.error ? ack.error : 'no acknowledgement';
            throw Object.assign(new Error(reason), { body: {} });
        }
        // Pause or Panic can replace the writer wait before a retry. Only the current blockers explain an automatic start.
        const earlier = ack.held === true && Array.isArray(ack.blockers) && heldWorkFacts(
            ack.blockers.filter((b) => typeof b?.kind === 'string' && b.kind.trim()), 3, { localized: true });
        if (earlier) toast(fmt("Continue accepted; it starts by itself when the earlier attempt's work finishes: {earlier}.",
            { earlier }), 'ok', { translate: false });
        else if (ack.status === 'scheduled' && typeof ack.held !== 'boolean') {
            toast('Continue accepted. Current status unknown.', 'info');
        } else toast(ack.held === true ? 'Continue accepted. Work stays on hold until resumed.' : 'Continue accepted.', 'ok');
        announceMembershipGap(ack.membership_gaps, 'continue', toast);  // a replay answers its admission's gap too
        return successor;
    } catch (exc) {
        const body = exc?.body || {};
        if (body.reason_code === 'already_continued' && body.successor_task_id && body.state !== 'bound') {
            toast('Already continued.', 'info');
            return String(body.successor_task_id);
        }
        if (body.state === 'bound' && body.action_nonce) continueNonce(id, storage, body.action_nonce);
        // The same nonce stays: pressing again retries this very admission. A typed refusal says itself; any other
        // failure is said in the shared failure words (U131), its raw text kept for the log.
        const limit = body.reason_code === 'hard_limit_reached' && body.cause ? taskReasonPhrase(body.cause)
            : REFUSAL_PHRASES[body.reason_code]?.() || '';
        if (!limit) console.warn('Continue not confirmed', exc);
        toast(limit ? fmt('Continue not confirmed: {reason}', { reason: limit }) : fmt('Continue not confirmed. {reason}', { reason: failureValue(exc) }), 'error');
        return '';
    } finally {
        inFlight.delete(id);
    }
}

/** A task's Continue control: the one primary its settled card may offer, and Main's ending row beside it. */
export function continueControl(taskId) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'btn btn-sm btn-primary';
    button.dataset.continueTask = String(taskId || '');
    return button;
}

/** Say the offer `view` on a Continue control and wire its press: one request per task, wherever it is pressed. */
export function paintContinue(button, view, accepted) {
    const id = button.dataset.continueTask;
    button.textContent = view.kind === 'retry' ? tr('task.continue.retry', 'Retry Continue') : tr('task.continue.label', 'Continue');
    button.disabled = false;
    button.title = view.kind === 'retry' ? tr('task.continue.retry_title', 'Retry the same unconfirmed Continue action')
        : view.cause === 'author_stop' ? tr('task.continue.stopped_title', 'Start a new task that continues this unfinished work')
        : view.cause === 'subscription_window_exhausted' ? tr('task.continue.quota_title', 'Continue this work when model quota is available')
        : fmt('Start a new task that continues this interrupted one ({cause})', { cause: tx(view.cause || 'technical interruption') });
    button.onclick = async (event) => {
        event.stopPropagation();
        button.disabled = true;
        const successor = await continueTaskAction(id, { actionNonce: view.actionNonce || '' });
        if (!successor) { button.disabled = false; return; }
        accepted?.(successor);
        // The chat reads the predecessor's record now, so the successor joins its card and its row (work_portal.js).
        button.dispatchEvent?.(new CustomEvent('ouro:task-continued', { bubbles: true, detail: { taskId: id, successorId: successor } }));
    };
}

function renderSuccessor(record, button, successorId) {
    button.textContent = tr('task.continue.continued', 'Continued');
    button.disabled = true;
    button.dataset.continueSuccessor = successorId;
    record.admittedAfter = record.readEpoch ?? 0;  // reads sent up to now predate this admission
}

/** The successor a card's Continue control names: '' while it still offers Continue, null with no control. */
export function continueControlSuccessor(record) {
    const button = ownLiveActionsEl(record)?.querySelector('[data-continue-task]');
    return button ? String(button.dataset.continueSuccessor || '') : null;
}

/**
 * Keep one settled card's Continue action in step with the server's offer.
 *
 * The full task detail (`GET /api/tasks/{id}`) and a settled task's replayed
 * history rows state the offer, so a card rebuilt after a reload shows it
 * without being opened. A live event row (task_done, task_eval, …) says nothing
 * about it and never removes a shown action; when it is the terminal of a ROOT
 * card that did not complete cleanly (a best-effort completion may be a
 * technical limit, and an author's stop is unfinished), the card reads the full
 * detail once to learn the offer. An admission is recorded against the reads sent so far: an offer stated by an
 * earlier read than that never replaces it, a later read may (`admittedAfter`, `READ_EPOCH`). `read` null: no lookup.
 */
export function syncContinueAction(record, detail, { read = fetchTaskDetail, write = (fn) => fn() } = {}) {
    if (!detail || typeof detail !== 'object') return false;
    if (!('continuation_offer' in detail)) {
        const status = String(detail.task_terminal_status || detail.status || '').toLowerCase();
        const axes = detail.outcome_axes;
        const authorStop = axes?.execution?.task_completion?.action === 'stop' || axes?.objective?.reason === 'author_stop';
        const clean = ['completed', 'done'].includes(status) && axes?.execution?.status !== 'best_effort' && !authorStop;
        if (read && record?.root && !record.isSubagent && !offerReads.has(record) && taskDoneIsTerminal(detail) && !clean) {
            offerReads.add(record);
            Promise.resolve().then(() => read(record.groupId))
                .then((full) => {
                    const offer = full?.continuation_offer;
                    if (!offer || typeof offer !== 'object' || Array.isArray(offer)) {
                        offerReads.delete(record);  // null is the production reader's failure result
                    } else if (record.root?.isConnected) write(() => syncContinueAction(record, full, { read, write }));
                })
                .catch(() => { offerReads.delete(record); });  // a later terminal row retries
        }
        return false;
    }
    // Continue belongs to a root: the host refuses a child (not_a_root_task), so a child's card shows none, even
    // when a parent's replayed row (a subagent's rejection notice) brings the parent's offer onto it.
    const view = record?.isSubagent ? { kind: 'none' } : continueOfferView(detail);
    if (view.kind !== 'successor' && detail[READ_EPOCH] <= record?.admittedAfter) return false;
    const actions = view.kind === 'none' ? ownLiveActionsEl(record) : ensureLiveActionsEl(record);
    const existing = actions?.querySelector('[data-continue-task]');
    const refusal = actions?.querySelector('[data-continue-refusal]');
    if (!actions || view.kind === 'none') {
        existing?.remove();
        refusal?.remove();
        return false;
    }
    if (view.kind === 'refusal') {
        existing?.remove();
        const note = refusal || document.createElement('span');
        if (!refusal) {
            note.className = 'ui-status';
            note.dataset.continueRefusal = String(record.groupId || '');
            actions.appendChild(note);
        }
        setInlineStatus(note, `${tr('task.continue.unavailable', 'Continue unavailable.')} ${refusalPhrase(view)}`, 'neutral');
        return !refusal;
    }
    refusal?.remove();
    const button = existing || actions.appendChild(continueControl(record.groupId));
    if (view.kind === 'successor') renderSuccessor(record, button, view.successorId);  // disabled, it reads as a record
    else paintContinue(button, view, (successor) => renderSuccessor(record, button, successor));
    return !existing;
}
