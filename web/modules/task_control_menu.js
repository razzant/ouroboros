// Chat and Activity share controls from /api/state via work_status.js, endpoints, retries and verbatim refusals.
// Wrap up finalizes before stopping; Hurry up is a task control. Pending cancellation offers only Stop now,
// escalating the same intent. Stop earlier attempt reaches helpers the prior attempt still owns after Continue.
// Root Pause/Resume keep their request id through uncertain or latch_pending replies until confirmation.

import { cancelTask, closeExpiredTask, hurryTask, pauseTask, resumeTask } from './api_client.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { haptic } from './haptics.js';
import { formatUsd } from './storage_format.js';
import { showToast } from './toast.js';
import { fmt, sentence, tr, translateNow, tx, withPassiveLookups } from './i18n.js';
import { bindScrollFade, restoreFocusWithoutReveal, revealPastFade } from './scroll_fade.js';
import { popupScrollBody } from './ui_interactions.js';

export const ACTION_FINALIZE = 'finalize';
export const ACTION_HURRY = 'hurry';
export const ACTION_PAUSE = 'pause';
export const ACTION_RESUME = 'resume';
export const ACTION_STOP_EARLIER = 'stop_earlier';
export const ACTION_STOP_NOW = 'stop_now';

// Slots reused across cycles. A consciousness wake has its own id and result.
export const REUSABLE_TASK_IDS = new Set(['active']);

/**
 * A replayed child without lineage can look like a root. Require `cancelable` or a current census as well:
 * the supervisor checks the same RUNNING root or direct chat turn as the cancel endpoint. Direct turns
 * have no queue row and stop cooperatively through their owner mailbox.
 */
export function cancelRunEligibility({
    groupId = '', isSubagent = false, finished = false, cancelable = false, converted = false,
} = {}) {
    return Boolean(cancelable)
        && !isSubagent
        && !finished
        && !converted
        && Boolean(String(groupId || '').trim())
        && !REUSABLE_TASK_IDS.has(String(groupId || ''));
}

// The reconciling reads of answered Resumes (`resumeTaskAction`'s `settle`): not requests out — a menu stays enabled
// through one and its Stop stays available — but the task stays pending to every Resume door until its own read settles.
const resumeReads = new Set();

// Whether a Resume door may act now: its caller's current authority and no pending control of its task. A press, a
// repaint of the button, a settled button and a focus landing read this, never the button's own enabled mark: a census
// older than the press still says the task can be resumed, and no door may take that for leave to send it again.
// `resumePending` is the task's one pending fact to a Resume door: a request of its own awaiting its answer
// (`taskControlBusy`, which a menu reads) or the reconciling read its answered Resume still awaits.
export const resumePending = (taskId) => taskControlBusy(taskId) || resumeReads.has(String(taskId || '').trim());
export const resumeEligible = (taskId, canResume) => Boolean(canResume?.()) && !resumePending(taskId);
export const taskResumeLabel = (translate = tr) => translate('task.control.resume', 'Resume');
export const taskCloseLabel = (translate = tr) => translate('task.control.close_expired', 'Close');

// The direct button and the menu use the same request owner. Only a work's Resume control enables this door
// (the server offers it where the Resume door accepts now); the caller re-checks that control on click.
// `onSettled` is the read that reconciles the press: the task stays pending until it has settled.
export function createTaskResumeButton(taskId, { canResume, onSettled = () => {} } = {}) {
    const button = document.createElement('button');
    button.type = 'button';
    // Resume is the one primary of a paused card (its Stop… beside it stays neutral).
    button.className = 'btn btn-sm btn-primary ui-hit-area';
    button.dataset.resumeRun = '1';
    button.textContent = taskResumeLabel();
    button.addEventListener('click', async (event) => {
        event.stopPropagation();
        if (!resumeEligible(taskId, canResume)) return;
        button.disabled = true;
        // Settling gives back the authority held now: a connection that dropped meanwhile has withdrawn it.
        try { await resumeTaskAction(taskId, { settle: onSettled }); }
        finally { button.disabled = !resumeEligible(taskId, canResume); }
    });
    return button;
}

const translateDeadline = tr;
export const deadlineExpiredWord = (tr = translateDeadline) => tr('task.status.deadline_expired', 'Deadline expired');

export function closeExpiredOffer(offer, target) {
    return offer?.action === 'close' && offer.target === target && /^[a-f0-9]{64}$/.test(offer.close_expired || '')
        ? offer.close_expired : '';
}

export async function closeExpiredAction(taskId, token, { close = closeExpiredTask, toast = showToast, settle } = {}) {
    if (!token || taskControlBusy(taskId)) return;
    const release = holdControl(taskId);
    try {
        const ack = await close(taskId, token);
        if (ack?.ok !== true) throw new Error(tx('Close was not confirmed.'));
        toast(ack.cancel_state === 'pending' ? tx('Close requested. The saved work is still being checked.')
            : ack.reason_code === 'result_kept' ? tx('The saved result was kept.')
                : tx('Closed.'), 'info');
    } catch (error) {
        toast(error?.message || tx('Close was not confirmed.'), 'warn', { translate: error?.status === undefined || 'server' });
    } finally {
        try { await settle?.(); } finally { release(); }
    }
}

// Optional and never urgent: the neutral capsule, like the Stop… beside it. `nameId` is the element that names the
// exact task (its row's or message's own name), which the button is described by.
export function createTaskCloseButton(taskId, { tokenNow, onSettled, nameId = '' } = {}) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'btn btn-sm btn-default ui-hit-area';
    button.dataset.closeExpiredRun = '1';
    if (nameId) button.setAttribute('aria-describedby', nameId);
    button.textContent = taskCloseLabel();
    button.addEventListener('click', async (event) => {
        event.stopPropagation();
        const token = tokenNow?.();
        if (!token || taskControlBusy(taskId) || !button.isConnected) return;
        button.disabled = true;
        try { await closeExpiredAction(taskId, token, { settle: onSettled }); }
        finally { button.disabled = !tokenNow?.() || taskControlBusy(taskId); }
    });
    return button;
}

// Frozen English source wording (Q2/HQ1); render it through the seam inside the menu.
// "Stop earlier attempt" stops what still runs of a held Continue's earlier attempt; the Continue itself stays.
export const TASK_CONTROL_LABELS = Object.freeze({
    [ACTION_FINALIZE]: 'Wrap up',
    [ACTION_HURRY]: 'Hurry up',
    [ACTION_PAUSE]: 'Pause',
    [ACTION_RESUME]: 'Resume',
    [ACTION_STOP_EARLIER]: 'Stop earlier attempt',
    [ACTION_STOP_NOW]: 'Stop now',
});

// The hard stops: a press is felt, and a stop that is the only offered action asks first.
const STOPS = new Set([ACTION_STOP_NOW, ACTION_STOP_EARLIER]);
const STOP_CONFIRMS = Object.freeze({
    [ACTION_STOP_NOW]: { title: 'Stop this work now?', confirmLabel: TASK_CONTROL_LABELS[ACTION_STOP_NOW], danger: true,
        body: 'It stops at once, with the subagents it started.' },
    [ACTION_STOP_EARLIER]: { title: 'Stop the earlier attempt?', confirmLabel: TASK_CONTROL_LABELS[ACTION_STOP_EARLIER],
        danger: true, body: 'What still runs of the earlier attempt stops at once; the Continue itself keeps going.' },
});

// A Stop of a work that also holds an accepted start whose outcome is unknown (#3428; the work projection's
// `unbound_start` on the Activity trigger): the Stop cannot reach a start no engine run answers. For a subagent found
// running later the sweep asks the engine to cancel it when its starter was cancelled, else it holds again what
// accepted it or is listed with Stop.
const UNBOUND_STOP_BODY = 'Stop is requested at once. It cannot reach a subagent whose start was never confirmed: '
    + 'if that subagent is found running later and still needs stopping, use Stop on its work in Activity.';

function stopConfirm(action, anchor) {
    const copy = STOP_CONFIRMS[action];
    const unbound = action === ACTION_STOP_NOW && anchor.dataset.unboundStart === '1';
    return { ...copy, body: unbound ? UNBOUND_STOP_BODY : copy.body, returnFocus: anchor };
}

/**
 * Whether a queue row's task is the ROOT of its tree — the server's own rule
 * (`task_results.resolve_task_lineage`), so a child never offers the whole-tree
 * Pause the server would refuse (`not_a_root_task`) or aim at its parent.
 * @param {object} task queue row task
 * @param {string} id the row's task id
 */
export function isRootTaskRow(task = {}, id = '') {
    const field = (key) => String(task?.[key] ?? task?.metadata?.[key] ?? '').trim();
    const taskId = String(id || task?.id || '').trim();
    const root = field('root_task_id') || taskId;
    const role = field('delegation_role').toLowerCase();
    const original = field('original_task_id');
    if (!taskId || field('parent_task_id')) return false;
    return root === taskId ? role !== 'subagent'
        : role === 'root' && Boolean(original) && original === field('timeout_retry_from') && original !== taskId;
}

/**
 * The action set for the current card state (pure — node-testable).
 * `wholeTree` is false for a child: its Pause would not name its own tree. `resume` offers Resume in the menu:
 * only where a work's Resume control targets this task and no Resume button of its own stands beside it. `returns`: the
 * paused work goes on by itself, so its tree's Pause is what keeps it still.
 * @param {{cancelPending?: boolean, budgetPaused?: boolean, wholeTree?: boolean, resume?: boolean, returns?: boolean}} [state]
 * @returns {string[]} ordered action ids
 */
export function taskControlActions({ cancelPending = false, budgetPaused = false, wholeTree = true, resume = false, returns = false } = {}) {
    // A pending cancel refuses hurry (HQ1) and a second soft stop is a no-op:
    // the single offered action is the hard escalation of the same intent.
    if (cancelPending) return [ACTION_STOP_NOW];
    // A budget-paused member is not running: nothing to wrap up or hurry.
    // The host-attested pause fact gates the offer; the server re-validates
    // (replay_unsafe and sibling checks answer 409 with the reason).
    if (budgetPaused) return [returns && wholeTree && ACTION_PAUSE, resume && ACTION_RESUME, ACTION_STOP_NOW].filter(Boolean);
    // Pause saves the WHOLE tree until an explicit Resume: new work is fenced,
    // members' own runs get a stop, launched reviewers finish; Stop still ends it.
    return wholeTree ? [ACTION_FINALIZE, ACTION_HURRY, ACTION_PAUSE, ACTION_STOP_NOW]
        : [ACTION_FINALIZE, ACTION_HURRY, ACTION_STOP_NOW];
}

// Retain an uncertain Pause's id for retries; acknowledgement or Resume
// retires it, so a later intentional Pause is a new action.
const pauseRequestIds = new Map();

function pauseRequestId(taskId) {
    const id = String(taskId || '').trim();
    if (!pauseRequestIds.has(id)) {
        const uuid = (globalThis.crypto && typeof globalThis.crypto.randomUUID === 'function')
            ? globalThis.crypto.randomUUID()
            : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
        pauseRequestIds.set(id, `pause-${uuid}`);
    }
    return pauseRequestIds.get(id);
}

// A durable Pause whose queue latch waited on a busy launch lock (202
// `latch_pending`): the SAME id completes it. Bounded; never a new action.
const PAUSE_LATCH_RETRY_MS = [250, 500, 1000, 2000];
const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

/**
 * The shared "Pause" flow: one typed request, a local toast naming the
 * truthful tree state, a typed refusal shown verbatim. Never a chat message.
 * @param {string} taskId
 * @param {{pause?: Function, toast?: Function, wait?: Function}} [deps]
 * @returns {Promise<boolean>} whether the pause was accepted
 */
export async function pauseTaskAction(taskId, { pause = pauseTask, toast = showToast, wait = sleep } = {}) {
    const id = String(taskId || '').trim();
    if (!id || taskControlBusy(id)) return false;
    const release = holdControl(id);
    try {
        const requestId = pauseRequestId(id);
        let ack = await pause(id, requestId);
        if (ack?.ok !== true) throw new Error(tx('Pause acknowledgement is unknown; retry this action.'));
        // From here the fence is durable: a failed completion is never a refusal.
        for (const delay of PAUSE_LATCH_RETRY_MS) {
            if (!ack.latch_pending) break;
            await wait(delay);
            try {
                const next = await pause(id, requestId);
                if (next?.ok === true) ack = next;
            } catch { /* keep the durable acknowledgement and its id */ }
        }
        if (ack.latch_pending) {
            toast('Pausing: new work is stopped. The queue part of this Pause is not confirmed yet; '
                + 'press Pause again to finish the same action.', 'info');
            return true;
        }
        pauseRequestIds.delete(id);
        if (ack.state === 'released') {
            toast('This Pause was already resumed.', 'info');
            return true;
        }
        toast(ack.state === 'paused'
            ? 'Paused: the whole task tree is saved until you resume it.'
            // Owner S1: running work stops at its last saved point (a model answer
            // still awaited is abandoned, not awaited); started reviews finish apart.
            : 'Pausing: new work is stopped; running work stops at its last saved point. '
                + 'Reviews already started finish separately.', 'ok');
        return true;
    } catch (exc) {
        toast(fmt('Pause refused: {reason}', { reason: exc?.message || exc }), 'error');
        return false;
    } finally {
        release();
    }
}

// A held Continue's observed blockers in the owner's words (#1721), from the
// server's census (supervisor/continuation_admission.py). Facts only: a start
// with an unknown outcome is not called running or stoppable, and a kind with no
// sentence yet stays raw (DESIGN §4). The machine record keeps the codes. Each
// sentence is a template plus its values. Resume and Continue use its English inside
// their existing sentences. A surface that owns the displayed wording can opt in to
// translation; task, run, start and tool identifiers are put back locally either way.
// Values the host emits from tool_custody._EFFECT_WORDS plus its host-unconfirmed marker.
const HELD_EFFECT_WORDS = new Set(['started process', 'MCP request', 'task promotion', 'message to a task', 'project placement', 'host operation']);
const HELD_FACTS = {
    running_member: (b) => ['task {id} is still running', { id: b.task_id }],
    dispatchable_member: (b) => ['task {id} is queued to run', { id: b.task_id }],
    process_exit_unconfirmed: () => ['process exit has not been confirmed', {}], // work_stop.resume_outcome
    owned_process: (b) => ['a process of task {id} is still alive', { id: b.task_id }],
    // Mirrors work_stop.model_handoff_words (local_custody_repair.receiver_reason).
    model_handoff: (b) => (b.reason === 'local_call_live'
        ? ['a model answer for task {id} is awaited by a live worker', { id: b.task_id }]
        : b.reason === 'local_completion_unknown'
            ? ['it is unknown whether the model answer receiver of task {id} ended: its worker cannot be proven ended', { id: b.task_id }]
            : ['a model request has no recorded result', {}]),
    // Mirrors work_stop.tool_handoff_words: the server classifies (tool_custody.tool_handoff_reason).
    tool_handoff: (b, render) => {
        const effects = Array.isArray(b.effects) ? b.effects : [];
        const params = { tool: b.tool || render('tool', {}), id: b.task_id };
        const effectParams = () => ({ ...params, effects: effects.length ? effects
            .map(word => HELD_EFFECT_WORDS.has(word) ? render(word, {}) : String(word ?? ''))
            .reduce((left, right) => render('{left} and {right}', { left, right })) : render('outside effect', {}) });
        switch (b.reason) {
        case 'local_call_live':
            return ['the {tool} call of task {id} is in a live worker: still running, or its finished result is not recorded yet', params];
        case 'local_completion_unknown':
            return ['it is unknown whether the {tool} call of task {id} finished: its worker cannot be proven ended', params];
        case 'owner_ended_effect_unknown':
            return ['the {tool} call of task {id} ended with its worker; the outcome of its {effects} is unknown', effectParams()];
        case 'returned_effect_unconfirmed':
            return [effects.length > 1 ? 'the {tool} call of task {id} returned; its {effects} are not confirmed'
                : 'the {tool} call of task {id} returned; its {effects} is not confirmed', effectParams()];
        default:
            return ['a {tool} call of task {id} is held', params];
        }
    },
    merge_operation: (b) => (b.reason === 'merge_effect_unknown'
        ? ['the outcome of a merge request of task {id} is unknown', { id: b.task_id }]
        : b.reason === 'merge_queued' ? ['a merge of task {id} is queued on GitHub', { id: b.task_id }]
            : ['a merge of task {id} is not settled', { id: b.task_id }]),
    workspace_executor: (b) => ['a workspace process of task {id} is not settled', { id: b.task_id }],
    delegated_run: (b) => (b.state === 'running' ? ['delegated run {id} is running', { id: b.run_id }]
        : b.state === 'terminal' ? ['delegated run {id} ended and awaits collection', { id: b.run_id }]
        : b.choice_id ? ['start {start} of task {id} has an unknown outcome', { start: b.invocation_id, id: b.task_id }]
        : b.stop_outcome === 'pending_invocation_unbound'
            ? ['a delegated start has an unknown outcome (no run was recorded)', {}]
            : b.state === 'stop_requested' ? ['delegated run {id}: its stop is requested, not confirmed', { id: b.run_id }]
                : ['delegated run {id}: its outcome is unknown', { id: b.run_id || b.invocation_id }]),
};

// Fill the source wording without reading or adding to the translation memory.
const fillEnglish = (template, params) => String(template).replace(/\{([A-Za-z_][A-Za-z0-9_]*)\}/g,
    (match, name) => (name in params ? String(params[name]) : match));

/** Distinct observed facts, in English unless the caller opts in to the install language; unknown kinds stay raw. */
export function heldWorkFacts(blockers, limit = 3, { localized = false } = {}) {
    const render = localized ? fmt : fillEnglish;
    const facts = [...new Set((Array.isArray(blockers) ? blockers : []).filter((b) => b && typeof b === 'object')
        .map((b) => {
            if (Object.hasOwn(HELD_FACTS, b.kind)) return render(...HELD_FACTS[b.kind](b, render));
            if (/_unreadable$/.test(String(b.kind))) return render('its custody record could not be read', {});
            if (String(b.kind || '').startsWith('late_phase_'))
                return render('its work after the answer is {phase}', { phase: b.kind.slice(11) });
            return String(b.kind || 'unknown');
        }))];
    return facts.length > limit
        ? render('{facts}; and {n} more', { facts: facts.slice(0, limit).join('; '), n: facts.length - limit })
        : facts.join('; ');
}

// The damaged saved records an accepted Continue or Resume did not wait for (`membership_gaps`: the census
// tied them to no task; at most 20 named, all counted). The Pause row says the same fact in the transcript
// (ouroboros/pause_notices.py). Named, never called another task's; whether they belong here is unknown.
const GAP_WORDS = {
    continue: ['Continue did not wait for {n} saved task record that could not be read and that nothing ties to '
        + 'this task ({names}); whether it belongs here is unknown.', 'Continue did not wait for {n} saved task '
        + 'records that could not be read and that nothing ties to this task ({names}); whether they belong here is unknown.'],
    resume: ['The Pause did not wait for {n} saved task record that could not be read and that nothing ties to '
        + 'this task ({names}); whether it belongs here is unknown.', 'The Pause did not wait for {n} saved task '
        + 'records that could not be read and that nothing ties to this task ({names}); whether they belong here is unknown.'],
};

/** @returns {string} the gap an accepted `action` ('continue' | 'resume') answered with, '' without one */
export function membershipGapWords(gaps, action) {
    const count = gaps?.count;
    if (!Number.isInteger(count) || count <= 0 || !GAP_WORDS[action]) return '';
    const names = (Array.isArray(gaps.rows) ? gaps.rows : []).map((row) => String(row?.task_id || '')).filter(Boolean);
    return fmt(GAP_WORDS[action][count === 1 ? 0 : 1],
        { n: count, names: [...names, ...(count > names.length ? ['…'] : [])].join(', ') });
}

/** A warning beside the action's own toast, kept until dismissed: a Continue's gap, or one found after the Pause
 *  row, has no other on-screen home (docs/DESIGN.md: a warning whose line is its only home stays). */
export function announceMembershipGap(gaps, action, toast = showToast) {
    const words = membershipGapWords(gaps, action);
    if (words) toast(words, 'warn', { ttl: 0, dismissLabel: 'Dismiss notice', translate: false });
    return words;
}

const KEPT_PAUSED = Symbol('kept_paused');

// Every holder is a held call whose outcome is unknown (the server lists their ids): the owner may go on
// without their results. They are never run again; the task records the decision (local_custody_repair).
async function resumeWithoutUnknown(id, refusal, { resume, askOwner }) {
    const named = refusal?.body?.acceptable_unknown;
    if (!Array.isArray(named) || !named.length) throw refusal;
    const blockers = refusal.body.blockers || [];
    const starts = blockers.some((b) => b.kind === 'delegated_run' && b.choice_id);
    // `read_only`: custody proved each earlier request read-only; whether it started is still unknown.
    const readOnly = starts && blockers.every((b) => !(b.kind === 'delegated_run' && b.choice_id) || b.read_only === true);
    const one = named.length === 1;  // one decision in all: said in the singular, whatever it names
    const compose = () => ({
        body: starts ? [fmt(one ? 'Resume the saved task {id} without waiting for the listed result?'
            : 'Resume the saved task {id} without waiting for the listed results?', { id }),
            tx(!readOnly ? 'The delegated work may still be running, changing files or spending money.' : one
                ? 'The earlier request was read-only, without permission to change files; its work may still be running or spending money.'
                : 'The earlier requests were read-only, without permission to change files; their work may still be running or spending money.'),
            tx(one ? 'Resuming will not send this request again.' : 'Resuming will not send these requests again.'),
            tx('Your decision is recorded in the task history.')].join(' ')
            : fmt(one ? 'Held work: {facts}. If you resume, this call is never run again, whatever it changed outside stays as it is, and your decision is recorded on the task.'
                : 'Held work: {facts}. If you resume, these calls are never run again, whatever they changed outside stays as it is, and your decision is recorded on the task.',
                { facts: heldWorkFacts(blockers, Infinity, { localized: true }) }),
        details: { open: true, summary: one ? 'Inspect the request' : 'Inspect all {n} requests',
            summaryParams: one ? null : { n: named.length },
            rows: blockers.map((b) => ({ label: fmt('Task {id}', { id: b.task_id }), authored: true,
                value: b.kind === 'delegated_run' && b.choice_id ? fmt('Start request {id}', { id: b.invocation_id })
                    : `${heldWorkFacts([b], 3, { localized: true })} (${b.operation_id || b.attempt_id || b.receipt_id})` })) },
        confirmLabel: tx('Resume anyway'),
    });
    const confirmed = await askOwner({ title: one ? 'Resume without this result?' : 'Resume without these results?',
        ...compose(), composed: true, recompose: () => withPassiveLookups(compose) });
    return confirmed ? resume(id, { accept_unknown: named, reason: starts
        ? `The owner accepted that the listed ${one ? 'start' : 'starts'} may still be working or spending money.`
        : `The owner resumed without ${one ? 'this result' : 'these results'}.` })
        : KEPT_PAUSED;
}

/** An accepted Resume in the words every Resume door says it with: a press's toast, a Panic selection's row. */
export function resumeAcceptedWords(ack) {
    // An answered root's late work (D10) continues in place; its answer stays delivered. A Continue whose earlier
    // attempt's work still runs waits for it, as its Continue did: it starts by itself once that work settles.
    // A Project hold the Resume did not lift is said whole, as the server words it (`work_stop.resume_outcome`):
    // its label and what follows from it, never "returns" and never a start promised after one check. With both, each
    // obstacle is said and no start is promised once the earlier work settles: the hold still keeps it.
    const hold = ack?.project_admission_hold;
    const held = typeof hold?.explanation === 'string' && hold.explanation ? hold.explanation
        : typeof hold?.label === 'string' && hold.label ? `${hold.label}.` : '';
    const earlier = ack?.held ? heldWorkFacts(ack.blockers, 3, { localized: true }) || tx('earlier work is not proven settled') : '';
    const words = ack?.held && held ? fmt("Resume accepted. It waits for the earlier attempt's work: {earlier}. {hold}", { earlier, hold: held })
        : ack?.held ? fmt("Resume accepted; it starts by itself when the earlier attempt's work finishes: {earlier}.", { earlier })
        : held ? fmt('Resume accepted. {hold}', { hold: held })
        : ack?.tree_only ? tx('Resumed. Ouroboros or you choose which subagents continue.')
        : ack?.late_phase ? tx('Resuming: the work left after the delivered answer continues.')
        : tx('Resuming: the task returns to the queue.');
    // A consciousness wake held at its daily share goes on with the room this Resume gave it (`consciousness_resume`),
    // and the total budget or the month's, whichever rules, may leave less of it now (`available_now_usd`).
    const more = ack?.consciousness_resume?.additional_usd;
    if (typeof more !== 'number' || !Number.isFinite(more) || more < 0) return words;
    const now = ack.consciousness_resume.available_now_usd;
    const amount = formatUsd(more);
    const allowance = more === 0 ? tx('The consciousness allowance gives it nothing more, so it may pause again.')
        : typeof now === 'number' && now >= 0 && now < more ? fmt('It may spend up to {amount} more of the consciousness allowance; {available} of it is available now under the spending limit.', { amount, available: now > 0 ? formatUsd(now) : tx('none') })
            : fmt('It may spend up to {amount} more of the consciousness allowance.', { amount });
    return `${words} ${allowance}`;
}

/** A refused Resume: the server names it (replay_unsafe, fence missing, not budget-paused, a wake's money refusals:
 *  `work_stop.resume_outcome`, the one owner of those words), said verbatim instead of a generic failure, and a held
 *  Continue's observed blockers as facts (#1721). */
export function resumeRefusalWords(exc) {
    const { blockers, action, error, message, project_admission_hold: hold } = exc?.body || {};
    const facts = heldWorkFacts(blockers, 3, { localized: true });
    if (facts) return fmt(action === 'wait_or_stop_the_previous_work'
        ? 'Resume refused: {facts}. Wait for that work or stop it.' : 'Resume refused: {facts}.', { facts });
    // Resume's typed error envelope supplies the host sentence. Free-form messages and project-hold detail stay literal.
    if (message) return (typeof error === 'string' && error && !hold ? sentence(message) : null) || message;
    return fmt('Resume refused: {reason}', { reason: exc?.message || exc });
}

/**
 * A Resume whose requests another door sends itself (the Panic selection, panic_recovery.js): from `run`'s start
 * until `settle` (the read that reconciles its answers) has settled, its tasks are pending to every Resume door, as
 * a press of `resumeTaskAction` keeps its own (`resumePending`). Each task's request lease (`taskControlBusy`, which a
 * menu's Stop reads) ends with its own answer: `run` is handed `answered(taskId)` to say so, so another task's slow
 * answer never holds that Stop. Never sends anything itself.
 */
export async function holdResumes(taskIds, run, settle = null) {
    const ids = [...new Set((taskIds || []).map((id) => String(id || '').trim()).filter(Boolean))];
    const leases = new Map(ids.map((id) => [id, holdControl(id)]));
    const answered = (taskId) => {
        const id = String(taskId || '').trim();
        const release = leases.get(id);
        if (!release) return;
        leases.delete(id);
        resumeReads.add(id);  // pending to every Resume door before its lease ends: no moment between the two
        release();
    };
    try { return await run(answered); }
    finally {
        ids.forEach(answered);
        try { await settle?.(); } finally { ids.forEach((id) => resumeReads.delete(id)); }
    }
}

/**
 * The Resume press, the one owner of its request. The task is PENDING from the press until the answer is known and
 * the read that reconciles it (`settle`, the door's own re-read of `/api/state`) has settled, applied or failed.
 * `resumePending` says so to every Resume door, so a census read before the answer (still naming the task resumable)
 * lends no second press, repaint or focus the leave to send again. The request lease covers only the answer
 * (`taskControlBusy`, which a menu reads): through the reconciling read a menu stays enabled and its Stop stays
 * available. Whatever the answer (a refusal, an unknown acknowledgement, a network failure, a declined "Resume
 * anyway") the pending ends when that read does, never before it and never without it: its own lifetime bounds it
 * (`readState`), and a closed socket retires it. A second press of the same task while pending sends nothing.
 */
export async function resumeTaskAction(taskId, { resume = resumeTask, toast = showToast, askOwner = openConfirmDialog,
    settle = null } = {}) {
    const id = String(taskId || '').trim();
    if (!id || resumePending(id)) return;
    const release = holdControl(id);
    try {
        const ack = await resume(id).catch((refusal) => resumeWithoutUnknown(id, refusal, { resume, askOwner }));
        if (ack === KEPT_PAUSED) return;
        if (ack?.ok !== true) throw new Error('Resume acknowledgement is unknown; retry this action.');
        pauseRequestIds.delete(id);
        toast(resumeAcceptedWords(ack), 'info', { translate: false });
        announceMembershipGap(ack.membership_gaps, 'resume', toast);  // read from the Pause's current record
    } catch (exc) {
        // Handled here, never rethrown: the menu callback is fire-and-forget.
        // A marked 503 is the supervisor's own refusal of this attempt (#3891): said in its words, as a 409.
        // An unmarked 503, another 5xx or a lost answer proves neither refusal nor cause: an answer may have
        // arrived without settling the outcome, so it stays unknown — never a refusal, never retried.
        const status = Number(exc?.status);
        const refused = (status >= 400 && status < 500) || (status === 503 && exc?.body?.resume_refused === true);
        toast(refused ? resumeRefusalWords(exc)
            : tx('The Resume outcome is unknown; read the task.'),
            refused ? 'error' : 'muted', { translate: false });
    } finally {
        release();
        resumeReads.add(id);
        try { await settle?.(); } finally { resumeReads.delete(id); }
    }
}

/**
 * Map a stop action to the wire stop_policy (empty = not a stop action).
 * @param {string} action
 * @returns {string}
 */
export function stopPolicyFor(action) {
    if (action === ACTION_FINALIZE) return 'finalize_then_cancel';
    if (action === ACTION_STOP_NOW) return 'immediate';
    return '';
}

// Stable per-task hurry request id (HQ1): a retry of the SAME click reuses the
// id so the endpoint acknowledges idempotently instead of minting a second
// typed control. Page-session scoped — a reload is a new owner intent.
const hurryRequestIds = new Map();

export function hurryRequestId(taskId) {
    const id = String(taskId || '').trim();
    if (!hurryRequestIds.has(id)) {
        const uuid = (globalThis.crypto && typeof globalThis.crypto.randomUUID === 'function')
            ? globalThis.crypto.randomUUID()
            : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
        hurryRequestIds.set(id, `hurry-${uuid}`);
    }
    return hurryRequestIds.get(id);
}

// One action in flight per task: the menu disables items while a request is awaiting its answer, so a double click
// cannot race two controls. Each pending control is a lease its own operation gives back, and only that one — two
// Stops of the same task end separately, and none frees a Resume's reconciling read (`resumeReads`). This map is
// the ONE pending fact a menu reads: every door (a button's press and repaint, a focus landing, a menu opened later)
// reads `taskControlBusy`, a Resume door `resumePending`; none keeps its own mark.
const inFlight = new Map();

function holdControl(taskId) {
    const id = String(taskId || '').trim();
    inFlight.set(id, (inFlight.get(id) || 0) + 1);
    return () => {
        const left = (inFlight.get(id) || 1) - 1;
        if (left > 0) inFlight.set(id, left); else inFlight.delete(id);
    };
}

export function taskControlBusy(taskId) {
    return Boolean(inFlight.get(String(taskId || '').trim()));
}

/**
 * Submit the typed task-local hurry control (HQ1): body carries ONLY the
 * stable request_id — no text field exists and no chat message is created
 * anywhere on this path. Resolves with the acknowledgement (duplicate=true is
 * the idempotent success shape); a typed refusal rejects.
 * @param {string} taskId
 * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::TaskHurryResponse`.
 */
export async function requestHurry(taskId) {
    const id = String(taskId || '').trim();
    const release = holdControl(id);
    try {
        return await hurryTask(id, hurryRequestId(id));
    } finally {
        release();
    }
}

/**
 * The COMPLETE "Hurry up" flow both surfaces share (HQ1): submit the typed
 * control, acknowledge via LOCAL toast only — success, idempotent duplicate,
 * an unconfirmed acknowledgement, or a typed refusal (e.g. a pending cancel). Never a chat message.
 * @param {string} taskId
 * @returns {Promise<boolean>} whether the control was accepted
 */
export async function hurryTaskAction(taskId, { toast = showToast } = {}) {
    try {
        const ack = await requestHurry(taskId);
        if (ack?.ok !== true) throw new Error('Hurry acknowledgement missing');
        toast(ack?.duplicate
            ? 'Hurry up: already accepted for this task.'
            : 'Hurry up: accepted — the task will speed up at the next boundary.', 'ok');
        return true;
    } catch (exc) {
        const status = Number(exc?.status);
        if ((status >= 400 && status < 500) || exc?.body?.reason_code === 'hurry_admission_failed') {
            toast(fmt('Hurry up: refused — {reason}', { reason: exc?.message || exc }), 'error');
        } else {
            toast('Hurry up was not confirmed. Choose Hurry up again to retry the same request.', 'warning');
        }
        return false;
    }
}

/**
 * Submit a stop action ({@link ACTION_FINALIZE} or {@link ACTION_STOP_NOW}).
 * Both surfaces cancel the task AND its live subtree (v6.82 semantics kept).
 * @param {string} taskId
 * @param {string} action
 * @returns {Promise<Object>} — Python contract: `ouroboros/gateway/contracts.py::TaskCancelResponse`.
 */
const pendingStopActions = new Map();

export async function requestStop(taskId, action) {
    const id = String(taskId || '').trim();
    const key = JSON.stringify([id, action]);
    // A lost response keeps this page-session action retryable. A confirmed
    // response retires it; a later click is a genuinely new Stop. Hardening a
    // soft Stop is a distinct action, even while the soft response is unknown.
    if (!pendingStopActions.has(key)) {
        const uuid = globalThis.crypto?.randomUUID?.()
            || `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
        pendingStopActions.set(key, `stop-${uuid}`);
    }
    const release = holdControl(id);
    try {
        const result = await cancelTask(id, { cascade: true, stopPolicy: stopPolicyFor(action),
            stopActionId: pendingStopActions.get(key) });
        if (result?.ok !== true) throw new Error(tx('Stop acknowledgement is unknown; retry this action.'));
        pendingStopActions.delete(key);
        return result;
    } finally {
        release();
    }
}

/**
 * One owner Stop over a work's targets, in the server's order (a held Continue before its earlier attempt): each
 * target goes through the existing cascade door (`stopOne`, a card's own path where the caller has one) and the
 * owner hears one combined result. A target that already ended (404) is settled, not a failure.
 * @returns {Promise<boolean>} whether every target accepted its Stop
 */
export async function requestStopAll(targets, action, { stopOne = requestStop, toast = showToast } = {}) {
    const ids = [...new Set((Array.isArray(targets) ? targets : []).map((id) => String(id || '').trim()).filter(Boolean))];
    const failed = [];
    for (const id of ids) {
        try { await stopOne(id, action); } catch (exc) {
            if (exc?.status !== 404) failed.push(exc?.message || String(exc));
        }
    }
    if (failed.length) {
        toast(fmt(failed.length === ids.length ? 'Stop failed: {reason}' : 'Stop failed for {failed} of {total} parts of this work: {reason}',
            { failed: failed.length, total: ids.length, reason: failed[0] }), 'error');
    }
    return !failed.length;
}

// ---------------------------------------------------------------------------
// Dropdown DOM (shared by Chat live cards and the Activity tab)
// ---------------------------------------------------------------------------

let openMenu = null;
let openTrigger = null;
let stopMenuWatcher = null;
let refitMenu = null;
let focusReturnTimer = null;
let disposeMenuFade = null;

const MENU_MARGIN = 8;
const MENU_GAP = 4;

function positionTaskControlMenu(anchor, menu, body) {
    if (!anchor?.isConnected || !menu?.isConnected) {
        closeTaskControlMenu();
        return false;
    }

    const anchorRect = anchor.getBoundingClientRect();
    if (anchorRect.width <= 0 || anchorRect.height <= 0) {
        closeTaskControlMenu();
        return false;
    }

    const menuRect = menu.getBoundingClientRect();
    const chrome = Math.max(0, menuRect.height - body.clientHeight);
    const naturalHeight = body.scrollHeight + chrome;
    const spaceAbove = Math.max(0, anchorRect.top - MENU_GAP - MENU_MARGIN);
    const spaceBelow = Math.max(
        0,
        window.innerHeight - MENU_MARGIN - anchorRect.bottom - MENU_GAP,
    );
    const openUpwards = spaceBelow < naturalHeight && spaceAbove > spaceBelow;
    const availableHeight = openUpwards ? spaceAbove : spaceBelow;
    const effectiveHeight = Math.min(naturalHeight, availableHeight);
    const top = openUpwards
        ? Math.max(MENU_MARGIN, anchorRect.top - MENU_GAP - effectiveHeight)
        : anchorRect.bottom + MENU_GAP;
    const left = Math.max(MENU_MARGIN, Math.min(anchorRect.right - menuRect.width,
        window.innerWidth - menuRect.width - MENU_MARGIN));

    menu.style.setProperty('--tcm-top', `${Math.round(top)}px`);
    menu.style.setProperty('--tcm-left', `${Math.round(left)}px`);
    menu.style.setProperty('--tcm-max-height', `${Math.floor(availableHeight)}px`);
    return true;
}

function watchTaskControlMenu(anchor, menu, body) {
    const isCurrentMenu = () => openMenu === menu && openTrigger === anchor;
    let openedAt = anchor.getBoundingClientRect();
    let moveFrame = 0;
    const sameBox = (now, was) => ['top', 'right', 'bottom', 'left'].every(edge => Math.abs(now[edge] - was[edge]) < 0.5);
    const unmoved = () => anchor.isConnected && sameBox(anchor.getBoundingClientRect(), openedAt);
    // Follow a repainted anchor without absorbing a scroll whose frame is still due. During a primary press
    // and its click, hold both placement and words: a longer label can move the next item inside a fixed menu.
    let pressId = null, heldPlace = false, heldWords = false, releaseTimer = 0, pressedBoxes = null;
    const place = () => {
        const focused = body.contains(document.activeElement) ? document.activeElement : null;
        const box = focused && body.getBoundingClientRect(), at = focused?.getBoundingClientRect();
        const seen = Boolean(focused) && at.top >= box.top && at.bottom <= box.bottom;
        const before = body.clientHeight;
        if (positionTaskControlMenu(anchor, menu, body) && seen && body.clientHeight < before) revealPastFade(body, focused);
    };
    refitMenu = () => {
        if (!isCurrentMenu() || moveFrame || unmoved()) return;
        openedAt = anchor.getBoundingClientRect();
        if (pressId !== null || releaseTimer) heldPlace = true; else place();
    };
    const onPress = (event) => {
        // Its padding and a disabled item too: a finger's tap is clicked on whatever lies under it once recognised.
        if (!event.isPrimary || event.button !== 0) return;
        window.clearTimeout(releaseTimer);  // a newer press holds the place an earlier release would have moved
        releaseTimer = 0;
        pressId = event.pointerId;
        pressedBoxes = Array.from(body.children, item => [item, item.getBoundingClientRect()]);
    };
    const settle = (delay = 0) => {
        pressId = null;
        window.clearTimeout(releaseTimer);
        releaseTimer = window.setTimeout(() => {
            releaseTimer = 0;
            if (!isCurrentMenu()) return;
            if (heldWords) resay(); else if (heldPlace) place();
            heldPlace = false;
        }, delay);
    };
    // A mouse clicks in the release task. A tap can hit-test in a later task; keep the menu still for that click.
    // A long press or a disabled item may send no click at all. The fallback only repositions, never activates.
    const onRelease = (event) => {
        if (pressId === null || event.pointerId !== pressId) return;
        settle(event.type === 'pointercancel' || event.pointerType === 'mouse' ? 0 : 600);
    };
    const onEnd = (event) => {
        if (event.type === 'click') {
            if (!menu.contains(event.target)) return;
            // A delayed tap is safe only while the actual item boxes still match the press. Keyboard activation
            // and native tap adjustment in a still menu do not need a new gesture.
            if (event.detail && pressedBoxes?.some(([item, was]) => !sameBox(item.getBoundingClientRect(), was))) event.stopPropagation();
        }
        if (pressId !== null || releaseTimer) settle();
        pressedBoxes = null;
    };
    menu.addEventListener('pointerdown', onPress);
    document.addEventListener('pointerup', onRelease, true);
    document.addEventListener('pointercancel', onRelease, true);
    document.addEventListener('click', onEnd, true);  // don't make the portal's padding itself a tap target
    window.addEventListener('blur', onEnd);
    const closeForViewportChange = (event) => {
        // A height-clamped portal is its own scrollport. Scrolling it does not
        // move the trigger, so keep it open; ancestor/page scroll may move it.
        if (event.type === 'scroll' && (event.target === menu || (event.target?.nodeType === 1 && menu.contains(event.target)))) return;
        // Nor does a scroller that does not hold the trigger: the chat feed re-anchoring behind a floating list
        // (a late history page, a refit) cannot have moved it.
        if (event.type === 'scroll' && event.target?.nodeType === 1 && !event.target.contains(anchor)) return;
        // A late card fact can grow the feed while its reading-place keeper compensates the scroll. The menu
        // is still anchored at the same point; a deferred feed scroll from before opening is harmless too.
        // That is measured on the scroll's frame, once: laid out inside a scroller's scroll event, the page can lose
        // WebKit's scroll anchoring for that scroller. The document keeps its page-level dismissal.
        if (event.type === 'scroll' && event.target?.nodeType === 1) {
            moveFrame ||= requestAnimationFrame(() => {
                moveFrame = 0;
                if (unmoved()) return;
                if (isCurrentMenu()) closeTaskControlMenu();
            });
            return;
        }
        if (isCurrentMenu()) closeTaskControlMenu();
    };
    document.addEventListener('scroll', closeForViewportChange, true);
    window.addEventListener('resize', closeForViewportChange);
    const resay = () => {
        if (pressId !== null || releaseTimer) { heldWords = true; return; }
        heldWords = false;
        for (const item of body.querySelectorAll('[data-task-control]')) {
            const words = tx(TASK_CONTROL_LABELS[item.dataset.taskControl], '', { passive: true });
            if (item.textContent !== words) item.textContent = words;
        }
        place();
    };
    window.addEventListener('ouro:language-changed', resay);

    const observer = new IntersectionObserver((entries) => {
        if (!isCurrentMenu()) return;
        const entry = entries.find((candidate) => candidate.target === anchor);
        if (!anchor.isConnected || (entry && !entry.isIntersecting)) {
            closeTaskControlMenu();
        }
    }, { threshold: 0 });
    observer.observe(anchor);

    return () => {
        refitMenu = null;
        if (releaseTimer) window.clearTimeout(releaseTimer);
        menu.removeEventListener('pointerdown', onPress);
        document.removeEventListener('pointerup', onRelease, true);
        document.removeEventListener('pointercancel', onRelease, true);
        document.removeEventListener('click', onEnd, true);
        window.removeEventListener('blur', onEnd);
        if (moveFrame && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(moveFrame);
        observer.takeRecords();
        observer.disconnect();
        document.removeEventListener('scroll', closeForViewportChange, true);
        window.removeEventListener('resize', closeForViewportChange);
        window.removeEventListener('ouro:language-changed', resay);
    };
}

/** After a repaint inside `within` settles (its rows and the status lines above them): an open menu whose trigger
 *  the repaint moved is placed beside it again, once any press on the menu is released. The trigger is measured in
 *  the words the overlay shows there (`translateNow`), never in the English the repaint wrote, which the overlay
 *  rewrites, and re-wraps, a frame later. Nothing is translated or measured unless the open trigger is inside
 *  `within`, the menu moves only if its trigger did, and a trigger the repaint dropped (no longer inside) is left to
 *  its observer, so one view's repaint never touches another view's menu. */
export function refitTaskControlMenu(within) {
    if (!openTrigger || !within?.contains?.(openTrigger)) return;
    translateNow(within);
    refitMenu?.();
}

function clearPendingFocusReturn() {
    if (focusReturnTimer !== null) window.clearTimeout(focusReturnTimer);
    focusReturnTimer = null;
}

function finishOutsidePointerFocusReturn(trigger) {
    clearPendingFocusReturn();
    focusReturnTimer = window.setTimeout(() => {
        focusReturnTimer = null;
        if (!openMenu && trigger?.isConnected) restoreFocusWithoutReveal(trigger);
    }, 0);
}

export function closeTaskControlMenu({ returnFocus = false } = {}) {
    clearPendingFocusReturn();
    const menu = openMenu;
    const trigger = openTrigger;
    const restoreFocus = menu && (returnFocus || menu.contains(document.activeElement));
    const stopWatching = stopMenuWatcher;
    stopMenuWatcher = null;
    stopWatching?.();
    disposeMenuFade?.();
    disposeMenuFade = null;
    menu?.remove();
    openMenu = null;
    trigger?.setAttribute?.('aria-expanded', 'false');
    openTrigger = null;
    document.removeEventListener('pointerdown', onOutsidePointer, true);
    document.removeEventListener('keydown', onMenuKeydown, true);
    if (restoreFocus && trigger?.isConnected) restoreFocusWithoutReveal(trigger);
}

function onOutsidePointer(event) {
    if (!openMenu || openMenu.contains(event.target)) return;
    const trigger = openTrigger;
    const restoreFocus = openMenu.contains(document.activeElement);
    closeTaskControlMenu();
    // The pointerdown default focuses the clicked element after capture-phase
    // listeners run. Restore once more in the next task without cancelling the
    // outside element's click; a successor task menu cancels this stale timer.
    if (restoreFocus && trigger?.isConnected) finishOutsidePointerFocusReturn(trigger);
}

function onMenuKeydown(event) {
    // Dismiss = continue the run (Q2: the dismiss affordance replaced the old
    // explicit "keep running" item).
    if (event.key === 'Escape') {
        event.preventDefault();
        closeTaskControlMenu();
    }
}

/**
 * Open the three-action dropdown in a viewport-level portal anchored to `anchor`.
 * Dismissing (outside click / Escape) continues the run. Selecting an item
 * closes the menu and invokes `onAction(actionId)`. `actions` (a work's controls,
 * work_status.js) replaces the card-state set; `pauseTarget` names Pause's task
 * when the anchor does not; `afterAction` runs once an item's effect settled; `note` is a line under the items.
 * On a trigger marked `data-task-control-direct` a single offered action opens no menu: it runs at once, a stop
 * after `askConfirm` (the shared dialog) says yes.
 * @param {HTMLElement} anchor trigger element
 * @param {{cancelPending?: boolean, budgetPaused?: boolean, wholeTree?: boolean, resume?: boolean, returns?: boolean, busy?: boolean,
 *     actions?: string[], pauseTarget?: string, canAct?: (action: string) => boolean,
 *     onAction: (action: string) => void, afterAction?: (action: string) => void,
 *     askConfirm?: (dialog: object) => Promise<boolean>}} opts
 */
export function openTaskControlMenu(anchor, {
    cancelPending = false, budgetPaused = false, wholeTree = true, resume = false, returns = false, busy = false, canAct = () => true, onAction,
    actions = null, pauseTarget = '', afterAction = null, askConfirm = openConfirmDialog, note = '',
} = {}) {
    closeTaskControlMenu();
    if (!anchor?.isConnected || !document.body) return null;
    const offered = actions || taskControlActions({ cancelPending, budgetPaused, wholeTree, resume, returns });
    const run = (action) => {
        // A portal can outlive the facts that offered it. Its owner rechecks before EVERY effect,
        // including Pause, which dispatches here rather than through onAction.
        if (!canAct(action)) return;
        if (STOPS.has(action)) haptic('stop');  // a decisive press, felt
        // Both surfaces' anchors name their task (Activity row `data-id`,
        // chat card root `data-task-id`), so Pause needs no per-surface hook.
        const effect = action === ACTION_PAUSE
            ? pauseTaskAction(pauseTarget || anchor.dataset?.id || anchor.closest?.('[data-task-id]')?.dataset?.taskId || '')
            : onAction?.(action);
        if (afterAction) Promise.resolve(effect).then(() => afterAction(action), () => afterAction(action));
    };
    // A trigger that names its one offered action (`data-task-control-direct`, its label from taskControlTriggerLabel)
    // is that action: a press does it, a stop after the shared confirmation, so an accidental click still never
    // hard-stops. A menu of one item would be that confirmation in disguise, behind an ellipsis that promises a
    // choice. A trigger that always says `Stop…` keeps its menu: its label and its press change together.
    if (offered.length === 1 && anchor.dataset?.taskControlDirect === '1') {
        const [action] = offered;
        if (!busy) Promise.resolve(STOPS.has(action) ? askConfirm(stopConfirm(action, anchor)) : true).then((ok) => { if (ok) run(action); });
        return null;
    }
    // A11y: the trigger owns a popup menu; expanded tracks the open state.
    anchor.setAttribute('aria-haspopup', 'menu');
    anchor.setAttribute('aria-expanded', 'true');
    const menu = document.createElement('div');
    menu.className = 'task-control-menu';
    menu.setAttribute('role', 'menu');
    const body = popupScrollBody(menu);
    for (const action of offered) {
        const item = document.createElement('button');
        item.type = 'button';
        item.className = `task-control-item${action === ACTION_STOP_NOW ? ' danger' : ''}`;
        item.dataset.taskControl = action;
        item.setAttribute('role', 'menuitem');
        item.textContent = tx(TASK_CONTROL_LABELS[action]);
        if (busy) item.disabled = true;
        item.addEventListener('click', (event) => {
            event.stopPropagation();
            // WebKit needn't give a pressed button focus. The action still hands this menu's focus back.
            closeTaskControlMenu({ returnFocus: true });
            run(action);
        });
        body.appendChild(item);
    }
    if (note) {
        body.appendChild(Object.assign(document.createElement('p'), { id: 'task-control-note', className: 'ui-menu-note', textContent: tx(note) }));
        menu.setAttribute('aria-describedby', 'task-control-note');
    }
    document.body.appendChild(menu);
    openMenu = menu;
    openTrigger = anchor;
    stopMenuWatcher = watchTaskControlMenu(anchor, menu, body);
    if (!positionTaskControlMenu(anchor, menu, body)) return null;
    // A height-clamped menu scrolls its own items; the cue follows them (the portal is its own scrollport).
    disposeMenuFade = bindScrollFade(body);
    // A11y: keyboard users land on the first actionable item on open.
    menu.querySelector('button:not(:disabled)')?.focus?.();
    document.addEventListener('pointerdown', onOutsidePointer, true);
    document.addEventListener('keydown', onMenuKeydown, true);
    return menu;
}

/**
 * The shared controls of one exact task that no work row speaks for (a card the work projection does not list):
 * the same request owners, never Resume (only a work's Resume control offers it). `stop` is the caller's own stop
 * path (a card keeps its optimistic chip); the Pause item reads its target from the anchor.
 */
export function openTaskControls(anchor, taskId, { activity = null, cancelPending = false, actions = null, canAct, afterAction, stop }) {
    const id = String(taskId || '').trim();
    return openTaskControlMenu(anchor, {
        actions,
        cancelPending,
        budgetPaused: activity?.phase === 'budget_paused',
        busy: taskControlBusy(id),
        canAct,
        afterAction,
        onAction: (action) => (action === ACTION_HURRY ? hurryTaskAction(id) : stop(action)),
    });
}

// The trigger's label while it opens a menu of choices. The pending-cancel state changes the OFFERED actions
// (escalation only); on a trigger that names its single action that action is the trigger itself and a stop asks
// first (openTaskControlMenu).
export const TASK_CONTROL_TRIGGER_LABEL = 'Stop…';
/** On a helper's own card, where the task's `Stop…` is another button. */
export const helperStopLabel = () => tr('task.control.stop_one', 'Stop this one…');

/** What a direct trigger (`data-task-control-direct="1"`) says for the actions it will offer: the one action's own
 *  name, else the menu's `Stop…`. */
export function taskControlTriggerLabel(actions) {
    return actions?.length === 1 ? TASK_CONTROL_LABELS[actions[0]] : TASK_CONTROL_TRIGGER_LABEL;
}
