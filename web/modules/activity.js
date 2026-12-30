// Activity: scheduled, running and queued work, background consciousness and services kept running.
// Controls use existing APIs; each schedule button names its audited action.

import { fetchJson, isStoreMigrating, readStateJson, withinRequestLifetime } from './api_client.js';
import { setInlineStatus } from './ui_helpers.js';
import { bindOptionPress } from './ui_interactions.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { failureValue } from './harness_presentation.js';
import { fmt, tr, translateNow } from './i18n.js';
import { isShown } from './layout.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { taskCancelPending } from './log_events.js';
import { waitingModel } from './project_activity.js';
import {
    confirmedHelperAttemptInQueue, confirmedPausedHelperAttempt, deadlineExpiredState, indexCloseOffers, indexDeadlineExpired,
    lineReason, memberState, openWorkControls, reasonText, resumeTargets, returnsOn, shownOutcome, workCloseOffer, workControls, workLine, workMenuActions,
    workMenuTargetGuard, workOfEpisode, workRowView,
} from './work_status.js';
import { censusTaskFacts, censusTaskPhase, paintTaskPhase } from './task_phase_chip.js';
import {
    ACTION_HURRY, ACTION_RESUME, ACTION_STOP_NOW, closeExpiredAction, closeExpiredOffer, deadlineExpiredWord,
    heldWorkFacts, hurryTaskAction, isRootTaskRow, openTaskControlMenu, refitTaskControlMenu, requestStop, resumeTaskAction,
    taskControlActions, taskControlBusy, taskControlTriggerLabel,
} from './task_control_menu.js';
import { markView, statusMarkHtml } from './status_mark.js';
import { openTaskReference, taskReferenceHtml } from './task_reference.js';
import { whenLabel } from './storage_format.js';
import { showToast } from './toast.js';
import { activityConsciousnessHtml } from './consciousness_status.js';
import { turnConsciousness } from './consciousness_switch.js';
import { waitForConsciousnessPosition } from './consciousness_api.js';
import { continuedRunName as runName, verifiedRunTitle } from './task_episodes.js';
import { patchMarkupRows } from './kept_rows.js';
import { elapsedWords, queueClockWords, scheduleInstantHtml, scheduleTiming } from './activity_clock.js';
import { isWatch, watchRow } from './activity_watch.js';
import { nextRevisionOrder } from './chat_timeline_order.js';
import { mayOmitWorks, whileWorking } from './state_snapshots.js';

const esc = escapeHtml;
const getJson = (url) => fetchJson(url, { cache: 'no-store' });
// This view renders only the queue; queue_only skips the whole task-results scan server-side (v6.9x P2).
const readQueue = () => withinRequestLifetime((signal) => fetchJson('/api/tasks?queue_only=1', { cache: 'no-store', signal }));
const said = (text) => `<span data-i18n-skip>${esc(text)}</span>`;  // words a row already says in the owner's language
const asWritten = (value) => `<span data-i18n-authored>${esc(value)}</span>`;  // a name, a reason, an address: never words of the page

// Census phases that only say the task is still active.
const ACTIVE_PHASES = new Set(['working', 'thinking', 'finalizing']);

// A row's OWN census facts (its activity_id, never its root's: a child must not borrow a
// parent's result) as the shared chip reads them. Activity shows no model-call telemetry, so
// `model_activity` never reaches it.
function ownCensusView(activity, withHold = true) {
    const { model_activity: _telemetry, ...own } = activity;
    if (!withHold) delete own.project_admission_hold;  // the queue line already names it
    return { own, view: censusTaskPhase(own, null, true, waitingModel(own)) };
}
// Those words in one line: the chip's word, then the quieter fact it says beside it.
function censusWords(activity) {
    const { view } = ownCensusView(activity);
    // A census row whose own hard deadline passed says so, with no work to say it for it.
    const expired = Boolean(activity.close_expired) || activity.deadline_expired === true;
    return [expired ? deadlineExpiredWord() : view.text, view.secondary].filter(Boolean).join(' · ');
}

/** The shared chip for a row whose own census facts know its outcome; null keeps the row's own
 * word. The outcome is the status and an unfinished fact its quieter second one (DESIGN "Status
 * and chips"). A queue row passes its own wait or hold word (`queueFact`, '' for plain running),
 * which outranks a merely active census phase; membership and controls stay with the queue
 * and census. */
export function ownOutcomePhase(activity, queueFact = null) {
    const facts = activity ? censusTaskFacts(activity) : null;
    if (!facts?.outcome || !(facts.ended || facts.finalizing)) return null;
    const { own, view } = ownCensusView(activity, queueFact === null);
    return queueFact && (!view.secondary || (ACTIVE_PHASES.has(own.phase) && !view.waiting))
        ? { ...view, secondary: queueFact } : view;
}

// Census phases that only guess at a parked row; the confirmed work whose live episode the row is says what is true.
const PARKED_PHASES = new Set(['budget_paused', 'budget_pausing']);

/** What remains of an answered root, from its confirmed `work` when one is given, else its census phase. */
function lateState(a, work) {
    if (work?.activity === 'unknown') return 'status unknown';
    if (work?.activity === 'working' && work.transition === 'pausing') return 'pausing';
    if (work?.activity === 'paused') return 'paused';
    return { budget_paused: 'paused', budget_pausing: 'pausing', unknown: 'status unknown' }[a.phase] || 'running';
}

/** An answered root whose late work remains (its upkeep, or a review its Pause deferred): when it answered, and
 * that only the work after the answer waits — never a generic turn; its row names its own work (liveActivityRowHtml).
 * A confirmed `work` says that state, then its own line (who paused it, what still runs or nobody can confirm). */
function lateWorkSub(a, late, work = null) {
    const expired = Boolean(a.close_expired) || deadlineExpiredState(work) || a.deadline_expired === true;
    const at = new Date(String(late.answered_at || ''));
    const iso = Number.isNaN(at.getTime()) ? '' : at.toISOString();
    const when = iso ? ` <time datetime="${esc(iso)}" title="${esc(iso)}">${esc(whenLabel(iso))}</time>` : '';
    const line = work ? workLine(work) : '';
    // The state leads: a narrow row's ellipsis may cut the time, never what waits.
    return `${expired ? `${esc(deadlineExpiredWord())} · ` : ''}Remaining work ${lateState(a, work)} · answer delivered${when}${line ? ` · ${said(line)}` : ''}`;
}

/** The name of the work a Presence turn's id belongs to ('' when no work names it): its correspondent's words never are. */
function presenceWorkName(census, taskId) {
    const works = Array.isArray(census?.works) ? census.works : [];
    return String(works.find((work) => String(work?.episode?.task_id || '') === taskId)?.name || '');
}

/** A census-only live root (a direct turn, a live inline Presence turn, or an answered root whose late work remains):
 * its state in the chip's own words (never the census code), and the shared control —
 * Resume only where its work's Resume control targets it (`resume`, work_status.resumeTargets).
 * `slot` marks where the caller paints a known outcome (`ownOutcomePhase`). A Presence turn says its `work`'s name and
 * line (a recorded Stop, what runs beside it) and offers no control before its first durable write (`cancelable`
 * false: no door takes it yet). `work` is the confirmed work whose live episode this row is: a parked census phase
 * only guesses, so that work's word and line say it, the row's own outcome still leading, as on a queue row. A work's
 * episode is offered that work's controls only (the click handler, never the generic menu), and a parked row whose
 * work lists none (an unbound start no door reaches) shows no trigger at all. With no census row (`a === null`),
 * the server's tail-only work supplies the ended episode, name, outcome and controls without a synthetic phase. */
// Optional and never urgent: the neutral capsule. The button is described by its row's name, which says which task.
function closeButtonHtml(taskId, token, nameId = '') {
    return `<button type="button" class="btn btn-sm btn-default" data-act="close-expired" data-id="${esc(taskId)}" data-close-expired="${esc(token)}"${nameId ? ` aria-describedby="${esc(nameId)}"` : ''}>${escapeHtml(tr('task.control.close_expired', 'Close'))}</button>`;
}

export function liveActivityRowHtml(a, nowMs = Date.now(), slot = null, resume = false, work = null) {
    const tailOnly = a === null;
    a ??= {};
    const names = { direct_chat: 'Direct turn', managed_task: 'Managed task' };
    const started = Number(a.started_at) || 0;
    const spent = started > 0 ? elapsedWords(nowMs / 1000 - started) : '';
    const elapsed = spent ? said(` · ${spent}`) : '';
    const truth = work && (tailOnly || PARKED_PHASES.has(a.phase)) ? workRowView(work) : null;
    const late = a.late_work && typeof a.late_work === 'object' ? lateWorkSub(a, a.late_work, truth && work) : null;
    const own = !late && slot ? ownOutcomePhase(tailOnly ? shownOutcome(work.outcome) : a) : null;
    const outcome = own && truth ? { ...own, secondary: truth.word } : own;
    const presence = a.kind === 'presence';
    // A Presence turn or tail-only row says its work's name, an answered root its own, another census row its producer's
    // suggested_name; a continuation, in every phase, as its work is named.
    const projected = late || presence || tailOnly ? null : verifiedRunTitle(a, a.activity_id, a.task_attempt);
    const named = runName({ suggested_name: late ? a.late_work.title : presence || tailOnly ? work?.name : a.suggested_name,
        title: projected ? a.title : undefined }, work, projected);
    const line = presence && work ? workLine(work) : truth?.secondary || '';
    const target = tailOnly ? work.episode.task_id : a.activity_id;
    const close = workCloseOffer(work, target) || closeExpiredOffer(a.close_expired, target);
    // Close is one more action beside the row's own: what the host grants (Stop) stays, a dead Resume never does.
    const expired = Boolean(close) || a.deadline_expired === true || deadlineExpiredState(work);
    // The trigger says what a press will offer: its work's controls, else the card-state set the click opens. Past its
    // deadline that set is the Stop the host grants (the work's own control, else its census `cancelable`) and nothing
    // a parked, expired task cannot do: no Resume, Hurry, Pause or Wrap up.
    const actions = work ? workMenuActions(workControls(work), { resume: true })
        : taskControlActions({ budgetPaused: expired || a.phase === 'budget_paused', resume: resume && !expired, wholeTree: true });
    const granted = work ? workControls(work).stop.length > 0 : a.cancelable === true;
    const offers = !truth || actions.length > 0;
    const look = truth || ownCensusView(a).view;
    const mark = late || outcome ? '' : stateMark(look);
    const tail = tailOnly ? ` data-tail-work="${esc(work.work_id)}"` : '';
    // A work the server marks with an accepted unbound start (#3428): its Stop confirmation says Stop cannot reach it.
    const unbound = work?.unbound_start ? ' data-unbound-start="1"' : '';
    const nameId = `activity-name-${target}`;  // the row's own, so a row said again keeps its name
    const control = (presence && a.cancelable === false) || !offers || (expired && !granted) ? ''
        : `<button type="button" class="btn btn-sm btn-default" data-act="task-control" data-id="${esc(target || '')}" data-root="1"${tail}${unbound}${expired || a.phase === 'budget_paused' ? ' data-budget-paused="1"' : ''}${resume && !expired ? ' data-resume="1"' : ''} data-task-control-direct="1">${esc(taskControlTriggerLabel(actions))}</button>`;
    const trigger = close || control
        ? `<div class="ui-row-actions activity-row-actions">${close ? closeButtonHtml(target, close, nameId) : ''}${control}</div>` : '';
    return `<div class="ui-row activity-row"${target ? ` data-row-key="${esc(target)}"` : ''}>
                <span class="ui-row-title activity-name"${close ? ` id="${esc(nameId)}"` : ''}${named ? ' data-i18n-authored' : ''}>${esc(named || (late ? 'Answered task' : names[tailOnly ? 'managed_task' : a.kind] || 'Live turn'))}</span>
                <span class="ui-row-meta activity-sub">${late || `${mark}${outcome ? `${slot(outcome, target)}${line ? ` · ${said(line)}` : ''}`
                    : said([truth ? truth.word : censusWords(a), line].filter(Boolean).join(' · '))}${elapsed}`}</span>
                ${trigger}
            </div>`;
}

function delegatedTailWorks(census) {
    const works = Array.isArray(census?.works) ? census.works : [];
    return works.filter((work) => work?.confirmed !== false && work?.work_id && work.episode?.live === false
        && work.episode.task_id && work.tails?.some((tail) => tail.kind === 'run'));
}

/** The shared status mark of a row's state, beside its word: the work's own shape, the owner's move in amber. */
function stateMark(view) {
    return statusMarkHtml('activity-mark', markView({ mark: view?.mark, owner: Boolean(view?.owner) }));
}

// The same words, read loosely: whitespace collapsed and a closing full stop dropped (a derived name drops it too).
const plainWords = (value) => String(value || '').replace(/\s+/g, ' ').trim().replace(/\.$/, '');

/** A row's one disclosure: the whole order (or a schedule's instruction) when its title is not already those words,
 * and the record's codes. `key` keeps it open across re-renders; `data-schedule-text` marks a schedule's. */
function rowDetailsHtml({ key, open = false, text = '', title = '', facts = '', scheduleId = null }) {
    const whole = String(text || '').trim();
    const more = Boolean(whole) && plainWords(whole) !== plainWords(title);
    if (!more && !facts) return '';
    const schedule = scheduleId === null ? '' : ` data-schedule-text="${esc(scheduleId)}"`;
    const act = scheduleId === null ? '' : ` data-act="schedule-text" data-id="${esc(scheduleId)}"`;
    return `<details class="ui-disclosure activity-details" data-open-key="${esc(key)}"${schedule}${open ? ' open' : ''}>
        <summary${act}>Details</summary>
        ${more ? `<p class="activity-order" data-i18n-authored>${esc(whole).replace(/\r?\n/g, '<br>')}</p>` : ''}
        ${facts ? `<p class="activity-facts">${facts}</p>` : ''}
    </details>`;
}

/** This viewer's zone: a schedule in another one names its zone beside its times. */
export const viewerTimeZone = () => Intl.DateTimeFormat().resolvedOptions().timeZone || '';

// The server names the lifecycle word; these fall back for an older payload
// so a row is never silently promoted to "active" by a missing field.
export function scheduleStatus(s) {
    const once = String((s.trigger || {}).type || 'cron') === 'once';
    if (s.status) return String(s.status);
    if (s.delete_requested_at) return 'delete_pending';
    if (s.completed_at && (once || s.until)) return 'consumed';
    return s.enabled === false ? 'disabled' : 'active';
}

// Known work in flight keeps a withdrawn row in the standing list. Other
// withdrawn rows, fired one-shots, ended series and switched-off one-shots whose
// moment has passed (the server's `time_passed_on`) remain reachable as finished.
export function isRetainedSchedule(s) {
    const status = scheduleStatus(s);
    return status === 'consumed' || (status === 'disabled' && Boolean(s.time_passed_on))
        || (status === 'delete_pending' && Boolean(s.withdrawal) && s.withdrawal.work_in_flight !== true);
}

/** The retained group's label, by what it holds: finished rows, withdrawn rows, or both. */
function retainedLabel(rows) {
    const withdrawn = rows.filter((s) => scheduleStatus(s) === 'delete_pending').length;
    const finished = rows.length - withdrawn;
    return finished && withdrawn ? `Finished and withdrawn (${rows.length})`
        : withdrawn ? `Withdrawn (${withdrawn})` : `Finished (${finished})`;
}

function scheduleRunHtml(s, timeZone, saidReason = '') {
    const outcome = s.outcome;
    const parts = [];
    const part = (html, own = false) => parts.push(`<span class="activity-sub"${own ? ' data-i18n-skip' : ''}>${html}</span>`);  // own: said here whole
    if (outcome?.state === 'pending_observation') part('last run: outcome not observed yet');
    else if (outcome?.state) {
        const quiet = outcome.quiet === true && outcome.notice !== true && outcome.state === 'completed';
        const last = quiet ? fmt('last run: {state}', { state: tr('schedule.outcome.quiet', 'ran · no message') }) : `last run: ${outcome.state}`;
        // The line is the host's notice, else the run's own words (its sentence, or the end of its answer).
        const line = outcome.line ? ` · ${outcome.notice ? said(fmt('notice: {text}', { text: outcome.line })) : asWritten(outcome.line)}` : '';
        // The settled run's room, not the schedule's editable destination, owns its card.
        const reference = outcome.chat_id == null ? '' : taskReferenceHtml(outcome.task_id, outcome.chat_id);
        const door = reference ? ` ${reference}` : '';
        part(`${esc(last)}${outcome.ended_at ? ` · ${scheduleInstantHtml(outcome.ended_at, { timeZone, includeYear: true })}` : ''}${line}${door}`, quiet);
    }
    // Why the row did not do its job, as stored (a note whose chat write was not confirmed is consumed and never
    // retried, so this is the only place it says so) — once: a run's own line, or a watch's check line, that already
    // says it is not repeated.
    const error = String(s.last_error || '').trim();
    if (error && error !== saidReason && error !== String(outcome?.line || '').trim()) part(said(fmt('last error: {error}', { error })));
    const running = s.previous_run_open?.task_id;
    if (s.previous_run_open) part(running ? esc(fmt('previous run still open: {task}', { task: running })) : 'previous run still open', Boolean(running));
    return parts.join('');
}

export function scheduleRowHtml(s, expanded = false, viewerZone = viewerTimeZone()) {
    const trigger = s.trigger || {};
    const once = String(trigger.type || 'cron') === 'once';
    const watched = isWatch(s), recurring = !once && !watched;
    const { zone, timeZone, timing, next } = scheduleTiming(s, { once, recurring, viewerZone });
    const note = ['note', 'notify'].includes(s.kind);
    const status = scheduleStatus(s);
    const runs = ['active', 'waiting'].includes(status);  // a switched-off or withdrawn row has no next run
    const own = s.author === 'own';
    const followupWait = s.waiting_detail?.followup_wait || s.followup_wait;
    const ownWait = status === 'waiting' && !followupWait
        && ['off', 'panic', 'unknown'].includes(s.own_time_wait) ? s.own_time_wait : '';
    const enabled = s.enabled ?? (status === 'active' || Boolean(ownWait));
    const consumed = status === 'consumed';
    const pendingDelete = status === 'delete_pending';
    const id = esc(s.id || '');
    // A due occurrence that waits (capacity, a missing folder, an unknown fact) says why.
    const wait = s.waiting_detail ?? s.hold ?? s.waiting;
    const waitText = wait?.reason === 'own_time_off' && s.occurrence?.task_id ? tr('schedule.assignment.earlier_hold', 'Earlier accepted run is held by its own Consciousness rule')
        : ownWait && wait?.reason === 'own_time_off' ? ''  // said once, by the own-time words below
        : typeof wait === 'string' ? wait : [wait?.reason, wait?.detail].filter(Boolean).join(': ');
    const typed = wait?.reason && waitText.startsWith(wait.reason) ? `waiting: ${wait.reason}${wait.detail ? ': {detail}' : ''}` : '';  // its code is a word here, its detail a value
    const waiting = waitText ? ` · <span class="activity-tag" data-i18n-skip>${esc(fmt(typed || 'waiting: {reason}', { reason: waitText, detail: wait.detail }))}</span>` : '';
    // A watch has no cron cadence: its own module says what it checks, what the last check said and what comes next.
    // Held, waiting or switched off, it promises no next check. A watch always starts a task.
    const watch = watched ? watchRow(s, { own, running: status === 'active' && !waitText && !followupWait, viewerZone }) : null;
    const relation = String(s.relation || 'unknown');
    const hold = s.followup_hold || {};
    const work = s.billing_group || {};
    const binding = work.billing_group_id ? ` · ${said(fmt('work {id}', { id: work.billing_group_id }))} · original cap ${work.billing_group_limit_usd == null ? 'unbounded' : '$' + esc(work.billing_group_limit_usd)}` : '';
    const explanations = {
        origin_stopped: 'Original work stopped or restarted', relationship_unknown: 'Relationship needs a decision',
        origin_owner_paused: 'Original work is paused', owner_restart_in_progress: 'Restart in progress',
        followup_authority_unavailable: 'Original work details unavailable', work_deadline_passed: 'Original hard deadline passed',
        pending_binding_unavailable: 'Fired task awaits verified work binding',
    };
    const withdrawal = s.withdrawal;
    // Ended history may never save an observed restriction, so only a saved hold is offered or called pending there.
    const ended = recurring && (consumed || withdrawal?.ended === true);
    const unsaved = ended && !s.hold_persisted;
    const holdWords = !ended || !hold.hold_id ? '' : s.hold_persisted ? ' · releasing the hold starts no new runs'
        : unsaved ? ' · checked again if a later end is set' : '';
    // Say «ended» inline only when an exact hold takes the action slot from «ended · history».
    const statusLabel = consumed && !once ? (watch ? watch.finished : hold.hold_id && !unsaved ? 'ended' : '') : !pendingDelete ? status : withdrawal?.work_in_flight === true
        ? 'deletion pending · work in flight' : withdrawal?.restorable === true
            ? `withdrawn · ${withdrawal.ended ? 'ended' : 'restorable'}` : withdrawal ? 'withdrawn' : 'deletion pending';
    const destination = s.destination || s.task || {};
    const address = `${destination.project_id ? ` · ${said(fmt('project {id}', { id: destination.project_id }))}` : ''}${destination.chat_id != null ? ` · chat ${esc(destination.chat_id)}` : ''}`;
    // The main line: what kind, when, its next run, its state and what holds it; the codes and ids are its Details.
    const kindLabel = note ? (own ? "Ouroboros's reminder · " : 'Reminder · ') : s.kind === 'task' ? (own ? "Ouroboros's task · " : 'Task · ') : '';
    const due = ownWait && next && new Date(s.next_run_at).getTime() <= Date.now();  // kept due, not a future run
    const ownWaitText = { panic: ' · held by Panic', off: ' · until Consciousness is on',
        unknown: ' · Consciousness state unavailable' }[ownWait] || '';
    const schedule = watch ? watch.summary : `${kindLabel}${timing}${next && runs ? ` · ${due ? 'due' : 'next'} ${next}` : ''}`;
    const sub = `${schedule}${statusLabel ? ` · ${esc(statusLabel)}` : ''}${ownWaitText}${hold.reason ? ` · ${esc(explanations[hold.reason] || hold.reason)}${hold.detail ? asWritten(`: ${hold.detail}`) : ''}` : ''}${holdWords}${followupWait ? ` · ${esc(explanations[followupWait] || followupWait)}` : ''}${waiting}`;
    const withdrawalDetail = withdrawal ? [
        withdrawal.at ? `withdrawn ${scheduleInstantHtml(withdrawal.at, { timeZone, includeYear: true })}` : '',
        withdrawal.by ? said(fmt('by {who}', { who: withdrawal.by })) : '',
        withdrawal.reason ? asWritten(withdrawal.reason) : '',
    ].filter(Boolean).join(' · ') : '';
    const facts = [
        watch ? watch.facts : once ? '' : `cron ${esc(trigger.expr || s.cron || '')}`, zone ? said(fmt('time zone {zone}', { zone })) : once || watch ? '' : 'server time zone',
        own ? 'Ouroboros’s assignment' : s.author === 'owner' ? 'Your assignment'
            : s.author === 'peer' ? 'Assignment from a linked Ouroboros' : 'Assignment author unknown',
        s.requires_consciousness === true ? 'Runs only while Consciousness is on' : '',
        status === 'active' && s.keeps_awake === true ? 'Keeps this computer from falling asleep on mains power' : '',
        `relation ${esc(relation)}${binding}${address}`,
        s.deadline_at ? `deadline ${scheduleInstantHtml(s.deadline_at, { timeZone, includeYear: true })}` : '',
        s.completed_at && once ? 'already fired' : '', ended ? 'Ask Ouroboros for a later end to run it again' : '',
        s.skill ? said(fmt('from skill {skill}', { skill: s.skill })) : '', withdrawalDetail,
    ].filter(Boolean).join(' · ');
    // Each lifecycle button carries its own outcome word; Enable sends restore but reports enabled.
    const toggle = (label, action, done, holdId = '', historyOnly = false) => `<button type="button" class="btn btn-sm btn-default" data-done="${done}" data-act="schedule-toggle" data-id="${id}" data-action="${action}"${historyOnly ? ' data-history-only="1"' : ''}${holdId ? ` data-hold-id="${esc(holdId)}"` : ''}>${label}</button>`;
    const lifecycle = (() => {
        if (status === 'waiting' && !ownWait && followupWait) return '<span class="activity-tag">waiting for existing control</span>';
        // Exact hold release is separate, even on withdrawn rows: it never enables the schedule.
        if (hold.hold_id && !unsaved) return relation === 'unknown'
            ? '<span class="activity-tag">resolve relationship in conversation</span>'
            : !s.hold_persisted ? '<span class="activity-tag">hold persistence pending</span>'
                : toggle('Restore hold', 'restore', 'restored', hold.hold_id, ended);
        // Restore follows the server's withdrawal offer, naming history when the series ended; legacy excludes fired one-shots.
        if (pendingDelete) return !(withdrawal ? withdrawal.restorable === true : !(once && s.completed_at)) ? ''
            : withdrawal?.ended ? toggle('Restore to Finished', 'restore', 'restored to Finished', '', true) : toggle('Restore', 'restore', 'restored');
        if (consumed) return `<span class="activity-tag">${watch ? watch.history : once ? 'consumed once · history' : 'ended · history'}</span>`;
        return enabled ? toggle('Disable', 'disable', 'disabled') : toggle('Enable', 'restore', 'enabled');
    })();
    const text = (note ? s.notification?.text : s.task?.text || s.task?.objective) || s.description || s.objective_preview || '';
    const title = s.display_name || s.name || s.id || 'schedule';
    const condition = watch?.label && plainWords(watch.label) !== plainWords(title)
        ? `<span class="activity-sub" data-i18n-authored>${esc(watch.label)}</span>` : '';
    return `<div class="ui-row activity-row activity-schedule"${s.id ? ` data-row-key="schedule:${id}"` : ''}>
        <span class="ui-row-title activity-name" data-i18n-authored>${esc(title)}</span>
        <div class="ui-row-meta activity-lines">${condition}<span class="activity-sub">${sub}</span>${watch?.check || ''}${scheduleRunHtml(s, timeZone, watch?.reason)}</div>
        <div class="ui-row-actions activity-row-actions">${lifecycle}
           ${s.assignment_revision ? `<button type="button" class="btn btn-sm btn-default" data-act="schedule-assign" data-id="${id}" data-name="${esc(title)}" data-revision="${esc(s.assignment_revision)}" data-own-time="${s.requires_consciousness === true ? '1' : '0'}" data-peer="${s.author === 'peer' ? '1' : '0'}" data-note="${note ? '1' : ''}">Make it my assignment</button>` : ''}
           <button type="button" class="btn btn-sm btn-danger" data-act="schedule-delete" data-id="${id}" data-note="${note ? '1' : ''}">Delete</button></div>
        ${rowDetailsHtml({ key: `schedule:${s.id || ''}`, open: expanded, text, title, facts, scheduleId: String(s.id || '') })}
    </div>`;
}

// What one lifecycle response means for the owner: ``[text, level]`` or null.
// The response says two separable things: whether the schedule CHANGED, and
// whether both audit facts landed. A change whose outcome record was lost is
// neither a clean success nor a failure, and saying either would be wrong.
// `word` is the pressed button's own word and `done` its past tense (Enable sends
// `restore` and reads "enabled"), so the feedback names what the owner pressed.
export function scheduleOutcomeToast(action, outcome, { word = action, done: doneWord = '' } = {}) {
    if (!outcome || typeof outcome !== 'object' || typeof outcome.changed !== 'boolean') {
        return [fmt('Schedule {action}: the server did not say what happened.', { action: word }), 'error'];
    }
    const detail = String(outcome.detail || outcome.status || 'no status reported');
    const reported = (template) => fmt(template, { action: word, detail });
    if (outcome.changed === false) return [reported('Schedule {action} did not change anything: {detail}'), 'error'];
    // Restriction refresh can change bookkeeping while REFUSING release.
    // Only typed applied outcomes may produce an applied/success message.
    if (!['updated', 'withdrawn', 'deleted', 'delete_deferred',
        'hold_released', 'changed_audit_incomplete'].includes(outcome.status)) {
        return [reported('Schedule {action} refused: {detail}'), 'error'];
    }
    if (outcome.audit !== 'recorded') return [reported('Schedule {action} applied, but its audit record is incomplete: {detail}'), 'warn'];
    if (outcome.status === 'delete_deferred') return [reported('Schedule deletion is pending: {detail}'), 'info'];
    if (outcome.ok !== true) return [reported('Schedule {action} changed, but did not finish successfully: {detail}'), 'warn'];
    const done = outcome.status === 'withdrawn' ? 'withdrawn' : doneWord || `${action}d`;
    if (action === 'make_owner') return [`Schedule ${done} for future runs. Earlier runs keep their assignment.`, 'info'];
    // Silence could make a future-only lifecycle action read as a stop.
    if (outcome.running_or_queued === true) {
        return [`Schedule ${done}. A task it already admitted is queued or running and was not cancelled.`, 'info'];
    }
    if (outcome.running_or_queued === null || outcome.running_or_queued === undefined) {
        return [`Schedule ${done}. Whether a task it already started is still running is unknown.`, 'info'];
    }
    return outcome.status === 'withdrawn' ? [`Schedule ${done}.`, 'info'] : null;
}

/** One service a task kept running, as custody reads it now (`GET /api/services/kept`): its name leads, then its state,
 * the task it came from, since when and the address its log printed; Stop ends that one launch. */
export function keptServiceRowHtml(service) {
    const name = String(service?.name || 'service');
    const id = String(service?.launch_id || '');
    const captureOnly = service?.state === 'capture_owed';
    const action = captureOnly ? 'Save outputs' : 'Stop';
    const origin = String(service?.task_title || '').trim() || String(service?.task_id || '').trim();
    const since = whenLabel(service?.since);
    const facts = [
        `Kept by a task · ${service?.state === 'running' ? 'running' : service?.state === 'capture_owed'
            ? 'ended, output capture unconfirmed' : 'status unknown'}`,
        origin ? said(fmt('from {task}', { task: origin })) : '',
        since ? said(fmt('since {when}', { when: since })) : '',
        service?.address ? asWritten(service.address) : '',
    ].filter(Boolean).join(' · ');
    return `<div class="ui-row activity-row" data-kept-service="${esc(id)}">
            <span class="ui-row-title activity-name" data-i18n-authored>${esc(name)}</span>
            <span class="ui-row-meta activity-sub">${facts}</span>
            <div class="ui-row-actions activity-row-actions">
                <button type="button" class="btn btn-default btn-sm" data-act="kept-stop" data-id="${esc(id)}" data-name="${esc(name)}" data-capture-only="${captureOnly ? '1' : '0'}" aria-label="${esc(fmt(captureOnly ? 'Save outputs {name}' : 'Stop {name}', { name }))}">${action}</button>
            </div>
        </div>`;
}

/** The kept services under Background: every row, then what the read could not see. An unreadable list says so. */
function keptServiceRows(data) {
    if (!data || !Array.isArray(data.services)) {
        return ['<div class="activity-empty">Kept services could not be read. Whether any still run is unknown.</div>'];
    }
    const rows = data.services.map(keptServiceRowHtml);
    if (data.complete === false) {
        rows.push(`<div class="activity-empty">${esc(data.note ? fmt('Kept services may be missing from this list: {reason}.', { reason: data.note })
            : 'Kept services may be missing from this list: custody could not be read whole.')}</div>`);
    }
    return rows;
}

/** The Stop confirmation: what a stop does, never a promise its outputs will be kept (the receipt says). */
export function keptStopConfirmBody(name, captureOnly = false) {
    return fmt(captureOnly ? 'Save outputs from {name}? This service was reported ended. This rechecks it, stops any remaining processes and tries to save its declared outputs for the original task. The result will show what was saved.'
        : 'Stop {name}? A task started it and asked to keep it running. Stopping it ends its processes and keeps its log, then tries to capture the outputs it declared for that task; the result will say whether they were kept. Nothing else will be stopped.', { name });
}

/** A Stop receipt in owner words, with its toast tone: a stop whose declared outputs were not all kept says so. */
export function keptStopToast(receipt, name) {
    const outputs = receipt?.outputs || {};
    const say = (template, detail = '', otherwise = '') => fmt(template, { name: receipt?.name || name || 'The service', detail: detail || fmt(otherwise) });
    if (outputs.state === 'captured' && outputs.receipt === 'unconfirmed' && ['stopped', 'not_found'].includes(receipt?.outcome))
        return [say('{name} ended and its outputs are saved. Choose Save outputs to finish recording the capture.'), 'warning'];
    switch (receipt?.outcome) {
    case 'stopped':
        if (outputs.state === 'captured') return [say('Stopped {name}. Its log and declared outputs are kept.'), 'success'];
        if (outputs.state === 'none_declared') return [say('Stopped {name}. Its log is kept.'), 'success'];
        return [outputs.state === 'unavailable'
            ? say('Stopped {name}. Its log is kept; no declared outputs were captured: {detail}.', outputs.detail, 'none recorded')
            : say('Stopped {name}. Its log is kept, but not every declared output was captured: {detail}.', outputs.detail, 'the capture did not finish'), 'warning'];
    case 'not_found':
        if (!receipt.outputs) return [say('{name} was no longer running; nothing was stopped.'), 'info'];
        return receipt.ok ? [say('{name} was no longer running; its declared outputs are now kept.'), 'success']
            : [say('{name} was no longer running; not every declared output was captured: {detail}.', outputs.detail, 'the capture did not finish'), 'warning'];
    case 'not_confirmed': return [say('{name} is not confirmed stopped: {detail}.', receipt.detail, 'some processes may still run'), 'warning'];
    case 'refused': return [say('Action refused for {name}: {detail}.', receipt.detail, 'the host declined the request'), 'error'];
    default: return [say('Whether {name} stopped is unknown: {detail}.', receipt?.detail, 'custody could not be read'), 'error'];
    }
}

export function initActivity({ mount, ws, openDashboardTab = null, stateSnapshots = null } = {}) {
    if (!mount) return { refresh: () => {} };
    const keptNotices = new Map();
    const sayKept = (id, message, tone) => {
        for (const [launch, node] of keptNotices) if (!node?.isConnected) keptNotices.delete(launch);
        keptNotices.set(id, showToast(message, tone, { replace: keptNotices.get(id) }));
    };
    let busy = false;
    // The switch's preview is being read (seconds on a large install): a repaint meanwhile keeps saying so.
    let switchReading = false;
    const switchReads = new AbortController();
    let refreshRevision = 0;
    let migrationTimer = null, destroyed = false;
    // Whether each disclosure (a group, a row's Details) is open, by its key: a read or a dictionary redraws a changed row,
    // and one that re-collapsed what the owner just opened, or reopened what they folded, would undo their action.
    let openState = new Map();
    const isOpen = (key, byDefault = false) => openState.get(key) ?? byDefault;
    const openIf = (key, byDefault = false) => (isOpen(key, byDefault) ? ' open' : '');
    // One Dashboard tab body; each section is a card whose rows are trays (docs/DESIGN.md principle 2).
    const titles = { queue: 'Running &amp; queued', background: 'Background', schedules: 'Scheduled' };
    mount.innerHTML = `<div class="dashboard-body scroll-fade-y activity-body">${Object.entries(titles).map(([name, title]) => `
        <section class="ui-card activity-section" data-activity-section="${name}">
            <h3 class="dashboard-card-title">${title}</h3>
            <div class="ui-status activity-read-status" role="status"></div>
            <div class="activity-section-content"></div>
        </section>`).join('')}</div>`;
    const sections = [...mount.querySelectorAll('[data-activity-section]')].map((root) => ({
        root, status: root.querySelector('.activity-read-status'), content: root.querySelector('.activity-section-content'),
    }));
    const phaseViews = new Map();  // A task's phase slot stays put when neighbours come and go.
    // The bodies the queue was last drawn from — set the moment each accepted read settles, so a work's controls
    // and an expired helper's Stop recheck read the latest accepted state without waiting for unrelated sections.
    let lastCensus = null;
    let lastCloseOffers = new Map();
    let lastExpiredIds = new Set();
    let lastHelperCensus = null;
    let lastQueue = null;
    const acceptCensus = (census) => {
        lastCensus = lastHelperCensus = census;
        lastCloseOffers = indexCloseOffers(census);
        lastExpiredIds = indexDeadlineExpired(census);
    };
    const acceptQueue = (data) => { lastQueue = Array.isArray(data?.queue?.running) && Array.isArray(data?.queue?.pending) ? data.queue : null; };
    // The newest state at hand: a refresh reads its own, the page brings the others. By the order they were asked for in.
    let newest = { data: null, dispatchOrder: 0 };
    const newestState = (read = stateSnapshots?.latestSnapshot?.()) => {
        if (read?.dispatchOrder > newest.dispatchOrder) newest = read;
        return newest.data;
    };
    const rowsStand = () => Boolean(sections[0].content.querySelector('.activity-row'));
    // The state read the last refresh performed: the ONE accepted state. A Resume settles against this very
    // read — the same one its repaint draws from — never a second GET of its own.
    let stateRead = Promise.resolve(null);
    const phaseSlot = (view, taskId) => {
        const key = taskId ? `task:${taskId}` : `anonymous:${phaseViews.size}`;
        phaseViews.set(key, view);
        return `<span class="activity-phase" data-i18n-skip><span data-activity-phase="${esc(key)}"></span><span class="chat-live-phase-secondary" hidden></span></span>`;
    };
    // A group of one list by its records' state (paused work, finished schedules): its label and count from the caller.
    const groupHtml = (key, label, rows, { attrs = '', open = false } = {}) => `<details class="ui-disclosure activity-group" data-open-key="${key}"${attrs}${openIf(key, open)}>
            <summary>${esc(label)}</summary>
            <div class="activity-group-rows">${rows.join('')}</div>
        </details>`;
    // Order by state: active, waiting, queued, healthy paused under its count, then expired parks apart under theirs.
    const RANKS = { working: 0, waiting: 1, unknown: 1, queued: 2, paused: 3, expired: 4 };

    function renderQueue(queue, census, fresh = true) {
        if (!Array.isArray(queue?.running) || !Array.isArray(queue?.pending)) throw new Error('Queue unavailable');
        if (fresh && census !== lastCensus) acceptCensus(census);  // a drawn pair said again accepts nothing: doors read the newest
        const [closeOffers, expiredIds] = census === lastCensus ? [lastCloseOffers, lastExpiredIds] : [indexCloseOffers(census), indexDeadlineExpired(census)];
        const activities = Array.isArray(census?.active_chat_activities) ? census.active_chat_activities : [];
        const phases = new Map(activities.map((a) => [String(a?.activity_id || ''), a]));
        // Resume is offered only on a task a work's Resume control names (the server's door decision).
        const resumable = resumeTargets(census);
        phaseViews.clear();
        const row = (q, kind) => {
            const t = (q && q.task) || {};
            const ownId = String(q.id || t.id || '');
            const id = esc(ownId);
            const ownWork = workOfEpisode(census, ownId);
            const censusRow = ownId ? phases.get(ownId) : undefined;
            // A Presence turn's words are its correspondent's; its saved work supplies its name.
            // For other rows, use only this queue attempt's projected name, else the existing queue name.
            const named = t._presence_turn ? presenceWorkName(census, ownId)
                : runName(t, ownWork, verifiedRunTitle(censusRow, ownId, q.attempt));
            const idAlone = !named && !t._presence_turn && !q.type && ownId;
            const label = esc(named || (t._presence_turn ? 'Live turn' : q.type || ownId || 'task'));
            // The queue and census are independent reads. Compare the same task's attempts; a helper's witness
            // comes from its own member state, not its root. If they cannot be joined, keep the known phase by itself.
            const member = ownWork ? null : memberState(census, ownId);
            const projected = ownWork || member;
            const censusAttempt = censusRow?.task_attempt ?? member?.queue_attempt;
            const numbered = Number.isSafeInteger(q.attempt) && q.attempt >= 0
                && Number.isSafeInteger(censusAttempt) && censusAttempt >= 0;
            const queueBehind = numbered && q.attempt < censusAttempt;
            const censusBehind = numbered && censusAttempt < q.attempt;
            const hideQueueFacts = queueBehind || (!censusRow && member?.confirmed === true && !numbered);
            // Only a recorded start dates the execution clock; a legacy row without one may say its elapsed time.
            const started = Number.isFinite(q.started_at) && q.started_at > 0;
            const clocks = kind === 'running' && !hideQueueFacts && Number.isFinite(q.runtime_sec)
                && (started ? q.runtime_sec >= 0 : q.started_at === undefined && q.runtime_sec > 0)
                ? queueClockWords(q.runtime_sec, started ? q.execution_sec : null) : '';
            const shown = censusBehind ? null : projected;  // the state the row may say; the controls keep `projected`
            const view = workRowView(shown || { activity: 'unknown', confirmed: false });
            const parked = projected?.activity === 'paused';
            const close = !censusBehind && (closeOffers.get(ownId) || '');
            // The same body's word that THIS attempt's deadline passed; an older census says nothing of a newer one.
            const expired = !censusBehind && (Boolean(close) || expiredIds.has(ownId));
            const kindLabel = expired && !shown ? deadlineExpiredWord() : view.word;
            const outcome = ownId && !censusBehind && ownOutcomePhase(censusRow,
                view.outcome || (shown?.activity === 'working' && shown.transition === 'none') ? '' : kindLabel);
            // The chip already says Finalizing beside its outcome; retain only the work's other facts.
            const secondary = outcome && view.outcome ? workLine(shown, kindLabel) : view.secondary;
            // The projection owns the state; the current wait's recorded blockers
            // keep its specific cause readable after the Continue toast expires.
            const waiting = hideQueueFacts ? null : t._budget_pause_hold;
            const heldFacts = shown?.confirmed !== false && shown?.because?.[0]?.code === 'earlier_work_unconfirmed'
                && waiting?.reason === 'continuation_writer_unsettled' && !waiting.selected ? heldWorkFacts(waiting.blockers, 3, { localized: true }) : '';
            const meta = `${outcome ? phaseSlot(outcome, ownId) : stateMark(view)}${said(`${outcome ? '' : kindLabel}${secondary ? ` · ${secondary}` : ''}${heldFacts ? ` · ${heldFacts}` : ''}${q.type && q.type !== 'task' ? ` · ${q.type}` : ''}`)}`;
            const hold = hideQueueFacts ? null : t.project_admission_hold;  // its sentence read by its code, its detail as written
            const holdDetail = hold?.detail || hold?.reason || '';
            const lineSaid = secondary ? lineReason(shown) : null, labelShown = lineSaid?.code === 'project_admission' && lineSaid.text === hold?.label;  // the one reason its line says, as workLine chose it
            const projectWait = hold?.label && (!labelShown || holdDetail) ? said(` · ${[labelShown ? ''
                : reasonText({ code: 'project_admission', text: hold.label }), holdDetail].filter(Boolean).join(': ')}`) : '';
            // The trigger says what the press offers: a root's work controls, else the card-state set (click handler).
            const root = phases.has(ownId) || isRootTaskRow(t, ownId);
            const work = root ? ownWork : null;
            const budgetPaused = parked || resumable.has(ownId);
            const returns = root && !expired && Boolean(returnsOn(shown));  // its tree's Pause keeps it from going on by itself
            const actions = work ? workMenuActions(workControls(work), { resume: true })
                : taskControlActions({ budgetPaused: budgetPaused || expired, resume: resumable.has(ownId) && !expired, wholeTree: root, returns });
            // A deadline that has passed leaves Resume, Hurry and Pause nothing to do: the set is the Stop the host
            // grants (a root's work control or census `cancelable`; for a helper outside the root-only census, its
            // own confirmed paused member joined to this exact child queue row by equal safe-integer attempt, never
            // borrowed from its root's Stop). Where a newer queue attempt makes the census older than this row, its
            // expiry stands on nothing for the attempt: no control until it agrees.
            const helperAttempt = expired && !root && !work ? confirmedPausedHelperAttempt(q, census, ownId) : null;
            const granted = work ? workControls(work).stop.length > 0
                : root ? censusRow?.cancelable === true : helperAttempt !== null;
            const control = (expired && !granted) || (censusBehind && expiredIds.has(ownId)) ? ''
                : `<button type="button" class="btn btn-sm btn-default" data-act="task-control" data-id="${id}"${budgetPaused || expired ? ' data-budget-paused="1"' : ''}${resumable.has(ownId) && !expired ? ' data-resume="1"' : ''}${returns ? ' data-returns="1"' : ''}${root ? ' data-root="1"' : ''}${expired && helperAttempt !== null ? ` data-helper-expired-attempt="${helperAttempt}"` : ''}${work?.unbound_start ? ' data-unbound-start="1"' : ''} data-task-control-direct="1">${esc(taskControlTriggerLabel(actions))}</button>`;
            const nameId = `activity-name-${ownId}`;
            // The whole order is the record: it waits behind the row's Details (owner seed S2).
            const order = t._presence_turn ? '' : String(t.description || t.objective || t.text || '');
            // The held cause is what the owner reads before Resume: it wraps, never ellipsized.
            const html = `<div class="ui-row activity-row${shown?.activity === 'waiting' ? ' activity-held' : ''}"${ownId ? ` data-row-key="${id}"` : ''}>
                <span class="ui-row-title activity-name"${close ? ` id="${esc(nameId)}"` : ''}${named || idAlone ? ' data-i18n-authored' : ''}>${label}</span>
                <span class="ui-row-meta activity-sub">${meta}${projectWait}${clocks ? said(` · ${clocks}`) : ''}</span>
                <div class="ui-row-actions activity-row-actions">
                    ${close ? closeButtonHtml(ownId, close, nameId) : ''}${control}
                </div>
                ${rowDetailsHtml({ key: `order:${ownId}`, open: isOpen(`order:${ownId}`), text: order, title: named })}
            </div>`;
            const rank = expired && shown?.confirmed !== false && shown?.activity !== 'working'
                ? RANKS.expired : (RANKS[shown?.activity] ?? (kind === 'pending' ? RANKS.queued : RANKS.working));
            return { html, rank };
        };
        // Queue facts keep their runtime/budget controls. The census adds only
        // missing identities; queued direct turns can appear in both sources. A live Presence turn its
        // conversation lane carries (the Host's admission facts, `_presence_run`) is its place's conversation:
        // only the census lists it, by its work, and a published queue row it already left never stands for it.
        const queued = queue.running.filter((q) => !q?.task?._presence_run);
        const known = new Set([...queued, ...queue.pending].map((q) => String(q.id || q.task?.id || '')));
        const live = activities.filter((a) => a && !known.has(String(a.activity_id || '')));
        const represented = new Set([...known, ...live.map((a) => String(a.activity_id || ''))]);
        const tails = delegatedTailWorks(census).filter((work) => !represented.has(String(work.episode.task_id)));
        const items = [...queued.map((q) => row(q, 'running')), ...queue.pending.map((q) => row(q, 'pending')),
            ...live.map((a) => {
                const id = String(a.activity_id || '');
                const work = workOfEpisode(census, id);
                const rowExpired = Boolean(workCloseOffer(work, id) || closeExpiredOffer(a.close_expired, id))
                    || a.deadline_expired === true || deadlineExpiredState(work);
                return { html: liveActivityRowHtml(a, Date.now(), phaseSlot, resumable.has(id), work),
                    rank: rowExpired && work?.activity !== 'working' ? RANKS.expired
                        : a.phase === 'budget_paused' || work?.activity === 'paused' ? RANKS.paused : RANKS.working };
            }), ...tails.map((work) => ({ html: liveActivityRowHtml(null, Date.now(), phaseSlot, false, work),
                rank: deadlineExpiredState(work) && work.activity !== 'working' ? RANKS.expired : (RANKS[work.activity] ?? RANKS.unknown) }))];
        if (!items.length) {
            // Read past a closed socket or from a host that may leave works out, no rows are no proof that those on screen ended.
            if (fresh && rowsStand() && (!census || mayOmitWorks(census) || ws?.isConnected?.() === false)) throw new Error('Works unknown');
            // An empty list needs BOTH completeness proofs: a complete census beside an incomplete work
            // projection (an unreadable delegated custody) can hide an ended task's unconfirmed helper
            // (#3428), so the unknown side says what is unknown — never "nothing".
            const turns = census?.active_chat_activities_complete === true;
            return [turns && census?.works_complete !== false
                ? '<div class="activity-empty">Nothing running or queued.</div>'
                : `<div class="activity-empty">Queue empty; ${turns ? 'work status' : 'live turns'} unknown.</div>`];
        }
        const ordered = items.map((item, index) => ({ ...item, index })).sort((a, b) => a.rank - b.rank || a.index - b.index);
        const paused = ordered.filter((item) => item.rank === RANKS.paused).map((item) => item.html);
        const expired = ordered.filter((item) => item.rank === RANKS.expired).map((item) => item.html);
        return [...ordered.filter((item) => item.rank !== RANKS.paused && item.rank !== RANKS.expired).map((item) => item.html),
            paused.length ? groupHtml('paused', `Paused (${paused.length})`, paused, { open: true, attrs: ' data-row-key="group:paused"' }) : '',
            expired.length ? groupHtml('expired', `${deadlineExpiredWord()} (${expired.length})`, expired, { open: true, attrs: ' data-row-key="group:expired"' }) : ''].filter(Boolean);
    }

    // The standing promises first: what will run, then what waits or is held, then what is withdrawn or switched off.
    const SCHEDULE_RANKS = { active: 0, waiting: 1, held: 1, delete_pending: 2 };

    function renderSchedules(data) {
        if (!Array.isArray(data?.tasks)) throw new Error('Schedules unavailable');
        const tasks = data.tasks;
        if (!tasks.length) return ['<div class="activity-empty">No scheduled tasks.</div>'];
        // Finished and withdrawn rows stay reachable without padding the standing schedules.
        const standing = [];
        const retained = [];
        for (const s of tasks) (isRetainedSchedule(s) ? retained : standing).push(s);
        const rank = (s) => SCHEDULE_RANKS[scheduleStatus(s)] ?? 3;
        const rowOf = (s) => scheduleRowHtml(s, isOpen(`schedule:${s.id || ''}`));
        const parts = standing.length
            ? standing.map((s, index) => ({ s, index })).sort((a, b) => rank(a.s) - rank(b.s) || a.index - b.index).map(({ s }) => rowOf(s))
            : ['<div class="activity-empty">No active or disabled schedules.</div>'];
        if (retained.length) parts.push(groupHtml('history', retainedLabel(retained), retained.map(rowOf), { attrs: ' data-row-key="group:history" data-activity-history' }));
        return parts;
    }

    function rememberDisclosure() {
        openState = new Map([...mount.querySelectorAll('details[data-open-key]')]
            .map((node) => [node.dataset.openKey, Boolean(node.open ?? node.hasAttribute('open'))]));
    }

    // A control by what it is for, a fold's summary by its fold: a repaint may replace its node.
    const controlKey = (el) => el && JSON.stringify(el.dataset.act ? [el.dataset.act, el.dataset.id || '', el.dataset.holdId || ''] : [el.parentElement?.dataset.openKey]);
    const controlOf = (key) => destroyed ? null : [...mount.querySelectorAll('[data-act], summary')].find((el) => controlKey(el) === key);
    const focusedControl = () => (mount.contains?.(document.activeElement) ? document.activeElement.closest('[data-act], summary') : null);

    // Focus that goes back into a collapsed group (a retained row, paused work), after a draw or a question, opens it rather
    // than reaching a control the owner cannot see. A summary's own fold stays as the owner left it.
    function reveal(target) {
        for (let details = target?.closest?.('details'); details; details = details.parentElement?.closest?.('details')) {
            if (!details.open && details !== target.parentElement) details.open = true;
        }
        return target;
    }
    const restoreFocus = (key) => (key ? reveal(controlOf(key)) : null)?.focus?.({ preventScroll: true });

    // Each section's renderer over its own reads: the queue's rows with their state, Background's state and kept services.
    const renderers = [
        ({ rows, census }, fresh) => renderQueue(rows?.queue, census, fresh),
        ({ state, kept }) => [activityConsciousnessHtml(state, {
            canTurn: Boolean(ws?.send && sections[1].fresh), canOpen: Boolean(openDashboardTab), reading: switchReading,
        }), ...keptServiceRows(kept)],
        renderSchedules,
    ];

    // One draw, from a read (`fresh`) or from the reads a section last drew whole: the place the owner is on now and the folds
    // they opened or closed meanwhile stay, and a work's row keeps the nodes of what it still says (its folds are the owner's).
    function draw(index, value, fresh) {
        const section = sections[index], focusedKey = controlKey(focusedControl());
        rememberDisclosure();
        patchMarkupRows(section.content, renderers[index](value, fresh));
        for (const el of section.content.querySelectorAll('details[data-open-key]')) el.toggleAttribute('open', isOpen(el.dataset.openKey, el.hasAttribute('open')));
        section.content.querySelectorAll('[data-activity-phase]').forEach((el) => paintTaskPhase(el, phaseViews.get(el.dataset.activityPhase), el.nextElementSibling));
        restoreFocus(focusedKey);
        section.drawn = value;
    }

    // Only the queue has task menus. Measure after both the rows and the status above them are in place.
    const redraw = (section, index) => {
        if (destroyed || !section.drawn) return;
        draw(index, section.drawn, false);
        refitTaskControlMenu(section.root);
    };

    // What comes or goes above the rows being read moves none of them (DESIGN principle 6). An engine's own hold on the
    // reader's row fails where rows are size containers (`.ui-row`), so the box follows the row in view that moved least.
    // A list at its top shows what came there.
    const box = mount.firstElementChild;
    function holdRows() {
        if (!(box.scrollTop > 0)) return () => {};
        const view = box.getBoundingClientRect();
        const seen = [...box.querySelectorAll('.activity-row')].map((row) => [row, row.getBoundingClientRect()])
            .filter(([, at]) => at.bottom > view.top && at.top < view.bottom);
        return () => {
            const [least = 0] = seen.filter(([row]) => row.getClientRects().length)
                .map(([row, at]) => row.getBoundingClientRect().top - at.top).sort((a, b) => Math.abs(a) - Math.abs(b));
            if (Math.abs(least) >= 1) box.scrollTop += least;
        };
    }

    const paintSection = (index, outcome) => {
        const section = sections[index], { root, status } = section, settle = holdRows();
        root.removeAttribute('aria-busy');
        try {
            if ('reason' in outcome) throw outcome.reason;
            section.fresh = true;
            draw(index, outcome.value, true);
            setInlineStatus(status, '');
        } catch (error) {
            // Last-known Background details may still help; an unread current switch provides no next action.
            section.fresh = false;
            if (index === 1) redraw(section, index);
            if (isStoreMigrating(error)) {
                setInlineStatus(status, 'Saved tasks are being upgraded…');
                migrationTimer ??= setTimeout(refresh, 700);
            } else {
                setInlineStatus(status, section.drawn
                    ? 'Could not refresh. Previously loaded values shown; current state is unknown. Reopen Activity to try again.'
                    : 'Could not load. Current state is unknown. Reopen Activity to try again.', 'error');
            }
            // A pending task detail can open its menu before the translation overlay's next frame.
            if (index === 0) translateNow(status);
        } finally {
            settle();
            refitTaskControlMenu(root);
        }
    };

    async function refresh({ confirmedState } = {}) {
        if (destroyed) return;
        clearTimeout(migrationTimer); migrationTimer = null;
        const revision = ++refreshRevision, order = nextRevisionOrder();
        // A refresh says nothing while it reads (aria-busy only): a line that came and went under each heading moved
        // every row below it (DESIGN principle 6). Only the first read and a failure speak.
        sections.forEach(({ root, status, drawn }) => {
            root.setAttribute('aria-busy', 'true');
            if (!drawn) setInlineStatus(status, 'Loading…');
        });
        // Share one read per endpoint. A Resume's queue and controls must not wait for schedules or kept services.
        stateRead = confirmedState ? Promise.resolve(confirmedState) : readStateJson();
        const queueRead = readQueue();
        // Apply accepted queue/state immediately so work controls, the per-census Close index and expired-helper Stop
        // rechecks see changes at once and renderQueue reuses the already-indexed census.
        const accept = (data) => { if (!destroyed && revision === refreshRevision) acceptQueue(data); };
        queueRead.then(accept, () => accept());
        stateRead.then((data) => { if (!destroyed && revision === refreshRevision) { newestState({ data, dispatchOrder: order }); acceptCensus(newestState()); } },
            () => { if (!destroyed && revision === refreshRevision) lastHelperCensus = null; });
        const reads = [
            Promise.allSettled([queueRead, stateRead]).then(([queue, state]) => {
                if (queue.status === 'rejected') throw queue.reason;  // an unreadable queue is unknown, never empty
                return { rows: queue.value, census: state.status === 'fulfilled' ? newestState() : null };
            }),
            Promise.allSettled([stateRead, getJson('/api/services/kept')]).then(([state, kept]) => {
                if (state.status === 'rejected') throw state.reason;  // Background reads the state; kept degrades to null
                return { state: state.value, kept: kept.status === 'fulfilled' ? kept.value : null };
            }),
            getJson('/api/schedules'),
        ];
        await Promise.all(reads.map(async (read, index) => {
            const outcome = await read.then((value) => ({ value }), (reason) => ({ reason }));
            if (destroyed || revision !== refreshRevision) return;
            paintSection(index, outcome);
            if (!index && again) void follow();
        }));
    }

    // Left open, Activity looks at the queue again with the states the page reads anyway (state_snapshots.js), one read at a
    // time and one more for all that came meanwhile. An open menu keeps its rows under the pointer: the next state draws.
    // Schedules and kept services keep their own reads.
    let again = false;
    const menuOpen = () => Boolean(sections[0].root.querySelector('[data-act][aria-expanded="true"]'));
    async function follow() {
        const { root } = sections[0];
        if (destroyed || menuOpen() || !isShown(mount)) return;
        if (root.hasAttribute('aria-busy')) { again = true; return; }
        const revision = refreshRevision;
        again = false;
        root.setAttribute('aria-busy', 'true');
        const outcome = await readQueue().then((rows) => ({ value: { rows, census: newestState() } }), (reason) => ({ reason }));
        if (destroyed || revision !== refreshRevision) return;  // a refresh asked since: its own rows are newer
        if (menuOpen()) root.removeAttribute('aria-busy');
        else {
            acceptQueue(outcome.value?.rows);
            paintSection(0, outcome);
        }
        if (again) void follow();
    }

    // The same bounded state read confirms Resume and supplies the work controls and row buttons on repaint.
    // No second GET; the queue can paint as soon as its own rows arrive.
    const resumeSettled = () => {
        refresh();
        return stateRead;
    };

    // A task control's afterAction: a Resume settles against the bounded read; every other action repaints through
    // the full refresh once its own effect has settled.
    const afterTaskControl = (action) => (action === 'resume' ? resumeSettled() : refresh());

    // One seam for every lifecycle button: the owner NAMES the action and why.
    // The server applies and audits it; nothing here infers a command from text.
    // Delete goes through here too — skipping its outcome would present a refused delete as a silent no-op.
    async function scheduleAction(id, action, reason, expectedHoldId = '', words = {}) {
        const outcome = await fetchJson(`/api/schedules/${encodeURIComponent(id)}/action`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action, reason, expected_hold_id: expectedHoldId, expected_assignment_revision: words.revision, history_only: words.historyOnly }),
        });
        const toast = scheduleOutcomeToast(action, outcome, words);
        if (toast) showToast(...toast);
        return outcome;
    }

    async function activate(btn) {
        if (!btn || destroyed || busy || btn.dataset.act === 'schedule-text') return;
        const act = btn.dataset.act;
        const id = btn.dataset.id || '';
        if (act === 'bg-open') { openDashboardTab?.('consciousness'); return; }
        if (act === 'bg-toggle' && btn.disabled) return;
        if (act === 'close-expired') {
            const current = lastCloseOffers.get(id) || '';
            if (current && current === btn.dataset.closeExpired) await closeExpiredAction(id, current, { settle: resumeSettled });
            return;
        }
        if (act === 'task-control') {
            if (btn.disabled || !btn.getClientRects().length) return;
            const hasHelperAttempt = Object.hasOwn(btn.dataset, 'helperExpiredAttempt');
            const helperAttempt = hasHelperAttempt ? Number(btn.dataset.helperExpiredAttempt) : null;
            const canStopHelper = (requireAnchor = true) => !destroyed && mount.isConnected !== false
                && (!requireAnchor || btn.isConnected !== false) && ws?.isConnected?.() !== false
                && Number.isSafeInteger(helperAttempt) && helperAttempt >= 0
                && confirmedHelperAttemptInQueue(lastQueue, lastHelperCensus, id) === helperAttempt;
            if (hasHelperAttempt && !canStopHelper(true)) return;
            // Read durable detail for pending cancel. Chat and Activity share the action contract
            // (including dismissal and escalation) in task_control_menu.js.
            let stored = null;
            try {
                stored = await getJson(`/api/tasks/${encodeURIComponent(id)}`);
            } catch (exc) {
                if (exc?.status !== 404) showToast(fmt('Could not refresh task state. {reason}', { reason: failureValue(exc) }), 'error');
            }
            if (hasHelperAttempt && !canStopHelper(true)) return;
            // A work's current episode offers that work's controls: Stop reaches every episode root still
            // running, Stop earlier attempt the earlier ones, each at the server's exact target. It offers
            // only those: a work that lists none opens nothing, never the generic menu below, whose Stop or
            // Resume a door that work does not list would refuse.
            const tail = btn.dataset.tailWork;
            const readWork = () => tail ? delegatedTailWorks(lastCensus).find((w) => w.work_id === tail && w.episode.task_id === id)
                : btn.dataset.root === '1' ? workOfEpisode(lastCensus, id) : null;
            const work = readWork();
            const cancelPending = taskCancelPending(stored);
            if (work) {
                const stillOffered = workMenuTargetGuard(workControls(work), { cancelPending, resume: true });
                const canAct = (action) => {
                    const current = readWork();
                    return !destroyed && mount.isConnected !== false && stillOffered(action,
                        current?.work_id && current.work_id === work.work_id ? workControls(current) : null);
                };
                openWorkControls(btn, work, { cancelPending, withResume: true, canAct, afterAction: afterTaskControl });
                return;
            }
            if (tail) return; // A vanished tail never falls back to the generic live-task menu.
            openTaskControlMenu(btn, {
                cancelPending,
                budgetPaused: btn.dataset.budgetPaused === '1',
                resume: !hasHelperAttempt && btn.dataset.resume === '1',
                returns: btn.dataset.returns === '1',
                // A child's Pause would not name its own tree (the server refuses it).
                wholeTree: !hasHelperAttempt && btn.dataset.root === '1',
                ...(hasHelperAttempt ? { actions: [ACTION_STOP_NOW], canAct: (action) => action === ACTION_STOP_NOW && canStopHelper(false) } : {}),
                busy: taskControlBusy(id),
                onAction: async (action) => {
                    busy = true;
                    let reread = false;
                    try {
                        if (action === ACTION_HURRY) {
                            // Local toast acknowledgement only — never a chat message.
                            await hurryTaskAction(id);
                            return;
                        }
                        if (action === ACTION_RESUME) {
                            // The task stays pending until its own bounded read has settled (the request owner holds it);
                            // the full repaint runs beside it, never inside the confirmation.
                            await resumeTaskAction(id, { settle: resumeSettled });
                            reread = true;
                            return;
                        }
                        // Stop targets the task and its live subtree, including the orchestrator's helpers.
                        // Refresh after the request: 202 leaves the intent pending (soft or immediate stop);
                        // 200 for immediate stop confirms teardown.
                        await requestStop(id, action);
                    } catch (exc) {
                        // A 404 is the documented completion race (the run
                        // finished on its own); the refresh tells that story.
                        if (exc?.status !== 404) {
                            showToast(fmt('Action failed: {error}', { error: exc?.message || exc }), 'error');
                        }
                    } finally {
                        busy = false;
                        if (!reread) await refresh();
                    }
                },
            });
            return;
        }
        const confirming = ['schedule-delete', 'schedule-assign', 'kept-stop'].includes(act);
        const switching = act === 'bg-toggle';
        const key = controlKey(btn);
        // Only a confirmed action reads again; a refused one returns the focus to this control as it stands by then, shown.
        const ask = (options) => openConfirmDialog({ ...options, returnFocus: () => reveal(controlOf(key)) });
        busy = true;
        const direct = !confirming && !switching;
        let shouldRefresh = direct, confirmedState;
        // Busy blocks a second action; focus the enabled opener for engines where a click does not focus it.
        if (direct) btn.disabled = true;
        else btn.focus({ preventScroll: true });
        try {
            if (act === 'kept-stop') {
                const name = btn.dataset.name || 'this service', captureOnly = btn.dataset.captureOnly === '1';
                const label = captureOnly ? 'Save outputs' : 'Stop';
                shouldRefresh = await ask({ title: fmt(captureOnly ? 'Save outputs {name}' : 'Stop {name}', { name }), body: keptStopConfirmBody(name, captureOnly),
                    confirmLabel: label, danger: true });
                if (!shouldRefresh) return;
                const receipt = await fetchJson(`/api/services/kept/${encodeURIComponent(id)}/stop`, {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ reason: captureOnly ? 'the owner retried saving its outputs from Activity › Background'
                        : 'the owner stopped it from Activity › Background' }),
                });
                sayKept(id, ...keptStopToast(receipt, name));
            } else if (act === 'schedule-delete' || act === 'schedule-assign') {
                const taking = act === 'schedule-assign', waits = btn.dataset.ownTime === '1';
                const noun = btn.dataset.note === '1' ? 'reminder' : 'schedule';
                const label = taking ? 'Make it my assignment' : 'Delete', revision = btn.dataset.revision;
                const body = !taking ? `Delete this ${noun}? It stays restorable for a while and is removed after the retention window once its work has settled. This does not cancel work already started.`
                    : noun === 'reminder' && waits ? 'Future reminders from “{name}” become your assignment and no longer wait for Consciousness to be on. It stays a reminder and starts no task. Its other settings and any hold on it stay as they are.'
                    : noun === 'reminder' ? 'Future reminders from “{name}” become your assignment. It stays a reminder and starts no task. Its other settings and any hold on it stay as they are.'
                    : btn.dataset.peer === '1' ? 'Future runs of “{name}” become your assignment. The linked letter, its limits and the existing Safety checks for Ouroboros’s own life stay in place. Other holds and runs already admitted stay as they are.' : waits ? 'Future runs of “{name}” become your assignment. They no longer wait for Consciousness to be on or use its autonomy setting and daily allowance. Future runs follow your Safety settings for assigned work. Other holds, saved work limits and runs already admitted stay as they are.'
                    : 'Future runs of “{name}” become your assignment and follow your Safety settings for assigned work. Other holds, saved work limits and runs already admitted stay as they are.';
                shouldRefresh = await ask({
                    title: taking ? label : `Delete ${noun}`, body,
                    bodyParams: taking ? { name: btn.dataset.name } : null, confirmLabel: label, danger: !taking,
                });
                if (!shouldRefresh) return;
                await scheduleAction(id, taking ? 'make_owner' : 'delete', `owner confirmed ${label} from Activity`, '', {
                    word: taking ? 'assignment' : 'delete', done: taking ? 'is now your assignment' : '', revision,
                });
            } else if (act === 'schedule-toggle') {
                // The button carries the action it means; a stale row cannot overwrite runtime fields.
                // The outcome speaks the pressed word (Enable sends `restore` and says "enabled").
                const action = btn.dataset.action === 'disable' ? 'disable' : 'restore';
                await scheduleAction(id, action, `owner chose ${action} from Activity`, btn.dataset.holdId || '',
                    { word: btn.textContent.trim().toLowerCase() || action, done: btn.dataset.done || '', historyOnly: btn.dataset.historyOnly === '1' || undefined });
            } else if (switching) {
                // The one switch (consciousness_switch.js): it names what changes, then sends the Dashboard's /bg.
                const enable = btn.dataset.enabled !== '1';
                switchReading = true;
                redraw(sections[1], 1);
                const done = () => {
                    switchReading = false;
                    redraw(sections[1], 1);
                    const current = controlOf(key);
                    if (current && !current.disabled && [null, document.body].includes(document.activeElement)) {
                        current.focus({ preventScroll: true });
                    }
                };
                shouldRefresh = await turnConsciousness(enable ? 'on' : 'off', { ws, onRead: done, ask });
                if (shouldRefresh && !destroyed) {
                    try {
                        confirmedState = await waitForConsciousnessPosition(enable, { signal: switchReads.signal });
                    } catch {
                        if (!destroyed) showToast(tr('consciousness.switch.unconfirmed', 'Could not confirm the new Consciousness setting.'), 'warning');
                    }
                }
            }
        } catch (exc) {
            if (act === 'kept-stop') sayKept(id, ...keptStopToast(exc?.body, btn.dataset.name));
            else if (exc?.status !== 404) showToast(fmt('Action failed: {error}', { error: exc?.message || exc }), 'error');
            shouldRefresh = true;
        } finally {
            busy = false;
            switchReading = false;
            if (direct) btn.disabled = false;
            if (shouldRefresh && !destroyed) await refresh({ confirmedState });
        }
    }

    // A longer caption can move Stop… during a press. Keep the original trigger, not the one now under a tap.
    const onClick = (event) => {
        if (destroyed || openTaskReference(event)) return;
        const btn = event.target.closest('[data-act]');
        if (btn?.dataset.act !== 'task-control') return activate(btn);
    };
    mount.addEventListener('click', onClick);
    const unbindTaskPress = bindOptionPress(mount, '[data-act="task-control"]', activate);

    // Its row chosen or the Dashboard shown (a visit sends no tab event, as Costs' return): once the navigation settles, as
    // a jump names its page right after the visit, Activity reads if its panel has a box (it is the page in front; one
    // column's list draws none). A jump's two events read once.
    let settling = false;
    const shown = (event) => {
        if (settling || (event?.detail?.tab !== 'activity' && event?.detail?.page !== 'dashboard')) return;
        settling = true;
        queueMicrotask(() => { settling = false; if (isShown(mount)) refresh(); });
    };
    // Its words are said here, never by the page overlay (`said`): a dictionary that arrives says what each section drew again.
    const resay = () => sections.forEach(redraw);
    const listeners = [['ouro:dashboard-subtab-shown', shown], ['ouro:page-shown', shown], ['ouro:language-changed', resay]];
    listeners.forEach(([type, fn]) => window.addEventListener(type, fn));
    const unfollow = stateSnapshots ? whileWorking(stateSnapshots, follow, rowsStand) : () => {};

    return { refresh, destroy() {
        destroyed = true;
        unfollow();
        switchReads.abort();
        unbindTaskPress();
        mount.removeEventListener('click', onClick);
        lastQueue = null;
        lastCensus = lastHelperCensus = null;
        lastCloseOffers = new Map();
        lastExpiredIds = new Set();
        clearTimeout(migrationTimer);
        listeners.forEach(([type, fn]) => window.removeEventListener(type, fn));
    } };
}
