// The sidebar pill opens Dashboard → Updates, the one place that verifies and applies a plan (owner 2026-08-31).
// It shows the running stage, then a failed or unconfirmed attempt until dismissed (3A, #1818), else the offer
// from the last check, including boot's. Confirmed success lives only in Updates so a new offer shows (1B).
// Without a pill, once status confirms the check is available, pressing the version runs the panel's own check
// (owner 21.11, apiClient.updateCheck, one in flight per channel selection). The reply takes the pill's place.

import { apiClient, updateStrategyForPlan } from './api_client.js';
import { SHELL_ICONS, fluentIcon } from './page_icons.js';
import { errorWords } from './ui_primitives.js';
import { fmt, tx as hostSentence, withPassiveLookups } from './i18n.js';
import { durationLabel, formatBytes } from './storage_format.js';
import { createUpdateAnnouncement, sayUnsavedCheck } from './update_announcement.js';

// Fail-soft wrapper around the api_client update helpers (the pill must never throw the app).
async function safe(fn) {
    try {
        return await fn();
    } catch {
        return null;
    }
}

// The capsule says one word (owner Q6=A; the concept of 21.11: «Обновить», no number): the versions and commit hashes
// stay in Dashboard → Updates and in the capsule's title, where updatePillDetail puts them.
export function updatePillText() {
    return 'Update';
}

// The capsule's look (owner 8.12, «Метка в конце строки»): a flat tone capsule at the end of the version's line, the
// glyph of what it says beside its line word (updatePillWord), its sentence the title. Each state the owner treats
// differently has its own glyph: an update on offer the arrow up, its local caveat and a concluded
// failure or uncertainty a warning (their tones are the capsule's), a stage the sync arrows, a needed restart, the
// owner's step, the restart arrow (a reviewed resolution whose merge committed included), and a reviewed resolution
// that stopped short of a conclusion (its gate blocked, its local work awaiting recovery, or its transaction gone from
// the assisted phases) the bell: nothing runs and nothing concluded, so it is neither the stage's arrows nor an
// outcome's warning, and like a stage it has no close. Pressed, it opens Dashboard → Updates, which says the state in
// full.
const PILL_GLYPHS = Object.freeze({
    offer: ['arrow-up', 'regular'], caveat: ['warning', 'filled'],
    outcome: ['warning', 'filled'], stage: ['arrow-sync', 'filled'], restart: ['arrow-clockwise', 'regular'],
    unresolved: ['alert', 'filled'],
});

// The capsule keeps the short state word legible when a narrow drawer has to ellipsize the version beside it.
// Its title and accessible description give the full state. Every stage is `Updating…` but the rollback's.
const PILL_WORDS = Object.freeze({
    'Restoring version…': 'Restoring…', 'Restart needed': 'Restart', 'Update not concluded': 'Unfinished',
    'Update outcome unconfirmed': 'Unclear',
});
export const updatePillWord = (words, kind) => PILL_WORDS[words]
    || (kind === 'stage' ? 'Updating…' : kind === 'outcome' ? 'Failed' : words);

/** Whether a status could not say what the last whole read offered (a failed check, a status the server could not
 *  read): it ends no standing offer; an attempt or transaction at work does say. `boot_deferred` is no such gap: it
 *  says this serving generation's boot left Update alone (restart reconciliation, updates.js), while the status still
 *  carries its own check, so a read that says no update ends the offer and a verified one announces. */
export const announcementUnread = (status, { proven = true } = {}) => Boolean(status)
    && !(updateCheckoutUnverified(status) || status.update_tx?.active || status.update_progress?.active)
    && (statusReadFailed(status) || status.check_ok === false || !proven);

/** Whether a read itself establishes what its channel offers: a completed check (`check_ok: true`) or a cache-proven
 *  passive one (its own `checked_at`). A passive read whose cache could not establish availability (`check_ok` null,
 *  no stamp, `official_status_requires_check`) says nothing of an offer, and neither does a check that failed: a
 *  stamp such an answer can carry is the one the check that minted it left, never its own finding. The row's merged
 *  reading may still hold the stamp of an earlier check (mergeRead), so the proof is read from the read as it
 *  arrived, never from the merge. */
export const readProvesOffer = (status) => Boolean(status) && !statusReadFailed(status) && status.check_ok !== false
    && (status.check_ok === true || Boolean(String(status.checked_at || '').trim()));

// Work, an owed restart or a shown attempt with no identifiable build supersedes the whole offer.
function attemptBlocksAllOffers(status, attempt, shown) {
    const progress = status?.update_progress;
    return Boolean(status?.update_tx?.active || progress?.active
        || (progress?.restart_required && progress.current_generation !== false)
        || (attempt && !attempt.terminal)
        || (shown && !String(progress?.target_sha || '').trim()));
}

/** Verified commit eligible for a one-time arrival toast, or '' when unverified, stale, active, already running, or
 *  matching the retained attempt's target; a newer target still announces over an older failure. */
export function announceableTarget(status, attempt = null, shown = false) {
    if (!status || status.available !== true || !updatesOffered(status) || status.check_ok === false || statusReadFailed(status) || status.update_tx?.active) return '';
    const checkedAt = String(status.checked_at || '').trim(), checkedTarget = String(status.checked_target_sha || '').trim(), latestSha = String(status.latest_sha || '').trim();
    const requiresCheck = !status.from_cache && Array.isArray(status.warnings) && status.warnings.includes('official_status_requires_check');
    if ((status.check_ok !== true && (requiresCheck || !checkedAt || !checkedTarget)) || (status.from_cache === true && (!checkedAt || !checkedTarget))) return '';
    if (status.latest_sha === '' || (checkedTarget && latestSha && checkedTarget !== latestSha)) return '';
    const target = checkedTarget || latestSha;
    if (!target || (typeof status.behind === 'number' && status.behind <= 0)) return '';
    const [currentSha, runningSha] = [status.current_sha, status.running_sha].map((v) => String(v || '').trim());
    if ((currentSha && target === currentSha) || (runningSha && target === runningSha)) return '';
    if (attemptBlocksAllOffers(status, attempt, shown) || target === String(status.update_progress?.target_sha || '').trim()) return '';
    return target;
}

/** An unread status at rest can keep arrivals; sync separately retires the build named by a concluded attempt. */
export function arrivalReading(status, attempt, shown, { proven = true } = {}) {
    const target = announceableTarget(status, attempt, shown);
    return { target,
        keepsOffer: !target && updatesOffered(status) && announcementUnread(status, { proven })
            && !attemptBlocksAllOffers(status, attempt, shown) };
}

export function updatePillDetail(status = {}) {
    const currentVersion = String(status.current_version || '');
    const latestVersion = String(status.latest_version || '');
    const currentSha = String(status.current_short_sha || status.current_sha || '').slice(0, 8);
    const latestSha = String(status.latest_short_sha || status.latest_sha || '').slice(0, 8);
    if (currentVersion && latestVersion && currentVersion === latestVersion) {
        return currentSha && latestSha ? fmt('Update {from} → {to}', { from: currentSha, to: latestSha })
            : latestSha ? fmt('Update available · {commit}', { commit: latestSha }) : hostSentence('Update available');
    }
    const current = currentVersion || currentSha;
    const latest = latestVersion || latestSha;
    return current && latest ? fmt('Update {from} → {to}', { from: current, to: latest }) : hostSentence('Update available');
}

/** What an available update brings, in owner words (DESIGN principle 7): its versions, else its count of new changes;
 *  the commits they name are the record's (the Updates page's chips, the Apply dialog's Details). */
export function updateTarget(status = {}) {
    const current = status.current_version || 'unknown';
    const latest = status.latest_version || 'unknown';
    return latest !== current ? `${current} → ${latest}`
        : status.behind ? `${status.behind} new ${status.behind === 1 ? 'change' : 'changes'}` : latest;
}

// The Apply dialog's title names the versions only when the status read names the very range preflight pinned and both
// its versions are readable (never "unknown"); otherwise it is neutral, and the pinned commits lead its Details.
export const applyTitle = (status = {}, plan = {}) => (plan.base_sha && (status.running_sha ?? status.current_sha) === plan.base_sha
    && (status.checked_target_sha || status.latest_sha) === plan.target_sha && status.current_version && status.latest_version ? `Update: ${updateTarget(status)}` : 'Update');

// Shared preflight verification for the ONE apply surface (consumed by
// web/modules/updates.js): never lets an unverified plan reach updateApply.
export function verifiedUpdatePlan(preflight) {
    const plan = preflight?.merge_plan;
    if (!plan || typeof plan !== 'object') return null;
    const strategy = updateStrategyForPlan(plan);
    if (
        !strategy
        || !plan.base_sha
        || !plan.target_sha
        || !Number.isInteger(plan.local_dirty_count)
        || plan.local_dirty_count < 0
    ) return null;
    return { plan, strategy };
}

// The retained attempt's before/after samples as labelled rows of its Last attempt (owner 25.10: A). Only a number
// is a measurement: a zero says so, never an absent value, and a value the sample did not record leaves its row out
// (the raw record under the rows keeps its null). Sizes and durations read as the other Dashboard tabs write them
// (storage_format.js). Peak RSS keeps its word; lifetime CPU time and one interval's share are separate rows. The
// first model call names each wait it has: from the message's acceptance (a boot wait included) where measured, else
// why not, and the handler's own; a sample from before that (no owner_wait_sec) holds the handler's alone; never an
// answer's time. Each side is one recorded sample: history, never a verdict about the update.
const measured = (value, format) => (typeof value === 'number' ? format(value) : '');
const overrunWords = (overruns) => (overruns && typeof overruns === 'object' ? Object.entries(overruns)
    .map(([duty, count]) => `${duty.replace(/[-_]/g, ' ')} ×${count}`).join(', ') || 'none' : '');

function firstCallWords(direct) {
    const task = direct?.task_id ? [fmt('task {id}', { id: direct.task_id })] : [];
    if (direct?.dispatch === 'response_only') return [hostSentence('Response confirmed, send time unknown'), ...task].join(' · ');
    const seconds = direct?.seconds;
    const handler = Number.isFinite(seconds) && seconds >= 0 ? durationLabel(seconds) : '';
    if (!handler) return '';
    const wait = direct.owner_wait_sec;
    const owner = !direct.resumed && Number.isFinite(wait) && wait >= seconds ? durationLabel(wait) : '';
    const from = !('owner_wait_sec' in direct) ? [] : [owner ? fmt('{wait} from acceptance', { wait: owner })
        : hostSentence(direct.resumed ? 'resumed turn, wait from acceptance not measured' : 'wait from acceptance unknown')];
    return [...from, fmt('handler {time}', { time: handler }),
        ...(direct.dispatch === 'unobserved_call_start' ? [hostSentence("send not observed, timed to the call's start")] : []),
        ...(direct.dispatch === 'engine_dispatch_observed' ? [hostSentence('to observed engine dispatch start')] : []), ...task].join(' · ');
}

function utcOffset(date) {
    const minutes = -date.getTimezoneOffset();
    const whole = Math.abs(minutes);
    const rest = whole % 60;
    return `UTC${minutes < 0 ? '-' : '+'}${Math.floor(whole / 60)}${rest ? `:${String(rest).padStart(2, '0')}` : ''}`;
}

function sampleRows(sample) {
    if (!sample) return [{ label: 'Sample', value: 'unobserved' }];
    const when = attemptTime(sample.observed_at);
    const percent = measured(sample.cpu_percent, (value) => `${value.toFixed(1)} %`);
    const interval = measured(sample.cpu_interval_seconds, durationLabel);
    return [
        { label: 'Source', value: sample.source_sha || 'unknown source', authored: Boolean(sample.source_sha) },
        // The local minute to read; the exact recorded stamp is the raw record's.
        { label: 'Observed', value: when ? `${when} ${utcOffset(new Date(sample.observed_at))}` : sample.observed_at || 'unknown time' },
        { label: `RSS${sample.rss_measure === 'peak' ? ' peak' : ''}`, value: measured(sample.rss_bytes, formatBytes) },
        { label: 'CPU time, process lifetime', value: measured(sample.cpu_seconds, durationLabel) },
        // One measured half of the share still says which half is missing.
        { label: 'CPU share, sample interval',
            value: percent || interval ? fmt('{share} over {interval}', { share: percent || hostSentence('unobserved'), interval: interval || hostSentence('unobserved') }) : '' },
        { label: 'Duty overruns', value: overrunWords(sample.duty_overruns) },
        { label: 'Direct message to first model call', value: firstCallWords(sample.direct_message_first_dispatch), said: true },
    ].filter((row) => row.value);
}

/** `after_update` as rows: each side's heading (`head`), then its `{label, value}` rows; [] without facts. */
export function afterUpdateRows(facts) {
    if (!facts) return [];
    return [['before', 'Before the update'], ['after', 'After the update']].flatMap(([side, name]) => {
        const sample = facts[side] || null;
        return [{ head: sample ? `${name} (recorded sample, server process)` : name }, ...sampleRows(sample)];
    });
}

// The executor's real stages (no percentages or timers): the panel headline, and the pill's shorter word.
export const UPDATE_STAGE_LABELS = {
    draining_writers: 'Finishing current work…',
    stopping_workers: 'Stopping worker processes…',
    stopping_services: 'Stopping services…',
    preparing: 'Preparing the update…',
    applying: 'Applying the update…',
    checking: 'Checking the update and dependencies…',
    rolling_back: 'Restoring the previous version…',
    restart_requested: 'Restart requested…',
};

const PILL_STAGES = {
    draining_writers: 'Finishing work…',
    stopping_workers: 'Stopping work…',
    stopping_services: 'Stopping services…',
    preparing: 'Preparing update…',
    applying: 'Applying update…',
    checking: 'Checking update…',
    rolling_back: 'Restoring version…',
    restart_requested: 'Restart requested…',
};

// ONE relative-time vocabulary for this panel: the same four buckets carry the
// "checked …" age on the action row and the "written …" age on the letter, so
// two ages on one card can never disagree about what "3 h ago" means.
export function relativeAge(iso) {
    if (!iso) return '';
    const then = Date.parse(iso);
    if (Number.isNaN(then)) return '';
    const minutes = Math.max(0, Math.round((Date.now() - then) / 60000));
    if (minutes < 2) return 'just now';
    if (minutes < 90) return `${minutes} min ago`;
    const hours = Math.round(minutes / 60);
    if (hours < 36) return `${hours} h ago`;
    return new Date(then).toISOString().slice(0, 10);
}

export function progressVerdict(data, base) {
    const progress = data.update_progress;
    if (!progress?.operation_id || progress.current_generation === false) return null;
    if (progress.active || progress.result === 'restart_requested') {
        return {
            ...base, state: progress.result === 'restart_requested' ? 'restarting' : 'updating',
            tone: 'neutral',
            headline: UPDATE_STAGE_LABELS[progress.stage] || 'Updating…',
            hint: progress.stage_started_at ? `Stage started ${relativeAge(progress.stage_started_at)}.` : '',
            action: { id: 'update', label: 'Updating…', disabled: true },
        };
    }
    if (progress.result === 'restart_required') {
        return { ...base, state: 'restart_required', tone: 'warn',
            headline: 'The update needs a restart that could not be requested automatically.',
            hint: progress.error || 'Restart Ouroboros to finish.', reported: Boolean(progress.error),
            action: { id: 'restart', label: 'Restart now' } };
    }
    if (progress.result === 'failed' && progress.restart_required) {
        const busy = progress.outcome === 'not_applied' ? writerRefusal(progress) : '';
        return { ...base, state: 'restart_needed', tone: 'error', headline: 'The update did not complete.',
            hint: busy || progress.error || 'Restart Ouroboros before trying again.', reported: Boolean(busy || progress.error), composed: Boolean(busy),
            action: { id: 'restart', label: 'Restart now' } };
    }
    return null; // Retained conclusions do not hide the next explicitly requested action.
}

// Only the server concludes an attempt; a reconnect, a version or a SHA never does. A word for the pill is the
// outcome's claim to wear it: a confirmed success has none (owner 1B), so its record stays in the panel alone.
const OUTCOMES = {
    applied: { tone: 'ok', pill: '', headline: 'Update completed.' },
    not_applied: { tone: 'error', pill: 'Update not applied', headline: 'No update was applied.' },
    rolled_back: { tone: 'error', pill: 'Previous version restored',
        headline: 'The update failed; the previous version was restored.' },
    failed: { tone: 'error', pill: 'Update failed', headline: 'The update did not complete.' },
    unknown: { tone: 'neutral', pill: 'Update outcome unconfirmed', headline: 'The last update outcome is unconfirmed.' },
};

const UNKNOWN_REASONS = {
    startup_unconfirmed: 'The restarted server did not confirm its startup checks.',
    running_source_mismatch: 'The running version is not the commit this update landed.',
    record_unreadable: 'The saved record of the last attempt could not be read.',
    state_unreadable: 'The saved state could not be read, so the last attempt is unknown.',
};

// A boot recovery that reported its own rollback unfinished. The retry comes from this reason, never from the branch's
// text, and only while that attempt's transaction is still open; it is no Restart or Restore control.
export const RECOVERY_RETRY = 'Quit and reopen the desktop app, or restart the server process for a web deployment, '
    + 'to retry the recovery.';
export const ASSISTED_RECOVERY_TITLE = 'Update recovery is on hold.';
const FAILED_REASONS = {
    rollback_incomplete: { pill: 'Update recovery incomplete',
        headline: 'The update failed, and restoring the previous version did not finish.' },
};

// supervisor/update_merge._ASSISTED_PHASES (pinned by a source test): only these are a reviewed resolution at work.
const ASSISTED_PHASES = new Set(['materializing_assisted', 'assisted_resolution', 'committing_assisted']);
// supervisor/update_merge.MARKER_CLEANUP_RETRY_PHASE: the transaction recorded its completion (a finished rollback
// awaiting its restart included) and only cleanup is left, so an earlier unfinished report is history.
const COMPLETION_RECORDED_PHASE = 'marker_cleanup_retry';
// Every lane (an ordinary merge, a Replace, supervisor/update_merge.managed_assisted_postcommit) records this phase
// with `pre_restart_smoke: pending` BEFORE its dependency and import check and `passed` after; a failed check rolls
// the update back. ouroboros/server_restart._RESTARTABLE_UPDATE_PHASES admits the phase, so it alone proves nothing.
const RESTART_READY_PHASE = 'pending_boot_smoke';
export const UPDATE_QUEUE_WAIT = 'The update check is waiting for the saved task queue.';

/** Whether an update transaction phase is a reviewed resolution at work: the one reading for panel and record. */
export function assistedUpdatePhase(phase) {
    return ASSISTED_PHASES.has(String(phase || ''));
}

export function assistedBootWait(tx, kind) {
    if (!tx?.active || !assistedUpdatePhase(tx.phase) || tx.local_work_recovery) return null;
    if (kind !== 'assisted_provider' && kind !== 'assisted_dispatch') return null;
    return { headline: 'Update recovery is waiting to continue.', hint: kind === 'assisted_provider'
        ? 'Set up a model provider in Settings so update recovery can continue.'
        : 'Ouroboros will continue when it is ready to start tasks.' };
}

/** The one reading, for the rail and Dashboard → Updates, of what an active transaction waits for before the ordinary
 * restart: `ready` once its own check passed; `checking` until then (running, or stopped until the next start reruns
 * it); `unknown` when it does not say (an older record or server); '' outside that phase or while its local work awaits
 * recovery (`local_work_recovery`, when the restart defers to keep the files), which keeps its own reading. `waiting`
 * is a boot already serving the landed commit, held before its post-update check. The apply's
 * own `restart_required` answer is read beside this, never from it. */
export function updateRestartReadiness(tx, bootWaiting = '') {
    if (!tx?.active || tx.phase !== RESTART_READY_PHASE || tx.local_work_recovery || tx.assisted_recovery_held) return '';
    if (bootWaiting === 'saved_queue') return 'waiting';
    const smoke = tx.pre_restart_smoke;
    return smoke === 'passed' ? 'ready' : smoke === 'pending' ? 'checking' : 'unknown';
}

/** The still-active transaction this attempt is bound to (its `tx_attempt_id`), else null. */
export function boundUpdateTx(progress, tx) {
    return tx?.active && tx.attempt_id && tx.attempt_id === progress?.tx_attempt_id ? tx : null;
}

/** The attempt's one concluded reading: its outcome; a record without the field (an older shape) that failed is a failure. */
export function attemptOutcome(progress) {
    return progress?.outcome || (!progress?.active && progress?.result === 'failed' ? 'failed' : '');
}

function recoveryReport(progress) {
    return attemptOutcome(progress) === 'failed' ? FAILED_REASONS[progress.reason] || null : null;
}

/** A bound attempt whose boot recovery reported its rollback unfinished, still the transaction's state: its words, else null. */
export function unfinishedRecovery(progress, tx) {
    const known = recoveryReport(progress);
    const bound = boundUpdateTx(progress, tx);
    return known && bound && bound.phase !== COMPLETION_RECORDED_PHASE ? known : null;
}

const REFUSALS = {
    release_moved: 'The update changed after it was prepared.',
    late_local_changes: 'Local files changed while the update was starting.',
    replace_not_applied: 'Git refused the first checkout step.',
};

const heldHere = (progress) => Boolean(progress.restart_required && progress.current_generation !== false);

// Both the refusal and its retained record use this timeout snapshot. Old servers gave ids alone
// and could suggest pausing Presence. Never infer the kind of turn from the spelling of its id.
// The words name kinds of work, the Details under them keep the ids. `brief`: a notice beside those Details.
export function writerRefusal(progress, { brief = false } = {}) {
    const blockers = Array.isArray(progress.blockers) ? progress.blockers.map(String) : [];
    if ((progress.reason && progress.reason !== 'update_writer_fence_blocked') || !blockers.length
            || !blockers.every((item) => item.startsWith('active:'))) return '';
    const ids = blockers.map((item) => item.slice('active:'.length));
    const rows = ids.map((id) => progress.active_writers?.[id]);
    const typed = rows.every(Boolean);
    const held = heldHere(progress);
    if (held && !typed && !brief) return '';  // only the server's own sentence tells what an older hold left
    const labels = rows.map((row, i) => (!row ? ids[i] : hostSentence(row.executor === 'inline_call' ? 'Live call'
        : row.kind === 'presence' ? 'Presence' : row.kind === 'direct_chat' ? 'Chat' : 'Work')));
    const counts = new Map();
    for (const label of labels) counts.set(label, (counts.get(label) || 0) + 1);
    const work = [...counts].map(([label, n]) => n > 1 ? `${label} ×${n}` : label).join(', ');
    const parts = [brief && !typed ? hostSentence('Work was still finishing.')
        : fmt(progress.active_writers ? 'Work was still active: {work}.' : 'Work was still finishing: {work}.', { work })];
    if (!brief && progress.work_stop === 'none' && progress.concluded_by === 'executor') {  // the executor's own proof
        parts.push(hostSentence('This attempt stopped no running work.'));
    }
    // The snapshot names the turn, never whether it waits for an answer or Resume. A live call asks aloud.
    const turns = rows.filter((row) => row && row.executor !== 'inline_call');
    if (!held && turns.some((row) => row.kind === 'direct_chat')) parts.push(hostSentence('If you paused the chat, resume it.'));
    parts.push(hostSentence(held ? 'New work is held. Restart Ouroboros to continue.'
        : turns.length ? 'Answer any open question, then try again when the work finishes.' : 'Try again when it finishes.'));
    return parts.join(' ');
}

// Only turns awaiting their start refused the stop: the server's sentence already says why and what to do.
export const awaitsStart = ({ reason, blockers }) => reason === 'update_writer_fence_blocked' && Array.isArray(blockers)
    && blockers.length > 0 && blockers.every((item) => String(item).startsWith('conversation_handoff:'));

// Its sentences share a line with the record's names, branches and errors: each is said here, and the line keeps the overlay out.
function attemptText(progress, recovery = false, saidAbove = '') {
    const parts = [], refusal = progress.outcome === 'not_applied' ? writerRefusal(progress) : '';
    if (progress.outcome === 'not_applied') {
        parts.push(refusal || (REFUSALS[progress.reason] ? hostSentence(REFUSALS[progress.reason]) : progress.error));
    } else if (progress.outcome === 'unknown') {
        parts.push(hostSentence(UNKNOWN_REASONS[progress.reason]
            || 'No completion record arrived; the running version alone does not establish the outcome.'));
    } else if (progress.outcome === 'applied') {
        parts.push(hostSentence('The restarted server confirmed this update.'));
    } else if (!recovery) {
        parts.push(progress.error);
    }
    // A refused stop's own sentence, once shown, already says what became of the work and whether to restart.
    const told = progress.reason === 'update_writer_fence_blocked' && progress.error && parts.includes(progress.error);
    if (progress.work_stop === 'invoked' && !told) parts.push(hostSentence('Running work may have been interrupted.'));
    if (heldHere(progress) && !told && !refusal) parts.push(hostSentence('Ouroboros needs a restart before updates can continue.'));
    if (progress.keep_branch) parts.push(fmt('Your local commits are kept on branch {branch}.', { branch: progress.keep_branch }));
    if (progress.stash_note && !recovery) parts.push(progress.stash_note);
    return parts.filter((part) => part && part !== saidAbove).join(' ');
}

function attemptDetails(progress, outcome) {
    const rows = [];
    const add = (label, value, authored = false) => {  // `authored`: an id, a branch, an error, not a word of the page
        if (value) rows.push({ label, value: String(value), ...(authored && { authored }) });
    };
    add('Base', String(progress.base_sha || '').slice(0, 12), true);
    add('Target', String(progress.target_sha || '').slice(0, 12), true);
    // The executor's stage in its own words (the progress label without its ellipsis); an unknown stage keeps its name.
    add('Stage', progress.stage ? (UPDATE_STAGE_LABELS[progress.stage] || progress.stage).replace(/…$/, '') : (outcome ? 'not started' : ''));
    add('Outcome', outcome);
    add('Reason', progress.reason);
    add('Blocked by', (Array.isArray(progress.blockers) ? progress.blockers : []).map((item) => {
        const row = progress.active_writers?.[String(item).replace(/^active:/, '')];
        return row ? `${item} (${Object.entries(row).map(([key, value]) => `${key === 'chat_id' ? 'source chat_id' : key}: ${value}`).join(', ')})` : item;
    }).join(', '), true);
    // The reading above replaces this refusal's sentence: an earlier server's advised a pause Presence does not have,
    // and a held gate's restart is over once another server runs. Its codes and ids stay in the rows here.
    if (outcome !== 'not_applied' || heldHere(progress) || !writerRefusal(progress)) add('Error', progress.error, true);
    if (outcome === 'failed' && FAILED_REASONS[progress.reason]) add('Recovery note', progress.stash_note, true);
    add('Saved local work', progress.keep_branch, true);
    add('Concluded by', { executor: 'this update', boot: 'the restarted server' }[progress.concluded_by]);
    return rows;
}

/** Restore has no retained attempt. Keep the refusal here until cleared, repainting only its advice on a dictionary change. */
export function mountRestoreRefusal(section, rowHtml) {
    let body;
    return (next = body, reveal = false) => {
        const fresh = body !== next;
        body = next?.reason === 'update_writer_fence_blocked' ? next : null;
        section.hidden = !body;
        if (!body) {
            if (fresh) section.textContent = '';
            return '';
        }
        const message = writerRefusal(body, { brief: true }) || body.error;
        const text = [message, body.stash_note].filter(Boolean).join(' ');
        if (fresh) {
            const rows = attemptDetails(message === body.error ? { ...body, error: '' } : body, '');
            section.innerHTML = `<details class="ui-disclosure updates-attempt-details"><summary><span class="updates-attempt-line"><time>Last restore · ${attemptTime(Date.now())}</time>`
                + `<span class="ui-status" data-tone="error">No version was restored.</span></span></summary><dl class="dashboard-facts">${rows.map(rowHtml).join('')}</dl></details>`
                + '<p class="updates-hint" data-i18n-skip></p>';
            if (reveal) section.closest('details').open = true;
        }
        const hint = section.querySelector('p');
        if (hint.textContent !== text) hint.textContent = text;
        return text;
    };
}

/**
 * One reading of the retained attempt for the pill and the panel: the stage while it runs, then the
 * server's conclusion or its named uncertainty. `tx` is the same status read's `update_tx`. `null` when
 * there is no attempt to show. `saidAbove`: the panel's own hint, which this server's refusal may already be.
 */
export function updateAttemptView(progress, tx = null, { showRecoveryInstruction = true, saidAbove = '', bootWaiting = '', checkoutUnverified = false } = {}) {
    if (!progress || typeof progress !== 'object' || !progress.operation_id) return null;
    const key = attemptOutcome(progress);
    const base = {
        id: String(progress.operation_id),
        // The attempt record's own target, whatever the status's check fields say of the offer: what the attempt
        // concluded for, distinct from the checked target it may share a status with.
        targetSha: String(progress.target_sha || '').trim(),
        when: String(progress.outcome_at || progress.stage_started_at || progress.started_at || ''),
        details: attemptDetails(progress, key),
    };
    const retention = progress.retention_unconfirmed ? hostSentence('This observation could not be saved and may be unavailable after restart.') : '';
    const outcome = OUTCOMES[key];
    const bound = boundUpdateTx(progress, tx);
    const bootWait = checkoutUnverified ? null : assistedBootWait(bound, bootWaiting);
    if (outcome && !progress.active) {
        const recovery = recoveryReport(progress);
        // A later recorded completion of the bound transaction outdates "did not finish"; its record stays failed.
        const named = recovery && bound?.phase !== COMPLETION_RECORDED_PHASE ? recovery : outcome;
        // Exact diagnostics stay in Details, including an older note's retry wording. The current action is said once:
        // here, unless the panel gives it. A live assisted wait of this transaction takes the reopen retry's place.
        const instruction = showRecoveryInstruction && unfinishedRecovery(progress, tx) ? hostSentence(bootWait?.hint ?? RECOVERY_RETRY) : '';
        return { ...base, terminal: true, tone: outcome.tone, pill: named.pill, headline: named.headline, says: 'outcome',
            restoreTarget: key === 'applied' ? String(progress.base_sha || '') : '',
            text: [attemptText({ ...progress, outcome: key }, Boolean(recovery), saidAbove), instruction, retention].filter(Boolean).join(' '),
            ...(recovery && bootWait ? { bootWaiting } : {}) };
    }
    // Not concluded: this server's stage, a restart it needs, a reviewed resolution, or a later server's checks.
    const stage = String(progress.stage || '');
    const here = progress.active || progress.current_generation !== false;
    const assisted = progress.result === 'assisted_started';
    // Local work awaiting recovery outranks the phase it left behind, as in Dashboard → Updates: no work goes on and the
    // in-app restart defers, so it is neither the stage nor the restart.
    const local = Boolean(bound?.local_work_recovery);
    const assistedHold = bound?.assisted_recovery_held === true;
    const held = assistedHold || (checkoutUnverified && !progress.active);
    const resolving = assistedUpdatePhase(bound?.phase) && !local && !held;
    // A reviewed resolution whose merge committed needs the restart any update does once its own check passed. Its own
    // transaction says so, whichever server recorded the start; the headline is the panel's own sentence, so
    // Dashboard → Updates says it once. Until that check passes it is the check's stage, as an ordinary update's is.
    const readiness = held ? '' : updateRestartReadiness(bound, progress.current_generation === false ? bootWaiting : '');
    const waiting = readiness === 'waiting';
    const ready = assisted && readiness === 'ready';
    const checking = assisted && readiness === 'checking';
    const restart = !waiting && !held && progress.result === 'restart_required' && Boolean(here);
    const [pill, headline] = held ? ['Update not concluded', assistedHold ? ASSISTED_RECOVERY_TITLE : 'This update has not concluded yet.']
        : bootWait ? ['Waiting…', bootWait.headline] : waiting ? ['Finishing update…', UPDATE_QUEUE_WAIT]
        : ready ? ['Restart needed', 'An update is waiting for a restart to finish.']
        : checking ? [PILL_STAGES.checking, UPDATE_STAGE_LABELS.checking]
        : assisted
            // A resolver start whose transaction left the assisted phases without awaiting its restart (cleanup retry,
            // local work to recover, a rollback or gate block, a check it does not record) is not a resolution at work,
            // and nothing here says how it ended.
            ? (resolving ? ['Resolving update…', 'A reviewed resolution owns this update.']
                : ['Update not concluded', 'This update has not concluded yet.'])
            : restart
                ? ['Restart needed', 'The update needs a restart to finish.']
                : here
                    ? [PILL_STAGES[stage] || 'Updating…', UPDATE_STAGE_LABELS[stage] || 'Updating…']
                    : ['Confirming update…', 'Waiting for the restarted server to confirm the update…'];
    // The capsule's glyph follows these words (PILL_GLYPHS): work going on (its check included) is the stage, the
    // restart the owner's step, and a resolution neither at work, nor awaiting its restart, nor concluded its own
    // unresolved mark.
    const says = held || bootWait ? 'unresolved'
        : ready || restart ? 'restart' : assisted && !resolving && !checking && !waiting ? 'unresolved' : 'stage';
    return { ...base, terminal: false, tone: 'neutral', pill, headline,
        text: [showRecoveryInstruction && bootWait && hostSentence(bootWait.hint), retention].filter(Boolean).join(' '), says,
        ...(waiting || bootWait ? { bootWaiting } : {}) };
}

/** A request that never reached Ouroboros in owner words (errorWords); the server's own words are kept as they are. */
export const failureWords = (err) => (err instanceof TypeError && err.response === undefined
    ? hostSentence(errorWords(err).text) : String(err?.message || err));

export function attemptTime(value) {
    const date = new Date(value);
    if (!value || Number.isNaN(date.getTime())) return '';
    return new Intl.DateTimeFormat('en-GB', {
        day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false,
    }).format(date);
}

// One bounded per-browser preference: the one terminal attempt hidden from the pill. It is never sent anywhere
// and changes neither the server's record nor the panel; another browser shows the notice again.
const DISMISSED_KEY = 'ouroboros.update-attempt-dismissed';

// The settings row that chooses the update channel (settings_rows.js): its accepted save event is what marks a
// new selection, wherever the save happened (Settings page or the Dashboard's own card).
const CHANNEL_ROW = 'OUROBOROS_UPDATE_CHANNEL';

// What an install holds of itself, whichever selection it reads: who updates it, the running attempt and its record,
// the running code and its checkout.
const INSTALL_FACTS = ['managed', 'managed_by_deployment', 'packaged_installation', 'update_progress', 'update_tx', 'after_update',
    'lastObservedAttempt', 'boot_deferred', 'boot_waiting', 'current_version', 'current_sha', 'running_sha', 'official_repo_url',
    'dirty', 'dirty_count'];

/** Who alone replaces this install's program, outside Ouroboros (deployment_policy.body_owner): its organization's
 * administrator or its Python package installer, the headline and the server's own words. Null for a checkout. */
export function bodyOwner(status) {
    if (status?.managed_by_deployment) return { headline: 'Managed by your organization', hint: String(status.managed_by_deployment) };
    if (status?.packaged_installation) return { headline: 'Installed as a Python package', hint: String(status.packaged_installation) };
    return null;
}

/** What of a status stands from an accepted save of that row until the new selection's own read, here and on the
 * Updates page (updates.js): the install's own facts and its description writer's request, never the left selection's
 * channel, check, offer, warnings or words (its failure or `managed_updates_unavailable` among them). Naming no
 * channel, it keys no check to the left selection's (api_client.updateCheck coalesces by selection). */
export function afterChannelSave(status) {
    const kept = {};
    for (const key of INSTALL_FACTS) if (status && key in status) kept[key] = status[key];
    if (status?.letter) kept.letter = { request: status.letter.request };
    return kept;
}

export function dismissedUpdateAttempt() {
    try {
        return globalThis.localStorage?.getItem(DISMISSED_KEY) || '';
    } catch {
        return '';
    }
}

export function dismissUpdateAttempt(id) {
    try {
        globalThis.localStorage?.setItem(DISMISSED_KEY, String(id || ''));
    } catch {
        // Storage refused: the pill keeps showing the result, which is the safe side.
    }
    globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:update-attempt-dismissed'));
}

/** The one reading of a check that did not complete, shared by every surface (the panel's own record and this
 * row's words): an answer that arrived unreadable was cut in transport — said so, never as silence or a
 * placeholder — a request that never reached Ouroboros keeps its owner words, and a readable answer its own
 * warnings. Each surface keeps its own presentation of the reason; this is the interpretation alone. */
export function checkFailureReason(answer, error = null) {
    if (error?.unreadable) return hostSentence('the response to the update check could not be read');
    if (error) return failureWords(error);
    return (Array.isArray(answer?.warnings) ? answer.warnings : []).join(', ') || hostSentence('the check did not complete');
}

// `checked_at` is minted once per completed check (the update contract), so on one channel a strictly newer stamp
// is a genuinely new observation while an equal one is the same check; words that do not parse name nothing newer.
export function newerStamp(at, than) {
    const left = String(at || '');
    const right = String(than || '');
    if (!left || !right || left === right) return false;
    const a = Date.parse(left);
    const b = Date.parse(right);
    return Number.isNaN(a) || Number.isNaN(b) ? left > right : a > b;
}
// A failed check ends at a check completed since: a stamp newer than the last good one it left, or the first where none
// stood. The version row's outcome (retireOutcome) and the Updates page's record (updates.js render) end by this one rule.
export const checkedSince = (checkedAt, lastGood) => newerStamp(checkedAt, lastGood) || (!lastGood && Boolean(checkedAt));

// One attempt record's own moment: its start, its latest stage or its conclusion. Each stamp it carries is the
// server's ISO-8601 UTC, so the latest of them is the record's own as-of moment.
function attemptMoment(progress) {
    const record = progress && typeof progress === 'object' ? progress : {};
    return [record.started_at, record.stage_started_at, record.outcome_at]
        .map((stamp) => String(stamp || '')).filter(Boolean).sort().pop() || '';
}

// How far one attempt record has gone: running, ended by its executor (`active: false` with its result) or concluded
// (an outcome). The executor ends an attempt without a new stamp, so of one moment the further step is the later.
const attemptStep = (record) => (record.outcome ? 2 : !record.active && record.result ? 1 : 0);

/** Whether an arriving attempt record is the newer observation of the running attempt: another operation that
 * started later, or this operation at its own later stage or conclusion, or at the same moment a further step. A
 * record the row cannot place in that order (no identity, no comparable stamp) is not newer, so the attempt the row
 * already read keeps the row. */
export function newerAttempt(incoming, held) {
    const arriving = incoming && typeof incoming === 'object' ? incoming : {};
    const row = held && typeof held === 'object' ? held : {};
    const arrivingId = String(arriving.operation_id || '');
    if (!arrivingId) return false;
    const rowId = String(row.operation_id || '');
    if (!rowId) return true;
    if (arrivingId !== rowId) return newerStamp(arriving.started_at, row.started_at);
    const [at, than] = [attemptMoment(arriving), attemptMoment(row)];
    return newerStamp(at, than) || (at === than && attemptStep(arriving) > attemptStep(row));
}

/** Whether the installation reading the closed Dashboard row holds outranks an arriving one, which then changes
 * nothing. A held attempt outranks any attempt it is newer than, the same record whose transaction had gone less far
 * (`step`), and a reading that cannot place itself after it (no attempt, or none with the start the held one has: a
 * snapshot taken before it, or an unreadable record) unless that reading shows its transaction (shown while its
 * attempt record shows nothing). The server reads concurrently and stamps no read, so where nothing recorded orders
 * two readings (the held one has no attempt or an unreadable one, the arriving one shows a transaction with no
 * record, or one record is read twice and a transaction's step is not said in both) the one this page asked for
 * later speaks (`ticket`; one without it, not asked by a reader, is the later). */
export function installOutranks(held, arriving) {
    const kept = held?.progress;
    const came = arriving?.progress;
    const askedLater = arriving?.ticket > 0 && held?.ticket > arriving.ticket;
    if (!kept?.operation_id || (kept.outcome === 'unknown' && !attemptMoment(kept))) return askedLater;
    if (!came?.operation_id || (kept.started_at && !came.started_at)) {
        return askedLater || !arriving.show || Boolean(progressVerdict({ update_progress: came }, {}));
    }
    if (newerAttempt(kept, came) || newerAttempt(came, kept)) return newerAttempt(kept, came);
    return held.step && arriving.step && held.step !== arriving.step ? held.step > arriving.step : askedLater;
}

export function restartPhase(phase) {
    return ['restarting', 'restart_required', 'restart_needed'].includes(phase);
}

// One order of issue for every update status request of this page, the header's and the open page's alike.
let readsIssued = 0;
export const updateReadTicket = () => (readsIssued += 1);
// The Updates binding owns the floor. Other readers use it before taking a checkout refusal as the current hold.
const restartReadFences = new WeakMap();

export function staleRestartCheckoutRefusal(status, ticket) {
    return updateCheckoutUnverified(status) && ticket <= (restartReadFences.get(globalThis.window)?.() ?? 0);
}

// How far the attempt's own transaction has gone, which no stamp says: a reviewed resolution at work (its phases move
// among themselves, update_merge requeues one, so they are one step), its check before the restart running, passed, or
// re-phased for recovery (update_merge.mark_update_tx_gate_blocked takes the earlier phase off the marker). The server
// moves one transaction (`attempt_id`) only forward through these, so of two readings of one attempt record the
// further step is the later; 0 where the transaction is not this attempt's or says none of them (an older shape).
function txStep(tx) {
    if (['gate_blocked', COMPLETION_RECORDED_PHASE].includes(tx?.phase)) return 4;
    if (assistedUpdatePhase(tx?.phase)) return 1;
    return ({ pending: 2, passed: 3 })[tx?.phase === RESTART_READY_PHASE && tx.pre_restart_smoke] || 0;
}

/** Whether a held status reads the same attempt record as an arriving one (one operation, one moment) with its bound
 * transaction already at its check before the restart while the arriving one reads an earlier stage of it (txStep): the
 * arriving answer, however late it was asked, read the past. A transaction re-phased for recovery is not held against
 * an earlier stage: the next start reruns that recovery and the work may be seen again. */
export function furtherStage(held, arriving) {
    const [kept, came] = [held?.update_progress, arriving?.update_progress];
    const [ahead, behind] = [held, arriving].map((status) => txStep(boundUpdateTx(status?.update_progress, status?.update_tx)));
    return Boolean(kept?.operation_id) && kept.operation_id === came?.operation_id && attemptMoment(kept) === attemptMoment(came)
        && attemptStep(kept) === attemptStep(came) && behind > 0 && ahead > behind && ahead < 4;
}
/** Whether the attempt record one status names is ahead of the one another names, whichever was asked first: another
 * operation that started later, or the same one at a later stage or conclusion (newerAttempt). The server keeps one
 * record and only moves it on, so the reading behind read the past, and what it says of the installed version is as
 * old. A status that names no attempt, or one whose record has no start (unreadable state), is placed by no record;
 * and a record the server could not save (`retention_unconfirmed`) can be gone after a restart, so it proves nothing
 * against a reading that no longer names it. */
function attemptAhead(ahead, behind) {
    const [newer, older] = [ahead?.update_progress, behind?.update_progress];
    return Boolean(older?.operation_id) && !newer?.retention_unconfirmed && newerAttempt(newer, older);
}
// Boot can enter or leave a wait without changing the durable attempt or the last fetch stamp.
const ATTEMPT_RECORDS = ['update_progress', 'update_tx'];
const BOOT_ATTEMPT_FACTS = ['boot_waiting', 'boot_deferred'];
const ATTEMPT_FACTS = [...ATTEMPT_RECORDS, ...BOOT_ATTEMPT_FACTS];
// A complete reading clears waits it no longer reports. Keep the server's absent keys absent
// even for consumers that test key membership (afterChannelSave).
function withAttemptFacts(reading, carried) {
    const next = { ...reading, ...carried };
    for (const key of BOOT_ATTEMPT_FACTS) if (next[key] === undefined) delete next[key];
    return next;
}

const sameFacts = (one, other, keys) => keys
    .every((key) => JSON.stringify(one?.[key] ?? null) === JSON.stringify(other?.[key] ?? null));
// Whether one reading reads an update applied since the other: its attempt concluded `applied`, which the other reads
// before that conclusion, as an older attempt or as none (a reading that carries no attempt record says nothing here).
const appliedSince = (one, other) => one?.update_progress?.outcome === 'applied' && other?.update_progress !== undefined
    && newerAttempt(one.update_progress, other.update_progress);
/** Whether two readings describe one installed revision, the only one whose checks a stamp orders: the checkout
 * HEAD's SHA where both name one (a version string can be the same on two development commits), else the version.
 * A reading that names neither is taken as the same; an update applied between the two makes them two, whatever
 * HEAD each read (the checkout can have moved before the earlier one was read). */
export function sameHead(one, other) {
    if (appliedSince(one, other) || appliedSince(other, one)) return false;
    const [sha, otherSha] = [one?.current_sha, other?.current_sha].map((each) => String(each || ''));
    if (sha && otherSha) return sha === otherSha;
    const [version, otherVersion] = [one?.current_version, other?.current_version].map((each) => String(each || ''));
    return !version || !otherVersion || version === otherVersion;
}
/** Whether a reading a surface holds (asked as `heldTicket`) outranks an arriving one, which then changes nothing there:
 * it was asked earlier, the held one read the attempt further (attemptAhead, furtherStage), or the two say the same of
 * the attempt and the held one holds the newer check of the same channel and installed revision. A check's stamp orders
 * checks, never the installation: a reading asked later that says anything else of the attempt or names another HEAD
 * speaks under any stamp (a check whose facts the server could not cache leaves every later read the older stamp). */
export function heldStatusOutranks(held, heldTicket, arriving, ticket) {
    if (!(ticket > heldTicket) || staleRestartCheckoutRefusal(arriving, ticket)) return true;
    if (updateCheckoutUnverified(arriving)) return false; // The old offer cannot authorize a checkout we can no longer prove.
    if (attemptAhead(held, arriving) || furtherStage(held, arriving)) return true;
    const sameChannel = !held?.update_channel || held.update_channel === arriving?.update_channel;
    return sameChannel && sameHead(held, arriving) && newerStamp(held?.checked_at, arriving?.checked_at)
        && sameFacts(held, arriving, ATTEMPT_FACTS);
}

export function updateCheckoutUnverified(data) {
    return Array.isArray(data?.warnings)
        && data.warnings.some((warning) => String(warning).startsWith('git_checkout_unverified:'));
}

export function statusReadFailed(data) {
    if (updateCheckoutUnverified(data)) return true;
    return Array.isArray(data?.warnings)
        && data.warnings.some((warning) => String(warning).startsWith('status_error:'));
}

// What only a completed check establishes, with what it read of the checkout's own content.
const CHECK_FACTS = ['available', 'safe_to_apply', 'behind', 'ahead', 'checked_at', 'checked_target_sha',
    'from_cache', 'latest_sha', 'latest_short_sha', 'latest_version', 'latest_message',
    'local_changes', 'local_changes_base', 'local_changes_reason'];
/** A status the server could not read (a passive 200 with `status_error`: its `git status` failed) still read the
 * attempt, the running version and the letter, and nothing of the channel's check or the checkout. Over a reading held
 * of that channel and installed revision (sameHead) it leaves all the reading said of them, a check that failed
 * included: the version row and the Settings home keep the last known fact, and the open page says the failure itself
 * (updates.js loadStatus). Of another revision the held check says nothing. */
export function overUnreadStatus(held, status) {
    if (!held || !statusReadFailed(status) || updateCheckoutUnverified(status) || !sameHead(held, status)
        || (held.update_channel && status.update_channel && held.update_channel !== status.update_channel)) return status;
    const kept = {};
    for (const key of [...CHECK_FACTS, 'check_ok', 'dirty']) if (key in held) kept[key] = held[key];
    return { ...status, ...kept };
}

// One status read that arrived whole, whoever asked (the version row, the Updates page, the Settings home): the others
// hear it as `ouro:update-status-read` (`{ status, ticket, source }`) instead of a read of their own, and each keeps or
// takes it by heldStatusOutranks. A checkout refusal is a current finding, unlike an ordinary unread status.
export function shareStatusRead(status, ticket, source) {
    if (status && typeof status === 'object' && (!statusReadFailed(status) || updateCheckoutUnverified(status))) {
        globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:update-status-read', { detail: { status, ticket, source } }));
    }
}
// The Updates page's own restart, which no status read has to repeat: the one its Apply, Replace or Restore was answered
// it owes (`restart_required`, `restart_needed`), then the one it asked for (`restarting`), while its verdict says so
// (the Dashboard row's `localRestart`). It is no reading of the server: it has no ticket and enters no reader's status.
// The version row's capsule says it in an attempt's place and stays the door to the page that holds Restart now: an
// owed restart over whatever the row read, never an update on offer or an older stage beside it; the wait for one it
// asked (`wait`) over any prior, concluded, dismissed or pre-restart record, yielding only to a live current-generation stage.
export function shareLocalRestart(verdict, phase) {
    const local = restartPhase(phase) && restartPhase(verdict?.state), wait = verdict?.state === 'restarting';
    globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:update-local-restart', { detail: local ? {
        pill: wait ? PILL_STAGES.restart_requested : 'Restart needed', says: wait ? 'stage' : 'restart', wait,
        headline: verdict.headline, text: wait ? '' : verdict.reported ? verdict.hint : hostSentence(verdict.hint), tone: 'neutral', terminal: false } : null }));
}
// Whether an accepted save (`ouro:settings-updated`'s detail) is of the update channel's row.
export const channelRowSaved = (detail = {}) => detail.source === 'settings-row'
    && (detail.row === CHANNEL_ROW || (Array.isArray(detail.keys) && detail.keys.includes(CHANNEL_ROW)));

// A transaction is not an offer, and a page that only began reading (or could not read) observed neither.
export function dashboardInstallFacts(status, verdict, phase, ticket = 0) {
    const { update_progress: progress, update_tx: tx } = status;
    const localRestart = restartPhase(phase) && restartPhase(verdict.state);
    const progressView = progressVerdict(status, {});
    const show = (tx?.active && verdict.state === 'resolving') || progressView?.state === verdict.state;
    const read = (progress !== undefined || tx !== undefined)
        && !localRestart && !['loading', 'checking', 'preflighting'].includes(verdict.state);
    return { localRestart, install: read ? { progress, show: Boolean(show), ticket, step: txStep(boundUpdateTx(progress, tx)) } : null };
}

export function sameDashboardInstall(a, b) {
    return a?.show === b?.show && Boolean(a) === Boolean(b) && a?.ticket === b?.ticket && a?.step === b?.step
        && a?.progress?.operation_id === b?.progress?.operation_id
        && attemptMoment(a?.progress) === attemptMoment(b?.progress)
        && a?.progress?.current_generation === b?.progress?.current_generation;
}

/** What a finished check says in the version row. Only this check's own positive result counts: `current` (Up to
 * date) or `available` needs `check_ok: true` and a boolean `available` — a truthy flag, a tx-only answer and one
 * that carries no check result at all (a readable status without `check_ok`) are `failed`, with the reason in
 * words and the last good check the failure leaves standing (a later one ends it); the version stays the retry. An
 * install that offers no in-app update (unmanaged, its organization's) is `unoffered`: no failure, only the plain
 * version. */
export function checkOutcome(status, error = null) {
    if (!error && status && !updatesOffered(status)) return { kind: 'unoffered' };
    if (error || status?.check_ok !== true || typeof status?.available !== 'boolean') {
        return { kind: 'failed', reason: checkFailureReason(status, error), lastGood: String(status?.checked_at || '') };
    }
    return { kind: status.available ? 'available' : 'current' };
}

const checkFailure = (reason) => fmt('Could not check the official update channel: {reason}', { reason });

/** Whether this install offers the in-app check and update at all: an unmanaged checkout and a deployment its
 * organization updates show the version as plain text and only an attempt's or a restart's words (updates.js). */
export function updatesOffered(status) {
    return Boolean(status) && status.managed !== false && !status.managed_by_deployment
        && !(Array.isArray(status.warnings) && status.warnings.includes('managed_updates_unavailable'));
}

// Why such an install offers none, in the Updates panel's own words.
const unofferedWords = (status) => bodyOwner(status)?.headline || 'Managed updates are unavailable for this checkout.';

// The live `log` frames of a task's own lifecycle: its start (agent.py), its end and a pause after it parked
// (events_task_done.py, events_budget.py), a Pause requested, settled, released or resumed (supervisor/owner_pause_control.py,
// budget_resume.py) and a Stop requested (cancel_intents.py), from any window, before dispatch included.
const REQUEST_CUES = new Set(['task_started', 'task_done', 'budget_scope_paused', 'owner_pause_requested',
    'owner_pause_settled', 'owner_pause_released', 'owner_pause_resumed', 'cancel_intent']);

// Updates is mounted for the SPA lifetime. update_status_ready is transient and can come from the old generation: it
// counts only after the socket reopened, for the answers applied while that socket stays open (a new one may be another
// boot). A read that proved nothing (reconcileRestart resolves true) is read again, status only, with ws.js's growing
// post-open pause, until one answers or the phase or restart episode ends; a cue's read replaces the pending one.
export function bindUpdateRefreshEvents({ ws, getPhase, reconcileRestart, loadStatus, getRequestTaskIds = () => [] }) {
    let restartReconnected = false, bootNoticed = false, reread = null, rereadDelay = 2000;
    let restartReadFloor = Infinity;
    const readFloor = () => getPhase() === 'restarting' ? restartReadFloor : 0;
    const browser = globalThis.window;
    if (browser) restartReadFences.set(browser, readFloor);
    let continuedTaskId = ''; // Event correlation only; the status response owns liveness.
    const disposers = [() => clearTimeout(reread)];
    const listen = (event, handler) => {
        const dispose = ws?.on?.(event, handler);
        if (typeof dispose === 'function') disposers.push(dispose);
    };
    const reconcile = () => {
        clearTimeout(reread);
        Promise.resolve(reconcileRestart()).then((unread) => {
            if (unread !== true) return void (rereadDelay = 2000);
            if (!restartReconnected || getPhase() !== 'restarting') return;
            clearTimeout(reread);
            reread = setTimeout(() => getPhase() === 'restarting' && reconcile(), rereadDelay);
            rereadDelay = Math.min(Math.round(rereadDelay * 1.5), 30000);
        }, () => {});
    };
    const cue = (afterBootNotice = false) => {
        restartReadFloor = updateReadTicket();
        bootNoticed ||= afterBootNotice;
        reconcile();
    };

    listen('open', (event = {}) => {
        if (event.previouslyConnected !== true) return;
        if (getPhase() === 'restarting') {
            restartReconnected = true;
            bootNoticed = false;
            cue();
        } else {
            loadStatus({ fetchRemote: false, preservePhase: ['preflighting', 'updating', 'restart_required', 'restart_needed'].includes(getPhase()) });
        }
    });
    listen('update_progress_changed', () => {
        if (getPhase() === 'restarting') {
            if (restartReconnected) cue();
        } else {
            loadStatus({ fetchRemote: false, preservePhase: true });
        }
    });
    // The description task's own lifecycle frames cue one coalesced passive status read (its save sends
    // update_progress_changed); a host retry's run under its own id with the request as root. The words follow that
    // read, so a running task reads as running until it actually parks, and a Pause or Stop shows as the host has it.
    listen('log', (msg) => {
        const evt = msg?.data;
        const ids = getRequestTaskIds();
        // Continue may be pressed in another window or through another owner interface.
        // Its existing host log reaches every socket; the status reader resolves the new author.
        if (!evt || evt._historical || !ids.length || getPhase() === 'restarting') return;
        const matches = (id) => Boolean(id && (ids.includes(id) || id === continuedTaskId));
        const continued = evt.type === 'owner_continue_admitted' && matches(evt.predecessor_task_id);
        const lifecycle = REQUEST_CUES.has(evt.type)
            && (matches(evt.task_id) || (matches(evt.root_task_id) && !evt.parent_task_id));
        if (continued && typeof evt.task_id === 'string') continuedTaskId = evt.task_id;
        if (continued || lifecycle) loadStatus({ fetchRemote: false, preservePhase: true });
    });
    listen('update_status_ready', () => {
        const phase = getPhase();
        if (phase === 'restarting') {
            if (restartReconnected) cue(true);
            return;
        }
        if (phase === '' || phase === 'loading') loadStatus({ fetchRemote: false });
    });

    return {
        beginRestarting() { clearTimeout(reread); restartReconnected = bootNoticed = false; restartReadFloor = Infinity; rereadDelay = 2000; },
        restartEvidence(ticket) {
            if (getPhase() !== 'restarting' || !restartReconnected || ticket <= restartReadFloor) return null;
            // HTTP can still reply after a socket close. Only the boot cue needs a still-current open socket.
            return { afterBootNotice: bootNoticed && ws?.isConnected?.() !== false };
        },
        dispose() {
            restartReconnected = false;
            if (restartReadFences.get(browser) === readFloor) restartReadFences.delete(browser);
            disposers.splice(0).forEach((dispose) => dispose());
        },
    };
}

// How long Up to date stands in the capsule's place before the row is at rest again.
export const UP_TO_DATE_MS = 4000;

export function initUpdateStatus({ showPage, openDashboardTab, ws, readStatus = () => apiClient.updateStatus(),
    checkNow = (selection) => apiClient.updateCheck(selection), upToDateMs = UP_TO_DATE_MS, onStatus = null } = {}) {
    let latest = null;
    // Whether the read `latest` last took proved what its channel offers (readProvesOffer); an unproven one keeps a
    // standing announcement of that channel and checkout, as an unread one does.
    let readProven = true;
    let latestTicket = 0; // the issue order of the request whose attempt facts `latest` holds (updateReadTicket)
    // The row's one ordered status, read on two axes that carry their own proof of being newer: the channel's check,
    // stamped once by the server (`checked_at`) so a strictly newer stamp is a newer observation and an equal one the
    // same check, and the running attempt, ordered by its own record (a later start for another operation, a later
    // stage or conclusion for this one). A passive read is the row's current truth and applies only while no check
    // has answered since its read began, and a read that names a different channel is that channel's own first
    // reading: nothing of the one before it survives. A press's answer takes an axis only while the row still holds
    // the selection that press named, while the answer itself names no other channel, and only where it is the newer
    // observation — so a reply delayed in transit, an earlier channel's answer or a partial answer never paints over
    // facts the row already read.
    let checkAnswered = 0;
    // What only a completed check establishes: a failed or partial answer leaves the last good one standing and never
    // creates one of them from its own incomplete reading. The tip facts are the check's own record, identified by
    // its stamp — an equal stamp is the same check and an older one an older observation; the checkout observations
    // are the row's freshest reading of the checkout, so an answer's own older sample never overwrites that reading
    // (a consumed offer, dirty state) at an equal stamp.
    const TIP_FACTS = ['available', 'safe_to_apply', 'behind', 'ahead', 'checked_at', 'checked_target_sha',
        'from_cache', 'latest_sha', 'latest_short_sha', 'latest_version', 'latest_message'];
    const CHECKOUT_FACTS = ['dirty', 'local_changes', 'local_changes_base', 'local_changes_reason'];

    // A completed check's answer carries checkout observations sampled when the check ran. A passive read is a later
    // sample at the same stamp; a check's answer at that stamp is the earlier one. So held facts win where the held
    // stamp is strictly newer and, for a check's answer, also at an equal stamp; a read's facts win at an equal stamp,
    // and a strictly newer stamp's own facts win either way. A held reading with no stamp cannot be ordered above a
    // stamped answer — the first stamped Check supplies its own coherent checkout facts — and an unstamped answer
    // never outranks the row's own unstamped reading either.
    function checkoutObservations(status, passive = false) {
        const held = latest || {};
        const heldWins = sameHead(held, status) && (passive ? newerStamp(held.checked_at, status.checked_at)
            : (held.checked_at ? !newerStamp(status.checked_at, held.checked_at) : !status.checked_at));
        const kept = {};
        for (const key of CHECKOUT_FACTS) {
            const value = heldWins && key in held ? held[key] : status[key];
            if (value !== undefined) kept[key] = value;
        }
        return kept;
    }

    let ownedNotice = null;
    let closeButton = null;
    let hideable = '';  // the terminal attempt the close button hides now; '' while it is not offered
    let localRestart = null;  // the Updates page's own restart, said in an attempt's place (shareLocalRestart)
    // The capsule and its close button: one notice whose end sits where the notice does (a hide on another page is
    // no ending). The notice is the body (its tone's flat fill, style.css) at the version line's end; its words and,
    // after a concluded attempt, its × are its two targets inside it.
    function ensurePill() {
        let pill = document.getElementById('update-pill');
        if (!pill) {
            ownedNotice = document.createElement('span');
            ownedNotice.className = 'update-notice';
            ownedNotice.hidden = true;
            pill = document.createElement('button');
            pill.id = 'update-pill';
            pill.type = 'button';
            pill.className = 'btn btn-sm update-pill';
            pill.hidden = true;
            pill.addEventListener('click', () => {
                if (openDashboardTab) openDashboardTab('updates');
                else showPage?.('dashboard');
            });
            closeButton = document.createElement('button');
            closeButton.type = 'button';
            // A quiet .btn inside the notice's body, sized by its tokens (style.css); its reach is the capsule family's.
            closeButton.className = 'btn btn-ghost update-notice-close';
            closeButton.hidden = true;
            closeButton.setAttribute('aria-label', 'Hide this notice');
            closeButton.title = 'Hide this notice. The update record stays in Dashboard → Updates.';
            closeButton.innerHTML = SHELL_ICONS.close;
            closeButton.addEventListener('click', () => {
                if (!hideable) return;
                const held = document.activeElement === closeButton;
                dismissUpdateAttempt(hideable);  // the event repaints this notice at once
                // The control that ended the notice is gone: a keyboard reader lands on what is left of it — the
                // capsule it unmasked, the row's own check when it unmasked none — else beside the row (landFocus).
                if (held) landFocus(pill, checker);
            });
            ownedNotice.append(pill, closeButton);
            // The row the page gives the version (the column's foot: index.html, or pages.js mountNavRail); an older
            // page without it (v7.7.0's sidebar) keeps the capsule beside the version itself, where it always stood.
            if (row) row.appendChild(ownedNotice);
            else if (version?.parentElement) version.parentElement.insertBefore(ownedNotice, version.nextSibling);
            else document.body.appendChild(ownedNotice);
        }
        return pill;
    }

    // The capsule's glyph and words, written when what it says changes (PILL_GLYPHS): the translation overlay keeps
    // rewriting the words it put in place, as it does every other authored text.
    let pillSays = '';
    function paintPill(pill, words, kind) {
        const line = updatePillWord(words, kind);
        if (pillSays === `${kind}:${line}` && pill.querySelector?.('.update-pill-words')) return;
        pillSays = `${kind}:${line}`;
        const [name, style] = PILL_GLYPHS[kind];
        const glyph = Object.assign(document.createElement('span'), { className: 'update-pill-glyph' });
        glyph.dataset.says = kind;
        glyph.innerHTML = fluentIcon(name, 16, style);
        const said = Object.assign(document.createElement('span'), { className: 'update-pill-words' });
        said.textContent = line;
        pill.replaceChildren(glyph, said);
    }

    const announcement = createUpdateAnnouncement({
        openUpdates: () => (openDashboardTab ? openDashboardTab('updates') : showPage?.('dashboard')),
        onRetireFocus: () => landFocus(ensurePill(), checker),
    });

    // The phone's menu button carries the update's dot where the shell shows none of its own: app.js paints its status mark from html[data-update-mark] (green an offer, local changes or a needed restart, red a failure) and names it.
    let markSaid = null;
    function markUpdate(mark) {
        if (markSaid === mark) return;
        markSaid = mark;
        const marks = globalThis.document?.documentElement?.dataset;
        if (marks && mark) marks.updateMark = mark;
        else if (marks) delete marks.updateMark;
        globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:update-mark', { detail: { mark } }));
    }

    // The version row (the column's foot): the version in its check, the check's answer and its words for readers.
    const version = document.getElementById('nav-version');
    const row = version?.closest?.('.sidebar-foot-meta') || null;

    // Where a keyboard reader lands when the update control it held goes away, and only then: the first of `kept` that still shows (what is left of the notice or
    // the row, in the order each caller names), else the rail's last destination, Settings: the version row is the column's foot after the Projects (owner 25.11), the rail its
    // sibling. Never Main's row, which follows the rail in document order (owner 24.11, «Рельс снаружи»), and never the page. Every page this module mounts in holds
    // the row in that foot: mountNavRail composes it for a retained v7.7.0 to v7.12 document as well (tests/test_ui_shell_legacy_browser.py), so no wider fallback
    // is reachable, and a page with no version row, which none ships, gets no landing of ours.
    // A node takes the landing only where a reader can reach it: not inside a layer made inert (the phone's closed
    // drawer) and laid out. There, nothing of the row is reachable: the landing is the ☰ that opens it, which carries
    // the update's mark (app.js paintNavToggles), never a guess deeper in the page.
    function landFocus(...kept) {
        const rail = row?.closest?.('.nav-rail')
            || row?.parentElement?.querySelector?.('.nav-rail') || null;
        const beside = [...(rail?.querySelectorAll?.('[data-nav-page]') || [])].pop();
        const reachable = (node) => node?.isConnected && !node.hidden && !node.closest?.('[inert]')
            && (typeof node.getClientRects !== 'function' || node.getClientRects().length > 0);
        const toggles = [...(document.querySelectorAll?.('[data-mobile-nav-toggle]') || [])];
        const landing = [...kept, beside].find(reachable) || toggles.find(reachable);
        landing?.focus?.({ preventScroll: true });
    }
    let checker = null;
    let slot = null;
    let note = null;
    let said = null;
    // The channel epoch of this row's check in flight, or null. A check belongs to the selection the press named, so
    // an older epoch's unanswered press neither blocks the selection the row holds now nor clears a newer press's
    // busy state when it finally answers.
    let busyEpoch = null;
    let outcome = null;  // the last check's answer while it stands: checkOutcome's
    let outcomeTimer = 0;
    // The epoch of the row's channel selection: bumped by an accepted channel save, so a press's answer (a response
    // or a rejection) for the selection the row has left is not the row's on either axis.
    let channelEpoch = 0;
    // An accepted channel save names the row, never the value it saved, so which selection this row holds is unknown
    // until a whole read asked after the save (its own or another surface's) names the channel again: while it is, the
    // version is the plain text it was before the first read — never a control whose press would key a selection the
    // row cannot vouch for.
    let channelUnknown = false;
    let channelLeft = '';  // the channel that save left, while it is unknown: a read naming it was asked before the save
    function mountCheck() {
        if (!row) return;
        checker = Object.assign(document.createElement('button'), { type: 'button', id: 'nav-version-check',
            className: 'nav-version-check ui-hit-area', title: 'Check for updates' });
        // Its name is the action and the version (the version's own node, so a newer version renames it).
        checker.setAttribute('aria-labelledby', 'nav-version-check-word nav-version');
        checker.setAttribute('aria-describedby', 'nav-check-said');
        const word = Object.assign(document.createElement('span'), { id: 'nav-version-check-word', hidden: true });
        word.textContent = 'Check for updates';
        const glyph = Object.assign(document.createElement('span'), { className: 'nav-version-glyph' });
        glyph.innerHTML = fluentIcon('arrow-clockwise', 14, 'regular');
        // The check's answer is a glyph (its words read, not drawn), never the dotted status sentence. It and the
        // check's glyph share the one place after the version, on its line.
        note = Object.assign(document.createElement('span'), { className: 'nav-check-note', hidden: true });
        slot = Object.assign(document.createElement('span'), { className: 'nav-version-slot' });
        slot.append(note, glyph);
        row.insertBefore(checker, version);
        checker.append(word, version, slot);
        said = Object.assign(document.createElement('span'), { id: 'nav-check-said', className: 'nav-check-said' });
        said.setAttribute('role', 'status');
        said.setAttribute('data-i18n-skip', '');  // each of its sentences is said here (syncSaid)
        row.append(said);
        checker.addEventListener('click', press);
    }

    // The check's tooltip, written when its authored words change: the translation overlay rewrites the title in
    // place, so writing the same English again would fight it on every paint.
    let checkerTitle = 'Check for updates';
    function titleCheck(words) {
        if (checkerTitle === words) return;
        checkerTitle = words;
        checker.title = words;
    }

    let saidWords = '';
    function say(words) {
        // Deduped by the authored source alone, never by the live region's text: the translation overlay rewrites
        // that text in place (i18n.js observes characterData), so comparing against it would re-announce the same
        // words on every visit and fight the overlay's own translation. A genuinely new authored reading writes.
        if (!said || saidWords === words) return;
        saidWords = words;
        said.textContent = words;
    }

    // One action per row: while a capsule stands the version is its plain text and the answer gives way to it; so it
    // is until a status read says this install offers the check at all, and while the row's channel is unknown after
    // an accepted save — no press names a selection the row cannot vouch for.
    function renderCheck() {
        if (!checker) return;
        const capsule = Boolean(ownedNotice && !ownedNotice.hidden);
        const plain = capsule || channelUnknown || !updatesOffered(latest);
        if (plain && version.parentElement === checker) {
            const held = document.activeElement === checker;
            row.insertBefore(version, checker);
            // The control that held focus is going: a keyboard reader lands on the capsule that took its place, else
            // beside the row (landFocus) — only because this control held the focus, never back onto itself.
            if (held) landFocus(capsule ? ensurePill() : null);
        } else if (!plain && version.parentElement !== checker) {
            checker.insertBefore(version, slot);
        }
        if (plain) {
            if (version.textContent) version.title = version.textContent;
        } else {
            version.removeAttribute?.('title');
        }
        checker.hidden = plain;
        const busy = busyEpoch === channelEpoch;
        if (busy) checker.setAttribute('aria-busy', 'true');
        else checker.removeAttribute('aria-busy');
        const answer = updateCheckoutUnverified(latest) ? checkOutcome(latest) : outcome;
        const shown = !plain && !busy && ['current', 'failed'].includes(answer?.kind) ? answer : null;
        const failed = shown?.kind === 'failed';
        // A failure's reason is the tooltip of the check a pointer rests on while its warning stands (and, as ever, its
        // description for readers); the check's own name returns with the failure's end.
        titleCheck(failed ? checkFailure(shown.reason) : 'Check for updates');
        note.hidden = !shown;
        if (!shown) return;
        if (failed) note.dataset.tone = 'error';
        else delete note.dataset.tone;
        // Its glyph and its words: the tick or the warning stands in the version's glyph's place (the one line has no
        // room for the words, which stay the version's description and the live region's, style.css).
        note.textContent = '';
        note.insertAdjacentHTML?.('afterbegin', failed ? fluentIcon('warning', 14) : fluentIcon('checkmark', 14, 'regular'));
        const words = Object.assign(document.createElement('span'), { className: 'nav-check-words' });
        words.textContent = failed ? 'Check failed' : 'Up to date';
        note.append(words);
    }

    function applyCheckAnswer(status, error, ticket) {
        if (!status) return;  // the request never reached Ouroboros: every fact the row holds still stands
        // This answer owns the row's check axis: a passive read that began before it never paints over it.
        checkAnswered += 1;
        const otherHead = !sameHead(latest, status);
        const unsaved = status.check_saved === false;
        const refused = updateCheckoutUnverified(status);
        if ((refused || updateCheckoutUnverified(latest) || (otherHead && !unsaved)) && ticket <= latestTicket) return false;
        const newer = newerAttempt(status.update_progress, latest?.update_progress);
        const bootMoved = !otherHead && ticket > latestTicket && sameFacts(latest, status, ATTEMPT_RECORDS)
            && !sameFacts(latest, status, BOOT_ATTEMPT_FACTS);
        if (newer || bootMoved || (otherHead && !unsaved)) latestTicket = Math.max(latestTicket, ticket);
        const attempt = newer || bootMoved ? status : latest;
        const carried = {};
        for (const key of ATTEMPT_FACTS) {
            const bootFact = BOOT_ATTEMPT_FACTS.includes(key);
            const value = (bootFact && otherHead && !unsaved ? status : attempt)?.[key];
            // A complete live read that stops naming a boot fact clears it, rather than keeping the old wait.
            if (value !== undefined || (attempt && bootFact)) carried[key] = value;
        }
        if (unsaved) {  // take only live attempt facts; a different HEAD still needs a passive read
            latest = withAttemptFacts(latest, carried);
            return !otherHead;
        }
        if (refused) {
            const records = !newer && (attemptAhead(latest, status) || furtherStage(latest, status))
                ? Object.fromEntries(ATTEMPT_RECORDS.map((key) => [key, latest[key]])) : null;
            latest = { ...status, ...records }; latestTicket = ticket; readProven = false;
            return;
        }
        // Only a completed check establishes the channel's facts; a newer check stamp outranks it.
        if (!error && status.check_ok === true && typeof status.available === 'boolean'
            && !newerStamp(latest?.checked_at, status.checked_at)) {
            const held = latest || {};
            const same = Boolean(held.checked_at) && held.checked_at === status.checked_at && sameHead(held, status);
            const heldTip = {};
            if (same) for (const key of TIP_FACTS) if (key in held) heldTip[key] = held[key];
            latest = withAttemptFacts({ ...status, ...heldTip, ...checkoutObservations(status) }, carried);
            latestTicket = Math.max(latestTicket, ticket);
            readProven = true;
            return;
        }
        // A partial, failed or outrun answer keeps the last good check of its revision (sameHead) standing and takes only the answer's
        // own live evidence: its attempt, its needed restart, the running version — reported independently of the
        // check, and never creating one of its facts from an incomplete reading. Its own checkout sample is an
        // observation like any other, reconciled on the stamp axis after the kept facts: a delayed failed POST never
        // reverts the checkout a later passive read sampled, and a sample the answer minted newer still wins.
        const answer = { ...status };
        for (const key of [...CHECK_FACTS, 'check_saved']) delete answer[key];
        const keep = {};
        if (sameHead(latest, status)) for (const key of CHECK_FACTS) if (key in (latest || {})) keep[key] = latest[key];
        latest = withAttemptFacts({ ...answer, ...keep, ...checkoutObservations(status) }, carried);
        readProven = readProvesOffer(status);
    }

    // A passive read's channel change retires the row's outcome for every kind: the words belong to the channel the
    // row has left. A failure also ends where a newer completed check succeeded — here or on another surface — or at
    // the first confirmed stamp where no good one stood before (the passive route proves a completed check by its
    // cache-proven `checked_at` alone; `check_ok` is null on status); the same stamp is the same check and keeps it.
    function retireOutcome(status) {
        if (!outcome) return;
        if (updateCheckoutUnverified(status)) { outcome = null; return; }
        const channel = String(status?.update_channel || '');
        if (channel && outcome.channel && channel !== outcome.channel) { outcome = null; return; }
        if (outcome.kind !== 'failed') return;
        if (checkedSince(status?.checked_at, outcome.lastGood)) outcome = null;
    }

    async function press() {
        if (channelUnknown || checker.hidden || !updatesOffered(latest)) return;
        const epoch = channelEpoch;
        // A press sends only Check. The one in flight holds its own selection, not a newly saved one.
        if (busyEpoch === epoch) return;
        const selection = String(latest?.update_channel || '');
        busyEpoch = epoch;
        outcome = null;
        clearTimeout(outcomeTimer);
        say('');
        renderCheck();
        let status = null;
        let error = null;
        const ticket = updateReadTicket();
        try {
            status = await checkNow(selection);
        } catch (err) {
            error = err;
        }
        if (busyEpoch === epoch) busyEpoch = null;
        if (disposed) return;
        // The accepted save already owns its read; this old press changes neither words nor the new press's busy state.
        if (epoch !== channelEpoch) return;
        if (staleRestartCheckoutRefusal(status, ticket)) return void renderPill();
        const lastGood = String(latest?.checked_at || '');
        // Discard both facts and words for a channel the row has left or the press did not name.
        const answeredChannel = String(status?.update_channel || '');
        const foreign = Boolean(selection) && Boolean(answeredChannel) && answeredChannel !== selection;
        const holdsSelection = String(latest?.update_channel || '') === selection;
        const ours = holdsSelection && !foreign;
        const took = ours && applyCheckAnswer(status, error, ticket) !== false;
        // A check the server could not save is said once as this press's own finding (of the row's channel, even if a
        // reading taken meanwhile holds the row), and is never the row's status, outcome or other surfaces' news.
        const unsaved = ours && status?.check_saved === false;
        if (took && !error && !unsaved && (status.check_ok === true || updateCheckoutUnverified(status))) shareStatusRead(latest, ticket, 'row');
        if (unsaved) sayUnsavedCheck(status);
        outcome = took && !unsaved && !updateCheckoutUnverified(status) ? checkOutcome(status, error) : null;
        if (outcome) {
            outcome.channel = String(status?.update_channel || selection || '');
            if (outcome.kind === 'failed' && !outcome.lastGood) outcome.lastGood = lastGood;
            if (outcome.kind === 'current') {
                // The timer belongs to this result alone: a later answer replaces it, and this timer never clears
                // another's.
                const mine = outcome;
                outcomeTimer = setTimeout(() => {
                    if (outcome !== mine) return;
                    outcome = null;
                    renderPill();
                }, upToDateMs);
            }
        }
        // A foreign reply or an unsaved reply from another HEAD is not a status read. Read again without a second POST.
        if ((foreign && holdsSelection) || (unsaved && !took)) refresh();
        renderPill();
    }

    function renderPill() {
        const status = latest;
        // A failed check of the row's channel, even one that never reached Ouroboros, ends its "not checked".
        if (status) onStatus?.(status, { ticket: latestTicket, checkFailed: outcome?.kind === 'failed' });
        const pill = ensurePill();
        const pillHeld = document.activeElement === pill;
        const closeHeld = Boolean(closeButton) && !closeButton.hidden && document.activeElement === closeButton;
        // The page's own restart stands in the attempt's place: owed, over whatever the row read; the wait for the one
        // it asked, over prior records, yielding to a live current-generation stage or a current recovery wait.
        const refused = updateCheckoutUnverified(status);
        const read = updateAttemptView(status?.update_progress, status?.update_tx,
            { bootWaiting: status?.boot_waiting, checkoutUnverified: refused });
        const liveRead = Boolean(read && !read.terminal && read.says === 'stage'
            && (status?.update_progress?.active || status?.update_progress?.current_generation !== false));
        const attempt = refused ? (read?.terminal || (liveRead && status.update_progress?.active) ? read : null)
            : localRestart && !(localRestart.wait && liveRead) && !read?.bootWaiting && !status?.update_tx?.assisted_recovery_held
                ? localRestart : read;
        // A stage always shows; a concluded attempt shows only if its outcome has a word for the pill (a success has
        // none) and this browser has not hidden it. What is hidden is the notice: the record stays in the panel.
        const shown = Boolean(attempt?.pill) && !(attempt.terminal && attempt.id === dismissedUpdateAttempt());
        // Content or uncommitted work of the checkout's own is a caveat about an AVAILABLE update, not a
        // count of commits ahead; while an attempt shows, its stage or outcome is the pill's one fact.
        // An install that offers no in-app update (unmanaged, its organization's) points at none.
        const available = !refused && status?.available === true && updatesOffered(status);
        const local = Boolean(!shown && available && (status.dirty || status.local_changes !== 'absent'));
        pill.classList.toggle('has-local', local);
        // The notice's tone (style.css): an offer green, its caveat amber, an attempt its own (a failure red, the rest,
        // a needed restart included, neutral).
        const tone = shown ? attempt.tone : local ? 'warn' : 'ok';
        hideable = shown && attempt.terminal ? attempt.id : '';
        if (closeButton) closeButton.hidden = !hideable;
        pill.classList.toggle('has-close', Boolean(hideable));
        if (shown) {
            paintPill(pill, attempt.pill, attempt.says);
            pill.title = [hostSentence(attempt.headline), attempt.text].filter(Boolean).join(' ');
            pill.dataset.tone = attempt.tone;
        } else {
            delete pill.dataset.tone;
            if (available) {
                paintPill(pill, updatePillText(status), local ? 'caveat' : 'offer');
                pill.title = updatePillDetail(status);
            }
        }
        pill.toggleAttribute?.('data-i18n-skip-attrs', shown);  // an attempt's title is said whole
        pill.hidden = !shown && !available;
        if (ownedNotice) {
            ownedNotice.hidden = pill.hidden;
            ownedNotice.dataset.tone = tone;
            ownedNotice.classList.toggle('has-close', Boolean(hideable));
        }
        row?.classList.toggle('has-notice', !pill.hidden);
        const { target, keepsOffer } = arrivalReading(status, attempt, shown, { proven: readProven });
        const unread = announcementUnread(status);
        // The ☰'s dot says what waits for the owner (a needed restart too, never work going on): behind a terminal attempt's capsule a confirmed offer is no less an offer; a failure keeps its red.
        const offered = Boolean(target) || Boolean(shown && attempt.terminal && available && !unread && !status.update_progress?.active && !status.update_tx?.active);
        markUpdate(pill.hidden ? '' : tone !== 'neutral' ? tone : attempt.says === 'restart' || offered ? 'ok' : '');
        announcement.sync(target, {
            unread: keepsOffer,
            channel: String(status?.update_channel || ''),
            head: String(status?.current_sha || ''),
            running: String(status?.running_sha || ''),
            // The concluded attempt's own target: it ends the arrival of the very build it concluded even when the
            // unread read's check fields no longer name the standing target (update_announcement.sync).
            attemptTarget: attempt?.terminal ? String(attempt?.targetSha || '') : '',
        });
        renderCheck();
        // When the capsule disappears or an attempt loses its ×, move focus only if that control held it (landFocus).
        if (pillHeld && pill.hidden) landFocus(checker);
        if (closeHeld && closeButton.hidden) landFocus(pill, checker);
        syncSaid();
    }

    // The row's live region says what the row now shows, never a staler copy of it (aria-describedby names it): a
    // capsule's words where one stands (an update on offer, an attempt or a needed restart takes the row), else
    // this check's own answer, an install's plain reason, or nothing while it checks.
    function syncSaid() {
        const pill = document.getElementById('update-pill');
        say(pill && !pill.hidden ? (pill.title || pill.textContent)
            : updateCheckoutUnverified(latest) ? checkFailure(checkFailureReason(latest))
            : outcome?.kind === 'failed' ? checkFailure(outcome.reason)
            : outcome?.kind === 'current' ? hostSentence('Up to date')
            : latest && !updatesOffered(latest) ? hostSentence(unofferedWords(latest)) : '');
    }

    // A passive read's answer owns the row's live facts (its attempt record, its checkout observations — it fetched them now) but cannot revert a settled check: where the row holds
    // the newer stamped tip the read's older tip facts stay out; an answer that cannot show itself newer never replaces what the row read. A read that names a different channel or
    // installed revision (sameHead) than the one the row's facts belong to is that one's own first reading: none of the stamped tip or checkout observations the row held survive into it.
    // A read that proves nothing of the channel's check (readProvesOffer — a passive status the cache could not
    // establish, or a check that failed) never blends either: the facts of a check stay together, so the held check's
    // reading — its `available` with the very stamp and target it was verified with — stands as the last known one.
    // Grafting the held stamp onto such a read's `available: false` and empty tip (the producer's initial defaults,
    // not findings) would let another surface read the merged record as a verified "Up to date" while the standing
    // offer's own arrival toast still says an update exists; the read's own answer of a failed check (its `check_ok`,
    // its warnings) stays with the read, visible wherever it is shown, and ends no standing offer.
    function mergeRead(status) {
        const held = latest || {};
        if (updateCheckoutUnverified(status) || (held.update_channel && status.update_channel && held.update_channel !== status.update_channel)) {
            return { ...status };
        }
        const merged = { ...status };
        if (sameHead(held, status)) {
            Object.assign(merged, checkoutObservations(status, true));
            if (readProvesOffer(status)) {
                for (const key of TIP_FACTS) {
                    if (key in held && (newerStamp(held.checked_at, status.checked_at) || !(key in status))) {
                        merged[key] = held[key];
                    }
                }
            } else if (status.available !== true) {
                // The facts of a check stay together: the held check's reading — its `available` with the very stamp
                // and target it was verified with — stands as the last known one. A read that itself claims an
                // available update is taken as it stands (the toast's proof is announceableTarget's own); one whose
                // `available: false` is the producer's default while it proves nothing must not erase the standing offer.
                for (const key of CHECK_FACTS) if (key in held) merged[key] = held[key];
            }
        }
        if (!('update_channel' in status) && 'update_channel' in held) merged.update_channel = held.update_channel;
        return merged;
    }

    // The panel's coalescing (updates.js loadStatus): one read in flight; a newer notice owns the next read.
    let reading = null;
    let readAgain = false;
    let disposed = false;
    function refresh() {
        readAgain = true;
        if (reading) return reading;
        reading = (async () => {
            while (readAgain && !disposed) {
                readAgain = false;
                // A check that answers while this read runs owns the row's check axis; this answer cannot be ordered
                // against it (its snapshot may be older or newer — a restart, a new channel), so instead of being
                // discarded or painting over the settled check, one coalesced re-read observes the state the check
                // left behind. A channel saved while the read runs leaves the answer speaking for a selection the
                // row has left: the same one coalesced re-read serves it. No polling: the re-read runs once per
                // overlap, only when a check genuinely answered or the selection genuinely changed.
                const answered = checkAnswered;
                const epoch = channelEpoch;
                const ticket = updateReadTicket();
                const status = await safe(readStatus);
                if (readAgain || disposed) continue; // superseded: never render an older answer
                if (answered !== checkAnswered || epoch !== channelEpoch) { readAgain = true; continue; }
                // The row's own reads are ordered like another surface's: one asked before a reading taken since says
                // nothing, nor does one that read an older attempt record than the row holds (attemptAhead); the same
                // record read further along stays, and a status the server could not read changes no check the row
                // knows (overUnreadStatus); a read that failed outright hides nothing either.
                const refused = updateCheckoutUnverified(status), ahead = attemptAhead(latest, status);
                const taken = Boolean(status) && ticket > latestTicket && (refused || !ahead)
                    && !staleRestartCheckoutRefusal(status, ticket);
                if (taken) {
                    const kept = ahead || furtherStage(latest, status)
                        ? Object.fromEntries((refused ? ATTEMPT_RECORDS : ATTEMPT_FACTS).map((key) => [key, latest[key]])) : null;
                    latest = withAttemptFacts(mergeRead(overUnreadStatus(latest, status)), kept);
                    readProven = readProvesOffer(status);
                    if (refused || !kept) latestTicket = ticket;
                    channelUnknown = false; // any readable status names the channel this install holds now
                    retireOutcome(latest);
                }
                renderPill();
                // The other surfaces hear it: a channel named here first (another window's save read here first) is the
                // open page's too, and its pending answers leave a selection it had read (updates.js channelSaved).
                shareStatusRead(taken && latest, ticket, 'row');
            }
        })().finally(() => { reading = null; });
        return reading;
    }

    const disposers = [];
    const listen = (event, handler) => {
        const dispose = ws?.on?.(event, handler);
        if (typeof dispose === 'function') disposers.push(dispose);
    };
    listen('update_status_ready', refresh);
    listen('update_progress_changed', refresh);
    listen('open', (event = {}) => {
        if (event.previouslyConnected === true) refresh();
    });
    const onDismissed = (event) => (event?.type === 'ouro:language-changed' ? withPassiveLookups(renderPill) : renderPill());
    // A channel saved while an old offer stands: the accepted save is settings_controls.js's `ouro:settings-updated`
    // naming this row (both entries of the setting — the Settings page and the Dashboard's own card — emit it). All the
    // old selection said (its check facts, offers, failures, warnings and answers — visible, ARIA and on the Dashboard's
    // row alike) is invalidated for every outcome kind and only the install's own facts stand (afterChannelSave); the
    // new selection owns nothing until its own check runs, and answers still in flight for the old selection (a
    // response or a rejection) stop being the row's through the epoch. The save names the row, never the accepted
    // value: which selection this row holds is unknown until its own read names it, so a stale channel neither keys
    // the next press nor blocks the one after the read.
    const onSettingsUpdated = (event) => {
        if (!channelRowSaved(event?.detail)) return;
        channelEpoch += 1;
        channelLeft = channelUnknown ? '' : String(latest?.update_channel || '');
        latest = afterChannelSave(latest);
        readProven = true;
        channelUnknown = true;
        outcome = null;
        clearTimeout(outcomeTimer);
        renderPill();
        refresh();
    };
    const onPageShown = (event) => {
        if (event?.detail?.page === 'chat') refresh();
    };
    // Another surface's whole read, a read of the row's own out or not and whichever channel it names (another window's
    // save read there first): the newer one speaks here as it would have had the row asked it (a failed check of its
    // own ends at a check recorded since, retireOutcome). After a channel saved here one naming another channel than the
    // save left names the selection the row holds, whether or not the row's own read answered (the page's and the
    // Settings home's reads asked before the save are not shared, as the row's own epoch leaves its own).
    const onStatusRead = ({ detail = {} }) => {
        const { status, ticket, source } = detail;
        if (source === 'row' || (channelUnknown && channelLeft && status?.update_channel === channelLeft)
            || heldStatusOutranks(latest, latestTicket, status, ticket)) return;
        latest = mergeRead(status);
        readProven = readProvesOffer(status);
        latestTicket = ticket;
        channelUnknown = false;
        retireOutcome(latest);
        renderPill();
    };
    // The page's own restart, said while the page holds it and gone when it lets go (shareLocalRestart).
    const onLocalRestart = ({ detail }) => {
        if (detail?.wait === localRestart?.wait && detail?.headline === localRestart?.headline && detail?.text === localRestart?.text) return;
        localRestart = detail || null;
        renderPill();
    };
    for (const type of ['ouro:update-attempt-dismissed', 'ouro:language-changed']) window.addEventListener(type, onDismissed);  // the capsule's title is said here
    window.addEventListener('ouro:settings-updated', onSettingsUpdated);
    window.addEventListener('ouro:page-shown', onPageShown);
    window.addEventListener('ouro:update-status-read', onStatusRead);
    window.addEventListener('ouro:update-local-restart', onLocalRestart);
    mountCheck();
    // One synchronous paint of the row's starting state: mountCheck has moved the version into the control, and
    // until a status read says this install offers the check, the version is plain text — never a visible control
    // whose press would do nothing (the first read may take seconds, or never answer). No capsule is created here:
    // nothing has been read yet.
    renderCheck();
    refresh();

    return {
        refresh,
        dispose() {
            disposed = true;
            disposers.splice(0).forEach((dispose) => dispose());
            for (const type of ['ouro:update-attempt-dismissed', 'ouro:language-changed']) window.removeEventListener(type, onDismissed);
            window.removeEventListener('ouro:settings-updated', onSettingsUpdated);
            window.removeEventListener('ouro:page-shown', onPageShown);
            window.removeEventListener('ouro:update-status-read', onStatusRead);
            window.removeEventListener('ouro:update-local-restart', onLocalRestart);
            clearTimeout(outcomeTimer);
            announcement.dispose();
            ownedNotice?.remove();
            row?.classList.remove('has-notice');
            markUpdate('');
            if (checker) {  // the version stays, as plain text where the page put it
                row.insertBefore(version, checker);
                [checker, said].forEach((node) => node.remove());
            }
        },
    };
}
