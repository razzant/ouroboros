import { escapeHtmlAttr as escapeHtml, lastAppVersion, watchAppVersion } from './utils.js';
import { paintStatusMark, statusMarkHtml } from './status_mark.js';
import { mountVersionList } from './update_versions.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { showToast } from './toast.js';
import { apiClient, apiFetch } from './api_client.js';
import { fmt, isEnglish, lookupString } from './i18n.js';
import {
    RECOVERY_RETRY, UPDATE_STAGE_LABELS, afterChannelSave, afterUpdateRows, assistedUpdatePhase, attemptOutcome, attemptTime, dashboardInstallFacts,
    checkFailureReason, checkedSince, failureWords, preflightDescription, preflightEvidenceRows, unfinishedRecovery, updateAttemptView, updateReadTicket,
    updateOverReview, updateRestartReadiness, updateTarget, applyTitle, verifiedUpdatePlan, relativeAge, progressVerdict,
    bindUpdateRefreshEvents, heldStatusOutranks, newerStamp, sameHead, shareLocalRestart, shareStatusRead, statusReadFailed,
} from './update_status.js';
import { destroyChatMarkdown, enhanceChatMarkdown, mountChatMarkdown } from './chat_markdown.js';
import { remoteImpactText, updateEffectsText } from './update_effects.js';
import { openTaskReference, taskReferenceHtml } from './task_reference.js';
import { mountTabSettings, setDashboardAnswerText } from './dashboard.js';
import { livePageShown, mountLivePage, watchLivePage } from './live_pages.js';
import { bindScrollFade, restoreFocusWithoutReveal, syncFoldStops } from './scroll_fade.js';

// Known non-state warnings are folded into their verdict states; everything
// else is surfaced verbatim so a backend warning class can never vanish.
const STATE_WARNINGS = new Set(['official_status_requires_check', 'managed_updates_unavailable']);
// The headline's one mark per tone (status_mark.js), and the facts said beside it; the rest is the card's Details.
const TONE_MARKS = { ok: 'ok', warn: 'owner', error: 'failed' };
const HEADLINE_FACTS = new Set(['App', 'Official repo', 'Channel']);

function repoSlug(url) {
    const match = /github\.com[/:]([^/]+\/[^/.]+)/.exec(String(url || ''));
    return match ? match[1] : String(url || '');
}

function extraWarnings(data) {
    return (Array.isArray(data.warnings) ? data.warnings : [])
        .filter((w) => !STATE_WARNINGS.has(String(w).split(':', 1)[0]) && !STATE_WARNINGS.has(w));
}

const LOCAL_CHANGES = { absent: 'none', present: 'present', unknown: 'unknown' };

// Why an available update is a caution: content of the checkout's own, an
// unknown comparison, or uncommitted work (stashed and restored around the update).
function unsafeUpdateHint(data) {
    const parts = [];
    if (data.local_changes === 'present') {
        parts.push('This checkout changed since its last shared commit with the official line; applying merges those changes.');
    } else if (data.local_changes !== 'absent') {
        parts.push('Could not compare this checkout with the official line; applying merges any local changes.');
    }
    if (data.dirty) parts.push('Uncommitted changes are stashed and restored around the update.');
    return parts.join(' ');
}

export { statusReadFailed };
export function applyFailureText(err) {
    const body = err?.body || {};
    const parts = [failureWords(err)];
    if (body.reason) parts.push(`reason: ${body.reason}`);
    if (Array.isArray(body.blockers) && body.blockers.length) {
        parts.push(`blocked by: ${body.blockers.slice(0, 5).join(', ')}`);
    }
    if (body.rolled_back) parts.push('the update was rolled back');
    if (body.smoke) parts.push('the post-update smoke check failed');
    if (typeof body.estimated_wave_usd === 'number') {
        parts.push(`assisted review needs ~$${body.estimated_wave_usd}` + (
            typeof body.remaining_usd === 'number' ? ` of $${body.remaining_usd} remaining` : ''
        ));
    }
    if (body.stash_note) parts.push(body.stash_note);
    return parts.join(' · ');
}

const waitsForUpdate = (v) => !v.managed && ['available', 'available_unsafe'].includes(v.state);
const shortUpdate = (v) => v.managed ? v.headline : ({ unchecked: 'Not checked', check_failed: 'Could not check', unmanaged: 'Managed updates unavailable' })[v.state]
    || String((waitsForUpdate(v) ? v.target : v.headline) || '').replace(/\.$/, '');
function sayUpdate(v, brief, element = null) {
    const source = brief ? shortUpdate(v) : v.headline;
    const exact = !isEnglish() && lookupString(source, element); // Honor existing (including scoped) chrome translations, without reporting data as misses.
    if (exact?.found) return exact.text;
    if (!v.managed && v.state === 'current') return fmt('Up to date · {version}', { version: v.version });
    if (!waitsForUpdate(v)) return fmt(source);  // all other headlines are closed client sentences, never the reported error
    const target = v.changes ? fmt(v.changes === 1 ? '{n} new change' : '{n} new changes', { n: v.changes }) : v.target;
    return brief ? String(target).replace(/\.$/, '') : fmt('Update available: {target}', { target });
}
export const updateRowAnswer = (v) => ({ text: sayUpdate(v, true), owner: waitsForUpdate(v) });
export const updateReadingForDashboard = (status, v = updateVerdict(status), phase = '', ticket = 0, channel = '') => ({
    key: shortUpdate(v), state: v.state, say: (node) => sayUpdate(v, true, node), owner: waitsForUpdate(v), checkedAt: String(status.checked_at || ''),
    head: { current_sha: status.current_sha, current_version: status.current_version, update_progress: status.update_progress }, ticket,
    channel: String(status.update_channel || channel), ...dashboardInstallFacts(status, v, phase, ticket),
});

// Durable status × local phase × clock → headline, facts and a real next action (ARCHITECTURE §3).
// The App chip stamps the launching app, while the headline names the running code.
function channelVerdict(data = {}, phase = '', appVersion = '', checkFailed = false) {
    const checkedAge = relativeAge(data.checked_at);
    const checkedAgo = checkedAge ? `checked ${checkedAge}` : '';
    const chips = appVersion ? [{ label: 'App', value: appVersion }] : [];
    if (data.official_repo_url) chips.push({ label: 'Official repo', value: repoSlug(data.official_repo_url) });
    if (data.target_ref) chips.push({ label: 'Target', value: data.target_ref });
    if (data.update_channel) chips.push({ label: 'Channel', value: data.update_channel });
    // Commit counts are history (the updater's own merges count too); whether the
    // checkout holds content of its own is the server's `local_changes` fact.
    const commits = [];
    if (data.behind) commits.push(`${data.behind} incoming`);
    if (data.ahead) commits.push(`${data.ahead} local`);
    if (commits.length) chips.push({ label: 'Commits', value: commits.join(' / ') });
    if (LOCAL_CHANGES[data.local_changes]) {
        chips.push({ label: 'Local changes', value: data.local_changes === 'present'
            ? `present since ${String(data.local_changes_base || '').slice(0, 8)}` : LOCAL_CHANGES[data.local_changes] });
    }
    if (data.dirty_count) chips.push({ label: 'Uncommitted', value: `${data.dirty_count} file(s)` });

    const warnings = extraWarnings(data);
    const base = { chips, warnings, checkedAgo };
    // `recoveryInstruction`: this verdict's hint is the quit/reopen instruction, so Last attempt does not repeat one.
    if (data.update_tx?.active && data.update_tx.local_work_recovery) {
        return { ...base, state: 'resolving', tone: 'warn', recoveryInstruction: true,
            headline: 'Local changes still need recovery confirmation.',
            hint: 'Quit and reopen the desktop app, or restart the server process for a web deployment. '
                + 'In-app Restart is deferred to preserve the current files. The saved update stash is retained.',
            action: { id: 'check', label: 'Check again' } };
    }
    const attempt = data.update_progress;
    const recovery = data.update_tx?.active && (
        ['corrupt', 'gate_blocked', 'marker_cleanup_retry'].includes(data.update_tx.phase)
        || attemptOutcome(attempt) === 'failed' || (!attempt?.active && attempt?.result === 'failed')
    );
    if (recovery) phase = ''; // Durable recovery always outranks an older progress observation.
    if (!recovery && !['restarting', 'restart_needed', 'restart_required'].includes(phase)) {
        const pendingRequest = ['checking', 'preflighting', 'updating'].includes(phase);
        const currentExecution = data.update_progress?.active || data.update_progress?.result === 'restart_requested';
        const progress = !pendingRequest || currentExecution ? progressVerdict(data, base) : null;
        if (progress) return progress;
    }

    if (phase === 'loading') return { ...base, state: 'loading', tone: 'neutral', headline: 'Loading update status…', hint: '', action: null };
    if (phase === 'checking') return { ...base, state: 'checking', tone: 'neutral', headline: 'Checking the official channel…', hint: '', action: { id: 'check', label: 'Checking…', disabled: true } };
    if (phase === 'preflighting') return { ...base, state: 'preflighting', tone: 'neutral', headline: 'Preparing the update…', hint: '', action: { id: 'update', label: 'Preparing…', disabled: true } };
    if (phase === 'updating') return { ...base, state: 'updating', tone: 'neutral', headline: 'Applying the update…', hint: '', action: { id: 'update', label: 'Updating…', disabled: true } };
    if (phase === 'restarting') return { ...base, state: 'restarting', tone: 'ok', headline: 'Restarting the server…', hint: 'This page updates itself when the server is back.', action: { id: 'restart', label: 'Restarting…', disabled: true } };
    if (phase === 'restart_required') return { ...base, state: 'restart_required', tone: 'warn', headline: 'The update needs a restart that could not be requested automatically.', hint: 'Restart Ouroboros to finish.', action: { id: 'restart', label: 'Restart now' } };
    // Distinct from restart_required (the update is applied, or recorded for the restart exit when its target lacks the
    // store, and only its restart is missing): here the operation did NOT complete — the runtime just cannot continue
    // without a restart (failed writer fence, failed rollback, rollback landed without its restart).
    if (phase === 'restart_needed') return { ...base, state: 'restart_needed', tone: 'warn', headline: 'Ouroboros needs a restart before updates can continue.', hint: 'The last operation could not complete cleanly; restart, then retry.', action: { id: 'restart', label: 'Restart now' } };
    // A read that failed after one that did says so, under a restart the install is known to need; the channel's last
    // confirmed reading is only what was seen then.
    if (data.lastObservedAttempt?.guidance || data.lastConfirmed) {
        const seen = data.lastConfirmed, ago = relativeAge(seen?.checkedAt);
        return { ...base, state: 'status_unavailable', tone: 'neutral', codes: warnings, warnings: [],
            headline: 'Could not refresh update status.', hint: seen ? `Last confirmed${ago ? ` ${ago}` : ''}: ${seen.words}` : '',
            action: { id: 'check', label: 'Check again' } };
    }

    const unmanaged = data.managed === false
        || (Array.isArray(data.warnings) && data.warnings.includes('managed_updates_unavailable'));
    if (unmanaged) {
        return {
            ...base,
            state: 'unmanaged', tone: 'disabled',
            headline: 'Managed updates are unavailable for this checkout.',
            hint: 'Use git directly, or install a launcher-managed build.',
            action: null,
        };
    }
    if (data.update_tx?.active) {
        const txPhase = String(data.update_tx.phase || '');
        const task = data.update_tx.task_id ? ` (task ${data.update_tx.task_id})` : '';
        if (txPhase === 'corrupt') {
            // Boot recovery quarantines readable corruption when no live merge is present. It deliberately leaves
            // unreadable/rename-failed or merge-owned markers fail-closed. The in-app restart is itself deferred while
            // the marker is corrupt, so do not offer a control that cannot reach that boot recovery path.
            return {
                ...base,
                state: 'resolving', tone: 'error', recoveryInstruction: true,
                headline: 'The update transaction marker is corrupt.',
                hint: 'Quit and reopen Ouroboros so boot recovery can quarantine readable corruption when no merge is active. The in-app restart is deferred while this marker is corrupt. If this state remains after reopening, inspect the marker file (ouroboros-update-tx.json in the repository .git directory) manually, then check again.',
                action: { id: 'check', label: 'Check again' },
            };
        }
        const unfinished = unfinishedRecovery(attempt, data.update_tx);
        if (unfinished) {
            // The bound attempt's own boot report outranks the phase it left behind (an assisted one included); the
            // phase keeps its own control: pending_boot_smoke still allows the in-app Restart that reruns that recovery.
            return {
                ...base,
                state: 'resolving', tone: 'error', recoveryInstruction: true,
                headline: unfinished.headline,
                hint: RECOVERY_RETRY,
                action: txPhase === 'pending_boot_smoke' ? { id: 'restart', label: 'Restart now' }
                    : { id: 'check', label: 'Check again' },
            };
        }
        // The phase alone proves nothing (update_status.js updateRestartReadiness): the restart is offered once this
        // attempt's own check before it passed; until then the check is the update's stage, as an ordinary update's is,
        // and a transaction that does not say keeps the plain active-transaction reading below.
        const readiness = updateRestartReadiness(data.update_tx);
        if (readiness === 'ready') {
            return {
                ...base,
                state: 'resolving', tone: 'warn',
                headline: 'An update is waiting for a restart to finish.',
                hint: 'Restart Ouroboros to run the post-update checks and complete it.',
                action: { id: 'restart', label: 'Restart now' },
            };
        }
        if (readiness === 'checking') {
            return {
                ...base,
                state: 'resolving', tone: 'neutral',
                headline: UPDATE_STAGE_LABELS.checking,
                hint: 'The update finishes with a restart once these checks pass.',
                action: { id: 'check', label: 'Check again' },
            };
        }
        if (txPhase === 'gate_blocked' || txPhase === 'marker_cleanup_retry') {
            // The in-app restart defers in these phases (server_restart._safe_restart_serialized),
            // so only a new process reaches boot recovery: offer no Restart control.
            return {
                ...base,
                state: 'resolving', tone: 'error', recoveryInstruction: true,
                headline: 'An update attempt stopped mid-flight and needs recovery.',
                hint: `Phase: ${txPhase}. Quit and reopen the desktop app, or restart the server process for a web deployment: boot recovery retries the rollback/cleanup. The in-app Restart is deferred in this phase.`,
                action: { id: 'check', label: 'Check again' },
            };
        }
        if (assistedUpdatePhase(txPhase)) {
            return {
                ...base,
                state: 'resolving', tone: 'warn',
                headline: 'A conflicting update is being resolved under review.',
                hint: `Watch progress in chat${task}. Applying another update waits for this resolution.`,
                action: null,
            };
        }
        return {
            ...base,
            state: 'resolving', tone: 'warn',
            headline: 'An update transaction is still active.',
            hint: `Phase: ${txPhase || 'unknown'}. Another update waits until it settles.`,
            action: null,
        };
    }
    const requiresCheck = !data.from_cache && Array.isArray(data.warnings) && data.warnings.includes('official_status_requires_check');
    if (requiresCheck && !data.checked_at && !checkFailed) {
        return {
            ...base,
            state: 'unchecked', tone: 'neutral',
            headline: 'Official update status has not been checked yet.',
            hint: '',
            action: { id: 'check', label: 'Check for updates' },
        };
    }
    // A failure says so in words (a first check known here to have failed too, `checkFailed`), its codes are the record's.
    if (data.check_ok === false || (checkFailed && !data.checked_at)) {
        const lastGood = relativeAge(data.checked_at);
        return {
            ...base, checkedAgo: '', codes: warnings,
            state: 'check_failed', tone: 'error',
            headline: 'Could not check the official update channel.',
            hint: lastGood ? `The last good check was ${lastGood}.` : 'Try again when the network is available.',
            warnings: [],
            action: { id: 'check', label: data.checked_at ? 'Check again' : 'Check for updates' },
        };
    }
    // The versions are the headline; the commits they name are the record's.
    const currentVersion = data.current_version || 'unknown';
    if (data.current_short_sha) chips.push({ label: 'Running commit', value: data.current_short_sha });
    if (data.available) {
        const latestVersion = data.latest_version || 'unknown';
        const unsafe = !data.safe_to_apply;
        const target = updateTarget(data);
        if (data.latest_short_sha) chips.push({ label: 'Update commit', value: data.latest_short_sha });
        if (data.latest_message) chips.push({ label: 'Latest', value: data.latest_message });
        return {
            ...base,
            state: unsafe ? 'available_unsafe' : 'available',
            tone: unsafe ? 'warn' : 'ok',
            target, changes: currentVersion === latestVersion ? data.behind : 0, headline: `Update available: ${target}`,
            hint: unsafe ? unsafeUpdateHint(data) : '',
            action: { id: 'update', label: `Update to ${latestVersion}` },
        };
    }
    // "Up to date" is only claimed over an actual check result: a fresh
    // check_ok, or a cache-carried timestamp of the last real check.
    if (data.check_ok === true || data.checked_at) {
        return {
            ...base,
            state: 'current', tone: 'ok',
            version: currentVersion, headline: `Up to date · ${currentVersion}`,
            hint: '',
            action: { id: 'check', label: 'Check again' },
        };
    }
    return {
        ...base, codes: warnings,
        state: 'unknown', tone: 'neutral',
        headline: 'Update status is unknown.',
        hint: 'Run a check to get the official status.',
        warnings: [],
        action: { id: 'check', label: 'Check for updates' },
    };
}

/** The verdict every Updates surface paints (its page, the Dashboard's row, Settings): the channel's own, except that a
 *  managed deployment's administrator replaces the serving program (deployment_policy), whatever was checked: no check
 *  or update is offered there (`managed`), only a restart of the same program. */
export function updateVerdict(data = {}, phase = '', appVersion = '', checkFailed = false) {
    const verdict = channelVerdict(data, phase, appVersion, checkFailed);
    const managed = String(data.managed_by_deployment || '');
    return !managed ? verdict : { ...verdict, managed: true, headline: 'Managed by your organization', hint: managed,
        action: verdict.action?.id === 'restart' ? verdict.action : null };
}

// The description arrives with status as `letter`. Main can write it independently or at the owner's
// request. A check alone records facts. After Apply, the same text becomes history with its own range.

const LETTER_BUSY_PHASES = new Set(['preflighting', 'updating', 'restarting']);
// The request's own task statuses during which it may still save, and what each says: only `running` writes; the rest
// wait to run (paused or held among them: the task's door shows which), were interrupted, or are asked to stop.
const LIVE_REQUEST_STATUSES = new Map([['requested', 'is waiting to run'], ['scheduled', 'is waiting to run'],
    ['running', 'is still running'], ['interrupted', 'was interrupted'], ['cancel_requested', 'has been asked to stop']]);
// Applied prose is history, even when the running commit is the merge that adopted its target.
const LETTER_LABELS = { pending: "What's new", applied: 'What changed in this version', superseded: "What's new", other: "What's new" };

function noLetterView() {
    return { state: 'none', relation: '', markdown: '', meta: { authorVersion: '', targetVersion: '', writtenAt: '', ageText: '' },
        failure: null, label: '', note: '', covers: '', writeKey: null, action: null, rewrite: null, request: null };
}

const shortRange = (key) => (key?.base_sha && key?.target_sha
    ? `${String(key.base_sha).slice(0, 8)} → ${String(key.target_sha).slice(0, 8)}` : '');
const sameRange = (a, b) => Boolean(a?.base_sha && a?.target_sha
    && a.base_sha === b?.base_sha && a.target_sha === b?.target_sha);
const fitsFeed = (key, seen) => ['update_channel', 'target_ref'].every((field) =>
    !key?.[field] || !seen?.[field] || key[field] === seen[field]);
// One release line: its channel, and a branch channel's ref; Stable names each release by its own tag ref
// (supervisor/update_source.py), so there the channel alone is the line.
const sameLine = (key, checked) => Boolean(key?.update_channel && key.update_channel === checked?.update_channel
    && (key.update_channel === 'stable' || (key.target_ref && key.target_ref === checked.target_ref)));

function requestView(letter) {
    const request = letter?.request;
    if (!request?.task_id) return null;
    const unobserved = request.status === 'running' && request.execution_observation === 'unknown';
    const unknown = request.stop_state === 'unknown' || (unobserved && !request.stop_state && request.cancel_state !== 'pending');
    const status = String(unknown ? 'unknown' : request.status || 'unknown');
    return { taskId: String(request.current_task_id || request.task_id), mode: String(request.mode || ''), key: request.key || {},
        requestedAt: String(request.requested_at || ''), replacesRevision: request.replaces_revision, status, saved: request.saved === true,
        live: LIVE_REQUEST_STATUSES.has(status) && !request.stop_state && !unobserved, unknown: status === 'unknown', stop: request.stop_state,
        stopping: request.cancel_state === 'pending' || status === 'cancel_requested',
        held: LIVE_REQUEST_STATUSES.has(status) || status === 'unknown' };
}

// A failed source read can still read the local writer. Keep only prose the previous view showed
// and do not carry it into a different known offer or feed. A readable null still clears it.
export function retainUnreadLetter(status, previous, receipt = null) {
    const prior = previous?.letter;
    if (!prior || (!status.letter_unavailable && (!status.letter || (status.check_ok !== false && !statusReadFailed(status))))) return status;
    const shown = updateLetterView(previous, '', { taskId: receipt?.taskId, replacesRevision: receipt?.replacesRevision });
    const { key, revision, author, author_version, target_version, written_at, request,
        relation, description_current, checked_key, qualification } = prior;
    const offered = { base_sha: status.running_sha ?? status.current_sha, target_sha: status.checked_target_sha || status.latest_sha };
    const sameOffer = !status.available || sameRange(shown.partialFor || (description_current && key), offered);
    const observedFeed = prior.observedFeed || { update_channel: previous.update_channel, target_ref: previous.target_ref };
    const kept = sameOffer && fitsFeed(observedFeed, status.update_channel === 'stable' ? { update_channel: 'stable' } : status);
    return { ...status, letter: { text: kept ? shown.markdown : '', key, revision, author, author_version, target_version,
        written_at, relation, description_current, checked_key, qualification, observedOffer: kept ? shown.partialFor : null,
        observedFeed: kept ? observedFeed : null,
        request: !status.letter_unavailable ? status.letter.request
            : requestView(prior)?.held ? { ...request, status: 'unknown', stop_state: undefined } : request } };
}

// A whole read failed. Keep the last attempt as presentation only: no live transaction,
// available range or Restore target can be inferred from it.
export function lastObservedAttempt(status) {
    if (status?.lastObservedAttempt) return status.lastObservedAttempt;
    if (!status?.update_tx?.active && !status?.update_progress?.operation_id) return null;
    const verdict = channelVerdict(status);
    const held = ['resolving', 'updating', 'restarting', 'restart_needed', 'restart_required'].includes(verdict.state);
    const view = updateAttemptView(status.update_progress, status.update_tx,
        { showRecoveryInstruction: !verdict.recoveryInstruction });
    return { guidance: held ? [verdict.headline, verdict.hint].filter(Boolean).join(' ') : '',
        view: view && { ...view, restoreTarget: '' }, afterUpdate: status.after_update };
}

// What a finished request that saved nothing leaves to say; a saved one says nothing.
function endedRequestNote(request) {
    if (!request || request.held || request.saved) return '';
    const how = { completed: 'finished', failed: 'failed', cancelled: 'was stopped' }[request.status];
    return how ? `The last description task ${how} without saving a description.`
        : 'The last description task left no readable result; nothing was saved.';
}

// Who writes for which range: the request's task in its own state, its range named unless it writes the update the
// section concerns. Only a running task with no Stop being carried out (`cancel_state` pending, or a legacy
// cancel_requested beside the honest status) writes; unknown is never running, a landed save prepares nothing.
function writerNote(request, own, replacing) {
    if (!request?.held) return '';
    const range = own ? '' : shortRange(request.key), of = range ? ` of ${range}` : '', id = request.taskId;
    if (request.unknown) return `The description task’s status is unknown (task ${id}); no new author will be `
        + `requested until its status can be read.${range ? ` That task covers ${range}.` : ''}`;
    const state = request.stopping ? 'has been asked to stop' : ({ held: 'is on hold', pausing: 'is being paused' })[request.stop]
        || LIVE_REQUEST_STATUSES.get(request.status);
    const asked = attemptTime(request.requestedAt), what = `description${of}${asked ? ` you asked for on ${asked}` : ''}`;
    if (request.saved) return `Ouroboros saved the description${of}; its task (${id}) ${state}.`;
    return `${request.status === 'running' && !request.stop && !request.stopping ? `Ouroboros is writing the ${what}` : `The ${what} is `
        + `not saved yet; its task ${state}`} (task ${id}).${replacing ? ' The displayed text stays until its replacement is saved.' : ''}`;
}

// A press that got no usable answer. Only an answer that establishes the refusal says nothing was asked: a 400, or the
// endpoint's own 409/503 facts (reason, legal_ranges, a running task). A 503 task_status_unknown is shown in the
// endpoint's own words, which name the writer whose status could not be read. Any other
// failure (a 500, a gateway's error, an unreadable or missing answer) may come after the admission, so its outcome
// stays unknown beside any writer the status shows, and nothing is sent again.
export function requestFailureText(err) {
    const body = err?.body && typeof err.body === 'object' ? err.body : {};
    const detail = String(err?.message || (err?.status ? `HTTP ${err.status}` : 'no readable answer'));
    const said = /[.!?…]$/.test(detail) ? detail : `${detail}.`;
    if (err?.status === 503 && body.reason === 'task_status_unknown') return said;
    const refused = err?.status === 400
        || ([409, 503].includes(err?.status) && Boolean(body.reason || body.legal_ranges || body.task_id));
    return refused ? `Could not request a description: ${said}`
        : `This press received no confirmation (${detail}); whether it requested a description is unknown.`;
}

// The transient record of an explicit check that did not complete: what failed, when, and the last good check it left
// in place. The headline says it over that check's own answer; once a newer read replaced that answer, the hint and
// the description's Details keep saying it, until a later check of this panel or a read of a check recorded since (render).
export function checkFailure(answer, previous, error = null) {
    return { at: new Date().toISOString(), checkedAt: String(previous?.checked_at || ''),
        text: checkFailureReason(answer, error) };
}

// The headline's ordinary check (nothing applying, recovering or unread) is Check and describe: the server checks,
// then asks for the update that check finds, so one press both finds an update and gets its description. While a
// requested task can still save it stays the check that writes nothing; recovery and transaction states keep theirs.
const DESCRIBING_CHECKS = new Set(['unchecked', 'current', 'unknown', 'check_failed']);
function checkingDescription(pending) {
    return pending === 'latest' || pending === 'check';
}

export function headlineAction(verdict, letter, { taskId, pending } = {}) {
    const action = verdict?.action || null;
    if (action?.id !== 'check' || action.disabled || !DESCRIBING_CHECKS.has(verdict.state)) {
        return action;
    }
    const choice = (taskId || requestView(letter)?.held) ? action : { id: 'describe', label: 'Check and describe' };
    if (!pending) return choice;
    return { ...choice, disabled: true, label: checkingDescription(pending) ? 'Checking…' : choice.label };
}

/** The section projects one saved text, one offer and one writer. Write after Apply uses retained material.
 * A held writer allows Check alone. The section never repeats the headline's action. `none` hides the
 * section, while `empty` can still show the request or the failure that left the update without prose. */
export function updateLetterView(data = {}, phase = '', operation = {}) {
    const letter = data?.letter && typeof data.letter === 'object' ? data.letter : {};
    if (phase === 'restarting') return noLetterView();
    const verdict = updateVerdict(data, phase);
    if (verdict.state === 'unmanaged') return noLetterView();
    const unknownOffer = verdict.state === 'unchecked' || verdict.state === 'unknown';

    const savedText = String(letter.text || '').trim();
    const key = letter.key, checked = letter.checked_key, facts = letter.qualification;
    const runningBase = String(data.running_sha ?? data.current_sha ?? '');
    const latestTarget = String(data.checked_target_sha || data.latest_sha || '');
    const checkedRange = { base_sha: runningBase, target_sha: latestTarget };
    const readable = data.check_ok !== false && !statusReadFailed(data);
    const canDescribe = readable && data.available === true;
    const liveRange = canDescribe && runningBase && latestTarget && runningBase !== latestTarget
        && data.latest_sha !== '' && (!data.latest_sha || data.latest_sha === latestTarget);
    const offered = liveRange && (!checked || (sameRange(checked, checkedRange) && fitsFeed(checked, data)))
        ? { ...checked, ...checkedRange } : null;
    const level = readable && data.available === false && (data.check_ok === true || data.checked_at);
    const history = level && runningBase && latestTarget; // Only known pins grant range-dependent actions.
    // The last observation stands in where this answer says nothing: a status read or a check that failed.
    const observation = data.letter_unavailable || (!readable && 'observedOffer' in letter);
    const observed = observation && !readable;
    // Apply and the card share the server's whole-range comparison, independent of VERSION, checkout and fact writes.
    const exact = liveRange && sameRange(key, checkedRange) && letter.description_current === true && letter.relation !== 'applied';
    const qualified = !observation && offered && sameRange(facts, offered); // Only this check's range speaks over review.
    // An earlier package of this line covers part of the offer only by the check's positive witness (`target_in_offer`).
    // An unread letter keeps the offer its last view showed, as an observation that grants no action of its own.
    const partialFor = offered && savedText && letter.target_in_offer === true && key?.base_sha === runningBase
        && sameLine(key, checked) ? offered
        : observation && (observed || sameRange(letter.observedOffer, offered)) ? letter.observedOffer || null : null;
    const request = requestView(letter);
    const held = request?.held || operation.taskId;
    // A pending press hides only its own earlier text; a readable writer supersedes that press and any receipt.
    const revisionToReplace = request?.held && !data.letter_unavailable
        ? (request.saved ? undefined : request.replacesRevision)
        : operation.pressRevision ?? operation.replacesRevision;
    const refreshing = partialFor && Number.isInteger(revisionToReplace) && revisionToReplace === letter.revision;
    const markdown = !refreshing && (exact || partialFor || level || observed) ? savedText : '';
    const state = letter.state === 'failed' ? 'failed' : (markdown ? 'ready' : 'empty');
    // A level check can name a merge holding its official target. Only retained material gives Write a range there.
    const materialKey = letter.material?.key;
    const consumed = history && materialKey?.base_sha && materialKey.base_sha !== materialKey.target_sha
        && materialKey.target_sha === latestTarget
        && (!data.update_channel || materialKey.update_channel === data.update_channel)
        && (!data.target_ref || materialKey.target_ref === data.target_ref) ? materialKey : null;
    if (!observation && !markdown && !canDescribe && !consumed && !held && state !== 'failed') return noLetterView();
    const over = qualified ? updateOverReview(facts) : null;

    const relation = markdown ? (Object.hasOwn(LETTER_LABELS, letter.relation) && !(level && !history) ? letter.relation : 'other') : '';
    const meta = {
        authorVersion: markdown ? String(letter.author_version || '') : '',
        targetVersion: markdown ? String(letter.target_version || '') : '',
        writtenAt: markdown ? String(letter.written_at || '') : '',
        ageText: markdown ? relativeAge(letter.written_at) : '',
    };
    const descriptionCurrent = Boolean(markdown && !observation && (exact || (history && letter.description_current === true)));
    const failedKey = letter.latest_failed_key;
    const failure = readable && state === 'failed' && !descriptionCurrent
        && (!failedKey || (sameRange(failedKey, checkedRange) && fitsFeed(failedKey, data)))
        ? { kind: String(letter.error_kind || ''), text: String(letter.error_text || ''),
            failedAt: String(letter.failed_at || ''), key: failedKey || null } : null;
    const found = offered || (exact ? key : consumed), writeKey = found || (history && markdown && key?.base_sha ? key : null);
    const otherRange = Boolean(markdown && !descriptionCurrent && found && !sameRange(key, found));
    const otherBase = otherRange && key?.target_sha === found.target_sha;
    const movedPast = Boolean(markdown && history && !found && !descriptionCurrent && relation !== 'applied');
    const busy = Boolean(operation.pending) || !(DESCRIBING_CHECKS.has(verdict.state)
        || verdict.state === 'available' || verdict.state === 'available_unsafe');
    let action = null;
    if (held) {
        if (verdict.action?.id !== 'check') action = { id: 'check', label: 'Check', disabled: busy };
    } else if (canDescribe && headlineAction(verdict, letter, operation)?.id !== 'describe') {
        action = { id: 'describe', label: partialFor && !data.letter_unavailable ? 'Update description' : 'Check and describe',
            disabled: busy };
    } else if (consumed && !(markdown && sameRange(key, consumed)) && !data.letter_unavailable) {
        action = { id: 'write', mode: 'write', key: writeKey, label: 'Write description', disabled: busy };
    }
    const rewrite = markdown && (exact || history) && key?.base_sha && key?.target_sha && !held && !data.letter_unavailable
        ? { mode: 'rewrite', key, label: 'Rewrite', disabled: busy } : null;
    const samePackage = Boolean(request && sameRange(request.key, writeKey));
    const ended = !observation && samePackage ? endedRequestNote(request) : ''; // Its end belongs to its own package.
    const partialNote = markdown && partialFor
        ? `This description covers an earlier update (${shortRange(key)}); changes found since are not in it.` : '';
    let textNote = '';
    if (observation) {
        textNote = markdown ? 'Showing the last readable description until the next successful refresh.'
            : 'The next successful refresh will show whether a description is available.';
    } else if (failure) {
        const when = attemptTime(failure.failedAt);
        textNote = `Refresh failed${when ? ` on ${when}` : ''}. ${markdown ? 'Previous description kept.' : 'No description is available yet.'}`;
    } else if (!markdown) {
        textNote = request?.held ? '' : ended || 'No description of this update yet.';
    } else if (otherRange && !partialFor) {
        textNote = otherBase
            ? `This description covers the same target from another starting version (${shortRange(key)}).`
            : `This description covers an earlier update (${shortRange(key)}).`;
    } else if (movedPast) {
        textNote = 'This description was written for an earlier update.';
    } else if (exact && request?.held && !samePackage) textNote = 'This description covers the available update.';
    if (ended && markdown) textNote = textNote ? `${textNote} ${ended}` : ended;
    const writer = data.letter_unavailable ? '' : writerNote(request, samePackage && !unknownOffer,
        Boolean(markdown && request && sameRange(key, request.key)));
    // Another range's known writer holds the door, including while it is paused.
    const after = offered && request?.held && !request.unknown && !samePackage && !exact
        ? `The available update (${shortRange(offered)}) can be described once that task ends.` : '';
    const note = [textNote, partialNote, writer, after, !unknownOffer ? '' : verdict.state === 'unchecked'
        ? 'The selected channel has not been checked yet.' : 'The current update range is not known.'].filter(Boolean).join(' ');

    return {
        state,
        relation,
        markdown,
        meta,
        failure,
        descriptionCurrent,
        label: (observation || (level && !history)) && markdown ? 'Saved description' : otherBase ? 'Different range'
            : (otherRange || movedPast ? 'Earlier update' : (LETTER_LABELS[relation] || "What's new")),
        note, partialFor,
        covers: markdown ? shortRange(key) : '',
        writeKey,
        action,
        rewrite,
        request,
        over: over?.line || '',
        overDetail: over?.detail || '',
    };
}

/** Content identity of a rendered description: re-render only when this changes. The markdown itself, never a
 *  length proxy — two different texts of equal length are a different description. */
function letterContentKey(view) {
    // Status and provenance updates must not replace the text being read.
    return view.markdown;
}

// Mirrors the two boot-recovery phases admitted by server.py's serialized restart path. A later backend phase remains
// safe: the UI falls through to its durable verdict instead of inventing another transient hold.
const RESTART_BOOT_PHASES = new Set(['pending_boot_smoke', 'applying_replace']);

// A reconnect proves that the browser reached a server generation after the restart request, but the managed-update
// boot finalizer can still own the durable transaction. Keep the synthetic phase until that boot-only state is gone;
// every other durable status is more truthful than "Restarting…".
export function restartStatusCanSettle(data, { afterBootNotice = false } = {}) {
    if (!data || typeof data !== 'object') return false;
    if (statusReadFailed(data)) return false;
    if (!data.update_tx?.active) return true;
    const txPhase = String(data.update_tx.phase || '');
    // update_status_ready follows the boot finalizer; status boot_deferred says a serving boot left Update alone.
    // Either way a boot phase left durable (e.g. a retry still required) now owns the UI, not synthetic restarting.
    return afterBootNotice || data.boot_deferred === true || !RESTART_BOOT_PHASES.has(txPhase);
}

// The App chip follows the health read About uses: one that lands after a status rendered re-renders the panel;
// a panel still loading keeps its loading line until its own status render. Returns the disposer.
export function bindAppVersionRender({ getStatus, render }) {
    return watchAppVersion(() => { if (getStatus()) render(); });
}

// A fact's value as HTML. A code with no break of its own (a full commit SHA) offers one at its middle, so a column
// narrower than the code reads it as two even halves instead of leaving its last character on a line of its own
// (style.css .dashboard-facts dd); copying it still copies it whole.
export function factValueHtml(value) {
    return String(value ?? '').split(/(\s+)/).map((part) => {
        if (part.length < 24 || /\s/.test(part)) return escapeHtml(part);
        const middle = Math.ceil(part.length / 2);
        return `${escapeHtml(part.slice(0, middle))}<wbr>${escapeHtml(part.slice(middle))}`;
    }).join('');
}

export function initUpdates({ mount, state, ws, onTabAnswer = null }) {
    // The tab's one root and scroller (style.css "The Dashboard tab body"): the state of the channel leads as the
    // tab's headline with its facts and one next action; the last attempt, the record's facts, the description and
    // Recovery follow, each behind its own disclosure. The channel itself is chosen in the card below.
    const page = Object.assign(document.createElement('div'), { id: 'page-updates', className: 'dashboard-body scroll-fade-y' });
    page.innerHTML = `
            <section class="ui-card updates-card" id="updates-status-card">
                <div class="dashboard-hero">
                    <p class="dashboard-hero-kicker">Official updates</p>
                    <p class="dashboard-hero-figure"><span id="updates-summary">Loading update status…</span>${statusMarkHtml('consciousness-mark updates-mark')}</p>
                    <p class="dashboard-hero-meta" id="updates-meta"></p>
                    <p class="dashboard-hero-meta" id="updates-action-note"></p>
                    <div class="dashboard-hero-actions"><button type="button" class="btn btn-primary" id="btn-update-primary" hidden></button></div>
                </div>
                <p class="updates-hint" id="updates-hint" hidden></p>
                <div class="updates-attempt" id="updates-attempt" hidden>
                    <details class="ui-disclosure updates-attempt-details" id="updates-attempt-details">
                        <summary><span class="updates-attempt-line"><time id="updates-attempt-time">Last attempt</time><span class="ui-status" id="updates-attempt-headline"></span></span></summary>
                        <dl class="dashboard-facts" id="updates-attempt-facts"></dl>
                        <details class="ui-disclosure" id="updates-attempt-raw" hidden>
                            <summary id="updates-attempt-raw-label">Raw record</summary>
                            <pre class="ui-result-details" id="updates-attempt-raw-text"></pre>
                        </details>
                    </details>
                    <button type="button" class="btn btn-default btn-sm" id="updates-attempt-restore" hidden>Restore previous version</button>
                    <p class="updates-hint" id="updates-attempt-text"></p>
                </div>
                <details class="ui-disclosure updates-facts" id="updates-facts-more" hidden><summary>Details</summary><dl class="dashboard-facts" id="updates-facts"></dl></details>
                <section class="updates-letter" id="updates-letter" aria-labelledby="updates-letter-label" hidden>
                    <div class="updates-letter-head">
                        <div class="updates-letter-heading">
                            <h4 class="updates-letter-label" id="updates-letter-label"></h4>
                            <span class="updates-letter-meta"><time id="updates-letter-meta"></time></span>
                        </div>
                        <div class="updates-letter-actions">
                            <button type="button" class="btn btn-default btn-sm updates-letter-action" id="updates-letter-action"
                                aria-describedby="updates-letter-resources" hidden></button>
                        </div>
                    </div>
                    <div class="updates-letter-note" id="updates-letter-note-line" hidden><span id="updates-letter-note" role="status" aria-live="polite"></span> <span id="updates-letter-task"></span></div>
                    <p class="ui-status updates-letter-over" id="updates-letter-over" data-tone="warn" hidden></p>
                    <div class="updates-letter-body ui-rich-content" id="updates-letter-body"></div>
                    <button type="button" class="btn btn-ghost btn-sm ui-list-more" id="updates-letter-more" aria-expanded="false" aria-controls="updates-letter-body" hidden>Read all</button>
                    <details class="ui-disclosure updates-letter-details" id="updates-letter-details">
                        <summary>Details</summary>
                        <p id="updates-letter-provenance"></p>
                        <p id="updates-letter-over-names" hidden></p>
                        <p id="updates-letter-error" hidden></p>
                        <p id="updates-letter-resources">Check and describe reads the official channel, then asks Ouroboros to describe the update it finds unless a text for it is saved or being written; Check alone writes nothing. Writing runs one ordinary Ouroboros task on your Main model, which can read the changes themselves; it may use subscription limits, local resources, or API budget.</p>
                        <button type="button" class="btn btn-default btn-sm updates-letter-rewrite" id="updates-letter-rewrite"
                            aria-describedby="updates-letter-resources" hidden>Rewrite</button>
                    </details>
                </section>
                <details class="ui-disclosure updates-recovery">
                    <summary>Recovery</summary>
                    <p class="updates-recovery-copy">Replace the active checkout with the exact official version from the selected channel. A rescue copy is saved first, but this is intentionally more destructive than an ordinary update.</p>
                    <div class="updates-recovery-actions">
                        <button type="button" class="btn btn-danger btn-sm" id="btn-update-replace">Replace with the official version</button>
                        <button type="button" class="btn btn-default btn-sm" id="updates-promote">Save recovery point</button>
                    </div>
                    <p class="updates-branch" id="updates-current"></p>
                    <h4 class="updates-subhead">Restore an earlier version</h4>
                    <div id="updates-commits" class="updates-restore-list scroll-fade-y"></div>
                    <button type="button" class="btn btn-ghost btn-sm ui-list-more" id="updates-commits-more" hidden></button>
                    <h4 class="updates-subhead">Official releases</h4>
                    <div id="updates-official-tags" class="updates-restore-list scroll-fade-y"></div>
                </details>
            </section>
            <div class="dashboard-settings-cards" data-updates-settings></div>
    `;
    mount.appendChild(page);
    mountLivePage('updates', { state, body: page });  // the one body both lists show (live_pages.js)
    // The channel: a card of choices drawn once, out of every repaint below. Each settings read marks the chosen one.
    const channelCard = page.querySelector('[data-updates-settings]');
    mountTabSettings(channelCard, 'updates', { state, cards: [{ label: 'Which updates', solo: true }], onSaved: () => channelSaved(),
        onPaint: (settings, chosen = String(settings?.OUROBOROS_UPDATE_CHANNEL ?? '')) => channelCard.querySelectorAll('[data-setting-value]').forEach((choice) => {
            if (choice.dataset.settingValue === chosen && choice.getAttribute('aria-pressed') !== 'true') queueMicrotask(() => { if (channelSaved(chosen)) render(); }); // the mark moves: this read names the channel, once the page is set up
            choice.setAttribute('aria-pressed', String(choice.dataset.settingValue === chosen));
        }),
        custom: (row) => `<div class="settings-choices" role="group" aria-labelledby="setting-${row.id}-name">${row.control.options.map((option) =>
            `<button type="button" class="settings-choice dashboard-choice" data-setting-value="${option.value}" aria-pressed="false"><span class="settings-choice-name"><span class="settings-choice-label">${option.label}</span></span>`
            + `<span class="settings-choice-note">${option.note}</span></button>`).join('')}</div>` });

    const primaryBtn = page.querySelector('#btn-update-primary');
    let restartNeeded = false;  // panel-lifetime restart continuation (no durable marker exists for fence/rollback refusals)
    let replaceInFlight = false; // latch: a pending recovery request keeps Replace disabled across re-renders (tab reopen included)
    const replaceBtn = page.querySelector('#btn-update-replace');
    const dot = page.querySelector('.updates-mark');
    const summary = page.querySelector('#updates-summary');
    const hint = page.querySelector('#updates-hint');
    const factsMore = page.querySelector('#updates-facts-more');
    const facts = page.querySelector('#updates-facts');
    const attemptSection = page.querySelector('#updates-attempt');
    const attemptHeadline = page.querySelector('#updates-attempt-headline');
    const attemptWhen = page.querySelector('#updates-attempt-time');
    const attemptText = page.querySelector('#updates-attempt-text');
    const attemptFacts = page.querySelector('#updates-attempt-facts');
    const attemptRestore = page.querySelector('#updates-attempt-restore');
    const attemptRaw = page.querySelector('#updates-attempt-raw');
    const attemptRawLabel = page.querySelector('#updates-attempt-raw-label');
    const attemptRawText = page.querySelector('#updates-attempt-raw-text');
    const meta = page.querySelector('#updates-meta');
    const actionNote = page.querySelector('#updates-action-note');
    const current = page.querySelector('#updates-current');
    const commitsDiv = page.querySelector('#updates-commits');
    const commitsMore = page.querySelector('#updates-commits-more');
    const officialTagsDiv = page.querySelector('#updates-official-tags');
    // Both Recovery lists are panel-lifetime vertical scrollers; Official releases has no focusable rows inside,
    // so it becomes a named keyboard scroll region whenever it overflows.
    bindScrollFade(commitsDiv);
    bindScrollFade(officialTagsDiv, { region: 'Official releases' });
    const letterSection = page.querySelector('#updates-letter');
    const letterLabel = page.querySelector('#updates-letter-label');
    const letterMeta = page.querySelector('#updates-letter-meta');
    const letterMore = page.querySelector('#updates-letter-more');
    const letterAction = page.querySelector('#updates-letter-action');
    const letterRewrite = page.querySelector('#updates-letter-rewrite');
    const letterNote = page.querySelector('#updates-letter-note');
    const letterNoteLine = page.querySelector('#updates-letter-note-line');
    const letterTask = page.querySelector('#updates-letter-task');
    const letterBody = page.querySelector('#updates-letter-body');
    const letterProvenance = page.querySelector('#updates-letter-provenance');
    const letterOver = page.querySelector('#updates-letter-over');
    const letterOverNames = page.querySelector('#updates-letter-over-names');
    const letterError = page.querySelector('#updates-letter-error');
    let pendingDescription = ''; // latest, check, write or rewrite, shared by both places a press can start
    let pendingRefreshRevision; // Only the partial text visible at this window's press.
    let letterRefreshError = null;
    let letterRequestNotice = null; // this press's refusal or uncertainty
    let unrefreshedReceipt = null; // a confirmed reply stands until a successful status read
    let letterDisposer = null, letterKey = null;
    // "Read all" and data-fold-clipped share one measured condition driven by observing the body and its
    // direct children: visibility, column/viewport resizes, and late child growth all re-measure natively.
    let letterMeasureFrame = null;
    const letterSizes = typeof ResizeObserver === 'function' ? new ResizeObserver(() => scheduleLetterMeasure()) : null;
    let letterDoor = '';
    let latestStatus = null, latestTicket = 0; // the issue order of the read whose attempt facts it holds
    let phase = 'loading';
    let restartReconcileInFlight = false;
    let restartReconcileQueued = false;
    let restartReconcileAfterBootNotice = false;

    // The headline's facts are one flat line (the app, the official repository, the channel); the rest of the record is
    // the card's Details. A group heading spans both columns of a facts list.
    const factLine = (chip) => escapeHtml(chip.label === 'App' ? `App ${chip.value}` : chip.label === 'Channel' ? `${chip.value} channel` : chip.value);
    const factRowHtml = (row) => (row.head ? `<dt class="updates-facts-head">${escapeHtml(row.head)}</dt>`
        : `<dt>${escapeHtml(row.label)}</dt><dd>${factValueHtml(row.value)}</dd>`);

    // The letter body hosts rendered markdown, so its enhancement owns real
    // resources (Chart instances, mermaid timers, a click handler). Release
    // them BEFORE the innerHTML that would orphan them.
    function releaseLetterBody() {
        letterSizes?.disconnect();
        if (letterMeasureFrame !== null) {
            cancelAnimationFrame(letterMeasureFrame);
            letterMeasureFrame = null;
        }
        if (letterDisposer) {
            letterDisposer();
            letterDisposer = null;
        } else {
            destroyChatMarkdown(letterBody);
        }
    }

    function observeLetterSize() {
        if (!letterSizes) return;
        letterSizes.disconnect();
        letterSizes.observe(letterBody);
        for (const child of letterBody.children) letterSizes.observe(child);
    }

    // Keep visible/straddling blocks and full-text accessibility/selection live while taking only
    // fully out-of-view fragments out of sequential keyboard order via the shared fold-stop owner. A control the
    // keyboard holds that a reflow newly folds away hands its focus to Read all without moving the reading place: Enter
    // never follows a link nobody can see, and opening the text frees the order again.
    function syncLetterStops(clipped) {
        const limit = clipped ? letterBody.getBoundingClientRect().bottom : 0;
        const held = clipped && letterBody.contains(document.activeElement) ? document.activeElement : null;
        const wasStopped = Boolean(held?.closest('[data-fold-stop]'));
        syncFoldStops(letterBody, clipped, (el) => el.getBoundingClientRect().top >= limit - 1);
        if (held && !wasStopped && held.closest('[data-fold-stop]')) restoreFocusWithoutReveal(letterMore);
    }

    function resetLetterFold() {
        letterBody.classList.remove('is-open');
        letterBody.removeAttribute('data-fold-clipped');
        syncLetterStops(false);
        letterMore.textContent = 'Read all';
        letterMore.setAttribute('aria-expanded', 'false');
        letterMore.hidden = true;
    }

    function scheduleLetterMeasure() {
        if (letterMeasureFrame !== null || letterBody.hidden || letterBody.classList.contains('is-open')) return;
        letterMeasureFrame = requestAnimationFrame(() => {
            letterMeasureFrame = null;
            measureLetter();
        });
    }

    function measureLetter() {
        if (letterBody.hidden || letterBody.classList.contains('is-open') || !letterBody.clientHeight) return;
        const clipped = letterBody.scrollHeight > letterBody.clientHeight + 1;
        letterBody.toggleAttribute('data-fold-clipped', clipped);
        letterMore.hidden = !clipped;
        letterMore.textContent = 'Read all';
        letterMore.setAttribute('aria-expanded', 'false');
        syncLetterStops(clipped);
    }

    /** The letter is a fact: no control the markdown pipeline adds may survive in it. */
    function stripLetterControls(root = letterBody) {
        root.querySelectorAll('button').forEach((control) => control.remove());
    }

    /** The Apply confirmation's copy of the description: the same pipeline and scrub as the panel, under the
     *  host's line about what the range brings over a review outcome; either may be absent. */
    function mountDescription(container, markdown, over = '') {
        if (over) {
            const line = document.createElement('p');
            line.className = 'ui-status updates-letter-over';
            line.dataset.tone = 'warn';
            line.textContent = over;
            container.append(line);
        }
        if (!markdown) return undefined;
        const heading = document.createElement('h4');
        heading.className = 'updates-letter-label';
        heading.textContent = "What's new";
        const body = document.createElement('div');
        body.className = 'updates-letter-body ui-rich-content';
        container.append(heading, body);
        mountChatMarkdown(body, markdown);
        stripLetterControls(body);
        const dispose = enhanceChatMarkdown(body, { onDomWrite: (mutate) => { mutate(); stripLetterControls(body); } });
        stripLetterControls(body);
        return () => (typeof dispose === 'function' ? dispose() : destroyChatMarkdown(body));
    }

    function descriptionOperation() {
        return { pending: pendingDescription, taskId: unrefreshedReceipt?.taskId,
            pressRevision: pendingRefreshRevision, replacesRevision: unrefreshedReceipt?.replacesRevision };
    }

    function letterView() {
        return updateLetterView(latestStatus || {}, phase, descriptionOperation());
    }

    function renderLetter() {
        const view = letterView();
        const checking = checkingDescription(pendingDescription);
        const receipt = unrefreshedReceipt;
        if (view.state === 'none') {
            if (letterKey !== null) {
                releaseLetterBody();
                letterBody.innerHTML = '';
                resetLetterFold();
                letterKey = null;
            }
            letterSection.hidden = true;
            return;
        }
        letterSection.hidden = false;
        letterSection.setAttribute('aria-busy', String(Boolean(pendingDescription || view.request?.live)));
        letterLabel.textContent = view.label || 'Update description';
        // When it was written is the heading's one fact; the range it covers is its provenance (Details).
        const written = view.markdown ? attemptTime(view.meta.writtenAt) : '';
        letterMeta.textContent = written ? `Written ${written}` : '';
        letterMeta.dateTime = view.meta.writtenAt;
        letterMeta.hidden = !written;
        // The section's one control; its words say what a press does now (updateLetterView).
        letterAction.hidden = !view.action;
        letterAction.disabled = !view.action || view.action.disabled;
        letterAction.textContent = checking ? 'Checking…'
            : (pendingDescription === 'write' ? 'Requesting…' : (view.action?.label || ''));
        letterRewrite.hidden = !view.rewrite;
        letterRewrite.disabled = !view.rewrite || view.rewrite.disabled;
        letterRewrite.textContent = pendingDescription === 'rewrite' ? 'Requesting…' : 'Rewrite';
        // A failed check is said once, by the headline; the description it left alone needs no second line. A writer
        // the status shows keeps its note while a check runs (the button says Checking…), and a press that got no
        // answer of its own says so beside it: that writer is not the press's answer.
        const cachedTask = latestStatus?.letter_unavailable && view.request?.held && view.request.taskId !== receipt?.taskId
            ? `Last known description task (${view.request.taskId}).` : '';
        const receiptNote = receipt?.text && !pendingDescription
            ? receipt.text + ' Current status could not be refreshed.' : '';
        const note = checking && !view.request?.held
            ? (view.markdown ? 'Checking the official channel; the description stays as it is.' : 'Checking the official channel…')
            : [letterRequestNotice, receiptNote, view.note, cachedTask].filter(Boolean).join(' ');
        letterNote.textContent = note;
        letterNoteLine.hidden = !note;
        // A running request's own note opens its task's card in Main; rewritten only when the task changes,
        // so a passive refresh keeps focus on it.
        const taskId = view.request?.held && !latestStatus?.letter_unavailable ? view.request.taskId
            : receipt?.taskId || (view.request?.held ? view.request.taskId : '');
        const door = taskId ? taskReferenceHtml(taskId) : '';
        if (door !== letterDoor) {
            letterTask.innerHTML = door;
            letterDoor = door;
        }
        const letter = latestStatus?.letter || {};
        const author = letter.author?.task_id ? ` in task ${letter.author.task_id}${letter.author.model
            ? ` (${letter.author.model})` : ''}${letter.author.requested ? ', at your request' : ''}` : '';
        letterProvenance.textContent = view.markdown ? `Written by Ouroboros${view.meta.authorVersion
            ? ` ${view.meta.authorVersion}` : ''}${author}${view.meta.targetVersion
            ? ` about ${view.meta.targetVersion}` : ''}.${view.covers ? ` Changes ${view.covers}.` : ''}`
            : (view.writeKey ? `Changes ${shortRange(view.writeKey)}.` : '');
        letterProvenance.hidden = !letterProvenance.textContent;
        letterOver.textContent = view.over;
        letterOver.hidden = !view.over;
        letterOverNames.textContent = view.overDetail;
        letterOverNames.hidden = !view.overDetail;
        const lastFailure = letterRefreshError?.text || letter.error_text || letter.error_kind || '';
        const failedAt = attemptTime(letterRefreshError?.at || letter.failed_at);
        // Failed-attempt provenance must never borrow the shown
        // body's range, which may describe an earlier, already-applied update.
        const failedKey = letterRefreshError ? null : letter.latest_failed_key;
        const failedRange = failedKey?.base_sha && failedKey?.target_sha ? ` for changes ${shortRange(failedKey)}` : '';
        letterError.textContent = lastFailure
            ? `${letterRefreshError ? 'Last check failed' : 'Last failure'}${failedAt ? ` on ${failedAt}` : ''}${failedRange}: ${lastFailure}` : '';
        letterError.hidden = !lastFailure;
        const nextKey = letterContentKey(view);
        if (nextKey === letterKey) return;
        releaseLetterBody();
        letterKey = nextKey;
        letterBody.hidden = !view.markdown;
        // A new text opens at its first part; "Read all" offers the rest only when there is more than that part.
        resetLetterFold();
        mountChatMarkdown(letterBody, view.markdown || '');
        if (!view.markdown) return;
        observeLetterSize();
        scheduleLetterMeasure();
        // No anchored scroll to protect on this page, so markdown's deferred writes (highlight, latex, mermaid, charts)
        // run directly. The authored body keeps no controls of its own. The shared markdown pipeline adds controls to
        // some blocks (a Copy button on a fenced one, and another when a mermaid block DEGRADES asynchronously), so the
        // scrub runs after every write it makes, not once. The text stays untouched.
        stripLetterControls();
        letterDisposer = enhanceChatMarkdown(letterBody, {
            onDomWrite: (mutate) => {
                mutate();
                stripLetterControls();
                observeLetterSize();
                scheduleLetterMeasure();
            },
        });
        stripLetterControls();
    }

    letterTask.addEventListener('click', openTaskReference);

    letterAction.addEventListener('click', () => {
        const action = letterView().action;
        if (!action || action.disabled) return;
        if (action.id === 'describe') describeUpdate();
        else if (action.id === 'check') checkChannel();
        else requestDescription(action);
    });
    letterRewrite.addEventListener('click', () => {
        const rewrite = letterView().rewrite;
        if (!rewrite || rewrite.disabled) return;
        requestDescription(rewrite);
    });

    // Check and describe is ONE request: the server checks, then asks for the range that check found at most once,
    // in one worker thread, so leaving the page drops neither half. The status read after it shows what happened;
    // an answer that does not establish the outcome is said, never taken for success because some writer exists.
    async function describeUpdate() {
        letterRefreshError = null;
        letterRequestNotice = null;
        const statusAtPress = latestStatus, saves = selectionSaves, ticket = updateReadTicket();
        pendingRefreshRevision = letterView().partialFor && statusAtPress?.letter?.target_in_offer === true ? statusAtPress.letter.revision : undefined;
        pendingDescription = 'latest';
        render();
        const reply = await apiClient.updateDescribeLatest().catch((err) => {
            if (saves !== selectionSaves) return;
            recordDescriptionFailure(err, saves); // with no answer saying what became of it, the press is a failed check
            if (err?.status !== 400 && !err?.body?.reason) letterRefreshError = checkFailure(null, statusAtPress, err);
        });
        pendingRefreshRevision = undefined; // From here only the receipt or writer can replace the partial text.
        try {
            if (saves !== selectionSaves) return; // The server's request stands, but its reply is not this selection's.
            if (reply?.update?.update_channel && channelSaved(reply.update.update_channel)) return; // nor one naming another channel than this page read: only a read says which is held
            if (reply?.update) versions.renderReleases(reply.update.official_tags || []);
            if (reply?.status === 'check_failed') letterRefreshError = checkFailure(reply.update, statusAtPress);
            if (reply?.update?.check_ok === true) tookRead(reply.update, ticket); // the check this press completed is the channel's reading, whatever the read after it does
            // This press's answer may precede a status already read through WS. Only fill an unchanged view;
            // a failed check is an attempt fact, never a replacement for durable text or another window's writer.
            const newerRead = latestStatus !== statusAtPress;
            if (reply?.update && !newerRead && !LETTER_BUSY_PHASES.has(phase)) {
                latestStatus = retainUnreadLetter(reply.update, latestStatus, unrefreshedReceipt); latestTicket = ticket;
            }
            await reconcileDescriptionReply(reply, newerRead ? statusAtPress : latestStatus, saves);
        } finally {
            pendingDescription = '';
            render();
        }
        if (saves !== selectionSaves) return; // The selection may have changed during the refresh.
        if (letterRequestNotice && letterSection.hidden) showToast(letterRequestNotice, 'error');
        if (unrefreshedReceipt?.text) {
            if (letterSection.hidden) showToast(unrefreshedReceipt.text, 'info');
            return;
        }
        if (reply?.status === 'current') showToast('Description is up to date.', 'info');
        else if (reply?.status === 'no_update') showToast('No new update to describe.', 'info');
    }

    // While a requested task can still save, Check is the ordinary fetching check: it records range facts and
    // never writes prose, so an unchanged description stays exactly as it was.
    async function checkChannel() {
        pendingDescription = 'check';
        letterRefreshError = null;
        render();
        try {
            await loadStatus({ fetchRemote: true, preservePhase: true });
        } finally {
            pendingDescription = '';
            render();
        }
    }

    // Write (the update just applied) and Rewrite (the shown text's range) are the owner's explicit requests for one
    // named range: one ordinary Main task reads it and saves a description; nothing repeats on its own.
    async function requestDescription(choice) {
        const shown = latestStatus;
        pendingDescription = choice.mode;
        letterRequestNotice = null;
        render();
        let reply = null;
        try {
            reply = await apiClient.updateDescription(choice.mode, choice.key);
        } catch (err) {
            if (err?.status === 409 && err?.body?.task_id) {
                reply = { status: 'writing', task_id: err.body.task_id };
            } else recordDescriptionFailure(err);
        }
        try {
            await reconcileDescriptionReply(reply, shown);
        } finally {
            pendingDescription = '';
            render();
        }
    }

    function recordDescriptionFailure(err, selection) {
        letterRequestNotice = requestFailureText(err);
        if (err?.status === 503 && err.body?.reason === 'task_status_unknown' && err.body.task_id) {
            unrefreshedReceipt = { taskId: err.body.task_id, selection };
        }
    }

    // Keep a confirmed receipt across unread status, not over a later observation of another live writer
    // or this writer's end. The receipt identifies its task and replacement revision, never its liveness.
    async function reconcileDescriptionReply(reply, shown, selection) {
        const text = { queued: 'Description requested', writing: 'The request found an existing description task',
            current: 'This check found a saved description for its range', no_update: 'This check found no update to describe' }[reply?.status];
        const seen = latestStatus !== shown && !latestStatus?.letter_unavailable && requestView(latestStatus?.letter);
        const sameWriter = seen && [seen.taskId, latestStatus.letter.request.task_id].includes(reply?.task_id);
        if (text && !(reply.task_id && seen && (sameWriter ? !seen.held : seen.held))) unrefreshedReceipt = {
            taskId: ['queued', 'writing'].includes(reply.status) ? reply.task_id : '', replacesRevision: reply.replaces_revision, selection,
            text: `${text}${reply.task_id ? ` (task ${reply.task_id})` : ''}.` };
        await loadStatus({ fetchRemote: false, preservePhase: true });
    }

    // The retained last attempt (#1818), apart from the primary action and kept until the next attempt.
    // While this server's attempt runs or awaits its restart, the headline above already names it.
    function renderAttempt(verdict) {
        const previous = latestStatus?.lastObservedAttempt;
        const view = previous ? previous.view : updateAttemptView(latestStatus?.update_progress, latestStatus?.update_tx,
            { showRecoveryInstruction: !verdict.recoveryInstruction });
        const above = !previous && !view?.terminal && ['updating', 'restarting', 'restart_required'].includes(verdict.state);
        attemptSection.hidden = !view || (above && !view.text);
        if (attemptSection.hidden) return;
        // One quiet line of the record: when, and how it ended with its tone; the rest opens under it.
        attemptHeadline.dataset.tone = view.tone;
        attemptHeadline.textContent = view.headline;
        attemptHeadline.hidden = above || view.headline === verdict.headline;
        const when = attemptTime(view.when);
        attemptWhen.textContent = ['Last attempt', when, previous && 'last known status'].filter(Boolean).join(' · ');
        attemptWhen.dateTime = view.when;
        attemptText.textContent = view.text;
        attemptText.hidden = !view.text;
        // A confirmed success's words are the record's (in its Details); any other outcome's stay in view under the line.
        if (view.tone === 'ok') attemptFacts.before(attemptText); else if (attemptText.parentElement !== attemptSection) attemptSection.append(attemptText);
        // The retained samples (after_update) join the rows only of the attempt they name, so they appear with this
        // section, which stays hidden while an update runs (owner 25.10: A). A record of another operation is never
        // read as this attempt's: it keeps only its exact text below, labelled so.
        const observed = previous ? previous.afterUpdate : latestStatus?.after_update;
        const own = Boolean(observed) && String(observed.operation_id || '') === view.id;
        attemptFacts.innerHTML = [...view.details, ...(own ? afterUpdateRows(observed) : [])].map(factRowHtml).join('');
        attemptRaw.hidden = !observed;
        attemptRawLabel.textContent = own ? 'Raw record' : 'Raw record (not matched to this attempt)';
        // Rewritten only when the record changes, so a refresh keeps the owner's selection in it.
        const raw = observed ? JSON.stringify(observed, null, 2) : '';
        if (attemptRawText.textContent !== raw) attemptRawText.textContent = raw;
        attemptRestore.hidden = !view.restoreTarget || Boolean(latestStatus?.managed_by_deployment) || statusReadFailed(latestStatus); // unread, the attempt offers no Restore
        attemptRestore.dataset.target = view.restoreTarget || '';
        attemptRestore.disabled = replaceInFlight || Boolean(latestStatus?.update_tx?.active)
            || ['preflighting', 'updating', 'restarting'].includes(phase);
    }

    const paintSummary = (verdict) => setDashboardAnswerText(summary, sayUpdate(verdict, false, summary));
    function render() {
        if (letterRefreshError && checkedSince(latestStatus?.checked_at, letterRefreshError.checkedAt)) letterRefreshError = null; // a check recorded since ends it for every later read (checkFailure)
        const verdict = updateVerdict(latestStatus || {}, phase, lastAppVersion(), Boolean(letterRefreshError));
        // Its replace, restore and recovery point leave with the update a managed deployment does not offer.
        const managed = Boolean(verdict.managed);
        page.querySelector('.updates-recovery').hidden = managed;
        paintStatusMark(dot, { shape: TONE_MARKS[verdict.tone] ? 'dot' : 'none', hue: TONE_MARKS[verdict.tone] || 'ink' });
        // Before the first read the ordinary overlay still owns the loading words.
        if (latestStatus && onTabAnswer) { summary.setAttribute('data-i18n-skip', ''); paintSummary(verdict); }
        else setDashboardAnswerText(summary, verdict.headline);
        if (latestStatus) onTabAnswer?.({ ...updateReadingForDashboard(latestStatus, verdict, phase, latestTicket, verdict.state === 'check_failed' ? readChannel : ''), repaint: () => paintSummary(verdict) });
        shareLocalRestart(verdict, phase); // the version row's capsule says this page's own restart too, with no read of its own
        const lastGuidance = !managed && latestStatus?.lastObservedAttempt?.guidance;
        const hintText = [verdict.hint, lastGuidance && `Last reported · ${lastGuidance}`, letterRefreshError && verdict.state !== 'check_failed' && `The last check failed: ${letterRefreshError.text}`,
            ...(verdict.warnings || []).map((w) => `Warning: ${w}`)].filter(Boolean).join(' · ');
        hint.textContent = hintText;
        hint.hidden = !hintText;
        const chips = verdict.chips || [];
        meta.innerHTML = chips.filter((chip) => HEADLINE_FACTS.has(chip.label)).map(factLine).join(' · ');
        const rows = [...chips.filter((chip) => !HEADLINE_FACTS.has(chip.label)),
            ...(verdict.codes || []).map((code) => ({ label: 'Reported', value: code }))];
        facts.innerHTML = rows.map(factRowHtml).join('');
        factsMore.hidden = !rows.length;
        actionNote.textContent = verdict.checkedAgo || '';
        actionNote.hidden = !verdict.checkedAgo;
        const action = headlineAction(verdict, latestStatus?.letter, descriptionOperation());
        primaryBtn.hidden = !action;
        primaryBtn.dataset.action = action?.id || '';
        if (action) {
            // The crimson is this place's own action, an update; a check or a restart is a neutral capsule.
            primaryBtn.className = `btn ${action.id === 'update' ? 'btn-primary' : 'btn-default'}`;
            primaryBtn.disabled = Boolean(action.disabled);
            primaryBtn.textContent = action.label;
        }
        // Replace gating fails CLOSED: a status read that failed (synthesized
        // status_error) proves nothing about the durable transaction, so the
        // recovery action stays disabled until a successful re-read.
        replaceBtn.disabled = replaceInFlight || statusReadFailed(latestStatus) || [
            'loading', 'checking', 'updating', 'preflighting', 'restarting',
            'restart_required', 'restart_needed', 'resolving', 'unmanaged',
        ].includes(verdict.state);
        renderAttempt(verdict);
        renderLetter();
    }

    function setPhase(next) {
        phase = next;
        render();
    }

    function enterRestarting() {
        restartRefresh.beginRestarting();
        setPhase('restarting');
    }

    async function reconcileRestartStatus({ afterBootNotice = false } = {}) {
        if (phase !== 'restarting') return;
        if (restartReconcileInFlight) {
            restartReconcileQueued = true;
            restartReconcileAfterBootNotice = afterBootNotice; // the latest call's: after a reopen, never the last socket's
            return;
        }
        restartReconcileInFlight = true;
        restartReconcileAfterBootNotice = afterBootNotice;
        let unread = false;
        try {
            do {
                const noticed = restartReconcileAfterBootNotice;
                restartReconcileQueued = false;
                let data, ticket = updateReadTicket();
                try {
                    data = await apiClient.updateStatus();
                } catch {
                    unread = true;
                    continue;
                }
                if (phase !== 'restarting') return;
                if (restartReconcileQueued) continue; // A newer call owns the next read: this answer may predate its socket.
                unread = statusReadFailed(data);
                latestStatus = retainUnreadLetter(data, latestStatus, unrefreshedReceipt); latestTicket = ticket;
                tookRead(data, ticket); // the restarted install's read, the page's last confirmed and the other surfaces' news like any other
                if (!data.letter_unavailable) unrefreshedReceipt = null;
                if (restartStatusCanSettle(data, { afterBootNotice: noticed && ws?.isConnected?.() !== false })) { // now, as it applies
                    restartNeeded = false;
                    setPhase('');
                    return;
                }
                render();
            } while (restartReconcileQueued && phase === 'restarting');
        } finally {
            restartReconcileInFlight = false;
        }
        return unread && phase === 'restarting'; // A read that failed proves nothing: the binding reads again.
    }

    let statusRefreshPromise = null;
    let statusRefreshNext = null;
    // An accepted save of the channel (this tab's one row) leaves the selection this page read: a read or check begun
    // before it answers for that selection, so neither its facts, its failure nor its words are this page's (its request
    // runs on). The save queues the new selection's first read without clearing the install's current local phase.
    // Another window's save shows as another channel named by a read, the header's and the settings' too, or a describe reply: the same leave.
    let selectionSaves = 0, readChannel = '', confirmed = null;
    function channelSaved(readNew = '') {
        if (readNew && (!readChannel || readNew === readChannel)) return void (readChannel = readNew); // the first naming, or the same again, leaves nothing
        selectionSaves += 1;
        readChannel = readNew;
        letterRefreshError = letterRequestNotice = confirmed = null;
        if (unrefreshedReceipt?.selection !== undefined) unrefreshedReceipt = null;
        if (pendingDescription === 'latest') { pendingDescription = 'previous-selection'; pendingRefreshRevision = undefined; }
        latestStatus &&= afterChannelSave(latestStatus);
        (readNew ? readInView : loadStatus)({ preservePhase: ['preflighting', 'updating', 'restarting', 'restart_required', 'restart_needed'].includes(phase) });
        if (readNew) return true; // named: only the page in view reads, where no read of its own is out, and its caller repaints
        if (phase === '' || phase === 'checking') setPhase('loading'); else render();
    }
    function loadStatus({ fetchRemote = false, preservePhase = !fetchRemote && ['preflighting', 'updating', 'restarting', 'restart_required', 'restart_needed'].includes(phase) } = {}) {
        statusRefreshNext = {
            fetchRemote: fetchRemote || Boolean(statusRefreshNext?.fetchRemote),
            preservePhase: preservePhase && (statusRefreshNext?.preservePhase ?? true),
        };
        if (statusRefreshPromise) return statusRefreshPromise;
        statusRefreshPromise = (async () => {
            while (statusRefreshNext) {
                const options = statusRefreshNext;
                statusRefreshNext = null;
                // A read queued before a restart was answered starts under it, as one asked since does (preservePhase's default).
                if (!options.preservePhase && !['restarting', 'restart_required', 'restart_needed'].includes(phase)) setPhase(options.fetchRemote ? 'checking' : 'loading');
                const saves = selectionSaves, ticket = updateReadTicket(), asked = phase;
                try {
                    const status = await (options.fetchRemote
                        ? apiClient.updateCheck(latestStatus?.update_channel) : apiClient.updateStatus());
                    if (saves !== selectionSaves && status?.update_channel !== readChannel) { // it read a selection left meanwhile (channelSaved): one more read says the one held
                        statusRefreshNext ||= { fetchRemote: false, preservePhase: options.preservePhase };
                        continue;
                    }
                    if (status?.update_channel) channelSaved(status.update_channel);
                    // A check that fetched nothing records no facts: the description keeps what it last showed.
                    const read = retainUnreadLetter(status, latestStatus, unrefreshedReceipt);
                    // A passive 200 whose server could not read its checkout (`status_error`) read the attempt, the version and the
                    // letter, and of the channel's check nothing: it says so beside what was last confirmed there (channelVerdict),
                    // unless what it did read stands for the install itself (a live attempt, a checkout that is not managed).
                    const data = !options.fetchRemote && statusReadFailed(status) && !status.update_tx?.active && status.managed !== false
                        ? { ...read, lastConfirmed: confirmed?.words && sameHead(confirmed, status) ? confirmed : null } : read;
                    // The explicit check's own outcome: its failure outlives a newer read queued meanwhile (render).
                    if (options.fetchRemote) letterRefreshError = data?.check_ok === false ? checkFailure(data, latestStatus) : null;
                    // The explicit check owns release discovery: a queued progress refresh has no tags and must not erase it.
                    if (options.fetchRemote || officialTagsDiv.childElementCount === 0) {
                        versions.renderReleases(data.official_tags || []);
                    }
                    // A newer notice owns the next read; an explicit check's own answer is shown before it.
                    if (statusRefreshNext && !options.fetchRemote) continue;
                    if (!statusRefreshNext && !data.letter_unavailable) unrefreshedReceipt = null;
                    // A passive answer is ordered like another surface's (the ouro:update-status-read listener): the reading held keeps the page where it outranks it.
                    if (options.fetchRemote || !heldStatusOutranks(latestStatus, latestTicket, data, ticket)) { latestStatus = data; latestTicket = ticket; tookRead(status, ticket); }
                    // Keep an outstanding apply/restart await (server progress refines its label), and a restart answered while
                    // this read was out: asked in another phase, it cannot say what became of that answer. A fresh page has no old phase.
                    // Restarting is left only by its own reconciliation (reconcileRestartStatus), whatever a late read says.
                    const kept = ['restart_required', 'restart_needed'].includes(phase) ? asked !== phase : phase === 'restarting' || (options.preservePhase && ['updating', 'preflighting'].includes(phase));
                    if (kept) render(); else setPhase(restartNeeded && !data?.update_tx?.active ? 'restart_needed' : '');
                } catch (err) {
                    const failedCheck = options.fetchRemote && saves === selectionSaves; // a check of the selection still held
                    if (failedCheck) letterRefreshError = checkFailure(null, latestStatus, err);
                    if (statusRefreshNext) continue;
                    latestStatus = retainUnreadLetter({
                        managed: latestStatus?.managed, managed_by_deployment: latestStatus?.managed_by_deployment, lastObservedAttempt: lastObservedAttempt(latestStatus),
                        warnings: [`status_error:${err.message || err}`], letter_unavailable: true, lastConfirmed: failedCheck || !confirmed?.words ? null : confirmed,
                        check_ok: failedCheck ? false : null, checked_at: failedCheck ? latestStatus?.checked_at : null,
                    }, latestStatus, unrefreshedReceipt);
                    latestTicket = Math.max(latestTicket, ticket);  // a reading asked after this failure replaces it
                    // A queued notice may preserve an installation phase, but never a read that has now finished; restarting is reconciled,
                    // and a restart answered while this read was out stands over its failure as over its answer (above).
                    if (!['restarting', 'restart_required', 'restart_needed'].includes(phase) && (!options.preservePhase || phase === 'loading' || phase === 'checking')) setPhase(restartNeeded ? 'restart_needed' : '');
                    else render();
                }
            }
        })().finally(() => { statusRefreshPromise = null; });
        return statusRefreshPromise;
    }

    // The Recovery list of earlier versions and official releases (update_versions.js); a Restore press confirms here.
    const versions = mountVersionList({ commits: commitsDiv, more: commitsMore, releases: officialTagsDiv,
        branch: current, onRestore: rollback });

    // The owner decides by a version's name and date; the exact commit is the confirmation's Details.
    async function rollback({ target, label = target, when = '' }) {
        const remote = await remoteImpactText(apiClient, target);  // sessions on connected computers, said before the press
        const confirmed = await openConfirmDialog({
            title: 'Restore an earlier version',
            body: `Go back to ${label}${when ? ` from ${when}` : ''}?\n\nRunning work will be interrupted, a rescue snapshot will be saved, and the server will restart. Nothing will be pushed. Engine data cannot be downgraded.${remote}`,
            details: { summary: 'Details', rows: [{ label: 'Exact target', value: target }] },
            confirmLabel: 'Restore',
            danger: true,
        });
        if (!confirmed) return;
        try {
            const resp = await apiFetch('/api/git/rollback', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ target }),
            });
            const data = await resp.json();
            if (data.status === 'ok') {
                showToast(`Rollback ${data.switch_deferred ? 'requested' : 'successful'}: ${data.message}. Server is restarting...`, 'success');
                enterRestarting();
            } else if (data.status === 'restart_required') {
                // A ROLLBACK, not an update: the update-specific restart_required headline
                // would lie here. A store-less target moves only at the restart exit.
                showToast(`Rollback ${data.switch_deferred ? 'recorded' : 'completed'}: ${data.message}. Restart Ouroboros to finish.`, 'error');
                restartNeeded = true;
                setPhase('restart_needed');
            } else {
                const suffix = data.restart_required
                    ? ' Runtime shutdown was incomplete; restart Ouroboros before retrying.'
                    : '';
                showToast(`Rollback failed: ${data.error || 'unknown error'}${suffix}`, 'error');
                if (data.restart_required) { restartNeeded = true; setPhase('restart_needed'); }
            }
        } catch (err) {
            showToast(`Rollback failed: ${failureWords(err)}`, 'error');
        }
    }

    async function applyUpdate() {
        if (!latestStatus?.available) return;
        setPhase('preflighting');
        try {
            const preflight = await apiClient.updatePreflight();
            const verified = verifiedUpdatePlan(preflight);
            if (!verified) {
                throw new Error(preflight?.merge_plan?.error || 'The update plan could not be verified. No files were changed.');
            }
            const { plan, strategy } = verified;
            const conflictCount = (plan.code_conflict_paths || []).length + (plan.doc_conflict_paths || []).length;
            const assisted = strategy === 'assisted';
            const description = preflightDescription(preflight);
            // The host's line reads first, whether or not a description exists, from the facts of exactly these pins.
            const facts = preflight.qualification;
            const over = sameRange(facts, plan) ? updateOverReview(facts).line : '';
            const remote = await remoteImpactText(apiClient, plan.target_sha || latestStatus?.checked_target_sha || '');
            // The description reads as rendered prose in its own region; the consequences of
            // applying stay plain text below it, and the per-commit evidence sits in Details.
            const proceed = await openConfirmDialog({
                title: applyTitle(latestStatus || {}, plan),  // the pinned range's versions, else neutral; commits lead Details
                content: description || over ? { label: "What's new", mount: (el) => mountDescription(el, description, over) } : null,
                body: (description ? '' : 'No description is available for this exact preflight range.\n\n') + (assisted
                    ? `${conflictCount} conflict(s) need resolution. Ouroboros will resolve the merge as a reviewed task (model spend applies); progress lands in chat, and the server restarts after the reviewed commit.`
                    : `Git applies this update directly (${plan.local_dirty_count || 0} uncommitted file(s) are stashed and restored). The server restarts when it lands.`)
                    + '\n\n' + updateEffectsText(preflight) + remote,
                details: { summary: 'Checks for this range', rows: preflightEvidenceRows(preflight) },
                confirmLabel: assisted ? 'Start reviewed resolution' : 'Update now',
            });
            if (!proceed) {
                setPhase('');
                // The pin served the confirmation only: the panel reads the record as it is now,
                // a description saved while the dialog was open included.
                await loadStatus({ fetchRemote: false, preservePhase: true });
                return;
            }
            setPhase('updating');
            const data = await apiClient.updateApply(strategy, plan);
            if (data.status === 'assisted_started') {
                // Said of the admission, which a later status read may already have outlived.
                showToast('Ouroboros started a reviewed resolution of the update merge. Watch progress in chat.', 'success');
                await loadStatus({ fetchRemote: false, preservePhase: true });
                setPhase('');
            } else if (data.status === 'restart_required') {
                showToast('Update landed, but automatic restart failed. Restart Ouroboros to finish.', 'error');
                setPhase('restart_required');
            } else {
                showToast('Restart requested to finish the update.', 'success');
                enterRestarting();
            }
        } catch (err) {
            showToast('Update request did not complete: ' + applyFailureText(err), 'error');
            // An error carrying restart_required does NOT mean the update landed (a failed writer fence or a failed
            // rollback also sets it): re-read the durable transaction state, and when no marker survived (writer-fence
            // refusals leave none) keep an honest restart continuation instead of restoring the ordinary action.
            if (err?.body?.restart_required) restartNeeded = true;
            await loadStatus({ preservePhase: false });
        }
    }

    async function replaceWithOfficial() {
        if (replaceBtn.disabled) return;
        // In-flight latch, not a bare .disabled: a tab reopen re-renders the panel mid-request, and render() would
        // otherwise re-enable Replace while this destructive recovery is still pending (final-review finding, round 3).
        replaceInFlight = true;
        render();
        try {
            const preflight = await apiClient.updatePreflight();
            const plan = preflight?.merge_plan || {};
            if (!plan.base_sha || !plan.target_sha) {
                throw new Error(plan.error || 'Could not resolve an exact recovery target.');
            }
            const remote = await remoteImpactText(apiClient, plan.target_sha);
            const proceed = await openConfirmDialog({
                title: 'Replace with official version',
                body: 'Recovery will reset the active checkout to the exact official version. A rescue snapshot and local keep branch preserve your work.\n\n'
                    + updateEffectsText(preflight, { replace: true }) + remote,
                confirmLabel: 'Replace checkout', danger: true,
            });
            if (!proceed) return;
            const data = await apiClient.updateApply('replace', plan, { confirmRecovery: true });
            if (data.status === 'restart_required') {
                showToast('Recovery needs a restart that could not be requested. Restart Ouroboros to finish.', 'error');
                setPhase('restart_required');
            } else {
                // Neither outcome claims the version landed: a store-less target is checked out only
                // at the restart exit, and boot smoke may still roll it back.
                showToast('Restart requested to finish recovery with the official version.', 'success');
                enterRestarting();
            }
        } catch (err) {
            const restartRequired = Boolean(err?.body?.restart_required);
            const suffix = restartRequired ? ' Runtime shutdown was incomplete; restart Ouroboros before retrying.' : '';
            showToast(`Recovery failed: ${failureWords(err)}${suffix}`, 'error');
            if (restartRequired) restartNeeded = true;
            // Fail-closed: ANY replace failure (the tx-active 409 included)
            // re-reads durable state, and render() alone owns the Replace
            // gate — the catch never re-enables it over stale/unknown state.
            await loadStatus({ preservePhase: false });
        } finally {
            replaceInFlight = false;
            render();
        }
    }

    async function restartNow() {
        primaryBtn.disabled = true;
        try {
            const resp = await apiFetch('/api/command', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ cmd: '/restart', ui_control: { name: 'restart' } }),
            });
            if (!resp.ok) throw new Error(`restart command refused (HTTP ${resp.status})`);
            showToast('Restart requested.', 'success');
            enterRestarting();
        } catch (err) {
            showToast(`Restart failed: ${failureWords(err)}`, 'error');
            primaryBtn.disabled = false;
        }
    }

    primaryBtn.addEventListener('click', () => {
        if (primaryBtn.disabled || primaryBtn.hidden) return;
        const action = primaryBtn.dataset.action;
        if (action === 'describe') {
            describeUpdate();
            versions.load();
        } else if (action === 'check') {
            loadStatus({ fetchRemote: true });
            versions.load();
        } else if (action === 'update') {
            applyUpdate();
        } else if (action === 'restart') {
            restartNow();
        }
    });
    replaceBtn.addEventListener('click', replaceWithOfficial);
    attemptRestore.addEventListener('click', () => {
        if (attemptSection.hidden || attemptRestore.hidden || attemptRestore.disabled) return;
        rollback({ target: attemptRestore.dataset.target, label: 'the version before this update' });
    });
    letterMore.addEventListener('click', () => {
        const open = letterBody.classList.toggle('is-open');
        letterMore.textContent = open ? 'Show less' : 'Read all';
        letterMore.setAttribute('aria-expanded', String(open));
        if (open) {
            letterBody.removeAttribute('data-fold-clipped');
            syncLetterStops(false);
        } else {
            measureLetter();
        }
    });
    page.querySelector('#updates-promote').addEventListener('click', async () => {
        const confirmedPromote = await openConfirmDialog({
            title: 'Save recovery point',
            body: 'Move this installation\'s local recovery branch (ouroboros-stable) to the current checkout now?\n\nThis is the fallback the runtime boots when the working branch breaks. Each successful start of a clean, launcher-managed working branch moves it, so a point saved here lasts until then (earlier versions stay under Restore). It does not publish anything and does not change the official QA feed of any install.',
            confirmLabel: 'Save recovery point',
        });
        if (!confirmedPromote) return;
        try {
            const resp = await apiFetch('/api/git/promote', { method: 'POST' });
            const data = await resp.json();
            if (data.status === 'ok') {
                showToast(data.message, 'success');
            } else {
                showToast(`Could not save the recovery point${data.error ? `: ${data.error}` : '.'}`, 'error');
            }
        } catch (err) {
            showToast(`Could not save the recovery point: ${failureWords(err)}`, 'error');
        }
    });

    // The panel is mounted once for the whole app lifetime (app.js), so this
    // binding deliberately lives for that same installation lifetime.
    const restartRefresh = bindUpdateRefreshEvents({
        ws,
        getPhase: () => phase,
        reconcileRestart: reconcileRestartStatus,
        loadStatus,
        // The original request can own a Pause while a retry owns execution; a late receipt also names its own task.
        getRequestTaskIds: () => [latestStatus?.letter?.request?.task_id, latestStatus?.letter?.request?.current_task_id,
            unrefreshedReceipt?.taskId].filter(Boolean),
    });
    bindAppVersionRender({ getStatus: () => latestStatus, render });  // same lifetime as the panel
    // A whole read taken here: the held channel's last confirmed reading if it is one, which a read that fails afterwards
    // shows as seen then (channelVerdict); this page's own (`ticket`) is the other surfaces' news too (`own`). `confirmed`
    // keeps the installed revision of the latest read asked, confirming or not (`words` only where a check confirmed it):
    // the stamp orders the checks of that revision (sameHead), a read of another revision speaks only if asked later, and
    // one that confirms nothing leaves no words: the earlier revision's words are not this one's, however late they come.
    function tookRead(status, ticket = 0, own = true) {
        const v = channelVerdict(status);
        const head = sameHead(confirmed, status), asked = !(confirmed?.ticket > ticket);
        const read = { ticket: asked ? ticket : confirmed.ticket, current_sha: status.current_sha, current_version: status.current_version, update_progress: status.update_progress };
        if (['available', 'available_unsafe', 'current'].includes(v.state) && (head ? !newerStamp(confirmed?.checkedAt, status.checked_at) : asked)) {
            confirmed = { ...read, words: shortUpdate(v), checkedAt: String(status.checked_at || '') };
        } else if (asked) confirmed = head && confirmed?.words ? { ...confirmed, ticket } : read;
        if (own && ticket) shareStatusRead(status, ticket, 'page');
    }
    // Another surface's whole read (update_status.js shareStatusRead). A channel it names first is a save this page leaves
    // (channelSaved), unless it was asked before the reading held. Of the channel held it is the last confirmed reading (a
    // channel's first one too), ends a failed check recorded before it, and replaces what an idle or loading page shows
    // unless that outranks it, an own read out or not: its answer is ordered against this one, and its failure says itself.
    window.addEventListener('ouro:update-status-read', ({ detail: { status, ticket, source } }) => {
        if (source === 'page' || !status.update_channel) return;
        const left = ticket > latestTicket && channelSaved(status.update_channel);
        if (status.update_channel !== readChannel) return;
        tookRead(status, ticket, false);
        if (left) return void render();
        if (['', 'loading'].includes(phase) && !heldStatusOutranks(latestStatus, latestTicket, status, ticket)) {
            latestStatus = retainUnreadLetter(status, latestStatus, unrefreshedReceipt); latestTicket = ticket;
            if (!statusRefreshPromise && !status.letter_unavailable) unrefreshedReceipt = null;
        }
        if (letterRefreshError && checkedSince(status.checked_at, letterRefreshError.checkedAt)) letterRefreshError = null;
        render();
    });
    const readInView = (options = { preservePhase: true }) => { if (livePageShown('updates') && page.parentElement.getClientRects().length && !statusRefreshPromise) loadStatus(options); };
    // The page on screen under either list is this one reader (live_pages.js). Opened (its tab, its Settings row, a door) it
    // reads; returned to beside its list, a visit no tab event announces, it reads under what is shown, a door's own
    // opening first. A restart asked for or owed is the reconnect's and the boot's to end: a showing reads nothing over it.
    watchLivePage('updates', state, { shown(how) {
        if (['restarting', 'restart_required'].includes(phase)) return;
        if (how === 'returned') return void queueMicrotask(readInView);
        loadStatus({ fetchRemote: false });
        versions.load();
    } });
}
