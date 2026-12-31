import { escapeHtmlAttr as escapeHtml, lastAppVersion, watchAppVersion } from './utils.js';
import { paintStatusMark, statusMarkHtml } from './status_mark.js';
import { mountVersionList } from './update_versions.js';
import { captureQuestionTurn, openConfirmDialog } from './confirm_dialog.js';
import { showToast } from './toast.js';
import { apiClient, apiFetch } from './api_client.js';
import { fmt, isEnglish, lookupString, tx, withPassiveLookups } from './i18n.js';
import {
    ASSISTED_RECOVERY_TITLE, RECOVERY_RETRY, UPDATE_QUEUE_WAIT, UPDATE_STAGE_LABELS, afterChannelSave, afterUpdateRows, announceableTarget,
    assistedBootWait, assistedUpdatePhase, attemptOutcome, attemptTime, bodyOwner, dashboardInstallFacts, checkedSince, failureWords,
    unfinishedRecovery, updateAttemptView, updateReadTicket, awaitsStart, mountRestoreRefusal, writerRefusal,
    updateRestartReadiness, updateTarget, applyTitle, verifiedUpdatePlan, relativeAge, progressVerdict,
    bindUpdateRefreshEvents, heldStatusOutranks, newerStamp, sameHead, shareLocalRestart, shareStatusRead, statusReadFailed,
    staleRestartCheckoutRefusal, updateCheckoutUnverified,
} from './update_status.js';
import {
    checkFailure, checkFailureCause, checkingDescription, conflictHistoryHtml, headlineAction, letterContentKey, requestFailureText,
    provenanceWords, requestView, retainUnreadLetter, shortRange, preflightDescription, preflightDescriptionNote, preflightEvidenceRows,
    unsavedRequestWords, updateLetterView,
} from './update_letter_view.js';
import { sayUnsavedCheck, updatesPageShows } from './update_announcement.js';
import { destroyChatMarkdown, enhanceChatMarkdown, mountChatMarkdown } from './chat_markdown.js';
import { remoteImpactText, updateEffectsText } from './update_effects.js';
import { openTaskReference, taskReferenceHtml } from './task_reference.js';
import { mountTabSettings, setDashboardAnswerText } from './dashboard.js';
import { livePageShown, mountLivePage, watchLivePage } from './live_pages.js';
import { isTelegramHost } from './host_telegram.js';
import { REOPEN_AFTER_RESTART } from './telegram_reopen.js';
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
// unknown comparison, or uncommitted work that may conflict on restore.
function unsafeUpdateHint(data) {
    const parts = [];
    if (data.local_changes === 'present') {
        parts.push('This checkout changed since its last shared commit with the official line; applying merges those changes.');
    } else if (data.local_changes !== 'absent') {
        parts.push('Could not compare this checkout with the official line; applying merges any local changes.');
    }
    if (data.dirty) parts.push('Git stashes uncommitted changes. Restoring them after the update may cause conflicts.');
    return parts.join(' ');
}

export { statusReadFailed };
// Only a sent Apply can have taken effect. A gateway's error alone gives no outcome,
// but even a 500 can carry the host's rollback or local recovery instructions.
function unconfirmedApply(sent, err) {
    const { status, body } = err || {};
    return sent && (!status || status === 408 || (status >= 500
        && !(body?.reason || body?.outcome || body?.restart_required || body?.rollback || body?.stash_note)));
}

/** Last attempt keeps a writer refusal's source rooms and ids, so its notice stays short. */
export function applyFailureText(err) {
    const body = err?.body || {};
    const busy = writerRefusal(body, { brief: true }) || (awaitsStart(body) && failureWords(err));
    if (busy) return [busy, body.stash_note].filter(Boolean).join(' ');
    const parts = [failureWords(err)];
    if (body.reason) parts.push(fmt('reason: {code}', { code: body.reason }));
    if (Array.isArray(body.blockers) && body.blockers.length) {
        const n = body.blockers.length - 5;
        parts.push(fmt(n > 0 ? 'blocked by: {blockers} and {n} more' : 'blocked by: {blockers}', { blockers: body.blockers.slice(0, 5).join(', '), n }));
    }
    if (body.rolled_back) parts.push(tx('the update was rolled back'));
    if (body.smoke) parts.push(tx('the post-update smoke check failed'));
    if (typeof body.estimated_wave_usd === 'number') {
        parts.push(tx(`assisted review needs ~$${body.estimated_wave_usd}` + (
            typeof body.remaining_usd === 'number' ? ` of $${body.remaining_usd} remaining` : ''
        )));
    }
    if (body.stash_note) parts.push(body.stash_note);
    return parts.join(' · ');
}

// The restart a failed Restore or Replace asks for, unless the server's sentence shown before it already does.
export const restartSuffix = (data) => (data?.restart_required && data.reason !== 'update_writer_fence_blocked'
    ? ` ${tx('Runtime shutdown was incomplete; restart Ouroboros before retrying.')}` : '');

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
    channel: String(status.update_channel || channel), checkoutUnverified: updateCheckoutUnverified(status),
    ...dashboardInstallFacts(status, v, phase, ticket),
});

// Durable status × local phase × clock → headline, facts and a real next action (ARCHITECTURE §3).
// The App chip stamps the launching app, while the headline names the running code. A chip that is an id or
// someone's own words (`authored`) is shown as written; a `reported` hint is the server's sentence, the rest the page's.
export function channelVerdict(data = {}, phase = '', appVersion = '', checkFailed = false) {
    const checkedAge = relativeAge(data.checked_at);
    const checkedAgo = checkedAge ? `checked ${checkedAge}` : '';
    const chips = appVersion ? [{ label: 'App', value: appVersion }] : [];
    if (data.official_repo_url) chips.push({ label: 'Official repo', value: repoSlug(data.official_repo_url) });
    if (data.target_ref) chips.push({ label: 'Target', value: data.target_ref, authored: true });
    if (data.update_channel) chips.push({ label: 'Channel', value: data.update_channel });
    // Commit counts are history (the updater's own merges count too); whether the
    // checkout holds content of its own is the server's `local_changes` fact.
    const commits = [];
    if (data.behind) commits.push(`${data.behind} incoming`);
    if (data.ahead) commits.push(`${data.ahead} local`);
    if (commits.length) chips.push({ label: 'Commits', value: commits.join(' / ') });
    if (LOCAL_CHANGES[data.local_changes]) {
        chips.push({ label: 'Local changes', value: data.local_changes === 'present'
            ? fmt('present since {commit}', { commit: String(data.local_changes_base || '').slice(0, 8) }) : LOCAL_CHANGES[data.local_changes] });
    }
    if (data.dirty_count) chips.push({ label: 'Uncommitted', value: `${data.dirty_count} file(s)` });

    const warnings = extraWarnings(data);
    const base = { chips, warnings, checkedAgo };
    // A check this page asked for is out: a verdict that keeps its own words still says so, and takes no second press.
    const check = phase === 'checking' ? { id: 'check', label: 'Checking…', disabled: true } : { id: 'check', label: 'Check again' };
    // `recoveryInstruction`: this verdict gives the current instruction; Last attempt does not repeat it.
    if (data.update_tx?.active && data.update_tx.local_work_recovery) {
        return { ...base, state: 'resolving', tone: 'warn', recoveryInstruction: true,
            headline: 'Local changes still need recovery confirmation.',
            hint: 'Quit and reopen the desktop app, or restart the server process for a web deployment. '
                + 'In-app Restart is deferred to preserve the current files. The saved update stash is retained.',
            action: check };
    }
    if (updateCheckoutUnverified(data)) {
        return { ...base, state: 'resolving', tone: 'warn', recoveryInstruction: true, codes: warnings, warnings: [],
            headline: 'Updates are waiting for Git.',
            hint: data.update_tx?.active ? RECOVERY_RETRY : 'Check that the installation opens its own Git checkout, then try again.',
            action: check };
    }
    // A prior hold survives until boot can dispatch the resolver. Its live wait says what is needed now.
    const bootWait = assistedBootWait(data.update_tx, data.boot_waiting);
    if (data.update_tx?.active && data.update_tx.assisted_recovery_held === true) {
        return { ...base, state: 'resolving', tone: 'warn', recoveryInstruction: true, codes: warnings, warnings: [],
            headline: ASSISTED_RECOVERY_TITLE, hint: bootWait?.hint ?? RECOVERY_RETRY, action: check };
    }
    const attempt = data.update_progress;
    const recovery = data.update_tx?.active && (
        ['corrupt', 'gate_blocked', 'marker_cleanup_retry'].includes(data.update_tx.phase)
        || attemptOutcome(attempt) === 'failed' || (!attempt?.active && attempt?.result === 'failed')
    );
    if (!recovery && updateRestartReadiness(data.update_tx, data.boot_waiting) === 'waiting') {
        return { ...base, state: 'resolving', tone: 'neutral', headline: UPDATE_QUEUE_WAIT,
            hint: 'If you need to do anything, Main says what.', action: check };
    }
    if (bootWait) return { ...base, ...bootWait, state: 'resolving', tone: 'neutral', recoveryInstruction: true, action: null };
    if (recovery) phase = ''; // Durable recovery always outranks an older progress observation.
    if (!recovery && !['restarting', 'restart_needed', 'restart_required'].includes(phase)) {
        const pendingRequest = ['checking', 'preflighting', 'updating'].includes(phase);
        const currentExecution = data.update_progress?.active || data.update_progress?.result === 'restart_requested';
        const progress = !pendingRequest || currentExecution ? progressVerdict(data, base) : null;
        if (progress) return progress;
    }

    if (phase === 'loading') return { ...base, state: 'loading', tone: 'neutral', headline: 'Loading update status…', hint: '', action: null };
    if (phase === 'checking') return { ...base, state: 'checking', tone: 'neutral', headline: 'Checking the official channel…', hint: '', action: check };
    if (phase === 'preflighting') return { ...base, state: 'preflighting', tone: 'neutral', headline: 'Preparing the update…', hint: '', action: { id: 'update', label: 'Preparing…', disabled: true } };
    if (phase === 'updating') return { ...base, state: 'updating', tone: 'neutral', headline: 'Applying the update…', hint: '', action: { id: 'update', label: 'Updating…', disabled: true } };
    if (phase === 'restarting') return { ...base, state: 'restarting', tone: 'ok', headline: 'Restarting the server…',
        hint: isTelegramHost() ? REOPEN_AFTER_RESTART : 'This page updates itself when the server is back.', action: { id: 'restart', label: 'Restarting…', disabled: true } };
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
        const task = data.update_tx.task_id;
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
                hint: task ? fmt('Watch progress in chat (task {task}). Applying another update waits for this resolution.', { task })
                    : 'Watch progress in chat. Applying another update waits for this resolution.',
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
    if (data.current_short_sha) chips.push({ label: 'Running commit', value: data.current_short_sha, authored: true });
    if (data.available) {
        const latestVersion = data.latest_version || 'unknown';
        const unsafe = !data.safe_to_apply;
        const target = updateTarget(data);
        if (data.latest_short_sha) chips.push({ label: 'Update commit', value: data.latest_short_sha, authored: true });
        if (data.latest_message) chips.push({ label: 'Latest', value: data.latest_message, authored: true });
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

/** The verdict every Updates surface paints (its page, the Dashboard's row, Settings): the channel's own, except where
 *  another owner replaces the serving program (bodyOwner), whatever was checked: no check or update is offered there
 *  (`managed`), only a restart of the same program. */
export function updateVerdict(data = {}, phase = '', appVersion = '', checkFailed = false) {
    const verdict = channelVerdict(data, phase, appVersion, checkFailed);
    const owner = bodyOwner(data);
    return !owner ? verdict : { ...verdict, managed: true, ...owner, reported: true,
        action: verdict.action?.id === 'restart' ? verdict.action : null };
}

const hintWords = (verdict) => verdict.composed ? verdict.hint : tx(verdict.hint, '', verdict.reported ? { said: 'server' } : {});  // `composed`: its sentences are already said

// A whole read failed. Keep the last attempt as presentation only: no live transaction,
// available range or Restore target can be inferred from it.
export function lastObservedAttempt(status) {
    if (status?.lastObservedAttempt) return status.lastObservedAttempt;
    if (!status?.update_tx?.active && !status?.update_progress?.operation_id) return null;
    const verdict = channelVerdict(status);
    const held = ['resolving', 'updating', 'restarting', 'restart_needed', 'restart_required'].includes(verdict.state);
    const view = updateAttemptView(status.update_progress, status.update_tx,
        { showRecoveryInstruction: !verdict.recoveryInstruction, bootWaiting: status.boot_waiting,
            checkoutUnverified: updateCheckoutUnverified(status) });
    return { guidance: held ? [tx(verdict.headline), hintWords(verdict)].filter(Boolean).join(' ') : '',
        view: view && { ...view, restoreTarget: '' }, afterUpdate: status.after_update };
}

// The description arrives with status as `letter`. Main can write it independently or at the owner's
// request. A check alone records facts. After Apply, the same text becomes history with its own range.

const LETTER_BUSY_PHASES = new Set(['preflighting', 'updating', 'restarting']);

// Mirrors the two boot-recovery phases admitted by server.py's serialized restart path. A later backend phase remains
// safe: the UI falls through to its durable verdict instead of inventing another transient hold.
const RESTART_BOOT_PHASES = new Set(['pending_boot_smoke', 'applying_replace']);

// A reconnect proves that the browser reached a server generation after the restart request, but the managed-update
// boot finalizer can still own the durable transaction. Keep the synthetic phase until that boot-only state is gone;
// every other durable status is more truthful than "Restarting…".
export function restartStatusCanSettle(data, { afterBootNotice = false } = {}) {
    if (!data || typeof data !== 'object') return false;
    if (data.update_tx?.active && data.update_tx.assisted_recovery_held === true) return true;
    if (updateCheckoutUnverified(data)) return true;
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
                    <div class="dashboard-hero-actions"><button type="button" class="btn btn-primary" id="btn-update-primary" hidden></button><button type="button" class="btn btn-default" id="btn-update-check" hidden>Check again</button></div>
                </div>
                <p class="updates-hint" id="updates-hint" data-i18n-skip hidden></p>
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
                    <p class="updates-hint" id="updates-attempt-text" data-i18n-skip></p>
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
                    <div class="updates-letter-note" id="updates-letter-note-line" hidden><span id="updates-letter-note" data-i18n-skip role="status" aria-live="polite"></span> <span id="updates-letter-task"></span></div>
                    <div class="updates-letter-body ui-rich-content" id="updates-letter-body"></div>
                    <button type="button" class="btn btn-ghost btn-sm ui-list-more" id="updates-letter-more" aria-expanded="false" aria-controls="updates-letter-body" hidden>Read all</button>
                    <details class="ui-disclosure updates-letter-details" id="updates-letter-details">
                        <summary>Details</summary>
                        <p id="updates-letter-provenance" data-i18n-skip></p>
                        <p class="ui-status updates-letter-over" id="updates-letter-over" hidden></p>
                        <dl class="dashboard-facts updates-letter-over-names" id="updates-letter-over-names" hidden></dl>
                        <p id="updates-letter-error" data-i18n-skip hidden></p>
                        <p id="updates-letter-resources">Describe this update asks Ouroboros to describe the update shown, as the last check found it, unless a text for it is saved or being written; it reads nothing new. Check and describe checks first; Check alone writes nothing. Writing runs one ordinary Ouroboros task on your Main model, which can read the changes themselves; it may use subscription limits, local resources, or API budget.</p>
                        <button type="button" class="btn btn-default btn-sm updates-letter-rewrite" id="updates-letter-rewrite"
                            aria-describedby="updates-letter-resources" hidden>Rewrite</button>
                    </details>
                </section>
                <details class="ui-disclosure updates-recovery">
                    <summary>Recovery</summary>
                    <p class="updates-recovery-copy">Replace installs the official version from the selected channel without merging local changes. Save any separately staged version first.</p>
                    <div class="updates-recovery-actions">
                        <button type="button" class="btn btn-danger btn-sm" id="btn-update-replace">Replace with the official version</button>
                        <button type="button" class="btn btn-default btn-sm" id="updates-promote">Save recovery point</button>
                    </div>
                    <p class="updates-branch" id="updates-current"></p>
                    <h4 class="updates-subhead">Restore an earlier version</h4>
                    <div class="updates-attempt" id="updates-restore-refusal" hidden></div>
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
        custom: (row, named) => `<div class="settings-choices" role="group" ${named}>${row.control.options.map((option) =>
            `<button type="button" class="settings-choice dashboard-choice" data-setting-value="${option.value}" aria-pressed="false"><span class="settings-choice-name"><span class="settings-choice-label">${option.label}</span></span>`
            + `<span class="settings-choice-note">${option.note}</span></button>`).join('')}</div>` });

    const primaryBtn = page.querySelector('#btn-update-primary'), checkBtn = page.querySelector('#btn-update-check');
    let restartNeeded = false;  // panel-lifetime restart continuation (no durable marker exists for fence/rollback refusals)
    let replaceInFlight = false; // latch: a pending recovery request keeps Replace disabled across re-renders (tab reopen included)
    let checkQuestion = null;  // only while a conflict or replacement decision stands
    const replaceBtn = page.querySelector('#btn-update-replace');
    const dot = page.querySelector('.updates-mark');
    const summary = page.querySelector('#updates-summary');
    const hint = page.querySelector('#updates-hint');
    const factsMore = page.querySelector('#updates-facts-more');
    const facts = page.querySelector('#updates-facts');
    const attemptSection = page.querySelector('#updates-attempt');
    const [attemptHeadline, attemptWhen, attemptText, attemptFacts, attemptRestore, attemptRaw, attemptRawLabel, attemptRawText] =
        ['headline', 'time', 'text', 'facts', 'restore', 'raw', 'raw-label', 'raw-text'].map((part) => page.querySelector(`#updates-attempt-${part}`));
    const meta = page.querySelector('#updates-meta');
    const actionNote = page.querySelector('#updates-action-note');
    const [current, refusalSection, commitsDiv, commitsMore, officialTagsDiv] =
        ['current', 'restore-refusal', 'commits', 'commits-more', 'official-tags'].map((part) => page.querySelector(`#updates-${part}`));
    // Both Recovery lists are panel-lifetime vertical scrollers; Official releases has no focusable rows inside,
    // so it becomes a named keyboard scroll region whenever it overflows.
    bindScrollFade(commitsDiv);
    bindScrollFade(officialTagsDiv, { region: 'Official releases' });
    const letterSection = page.querySelector('#updates-letter');
    const letterParts = (...parts) => parts.map((part) => page.querySelector(`#updates-letter-${part}`));
    const [letterLabel, letterMeta, letterMore, letterAction, letterRewrite] = letterParts('label', 'meta', 'more', 'action', 'rewrite');
    const [letterNote, letterNoteLine, letterTask, letterBody] = letterParts('note', 'note-line', 'task', 'body');
    const [letterProvenance, letterOver, letterOverNames, letterError] = letterParts('provenance', 'over', 'over-names', 'error');
    let letterOverHtml = '';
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
    let paintedOffer = {}; // the build the last paint offers with an enabled Update, its channel; `drawn` by a frame of this visit
    let offerWatch = null;
    const offerPage = { offer: () => (inView() ? paintedOffer : null), measure: measureOffer, watch: watchOffer };
    let phase = 'loading';
    let restartReconcileInFlight = false;
    let restartReconcileQueued = false;

    // The headline's facts are one flat line (the app, the official repository, the channel); the rest of the record is
    // the card's Details. A group heading spans both columns of a facts list.
    const factLine = (chip) => `<span${chip.label === 'Official repo' ? ' data-i18n-authored' : ''}>${escapeHtml(chip.label === 'App' ? `App ${chip.value}` : chip.label === 'Channel' ? `${chip.value} channel` : chip.value)}</span>`;
    const factRowHtml = (row) => (row.head ? `<dt class="updates-facts-head">${escapeHtml(row.head)}</dt>`
        : `<dt${row.commit ? ' data-i18n-authored' : ''}>${escapeHtml(row.label)}</dt><dd${row.commit || row.authored ? ' data-i18n-authored' : row.said ? ' data-i18n-skip' : ''}>${factValueHtml(row.value)}</dd>`);

    const showRestoreRefusal = mountRestoreRefusal(refusalSection, factRowHtml);
    let restoreTicket = 0;
    function clearRestoreRefusal() {
        showRestoreRefusal(null);
        return ++restoreTicket;  // only the latest sent request may put a refusal back
    }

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

    /** The Apply confirmation's copy of the description: the same pipeline and scrub as the panel. The range's review
     *  history (its counted line, the items and the unread receipts) lives in this dialog's own Details rows. */
    function mountDescription(container, markdown) {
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
        return updateLetterView(latestStatus || {}, phase, descriptionOperation(), updateVerdict(latestStatus || {}, phase));
    }

    // A read that failed keeps only the prose the panel showed; its earlier view is judged by its own verdict.
    function keepUnreadLetter(status) {
        return retainUnreadLetter(status, latestStatus, unrefreshedReceipt, updateVerdict(latestStatus || {}));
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
            : (['write', 'offer'].includes(pendingDescription) ? 'Requesting…' : (view.action?.label || ''));
        letterRewrite.hidden = !view.rewrite;
        letterRewrite.disabled = !view.rewrite || view.rewrite.disabled;
        letterRewrite.textContent = pendingDescription === 'rewrite' ? 'Requesting…' : 'Rewrite';
        // A failed check is said once, by the headline; the description it left alone needs no second line. A writer
        // the status shows keeps its note while a check runs (the button says Checking…), and a press that got no
        // answer of its own says so beside it: that writer is not the press's answer.
        const cachedTask = latestStatus?.letter_unavailable && view.request?.held && view.request.taskId !== receipt?.taskId
            ? fmt('Last known description task ({task}).', { task: view.request.taskId }) : '';
        const receiptNote = receipt?.text && !pendingDescription
            ? `${receipt.text} ${tx('Current status could not be refreshed.')}` : '';
        const note = checking && !view.request?.held
            ? tx(view.markdown ? 'Checking the official channel; the description stays as it is.' : 'Checking the official channel…')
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
        letterProvenance.textContent = provenanceWords(view, letter.author);
        letterProvenance.hidden = !letterProvenance.textContent;
        // The offer's review history, here only (owner, 9 Dec 2026): one summary, counting once, then its items by name.
        letterOver.textContent = view.over;
        letterOver.dataset.tone = view.overCounted ? 'warn' : 'neutral';
        letterOver.hidden = !view.over;
        const overNames = view.overItems.map(factRowHtml).join('');
        if (overNames !== letterOverHtml) letterOverNames.innerHTML = letterOverHtml = overNames;
        letterOverNames.hidden = !overNames;
        const lastFailure = letterRefreshError?.text || letter.error_text || letter.error_kind || '';
        const failedAt = attemptTime(letterRefreshError?.at || letter.failed_at);
        // Failed-attempt provenance must never borrow the shown
        // body's range, which may describe an earlier, already-applied update.
        const failedRange = shortRange(letterRefreshError ? null : letter.latest_failed_key);
        letterError.textContent = lastFailure ? fmt(`${letterRefreshError ? 'Last check failed' : 'Last failure'}${failedAt ? ' on {when}' : ''}${failedRange
            ? ' for changes {range}' : ''}: {error}`, { when: failedAt, range: failedRange, error: lastFailure }) : '';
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
        if (action.id === 'describe') describeUpdate(action.mode === 'offer' ? action.key : null);
        else if (action.id === 'check') checkChannel();
        else requestDescription(action);
    });
    letterRewrite.addEventListener('click', () => {
        const rewrite = letterView().rewrite;
        if (!rewrite || rewrite.disabled) return;
        requestDescription(rewrite);
    });

    // Check and describe is ONE request: the server checks, then asks for the range that check found at most once,
    // in one worker thread, so leaving the page drops neither half; Describe this update (`offer`) only reads and asks
    // for the update shown. The status read after it shows what happened; an answer that does not establish the
    // outcome is said, never taken for success because some writer exists.
    async function describeUpdate(offer = null) {
        if (!offer) letterRefreshError = null; // Describe this update checks nothing, so it ends no check's failure
        letterRequestNotice = null;
        const statusAtPress = latestStatus, saves = selectionSaves, ticket = updateReadTicket();
        pendingRefreshRevision = letterView().partialFor && statusAtPress?.letter?.target_in_offer === true ? statusAtPress.letter.revision : undefined;
        pendingDescription = offer ? 'offer' : 'latest';
        render();
        let unsaved = null; // this press's own check was not saved: its answer, and what became of the request
        const reply = await (offer ? apiClient.updateDescribeOffer(offer) : apiClient.updateDescribeLatest()).catch((err) => {
            if (saves !== selectionSaves) return;
            recordDescriptionFailure(err, saves); // with no answer saying what became of it, Check and describe is a failed check
            if (err?.body?.check_saved === false) unsaved = [err.body, requestFailureText(err)];
            if (!offer && !unsaved && err?.status !== 400 && !err?.body?.reason) noteCheckFailure(checkFailure(null, statusAtPress, err));
        });
        pendingRefreshRevision = undefined; // From here only the receipt or writer can replace the partial text.
        if (reply?.update?.check_saved === false) unsaved = [reply.update, unsavedRequestWords(reply)];
        try {
            if (saves !== selectionSaves) return; // The server's request stands, but its reply is not this selection's.
            if (staleRestartCheckoutRefusal(reply?.update, ticket)) return;
            // nor one naming another channel than this page read (a refusal after an unsaved check names it too): only a read says which is held
            const named = (reply?.update || unsaved?.[0])?.update_channel;
            if (named && channelSaved(named)) return;
            if (unsaved) sayUnsavedCheck(...unsaved); // tell the initiator without waiting for the passive read
            if (!offer && reply?.update?.check_ok === true && Array.isArray(reply.update.official_tags)) {
                versions.renderReleases(reply.update.official_tags);
            }
            const refused = updateCheckoutUnverified(reply?.update);
            if (reply?.status === 'check_failed' && !refused) noteCheckFailure(checkFailure(reply.update, statusAtPress));
            // The check this press completed is the channel's reading, whatever the read after it does; one the server
            // could not save is only this press's result (said above): the saved status and its writer stay the page's.
            const reading = reply?.update?.check_ok === true && !unsaved;
            if (reading) tookRead(reply.update, ticket);
            // This press's answer may precede a status already read through WS. Only fill an unchanged view;
            // a failed check is an attempt fact, never a replacement for durable text or another window's writer.
            const newerRead = latestStatus !== statusAtPress;
            if (reply?.update && (reading || reply.update.check_ok !== true) && !newerRead && !LETTER_BUSY_PHASES.has(phase)) {
                latestStatus = keepUnreadLetter(reply.update); latestTicket = ticket;
                if (refused) tookRead(reply.update, ticket);
            }
            await reconcileDescriptionReply(reply, newerRead ? statusAtPress : latestStatus, saves);
        } finally {
            pendingDescription = '';
            render();
        }
        if (saves !== selectionSaves) return; // The selection may have changed during the refresh.
        if (unsaved) return; // the check and its request have already been reported together
        if (letterRequestNotice && letterSection.hidden) showToast(letterRequestNotice, 'error');
        if (unrefreshedReceipt?.text) {
            if (letterSection.hidden) showToast(unrefreshedReceipt.text, 'info');
            return;
        }
        if (reply?.status === 'current') showToast('Description is up to date.', 'info');
        else if (reply?.status === 'no_update') showToast('No new update to describe.', 'info');
    }

    // An explicit check that did not complete: said once as a toast, then in the hint until a newer check (render).
    function noteCheckFailure(record) {
        letterRefreshError = record;
        if (record) showToast(fmt('The update check {cause}.', { cause: checkFailureCause(record.kind) }), 'error');
    }

    // Check is the ordinary fetching check: it records range facts and never writes prose, so a description or its
    // writer stays exactly as it was. A check that failed names no update: the offer it left standing is read back.
    async function checkChannel() {
        const offered = latestStatus?.available === true;
        pendingDescription = 'check';
        letterRefreshError = letterRequestNotice = null;
        render();
        try {
            await loadStatus({ fetchRemote: true, preservePhase: true });
            if (offered && letterRefreshError && latestStatus?.available !== true) await loadStatus({ preservePhase: true });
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
            current: 'The request found a saved description for its range', no_update: 'This check found no update to describe' }[reply?.status];
        const seen = latestStatus !== shown && !latestStatus?.letter_unavailable && requestView(latestStatus?.letter);
        const sameWriter = seen && [seen.taskId, latestStatus.letter.request.task_id].includes(reply?.task_id);
        if (text && !(reply.task_id && seen && (sameWriter ? !seen.held : seen.held))) unrefreshedReceipt = {
            taskId: ['queued', 'writing'].includes(reply.status) ? reply.task_id : '', replacesRevision: reply.replaces_revision, selection,
            text: fmt(`${text}${reply.task_id ? ' (task {task})' : ''}.`, { task: reply.task_id }) };
        await loadStatus({ fetchRemote: false, preservePhase: true });
    }

    // The retained last attempt (#1818), apart from the primary action and kept until the next attempt.
    // While this server's attempt runs or awaits its restart, the headline above already names it.
    function renderAttempt(verdict) {
        const previous = latestStatus?.lastObservedAttempt;
        const view = previous ? previous.view : updateAttemptView(latestStatus?.update_progress, latestStatus?.update_tx,
            { showRecoveryInstruction: !verdict.recoveryInstruction, saidAbove: verdict.hint, bootWaiting: latestStatus?.boot_waiting,
                checkoutUnverified: updateCheckoutUnverified(latestStatus) });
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
        attemptRestore.hidden = !view.restoreTarget || Boolean(bodyOwner(latestStatus)) || statusReadFailed(latestStatus); // unread, the attempt offers no Restore
        attemptRestore.dataset.target = view.restoreTarget || '';
        attemptRestore.disabled = replaceInFlight || Boolean(latestStatus?.update_tx?.active)
            || ['preflighting', 'updating', 'restarting'].includes(phase);
    }

    // One gate for Recovery and the alternative in a conflict. A failed status read proves
    // nothing about the durable transaction, so wait for a successful read.
    function recoveryBlocked(verdict) {
        return verdict.managed || statusReadFailed(latestStatus) || [
            'loading', 'checking', 'updating', 'preflighting', 'restarting',
            'restart_required', 'restart_needed', 'resolving', 'unmanaged',
        ].includes(verdict.state);
    }

    const paintSummary = (verdict) => setDashboardAnswerText(summary, sayUpdate(verdict, false, summary));
    function render() {
        if (letterRefreshError && checkedSince(latestStatus?.checked_at, letterRefreshError.checkedAt)) letterRefreshError = null; // a check recorded since ends it for every later read (checkFailure)
        const verdict = updateVerdict(latestStatus || {}, phase, lastAppVersion(), Boolean(letterRefreshError));
        // Its replace, restore and recovery point leave with the update that another owner of the program does not offer.
        const managed = Boolean(verdict.managed);
        page.querySelector('.updates-recovery').hidden = managed || updateCheckoutUnverified(latestStatus);
        paintStatusMark(dot, { shape: TONE_MARKS[verdict.tone] ? 'dot' : 'none', hue: TONE_MARKS[verdict.tone] || 'ink' });
        // Before the first read the ordinary overlay still owns the loading words.
        if (latestStatus && onTabAnswer) { summary.setAttribute('data-i18n-skip', ''); paintSummary(verdict); }
        else setDashboardAnswerText(summary, verdict.headline);
        if (latestStatus) onTabAnswer?.({ ...updateReadingForDashboard(latestStatus, verdict, phase, latestTicket, verdict.state === 'check_failed' ? readChannel : ''), repaint: () => paintSummary(verdict) });
        shareLocalRestart(verdict, phase); // the version row's capsule says this page's own restart too, with no read of its own
        const lastGuidance = !managed && latestStatus?.lastObservedAttempt?.guidance;
        // The failed check's cause, then the last good one: its age here, or on the line above (checked … ago) where that
        // check is what the page shows. The retry is the Check beside it, the raw words the card's Details.
        const unchecked = verdict.state === 'check_failed', lastGood = relativeAge(letterRefreshError?.checkedAt);
        const failed = letterRefreshError && [fmt('The last check {cause}.', { cause: checkFailureCause(letterRefreshError.kind) }), unchecked
            ? (lastGood ? tx(`The last good check was ${lastGood}.`) : hintWords(verdict)) : latestStatus?.checked_at && tx('Showing the last successful check.')].filter(Boolean).join(' ');
        const hintText = [!(failed && unchecked) && hintWords(verdict), lastGuidance && fmt('Last reported · {words}', { words: lastGuidance }), failed,
            ...(verdict.warnings || []).map((w) => fmt('Warning: {code}', { code: w }))].filter(Boolean).join(' · ');
        // A package's upgrade command is code in its sentence; an unchanged sentence stays, with what the owner selected in it.
        if (hint.textContent !== hintText) hint.innerHTML = escapeHtml(hintText).replace('uv tool upgrade ouroboros', '<code>$&</code>');
        hint.hidden = !hintText;
        const chips = verdict.chips || [];
        meta.innerHTML = chips.filter((chip) => HEADLINE_FACTS.has(chip.label)).map(factLine).join(' · ');
        const rows = [...chips.filter((chip) => !HEADLINE_FACTS.has(chip.label)),
            ...(verdict.codes || []).map((code) => ({ label: 'Reported', value: code, authored: true })),
            ...(failed && !unchecked ? [{ label: 'Last check failed', value: letterRefreshError.text, authored: true }] : [])];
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
            primaryBtn.disabled = replaceInFlight || Boolean(action.disabled);
            primaryBtn.textContent = action.label;
        }
        // Beside Update, the check that writes nothing: the sidebar's Check gives way to its Update badge there.
        checkBtn.hidden = action?.id !== 'update' || Boolean(action.disabled);
        checkBtn.disabled = Boolean(pendingDescription);
        checkBtn.textContent = pendingDescription === 'check' ? 'Checking…' : 'Check again';
        replaceBtn.disabled = replaceInFlight || recoveryBlocked(verdict);
        checkQuestion?.();
        renderAttempt(verdict);
        renderLetter();
        paintedOffer = action?.id === 'update' && !action.disabled
            ? { target: announceableTarget(latestStatus), channel: String(latestStatus?.update_channel || '') } : {};
        sayShown();
    }

    function setPhase(next) {
        phase = next;
        render();
    }

    function enterRestarting() {
        clearRestoreRefusal();
        restartRefresh.beginRestarting();
        setPhase('restarting');
    }

    // The dedicated read, the open page's ordinary read and another reader all need the same restart evidence.
    function restartObservation(data, ticket) {
        const evidence = restartRefresh.restartEvidence(ticket);
        if (!evidence || !data || typeof data !== 'object') return null;
        const settles = restartStatusCanSettle(data, evidence);
        return settles || !statusReadFailed(data) ? { settles } : null;
    }

    async function reconcileRestartStatus() {
        if (phase !== 'restarting') return;
        if (restartReconcileInFlight) {
            restartReconcileQueued = true;
            return;
        }
        restartReconcileInFlight = true;
        let unread = false;
        try {
            do {
                restartReconcileQueued = false;
                const ticket = updateReadTicket();
                let data;
                try {
                    data = await apiClient.updateStatus();
                } catch {
                    unread = true;
                    continue;
                }
                if (phase !== 'restarting') return;
                if (ticket <= latestTicket) continue;
                const observation = restartObservation(data, ticket);
                unread = !observation;
                if (!observation) continue;
                latestStatus = keepUnreadLetter(data); latestTicket = ticket;
                tookRead(data, ticket); // the restarted install's read, the page's last confirmed and the other surfaces' news like any other
                if (!data.letter_unavailable) unrefreshedReceipt = null;
                if (observation.settles) return settleRestart();
                render();
            } while (restartReconcileQueued && phase === 'restarting');
        } finally {
            restartReconcileInFlight = false;
        }
        return unread && phase === 'restarting'; // A read that failed proves nothing: the binding reads again.
    }

    function settleRestart() {
        restartNeeded = false;
        setPhase('');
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
        if (['latest', 'offer'].includes(pendingDescription)) { pendingDescription = 'previous-selection'; pendingRefreshRevision = undefined; }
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
                    const refused = updateCheckoutUnverified(status);
                    const restart = phase === 'restarting' && !options.fetchRemote && restartObservation(status, ticket);
                    if (phase === 'restarting' && !restart) continue;
                    if ((refused || updateCheckoutUnverified(latestStatus)) && ticket <= Math.max(latestTicket, confirmed?.ticket || 0)) {
                        if (phase === 'loading' || phase === 'checking') setPhase('');
                        continue;
                    }
                    // Only a passive read can speak for the selection learned while it was out.
                    if (saves !== selectionSaves && (options.fetchRemote || status?.update_channel !== readChannel)) {
                        statusRefreshNext ||= { fetchRemote: false, preservePhase: options.preservePhase };
                        continue;
                    }
                    if (status?.update_channel && channelSaved(status.update_channel) && options.fetchRemote) {
                        // A check's answer naming a channel this page had not read (another window chose it) is of a channel
                        // this press did not name: neither its facts, its failure nor its unsaved finding are said; one passive read shows the channel now held.
                        statusRefreshNext ||= { fetchRemote: false, preservePhase: options.preservePhase };
                        continue;
                    }
                    // A check that fetched nothing records no facts: the description keeps what it last showed.
                    const read = keepUnreadLetter(status);
                    // Only an ordinary status_error keeps the last confirmed check beside the read failure.
                    const data = !options.fetchRemote && !refused && statusReadFailed(status) && !status.update_tx?.active && status.managed !== false
                        ? { ...read, lastConfirmed: confirmed?.words && sameHead(confirmed, status) ? confirmed : null } : read;
                    // The explicit check's own outcome: its failure outlives a newer read queued meanwhile (render).
                    if (options.fetchRemote) noteCheckFailure(!refused && data?.check_ok === false ? checkFailure(data, latestStatus) : null);
                    if (options.fetchRemote && data?.check_saved === false) sayUnsavedCheck(data); // to who pressed Check
                    // An unread listing (including a failed check) cannot erase an earlier observation.
                    if (options.fetchRemote && data.check_ok === true && Array.isArray(data.official_tags)) {
                        versions.renderReleases(data.official_tags);
                    } else if (!officialTagsDiv.childElementCount) {
                        versions.renderReleases(!options.fetchRemote && data.official_tags?.length ? data.official_tags : undefined);
                    }
                    // A check the server could not save was said as this press's result: the page keeps the saved status, read now.
                    if (options.fetchRemote && data?.check_saved === false) { statusRefreshNext ||= { fetchRemote: false, preservePhase: true }; continue; }
                    // A newer notice owns the next read; an explicit check's own answer is shown before it.
                    if (statusRefreshNext && !options.fetchRemote) continue;
                    if (!statusRefreshNext && !data.letter_unavailable) unrefreshedReceipt = null;
                    // A passive answer is ordered like another surface's (the ouro:update-status-read listener): the reading held keeps the page where it outranks it.
                    if (options.fetchRemote || !heldStatusOutranks(latestStatus, latestTicket, data, ticket)) {
                        latestStatus = data; latestTicket = ticket; tookRead(status, ticket);
                        if (restart?.settles) { settleRestart(); continue; }
                    }
                    // Keep an outstanding apply/restart await (server progress refines its label), and a restart answered while
                    // this read was out: asked in another phase, it cannot say what became of that answer. A fresh page has no old phase.
                    // Only a read after the latest restart cue can settle this wait.
                    const kept = ['restart_required', 'restart_needed'].includes(phase) ? asked !== phase : phase === 'restarting' || (options.preservePhase && ['updating', 'preflighting'].includes(phase));
                    if (kept) render(); else setPhase(restartNeeded && !data?.update_tx?.active ? 'restart_needed' : '');
                } catch (err) {
                    if (phase === 'restarting' || (asked === 'restarting' && ticket <= latestTicket)) continue;
                    if (options.fetchRemote && saves !== selectionSaves) {
                        statusRefreshNext ||= { fetchRemote: false, preservePhase: options.preservePhase };
                        continue;
                    }
                    const failedCheck = options.fetchRemote;
                    if (failedCheck) noteCheckFailure(checkFailure(null, latestStatus, err));
                    if (statusRefreshNext) continue;
                    if (updateCheckoutUnverified(latestStatus)) {
                        if (phase === 'loading' || phase === 'checking') setPhase('');
                        continue; // a transport failure neither reconfirms Git nor retracts the known refusal
                    }
                    latestStatus = keepUnreadLetter({
                        managed: latestStatus?.managed, managed_by_deployment: latestStatus?.managed_by_deployment,
                        packaged_installation: latestStatus?.packaged_installation, lastObservedAttempt: lastObservedAttempt(latestStatus),
                        warnings: [`status_error:${err.message || err}`], letter_unavailable: true, lastConfirmed: failedCheck || !confirmed?.words ? null : confirmed,
                        check_ok: failedCheck ? false : null, checked_at: failedCheck ? latestStatus?.checked_at : null,
                    });
                    latestTicket = Math.max(latestTicket, ticket);  // a reading asked after this failure replaces it
                    // A queued notice may preserve an installation phase, but never a read that has now finished; restarting is reconciled,
                    // and a restart answered while this read was out stands over its failure as over its answer (above).
                    if (!['restarting', 'restart_required', 'restart_needed'].includes(phase) && (!options.preservePhase || phase === 'loading' || phase === 'checking')) setPhase(restartNeeded ? 'restart_needed' : '');
                    else render();
                }
            }
        })().finally(() => { statusRefreshPromise = null; checkQuestion?.(); });
        checkQuestion?.(); // A reconnect keeps the preflight phase. The read itself suspends its choices.
        return statusRefreshPromise;
    }

    // The Recovery list of earlier versions and official releases (update_versions.js); a Restore press confirms here.
    const versions = mountVersionList({ commits: commitsDiv, more: commitsMore, releases: officialTagsDiv,
        branch: current, onRestore: rollback });

    // The owner decides by a version's name and date; the exact commit is the confirmation's Details.
    async function rollback({ target, label = target, when = '', version = label }) {
        const newest = captureQuestionTurn();  // here and below: a form opened during the reads is not replaced by this question
        const remote = await remoteImpactText(apiClient, target, { engine: true });  // this engine and connected computers, said before the press
        const asks = newest(), confirmed = asks && await openConfirmDialog({ ...asks,
            title: 'Restore an earlier version',
            body: `${fmt(when ? 'Go back to {version} from {when}?' : 'Go back to {version}?', { version, when })}\n\n${tx('Running work will be interrupted, a rescue snapshot will be saved, and the server will restart. Nothing will be pushed.')}${remote}`,
            details: { summary: 'Details', rows: [{ label: tx('Exact target'), value: target, authored: true }] },
            confirmLabel: tx('Restore'), composed: true,
            danger: true,
        });
        if (!confirmed) return;
        const ticket = clearRestoreRefusal(), reveal = !refusalSection.closest('details').open;
        try {
            const resp = await apiFetch('/api/git/rollback', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ target, label }),  // the commit shown in Details, named by what was chosen
            });
            const data = await resp.json();
            const stale = ticket !== restoreTicket;
            if (data.stash_note && (stale || ['ok', 'restart_required'].includes(data.status))) {
                showToast(data.stash_note, 'warn', { ttl: 0, translate: false });
            }
            if (data.status === 'ok') {
                showToast(fmt(`Rollback ${data.switch_deferred ? 'requested' : 'successful'}: {message}. Server is restarting...`, { message: data.message }), 'success');
                enterRestarting();
            } else if (data.status === 'restart_required') { // A store-less target moves only at the restart exit.
                showToast(fmt(`Rollback ${data.switch_deferred ? 'recorded' : 'completed'}: {message}. Restart Ouroboros to finish.`, { message: data.message }), 'error');
            } else if (!stale) {
                // Only the notice names any other failure, so that one stays until dismissed.
                const refused = showRestoreRefusal(data, reveal && inView());
                showToast(fmt('Restore failed: {error}', { error: refused ? `${refused} ${tx('See Recovery.')}`
                    : `${applyFailureText({ message: data.error || 'unknown error', body: data })}${restartSuffix(data)}` }), 'error', { ...(!refused && { ttl: 0 }), translate: false });
            }
            // A late answer can still require a restart. Restore never proves an update landed.
            if (data.restart_required || data.status === 'restart_required') {
                restartNeeded = true;
                if (phase !== 'restarting') setPhase('restart_needed');
            }
        } catch (err) {
            if (ticket === restoreTicket) showToast(fmt('Restore failed: {error}', { error: failureWords(err) }), 'error');
        }
    }

    // A fresh read may change the offer while either question is open. A description arriving for
    // the same offer leaves it alone. The server still checks the exact pins when it receives Apply.
    function captureUpdateChoice({ requireOffer = false } = {}) {
        const shown = latestStatus, selection = selectionSaves;
        const target = data => data?.checked_target_sha || data?.latest_sha;
        return () => {
            // A reconnect is a read, not a withdrawal. Keep the question but suspend confirmation until it answers.
            const verdict = updateVerdict(latestStatus, requireOffer || phase === 'loading' ? '' : phase, lastAppVersion(), Boolean(letterRefreshError));
            return livePageShown('updates') && selection === selectionSaves && sameHead(shown, latestStatus)
                && target(shown) === target(latestStatus) && !recoveryBlocked(verdict)
                && (!requireOffer || (phase === 'preflighting' && waitsForUpdate(verdict)));
        };
    }

    async function askUpdate(options, current) {
        if (!current) return openConfirmDialog(options);
        if (!current()) return false;
        const owner = new AbortController();
        let suspend;
        const check = () => {
            if (!current()) owner.abort();
            else suspend?.(Boolean(statusRefreshPromise));
        };
        checkQuestion = check;
        try { return await openConfirmDialog({ ...options, signal: owner.signal,
            onActionsReady(hold) { suspend = hold; check(); } }); }
        finally { if (checkQuestion === check) checkQuestion = null; }
    }

    // The button that asked was disabled while the dialog gave the keyboard back.
    function returnToButton(button) {
        if (document.activeElement === document.body && inView() && !button.disabled && !button.hidden) restoreFocusWithoutReveal(button);
    }

    async function cancelUpdate() {
        if (phase !== 'preflighting') return;
        setPhase('');
        returnToButton(primaryBtn);
        // The pin served the confirmation only. Include a description saved while the dialog was open.
        if (!statusRefreshPromise && !statusReadFailed(latestStatus)) await loadStatus({ fetchRemote: false, preservePhase: true });
    }

    async function applyUpdate() {
        if (!latestStatus?.available) return;
        const newest = captureQuestionTurn(), current = captureUpdateChoice({ requireOffer: true });
        const shownStatus = latestStatus;
        let sent = false;
        setPhase('preflighting');
        try {
            const preflight = await apiClient.updatePreflight();
            const verified = verifiedUpdatePlan(preflight);
            if (!verified) {
                throw new Error(preflight?.merge_plan?.error || 'The update plan could not be verified. No files were changed.');
            }
            const { plan, strategy } = verified;
            const assisted = strategy === 'assisted';
            const description = preflightDescription(preflight);
            const answer = apiClient.updateRemoteImpact(plan.target_sha), impact = { updateRemoteImpact: () => answer };  // one read
            const remote = await remoteImpactText(impact, plan.target_sha);
            const copy = () => ({
                body: [preflightDescriptionNote(preflight, shownStatus, Boolean(description)),
                    tx(assisted ? 'The server restarts after the reviewed merge.' : 'Git applies this update directly and the server restarts.'),
                    plan.local_dirty_count ? fmt('Git stashes {count} uncommitted file(s). Restoring them after restart may cause conflicts.',
                        { count: plan.local_dirty_count }) : '',
                updateEffectsText(preflight) + remote].filter(Boolean).join('\n\n'),
                details: { summary: 'Checks for this range', rows: preflightEvidenceRows(preflight).map((row) => ({ ...row,
                    label: row.commit ? row.label : tx(row.label), authored: Boolean(row.commit || row.authored) })) },
                confirmLabel: tx(assisted ? 'Start reviewed resolution' : 'Update now'),
            });
            let recovery;
            const asks = newest(), proceed = asks && await askUpdate({
                ...asks, ...copy(), composed: true, recompose: copy, focusCancel: assisted || asks.focusCancel,
                title: applyTitle(shownStatus, plan),
                content: assisted || description ? { label: assisted ? 'Update conflicts' : "What's new", mount(el) {
                    if (assisted) el.innerHTML = conflictHistoryHtml(plan);
                    return mountDescription(el, description);
                } } : null,
                // The neutral exit cancels this question. Capture the next turn at that press, before yielding.
                alternative: assisted && { label: 'Replace…', choose() { recovery = captureQuestionTurn(); } },
            }, assisted && current);
            if (assisted && (statusRefreshPromise || !current())) return cancelUpdate();
            if (recovery?.()) return replaceWithOfficial({ preflight, impact, current });
            if (proceed !== true) return cancelUpdate();
            setPhase('updating');
            sent = true; clearRestoreRefusal();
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
            if (unconfirmedApply(sent, err)) showToast('Update outcome unconfirmed. Checking update status.', 'error');
            else if (err?.status === 409 && err.body?.reason === 'assisted_confirmation_required') {
                showToast([tx(err.message, '', { said: 'server' }), err.body.stash_note].filter(Boolean).join(' '), 'warn', { translate: false });
            } else showToast(fmt('Update request did not complete: {error}', { error: applyFailureText(err) }), 'error', { translate: false });
            // An error carrying restart_required does NOT mean the update landed (a failed writer fence or a failed
            // rollback also sets it): re-read the durable transaction state, and when no marker survived (writer-fence
            // refusals leave none) keep an honest restart continuation instead of restoring the ordinary action.
            if (err?.body?.restart_required) restartNeeded = true;
            await loadStatus({ preservePhase: false });
        }
    }

    async function replaceWithOfficial(pinned) {
        if (replaceInFlight || (!pinned && replaceBtn.disabled)) return;
        const newest = captureQuestionTurn(), current = pinned?.current ?? captureUpdateChoice();
        let sent = false;
        replaceInFlight = true;
        render();
        try {
            const preflight = pinned?.preflight ?? await apiClient.updatePreflight();
            const plan = preflight?.merge_plan || {};
            if (!plan.base_sha || !plan.target_sha) {
                throw new Error(plan.error || 'Could not resolve an exact recovery target.');
            }
            const remote = await remoteImpactText(pinned?.impact ?? apiClient, plan.target_sha, { records: true });
            const copy = () => ({
                body: [fmt('Reset to the official version ({range})?', { range: shortRange(plan) }),
                    tx('This removes all local work from the active checkout, including commits with no match.'),
                    tx('The rescue copy saves changes to your working files for manual recovery. Without a stash, a different staged version can be lost.'),
                    tx('If the local branch has commits outside the official history, Git saves them on a separate branch.'),
                    updateEffectsText(preflight, { replace: true }) + remote].join('\n\n'),
                confirmLabel: tx('Replace checkout'),
            });
            const asks = newest(), proceed = asks && await askUpdate({ ...asks, ...copy(),
                title: 'Replace with the official version', danger: true, focusCancel: true, composed: true, recompose: copy,
                fromAlternative: Boolean(pinned),
            }, current);
            if (proceed !== true || statusRefreshPromise || !current()) {
                if (pinned) await cancelUpdate();
                return;
            }
            if (pinned) setPhase('updating');
            sent = true; clearRestoreRefusal();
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
            if (unconfirmedApply(sent, err)) showToast('Recovery outcome unconfirmed. Checking update status.', 'error');
            else showToast(fmt('Recovery failed: {error}', { error: `${applyFailureText(err)}${restartSuffix(err?.body)}` }), 'error', { translate: false });
            if (err?.body?.restart_required) restartNeeded = true;
            // Only render() can re-enable Replace, after rereading its gate even on a tx-active 409.
            await loadStatus({ preservePhase: false });
        } finally {
            replaceInFlight = false;
            render();
            returnToButton(pinned ? primaryBtn : replaceBtn);
        }
    }

    async function restartNow() {
        clearRestoreRefusal();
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
            showToast(fmt('Restart failed: {error}', { error: failureWords(err) }), 'error');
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
    checkBtn.addEventListener('click', () => { if (!checkBtn.disabled && !checkBtn.hidden) checkChannel(); });
    replaceBtn.addEventListener('click', () => replaceWithOfficial());
    attemptRestore.addEventListener('click', () => {
        if (attemptSection.hidden || attemptRestore.hidden || attemptRestore.disabled) return;
        rollback({ target: attemptRestore.dataset.target, label: 'the version before this update', version: tx('the version before this update') });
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
                showToast(data.message, 'success', { translate: false });  // it names a branch and a commit
            } else {
                showToast(data.error ? fmt('Could not save the recovery point: {error}', { error: data.error }) : 'Could not save the recovery point.', 'error');
            }
        } catch (err) {
            showToast(fmt('Could not save the recovery point: {error}', { error: failureWords(err) }), 'error');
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
    window.addEventListener('ouro:language-changed', () => withPassiveLookups(() => { if (latestStatus) render(); showRestoreRefusal(); }));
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
        } else if (asked) confirmed = head && confirmed?.words && !updateCheckoutUnverified(status) ? { ...confirmed, ticket } : read;
        if (own && ticket) shareStatusRead(status, ticket, 'page');
    }
    // Another surface's whole read (update_status.js shareStatusRead). A channel it names first is a save this page leaves
    // (channelSaved), unless it was asked before the reading held. Of the channel held it is the last confirmed reading (a
    // channel's first one too), ends a failed check recorded before it, and replaces an older reading even during
    // preflight: before the question opens or while it stands a new reading can withdraw the choice.
    window.addEventListener('ouro:update-status-read', ({ detail: { status, ticket, source } }) => {
        if (source === 'page' || !status.update_channel) return;
        const restart = phase === 'restarting' && restartObservation(status, ticket);
        if (phase === 'restarting' && !restart) return;
        const refused = updateCheckoutUnverified(status), heldRefusal = updateCheckoutUnverified(latestStatus);
        if ((refused || heldRefusal) && ticket <= Math.max(latestTicket, confirmed?.ticket || 0)) return;
        const left = ticket > latestTicket && channelSaved(status.update_channel);
        if (status.update_channel !== readChannel) return;
        const outranks = heldStatusOutranks(latestStatus, latestTicket, status, ticket);
        if (outranks && (refused || heldRefusal)) return;
        tookRead(status, ticket, false);
        if (left && !refused && !heldRefusal && !restart) return void render();
        if (!outranks && (restart || ['', 'loading', 'checking', 'preflighting'].includes(phase) || refused || heldRefusal)) {
            latestStatus = keepUnreadLetter(status); latestTicket = ticket;
            if (!statusRefreshPromise && !status.letter_unavailable) unrefreshedReceipt = null;
            if (restart?.settles) return settleRestart();
        }
        if (letterRefreshError && checkedSince(status.checked_at, letterRefreshError.checkedAt)) letterRefreshError = null;
        render();
    });
    function inView() { return Boolean(livePageShown('updates') && page.parentElement?.getClientRects().length); }
    const readInView = (options = { preservePhase: true }) => { if (inView() && !statusRefreshPromise) loadStatus(options); };
    // The arrival toast yields to what this page has on screen (update_announcement.js), which it reads when it decides. The
    // page keeps its reading place (live_pages.js), so a new build is often painted above the window: it is shown once its
    // Update stands there, and it is the build painted then. Read again at paint, in the frame that draws it, as Update moves
    // in the window, at the end of a cover and when the page is shown or left, so a page a door merely passes is not shown.
    function sayShown() { updatesPageShows(offerPage); }
    // Measured when asked: an observer's frame may be older than the paint or than a cover's end. A paint waits for the frame
    // that draws it: a check's answer and the Loading… of a read queued behind it are painted in one turn. Half of Update must
    // stand in the window, of which a pinch shows a part, and take a press there. What takes it instead (the drawer's scrim,
    // the page's `inert`, which a leaving Project keeps longer (app.js), a notice, a menu) is watched until it goes.
    function measureOffer() {
        if (!paintedOffer.drawn) return { undrawn: true };
        const scrim = document.getElementById('nav-drawer-backdrop'), shell = scrim?.hidden === false ? scrim : primaryBtn.closest('[inert], [data-leaving]');
        if (shell) return { covers: [shell] };
        const box = primaryBtn.getBoundingClientRect(), view = page.getBoundingClientRect(), { clientWidth, clientHeight } = document.documentElement;
        const { offsetLeft = 0, offsetTop = 0, width = clientWidth, height = clientHeight } = window.visualViewport || {};
        const left = Math.max(box.left, view.left, offsetLeft), right = Math.min(box.right, view.right, offsetLeft + width);
        const top = Math.max(box.top, view.top, offsetTop), bottom = Math.min(box.bottom, view.bottom, offsetTop + height);
        const area = Math.max(0, right - left) * Math.max(0, bottom - top), half = 0.5 * box.width * box.height;
        if (!area || area < half) return { away: true }; // no press could make enough of Update visible
        let reached = 0;
        const covers = new Set();
        for (const x of [1, 3, 5, 7, 9]) for (const y of [1, 3, 5]) {
            const hit = document.elementFromPoint ? document.elementFromPoint(left + (right - left) * x / 10, top + (bottom - top) * y / 6) : primaryBtn;
            if (primaryBtn.contains(hit)) reached += 1; else if (hit) covers.add(hit);
        }
        return { visible: reached > 0 && reached / 15 * area >= half, covers: covers.size ? covers : null };
    }
    function watchOffer(sight) {
        if (sight) (offerWatch ??= openOfferWatch()).measured(sight);
        else { offerWatch?.close(); offerWatch = null; }
    }
    function openOfferWatch() {
        let live = true, frame = null;
        let inside;
        let away;
        const again = () => {
            if (!live || frame !== null) return;
            const next = frame = {};
            next.id = requestAnimationFrame(() => {
                if (frame !== next) return;
                frame = null;
                paintedOffer.drawn = true;
                sayShown();
            });
        };
        const dropFrame = () => { if (frame?.id != null) cancelAnimationFrame(frame.id); frame = null; };
        const moves = [[page, 'scroll'], [window, 'resize'], [window.visualViewport, 'scroll'], [window.visualViewport, 'resize']];
        for (const [place, type] of moves) place?.addEventListener(type, again, { passive: true });
        let covering = null;
        const crossing = typeof IntersectionObserver === 'function' ? new IntersectionObserver((entries) => {
            const entry = entries.at(-1);
            if (!entry) return;
            const next = entry.intersectionRatio >= 0.5, came = (inside === false || (inside === undefined && away)) && next;
            inside = next;
            if (came) again();
        }, { threshold: 0.5 }) : null;
        crossing?.observe(primaryBtn);
        return {
            measured(sight) {
                dropFrame();
                away = sight.away;
                covering?.disconnect();
                covering = null;
                if (sight.undrawn) return again();
                if (!sight.covers || typeof MutationObserver !== 'function') return;
                // A cover can change itself or leave together with an ancestor up to the first one that also holds Update.
                const watched = new Set();
                const watch = covering = new MutationObserver(() => { if (covering === watch) again(); });
                for (let node of sight.covers) for (; node && !watched.has(node); node = node.contains(primaryBtn) ? null : node.parentElement) {
                    watched.add(node);
                    watch.observe(node, { attributes: true, childList: true });
                }
            },
            close() {
                live = false;
                dropFrame();
                crossing?.disconnect();
                covering?.disconnect();
                for (const [place, type] of moves) place?.removeEventListener(type, again);
            },
        };
    }
    // The page on screen under either list is this one reader (live_pages.js). Opened (its tab, its Settings row, a door) it
    // reads; returned to beside its list, a visit no tab event announces, it reads under what is shown, a door's own
    // opening first. What such a read may say over a restart asked for or owed is the read's own rule (loadStatus `kept`).
    watchLivePage('updates', state, { shown(how) {
        queueMicrotask(sayShown);
        if (how === 'returned') return void queueMicrotask(readInView);
        loadStatus({ fetchRemote: false });
        versions.load();
    }, hidden() { checkQuestion?.(); watchOffer(null); paintedOffer.drawn = false; queueMicrotask(sayShown); } });
}
