// A provider's subscription accounts (Settings › Accounts and keys › that provider's page, whose frame
// settings_accounts.js draws) — the owner-facing surface over the owned Claudexor daemon's account truth. The shape
// is the owner's (2026-08-08: "все акки клод кода должны быть эквивалентны", "в каждой секции добавить кнопку",
// "текст про лимиты компактнее и понятнее"): ONE CARD PER FAMILY whose head carries its own Add button and whose
// first line its status; ROWS ARE ONE TYPE (every account a named registry row with
// the same name, Enabled toggle and Remove; an engine on the pre-unified model lists none and the service banner
// says why); TWO LINES PER ROW (the account and its status, then metadata in human words, never a raw ISO
// instant); removal and Enabled go through the ENGINE's own contract (DELETE/PATCH credential-profiles).
// The status payload comes from the SHARED store (claudexor_status_store.js; this section owns no poll) and the
// login card is the SHARED controller (harness_login_cards.js), so the wizard mounts the same flow. PROVENANCE IS
// PER FACET and outranks the aggregate: `daemonAnswered` is the one predicate, and the status line asks the facets
// before it repeats any runtime claim. Pure helpers up top are node-tested without a DOM.

import { writeText } from './kept_rows.js';
import { bindAccountAction, paintAccountFamilies } from './harness_account_rows.js';
import { capabilityMarkup, createAccountResourcesController, quotedHtml, resourcePanelId, resourceReadGap,
    resourceSummary, targetFor } from './account_resources.js';
import {
    ACCOUNTS_UNSUPPORTED_STATUS,
    FACET_ACCOUNTS,
    FACET_CATALOG,
    FACET_QUOTA,
    FACET_SUBJECT,
    READ_FAILED,
    READ_INDETERMINATE,
    READ_NOT_READ, READ_OK,
    READ_TRANSPORT,
    READ_UNREAD,
    STATUS_FACETS,
    accountName,
    accountRows,
    bindStatusSurface,
    capabilityMarksReadFailedAt,
    claudexorPreparationLine,
    claudexorStatus,
    datedQuotaBlock,
    extraCertificateDiagnostic,
    facetReadState,
    familyLabel,
    INCLUDED_USAGE_DENIED, quotaWindowCoversText, quotaWindowIsGeneral, undatedTextQuotaBlock,
    nextUpAccount,
    quotaConstraintFact,
    readsFor,
    refusalOutdates, enginePhase,
} from './claudexor_status_store.js';
import { createRestartController } from './claudexor_restart.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { planLabel } from './harness_presentation.js';
import { createLoginCardController, normalizeProfileName } from './harness_login_cards.js';
import { fmt, tx } from './i18n.js';
import { refreshMaintenanceCatalogs } from './settings_catalog.js';
import { createHarnessMaintenanceController, currentMissing, maintenanceOperationPending } from './harness_maintenance.js';
import { formatRelativeAge } from './ui_helpers.js';
import { absoluteTime, escapeHtmlAttr as escapeHtml } from './utils.js';

// The entry point in use for these names: its tests import them from here. Each is
// defined once, where its rule lives (the store owns the payload projections and the
// family name, harness_profile_names.js the profile-name alphabet), and re-exported.
export { accountName, accountRows, familyLabel, normalizeProfileName };

// ---------------------------------------------------------------------------
// Pure helpers.
// ---------------------------------------------------------------------------

export function verificationBadge(profile, { known = true } = {}) {
    // Q2-а: both statuses are shown honestly — vendor-verified is trusted,
    // local-store presence stays labeled "not verified live" in WORDS, but in
    // a NEUTRAL tone (owner finding #2): the engine has no vendor probe for
    // some harnesses (cursor), so a warning-toned "not verified" there is a
    // permanent alarm nothing can clear — noise, not honesty. "local session"
    // is the daemon's own name for the route (next_up.route).
    //
    // The instant moved OUT of this label (owner finding: a row must not lead
    // with a raw ISO timestamp) — `accountMetaLine` humanizes it below.
    const status = profile?.status || profile || {};
    const source = String(status.verification_source || '');
    const verification = String(status.verification || '');
    const availability = String(status.availability || '');
    const badge = () => {
        if (source === 'vendor' && verification === 'passed') {
            return { tone: 'ok', label: 'Login verified' };
        }
        if (verification === 'passed') {
            // The claim is NARROWER than "signed in" and must stay narrower in
            // WORDS: local-store material has read `passed` a minute before a 401.
            return { tone: 'muted', label: 'Signed in — not verified live' };
        }
        if (verification === 'not_run') {
            // No probe ran, so this is unknown rather than a failed login.
            // A typed `availability=unknown` is stronger evidence: the engine
            // tried the auth-status probe but could not get a verdict (timeout,
            // malformed output, etc.). Keep that distinct from a clean
            // not-yet-verified profile so the owner is not nudged into a
            // needless re-login.
            return {
                tone: 'muted',
                label: availability === 'unknown' ? 'Login status unknown' : 'Not verified',
            };
        }
        // Google accepted the sign-in and refuses the account where it runs (#793): no sign-in changes that.
        if (profile?.location_refusal) return { tone: 'warn', label: 'Signed in · Unavailable in this location' };
        if (verification) {
            return { tone: 'error', label: `Verification ${verification}` };
        }
        return { tone: 'muted', label: 'Not signed in' };
    };
    const value = badge();
    // `known` = the ACCOUNTS facet was really read. Otherwise this row is the
    // retained snapshot's memory of an account, and painting a green "Login
    // verified" over a read that never landed is the same lie as the banner's — the
    // panel used to say nothing could be listed while a stale row sat below it
    // dressed as verified. The row survives (it is the only Connect affordance
    // some harnesses have); only its claim is dated, and the green goes with it.
    if (known) return value;
    return { tone: 'muted', label: `${value.label} — last known` };
}

export function humanizeResetAt(resetsAt, nowMs = Date.now()) {
    // "resets in 2h", not "resets 2026-08-09T21:04:00Z". Absence is absence.
    const at = Date.parse(String(resetsAt || ''));
    if (!Number.isFinite(at)) return '';
    const minutes = Math.round((at - nowMs) / 60000);
    if (minutes <= 1) return 'in a moment';
    if (minutes < 60) return `in ${minutes}m`;
    const hours = Math.round(minutes / 60);
    if (hours < 48) return `in ${hours}h`;
    return `in ${Math.round(hours / 24)}d`;
}

export function quotaSummary(snapshots, harnessId, subjectId = '',
                             { quotaRead = READ_OK, nowMs = Date.now(), absences = [], availabilityScope, account = null } = {}) {
    // Keep a spent window and its known reset visible: they explain why a request may fall back.
    // `quotaRead` is the QUOTA facet's own provenance. A refused quota read is
    // not a zero and not a full window: it licenses no usage claim at all,
    // while the catalogue and account facets beside it stay authoritative.
    if (quotaRead !== READ_OK) {
        return { label: 'Limits not checked', exhausted: false, resetsAt: '', tone: 'muted' };
    }
    const own = (snapshots || []).filter((snap) => {
        const subject = snap?.subject || {};
        if (String(subject.harness || '') !== String(harnessId)) return false;
        // EXACT subject. A wildcard made one row report another subject's
        // exhausted window — red styling and all — as its own, and a null
        // subject (an unprofiled API-key route) belongs to no named row,
        // whatever that row's id.
        return String(subject.subject_id || '') === String(subjectId);
    });
    // Only current windows provide the measured share. A separate engine verdict can carry a still-live dated block.
    const rows = own.filter(snap => snap.freshness === 'fresh');
    const undated = rows.map(snap => undatedTextQuotaBlock(snap, availabilityScope, nowMs)).filter(Boolean);
    const denied = undated.some(block => block.denied);
    const undatedBlock = denied || (!availabilityScope?.model && undated.length > 0);
    let worst = null;
    // A full window with no live date or engine block proves no availability.
    // Any blocking window counts, not only the one with the highest reported share.
    let exhausted = false;
    let unknown = false;
    let exhaustedResetsAt = '';
    const scopedSpent = [];
    for (const snap of rows) {
        for (const constraint of snap.constraints || []) {
            const used = constraint.used_ratio;
            const fact = quotaConstraintFact(constraint, nowMs);
            const spent = fact.exhausted;
            // An image-only counter is no reading of the text share: a full one never paints the account spent.
            if (!quotaWindowCoversText(constraint)) continue;
            if (!quotaWindowIsGeneral(constraint)) {
                // Model and prefix caps never paint the whole account or its bar as spent.
                if (spent || fact.unknown) {
                    const label = constraint.label || constraint.id || 'Model limit';
                    scopedSpent.push(`${label} ${spent ? 'spent' : 'availability not proven'}`);
                }
                continue;
            }
            if (spent && !exhausted) {
                exhausted = true;
                exhaustedResetsAt = fact.resetsAt;
            }
            unknown ||= fact.unknown;
            if (typeof used !== 'number' || !Number.isFinite(used)) continue;
            if (!worst || used > worst.used) {
                worst = { used, resetsAt: fact.unknown ? ''
                    : String(constraint.resets_at || constraint.cooldown_until || '') };
            }
        }
    }
    const note = [...new Set(scopedSpent)].join(', ');
    exhausted ||= undatedBlock;
    const resetsAt = undatedBlock ? datedQuotaBlock(own.filter(row => row.subject?.credential_route === 'vendor_native'), nowMs)?.resets_at || ''
        : (exhaustedResetsAt || worst?.resetsAt || '');
    const resets = humanizeResetAt(resetsAt, nowMs);
    const percent = worst ? `${Math.min(100, Math.round(worst.used * 100))}% used` : '';
    let base = '';
    if (denied && !resetsAt) base = [percent, INCLUDED_USAGE_DENIED].filter(Boolean).join(' · ');
    else if (exhausted) base = `Limit reached${resets ? ` · resets ${resets}` : ''}`;
    else if (worst) {
        base = `${percent}${resets ? ` · resets ${resets}` : ''}`;
        if (unknown) base += ' · availability not proven';
    }
    // Match typed gaps by the exact current subject only, as the windows are.
    // Claudexor suppresses snapshot-covered absences at
    // its response boundary; a contradictory future body stays visible here
    // rather than authorizing a stronger consumer-side interpretation.
    const absence = (Array.isArray(absences) ? absences : []).find((row) => {
            const subject = row?.subject;
            if (!subject || typeof subject !== 'object') return false;
            if (typeof subject.harness !== 'string') return false;
            if (subject.subject_id !== null && typeof subject.subject_id !== 'string') return false;
            return subject.harness === String(harnessId)
                && String(subject.subject_id || '') === String(subjectId);
        }) || null;
    const reason = typeof absence?.reason === 'string' ? absence.reason : '';
    const labels = {
        refresh_failed: 'Usage refresh failed',
        rate_limited: 'Usage check rate-limited',
        probe_skipped_rate_limited: 'Usage check paused after a rate limit',
        poll_paced: 'Usage check paced',
        not_logged_in: 'Usage unavailable · not signed in',
        auth_revoked: 'Usage unavailable · sign-in revoked',
    };
    const absenceLabel = reason ? (labels[reason] || 'Usage unavailable') : '';
    // Claudexor's absence detail is already redacted at the producer. Display
    // it as text only; it never chooses reason, tone, login action, or routing.
    const absenceDetail = reason && typeof absence?.detail === 'string'
        ? absence.detail.trim() : '';
    // Beside Google's refusal of the `account` the line is for (#793), a failed refresh quoting the sentence its row
    // already states keeps its label alone, and a sign-in rejection asked before that refusal (`refusalOutdates`)
    // is no sign-in claim now: the gap alone, its words dated under the account's resources.
    const said = String(account?.location_refusal || '');
    const repeated = reason === 'refresh_failed' && Boolean(said) && absenceDetail === said;
    const outdated = refusalOutdates(account, absence), detail = outdated || repeated ? '' : absenceDetail;
    const gap = outdated ? 'Usage unavailable' : [absenceLabel, detail].filter(Boolean).join(' · ');
    // `quoted`: the label ends in the engine's own words, which a surface shows as written (`quotedHtml`).
    const quoted = detail ? { quoted: detail } : {};
    if (!base && !note) return { label: gap || 'Usage unavailable', exhausted: false, resetsAt: '', tone: 'muted', ...quoted };
    return {
        exhausted,
        resetsAt,
        tone: exhausted ? 'warn' : 'muted',
        label: [base, note, gap].filter(Boolean).join(' · '),
        ...quoted,
    };
}

export async function promptProfileName({ dialogImpl = openConfirmDialog, family = '' } = {}) {
    // pywebview's WKWebView implements no window.prompt — it answers null
    // silently, so the old prompt()-based Add-account flow was a dead button on
    // the desktop app. The in-house input dialog asks instead, and it loops
    // until the typed name already IS its normalized form: a name that
    // normalization would change ("Work" → "work") is shown back, editable,
    // BEFORE any login starts — never rewritten silently — and a name nothing
    // slug-legal survives of ("Работа") re-asks with the engine's contract
    // spelled out instead of offering an illegal all-separator id.
    let initialValue = '';
    let bodyParams = { family: family || fmt('agent') };
    let body = 'Name for the additional {family} account (e.g. work, backup).'
        + ' Lowercase letters, digits, "-" and "_" — anything else becomes "-".';
    for (;;) {
        const answer = await dialogImpl({ title: 'Add account', body, bodyParams, input: true, initialValue });
        if (!answer?.confirmed) return '';
        const raw = String(answer.value || '').trim();
        const normalized = normalizeProfileName(raw);
        if (!raw) return '';  // a confirmed BLANK keeps meaning "never mind"
        if (!normalized) {
            // A typed name nothing slug-legal survives of (engine contract
            // ^[a-z0-9][a-z0-9_-]{0,63}$ — e.g. no ASCII alphanumerics at
            // all): re-ask with the contract spelled out instead of
            // abandoning the add or submitting a name the engine refuses.
            initialValue = '';
            bodyParams = { raw };
            body = '"{raw}" cannot become an account name. '
                + 'Enter a name that starts with a lowercase letter or digit — '
                + 'letters, digits, "-" and "_", at most 64 characters.';
            continue;
        }
        if (normalized === raw) return normalized;
        initialValue = normalized;
        bodyParams = { raw, normalized };
        body = '"{raw}" will be saved as "{normalized}" — edit the name or continue.';
    }
}

export function runtimeActionLabel(payload) {
    const state = String(payload?.daemon?.runtime?.state || '');
    if (state === 'error') return 'Fix & connect';
    if (state === 'missing') return 'Install & connect';
    if (state === 'update_available') return 'Update & connect';
    return 'Connect';
}

export function unreadFacets(payload) {
    // Which facets did NOT answer, in contract order. Empty means everything
    // this payload promises was actually read. Derived through the STORE's one
    // reader — a second parse of the `reads` block here is exactly the
    // two-readers-disagreeing bug the store was extracted to end.
    return STATUS_FACETS.filter((facet) => facetReadState(payload, facet) !== READ_OK);
}

export function daemonAnswered(payload) {
    // Did the daemon ANSWER? A disjunction whose halves prove different things.
    // An authenticated `running` is positive evidence on its own — the
    // handshake happened. Anything else is NOT evidence of silence: a PARTIAL
    // refusal (quota times out while the catalog and the account store land) is
    // reported as `daemon.state = 'unreachable'`, so a predicate written on the
    // literal `running` called a daemon dead while its own accounts were on
    // screen — it kept a failed wake's error standing over them and made
    // Refresh offer to start something already answering. There a facet's own
    // `ok` is the evidence. What the aggregate can never be is the NEGATIVE
    // answer.
    if (String(payload?.daemon?.state || '') === 'running') return true;
    return STATUS_FACETS.some((facet) => facetReadState(payload, facet) === READ_OK);
}

// Refresh updates resources while the daemon is alive. For a sleeping daemon,
// the same predicate gives both the button and its handler an explicit start.
export function refreshActionKind(payload) {
    return daemonAnswered(payload) ? 'refresh' : 'wake';
}

export function refreshActionLabel(payload) {
    return refreshActionKind(payload) === 'refresh'
        ? 'Refresh'
        : 'Check accounts (starts the agent daemon)';
}

const mib = (bytes) => (bytes / 2 ** 20).toFixed(1);
const capitalize = (text) => (text ? `${text.charAt(0).toUpperCase()}${text.slice(1)}` : text);

const RECOVERING = 'Claudexor is recovering after its start and takes no new work until it is ready. This page updates by itself.';
const IMPORT_FAILED = 'Claudexor could not move its saved data to a new format and takes no new work. Restart Claudexor, on a provider’s page under Subscriptions, tries again. If it fails again, look in daemon/claudexord.log in its home folder.';
const storeFault = (store) => store?.integrity === 'failed' || store?.flusher?.state === 'down';
// A stop from before a recovery that is no reason of it: the owner's Restart came after it, or it was a clean end of a
// serving engine, which was asked for (another process's Restart is recorded so).
const pastStop = (exit) => Boolean(exit.before_restart) || (exit.phase === 'serving' && exit.exit_code === 0);
// The recovery in one sentence. A slow one and a stuck one read alike here (the engine keeps most causes to its own log),
// so it advises neither for nor against a restart. Only an import that moves while nothing else is wrong (`calm`) asks to
// be left alone; a failed one is run again by the engine's next start.
function recoverySentence({ store }, calm) {
    const { phase, completedPartitions: done, totalPartitions: all, processedBytes: read, totalBytes: size } = store?.migration || {};
    if (phase === 'failed') return IMPORT_FAILED;
    if (!phase) return RECOVERING;
    const doing = phase === 'verifying' ? 'is checking the saved data it moved to a new format' : 'is moving its saved data to a new format after its start';
    const far = [done, all, read, size].every(Number.isFinite) ? ': {done} of {all} parts, {read} of {size} MiB' : '';
    return fmt(`Claudexor ${doing}${far}. It takes no new work until it is ready. ${calm ? 'No need to restart it; this' : 'This'} page updates by itself.`,
        { done, all, read: mib(read), size: mib(size) });
}
// A read the recovering engine refuses by its own code is that recovery, which the line says once; no other gap is.
const awaitsRecovery = (payload, reads, facet) => enginePhase(payload) === 'recovers'
    && reads[facet] === READ_FAILED && payload.facets?.[facet]?.error === 'daemon_recovery_only';

function facetGapNames(reads, facets) {
    // The unread facets a sentence may NAME, in the store's own subjects.
    // `indeterminate` is excluded on the store's rule — it is not a verdict
    // ABOUT a facet, so naming subjects under it would invent the per-facet
    // accusation the coarse state exists to avoid — and `unread` is just this
    // client's first read still in flight.
    const named = facets
        .filter((facet) => reads[facet] !== READ_INDETERMINATE && reads[facet] !== READ_UNREAD)
        .map((facet) => FACET_SUBJECT[facet] || facet);
    return joinSubjects(named);
}

export function daemonStatusLine(payload, { checking = false, reads = null } = {}) {
    return withEngineFacts(daemonBaseStatusLine(payload, { checking, reads }), payload);
}

// Engine observations ride on whichever line the banner finally shows; a refused
// account/quota facet never hides the separate process facts. What changes what the
// owner can do stays on the line (recovery admits no product work, its import
// progress, explicit store failures, a stop while not serving); measurements (home, heap,
// loop, store, jobs, caps) are the banner's Diagnostics, opened on demand.
function withEngineFacts(line, payload, { note = null, lost = false, programProblem = null } = {}) {
    if (!line) return line;
    const { visible, diagnostics, healthWarning, recovering } = engineFacts(payload);
    // A startup CA warning supplements the chosen status; it does not decide which read to report.
    const chosen = note ? faultOutranksReassurance(line, note) : line;
    const warns = healthWarning || Boolean(programProblem);
    const tone = warns && TONE_RANK[chosen.tone] < TONE_RANK.warn ? 'warn' : chosen.tone;
    const shown = visible.filter((fact) => !chosen.text.includes(fact));
    const known = new Set((chosen.facts || []).map(([label]) => label));
    // Serving, but with a fault beside it: the recovery's own sentence is written last, by what stands before it.
    const text = warns && chosen.text === 'Claudexor ready' ? 'Claudexor running' : chosen.text === RECOVERING ? '' : chosen.text;
    // A lost connection leaves the held phase unknown: nothing says that the engine still recovers.
    const recovery = recovering && !lost ? recoverySentence(payload.daemon, TONE_RANK[tone] < TONE_RANK.warn) : '';
    return { ...chosen, tone, text: [text, ...shown, programProblem ? MISSING_EXECUTABLE_NOTICE : '', recovery].filter(Boolean).join(' · '),
        facts: [...(programProblem ? missingExecutableFacts(programProblem) : []), ...(chosen.facts || []), ...diagnostics.filter(([label]) => !known.has(label))] };
}

function engineFacts(payload) {
    const daemon = payload?.daemon || {};
    // The engine's own state, not the line's tone: a refused quota read beside a serving engine is no stop.
    const recovering = enginePhase(payload) === 'recovers';
    const serving = daemon.state === 'running' && !recovering;
    const visible = [];
    const diagnostics = [];
    if (daemon.ownership_problem) return { visible, diagnostics };
    if (payload?.config_dir) diagnostics.push(['Home', String(payload.config_dir)]);
    // The same line serves the Accounts list, which has neither Diagnostics nor the Restart button: it names where both are.
    const caRefused = Boolean(daemon.extra_ca?.refused);
    if (caRefused) visible.push('Extra certificate bundle not used at startup. Diagnostics and Restart Claudexor are on provider pages under Subscriptions.');
    const certificates = extraCertificateDiagnostic(daemon.extra_ca);
    if (certificates) diagnostics.push(['Extra certificates', certificates]);
    const exit = daemon.last_exit;
    if (exit) {
        const cause = String(exit.classification || 'unclassified').replaceAll('_', ' ');
        const ending = exit.exit_signal != null ? ` (signal ${exit.exit_signal})`
            : exit.exit_code != null ? ` (exit code ${exit.exit_code})` : '';
        const phase = exit.phase === 'startup' ? ' during startup' : exit.phase ? ` while ${exit.phase}` : '';
        const seen = typeof exit.observed_at === 'string' && exit.observed_at.length >= 16
            ? `, seen ${exit.observed_at.slice(0, 16).replace('T', ' ')}${/(Z|[+-]00:?00)$/.test(exit.observed_at) ? ' UTC' : ''}` : '';
        const when = exit.engine_version || seen ? ` · engine ${exit.engine_version || 'unknown'}${seen}` : '';
        // A stop the serving engine has recovered from is history; else it is the reason, but for a past one.
        const stop = `${cause}${phase}${ending}${when}`;
        if (serving || (recovering && pastStop(exit))) diagnostics.push(['Last stop', stop]);
        else visible.push(`Last stop: ${stop}`);
    }
    const memory = daemon.memory;
    const measured = (value) => typeof value === 'number' && Number.isFinite(value) && value >= 0;
    const gib = (value) => (value / 2 ** 30).toFixed(1);
    if (memory && measured(memory.heapLimitBytes)) {
        diagnostics.push(['Heap', measured(memory.heapUsedBytes)
            ? `${gib(memory.heapUsedBytes)} of ${gib(memory.heapLimitBytes)} GiB; headroom ${gib(memory.heapLimitBytes - memory.heapUsedBytes)} GiB`
            : `limit ${gib(memory.heapLimitBytes)} GiB; use unknown`]);
    }
    const value = (number, unit = '') => measured(number) ? `${number}${unit}` : 'unknown';
    const loop = daemon.loop;
    if (loop) {
        const busy = measured(loop.utilization) && loop.utilization <= 1
            ? `${Math.round(loop.utilization * 100)}%` : 'unknown';
        diagnostics.push(['Loop', `p99 ${value(loop.delay?.p99Ms, ' ms')}, max ${value(loop.delay?.maxMs, ' ms')}, busy ${busy} (${value(loop.windowMs, ' ms')} window)`]);
    }
    const store = daemon.store;
    if (store) {
        // Only explicit engine verdicts, not thresholds or absent measurements, are exceptions to folding.
        if (store.integrity === 'failed') visible.push('Store integrity failed');
        if (store.flusher?.state === 'down') visible.push('Store flusher down');
        const wal = measured(store.wal_bytes) ? `${mib(store.wal_bytes)} MiB` : 'unknown';
        diagnostics.push(['Store', `integrity ${store.integrity || 'unknown'}, flusher ${store.flusher?.state || 'unknown'}, flush lag ${value(store.flush_lag_ms, ' ms')}, WAL ${wal}, obligations ${value(store.obligations_open)}`]);
        const migration = store.migration;
        if (migration) {
            const bytes = (number) => measured(number) ? mib(number) : '?';
            diagnostics.push(['Import', `${migration.phase || 'unknown'}, ${value(migration.completedPartitions)}/${value(migration.totalPartitions)} partitions, ${bytes(migration.processedBytes)}/${bytes(migration.totalBytes)} MiB${migration.currentPartition ? ` (${migration.currentPartition})` : ''}`]);
        }
    }
    const admission = daemon.admission;
    if (admission) diagnostics.push(['Jobs', `model ${value(admission.active?.model)} active / ${value(admission.queued?.model)} queued; other ${value(admission.active?.non_model)} active / ${value(admission.queued?.non_model)} queued`]);
    const caps = daemon.capacity;
    if (caps) {
        const cap = (key, sourceKey) => {
            const raw = caps[key];
            const limit = raw === 'unlimited' ? 'unlimited'
                : Number.isSafeInteger(raw) && raw > 0 ? String(raw) : 'unknown';
            const source = caps.sources?.[sourceKey];
            return `${limit} (${source && source !== 'unknown' ? source : 'source unknown'})`;
        };
        diagnostics.push(['Effective caps', `total ${cap('maxConcurrent', 'max_concurrent')}, model ${cap('maxConcurrentModelOperations', 'max_concurrent_model_operations')}, other ${cap('maxConcurrentNonModelJobs', 'max_concurrent_non_model_jobs')}`]);
    }
    // A recovery or its import by itself is calm; a failed import, or a stop nobody asked for, is a fault.
    return { visible, diagnostics, recovering, healthWarning: storeFault(store) || caRefused
        || (recovering && (store?.migration?.phase === 'failed' || Boolean(exit && !pastStop(exit)))) };
}

function daemonBaseStatusLine(payload, { checking = false, reads = null } = {}) {
    const daemon = payload?.daemon || {};
    const runtime = daemon.runtime || {};
    const runtimeState = String(runtime.state || '');
    const status = String(daemon.state || 'unknown');
    // Nothing read yet and a read in flight: SAY so, and say what it costs. The
    // daemon re-probes every agent CLI on each read, so first paint is tens of
    // seconds — and an unexplained silent panel reads as "broken", not as
    // "loading" (owner report, 2026-08-08).
    if (checking && !daemon.state) {
        return { tone: 'muted', text: 'Checking Claudexor… the first read probes each agent CLI and can take a minute or more.' };
    }
    if (daemon.ownership_problem) {
        return { tone: 'error', text: fmt('This daemon home is not managed from here: {problem}', { problem: daemon.ownership_problem }) };
    }
    // Check the facets before any runtime branch can return and hide a gap.
    // A malformed envelope fails one read without throwing, so the daemon can
    // still report `running`. Trusting that aggregate put "Claudexor ready"
    // in green above a row saying the accounts had not been checked.
    const facetReads = reads || readsFor(payload);
    const unread = STATUS_FACETS.filter((facet) => facetReads[facet] !== READ_OK);
    const gaps = unread.filter((facet) => !awaitsRecovery(payload, facetReads, facet));
    const gapNames = facetGapNames(facetReads, gaps);
    const unreadTail = gapNames ? ` ${capitalize(gapNames)} were not read.` : '';
    const failure = daemon.last_error ? `: ${daemon.last_error}` : '';  // the engine's own words, only ever a value of `fmt`
    // Below the release that served this data, the server's one sentence of where the engine stands (`engine_standing`)
    // replaces each local guess below of what a start does; a payload without it keeps those words.
    const standing = daemon.engine_standing || '';
    if (runtimeState === 'installing') {
        // The branch condition IS the phase: say "installing", not a hedge
        // that makes a minutes-long download read like a sub-second probe.
        return { tone: 'muted', text: `${claudexorPreparationLine(payload)}${unreadTail}` };
    }
    if (runtimeState === 'error') {
        const next = `${standing || 'Connect retries automatically.'}${unreadTail}`;
        return { tone: 'error', text: runtime.last_error ? fmt('Claudexor needs repair: {error}. {next}', { error: runtime.last_error, next: { own: next } }) : `Claudexor needs repair. ${next}` };
    }
    // The staged-update line asserts the current engine is still SERVING. Only
    // say that when this reading actually saw it serve; otherwise the facets
    // own the line and the staged update is a footnote — "Engine X keeps
    // running" was a positive claim about a daemon that, in that window,
    // answered nothing, printed over a button offering to START it.
    if (runtimeState === 'update_staged') {
        const target = runtime.staged_version || runtime.target_version || '?';
        if (!gaps.length) {
            const current = daemon.engine_version || runtime.version || '?';
            return { tone: 'warn', text: `Claudexor ${target} is ready and will activate after the daemon next restarts. Engine ${current} keeps running until then.` };
        }
        const gap = tx(gapNames ? `${capitalize(gapNames)} were not read` : 'The status answer did not complete');
        return { tone: 'warn', text: fmt('{gap}{failure}. Claudexor {version} is staged and activates after the daemon next restarts.', { gap, failure, version: target }) };
    }
    // A LOWER pin never activates: planned restarts keep the newer engine, and after it stops the older one may refuse
    // the data the newer one served. The server's sentence names both releases, so beside it the line names only the
    // engine it saw. The same facet gate decides whether the line may say what is serving.
    if (runtimeState === 'newer_serving') {
        const pinned = runtime.target_version || '?';
        const pins = `this Ouroboros version pins older Claudexor ${pinned}. After Quit, Restart Claudexor, Panic or an engine exit, ${pinned} may refuse data a newer engine served.`;
        if (!unread.length) {
            return { tone: 'warn', text: `Engine ${daemon.engine_version || '?'} keeps serving${standing ? `. ${standing}` : `; ${pins}`}` };
        }
        const gap = tx(gapNames ? `${capitalize(gapNames)} were not read` : 'The status answer did not complete');
        const pinNote = tx(`Last observed engine ${daemon.engine_version || '?'}. ${standing || capitalize(pins)}`);
        return { tone: 'warn', pinNote, text: gaps.length ? fmt('{gap}{failure}. {note}', { gap, failure, note: pinNote }) : pinNote };
    }
    if (status === 'running') {
        // A REAL refusal (a read that was made and did not land) demotes the
        // green line: "ready" would be an overclaim about the facets. A gap
        // that is merely `not_read` keeps the ready line — the daemon itself
        // is proven up, and the tab's banner note (the store's own sentence)
        // explains a read nobody made.
        const refused = gaps.filter((facet) =>
            facetReads[facet] === READ_FAILED || facetReads[facet] === READ_TRANSPORT);
        if (refused.length) {
            const names = tx(joinSubjects(refused.map((facet) => FACET_SUBJECT[facet] || facet)));
            const detail = [...new Set(refused.map((facet) => payload?.facets?.[facet]?.error).filter(Boolean))].join('; ');
            return { tone: 'warn', text: fmt('Claudexor is running, but {names} were not read{failure}. What those cover is unknown.', { names, failure: detail ? `: ${detail}` : failure }) };
        }
        const verdict = enginePhase(payload) === 'recovers'
            ? { tone: 'muted', explainsUnread: true, text: RECOVERING } : { tone: 'ok', text: 'Claudexor ready' };
        // The engine version is a quiet fact beside the verdict; its home is a diagnostic.
        return { ...verdict, version: `engine ${daemon.engine_version || '?'}` };
    }
    const version = runtime.version ? ` ${runtime.version}` : '';
    if (status === 'not_provisioned') {
        if (runtimeState === 'ready') {
            return { tone: 'muted', explainsUnread: true, text: `Claudexor${version} is ready. ${standing || 'Connect an account to start Ouroboros’s own agent daemon.'}` };
        }
        return { tone: 'muted', explainsUnread: true, text: standing || 'No accounts connected yet. Connect installs Claudexor and starts Ouroboros’s own agent daemon automatically.' };
    }
    if (enginePhase(payload) === 'silent' && status !== 'foreign_daemon' && !daemonAnswered(payload)) {
        // Still starting, or too busy to answer in time. Only a child of this process is known to be alive.
        const now = daemon.self_started ? 'is installed; the agent daemon is running but not answering yet' : 'is not answering';
        return { tone: 'muted', explainsUnread: true, text: `Claudexor${version} ${now}. ${standing || 'Ouroboros checks again by itself.'}` };
    }
    if (status === 'stale') {
        // An idle owned home and an observed crash share this liveness state.
        // daemonStatusLine appends any saved exit fact without changing tone;
        // the next explicit wake or delegated run still owns restart policy.
        return { tone: 'muted', explainsUnread: true, text: `Claudexor${version} is installed; the agent daemon is not running. ${standing || 'It starts automatically on the next login or delegated run.'}` };
    }
    if (status === 'foreign_daemon') {
        return { tone: 'warn', text: 'Another daemon answered on the stale port (not ours — left untouched). The next login restarts our own daemon on a fresh port.' };
    }
    if (daemonAnswered(payload) && gapNames) {
        // A PARTIAL refusal: the aggregate says `unreachable` because one read
        // died, but the others landed and their rows are on screen right now.
        // Announcing a dead daemon above accounts it just handed over is the
        // same false verdict as an unread store rendered empty. NAME the facets
        // that did not answer — "what is shown below was read" was itself an
        // overclaim when the accounts facet is the one that failed.
        return { tone: 'warn', text: fmt('{names} were not read{failure}. What those cover is unknown.', { names: { own: capitalize(gapNames) }, failure }) };
    }
    return { tone: 'error', text: fmt('Daemon {status}{failure}', { status: { own: status }, failure }) };
}

// The subscription families Ouroboros offers (the setup wizard's rows too), each
// standing before and without discovery: a first run has no daemon, and the first
// Connect provisions it (D30); discovery hides a family whose program is missing,
// and Connect installs that program first. Antigravity keeps no default account,
// so Connect asks for a name. Presentation only; the flow stays harness-agnostic.
export const BOOTSTRAP_HARNESSES = ['codex', 'claude', 'cursor', 'agy'];

export function bareRowStatusText(accountsRead, { accountsUnsupported = false } = {}) {
    // The verdict for a family with NO row. "no account connected" is a claim
    // about the ACCOUNT STORE, and it may only be made once that store was
    // actually read: an idle daemon is never asked, so the emptiness says
    // nothing (BIBLE P1 — a gap is not a zero). The Connect button stays in
    // every case but one: an engine whose account format this version no
    // longer reads, where no connection could be listed or confirmed.
    if (accountsUnsupported) return ACCOUNTS_UNSUPPORTED_STATUS;
    if (accountsRead === READ_OK) return 'No account connected';
    if (accountsRead === READ_UNREAD) return 'Checking…';
    if (accountsRead === READ_TRANSPORT) return 'Not checked: the status request did not complete';
    if (accountsRead === READ_FAILED) return 'Not checked: the daemon did not answer this read';
    // The coarse state: the answer did not complete, and it does not say which
    // read was the one that failed — so the row claims nothing beyond that.
    // Without this branch a legacy payload's global refusal fell through to
    // "never asked", which is the opposite of what happened.
    if (accountsRead === READ_INDETERMINATE) return 'Not checked: the status answer did not complete';
    // NOT READ says nobody asked; it does NOT say why. "the agent daemon is not
    // running" named a cause this row cannot see — a runtime awaiting repair, a
    // foreign daemon on the stale port and an ownership problem all arrive here
    // as the same unread facet, and the tab's ONE banner is the place that
    // explains which of them it is. So the row says only that it has not happened yet.
    return 'Not checked yet';
}

export function familyStatus(rows, { accountsRead = READ_OK, accountsUnsupported = false } = {}) {
    // Count logins independently of rotation: authentication and catalog
    // access do not establish a working main-chat transport or configured agent.
    if (!rows.length) return { tone: 'muted', label: bareRowStatusText(accountsRead, { accountsUnsupported }) };
    // …and the SAME provenance rule the rows obey. These rows are the retained
    // snapshot's memory when the accounts facet did not land, so a green
    // "Signed in" over them is the row badge's lie one level up — and the two
    // would contradict each other inside one card, the header claiming fresh
    // while the badge under it says last known.
    const known = accountsRead === READ_OK;
    const verdict = (tone, label) => (known
        ? { tone, label }
        : { tone: tone === 'error' ? 'error' : 'muted', label: `${label} — last known` });
    // "Need attention" obeys the same exclusion: a DISABLED account is the
    // owner's own removal from rotation, so its failed verification is not a
    // family-level alarm — rotation never takes it, and the row's own badge
    // still shows the error in place. Counting it here turned the header red
    // over an account the owner had already dealt with.
    const bad = rows.filter((row) => row.enabled !== false
        && verificationBadge(row).tone === 'error').length;
    if (bad) {
        return verdict('error', `${bad} of ${rows.length} need attention`);
    }
    // Enabled state is the structural owner choice. In particular, an engine
    // deliberately does not probe disabled rows and reports `not_run`; that
    // unknown verification must not hide the stronger fact that every account
    // has been excluded from rotation.
    const allDisabled = rows.every((row) => row.enabled === false);
    // Google refuses an account where it runs (#793) only after accepting its
    // sign-in: it counts as signed in, and in rotation it warns.
    const live = rows.filter((row) => row.location_refusal
        || String(row?.status?.verification || '') === 'passed').length;
    const away = rows.filter((row) => row.location_refusal && row.enabled !== false).length;
    if (allDisabled && !live) {
        return verdict('muted', `${rows.length} account${rows.length === 1 ? '' : 's'} · all disabled`);
    }
    if (!live) {
        const notRun = rows.some((row) => String(row?.status?.verification || '') === 'not_run');
        if (notRun) return verdict('muted', `${rows.length} account${rows.length === 1 ? '' : 's'} · not verified`);
        return verdict('muted', `${rows.length} account${rows.length === 1 ? '' : 's'} · not signed in`);
    }
    const label = live < rows.length ? `${live} of ${rows.length} signed in`
        : live === 1 ? 'Signed in' : `${live} accounts signed in`;
    const where = away ? ` · ${away} unavailable in this location` : '';
    const tone = allDisabled ? 'muted' : away ? 'warn' : 'ok';
    return verdict(tone, `${label}${where}${allDisabled ? ' · all disabled' : ''}`);
}

export function nextUpBadge(payload, harness, { accountsRead = READ_OK } = {}) {
    // The family header's "Next up" badge: who an unpinned run would take,
    // read through the store's ONE pool reader. '' = nothing to show — no
    // verdict in the payload, or an accounts read that did not land (a stale
    // routing claim dressed as current is the exact lie the facets exist to
    // stop). Every kind renders FAIL-SAFE: an unknown future kind becomes a
    // generic "unknown" state, never a crash and never a guess.
    if (accountsRead !== READ_OK) return '';
    const verdict = nextUpAccount(payload, harness);
    if (!verdict) return '';
    const kind = String(verdict.kind || '');
    if (kind === 'profile') {
        const id = String(verdict.profileId || '');
        return id ? fmt('Next up: {name}', { name: id }) : 'Next up: unknown';
    }
    if (kind === 'api_key_route') return 'Next up: API key (no subscription capacity)';
    if (kind === 'none') return '';
    return 'Next up: unknown';
}

/** Line 2 as facts, each whole on its line: the window (in the warning's hue when it is spent), the plan in the
 *  owner's words, who it is (`authored`: never translated), when it was last checked. Order is the owner's. Google's
 *  refusal of the account where it runs (#793) leads, in its own words, as a statement that may take lines of its own. */
export function accountMetaParts(row, payload, { quotaRead = READ_OK, nowMs = Date.now(), action = {} } = {}) {
    const parts = [{ text: row.location_refusal, statement: true }];
    // The one user-settable routing fact, stated where the rotation claim lives.
    if (row.enabled === false) parts.push({ text: 'Out of rotation' });
    const resources = resourceSummary(row, payload, { known: quotaRead === READ_OK, action });
    const quota = quotaSummary(payload?.quota || [], row.harness, row.profile_id,
        { quotaRead, nowMs, absences: payload?.quota_absences, availabilityScope: payload?.availability_scope, account: row });
    if (resourceReadGap(action)) parts.push({ text: resources });
    else parts.push({ text: quota.label, quoted: quota.quoted, tone: quota.exhausted ? 'warn' : '' }, { text: resources });
    const identity = row.identity || {};
    if (identity.plan) parts.push({ text: planLabel(identity.plan) });
    // The email is metadata only while it is not already the row's name.
    if (identity.email && String(identity.email) !== accountName(row)) parts.push({ text: String(identity.email), authored: true });
    const at = Date.parse(String(row?.status?.last_verified_at || ''));
    const age = Number.isFinite(at) ? formatRelativeAge(at, 'just now') : '';
    if (age) parts.push({ text: `checked ${age}` });
    return parts.filter((part) => part.text);
}

export function accountMetaLine(row, payload, options = {}) {
    return accountMetaParts(row, payload, options).map((part) => part.text).join(' · ');
}

export function accountGroups(payload, {
    accountsRead = READ_OK,
    catalogKnown = false,
    accountsUnsupported = false,
} = {}) {
    // One group per family, in a stable order: discovered families first (the
    // engine's own order), then any bootstrap family still missing, so a fresh
    // install shows a card for every bootstrap family, each one connectable.
    // An engine on the retired account model lists nothing, held rows included.
    const rows = accountsUnsupported ? [] : accountRows(payload);
    const order = [];
    for (const harness of payload?.harnesses || []) {
        const id = String(harness?.id || '');
        if (id && !order.includes(id)) order.push(id);
    }
    for (const row of rows) if (!order.includes(row.harness)) order.push(row.harness);
    for (const id of BOOTSTRAP_HARNESSES) if (!order.includes(id)) order.push(id);
    const unasked = awaitsRecovery(payload, { accounts: accountsRead }, FACET_ACCOUNTS) ? READ_NOT_READ : accountsRead;  // a family without rows
    return order.map((id) => {
        const own = rows.filter((row) => row.harness === id);
        return {
            harness: id,
            label: familyLabel(id, payload, { catalogKnown }),
            rows: own,
            status: familyStatus(own, { accountsRead: own.length ? accountsRead : unasked, accountsUnsupported }),
        };
    });
}

const familyAccountCommand = group => group.rows.length ? 'named' : 'default';

export function familyActionLabel(group, payload, missing = null, { rosterKnown = true } = {}) {
    // The card's OWN button, and the fix for "позиции кнопок нелогичные": the
    // add affordance lives in the family header instead of hanging off one
    // privileged row. An empty family connects its default CLI login first
    // (carrying the runtime's install/repair intent); once a family has any
    // account, the button adds a NAMED one — which is what makes the accounts
    // equivalent instead of one-default-plus-extras.
    //
    // DISCLOSED RESIDUAL (adversarial review, 2026-08-09): unlike `rowActionLabel`
    // this deliberately does NOT hand the label to a runtime that needs
    // installing or repairing. The button's own action is to ASK FOR A NAME and
    // then start a login — a header reading "Fix & connect" that opens a
    // name-the-account dialog would misdescribe what the click does, and
    // dropping the name step would remove the add intent this card exists for.
    // The repair is a PREREQUISITE, not the destination: the login card
    // performs it in the foreground and reports it there, and the tab's service
    // banner already names the fault above. A program read as absent (`missing`): Connect installs it first, so the
    // button names both steps; one the engine cannot install here promises no sign-in, whatever accounts the family
    // holds (they stay on the page): its program row says why and offers Check again.
    if (missing && !missing.installable) return '';
    if (familyAccountCommand(group) === 'named') return 'Add account';
    // The no-install withhold above stands on the program's own read whatever the roster says. The naming does not:
    // Install & connect claims a family read empty (unread accounts may hold one a first sign-in would duplicate),
    // so an unread roster keeps the runtime's own words instead.
    return missing && rosterKnown ? 'Install & connect' : runtimeActionLabel(payload);
}

export function rowActionLabel(row, payload) {
    // A runtime that needs installing, repairing or updating owns the label —
    // that work happens first whatever the row wants. Otherwise the row says
    // what it is really offering: an account that HAS a session signs in again,
    // one that does not simply signs in. ("Connect" belongs to a family with no
    // account yet, where it is the first step rather than a repeat.) Naming the
    // offer is not making it: `rowHtml` withholds sign-in where it changes nothing.
    return rowLoginAction(row, payload).label;
}

/**
 * The engine's explicit auth-probe-unknown state is not permission to start a
 * new login. `availability=unknown` + `verification=not_run` means that the
 * probe could not decide; only an explicit `unavailable`/`failed` verdict may
 * offer the sign-in action. Older engines omit `availability`, so they retain
 * the legacy behavior. The top-level Refresh action re-runs the status probe.
 */
export function loginStatusUnknown(row) {
    const status = row?.status || {};
    return String(status.availability || '') === 'unknown'
        && String(status.verification || '') === 'not_run';
}

export function rowLoginAction(row, payload) {
    const runtime = runtimeActionLabel(payload);
    if (runtime !== 'Connect') return { label: runtime, refresh: false };
    if (loginStatusUnknown(row)) {
        // Keep recovery available for every harness.  An unknown probe is not
        // proof of logout, but it also must not strand a profile whose next
        // status read may become a clean login verdict.  The click handler
        // below runs the shared Refresh path instead of starting OAuth.
        return { label: 'Check status', refresh: true };
    }
    return {
        label: String(row?.status?.verification || '') === 'passed'
            ? 'Sign in again' : 'Sign in',
        refresh: false,
    };
}

// "agents", "agents and limits", "agents, accounts and limits".
function joinSubjects(names) {
    const list = names.filter(Boolean);
    if (list.length <= 1) return list[0] || '';
    return `${list.slice(0, -1).join(', ')} and ${list[list.length - 1]}`;
}

const TONE_RANK = { ok: 0, muted: 0, warn: 1, error: 2 };

function faultOutranksReassurance(service, note) {
    // A muted gap does not replace a specific lifecycle fault. Store and CA
    // warnings are independent facts already appended by withEngineFacts.
    // Every settled non-running state — runtime `error`, `foreign_daemon`, an
    // ownership problem, a recorded daemon `last_error` — leaves all three
    // facets unread, so the benign note used to be the ONLY sentence the owner
    // saw while the row buttons beside it offered "Fix & connect". The whole
    // error/warn vocabulary daemonStatusLine already speaks was unreachable
    // there. A warn/error note (a refused read, a dead request) is itself a
    // report and keeps its place.
    // Precedence is by SPECIFICITY, not by tone. A muted service line can still
    // be the more informative sentence: on a first run "No accounts connected
    // yet. Connect installs Claudexor…" is exactly what the owner needs, and it
    // was unreachable while only warn/error could win — every stopped state
    // leaves all three facets unread, so the generic note always spoke instead.
    // The generic note explains nothing the service line does not; it is the
    // FALLBACK for when the service line has nothing concrete to say.
    if (note.tone === 'muted' && (service.tone === 'error' || service.tone === 'warn' || service.explainsUnread)) {
        return { tone: service.tone, text: service.text, ...(service.version ? { version: service.version } : {}) };
    }
    // A failed facet owns its diagnosis, not the separate lower-pin warning.
    return { tone: note.tone, text: service?.pinNote ? fmt('{note} {pin}', { note: { own: note.text }, pin: service.pinNote }) : note.text };
}

// The current program inspection's missing executable, said once for the tab: every family's
// reading depends on it, and the conditional recovery stays the owner's. "Last" is the honest
// tense: status carries no engine process identity, so a replacement made from another tab or
// phone is only noticed by this page's next inspection (opening the tab, Refresh, Check version).
const MISSING_EXECUTABLE_NOTICE = 'The executable reported by the last program inspection is no longer present. '
    + 'Versions below are last known. If the app was moved or replaced, Restart Claudexor in Accounts may help; '
    + 'it ends every run on the engine, and success is not guaranteed.';

function missingExecutableFacts({ context, code, message }) {
    const engine = [context.engineVersion, context.engineBuildSha].filter(Boolean).join(' · ');
    return [['Last program inspection', [absoluteTime(context.observedAt), `${code}: ${message}`].filter(Boolean).join(' · '), true],
        ...(engine ? [['Inspected by engine', engine, true]] : [])];
}

export function serviceBannerLine(store, { wakeError = '', wakeBusy = false, programProblem = null } = {}) {
    if (wakeBusy) {
        return { tone: 'muted', text: 'Starting the agent daemon…' };
    }
    // THE service banner: one place on the tab that explains a daemon/runtime
    // problem, replacing the scattering of "(not in discovery)" the owner
    // reported. Provenance is PER FACET, so this line never collapses three
    // independent reads into one verdict where the wire tells it apart: a
    // refused quota read leaves the catalogue and accounts authoritative and
    // says exactly that. The producer stamps `reads` on every answer
    // (`claudexor_accounts.py`), so this is the shape the line renders live;
    // the coarse all-indeterminate rendering remains only for a legacy payload
    // without the block.
    //
    // A WAKE ERROR leads outright: the owner PRESSED the button and it did not
    // work — silence there is the same class of dishonesty this banner exists
    // to remove (a typed 503 from a missing binary or foreign home, a 404 from
    // an older backend, a dead network). The rows and Connect stay put; the
    // error's LIFECYCLE is the panel's (it expires only when the daemon
    // provably answers — `daemonAnswered`, deliberately not the literal
    // `running`).
    if (wakeError) {
        return { tone: 'error', text: fmt('Could not start the agent daemon: {error}', { error: wakeError }) };
    }
    const reads = store.reads || {};
    const payload = store.snapshot || {};
    const facets = [FACET_CATALOG, FACET_ACCOUNTS, FACET_QUOTA];
    // An engine on the retired account model ANSWERED: its accounts are no read
    // gap, so they lead in the store's own sentence and never join another
    // facet's group (whose sentence would claim they could not be read).
    const unsupported = Boolean(store.accountsUnsupported);
    const bad = facets.filter((facet) => reads[facet] !== READ_OK
        && !(unsupported && facet === FACET_ACCOUNTS) && !awaitsRecovery(payload, reads, facet));
    // NOTHING READ YET is not a gap to report — it is the first read in flight,
    // and what the owner needs then is its COST: the daemon re-probes every
    // agent CLI, so first paint is tens of seconds and a silent panel reads as
    // broken rather than as loading (owner report, 2026-08-08). A bare
    // "Reading…" would have thrown that sentence away.
    if (!store.everSettled || (!bad.length && !unsupported)) {
        return withEngineFacts(daemonBaseStatusLine(payload, { checking: store.loading && !store.everSettled, reads }), payload, { programProblem });
    }
    // The service line asks the FACETS too (invariant: facets outrank both the
    // aggregate and the runtime branches), so when it wins below it already
    // names the unread facets and gates its own positive claims ("keeps
    // running", "ready") on a reading that actually saw them.
    const service = daemonBaseStatusLine(payload, { reads });
    // All three unread in the same way: ONE sentence about the service, from
    // the shared vocabulary, with the subject widened to the whole tab —
    // naming just the accounts would under-report a gap that also swallowed
    // the agent catalogue and the limits. A runtime fault outranks it.
    //
    // The sentence is asked of the STORE, never assembled here, because the
    // detail beside it is the store's to resolve: a transport error when the
    // request itself died, and otherwise — for a read that was made and did not
    // land — the daemon's OWN `last_error`. That string is the only explanation
    // an `unreachable` answer carries, and a banner that called the copy factory
    // directly printed "could not be read" and dropped it.
    const states = new Set(bad.map((facet) => reads[facet]));
    if (bad.length === 3 && states.size === 1) {
        return withEngineFacts(service, payload, { programProblem, lost: states.has(READ_TRANSPORT),
            note: store.unavailableNote(bad[0], { subject: 'agents, accounts and limits' }) });
    }
    const unsupportedNote = unsupported ? store.unavailableNote(FACET_ACCOUNTS) : null;
    // A PARTIAL gap: name EVERY facet that could not be read — one sentence per
    // distinct way they failed — and let the closing reassurance cover only the
    // facets that genuinely read. Reporting `bad[0]` alone and appending
    // "everything else was read normally" told the owner two of three failures
    // had landed fine; the backend stamps `reads` per facet on every answer,
    // which is exactly what makes a mixed verdict possible.
    const sentences = unsupportedNote ? [tx(unsupportedNote.text)] : [];
    let tone = unsupportedNote ? unsupportedNote.tone : 'muted';
    for (const readState of states) {
        const group = bad.filter((facet) => reads[facet] === readState);
        const subjects = group.map((facet) => FACET_SUBJECT[facet] || facet);
        // Any facet of the group answers for it — they share the read state,
        // and asking the store keeps the daemon's own reason attached.
        const note = store.unavailableNote(group[0], { subject: joinSubjects(subjects) });
        if (!note) continue;
        sentences.push(tx(note.text));
        if (TONE_RANK[note.tone] > TONE_RANK[tone]) tone = note.tone;
    }
    if (!sentences.length) return withEngineFacts(service, payload, { programProblem });
    const readOk = facets
        .filter((facet) => reads[facet] === READ_OK)
        .map((facet) => FACET_SUBJECT[facet] || facet);
    if (bad.length && readOk.length) sentences.push(tx(`Your ${joinSubjects(readOk)} were read normally.`));
    // The SAME precedence as the full-gap branch above — the two are one
    // decision, and fixing only one half of it is how this class survives. The
    // backend stamps `reads` per facet on every answer, so a mixed verdict is
    // an ordinary state — and a muted "some facets were never asked · the rest
    // read normally" must not swallow a runtime that needs repair.
    const [first, ...rest] = sentences;  // each said for itself: the line they make is no words of its own
    return withEngineFacts(service, payload, { programProblem, lost: states.has(READ_TRANSPORT),
        note: { tone, text: rest.length ? fmt('{first} {rest}', { first, rest: rest.join(' ') }) : first } });
}

export function removeAccountConfirmBody(name, family) {
    return fmt('The Claudexor binding for {family} account "{name}" will be removed. '
        + 'Vendor or OS credential storage may remain signed in and is not changed by '
        + 'Ouroboros; the deletion receipt says when it was retained. Reviewer rows '
        + 'and a Delegation pin pointing at this account stay visible and are shown as '
        + 'unavailable until you repoint them.', { family, name });
}

// A refused deletion stays an error, an unconfirmed one a notice (the store's removeAccount throws). Only a receipt whose
// disposition is vendor-owned, left unchanged and scoped to the OS user yields the
// retained-credential warning; any other receipt yields no notice.
export function vendorCredentialRetainedNotice(receipt, name, family) {
    const disposition = receipt?.vendorCredentialDisposition;
    if (!disposition || disposition.owner !== 'vendor'
        || disposition.state !== 'left_unchanged'
        || disposition.scope !== 'os_user') return '';
    return fmt('Removed "{name}" from {family}. Claudexor left vendor credential storage '
        + 'for this OS user unchanged; the vendor account may still be signed in outside Ouroboros.', { name, family });
}

// ---------------------------------------------------------------------------
// DOM section.
// ---------------------------------------------------------------------------

const state = {
    store: claudexorStatus,
    loginCard: null,
    resources: null,
    maintenance: null,
    disposers: [],
    removeError: '',
    removeNotice: '',
    initialized: false,
    // The owner asked to start the daemon and the wake refused. Rendered by the
    // service banner and expired ONLY when the daemon provably answers
    // (`daemonAnswered` over a fresh reading) — a 200 that reports the daemon
    // still down must NOT wipe the reason before the owner can read it, and a
    // daemon that came up on its own must not leave the error standing over
    // its accounts. The wake POST itself is the STORE's (single writer).
    wakeError: '',
    wakeBusy: false,
    restart: null, // the Restart Claudexor controller: its request in flight and the last outcome's note
    family: '',    // the provider whose page is mounted ('' lists every family)
    path: '',      // that page's Settings path: its showing is the owner's act that may activate the read
    mark: null,    // the page's lead mark for a row: `({ row, badge, quota }) => html`
    paintOverview: null, // the provider's own blocks above the list, inside the same reading-place capture
};

// One place clears the row-level notices: a new owner action supersedes the last one's wording.
const clearNotices = () => { state.removeError = ''; state.removeNotice = ''; state.restart?.clear(); };
// The provider's own name, as this page's store reads it.
const providerName = (harness) => familyLabel(harness, state.store.snapshot || {}, { catalogKnown: state.store.catalogKnown });

// The disclosure's quiet caret: the shared part, turned by the button's aria-expanded (ui.css .ui-caret).
const DISCLOSURE_CARET = '<span class="ui-caret settings-disclosure-caret" aria-hidden="true"></span>';

/** The tab's ONE service banner; rendered above every section. Its verdict sentence
 *  leads; the engine version is a quiet fact beside it; the engine's measurements
 *  open under Diagnostics, which stays open (or closed) across every status refresh. */
export function renderAgentsServiceBanner() {
    return `<div class="agents-service">
        <div id="agents-service-banner" class="agents-service-banner settings-inline-status" data-tone="muted">Checking the agent service…</div>
        <span id="agents-service-version" class="agents-service-version" hidden></span>
        <button type="button" id="agents-service-diagnostics-toggle" class="settings-disclosure ui-hit-area" aria-expanded="false" aria-controls="agents-service-diagnostics" hidden>Diagnostics${DISCLOSURE_CARET}</button>
        <dl id="agents-service-diagnostics" class="agents-service-diagnostics" hidden></dl>
    </div>`;
}

// The banner's quiet version and Diagnostics, painted in place: the toggle keeps its focus and its
// open state, and a refresh rewrites only the values that changed.
function paintServiceDiagnostics(line) {
    const version = document.getElementById('agents-service-version');
    if (version) {
        writeText(version, line.version || '');
        version.hidden = !line.version;
    }
    const toggle = document.getElementById('agents-service-diagnostics-toggle');
    const list = document.getElementById('agents-service-diagnostics');
    if (!toggle || !list) return;
    const facts = line.facts || [];
    toggle.hidden = !facts.length;
    const rows = [...list.children];
    rows.forEach((row) => { if (!facts.some(([label]) => label === row.dataset.fact)) row.remove(); });
    facts.forEach(([label, value, raw], index) => {  // `raw`: the engine's own words, shown as written
        let row = [...list.children].find((node) => node.dataset.fact === label);
        if (!row) {
            row = document.createElement('div');
            row.dataset.fact = label;
            const term = document.createElement('dt');
            term.textContent = label;
            row.append(term, document.createElement('dd'));
            if (raw) row.lastElementChild.dataset.i18nAuthored = '';
        }
        writeText(row.lastElementChild, value);
        if (list.children[index] !== row) list.insertBefore(row, list.children[index] || null);
    });
    list.hidden = !facts.length || toggle.getAttribute('aria-expanded') !== 'true';
}

function bindServiceDiagnostics() {
    const toggle = document.getElementById('agents-service-diagnostics-toggle');
    if (!toggle?.addEventListener) return () => {};
    const onClick = () => {
        const open = toggle.getAttribute('aria-expanded') !== 'true';
        toggle.setAttribute('aria-expanded', String(open));
        const list = document.getElementById('agents-service-diagnostics');
        if (list) list.hidden = !open || !list.children.length;
    };
    toggle.addEventListener('click', onClick);
    return () => toggle.removeEventListener?.('click', onClick);
}

export function accountRowFacts(row, payload,
                                { accountsRead = READ_OK, quotaRead = READ_OK, nowMs = Date.now(), action = {} } = {}) {
    // Each projection is gated by ITS OWN facet: the identity claim is the ACCOUNTS read, the window is the
    // QUOTA read, and one lands while the other refuses (a refused read once left a stale verified badge and a
    // red window under a banner saying nothing could be listed). Line 1 is the account and its status, line 2 the
    // facts in human words: an unread window says "Limits not checked" rather than dressing a remembered
    // percentage as current, and it never paints the row, because exhaustion is a claim about RIGHT NOW.
    if (action.resourceRead) quotaRead = READ_OK;
    if (action.activity === 'refresh' && action.error) quotaRead = READ_FAILED;
    const metaParts = accountMetaParts(row, payload, { quotaRead, nowMs, action });
    const limitsRead = resourceReadGap(action) ? READ_FAILED : quotaRead;
    return {
        badge: verificationBadge(row, { known: accountsRead === READ_OK }),
        quota: quotaSummary(payload?.quota || [], row.harness, row.profile_id,
            { quotaRead: limitsRead, nowMs, absences: payload?.quota_absences, availabilityScope: payload?.availability_scope, account: row }),
        name: accountName(row), meta: metaParts.map((part) => part.text).join(' · '), metaParts, limitsRead,
    };
}

/** An account that needs its owner: in rotation, and its login was checked and did not pass (`known`: the accounts
 *  facet was really read; a remembered row claims nothing). */
export const needsSignIn = (row, known = true) => row.enabled !== false && verificationBadge(row, { known }).tone === 'error';

function rowHtml(row, payload, facets = {}) {
    const action = facets.store?.resourceAction?.(targetFor(row)) || {};
    const { badge, quota, name, metaParts, limitsRead } = accountRowFacts(row, payload, { ...facets, action });
    const loginAction = rowLoginAction(row, payload);
    const pending = facets.store?.profileAction?.(row.harness, row.profile_id);
    const on = pending?.busy ? pending.requestedEnabled : row.enabled !== false;
    // Row ACTIONS follow the engine's own routes: every named registry row has the PATCH Enabled
    // toggle (its place in rotation, at once) and DELETE Remove; the switch and More keep the row's
    // end at every width. Sign in stands on a line under the words while the account is not signed
    // in; the rare (Sign in again, Remove) share that line with More, whose panel holds resources.
    // A verified login is the quiet case: the first line counts them, and a row speaks of trouble.
    const rare = String(row?.status?.verification || '') === 'passed';
    // The engine cannot install a program a current read finds absent: the family promises no new
    // sign-in (§7); Check status, the toggle, Remove and a job already running keep their controls.
    // Nor does a sign-in change Google's refusal of an account where it runs (#793), even last known.
    const withheld = (Boolean(facets.missing) && !facets.missing.installable && !loginAction.refresh)
        || Boolean(row.location_refusal);
    const login = withheld ? '' : `<button type="button" class="btn btn-default btn-sm" data-login-command="${loginAction.refresh ? 'refresh' : 'login'}" data-harness-login${rare ? ' data-rare' : ''}>${escapeHtml(loginAction.label)}</button>`;
    return `
        <div class="ui-row harness-account-row${quota.exhausted ? ' harness-exhausted' : ''}" data-harness="${escapeHtml(row.harness)}" data-profile="${escapeHtml(row.profile_id)}" data-kind="${escapeHtml(row.kind)}"${on && badge.tone === 'error' ? ' data-tone="warn"' : ''}>
            <span class="harness-account-mark" aria-hidden="true">${facets.mark?.({ row, badge, quota, limitsRead }) || ''}</span>
            <div class="harness-account-main">
                <strong data-i18n-authored>${escapeHtml(name)}</strong>
                ${badge.tone === 'ok' ? '' : `<span class="ui-status" data-tone="${badge.tone}">${escapeHtml(badge.label)}</span>`}
            </div>
            <div class="harness-account-meta muted">${metaParts.map((part) => `<span class="meta-fact"${part.tone ? ` data-tone="${part.tone}"` : ''}${part.statement ? ' data-statement' : ''}${part.authored ? ' data-i18n-authored' : ''}>${quotedHtml(part.text, part.quoted)}</span>`).join('')}${capabilityMarkup(row, payload)}</div>
            <div class="harness-account-actions">
                <label class="ui-switch"><input type="checkbox" role="switch" data-harness-toggle data-enabled="${on ? '1' : '0'}" aria-checked="${on}" aria-label="${escapeHtml(fmt('Use {name} in rotation', { name }))}"${on ? ' checked' : ''}${pending?.busy ? ' disabled aria-busy="true"' : ''}><span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label>
                <button type="button" class="settings-disclosure ui-hit-area" data-resources aria-expanded="false" aria-controls="${escapeHtml(resourcePanelId(row))}">More${DISCLOSURE_CARET}</button>
            </div>
            <div class="harness-account-extra">${login}<button type="button" class="btn btn-danger btn-sm" data-harness-remove data-rare>Remove</button></div>
        </div>
    `;
}

export function harnessFamilyMarkup(group, payload, facets) {
    // An empty family is a ONE-LINE card: the header already carries the verdict
    // (familyStatus falls through to it), and printing the same sentence again
    // in the body just made the card twice as tall to say nothing new.
    const known = (facets?.accountsRead ?? READ_OK) === READ_OK;
    const body = [...group.rows].sort((a, b) => Number(needsSignIn(b, known)) - Number(needsSignIn(a, known)))
        .map((row) => rowHtml(row, payload, facets)).join('');
    const nextUp = nextUpBadge(payload, group.harness, { accountsRead: facets?.accountsRead ?? READ_OK });
    // The account facts stay the accounts'; a missing program words the button (or withholds it: its card says why).
    // The program's read decides the withhold on its own: an unread roster never turns a known-absent, un-installable
    // program into a connectable one. Only the Install & connect naming waits for a roster read empty.
    const action = group.maintenanceOnly || facets?.accountsUnsupported ? ''
        : familyActionLabel(group, payload, facets?.missing, { rosterKnown: known });
    return `
        <section class="agent-family-card" data-family="${escapeHtml(group.harness)}">
            <div class="ui-card settings-card agent-family-program" data-family-maintenance="${escapeHtml(group.harness)}"></div>
            <div class="ui-card settings-card agent-family-accounts"${group.maintenanceOnly ? ' hidden' : ''}>
                <div class="settings-card-head agent-family-head">
                    <h3 class="settings-card-title">Accounts</h3>
                    ${action ? `<button type="button" class="btn btn-default btn-sm" data-family-command="${familyAccountCommand(group)}" data-family-add>${escapeHtml(action)}</button>` : ''}
                </div>
                <p class="settings-card-lead agent-family-id">
                    ${group.maintenanceOnly ? '' : `<span class="ui-status" data-tone="${group.status.tone}">${escapeHtml(group.status.label)}</span>`}
                    ${nextUp ? `<span class="agent-family-next" data-next-up>${escapeHtml(nextUp)}</span>` : ''}
                </p>
                <div class="agent-family-login" data-family-login="${escapeHtml(group.harness)}"></div>
                <div class="agent-family-rows settings-rows">${body}</div>
            </div>
        </section>
    `;
}

function paintServiceBanner() {
    const banner = document.getElementById('agents-service-banner');
    if (!banner) return;
    const line = serviceBannerLine(state.store, {
        wakeError: state.wakeError,
        wakeBusy: state.wakeBusy,
        programProblem: state.maintenance?.inspectionProblem,
    });
    writeText(banner, line.text);
    banner.dataset.tone = line.tone;
    paintServiceDiagnostics(line);
}

function preservePage(update) {
    const host = document.getElementById('harness-accounts-groups');
    if (host && state.resources) state.resources.preserve(host, control => update(host, control));
    else update(host);
}

function renderRows() {
    preservePage(paintRows);
}

// The family's program as this page's current reads say: absent (harness_maintenance.js `currentMissing`), else null.
// A pending install of it stands as not installable: nothing on this page installs it a second time, also where a refused or shortened read proves no absence and no current read shows it installed.
const programMissing = (harness) => {
    const view = state.maintenance?.view(harness);
    const missing = currentMissing(view);
    const pending = Boolean(view?.request || maintenanceOperationPending(view?.operation || view?.entry?.operation));
    if (!pending || (view?.entry?.selection?.path && view.listed !== false && !view.inspectionError && !view.inventoryError)) return missing;
    return missing ? { ...missing, installable: false, pending: true } : { installable: false, failed: false, byHand: false, pending: true };
};

function paintRows(host, control) {
    // The wake error expires HERE, on the one condition that makes it moot: a
    // FRESH reading (store error retired) in which the daemon provably
    // answered. A refusal was only ever news while nothing answered; keeping
    // it over accounts the daemon just handed over would be the stale-error
    // twin of the stale-absence lie.
    if (state.wakeError && !state.store.error && daemonAnswered(state.store.snapshot)) {
        state.wakeError = '';
    }
    paintServiceBanner();
    // The Refresh button says what pressing it does (one predicate feeds the
    // label AND the click — see initHarnessAccounts), and while a wake is in
    // flight it says that instead of inviting a second one.
    const refreshEl = document.getElementById('btn-harness-refresh');
    if (refreshEl) {
        const resourceBusy = state.store.resourceAction?.(null).busy;
        writeText(refreshEl, state.wakeBusy
            ? 'Starting the agent daemon…'
            : resourceBusy ? 'Refreshing…' : refreshActionLabel(state.store.snapshot));
        refreshEl.disabled = Boolean(state.wakeBusy || resourceBusy);
    }
    state.restart?.paint(document.getElementById('btn-claudexor-restart'), state.store.snapshot, state.wakeBusy);
    if (!host) return;
    const errorBox = document.getElementById('harness-accounts-error');
    if (errorBox) {
        const text = state.removeError || state.removeNotice || state.restart?.note?.text || '';
        errorBox.hidden = !text;
        if (text && text === state.store.resourceAction?.(null).error) errorBox.dataset.i18nAuthored = ''; else delete errorBox.dataset.i18nAuthored;
        writeText(errorBox, text);
        errorBox.dataset.tone = state.removeError ? 'error' : state.removeNotice ? 'warn' : state.restart?.note?.tone || 'warn';
    }
    const payload = state.store.snapshot || {};
    const marksNote = document.getElementById('harness-model-marks-note');
    if (marksNote) {
        const failedAt = capabilityMarksReadFailedAt(payload);
        marksNote.hidden = !failedAt;
        writeText(marksNote, failedAt
            ? `Temporary model marks could not be read \u00b7 checked ${formatRelativeAge(Date.parse(failedAt), 'just now')}` : '');
    }
    const accountsRead = state.store.facet(FACET_ACCOUNTS);
    const quotaRead = state.store.facet(FACET_QUOTA);
    const accountsUnsupported = Boolean(state.store.accountsUnsupported);
    state.paintOverview?.(payload, { accountsRead, quotaRead, accountsUnsupported,
        limitsReadOf: (row) => accountRowFacts(row, payload, { quotaRead, action: state.store.resourceAction?.(targetFor(row)) }).limitsRead });
    const groups = accountGroups(payload, {
        accountsRead,
        catalogKnown: state.store.catalogKnown,
        accountsUnsupported,
    });
    for (const harness of state.maintenance?.harnesses || []) {
        if (!groups.some((group) => group.harness === harness)) groups.push({
            harness, label: familyLabel(harness, payload, { catalogKnown: state.store.catalogKnown }),
            rows: [], maintenanceOnly: true,
        });
    }
    paintAccountFamilies(host, groups.filter((group) => !state.family || group.harness === state.family)
        .map((group) => harnessFamilyMarkup(group, payload, { accountsRead, quotaRead, store: state.store,
            accountsUnsupported, mark: state.mark, missing: programMissing(group.harness) })).join(''), control);
    state.resources?.mount(host, accountsUnsupported ? [] : accountRows(payload), payload, quotaRead, state.restart?.busy);
    host.querySelectorAll('[data-harness-login]').forEach((button) => {
        const command = button.dataset.loginCommand;
        bindAccountAction(button, command, () => {
            if (!state.initialized) return;
            const { harness, profile } = button.closest('[data-harness]').dataset;
            if (command === 'refresh') state.store.refresh();
            else startLogin(harness, profile);
        });
    });
    host.querySelectorAll('[data-harness-remove]').forEach((button) => {
        button.onclick = () => {
            const row = button.closest('[data-harness]');
            confirmRemoveAccount(row?.dataset.harness, row?.dataset.profile);
        };
    });
    host.querySelectorAll('[data-harness-toggle]').forEach((button) => {
        const enabled = button.dataset.enabled === '0';
        bindAccountAction(button, button.disabled ? 'busy' : enabled, () => {
            if (!state.initialized || button.disabled) return;
            const row = button.closest('[data-harness]');
            Object.assign(button, { disabled: true }).setAttribute?.('aria-busy', 'true');
            toggleAccountEnabled(row?.dataset.harness, row?.dataset.profile, enabled);
        }, button.closest('label'));
    });
    host.querySelectorAll('[data-family-add]').forEach((button) => {
        const command = button.dataset.familyCommand;
        bindAccountAction(button, command, async () => {
            if (!state.initialized) return;
            const harness = button.closest('[data-family]')?.dataset.family;
            if (command === 'default') { startLogin(harness, ''); return; }
            const profile = await promptProfileName({ family: providerName(harness) });
            if (profile) startLogin(harness, profile, { add: true });
        });
    });
    state.loginCard?.render();
    state.maintenance?.render();
}

// A host reason that is already a sentence keeps one stop when a row result quotes it.
const reasonOf = (error) => String(error?.message || error).replace(/\.+$/, '');
// A row result names the account as its row does, taken before the write (a removed row is gone after it).
const rowName = (store, harness, profileId) => {
    const row = accountRows(store.snapshot).find((candidate) =>
        candidate.harness === harness && candidate.profile_id === profileId);
    return row ? accountName(row) : profileId;
};

async function toggleAccountEnabled(harness, profileId, enabled) {
    // No confirm dialog: the toggle is reversible in one click and destroys
    // nothing (the login material stays). Failures ride the same inline error
    // box as removal, and the fresh read repaints the row from engine truth.
    if (!harness || !profileId) return;
    const name = rowName(state.store, harness, profileId);
    clearNotices();
    try {
        const receipt = await state.store.setEnabled(harness, profileId, enabled);
        const action = state.store.profileAction(harness, profileId);
        if (!receipt && action.refused) throw new Error(action.error);
        // A lost answer is no refusal: the change may be saved, and the read after it repaints the switch.
        if (!receipt) state.removeNotice = fmt(enabled ? 'Enabling "{name}" is not confirmed{error}.' : 'Disabling "{name}" is not confirmed{error}.',
            { name, error: action.error ? `: ${reasonOf(action.error)}` : '' });
    } catch (error) {
        state.removeError = fmt(enabled ? 'Could not enable "{name}": {error}.' : 'Could not disable "{name}": {error}.', { name, error: reasonOf(error) });
    }
    renderRows();
}

/**
 * Complete destructive flow behind a row's Remove button. Injectable deps let
 * the node suite drive the production handler; confirm mode authorizes only on
 * its documented strict boolean `true`, never the input mode's object shape.
 */
export async function confirmRemoveAccount(harness, profileId, {
    dialogImpl = openConfirmDialog,
    store = state.store,
    // The engine owns the account record; the store orders its DELETE like the Enabled toggle.
    removeImpl = (target, profile) => store.removeAccount(target, profile),
    renderImpl = renderRows,
} = {}) {
    if (!harness || !profileId) return;
    const family = familyLabel(harness, store.snapshot || {}, {
        catalogKnown: store.catalogKnown,
    });
    const name = rowName(store, harness, profileId);
    const answer = await dialogImpl({
        title: 'Remove account',
        body: removeAccountConfirmBody(name, family),
        confirmLabel: 'Remove',
        danger: true,
    });
    if (answer !== true) return;
    clearNotices();
    let refused = false;
    try {
        const receipt = await removeImpl(harness, profileId);
        state.removeNotice = vendorCredentialRetainedNotice(receipt, name, family);
    } catch (error) {
        // Only a refusal proves the account is unchanged: a lost answer may follow a removal, and the read below shows it.
        refused = Boolean(error?.refused);
        if (refused) {
            state.removeError = fmt('Could not remove "{name}": {error}. The account is unchanged.', { name, error: reasonOf(error) });
        } else state.removeNotice = fmt('Removing "{name}" is not confirmed: {error}.', { name, error: reasonOf(error) });
    }
    // The result is said at once. A removal that happened, or may have, is read again without holding
    // the list; a refusal changed nothing to read (as for the Enabled switch).
    if (!refused) void store.refresh({ afterCurrent: true });
    renderImpl();
}

/**
 * OWNER action behind the Refresh button when the daemon is asleep: start it,
 * then take the fresh reading. The POST and the commit belong to the STORE
 * (single writer — `store.wake()` serializes against the poll in both orders);
 * what lives here is the error's LIFECYCLE: shown only while it still matters
 * (a refusal is not news once the daemon answers — an ordinary poll can commit
 * a live reading while the wake is in flight), and expired only by a daemon
 * that provably answered (see renderRows).
 */
export async function wakeDaemon() {
    if (state.wakeBusy) return;
    state.wakeBusy = true;
    state.wakeError = '';
    renderRows();
    let result;
    try {
        result = await state.store.wake();
    } finally {
        state.wakeBusy = false;
    }
    if (!result?.ok) {
        state.wakeError = result?.recovering || daemonAnswered(state.store.snapshot)
            ? ''
            : String(result?.error || 'request failed');
    }
    renderRows();
    void state.maintenance?.refresh({ fresh: true });
}

// Harness ids are conservative tokens; escape defensively for the attribute
// selector without depending on the browser-only CSS.escape (node tests).
function familyLoginSelector(harness) {
    return `[data-family-login="${String(harness).replace(/["\\]/g, '\\$&')}"]`;
}

// The surface of the sign-in that is open. A requested family does not own it
// until the controller releases the old job and makes the new one active.
function loginHost(harness) {
    return (harness && document.querySelector?.(familyLoginSelector(harness)))
        || document.getElementById('harness-login-card');
}

function ensureLoginCard() {
    if (state.loginCard && !state.loginCard.disposed) return state.loginCard;
    // `detach()` permanently fences one controller. Explicit Connect after a
    // destroy/re-init must therefore build a fresh controller instead of
    // reusing a cached disposed object whose start() correctly does nothing.
    let paintedHost;
    const card = createLoginCardController({
        host: () => {
            const host = loginHost(card.active?.harness);
            if (paintedHost && paintedHost !== host) paintedHost.replaceChildren();
            return (paintedHost = host);
        },
        store: state.store,
        // The Settings face is the FULL card: paste-code entry, engine detail, the collapsed Advanced terminal fallback, Close.
        mode: 'full',
        preservePlace: preservePage,
        reveal: () => state.resources?.command(),
        // The sign-in installs a program read as absent first, and each answer reads that program again;
        // the open sign-in stays as it is. A program the engine cannot install withholds the sign-in
        // outright — the rows' own decision, asked at every start and submit, a name face included.
        installing: (harness) => (programMissing(harness)?.installable ? providerName(harness) : ''),
        signInWithheld: (harness) => {
            const missing = programMissing(harness);
            const name = providerName(harness);
            // An unresolved install is followed through ITS receipt, not a new sign-in that installs again: the sentence names that state, never an installer this page cannot currently see.
            if (missing?.pending) return fmt('An installation for {family} is unresolved. Check its result in the program row above.', { family: name });
            return missing && !missing.installable ? fmt('{family} is not installed where Claudexor runs and cannot be installed here.', { family: name }) : '';
        },
        onAnswer: (harness) => {
            const view = state.maintenance?.view(harness);  // not read installed now: the sign-in may have installed it
            if (view && !(view.entry?.selection?.path && !view.inspectionError && !view.inventoryError)) void state.maintenance.refresh({ harness, fresh: true });
        },
        onSettled: () => renderRows(),
    });
    return (state.loginCard = card);
}

/**
 * Start (or restart) a login for one account row: `profile` names the saved account it signs in ('' the family's
 * default sign-in); `add` marks the name the Add-account dialog has just taken, which no roster lists yet. Exported
 * because the account rows, the Add-account dialog and the browser smoke tests all drive it.
 */
export async function startLogin(harness, profile, { add = false } = {}) {
    if (!harness || !state.initialized) return;
    // One press-time reveal for the opening card or the first later answer if the opening could not be shown.
    const card = ensureLoginCard();
    await (add ? card.addAccount : card.start)(harness, profile, '', state.resources?.command());
}

/** A list head's press (settings_accounts.js) on this family's page: `install` is the program row's Install (it stays an
 *  install, whatever the page has read since), `connect` the ordinary Connect, which installs a missing program first.
 *  False when no page of that family stands. */
export function familyAction(harness, action) {
    if (!state.initialized || state.family !== harness) return false;
    if (action === 'install') void state.maintenance?.act(harness, 'install');
    else void startLogin(harness, '');
    return true;
}

/** Read the shared status once for passive consumers and first paint. */
export function refreshHarnessStatus() {
    void state.maintenance?.refresh({ fresh: true });
    return state.store.refresh();
}

/**
 * Opening a provider's page is an explicit owner action. Refresh first so an old live
 * snapshot cannot hide a daemon reaped by a server restart; only the exact
 * already-provisioned idle state is then restarted. First-time installation,
 * foreign ownership and repair remain behind Connect.
 */
async function refreshHarnessStatusOnActivation() {
    state.resources?.activate();
    // The showing inspects the programs at once: their rows never wait for slow discovery.
    const inspected = state.maintenance?.refresh({ fresh: true, checkLatest: true });
    const lifecycle = state.store.snapshot?.daemon?.state;
    // The passive paint and the owner's ONE lifecycle read start together; the read joins one in
    // flight. A recent `running` or an earlier failed read is no evidence for or against a wake.
    void state.store.observe?.();
    const snapshot = await state.store.refresh({ afterCurrent: lifecycle === 'stale' });
    // The store deliberately retains the last answer after a failed GET so
    // the panel can keep useful context.  That retained snapshot is not fresh
    // evidence for an owner-triggered write: a transient outage must never
    // turn yesterday's `stale + ready` into a wake request.
    if (state.store.error) return undefined;
    const daemon = snapshot?.daemon || {};
    if (String(daemon.state || '') === 'stale'
        && String(daemon.runtime?.state || '') === 'ready'
        && !daemon.ownership_problem) {
        await wakeDaemon();
        // A stopped engine could not answer that inspection; the one just started can.
        if (!(await inspected)) return state.maintenance?.refresh({ fresh: true, checkLatest: true });
    }
    return undefined;
}

/**
 * Mount the section. The exported destroy seam is an honest local detach, so
 * remount never waits on or invents daemon release proof.
 */
export async function initHarnessAccounts({ store = claudexorStatus, restartDeps = {}, family = '', path = `accounts/${family}`, mark = null, paintOverview = null, onScreen } = {}) {
    destroyHarnessAccounts();
    Object.assign(state, { store, family, path, mark, paintOverview });
    state.resources = createAccountResourcesController({ store, onScreen });
    clearNotices();
    state.wakeError = '';
    state.wakeBusy = false;
    // Restart Claudexor (`claudexor_restart.js`): preview, the in-app confirmation, then the restart.
    state.restart = createRestartController({ store, render: renderRows,
        onStart: () => { state.removeError = state.removeNotice = ''; },
        onSettled: () => { void state.maintenance?.refresh({ fresh: true }); } });
    state.maintenance = createHarnessMaintenanceController({ store,
        host: () => document.getElementById('harness-accounts-groups'),
        onInventory: renderRows,
        // A local request or receipt can change retry eligibility without a new inventory. Paint only the card:
        // renderRows calls maintenance.render(), which itself notifies onChange.
        onChange: () => { if (state.loginCard?.active) state.loginCard.render(); },
        preservePlace: preservePage,
        onInspectionProblem: () => preservePage(paintServiceBanner),
        onSettled: refreshMaintenanceCatalogs,
        visible: () => !document.hidden
            && document.getElementById('harness-accounts-groups')?.offsetParent != null,
    });
    ensureLoginCard();
    state.disposers.push(bindServiceDiagnostics());
    document.getElementById('btn-harness-refresh')
        ?.addEventListener('click', () => {
            if (!state.initialized) return;
            // A sleeping daemon cannot be re-read into existence: there the
            // button is the owner's explicit start. Live, it refreshes account
            // resources, then re-reads status with the same store.
            return refreshActionKind(state.store.snapshot) === 'refresh'
                ? refreshAllAccounts()
                : wakeDaemon();
        });
    document.getElementById('btn-claudexor-restart')
        ?.addEventListener('click', () => (state.initialized ? state.restart?.run(restartDeps) : undefined));
    // The SHARED surface binding keeps the poll armed only while this page's rows are on screen (an inactive page or
    // a hidden Settings level is display:none, which `offsetParent` reports). Activation is this page's own: the shell
    // says which Settings page is shown, and only the showing of this provider's page is the owner's act that reads
    // (and may start an idle daemon); the home and the list of providers never do.
    state.disposers.push(bindStatusSurface(state.store, {
        listener: () => {
            renderRows();
            state.maintenance?.poll();
        },
        elementId: 'harness-accounts-groups',
        activationEvents: [],
    }));
    const onShown = (event) => (event?.detail?.path === state.path ? refreshHarnessStatusOnActivation() : undefined);
    globalThis.window?.addEventListener?.('ouro:settings-page-shown', onShown);
    state.disposers.push(() => globalThis.window?.removeEventListener?.('ouro:settings-page-shown', onShown));
    // A window that stayed visible while another client changed its consent reports no visibility change. Its
    // return to focus asks an open Codex panel to read consent again (a passive GET; no provider refresh).
    const onFocus = () => { if (!document.hidden) state.resources?.activate(); };
    globalThis.window?.addEventListener?.('focus', onFocus);
    state.disposers.push(() => globalThis.window?.removeEventListener?.('focus', onFocus));
    state.initialized = true;
    // The first read must not wait for the poll interval: init runs while the
    // page may not be visible yet, and the panel would sit on "Checking
    // daemon…" until the first tick (#125).
    if (state.store.lazyRefresh) void state.store.lazyRefresh();
    else void state.store.refresh();
    renderRows();
    return true;
}

async function refreshAllAccounts() {
    // The owner's Refresh renews every duty at once, none waiting for another:
    // programs, full status (lifecycle/catalog) and the providers below.
    void state.maintenance?.refresh({ fresh: true });
    if (!state.store.refreshResources) return state.store.refresh();
    void state.store.refresh({ afterCurrent: true });
    if (state.store.resourceAction(null).busy) return;
    // A new owner action ends the line about an earlier row request; that request's outcome stays unknown.
    clearNotices();
    const result = await state.store.refreshResources();
    if (!result) state.removeError = state.store.resourceAction(null).error || 'Account refresh did not complete';
    else if (!result.recovering) void (state.store.observe?.({ afterCurrent: true }) || state.store.refresh());
    renderRows();
}

/**
 * Tear the exported Settings test/lifecycle seam down synchronously. This is a
 * local detach only: zero create/cancel/reconcile requests and no claim that a
 * daemon-owned process stopped. Production Settings remains mounted across
 * ordinary SPA navigation and never calls this as a leave hook.
 */
export function destroyHarnessAccounts() {
    for (const dispose of state.disposers.splice(0)) {
        try { dispose(); } catch (err) { /* a broken disposer must not block the rest */ }
    }
    state.initialized = false;
    state.paintOverview = null;
    state.resources?.dispose();
    state.resources = null;
    state.maintenance?.dispose();
    state.maintenance = null;
    const card = state.loginCard;
    if (!card) return true;
    card.detach();
    state.loginCard = null;
    return true;
}
