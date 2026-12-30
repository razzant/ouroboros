// ONE client-side store over `GET /api/claudexor/status` (phase 2 seam).
//
// Three surfaces used to read this endpoint independently — the Harness
// Accounts panel polled it every 5s, the review-lanes panel fetched it once per
// settings load, Subagents fetched it once more — so the app held three
// copies of the same truth, three failure handlings, and three staleness
// clocks. Worse, each of them mapped "we could not ask" onto the SAME empty
// answer the daemon gives when it is simply not running, so a stopped daemon
// decorated every saved reviewer row with "(not in discovery)" and explained
// nothing (owner report, 2026-08-08).
//
// PROVENANCE IS PER FACET, never one global verdict. `/api/claudexor/status`
// fans out to independent daemon reads — the harness CATALOG, the credential
// ACCOUNTS, the QUOTA windows — and one of them can fail while its siblings
// land. Collapsing them into a single "the service is down" would mislabel
// rows just as surely as the bug this seam fixes, so every consumer asks about
// the facet it actually renders:
//   * `ok`        — this facet was read; its collection is AUTHORITATIVE
//                   (empty means empty).
//   * `not_read`  — never asked. The owned daemon starts lazily, so an idle
//                   machine answers with empty lists nobody may read as "no
//                   account connected" (BIBLE P1: a gap is not a zero).
//   * `failed`    — asked, and the answer did not arrive.
//   * `transport` — the REQUEST itself did not complete (fetch threw, non-2xx).
//                   A client-side fact about this view, never part of the wire
//                   payload; it outranks whatever the last payload said.
//   * `unread`    — this client has not read yet (store-side only; the pure
//                   `facetReadState` never answers it).
//   * `indeterminate` — the answer as a WHOLE did not complete, and which
//                   facets landed is unknowable from it. The coarse verdict of
//                   the legacy wire; never a per-facet claim (see below).
// Only `ok` licenses a row-level "(not in discovery)" claim.
//
// Wire contract: the backend stamps `payload.reads = {catalog, accounts,
// quota}`. A payload WITHOUT that block is read legacy-style from the daemon
// state, so this store works unchanged on both wires and gains precision the
// day the field lands. Three rules keep the legacy path honest:
//   * A `reads` block that is PRESENT but not a valid stamp is a protocol
//     failure, never an excuse to fall back to the global verdict — a partial
//     `{catalog: ok}` used to make all three facets `ok`, which is the same
//     collapse in the other direction.
//   * `unreachable` is NOT `stopped`. The endpoint turns a refusal in ANY of
//     its fanned-out reads into one global `daemon.state = unreachable`, so
//     that state means «the status could not be read», never «the daemon is
//     not running».
//   * …and it is NOT a per-facet verdict either. Probed against the live
//     producer (`gateway/claudexor_accounts.py::_status_payload`): the catalog
//     and the accounts landed, only the quota probe refused, and the payload
//     carried BOTH successes beside `daemon.state = unreachable` and the
//     quota's error. Turning that one global refusal into three `failed`
//     facets made the accounts panel announce a failed ACCOUNT read WITH THE
//     QUOTA ERROR, and the reviewer rows a failed AGENT read — two reads that
//     had in fact succeeded. So a legacy global refusal answers ONE coarse
//     `indeterminate` for every facet, and its sentence names no facet and no
//     facet-specific error. PER-FACET verdicts are legitimate only when a
//     valid `reads` stamp actually says which read failed.
//
// Polling is a held resource, not a background fact: the store ticks only
// while it has subscribers, the page is visible, and either some subscriber
// says its surface is on screen or a caller holds it open (a live login job).
// A tick (DEFAULT_POLL_MS, 5 s) reads the passive roster/quota view; full status
// follows every `discoveryMs` (120 s), on each tick of a held login, and once when
// the two disagree on whether the engine serves (a start, its recovery's end, a stop or crash).
// Everything acquired — the timer and the visibilitychange listener — is
// released by `dispose()` (DEVELOPMENT.md «UI resources carry a disposer»).
//
// Pure helpers up top are node-tested without a DOM.

import { apiFetch, createAccountReset, getAccountReset, refreshAccountResources, withinRequestLifetime } from './api_client.js';
import { harnessPresentation } from './harness_presentation.js';
import { createObservationReads, isSubscriptionKind, lifecycleVerdict, resourceCapabilitiesRead } from './claudexor_observation_reads.js';
import { fmt, tx } from './i18n.js';
import { isLeaving } from './layout.js';

export const STATUS_ENDPOINT = '/api/claudexor/status';
export const WAKE_ENDPOINT = '/api/claudexor/wake';
export const RESTART_ENDPOINT = '/api/claudexor/restart';
/** A typed refusal stopped nothing; any other answer to a restart, or none, may hide one that ran. */
export const restartRefused = (httpStatus, answer) => Boolean(answer?.error) && (httpStatus === 400
    || ([409, 503].includes(httpStatus) && typeof answer.code === 'string' && Boolean(answer.code)));
export const DEFAULT_POLL_MS = 5000;

// Full status may read the daemon's facets and then its model catalogs. Allow for both read rounds and the
// response body. Restart uses the same bound for its POST and body together. Expiry says nothing about the effect
// or whether the daemon is running. The passive view shares this bound across Settings and Costs › Subscriptions.
export const STATUS_READ_LIFETIME_MS = 150_000;

export const READ_OK = 'ok';
export const READ_NOT_READ = 'not_read';
export const READ_FAILED = 'failed';
export const READ_TRANSPORT = 'transport';
export const READ_UNREAD = 'unread';
export const READ_INDETERMINATE = 'indeterminate';

// The independent facets of one status payload. The login-capability manifest
// read is deliberately NOT one: its failure is absorbed (fail-open) rather
// than reported, so it has no verdict to carry.
export const FACET_CATALOG = 'catalog';
export const FACET_ACCOUNTS = 'accounts';
export const FACET_QUOTA = 'quota';
export const STATUS_FACETS = [FACET_CATALOG, FACET_ACCOUNTS, FACET_QUOTA];

export const accountTargetKey = (target) => JSON.stringify([target.harness, target.profile_id]);

/** Temporary account x model marks, only beside a successful account read; older engines have none. */
export function accountCapabilityMarks(payload, row) {
    if (payload?.reads?.accounts !== READ_OK) return [];
    const marks = payload?.profiles?.routing_evidence?.capabilities;
    return Array.isArray(marks) ? marks.filter(mark => mark?.harness_id === row.harness
        && mark.profile_id === row.profile_id && typeof mark.requested_model === 'string') : [];
}

/** When the marks could not be read, its time: ONE fact for the whole section, never "no marks". */
export function capabilityMarksReadFailedAt(payload) {
    const read = payload?.reads?.accounts === READ_OK ? payload?.profiles?.routing_evidence_read : null;
    return read?.state === READ_FAILED ? String(read.observed_at || '') : '';
}
const sameTarget = (a, b) => a?.harness === b?.harness && a?.profile_id === b?.profile_id;
const quotaTarget = (row) => ({ harness: row?.subject?.harness, profile_id: row?.subject?.subject_id });
const observationTime = values => Math.max(-Infinity, ...values.map(value => Date.parse(value || '')).filter(Number.isFinite));
const keepObservation = (held, incoming, onTie) => held > incoming || (onTie && held === incoming);

function mergeResourceFacet(held, incoming, onTie, financial) {
    if (!held) return incoming;
    if (!incoming) return held;
    const attempted = facet => observationTime([facet.observed_at, facet.last_attempt_at]);
    const cleared = facet => financial && facet.value === null && facet.freshness === 'unknown';
    // Old engines didn't date successful clears. Only their explicit clear reasons identify the probe
    // that saw the null; a later network error with no observed_at proves no new value.
    const observedAt = facet => facet.observed_at ?? (cleared(facet)
        && ['payer_unconfirmed', 'not_reported_for_confirmed_payer'].includes(facet.last_error) ? facet.last_attempt_at : null);
    const left = observationTime([observedAt(held)]), right = observationTime([observedAt(incoming)]);
    // Depletion can age a balance without a new provider observation or attempt. A cached
    // status or receipt with those same facts cannot make the old measurement fresh again.
    if (financial && left > -Infinity && left === right && held.source === incoming.source
        && held.last_attempt_at === incoming.last_attempt_at && !held.last_error && !incoming.last_error) {
        if (held.freshness === 'stale' && incoming.freshness === 'fresh') return held;
        if (incoming.freshness === 'stale' && held.freshness === 'fresh') return incoming;
    }
    const takeHeldAttempt = keepObservation(attempted(held), attempted(incoming), onTie);
    const takeHeldValue = left !== right ? left > right
        : left > -Infinity && cleared(held) !== cleared(incoming) ? cleared(held) : takeHeldAttempt;
    const value = takeHeldValue ? held : incoming;
    const attempt = takeHeldAttempt ? held : incoming;
    // Separate the date of the observation from the latest check, which might carry the
    // freshness of an altogether different value.
    return value === attempt ? value : { ...value, observed_at: observedAt(value),
        freshness: cleared(value) ? 'unknown' : attempt.freshness,
        last_attempt_at: attempt.last_attempt_at, last_error: attempt.last_error };
}

function mergeResourceRow(held, incoming, onTie = false) {
    if (!held || !incoming || held === incoming) return incoming;
    const merged = { ...incoming };
    for (const name of ['balances', 'spending', 'resets', 'diagnostics']) {
        const facet = mergeResourceFacet(held[name], incoming[name], onTie, name !== 'diagnostics');
        if (facet !== undefined) merged[name] = facet;
    }
    return Object.keys(merged).filter(name => name !== 'target')
        .every(name => merged[name] === held[name]) ? held : merged;
}

// Defined with the merge that orders resources by it; the surfaces keep this one import path.
export { resourceCapabilitiesRead };

export function resetRecoverable(action) {
    return Boolean(action?.request && (!action.receipt || action.receipt.state === 'running'
        || ['pending', 'unknown', 'already_used'].includes(action.receipt.outcome)));
}

const retainResetRequest = entry => resetRecoverable(entry) || (entry.request && !entry.refreshed
    && ['reset', 'already_redeemed'].includes(entry.receipt?.outcome) && entry.receipt.readback?.state !== 'fresh');
const resetReferences = action => [...(action.earlierRequests || []), action];
const resetReference = ({ request, key, receipt, refreshed }) => ({ request, key, refreshed,
    receipt: receipt ? { ...receipt, resources: null } : undefined });

function refreshReadsReset(envelope, action) {
    if (!action.request) return true;
    const receipt = action.receipt;
    if (!receipt || receipt.state !== 'completed') return false;
    const attempt = envelope.refresh_attempt;
    // A joined attempt began before this request, possibly before the reset settled.
    if (attempt?.reused) return false;
    const boundary = observationTime([receipt.completed_at, receipt.readback?.attempted_at, receipt.created_at]);
    if (attempt && !(Date.parse(attempt.started_at) >= boundary)) return false;
    const target = action.request.target;
    const quotas = envelope.snapshots.filter(row => sameTarget(quotaTarget(row), target));
    const resets = envelope.resources?.find(row => sameTarget(row.target, target))?.resets;
    return quotas.length > 0 && quotas.every(row => row.freshness === 'fresh'
        && Date.parse(row.observed_at) >= boundary)
        && resets?.freshness === 'fresh' && Date.parse(resets.observed_at) >= boundary;
}

/** Receipts settle operations; their observations may predate the current display. */
export function mergeAccountResources(snapshot, envelope, target = null, { preferPreviousOnTie = false } = {}) {
    if (!snapshot || !Array.isArray(envelope?.snapshots) || !Array.isArray(envelope?.absences)) {
        throw new Error(tx('The account resource response could not be understood'));
    }
    if (!target) {
        // A full reply can replay an older attempt after an exact-account read.
        // Apply the same per-subject/per-facet clocks as receipt observations.
        const quotaRows = [...(snapshot.quota || []), ...(snapshot.quota_absences || []),
            ...envelope.snapshots, ...envelope.absences];
        const targets = new Map(quotaRows.map(row => [accountTargetKey(quotaTarget(row)), quotaTarget(row)]));
        for (const row of [...(snapshot.resources || []), ...(envelope.resources || [])]) {
            targets.set(accountTargetKey(row.target), row.target);
        }
        let merged = snapshot;
        for (const subject of targets.values()) {
            merged = mergeAccountResources(merged, envelope, subject, { preferPreviousOnTie });
        }
        const chosen = [...(merged.quota || []), ...(merged.quota_absences || [])];
        const held = [...(snapshot.quota || []), ...(snapshot.quota_absences || [])];
        const incoming = [...envelope.snapshots, ...envelope.absences];
        const allHeld = chosen.length && chosen.every(row => held.includes(row));
        const allNew = chosen.every(row => incoming.includes(row));
        const sameScope = snapshot.availability_scope && envelope.availability_scope
            && ['model', 'requestKind', 'basis'].every(key => Object.hasOwn(snapshot.availability_scope, key)
                && Object.hasOwn(envelope.availability_scope, key)
                && snapshot.availability_scope[key] === envelope.availability_scope[key]);
        const scope = allHeld ? snapshot.availability_scope
            : allNew || sameScope ? envelope.availability_scope : undefined;
        merged = { ...merged };
        if (scope === undefined) delete merged.availability_scope;
        else merged.availability_scope = scope;
        return merged;
    }
    const addressed = (rows, key) => (rows || []).filter(row => sameTarget(key(row), target));
    const merge = (held, incoming, key) => {
        const previous = addressed(held, key), next = addressed(incoming, key);
        if (previous.length === next.length && next.every((row, index) => row === previous[index])) return held || [];
        return [...(held || []).filter(row => !sameTarget(key(row), target)), ...next];
    };
    const quotaTime = (snapshots, absences) => observationTime(
        addressed([...(snapshots || []), ...(absences || [])], quotaTarget).map(row => row.observed_at));
    const keepQuota = target && keepObservation(quotaTime(snapshot.quota, snapshot.quota_absences),
        quotaTime(envelope.snapshots, envelope.absences), preferPreviousOnTie);
    let resources = envelope.resources;
    if (target && Array.isArray(resources)) {
        const held = addressed(snapshot.resources, row => row.target)[0];
        const incoming = addressed(resources, row => row.target)[0];
        if (incoming) resources = [mergeResourceRow(held, incoming, preferPreviousOnTie)];
        else if (held && preferPreviousOnTie) resources = [held];
    }
    const quota = merge(snapshot.quota, keepQuota ? snapshot.quota : envelope.snapshots, quotaTarget);
    const absences = merge(snapshot.quota_absences, keepQuota ? snapshot.quota_absences : envelope.absences, quotaTarget);
    const heldScope = snapshot.availability_scope, incomingScope = envelope.availability_scope;
    const sameScope = heldScope && incomingScope && ['model', 'requestKind', 'basis'].every(key =>
        Object.hasOwn(heldScope, key) && Object.hasOwn(incomingScope, key) && heldScope[key] === incomingScope[key]);
    const retainedQuota = target && quota === snapshot.quota && absences === snapshot.quota_absences;
    const mixedQuota = target && [...quota, ...absences].some(row => !sameTarget(quotaTarget(row), target));
    // Scope binds the quota value, never the refresh operation. A new echo
    // cannot certify retained siblings from another (or unproven) scope.
    const scope = retainedQuota ? heldScope : (!mixedQuota || sameScope ? incomingScope : undefined);
    const result = {
        ...snapshot,
        quota,
        quota_absences: absences,
        ...(Array.isArray(resources) ? { resources: merge(snapshot.resources, resources, row => row.target) } : {}),
    };
    if (scope === undefined) delete result.availability_scope;
    else result.availability_scope = scope;
    return result;
}

// ---------------------------------------------------------------------------
// Pure helpers.
// ---------------------------------------------------------------------------

// The states a PAYLOAD may stamp. `transport` and `unread` are client-side
// facts and are never accepted off the wire.
const WIRE_READ_STATES = new Set([READ_OK, READ_NOT_READ, READ_FAILED]);

// The daemon states that GENUINELY mean the daemon is not running — the only
// ones the «not running» sentence may be printed for, and the only non-running
// states that say anything per facet (nothing was asked, so no facet was read).
// Everything else that is not `running` (notably `unreachable`, which the
// endpoint also emits when a RUNNING daemon refused ONE of several fanned-out
// reads, plus any state spelling this client does not know) is the coarse
// «this answer did not complete» — see the header.
export const DAEMON_STATES_STOPPED = ['stale', 'not_provisioned', 'foreign_daemon'];
const STOPPED = new Set(DAEMON_STATES_STOPPED);

/** The engine's phase by a status's typed facts alone, for a surface that waits for a start: it 'serves', it 'recovers'
 *  (answers, takes no new work yet), it is 'silent' (the process this Ouroboros started is alive and does not answer, or the
 *  connection check of an engine anyone started ran into its time limit) or 'stopped'; '' where the status does not say. */
export function enginePhase(status) {
    const verdict = lifecycleVerdict(status), daemon = status?.daemon;
    if (verdict !== 'down') return verdict;
    return daemon?.self_started || daemon?.silent ? 'silent' : STOPPED.has(String(daemon?.state || '')) ? 'stopped' : '';
}

export function facetReadState(payload, facet, { transportError = '' } = {}) {
    // The ONE place that decides what an empty collection MEANS, for ONE facet.
    // A request that never arrived outranks whatever the last payload said: the
    // held snapshot describes a past read, never the current one.
    if (transportError) return READ_TRANSPORT;
    const body = payload && typeof payload === 'object' && !Array.isArray(payload) ? payload : null;
    if (body && 'reads' in body) {
        // The stamp EXISTS, so it — and only it — answers. A malformed or
        // partial block fails CLOSED: a 2xx is not a promise of meaning, and
        // guessing from the global verdict is exactly the collapse this store
        // was extracted to end.
        const reads = body.reads;
        const stamped = reads && typeof reads === 'object' && !Array.isArray(reads)
            ? String(reads[facet] || '') : '';
        return WIRE_READ_STATES.has(stamped) ? stamped : READ_FAILED;
    }
    // LEGACY payload (a backend without the `reads` block, or a fixture that
    // predates it): the daemon state carries the same fact at coarser
    // resolution — and COARSE is the whole point. A stopped daemon was asked
    // nothing, so every facet is honestly `not_read`; a global refusal says
    // only that the answer did not complete, so every facet is `indeterminate`
    // and NO facet may be accused of failing (the producer probe: two of the
    // three reads had actually succeeded and their data was in the payload).
    const state = String(body?.daemon?.state || '');
    if (state === 'running') return READ_OK;
    return STOPPED.has(state) ? READ_NOT_READ : READ_INDETERMINATE;
}

export function readsFor(payload, { transportError = '' } = {}) {
    const out = {};
    for (const facet of STATUS_FACETS) out[facet] = facetReadState(payload, facet, { transportError });
    return out;
}

export function facetKnown(readState) {
    // The single licence for a row-level "(not in discovery)" claim.
    return readState === READ_OK;
}

/** Current blocking evidence, independent of subject and model selection. */
export function quotaConstraintFact(constraint, nowMs = Date.now()) {
    const cooldown = String(constraint?.cooldown_until || '').trim();
    const cooldownAt = Date.parse(cooldown);
    // Preserve the explicit cooldown's conservative unknown-clock contract.
    const cooling = Boolean(cooldown)
        && (!Number.isFinite(cooldownAt) || cooldownAt > nowMs);
    const used = constraint?.used_ratio;
    const full = typeof used === 'number' && Number.isFinite(used) && used >= 1;
    const reset = String(constraint?.resets_at || '').trim();
    const resetAt = Date.parse(reset);
    const exhausted = full && Number.isFinite(resetAt) && resetAt > nowMs;
    return {
        exhausted: cooling || exhausted,
        resetsAt: cooling ? cooldown : (exhausted ? reset : ''),
        // A non-blocking incomplete reading never certifies available quota.
        unknown: full && !cooling && !exhausted,
    };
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

export const INCLUDED_USAGE_DENIED = 'Included text usage denied';

// Same instant grammar as claudexor_observations._INSTANT. Date.parse alone rolls impossible dates forward.
const INSTANT = /^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])T(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)$/;

function liveInstantMs(value, nowMs) {
    const parts = INSTANT.exec(typeof value === 'string' ? value : '');
    if (!parts) return NaN;
    const [year, month, day] = parts.slice(1, 4).map(Number);
    const leap = (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
    if (!year || day > [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]) return NaN;
    const at = Date.parse(value);
    return at > nowMs ? at : NaN;
}

/** Live dated availability beats an undated denial within one engine subject. */
export function datedQuotaBlock(rows, nowMs) {
    const blocks = rows.map(row => row.availability).filter(availability =>
        ['exhausted', 'cooldown'].includes(availability?.state) && Number.isFinite(liveInstantMs(availability.resets_at, nowMs)));
    if (!blocks.length) return null;
    const earliest = blocks.reduce((first, block) => (Date.parse(block.resets_at) < Date.parse(first.resets_at) ? block : first));
    return { state: blocks.some(block => block.state === 'exhausted') ? 'exhausted' : 'cooldown', resets_at: earliest.resets_at };
}

// A scoped counter is still a useful reading, but it cannot speak for every model.
export function quotaWindowIsGeneral(window) {
    const models = window?.applies_to_models;
    const prefixes = window?.applies_to_model_prefixes;
    return (models == null || Array.isArray(models) && !models.length)
        && (prefixes === undefined || Array.isArray(prefixes) && !prefixes.length);
}

export function applicableQuotaMeasurement(window, requestKind) {
    const ratio = window?.used_ratio;
    const kinds = Object.hasOwn(window ?? {}, 'applies_to_request_kinds') ? window.applies_to_request_kinds : ['text', 'image'];
    return typeof ratio === 'number' && ratio >= 0 && ratio <= 1 && quotaWindowIsGeneral(window)
        && Array.isArray(kinds) && kinds.includes(requestKind);
}

/** Whether a window's counter speaks for text requests. A window that names its request kinds without text is
 *  no text reading: it neither spends an account for text nor hides its own renewal date. */
export function quotaWindowCoversText(window) {
    return !(Array.isArray(window?.applies_to_request_kinds) && !window.applies_to_request_kinds.includes('text'));
}

export const undatedFullTextWindow = (window, nowMs) => applicableQuotaMeasurement(window, 'text')
    && window.freshness === 'fresh' && window.used_ratio === 1
    && !Number.isFinite(liveInstantMs(window.resets_at, nowMs)) && !Number.isFinite(liveInstantMs(window.cooldown_until, nowMs));

/** Fresh Codex text block with no recovery date. The engine names either a denial or its full windows. */
export function undatedTextQuotaBlock(row, scope, nowMs = Date.now()) {
    const availability = row?.availability, blocks = availability?.blocking_constraints;
    // Exact-account Refresh comes without a scope echo. Model decisions require an exact echo in the caller.
    if (!((!scope || (scope.basis === 'quota_block' && scope.requestKind === 'text'))
        && row?.subject?.harness === 'codex' && row.subject.credential_route === 'vendor_native'
        && typeof row.subject.subject_id === 'string' && Boolean(row.subject.subject_id)
        && row.freshness === 'fresh' && availability?.state === 'exhausted' && availability.resets_at === null
        && Array.isArray(blocks) && blocks.length === 1)) return null;
    const [id] = blocks;
    if (id === 'codex:ordinary_usage_denied') return { denied: true };
    const candidates = Array.isArray(row.constraints) ? row.constraints : [];
    if (typeof id !== 'string' || !id || !candidates.some(window => window?.id === id && undatedFullTextWindow(window, nowMs))) return null;
    return { windowId: id };
}

export function shouldPollStatus({
    hasSubscribers = false, hidden = false, surfaceVisible = false, held = false,
} = {}) {
    // The whole polling gate, pure. Each tick reads the engine (and, when due,
    // the CLI-probing full discovery), so a background timer nobody is looking
    // at is pure waste: it needs a live subscriber, a visible page, and either
    // a surface actually on screen or a caller holding it open (a live login
    // job). An explicit `refresh()` is a request, not a poll, and is never
    // gated by this — that is what makes the first paint immediate.
    if (!hasSubscribers) return false;
    if (hidden) return false;
    return Boolean(held || surfaceVisible);
}

// What each facet is CALLED in a sentence to the owner. "agent", never "coding
// agent" (D-10): the same subscriptions run presentations, research and any
// other task, so the narrower word describes only one of their uses. Exported
// because the Agents tab's single banner speaks for SEVERAL facets at once and
// has to name them in the store's own words rather than invent a second set.
export const FACET_SUBJECT = {
    [FACET_CATALOG]: 'agents',
    [FACET_ACCOUNTS]: 'agent accounts',
    [FACET_QUOTA]: 'subscription limits',
};

// THE family display name, for every surface that shows one. It lives with the
// store because the store owns the payload this reads, and because two
// authorities is how a surface ends up printing a raw harness id: the settings
// tab preferred the engine's `display_name` while the onboarding wizard kept a
// private map of three and fell through to the id, so a renamed or fourth
// family would have reached the owner spelled `claude`.
// A daemon-provided display name is licensed only by an explicitly proven
// catalog read. The fail-closed default matters because the store deliberately
// retains its last snapshot across a failed request; an omitted provenance
// argument must never turn that retained label back into a fresh daemon fact.
export function familyLabel(harnessId, payload, { catalogKnown = false } = {}) {
    const id = String(harnessId || '');
    if (catalogKnown) {
        for (const harness of payload?.harnesses || []) {
            if (String(harness?.id || '') === id) {
                return harnessPresentation(id, { label: harness.display_name }).label;
            }
        }
    }
    return harnessPresentation(id).label;
}

export function statusUnavailableNote(readState, {
    error = '', facet = FACET_ACCOUNTS, subject = '',
} = {}) {
    // ONE sentence per read state, shared by every consumer, so the app cannot
    // explain the same gap three different ways. `null` = nothing to say.
    //
    // `subject` overrides the per-facet noun for a caller that speaks for MORE
    // than one facet — the Agents tab's single banner, when every facet failed
    // the same way and naming just one of them would under-report the gap.
    subject = subject || FACET_SUBJECT[facet] || FACET_SUBJECT[FACET_ACCOUNTS];
    const cause = error ? ' ({error})' : '';  // the engine's own words: a value of `fmt`, never asked of the translator
    if (readState === READ_TRANSPORT) {
        return {
            tone: 'error',
            text: fmt(`Could not read your ${subject}${cause}, so nothing could be listed here. `
                + 'Your saved choices are unchanged — retry when the connection is back.', { error }),
        };
    }
    if (readState === READ_NOT_READ) {
        // Neither an unasked nor a superseded read can vouch for the current value.
        return {
            tone: 'muted',
            text: `Your ${subject} were not read for this view. Your saved choices are unchanged.`,
        };
    }
    if (readState === READ_FAILED && error === 'daemon_recovery_only') {
        return { tone: 'muted', recovering: true,
            text: `Claudexor is recovering after its start. Your ${subject} are read here once it is ready.` };
    }
    if (readState === READ_FAILED) {
        // The read did not land. That covers a RUNNING daemon refusing this one
        // read, an `unreachable` answer (which the endpoint also emits when one
        // fanned-out read of several refused), and a stamp this client cannot
        // trust. In every one of them telling the owner the daemon is not
        // running would be a second lie — so the sentence stops at what is
        // known: the status could not be read. Siblings stay authoritative.
        return {
            tone: 'warn',
            text: fmt(`Your ${subject} could not be read${cause}. `
                + 'Nothing below is missing or wrong — your saved choices are unchanged.', { error }),
        };
    }
    if (readState === READ_INDETERMINATE) {
        // ONE global sentence, deliberately subject-free: the answer did not
        // complete AS A WHOLE, and it does not say which of its reads landed.
        // Naming `subject` here (or hanging the daemon's global error off it)
        // is exactly the misattribution the coarse state prevents — the probe
        // that found it had the accounts panel blaming a failed ACCOUNT read
        // for the QUOTA probe's error while the accounts were right there in
        // the payload. `error` is the daemon's own global last_error, which is
        // the only explanation a legacy payload carries at all.
        return {
            tone: 'warn',
            text: fmt(`The agent service did not finish answering${cause}, so some of what is shown `
                + 'may be out of date — which parts is not known. Your saved choices are unchanged.', { error }),
        };
    }
    if (readState === READ_UNREAD) {
        return { tone: 'muted', text: `Reading your ${subject}…` };
    }
    return null;
}

const isObject = (v) => Boolean(v) && typeof v === 'object' && !Array.isArray(v);

// The accounts facet answers only the unified account model (Claudexor 3.6.0+).
// A roster from before it is refused server-side with this typed reason
// (gateway/claudexor_passive.py `roster_error`): a known state, never an empty
// roster and never the generic "could not be read".
export const ACCOUNT_MODEL_UNSUPPORTED = 'account_model_unsupported';
// What a family says there, on Accounts and in onboarding alike.
export const ACCOUNTS_UNSUPPORTED_STATUS = 'Not listed — needs a newer Claudexor';

export function accountModelUnsupported(payload) {
    return payload?.reads?.accounts === READ_FAILED
        && payload?.facets?.accounts?.error === ACCOUNT_MODEL_UNSUPPORTED;
}

/** Why nothing is listed, and the way out the runtime projection actually names. */
export function accountModelUnsupportedText(payload) {
    const daemon = payload?.daemon || {};
    const runtime = daemon.runtime || {};
    const engine = String(daemon.engine_version || '');
    const target = String(runtime.staged_version || runtime.target_version || '');
    const way = runtime.source === 'override'
        ? 'This Claudexor comes from OUROBOROS_CLAUDEXOR_BIN; point it at Claudexor 3.6 or later.'
        : runtime.source === 'external' ? 'Update that Claudexor to 3.6 or later.'
            : runtime.state === 'update_staged' && target
                ? `Claudexor ${target} is installed and takes over when the agent daemon next restarts.`
                : runtime.state === 'update_available' && target
                    ? `Claudexor ${target} takes over when the agent daemon next restarts.`
                    : 'Update Claudexor to 3.6 or later.';
    return `${engine ? `Claudexor ${engine}` : 'This Claudexor'} keeps accounts in an older format that this `
        + `version of Ouroboros no longer reads, so they can’t be listed or managed here. They are unchanged. ${way}`;
}

export function statusPayloadValid(payload) {
    // The MINIMUM schema a status answer must satisfy before any facet is
    // derived from it. A 2xx is a transport fact, not a semantic one: a 200
    // carrying non-JSON (or an unrelated body) parsed to `{}` and then sailed
    // through every facet derivation as if the daemon had answered.
    //
    // The bar is the producer's UNCONDITIONAL fields, with their types —
    // `_status_payload` sets daemon/harnesses/profiles/quota before it reaches
    // the daemon at all, and these four are precisely what this store projects
    // (rows, windows, routes). Checking `daemon` alone was not depth: a bare
    // `{daemon:{state:"running"}}` passed and yielded three authoritative
    // facets over collections the body never contained. `config_dir` and
    // `subagent_last_delegation` are unconditional too but carry no projection
    // here, so requiring them would add brittleness, not truth.
    if (!isObject(payload)) return false;
    return isObject(payload.daemon)
        && Array.isArray(payload.harnesses)
        && isObject(payload.profiles)
        && Array.isArray(payload.quota);
}

export function accountRows(payload, { subscriptionSeats = false } = {}) {
    // Consume the REAL ControlCredentialProfilesResponse shape (Claudexor
    // packages/schema/src/credential-profile.ts): `profiles` is an ARRAY of
    // wrapper objects `{profile, status, identity}` with snake_case fields —
    // not the flat camelCase maps an earlier draft invented. Fields are read
    // exactly as the Zod schema names them so the golden fixture and the wire
    // agree. Under the unified account model every account, a migrated default
    // login included, is such a named row; an old client's `harnessAccounts`
    // carrier is never read, so no pseudo-row with an empty id exists.
    //
    // Lives with the store because it is a projection OF the payload: the
    // accounts panel, the Subagents section and the login verify-race all read
    // it, and a second reader would be a second definition of "connected".
    const rows = [];
    const profiles = payload?.profiles?.profiles || [];
    for (const wrapper of Array.isArray(profiles) ? profiles : []) {
        const profile = wrapper?.profile || {};
        // Setup's _profile_seat_verdict requires explicit enablement even on an older roster.
        const status = wrapper?.status || {};
        if (subscriptionSeats && (!profile.enabled || !isSubscriptionKind(profile.credential_kind)
            || status.verification !== 'passed' || (status.availability && status.availability !== 'available'))) continue;
        rows.push({
            harness: String(profile.harness_id || ''),
            profile_id: String(profile.profile_id || ''),
            display_name: String(profile.display_name || ''),
            kind: 'profile',
            // The engine's credential kind ('' where an older engine names none): what a failed check can ask for.
            credential_kind: String(profile.credential_kind || ''),
            identity: wrapper?.identity || {},
            // The one user-settable routing control the registry row carries.
            // Absent reads as enabled (fail-open): an older payload without
            // the field must not paint every account excluded from rotation.
            enabled: profile.enabled !== false,
            status,
            location_refusal: locationRefusal(profile, wrapper?.status),
        });
    }
    return rows.filter((row) => row.harness);
}

// Google's fixed answer when it refuses a signed-in Antigravity account where it runs (Claudexor #793). Surfaces say
// these words, never the status detail, which grows the check time once the observation ages.
export const LOCATION_REFUSAL_SENTENCE = 'Your current account is not eligible for Antigravity, because it is not currently available in your location.';

// The row's `location_refusal`: that sentence, or ''. Only the engine's typed reason counts, which the gateway asks for
// (`X-Claudexor-Profile-Reasons`): an Antigravity row whose own current status names it, available and failed by the
// vendor with `unsupported_location`; an engine's `stale` status is no current answer. An older engine sends none, and
// nothing else reads as it: failed verification alone, the detail text, a job message, a quota gap. Its
// `last_verified_at` dates when Google was asked, never a sign-in it confirmed. A roster this host keeps after its own
// read failed is not `stale` in this sense: its rows keep what they said, read as last known.
function locationRefusal(profile, status) {
    const own = profile?.harness_id === 'agy' && Boolean(profile.profile_id)
        && status?.harness_id === profile.harness_id && status.profile_id === profile.profile_id;
    return own && status.availability === 'available' && status.verification === 'failed'
        && status.verification_source === 'vendor' && status.verification_reason === 'unsupported_location'
        && status.stale !== true ? LOCATION_REFUSAL_SENTENCE : '';
}

/** Whether Google's refusal of this row answers a quota gap of it: the engine's own order (#793,
 *  `refusalOutdatesRevocation`), where a sign-in rejection (`auth_revoked`) is dated by the usage check's question and
 *  a refusal asked strictly after it is the newer answer about that sign-in. An equal, older or undated pair orders
 *  nothing, and no other gap is dated so: it stands as the engine said it. */
export function refusalOutdates(row, absence) {
    return Boolean(row?.location_refusal) && absence?.reason === 'auth_revoked'
        && absence.subject?.harness === row.harness && absence.subject?.subject_id === row.profile_id
        && Date.parse(row.status?.last_verified_at || '') > Date.parse(absence.observed_at || '');
}

export function accountName(row) {
    // The account's OWN name, in this order: the registry row's display name,
    // the identity the daemon observed (email), the machine id. A label that
    // claimed a TYPE ("Default CLI login") is gone: every account is a named
    // row of one type, and the honest name of a migrated default login is who
    // it is signed in as.
    //
    // Lives beside `accountRows` for the same reason: the Accounts tab and the
    // pin selects both name the rows this store projects, and a second namer is
    // how one of them ends up printing a raw profile id at the owner.
    const identity = row.identity || {};
    const named = String(row.display_name || '') || String(identity.email || '');
    return named || String(row.profile_id || '') || 'Account';
}

export function nextUpAccount(payload, harness) {
    // WHO an unpinned run of this harness would route to next: the engine's
    // own `profiles.accountPools` verdict (one reader per app, same rule as
    // accountRows). `null` means the payload carries no verdict for this
    // harness (absence, never a synthesized "none"). The union is returned AS
    // the wire spells it — {kind: profile|api_key_route|none|…} — and
    // consumers must render an unknown kind fail-safe rather than crash: the
    // pool union is closed TODAY, but this reader outlives it.
    const id = String(harness || '');
    if (!id) return null;
    const pools = payload?.profiles?.accountPools;
    for (const pool of Array.isArray(pools) ? pools : []) {
        if (String(pool?.harness_id || '') !== id) continue;
        const verdict = pool?.next_up;
        if (verdict && typeof verdict === 'object' && !Array.isArray(verdict)) return verdict;
    }
    return null;
}

export function accountLoginOutcome(payload, harness, profileId = '', { requireCurrent = false } = {}) {
    // The account-status truth the login verify-race re-check reads, for the
    // row of THIS harness+profile: 'passed' when it shows a login (vendor-
    // verified or the daemon's local-store verdict), 'refused' when Google
    // refuses the signed-in account where it runs (#793), else ''.
    const row = accountRows(payload).find((r) =>
        r.harness === String(harness || '')
        && String(r.profile_id || '') === String(profileId || ''));
    if (requireCurrent && row?.status?.stale === true) return '';
    if (String(row?.status?.verification || '') === 'passed') return 'passed';
    return row?.location_refusal ? 'refused' : '';
}

// ---------------------------------------------------------------------------
// The store.
// ---------------------------------------------------------------------------

/**
 * @param {object} [options]
 * @param {Function} [options.fetchImpl]  transport (default: the gateway client)
 * @param {Function|object} [options.doc] `document`, or a getter for it
 * @param {number} [options.pollMs]       tick spacing while polling is held open
 * @returns {object} the store
 */
export function createClaudexorStatusStore({
    fetchImpl = apiFetch,
    doc = () => (typeof document === 'undefined' ? null : document),
    pollMs = DEFAULT_POLL_MS,
    storage = () => globalThis.localStorage,
    discoveryMs = 120000,
    readLifetimeMs = STATUS_READ_LIFETIME_MS,
} = {}) {
    const getDoc = typeof doc === 'function' ? doc : () => doc;
    const inner = {
        snapshot: null,
        error: '',
        errorStamp: 0,
        loading: false,
        everSettled: false,
        generation: 0,
        // Restart requests that may have restarted the engine: its facts may then read the same as before.
        restarts: 0,
        // Full discovery keeps requested models; fast observations leave that facet intact.
        includeModels: false,
        snapshotHasModels: false,
        inFlight: null,
        readAbort: null,
        inFlightModels: false,
        // The store orders explicit lifecycle writes against full discovery.
        wakeInFlight: null,
        resourcesInFlight: null,
        resourceActions: new Map(),
        queued: null,
        timer: 0,
        disposed: false,
        listeners: new Set(),
        holds: new Set(),
        visibilityBound: null,
    };

    let lastDiscovery = -Infinity;
    // A passive commit does not settle the first read: only a full status or wake reads the
    // lifecycle, the catalog and the login policy (see facet()). A passive answer that changes
    // whether the engine serves, against the held lifecycle, reads that lifecycle at once.
    const observations = createObservationReads({ fetchImpl, getSnapshot: () => inner.snapshot,
        commit: commitSnapshot,
        lifetimeMs: readLifetimeMs,
        quotaObserved: retireResourceReads,
        changed: () => {
            inner.generation += 1;
            notify();
            if (observations.contradiction() === 'passive' && shouldPoll() && !inner.inFlight
                && !inner.wakeInFlight) void refresh();
        } });

    // Retain the exact request through response loss and closing this client window.
    // Only operation references live here; credentials and provider binding stay host-side.
    const storageKey = 'ouroboros.account-reset-requests';
    try {
        for (const entry of JSON.parse(storage()?.getItem(storageKey) || '[]')) {
            if (entry?.key && entry.request?.target?.profile_id && entry.request?.target?.harness) {
                const targetKey = accountTargetKey(entry.request.target);
                const prior = inner.resourceActions.get(targetKey);
                inner.resourceActions.set(targetKey, { ...resetReference(entry),
                    earlierRequests: prior ? resetReferences(prior).filter(retainResetRequest).map(resetReference) : [] });
            }
        }
    } catch { /* Unavailable client storage leaves the in-memory recovery path intact. */ }

    function saveResetRequests() {
        try {
            storage()?.setItem(storageKey, JSON.stringify([...inner.resourceActions.values()]
                .flatMap(resetReferences).filter(retainResetRequest).map(resetReference)));
        } catch { /* The current page still retains the original request and key. */ }
    }

    // A Refresh's or receipt's own reading stands, dated by the ticket of its completion, until a quota
    // answer begun after it is accepted (any read state: the merge reports it) or a status request begun
    // after it is lost. An older request's loss says nothing about it; requests and receipts stay.
    function retireResourceReads(before) {
        for (const action of inner.resourceActions.values()) {
            for (const request of resetReferences(action)) {
                if (!(request.resourceStamp > before)) request.resourceRead = false;
            }
        }
    }

    function commitStatus(payload, stamp) {
        if (!payload) { retireResourceReads(stamp); return; }
        const held = inner.snapshot;
        if (held && facetReadState(payload, FACET_QUOTA) !== READ_OK) {
            // This client's own last value stands in (it may already carry a foreground refresh
            // the server's memory never saw), dated by this client's own last stamp: a stamp
            // the server took for a different value must never date it. Resources keep the
            // order the merge gave them.
            const facets = payload.facets && { ...payload.facets, [FACET_QUOTA]: { ...payload.facets[FACET_QUOTA],
                observed_at: held.facets?.[FACET_QUOTA]?.observed_at ?? null, stale: true } };
            payload = { ...payload, quota: held.quota, quota_absences: held.quota_absences,
                availability_scope: held.availability_scope,
                ...(facets ? { facets } : {}) };
        }
        // Agent discovery (reads.catalog) is independent of the operations catalog: an unread one
        // keeps the held capabilities (the merge kept the resources it could not negotiate).
        if (held && resourceCapabilitiesRead(payload) !== READ_OK) {
            payload = { ...payload, resource_capabilities_read: resourceCapabilitiesRead(payload),
                resource_capabilities: held.resource_capabilities };
        }
        commitSnapshot(payload);
    }

    function commitSnapshot(payload) {
        const previous = inner.snapshot?.resources;
        // Tickets choose the list; provider observations date its values. A newly requested status
        // may still carry cached resources older than the current profile's refresh.
        if (previous?.length && payload.resources?.length && payload.resources !== previous) {
            const byTarget = new Map(previous.map(row => [accountTargetKey(row.target), row]));
            payload = { ...payload, resources: payload.resources.map(row =>
                mergeResourceRow(byTarget.get(accountTargetKey(row.target)), row)) };
        }
        inner.snapshot = payload;
    }

    function facet(name) {
        // The store adds ONE dimension the wire cannot carry: this client has
        // not read yet. Before the first full status settles, a passive answer
        // establishes only the facets it read; the rest are unread, not "not asked".
        // Everything else is the pure, payload-level answer.
        if (!inner.everSettled && inner.snapshot?.reads?.[name] !== READ_OK) return READ_UNREAD;
        // Raw rows waiting for the login policy speak for the full read that supplies it: its
        // failure, or while it runs unread; after an answer without one they were not read.
        if (name === FACET_ACCOUNTS && observations.awaitingPolicy()) {
            return inner.error ? READ_TRANSPORT : inner.inFlight || inner.wakeInFlight ? READ_UNREAD : READ_FAILED;
        }
        return facetReadState(inner.snapshot, name, { transportError:
            observations.newer(name, inner.errorStamp) ? '' : inner.error });
    }

    function reads() {
        const out = {};
        for (const name of STATUS_FACETS) out[name] = facet(name);
        return out;
    }

    function view() {
        return {
            snapshot: inner.snapshot,
            error: inner.error,
            loading: inner.loading,
            everSettled: inner.everSettled,
            generation: inner.generation,
            reads: reads(),
        };
    }

    function notify() {
        const payload = view();
        for (const entry of [...inner.listeners]) {
            try {
                entry.listener(payload);
            } catch (err) { /* one broken consumer must not stop the others */ }
        }
    }

    function shouldPoll() {
        if (inner.disposed) return false;
        const document_ = getDoc();
        let surfaceVisible = false;
        for (const entry of inner.listeners) {
            if (entry.visible && entry.visible()) { surfaceVisible = true; break; }
        }
        // A hidden page pauses even a held login's poll.
        return shouldPollStatus({
            hasSubscribers: inner.listeners.size > 0,
            hidden: Boolean(document_ && document_.hidden),
            surfaceVisible,
            held: inner.holds.size > 0,
        });
    }

    function clearTimer() {
        if (inner.timer) clearTimeout(inner.timer);
        inner.timer = 0;
    }

    function armPoll() {
        clearTimer();
        if (!shouldPoll()) return;
        // A setTimeout chain re-armed at each tick: the fast observation and the
        // full read are each single-flight, so a slow read never stacks behind itself.
        inner.timer = setTimeout(() => {
            inner.timer = 0;
            if (!shouldPoll()) return;
            void observations.observe();
            // Slow work never holds the fast read. The engine refreshes ordinary limits itself;
            // providers are asked only on Refresh. Lifecycle is a full-read fact: a held login job
            // and a contradicted lifecycle (a start, stop or crash the passive reads saw first, or a
            // lifecycle read that just changed against them, checked once a tick later) read it now,
            // everything else at the discovery interval.
            if ((inner.holds.size || observations.contradiction() || Date.now() - lastDiscovery >= discoveryMs)
                && !inner.inFlight && !inner.wakeInFlight) void refresh();
            armPoll();
        }, pollMs);
    }

    function ensureVisibilityListener() {
        if (inner.visibilityBound || inner.disposed) return;
        const document_ = getDoc();
        if (!document_ || typeof document_.addEventListener !== 'function') return;
        inner.visibilityBound = () => {
            if (inner.disposed) return;
            armPoll();
            // Resuming means catching up, not merely re-arming: the snapshot
            // held across a hidden stretch is as old as that stretch.
            if (!document_.hidden && shouldPoll()) { void observations.observe(); lazyRefresh(); }
        };
        document_.addEventListener('visibilitychange', inner.visibilityBound);
    }

    function startRead(withModels) {
        // Queued model upgrades also enter here: disposal must guard the actual read.
        if (inner.disposed) return Promise.resolve(inner.snapshot);
        inner.loading = true;
        const stamp = observations.ticket();
        lastDiscovery = Date.now();
        inner.inFlightModels = withModels;
        // A pre-request repaint only until the first read SETTLES: with
        // anything already said, repainting each tick is churn — and against a
        // persistently failing endpoint it flickers state every tick.
        if (!inner.everSettled) notify();
        const url = withModels ? `${STATUS_ENDPOINT}?include=models` : STATUS_ENDPOINT;
        const abort = new AbortController();
        inner.readAbort = abort;
        const read = (async () => {
            let payload = null;
            let error = '';
            try {
                const { resp, body } = await withinRequestLifetime(async signal => {
                    const resp = await fetchImpl(url, { cache: 'no-store', signal });
                    return { resp, body: await resp.json().catch(() => null) };
                }, { lifetimeMs: readLifetimeMs, signal: abort.signal });
                if (!resp || !resp.ok) {
                    error = String((body && body.error) || `HTTP ${resp ? resp.status : 'error'}`);
                } else if (statusPayloadValid(body)) {
                    payload = body;
                } else {
                    // A 200 whose body is not a status answer is a PROTOCOL
                    // failure, not an empty world: deriving facets from it would
                    // hand every consumer a confident "nothing is connected".
                    error = tx('the status answer could not be understood');
                }
            } catch (err) {
                error = err?.name === 'StateReadEnded' && err.reason === 'expired' ? tx('timed out') : String(err?.message || err);
            }
            inner.readAbort = null;
            if (inner.disposed) return inner.snapshot;
            inner.loading = false;
            inner.everSettled = true;
            inner.inFlight = null;
            commitStatus(payload && observations.merge(payload, stamp), stamp);
            if (payload) {
                inner.snapshotHasModels = withModels;
                inner.error = '';
            } else {
                // The snapshot is KEPT (a consumer may still want to show what
                // it had), but the service state now says nobody could be
                // asked — so no consumer may read absence as discovery.
                inner.error = error || tx('unreachable');
                inner.errorStamp = stamp;
                lastDiscovery = -Infinity; // a failed discovery is retried on the next tick
            }
            inner.generation += 1;
            notify();
            armPoll();
            return inner.snapshot;
        })();
        inner.inFlight = read;
        return read;
    }

    /** The passive observation at once; full discovery only when due or a models upgrade needs it. */
    function lazyRefresh({ includeModels = false } = {}) {
        if (Date.now() - lastDiscovery >= discoveryMs || (includeModels && !inner.snapshotHasModels)) {
            void refresh({ includeModels });
        }
        return observations.observe();
    }

    /**
     * Read the full status once. Concurrent callers SHARE one HTTP request.
     * `includeModels` upgrades the store permanently; a caller that needs
     * models while a model-less read is already in flight is served by ONE
     * queued follow-up read, shared by every other upgrading caller.
     * `afterCurrent` requests evidence after an event (e.g. program maintenance).
     */
    function refresh({ includeModels = false, afterCurrent = false } = {}) {
        if (inner.disposed) return Promise.resolve(inner.snapshot);
        if (includeModels) inner.includeModels = true;
        // A Refresh no longer waits for reads, so an older one may still be in flight when it settles:
        // the caller keeps its own after-event intent and its own models flag.
        if (inner.resourcesInFlight) return inner.resourcesInFlight.then(() => refresh({ includeModels, afterCurrent }));
        // A wake OWNS the reading while it runs: it ensures the daemon and then
        // reads, so its answer is the one worth having — and a GET beside it is
        // a second writer whose order against it cannot be established from the
        // client at all. The refresh JOINS the wake instead (and the wake waits
        // out an already-running read before POSTing — see `wake`), so the two
        // writers never overlap in either order.
        if (inner.wakeInFlight) return inner.wakeInFlight.then(() => afterCurrent ? refresh({includeModels}) : inner.snapshot);
        const wantModels = inner.includeModels;
        if (inner.inFlight) {
            if (!afterCurrent && (!wantModels || inner.inFlightModels)) return inner.inFlight;
            if (!inner.queued) {
                // BOTH arms re-check disposal: they run after an await, and the
                // world they were queued in may no longer exist.
                const follow = () => {
                    inner.queued = null;
                    if (inner.disposed) return inner.snapshot;
                    // The world may have moved while this follow-up waited: a wake or
                    // resource write that started meanwhile goes first. The re-entrant
                    // refresh keeps this caller's own models flag (an upgrade is already sticky).
                    const writer = inner.wakeInFlight || inner.resourcesInFlight;
                    if (writer) return writer.then(() => refresh({ includeModels: wantModels }));
                    // A listener of the settled read may have asked again already: that read is after the event too.
                    if (inner.inFlight) return refresh({ includeModels: wantModels });
                    // A model caller may have joined after this follow-up was queued.
                    return startRead(inner.includeModels);
                };
                inner.queued = inner.inFlight.then(follow, follow);
            }
            return inner.queued;
        }
        return startRead(wantModels);
    }

    /** Explicit lifecycle act, never polling. Full reads and wake/restart serialize;
     *  passive observations remain independent and merge by facet ticket.
     *  A refusal leaves the held snapshot and read error alone. A confirmed stop
     *  with no usable status retires the old startup facts and reads again. The account panel
     *  keeps the act's error until the daemon really answers (`daemonAnswered`).
     *  @returns {Promise<{ok: boolean, error: string, recovering?: boolean, httpStatus?: number, data?: Object}>}
     */
    function wake(restartToken = null) {
        const restarting = restartToken !== null;
        if (inner.disposed) return Promise.resolve({ ok: false, error: 'store disposed' });
        if (inner.wakeInFlight) return restarting ? inner.wakeInFlight.then(() => wake(restartToken)) : inner.wakeInFlight;
        if (inner.resourcesInFlight) return inner.resourcesInFlight.then(() => wake(restartToken));
        const pendingRead = inner.inFlight;
        inner.wakeInFlight = (async () => {
            let outcome;
            let readAfterRestart = false;
            try {
                if (pendingRead) await pendingRead.then(() => {}, () => {});
                const stamp = observations.ticket();
                const exchange = async signal => {
                    const resp = await fetchImpl(restarting ? RESTART_ENDPOINT : WAKE_ENDPOINT, restarting
                        ? { method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ token: restartToken }) }
                        : { method: 'POST' });
                    return { resp, body: await resp.json().catch(() => null) };
                };
                const { resp, body } = restarting
                    ? await withinRequestLifetime(exchange, { lifetimeMs: readLifetimeMs }) : await exchange();
                const data = restarting ? body?.status : body;
                const mayHaveRestarted = restarting && !restartRefused(resp?.status, body);
                if (mayHaveRestarted) inner.restarts += 1;
                if (inner.disposed) return { ok: false, error: 'store disposed' };
                if (resp && resp.ok && statusPayloadValid(data)) {
                    inner.loading = false;
                    inner.everSettled = true;
                    commitStatus(observations.merge(data, stamp));
                    // The wake endpoint never carries model discovery
                    // (include_models=False server-side).
                    inner.snapshotHasModels = false;
                    inner.error = '';
                    inner.generation += 1;
                    outcome = { ok: true, error: '', data: body };
                } else {
                    outcome = {
                        ok: false,
                        error: String(body?.error || (restarting && data?.error)
                            || (resp && resp.ok
                                ? tx('the status answer could not be understood')
                                : `HTTP ${resp ? resp.status : 'error'}`)),
                        httpStatus: resp ? resp.status : 0,
                        data: body,
                    };
                    // An explicit unconfirmed stop is its own receipt. A lost reply gives no such evidence:
                    // retire the former child's startup facts just as on a confirmed stop with missing status.
                    readAfterRestart = mayHaveRestarted && body?.restart?.stop !== 'unconfirmed';
                    // The engine did start; its recovery only outlasted the wake's wait.
                    if (!restarting && body?.code === 'daemon_recovery_only') outcome.recovering = true;
                }
            } catch (err) {
                if (restarting) { inner.restarts += 1; readAfterRestart = true; }
                outcome = { ok: false, error: restarting && err?.name === 'StateReadEnded' && err.reason === 'expired'
                    ? tx('timed out') : String(err?.message || err || tx('request failed')) };
            } finally {
                inner.wakeInFlight = null;
            }
            if (!inner.disposed) {
                if (readAfterRestart) {
                    if (inner.snapshot?.daemon) inner.snapshot = { ...inner.snapshot,
                        daemon: { ...inner.snapshot.daemon, extra_ca: null, claude_model_source: null } };
                    inner.everSettled = true;
                    inner.snapshotHasModels = false;
                    inner.error = outcome.error;
                    inner.errorStamp = observations.ticket();
                    inner.generation += 1;
                }
                // Re-arm the poll on EVERY settle, refusal included. A tick
                // that fired during the POST disarmed itself and joined the
                // wake; re-arming only on success left a visible panel with no
                // timer after a refusal — it could never notice the daemon
                // coming up on its own.
                if (outcome.ok || readAfterRestart) notify();
                armPoll();
                // Recover the missing status, or restore model discovery after a model-less answer.
                // Join any read a listener began; the lifecycle POST is never replayed here.
                if (readAfterRestart || (outcome.ok && inner.includeModels)) void refresh();
                // Read before the press settles, so the caller sees the recovering engine.
                // Its own read, never `refresh()`: that one waits for a queued account write, which waits for this wake.
                else if (outcome.recovering) await startRead(inner.includeModels);
            }
            return outcome;
        })();
        return inner.wakeInFlight;
    }

    // Serialize view writers with existing status/wake reads. This is transport
    // ordering, not provider admission: disabled profiles use the same path.
    function resourceWrite(work, { readBarrier = true } = {}) {
        const preceding = inner.resourcesInFlight || inner.wakeInFlight || (readBarrier && inner.inFlight);
        const pending = (async () => {
            if (preceding) await preceding.catch(() => {});
            if (readBarrier && inner.inFlight) await inner.inFlight.catch(() => {});
            if (inner.disposed) return null;
            return work();
        })();
        const settled = pending.finally(() => {
            if (inner.resourcesInFlight === settled) inner.resourcesInFlight = null;
            if (!inner.disposed) { notify(); armPoll(); }
        });
        inner.resourcesInFlight = settled;
        return settled;
    }

    function resourceAction(target) {
        return inner.resourceActions.get(target ? accountTargetKey(target) : 'all') || {};
    }

    /** Whether the engine still recovers, by a status read now: it refuses an account refresh for that long. */
    async function stillRecovers() {
        await (inner.inFlight || startRead(inner.includeModels));
        return enginePhase(inner.snapshot) === 'recovers';
    }

    /** Renews the account resources. A recovering engine is asked nothing: its state is read again, and the answer
     *  `{ recovering: true }` is no failure of the accounts. */
    function refreshResources(target = null) {
        const key = target ? accountTargetKey(target) : 'all';
        const entry = inner.resourceActions.get(key) || {};
        if (entry.busy) return Promise.resolve(null);
        entry.busy = true;
        entry.error = '';
        entry.activity = 'refresh';
        inner.resourceActions.set(key, entry);
        notify();
        return resourceWrite(async () => {
            try {
                if (enginePhase(inner.snapshot) === 'recovers' && await stillRecovers()) {
                    entry.refreshDone = false;
                    return { recovering: true };
                }
                const envelope = await refreshAccountResources(target, { fetchImpl });
                if (inner.disposed) return null;
                const replay = envelope.refresh_attempt?.reused === true;
                const merged = mergeAccountResources(inner.snapshot, envelope, target,
                    { preferPreviousOnTie: replay });
                // A joined attempt began before this request: no new reading, and it takes none away.
                if (!replay) entry.resourceStamp = observations.fenceQuota(Array.isArray(envelope.resources), !target);
                inner.snapshot = merged;
                entry.resourceRead = !replay || entry.resourceRead === true;
                entry.refreshDone = !replay;
                if (!replay) {
                    for (const action of target ? [entry] : inner.resourceActions.values()) {
                        for (const request of resetReferences(action)) {
                            if (refreshReadsReset(envelope, request)) request.refreshed = true;
                        }
                        action.earlierRequests = (action.earlierRequests || []).filter(retainResetRequest);
                    }
                }
                inner.generation += 1;
                saveResetRequests();
                return envelope;
            } catch (err) {
                // The recovery began after the held status was read: a status asked after this refusal tells whether it
                // lasts, and then no account failed. An engine that serves by now did not renew the limits.
                if (err?.body?.code === 'daemon_recovery_only') {
                    entry.refreshDone = false;
                    await inner.inFlight;
                    if (await stillRecovers()) return { recovering: true };
                    entry.error = 'The limits were not refreshed: Claudexor was still recovering. Refresh them again.';
                    return null;
                }
                // Its own failed attempt is a later failure about this account: the reading it could not renew ages.
                entry.error = String(err?.message || err);
                entry.refreshDone = entry.resourceRead = false;
                return null;
            } finally { entry.busy = false; }
        }, { readBarrier: false });
    }

    function resetAccount(request, { key = '', recover = false } = {}) {
        const target = request.target;
        const prior = resourceAction(target);
        if (prior.busy) return Promise.resolve(null);
        // Recovery reuses its key; new opaque keys also work on plain HTTP LAN clients.
        const entry = recover ? (key ? resetReferences(prior).find(entry => entry.key === key) : prior)
            : { request: structuredClone(request), key: key || globalThis.crypto?.randomUUID?.()
                || `account-reset-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`, refreshed: false,
                earlierRequests: resetReferences(prior).filter(retainResetRequest).map(resetReference) };
        if (!entry?.request || !entry.key) return Promise.resolve(null);
        entry.busy = true;
        entry.error = '';
        entry.activity = recover ? 'inspect' : 'reset';
        const current = recover ? prior : entry;
        current.busy = true;
        inner.resourceActions.set(accountTargetKey(target), current);
        saveResetRequests();
        notify();
        return resourceWrite(async () => {
            // A full refresh may have completed while this request was queued.
            // Its observation precedes dispatch and cannot prove post-reset freshness.
            if (!recover) {
                entry.refreshed = false;
                entry.resourceRead = false;
                entry.refreshDone = false;
            }
            try {
                const receipt = recover && entry.receipt?.id && entry.receipt.state === 'running'
                    ? await getAccountReset(entry.receipt.id, { fetchImpl })
                    : await createAccountReset(entry.request, entry.key, { fetchImpl });
                if (inner.disposed) return null;
                if (!receipt?.id || !sameTarget(receipt.request?.target, target)
                    || receipt.request.offer_id !== entry.request.offer_id
                    || receipt.request.grant_id !== entry.request.grant_id) {
                    throw new Error(tx('The reset receipt did not match the requested operation'));
                }
                entry.receipt = { ...receipt, resources: null };
                if (receipt.resources) {
                    const merged = mergeAccountResources(inner.snapshot, receipt.resources, target,
                        { preferPreviousOnTie: recover });
                    if (['quota', 'quota_absences', 'resources'].some(name => merged[name] !== inner.snapshot[name])) {
                        entry.resourceStamp = observations.fenceQuota(Array.isArray(receipt.resources.resources));
                        inner.snapshot = merged;
                        entry.resourceRead = true;
                        inner.generation += 1;
                    }
                }
                if (receipt.readback?.state === 'fresh') entry.refreshed = true;
                return receipt;
            } catch (err) {
                // A timeout says nothing about whether the provider consumed a reset.
                entry.error = String(err?.message || err);
                return null;
            } finally {
                entry.busy = false;
                current.busy = false;
                current.earlierRequests = (current.earlierRequests || []).filter(retainResetRequest);
                saveResetRequests();
            }
        });
    }

    /**
     * @param {Function} listener called with the store view on every settle
     * @param {{visible?: Function}} [options] `visible()` answers whether this
     *        consumer's surface is on screen; only such a subscriber can make
     *        the store poll.
     * @returns {Function} the disposer
     */
    function subscribe(listener, { visible = null } = {}) {
        if (typeof listener !== 'function' || inner.disposed) return () => {};
        const entry = { listener, visible: typeof visible === 'function' ? visible : null };
        inner.listeners.add(entry);
        ensureVisibilityListener();
        armPoll();
        return () => { if (inner.listeners.delete(entry)) armPoll(); };
    }

    /**
     * Keep polling alive regardless of surface visibility — a live login job
     * needs the account rows to move under it.
     * @returns {Function} the release disposer
     */
    function holdPolling(reason = '') {
        if (inner.disposed) return () => {};
        const hold = { reason: String(reason || '') };
        inner.holds.add(hold);
        ensureVisibilityListener();
        armPoll();
        return () => { if (inner.holds.delete(hold)) armPoll(); };
    }

    function dispose() {
        inner.disposed = true;
        observations.dispose();
        if (inner.readAbort) inner.readAbort.abort();
        inner.readAbort = null;
        clearTimer();
        const document_ = getDoc();
        if (inner.visibilityBound && document_?.removeEventListener) {
            document_.removeEventListener('visibilitychange', inner.visibilityBound);
        }
        inner.visibilityBound = null;
        inner.listeners.clear();
        inner.holds.clear();
        inner.inFlight = null;
        inner.wakeInFlight = null;
        inner.queued = null;
    }

    return {
        get snapshot() { return inner.snapshot; },
        get error() { return inner.error; },
        get loading() { return inner.loading; },
        get everSettled() { return inner.everSettled; },
        get generation() { return inner.generation; },
        get restarts() { return inner.restarts; },
        // PER-FACET provenance — the primary question. `reads` is the whole map;
        // the three convenience getters are the questions each surface asks.
        get reads() { return reads(); },
        get catalogKnown() { return facetKnown(facet(FACET_CATALOG)); },
        get accountsKnown() { return facetKnown(facet(FACET_ACCOUNTS)); },
        get hasAccountRoster() { return observations.hasAccountRoster(); },
        accountRosterEdit: observations.accountRosterEdit,
        // The engine answered with the retired pre-unified account model (this
        // read, never a held snapshot behind a dead request).
        get accountsUnsupported() {
            return facet(FACET_ACCOUNTS) === READ_FAILED && accountModelUnsupported(inner.snapshot);
        },
        get quotaKnown() { return facetKnown(facet(FACET_QUOTA)); },
        get includesModels() { return inner.snapshotHasModels; },
        get polling() { return Boolean(inner.timer); },
        get subscriberCount() { return inner.listeners.size; },
        facet,
        unavailableNote(name = FACET_ACCOUNTS, { subject = '' } = {}) {
            // The detail beside the sentence: a transport error when the request
            // itself died, otherwise — for an answer that did not land — the
            // daemon's OWN last_error. On a legacy payload that string is the
            // only explanation of an `unreachable` answer there is, and routing
            // that state to the shared sentence would otherwise have dropped it.
            // It is a GLOBAL error and rides only the global sentence; the
            // per-facet sentences never carry it, because attributing one
            // read's failure to another read's subject is the misattribution
            // this whole derivation exists to prevent.
            // Deliberately NOT attached to `not_read`: the stopped-daemon line
            // stays calm on purpose (a crashed daemon also lands in `stale`). A
            // `not_read` with an error of its own was no such calm: the engine ran
            // and its handshake failed, so that read failed.
            //
            // `subject` widens the noun for a caller that speaks for SEVERAL
            // facets at once (the Agents tab's single banner). It rides through
            // this method rather than around it precisely so that caller keeps
            // the detail resolution above — a banner that assembled the sentence
            // itself printed "could not be read" over an `unreachable` daemon
            // and silently dropped the one explanation the owner had.
            // A failed facet's own typed error (`facets.<name>.error`) is the exact detail;
            // a backend without it leaves the daemon's last_error as before. The
            // retired account model is no read failure and says why in its own words.
            const own = String(inner.snapshot?.facets?.[name]?.error || '');
            const state = facet(name) === READ_NOT_READ && own ? READ_FAILED : facet(name);
            if (name === FACET_ACCOUNTS && state === READ_FAILED && accountModelUnsupported(inner.snapshot)) {
                return { tone: 'warn', text: accountModelUnsupportedText(inner.snapshot) };
            }
            const daemonError = String(inner.snapshot?.daemon?.last_error || '');
            const detail = (state === READ_TRANSPORT ? inner.error : '')
                || (state === READ_FAILED ? own || daemonError : state === READ_INDETERMINATE ? daemonError : '');
            return statusUnavailableNote(state, { error: detail, facet: name, subject });
        },
        refresh,
        lazyRefresh,
        observe: observations.observe,
        // This client's dispatch order. A ticket taken now dates an event; `newer('accounts', ticket)` says a roster
        // read begun after it answered and was accepted, never a held, failed, discarded or still pending one (the
        // sign-in re-check, harness_login_cards.js).
        ticket: observations.ticket,
        newer: observations.newer,
        async setEnabled(harness, profile, enabled) {
            const receipt = await observations.setEnabled(harness, profile, enabled);
            // Marks and pool routing are full-read facts the write may have changed (confirmed, or an
            // unknown outcome; a refusal changed nothing): read them anew without holding the switch.
            const action = observations.action(harness, profile);
            if (receipt || (action.error && !action.refused)) void refresh({ afterCurrent: true });
            return receipt;
        },
        removeAccount: observations.remove,
        profileAction: observations.action,
        refreshResources,
        resetAccount,
        resourceAction,
        wake: () => wake(),
        restart: (token) => wake(String(token ?? '')),
        subscribe,
        holdPolling,
        dispose,
    };
}

// The app-wide instance every UI surface shares.
export const claudexorStatus = createClaudexorStatusStore();

// The app announces a page, and the Settings shell a Settings page, becoming visible;
// reaching a page is not a visibility CHANGE the store can observe on its own.
export const SURFACE_ACTIVATION_EVENTS = ['ouro:page-shown', 'ouro:settings-page-shown'];

/**
 * Bind ONE surface to the shared store: a subscription that can actually keep
 * the poll armed, plus a catch-up read when the surface becomes reachable.
 *
 * Deliberately NAME-FREE. The three consumers used to hardcode which tab they
 * lived on — and two of them supplied neither a visibility predicate nor an
 * activation hook, so their comments promised "the daemon recovering is picked
 * up without a reload" while the store never polled for them at all. The rule
 * here is structural: an element that is on screen (an inactive `.page` or a
 * hidden Settings page is display:none, which is exactly what `offsetParent`
 * reports) is a visible surface, wherever the sprint later moves the section.
 *
 * @param {object} store the shared status store
 * @param {object} options
 * @param {Function} options.listener called with the store view on every settle
 * @param {string} options.elementId id of the element that IS this surface
 * @param {boolean} [options.includeModels] the activation read needs discovery
 * @param {Function} [options.onActivate] optional owner-action override
 * @returns {Function} one disposer releasing the subscription and the listeners
 */
export function bindStatusSurface(store, {
    listener = () => {},
    elementId = '',
    includeModels = false,
    onActivate = null,
    doc = () => (typeof document === 'undefined' ? null : document),
    win = () => (typeof window === 'undefined' ? null : window),
    activationEvents = SURFACE_ACTIVATION_EVENTS,
} = {}) {
    const getDoc = typeof doc === 'function' ? doc : () => doc;
    const getWin = typeof win === 'function' ? win : () => win;
    const visible = () => {
        if (!elementId) return true;
        const el = getDoc()?.getElementById?.(elementId);
        return Boolean(el) && el.offsetParent != null && !isLeaving(el);
    };
    const disposers = [store.subscribe(listener, { visible })];
    const target = getWin();
    if (target && typeof target.addEventListener === 'function') {
        // Activation is judged by the SAME predicate, so a tab that is not this
        // surface's tab costs nothing and this surface needs no name for its own.
        const activationAction = typeof onActivate === 'function'
            ? onActivate
            : () => store.lazyRefresh ? store.lazyRefresh({ includeModels }) : store.refresh({ includeModels });
        const onActivated = () => { if (visible()) return activationAction(); };
        for (const name of activationEvents) {
            target.addEventListener(name, onActivated);
            disposers.push(() => target.removeEventListener(name, onActivated));
        }
    }
    return () => {
        for (const dispose of disposers.splice(0)) {
            try { dispose(); } catch (err) { /* a broken disposer must not block the rest */ }
        }
    };
}

/**
 * Refresh with a bounded wait: resolve when the read settles OR after
 * `beatMs`, whichever comes first — the refresh itself always runs to
 * completion and notifies subscribers/surfaces when it lands. For callers on
 * a user-facing critical path (the Settings Save flow) that want the settled
 * snapshot when it is cheap (warm daemon) but must not wait out a cold
 * daemon's wake-and-discover walk. The losing timer is cleared so a settled
 * refresh leaves nothing holding a node test-runner's loop open.
 */
export function boundedStatusRefresh(store, { includeModels = true, beatMs = 2000 } = {}) {
    const refresh = Promise.resolve(store.refresh({ includeModels })).catch(() => {});
    let timer = null;
    const beat = new Promise((resolve) => { timer = setTimeout(resolve, beatMs); });
    return Promise.race([refresh, beat]).finally(() => { if (timer) clearTimeout(timer); });
}

/**
 * The one sentence for "Claudexor is being made ready", phased by what is
 * actually happening: the runtime manager's status projection distinguishes
 * installing from ready, and the daemon aggregate says whether the engine is
 * serving — printing "Installing or checking" when the payload names the
 * phase made a minutes-long first install indistinguishable from a
 * sub-second probe. An absent or unread payload answers the honest generic:
 * this caller IS mid-check, it just has no phase evidence yet.
 */
export function claudexorPreparationLine(payload, { installing = '' } = {}, format = preparationEnglish) {
    const daemon = payload?.daemon || {};
    const runtime = daemon.runtime || {};
    const state = String(runtime.state || '');
    const checking = () => format('Checking Claudexor…');
    if (daemon.ownership_problem) {
        // Checked before EVERY positive phase claim: ensure_running refuses a
        // foreign daemon home, so neither an install nor a start proceeds on
        // this payload however the runtime projection reads — the accounts
        // panel carries the ownership sentence itself.
        return checking();
    }
    if (state === 'installing') {
        return runtime.target_version ? format('Installing Claudexor {version}…', { version: runtime.target_version })
            : format('Installing Claudexor…');
    }
    if (state === 'ready' && String(daemon.state || '') === 'stale' && (daemon.self_started || !daemon.silent)) {
        // POSITIVE knowledge only: 'stale' is the producer's own "installed,
        // engine idle, starts automatically" verdict. A partially failed
        // fan-out rewrites a LIVE daemon's aggregate to 'unreachable' while
        // preserving the runtime projection, so anything but 'stale' falls to
        // the generic — never a "Starting…" claim about an engine that may
        // already be serving, as one that another process started and that
        // answers too late (`silent`).
        return format('Starting the Claudexor daemon…');
    }
    // A sign-in whose program was read absent may install it first, on the engine's own host (its control is
    // loopback-only); nothing says it is installing yet: the engine may first ask for an account's name.
    return installing ? format('Connecting {program}; if it is still missing where Claudexor runs, it is installed first…', { program: installing })
        : checking();
}

// Ordinary consumers supply English to the DOM overlay; the login card formats before writing its volatile slot.
const preparationEnglish = (text, values = {}) => Object.entries(values)
    .reduce((line, [key, value]) => line.replace(`{${key}}`, () => value), text);

// Fixed startup reasons from claudexor_ca.py. Never echo an unrecognized refusal value.
const EXTRA_CERTIFICATE_REFUSAL_WORDS = new Map([
    ['not_a_full_path', 'This is a relative path. Enter the full path to the PEM file in Settings.'],
    ['file_unreadable', 'Could not read the PEM file. Check that it exists and is readable.'],
    ['not_a_certificate_file', 'Could not read the file as a PEM certificate bundle. Re-export the CA certificates as PEM.'],
    ['unsupported_block', 'The file contains an unsupported block. Re-export it with only CERTIFICATE blocks.'],
    ['byte_order_mark', 'The PEM file contains a UTF-8 marker (BOM). Save it as UTF-8 without a BOM.'],
    ['not_plain_certificate', 'A CERTIFICATE block is missing or malformed. Re-export the CA certificates as standard PEM.'],
    ['check_unavailable', 'Could not check the bundle at startup. Verify the bundle setting, then restart Claudexor to retry.'],
]);

const EXTRA_CERTIFICATE_VARIABLES = ['NODE_EXTRA_CA_CERTS', 'CODEX_CA_CERTIFICATE', 'SSL_CERT_FILE'];

/** What our own start gave or kept; an attach, a stop or no setting claims nothing. */
export function extraCertificateDiagnostic(ca) {
    const names = (value) => Array.isArray(value) ? EXTRA_CERTIFICATE_VARIABLES.filter((name) => value.includes(name)) : [];
    const kept = names(ca?.kept);
    const detail = ca?.refused
        ? EXTRA_CERTIFICATE_REFUSAL_WORDS.get(ca.refused) ?? 'The reason is unknown. Check the Extra certificate bundle in Settings.'
        : names(ca?.given).filter((name) => name !== 'SSL_CERT_FILE').map((name) => `Given as ${name}.`).join(' ');
    return [detail, kept.length ? `Kept from the environment: ${kept.join(', ')}.` : ''].filter(Boolean).join(' ');
}
