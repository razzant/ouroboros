// Agent login cards — the host-neutral controller + view (phase 2 seam).
//
// «Красота-сначала»: the card is LINK-FIRST — the engine disclosures the sign-in URL (and a one-time
// code for the codex device flow) through the job snapshot's transient overlay; "Open sign-in link" +
// copy affordances + a live state line render first. A job that also accepts user input (the claude
// OAuth paste-code, disclosure flow `oauth_url_input`) shows an ALWAYS-VISIBLE code entry: claude's CLI
// only asks for the code when the browser cannot reach its localhost callback, so the input is
// OPTIONAL by design — the callback may complete on its own. The copy-paste `claudexor setup attach …`
// command survives ONLY as a collapsed Advanced affordance for engines that predate the disclosure
// modes or jobs whose link never arrives — never the primary UI; no terminal panel exists here, and
// none may be added. Shape selection keys on the disclosure's typed FLOW (url-only `oauth_url`/
// `chatgpt` vs `oauth_url_input`; 3.3.7 final contract) — no harness-name branches, no boolean sidecar. ChatGPT's program
// alone has a choice of way, its ordinary page or a code: the desktop app starts with the page, every other surface with the
// code, and each stands one press from the other (`loginWay`, harness_login_facts.js).
//
// Shared by the Providers tab and the onboarding wizard, so both inherit every fix. Start, Retry and
// Close run through one ordered queue; a new login begins only once release of the previous job is
// proven (`loginReleaseProven`) — a 2xx cancel alone is not proof. Full mode adds paste-code input and
// the delayed Advanced fallback; compact mode exposes any available attach command directly; an
// explicit external terminal continuation is direct in both. Both report authentication only. Pure
// helpers up top are node-tested without a DOM; the facts a card reads off its job (its face, live line,
// verdict words and offers) are harness_login_facts.js's.

import { restoreFocusWithoutReveal } from './scroll_fade.js';
import { apiFetch } from './api_client.js';
import { harnessAccountIdentityMarkup } from './harness_presentation.js';
import { fmt } from './i18n.js';
import {
    accountLoginOutcome,
    accountRows,
    claudexorPreparationLine,
    claudexorStatus,
    familyLabel,
} from './claudexor_status_store.js';
import {
    LOCATION_UNAVAILABLE_SIGNIN_NOTE,
    UNCONFIRMED_ROW_TEXT,
    UNCONFIRMED_TEXT,
    attachFallbackDue,
    attachShellLabel,
    deviceCodeDisclosure,
    externalTerminalActionAvailable,
    jobDetail,
    jobStateSummary,
    loginCardFace,
    loginCodeAvailable,
    loginEndUnexplained,
    loginFailureText,
    loginPollContactLost,
    loginRetryAvailable,
    loginStatusLine,
    loginWay,
    otherLoginFlow,
    otherWayOffered,
    startingLoginFlow,
} from './harness_login_facts.js';
import { copyTextWithToast, openExternalViaHostBridge, shellBridgeApi } from './ui_helpers.js';
import { showToast } from './toast.js';
import { escapeHtmlAttr as escapeHtml, safeExternalHrefAttr } from './utils.js';
import { normalizeProfileName, profileNameSubmission } from './harness_profile_names.js';
import { attachFallbackHtml, codeEntryHtml, externalCommandHtml, loginEngineDetails, loginWaysHtml, profileNameEntryHtml, signInLinkHtml } from './harness_login_steps.js';
import { observedAccount, observedActionsHtml, observedActiveState, observedAnswer, observedEnded,
    observedFits, observedHeadHtml, observedHeld, observedLeftOpen, observedLogin, observedPending, observedRequest,
    observedStart, observedUncertain } from './harness_login_observed.js';

const JOB_POLL_MS = 3000;
export const JOB_POLL_MAX_DELAY_MS = 30000;
export const JOB_POLL_GIVE_UP_FAILURES = 10;

export const LOGIN_CARD_FULL = 'full';
export const LOGIN_CARD_COMPACT = 'compact';
export const SIGN_IN_SCOPE_NOTE = 'Sign-in does not verify main-chat support or agent execution.';
// Volatile-word masks of a standing card (paintCard): control characters, spelled as escapes (see begin()'s note).
const SLOT_MASKS = { deviceCode: '\u0001device-code\u0002', state: '\u0001state-line\u0002' };
const DISCLOSURES = ['data-login-advanced', 'data-login-engine-said'];

// ---------------------------------------------------------------------------
// Pure helpers.
// ---------------------------------------------------------------------------

// #125: job-poll pacing over CONSECUTIVE failures (a successful read — any
// parsed snapshot, pending included — resets the counter): 3s while healthy,
// exponential backoff 6/12/24/30…s capped at 30s while the daemon is not
// answering, and after 10 consecutive failures the chain gives up (~4 min)
// instead of hammering a dead daemon forever.
export function nextJobPollDelay(consecutiveFailures) {
    const failures = Math.max(0, Number(consecutiveFailures) || 0);
    if (failures >= JOB_POLL_GIVE_UP_FAILURES) return { delayMs: 0, giveUp: true };
    return {
        delayMs: Math.min(JOB_POLL_MS * 2 ** failures, JOB_POLL_MAX_DELAY_MS),
        giveUp: false,
    };
}

// The profile-name contract (the engine's registration slug and the
// loop-until-stable submission form) lives in harness_profile_names.js — the
// job-lifecycle module does not own naming. Re-exported here so this module's
// established import path stays valid.
export { normalizeProfileName, profileNameSubmission };

// The facts a card reads off its job are defined once, in harness_login_facts.js.
// This module stays the entry point in use for them (its tests and the card
// gallery import them from here), so they are re-exported, never redefined.
export {
    ATTACH_FALLBACK_MS,
    LOCATION_UNAVAILABLE_SIGNIN_NOTE,
    UNCONFIRMED_ROW_TEXT,
    UNCONFIRMED_TEXT,
    attachFallbackDue,
    attachShellLabel,
    deviceCodeDisclosure,
    externalTerminalActionAvailable,
    failureText,
    jobDetail,
    jobStateSummary,
    loginCardFace,
    loginInputSupport,
    loginRetryAvailable,
    loginStatusLine,
} from './harness_login_facts.js';

// Job-failure reasons a stale post-login verification read can fabricate:
// codex clears its auth store when a login STARTS, so a probe in that window
// reads "not logged in" while the vendor login is succeeding — the owner's
// codex login SUCCEEDED while the card said "Login failed · completed". These
// verdicts are re-checked against live account status before the card is
// allowed to say "failed".
export const VERIFY_RACE_REASONS = ['capability_verification_failed', 'auth_not_ready'];

export function loginVerdict(envelope) {
    // State and verdict must never contradict: a non-terminal job has NO
    // verdict, a succeeded job is success, and a failed job is only a final
    // failure when its typed outcome reason is one no verification race can
    // fabricate. Everything else is 'recheck' — judged by live account
    // status, not by one stale read.
    const summary = jobStateSummary(envelope);
    if (!summary.terminal) return { kind: 'pending', reason: '' };
    const reason = terminationReason(envelope);
    const released = loginReleaseProven(envelope);
    if (reason === 'termination_unconfirmed') {
        return released
            ? { kind: 'reconciled', reason }
            : { kind: 'recovery', reason };
    }
    if (summary.succeeded) return { kind: 'success', reason: '' };
    const outcome = envelope?.job?.outcome || {};
    const verdictReason = String(outcome.reason || '') || summary.state;
    if (summary.state === 'failed'
        && (!outcome.reason || VERIFY_RACE_REASONS.includes(String(outcome.reason)))) {
        return { kind: 'recheck', reason: verdictReason };
    }
    return { kind: 'failure', reason: verdictReason };
}

export async function submitLoginInput(jobId, value, { fetchImpl = apiFetch } = {}) {
    // ONE code line to the engine via the gateway proxy. Typed non-2xx
    // answers keep their meaning: 404 is a capability gap (`degraded` — the
    // engine predates the route, or reaped the job) and 409 is a typed input
    // CONFLICT (`conflict` carries the engine's code:
    // setup_input_not_applicable = the callback already completed and no code
    // is needed; setup_input_already_submitted = a repeat the server, being
    // authoritative over our double-submit guard, refused). Neither is a raw
    // error — the card maps both to friendly copy.
    try {
        const resp = await fetchImpl(`/api/claudexor/login/${encodeURIComponent(jobId)}/input`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ value }),
        });
        const data = await resp.json().catch(() => ({}));
        if (resp.ok) return { ok: true, degraded: false, conflict: '', error: '' };
        if (resp.status === 404) {
            return { ok: false, degraded: true, conflict: '', error: String(data.error || 'input not supported') };
        }
        if (resp.status === 409) {
            return { ok: false, degraded: false, conflict: String(data.code || 'conflict'), error: String(data.error || 'input conflict') };
        }
        return { ok: false, degraded: false, conflict: '', error: String(data.error || `HTTP ${resp.status}`) };
    } catch (error) {
        return { ok: false, degraded: false, conflict: '', error: String(error?.message || error) };
    }
}

export const CONFIRM_POLL_MS = 2500;
export const CONFIRM_ATTEMPTS = 4;

// The host fences pre-settlement reads. The client must also have accepted an answered roster begun
// after its own ticket; the ordinary refresh can return a held snapshot even on transport success.
const accountsSince = (store, since) => store?.accountsKnown && store.newer?.('accounts', since)
    && store.snapshot?.facets?.accounts?.stale !== true ? store.snapshot : null;

export async function confirmLoginLive(harness, profileId, {
    store = claudexorStatus, attempts = CONFIRM_ATTEMPTS, delayMs = CONFIRM_POLL_MS,
    sleepImpl = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
    isStale = () => false,
    // The read seam. It goes through the SHARED store by default, so the
    // account rows this re-check consults are the very rows on screen — one
    // request, one truth: a roster read begun after `since` (the store ticket
    // taken when the job was seen settled), never a held, failed or discarded
    // one that may predate the sign-in (#793). Tests inject a direct reader.
    readStatus = null, since = 0,
} = {}) {
    // The verify-race re-check: briefly re-poll live account status and let
    // IT decide, instead of declaring failure off the job's one stale
    // verification read. A login ('passed') or Google's refusal of the account
    // where it runs ('refused') answers; bounded, it returns the last payload
    // so the caller can refresh the rows from the same reads.
    const read = typeof readStatus === 'function'
        ? readStatus
        : async () => {
            await store.refresh({ afterCurrent: true });
            return accountsSince(store, since);
        };
    let payload = null;
    for (let attempt = 0; attempt < attempts; attempt += 1) {
        if (attempt > 0) await sleepImpl(delayMs);
        if (isStale()) return { confirmed: false, stale: true, payload };
        try {
            const data = await read();
            if (isStale()) return { confirmed: false, stale: true, payload };
            if (data) {
                payload = data;
                const outcome = accountLoginOutcome(data, harness, profileId, { requireCurrent: true });
                if (outcome) return { confirmed: outcome === 'passed', outcome, stale: false, payload };
            }
        } catch (err) { /* transient; the next attempt retries */ }
    }
    return { confirmed: false, outcome: '', stale: false, payload };
}

export function resolvedJobProfileId(envelope) {
    // The profile a login job REALLY targets, read off the job's own record.
    // The engine resolves an empty family's login onto its bootstrap registry
    // row (plan §K.4) — `claude-default`, or another id such as
    // `claude-default-2` when that one is taken — and the job record names it,
    // so the verify-race asks about THAT row and no sibling. A job naming no
    // profile leaves '', which no row answers to: never a confirmation. A
    // named login's job names the same profile the card started with.
    const raw = envelope?.job?.profileId;
    return typeof raw === 'string' ? raw : '';
}

export function pollResponseApplies(captured, current, resumedVerdict = null) {
    // Whether a poll answer may still be written onto the card. It belongs to
    // the job it was captured for (`captured === current`: the card may have
    // been closed, or reopened for another account, while the request was in
    // flight) and only while that job is UNSETTLED — a verdict, or the live
    // re-check that decides one, has already taken the card. The only verdict an
    // explicitly restarted passive read can replace is its own lost-contact verdict.
    // Pure so the ordering rule is asserted without a DOM or a timer.
    return Boolean(captured) && captured === current
        && (!captured.verdict || captured.verdict === resumedVerdict) && !captured.confirming;
}

export const LOGIN_CUSTODY_RELEASED = 'released';
export const LOGIN_CUSTODY_RETAINED = 'retained';
export const LOGIN_CUSTODY_UNKNOWN = 'unknown';

function isJobEnvelope(value) {
    return Boolean(value && typeof value === 'object' && !Array.isArray(value)
        && value.job && typeof value.job === 'object' && !Array.isArray(value.job));
}

function hasJobState(value) {
    return isJobEnvelope(value) && Boolean(jobStateSummary(value).state);
}

function terminationReason(envelope) {
    return String(envelope?.job?.outcome?.reason || '');
}

/** The one proof predicate used by Start, Close, dispose, cancel and reconcile. */
export function loginReleaseProven(envelope, { absent = false } = {}) {
    if (absent) return true;
    const summary = jobStateSummary(envelope);
    if (!summary.terminal) return false;
    if (terminationReason(envelope) !== 'termination_unconfirmed') return true;
    return String(envelope?.job?.terminationReconciliation?.status || '') === 'empty';
}

function custodyResult(envelope, { absent = false, error = '', code = '', requiredActions = [] } = {}) {
    if (loginReleaseProven(envelope, { absent })) {
        return { status: LOGIN_CUSTODY_RELEASED, envelope: isJobEnvelope(envelope) ? envelope : null,
            absent, error, code, requiredActions };
    }
    if (hasJobState(envelope)) {
        return { status: LOGIN_CUSTODY_RETAINED, envelope, absent: false,
            error, code, requiredActions };
    }
    return { status: LOGIN_CUSTODY_UNKNOWN, envelope: null, absent: false,
        error, code, requiredActions };
}

/**
 * Cancel a login job and preserve the daemon's custody evidence. A 2xx alone
 * proves nothing: its canonical job body decides released versus retained;
 * malformed success and transport failures remain explicitly unknown.
 */
export async function cancelLoginJob(jobId, fetchImpl = apiFetch) {
    if (!jobId) return custodyResult(null, { absent: true });
    try {
        const resp = await fetchImpl(`/api/claudexor/login/${encodeURIComponent(jobId)}`, { method: 'DELETE' });
        if (resp?.status === 404 || resp?.status === 410) {
            return custodyResult(null, { absent: true });
        }
        let data = null;
        try { data = await resp?.json?.(); } catch (error) { /* malformed body stays unknown */ }
        if (!resp?.ok) {
            return custodyResult(null, { error: String(data?.error || `HTTP ${resp?.status || 0}`) });
        }
        return custodyResult(data);
    } catch (error) {
        return custodyResult(null, { error: String(error?.message || error) });
    }
}

export async function reconcileLoginJob(jobId, fetchImpl = apiFetch) {
    if (!jobId) return custodyResult(null);
    try {
        const resp = await fetchImpl(`/api/claudexor/login/${encodeURIComponent(jobId)}/reconcile`, {
            method: 'POST',
        });
        if (resp?.status === 404 || resp?.status === 410) {
            return custodyResult(null, { absent: true });
        }
        let data = null;
        try { data = await resp?.json?.(); } catch (error) { /* malformed body stays unknown */ }
        const error = String(data?.error || (resp?.ok ? '' : `HTTP ${resp?.status || 0}`));
        const code = String(data?.code || '');
        const requiredActions = Array.isArray(data?.required_actions)
            ? data.required_actions.map(String) : [];
        if (resp?.status === 409) {
            return { status: LOGIN_CUSTODY_RETAINED, envelope: null, absent: false,
                error, code, requiredActions };
        }
        if (!resp?.ok) return custodyResult(null, { error, code, requiredActions });
        return custodyResult(data, { error, code, requiredActions });
    } catch (error) {
        return custodyResult(null, { error: String(error?.message || error) });
    }
}

export function loginCardHtml(active, nowMs = Date.now(), {
    mode = LOGIN_CARD_FULL, statusPayload = null, slotMask = false, refused = false, requestedRefusal = null, inApp = false,
    heading = harnessAccountIdentityMarkup,
} = {}) {
    // The card's whole body as a STRING — pure, so every face is asserted in node without a DOM: the unsafe-URL refusal,
    // the unconfirmed re-check, and the rule that a verdict silences the live status line.
    // `refused` alters earlier steps and advice only from a roster read begun after the verdict (#793).
    // `requestedRefusal` applies only to a new connect, never to the followed job's own steps.
    if (!active) return '';
    const compact = mode === LOGIN_CARD_COMPACT;
    const summary = jobStateSummary(active.envelope || {});
    const disclosure = deviceCodeDisclosure(active.envelope || {});
    const face = loginCardFace(active);
    // A settled verdict that proved no sign-in: the job failed, or its re-check ran out.
    const unproven = active.verdict?.kind === 'failure' || active.verdict?.kind === 'unconfirmed';
    const retry = !refused && loginRetryAvailable(active);
    const retryRefused = refused || Boolean(requestedRefusal);
    // Beside a verdict the card no longer follows its job (it settled, polling lost contact or stopped, or the job is
    // gone): the job's sign-in instructions are its last snapshot's, and with that refusal no next step: no link or
    // code, no code to paste, no terminal command. The card's own refused verdict says so before any later read can.
    // A cancel-failure note keeps them while the job may still be live; a start that is cancelling this job withdraws them.
    const lapsed = active.switching || (refused && Boolean(active.verdict)) || active.verdict?.kind === 'refused';
    // NOT .panel-card: that class lives in onboarding.css, which the settings
    // pages never load — the card rendered with no frame at all (finding #4).
    const bits = [`<div class="harness-login-card" data-login-card data-login-mode="${escapeHtml(compact ? LOGIN_CARD_COMPACT : LOGIN_CARD_FULL)}">`,
        `<h4>Connect <span data-i18n-skip>${heading(active.harness, { label: active.familyLabel, profile: observedAccount(active) })}</span></h4>`];
    bits.push(observedHeadHtml(active, face === 'device' && Boolean(safeExternalHrefAttr(disclosure.url)), requestedRefusal));
    if (face === 'error') {
        bits.push(`<div class="settings-inline-note" data-tone="error" data-i18n-skip>${escapeHtml(active.error)}</div>`);
        for (const action of active.maintenanceProblem ? active.requiredActions || [] : []) {
            bits.push(`<div class="settings-inline-note" data-login-required-action data-i18n-skip>${escapeHtml(action)}</div>`);
        }
        if (retry) {
            bits.push('<button type="button" class="btn btn-primary" data-login-retry>Try again</button>');
        }
    } else if (face === 'name') {
        // The engine's typed refusal of the default login is this family's ordinary first step, not
        // an error: name an account (the Add-account dialog's validation) and start the NAMED login
        // through the same standard flow. The engine's own sentence stays verbatim under Details.
        const lead = fmt('{family} keeps each account under its own name.', { family: active.needsProfile.familyLabel || active.harness });
        bits.push(`<div class="settings-inline-note" data-login-name-lead data-i18n-fmt>${escapeHtml(lead)}</div>`,
            profileNameEntryHtml(active.profileNameNote), loginEngineDetails(active.needsProfile.message));
    } else if (face === 'device' && !lapsed) {
        // LINK-FIRST: the prominent action is opening the disclosed sign-in URL, with an explicit copy
        // affordance; signInLinkHtml renders no link at all for anything but http/https.
        bits.push(signInLinkHtml(disclosure, disclosure.code && (slotMask ? SLOT_MASKS.deviceCode : escapeHtml(disclosure.code)), inApp));
    }
    // The live state line and the verdict are mutually exclusive by
    // construction (loginStatusLine answers '' on a terminal job), so the
    // card can never say two contradicting things at once. The verdict slot
    // ALSO silences it explicitly: once a verdict (or its re-check) owns the
    // card, a snapshot that still reads pending — a poll response captured
    // before the job settled — must not print "Waiting for the sign-in link…"
    // underneath "Signed in.".
    if (active.switching && face !== 'error') {
        bits.push('<div class="settings-inline-status" data-tone="muted" data-login-switching>Switching…</div>');
    } else if (face !== 'error' && face !== 'name' && !active.verdict && !active.confirming
        && !(active.observed && active.custodyStatus === LOGIN_CUSTODY_UNKNOWN)) {
        const line = active.preparingRuntime
            ? claudexorPreparationLine(statusPayload, active, fmt)
            : loginStatusLine(active.envelope || {});
        if (line) bits.push(`<div class="settings-inline-status" data-tone="muted" data-login-state${active.preparingRuntime ? ' data-i18n-fmt' : ''}>${slotMask ? SLOT_MASKS.state : escapeHtml(line)}</div>`);
    }
    // Shape 2: the ALWAYS-VISIBLE paste-code entry for a job whose disclosure
    // flow is `oauth_url_input`. Claude's CLI prompts for the code only when
    // the browser cannot reach its localhost callback (e.g. the browser is on
    // another device), and this UI cannot observe that prompt — so the field
    // is unconditional while the job awaits the user, with the hint carrying
    // both the "if" and the optionality (no code is needed when the callback
    // completes on its own).
    if (!compact && !lapsed && loginCodeAvailable(active, refused)) {
        bits.push(codeEntryHtml(active, active.inputBusy || active.inputSent));
    }
    // The verdict: success, a REAL failure with its typed reason, or the
    // in-between "confirming" state while live account status is re-checked.
    if (active.confirming) {
        const text = active.verdict?.kind === 'recovery'
            ? 'Checking whether the previous sign-in process stopped…'
            : 'Confirming the sign-in…';
        bits.push(`<div class="settings-inline-status" data-tone="muted" data-login-verdict>${text}</div>`);
    } else if (face === 'recovery') {
        bits.push(`<div class="settings-inline-status" data-tone="warn" data-login-verdict>
            Claudexor could not prove the previous sign-in process stopped, so it will not start another one yet.
        </div>`);
        const local = active.verdict?.localDetail;
        const detail = local ? fmt(local) : active.verdict?.detail;
        if (detail) bits.push(`<div class="settings-inline-note" data-login-detail ${local ? 'data-i18n-fmt' : 'data-i18n-skip'}>${escapeHtml(detail)}</div>`);
        if (!compact) {
            bits.push('<button type="button" class="btn btn-primary" data-login-reconcile>Check again</button>');
        }
    } else if (face === 'reconciled') {
        // Beside Google's refusal no new sign-in is offered, so nothing is said to be unblocked (#793).
        const words = active.observed && active.absent ? 'This sign-in job is no longer available.'
            : retryRefused ? 'The previous sign-in process has stopped.'
                : 'The previous sign-in process is no longer blocking a new sign-in.';
        bits.push(`<div class="settings-inline-status" data-tone="${active.observed && active.absent ? 'muted' : 'ok'}" data-login-verdict>${words}</div>`);
        if (!compact && !retryRefused) {
            bits.push('<button type="button" class="btn btn-primary" data-login-retry>Connect again</button>');
        }
    } else if (face === 'unavailable') {
        const advice = refused ? '' : ' Refresh the account status before trying again.';
        bits.push(`<div class="settings-inline-status" data-tone="muted" data-login-verdict>This sign-in job is no longer available.${advice}</div>`);
    } else if (active.verdict?.kind === 'success') {
        bits.push(`<div class="settings-inline-status" data-tone="ok" data-login-verdict>Signed in.</div>
            <div class="settings-inline-note" data-login-scope>${SIGN_IN_SCOPE_NOTE}</div>`);
    } else if (active.verdict?.kind === 'failure') {
        bits.push(`<div class="settings-inline-status" data-tone="error" data-login-verdict data-i18n-fmt>${escapeHtml(loginFailureText(active))}</div>`);
    } else if (active.verdict?.kind === 'unconfirmed') {
        // The re-check window closed without the row appearing. Unknown, not
        // failed — worded so the owner looks where the answer actually lands.
        bits.push(`<div class="settings-inline-status" data-tone="warn" data-login-verdict>${escapeHtml(refused ? UNCONFIRMED_ROW_TEXT : UNCONFIRMED_TEXT)}</div>`);
    } else if (active.verdict?.kind === 'refused') {
        // What the read after this sign-in said, in the past tense: the account row says what holds now (#793).
        bits.push('<div class="settings-inline-status" data-tone="warn" data-login-verdict>Signed in, but Google refused this account in this location.</div>');
    }
    // A settled non-success verdict in COMPACT mode still offers the retry the
    // mode promises; in full mode the account row's own Connect button is the
    // retry, exactly as today. Google's refusal of the account (the refused
    // verdict, or a later read) leaves nothing to retry (#793).
    // ChatGPT's sign-in has a second way, and beside its failure both stand here in either mode.
    if (otherWayOffered(active, retry)) {
        bits.push(loginWaysHtml(active, inApp));
    } else if (compact && unproven && retry) {
        bits.push('<button type="button" class="btn btn-primary" data-login-retry>Try again</button>');
    }
    // …and beside that verdict, the engine's own explanation. The two verdict
    // texts above are FIXED constants (deliberately: one is a category, the
    // other an honest "unknown"), so without this line a settled login says
    // nothing about WHY — the daemon's sentence lived in the snapshot and was
    // rendered nowhere. Only for a settled failure or unconfirmed verdict:
    // beside "Signed in." a stale message would contradict the outcome, beside
    // Google's refusal the account row already says its words (#793), and
    // while the job is pending the live status line already owns the card.
    if (!compact && unproven) {
        // The client describes a lost read; the daemon's own words stay untranslated.
        const detail = jobDetail(active.envelope || {});
        // A later read typing that refusal (#793) leaves the engine's sentence whole as the job's record, collapsed under
        // a past-tense summary: it may still advise a recheck or another sign-in, which no longer helps, and it is never
        // parsed for that.
        if (loginPollContactLost(active)) {
            bits.push(`<div class="settings-inline-note" data-login-detail data-i18n-fmt>${escapeHtml(fmt('Lost contact with the sign-in job — the sign-in may still have completed.'))}</div>`);
        } else if (detail && refused) {
            bits.push(`<details class="harness-advanced" data-login-engine-said><summary>Earlier sign-in details</summary><p data-i18n-skip>${escapeHtml(detail)}</p></details>`);
        } else if (detail && loginEndUnexplained(active)) {
            bits.push(loginEngineDetails(detail));
        } else if (detail) {
            bits.push(`<div class="settings-inline-note" data-login-detail data-i18n-skip>${escapeHtml(detail)}</div>`);
        }
    }
    // An explicit external-terminal continuation exposes its usable command
    // immediately in both render modes; compact also exposes any attach-capable
    // job directly because it has no Advanced wrapper. This is inert copy-paste
    // text for the labelled shell, never an embedded terminal.
    const directExternal = !!active.attachCommand && !summary.terminal
        && (active.transport === 'client_pty' || compact);
    // The demoted attach fallback: a collapsed Advanced affordance, only when
    // due (engine predates the disclosure modes, or no link within the
    // window) and only while the job can still be attached.
    const advanced = !compact && !directExternal && !summary.terminal && attachFallbackDue(active, nowMs);
    const external = externalTerminalActionAvailable(active);
    if (external && !refused && active.verdict?.kind !== 'refused') {
        bits.push(`
            <div class="settings-inline-note" data-login-external-action>
                This sign-in cannot use the in-app terminal transport on this host.
            </div>
            <button type="button" class="btn btn-primary" data-login-external-terminal>Continue in external terminal</button>
        `);
    } else if ((retryRefused && face === 'reconciled') || (refused && active.verdict?.kind !== 'refused'
        && (face === 'error' || external || (compact && unproven) || (lapsed && (face === 'device' || directExternal || advanced))))) {
        // Explain the withheld offer; the refused verdict says it itself.
        bits.push(`<div class="settings-inline-note" data-tone="warn" data-login-refusal-reason data-i18n-fmt>${escapeHtml(requestedRefusal?.text || fmt(LOCATION_UNAVAILABLE_SIGNIN_NOTE))}</div>`);
    }
    if (directExternal && !lapsed) {
        bits.push(externalCommandHtml(active.attachCommand, attachShellLabel(active.attachShell)));
    }
    if (advanced && !lapsed) {
        bits.push(attachFallbackHtml(active, attachShellLabel(active.attachShell)));
    }
    bits.push(observedActionsHtml(active));
    if (!compact) {
        // A pressed Close queues behind the in-flight start transition (C7) —
        // possibly for a whole runtime install. The press must ANSWER at once,
        // or a working control reads as a dead one (owner report, 2026-08-27).
        bits.push(`<button type="button" class="btn btn-default" data-login-dismiss${active.closing ? ' disabled' : ''}>${active.closing ? 'Closing…' : 'Close'}</button>`);
    }
    bits.push('</div>');
    return bits.join('');
}

export function preserveCardFocus(host, swap, doc = typeof document === 'undefined' ? null : document) {
    // A changed answer replaces the card's DOM, and the replacement used to drop
    // the caret out of the paste-code field mid-typing, or the keyboard out of
    // Submit once the owner tabbed there. Every card control is named by its own
    // data attribute: the focused one, with any selection, is restored onto the
    // control that replaced it — the same command, never a different one. The
    // controller passes no `doc` for another job's card.
    const prior = doc ? doc.activeElement : null;
    const marker = prior && host.contains?.(prior) && prior.getAttributeNames?.().find((name) => name.startsWith('data-'));
    const selection = marker && [prior.selectionStart, prior.selectionEnd ?? prior.selectionStart, prior.selectionDirection];
    swap();
    if (!marker) return;
    const next = host.querySelector?.(`[${marker}]`);
    if (!next || next.disabled) return;
    if (selection[0] != null) next.setSelectionRange?.(...selection);
    restoreFocusWithoutReveal(next);
}

// ---------------------------------------------------------------------------
// The controller. Owns the job lifecycle; the caller owns the DOM host.
// ---------------------------------------------------------------------------

/**
 * @param {object} options
 * @param {Element|Function} options.host  where the card renders (element or getter)
 * @param {object} [options.store]         the shared Claudexor status store
 * @param {string} [options.mode]          'full' | 'compact'
 * @param {Function} [options.fetchImpl]   transport
 * @param {Function} [options.onSettled]   called after a verdict lands / the card closes
 * @param {Function} [options.installing]  (harness) → a missing program's name: the sign-in installs it first, or ''
 * @param {Function} [options.signInWithheld] (harness) → the sentence that says a NEW sign-in must not start
 *   here (a program a current read finds absent and cannot install), or '': asked before every create, below.
 * @param {Function} [options.notify]      (sentence) a refusal said beside a sign-in that keeps running (a toast)
 * @param {Function} [options.onAnswer]    (harness) after each create answered (it may have installed the program)
 * @param {Function} [options.reveal]      () → a one-shot show(node) for an answer that arrives later, or null
 * @param {Function} [options.cardHtml]    `loginCardHtml`, or a host's own drawing with the same data attributes (setup's sheet)
 * @returns {object} controller with start/addAccount/close/render/dispose/detach
 *
 * LIFECYCLE CONTRACT (public — two sibling branches mount this):
 *   * `close()` and `dispose()` resolve to a typed custody result:
 *     `released`, valid still-held `retained`, or evidence-poor `unknown`.
 *     A 2xx status alone is never release proof.
 *   * Neither is ever DROPPED. Transitions queue and run in order, so a close that arrives during the create
 *     POST applies to the job that POST installs, never leaving a live job nobody cancels.
 *   * `detach()` is the narrow synchronous local exit: it starts no lifecycle
 *     request, clears timers/holds/host/active state, and permanently fences
 *     this controller. It does not turn retained/unknown custody into proof.
 *   * `start(harness, profileId)` signs in a saved account ('' = default), `addAccount(harness, name)` a new one.
 *     Both coalesce duplicate presses and recheck eligibility before cancel and create. Settings passes a one-shot
 *     `show(node)` as argument four: the same press may show the opening card or the first snapshot of a conflict.
 *   * A sign-in the card only follows (another of the agent's, found running by a refused create, #5499) ends only by
 *     its own Cancel sign-in: Close, dispose, detach and every start leave it alone. The same family waits for release.
 */
export function createLoginCardController({
    host,
    store = claudexorStatus,
    mode = LOGIN_CARD_FULL,
    fetchImpl = apiFetch,
    doc = () => (typeof document === 'undefined' ? null : document),
    now = () => Date.now(),
    preservePlace = paint => paint(),
    onSettled = () => {},
    installing = () => '', onAnswer = () => {},
    signInWithheld = () => '', notify = (sentence) => showToast(sentence, 'warn', { translate: false }),
    refuseDisabled = false, reveal = () => null, cardHtml = loginCardHtml,
} = {}) {
    const getHost = typeof host === 'function' ? host : () => host;
    const getDoc = typeof doc === 'function' ? doc : () => doc;
    const inApp = () => Boolean(shellBridgeApi(getDoc()?.defaultView));  // read at each use: the bridge appears after the page
    const ctl = {
        active: null,
        jobTimer: 0,
        transitionChain: Promise.resolve(),
        pendingStart: null,
        releaseHold: null,
        disposed: false,
        detachedStatus: null,
        roster: null,   // the LAST ANSWERED roster: harness\u0000profile -> disabled; null = unknown
    };
    let painted = {};   // the card node, job and markup of the last paint

    // The last answered roster plus confirmed edits to its rows, even during a read gap.
    // Null is unknown; an empty map is proved empty. This is not fresh authentication evidence.
    function captureRoster() {
        if (!(store?.accountsKnown || store?.hasAccountRoster)) return;
        ctl.roster = new Map(accountRows(store.snapshot || null).filter((row) => row.profile_id)
            .map((row) => [`${row.harness}\u0000${row.profile_id}`, row.enabled === false]));
    }

    function holdStatusPolling() {
        // A live login job keeps the shared status poll awake even when the
        // surface would otherwise be considered idle — the account rows are
        // exactly what the login is about to change.
        if (ctl.releaseHold || !store?.holdPolling) return;
        ctl.releaseHold = store.holdPolling('login-job');
    }

    function releaseStatusPolling() {
        if (!ctl.releaseHold) return;
        ctl.releaseHold();
        ctl.releaseHold = null;
    }

    function stopJobPolling() {
        if (ctl.jobTimer) clearTimeout(ctl.jobTimer);
        ctl.jobTimer = 0;
    }

    function stopAllPolling() {
        stopJobPolling();
        releaseStatusPolling();
    }

    // An emptied host retires the painted card with it: no detached node, job or draft outlives the close.
    function emptyHost(hostEl = getHost()) {
        if (hostEl) hostEl.innerHTML = '';
        painted = {};
    }
    const clearHost = () => preservePlace(() => emptyHost());

    // A bare subscription starts no reads. Runtime preparation and verdicts follow the rows; while following a
    // sign-in, a changed fact for the requested row affects only advice about starting another sign-in (#793).
    const releasePhaseFollow = store?.subscribe
        ? store.subscribe(() => {
            captureRoster();
            const active = ctl.active;
            if (active?.preparingRuntime || active?.verdict || active?.error
                || (observedPending(active) && refusalToStart(active.harness, active.observed.requested)?.text !== painted.requestedRefusal)) render();
        })
        : () => {};

    function render() {
        preservePlace(paintCard);
    }

    const locationRefused = (harness, profile) => Boolean(profile)
        && accountLoginOutcome(store?.snapshot, harness, profile) === 'refused';
    function refusalToStart(harness, { profile, named }) {
        if (locationRefused(harness, profile)) return { location: true, text: fmt(LOCATION_UNAVAILABLE_SIGNIN_NOTE) };
        const key = `${harness}\u0000${profile}`;
        const edit = store?.accountRosterEdit?.(harness, profile);
        const gone = !named && Boolean(profile) && (edit === 'removed' || (ctl.roster !== null && !ctl.roster.has(key)));
        const text = String(signInWithheld(harness, profile) || '')
            || (gone ? fmt('"{profile}" is no longer saved here. Add it again as a new account to sign it in.', { profile }) : '')
            || (refuseDisabled && (edit === 'disabled' || ctl.roster?.get(key) === true)
                ? fmt('"{profile}" is switched off here. Switch the account on before signing it in.', { profile }) : '');
        return text ? { text } : null;
    }
    const refusedAfterVerdict = (active) => Boolean((active.verdict || active.error)
        && store?.newer?.('accounts', active.verdictTicket) && locationRefused(active.harness,
            active.profile || (!active.observed && resolvedJobProfileId(active.envelope))));

    function paintCard() {
        const active = ctl.active;
        // A verdict or a cancel-failure note is dated at its first paint: it learns of Google's
        // refusal of the account only from roster reads begun after it (#793).
        if (active && (active.verdict || active.error) && active.verdictTicket === undefined) {
            active.verdictTicket = store?.ticket?.() ?? 0;
        }
        const hostEl = getHost();
        if (!hostEl) return;
        if (!active) { emptyHost(hostEl); return; }
        // Resolve at paint time: only a proven current catalog read may lend
        // its display name; a retained snapshot after a gap stays untrusted.
        active.familyLabel = familyLabel(active.harness, store?.snapshot || null, {
            catalogKnown: Boolean(store?.catalogKnown),
        });
        if (active.needsProfile) active.needsProfile.familyLabel = active.familyLabel;
        // A failed refresh RETAINS the prior snapshot and records the error; a
        // retained snapshot is not phase evidence, and rendering it kept a
        // positive "Installing…" claim alive off a dead read.
        const nowMs = now();
        const statusPayload = store?.error ? null : (store?.snapshot || null);
        const refused = refusedAfterVerdict(active);
        // Answer for the exact requested account (including unnamed starts), not the followed job's profile.
        const requestedRefusal = active.observed && (observedPending(active) || active.verdict?.kind === 'reconciled')
            ? refusalToStart(active.harness, active.observed.requested) : null;
        // A settled job carries no disclosure, so the card keeps what it said: the way its retry goes, and that there was a link.
        active.loginFlow = loginWay(active) || active.loginFlow;
        active.linkShown ||= Boolean(deviceCodeDisclosure(active.envelope));
        const options = { mode, statusPayload, refused, requestedRefusal, inApp: inApp() };
        const refusalText = requestedRefusal?.text;
        const markup = cardHtml(active, nowMs, options);
        // An answer that changes nothing leaves the DOM alone; one re-wording only this job's volatile slots
        // (SLOT_MASKS) leaves every control node alone too, so a held press survives the poll and its release
        // is one real click. Anything structural — another job, face or verdict — repaints the card instead.
        const sameJob = painted.active === active;
        const same = sameJob && painted.card && painted.card === hostEl.firstElementChild;
        painted.requestedRefusal = refusalText;
        if (same && painted.markup === markup) { writeInPlace(hostEl, active, statusPayload); return; }
        const masked = cardHtml(active, nowMs, { ...options, slotMask: true });
        if (same && painted.masked === masked) { painted.markup = markup; writeInPlace(hostEl, active, statusPayload); return; }
        // Read the previous job's actual disclosure state even if Setup replaced its host or toggle has not fired.
        if (sameJob) for (const marker of DISCLOSURES) {
            const old = (same ? hostEl : painted.card)?.querySelector?.(`[${marker}]`);
            if (old) (active.disclosures ||= {})[marker] = old.open;
        }
        const swap = () => { hostEl.innerHTML = markup; writeInPlace(hostEl, active, statusPayload); wireLoginCard(hostEl, active); };
        preserveCardFocus(hostEl, swap, same ? getDoc() : null);
        painted = { card: hostEl.firstElementChild, active, markup, masked, requestedRefusal: refusalText };
    }

    // In-place writes into a standing card, never re-mounting a control: drafts into their live fields (only
    // where they differ, so a caret never moves), the job's volatile words — one-time code, state line — into
    // the leaves the last full paint mounted, so a poll landing inside a press detaches nothing.
    function writeInPlace(hostEl, active, statusPayload) {
        const line = active.preparingRuntime ? claudexorPreparationLine(statusPayload, active, fmt)
            : loginStatusLine(active.envelope || {});
        for (const [selector, prop, text] of [['[data-login-code-input]', 'value', active.inputValue],
            ['[data-profile-name-input]', 'value', active.profileNameValue],
            ['[data-device-code]', 'textContent', deviceCodeDisclosure(active.envelope || {})?.code || ''],
            ['[data-login-state]', 'textContent', line]]) {
            const leaf = hostEl.querySelector?.(selector);
            if (leaf && text && leaf[prop] !== text) leaf[prop] = text;
        }
    }

    // A settled card repaints, asks the shared store for the rows it changed, and tells its host.
    function announceSettled(refresh = true) {
        render();
        if (refresh) store?.refresh?.({ afterCurrent: true });
        onSettled();
    }

    function withLoginTransition(fn) {
        // ONE QUEUE for EVERY login lifecycle transition (C7): start, close and
        // shutdown. Each transition is an async section that reads and replaces
        // ctl.active across awaits (create POST while jobId is still '';
        // cancel DELETE while a start could run), so they must not interleave.
        // Queued, never dropped (the LIFECYCLE CONTRACT): each one observes the
        // world the previous left, so a close applies to the job a create installed.
        const run = ctl.transitionChain.then(() => fn(), () => fn());
        ctl.transitionChain = run.then(() => {}, () => {});
        return run;
    }

    function wireLoginCard(hostEl, active) {
        // Changed controls need a fresh gesture; a volatile in-place paint keeps the same card and its controls.
        const card = hostEl.firstElementChild;
        const current = () => ctl.active === active && !ctl.disposed && !active.closing
            && getHost() === hostEl && hostEl.firstElementChild === card;
        const link = hostEl.querySelector('[data-open-signin]');
        link?.addEventListener('auxclick', event => { if (!current()) event.preventDefault(); });
        link?.addEventListener('click', (event) => {
            if (!current()) { event.preventDefault(); return; }
            if (event.defaultPrevented || (event.button != null && event.button !== 0)
                || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            event.preventDefault();
            const disclosure = deviceCodeDisclosure(active.envelope);
            if (!disclosure?.url) return;
            const doc = getDoc();
            void openExternalViaHostBridge(disclosure.url, {
                win: doc?.defaultView || window, doc,
            }).catch(error => showToast(fmt('Could not open sign-in link: {reason}', { reason: error?.message || error }),
                'error', { translate: false }));
        });
        // Each press requests a new job through C7; none stops the old poll before release is proved.
        const restart = (selector, transport, flow = () => active.loginFlow) => hostEl.querySelector(selector)?.addEventListener('click', () => {
            if (current()) return begin(active.harness, active.profile, transport, undefined, active.named, current, flow(active));
        });
        // Beside the note of a lost cancel the retry goes the way that was asked for.
        restart('[data-login-retry]', active.transport, () => (active.error && active.retryFlow) || active.loginFlow);
        restart('[data-login-external-terminal]', 'client_pty');
        restart('[data-login-other-way]', active.transport, otherLoginFlow);
        // Copy reads the latest in-place fact from the card on screen; the shared helper owns the fallback.
        const copyFact = (selector, text, okMessage) => hostEl.querySelector(selector)
            ?.addEventListener('click', () => current() && void copyTextWithToast(text(), { okMessage }));
        copyFact('[data-copy-signin-link]', () => deviceCodeDisclosure(active.envelope || {})?.url || '', 'Sign-in link copied.');
        copyFact('[data-copy-device-code]', () => deviceCodeDisclosure(active.envelope || {})?.code || '', 'Code copied.');
        copyFact('[data-copy-attach]', () => active.attachCommand || '', 'Command copied.');
        for (const marker of DISCLOSURES) {
            const disclosure = hostEl.querySelector(`[${marker}]`);
            if (disclosure && active.disclosures?.[marker]) disclosure.open = true;
        }
        const draftField = (selector, key, submit) => {
            const field = hostEl.querySelector(selector);
            field?.addEventListener('input', () => { if (current()) active[key] = field.value; });
            field?.addEventListener('keydown', (event) => {
                if (event.key === 'Enter') { event.preventDefault(); if (current()) submit(active); }
            });
        };
        draftField('[data-login-code-input]', 'inputValue', submitCodeFromCard);
        draftField('[data-profile-name-input]', 'profileNameValue', submitProfileNameFromCard);
        for (const [action, perform] of [['profile-name-submit', submitProfileNameFromCard], ['login-code-submit', submitCodeFromCard],
            ['login-reconcile', reconcile], ['login-cancel', cancelObserved], ['login-follow', followObserved]]) {
            hostEl.querySelector(`[data-${action}]`)?.addEventListener('click', () => current() && perform(active));
        }
        hostEl.querySelector('[data-login-dismiss]')?.addEventListener('click', () => {
            // A Close queued behind a runtime install still acknowledges the press immediately.
            if (!current()) return undefined;
            active.closing = true;
            render();
            return close(active).finally(() => {
                if (ctl.active === active && active.closing) {
                    active.closing = false;
                    render();
                }
            });
        });
    }

    // A face that replaces a cancel-failure note is dated afresh: a roster read
    // between the two proves nothing after it (#793). Every path that drops the
    // note drops it here.
    function dropError(active) {
        if (active.error) delete active.verdictTicket;
        active.error = '';
    }

    function showRecovery(active, result, localDetail = '') {
        if (result.envelope) active.envelope = result.envelope;
        active.absent = false;
        active.custodyStatus = result.status;
        dropError(active);
        active.confirming = false;
        active.verdict = {
            kind: 'recovery',
            reason: terminationReason(active.envelope) || 'custody_retained',
            detail: String(result.error || '').trim(),
            localDetail: result.error ? '' : localDetail,
        };
        stopAllPolling();
    }

    // What the card can claim without asking: its envelope's custody, unless a cancel already proved it unknown.
    function cardCustody(active) {
        const result = custodyResult(active.envelope, { absent: Boolean(active.absent) });
        return active.custodyStatus === LOGIN_CUSTODY_UNKNOWN ? { ...result, status: LOGIN_CUSTODY_UNKNOWN } : result;
    }

    // Cancel a job whose release is not proven yet (Close and the C7 guard of a new start). A terminal answer
    // that landed while the DELETE was in flight is judged by the same release predicate and outranks an
    // unconfirmed cancel (`raced`); no "settled means gone" shortcut. Null when the card moved on meanwhile.
    async function cancelUnreleased(active, { shuttingDown = false } = {}) {
        const result = observedAnswer(active, await cancelLoginJob(active.jobId, fetchImpl));
        if (ctl.active !== active || (ctl.disposed && !shuttingDown) || (active.observed && !observedPending(active))) return null;
        const current = custodyResult(active.envelope, { absent: Boolean(active.absent) });
        const raced = result.status === LOGIN_CUSTODY_UNKNOWN && (current.status === LOGIN_CUSTODY_RELEASED
            || (active.verdict?.kind === 'recovery' && active.custodyStatus !== LOGIN_CUSTODY_UNKNOWN));
        const judged = raced ? current : result;
        if (judged.envelope) active.envelope = judged.envelope;
        if (judged.absent) active.absent = true;
        return { result: judged, raced };
    }

    function detach() {
        // Owner-approved honest local detach. It is intentionally outside the
        // async transition queue: pagehide and the second recovery-face Close
        // are non-awaitable and must make every continuation inert NOW. The
        // monotone disposed flag plus active identity checks are the fence; a
        // second generation counter would duplicate that authority.
        // An empty slot may follow a Close that left a job open. Preserve that answer on this permanent exit.
        const status = ctl.active ? cardCustody(ctl.active).status : ctl.detachedStatus || LOGIN_CUSTODY_RELEASED;
        ctl.disposed = true;
        ctl.pendingStart = null;
        stopAllPolling();
        // Same fence as the timers and the polling hold: a detached controller
        // must not keep reacting to store snapshots (the disposer is
        // idempotent, so a later dispose() releasing again is a no-op).
        try { releasePhaseFollow(); } catch (err) { /* detach must not throw */ }
        ctl.active = null;
        ctl.detachedStatus = status;
        clearHost();
        return status;
    }

    async function _closeLocked(expected, { shuttingDown = false } = {}) {
        const active = ctl.active;
        if (!active) {
            if (shuttingDown) { stopAllPolling(); clearHost(); }
            // A remembered detach verdict outranks the empty-slot default: a
            // queued close that detached with UNKNOWN must not be overwritten
            // by a later shutdown answering absent/released for the same card
            // — that would fabricate release proof out of an empty slot.
            if (ctl.detachedStatus) return { status: ctl.detachedStatus };
            return custodyResult(null, { absent: true });
        }
        if (expected !== undefined && active !== expected) return custodyResult(null);
        if (active.observed || ((active.error || active.needsProfile) && !active.jobId && !shuttingDown)) {
            // Re-proved at EXECUTION time, not at click time: a close queued
            // during an in-flight create observes the world that create left.
            // When it failed without a job id there is nothing a DELETE can
            // address. This is the PER-CARD half of detach() only: the full
            // detach permanently fences the controller, which silently dropped
            // a second Connect legitimately queued behind this close. The
            // verdict is still remembered so a dispose queued behind this
            // close answers it instead of fabricating release from the empty
            // slot; a later start opens a new custody story and clears it.
            const result = cardCustody(active);
            stopAllPolling();
            ctl.active = null;
            ctl.detachedStatus = result.status;
            clearHost();
            // A sign-in the card only followed (#5499) leaves the same way, shutdown included: no DELETE, told open.
            if (active.observed && !shuttingDown && result.status !== LOGIN_CUSTODY_RELEASED) notify(observedLeftOpen(active));
            if (!shuttingDown) onSettled();
            return result;
        }

        let result = custodyResult(active.envelope, { absent: Boolean(active.absent) });
        if (active.verdict?.kind === 'recovery'
            && active.custodyStatus !== LOGIN_CUSTODY_UNKNOWN) {
            // Repeating cancel cannot turn an already parsed terminal
            // unconfirmed result into process-empty proof. The host consumes
            // `retained` and chooses its explicit local detach policy.
            showRecovery(active, result);
            if (shuttingDown) clearHost(); else render();
            return result;
        }
        if (result.status !== LOGIN_CUSTODY_RELEASED && active.jobId) {
            const cancelled = await cancelUnreleased(active, { shuttingDown });
            if (!cancelled) return custodyResult(null);
            result = cancelled.result;
            if (!shuttingDown && cancelled.raced && result.status === LOGIN_CUSTODY_RELEASED && active.verdict) {
                // The passive GET won the race and already rendered a truthful
                // terminal face while the DELETE was unconfirmed. Do not let
                // that older Close continuation erase the outcome it just
                // learned. A later explicit Close starts with the verdict
                // already present and still dismisses the settled card.
                stopAllPolling();
                render();
                return result;
            }
        }

        if (result.status === LOGIN_CUSTODY_RETAINED) {
            showRecovery(active, result);
            if (shuttingDown) clearHost(); else render();
            return result;
        }
        if (result.status === LOGIN_CUSTODY_UNKNOWN) {
            active.custodyStatus = LOGIN_CUSTODY_UNKNOWN;
            active.error = fmt('Could not cancel this sign-in — it may still be running. Try dismissing again once the daemon is reachable.');
            if (shuttingDown) {
                stopAllPolling();
                clearHost();
            } else {
                render();
            }
            return result;
        }

        stopAllPolling();
        if (!shuttingDown && result.absent) {
            dropError(active);
            active.confirming = false;
            active.verdict = { kind: 'unavailable', reason: 'job_absent' };
            announceSettled();
            return result;
        }
        ctl.active = null;
        if (shuttingDown) { clearHost(); return result; }
        announceSettled();
        return result;
    }

    /**
     * Close the card, cancelling a still-live job first (C7).
     * @param {object} [expected] when given, a no-op unless it is still the
     *        active job — stale wiring from a rebuilt card must never clear a
     *        job it does not own.
     * @returns {Promise<string>} released | retained | unknown.
     */
    function close(expected = undefined) {
        if (ctl.disposed && !ctl.active && ctl.detachedStatus) {
            return Promise.resolve(ctl.detachedStatus);
        }
        const active = ctl.active;
        const mine = active && (expected === undefined || expected === active);
        if (mine && active.verdict?.kind === 'unavailable') {
            // The absent response already released custody. Its distinct face
            // is informational, not a card the owner can never close.
            stopAllPolling();
            ctl.active = null;
            clearHost();
            onSettled();
            return Promise.resolve(LOGIN_CUSTODY_RELEASED);
        }
        // Honest local detach, with zero create, DELETE or reconcile requests, in two cases. A create that
        // produced no usable identity has nothing a DELETE can address: a typed refusal carries absent=true and
        // detaches as released, an untyped discovery/transport failure preserves unknown. And the FIRST active
        // Close already attempted cancellation and exposed recovery; the SECOND visible Close detaches.
        if (mine && (((active.error || active.needsProfile) && !active.jobId) || active.verdict?.kind === 'recovery')) {
            const result = detach();
            if (active.observed && result !== LOGIN_CUSTODY_RELEASED) notify(observedLeftOpen(active));
            onSettled();
            return Promise.resolve(result);
        }
        // A press after this Close asks anew: it never joins the start which this Close ends.
        if (mine) ctl.pendingStart = null;
        return withLoginTransition(() => _closeLocked(expected)).then((result) => result.status);
    }

    function reconcile(expected = undefined) {
        return withLoginTransition(async () => {
            const active = ctl.active;
            if (!active || ctl.disposed || (expected !== undefined && expected !== active)
                || active.verdict?.kind !== 'recovery') return custodyResult(null);
            stopJobPolling();
            active.confirming = true;
            render();
            const result = observedAnswer(active, await reconcileLoginJob(active.jobId, fetchImpl));
            if (ctl.active !== active || ctl.disposed) return custodyResult(null);
            active.confirming = false;
            if (result.envelope) active.envelope = result.envelope;
            if (result.absent) active.absent = true;
            if (active.observed && result.status === LOGIN_CUSTODY_RELEASED) {
                await settleObserved(active, loginVerdict(active.envelope));
                return result;
            }
            if (result.status === LOGIN_CUSTODY_RELEASED) {
                dropError(active);
                active.custodyStatus = LOGIN_CUSTODY_RELEASED;
                active.verdict = result.absent
                    ? { kind: 'unavailable', reason: 'job_absent' }
                    : { kind: 'reconciled', reason: '' };
                releaseStatusPolling();
                announceSettled();
                return result;
            }
            const detail = result.status === LOGIN_CUSTODY_RETAINED
                ? 'Claudexor still cannot prove the previous sign-in process stopped. Check again later.'
                : 'Could not check the previous sign-in process. Check again when the daemon is reachable.';
            showRecovery(active, result, detail);
            render();
            return result;
        });
    }

    // A followed sign-in (#5499) that ended answers for the account asked for: Signed in only by a fresh roster read.
    async function settleObserved(active, verdict) {
        stopAllPolling();
        dropError(active);
        // A refusal can describe this sign-in only if the followed job actually names the requested account.
        // Another account's outcome stays in its own roster row. An unnamed job cannot attest a refusal for it.
        const bound = active.observed.job.profileId;
        const confirms = observedEnded(active, verdict);
        const checkRefusal = Boolean(bound && bound === active.profile && !active.absent
            && ['succeeded', 'failed'].includes(active.envelope?.job?.state));
        active.confirming = confirms || checkRefusal;
        const current = () => ctl.active === active && !ctl.disposed;
        const since = store?.ticket?.() ?? 0;
        const readAccount = active.confirming;
        if (readAccount) { render(); revealOnce(active); }
        const check = readAccount && await confirmLoginLive(active.harness, active.profile,
            { store, since, attempts: 1, isStale: () => !current() });
        if (!current()) return;
        const outcome = check?.outcome;
        active.confirming = false;
        active.verdict = { kind: checkRefusal && outcome === 'refused' ? 'refused'
            : confirms && outcome === 'passed' ? 'success' : 'reconciled', reason: '' };
        // The same read may inform retry availability without making a claim about the ended job.
        active.verdictTicket = since;
        announceSettled(!readAccount);
        revealOnce(active);
    }

    // Its own Cancel, the one request that may end it, judged like any cancel; a poll that settled it meanwhile answered.
    function cancelObserved(active) {
        if (ctl.active !== active || !observedPending(active) || active.observed.cancelling) return Promise.resolve();
        const show = reveal();
        active.observed.cancelling = true;
        observedUncertain(active);
        render();
        return withLoginTransition(async () => {
            const judged = ctl.active === active && !ctl.disposed && observedPending(active) && (await cancelUnreleased(active))?.result;
            if (ctl.active !== active || ctl.disposed) return;
            active.observed.cancelling = false;
            if (judged?.status === LOGIN_CUSTODY_RELEASED) await settleObserved(active, loginVerdict(active.envelope || {}));
            else if (judged?.status === LOGIN_CUSTODY_RETAINED) showRecovery(active, judged);
            else if (judged) observedUncertain(active);
            if (judged && ctl.active === active && !ctl.disposed) { render(); show?.(getHost()); }
        });
    }

    // The answer a followed sign-in's owner waits for is revealed once (the host's reveal); later answers only repaint.
    function revealOnce(active) {
        const show = ctl.active === active && active.observed?.show;
        if (show) { active.observed.show = null; show(getHost()); }
    }

    // Lost contact is no end of it: Check again, or the agent's next start, follows the same sign-in anew.
    function followObserved(active) {
        if (ctl.active !== active || ctl.disposed || !observedPending(active) || !active.observed.lost) return;
        active.observed.lost = false;
        holdStatusPolling();
        startJobPolling(true);
        render();
    }

    function submitProfileNameFromCard(active) {
        // The "name the account" face's submit: the same validation loop the
        // Add-account dialog runs (`promptProfileName`) — a name normalization
        // would rewrite is shown back, editable, before any login starts. A
        // stable name starts the NAMED login through the one standard start
        // path (create → poll → verdict), which replaces this face.
        if (!active?.needsProfile || ctl.active !== active || ctl.disposed) return;
        const answer = profileNameSubmission(active.profileNameValue);
        if (!answer.profile) {
            if (answer.normalized) active.profileNameValue = answer.normalized;
            active.profileNameNote = answer.note;
            render();
            return;
        }
        // A NAMED create is refused against the captured roster's switched-off account: the engine signs a disabled idempotently (credential_profile_exists) — "Signed in", Continue locked.
        const off = ctl.roster?.get(`${active.harness}\u0000${answer.profile}`) === true;
        if (off) {
            active.profileNameNote = fmt('"{profile}" is switched off here. Switch the account on before signing it in.', { profile: answer.profile });
            render();
            return;
        }
        begin(active.harness, answer.profile, active.transport, undefined, true, undefined, active.loginFlow);
    }

    async function submitCodeFromCard(active) {
        if (ctl.disposed || ctl.active !== active || active.closing || active.inputBusy || active.inputSent
            || !loginCodeAvailable(active, refusedAfterVerdict(active))) return;
        const value = String(active.inputValue || '').trim();
        if (!value) return;
        active.inputBusy = true;
        active.inputError = '';
        render();
        const result = await submitLoginInput(active.jobId, value, { fetchImpl });
        if (ctl.disposed || ctl.active !== active) return;
        active.inputBusy = false;
        if (active.absent || active.confirming || (active.verdict && !loginPollContactLost(active))) return;
        if (result.ok) {
            active.inputSent = true;
        } else if (result.conflict === 'setup_input_not_applicable') {
            // Typed 409: the callback already completed (or the flow moved past
            // the code step) — no code is needed. An answer, not an error: quiet
            // note, and the job poll lands the verdict.
            active.inputSent = true;
            active.inputNote = 'No code needed — the sign-in is already completing.';
        } else if (result.conflict === 'setup_input_already_submitted') {
            // Typed 409: the server already has a code (it is authoritative over
            // our double-submit guard, e.g. a second browser tab).
            active.inputSent = true;
            active.inputNote = 'Code already received — finishing the sign-in.';
        } else if (result.degraded) {
            // The engine predates the input route, or reaped the job. Degrade to
            // the Advanced fallback when one exists; otherwise say what is known.
            if (!jobStateSummary(active.envelope || {}).terminal && active.attachCommand) {
                active.engineDegraded = true;
                active.inputError = fmt('This engine cannot accept the code here — see Advanced below.');
            } else {
                active.inputError = fmt('The engine did not accept the code (the sign-in may have already finished).');
            }
        } else {
            active.inputError = result.error || fmt('Code submission failed; try again.');
        }
        // An accepted or no-longer-needed code can rearm only the same, still-offered job's passive poll.
        if (active.inputSent && !active.closing && loginPollContactLost(active)
            && loginCodeAvailable(active, refusedAfterVerdict(active))) {
            holdStatusPolling();
            startJobPolling(true, active.verdict);
        }
        render();
    }

    // The public pair (LIFECYCLE CONTRACT above); a card's own Retry and external terminal repeat its intent (`named`).
    const start = (harness, profile, transport, opening) => begin(harness, profile, transport, opening, false);
    const addAccount = (harness, name, transport, opening) => begin(harness, name, transport, opening, true);

    function begin(harness, profile, transport = '', opening, named = false, stillOffered = null,
        loginFlow = startingLoginFlow(harness, inApp())) {
        if (!harness || ctl.disposed) return Promise.resolve();
        const followAtPress = ctl.active?.harness === harness && observedHeld(ctl.active) ? ctl.active : null;
        // Coalesce duplicate starts so a double-click cannot create → cancel → create. A press beside a held
        // follow is eligible only for that follow; it must neither start a job nor absorb a new press after release.
        const key = [harness, profile || '', transport || '', named ? 'named' : '', loginFlow].join('\u0000');
        const shared = ctl.pendingStart;
        if (shared?.key === key && shared.eligible()) {
            // Setup's press has only a scroll token. Renew it even after the opening paint; an explicit token
            // supplied by Settings remains its own unless a newer explicit press replaces it.
            if (opening || !shared.opening) Object.assign(shared, { opening, show: opening || reveal() });
            if (shared.answered) { render(); opening?.(getHost()); }
            return shared.promise;
        }
        // `own`: a press on the card itself, about the sign-in it shows; only such a press can stop being offered.
        const pending = { key, opening, show: opening || reveal(), answered: false, own: Boolean(stillOffered), eligible: () => (pending.answered || stillOffered?.() !== false)
            && (!followAtPress || (ctl.active === followAtPress && observedHeld(followAtPress))) };
        pending.promise = withLoginTransition(() => pending.eligible() && _startLocked(harness, profile, transport, named, loginFlow, pending));
        const clear = () => {
            if (ctl.pendingStart === pending) ctl.pendingStart = null;
        };
        // Both arms, and on the ORIGINAL promise: a derived one would be an
        // unhandled rejection for callers that fire and forget.
        pending.promise.then(clear, clear);
        ctl.pendingStart = pending;
        return pending.promise;
    }

    // One shape for every card this controller opens: a create then fills in its job, a refusal its sentence.
    const freshCard = (harness, profile, transport, named, loginFlow, fields) => ({
        harness, profile, transport, named, loginFlow, jobId: '', envelope: null, absent: false, custodyStatus: '',
        attachCommand: '', attachShell: '', setupLoginSource: '', error: '', problemCode: '', requiredActions: [],
        startedAtMs: now(), engineDegraded: false, inputValue: '', inputBusy: false, inputSent: false,
        inputError: '', inputNote: '', needsProfile: null, profileNameValue: '', profileNameNote: '',
        verdict: null, confirming: false, preparingRuntime: false, closing: false, switching: false, linkShown: false,
        installing: String(installing(harness) || ''), ...fields,
    });

    // `answer` wraps the one paint that answers this command: the opening card, or the open
    // sign-in that could not be released. Every later paint is an ordinary repaint.
    async function _startLocked(harness, profile, transport, named, loginFlow, pending) {
        // Re-read after the queue wait: a shutdown may have been queued ahead of this start, and a
        // disposed controller must not create a job nobody will ever poll or cancel.
        if (ctl.disposed) return;
        const answer = (show = pending.opening) => {
            pending.answered = true;
            render();
            show?.(getHost());
        };
        captureRoster();
        const prev = ctl.active;
        let held = Boolean(prev?.jobId) && !loginReleaseProven(prev.envelope, { absent: Boolean(prev.absent) });
        // The decision that paints the offer also guards the press. Recheck after DELETE: a row edit may land meanwhile.
        let block = refusalToStart(harness, { profile, named });
        if (block?.location) { notify(block.text); return; }
        const prior = observedHeld(prev) && prev.harness === harness ? prev.observed.requested : null;
        const requested = observedRequest(store, harness, { profile, transport, named, loginFlow }, prior);
        if (observedStart(prev, harness, requested, block?.text, notify)) {
            if (!block) { followObserved(prev); answer(pending.show); }
            return;
        }
        // C7 (plan roast, accepted): a NEW login may start only once release of the previous job is
        // PROVEN (loginReleaseProven): a terminal snapshot whose reason is not termination_unconfirmed,
        // a reconciliation that found the setup empty, or a job proven absent. A terminal
        // termination_unconfirmed snapshot keeps the job fenced, and a 2xx cancel response alone is
        // NOT proof of release — a second job beside a possibly-live one races the daemon and orphans
        // the old job server-side. Centralized HERE so every entry point (Connect, Add account, Retry)
        // inherits the guard.
        if (held && !prev.observed && !block) {
            // The card answers the press before the cancel does, and that cancel is no failure of the sign-in it replaces.
            prev.switching = true;
            render();
            const result = (await cancelUnreleased(prev))?.result;
            prev.switching = false;
            if (!result) return;
            if (result.status !== LOGIN_CUSTODY_RELEASED) {
                if (result.status === LOGIN_CUSTODY_RETAINED) showRecovery(prev, result);
                if (result.status === LOGIN_CUSTODY_UNKNOWN) {
                    prev.custodyStatus = LOGIN_CUSTODY_UNKNOWN;
                    prev.retryFlow = pending.own && loginFlow;
                    prev.error = fmt('Could not cancel the active sign-in — it may still be running. Wait for it to finish, or dismiss it once the daemon is reachable.');
                }
                answer();
                return;
            }
            held = false;
            // The same account: a Close pressed meanwhile ends it here. A press on the card itself lets a sign-in stand that the
            // cancel found just finished; Connect and Add another ask for one more.
            if (prev.closing && prev.harness === harness && prev.profile === profile) return;
            const end = pending.own && loginVerdict(prev.envelope || {});
            if (end?.kind === 'success') { stopJobPolling(); dropError(prev); await settleVerdict(prev, end); return; }
            block = refusalToStart(harness, { profile, named });
            if (block?.location) {
                // The cancel proved release. Retire its controls; the local refusal needs no new card or read.
                stopAllPolling();
                ctl.active = null;
                ctl.detachedStatus = LOGIN_CUSTODY_RELEASED;
                render();
                notify(block.text);
                return;
            }
        }
        if (block) {
            const { text: sentence } = block;
            if (held) notify(sentence);
            else if (prev && cardCustody(prev).status === LOGIN_CUSTODY_UNKNOWN) {
                // A lost create POST keeps custody unknown: the refusal must not fabricate release.
                prev.error = prev.error ? `${prev.error} ${sentence}` : sentence;
                prev.custodyStatus = LOGIN_CUSTODY_UNKNOWN;
            }
            else {
                stopAllPolling();
                ctl.detachedStatus = null;
                ctl.active = freshCard(harness, profile, transport, named, loginFlow,
                    { absent: true, custodyStatus: LOGIN_CUSTODY_RELEASED, error: sentence });
            }
            answer();
            return;
        }
        stopJobPolling();
        holdStatusPolling();
        // One start shape for every harness: the in-app flow is asked for; the server decides the hosting, and passes the
        // way on for the one program that has two.
        const body = { harness, login_flow: loginFlow };
        if (profile) body.profile_id = profile;
        if (transport === 'client_pty') body.transport = transport;
        ctl.detachedStatus = null;
        ctl.active = freshCard(harness, profile, transport, named, loginFlow, { preparingRuntime: true });
        const active = ctl.active;
        answer();
        try {
            const resp = await fetchImpl('/api/claudexor/login', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body),
            }).finally(() => onAnswer(harness));
            const data = await resp.json().catch(() => null);
            if (ctl.active !== active) return;
            if (!resp.ok) {
                // Another running sign-in of the agent, named beside an untyped refusal (#5499): followed, or left to a queued Close.
                const seen = resp.status === 409 && observedLogin(data, harness, requested);
                if (seen && (active.closing || ctl.disposed)) { Object.assign(active, seen, { preparingRuntime: false }); return; }
                if (seen) {
                    ctl.active = freshCard(harness, '', '', false, loginFlow, seen);
                    ctl.active.observed.show = pending.show;
                    startJobPolling(true);
                    render();
                    return;
                }
                const actions = Array.isArray(data?.required_actions)
                    ? data.required_actions.map(String) : [];
                const problemCode = typeof data?.code === 'string' ? data.code : '';
                active.problemCode = problemCode;
                active.requiredActions = actions;
                active.maintenanceProblem = Boolean(data?.context?.operationId);
                if (problemCode) {
                    // A typed daemon refusal before a durable job was returned
                    // proves this client owns no setup custody. Generic
                    // discovery/transport failures carry no code and remain
                    // honestly unknown.
                    active.absent = true;
                    active.custodyStatus = LOGIN_CUSTODY_RELEASED;
                }
                if (resp.status === 400 && !profile
                    && problemCode === 'credential_profile_required'
                    && actions.includes('add_named_account')) {
                    // The engine's typed verdict, not harness identity, family
                    // emptiness, status alone or prose, selects the name face.
                    // A named create and every unrelated 400/409 stay ordinary
                    // errors. The refusal also
                    // proves no job exists (the daemon answered the create with
                    // a refusal), so custody is honestly absent/released.
                    active.preparingRuntime = false;
                    active.needsProfile = {
                        message: String(data?.error || `HTTP ${resp.status}`),
                    };
                    releaseStatusPolling();
                    render();
                    return;
                }
                throw new Error(data?.error || `HTTP ${resp.status}`);
            }
            // A 2xx is not a created job. Without a job id there is nothing to poll, cancel or
            // report: the card used to accept such an answer and sit "Starting the sign-in…"
            // forever, with no error and no way out. Fail here instead, where the error face and
            // its Try again already exist.
            const jobId = String(data?.job_id || '');
            if (!jobId) throw new Error(fmt('the sign-in service returned no job id'));
            // Adopted BEFORE the body validation: a nonempty id names a job the daemon may be running
            // regardless of how malformed the rest of the answer is, and a queued close must be able to
            // DELETE it — the no-job detach is only for creates that produced no id.
            active.jobId = jobId;
            if (!hasJobState(data)) throw new Error(fmt('the sign-in service returned no job'));
            active.preparingRuntime = false;
            active.envelope = data;
            active.attachCommand = String(data.attach_command || '');
            active.attachShell = String(data.attach_shell || '');
            active.setupLoginSource = String(data.setup_login_source || '');
            // An engine that predates the disclosure modes never sends a link;
            // the demoted Advanced fallback may show right away (still collapsed).
            active.engineDegraded = data.disclosure_native === false
                && !!active.attachCommand;
            const verdict = loginVerdict(active.envelope);
            if (verdict.kind === 'pending') startJobPolling();
            else if (verdict.kind === 'recovery') {
                // Install the fence face even when a queued disposer has
                // already marked the controller inert. That queued cleanup
                // then consumes typed retained custody without issuing a
                // structurally-pointless second cancel.
                showRecovery(active, custodyResult(active.envelope));
                if (!ctl.disposed) {
                    announceSettled();
                }
            } else await settleVerdict(active, verdict);
        } catch (error) {
            if (ctl.active !== active) return;
            active.preparingRuntime = false;
            active.error = String(error.message || error);
            releaseStatusPolling();
        }
        render();
    }

    function startJobPolling(immediate = false, resumedVerdict = null) {
        stopJobPolling();
        // #125: a setTimeout CHAIN, not an interval — the next tick is armed only after the previous
        // round-trip settled, so overlapping polls (and the out-of-order snapshot that overwrote a
        // terminal one) are structurally impossible; pollResponseApplies still guards a card closed
        // and reopened mid-flight. Failures back off exponentially, and after 10 CONSECUTIVE failures
        // the chain stops with an honest "unconfirmed" verdict instead of hammering a dead daemon.
        let consecutiveFailures = 0;
        const schedule = (delayMs) => { ctl.jobTimer = setTimeout(tick, delayMs); };
        const tick = async () => {
            ctl.jobTimer = 0;
            const active = ctl.active;
            if (!active?.jobId) return;
            const previous = active.envelope;
            let envelope = null;
            let absent = false;
            try {
                const resp = await fetchImpl(`/api/claudexor/login/${encodeURIComponent(active.jobId)}`, { cache: 'no-store' });
                const data = await resp.json().catch(() => null);
                // Only create can give this card an attach command. Missing/empty jobs count as failed reads
                // (the gateway can project {}); a followed job must also match its identity and a known state.
                if (resp.status === 404 || resp.status === 410) {
                    absent = true;
                } else if (resp.ok && hasJobState(data) && observedFits(active, data)) {
                    const { state, terminal } = jobStateSummary(data);
                    if (!active.observed || (state === data.job.state && (terminal || observedActiveState(state)))) envelope = data;
                }
            } catch (err) { /* transient poll failure; the chain retries with backoff */ }
            if (ctl.disposed || !pollResponseApplies(active, ctl.active, resumedVerdict)) return;
            if (resumedVerdict && (absent || envelope)) {
                active.verdict = resumedVerdict = null;
                delete active.verdictTicket;
            }
            if (absent && active.observed) { active.absent = true; void settleObserved(active, {}); return; }
            if (absent) {
                active.absent = true;
                active.custodyStatus = LOGIN_CUSTODY_RELEASED;
                dropError(active);
                active.verdict = { kind: 'unavailable', reason: 'job_absent' };
                stopAllPolling();
                announceSettled();
                return;
            }
            // Terminal evidence can win a cancel race. A pending snapshot cannot restore steps if the
            // cancel is in flight or its answer retired the snapshot this GET started from.
            if (active.observed && (previous !== active.envelope || (active.observed.cancelling && envelope))
                && !jobStateSummary(envelope).terminal) { schedule(JOB_POLL_MS); return; }
            consecutiveFailures = envelope ? 0 : consecutiveFailures + 1;
            if (envelope) {
                active.envelope = envelope;
                // A successful read lifts a transient cancel-error face; a refused create has no job to poll.
                if (active.error || active.observed) { dropError(active); active.custodyStatus = ''; }
            } else if (active.observed) observedUncertain(active);
            const verdict = loginVerdict(active.envelope || {});
            if (verdict.kind !== 'pending' && !active.switching) {
                if (active.observed && verdict.kind !== 'recovery') void settleObserved(active, verdict); else settleVerdict(active, verdict);
                return;
            }
            const next = nextJobPollDelay(consecutiveFailures);
            const lost = next.giveUp && Boolean(active.observed);
            if (lost) active.observed.lost = true;
            if (next.giveUp && !lost) {
                // Contact with the job is lost, NOT the login: the sign-in may
                // well have completed. The EXISTING typed unconfirmed verdict path
                // owns this face. Deliberately NOT active.error — its Try-again
                // would start a SECOND login while the old jobId may still be
                // live; a fresh attempt goes through Close (which DELETEs a
                // non-terminal job) or the account row once the daemon answers.
                releaseStatusPolling();
                if (resumedVerdict) return; // The accepted code was sent; another unanswered read proves nothing new.
                active.verdict = { kind: 'unconfirmed', reason: 'job_poll_lost_contact' };
                // …nor may a cancel-failure note mask this verdict with its own
                // Try again. The custody that note proved unknown stays, so a
                // later Close repeats the DELETE.
                dropError(active);
                announceSettled();
                return;
            }
            render();
            revealOnce(active);
            if (lost) releaseStatusPolling(); else schedule(next.delayMs);
        };
        schedule(immediate ? 0 : nextJobPollDelay(0).delayMs);
    }

    async function settleVerdict(active, verdict) {
        if (!active || ctl.active !== active || ctl.disposed) return;
        if (verdict.kind !== 'recheck') {
            if (verdict.kind === 'recovery') showRecovery(active, custodyResult(active.envelope));
            else {
                active.verdict = verdict;
                releaseStatusPolling();
            }
            announceSettled();
            revealOnce(active);
            return;
        }
        // The verify-race: never declare failure off one stale verification read
        // (the owner's codex login SUCCEEDED while the card said "Login failed ·
        // completed"). Live account status — the truth the rows themselves render
        // — briefly re-polled, is the judge: only roster reads begun after the job
        // was seen settled (the host discards older ones crossing it, #793).
        const since = store?.ticket?.() ?? 0;
        active.confirming = true;
        render();
        // The row address: the profile the card started with, upgraded to the
        // job's OWN resolved profile when the engine names one — the engine
        // resolves an empty family's login onto its bootstrap registry row, and
        // only that row can confirm it (resolvedJobProfileId).
        const rowAddress = active.profile || resolvedJobProfileId(active.envelope || {}) || '';
        const check = await confirmLoginLive(active.harness, rowAddress, {
            store, since,
            isStale: () => ctl.disposed || ctl.active !== active,
        });
        if (ctl.active !== active || ctl.disposed) return;
        active.confirming = false;
        // A positive confirmation is MONOTONE evidence: a login SEEN online is
        // never un-seen by bookkeeping. The bounded re-check can run out a tick
        // before the account row lands, while a reading that arrived meanwhile
        // (the held status poll, an owner wake) already shows the login — so
        // the newest committed snapshot is judged with the same predicate
        // before "unconfirmed" may be said, when a roster read begun after
        // `since` produced it (#793).
        const outcome = check.outcome || accountLoginOutcome(accountsSince(store, since),
            active.harness, rowAddress, { requireCurrent: true });
        // An exhausted window is not a failure verdict: the job's own read was
        // already judged unproven, and the account row often appears a tick after
        // the bounded re-poll gives up. Say that, and say where to look. Google's
        // refusal of the account where it runs is its own fact (#793): the
        // sign-in happened, and no new one changes the refusal.
        active.verdict = outcome === 'passed'
            ? { kind: 'success', reason: '' }
            : { kind: outcome === 'refused' ? 'refused' : 'unconfirmed', reason: verdict.reason };
        releaseStatusPolling();
        render();
        onSettled();
    }

    /**
     * Shut the controller down: wait for an in-flight transition (a create POST owns the queue while its job id is
     * still unknown), then run the SAME proven-cancel path Close uses (a sign-in it only followed stays running,
     * #5499), and clear the host either way: the onboarding wizard mounts this controller on a step the owner can
     * cancel mid-login, so neither a live job nor its card may outlive it.
     *
     * @returns {Promise<string>} typed custody status. The host chooses when to
     *        call synchronous `detach()` after consuming retained/unknown.
     */
    function dispose() {
        if (ctl.disposed && !ctl.active) {
            // Idempotent once locally detached: no second request, and the
            // remembered status prevents detach from becoming false proof.
            stopAllPolling();
            return Promise.resolve(ctl.detachedStatus || LOGIN_CUSTODY_RELEASED);
        }
        // Set FIRST: no new start may be queued behind the shutdown.
        ctl.disposed = true;
        ctl.pendingStart = null;
        try { releasePhaseFollow(); } catch (err) { /* disposal must not throw */ }
        return withLoginTransition(() => _closeLocked(undefined, { shuttingDown: true }))
            .then((result) => {
                if (!ctl.active) ctl.detachedStatus = result.status;
                return result.status;
            });
    }

    return {
        start,
        addAccount,
        close,
        reconcile,
        render,
        dispose,
        detach,
        // The name-the-account face's submit seam (the card's own input/button
        // wiring calls the same function); exposed for node tests, which have
        // no DOM to click through.
        submitProfileName: () => submitProfileNameFromCard(ctl.active),
        get active() { return ctl.active; },
        get disposed() { return ctl.disposed; },
    };
}
