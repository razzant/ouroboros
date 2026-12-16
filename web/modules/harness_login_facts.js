// A sign-in job's facts as its card reads them, pure and node-tested without a DOM: what the job's canonical
// envelope says (its state and phase, the disclosed link or one-time code, the engine's own sentence, the live state
// line) and what a card derives from it (its face, the verdict words, and whether it may offer a retry, an external
// terminal continuation or the collapsed attach fallback). Nothing here requests, polls, renders or holds custody:
// the job's lifecycle and the card's markup belong to harness_login_cards.js, which the Providers tab and the
// onboarding wizard share.

import { fmt } from './i18n.js';

const TERMINAL_TRANSPORT_ERRORS = new Set(['terminal_transport_unavailable', 'terminal_transport_unsupported',
    'terminal_transport_probe_failed', 'terminal_transport_failed']);

export function attachShellLabel(shell) {
    if (shell === 'powershell') return 'PowerShell';
    if (shell === 'posix') return 'POSIX shell';
    return 'your terminal shell';
}

export function deviceCodeDisclosure(envelope) {
    // The transient read-time projection is canonical and envelope-level:
    // {job, cursor, sequence, deviceCode?}. It is never journaled by the daemon
    // and therefore must be read from the latest whole envelope, not recovered
    // recursively from an accidental double-wrap.
    const disclosure = envelope?.deviceCode;
    if (!disclosure || typeof disclosure !== 'object'
        || !disclosure.flow || !disclosure.verificationUrl) return null;
    return {
        url: String(disclosure.verificationUrl),
        code: String(disclosure.userCode || ''),
        flow: String(disclosure.flow),
    };
}

// Which face the login card shows, in priority order. STRUCTURED WINS: when
// the engine surfaces an OAuth device/link disclosure on ANY job the card
// renders it (link-first). There is deliberately NO attach face any more: the
// copy-paste command is a demoted, collapsed Advanced affordance under the
// waiting face (attachFallbackDue below), never a primary card body — the
// owner rejected terminal-first login outright. Pure for node tests.
export function loginCardFace(active) {
    if (!active) return 'none';
    if (active.needsProfile) return 'name';
    if (active.error) return 'error';
    if (active.verdict?.kind === 'recovery') return 'recovery';
    if (active.verdict?.kind === 'reconciled') return 'reconciled';
    if (active.verdict?.kind === 'unavailable') return 'unavailable';
    if (deviceCodeDisclosure(active.envelope || {})) return 'device';
    return 'progress';
}

function durableTerminalTransportError(active) {
    const code = active?.envelope?.job?.nativeCommand?.errorCode;
    return typeof code === 'string' && TERMINAL_TRANSPORT_ERRORS.has(code) ? code : '';
}

const requiredActionsOf = (active) => (Array.isArray(active?.requiredActions) ? active.requiredActions : []);

export function externalTerminalActionAvailable(active) {
    if (!active || active.observed || active.transport === 'client_pty' || active.attachCommand) return false;
    const problemCode = String(active.problemCode || '');
    if (TERMINAL_TRANSPORT_ERRORS.has(problemCode)) return requiredActionsOf(active).includes('use_external_terminal');
    return Boolean(durableTerminalTransportError(active));
}

export function loginRetryAvailable(active) {
    const code = String(active?.problemCode || '') || durableTerminalTransportError(active);
    if (code !== 'terminal_transport_unavailable'
        && code !== 'terminal_transport_unsupported') return true;
    return requiredActionsOf(active).includes('retry_setup_login');
}

// How long the card waits for the engine to disclose a sign-in link before
// offering the collapsed Advanced attach fallback.
export const ATTACH_FALLBACK_MS = 20000;

export function attachFallbackDue(active, nowMs) {
    // The demoted fallback: only for a job that HAS a copy-paste command (the
    // create answer issues one exactly for client_pty jobs — the POLL route's
    // per-job attach_command is deliberately never read), and only when the
    // primary path has nothing better: the engine predates the disclosure
    // modes (engineDegraded — the create answer said so, or the input route
    // 404'd), or no disclosure arrived within the window. A rendered
    // disclosure keeps the fallback hidden unless the engine is degraded:
    // link-first, always.
    if (!active || !active.attachCommand) return false;
    if (active.engineDegraded) return true;
    if (deviceCodeDisclosure(active.envelope || {})) return false;
    const started = Number(active.startedAtMs) || 0;
    return started > 0 && (Number(nowMs) - started) >= ATTACH_FALLBACK_MS;
}

export function loginInputSupport(envelope) {
    // Card shape 2 discriminator: can the user paste the browser's code back
    // into this job? The engine's typed disclosure FLOW is the structural
    // marker (3.3.7 final contract): `oauth_url_input` = sign-in link plus an
    // optional paste-code the daemon forwards (claude's manual-callback
    // path); `oauth_url`/`chatgpt` stay link-only. No boolean sidecar and no
    // harness-name fallback — the enum decides. The input is OPTIONAL by
    // design: claude's localhost callback may complete the login with no code
    // ever shown, so the field's presence never implies obligation.
    return deviceCodeDisclosure(envelope)?.flow === 'oauth_url_input';
}

export const loginPollContactLost = (active) => !active.observed && active.verdict?.kind === 'unconfirmed'
    && active.verdict.reason === 'job_poll_lost_contact';

// Only the ordinary card keeps an actionable last disclosure after losing contact. A followed card
// withdraws its steps on uncertainty and needs a matching snapshot before it can offer input again.
export function loginCodeAvailable(active, refused) {
    return !refused && !active.absent && !active.confirming && (!active.verdict || loginPollContactLost(active))
        && loginCardFace(active) === 'device' && loginInputSupport(active.envelope)
        && !jobStateSummary(active.envelope).terminal;
}

export function failureText(reason) {
    return fmt('Sign-in failed — {reason}.', { reason: reason ? String(reason).replace(/_/g, ' ') : fmt('unknown reason') });
}

// A bounded re-check that RAN OUT is not a failure. The verdict it re-checks
// was already judged unproven (a verification race), and the account row it
// waits for routinely lands a tick after the window closes — so the honest
// answer is "not confirmed yet", pointing at the two places the truth appears,
// never a hard "Sign-in failed" for a login that may well have succeeded.
export const UNCONFIRMED_TEXT =
    'Could not confirm the sign-in yet — check the account row, or press Refresh.';
// The same unknown once a later read types Google refusing the account where it
// runs (#793): a Refresh would only repeat what the account row already says.
export const UNCONFIRMED_ROW_TEXT = 'Could not confirm the sign-in yet — check the account row.';
// Said once where a card withholds a sign-in offer because of that refusal.
export const LOCATION_UNAVAILABLE_SIGNIN_NOTE =
    'This account is unavailable in this location, so signing in again is not offered.';

export function jobDetail(envelope) {
    // The engine's own SENTENCE about a settled job, beside the typed reason:
    // `message` on the canonical envelope's one bare job. The card used to
    // drop it entirely: a codex
    // login that ended `auth_not_ready` rendered only the fixed
    // UNCONFIRMED_TEXT, while the daemon had already said exactly what was
    // wrong ("native Codex session is not logged in") and that text was
    // sitting in the snapshot the card was holding. A typed reason names a
    // CATEGORY; this names the thing that happened, so it is the half the
    // owner needs and the half that reached no reader.
    const value = envelope?.job?.message;
    return typeof value === 'string' ? value.trim() : '';
}

export function loginStatusLine(envelope) {
    // The live state line for a non-terminal job — plain words mapped from
    // the typed state/phase, never raw enum spellings glued together (the old
    // "Login failed · completed" contradiction is structurally impossible
    // now: a terminal job renders a verdict, never this line).
    const summary = jobStateSummary(envelope);
    if (summary.terminal) return '';
    if (summary.phase === 'verifying') return 'Checking the sign-in…';
    if (deviceCodeDisclosure(envelope)) return 'Waiting for you to finish signing in in the browser…';
    if (summary.phase === 'awaiting_user' || summary.state === 'waiting_for_input') {
        return 'Waiting for the sign-in link…';
    }
    return 'Starting the sign-in…';
}

export function jobStateSummary(envelope) {
    // Every operation now returns the same browser envelope {job, ...metadata}.
    // There is deliberately no bare-job or nested-envelope compatibility read:
    // accepting both is what hid an accidental double-wrap and lost the
    // envelope-level device-code projection when the backend was corrected.
    const job = envelope?.job;
    const state = String(job?.state || '');
    const phase = String(job?.phase || '');
    const terminal = ['succeeded', 'failed', 'cancelled', 'timed_out',
        'interrupted_unknown', 'not_supported'].includes(state);
    return { state, phase, terminal, succeeded: state === 'succeeded' };
}
