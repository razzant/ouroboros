// Another sign-in of the same agent, found already running when a new one was asked for (#5499). The engine refuses
// that create with an untyped 409; the gateway names the one running login of the agent beside it, read once from
// the same daemon (`context.active_login`). The card follows it through the ordinary job poll, lets the owner finish
// it or cancel just it, and only then offers the account they asked for. What it is, what the card says about it and
// why a start must leave it running live here; harness_login_cards.js owns the job lifecycle around it.

import { accountLoginOutcome } from './claudexor_status_store.js';
import { loginEngineDetails } from './harness_login_steps.js';
import { fmt } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const ACTIVE_STATES = new Set(['queued', 'running', 'waiting_for_input']);
export const observedActiveState = (state) => ACTIVE_STATES.has(state);
// The gateway owns job ID grammar. The browser uses one encoded path segment and cannot let URL parsing navigate it.
const jobSegment = id => typeof id === 'string' && id && id !== '.' && id !== '..' && !/[\\/]/.test(id);

/**
 * The running sign-in a refused create names, as the fields of a card that follows it (or null). `requested` is the
 * start the owner asked for ({profile, transport, named, loginFlow}), kept for the sign-in offered once this one has ended.
 */
export function observedLogin(problem, harness, requested) {
    const seen = problem?.context?.active_login;
    const { job_id: jobId, profile_id: profileId, transport, state } = seen && typeof seen === 'object' ? seen : {};
    if (!(jobSegment(jobId) && observedActiveState(state)
        && (transport === 'daemon' || transport === 'client_pty')
        && (profileId === null || (typeof profileId === 'string' && profileId)))) return null;
    const job = { jobId, harness, action: 'login', profileId, transport };
    return {
        jobId, profile: profileId || '', transport: transport === 'client_pty' ? transport : '',
        // The read that named it, until the first snapshot replaces it: no link, code or command comes from here.
        envelope: { job: { ...job, state } },
        observed: { job, requested, said: String(problem.error || ''), show: null, cancelling: false, lost: false },
    };
}

/** Running as far as the card knows: no verdict yet, and no re-check of one. */
export function observedPending(active) {
    return Boolean(active?.observed) && !active.verdict && !active.confirming;
}

// Includes the finish check: a press made while held cannot turn into a create after the queue releases.
export const observedHeld = active => Boolean(active?.observed)
    && (active.confirming || !active.verdict || active.verdict.kind === 'recovery');

/**
 * Whether a snapshot or a cancel's answer speaks for the followed sign-in: it must name that very job, agent, action,
 * account binding and transport. Anything else proves nothing about it and shows none of its steps.
 */
export function observedFits(active, envelope) {
    const seen = active?.observed?.job;
    const job = envelope?.job;
    return !seen || (Boolean(job) && ['jobId', 'harness', 'action'].every((key) => job[key] === seen[key])
        && (job.profileId ?? null) === seen.profileId && (job.transport ?? 'daemon') === seen.transport);
}

/** A cancel or reconcile answer judged against the followed job: one naming another job is no proof (unknown). */
export function observedAnswer(active, result) {
    return !result?.envelope || observedFits(active, result.envelope) ? result
        : { ...result, status: 'unknown', envelope: null };
}

// What remains of a snapshot once it no longer answers for a live sign-in: the job, without the link or code it showed.
const withoutSteps = (envelope) => envelope && { job: envelope.job };

/** An unproved read or cancel withdraws its old steps, but never proves the job has ended. */
export function observedUncertain(active) {
    Object.assign(active, { custodyStatus: 'unknown', envelope: withoutSteps(active.envelope) });
}

/**
 * It has ended: the card now stands for the account asked for and keeps no step of the other sign-in. True when an
 * end that may have signed in must first be checked against that account (a fresh roster read).
 */
export function observedEnded(active, verdict) {
    const { requested, job } = active.observed;
    const { profile, transport, named, loginFlow } = requested;
    const usableEnd = active.absent || ['success', 'recheck', 'reconciled'].includes(verdict.kind);
    const matchingJob = profile === job.profileId;
    const confirming = Boolean(profile && usableEnd && (job.profileId === null || matchingJob)
        && (requested.wasUnverified || (matchingJob && !active.absent && verdict.kind === 'success')));
    Object.assign(active, { profile, transport, named, loginFlow, confirming, verdict: null,
        custodyStatus: '', envelope: withoutSteps(active.envelope) });
    return confirming;
}

/** Without a receipt showing the exact named job succeeded, only a newly verified requested row suffices. */
export function observedRequest(store, harness, requested, previous) {
    return { ...requested, wasUnverified: previous && previous.profile === requested.profile ? previous.wasUnverified
        : Boolean(store?.accountsKnown && store.snapshot?.facets?.accounts?.stale !== true
            && accountLoginOutcome(store.snapshot, harness, requested.profile) === '') };
}

/**
 * A start beside a followed sign-in. While the card stands for it, a start of the same agent creates nothing and
 * cancels nothing: the card stays and records the account asked for, unless `refusal` says why not. A start of
 * another agent goes ahead if offered. A refused switch leaves the card alone. True when the start stops here.
 */
export function observedStart(prev, harness, requested, refusal, notify) {
    if (!observedHeld(prev)) return false;
    if (prev.harness !== harness) {
        if (!refusal && !prev.confirming) notify(observedLeftOpen(prev));
    } else if (!refusal && !prev.confirming) {
        prev.observed.requested = requested;
    }
    if (refusal) notify(refusal);
    return Boolean(refusal) || prev.harness === harness;
}

/** The account its heading names: the followed sign-in's own while the card stands for it, then the one asked for. */
export function observedAccount(active) {
    return !active.profile && (observedPending(active) || (active.observed && active.verdict?.kind === 'recovery'))
        ? fmt('default store') : active.profile;
}

// 'unknown' is the card's custody word (LOGIN_CUSTODY_UNKNOWN): a cancel nobody answered, or contact lost.
const unanswered = (active) => active.custodyStatus === 'unknown';

/** Said when the card stops following it. Terminal unconfirmed custody is not a finishable login. */
export function observedLeftOpen(active) {
    const family = active.familyLabel || active.harness;
    if (active.verdict?.kind === 'recovery') {
        return fmt('Claudexor could not confirm the {family} sign-in process stopped. A new sign-in may still be blocked.', { family });
    }
    return fmt('I left the other {family} sign-in alone. If it is still open, try signing in to {family} again to finish or cancel it.', { family });
}

/** The card's opening words while it runs: that it is another sign-in, how to finish it, and the engine's sentence. */
export function observedHeadHtml(active, hasLink = false, requestedRefusal = null) {
    if (!observedPending(active)) return '';
    const family = active.familyLabel || active.harness;
    const asked = active.observed.requested.profile;
    const target = { account: asked ? `${family} (${asked})` : family };
    const busy = active.observed.cancelling;
    const unknown = unanswered(active);
    const lead = busy ? fmt('Waiting for confirmation that the other sign-in stopped.')
        : unknown ? fmt('Could not reach that sign-in. It may still be open.')
            : fmt('Another {family} sign-in is already open.', { family });
    const finish = active.transport === 'client_pty'
        ? fmt('If a terminal is already connected to this sign-in, finish it there.')
        : hasLink && !unknown ? fmt('Finish it below.')
            : active.observed.lost ? fmt('Check again to see its steps.') : unknown ? fmt('Checking again.') : '';
    const next = requestedRefusal?.location ? fmt('Google refused sign-in for {account} in this location.', target)
        : requestedRefusal?.text || fmt('You can cancel it and then connect {account}.', target);
    return `<div class="settings-inline-note" data-i18n-fmt data-login-observed${unknown && !busy ? ' data-tone="warn" data-login-observed-unknown' : ''}>${escapeHtml(busy ? lead : [lead, finish, next].filter(Boolean).join(' '))}</div>`
        + loginEngineDetails(active.observed.said);
}

/** Its own controls: Check again once contact is lost, and Cancel sign-in, the one control that may end it. */
export function observedActionsHtml(active) {
    if (!observedPending(active)) return '';
    const busy = active.observed.cancelling;
    const check = active.observed.lost && !busy
        ? `<button type="button" class="btn btn-default" data-login-follow data-i18n-fmt>${escapeHtml(fmt('Check again'))}</button>` : '';
    return check + `<button type="button" class="btn btn-default" data-login-cancel data-i18n-fmt${busy ? ' disabled' : ''}>`
        + `${escapeHtml(busy ? fmt('Cancelling…') : fmt('Cancel sign-in'))}</button>`;
}
