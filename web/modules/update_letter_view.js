// The Updates panel's description section: one saved text, one offer and one writer, projected from the status
// payload alone, plus the words of a check that did not complete. This is the panel's pure projection — `updates.js`
// (the controller) owns the read, the presses, the timers and the section's DOM, and hands this module the status
// verdict it paints (`updateVerdict`), so the dependency runs one way; every decision here is a function of the facts
// it is handed, so it is testable and re-renderable without a page.

import { fmt } from './i18n.js';
import { attemptTime, checkFailureReason, relativeAge, statusReadFailed, updateOverReview } from './update_status.js';

/** What kind of failure it was, from structure alone (the error's own kind, the warning's code); never from its words:
 * a timeout, a full disk or a damaged Git index do not prove the official channel is down. An error ANSWER from
 * Ouroboros — an HTTP error carrying no readable check result — is neither a start nor a completion either, so it is
 * its own kind ('answered') rather than the readable answer's 'unfinished'. */
export function checkFailureKind(answer, error = null) {
    if (error?.unreadable) return 'unreadable';
    if (error) return error instanceof TypeError && error.response === undefined ? 'page' : 'answered';
    const codes = (Array.isArray(answer?.warnings) ? answer.warnings : []).map((w) => String(w).split(':')[0]);
    return codes.some((code) => ['remote_config_error', 'missing_remote'].includes(code)) ? 'setup' : 'unfinished';
}

/** That kind as the predicate of "The last check …" (hint) and "The update check …" (toast); the raw reason stays in
 * Details. A kind says only what the page learned: a lost answer, one that could not be read and an error answer are
 * neither a start nor an absence of one nor a completion, so those three name that gap instead of an outcome. */
export function checkFailureCause(kind) {
    switch (kind) {
    case 'page': return fmt('got no answer from Ouroboros; whether it ran is unknown');
    case 'unreadable': return fmt('got an answer that could not be read; whether it ran is unknown');
    case 'answered': return fmt('got an error answer from Ouroboros; whether it ran is unknown');
    case 'setup': return fmt('could not run: the update source is not set up in this checkout');
    default: return fmt('did not finish');
    }
}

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

export const shortRange = (key) => (key?.base_sha && key?.target_sha
    ? `${String(key.base_sha).slice(0, 8)} → ${String(key.target_sha).slice(0, 8)}` : '');
export const sameRange = (a, b) => Boolean(a?.base_sha && a?.target_sha
    && a.base_sha === b?.base_sha && a.target_sha === b?.target_sha);
const fitsFeed = (key, seen) => ['update_channel', 'target_ref'].every((field) =>
    !key?.[field] || !seen?.[field] || key[field] === seen[field]);
// One release line: its channel, and a branch channel's ref; Stable names each release by its own tag ref
// (supervisor/update_source.py), so there the channel alone is the line.
const sameLine = (key, checked) => Boolean(key?.update_channel && key.update_channel === checked?.update_channel
    && (key.update_channel === 'stable' || (key.target_ref && key.target_ref === checked.target_ref)));

export function requestView(letter) {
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

// A failed source read can still read the local writer. Keep only prose the previous view showed (`verdict`: that
// view's status verdict) and do not carry it into a different known offer or feed. A readable null still clears it.
export function retainUnreadLetter(status, previous, receipt, verdict) {
    const prior = previous?.letter;
    if (!prior || (!status.letter_unavailable && (!status.letter || (status.check_ok !== false && !statusReadFailed(status))))) return status;
    const shown = updateLetterView(previous, '', { taskId: receipt?.taskId, replacesRevision: receipt?.replacesRevision }, verdict);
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

// What a finished request that saved nothing leaves to say; a saved one says nothing.
function endedRequestNote(request) {
    if (!request || request.held || request.saved) return '';
    const how = { completed: 'finished', failed: 'failed', cancelled: 'was stopped' }[request.status];
    return how ? `The last description task ${how} without saving a description.`
        : 'The last description task left no readable result; nothing was saved.';
}

// The clicked offer can differ from preflight whether or not its exact description can be shown.
export function preflightDescriptionNote({ merge_plan: plan, letter }, status, described) {
    const shown = status?.checked_target_sha || status?.latest_sha;
    const range = shortRange(plan);
    if (shown && plan.target_sha !== shown) {
        const changed = fmt('The update to install ({range}) differs from the one shown when you clicked Update.', { range });
        if (described) return changed;
        return `${changed} ${letter == null ? fmt('Its description is unavailable.')
            : fmt('It has no description yet. To read one first, cancel, press Check again, then Describe this update.')}`;
    }
    if (described) return '';
    if (letter == null) return fmt('The description for this update ({range}) is unavailable.', { range });
    return fmt('This update ({range}) has no description yet.', { range });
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

/** What became of the description Check and describe asked for, said after its check could not be saved: only the
 * answer's own task and range. A writer already at work is never claimed for the update this press found. */
export function unsavedRequestWords(reply) {
    const params = { task: reply?.task_id, range: shortRange(reply?.key || reply?.checked_key) };
    switch (reply?.status) {
    case 'queued': return fmt('A description of {range} was requested (task {task}).', params);
    case 'writing': return fmt('Task {task} was already asked to describe {range}; no new task was requested.', params);
    case 'current': return fmt('A saved description already covers {range}; no task was requested.', params);
    case 'no_update': case 'check_failed': return fmt('No description was requested.');
    default: return fmt('Whether a description was requested is unknown.');
    }
}

// The transient record of an explicit check that did not complete: what failed, when, and the last good check it left
// in place. The headline says it over that check's own answer; once a newer read replaced that answer, the hint and
// the description's Details keep saying it, until a later check of this panel or a read of a check recorded since (render).
export function checkFailure(answer, previous, error = null) {
    return { at: new Date().toISOString(), checkedAt: String(previous?.checked_at || ''),
        text: checkFailureReason(answer, error), kind: checkFailureKind(answer, error) };
}

// The headline's ordinary check (nothing applying, recovering or unread) is Check and describe: the server checks,
// then asks for the update that check finds, so one press both finds an update and gets its description. While a
// requested task can still save it stays the check that writes nothing; recovery and transaction states keep theirs.
const DESCRIBING_CHECKS = new Set(['unchecked', 'current', 'unknown', 'check_failed']);
export function checkingDescription(pending) {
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
 * section, while `empty` can still show the request or the failure that left the update without prose.
 * `verdict` is the controller's `updateVerdict(data, phase)`: the headline this section stands beside. */
export function updateLetterView(data = {}, phase = '', operation = {}, verdict) {
    const letter = data?.letter && typeof data.letter === 'object' ? data.letter : {};
    if (phase === 'restarting') return noLetterView();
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
    // The offer's review history, for Details only: its counted summary and what was not read, then its items by name.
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
    if (held) { // beside Update the headline's own Check again serves (render)
        if (!['check', 'update'].includes(verdict.action?.id)) action = { id: 'check', label: 'Check', disabled: busy };
    } else if (canDescribe && offered && checked && !exact && !observation) { // the offer shown, as its last check found it: no fetch
        action = { id: 'describe', mode: 'offer', key: offered, disabled: busy,
            label: partialFor && !data.letter_unavailable ? 'Update description' : 'Describe this update' };
    } else if (canDescribe && !exact && headlineAction(verdict, letter, operation)?.id !== 'describe') {
        action = { id: 'describe', label: 'Check and describe', disabled: busy }; // an offer no check recorded yet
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
        over: over ? [over.line, ...over.notes].filter(Boolean).join(' ') : '',
        overCounted: Boolean(over?.line),
        overItems: over ? [...over.made, ...over.merges] : [],
    };
}

/** Content identity of a rendered description: re-render only when this changes. The markdown itself, never a
 *  length proxy — two different texts of equal length are a different description. */
export function letterContentKey(view) {
    // Status and provenance updates must not replace the text being read.
    return view.markdown;
}
