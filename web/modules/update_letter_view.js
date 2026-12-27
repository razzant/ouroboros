// One update description and its range evidence, projected for the panel and the Apply confirmation. The panel's
// status carries one saved text, one offer and one writer, or a check that did not complete. Apply only shows prose
// and evidence pinned to the confirmed range. `updates.js` owns reads, presses, timers and the DOM; this module only
// interprets the facts it is handed (including the panel's status verdict), so it can render without a page. Its notes
// join sentences that name a task, a range or an error, so each is said here in the interface's language (`fmt`, `tx`)
// and the panel keeps the translation overlay off the line that shows them.

import { fmt, tx } from './i18n.js';
import { attemptTime, checkFailureReason, relativeAge, statusReadFailed } from './update_status.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';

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

/** Only the saved Markdown for the confirmation's exact pins. The panel follows its own status reads. */
export function preflightDescription(preflight) {
    const letter = preflight?.letter;
    return sameRange(preflight?.merge_plan, letter?.key) && letter?.description_current && letter.text
        ? String(letter.text) : '';
}

// Group the local commits separately from incoming review receipts. Give each kind of clue a
// preview even when the other fills the list. Only the server compares histories.
export function conflictHistoryHtml({ duplicate_local_commits: history, code_conflict_paths, doc_conflict_paths }) {
    const count = (code_conflict_paths || []).length + (doc_conflict_paths || []).length;
    const compared = ['ok', 'partial'].includes(history?.scan) && Array.isArray(history.matches);
    const rows = compared ? history.matches : [];
    const groups = [
        ['Matching patches (Git ignores whitespace)', rows.filter(row => row?.kind === 'patch' && row.sha)],
        ['Same title and author time only', rows.filter(row => row?.kind === 'subject_time' && row.sha)],
    ].filter(([, matches]) => matches.length);
    const previewSize = 2, titleLimit = 72;
    const more = groups.some(([, matches]) => matches.length > previewSize
        || matches.some(row => row.official_sha || Array.from(row.subject || '').length > titleLimit));
    const short = sha => `<bdi dir="ltr" data-i18n-authored>${escapeHtml(String(sha).slice(0, 8))}</bdi>`;
    const list = preview => groups.map(([label, matches]) => {
        const items = (preview ? matches.slice(0, previewSize) : matches).map(({ sha, subject, official_sha }) => {
            const chars = Array.from(subject || '');
            const title = preview && chars.length > titleLimit ? chars.slice(0, titleLimit).join('') + '…' : subject;
            // Even for a matching patch, official_sha identifies a title/time match, not necessarily that patch.
            const official = !preview && official_sha ? `<br><span>Official commit with that title and author time</span> ${short(official_sha)}` : '';
            return `<li>${short(sha)} <span><bdi data-i18n-authored>${escapeHtml(title)}</bdi>${official}</span></li>`;
        });
        return `<div><h4 class="updates-letter-label">${label}</h4><ul>${items.join('')}</ul></div>`;
    }).join('');
    const omitted = Number.isInteger(history?.omitted) && history.omitted > 0 ? history.omitted : 0;
    const note = !compared ? 'Could not compare local commits with official history.'
        : history.scan === 'partial' ? 'Only part of the history could be compared.'
        : !rows.length && !omitted ? 'No matches found in the history checked.' : '';
    const total = (template, n) => escapeHtml(fmt(template, { n }));
    return `<div class="updates-conflicts">
        <h4 class="updates-letter-label">${count ? total('Files with conflicts: {n}', count) : 'The update has conflicts'}</h4>
        <div>Ouroboros can resolve the conflicts under review using model quota or API budget.</div>
        <div>Replace installs the official version after you confirm. This removes all local changes from this checkout, including commits missing from this list.</div>
        ${note ? `<div>${note}</div>` : ''}
        ${groups.length ? `<div>${total('Local commit matches in official history: {n}', rows.length + omitted)}</div>
            <div>Later edits may have changed or undone them.</div>` : ''}
        ${omitted ? `<div>${total('Additional matches not shown: {n}', omitted)}</div>` : ''}
        ${groups.length ? `<div class="updates-conflicts-preview">${list(true)}</div>` : ''}
        ${more ? `<details class="ui-disclosure"><summary>Commit details</summary>${list(false)}</details>` : ''}
    </div>`;
}

// The receipt's review keys this reader words; any other key is shown verbatim, never dropped.
const REVIEW_KEYS = new Set(['observed', 'declared', 'state', 'relation']);

/** One commit's review line: its observed verdict beside its record state and the subject relation its merge
 *  request saw, bound to this commit; a receipt that predates them says they were not recorded. */
function reviewLine(review) {
    const seen = 'state' in review || 'relation' in review
        ? `record ${review.state || 'not recorded'}, subject relation at the merge request ${review.relation || 'not recorded'}`
        : 'record state and subject relation at the merge request not recorded';
    const other = Object.entries(review).filter(([key]) => !REVIEW_KEYS.has(key))
        .map(([key, value]) => `; ${key} ${typeof value === 'string' ? value : JSON.stringify(value)}`).join('');
    return `Review observed ${review.observed || 'unknown'}, author declared ${review.declared || 'unknown'}; ${seen}${other}.`;
}

// A receipt's observed verdict that says its merge went in over a review FAIL or with no verdict. PASS, an absent
// or an unrecognized value is not counted: what is unknown names nothing.
const OVER_REVIEW = new Set(['FAIL', 'NOT_PERFORMED', 'QUORUM_FAILED', 'NOT_DISPATCHED', 'unknown']);
const plural = (count, word) => `${count} ${word}${count === 1 ? '' : 's'}`;
// Said wherever this install's own landed rows were not read for a range: unknown, never "none".
const NOT_READ = 'Not read for this range: whether its commits landed over a review FAIL or no verdict is unknown.';

/**
 * A range's review history, from its qualification, said once. `line` counts what it brings over a review FAIL or no
 * verdict: this install's own commits recorded so (`landed_over_review`, written when the check collected the range)
 * and the first-parent merges whose receipt observed it; a commit that is both counts once, as a commit. `made` and
 * `merges` name those items, one Details row each; `notes` say what was not read (older receipts behind the body bound;
 * this install's own rows, for a range checked before they were collected). Both surfaces keep it in Details only, the
 * description first (DESIGN "What's new"). All empty when nothing is named or unread: absent is unknown, never "clean".
 * A row about a `commit` is named by its short SHA and led by its subject, its author's words; what the page says of
 * it is said here, since the row is shown as written.
 * @returns {{line: string, made: Array<{label: string, value: string, commit: boolean}>, merges: Array<{label: string, value: string, commit: boolean}>, notes: string[]}}
 */
export function updateOverReview(facts) {
    const listed = Array.isArray(facts?.commits) ? facts.commits : [];
    const landed = Array.isArray(facts?.landed_over_review) ? facts.landed_over_review.filter((row) => row?.sha) : [];
    const own = new Set(landed.map((row) => row.sha));
    const merged = listed.filter((commit) => !own.has(commit.sha) && OVER_REVIEW.has(commit.receipt?.review?.observed));
    const unread = listed.filter((commit) => !commit.receipt && commit.body_read === false).length;
    const parts = [...(merged.length ? [plural(merged.length, 'merge')] : []),
        ...(landed.length ? [`${plural(landed.length, 'commit')} Ouroboros made on this computer`] : [])];
    // The short SHA names the row; the subject leads its value.
    const item = (row, what) => ({ label: String(row.sha).slice(0, 8), value: `${row.subject ? `${row.subject}\n` : ''}${what}`, commit: true });
    return {
        line: parts.length ? `Went in over a review FAIL or no verdict: ${parts.join(', ')}.` : '',
        made: landed.map((row) => item(row, fmt('Ouroboros made it on this computer; {outcome}', { outcome: `${row.outcome}${/[.!?]"?$/.test(row.outcome) ? '' : '.'}` }))),
        merges: merged.map((commit) => item(commit, tx(commit.receipt.review.observed === 'FAIL'
            ? 'Merged over a review FAIL.' : 'Merged with no review verdict recorded.'))),
        notes: [unread ? `The review receipts of ${plural(unread, 'older commit')} were not read.` : '',
            facts && !Array.isArray(facts.landed_over_review) ? `Made on this computer: ${NOT_READ}` : ''].filter(Boolean),
    };
}

/**
 * The exact range's evidence as the confirmation's detail rows: its review history counted once (updateOverReview),
 * this install's own commits recorded over a review outcome (or that they were not read), every first-parent commit's receipt
 * (declarations stay labelled as such; each observed verdict keeps its own record state and request-time
 * relation), the post-merge read and each observed run. Missing, unread and non-green stay distinct;
 * nothing here becomes a verdict. `commit` and `authored` as the confirmation reads them: a row named by a commit, and
 * a value that is someone's words or an id.
 * @returns {Array<{label: string, value: string, commit?: boolean, authored?: boolean}>}
 */
export function preflightEvidenceRows(preflight) {
    const plan = preflight?.merge_plan || {};
    const facts = preflight?.qualification;
    // The range's commits lead its Details, known checks or not: the dialog's title says the versions (updateTarget).
    const range = { label: 'Commits', value: `${String(plan.base_sha || '').slice(0, 8)} → ${String(plan.target_sha || '').slice(0, 8)}`, authored: true };
    if (!facts || facts.base_sha !== plan.base_sha || facts.target_sha !== plan.target_sha) {
        return [range, { label: 'Checks', value: 'Qualification for this range is unknown.' }];
    }
    // The range's review history once: its count, then this install's own commits by name; each counted merge is named
    // by its own receipt row below, and the rows for its commits and for this install's say what was not read.
    const history = updateOverReview(facts);
    const rows = [range, ...(history.line ? [{ label: 'Review history', value: history.line }] : []), ...history.made];
    if (!Array.isArray(facts.landed_over_review)) {
        rows.push({ label: 'Made on this computer', value: NOT_READ });
    }
    const listed = facts.commits || [];
    const receipts = listed.filter((commit) => commit.receipt).length;
    const unread = listed.filter((commit) => !commit.receipt && commit.body_read === false).length;
    if (receipts < listed.length) {
        rows.push({ label: 'Review receipts', value: `${receipts} of the ${plural(listed.length, 'commit')} listed here carry one${
            unread ? `; ${unread} commit ${unread === 1 ? 'body was' : 'bodies were'} not read` : ''}. Without a receipt the review is unknown.` });
    }
    for (const commit of listed) {
        // The short SHA names the row; the subject leads its value, where a long one has room.
        const label = String(commit.sha).slice(0, 8);
        const lines = commit.subject ? [String(commit.subject)] : [];
        if (!commit.receipt) {
            lines.push(tx(commit.body_read === false ? 'Commit body not read; qualification unknown.' : 'No qualification receipt.'));
            rows.push({ label, value: lines.join('\n'), commit: true });
            continue;
        }
        for (const check of commit.receipt.checks || []) {
            const line = `${check.name} ${check.status} (${check.source || 'unknown source'})${check.detail ? `; ${check.detail}` : ''}`;
            lines.push(/[.!?]$/.test(line) ? line : `${line}.`);
        }
        lines.push(reviewLine(commit.receipt.review || {}));
        rows.push({ label, value: lines.join('\n'), commit: true });
    }
    const github = facts.github || {};
    rows.push({ label: 'GitHub checks', value: `${github.status || 'unknown'}${github.reason ? `; ${github.reason}` : ''}.`, authored: Boolean(github.reason) });
    for (const run of github.runs || []) {
        const covers = run.covered_shas?.length
            ? `\nThis run also covers: ${run.covered_shas.map((sha) => sha.slice(0, 8)).join(', ')}.` : '';
        // run_id is the identifier in the run's URL, not the sequential run number GitHub shows as #N, so the label says ID.
        const exact = Number.isSafeInteger(run.run_id) && run.run_id > 0
            && Number.isSafeInteger(run.attempt) && run.attempt > 0;
        const identity = exact ? ` · run ID ${run.run_id}, attempt ${run.attempt}` : '';
        const link = exact ? exactPostMergeAttemptUrl(run) : run.url;
        // A kept observation of an attempt that had not settled says what was last seen, never what it is now.
        const unsettled = run.retained === true && !run.conclusion && run.status && run.status !== 'completed';
        const outcome = unsettled ? `final outcome unknown, last seen ${run.status}` : run.conclusion || run.status || 'unknown';
        rows.push({ label: `${String(run.sha).slice(0, 8)} post-merge${identity}`,
            value: `${outcome}${run.retained === true ? ' (previously observed)' : ''}${link ? ` ${link}` : ''}${covers}`, commit: true });
    }
    if (github.missing_shas?.length) {
        rows.push({ label: 'No matching run observed', value: github.missing_shas.map((sha) => sha.slice(0, 8)).join(', '), authored: true });
    }
    return rows;
}

// The run URL supplies the existing GitHub repository; only the observed numeric identity selects the attempt.
function exactPostMergeAttemptUrl(run) {
    const match = typeof run.url === 'string' && run.url.match(
        /^https:\/\/github\.com\/([A-Za-z0-9-]+\/[A-Za-z0-9._-]+)\/actions\/runs\/([1-9]\d*)(?:\/attempts\/[1-9]\d*)?$/);
    if (!match || match[2] !== String(run.run_id)) return '';
    return `https://github.com/${match[1]}/actions/runs/${run.run_id}/attempts/${run.attempt}`;
}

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
    return tx(how ? `The last description task ${how} without saving a description.`
        : 'The last description task left no readable result; nothing was saved.');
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
    const range = own ? '' : shortRange(request.key), task = request.taskId;
    if (request.unknown) return [fmt('The description task’s status is unknown (task {task}); no new author will be requested until its status can be read.', { task }),
        range ? fmt('That task covers {range}.', { range }) : ''].filter(Boolean).join(' ');
    const state = request.stopping ? 'has been asked to stop' : ({ held: 'is on hold', pausing: 'is being paused' })[request.stop]
        || LIVE_REQUEST_STATUSES.get(request.status);
    // The template spells what the request says of itself: the range where the section shows another, and when it was asked.
    const asked = attemptTime(request.requestedAt), of = range ? ' of {range}' : '', what = `description${of}${asked ? ' you asked for on {asked}' : ''}`;
    const said = (template) => fmt(template, { task, range, asked });
    if (request.saved) return said(`Ouroboros saved the description${of}; its task ({task}) ${state}.`);
    return [said(request.status === 'running' && !request.stop && !request.stopping ? `Ouroboros is writing the ${what} (task {task}).`
        : `The ${what} is not saved yet; its task ${state} (task {task}).`),
    replacing ? tx('The displayed text stays until its replacement is saved.') : ''].filter(Boolean).join(' ');
}

/** Who wrote the shown text, for which version and which changes; '' when there is nothing to name. The template spells
 *  only what is known: its parts are one sentence, which another language orders its own way. */
export function provenanceWords(view, author) {
    const changes = (range) => (range ? fmt('Changes {range}.', { range }) : '');
    if (!view.markdown) return changes(shortRange(view.writeKey));
    const { authorVersion: version, targetVersion: about } = view.meta, { task_id: task, model, requested } = author || {};
    const where = task ? ` in task {task}${model ? ' ({model})' : ''}${requested ? ', at your request' : ''}` : '';
    return [fmt(`Written by Ouroboros${version ? ' {version}' : ''}${where}${about ? ' about {about}' : ''}.`, { version, task, model, about }),
        changes(view.covers)].filter(Boolean).join(' ');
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
    return refused ? fmt('Could not request a description: {error}', { error: said })
        : fmt('This press received no confirmation ({error}); whether it requested a description is unknown.', { error: detail });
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
        ? fmt('This description covers an earlier update ({range}); changes found since are not in it.', { range: shortRange(key) }) : '';
    let textNote = '';
    if (observation) {
        textNote = tx(markdown ? 'Showing the last readable description until the next successful refresh.'
            : 'The next successful refresh will show whether a description is available.');
    } else if (failure) {
        const when = attemptTime(failure.failedAt);
        textNote = `${when ? fmt('Refresh failed on {when}.', { when }) : tx('Refresh failed.')} ${tx(markdown ? 'Previous description kept.' : 'No description is available yet.')}`;
    } else if (!markdown) {
        textNote = request?.held ? '' : ended || tx('No description of this update yet.');
    } else if (otherRange && !partialFor) {
        textNote = fmt(otherBase ? 'This description covers the same target from another starting version ({range}).'
            : 'This description covers an earlier update ({range}).', { range: shortRange(key) });
    } else if (movedPast) {
        textNote = tx('This description was written for an earlier update.');
    } else if (exact && request?.held && !samePackage) textNote = tx('This description covers the available update.');
    if (ended && markdown) textNote = textNote ? `${textNote} ${ended}` : ended;
    const writer = data.letter_unavailable ? '' : writerNote(request, samePackage && !unknownOffer,
        Boolean(markdown && request && sameRange(key, request.key)));
    // Another range's known writer holds the door, including while it is paused.
    const after = offered && request?.held && !request.unknown && !samePackage && !exact
        ? fmt('The available update ({range}) can be described once that task ends.', { range: shortRange(offered) }) : '';
    const note = [textNote, partialNote, writer, after, !unknownOffer ? '' : tx(verdict.state === 'unchecked'
        ? 'The selected channel has not been checked yet.' : 'The current update range is not known.')].filter(Boolean).join(' ');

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
