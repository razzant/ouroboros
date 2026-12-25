/** Helper sessions on another computer (docs/DESIGN.md §5 "Room work status" › "A session on another computer"): what
 * GET /api/engine-connections says of each (`sessions`, `panic`, `places`; the twins below), said where the owner looks,
 * never as more than it is.
 *
 * - Once one of a card's runs is elsewhere, each delegated row names the computer its own recorded run names (`places`,
 *   asked by run id): This Mac only where that record says so, nothing while it is unknown.
 * - Each session on another computer has its own Details block (Runs on, "If MacBook Pro goes silent", Sent, Still to
 *   come, Started by, the files still there with "Let them go") and its own foot line while something is not confirmed
 *   (the ring and its word, never colour alone): two workers on one card keep two, an ended one keeps its history.
 * - A press says Applying… until its answer, then that answer's own word (applied, not applied and why, sent and not
 *   confirmed); the choice shown is always the one the engine confirmed.
 * - Under the room's bar, in flow: per computer, "<computer> unreachable since 18:38 · …" with Check (a group promises
 *   only what each of its sessions does); after Panic, "N sessions on <computer>: stop asked, not confirmed; …", said at
 *   once from what is known, never behind a read. Its provisional marks belong to those sessions, not later work.
 *   After a newer read or a reload, count only the stops Emergency Stop's record still owes (`owed_stops`).
 *
 * Every time is "no later than" or conditional: a confirmed deadline is the engine's promise, and only while that engine
 * runs and stops every process of the session (its `cgroup` boundary). One read serves every room, asking by id only
 * the runs whose place or facts may still change, whether or not a computer is still saved (a removed computer's
 * sessions keep their history, and a stop still owed there is asked about until it is settled). Two sessions under one run id are said as that, never one's
 * policy or controls shown for the other. */
import { apiClient, withinRequestLifetime } from './api_client.js';
import { LOCAL, MAC_NAME, adoptListing, computerMarkHtml, computersOf } from './computers.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { patchRows, rowFrom, writeText } from './kept_rows.js';
import { controlIcon } from './page_icons.js';
import { restoreFocusWithoutReveal } from './scroll_fade.js';
import { statusMarkHtml } from './status_mark.js';
import { noticesBelow } from './toast.js';
import { escapeHtmlAttr as esc } from './utils.js';
import { fmt, tx, withPassiveLookups } from './i18n.js';

export const STOP_AFTER_MIN = 15;
export const APPLIES_NOW = 'Applies to this running session now.';
const READ_EVERY_MS = 30_000;
const READ_LIFETIME_MS = 20_000;  // one read: a later one never waits behind one that outlived it
const ASK_AGAIN_MS = 2_000;  // a card naming a run no read answered yet asks at most this often
const RUNS_PER_READ = 64;  // one bounded batch of the visible cards' runs
const RING = statusMarkHtml('remote-session-ring', { shape: 'ring', hue: 'ink' });

/* ---- Words ---------------------------------------------------------------------------------------------------------- */

/** "18:53" in this Mac's clock from epoch seconds; '' when unknown. */
export function hhmm(epochSec) {
    if (!Number.isFinite(Number(epochSec)) || epochSec === null) return '';
    const at = new Date(Number(epochSec) * 1000);
    return `${String(at.getHours()).padStart(2, '0')}:${String(at.getMinutes()).padStart(2, '0')}`;
}
/** "18:53:07": a confirmed deadline is said to its second (the contract's "stops no later than"). */
export function hhmmss(epochSec) {
    const minutes = hhmm(epochSec);
    return minutes && `${minutes}:${String(new Date(Number(epochSec) * 1000).getSeconds()).padStart(2, '0')}`;
}
/** "in 11 min" from now (epoch ms); "now" once it is due. */
export function inMinutes(epochSec, nowMs = Date.now()) {
    const left = Math.ceil((Number(epochSec) * 1000 - nowMs) / 60_000);
    return left > 0 ? fmt('in {n} min', { n: left }) : tx('now');
}
const live = (session) => !session?.ended;
const confirmedEnd = (session) => (session?.confirmed && session.ends_at !== null && session.ends_at !== undefined ? session.ends_at : null);
/** The end its engine promised for all of a session's work: confirmed, where a deadline stops every process (cgroup). */
const promisedEnd = (session) => (session?.boundary === 'cgroup' ? confirmedEnd(session) : null);
/** A recorded place that is another computer: never this one, never an unknown ''. */
const elsewhere = (place) => typeof place === 'string' && place !== '' && place !== LOCAL;
const panicTarget = (session) => JSON.stringify([session.computer, session.invocation_id, session.run_id]);

const enforcingWords = (where) => fmt('{where} is stopping it: its deadline came', { where });

/** What ends this session by itself, conditionally: the engine's confirmed deadline and what it stops then, or that
 *  none is confirmed yet. */
export function endWords(session, where, { sentenceStart = false } = {}) {
    const end = confirmedEnd(session);
    if (session?.engine_not_running) return fmt(sentenceStart ? 'Engine not running on {where} — work there may continue, not confirmed'
        : 'engine not running on {where} — work there may continue, not confirmed', { where });
    if (session?.deadline_state === 'enforcing') return enforcingWords(where);
    if (end === null) return tx(sentenceStart ? 'Its end is not confirmed yet' : 'its end is not confirmed yet');
    const time = hhmm(end);
    if (session.boundary === 'cgroup') return fmt('Permission ends at {time}; if the {where} engine is running, it stops this work', { time, where });
    return fmt(session.boundary === 'marker'
        ? 'Permission ends at {time}; the {where} engine then stops only its marked processes, and work started through other services may go on'
        : 'Permission ends at {time}; whether the {where} engine then stops all of this work is not confirmed', { time, where });
}

// A start its engine accepted nothing for ends its record with that refusal's code (`remote_deadline.START_UNACCEPTED`).
const START_UNACCEPTED = new Set(['run_deadline_unsupported', 'run_deadline_passed']);
// An earlier version ended a start's record with these codes too; they say no more than the code itself.
const EARLIER_START_ENDS = new Map([
    ['run_deadline_expired', 'its deadline ended it there ({code})'],
    ['run_deadline_record_unavailable', 'its engine could not keep its deadline record there ({code})'],
]);

/** How a session there ended, in the engine's own terms (`end_cause`, `deadline_state`, its word), never guessed. */
export function endedWords(session) {
    const word = String(session?.ended || '');
    if (START_UNACCEPTED.has(word)) return fmt('its engine accepted nothing there ({code}); nothing ran', { code: word });
    if (EARLIER_START_ENDS.has(word)) return fmt(EARLIER_START_ENDS.get(word), { code: word });
    if (session?.end_cause === 'deadline_queued') return tx('its deadline passed while it waited in the queue there; nothing ran');
    if (session?.end_cause === 'deadline_before_run') return tx('its deadline ended it there before its run began');
    // No stage proven, or an earlier record's guess from a missing start time: the cause alone.
    if (session?.end_cause === 'deadline_ended' || session?.end_cause === 'deadline_before_start') return tx('its deadline ended it there');
    if (session?.end_cause === 'deadline' || word === 'expired') {
        const stop = session.enforcement;
        const detail = stop?.result === 'confirmed' ? tx('the server confirmed its processes are gone')
            : stop?.result !== 'unresolved' ? '' : stop.reason
                ? fmt('the server could not confirm every process stopped ({reason})', { reason: stop.reason })
                : tx('the server could not confirm every process stopped');
        return [tx('stopped there by its deadline'), detail].filter(Boolean).join(' · ');
    }
    switch (word) {
    case 'interrupted': return tx('interrupted there when its engine restarted; not started again');
    case 'closed': case 'succeeded': case 'completed': return tx('ended there');
    case 'failed': return tx('failed there');
    case 'cancelled': return tx('cancelled there');
    case 'test_session': return tx('a test session, ended there');
    default: return fmt('ended there ({code})', { code: word });
    }
}

/** Where the session stands there, for its Runs on row. */
function runsOnWords(session, end, where) {
    if (session.ended) return endedWords(session);
    if (session.deadline_state === 'enforcing') return enforcingWords(where);
    if (session.deadline_state === 'unknown') return fmt('its deadline there is in a state this computer does not know ({state})',
        { state: session.deadline_word || tx('unnamed') });
    const time = hhmmss(end);
    const words = end === null ? tx('deadline not confirmed yet') : fmt(session.boundary === 'cgroup' ? 'stops no later than {time}'
        : session.boundary === 'marker' ? 'its deadline there is {time}; then only its marked processes stop'
            : 'its deadline there is {time}; whether all of it stops then is not confirmed', { time });
    return session.refused_code ? fmt('its engine did not accept the renewal ({code}); {deadline}',
        { code: session.refused_code, deadline: words }) : words;
}

/** Whether a Stop of the session is asked (the owner's, Panic's owed one, or this page's Panic): an intent, never a
 *  delivered stop, until its engine says it ended. */
const stopAsked = (session, panicked = false) => Boolean(session?.stop_owed || session?.stop_requested || panicked);

/** The card's always-visible line while something about the session is not confirmed, with its chip; null otherwise.
 *  `panicked`: this page pressed Panic, so a stop was asked whatever the last read said. */
export function sessionLine(session, where, { panicked = false } = {}) {
    if (!session || session.deliveryOnly || !live(session)) return null;
    const owed = stopAsked(session, panicked);
    if (session.deadline_state === 'enforcing' && !owed && !session.unreachable_since) {
        return { chip: tx('Stopping'), check: true, text: endWords(session, where) };
    }
    if (session.refused_code && !(owed || session.engine_not_running || session.unreachable_since)) {
        return { chip: tx('Unconfirmed'), check: true, text: fmt('Renewal not accepted there ({code}) · {end}', {
            code: session.refused_code, end: endWords(session, where),
        }) };
    }
    if (!(owed || session.engine_not_running || session.unreachable_since)) return null;
    const end = endWords(session, where);
    return { chip: tx(owed ? 'Stop asked, not confirmed' : 'Unconfirmed'), check: true, text: session.unreachable_since
        ? fmt('No answer since {time} · {end}', { time: hhmm(session.unreachable_since), end }) : end };
}

/** "Finish on its own until": the saved time, else the next whole half hour at least two hours from now. */
export function finishUntilOf(session, nowMs = Date.now()) {
    if (session?.policy === 'finish_until' && Number.isFinite(Number(session.finish_until)) && session.finish_until) return Number(session.finish_until);
    const half = 30 * 60;
    return Math.ceil((nowMs / 1000 + 2 * 3600) / half) * half;
}

/** The words for `change`, the owner's last press its engine did not confirm: sent and not confirmed, or not applied and why. */
export function changeWords(change) {
    if (!change || typeof change !== 'object' || !change.state) return '';
    const what = change.policy === 'finish_until' ? finishWords(change.finish_until) : stopWords();
    const at = change.at ? ` ${fmt('at {time}', { time: hhmm(change.at) })}` : '';
    if (change.state === 'unknown') return fmt('{what}, sent{at}: whether it applied there is not known; the deadline there has moved on since.', { what, at });
    return change.state === 'unconfirmed'
        ? fmt('{what}, sent{at}: its answer did not come, so it is not confirmed; the next read says whether it applies.', { what, at })
        : fmt('{what}, asked{at}: not applied there{detail}.', { what, at, detail: parenthetical(change.code) });
}

const finishWords = (until) => fmt('Finish on its own until {time}', { time: hhmm(until) });
const stopWords = () => fmt('Stop after {n} min', { n: STOP_AFTER_MIN });
const parenthetical = (value) => (value ? ` (${value})` : '');

const PRESSED = {
    unreachable: 'Not applied: its computer did not answer',
    conflict: 'Not applied: the deadline there changed meanwhile',
    terminal: 'Not applied: it has ended there',
    enforcing: 'Not applied: its deadline came, and it is being stopped there',
    unknown: 'Not applied: its deadline there is in a state this computer does not know',
    record_unavailable: 'Not applied: its engine could not save it; try again',
    stopping: 'Not applied: its Stop was asked',
    pending: 'Not applied: an earlier change sent there is not confirmed yet; the next read settles it',
    moved: 'Sent, not confirmed: the deadline there moved on before this computer read it back; whether it applied is not known',
    unbound: 'Not applied: this computer cannot prove which engine and store it runs on',
    clock_unknown: 'Not applied: its engine\'s clock is not measured yet; try again',
    record_busy: 'Not applied: its record on this computer could not be written; try again',
    refused: 'Not applied: its engine refused it',
    unconfirmed: 'Sent, not confirmed: its answer did not come; the next read says whether it applies',
};
/** What a press's answer says beside the choice: '' when the engine confirmed it (the choice then shows it). */
export function pressWords(answer) {
    const words = PRESSED[answer?.outcome];
    return typeof words === 'string' ? `${tx(words)}${parenthetical(answer.message || answer.code)}.` : '';
}

/** A press whose request failed: this Mac's own refusal (4xx) changed nothing; anything else (no answer, a fault after
 *  it may have been sent) leaves its outcome unknown until the next read. */
export function failedPressWords(error) {
    const status = Number(error?.status) || 0;
    const why = String(error?.message || error || '');
    return status >= 400 && status < 500 ? fmt('Not applied: {why}', { why })
        : fmt('Not confirmed: its answer did not come{detail}; the next read says what holds there.', { detail: parenthetical(why) });
}

/** The Details rows of one session, `[label, html]`; only facts the server sent. `note` is what this page's last press
 *  was answered, `asking` that a press waits for its answer, `panicked` that this page pressed Panic. */
export function sessionRows(session, { computers = null, nowMs = Date.now(), note = '', asking = false, panicked = false } = {}) {
    return factRows(session, { computers, nowMs, note, asking, panicked }).map(([name, value]) => [name, value]);
}

function factRows(session, { computers, nowMs = Date.now(), note = '', asking = false, releasing = false, panicked = false }) {
    if (!session) return [];
    const where = computers ? (computers.engines || []).find((entry) => entry.name === session.computer)?.label || session.computer : session.computer;
    if (session.deliveryOnly) return [
        [tx('Runs on'), `${computerMarkHtml(session.computer, computers, { size: 12 })} · ${esc(tx('session permission not confirmed'))}`, 'place'],
        [tx('Returned'), esc(stillToComeWords(session, [], where)), 'return'],
    ];
    const end = confirmedEnd(session);
    const rows = [[tx('Runs on'), `${computerMarkHtml(session.computer, computers, { size: 12 })} · ${esc(runsOnWords(session, end, where))}`, 'place']];
    if (live(session)) {
        const until = finishUntilOf(session, nowMs);
        const stopped = stopAsked(session, panicked);  // its Stop was asked: nothing lengthens it, nothing is offered
        const off = asking ? ' aria-busy="true" disabled' : stopped ? ' disabled' : '';
        const choice = (policy, words, attrs = '') => `<button type="button" class="ui-segment${session.policy === policy ? ' active' : ''}" role="radio"`
            + ` aria-checked="${session.policy === policy}" data-remote-policy="${policy}"${attrs}${off}>${esc(words)}</button>`;
        const ends = endWords(session, where, { sentenceStart: true });
        const said = note || (asking ? tx('Applying…') : stopped ? tx('Its Stop was asked: nothing lengthens it any more.')
            : changeWords(session.change));
        const policyLabel = fmt('If {computer} goes silent', { computer: MAC_NAME });
        rows.push([policyLabel, `<div class="ui-segment-group remote-session-policy" role="radiogroup" aria-label="${esc(policyLabel)}"`
            + ` data-remote-invocation="${esc(session.invocation_id)}">${choice('stop', stopWords())}`
            + `${choice('finish_until', finishWords(until), ` data-until="${until}"`)}</div>`
            + `<span class="remote-session-note">${esc(tx(APPLIES_NOW))} ${esc(ends)}.</span>`
            + `<span class="ui-result" data-remote-result role="status" aria-live="polite"${(note || (!asking && !stopped && changeWords(session.change)))
                ? ' data-tone="danger"' : ''}>${esc(said)}</span>`, 'policy']);
    }
    const sent = sentWords(session.sent);
    if (sent) rows.push([tx('Sent'), esc(sent), 'sent']);
    const files = Array.isArray(session.files_waiting) ? session.files_waiting : [];
    const coming = stillToComeWords(session, files, where);
    if (coming) rows.push([tx('Still to come'), esc(coming), 'return']);
    const by = startedByWords(session);
    if (by) rows.push([tx('Started by'), `<span data-i18n-skip>${esc(by)}</span>`, 'starter']);
    if (files.length) rows.push([tx('Files'), filesHtml(session, files, where, releasing), 'files']);
    return rows;
}

/** A held entry naming a folder (`dir/`, `./`): a part of what waits there its collector could not list, never one file. */
const isFolder = (file) => String(file?.path || '').endsWith('/');

/** The files still on that computer: each named one with its size and why it stayed, a folder not listed in full as
 *  that; a hold record this Mac could not read is said as that, never as a file name or a file to fetch. "Let them
 *  go" lets that copy go. */
function filesHtml(session, files, where, releasing) {
    const named = files.filter((file) => file?.path);
    return `<div data-remote-file-summary>${named.length ? `<ul class="remote-session-files">${named.map((file) => `<li><span data-i18n-skip>${esc(file.path)}</span>`
        + ` · ${esc(isFolder(file) ? tx('a folder not listed in full') : fileSizeWords(file.bytes))}`
        + `${file.reason ? ` · ${esc(file.reason)}` : ''}</li>`).join('')}</ul>` : ''}`
        + (named.length < files.length ? `<span class="remote-session-note">${esc(tx('This computer could not read its record of what waits there.'))}</span>` : '')
        + `<span class="remote-session-note">${esc(fmt('Still on {where}, not copied back.', { where }))}</span></div>`
        + `<button type="button" class="btn btn-ghost btn-sm" data-remote-release="${esc(session.invocation_id)}"`
        + `${releasing ? ' aria-busy="true" disabled' : ''}>${esc(tx('Let them go'))}</button>`;
}

const count = (n, one, many) => fmt(Number(n) === 1 ? one : many, { n: Number(n), count: Number(n).toLocaleString('en-US') });
const filesCount = (n) => count(n, '{count} file', '{count} files');
const outputCount = (n) => count(n, '{count} output', '{count} outputs');

/** What this Mac sent when the session was staged: the files in its copy, the instructions with the memory they
 *  carry, the attached inputs, and when; '' when it was not recorded. */
export function sentWords(sent) {
    if (!sent || typeof sent !== 'object') return '';
    const inputs = Number(sent.inputs) || 0;
    const params = { files: filesCount(sent.files || 0), bytes: sizeWords(sent.bytes), instructions: sizeWords(sent.instructions_bytes) };
    return (inputs ? fmt("{files} ({bytes}), the task's instructions with the memory they carry ({instructions}) and {inputs}",
        { ...params, inputs: count(inputs, '{count} attached input', '{count} attached inputs') })
        : fmt("{files} ({bytes}), the task's instructions with the memory they carry ({instructions})", params))
        + (sent.at ? ` · ${hhmm(sent.at)}` : '');
}

/** What has not come back yet: the changed files and outputs while it works, else what came home and what still
 *  waits there. Never a result nobody announced. */
export function stillToComeWords(session, files = [], where = session?.computer) {
    const folders = files.filter((file) => file?.path && isFolder(file)).length;
    const named = files.filter((file) => file?.path).length - folders;
    const unlisted = folders ? count(folders, '{count} folder not listed in full', '{count} folders not listed in full') : '';
    const parts = named && folders ? fmt('{files} and {folders}', { files: filesCount(named), folders: unlisted })
        : named ? filesCount(named) : unlisted || tx('files this computer cannot name');
    const waiting = files.length ? fmt('{files} still on {where} (below)', { files: parts, where }) : '';
    const back = session.returned;
    // undefined: the run's own record is not read yet (`returnedFor`); null: there is no receipt to show.
    if (back === undefined) return waiting ? fmt('File return not confirmed yet; {waiting}', { waiting }) : tx('File return not confirmed yet');
    if (!back) return live(session) ? (waiting ? fmt('Its changed files and outputs, when it ends; {waiting}', { waiting })
        : tx('Its changed files and outputs, when it ends')) : waiting || tx('Its changed files and outputs: return not confirmed');
    if (back.state === 'unlisted') {  // its listing never came: no count is known, none came, and nothing comes now
        const own = back.outcome === 'ended' ? tx('its run ended without success and made no list of changed files')
            : back.outcome === 'released' ? tx('its list of changed files never came back, and you let its files go')
                : fmt('its list of changed files never came back, and {where} no longer held it, so its files could not be fetched', { where });
        if (waiting) return fmt('{waiting}; {result}', { waiting, result: own });
        if (!session.deliveryOnly) return fmt('Nothing; {result}', { result: own });
        return back.outcome === 'ended' ? tx('Its run ended without success and made no list of changed files')
            : back.outcome === 'released' ? tx('Its list of changed files never came back, and you let its files go')
                : fmt('Its list of changed files never came back, and {where} no longer held it, so its files could not be fetched', { where });
    }
    const at = Number.isFinite(back.at) ? ` ${fmt('at {time}', { time: hhmm(back.at) })}`
        : back.ignored || back.evidence_files || back.changed_files ? ` ${tx('(time unknown)')}` : '';
    if (back.state === 'outputs_returned') {
        const result = fmt('{outputs} came back{at}; full return not confirmed', { outputs: outputCount(back.ignored), at });
        return waiting ? fmt('{waiting}; {result}', { waiting, result }) : result;
    }
    const came = [Number.isFinite(back.changed_files) ? count(back.changed_files, '{count} changed file', '{count} changed files') : tx('its changes'),
        ...(back.ignored ? [outputCount(back.ignored)] : back.ignored === null ? [tx('output count unknown')] : []),
        ...(back.evidence_files ? [count(back.evidence_files, '{count} evidence file', '{count} evidence files')] : [])];
    const partsShown = came.join(', ');
    return waiting ? fmt(session.deliveryOnly ? '{waiting}; Came back{at}: {parts}' : '{waiting}; came back{at}: {parts}',
        { waiting, at, parts: partsShown }) : fmt(session.deliveryOnly ? 'Came back{at}: {parts}' : 'Nothing; came back{at}: {parts}', { at, parts: partsShown });
}

/** Who started it: this Ouroboros on this computer, or another one (its short id). */
export function startedByWords(session) {
    if (!session?.started_by && session?.started_here === undefined) return '';
    const at = session.sent?.at ? ` · ${hhmm(session.sent.at)}` : '';
    const starter = session.started_by ? String(session.started_by).slice(0, 8) : tx('unknown');
    return (session.started_here ? fmt('Ouroboros on {computer}', { computer: MAC_NAME })
        : fmt('another Ouroboros ({starter})', { starter })) + at;
}

export function sizeWords(bytes) {
    const n = Number(bytes) || 0;
    return n >= 1e9 ? fmt('{size} GB', { size: (n / 1e9).toFixed(1) })
        : n >= 1e6 ? fmt('{size} MB', { size: Math.round(n / 1e6) })
            : n >= 1e3 ? fmt('{size} KB', { size: Math.round(n / 1e3) }) : fmt('{size} B', { size: n });
}

/** A waiting file's size: 'size unknown' when its record has none; a real 0 is 0 B. */
export const fileSizeWords = (bytes) => (typeof bytes === 'number' && Number.isFinite(bytes) && bytes >= 0 ? sizeWords(bytes) : tx('size unknown'));

/** The banner's line for the sessions of one computer that does not answer ('' when it answers). A group promises only
 *  what each of its sessions does: one without a promised end leaves the time unsaid. The time is the engine's own
 *  promise, never a confirmation (contract run-deadline/1, item 10). */
export function outageWords(sessions, where, nowMs = Date.now()) {
    const group = (Array.isArray(sessions) ? sessions : [sessions]).filter((session) => session && live(session) && session.unreachable_since);
    if (!group.length) return '';
    const since = Math.min(...group.map((session) => Number(session.unreachable_since)));
    const ends = group.map(promisedEnd);
    const end = ends.includes(null) ? null : Math.max(...ends);
    const n = group.length;
    const what = n === 1 ? tx('this work') : fmt('these {n} sessions', { n });
    const status = end === null ? fmt('when it stops {what} is not confirmed yet', { what })
        : fmt('its engine promised to stop {what} by {end}, {remaining}; not confirmed', { what, end: hhmm(end), remaining: inMinutes(end, nowMs) });
    return fmt(group.some((session) => stopAsked(session)) ? '{where} unreachable since {since} · stop not confirmed, {status}'
        : '{where} unreachable since {since} · {status}', { where, since: hhmm(since), status });
}

/** Show the number permitted to finish separately from the latest stop bound for all sessions. */
export function panicLines(panic, label = (name) => name) {
    return (Array.isArray(panic) ? panic : []).filter((line) => Number(line?.unconfirmed) > 0).map((line) => {
        const n = Number(line.unconfirmed);
        const finishing = Number(line.finishing) || 0;
        const last = line.latest_end ? hhmmss(line.latest_end) : '';
        const where = line.computer ? label(line.computer) : tx('a computer whose record cannot be read');
        return fmt(n === 1 ? '{n} session on {where}: stop asked, not confirmed' : '{n} sessions on {where}: stop asked, not confirmed', { n, where })
            + (finishing ? `; ${fmt('{n} allowed to finish on their own', { n: finishing })}` : '')
            + (last ? `; ${fmt('the last stops no later than {last}', { last })}`
                : finishing || Number(line.ends_unknown) > 0 ? `; ${tx('when the last stops is not confirmed yet')}` : '');
    });
}

/** The Panic lines after a reload, from Emergency Stop's own record per computer (`owed`: its `owed_stops`): a count
 *  with no time, since that record binds no stop to one session's deadline. An unread record is never adopted (a
 *  listing whose ledger was not read, or whose counts are not whole, is incomplete: completeListing), so the last
 *  known count stands instead of a "could not be read" line. */
function owedPanicLines(owed, label) {
    return [...owed].flatMap(([name, n]) => (n > 0
        ? [fmt(n === 1 ? '{n} stop on {where} asked by Emergency Stop, not confirmed'
            : '{n} stops on {where} asked by Emergency Stop, not confirmed', { n, where: label(name) })] : []));
}

/* ---- One read for every room ------------------------------------------------------------------------------------- */

const stores = new WeakMap();  // one per API client: every room of a page shares its reads
function storeFor(api) {
    let store = stores.get(api);
    if (!store) {
        store = { sessions: [], panic: [], at: 0, reading: null, since: 0, seq: 0, readingSeq: 0, adopted: 0, listeners: new Set(),
            panicPending: null, panicTargets: new Set(), onPanic: null, onLanguage: null,
            asking: new Set(), releasing: new Set(),  // independent actions by invocation across rooms
            pollOrder: new Set(),  // eligible visible ids in the order they are due to be asked
            owed: new Map(),  // computer -> stops Emergency Stop's own record still owes there (runs and run-id-less starts); null: unread
            places: new Map(),  // run id -> last addressed custody fact (place and return, not policy)
            facts: new Map(),  // run id -> its own RemoteSessionFacts (live, or asked for by id: an ended one's too)
            ambiguous: new Set(),  // run ids more than one listed session carries: neither speaks for a card
            timer: 0,  // the page's one half-minute read, while a room is mounted (pagePoll)
            wanted: new Map() };  // a room -> the run ids its cards show
        stores.set(api, store);
    }
    return store;
}
const notify = (store) => { for (const listener of [...store.listeners]) listener(); };

/** What came back for a run, from its own addressed record (`places`, asked by id) and for the session that record
 *  binds; never a live permission row's `returned`, which may be older than the delivery. undefined until it is read. */
function returnedFor(place, session) {
    return place?.invocation_id && (!session || (session.invocation_id === place.invocation_id && session.computer === place.computer))
        ? place.returned : undefined;
}

/** A run no read changes any more: on this computer, or ended elsewhere with all of it home. */
function settledRun(store, id) {
    const place = store.places.get(id);
    if (place?.computer === LOCAL) return true;
    const session = store.facts.get(id);
    const returned = returnedFor(place, session);
    return Boolean(elsewhere(place?.computer) && session?.ended && returned
        && returned.state !== 'outputs_returned' && !(session.files_waiting || []).length);
}
/** The runs that can change: never answered, or not yet settled (asked by id until an addressed answer settles them,
 *  a removed computer's included). New cards join behind runs already waiting for their turn, newest first within the
 *  arriving group. */
function runsToAsk(store) {
    const ids = new Set();
    for (const runs of store.wanted.values()) {
        for (const id of runs) if (!settledRun(store, id)) ids.add(id);
    }
    for (const id of store.pollOrder) if (!ids.has(id)) store.pollOrder.delete(id);
    for (const id of [...ids].reverse()) store.pollOrder.add(id);
    const batch = new Set([...store.pollOrder].slice(0, RUNS_PER_READ));
    return [...ids].filter((id) => batch.has(id));
}
function adopt(store, answer) {
    store.sessions = (Array.isArray(answer?.sessions) ? answer.sessions : []).filter((session) => session?.run_id);
    store.panic = Array.isArray(answer?.panic) ? answer.panic : [];
    store.owed = new Map((Array.isArray(answer?.connections) ? answer.connections : []).filter((row) => row?.name)
        .map((row) => [String(row.name), row.owed_stops.runs + row.owed_stops.starts]));
    for (const place of Array.isArray(answer?.places) ? answer.places : []) {
        if (!place?.run_id) continue;
        const id = String(place.run_id);
        store.places.set(id, place);
        if (place.computer) store.facts.delete(id);  // this batch answers its binding, including absence of a session
    }
    const listed = new Map();  // run id -> how many listed sessions carry it
    for (const session of store.sessions) listed.set(String(session.run_id), (listed.get(String(session.run_id)) || 0) + 1);
    store.ambiguous = new Set([...listed].filter(([, n]) => n > 1).map(([id]) => id));
    for (const session of store.sessions) {
        const id = String(session.run_id);
        const place = store.places.get(id);
        if (place?.invocation_id && (place.invocation_id !== session.invocation_id || place.computer !== session.computer)) {
            store.ambiguous.add(id);
        }
        if (store.ambiguous.has(id) || place?.computer === LOCAL) store.facts.delete(id);
        else store.facts.set(id, session);
        if (!live(session)) store.panicTargets.delete(panicTarget(session));
    }
    const keep = new Set([...store.sessions.map((session) => String(session.run_id)),
        ...[...store.wanted.values()].flatMap((runs) => [...runs])]);
    for (const map of [store.places, store.facts]) for (const id of [...map.keys()]) if (!keep.has(id)) map.delete(id);
}
/** One read, adopted only when no newer one was. A read that outlived its lifetime is never waited for, and one begun
 *  no later than read `after` (the last one begun before Panic) is never joined. */
function readSessions(store, api, { after = 0 } = {}) {
    if (store.reading && store.readingSeq > after && Date.now() - store.since < READ_LIFETIME_MS) return store.reading;
    const runs = runsToAsk(store);
    const seq = ++store.seq;
    for (const id of runs) { store.pollOrder.delete(id); store.pollOrder.add(id); }
    const reading = (async () => {
        try {
            const answer = await withinRequestLifetime((signal) => api.engineConnections({ runs, signal }),
                { lifetimeMs: READ_LIFETIME_MS });
            // Only a complete answer changes what the page says (pagePoll), the newest one only.
            if (!completeListing(answer)) throw new Error('incomplete listing');
            if (seq > store.adopted) {
                store.adopted = seq;
                adoptListing(answer);  // this computer's own name, with the answer's other facts
                adopt(store, answer);
                if (store.panicPending && seq > store.panicPending.before) store.panicPending = null;
            }
        } catch { /* the last answer stands; a card never claims more than it said */ }
        if (store.reading === reading) store.reading = null;
        store.at = Date.now();
        notify(store);
    })();
    store.reading = reading;
    store.readingSeq = seq;
    store.since = Date.now();
    return reading;
}

// The page's one half-minute read (pagePoll). Its lifetime is the rooms': one timer per page, armed while a room is
// mounted and released with the last; it is never retired for "nothing left to ask". One timer per visited room was
// the defect (#4583); one per page fixes it. Arming it only while it seemed to have work saved one loopback request
// per half minute on an install with no remote computer, and every way of judging that wrong hid an unconfirmed
// Emergency Stop (four review rounds, R19-R22); a read that always comes back heals any transient wrong answer on its
// next tick. What a read may change on screen: only a complete answer (every member an array, the stop ledger read)
// replaces the known lines and the cards' facts; a failed or non-2xx read, a body short of a member or an unread ledger
// changes nothing, and an older answer never replaces a newer one (`adopted`).
const wholeCount = (value) => Number.isInteger(value) && value >= 0;
const completeListing = (answer) => Boolean(answer) && answer.stop_ledger_read === true
    && typeof answer.this_computer === 'string'  // the published shape names this computer: a body without it is short
    && ['connections', 'sessions', 'panic', 'places'].every((key) => Array.isArray(answer[key]))
    // Every row carries what Emergency Stop owes there, both counts whole (engine_connection_contracts): a row short of
    // one is not a zero.
    && answer.connections.every((row) => typeof row?.name === 'string' && row.name
        && wholeCount(row.owed_stops?.runs) && wholeCount(row.owed_stops?.starts));
function pagePoll(store, api) {
    if (store.listeners.size && !store.timer) {
        store.timer = setInterval(function pollRemoteSessions() { void readSessions(store, api); }, READ_EVERY_MS);
    } else if (!store.listeners.size && store.timer) {
        clearInterval(store.timer);
        store.timer = 0;
    }
}

/* ---- A room's cards and banner ----------------------------------------------------------------------------------- */

/** The delegated runs a card's timeline names (delegated_activity.js), newest last. */
const runIdsOf = (record) => [...new Set((record?.items || []).map((item) => item?.activity?.run_id).filter(Boolean).map(String))];
const ownChildren = (root, className) => [...(root?.children || [])].filter((node) => node.classList?.contains(className));
const ownChild = (root, className) => ownChildren(root, className)[0] || null;

const attribute = (node, name, value) => {
    if (node.getAttribute(name) === value) return;
    if (value === null) node.removeAttribute(name); else node.setAttribute(name, value);
};

function copyControl(button, fresh) {
    writeText(button, fresh.textContent);
    for (const name of ['class', 'aria-checked', 'aria-busy', 'data-until']) attribute(button, name, fresh.getAttribute(name));
    if (button.disabled !== fresh.disabled) button.disabled = fresh.disabled;
}

function paintFact(row, [name, value, key]) {
    const changed = writeText(row.querySelector('dt'), name);
    if (row.dataset.html === value) return changed;
    row.dataset.html = value;
    const dd = row.querySelector('dd');
    if (key === 'policy' && dd.firstElementChild) {
        const fresh = rowFrom(`<dd>${value}</dd>`);
        const group = dd.firstElementChild;
        attribute(group, 'aria-label', fresh.firstElementChild.getAttribute('aria-label'));
        const buttons = fresh.querySelectorAll('[data-remote-policy]');
        group.querySelectorAll('[data-remote-policy]').forEach((button, index) => copyControl(button, buttons[index]));
        writeText(dd.querySelector('.remote-session-note'), fresh.querySelector('.remote-session-note').textContent);
        const result = dd.querySelector('[data-remote-result]');
        const next = fresh.querySelector('[data-remote-result]');
        attribute(result, 'data-tone', next.getAttribute('data-tone'));
        writeText(result, next.textContent);
    } else if (key === 'files' && dd.firstElementChild) {
        const fresh = rowFrom(`<dd>${value}</dd>`);
        const summary = dd.firstElementChild;
        const next = fresh.firstElementChild;
        if (!summary.isEqualNode(next)) summary.replaceChildren(...next.childNodes);
        copyControl(dd.querySelector('[data-remote-release]'), fresh.querySelector('[data-remote-release]'));
    } else dd.innerHTML = value;
    return true;
}

const factPainter = {
    key: ([, , key]) => key,
    make: () => rowFrom('<div class="chat-live-fact"><dt></dt><dd></dd></div>'),
    write: paintFact,
};

function checkControl(line, computer, text, className) {
    let button = line.querySelector('[data-remote-check]');
    if (!computer) { button?.remove(); return; }
    if (!button) {
        button = line.ownerDocument.createElement('button');
        button.setAttribute('type', 'button');
        button.className = className;
        line.appendChild(button);
    }
    attribute(button, 'data-remote-check', computer);
    writeText(button, tx(text));
}

/**
 * One room's remote sessions: `update()` after the room's cards change (cheap without sessions), `destroy()`.
 * `latest()` is the room's newest state body (its `computers`); `page` holds the bar's note (Main) or status bar.
 */
export function createRemoteSessions({ page, records = new Map(), latest = () => null, api = apiClient,
    win = globalThis.window, ask = openConfirmDialog } = {}) {
    const doc = page?.ownerDocument;
    if (!doc) return { update() {}, destroy() {} };
    const store = storeFor(api);
    const room = {};  // this room's key among the store's wanted runs
    const cards = new Map();  // a card's record -> the runs its timeline names, as the room's last update saw them
    const painted = new Set();  // the cards holding something this module drew
    const notes = new Map();  // invocation -> last press facts (said again in the current language)
    let computers = computersOf(latest?.());  // a mounting room paints with the computers' labels at once
    let banner = null, releaseBanner = null;
    let destroyed = false;
    const label = (name) => (computers?.engines || []).find((entry) => entry.name === name)?.label || name;
    const computerLabelOf = (place) => (elsewhere(place) ? label(place) : tx('another computer'));
    // Where a run runs as its records say: its custody row (asked by id), else the computer its session's permission
    // recorded before the start; '' unknown.
    const placeOf = (id) => store.places.get(id)?.computer || store.facts.get(id)?.computer || '';
    // A card's entries in its order: each session on another computer by its own invocation, and a run more than one
    // listed session carries said as that (`ambiguous:<run>`), with no policy or control of either.
    const entriesOf = (runs) => {
        const out = new Map();
        for (const id of runs) {
            const session = store.facts.get(id);
            const place = store.places.get(id);
            const returned = returnedFor(place, session);
            if (store.ambiguous.has(id)) out.set(`ambiguous:${id}`, { key: `ambiguous:${id}`, run: id });
            else if (session && elsewhere(session.computer)) {
                out.set(session.invocation_id, { key: session.invocation_id, session: { ...session, returned } });
            } else if (returned && elsewhere(place?.computer)) {
                const key = `delivery:${id}`;
                out.set(key, { key, session: { computer: place.computer, returned, deliveryOnly: true } });
            }
        }
        return [...out.values()];
    };
    // The child of `parent` keyed to this session, or a new one; `placed` moves it only when out of order (a move of an
    // element already in place would take the focus of a press inside it away).
    const keyed = (parent, className, id, tag) => ownChildren(parent, className).find((node) => node.dataset?.remoteSession === id)
        || (() => { const node = doc.createElement(tag); node.className = className; node.setAttribute('data-remote-session', id);
            node.setAttribute('data-i18n-skip', ''); return node; })();
    const placed = (parent, node, cursor) => {
        if (node !== cursor && !(cursor === null && node.parentElement === parent && !node.nextElementSibling)) parent.insertBefore(node, cursor);
        return node.nextElementSibling || null;
    };
    const lastNote = (key) => {
        const note = notes.get(key);
        return !note ? '' : 'error' in note ? failedPressWords(note.error) : pressWords(note.answer);
    };

    // Once one of a card's runs is on another computer, each delegated row names the computer its own recorded run
    // names; a row whose run is not known says nothing (never This Mac by absence).
    function paintPlaces(record, runs) {
        const anyElsewhere = runs.some((id) => elsewhere(placeOf(id)));
        for (const line of record.root.querySelectorAll?.('[data-run-id]') || []) {
            if (!line.classList?.contains('chat-live-line')) continue;
            const head = line.querySelector?.('.chat-live-line-head');
            let mark = head?.querySelector?.('.remote-run-place');
            const place = placeOf(String(line.dataset?.runId || ''));
            if (!anyElsewhere || !place) { mark?.remove(); continue; }
            const html = computerMarkHtml(place, computers, { size: 12 });
            if (head && !mark) {
                mark = doc.createElement('span');
                mark.className = 'remote-run-place';
                mark.setAttribute('data-i18n-skip', '');
                head.insertBefore(mark, head.querySelector?.('.chat-live-line-time') || null);
            }
            if (mark && mark.dataset.html !== html) { mark.innerHTML = html; mark.dataset.html = html; }
        }
        return anyElsewhere;
    }

    // Each entry: its own facts after the details' first child and, while something is not confirmed, its own foot
    // line, in the card's order. What belongs to no entry any more goes first, so no place is kept beside a gone node.
    function paintCard(record, runs, entries) {
        const anyElsewhere = paintPlaces(record, runs);
        const details = ownChild(record.root, 'chat-live-details');
        const foot = record.footEl || null;
        const keys = new Set(entries.map((entry) => entry.key));
        const lines = new Map(entries.filter((entry) => entry.session).map((entry) => [entry.key,
            sessionLine(entry.session, label(entry.session.computer), { panicked: store.panicTargets.has(panicTarget(entry.session)) })]).filter(([, said]) => said));
        for (const node of ownChildren(details, 'remote-session-facts')) if (!keys.has(node.dataset?.remoteSession)) node.remove();
        for (const node of ownChildren(foot, 'remote-session-line')) if (!lines.has(node.dataset?.remoteSession)) node.remove();
        let cursor = details?.children?.[1] || null;
        let footCursor = foot?.children?.[0] || null;
        for (const { key, session, run } of entries) {
            if (details) {
                const block = keyed(details, 'remote-session-facts', key, 'dl');
                block.classList.add('chat-live-facts');
                cursor = placed(details, block, cursor);
                const rows = session ? factRows(session, { computers, note: lastNote(key), asking: store.asking.has(key),
                    releasing: store.releasing.has(key), panicked: store.panicTargets.has(panicTarget(session)) }) : [[tx('Runs on'),
                    esc(fmt('{computer}: more than one session there carries this run id, so this computer cannot tell which is this one; nothing is offered for it',
                        { computer: computerLabelOf(placeOf(run)) })), 'place']];
                patchRows(block, rows, factPainter);
            }
            const said = lines.get(key);
            if (!foot || !said) continue;
            const line = keyed(foot, 'remote-session-line', key, 'div');
            footCursor = placed(foot, line, footCursor);
            if (!line.firstElementChild) line.innerHTML = `<span class="ui-chip remote-session-chip" data-tone="neutral">${RING}<span></span></span>`
                + '<span class="remote-session-words"></span>';
            writeText(line.firstElementChild.children[1], said.chip);
            writeText(line.children[1], said.text);
            checkControl(line, said.check ? session.computer : '', 'Check status', 'btn btn-ghost btn-sm');
        }
        if (entries.length || anyElsewhere) painted.add(record); else painted.delete(record);
    }

    function removeBanner() {
        banner?.remove();
        banner = null;
        releaseBanner?.();
        releaseBanner = null;
    }

    function paintBanner(shown) {
        const host = page.querySelector('.chat-page-note') || page.querySelector('.chat-panel-statusbar');
        const silent = new Map();  // computer -> its sessions shown here that do not answer
        for (const session of shown) {
            if (!live(session) || !session.unreachable_since) continue;
            if (!silent.has(session.computer)) silent.set(session.computer, []);
            silent.get(session.computer).push(session);
        }
        const lines = [...[...silent].map(([computer, group]) => ({ computer, words: outageWords(group, label(computer)) })),
            // A pending Emergency Stop adds its lines to what is known owed, never in place of it.
            ...[...new Set([...(store.panicPending ? panicLines(store.panicPending.lines, label) : []),
                ...owedPanicLines(store.owed, label)])].map((words) => ({ computer: '', words }))];
        if (!lines.length || !host) { removeBanner(); return; }
        if (!banner) {
            banner = doc.createElement('div');
            banner.className = 'remote-outage';
            banner.setAttribute('role', 'status');
            banner.setAttribute('data-i18n-skip', '');
            host.append(banner);
            releaseBanner = noticesBelow(banner, { flow: true });
        }
        patchRows(banner, lines, {
            key: ({ computer, words }) => computer ? `computer:${computer}` : `panic:${words}`,
            make: ({ computer }) => rowFrom(`<p class="remote-outage-line">${computer ? `<span class="computer-mark-glyph" aria-hidden="true">${controlIcon('server', 12)}</span>` : ''}<span></span></p>`),
            write(line, { computer, words }) {
                const changed = writeText(line.children[computer ? 1 : 0], words);
                checkControl(line, computer, 'Check', 'btn btn-default btn-sm');
                return changed;
            },
        });
    }

    function paint() {
        if (destroyed) return;
        const focused = doc.activeElement;
        const shown = [];
        for (const record of records.values()) {
            const runs = record?.root ? cards.get(record) || [] : [];
            if (!runs.length) continue;
            const entries = entriesOf(runs);
            shown.push(...entries.filter((entry) => entry.session).map((entry) => entry.session));
            if (entries.length || painted.has(record) || runs.some((id) => elsewhere(placeOf(id)))) paintCard(record, runs, entries);
        }
        paintBanner(shown);
        if (focused?.isConnected && !focused.disabled && page.contains(focused) && (!doc.activeElement || doc.activeElement === doc.body)) {
            restoreFocusWithoutReveal(focused);
        }
    }

    // Keep the facts rather than their rendered text: the answer's word follows the interface language as well.
    async function act(call, invocation = '') {
        if (invocation) notes.delete(invocation);
        try {
            const answer = await call();
            if (invocation) notes.set(invocation, { answer });
            if (invocation && answer?.view) {
                for (const [id, session] of store.facts) if (session.invocation_id === invocation) store.facts.set(id, { ...session, ...answer.view });
            }
        } catch (error) {
            if (invocation) notes.set(invocation, { error });  // no answer is no refusal: unknown
        }
    }
    async function setPermission(invocation, body) {
        store.asking.add(invocation);
        const pending = act(() => api.remoteSessionPermission(invocation, body), invocation);
        notify(store);
        try { await pending; } finally {
            store.asking.delete(invocation);
            notify(store);
            await readSessions(store, api);
        }
    }
    async function releaseCopy(invocation) {
        // Reserve the action before asking. Every mounted (or later remounted) copy of this control stays busy.
        store.releasing.add(invocation);
        try {
            const confirmation = ask({ title: 'Discard this server copy?', confirmLabel: 'Discard server copy', danger: true,
                body: 'Files still on the server that were not copied back will be lost. Copies already delivered stay here.' });
            notify(store);
            if (await confirmation && !destroyed) {
                await act(() => api.remoteSessionReleaseCopy(invocation), invocation);
                // The action returns no file listing. Do not let an older read unlock a stale button.
                await readSessions(store, api, { after: store.seq });
            }
        } finally {
            store.releasing.delete(invocation);
            notify(store);
        }
    }
    async function checkConnection(button) {
        button.disabled = true;
        await act(() => api.engineConnectionCheck(button.dataset.remoteCheck));
        button.disabled = false;
        await readSessions(store, api);
    }
    // The mounted radio keeps focus through a repaint, but a gesture cannot acquire the new offer on that node
    // (or on the replacement under the pointer). Carry the pressed target and exact payload, never the translated label.
    const policyControl = (event) => event.target?.closest?.('[data-remote-policy]');
    const permissionOffer = (button) => {
        if (!button || button.disabled || button.getAttribute('aria-checked') === 'true') return null;
        const invocation = button.closest('[data-remote-invocation]')?.dataset.remoteInvocation;
        return invocation ? { button, invocation, policy: button.dataset.remotePolicy, until: button.dataset.until } : null;
    };
    let pointerOffer = null, keyOffer;
    const onPointerDown = (event) => {
        if (event.isPrimary && event.button === 0) pointerOffer = permissionOffer(policyControl(event));
    };
    const onPointerCancel = (event) => { if (event.isPrimary) pointerOffer = null; };
    const onKeyDown = (event) => {
        if (event.key !== ' ' && event.key !== 'Enter') return;
        const button = policyControl(event);
        if (!event.repeat) keyOffer = button ? permissionOffer(button) : undefined;
        else if (button && event.key === 'Enter') event.preventDefault();
    };
    const onClick = (event) => {
        const hit = (selector) => event.target?.closest?.(selector);
        const pointer = event.detail > 0;
        const pressed = pointer ? pointerOffer : keyOffer;
        if (pointer) pointerOffer = null; else keyOffer = undefined;
        const button = policyControl(event);
        if (button) {
            const offer = permissionOffer(button);
            // Keyboard/assistive clicks with no observed key press use the current offer. A held pointer or key must
            // still name the same command. A Stop/Panic read disables immediately, even during an unchanged gesture.
            if (!offer || !page.contains(button) || (pressed !== undefined && (pressed?.button !== button
                || pressed.invocation !== offer.invocation || pressed.policy !== offer.policy || pressed.until !== offer.until))) return;
            const { invocation, policy, until } = offer;
            const body = policy === 'finish_until' ? { policy, finish_until: Number(until) } : { policy: 'stop' };
            if (!store.asking.has(invocation)) void setPermission(invocation, body);
            return;
        }
        const release = hit('[data-remote-release]');
        if (release && !release.disabled) {
            const invocation = release.dataset.remoteRelease;
            if (invocation && !store.releasing.has(invocation)) void releaseCopy(invocation);
            return;
        }
        const check = hit('[data-remote-check]');
        if (check && !check.disabled) void checkConnection(check);
    };
    page.addEventListener('pointerdown', onPointerDown);
    page.addEventListener('pointercancel', onPointerCancel);
    page.addEventListener('keydown', onKeyDown);
    page.addEventListener('click', onClick);
    store.listeners.add(paint);
    pagePoll(store, api);
    // This page's Panic is said at once from what is known (never behind a read, a lost connection or another room's
    // read in flight); a read begun after it follows.
    if (!store.onPanic) {
        store.onPanic = () => {
            const before = store.seq;  // every read begun so far may be held by a lost connection
            store.panicPending = { before, lines: store.panic };
            for (const session of store.sessions) {
                if (live(session) && session.started_here !== false) store.panicTargets.add(panicTarget(session));
            }
            notify(store);
            setTimeout(() => { if (store.listeners.size) void readSessions(store, api, { after: before }); }, 1500);
        };
    }
    if (store.listeners.size === 1) {
        store.onLanguage ||= () => withPassiveLookups(() => notify(store));
        win?.addEventListener?.('ouro:panic', store.onPanic);
        win?.addEventListener?.('ouro:language-changed', store.onLanguage);
    }
    // Every half minute the page's one timer reads the runs by id, never the cards' history (pagePoll).
    // A room that mounts says at once what the page already knows (its lines; its cards come with update()).
    paint();

    return {
        update() {
            if (destroyed) return;
            computers = computersOf(latest?.()) || computers;
            cards.clear();
            const wanted = new Set();
            for (const record of records.values()) {
                const runs = record?.root ? runIdsOf(record) : [];
                if (!runs.length) continue;
                cards.set(record, runs);
                for (const id of runs) wanted.add(id);
            }
            store.wanted.set(room, wanted);
            const since = Date.now() - store.at;
            const unasked = [...wanted].some((id) => !store.places.has(id));  // a removed computer's run is asked too
            // A page that has read nothing yet reads at its first room; an unasked card run is asked within 2 s.
            if (!store.at || (unasked && since > ASK_AGAIN_MS)) void readSessions(store, api);
            if (store.sessions.length || store.places.size || banner || painted.size) paint();
        },
        destroy() {
            destroyed = true;
            store.listeners.delete(paint);
            store.wanted.delete(room);
            pagePoll(store, api);
            if (!store.listeners.size) {
                win?.removeEventListener?.('ouro:panic', store.onPanic);
                win?.removeEventListener?.('ouro:language-changed', store.onLanguage);
            }
            page.removeEventListener('pointerdown', onPointerDown);
            page.removeEventListener('pointercancel', onPointerCancel);
            page.removeEventListener('keydown', onKeyDown);
            page.removeEventListener('click', onClick);
            removeBanner();
        },
    };
}
